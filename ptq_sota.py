"""SOTA Pure-PyTorch PTQ Suite: AWQ (3/4-bit), Exact Paley-Kronecker QuaRot (3/4-bit + Rotated GPTQ),
BOS-Parity Calibration/Eval Chunk Builders, and 1x/2x-GPU PPL & Full-Vocab KL Evaluation.

Module invariants:
- Zero top-level imports of torch, transformers, vllm, huggingface_hub, safetensors, pyarrow, or pandas.
- Exposes TORCH_AVAILABLE via importlib.util.find_spec("torch") without initializing CUDA.
- Pure-Python Paley-Kronecker Hadamard & --bos-parity helpers run on CPU with stdlib only.
- Fake-quantized HF FP16 checkpoint export preserves untouched embed_tokens, lm_head, tie_word_embeddings,
  and exact config.json / tokenizer files for single-kernel vLLM 0.26.0 evaluation.
"""
import argparse
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"
WIKI_TEST_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
C4_VAL_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
SEED = 20261123

PROJ_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

GPTQ_STAGES = (
    ("self_attn.q_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("self_attn.o_proj", ("self_attn.o_proj",)),
    ("mlp.gate_proj", ("mlp.gate_proj", "mlp.up_proj")),
    ("mlp.down_proj", ("mlp.down_proj",)),
)

_CANONICAL_HADAMARD_FACTORS = {
    1: (1,),
    2: (2,),
    4: (4,),
    8: (8,),
    12: (12,),
    16: (16,),
    20: (20,),
    24: (24,),
    28: (28,),
    32: (32,),
    64: (64,),
    68: (68,),
    76: (76,),
    128: (128,),
    1024: (8, 128),
    2560: (20, 128),
    4096: (32, 128),
    5120: (2, 20, 128),
    9728: (76, 128),
    14336: (4, 28, 128),
    17408: (2, 68, 128),
}

_PALEY_CACHE: dict[int, list[list[int]]] = {}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-ptq-sota"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    return dest


def _read_parquet_texts(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(path, columns=["text"])
        return [t for t in tbl.column("text").to_pylist() if isinstance(t, str)]
    except Exception:
        import pandas as pd

        df = pd.read_parquet(path)
        return [t for t in df["text"].tolist() if isinstance(t, str)]


def _get_submod(root, dotted: str):
    mod = root
    for attr in dotted.split("."):
        mod = getattr(mod, attr)
    return mod


# ---------------------------------------------------------------------------
# Pure-Python Paley-Kronecker Hadamard Algebra (stdlib-only, CPU-safe)
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    k = 5
    while k * k <= n:
        if n % k == 0 or n % (k + 2) == 0:
            return False
        k += 6
    return True


def _factor_prime_power(q: int) -> tuple[int, int] | None:
    """Return (p, r) if q == p**r for prime p and r >= 1, else None."""
    if q < 2:
        return None
    if _is_prime(q):
        return (q, 1)
    p = 2
    while p * p <= q:
        if q % p == 0:
            r = 0
            cur = q
            while cur % p == 0:
                cur //= p
                r += 1
            return (p, r) if cur == 1 else None
        p += 1 if p == 2 else 2
    return None


def _poly_trim(poly: list[int], p: int) -> list[int]:
    out = [c % p for c in poly]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    if not out:
        return [0]
    return out


def _poly_mul_mod_p(a: list[int], b: list[int], p: int) -> list[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            res[i + j] = (res[i + j] + ca * cb) % p
    return _poly_trim(res, p)


def _poly_mod(a: list[int], mod_poly: list[int], p: int) -> list[int]:
    a = list(a)
    deg_m = len(mod_poly) - 1
    lead_inv = pow(mod_poly[-1], -1, p)
    for idx in range(len(a) - 1, deg_m - 1, -1):
        coeff = a[idx] % p
        if coeff != 0:
            factor = (coeff * lead_inv) % p
            shift = idx - deg_m
            for j in range(deg_m + 1):
                a[shift + j] = (a[shift + j] - factor * mod_poly[j]) % p
    return _poly_trim(a[:deg_m], p)


def _poly_powmod(base: list[int], exp: int, mod_poly: list[int], p: int) -> list[int]:
    res = [1]
    cur = _poly_mod(base, mod_poly, p)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mod(_poly_mul_mod_p(res, cur, p), mod_poly, p)
        cur = _poly_mod(_poly_mul_mod_p(cur, cur, p), mod_poly, p)
        e >>= 1
    return res


def _is_irreducible_gf_p(poly: list[int], p: int) -> bool:
    """Rabin irreducibility test for monic polynomial over GF(p)."""
    deg = len(poly) - 1
    if deg <= 0:
        return False
    if deg == 1:
        return True
    # Check x^(p^deg) == x mod poly
    x_poly = [0, 1]
    if _poly_powmod(x_poly, p ** deg, poly, p) != x_poly:
        return False
    # Check gcd(poly, x^(p^(deg/prime_factor)) - x) == 1 for prime factors of deg
    d_rem = deg
    prime_factors = []
    f = 2
    while f * f <= d_rem:
        if d_rem % f == 0:
            prime_factors.append(f)
            while d_rem % f == 0:
                d_rem //= f
        f += 1
    if d_rem > 1:
        prime_factors.append(d_rem)

    def _poly_gcd(u: list[int], v: list[int]) -> list[int]:
        u = _poly_trim(u, p)
        v = _poly_trim(v, p)
        while v != [0]:
            u, v = v, _poly_mod(u, v, p)
        lead = u[-1]
        inv = pow(lead, -1, p)
        return [(c * inv) % p for c in u]

    for pf in prime_factors:
        xp = _poly_powmod(x_poly, p ** (deg // pf), poly, p)
        diff = [((xp[i] if i < len(xp) else 0) - (x_poly[i] if i < len(x_poly) else 0)) % p for i in range(max(len(xp), 2))]
        diff = _poly_trim(diff, p)
        if _poly_gcd(poly, diff) != [1]:
            return False
    return True


def _find_irreducible_poly(p: int, r: int) -> list[int]:
    """Deterministically find a monic irreducible polynomial of degree r over GF(p)."""
    limit = p ** r
    for code in range(limit):
        coeffs = []
        tmp = code
        for _ in range(r):
            coeffs.append(tmp % p)
            tmp //= p
        if coeffs[0] == 0:
            continue
        poly = coeffs + [1]
        if _is_irreducible_gf_p(poly, p):
            return poly
    raise RuntimeError(f"Failed to find irreducible polynomial for GF({p}^{r})")


def _gf_tables(q: int):
    """Build subtraction table and quadratic character function for GF(q), odd prime power q."""
    pp = _factor_prime_power(q)
    if pp is None or pp[0] == 2:
        raise ValueError(f"{q} is not an odd prime power")
    p, r = pp
    if r == 1:
        squares = {(x * x) % q for x in range(1, q)}

        def sub(a: int, b: int) -> int:
            return (a - b) % q

        def chi(a: int) -> int:
            if a == 0:
                return 0
            return 1 if a in squares else -1

        return sub, chi

    mod_poly = _find_irreducible_poly(p, r)

    def decode(idx: int) -> list[int]:
        digits = [0] * r
        t = idx
        for k in range(r):
            digits[k] = t % p
            t //= p
        return digits

    def encode(digits: list[int]) -> int:
        val = 0
        mult = 1
        for k in range(r):
            d = digits[k] if k < len(digits) else 0
            val += (d % p) * mult
            mult *= p
        return val

    elems = [decode(i) for i in range(q)]
    sub_tbl = [[0] * q for _ in range(q)]
    for i in range(q):
        ei = elems[i]
        for j in range(q):
            ej = elems[j]
            sub_tbl[i][j] = encode([(ei[k] - ej[k]) % p for k in range(r)])

    squares: set[int] = set()
    for i in range(1, q):
        prod = _poly_mod(_poly_mul_mod_p(elems[i], elems[i], p), mod_poly, p)
        squares.add(encode(prod))

    def sub_gf(a: int, b: int) -> int:
        return sub_tbl[a][b]

    def chi_gf(a: int) -> int:
        if a == 0:
            return 0
        return 1 if a in squares else -1

    return sub_gf, chi_gf


def _sylvester_hadamard(n: int) -> list[list[int]]:
    h = [[1]]
    while len(h) < n:
        top = [row + row for row in h]
        bot = [row + [-x for x in row] for row in h]
        h = top + bot
    return h


def _paley_type_1(q: int) -> list[list[int]]:
    n = q + 1
    sub, chi = _gf_tables(q)
    h = [[1] * n]
    for i in range(q):
        row = [1] + [-1 if i == j else chi(sub(i, j)) for j in range(q)]
        h.append(row)
    return h


def _paley_type_2(q: int) -> list[list[int]]:
    m = q + 1
    sub, chi = _gf_tables(q)
    # Build (q+1) x (q+1) conference matrix C (0 on diag, 1 border, chi(i-j) core)
    conf = [[0] * m for _ in range(m)]
    for j in range(1, m):
        conf[0][j] = 1
        conf[j][0] = 1
    for i in range(q):
        for j in range(q):
            conf[i + 1][j + 1] = 0 if i == j else chi(sub(i, j))

    # Expand 0 -> [[1,-1],[-1,-1]], +1 -> [[1,1],[1,-1]], -1 -> [[-1,-1],[-1,1]]
    n = 2 * m
    h = [[0] * n for _ in range(n)]
    for r in range(m):
        for c in range(m):
            v = conf[r][c]
            r2, c2 = 2 * r, 2 * c
            if v == 0:
                h[r2][c2] = 1
                h[r2][c2 + 1] = -1
                h[r2 + 1][c2] = -1
                h[r2 + 1][c2 + 1] = -1
            elif v == 1:
                h[r2][c2] = 1
                h[r2][c2 + 1] = 1
                h[r2 + 1][c2] = 1
                h[r2 + 1][c2 + 1] = -1
            else:
                h[r2][c2] = -1
                h[r2][c2 + 1] = -1
                h[r2 + 1][c2] = -1
                h[r2 + 1][c2 + 1] = 1
    return h


def _is_supported_paley_or_pow2(n: int) -> bool:
    if n <= 0:
        return False
    if n in (1, 2):
        return True
    if n % 4 != 0:
        return False
    if (n & (n - 1)) == 0:
        return True
    q1 = n - 1
    pp1 = _factor_prime_power(q1)
    if pp1 is not None and pp1[0] != 2 and q1 % 4 == 3:
        return True
    if n % 2 == 0:
        q2 = (n // 2) - 1
        pp2 = _factor_prime_power(q2)
        if pp2 is not None and pp2[0] != 2 and q2 % 4 == 1:
            return True
    return False


def paley_hadamard_matrix(n: int) -> list[list[int]]:
    """Construct exact +-1 Hadamard matrix of order n (Sylvester 2^k, Paley Type I, Paley Type II)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"Hadamard order must be a positive integer, got {n}")
    if n in _PALEY_CACHE:
        return [row[:] for row in _PALEY_CACHE[n]]

    if (n & (n - 1)) == 0:
        mat = _sylvester_hadamard(n)
    else:
        if n % 4 != 0:
            raise ValueError(f"Unsupported Hadamard order n={n} (must be 1, 2, or divisible by 4)")
        q1 = n - 1
        pp1 = _factor_prime_power(q1)
        if pp1 is not None and pp1[0] != 2 and q1 % 4 == 3:
            mat = _paley_type_1(q1)
        else:
            q2 = (n // 2) - 1
            pp2 = _factor_prime_power(q2)
            if pp2 is not None and pp2[0] != 2 and q2 % 4 == 1:
                mat = _paley_type_2(q2)
            else:
                raise ValueError(f"Unsupported Hadamard order n={n} (no Sylvester or Paley I/II construction)")

    _PALEY_CACHE[n] = mat
    return [row[:] for row in mat]


def _factor_general_dim(dim: int) -> tuple[int, ...] | None:
    if dim == 1:
        return ()
    if dim in _CANONICAL_HADAMARD_FACTORS:
        return _CANONICAL_HADAMARD_FACTORS[dim]
    if _is_supported_paley_or_pow2(dim) and dim <= 256:
        return (dim,)

    # Strip odd factors using supported Paley orders f <= 512
    # Prefer trailing 128 when dim % 128 == 0 and dim > 128
    if dim > 128 and dim % 128 == 0:
        sub = _factor_general_dim(dim // 128)
        if sub is not None:
            return sub + (128,)

    # If pure power of 2 > 256, split off largest supported power <= 128
    if (dim & (dim - 1)) == 0:
        for f in (128, 64, 32, 16, 8, 4, 2):
            if dim % f == 0:
                sub = _factor_general_dim(dim // f)
                if sub is not None:
                    return sub + (f,)
        return None

    # Find odd factors and match each with smallest valid Paley factor 4*k*odd_div
    rem = dim
    pow2 = 0
    while rem % 2 == 0:
        rem //= 2
        pow2 += 1
    if pow2 < 2:
        return None

    # Enumerate candidate Paley factors that divide dim and have odd part > 1
    candidates = []
    for f in range(12, min(dim, 1024) + 1, 4):
        if dim % f == 0 and (f & (f - 1)) != 0 and _is_supported_paley_or_pow2(f):
            candidates.append(f)

    # Prefer smaller factors first so residual powers of 2 stay balanced
    for f in candidates:
        sub = _factor_general_dim(dim // f)
        if sub is not None:
            # Order pure powers of 2 before Paley factor if cleaner
            pows = tuple(x for x in sub if (x & (x - 1)) == 0)
            others = tuple(x for x in sub if (x & (x - 1)) != 0)
            return pows + (f,) + others

    if _is_supported_paley_or_pow2(dim):
        return (dim,)
    return None


def factorize_hadamard_dim(dim: int) -> tuple[int, ...]:
    """Factor `dim` into exact supported Hadamard orders whose product equals `dim`."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"Dimension must be a positive integer, got {dim}")
    if dim in _CANONICAL_HADAMARD_FACTORS:
        return _CANONICAL_HADAMARD_FACTORS[dim]
    res = _factor_general_dim(dim)
    if res is None or math.prod(res) != dim:
        raise ValueError(f"Cannot factor dimension {dim} into supported Paley/Sylvester Hadamard orders")
    return res


def kronecker_hadamard(factors: tuple[int, ...]) -> list[list[float]]:
    """Pure-Python normalized orthogonal Kronecker Hadamard matrix R = (1/sqrt(prod(factors))) * kron(H_f)."""
    if not factors:
        raise ValueError("factors must be non-empty")
    cur = [[1]]
    for f in factors:
        if isinstance(f, bool) or not isinstance(f, int):
            raise ValueError(f"Hadamard factor must be a positive integer, got {f!r}")
        hf = paley_hadamard_matrix(f)
        nxt = []
        for r_cur in cur:
            for r_hf in hf:
                row = []
                for a in r_cur:
                    for b in r_hf:
                        row.append(a * b)
                nxt.append(row)
        cur = nxt
    scale = 1.0 / math.sqrt(math.prod(int(f) for f in factors))
    return [[val * scale for val in row] for row in cur]


# ---------------------------------------------------------------------------
# Pure-Python --bos-parity, Bit Accounting, and Group-128 Quantizer Helpers
# ---------------------------------------------------------------------------

def detect_chat_template_bos(tok) -> tuple[bool, int | None]:
    """Detect whether tokenizer.apply_chat_template prepends bos_token_id to user prompts."""
    raw_bos_id = getattr(tok, "bos_token_id", None)
    bos_id = int(raw_bos_id) if raw_bos_id is not None else None
    bos_str = getattr(tok, "bos_token", None)
    msgs = [{"role": "user", "content": "hi"}]

    if not hasattr(tok, "apply_chat_template"):
        return False, bos_id

    rendered = None
    try:
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except TypeError:
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            rendered = None
    except Exception:
        rendered = None

    if isinstance(rendered, str) and isinstance(bos_str, str) and bos_str:
        if rendered.startswith(bos_str):
            return True, bos_id

    if bos_id is not None:
        try:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            if isinstance(ids, dict) and "input_ids" in ids:
                ids = ids["input_ids"]
            elif hasattr(ids, "input_ids"):
                ids = getattr(ids, "input_ids")
            elif not isinstance(ids, (list, tuple)) and hasattr(ids, "__getitem__"):
                try:
                    ids = ids["input_ids"]
                except Exception:
                    pass
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            if isinstance(ids, (list, tuple)) and len(ids) > 0:
                first_id = ids[0]
                if isinstance(first_id, (list, tuple)) and len(first_id) > 0:
                    first_id = first_id[0]
                if int(first_id) == bos_id:
                    return True, bos_id
        except Exception:
            pass
        if isinstance(rendered, str) and hasattr(tok, "encode"):
            try:
                enc = tok.encode(rendered, add_special_tokens=False)
                if isinstance(enc, (list, tuple)) and enc and int(enc[0]) == bos_id:
                    return True, bos_id
            except Exception:
                pass

    return False, bos_id


def build_token_chunks_with_bos_parity(
    token_ids: list[int],
    seq_len: int,
    n_chunks: int,
    bos_token_id: int | None,
    bos_parity: bool = True,
) -> list[list[int]]:
    """Pure-Python chunk builder prepending bos_token_id when bos_parity=True and bos_token_id is not None."""
    if seq_len <= 0 or n_chunks <= 0:
        raise ValueError(f"seq_len ({seq_len}) and n_chunks ({n_chunks}) must be positive")
    use_bos = bool(bos_parity and bos_token_id is not None)
    payload_len = (seq_len - 1) if use_bos else seq_len
    if payload_len <= 0:
        raise ValueError(f"seq_len={seq_len} too small for bos_parity=True")
    ids = [int(t) for t in token_ids]
    if len(ids) < payload_len:
        raise AssertionError(f"Insufficient tokens: got {len(ids)}, need >= {payload_len}")

    chunks: list[list[int]] = []
    pos = 0
    while len(chunks) < n_chunks and pos + payload_len <= len(ids):
        slice_ids = ids[pos : pos + payload_len]
        chunks.append(([int(bos_token_id)] + slice_ids) if use_bos else slice_ids)
        pos += payload_len

    # Deterministic stride-halving wrap if corpus is shorter than n_chunks * payload_len
    if len(chunks) < n_chunks:
        stride = max(1, payload_len // 2)
        pos = 0
        while len(chunks) < n_chunks:
            if pos + payload_len > len(ids):
                pos = 0
            slice_ids = ids[pos : pos + payload_len]
            chunks.append(([int(bos_token_id)] + slice_ids) if use_bos else slice_ids)
            pos += stride
    return chunks


def _build_token_chunks_from_texts(
    tok,
    texts: list[str],
    n_chunks: int,
    seq_len: int,
    bos_token_id: int | None = None,
    bos_parity: bool = True,
) -> list[list[int]]:
    buf: list[int] = []
    use_bos = bool(bos_parity and bos_token_id is not None)
    payload_len = (seq_len - 1) if use_bos else seq_len
    need_tokens = n_chunks * payload_len
    for t in texts:
        t = t.strip()
        if not t:
            continue
        buf.extend(tok.encode(t + "\n\n", add_special_tokens=False))
        if len(buf) >= need_tokens:
            break
    return build_token_chunks_with_bos_parity(
        buf, seq_len=seq_len, n_chunks=n_chunks, bos_token_id=bos_token_id, bos_parity=bos_parity
    )


def build_c4_chunks_with_bos_parity(
    tok,
    gz_path: Path,
    n_chunks: int = 64,
    seqlen: int = 512,
    bos_token_id: int | None = None,
    bos_parity: bool = True,
    as_tensor: bool = False,
):
    """Build C4 evaluation chunks with optional BOS-parity prepending (pure Python unless as_tensor=True)."""
    use_bos = bool(bos_parity and bos_token_id is not None)
    min_len = (seqlen - 1) if use_bos else seqlen
    chunks: list[list[int]] = []
    with gzip.open(Path(gz_path), "rt", encoding="utf8") as f:
        for line in f:
            txt = json.loads(line).get("text", "").strip()
            if len(txt) < 1200:
                continue
            ids = [int(t) for t in tok.encode(txt, add_special_tokens=False)]
            if len(ids) >= min_len:
                if use_bos:
                    if ids[0] == int(bos_token_id):
                        if len(ids) < seqlen:
                            continue
                        chunks.append(ids[:seqlen])
                    else:
                        chunks.append([int(bos_token_id)] + ids[: seqlen - 1])
                else:
                    chunks.append(ids[:seqlen])
                if len(chunks) >= n_chunks:
                    break
    assert len(chunks) == n_chunks, f"Only got {len(chunks)}/{n_chunks} C4 chunks"
    if as_tensor:
        import torch

        return torch.tensor(chunks, dtype=torch.long)
    return chunks


def compute_avg_bits(layer_bits: list[tuple[int, float]]) -> float:
    """Compute parameter-weighted average bitwidth from list of (num_params, bits)."""
    tot_p = sum(int(p) for p, _ in layer_bits)
    if tot_p <= 0:
        return 0.0
    return sum(int(p) * float(b) for p, b in layer_bits) / tot_p


def quant_dequant_group_list(vals: list[float], bits: int, gsize: int = 128) -> list[float]:
    """Pure-Python group-gsize asymmetric quantize-dequantize matching step0b_fast_gptq.quant_dequant_group."""
    if bits <= 0 or bits >= 16:
        return [float(v) for v in vals]
    maxq = (1 << bits) - 1
    out: list[float] = []
    for g0 in range(0, len(vals), gsize):
        g = [float(x) for x in vals[g0 : g0 + gsize]]
        xmin = min(min(g), 0.0)
        xmax = max(max(g), 0.0)
        scale = max((xmax - xmin) / maxq, 1e-8)
        zero = float(round(-xmin / scale))
        for v in g:
            q = min(float(maxq), max(0.0, float(round(v / scale)) + zero))
            out.append(scale * (q - zero))
    return out


# ---------------------------------------------------------------------------
# Lazy-Torch Quantization Primitives, Kronecker Hadamard, AWQ, QuaRot, KL
# ---------------------------------------------------------------------------

def quant_dequant_group(W_g, maxq: int):
    import torch

    xmin = torch.minimum(W_g.amin(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
    xmax = torch.maximum(W_g.amax(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
    scale = ((xmax - xmin) / maxq).clamp(min=1e-8)
    zero = torch.round(-xmin / scale)
    q = torch.clamp(torch.round(W_g / scale) + zero, 0, maxq)
    return scale * (q - zero)


def _quant_dequant_matrix_rtn(W_fp32, bits: int, gsize: int = 128):
    import torch

    maxq = (1 << bits) - 1
    n = W_fp32.shape[1]
    if n % gsize == 0:
        orig_shape = W_fp32.shape
        W_g = W_fp32.reshape(-1, gsize)
        Q_g = quant_dequant_group(W_g, maxq)
        return Q_g.reshape(orig_shape)
    Q = torch.empty_like(W_fp32)
    for g0 in range(0, n, gsize):
        g1 = min(g0 + gsize, n)
        Q[:, g0:g1] = quant_dequant_group(W_fp32[:, g0:g1], maxq)
    return Q


_TORCH_FACTOR_CACHE: dict[tuple[tuple[int, ...], str], tuple] = {}


def get_kronecker_factor_mats(dim: int, device):
    import torch

    factors = factorize_hadamard_dim(int(dim))
    key = (factors, str(device))
    if key in _TORCH_FACTOR_CACHE:
        return _TORCH_FACTOR_CACHE[key]
    mats = []
    for f in factors:
        h = paley_hadamard_matrix(f)
        t = torch.tensor(h, dtype=torch.float32, device=device) / math.sqrt(float(f))
        mats.append(t)
    tup = tuple(mats)
    _TORCH_FACTOR_CACHE[key] = tup
    return tup


def apply_kronecker_hadamard_torch(X, factor_mats, transpose: bool = False):
    """Apply normalized Kronecker Hadamard transform to last dimension of X via factor contractions."""
    import torch

    prefix_shape = X.shape[:-1]
    factors = tuple(int(m.shape[0]) for m in factor_mats)
    expected_dim = math.prod(factors)
    if int(X.shape[-1]) != expected_dim:
        raise ValueError(f"Last dim {X.shape[-1]} != prod(factors) {expected_dim}")

    Z = X.reshape(*prefix_shape, *factors)
    p_ndim = len(prefix_shape)
    for idx, mat in enumerate(factor_mats):
        axis = p_ndim + idx
        m = mat.t() if transpose else mat
        Z = torch.matmul(torch.moveaxis(Z, axis, -1), m)
        Z = torch.moveaxis(Z, -1, axis)
    return Z.reshape(*prefix_shape, expected_dim)


def make_randomized_hadamard_params(dim: int, seed: int, layer_idx: int, proj_idx: int, device):
    """Build (rademacher_d, factor_mats) for randomized Paley-Kronecker Hadamard R = diag(d) @ H_kron."""
    import torch

    factor_mats = get_kronecker_factor_mats(dim, device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(layer_idx) * 100 + int(proj_idx))
    d = torch.randint(0, 2, (int(dim),), generator=gen, dtype=torch.int8).to(device).float() * 2.0 - 1.0
    return d, factor_mats


def _pick_uniform_batch_size(n_seq: int, requested_bs: int) -> int:
    bs = max(1, min(int(requested_bs), int(n_seq)))
    while bs > 1 and (n_seq % bs) != 0:
        bs -= 1
    return bs


def _capture_layer0_inputs(model_cpu, calib_ids, dev: str, batch_size: int):
    import torch

    n_seq, seqlen = calib_ids.shape
    eff_bs = _pick_uniform_batch_size(n_seq, batch_size)
    hidden = model_cpu.config.hidden_size

    model_cpu.model.embed_tokens.to(dev)
    if hasattr(model_cpu.model, "rotary_emb"):
        model_cpu.model.rotary_emb.to(dev)

    inps = torch.zeros((n_seq, seqlen, hidden), dtype=torch.float16, device="cpu")
    captured_args = []
    captured_kwargs = {}

    class _Caught(Exception):
        pass

    class Catcher(torch.nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.orig = orig
            self.idx = 0

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.orig, name)

        def forward(self, hidden_states, *args, **kwargs):
            b_cur = hidden_states.shape[0]
            inps[self.idx : self.idx + b_cur] = hidden_states.detach().cpu()
            self.idx += b_cur
            if not captured_kwargs and not captured_args:
                captured_args.extend(args)
                for k, v in kwargs.items():
                    if k in ("past_key_values", "past_key_value", "use_cache"):
                        continue
                    captured_kwargs[k] = v
            raise _Caught()

    orig_l0 = model_cpu.model.layers[0]
    catcher = Catcher(orig_l0)
    model_cpu.model.layers[0] = catcher
    with torch.no_grad():
        for i in range(0, n_seq, eff_bs):
            try:
                model_cpu.model(input_ids=calib_ids[i : i + eff_bs].to(dev), use_cache=False)
            except _Caught:
                pass
    assert catcher.idx == n_seq, f"Catcher only captured {catcher.idx}/{n_seq}"
    model_cpu.model.layers[0] = orig_l0
    model_cpu.model.embed_tokens.to("cpu")
    if hasattr(model_cpu.model, "rotary_emb"):
        model_cpu.model.rotary_emb.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def to_dev(obj):
        if isinstance(obj, torch.Tensor):
            return obj.to(dev)
        if isinstance(obj, dict):
            return {k: to_dev(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(to_dev(x) for x in obj)
        if isinstance(obj, list):
            return [to_dev(x) for x in obj]
        return obj

    layer_args = tuple(to_dev(x) for x in captured_args)
    layer_kwargs = {k: to_dev(v) for k, v in captured_kwargs.items()}
    layer_kwargs["use_cache"] = False
    return inps, eff_bs, layer_args, layer_kwargs


def _normalize_awq_scale(s):
    s = s.clamp(min=1e-4)
    denom = (s.max() * s.min()).sqrt().clamp(min=1e-8)
    return (s / denom).clamp(1e-4, 1e4)


def _search_awq_stage_scale(
    X_sample_fp32,
    x_abs_fp32,
    W_list_fp32,
    bits: int,
    gsize: int,
    n_alpha: int = 21,
    num_kv_heads: int | None = None,
    kv_repeat: int = 1,
    head_dim: int | None = None,
):
    """Search alpha in [0, 1] minimizing output MSE on sampled activations."""
    import torch

    Y_refs = [X_sample_fp32 @ w.t() for w in W_list_fp32]
    best_loss = float("inf")
    best_s_raw = None
    best_s_full = None

    if num_kv_heads is not None and head_dim is not None and kv_repeat > 1:
        x_base = x_abs_fp32.reshape(num_kv_heads, kv_repeat, head_dim).mean(dim=1).reshape(-1)
    else:
        x_base = x_abs_fp32

    for ai in range(max(1, int(n_alpha))):
        alpha = 0.0 if n_alpha <= 1 else float(ai) / float(n_alpha - 1)
        s_raw = _normalize_awq_scale(x_base.pow(alpha))
        if num_kv_heads is not None and head_dim is not None and kv_repeat > 1:
            s_full = s_raw.reshape(num_kv_heads, 1, head_dim).expand(-1, kv_repeat, -1).reshape(-1)
        else:
            s_full = s_raw

        X_scaled = X_sample_fp32 / s_full.unsqueeze(0)
        loss = 0.0
        for w, y_ref in zip(W_list_fp32, Y_refs):
            w_scaled = w * s_full.unsqueeze(0)
            q_w = _quant_dequant_matrix_rtn(w_scaled, bits=bits, gsize=gsize)
            y_q = X_scaled @ q_w.t()
            loss += (y_ref - y_q).pow(2).mean().item()
        if loss < best_loss:
            best_loss = loss
            best_s_raw = s_raw
            best_s_full = s_full

    return best_s_raw, best_s_full, best_loss


def _clip_and_quantize_awq_weight(W_fp32, X_eff_fp32, bits: int, gsize: int, clip_weights: bool):
    import torch

    if not clip_weights:
        return _quant_dequant_matrix_rtn(W_fp32, bits=bits, gsize=gsize)

    maxq = (1 << bits) - 1
    n = W_fp32.shape[1]
    Q_out = torch.empty_like(W_fp32)
    gammas = (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55)
    for g0 in range(0, n, gsize):
        g1 = min(g0 + gsize, n)
        W_g = W_fp32[:, g0:g1]
        X_g = X_eff_fp32[:, g0:g1]
        Y_g_ref = X_g @ W_g.t()
        best_err = float("inf")
        best_Q_g = None
        w_abs_max = W_g.abs().amax(dim=1, keepdim=True)
        for gamma in gammas:
            if gamma < 1.0:
                lim = w_abs_max * gamma
                W_c = W_g.clamp(-lim, lim)
            else:
                W_c = W_g
            Q_c = quant_dequant_group(W_c, maxq)
            err = (Y_g_ref - X_g @ Q_c.t()).pow(2).sum().item()
            if err < best_err:
                best_err = err
                best_Q_g = Q_c
        Q_out[:, g0:g1] = best_Q_g
    return Q_out


def apply_awq_layerwise(
    model_cpu,
    calib_ids,
    bits: int,
    gsize: int = 128,
    dev: str = "cuda:0",
    batch_size: int = 8,
    n_alpha: int = 21,
    clip_weights: bool = True,
    max_sample_tokens: int = 1024,
):
    """Pure-PyTorch AWQ (activation-aware per-channel scaling + absorption + group-128 quant)."""
    import torch

    t0 = time.monotonic()
    n_seq, _seqlen = calib_ids.shape
    inps, eff_bs, layer_args, layer_kwargs = _capture_layer0_inputs(model_cpu, calib_ids, dev=dev, batch_size=batch_size)
    outs = torch.zeros_like(inps)

    cfg = model_cpu.config
    num_heads = int(getattr(cfg, "num_attention_heads"))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // num_heads))
    kv_repeat = max(1, num_heads // max(num_kv_heads, 1))

    stage_hooks = (
        ("qkv", "self_attn.q_proj"),
        ("o", "self_attn.o_proj"),
        ("gate_up", "mlp.gate_proj"),
        ("down", "mlp.down_proj"),
    )

    rel_errs = []
    stage_losses = []

    with torch.no_grad():
        n_layers = len(model_cpu.model.layers)
        for li, layer in enumerate(model_cpu.model.layers):
            layer.to(dev)

            act_sum = {}
            act_cnt = {}
            act_samples = {}
            handles = []

            for st_key, hook_pname in stage_hooks:
                hook_mod = _get_submod(layer, hook_pname)
                d_in = hook_mod.in_features
                act_sum[st_key] = torch.zeros((d_in,), dtype=torch.float32, device=dev)
                act_cnt[st_key] = 0
                act_samples[st_key] = []

                def make_hook(k):
                    s_buf = act_sum[k]
                    samp_list = act_samples[k]
                    per_batch_cap = max(1, max_sample_tokens // max(n_seq // eff_bs, 1))

                    def hook(_mod, inp, _out):
                        x = inp[0].detach()
                        x2 = x.reshape(-1, x.shape[-1])
                        s_buf.add_(x2.float().abs().sum(dim=0))
                        act_cnt[k] += int(x2.shape[0])
                        cur_n = sum(t.shape[0] for t in samp_list)
                        if cur_n < max_sample_tokens:
                            take = min(per_batch_cap, max_sample_tokens - cur_n, int(x2.shape[0]))
                            if take > 0:
                                stride = max(1, int(x2.shape[0]) // take)
                                samp_list.append(x2[::stride][:take].half())

                    return hook

                handles.append(hook_mod.register_forward_hook(make_hook(st_key)))

            for i in range(0, n_seq, eff_bs):
                _ = layer(inps[i : i + eff_bs].to(dev), *layer_args, **layer_kwargs)
            for hnd in handles:
                hnd.remove()

            x_abs = {k: (act_sum[k] / max(act_cnt[k], 1)).clamp(min=1e-6) for k, _ in stage_hooks}
            x_samp = {k: torch.cat(act_samples[k], dim=0).float() for k, _ in stage_hooks}

            q_mod = _get_submod(layer, "self_attn.q_proj")
            k_mod = _get_submod(layer, "self_attn.k_proj")
            v_mod = _get_submod(layer, "self_attn.v_proj")
            o_mod = _get_submod(layer, "self_attn.o_proj")
            gate_mod = _get_submod(layer, "mlp.gate_proj")
            up_mod = _get_submod(layer, "mlp.up_proj")
            down_mod = _get_submod(layer, "mlp.down_proj")

            # Search all 4 AWQ stage scales on FP16 weights (if bits >= 16, use 4-bit proxy to test non-trivial absorption)
            bits_search = 4 if bits >= 16 else bits
            _, s_qkv, loss_qkv = _search_awq_stage_scale(
                x_samp["qkv"],
                x_abs["qkv"],
                [q_mod.weight.data.float(), k_mod.weight.data.float(), v_mod.weight.data.float()],
                bits=bits_search,
                gsize=gsize,
                n_alpha=n_alpha,
            )
            s_kv, s_o, loss_o = _search_awq_stage_scale(
                x_samp["o"],
                x_abs["o"],
                [o_mod.weight.data.float()],
                bits=bits_search,
                gsize=gsize,
                n_alpha=n_alpha,
                num_kv_heads=num_kv_heads,
                kv_repeat=kv_repeat,
                head_dim=head_dim,
            )
            _, s_gate_up, loss_gu = _search_awq_stage_scale(
                x_samp["gate_up"],
                x_abs["gate_up"],
                [gate_mod.weight.data.float(), up_mod.weight.data.float()],
                bits=bits_search,
                gsize=gsize,
                n_alpha=n_alpha,
            )
            _, s_down, loss_down = _search_awq_stage_scale(
                x_samp["down"],
                x_abs["down"],
                [down_mod.weight.data.float()],
                bits=bits_search,
                gsize=gsize,
                n_alpha=n_alpha,
            )
            stage_losses.append(dict(layer=li, qkv=loss_qkv, o=loss_o, gate_up=loss_gu, down=loss_down))

            # Exact FP16-equivalent scale absorption BEFORE quantization
            if hasattr(layer, "input_layernorm") and hasattr(layer.input_layernorm, "weight"):
                ln1 = layer.input_layernorm.weight
                ln1.data.copy_((ln1.data.float() / s_qkv).to(ln1.dtype))
            for m in (q_mod, k_mod, v_mod):
                m.weight.data.copy_((m.weight.data.float() * s_qkv.unsqueeze(0)).to(m.weight.dtype))

            s_kv_flat = s_kv.reshape(-1)
            v_mod.weight.data.copy_((v_mod.weight.data.float() / s_kv_flat.unsqueeze(1)).to(v_mod.weight.dtype))
            if v_mod.bias is not None:
                v_mod.bias.data.copy_((v_mod.bias.data.float() / s_kv_flat).to(v_mod.bias.dtype))
            o_mod.weight.data.copy_((o_mod.weight.data.float() * s_o.unsqueeze(0)).to(o_mod.weight.dtype))

            if hasattr(layer, "post_attention_layernorm") and hasattr(layer.post_attention_layernorm, "weight"):
                ln2 = layer.post_attention_layernorm.weight
                ln2.data.copy_((ln2.data.float() / s_gate_up).to(ln2.dtype))
            for m in (gate_mod, up_mod):
                m.weight.data.copy_((m.weight.data.float() * s_gate_up.unsqueeze(0)).to(m.weight.dtype))

            up_mod.weight.data.copy_((up_mod.weight.data.float() / s_down.unsqueeze(1)).to(up_mod.weight.dtype))
            if up_mod.bias is not None:
                up_mod.bias.data.copy_((up_mod.bias.data.float() / s_down).to(up_mod.bias.dtype))
            down_mod.weight.data.copy_((down_mod.weight.data.float() * s_down.unsqueeze(0)).to(down_mod.weight.dtype))

            # Group-128 quantization (+ optional clipping) AFTER scale absorption
            if bits < 16:
                eff_x = {
                    "self_attn.q_proj": x_samp["qkv"] / s_qkv.unsqueeze(0),
                    "self_attn.k_proj": x_samp["qkv"] / s_qkv.unsqueeze(0),
                    "self_attn.v_proj": x_samp["qkv"] / s_qkv.unsqueeze(0),
                    "self_attn.o_proj": x_samp["o"] / s_o.unsqueeze(0),
                    "mlp.gate_proj": x_samp["gate_up"] / s_gate_up.unsqueeze(0),
                    "mlp.up_proj": x_samp["gate_up"] / s_gate_up.unsqueeze(0),
                    "mlp.down_proj": x_samp["down"] / s_down.unsqueeze(0),
                }
                for pname in PROJ_NAMES:
                    mod = _get_submod(layer, pname)
                    w_abs = mod.weight.data.float()
                    q_w = _clip_and_quantize_awq_weight(
                        w_abs, eff_x[pname], bits=bits, gsize=gsize, clip_weights=clip_weights
                    )
                    rel = (q_w - w_abs).norm().item() / max(w_abs.norm().item(), 1e-8)
                    rel_errs.append(rel)
                    mod.weight.data.copy_(q_w.to(mod.weight.dtype))

            # Pass 2: propagate quantized layer outputs
            for i in range(0, n_seq, eff_bs):
                o = layer(inps[i : i + eff_bs].to(dev), *layer_args, **layer_kwargs)
                o = o[0] if isinstance(o, tuple) else o
                outs[i : i + eff_bs] = o.detach().cpu()

            layer.to("cpu")
            inps, outs = outs, inps
            del act_sum, act_samples, x_abs, x_samp
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (li + 1) % 9 == 0 or li == n_layers - 1:
                print(
                    f"[AWQ-{bits}b bs={eff_bs}] layer {li + 1}/{n_layers} done ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    del inps, outs, layer_args, layer_kwargs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return dict(
        method=f"AWQ{bits}_g{gsize}",
        bits=bits,
        group_size=gsize,
        seconds=round(time.monotonic() - t0, 2),
        n_projs=len(rel_errs),
        mean_rel_frob=round(sum(rel_errs) / max(len(rel_errs), 1), 6),
        clip_weights=bool(clip_weights),
        n_alpha=int(n_alpha),
    )


def _compute_hinv_u(H_fp32):
    import torch

    n = H_fp32.shape[0]
    H = H_fp32.clone()
    dead = torch.diag(H) <= 0
    if dead.any():
        H[dead, dead] = 1.0
    mean_d = torch.diag(H).mean().item()
    diag_idx = torch.arange(n, device=H.device)

    Hinv_U = None
    used_damp = None
    for damp_frac in (0.01, 0.05, 0.1, 0.2):
        H_try = H.clone()
        H_try[diag_idx, diag_idx] += damp_frac * max(mean_d, 1e-8)
        try:
            L = torch.linalg.cholesky(H_try)
            Hinv = torch.cholesky_inverse(L)
            Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
            used_damp = damp_frac
            del L, Hinv, H_try
            break
        except RuntimeError:
            del H_try
            continue

    if Hinv_U is None:
        H64 = H.double()
        H64[diag_idx, diag_idx] += 0.1 * max(mean_d, 1e-8)
        L = torch.linalg.cholesky(H64)
        Hinv = torch.cholesky_inverse(L)
        Hinv_U = torch.linalg.cholesky(Hinv, upper=True).float()
        used_damp = 0.1
        del H64, L, Hinv

    del H
    return Hinv_U, dead, used_damp


def _gptq_quant_stage(W_list_fp32, H_fp32, bits: int, gsize: int = 128, bsize: int = 128):
    import torch

    maxq = (1 << bits) - 1
    n = H_fp32.shape[0]
    row_sizes = [int(w.shape[0]) for w in W_list_fp32]
    Hinv_U, dead, used_damp = _compute_hinv_u(H_fp32)

    W = torch.cat([w.clone() for w in W_list_fp32], dim=0) if len(W_list_fp32) > 1 else W_list_fp32[0].clone()
    if dead.any():
        W[:, dead] = 0.0

    Q = torch.zeros_like(W)
    scale = zero = None
    for i1 in range(0, n, bsize):
        i2 = min(i1 + bsize, n)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_U[i1:i2, i1:i2]
        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % gsize == 0:
                g1 = min(col_idx + gsize, n)
                W_g = torch.cat([W1[:, j:], W[:, i2:g1]], dim=1) if g1 > i2 else W1[:, j : j + (g1 - col_idx)]
                xmin = torch.minimum(W_g.amin(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
                xmax = torch.maximum(W_g.amax(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
                scale = ((xmax - xmin) / maxq).clamp(min=1e-8).squeeze(1)
                zero = torch.round(-xmin.squeeze(1) / scale)
            w = W1[:, j]
            d = Hinv1[j, j].clamp(min=1e-8)
            q = scale * (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero)
            Q1[:, j] = q
            err = (w - q) / d
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1 :].addr_(err, Hinv1[j, j + 1 :], alpha=-1.0)
        Q[:, i1:i2] = Q1
        if i2 < n:
            W[:, i2:] -= Err1 @ Hinv_U[i1:i2, i2:]

    Q_list = list(torch.split(Q, row_sizes, dim=0)) if len(row_sizes) > 1 else [Q]
    del Hinv_U, W, Q, dead
    return Q_list, used_damp


def apply_quarot_layerwise(
    model_cpu,
    calib_ids,
    bits: int,
    gsize: int = 128,
    dev: str = "cuda:0",
    batch_size: int = 8,
    use_gptq: bool = False,
    seed: int = SEED,
    quarot_mode: str = "input",
):
    """Exact Paley-Kronecker QuaRot (Hessian-free RTN by default, or rotated GPTQ when use_gptq=True)."""
    import torch

    if quarot_mode not in ("input", "two_sided"):
        raise ValueError(f"Unsupported quarot_mode: {quarot_mode}")
    if use_gptq and quarot_mode != "input":
        raise ValueError("use_gptq=True currently supports only quarot_mode='input'")

    t0 = time.monotonic()
    rel_errs = []

    with torch.no_grad():
        if not use_gptq:
            n_layers = len(model_cpu.model.layers)
            for li, layer in enumerate(model_cpu.model.layers):
                layer.to(dev)
                for proj_idx, pname in enumerate(PROJ_NAMES):
                    mod = _get_submod(layer, pname)
                    W = mod.weight.data.float()
                    d_in = int(W.shape[1])
                    d, factor_mats = make_randomized_hadamard_params(d_in, seed, li, proj_idx, dev)
                    W_rot = apply_kronecker_hadamard_torch(W * d.unsqueeze(0), factor_mats, transpose=False)

                    if quarot_mode == "two_sided":
                        d_out = int(W.shape[0])
                        d_o, mats_o = make_randomized_hadamard_params(d_out, seed + 17, li, proj_idx, dev)
                        W_rot2 = apply_kronecker_hadamard_torch(
                            (W_rot * d_o.unsqueeze(1)).t(), mats_o, transpose=False
                        ).t()
                        Q_rot2 = _quant_dequant_matrix_rtn(W_rot2, bits=bits, gsize=gsize) if bits < 16 else W_rot2
                        Q_rot = (
                            apply_kronecker_hadamard_torch(Q_rot2.t(), mats_o, transpose=True).t() * d_o.unsqueeze(1)
                        )
                    else:
                        Q_rot = _quant_dequant_matrix_rtn(W_rot, bits=bits, gsize=gsize) if bits < 16 else W_rot

                    W_eff = apply_kronecker_hadamard_torch(Q_rot, factor_mats, transpose=True) * d.unsqueeze(0)
                    rel = (W_eff - W).norm().item() / max(W.norm().item(), 1e-8)
                    rel_errs.append(rel)
                    mod.weight.data.copy_(W_eff.to(mod.weight.dtype))
                layer.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (li + 1) % 9 == 0 or li == n_layers - 1:
                    print(
                        f"[QuaRot-{bits}b mode={quarot_mode}] layer {li + 1}/{n_layers} done ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
        else:
            assert calib_ids is not None, "calib_ids required when use_gptq=True"
            n_seq, _seqlen = calib_ids.shape
            inps, eff_bs, layer_args, layer_kwargs = _capture_layer0_inputs(
                model_cpu, calib_ids, dev=dev, batch_size=batch_size
            )
            outs = torch.zeros_like(inps)
            n_layers = len(model_cpu.model.layers)

            for li, layer in enumerate(model_cpu.model.layers):
                layer.to(dev)
                stage_H = {}
                stage_ns = {}
                handles = []
                for hook_pname, _group_names in GPTQ_STAGES:
                    hook_mod = _get_submod(layer, hook_pname)
                    d_in = hook_mod.in_features
                    stage_H[hook_pname] = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
                    stage_ns[hook_pname] = 0

                    def make_hook(key):
                        H_buf = stage_H[key]

                        def hook(_mod, inp, _out):
                            x = inp[0].detach()
                            x2 = x.reshape(-1, x.shape[-1])
                            stage_ns[key] += int(x2.shape[0])
                            if getattr(x2, "is_cuda", False):
                                for c0 in range(0, x2.shape[0], 2048):
                                    xc = x2[c0 : c0 + 2048].float()
                                    sc = xc.abs().amax().clamp(min=1e-6)
                                    xh = (xc / sc).half()
                                    H_buf.add_((xh.t() @ xh).float(), alpha=float(sc * sc))
                            else:
                                x2f = x2.float()
                                H_buf.addmm_(x2f.t(), x2f)

                        return hook

                    handles.append(hook_mod.register_forward_hook(make_hook(hook_pname)))

                for i in range(0, n_seq, eff_bs):
                    _ = layer(inps[i : i + eff_bs].to(dev), *layer_args, **layer_kwargs)
                for hnd in handles:
                    hnd.remove()

                for st_idx, (hook_pname, group_names) in enumerate(GPTQ_STAGES):
                    H_s = stage_H.pop(hook_pname)
                    H_s.mul_(2.0 / max(stage_ns[hook_pname], 1))
                    d_in = int(H_s.shape[0])
                    d, factor_mats = make_randomized_hadamard_params(d_in, seed, li, st_idx, dev)

                    # Rotate shared Hessian: H_rot = R^T H_s R
                    H_scaled = (d.unsqueeze(1) * H_s) * d.unsqueeze(0)
                    H_right = apply_kronecker_hadamard_torch(H_scaled, factor_mats, transpose=False)
                    H_rot = apply_kronecker_hadamard_torch(H_right.t(), factor_mats, transpose=False).t()
                    H_rot = 0.5 * (H_rot + H_rot.t())
                    del H_s, H_scaled, H_right

                    mods = [_get_submod(layer, pn) for pn in group_names]
                    W_orig_list = [m.weight.data.float() for m in mods]
                    W_rot_list = [
                        apply_kronecker_hadamard_torch(w * d.unsqueeze(0), factor_mats, transpose=False)
                        for w in W_orig_list
                    ]
                    if bits < 16:
                        Q_rot_list, _ = _gptq_quant_stage(W_rot_list, H_rot, bits=bits, gsize=gsize, bsize=128)
                    else:
                        Q_rot_list = W_rot_list
                    del H_rot

                    for m, W_orig, Q_rot in zip(mods, W_orig_list, Q_rot_list):
                        W_eff = apply_kronecker_hadamard_torch(Q_rot, factor_mats, transpose=True) * d.unsqueeze(0)
                        rel = (W_eff - W_orig).norm().item() / max(W_orig.norm().item(), 1e-8)
                        rel_errs.append(rel)
                        m.weight.data.copy_(W_eff.to(m.weight.dtype))

                    del W_orig_list, W_rot_list, Q_rot_list
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                for i in range(0, n_seq, eff_bs):
                    o = layer(inps[i : i + eff_bs].to(dev), *layer_args, **layer_kwargs)
                    o = o[0] if isinstance(o, tuple) else o
                    outs[i : i + eff_bs] = o.detach().cpu()

                layer.to("cpu")
                inps, outs = outs, inps
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (li + 1) % 9 == 0 or li == n_layers - 1:
                    print(
                        f"[QuaRot-GPTQ-{bits}b bs={eff_bs}] layer {li + 1}/{n_layers} done ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

            del inps, outs, layer_args, layer_kwargs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    method_tag = f"QuaRot{bits}_GPTQ_g{gsize}" if use_gptq else f"QuaRot{bits}_g{gsize}"
    return dict(
        method=method_tag,
        bits=bits,
        group_size=gsize,
        use_gptq=bool(use_gptq),
        quarot_mode=quarot_mode,
        seconds=round(time.monotonic() - t0, 2),
        n_projs=len(rel_errs),
        mean_rel_frob=round(sum(rel_errs) / max(len(rel_errs), 1), 6),
    )


def _ref_cache_is_valid(split_dir: Path, expected_key: dict, expected_n_batches: int) -> bool:
    meta_p = split_dir / "meta.json"
    if not meta_p.exists():
        return False
    try:
        meta = json.loads(meta_p.read_text(encoding="utf8"))
    except Exception:
        return False
    if meta.get("cache_key") != expected_key:
        return False
    if int(meta.get("n_batches", -1)) != int(expected_n_batches):
        return False
    return all((split_dir / f"batch_{b_idx:04d}.pt").exists() for b_idx in range(expected_n_batches))


def cache_ref_logprobs(
    model_ref,
    chunks_cpu,
    ref_cache_dir: Path,
    batch_size: int = 4,
    dev: str = "cuda:0",
    cache_key: dict | None = None,
):
    """Precompute and stream-save FP16 reference log-probs per batch to disk for 1x-GPU KL evaluation."""
    import torch
    import torch.nn.functional as F

    cdir = Path(ref_cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    for old_p in cdir.glob("batch_*.pt"):
        old_p.unlink(missing_ok=True)
    (cdir / "meta.json").unlink(missing_ok=True)

    total_nll = 0.0
    total_tokens = 0
    nan_batches = 0
    n, seqlen = chunks_cpu.shape
    n_batches = (n + batch_size - 1) // batch_size

    with torch.inference_mode():
        for b_idx, i in enumerate(range(0, n, batch_size)):
            x = chunks_cpu[i : i + batch_size]
            logits_0 = model_ref(input_ids=x.to(dev), use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits_0).all():
                nan_batches += 1
            log_p_0 = F.log_softmax(logits_0, dim=-1)
            del logits_0
            targets = x[:, 1:].to(dev)
            total_nll += F.nll_loss(log_p_0.reshape(-1, log_p_0.shape[-1]), targets.reshape(-1), reduction="sum").item()
            total_tokens += int(targets.numel())
            torch.save(log_p_0.half().cpu(), cdir / f"batch_{b_idx:04d}.pt")
            del log_p_0

    ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
    meta = dict(
        ppl=round(ppl, 4),
        kl_nats=0.0,
        tokens=total_tokens,
        nan_batches=nan_batches,
        batch_size=int(batch_size),
        n_chunks=int(n),
        seqlen=int(seqlen),
        n_batches=int(n_batches),
    )
    if cache_key is not None:
        meta["cache_key"] = cache_key
    (cdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return meta


def eval_ppl_and_kl(
    model_cand_gpu,
    model_ref_gpu,
    chunks_cpu,
    batch_size: int = 4,
    ref_cache_dir: Path | None = None,
    cand_dev: str = "cuda:0",
    ref_dev: str = "cuda:1",
):
    """Exact full-vocab D_KL(P_FP16 || P_cand) + PPL via dual-GPU OR single-GPU cached log-probs.

    Preserves `del logits_q` before `log_p_0 =` so peak logits memory is never doubled.
    """
    import torch
    import torch.nn.functional as F

    total_nll = 0.0
    total_kl = 0.0
    total_tokens = 0
    nan_logits = 0
    n, seqlen = chunks_cpu.shape
    n_batches = (n + batch_size - 1) // batch_size
    cdir = Path(ref_cache_dir) if ref_cache_dir is not None else None
    has_cache = (
        cdir is not None
        and cdir.exists()
        and all((cdir / f"batch_{b_idx:04d}.pt").exists() for b_idx in range(n_batches))
    )
    has_ref = (model_ref_gpu is not None) or has_cache

    with torch.inference_mode():
        for b_idx, i in enumerate(range(0, n, batch_size)):
            x = chunks_cpu[i : i + batch_size]
            logits_q = model_cand_gpu(input_ids=x.to(cand_dev), use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits_q).all():
                nan_logits += 1
            log_p_q = F.log_softmax(logits_q, dim=-1)
            del logits_q
            targets = x[:, 1:].to(cand_dev)
            nll = F.nll_loss(log_p_q.reshape(-1, log_p_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
            total_nll += nll
            total_tokens += int(targets.numel())
            if model_ref_gpu is not None:
                logits_0 = model_ref_gpu(input_ids=x.to(ref_dev), use_cache=False).logits[:, :-1, :].float()
                if not torch.isfinite(logits_0).all():
                    nan_logits += 1
                log_p_0 = F.log_softmax(logits_0, dim=-1).to(cand_dev)
                del logits_0
                kl = F.kl_div(log_p_q, log_p_0, log_target=True, reduction="sum").item()
                total_kl += kl
                del log_p_0
            elif has_cache:
                log_p_0 = torch.load(cdir / f"batch_{b_idx:04d}.pt", weights_only=True).to(cand_dev).float()
                kl = F.kl_div(log_p_q, log_p_0, log_target=True, reduction="sum").item()
                total_kl += kl
                del log_p_0
            del log_p_q

    expected_tokens = n * (seqlen - 1)
    assert total_tokens == expected_tokens, f"Expected {expected_tokens} predictions, got {total_tokens}"
    ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
    kl_nats = round(total_kl / max(total_tokens, 1), 6) if has_ref else None
    return dict(ppl=round(ppl, 4), kl_nats=kl_nats, tokens=total_tokens, nan_batches=nan_logits)


def _save_fake_quant_checkpoint(model_cand, tok, snap_dir: Path, out_ckpt: Path, emb_hash_orig: str):
    if getattr(getattr(model_cand, "config", None), "tie_word_embeddings", True):
        assert (
            model_cand.model.embed_tokens.weight.data_ptr() == model_cand.lm_head.weight.data_ptr()
        ), "tie_word_embeddings broken!"
    assert (
        digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes()) == emb_hash_orig
    ), "embed_tokens modified!"

    if out_ckpt.exists():
        shutil.rmtree(out_ckpt)
    out_ckpt.mkdir(parents=True, exist_ok=True)
    model_cand.save_pretrained(out_ckpt, safe_serialization=True)
    tok.save_pretrained(out_ckpt)
    cfg_src = snap_dir / "config.json"
    if cfg_src.exists():
        shutil.copy2(cfg_src, out_ckpt / "config.json")


def _load_think_canary_chunks(tok, cal_prompts_path: Path, n_chunks: int, seqlen: int, bos_id, bos_parity: bool):
    data = json.loads(cal_prompts_path.read_text(encoding="utf8"))
    texts = []
    for key in ("canary_cot", "canary_math", "canary_mmlu", "cal_math", "cal_mmlu"):
        rows = data.get(key, [])
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict):
                    txt = r.get("full_text") or r.get("response") or r.get("problem") or r.get("question") or ""
                else:
                    txt = str(r)
                if txt.strip():
                    texts.append(txt.strip())
    if not texts:
        return None
    import torch

    chunks = _build_token_chunks_from_texts(
        tok, texts, n_chunks=n_chunks, seq_len=seqlen, bos_token_id=bos_id, bos_parity=bos_parity
    )
    return torch.tensor(chunks, dtype=torch.long)


def run_quant(args):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    method = args.method.lower()
    bits = 3 if "3" in method else 4
    use_gptq = bool(args.use_gptq or ("gptq" in method))
    if method.startswith("quarot") and use_gptq and args.quarot_mode != "input":
        raise ValueError("use_gptq=True currently supports only quarot_mode='input'")

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.model_dir and Path(args.model_dir).exists():
        snap = Path(args.model_dir)
    else:
        snap = Path(
            snapshot_download(
                args.model_id,
                revision=args.revision,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja", "*.model"],
            )
        )

    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    bos_applied, bos_id = detect_chat_template_bos(tok)
    eff_bos_parity = bool(args.bos_parity and bos_applied and bos_id is not None)

    wiki_train_p = Path(args.wiki_train) if args.wiki_train else _download_file(WIKI_TRAIN_URL, tmp_dir / "wiki_train.parquet")
    c4_val_p = Path(args.c4_val) if args.c4_val else _download_file(C4_VAL_URL, tmp_dir / "c4_val.json.gz")

    calib_list = _build_token_chunks_from_texts(
        tok,
        _read_parquet_texts(wiki_train_p),
        n_chunks=args.n_cal_chunks,
        seq_len=args.cal_seqlen,
        bos_token_id=bos_id,
        bos_parity=eff_bos_parity,
    )
    calib_ids = torch.tensor(calib_list, dtype=torch.long)
    c4_eval = build_c4_chunks_with_bos_parity(
        tok,
        c4_val_p,
        n_chunks=args.eval_chunks,
        seqlen=args.eval_seqlen,
        bos_token_id=bos_id,
        bos_parity=eff_bos_parity,
        as_tensor=True,
    )
    wiki_eval = None
    if args.wiki_test or args.eval_wiki:
        wiki_test_p = Path(args.wiki_test) if args.wiki_test else _download_file(WIKI_TEST_URL, tmp_dir / "wiki_test.parquet")
        wiki_eval = torch.tensor(
            _build_token_chunks_from_texts(
                tok,
                _read_parquet_texts(wiki_test_p),
                n_chunks=args.eval_chunks,
                seq_len=args.eval_seqlen,
                bos_token_id=bos_id,
                bos_parity=eff_bos_parity,
            ),
            dtype=torch.long,
        )

    think_eval = None
    if args.cal_prompts and Path(args.cal_prompts).exists():
        think_eval = _load_think_canary_chunks(
            tok, Path(args.cal_prompts), args.eval_chunks, args.eval_seqlen, bos_id, eff_bos_parity
        )

    n_gpus = torch.cuda.device_count()
    ref_cache_root = Path(args.ref_cache_dir) if args.ref_cache_dir else (tmp_dir / "ref_lp_cache")
    model_ref = AutoModelForCausalLM.from_pretrained(
        snap,
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 1 if n_gpus >= 2 else 0},
    ).eval()

    if n_gpus < 2:
        # 1x GPU: precompute reference log-probs on cuda:0 and free model_ref before loading cand
        def _maybe_cache(split_name: str, chunks_tensor):
            split_dir = ref_cache_root / split_name
            n_ch, slen = int(chunks_tensor.shape[0]), int(chunks_tensor.shape[1])
            n_batches = (n_ch + args.eval_batch_size - 1) // args.eval_batch_size
            key = dict(
                model_id=str(args.model_id),
                model_dir=str(args.model_dir) if args.model_dir else None,
                revision=str(args.revision),
                n_chunks=n_ch,
                seqlen=slen,
                batch_size=int(args.eval_batch_size),
                eff_bos_parity=bool(eff_bos_parity),
                bos_id=bos_id,
            )
            if not _ref_cache_is_valid(split_dir, key, n_batches):
                cache_ref_logprobs(
                    model_ref,
                    chunks_tensor,
                    split_dir,
                    batch_size=args.eval_batch_size,
                    dev="cuda:0",
                    cache_key=key,
                )

        _maybe_cache("c4", c4_eval)
        if think_eval is not None:
            _maybe_cache("think_canary", think_eval)
        if wiki_eval is not None:
            _maybe_cache("wiki", wiki_eval)
        del model_ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model_ref_gpu = None
    else:
        model_ref_gpu = model_ref

    model_cand = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
    ).eval()
    emb_hash_orig = digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())

    if method.startswith("awq"):
        q_stats = apply_awq_layerwise(
            model_cand,
            calib_ids,
            bits=bits,
            gsize=args.gsize,
            dev="cuda:0",
            batch_size=args.batch_size,
            n_alpha=args.n_alpha,
            clip_weights=not args.no_clip,
        )
    elif method.startswith("quarot"):
        q_stats = apply_quarot_layerwise(
            model_cand,
            calib_ids if use_gptq else None,
            bits=bits,
            gsize=args.gsize,
            dev="cuda:0",
            batch_size=args.batch_size,
            use_gptq=use_gptq,
            seed=args.seed,
            quarot_mode=args.quarot_mode,
        )
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    if args.out_ckpt:
        _save_fake_quant_checkpoint(model_cand, tok, snap, Path(args.out_ckpt), emb_hash_orig)

    model_cand.to("cuda:0")
    c4_res = eval_ppl_and_kl(
        model_cand,
        model_ref_gpu,
        c4_eval,
        batch_size=args.eval_batch_size,
        ref_cache_dir=None if model_ref_gpu is not None else (ref_cache_root / "c4"),
        cand_dev="cuda:0",
        ref_dev="cuda:1",
    )
    think_res = (
        eval_ppl_and_kl(
            model_cand,
            model_ref_gpu,
            think_eval,
            batch_size=args.eval_batch_size,
            ref_cache_dir=None if model_ref_gpu is not None else (ref_cache_root / "think_canary"),
            cand_dev="cuda:0",
            ref_dev="cuda:1",
        )
        if think_eval is not None
        else dict(ppl=None, kl_nats=None, tokens=0, nan_batches=0)
    )
    wiki_res = (
        eval_ppl_and_kl(
            model_cand,
            model_ref_gpu,
            wiki_eval,
            batch_size=args.eval_batch_size,
            ref_cache_dir=None if model_ref_gpu is not None else (ref_cache_root / "wiki"),
            cand_dev="cuda:0",
            ref_dev="cuda:1",
        )
        if wiki_eval is not None
        else None
    )

    layer_bits = [
        (int(_get_submod(layer, pn).weight.numel()), float(bits))
        for layer in model_cand.model.layers
        for pn in PROJ_NAMES
    ]
    avg_bits = round(compute_avg_bits(layer_bits), 4)
    variant_name = q_stats["method"]
    audit = dict(
        method=variant_name,
        model_id=args.model_id,
        revision=args.revision,
        bits=bits,
        group_size=args.gsize,
        avg_bits=avg_bits,
        effective_bits_g128_meta=round(avg_bits + 32.0 / args.gsize, 4),
        quant_seconds=round(time.monotonic() - t0, 2),
        bos_parity=bool(args.bos_parity),
        bos_applied=eff_bos_parity,
        bos_token_id=bos_id,
        stats=q_stats,
        c4=c4_res,
        think_kl_canary=think_res,
    )
    if wiki_res is not None:
        audit["wiki"] = wiki_res
    audit["variants"] = {
        variant_name: dict(
            method=variant_name,
            avg_bits=avg_bits,
            stats=q_stats,
            c4=c4_res,
            think_kl_canary=think_res,
            **({"wiki": wiki_res} if wiki_res is not None else {}),
        )
    }
    audit_path = out_dir / "quant_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(f"[ptq_sota DONE] {variant_name} c4={c4_res} think_kl={think_res} -> {audit_path}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pure-PyTorch SOTA PTQ: AWQ & Paley-Kronecker QuaRot")
    ap.add_argument(
        "--method",
        required=True,
        choices=["awq3", "awq4", "quarot3", "quarot4", "quarot3_gptq", "quarot4_gptq"],
    )
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out-ckpt", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", default="/tmp/ptq_sota_tmp")
    ap.add_argument("--ref-cache-dir", default=None)
    ap.add_argument("--cal-prompts", default=None)
    ap.add_argument("--wiki-train", default=None)
    ap.add_argument("--wiki-test", default=None)
    ap.add_argument("--c4-val", default=None)
    ap.add_argument("--eval-wiki", action="store_true")
    ap.add_argument("--n-cal-chunks", type=int, default=128)
    ap.add_argument("--cal-seqlen", type=int, default=2048)
    ap.add_argument("--eval-chunks", type=int, default=64)
    ap.add_argument("--eval-seqlen", type=int, default=512)
    ap.add_argument("--gsize", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--n-alpha", type=int, default=21)
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--quarot-mode", choices=["input", "two_sided"], default="input")
    ap.add_argument("--use-gptq", action="store_true")
    ap.add_argument("--bos-parity", dest="bos_parity", action="store_true", default=True)
    ap.add_argument("--no-bos-parity", dest="bos_parity", action="store_false")
    ap.add_argument("--seed", type=int, default=SEED)
    return ap


def main():
    args = build_arg_parser().parse_args()
    run_quant(args)


if __name__ == "__main__":
    main()
