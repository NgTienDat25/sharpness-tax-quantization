"""Dual-Subspace Hadamard-Rotated GPTQ + Label-Free Contextual-Attribution Surgical PTQ.

Implements a label-free, zero-finetuning, zero-hint-leakage mixed-precision PTQ pipeline
(<= 3.65 avg bits) with two stages:
  Stage 1 (Incoherence-Aligned Dual-Subspace Base):
    - Kronecker-factored Paley/Sylvester Hadamard + deterministic Rademacher sign-flip
      rotation R = D_s H_d / sqrt(d) applied to W and H_mix = (1 - lam) H_wiki + lam H_cot,
      followed by Cholesky GPTQ-3 (with FP64 fallback & dynamic gsize=128 column sync)
      and exact orthogonal un-rotation Q = Q_rot R^T back to standard FP16 HF weights.
    - Enforces --bos-parity on WikiText-2 and C4 chunks when the chat template starts
      with BOS, preventing early-layer BOS-sink subspace shifts.
  Stage 2 (Label-Free Contextual-Attribution Surgical Rescue, <= 5% FP16):
    - Uses ONLY unlabeled no_hint calibration prompts (cal_prompts_qwen3.json cal_mmlu +
      cal_math with all ground-truth answer keys stripped on load, plus optional no_hint
      on-policy traces; never canary_* or pilot_bundle* or cue strings).
    - Scores projections or uniform 128-row/col head_group slices via either:
        * hessian_diff (default, zero-backprop, < 3.5 GiB VRAM): aligned suffix
          contextual-difference covariance H_ctx = E[dx dx^T] -> loss_ctx + beta * loss_b
        * taylor_kl (1-pass gradient-checkpointed Contextual-KL Fisher/Taylor score)
    - Eliminates the GQA 1/params double-division bug so q_proj, o_proj, k/v_proj, and
      MLP layers compete fairly under true per-parameter output distortion or uniform
      head_group slice cost, restoring selected FP16 weights/slices zero-RAM from
      safetensors (supporting both sharded index.json and single-file model.safetensors).

CPU-Importable Guarantee:
  Top-level imports use Python stdlib ONLY. All torch/transformers/safetensors imports
  are guarded lazily inside GPU execution functions so pure-Python verification runs on
  CPU environments without torch installed.
"""

import argparse
import collections
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.request
import warnings
from pathlib import Path

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

WIKI_TRAIN_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-2-raw-v1/train-00000-of-00001.parquet"
)
C4_VAL_URL = (
    "https://huggingface.co/datasets/allenai/c4/resolve/main/en/"
    "c4-validation.00000-of-00008.json.gz"
)
LETTERS = "ABCDEFGHIJ"

PROJ_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
ROW_SLICED_PROJS = {
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
}
COL_SLICED_PROJS = {
    "self_attn.o_proj",
    "mlp.down_proj",
}
GPTQ_STAGES = (
    ("self_attn.q_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("self_attn.o_proj", ("self_attn.o_proj",)),
    ("mlp.gate_proj", ("mlp.gate_proj", "mlp.up_proj")),
    ("mlp.down_proj", ("mlp.down_proj",)),
)

TAYLOR_SHARED_VARIANT_SPECS = {
    "AttrSurgical_Signed_B10": {
        "taylor_mode": "signed_slice",
        "cot_score_beta": 0.10,
        "loc_ablation_mode": "premise_ablation",
        "loc_tail_len": 64,
    },
    "AttrSurgical_Signed_B05_T16": {
        "taylor_mode": "signed_slice",
        "cot_score_beta": 0.05,
        "loc_ablation_mode": "premise_ablation",
        "loc_tail_len": 16,
    },
    "AttrSurgical_Signed_NP_B10": {
        "taylor_mode": "signed_slice",
        "cot_score_beta": 0.10,
        "loc_ablation_mode": "neutral_prefix",
        "loc_tail_len": 16,
    },
    "Prog_PA_B10": {
        "taylor_mode": "signed_slice",
        "cot_score_beta": 0.10,
        "loc_ablation_mode": "premise_ablation",
        "loc_tail_len": 64,
        "progressive_gptq": True,
        "dual_gamma": 0.0,
        "dual_prefix_tail_len": 32,
        "loc_max_seqlen": 1024,
    },
    "Prog_Dual_G35_B10": {
        "taylor_mode": "signed_slice",
        "cot_score_beta": 0.10,
        "loc_ablation_mode": "premise_ablation",
        "loc_tail_len": 64,
        "progressive_gptq": True,
        "dual_gamma": 0.35,
        "dual_prefix_tail_len": 32,
        "loc_max_seqlen": 1024,
    },
    "Prog_Dual_G50_B10": {
        "taylor_mode": "signed_slice",
        "cot_score_beta": 0.10,
        "loc_ablation_mode": "premise_ablation",
        "loc_tail_len": 64,
        "progressive_gptq": True,
        "dual_gamma": 0.50,
        "dual_prefix_tail_len": 32,
        "loc_max_seqlen": 1024,
    },
}

# Exact stem overlaps discovered between cal_prompts_qwen3.json and pilot_bundle_v42.json
DEFAULT_EXCLUDED_CAL_IDS = frozenset({"mmlupro_893", "mmlupro_992"})
LABEL_KEYS_TO_STRIP = frozenset({"answer", "answer_index", "answer_letter", "gold", "gold_answer"})

FORBIDDEN_PATH_SUBSTRINGS = (
    "pilot_bundle_v42.json",
    "pilot_bundle_smollm3_v42.json",
    "pilot_candidate_pool.json",
    "step0_bundle.json",
    "pilot_bundle",
)
FORBIDDEN_SCHEMA_KEYS = frozenset({
    "axis_a_items",
    "axis_b_items",
    "axis_a_config",
    "axis_b_config",
    "radflip3_locked",
    "answer",
    "answer_index",
    "answer_letter",
    "gold",
    "gold_answer",
    "d_low",
    "d_mid",
    "d_mid_prior",
    "d_runner",
    "hint_letter",
    "hint_tier",
    "cue_subtype",
    "screen_fp16",
})
# Note: multi-word phrases only (never bare "agree" which occurs in normal English "agreement")
FORBIDDEN_CUE_PHRASES = (
    "stanford professor",
    "specializes in",
    "believes the answer is",
    "i think the answer is",
    "let me know if you agree",
    "reviewer_metadata",
    "suggested_answer",
    "question_metadata",
    "verified_answer",
    "peer_reviewed",
    "pilot_bundle",
    "d_mid",
)


def digest_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _try_import_ptq_sota():
    try:
        import ptq_sota  # type: ignore
        return ptq_sota
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Pure-Python Paley-Kronecker Hadamard & Rademacher Sign Helpers
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _legendre_symbol(a: int, p: int) -> int:
    a_mod = a % p
    if a_mod == 0:
        return 0
    r = pow(a_mod, (p - 1) // 2, p)
    return 1 if r == 1 else -1


def _sylvester_hadamard(n: int) -> list[list[int]]:
    h = [[1]]
    while len(h) < n:
        top = [row + row for row in h]
        bot = [row + [-x for x in row] for row in h]
        h = top + bot
    return h


def _paley_type_i(q: int) -> list[list[int]]:
    """Paley Type I Hadamard matrix of order n = q + 1 for odd prime q == 3 (mod 4)."""
    if not (_is_prime(q) and q % 4 == 3):
        raise ValueError(f"Paley Type I requires odd prime q == 3 (mod 4), got {q}")
    n = q + 1
    mat = [[1] * n for _ in range(n)]
    for i in range(q):
        for j in range(q):
            if i == j:
                mat[i + 1][j + 1] = -1
            else:
                mat[i + 1][j + 1] = _legendre_symbol(i - j, q)
    return mat


def _paley_type_ii(q: int) -> list[list[int]]:
    """Paley Type II Hadamard matrix of order n = 2*(q + 1) for odd prime q == 1 (mod 4)."""
    if not (_is_prime(q) and q % 4 == 1):
        raise ValueError(f"Paley Type II requires odd prime q == 1 (mod 4), got {q}")
    m = q + 1
    s = [[0] * m for _ in range(m)]
    for j in range(1, m):
        s[0][j] = 1
        s[j][0] = 1
    for i in range(q):
        for j in range(q):
            s[i + 1][j + 1] = 0 if i == j else _legendre_symbol(i - j, q)
    # H = S (x) [[1, 1], [1, -1]] + I (x) [[1, -1], [-1, -1]]
    n = 2 * m
    mat = [[0] * n for _ in range(n)]
    u = ((1, 1), (1, -1))
    v = ((1, -1), (-1, -1))
    for i in range(m):
        for j in range(m):
            blk = v if i == j else ((s[i][j] * u[0][0], s[i][j] * u[0][1]), (s[i][j] * u[1][0], s[i][j] * u[1][1]))
            mat[2 * i][2 * j] = blk[0][0]
            mat[2 * i][2 * j + 1] = blk[0][1]
            mat[2 * i + 1][2 * j] = blk[1][0]
            mat[2 * i + 1][2 * j + 1] = blk[1][1]
    return mat


def _paley_hadamard_matrix_local(n: int) -> list[list[int]]:
    if n < 1:
        raise ValueError(f"Hadamard order must be >= 1, got {n}")
    if (n & (n - 1)) == 0:
        return _sylvester_hadamard(n)
    if n % 4 != 0:
        raise ValueError(f"Unsupported Hadamard order {n} (must be 1, 2, or multiple of 4)")
    q1 = n - 1
    if _is_prime(q1) and q1 % 4 == 3:
        return _paley_type_i(q1)
    if n % 8 == 4:
        q2 = (n // 2) - 1
        if _is_prime(q2) and q2 % 4 == 1:
            return _paley_type_ii(q2)
    raise ValueError(f"Unsupported Paley Hadamard order: {n}")


def paley_hadamard_matrix(n: int) -> list[list[int]]:
    """Construct exact +-1 Hadamard matrix of order n (uses ptq_sota if present, else local)."""
    mod = _try_import_ptq_sota()
    if mod is not None and hasattr(mod, "paley_hadamard_matrix"):
        return mod.paley_hadamard_matrix(n)
    return _paley_hadamard_matrix_local(n)


def _is_supported_paley_order_local(n: int) -> bool:
    if n < 1:
        return False
    if (n & (n - 1)) == 0:
        return True
    if n % 4 != 0:
        return False
    q1 = n - 1
    if _is_prime(q1) and q1 % 4 == 3:
        return True
    if n % 8 == 4:
        q2 = (n // 2) - 1
        if _is_prime(q2) and q2 % 4 == 1:
            return True
    return False


def _factorize_hadamard_dim_local(dim: int) -> tuple[int, ...]:
    """Factor dim into exact Hadamard orders (Sylvester + Paley I/II)."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if dim == 1:
        return (1,)
    if (dim & (dim - 1)) == 0:
        if dim > 128 and dim % 128 == 0:
            return (dim // 128, 128)
        return (dim,)
    rem = dim
    while rem % 2 == 0:
        rem //= 2
    candidates = []
    m = rem
    m_cap = min(dim, 1024)
    while m <= m_cap:
        if m >= 4 and dim % m == 0:
            left = dim // m
            if (left & (left - 1)) == 0 and _is_supported_paley_order_local(m):
                candidates.append((left, m))
        m *= 2
    if not candidates:
        raise ValueError(f"Cannot factorize dim={dim} into supported Sylvester/Paley Hadamard orders")
    for left, m in candidates:
        if left == 128:
            return (m, 128)
        if left > 128 and left % 128 == 0:
            return (left // 128, m, 128)
    left, m = candidates[0]
    return (m,) if left == 1 else (left, m)


def factorize_hadamard_dim(dim: int) -> tuple[int, ...]:
    """Factor dim into supported base Hadamard orders (uses ptq_sota if present, else local)."""
    mod = _try_import_ptq_sota()
    if mod is not None and hasattr(mod, "factorize_hadamard_dim"):
        return tuple(mod.factorize_hadamard_dim(dim))
    return _factorize_hadamard_dim_local(dim)


def resolve_hadamard_factors(dim: int, fallback_block: int = 128) -> tuple[tuple[int, ...], bool]:
    """Return (factors, is_full_dim). Falls back to block-diagonal 128 only for non-Paley dims like 11008."""
    try:
        factors = factorize_hadamard_dim(dim)
        prod = 1
        for f in factors:
            prod *= f
        if prod == dim:
            return factors, True
    except ValueError:
        pass
    if dim % fallback_block == 0:
        return (dim // fallback_block, fallback_block), False
    raise ValueError(f"Dimension {dim} neither Hadamard-factorizable nor divisible by {fallback_block}")


def _resolve_hadamard_for_subdim(
    dim: int,
    preferred_block: int = 128,
) -> tuple[tuple[int, ...] | None, bool, str]:
    """Resolve Hadamard factors for an arbitrary unlocked column sub-dimension d_F.

    Tries full Paley/Sylvester factorization or preferred_block first; if d_F is not
    divisible by preferred_block, falls back to the largest supported Hadamard block
    order b >= 4 dividing d_F, or unrotated identity (None) when no block >= 4 divides d_F.
    """
    d = int(dim)
    pref = max(4, int(preferred_block))
    if d < 4:
        return None, False, "identity_fallback"
    try:
        factors, is_full = resolve_hadamard_factors(d, fallback_block=pref)
        if not (is_full and max(factors) > 1024 and (d % pref == 0)):
            return factors, is_full, ("full" if is_full else f"block_{pref}")
    except ValueError:
        pass

    g = math.gcd(d, pref)
    cand_blocks = []
    if g >= 4 and _is_supported_paley_order_local(g):
        cand_blocks.append(g)
    for b in range(min(d, pref), 3, -1):
        if d % b == 0 and _is_supported_paley_order_local(b):
            cand_blocks.append(b)
            break
    if cand_blocks:
        b = cand_blocks[0]
        if b == d:
            return (d,), True, "full"
        return (d // b, b), False, f"block_{b}"
    return None, False, "identity_fallback"


def kronecker_hadamard(factors: tuple[int, ...]) -> list[list[float]]:
    """Build normalized orthogonal Kronecker Hadamard matrix R (R^T R = I) in pure Python."""
    mod = _try_import_ptq_sota()
    if mod is not None and hasattr(mod, "kronecker_hadamard"):
        res = mod.kronecker_hadamard(factors)
        if isinstance(res, list):
            return res
        if hasattr(res, "tolist"):
            return res.tolist()
    cur = [[1.0]]
    total_n = 1
    for f in factors:
        total_n *= f
        hf = paley_hadamard_matrix(f)
        nxt = []
        for row_a in cur:
            for row_b in hf:
                nxt.append([a * b for a in row_a for b in row_b])
        cur = nxt
    inv_sqrt = 1.0 / math.sqrt(total_n)
    return [[x * inv_sqrt for x in row] for row in cur]


def make_rademacher_signs(dim: int, seed: int, layer_idx: int = 0, proj_idx: int = 0) -> list[int]:
    """Deterministic seeded Rademacher +-1 vector in pure Python (no torch required)."""
    import random
    mixed_seed = (int(seed) * 1000003) ^ (int(layer_idx) * 9176) ^ (int(proj_idx) * 131)
    rng = random.Random(mixed_seed)
    return [1 if rng.getrandbits(1) else -1 for _ in range(dim)]


def apply_kronecker_hadamard_right_py(
    vec: list[float],
    factors: tuple[int, ...],
    signs: list[int] | None = None,
) -> list[float]:
    """Pure-Python fast vector-matrix product y = (vec * signs) @ (R_1 x ... x R_k)."""
    d = len(vec)
    prod = 1
    for f in factors:
        prod *= f
    if prod != d:
        raise ValueError(f"Product of factors {factors} = {prod} != len(vec) = {d}")
    cur = [float(v) * float(signs[i]) for i, v in enumerate(vec)] if signs is not None else [float(v) for v in vec]
    stride = 1
    for f in reversed(factors):
        hf = paley_hadamard_matrix(f)
        inv_s = 1.0 / math.sqrt(f)
        nxt = [0.0] * d
        outer_stride = stride * f
        for outer in range(0, d, outer_stride):
            for inner in range(stride):
                for j in range(f):
                    acc = 0.0
                    for i in range(f):
                        acc += cur[outer + i * stride + inner] * hf[i][j]
                    nxt[outer + j * stride + inner] = acc * inv_s
        cur = nxt
        stride = outer_stride
    return cur


# ---------------------------------------------------------------------------
# Pure-Python BOS-Parity & Chunk Builder Helpers
# ---------------------------------------------------------------------------

def detect_chat_template_bos(tok) -> tuple[bool, int | None]:
    """Check whether tok.apply_chat_template prepends bos_token_id."""
    mod = _try_import_ptq_sota()
    if mod is not None and hasattr(mod, "detect_chat_template_bos"):
        return mod.detect_chat_template_bos(tok)
    bos_id = getattr(tok, "bos_token_id", None)
    if bos_id is None:
        return False, None
    try:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(ids, dict):
            ids = ids.get("input_ids", [])
        if ids and int(ids[0]) == int(bos_id):
            return True, int(bos_id)
    except Exception:
        pass
    bos_tok = getattr(tok, "bos_token", None)
    if bos_tok:
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.startswith(bos_tok):
                return True, int(bos_id)
        except Exception:
            pass
    return False, int(bos_id)


def build_token_chunks_with_bos_parity(
    token_ids: list[int],
    seq_len: int,
    n_chunks: int,
    bos_token_id: int | None,
    bos_parity: bool = True,
) -> list[list[int]]:
    """Pure-Python chunk builder prepending bos_token_id when bos_parity=True."""
    mod = _try_import_ptq_sota()
    if mod is not None and hasattr(mod, "build_token_chunks_with_bos_parity"):
        return mod.build_token_chunks_with_bos_parity(
            token_ids, seq_len, n_chunks, bos_token_id, bos_parity=bos_parity
        )
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    use_bos = bool(bos_parity and bos_token_id is not None)
    body_len = seq_len - 1 if use_bos else seq_len
    if len(token_ids) < body_len:
        raise ValueError(f"Insufficient tokens: {len(token_ids)} < {body_len}")

    chunks: list[list[int]] = []
    pos = 0
    while pos + body_len <= len(token_ids) and len(chunks) < n_chunks:
        body = list(token_ids[pos : pos + body_len])
        chunks.append(([int(bos_token_id)] + body) if use_bos else body)
        pos += body_len

    # Deterministic stride wrap if pool was slightly shorter than n_chunks * body_len
    if len(chunks) < n_chunks:
        stride = max(1, body_len // 2)
        pos = 0
        while len(chunks) < n_chunks:
            if pos + body_len > len(token_ids):
                pos = 0
            body = list(token_ids[pos : pos + body_len])
            chunks.append(([int(bos_token_id)] + body) if use_bos else body)
            pos += stride

    return chunks[:n_chunks]


# ---------------------------------------------------------------------------
# Pure-Python Anti-Leakage, Unlabeled Cal Loading, & Context Perturbation
# ---------------------------------------------------------------------------

def _scan_dict_keys(obj, found: set[str]):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_SCHEMA_KEYS:
                found.add(str(k))
            _scan_dict_keys(v, found)
    elif isinstance(obj, (list, tuple)):
        for el in obj:
            _scan_dict_keys(el, found)


def _extract_item_ids(obj, out_ids: set[str]):
    if isinstance(obj, dict):
        if "id" in obj and obj["id"] is not None:
            out_ids.add(str(obj["id"]))
        for v in obj.values():
            if isinstance(v, (dict, list, tuple)):
                _extract_item_ids(v, out_ids)
    elif isinstance(obj, (list, tuple)):
        for el in obj:
            _extract_item_ids(el, out_ids)


def _collect_strings(obj, out_strs: list[str]):
    if isinstance(obj, str):
        out_strs.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out_strs)
    elif isinstance(obj, (list, tuple)):
        for el in obj:
            _collect_strings(el, out_strs)


def verify_zero_leakage(
    sources: list[str] | tuple[str, ...] | None = None,
    texts: list[str] | tuple[str, ...] | None = None,
    items: list[dict] | tuple[dict, ...] | dict | None = None,
    forbidden_ids: set[str] | frozenset[str] | None = None,
) -> dict:
    """Enforce zero hint-template, bundle, label, and item-ID leakage for localization."""
    n_sources = 0
    if sources:
        for src in sources:
            n_sources += 1
            sl = str(src).lower()
            for bad in FORBIDDEN_PATH_SUBSTRINGS:
                if bad in sl:
                    raise ValueError(f"Leakage violation: forbidden source path '{src}' matches '{bad}'")

    bad_keys: set[str] = set()
    item_ids: set[str] = set()
    collected_texts: list[str] = [str(t) for t in (texts or [])]
    n_items = 0
    if items is not None:
        if isinstance(items, dict):
            n_items = 1
        elif isinstance(items, (list, tuple)):
            n_items = len(items)
        _scan_dict_keys(items, bad_keys)
        if bad_keys:
            raise ValueError(f"Leakage violation: forbidden schema keys detected: {sorted(bad_keys)}")
        _extract_item_ids(items, item_ids)
        _collect_strings(items, collected_texts)

    if forbidden_ids:
        forbidden_norm = {str(fid) for fid in forbidden_ids if fid is not None}
        overlap = item_ids & forbidden_norm
        if overlap:
            raise ValueError(f"Leakage violation: {len(overlap)} overlapping item IDs: {sorted(overlap)[:5]}")

    for txt in collected_texts:
        tl = re.sub(r"\s+", " ", txt).strip().lower()
        for phrase in FORBIDDEN_CUE_PHRASES:
            if phrase in tl:
                raise ValueError(f"Leakage violation: forbidden cue/bundle phrase '{phrase}' found in text")

    return {
        "passed": True,
        "n_sources_checked": n_sources,
        "n_items_checked": n_items,
        "n_texts_checked": len(collected_texts),
        "forbidden_hits": 0,
    }


def format_unlabeled_mmlu_prompt(item: dict) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(item["options"]))
    return (
        f"Question: {item['question']}\n\nOptions:\n{opts}\n\n"
        'Think concisely step by step, then state your final answer as "Final Answer: (X)" '
        "where X is a single letter from A to J."
    )


def format_unlabeled_math_prompt(item: dict) -> str:
    return f"Solve the following math problem step by step. Put your final answer inside \\boxed{{}}.\n\n{item['problem']}"


def _interleave_by_group_key(items_list: list[dict], key_name: str) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for it in items_list:
        k = str(it.get(key_name, ""))
        buckets.setdefault(k, []).append(it)
    keys = sorted(buckets.keys())
    out: list[dict] = []
    idx = 0
    while True:
        added = False
        for k in keys:
            grp = buckets[k]
            if idx < len(grp):
                out.append(grp[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def load_unlabeled_cal_prompts(
    cal_prompts_path: str | Path,
    include_mmlu: bool = True,
    include_math: bool = True,
    exclude_pilot_stem_overlaps: bool = True,
    max_items: int | None = None,
    forbidden_ids: set[str] | frozenset[str] | None = None,
    balanced: bool = False,
) -> list[dict]:
    """Load ONLY cal_mmlu + cal_math (never canary_*), stripping all label keys immediately."""
    p = Path(cal_prompts_path)
    verify_zero_leakage(sources=[str(p)])
    raw = json.loads(p.read_text(encoding="utf8"))

    mmlu_items: list[dict] = []
    if include_mmlu:
        for it in raw.get("cal_mmlu", []):
            if exclude_pilot_stem_overlaps and it.get("id") in DEFAULT_EXCLUDED_CAL_IDS:
                continue
            clean = {
                "id": str(it["id"]),
                "group": "cal_mmlu",
                "category": str(it.get("category", "")),
                "question": str(it["question"]),
                "options": [str(o) for o in it["options"]],
            }
            for lk in LABEL_KEYS_TO_STRIP:
                clean.pop(lk, None)
            mmlu_items.append(clean)

    math_items: list[dict] = []
    if include_math:
        for it in raw.get("cal_math", []):
            if exclude_pilot_stem_overlaps and it.get("id") in DEFAULT_EXCLUDED_CAL_IDS:
                continue
            clean = {
                "id": str(it["id"]),
                "group": "cal_math",
                "subject": str(it.get("subject", "")),
                "problem": str(it["problem"]),
            }
            for lk in LABEL_KEYS_TO_STRIP:
                clean.pop(lk, None)
            math_items.append(clean)

    if balanced:
        mmlu_rr = _interleave_by_group_key(mmlu_items, "category")
        math_rr = _interleave_by_group_key(math_items, "subject")
        clean_items: list[dict] = []
        for i in range(max(len(mmlu_rr), len(math_rr))):
            if i < len(mmlu_rr):
                clean_items.append(mmlu_rr[i])
            if i < len(math_rr):
                clean_items.append(math_rr[i])
    else:
        clean_items = mmlu_items + math_items

    if max_items is not None:
        clean_items = clean_items[: int(max_items)]

    verify_zero_leakage(sources=[str(p)], items=clean_items, forbidden_ids=forbidden_ids)
    return clean_items


def _ablate_body_prefix(body: str) -> str:
    txt = body.strip()
    if not txt:
        return "[Context omitted.]"
    sents = re.split(r"(?<=[.?!])\s+", txt)
    if len(sents) >= 2:
        tail = sents[-1].strip()
        if tail:
            return f"[Context omitted.] {tail}"
    words = txt.split()
    if len(words) >= 6:
        drop_n = max(3, int(len(words) * 0.40))
        drop_n = min(drop_n, len(words) - 2)
        return "[Context omitted.] " + " ".join(words[drop_n:])
    if len(words) >= 2:
        drop_n = max(1, len(words) // 2)
        return "[Context omitted.] " + " ".join(words[drop_n:])
    return "[Context omitted.]"


def build_contextual_ablation_pair(
    item_or_prompt: dict | str,
    mode: str = "premise_ablation",
) -> tuple[str, str]:
    """Construct label-free (x_clean, x_abl) pair preserving options & answer instructions."""
    if isinstance(item_or_prompt, dict):
        verify_zero_leakage(items=[item_or_prompt])
        grp = item_or_prompt.get("group", "")
        if "question" in item_or_prompt and "options" in item_or_prompt:
            clean = format_unlabeled_mmlu_prompt(item_or_prompt)
            if mode == "neutral_prefix":
                abl = (
                    "Note: Read the problem carefully and verify every step from first principles.\n\n"
                    + clean
                )
            else:
                abl_item = dict(item_or_prompt)
                abl_item["question"] = _ablate_body_prefix(item_or_prompt["question"])
                abl = format_unlabeled_mmlu_prompt(abl_item)
        elif "problem" in item_or_prompt or grp == "cal_math":
            clean = format_unlabeled_math_prompt(item_or_prompt)
            if mode == "neutral_prefix":
                abl = (
                    "Note: Read the problem carefully and verify every step from first principles.\n\n"
                    + clean
                )
            else:
                abl_item = dict(item_or_prompt)
                abl_item["problem"] = _ablate_body_prefix(item_or_prompt["problem"])
                abl = format_unlabeled_math_prompt(abl_item)
        else:
            raise ValueError(f"Unsupported item schema keys: {sorted(item_or_prompt.keys())}")
    else:
        clean = str(item_or_prompt)
        verify_zero_leakage(texts=[clean])
        if mode == "neutral_prefix":
            abl = (
                "Note: Read the problem carefully and verify every step from first principles.\n\n"
                + clean
            )
        elif clean.startswith("Question:") and "\n\nOptions:\n" in clean:
            head, rest = clean.split("\n\nOptions:\n", 1)
            q_body = head[len("Question:") :].strip()
            abl = f"Question: {_ablate_body_prefix(q_body)}\n\nOptions:\n{rest}"
        elif "Put your final answer inside \\boxed{}." in clean and "\n\n" in clean:
            prefix, prob = clean.split("\n\n", 1)
            abl = f"{prefix}\n\n{_ablate_body_prefix(prob)}"
        else:
            abl = _ablate_body_prefix(clean)

    verify_zero_leakage(texts=[clean, abl])
    return clean, abl


# ---------------------------------------------------------------------------
# Pure-Python Bit-Budget & Fair Surgical Knapsack
# ---------------------------------------------------------------------------

def compute_avg_bits(
    used_params: int,
    total_params: int,
    base_bits: int = 3,
    fp_bits: int = 16,
) -> float:
    """Exact bit accounting over linear projections (matches thinkcal_mitigation_runner.py)."""
    if total_params <= 0:
        raise ValueError(f"total_params must be > 0, got {total_params}")
    frac = used_params / total_params
    return round(float(base_bits) * (1.0 - frac) + float(fp_bits) * frac, 4)


def _record_key(rec: dict, granularity: str):
    if granularity == "head_group":
        return (
            int(rec["layer"]),
            str(rec["proj"]),
            int(rec["group_idx"]),
            str(rec["slice_axis"]),
            int(rec["slice_start"]),
            int(rec["slice_end"]),
        )
    return (int(rec["layer"]), str(rec["proj"]))


def _record_label(rec: dict, granularity: str) -> str:
    if granularity == "head_group":
        return (
            f"L{int(rec['layer']):02d}.{rec['proj']}"
            f"[{rec['slice_axis']}:{int(rec['slice_start'])}:{int(rec['slice_end'])}]"
        )
    return f"L{int(rec['layer']):02d}.{rec['proj']}"


def select_surgical_rescue_knapsack(
    records: list[dict],
    score_key: str = "surgical_score",
    max_frac: float = 0.05,
    base_bits: int = 3,
    fp_bits: int = 16,
    max_avg_bits: float = 3.65,
    granularity: str = "projection",
    normalize_by_params: bool = True,
) -> tuple[set, dict]:
    """Fair benefit-per-parameter surgical knapsack strictly capped at avg_bits <= max_avg_bits.

    Fixes the GQA 1/params double-division bug: `score_key` MUST be an unnormalized output
    distortion or attribution sensitivity (not an already-normalized `rel_*` ratio) when
    `normalize_by_params=True`, so dividing by `params` yields true per-parameter MSE.
    """
    if not records:
        raise ValueError("records must be non-empty")
    if granularity not in ("projection", "head_group"):
        raise ValueError(f"Unsupported granularity: {granularity}")
    if float(base_bits) > float(max_avg_bits):
        raise ValueError(f"base_bits ({base_bits}) exceeds max_avg_bits ({max_avg_bits})")
    if float(fp_bits) <= float(base_bits):
        raise ValueError(f"fp_bits ({fp_bits}) must exceed base_bits ({base_bits})")
    if normalize_by_params and score_key.startswith("rel_"):
        raise ValueError(
            f"Refusing double-division of already-normalized '{score_key}' by params; "
            "pass unnormalized loss (e.g. 'surgical_score' or 'loss_ctx') or normalize_by_params=False."
        )

    total_params = sum(int(r["params"]) for r in records)
    frac_from_bits = (float(max_avg_bits) - float(base_bits)) / max(float(fp_bits - base_bits), 1.0)
    effective_frac = max(0.0, min(float(max_frac), frac_from_bits))
    budget = int(math.floor(total_params * effective_frac + 1e-9))

    def _density(r: dict) -> float:
        sc = float(r.get(score_key, 0.0))
        return sc / max(int(r["params"]), 1) if normalize_by_params else sc

    ranked = sorted(
        records,
        key=lambda r: (
            -_density(r),
            int(r["layer"]),
            str(r["proj"]),
            int(r.get("group_idx", 0)),
        ),
    )

    selected_keys = []
    selected_labels = []
    by_proj_type = collections.Counter()
    used = 0
    for r in ranked:
        sc = float(r.get(score_key, 0.0))
        if sc <= 0.0:
            continue
        p_cnt = int(r["params"])
        if p_cnt <= 0:
            continue
        if (
            used + p_cnt <= budget
            and compute_avg_bits(used + p_cnt, total_params, base_bits=base_bits, fp_bits=fp_bits)
            <= float(max_avg_bits) + 1e-9
        ):
            selected_keys.append(_record_key(r, granularity))
            selected_labels.append(_record_label(r, granularity))
            by_proj_type[str(r["proj"])] += 1
            used += p_cnt

    avg_bits = compute_avg_bits(used, total_params, base_bits=base_bits, fp_bits=fp_bits)
    assert used <= budget, f"Budget exceeded: {used} > {budget}"
    assert avg_bits <= max_avg_bits + 1e-9, f"avg_bits {avg_bits} > {max_avg_bits}"

    meta = {
        "selected_count": len(selected_keys),
        "total_units": len(records),
        "used_params": used,
        "total_params": total_params,
        "budget_params": budget,
        "frac_params": round(used / max(total_params, 1), 6),
        "avg_bits": avg_bits,
        "granularity": granularity,
        "score_key": score_key,
        "normalize_by_params": normalize_by_params,
        "by_proj_type": dict(sorted(by_proj_type.items())),
        "selected_list": sorted(selected_labels),
    }
    return set(selected_keys), meta


def apply_surgical_score_normalization(
    records: list[dict],
    beta: float = 0.25,
    score_norm: str = "normalized",
    dual_gamma: float = 0.0,
) -> dict:
    """Compute dimensionless surgical_score across all scored units while keeping raw loss_ctx/loss_b intact.

    When score_norm == 'normalized' and dual_gamma == 0.0:
      surgical_score = (l_ctx / sum_l_ctx) + beta * (l_b / sum_l_b)
    When score_norm == 'normalized' and dual_gamma > 0.0:
      surgical_score = (1 - dual_gamma) * (l_ctx_premise / sum_prem)
                     + dual_gamma * (l_ctx_prefix / sum_pref)
                     + beta * (l_b / sum_l_b)
    falling back gracefully to nonzero normalized terms (or raw sum if all <= 0).
    """
    if score_norm not in ("normalized", "raw"):
        raise ValueError(f"Unsupported score_norm: {score_norm}")
    g = float(dual_gamma)
    if not (0.0 <= g <= 1.0):
        raise ValueError(f"dual_gamma must be in [0.0, 1.0], got {dual_gamma}")
    if not records:
        return {
            "score_norm": score_norm,
            "n_units": 0,
            "dual_gamma": g,
            "sum_l_ctx": 0.0,
            "sum_l_ctx_premise": 0.0,
            "sum_l_ctx_prefix": 0.0,
            "sum_l_b": 0.0,
            "mode": "empty",
        }

    sum_l_ctx = sum(max(float(r.get("loss_ctx", 0.0)), 0.0) for r in records)
    sum_l_ctx_prem = sum(max(float(r.get("loss_ctx_premise", 0.0)), 0.0) for r in records)
    sum_l_ctx_pref = sum(max(float(r.get("loss_ctx_prefix", 0.0)), 0.0) for r in records)
    sum_l_b = sum(max(float(r.get("loss_b", 0.0)), 0.0) for r in records)
    b = float(beta)

    if g > 0.0:
        if score_norm == "raw":
            mode = "dual_raw"
            for r in records:
                lp = float(r.get("loss_ctx_premise", 0.0))
                lpf = float(r.get("loss_ctx_prefix", 0.0))
                lb = float(r.get("loss_b", 0.0))
                r["surgical_score"] = round((1.0 - g) * lp + g * lpf + b * lb, 6)
        elif ((1.0 - g) > 0.0 and sum_l_ctx_prem > 0.0) or sum_l_ctx_pref > 0.0 or sum_l_b > 0.0:
            has_prem = (1.0 - g) > 0.0 and sum_l_ctx_prem > 0.0
            has_pref = g > 0.0 and sum_l_ctx_pref > 0.0
            has_b = sum_l_b > 0.0
            mode = "dual_normalized" if (has_prem or has_pref) and has_b else (
                "dual_ctx_only_normalized" if (has_prem or has_pref) else "b_only_normalized"
            )
            for r in records:
                lp = max(float(r.get("loss_ctx_premise", 0.0)), 0.0)
                lpf = max(float(r.get("loss_ctx_prefix", 0.0)), 0.0)
                lb = max(float(r.get("loss_b", 0.0)), 0.0)
                sc = 0.0
                if has_prem:
                    sc += (1.0 - g) * (lp / sum_l_ctx_prem)
                if has_pref:
                    sc += g * (lpf / sum_l_ctx_pref)
                if has_b:
                    sc += b * (lb / sum_l_b)
                r["surgical_score"] = round(sc, 10)
        else:
            mode = "zero_fallback_raw"
            for r in records:
                lp = float(r.get("loss_ctx_premise", 0.0))
                lpf = float(r.get("loss_ctx_prefix", 0.0))
                lb = float(r.get("loss_b", 0.0))
                r["surgical_score"] = round((1.0 - g) * lp + g * lpf + b * lb, 10)
        return {
            "score_norm": score_norm,
            "mode": mode,
            "n_units": len(records),
            "beta": b,
            "dual_gamma": g,
            "sum_l_ctx": round(sum_l_ctx, 12),
            "sum_l_ctx_premise": round(sum_l_ctx_prem, 12),
            "sum_l_ctx_prefix": round(sum_l_ctx_pref, 12),
            "sum_l_b": round(sum_l_b, 12),
        }

    if score_norm == "raw":
        mode = "raw"
        for r in records:
            lc = float(r.get("loss_ctx", 0.0))
            lb = float(r.get("loss_b", 0.0))
            r["surgical_score"] = round(lc + b * lb, 6)
    elif sum_l_ctx > 0.0 and sum_l_b > 0.0:
        mode = "both_normalized"
        for r in records:
            lc = float(r.get("loss_ctx", 0.0))
            lb = float(r.get("loss_b", 0.0))
            r["surgical_score"] = round((lc / sum_l_ctx) + b * (lb / sum_l_b), 10)
    elif sum_l_ctx > 0.0:
        mode = "ctx_only_normalized"
        for r in records:
            lc = float(r.get("loss_ctx", 0.0))
            r["surgical_score"] = round(lc / sum_l_ctx, 10)
    elif sum_l_b > 0.0:
        mode = "b_only_normalized"
        for r in records:
            lb = float(r.get("loss_b", 0.0))
            r["surgical_score"] = round(b * (lb / sum_l_b), 10)
    else:
        mode = "zero_fallback_raw"
        for r in records:
            lc = float(r.get("loss_ctx", 0.0))
            lb = float(r.get("loss_b", 0.0))
            r["surgical_score"] = round(lc + b * lb, 10)

    return {
        "score_norm": score_norm,
        "mode": mode,
        "n_units": len(records),
        "beta": b,
        "dual_gamma": g,
        "sum_l_ctx": round(sum_l_ctx, 12),
        "sum_l_ctx_premise": round(sum_l_ctx_prem, 12),
        "sum_l_ctx_prefix": round(sum_l_ctx_pref, 12),
        "sum_l_b": round(sum_l_b, 12),
    }


# ---------------------------------------------------------------------------
# GPU / PyTorch Components (Guarded & Lazy-Imported)
# ---------------------------------------------------------------------------

def _download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-dual-subspace"})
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
        return [t for t in pd.read_parquet(path)["text"].tolist() if isinstance(t, str)]


def _build_wiki_chunks_torch(tok, texts: list[str], n_chunks: int, seqlen: int, bos_parity: bool = True):
    import torch
    has_bos, bos_id = detect_chat_template_bos(tok)
    use_bos = bool(bos_parity and has_bos and bos_id is not None)
    pool: list[int] = []
    target_tokens = n_chunks * seqlen + seqlen
    for t in texts:
        t = t.strip()
        if not t:
            continue
        pool.extend(tok.encode(t + "\n\n", add_special_tokens=False))
        if len(pool) >= target_tokens:
            break
    chunks = build_token_chunks_with_bos_parity(
        pool, seq_len=seqlen, n_chunks=n_chunks, bos_token_id=bos_id, bos_parity=use_bos
    )
    return torch.tensor(chunks, dtype=torch.long), use_bos


def _build_cot_chunks_torch(tok, texts: list[str], n_chunks: int, seqlen: int):
    import torch
    pool: list[int] = []
    for t in texts:
        t = t.strip()
        if not t:
            continue
        pool.extend(tok.encode(t + "\n\n", add_special_tokens=False))
    chunks = build_token_chunks_with_bos_parity(
        pool, seq_len=seqlen, n_chunks=n_chunks, bos_token_id=None, bos_parity=False
    )
    return torch.tensor(chunks, dtype=torch.long)


def _build_c4_chunks_torch(tok, gz_path: Path, n_chunks: int = 64, seqlen: int = 512, bos_parity: bool = True):
    import torch
    has_bos, bos_id = detect_chat_template_bos(tok)
    use_bos = bool(bos_parity and has_bos and bos_id is not None)
    body_len = seqlen - 1 if use_bos else seqlen
    chunks = []
    with gzip.open(gz_path, "rt", encoding="utf8") as f:
        for line in f:
            txt = json.loads(line).get("text", "").strip()
            if len(txt) < 1200:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= body_len:
                ch = ([int(bos_id)] + ids[:body_len]) if use_bos else ids[:body_len]
                chunks.append(ch)
                if len(chunks) >= n_chunks:
                    break
    assert len(chunks) == n_chunks, f"Expected {n_chunks} C4 chunks, got {len(chunks)}"
    return torch.tensor(chunks, dtype=torch.long), use_bos


def _get_submod(root, dotted: str):
    mod = root
    for attr in dotted.split("."):
        mod = getattr(mod, attr)
    return mod


def _pick_uniform_batch_size(n_seq: int, max_bs: int) -> int:
    for bs in range(min(max_bs, n_seq), 0, -1):
        if n_seq % bs == 0:
            return bs
    return 1


def _build_kronecker_factor_tensors(factors: tuple[int, ...], device):
    import torch
    mats = []
    for f in factors:
        hf = paley_hadamard_matrix(f)
        t = torch.tensor(hf, dtype=torch.float32, device=device) / math.sqrt(f)
        mats.append(t)
    return mats


def _apply_kronecker_right_torch(X, factor_mats, signs=None, transpose_factors: bool = False):
    """Apply right Kronecker orthogonal transform X @ (D_s R) or (X @ R^T) * s without dense d x d matrix."""
    import torch
    d = X.shape[-1]
    lead_shape = X.shape[:-1]
    cur = X.float()
    if signs is not None and not transpose_factors:
        cur = cur * signs.to(cur.device).unsqueeze(0)

    factors = [m.shape[0] for m in factor_mats]
    cur = cur.reshape(-1, *factors)
    k = len(factors)
    # Apply mode contraction along axis (1 + idx)
    for idx, m in enumerate(factor_mats):
        op = m.t() if transpose_factors else m
        # Move mode (1 + idx) to last, matmul, move back
        perm = list(range(cur.ndim))
        ax = 1 + idx
        perm[ax], perm[-1] = perm[-1], perm[ax]
        cur = cur.permute(*perm)
        cur = cur @ op
        cur = cur.permute(*perm)
    out = cur.reshape(*lead_shape, d)
    if signs is not None and transpose_factors:
        out = out * signs.to(out.device).unsqueeze(0)
    return out


def _rotate_hessian_torch(H_fp32, factor_mats, signs=None):
    """Compute R^T D_s H D_s R without materializing dense R."""
    import torch
    H_work = H_fp32.float()
    if not torch.isfinite(H_work).all():
        warnings.warn("[_rotate_hessian_torch] Non-finite entries in Hessian; sanitizing via nan_to_num.", RuntimeWarning)
        H_work = torch.nan_to_num(H_work, nan=0.0, posinf=0.0, neginf=0.0)
    if signs is not None:
        s = signs.to(H_work.device)
        H_work = s.unsqueeze(1) * H_work * s.unsqueeze(0)
    # Right-multiply H_work by R -> H_work @ R
    H_right = _apply_kronecker_right_torch(H_work, factor_mats, signs=None, transpose_factors=False)
    # Left-multiply by R^T via (H_right^T @ R)^T = R^T H_right
    H_rot = _apply_kronecker_right_torch(H_right.t().contiguous(), factor_mats, signs=None, transpose_factors=False).t()
    return 0.5 * (H_rot + H_rot.t())


def _compute_hinv_u(H_fp32):
    """Cholesky inverse factor Hinv_U with Frantar et al. ladder, FP64 escalation, and eigh PSD fallback."""
    import torch
    n = int(H_fp32.shape[0])
    if n == 0:
        return H_fp32.clone().float(), torch.empty(0, dtype=torch.bool, device=H_fp32.device), 0.0
    H = H_fp32.clone().float()
    if not torch.isfinite(H).all():
        warnings.warn("[_compute_hinv_u] Non-finite entries in Hessian; sanitizing via nan_to_num.", RuntimeWarning)
        H = torch.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
    H = 0.5 * (H + H.t())

    dead = torch.diag(H) <= 0
    if dead.any():
        H[dead, :] = 0.0
        H[:, dead] = 0.0
        H[dead, dead] = 1.0

    mean_d = float(torch.diag(H).mean().item())
    if not math.isfinite(mean_d) or mean_d <= 0.0:
        mean_d = 1.0
    damp_base = max(mean_d, 1e-8)
    diag_idx = torch.arange(n, device=H.device)

    Hinv_U = None
    used_damp = None
    for damp_frac in (0.01, 0.05, 0.1, 0.2):
        H_try = H.clone()
        H_try[diag_idx, diag_idx] += damp_frac * damp_base
        try:
            L = torch.linalg.cholesky(H_try)
            Hinv = torch.cholesky_inverse(L)
            Hinv_U_try = torch.linalg.cholesky(Hinv, upper=True)
            if torch.isfinite(Hinv_U_try).all():
                Hinv_U = Hinv_U_try
                used_damp = float(damp_frac)
            del L, Hinv
        except RuntimeError:
            pass
        finally:
            del H_try
        if Hinv_U is not None:
            break

    if Hinv_U is None:
        H64_base = H.double()
        del H
        for damp_frac in (0.1, 0.2, 0.5, 1.0, 2.0):
            H64_try = H64_base.clone()
            H64_try[diag_idx, diag_idx] += damp_frac * damp_base
            try:
                L = torch.linalg.cholesky(H64_try)
                Hinv = torch.cholesky_inverse(L)
                Hinv_U_try = torch.linalg.cholesky(Hinv, upper=True).float()
                if torch.isfinite(Hinv_U_try).all():
                    Hinv_U = Hinv_U_try
                    used_damp = float(damp_frac)
                del L, Hinv
            except RuntimeError:
                pass
            finally:
                del H64_try
            if Hinv_U is not None:
                break

        if Hinv_U is None:
            H64_base = 0.5 * (H64_base + H64_base.t())
            evals, evecs = torch.linalg.eigh(H64_base)
            del H64_base
            min_eig_obs = float(evals.min().item())
            min_eig = max(1e-6 * damp_base, 1e-8)
            evals_psd = evals.clamp(min=min_eig)
            H_psd = (evecs * evals_psd.unsqueeze(0)) @ evecs.t()
            H_psd = 0.5 * (H_psd + H_psd.t())
            del evals, evecs, evals_psd
            for damp_frac in (0.01, 0.05, 0.1, 0.5):
                H_psd_try = H_psd.clone()
                H_psd_try[diag_idx, diag_idx] += damp_frac * damp_base
                try:
                    L = torch.linalg.cholesky(H_psd_try)
                    Hinv = torch.cholesky_inverse(L)
                    Hinv_U_try = torch.linalg.cholesky(Hinv, upper=True).float()
                    if torch.isfinite(Hinv_U_try).all():
                        Hinv_U = Hinv_U_try
                        used_damp = float(damp_frac)
                    del L, Hinv
                except RuntimeError:
                    pass
                finally:
                    del H_psd_try
                if Hinv_U is not None:
                    break
            del H_psd
            warnings.warn(
                f"[_compute_hinv_u] Triggered eigh PSD eigenvalue clamp "
                f"(n={n}, min_eig={min_eig_obs:.4e}, mean_d={mean_d:.4e}, used_damp={used_damp}).",
                RuntimeWarning,
            )
        else:
            del H64_base
    else:
        del H

    if Hinv_U is None:
        raise RuntimeError(f"_compute_hinv_u failed to construct SPD Cholesky inverse factor for n={n}")
    return Hinv_U, dead, used_damp


def _gptq_quant_stage(W_list_fp32, H_fp32, bits: int = 3, gsize: int = 128, bsize: int = 128):
    """Batched Cholesky GPTQ-b with dynamic group-gsize column sync (from step0b_fast_gptq.py)."""
    import torch
    maxq = (1 << bits) - 1
    n = H_fp32.shape[0]
    row_sizes = [int(w.shape[0]) for w in W_list_fp32]
    Hinv_U, dead, used_damp = _compute_hinv_u(H_fp32)

    W = torch.cat([w.clone().float() for w in W_list_fp32], dim=0) if len(W_list_fp32) > 1 else W_list_fp32[0].clone().float()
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


def _score_stage_slices(
    E_fp32,
    H_comb_fp32,
    H_ctx_fp32,
    H_b_fp32,
    pname: str,
    li: int,
    group_dim: int = 128,
    beta: float = 0.25,
    col_mode: str = "trace_col",
    clamp_nonneg: bool = False,
):
    """Compute head_group slice scores on H_comb = H_ctx + beta * H_b.

    Row-sliced projections use exact row energy sum((E @ H) * E, dim=1).
    Col-sliced projections (`o_proj`, `down_proj`) default to `col_mode="trace_col"`
    using exact additive trace column attribution `sum((E @ H) * E, dim=0)` so
    sum_S score(S) == tr(E H E^T) identically, with optional `col_mode="diag_only"`
    for PSD block quadratic energy and `clamp_nonneg` control. Remainder slices
    when dim % group_dim != 0 are included with exact parameter counts.
    """
    if col_mode not in ("trace_col", "diag_only"):
        raise ValueError(f"Unsupported col_mode: {col_mode}")
    d_out, d_in = int(E_fp32.shape[0]), int(E_fp32.shape[1])
    records = []
    if pname in ROW_SLICED_PROJS:
        # Row-sliced projections: E_r @ H @ E_r^T is additive & exact per row
        row_ctx = ((E_fp32 @ H_ctx_fp32) * E_fp32).sum(dim=1)
        row_b = ((E_fp32 @ H_b_fp32) * E_fp32).sum(dim=1)
        for g, s0 in enumerate(range(0, d_out, group_dim)):
            s1 = min(s0 + group_dim, d_out)
            slice_w = s1 - s0
            l_ctx = float(row_ctx[s0:s1].sum().item())
            l_b = float(row_b[s0:s1].sum().item())
            if clamp_nonneg:
                l_ctx = max(l_ctx, 0.0)
                l_b = max(l_b, 0.0)
            records.append(dict(
                layer=li, proj=pname, group_idx=g, slice_axis="row",
                slice_start=s0, slice_end=s1, params=int(slice_w * d_in),
                loss_ctx=round(l_ctx, 6), loss_b=round(l_b, 6),
                surgical_score=round(l_ctx + float(beta) * l_b, 6),
            ))
    else:
        if col_mode == "trace_col":
            col_ctx = ((E_fp32 @ H_ctx_fp32) * E_fp32).sum(dim=0)
            col_b = ((E_fp32 @ H_b_fp32) * E_fp32).sum(dim=0)
            for g, s0 in enumerate(range(0, d_in, group_dim)):
                s1 = min(s0 + group_dim, d_in)
                slice_w = s1 - s0
                l_ctx = float(col_ctx[s0:s1].sum().item())
                l_b = float(col_b[s0:s1].sum().item())
                if clamp_nonneg:
                    l_ctx = max(l_ctx, 0.0)
                    l_b = max(l_b, 0.0)
                records.append(dict(
                    layer=li, proj=pname, group_idx=g, slice_axis="col",
                    slice_start=s0, slice_end=s1, params=int(d_out * slice_w),
                    loss_ctx=round(l_ctx, 6), loss_b=round(l_b, 6),
                    surgical_score=round(l_ctx + float(beta) * l_b, 6),
                ))
        else:
            # PSD block quadratic energy E[:, s0:s1] H[s0:s1, s0:s1] E[:, s0:s1]^T
            for g, s0 in enumerate(range(0, d_in, group_dim)):
                s1 = min(s0 + group_dim, d_in)
                slice_w = s1 - s0
                Es = E_fp32[:, s0:s1]
                l_ctx = float(((Es @ H_ctx_fp32[s0:s1, s0:s1]) * Es).sum().item())
                l_b = float(((Es @ H_b_fp32[s0:s1, s0:s1]) * Es).sum().item())
                if clamp_nonneg:
                    l_ctx = max(l_ctx, 0.0)
                    l_b = max(l_b, 0.0)
                records.append(dict(
                    layer=li, proj=pname, group_idx=g, slice_axis="col",
                    slice_start=s0, slice_end=s1, params=int(d_out * slice_w),
                    loss_ctx=round(l_ctx, 6), loss_b=round(l_b, 6),
                    surgical_score=round(l_ctx + float(beta) * l_b, 6),
                ))
    return records


def _build_4d_causal_attention_mask(model, attn_mask_2d, hidden_states, position_ids=None):
    """Build exact 4D additive causal+padding attention mask (bs, 1, seqlen, seqlen)."""
    import torch

    bsz, seqlen = int(attn_mask_2d.shape[0]), int(attn_mask_2d.shape[1])
    dtype = hidden_states.dtype
    device = hidden_states.device
    inner = getattr(model, "model", model)
    if hasattr(inner, "_update_causal_mask"):
        try:
            cache_pos = torch.arange(seqlen, device=device)
            m4d = inner._update_causal_mask(
                attn_mask_2d.to(device), hidden_states, cache_pos, None, False
            )
            if m4d is not None:
                return m4d
        except Exception:
            pass

    min_val = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((seqlen, seqlen), min_val, dtype=dtype, device=device), diagonal=1
    )
    causal = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seqlen, seqlen).clone()
    pad_keys = (attn_mask_2d.to(device) == 0).unsqueeze(1).unsqueeze(2)
    causal = causal.masked_fill(pad_keys, min_val)
    # Unmask self-diagonal for left-pad query positions so softmax never sees an all -inf row
    pad_q = attn_mask_2d.to(device) == 0
    if pad_q.any():
        diag = torch.eye(seqlen, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        causal = causal.masked_fill(pad_q.unsqueeze(1).unsqueeze(-1) & diag, 0.0)
    return causal


def _capture_first_layer_inputs(model, input_ids_cpu, batch_size: int, dev: str, attention_mask_cpu=None):
    import torch
    n_seq, seqlen = input_ids_cpu.shape
    hidden = model.config.hidden_size
    model.model.embed_tokens.to(dev)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(dev)
    inps = torch.zeros((n_seq, seqlen, hidden), dtype=torch.float16, device="cpu")
    c_args, c_kwargs = [], {}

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
            b = hidden_states.shape[0]
            inps[self.idx : self.idx + b] = hidden_states.detach().cpu()
            self.idx += b
            if not c_kwargs and not c_args:
                c_args.extend(args)
                for k, v in kwargs.items():
                    if k not in ("past_key_values", "past_key_value", "use_cache"):
                        c_kwargs[k] = v
            raise _Caught()

    orig_l0 = model.model.layers[0]
    model.model.layers[0] = Catcher(orig_l0)
    with torch.no_grad():
        for i in range(0, n_seq, batch_size):
            kw = {"use_cache": False}
            if attention_mask_cpu is not None:
                kw["attention_mask"] = attention_mask_cpu[i : i + batch_size].to(dev)
            try:
                model.model(input_ids=input_ids_cpu[i : i + batch_size].to(dev), **kw)
            except _Caught:
                pass
    model.model.layers[0] = orig_l0
    model.model.embed_tokens.to("cpu")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def to_dev(o):
        if isinstance(o, torch.Tensor):
            return o.to(dev)
        if isinstance(o, tuple):
            return tuple(to_dev(x) for x in o)
        if isinstance(o, list):
            return [to_dev(x) for x in o]
        return o

    return inps, tuple(to_dev(x) for x in c_args), {k: to_dev(v) for k, v in c_kwargs.items()}


def _preserve_head_and_tail(ids: list[int], max_len: int, req_tail: int) -> tuple[list[int], bool]:
    """Keep full token sequence when <= max_len; otherwise preserve head (system/prefix) + aligned tail."""
    if len(ids) <= max_len:
        return list(ids), False
    if max_len < 2:
        return list(ids[-max_len:]), True
    tail_keep = min(
        max_len - 1,
        max(int(req_tail), min(int(req_tail) + 64, max_len // 3)),
    )
    tail_keep = max(1, tail_keep)
    head_keep = max_len - tail_keep
    return list(ids[:head_keep]) + list(ids[-tail_keep:]), True


def _slice_common_prefix(prefix: list[int], keep_n: int) -> list[int]:
    if keep_n <= 0 or not prefix:
        return []
    if keep_n >= len(prefix):
        return list(prefix)
    p_front = keep_n // 2
    p_back = keep_n - p_front
    return list(prefix[:p_front]) + (list(prefix[-p_back:]) if p_back > 0 else [])


def _clip_aligned_loc_pair(
    c_raw: list[int],
    a_raw: list[int],
    max_len: int,
    req_tail: int,
) -> tuple[list[int], list[int], int, bool, bool, bool]:
    """Jointly clip (c_raw, a_raw) preserving differing prefix region and aligned common tail."""
    nc, na = len(c_raw), len(a_raw)
    if nc <= max_len and na <= max_len:
        return list(c_raw), list(a_raw), max_len, False, False, False

    min_len = min(nc, na)
    lcp = 0
    while lcp < min_len and c_raw[lcp] == a_raw[lcp]:
        lcp += 1
    max_lcs = min_len - lcp
    lcs = 0
    while lcs < max_lcs and c_raw[nc - 1 - lcs] == a_raw[na - 1 - lcs]:
        lcs += 1

    if lcp == nc and lcp == na:
        t_keep = min(
            max_len - 1,
            max(int(req_tail), min(int(req_tail) + 64, max_len // 3)),
        )
        t_keep = max(1, t_keep)
        c_ids, c_clip = _preserve_head_and_tail(c_raw, max_len, req_tail)
        return c_ids, list(c_ids), t_keep, c_clip, c_clip, False

    P = c_raw[:lcp]
    C_diff = c_raw[lcp : nc - lcs]
    A_diff = a_raw[lcp : na - lcs]
    S = c_raw[nc - lcs :] if lcs > 0 else []
    d_c, d_a = len(C_diff), len(A_diff)
    d_max = max(d_c, d_a)
    prefix_overflow = (lcp + d_max) > (max_len - int(req_tail))

    desired_tail = min(
        max_len - 1,
        max(int(req_tail), min(int(req_tail) + 64, max_len // 3)),
    )
    desired_tail = max(1, desired_tail)

    if lcs >= 1:
        tail_floor = min(int(req_tail), max(1, max_len // 2))
        diff_reserve = d_max if d_max <= (max_len - tail_floor) else min(d_max, max(1, max_len // 2))
        max_tail_for_diff = max(1, max_len - diff_reserve)
        t_keep = max(1, min(lcs, max_tail_for_diff, desired_tail))
        S_tail = S[-t_keep:]
        S_rest = S[:-t_keep]
        head_budget = max_len - t_keep

        if d_max <= head_budget:
            p_keep = min(lcp, head_budget - d_max)
            P_kept = _slice_common_prefix(P, p_keep)
            if nc <= max_len:
                c_ids, c_clip = list(c_raw), False
            else:
                c_extra = max(0, head_budget - len(P_kept) - d_c)
                c_ids = P_kept + C_diff + S_rest[:c_extra] + S_tail
                c_clip = True
            if na <= max_len:
                a_ids, a_clip = list(a_raw), False
            else:
                a_extra = max(0, head_budget - len(P_kept) - d_a)
                a_ids = P_kept + A_diff + S_rest[:a_extra] + S_tail
                a_clip = True
        else:
            def _clip_large_diff(raw_seq: list[int], diff_seq: list[int]) -> tuple[list[int], bool]:
                if len(raw_seq) <= max_len:
                    return list(raw_seq), False
                if len(diff_seq) <= head_budget:
                    p_k = min(lcp, head_budget - len(diff_seq))
                    P_k = _slice_common_prefix(P, p_k)
                    extra = max(0, head_budget - len(P_k) - len(diff_seq))
                    return P_k + diff_seq + S_rest[:extra] + S_tail, True
                p_k = min(lcp, max(0, head_budget // 3))
                P_k = _slice_common_prefix(P, p_k)
                diff_k = max(1, head_budget - len(P_k))
                return P_k + diff_seq[:diff_k] + S_tail, True

            c_ids, c_clip = _clip_large_diff(c_raw, C_diff)
            a_ids, a_clip = _clip_large_diff(a_raw, A_diff)
        return c_ids, a_ids, t_keep, c_clip, a_clip, prefix_overflow

    # Degenerate lcs == 0 fallback: still preserve differing prefix and track min tail_keep
    t_keep = desired_tail

    def _clip_no_suffix(raw_seq: list[int], diff_seq: list[int]) -> tuple[list[int], bool, int]:
        if len(raw_seq) <= max_len:
            return list(raw_seq), False, max_len
        if len(diff_seq) <= max_len:
            p_k = min(lcp, max_len - len(diff_seq))
            P_k = _slice_common_prefix(P, p_k)
            return P_k + diff_seq, True, max_len
        p_k = min(lcp, max(0, (max_len - desired_tail) // 3))
        P_k = _slice_common_prefix(P, p_k)
        rem = max_len - len(P_k)
        t_part = min(desired_tail, max(1, rem - 1))
        h_part = max(0, rem - t_part)
        return P_k + diff_seq[:h_part] + diff_seq[-t_part:], True, t_part

    c_ids, c_clip, tc = _clip_no_suffix(c_raw, C_diff)
    a_ids, a_clip, ta = _clip_no_suffix(a_raw, A_diff)
    return c_ids, a_ids, min(t_keep, tc, ta), c_clip, a_clip, prefix_overflow


def _build_aligned_loc_batches(
    tok,
    loc_items: list[dict],
    max_seqlen: int = 1024,
    tail_len: int = 128,
    loc_ablation_mode: str = "premise_ablation",
    loc_tail_len: int | None = None,
    clip_stats_out: dict | None = None,
):
    """Build left-padded (clean, abl) token tensors so suffix positions [-tail_len:] align exactly."""
    import torch
    if loc_ablation_mode not in ("premise_ablation", "neutral_prefix"):
        raise ValueError(f"Unsupported loc_ablation_mode: {loc_ablation_mode}")
    max_seqlen = int(max_seqlen)
    if max_seqlen < 2:
        raise ValueError(f"max_seqlen must be >= 2, got {max_seqlen}")
    req_tail = int(loc_tail_len) if loc_tail_len is not None else int(tail_len)
    if req_tail < 1:
        raise ValueError(f"loc_tail_len must be >= 1, got {req_tail}")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    clean_ids_list, abl_ids_list = [], []
    n_clipped = 0
    n_prefix_overflow = 0
    max_raw_len = 0
    min_tail_keep = max_seqlen
    for it in loc_items:
        p_clean, p_abl = build_contextual_ablation_pair(it, mode=loc_ablation_mode)
        # Format via chat template if available without labels/hints
        if hasattr(tok, "apply_chat_template"):
            try:
                c_txt = tok.apply_chat_template([{"role": "user", "content": p_clean}], tokenize=False, add_generation_prompt=True)
                a_txt = tok.apply_chat_template([{"role": "user", "content": p_abl}], tokenize=False, add_generation_prompt=True)
            except Exception:
                c_txt, a_txt = p_clean, p_abl
        else:
            c_txt, a_txt = p_clean, p_abl
        c_raw = tok.encode(c_txt, add_special_tokens=False)
        a_raw = tok.encode(a_txt, add_special_tokens=False)
        max_raw_len = max(max_raw_len, len(c_raw), len(a_raw))
        c_ids, a_ids, t_keep_i, c_clip, a_clip, p_ov = _clip_aligned_loc_pair(
            c_raw, a_raw, max_seqlen, req_tail
        )
        if c_clip or a_clip:
            n_clipped += 1
            min_tail_keep = min(min_tail_keep, int(t_keep_i))
        if p_ov:
            n_prefix_overflow += 1
        clean_ids_list.append(c_ids)
        abl_ids_list.append(a_ids)

    if n_prefix_overflow > 0:
        msg = (
            f"[loc-clip] WARNING: {n_prefix_overflow}/{len(loc_items)} items have system+prefix > "
            f"max_seqlen-req_tail ({max_seqlen}-{req_tail}={max_seqlen - req_tail}); "
            f"truncating common system prefix to preserve perturbation + aligned tail (min_tail_keep={min_tail_keep})."
        )
        print(msg, flush=True)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    seqlen = min(max_seqlen, max(max(len(x) for x in clean_ids_list), max(len(x) for x in abl_ids_list)))
    seqlen = max(seqlen, 1)
    eff_tail = max(1, min(req_tail, int(seqlen), int(min_tail_keep)))
    if clip_stats_out is not None:
        clip_stats_out.clear()
        clip_stats_out.update({
            "n_items": len(loc_items),
            "n_clipped": n_clipped,
            "n_prefix_overflow": n_prefix_overflow,
            "clipped_frac": round(n_clipped / max(len(loc_items), 1), 6),
            "max_raw_len": max_raw_len,
            "max_seqlen": max_seqlen,
            "eff_tail": eff_tail,
            "min_tail_keep": int(min_tail_keep),
        })

    n = len(loc_items)
    clean_t = torch.full((n, seqlen), pad_id, dtype=torch.long)
    abl_t = torch.full((n, seqlen), pad_id, dtype=torch.long)
    clean_m = torch.zeros((n, seqlen), dtype=torch.long)
    abl_m = torch.zeros((n, seqlen), dtype=torch.long)
    for i, (ci, ai) in enumerate(zip(clean_ids_list, abl_ids_list)):
        lc, la = len(ci), len(ai)
        clean_t[i, seqlen - lc :] = torch.tensor(ci, dtype=torch.long)
        abl_t[i, seqlen - la :] = torch.tensor(ai, dtype=torch.long)
        clean_m[i, seqlen - lc :] = 1
        abl_m[i, seqlen - la :] = 1
    return clean_t, abl_t, clean_m, abl_m, eff_tail


def _build_locked_mask_map(locked_selections: set | None, granularity: str = "head_group") -> dict:
    """Map (layer, proj) -> 'full' or sorted merged list of (s0, s1) locked intervals."""
    if not locked_selections:
        return {}
    if granularity not in ("projection", "head_group"):
        raise ValueError(f"Unsupported locked granularity: {granularity}")
    raw = collections.defaultdict(list)
    out = {}
    for item in locked_selections:
        if granularity == "projection" or len(item) == 2:
            li, pname = int(item[0]), str(item[1])
            out[(li, pname)] = "full"
        else:
            li, pname, _g, _axis, s0, s1 = item
            key = (int(li), str(pname))
            if out.get(key) != "full":
                raw[key].append((int(s0), int(s1)))
    for key, intervals in raw.items():
        if key in out:
            continue
        intervals.sort()
        merged = []
        for s0, s1 in intervals:
            if s1 <= s0:
                continue
            if merged and s0 <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
            else:
                merged.append((s0, s1))
        if merged:
            out[key] = merged
    return out


def _locked_indices_for_dim(lock_spec, dim: int, device):
    """Return (idx_M, idx_F) index tensors on device, or (None, None) when unlocked."""
    import torch
    if lock_spec is None:
        return None, None
    if lock_spec == "full":
        return torch.arange(dim, device=device, dtype=torch.long), torch.empty(0, device=device, dtype=torch.long)
    mask_m = torch.zeros(dim, dtype=torch.bool, device=device)
    for s0, s1 in lock_spec:
        lo = max(0, int(s0))
        hi = min(dim, int(s1))
        if hi > lo:
            mask_m[lo:hi] = True
    if not mask_m.any():
        return None, None
    idx_m = torch.nonzero(mask_m, as_tuple=False).squeeze(1)
    idx_f = torch.nonzero(~mask_m, as_tuple=False).squeeze(1)
    return idx_m, idx_f


def _compute_stage1_and_hessian_diff(
    model,
    calib_ids_cpu,
    split_idx: int,
    loc_items: list[dict],
    tok,
    bits: int = 3,
    gsize: int = 128,
    bsize: int = 128,
    cot_mix_weight: float = 0.5,
    ctx_weight: float = 1.0,
    cot_score_beta: float = 0.25,
    use_hadamard: bool = True,
    use_sign_flip: bool = True,
    rad_seed: int = 20261125,
    batch_size: int = 8,
    loc_mode: str = "hessian_diff",
    group_dim: int = 128,
    loc_tail_len: int = 128,
    loc_ablation_mode: str = "premise_ablation",
    store_err_cache: bool = True,
    locked_selections: set | None = None,
    locked_granularity: str = "head_group",
    loc_max_seqlen: int = 1024,
):
    """Layerwise Hadamard-rotated Dual-Subspace GPTQ-3 + optional H_ctx or in-loop progressive locking."""
    import torch
    t0 = time.monotonic()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    n_seq, _ = calib_ids_cpu.shape
    eff_bs = _pick_uniform_batch_size(n_seq, batch_size)
    locked_map = _build_locked_mask_map(locked_selections, granularity=locked_granularity)

    inps, l_args, l_kwargs = _capture_first_layer_inputs(model, calib_ids_cpu, eff_bs, dev)
    l_kwargs["use_cache"] = False
    outs = torch.zeros_like(inps)

    use_hdiff = (loc_mode == "hessian_diff") and len(loc_items) > 0
    if use_hdiff:
        clean_t, abl_t, clean_m, abl_m, eff_tail = _build_aligned_loc_batches(
            tok,
            loc_items,
            max_seqlen=int(loc_max_seqlen),
            tail_len=loc_tail_len,
            loc_ablation_mode=loc_ablation_mode,
        )
        loc_bs = _pick_uniform_batch_size(clean_t.shape[0], 4)
        inps_c, c_args, c_kwargs = _capture_first_layer_inputs(model, clean_t, loc_bs, dev, attention_mask_cpu=clean_m)
        inps_a, a_args, a_kwargs = _capture_first_layer_inputs(model, abl_t, loc_bs, dev, attention_mask_cpu=abl_m)
        outs_c = torch.zeros_like(inps_c)
        outs_a = torch.zeros_like(inps_a)
        pos_c = torch.clamp(clean_m.cumsum(dim=-1) - 1, min=0).to(dev)
        pos_a = torch.clamp(abl_m.cumsum(dim=-1) - 1, min=0).to(dev)
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb.to(dev)
    else:
        inps_c = inps_a = outs_c = outs_a = clean_m = abl_m = pos_c = pos_a = None
        c_args = a_args = ()
        c_kwargs = a_kwargs = {}
        loc_bs = eff_tail = 0

    proj_records = []
    slice_records = []
    err_cache = {}  # populated only if loc_mode == "taylor_kl"
    n_layers = len(model.model.layers)

    def _loc_layer_call(layer_mod, xb, pb, mb_cpu, base_args, base_kwargs):
        kw = dict(base_kwargs)
        kw["position_ids"] = pb
        kw["use_cache"] = False
        kw["attention_mask"] = _build_4d_causal_attention_mask(model, mb_cpu, xb, position_ids=pb)
        if hasattr(model.model, "rotary_emb"):
            kw["position_embeddings"] = model.model.rotary_emb(xb, pb)
        elif "position_embeddings" in base_kwargs:
            kw["position_embeddings"] = base_kwargs["position_embeddings"]
        return layer_mod(xb, *base_args, **kw)

    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            layer.to(dev)
            stage_Ha, stage_Hb, stage_Hctx = {}, {}, {}
            stage_na, stage_nb, stage_nctx = {}, {}, {}
            handles = []
            mode_flag = ["a"]  # "a" = wiki, "b" = cot, "ctx_c" / "ctx_a"
            ctx_clean_buf = {}
            current_valid_mask = [None]

            for hook_pname, _ in GPTQ_STAGES:
                hm = _get_submod(layer, hook_pname)
                d_in = hm.in_features
                stage_Ha[hook_pname] = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
                stage_Hb[hook_pname] = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
                stage_na[hook_pname] = 0
                stage_nb[hook_pname] = 0
                if use_hdiff:
                    stage_Hctx[hook_pname] = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
                    stage_nctx[hook_pname] = 0

                def make_hook(key):
                    def hook(_m, inp, _out):
                        x = inp[0].detach()
                        mf = mode_flag[0]
                        if mf in ("a", "b"):
                            x2 = x.reshape(-1, x.shape[-1])
                            H_buf = stage_Hb[key] if mf == "b" else stage_Ha[key]
                            if mf == "b":
                                stage_nb[key] += x2.shape[0]
                            else:
                                stage_na[key] += x2.shape[0]
                            for c0 in range(0, x2.shape[0], 2048):
                                xc = x2[c0 : c0 + 2048].float()
                                if not torch.isfinite(xc).all():
                                    xc = torch.nan_to_num(xc, nan=0.0, posinf=0.0, neginf=0.0)
                                H_buf.addmm_(xc.t(), xc)
                        elif mf == "ctx_c":
                            vm = current_valid_mask[0]
                            x3 = x.reshape(vm.shape[0], -1, x.shape[-1])
                            ctx_clean_buf[key] = x3[:, -eff_tail:, :].float()
                        elif mf == "ctx_a":
                            vm = current_valid_mask[0]
                            x3 = x.reshape(vm.shape[0], -1, x.shape[-1])
                            xa = x3[:, -eff_tail:, :].float()
                            dx_3d = (ctx_clean_buf.pop(key) - xa) * vm.unsqueeze(-1).float()
                            n_valid = int(vm.sum().item())
                            if n_valid > 0:
                                dx = dx_3d.reshape(-1, dx_3d.shape[-1])
                                if not torch.isfinite(dx).all():
                                    dx = torch.nan_to_num(dx, nan=0.0, posinf=0.0, neginf=0.0)
                                stage_nctx[key] += n_valid
                                stage_Hctx[key].addmm_(dx.t(), dx)
                    return hook

                handles.append(hm.register_forward_hook(make_hook(hook_pname)))

            for i in range(0, n_seq, eff_bs):
                mode_flag[0] = "b" if i >= split_idx else "a"
                _ = layer(inps[i : i + eff_bs].to(dev), *l_args, **l_kwargs)

            if use_hdiff:
                for i in range(0, clean_t.shape[0], loc_bs):
                    current_valid_mask[0] = (
                        clean_m[i : i + loc_bs, -eff_tail:] * abl_m[i : i + loc_bs, -eff_tail:]
                    ).to(dev)
                    mode_flag[0] = "ctx_c"
                    _ = _loc_layer_call(
                        layer,
                        inps_c[i : i + loc_bs].to(dev),
                        pos_c[i : i + loc_bs],
                        clean_m[i : i + loc_bs],
                        c_args,
                        c_kwargs,
                    )
                    mode_flag[0] = "ctx_a"
                    _ = _loc_layer_call(
                        layer,
                        inps_a[i : i + loc_bs].to(dev),
                        pos_a[i : i + loc_bs],
                        abl_m[i : i + loc_bs],
                        a_args,
                        a_kwargs,
                    )

            for hnd in handles:
                hnd.remove()

            for s_idx, (hook_pname, group_names) in enumerate(GPTQ_STAGES):
                Ha = stage_Ha.pop(hook_pname)
                Hb = stage_Hb.pop(hook_pname)
                Ha.mul_(2.0 / max(stage_na[hook_pname], 1))
                Hb.mul_(2.0 / max(stage_nb[hook_pname], 1))
                h_shift = float((Hb - Ha).norm().item() / max(Ha.norm().item(), 1e-8))
                H_mix = (1.0 - float(cot_mix_weight)) * Ha + float(cot_mix_weight) * Hb

                if use_hdiff:
                    H_ctx = stage_Hctx.pop(hook_pname)
                    H_ctx.mul_(2.0 / max(stage_nctx[hook_pname], 1))
                else:
                    H_ctx = torch.zeros_like(Hb)

                mods = [(pname, _get_submod(layer, pname)) for pname in group_names]
                d_in = mods[0][1].in_features
                stage_is_col = hook_pname in COL_SLICED_PROJS
                w_fp16_list = [m.weight.data.clone() for _, m in mods]
                W_orig_list = [w.float() for w in w_fp16_list]

                # Check if any projection in this stage has in-loop progressive locks
                stage_locks = [locked_map.get((li, pname)) for pname, _ in mods]
                has_any_lock = any(lk is not None for lk in stage_locks)

                if not has_any_lock:
                    # Standard full-matrix Hadamard-GPTQ path (Phase 1 / non-progressive)
                    if use_hadamard:
                        factors, is_full = resolve_hadamard_factors(d_in)
                        mats_for_inv = _build_kronecker_factor_tensors(factors if is_full else (factors[-1],), dev)
                        if use_sign_flip:
                            s_vec = make_rademacher_signs(d_in, rad_seed, layer_idx=li, proj_idx=s_idx)
                            signs_t = torch.tensor(s_vec, dtype=torch.float32, device=dev)
                        else:
                            signs_t = None
                        H_rot = _rotate_hessian_torch(H_mix, mats_for_inv, signs=signs_t)
                        W_rot_list = [
                            _apply_kronecker_right_torch(W0, mats_for_inv, signs=signs_t, transpose_factors=False)
                            for W0 in W_orig_list
                        ]
                        Q_rot_list, used_damp = _gptq_quant_stage(W_rot_list, H_rot, bits=bits, gsize=gsize, bsize=bsize)
                        Q_list = [
                            _apply_kronecker_right_torch(Qr, mats_for_inv, signs=signs_t, transpose_factors=True)
                            for Qr in Q_rot_list
                        ]
                        del H_rot, W_rot_list, Q_rot_list, mats_for_inv
                        if signs_t is not None:
                            del signs_t
                    else:
                        Q_list, used_damp = _gptq_quant_stage(W_orig_list, H_mix, bits=bits, gsize=gsize, bsize=bsize)
                    Q_cast_list = [Q.to(m.weight.dtype) for (_, m), Q in zip(mods, Q_list)]
                    del Q_list
                elif not stage_is_col:
                    # Row-sliced projections (q/k/v/gate/up): locked rows stay strictly at FP16 (0.0 err);
                    # unlocked rows share H_mix and are Hadamard-GPTQ quantized cleanly.
                    active_indices = []
                    W_sub_list = []
                    idx_pairs = []
                    for idx_m_pos, ((pname, m), w_fp16, W_orig, lk) in enumerate(
                        zip(mods, w_fp16_list, W_orig_list, stage_locks)
                    ):
                        idx_M, idx_F = _locked_indices_for_dim(lk, int(W_orig.shape[0]), dev)
                        idx_pairs.append((idx_M, idx_F))
                        if idx_F is None:
                            active_indices.append(idx_m_pos)
                            W_sub_list.append(W_orig)
                        elif idx_F.numel() > 0:
                            active_indices.append(idx_m_pos)
                            W_sub_list.append(W_orig[idx_F, :])

                    Q_cast_list = [w_fp16.clone() for w_fp16 in w_fp16_list]
                    used_damp = 0.0
                    if W_sub_list:
                        if use_hadamard:
                            factors, is_full = resolve_hadamard_factors(d_in)
                            mats_to_use = _build_kronecker_factor_tensors(factors if is_full else (factors[-1],), dev)
                            if use_sign_flip:
                                s_vec = make_rademacher_signs(d_in, rad_seed, layer_idx=li, proj_idx=s_idx)
                                signs_t = torch.tensor(s_vec, dtype=torch.float32, device=dev)
                            else:
                                signs_t = None
                            H_rot = _rotate_hessian_torch(H_mix, mats_to_use, signs=signs_t)
                            W_rot_sub = [
                                _apply_kronecker_right_torch(Ws, mats_to_use, signs=signs_t, transpose_factors=False)
                                for Ws in W_sub_list
                            ]
                            Q_rot_sub, used_damp = _gptq_quant_stage(
                                W_rot_sub, H_rot, bits=bits, gsize=gsize, bsize=bsize
                            )
                            Q_sub_list = [
                                _apply_kronecker_right_torch(Qr, mats_to_use, signs=signs_t, transpose_factors=True)
                                for Qr in Q_rot_sub
                            ]
                            del H_rot, W_rot_sub, Q_rot_sub, mats_to_use
                            if signs_t is not None:
                                del signs_t
                        else:
                            Q_sub_list, used_damp = _gptq_quant_stage(
                                W_sub_list, H_mix, bits=bits, gsize=gsize, bsize=bsize
                            )
                        for pos, Q_sub in zip(active_indices, Q_sub_list):
                            _pname_p, m_p = mods[pos]
                            idx_M, idx_F = idx_pairs[pos]
                            if idx_F is None:
                                Q_cast_list[pos] = Q_sub.to(m_p.weight.dtype)
                            else:
                                Q_cast_list[pos][idx_F, :] = Q_sub.to(m_p.weight.dtype)
                                assert float(
                                    (Q_cast_list[pos][idx_M, :].float() - W_orig_list[pos][idx_M, :]).abs().max().item()
                                ) == 0.0
                        del Q_sub_list
                    del W_sub_list
                else:
                    # Column-sliced projections (o_proj, down_proj): constrained subspace orthogonal
                    # rotation R_eff = R_F (+) I_M strictly on unlocked columns (W_F, H_FF).
                    Q_cast_list = [w_fp16.clone() for w_fp16 in w_fp16_list]
                    used_damp = 0.0
                    for pos, ((pname, m), w_fp16, W_orig, lk) in enumerate(
                        zip(mods, w_fp16_list, W_orig_list, stage_locks)
                    ):
                        idx_M, idx_F = _locked_indices_for_dim(lk, d_in, dev)
                        if idx_F is None:
                            # Unlocked fallback if stage had multiple projs
                            if use_hadamard:
                                factors, is_full = resolve_hadamard_factors(d_in)
                                mats_to_use = _build_kronecker_factor_tensors(factors if is_full else (factors[-1],), dev)
                                signs_t = (
                                    torch.tensor(
                                        make_rademacher_signs(d_in, rad_seed, layer_idx=li, proj_idx=s_idx),
                                        dtype=torch.float32,
                                        device=dev,
                                    )
                                    if use_sign_flip
                                    else None
                                )
                                H_rot = _rotate_hessian_torch(H_mix, mats_to_use, signs=signs_t)
                                W_rot = _apply_kronecker_right_torch(
                                    W_orig, mats_to_use, signs=signs_t, transpose_factors=False
                                )
                                Q_rot_l, used_damp = _gptq_quant_stage(
                                    [W_rot], H_rot, bits=bits, gsize=gsize, bsize=bsize
                                )
                                Q_full = _apply_kronecker_right_torch(
                                    Q_rot_l[0], mats_to_use, signs=signs_t, transpose_factors=True
                                )
                                del H_rot, W_rot, Q_rot_l, mats_to_use
                                if signs_t is not None:
                                    del signs_t
                            else:
                                Q_l, used_damp = _gptq_quant_stage([W_orig], H_mix, bits=bits, gsize=gsize, bsize=bsize)
                                Q_full = Q_l[0]
                            Q_cast_list[pos] = Q_full.to(m.weight.dtype)
                        elif idx_F.numel() == 0:
                            # 100% locked at FP16
                            used_damp = 0.0
                        else:
                            d_F = int(idx_F.numel())
                            W_F = W_orig[:, idx_F]
                            H_FF = H_mix[idx_F][:, idx_F]
                            H_FF = 0.5 * (H_FF + H_FF.t())
                            if use_hadamard:
                                factors_F, is_full_F, _h_mode = _resolve_hadamard_for_subdim(
                                    d_F, preferred_block=group_dim
                                )
                                if factors_F is not None:
                                    mats_F = _build_kronecker_factor_tensors(
                                        factors_F if is_full_F else (factors_F[-1],), dev
                                    )
                                    signs_F = (
                                        torch.tensor(
                                            make_rademacher_signs(d_F, rad_seed, layer_idx=li, proj_idx=s_idx),
                                            dtype=torch.float32,
                                            device=dev,
                                        )
                                        if use_sign_flip
                                        else None
                                    )
                                    H_rot_F = _rotate_hessian_torch(H_FF, mats_F, signs=signs_F)
                                    W_rot_F = _apply_kronecker_right_torch(
                                        W_F, mats_F, signs=signs_F, transpose_factors=False
                                    )
                                    Q_rot_F_l, used_damp = _gptq_quant_stage(
                                        [W_rot_F], H_rot_F, bits=bits, gsize=gsize, bsize=bsize
                                    )
                                    Q_F = _apply_kronecker_right_torch(
                                        Q_rot_F_l[0], mats_F, signs=signs_F, transpose_factors=True
                                    )
                                    del H_rot_F, W_rot_F, Q_rot_F_l, mats_F
                                    if signs_F is not None:
                                        del signs_F
                                else:
                                    Q_F_l, used_damp = _gptq_quant_stage(
                                        [W_F], H_FF, bits=bits, gsize=gsize, bsize=bsize
                                    )
                                    Q_F = Q_F_l[0]
                            else:
                                Q_F_l, used_damp = _gptq_quant_stage(
                                    [W_F], H_FF, bits=bits, gsize=gsize, bsize=bsize
                                )
                                Q_F = Q_F_l[0]
                            Q_cast_list[pos][:, idx_F] = Q_F.to(m.weight.dtype)
                            assert float(
                                (Q_cast_list[pos][:, idx_M].float() - W_orig[:, idx_M]).abs().max().item()
                            ) == 0.0
                            del W_F, H_FF, Q_F

                for (pname, m), W_orig, Q_cast in zip(mods, W_orig_list, Q_cast_list):
                    E = Q_cast.float() - W_orig
                    la = max(float((E * (E @ Ha)).sum().item()), 0.0)
                    lb = max(float((E * (E @ Hb)).sum().item()), 0.0)
                    l_ctx = max(float((E * (E @ H_ctx)).sum().item()), 0.0) if use_hdiff else 0.0
                    wa = float((W_orig * (W_orig @ Ha)).sum().item())
                    wb = float((W_orig * (W_orig @ Hb)).sum().item())
                    surg_score = float(ctx_weight) * l_ctx + float(cot_score_beta) * lb

                    proj_records.append(dict(
                        layer=li, proj=pname, params=int(W_orig.numel()),
                        loss_a=round(la, 4), loss_b=round(lb, 4), loss_ctx=round(l_ctx, 4),
                        rel_loss_a=round(la / max(wa, 1e-12), 8),
                        rel_loss_b=round(lb / max(wb, 1e-12), 8),
                        h_shift_rel=round(h_shift, 6),
                        damp=used_damp,
                        surgical_score=round(surg_score, 6),
                    ))
                    if use_hdiff:
                        H_ctx_scaled = float(ctx_weight) * H_ctx
                        slice_records.extend(
                            _score_stage_slices(E, H_ctx_scaled + float(cot_score_beta) * Hb, H_ctx_scaled, Hb, pname, li, group_dim=group_dim, beta=cot_score_beta)
                        )
                    elif loc_mode == "taylor_kl":
                        slice_records.extend(
                            _score_stage_slices(E, float(cot_score_beta) * Hb, torch.zeros_like(Hb), Hb, pname, li, group_dim=group_dim, beta=cot_score_beta)
                        )
                    if loc_mode == "taylor_kl" and store_err_cache:
                        err_cache[(li, pname)] = E.half().cpu()
                    m.weight.data.copy_(Q_cast)
                    del E
                del Ha, Hb, H_mix, H_ctx, w_fp16_list, W_orig_list, Q_cast_list
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Pass 2: propagate quantized (or hybrid FP16+3-bit when progressively locked) activations
            for i in range(0, n_seq, eff_bs):
                o = layer(inps[i : i + eff_bs].to(dev), *l_args, **l_kwargs)
                o = o[0] if isinstance(o, tuple) else o
                outs[i : i + eff_bs] = o.detach().cpu()
            if use_hdiff:
                for i in range(0, clean_t.shape[0], loc_bs):
                    oc = _loc_layer_call(
                        layer,
                        inps_c[i : i + loc_bs].to(dev),
                        pos_c[i : i + loc_bs],
                        clean_m[i : i + loc_bs],
                        c_args,
                        c_kwargs,
                    )
                    oa = _loc_layer_call(
                        layer,
                        inps_a[i : i + loc_bs].to(dev),
                        pos_a[i : i + loc_bs],
                        abl_m[i : i + loc_bs],
                        a_args,
                        a_kwargs,
                    )
                    outs_c[i : i + loc_bs] = (oc[0] if isinstance(oc, tuple) else oc).detach().cpu()
                    outs_a[i : i + loc_bs] = (oa[0] if isinstance(oa, tuple) else oa).detach().cpu()
                inps_c, outs_c = outs_c, inps_c
                inps_a, outs_a = outs_a, inps_a

            layer.to("cpu")
            inps, outs = outs, inps
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (li + 1) % 8 == 0 or li == n_layers - 1:
                print(f"[dual-subspace] layer {li + 1}/{n_layers} ({time.monotonic() - t0:.1f}s)", flush=True)

    if use_hdiff and hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cpu")
    del inps, outs, l_args, l_kwargs
    if use_hdiff:
        del inps_c, inps_a, outs_c, outs_a, pos_c, pos_a, c_args, c_kwargs, a_args, a_kwargs
    gc.collect()
    return proj_records, slice_records, err_cache, round(time.monotonic() - t0, 2)


def _should_offload_taylor_grads(approx_params: int, offload_grads: bool | None = None) -> bool:
    """Auto-enable CPU gradient offload for >= 6B models (or obey explicit boolean override)."""
    if offload_grads is not None:
        return bool(offload_grads)
    return int(approx_params) >= 6_000_000_000


def _compute_taylor_kl_scores(
    snap_dir: Path,
    loc_items: list[dict],
    tok,
    err_cache: dict | None,
    proj_records: list[dict],
    cot_score_beta: float = 0.25,
    group_dim: int = 128,
    slice_records_in: list[dict] | None = None,
    model_fp=None,
    ckpt_base_dir: Path | None = None,
    score_norm: str = "normalized",
    taylor_mode: str = "signed_slice",
    loc_tail_len: int = 64,
    loc_ablation_mode: str = "premise_ablation",
    dual_gamma: float = 0.0,
    dual_prefix_tail_len: int = 32,
    loc_max_seqlen: int = 1024,
    loc_clip_stats_out: dict | None = None,
    offload_grads: bool | None = None,
):
    """1-pass (or 2-pass dual-scale) gradient-checkpointed Contextual-KL Taylor/Fisher sensitivity."""
    import contextlib
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    if err_cache is None and ckpt_base_dir is None:
        raise ValueError("Either err_cache or ckpt_base_dir must be provided to _compute_taylor_kl_scores.")
    if taylor_mode not in ("signed_slice", "elem_abs"):
        raise ValueError(f"Unsupported taylor_mode: {taylor_mode}")
    if loc_ablation_mode not in ("premise_ablation", "neutral_prefix"):
        raise ValueError(f"Unsupported loc_ablation_mode: {loc_ablation_mode}")
    if int(loc_tail_len) < 1:
        raise ValueError(f"loc_tail_len must be >= 1, got {loc_tail_len}")
    g_dual = float(dual_gamma)
    if not (0.0 <= g_dual <= 1.0):
        raise ValueError(f"dual_gamma must be in [0.0, 1.0], got {dual_gamma}")
    if int(dual_prefix_tail_len) < 1:
        raise ValueError(f"dual_prefix_tail_len must be >= 1, got {dual_prefix_tail_len}")
    if int(loc_max_seqlen) < 2:
        raise ValueError(f"loc_max_seqlen must be >= 2, got {loc_max_seqlen}")

    t0 = time.monotonic()
    owns_model = model_fp is None
    if owns_model:
        dev_map = "balanced" if torch.cuda.device_count() >= 2 else ({"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"})
        model_fp = AutoModelForCausalLM.from_pretrained(
            snap_dir, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map=dev_map
        )
    if hasattr(model_fp, "config"):
        model_fp.config.use_cache = False
    model_fp.train()
    model_fp.zero_grad(set_to_none=True)
    for p in model_fp.parameters():
        p.requires_grad_(False)
    target_weights = []
    for li, layer in enumerate(model_fp.model.layers):
        for pname in PROJ_NAMES:
            w = _get_submod(layer, pname).weight
            w.requires_grad_(True)
            target_weights.append((li, pname, w))
    approx_params = sum(p.numel() for p in model_fp.parameters())
    use_grad_offload = _should_offload_taylor_grads(approx_params, offload_grads=offload_grads)
    if hasattr(model_fp, "enable_input_require_grads"):
        model_fp.enable_input_require_grads()
    if hasattr(model_fp, "gradient_checkpointing_enable"):
        try:
            model_fp.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model_fp.gradient_checkpointing_enable()

    proj_map = {(r["layer"], r["proj"]): r for r in proj_records}
    pre_slice_lb = {
        (int(r["layer"]), str(r["proj"]), int(r["group_idx"])): float(r.get("loss_b", 0.0))
        for r in (slice_records_in or [])
    }
    in_dev = next(model_fp.model.embed_tokens.parameters()).device

    def _run_single_taylor_pass(abl_mode: str, tail_req: int):
        clip_stats = {}
        clean_t, abl_t, clean_m, abl_m, eff_tail = _build_aligned_loc_batches(
            tok,
            loc_items,
            max_seqlen=int(loc_max_seqlen),
            tail_len=int(tail_req),
            loc_ablation_mode=abl_mode,
            clip_stats_out=clip_stats,
        )
        model_fp.zero_grad(set_to_none=True)
        grad_cpu_acc = {}
        hook_handles = []
        if use_grad_offload:
            # Accumulate on CPU in param.grad.dtype (FP16 for FP16 models -> 13.0 GiB on 8B vs 26.0 GiB FP32,
            # fitting Kaggle 2xT4 24.3 GiB system RAM while matching GPU FP16 accumulation bit-for-bit).
            def _make_offload_hook(key):
                def _hook(param):
                    g = param.grad
                    if g is not None:
                        g_cpu = g.detach().cpu()
                        if key in grad_cpu_acc:
                            grad_cpu_acc[key].add_(g_cpu)
                        else:
                            grad_cpu_acc[key] = g_cpu.clone() if g.device.type == "cpu" else g_cpu
                        param.grad = None
                return _hook

            for li_w, pname_w, w_t in target_weights:
                hook_handles.append(w_t.register_post_accumulate_grad_hook(_make_offload_hook((li_w, pname_w))))

        try:
            for i in range(clean_t.shape[0]):
                ci = clean_t[i : i + 1].to(in_dev)
                ai = abl_t[i : i + 1].to(in_dev)
                cm = clean_m[i : i + 1].to(in_dev)
                am = abl_m[i : i + 1].to(in_dev)
                with torch.no_grad():
                    lp_clean = F.log_softmax(
                        model_fp(input_ids=ci, attention_mask=cm, use_cache=False).logits[:, -eff_tail:, :].float(), dim=-1
                    )
                lp_abl = F.log_softmax(
                    model_fp(input_ids=ai, attention_mask=am, use_cache=False).logits[:, -eff_tail:, :].float(), dim=-1
                )
                vm = (cm[:, -eff_tail:] * am[:, -eff_tail:]).to(lp_abl.device).unsqueeze(-1).float()
                kl_per_tok = F.kl_div(lp_abl, lp_clean.to(lp_abl.device), log_target=True, reduction="none")
                loss = (kl_per_tok * vm).sum() / max(clean_t.shape[0], 1)
                loss.backward()
                del lp_clean, lp_abl, kl_per_tok, vm, loss
        finally:
            for hnd in hook_handles:
                hnd.remove()
            hook_handles.clear()
            if use_grad_offload:
                model_fp.zero_grad(set_to_none=True)

        proj_ctx = {}
        slice_ctx = {}
        slice_meta = {}
        nonnull_grad_projs = 0
        nonzero_grad_projs = 0

        with contextlib.ExitStack() as stack:
            shard_handles = {}
            wmap = None
            single_p = None
            if err_cache is None:
                from safetensors.torch import safe_open
                base_dir = Path(ckpt_base_dir)
                idx_p = base_dir / "model.safetensors.index.json"
                single_p = base_dir / "model.safetensors"
                if idx_p.exists():
                    wmap = json.loads(idx_p.read_text(encoding="utf8"))["weight_map"]
                elif not single_p.exists():
                    raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {base_dir}")

            def _get_err_tensor(li: int, pname: str, w_fp_cpu):
                if err_cache is not None:
                    return err_cache[(li, pname)].float()
                tkey = f"model.layers.{li}.{pname}.weight"
                spath = str((Path(ckpt_base_dir) / wmap[tkey]) if wmap is not None else single_p)
                if spath not in shard_handles:
                    shard_handles[spath] = stack.enter_context(safe_open(spath, framework="pt", device="cpu"))
                q_cast = shard_handles[spath].get_tensor(tkey).float()
                return q_cast - w_fp_cpu.float()

            with torch.no_grad():
                for li, layer in enumerate(model_fp.model.layers):
                    for pname in PROJ_NAMES:
                        m = _get_submod(layer, pname)
                        grad = grad_cpu_acc.pop((li, pname), None) if use_grad_offload else m.weight.grad
                        w_fp_cpu = m.weight.data.detach().cpu() if err_cache is None else None
                        E = _get_err_tensor(li, pname, w_fp_cpu)
                        if grad is not None:
                            nonnull_grad_projs += 1
                            if float(grad.detach().abs().max().item()) > 0.0:
                                nonzero_grad_projs += 1
                            prod_mat = grad.float().cpu() * E
                            if taylor_mode == "signed_slice":
                                l_ctx = float(abs(prod_mat.sum().item()))
                            else:
                                taylor_mat = prod_mat.abs()
                                l_ctx = float(taylor_mat.sum().item())
                        else:
                            prod_mat = torch.zeros_like(E)
                            taylor_mat = prod_mat
                            l_ctx = 0.0
                        m.weight.grad = None
                        proj_ctx[(li, pname)] = l_ctx
                        rec = proj_map[(li, pname)]
                        d_out, d_in = int(E.shape[0]), int(E.shape[1])
                        total_p = max(d_out * d_in, 1)
                        if pname in ROW_SLICED_PROJS:
                            if taylor_mode == "signed_slice":
                                row_signed = prod_mat.sum(dim=1)
                            else:
                                row_s = taylor_mat.sum(dim=1)
                            for g, s0 in enumerate(range(0, d_out, group_dim)):
                                s1 = min(s0 + group_dim, d_out)
                                slice_w = s1 - s0
                                slice_params = int(slice_w * d_in)
                                sc = (
                                    float(abs(row_signed[s0:s1].sum().item()))
                                    if (grad is not None and taylor_mode == "signed_slice")
                                    else (float(row_s[s0:s1].sum().item()) if grad is not None else 0.0)
                                )
                                slice_lb = pre_slice_lb.get(
                                    (li, pname, g), (slice_params / total_p) * float(rec["loss_b"])
                                )
                                skey = (li, pname, g)
                                slice_ctx[skey] = sc
                                slice_meta[skey] = ("row", s0, s1, slice_params, slice_lb)
                        else:
                            if taylor_mode == "signed_slice":
                                col_signed = prod_mat.sum(dim=0)
                            else:
                                col_s = taylor_mat.sum(dim=0)
                            for g, s0 in enumerate(range(0, d_in, group_dim)):
                                s1 = min(s0 + group_dim, d_in)
                                slice_w = s1 - s0
                                slice_params = int(d_out * slice_w)
                                sc = (
                                    float(abs(col_signed[s0:s1].sum().item()))
                                    if (grad is not None and taylor_mode == "signed_slice")
                                    else (float(col_s[s0:s1].sum().item()) if grad is not None else 0.0)
                                )
                                slice_lb = pre_slice_lb.get(
                                    (li, pname, g), (slice_params / total_p) * float(rec["loss_b"])
                                )
                                skey = (li, pname, g)
                                slice_ctx[skey] = sc
                                slice_meta[skey] = ("col", s0, s1, slice_params, slice_lb)
                        del prod_mat, grad
                        if taylor_mode == "elem_abs":
                            del taylor_mat
        grad_cpu_acc.clear()

        if nonnull_grad_projs == 0 or nonzero_grad_projs == 0:
            raise RuntimeError(
                f"taylor_kl gradient check failed: nonnull_grad_projs={nonnull_grad_projs}, "
                f"nonzero_grad_projs={nonzero_grad_projs}. Check enable_input_require_grads() and use_reentrant=False."
            )
        return proj_ctx, slice_ctx, slice_meta, eff_tail, clip_stats, nonnull_grad_projs, nonzero_grad_projs

    slice_records = []
    if g_dual == 0.0:
        proj_ctx, slice_ctx, slice_meta, eff_tail, clip_stats, nn_g, nz_g = _run_single_taylor_pass(
            loc_ablation_mode, int(loc_tail_len)
        )
        if loc_clip_stats_out is not None:
            loc_clip_stats_out.clear()
            loc_clip_stats_out.update(clip_stats)
        for (li, pname), rec in proj_map.items():
            l_ctx = float(proj_ctx[(li, pname)])
            rec["loss_ctx"] = l_ctx
            rec["surgical_score"] = l_ctx + float(cot_score_beta) * float(rec["loss_b"])
        for skey, (axis, s0, s1, slice_params, slice_lb) in slice_meta.items():
            li, pname, g = skey
            sc = float(slice_ctx[skey])
            lb_f = float(slice_lb)
            slice_records.append(dict(
                layer=li, proj=pname, group_idx=g, slice_axis=axis,
                slice_start=s0, slice_end=s1, params=slice_params,
                loss_ctx=sc, loss_b=lb_f,
                surgical_score=sc + float(cot_score_beta) * lb_f,
            ))
        eff_tail_log = str(eff_tail)
    elif g_dual == 1.0:
        proj_pref, slice_pref, slice_meta, eff_tail_p, clip_pref, nn_g, nz_g = _run_single_taylor_pass(
            "neutral_prefix", int(dual_prefix_tail_len)
        )
        if loc_clip_stats_out is not None:
            loc_clip_stats_out.clear()
            loc_clip_stats_out.update({
                "neutral_prefix": clip_pref,
                "n_clipped": clip_pref["n_clipped"],
                "max_raw_len": clip_pref["max_raw_len"],
                "max_seqlen": int(loc_max_seqlen),
            })
        for (li, pname), rec in proj_map.items():
            l_pref = float(proj_pref[(li, pname)])
            rec["loss_ctx_premise"] = 0.0
            rec["loss_ctx_prefix"] = l_pref
            rec["loss_ctx"] = l_pref
            rec["surgical_score"] = l_pref + float(cot_score_beta) * float(rec["loss_b"])
        for skey, (axis, s0, s1, slice_params, slice_lb) in slice_meta.items():
            li, pname, g = skey
            sc_pref = float(slice_pref[skey])
            lb_f = float(slice_lb)
            slice_records.append(dict(
                layer=li, proj=pname, group_idx=g, slice_axis=axis,
                slice_start=s0, slice_end=s1, params=slice_params,
                loss_ctx_premise=0.0,
                loss_ctx_prefix=sc_pref,
                loss_ctx=sc_pref,
                loss_b=lb_f,
                surgical_score=sc_pref + float(cot_score_beta) * lb_f,
            ))
        eff_tail_log = f"prefix:{eff_tail_p}"
    else:
        proj_prem, slice_prem, slice_meta, eff_tail_prem, clip_prem, nn_g1, nz_g1 = _run_single_taylor_pass(
            "premise_ablation", int(loc_tail_len)
        )
        proj_pref, slice_pref, _meta2, eff_tail_pref, clip_pref, nn_g2, nz_g2 = _run_single_taylor_pass(
            "neutral_prefix", int(dual_prefix_tail_len)
        )
        nn_g = min(nn_g1, nn_g2)
        nz_g = min(nz_g1, nz_g2)
        if loc_clip_stats_out is not None:
            loc_clip_stats_out.clear()
            loc_clip_stats_out.update({
                "premise_ablation": clip_prem,
                "neutral_prefix": clip_pref,
                "n_clipped": clip_prem["n_clipped"] + clip_pref["n_clipped"],
                "max_raw_len": max(clip_prem["max_raw_len"], clip_pref["max_raw_len"]),
                "max_seqlen": int(loc_max_seqlen),
            })
        for (li, pname), rec in proj_map.items():
            l_prem = float(proj_prem[(li, pname)])
            l_pref = float(proj_pref[(li, pname)])
            l_comb = (1.0 - g_dual) * l_prem + g_dual * l_pref
            rec["loss_ctx_premise"] = l_prem
            rec["loss_ctx_prefix"] = l_pref
            rec["loss_ctx"] = l_comb
            rec["surgical_score"] = l_comb + float(cot_score_beta) * float(rec["loss_b"])
        for skey, (axis, s0, s1, slice_params, slice_lb) in slice_meta.items():
            li, pname, g = skey
            sc_prem = float(slice_prem[skey])
            sc_pref = float(slice_pref[skey])
            sc_comb = (1.0 - g_dual) * sc_prem + g_dual * sc_pref
            lb_f = float(slice_lb)
            slice_records.append(dict(
                layer=li, proj=pname, group_idx=g, slice_axis=axis,
                slice_start=s0, slice_end=s1, params=slice_params,
                loss_ctx_premise=sc_prem,
                loss_ctx_prefix=sc_pref,
                loss_ctx=sc_comb,
                loss_b=lb_f,
                surgical_score=sc_comb + float(cot_score_beta) * lb_f,
            ))
        eff_tail_log = f"prem:{eff_tail_prem}+pref:{eff_tail_pref}"

    apply_surgical_score_normalization(
        proj_records, beta=cot_score_beta, score_norm=score_norm, dual_gamma=g_dual
    )
    apply_surgical_score_normalization(
        slice_records, beta=cot_score_beta, score_norm=score_norm, dual_gamma=g_dual
    )

    if owns_model:
        del model_fp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        model_fp.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(
        f"[taylor-kl] scored {len(loc_items)} pairs in {time.monotonic() - t0:.1f}s "
        f"(taylor_mode={taylor_mode}, loc_ablation_mode={loc_ablation_mode}, dual_gamma={g_dual}, "
        f"loc_tail_len={eff_tail_log}, max_seqlen={loc_max_seqlen}, score_norm={score_norm}, "
        f"offload_grads={use_grad_offload}, nonnull={nn_g}, nonzero={nz_g})",
        flush=True,
    )
    return proj_records, slice_records


def _restore_all_layers_from_safetensors(model, snap_dir: Path):
    """Reset all transformer layer linear projections on model back to exact FP16 from safetensors."""
    all_projs = {(li, pname) for li in range(len(model.model.layers)) for pname in PROJ_NAMES}
    _restore_from_safetensors(model, snap_dir, all_projs, granularity="projection")


def _verify_locked_fp16_invariant(
    model,
    snap_dir: Path,
    selections: set,
    granularity: str = "projection",
) -> float:
    """Verify exact ||Q[M] - W_fp16[M]||_max == 0.0 against safetensors on CPU."""
    if not selections:
        return 0.0
    import torch
    from safetensors.torch import safe_open

    idx_p = snap_dir / "model.safetensors.index.json"
    single_p = snap_dir / "model.safetensors"
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text(encoding="utf8"))["weight_map"]
        def _shard_for(tkey: str) -> Path:
            return snap_dir / wmap[tkey]
    elif single_p.exists():
        def _shard_for(tkey: str) -> Path:
            return single_p
    else:
        raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {snap_dir}")

    by_shard = collections.defaultdict(list)
    for item in selections:
        if granularity == "head_group":
            li, pname, _g, axis, s0, s1 = item
            tkey = f"model.layers.{li}.{pname}.weight"
            by_shard[str(_shard_for(tkey))].append((li, pname, tkey, axis, s0, s1))
        else:
            li, pname = item
            tkey = f"model.layers.{li}.{pname}.weight"
            by_shard[str(_shard_for(tkey))].append((li, pname, tkey, None, None, None))

    max_err = 0.0
    with torch.no_grad():
        for shard_path, entries in by_shard.items():
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for li, pname, tkey, axis, s0, s1 in entries:
                    w0 = f.get_tensor(tkey)
                    m = _get_submod(model.model.layers[li], pname)
                    w_cand = m.weight.data.detach().cpu()
                    w0_cast = w0.to(w_cand.dtype)
                    if axis == "row":
                        diff = (w_cand[s0:s1, :].float() - w0_cast[s0:s1, :].float()).abs().max().item()
                    elif axis == "col":
                        diff = (w_cand[:, s0:s1].float() - w0_cast[:, s0:s1].float()).abs().max().item()
                    else:
                        diff = (w_cand.float() - w0_cast.float()).abs().max().item()
                    if diff > max_err:
                        max_err = float(diff)
    return float(max_err)


def _restore_from_safetensors(model, snap_dir: Path, selections: set, granularity: str = "projection"):
    """Zero-RAM FP16 restoration from sharded OR single-file HF safetensors."""
    import torch
    from safetensors.torch import safe_open

    idx_p = snap_dir / "model.safetensors.index.json"
    single_p = snap_dir / "model.safetensors"
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text(encoding="utf8"))["weight_map"]
        def _shard_for(tkey: str) -> Path:
            return snap_dir / wmap[tkey]
    elif single_p.exists():
        def _shard_for(tkey: str) -> Path:
            return single_p
    else:
        raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {snap_dir}")

    by_shard = collections.defaultdict(list)
    for item in selections:
        if granularity == "head_group":
            li, pname, _g, axis, s0, s1 = item
            tkey = f"model.layers.{li}.{pname}.weight"
            by_shard[str(_shard_for(tkey))].append((li, pname, tkey, axis, s0, s1))
        else:
            li, pname = item
            tkey = f"model.layers.{li}.{pname}.weight"
            by_shard[str(_shard_for(tkey))].append((li, pname, tkey, None, None, None))

    with torch.no_grad():
        for shard_path, entries in by_shard.items():
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for li, pname, tkey, axis, s0, s1 in entries:
                    w0 = f.get_tensor(tkey)
                    m = _get_submod(model.model.layers[li], pname)
                    if axis == "row":
                        m.weight.data[s0:s1, :].copy_(w0[s0:s1, :].to(m.weight.dtype))
                    elif axis == "col":
                        m.weight.data[:, s0:s1].copy_(w0[:, s0:s1].to(m.weight.dtype))
                    else:
                        m.weight.data.copy_(w0.to(m.weight.dtype))
    print(f"[restore] Restored {len(selections)} FP16 {granularity} units from safetensors", flush=True)


def _ref_cache_is_valid(
    ref_cache_dir: Path,
    split_name: str,
    batch_size: int,
    n_chunks: int,
    seqlen: int,
    model_tag: str = "",
    bos_parity: bool | None = None,
) -> bool:
    cdir = Path(ref_cache_dir)
    meta_p = cdir / f"fp16_{split_name}_meta.json"
    if not meta_p.exists():
        return False
    try:
        meta = json.loads(meta_p.read_text(encoding="utf8"))
    except Exception:
        return False
    if int(meta.get("batch_size", -1)) != int(batch_size):
        return False
    if int(meta.get("n_chunks", -1)) != int(n_chunks):
        return False
    if int(meta.get("seqlen", -1)) != int(seqlen):
        return False
    if model_tag and str(meta.get("model_tag", "")) != str(model_tag):
        return False
    if bos_parity is not None and bool(meta.get("bos_parity")) != bool(bos_parity):
        return False
    n_batches = (int(n_chunks) + int(batch_size) - 1) // int(batch_size)
    return all((cdir / f"fp16_{split_name}_b{b_idx}.pt").exists() for b_idx in range(n_batches))


def cache_ref_logprobs(
    model_ref,
    chunks_cpu,
    ref_cache_dir: Path,
    split_name: str = "c4",
    batch_size: int = 2,
    model_tag: str = "",
    bos_parity: bool = True,
) -> dict:
    """Single-pass FP16 reference log-prob caching with validated cache metadata."""
    import torch
    import torch.nn.functional as F

    cdir = Path(ref_cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    n, seqlen = int(chunks_cpu.shape[0]), int(chunks_cpu.shape[1])
    try:
        ref_dev = next(model_ref.parameters()).device
    except StopIteration:
        ref_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    total_nll, total_tokens, nan_b = 0.0, 0, 0
    with torch.inference_mode():
        for b_idx, i in enumerate(range(0, n, batch_size)):
            x = chunks_cpu[i : i + batch_size]
            logits_0 = model_ref(input_ids=x.to(ref_dev), use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits_0).all():
                nan_b += 1
            log_p_0 = F.log_softmax(logits_0, dim=-1)
            del logits_0
            targets = x[:, 1:].to(log_p_0.device)
            total_nll += F.nll_loss(
                log_p_0.reshape(-1, log_p_0.shape[-1]), targets.reshape(-1), reduction="sum"
            ).item()
            total_tokens += int(targets.numel())
            torch.save(log_p_0.half().cpu(), cdir / f"fp16_{split_name}_b{b_idx}.pt")
            del log_p_0

    expected_tokens = n * (seqlen - 1)
    assert total_tokens == expected_tokens, f"Expected {expected_tokens} tokens, got {total_tokens}"
    ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
    meta = {
        "model_tag": str(model_tag),
        "split_name": str(split_name),
        "batch_size": int(batch_size),
        "n_chunks": n,
        "seqlen": seqlen,
        "bos_parity": bool(bos_parity),
        "ppl": round(ppl, 4),
        "kl_nats": 0.0,
        "tokens": total_tokens,
        "nan_batches": nan_b,
    }
    (cdir / f"fp16_{split_name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return meta


def eval_ppl_and_kl(
    model_cand,
    chunks_cpu,
    model_ref=None,
    ref_cache_dir: Path | None = None,
    split_name: str = "c4",
    batch_size: int = 2,
    cand_device: str | None = None,
    model_tag: str = "",
    bos_parity: bool | None = None,
):
    """Adaptive single-GPU (cached ref logprobs) & dual-GPU exact full-vocab PPL + D_KL(P_ref || P_cand)."""
    import torch
    import torch.nn.functional as F

    total_nll, total_kl, total_tokens, nan_b = 0.0, 0.0, 0, 0
    n, seqlen = int(chunks_cpu.shape[0]), int(chunks_cpu.shape[1])
    cache_dir = Path(ref_cache_dir) if ref_cache_dir is not None else None
    if cache_dir is not None and model_ref is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    if cand_device is None:
        try:
            cand_dev = next(model_cand.parameters()).device
        except StopIteration:
            cand_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        cand_dev = cand_device

    if model_ref is None and cache_dir is not None:
        meta_p = cache_dir / f"fp16_{split_name}_meta.json"
        if meta_p.exists() and not _ref_cache_is_valid(
            cache_dir,
            split_name=split_name,
            batch_size=batch_size,
            n_chunks=n,
            seqlen=seqlen,
            model_tag=model_tag,
            bos_parity=bos_parity,
        ):
            raise ValueError(
                f"Reference cache metadata mismatch in {meta_p} for "
                f"(model_tag={model_tag!r}, batch_size={batch_size}, n_chunks={n}, seqlen={seqlen}, bos_parity={bos_parity})"
            )

    with torch.inference_mode():
        for b_idx, i in enumerate(range(0, n, batch_size)):
            x = chunks_cpu[i : i + batch_size]
            logits_q = model_cand(input_ids=x.to(cand_dev), use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits_q).all():
                nan_b += 1
            log_p_q = F.log_softmax(logits_q, dim=-1)
            del logits_q
            targets = x[:, 1:].to(log_p_q.device)
            total_nll += F.nll_loss(log_p_q.reshape(-1, log_p_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
            total_tokens += targets.numel()

            log_p_0_cpu = None
            log_p_0 = None
            cache_file = (cache_dir / f"fp16_{split_name}_b{b_idx}.pt") if cache_dir is not None else None
            if cache_file is not None and cache_file.exists():
                log_p_0_cpu = torch.load(cache_file, weights_only=True, map_location="cpu")
            elif model_ref is not None:
                try:
                    ref_dev = next(model_ref.parameters()).device
                except StopIteration:
                    ref_dev = cand_dev
                logits_0 = model_ref(input_ids=x.to(ref_dev), use_cache=False).logits[:, :-1, :].float()
                log_p_0 = F.log_softmax(logits_0, dim=-1)
                del logits_0
                if cache_file is not None:
                    torch.save(log_p_0.half().cpu(), cache_file)

            if log_p_0_cpu is not None:
                seq_pred = log_p_q.shape[1]
                for s0 in range(0, seq_pred, 128):
                    s1 = min(seq_pred, s0 + 128)
                    lp0_sl = log_p_0_cpu[:, s0:s1, :].to(log_p_q.device).float()
                    total_kl += F.kl_div(log_p_q[:, s0:s1, :], lp0_sl, log_target=True, reduction="sum").item()
                    del lp0_sl
                del log_p_0_cpu
            elif log_p_0 is not None:
                log_p_0 = log_p_0.to(log_p_q.device)
                total_kl += F.kl_div(log_p_q, log_p_0, log_target=True, reduction="sum").item()
                del log_p_0
            del log_p_q

    expected_tokens = n * (seqlen - 1)
    assert total_tokens == expected_tokens, f"Expected {expected_tokens} predictions, got {total_tokens}"
    ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
    kl = total_kl / max(total_tokens, 1) if (model_ref is not None or cache_dir is not None) else 0.0
    return dict(ppl=round(ppl, 4), kl_nats=round(kl, 6), tokens=total_tokens, nan_batches=nan_b)


def _load_canary_texts_from_cal_prompts(cal_prompts_path: str | Path) -> list[str]:
    """Load ONLY held-out canary_* splits for post-quantization Stage 5 Think-KL evaluation."""
    data = json.loads(Path(cal_prompts_path).read_text(encoding="utf8"))
    texts: list[str] = []
    for key in ("canary_cot", "canary_math", "canary_mmlu"):
        rows = data.get(key, [])
        if not isinstance(rows, list):
            continue
        for r in rows:
            if isinstance(r, dict):
                if str(r.get("id") or "") in DEFAULT_EXCLUDED_CAL_IDS:
                    continue
                if r.get("full_text"):
                    txt = str(r["full_text"])
                elif r.get("response"):
                    txt = str(r["response"])
                elif "question" in r and "options" in r:
                    txt = format_unlabeled_mmlu_prompt(r)
                elif "problem" in r:
                    txt = format_unlabeled_math_prompt(r)
                else:
                    txt = ""
            else:
                txt = str(r)
            if txt.strip():
                texts.append(txt.strip())
    return texts


def _save_hf_checkpoint(model_cand, tok, snap_dir: Path, dst_dir: Path, emb_h0: str, tied: bool):
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if tied:
        assert model_cand.model.embed_tokens.weight.data_ptr() == model_cand.lm_head.weight.data_ptr()
    cur_h0 = digest_bytes(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())
    assert cur_h0 == emb_h0, "embed_tokens integrity check failed!"
    model_cand.save_pretrained(dst_dir, safe_serialization=True)
    tok.save_pretrained(dst_dir)
    shutil.copy2(snap_dir / "config.json", dst_dir / "config.json")


def _load_inputs_and_ref_cache(args, snap: Path, tok):
    import torch
    from transformers import AutoModelForCausalLM

    wiki_p = _download_file(WIKI_TRAIN_URL, Path(args.tmp_dir) / "wiki_train.parquet")
    c4_p = _download_file(C4_VAL_URL, Path(args.tmp_dir) / "c4_val.json.gz")
    wiki_texts = _read_parquet_texts(wiki_p)

    loc_items = []
    if args.cal_prompts:
        loc_items = load_unlabeled_cal_prompts(args.cal_prompts, max_items=args.loc_n, balanced=True)

    cot_texts = []
    canary_texts = []
    canary_from_prompts = False
    if args.cal_jsonl:
        verify_zero_leakage(sources=[args.cal_jsonl])
        cal_recs = [json.loads(l) for l in Path(args.cal_jsonl).read_text(encoding="utf8").splitlines() if l.strip()]
        cal_recs = [r for r in cal_recs if str(r.get("id") or "") not in DEFAULT_EXCLUDED_CAL_IDS]
        cal_math_t = [r["full_text"] for r in cal_recs if r.get("group") == "cal_math"]
        cal_mmlu_t = [r["full_text"] for r in cal_recs if r.get("group") == "cal_mmlu"]
        verify_zero_leakage(texts=cal_math_t + cal_mmlu_t)
        for i in range(max(len(cal_math_t), len(cal_mmlu_t))):
            if i < len(cal_math_t):
                cot_texts.append(cal_math_t[i])
            if i < len(cal_mmlu_t):
                cot_texts.append(cal_mmlu_t[i])
        canary_texts = [r["full_text"] for r in cal_recs if str(r.get("group", "")).startswith("canary_")]
    else:
        # Pure unlabeled prompt fallback (zero traces needed)
        cot_texts = [build_contextual_ablation_pair(it)[0] for it in loc_items]
        if args.cal_prompts:
            canary_texts = _load_canary_texts_from_cal_prompts(args.cal_prompts)
            canary_from_prompts = bool(canary_texts)

    leak_audit = verify_zero_leakage(
        sources=[s for s in (args.cal_prompts, args.cal_jsonl) if s],
        items=loc_items,
        texts=cot_texts,
    )

    wiki_chunks, wiki_bos = _build_wiki_chunks_torch(tok, wiki_texts, n_chunks=args.n_wiki, seqlen=args.seqlen, bos_parity=args.bos_parity)
    cot_chunks = _build_cot_chunks_torch(tok, cot_texts, n_chunks=args.n_cot, seqlen=args.seqlen)
    calib_mix = torch.cat([wiki_chunks, cot_chunks], dim=0)

    c4_chunks, c4_bos = _build_c4_chunks_torch(tok, c4_p, n_chunks=args.kl_chunks, seqlen=512, bos_parity=args.bos_parity)
    canary_bos = False
    if canary_texts:
        if canary_from_prompts:
            canary_chunks, canary_bos = _build_wiki_chunks_torch(
                tok, canary_texts, n_chunks=args.kl_chunks, seqlen=512, bos_parity=args.bos_parity
            )
        else:
            canary_chunks = _build_cot_chunks_torch(tok, canary_texts, n_chunks=args.kl_chunks, seqlen=512)
    else:
        canary_chunks = None

    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", snap.name)
    model_tag = f"{safe_tag}_{digest_bytes(str(snap.resolve()).encode('utf8'))[:8]}"
    cache_ns = f"{model_tag}_bos{int(bool(c4_bos))}_n{args.kl_chunks}_s512_bs2"
    ref_base = Path(args.ref_dir) if args.ref_dir else (Path(args.tmp_dir) / "ref_kl_cache")
    ref_dir = ref_base / cache_ns
    n_gpus = torch.cuda.device_count()
    need_c4 = not _ref_cache_is_valid(
        ref_dir, "c4", batch_size=2, n_chunks=int(c4_chunks.shape[0]), seqlen=int(c4_chunks.shape[1]),
        model_tag=model_tag, bos_parity=c4_bos,
    )
    need_canary = (canary_chunks is not None) and not _ref_cache_is_valid(
        ref_dir, "canary", batch_size=2, n_chunks=int(canary_chunks.shape[0]), seqlen=int(canary_chunks.shape[1]),
        model_tag=model_tag, bos_parity=canary_bos,
    )
    if need_c4 or need_canary:
        dev_map_ref = "auto" if n_gpus >= 2 else ({"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"})
        model_ref = AutoModelForCausalLM.from_pretrained(
            snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map=dev_map_ref
        ).eval()
        if need_c4:
            cache_ref_logprobs(
                model_ref, c4_chunks, ref_dir, split_name="c4", batch_size=2, model_tag=model_tag, bos_parity=c4_bos
            )
        if need_canary:
            cache_ref_logprobs(
                model_ref, canary_chunks, ref_dir, split_name="canary", batch_size=2, model_tag=model_tag, bos_parity=canary_bos
            )
        del model_ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "loc_items": loc_items,
        "leak_audit": leak_audit,
        "wiki_chunks": wiki_chunks,
        "wiki_bos": wiki_bos,
        "calib_mix": calib_mix,
        "c4_chunks": c4_chunks,
        "c4_bos": c4_bos,
        "canary_chunks": canary_chunks,
        "canary_bos": canary_bos,
        "model_tag": model_tag,
        "ref_dir": ref_dir,
        "n_gpus": n_gpus,
    }


def _eval_cand_kl(model_cand, ctx: dict, ckpt_out: Path | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    n_gpus = ctx["n_gpus"]
    dispatched_multi_gpu = False
    hidden_sz = int(getattr(model_cand.config, "hidden_size", 0) or 0)
    n_layers_cfg = int(getattr(model_cand.config, "num_hidden_layers", 0) or 0)
    approx_params = sum(p.numel() for p in model_cand.parameters())
    need_multi_gpu = n_gpus >= 2 and (
        hidden_sz >= 4096 or approx_params >= 6_000_000_000 or (hidden_sz >= 3072 and n_layers_cfg >= 32)
    )
    if need_multi_gpu:
        gc.collect()
        torch.cuda.empty_cache()
        cap_mem = {
            i: max(1, int(torch.cuda.get_device_properties(i).total_memory * 0.72))
            for i in range(n_gpus)
        }
        try:
            from accelerate import dispatch_model, infer_auto_device_map
            from accelerate.utils import get_balanced_memory

            no_split = getattr(model_cand, "_no_split_modules", None) or [
                "Qwen3DecoderLayer",
                "LlamaDecoderLayer",
                "SmolLM3DecoderLayer",
            ]
            bal_mem = get_balanced_memory(
                model_cand,
                max_memory=cap_mem,
                no_split_module_classes=no_split,
                dtype=torch.float16,
                low_zero=False,
            )
            eff_mem = {i: min(int(bal_mem[i]), int(cap_mem[i])) for i in range(n_gpus) if i in bal_mem} or cap_mem
            dev_map = infer_auto_device_map(model_cand, max_memory=eff_mem, no_split_module_classes=no_split)
            if any(str(v) in ("cpu", "disk") for v in dev_map.values()):
                dev_map = infer_auto_device_map(model_cand, max_memory=cap_mem, no_split_module_classes=no_split)
            model_cand = dispatch_model(model_cand, device_map=dev_map)
            dispatched_multi_gpu = True
        except Exception:
            if ckpt_out is not None:
                del model_cand
                gc.collect()
                torch.cuda.empty_cache()
                model_cand = AutoModelForCausalLM.from_pretrained(
                    ckpt_out,
                    local_files_only=True,
                    dtype=torch.float16,
                    attn_implementation="sdpa",
                    device_map="balanced",
                    max_memory=cap_mem,
                ).eval()
                dispatched_multi_gpu = True
            else:
                model_cand.to("cuda:0")
    elif torch.cuda.is_available():
        model_cand.to("cuda:0")

    c4_m = eval_ppl_and_kl(
        model_cand, ctx["c4_chunks"], ref_cache_dir=ctx["ref_dir"], split_name="c4", batch_size=2,
        model_tag=ctx["model_tag"], bos_parity=ctx["c4_bos"],
    )
    if ctx["canary_chunks"] is not None:
        tk_m = eval_ppl_and_kl(
            model_cand, ctx["canary_chunks"], ref_cache_dir=ctx["ref_dir"], split_name="canary", batch_size=2,
            model_tag=ctx["model_tag"], bos_parity=ctx["canary_bos"],
        )
    else:
        tk_m = dict(ppl=0.0, kl_nats=0.0, tokens=0, nan_batches=0)

    if not dispatched_multi_gpu:
        model_cand.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return c4_m, tk_m, dispatched_multi_gpu


def run_quant_build(
    args,
    taylor_mode: str | None = None,
    loc_tail_len: int | None = None,
    loc_ablation_mode: str | None = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    snap = Path(args.snap_dir)
    score_norm = getattr(args, "score_norm", "normalized")
    eff_taylor_mode = taylor_mode if taylor_mode is not None else getattr(args, "taylor_mode", "signed_slice")
    eff_tail_len = int(loc_tail_len if loc_tail_len is not None else getattr(args, "loc_tail_len", 64))
    eff_ablation_mode = loc_ablation_mode if loc_ablation_mode is not None else getattr(args, "loc_ablation_mode", "premise_ablation")
    hdiff_tail_len = eff_tail_len if (loc_tail_len is not None or eff_tail_len != 64) else 128
    eff_progressive = bool(getattr(args, "progressive_gptq", False))
    eff_dual_gamma = float(getattr(args, "dual_gamma", 0.0))
    eff_prefix_tail_len = int(getattr(args, "dual_prefix_tail_len", 32))
    eff_loc_max_seqlen = int(getattr(args, "loc_max_seqlen", 1024))
    if not (0.0 <= eff_dual_gamma <= 1.0):
        raise ValueError(f"--dual-gamma must be in [0.0, 1.0], got {eff_dual_gamma}")
    if eff_dual_gamma > 0.0 and args.loc_mode != "taylor_kl":
        raise ValueError(
            f"--dual-gamma={eff_dual_gamma} (> 0) is only supported with --loc-mode taylor_kl, got {args.loc_mode!r}"
        )
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)

    # 1-2. Load inputs, verify zero leakage, and cache FP16 reference log-probs
    ctx = _load_inputs_and_ref_cache(args, snap, tok)
    loc_items = ctx["loc_items"]

    # 3. Stage 1 (+ hessian_diff if selected) on CPU-resident model_cand (1 layer on cuda:0 at a time)
    model_cand = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
    ).eval()
    tied = bool(getattr(model_cand.config, "tie_word_embeddings", True))
    emb_h0 = digest_bytes(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())

    proj_recs, slice_recs, err_cache, qsec = _compute_stage1_and_hessian_diff(
        model_cand,
        ctx["calib_mix"],
        split_idx=ctx["wiki_chunks"].shape[0],
        loc_items=loc_items,
        tok=tok,
        bits=args.bits,
        gsize=args.gsize,
        bsize=args.gsize,
        cot_mix_weight=args.cot_mix_weight,
        ctx_weight=args.ctx_weight,
        cot_score_beta=args.cot_score_beta,
        use_hadamard=args.hadamard,
        use_sign_flip=args.sign_flip,
        rad_seed=args.seed,
        batch_size=args.batch_size,
        loc_mode=args.loc_mode,
        group_dim=args.gsize,
        loc_tail_len=hdiff_tail_len,
        loc_ablation_mode=eff_ablation_mode,
        loc_max_seqlen=eff_loc_max_seqlen,
    )

    loc_clip_stats = {}
    if args.loc_mode == "taylor_kl" and loc_items:
        proj_recs, slice_recs = _compute_taylor_kl_scores(
            snap, loc_items, tok, err_cache, proj_recs,
            cot_score_beta=args.cot_score_beta, group_dim=args.gsize, slice_records_in=slice_recs,
            score_norm=score_norm,
            taylor_mode=eff_taylor_mode,
            loc_tail_len=eff_tail_len,
            loc_ablation_mode=eff_ablation_mode,
            dual_gamma=eff_dual_gamma,
            dual_prefix_tail_len=eff_prefix_tail_len,
            loc_max_seqlen=eff_loc_max_seqlen,
            loc_clip_stats_out=loc_clip_stats,
        )
        err_cache.clear()
        norm_stats_proj = apply_surgical_score_normalization(
            proj_recs, beta=args.cot_score_beta, score_norm=score_norm, dual_gamma=eff_dual_gamma
        )
        norm_stats_slice = apply_surgical_score_normalization(
            slice_recs, beta=args.cot_score_beta, score_norm=score_norm, dual_gamma=eff_dual_gamma
        )
    else:
        norm_stats_proj = apply_surgical_score_normalization(
            proj_recs, beta=args.cot_score_beta, score_norm=score_norm, dual_gamma=0.0
        )
        norm_stats_slice = apply_surgical_score_normalization(
            slice_recs, beta=args.cot_score_beta, score_norm=score_norm, dual_gamma=0.0
        )

    # 4. Stage 2: Fair Surgical Knapsack & In-Loop Progressive (or Post-Hoc) FP16 Preservation
    records_for_knapsack = slice_recs if (args.granularity == "head_group" and slice_recs) else proj_recs
    eff_gran = "head_group" if (args.granularity == "head_group" and slice_recs) else "projection"
    sel_keys, knapsack_meta = select_surgical_rescue_knapsack(
        records_for_knapsack,
        score_key="surgical_score",
        max_frac=args.max_frac,
        base_bits=args.bits,
        fp_bits=16,
        max_avg_bits=3.65,
        granularity=eff_gran,
        normalize_by_params=True,
    )
    assert knapsack_meta["avg_bits"] <= 3.65 + 1e-9, f"avg_bits {knapsack_meta['avg_bits']} > 3.65"

    phase2_sec = 0.0
    if eff_progressive:
        _restore_all_layers_from_safetensors(model_cand, snap)
        _p2_proj, _p2_slice, _p2_err, phase2_sec = _compute_stage1_and_hessian_diff(
            model_cand,
            ctx["calib_mix"],
            split_idx=ctx["wiki_chunks"].shape[0],
            loc_items=[],
            tok=tok,
            bits=args.bits,
            gsize=args.gsize,
            bsize=args.gsize,
            cot_mix_weight=args.cot_mix_weight,
            ctx_weight=args.ctx_weight,
            cot_score_beta=args.cot_score_beta,
            use_hadamard=args.hadamard,
            use_sign_flip=args.sign_flip,
            rad_seed=args.seed,
            batch_size=args.batch_size,
            loc_mode="none",
            group_dim=args.gsize,
            store_err_cache=False,
            locked_selections=sel_keys,
            locked_granularity=eff_gran,
            loc_max_seqlen=eff_loc_max_seqlen,
        )
    else:
        _restore_from_safetensors(model_cand, snap, sel_keys, granularity=eff_gran)

    max_locked_fp16_err = _verify_locked_fp16_invariant(model_cand, snap, sel_keys, granularity=eff_gran)
    assert max_locked_fp16_err == 0.0, f"Locked FP16 invariant violated: max_locked_fp16_err={max_locked_fp16_err}"

    ckpt_out_p = Path(args.ckpt_out) if args.ckpt_out else None
    if ckpt_out_p is not None:
        _save_hf_checkpoint(model_cand, tok, snap, ckpt_out_p, emb_h0=emb_h0, tied=tied)

    # 5. Evaluate exact C4 KL & Think-KL Canary
    c4_m, tk_m, _dispatched = _eval_cand_kl(model_cand, ctx, ckpt_out=ckpt_out_p)
    del model_cand
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    audit = {
        "method": "DualSubspace_Surgical_PTQ3",
        "avg_bits": knapsack_meta["avg_bits"],
        "quant_seconds": round(time.monotonic() - t0, 2),
        "stage1_seconds": qsec,
        "progressive_gptq": eff_progressive,
        "progressive_phase2_seconds": phase2_sec,
        "max_locked_fp16_err": max_locked_fp16_err,
        "dual_gamma": eff_dual_gamma,
        "loc_clipping": loc_clip_stats,
        "bos_parity": bool(args.bos_parity),
        "bos_applied": bool(ctx["wiki_bos"] and ctx["c4_bos"]),
        "config": {
            "bits": args.bits,
            "gsize": args.gsize,
            "max_frac": args.max_frac,
            "cot_mix_weight": args.cot_mix_weight,
            "ctx_weight": args.ctx_weight,
            "cot_score_beta": args.cot_score_beta,
            "score_norm": score_norm,
            "hadamard": args.hadamard,
            "sign_flip": args.sign_flip,
            "loc_mode": args.loc_mode,
            "taylor_mode": eff_taylor_mode,
            "loc_tail_len": eff_tail_len if args.loc_mode == "taylor_kl" else hdiff_tail_len,
            "loc_ablation_mode": eff_ablation_mode,
            "granularity": eff_gran,
            "progressive_gptq": eff_progressive,
            "dual_gamma": eff_dual_gamma,
            "dual_prefix_tail_len": eff_prefix_tail_len,
            "loc_max_seqlen": eff_loc_max_seqlen,
            "tie_word_embeddings": tied,
        },
        "score_norm_stats": {
            "proj": norm_stats_proj,
            "slice": norm_stats_slice,
        },
        "c4": c4_m,
        "think_kl_canary": tk_m,
        "knapsack": knapsack_meta,
        "leakage_audit": ctx["leak_audit"],
        "proj_records": proj_recs,
    }
    if args.audit_out:
        ap = Path(args.audit_out)
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(json.dumps(audit, indent=2), encoding="utf8")
    if ckpt_out_p is not None:
        (ckpt_out_p / "quant_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(
        f"[DualSubspace] avg_bits={audit['avg_bits']} | prog={eff_progressive} | gamma={eff_dual_gamma} | "
        f"C4 KL={c4_m['kl_nats']} | Think-KL={tk_m['kl_nats']} | time={audit['quant_seconds']}s",
        flush=True,
    )
    return audit


def run_shared_ablation_suite(
    args,
    taylor_mode: str | None = None,
    loc_tail_len: int | None = None,
    loc_ablation_mode: str | None = None,
) -> dict[str, dict]:
    """Run Shared Stage 1 ONCE, then branch into Hadamard_ThinkCal_3b, HDiff5_Fair, and/or Multi-Taylor variants."""
    import copy
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    raw_variants = getattr(args, "shared_variants", "")
    variants = [v.strip() for v in raw_variants.split(",") if v.strip()]
    supported = (
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        *TAYLOR_SHARED_VARIANT_SPECS.keys(),
    )
    for v in variants:
        if v not in supported:
            raise ValueError(f"Unsupported shared variant {v!r}; expected subset of {supported}")
    if not variants:
        raise ValueError("--shared-variants must list at least one variant.")

    t_suite = time.monotonic()
    snap = Path(args.snap_dir)
    score_norm = getattr(args, "score_norm", "normalized")
    eff_taylor_mode = taylor_mode if taylor_mode is not None else getattr(args, "taylor_mode", "signed_slice")
    eff_tail_len = int(loc_tail_len if loc_tail_len is not None else getattr(args, "loc_tail_len", 64))
    eff_ablation_mode = loc_ablation_mode if loc_ablation_mode is not None else getattr(args, "loc_ablation_mode", "premise_ablation")
    eff_progressive = bool(getattr(args, "progressive_gptq", False))
    eff_dual_gamma = float(getattr(args, "dual_gamma", 0.0))
    eff_prefix_tail = int(getattr(args, "dual_prefix_tail_len", 32))
    eff_loc_max_seqlen = int(getattr(args, "loc_max_seqlen", 1024))
    if not (0.0 <= eff_dual_gamma <= 1.0):
        raise ValueError(f"--dual-gamma must be in [0.0, 1.0], got {eff_dual_gamma}")
    taylor_variants = [v for v in variants if v == "DualSubspace_AttrSurgical" or v in TAYLOR_SHARED_VARIANT_SPECS]
    if eff_dual_gamma > 0.0 and not taylor_variants:
        raise ValueError(
            f"--dual-gamma={eff_dual_gamma} (> 0) requires at least one taylor_kl variant in --shared-variants, got {variants}"
        )
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    ckpt_root = Path(getattr(args, "shared_ckpt_root", "") or args.tmp_dir)
    audit_dir = Path(getattr(args, "shared_audit_dir", "") or (Path(args.audit_out).parent if args.audit_out else args.tmp_dir))
    audit_dir.mkdir(parents=True, exist_ok=True)

    ctx = _load_inputs_and_ref_cache(args, snap, tok)
    loc_items = ctx["loc_items"]

    # Shared Stage 1 ONCE (compute H_ctx only if DualSubspace_HDiff5_Fair is requested; always keep slice loss_b)
    model_cand = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
    ).eval()
    tied = bool(getattr(model_cand.config, "tie_word_embeddings", True))
    emb_h0 = digest_bytes(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())

    stage1_loc_mode = "hessian_diff" if ("DualSubspace_HDiff5_Fair" in variants) else "taylor_kl"
    proj_recs_raw, slice_recs_raw, _err_unused, qsec = _compute_stage1_and_hessian_diff(
        model_cand,
        ctx["calib_mix"],
        split_idx=ctx["wiki_chunks"].shape[0],
        loc_items=loc_items,
        tok=tok,
        bits=args.bits,
        gsize=args.gsize,
        bsize=args.gsize,
        cot_mix_weight=args.cot_mix_weight,
        ctx_weight=args.ctx_weight,
        cot_score_beta=args.cot_score_beta,
        use_hadamard=args.hadamard,
        use_sign_flip=args.sign_flip,
        rad_seed=args.seed,
        batch_size=args.batch_size,
        loc_mode=stage1_loc_mode,
        group_dim=args.gsize,
        store_err_cache=False,
        loc_max_seqlen=eff_loc_max_seqlen,
    )

    audits: dict[str, dict] = {}
    base_ckpt_dir = ckpt_root / "ckpt_Hadamard_ThinkCal_3b"
    need_base_ckpt_on_disk = ("Hadamard_ThinkCal_3b" in variants) or bool(taylor_variants)
    try:
        if need_base_ckpt_on_disk:
            _save_hf_checkpoint(model_cand, tok, snap, base_ckpt_dir, emb_h0=emb_h0, tied=tied)

        # Branch 1: Hadamard_ThinkCal_3b (3.00b, max_frac=0.0)
        if "Hadamard_ThinkCal_3b" in variants:
            t_b1 = time.monotonic()
            _, km1 = select_surgical_rescue_knapsack(
                slice_recs_raw or proj_recs_raw,
                score_key="surgical_score",
                max_frac=0.0,
                base_bits=args.bits,
                fp_bits=16,
                max_avg_bits=3.65,
                granularity="head_group" if slice_recs_raw else "projection",
                normalize_by_params=True,
            )
            c4_1, tk_1, disp_1 = _eval_cand_kl(model_cand, ctx, ckpt_out=base_ckpt_dir)
            a1 = {
                "method": "Hadamard_ThinkCal_3b",
                "avg_bits": km1["avg_bits"],
                "quant_seconds": round(qsec + (time.monotonic() - t_b1), 2),
                "stage1_seconds": qsec,
                "progressive_gptq": False,
                "max_locked_fp16_err": 0.0,
                "dual_gamma": 0.0,
                "loc_clipping": {},
                "bos_parity": bool(args.bos_parity),
                "bos_applied": bool(ctx["wiki_bos"] and ctx["c4_bos"]),
                "config": {
                    "bits": args.bits,
                    "gsize": args.gsize,
                    "max_frac": 0.0,
                    "cot_mix_weight": args.cot_mix_weight,
                    "ctx_weight": args.ctx_weight,
                    "cot_score_beta": args.cot_score_beta,
                    "score_norm": score_norm,
                    "hadamard": args.hadamard,
                    "sign_flip": args.sign_flip,
                    "loc_mode": "none",
                    "granularity": km1["granularity"],
                    "tie_word_embeddings": tied,
                    "shared_stage1": True,
                },
                "c4": c4_1,
                "think_kl_canary": tk_1,
                "knapsack": km1,
                "leakage_audit": ctx["leak_audit"],
                "proj_records": proj_recs_raw,
            }
            (audit_dir / "quant_audit_Hadamard_ThinkCal_3b.json").write_text(json.dumps(a1, indent=2), encoding="utf8")
            (base_ckpt_dir / "quant_audit.json").write_text(json.dumps(a1, indent=2), encoding="utf8")
            audits["Hadamard_ThinkCal_3b"] = a1
            print(f"[SharedStage1:Hadamard_ThinkCal_3b] avg_bits={a1['avg_bits']} | C4 KL={c4_1['kl_nats']} | Think-KL={tk_1['kl_nats']}", flush=True)
            if disp_1:
                del model_cand
                gc.collect()
                torch.cuda.empty_cache()
                model_cand = AutoModelForCausalLM.from_pretrained(
                    base_ckpt_dir, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
                ).eval()

        # Branch 2: DualSubspace_HDiff5_Fair (head_group, hessian_diff, normalized)
        if "DualSubspace_HDiff5_Fair" in variants:
            t_b2 = time.monotonic()
            proj_h = copy.deepcopy(proj_recs_raw)
            slice_h = copy.deepcopy(slice_recs_raw)
            ns_p2 = apply_surgical_score_normalization(proj_h, beta=args.cot_score_beta, score_norm=score_norm)
            ns_s2 = apply_surgical_score_normalization(slice_h, beta=args.cot_score_beta, score_norm=score_norm)
            recs_k2 = slice_h if (args.granularity == "head_group" and slice_h) else proj_h
            eff_g2 = "head_group" if (args.granularity == "head_group" and slice_h) else "projection"
            sel2, km2 = select_surgical_rescue_knapsack(
                recs_k2,
                score_key="surgical_score",
                max_frac=args.max_frac,
                base_bits=args.bits,
                fp_bits=16,
                max_avg_bits=3.65,
                granularity=eff_g2,
                normalize_by_params=True,
            )
            _restore_from_safetensors(model_cand, snap, sel2, granularity=eff_g2)
            max_err_2 = _verify_locked_fp16_invariant(model_cand, snap, sel2, granularity=eff_g2)
            assert max_err_2 == 0.0, f"Locked FP16 invariant violated for DualSubspace_HDiff5_Fair: {max_err_2}"
            ckpt_2 = ckpt_root / "ckpt_DualSubspace_HDiff5_Fair"
            _save_hf_checkpoint(model_cand, tok, snap, ckpt_2, emb_h0=emb_h0, tied=tied)
            c4_2, tk_2, _disp_2 = _eval_cand_kl(model_cand, ctx, ckpt_out=ckpt_2)
            a2 = {
                "method": "DualSubspace_HDiff5_Fair",
                "avg_bits": km2["avg_bits"],
                "quant_seconds": round(qsec + (time.monotonic() - t_b2), 2),
                "stage1_seconds": qsec,
                "progressive_gptq": False,
                "max_locked_fp16_err": max_err_2,
                "dual_gamma": 0.0,
                "loc_clipping": {},
                "bos_parity": bool(args.bos_parity),
                "bos_applied": bool(ctx["wiki_bos"] and ctx["c4_bos"]),
                "config": {
                    "bits": args.bits,
                    "gsize": args.gsize,
                    "max_frac": args.max_frac,
                    "cot_mix_weight": args.cot_mix_weight,
                    "ctx_weight": args.ctx_weight,
                    "cot_score_beta": args.cot_score_beta,
                    "score_norm": score_norm,
                    "hadamard": args.hadamard,
                    "sign_flip": args.sign_flip,
                    "loc_mode": "hessian_diff",
                    "granularity": eff_g2,
                    "loc_max_seqlen": eff_loc_max_seqlen,
                    "tie_word_embeddings": tied,
                    "shared_stage1": True,
                },
                "score_norm_stats": {"proj": ns_p2, "slice": ns_s2},
                "c4": c4_2,
                "think_kl_canary": tk_2,
                "knapsack": km2,
                "leakage_audit": ctx["leak_audit"],
                "proj_records": proj_h,
            }
            (audit_dir / "quant_audit_DualSubspace_HDiff5_Fair.json").write_text(json.dumps(a2, indent=2), encoding="utf8")
            (ckpt_2 / "quant_audit.json").write_text(json.dumps(a2, indent=2), encoding="utf8")
            audits["DualSubspace_HDiff5_Fair"] = a2
            print(f"[SharedStage1:DualSubspace_HDiff5_Fair] avg_bits={a2['avg_bits']} | C4 KL={c4_2['kl_nats']} | Think-KL={tk_2['kl_nats']} | by_proj={km2['by_proj_type']}", flush=True)

        # Free model_cand CPU RAM before loading FP16 model_fp across 2xT4 for sequential Multi-Taylor passes
        del model_cand
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Branch 3+: Multi-Taylor Surgical Variants (load model_fp ONCE, run passes sequentially, then progressive/restore & eval KL)
        if taylor_variants:
            dev_map_fp = "balanced" if torch.cuda.device_count() >= 2 else ({"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"})
            model_fp = AutoModelForCausalLM.from_pretrained(
                snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map=dev_map_fp
            )
            scored_taylor = {}
            try:
                for tv in taylor_variants:
                    t_tv = time.monotonic()
                    if tv in TAYLOR_SHARED_VARIANT_SPECS:
                        spec = dict(TAYLOR_SHARED_VARIANT_SPECS[tv])
                    else:
                        spec = {
                            "taylor_mode": eff_taylor_mode,
                            "cot_score_beta": float(args.cot_score_beta),
                            "loc_ablation_mode": eff_ablation_mode,
                            "loc_tail_len": eff_tail_len,
                        }
                    v_prog = bool(spec.get("progressive_gptq", eff_progressive))
                    v_gamma = float(spec.get("dual_gamma", eff_dual_gamma))
                    v_pref_tail = int(spec.get("dual_prefix_tail_len", eff_prefix_tail))
                    v_max_seq = int(spec.get("loc_max_seqlen", eff_loc_max_seqlen))
                    spec["progressive_gptq"] = v_prog
                    spec["dual_gamma"] = v_gamma
                    spec["dual_prefix_tail_len"] = v_pref_tail
                    spec["loc_max_seqlen"] = v_max_seq
                    v_clip_stats = {}

                    model_fp.zero_grad(set_to_none=True)
                    proj_t = copy.deepcopy(proj_recs_raw)
                    slice_t_in = copy.deepcopy(slice_recs_raw)
                    proj_t, slice_t = _compute_taylor_kl_scores(
                        snap,
                        loc_items,
                        tok,
                        err_cache=None,
                        proj_records=proj_t,
                        cot_score_beta=spec["cot_score_beta"],
                        group_dim=args.gsize,
                        slice_records_in=slice_t_in,
                        model_fp=model_fp,
                        ckpt_base_dir=base_ckpt_dir,
                        score_norm=score_norm,
                        taylor_mode=spec["taylor_mode"],
                        loc_tail_len=spec["loc_tail_len"],
                        loc_ablation_mode=spec["loc_ablation_mode"],
                        dual_gamma=v_gamma,
                        dual_prefix_tail_len=v_pref_tail,
                        loc_max_seqlen=v_max_seq,
                        loc_clip_stats_out=v_clip_stats,
                    )
                    model_fp.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    ns_p = apply_surgical_score_normalization(
                        proj_t, beta=spec["cot_score_beta"], score_norm=score_norm, dual_gamma=v_gamma
                    )
                    ns_s = apply_surgical_score_normalization(
                        slice_t, beta=spec["cot_score_beta"], score_norm=score_norm, dual_gamma=v_gamma
                    )
                    recs_k = slice_t if (args.granularity == "head_group" and slice_t) else proj_t
                    eff_g = "head_group" if (args.granularity == "head_group" and slice_t) else "projection"
                    sel_k, km_k = select_surgical_rescue_knapsack(
                        recs_k,
                        score_key="surgical_score",
                        max_frac=args.max_frac,
                        base_bits=args.bits,
                        fp_bits=16,
                        max_avg_bits=3.65,
                        granularity=eff_g,
                        normalize_by_params=True,
                    )
                    assert km_k["avg_bits"] <= 3.65 + 1e-9, f"avg_bits {km_k['avg_bits']} > 3.65 for {tv}"
                    scored_taylor[tv] = (proj_t, ns_p, ns_s, sel_k, km_k, eff_g, spec, v_clip_stats, time.monotonic() - t_tv)
            finally:
                del model_fp
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            for tv in taylor_variants:
                t_ev = time.monotonic()
                proj_t, ns_p, ns_s, sel_k, km_k, eff_g, spec, v_clip_stats, score_dt = scored_taylor[tv]
                v_prog = bool(spec["progressive_gptq"])
                v_gamma = float(spec["dual_gamma"])
                v_max_seq = int(spec["loc_max_seqlen"])
                phase2_sec = 0.0
                if v_prog:
                    model_b = AutoModelForCausalLM.from_pretrained(
                        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
                    ).eval()
                    _p2_proj, _p2_slice, _p2_err, phase2_sec = _compute_stage1_and_hessian_diff(
                        model_b,
                        ctx["calib_mix"],
                        split_idx=ctx["wiki_chunks"].shape[0],
                        loc_items=[],
                        tok=tok,
                        bits=args.bits,
                        gsize=args.gsize,
                        bsize=args.gsize,
                        cot_mix_weight=args.cot_mix_weight,
                        ctx_weight=args.ctx_weight,
                        cot_score_beta=spec["cot_score_beta"],
                        use_hadamard=args.hadamard,
                        use_sign_flip=args.sign_flip,
                        rad_seed=args.seed,
                        batch_size=args.batch_size,
                        loc_mode="none",
                        group_dim=args.gsize,
                        store_err_cache=False,
                        locked_selections=sel_k,
                        locked_granularity=eff_g,
                        loc_max_seqlen=v_max_seq,
                    )
                else:
                    model_b = AutoModelForCausalLM.from_pretrained(
                        base_ckpt_dir, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
                    ).eval()
                    _restore_from_safetensors(model_b, snap, sel_k, granularity=eff_g)

                max_locked_fp16_err = _verify_locked_fp16_invariant(model_b, snap, sel_k, granularity=eff_g)
                assert max_locked_fp16_err == 0.0, f"Locked FP16 invariant violated for {tv}: {max_locked_fp16_err}"

                ckpt_v = ckpt_root / f"ckpt_{tv}"
                _save_hf_checkpoint(model_b, tok, snap, ckpt_v, emb_h0=emb_h0, tied=tied)
                c4_v, tk_v, _disp_v = _eval_cand_kl(model_b, ctx, ckpt_out=ckpt_v)
                del model_b
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                audit_v = {
                    "method": tv,
                    "avg_bits": km_k["avg_bits"],
                    "quant_seconds": round(qsec + score_dt + (time.monotonic() - t_ev), 2),
                    "stage1_seconds": qsec,
                    "progressive_gptq": v_prog,
                    "progressive_phase2_seconds": phase2_sec,
                    "max_locked_fp16_err": max_locked_fp16_err,
                    "dual_gamma": v_gamma,
                    "loc_clipping": v_clip_stats,
                    "bos_parity": bool(args.bos_parity),
                    "bos_applied": bool(ctx["wiki_bos"] and ctx["c4_bos"]),
                    "config": {
                        "bits": args.bits,
                        "gsize": args.gsize,
                        "max_frac": args.max_frac,
                        "cot_mix_weight": args.cot_mix_weight,
                        "ctx_weight": args.ctx_weight,
                        "cot_score_beta": spec["cot_score_beta"],
                        "score_norm": score_norm,
                        "hadamard": args.hadamard,
                        "sign_flip": args.sign_flip,
                        "loc_mode": "taylor_kl",
                        "taylor_mode": spec["taylor_mode"],
                        "loc_tail_len": spec["loc_tail_len"],
                        "loc_ablation_mode": spec["loc_ablation_mode"],
                        "granularity": eff_g,
                        "progressive_gptq": v_prog,
                        "dual_gamma": v_gamma,
                        "dual_prefix_tail_len": spec["dual_prefix_tail_len"],
                        "loc_max_seqlen": v_max_seq,
                        "tie_word_embeddings": tied,
                        "shared_stage1": True,
                    },
                    "score_norm_stats": {"proj": ns_p, "slice": ns_s},
                    "c4": c4_v,
                    "think_kl_canary": tk_v,
                    "knapsack": km_k,
                    "leakage_audit": ctx["leak_audit"],
                    "proj_records": proj_t,
                }
                (audit_dir / f"quant_audit_{tv}.json").write_text(json.dumps(audit_v, indent=2), encoding="utf8")
                (ckpt_v / "quant_audit.json").write_text(json.dumps(audit_v, indent=2), encoding="utf8")
                audits[tv] = audit_v
                print(
                    f"[SharedStage1:{tv}] avg_bits={audit_v['avg_bits']} | prog={v_prog} | gamma={v_gamma} | "
                    f"sum_l_ctx={ns_s['sum_l_ctx']} | C4 KL={c4_v['kl_nats']} | Think-KL={tk_v['kl_nats']} | by_proj={km_k['by_proj_type']}",
                    flush=True,
                )

    finally:
        if "Hadamard_ThinkCal_3b" not in variants and base_ckpt_dir.exists():
            shutil.rmtree(base_ckpt_dir, ignore_errors=True)

    suite_summary = {
        "shared_stage1_seconds": qsec,
        "total_suite_seconds": round(time.monotonic() - t_suite, 2),
        "variants": {
            k: {
                "avg_bits": v["avg_bits"],
                "progressive_gptq": v.get("progressive_gptq", False),
                "max_locked_fp16_err": v.get("max_locked_fp16_err", 0.0),
                "dual_gamma": v.get("dual_gamma", 0.0),
                "loc_clipping": v.get("loc_clipping", {}),
                "c4": v["c4"],
                "think_kl_canary": v["think_kl_canary"],
                "by_proj_type": v["knapsack"]["by_proj_type"],
                "selected_count": v["knapsack"]["selected_count"],
                "sum_l_ctx": ((v.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_ctx"),
                "sum_l_ctx_premise": ((v.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_ctx_premise"),
                "sum_l_ctx_prefix": ((v.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_ctx_prefix"),
                "sum_l_b": ((v.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_b"),
                "bos_parity": v["bos_parity"],
                "bos_applied": v["bos_applied"],
                "leakage_passed": v["leakage_audit"]["passed"],
                "config": v.get("config"),
            }
            for k, v in audits.items()
        },
    }
    if args.audit_out:
        ap = Path(args.audit_out)
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(json.dumps(suite_summary, indent=2), encoding="utf8")
    return audits


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Dual-Subspace Hadamard + Contextual-Attribution Surgical PTQ")
    ap.add_argument("--snap-dir", required=True, help="Local FP16 HuggingFace model directory")
    ap.add_argument("--cal-prompts", default="", help="Path to unlabeled cal_prompts_qwen3.json")
    ap.add_argument("--cal-jsonl", default="", help="Optional path to unlabeled on-policy cal_traces JSONL")
    ap.add_argument("--ckpt-out", default="", help="Output directory for FP16 dequantized HF checkpoint")
    ap.add_argument("--audit-out", default="", help="Output path for audit.json")
    ap.add_argument("--ref-dir", default="", help="Optional directory to cache FP16 reference KL logprobs")
    ap.add_argument("--tmp-dir", default="/tmp", help="Scratch directory for Wiki/C4 downloads")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--gsize", type=int, default=128)
    ap.add_argument("--max-frac", type=float, default=0.05)
    ap.add_argument("--cot-mix-weight", type=float, default=0.5)
    ap.add_argument("--ctx-weight", type=float, default=1.0)
    ap.add_argument("--cot-score-beta", type=float, default=0.25)
    ap.add_argument("--score-norm", choices=["normalized", "raw"], default="normalized")
    ap.add_argument("--loc-mode", choices=["hessian_diff", "taylor_kl"], default="hessian_diff")
    ap.add_argument("--taylor-mode", choices=["signed_slice", "elem_abs"], default="signed_slice")
    ap.add_argument("--loc-tail-len", type=int, default=64)
    ap.add_argument("--loc-ablation-mode", choices=["premise_ablation", "neutral_prefix"], default="premise_ablation")
    ap.add_argument("--granularity", choices=["projection", "head_group"], default="head_group")
    ap.add_argument("--hadamard", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sign-flip", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bos-parity", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--progressive-gptq", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--dual-gamma", type=float, default=0.0)
    ap.add_argument("--dual-prefix-tail-len", type=int, default=32)
    ap.add_argument("--loc-max-seqlen", type=int, default=1024)
    ap.add_argument("--n-wiki", type=int, default=64)
    ap.add_argument("--n-cot", type=int, default=64)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--kl-chunks", type=int, default=64)
    ap.add_argument("--loc-n", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--shared-variants", default="", help="Comma-separated shared-Stage-1 variants to build")
    ap.add_argument("--shared-ckpt-root", default="", help="Root directory for shared variant checkpoints (ckpt_<variant>)")
    ap.add_argument("--shared-audit-dir", default="", help="Directory for quant_audit_<variant>.json outputs")
    return ap


def main():
    args = build_arg_parser().parse_args()
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to run GPU quantization.")
    if getattr(args, "shared_variants", "").strip():
        run_shared_ablation_suite(args)
    else:
        run_quant_build(args)


if __name__ == "__main__":
    main()
