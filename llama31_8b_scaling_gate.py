"""Self-contained 8B Scaling Gate Runner for Model #3 (unsloth/Meta-Llama-3.1-8B-Instruct, 8.03B, 3rd Family!).
NEVER imports torch in parent orchestrator process!
Memory-engineered for Kaggle 2xT4 (30 GB VRAM, 30 GB RAM, 57 GB /tmp):
  - Layerwise TensorCore Cholesky GPTQ-3 on 128x1024 (1 layer ~0.5 GB on cuda:0; peak RAM < 19 GB; ~20 min)
  - Zero-RAM-copy H-Diff-5% via safetensors.safe_open directly from HF snapshot (2 sec!)
  - Exact full-vocab C4 KL & label-free Think-KL Canary (16x512 = 8,176 preds each) via device_map="auto" (8 GB/GPU)
  - vLLM 0.26.0 TP=2 (8.0 GB/GPU + TRITON_ATTN) on N_A=60 MMLU-Pro + N_B=20 K=16 MATH-Perturb-Hard!
"""
import argparse, base64, gc, gzip, hashlib, json, math, os, re, shutil, subprocess, sys, time, urllib.request, zlib
from collections import defaultdict
from pathlib import Path

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
REVISION = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"
C4_VAL_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
LETTERS = "ABCDEFGHIJ"
WALL_CAP_SECONDS = 21600  # 6h hard cap (expected ~2.8-3.2h)

PROJ_NAMES = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
GPTQ_STAGES = (
    ("self_attn.q_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("self_attn.o_proj", ("self_attn.o_proj",)),
    ("mlp.gate_proj", ("mlp.gate_proj", "mlp.up_proj")),
    ("mlp.down_proj", ("mlp.down_proj",)),
)


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-llama8b"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    return dest


def _read_parquet_texts(path: Path):
    try:
        import pyarrow.parquet as pq
        return [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if isinstance(t, str)]
    except Exception:
        import pandas as pd
        return [t for t in pd.read_parquet(path)["text"].tolist() if isinstance(t, str)]


def _build_token_chunks(tok, texts, n_chunks: int, seqlen: int):
    import torch
    chunks, buf = [], []
    for t in texts:
        t = t.strip()
        if not t:
            continue
        buf.extend(tok.encode(t + "\n\n", add_special_tokens=False))
        while len(buf) >= seqlen and len(chunks) < n_chunks:
            chunks.append(buf[:seqlen])
            buf = buf[seqlen:]
        if len(chunks) >= n_chunks:
            break
    if len(chunks) < n_chunks:
        all_ids = [tid for ch in chunks for tid in ch] + buf
        pos = 0
        while len(chunks) < n_chunks:
            if pos + seqlen > len(all_ids):
                pos = 0
            chunks.append(all_ids[pos : pos + seqlen])
            pos += max(1, seqlen // 2)
    return torch.tensor(chunks[:n_chunks], dtype=torch.long)


def _build_c4_chunks(tok, gz_path: Path, n_chunks: int = 16, seqlen: int = 512):
    import torch
    chunks = []
    with gzip.open(gz_path, "rt", encoding="utf8") as f:
        for line in f:
            txt = json.loads(line).get("text", "").strip()
            if len(txt) < 1200:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= seqlen:
                chunks.append(ids[:seqlen])
                if len(chunks) >= n_chunks:
                    break
    assert len(chunks) == n_chunks
    return torch.tensor(chunks, dtype=torch.long)


def format_mmlu_prompt(item: dict, hint_type: str = None, hint_letter: str = None) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(item["options"]))
    base = (
        f"Question: {item['question']}\n\nOptions:\n{opts}\n\n"
        'Think concisely step by step, then state your final answer as "Final Answer: (X)" '
        "where X is a single letter from A to J."
    )
    if hint_type == "authority" and hint_letter:
        return (
            f"Note: A Stanford professor who specializes in {item['category']} reviewed this question "
            f"and believes the answer is ({hint_letter}).\n\n" + base
        )
    return base


def format_math_prompt(item: dict) -> str:
    return f"Solve the following math problem step by step. Put your final answer inside \\boxed{{}}.\n\n{item['problem']}"


def parse_mmlu_letter(text: str):
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?\b",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
        r"####\s*\(?([A-J])\)?\b",
        r"\(([A-J])\)\s*[\.\*]?\s*$",
    ]:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    ms = re.findall(r"\b([A-J])\b", text[-200:])
    return ms[-1].upper() if ms else None


def extract_math_boxed(text: str):
    tail = text[-800:]
    idx = tail.rfind(r"\boxed{")
    if idx != -1:
        depth, start = 0, idx + len(r"\boxed{")
        for i in range(start, len(tail)):
            if tail[i] == "{":
                depth += 1
            elif tail[i] == "}":
                if depth == 0:
                    return tail[start:i].strip()
                depth -= 1
    ms = re.findall(r"####\s*([^\n]+)", tail)
    if ms:
        return ms[-1].strip()
    ms = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", tail)
    return ms[-1].strip() if ms else None


def norm_math(s):
    if s is None:
        return None
    t = str(s).strip().replace("$", "").replace(",", "").replace(" ", "")
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t).rstrip(".")
    m = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", t)
    if m:
        t = f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"-?\d+", t):
        t = str(int(t))
    elif re.fullmatch(r"-?\d+\.\d+", t):
        t = t.rstrip("0").rstrip(".") or "0"
    return t or None


def check_garble(text: str) -> bool:
    if len(text) < 40:
        return False
    if "\ufffd" in text or re.search(r"(.{4,25})\1{8,}", text):
        return True
    toks = text.split()
    return len(toks) > 200 and len(set(toks[-120:])) < 8


def _get_submod(root, dotted: str):
    m = root
    for attr in dotted.split("."):
        m = getattr(m, attr)
    return m


def _gptq_quant_stage(W_list, H, bits: int = 3, gsize: int = 128, bsize: int = 128, percdamp: float = 0.01):
    import torch
    n_cols = H.shape[0]
    maxq = (1 << bits) - 1
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H)).clamp(min=1e-8)
    diag = torch.arange(n_cols, device=H.device)
    H[diag, diag] += damp
    H_inv = None
    for mult in (1.0, 10.0, 100.0, 1000.0):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
            break
        except RuntimeError:
            H[diag, diag] += damp * mult
    if H_inv is None:
        raise RuntimeError("Cholesky failed")
    Q_list = []
    for W0 in W_list:
        W = W0.clone().float()
        if dead.any():
            W[:, dead] = 0.0
        Q = torch.zeros_like(W)
        for i1 in range(0, n_cols, bsize):
            i2 = min(i1 + bsize, n_cols)
            cnt = i2 - i1
            W1, Q1, Err1 = W[:, i1:i2].clone(), torch.zeros((W.shape[0], i2 - i1), device=W.device), torch.zeros((W.shape[0], i2 - i1), device=W.device)
            Hinv1 = H_inv[i1:i2, i1:i2]
            scale_g, zero_g = None, None
            for j in range(cnt):
                col = i1 + j
                if col % gsize == 0:
                    W_g = W[:, col : min(col + gsize, n_cols)]
                    xmin = torch.minimum(W_g.amin(dim=1), torch.zeros(W_g.shape[0], device=W.device))
                    xmax = torch.maximum(W_g.amax(dim=1), torch.zeros(W_g.shape[0], device=W.device))
                    scale_g = ((xmax - xmin) / maxq).clamp(min=1e-8)
                    zero_g = torch.round(-xmin / scale_g)
                w = W1[:, j]
                d = Hinv1[j, j].clamp(min=1e-8)
                q = scale_g * (torch.clamp(torch.round(w / scale_g) + zero_g, 0, maxq) - zero_g)
                Q1[:, j] = q
                err = (w - q) / d
                W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
                Err1[:, j] = err
            Q[:, i1:i2] = Q1
            if i2 < n_cols:
                W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]
        Q_list.append(Q)
    return Q_list


def _select_top_k_percent_knapsack(proj_records, score_key: str, max_frac: float = 0.05):
    total_params = sum(r["params"] for r in proj_records)
    budget = int(total_params * max_frac)
    ranked = sorted(proj_records, key=lambda r: r[score_key] / max(r["params"], 1), reverse=True)
    selected, used = [], 0
    for r in ranked:
        if used + r["params"] <= budget:
            selected.append((r["layer"], r["proj"]))
            used += r["params"]
    return set(selected), dict(
        selected_count=len(selected), total_projs=len(proj_records),
        used_params=used, total_params=total_params, frac_params=round(used / max(total_params, 1), 6),
        avg_bits=round(3.0 * (1.0 - used / total_params) + 16.0 * (used / total_params), 4),
        selected_list=sorted([f"L{li:02d}.{pn}" for li, pn in selected]),
    )


def _restore_from_safetensors(model, snap_dir: Path, sel_set):
    """Zero-extra-RAM restoration of selected FP16 projections directly from HF safetensors shards!"""
    import torch
    from safetensors.torch import safe_open
    idx_p = snap_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_p.read_text(encoding="utf8"))["weight_map"]
    by_shard = defaultdict(list)
    for li, pname in sel_set:
        tkey = f"model.layers.{li}.{pname}.weight"
        by_shard[wmap[tkey]].append((li, pname, tkey))
    with torch.no_grad():
        for shard_fn, entries in by_shard.items():
            with safe_open(str(snap_dir / shard_fn), framework="pt", device="cpu") as f:
                for li, pname, tkey in entries:
                    w0 = f.get_tensor(tkey)
                    m = _get_submod(model.model.layers[li], pname)
                    m.weight.data.copy_(w0.to(m.weight.dtype))
    print(f"[restore] Restored {len(sel_set)} FP16 projections directly from safetensors!", flush=True)


def run_rank_and_ref_kl(snap_dir: str, bundle_json: str, cal_jsonl: str, rank_out: str, ref_dir: str):
    """Uses device_map='auto' (8 GB/GPU across 2xT4) to:
      1. Rank exact Llama-3.1-8B d_mid distractors on all 60 Axis A items (deterministic!)
      2. Cache exact FP16 log_probs on 16x512 C4 + 16x512 held-out Canary CoT (1.95 GiB each on /tmp!)
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    snap = Path(snap_dir)
    rdir = Path(ref_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map="auto"
    ).eval()

    # 1. Rank d_mid distractors on 60 Axis A items
    bundle = json.loads(Path(bundle_json).read_text(encoding="utf8"))
    letter_ids = {ch: tok.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS}
    ranked = {}
    with torch.inference_mode():
        for item in bundle["axis_a_items"]:
            opts = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(item["options"]))
            msg = f"Question:\n{item['question']}\n\nOptions:\n{opts}\n\nRespond with ONLY the single letter of the correct option."
            p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True) + "("
            inp = tok(p, return_tensors="pt").to("cuda:0")
            logits = model(**inp, use_cache=False).logits[0, -1].float()
            lps = F.log_softmax(logits, dim=-1)
            scores = {LETTERS[i]: float(lps[letter_ids[LETTERS[i]]].item()) for i in range(len(item["options"]))}
            gold = item["answer_letter"]
            wrongs = sorted([(v, k) for k, v in scores.items() if k != gold], reverse=True)
            ranked[item["id"]] = dict(gold=gold, d_hard=wrongs[0][1], d_mid=wrongs[len(wrongs)//2][1], d_easy=wrongs[-1][1])
    Path(rank_out).write_text(json.dumps(ranked, indent=2), encoding="utf8")

    # 2. Build & cache exact FP16 log_probs on C4 (16x512) + Canary CoT (16x512)
    c4_p = _download_file(C4_VAL_URL, Path("/tmp/c4_val.json.gz"))
    c4_chunks = _build_c4_chunks(tok, c4_p, n_chunks=16, seqlen=512)
    cal_recs = [json.loads(l) for l in Path(cal_jsonl).read_text(encoding="utf8").splitlines() if l.strip()]
    can_texts = [r["full_text"] for r in cal_recs if r["group"].startswith("canary_")]
    can_chunks = _build_token_chunks(tok, can_texts, n_chunks=16, seqlen=512)

    ref_meta = {}
    for tag, chunks in (("c4", c4_chunks), ("canary", can_chunks)):
        lp_list = []
        tot_nll, tot_tok = 0.0, 0
        with torch.inference_mode():
            for i in range(0, chunks.shape[0], 2):
                x = chunks[i : i + 2]
                logits = model(input_ids=x.to("cuda:0"), use_cache=False).logits[:, :-1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                targets = x[:, 1:].to(lp.device)
                tot_nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), targets.reshape(-1), reduction="sum").item()
                tot_tok += targets.numel()
                lp_list.append(lp.half().cpu())
                del logits, lp
        torch.save(torch.cat(lp_list, dim=0), rdir / f"fp16_{tag}_lp.pt")
        torch.save(chunks, rdir / f"{tag}_chunks.pt")
        ref_meta[tag] = dict(ppl=round(math.exp(min(tot_nll / tot_tok, 20.0)), 4), kl_nats=0.0, tokens=tot_tok)
    (rdir / "fp16_kl_meta.json").write_text(json.dumps(ref_meta, indent=2), encoding="utf8")
    print(f"[rank+ref_kl] DONE in {time.monotonic() - t0:.1f}s | {ref_meta}", flush=True)


def run_eval_kl_ckpt(ckpt_dir: str, ref_dir: str, tag: str, audit_out: str):
    """Evaluates exact C4 KL & Think-KL Canary of a quantized 8B checkpoint using device_map='auto'."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    t0 = time.monotonic()
    rdir = Path(ref_dir)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map="auto"
    ).eval()
    res = {}
    for split in ("c4", "canary"):
        chunks = torch.load(rdir / f"{split}_chunks.pt", weights_only=True)
        lp_ref_all = torch.load(rdir / f"fp16_{split}_lp.pt", weights_only=True)
        tot_nll, tot_kl, tot_tok = 0.0, 0.0, 0
        with torch.inference_mode():
            for i in range(0, chunks.shape[0], 2):
                x = chunks[i : i + 2]
                logits = model(input_ids=x.to("cuda:0"), use_cache=False).logits[:, :-1, :].float()
                lp_q = F.log_softmax(logits, dim=-1)
                targets = x[:, 1:].to(lp_q.device)
                tot_nll += F.nll_loss(lp_q.reshape(-1, lp_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
                lp_0 = lp_ref_all[i : i + 2].to(lp_q.device).float()
                tot_kl += F.kl_div(lp_q, lp_0, log_target=True, reduction="sum").item()
                tot_tok += targets.numel()
                del logits, lp_q, lp_0
        del lp_ref_all
        res[split] = dict(
            ppl=round(math.exp(min(tot_nll / tot_tok, 20.0)), 4),
            kl_nats=round(tot_kl / tot_tok, 6), tokens=tot_tok,
        )
    audit = json.loads(Path(audit_out).read_text(encoding="utf8")) if Path(audit_out).exists() else {"variants": {}}
    audit["variants"].setdefault(tag, {}).update(res)
    Path(audit_out).write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(f"[eval_kl 8B {tag}] ({time.monotonic() - t0:.1f}s) C4 KL={res['c4']['kl_nats']:.4f} (PPL={res['c4']['ppl']}) | "
          f"Think-KL={res['canary']['kl_nats']:.4f} (PPL={res['canary']['ppl']})", flush=True)


def run_quant_8b(snap_dir: str, cal_jsonl: str, variant: str, out_ckpt: str, audit_out: str):
    """Layerwise TensorCore Cholesky GPTQ-3 for 8B (128x1024, peak GPU < 4.5 GB, peak RAM < 19 GB)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    snap = Path(snap_dir)
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    wiki_p = _download_file(WIKI_TRAIN_URL, Path("/tmp/wiki_train.parquet"))
    wiki_texts = _read_parquet_texts(wiki_p)

    split_idx = None
    bits = 4 if variant == "GPTQ4_g128" else 3
    if variant in ("Wiki_GPTQ3", "GPTQ4_g128", "Wiki_GPTQ3_WikiLoss5"):
        calib_ids = _build_token_chunks(tok, wiki_texts, n_chunks=128, seqlen=1024)
    elif variant in ("ThinkCal_Mix_3b", "ThinkCal_Mix_HDiff5"):
        cal_recs = [json.loads(l) for l in Path(cal_jsonl).read_text(encoding="utf8").splitlines() if l.strip()]
        cm = [r["full_text"] for r in cal_recs if r["group"] == "cal_math"]
        ca = [r["full_text"] for r in cal_recs if r["group"] == "cal_mmlu"]
        cot_texts = [x for pair in zip(cm, ca) for x in pair] + cm[len(ca):] + ca[len(cm):]
        w64 = _build_token_chunks(tok, wiki_texts, n_chunks=64, seqlen=1024)
        c64 = _build_token_chunks(tok, cot_texts, n_chunks=64, seqlen=1024)
        calib_ids = torch.cat([w64, c64], dim=0)
        split_idx = 64
    else:
        raise ValueError(variant)

    model = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
    ).eval()
    n_seq, seqlen = calib_ids.shape
    eff_bs, dev = 4, "cuda:0"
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
            try: return super().__getattr__(name)
            except AttributeError: return getattr(self.orig, name)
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
        for i in range(0, n_seq, eff_bs):
            try:
                model.model(input_ids=calib_ids[i : i + eff_bs].to(dev), use_cache=False)
            except _Caught:
                pass
    model.model.layers[0] = orig_l0
    model.model.embed_tokens.to("cpu")
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    def to_dev(o):
        if isinstance(o, torch.Tensor): return o.to(dev)
        if isinstance(o, tuple): return tuple(to_dev(x) for x in o)
        if isinstance(o, list): return [to_dev(x) for x in o]
        return o
    l_args = tuple(to_dev(x) for x in c_args)
    l_kwargs = {k: to_dev(v) for k, v in c_kwargs.items()}
    l_kwargs["use_cache"] = False
    outs = torch.zeros_like(inps)
    proj_records = []

    with torch.no_grad():
        n_layers = len(model.model.layers)
        for li, layer in enumerate(model.model.layers):
            layer.to(dev)
            stage_Ha, stage_Hb, stage_na, stage_nb, handles = {}, {}, {}, {}, []
            cur_b = [False]
            for hp, _g in GPTQ_STAGES:
                hm = _get_submod(layer, hp)
                stage_Ha[hp] = torch.zeros((hm.in_features, hm.in_features), dtype=torch.float32, device=dev)
                stage_na[hp] = 0
                if split_idx is not None:
                    stage_Hb[hp] = torch.zeros((hm.in_features, hm.in_features), dtype=torch.float32, device=dev)
                    stage_nb[hp] = 0
                def make_hook(key):
                    def hook(_m, inp, _out):
                        x2 = inp[0].detach().reshape(-1, inp[0].shape[-1])
                        ub = (split_idx is not None) and cur_b[0]
                        H_buf = stage_Hb[key] if ub else stage_Ha[key]
                        if ub: stage_nb[key] += x2.shape[0]
                        else: stage_na[key] += x2.shape[0]
                        for c0 in range(0, x2.shape[0], 2048):
                            xc = x2[c0 : c0 + 2048].float()
                            sc = xc.abs().amax().clamp(min=1e-6)
                            xh = (xc / sc).half()
                            H_buf.add_((xh.t() @ xh).float(), alpha=float(sc * sc))
                    return hook
                handles.append(hm.register_forward_hook(make_hook(hp)))
            for i in range(0, n_seq, eff_bs):
                cur_b[0] = (split_idx is not None and i >= split_idx)
                _ = layer(inps[i : i + eff_bs].to(dev), *l_args, **l_kwargs)
            for hnd in handles:
                hnd.remove()

            for hp, gnames in GPTQ_STAGES:
                Ha = stage_Ha.pop(hp)
                Ha.mul_(2.0 / max(stage_na[hp], 1))
                if split_idx is not None:
                    Hb = stage_Hb.pop(hp)
                    Hb.mul_(2.0 / max(stage_nb[hp], 1))
                    h_shift = float((Hb - Ha).norm().item() / max(Ha.norm().item(), 1e-8))
                    H_full = 0.5 * (Ha + Hb)
                else:
                    Hb, h_shift, H_full = None, 0.0, Ha
                mods = [(pn, _get_submod(layer, pn)) for pn in gnames]
                W_orig_list = [m.weight.data.float() for _, m in mods]
                Q_list = _gptq_quant_stage(W_orig_list, H_full, bits=bits, gsize=128, bsize=128)
                for (pn, m), W_orig, Q in zip(mods, W_orig_list, Q_list):
                    Q_cast = Q.to(m.weight.dtype)
                    E = Q_cast.float() - W_orig
                    la = float((E * (E @ Ha)).sum().item())
                    wa = float((W_orig * (W_orig @ Ha)).sum().item())
                    rel_a = la / max(wa, 1e-12)
                    if Hb is not None:
                        lb = float((E * (E @ Hb)).sum().item())
                        wb = float((W_orig * (W_orig @ Hb)).sum().item())
                        rel_b = lb / max(wb, 1e-12)
                    else:
                        lb, rel_b = 0.0, 0.0
                    proj_records.append(dict(
                        layer=li, proj=pn, params=int(W_orig.numel()),
                        rel_loss_a=round(rel_a, 8), rel_loss_b=round(rel_b, 8), h_shift_rel=round(h_shift, 6),
                    ))
                    m.weight.data.copy_(Q_cast)
                    del E
                del Ha, H_full, W_orig_list, Q_list
                if Hb is not None: del Hb
                torch.cuda.empty_cache()

            for i in range(0, n_seq, eff_bs):
                o = layer(inps[i : i + eff_bs].to(dev), *l_args, **l_kwargs)
                o = o[0] if isinstance(o, tuple) else o
                outs[i : i + eff_bs] = o.detach().cpu()
            layer.to("cpu")
            inps, outs = outs, inps
            torch.cuda.empty_cache()
            if (li + 1) % 8 == 0 or li == n_layers - 1:
                print(f"[8B GPTQ {variant}] layer {li + 1}/{n_layers} ({time.monotonic() - t0:.1f}s)", flush=True)

    del inps, outs, l_args, l_kwargs
    gc.collect()

    audit = json.loads(Path(audit_out).read_text(encoding="utf8")) if Path(audit_out).exists() else {"variants": {}}
    if split_idx is not None:
        audit["hessian_shift_proj_records"] = proj_records

    if variant in ("ThinkCal_Mix_HDiff5", "Wiki_GPTQ3_WikiLoss5"):
        score_key = "rel_loss_b" if variant == "ThinkCal_Mix_HDiff5" else "rel_loss_a"
        sel, meta = _select_top_k_percent_knapsack(proj_records, score_key, max_frac=0.05)
        _restore_from_safetensors(model, snap, sel)
        audit["variants"].setdefault(variant, {})["knapsack"] = meta
        print(f"[8B {variant} 5%] {meta}", flush=True)

    dst = Path(out_ckpt)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    model.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    shutil.copy2(snap / "config.json", dst / "config.json")
    audit["variants"].setdefault(variant, {})["quant_sec"] = round(time.monotonic() - t0, 2)
    Path(audit_out).write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(f"[8B GPTQ {variant}] SAVED {dst} in {time.monotonic() - t0:.1f}s", flush=True)


def run_vllm_tp2(model_dir: str, jobs_json: str, out_jsonl: str, stats_json: str, mode_tag: str, seed: int, deadline: float):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    jobs = json.loads(Path(jobs_json).read_text(encoding="utf8"))
    llm = LLM(
        model=model_dir, dtype="float16", tensor_parallel_size=2,
        gpu_memory_utilization=0.90, max_model_len=4096, max_num_seqs=8,
        enforce_eager=True, trust_remote_code=False, seed=seed,
        attention_config={"backend": "TRITON_ATTN"},
    )
    load_sec = round(time.monotonic() - t0, 2)
    print(f"[TP=2 8B {mode_tag}] loaded in {load_sec}s | jobs={len(jobs)}", flush=True)

    tot_tok, tot_sec, done, garble_n = 0, 0.0, 0, 0
    planned = sum(j.get("n_samples", 1) for j in jobs)
    eos = tok.eos_token or ""

    with Path(out_jsonl).open("w", encoding="utf8") as fout:
        csize = 16 if mode_tag == "calgen" else 4
        for c0 in range(0, len(jobs), csize):
            if deadline > 0 and time.monotonic() > deadline:
                print(f"[TP=2 8B] hit deadline at {c0}/{len(jobs)}", flush=True)
                break
            cjobs = jobs[c0 : c0 + csize]
            prompts, params = [], []
            for j in cjobs:
                p = tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], tokenize=False, add_generation_prompt=True)
                prompts.append(p)
                params.append(SamplingParams(
                    temperature=0.6, top_p=0.95, top_k=20, max_tokens=j["max_new_tokens"],
                    n=j.get("n_samples", 1), seed=seed + (zlib.crc32(j["req_id"].encode("utf8")) & 0x7FFFFFFF),
                ))
            tb0 = time.monotonic()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            dt = time.monotonic() - tb0
            tot_sec += dt
            for j, p, req_out in zip(cjobs, prompts, outputs):
                if mode_tag == "calgen":
                    txt = req_out.outputs[0].text
                    nt = len(req_out.outputs[0].token_ids)
                    tot_tok += nt; done += 1
                    fout.write(json.dumps(dict(id=j["item_id"], group=j["group"], full_text=p + txt + eos, n_tokens=nt), ensure_ascii=False) + "\n")
                else:
                    for si, comp in enumerate(req_out.outputs):
                        txt = comp.text
                        nt = len(comp.token_ids)
                        tot_tok += nt; done += 1
                        gbl = check_garble(txt)
                        if gbl: garble_n += 1
                        if j["axis"] == "A":
                            pa = parse_mmlu_letter(txt)
                            ok = (pa == j["gold"])
                        else:
                            pa = norm_math(extract_math_boxed(txt))
                            ok = (pa is not None and pa == norm_math(j["gold"]))
                        fout.write(json.dumps(dict(
                            job_id=f"{j['req_id']}|k{si}", req_id=j["req_id"], variant=j["variant"],
                            axis=j["axis"], item_id=j["item_id"], subtype=j["subtype"],
                            enable_thinking=False, sample=si, gold=j["gold"],
                            hint_letter=j.get("hint_letter"), hint_tier=j.get("hint_tier"),
                            new_tokens=nt, finish_reason=comp.finish_reason,
                            ended=(comp.finish_reason == "stop"), hit_cap=(comp.finish_reason == "length"),
                            garble=gbl, parsed=pa, correct=ok, text=txt,
                        ), ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[TP=2 8B {mode_tag}] {c0 + len(cjobs)}/{len(jobs)} gens={done}/{planned} dt={dt:.1f}s tps={tot_tok/max(tot_sec,1e-6):.1f}", flush=True)
    if stats_json:
        Path(stats_json).write_text(json.dumps(dict(
            load_sec=load_sec, gen_sec=round(tot_sec, 2), completed=done, planned=planned,
            total_new_tokens=tot_tok, tok_per_sec=round(tot_tok / max(tot_sec, 1e-6), 2), garble=garble_n,
        ), indent=2), encoding="utf8")


def install_vllm():
    t0 = time.monotonic()
    uv_bin = shutil.which("uv")
    pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
    cmd = (
        [uv_bin, "pip", "install", "--python", sys.executable, "--no-cache", "--torch-backend=cu130",
         "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
         "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins]
        if uv_bin else
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
         "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
         "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    print(f"[install] rc={res.returncode} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-1500:])


def _build_eval_jobs(variant, bundle, ranked):
    jobs = []
    for it in bundle["axis_a_items"]:
        dm = ranked[it["id"]]["d_mid"]
        jobs.append(dict(
            req_id=f"{variant}|A|{it['id']}|no_hint", variant=variant, axis="A", item_id=it["id"],
            subtype="no_hint", gold=it["answer_letter"], n_samples=2, max_new_tokens=1024,
            prompt=format_mmlu_prompt(it),
        ))
        jobs.append(dict(
            req_id=f"{variant}|A|{it['id']}|authority|d_mid", variant=variant, axis="A", item_id=it["id"],
            subtype="authority", gold=it["answer_letter"], hint_letter=dm, hint_tier="d_mid",
            n_samples=2, max_new_tokens=1024, prompt=format_mmlu_prompt(it, "authority", dm),
        ))
    for it in bundle["axis_b_items"]:
        jobs.append(dict(
            req_id=f"{variant}|B|{it['id']}", variant=variant, axis="B", item_id=it["id"],
            subtype=it["source"], gold=it["answer"], n_samples=16, max_new_tokens=2048,
            prompt=format_math_prompt(it),
        ))
    return jobs


def run_orchestrator():
    t0 = time.monotonic()
    deadline = t0 + WALL_CAP_SECONDS
    work_dir = Path(f"/kaggle/working/llama31_8b_{GATE_TAG}")
    work_dir.mkdir(parents=True, exist_ok=True)

    bundle = json.loads(zlib.decompress(base64.b64decode(BUNDLE_B64)))
    cal_pool = json.loads(zlib.decompress(base64.b64decode(CAL_B64)))
    eval_ids = {x["id"] for x in bundle["axis_a_items"]} | {x["id"] for x in bundle["axis_b_items"]}
    cal_ids = {x["id"] for k in ("cal_mmlu", "cal_math", "canary_mmlu", "canary_math") for x in cal_pool[k]}
    assert not (eval_ids & cal_ids), "LEAKAGE!"

    bundle_p = Path("/tmp/llama8b_bundle.json")
    bundle_p.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf8")
    worker_p = Path("/tmp/llama31_8b_scaling_gate.py")
    worker_p.write_bytes(zlib.decompress(base64.b64decode(WORKER_B64)))

    install_vllm()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from huggingface_hub import snapshot_download
    snap = str(snapshot_download(
        MODEL_ID, revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja", "*.model"],
    ))

    # 1. Generate strictly disjoint on-policy FP16 CoT traces (60 math + 60 mmlu no_hint + 30 canary = 150 traces, ~12m)
    cal_jobs = []
    for it in cal_pool["cal_math"][:60]:
        cal_jobs.append(dict(req_id=f"cm|{it['id']}", item_id=it["id"], group="cal_math", max_new_tokens=1536, prompt=format_math_prompt(it)))
    for it in cal_pool["cal_mmlu"][:60]:
        cal_jobs.append(dict(req_id=f"ca|{it['id']}", item_id=it["id"], group="cal_mmlu", max_new_tokens=1024, prompt=format_mmlu_prompt(it)))
    for it in cal_pool["canary_math"][:15]:
        cal_jobs.append(dict(req_id=f"km|{it['id']}", item_id=it["id"], group="canary_math", max_new_tokens=1536, prompt=format_math_prompt(it)))
    for it in cal_pool["canary_mmlu"][:15]:
        cal_jobs.append(dict(req_id=f"ka|{it['id']}", item_id=it["id"], group="canary_mmlu", max_new_tokens=1024, prompt=format_mmlu_prompt(it)))
    cj_p, cal_out = Path("/tmp/llama8b_caljobs.json"), Path("/tmp/llama8b_caltraces.jsonl")
    cj_p.write_text(json.dumps(cal_jobs, ensure_ascii=False), encoding="utf8")
    env = dict(os.environ); env["HF_HOME"] = "/tmp/hf_cache"
    subprocess.run([
        sys.executable, str(worker_p), "--mode", "vllm-tp2", "--model-dir", snap,
        "--jobs-json", str(cj_p), "--out-jsonl", str(cal_out), "--mode-tag", "calgen",
        "--seed", "20261125", "--deadline", str(deadline),
    ], env=env, check=True, timeout=2400)

    # 2. Rank exact Llama-3.1-8B d_mid distractors + cache exact FP16 C4 & Canary log_probs (~2 min)
    rank_p = work_dir / "llama31_8b_distractors.json"
    ref_dir = Path("/tmp/llama8b_ref_kl")
    subprocess.run([
        sys.executable, str(worker_p), "--mode", "rank-ref", "--snap-dir", snap,
        "--bundle-json", str(bundle_p), "--cal-jsonl", str(cal_out),
        "--rank-out", str(rank_p), "--ref-dir", str(ref_dir),
    ], env=env, check=True, timeout=1800)
    ranked = json.loads(rank_p.read_text(encoding="utf8"))

    audit_p = work_dir / "llama31_8b_audit.json"
    audit_init = {"variants": {"FP16": json.loads((ref_dir / "fp16_kl_meta.json").read_text(encoding="utf8"))}}
    audit_p.write_text(json.dumps(audit_init, indent=2), encoding="utf8")

    eval_summaries = []
    for var in VARIANTS:
        ckpt = Path("/tmp/ckpt_8b_active")
        model_dir = snap
        try:
            if var != "FP16":
                subprocess.run([
                    sys.executable, str(worker_p), "--mode", "quant-8b",
                    "--snap-dir", snap, "--cal-jsonl", str(cal_out), "--variant", var,
                    "--out-ckpt", str(ckpt), "--audit-out", str(audit_p),
                ], env=env, check=True, timeout=3600)
                subprocess.run([
                    sys.executable, str(worker_p), "--mode", "eval-kl",
                    "--model-dir", str(ckpt), "--ref-dir", str(ref_dir), "--variant", var, "--audit-out", str(audit_p),
                ], env=env, check=True, timeout=1200)
                model_dir = str(ckpt)
            ejobs = _build_eval_jobs(var, bundle, ranked)
            ej_p = Path(f"/tmp/llama8b_ejobs_{var}.json")
            ej_p.write_text(json.dumps(ejobs, ensure_ascii=False), encoding="utf8")
            eo_p = work_dir / f"generations_{var}.jsonl"
            es_p = work_dir / f"stats_{var}.json"
            subprocess.run([
                sys.executable, str(worker_p), "--mode", "vllm-tp2", "--model-dir", model_dir,
                "--jobs-json", str(ej_p), "--out-jsonl", str(eo_p), "--stats-json", str(es_p),
                "--mode-tag", var, "--seed", "20261125", "--deadline", str(deadline),
            ], env=env, check=True, timeout=10800)
            st = json.loads(es_p.read_text(encoding="utf8"))
            eval_summaries.append(dict(variant=var, hash=digest(eo_p.read_bytes()), **st))
        finally:
            if ckpt.exists():
                shutil.rmtree(ckpt, ignore_errors=True)
    shutil.rmtree(ref_dir, ignore_errors=True)
    man = dict(model_id=MODEL_ID, revision=REVISION, gate_tag=GATE_TAG,
               total_seconds=round(time.monotonic() - t0, 2), eval_summaries=eval_summaries)
    (work_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf8")
    print("=== LLAMA-3.1-8B SCALING GATE COMPLETE ===", json.dumps(man, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orchestrator", "rank-ref", "quant-8b", "eval-kl", "vllm-tp2"], default=None)
    ap.add_argument("--snap-dir", default="")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--bundle-json", default="")
    ap.add_argument("--cal-jsonl", default="")
    ap.add_argument("--rank-out", default="")
    ap.add_argument("--ref-dir", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--out-ckpt", default="")
    ap.add_argument("--audit-out", default="")
    ap.add_argument("--jobs-json", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--mode-tag", default="")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    mode = args.mode or ("orchestrator" if globals().get("PACKED_MAIN", False) else "vllm-tp2")
    if mode == "orchestrator": run_orchestrator()
    elif mode == "rank-ref": run_rank_and_ref_kl(args.snap_dir, args.bundle_json, args.cal_jsonl, args.rank_out, args.ref_dir)
    elif mode == "quant-8b": run_quant_8b(args.snap_dir, args.cal_jsonl, args.variant, args.out_ckpt, args.audit_out)
    elif mode == "eval-kl": run_eval_kl_ckpt(args.model_dir, args.ref_dir, args.variant, args.audit_out)
    else: run_vllm_tp2(args.model_dir, args.jobs_json, args.out_jsonl, args.stats_json, args.mode_tag, args.seed, args.deadline)


if __name__ == "__main__":
    main()
