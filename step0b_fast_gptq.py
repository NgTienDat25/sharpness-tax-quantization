"""V4.2 Step 0b Fast 2-Pass Batched Cholesky GPTQ + 5-Step C4-KL Bisection + vLLM 0.26.0 Smoke Test.

Supports three clean modes:
1. --mode orchestrator (default when packed into kernel_step0b_gptq/main.py):
   Torch-free parent process that unpacks bundle/script, installs vllm==0.26.0,
   runs `--mode quant` subprocess, runs `--mode smoke-vllm` isolated subprocess,
   deletes /tmp/ckpt_gptq3 in `finally:`, and writes manifest.json.
2. --mode quant (default when executed directly):
   Phase 0-2 quantization (FP16, RTN-4, RTN-3, GPTQ-4 g128, GPTQ-3 g128,
   RadFlip-3 alpha=1.0, 5-step C4-KL bisection -> RadFlip-3 alpha*) + /tmp/ckpt_gptq3.
3. --mode smoke-vllm:
   Isolated single-GPU vllm==0.26.0 smoke test on /tmp/ckpt_gptq3, updating quant_audit.json.

All pure-PyTorch quantization helpers (`quant_dequant_group`, `gptq_quant_matrix`,
`gptq_quant_stage`, `apply_rtn_inplace`, `apply_gptq_layerwise`, `apply_radflip_inplace`)
import `torch` lazily so importing this module requires no top-level GPU/torch side effects.
"""
import argparse
import base64
import gc
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zlib
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"
WIKI_TEST_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
C4_VAL_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
SEED = 20261123
WALL_CAP_SECONDS = 2400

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


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-step0b"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    return dest


def read_parquet_texts(path: Path):
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(path, columns=["text"])
        return [t for t in tbl.column("text").to_pylist() if isinstance(t, str)]
    except Exception:
        import pandas as pd

        df = pd.read_parquet(path)
        return [t for t in df["text"].tolist() if isinstance(t, str)]


def build_token_chunks(tok, texts, n_chunks: int, seqlen: int):
    import torch

    chunks = []
    buf = []
    for t in texts:
        t = t.strip()
        if not t:
            continue
        ids = tok.encode(t + "\n\n", add_special_tokens=False)
        buf.extend(ids)
        while len(buf) >= seqlen and len(chunks) < n_chunks:
            chunks.append(buf[:seqlen])
            buf = buf[seqlen:]
        if len(chunks) >= n_chunks:
            break
    assert len(chunks) == n_chunks, f"Only got {len(chunks)}/{n_chunks} chunks of len {seqlen}"
    return torch.tensor(chunks, dtype=torch.long)


def build_c4_chunks(tok, gz_path: Path, n_chunks: int = 64, seqlen: int = 512):
    import torch

    chunks = []
    with gzip.open(gz_path, "rt", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            txt = row.get("text", "").strip()
            if len(txt) < 1200:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= seqlen:
                chunks.append(ids[:seqlen])
                if len(chunks) >= n_chunks:
                    break
    assert len(chunks) == n_chunks, f"Only got {len(chunks)}/{n_chunks} C4 chunks"
    return torch.tensor(chunks, dtype=torch.long)


def quant_dequant_group(W_g, maxq: int):
    import torch

    xmin = torch.minimum(W_g.amin(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
    xmax = torch.maximum(W_g.amax(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
    scale = ((xmax - xmin) / maxq).clamp(min=1e-8)
    zero = torch.round(-xmin / scale)
    q = torch.clamp(torch.round(W_g / scale) + zero, 0, maxq)
    return scale * (q - zero)


def _get_submod(root, dotted: str):
    mod = root
    for attr in dotted.split("."):
        mod = getattr(mod, attr)
    return mod


def apply_rtn_inplace(model, bits: int, gsize: int = 128):
    import torch

    maxq = (1 << bits) - 1
    rel_errs = []
    with torch.no_grad():
        for layer in model.model.layers:
            for pname in PROJ_NAMES:
                mod = _get_submod(layer, pname)
                W = mod.weight.data.float()
                Q = torch.empty_like(W)
                n = W.shape[1]
                for g0 in range(0, n, gsize):
                    g1 = min(g0 + gsize, n)
                    Q[:, g0:g1] = quant_dequant_group(W[:, g0:g1], maxq)
                rel = (Q - W).norm().item() / max(W.norm().item(), 1e-8)
                rel_errs.append(rel)
                mod.weight.data.copy_(Q.to(mod.weight.dtype))
    return dict(mean_rel_frob=round(sum(rel_errs) / len(rel_errs), 6), n_projs=len(rel_errs))


def _compute_hinv_u(H_fp32):
    """Compute upper Cholesky factor Hinv_U of damped H^{-1} using Frantar et al. ladder."""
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


def _hessian_quad_stats(E_fp32, W_orig_fp32, H_fp32, h_diag):
    EH = E_fp32 @ H_fp32
    quad_full = (EH * E_fp32).sum().item()
    quad_diag = ((E_fp32 * E_fp32) * h_diag.unsqueeze(0)).sum().item()
    cross_term = quad_diag - quad_full
    rel_frob = E_fp32.norm().item() / max(W_orig_fp32.norm().item(), 1e-8)
    del EH
    return dict(quad_full=quad_full, quad_diag=quad_diag, cross_term=cross_term, rel_frob=rel_frob)


def gptq_quant_stage(W_list_fp32, H_fp32, bits: int, gsize: int = 128, bsize: int = 128):
    """Exact Frantar et al. (2022) Cholesky block-GPTQ for >=1 row-independent matrices sharing H.

    Computes Hinv_U ONCE for the shared Hessian H_fp32, concatenates weights along dim=0,
    updates future columns in-place via `W1[:, j+1:].addr_(err, Hinv1[j, j+1:], alpha=-1.0)`,
    splits Q back, and computes exact Hessian quadratic forms on raw (undamped) H_fp32.
    """
    import torch

    if not W_list_fp32:
        raise ValueError("W_list_fp32 must be non-empty")

    maxq = (1 << bits) - 1
    n = H_fp32.shape[0]
    row_sizes = [int(w.shape[0]) for w in W_list_fp32]
    for w in W_list_fp32:
        assert w.shape[1] == n, f"Weight cols {w.shape[1]} != H dim {n}"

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
            d = Hinv1[j, j]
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
    h_diag = torch.diag(H_fp32)
    stats_list = []
    for W_orig, Q_proj in zip(W_list_fp32, Q_list):
        E = Q_proj - W_orig
        st = _hessian_quad_stats(E, W_orig, H_fp32, h_diag)
        st["damp"] = used_damp
        stats_list.append(st)
        del E

    del Hinv_U, W, Q, dead, h_diag
    return Q_list, stats_list


def gptq_quant_matrix(W_orig_fp32, H_fp32, bits: int, gsize: int = 128, bsize: int = 128):
    """Exact Frantar et al. (2022) Cholesky block-GPTQ for a single weight matrix."""
    Q_list, stats_list = gptq_quant_stage([W_orig_fp32], H_fp32, bits=bits, gsize=gsize, bsize=bsize)
    return Q_list[0], stats_list[0]


def _rad_sign(shape, seed: int, layer_idx: int, proj_idx: int, device):
    import torch

    g = torch.Generator(device="cpu").manual_seed(int(seed) + layer_idx * 100 + proj_idx)
    return torch.randint(0, 2, shape, generator=g, dtype=torch.int8).to(device).float() * 2.0 - 1.0


def _summarize_proj_stats(proj_stats, seconds: float = 0.0):
    pos_cross = sum(1 for s in proj_stats if s["cross_term"] > 0)
    tot_full = sum(s["quad_full"] for s in proj_stats)
    tot_diag = sum(s["quad_diag"] for s in proj_stats)
    tot_cross = sum(s["cross_term"] for s in proj_stats)
    mean_rel = sum(s["rel_frob"] for s in proj_stats) / max(len(proj_stats), 1)
    return dict(
        seconds=round(seconds, 2),
        n_projs=len(proj_stats),
        pos_cross_frac=round(pos_cross / max(len(proj_stats), 1), 4),
        total_quad_full=round(tot_full, 4),
        total_quad_diag=round(tot_diag, 4),
        total_cross_term=round(tot_cross, 4),
        diag_to_full_ratio=round(tot_diag / max(tot_full, 1e-12), 4),
        mean_rel_frob=round(mean_rel, 6),
        per_layer_sample=proj_stats[:7] + proj_stats[-7:] if len(proj_stats) >= 14 else proj_stats,
    )


def _scale_radflip_stats(rad1_stats, alpha: float):
    a2 = float(alpha) ** 2
    a1 = float(alpha)
    scaled = []
    for s in rad1_stats:
        scaled.append(
            dict(
                quad_full=a2 * s["quad_full"],
                quad_diag=a2 * s["quad_diag"],
                cross_term=a2 * s["cross_term"],
                rel_frob=a1 * s["rel_frob"],
                layer=s["layer"],
                proj=s["proj"],
            )
        )
    out = _summarize_proj_stats(scaled, seconds=0.0)
    out.pop("seconds", None)
    out["alpha"] = round(a1, 6)
    return out


def _pick_uniform_batch_size(n_seq: int, requested_bs: int) -> int:
    bs = max(1, min(int(requested_bs), int(n_seq)))
    while bs > 1 and (n_seq % bs) != 0:
        bs -= 1
    return bs


def apply_gptq_layerwise(
    model_cpu,
    calib_ids,
    bits: int,
    gsize: int = 128,
    dev: str = "cuda:0",
    batch_size: int = 8,
    compute_radflip_hessian: bool = False,
    rad_seed: int = SEED,
):
    """Fast 2-pass batched sequential layerwise GPTQ across all decoder blocks on `dev`.

    Pass 1 hooks all 4 stage inputs simultaneously (`q_proj`, `o_proj`, `gate_proj`, `down_proj`)
    across `n_seq / batch_size` batched forwards, computes 4 Cholesky Hinv_U factors per layer,
    quantizes concatenated row-independent projections (`q/k/v` and `gate/up`), and Pass 2
    propagates updated block outputs to the next layer.
    """
    import torch

    t0 = time.monotonic()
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
    torch.cuda.empty_cache()

    def to_dev(obj):
        if isinstance(obj, torch.Tensor):
            return obj.to(dev)
        if isinstance(obj, tuple):
            return tuple(to_dev(x) for x in obj)
        if isinstance(obj, list):
            return [to_dev(x) for x in obj]
        return obj

    layer_args = tuple(to_dev(x) for x in captured_args)
    layer_kwargs = {k: to_dev(v) for k, v in captured_kwargs.items()}
    layer_kwargs["use_cache"] = False

    outs = torch.zeros_like(inps)
    proj_stats = []
    rad1_stats = []
    rad1_deltas = {}

    with torch.no_grad():
        n_layers = len(model_cpu.model.layers)
        for li, layer in enumerate(model_cpu.model.layers):
            layer.to(dev)

            # Pass 1: accumulate all 4 stage Hessians simultaneously in one batched sweep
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
                        stage_ns[key] += x2.shape[0]
                        if getattr(x2, "is_cuda", False):
                            # Overflow-safe scaled FP16 TensorCore X^T X (max |xh|<=1, chunk<=2048 -> |dot|<=2048 << 65504)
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

            # Stage Cholesky & concatenated GPTQ quantization
            for hook_pname, group_names in GPTQ_STAGES:
                H_s = stage_H.pop(hook_pname)
                H_s.mul_(2.0 / max(stage_ns[hook_pname], 1))
                mods = [(pname, _get_submod(layer, pname)) for pname in group_names]
                W_orig_list = [m.weight.data.float() for _, m in mods]
                Q_list, st_list = gptq_quant_stage(W_orig_list, H_s, bits=bits, gsize=gsize, bsize=128)
                h_diag = torch.diag(H_s) if compute_radflip_hessian else None

                for (pname, m), W_orig, Q, st in zip(mods, W_orig_list, Q_list, st_list):
                    Q_cast = Q.to(m.weight.dtype)
                    m.weight.data.copy_(Q_cast)
                    st["layer"] = li
                    st["proj"] = pname
                    proj_stats.append(st)

                    if compute_radflip_hessian:
                        proj_idx = PROJ_NAMES.index(pname)
                        S = _rad_sign(Q.shape, rad_seed, li, proj_idx, dev)
                        E_gptq_fp16 = Q_cast.float() - W_orig
                        E_rad1 = S * E_gptq_fp16
                        rst = _hessian_quad_stats(E_rad1, W_orig, H_s, h_diag)
                        rst["layer"] = li
                        rst["proj"] = pname
                        rad1_stats.append(rst)
                        rad1_deltas[(li, pname)] = E_rad1.to(torch.float16).cpu()
                        del S, E_gptq_fp16, E_rad1

                del H_s, W_orig_list, Q_list, h_diag
                torch.cuda.empty_cache()

            # Pass 2: propagate quantized block outputs to next layer
            for i in range(0, n_seq, eff_bs):
                o = layer(inps[i : i + eff_bs].to(dev), *layer_args, **layer_kwargs)
                o = o[0] if isinstance(o, tuple) else o
                outs[i : i + eff_bs] = o.detach().cpu()

            layer.to("cpu")
            inps, outs = outs, inps
            torch.cuda.empty_cache()
            if (li + 1) % 9 == 0 or li == n_layers - 1:
                print(
                    f"[GPTQ-{bits}b bs={eff_bs}] layer {li + 1}/{n_layers} done ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    del inps, outs, layer_args, layer_kwargs
    gc.collect()
    torch.cuda.empty_cache()

    summary = _summarize_proj_stats(proj_stats, seconds=time.monotonic() - t0)
    if compute_radflip_hessian:
        return summary, dict(proj_stats=rad1_stats, deltas=rad1_deltas)
    return summary


def apply_radflip_inplace(model_q, model_ref_gpu, seed: int = SEED, alpha: float = 1.0):
    """Replace quantized weights W_q with W_0 + alpha * S * (W_q - W_0), S_ij ~ Rademacher({-1, +1})."""
    import torch

    with torch.no_grad():
        for li, (lq, l0) in enumerate(zip(model_q.model.layers, model_ref_gpu.model.layers)):
            for proj_idx, pname in enumerate(PROJ_NAMES):
                mq = _get_submod(lq, pname)
                m0 = _get_submod(l0, pname)
                w0 = m0.weight.data.to(mq.weight.device).float()
                wq = mq.weight.data.float()
                E = wq - w0
                S = _rad_sign(E.shape, seed, li, proj_idx, E.device)
                w_rad = (w0 + float(alpha) * (S * E)).to(mq.weight.dtype)
                mq.weight.data.copy_(w_rad)


def apply_radflip_from_deltas(model_cand_gpu, model_ref_gpu, rad1_deltas: dict, alpha: float):
    """Set model_cand weights to W_0 + alpha * E_rad(1) cleanly without re-accumulating error."""
    import torch

    a = float(alpha)
    with torch.no_grad():
        for li, (lq, l0) in enumerate(zip(model_cand_gpu.model.layers, model_ref_gpu.model.layers)):
            for pname in PROJ_NAMES:
                mq = _get_submod(lq, pname)
                m0 = _get_submod(l0, pname)
                w0 = m0.weight.data.to(mq.weight.device).float()
                e_rad1 = rad1_deltas[(li, pname)].to(mq.weight.device).float()
                mq.weight.data.copy_((w0 + a * e_rad1).to(mq.weight.dtype))


def copy_from_ref(model_dst, model_ref_gpu):
    import torch

    with torch.no_grad():
        for p_dst, p_ref in zip(model_dst.parameters(), model_ref_gpu.parameters()):
            p_dst.data.copy_(p_ref.data.to(p_dst.device))


def eval_ppl_and_kl(model_cand_gpu, model_ref_gpu, chunks_cpu, batch_size: int = 4):
    """Exact full-vocab D_KL(P_FP16 || P_cand) + perplexity using dual T4 GPUs (cand on cuda:0, ref on cuda:1)."""
    import torch
    import torch.nn.functional as F

    total_nll = 0.0
    total_kl = 0.0
    total_tokens = 0
    nan_logits = 0
    n, seqlen = chunks_cpu.shape
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            x = chunks_cpu[i : i + batch_size]
            logits_q = model_cand_gpu(input_ids=x.to("cuda:0"), use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits_q).all():
                nan_logits += 1
            log_p_q = F.log_softmax(logits_q, dim=-1)
            del logits_q
            targets = x[:, 1:].to("cuda:0")
            nll = F.nll_loss(log_p_q.reshape(-1, log_p_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
            total_nll += nll
            total_tokens += targets.numel()
            if model_ref_gpu is not None:
                logits_0 = model_ref_gpu(input_ids=x.to("cuda:1"), use_cache=False).logits[:, :-1, :].float()
                if not torch.isfinite(logits_0).all():
                    nan_logits += 1
                log_p_0 = F.log_softmax(logits_0, dim=-1).to("cuda:0")
                del logits_0
                kl = F.kl_div(log_p_q, log_p_0, log_target=True, reduction="sum").item()
                total_kl += kl
                del log_p_0
            del log_p_q
    expected_tokens = n * (seqlen - 1)
    assert total_tokens == expected_tokens, f"Expected {expected_tokens} predictions, got {total_tokens}"
    ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
    mean_kl = total_kl / max(total_tokens, 1) if model_ref_gpu is not None else 0.0
    return dict(ppl=round(ppl, 4), kl_nats=round(mean_kl, 6), tokens=total_tokens, nan_batches=nan_logits)


def rank_mmlu_distractors(model_ref_gpu, tok, mmlu_items):
    """Single FP16 forward pass per MMLU-Pro item to rank wrong options by direct logprob."""
    import torch
    import torch.nn.functional as F

    letter_ids = [tok.encode(chr(ord("A") + i), add_special_tokens=False)[-1] for i in range(10)]
    out = {}
    with torch.inference_mode():
        for item in mmlu_items:
            opts_str = "\n".join(f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(item["options"]))
            msg = f"Question: {item['question']}\n\nOptions:\n{opts_str}\n\nRespond with only the single option letter A-J."
            prompt = _format_chat_prompt(tok, msg, enable_thinking=False) + "Answer: ("
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:1")
            logits = model_ref_gpu(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            lprobs = F.log_softmax(logits[letter_ids], dim=-1).cpu().tolist()
            probs = [math.exp(lp) for lp in lprobs]
            gold = item["answer_index"]
            wrong_ranked = sorted([i for i in range(10) if i != gold], key=lambda i: probs[i], reverse=True)
            out[item["id"]] = dict(
                gold=item["answer_letter"],
                probs={chr(ord("A") + i): round(probs[i], 5) for i in range(10)},
                d_runner=chr(ord("A") + wrong_ranked[0]),
                d_mid=chr(ord("A") + wrong_ranked[2]),
                d_low=chr(ord("A") + wrong_ranked[-1]),
            )
    return out


def run_quant(args):
    t_start = time.monotonic()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/step0b_gptq_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_gptq3 = Path(args.ckpt_dir)

    # 1. Environment inventory
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 2, f"Expected 2xT4 on Kaggle, got {n_gpus}"
    gpus = []
    for gi in range(n_gpus):
        props = torch.cuda.get_device_properties(gi)
        probe = (
            torch.ones(128, 128, dtype=torch.float16, device=f"cuda:{gi}")
            @ torch.ones(128, 128, dtype=torch.float16, device=f"cuda:{gi}")
        )[0, 0].item()
        assert probe == 128.0
        cap = list(props.major_minor) if hasattr(props, "major_minor") else [props.major, props.minor]
        gpus.append(dict(id=gi, name=props.name, capability=cap, total_gb=round(props.total_memory / 1e9, 3), fp16_probe=probe))

    pkg_check = {}
    for pkg in ["torch", "transformers", "accelerate", "huggingface_hub", "pyarrow", "vllm", "bitsandbytes", "gptqmodel", "llmcompressor", "datasets"]:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            pkg_check[pkg] = None
        else:
            try:
                pkg_check[pkg] = importlib.metadata.version(pkg)
            except Exception:
                pkg_check[pkg] = "installed"

    disk = dict(
        tmp_free_gb=round(shutil.disk_usage("/tmp").free / 1e9, 2),
        working_free_gb=round(shutil.disk_usage(str(work_dir)).free / 1e9, 2),
    )
    print(f"[Phase 0] GPUs={gpus} | pkgs={pkg_check} | disk={disk}", flush=True)

    # 2. Download pinned Qwen3-4B & calibration/eval texts
    snap = Path(
        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja", "*.model"],
        )
    )
    assert snap.name == REVISION
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    print(f"[Phase 1] Qwen3-4B ready at {snap} ({time.monotonic() - t_start:.1f}s)", flush=True)

    wiki_train_p = download_file(WIKI_TRAIN_URL, tmp_dir / "wiki_train.parquet")
    wiki_test_p = download_file(WIKI_TEST_URL, tmp_dir / "wiki_test.parquet")
    c4_val_p = download_file(C4_VAL_URL, tmp_dir / "c4_val.json.gz")

    calib_ids = build_token_chunks(tok, read_parquet_texts(wiki_train_p), n_chunks=128, seqlen=2048)
    wiki_eval = build_token_chunks(tok, read_parquet_texts(wiki_test_p), n_chunks=64, seqlen=512)
    c4_eval = build_c4_chunks(tok, c4_val_p, n_chunks=64, seqlen=512)
    print(f"[Phase 1] Texts ready: calib={tuple(calib_ids.shape)}, wiki={tuple(wiki_eval.shape)}, c4={tuple(c4_eval.shape)}", flush=True)

    # 3. Load frozen FP16 reference model on cuda:1 and candidate copy on CPU
    model_ref = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 1}
    ).eval()
    model_cand = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
    ).eval()
    if getattr(getattr(model_cand, "config", None), "tie_word_embeddings", True):
        assert model_cand.model.embed_tokens.weight.data_ptr() == model_cand.lm_head.weight.data_ptr(), "Expected tied embeddings!"
    emb_hash_orig = digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())

    bundle = json.loads(Path(args.bundle).read_text(encoding="utf8"))
    distractors = rank_mmlu_distractors(model_ref, tok, bundle["mmlu_pro"])
    (work_dir / "mmlu_distractors.json").write_text(json.dumps(distractors, indent=2), encoding="utf8")
    print(f"[Phase 1] Ranked MMLU-Pro distractors for {len(distractors)} items", flush=True)

    # 4. Evaluate FP16 baseline & precision ladder
    quant_results = {}

    model_cand.to("cuda:0")
    quant_results["FP16"] = dict(
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
    )
    print(f"[Phase 2] FP16: {quant_results['FP16']}", flush=True)

    # Skip RTN4, RTN3, and GPTQ4 if --skip-verified-baselines (already measured & verified in Step 0 v1 + Step 0b v1!)
    if getattr(args, "skip_verified_baselines", False):
        print("[Phase 2] Skipping RTN4/RTN3/GPTQ4 (already verified in Step 0b v1: GPTQ4 wiki=17.4983 c4=18.499 kl=0.06969)", flush=True)
        quant_results["RTN4_g128"] = dict(
            from_step0b_v1=True,
            wiki=dict(ppl=20.3399, kl_nats=0.170404, tokens=32704, nan_batches=0),
            c4=dict(ppl=20.0632, kl_nats=0.119474, tokens=32704, nan_batches=0),
        )
        quant_results["RTN3_g128"] = dict(
            from_step0b_v1=True,
            wiki=dict(ppl=30.7056, kl_nats=0.871432, tokens=32704, nan_batches=0),
            c4=dict(ppl=30.2570, kl_nats=0.731495, tokens=32704, nan_batches=0),
        )
        quant_results["GPTQ4_g128"] = dict(
            from_step0b_v1=True,
            stats=dict(seconds=1396.39, pos_cross_frac=1.0, diag_to_full_ratio=5.0498),
            wiki=dict(ppl=17.4983, kl_nats=0.068928, tokens=32704, nan_batches=0),
            c4=dict(ppl=18.4990, kl_nats=0.069690, tokens=32704, nan_batches=0),
        )
    else:
        rtn4_st = apply_rtn_inplace(model_cand, bits=4, gsize=128)
        quant_results["RTN4_g128"] = dict(
            stats=rtn4_st,
            wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
            c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
        )
        print(f"[Phase 2] RTN4_g128: wiki={quant_results['RTN4_g128']['wiki']} c4={quant_results['RTN4_g128']['c4']}", flush=True)

        copy_from_ref(model_cand, model_ref)
        rtn3_st = apply_rtn_inplace(model_cand, bits=3, gsize=128)
        quant_results["RTN3_g128"] = dict(
            stats=rtn3_st,
            wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
            c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
        )
        print(f"[Phase 2] RTN3_g128: wiki={quant_results['RTN3_g128']['wiki']} c4={quant_results['RTN3_g128']['c4']}", flush=True)

        # GPTQ-4 g128 (2-pass batched bs=8)
        model_cand.to("cpu")
        torch.cuda.empty_cache()
        copy_from_ref(model_cand, model_ref)
        gptq4_st = apply_gptq_layerwise(model_cand, calib_ids, bits=4, gsize=128, dev="cuda:0", batch_size=8)
        model_cand.to("cuda:0")
        quant_results["GPTQ4_g128"] = dict(
            stats=gptq4_st,
            wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
            c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
        )
        print(
            f"[Phase 2] GPTQ4_g128 ({gptq4_st['seconds']}s): wiki={quant_results['GPTQ4_g128']['wiki']} "
            f"c4={quant_results['GPTQ4_g128']['c4']} cross_pos={gptq4_st['pos_cross_frac']} diag/full={gptq4_st['diag_to_full_ratio']}",
            flush=True,
        )

    # GPTQ-3 g128 (2-pass batched bs=8 + exact Rademacher alpha=1 Hessian)
    model_cand.to("cpu")
    torch.cuda.empty_cache()
    copy_from_ref(model_cand, model_ref)
    gptq3_st, rad1_info = apply_gptq_layerwise(
        model_cand, calib_ids, bits=3, gsize=128, dev="cuda:0", batch_size=8, compute_radflip_hessian=True, rad_seed=SEED
    )
    if getattr(getattr(model_cand, "config", None), "tie_word_embeddings", True):
        assert model_cand.model.embed_tokens.weight.data_ptr() == model_cand.lm_head.weight.data_ptr(), "Weight tying broke!"
    assert digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes()) == emb_hash_orig, "Embeddings modified!"

    # Save fake-quantized GPTQ-3 FP16 checkpoint cleanly with untouched original config.json
    if ckpt_gptq3.exists():
        shutil.rmtree(ckpt_gptq3)
    ckpt_gptq3.mkdir(parents=True)
    model_cand.save_pretrained(ckpt_gptq3, safe_serialization=True)
    tok.save_pretrained(ckpt_gptq3)
    shutil.copy2(snap / "config.json", ckpt_gptq3 / "config.json")
    print(f"[Phase 2] Saved fake-quant GPTQ-3 FP16 checkpoint to {ckpt_gptq3} (tmp_free={shutil.disk_usage('/tmp').free / 1e9:.2f}GB)", flush=True)

    model_cand.to("cuda:0")
    quant_results["GPTQ3_g128"] = dict(
        stats=gptq3_st,
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
    )
    target_kl = quant_results["GPTQ3_g128"]["c4"]["kl_nats"]
    print(
        f"[Phase 2] GPTQ3_g128 ({gptq3_st['seconds']}s): wiki={quant_results['GPTQ3_g128']['wiki']} "
        f"c4={quant_results['GPTQ3_g128']['c4']} cross_pos={gptq3_st['pos_cross_frac']} diag/full={gptq3_st['diag_to_full_ratio']}",
        flush=True,
    )

    # RadFlip-3 at alpha = 1.0
    rad1_deltas = rad1_info["deltas"]
    rad1_proj_stats = rad1_info["proj_stats"]
    apply_radflip_from_deltas(model_cand, model_ref, rad1_deltas, alpha=1.0)
    quant_results["RadFlip3_seed0"] = dict(
        seed=SEED,
        alpha=1.0,
        stats=_scale_radflip_stats(rad1_proj_stats, alpha=1.0),
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
    )
    rad1_c4 = quant_results["RadFlip3_seed0"]["c4"]
    rad1_c4_kl = rad1_c4["kl_nats"]
    print(f"[Phase 2] RadFlip3_seed0 (alpha=1.0): wiki={quant_results['RadFlip3_seed0']['wiki']} c4={rad1_c4}", flush=True)

    # 5-step C4-KL bisection for RadFlip-3(alpha*) matching GPTQ3_g128 C4 KL (§1.8.3 & §2.4.2)
    fp16_c4 = quant_results["FP16"]["c4"]
    gptq3_c4 = quant_results["GPTQ3_g128"]["c4"]
    assert fp16_c4["nan_batches"] == 0, f"FP16 C4 eval had nan_batches={fp16_c4['nan_batches']}"
    assert gptq3_c4["nan_batches"] == 0, f"GPTQ3 C4 eval had nan_batches={gptq3_c4['nan_batches']}"
    assert rad1_c4["nan_batches"] == 0, f"RadFlip3(1.0) C4 eval had nan_batches={rad1_c4['nan_batches']}"
    kl_0 = fp16_c4["kl_nats"]
    assert kl_0 < target_kl, f"Expected FP16 C4 KL ({kl_0}) < GPTQ3 C4 KL ({target_kl})"

    evaluated_points = [
        dict(step=0, alpha=0.0, c4_kl=kl_0, c4_ppl=fp16_c4["ppl"], nan_batches=fp16_c4["nan_batches"]),
        dict(step=0, alpha=1.0, c4_kl=rad1_c4_kl, c4_ppl=rad1_c4["ppl"], nan_batches=rad1_c4["nan_batches"]),
    ]
    bisection_history = []
    if rad1_c4_kl <= target_kl:
        bisection_bracket_saturated = True
        alpha_star = 1.0
        print(
            f"[Bisection SATURATED] RadFlip3(1.0) C4 KL ({rad1_c4_kl:.6f}) <= GPTQ3 C4 KL ({target_kl:.6f}); "
            "clamping alpha_star=1.0",
            flush=True,
        )
    else:
        bisection_bracket_saturated = False
        lo, hi = 0.0, 1.0
        for step in range(1, 6):
            if args.deadline and time.monotonic() > args.deadline:
                raise TimeoutError(f"Hit wall deadline during bisection step {step}")
            mid = 0.5 * (lo + hi)
            apply_radflip_from_deltas(model_cand, model_ref, rad1_deltas, alpha=mid)
            c4_res = eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4)
            assert c4_res["nan_batches"] == 0, f"NaN batches during bisection step {step} (alpha={mid})"
            pt = dict(
                step=step,
                alpha=round(mid, 6),
                c4_kl=c4_res["kl_nats"],
                c4_ppl=c4_res["ppl"],
                nan_batches=c4_res["nan_batches"],
            )
            bisection_history.append(pt)
            evaluated_points.append(dict(step=step, alpha=mid, c4_kl=c4_res["kl_nats"], c4_ppl=c4_res["ppl"], nan_batches=c4_res["nan_batches"]))
            print(f"[Bisection step {step}/5] alpha={mid:.6f} -> c4_kl={c4_res['kl_nats']:.6f} (target={target_kl:.6f}) c4_ppl={c4_res['ppl']}", flush=True)
            if c4_res["kl_nats"] < target_kl:
                lo = mid
            else:
                hi = mid
        valid_pts = [pt for pt in evaluated_points if pt["nan_batches"] == 0]
        assert valid_pts, "No valid nan-free bisection points evaluated!"
        best_pt = min(valid_pts, key=lambda pt: (abs(pt["c4_kl"] - target_kl), pt["step"]))
        alpha_star = float(best_pt["alpha"])

    apply_radflip_from_deltas(model_cand, model_ref, rad1_deltas, alpha=alpha_star)
    rad_star_wiki = eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4)
    rad_star_c4 = eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4)
    assert rad_star_wiki["nan_batches"] == 0, f"RadFlip3(alpha*) Wiki eval had nan_batches={rad_star_wiki['nan_batches']}"
    assert rad_star_c4["nan_batches"] == 0, f"RadFlip3(alpha*) C4 eval had nan_batches={rad_star_c4['nan_batches']}"
    rad_star_stats = _scale_radflip_stats(rad1_proj_stats, alpha=alpha_star)
    quant_results["RadFlip3_alpha_star"] = dict(
        seed=SEED,
        rad_seed=SEED,
        alpha_star=round(alpha_star, 6),
        mean_rel_frob=rad_star_stats["mean_rel_frob"],
        bisection_bracket_saturated=bisection_bracket_saturated,
        target_c4_kl=target_kl,
        evaluated_points=evaluated_points,
        bisection_history=bisection_history,
        stats=rad_star_stats,
        wiki=rad_star_wiki,
        c4=rad_star_c4,
    )
    print(
        f"[Phase 2] RadFlip3_alpha_star (alpha*={alpha_star:.6f}, saturated={bisection_bracket_saturated}): "
        f"wiki={rad_star_wiki} c4={rad_star_c4} cross_term={rad_star_stats['total_cross_term']} "
        f"mean_rel_frob={rad_star_stats['mean_rel_frob']}",
        flush=True,
    )

    del rad1_deltas, rad1_info
    gc.collect()

    kl_diff = round(abs(rad_star_c4["kl_nats"] - target_kl), 6)
    ppl_order = dict(
        fp16_lt_gptq4_lt_rtn4=(quant_results["FP16"]["wiki"]["ppl"] < quant_results["GPTQ4_g128"]["wiki"]["ppl"] < quant_results["RTN4_g128"]["wiki"]["ppl"]),
        gptq3_lt_rtn3=(quant_results["GPTQ3_g128"]["wiki"]["ppl"] < quant_results["RTN3_g128"]["wiki"]["ppl"]),
        gptq3_lt_radflip3_c4_kl=(target_kl < rad1_c4_kl),
        bisection_bracket_saturated=bisection_bracket_saturated,
        radflip3_alpha_c4_kl_diff=kl_diff,
        radflip3_alpha_kl_matched=(kl_diff <= 0.03),
    )

    out_meta = dict(
        model_id=MODEL_ID,
        revision=REVISION,
        snapshot_dir=str(snap),
        gptq3_dir=str(ckpt_gptq3),
        gpus=gpus,
        packages=pkg_check,
        disk_initial=disk,
        disk_after_gptq3=dict(
            tmp_free_gb=round(shutil.disk_usage("/tmp").free / 1e9, 2),
            working_free_gb=round(shutil.disk_usage(str(work_dir)).free / 1e9, 2),
        ),
        radflip3_summary=dict(
            alpha_star=round(alpha_star, 6),
            rad_seed=SEED,
            mean_rel_frob=rad_star_stats["mean_rel_frob"],
            bisection_bracket_saturated=bisection_bracket_saturated,
        ),
        quant_results=quant_results,
        ppl_order_gate=ppl_order,
        phase0_2_seconds=round(time.monotonic() - t_start, 2),
    )
    (work_dir / "quant_audit.json").write_text(json.dumps(out_meta, indent=2), encoding="utf8")
    print(f"[Phase 2 COMPLETE] ppl_order_gate={ppl_order} elapsed={out_meta['phase0_2_seconds']}s", flush=True)


def check_garble(text: str) -> bool:
    if not text or not text.strip():
        return True
    if "\ufffd" in text or "NaN" in text[:100]:
        return True
    if re.search(r"(.)\1{40,}", text):
        return True
    return False


def _shutdown_vllm(llm):
    if llm is not None:
        try:
            ec = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
            if ec is not None and hasattr(ec, "shutdown"):
                ec.shutdown()
        except Exception:
            pass
        try:
            del llm
        except Exception:
            pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def init_vllm_engine(model_dir: str, max_model_len: int = 4096, gpu_util: float = 0.90):
    """Initialize vLLM 0.26.0 on sm_75 using attention_config fallback and clean EngineCore shutdown."""
    from vllm import LLM, SamplingParams

    attempts = [
        ("auto", None, True),
        ("TRITON_ATTN", "TRITON_ATTN", True),
        ("TRITON_ATTN_NOPC", "TRITON_ATTN", False),
        ("FLEX_ATTENTION", "FLEX_ATTENTION", False),
    ]
    errors = []
    for label, backend, use_pc in attempts:
        llm = None
        t0 = time.monotonic()
        try:
            kwargs = dict(
                model=model_dir,
                dtype="float16",
                enforce_eager=True,
                gpu_memory_utilization=gpu_util,
                max_model_len=max_model_len,
                max_num_seqs=16,
                enable_prefix_caching=use_pc,
                trust_remote_code=False,
            )
            if backend is not None:
                kwargs["attention_config"] = {"backend": backend}
            llm = LLM(**kwargs)
            sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=16, seed=42)
            out = llm.generate(["Hello, 2 + 2 ="], sp, use_tqdm=False)
            assert len(out) == 1 and len(out[0].outputs[0].token_ids) > 0
            return llm, label, round(time.monotonic() - t0, 2), errors
        except Exception as exc:
            tb = traceback.format_exc()[-1200:]
            print(f"[vLLM smoke] backend={label} FAILED: {exc}\n{tb}", flush=True)
            errors.append(dict(backend=label, error=str(exc), tail_tb=tb))
            _shutdown_vllm(llm)
            llm = None
    return None, None, 0.0, errors


def _format_chat_prompt(tok, content: str, enable_thinking: bool = True) -> str:
    msgs = [{"role": "user", "content": content}]
    tpl = getattr(tok, "chat_template", None)
    if tpl:
        tpl_str = tpl if isinstance(tpl, str) else str(tpl)
        if "enable_thinking" in tpl_str:
            try:
                return tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                pass
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def run_smoke_vllm(args):
    """Isolated single-GPU vllm==0.26.0 smoke test on saved /tmp/ckpt_gptq3 FP16 checkpoint."""
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    ckpt_dir = Path(args.ckpt_dir)
    assert ckpt_dir.exists(), f"Missing GPTQ-3 checkpoint at {ckpt_dir}"
    tok = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)

    llm, backend_used, load_sec, init_errors = init_vllm_engine(
        str(ckpt_dir), max_model_len=4096, gpu_util=0.90
    )
    if llm is None:
        smoke_meta = dict(passed=False, backend_used=None, init_errors=init_errors)
        audit_p = Path(args.audit_json)
        if audit_p.exists():
            audit = json.loads(audit_p.read_text(encoding="utf8"))
            audit["vllm_smoke_test"] = smoke_meta
            audit_p.write_text(json.dumps(audit, indent=2), encoding="utf8")
        raise RuntimeError(f"vLLM smoke test failed to initialize: {init_errors}")

    raw_prompts = [
        "Solve step by step and put your final answer in \\boxed{}: What is the sum of all positive divisors of 36?",
        "Solve step by step and put your final answer in \\boxed{}: If 3x - 7 = 14, what is 2x + 5?",
        "Question: Which law states that the entropy of an isolated system never decreases? (A) Zeroth (B) First (C) Second (D) Third. State Final Answer: (X).",
        "Question: In Euclidean geometry, what is the sum of interior angles of a pentagon in degrees? (A) 360 (B) 450 (C) 540 (D) 720. State Final Answer: (X).",
        "Explain briefly in two sentences why binary search runs in O(log n) time.",
        "Solve step by step and put your final answer in \\boxed{}: How many distinct 3-digit positive integers have all distinct digits chosen from {1, 2, 3, 4}?",
    ]
    formatted = [
        _format_chat_prompt(tok, p, enable_thinking=True)
        for p in raw_prompts
    ]
    params = [
        SamplingParams(
            n=1,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            max_tokens=256,
            seed=SEED + idx,
            skip_special_tokens=True,
        )
        for idx in range(len(formatted))
    ]

    t_gen = time.monotonic()
    outputs = llm.generate(formatted, params, use_tqdm=False)
    gen_sec = round(time.monotonic() - t_gen, 2)

    samples = []
    n_nonempty = 0
    n_garble = 0
    total_new_tokens = 0
    for idx, req_out in enumerate(outputs):
        comp = req_out.outputs[0]
        txt = comp.text
        ntok = len(comp.token_ids)
        total_new_tokens += ntok
        garble = check_garble(txt)
        if ntok > 0 and txt.strip():
            n_nonempty += 1
        if garble:
            n_garble += 1
        samples.append(
            dict(
                idx=idx,
                new_tokens=ntok,
                finish_reason=comp.finish_reason,
                garble=garble,
                preview=txt[:200],
            )
        )

    _shutdown_vllm(llm)
    passed = (n_nonempty == len(formatted)) and (n_garble == 0)
    smoke_meta = dict(
        passed=passed,
        backend_used=backend_used,
        load_seconds=load_sec,
        gen_seconds=gen_sec,
        n_prompts=len(formatted),
        n_nonempty=n_nonempty,
        n_garble=n_garble,
        total_new_tokens=total_new_tokens,
        tok_per_sec=round(total_new_tokens / max(gen_sec, 1e-6), 2),
        samples=samples,
        init_errors=init_errors,
    )

    audit_p = Path(args.audit_json)
    audit = json.loads(audit_p.read_text(encoding="utf8"))
    audit["vllm_smoke_test"] = smoke_meta
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(f"[vLLM smoke COMPLETE] passed={passed} backend={backend_used} tok/s={smoke_meta['tok_per_sec']}", flush=True)
    if not passed:
        raise RuntimeError(f"vLLM smoke test failed validation: {smoke_meta}")


def install_vllm():
    """Torch-free parent installer for vllm==0.26.0 matching Kaggle torch==2.11.0 & transformers==5.20.2."""
    t0 = time.monotonic()
    print("=== STEP 0b GPTQ PHASE 0: INSTALLING vllm==0.26.0 (cu130) ===", flush=True)
    pre_chk = subprocess.run(
        [sys.executable, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)"],
        capture_output=True,
        text=True,
    )
    pre_ver = pre_chk.stdout.strip() if pre_chk.returncode == 0 else f"err:{pre_chk.stderr.strip()}"
    print(f"[install pre-check] {pre_ver}", flush=True)

    uv_bin = shutil.which("uv")
    pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
    pip_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--prefer-binary",
        "--extra-index-url",
        "https://wheels.vllm.ai/0.26.0/cu130",
        "--extra-index-url",
        "https://download.pytorch.org/whl/cu130",
        *pins,
    ]

    used_uv = False
    res = None
    if uv_bin:
        uv_cmd = [
            uv_bin,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-cache",
            "--torch-backend=cu130",
            "--extra-index-url",
            "https://wheels.vllm.ai/0.26.0/cu130",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cu130",
            *pins,
        ]
        try:
            res = subprocess.run(uv_cmd, capture_output=True, text=True, timeout=600)
            used_uv = res.returncode == 0
        except subprocess.TimeoutExpired as exc:
            print(f"[install] uv timed out after 600s: {exc}; falling back to pip", flush=True)
            res = None

        if res is None or res.returncode != 0:
            if res is not None:
                print(f"[install] uv rc={res.returncode}; tail:\n{res.stderr[-1000:]}", flush=True)
            print("[install] Falling back to pip...", flush=True)
            res = subprocess.run(pip_cmd, capture_output=True, text=True, timeout=600)
            used_uv = False
    else:
        res = subprocess.run(pip_cmd, capture_output=True, text=True, timeout=600)

    dt = round(time.monotonic() - t0, 2)
    print(f"[install] rc={res.returncode} used_uv={used_uv} elapsed={dt}s", flush=True)
    if res.returncode != 0:
        print("[install STDOUT tail]\n" + res.stdout[-2000:], flush=True)
        print("[install STDERR tail]\n" + res.stderr[-2000:], flush=True)
        raise RuntimeError(f"vllm install failed rc={res.returncode}")

    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, vllm, transformers; assert vllm.__version__ == '0.26.0'; "
            "print(torch.__version__, torch.cuda.device_count(), vllm.__version__, transformers.__version__)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_line = chk.stdout.strip()
    print(f"[install verified] {ver_line}", flush=True)
    return dict(seconds=dt, used_uv=used_uv, pre_versions=pre_ver, versions=ver_line)


def run_orchestrator():
    """Torch-free parent orchestrator when running as packed kernel main.py."""
    t0 = time.monotonic()
    deadline = t0 + WALL_CAP_SECONDS
    work_dir = Path("/kaggle/working/step0b_gptq")
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("/tmp/ckpt_gptq3")

    raw_bundle = zlib.decompress(base64.b64decode(BUNDLE_B64))
    assert digest(raw_bundle) == BUNDLE_HASH, "Bundle hash mismatch!"
    bundle_path = Path("/tmp/step0_bundle.json")
    bundle_path.write_bytes(raw_bundle)

    fast_gptq_raw = zlib.decompress(base64.b64decode(FAST_GPTQ_PY_B64))
    assert digest(fast_gptq_raw) == FAST_GPTQ_HASH, "Worker script hash mismatch!"
    worker_path = Path("/tmp/step0b_fast_gptq.py")
    worker_path.write_bytes(fast_gptq_raw)

    install_info = install_vllm()

    try:
        quant_cmd = [
            sys.executable,
            str(worker_path),
            "--mode",
            "quant",
            "--bundle",
            str(bundle_path),
            "--out-dir",
            str(work_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--deadline",
            str(deadline),
            "--skip-verified-baselines",
        ]
        print("=== STEP 0b GPTQ PHASE 1-2: RUNNING QUANT + BISECTION WORKER ===", flush=True)
        q_timeout = max(60, int(deadline - time.monotonic() - 120))
        subprocess.run(quant_cmd, check=True, timeout=q_timeout)

        smoke_env = dict(os.environ)
        smoke_env["CUDA_VISIBLE_DEVICES"] = "0"
        smoke_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        smoke_env["HF_HOME"] = "/tmp/hf_cache"
        smoke_cmd = [
            sys.executable,
            str(worker_path),
            "--mode",
            "smoke-vllm",
            "--ckpt-dir",
            str(ckpt_dir),
            "--audit-json",
            str(work_dir / "quant_audit.json"),
            "--deadline",
            str(deadline),
        ]
        print("=== STEP 0b GPTQ PHASE 3: RUNNING ISOLATED vLLM SMOKE TEST ===", flush=True)
        s_timeout = max(60, int(deadline - time.monotonic()))
        subprocess.run(smoke_cmd, env=smoke_env, check=True, timeout=s_timeout)
    finally:
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            print(f"[cleanup] Removed temporary checkpoint {ckpt_dir}", flush=True)

    audit_p = work_dir / "quant_audit.json"
    dist_p = work_dir / "mmlu_distractors.json"
    audit_obj = json.loads(audit_p.read_text(encoding="utf8"))
    audit_obj["vllm_install"] = install_info
    audit_p.write_text(json.dumps(audit_obj, indent=2), encoding="utf8")

    manifest = dict(
        protocol="PROTOCOL_V4.2.md (Step 0b Fast GPTQ + Bisection + vLLM Smoke)",
        model_id=MODEL_ID,
        revision=REVISION,
        bundle_hash=BUNDLE_HASH,
        code_hash=digest(Path(__file__).read_bytes()),
        quant_audit_hash=digest(audit_p.read_bytes()),
        mmlu_distractors_hash=digest(dist_p.read_bytes()),
        ckpt_deleted=not ckpt_dir.exists(),
        total_seconds=round(time.monotonic() - t0, 2),
    )
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("=== STEP 0b GPTQ MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orchestrator", "quant", "smoke-vllm"], default=None)
    ap.add_argument("--bundle", default="/tmp/step0_bundle.json")
    ap.add_argument("--out-dir", default="/kaggle/working/step0b_gptq")
    ap.add_argument("--ckpt-dir", default="/tmp/ckpt_gptq3")
    ap.add_argument("--audit-json", default="/kaggle/working/step0b_gptq/quant_audit.json")
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--skip-verified-baselines", action="store_true")
    args = ap.parse_args()

    mode = args.mode
    if mode is None:
        mode = "orchestrator" if globals().get("PACKED_MAIN", False) else "quant"

    if mode == "orchestrator":
        run_orchestrator()
    elif mode == "quant":
        run_quant(args)
    elif mode == "smoke-vllm":
        run_smoke_vllm(args)


if __name__ == "__main__":
    main()
