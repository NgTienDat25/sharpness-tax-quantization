"""Single-GPU (`--tp 1`, `cuda:0`) Stage 0/1 Quantization, Ref-Cache, & KL Orchestrator.

Strictly CPU-importable: zero top-level `torch`, `transformers`, `vllm`,
`accelerate`, or `huggingface_hub` imports.

Never shells out to `step0b_fast_gptq.py --mode quant` or
`thinkcal_mitigation_runner.py --mode quant-build` (both assume >=2 GPUs and
legacy 4B defaults). Instead composes their pure-PyTorch primitives with
`ptq_sota.py`, `kv_quant_eval.py`, and `dual_subspace_surgical_ptq.py` for
1x H100/A100-80GB `Qwen/Qwen3-14B` execution.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a100_scaleup.variant_registry import (
    DEFAULT_EXCLUDED_CAL_IDS,
    VARIANT_REGISTRY,
)

PROJ_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
SEED = 20261123


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_radflip3_alpha_star(audit_data: dict[str, Any]) -> float:
    """Extract RadFlip-3 alpha* safely from quant_audit.json.

    Prefers `radflip3_summary["alpha_star"]` (fixing legacy Bug 4
    `radflip3_bisection` KeyError), with fallbacks to
    `quant_results["RadFlip3_alpha_star"]["alpha_star"]` and legacy
    `radflip3_bisection["alpha_star"]`.
    """
    candidates = [
        (audit_data.get("radflip3_summary") or {}).get("alpha_star"),
        ((audit_data.get("quant_results") or {}).get("RadFlip3_alpha_star") or {}).get("alpha_star"),
        (audit_data.get("radflip3_bisection") or {}).get("alpha_star"),
    ]
    for val in candidates:
        if val is not None:
            fval = float(val)
            if math.isfinite(fval):
                return fval
    raise KeyError(
        "Could not find finite 'alpha_star' in radflip3_summary, "
        "quant_results['RadFlip3_alpha_star'], or radflip3_bisection"
    )


def build_radflip3_audit_payload(
    *,
    alpha_star: float,
    rad_seed: int,
    mean_rel_frob: float,
    bisection_bracket_saturated: bool,
    target_c4_kl: float,
    evaluated_points: list[dict[str, Any]],
    bisection_history: list[dict[str, Any]],
    rad_star_stats: dict[str, Any],
    rad_star_wiki: dict[str, Any],
    rad_star_c4: dict[str, Any],
    rad_star_think: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical RadFlip3 audit schema compatible with downstream consumers."""
    summary = {
        "alpha_star": round(float(alpha_star), 6),
        "rad_seed": int(rad_seed),
        "mean_rel_frob": mean_rel_frob,
        "bisection_bracket_saturated": bool(bisection_bracket_saturated),
    }
    entry: dict[str, Any] = {
        "seed": int(rad_seed),
        "rad_seed": int(rad_seed),
        "alpha_star": round(float(alpha_star), 6),
        "mean_rel_frob": mean_rel_frob,
        "bisection_bracket_saturated": bool(bisection_bracket_saturated),
        "target_c4_kl": target_c4_kl,
        "evaluated_points": evaluated_points,
        "bisection_history": bisection_history,
        "stats": rad_star_stats,
        "wiki": rad_star_wiki,
        "c4": rad_star_c4,
    }
    if rad_star_think is not None:
        entry["think_kl_canary"] = rad_star_think
    return {"radflip3_summary": summary, "radflip3_entry": entry}


def build_ptq_sota_command(
    *,
    method: str,
    snap_dir: str | Path,
    out_ckpt: str | Path,
    out_dir: str | Path,
    ref_cache_dir: str | Path,
    cal_prompts_path: str | Path,
    model_id: str | None = None,
    revision: str | None = None,
    wiki_train: str | Path | None = None,
    wiki_test: str | Path | None = None,
    c4_val: str | Path | None = None,
    bos_parity: bool = True,
    batch_size: int = 4,
    eval_batch_size: int = 2,
    gsize: int = 128,
    eval_wiki: bool = True,
    tmp_dir: str | Path | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "ptq_sota.py"),
        "--method",
        str(method),
        "--model-dir",
        str(snap_dir),
        "--out-ckpt",
        str(out_ckpt),
        "--out-dir",
        str(out_dir),
        "--ref-cache-dir",
        str(ref_cache_dir),
        "--cal-prompts",
        str(cal_prompts_path),
        "--gsize",
        str(int(gsize)),
        "--batch-size",
        str(int(batch_size)),
        "--eval-batch-size",
        str(int(eval_batch_size)),
        "--bos-parity" if bos_parity else "--no-bos-parity",
    ]
    if model_id is not None:
        cmd.extend(["--model-id", str(model_id)])
    if revision is not None:
        cmd.extend(["--revision", str(revision)])
    if wiki_train is not None:
        cmd.extend(["--wiki-train", str(wiki_train)])
    if wiki_test is not None:
        cmd.extend(["--wiki-test", str(wiki_test)])
    if c4_val is not None:
        cmd.extend(["--c4-val", str(c4_val)])
    if eval_wiki:
        cmd.append("--eval-wiki")
    if tmp_dir is not None:
        cmd.extend(["--tmp-dir", str(tmp_dir)])
    return cmd


def build_dual_subspace_command(
    *,
    snap_dir: str | Path,
    cal_prompts_path: str | Path,
    ckpt_out: str | Path,
    audit_out: str | Path,
    ref_dir: str | Path,
    cal_jsonl: str | Path | None = None,
    bits: int = 3,
    gsize: int = 128,
    max_frac: float = 0.05,
    loc_mode: str = "taylor_kl",
    taylor_mode: str = "signed_slice",
    cot_score_beta: float = 0.10,
    loc_ablation_mode: str = "premise_ablation",
    loc_tail_len: int = 64,
    score_norm: str = "normalized",
    granularity: str = "head_group",
    bos_parity: bool = True,
    progressive_gptq: bool = True,
    dual_gamma: float = 0.50,
    dual_prefix_tail_len: int = 32,
    loc_max_seqlen: int = 1024,
    batch_size: int = 4,
    loc_n: int = 48,
    tmp_dir: str | Path | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "dual_subspace_surgical_ptq.py"),
        "--snap-dir",
        str(snap_dir),
        "--cal-prompts",
        str(cal_prompts_path),
        "--ckpt-out",
        str(ckpt_out),
        "--audit-out",
        str(audit_out),
        "--ref-dir",
        str(ref_dir),
        "--bits",
        str(int(bits)),
        "--gsize",
        str(int(gsize)),
        "--max-frac",
        str(float(max_frac)),
        "--loc-mode",
        str(loc_mode),
        "--taylor-mode",
        str(taylor_mode),
        "--cot-score-beta",
        str(float(cot_score_beta)),
        "--loc-ablation-mode",
        str(loc_ablation_mode),
        "--loc-tail-len",
        str(int(loc_tail_len)),
        "--score-norm",
        str(score_norm),
        "--granularity",
        str(granularity),
        "--batch-size",
        str(int(batch_size)),
        "--loc-n",
        str(int(loc_n)),
        "--bos-parity" if bos_parity else "--no-bos-parity",
        "--progressive-gptq" if progressive_gptq else "--no-progressive-gptq",
        "--dual-gamma",
        str(float(dual_gamma)),
        "--dual-prefix-tail-len",
        str(int(dual_prefix_tail_len)),
        "--loc-max-seqlen",
        str(int(loc_max_seqlen)),
    ]
    if cal_jsonl is not None:
        cmd.extend(["--cal-jsonl", str(cal_jsonl)])
    if tmp_dir is not None:
        cmd.extend(["--tmp-dir", str(tmp_dir)])
    return cmd


def _run_cmd(cmd: list[str], env: dict[str, str] | None = None):
    print("[STAGE1-CMD]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def ensure_hf_snapshot(model_id: str, revision: str = "main") -> Path:
    """Resolve local directory or download HF snapshot once."""
    cand = Path(model_id)
    if cand.exists() and (cand / "config.json").exists():
        return cand
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        model_id,
        revision=revision,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "merges.txt",
            "vocab.json",
            "*.jinja",
            "*.model",
            "tokenizer*",
        ],
    )
    return Path(snap)


def _get_submod(root, dotted: str):
    mod = root
    for attr in dotted.split("."):
        mod = getattr(mod, attr)
    return mod


def _restore_all_layers_from_safetensors(model_cand, snap_dir: Path):
    """Restore every linear projection weight in model_cand from snap_dir safetensors."""
    import dual_subspace_surgical_ptq as ds_ptq

    n_layers = len(model_cand.model.layers)
    selections = {(li, pn) for li in range(n_layers) for pn in PROJ_NAMES}
    ds_ptq._restore_from_safetensors(model_cand, snap_dir, selections, granularity="projection")


def _apply_radflip_from_deltas_and_safetensors(
    model_cand,
    snap_dir: Path,
    rad1_deltas: dict[tuple[int, str], Any] | Path,
    alpha: float,
):
    """Set model_cand weights to W_0 + alpha * E_rad(1) using disk safetensors for W_0."""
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
        raise FileNotFoundError(f"Safetensors not found in {snap_dir}")

    n_layers = len(model_cand.model.layers)
    deltas_is_dir = isinstance(rad1_deltas, Path)
    layer_cache: dict[int, dict[str, Any]] = {}

    def _get_delta(li: int, pname: str):
        if deltas_is_dir:
            if li not in layer_cache:
                layer_cache.clear()
                layer_cache[li] = torch.load(rad1_deltas / f"rad1_L{li:03d}.pt", weights_only=True)
            return layer_cache[li][pname]
        return rad1_deltas[(li, pname)]

    by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for li in range(n_layers):
        for pname in PROJ_NAMES:
            tkey = f"model.layers.{li}.{pname}.weight"
            sp = str(_shard_for(tkey))
            by_shard.setdefault(sp, []).append((li, pname, tkey))

    a = float(alpha)
    with torch.no_grad():
        for shard_path, entries in by_shard.items():
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for li, pname, tkey in entries:
                    w0 = f.get_tensor(tkey).float()
                    m = _get_submod(model_cand.model.layers[li], pname)
                    dev = m.weight.device
                    e_rad1 = _get_delta(li, pname).to(dev).float()
                    w_new = (w0.to(dev) + a * e_rad1).to(m.weight.dtype)
                    m.weight.data.copy_(w_new)
                    del w0, e_rad1, w_new


def _spill_rad1_deltas_to_disk(rad1_deltas: dict[tuple[int, str], Any], spill_dir: Path, n_layers: int) -> Path:
    import torch

    spill_dir.mkdir(parents=True, exist_ok=True)
    for li in range(n_layers):
        layer_d = {pname: rad1_deltas.pop((li, pname)) for pname in PROJ_NAMES if (li, pname) in rad1_deltas}
        torch.save(layer_d, spill_dir / f"rad1_L{li:03d}.pt")
        del layer_d
    return spill_dir


def build_stage0_chunks_and_ref_cache(
    *,
    snap_dir: Path,
    cal_prompts_path: Path,
    out_root: Path,
    model_id: str | None = None,
    revision: str | None = None,
    bos_parity: bool = True,
    eval_batch_size: int = 2,
    n_cal_chunks: int = 128,
    cal_seqlen: int = 2048,
    n_eval_chunks: int = 64,
    eval_seqlen: int = 512,
    build_dual_subspace_cache: bool = True,
    resume: bool = False,
) -> dict[str, Any]:
    """Build BOS-parity calibration/eval chunks and cache FP16 reference log-probs once on cuda:0."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import dual_subspace_surgical_ptq as ds_ptq
    import ptq_sota

    tmp_data = out_root / "tmp_stage0"
    tmp_data.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    bos_applied, bos_id = ptq_sota.detect_chat_template_bos(tok)
    eff_bos = bool(bos_parity and bos_applied and bos_id is not None)

    wiki_train_p = ptq_sota._download_file(ptq_sota.WIKI_TRAIN_URL, tmp_data / "wiki_train.parquet")
    wiki_test_p = ptq_sota._download_file(ptq_sota.WIKI_TEST_URL, tmp_data / "wiki_test.parquet")
    c4_val_p = ptq_sota._download_file(ptq_sota.C4_VAL_URL, tmp_data / "c4_val.json.gz")

    wiki_train_texts = ptq_sota._read_parquet_texts(wiki_train_p)
    wiki_test_texts = ptq_sota._read_parquet_texts(wiki_test_p)

    calib_wiki = torch.tensor(
        ptq_sota._build_token_chunks_from_texts(
            tok,
            wiki_train_texts,
            n_chunks=n_cal_chunks,
            seq_len=cal_seqlen,
            bos_token_id=bos_id,
            bos_parity=eff_bos,
        ),
        dtype=torch.long,
    )
    wiki_eval = torch.tensor(
        ptq_sota._build_token_chunks_from_texts(
            tok,
            wiki_test_texts,
            n_chunks=n_eval_chunks,
            seq_len=eval_seqlen,
            bos_token_id=bos_id,
            bos_parity=eff_bos,
        ),
        dtype=torch.long,
    )
    c4_eval = ptq_sota.build_c4_chunks_with_bos_parity(
        tok,
        c4_val_p,
        n_chunks=n_eval_chunks,
        seqlen=eval_seqlen,
        bos_token_id=bos_id,
        bos_parity=eff_bos,
        as_tensor=True,
    )
    think_eval = ptq_sota._load_think_canary_chunks(
        tok,
        cal_prompts_path,
        n_chunks=n_eval_chunks,
        seqlen=eval_seqlen,
        bos_id=bos_id,
        bos_parity=eff_bos,
    )

    chunks_dir = out_root / "ref_cache" / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    torch.save(calib_wiki, chunks_dir / "calib_wiki.pt")
    torch.save(wiki_eval, chunks_dir / "wiki_eval.pt")
    torch.save(c4_eval, chunks_dir / "c4_eval.pt")
    if think_eval is not None:
        torch.save(think_eval, chunks_dir / "think_eval.pt")

    ptq_ref_root = out_root / "ref_cache" / "ptq_sota"
    ds_ref_root = out_root / "ref_cache" / "dual_subspace"
    c4_ref_dir = ptq_ref_root / "c4"
    wiki_ref_dir = ptq_ref_root / "wiki"
    think_ref_dir = ptq_ref_root / "think_canary"

    eff_model_id = str(model_id) if model_id is not None else str(getattr(ptq_sota, "MODEL_ID", "Qwen/Qwen3-4B"))
    eff_revision = str(revision) if revision is not None else str(getattr(ptq_sota, "REVISION", "main"))

    def _ptq_key(chunks_tensor) -> dict[str, Any]:
        return {
            "model_id": eff_model_id,
            "model_dir": str(snap_dir),
            "revision": eff_revision,
            "n_chunks": int(chunks_tensor.shape[0]),
            "seqlen": int(chunks_tensor.shape[1]),
            "batch_size": int(eval_batch_size),
            "eff_bos_parity": bool(eff_bos),
            "bos_id": bos_id,
        }

    def _n_batches(chunks_tensor, bs: int) -> int:
        return (int(chunks_tensor.shape[0]) + int(bs) - 1) // int(bs)

    c4_key = _ptq_key(c4_eval)
    wiki_key = _ptq_key(wiki_eval)
    think_key = _ptq_key(think_eval) if think_eval is not None else None

    ptq_cached = (
        resume
        and ptq_sota._ref_cache_is_valid(c4_ref_dir, c4_key, _n_batches(c4_eval, eval_batch_size))
        and ptq_sota._ref_cache_is_valid(wiki_ref_dir, wiki_key, _n_batches(wiki_eval, eval_batch_size))
        and (
            think_eval is None
            or ptq_sota._ref_cache_is_valid(think_ref_dir, think_key, _n_batches(think_eval, eval_batch_size))
        )
    )

    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", snap_dir.name)
    model_tag = f"{safe_tag}_{ds_ptq.digest_bytes(str(snap_dir.resolve()).encode('utf8'))[:8]}"
    ds_bs = 2
    c4_n, c4_s = int(c4_eval.shape[0]), int(c4_eval.shape[1])
    ds_cache_ns = f"{model_tag}_bos{int(bool(eff_bos))}_n{c4_n}_s{c4_s}_bs{ds_bs}"
    ds_cache_dir = ds_ref_root / ds_cache_ns

    ds_cached = (
        not build_dual_subspace_cache
        or (
            resume
            and ds_ptq._ref_cache_is_valid(
                ds_cache_dir,
                "c4",
                ds_bs,
                c4_n,
                c4_s,
                model_tag=model_tag,
                bos_parity=eff_bos,
            )
            and (
                think_eval is None
                or ds_ptq._ref_cache_is_valid(
                    ds_cache_dir,
                    "canary",
                    ds_bs,
                    int(think_eval.shape[0]),
                    int(think_eval.shape[1]),
                    model_tag=model_tag,
                    bos_parity=eff_bos,
                )
            )
        )
    )

    fp16_summary: dict[str, Any] = {}
    if not (ptq_cached and ds_cached):
        model_ref = AutoModelForCausalLM.from_pretrained(
            str(snap_dir),
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map={"": 0},
        ).eval()

        if not ptq_cached:
            fp16_summary["c4"] = ptq_sota.cache_ref_logprobs(
                model_ref,
                c4_eval,
                c4_ref_dir,
                batch_size=eval_batch_size,
                dev="cuda:0",
                cache_key=c4_key,
            )
            fp16_summary["wiki"] = ptq_sota.cache_ref_logprobs(
                model_ref,
                wiki_eval,
                wiki_ref_dir,
                batch_size=eval_batch_size,
                dev="cuda:0",
                cache_key=wiki_key,
            )
            if think_eval is not None:
                fp16_summary["think_kl_canary"] = ptq_sota.cache_ref_logprobs(
                    model_ref,
                    think_eval,
                    think_ref_dir,
                    batch_size=eval_batch_size,
                    dev="cuda:0",
                    cache_key=think_key,
                )
        if build_dual_subspace_cache and not ds_cached:
            ds_ptq.cache_ref_logprobs(
                model_ref,
                c4_eval,
                ds_cache_dir,
                split_name="c4",
                batch_size=ds_bs,
                model_tag=model_tag,
                bos_parity=eff_bos,
            )
            if think_eval is not None:
                ds_ptq.cache_ref_logprobs(
                    model_ref,
                    think_eval,
                    ds_cache_dir,
                    split_name="canary",
                    batch_size=ds_bs,
                    model_tag=model_tag,
                    bos_parity=eff_bos,
                )

        del model_ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not fp16_summary:
        for name, cdir in (("c4", c4_ref_dir), ("wiki", wiki_ref_dir), ("think_kl_canary", think_ref_dir)):
            mp = cdir / "meta.json"
            if mp.exists():
                fp16_summary[name] = json.loads(mp.read_text(encoding="utf8"))

    return {
        "snap_dir": str(snap_dir),
        "model_id": eff_model_id,
        "revision": eff_revision,
        "bos_parity_requested": bool(bos_parity),
        "bos_parity_effective": eff_bos,
        "bos_token_id": bos_id,
        "ptq_ref_root": str(ptq_ref_root),
        "ds_ref_root": str(ds_ref_root),
        "ds_ref_ns_dir": str(ds_cache_dir),
        "chunks_dir": str(chunks_dir),
        "wiki_train_path": str(wiki_train_p),
        "wiki_test_path": str(wiki_test_p),
        "c4_val_path": str(c4_val_p),
        "fp16_ref_summary": fp16_summary,
    }


def _format_cal_item_prompt(it: dict[str, Any], ds_ptq_mod) -> str:
    if it.get("prompt"):
        return str(it["prompt"])
    grp = it.get("group", "")
    if grp == "cal_mmlu" or ("question" in it and "options" in it):
        return ds_ptq_mod.format_unlabeled_mmlu_prompt(it)
    if grp == "cal_math" or "problem" in it:
        return ds_ptq_mod.format_unlabeled_math_prompt(it)
    raise KeyError(
        f"Calibration item {it.get('id')!r} missing 'prompt', 'question'/'options', and 'problem'"
    )


def run_single_gpu_calgen(
    *,
    snap_dir: Path,
    cal_prompts_path: Path,
    bundle_path: Path,
    out_jsonl: Path,
    tp: int = 1,
    gpu_util: float = 0.90,
    max_model_len: int = 8192,
    resume: bool = False,
) -> dict[str, Any]:
    """Generate unlabeled CoT calibration traces on 1x GPU via vLLM with strict zero-leakage."""
    import dual_subspace_surgical_ptq as ds_ptq

    bundle = json.loads(bundle_path.read_text(encoding="utf8"))
    eval_ids = {str(x["id"]) for x in bundle.get("axis_a_items", [])} | {
        str(x["id"]) for x in bundle.get("axis_b_items", [])
    }
    cal_items = ds_ptq.load_unlabeled_cal_prompts(
        cal_prompts_path,
        include_mmlu=True,
        include_math=True,
        exclude_pilot_stem_overlaps=True,
        forbidden_ids=eval_ids,
    )
    ds_ptq.verify_zero_leakage(sources=[str(cal_prompts_path)], items=cal_items, forbidden_ids=eval_ids)

    if resume and out_jsonl.exists():
        lines = [l for l in out_jsonl.read_text(encoding="utf8").splitlines() if l.strip()]
        if len(lines) >= len(cal_items):
            recs = [json.loads(l) for l in lines]
            schema_ok = all(
                isinstance(r, dict)
                and r.get("group") in ("cal_math", "cal_mmlu")
                and bool(r.get("full_text"))
                for r in recs
            )
            if schema_ok:
                ds_ptq.verify_zero_leakage(items=recs, forbidden_ids=eval_ids)
                return {"out_jsonl": str(out_jsonl), "count": len(recs), "resumed": True}

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    llm = LLM(
        model=str(snap_dir),
        dtype="float16",
        tensor_parallel_size=int(tp),
        gpu_memory_utilization=float(gpu_util),
        max_model_len=int(max_model_len),
        max_num_seqs=16,
        enforce_eager=True,
        trust_remote_code=False,
        attention_config={"backend": "TRITON_ATTN"},
    )
    prompt_rows: list[tuple[dict[str, Any], str, str]] = []
    prompts: list[str] = []
    has_eth_arg = "enable_thinking" in (getattr(tok, "chat_template", "") or "")
    for it in cal_items:
        raw_p = _format_cal_item_prompt(it, ds_ptq)
        if has_eth_arg:
            chat_p = tok.apply_chat_template(
                [{"role": "user", "content": raw_p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            chat_p = tok.apply_chat_template(
                [{"role": "user", "content": raw_p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_rows.append((it, raw_p, chat_p))
        prompts.append(chat_p)

    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=2048, seed=SEED)
    outputs = llm.generate(prompts, sp, use_tqdm=False)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    eos = getattr(tok, "eos_token", None) or ""
    out_recs = []
    with out_jsonl.open("w", encoding="utf8") as fout:
        for (it, raw_p, chat_p), req_out in zip(prompt_rows, outputs):
            txt = req_out.outputs[0].text
            rec = {
                "id": it["id"],
                "group": it["group"],
                "prompt": raw_p,
                "response": txt,
                "full_text": f"{chat_p}{txt}{eos}",
            }
            ds_ptq.verify_zero_leakage(items=[rec], forbidden_ids=eval_ids)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_recs.append(rec)

    del llm
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"out_jsonl": str(out_jsonl), "count": len(out_recs), "resumed": False}


def _eval_cand_kl_suite(model_cand, stage0_info: dict[str, Any], eval_batch_size: int = 2) -> dict[str, Any]:
    import torch
    import ptq_sota

    cdir = Path(stage0_info["chunks_dir"])
    ptq_ref_root = Path(stage0_info["ptq_ref_root"])
    c4_eval = torch.load(cdir / "c4_eval.pt", weights_only=True)
    wiki_eval = torch.load(cdir / "wiki_eval.pt", weights_only=True)
    think_p = cdir / "think_eval.pt"
    think_eval = torch.load(think_p, weights_only=True) if think_p.exists() else None

    model_cand.to("cuda:0")
    model_cand.eval()
    res = {
        "c4": ptq_sota.eval_ppl_and_kl(
            model_cand, None, c4_eval, batch_size=eval_batch_size, ref_cache_dir=ptq_ref_root / "c4", cand_dev="cuda:0"
        ),
        "wiki": ptq_sota.eval_ppl_and_kl(
            model_cand, None, wiki_eval, batch_size=eval_batch_size, ref_cache_dir=ptq_ref_root / "wiki", cand_dev="cuda:0"
        ),
    }
    if think_eval is not None:
        res["think_kl_canary"] = ptq_sota.eval_ppl_and_kl(
            model_cand,
            None,
            think_eval,
            batch_size=eval_batch_size,
            ref_cache_dir=ptq_ref_root / "think_canary",
            cand_dev="cuda:0",
        )
    model_cand.to("cpu")
    torch.cuda.empty_cache()
    return res


def eval_kv_end_to_end_kl_against_fp16(
    *,
    model_dir: Path,
    kv_quant: str,
    stage0_info: dict[str, Any],
    group_size: int = 128,
    fp8_scale_mode: str = "none",
    eval_batch_size: int = 2,
) -> dict[str, Any]:
    """Compute exact end-to-end KL(P_FP16 || P_{W+KV}) against shared FP16 ref_cache.

    Avoids `kv_quant_eval.py:1262` `model_dir`-keyed reference mismatch when
    evaluating a quantized weight checkpoint (`W4_KV_*`).
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    import kv_quant_eval

    cdir = Path(stage0_info["chunks_dir"])
    ptq_ref_root = Path(stage0_info["ptq_ref_root"])
    splits = {
        "c4": (torch.load(cdir / "c4_eval.pt", weights_only=True), ptq_ref_root / "c4"),
    }
    think_p = cdir / "think_eval.pt"
    if think_p.exists():
        splits["think_kl_canary"] = (
            torch.load(think_p, weights_only=True),
            ptq_ref_root / "think_canary",
        )

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0},
    ).eval()

    out: dict[str, Any] = {"kv_quant": kv_quant, "model_dir": str(model_dir), "ref_source": "shared_fp16_cache"}
    with torch.inference_mode():
        for sname, (chunks_cpu, rdir) in splits.items():
            n = int(chunks_cpu.shape[0])
            tot_nll, tot_kl, tot_tok, nan_b = 0.0, 0.0, 0, 0
            for b_idx, i in enumerate(range(0, n, eval_batch_size)):
                x = chunks_cpu[i : i + eval_batch_size]
                cache = kv_quant_eval.make_quantized_dynamic_cache(
                    kv_quant=kv_quant, group_size=group_size, fp8_scale_mode=fp8_scale_mode, config=model.config
                )
                logits_q = model(input_ids=x.to("cuda:0"), past_key_values=cache, use_cache=True).logits[:, :-1, :].float()
                del cache
                if not torch.isfinite(logits_q).all():
                    nan_b += 1
                lp_q = F.log_softmax(logits_q, dim=-1)
                del logits_q
                targets = x[:, 1:].to("cuda:0")
                tot_nll += F.nll_loss(lp_q.reshape(-1, lp_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
                tot_tok += int(targets.numel())
                lp_0 = torch.load(rdir / f"batch_{b_idx:04d}.pt", weights_only=True).to("cuda:0").float()
                tot_kl += F.kl_div(lp_q, lp_0, log_target=True, reduction="sum").item()
                del lp_q, lp_0
            ppl = math.exp(min(tot_nll / max(tot_tok, 1), 20.0))
            kl = tot_kl / max(tot_tok, 1)
            out[sname] = {
                "ppl": round(ppl, 4),
                "kl_nats": round(kl, 6),
                "tokens": tot_tok,
                "nan_batches": nan_b,
            }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _save_ckpt_clean(model_cand, tok, snap_dir: Path, out_ckpt: Path, emb_hash_orig: str):
    import ptq_sota

    ptq_sota._save_fake_quant_checkpoint(model_cand, tok, snap_dir, out_ckpt, emb_hash_orig)


def run_radflip3_bisection_single_gpu(
    *,
    model_cand,
    snap_dir: Path,
    stage0_info: dict[str, Any],
    rad1_deltas: dict[tuple[int, str], Any] | Path,
    rad1_proj_stats: list[dict[str, Any]],
    gptq3_c4: dict[str, Any],
    eval_batch_size: int = 2,
    rad_seed: int = SEED,
    deadline_ts: float | None = None,
) -> dict[str, Any]:
    """5-step C4-KL bisection for RadFlip-3(alpha*) on single GPU against shared FP16 ref cache."""
    import torch
    import ptq_sota
    import step0b_fast_gptq

    cdir = Path(stage0_info["chunks_dir"])
    ptq_ref_root = Path(stage0_info["ptq_ref_root"])
    c4_eval = torch.load(cdir / "c4_eval.pt", weights_only=True)
    fp16_c4 = stage0_info["fp16_ref_summary"]["c4"]
    target_kl = float(gptq3_c4["kl_nats"])

    # Evaluate alpha = 1.0
    _apply_radflip_from_deltas_and_safetensors(model_cand, snap_dir, rad1_deltas, alpha=1.0)
    model_cand.to("cuda:0")
    rad1_c4 = ptq_sota.eval_ppl_and_kl(
        model_cand, None, c4_eval, batch_size=eval_batch_size, ref_cache_dir=ptq_ref_root / "c4", cand_dev="cuda:0"
    )
    model_cand.to("cpu")
    torch.cuda.empty_cache()

    evaluated_points = [
        {"step": 0, "alpha": 0.0, "c4_kl": fp16_c4["kl_nats"], "c4_ppl": fp16_c4["ppl"], "nan_batches": fp16_c4["nan_batches"]},
        {"step": 0, "alpha": 1.0, "c4_kl": rad1_c4["kl_nats"], "c4_ppl": rad1_c4["ppl"], "nan_batches": rad1_c4["nan_batches"]},
    ]
    bisection_history = []
    if rad1_c4["kl_nats"] <= target_kl:
        saturated = True
        alpha_star = 1.0
    else:
        saturated = False
        lo, hi = 0.0, 1.0
        for step in range(1, 6):
            if deadline_ts and time.monotonic() > deadline_ts:
                raise TimeoutError(f"Deadline hit during RadFlip3 bisection step {step}")
            mid = 0.5 * (lo + hi)
            _apply_radflip_from_deltas_and_safetensors(model_cand, snap_dir, rad1_deltas, alpha=mid)
            model_cand.to("cuda:0")
            c4_res = ptq_sota.eval_ppl_and_kl(
                model_cand, None, c4_eval, batch_size=eval_batch_size, ref_cache_dir=ptq_ref_root / "c4", cand_dev="cuda:0"
            )
            model_cand.to("cpu")
            torch.cuda.empty_cache()
            pt = {
                "step": step,
                "alpha": round(mid, 6),
                "c4_kl": c4_res["kl_nats"],
                "c4_ppl": c4_res["ppl"],
                "nan_batches": c4_res["nan_batches"],
            }
            bisection_history.append(pt)
            evaluated_points.append(dict(pt))
            if c4_res["kl_nats"] < target_kl:
                lo = mid
            else:
                hi = mid
        valid_pts = [p for p in evaluated_points if p["nan_batches"] == 0]
        best_pt = min(valid_pts, key=lambda p: (abs(p["c4_kl"] - target_kl), p["step"]))
        alpha_star = float(best_pt["alpha"])

    _apply_radflip_from_deltas_and_safetensors(model_cand, snap_dir, rad1_deltas, alpha=alpha_star)
    kl_suite = _eval_cand_kl_suite(model_cand, stage0_info, eval_batch_size=eval_batch_size)
    rad_star_stats = step0b_fast_gptq._scale_radflip_stats(rad1_proj_stats, alpha=alpha_star)
    return build_radflip3_audit_payload(
        alpha_star=alpha_star,
        rad_seed=rad_seed,
        mean_rel_frob=rad_star_stats["mean_rel_frob"],
        bisection_bracket_saturated=saturated,
        target_c4_kl=target_kl,
        evaluated_points=evaluated_points,
        bisection_history=bisection_history,
        rad_star_stats=rad_star_stats,
        rad_star_wiki=kl_suite["wiki"],
        rad_star_c4=kl_suite["c4"],
        rad_star_think=kl_suite.get("think_kl_canary"),
    )


def _load_cot_chunks_from_cal_traces(tok, cal_traces_jsonl: Path, n_chunks: int = 64, seqlen: int = 2048, bos_id=None, bos_parity: bool = True):
    import torch
    import ptq_sota

    texts = []
    for line in cal_traces_jsonl.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        txt = rec.get("full_text") or f"{rec.get('prompt', '')}\n{rec.get('response', '')}".strip()
        if txt:
            texts.append(txt)
    chunks = ptq_sota._build_token_chunks_from_texts(
        tok, texts, n_chunks=n_chunks, seq_len=seqlen, bos_token_id=bos_id, bos_parity=bos_parity
    )
    return torch.tensor(chunks, dtype=torch.long)


def _write_variant_audit(audits_root: Path, variant: str, payload: dict[str, Any]) -> Path:
    audit_p = audits_root / variant / "quant_audit.json"
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return audit_p


def run_stage1_quantization(
    *,
    model_id: str,
    revision: str,
    variants: list[str],
    bundle_path: Path,
    cal_prompts_path: Path,
    out_root: Path,
    bos_parity: bool = True,
    progressive_gptq: bool = True,
    dual_gamma: float = 0.50,
    dual_prefix_tail_len: int = 32,
    loc_max_seqlen: int = 1024,
    bits: int = 3,
    hdiff_frac: float = 0.05,
    max_avg_bits: float = 3.65,
    tp: int = 1,
    gpu_util: float = 0.90,
    ptq_batch_size: int = 4,
    eval_batch_size: int = 2,
    low_cpu_ram: bool = False,
    resume: bool = False,
    deadline_ts: float | None = None,
    completed_eval_variants: set[str] | frozenset[str] | None = None,
    on_checkpoint_ready: Callable[[str, Path], None] | None = None,
) -> dict[str, Any]:
    """Execute Stage 0 + Stage 1 quantization & KL verification for all selected variants."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import dual_subspace_surgical_ptq as ds_ptq
    import step0b_fast_gptq
    import thinkcal_mitigation_runner as tcm

    t0 = time.monotonic()
    snap_dir = ensure_hf_snapshot(model_id, revision)
    need_ds = "DualSubspace_Surgical_PTQ3" in variants
    stage0 = build_stage0_chunks_and_ref_cache(
        snap_dir=snap_dir,
        cal_prompts_path=cal_prompts_path,
        out_root=out_root,
        model_id=model_id,
        revision=revision,
        bos_parity=bos_parity,
        eval_batch_size=eval_batch_size,
        build_dual_subspace_cache=need_ds,
        resume=resume,
    )

    done_eval = set(completed_eval_variants or ())
    ckpts_root = out_root / "ckpts"
    audits_root = out_root / "audits"
    ckpts_root.mkdir(parents=True, exist_ok=True)
    audits_root.mkdir(parents=True, exist_ok=True)

    def _can_skip_quant(v_name: str) -> bool:
        if not resume:
            return False
        audit_p = audits_root / v_name / "quant_audit.json"
        ckpt_dir = ckpts_root / v_name
        return bool(audit_p.exists() and (ckpt_dir.exists() or v_name in done_eval))

    calgen_vars = [
        v for v in ("ThinkCal_Mix_3b", "ThinkCal_Mix_HDiff5", "DualSubspace_Surgical_PTQ3") if v in variants
    ]
    need_calgen = any(not _can_skip_quant(v) for v in calgen_vars)
    cal_jsonl = out_root / "cal_traces.jsonl"
    if need_calgen:
        run_single_gpu_calgen(
            snap_dir=snap_dir,
            cal_prompts_path=cal_prompts_path,
            bundle_path=bundle_path,
            out_jsonl=cal_jsonl,
            tp=tp,
            gpu_util=gpu_util,
            resume=resume,
        )

    quant_results: dict[str, Any] = {"FP16": stage0["fp16_ref_summary"]}
    radflip_summary: dict[str, Any] | None = None

    # 1. Subprocess SOTA PTQ variants (ptq_sota.py)
    for v in variants:
        sp = VARIANT_REGISTRY[v]
        if sp.quant_builder != "ptq_sota":
            continue
        ckpt_dir = ckpts_root / v
        audit_dir = audits_root / v
        audit_p = audit_dir / "quant_audit.json"
        skipped = _can_skip_quant(v)
        if not skipped:
            cmd = build_ptq_sota_command(
                method=str(sp.ptq_sota_method),
                snap_dir=snap_dir,
                out_ckpt=ckpt_dir,
                out_dir=audit_dir,
                ref_cache_dir=Path(stage0["ptq_ref_root"]),
                cal_prompts_path=cal_prompts_path,
                model_id=model_id,
                revision=revision,
                wiki_train=stage0.get("wiki_train_path"),
                wiki_test=stage0.get("wiki_test_path"),
                c4_val=stage0.get("c4_val_path"),
                bos_parity=bos_parity,
                batch_size=ptq_batch_size,
                eval_batch_size=eval_batch_size,
                tmp_dir=out_root / "tmp_ptq_sota",
            )
            _run_cmd(cmd)
        quant_results[v] = json.loads(audit_p.read_text(encoding="utf8"))
        if on_checkpoint_ready is not None and (not skipped or (ckpt_dir.exists() and v not in done_eval)):
            on_checkpoint_ready(v, ckpt_dir)

    # 2. Subprocess DualSubspace_Surgical_PTQ3
    if need_ds:
        v = "DualSubspace_Surgical_PTQ3"
        ckpt_dir = ckpts_root / v
        audit_p = audits_root / v / "quant_audit.json"
        audit_p.parent.mkdir(parents=True, exist_ok=True)
        skipped = _can_skip_quant(v)
        if not skipped:
            cmd = build_dual_subspace_command(
                snap_dir=snap_dir,
                cal_prompts_path=cal_prompts_path,
                ckpt_out=ckpt_dir,
                audit_out=audit_p,
                ref_dir=Path(stage0["ds_ref_root"]),
                cal_jsonl=cal_jsonl if cal_jsonl.exists() else None,
                bits=bits,
                max_frac=hdiff_frac,
                bos_parity=bos_parity,
                progressive_gptq=progressive_gptq,
                dual_gamma=dual_gamma,
                dual_prefix_tail_len=dual_prefix_tail_len,
                loc_max_seqlen=loc_max_seqlen,
                batch_size=ptq_batch_size,
                tmp_dir=out_root / "tmp_ds_ptq",
            )
            _run_cmd(cmd)
        ds_audit = json.loads(audit_p.read_text(encoding="utf8"))
        avg_b = float(ds_audit.get("avg_bits", 99.0))
        if avg_b > float(max_avg_bits) + 1e-6:
            raise AssertionError(f"DualSubspace_Surgical_PTQ3 avg_bits={avg_b} > max_avg_bits={max_avg_bits}")
        if not (ds_audit.get("leakage_audit") or {}).get("passed", False):
            raise AssertionError(f"DualSubspace_Surgical_PTQ3 leakage_audit failed: {ds_audit.get('leakage_audit')}")
        if ds_audit.get("max_locked_fp16_err") is not None and float(ds_audit["max_locked_fp16_err"]) != 0.0:
            raise AssertionError(
                f"DualSubspace_Surgical_PTQ3 max_locked_fp16_err={ds_audit['max_locked_fp16_err']} != 0.0"
            )
        quant_results[v] = ds_audit
        if on_checkpoint_ready is not None and (not skipped or (ckpt_dir.exists() and v not in done_eval)):
            on_checkpoint_ready(v, ckpt_dir)

    # 3. Single-GPU Pure-PyTorch Primitives (RTN4, GPTQ4, GPTQ3, RadFlip3, WikiLoss5, ThinkCal_Mix_3b, HDiff5)
    local_vars = [
        v for v in variants
        if VARIANT_REGISTRY[v].quant_builder in ("rtn4", "gptq4", "gptq3", "radflip3", "wikiloss5", "thinkcal_3b", "thinkcal_hdiff5")
    ]
    need_gptq4_for_kv = any(VARIANT_REGISTRY[v].base_weight_variant == "GPTQ4_g128" for v in variants)
    if need_gptq4_for_kv and "GPTQ4_g128" not in local_vars:
        local_vars.insert(0, "GPTQ4_g128")

    pending_local = [v for v in local_vars if not _can_skip_quant(v)]
    for v in local_vars:
        if _can_skip_quant(v):
            ad = json.loads((audits_root / v / "quant_audit.json").read_text(encoding="utf8"))
            if v == "RadFlip3_alpha_star" and "radflip3_summary" in ad:
                radflip_summary = ad["radflip3_summary"]
                quant_results[v] = ad.get("radflip3_entry", ad)
            else:
                quant_results[v] = ad
            ckpt_dir = ckpts_root / v
            if on_checkpoint_ready is not None and ckpt_dir.exists() and v not in done_eval:
                on_checkpoint_ready(v, ckpt_dir)

    if pending_local:
        tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
        model_cand = AutoModelForCausalLM.from_pretrained(
            str(snap_dir),
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map={"": "cpu"},
        ).eval()
        emb_hash_orig = digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())
        calib_wiki = torch.load(Path(stage0["chunks_dir"]) / "calib_wiki.pt", weights_only=True)

        if "RTN4_g128" in pending_local:
            rtn_st = step0b_fast_gptq.apply_rtn_inplace(model_cand, bits=4, gsize=128)
            kl = _eval_cand_kl_suite(model_cand, stage0, eval_batch_size=eval_batch_size)
            ckpt = ckpts_root / "RTN4_g128"
            _save_ckpt_clean(model_cand, tok, snap_dir, ckpt, emb_hash_orig)
            quant_results["RTN4_g128"] = {"stats": rtn_st, **kl}
            _write_variant_audit(audits_root, "RTN4_g128", quant_results["RTN4_g128"])
            if on_checkpoint_ready is not None:
                on_checkpoint_ready("RTN4_g128", ckpt)
            _restore_all_layers_from_safetensors(model_cand, snap_dir)

        if "GPTQ4_g128" in pending_local:
            g4_st = step0b_fast_gptq.apply_gptq_layerwise(
                model_cand, calib_wiki, bits=4, gsize=128, dev="cuda:0", batch_size=ptq_batch_size
            )
            kl = _eval_cand_kl_suite(model_cand, stage0, eval_batch_size=eval_batch_size)
            ckpt = ckpts_root / "GPTQ4_g128"
            _save_ckpt_clean(model_cand, tok, snap_dir, ckpt, emb_hash_orig)
            quant_results["GPTQ4_g128"] = {"stats": g4_st, **kl}
            _write_variant_audit(audits_root, "GPTQ4_g128", quant_results["GPTQ4_g128"])
            if on_checkpoint_ready is not None:
                on_checkpoint_ready("GPTQ4_g128", ckpt)
            _restore_all_layers_from_safetensors(model_cand, snap_dir)

        need_g3_group = any(v in pending_local for v in ("GPTQ3_g128", "RadFlip3_alpha_star", "Wiki_GPTQ3_WikiLoss5"))
        if need_g3_group:
            want_rad = "RadFlip3_alpha_star" in pending_local
            g3_res = step0b_fast_gptq.apply_gptq_layerwise(
                model_cand,
                calib_wiki,
                bits=3,
                gsize=128,
                dev="cuda:0",
                batch_size=ptq_batch_size,
                compute_radflip_hessian=want_rad,
                rad_seed=SEED,
            )
            if want_rad:
                g3_st, rad1_info = g3_res
            else:
                g3_st, rad1_info = g3_res, None

            kl_g3 = _eval_cand_kl_suite(model_cand, stage0, eval_batch_size=eval_batch_size)
            quant_results["GPTQ3_g128"] = {"stats": g3_st, **kl_g3}
            if "GPTQ3_g128" in pending_local:
                _write_variant_audit(audits_root, "GPTQ3_g128", quant_results["GPTQ3_g128"])
                ckpt_g3 = ckpts_root / "GPTQ3_g128"
                _save_ckpt_clean(model_cand, tok, snap_dir, ckpt_g3, emb_hash_orig)
                if on_checkpoint_ready is not None:
                    on_checkpoint_ready("GPTQ3_g128", ckpt_g3)

            if "Wiki_GPTQ3_WikiLoss5" in pending_local:
                _restore_all_layers_from_safetensors(model_cand, snap_dir)
                recs_w, _rw, _t_w = tcm._gptq_pass_with_split_hessian(
                    model_cand, calib_wiki, bits=3, split_idx=None, rad_alpha=None, rad_seed=SEED
                )
                sel_w, sel_w_meta = tcm._select_top_k_percent_knapsack(recs_w, "rel_loss_a", max_frac=hdiff_frac)
                ds_ptq._restore_from_safetensors(model_cand, snap_dir, sel_w, granularity="projection")
                kl_w = _eval_cand_kl_suite(model_cand, stage0, eval_batch_size=eval_batch_size)
                ckpt_w = ckpts_root / "Wiki_GPTQ3_WikiLoss5"
                _save_ckpt_clean(model_cand, tok, snap_dir, ckpt_w, emb_hash_orig)
                quant_results["Wiki_GPTQ3_WikiLoss5"] = {"selection": sel_w_meta, **kl_w}
                _write_variant_audit(audits_root, "Wiki_GPTQ3_WikiLoss5", quant_results["Wiki_GPTQ3_WikiLoss5"])
                if on_checkpoint_ready is not None:
                    on_checkpoint_ready("Wiki_GPTQ3_WikiLoss5", ckpt_w)

            if want_rad and rad1_info is not None:
                rad_deltas_obj: Any = rad1_info["deltas"]
                spill_dir = out_root / "tmp_rad1"
                if low_cpu_ram:
                    rad_deltas_obj = _spill_rad1_deltas_to_disk(
                        rad_deltas_obj, spill_dir, len(model_cand.model.layers)
                    )
                try:
                    rf_payload = run_radflip3_bisection_single_gpu(
                        model_cand=model_cand,
                        snap_dir=snap_dir,
                        stage0_info=stage0,
                        rad1_deltas=rad_deltas_obj,
                        rad1_proj_stats=rad1_info["proj_stats"],
                        gptq3_c4=kl_g3["c4"],
                        eval_batch_size=eval_batch_size,
                        rad_seed=SEED,
                        deadline_ts=deadline_ts,
                    )
                    radflip_summary = rf_payload["radflip3_summary"]
                    quant_results["RadFlip3_alpha_star"] = rf_payload["radflip3_entry"]
                    _write_variant_audit(audits_root, "RadFlip3_alpha_star", rf_payload)
                    ckpt_rf = ckpts_root / "RadFlip3_alpha_star"
                    _save_ckpt_clean(model_cand, tok, snap_dir, ckpt_rf, emb_hash_orig)
                    if on_checkpoint_ready is not None:
                        on_checkpoint_ready("RadFlip3_alpha_star", ckpt_rf)
                finally:
                    if spill_dir.exists():
                        shutil.rmtree(spill_dir, ignore_errors=True)
                del rad1_info

            _restore_all_layers_from_safetensors(model_cand, snap_dir)

        need_thinkcal = any(v in pending_local for v in ("ThinkCal_Mix_3b", "ThinkCal_Mix_HDiff5"))
        if need_thinkcal:
            cot_chunks = _load_cot_chunks_from_cal_traces(
                tok,
                cal_jsonl,
                n_chunks=64,
                seqlen=calib_wiki.shape[1],
                bos_id=stage0["bos_token_id"],
                bos_parity=stage0["bos_parity_effective"],
            )
            mix_ids = torch.cat([calib_wiki[:64], cot_chunks[:64]], dim=0)
            recs_m, _rm, t_m = tcm._gptq_pass_with_split_hessian(
                model_cand, mix_ids, bits=3, split_idx=64, rad_alpha=None, rad_seed=SEED
            )
            kl_tc3 = _eval_cand_kl_suite(model_cand, stage0, eval_batch_size=eval_batch_size)
            quant_results["ThinkCal_Mix_3b"] = {"seconds": round(t_m, 2), **kl_tc3}
            if "ThinkCal_Mix_3b" in pending_local:
                _write_variant_audit(audits_root, "ThinkCal_Mix_3b", quant_results["ThinkCal_Mix_3b"])
                ckpt_tc3 = ckpts_root / "ThinkCal_Mix_3b"
                _save_ckpt_clean(model_cand, tok, snap_dir, ckpt_tc3, emb_hash_orig)
                if on_checkpoint_ready is not None:
                    on_checkpoint_ready("ThinkCal_Mix_3b", ckpt_tc3)

            if "ThinkCal_Mix_HDiff5" in pending_local:
                sel_h, sel_h_meta = tcm._select_top_k_percent_knapsack(recs_m, "rel_loss_b", max_frac=hdiff_frac)
                ds_ptq._restore_from_safetensors(model_cand, snap_dir, sel_h, granularity="projection")
                kl_h = _eval_cand_kl_suite(model_cand, stage0, eval_batch_size=eval_batch_size)
                ckpt_h = ckpts_root / "ThinkCal_Mix_HDiff5"
                _save_ckpt_clean(model_cand, tok, snap_dir, ckpt_h, emb_hash_orig)
                quant_results["ThinkCal_Mix_HDiff5"] = {"selection": sel_h_meta, **kl_h}
                _write_variant_audit(audits_root, "ThinkCal_Mix_HDiff5", quant_results["ThinkCal_Mix_HDiff5"])
                if on_checkpoint_ready is not None:
                    on_checkpoint_ready("ThinkCal_Mix_HDiff5", ckpt_h)

        del model_cand
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. End-to-end FP16-ref KL audit for KV variants (fixes kv_quant_eval.py:1262 W4-keyed ref mismatch)
    for v in variants:
        sp = VARIANT_REGISTRY[v]
        if sp.kv_quant == "none":
            continue
        kv_audit_p = audits_root / v / "quant_audit.json"
        if resume and kv_audit_p.exists() and v in done_eval:
            quant_results[v] = json.loads(kv_audit_p.read_text(encoding="utf8"))
            continue
        base_v = sp.base_weight_variant or "FP16"
        base_dir = snap_dir if base_v == "FP16" else (ckpts_root / base_v)
        if base_dir.exists():
            quant_results[v] = eval_kv_end_to_end_kl_against_fp16(
                model_dir=base_dir,
                kv_quant=sp.kv_quant,
                stage0_info=stage0,
                eval_batch_size=eval_batch_size,
            )
            _write_variant_audit(audits_root, v, quant_results[v])

    audit_out = {
        "model_id": model_id,
        "revision": revision,
        "snapshot_dir": str(snap_dir),
        "bos_parity": bool(bos_parity),
        "bos_parity_effective": stage0["bos_parity_effective"],
        "radflip3_summary": radflip_summary,
        "quant_results": quant_results,
        "stage1_seconds": round(time.monotonic() - t0, 2),
    }
    (out_root / "quant_audit.json").write_text(json.dumps(audit_out, indent=2), encoding="utf8")
    return audit_out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Single-GPU Stage 1 PTQ & Calgen Helper")
    ap.add_argument("--calgen", action="store_true")
    ap.add_argument("--variant", default=None, help="Single variant to quantize via Stage 1")
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--bundle", default=str(ROOT / "pilot_bundle_v42.json"))
    ap.add_argument("--cal-prompts", default=str(ROOT / "cal_prompts_qwen3.json"))
    ap.add_argument("--out", default="cal_traces.jsonl")
    ap.add_argument("--out-dir", default=str(ROOT / "a100_runs"))
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--hdiff-frac", type=float, default=0.05)
    ap.add_argument("--max-avg-bits", type=float, default=3.65)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=2)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--bos-parity", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--progressive-gptq", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dual-gamma", type=float, default=0.50)
    ap.add_argument("--dual-prefix-tail-len", type=int, default=32)
    ap.add_argument("--loc-max-seqlen", type=int, default=1024)
    ap.add_argument("--low-cpu-ram", action="store_true")
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.calgen:
        snap = ensure_hf_snapshot(args.model, args.revision)
        res = run_single_gpu_calgen(
            snap_dir=snap,
            cal_prompts_path=Path(args.cal_prompts),
            bundle_path=Path(args.bundle),
            out_jsonl=Path(args.out),
            tp=args.tp,
            gpu_util=args.gpu_util,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2))
        return
    if args.variant:
        if args.variant not in VARIANT_REGISTRY:
            raise ValueError(f"Unknown variant {args.variant!r}")
        res = run_stage1_quantization(
            model_id=args.model,
            revision=args.revision,
            variants=[args.variant],
            bundle_path=Path(args.bundle),
            cal_prompts_path=Path(args.cal_prompts),
            out_root=Path(args.out_dir),
            bos_parity=args.bos_parity,
            progressive_gptq=args.progressive_gptq,
            dual_gamma=args.dual_gamma,
            dual_prefix_tail_len=args.dual_prefix_tail_len,
            loc_max_seqlen=args.loc_max_seqlen,
            bits=args.bits,
            hdiff_frac=args.hdiff_frac,
            max_avg_bits=args.max_avg_bits,
            tp=args.tp,
            gpu_util=args.gpu_util,
            ptq_batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            low_cpu_ram=args.low_cpu_ram,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2))
        return
    print("Use run_a100_scaleup.py as the main entrypoint.", flush=True)


if __name__ == "__main__":
    main()
