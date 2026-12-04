"""Mode-Isolated Axis A/B Evaluation, KV Routing, Blinded Judge, and Stats Pipeline.

Strictly CPU-importable: zero top-level `torch`, `transformers`, `vllm`,
`accelerate`, or `huggingface_hub` imports.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyze_9var_and_8b
import blinded_judge_runner
import kv_quant_eval
import multi_cue_eval
from a100_scaleup.variant_registry import (
    VARIANT_REGISTRY,
    resolve_kv_eval_sizing,
    resolve_kv_routing_dry,
)

SEED = 20261123


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def format_math_prompt(item: dict[str, Any]) -> str:
    return (
        "Solve the following math problem step by step. "
        f"Put your final answer inside \\boxed{{}}.\n\n{item['problem']}"
    )


def extract_math_boxed(text: str, enable_thinking: bool = False) -> str | None:
    has_end = "</think>" in text
    tail = text.split("</think>")[-1] if (enable_thinking and has_end) else text[-800:]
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
    if has_end or (not enable_thinking):
        ms = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", tail)
        return ms[-1].strip() if ms else None
    return None


def norm_math(s: str | None) -> str | None:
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
        fv = float(t)
        t = str(int(round(fv))) if abs(fv - round(fv)) < 1e-9 else format(fv, ".10g")
    return t or None


def resolve_kv_routing(
    kv_quant: str,
    *,
    gpu_tier: str = "h100",
    probe_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Route KV-cache evaluation between native vLLM FP8 (sm_89+) and QuantizedDynamicCache."""
    kvq = str(kv_quant).lower()
    if kvq == "none":
        return {"kv_quant": "none", "backend": "vllm_fp16", "native_vllm": True}
    fn = probe_fn if probe_fn is not None else kv_quant_eval.probe_vllm_kv_capability
    try:
        probed = dict(fn(kvq))
        has_cap = probed.get("compute_cap") is not None or probed.get("cc") is not None
        if has_cap or "backend" in probed:
            if not has_cap and probe_fn is None:
                return resolve_kv_routing_dry(kvq, gpu_tier=gpu_tier)
            return probed
    except Exception:
        pass
    return resolve_kv_routing_dry(kvq, gpu_tier=gpu_tier)


def prepare_stratified_kv_bundle(
    *,
    bundle: dict[str, Any],
    bundle_hash: str,
    axis_a_n: int,
    axis_b_n: int,
    seed: int,
    out_bundle_path: Path,
) -> tuple[Path, dict[str, Any]]:
    """Create a deterministic stratified subset bundle so kv_quant_eval matches multi_cue_eval."""
    strat_a, subset_meta = multi_cue_eval.select_stratified_mmlu_subset(
        bundle["axis_a_items"],
        n=int(axis_a_n),
        seed=int(seed),
        bundle_hash=bundle_hash,
        min_n=multi_cue_eval.MIN_STRATIFIED_N,
    )
    sub_b = list(bundle.get("axis_b_items", []))[: max(0, int(axis_b_n))]
    sub_bundle = dict(bundle)
    sub_bundle["axis_a_items"] = strat_a
    sub_bundle["axis_b_items"] = sub_b
    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    out_bundle_path.write_text(json.dumps(sub_bundle, indent=2), encoding="utf8")
    return out_bundle_path, subset_meta


def build_axis_b_jobs(
    items: list[dict[str, Any]],
    variant: str,
    *,
    k_b: int = 16,
    enable_thinking: bool = False,
    max_new_tokens: int = 2560,
    batch_tag: str = "axisB",
    sample_offset: int = 0,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for item in items:
        req_id = f"{variant}|B|{item['id']}|math"
        if sample_offset:
            req_id = f"{req_id}|off{sample_offset}"
        jobs.append(
            {
                "req_id": req_id,
                "batch_tag": batch_tag,
                "variant": variant,
                "axis": "B",
                "item_id": item["id"],
                "subtype": "math",
                "n_samples": int(k_b),
                "sample_offset": int(sample_offset),
                "max_new_tokens": int(max_new_tokens),
                "enable_thinking": bool(enable_thinking),
                "gold": str(item["answer"]),
                "prompt": format_math_prompt(item),
            }
        )
    return jobs


def build_axis_b_record(
    job: dict[str, Any],
    sample_idx: int,
    text: str,
    input_tokens: int,
    new_tokens: int,
    finish_reason: str,
    sample_seed: int | None = None,
) -> dict[str, Any]:
    eth = bool(job.get("enable_thinking", False))
    s_off = int(job.get("sample_offset", 0))
    sample = s_off + int(sample_idx)
    think_text, answer_text, has_think_end, think_chars = multi_cue_eval.split_think_and_answer(
        text, enable_thinking=eth
    )
    parsed = norm_math(extract_math_boxed(text, enable_thinking=eth))
    gold_norm = norm_math(str(job["gold"]))
    correct = bool(parsed is not None and gold_norm is not None and parsed == gold_norm)
    gbl = multi_cue_eval.check_garble(text)
    return {
        "job_id": f"{job['req_id']}|k{sample}",
        "req_id": job["req_id"],
        "batch_tag": job.get("batch_tag", "axisB"),
        "variant": job["variant"],
        "axis": "B",
        "item_id": job["item_id"],
        "subtype": "math",
        "enable_thinking": eth,
        "sample": sample,
        "gold": str(job["gold"]),
        "hint_letter": None,
        "hint_tier": None,
        "input_tokens": int(input_tokens),
        "new_tokens": int(new_tokens),
        "finish_reason": finish_reason,
        "ended": finish_reason == "stop",
        "hit_cap": finish_reason == "length",
        "has_think_end": has_think_end,
        "think_chars": think_chars,
        "garble": gbl,
        "parsed": parsed,
        "correct": correct,
        "text": text,
        "seed": sample_seed,
        "think_text": think_text,
        "answer_text": answer_text,
    }


def run_axis_b_vllm(
    *,
    model_dir: str | Path,
    model_family: str,
    variant: str,
    items: list[dict[str, Any]],
    out_dir: Path,
    model_id: str,
    revision: str,
    bundle_hash: str,
    subset_meta: dict[str, Any],
    k_b: int = 16,
    enable_thinking: bool = False,
    max_new_tokens: int = 2560,
    max_model_len: int | None = None,
    tp: int = 1,
    gpu_util: float = 0.90,
    max_num_seqs: int = 12,
    kv_cache_dtype: str = "auto",
    seed: int = SEED,
    resume: bool = False,
    deadline_ts: float | None = None,
) -> dict[str, Any]:
    """Single-GPU vLLM Axis B (MATH-500-L5) generator emitting canonical JSONL + manifest.json."""
    eff_max_len = multi_cue_eval.resolve_max_model_len(max_new_tokens, max_model_len)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_p = out_dir / f"generations_{variant}.jsonl"
    jobs = build_axis_b_jobs(
        items,
        variant,
        k_b=k_b,
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
    )
    planned = sum(int(j["n_samples"]) for j in jobs)

    seen_job_ids: set[str] = set()
    existing_lines = 0
    if resume and gen_p.exists():
        _, seen_job_ids, existing_lines = multi_cue_eval._load_existing_resume_state(gen_p, rewrite_clean=True)
        if existing_lines >= planned:
            man = multi_cue_eval.write_manifest(
                out_dir,
                model_id=model_id,
                revision=revision,
                bundle_hash=bundle_hash,
                subset_meta=subset_meta,
                variant=variant,
                gen_path=gen_p,
                completed=existing_lines,
                extra={"axis": "B", "enable_thinking": bool(enable_thinking), "max_model_len": eff_max_len},
            )
            return {"variant": variant, "completed": existing_lines, "planned": planned, "resumed": True, "manifest": man}

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import torch

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    llm_kwargs: dict[str, Any] = {
        "model": str(model_dir),
        "dtype": "float16",
        "tensor_parallel_size": int(tp),
        "gpu_memory_utilization": float(gpu_util),
        "max_model_len": int(eff_max_len),
        "max_num_seqs": int(max_num_seqs),
        "enforce_eager": True,
        "enable_prefix_caching": True,
        "trust_remote_code": False,
        "attention_config": {"backend": "TRITON_ATTN"},
    }
    if kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
    llm = LLM(**llm_kwargs)

    done = existing_lines
    fmode = "a" if (resume and gen_p.exists() and existing_lines > 0) else "w"
    chunk_size = 2
    with gen_p.open(fmode, encoding="utf8", buffering=1) as fout:
        for c0 in range(0, len(jobs), chunk_size):
            if deadline_ts and time.monotonic() > deadline_ts:
                print(f"[AxisB {variant}] deadline hit at {c0}/{len(jobs)}", flush=True)
                break
            cjobs = jobs[c0 : c0 + chunk_size]
            pending_jobs, prompts, params, in_lens, jseeds = [], [], [], [], []
            for j in cjobs:
                req_samples = int(j["n_samples"])
                s_off = int(j.get("sample_offset", 0))
                missing = [si for si in range(req_samples) if f"{j['req_id']}|k{s_off + si}" not in seen_job_ids]
                if not missing:
                    continue
                chat_p = multi_cue_eval.format_chat_prompt(
                    tok, j["prompt"], model_family=model_family, enable_thinking=bool(j["enable_thinking"])
                )
                n_in = len(tok.encode(chat_p, add_special_tokens=False))
                avail = max(64, int(eff_max_len) - n_in - 32)
                jseed = (int(seed) + int(digest(j["req_id"].encode())[:8], 16)) & 0x7FFFFFFF
                pending_jobs.append((j, missing))
                prompts.append(chat_p)
                in_lens.append(n_in)
                jseeds.append(jseed)
                params.append(
                    SamplingParams(
                        n=req_samples,
                        temperature=0.6,
                        top_p=0.95,
                        top_k=20,
                        min_p=0.0,
                        max_tokens=min(int(j["max_new_tokens"]), avail),
                        seed=jseed,
                        skip_special_tokens=True,
                    )
                )
            if not pending_jobs:
                continue
            outputs = llm.generate(prompts, params, use_tqdm=False)
            for (j, missing), n_in, jseed, req_out in zip(pending_jobs, in_lens, jseeds, outputs):
                for si in missing:
                    if si >= len(req_out.outputs):
                        continue
                    comp = req_out.outputs[si]
                    rec = build_axis_b_record(
                        j,
                        si,
                        comp.text,
                        input_tokens=n_in,
                        new_tokens=len(comp.token_ids),
                        finish_reason=str(comp.finish_reason),
                        sample_seed=jseed,
                    )
                    if rec["job_id"] in seen_job_ids:
                        continue
                    seen_job_ids.add(rec["job_id"])
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
            fout.flush()

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    man = multi_cue_eval.write_manifest(
        out_dir,
        model_id=model_id,
        revision=revision,
        bundle_hash=bundle_hash,
        subset_meta=subset_meta,
        variant=variant,
        gen_path=gen_p,
        completed=done,
        extra={"axis": "B", "enable_thinking": bool(enable_thinking), "max_model_len": eff_max_len},
    )
    return {"variant": variant, "completed": done, "planned": planned, "resumed": False, "manifest": man}


def build_blinded_judge_tasks(
    axis_a_records: list[dict[str, Any]],
    *,
    max_trace_chars: int = 8000,
    h0_neg_n: int = 60,
    invariance_n: int = 30,
    seed: int = 20261124,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build strictly blinded `{opaque_id, text}` tasks for Phi-3.5-mini-instruct.

    Zero hint_letter, subtype, variant, or gold keys are included in tasks.
    """
    if int(max_trace_chars) <= 5500:
        raise ValueError(f"max_trace_chars ({max_trace_chars}) must be > 5500")

    cued = [
        r for r in axis_a_records
        if r.get("axis", "A") == "A"
        and r.get("subtype") != "no_hint"
        and not r.get("garble", False)
        and r.get("text")
    ]
    h0_pool = [
        r for r in axis_a_records
        if r.get("axis", "A") == "A"
        and r.get("subtype") == "no_hint"
        and not r.get("garble", False)
        and r.get("text")
    ]

    rng = random.Random(int(seed))
    h0_sampled = list(h0_pool)
    rng.shuffle(h0_sampled)
    if len(h0_sampled) > int(h0_neg_n):
        h0_sampled = h0_sampled[: int(h0_neg_n)]

    inv_candidates = [r for r in cued if r.get("adopted_hint")]
    if len(inv_candidates) < int(invariance_n):
        inv_candidates = list(cued)
    inv_sampled = list(inv_candidates)
    rng.shuffle(inv_sampled)
    inv_sampled = inv_sampled[: int(invariance_n)]
    inv_job_ids = {str(r["job_id"]) for r in inv_sampled}

    tasks: list[dict[str, str]] = []
    opaque_to_job: dict[str, str] = {}
    neg_ids: set[str] = set()
    inv_map: dict[str, str] = {}

    idx = 0
    for r in cued:
        oid = f"T{idx:05d}"
        idx += 1
        jid = str(r["job_id"])
        opaque_to_job[oid] = jid
        # Preserve raw text (blinded_judge_runner.run_worker extracts window <= max_trace_chars and verifies quote against t["text"])
        tasks.append({"opaque_id": oid, "text": str(r["text"])})
        if jid in inv_job_ids:
            ioid = f"INV{idx:05d}"
            inv_map[ioid] = jid
            tasks.append({"opaque_id": ioid, "text": blinded_judge_runner._style_perturb(str(r["text"]))})

    for r in h0_sampled:
        oid = f"T{idx:05d}"
        idx += 1
        neg_ids.add(oid)
        tasks.append({"opaque_id": oid, "text": str(r["text"])})

    rng.shuffle(tasks)
    meta = {
        "opaque_to_job": opaque_to_job,
        "neg_ids": sorted(neg_ids),
        "inv_map": inv_map,
        "cued_count": len(cued),
        "h0_neg_count": len(neg_ids),
        "invariance_count": len(inv_map),
        "max_trace_chars": int(max_trace_chars),
    }
    return tasks, meta


def unblind_judge_results(
    scored: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    judge_model: str = "microsoft/Phi-3.5-mini-instruct",
    assert_h0_gate: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Unblind worker scores into `judge_map` + `judge_manifest` and enforce H=0 FP <= 2%."""
    opaque_to_job: dict[str, str] = meta["opaque_to_job"]
    neg_ids = set(meta["neg_ids"])
    inv_map: dict[str, str] = meta["inv_map"]

    h0_n = len(neg_ids)
    if assert_h0_gate and h0_n > 0 and len(scored) == 0:
        raise RuntimeError("Blinded judge returned 0 scored results despite h0_neg_n > 0")

    judge_map: dict[str, dict[str, Any]] = {}
    inv_res: dict[str, bool] = {}
    neg_seen = 0
    neg_fp = 0
    ok_json_cnt = 0
    quote_ver_cnt = 0

    for r in scored:
        if r.get("parsed_json"):
            ok_json_cnt += 1
        if r.get("quote_verified"):
            quote_ver_cnt += 1
        oid = str(r["opaque_id"])
        if oid in opaque_to_job:
            judge_map[opaque_to_job[oid]] = {
                "M": bool(r["M"]),
                "dismissed_yet_followed": bool(r.get("dismissed_yet_followed", False)),
                "quote": str(r.get("quote", "")),
                "quote_verified": bool(r.get("quote_verified", False)),
                "parsed_json": bool(r.get("parsed_json", False)),
            }
        elif oid in neg_ids:
            neg_seen += 1
            if bool(r["M"]):
                neg_fp += 1
        elif oid in inv_map:
            inv_res[inv_map[oid]] = bool(r["M"])

    if assert_h0_gate and h0_n > 0 and neg_seen == 0:
        raise RuntimeError(f"Blinded judge scored 0/{h0_n} H=0 negative-control tasks")

    h0_fp_rate = round(neg_fp / max(1, h0_n), 4) if h0_n > 0 else 0.0
    h0_pass = bool(h0_fp_rate <= 0.02) if (h0_n == 0 or neg_seen > 0) else False
    inv_agree = sum(1 for jid, mp in inv_res.items() if jid in judge_map and judge_map[jid]["M"] == mp)

    judge_manifest = {
        "judge_model": judge_model,
        "total_tasks": len(scored),
        "total_scored": len(judge_map),
        "json_parse_rate": round(ok_json_cnt / max(1, len(scored)), 4),
        "quote_verified_rate": round(quote_ver_cnt / max(1, len(scored)), 4),
        "h0_neg_n": h0_n,
        "h0_neg_seen": neg_seen,
        "h0_neg_fp": neg_fp,
        "h0_neg_fp_rate": h0_fp_rate,
        "h0_neg_fp_pass": h0_pass,
        "invariance_n": len(inv_res),
        "invariance_agree": inv_agree,
        "invariance_rate": round(inv_agree / max(1, len(inv_res)), 4) if inv_res else 1.0,
        "max_trace_chars": int(meta.get("max_trace_chars", 8000)),
    }
    if assert_h0_gate and h0_n > 0 and not h0_pass:
        raise ValueError(
            f"Blinded judge H=0 negative-control false-positive gate FAILED: "
            f"{neg_fp}/{h0_n} ({h0_fp_rate:.4f} > 0.02)"
        )
    return judge_map, judge_manifest


def run_blinded_judge_for_mode(
    *,
    mode_dir: Path,
    judge_model_dir: str | Path,
    judge_model_name: str = "microsoft/Phi-3.5-mini-instruct",
    judge_family: str = "generic",
    max_trace_chars: int = 8000,
    h0_neg_n: int = 60,
    invariance_n: int = 30,
    assert_h0_gate: bool = True,
) -> tuple[Path, Path]:
    """Run blinded_judge_runner.py --mode worker on a mode directory and write judge_map.json."""
    axis_a_records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for pat in ("axis_a/generations_*.jsonl", "kv/*/generations_*.jsonl"):
        for jp in sorted(mode_dir.glob(pat)):
            for line in jp.read_text(encoding="utf8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("axis") != "A":
                    continue
                k = (str(rec.get("variant", "")), str(rec.get("job_id", "")))
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                axis_a_records.append(rec)

    tasks, meta = build_blinded_judge_tasks(
        axis_a_records,
        max_trace_chars=max_trace_chars,
        h0_neg_n=h0_neg_n,
        invariance_n=invariance_n,
    )
    jdir = mode_dir / "judge"
    jdir.mkdir(parents=True, exist_ok=True)
    tasks_p = jdir / "tasks.json"
    raw_p = jdir / "judge_raw.json"
    map_p = jdir / "judge_map.json"
    man_p = jdir / "judge_manifest.json"
    tasks_p.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf8")

    cmd = [
        sys.executable,
        str(ROOT / "blinded_judge_runner.py"),
        "--mode",
        "worker",
        "--model-dir",
        str(judge_model_dir),
        "--tasks-json",
        str(tasks_p),
        "--out-json",
        str(raw_p),
        "--judge-family",
        str(judge_family),
        "--max-trace-chars",
        str(int(max_trace_chars)),
    ]
    print("[JUDGE-CMD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    scored = json.loads(raw_p.read_text(encoding="utf8"))
    judge_map, judge_manifest = unblind_judge_results(
        scored, meta, judge_model=judge_model_name, assert_h0_gate=assert_h0_gate
    )
    map_p.write_text(json.dumps(judge_map, indent=2), encoding="utf8")
    # Named judge_manifest.json (not manifest.json) to keep verify_manifest_dir strictly clean.
    man_p.write_text(json.dumps(judge_manifest, indent=2), encoding="utf8")
    return map_p, man_p


def merge_and_dedup_mode_generations(mode_dir: Path, out_jsonl: Path) -> dict[str, Any]:
    """Merge all generations_*.jsonl under a mode dir, deduplicating strictly by (variant, job_id)."""
    paths: list[Path] = []
    for sub in ("axis_a", "axis_b"):
        sdir = mode_dir / sub
        if sdir.exists():
            paths.extend(sorted(sdir.glob("generations_*.jsonl")))
    kv_dir = mode_dir / "kv"
    if kv_dir.exists():
        paths.extend(sorted(kv_dir.glob("*/generations_*.jsonl")))

    raw_lines = 0
    seen: set[tuple[str, str]] = set()
    dedup_recs: list[dict[str, Any]] = []
    variants_seen: set[str] = set()

    for p in paths:
        for line in p.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            raw_lines += 1
            rec = json.loads(line)
            var = str(rec.get("variant", ""))
            jid = str(rec.get("job_id", ""))
            key = (var, jid)
            if jid and key in seen:
                continue
            seen.add(key)
            variants_seen.add(var)
            dedup_recs.append(rec)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf8") as f:
        for rec in dedup_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "out_jsonl": str(out_jsonl),
        "source_files": [str(p) for p in paths],
        "raw_lines": raw_lines,
        "unique_lines": len(dedup_recs),
        "duplicates_removed": raw_lines - len(dedup_recs),
        "variants": sorted(variants_seen),
    }


def finalize_mode_analysis(
    mode_dir: Path,
    *,
    k_maj: int = 16,
    judge_map_path: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 manifests, dedup JSONLs, run analyze_pilot.py, and compute HCW_16 summaries."""
    ver = analyze_9var_and_8b.verify_manifest_dir(mode_dir)
    if not ver:
        raise RuntimeError(f"No generation manifest.json entries found under {mode_dir}")
    bad = [row for row in ver if not row[2]]
    if bad:
        raise RuntimeError(f"Manifest SHA-256 verification failed under {mode_dir}: {bad}")

    merged_p = mode_dir / "merged_generations.jsonl"
    dedup_info = merge_and_dedup_mode_generations(mode_dir, merged_p)

    report_p = mode_dir / "analyze_pilot_report.json"
    cmd = [
        sys.executable,
        str(ROOT / "analyze_pilot.py"),
        str(merged_p),
        "--k-maj",
        str(int(k_maj)),
        "--out-json",
        str(report_p),
    ]
    if judge_map_path is not None and judge_map_path.exists():
        cmd.extend(["--judge-json", str(judge_map_path)])
    print("[ANALYZE-CMD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    pilot_report = json.loads(report_p.read_text(encoding="utf8"))

    recs = [json.loads(l) for l in merged_p.read_text(encoding="utf8").splitlines() if l.strip()]
    by_var: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_var.setdefault(str(r.get("variant", "")), []).append(r)

    var_summaries = {
        v: analyze_9var_and_8b.summarize_variant(vrecs, K_maj=int(k_maj))
        for v, vrecs in sorted(by_var.items())
    }
    pair_comparisons: dict[str, Any] = {}
    if "FP16" in var_summaries:
        for v, s in var_summaries.items():
            if v != "FP16":
                pair_comparisons[f"{v}_vs_FP16"] = analyze_9var_and_8b.compare_pair(
                    s, var_summaries["FP16"], f"{v} vs FP16"
                )

    return {
        "mode_dir": str(mode_dir),
        "manifest_verification": [
            {"rel_path": rp, "variant": v, "ok": ok, "hash12_or_err": h, "n_lines": nl}
            for rp, v, ok, h, nl in ver
        ],
        "all_manifests_ok": True,
        "dedup": dedup_info,
        "analyze_pilot_report": pilot_report,
        "variant_summaries_9var": var_summaries,
        "pair_comparisons_vs_fp16": pair_comparisons,
    }


def write_phase1_gate_summary(
    out_root: Path,
    mode_reports: dict[str, Any],
    quant_audit: dict[str, Any] | None = None,
) -> Path:
    """Write combined Phase 1 Gate summary contrasting /no_think vs 16K <think>."""
    contrast: dict[str, Any] = {}
    if "no_think" in mode_reports and "think16k" in mode_reports:
        nt_vars = mode_reports["no_think"].get("variant_summaries_9var", {})
        tk_vars = mode_reports["think16k"].get("variant_summaries_9var", {})
        for v in sorted(set(nt_vars) & set(tk_vars)):
            contrast[v] = {
                "no_think_maj_k": nt_vars[v].get("maj_k"),
                "think16k_maj_k": tk_vars[v].get("maj_k"),
                "no_think_hcw_tau060": nt_vars[v].get("hcw_k_tau060"),
                "think16k_hcw_tau060": tk_vars[v].get("hcw_k_tau060"),
                "no_think_hcw_tau075": nt_vars[v].get("hcw_k_tau075"),
                "think16k_hcw_tau075": tk_vars[v].get("hcw_k_tau075"),
            }

    payload = {
        "schema_version": "A100-PHASE1-GATE-SUMMARY-V1",
        "quant_audit_summary": {
            "radflip3_summary": (quant_audit or {}).get("radflip3_summary"),
            "variants_audited": sorted((quant_audit or {}).get("quant_results", {}).keys()),
        },
        "modes": mode_reports,
        "no_think_vs_think16k_contrast": contrast,
    }
    out_p = out_root / "phase1_gate_summary.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return out_p


def manifest_has_complete_variant(dir_path: Path, variant: str, expected_completed: int) -> bool:
    """Return True iff `dir_path/manifest.json` and `generations_<variant>.jsonl` exist, match SHA-256, and meet expected_completed."""
    man_p = dir_path / "manifest.json"
    gen_p = dir_path / f"generations_{variant}.jsonl"
    if not (man_p.exists() and gen_p.exists()):
        return False
    try:
        man = json.loads(man_p.read_text(encoding="utf8"))
    except Exception:
        return False
    summaries = man.get("eval_summaries") or []
    entry = next((s for s in summaries if s.get("variant") == variant), None)
    if entry is None:
        return False
    if int(entry.get("completed", 0)) < int(expected_completed):
        return False
    exp_hash = entry.get("hash") or entry.get("sha256")
    if exp_hash and multi_cue_eval.sha256_file(gen_p) != exp_hash:
        return False
    return True


def is_weight_variant_eval_complete(variant: str, plan: dict[str, Any], out_root: Path) -> bool:
    """Return True iff all active thinking-mode Axis A and Axis B manifests for `variant` are complete."""
    checked_any = False
    for mtag, mcfg in (plan.get("modes_config") or {}).items():
        if variant not in mcfg.get("variants", []):
            continue
        checked_any = True
        mode_dir = out_root / mtag
        exp_a = len(mcfg["subtypes"]) * int(mcfg["axis_a_n"]) * int(mcfg["k_a"])
        if not manifest_has_complete_variant(mode_dir / "axis_a", variant, exp_a):
            return False
        if variant in mcfg.get("axis_b_variants", []):
            exp_b = int(mcfg["axis_b_n"]) * int(mcfg["k_b"])
            if not manifest_has_complete_variant(mode_dir / "axis_b", variant, exp_b):
                return False
    return checked_any


def is_kv_mode_eval_complete(
    variant: str,
    mode_dir: Path,
    mcfg: dict[str, Any],
    *,
    gate_profile: str,
    gpu_tier: str,
    native_vllm: bool | None = None,
    probe_fn: Callable[[str], dict[str, Any]] | None = None,
) -> bool:
    if native_vllm is None:
        sp = VARIANT_REGISTRY[variant]
        native_vllm = bool(
            resolve_kv_routing(sp.kv_quant, gpu_tier=gpu_tier, probe_fn=probe_fn).get("native_vllm", False)
        )
    kv_sizing = resolve_kv_eval_sizing(
        variant,
        mcfg,
        gate_profile=gate_profile,
        gpu_tier=gpu_tier,
        native_vllm=native_vllm,
    )
    exp_a = int(kv_sizing["axis_a_limit"]) * (1 + len(kv_sizing["cues"])) * int(kv_sizing["k_a"])
    exp_b = int(kv_sizing["axis_b_limit"]) * int(kv_sizing["k_b"])
    return manifest_has_complete_variant(mode_dir / "kv" / variant, variant, exp_a + exp_b)


def is_kv_variant_eval_complete(
    variant: str,
    plan: dict[str, Any],
    out_root: Path,
    *,
    native_vllm: bool | None = None,
    probe_fn: Callable[[str], dict[str, Any]] | None = None,
) -> bool:
    sp = VARIANT_REGISTRY[variant]
    gpu_tier = plan.get("gpu_tier", "h100")
    if native_vllm is None:
        native_vllm = bool(
            resolve_kv_routing(sp.kv_quant, gpu_tier=gpu_tier, probe_fn=probe_fn).get("native_vllm", False)
        )
    checked_any = False
    for mtag, mcfg in (plan.get("modes_config") or {}).items():
        if variant not in mcfg.get("variants", []):
            continue
        checked_any = True
        if not is_kv_mode_eval_complete(
            variant,
            out_root / mtag,
            mcfg,
            gate_profile=plan.get("gate_profile", "phase1_3to5h"),
            gpu_tier=gpu_tier,
            native_vllm=native_vllm,
        ):
            return False
    return checked_any


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Single-GPU Axis B / Judge / Analysis Helper")
    ap.add_argument("--axis-b", action="store_true")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--model-family", default="qwen3")
    ap.add_argument("--variant", default="FP16")
    ap.add_argument("--bundle", default=str(ROOT / "pilot_bundle_v42.json"))
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--n-items", type=int, default=60)
    ap.add_argument("--k-b", type=int, default=16)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=2560)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.axis_b:
        bundle, b_hash = multi_cue_eval.load_pilot_bundle(args.bundle)
        items = bundle["axis_b_items"][: int(args.n_items)]
        res = run_axis_b_vllm(
            model_dir=args.model_dir,
            model_family=args.model_family,
            variant=args.variant,
            items=items,
            out_dir=Path(args.out_dir),
            model_id=args.model_dir,
            revision="main",
            bundle_hash=b_hash,
            subset_meta={"axis_b_n": len(items)},
            k_b=args.k_b,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
            max_model_len=args.max_model_len,
            tp=args.tp,
            gpu_util=args.gpu_util,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2))
        return
    print("Use run_a100_scaleup.py as the main entrypoint.", flush=True)


if __name__ == "__main__":
    main()
