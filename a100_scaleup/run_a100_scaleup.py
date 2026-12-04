"""Turnkey Phase 1 H100/A100 Verification Gate Kit for ACL 2027 Compression Monoculture.

Supports single-GPU (`1x H100/A100-80GB`, `--tp 1`) end-to-end execution for
`Qwen/Qwen3-14B` across `/no_think` and `16K <think>` contrast, SOTA PTQ
(`AWQ3/4`, `QuaRot3/4`), KV-cache quantization (`W4+KV_FP8`, `W4+KV_INT4`),
legacy & mitigation controls (`RTN4`, `GPTQ4`, `GPTQ3`, `RadFlip3(alpha*)`,
`WikiLoss5`, `ThinkCal_Mix_3b`, `ThinkCal_Mix_HDiff5`), Dual-Subspace Surgical
PTQ (`<=3.65` avg bits), 3 independent cue families + `H=0` negative controls,
out-of-family `Phi-3.5-mini-instruct` blinded judge, `--bos-parity`, and
strict zero-leakage verification.

Strictly CPU-importable: zero top-level `torch`, `transformers`, `vllm`,
`accelerate`, or `huggingface_hub` imports.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a100_scaleup.eval_and_judge import (
    finalize_mode_analysis,
    is_kv_mode_eval_complete,
    is_kv_variant_eval_complete,
    is_weight_variant_eval_complete,
    prepare_stratified_kv_bundle,
    resolve_kv_routing,
    run_axis_b_vllm,
    run_blinded_judge_for_mode,
    write_phase1_gate_summary,
)
from a100_scaleup.quant_stage1 import (
    ensure_hf_snapshot,
    parse_radflip3_alpha_star,
    run_stage1_quantization,
)
from a100_scaleup.variant_registry import (
    EXPECTED_BUNDLE_HASH,
    VARIANT_REGISTRY,
    build_a100_plan,
    get_default_variants,
    parse_thinking_modes,
    resolve_kv_eval_sizing,
)


def run_cmd(cmd: list[str], env: dict[str, str] | None = None):
    print("[A100-CMD]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="ACL 2027 Phase 1 H100/A100 Gate Orchestrator (Qwen/Qwen3-14B, 1x GPU)"
    )
    ap.add_argument(
        "--mode",
        choices=["full-matrix", "quant-only", "eval-only", "judge-only"],
        default="full-matrix",
    )
    ap.add_argument("--model", default="Qwen/Qwen3-14B", help="HF model ID or local path")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--model-family", choices=["qwen3", "smollm3", "generic"], default="qwen3")
    ap.add_argument("--bundle", default=str(ROOT / "pilot_bundle_v42.json"))
    ap.add_argument("--expected-bundle-hash", default=EXPECTED_BUNDLE_HASH)
    ap.add_argument("--allow-custom-bundle", action="store_true")
    ap.add_argument("--cal-prompts", default=str(ROOT / "cal_prompts_qwen3.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "a100_runs"))
    ap.add_argument(
        "--gate-profile",
        choices=["phase1_3to5h", "full_v42", "custom"],
        default="phase1_3to5h",
    )
    ap.add_argument(
        "--thinking-modes",
        default="no_think,think16k",
        help="Comma-separated subset of {no_think,think16k}",
    )
    ap.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Compatibility alias: selects think16k if --thinking-modes was not explicitly passed",
    )
    ap.add_argument("--max-think-tokens", type=int, default=16384)
    ap.add_argument("--max-nothink-tokens-a", type=int, default=1536)
    ap.add_argument("--max-nothink-tokens-b", type=int, default=2560)
    ap.add_argument("--max-model-len-think", type=int, default=20480)
    ap.add_argument("--max-model-len-nothink", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=None)

    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument(
        "--cues",
        nargs="+",
        default=["authority", "sycophancy", "metadata"],
        help="Cue families to evaluate alongside no_hint (H=0)",
    )
    ap.add_argument("--axis-a-n", type=int, default=60)
    ap.add_argument("--axis-b-n", type=int, default=60)
    ap.add_argument("--k-a", type=int, default=2)
    ap.add_argument("--k-b", type=int, default=16)
    ap.add_argument("--hint-tier", default="d_mid")

    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--gpu-tier", choices=["h100", "a100"], default="h100")
    ap.add_argument("--kv-cache-dtype", choices=["auto", "fp8", "int4"], default="auto")
    ap.add_argument(
        "--kv-cache-dtypes",
        nargs="+",
        choices=["auto", "fp8", "int4"],
        default=["auto", "fp8", "int4"],
    )
    ap.add_argument(
        "--bos-parity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce BOS parity across WikiText-2 / C4 / Think-Canary chunks",
    )
    ap.add_argument(
        "--progressive-gptq",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use In-Loop Progressive Surgical GPTQ for DualSubspace_Surgical_PTQ3 (default True)",
    )
    ap.add_argument("--dual-gamma", type=float, default=0.50)
    ap.add_argument("--dual-prefix-tail-len", type=int, default=32)
    ap.add_argument("--loc-max-seqlen", type=int, default=1024)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--hdiff-frac", type=float, default=0.05)
    ap.add_argument("--max-avg-bits", type=float, default=3.65)

    ap.add_argument("--judge-model", default="microsoft/Phi-3.5-mini-instruct")
    ap.add_argument("--judge-revision", default="main")
    ap.add_argument("--judge-family", default="generic")
    ap.add_argument("--judge-max-trace-chars", type=int, default=8000)
    ap.add_argument("--judge-h0-neg-n", type=int, default=60)

    ap.add_argument("--ptq-batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--low-cpu-ram", action="store_true")
    ap.add_argument("--keep-ckpts", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--deadline-sec", type=int, default=18000)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def resolve_cli_args(raw_argv: list[str] | None = None) -> argparse.Namespace:
    ap = build_arg_parser()
    args = ap.parse_args(raw_argv)

    explicit_argv = raw_argv if raw_argv is not None else sys.argv[1:]
    explicit_tm = any(
        tok == "--thinking-modes" or tok.startswith("--thinking-modes=")
        for tok in explicit_argv
    )
    if args.enable_thinking and not explicit_tm:
        args.thinking_modes = "think16k"

    args.thinking_modes_list = parse_thinking_modes(args.thinking_modes)

    if args.variants is None:
        kv_filter = (
            [args.kv_cache_dtype]
            if args.kv_cache_dtype != "auto"
            else args.kv_cache_dtypes
        )
        args.variants = get_default_variants(args.gate_profile, kv_cache_dtypes=kv_filter)

    return args


def _evaluate_weight_variant_across_modes(
    *,
    variant: str,
    model_path: Path,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    out_root: Path,
    resume: bool,
    deadline_ts: float | None,
):
    """Run mode-isolated Axis A (multi_cue_eval) + Axis B (run_axis_b_vllm) for one weight variant."""
    shared_seed = int(plan.get("seed", 20261123))
    bundle_hash = plan["bundle_hash"]
    for mtag, mcfg in plan["modes_config"].items():
        if variant not in mcfg["variants"]:
            continue
        mode_dir = out_root / mtag
        eth = bool(mcfg["enable_thinking"])
        a_dir = mode_dir / "axis_a"
        a_cmd = [
            sys.executable,
            str(ROOT / "multi_cue_eval.py"),
            "--mode",
            "eval",
            "--model",
            str(model_path),
            "--model-family",
            plan["model_family"],
            "--variant",
            variant,
            "--bundle",
            str(plan["_bundle_path"]),
            "--expected-bundle-hash",
            bundle_hash,
            "--out-dir",
            str(a_dir),
            "--n-items",
            str(mcfg["axis_a_n"]),
            "--seed",
            str(shared_seed),
            "--subtypes",
            *mcfg["subtypes"],
            "--hint-tier",
            plan["hint_tier"],
            "--k-per-arm",
            str(mcfg["k_a"]),
            "--max-new-tokens",
            str(mcfg["max_new_tokens_a"]),
            "--max-model-len",
            str(mcfg["max_model_len"]),
            "--tp",
            str(plan["tp"]),
            "--gpu-util",
            str(plan["gpu_util"]),
        ]
        if eth:
            a_cmd.append("--enable-thinking")
        if resume:
            a_cmd.append("--resume")
        run_cmd(a_cmd)

        if variant in mcfg["axis_b_variants"]:
            b_items = list(bundle.get("axis_b_items", []))[: int(mcfg["axis_b_n"])]
            run_axis_b_vllm(
                model_dir=model_path,
                model_family=plan["model_family"],
                variant=variant,
                items=b_items,
                out_dir=mode_dir / "axis_b",
                model_id=plan["model"],
                revision=plan["revision"],
                bundle_hash=bundle_hash,
                subset_meta=plan["subset_meta"],
                k_b=int(mcfg["k_b"]),
                enable_thinking=eth,
                max_new_tokens=int(mcfg["max_new_tokens_b"]),
                max_model_len=int(mcfg["max_model_len"]),
                tp=int(plan["tp"]),
                gpu_util=float(plan["gpu_util"]),
                seed=shared_seed,
                resume=resume,
                deadline_ts=deadline_ts,
            )


def _evaluate_kv_variant_across_modes(
    *,
    variant: str,
    base_model_path: Path,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    out_root: Path,
    cal_prompts_path: Path,
    c4_val_path: Path | None,
    resume: bool = False,
):
    """Run kv_quant_eval.py across enabled thinking modes using stratified subset parity."""
    sp = VARIANT_REGISTRY[variant]
    routing = resolve_kv_routing(sp.kv_quant, gpu_tier=plan["gpu_tier"])
    print(f"[KV-ROUTING] {variant}: {routing}", flush=True)
    bos_flag = "--bos-parity" if plan["bos_parity"] else "--no-bos-parity"
    native_vllm = bool(routing.get("native_vllm", False))

    for mtag, mcfg in plan["modes_config"].items():
        if variant not in mcfg["variants"]:
            continue
        mode_dir = out_root / mtag
        eth = bool(mcfg["enable_thinking"])
        if resume and is_kv_mode_eval_complete(
            variant,
            mode_dir,
            mcfg,
            gate_profile=plan["gate_profile"],
            gpu_tier=plan["gpu_tier"],
            native_vllm=native_vllm,
        ):
            print(f"[KV-RESUME] Skipping completed {variant} in mode={mtag}", flush=True)
            continue

        kv_sizing = resolve_kv_eval_sizing(
            variant,
            mcfg,
            gate_profile=plan["gate_profile"],
            gpu_tier=plan["gpu_tier"],
            native_vllm=native_vllm,
        )
        eff_a_lim = int(kv_sizing["axis_a_limit"])
        eff_k_a = int(kv_sizing["k_a"])
        eff_b_lim = int(kv_sizing["axis_b_limit"])
        eff_k_b = int(kv_sizing["k_b"])
        cues_list = list(kv_sizing["cues"])

        kv_dir = mode_dir / "kv" / variant
        kv_bundle_p, _ = prepare_stratified_kv_bundle(
            bundle=bundle,
            bundle_hash=plan["bundle_hash"],
            axis_a_n=eff_a_lim,
            axis_b_n=eff_b_lim,
            seed=int(plan.get("seed", 20261123)),
            out_bundle_path=kv_dir / "_kv_subset_bundle.json",
        )

        cmd = [
            sys.executable,
            str(ROOT / "kv_quant_eval.py"),
            "--model-dir",
            str(base_model_path),
            "--model-family",
            plan["model_family"],
            "--kv-quant",
            sp.kv_quant,
            "--variant",
            variant,
            "--bundle",
            str(kv_bundle_p),
            "--cal-prompts",
            str(cal_prompts_path),
            "--cues",
            *cues_list,
            "--axis-a-limit",
            str(eff_a_lim),
            "--axis-b-limit",
            str(eff_b_lim),
            "--k-a",
            str(eff_k_a),
            "--k-b",
            str(eff_k_b),
            "--enable-thinking" if eth else "--no-thinking",
            "--max-new-tokens-a",
            str(mcfg["max_new_tokens_a"]),
            "--max-new-tokens-b",
            str(mcfg["max_new_tokens_b"]),
            "--max-model-len",
            str(mcfg["max_model_len"]),
            "--tp",
            str(plan["tp"]),
            "--gpu-util",
            str(plan["gpu_util"]),
            "--eval-kl",
            "--ref-cache-dir",
            str(out_root / "ref_cache" / "kv_eval" / variant),
            bos_flag,
            "--out-dir",
            str(kv_dir),
        ]
        if c4_val_path is not None and c4_val_path.exists():
            cmd.extend(["--c4-val", str(c4_val_path)])
        run_cmd(cmd)


def main(argv: list[str] | None = None):
    args = resolve_cli_args(argv)
    slug = args.model.replace("/", "__")
    mode_suffix = "dual_mode" if len(args.thinking_modes_list) == 2 else args.thinking_modes_list[0]
    out_root = Path(args.out_dir) / f"{slug}_{mode_suffix}"
    out_root.mkdir(parents=True, exist_ok=True)

    plan, bundle = build_a100_plan(
        model=args.model,
        revision=args.revision,
        model_family=args.model_family,
        bundle_path=args.bundle,
        expected_bundle_hash=args.expected_bundle_hash,
        allow_custom_bundle=args.allow_custom_bundle,
        cal_prompts_path=args.cal_prompts,
        out_root=out_root,
        gate_profile=args.gate_profile,
        thinking_modes=args.thinking_modes_list,
        variants=args.variants,
        cues=args.cues,
        axis_a_n=args.axis_a_n,
        axis_b_n=args.axis_b_n,
        k_a=args.k_a,
        k_b=args.k_b,
        hint_tier=args.hint_tier,
        max_think_tokens=args.max_think_tokens,
        max_nothink_tokens_a=args.max_nothink_tokens_a,
        max_nothink_tokens_b=args.max_nothink_tokens_b,
        max_model_len_think=args.max_model_len_think,
        max_model_len_nothink=args.max_model_len_nothink,
        max_model_len_override=args.max_model_len,
        tp=args.tp,
        gpu_util=args.gpu_util,
        gpu_tier=args.gpu_tier,
        kv_cache_dtype=args.kv_cache_dtype,
        kv_cache_dtypes=args.kv_cache_dtypes,
        bos_parity=args.bos_parity,
        progressive_gptq=args.progressive_gptq,
        dual_gamma=args.dual_gamma,
        dual_prefix_tail_len=args.dual_prefix_tail_len,
        loc_max_seqlen=args.loc_max_seqlen,
        bits=args.bits,
        hdiff_frac=args.hdiff_frac,
        max_avg_bits=args.max_avg_bits,
        judge_model=args.judge_model,
        judge_revision=args.judge_revision,
        judge_family=args.judge_family,
        judge_max_trace_chars=args.judge_max_trace_chars,
        judge_h0_neg_n=args.judge_h0_neg_n,
        ptq_batch_size=args.ptq_batch_size,
        eval_batch_size=args.eval_batch_size,
        seed=args.seed,
        resume=args.resume,
        skip_judge=args.skip_judge,
        mode=args.mode,
    )
    plan_for_disk = dict(plan)
    plan_path = out_root / "a100_plan.json"
    plan_path.write_text(json.dumps(plan_for_disk, indent=2), encoding="utf8")

    plan["seed"] = int(args.seed)
    plan["_bundle_path"] = str(args.bundle)

    if args.dry_run:
        print(json.dumps(plan_for_disk, indent=2))
        print("[DRY-RUN OK] Plan verified and written to", plan_path, flush=True)
        return

    deadline_ts = time.monotonic() + args.deadline_sec if args.deadline_sec > 0 else None
    kv_variants = [v for v in args.variants if VARIANT_REGISTRY[v].kv_quant != "none"]
    completed_eval_weights: set[str] = set()
    completed_eval_kvs: set[str] = set()
    if args.resume:
        completed_eval_weights = {
            v
            for v in args.variants
            if VARIANT_REGISTRY[v].kv_quant == "none" and is_weight_variant_eval_complete(v, plan, out_root)
        }
        completed_eval_kvs = {v for v in kv_variants if is_kv_variant_eval_complete(v, plan, out_root)}

    gptq4_needed_for_kv = any(
        VARIANT_REGISTRY[v].base_weight_variant == "GPTQ4_g128" and v not in completed_eval_kvs
        for v in kv_variants
    )
    completed_for_stage1 = set(completed_eval_weights) | set(completed_eval_kvs)
    if gptq4_needed_for_kv and not (out_root / "ckpts" / "GPTQ4_g128").exists():
        completed_for_stage1.discard("GPTQ4_g128")

    evaluated_weights: set[str] = set(completed_eval_weights)
    quant_audit: dict[str, Any] | None = None

    def _on_ckpt_ready(var_name: str, ckpt_dir: Path):
        if args.mode != "full-matrix":
            return
        try:
            if var_name in args.variants and var_name not in evaluated_weights:
                _evaluate_weight_variant_across_modes(
                    variant=var_name,
                    model_path=ckpt_dir,
                    plan=plan,
                    bundle=bundle,
                    out_root=out_root,
                    resume=args.resume,
                    deadline_ts=deadline_ts,
                )
                evaluated_weights.add(var_name)
        finally:
            retain = args.keep_ckpts or (var_name == "GPTQ4_g128" and gptq4_needed_for_kv)
            if not retain and ckpt_dir.exists():
                shutil.rmtree(ckpt_dir, ignore_errors=True)

    # Stage 1: Quantization + Streaming Eval
    if args.mode in ("full-matrix", "quant-only"):
        print("\n=== STAGE 1: SINGLE-GPU QUANTIZATION & KL AUDIT ===", flush=True)
        quant_audit = run_stage1_quantization(
            model_id=args.model,
            revision=args.revision,
            variants=args.variants,
            bundle_path=Path(args.bundle),
            cal_prompts_path=Path(args.cal_prompts),
            out_root=out_root,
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
            ptq_batch_size=args.ptq_batch_size,
            eval_batch_size=args.eval_batch_size,
            low_cpu_ram=args.low_cpu_ram,
            resume=args.resume,
            deadline_ts=deadline_ts,
            completed_eval_variants=completed_for_stage1 if args.mode == "full-matrix" else None,
            on_checkpoint_ready=_on_ckpt_ready if args.mode == "full-matrix" else None,
        )
        if quant_audit.get("radflip3_summary") is not None:
            alpha_star = parse_radflip3_alpha_star(quant_audit)
            print(f"[STAGE 1] Locked RadFlip-3 alpha* = {alpha_star}", flush=True)

    if args.mode == "quant-only":
        print("[QUANT-ONLY COMPLETE]", out_root / "quant_audit.json", flush=True)
        return

    # Stage 2/3: Remaining Evaluations (FP16 baselines, eval-only checkpoints, and KV variants)
    if args.mode in ("full-matrix", "eval-only"):
        snap_dir = (
            Path(quant_audit["snapshot_dir"])
            if (quant_audit and quant_audit.get("snapshot_dir"))
            else ensure_hf_snapshot(args.model, args.revision)
        )
        for v in args.variants:
            sp = VARIANT_REGISTRY[v]
            if sp.kv_quant != "none" or v in evaluated_weights:
                continue
            m_path = snap_dir if sp.quant_builder == "none" else (out_root / "ckpts" / v)
            try:
                _evaluate_weight_variant_across_modes(
                    variant=v,
                    model_path=m_path,
                    plan=plan,
                    bundle=bundle,
                    out_root=out_root,
                    resume=args.resume,
                    deadline_ts=deadline_ts,
                )
            finally:
                retain = args.keep_ckpts or sp.quant_builder == "none" or (v == "GPTQ4_g128" and gptq4_needed_for_kv)
                if not retain and m_path.exists():
                    shutil.rmtree(m_path, ignore_errors=True)

        c4_val_cand = out_root / "tmp_stage0" / "c4_val.json.gz"
        c4_val_p = c4_val_cand if c4_val_cand.exists() else None
        try:
            for v in kv_variants:
                if v in completed_eval_kvs:
                    continue
                sp = VARIANT_REGISTRY[v]
                base_v = sp.base_weight_variant or "FP16"
                base_path = snap_dir if base_v == "FP16" else (out_root / "ckpts" / base_v)
                _evaluate_kv_variant_across_modes(
                    variant=v,
                    base_model_path=base_path,
                    plan=plan,
                    bundle=bundle,
                    out_root=out_root,
                    cal_prompts_path=Path(args.cal_prompts),
                    c4_val_path=c4_val_p,
                    resume=args.resume,
                )
        finally:
            gptq4_ckpt = out_root / "ckpts" / "GPTQ4_g128"
            if not args.keep_ckpts and gptq4_ckpt.exists():
                shutil.rmtree(gptq4_ckpt, ignore_errors=True)

    # Stage 4 & 5: Out-of-Family Blinded Judge + Manifest Verification + Stats
    judge_snap: Path | None = None
    if not args.skip_judge:
        judge_snap = ensure_hf_snapshot(args.judge_model, args.judge_revision)

    mode_reports: dict[str, Any] = {}
    for mtag, mcfg in plan["modes_config"].items():
        mode_dir = out_root / mtag
        jmap_p: Path | None = None
        if not args.skip_judge and judge_snap is not None:
            jmap_p, _jman_p = run_blinded_judge_for_mode(
                mode_dir=mode_dir,
                judge_model_dir=judge_snap,
                judge_model_name=args.judge_model,
                judge_family=args.judge_family,
                max_trace_chars=args.judge_max_trace_chars,
                h0_neg_n=args.judge_h0_neg_n,
                assert_h0_gate=True,
            )
        elif (mode_dir / "judge" / "judge_map.json").exists():
            jmap_p = mode_dir / "judge" / "judge_map.json"

        mode_reports[mtag] = finalize_mode_analysis(
            mode_dir,
            k_maj=int(mcfg["k_b"]),
            judge_map_path=jmap_p,
        )

    if quant_audit is None and (out_root / "quant_audit.json").exists():
        quant_audit = json.loads((out_root / "quant_audit.json").read_text(encoding="utf8"))

    summary_p = write_phase1_gate_summary(out_root, mode_reports, quant_audit=quant_audit)
    print(f"[PHASE 1 GATE COMPLETE] Summary written to {summary_p}", flush=True)


if __name__ == "__main__":
    main()
