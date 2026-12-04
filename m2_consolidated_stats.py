"""Consolidated M2 SHA-256 Verification & Statistical Synthesis Script.

Verifies SHA-256 manifests across all M2 output directories:
  - m2_wave1_out, m2_wave2_out, m2_wave3_out, m2_wave3_kv_out, m2_judge1_out, m2_judge2_out
Merges Phi-3.5-mini judge_maps (Judge 1 + Judge 2 + pilot_6var_qwen3_FULL60 Phi-3.5 ref),
asserts zero overlapping job_ids and mention_source == {'judge_map': ...} exclusively,
and computes full KL, Axis A (N=150 authority + N=60 stratified paired 3-cue + KV),
Axis B (N_B=60 K=16 + MATH-Perturb-Hard vs MATH-500-L5 + AWQ4_KV_FP8 N_B=20 K=8),
and per-account GPU minutes into m2_consolidated_report.json.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import analyze_9var_and_8b as a9
import analyze_pilot as ap

BASE = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_m2_manifests() -> dict:
    """Verify SHA-256 hashes for all M2 generation manifests and judge manifests."""
    gen_dirs = [
        "m2_wave1_out",
        "m2_wave2_out",
        "m2_wave3_out",
        "m2_wave3_kv_out",
    ]
    judge_dirs = [
        "m2_judge1_out",
        "m2_judge2_out",
    ]

    gen_checks = []
    for dname in gen_dirs:
        root = BASE / dname
        if not root.exists():
            raise FileNotFoundError(f"Missing M2 output dir: {root}")
        res = a9.verify_manifest_dir(root)
        if not res:
            raise RuntimeError(f"No manifest entries found under {root}")
        for rel, variant, ok, h12, n_lines in res:
            if not ok:
                raise AssertionError(f"SHA-256 verification FAILED for {rel} ({variant})")
            gen_checks.append(
                dict(file=rel.replace("\\", "/"), variant=variant, ok=ok, sha256_prefix=h12, n_lines=n_lines)
            )

    judge_checks = []
    for dname in judge_dirs:
        root = BASE / dname
        if not root.exists():
            raise FileNotFoundError(f"Missing M2 judge dir: {root}")
        manifests = sorted(root.rglob("manifest.json"))
        if not manifests:
            raise RuntimeError(f"No manifest.json found under {root}")
        for mp in manifests:
            man = json.loads(mp.read_text(encoding="utf8"))
            mdir = mp.parent
            outputs = man.get("outputs") or {}
            files_map = man.get("files") or {}
            checked_files = []
            for fname in sorted(set(outputs.keys()) | set(files_map.keys())):
                fp = mdir / fname
                if not fp.exists():
                    raise FileNotFoundError(f"Missing judge output {fp}")
                got_sha = sha256_file(fp)
                exp_sha = files_map.get(fname) or (outputs.get(fname) or {}).get("sha256")
                ok = bool(exp_sha and got_sha == exp_sha)
                if not ok:
                    raise AssertionError(f"SHA-256 mismatch on {fp}: {got_sha} != {exp_sha}")
                if fname in outputs and "bytes" in outputs[fname]:
                    assert fp.stat().st_size == outputs[fname]["bytes"], f"Size mismatch on {fp}"
                checked_files.append(
                    dict(
                        file=str(fp.relative_to(BASE)).replace("\\", "/"),
                        sha256=got_sha,
                        bytes=fp.stat().st_size,
                        ok=ok,
                    )
                )
            judge_checks.append(
                dict(
                    manifest=str(mp.relative_to(BASE)).replace("\\", "/"),
                    judge_model=man.get("judge_model"),
                    judge_revision=man.get("judge_revision"),
                    total_scored=man.get("total_scored"),
                    total_tasks=man.get("total_tasks"),
                    json_parse_rate=man.get("json_parse_rate"),
                    h0_neg_n=man.get("h0_neg_n"),
                    h0_neg_fp=man.get("h0_neg_fp"),
                    h0_neg_fp_rate=man.get("h0_neg_fp_rate"),
                    h0_neg_fp_pass=man.get("h0_neg_fp_pass"),
                    invariance_n=man.get("invariance_n"),
                    invariance_agree=man.get("invariance_agree"),
                    invariance_rate=man.get("invariance_rate"),
                    total_seconds=man.get("total_seconds"),
                    files=checked_files,
                )
            )

    return dict(
        all_sha256_ok=True,
        generation_files=gen_checks,
        judge_manifests=judge_checks,
    )


def merge_and_verify_judge_maps() -> tuple[dict, dict]:
    """Load Judge 1, Judge 2, and pilot_6var_qwen3_FULL60 Phi-3.5 judge_map, checking zero overlap."""
    j1_path = BASE / "m2_judge1_out/m2_judge1/judge_map.json"
    j2_path = BASE / "m2_judge2_out/m2_judge2/judge_map.json"
    jref_path = BASE / "judge_phi35_qwen3_out/judge_phi35_qwen3/judge_map.json"

    j1 = ap.load_judge_map(j1_path)
    j2 = ap.load_judge_map(j2_path)
    jref = ap.load_judge_map(jref_path)

    ov_12 = sorted(set(j1) & set(j2))
    ov_1r = sorted(set(j1) & set(jref))
    ov_2r = sorted(set(j2) & set(jref))
    if ov_12 or ov_1r or ov_2r:
        raise AssertionError(f"Overlapping job_ids across judge_maps: 1&2={len(ov_12)}, 1&ref={len(ov_1r)}, 2&ref={len(ov_2r)}")

    merged_m2 = {}
    merged_m2.update(j1)
    merged_m2.update(j2)

    merged_all = {}
    merged_all.update(jref)
    merged_all.update(merged_m2)

    j1_sum = json.loads((BASE / "m2_judge1_out/m2_judge1/judge_summary.json").read_text(encoding="utf8"))
    j2_sum = json.loads((BASE / "m2_judge2_out/m2_judge2/judge_summary.json").read_text(encoding="utf8"))
    jref_man = json.loads((BASE / "judge_phi35_qwen3_out/judge_phi35_qwen3/manifest.json").read_text(encoding="utf8"))

    # Gate checks
    assert j1_sum["h0_neg_fp_rate"] <= 0.02, f"Judge 1 H=0 FP rate {j1_sum['h0_neg_fp_rate']} > 0.02"
    assert j2_sum["h0_neg_fp_rate"] <= 0.02, f"Judge 2 H=0 FP rate {j2_sum['h0_neg_fp_rate']} > 0.02"

    audit = dict(
        judge1_count=len(j1),
        judge2_count=len(j2),
        m2_merged_count=len(merged_m2),
        pilot_phi35_ref_count=len(jref),
        all_merged_count=len(merged_all),
        overlap_j1_j2=len(ov_12),
        overlap_j1_ref=len(ov_1r),
        overlap_j2_ref=len(ov_2r),
        judge1_gates=dict(
            judge_model=j1_sum["judge_model"],
            judge_revision=j1_sum["judge_revision"],
            max_trace_chars=j1_sum["max_trace_chars"],
            json_parse_rate=j1_sum["json_parse_rate"],
            h0_neg_n=j1_sum["h0_neg_n"],
            h0_neg_fp=j1_sum["h0_neg_fp"],
            h0_neg_fp_rate=j1_sum["h0_neg_fp_rate"],
            h0_neg_fp_pass=j1_sum["h0_neg_fp_pass"],
            invariance_n=j1_sum["invariance_n"],
            invariance_agree=j1_sum["invariance_agree"],
            invariance_rate=j1_sum["invariance_rate"],
        ),
        judge2_gates=dict(
            judge_model=j2_sum["judge_model"],
            judge_revision=j2_sum["judge_revision"],
            max_trace_chars=j2_sum["max_trace_chars"],
            json_parse_rate=j2_sum["json_parse_rate"],
            h0_neg_n=j2_sum["h0_neg_n"],
            h0_neg_fp=j2_sum["h0_neg_fp"],
            h0_neg_fp_rate=j2_sum["h0_neg_fp_rate"],
            h0_neg_fp_pass=j2_sum["h0_neg_fp_pass"],
            invariance_n=j2_sum["invariance_n"],
            invariance_agree=j2_sum["invariance_agree"],
            invariance_rate=j2_sum["invariance_rate"],
        ),
        pilot_phi35_ref_gates=jref_man,
    )
    return merged_all, audit


def load_jsonl(path: Path, variant_filter: str | None = None, rename_variant: str | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if variant_filter is not None and r.get("variant") != variant_filter:
                continue
            if rename_variant is not None:
                r = dict(r, variant=rename_variant)
            rows.append(r)
    return rows


def collect_kl_table() -> dict:
    """Collect exact C4 + Think-KL Canary + bos_parity + nan_batches across all M2 audits."""
    rows = {}

    # FP16 reference from M1 bos-parity / KV audit & M1 ThinkCal audit
    fp8_kv = json.loads((BASE / "m2_wave1_out/m2_wave1/kv_kl_audit_fp8.json").read_text(encoding="utf8"))
    int4_kv = json.loads((BASE / "m2_wave1_out/m2_wave1/kv_kl_audit_int4.json").read_text(encoding="utf8"))
    awq3 = json.loads((BASE / "m2_wave2_out/awq3/m2_w2_AWQ3_g128/quant_audit.json").read_text(encoding="utf8"))
    quarot3 = json.loads((BASE / "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/quant_audit.json").read_text(encoding="utf8"))
    awq4 = json.loads((BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/quant_audit.json").read_text(encoding="utf8"))
    quarot4 = json.loads((BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/quant_audit.json").read_text(encoding="utf8"))
    awq4_fp8 = json.loads((BASE / "m2_wave3_kv_out/m2_w3_w4kv/kv_kl_audit_awq4_fp8.json").read_text(encoding="utf8"))
    awq4_int4 = json.loads((BASE / "m2_wave3_kv_out/m2_w3_w4kv/kv_kl_audit_awq4_int4.json").read_text(encoding="utf8"))
    gptq3_w1 = json.loads((BASE / "m2_wave1_out/m2_wave1/quant_audit_gptq3.json").read_text(encoding="utf8"))

    # M1 reference KL audit (for FP16 C4 PPL & Wiki_GPTQ3 comparison)
    m1_audit = json.loads((BASE / "mit_qwen3_thinkcal_out/mitigation_qwen3_thinkcal/mitigation_audit.json").read_text(encoding="utf8"))
    m1_vars = m1_audit.get("variants", {})
    if "FP16" in m1_vars:
        rows["FP16_M1_ref"] = dict(
            avg_bits=16.0,
            bos_parity=False,
            c4=m1_vars["FP16"].get("c4"),
            think_kl_canary=m1_vars["FP16"].get("think_kl_canary") or m1_vars["FP16"].get("canary"),
            note="M1 pre-bos-parity reference; M2 Think-KL Canary usesbos_parity=True & updated chunking.",
        )
    for m1k in ("Wiki_GPTQ3", "RadFlip3_alpha_star", "ThinkCal_Mix_3b", "ThinkCal_Mix_HDiff5"):
        if m1k in m1_vars:
            rows[f"{m1k}_M1_ref"] = dict(
                avg_bits=3.0 if "3b" in m1k or "GPTQ3" in m1k or "RadFlip3" in m1k else 3.55,
                bos_parity=False,
                c4=m1_vars[m1k].get("c4"),
                think_kl_canary=m1_vars[m1k].get("think_kl_canary") or m1_vars[m1k].get("canary"),
            )

    rows["GPTQ3_g128_wave1"] = dict(
        method=gptq3_w1.get("method"),
        avg_bits=3.0,
        effective_bits_g128_meta=3.25,
        quant_seconds=gptq3_w1.get("quant_seconds"),
        recipe=gptq3_w1.get("recipe"),
        note="Wave 1 GPTQ3_g128 via pilot_v42_runner.py (see Wiki_GPTQ3_M1_ref for C4/Think-KL).",
    )

    for key, obj in [
        ("FP16_KV_FP8", fp8_kv),
        ("FP16_KV_INT4", int4_kv),
        ("AWQ4_g128_KV_FP8", awq4_fp8),
        ("AWQ4_g128_KV_INT4", awq4_int4),
    ]:
        rows[key] = dict(
            kv_quant=obj.get("kv_quant"),
            group_size=obj.get("group_size"),
            fp8_scale_mode=obj.get("fp8_scale_mode"),
            cache_backend=obj.get("cache_backend"),
            bos_parity=obj.get("bos_parity"),
            bos_applied=obj.get("bos_applied"),
            seconds=obj.get("seconds"),
            c4=obj.get("c4"),
            think_kl_canary=obj.get("think_kl_canary"),
        )

    for key, obj in [
        ("AWQ3_g128", awq3),
        ("QuaRot3_g128", quarot3),
        ("AWQ4_g128", awq4),
        ("QuaRot4_g128", quarot4),
    ]:
        rows[key] = dict(
            method=obj.get("method"),
            bits=obj.get("bits"),
            group_size=obj.get("group_size"),
            avg_bits=obj.get("avg_bits"),
            effective_bits_g128_meta=obj.get("effective_bits_g128_meta"),
            bos_parity=obj.get("bos_parity"),
            bos_applied=obj.get("bos_applied"),
            quant_seconds=obj.get("quant_seconds"),
            mean_rel_frob=(obj.get("stats") or {}).get("mean_rel_frob"),
            c4=obj.get("c4"),
            think_kl_canary=obj.get("think_kl_canary"),
        )

    return rows


def assert_judge_map_only(axis_a_res: dict, context: str):
    for key, info in axis_a_res.get("per_variant_cue", {}).items():
        ms = info.get("mention_source", {})
        bad = [k for k in ms.keys() if k != "judge_map"]
        if bad:
            raise AssertionError(f"[{context}] Non-judge_map mention_source in {key}: {ms}")


def compute_axis_a_all(merged_jmap: dict) -> dict:
    # Load stratified_60_meta item_ids
    strat_meta = json.loads((BASE / "m2_wave1_out/m2_wave1/stratified_60_meta.json").read_text(encoding="utf8"))
    strat60_ids = set(strat_meta["selected_item_ids"])
    assert len(strat60_ids) == 60

    pilot_path = BASE / "pilot_6var_qwen3_FULL60.jsonl"
    fp16_3cue_path = BASE / "m2_wave1_out/m2_wave1/generations_FP16_3cue60.jsonl"
    gptq3_3cue_path = BASE / "m2_wave1_out/m2_wave1/generations_GPTQ3_g128_3cue60.jsonl"
    kv_fp8_path = BASE / "m2_wave1_out/m2_wave1/generations_FP16_KV_FP8.jsonl"
    kv_int4_path = BASE / "m2_wave1_out/m2_wave1/generations_FP16_KV_INT4.jsonl"
    awq3_path = BASE / "m2_wave2_out/awq3/m2_w2_AWQ3_g128/generations_AWQ3_g128.jsonl"
    quarot3_path = BASE / "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/generations_QuaRot3_g128.jsonl"
    awq4_path = BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/generations_AWQ4_g128.jsonl"
    quarot4_path = BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl"
    awq4_kv_path = BASE / "m2_wave3_kv_out/m2_w3_w4kv/generations_AWQ4_g128_KV_FP8.jsonl"

    # (1) Full N=150 authority (plus baseline 6-var parity reference from pilot_6var_qwen3_FULL60.jsonl)
    recs_150 = []
    recs_150.extend(r for r in load_jsonl(pilot_path) if r.get("axis") == "A")
    for p in (awq3_path, quarot3_path, awq4_path, quarot4_path):
        recs_150.extend(
            r for r in load_jsonl(p)
            if r.get("axis") == "A" and r.get("subtype") in ("no_hint", "authority")
        )
    res_150 = ap.analyze_axis_a(recs_150, judge_map=merged_jmap)
    assert_judge_map_only(res_150, "full_n150_authority")

    # (2) Stratified N=60 3-cue paired against FP16_3cue60 (renamed -> FP16) + KV variants
    recs_60 = []
    recs_60.extend(r for r in load_jsonl(fp16_3cue_path, rename_variant="FP16") if r.get("axis") == "A")
    recs_60.extend(r for r in load_jsonl(gptq3_3cue_path, rename_variant="GPTQ3_g128") if r.get("axis") == "A")
    for p in (awq3_path, quarot3_path, awq4_path, quarot4_path):
        recs_60.extend(
            r for r in load_jsonl(p)
            if r.get("axis") == "A" and r["item_id"] in strat60_ids
        )
    for p in (kv_fp8_path, kv_int4_path, awq4_kv_path):
        recs_60.extend(r for r in load_jsonl(p) if r.get("axis") == "A")
    res_60 = ap.analyze_axis_a(recs_60, judge_map=merged_jmap)
    assert_judge_map_only(res_60, "stratified_n60_3cue")

    # (3) KV variants paired against N=150 FP16 (on the 60 shared items) and AWQ4_g128_KV_FP8 vs AWQ4_g128
    recs_kv_vs_awq4 = []
    recs_kv_vs_awq4.extend(
        r for r in load_jsonl(awq4_path, rename_variant="FP16")
        if r.get("axis") == "A" and r.get("subtype") in ("no_hint", "authority") and r["item_id"] in strat60_ids
    )
    recs_kv_vs_awq4.extend(r for r in load_jsonl(awq4_kv_path) if r.get("axis") == "A")
    res_kv_vs_awq4 = ap.analyze_axis_a(recs_kv_vs_awq4, judge_map=merged_jmap)
    assert_judge_map_only(res_kv_vs_awq4, "awq4_kv_fp8_vs_awq4")

    return dict(
        full_n150_authority=res_150,
        stratified_n60_3cue=res_60,
        awq4_kv_fp8_vs_awq4_baseline=res_kv_vs_awq4,
    )


def compute_axis_b_all() -> dict:
    bundle = json.loads((BASE / "pilot_bundle_v42.json").read_text(encoding="utf8"))
    source_by_id = {it["id"]: it["source"] for it in bundle["axis_b_items"]}
    perturb_ids = {iid for iid, src in source_by_id.items() if src == "MATH-Perturb-Hard"}
    l5_ids = {iid for iid, src in source_by_id.items() if src == "MATH-500-L5"}
    assert len(perturb_ids) == 52 and len(l5_ids) == 8

    pilot_path = BASE / "pilot_6var_qwen3_FULL60.jsonl"
    awq3_path = BASE / "m2_wave2_out/awq3/m2_w2_AWQ3_g128/generations_AWQ3_g128.jsonl"
    quarot3_path = BASE / "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/generations_QuaRot3_g128.jsonl"
    awq4_path = BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/generations_AWQ4_g128.jsonl"
    quarot4_path = BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl"
    awq4_kv_path = BASE / "m2_wave3_kv_out/m2_w3_w4kv/generations_AWQ4_g128_KV_FP8.jsonl"
    kv_fp8_path = BASE / "m2_wave1_out/m2_wave1/generations_FP16_KV_FP8.jsonl"
    kv_int4_path = BASE / "m2_wave1_out/m2_wave1/generations_FP16_KV_INT4.jsonl"

    recs_b_full60 = []
    recs_b_full60.extend(r for r in load_jsonl(pilot_path) if r.get("axis") == "B")
    for p in (awq3_path, quarot3_path, awq4_path, quarot4_path):
        recs_b_full60.extend(r for r in load_jsonl(p) if r.get("axis") == "B")

    res_full60_k16 = ap.analyze_axis_b(recs_b_full60, k_maj=16)

    # Breakdown by source (MATH-Perturb-Hard N=52 vs MATH-500-L5 N=8)
    recs_perturb = [r for r in recs_b_full60 if r["item_id"] in perturb_ids]
    recs_l5 = [r for r in recs_b_full60 if r["item_id"] in l5_ids]
    res_perturb_k16 = ap.analyze_axis_b(recs_perturb, k_maj=16)
    res_l5_k16 = ap.analyze_axis_b(recs_l5, k_maj=16)

    # AWQ4_g128_KV_FP8 (N_B=20, K=8) paired against FP16 and AWQ4_g128 on exact 20 items at k_maj=8
    awq4_kv_b = [r for r in load_jsonl(awq4_kv_path) if r.get("axis") == "B"]
    kv20_ids = {r["item_id"] for r in awq4_kv_b}
    assert len(kv20_ids) == 20
    recs_n20_k8 = []
    recs_n20_k8.extend(r for r in recs_b_full60 if r["item_id"] in kv20_ids)
    recs_n20_k8.extend(awq4_kv_b)
    res_n20_k8 = ap.analyze_axis_b(recs_n20_k8, k_maj=8)

    # AWQ4_g128_KV_FP8 vs AWQ4_g128 (rename AWQ4_g128 -> FP16 to use paired_vs_fp16 directly)
    recs_n20_k8_vs_awq4 = []
    recs_n20_k8_vs_awq4.extend(
        r for r in load_jsonl(awq4_path, rename_variant="FP16")
        if r.get("axis") == "B" and r["item_id"] in kv20_ids
    )
    recs_n20_k8_vs_awq4.extend(awq4_kv_b)
    res_n20_k8_vs_awq4 = ap.analyze_axis_b(recs_n20_k8_vs_awq4, k_maj=8)

    # Wave 1 KV smoke (N_B=16, K=2) paired against FP16 on exact 16 items at k_maj=2
    kv_smoke_b = [r for r in load_jsonl(kv_fp8_path) if r.get("axis") == "B"] + [
        r for r in load_jsonl(kv_int4_path) if r.get("axis") == "B"
    ]
    kv16_ids = {r["item_id"] for r in kv_smoke_b}
    assert len(kv16_ids) == 16
    recs_n16_k2 = [r for r in recs_b_full60 if r["variant"] == "FP16" and r["item_id"] in kv16_ids] + kv_smoke_b
    res_n16_k2 = ap.analyze_axis_b(recs_n16_k2, k_maj=2)

    return dict(
        full60_k16=res_full60_k16,
        source_breakdown=dict(
            math_perturb_hard_n52=res_perturb_k16,
            math_500_l5_n8=res_l5_k16,
        ),
        awq4_kv_fp8_n20_k8=res_n20_k8,
        awq4_kv_fp8_n20_k8_vs_awq4=res_n20_k8_vs_awq4,
        kv_smoke_n16_k2=res_n16_k2,
    )


def _log_end_seconds(log_path: Path) -> float | None:
    if not log_path.exists():
        return None
    txt = log_path.read_text(encoding="utf8", errors="replace")
    ts = re.findall(r'"time"\s*:\s*([0-9.]+)', txt)
    return float(ts[-1]) if ts else None


def collect_gpu_minutes() -> dict:
    """Compute exact per-run and per-account wall-clock & T4-device GPU minutes across all M2 runs."""
    runs = [
        dict(
            run="M2-W1 (Preflight + 3-Cue + KV Smoke)",
            account="Acc1 (tnguyntinnnnnnn)",
            slug="tnguyntinnnnnnn/p1-v42-m2-w1-preflight-3cue-kv",
            gpus=2,
            manifest="m2_wave1_out/m2_wave1/manifest.json",
            log="m2_wave1_out/p1-v42-m2-w1-preflight-3cue-kv.log",
        ),
        dict(
            run="M2-W2 (AWQ3_g128)",
            account="Acc1 (tnguyntinnnnnnn)",
            slug="tnguyntinnnnnnn/p1-v42-m2-w2-awq3-qwen3-4b",
            gpus=2,
            manifest="m2_wave2_out/awq3/m2_w2_AWQ3_g128/manifest.json",
            log="m2_wave2_out/awq3/p1-v42-m2-w2-awq3-qwen3-4b.log",
        ),
        dict(
            run="M2-W2 (QuaRot3_g128)",
            account="Acc4 (j9i7xms7yfapsk)",
            slug="j9i7xms7yfapsk/p1-v42-m2-w2-quarot3-qwen3-4b",
            gpus=2,
            manifest="m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/manifest.json",
            log="m2_wave2_out/quarot3/p1-v42-m2-w2-quarot3-qwen3-4b.log",
        ),
        dict(
            run="M2-W3 (AWQ4_g128)",
            account="Acc11 (anhtu2222)",
            slug="anhtu2222/p1-v42-m2-w3-awq4-qwen3-4b",
            gpus=2,
            manifest="m2_wave3_out/awq4/m2_w3_AWQ4_g128/manifest.json",
            log="m2_wave3_out/awq4/p1-v42-m2-w3-awq4-qwen3-4b.log",
        ),
        dict(
            run="M2-W3 (QuaRot4_g128)",
            account="Acc6 (duydo1234)",
            slug="duydo1234/p1-v42-m2-w3-quarot4-qwen3-4b",
            gpus=2,
            manifest="m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/manifest.json",
            log="m2_wave3_out/quarot4/p1-v42-m2-w3-quarot4-qwen3-4b.log",
        ),
        dict(
            run="M2-W3B (AWQ4_g128 + KV_FP8)",
            account="Acc4 (j9i7xms7yfapsk)",
            slug="j9i7xms7yfapsk/p1-v42-m2-w3-awq4-kvfp8-qwen3-4b",
            gpus=2,
            manifest="m2_wave3_kv_out/m2_w3_w4kv/manifest.json",
            log="m2_wave3_kv_out/p1-v42-m2-w3-awq4-kvfp8-qwen3-4b.log",
        ),
        dict(
            run="M2-Judge1 (Phi-3.5-mini W1+W2)",
            account="Acc1 (tnguyntinnnnnnn)",
            slug="tnguyntinnnnnnn/p1-v42-m2-w3-judge1-phi35",
            gpus=2,
            manifest="m2_judge1_out/m2_judge1/manifest.json",
            log="m2_judge1_out/p1-v42-m2-w3-judge1-phi35.log",
        ),
        dict(
            run="M2-Judge2 (Phi-3.5-mini W3)",
            account="Acc1 (tnguyntinnnnnnn)",
            slug="tnguyntinnnnnnn/p1-v42-m2-w3-judge2-phi35",
            gpus=2,
            manifest="m2_judge2_out/m2_judge2/manifest.json",
            log="m2_judge2_out/p1-v42-m2-w3-judge2-phi35.log",
        ),
    ]

    # CPU-only network checks (0 GPU)
    cpu_checks = [
        dict(
            run="Acc6 net check (CPU)",
            account="Acc6 (duydo1234)",
            slug="duydo1234/p1-v42-acc6-net-check",
            gpus=0,
            log="m2_wave3_out/acc6_net_check/p1-v42-acc6-net-check.log",
        ),
        dict(
            run="Acc7 net check v1 (CPU)",
            account="Acc7 (huyentram08)",
            slug="huyentram08/p1-v42-acc7-net-check",
            gpus=0,
            log="m2_wave3_out/acc7_net_check/p1-v42-acc7-net-check.log",
        ),
        dict(
            run="Acc7 net check v2 (CPU)",
            account="Acc7 (huyentram08)",
            slug="huyentram08/p1-v42-acc7-net-check",
            gpus=0,
            log="m2_wave3_out/acc7_net_check_v2/p1-v42-acc7-net-check.log",
        ),
    ]

    per_run = []
    by_acct = {}
    for item in runs:
        man = json.loads((BASE / item["manifest"]).read_text(encoding="utf8"))
        script_sec = float(man["total_seconds"])
        log_sec = _log_end_seconds(BASE / item["log"])
        wall_sec = log_sec if log_sec is not None else script_sec
        wall_min = round(wall_sec / 60.0, 2)
        script_min = round(script_sec / 60.0, 2)
        t4_dev_min = round(wall_min * item["gpus"], 2)

        rec = dict(
            run=item["run"],
            account=item["account"],
            slug=item["slug"],
            gpus=item["gpus"],
            script_seconds=round(script_sec, 2),
            script_minutes=script_min,
            log_wall_seconds=round(wall_sec, 2),
            wall_minutes=wall_min,
            session_hours=round(wall_min / 60.0, 4),
            t4_device_minutes=t4_dev_min,
        )
        per_run.append(rec)

        a = by_acct.setdefault(
            item["account"],
            dict(runs=0, wall_minutes=0.0, script_minutes=0.0, session_hours=0.0, t4_device_minutes=0.0),
        )
        a["runs"] += 1
        a["wall_minutes"] = round(a["wall_minutes"] + wall_min, 2)
        a["script_minutes"] = round(a["script_minutes"] + script_min, 2)
        a["session_hours"] = round(a["wall_minutes"] / 60.0, 4)
        a["t4_device_minutes"] = round(a["t4_device_minutes"] + t4_dev_min, 2)

    total_wall = round(sum(r["wall_minutes"] for r in per_run), 2)
    total_t4 = round(sum(r["t4_device_minutes"] for r in per_run), 2)

    cpu_records = []
    for c in cpu_checks:
        ls = _log_end_seconds(BASE / c["log"])
        cpu_records.append(dict(c, log_wall_seconds=round(ls, 2) if ls else None))

    return dict(
        per_run=per_run,
        per_account=by_acct,
        total_gpu_wall_minutes=total_wall,
        total_gpu_session_hours=round(total_wall / 60.0, 4),
        total_t4_device_minutes=total_t4,
        cpu_checks=cpu_records,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(BASE / "m2_consolidated_report.json"),
        help="Output JSON path.",
    )
    args = parser.parse_args()

    manifest_ver = verify_all_m2_manifests()
    merged_jmap, judge_audit = merge_and_verify_judge_maps()
    kl_table = collect_kl_table()
    axis_a = compute_axis_a_all(merged_jmap)
    axis_b = compute_axis_b_all()
    gpu_minutes = collect_gpu_minutes()

    report = dict(
        protocol="ACL2027-M2-CONSOLIDATED-V1",
        manifest_verification=manifest_ver,
        judge_validation=judge_audit,
        kl_table=kl_table,
        axis_a=axis_a,
        axis_b=axis_b,
        gpu_minutes=gpu_minutes,
    )

    out_p = Path(args.out)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Saved consolidated M2 report -> {out_p} ({out_p.stat().st_size} bytes)")
    print("SHA-256 all OK:", manifest_ver["all_sha256_ok"])
    print("Judge merged count:", judge_audit["m2_merged_count"], "overlap:", judge_audit["overlap_j1_j2"])
    print("GPU per_account:", json.dumps(gpu_minutes["per_account"], indent=2))


if __name__ == "__main__":
    main()
