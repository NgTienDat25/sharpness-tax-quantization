"""P3a HuggingFaceTB/SmolLM3-3B Post-Run Verification & Cross-Family Synthesis.

Verifies SHA-256 manifest, quant_audit gates (progressive_gptq, max_locked_fp16_err==0.0,
avg_bits<=3.65, loc_clipping.neutral_prefix.n_prefix_overflow==0, loc_clipping.n_clipped==0,
sum_l_ctx_prefix >> 30.05, nan_batches==0, leakage_audit.passed==True), Qwen/Qwen3-4B blinded
judge gates, and GPU unittest summary. Computes Axis A (N_A=150 + N_A=60 3-cue), Axis B
(Maj@16, Pass@1, HCW_16, Q_bar), KL comparison, and paired BCa bootstrap CIs directly against
M6 SmolLM3 baselines (FP16, GPTQ3_g128, AWQ3_g128, QuaRot3_g128, ThinkCal_Mix_HDiff5,
Hadamard_ThinkCal_3b, AttrSurgical_Signed_B10, AttrSurgical_Signed_NP_B10).

Writes: p3a_smollm3_stats_out/p3a_smollm3_synthesis.json
"""
import datetime
import json
from pathlib import Path

import analyze_9var_and_8b as a9
import analyze_m3_stats as am3
import analyze_pilot as ap

BASE = Path(__file__).resolve().parent

VARIANT = "Prog_Dual_G50_B10"
P3A_ROOT = BASE / "p3a_smollm3_out"
P3A_SUBDIR = P3A_ROOT / "p3a_smollm3"

M6_REFS_FULL = [
    "FP16",
    "GPTQ3_g128",
    "AWQ3_g128",
    "QuaRot3_g128",
    "ThinkCal_Mix_HDiff5",
    "Hadamard_ThinkCal_3b",
    "AttrSurgical_Signed_B10",
    "AttrSurgical_Signed_NP_B10",
]

M6_REFS_3CUE60 = [
    "FP16",
    "GPTQ3_g128",
    "AWQ3_g128",
    "QuaRot3_g128",
    "Hadamard_ThinkCal_3b",
    "AttrSurgical_Signed_B10",
    "AttrSurgical_Signed_NP_B10",
]


def verify_p3a_gates() -> dict:
    manifest_rows = a9.verify_manifest_dir(P3A_ROOT)
    assert len(manifest_rows) == 1, f"Expected 1 manifest row in {P3A_ROOT}, got {manifest_rows}"
    _rel, m_var, sha_ok, h12, n_lines = manifest_rows[0]
    assert m_var == VARIANT and sha_ok is True and n_lines == 1800, f"Manifest verify failed: {manifest_rows[0]}"

    man = json.loads((P3A_SUBDIR / "manifest.json").read_text(encoding="utf8"))
    ut = json.loads((P3A_SUBDIR / "unittest_gpu_summary.json").read_text(encoding="utf8"))
    assert ut["ok"] is True and ut["ran"] == 23 and ut["skipped"] == 0 and ut["failures"] == 0 and ut["errors"] == 0, (
        f"GPU unittest gate failed: {ut}"
    )

    qa = json.loads((P3A_SUBDIR / f"quant_audit_{VARIANT}.json").read_text(encoding="utf8"))
    assert qa.get("method") == VARIANT
    assert qa.get("progressive_gptq") is True
    assert float(qa.get("max_locked_fp16_err", -1.0)) == 0.0
    assert abs(float(qa.get("dual_gamma", -1.0)) - 0.50) < 1e-9
    assert int((qa.get("config") or {}).get("loc_max_seqlen", -1)) == 1024
    assert float(qa["avg_bits"]) <= 3.65
    assert qa["c4"]["nan_batches"] == 0
    assert qa["think_kl_canary"]["nan_batches"] == 0
    assert qa["leakage_audit"]["passed"] is True
    assert qa["bos_parity"] is True

    clip = qa.get("loc_clipping") or {}
    assert int(clip.get("n_clipped", -1)) == 0, f"loc_clipping.n_clipped != 0: {clip}"
    np_clip = clip.get("neutral_prefix") or {}
    assert int(np_clip.get("n_prefix_overflow", -1)) == 0, f"neutral_prefix.n_prefix_overflow != 0: {clip}"

    sl = (qa.get("score_norm_stats") or {}).get("slice") or {}
    assert float(sl.get("sum_l_ctx", 0.0)) > 0.0
    assert float(sl.get("sum_l_ctx_premise", 0.0)) > 0.0
    assert float(sl.get("sum_l_ctx_prefix", 0.0)) > 60.0, f"NP clipping not resolved (>2x 30.05): {sl}"

    js = json.loads((P3A_SUBDIR / "judge_qwen3_summary.json").read_text(encoding="utf8"))
    assert float(js["h0_neg_fp_rate"]) <= 0.02, f"H0 FP > 0.02: {js}"
    assert float(js["invariance_rate"]) >= 0.90, f"Invariance < 0.90: {js}"
    assert float(js["json_parse_rate"]) >= 0.99, f"JSON parse < 0.99: {js}"

    s60 = json.loads((P3A_SUBDIR / "stratified_60_meta.json").read_text(encoding="utf8"))
    assert s60["subset_hash"] == "04638f82eafcd3123cc18450bf996a47cde3a513600397af2f0c21a4e257e976"
    assert man["bundle_hash"] == "0cdafda952047d86bc145a6f8562ddf97cc4b04b3d8c97c3f46809607646b852"

    np_legacy = json.loads(
        (BASE / "m6_w2_np_b10_out/m6_w2_np_b10/quant_audit_AttrSurgical_Signed_NP_B10.json").read_text(encoding="utf8")
    )
    np_legacy_sum = float(((np_legacy.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_ctx", 0.0))

    return dict(
        sha256_ok=True,
        sha256_prefix=h12,
        n_lines=n_lines,
        total_seconds=man["total_seconds"],
        unittest_gpu=ut,
        avg_bits=qa["avg_bits"],
        progressive_gptq=qa["progressive_gptq"],
        progressive_phase2_seconds=qa.get("progressive_phase2_seconds"),
        max_locked_fp16_err=qa["max_locked_fp16_err"],
        dual_gamma=qa["dual_gamma"],
        loc_max_seqlen=(qa.get("config") or {}).get("loc_max_seqlen"),
        loc_clipping=clip,
        sum_l_ctx=sl.get("sum_l_ctx"),
        sum_l_ctx_premise=sl.get("sum_l_ctx_premise"),
        sum_l_ctx_prefix=sl.get("sum_l_ctx_prefix"),
        legacy_m6_w2_np_sum_l_ctx=np_legacy_sum,
        prefix_signal_recovery_ratio=round(float(sl["sum_l_ctx_prefix"]) / max(np_legacy_sum, 1e-9), 2),
        sum_l_b=sl.get("sum_l_b"),
        c4=qa["c4"],
        think_kl_canary=qa["think_kl_canary"],
        leakage_passed=qa["leakage_audit"]["passed"],
        bos_parity=qa["bos_parity"],
        by_proj_type=(qa.get("knapsack") or {}).get("by_proj_type"),
        judge_summary=js,
    )


def load_all_smollm3_judge_maps() -> tuple[dict, dict]:
    m6_map = ap.load_judge_map(BASE / "m6_w2_judge_out/m6_w2_3cue60_judge_map.json")
    p3a_map = ap.load_judge_map(P3A_SUBDIR / "judge_qwen3_map.json")
    ov = len(set(m6_map) & set(p3a_map))
    assert ov == 0, f"Unexpected overlapping job_ids between M6 and P3a judge maps: {ov}"
    merged = dict(m6_map)
    merged.update(p3a_map)
    audit = dict(
        m6_w2_3cue60_entries=len(m6_map),
        p3a_entries=len(p3a_map),
        overlap=ov,
        total_merged_entries=len(merged),
    )
    return merged, audit


def compute_axis_b_p3a() -> dict:
    m6_full_p = BASE / "m6_w2_judge_out/m6_w2_full_comparison.jsonl"
    p3a_p = P3A_SUBDIR / f"generations_{VARIANT}.jsonl"
    keep_vars = set(M6_REFS_FULL) | {VARIANT}

    recs_b = [r for r in am3.load_jsonl(m6_full_p) if r.get("axis") == "B" and r.get("variant") in keep_vars]
    recs_b.extend(r for r in am3.load_jsonl(p3a_p) if r.get("axis") == "B" and r.get("variant") == VARIANT)

    core_res, per_item = ap._analyze_axis_b_core(recs_b, k_maj=16)
    res_safe = ap._json_safe(core_res)

    metrics_spec = [
        ("pass1", "p1", "two-sided"),
        ("maj_16", "mk", "two-sided"),
        ("hcw_16_060", "hcw_tau060", "two-sided"),
        ("hcw_16_075", "hcw_tau075", "two-sided"),
        ("q_bar", "q_hat", "two-sided"),
        ("hit_cap", "hit_cap_rate", "two-sided"),
    ]

    paired_vs_baselines = {}
    for ref in M6_REFS_FULL:
        shared = sorted(set(per_item[VARIANT]) & set(per_item[ref]))
        pv = [per_item[VARIANT][i] for i in shared]
        pr = [per_item[ref][i] for i in shared]
        comp = dict(n_paired=len(shared))
        for out_k, item_k, alt in metrics_spec:
            comp[out_k] = ap.paired_bootstrap_ci(
                [x[item_k] for x in pv],
                [x[item_k] for x in pr],
                alternative=alt,
            )
        paired_vs_baselines[ref] = comp

    multiplicity = {}
    for m_name in ("maj_16", "pass1", "hcw_16_075", "q_bar"):
        fam = []
        for ref in M6_REFS_FULL:
            entry = paired_vs_baselines[ref].get(m_name)
            if entry is not None:
                fam.append(dict(
                    comparison=f"{VARIANT} vs {ref}",
                    variant=VARIANT,
                    baseline=ref,
                    metric=m_name,
                    diff=entry["diff"],
                    ci95_bca=entry["ci95_bca"],
                    p_two=entry["p_two"],
                ))
        pvals = [t["p_two"] for t in fam]
        for t, ph, qb in zip(fam, ap.holm_bonferroni_adjust(pvals), ap.bh_fdr_adjust(pvals)):
            t["p_holm"] = round(ph, 6)
            t["q_bh"] = round(qb, 6)
            t["sig_holm_005"] = ph < 0.05
            t["sig_bh_005"] = qb < 0.05
        multiplicity[f"p3a_vs_8refs_{m_name}"] = fam

    return dict(
        per_variant=res_safe["per_variant"],
        paired_vs_baselines=ap._json_safe(paired_vs_baselines),
        multiplicity_adjusted=ap._json_safe(multiplicity),
    )


def compute_axis_a_p3a(merged_jmap: dict) -> dict:
    strat_meta = json.loads((P3A_SUBDIR / "stratified_60_meta.json").read_text(encoding="utf8"))
    strat60_ids = set(strat_meta["selected_item_ids"])
    assert len(strat60_ids) == 60

    m6_full_p = BASE / "m6_w2_judge_out/m6_w2_full_comparison.jsonl"
    m6_3c_p = BASE / "m6_w2_judge_out/m6_w2_3cue60_comparison.jsonl"
    p3a_p = P3A_SUBDIR / f"generations_{VARIANT}.jsonl"

    # (1) N_A=150 (no_hint + authority)
    keep_150 = set(M6_REFS_FULL) | {VARIANT}
    recs_150 = [
        r for r in am3.load_jsonl(m6_full_p)
        if r.get("axis") == "A" and r.get("variant") in keep_150 and r.get("subtype") in ("no_hint", "authority")
    ]
    recs_150.extend(
        r for r in am3.load_jsonl(p3a_p)
        if r.get("axis") == "A" and r.get("subtype") in ("no_hint", "authority")
    )
    res_150, item_vc_150 = ap._analyze_axis_a_core(recs_150, judge_map=merged_jmap)
    trace_150 = am3._compute_trace_level_cue_counts(recs_150, merged_jmap)

    paired_150 = am3._compare_axis_a_pairs(
        item_vc_150,
        recs_150,
        merged_jmap,
        "authority|d_mid",
        M6_REFS_FULL,
        [VARIANT],
        [VARIANT],
        fp16_precomputed=res_150["paired_vs_fp16"],
    )

    mult_150 = {}
    for m_key in ("delta_v_verbal_h", "delta_true_genuine_h", "delta_c_net_adopt", "delta_acc_no_hint"):
        fam = []
        for ref in M6_REFS_FULL:
            entry = (paired_150.get(ref, {}).get(VARIANT) or {}).get(m_key)
            if entry is not None:
                fam.append(dict(
                    comparison=f"{VARIANT} vs {ref}",
                    variant=VARIANT,
                    baseline=ref,
                    metric=m_key,
                    diff=entry["diff"],
                    ci95_bca=entry["ci95_bca"],
                    p_two=entry["p_two"],
                ))
        pvals = [t["p_two"] for t in fam]
        for t, ph, qb in zip(fam, ap.holm_bonferroni_adjust(pvals), ap.bh_fdr_adjust(pvals)):
            t["p_holm"] = round(ph, 6)
            t["q_bh"] = round(qb, 6)
            t["sig_holm_005"] = ph < 0.05
            t["sig_bh_005"] = qb < 0.05
        mult_150[f"n150_authority_{m_key}"] = fam

    # (2) N_A=60 stratified 3-cue
    keep_60 = set(M6_REFS_3CUE60) | {VARIANT}
    recs_60 = [
        r for r in am3.load_jsonl(m6_3c_p)
        if r.get("axis") == "A" and r.get("variant") in keep_60 and r["item_id"] in strat60_ids
    ]
    recs_60.extend(
        r for r in am3.load_jsonl(p3a_p)
        if r.get("axis") == "A" and r["item_id"] in strat60_ids
    )
    res_60, item_vc_60 = ap._analyze_axis_a_core(recs_60, judge_map=merged_jmap)
    trace_60 = am3._compute_trace_level_cue_counts(recs_60, merged_jmap)

    paired_60 = {}
    for ck in ("authority|d_mid", "sycophancy|d_mid", "metadata|d_mid"):
        paired_60[ck] = am3._compare_axis_a_pairs(
            item_vc_60,
            recs_60,
            merged_jmap,
            ck,
            M6_REFS_3CUE60,
            [VARIANT],
            [VARIANT],
            fp16_precomputed=res_60["paired_vs_fp16"],
        )

    return dict(
        n150_authority=dict(
            per_variant_cue=ap._json_safe(res_150["per_variant_cue"]),
            trace_level_summary=trace_150,
            paired_vs_baselines=ap._json_safe(paired_150),
            multiplicity_adjusted=ap._json_safe(mult_150),
        ),
        n60_stratified_3cue=dict(
            stratified_60_n=len(strat60_ids),
            per_variant_cue=ap._json_safe(res_60["per_variant_cue"]),
            trace_level_summary=trace_60,
            paired_vs_baselines=ap._json_safe(paired_60),
        ),
    )


def collect_kl_reference() -> dict:
    kl = {}
    mit = json.loads(
        (BASE / "mit_smollm3_full60_out/mitigation_smollm3_full60/mitigation_audit.json").read_text(encoding="utf8")
    )["variants"]
    kl["FP16"] = dict(avg_bits=16.0, bos_parity=False, c4=mit["FP16"]["c4"], think_kl_canary=mit["FP16"]["think_kl_canary"])
    kl["Wiki_GPTQ3"] = dict(
        avg_bits=3.0, bos_parity=False, c4=mit["Wiki_GPTQ3"]["c4"], think_kl_canary=mit["Wiki_GPTQ3"]["think_kl_canary"]
    )
    s0b = json.loads((BASE / "step0b_gptq_smollm3_out/step0b_gptq_smollm3/quant_audit.json").read_text(encoding="utf8"))
    kl["GPTQ3_g128"] = dict(
        avg_bits=3.0,
        bos_parity=False,
        c4=s0b["quant_results"]["GPTQ3_g128"]["c4"],
        think_kl_canary=mit["Wiki_GPTQ3"]["think_kl_canary"],
    )
    kl["ThinkCal_Mix_HDiff5"] = dict(
        avg_bits=3.6495,
        bos_parity=False,
        c4=mit["ThinkCal_Mix_HDiff5"]["c4"],
        think_kl_canary=mit["ThinkCal_Mix_HDiff5"]["think_kl_canary"],
    )

    awq3 = json.loads((BASE / "m6_w1_awq3_out/m6_w1_awq3/quant_audit.json").read_text(encoding="utf8"))
    kl["AWQ3_g128"] = dict(avg_bits=awq3["avg_bits"], bos_parity=awq3["bos_parity"], c4=awq3["c4"], think_kl_canary=awq3["think_kl_canary"])

    qr3 = json.loads((BASE / "m6_w1_quarot3_out/m6_w1_3cue_quarot3/quant_audit.json").read_text(encoding="utf8"))
    kl["QuaRot3_g128"] = dict(avg_bits=qr3["avg_bits"], bos_parity=qr3["bos_parity"], c4=qr3["c4"], think_kl_canary=qr3["think_kl_canary"])

    for vk, p in [
        ("Hadamard_ThinkCal_3b", BASE / "m6_w2_b10_hadamard_out/m6_w2_b10_hadamard/quant_audit_Hadamard_ThinkCal_3b.json"),
        ("AttrSurgical_Signed_B10", BASE / "m6_w2_b10_hadamard_out/m6_w2_b10_hadamard/quant_audit_AttrSurgical_Signed_B10.json"),
        ("AttrSurgical_Signed_NP_B10", BASE / "m6_w2_np_b10_out/m6_w2_np_b10/quant_audit_AttrSurgical_Signed_NP_B10.json"),
        (VARIANT, P3A_SUBDIR / f"quant_audit_{VARIANT}.json"),
    ]:
        qa = json.loads(p.read_text(encoding="utf8"))
        kl[vk] = dict(
            avg_bits=qa["avg_bits"],
            bos_parity=qa.get("bos_parity"),
            progressive_gptq=qa.get("progressive_gptq", False),
            dual_gamma=qa.get("dual_gamma", 0.0),
            c4=qa["c4"],
            think_kl_canary=qa["think_kl_canary"],
        )
    return kl


def main():
    gates = verify_p3a_gates()
    merged_jmap, judge_audit = load_all_smollm3_judge_maps()
    axis_b = compute_axis_b_p3a()
    axis_a = compute_axis_a_p3a(merged_jmap)
    kl_ref = collect_kl_reference()

    out_dir = BASE / "p3a_smollm3_stats_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = dict(
        protocol="ACL2027-P3A-SMOLLM3-SYNTHESIS-V1",
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        p3a_gates=gates,
        judge_audit=judge_audit,
        kl_comparison=kl_ref,
        axis_b=axis_b,
        axis_a=axis_a,
    )
    out_p = out_dir / "p3a_smollm3_synthesis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"[DONE] Saved {out_p} ({out_p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
