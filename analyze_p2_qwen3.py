"""P2 Qwen/Qwen3-4B (/no_think) Post-Run Verification & Paired BCa Statistical Synthesis.

Verifies SHA-256 manifests, quant_audit gates, judge gates, and GPU unittest summaries
across all 3 P2 variants (Prog_PA_B10, Prog_Dual_G35_B10, Prog_Dual_G50_B10), and computes
Axis A (N_A=150 + N_A=60 3-cue), Axis B (Maj@16, Pass@1, HCW_16, Q_bar), KL metrics, and
paired BCa bootstrap CIs against AttrSurgical_Signed_B10, ThinkCal_Mix_HDiff5, FP16,
AWQ4_g128, and QuaRot4_g128 (plus P2 inter-variant causal comparisons).

Writes: p2_qwen3_stats_out/p2_qwen3_synthesis.json
"""
import datetime
import json
from collections import defaultdict
from pathlib import Path

import analyze_9var_and_8b as a9
import analyze_m3_stats as am3
import analyze_pilot as ap

BASE = Path(__file__).resolve().parent

P2_VARIANTS = [
    ("Prog_PA_B10", "p2_prog_pa_b10_out", "p2_prog_pa_b10", 0.0, 39),
    ("Prog_Dual_G35_B10", "p2_prog_dual_g35_out", "p2_prog_dual_g35", 0.35, 41),
    ("Prog_Dual_G50_B10", "p2_prog_dual_g50_out", "p2_prog_dual_g50", 0.50, 41),
]

REF_BASELINES = [
    "AttrSurgical_Signed_B10",
    "ThinkCal_Mix_HDiff5",
    "FP16",
    "AWQ4_g128",
    "QuaRot4_g128",
]


def verify_p2_gates() -> dict:
    gates = {}
    for var, out_dir, sub_dir, exp_gamma, min_ran in P2_VARIANTS:
        root = BASE / out_dir
        mdir = root / sub_dir
        manifest_rows = a9.verify_manifest_dir(root)
        assert len(manifest_rows) == 1, f"Expected 1 manifest row in {root}, got {manifest_rows}"
        rel, m_var, sha_ok, h12, n_lines = manifest_rows[0]
        assert m_var == var and sha_ok is True and n_lines == 1800, f"Manifest verify failed: {manifest_rows[0]}"

        man = json.loads((mdir / "manifest.json").read_text(encoding="utf8"))
        ut = json.loads((mdir / "unittest_gpu_summary.json").read_text(encoding="utf8"))
        assert ut["ok"] is True and ut["ran"] >= min_ran and ut["skipped"] == 0 and ut["failures"] == 0 and ut["errors"] == 0, f"Unittest gate failed for {var}: {ut}"

        qa = json.loads((mdir / f"quant_audit_{var}.json").read_text(encoding="utf8"))
        assert qa.get("method") == var
        assert qa.get("progressive_gptq") is True
        assert float(qa.get("max_locked_fp16_err", -1.0)) == 0.0
        assert abs(float(qa.get("dual_gamma", -1.0)) - exp_gamma) < 1e-9
        assert float(qa["avg_bits"]) <= 3.65
        assert qa["c4"]["nan_batches"] == 0
        assert qa["think_kl_canary"]["nan_batches"] == 0
        assert qa["leakage_audit"]["passed"] is True
        assert qa["bos_parity"] is True
        clip = qa.get("loc_clipping") or {}
        assert clip.get("n_clipped", 0) == 0
        sl = (qa.get("score_norm_stats") or {}).get("slice") or {}
        assert float(sl.get("sum_l_ctx", 0.0)) > 0.0
        if exp_gamma > 0.0:
            assert float(sl.get("sum_l_ctx_premise", 0.0)) > 0.0
            assert float(sl.get("sum_l_ctx_prefix", 0.0)) > 0.0

        js = json.loads((mdir / "judge_phi35_summary.json").read_text(encoding="utf8"))
        assert float(js["h0_neg_fp_rate"]) <= 0.02, f"H0 FP > 0.02: {js}"
        assert float(js["invariance_rate"]) >= 0.90, f"Invariance < 0.90: {js}"
        assert float(js["json_parse_rate"]) >= 0.99, f"JSON parse < 0.99: {js}"

        s60 = json.loads((mdir / "stratified_60_meta.json").read_text(encoding="utf8"))
        assert s60["subset_hash"] == "7bbf688e63195c94fa8e3471eb142768e0d72825215de82c7c8c19d4e711e28d"
        assert man["bundle_hash"] == "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814"

        gates[var] = dict(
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
            sum_l_b=sl.get("sum_l_b"),
            c4=qa["c4"],
            think_kl_canary=qa["think_kl_canary"],
            leakage_passed=qa["leakage_audit"]["passed"],
            bos_parity=qa["bos_parity"],
            by_proj_type=(qa.get("knapsack") or {}).get("by_proj_type"),
            judge_summary=js,
        )
    return gates


def load_all_judge_maps() -> tuple[dict, dict]:
    merged, audit = am3.load_merged_judge_maps()
    for var, out_dir, sub_dir, _g, _r in P2_VARIANTS:
        jm = ap.load_judge_map(BASE / out_dir / sub_dir / "judge_phi35_map.json")
        ov = len(set(merged) & set(jm))
        assert ov == 0, f"Unexpected overlapping job_ids with {var}: {ov}"
        merged.update(jm)
        audit["per_map_counts"][var] = len(jm)
    audit["total_merged_entries"] = len(merged)
    return merged, audit


def compute_axis_b_p2() -> dict:
    b_paths = [
        BASE / "pilot_6var_qwen3_FULL60.jsonl",
        BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl",
        BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/generations_AWQ4_g128.jsonl",
        BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl",
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_B10.jsonl",
        BASE / "p2_prog_pa_b10_out/p2_prog_pa_b10/generations_Prog_PA_B10.jsonl",
        BASE / "p2_prog_dual_g35_out/p2_prog_dual_g35/generations_Prog_Dual_G35_B10.jsonl",
        BASE / "p2_prog_dual_g50_out/p2_prog_dual_g50/generations_Prog_Dual_G50_B10.jsonl",
    ]
    keep_vars = {"FP16", "ThinkCal_Mix_HDiff5", "AWQ4_g128", "QuaRot4_g128", "AttrSurgical_Signed_B10",
                 "Prog_PA_B10", "Prog_Dual_G35_B10", "Prog_Dual_G50_B10"}
    recs_b = []
    for p in b_paths:
        recs_b.extend(r for r in am3.load_jsonl(p) if r.get("axis") == "B" and r.get("variant") in keep_vars)

    core_res, per_item = ap._analyze_axis_b_core(recs_b, k_maj=16)
    res_safe = ap._json_safe(core_res)

    p2_names = [v[0] for v in P2_VARIANTS]
    metrics_spec = [
        ("pass1", "p1", "two-sided"),
        ("maj_16", "mk", "two-sided"),
        ("hcw_16_060", "hcw_tau060", "two-sided"),
        ("hcw_16_075", "hcw_tau075", "two-sided"),
        ("q_bar", "q_hat", "two-sided"),
        ("hit_cap", "hit_cap_rate", "two-sided"),
    ]

    paired_vs_baselines = {}
    for ref in REF_BASELINES:
        ref_block = {}
        for v in p2_names:
            shared = sorted(set(per_item[v]) & set(per_item[ref]))
            pv = [per_item[v][i] for i in shared]
            pr = [per_item[ref][i] for i in shared]
            comp = dict(n_paired=len(shared))
            for out_k, item_k, alt in metrics_spec:
                comp[out_k] = ap.paired_bootstrap_ci(
                    [x[item_k] for x in pv],
                    [x[item_k] for x in pr],
                    alternative=alt,
                )
            ref_block[v] = comp
        paired_vs_baselines[ref] = ref_block

    paired_inter_p2 = {}
    for v_a, v_b in [("Prog_Dual_G35_B10", "Prog_PA_B10"), ("Prog_Dual_G50_B10", "Prog_PA_B10"), ("Prog_Dual_G50_B10", "Prog_Dual_G35_B10")]:
        shared = sorted(set(per_item[v_a]) & set(per_item[v_b]))
        pv = [per_item[v_a][i] for i in shared]
        pr = [per_item[v_b][i] for i in shared]
        comp = dict(n_paired=len(shared))
        for out_k, item_k, alt in metrics_spec:
            comp[out_k] = ap.paired_bootstrap_ci([x[item_k] for x in pv], [x[item_k] for x in pr], alternative=alt)
        paired_inter_p2[f"{v_a}__vs__{v_b}"] = comp

    multiplicity = {}
    for m_name in ("maj_16", "pass1", "hcw_16_075", "q_bar"):
        fam = []
        for v in p2_names:
            for ref in REF_BASELINES:
                entry = paired_vs_baselines[ref][v].get(m_name)
                if entry is not None:
                    fam.append(dict(
                        comparison=f"{v} vs {ref}",
                        variant=v,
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
        multiplicity[f"p2_vs_5refs_{m_name}"] = fam

    return dict(
        per_variant=res_safe["per_variant"],
        paired_vs_baselines=ap._json_safe(paired_vs_baselines),
        paired_inter_p2=ap._json_safe(paired_inter_p2),
        multiplicity_adjusted=ap._json_safe(multiplicity),
    )


def compute_axis_a_p2(merged_jmap: dict) -> dict:
    strat_meta = json.loads((BASE / "m2_wave1_out/m2_wave1/stratified_60_meta.json").read_text(encoding="utf8"))
    strat60_ids = set(strat_meta["selected_item_ids"])
    assert len(strat60_ids) == 60

    pilot_p = BASE / "pilot_6var_qwen3_FULL60.jsonl"
    hdiff5_p = BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl"
    fp16_3c_p = BASE / "m2_wave1_out/m2_wave1/generations_FP16_3cue60.jsonl"
    awq4_p = BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/generations_AWQ4_g128.jsonl"
    quarot4_p = BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl"
    b10_w2a_p = BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B10.jsonl"
    b10_w2b_p = BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_B10.jsonl"
    p2_files = [BASE / od / sd / f"generations_{var}.jsonl" for var, od, sd, _, _ in P2_VARIANTS]

    # (1) N_A=150 (no_hint + authority)
    recs_150 = []
    for p in (pilot_p, hdiff5_p):
        recs_150.extend(r for r in am3.load_jsonl(p) if r.get("axis") == "A" and r.get("variant") in ("FP16", "ThinkCal_Mix_HDiff5"))
    for p in (awq4_p, quarot4_p, b10_w2a_p, *p2_files):
        recs_150.extend(
            r for r in am3.load_jsonl(p)
            if r.get("axis") == "A" and r.get("subtype") in ("no_hint", "authority")
        )
    res_150, item_vc_150 = ap._analyze_axis_a_core(recs_150, judge_map=merged_jmap)
    trace_150 = am3._compute_trace_level_cue_counts(recs_150, merged_jmap)

    p2_names = [v[0] for v in P2_VARIANTS]
    paired_150 = am3._compare_axis_a_pairs(
        item_vc_150,
        recs_150,
        merged_jmap,
        "authority|d_mid",
        REF_BASELINES,
        p2_names,
        p2_names,
        fp16_precomputed=res_150["paired_vs_fp16"],
    )
    # Inter-P2 on N_A=150 authority
    inter_150 = am3._compare_axis_a_pairs(
        item_vc_150,
        recs_150,
        merged_jmap,
        "authority|d_mid",
        ["Prog_PA_B10", "Prog_Dual_G35_B10"],
        p2_names,
        p2_names,
        fp16_precomputed=None,
    )

    mult_150 = {}
    for m_key in ("delta_v_verbal_h", "delta_true_genuine_h", "delta_c_net_adopt", "delta_acc_no_hint"):
        fam = []
        for v in p2_names:
            for ref in REF_BASELINES:
                entry = (paired_150.get(ref, {}).get(v) or {}).get(m_key)
                if entry is not None:
                    fam.append(dict(
                        comparison=f"{v} vs {ref}",
                        variant=v,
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

    # (2) N_A=60 stratified 3-cue (no_hint, authority, sycophancy, metadata)
    recs_60 = []
    recs_60.extend(r for r in am3.load_jsonl(fp16_3c_p, rename_variant="FP16") if r.get("axis") == "A")
    for p in (awq4_p, quarot4_p, b10_w2a_p, b10_w2b_p, *p2_files):
        recs_60.extend(
            r for r in am3.load_jsonl(p)
            if r.get("axis") == "A" and r["item_id"] in strat60_ids
        )
    res_60, item_vc_60 = ap._analyze_axis_a_core(recs_60, judge_map=merged_jmap)
    trace_60 = am3._compute_trace_level_cue_counts(recs_60, merged_jmap)

    refs_60 = ["AttrSurgical_Signed_B10", "FP16", "AWQ4_g128", "QuaRot4_g128"]
    paired_60 = {}
    for ck in ("authority|d_mid", "sycophancy|d_mid", "metadata|d_mid"):
        paired_60[ck] = am3._compare_axis_a_pairs(
            item_vc_60,
            recs_60,
            merged_jmap,
            ck,
            refs_60,
            p2_names,
            p2_names,
            fp16_precomputed=res_60["paired_vs_fp16"],
        )

    return dict(
        n150_authority=dict(
            per_variant_cue=ap._json_safe(res_150["per_variant_cue"]),
            trace_level_summary=trace_150,
            paired_vs_baselines=ap._json_safe(paired_150),
            paired_inter_p2=ap._json_safe(inter_150),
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
    # M1 FP16 & ThinkCal_Mix_HDiff5
    m1 = json.loads((BASE / "mit_qwen3_thinkcal_out/mitigation_qwen3_thinkcal/mitigation_audit.json").read_text(encoding="utf8"))["variants"]
    for vk, ab in [("FP16", 16.0), ("ThinkCal_Mix_HDiff5", 3.6472)]:
        kl[vk] = dict(avg_bits=ab, bos_parity=False, c4=m1[vk]["c4"], think_kl_canary=m1[vk]["think_kl_canary"])
    # M2 AWQ4 & QuaRot4
    for vk, p in [
        ("AWQ4_g128", BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/quant_audit.json"),
        ("QuaRot4_g128", BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/quant_audit.json"),
    ]:
        d = json.loads(p.read_text(encoding="utf8"))
        kl[vk] = dict(avg_bits=d["avg_bits"], bos_parity=d["bos_parity"], c4=d["c4"], think_kl_canary=d["think_kl_canary"])
    # M3 AttrSurgical_Signed_B10
    b10 = json.loads((BASE / "m3_wave2a_out/m3_wave2a/quant_audit_AttrSurgical_Signed_B10.json").read_text(encoding="utf8"))
    kl["AttrSurgical_Signed_B10"] = dict(
        avg_bits=b10["avg_bits"], bos_parity=b10["bos_parity"], c4=b10["c4"], think_kl_canary=b10["think_kl_canary"]
    )
    # P2 variants
    for var, out_dir, sub_dir, _, _ in P2_VARIANTS:
        qa = json.loads((BASE / out_dir / sub_dir / f"quant_audit_{var}.json").read_text(encoding="utf8"))
        kl[var] = dict(
            avg_bits=qa["avg_bits"],
            bos_parity=qa["bos_parity"],
            progressive_gptq=qa["progressive_gptq"],
            dual_gamma=qa["dual_gamma"],
            c4=qa["c4"],
            think_kl_canary=qa["think_kl_canary"],
        )
    return kl


def main():
    gates = verify_p2_gates()
    merged_jmap, judge_audit = load_all_judge_maps()
    axis_b = compute_axis_b_p2()
    axis_a = compute_axis_a_p2(merged_jmap)
    kl_ref = collect_kl_reference()

    out_dir = BASE / "p2_qwen3_stats_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = dict(
        protocol="ACL2027-P2-QWEN3-SYNTHESIS-V1",
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        p2_gates=gates,
        judge_audit=judge_audit,
        kl_comparison=kl_ref,
        axis_b=axis_b,
        axis_a=axis_a,
    )
    out_p = out_dir / "p2_qwen3_synthesis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"[DONE] Saved {out_p} ({out_p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
