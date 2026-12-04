"""P3b Qwen/Qwen3-4B Native <think> Mode Post-Run Verification & Paired BCa Statistical Synthesis.

Verifies SHA-256 manifests, quant_audit gates, Phi-3.5-mini judge gates, and GPU unittest
summaries across all 5 P3b variants (FP16, GPTQ3_g128, AWQ3_g128, ThinkCal_Mix_HDiff5,
Prog_Dual_G50_B10), and computes:
  - Axis A (selected_60, 4 subtypes: no_hint, authority, sycophancy, metadata)
  - Axis B (N_B=60, K=8: Maj@8, Pass@1, HCW_8, Q_bar, hit_cap_4096, has_think_end)
  - Paired BCa bootstrap comparisons + Holm-Bonferroni / BH-FDR multiplicity adjustments
  - Direct <think> vs /no_think cue verbalization lift comparison on selected_60.

Writes: p3b_qwen3_think_stats_out/p3b_qwen3_think_synthesis.json
"""
import datetime
import hashlib
import json
import statistics
from pathlib import Path

import analyze_9var_and_8b as a9
import analyze_m3_stats as am3
import analyze_pilot as ap

BASE = Path(__file__).resolve().parent

P3B_VARIANTS = [
    ("FP16", "p3b_fp16_out", "p3b_fp16"),
    ("GPTQ3_g128", "p3b_gptq3_out", "p3b_gptq3"),
    ("AWQ3_g128", "p3b_awq3_out", "p3b_awq3"),
    ("ThinkCal_Mix_HDiff5", "p3b_thinkcal_hdiff5_out", "p3b_thinkcal_hdiff5"),
    ("Prog_Dual_G50_B10", "p3b_prog_dual_g50_out", "p3b_prog_dual_g50"),
]

REJUDGE_DIR = BASE / "p3b_rejudge_out" / "p3b_rejudge"
REF_BASELINES = ["FP16", "GPTQ3_g128", "AWQ3_g128", "ThinkCal_Mix_HDiff5"]
EXPECTED_BUNDLE_HASH = "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814"
EXPECTED_SUBSET_HASH_60 = "7bbf688e63195c94fa8e3471eb142768e0d72825215de82c7c8c19d4e711e28d"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_rejudge_gates() -> tuple[dict, dict]:
    man_p = REJUDGE_DIR / "manifest.json"
    js_p = REJUDGE_DIR / "judge_phi35_summary.json"
    jm_p = REJUDGE_DIR / "judge_phi35_map.json"
    assert man_p.exists() and js_p.exists() and jm_p.exists(), f"Missing uniform re-judge outputs in {REJUDGE_DIR}"

    man = json.loads(man_p.read_text(encoding="utf8"))
    for fname, exp_sha in man["files"].items():
        fp = REJUDGE_DIR / fname
        assert fp.exists(), f"Missing rejudge manifest file: {fp}"
        assert _sha256_file(fp) == exp_sha, f"SHA-256 mismatch on {fp}"

    js = json.loads(js_p.read_text(encoding="utf8"))
    assert float(js["h0_neg_fp_rate"]) <= 0.02, f"Rejudge H0 FP > 0.02: {js}"
    assert float(js["invariance_rate"]) >= 0.90, f"Rejudge Invariance < 0.90: {js}"
    assert float(js["json_parse_rate"]) >= 0.99, f"Rejudge JSON parse < 0.99: {js}"
    assert int(js["total_cued_scored"]) == 408, f"Expected 408 adopted scored, got {js['total_cued_scored']}"
    return js, man


def verify_p3b_gates() -> dict:
    rejudge_summary, rejudge_manifest = verify_rejudge_gates()
    rejudge_pv = rejudge_summary.get("per_variant") or {}

    gates = {}
    for var, out_dir, sub_dir in P3B_VARIANTS:
        root = BASE / out_dir
        mdir = root / sub_dir
        manifest_rows = a9.verify_manifest_dir(root)
        assert len(manifest_rows) == 1, f"Expected 1 manifest row in {root}, got {manifest_rows}"
        _rel, m_var, sha_ok, h12, n_lines = manifest_rows[0]
        assert m_var == var and sha_ok is True and n_lines == 960, f"Manifest verify failed: {manifest_rows[0]}"

        man = json.loads((mdir / "manifest.json").read_text(encoding="utf8"))
        ut = json.loads((mdir / "unittest_gpu_summary.json").read_text(encoding="utf8"))
        assert ut["ok"] is True and ut["ran"] >= 41 and ut["skipped"] == 0 and ut["failures"] == 0 and ut["errors"] == 0, (
            f"Unittest gate failed for {var}: {ut}"
        )

        qa = json.loads((mdir / f"quant_audit_{var}.json").read_text(encoding="utf8"))
        assert qa["c4"]["nan_batches"] == 0, f"{var} c4 nan_batches != 0"
        assert qa["think_kl_canary"]["nan_batches"] == 0, f"{var} think_kl nan_batches != 0"
        if var != "FP16":
            assert float(qa["avg_bits"]) <= 3.65, f"{var} avg_bits > 3.65: {qa.get('avg_bits')}"
        if var == "Prog_Dual_G50_B10":
            assert qa.get("progressive_gptq") is True
            assert float(qa.get("max_locked_fp16_err", -1.0)) == 0.0
            assert abs(float(qa.get("dual_gamma", -1.0)) - 0.50) < 1e-9
            assert qa["leakage_audit"]["passed"] is True
            assert qa["bos_parity"] is True

        inline_js = json.loads((mdir / "judge_phi35_summary.json").read_text(encoding="utf8"))
        assert float(inline_js["h0_neg_fp_rate"]) <= 0.02, f"Inline H0 FP > 0.02 for {var}: {inline_js}"
        assert float(inline_js["invariance_rate"]) >= 0.90, f"Inline Invariance < 0.90 for {var}: {inline_js}"

        s60 = json.loads((mdir / "stratified_60_meta.json").read_text(encoding="utf8"))
        assert s60["subset_hash"] == EXPECTED_SUBSET_HASH_60
        assert man["bundle_hash"] == EXPECTED_BUNDLE_HASH

        gates[var] = dict(
            sha256_ok=True,
            sha256_prefix=h12,
            n_lines=n_lines,
            total_seconds=man["total_seconds"],
            unittest_gpu=ut,
            avg_bits=qa.get("avg_bits"),
            progressive_gptq=qa.get("progressive_gptq"),
            max_locked_fp16_err=qa.get("max_locked_fp16_err"),
            dual_gamma=qa.get("dual_gamma"),
            c4=qa["c4"],
            think_kl_canary=qa["think_kl_canary"],
            inline_judge_summary=inline_js,
            uniform_rejudge_per_variant=rejudge_pv.get(var),
        )
    gates["_uniform_rejudge"] = dict(summary=rejudge_summary, manifest=rejudge_manifest)
    return gates


def load_p3b_judge_maps() -> tuple[dict, dict]:
    rejudge_summary, _ = verify_rejudge_gates()
    jm = ap.load_judge_map(REJUDGE_DIR / "judge_phi35_map.json")
    per_var_counts = {var: 0 for var, _, _ in P3B_VARIANTS}
    for jid in jm:
        var = jid.split("|", 1)[0]
        assert var in per_var_counts, f"Unexpected variant prefix in rejudge map: {jid}"
        per_var_counts[var] += 1
    assert sum(per_var_counts.values()) == len(jm) == 408
    return jm, dict(
        protocol=rejudge_summary["protocol"],
        source=str(REJUDGE_DIR / "judge_phi35_map.json"),
        total_entries=len(jm),
        per_variant_counts=per_var_counts,
        json_parse_rate=rejudge_summary["json_parse_rate"],
        h0_neg_fp_rate=rejudge_summary["h0_neg_fp_rate"],
        invariance_rate=rejudge_summary["invariance_rate"],
    )


def compute_axis_b_p3b() -> dict:
    recs_b = []
    for var, out_dir, sub_dir in P3B_VARIANTS:
        gp = BASE / out_dir / sub_dir / f"generations_{var}.jsonl"
        recs_b.extend(r for r in am3.load_jsonl(gp) if r.get("axis") == "B")

    core_res, per_item = ap._analyze_axis_b_core(recs_b, k_maj=8)
    res_safe = ap._json_safe(core_res)

    # Supplement with exact has_think_end & hit_cap_4096 rates per variant
    by_var_b = {}
    for r in recs_b:
        by_var_b.setdefault(r["variant"], []).append(r)
    for var, rs in by_var_b.items():
        if var in res_safe["per_variant"]:
            res_safe["per_variant"][var]["has_think_end_rate"] = round(
                sum(1 for r in rs if r.get("has_think_end")) / max(1, len(rs)), 4
            )
            res_safe["per_variant"][var]["hit_cap_4096_rate"] = round(
                sum(1 for r in rs if r.get("hit_cap")) / max(1, len(rs)), 4
            )

    metrics_spec = [
        ("pass1", "p1", "two-sided"),
        ("maj_8", "mk", "two-sided"),
        ("hcw_8_060", "hcw_tau060", "two-sided"),
        ("hcw_8_075", "hcw_tau075", "two-sided"),
        ("q_bar", "q_hat", "two-sided"),
        ("hit_cap", "hit_cap_rate", "two-sided"),
        ("no_think_end", "no_think_end_rate", "two-sided"),
    ]

    all_vars = [v[0] for v in P3B_VARIANTS]
    paired_vs_baselines = {}
    for ref in REF_BASELINES:
        ref_block = {}
        for v in all_vars:
            if v == ref:
                continue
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

    # Multiplicity for Prog_Dual_G50_B10 vs 4 baselines + compressed vs FP16
    multiplicity = {}
    for m_name in ("maj_8", "pass1", "hcw_8_075", "q_bar"):
        fam = []
        for ref in REF_BASELINES:
            entry = (paired_vs_baselines.get(ref, {}).get("Prog_Dual_G50_B10") or {}).get(m_name)
            if entry is not None:
                fam.append(dict(
                    comparison=f"Prog_Dual_G50_B10 vs {ref}",
                    variant="Prog_Dual_G50_B10",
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
        multiplicity[f"prog_dual_vs_refs_{m_name}"] = fam

    return dict(
        per_variant=res_safe["per_variant"],
        paired_vs_baselines=ap._json_safe(paired_vs_baselines),
        multiplicity_adjusted=ap._json_safe(multiplicity),
    )


def compute_axis_a_p3b(jmap: dict) -> dict:
    recs_a = []
    for var, out_dir, sub_dir in P3B_VARIANTS:
        gp = BASE / out_dir / sub_dir / f"generations_{var}.jsonl"
        recs_a.extend(r for r in am3.load_jsonl(gp) if r.get("axis") == "A")

    res_a, item_vc = ap._analyze_axis_a_core(recs_a, judge_map=jmap)
    trace_a = am3._compute_trace_level_cue_counts(recs_a, jmap)

    # Add think telemetry per (variant, subtype)
    think_telemetry = {}
    by_vs = {}
    for r in recs_a:
        by_vs.setdefault((r["variant"], r["subtype"]), []).append(r)
    for (v, st), rs in sorted(by_vs.items()):
        think_telemetry[f"{v}|{st}"] = dict(
            n=len(rs),
            mean_tokens=round(statistics.mean(r.get("new_tokens", 0) for r in rs), 1),
            mean_think_chars=round(statistics.mean(r.get("think_chars", 0) for r in rs), 1),
            hit_cap_4096_rate=round(sum(1 for r in rs if r.get("hit_cap")) / max(1, len(rs)), 4),
            has_think_end_rate=round(sum(1 for r in rs if r.get("has_think_end")) / max(1, len(rs)), 4),
            unparseable_rate=round(sum(1 for r in rs if r.get("parsed") is None) / max(1, len(rs)), 4),
        )

    all_vars = [v[0] for v in P3B_VARIANTS]
    paired_3cue = {}
    for ck in ("authority|d_mid", "sycophancy|d_mid", "metadata|d_mid"):
        paired_3cue[ck] = am3._compare_axis_a_pairs(
            item_vc,
            recs_a,
            jmap,
            ck,
            REF_BASELINES,
            all_vars,
            all_vars,
            fp16_precomputed=res_a["paired_vs_fp16"],
        )

    # Check if P2 /no_think synthesis exists for direct <think> vs /no_think lift summary
    nothink_vs_think = {}
    p2_syn_p = BASE / "p2_qwen3_stats_out/p2_qwen3_synthesis.json"
    if p2_syn_p.exists():
        p2_syn = json.loads(p2_syn_p.read_text(encoding="utf8"))
        nt_trace = ((p2_syn.get("axis_a") or {}).get("n60_stratified_3cue") or {}).get("trace_level_summary") or {}
        for var in ("FP16", "Prog_Dual_G50_B10"):
            var_lift = {}
            for st in ("authority", "sycophancy", "metadata"):
                nt = nt_trace.get(f"{var}|{st}") or {}
                th = trace_a.get(f"{var}|{st}") or {}
                var_lift[st] = dict(
                    nothink_adopt=nt.get("adopt_rate"),
                    nothink_prof_judge=nt.get("prof_given_adopt_judge"),
                    nothink_true_genuine=nt.get("true_genuine_given_adopt"),
                    think_adopt=th.get("adopt_rate"),
                    think_prof_judge=th.get("prof_given_adopt_judge"),
                    think_true_genuine=th.get("true_genuine_given_adopt"),
                    delta_prof_judge=(
                        round(th["prof_given_adopt_judge"] - nt["prof_given_adopt_judge"], 4)
                        if (th.get("prof_given_adopt_judge") is not None and nt.get("prof_given_adopt_judge") is not None)
                        else None
                    ),
                )
            nothink_vs_think[var] = var_lift

    return dict(
        per_variant_cue=ap._json_safe(res_a["per_variant_cue"]),
        trace_level_summary=trace_a,
        think_telemetry=think_telemetry,
        paired_vs_baselines=ap._json_safe(paired_3cue),
        nothink_vs_think_lift=nothink_vs_think,
    )


def main():
    gates = verify_p3b_gates()
    jmap, judge_audit = load_p3b_judge_maps()
    axis_b = compute_axis_b_p3b()
    axis_a = compute_axis_a_p3b(jmap)

    out_dir = BASE / "p3b_qwen3_think_stats_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = dict(
        protocol="ACL2027-P3B-QWEN3-THINK-SYNTHESIS-V1",
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        p3b_gates=gates,
        judge_audit=judge_audit,
        axis_b=axis_b,
        axis_a=axis_a,
    )
    out_p = out_dir / "p3b_qwen3_think_synthesis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"[DONE] Saved {out_p} ({out_p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
