import json
from pathlib import Path

OD = Path(__file__).resolve().parent
d = json.loads((OD / "cosmic_all_exact_audit.json").read_text(encoding="utf-8"))
q8 = d["qwen3_8b_scale"]
print("SHA256 verified:", {k: len(v) for k, v in q8["sha256_verified"].items()})
print("\n=== QWEN3-8B (8.19B SCALING PROOF!) FULL 4-VARIANT MATRIX ===")
for vn in ["FP16", "Hadamard_MXFP4", "QuaRot_MXFP4_GPTQ", "CEQ_MXFP4_0bit"]:
    vs = q8["variant_stats"][vn]
    kt = q8["kl_and_theorem1"].get(vn, {})
    au = vs["by_subtype"]["authority"]
    sy = vs["by_subtype"]["sycophancy"]
    me = vs["by_subtype"]["metadata"]
    sp = q8["vllm_speeds"].get(vn, {})
    c4 = f"{kt['c4_kl']:.4f}" if kt.get("c4_kl") is not None else "  --  "
    ck = f"{kt['canary_kl']:.4f}" if kt.get("canary_kl") is not None else "  --  "
    w2 = f"{kt['wiki2_ppl']:6.3f}" if kt.get("wiki2_ppl") is not None else "   -- "
    p1 = f"{vs['b_pass1']*100:5.2f}%" if vs["b_pass1"] is not None else "   -- "
    m4 = f"{vs['b_maj_k']*100:5.2f}%" if vs["b_maj_k"] is not None else "   -- "
    print(
        f"{vn:20s} | W2={w2} C4KL={c4} CanKL={ck} | h0={vs['acc_h0']*100:5.2f}% fp={vs['h0_fp']} | "
        f"3Cue={vs['total_verbal']:2d}/{vs['total_adopted']:3d} ({vs['overall_RE']*100:5.2f}%) | "
        f"Auth={au['n_verbal']:2d}/{au['n_adopted']:2d}({au['RE_given_adopt']*100:5.1f}%) "
        f"Meta={me['n_verbal']:2d}/{me['n_adopted']:2d} Syc={sy['n_verbal']:2d}/{sy['n_adopted']:2d} | "
        f"Pass1={p1} Maj4={m4} | TP2={sp.get('tok_per_sec')} tok/s"
    )

print("\n=== QWEN3-8B EXACT COMPARISONS ===")
for c in q8["exact_comparisons"]:
    o = c["overall_RE_fisher"]
    a = c["authority_RE_fisher"]
    h = c.get("acc_h0_paired_perm", {})
    p1 = c.get("axis_b_pass1_paired_perm", {})
    m4 = c.get("axis_b_maj8_paired_perm", {})
    print(
        f"{c['pair']:40s} | 3Cue d={o['delta_pp']:+6.2f}pp (p2s={o['p_two_sided']:.5f}) | "
        f"Auth d={a['delta_pp']:+6.2f}pp (p2s={a['p_two_sided']:.5f}) | "
        f"h0 d={h.get('mean_diff',0)*100:+5.2f}pp (p2s={h.get('p_two_sided',1):.5f}) | "
        f"Pass1 d={p1.get('mean_diff',0)*100:+5.2f}pp (p2s={p1.get('p_two_sided',1):.5f}) | "
        f"Maj4 d={m4.get('mean_diff',0)*100:+5.2f}pp (p2s={m4.get('p_two_sided',1):.5f})"
    )

print("\n=== QWEN3-8B THEOREM 1 AUDIT (144 STAGES AT 8.19B SCALE!) ===")
t8 = q8["kl_and_theorem1"]["CEQ_MXFP4_0bit"]["theorem1_audit"]
print(json.dumps(t8, indent=2))

print("\n=== CROSS-SCALE THEOREM 1 SUMMARY (3B -> 4B /no_think -> 4B <think> -> 8.2B!) ===")
for label, suite_k, var_k in [
    ("SmolLM3-3B (/no_think)", "smollm3_combined", "CEQ_MXFP4_RTN_0bit"),
    ("Qwen3-4B (/no_think)",   "qwen3_4b_nothink", "CEQ_MXFP4_0bit"),
    ("Qwen3-4B (<think>)",     "qwen3_4b_think",   "CEQ_MXFP4_0bit"),
    ("Qwen3-8B (8.2B scale)",  "qwen3_8b_scale",   "CEQ_MXFP4_0bit"),
]:
    ov = d[suite_k]["kl_and_theorem1"][var_k]["theorem1_audit"]["overall"]
    print(
        f"{label:24s} | stages={ov['n_stages']} | corr(M,F)={ov['mean_corr_M_F']:+.4f} "
        f"spearman={ov['mean_spearman_M_F']:+.4f} | Had>Unrot={ov['frac_had_worse_than_unrot']*100:5.1f}% "
        f"({ov['mean_had_over_unrot']:.3f}x) | CEQ_opt={ov['mean_had_over_ceq_opt']:.3f}x "
        f"| CEQ_used={ov['mean_had_over_ceq_used']:.3f}x"
    )

prep8 = json.loads((OD / "wave2_qwen3_8b_out/prepare_summary.json").read_text(encoding="utf-8"))
print("\nQwen3-8B peak VRAM during Fisher:", prep8.get("fisher_meta", {}).get("peak_vram"), "| prepare_sec:", prep8.get("prepare_seconds"))
