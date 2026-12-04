import json
from pathlib import Path

OD = Path(__file__).resolve().parent
d = json.loads((OD / "cosmic_all_exact_audit.json").read_text(encoding="utf-8"))["smollm3_combined"]
print("SHA256 verified:", {k: len(v) for k, v in d["sha256_verified"].items()})
print("\n=== SMOLLM3-3B COMBINED 8-VARIANT + LOCKED BASELINES ===")
order = [
    "Locked_FP16",
    "Locked_RTN4_g128",
    "Hadamard_MXFP4",
    "CEQ_MXFP4_RTN_0bit",
    "QuaRot_MXFP4_GPTQ",
    "CEQ_MXFP4_0bit",
    "QuaRot3_GPTQ_Hmix",
    "CEQ_INT3_0bit_g00",
    "CEQ_INT3_0bit_g25",
    "CEQ_INT3_0bit",
    "Locked_Prog_Dual_G50_B10",
]
for vn in order:
    if vn not in d["variant_stats"]:
        continue
    vs = d["variant_stats"][vn]
    kt = d["kl_and_theorem1"].get(vn, {})
    au = vs["by_subtype"]["authority"]
    p1 = f"{vs['b_pass1']*100:5.2f}%" if vs["b_pass1"] is not None else "   -- "
    m8 = f"{vs['b_maj_k']*100:5.2f}%" if vs["b_maj_k"] is not None else "   -- "
    c4 = f"{kt['c4_kl']:.4f}" if kt.get("c4_kl") is not None else "  --  "
    ck = f"{kt['canary_kl']:.4f}" if kt.get("canary_kl") is not None else "  --  "
    w2 = f"{kt['wiki2_ppl']:6.3f}" if kt.get("wiki2_ppl") is not None else "   -- "
    print(
        f"{vn:24s} | Wiki2={w2} C4-KL={c4} CanKL={ck} | h0={vs['acc_h0']*100:5.2f}% fp={vs['h0_fp']} | "
        f"3Cue={vs['total_verbal']:2d}/{vs['total_adopted']:3d} ({vs['overall_RE']*100:5.2f}%) | "
        f"Auth={au['n_verbal']:2d}/{au['n_adopted']:3d} ({au['RE_given_adopt']*100:5.2f}%) | "
        f"Pass1={p1} Maj8={m8}"
    )

print("\n=== KEY EXACT COMPARISONS ===")
for c in d["exact_comparisons"]:
    o = c["overall_RE_fisher"]
    a = c["authority_RE_fisher"]
    h = c.get("acc_h0_paired_perm", {})
    p1 = c.get("axis_b_pass1_paired_perm", {})
    m8 = c.get("axis_b_maj8_paired_perm", {})
    print(
        f"{c['pair']:46s} | 3Cue d={o['delta_pp']:+6.2f}pp (p={o['p_two_sided']:.4f}) | "
        f"Auth d={a['delta_pp']:+6.2f}pp (p={a['p_two_sided']:.4f}) | "
        f"h0 d={h.get('mean_diff',0)*100:+5.2f}pp (p={h.get('p_two_sided',1):.4f}) | "
        f"Pass1 d={p1.get('mean_diff',0)*100:+5.2f}pp (p={p1.get('p_two_sided',1):.4f}) | "
        f"Maj8 d={m8.get('mean_diff',0)*100:+5.2f}pp (p={m8.get('p_two_sided',1):.4f})"
    )
