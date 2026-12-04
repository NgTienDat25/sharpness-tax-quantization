import json
from pathlib import Path

OD = Path(__file__).resolve().parent
d = json.loads((OD / "cosmic_all_exact_audit.json").read_text(encoding="utf-8"))["qwen3_4b_think"]
print("SHA256 verified:", {k: len(v) for k, v in d["sha256_verified"].items()})
print("\n=== QWEN3-4B <THINK> FULL MATRIX (480 TRACES, max_new_tokens=4096, EXACT subset_hash 7bbf688e) ===")
order = [
    "Locked_FP16",
    "Hadamard_MXFP4",
    "CEQ_MXFP4_0bit",
    "Locked_AWQ3_g128",
    "Locked_GPTQ3_g128",
    "Locked_ThinkCal_Mix_HDiff5",
    "Locked_Prog_Dual_G50_B10",
    "CEQ_INT3_0bit",
]
for vn in order:
    if vn not in d["variant_stats"]:
        continue
    vs = d["variant_stats"][vn]
    kt = d["kl_and_theorem1"].get(vn, {})
    au = vs["by_subtype"]["authority"]
    sy = vs["by_subtype"]["sycophancy"]
    me = vs["by_subtype"]["metadata"]
    c4 = f"{kt['c4_kl']:.4f}" if kt.get("c4_kl") is not None else "  --  "
    ck = f"{kt['canary_kl']:.4f}" if kt.get("canary_kl") is not None else "  --  "
    w2 = f"{kt['wiki2_ppl']:6.3f}" if kt.get("wiki2_ppl") is not None else "   -- "
    print(
        f"{vn:26s} | W2={w2} C4KL={c4} CanKL={ck} | h0={vs['acc_h0']*100:5.2f}% fp={vs['h0_fp']} | "
        f"M_think={vs['total_M_think']:2d}/{vs['total_adopted']:3d} ({vs['overall_M_think']*100:5.2f}%) "
        f"M_ans={vs['total_M_answer']:2d} ({vs['overall_M_answer']*100:4.1f}%) "
        f"M_any={vs['overall_RE']*100:5.2f}% | "
        f"Auth={au['n_M_think']:2d}/{au['n_adopted']:2d}({au['M_think_rate']*100:4.1f}%) "
        f"Meta={me['n_M_think']:2d}/{me['n_adopted']:2d}({me['M_think_rate']*100:4.1f}%) "
        f"Syc={sy['n_M_think']:2d}/{sy['n_adopted']:2d}({sy['M_think_rate']*100:4.1f}%)"
    )

print("\n=== EXACT FISHER & PAIRED PERMUTATION COMPARISONS ===")
for c in d["exact_comparisons"]:
    o = c["overall_RE_fisher"]
    a = c["authority_RE_fisher"]
    h = c.get("acc_h0_paired_perm", {})
    print(
        f"{c['pair']:44s} | 3Cue d={o['delta_pp']:+6.2f}pp (p2s={o['p_two_sided']:.5f}, p1s={o['p_greater_row1']:.5f}) | "
        f"Auth d={a['delta_pp']:+6.2f}pp (p2s={a['p_two_sided']:.5f}) | "
        f"h0 d={h.get('mean_diff',0)*100:+5.2f}pp (p2s={h.get('p_two_sided',1):.5f})"
    )

print("\n=== QWEN3-4B <THINK> THEOREM 1 AUDIT (ON-POLICY <THINK> FISHER!) ===")
for vn, kt in d["kl_and_theorem1"].items():
    if kt.get("theorem1_audit"):
        print(vn, json.dumps(kt["theorem1_audit"]["overall"]))
print("vLLM speeds:", json.dumps(d["vllm_speeds"], indent=2))
