import json
from pathlib import Path

BASE = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture\overnight_sharpness_tax\gate1_v1_out")
d = json.loads((BASE / "gate1_v1_summary.json").read_text(encoding="utf-8"))

for fam, fd in d["families"].items():
    print("\n" + "#" * 90)
    print(f"FAMILY: {fam}")
    print("--- AXIS B EXTREMES TOP 5 ---")
    for k, ex in fd.get("axis_b_extremes_top5", {}).items():
        t = ex.get("uf_minus_af_test", {})
        print(f"  {k:24s} | AF_mean={ex.get('af_mean'):+.5f} (neg={ex.get('af_neg_cnt')}/5) | UF_mean={ex.get('uf_mean'):+.5f} (pos={ex.get('uf_pos_cnt')}/5) | AUROC(UF>AF)={t.get('auroc')} | p_gt={t.get('p_perm_mean_greater')}")
    print("--- AXIS A ALL GROUPS ---")
    for grp, gd in fd.get("axis_a_verbal_vs_silent", {}).items():
        print(f"  GROUP: {grp} (n_v={gd.get('n_verbal')}, n_s={gd.get('n_silent')})")
        for m, md in gd.get("metrics", {}).items():
            tg = md.get("two_group", {})
            pr = md.get("partial_r_given_acc0", {})
            h0 = md.get("h0_subtracted", {})
            print(
                f"    {m:24s} | raw diff={tg.get('diff'):+.4f} AUROC={tg.get('auroc'):.3f} p_gt={tg.get('p_perm_mean_greater'):.4f} "
                f"| part_r|acc0={pr.get('r'):+.4f} (p={pr.get('p_two_sided'):.4f}) "
                f"| h0_sub diff={h0.get('diff'):+.4f} AUROC={h0.get('auroc'):.3f} p_gt={h0.get('p_perm_mean_greater'):.4f}"
            )
