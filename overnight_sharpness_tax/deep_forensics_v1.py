import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture")
OUT_V1 = ROOT / "overnight_sharpness_tax" / "gate1_v1_out"

import sys
sys.path.insert(0, str(ROOT / "overnight_sharpness_tax"))
from build_gate1_fisher import load_family_dataset

for fam in ("qwen3", "smollm3"):
    ds = load_family_dataset(fam)
    recs = [json.loads(l) for l in (OUT_V1 / f"gate1_v1_{fam}_traces.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b_by_it = defaultdict(lambda: {"pos": [], "neg": []})
    for r in recs:
        if r["axis"] == "B":
            b_by_it[r["item_id"]][r["sign_group"]].append(r)

    print(f"\n==================== {fam.upper()} DEEP FORENSICS ====================")
    print("Item            | FP16  | d3_acc | d3_lgt | n+ n- | T+     T-    | cap+ cap- | nll_s+ nll_s- | nll_m+ nll_m- | tun3_s+ tun3_s- | tun3_m+ tun3_m- | tun3_br+ tun3_br-")
    check_ids = list(dict.fromkeys(ds["anti_fragile_top5"] + ds["ultra_fragile_top5"] + ds["boosted_b_ids"]))
    for iid in check_ids:
        tgt = ds["axis_b_item_targets"][iid]
        pos, neg = b_by_it[iid]["pos"], b_by_it[iid]["neg"]
        if not pos or not neg:
            continue
        def avg(lst, k):
            return sum(x[k] for x in lst) / len(lst)
        tag = "AF" if iid in ds["anti_fragile_top5"] else ("UF" if iid in ds["ultra_fragile_top5"] else "LM")
        print(
            f"{iid:12s}[{tag}] | {tgt['fp16_acc']:.2f} | {tgt['mean_3bit_delta_acc']:+.2f}  | {tgt['mean_3bit_delta_logit']:+.2f}  "
            f"| {len(pos):2d} {len(neg):2d} | {avg(pos,'T_gen'):6.0f} {avg(neg,'T_gen'):6.0f} "
            f"| {avg(pos,'hit_cap'):.2f} {avg(neg,'hit_cap'):.2f} "
            f"| {avg(pos,'nll_sum'):6.1f} {avg(neg,'nll_sum'):6.1f} "
            f"| {avg(pos,'nll_mean'):.3f}  {avg(neg,'nll_mean'):.3f}  "
            f"| {avg(pos,'tun_eta3b_sum'):7.1f} {avg(neg,'tun_eta3b_sum'):7.1f} "
            f"| {avg(pos,'tun_eta3b_mean'):.3f}   {avg(neg,'tun_eta3b_mean'):.3f}   "
            f"| {avg(pos,'tun_eta3b_branch_mean'):.3f}    {avg(neg,'tun_eta3b_branch_mean'):.3f}"
        )

    # Check ALL simple FP16 trace statistics vs mean_3bit_delta_logit across all 60 items!
    rows = []
    for iid, tgt in sorted(ds["axis_b_item_targets"].items()):
        pos, neg = b_by_it[iid]["pos"], b_by_it[iid]["neg"]
        all_tr = pos + neg
        def avg(lst, k):
            return sum(x[k] for x in lst) / len(lst)
        rows.append({
            "iid": iid,
            "fp16_lgt": tgt["fp16_logit"],
            "y3": tgt["mean_3bit_delta_logit"],
            "yrf": tgt["var_delta_logits"].get("RadFlip3_alpha_star", 0.0),
            "yqr": tgt["var_delta_logits"].get("QuaRot3_g128", 0.0),
            # Unconditional (across ALL FP16 traces of item x, not pos minus neg!) AND conditional features:
            "all_T_mean": avg(all_tr, "T_gen"),
            "pos_T_mean": avg(pos, "T_gen"),
            "neg_T_mean": avg(neg, "T_gen"),
            "d_T": avg(pos, "T_gen") - avg(neg, "T_gen"),
            "neg_cap": avg(neg, "hit_cap"),
            "all_nll_sum": avg(all_tr, "nll_sum"),
            "pos_nll_sum": avg(pos, "nll_sum"),
            "neg_nll_sum": avg(neg, "nll_sum"),
            "d_nll_sum": avg(pos, "nll_sum") - avg(neg, "nll_sum"),
            "d_nll_mean": avg(pos, "nll_mean") - avg(neg, "nll_mean"),
            "all_tun3_sum": avg(all_tr, "tun_eta3b_sum"),
            "pos_tun3_sum": avg(pos, "tun_eta3b_sum"),
            "neg_tun3_sum": avg(neg, "tun_eta3b_sum"),
            "all_tun3_mean": avg(all_tr, "tun_eta3b_mean"),
            "pos_tun3_mean": avg(pos, "tun_eta3b_mean"),
            "neg_tun3_mean": avg(neg, "tun_eta3b_mean"),
            "all_margin_mean": avg(all_tr, "margin_mean"),
            "pos_margin_mean": avg(pos, "margin_mean"),
            "neg_margin_mean": avg(neg, "margin_mean"),
            "all_ent_mean": avg(all_tr, "ent_mean"),
            "t_div_mean": avg(all_tr, "t_div"),
        })

    from build_gate1_fisher import ANALYSIS_CODE
    ns = {}
    exec(ANALYSIS_CODE, ns)
    partial_r_and_perm_p = ns["partial_r_and_perm_p"]
    fp_l = [r["fp16_lgt"] for r in rows]
    y3 = [r["y3"] for r in rows]
    yrf = [r["yrf"] for r in rows]
    print(f"\n--- {fam.upper()} ALL CANDIDATE FP16 PREDICTORS vs y3 (partial | FP16) ---")
    cand_keys = [k for k in rows[0].keys() if k not in ("iid", "fp16_lgt", "y3", "yrf", "yqr")]
    for ck in cand_keys:
        vals = [r[ck] for r in rows]
        pr3 = partial_r_and_perm_p(vals, y3, [fp_l], 5000)
        pr_rf = partial_r_and_perm_p(vals, yrf, [fp_l], 5000)
        print(f"  {ck:20s} | part_r(y3)={pr3['r']:+.4f} (p={pr3['p_two_sided']:.4f}) | part_r(RadFlip3)={pr_rf['r']:+.4f} (p={pr_rf['p_two_sided']:.4f})")
