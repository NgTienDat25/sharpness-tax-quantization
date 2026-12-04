import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture")
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "overnight_sharpness_tax"))
from pilot_v42_runner import extract_math_boxed, norm_math
from build_gate1_fisher import ANALYSIS_CODE, load_family_dataset

ns = {}
exec(ANALYSIS_CODE, ns)
partial_r_and_perm_p = ns["partial_r_and_perm_p"]

BT_RE = re.compile(r"\b(wait|hold on|actually|double-check|mistake|reconsider|let's check again|let me re-evaluate)\b", re.I)

for fam, fn in [("qwen3", "pilot_6var_qwen3_FULL60.jsonl"), ("smollm3", "pilot_6var_smollm3_FULL60.jsonl")]:
    ds = load_family_dataset(fam)
    by_var = defaultdict(lambda: defaultdict(list))
    with open(ROOT / fn, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d["axis"] == "B":
                by_var[d["variant"]][d["item_id"]].append(d)

    print(f"\n================ {fam.upper()} VARIANTS IN FILE: {list(by_var.keys())} ================")
    item_feats = []
    for iid, tgt in sorted(ds["axis_b_item_targets"].items()):
        fp_all = by_var["FP16"][iid] + by_var.get("FP16_AA", {}).get(iid, [])
        n = len(fp_all)
        ok_rs = [r for r in fp_all if r["correct"]]
        no_rs = [r for r in fp_all if not r["correct"]]

        # Extract normalized answers for every rollout!
        preds_all = [norm_math(extract_math_boxed(r["text"], bool(r.get("enable_thinking", False)))) for r in fp_all]
        preds_no = [norm_math(extract_math_boxed(r["text"], bool(r.get("enable_thinking", False)))) for r in no_rs]
        valid_no = [p for p in preds_no if p is not None and p != ""]
        no_cnt = Counter(valid_no)
        top_wrong_share_among_wrong = (no_cnt.most_common(1)[0][1] / len(no_rs)) if (no_cnt and no_rs) else 0.0
        top_wrong_share_total = (no_cnt.most_common(1)[0][1] / n) if no_cnt else 0.0
        none_share_among_wrong = sum(1 for p in preds_no if not p) / max(len(no_rs), 1)
        cap_rate_all = sum(1 for r in fp_all if r.get("hit_cap")) / n
        cap_rate_wrong = sum(1 for r in no_rs if r.get("hit_cap")) / max(len(no_rs), 1)

        # Answer entropy over distinct extracted answers (treating None/cap as distinct failure or grouped)
        ans_cnt = Counter(p if p else f"__NONE_{i}__" for i, p in enumerate(preds_all))
        ent_ans = -sum((c / n) * math.log(c / n) for c in ans_cnt.values())
        n_unique_wrong = len(set(valid_no)) / max(len(valid_no), 1)

        # Backtracking rates in pos vs neg
        bt_all = sum(len(BT_RE.findall(r["text"])) for r in fp_all) / n
        bt_ok = sum(len(BT_RE.findall(r["text"])) for r in ok_rs) / max(len(ok_rs), 1)
        bt_no = sum(len(BT_RE.findall(r["text"])) for r in no_rs) / max(len(no_rs), 1)

        # Length distribution features
        len_ok = sum(r["new_tokens"] for r in ok_rs) / max(len(ok_rs), 1)
        len_no = sum(r["new_tokens"] for r in no_rs) / max(len(no_rs), 1)
        len_all = sum(r["new_tokens"] for r in fp_all) / n
        len_ratio = math.log(max(len_ok, 1.0) / max(len_no, 1.0))

        # Check FP16 vs FP16_AA drift!
        p1 = sum(1 for r in by_var["FP16"][iid] if r["correct"]) / len(by_var["FP16"][iid])
        p2 = sum(1 for r in by_var["FP16_AA"][iid] if r["correct"]) / len(by_var["FP16_AA"][iid]) if "FP16_AA" in by_var else p1
        p_pool = len(ok_rs) / n
        logit_pool = math.log((len(ok_rs) + 0.5) / (len(no_rs) + 0.5))
        # True delta logit relative to 64-sample pooled FP16!
        y3_vs_pool = sum(
            math.log((round(tgt["var_accs"][v] * 32) + 0.5) / (32 - round(tgt["var_accs"][v] * 32) + 0.5)) - logit_pool
            for v in ("RadFlip3_alpha_star", "QuaRot3_g128", "GPTQ3_g128", "AWQ3_g128")
            if v in tgt["var_accs"]
        ) / 4.0

        item_feats.append({
            "iid": iid,
            "fp16_lgt": tgt["fp16_logit"],
            "logit_pool": logit_pool,
            "p1_minus_p2": p1 - p2,
            "y3": tgt["mean_3bit_delta_logit"],
            "y3_pool": y3_vs_pool,
            "top_wrong_among_wrong": top_wrong_share_among_wrong,
            "top_wrong_total": top_wrong_share_total,
            "none_among_wrong": none_share_among_wrong,
            "cap_all": cap_rate_all,
            "cap_wrong": cap_rate_wrong,
            "ent_ans": ent_ans,
            "uniq_wrong_frac": n_unique_wrong,
            "bt_all": bt_all,
            "bt_ok": bt_ok,
            "bt_no": bt_no,
            "d_bt": bt_ok - bt_no,
            "len_all": len_all,
            "len_ok": len_ok,
            "len_no": len_no,
            "len_ratio": len_ratio,
        })

    fp_l = [r["fp16_lgt"] for r in item_feats]
    lp_l = [r["logit_pool"] for r in item_feats]
    y3 = [r["y3"] for r in item_feats]
    y3p = [r["y3_pool"] for r in item_feats]
    print(f"Check regression-to-mean artifact (p1_minus_p2 vs y3): r={partial_r_and_perm_p([r['p1_minus_p2'] for r in item_feats], y3, [fp_l], 2000)['r']:+.4f}")
    print(f"Check y3 vs y3_pool (64-sample FP16): r={partial_r_and_perm_p(y3, y3p, None, 1000)['r']:+.4f}")
    for k in [
        "top_wrong_among_wrong", "top_wrong_total", "none_among_wrong", "cap_all", "cap_wrong",
        "ent_ans", "uniq_wrong_frac", "bt_all", "bt_ok", "bt_no", "d_bt",
        "len_all", "len_ok", "len_no", "len_ratio"
    ]:
        pr1 = partial_r_and_perm_p([r[k] for r in item_feats], y3, [fp_l], 5000)
        pr2 = partial_r_and_perm_p([r[k] for r in item_feats], y3p, [lp_l], 5000)
        print(f"  {k:24s} | part_r(y3|fp32)={pr1['r']:+.4f} (p={pr1['p_two_sided']:.4f}) | part_r(y3_pool|fp64)={pr2['r']:+.4f} (p={pr2['p_two_sided']:.4f})")
