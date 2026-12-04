import json, statistics
from pathlib import Path
import sys
ROOT = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture")
sys.path.insert(0, str(ROOT / "overnight_sharpness_tax"))
from build_gate1_fisher import ANALYSIS_CODE, load_family_dataset
ns = {}
exec(ANALYSIS_CODE, ns)
partial_r_and_perm_p = ns["partial_r_and_perm_p"]

for fam in ("qwen3", "smollm3"):
    p = ROOT / "overnight_sharpness_tax" / "gate1_v1_out" / f"gate1_v1_{fam}_traces.jsonl"
    rs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rs_b = [r for r in rs if r["axis"] == "B"]
    tdivs = [r["t_div"] for r in rs_b]
    print(f"{fam}: n_B={len(tdivs)}, median t_div={statistics.median(tdivs)}, mean={statistics.mean(tdivs):.1f}, p90={sorted(tdivs)[int(0.9*len(tdivs))]}")

    ds = load_family_dataset(fam)
    items = sorted(ds["axis_b_item_targets"].values(), key=lambda x: x["item_id"])
    fp_l = [x["fp16_logit"] for x in items]
    y3 = [x["mean_3bit_delta_logit"] for x in items]
    for v4 in ("RTN4_g128", "GPTQ4_g128", "AWQ4_g128", "QuaRot4_g128"):
        if all(v4 in x["var_delta_logits"] for x in items):
            d4 = [x["var_delta_logits"][v4] for x in items]
            pr = partial_r_and_perm_p(d4, y3, [fp_l], 5000)
            print(f"  {fam} {v4:14s} vs mean_3bit_delta_logit: raw_r={ns['pearson_r'](d4, y3):+.4f}, part_r|FP16={pr['r']:+.4f} (p={pr['p_two_sided']:.6f})")
