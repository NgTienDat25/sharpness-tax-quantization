import json
from pathlib import Path

BASE = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture\overnight_sharpness_tax\gate1_v1_out")
d = json.loads((BASE / "gate1_v1_summary.json").read_text(encoding="utf-8"))

print("TOP KEYS:", list(d.keys()))
if "verdicts" in d:
    print("VERDICTS:", json.dumps(d["verdicts"], indent=2))

for fam, fd in d["families"].items():
    print("\n" + "=" * 80)
    print(f"FAMILY: {fam} | meta={fd.get('worker_meta')}")
    print("reliability:", fd.get("antithetic_reliability"))
    print("sub_keys:", list(fd.keys()))
    print("--- AXIS B ---")
    extremes = fd.get("axis_b_extremes", {})
    for k, v in fd.get("axis_b_correlations", {}).items():
        r0 = v["raw_vs_mean3bit"]
        r1 = v["partial_given_fp16"]
        r2 = v["partial_given_fp16_and_dlen"]
        ex = extremes.get(k, {})
        print(
            f"{k:24s} | raw={r0['r']:+.4f} (p={r0['p_two_sided']:.4f}) "
            f"| p_fp16={r1['r']:+.4f} (p={r1['p_two_sided']:.4f}) "
            f"| p_len={r2['r']:+.4f} (p={r2['p_two_sided']:.4f}) "
            f"| ex={ex}"
        )
    print("--- AXIS A ---")
    ax_a = fd.get("axis_a_verbal_vs_silent", fd.get("axis_a", {}))
    print(json.dumps(ax_a, indent=2)[:4000])
