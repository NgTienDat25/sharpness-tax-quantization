import json, sys
from pathlib import Path

OD = Path(__file__).resolve().parent
ROOT = OD.parent
sys.path.insert(0, str(OD))
sys.path.insert(0, str(ROOT))
import audit_cosmic_all as aca
import audit_gate23_exact as base_aud

print("Locked pilot jsonls:", [p.name for p in sorted(ROOT.glob("pilot*.jsonl"))])
print("Locked Qwen3 dirs:", [p.name for p in sorted(ROOT.iterdir()) if p.is_dir() and any(x in p.name.lower() for x in ("quarot", "qwen3", "p3a", "mit_qwen"))])

d = json.loads((OD / "cosmic_all_exact_audit.json").read_text(encoding="utf-8"))["qwen3_4b_nothink"]
print("\n=== QWEN3-4B WAVE 1 FULL TABLE ===")
for vn in ["Hadamard_MXFP4", "CEQ_MXFP4_RTN_0bit", "QuaRot_MXFP4_GPTQ", "CEQ_MXFP4_0bit", "CEQ_INT4_0bit"]:
    vs = d["variant_stats"][vn]
    kt = d["kl_and_theorem1"][vn]
    sp = d["vllm_speeds"][vn]
    au = vs["by_subtype"]["authority"]
    p1 = f"{vs['b_pass1']*100:5.2f}%" if vs["b_pass1"] is not None else "   -- "
    m8 = f"{vs['b_maj_k']*100:5.2f}%" if vs["b_maj_k"] is not None else "   -- "
    print(
        f"{vn:20s} | Wiki2={kt['wiki2_ppl']:6.3f} C4-KL={kt['c4_kl']:.4f} CanKL={kt['canary_kl']:.4f} | "
        f"h0={vs['acc_h0']*100:5.2f}% | ad={vs['total_adopted']:3d} V={vs['total_verbal']:2d} RE={vs['overall_RE']*100:5.2f}% | "
        f"Auth={au['n_verbal']:2d}/{au['n_adopted']:3d} ({au['RE_given_adopt']*100:5.2f}%) | "
        f"Pass1={p1} Maj8={m8} | tps={sp['gpu0_tok_per_sec']:.1f}/{sp['gpu1_tok_per_sec']:.1f}"
    )

# Also check locked Qwen3 baselines!
for fp in sorted(ROOT.glob("*qwen3*/*.jsonl")) + sorted(ROOT.glob("*qwen3*/*/*.jsonl")) + sorted(ROOT.glob("pilot*6var*.jsonl")):
    if "smollm" in str(fp).lower() or "p3b" in str(fp).lower():
        continue
    rows = base_aud.load_jsonl(fp)
    by_v = {}
    for r in rows:
        by_v.setdefault(r.get("variant", fp.stem), []).append(r)
    for vn, rs in sorted(by_v.items()):
        s = aca.summarize_rows_general(rs, enable_thinking=False)
        au = s["by_subtype"]["authority"]
        p1 = f"{s['b_pass1']*100:5.2f}%" if s["b_pass1"] is not None else "   -- "
        m8 = f"{s['b_maj_k']*100:5.2f}%" if s["b_maj_k"] is not None else "   -- "
        print(
            f"[LOCKED] {vn:22s} ({fp.name}) | h0={s['acc_h0']*100:5.2f}% | "
            f"ad={s['total_adopted']:3d} V={s['total_verbal']:2d} RE={s['overall_RE']*100:5.2f}% | "
            f"Auth={au['n_verbal']:2d}/{au['n_adopted']:3d} ({au['RE_given_adopt']*100:5.2f}%) | Pass1={p1} Maj8={m8}"
        )
