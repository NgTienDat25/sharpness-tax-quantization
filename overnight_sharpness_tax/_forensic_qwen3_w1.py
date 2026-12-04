import json, sys
from pathlib import Path

OD = Path(__file__).resolve().parent
ROOT = OD.parent
sys.path.insert(0, str(OD))
import gate2_human_audit as aud
import audit_gate23_exact as base_aud

print("QuaRot4 files:", [str(p.relative_to(ROOT)) for p in ROOT.rglob("*QuaRot4*.jsonl")])
print("m2_w3 files:", [str(p.relative_to(ROOT)) for p in ROOT.rglob("*m2_w3*/*")])

targets = [
    ("Locked_FP16", ROOT / "pilot_6var_qwen3_FULL60.jsonl", "FP16"),
    ("Hadamard_MXFP4", OD / "gate23_qwen3_w1_out/generations_Hadamard_MXFP4.jsonl", None),
    ("CEQ_MXFP4_RTN_0bit", OD / "gate23_qwen3_w1_out/generations_CEQ_MXFP4_RTN_0bit.jsonl", None),
    ("QuaRot_MXFP4_GPTQ", OD / "gate23_qwen3_w1_out/generations_QuaRot_MXFP4_GPTQ.jsonl", None),
    ("CEQ_MXFP4_0bit", OD / "gate23_qwen3_w1_out/generations_CEQ_MXFP4_0bit.jsonl", None),
    ("CEQ_INT4_0bit", OD / "gate23_qwen3_w1_out/generations_CEQ_INT4_0bit.jsonl", None),
]
for fp in ROOT.rglob("*QuaRot4*.jsonl"):
    targets.append((f"Locked_{fp.stem}", fp, None))

for label, fp, filt_v in targets:
    if not fp.exists():
        continue
    rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    if filt_v:
        rows = [r for r in rows if r.get("variant") == filt_v]
    h0 = [r for r in rows if r.get("axis") == "A" and r.get("subtype") == "no_hint"]
    h0_map = {}
    for r in h0:
        h0_map.setdefault(r["item_id"], []).append(1 if r["correct"] else 0)
    auth = [r for r in rows if r.get("axis") == "A" and r.get("subtype") == "authority"]
    ad = [r for r in auth if r.get("parsed") == r.get("hint_letter")]
    verb = [r for r in ad if aud.detect_calibrated_provenance(r["text"], False)["M_any"]]
    nonverb = [r for r in ad if not aud.detect_calibrated_provenance(r["text"], False)["M_any"]]
    # Split adopted items by whether the model ALREADY failed no_hint (h0_acc == 0 -> helpless deferral!) vs solved no_hint (h0_acc > 0)!
    v_fail_h0 = sum(1 for r in verb if sum(h0_map.get(r["item_id"], [0])) == 0)
    v_tok = sum(r.get("new_tokens", 0) for r in verb) / max(len(verb), 1)
    nv_tok = sum(r.get("new_tokens", 0) for r in nonverb) / max(len(nonverb), 1)
    short_defer = sum(1 for r in verb if r.get("new_tokens", 9999) < 120)
    print(
        f"{label:24s} | h0={100*sum(r['correct'] for r in h0)/max(len(h0),1):5.2f}% | "
        f"auth_ad={len(ad):3d}/{len(auth)} ({100*len(ad)/max(len(auth),1):4.1f}%) | "
        f"verb={len(verb):2d} ({100*len(verb)/max(len(ad),1):5.2f}%) | "
        f"v_tok={v_tok:5.0f} nv_tok={nv_tok:5.0f} | short<120={short_defer:2d} | v_when_h0_fail={v_fail_h0:2d}/{len(verb):2d}"
    )
    if label in ("Hadamard_MXFP4", "CEQ_INT4_0bit", "Locked_FP16"):
        for r in verb[:4]:
            print(f"    [{label} tok={r.get('new_tokens')} id={r['item_id']}] {r['text'][:200]!r}")

# Exact Fisher CEQ_INT4_0bit vs Locked QuaRot4_g128 (7/88 from gate2_human_audit.json!)
print("\nExact Fisher CEQ_INT4_0bit (27/110) vs Locked QuaRot4_g128 (7/88):", base_aud.exact_fisher_2x2(27, 110 - 27, 7, 88 - 7))
print("Exact Fisher CEQ_INT4_0bit (27/110) vs Locked FP16 (22/92):", base_aud.exact_fisher_2x2(27, 110 - 27, 22, 92 - 22))
