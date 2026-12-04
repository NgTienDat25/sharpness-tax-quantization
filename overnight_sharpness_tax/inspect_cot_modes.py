import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture")

for fam, fn, targets in [
    ("qwen3", "pilot_6var_qwen3_FULL60.jsonl", ["mphard_569", "mphard_3134", "mphard_267", "mphard_3175", "mphard_304"]),
    ("smollm3", "pilot_6var_smollm3_FULL60.jsonl", ["mphard_366", "mphard_1964", "mphard_728", "mphard_2420", "mphard_2423"]),
]:
    print(f"\n================ {fam.upper()} RAW GENERATIONS FORENSICS ================")
    by_it_var = {}
    with open(ROOT / fn, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d["axis"] == "B" and d["item_id"] in targets:
                by_it_var.setdefault((d["item_id"], d["variant"]), []).append(d)
    for iid in targets:
        print(f"\n--- {fam} : {iid} ---")
        for var in ["FP16", "GPTQ4_g128", "RTN4_g128", "GPTQ3_g128", "RadFlip3_alpha_star"]:
            rs = by_it_var.get((iid, var), [])
            if not rs:
                continue
            acc = sum(1 for r in rs if r["correct"]) / len(rs)
            cap = sum(1 for r in rs if r.get("hit_cap")) / len(rs)
            tok_ok = [r["new_tokens"] for r in rs if r["correct"]]
            tok_no = [r["new_tokens"] for r in rs if not r["correct"]]
            ans_cnt = Counter(str(r.get("pred_norm", r.get("pred", "")))[:18] for r in rs).most_common(4)
            print(
                f"  {var:20s} | acc={acc:.2f} cap={cap:.2f} "
                f"| T_ok={sum(tok_ok)/len(tok_ok) if tok_ok else 0:5.0f} T_no={sum(tok_no)/len(tok_no) if tok_no else 0:5.0f} "
                f"| top_ans={ans_cnt}"
            )
