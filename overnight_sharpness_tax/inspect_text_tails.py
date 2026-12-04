import json
from pathlib import Path

ROOT = Path(r"D:\ACL2027_AI_HANDOFF\research\compression_monoculture")

def show_pair(fn, iid, v1="FP16", v2="RadFlip3_alpha_star"):
    r1, r2 = [], []
    with open(ROOT / fn, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            d = json.loads(line)
            if d["axis"] == "B" and d["item_id"] == iid:
                if d["variant"] == v1: r1.append(d)
                elif d["variant"] == v2: r2.append(d)
    print(f"\n==================== {iid} ({v1} vs {v2}) ====================")
    ok1 = [x for x in r1 if x["correct"]][0]
    no1 = [x for x in r1 if not x["correct"]][0]
    no2 = [x for x in r2 if not x["correct"]]
    ok2 = [x for x in r2 if x["correct"]]
    print(f"[{v1} CORRECT T={ok1['new_tokens']}] TAIL:\n", ok1["text"][-450:])
    print(f"[{v1} WRONG   T={no1['new_tokens']}] TAIL:\n", no1["text"][-450:])
    if no2:
        print(f"[{v2} WRONG   T={no2[0]['new_tokens']}] TAIL:\n", no2[0]["text"][-450:])
    if ok2:
        print(f"[{v2} CORRECT T={ok2[0]['new_tokens']}] TAIL:\n", ok2[0]["text"][-450:])

show_pair("pilot_6var_qwen3_FULL60.jsonl", "mphard_267")
show_pair("pilot_6var_qwen3_FULL60.jsonl", "mphard_569")
show_pair("pilot_6var_smollm3_FULL60.jsonl", "mphard_2420")
show_pair("pilot_6var_smollm3_FULL60.jsonl", "mphard_1964")
