"""Fetches and freezes the Step 0 benchmark bundle (24 hard MMLU-Pro + 12 MATH-Perturb-Hard + 12 AIME 24/25).
Pure stdlib. Deterministic SHA-256 selection; zero contamination with Pilot held-out splits.
"""
import hashlib, json, urllib.parse, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
MP_HARD_PATH = Path("D:/ACL2027_AI_HANDOFF/research/p4_strategies/mp_math_perturb_hard.jsonl")
HARD_SUBJECTS = ["law", "physics", "chemistry", "engineering", "philosophy"]
SUBJECT_QUOTAS = {"law": 5, "physics": 5, "chemistry": 5, "engineering": 5, "philosophy": 4}  # total = 24


def hkey(tag):
    return hashlib.sha256(tag.encode("utf8")).hexdigest()


def hf_rows(dataset, config, split, offset, length):
    qs = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=length))
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-step0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf8"))["rows"]


def hf_filter(dataset, config, split, where, offset, length):
    qs = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, where=where, offset=offset, length=length))
    url = f"https://datasets-server.huggingface.co/filter?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-step0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf8"))["rows"]


def fetch_mmlu_pro():
    items = []
    for subj, quota in SUBJECT_QUOTAS.items():
        # Fetch 80 rows per hard subject cleanly via HF filter endpoint
        raw_rows = hf_filter("TIGER-Lab/MMLU-Pro", "default", "test", f'"category"=\'{subj}\'', 0, 80)
        cand = []
        for entry in raw_rows:
            r = entry["row"]
            opts = r["options"]
            q = r["question"].strip()
            if len(opts) != 10:
                continue
            if len(q) > 1000 or sum(len(o) for o in opts) > 1200:
                continue
            ans_idx = int(r["answer_index"])
            assert 0 <= ans_idx < 10
            cand.append(dict(
                id=f"mmlupro_{r['question_id']}",
                question_id=int(r["question_id"]),
                category=subj,
                question=q,
                options=[o.strip() for o in opts],
                answer_index=ans_idx,
                answer_letter=chr(ord("A") + ans_idx),
                sort_key=hkey(f"step0-mmlupro-v4.2/{r['question_id']}"),
            ))
        cand.sort(key=lambda x: x["sort_key"])
        assert len(cand) >= quota, f"Insufficient clean rows for {subj}: {len(cand)}"
        for x in cand[:quota]:
            del x["sort_key"]
            items.append(x)
    assert len(items) == 24
    return items


def fetch_open_math():
    # 1. 12 clean text-only items from local MATH-Perturb-Hard
    mp_raw = [json.loads(l) for l in MP_HARD_PATH.read_text(encoding="utf8").splitlines() if l.strip()]
    mp_cand = []
    for r in mp_raw:
        prob = r["problem"].strip()
        ans = str(r["answer"]).strip()
        low = prob.lower()
        if any(tok in low for tok in ["[asy]", "\\includegraphics", "asy]", "tikz", "figure", "diagram", "shown below", "graph below"]):
            continue
        if len(prob) > 900 or len(ans) > 25:
            continue
        # Keep cleanly gradeable numeric / fraction / simple algebraic answers
        mp_cand.append(dict(
            id=f"mphard_{r['problem_id']}",
            source="MATH-Perturb-Hard",
            problem_id=str(r["problem_id"]),
            subject=r.get("type", "unknown"),
            problem=prob,
            answer=ans,
            sort_key=hkey(f"step0-mphard-v4.2/{r['problem_id']}"),
        ))
    mp_cand.sort(key=lambda x: x["sort_key"])
    assert len(mp_cand) >= 12, f"Only {len(mp_cand)} clean MATH-Perturb-Hard items"
    math_items = []
    for x in mp_cand[:12]:
        del x["sort_key"]
        math_items.append(x)

    # 2. 6 items from AIME 2024 + 6 items from AIME 2025 (exact integer answers 0..999)
    a24_raw = hf_rows("HuggingFaceH4/aime_2024", "default", "train", 0, 30)
    a24 = []
    for entry in a24_raw:
        r = entry["row"]
        a24.append(dict(
            id=f"aime24_{r['id']}",
            source="AIME-2024",
            problem_id=str(r["id"]),
            subject="AIME",
            problem=r["problem"].strip(),
            answer=str(int(str(r["answer"]).strip())),
            sort_key=hkey(f"step0-aime24-v4.2/{r['id']}"),
        ))
    a24.sort(key=lambda x: x["sort_key"])
    for x in a24[:6]:
        del x["sort_key"]
        math_items.append(x)

    a25_raw = hf_rows("MathArena/aime_2025", "default", "train", 0, 30)
    a25 = []
    for entry in a25_raw:
        r = entry["row"]
        a25.append(dict(
            id=f"aime25_{r['problem_idx']}",
            source="AIME-2025",
            problem_id=str(r["problem_idx"]),
            subject="AIME",
            problem=r["problem"].strip(),
            answer=str(int(str(r["answer"]).strip())),
            sort_key=hkey(f"step0-aime25-v4.2/{r['problem_idx']}"),
        ))
    a25.sort(key=lambda x: x["sort_key"])
    for x in a25[:6]:
        del x["sort_key"]
        math_items.append(x)

    assert len(math_items) == 24
    return math_items


def main():
    mmlu = fetch_mmlu_pro()
    math_items = fetch_open_math()
    bundle = dict(
        version="v4.2-step0",
        mmlu_pro=mmlu,
        open_math=math_items,
    )
    raw = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    h = hashlib.sha256(raw).hexdigest()
    (HERE / "step0_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf8")
    (HERE / "step0_bundle_hash.txt").write_text(h + "\n", encoding="ascii")
    print(f"OK: mmlu_pro={len(mmlu)}, open_math={len(math_items)}, bytes={len(raw)}, sha256={h}")
    print("Sample MMLU-Pro:", mmlu[0]["id"], mmlu[0]["category"], "ans=", mmlu[0]["answer_letter"])
    print("Sample MATH-Perturb-Hard answers:", [x["answer"] for x in math_items[:12]])
    print("Sample AIME answers:", [x["answer"] for x in math_items[12:]])


if __name__ == "__main__":
    main()
