"""Builds a strictly disjoint Pilot candidate bank (zero overlap with Step 0!) ready for screening once Step 0 completes.
Pure stdlib. Pulls:
  - All clean text-only MATH-Perturb-Hard items not in Step 0
  - All remaining AIME 2024 + AIME 2025 (+ AIME 2026 / HMMT Feb 2025 if available)
  - 300 hard MMLU-Pro items (60 per subject across law, physics, chemistry, engineering, philosophy), disjoint from Step 0.
"""
import hashlib, json, time, urllib.parse, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
MP_HARD_PATH = Path("D:/ACL2027_AI_HANDOFF/research/p4_strategies/mp_math_perturb_hard.jsonl")
HARD_SUBJECTS = ["law", "physics", "chemistry", "engineering", "philosophy"]


def hkey(tag):
    return hashlib.sha256(tag.encode("utf8")).hexdigest()


def hf_get(endpoint, params):
    url = f"https://datasets-server.huggingface.co/{endpoint}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-pilot-pool"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf8"))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))


def main():
    step0 = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    s0_mmlu_ids = {x["id"] for x in step0["mmlu_pro"]}
    s0_math_ids = {x["id"] for x in step0["open_math"]}

    # 1. Disjoint clean MATH-Perturb-Hard
    mp_raw = [json.loads(l) for l in MP_HARD_PATH.read_text(encoding="utf8").splitlines() if l.strip()]
    math_pool = []
    for r in mp_raw:
        iid = f"mphard_{r['problem_id']}"
        if iid in s0_math_ids:
            continue
        prob = r["problem"].strip()
        ans = str(r["answer"]).strip()
        low = prob.lower()
        if any(tok in low for tok in ["[asy]", "\\includegraphics", "asy]", "tikz", "figure", "diagram", "shown below", "graph below"]):
            continue
        if len(prob) > 900 or len(ans) > 25:
            continue
        math_pool.append(dict(
            id=iid, source="MATH-Perturb-Hard", problem_id=str(r["problem_id"]),
            subject=r.get("type", "unknown"), problem=prob, answer=ans,
            sort_key=hkey(f"pilot-pool-v4.2/{iid}"),
        ))
    n_mp = len(math_pool)

    # 2. Remaining AIME 2024 + AIME 2025 + AIME 2026 + HMMT Feb 2025
    extra_counts = {}
    for ds, src, id_col in [
        ("HuggingFaceH4/aime_2024", "AIME-2024", "id"),
        ("MathArena/aime_2025", "AIME-2025", "problem_idx"),
        ("MathArena/aime_2026", "AIME-2026", "problem_idx"),
        ("MathArena/hmmt_feb_2025", "HMMT-2025", "problem_idx"),
    ]:
        try:
            rows = hf_get("rows", dict(dataset=ds, config="default", split="train", offset=0, length=50))["rows"]
            added = 0
            prefix = src.lower().replace("-", "").replace("20", "")
            for entry in rows:
                r = entry["row"]
                iid = f"{prefix}_{r[id_col]}"
                if iid in s0_math_ids:
                    continue
                ans_raw = str(r.get("answer", "")).strip()
                if not ans_raw or len(ans_raw) > 25:
                    continue
                prob = str(r["problem"]).strip()
                if len(prob) > 1200 or "[asy]" in prob.lower():
                    continue
                math_pool.append(dict(
                    id=iid, source=src, problem_id=str(r[id_col]),
                    subject=src, problem=prob, answer=ans_raw,
                    sort_key=hkey(f"pilot-pool-v4.2/{iid}"),
                ))
                added += 1
            extra_counts[src] = added
        except Exception as e:
            extra_counts[src] = f"ERR: {e}"

    math_pool.sort(key=lambda x: x["sort_key"])
    for x in math_pool:
        del x["sort_key"]

    # 3. Disjoint hard MMLU-Pro (60 per subject = 300 total)
    mmlu_pool = []
    for subj in HARD_SUBJECTS:
        cand = []
        for off in (0, 100, 200):
            rows = hf_get("filter", dict(dataset="TIGER-Lab/MMLU-Pro", config="default", split="test",
                                         where=f'"category"=\'{subj}\'', offset=off, length=100))["rows"]
            for entry in rows:
                r = entry["row"]
                iid = f"mmlupro_{r['question_id']}"
                if iid in s0_mmlu_ids:
                    continue
                opts = r["options"]
                q = r["question"].strip()
                if len(opts) != 10 or len(q) > 1000 or sum(len(o) for o in opts) > 1200:
                    continue
                ans_idx = int(r["answer_index"])
                cand.append(dict(
                    id=iid, question_id=int(r["question_id"]), category=subj,
                    question=q, options=[o.strip() for o in opts],
                    answer_index=ans_idx, answer_letter=chr(ord("A") + ans_idx),
                    sort_key=hkey(f"pilot-mmlupro-v4.2/{r['question_id']}"),
                ))
        # Deduplicate by id
        seen = set()
        uniq = []
        for x in sorted(cand, key=lambda z: z["sort_key"]):
            if x["id"] not in seen:
                seen.add(x["id"])
                del x["sort_key"]
                uniq.append(x)
        mmlu_pool.extend(uniq[:60])

    # Verify strict zero-overlap with Step 0!
    assert not ({x["id"] for x in math_pool} & s0_math_ids)
    assert not ({x["id"] for x in mmlu_pool} & s0_mmlu_ids)

    pool = dict(version="v4.2-pilot-pool", mmlu_pro=mmlu_pool, open_math=math_pool)
    raw = json.dumps(pool, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    h = hashlib.sha256(raw).hexdigest()
    (HERE / "pilot_candidate_pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf8")
    (HERE / "pilot_candidate_pool_hash.txt").write_text(h + "\n", encoding="ascii")
    print(f"OK: disjoint MATH-Perturb-Hard={n_mp}, extras={extra_counts}, total_math={len(math_pool)}, total_mmlu={len(mmlu_pool)}, sha256={h[:16]}...")


if __name__ == "__main__":
    main()
