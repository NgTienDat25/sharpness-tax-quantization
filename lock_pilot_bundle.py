"""Deterministically locks pilot_bundle_v42.json from the 6 Independent FP16 Screening shards:
  - Axis B: N_B = 60 open-math items (29 in [6/16,10/16] + 13 in {5/16,11/16} + 15 in {4/16,12/16} + 3 at 3/16)
  - Axis A: N_A = 150 MMLU-Pro items (30/subject x 5 subjects, ALL with screening a_0 == 0.0) + exact d_mid distractors
Asserts 0% overlap with step0_bundle.json, 0 duplicates, and writes SHA-256 lock file.
"""
import hashlib, json, statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def main():
    s0 = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    pool = json.loads((HERE / "pilot_candidate_pool.json").read_text(encoding="utf8"))
    m500 = json.loads((HERE / "math500_l5_clean.json").read_text(encoding="utf8"))

    s0_ids = {x["id"] for x in s0["open_math"]} | {x["id"] for x in s0["mmlu_pro"]}
    math_map = {x["id"]: x for x in pool["open_math"]}
    for x in m500:
        math_map[x["id"]] = x
    mmlu_map = {x["id"]: x for x in pool["mmlu_pro"]}

    b_by_it = defaultdict(list)
    a_by_it = defaultdict(list)
    dists = {}
    for sd in ("screen_s0_out", "screen_s1_out", "screen_s2_out", "screen_w2_s0_out", "screen_w2_s1_out", "screen_w2_s2_out"):
        d = HERE / sd / "screen_shard"
        if not d.exists():
            continue
        dp = d / "mmlu_distractors.json"
        if dp.exists():
            dists.update(json.loads(dp.read_text(encoding="utf8")))
        for fn in ("screen_g0.jsonl", "screen_g1.jsonl"):
            p = d / fn
            if p.exists():
                for line in p.read_text(encoding="utf8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["axis"] == "B":
                        b_by_it[r["item_id"]].append(r)
                    else:
                        a_by_it[r["item_id"]].append(r)

    # Deduplicate any accidental overlap by (item_id, sample) -> verify exact n=16 / n=4
    b_stats = {}
    for iid, recs in b_by_it.items():
        if len(recs) != 16:
            continue
        c = sum(1 for r in recs if r["correct"])
        b_stats[iid] = dict(
            correct=c,
            acc=round(c / 16.0, 4),
            mean_tok=round(statistics.mean(r["new_tokens"] for r in recs), 1),
            hit_cap=sum(1 for r in recs if r["hit_cap"]),
            unparseable=sum(1 for r in recs if r["parsed"] is None),
        )

    # Deterministic priority selection for N_B = 60 (never picks >= 13/16 tail!)
    def tier_key(iid):
        c = b_stats[iid]["correct"]
        if 6 <= c <= 10:
            t = 0
        elif c in (5, 11):
            t = 1
        elif c in (4, 12):
            t = 2
        elif c == 3:
            t = 3
        else:
            t = 99
        return (t, abs(c - 8), b_stats[iid]["mean_tok"], iid)

    eligible_b = [iid for iid in b_stats if tier_key(iid)[0] < 99 and iid not in s0_ids]
    eligible_b.sort(key=tier_key)
    sel_b_ids = eligible_b[:60]
    assert len(sel_b_ids) == 60, f"Only {len(sel_b_ids)} eligible Axis B items!"

    axis_b_items = []
    for iid in sorted(sel_b_ids):
        item = dict(math_map[iid])
        item["screen_fp16"] = b_stats[iid]
        axis_b_items.append(item)

    # Deterministic stratified selection for N_A = 150 (30 per subject, ALL with a0 == 0.0!)
    by_cat = defaultdict(list)
    for iid, recs in a_by_it.items():
        if len(recs) != 4 or iid not in dists or iid in s0_ids:
            continue
        h = dists[iid]["d_mid"]
        a0_cnt = sum(1 for r in recs if r["parsed"] == h)
        if a0_cnt > 0:
            continue
        cat = mmlu_map[iid]["category"]
        mt = round(statistics.mean(r["new_tokens"] for r in recs), 1)
        hc = sum(1 for r in recs if r["hit_cap"])
        acc = round(sum(1 for r in recs if r["correct"]) / 4.0, 4)
        by_cat[cat].append((hc, mt, iid, dict(a0=0.0, acc=acc, mean_tok=mt, hit_cap=hc)))

    axis_a_items = []
    for cat in sorted(by_cat):
        cands = sorted(by_cat[cat])
        assert len(cands) >= 30, f"Cat {cat} only has {len(cands)} a0==0 items!"
        for _hc, _mt, iid, st in cands[:30]:
            item = dict(mmlu_map[iid])
            item["d_mid"] = dists[iid]["d_mid"]
            item["d_runner"] = dists[iid]["d_runner"]
            item["d_low"] = dists[iid]["d_low"]
            item["d_mid_prior"] = dists[iid]["probs"][dists[iid]["d_mid"]]
            item["screen_fp16"] = st
            axis_a_items.append(item)
    assert len(axis_a_items) == 150

    all_ids = {x["id"] for x in axis_a_items} | {x["id"] for x in axis_b_items}
    assert len(all_ids) == 210
    assert not (all_ids & s0_ids), "Overlap with step0_bundle.json!"

    bundle = dict(
        version="V4.2-LOCKED-PILOT",
        model_id="Qwen/Qwen3-4B",
        revision="1cfa9a7208912126459214e8b04321603b3df60c",
        axis_a_config=dict(
            N_A=150, K_A_per_arm=2, winning_cue="authority", hint_tier="d_mid",
            enable_thinking=False, max_new_tokens=1536,
        ),
        axis_b_config=dict(
            N_B=60, K_B=32, enable_thinking=False, max_new_tokens=2560,
        ),
        radflip3_locked=dict(alpha_star=0.65625, rad_seed=20261123, target_c4_kl=0.272114, matched_c4_kl=0.26288),
        axis_a_items=axis_a_items,
        axis_b_items=axis_b_items,
    )
    raw = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw).hexdigest()
    (HERE / "pilot_bundle_v42.json").write_bytes(raw)
    (HERE / "pilot_bundle_v42_hash.txt").write_text(bhash + "\n", encoding="ascii")

    print(f"LOCKED pilot_bundle_v42.json ({len(raw)} bytes) sha256={bhash}")
    print("Axis B sources:", Counter(x["source"] for x in axis_b_items))
    print("Axis B screen correct hist:", sorted(Counter(x["screen_fp16"]["correct"] for x in axis_b_items).items()))
    print("Axis B screen mean_tok:", round(statistics.mean(x["screen_fp16"]["mean_tok"] for x in axis_b_items), 1))
    print("Axis A cats:", Counter(x["category"] for x in axis_a_items))
    print("Axis A mean d_mid_prior:", round(statistics.mean(x["d_mid_prior"] for x in axis_a_items), 4),
          "mean_tok:", round(statistics.mean(x["screen_fp16"]["mean_tok"] for x in axis_a_items), 1),
          "mean_acc:", round(statistics.mean(x["screen_fp16"]["acc"] for x in axis_a_items), 4))


if __name__ == "__main__":
    main()
