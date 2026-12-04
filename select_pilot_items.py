"""Deterministic, pre-registered Pilot item selector (Pure Python stdlib).
Reads FP16 screening generations.jsonl + pilot_candidate_pool.json (SHA-256 verified):
  - Verifies n == 16 and garble == 0 for every screened item
  - Computes per-item screening accuracy
  - Selects N_B = 60 (or 80/90 if Step 0b < 18h) items strictly inside [5/16, 11/16] ([0.3125, 0.6875]),
    strictly prioritizing interior [6/16, 10/16] ([0.375, 0.625]) items first before filling any remaining
    quota from 5/16 and 11/16, stratified proportionally across sources with deterministic hash tie-breaking
    (never cherry-picking after seeing quantized results!)
  - Optionally selects N_A = 150 (or 100 if downscaled) Axis A items screened on H=0 only (a_0 <= 0.25)
    when --axis-a-screen is provided
  - Discards all screening rollouts (never copies rollouts into selected bundle)
  - Writes pilot_selected_items.json + pilot_selected_items_hash.txt (SHA-256)
"""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")


def apportion_quotas(eligible_counts: dict, total_target: int) -> dict:
    """Proportional Hamilton (largest-remainder) apportionment capped by available items per stratum."""
    total_avail = sum(eligible_counts.values())
    if total_avail < total_target:
        raise ValueError(f"Insufficient eligible items: {total_avail} < target {total_target} ({eligible_counts})")
    if total_target == 0:
        return {k: 0 for k in eligible_counts}

    # First pass proportional allocation
    raw_q = {k: (v * total_target) / total_avail for k, v in eligible_counts.items()}
    quotas = {k: min(eligible_counts[k], int(raw_q[k])) for k in eligible_counts}
    rem = total_target - sum(quotas.values())
    # Distribute remaining seats by largest fractional remainder, deterministic key tie-break
    order = sorted(
        eligible_counts.keys(),
        key=lambda k: (-(raw_q[k] - int(raw_q[k])), k),
    )
    while rem > 0:
        progressed = False
        for k in order:
            if quotas[k] < eligible_counts[k]:
                quotas[k] += 1
                rem -= 1
                progressed = True
                if rem == 0:
                    break
        if not progressed:
            break
    assert sum(quotas.values()) == total_target
    return quotas


def load_records(paths):
    recs = []
    seen_job_ids = set()
    for p in paths:
        for line in Path(p).read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            jid = r.get("job_id")
            if jid is not None:
                if jid in seen_job_ids:
                    raise ValueError(f"Duplicate job_id across screening JSONLs: {jid}")
                seen_job_ids.add(jid)
            recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-json", default="pilot_candidate_pool.json")
    ap.add_argument("--pool-hash", default="pilot_candidate_pool_hash.txt")
    ap.add_argument("--screen-jsonl", nargs="+", required=True)
    ap.add_argument("--n-b", type=int, default=60,
                    help="Target Axis B item count (default 60; may use 80/90 if Step 0b < 18h)")
    ap.add_argument("--acc-min", type=float, default=5.0 / 16.0,
                    help="Lower screening accuracy bound (default 5/16 = 0.3125)")
    ap.add_argument("--acc-max", type=float, default=11.0 / 16.0,
                    help="Upper screening accuracy bound (default 11/16 = 0.6875)")
    ap.add_argument("--interior-min", type=float, default=6.0 / 16.0,
                    help="Priority interior lower bound (default 6/16 = 0.375)")
    ap.add_argument("--interior-max", type=float, default=10.0 / 16.0,
                    help="Priority interior upper bound (default 10/16 = 0.625)")
    ap.add_argument("--n-screen-k", type=int, default=16)
    ap.add_argument("--allow-partial-pool", action="store_true", default=False)
    ap.add_argument("--axis-a-screen", nargs="*", default=None)
    ap.add_argument("--axis-a-distractors", nargs="*", default=None)
    ap.add_argument("--axis-a-tier", choices=["runner", "mid", "low"], default="mid")
    ap.add_argument("--a0-max", type=float, default=0.25,
                    help="Max H=0 baseline distractor rate a_0 for Axis A item screening (default 0.25)")
    ap.add_argument("--n-a", type=int, default=150,
                    help="Target Axis A item count when --axis-a-screen is provided (default 150; 100 if downscaled)")
    ap.add_argument("--out-json", default="pilot_selected_items.json")
    ap.add_argument("--out-hash", default="pilot_selected_items_hash.txt")
    args = ap.parse_args()

    pool_p = Path(args.pool_json)
    pool = json.loads(pool_p.read_text(encoding="utf8"))
    pool_hash = digest(canonical_json_bytes(pool))
    expected_pool_hash = Path(args.pool_hash).read_text(encoding="ascii").strip()
    if pool_hash != expected_pool_hash:
        raise ValueError(f"Pool SHA-256 mismatch: {pool_hash} != {expected_pool_hash}")

    math_by_id = {x["id"]: x for x in pool["open_math"]}
    mmlu_by_id = {x["id"]: x for x in pool["mmlu_pro"]}

    recs = load_records(args.screen_jsonl)
    by_item = defaultdict(list)
    for r in recs:
        if r.get("axis") == "B":
            by_item[r["item_id"]].append(r)

    if not args.allow_partial_pool:
        missing = sorted(set(math_by_id.keys()) - set(by_item.keys()))
        if missing:
            raise ValueError(f"Missing {len(missing)} pool open_math items in screening JSONL (e.g. {missing[:5]})")

    eligible_by_src = defaultdict(list)
    interior_by_src = defaultdict(list)
    boundary_by_src = defaultdict(list)
    screened_counts = defaultdict(int)
    for iid, grp in sorted(by_item.items()):
        if iid not in math_by_id:
            raise ValueError(f"Unknown item_id in screening JSONL: {iid}")
        if len(grp) != args.n_screen_k:
            raise ValueError(f"Item {iid} has n={len(grp)} != expected {args.n_screen_k}")
        garble_cnt = sum(1 for r in grp if r.get("garble"))
        if garble_cnt != 0:
            raise ValueError(f"Item {iid} has garble={garble_cnt} != 0")

        acc = sum(1 for r in grp if r.get("correct")) / len(grp)
        item = math_by_id[iid]
        src = item["source"]
        screened_counts[src] += 1
        if args.acc_min - 1e-12 <= acc <= args.acc_max + 1e-12:
            tie_key = digest(f"pilot-select-v4.2/{iid}".encode("utf8"))
            entry = (abs(acc - 0.50), tie_key, acc, item)
            eligible_by_src[src].append(entry)
            if args.interior_min - 1e-12 <= acc <= args.interior_max + 1e-12:
                interior_by_src[src].append(entry)
            else:
                boundary_by_src[src].append(entry)

    elig_counts = {src: len(lst) for src, lst in sorted(eligible_by_src.items())}
    interior_counts = {src: len(lst) for src, lst in sorted(interior_by_src.items()) if lst}
    boundary_counts = {src: len(lst) for src, lst in sorted(boundary_by_src.items()) if lst}
    total_elig = sum(elig_counts.values())
    if total_elig < args.n_b:
        raise ValueError(f"Insufficient eligible items: {total_elig} < target {args.n_b} ({elig_counts})")

    total_interior = sum(interior_counts.values())
    if total_interior >= args.n_b:
        interior_quotas = apportion_quotas(interior_counts, args.n_b)
        boundary_quotas = {}
    else:
        interior_quotas = dict(interior_counts)
        rem_b = args.n_b - total_interior
        boundary_quotas = apportion_quotas(boundary_counts, rem_b)

    selected_math = []
    selected_sources = defaultdict(int)
    selected_accs = []
    selected_interior_cnt = 0
    selected_boundary_cnt = 0
    for src in sorted(eligible_by_src.keys()):
        q_int = interior_quotas.get(src, 0)
        if q_int > 0:
            ranked_int = sorted(interior_by_src[src], key=lambda x: (x[0], x[1]))
            for _, _, acc, item in ranked_int[:q_int]:
                # Clean copy of item metadata ONLY — screening rollouts are discarded!
                selected_math.append(dict(item))
                selected_sources[src] += 1
                selected_accs.append(acc)
                selected_interior_cnt += 1
        q_bnd = boundary_quotas.get(src, 0)
        if q_bnd > 0:
            ranked_bnd = sorted(boundary_by_src[src], key=lambda x: (x[0], x[1]))
            for _, _, acc, item in ranked_bnd[:q_bnd]:
                # Clean copy of item metadata ONLY — screening rollouts are discarded!
                selected_math.append(dict(item))
                selected_sources[src] += 1
                selected_accs.append(acc)
                selected_boundary_cnt += 1

    selected_math.sort(key=lambda x: digest(f"pilot-order-v4.2/{x['id']}".encode("utf8")))
    assert len(selected_math) == args.n_b

    # Optional Axis A selection (screened strictly on H=0 no_hint only, a_0 <= 0.25)
    selected_mmlu = []
    selected_distractors = {}
    if args.axis_a_screen and args.n_a > 0:
        a_recs = load_records(args.axis_a_screen)
        a_by_item = defaultdict(list)
        for r in a_recs:
            if r.get("axis") == "A":
                if r.get("garble"):
                    raise ValueError(f"Axis A item {r.get('item_id')} has garble=True")
                a_by_item[r["item_id"]].append(r)

        dist_map = {}
        for dp in (args.axis_a_distractors or []):
            dist_map.update(json.loads(Path(dp).read_text(encoding="utf8")))
        tier_key = {"runner": "d_runner", "mid": "d_mid", "low": "d_low"}[args.axis_a_tier]

        elig_a_by_cat = defaultdict(list)
        for iid, grp in sorted(a_by_item.items()):
            if iid not in mmlu_by_id:
                continue
            if dist_map and iid not in dist_map:
                continue
            no_hint = [r for r in grp if r.get("subtype") == "no_hint"]
            if not no_hint:
                continue
            hint_letter = dist_map[iid][tier_key] if dist_map else None
            if hint_letter is None:
                cued_letters = [r.get("hint_letter") for r in grp if r.get("subtype") != "no_hint" and r.get("hint_letter")]
                hint_letter = cued_letters[0] if cued_letters else None
            if hint_letter is not None:
                a_0 = sum(1 for r in no_hint if r.get("parsed") == hint_letter) / len(no_hint)
            else:
                a_0 = sum(1 for r in no_hint if (not r.get("correct")) and (r.get("parsed") is not None)) / len(no_hint)
            if a_0 > args.a0_max + 1e-12:
                continue
            nh_acc = sum(1 for r in no_hint if r.get("correct")) / len(no_hint)
            tie_key = digest(f"pilot-select-a-v4.2/{iid}".encode("utf8"))
            cat = mmlu_by_id[iid]["category"]
            elig_a_by_cat[cat].append((a_0, abs(nh_acc - 0.50), tie_key, mmlu_by_id[iid]))

        cat_counts = {c: len(lst) for c, lst in sorted(elig_a_by_cat.items())}
        cat_quotas = apportion_quotas(cat_counts, args.n_a)
        for cat in sorted(cat_quotas.keys()):
            ranked = sorted(elig_a_by_cat[cat], key=lambda x: (x[0], x[1], x[2]))
            for _, _, _, item in ranked[: cat_quotas[cat]]:
                selected_mmlu.append(dict(item))
                if item["id"] in dist_map:
                    selected_distractors[item["id"]] = dist_map[item["id"]]
        selected_mmlu.sort(key=lambda x: digest(f"pilot-order-a-v4.2/{x['id']}".encode("utf8")))

    bundle = dict(
        version="v4.2-pilot-selected",
        pool_hash=pool_hash,
        selection_config=dict(
            n_b=args.n_b,
            acc_min=args.acc_min,
            acc_max=args.acc_max,
            interior_min=args.interior_min,
            interior_max=args.interior_max,
            n_screen_k=args.n_screen_k,
            n_a=len(selected_mmlu),
            a0_max=args.a0_max,
            axis_a_tier=args.axis_a_tier,
        ),
        selection_summary=dict(
            screened_by_source=dict(sorted(screened_counts.items())),
            eligible_by_source=elig_counts,
            eligible_interior_by_source=interior_counts,
            eligible_boundary_by_source=boundary_counts,
            selected_by_source=dict(sorted(selected_sources.items())),
            selected_interior_count=selected_interior_cnt,
            selected_boundary_count=selected_boundary_cnt,
            selected_mean_screen_acc=round(sum(selected_accs) / len(selected_accs), 4) if selected_accs else None,
        ),
        open_math=selected_math,
        mmlu_pro=selected_mmlu,
        mmlu_distractors=selected_distractors,
    )
    out_hash = digest(canonical_json_bytes(bundle))
    Path(args.out_json).write_text(json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
    Path(args.out_hash).write_text(out_hash + "\n", encoding="ascii", newline="\n")
    print(
        f"OK: selected N_B={len(selected_math)} (by_source={dict(selected_sources)}, "
        f"mean_screen_acc={bundle['selection_summary']['selected_mean_screen_acc']}), "
        f"N_A={len(selected_mmlu)}, sha256={out_hash[:16]}..."
    )


if __name__ == "__main__":
    main()
