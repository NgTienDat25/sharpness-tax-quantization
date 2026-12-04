"""Silent Python background watcher for Kaggle kernels (ZERO LLM wakeups until terminal state!).

Strictly enforces:
1. Sleeps internally via time.sleep(sleep_sec) -> 0 schedule calls, 0 intermediate LLM token burn.
2. Aborts & wakes LLM if any kernel stays QUEUED > max_queued_min (default 20.0 min).
3. Wakes LLM ONCE when all watched kernels finish (COMPLETE / ERROR / CANCELLED), auto-downloading COMPLETE outputs
   and reporting live remaining quotas for acc_a (bnhmcnh) & acc_b (tnm1nh309).
4. Zero KGAT_ token leak anywhere in stdout/files.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from kaggle_ops import (
    assert_no_token_leak,
    download_kernel_outputs,
    get_quota_and_active,
    kernel_status,
)

TERMINAL_TOKENS = ("COMPLETE", "ERROR", "CANCEL", "CANCELLED")


def is_terminal(status_str: str) -> bool:
    up = status_str.upper()
    return any(tok in up for tok in TERMINAL_TOKENS)


def is_queued(status_str: str) -> bool:
    return "QUEUED" in status_str.upper()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--watch",
        nargs="+",
        required=True,
        help="List of acc_key:owner/slug[:dest_dir] items to monitor until completion.",
    )
    ap.add_argument("--sleep-sec", type=int, default=90)
    ap.add_argument("--max-queued-min", type=float, default=20.0)
    ap.add_argument("--heartbeat-json", default=str(THIS_DIR / "wait_kaggle_heartbeat.json"))
    args = ap.parse_args()

    targets = []
    for spec in args.watch:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            raise ValueError(f"Invalid --watch spec (expected acc_key:owner/slug[:dest_dir]): {spec}")
        acc_key, kslug = parts[0], parts[1]
        dest_dir = Path(parts[2]) if len(parts) == 3 and parts[2] else None
        targets.append({"acc_key": acc_key, "slug": kslug, "dest_dir": dest_dir})

    t_start = time.monotonic()
    queued_since: dict[str, float | None] = {t["slug"]: None for t in targets}
    done_results: dict[str, dict] = {}
    poll_idx = 0

    while len(done_results) < len(targets):
        poll_idx += 1
        now = time.monotonic()
        snapshot = {"elapsed_min": round((now - t_start) / 60.0, 2), "poll": poll_idx, "kernels": {}}

        queued_timeout_hit = False
        error_hit = False
        for t in targets:
            slug = t["slug"]
            if slug in done_results:
                snapshot["kernels"][slug] = done_results[slug]
                continue

            try:
                st = kernel_status(t["acc_key"], slug)
            except Exception as exc:
                msg = str(exc)
                assert_no_token_leak(msg)
                snapshot["kernels"][slug] = {"transient_poll_error": msg[:240]}
                continue

            s_str = st["status"]
            if is_queued(s_str):
                if queued_since[slug] is None:
                    queued_since[slug] = now
                q_min = (now - queued_since[slug]) / 60.0
                st["queued_minutes"] = round(q_min, 2)
                if q_min > args.max_queued_min:
                    st["verdict"] = "QUEUED_TIMEOUT"
                    done_results[slug] = st
                    queued_timeout_hit = True
            else:
                queued_since[slug] = None

            if is_terminal(s_str):
                if "COMPLETE" in s_str.upper():
                    if t["dest_dir"] is not None:
                        dl_files = download_kernel_outputs(t["acc_key"], slug, t["dest_dir"])
                        st["downloaded_files"] = dl_files
                        st["dest_dir"] = str(t["dest_dir"])
                else:
                    error_hit = True
                done_results[slug] = st

            snapshot["kernels"][slug] = st

        hb_txt = json.dumps(snapshot, indent=2)
        assert_no_token_leak(hb_txt)
        Path(args.heartbeat_json).write_text(hb_txt, encoding="utf-8")

        if queued_timeout_hit or error_hit or len(done_results) >= len(targets):
            break

        time.sleep(max(30, int(args.sleep_sec)))

    # Final single wakeup report with live remaining quotas on all configured accounts!
    qa = get_quota_and_active("acc_a")
    qb = get_quota_and_active("acc_b")
    qc = get_quota_and_active("acc_c")
    final_report = {
        "total_wait_minutes": round((time.monotonic() - t_start) / 60.0, 2),
        "polls": poll_idx,
        "results": done_results,
        "quotas": {"acc_a": qa, "acc_b": qb, "acc_c": qc},
    }
    out_str = json.dumps(final_report, indent=2)
    assert_no_token_leak(out_str)
    Path(args.heartbeat_json).write_text(out_str, encoding="utf-8")
    print(out_str, flush=True)


if __name__ == "__main__":
    main()
