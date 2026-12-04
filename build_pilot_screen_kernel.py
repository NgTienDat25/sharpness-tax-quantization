"""Builds kernel_pilot_screen_s{idx}/main.py + kernel-metadata.json for Kaggle Pilot FP16 Screening."""
import argparse, base64, hashlib, json, py_compile, zlib
from pathlib import Path

HERE = Path(__file__).parent
PINNED_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)
ACCOUNT_USERS = {
    "acc1": "tnguyntinnnnnnn",
    "acc2": "nguyentiendat25505",
    "acc3": "datnguyntindsf",
}


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--account", choices=sorted(ACCOUNT_USERS.keys()), default="acc2")
    ap.add_argument("--kernel-slug", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--k-screen", type=int, default=16)
    ap.add_argument("--run-axis-a", action="store_true", default=False)
    ap.add_argument("--axis-a-cue", default="tool_return")
    ap.add_argument("--axis-a-tier", default="mid")
    ap.add_argument("--k-axis-a", type=int, default=2)
    ap.add_argument("--out-root", default=str(HERE))
    args = ap.parse_args()

    pool_path = HERE / "pilot_candidate_pool.json"
    hash_path = HERE / "pilot_candidate_pool_hash.txt"
    pool = json.loads(pool_path.read_text(encoding="utf8"))
    raw_pool = json.dumps(pool, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    phash = hashlib.sha256(raw_pool).hexdigest()
    expected_phash = hash_path.read_text(encoding="ascii").strip()
    assert phash == expected_phash, f"Pool SHA-256 mismatch: {phash} != {expected_phash}"

    worker_p = HERE / "pilot_vllm_worker.py"
    orch_p = HERE / "pilot_screen_orchestrator.py"
    py_compile.compile(str(worker_p), doraise=True)
    py_compile.compile(str(orch_p), doraise=True)
    worker_raw = worker_p.read_bytes()
    orch_txt = orch_p.read_text(encoding="utf8")

    emb_cfg = dict(
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        max_new_tokens=args.max_new_tokens,
        k_screen=args.k_screen,
        run_axis_a=args.run_axis_a,
        axis_a_cue=args.axis_a_cue,
        axis_a_tier=args.axis_a_tier,
        k_axis_a=args.k_axis_a,
    )
    pool_b64 = pack_bytes(raw_pool)
    worker_b64 = pack_bytes(worker_raw)

    # Verify round-trip unpack before writing
    assert hashlib.sha256(zlib.decompress(base64.b64decode(pool_b64))).hexdigest() == phash
    assert zlib.decompress(base64.b64decode(worker_b64)) == worker_raw

    header = (
        f"POOL_B64 = {pool_b64!r}\n"
        f"POOL_HASH = {phash!r}\n"
        f"WORKER_PY_B64 = {worker_b64!r}\n"
        f"EMBEDDED_CONFIG = {emb_cfg!r}\n\n"
    )
    kdir = Path(args.out_root) / f"kernel_pilot_screen_s{args.shard_idx}"
    kdir.mkdir(parents=True, exist_ok=True)
    main_py = kdir / "main.py"
    main_py.write_text(header + orch_txt, encoding="utf8", newline="\n")
    py_compile.compile(str(main_py), doraise=True)

    raw_bytes = main_py.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF detected in generated main.py!"

    slug = args.kernel_slug or f"p1-v42-pilot-screen-s{args.shard_idx}"
    user = ACCOUNT_USERS[args.account]
    meta = {
        "id": f"{user}/{slug}",
        "title": f"P1 V4.2 Pilot Screen S{args.shard_idx} Qwen3-4B",
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
        "docker_image": PINNED_DOCKER_IMAGE,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    print(f"Built {main_py} ({main_py.stat().st_size} bytes) | id={meta['id']}")
    print(f"main_py_sha256_lf={hashlib.sha256(raw_bytes).hexdigest()}")


if __name__ == "__main__":
    main()
