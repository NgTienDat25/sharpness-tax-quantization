"""Builds kernel_pilot_acc{1,2,3}/main.py + kernel-metadata.json for 3-Account Parallel Qwen3-4B Pilot."""
import argparse, base64, hashlib, json, py_compile, zlib
from pathlib import Path

HERE = Path(__file__).parent
PINNED_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)
DEFAULT_SHARDS = {
    "acc1": {
        "id": "tnguyntinnnnnnn/p1-v42-pilot-acc1",
        "title": "P1 V4.2 Pilot Acc1 Qwen3-4B",
        "variants": "FP16,FP16_AA",
    },
    "acc2": {
        "id": "nguyentiendat25505/p1-v42-pilot-acc2",
        "title": "P1 V4.2 Pilot Acc2 Qwen3-4B",
        "variants": "RTN4_g128,GPTQ4_g128",
    },
    "acc3": {
        "id": "datnguyntindsf/p1-v42-pilot-acc3",
        "title": "P1 V4.2 Pilot Acc3 Qwen3-4B",
        "variants": "GPTQ3_g128,RadFlip3_alpha",
    },
}


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected-json", default=str(HERE / "pilot_selected_items.json"))
    ap.add_argument("--selected-hash", default=str(HERE / "pilot_selected_items_hash.txt"))
    ap.add_argument("--shards", default="acc1,acc2,acc3")
    ap.add_argument("--alpha-star", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--k-axis-b", type=int, default=32)
    ap.add_argument("--chunk-k", type=int, default=16)
    ap.add_argument("--axis-a-cue", default="none")
    ap.add_argument("--axis-a-tier", default="mid")
    ap.add_argument("--k-axis-a", type=int, default=2)
    ap.add_argument("--out-root", default=str(HERE))
    ap.add_argument("--dry-run", action="store_true", default=False,
                    help="Allow synthetic selected-items fixture in memory when testing before screening completes.")
    args = ap.parse_args()

    if args.dry_run and not Path(args.selected_json).exists():
        selected = {
            "version": "v4.2-pilot-selected-dryrun",
            "open_math": [
                {"id": "dry_0", "source": "MATH-Perturb-Hard", "problem_id": "0", "subject": "Algebra", "problem": "Compute 2+2.", "answer": "4"}
            ],
            "mmlu_pro": [],
            "mmlu_distractors": {},
        }
        raw_sel = canonical_json_bytes(selected)
        shash = hashlib.sha256(raw_sel).hexdigest()
        alpha_star = 0.5 if args.alpha_star is None else args.alpha_star
    else:
        if args.alpha_star is None:
            raise ValueError("--alpha-star (from Step 0b quant_audit.json) is required unless --dry-run is set.")
        alpha_star = args.alpha_star
        selected = json.loads(Path(args.selected_json).read_text(encoding="utf8"))
        raw_sel = canonical_json_bytes(selected)
        shash = hashlib.sha256(raw_sel).hexdigest()
        expected_shash = Path(args.selected_hash).read_text(encoding="ascii").strip()
        assert shash == expected_shash, f"Selected items SHA-256 mismatch: {shash} != {expected_shash}"

    worker_p = HERE / "pilot_vllm_worker.py"
    orch_p = HERE / "pilot_run_orchestrator.py"
    py_compile.compile(str(worker_p), doraise=True)
    py_compile.compile(str(orch_p), doraise=True)
    worker_raw = worker_p.read_bytes()
    orch_txt = orch_p.read_text(encoding="utf8")

    sel_b64 = pack_bytes(raw_sel)
    worker_b64 = pack_bytes(worker_raw)
    assert hashlib.sha256(zlib.decompress(base64.b64decode(sel_b64))).hexdigest() == shash
    assert zlib.decompress(base64.b64decode(worker_b64)) == worker_raw

    target_shards = [s.strip() for s in args.shards.split(",") if s.strip()]
    for shard in target_shards:
        assert shard in DEFAULT_SHARDS, f"Unknown shard {shard}; expected one of {sorted(DEFAULT_SHARDS)}"
        cfg = DEFAULT_SHARDS[shard]
        emb_cfg = dict(
            shard_name=shard,
            variants=cfg["variants"],
            alpha_star=alpha_star,
            max_new_tokens=args.max_new_tokens,
            k_axis_b=args.k_axis_b,
            chunk_k=args.chunk_k,
            axis_a_cue=args.axis_a_cue,
            axis_a_tier=args.axis_a_tier,
            k_axis_a=args.k_axis_a,
        )
        header = (
            f"SELECTED_B64 = {sel_b64!r}\n"
            f"SELECTED_HASH = {shash!r}\n"
            f"WORKER_PY_B64 = {worker_b64!r}\n"
            f"EMBEDDED_CONFIG = {emb_cfg!r}\n\n"
        )
        kdir = Path(args.out_root) / f"kernel_pilot_{shard}"
        kdir.mkdir(parents=True, exist_ok=True)
        main_py = kdir / "main.py"
        main_py.write_text(header + orch_txt, encoding="utf8", newline="\n")
        py_compile.compile(str(main_py), doraise=True)

        raw_bytes = main_py.read_bytes()
        assert b"\r\n" not in raw_bytes, f"CRLF detected in {main_py}!"

        meta = {
            "id": cfg["id"],
            "title": cfg["title"],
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
        print(f"Built {main_py} ({main_py.stat().st_size} bytes) | id={meta['id']} | variants={cfg['variants']}")
        print(f"main_py_sha256_lf={hashlib.sha256(raw_bytes).hexdigest()}")


if __name__ == "__main__":
    main()
