"""Builds (and with --push pushes) Model #2 (HuggingFaceTB/SmolLM3-3B) Unified Screening kernel."""
import argparse, base64, hashlib, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", choices=["acc1", "acc2", "acc3"], default="acc1")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    raw_pool = (HERE / "smollm3_screen_pool.json").read_bytes()
    phash = hashlib.sha256(raw_pool).hexdigest()
    src_p = HERE / "smollm3_screen_runner.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    kdir = HERE / "kernel_screen_smollm3"
    kdir.mkdir(exist_ok=True)
    header = (
        "PACKED_MAIN = True\n"
        f"POOL_B64 = {pack(raw_pool)!r}\n"
        f"POOL_HASH = {phash!r}\n"
        f"WORKER_B64 = {pack(src_lf)!r}\n\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    raw = main_p.read_bytes()
    assert b"\r\n" not in raw and b"KGAT_" not in raw

    owner_map = {"acc1": "tnguyntinnnnnnn", "acc2": "nguyentiendat25505", "acc3": "datnguyntindsf"}
    dir_map = {"acc1": ".kaggle", "acc2": ".kaggle_acc2", "acc3": ".kaggle_acc3"}
    owner = owner_map[args.account]
    tokf = Path.home() / dir_map[args.account] / "access_token"
    meta = {
        "id": f"{owner}/p1-v42-screen-smollm3",
        "title": "P1 V42 Screen SmolLM3",
        "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    print(f"Prepared {kdir} for {owner} ({len(raw):,} bytes)")

    if args.push:
        env = dict(os.environ)
        env["KAGGLE_API_TOKEN"] = tokf.read_text(encoding="utf8").strip()
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
        print(f"{args.account} SmolLM3 screen rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
