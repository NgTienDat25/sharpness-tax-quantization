"""Builds kernel_step0b_smollm3/main.py + kernel-metadata.json for Account 1 (tnguyntinnnnnnn)."""
import base64, hashlib, json, py_compile, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    bundle = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "step0_bundle_hash.txt").read_text(encoding="ascii").strip()

    src_p = HERE / "step0b_smollm3_probe.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    header = (
        "PACKED_MAIN = True\n"
        f"BUNDLE_B64 = {pack_bytes(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"WORKER_B64 = {pack_bytes(src_lf)!r}\n\n"
    )
    kdir = HERE / "kernel_step0b_smollm3"
    kdir.mkdir(exist_ok=True)
    main_py = kdir / "main.py"
    main_py.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_py), doraise=True)

    meta = {
        "id": "tnguyntinnnnnnn/p1-v42-smollm3-cudagraph-probe",
        "title": "P1 V42 SmolLM3 CUDAGraph Probe",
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
        "docker_image": DOCKER_IMAGE,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    raw_out = main_py.read_bytes()
    assert b"\r\n" not in raw_out and b"KGAT_" not in raw_out
    print(f"Built {main_py} ({len(raw_out)} bytes) sha256={hashlib.sha256(raw_out).hexdigest()}")


if __name__ == "__main__":
    main()
