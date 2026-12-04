"""Packs step0_bundle.json + step0b_fast_gptq.py into kernel_step0b_gptq/main.py + kernel-metadata.json
for Account 3 (datnguyntindsf) and runs syntax + LF + round-trip unpack verification.
"""
import ast
import base64
import hashlib
import json
import py_compile
import zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def verify_roundtrip(main_py: Path, expected_bundle: bytes, expected_bhash: str, expected_script: bytes, expected_fhash: str):
    main_bytes = main_py.read_bytes()
    assert b"\r\n" not in main_bytes, "CRLF detected in kernel_step0b_gptq/main.py!"

    tree = ast.parse(main_bytes.decode("utf8"), filename=str(main_py))
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("PACKED_MAIN", "BUNDLE_B64", "BUNDLE_HASH", "FAST_GPTQ_PY_B64", "FAST_GPTQ_HASH"):
                consts[name] = ast.literal_eval(node.value)

    assert consts.get("PACKED_MAIN") is True, "PACKED_MAIN not True!"
    unpacked_bundle = zlib.decompress(base64.b64decode(consts["BUNDLE_B64"]))
    assert unpacked_bundle == expected_bundle, "Round-trip bundle mismatch!"
    assert hashlib.sha256(unpacked_bundle).hexdigest() == expected_bhash == consts["BUNDLE_HASH"], "Bundle hash mismatch!"

    unpacked_script = zlib.decompress(base64.b64decode(consts["FAST_GPTQ_PY_B64"]))
    assert unpacked_script == expected_script, "Round-trip step0b_fast_gptq.py mismatch!"
    assert hashlib.sha256(unpacked_script).hexdigest() == expected_fhash == consts["FAST_GPTQ_HASH"], "Script hash mismatch!"


def main():
    bundle = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    expected_h = (HERE / "step0_bundle_hash.txt").read_text(encoding="ascii").strip()
    assert bhash == expected_h, f"Bundle hash mismatch: {bhash} != {expected_h}"

    fast_gptq_path = HERE / "step0b_fast_gptq.py"
    py_compile.compile(str(fast_gptq_path), doraise=True)
    fast_gptq_txt = fast_gptq_path.read_text(encoding="utf8")
    fast_gptq_lf = fast_gptq_txt.encode("utf8")
    assert b"\r\n" not in fast_gptq_lf, "Unexpected CRLF after text normalization!"
    fhash = hashlib.sha256(fast_gptq_lf).hexdigest()

    header = (
        "PACKED_MAIN = True\n"
        f"BUNDLE_B64 = {pack_bytes(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"FAST_GPTQ_PY_B64 = {pack_bytes(fast_gptq_lf)!r}\n"
        f"FAST_GPTQ_HASH = {fhash!r}\n\n"
    )

    kdir = HERE / "kernel_step0b_gptq"
    kdir.mkdir(exist_ok=True)
    main_py = kdir / "main.py"
    main_py.write_text(header + fast_gptq_txt, encoding="utf8", newline="\n")
    py_compile.compile(str(main_py), doraise=True)

    verify_roundtrip(main_py, raw_bundle, bhash, fast_gptq_lf, fhash)

    meta = {
        "id": "datnguyntindsf/p1-v42-step0b-fast-gptq",
        "title": "P1 V4.2 Step0b Fast GPTQ Qwen3-4B",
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
    meta_path = kdir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")

    raw_bytes = main_py.read_bytes()
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    lf_hash = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    print(f"Built {main_py} ({main_py.stat().st_size} bytes)")
    print(f"bundle_hash={bhash}")
    print(f"fast_gptq_lf_hash={fhash}")
    print(f"main_py_sha256_raw={raw_hash}")
    print(f"main_py_sha256_lf={lf_hash}")
    print("round_trip_verified=True")


if __name__ == "__main__":
    main()
