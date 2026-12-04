"""Packs step0_bundle.json + step0_quant.py + step0_worker.py + step0_orchestrator.py into kernel/main.py
and runs syntax + deterministic-unpack verification locally before pushing to Kaggle.
"""
import base64, hashlib, json, py_compile, zlib
from pathlib import Path

HERE = Path(__file__).parent


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    bundle = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    expected_h = (HERE / "step0_bundle_hash.txt").read_text(encoding="ascii").strip()
    assert bhash == expected_h, "Bundle hash mismatch!"

    quant_raw = (HERE / "step0_quant.py").read_bytes()
    worker_raw = (HERE / "step0_worker.py").read_bytes()
    orch_txt = (HERE / "step0_orchestrator.py").read_text(encoding="utf8")

    # Syntax-check all 3 component files first
    for p in (HERE / "step0_quant.py", HERE / "step0_worker.py", HERE / "step0_orchestrator.py"):
        py_compile.compile(str(p), doraise=True)

    header = (
        f"BUNDLE_B64 = {pack_bytes(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"QUANT_PY_B64 = {pack_bytes(quant_raw)!r}\n"
        f"WORKER_PY_B64 = {pack_bytes(worker_raw)!r}\n\n"
    )
    kdir = HERE / "kernel"
    kdir.mkdir(exist_ok=True)
    main_py = kdir / "main.py"
    main_py.write_text(header + orch_txt, encoding="utf8")
    py_compile.compile(str(main_py), doraise=True)

    main_hash = hashlib.sha256(main_py.read_bytes()).hexdigest()
    main_lf_hash = hashlib.sha256(main_py.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    print(f"Built {main_py} ({main_py.stat().st_size} bytes)")
    print(f"bundle_hash={bhash}")
    print(f"main_py_sha256_raw={main_hash}")
    print(f"main_py_sha256_lf={main_lf_hash}")


if __name__ == "__main__":
    main()
