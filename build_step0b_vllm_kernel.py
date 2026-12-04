"""Builds kernel_step0b_vllm/main.py + kernel-metadata.json for Account 2 (nguyentiendat25505)."""
import ast, base64, hashlib, json, py_compile, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def unpack_str(packed: str) -> bytes:
    return zlib.decompress(base64.b64decode(packed))


def verify_main_roundtrip(main_py: Path, raw_bundle: bytes, bhash: str, distractors_raw: bytes, worker_raw: bytes):
    raw_bytes = main_py.read_bytes()
    assert b"\r\n" not in raw_bytes, f"{main_py} contains CRLF (\\r\\n) bytes!"

    tree = ast.parse(raw_bytes.decode("utf8"), filename=str(main_py))
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"BUNDLE_B64", "BUNDLE_HASH", "DISTRACTORS_B64", "WORKER_PY_B64"}:
                consts[name] = ast.literal_eval(node.value)

    assert set(consts) == {"BUNDLE_B64", "BUNDLE_HASH", "DISTRACTORS_B64", "WORKER_PY_B64"}
    unpacked_bundle = unpack_str(consts["BUNDLE_B64"])
    assert unpacked_bundle == raw_bundle, "BUNDLE_B64 round-trip mismatch"
    assert hashlib.sha256(unpacked_bundle).hexdigest() == consts["BUNDLE_HASH"] == bhash, "BUNDLE_HASH mismatch"
    assert unpack_str(consts["DISTRACTORS_B64"]) == distractors_raw, "DISTRACTORS_B64 round-trip mismatch"
    assert unpack_str(consts["WORKER_PY_B64"]) == worker_raw, "WORKER_PY_B64 round-trip mismatch"


def main():
    bundle = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "step0_bundle_hash.txt").read_text(encoding="ascii").strip()

    distractors_raw = (HERE / "step0_v1" / "step0" / "mmlu_distractors.json").read_bytes()
    distractors = json.loads(distractors_raw.decode("utf8"))
    expected_ids = {x["id"] for x in bundle["mmlu_pro"]}
    actual_ids = set(distractors.keys())
    assert actual_ids == expected_ids, (
        f"Distractor ID mismatch: missing={sorted(expected_ids - actual_ids)}, "
        f"extra={sorted(actual_ids - expected_ids)}"
    )

    worker_raw = (HERE / "step0b_vllm_worker.py").read_bytes()
    orch_txt = (HERE / "step0b_vllm_orchestrator.py").read_text(encoding="utf8")

    py_compile.compile(str(HERE / "step0b_vllm_worker.py"), doraise=True)
    py_compile.compile(str(HERE / "step0b_vllm_orchestrator.py"), doraise=True)

    header = (
        f"BUNDLE_B64 = {pack_bytes(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"DISTRACTORS_B64 = {pack_bytes(distractors_raw)!r}\n"
        f"WORKER_PY_B64 = {pack_bytes(worker_raw)!r}\n\n"
    )
    kdir = HERE / "kernel_step0b_vllm"
    kdir.mkdir(exist_ok=True)
    main_py = kdir / "main.py"
    main_py.write_text(header + orch_txt, encoding="utf8", newline="\n")
    py_compile.compile(str(main_py), doraise=True)
    verify_main_roundtrip(main_py, raw_bundle, bhash, distractors_raw, worker_raw)

    meta = {
        "id": "nguyentiendat25505/p1-v42-step0b-vllm-screen",
        "title": "P1 V4.2 Step0b vLLM Screen Qwen3-4B",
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
    raw_bytes = main_py.read_bytes()
    crlf_count = raw_bytes.count(b"\r\n")
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    lf_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    assert crlf_count == 0 and raw_sha == lf_sha
    print(f"Built {main_py} ({main_py.stat().st_size} bytes, crlf_count={crlf_count})")
    print(f"main_py_sha256_raw={raw_sha}")
    print(f"main_py_sha256_lf={lf_sha}")


if __name__ == "__main__":
    main()
