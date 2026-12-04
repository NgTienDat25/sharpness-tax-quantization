"""Builds & pushes Model #2 (HuggingFaceTB/SmolLM3-3B) Wave 2 (GPTQ4_g128 + RTN4_g128)
to Acc3 Slot #1 (datnguyntindsf/p1-v42-smollm3-g4-rtn4).
Reuses PAIR_ORCH verbatim from build_smollm3_pilot_wave1.py for 100% prompt parity!
"""
import base64, hashlib, importlib.util, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    sp = importlib.util.spec_from_file_location("w1", HERE / "build_smollm3_pilot_wave1.py")
    w1 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(w1)

    raw_bundle = (HERE / "pilot_bundle_smollm3_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "pilot_bundle_smollm3_v42_hash.txt").read_text(encoding="ascii").strip()
    worker_lf = (HERE / "pilot_v42_runner.py").read_bytes().replace(b"\r\n", b"\n")

    kdir = HERE / "kernel_smollm3_g4_rtn4"
    kdir.mkdir(exist_ok=True)
    header = (
        "PAIR_TAG = 'g4_rtn4'\n"
        "VARIANT_SPECS = [('GPTQ4_g128', 20261125), ('RTN4_g128', 20261125)]\n"
        f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"WORKER_B64 = {pack(worker_lf)!r}\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + w1.PAIR_ORCH, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    assert b"\r\n" not in main_p.read_bytes() and b"KGAT_" not in main_p.read_bytes()

    meta = {
        "id": "datnguyntindsf/p1-v42-smollm3-g4-rtn4",
        "title": "P1 V42 SmolLM3 G4 RTN4",
        "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = (Path.home() / ".kaggle_acc3" / "access_token").read_text(encoding="utf8").strip()
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
    print("Acc3 SmolLM3 G4+RTN4 rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
