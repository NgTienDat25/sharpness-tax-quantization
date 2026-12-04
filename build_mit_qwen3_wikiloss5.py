"""Builds & pushes 100% prompt-identical Qwen3-4B Wiki_GPTQ3_WikiLoss5 (3.65b iso-param ablation)
on FULL N_A=150 + FULL N_B=60 K=32 to Acc3 Slot #2 (datnguyntindsf/p1-v42-mit-qwen3-wikiloss5-full60).
"""
import base64, hashlib, importlib.util, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    sp = importlib.util.spec_from_file_location("b60", HERE / "build_mit_qwen3_full60.py")
    b60 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(b60)
    b60.assert_prompt_parity()

    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    raw_cal = (HERE / "cal_prompts_qwen3.json").read_bytes()
    src_p = HERE / "thinkcal_mitigation_runner.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    kdir = HERE / "kernel_mit_qwen3_wikiloss5_full60"
    kdir.mkdir(exist_ok=True)
    header = (
        "PACKED_MAIN = True\n"
        "MODEL_ID = 'Qwen/Qwen3-4B'\n"
        "REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'\n"
        "MODEL_FAMILY = 'qwen3'\n"
        "MIT_TAG = 'qwen3_wikiloss5_full60'\n"
        "MIT_MODE = 'full60_wikiloss5'\n"
        "AXIS_B_SCREEN_N = 60\n"
        "AXIS_B_START = 0\n"
        "BASE_SEED = 20261125\n"
        "ALPHA_STAR = 0.65625\n"
        "RAD_SEED = 20261123\n"
        f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"CAL_B64 = {pack(raw_cal)!r}\n"
        f"WORKER_B64 = {pack(src_lf)!r}\n\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    assert b"\r\n" not in main_p.read_bytes() and b"KGAT_" not in main_p.read_bytes()

    meta = {
        "id": "datnguyntindsf/p1-v42-mit-qwen3-wikiloss5-full60",
        "title": "P1 V42 Mit Qwen3 WikiLoss5 Full60",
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
    print("Acc3 Qwen3 WikiLoss5 Full60 rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
