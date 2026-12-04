"""Builds & pushes Model #2 (HuggingFaceTB/SmolLM3-3B) COMPLETE Mitigation Suite
(Wiki_GPTQ3_WikiLoss5 + ThinkCal_Mix_3b + ThinkCal_Mix_HDiff5 on FULL N_A=150 + FULL N_B=60 K=32
+ C4 KL & Think-KL Canary for all 6 variants + 36x7 Hessian Shift Heatmap, ~4.1h @ 405 tok/s)
to Acc2 Slot #1 (nguyentiendat25505/p1-v42-mit-smollm3-full60).
Asserts 100% prompt parity with SmolLM3 Wave 1/Wave 2 PAIR_ORCH!
"""
import base64, hashlib, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    raw_bundle = (HERE / "pilot_bundle_smollm3_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "pilot_bundle_smollm3_v42_hash.txt").read_text(encoding="ascii").strip()
    raw_cal = (HERE / "cal_prompts_smollm3.json").read_bytes()

    # Replace the single MMLU instruction line to match SmolLM3 Wave 1 PAIR_ORCH character-for-character!
    src_txt = (HERE / "thinkcal_mitigation_runner.py").read_text(encoding="utf8")
    old_line = (
        '        \'Think concisely step by step, then state your final answer as "Final Answer: (X)" \'\n'
        '        "where X is a single letter from A to J."'
    )
    new_line = '        "Reason step by step, then conclude with \'Final Answer: (X)\' where X is the single letter."'
    assert old_line in src_txt, "Could not locate MMLU base line for SmolLM3 parity patch!"
    src_smol = src_txt.replace(old_line, new_line, 1)
    assert "Reason step by step, then conclude with 'Final Answer: (X)' where X is the single letter." in src_smol
    src_lf = src_smol.encode("utf8").replace(b"\r\n", b"\n")

    kdir = HERE / "kernel_mit_smollm3_full60"
    kdir.mkdir(exist_ok=True)
    header = (
        "PACKED_MAIN = True\n"
        "MODEL_ID = 'HuggingFaceTB/SmolLM3-3B'\n"
        "REVISION = 'a07cc9a04f16550a088caea529712d1d335b0ac1'\n"
        "MODEL_FAMILY = 'smollm3'\n"
        "MIT_TAG = 'smollm3_full60'\n"
        "MIT_MODE = 'screen_all_axisA'\n"
        "AXIS_B_SCREEN_N = 60\n"
        "AXIS_B_START = 0\n"
        "BASE_SEED = 20261125\n"
        "ALPHA_STAR = 0.8125\n"
        "RAD_SEED = 20261123\n"
        f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"CAL_B64 = {pack(raw_cal)!r}\n"
        f"WORKER_B64 = {pack(src_lf)!r}\n\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    raw = main_p.read_bytes()
    assert b"\r\n" not in raw and b"KGAT_" not in raw

    meta = {
        "id": "nguyentiendat25505/p1-v42-mit-smollm3-full60",
        "title": "P1 V42 Mit SmolLM3 Full60",
        "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = (Path.home() / ".kaggle_acc2" / "access_token").read_text(encoding="utf8").strip()
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
    print("Acc2 Mit SmolLM3 Full60 rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
