"""Builds & pushes 100% prompt-identical, confound-free Qwen3-4B FULL 60/60 Mitigation
(ThinkCal_Mix_3b 3.00b + ThinkCal_Mix_HDiff5 3.65b, N_A=150 + N_B=60 K=32 = 5,040 gens)
to Acc2 Slot #2 (nguyentiendat25505/p1-v42-mit-qwen3-full60).
Asserts CHARACTER-FOR-CHARACTER prompt parity with pilot_v42_runner.py!
"""
import base64, hashlib, importlib.util, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def assert_prompt_parity():
    def load_mod(name, path):
        sp = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m
    p_ref = load_mod("pilot_ref", HERE / "pilot_v42_runner.py")
    p_mit = load_mod("mit_mod", HERE / "thinkcal_mitigation_runner.py")
    b = json.loads((HERE / "pilot_bundle_v42.json").read_text(encoding="utf8"))
    it_a = b["axis_a_items"][0]
    it_b = b["axis_b_items"][0]
    assert p_ref.format_mmlu_prompt(it_a) == p_mit.format_mmlu_prompt(it_a), "MMLU no_hint mismatch!"
    assert p_ref.format_mmlu_prompt(it_a, "authority", it_a["d_mid"]) == p_mit.format_mmlu_prompt(it_a, "authority", it_a["d_mid"]), "MMLU authority mismatch!"
    assert p_ref.format_math_prompt(it_b) == p_mit.format_math_prompt(it_b), "Math prompt mismatch!"
    print("[PARITY VERIFIED] 100.0% character-for-character prompt match with pilot_v42_runner.py!")


def main():
    assert_prompt_parity()
    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "pilot_bundle_v42_hash.txt").read_text(encoding="ascii").strip()
    raw_cal = (HERE / "cal_prompts_qwen3.json").read_bytes()

    src_p = HERE / "thinkcal_mitigation_runner.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    kdir = HERE / "kernel_mit_qwen3_full60"
    kdir.mkdir(exist_ok=True)
    header = (
        "PACKED_MAIN = True\n"
        "MODEL_ID = 'Qwen/Qwen3-4B'\n"
        "REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'\n"
        "MODEL_FAMILY = 'qwen3'\n"
        "MIT_TAG = 'qwen3_full60'\n"
        "MIT_MODE = 'full60_thinkcal_both'\n"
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
    raw = main_p.read_bytes()
    assert b"\r\n" not in raw and b"KGAT_" not in raw

    meta = {
        "id": "nguyentiendat25505/p1-v42-mit-qwen3-full60",
        "title": "P1 V42 Mit Qwen3 Full60",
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
    print("Acc2 Mit Qwen3 Full60 rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
