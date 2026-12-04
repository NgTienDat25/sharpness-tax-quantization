"""Builds & pushes Meta-Llama-3.1-8B-Instruct (8.03B, 3rd independent family!) Scaling Gate
across Acc1 Slot 1 (FP16 + Wiki_GPTQ3) and Acc1 Slot 2 (ThinkCal_Mix_3b + ThinkCal_Mix_HDiff5).
Each job runs N_A=60 MMLU-Pro (240 gens) + N_B=20 MATH-Perturb-Hard K=16 (320 gens) + exact C4 KL & Think-KL Canary!
"""
import base64, json, os, py_compile, subprocess, zlib
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    full_b = json.loads((HERE / "pilot_bundle_v42.json").read_text(encoding="utf8"))
    by_s = defaultdict(list)
    for it in full_b["axis_a_items"]:
        by_s[it["category"]].append(it)
    sub_a = [it for subj in sorted(by_s) for it in by_s[subj][:12]]  # 12 x 5 = 60 stratified
    sub_b = full_b["axis_b_items"][:20]  # 20 interior MATH items
    mini_b = dict(axis_a_items=sub_a, axis_b_items=sub_b)
    raw_b = json.dumps(mini_b, ensure_ascii=False).encode("utf8")
    raw_cal = (HERE / "cal_prompts_qwen3.json").read_bytes()

    src_p = HERE / "llama31_8b_scaling_gate.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    specs = [
        ("kernel_llama31_8b_base", "tnguyntinnnnnnn/p1-v42-llama31-8b-base", "P1 V42 Llama31 8B Base",
         "base", ["FP16", "Wiki_GPTQ3"]),
        ("kernel_llama31_8b_mit", "tnguyntinnnnnnn/p1-v42-llama31-8b-mit", "P1 V42 Llama31 8B Mit",
         "mit", ["ThinkCal_Mix_3b", "ThinkCal_Mix_HDiff5"]),
    ]
    tok = (Path.home() / ".kaggle" / "access_token").read_text(encoding="utf8").strip()
    env = dict(os.environ); env["KAGGLE_API_TOKEN"] = tok

    for dname, slug, title, gtag, vlist in specs:
        kdir = HERE / dname
        kdir.mkdir(exist_ok=True)
        header = (
            "PACKED_MAIN = True\n"
            f"GATE_TAG = {gtag!r}\n"
            f"VARIANTS = {vlist!r}\n"
            f"BUNDLE_B64 = {pack(raw_b)!r}\n"
            f"CAL_B64 = {pack(raw_cal)!r}\n"
            f"WORKER_B64 = {pack(src_lf)!r}\n\n"
        )
        main_p = kdir / "main.py"
        main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
        py_compile.compile(str(main_p), doraise=True)
        assert b"\r\n" not in main_p.read_bytes() and b"KGAT_" not in main_p.read_bytes()
        meta = {
            "id": slug, "title": title, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": [],
            "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
        print(f"Acc1 Llama3.1-8B {gtag} rc={r.returncode}", (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
