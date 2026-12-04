"""Builds & pushes Pilot Wave 2 (FP16_AA, RadFlip3_alpha_star, RTN4_g128)
in parallel across all 3 Kaggle accounts on locked pilot_bundle_v42.json!
  - Acc1: FP16_AA             (independent seed=20269999 A/A floor, 2,520 gens, ~3.4h)
  - Acc2: RadFlip3_alpha_star (iso-C4-KL Rademacher control alpha*=0.65625, 2,520 gens, ~4.2h)
  - Acc3: RTN4_g128           (4-bit naive rounding control, 2,520 gens, ~3.8h)
"""
import base64, hashlib, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "pilot_bundle_v42_hash.txt").read_text(encoding="ascii").strip()

    src_p = HERE / "pilot_v42_runner.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    specs = [
        ("Acc1", Path.home() / ".kaggle" / "access_token", "kernel_pilot_w2_fp16_aa",
         "tnguyntinnnnnnn/p1-v42-pilot-qwen3-fp16-aa", "P1 V42 Pilot Qwen3 FP16 AA",
         "FP16_AA", 20269999),
        ("Acc2", Path.home() / ".kaggle_acc2" / "access_token", "kernel_pilot_w2_radflip3",
         "nguyentiendat25505/p1-v42-pilot-qwen3-radflip3", "P1 V42 Pilot Qwen3 RadFlip3",
         "RadFlip3_alpha_star", 20261125),
        ("Acc3", Path.home() / ".kaggle_acc3" / "access_token", "kernel_pilot_w2_rtn4",
         "datnguyntindsf/p1-v42-pilot-qwen3-rtn4", "P1 V42 Pilot Qwen3 RTN4",
         "RTN4_g128", 20261125),
    ]
    for acc, tokf, dname, slug, title, variant, bseed in specs:
        kdir = HERE / dname
        kdir.mkdir(exist_ok=True)
        header = (
            "PACKED_MAIN = True\n"
            "MODEL_ID = 'Qwen/Qwen3-4B'\n"
            "REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'\n"
            "MODEL_FAMILY = 'qwen3'\n"
            f"VARIANT = {variant!r}\n"
            f"BASE_SEED = {bseed}\n"
            "ALPHA_STAR = 0.65625\n"
            "RAD_SEED = 20261123\n"
            "RUN_AXIS_A = True\n"
            "RUN_AXIS_B = True\n"
            f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
            f"BUNDLE_HASH = {bhash!r}\n"
            f"WORKER_B64 = {pack(src_lf)!r}\n\n"
        )
        main_p = kdir / "main.py"
        main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
        py_compile.compile(str(main_p), doraise=True)
        raw = main_p.read_bytes()
        assert b"\r\n" not in raw and b"KGAT_" not in raw
        meta = {
            "id": slug, "title": title, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": [],
            "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
        env = dict(os.environ)
        env["KAGGLE_API_TOKEN"] = tokf.read_text().strip()
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
        print(acc, variant, "rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
