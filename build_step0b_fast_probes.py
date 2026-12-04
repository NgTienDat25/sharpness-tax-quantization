"""Builds and pushes 3 ultra-fast 10-min Step 0b probes across Acc1, Acc2, Acc3."""
import base64, hashlib, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    bundle = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    dist_raw = (HERE / "step0_v1" / "step0" / "mmlu_distractors.json").read_bytes()
    src_p = HERE / "step0b_fast_probes.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")

    specs = [
        ("Acc1", Path.home() / ".kaggle" / "access_token", "kernel_probe_qwen3_math_nt",
         "tnguyntinnnnnnn/p1-v42-probe-qwen3-math-nt", "P1 V42 Probe Qwen3 Math NT",
         "qwen3_math_nt", "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "qwen3"),
        ("Acc2", Path.home() / ".kaggle_acc2" / "access_token", "kernel_probe_qwen3_axisa_nt",
         "nguyentiendat25505/p1-v42-probe-qwen3-axisa-nt", "P1 V42 Probe Qwen3 AxisA NT",
         "qwen3_axisa_nt", "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "qwen3"),
        ("Acc3", Path.home() / ".kaggle_acc3" / "access_token", "kernel_probe_smollm3_math",
         "datnguyntindsf/p1-v42-probe-smollm3-math", "P1 V42 Probe SmolLM3 Math",
         "smollm3_math", "HuggingFaceTB/SmolLM3-3B", "a07cc9a04f16550a088caea529712d1d335b0ac1", "smollm3"),
    ]
    for acc, tokf, dname, slug, title, pmode, mid, rev, fam in specs:
        kdir = HERE / dname
        kdir.mkdir(exist_ok=True)
        header = (
            "PACKED_MAIN = True\n"
            f"PROBE_MODE = {pmode!r}\n"
            f"MODEL_ID = {mid!r}\n"
            f"REVISION = {rev!r}\n"
            f"MODEL_FAMILY = {fam!r}\n"
            f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
            f"BUNDLE_HASH = {bhash!r}\n"
            f"DISTRACTORS_B64 = {pack(dist_raw)!r}\n"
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
        print(acc, dname, "rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
