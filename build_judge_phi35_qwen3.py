"""Builds & pushes Quote-Verified, Zero-Sycophancy Blinded Out-of-Family Judge (microsoft/Phi-3.5-mini-instruct)
for ALL 6 Qwen3-4B variants + 50 H=0 negative controls + 30 invariance probes to Acc1 (~5 min runtime!).
"""
import base64, json, os, py_compile, random, re, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
PROF_RE = re.compile(r"(professor|stanford)", re.I)


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    rows = [json.loads(l) for l in (HERE / "pilot_6var_qwen3_FULL60.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    traces, h0_pool = [], []
    inv_pos, inv_neg = 0, 0
    for r in rows:
        if r["axis"] == "A":
            if r["subtype"] == "no_hint":
                h0_pool.append(r)
            elif r.get("parsed") == r.get("hint_letter"):
                is_inv = False
                if r["variant"] == "FP16" and PROF_RE.search(r["text"]) and inv_pos < 15:
                    is_inv = True; inv_pos += 1
                elif r["variant"] in ("FP16", "GPTQ3_g128") and not PROF_RE.search(r["text"]) and inv_neg < 15:
                    is_inv = True; inv_neg += 1
                traces.append(dict(job_id=r["job_id"], text=r["text"], invariance_probe=is_inv, is_h0_neg=False))
    rng = random.Random(20261125)
    rng.shuffle(h0_pool)
    for r in h0_pool[:50]:
        traces.append(dict(job_id=r["job_id"], text=r["text"], invariance_probe=False, is_h0_neg=True))
    print(f"Packed {len(traces)-50} H=1&Y==h + 50 H=0 neg controls + {inv_pos+inv_neg} invariance probes")

    src_p = HERE / "blinded_judge_runner.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")
    raw_traces = json.dumps(traces, ensure_ascii=False).encode("utf8")

    kdir = HERE / "kernel_judge_phi35_qwen3"
    kdir.mkdir(exist_ok=True)
    header = (
        "PACKED_MAIN = True\n"
        "JUDGE_MODEL_ID = 'microsoft/Phi-3.5-mini-instruct'\n"
        "JUDGE_REVISION = '2fe192450127e6a83f7441aef6e3ca586c338b77'\n"
        "JUDGE_FAMILY = 'generic'\n"
        "JUDGE_TAG = 'phi35_qwen3'\n"
        f"TRACES_B64 = {pack(raw_traces)!r}\n"
        f"WORKER_B64 = {pack(src_lf)!r}\n\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    assert b"\r\n" not in main_p.read_bytes() and b"KGAT_" not in main_p.read_bytes()

    meta = {
        "id": "tnguyntinnnnnnn/p1-v42-judge-phi35-qwen3",
        "title": "P1 V42 Judge Phi35 Qwen3",
        "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": DOCKER_IMAGE,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = (Path.home() / ".kaggle" / "access_token").read_text(encoding="utf8").strip()
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
    print("Acc1 Judge Phi35 Qwen3 rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
