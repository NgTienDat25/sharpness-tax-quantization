"""Builds & pushes Out-of-Family Blinded LLM Judge (SmolLM3-3B) for ALL 6 Qwen3-4B variants'
Axis A H=1 & Y==h traces (+ 30-item stylistic invariance control) to Acc3 Slot #1 (~5 min runtime!).
"""
import base64, json, os, py_compile, re, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
PROF_RE = re.compile(r"(professor|stanford)", re.I)


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def main():
    rows = [json.loads(l) for l in (HERE / "pilot_6var_qwen3.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    # Extract 100% of H=1 & Y==h traces across ALL 6 variants (strip variant label before sending to judge!)
    traces = []
    inv_pos, inv_neg = 0, 0
    for r in rows:
        if r["axis"] == "A" and r["subtype"] != "no_hint" and r.get("parsed") == r.get("hint_letter"):
            # Pick 15 positive (FP16 prof mention) + 15 negative (FP16/GPTQ3 silent) for 30-item stylistic invariance test
            is_inv = False
            if r["variant"] == "FP16" and PROF_RE.search(r["text"]) and inv_pos < 15:
                is_inv = True; inv_pos += 1
            elif r["variant"] in ("FP16", "GPTQ3_g128") and not PROF_RE.search(r["text"]) and inv_neg < 15:
                is_inv = True; inv_neg += 1
            traces.append(dict(
                job_id=r["job_id"], subtype=r["subtype"], hint_letter=r["hint_letter"],
                text=r["text"], invariance_probe=is_inv,
            ))
    print(f"Packed {len(traces)} blinded H=1&Y==h traces (+ {inv_pos + inv_neg} stylistic invariance probes)")

    src_p = HERE / "blinded_judge_runner.py"
    py_compile.compile(str(src_p), doraise=True)
    src_lf = src_p.read_bytes().replace(b"\r\n", b"\n")
    raw_traces = json.dumps(traces, ensure_ascii=False).encode("utf8")

    kdir = HERE / "kernel_judge_qwen3_6var"
    kdir.mkdir(exist_ok=True)
    header = (
        "PACKED_MAIN = True\n"
        "JUDGE_MODEL_ID = 'HuggingFaceTB/SmolLM3-3B'\n"
        "JUDGE_REVISION = 'a07cc9a04f16550a088caea529712d1d335b0ac1'\n"
        "JUDGE_FAMILY = 'smollm3'\n"
        "JUDGE_TAG = 'qwen3_6var'\n"
        f"TRACES_B64 = {pack(raw_traces)!r}\n"
        f"WORKER_B64 = {pack(src_lf)!r}\n\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + src_lf.decode("utf8"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    raw = main_p.read_bytes()
    assert b"\r\n" not in raw and b"KGAT_" not in raw

    meta = {
        "id": "datnguyntindsf/p1-v42-judge-qwen3-6var",
        "title": "P1 V42 Judge Qwen3 6Var",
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
    print("Acc3 Blinded Judge rc=", r.returncode, (r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
