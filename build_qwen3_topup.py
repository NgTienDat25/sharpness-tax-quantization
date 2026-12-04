"""Builds & pushes Qwen3-4B Wave 1 Top-Up (20 missing GPTQ3 + 10 missing GPTQ4 Axis B items -> 60/60 spotless!)
to Acc3 Slot #2 (datnguyntindsf/p1-v42-topup-qwen3-g3g4). Reuses pilot_v42_runner.py bit-for-bit!
"""
import base64, hashlib, json, os, py_compile, subprocess, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"

TOPUP_ORCH = r'''
import base64, hashlib, json, os, shutil, subprocess, sys, time, zlib
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
BASE_SEED = 20261125

def digest(b): return hashlib.sha256(b).hexdigest()

def format_math_prompt(item):
    return (
        f"Problem:\n{item['problem']}\n\n"
        "Solve step by step and put ONLY your final simplified answer inside \\boxed{...}."
    )

def install_vllm():
    t0 = time.monotonic()
    uv_bin = shutil.which("uv")
    pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
    cmd = (
        [uv_bin, "pip", "install", "--python", sys.executable, "--no-cache", "--torch-backend=cu130",
         "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
         "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins]
        if uv_bin else
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
         "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
         "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    print(f"[install] rc={res.returncode} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-1500:])

def run_topup_variant(worker_p, snap, variant, items, b_cfg, work_dir, deadline):
    ckpt = Path("/tmp/ckpt_topup")
    t0 = time.monotonic()
    try:
        envq = dict(os.environ)
        envq["CUDA_VISIBLE_DEVICES"] = "0"
        envq["HF_HOME"] = "/tmp/hf_cache"
        subprocess.run([
            sys.executable, str(worker_p), "--mode", "quant",
            "--snap-dir", snap, "--variant", variant, "--out-ckpt", str(ckpt),
            "--alpha-star", "0.65625", "--rad-seed", "20261123",
        ], env=envq, check=True, timeout=2700)
        qsec = round(time.monotonic() - t0, 2)

        jobs = []
        for item in items:
            for ci in (0, 1):
                jobs.append(dict(
                    req_id=f"{variant}|B|{item['id']}|c{ci}", batch_tag="axisB", variant=variant, axis="B",
                    item_id=item["id"], subtype=item["source"], n_samples=16, sample_offset=ci * 16,
                    max_new_tokens=b_cfg["max_new_tokens"], enable_thinking=b_cfg["enable_thinking"],
                    gold=item["answer"], prompt=format_math_prompt(item),
                ))
        shards = [jobs[0::2], jobs[1::2]]
        procs, outs, stats = [], [], []
        for gi in (0, 1):
            jp = Path(f"/tmp/topjobs_{variant}_g{gi}.json")
            op = work_dir / f"topup_{variant}_g{gi}.jsonl"
            sp = work_dir / f"stats_{variant}_g{gi}.json"
            jp.write_text(json.dumps(shards[gi], ensure_ascii=False), encoding="utf8")
            outs.append(op); stats.append(sp)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gi)
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            env["HF_HOME"] = "/tmp/hf_cache"
            procs.append(subprocess.Popen([
                sys.executable, str(worker_p), "--mode", "worker",
                "--model-dir", str(ckpt), "--model-family", "qwen3",
                "--jobs-json", str(jp), "--out-jsonl", str(op), "--stats-json", str(sp),
                "--seed", str(BASE_SEED + gi * 1009), "--deadline", str(deadline),
            ], env=env))
        codes = [p.wait(timeout=max(300, int(deadline - time.monotonic() + 900))) for p in procs]
        assert all(c == 0 for c in codes), f"Worker failed for {variant}: {codes}"
    finally:
        if ckpt.exists():
            shutil.rmtree(ckpt, ignore_errors=True)

    out_p = work_dir / f"generations_{variant}_topup.jsonl"
    n_recs = 0
    with out_p.open("w", encoding="utf8") as fout:
        for op in outs:
            for l in op.read_text(encoding="utf8").splitlines():
                if l.strip():
                    fout.write(l + "\n")
                    n_recs += 1
            op.unlink(missing_ok=True)
    return dict(variant=variant, n_items=len(items), gens=n_recs, quant_sec=qsec,
                hash=digest(out_p.read_bytes()), elapsed_sec=round(time.monotonic() - t0, 2))

def main():
    t0 = time.monotonic()
    deadline = t0 + 18000  # 5h hard cap (expected ~2.2h)
    work_dir = Path("/kaggle/working/topup_qwen3_g3g4")
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_bundle = zlib.decompress(base64.b64decode(BUNDLE_B64))
    assert digest(raw_bundle) == BUNDLE_HASH
    bundle = json.loads(raw_bundle)
    worker_p = Path("/tmp/pilot_v42_runner.py")
    worker_p.write_bytes(zlib.decompress(base64.b64decode(WORKER_B64)))

    install_vllm()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from huggingface_hub import snapshot_download
    snap = str(snapshot_download(
        MODEL_ID, revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja", "*.model"],
    ))
    b_map = {x["id"]: x for x in bundle["axis_b_items"]}
    g3_items = [b_map[i] for i in G3_MISS_IDS]
    g4_items = [b_map[i] for i in G4_MISS_IDS]

    s3 = run_topup_variant(worker_p, snap, "GPTQ3_g128", g3_items, bundle["axis_b_config"], work_dir, deadline)
    s4 = run_topup_variant(worker_p, snap, "GPTQ4_g128", g4_items, bundle["axis_b_config"], work_dir, deadline)
    man = dict(protocol="V4.2-TOPUP-G3G4", bundle_hash=BUNDLE_HASH, results=[s3, s4],
               total_seconds=round(time.monotonic() - t0, 2))
    (work_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf8")
    print("=== TOPUP COMPLETE ===", json.dumps(man, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''

def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

def main():
    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    worker_lf = (HERE / "pilot_v42_runner.py").read_bytes().replace(b"\r\n", b"\n")
    g4_miss = ['mphard_552', 'mphard_569', 'mphard_592', 'mphard_640', 'mphard_748', 'mphard_759', 'mphard_763', 'mphard_966', 'mphard_982', 'mphard_995']
    g3_miss = ['mphard_3', 'mphard_304', 'mphard_3134', 'mphard_3145', 'mphard_3155', 'mphard_3165', 'mphard_3175', 'mphard_3194', 'mphard_506', 'mphard_528', 'mphard_552', 'mphard_569', 'mphard_592', 'mphard_640', 'mphard_748', 'mphard_759', 'mphard_763', 'mphard_966', 'mphard_982', 'mphard_995']

    kdir = HERE / "kernel_topup_qwen3_g3g4"
    kdir.mkdir(exist_ok=True)
    header = (
        f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"WORKER_B64 = {pack(worker_lf)!r}\n"
        f"G3_MISS_IDS = {g3_miss!r}\n"
        f"G4_MISS_IDS = {g4_miss!r}\n"
    )
    main_p = kdir / "main.py"
    main_p.write_text(header + TOPUP_ORCH, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    assert b"\r\n" not in main_p.read_bytes() and b"KGAT_" not in main_p.read_bytes()

    meta = {
        "id": "datnguyntindsf/p1-v42-topup-qwen3-g3g4",
        "title": "P1 V42 Topup Qwen3 G3G4",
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
    print("Acc3 Topup G3G4 rc=", r.returncode, (r.stdout + r.stderr).strip())

if __name__ == "__main__":
    main()
