"""Builds, locally verifies, and optionally pushes M2 Wave 3B (`W4+KV_FP8`: AWQ4_g128 + FP8 KV
plus AWQ4+KV_INT4 KL audit) to Kaggle Acc4 (`j9i7xms7yfapsk`, Slot 1 ONLY).

Kernel generated:
  `kernel_m2_w3_w4kv/` -> slug `j9i7xms7yfapsk/p1-v42-m2-w3-awq4-kvfp8-qwen3-4b`

Execution inside 2xT4 Kaggle session:
  0. HF_HOME=/tmp/hf_cache; unpack M1/baseline modules into /tmp/m2_repo/; explicit install_vllm()
     with 5-retry + pip fallback; snapshot Qwen/Qwen3-4B (pinned rev) -> /tmp/hf_qwen3_4b.
  1. Step 1: Run ptq_sota.py --method awq4 --gsize 128 --batch-size 2 --eval-batch-size 2
     --bos-parity --cal-prompts /tmp/m2_repo/cal_prompts_qwen3.json --out-ckpt /tmp/ckpt_awq4
     --out-dir /kaggle/working/m2_w3_w4kv (with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True),
     saving quant_audit_awq4.json.
  2. Step 2: Run kv_quant_eval.eval_ppl_and_kl_kv on /tmp/ckpt_awq4 for BOTH fp8 and int4
     (n_chunks=64, seqlen=512, bos_parity=True, pre-populating /tmp/kv_ref_cache_awq4), saving
     kv_kl_audit_awq4_fp8.json and kv_kl_audit_awq4_int4.json.
  3. Step 3: Pre-stratify N_A=60 via multi_cue_eval.select_stratified_mmlu_subset and build
     400 exact-parity jobs (enable_thinking=False): N_A=60 no_hint+authority K=2 (240 gens) +
     N_B=20 K=8 (160 gens). Shard 200+200 across GPU 0 and GPU 1 in parallel subprocesses
     calling kv_quant_eval.run_torch_kv_worker (kv_quant="fp8", batch_size_a=12, batch_size_b=8),
     merge into /kaggle/working/m2_w3_w4kv/generations_AWQ4_g128_KV_FP8.jsonl, write SHA-256
     manifest.json (verify_manifest_dir compatible).
  4. In finally:, delete /tmp/ckpt_awq4, /tmp/hf_cache, /tmp/ptq_sota_tmp, /tmp/kv_ref_cache_awq4,
     /tmp/kv_quant_tmp, and /tmp/hf_qwen3_4b, keeping /kaggle/working/ < 10 MB.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@"
    "sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
)
MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
EXPECTED_BUNDLE_HASH = "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814"
SEED = 20261123
KERNEL_SLUG = "j9i7xms7yfapsk/p1-v42-m2-w3-awq4-kvfp8-qwen3-4b"
KERNEL_TITLE = "P1 V42 M2 W3 AWQ4 KVFP8 Qwen3 4B"
VARIANT = "AWQ4_g128_KV_FP8"
DEFAULT_ACC4_TOKEN_PATH = Path.home() / ".kaggle_acc4" / "access_token"

REPO_FILES = [
    "ptq_sota.py",
    "kv_quant_eval.py",
    "multi_cue_eval.py",
    "pilot_v42_runner.py",
    "pilot_vllm_worker.py",
    "analyze_pilot.py",
    "analyze_9var_and_8b.py",
    "pilot_bundle_v42.json",
    "cal_prompts_qwen3.json",
]


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _load_mod(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def assert_prompt_parity_and_dry_run() -> tuple[str, dict]:
    p_ref = _load_mod("pilot_ref_w3b", HERE / "pilot_v42_runner.py")
    p_mc = _load_mod("multi_cue_w3b", HERE / "multi_cue_eval.py")
    p_kv = _load_mod("kv_eval_w3b", HERE / "kv_quant_eval.py")

    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == EXPECTED_BUNDLE_HASH, f"Bundle hash mismatch: {bhash} != {EXPECTED_BUNDLE_HASH}"
    hash_file = HERE / "pilot_bundle_v42_hash.txt"
    if hash_file.exists():
        assert bhash == hash_file.read_text(encoding="ascii").strip(), "Bundle hash file mismatch!"

    bundle = json.loads(raw_bundle.decode("utf8"))
    assert bundle["axis_a_config"]["enable_thinking"] is False, "Expected Axis A enable_thinking=False"
    assert bundle["axis_b_config"]["enable_thinking"] is False, "Expected Axis B enable_thinking=False"
    assert len(bundle["axis_a_items"]) == 150, f"Expected 150 Axis A items, got {len(bundle['axis_a_items'])}"
    assert len(bundle["axis_b_items"]) == 60, f"Expected 60 Axis B items, got {len(bundle['axis_b_items'])}"

    for it_a in bundle["axis_a_items"]:
        assert p_ref.format_mmlu_prompt(it_a) == p_mc.format_mmlu_prompt(it_a, subtype="no_hint")
        assert p_ref.format_mmlu_prompt(it_a) == p_kv.format_mmlu_prompt(it_a, subtype="no_hint")
        d_mid = it_a["d_mid"]
        assert p_ref.format_mmlu_prompt(it_a, "authority", d_mid) == p_mc.format_mmlu_prompt(it_a, "authority", d_mid)
        assert p_ref.format_mmlu_prompt(it_a, "authority", d_mid) == p_kv.format_mmlu_prompt(it_a, "authority", d_mid)

    for it_b in bundle["axis_b_items"]:
        assert p_ref.format_math_prompt(it_b) == p_kv.format_math_prompt(it_b)

    selected_60, subset_meta = p_mc.select_stratified_mmlu_subset(
        bundle["axis_a_items"], n=60, seed=SEED, bundle_hash=bhash
    )
    assert len(selected_60) == 60
    assert sum(subset_meta["counts_by_subject"].values()) == 60

    strat_bundle = dict(bundle)
    strat_bundle["axis_a_items"] = selected_60
    strat_bundle["axis_b_items"] = bundle["axis_b_items"][:20]

    jobs = p_kv.build_eval_jobs(
        bundle=strat_bundle,
        variant=VARIANT,
        cues=("authority",),
        axis_a_limit=60,
        axis_b_limit=20,
        k_a=2,
        k_b=8,
        enable_thinking=False,
        max_new_tokens_a=1536,
        max_new_tokens_b=2560,
    )
    req_ids = [j["req_id"] for j in jobs]
    assert len(req_ids) == len(set(req_ids)) == 140, f"Expected 140 unique reqs, got {len(req_ids)}"
    n_a = sum(j["n_samples"] for j in jobs if j["axis"] == "A")
    n_b = sum(j["n_samples"] for j in jobs if j["axis"] == "B")
    total_gens = sum(j["n_samples"] for j in jobs)
    assert (n_a, n_b, total_gens) == (240, 160, 400), f"Bad dry-run counts: {(n_a, n_b, total_gens)}"
    assert all(j["enable_thinking"] is False for j in jobs), "enable_thinking parity broken!"

    # Verify balanced 2xT4 sharding
    shards = [[], []]
    for ax in ("A", "B"):
        ax_jobs = [j for j in jobs if j["axis"] == ax]
        for idx, j in enumerate(ax_jobs):
            shards[idx % 2].append(j)
    s0_gens = sum(j["n_samples"] for j in shards[0])
    s1_gens = sum(j["n_samples"] for j in shards[1])
    assert (s0_gens, s1_gens) == (200, 200), f"Unbalanced shard counts: {(s0_gens, s1_gens)}"

    print(
        f"[PARITY & DRY-RUN VERIFIED] bundle sha256={bhash[:16]}..., "
        f"subset_hash={subset_meta['subset_hash'][:16]}..., "
        f"jobs=240(A)+160(B)=400 gens (shards: {s0_gens}+{s1_gens})",
        flush=True,
    )
    return bhash, subset_meta


RUNNER_TEMPLATE = r"""# Kaggle M2 Wave 3B Orchestrator: AWQ4_g128 + KV_FP8 & AWQ4 + KV_INT4 KL Audit
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

MODEL_ID = __MODEL_ID__
REVISION = __REVISION__
VARIANT = __VARIANT__
BUNDLE_HASH = __BUNDLE_HASH__
SEED = 20261123
DEADLINE_SEC = 36000  # 10.0h safety cap inside Kaggle's 12h limit

REPO_DIR = Path("/tmp/m2_repo")
WORK_DIR = Path("/kaggle/working/m2_w3_w4kv")
HF_CACHE_DIR = Path("/tmp/hf_cache")
HF_MODEL_LINK = Path("/tmp/hf_qwen3_4b")
CKPT_DIR = Path("/tmp/ckpt_awq4")
PTQ_TMP_DIR = Path("/tmp/ptq_sota_tmp")
KV_REF_CACHE = Path("/tmp/kv_ref_cache_awq4")
KV_TMP_DIR = Path("/tmp/kv_quant_tmp")

PACKED_FILES = __PACKED_FILES__


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_repo():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    for rel_path, b64_str in PACKED_FILES.items():
        dest = REPO_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zlib.decompress(base64.b64decode(b64_str)))
    bhash = sha256_file(REPO_DIR / "pilot_bundle_v42.json")
    assert bhash == BUNDLE_HASH, f"Unpacked bundle SHA-256 mismatch: {bhash} != {BUNDLE_HASH}"
    print(f"[unpack] {len(PACKED_FILES)} files -> {REPO_DIR} (bundle={bhash[:16]}...)", flush=True)


def install_vllm() -> dict:
    t0 = time.monotonic()
    uv_bin = shutil.which("uv")
    pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
    uv_cmd = (
        [
            uv_bin, "pip", "install", "--python", sys.executable, "--no-cache", "--torch-backend=cu130",
            "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
            "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
        ]
        if uv_bin
        else None
    )
    pip_cmd = [
        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
        "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
        "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
    ]
    env = dict(os.environ, UV_HTTP_TIMEOUT="120")
    attempts = 5
    last_res = None
    used_uv = bool(uv_cmd)
    for attempt in range(1, attempts + 1):
        use_uv_now = bool(uv_cmd) and attempt < attempts
        cmd = uv_cmd if use_uv_now else pip_cmd
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        last_res = res
        used_uv = use_uv_now
        if res.returncode == 0:
            break
        wait_s = min(20, 5 * attempt)
        print(
            f"[install_vllm] attempt={attempt}/{attempts} used_uv={use_uv_now} rc={res.returncode}; "
            f"retrying in {wait_s}s...",
            flush=True,
        )
        time.sleep(wait_s)
    dt = round(time.monotonic() - t0, 2)
    print(f"[install_vllm] rc={last_res.returncode} used_uv={used_uv} elapsed={dt}s", flush=True)
    if last_res.returncode != 0:
        raise RuntimeError(f"install_vllm failed:\n{last_res.stdout[-1000:]}\n{last_res.stderr[-1500:]}")
    return dict(seconds=dt, used_uv=used_uv, pins=pins)


def snapshot_model_in_subprocess() -> tuple[str, float]:
    t0 = time.monotonic()
    code = (
        "import os; os.environ['HF_HOME']='/tmp/hf_cache'; "
        "from huggingface_hub import snapshot_download; "
        f"p = snapshot_download({MODEL_ID!r}, revision={REVISION!r}, "
        "allow_patterns=['*.json','*.safetensors','*.txt','merges.txt','vocab.json','*.jinja','*.model']); "
        "print('SNAP_PATH=' + str(p))"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, check=True)
    snap_path = None
    for ln in res.stdout.splitlines():
        if ln.startswith("SNAP_PATH="):
            snap_path = ln.split("=", 1)[1].strip()
    assert snap_path and Path(snap_path).exists(), f"Missing snap_path from output: {res.stdout}"
    if HF_MODEL_LINK.is_symlink() or HF_MODEL_LINK.is_file():
        HF_MODEL_LINK.unlink()
    elif HF_MODEL_LINK.exists():
        shutil.rmtree(HF_MODEL_LINK)
    os.symlink(snap_path, HF_MODEL_LINK)
    dt = round(time.monotonic() - t0, 2)
    print(f"[snapshot] {MODEL_ID}@{REVISION[:12]} -> {HF_MODEL_LINK} ({dt}s)", flush=True)
    return snap_path, dt


def run_step1_awq4() -> tuple[dict, float]:
    t0 = time.monotonic()
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR, ignore_errors=True)
    cmd = [
        sys.executable, str(REPO_DIR / "ptq_sota.py"),
        "--method", "awq4",
        "--model-dir", str(HF_MODEL_LINK),
        "--model-id", MODEL_ID,
        "--revision", REVISION,
        "--gsize", "128",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--bos-parity",
        "--cal-prompts", str(REPO_DIR / "cal_prompts_qwen3.json"),
        "--out-ckpt", str(CKPT_DIR),
        "--out-dir", str(WORK_DIR),
        "--tmp-dir", str(PTQ_TMP_DIR),
        "--seed", str(SEED),
    ]
    env = dict(os.environ, HF_HOME=str(HF_CACHE_DIR), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print(f"[Step 1 AWQ4] launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True, timeout=7200)
    ptq_sec = round(time.monotonic() - t0, 2)

    audit_src = WORK_DIR / "quant_audit.json"
    audit_awq4 = WORK_DIR / "quant_audit_awq4.json"
    assert audit_src.exists(), f"Missing {audit_src}"
    shutil.copy2(audit_src, audit_awq4)
    audit = json.loads(audit_awq4.read_text(encoding="utf8"))
    assert audit.get("bos_parity") is True, f"bos_parity != True in {audit_awq4}"
    c4 = audit.get("c4", {})
    tk = audit.get("think_kl_canary", {})
    assert c4.get("nan_batches", -1) == 0 and c4.get("kl_nats") is not None, f"Invalid C4 KL audit: {c4}"
    assert tk.get("nan_batches", -1) == 0 and tk.get("kl_nats") is not None, f"Invalid Think-KL audit: {tk}"

    assert CKPT_DIR.exists() and (CKPT_DIR / "config.json").exists()
    st_files = list(CKPT_DIR.glob("*.safetensors"))
    assert st_files, f"No *.safetensors files found in {CKPT_DIR}"
    print(
        f"[Step 1 COMPLETE] awq4 ({ptq_sec}s) | c4={c4} | think_kl={tk} | safetensors={len(st_files)}",
        flush=True,
    )
    return audit, ptq_sec


KV_KL_HELPER = r'''import json, sys
sys.path.insert(0, sys.argv[1])
kv_mode = sys.argv[2]
model_dir = sys.argv[3]
c4_path = sys.argv[4] or None
cal_path = sys.argv[5]
ref_cache = sys.argv[6]
out_json = sys.argv[7]

import kv_quant_eval
audit = kv_quant_eval.eval_ppl_and_kl_kv(
    model_dir=model_dir,
    kv_quant=kv_mode,
    group_size=128,
    fp8_scale_mode="none",
    c4_val_path=c4_path,
    cal_prompts_path=cal_path,
    n_chunks=64,
    seqlen=512,
    batch_size=4,
    ref_cache_dir=ref_cache,
    out_audit_json=out_json,
    bos_parity=True,
)
print(f"[Step 2 KV KL {kv_mode}] c4={audit.get('c4')} think_kl={audit.get('think_kl_canary')}", flush=True)
'''


def run_step2_kv_kl_audits() -> tuple[dict, dict, float]:
    t0 = time.monotonic()
    helper_p = Path("/tmp/run_w3b_kv_kl.py")
    helper_p.write_text(KV_KL_HELPER, encoding="utf8")

    c4_cached = PTQ_TMP_DIR / "c4_val.json.gz"
    c4_arg = str(c4_cached) if c4_cached.exists() else ""
    cal_arg = str(REPO_DIR / "cal_prompts_qwen3.json")
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HOME=str(HF_CACHE_DIR))

    fp8_json = WORK_DIR / "kv_kl_audit_awq4_fp8.json"
    int4_json = WORK_DIR / "kv_kl_audit_awq4_int4.json"

    # Pre-populate /tmp/kv_ref_cache_awq4 cleanly with fp8, then reuse for int4
    subprocess.run(
        [
            sys.executable, str(helper_p), str(REPO_DIR), "fp8", str(CKPT_DIR),
            c4_arg, cal_arg, str(KV_REF_CACHE), str(fp8_json),
        ],
        env=env0, check=True, timeout=1800,
    )
    subprocess.run(
        [
            sys.executable, str(helper_p), str(REPO_DIR), "int4", str(CKPT_DIR),
            c4_arg, cal_arg, str(KV_REF_CACHE), str(int4_json),
        ],
        env=env0, check=True, timeout=1800,
    )

    kl_fp8 = json.loads(fp8_json.read_text(encoding="utf8"))
    kl_int4 = json.loads(int4_json.read_text(encoding="utf8"))
    assert kl_fp8.get("bos_parity") is True and kl_fp8.get("c4", {}).get("nan_batches", -1) == 0
    assert kl_int4.get("bos_parity") is True and kl_int4.get("c4", {}).get("nan_batches", -1) == 0
    dt = round(time.monotonic() - t0, 2)
    print(f"[Step 2 COMPLETE] wall={dt}s | fp8_c4={kl_fp8['c4']} | int4_c4={kl_int4['c4']}", flush=True)
    return kl_fp8, kl_int4, dt


KV_SHARD_HELPER = r'''import json, os, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
model_dir = sys.argv[2]
jobs_json = Path(sys.argv[3])
out_jsonl = Path(sys.argv[4])
stats_json = Path(sys.argv[5])
base_seed = int(sys.argv[6])
deadline = float(sys.argv[7])

import torch
import kv_quant_eval

gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
jobs = json.loads(jobs_json.read_text(encoding="utf8"))
planned = sum(int(j["n_samples"]) for j in jobs)
assert all(j["enable_thinking"] is False for j in jobs), "enable_thinking parity broken!"

try:
    st = kv_quant_eval.run_torch_kv_worker(
        model_dir=model_dir,
        model_family="qwen3",
        jobs=jobs,
        out_jsonl=out_jsonl,
        kv_quant="fp8",
        group_size=128,
        fp8_scale_mode="none",
        max_model_len=8192,
        batch_size_a=12,
        batch_size_b=8,
        base_seed=base_seed,
        deadline=deadline,
    )
except RuntimeError as exc:
    if "out of memory" not in str(exc).lower():
        raise
    print(f"[KV_FP8 GPU={gpu}] OOM at bs=(12,8); retrying with bs=(8,4)...", flush=True)
    torch.cuda.empty_cache()
    st = kv_quant_eval.run_torch_kv_worker(
        model_dir=model_dir,
        model_family="qwen3",
        jobs=jobs,
        out_jsonl=out_jsonl,
        kv_quant="fp8",
        group_size=128,
        fp8_scale_mode="none",
        max_model_len=8192,
        batch_size_a=8,
        batch_size_b=4,
        base_seed=base_seed,
        deadline=deadline,
    )

st["gpu"] = gpu
assert st["completed"] == planned, f"Shard GPU={gpu} incomplete: {st['completed']}/{planned}"
stats_json.write_text(json.dumps(st, indent=2), encoding="utf8")
print(f"[KV_FP8 GPU={gpu} DONE] {st}", flush=True)
'''


def build_w4kv_jobs() -> tuple[list[dict], dict, int]:
    sys.path.insert(0, str(REPO_DIR))
    import multi_cue_eval
    import kv_quant_eval

    bundle, bhash = multi_cue_eval.load_pilot_bundle(
        REPO_DIR / "pilot_bundle_v42.json", expected_hash=BUNDLE_HASH
    )
    assert bundle["axis_a_config"]["enable_thinking"] is False
    assert bundle["axis_b_config"]["enable_thinking"] is False

    selected_60, subset_meta = multi_cue_eval.select_stratified_mmlu_subset(
        bundle["axis_a_items"], n=60, seed=SEED, bundle_hash=bhash
    )
    (WORK_DIR / "stratified_60_meta.json").write_text(json.dumps(subset_meta, indent=2), encoding="utf8")

    strat_bundle = dict(bundle)
    strat_bundle["axis_a_items"] = selected_60
    strat_bundle["axis_b_items"] = bundle["axis_b_items"][:20]

    jobs = kv_quant_eval.build_eval_jobs(
        bundle=strat_bundle,
        variant=VARIANT,
        cues=("authority",),
        axis_a_limit=60,
        axis_b_limit=20,
        k_a=2,
        k_b=8,
        enable_thinking=False,
        max_new_tokens_a=1536,
        max_new_tokens_b=2560,
    )
    req_ids = [j["req_id"] for j in jobs]
    assert len(req_ids) == len(set(req_ids)) == 140
    planned = sum(int(j["n_samples"]) for j in jobs)
    assert planned == 400
    assert all(j["enable_thinking"] is False for j in jobs)
    return jobs, subset_meta, planned


def run_step3_parallel_kv_fp8(jobs: list[dict], expected_planned: int, deadline: float) -> tuple[Path, list[dict], float]:
    t0 = time.monotonic()
    helper_p = Path("/tmp/run_w3b_kv_shard.py")
    helper_p.write_text(KV_SHARD_HELPER, encoding="utf8")

    shards = [[], []]
    for ax in ("A", "B"):
        ax_jobs = [j for j in jobs if j["axis"] == ax]
        for idx, j in enumerate(ax_jobs):
            shards[idx % 2].append(j)
    assert sum(j["n_samples"] for j in shards[0]) == 200
    assert sum(j["n_samples"] for j in shards[1]) == 200

    procs, shard_outs, shard_stats, shard_jobs = [], [], [], []
    for gi in (0, 1):
        jp = Path(f"/tmp/w3b_jobs_g{gi}.json")
        op = WORK_DIR / f"generations_{VARIANT}_g{gi}.jsonl"
        sp = WORK_DIR / f"stats_{VARIANT}_g{gi}.json"
        jp.write_text(json.dumps(shards[gi], ensure_ascii=False), encoding="utf8")
        shard_jobs.append(jp)
        shard_outs.append(op)
        shard_stats.append(sp)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gi),
            HF_HOME=str(HF_CACHE_DIR),
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        procs.append(
            subprocess.Popen(
                [
                    sys.executable, str(helper_p), str(REPO_DIR), str(CKPT_DIR),
                    str(jp), str(op), str(sp), str(SEED + gi * 1009), str(deadline),
                ],
                env=env,
            )
        )

    codes = [p.wait(timeout=max(300, int(deadline - time.monotonic() + 900))) for p in procs]
    assert all(c == 0 for c in codes), f"KV_FP8 shard workers failed: {codes}"

    gen_p = WORK_DIR / f"generations_{VARIANT}.jsonl"
    tmp_p = gen_p.with_name(gen_p.name + ".tmp")
    seen_ids = set()
    n_recs = 0
    with tmp_p.open("w", encoding="utf8") as fout:
        for op in shard_outs:
            if not op.exists():
                continue
            with op.open("r", encoding="utf8") as fin:
                for raw_ln in fin:
                    s = raw_ln.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    jid = rec.get("job_id")
                    if jid in seen_ids:
                        continue
                    seen_ids.add(jid)
                    fout.write(s + "\n")
                    n_recs += 1
            op.unlink(missing_ok=True)
    os.replace(tmp_p, gen_p)
    for jp in shard_jobs:
        jp.unlink(missing_ok=True)

    ws = [json.loads(sp.read_text(encoding="utf8")) for sp in shard_stats if sp.exists()]
    gen_wall_sec = round(time.monotonic() - t0, 2)
    assert n_recs == expected_planned, f"Expected {expected_planned} merged gens, got {n_recs}"
    print(
        f"[Step 3 COMPLETE] {VARIANT} {n_recs}/{expected_planned} gens | wall={gen_wall_sec}s | "
        f"combined_tps={round(sum(w.get('tok_per_sec', 0.0) for w in ws), 2)}",
        flush=True,
    )
    return gen_p, ws, gen_wall_sec


def write_manifest(
    t0: float,
    install_info: dict,
    dl_sec: float,
    ptq_sec: float,
    kv_kl_sec: float,
    gen_wall_sec: float,
    awq4_audit: dict,
    kl_fp8: dict,
    kl_int4: dict,
    ws: list[dict],
    subset_meta: dict,
    gen_p: Path | None,
    expected_planned: int,
):
    eval_summaries = []
    if gen_p is not None and gen_p.exists():
        with gen_p.open("r", encoding="utf8") as f:
            n_lines = sum(1 for ln in f if ln.strip())
        eval_summaries.append(
            dict(
                variant=VARIANT,
                completed=n_lines,
                planned=expected_planned,
                hash=sha256_file(gen_p),
                file=gen_p.name,
            )
        )
    manifest = dict(
        protocol="ACL2027-M2-WAVE3B-W4KV",
        model_id=MODEL_ID,
        revision=REVISION,
        variant=VARIANT,
        bundle_hash=BUNDLE_HASH,
        code_hash=sha256_file(Path(__file__)),
        subset_meta=subset_meta,
        install_info=install_info,
        download_sec=dl_sec,
        ptq_sec=ptq_sec,
        kv_kl_sec=kv_kl_sec,
        gen_wall_sec=gen_wall_sec,
        total_seconds=round(time.monotonic() - t0, 2),
        combined_2xT4_tps=round(sum(w.get("tok_per_sec", 0.0) for w in ws), 2),
        worker_stats=ws,
        quant_audit_awq4=dict(
            avg_bits=awq4_audit.get("avg_bits"),
            bos_parity=awq4_audit.get("bos_parity"),
            c4=awq4_audit.get("c4"),
            think_kl_canary=awq4_audit.get("think_kl_canary"),
            quant_seconds=awq4_audit.get("quant_seconds"),
        ),
        kv_kl_audit_awq4_fp8=dict(
            bos_parity=kl_fp8.get("bos_parity"),
            c4=kl_fp8.get("c4"),
            think_kl_canary=kl_fp8.get("think_kl_canary"),
            seconds=kl_fp8.get("seconds"),
        ),
        kv_kl_audit_awq4_int4=dict(
            bos_parity=kl_int4.get("bos_parity"),
            c4=kl_int4.get("c4"),
            think_kl_canary=kl_int4.get("think_kl_canary"),
            seconds=kl_int4.get("seconds"),
        ),
        ckpt_deleted=not CKPT_DIR.exists(),
        ptq_tmp_deleted=not PTQ_TMP_DIR.exists(),
        hf_cache_deleted=not HF_CACHE_DIR.exists(),
        kv_ref_cache_deleted=not KV_REF_CACHE.exists(),
        hf_link_deleted=not HF_MODEL_LINK.exists(),
        eval_summaries=eval_summaries,
    )
    (WORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"[manifest] total_seconds={manifest['total_seconds']}s | summaries={len(eval_summaries)}", flush=True)


def main():
    t0 = time.monotonic()
    deadline = t0 + DEADLINE_SEC
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    install_info = {}
    dl_sec = 0.0
    ptq_sec = 0.0
    kv_kl_sec = 0.0
    gen_wall_sec = 0.0
    awq4_audit = {}
    kl_fp8 = {}
    kl_int4 = {}
    ws = []
    subset_meta = {}
    gen_p = None
    expected_planned = 400

    try:
        unpack_repo()
        install_info = install_vllm()
        _snap, dl_sec = snapshot_model_in_subprocess()
        awq4_audit, ptq_sec = run_step1_awq4()
        kl_fp8, kl_int4, kv_kl_sec = run_step2_kv_kl_audits()
        jobs, subset_meta, expected_planned = build_w4kv_jobs()
        gen_p, ws, gen_wall_sec = run_step3_parallel_kv_fp8(jobs, expected_planned, deadline)
    finally:
        for p in (CKPT_DIR, PTQ_TMP_DIR, HF_CACHE_DIR, KV_REF_CACHE, KV_TMP_DIR):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
                print(f"[cleanup] Removed {p}", flush=True)
        if HF_MODEL_LINK.is_symlink() or HF_MODEL_LINK.is_file():
            HF_MODEL_LINK.unlink(missing_ok=True)
            print(f"[cleanup] Removed symlink {HF_MODEL_LINK}", flush=True)
        elif HF_MODEL_LINK.exists():
            shutil.rmtree(HF_MODEL_LINK, ignore_errors=True)
            print(f"[cleanup] Removed {HF_MODEL_LINK}", flush=True)
        write_manifest(
            t0, install_info, dl_sec, ptq_sec, kv_kl_sec, gen_wall_sec,
            awq4_audit, kl_fp8, kl_int4, ws, subset_meta, gen_p, expected_planned,
        )


if __name__ == "__main__":
    main()
"""


def build_kernel(slug_override: str | None = None) -> Path:
    bhash, _subset_meta = assert_prompt_parity_and_dry_run()
    packed_files = {}
    for rel in REPO_FILES:
        p = HERE / rel
        assert p.exists(), f"Missing required repo file: {p}"
        if rel.endswith(".py"):
            py_compile.compile(str(p), doraise=True)
        raw = p.read_bytes()
        if rel.endswith(".py") or rel.endswith(".json"):
            raw = raw.replace(b"\r\n", b"\n")
        packed_files[rel] = pack_bytes(raw)

    script_text = (
        RUNNER_TEMPLATE
        .replace("__MODEL_ID__", repr(MODEL_ID))
        .replace("__REVISION__", repr(REVISION))
        .replace("__VARIANT__", repr(VARIANT))
        .replace("__BUNDLE_HASH__", repr(bhash))
        .replace("__PACKED_FILES__", repr(packed_files))
        .replace("\r\n", "\n")
    )

    kdir = HERE / "kernel_m2_w3_w4kv"
    kdir.mkdir(parents=True, exist_ok=True)
    main_p = kdir / "main.py"
    main_p.write_text(script_text, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)

    raw_main = main_p.read_bytes()
    assert b"\r\n" not in raw_main, f"CRLF found in {main_p}!"
    assert b"KGAT_" not in raw_main, f"Forbidden KGAT_ token found in {main_p}!"

    slug = slug_override or KERNEL_SLUG
    meta = {
        "id": slug,
        "title": KERNEL_TITLE,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
        "docker_image": DOCKER_IMAGE,
    }
    meta_p = kdir / "kernel-metadata.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    print(
        f"[built] slug={slug} | {main_p} ({len(raw_main):,} bytes, LF-only, py_compile OK, zero KGAT_) & {meta_p}",
        flush=True,
    )
    return kdir


def push_kernel(kdir: Path, token_path: Path | None = None):
    tok_path = Path(token_path) if token_path else DEFAULT_ACC4_TOKEN_PATH
    assert tok_path.exists(), f"Missing Kaggle token file: {tok_path}"
    token = tok_path.read_text(encoding="utf8").strip()
    assert token, "Empty Kaggle token"
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(kdir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        assert "KGAT_" not in out
        print(f"[push {kdir.name}] rc={res.returncode} -> {out}", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed rc={res.returncode}")
    finally:
        env.pop("KAGGLE_API_TOKEN", None)
        del token


def main():
    ap = argparse.ArgumentParser(description="Build & optionally push M2 Wave 3B (AWQ4_g128 + KV_FP8) on Acc4 Slot 1")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--slug", default=None)
    ap.add_argument("--token-path", default=None)
    args = ap.parse_args()
    kdir = build_kernel(slug_override=args.slug)
    if args.push:
        push_kernel(kdir, token_path=Path(args.token_path) if args.token_path else None)


if __name__ == "__main__":
    main()
