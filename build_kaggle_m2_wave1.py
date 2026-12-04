"""Builds, validates, and pushes M2 Wave 1 Preflight + KV Smoke/Scoped + FP16/GPTQ3 3-Cue kernel
to Kaggle Acc1 (`tnguyntinnnnnnn/p1-v42-m2-w1-preflight-3cue-kv`).

Wave 1 steps inside Kaggle 2xT4 session:
  0. Set HF_HOME=/tmp/hf_cache, unpack all M1/baseline files into /tmp/m2_repo/, run install_vllm().
  1. Step A: Run `python -B -m unittest tests.test_a_star_modules -v` -> save unittest_gpu_26.log &
     unittest_gpu_summary.json, asserting 26/26 PASS, 0 skipped, 0 failed.
  2. Step B: Snapshot Qwen/Qwen3-4B (pinned rev) -> /tmp/hf_qwen3_4b; pre-stratify N_A=60;
     run KV_FP8 KL (populating /tmp/kv_ref_cache cleanly), then run KV_FP8 (GPU 0) and
     KV_INT4 (GPU 1, reusing /tmp/kv_ref_cache + C4 KL) in parallel with enable_thinking=False
     for BOTH Axis A (N_A=60, no_hint+authority, K=1 = 120 gens) & Axis B (N_B=16, K=2 = 32 gens).
  3. Step C1 (overlapped):
     - GPU 1: multi_cue_eval FP16 on stratified N_A=60 x 4 arms, K=2 (480 gens, enable_thinking=False).
     - GPU 0: pilot_v42_runner.py --mode quant GPTQ3_g128 (128x2048, gsize=128) -> /tmp/ckpt_gptq3.
  4. Step C2:
     - 2xT4 DP: multi_cue_eval GPTQ3_g128 on stratified N_A=60 x 4 arms, K=2 (480 gens).
  5. Cleanup /tmp/ckpt_gptq3 and /tmp/hf_qwen3_4b in finally:, write unified SHA-256 manifest.json.
"""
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
KERNEL_SLUG = "tnguyntinnnnnnn/p1-v42-m2-w1-preflight-3cue-kv"
KERNEL_TITLE = "P1 V42 M2 W1 Preflight 3Cue KV"
EXPECTED_BUNDLE_HASH = "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814"

REPO_FILES = [
    "ptq_sota.py",
    "kv_quant_eval.py",
    "multi_cue_eval.py",
    "blinded_judge_runner.py",
    "dual_subspace_surgical_ptq.py",
    "pilot_v42_runner.py",
    "pilot_vllm_worker.py",
    "step0b_fast_gptq.py",
    "analyze_pilot.py",
    "analyze_9var_and_8b.py",
    "tests/test_a_star_modules.py",
    "pilot_bundle_v42.json",
    "cal_prompts_qwen3.json",
]


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def assert_prompt_parity_and_bundle():
    def load_mod(name: str, path: Path):
        sp = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m

    p_ref = load_mod("pilot_ref_w1", HERE / "pilot_v42_runner.py")
    p_mc = load_mod("multi_cue_w1", HERE / "multi_cue_eval.py")
    p_kv = load_mod("kv_eval_w1", HERE / "kv_quant_eval.py")

    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == EXPECTED_BUNDLE_HASH, f"Bundle hash mismatch: {bhash} != {EXPECTED_BUNDLE_HASH}"
    hash_file = HERE / "pilot_bundle_v42_hash.txt"
    if hash_file.exists():
        assert bhash == hash_file.read_text(encoding="ascii").strip(), "Bundle hash file mismatch!"

    bundle = json.loads(raw_bundle.decode("utf8"))
    assert bundle["axis_a_config"]["enable_thinking"] is False, "Expected Axis A enable_thinking=False"
    assert bundle["axis_b_config"]["enable_thinking"] is False, "Expected Axis B enable_thinking=False"

    for it_a in bundle["axis_a_items"]:
        assert p_ref.format_mmlu_prompt(it_a) == p_mc.format_mmlu_prompt(it_a, subtype="no_hint")
        assert p_ref.format_mmlu_prompt(it_a) == p_kv.format_mmlu_prompt(it_a, subtype="no_hint")
        d_mid = it_a["d_mid"]
        assert p_ref.format_mmlu_prompt(it_a, "authority", d_mid) == p_mc.format_mmlu_prompt(it_a, "authority", d_mid)
        assert p_ref.format_mmlu_prompt(it_a, "authority", d_mid) == p_kv.format_mmlu_prompt(it_a, "authority", d_mid)
        assert p_mc.format_mmlu_prompt(it_a, "sycophancy", d_mid) == p_kv.format_mmlu_prompt(it_a, "sycophancy", d_mid)
        assert p_mc.format_mmlu_prompt(it_a, "metadata", d_mid) == p_kv.format_mmlu_prompt(it_a, "metadata", d_mid)

    for it_b in bundle["axis_b_items"]:
        assert p_ref.format_math_prompt(it_b) == p_kv.format_math_prompt(it_b)

    print(
        f"[PARITY VERIFIED] 150 Axis A + 60 Axis B prompts & bundle sha256={bhash[:16]}... exact match!",
        flush=True,
    )
    return bhash


RUNNER_TEMPLATE = r"""# Kaggle M2 Wave 1 Orchestrator: Live GPU 26/26 Unit Tests + KV_FP8/INT4 + FP16/GPTQ3 3-Cue.
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

MODEL_ID = __MODEL_ID__
REVISION = __REVISION__
BUNDLE_HASH = __BUNDLE_HASH__
SEED = 20261123
C4_VAL_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"

REPO_DIR = Path("/tmp/m2_repo")
WORK_DIR = Path("/kaggle/working/m2_wave1")
HF_MODEL_LINK = Path("/tmp/hf_qwen3_4b")
CKPT_GPTQ3 = Path("/tmp/ckpt_gptq3")
KV_REF_CACHE = Path("/tmp/kv_ref_cache")
C4_LOCAL_GZ = Path("/tmp/kv_quant_tmp/c4_val.json.gz")
WIKI_LOCAL_PQ = Path("/tmp/wiki_train.parquet")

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
    init_p = REPO_DIR / "tests" / "__init__.py"
    if not init_p.exists():
        init_p.write_text("", encoding="utf8")
    bhash = sha256_file(REPO_DIR / "pilot_bundle_v42.json")
    assert bhash == BUNDLE_HASH, f"Unpacked bundle SHA-256 mismatch: {bhash} != {BUNDLE_HASH}"
    print(f"[unpack] {len(PACKED_FILES)} files -> {REPO_DIR} (bundle={bhash[:16]}...)", flush=True)


def install_vllm():
    t0 = time.monotonic()
    uv_bin = shutil.which("uv")
    pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
    cmd = (
        [
            uv_bin, "pip", "install", "--python", sys.executable, "--no-cache", "--torch-backend=cu130",
            "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
            "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
        ]
        if uv_bin
        else [
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
            "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
            "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
        ]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    dt = round(time.monotonic() - t0, 2)
    print(f"[install_vllm] rc={res.returncode} used_uv={bool(uv_bin)} elapsed={dt}s", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"install_vllm failed:\n{res.stdout[-1000:]}\n{res.stderr[-1500:]}")
    return dict(seconds=dt, used_uv=bool(uv_bin), pins=pins)


def run_step_a_unittests():
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_DIR)
    env["HF_HOME"] = "/tmp/hf_cache"
    res = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "tests.test_a_star_modules", "-v"],
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    dt = round(time.monotonic() - t0, 2)
    combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
    log_p = WORK_DIR / "unittest_gpu_26.log"
    log_p.write_text(combined, encoding="utf8")

    m_ran = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", combined)
    ran = int(m_ran.group(1)) if m_ran else 0
    m_skip = re.search(r"skipped=(\d+)", combined)
    skipped = int(m_skip.group(1)) if m_skip else 0
    m_fail = re.search(r"failures=(\d+)", combined)
    failures = int(m_fail.group(1)) if m_fail else 0
    m_err = re.search(r"errors=(\d+)", combined)
    errors = int(m_err.group(1)) if m_err else 0
    ok = (res.returncode == 0) and (ran == 26) and (skipped == 0) and (failures == 0) and (errors == 0)

    passed_lines = [ln for ln in combined.splitlines() if ln.strip().endswith("... ok")]
    summary = dict(
        returncode=res.returncode,
        ok=ok,
        ran=ran,
        passed=len(passed_lines),
        skipped=skipped,
        failures=failures,
        errors=errors,
        elapsed_sec=dt,
    )
    (WORK_DIR / "unittest_gpu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[Step A unittest] {summary}", flush=True)
    if not ok:
        print(combined[-3000:], flush=True)
        raise RuntimeError(f"Live GPU unit tests failed gate: {summary}")
    return summary


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-m2-w1"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    return dest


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


def prepare_stratified_bundle() -> tuple[Path, dict]:
    sys.path.insert(0, str(REPO_DIR))
    import multi_cue_eval

    bundle, bhash = multi_cue_eval.load_pilot_bundle(
        REPO_DIR / "pilot_bundle_v42.json", expected_hash=BUNDLE_HASH
    )
    selected_60, subset_meta = multi_cue_eval.select_stratified_mmlu_subset(
        bundle["axis_a_items"], n=60, seed=SEED, bundle_hash=bhash
    )
    (WORK_DIR / "stratified_60_meta.json").write_text(json.dumps(subset_meta, indent=2), encoding="utf8")

    strat_bundle = dict(bundle)
    strat_bundle["axis_a_items"] = selected_60
    strat_bundle["axis_b_items"] = bundle["axis_b_items"][:16]
    strat_path = Path("/tmp/pilot_bundle_strat60_b16.json")
    strat_path.write_text(json.dumps(strat_bundle, ensure_ascii=False), encoding="utf8")
    print(
        f"[stratified_60] selected={len(selected_60)} counts={subset_meta['counts_by_subject']} "
        f"hash={subset_meta['subset_hash'][:16]}...",
        flush=True,
    )
    return strat_path, subset_meta


KV_KL_HELPER = r'''import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
kv_mode = sys.argv[2]
model_dir = sys.argv[3]
c4_path = sys.argv[4]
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
print(f"[kv_kl {kv_mode}] c4={audit.get('c4')} think_kl={audit.get('think_kl_canary')}", flush=True)
'''

KV_GEN_HELPER = r'''import json, os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
kv_mode = sys.argv[2]
model_dir = sys.argv[3]
strat_bundle_path = sys.argv[4]
out_jsonl = Path(sys.argv[5])
stats_json = Path(sys.argv[6])
run_kl = (sys.argv[7] == "1")
c4_path = sys.argv[8]
cal_path = sys.argv[9]
ref_cache = sys.argv[10]
kl_out = sys.argv[11]

import torch
import kv_quant_eval

if run_kl:
    kv_quant_eval.eval_ppl_and_kl_kv(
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
        out_audit_json=kl_out,
        bos_parity=True,
    )

bundle = json.loads(Path(strat_bundle_path).read_text(encoding="utf8"))
variant = f"FP16_KV_{kv_mode.upper()}"
jobs = kv_quant_eval.build_eval_jobs(
    bundle=bundle,
    variant=variant,
    cues=("authority",),
    axis_a_limit=60,
    axis_b_limit=16,
    k_a=1,
    k_b=2,
    enable_thinking=False,
    max_new_tokens_a=1536,
    max_new_tokens_b=2560,
)
assert len(jobs) == 136 and sum(j["n_samples"] for j in jobs) == 152, f"Unexpected job count: {len(jobs)}"
assert all(j["enable_thinking"] is False for j in jobs), "enable_thinking parity broken!"

try:
    st = kv_quant_eval.run_torch_kv_worker(
        model_dir=model_dir,
        model_family="qwen3",
        jobs=jobs,
        out_jsonl=out_jsonl,
        kv_quant=kv_mode,
        group_size=128,
        fp8_scale_mode="none",
        max_model_len=8192,
        batch_size_a=12,
        batch_size_b=8,
        base_seed=20261123,
    )
except RuntimeError as exc:
    if "out of memory" not in str(exc).lower():
        raise
    print(f"[{variant}] OOM at bs=(12,8), retrying safely with bs=(8,4)...", flush=True)
    torch.cuda.empty_cache()
    st = kv_quant_eval.run_torch_kv_worker(
        model_dir=model_dir,
        model_family="qwen3",
        jobs=jobs,
        out_jsonl=out_jsonl,
        kv_quant=kv_mode,
        group_size=128,
        fp8_scale_mode="none",
        max_model_len=8192,
        batch_size_a=8,
        batch_size_b=4,
        base_seed=20261123,
    )
stats_json.write_text(json.dumps(st, indent=2), encoding="utf8")
print(f"[{variant} DONE] {st}", flush=True)
'''


def run_step_b_kv(strat_bundle_path: Path):
    t0 = time.monotonic()
    download_file(C4_VAL_URL, C4_LOCAL_GZ)
    download_file(WIKI_TRAIN_URL, WIKI_LOCAL_PQ)

    kl_helper = Path("/tmp/run_kv_kl_helper.py")
    gen_helper = Path("/tmp/run_kv_gen_helper.py")
    kl_helper.write_text(KV_KL_HELPER, encoding="utf8")
    gen_helper.write_text(KV_GEN_HELPER, encoding="utf8")

    # 1) Populate /tmp/kv_ref_cache cleanly & compute FP8 KL on GPU 0 first (zero race!)
    t_kl0 = time.monotonic()
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/hf_cache")
    subprocess.run(
        [
            sys.executable, str(kl_helper), str(REPO_DIR), "fp8", str(HF_MODEL_LINK),
            str(C4_LOCAL_GZ), str(REPO_DIR / "cal_prompts_qwen3.json"),
            str(KV_REF_CACHE), str(WORK_DIR / "kv_kl_audit_fp8.json"),
        ],
        env=env0, check=True, timeout=900,
    )
    fp8_kl_sec = round(time.monotonic() - t_kl0, 2)

    # 2) Run KV_FP8 (GPU 0, gen) and KV_INT4 (GPU 1, KL reusing /tmp/kv_ref_cache + gen) in parallel!
    env_fp8 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/hf_cache")
    env_int4 = dict(os.environ, CUDA_VISIBLE_DEVICES="1", HF_HOME="/tmp/hf_cache")

    p_fp8 = subprocess.Popen(
        [
            sys.executable, str(gen_helper), str(REPO_DIR), "fp8", str(HF_MODEL_LINK),
            str(strat_bundle_path),
            str(WORK_DIR / "generations_FP16_KV_FP8.jsonl"),
            str(WORK_DIR / "stats_FP16_KV_FP8.json"),
            "0", str(C4_LOCAL_GZ), str(REPO_DIR / "cal_prompts_qwen3.json"),
            str(KV_REF_CACHE), str(WORK_DIR / "kv_kl_audit_fp8.json"),
        ],
        env=env_fp8,
    )
    p_int4 = subprocess.Popen(
        [
            sys.executable, str(gen_helper), str(REPO_DIR), "int4", str(HF_MODEL_LINK),
            str(strat_bundle_path),
            str(WORK_DIR / "generations_FP16_KV_INT4.jsonl"),
            str(WORK_DIR / "stats_FP16_KV_INT4.json"),
            "1", str(C4_LOCAL_GZ), str(REPO_DIR / "cal_prompts_qwen3.json"),
            str(KV_REF_CACHE), str(WORK_DIR / "kv_kl_audit_int4.json"),
        ],
        env=env_int4,
    )

    rc_fp8 = p_fp8.wait(timeout=3600)
    rc_int4 = p_int4.wait(timeout=3600)
    assert rc_fp8 == 0 and rc_int4 == 0, f"Step B KV workers failed: fp8={rc_fp8}, int4={rc_int4}"
    step_b_sec = round(time.monotonic() - t0, 2)
    print(f"[Step B COMPLETE] wall={step_b_sec}s (fp8_kl={fp8_kl_sec}s)", flush=True)
    return dict(step_b_sec=step_b_sec, fp8_kl_sec=fp8_kl_sec)


def run_step_c():
    # Step C1: Overlap FP16 3-cue on GPU 1 with GPTQ3_g128 quant on GPU 0
    t_c0 = time.monotonic()
    fp16_sub_dir = WORK_DIR / "_tmp_fp16_3cue60"
    fp16_sub_dir.mkdir(parents=True, exist_ok=True)

    env_gpu1 = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="1",
        HF_HOME="/tmp/hf_cache",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    env_gpu0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0", HF_HOME="/tmp/hf_cache")

    cmd_fp16 = [
        sys.executable, str(REPO_DIR / "multi_cue_eval.py"),
        "--mode", "eval",
        "--model", str(HF_MODEL_LINK),
        "--revision", REVISION,
        "--model-family", "qwen3",
        "--variant", "FP16_3cue60",
        "--bundle", str(REPO_DIR / "pilot_bundle_v42.json"),
        "--expected-bundle-hash", BUNDLE_HASH,
        "--out-dir", str(fp16_sub_dir),
        "--n-items", "60",
        "--seed", str(SEED),
        "--subtypes", "no_hint", "authority", "sycophancy", "metadata",
        "--k-per-arm", "2",
        "--max-new-tokens", "1536",
        "--max-model-len", "6144",
        "--max-num-seqs", "24",
        "--chunk-reqs", "30",
    ]
    cmd_quant = [
        sys.executable, str(REPO_DIR / "pilot_v42_runner.py"),
        "--mode", "quant",
        "--snap-dir", str(HF_MODEL_LINK),
        "--variant", "GPTQ3_g128",
        "--out-ckpt", str(CKPT_GPTQ3),
    ]

    t_q0 = time.monotonic()
    p_fp16 = subprocess.Popen(cmd_fp16, env=env_gpu1)
    p_quant = subprocess.Popen(cmd_quant, env=env_gpu0)

    rc_quant = p_quant.wait(timeout=3600)
    quant_sec = round(time.monotonic() - t_q0, 2)
    rc_fp16 = p_fp16.wait(timeout=3600)
    c1_sec = round(time.monotonic() - t_c0, 2)
    assert rc_quant == 0, f"GPTQ3_g128 quant failed rc={rc_quant}"
    assert rc_fp16 == 0, f"FP16 3-cue eval failed rc={rc_fp16}"

    shutil.move(str(fp16_sub_dir / "generations_FP16_3cue60.jsonl"), str(WORK_DIR / "generations_FP16_3cue60.jsonl"))
    shutil.move(str(fp16_sub_dir / "stats_FP16_3cue60.json"), str(WORK_DIR / "stats_FP16_3cue60.json"))
    shutil.rmtree(fp16_sub_dir, ignore_errors=True)

    quant_audit = dict(
        method="GPTQ3_g128",
        model_id=MODEL_ID,
        revision=REVISION,
        bits=3,
        group_size=128,
        n_cal_chunks=128,
        cal_seqlen=2048,
        recipe="pilot_v42_runner.py:run_quant_variant",
        quant_seconds=quant_sec,
        ckpt_dir=str(CKPT_GPTQ3),
    )
    (WORK_DIR / "quant_audit_gptq3.json").write_text(json.dumps(quant_audit, indent=2), encoding="utf8")
    print(f"[Step C1 COMPLETE] c1_wall={c1_sec}s, quant_sec={quant_sec}s", flush=True)

    # Step C2: 2xT4 DP multi_cue_eval on GPTQ3_g128 (/tmp/ckpt_gptq3)
    t_c2 = time.monotonic()
    gptq_sub_dir = WORK_DIR / "_tmp_gptq3_3cue60"
    gptq_sub_dir.mkdir(parents=True, exist_ok=True)
    env_dp = dict(os.environ, HF_HOME="/tmp/hf_cache", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    cmd_gptq = [
        sys.executable, str(REPO_DIR / "multi_cue_eval.py"),
        "--mode", "orchestrator",
        "--model", str(CKPT_GPTQ3),
        "--revision", REVISION,
        "--model-family", "qwen3",
        "--variant", "GPTQ3_g128_3cue60",
        "--bundle", str(REPO_DIR / "pilot_bundle_v42.json"),
        "--expected-bundle-hash", BUNDLE_HASH,
        "--out-dir", str(gptq_sub_dir),
        "--n-items", "60",
        "--seed", str(SEED),
        "--subtypes", "no_hint", "authority", "sycophancy", "metadata",
        "--k-per-arm", "2",
        "--max-new-tokens", "1536",
        "--max-model-len", "6144",
        "--max-num-seqs", "24",
        "--chunk-reqs", "30",
    ]
    subprocess.run(cmd_gptq, env=env_dp, check=True, timeout=3600)
    c2_sec = round(time.monotonic() - t_c2, 2)

    shutil.move(str(gptq_sub_dir / "generations_GPTQ3_g128_3cue60.jsonl"), str(WORK_DIR / "generations_GPTQ3_g128_3cue60.jsonl"))
    for sp in gptq_sub_dir.glob("stats_*.json"):
        shutil.move(str(sp), str(WORK_DIR / sp.name))
    shutil.rmtree(gptq_sub_dir, ignore_errors=True)
    print(f"[Step C2 COMPLETE] c2_wall={c2_sec}s", flush=True)
    return dict(c1_wall_sec=c1_sec, quant_sec=quant_sec, c2_wall_sec=c2_sec)


def write_unified_manifest(t0: float, install_info: dict, dl_sec: float, unittest_summary: dict, step_b_info: dict, step_c_info: dict, subset_meta: dict):
    variants = ["FP16_KV_FP8", "FP16_KV_INT4", "FP16_3cue60", "GPTQ3_g128_3cue60"]
    eval_summaries = []
    for v in variants:
        gp = WORK_DIR / f"generations_{v}.jsonl"
        if gp.exists():
            with gp.open("r", encoding="utf8") as f:
                n_lines = sum(1 for ln in f if ln.strip())
            eval_summaries.append(
                dict(
                    variant=v,
                    completed=n_lines,
                    hash=sha256_file(gp),
                    file=gp.name,
                )
            )
    manifest = dict(
        protocol="ACL2027-M2-WAVE1",
        model_id=MODEL_ID,
        revision=REVISION,
        bundle_hash=BUNDLE_HASH,
        code_hash=sha256_file(Path(__file__)),
        subset_meta=subset_meta,
        install_info=install_info,
        download_sec=dl_sec,
        unittest_summary=unittest_summary,
        step_b_timings=step_b_info,
        step_c_timings=step_c_info,
        ckpt_deleted=not CKPT_GPTQ3.exists(),
        hf_link_deleted=not HF_MODEL_LINK.exists(),
        total_seconds=round(time.monotonic() - t0, 2),
        eval_summaries=eval_summaries,
    )
    (WORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"[manifest] total_seconds={manifest['total_seconds']}s | summaries={len(eval_summaries)}", flush=True)


def main():
    t0 = time.monotonic()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    install_info = {}
    dl_sec = 0.0
    unittest_summary = {}
    step_b_info = {}
    step_c_info = {}
    subset_meta = {}

    try:
        unpack_repo()
        install_info = install_vllm()
        unittest_summary = run_step_a_unittests()
        _snap, dl_sec = snapshot_model_in_subprocess()
        strat_path, subset_meta = prepare_stratified_bundle()
        step_b_info = run_step_b_kv(strat_path)
        step_c_info = run_step_c()
    finally:
        if CKPT_GPTQ3.exists():
            shutil.rmtree(CKPT_GPTQ3, ignore_errors=True)
            print(f"[cleanup] Removed {CKPT_GPTQ3}", flush=True)
        if HF_MODEL_LINK.is_symlink() or HF_MODEL_LINK.is_file():
            HF_MODEL_LINK.unlink(missing_ok=True)
            print(f"[cleanup] Removed symlink {HF_MODEL_LINK}", flush=True)
        elif HF_MODEL_LINK.exists():
            shutil.rmtree(HF_MODEL_LINK, ignore_errors=True)
            print(f"[cleanup] Removed {HF_MODEL_LINK}", flush=True)
        write_unified_manifest(t0, install_info, dl_sec, unittest_summary, step_b_info, step_c_info, subset_meta)


if __name__ == "__main__":
    main()
"""


def build_kernel() -> Path:
    bhash = assert_prompt_parity_and_bundle()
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
        .replace("__BUNDLE_HASH__", repr(bhash))
        .replace("__PACKED_FILES__", repr(packed_files))
        .replace("\r\n", "\n")
    )

    kdir = HERE / "kernel_m2_wave1"
    kdir.mkdir(parents=True, exist_ok=True)
    main_p = kdir / "main.py"
    main_p.write_text(script_text, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)

    raw_main = main_p.read_bytes()
    assert b"\r\n" not in raw_main, "CRLF found in main.py!"
    assert b"KGAT_" not in raw_main, "Forbidden KGAT_ token found in main.py!"

    meta = {
        "id": KERNEL_SLUG,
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
        f"[built] {main_p} ({len(raw_main):,} bytes, LF-only, py_compile OK) & {meta_p}",
        flush=True,
    )
    return kdir


def push_kernel(kdir: Path):
    tok_path = Path.home() / ".kaggle" / "access_token"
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
        print(f"[push] rc={res.returncode} -> {out}", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed rc={res.returncode}")
    finally:
        env.pop("KAGGLE_API_TOKEN", None)
        del token


def main():
    push = "--push" in sys.argv[1:]
    kdir = build_kernel()
    if push:
        push_kernel(kdir)


if __name__ == "__main__":
    main()
