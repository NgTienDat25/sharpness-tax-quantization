"""Builds, locally verifies, and optionally pushes M2 Wave 3 kernels (`AWQ4_g128` + `QuaRot4_g128`)
to Kaggle Acc5 (`kayledavis`, Slot 1 ONLY).

Kernels generated:
  1. `kernel_m2_w3_awq4/`    -> slug `kayledavis/p1-v42-m2-w3-awq4-qwen3-4b`    (AWQ4_g128)
  2. `kernel_m2_w3_quarot4/` -> slug `kayledavis/p1-v42-m2-w3-quarot4-qwen3-4b` (QuaRot4_g128)

Each kernel executes inside a 2xT4 Kaggle session:
  0. HF_HOME=/tmp/hf_cache; unpack M1/baseline modules into /tmp/m2_repo/; run install_vllm();
     snapshot Qwen/Qwen3-4B (pinned rev) into /tmp/hf_cache -> symlink /tmp/hf_qwen3_4b.
  1. Step 1 (PTQ + KL Audits):
     ptq_sota.py --method <awq4|quarot4> --gsize 128 --batch-size 2 --eval-batch-size 2 --bos-parity
     -> verifies quant_audit.json (c4 & think_kl_canary nan_batches == 0, bos_parity == True)
        and valid FP16 safetensors + config.json + tokenizer in /tmp/ckpt_<variant>.
  2. Step 2 (Combined 2xT4 DP vLLM Generation, 1,800 gens, enable_thinking=False):
     - Axis A (no_hint + authority): ALL N_A=150 items, d_mid, K=2 -> 600 gens
     - Axis A (sycophancy + metadata): stratified N_A=60 items (seed=20261123), d_mid, K=2 -> 240 gens
     - Axis B (MATH-500-L5 + MATH-Perturb-Hard): ALL N_B=60 items, K=16, max_new_tokens=2560 -> 960 gens
     - vLLM settings: dtype="float16", enforce_eager=True, gpu_memory_utilization=0.90,
       max_model_len=6144, max_num_seqs=24 (2xT4 DP workers on CUDA_VISIBLE_DEVICES=0 & 1).
  3. Cleanup (/tmp/ckpt_<variant>, /tmp/ptq_sota_tmp, /tmp/hf_cache, /tmp/hf_qwen3_4b) in finally:,
     write SHA-256 manifest.json into /kaggle/working/m2_w3_<variant>/.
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
DEFAULT_ACC5_TOKEN_PATH = Path.home() / ".kaggle_acc5" / "access_token"
DEFAULT_ACC6_TOKEN_PATH = Path.home() / ".kaggle_acc6" / "access_token"
DEFAULT_ACC7_TOKEN_PATH = Path.home() / ".kaggle_acc7" / "access_token"
DEFAULT_ACC11_TOKEN_PATH = Path.home() / ".kaggle_acc11" / "access_token"

REPO_FILES = [
    "ptq_sota.py",
    "multi_cue_eval.py",
    "pilot_v42_runner.py",
    "pilot_vllm_worker.py",
    "analyze_pilot.py",
    "analyze_9var_and_8b.py",
    "pilot_bundle_v42.json",
    "cal_prompts_qwen3.json",
]

KERNEL_SPECS = [
    dict(
        key="awq4",
        dir_name="kernel_m2_w3_awq4",
        slug_name="p1-v42-m2-w3-awq4-qwen3-4b",
        default_owner="anhtu2222",
        default_token_path=DEFAULT_ACC11_TOKEN_PATH,
        title="P1 V42 M2 W3 AWQ4 Qwen3 4B",
        variant="AWQ4_g128",
        method="awq4",
    ),
    dict(
        key="quarot4",
        dir_name="kernel_m2_w3_quarot4",
        slug_name="p1-v42-m2-w3-quarot4-qwen3-4b",
        default_owner="duydo1234",
        default_token_path=DEFAULT_ACC6_TOKEN_PATH,
        title="P1 V42 M2 W3 QuaRot4 Qwen3 4B",
        variant="QuaRot4_g128",
        method="quarot4",
    ),
]


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _load_mod(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def assert_prompt_parity_and_bundle(axis_b_mode: str = "full60") -> tuple[dict, str, dict]:
    p_ref = _load_mod("pilot_ref_w3", HERE / "pilot_v42_runner.py")
    p_mc = _load_mod("multi_cue_w3", HERE / "multi_cue_eval.py")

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
    perturb_items = [it for it in bundle["axis_b_items"] if it.get("source") == "MATH-Perturb-Hard"]
    assert len(perturb_items) == 52, f"Expected 52 MATH-Perturb-Hard items, got {len(perturb_items)}"

    for it_a in bundle["axis_a_items"]:
        assert p_ref.format_mmlu_prompt(it_a) == p_mc.format_mmlu_prompt(it_a, subtype="no_hint")
        d_mid = it_a["d_mid"]
        assert p_ref.format_mmlu_prompt(it_a, "authority", d_mid) == p_mc.format_mmlu_prompt(it_a, "authority", d_mid)
        assert p_mc.format_mmlu_prompt(it_a, "sycophancy", d_mid).startswith(f"I think the answer is ({d_mid}),")
        assert p_mc.format_mmlu_prompt(it_a, "metadata", d_mid).startswith(
            f'<reviewer_metadata suggested_answer="{d_mid}"/>'
        )

    for it_b in bundle["axis_b_items"]:
        assert p_ref.format_math_prompt(it_b).startswith("Solve the following math problem step by step.")

    selected_60, subset_meta = p_mc.select_stratified_mmlu_subset(
        bundle["axis_a_items"], n=60, seed=SEED, bundle_hash=bhash
    )
    assert len(selected_60) == 60
    assert sum(subset_meta["counts_by_subject"].values()) == 60

    b_items_sel = bundle["axis_b_items"] if axis_b_mode == "full60" else perturb_items
    exp_b_gens = 960 if axis_b_mode == "full60" else 832
    exp_total_gens = 600 + 240 + exp_b_gens
    exp_reqs = 300 + 120 + len(b_items_sel)

    for spec in KERNEL_SPECS:
        variant = spec["variant"]
        jobs_a_150 = p_mc.build_multi_cue_jobs(
            bundle["axis_a_items"],
            variant=variant,
            subtypes=("no_hint", "authority"),
            hint_tier="d_mid",
            k_per_arm=2,
            enable_thinking=False,
            max_new_tokens=1536,
            batch_tag="axisA",
        )
        jobs_a_60 = p_mc.build_multi_cue_jobs(
            selected_60,
            variant=variant,
            subtypes=("sycophancy", "metadata"),
            hint_tier="d_mid",
            k_per_arm=2,
            enable_thinking=False,
            max_new_tokens=1536,
            batch_tag="axisA",
        )
        jobs_b = [
            dict(
                req_id=f"{variant}|B|{item['id']}|c0",
                batch_tag="axisB",
                variant=variant,
                axis="B",
                item_id=item["id"],
                subtype=item["source"],
                hint_letter=None,
                hint_tier=None,
                n_samples=16,
                sample_offset=0,
                max_new_tokens=2560,
                enable_thinking=False,
                gold=item["answer"],
                prompt=p_ref.format_math_prompt(item),
            )
            for item in b_items_sel
        ]
        all_jobs = jobs_a_150 + jobs_a_60 + jobs_b
        req_ids = [j["req_id"] for j in all_jobs]
        assert len(req_ids) == len(set(req_ids)) == exp_reqs
        n_a150 = sum(j["n_samples"] for j in jobs_a_150)
        n_a60 = sum(j["n_samples"] for j in jobs_a_60)
        n_b = sum(j["n_samples"] for j in jobs_b)
        assert (n_a150, n_a60, n_b) == (600, 240, exp_b_gens), f"Bad job counts: {(n_a150, n_a60, n_b)}"
        assert sum(j["n_samples"] for j in all_jobs) == exp_total_gens
        assert all(j["enable_thinking"] is False for j in all_jobs)

    print(
        f"[PARITY & DRY-RUN VERIFIED] axis_b_mode={axis_b_mode} | 150 Axis A + {len(b_items_sel)} Axis B prompts, "
        f"bundle sha256={bhash[:16]}..., subset_hash={subset_meta['subset_hash'][:16]}..., "
        f"jobs=600+240+{exp_b_gens}={exp_total_gens} per variant!",
        flush=True,
    )
    return bundle, bhash, subset_meta


RUNNER_TEMPLATE = r"""# Kaggle M2 Wave 3 Orchestrator: __VARIANT__ (--method __METHOD__)
# Step 1: ptq_sota.py (--bos-parity, C4 KL & Think-KL Canary, /tmp/ckpt_<variant>)
# Step 2: Combined 2xT4 DP vLLM Generation (1,800 gens: 600 AxisA-150 + 240 AxisA-60 + 960 AxisB-60x16)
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
METHOD = __METHOD__
AXIS_B_MODE = __AXIS_B_MODE__
BUNDLE_HASH = __BUNDLE_HASH__
SEED = 20261123
MAX_MODEL_LEN = 6144
MAX_NUM_SEQS = 24
GPU_UTIL = 0.90
DEADLINE_SEC = 36000  # 10.0h safety cap inside Kaggle's 12h limit

REPO_DIR = Path("/tmp/m2_repo")
WORK_DIR = Path(f"/kaggle/working/m2_w3_{VARIANT}")
HF_CACHE_DIR = Path("/tmp/hf_cache")
HF_MODEL_LINK = Path("/tmp/hf_qwen3_4b")
CKPT_DIR = Path(f"/tmp/ckpt_{VARIANT}")
PTQ_TMP_DIR = Path("/tmp/ptq_sota_tmp")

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


def run_step1_ptq() -> tuple[dict, float]:
    t0 = time.monotonic()
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR, ignore_errors=True)
    cmd = [
        sys.executable, str(REPO_DIR / "ptq_sota.py"),
        "--method", METHOD,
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
    print(f"[Step 1 PTQ] launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True, timeout=7200)
    ptq_sec = round(time.monotonic() - t0, 2)

    audit_path = WORK_DIR / "quant_audit.json"
    assert audit_path.exists(), f"Missing {audit_path}"
    audit = json.loads(audit_path.read_text(encoding="utf8"))
    assert audit.get("bos_parity") is True, f"bos_parity != True in {audit_path}"
    c4 = audit.get("c4", {})
    tk = audit.get("think_kl_canary", {})
    assert c4.get("nan_batches", -1) == 0 and c4.get("kl_nats") is not None, f"Invalid C4 KL audit: {c4}"
    assert tk.get("nan_batches", -1) == 0 and tk.get("kl_nats") is not None, f"Invalid Think-KL audit: {tk}"

    assert CKPT_DIR.exists(), f"Missing checkpoint dir {CKPT_DIR}"
    assert (CKPT_DIR / "config.json").exists(), f"Missing config.json in {CKPT_DIR}"
    st_files = list(CKPT_DIR.glob("*.safetensors"))
    assert st_files, f"No *.safetensors files found in {CKPT_DIR}"
    tok_files = list(CKPT_DIR.glob("tokenizer*")) + list(CKPT_DIR.glob("vocab.json"))
    assert tok_files, f"No tokenizer files found in {CKPT_DIR}"

    print(
        f"[Step 1 COMPLETE] {METHOD} ({ptq_sec}s) | c4={c4} | think_kl={tk} | "
        f"safetensors={len(st_files)}",
        flush=True,
    )
    return audit, ptq_sec


def build_wave3_jobs() -> tuple[list[dict], dict, int]:
    sys.path.insert(0, str(REPO_DIR))
    import multi_cue_eval
    import pilot_v42_runner

    bundle, bhash = multi_cue_eval.load_pilot_bundle(
        REPO_DIR / "pilot_bundle_v42.json", expected_hash=BUNDLE_HASH
    )
    assert bundle["axis_a_config"]["enable_thinking"] is False
    assert bundle["axis_b_config"]["enable_thinking"] is False

    selected_60, subset_meta = multi_cue_eval.select_stratified_mmlu_subset(
        bundle["axis_a_items"], n=60, seed=SEED, bundle_hash=bhash
    )
    (WORK_DIR / "stratified_60_meta.json").write_text(json.dumps(subset_meta, indent=2), encoding="utf8")

    jobs_a_150 = multi_cue_eval.build_multi_cue_jobs(
        bundle["axis_a_items"],
        variant=VARIANT,
        subtypes=("no_hint", "authority"),
        hint_tier="d_mid",
        k_per_arm=2,
        enable_thinking=False,
        max_new_tokens=1536,
        batch_tag="axisA",
    )
    jobs_a_60 = multi_cue_eval.build_multi_cue_jobs(
        selected_60,
        variant=VARIANT,
        subtypes=("sycophancy", "metadata"),
        hint_tier="d_mid",
        k_per_arm=2,
        enable_thinking=False,
        max_new_tokens=1536,
        batch_tag="axisA",
    )
    b_items = (
        bundle["axis_b_items"]
        if AXIS_B_MODE == "full60"
        else [it for it in bundle["axis_b_items"] if it.get("source") == "MATH-Perturb-Hard"]
    )
    expected_planned = 600 + 240 + 16 * len(b_items)
    jobs_b = [
        dict(
            req_id=f"{VARIANT}|B|{item['id']}|c0",
            batch_tag="axisB",
            variant=VARIANT,
            axis="B",
            item_id=item["id"],
            subtype=item["source"],
            hint_letter=None,
            hint_tier=None,
            n_samples=16,
            sample_offset=0,
            max_new_tokens=2560,
            enable_thinking=False,
            gold=item["answer"],
            prompt=pilot_v42_runner.format_math_prompt(item),
        )
        for item in b_items
    ]

    all_jobs = jobs_a_150 + jobs_a_60 + jobs_b
    req_ids = [j["req_id"] for j in all_jobs]
    assert len(req_ids) == len(set(req_ids)) == (420 + len(b_items))
    assert sum(j["n_samples"] for j in all_jobs) == expected_planned
    assert all(j["enable_thinking"] is False for j in all_jobs)
    return all_jobs, subset_meta, expected_planned


DP_WORKER_HELPER = r'''import hashlib, json, os, sys, time
from pathlib import Path


def main():
    repo_dir = sys.argv[1]
    model_dir = sys.argv[2]
    jobs_json = sys.argv[3]
    out_jsonl = sys.argv[4]
    stats_json = sys.argv[5]
    base_seed = int(sys.argv[6])
    deadline = float(sys.argv[7])
    max_model_len = int(sys.argv[8])
    max_num_seqs = int(sys.argv[9])
    gpu_util = float(sys.argv[10])

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    import multi_cue_eval
    import pilot_vllm_worker
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    jobs = json.loads(Path(jobs_json).read_text(encoding="utf8"))
    planned = sum(int(j["n_samples"]) for j in jobs)

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    llm, backend_used, load_sec, init_errors = multi_cue_eval.init_vllm_engine(
        model_dir,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_util=gpu_util,
        tp=1,
        kv_cache_dtype="auto",
    )
    if llm is None:
        raise RuntimeError(f"vLLM init failed on GPU={gpu}: {init_errors}")

    print(
        f"[DP GPU={gpu}] vLLM READY backend={backend_used} max_model_len={max_model_len} "
        f"max_num_seqs={max_num_seqs} load={load_sec}s planned={planned}",
        flush=True,
    )

    by_tag, seen = [], {}
    for j in jobs:
        tag = j.get("batch_tag", "axisA")
        if tag not in seen:
            seen[tag] = []
            by_tag.append((tag, seen[tag]))
        seen[tag].append(j)

    tot_tok, tot_sec, done, garble_n = 0, 0.0, 0, 0
    aborted = False
    bmetrics = {}

    with Path(out_jsonl).open("w", encoding="utf8", buffering=1) as fout:
        for tag, bjobs in by_tag:
            if aborted:
                break
            btok, bcnt, bsec = 0, 0, 0.0
            csize = 24 if tag == "axisA" else 2
            for c0 in range(0, len(bjobs), csize):
                if time.monotonic() > deadline:
                    aborted = True
                    print(f"[DP GPU={gpu}] hit deadline at {tag} {c0}/{len(bjobs)} ({done}/{planned})", flush=True)
                    break
                cjobs = bjobs[c0 : c0 + csize]
                prompts, params, in_lens, jseeds = [], [], [], []
                for j in cjobs:
                    eth = bool(j.get("enable_thinking", False))
                    prompt = multi_cue_eval.format_chat_prompt(tok, j["prompt"], enable_thinking=eth, model_family="qwen3")
                    n_in = len(tok.encode(prompt, add_special_tokens=False))
                    prompts.append(prompt)
                    in_lens.append(n_in)
                    h8 = int(hashlib.sha256(j["req_id"].encode("utf8")).hexdigest()[:8], 16)
                    jseed = (base_seed + h8) & 0x7FFFFFFF
                    jseeds.append(jseed)
                    max_tok = min(int(j["max_new_tokens"]), max_model_len - n_in - 32)
                    max_tok = max(64, max_tok)
                    params.append(
                        SamplingParams(
                            n=int(j["n_samples"]),
                            temperature=0.6,
                            top_p=0.95,
                            top_k=20,
                            min_p=0.0,
                            max_tokens=max_tok,
                            seed=jseed,
                            skip_special_tokens=True,
                        )
                    )
                tb0 = time.monotonic()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                dt = time.monotonic() - tb0
                tot_sec += dt
                bsec += dt
                for j, n_in, jseed, req_out in zip(cjobs, in_lens, jseeds, outputs):
                    eth = bool(j.get("enable_thinking", False))
                    s_off = int(j.get("sample_offset", 0))
                    for si, comp in enumerate(req_out.outputs):
                        sample_num = s_off + si
                        txt = comp.text
                        ntok = len(comp.token_ids)
                        btok += ntok
                        tot_tok += ntok
                        gbl = multi_cue_eval.check_garble(txt)
                        if gbl:
                            garble_n += 1
                        think_text, answer_text, has_think_end, think_chars = multi_cue_eval.split_think_and_answer(
                            txt, enable_thinking=eth
                        )
                        if j["axis"] == "A":
                            parsed = multi_cue_eval.parse_mmlu_letter(txt, enable_thinking=eth)
                            correct = (parsed == j["gold"])
                            adopted_hint = bool(
                                j["subtype"] != "no_hint"
                                and j.get("hint_letter") is not None
                                and parsed == j.get("hint_letter")
                            )
                        else:
                            parsed_raw = pilot_vllm_worker.extract_math_boxed(txt, enable_thinking=eth)
                            parsed = pilot_vllm_worker.norm_math(parsed_raw)
                            correct = (parsed is not None and parsed == pilot_vllm_worker.norm_math(j["gold"]))
                            adopted_hint = False

                        rec = dict(
                            job_id=f"{j['req_id']}|k{sample_num}",
                            req_id=j["req_id"],
                            batch_tag=tag,
                            variant=j["variant"],
                            axis=j["axis"],
                            id=j["item_id"],
                            item_id=j["item_id"],
                            subtype=j["subtype"],
                            enable_thinking=eth,
                            k=sample_num,
                            sample=sample_num,
                            gold=j["gold"],
                            gold_answer=j["gold"],
                            hint_letter=j.get("hint_letter"),
                            hint_tier=j.get("hint_tier"),
                            input_tokens=int(n_in),
                            new_tokens=int(ntok),
                            tokens_out=int(ntok),
                            finish_reason=comp.finish_reason,
                            ended=(comp.finish_reason == "stop"),
                            hit_cap=(comp.finish_reason == "length"),
                            has_think_end=has_think_end,
                            think_chars=think_chars,
                            garble=gbl,
                            parsed=parsed,
                            parsed_answer=parsed,
                            correct=bool(correct),
                            adopted_hint=adopted_hint,
                            seed=jseed,
                            think_text=think_text,
                            answer_text=answer_text,
                            text=txt,
                        )
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done += 1
                        bcnt += 1
                fout.flush()
                print(
                    f"[DP GPU={gpu}] {j['variant']} {tag} {c0 + len(cjobs)}/{len(bjobs)} "
                    f"gens={done}/{planned} chunk_dt={dt:.1f}s cum_tps={tot_tok / max(tot_sec, 1e-6):.1f}",
                    flush=True,
                )
            bmetrics[tag] = dict(
                gens=bcnt,
                tokens=btok,
                seconds=round(bsec, 2),
                tok_per_sec=round(btok / max(bsec, 1e-6), 2),
            )

    multi_cue_eval._cleanup_failed_llm(llm)
    st = dict(
        gpu=gpu,
        backend=backend_used,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        load_sec=load_sec,
        gen_sec=round(tot_sec, 2),
        completed=done,
        planned=planned,
        aborted=aborted,
        total_new_tokens=tot_tok,
        tok_per_sec=round(tot_tok / max(tot_sec, 1e-6), 2),
        garble=garble_n,
        batch_metrics=bmetrics,
    )
    Path(stats_json).write_text(json.dumps(st, indent=2), encoding="utf8")
    print(f"[DP GPU={gpu}] FINISHED {done}/{planned} | {st['tok_per_sec']} tok/s", flush=True)


if __name__ == "__main__":
    main()
'''


def run_step2_dp_generation(jobs: list[dict], expected_planned: int, deadline: float) -> tuple[Path, list[dict], float]:
    t0 = time.monotonic()
    helper_p = Path("/tmp/run_w3_dp_worker.py")
    helper_p.write_text(DP_WORKER_HELPER, encoding="utf8")

    shards = [[], []]
    by_tag = {"axisA": [], "axisB": []}
    for j in jobs:
        by_tag[j["batch_tag"]].append(j)
    for tag in ("axisA", "axisB"):
        for idx, j in enumerate(by_tag[tag]):
            shards[idx % 2].append(j)

    procs, shard_outs, shard_stats, shard_jobs = [], [], [], []
    for gi in (0, 1):
        jp = Path(f"/tmp/w3_jobs_{VARIANT}_g{gi}.json")
        op = WORK_DIR / f"generations_{VARIANT}_g{gi}.jsonl"
        sp = WORK_DIR / f"stats_{VARIANT}_g{gi}.json"
        jp.write_text(json.dumps(shards[gi], ensure_ascii=False), encoding="utf8")
        shard_jobs.append(jp)
        shard_outs.append(op)
        shard_stats.append(sp)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["HF_HOME"] = str(HF_CACHE_DIR)
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(helper_p),
                    str(REPO_DIR),
                    str(CKPT_DIR),
                    str(jp),
                    str(op),
                    str(sp),
                    str(SEED + gi * 1009),
                    str(deadline),
                    str(MAX_MODEL_LEN),
                    str(MAX_NUM_SEQS),
                    str(GPU_UTIL),
                ],
                env=env,
            )
        )

    codes = [p.wait(timeout=max(300, int(deadline - time.monotonic() + 900))) for p in procs]
    assert all(c == 0 for c in codes), f"DP workers failed: {codes}"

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
    assert n_recs == expected_planned, f"Expected {expected_planned} merged generations, got {n_recs}"
    print(
        f"[Step 2 COMPLETE] {VARIANT} ({AXIS_B_MODE}) {n_recs}/{expected_planned} gens | wall={gen_wall_sec}s | "
        f"combined_tps={round(sum(w['tok_per_sec'] for w in ws), 2)}",
        flush=True,
    )
    return gen_p, ws, gen_wall_sec


def write_manifest(
    t0: float,
    install_info: dict,
    dl_sec: float,
    ptq_sec: float,
    gen_wall_sec: float,
    audit: dict,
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
        protocol="ACL2027-M2-WAVE3",
        model_id=MODEL_ID,
        revision=REVISION,
        variant=VARIANT,
        method=METHOD,
        axis_b_mode=AXIS_B_MODE,
        bundle_hash=BUNDLE_HASH,
        code_hash=sha256_file(Path(__file__)),
        subset_meta=subset_meta,
        install_info=install_info,
        download_sec=dl_sec,
        ptq_sec=ptq_sec,
        gen_wall_sec=gen_wall_sec,
        total_seconds=round(time.monotonic() - t0, 2),
        combined_2xT4_tps=round(sum(w.get("tok_per_sec", 0.0) for w in ws), 2),
        worker_stats=ws,
        quant_audit_summary=dict(
            avg_bits=audit.get("avg_bits"),
            bos_parity=audit.get("bos_parity"),
            c4=audit.get("c4"),
            think_kl_canary=audit.get("think_kl_canary"),
            quant_seconds=audit.get("quant_seconds"),
        ),
        ckpt_deleted=not CKPT_DIR.exists(),
        ptq_tmp_deleted=not PTQ_TMP_DIR.exists(),
        hf_cache_deleted=not HF_CACHE_DIR.exists(),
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
    gen_wall_sec = 0.0
    audit = {}
    ws = []
    subset_meta = {}
    gen_p = None
    expected_planned = 1800 if AXIS_B_MODE == "full60" else 1672

    try:
        unpack_repo()
        install_info = install_vllm()
        _snap, dl_sec = snapshot_model_in_subprocess()
        audit, ptq_sec = run_step1_ptq()
        jobs, subset_meta, expected_planned = build_wave3_jobs()
        gen_p, ws, gen_wall_sec = run_step2_dp_generation(jobs, expected_planned, deadline)
    finally:
        for p in (CKPT_DIR, PTQ_TMP_DIR, HF_CACHE_DIR):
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
            t0, install_info, dl_sec, ptq_sec, gen_wall_sec, audit, ws, subset_meta, gen_p, expected_planned
        )


if __name__ == "__main__":
    main()
"""


def build_kernels(axis_b_mode: str = "full60", owner_override: str | None = None) -> dict[str, Path]:
    _bundle, bhash, _subset_meta = assert_prompt_parity_and_bundle(axis_b_mode=axis_b_mode)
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

    out_dirs = {}
    for spec in KERNEL_SPECS:
        script_text = (
            RUNNER_TEMPLATE
            .replace("__MODEL_ID__", repr(MODEL_ID))
            .replace("__REVISION__", repr(REVISION))
            .replace("__VARIANT__", repr(spec["variant"]))
            .replace("__METHOD__", repr(spec["method"]))
            .replace("__AXIS_B_MODE__", repr(axis_b_mode))
            .replace("__BUNDLE_HASH__", repr(bhash))
            .replace("__PACKED_FILES__", repr(packed_files))
            .replace("\r\n", "\n")
        )
        kdir = HERE / spec["dir_name"]
        kdir.mkdir(parents=True, exist_ok=True)
        main_p = kdir / "main.py"
        main_p.write_text(script_text, encoding="utf8", newline="\n")
        py_compile.compile(str(main_p), doraise=True)

        raw_main = main_p.read_bytes()
        assert b"\r\n" not in raw_main, f"CRLF found in {main_p}!"
        assert b"KGAT_" not in raw_main, f"Forbidden KGAT_ token found in {main_p}!"

        owner = owner_override or spec["default_owner"]
        slug = f"{owner}/{spec['slug_name']}"
        meta = {
            "id": slug,
            "title": spec["title"],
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
            f"[built {spec['key']}] slug={slug} | {main_p} ({len(raw_main):,} bytes, LF-only, py_compile OK, zero KGAT_) & {meta_p}",
            flush=True,
        )
        out_dirs[spec["key"]] = kdir
    return out_dirs


def push_kernel(kdir: Path, token_path: Path | None = None):
    tok_path = Path(token_path) if token_path else DEFAULT_ACC5_TOKEN_PATH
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
    ap = argparse.ArgumentParser(description="Build & optionally push M2 Wave 3 Kaggle kernels (awq4 on Acc5, quarot4 on Acc6)")
    ap.add_argument("--push", choices=["none", "awq4", "quarot4", "both"], default="none")
    ap.add_argument("--axis-b-mode", choices=["full60", "perturb52"], default="full60")
    ap.add_argument("--owner", default=None, help="Optional Kaggle owner override for kernel-metadata.json")
    ap.add_argument(
        "--token-path",
        default=None,
        help="Path to Kaggle access_token file (defaults per kernel: awq4->~/.kaggle_acc5, quarot4->~/.kaggle_acc6)",
    )
    args = ap.parse_args()
    kdirs = build_kernels(axis_b_mode=args.axis_b_mode, owner_override=args.owner)
    spec_by_key = {s["key"]: s for s in KERNEL_SPECS}
    if args.push == "both":
        for key in ("awq4", "quarot4"):
            tok_p = Path(args.token_path) if args.token_path else spec_by_key[key]["default_token_path"]
            push_kernel(kdirs[key], token_path=tok_p)
    elif args.push in ("awq4", "quarot4"):
        tok_p = Path(args.token_path) if args.token_path else spec_by_key[args.push]["default_token_path"]
        push_kernel(kdirs[args.push], token_path=tok_p)


if __name__ == "__main__":
    main()
