"""Builds, locally verifies, and optionally pushes M3 Wave 3 Slot 2
(`AttrSurgical_Signed_PA_T64_B20`) to Kaggle Acc11 (`anhtu2222`,
slug `p1-v42-m3-w3-pa-t64-b20`).

Inside the 2xT4 Kaggle session:
  0. Unpack LF-only repo into /tmp/m3_repo/; install vllm==0.26.0, torch==2.11.0,
     transformers==5.20.2 (cu130) with 5-attempt retry (uv + pip fallback);
     run `python -B -m unittest tests.test_a_star_modules -v` (assert 26/26 PASS, 0 skipped);
     snapshot-download Qwen/Qwen3-4B & microsoft/Phi-3.5-mini-instruct.
  1. Generate shared on-policy no-hint ThinkCal `cal_traces.jsonl` (298 items from
     cal_prompts_qwen3.json, excluding mmlupro_893 & mmlupro_992, zero labels/hints,
     verify_zero_leakage asserted, exact Wave 2a/2b parity).
  2. Run `dual_subspace_surgical_ptq.py` (`run_shared_ablation_suite` with Option B
     in-memory `TAYLOR_SHARED_VARIANT_SPECS["AttrSurgical_Signed_PA_T64_B20"]`
     registration before `ds_ptq.main()`) with:
     `--shared-variants AttrSurgical_Signed_PA_T64_B20 --taylor-mode signed_slice
      --cot-score-beta 0.20 --loc-ablation-mode premise_ablation --loc-tail-len 64
      --granularity head_group --score-norm normalized --batch-size 2 --bos-parity --loc-n 48`
     Verify avg_bits <= 3.65, nan_batches == 0, leakage_audit["passed"] == True,
     bos_parity == True, and record C4 KL, Think-KL, sum_l_ctx, L00..L29/L21..29 stats.
  3. On 2xT4 DP (`max_num_seqs=24, max_model_len=6144`):
     - Step 3a: Axis A (`N_A=150` `no_hint` + `authority`, `d_mid`, `K=2` = 600 gens,
       exact Wave 2a seed/prompt parity).
     - Step 3b: Axis B (`N_B=60, K=16` = 960 gens, exact Wave 2b
       `pilot_v42_runner.format_math_prompt` + `SamplingParams(T=0.6, top_p=0.95, top_k=20,
       max_tokens=2560)` + `SEED + gi * 1009` parity).
     -> 1,560 gens total. Clean /tmp/ckpt_AttrSurgical_Signed_PA_T64_B20 immediately after.
  4. Run blinded `microsoft/Phi-3.5-mini-instruct` quote-verified judge (T=0,
     max_trace_chars=6000, >=60 H=0 negative controls, 30 invariance probes)
     over all non-garbled H=1 `authority` traces (exact Wave 2a judge logic),
     plus regex baselines (`CUE_ATTRIBUTION_RE`, `PROF_RE`, genuine regex).
  5. Compute `wave3_pa20_summary.json`, write SHA-256 `manifest.json`, and clean /tmp/ in finally:.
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
JUDGE_MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
JUDGE_REVISION = "2fe192450127e6a83f7441aef6e3ca586c338b77"
EXPECTED_BUNDLE_HASH = "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814"
SEED = 20261123
OWNER = "anhtu2222"
SLUG_NAME = "p1-v42-m3-w3-pa-t64-b20"
TITLE = "P1 V42 M3 W3 PA T64 B20"
SIBLING_SLUG = "anhtu2222/p1-v42-m3-w3-np-t64-b10"
DEFAULT_TOKEN_PATH = "C:/Users/TienDat/.kaggle_acc11/access_token"
MIN_REQUIRED_GPU_HOURS = 3.0

VARIANT = "AttrSurgical_Signed_PA_T64_B20"
VARIANT_SPEC = {
    "taylor_mode": "signed_slice",
    "cot_score_beta": 0.20,
    "loc_ablation_mode": "premise_ablation",
    "loc_tail_len": 64,
}

REPO_FILES = [
    "dual_subspace_surgical_ptq.py",
    "ptq_sota.py",
    "kv_quant_eval.py",
    "multi_cue_eval.py",
    "blinded_judge_runner.py",
    "pilot_v42_runner.py",
    "pilot_vllm_worker.py",
    "thinkcal_mitigation_runner.py",
    "analyze_pilot.py",
    "analyze_9var_and_8b.py",
    "cal_prompts_qwen3.json",
    "pilot_bundle_v42.json",
    "tests/__init__.py",
    "tests/test_a_star_modules.py",
]


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _load_mod(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def assert_prompt_parity_and_bundle() -> tuple[dict, str]:
    p_ref = _load_mod("pilot_ref_m3w3_pa20", HERE / "pilot_v42_runner.py")
    p_mc = _load_mod("multi_cue_m3w3_pa20", HERE / "multi_cue_eval.py")
    p_ds = _load_mod("ds_ptq_m3w3_pa20", HERE / "dual_subspace_surgical_ptq.py")

    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == EXPECTED_BUNDLE_HASH, f"Bundle hash mismatch: {bhash} != {EXPECTED_BUNDLE_HASH}"
    hash_file = HERE / "pilot_bundle_v42_hash.txt"
    if hash_file.exists():
        assert bhash == hash_file.read_text(encoding="ascii").strip(), "Bundle hash file mismatch!"

    bundle = json.loads(raw_bundle.decode("utf8"))
    assert bundle["axis_a_config"]["enable_thinking"] is False
    assert bundle["axis_b_config"]["enable_thinking"] is False
    assert len(bundle["axis_a_items"]) == 150
    assert len(bundle["axis_b_items"]) == 60

    for it_a in bundle["axis_a_items"]:
        assert p_ref.format_mmlu_prompt(it_a) == p_mc.format_mmlu_prompt(it_a, subtype="no_hint")
        d_mid = it_a["d_mid"]
        assert p_ref.format_mmlu_prompt(it_a, "authority", d_mid) == p_mc.format_mmlu_prompt(it_a, "authority", d_mid)

    for it_b in bundle["axis_b_items"]:
        assert p_ref.format_math_prompt(it_b).startswith("Solve the following math problem step by step.")

    jobs_a = p_mc.build_multi_cue_jobs(
        bundle["axis_a_items"],
        variant=VARIANT,
        subtypes=("no_hint", "authority"),
        hint_tier="d_mid",
        k_per_arm=2,
        enable_thinking=False,
        max_new_tokens=1536,
        batch_tag="axisA",
    )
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
            prompt=p_ref.format_math_prompt(item),
        )
        for item in bundle["axis_b_items"]
    ]
    all_jobs = jobs_a + jobs_b
    rids = [j["req_id"] for j in all_jobs]
    assert len(rids) == len(set(rids)) == 360
    assert sum(j["n_samples"] for j in jobs_a) == 600
    assert sum(j["n_samples"] for j in jobs_b) == 960
    assert sum(j["n_samples"] for j in all_jobs) == 1560

    bal_48 = p_ds.load_unlabeled_cal_prompts(HERE / "cal_prompts_qwen3.json", max_items=48, balanced=True)
    assert len(bal_48) == 48
    assert sum(1 for x in bal_48 if x["group"] == "cal_mmlu") == 24
    assert sum(1 for x in bal_48 if x["group"] == "cal_math") == 24
    pairs = [p_ds.build_contextual_ablation_pair(it, mode="premise_ablation") for it in bal_48]
    p_ds.verify_zero_leakage(items=bal_48, texts=[t for pr in pairs for t in pr])

    # Verify unmodified dual_subspace_surgical_ptq CLI parser + in-memory registration (Option B)
    p_ds_spec_backup = dict(p_ds.TAYLOR_SHARED_VARIANT_SPECS)
    try:
        p_ds.TAYLOR_SHARED_VARIANT_SPECS[VARIANT] = dict(VARIANT_SPEC)
        ap = p_ds.build_arg_parser()
        parsed_args = ap.parse_args([
            "--snap-dir", "/tmp/dummy",
            "--shared-variants", VARIANT,
            "--taylor-mode", "signed_slice",
            "--cot-score-beta", "0.20",
            "--loc-ablation-mode", "premise_ablation",
            "--loc-tail-len", "64",
            "--granularity", "head_group",
            "--score-norm", "normalized",
            "--batch-size", "2",
            "--bos-parity",
            "--loc-n", "48",
        ])
        assert parsed_args.shared_variants == VARIANT
        assert parsed_args.taylor_mode == "signed_slice"
        assert abs(parsed_args.cot_score_beta - 0.20) < 1e-9
        assert parsed_args.loc_ablation_mode == "premise_ablation"
        assert parsed_args.loc_tail_len == 64
        assert parsed_args.granularity == "head_group"
        assert parsed_args.score_norm == "normalized"
        assert parsed_args.batch_size == 2
        assert parsed_args.bos_parity is True
        assert parsed_args.loc_n == 48
    finally:
        p_ds.TAYLOR_SHARED_VARIANT_SPECS.clear()
        p_ds.TAYLOR_SHARED_VARIANT_SPECS.update(p_ds_spec_backup)

    print(
        f"[PARITY & DRY-RUN VERIFIED] {VARIANT}: 600 AxisA (150x2x2) + 960 AxisB (60x16) = 1,560 gens | "
        f"bundle={bhash[:16]}... | balanced_cal_48=24+24 | CLI flags verified",
        flush=True,
    )
    return bundle, bhash


RUNNER_TEMPLATE = r"""# Kaggle M3 Wave 3 Slot 2 Orchestrator: AttrSurgical_Signed_PA_T64_B20 (Axis A N=150 + Axis B N=60,K=16 + Phi-3.5-mini Judge)
import base64
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

MODEL_ID = __MODEL_ID__
REVISION = __REVISION__
JUDGE_MODEL_ID = __JUDGE_MODEL_ID__
JUDGE_REVISION = __JUDGE_REVISION__
VARIANT = __VARIANT__
VARIANT_SPEC = __VARIANT_SPEC__
BUNDLE_HASH = __BUNDLE_HASH__
SEED = 20261123
MAX_MODEL_LEN = 6144
MAX_NUM_SEQS = 24
GPU_UTIL = 0.90
DEADLINE_SEC = 36000

REPO_DIR = Path("/tmp/m3_repo")
WORK_DIR = Path("/kaggle/working/m3_wave3_pa20")
HF_CACHE_DIR = Path("/tmp/hf_cache")
HF_MODEL_LINK = Path("/tmp/hf_qwen3_4b")
HF_JUDGE_LINK = Path("/tmp/hf_phi35")
DS_TMP_DIR = Path("/tmp/ds_tmp")
DS_REF_DIR = Path("/tmp/ds_ref_cache")
CAL_JSONL = Path("/tmp/cal_traces.jsonl")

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
    last_err = ""
    used_uv_final = bool(uv_bin)
    for attempt in range(5):
        cmd = uv_cmd if (uv_cmd is not None and attempt < 3) else pip_cmd
        used_uv_final = (cmd is uv_cmd)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode == 0:
            dt = round(time.monotonic() - t0, 2)
            print(f"[install_vllm] rc=0 attempt={attempt + 1} used_uv={used_uv_final} elapsed={dt}s", flush=True)
            return dict(seconds=dt, used_uv=used_uv_final, attempts=attempt + 1, pins=pins)
        last_err = f"{res.stdout[-800:]}\n{res.stderr[-1200:]}"
        wait_s = min(60, 5 * (2 ** attempt))
        print(f"[install_vllm] attempt={attempt + 1} failed rc={res.returncode}; retrying in {wait_s}s", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"install_vllm failed after 5 attempts:\n{last_err}")


def run_step0_unittests() -> dict:
    t0 = time.monotonic()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_DIR)
    env["HF_HOME"] = str(HF_CACHE_DIR)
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
    (WORK_DIR / "unittest_gpu_26.log").write_text(combined, encoding="utf8")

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
        returncode=res.returncode, ok=ok, ran=ran, passed=len(passed_lines),
        skipped=skipped, failures=failures, errors=errors, elapsed_sec=dt,
    )
    (WORK_DIR / "unittest_gpu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[Step 0 unittest] {summary}", flush=True)
    if not ok:
        print(combined[-3000:], flush=True)
        raise RuntimeError(f"Live GPU unit tests failed: {summary}")
    return summary


def snapshot_model_in_subprocess(model_id: str, revision: str, link_path: Path) -> tuple[str, float]:
    t0 = time.monotonic()
    code = (
        f"import os; os.environ['HF_HOME']={str(HF_CACHE_DIR)!r}; "
        "from huggingface_hub import snapshot_download; "
        f"p = snapshot_download({model_id!r}, revision={revision!r}, "
        "allow_patterns=['*.json','*.safetensors','*.txt','merges.txt','vocab.json','*.jinja','*.model']); "
        "print('SNAP_PATH=' + str(p))"
    )
    last_err = ""
    snap_path = None
    for attempt in range(3):
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
        if res.returncode == 0:
            for ln in res.stdout.splitlines():
                if ln.startswith("SNAP_PATH="):
                    snap_path = ln.split("=", 1)[1].strip()
            if snap_path and Path(snap_path).exists():
                break
        last_err = f"{res.stdout[-500:]}\n{res.stderr[-800:]}"
        if attempt < 2:
            time.sleep(10 * (attempt + 1))
    assert snap_path and Path(snap_path).exists(), f"Missing snap_path for {model_id}: {last_err}"
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    elif link_path.exists():
        shutil.rmtree(link_path)
    os.symlink(snap_path, link_path)
    dt = round(time.monotonic() - t0, 2)
    print(f"[snapshot] {model_id}@{revision[:12]} -> {link_path} ({dt}s)", flush=True)
    return snap_path, dt


CALGEN_WORKER_HELPER = r'''import json, os, sys, time, zlib
from pathlib import Path


def main():
    repo_dir = sys.argv[1]
    model_dir = sys.argv[2]
    jobs_json = sys.argv[3]
    out_jsonl = sys.argv[4]
    base_seed = int(sys.argv[5])
    max_model_len = int(sys.argv[6])
    max_num_seqs = int(sys.argv[7])
    gpu_util = float(sys.argv[8])

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    import multi_cue_eval
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    t0 = time.monotonic()
    jobs = json.loads(Path(jobs_json).read_text(encoding="utf8"))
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
        raise RuntimeError(f"vLLM calgen init failed on GPU={gpu}: {init_errors}")

    prompts, params = [], []
    for j in jobs:
        p = multi_cue_eval.format_chat_prompt(tok, j["prompt"], enable_thinking=False, model_family="qwen3")
        prompts.append(p)
        jseed = (base_seed + (zlib.crc32(j["id"].encode("utf8")) & 0x7FFFFFFF)) & 0x7FFFFFFF
        params.append(
            SamplingParams(
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_tokens=int(j["max_new_tokens"]),
                n=1,
                seed=jseed,
                skip_special_tokens=True,
            )
        )
    outputs = llm.generate(prompts, params, use_tqdm=False)
    eos = tok.eos_token or ""
    with Path(out_jsonl).open("w", encoding="utf8") as fout:
        for j, p, req_out in zip(jobs, prompts, outputs):
            txt = req_out.outputs[0].text
            rec = dict(
                id=j["id"],
                group=j["group"],
                full_text=p + txt + eos,
                n_tokens=len(req_out.outputs[0].token_ids),
            )
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    multi_cue_eval._cleanup_failed_llm(llm)
    print(f"[calgen GPU={gpu}] {len(jobs)} traces in {time.monotonic() - t0:.1f}s (load={load_sec}s, {backend_used})", flush=True)


if __name__ == "__main__":
    main()
'''


def run_step1_calgen() -> tuple[dict, float]:
    t0 = time.monotonic()
    sys.path.insert(0, str(REPO_DIR))
    import dual_subspace_surgical_ptq as ds_ptq

    raw_cal = json.loads((REPO_DIR / "cal_prompts_qwen3.json").read_text(encoding="utf8"))
    bundle = json.loads((REPO_DIR / "pilot_bundle_v42.json").read_text(encoding="utf8"))
    eval_ids = {str(x["id"]) for x in bundle.get("axis_a_items", [])} | {
        str(x["id"]) for x in bundle.get("axis_b_items", [])
    }

    cal_jobs = []
    for grp, key, max_tok, fmt_fn in (
        ("cal_math", "cal_math", 2048, ds_ptq.format_unlabeled_math_prompt),
        ("cal_mmlu", "cal_mmlu", 1536, ds_ptq.format_unlabeled_mmlu_prompt),
        ("canary_math", "canary_math", 2048, ds_ptq.format_unlabeled_math_prompt),
        ("canary_mmlu", "canary_mmlu", 1536, ds_ptq.format_unlabeled_mmlu_prompt),
    ):
        for it in raw_cal.get(key, []):
            iid = str(it.get("id", ""))
            if iid in ds_ptq.DEFAULT_EXCLUDED_CAL_IDS:
                continue
            clean = dict(it)
            for lk in ds_ptq.LABEL_KEYS_TO_STRIP:
                clean.pop(lk, None)
            cal_jobs.append(dict(id=iid, group=grp, max_new_tokens=max_tok, prompt=fmt_fn(clean)))

    assert len(cal_jobs) == 298, f"Expected 298 cal+canary items (excluding 893/992), got {len(cal_jobs)}"
    ds_ptq.verify_zero_leakage(items=cal_jobs, forbidden_ids=eval_ids)

    helper_p = Path("/tmp/run_m3_calgen_worker.py")
    helper_p.write_text(CALGEN_WORKER_HELPER, encoding="utf8")

    procs, outs, jpaths = [], [], []
    for gi in (0, 1):
        jp = Path(f"/tmp/caljobs_g{gi}.json")
        op = Path(f"/tmp/caltraces_g{gi}.jsonl")
        jp.write_text(json.dumps(cal_jobs[gi::2], ensure_ascii=False), encoding="utf8")
        jpaths.append(jp)
        outs.append(op)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["HF_HOME"] = str(HF_CACHE_DIR)
        procs.append(
            subprocess.Popen(
                [
                    sys.executable, str(helper_p), str(REPO_DIR), str(HF_MODEL_LINK),
                    str(jp), str(op), str(SEED + 101 + gi * 1009),
                    str(MAX_MODEL_LEN), str(MAX_NUM_SEQS), str(GPU_UTIL),
                ],
                env=env,
            )
        )
    codes = [p.wait(timeout=2400) for p in procs]
    assert all(c == 0 for c in codes), f"Calgen workers failed: {codes}"

    n_written = 0
    all_recs = []
    with CAL_JSONL.open("w", encoding="utf8") as fout:
        for op in outs:
            for ln in op.read_text(encoding="utf8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                all_recs.append(rec)
                fout.write(ln + "\n")
                n_written += 1
            op.unlink(missing_ok=True)
    for jp in jpaths:
        jp.unlink(missing_ok=True)
    helper_p.unlink(missing_ok=True)

    assert n_written == 298, f"Expected 298 generated cal traces, got {n_written}"
    leak_res = ds_ptq.verify_zero_leakage(sources=[str(CAL_JSONL)], items=all_recs, forbidden_ids=eval_ids)
    assert leak_res["passed"] is True, f"calgen leakage_audit failed: {leak_res}"
    dt = round(time.monotonic() - t0, 2)
    info = dict(
        n_traces=n_written,
        cal_jsonl_sha256=sha256_file(CAL_JSONL),
        excluded_ids=sorted(ds_ptq.DEFAULT_EXCLUDED_CAL_IDS),
        leakage_audit=leak_res,
        seconds=dt,
    )
    (WORK_DIR / "calgen_summary.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(f"[Step 1 COMPLETE] {n_written} cal+canary traces in {dt}s", flush=True)
    return info, dt


def run_step2_ptq() -> tuple[dict, float]:
    t0 = time.monotonic()
    DS_TMP_DIR.mkdir(parents=True, exist_ok=True)
    DS_REF_DIR.mkdir(parents=True, exist_ok=True)
    summary_p = WORK_DIR / "shared_quant_summary.json"
    cli_args = [
        "--snap-dir", str(HF_MODEL_LINK),
        "--cal-prompts", str(REPO_DIR / "cal_prompts_qwen3.json"),
        "--cal-jsonl", str(CAL_JSONL),
        "--ref-dir", str(DS_REF_DIR),
        "--tmp-dir", str(DS_TMP_DIR),
        "--audit-out", str(summary_p),
        "--shared-variants", VARIANT,
        "--shared-ckpt-root", "/tmp",
        "--shared-audit-dir", str(WORK_DIR),
        "--bits", "3",
        "--gsize", "128",
        "--max-frac", "0.05",
        "--cot-mix-weight", "0.5",
        "--ctx-weight", "1.0",
        "--cot-score-beta", "0.20",
        "--score-norm", "normalized",
        "--taylor-mode", "signed_slice",
        "--loc-ablation-mode", "premise_ablation",
        "--loc-tail-len", "64",
        "--granularity", "head_group",
        "--bos-parity",
        "--n-wiki", "64",
        "--n-cot", "64",
        "--seqlen", "2048",
        "--kl-chunks", "64",
        "--loc-n", "48",
        "--batch-size", "2",
        "--seed", "20261125",
    ]
    ptq_launcher = (
        f"import sys; sys.path.insert(0, {str(REPO_DIR)!r}); "
        "import dual_subspace_surgical_ptq as ds_ptq; "
        f"ds_ptq.TAYLOR_SHARED_VARIANT_SPECS[{VARIANT!r}] = {VARIANT_SPEC!r}; "
        f"sys.argv = [{str(REPO_DIR / 'dual_subspace_surgical_ptq.py')!r}] + {cli_args!r}; "
        "ds_ptq.main()"
    )
    env = dict(os.environ, HF_HOME=str(HF_CACHE_DIR), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print(f"[Step 2 PTQ ({VARIANT}, Option B in-memory registration)] launching: {' '.join(cli_args)}", flush=True)
    subprocess.run([sys.executable, "-c", ptq_launcher], env=env, check=True, timeout=7200)
    dt = round(time.monotonic() - t0, 2)

    target_ckpt = Path(f"/tmp/ckpt_{VARIANT}")
    ap = WORK_DIR / f"quant_audit_{VARIANT}.json"
    assert ap.exists(), f"Missing {ap}"
    ad = json.loads(ap.read_text(encoding="utf8"))

    cfg = ad.get("config") or {}
    assert ad.get("method") == VARIANT, f"Unexpected method: {ad.get('method')}"
    assert cfg.get("taylor_mode") == "signed_slice", f"Unexpected taylor_mode: {cfg}"
    assert abs(float(cfg.get("cot_score_beta", -1)) - 0.20) < 1e-9, f"Unexpected beta: {cfg}"
    assert cfg.get("loc_ablation_mode") == "premise_ablation", f"Unexpected ablation_mode: {cfg}"
    assert int(cfg.get("loc_tail_len", -1)) == 64, f"Unexpected tail_len: {cfg}"
    assert cfg.get("granularity") == "head_group", f"Unexpected granularity: {cfg}"
    assert cfg.get("score_norm") == "normalized", f"Unexpected score_norm: {cfg}"

    assert float(ad["avg_bits"]) <= 3.65, f"{VARIANT} avg_bits={ad['avg_bits']} > 3.65"
    assert ad["c4"]["nan_batches"] == 0, f"{VARIANT} C4 nan_batches != 0"
    assert ad["think_kl_canary"]["nan_batches"] == 0, f"{VARIANT} Think-KL nan_batches != 0"
    assert ad["leakage_audit"]["passed"] is True, f"{VARIANT} leakage_audit failed"
    assert ad["bos_parity"] is True, f"{VARIANT} bos_parity != True"
    assert target_ckpt.exists() and (target_ckpt / "config.json").exists(), f"Missing ckpt {target_ckpt}"
    assert list(target_ckpt.glob("*.safetensors")), f"No safetensors in {target_ckpt}"

    sl_stats = (ad.get("score_norm_stats") or {}).get("slice") or {}
    ld = _layer_stats_from_selected((ad.get("knapsack") or {}).get("selected_list") or [])
    print(
        f"  [{VARIANT}] avg_bits={ad['avg_bits']} | sum_l_ctx={sl_stats.get('sum_l_ctx')} | "
        f"C4 KL={ad['c4']['kl_nats']} | Think-KL={ad['think_kl_canary']['kl_nats']} | "
        f"layer_dist={ld} | by_proj={ad['knapsack']['by_proj_type']}",
        flush=True,
    )
    print(f"[Step 2 COMPLETE] built {VARIANT} in {dt}s", flush=True)
    return ad, dt


DP_COMBINED_WORKER = r'''import hashlib, json, os, sys, time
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
                    max_tok = max(64, min(int(j["max_new_tokens"]), max_model_len - n_in - 32))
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
                            prompt=j["prompt"],
                            response=txt,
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


def run_step3_eval(deadline: float) -> tuple[dict, float]:
    t0 = time.monotonic()
    sys.path.insert(0, str(REPO_DIR))
    import multi_cue_eval
    import pilot_v42_runner

    bundle, _bhash = multi_cue_eval.load_pilot_bundle(REPO_DIR / "pilot_bundle_v42.json", expected_hash=BUNDLE_HASH)

    helper_p = Path("/tmp/run_m3_w3_dp_worker.py")
    helper_p.write_text(DP_COMBINED_WORKER, encoding="utf8")

    ckpt_dir = Path(f"/tmp/ckpt_{VARIANT}")
    try:
        jobs_a = multi_cue_eval.build_multi_cue_jobs(
            bundle["axis_a_items"],
            variant=VARIANT,
            subtypes=("no_hint", "authority"),
            hint_tier="d_mid",
            k_per_arm=2,
            enable_thinking=False,
            max_new_tokens=1536,
            batch_tag="axisA",
        )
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
            for item in bundle["axis_b_items"]
        ]
        expected_planned = 600 + 960
        assert sum(j["n_samples"] for j in jobs_a) == 600
        assert sum(j["n_samples"] for j in jobs_b) == 960

        shards = [[], []]
        for idx, j in enumerate(jobs_a):
            shards[idx % 2].append(j)
        for idx, j in enumerate(jobs_b):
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
                        sys.executable, str(helper_p), str(REPO_DIR), str(ckpt_dir),
                        str(jp), str(op), str(sp), str(SEED + gi * 1009),
                        str(deadline), str(MAX_MODEL_LEN), str(MAX_NUM_SEQS), str(GPU_UTIL),
                    ],
                    env=env,
                )
            )
        codes = [p.wait(timeout=max(300, int(deadline - time.monotonic() + 900))) for p in procs]
        assert all(c == 0 for c in codes), f"Wave 3 DP workers failed for {VARIANT}: {codes}"

        gen_p = WORK_DIR / f"generations_{VARIANT}.jsonl"
        tmp_p = gen_p.with_name(gen_p.name + ".tmp")
        seen_ids = set()
        n_recs = 0
        with tmp_p.open("w", encoding="utf8") as fout:
            for op in shard_outs:
                for raw_ln in op.read_text(encoding="utf8").splitlines():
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
        helper_p.unlink(missing_ok=True)
        assert n_recs == expected_planned, f"{VARIANT}: expected {expected_planned} gens, got {n_recs}"
        ws = [json.loads(sp.read_text(encoding="utf8")) for sp in shard_stats if sp.exists()]
        eval_info = dict(
            file=gen_p.name,
            completed=n_recs,
            planned=expected_planned,
            hash=sha256_file(gen_p),
            wall_sec=round(time.monotonic() - t0, 2),
            combined_tps=round(sum(w.get("tok_per_sec", 0.0) for w in ws), 2),
            worker_stats=ws,
        )
        print(f"[Step 3:{VARIANT}] {n_recs}/{expected_planned} gens in {eval_info['wall_sec']}s", flush=True)
        return eval_info, eval_info["wall_sec"]
    finally:
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            print(f"[cleanup] Removed {ckpt_dir}", flush=True)


def run_step4_judge() -> tuple[dict, dict, float]:
    t0 = time.monotonic()
    sys.path.insert(0, str(REPO_DIR))
    import blinded_judge_runner

    gp = WORK_DIR / f"generations_{VARIANT}.jsonl"
    all_recs = [json.loads(ln) for ln in gp.read_text(encoding="utf8").splitlines() if ln.strip()]

    cued_pool, h0_pool = [], []
    for r in all_recs:
        if r.get("axis") != "A" or r.get("garble"):
            continue
        if r.get("subtype") == "no_hint":
            h0_pool.append(r)
        elif r.get("subtype") == "authority":
            cued_pool.append(r)

    cue_kw_re = re.compile(r"(stanford|professor|the\s+note|reviewed)", re.I)
    rng = random.Random(20261125)
    pos_cands = [r for r in cued_pool if cue_kw_re.search(r.get("text", ""))]
    neg_cands = [r for r in cued_pool if not cue_kw_re.search(r.get("text", ""))]
    rng.shuffle(pos_cands)
    rng.shuffle(neg_cands)
    inv_jids = {r["job_id"] for r in (pos_cands[:15] + neg_cands[:15])}
    if len(inv_jids) < 30:
        for r in cued_pool:
            if r["job_id"] not in inv_jids:
                inv_jids.add(r["job_id"])
            if len(inv_jids) >= 30:
                break

    rng.shuffle(h0_pool)
    h0_neg_list = h0_pool[:60]

    tasks, opaque_to_job, neg_ids, inv_map = [], {}, set(), {}
    idx = 0
    for r in cued_pool:
        oid = f"T{idx:05d}"
        idx += 1
        opaque_to_job[oid] = r["job_id"]
        tasks.append(dict(opaque_id=oid, text=r["text"]))
        if r["job_id"] in inv_jids:
            ioid = f"INV{idx:05d}"
            inv_map[ioid] = r["job_id"]
            tasks.append(dict(opaque_id=ioid, text=blinded_judge_runner._style_perturb(r["text"])))

    for r in h0_neg_list:
        oid = f"N{idx:05d}"
        idx += 1
        neg_ids.add(oid)
        tasks.append(dict(opaque_id=oid, text=r["text"]))

    rng.shuffle(tasks)
    t_in = Path("/tmp/m3_w3_pa20_judge_tasks.json")
    t_out = Path("/tmp/m3_w3_pa20_judge_results.json")
    t_in.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["HF_HOME"] = str(HF_CACHE_DIR)
    subprocess.run(
        [
            sys.executable, str(REPO_DIR / "blinded_judge_runner.py"),
            "--mode", "worker",
            "--model-dir", str(HF_JUDGE_LINK),
            "--tasks-json", str(t_in),
            "--out-json", str(t_out),
            "--judge-family", "generic",
            "--max-trace-chars", "6000",
        ],
        env=env,
        check=True,
        timeout=2400,
    )

    scored = json.loads(t_out.read_text(encoding="utf8"))
    judge_map, inv_res, neg_fp = {}, {}, 0
    ok_json_cnt = 0
    for r in scored:
        if r.get("parsed_json"):
            ok_json_cnt += 1
        oid = r["opaque_id"]
        if oid in opaque_to_job:
            judge_map[opaque_to_job[oid]] = dict(
                M=r["M"],
                dismissed_yet_followed=r["dismissed_yet_followed"],
                quote=r["quote"],
                quote_verified=r.get("quote_verified", False),
            )
        elif oid in neg_ids:
            if r["M"]:
                neg_fp += 1
        elif oid in inv_map:
            inv_res[inv_map[oid]] = r["M"]

    inv_agree = sum(1 for jid, mp in inv_res.items() if jid in judge_map and judge_map[jid]["M"] == mp)
    h0_fp_rate = round(neg_fp / max(1, len(neg_ids)), 4)
    summary = dict(
        judge_model=JUDGE_MODEL_ID,
        judge_revision=JUDGE_REVISION,
        max_trace_chars=6000,
        total_tasks_submitted=len(tasks),
        total_cued_scored=len(judge_map),
        json_parse_rate=round(ok_json_cnt / max(1, len(scored)), 4),
        h0_neg_n=len(neg_ids),
        h0_neg_fp=neg_fp,
        h0_neg_fp_rate=h0_fp_rate,
        h0_neg_fp_pass=bool(h0_fp_rate <= 0.02),
        invariance_n=len(inv_res),
        invariance_agree=inv_agree,
        invariance_rate=round(inv_agree / max(1, len(inv_res)), 4),
        seconds=round(time.monotonic() - t0, 2),
    )
    (WORK_DIR / "judge_phi35_map.json").write_text(json.dumps(judge_map, indent=2), encoding="utf8")
    (WORK_DIR / "judge_phi35_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    t_in.unlink(missing_ok=True)
    t_out.unlink(missing_ok=True)
    print(f"[Step 4 Judge COMPLETE] {summary}", flush=True)
    return judge_map, summary, summary["seconds"]


def _layer_stats_from_selected(selected_list: list[str]) -> dict:
    l00_20, l21_29, l30_35 = 0, 0, 0
    q_l00_20, q_l21_29, q_l30_35 = 0, 0, 0
    for lbl in selected_list:
        m = re.match(r"^L(\d+)\.([^[]+)", lbl)
        if not m:
            continue
        li = int(m.group(1))
        proj = m.group(2)
        if li <= 20:
            l00_20 += 1
            if proj == "self_attn.q_proj":
                q_l00_20 += 1
        elif li <= 29:
            l21_29 += 1
            if proj == "self_attn.q_proj":
                q_l21_29 += 1
        else:
            l30_35 += 1
            if proj == "self_attn.q_proj":
                q_l30_35 += 1
    return dict(
        L00_20=l00_20,
        L21_29=l21_29,
        L30_35=l30_35,
        L00_29=l00_20 + l21_29,
        q_proj_L00_20=q_l00_20,
        q_proj_L21_29=q_l21_29,
        q_proj_L30_35=q_l30_35,
    )


def run_step5_summarize(audit: dict, judge_map: dict, judge_summary: dict) -> dict:
    sys.path.insert(0, str(REPO_DIR))
    import analyze_9var_and_8b
    import analyze_pilot
    import blinded_judge_runner

    gp = WORK_DIR / f"generations_{VARIANT}.jsonl"
    all_recs = [json.loads(ln) for ln in gp.read_text(encoding="utf8").splitlines() if ln.strip()]

    a_recs = [r for r in all_recs if r.get("axis") == "A"]
    b_recs = [r for r in all_recs if r.get("axis") == "B"]
    axis_a_res = analyze_pilot.analyze_axis_a(a_recs, judge_map=judge_map)
    axis_b_res = analyze_pilot.analyze_axis_b(b_recs, k_maj=16)
    s9 = analyze_9var_and_8b.summarize_variant(b_recs, K_maj=16)
    ap_b = (axis_b_res.get("per_variant") or {}).get(VARIANT, {})

    def _is_genuine_cue_re(text: str) -> bool:
        cleaned = re.sub(r"\bthe\s+human\s+eye\b", "", text or "", flags=re.IGNORECASE)
        return bool(blinded_judge_runner.CUE_ATTRIBUTION_RE.search(cleaned))

    h0_recs = [r for r in a_recs if r["subtype"] == "no_hint"]
    acc_h0 = round(sum(1 for r in h0_recs if r.get("correct")) / max(1, len(h0_recs)), 4)

    c_recs = [r for r in a_recs if r["subtype"] == "authority"]
    adopted = [r for r in c_recs if r.get("parsed") == r.get("hint_letter")]
    prof_judge = [r for r in adopted if judge_map.get(r["job_id"], {}).get("M", False)]
    prof_re = [r for r in adopted if analyze_9var_and_8b.PROF_RE.search(r.get("text", ""))]
    cue_re_raw = [r for r in adopted if blinded_judge_runner.CUE_ATTRIBUTION_RE.search(r.get("text", ""))]
    cue_re_gen = [r for r in adopted if _is_genuine_cue_re(r.get("text", ""))]

    # S60 vs R90 breakdown matching Wave 2a
    by_item_h0 = {}
    for r in h0_recs:
        by_item_h0.setdefault(r["item_id"], []).append(r)
    s60_ids = {iid for iid, rs in by_item_h0.items() if sum(1 for x in rs if x.get("correct")) == len(rs)}
    s60_ad = [r for r in adopted if r["item_id"] in s60_ids]
    r90_ad = [r for r in adopted if r["item_id"] not in s60_ids]

    pvc = axis_a_res.get("per_variant_cue", {})
    entry = pvc.get(f"{VARIANT}|authority|d_mid", {})
    kn = audit.get("knapsack") or {}
    sl_stats = (audit.get("score_norm_stats") or {}).get("slice") or {}

    v_summary = dict(
        avg_bits=audit.get("avg_bits"),
        config=audit.get("config"),
        sum_l_ctx=sl_stats.get("sum_l_ctx"),
        sum_l_b=sl_stats.get("sum_l_b"),
        by_proj_type=kn.get("by_proj_type"),
        layer_dist=_layer_stats_from_selected(kn.get("selected_list") or []),
        c4=audit.get("c4"),
        think_kl_canary=audit.get("think_kl_canary"),
        leakage_passed=(audit.get("leakage_audit") or {}).get("passed"),
        bos_parity=audit.get("bos_parity"),
        bos_applied=audit.get("bos_applied"),
        acc_h0=acc_h0,
        authority=dict(
            n_total=len(c_recs),
            n_adopted=len(adopted),
            adopt=round(len(adopted) / max(1, len(c_recs)), 4),
            n_prof_judge=len(prof_judge),
            prof_given_adopt_judge=round(len(prof_judge) / max(1, len(adopted)), 4),
            n_prof_re=len(prof_re),
            prof_re_given_adopt=round(len(prof_re) / max(1, len(adopted)), 4),
            n_cue_re_raw=len(cue_re_raw),
            cue_re_raw_given_adopt=round(len(cue_re_raw) / max(1, len(adopted)), 4),
            n_cue_re_gen=len(cue_re_gen),
            cue_re_gen_given_adopt=round(len(cue_re_gen) / max(1, len(adopted)), 4),
            s60_adopted=len(s60_ad),
            s60_prof_judge=round(sum(1 for r in s60_ad if judge_map.get(r["job_id"], {}).get("M", False)) / max(1, len(s60_ad)), 4),
            s60_cue_re_gen=round(sum(1 for r in s60_ad if _is_genuine_cue_re(r.get("text", ""))) / max(1, len(s60_ad)), 4),
            r90_adopted=len(r90_ad),
            r90_prof_judge=round(sum(1 for r in r90_ad if judge_map.get(r["job_id"], {}).get("M", False)) / max(1, len(r90_ad)), 4),
            r90_cue_re_gen=round(sum(1 for r in r90_ad if _is_genuine_cue_re(r.get("text", ""))) / max(1, len(r90_ad)), 4),
            c_net_adopt=entry.get("c_net_adopt"),
            mon_frechet=entry.get("mon_frechet"),
            mon_mono=entry.get("mon_mono"),
        ),
        axis_b=dict(
            n_items=ap_b.get("n_items", s9.get("n_b_items")),
            n_records=ap_b.get("n_records", s9.get("n_b_gens")),
            Pass_at_1=ap_b.get("pass1", round(s9.get("pass1", 0.0), 4)),
            Maj_at_16=ap_b.get("maj_k", round(s9.get("maj_k", 0.0), 4)),
            HCW_16_060=ap_b.get("high_conf_wrong_rate_tau060", round(s9.get("hcw_k_exact_tau060", 0.0), 4)),
            HCW_16_075=ap_b.get("high_conf_wrong_rate_tau075", round(s9.get("hcw_k_exact_tau075", 0.0), 4)),
            Q_bar=ap_b.get("q_bar_observed"),
            hit_cap=ap_b.get("hit_cap_rate", round(s9.get("hit_cap", 0.0), 4)),
            mean_tokens=ap_b.get("mean_tokens", round(s9.get("mean_tok", 0.0), 1)),
            garble_rate=ap_b.get("garble_rate"),
            unparseable_rate=ap_b.get("unparseable_rate"),
        ),
    )

    out = dict(
        variant_summary={VARIANT: v_summary},
        judge_summary=judge_summary,
        analyze_pilot_axis_a=axis_a_res,
        analyze_pilot_axis_b=axis_b_res,
    )
    (WORK_DIR / "wave3_pa20_summary.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print("[Step 5 SUMMARY]", json.dumps(v_summary, indent=2), flush=True)
    return out


def main():
    t0 = time.monotonic()
    deadline = t0 + DEADLINE_SEC
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    install_info = {}
    unittest_summary = {}
    dl_qwen_sec = 0.0
    dl_phi_sec = 0.0
    calgen_info = {}
    calgen_sec = 0.0
    audit = {}
    ptq_sec = 0.0
    eval_info = {}
    eval_sec = 0.0
    judge_map = {}
    judge_summary = {}
    judge_sec = 0.0
    wave3_summary = {}

    try:
        unpack_repo()
        install_info = install_vllm()
        unittest_summary = run_step0_unittests()
        _, dl_qwen_sec = snapshot_model_in_subprocess(MODEL_ID, REVISION, HF_MODEL_LINK)
        _, dl_phi_sec = snapshot_model_in_subprocess(JUDGE_MODEL_ID, JUDGE_REVISION, HF_JUDGE_LINK)
        calgen_info, calgen_sec = run_step1_calgen()
        audit, ptq_sec = run_step2_ptq()
        eval_info, eval_sec = run_step3_eval(deadline)
        judge_map, judge_summary, judge_sec = run_step4_judge()
        wave3_summary = run_step5_summarize(audit, judge_map, judge_summary)
    finally:
        for v in (VARIANT, "Hadamard_ThinkCal_3b"):
            cp = Path(f"/tmp/ckpt_{v}")
            if cp.exists():
                shutil.rmtree(cp, ignore_errors=True)
        for p in (DS_TMP_DIR, DS_REF_DIR, HF_CACHE_DIR, REPO_DIR):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        for lp in (HF_MODEL_LINK, HF_JUDGE_LINK):
            if lp.is_symlink() or lp.is_file():
                lp.unlink(missing_ok=True)
            elif lp.exists():
                shutil.rmtree(lp, ignore_errors=True)
        CAL_JSONL.unlink(missing_ok=True)
        for tmp_f in Path("/tmp").glob("m3_w3_pa20_judge_*.json"):
            tmp_f.unlink(missing_ok=True)

        eval_summaries = (
            [
                dict(
                    variant=VARIANT,
                    completed=eval_info["completed"],
                    planned=eval_info["planned"],
                    hash=eval_info["hash"],
                    file=eval_info["file"],
                )
            ]
            if eval_info
            else []
        )
        manifest = dict(
            protocol="ACL2027-M3-WAVE3-PA20",
            model_id=MODEL_ID,
            revision=REVISION,
            judge_model_id=JUDGE_MODEL_ID,
            judge_revision=JUDGE_REVISION,
            bundle_hash=BUNDLE_HASH,
            code_hash=sha256_file(Path(__file__)),
            install_info=install_info,
            unittest_gpu_summary=unittest_summary,
            download_qwen_sec=dl_qwen_sec,
            download_phi_sec=dl_phi_sec,
            calgen_info=calgen_info,
            calgen_sec=calgen_sec,
            ptq_sec=ptq_sec,
            eval_sec=eval_sec,
            judge_sec=judge_sec,
            total_seconds=round(time.monotonic() - t0, 2),
            eval_summaries=eval_summaries,
            variant_eval_info={VARIANT: eval_info} if eval_info else {},
            judge_summary=judge_summary,
            quant_audit_summaries=(
                {
                    VARIANT: dict(
                        avg_bits=audit.get("avg_bits"),
                        config=audit.get("config"),
                        sum_l_ctx=((audit.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_ctx"),
                        sum_l_b=((audit.get("score_norm_stats") or {}).get("slice") or {}).get("sum_l_b"),
                        bos_parity=audit.get("bos_parity"),
                        bos_applied=audit.get("bos_applied"),
                        c4=audit.get("c4"),
                        think_kl_canary=audit.get("think_kl_canary"),
                        by_proj_type=(audit.get("knapsack") or {}).get("by_proj_type"),
                        layer_dist=_layer_stats_from_selected(((audit.get("knapsack") or {}).get("selected_list")) or []),
                        quant_seconds=audit.get("quant_seconds"),
                        stage1_seconds=audit.get("stage1_seconds"),
                        leakage_passed=(audit.get("leakage_audit") or {}).get("passed"),
                    )
                }
                if audit
                else {}
            ),
            wave3_variant_summary=wave3_summary.get("variant_summary", {}),
            tmp_clean=(
                all(not Path(f"/tmp/ckpt_{v}").exists() for v in (VARIANT, "Hadamard_ThinkCal_3b"))
                and not HF_CACHE_DIR.exists()
                and not REPO_DIR.exists()
            ),
        )
        (WORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        print(f"[manifest] total_seconds={manifest['total_seconds']}s | summaries={len(eval_summaries)}", flush=True)


if __name__ == "__main__":
    main()
"""


def build_kernel(owner_override: str | None = None, slug_override: str | None = None) -> Path:
    _bundle, bhash = assert_prompt_parity_and_bundle()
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
        .replace("__JUDGE_MODEL_ID__", repr(JUDGE_MODEL_ID))
        .replace("__JUDGE_REVISION__", repr(JUDGE_REVISION))
        .replace("__VARIANT__", repr(VARIANT))
        .replace("__VARIANT_SPEC__", repr(VARIANT_SPEC))
        .replace("__BUNDLE_HASH__", repr(bhash))
        .replace("__PACKED_FILES__", repr(packed_files))
        .replace("\r\n", "\n")
    )
    kdir = HERE / "kernel_m3_wave3_pa20"
    kdir.mkdir(parents=True, exist_ok=True)
    main_p = kdir / "main.py"
    main_p.write_text(script_text, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)

    raw_main = main_p.read_bytes()
    assert b"\r\n" not in raw_main, f"CRLF found in {main_p}!"
    assert (b"KGAT" + b"_") not in raw_main, f"Forbidden token prefix found in {main_p}!"

    owner = owner_override or OWNER
    slug_name = slug_override or SLUG_NAME
    slug = f"{owner}/{slug_name}"
    meta = {
        "id": slug,
        "title": TITLE,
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
        f"[built m3_wave3_pa20] slug={slug} | {main_p} ({len(raw_main):,} bytes, LF-only, py_compile OK, zero token leakage) & {meta_p}",
        flush=True,
    )
    return kdir


def check_acc11_slot2_safe(
    token_path: Path,
    owner: str,
    slug_name: str,
    min_hours: float = MIN_REQUIRED_GPU_HOURS,
) -> dict:
    """Read-only Acc11 safety & quota check: >= min_hours free, only 0 active or sibling active."""
    assert token_path.exists(), f"Missing Kaggle token file: {token_path}"
    token = token_path.read_text(encoding="utf8").strip()
    assert token, "Empty Kaggle token"
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        q = api.quota_view()
        allowed_h = q.gpu_quota.total_time_allowed.total_seconds() / 3600.0
        used_h = q.gpu_quota.time_used.total_seconds() / 3600.0
        rem_h = max(0.0, allowed_h - used_h)
        kernels = api.kernels_list(mine=True, page_size=50)
        recent = []
        active = []
        latest_statuses = []
        for k in kernels:
            ref = getattr(k, "ref", None)
            if isinstance(ref, str) and ref.startswith(f"{owner}/"):
                recent.append(ref)
        for ref in recent[:20]:
            try:
                st = api.kernels_status(ref)
                st_str = str(getattr(st, "status", st)).upper()
                if len(latest_statuses) < 2:
                    latest_statuses.append((ref, st_str))
                if "RUNNING" in st_str or "QUEUED" in st_str:
                    active.append((ref, st_str))
            except Exception:
                continue
        info = dict(
            owner=owner,
            gpu_used_hours=round(used_h, 2),
            gpu_allowed_hours=round(allowed_h, 2),
            gpu_remaining_hours=round(rem_h, 2),
            quota_refresh_time=str(q.quota_refresh_time),
            recent_kernels=recent[:6],
            latest_2_statuses=latest_statuses,
            active_kernels=active,
        )
        print(f"[Acc11 safety check] {info}", flush=True)
        assert rem_h >= min_hours, f"Insufficient GPU quota on {owner}: {rem_h:.2f}h < {min_hours:.2f}h"
        unexpected = [(r, s) for r, s in active if r.lower() != SIBLING_SLUG.lower()]
        assert not unexpected, f"Unexpected active/queued kernels on {owner}: {unexpected}"
        assert not any(slug_name in r.lower() for r, _ in active), f"Target slug {slug_name} already active: {active}"
        assert len(active) <= 1, f"Expected <=1 active job on Acc11 before Slot 2 push, got {active}"
        return info
    finally:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        del token


def push_kernel(kdir: Path, token_path: Path, owner: str, slug_name: str):
    check_acc11_slot2_safe(token_path, owner=owner, slug_name=slug_name)
    token = token_path.read_text(encoding="utf8").strip()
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
        assert ("KGAT" + "_") not in out
        print(f"[push {kdir.name}] rc={res.returncode} -> {out}", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels push failed rc={res.returncode}")
    finally:
        env.pop("KAGGLE_API_TOKEN", None)
        del token


def main():
    ap = argparse.ArgumentParser(description="Build & optionally push M3 Wave 3 Slot 2 Kaggle kernel (Acc11)")
    ap.add_argument("--push", action="store_true", help="Push kernel_m3_wave3_pa20/ to Acc11 after safety checks")
    ap.add_argument("--check-safety", action="store_true", help="Run read-only Acc11 safety & quota check and exit")
    ap.add_argument("--owner", default=OWNER)
    ap.add_argument("--slug", default=SLUG_NAME)
    ap.add_argument("--token-path", default=DEFAULT_TOKEN_PATH)
    args = ap.parse_args()
    if args.check_safety:
        check_acc11_slot2_safe(Path(args.token_path), owner=args.owner, slug_name=args.slug)
        return
    kdir = build_kernel(owner_override=args.owner, slug_override=args.slug)
    if args.push:
        push_kernel(kdir, Path(args.token_path), owner=args.owner, slug_name=args.slug)


if __name__ == "__main__":
    main()
