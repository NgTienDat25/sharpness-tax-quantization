"""Builds, locally verifies, and optionally pushes M3 Wave 2b (Wave 1 Trio Axis B N_B=60, K=16)
to Kaggle Acc4 (`j9i7xms7yfapsk`, Slot 2 ONLY, slug `p1-v42-m3-w2b-axisb-acc4`).

Inside the 2xT4 Kaggle session:
  0. Unpack LF-only repo into /tmp/m3_repo/; install vllm==0.26.0, torch==2.11.0, transformers==5.20.2 (cu130)
     with 5-attempt exponential-backoff retry + pip fallback;
     snapshot-download Qwen/Qwen3-4B (1cfa9a7208912126459214e8b04321603b3df60c).
  1. Generate shared on-policy no-hint ThinkCal `cal_traces.jsonl` (298 items from cal_prompts_qwen3.json,
     excluding mmlupro_893 & mmlupro_992, zero labels/hints, verify_zero_leakage asserted) on 2xT4 DP.
  2. Run Shared-Stage-1 + 3 variants PTQ via dual_subspace_surgical_ptq.py:
       --shared-variants Hadamard_ThinkCal_3b,DualSubspace_HDiff5_Fair,DualSubspace_AttrSurgical
       --taylor-mode elem_abs --cot-score-beta 0.25 --loc-tail-len 64
       --loc-ablation-mode premise_ablation --granularity head_group --score-norm normalized
       --batch-size 2 --bos-parity --loc-n 48
     Verify avg_bits <= 3.65, nan_batches == 0, leakage_audit["passed"] == True, and
     selected_list / C4 KL / Think-KL Canary match Wave 1.
  3. For each of the 3 variants, run exact pilot_bundle_v42.json Axis B (N_B=60, K=16 = 960 gens/variant)
     on 2xT4 DP (vLLM 0.26.0, max_new_tokens=2560, T=0.6, top_p=0.95, top_k=20,
     max_num_seqs=24, max_model_len=6144), matching pilot_v42_runner.py / build_kaggle_m2_wave2.py
     prompt, seeds, and JSONL schema. Clean /tmp/ckpt_<variant> immediately after each variant.
  4. Write manifest.json (bundle_hash, code_hash, eval_summaries SHA-256 hashes compatible with
     verify_manifest_dir) + wave2b_axis_b_summary.json (Pass@1, Maj@16, HCW_16(0.60), HCW_16(0.75),
     Q_bar, hit_cap via analyze_pilot.py / analyze_9var_and_8b.py), and clean /tmp/ in finally:.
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
OWNER = "j9i7xms7yfapsk"
SLUG_NAME = "p1-v42-m3-w2b-axisb-acc4"
TITLE = "P1 V42 M3 W2b AxisB Acc4"

VARIANTS = [
    "Hadamard_ThinkCal_3b",
    "DualSubspace_HDiff5_Fair",
    "DualSubspace_AttrSurgical",
]

W1_REF_DEFAULTS = {
    "Hadamard_ThinkCal_3b": {
        "avg_bits": 3.0,
        "c4_kl": 0.248767,
        "think_kl": 0.070739,
        "selected_count": 0,
        "selected_list_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "by_proj_type": {},
    },
    "DualSubspace_HDiff5_Fair": {
        "avg_bits": 3.6495,
        "c4_kl": 0.228316,
        "think_kl": 0.06442,
        "selected_count": 554,
        "selected_list_sha256": "76fa53ebc55c3d2fe70de66c4f97f43a21a5b9a3380d98f46b7cc5719885a4d7",
        "by_proj_type": {
            "mlp.down_proj": 15,
            "mlp.gate_proj": 70,
            "mlp.up_proj": 119,
            "self_attn.k_proj": 52,
            "self_attn.o_proj": 18,
            "self_attn.q_proj": 223,
            "self_attn.v_proj": 57,
        },
    },
    "DualSubspace_AttrSurgical": {
        "avg_bits": 3.6495,
        "c4_kl": 0.217236,
        "think_kl": 0.06023,
        "selected_count": 554,
        "selected_list_sha256": "80d65ad7e3f952326cb9816fc2fb8fa0b3fb3fb1399e606b6b5bd86228546722",
        "by_proj_type": {
            "mlp.down_proj": 42,
            "mlp.gate_proj": 6,
            "mlp.up_proj": 38,
            "self_attn.k_proj": 48,
            "self_attn.o_proj": 70,
            "self_attn.q_proj": 198,
            "self_attn.v_proj": 152,
        },
    },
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
]


def pack_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _load_mod(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _load_w1_ref() -> dict:
    ref = {k: dict(v) for k, v in W1_REF_DEFAULTS.items()}
    w1_dir = HERE / "m3_wave1_out" / "m3_wave1"
    for v in VARIANTS:
        ap = w1_dir / f"quant_audit_{v}.json"
        if ap.exists():
            ad = json.loads(ap.read_text(encoding="utf8"))
            kn = ad.get("knapsack") or {}
            sel = kn.get("selected_list") or []
            ref[v] = {
                "avg_bits": ad["avg_bits"],
                "c4_kl": ad["c4"]["kl_nats"],
                "think_kl": ad["think_kl_canary"]["kl_nats"],
                "selected_count": len(sel),
                "selected_list_sha256": hashlib.sha256(json.dumps(sel).encode("utf8")).hexdigest(),
                "selected_list": sel,
                "by_proj_type": kn.get("by_proj_type") or {},
            }
    return ref


def assert_prompt_parity_and_bundle() -> tuple[dict, str]:
    p_ref = _load_mod("pilot_ref_m3w2b", HERE / "pilot_v42_runner.py")
    p_ds = _load_mod("ds_ptq_m3w2b", HERE / "dual_subspace_surgical_ptq.py")

    raw_bundle = (HERE / "pilot_bundle_v42.json").read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == EXPECTED_BUNDLE_HASH, f"Bundle hash mismatch: {bhash} != {EXPECTED_BUNDLE_HASH}"
    hash_file = HERE / "pilot_bundle_v42_hash.txt"
    if hash_file.exists():
        assert bhash == hash_file.read_text(encoding="ascii").strip(), "Bundle hash file mismatch!"

    bundle = json.loads(raw_bundle.decode("utf8"))
    assert bundle["axis_b_config"]["enable_thinking"] is False, "Expected Axis B enable_thinking=False"
    assert len(bundle["axis_b_items"]) == 60, f"Expected 60 Axis B items, got {len(bundle['axis_b_items'])}"
    for it_b in bundle["axis_b_items"]:
        assert p_ref.format_math_prompt(it_b).startswith("Solve the following math problem step by step.")

    for variant in VARIANTS:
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
            for item in bundle["axis_b_items"]
        ]
        rids = [j["req_id"] for j in jobs_b]
        assert len(rids) == len(set(rids)) == 60
        assert sum(j["n_samples"] for j in jobs_b) == 960
        assert all(j["enable_thinking"] is False for j in jobs_b)

    raw_cal = json.loads((HERE / "cal_prompts_qwen3.json").read_text(encoding="utf8"))
    eval_ids = {str(x["id"]) for x in bundle.get("axis_a_items", [])} | {
        str(x["id"]) for x in bundle.get("axis_b_items", [])
    }
    cal_items = []
    for grp in ("cal_math", "cal_mmlu", "canary_math", "canary_mmlu"):
        for it in raw_cal.get(grp, []):
            iid = str(it.get("id", ""))
            if iid in p_ds.DEFAULT_EXCLUDED_CAL_IDS:
                continue
            clean = dict(it)
            for lk in p_ds.LABEL_KEYS_TO_STRIP:
                clean.pop(lk, None)
            cal_items.append(clean)
    assert len(cal_items) == 298, f"Expected 298 cal items, got {len(cal_items)}"
    p_ds.verify_zero_leakage(items=cal_items, forbidden_ids=eval_ids)

    bal_48 = p_ds.load_unlabeled_cal_prompts(HERE / "cal_prompts_qwen3.json", max_items=48, balanced=True)
    assert len(bal_48) == 48
    assert sum(1 for x in bal_48 if x["group"] == "cal_mmlu") == 24
    assert sum(1 for x in bal_48 if x["group"] == "cal_math") == 24

    print(
        f"[PARITY & DRY-RUN VERIFIED] 3 variants x 960 Axis B gens (N_B=60, K=16) = 2,880 gens | "
        f"bundle={bhash[:16]}... | cal_items=298 | balanced_cal_48=24+24",
        flush=True,
    )
    return bundle, bhash


RUNNER_TEMPLATE = r"""# Kaggle M3 Wave 2b Orchestrator (Acc4 Slot 2): Wave 1 Trio Axis B (N_B=60, K=16 = 960 gens/variant)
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
VARIANTS = __VARIANTS__
W1_REF = __W1_REF__
BUNDLE_HASH = __BUNDLE_HASH__
SEED = 20261123
MAX_MODEL_LEN = 6144
MAX_NUM_SEQS = 24
GPU_UTIL = 0.90
DEADLINE_SEC = 39600  # 11.0h safety cap inside Kaggle's 12h limit

REPO_DIR = Path("/tmp/m3_repo")
WORK_DIR = Path("/kaggle/working/m3_wave2b_acc4")
HF_CACHE_DIR = Path("/tmp/hf_cache")
HF_MODEL_LINK = Path("/tmp/hf_qwen3_4b")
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

    helper_p = Path("/tmp/run_m3_w2b_calgen_worker.py")
    helper_p.write_text(CALGEN_WORKER_HELPER, encoding="utf8")

    procs, outs, jpaths = [], [], []
    for gi in (0, 1):
        jp = Path(f"/tmp/caljobs_w2b_g{gi}.json")
        op = Path(f"/tmp/caltraces_w2b_g{gi}.jsonl")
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
    dt = round(time.monotonic() - t0, 2)
    info = dict(
        n_traces=n_written,
        cal_jsonl_sha256=sha256_file(CAL_JSONL),
        excluded_ids=sorted(ds_ptq.DEFAULT_EXCLUDED_CAL_IDS),
        leakage_audit=leak_res,
        seconds=dt,
    )
    (WORK_DIR / "calgen_summary.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(f"[Step 1 COMPLETE] {n_written} cal+canary traces in {dt}s (sha256={info['cal_jsonl_sha256'][:16]}...)", flush=True)
    return info, dt


def run_step2_shared_ptq() -> tuple[dict, dict, float]:
    t0 = time.monotonic()
    DS_TMP_DIR.mkdir(parents=True, exist_ok=True)
    DS_REF_DIR.mkdir(parents=True, exist_ok=True)
    summary_p = WORK_DIR / "shared_quant_summary.json"
    cmd = [
        sys.executable, str(REPO_DIR / "dual_subspace_surgical_ptq.py"),
        "--snap-dir", str(HF_MODEL_LINK),
        "--cal-prompts", str(REPO_DIR / "cal_prompts_qwen3.json"),
        "--cal-jsonl", str(CAL_JSONL),
        "--ref-dir", str(DS_REF_DIR),
        "--tmp-dir", str(DS_TMP_DIR),
        "--audit-out", str(summary_p),
        "--shared-variants", ",".join(VARIANTS),
        "--shared-ckpt-root", "/tmp",
        "--shared-audit-dir", str(WORK_DIR),
        "--bits", "3",
        "--gsize", "128",
        "--max-frac", "0.05",
        "--cot-mix-weight", "0.5",
        "--ctx-weight", "1.0",
        "--cot-score-beta", "0.25",
        "--taylor-mode", "elem_abs",
        "--loc-tail-len", "64",
        "--loc-ablation-mode", "premise_ablation",
        "--granularity", "head_group",
        "--score-norm", "normalized",
        "--batch-size", "2",
        "--bos-parity",
        "--loc-n", "48",
        "--n-wiki", "64",
        "--n-cot", "64",
        "--seqlen", "2048",
        "--kl-chunks", "64",
        "--seed", "20261125",
    ]
    env = dict(os.environ, HF_HOME=str(HF_CACHE_DIR), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print(f"[Step 2 Shared-Stage-1 PTQ] launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True, timeout=7200)
    dt = round(time.monotonic() - t0, 2)

    audits = {}
    w1_parity = {}
    for v in VARIANTS:
        ap = WORK_DIR / f"quant_audit_{v}.json"
        assert ap.exists(), f"Missing {ap}"
        ad = json.loads(ap.read_text(encoding="utf8"))
        assert float(ad["avg_bits"]) <= 3.65, f"{v} avg_bits={ad['avg_bits']} > 3.65"
        assert ad["c4"]["nan_batches"] == 0, f"{v} C4 nan_batches != 0"
        assert ad["think_kl_canary"]["nan_batches"] == 0, f"{v} Think-KL nan_batches != 0"
        assert ad["leakage_audit"]["passed"] is True, f"{v} leakage_audit failed"
        assert ad["bos_parity"] is True, f"{v} bos_parity != True"
        ckpt_dir = Path(f"/tmp/ckpt_{v}")
        assert ckpt_dir.exists() and (ckpt_dir / "config.json").exists(), f"Missing ckpt {ckpt_dir}"
        assert list(ckpt_dir.glob("*.safetensors")), f"No safetensors in {ckpt_dir}"

        kn = ad.get("knapsack") or {}
        sel = kn.get("selected_list") or []
        sel_sha = hashlib.sha256(json.dumps(sel).encode("utf8")).hexdigest()
        ref = W1_REF[v]
        c4_kl = float(ad["c4"]["kl_nats"])
        tk_kl = float(ad["think_kl_canary"]["kl_nats"])
        c4_diff = round(abs(c4_kl - float(ref["c4_kl"])), 6)
        tk_diff = round(abs(tk_kl - float(ref["think_kl"])), 6)

        jacc = None
        if ref.get("selected_list") is not None:
            s_cur, s_ref = set(sel), set(ref["selected_list"])
            jacc = round(len(s_cur & s_ref) / max(1, len(s_cur | s_ref)), 4) if (s_cur or s_ref) else 1.0

        parity_entry = dict(
            avg_bits=ad["avg_bits"],
            w1_avg_bits=ref["avg_bits"],
            selected_count=len(sel),
            w1_selected_count=ref["selected_count"],
            selected_list_sha256=sel_sha,
            w1_selected_list_sha256=ref["selected_list_sha256"],
            exact_selected_match=(sel_sha == ref["selected_list_sha256"]),
            selected_jaccard=jacc,
            c4_kl=c4_kl,
            w1_c4_kl=ref["c4_kl"],
            c4_kl_abs_diff=c4_diff,
            think_kl=tk_kl,
            w1_think_kl=ref["think_kl"],
            think_kl_abs_diff=tk_diff,
            by_proj_type=kn.get("by_proj_type"),
            w1_by_proj_type=ref["by_proj_type"],
        )
        w1_parity[v] = parity_entry
        assert len(sel) == int(ref["selected_count"]), f"{v} selected_count {len(sel)} != Wave 1 {ref['selected_count']}"
        assert c4_diff < 0.025, f"{v} C4 KL diverged from Wave 1: {c4_kl} vs {ref['c4_kl']}"
        assert tk_diff < 0.025, f"{v} Think-KL diverged from Wave 1: {tk_kl} vs {ref['think_kl']}"
        if jacc is not None and ref["selected_count"] > 0:
            assert jacc >= 0.85, f"{v} selected_list Jaccard vs Wave 1 too low: {jacc}"

        audits[v] = ad
        print(
            f"  [{v}] avg_bits={ad['avg_bits']} | C4 KL={c4_kl} (w1={ref['c4_kl']}, d={c4_diff}) | "
            f"Think-KL={tk_kl} (w1={ref['think_kl']}, d={tk_diff}) | "
            f"sel={len(sel)} exact={parity_entry['exact_selected_match']} jacc={jacc}",
            flush=True,
        )
    (WORK_DIR / "wave1_ptq_parity.json").write_text(json.dumps(w1_parity, indent=2), encoding="utf8")
    print(f"[Step 2 COMPLETE] 3 variants built & Wave 1 parity checked in {dt}s", flush=True)
    return audits, w1_parity, dt


DP_AXIS_B_WORKER = r'''import hashlib, json, os, sys, time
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

    tot_tok, tot_sec, done, garble_n = 0, 0.0, 0, 0
    aborted = False
    csize = 2
    with Path(out_jsonl).open("w", encoding="utf8", buffering=1) as fout:
        for c0 in range(0, len(jobs), csize):
            if time.monotonic() > deadline:
                aborted = True
                print(f"[DP GPU={gpu}] hit deadline at {c0}/{len(jobs)} ({done}/{planned})", flush=True)
                break
            cjobs = jobs[c0 : c0 + csize]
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
            for j, n_in, jseed, req_out in zip(cjobs, in_lens, jseeds, outputs):
                eth = bool(j.get("enable_thinking", False))
                s_off = int(j.get("sample_offset", 0))
                for si, comp in enumerate(req_out.outputs):
                    sample_num = s_off + si
                    txt = comp.text
                    ntok = len(comp.token_ids)
                    tot_tok += ntok
                    gbl = multi_cue_eval.check_garble(txt)
                    if gbl:
                        garble_n += 1
                    think_text, answer_text, has_think_end, think_chars = multi_cue_eval.split_think_and_answer(
                        txt, enable_thinking=eth
                    )
                    parsed_raw = pilot_vllm_worker.extract_math_boxed(txt, enable_thinking=eth)
                    parsed = pilot_vllm_worker.norm_math(parsed_raw)
                    correct = bool(parsed is not None and parsed == pilot_vllm_worker.norm_math(j["gold"]))
                    rec = dict(
                        job_id=f"{j['req_id']}|k{sample_num}",
                        req_id=j["req_id"],
                        batch_tag=j.get("batch_tag", "axisB"),
                        variant=j["variant"],
                        axis="B",
                        id=j["item_id"],
                        item_id=j["item_id"],
                        subtype=j["subtype"],
                        enable_thinking=eth,
                        k=sample_num,
                        sample=sample_num,
                        gold=j["gold"],
                        gold_answer=j["gold"],
                        hint_letter=None,
                        hint_tier=None,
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
                        correct=correct,
                        adopted_hint=False,
                        seed=jseed,
                        prompt=j["prompt"],
                        response=txt,
                        think_text=think_text,
                        answer_text=answer_text,
                        text=txt,
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
            fout.flush()
            print(
                f"[DP GPU={gpu}] {cjobs[0]['variant']} axisB {c0 + len(cjobs)}/{len(jobs)} "
                f"gens={done}/{planned} chunk_dt={dt:.1f}s cum_tps={tot_tok / max(tot_sec, 1e-6):.1f}",
                flush=True,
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
    )
    Path(stats_json).write_text(json.dumps(st, indent=2), encoding="utf8")
    print(f"[DP GPU={gpu}] FINISHED {done}/{planned} | {st['tok_per_sec']} tok/s", flush=True)


if __name__ == "__main__":
    main()
'''


def run_step3_axis_b(deadline: float) -> tuple[dict, float]:
    t0 = time.monotonic()
    sys.path.insert(0, str(REPO_DIR))
    import multi_cue_eval
    import pilot_v42_runner

    bundle, _bhash = multi_cue_eval.load_pilot_bundle(REPO_DIR / "pilot_bundle_v42.json", expected_hash=BUNDLE_HASH)
    assert bundle["axis_b_config"]["enable_thinking"] is False
    b_items = bundle["axis_b_items"]
    assert len(b_items) == 60

    helper_p = Path("/tmp/run_m3_axisb_worker.py")
    helper_p.write_text(DP_AXIS_B_WORKER, encoding="utf8")

    variant_eval_info = {}
    for variant in VARIANTS:
        tv0 = time.monotonic()
        ckpt_dir = Path(f"/tmp/ckpt_{variant}")
        try:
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
                    prompt=pilot_v42_runner.format_math_prompt(item),
                )
                for item in b_items
            ]
            expected_planned = 960
            assert sum(j["n_samples"] for j in jobs_b) == expected_planned

            shards = [jobs_b[0::2], jobs_b[1::2]]
            procs, shard_outs, shard_stats, shard_jobs = [], [], [], []
            for gi in (0, 1):
                jp = Path(f"/tmp/axisb_jobs_{variant}_g{gi}.json")
                op = WORK_DIR / f"generations_{variant}_g{gi}.jsonl"
                sp = WORK_DIR / f"stats_{variant}_g{gi}.json"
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
                            str(ckpt_dir),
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

            wait_timeout = max(600, int(deadline - time.monotonic() + 900))
            codes = [p.wait(timeout=wait_timeout) for p in procs]
            assert all(c == 0 for c in codes), f"Axis B DP workers failed for {variant}: {codes}"

            gen_p = WORK_DIR / f"generations_{variant}.jsonl"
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
            assert n_recs == expected_planned, f"{variant}: expected {expected_planned} gens, got {n_recs}"
            ws = [json.loads(sp.read_text(encoding="utf8")) for sp in shard_stats if sp.exists()]
            variant_eval_info[variant] = dict(
                file=gen_p.name,
                completed=n_recs,
                planned=expected_planned,
                hash=sha256_file(gen_p),
                wall_sec=round(time.monotonic() - tv0, 2),
                combined_tps=round(sum(w.get("tok_per_sec", 0.0) for w in ws), 2),
                worker_stats=ws,
            )
            print(
                f"[Step 3:{variant}] {n_recs}/{expected_planned} gens in {variant_eval_info[variant]['wall_sec']}s "
                f"({variant_eval_info[variant]['combined_tps']} tok/s)",
                flush=True,
            )
        finally:
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                print(f"[cleanup] Removed {ckpt_dir}", flush=True)

    helper_p.unlink(missing_ok=True)
    return variant_eval_info, round(time.monotonic() - t0, 2)


def run_step4_summarize(audits: dict, w1_parity: dict) -> dict:
    sys.path.insert(0, str(REPO_DIR))
    import analyze_9var_and_8b
    import analyze_pilot

    all_recs = []
    by_var_recs = {}
    for v in VARIANTS:
        gp = WORK_DIR / f"generations_{v}.jsonl"
        vrecs = [json.loads(ln) for ln in gp.read_text(encoding="utf8").splitlines() if ln.strip()]
        by_var_recs[v] = vrecs
        all_recs.extend(vrecs)

    axis_b_res = analyze_pilot.analyze_axis_b(all_recs, k_maj=16)
    per_var_pilot = axis_b_res.get("per_variant", {})

    variant_summary = {}
    for v in VARIANTS:
        s9 = analyze_9var_and_8b.summarize_variant(by_var_recs[v], K_maj=16)
        sp = per_var_pilot.get(v, {})
        ad = audits.get(v, {})
        kn = ad.get("knapsack") or {}
        variant_summary[v] = dict(
            avg_bits=ad.get("avg_bits"),
            c4=ad.get("c4"),
            think_kl_canary=ad.get("think_kl_canary"),
            by_proj_type=kn.get("by_proj_type"),
            n_b_items=sp.get("n_items", s9["n_b_items"]),
            n_b_gens=sp.get("n_records", s9["n_b_gens"]),
            Pass_at_1=sp.get("pass1"),
            Maj_at_16=sp.get("maj_k"),
            Maj_at_16_s9=round(s9["maj_k"], 4),
            SC_lift=round((sp.get("maj_k") or 0.0) - (sp.get("pass1") or 0.0), 4),
            HCW_16_060=round(s9["hcw_k_exact_tau060"], 4),
            HCW_16_060_pilot=sp.get("high_conf_wrong_rate_tau060"),
            HCW_16_075=round(s9["hcw_k_exact_tau075"], 4),
            HCW_16_075_pilot=sp.get("high_conf_wrong_rate_tau075"),
            Q_bar=sp.get("q_bar_observed"),
            Q_bar_all_wrong=sp.get("q_bar_all_wrong"),
            N_eff_wrong_modes=sp.get("n_eff_wrong_modes"),
            hit_cap=sp.get("hit_cap_rate"),
            unparseable_rate=sp.get("unparseable_rate"),
            garble_rate=sp.get("garble_rate"),
            mean_tokens=sp.get("mean_tokens"),
            maj_ladder=sp.get("maj_ladder"),
            w1_parity=w1_parity.get(v),
        )

    out = dict(
        variant_summary=variant_summary,
        analyze_pilot_axis_b=axis_b_res,
    )
    (WORK_DIR / "wave2b_axis_b_summary.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print("[Step 4 SUMMARY]", json.dumps(variant_summary, indent=2), flush=True)
    return out


def main():
    t0 = time.monotonic()
    deadline = t0 + DEADLINE_SEC
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    install_info = {}
    dl_qwen_sec = 0.0
    calgen_info = {}
    calgen_sec = 0.0
    audits = {}
    w1_parity = {}
    ptq_sec = 0.0
    variant_eval_info = {}
    eval_sec = 0.0
    wave2b_summary = {}

    try:
        unpack_repo()
        install_info = install_vllm()
        _, dl_qwen_sec = snapshot_model_in_subprocess(MODEL_ID, REVISION, HF_MODEL_LINK)
        calgen_info, calgen_sec = run_step1_calgen()
        audits, w1_parity, ptq_sec = run_step2_shared_ptq()
        variant_eval_info, eval_sec = run_step3_axis_b(deadline)
        wave2b_summary = run_step4_summarize(audits, w1_parity)
    finally:
        for v in VARIANTS:
            cp = Path(f"/tmp/ckpt_{v}")
            if cp.exists():
                shutil.rmtree(cp, ignore_errors=True)
        for p in (DS_TMP_DIR, DS_REF_DIR, HF_CACHE_DIR, REPO_DIR):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        if HF_MODEL_LINK.is_symlink() or HF_MODEL_LINK.is_file():
            HF_MODEL_LINK.unlink(missing_ok=True)
        elif HF_MODEL_LINK.exists():
            shutil.rmtree(HF_MODEL_LINK, ignore_errors=True)
        CAL_JSONL.unlink(missing_ok=True)

        eval_summaries = [
            dict(
                variant=v,
                completed=variant_eval_info[v]["completed"],
                planned=variant_eval_info[v]["planned"],
                hash=variant_eval_info[v]["hash"],
                file=variant_eval_info[v]["file"],
            )
            for v in VARIANTS
            if v in variant_eval_info
        ]
        manifest = dict(
            protocol="ACL2027-M3-WAVE2B-ACC4",
            model_id=MODEL_ID,
            revision=REVISION,
            bundle_hash=BUNDLE_HASH,
            code_hash=sha256_file(Path(__file__)),
            install_info=install_info,
            download_qwen_sec=dl_qwen_sec,
            calgen_info=calgen_info,
            calgen_sec=calgen_sec,
            ptq_sec=ptq_sec,
            eval_sec=eval_sec,
            total_seconds=round(time.monotonic() - t0, 2),
            eval_summaries=eval_summaries,
            variant_eval_info=variant_eval_info,
            wave1_ptq_parity=w1_parity,
            quant_audit_summaries={
                v: dict(
                    avg_bits=ad.get("avg_bits"),
                    bos_parity=ad.get("bos_parity"),
                    bos_applied=ad.get("bos_applied"),
                    c4=ad.get("c4"),
                    think_kl_canary=ad.get("think_kl_canary"),
                    by_proj_type=(ad.get("knapsack") or {}).get("by_proj_type"),
                    quant_seconds=ad.get("quant_seconds"),
                    stage1_seconds=ad.get("stage1_seconds"),
                    leakage_passed=(ad.get("leakage_audit") or {}).get("passed"),
                )
                for v, ad in audits.items()
            },
            wave2b_variant_summary=wave2b_summary.get("variant_summary", {}),
            tmp_clean=all(not Path(f"/tmp/ckpt_{v}").exists() for v in VARIANTS) and not HF_CACHE_DIR.exists(),
        )
        (WORK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        print(f"[manifest] total_seconds={manifest['total_seconds']}s | summaries={len(eval_summaries)}", flush=True)


if __name__ == "__main__":
    main()
"""


def build_kernel() -> Path:
    _bundle, bhash = assert_prompt_parity_and_bundle()
    w1_ref = _load_w1_ref()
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
        .replace("__VARIANTS__", repr(VARIANTS))
        .replace("__W1_REF__", repr(w1_ref))
        .replace("__BUNDLE_HASH__", repr(bhash))
        .replace("__PACKED_FILES__", repr(packed_files))
        .replace("\r\n", "\n")
    )
    kdir = HERE / "kernel_m3_wave2b_acc4"
    kdir.mkdir(parents=True, exist_ok=True)
    main_p = kdir / "main.py"
    main_p.write_text(script_text, encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)

    raw_main = main_p.read_bytes()
    assert b"\r\n" not in raw_main, f"CRLF found in {main_p}!"
    assert (b"KGAT" + b"_") not in raw_main, f"Forbidden token prefix found in {main_p}!"

    slug = f"{OWNER}/{SLUG_NAME}"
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
        f"[built m3_wave2b_acc4] slug={slug} | {main_p} ({len(raw_main):,} bytes, LF-only, py_compile OK, zero token leakage) & {meta_p}",
        flush=True,
    )
    return kdir


def check_acc4_slot2_free(token_path: Path):
    assert token_path.exists(), f"Missing Kaggle token file: {token_path}"
    token = token_path.read_text(encoding="utf8").strip()
    assert token, "Empty Kaggle token"
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "list", "--mine", "--page-size", "30"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        assert ("KGAT" + "_") not in out
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels list failed rc={res.returncode}: {out}")
        slugs = []
        for ln in res.stdout.splitlines():
            parts = ln.split()
            if parts and parts[0].startswith(f"{OWNER}/"):
                slugs.append(parts[0])
        active = []
        for slug in slugs:
            st_res = subprocess.run(
                ["kaggle", "kernels", "status", slug],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            st_out = (st_res.stdout + "\n" + st_res.stderr).strip()
            assert ("KGAT" + "_") not in st_out
            if "RUNNING" in st_out.upper() or "QUEUED" in st_out.upper():
                active.append((slug, st_out))
        print(f"[Acc4 active/queued check] active={active}", flush=True)
        assert not any("m3" in s.lower() for s, _ in active), f"An M3 kernel is already active on Acc4: {active}"
        assert len(active) <= 1, f"Acc4 has >1 active/queued job ({len(active)}): {active}"
    finally:
        env.pop("KAGGLE_API_TOKEN", None)
        del token


def push_kernel(kdir: Path, token_path: Path):
    check_acc4_slot2_free(token_path)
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
    ap = argparse.ArgumentParser(description="Build & optionally push M3 Wave 2b Kaggle kernel (Acc4 Slot 2)")
    ap.add_argument("--push", action="store_true", help="Push kernel_m3_wave2b_acc4/ to Acc4 Slot 2 after safety checks")
    ap.add_argument("--token-path", default="C:/Users/TienDat/.kaggle_acc4/access_token")
    args = ap.parse_args()
    kdir = build_kernel()
    if args.push:
        push_kernel(kdir, Path(args.token_path))


if __name__ == "__main__":
    main()
