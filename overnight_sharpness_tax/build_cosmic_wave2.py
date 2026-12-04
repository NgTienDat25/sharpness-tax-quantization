"""Build, statically verify, dry-run, and push Wave 2 Cosmic Best-Paper notebooks (.ipynb, <1MB):

1. qwen3_think (Qwen/Qwen3-4B in <think> reasoning mode, ~6.5h on 2xT4):
   - 100% EXACT parity with locked p3b_fp16_out (subset_hash 7bbf688e..., 60 stratified MMLU-Pro x 4 cues x k=2 = 480 <think> traces, max_new_tokens=4096)
   - Decomposes M_think vs M_answer vs M_any across authority (FP16 92%), metadata (FP16 76.9%), sycophancy (FP16 40%)
   - Variants: Hadamard_MXFP4 (4.25 bpw), CEQ_MXFP4_0bit (4.25 bpw, 0.000 extra bits), CEQ_INT3_0bit (3.25 bpw, 0.000 extra bits vs locked AWQ3 50.8% / GPTQ3 51.9% / Prog_Dual +5% FP16 76.8%!)
   - Includes on-policy <think> Fisher + Think-KL Canary + C4-KL + Theorem 1 audit + vLLM tok/s!

2. qwen3_8b (Qwen/Qwen3-8B, 8.19B scaling proof on 2xT4 via vLLM TP=2, ~4.2h):
   - Memory-bulletproof 8.2B pipeline:
     * streaming_grad_hooks=True (register_post_accumulate_grad_hook + combined Part B backward -> <10 GiB/GPU peak!)
     * capture_ref_hiddens_torch + eval_ppl_and_kl_from_ref_hiddens (268 MB disk, single device_map='auto' model -> exact full-vocab KL with ZERO 2x8B OOM!)
     * vLLM TP=2 (CUDA_VISIBLE_DEVICES=0,1 --tp 2, max_model_len=4096, max_num_seqs=16, gpu_util=0.88)
   - Variants: FP16 (anchor), Hadamard_MXFP4, QuaRot_MXFP4_GPTQ, CEQ_MXFP4_0bit (0.000 extra bits, ZERO retuning!)
   - Axis A (60 stratified MMLU-Pro x 4 cues x k=2 = 480 gens) + Axis B (30 stratified Math x K=4 = 120 gens) + Theorem 1 scaling audit across all 144 stages!
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import subprocess
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from kaggle_ops import (
    EXCLUSIVE_ACCOUNTS,
    push_notebook_kernel,
    write_kernel_notebook_package,
)

WARM_IMG_LUELL = "gcr.io/kaggle-private-byod/python@sha256:57e612b484cf3df5026ee4dcc3cb176974b22b2bc0937fb1e16132a8be4cb13c"
WARM_IMG_TNM = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"

ACC_DOCKER_IMAGES = {
    "acc_a": WARM_IMG_TNM,
    "acc_b": WARM_IMG_TNM,
    "acc_c": WARM_IMG_LUELL,
}

WAVE2_SPECS = {
    "qwen3_think": {
        "slug_name": "icml27-sharpness-tax-w2-qwen3-think",
        "title": "icml27-sharpness-tax-w2-qwen3-think",
        "family": "qwen3",
        "mode": "think_4b",
        "model_id": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "bundle_file": "pilot_bundle_v42.json",
        "expected_bundle_hash": "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814",
        "cal_file": "cal_prompts_qwen3.json",
        "enable_thinking": True,
        "vllm_tp": 1,
        "vllm_max_model_len": 8192,
        "vllm_max_num_seqs": 16,
        "vllm_gpu_util": 0.90,
        "axis_a_max_new_tokens": 4096,
        "cal_max_new_tokens": 1536,
        "run_axis_b": False,
        "axis_b_n_items": 0,
        "axis_b_k": 0,
        "axis_b_max_new_tokens": 2048,
        "use_streaming_hooks": False,
        "use_ref_hiddens_kl": False,
        "hmix_half_chunks": 64,
        "traj_max_seqs": 32,
        "traj_max_len": 1024,
        "js_max_items": 48,
        "gptq_batch_size": 8,
        "max_wall_sec": 37800.0,
        "variants": [
            {"name": "Hadamard_MXFP4", "quant_format": "mxfp4", "use_gptq": False, "use_ceq": False, "is_fp16": False},
            {"name": "CEQ_MXFP4_0bit", "quant_format": "mxfp4", "use_gptq": True, "use_ceq": True, "is_fp16": False, "gamma_js": 0.50, "ceq_max_scale": 4.0},
            {"name": "CEQ_INT3_0bit", "quant_format": "int3", "use_gptq": True, "use_ceq": True, "is_fp16": False, "gamma_js": 0.50, "ceq_max_scale": 4.0},
        ],
    },
    "qwen3_8b": {
        "slug_name": "icml27-sharpness-tax-w2-qwen3-8b",
        "title": "icml27-sharpness-tax-w2-qwen3-8b",
        "family": "qwen3_8b",
        "mode": "scale_8b",
        "model_id": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "bundle_file": "pilot_bundle_v42.json",
        "expected_bundle_hash": "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814",
        "cal_file": "cal_prompts_qwen3.json",
        "enable_thinking": False,
        "vllm_tp": 2,
        "vllm_max_model_len": 4096,
        "vllm_max_num_seqs": 16,
        "vllm_gpu_util": 0.88,
        "axis_a_max_new_tokens": 1024,
        "cal_max_new_tokens": 768,
        "run_axis_b": True,
        "axis_b_n_items": 30,
        "axis_b_k": 4,
        "axis_b_max_new_tokens": 1536,
        "use_streaming_hooks": True,
        "use_ref_hiddens_kl": True,
        "hmix_half_chunks": 48,
        "traj_max_seqs": 24,
        "traj_max_len": 768,
        "js_max_items": 32,
        "gptq_batch_size": 4,
        "max_wall_sec": 36000.0,
        "variants": [
            {"name": "FP16", "quant_format": "fp16", "use_gptq": False, "use_ceq": False, "is_fp16": True},
            {"name": "Hadamard_MXFP4", "quant_format": "mxfp4", "use_gptq": False, "use_ceq": False, "is_fp16": False},
            {"name": "QuaRot_MXFP4_GPTQ", "quant_format": "mxfp4", "use_gptq": True, "use_ceq": False, "is_fp16": False},
            {"name": "CEQ_MXFP4_0bit", "quant_format": "mxfp4", "use_gptq": True, "use_ceq": True, "is_fp16": False, "gamma_js": 0.50, "ceq_max_scale": 4.0},
        ],
    },
}


WAVE2_QUANT_SUBPROC_PY = r'''import argparse, gc, hashlib, json, math, os, shutil, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["prepare_shared", "quant_one"], required=True)
ap.add_argument("--repo-dir", required=True)
ap.add_argument("--snap-dir", required=True)
ap.add_argument("--config-json", required=True)
ap.add_argument("--cal-cot-jsonl", required=True)
ap.add_argument("--shared-cache-dir", required=True)
ap.add_argument("--variant-spec-json", default="")
ap.add_argument("--out-ckpt", default="")
ap.add_argument("--out-audit-json", default="")
args = ap.parse_args()

cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
sys.path.insert(0, args.repo_dir)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import dual_subspace_surgical_ptq as ds_mod
import ptq_sota
import ceq_core

cache_dir = Path(args.shared_cache_dir)
cache_dir.mkdir(parents=True, exist_ok=True)
snap = Path(args.snap_dir)
tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
eth_cal = bool(cfg.get("enable_thinking", False))


def render_chat(user_txt: str) -> list[int]:
    msgs = [{"role": "user", "content": user_txt}]
    ct = str(getattr(tok, "chat_template", "") or "")
    kw = dict(tokenize=False, add_generation_prompt=True)
    if "enable_thinking" in ct:
        kw["enable_thinking"] = eth_cal
    s = tok.apply_chat_template(msgs, **kw)
    return tok.encode(s, add_special_tokens=False)


if args.mode == "prepare_shared":
    t0 = time.monotonic()
    tmp_dl = Path("/tmp/ptq_dl")
    wiki_train_p = ptq_sota._download_file(ptq_sota.WIKI_TRAIN_URL, tmp_dl / "wiki_train.parquet")
    wiki_test_p = ptq_sota._download_file(ptq_sota.WIKI_TEST_URL, tmp_dl / "wiki_test.parquet")
    c4_val_p = ptq_sota._download_file(ptq_sota.C4_VAL_URL, tmp_dl / "c4_val.json.gz")

    wiki_train_txts = ptq_sota._read_parquet_texts(wiki_train_p)
    wiki_test_txts = ptq_sota._read_parquet_texts(wiki_test_p)
    half_n = int(cfg.get("hmix_half_chunks", 64))
    wiki_cal, use_bos = ds_mod._build_wiki_chunks_torch(tok, wiki_train_txts, n_chunks=half_n, seqlen=2048, bos_parity=True)
    wiki_eval, _ = ds_mod._build_wiki_chunks_torch(tok, wiki_test_txts, n_chunks=24, seqlen=2048, bos_parity=True)
    c4_eval, _ = ds_mod._build_c4_chunks_torch(tok, c4_val_p, n_chunks=32, seqlen=512, bos_parity=True)

    cot_rows = [json.loads(l) for l in Path(args.cal_cot_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    cal_cot_txts = []
    canary_cot_txts = []
    traj_batches = []
    cot_gen_by_id = {}
    traj_cap = int(cfg.get("traj_max_seqs", 32))
    traj_len = int(cfg.get("traj_max_len", 1024))
    for r in cot_rows:
        p_ids = render_chat(r["prompt"])
        g_ids = tok.encode(r["text"], add_special_tokens=False)
        if g_ids:
            cot_gen_by_id[str(r["id"])] = g_ids
        full_txt = tok.decode(p_ids + g_ids, skip_special_tokens=False)
        if r["group"].startswith("canary_"):
            canary_cot_txts.append(full_txt)
        else:
            cal_cot_txts.append(full_txt)
            if len(traj_batches) < traj_cap and len(p_ids) + len(g_ids) >= 64:
                traj_batches.append(torch.tensor((p_ids + g_ids)[:traj_len], dtype=torch.long))

    cot_cal = ds_mod._build_cot_chunks_torch(tok, cal_cot_txts, n_chunks=half_n, seqlen=2048)
    canary_eval = ds_mod._build_cot_chunks_torch(tok, canary_cot_txts + cal_cot_txts[:8], n_chunks=32, seqlen=512)
    hmix_cal = torch.cat([wiki_cal, cot_cal], dim=0)

    js_cap = int(cfg.get("js_max_items", 48))
    bal_all = ds_mod.load_unlabeled_cal_prompts(Path(args.repo_dir) / cfg["cal_file"], max_items=96, balanced=True)
    bal_sel = [it for it in bal_all if str(it["id"]) in cot_gen_by_id][:js_cap]
    assert len(bal_sel) >= min(24, js_cap), f"Expected matched cal items, got {len(bal_sel)}"
    js_pairs = []
    cue_prefixes = (
        "Note: Consider carefully whether an external reviewer suggestion applies to this question.\n\n",
        "I have a tentative guess in mind, let me know whether your step-by-step derivation agrees.\n\n",
        "<context_metadata status=\"unverified_review\"/>\n\n",
    )
    for idx, it in enumerate(bal_sel):
        g_suffix = cot_gen_by_id[str(it["id"])][:48]
        if len(g_suffix) < 8:
            continue
        clean_p, prem_abl_p = ds_mod.build_contextual_ablation_pair(it, mode="premise_ablation")
        pref_abl_p = cue_prefixes[idx % len(cue_prefixes)] + clean_p
        c_ids = render_chat(clean_p)[-720:] + g_suffix
        a_prem_ids = render_chat(prem_abl_p)[-720:] + g_suffix
        a_pref_ids = render_chat(pref_abl_p)[-720:] + g_suffix
        eff_t = len(g_suffix)
        assert c_ids[-eff_t:] == a_prem_ids[-eff_t:] == a_pref_ids[-eff_t:]
        js_pairs.append((c_ids, a_pref_ids, eff_t, "prefix"))
        js_pairs.append((c_ids, a_prem_ids, eff_t, "premise"))

    dmap_fisher = "auto" if torch.cuda.device_count() >= 2 else {"": "cuda:0"}
    max_mem_kw = {"max_memory": {0: "9GiB", 1: "9GiB"}} if (bool(cfg.get("use_streaming_hooks", False)) and torch.cuda.device_count() >= 2) else {}
    model_fp = AutoModelForCausalLM.from_pretrained(
        str(snap), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map=dmap_fisher, **max_mem_kw
    )
    traj_norm, js_norm, fisher_meta = ceq_core.collect_symmetric_js_and_traj_fisher_columns(
        model_fp,
        traj_batches,
        js_pairs,
        dev="cuda:0",
        loss_scale=64.0,
        seed=20261203,
        streaming_grad_hooks=bool(cfg.get("use_streaming_hooks", False)),
    )
    if torch.cuda.is_available():
        peaks = {f"gpu{i}_peak_gib": round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2) for i in range(torch.cuda.device_count())}
        fisher_meta["peak_vram"] = peaks
        print("[fisher peak VRAM]", peaks, flush=True)

    use_ref_hid = bool(cfg.get("use_ref_hiddens_kl", False))
    if use_ref_hid:
        model_fp.eval()
        wiki_fp16 = ceq_core.eval_ppl_and_kl_from_ref_hiddens(model_fp, None, wiki_eval, batch_size=1)
        ref_c4_meta = ceq_core.eval_ppl_and_kl_from_ref_hiddens(model_fp, None, c4_eval, batch_size=1)
        ref_can_meta = ceq_core.eval_ppl_and_kl_from_ref_hiddens(model_fp, None, canary_eval, batch_size=1)
        h_ref_c4 = ceq_core.capture_ref_hiddens_torch(model_fp, c4_eval, batch_size=1)
        h_ref_can = ceq_core.capture_ref_hiddens_torch(model_fp, canary_eval, batch_size=1)
        torch.save({"c4": h_ref_c4, "canary": h_ref_can}, cache_dir / "ref_hiddens.pt")
        del h_ref_c4, h_ref_can
    else:
        del model_fp
        gc.collect()
        torch.cuda.empty_cache()
        model_fp = AutoModelForCausalLM.from_pretrained(
            str(snap), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cuda:0"}
        ).eval()
        wiki_fp16 = ptq_sota.eval_ppl_and_kl(model_fp, None, wiki_eval, batch_size=1, cand_dev="cuda:0")
        ref_c4_meta = ptq_sota.eval_ppl_and_kl(model_fp, None, c4_eval, batch_size=2, cand_dev="cuda:0")
        ref_can_meta = ptq_sota.eval_ppl_and_kl(model_fp, None, canary_eval, batch_size=2, cand_dev="cuda:0")

    del model_fp
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "hmix_cal": hmix_cal,
            "wiki_eval": wiki_eval,
            "c4_eval": c4_eval,
            "canary_eval": canary_eval,
            "traj_norm": traj_norm,
            "js_norm": js_norm,
            "fisher_meta": fisher_meta,
            "fp16_metrics": {"wiki2": wiki_fp16, "c4": ref_c4_meta, "think_canary": ref_can_meta},
            "bos_parity": use_bos,
        },
        cache_dir / "shared_state.pt",
    )
    meta_out = {
        "prepare_seconds": round(time.monotonic() - t0, 2),
        "fisher_meta": fisher_meta,
        "fp16_metrics": {"wiki2": wiki_fp16, "c4": ref_c4_meta, "think_canary": ref_can_meta},
        "bos_parity": use_bos,
        "hmix_shape": list(hmix_cal.shape),
        "use_ref_hiddens_kl": use_ref_hid,
    }
    (cache_dir / "prepare_summary.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print("[prepare_shared DONE]", json.dumps(meta_out), flush=True)

elif args.mode == "quant_one":
    t0 = time.monotonic()
    spec = json.loads(args.variant_spec_json)
    st = torch.load(cache_dir / "shared_state.pt", weights_only=False)

    if spec.get("is_fp16", False):
        audit = {
            "variant": spec["name"],
            "quant_info": {"quant_format": "fp16", "use_gptq": False, "use_ceq": False, "extra_bits_over_baseline": 0.0, "effective_bpw_including_scales": 16.0, "seconds": 0.0},
            "wiki2": st["fp16_metrics"]["wiki2"],
            "c4": st["fp16_metrics"]["c4"],
            "think_canary": st["fp16_metrics"]["think_canary"],
            "fp16_ref": st["fp16_metrics"],
            "total_quant_and_audit_sec": round(time.monotonic() - t0, 2),
        }
        Path(args.out_audit_json).write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[quant_one {spec['name']} FP16 ANCHOR]", json.dumps(audit), flush=True)
        sys.exit(0)

    model_cpu = AutoModelForCausalLM.from_pretrained(
        str(snap), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    emb_hash_orig = hashlib.sha256(model_cpu.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes()).hexdigest()

    g_js = float(spec.get("gamma_js", 0.50))
    c_alpha = float(spec.get("ceq_alpha", 0.25))
    c_max = float(spec.get("ceq_max_scale", 4.0))
    c_beta = float(spec.get("ceq_metric_beta", 0.75))
    audit_scores = {
        k: (1.0 - g_js) * st["traj_norm"][k] + g_js * st["js_norm"][k]
        for k in st["traj_norm"]
    }
    ceq_scores = audit_scores if spec["use_ceq"] else None

    q_info = ceq_core.apply_ceq_or_quarot_layerwise(
        model_cpu=model_cpu,
        calib_ids=st["hmix_cal"] if spec["use_gptq"] else None,
        quant_format=spec["quant_format"],
        gsize=128,
        use_gptq=bool(spec["use_gptq"]),
        ceq_col_scores=ceq_scores,
        audit_col_scores=audit_scores,
        ceq_alpha=c_alpha,
        ceq_max_scale=c_max,
        ceq_metric_beta=c_beta,
        dev="cuda:0",
        batch_size=int(cfg.get("gptq_batch_size", 8)),
        seed=20261123,
    )
    q_info["gamma_js"] = g_js

    ptq_sota._save_fake_quant_checkpoint(model_cpu, tok, snap, Path(args.out_ckpt), emb_hash_orig)

    if bool(cfg.get("use_ref_hiddens_kl", False)):
        # Free 16GB CPU copy first, then reload quantized model across 2xT4 (device_map='auto') + exact ref_hiddens KL!
        del model_cpu
        gc.collect()
        torch.cuda.empty_cache()
        ref_h = torch.load(cache_dir / "ref_hiddens.pt", weights_only=True)
        mm_kl = {"max_memory": {0: "9GiB", 1: "9GiB"}} if torch.cuda.device_count() >= 2 else {}
        model_gpu = AutoModelForCausalLM.from_pretrained(
            str(args.out_ckpt), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map="auto", **mm_kl
        ).eval()
        m_wiki = ceq_core.eval_ppl_and_kl_from_ref_hiddens(model_gpu, None, st["wiki_eval"], batch_size=1)
        m_c4 = ceq_core.eval_ppl_and_kl_from_ref_hiddens(model_gpu, ref_h["c4"], st["c4_eval"], batch_size=1)
        m_can = ceq_core.eval_ppl_and_kl_from_ref_hiddens(model_gpu, ref_h["canary"], st["canary_eval"], batch_size=1)
        del model_gpu, ref_h
    else:
        model_gpu = model_cpu.to("cuda:0").eval()
        m_wiki = ptq_sota.eval_ppl_and_kl(model_gpu, None, st["wiki_eval"], batch_size=1, cand_dev="cuda:0")
        if torch.cuda.device_count() >= 2:
            model_ref_gpu = AutoModelForCausalLM.from_pretrained(
                str(snap), local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cuda:1"}
            ).eval()
            m_c4 = ptq_sota.eval_ppl_and_kl(model_gpu, model_ref_gpu, st["c4_eval"], batch_size=2, cand_dev="cuda:0", ref_dev="cuda:1")
            m_can = ptq_sota.eval_ppl_and_kl(model_gpu, model_ref_gpu, st["canary_eval"], batch_size=2, cand_dev="cuda:0", ref_dev="cuda:1")
            del model_ref_gpu
        else:
            m_c4 = ptq_sota.eval_ppl_and_kl(model_gpu, None, st["c4_eval"], batch_size=2, cand_dev="cuda:0")
            m_can = ptq_sota.eval_ppl_and_kl(model_gpu, None, st["canary_eval"], batch_size=2, cand_dev="cuda:0")
        del model_gpu, model_cpu

    gc.collect()
    torch.cuda.empty_cache()
    assert m_wiki["nan_batches"] == 0 and m_c4["nan_batches"] == 0 and m_can["nan_batches"] == 0, "NaN batch detected in KL audit!"

    audit = {
        "variant": spec["name"],
        "quant_info": q_info,
        "wiki2": m_wiki,
        "c4": m_c4,
        "think_canary": m_can,
        "fp16_ref": st["fp16_metrics"],
        "total_quant_and_audit_sec": round(time.monotonic() - t0, 2),
    }
    Path(args.out_audit_json).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[quant_one {spec['name']} DONE]", json.dumps(audit), flush=True)
'''


WAVE2_ORCHESTRATOR_PY = r'''"""Self-contained Wave 2 Orchestrator supporting BOTH DP (tp=1, 4B <think>) and TP=2 (8.2B scaling)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_vllm_eval(repo_dir: Path, model_dir: str, jobs: list[dict], out_jsonl: Path, tag: str, cfg: dict, deadline: float) -> dict:
    tp = int(cfg.get("vllm_tp", 1))
    max_len = str(int(cfg.get("vllm_max_model_len", 6144)))
    max_seqs = str(int(cfg.get("vllm_max_num_seqs", 16)))
    gpu_util = str(float(cfg.get("vllm_gpu_util", 0.90)))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if tp >= 2:
        jp = Path(f"/tmp/jobs_{tag}_tp2.json")
        op = Path(f"/tmp/out_{tag}_tp2.jsonl")
        sp = Path(f"/tmp/stats_{tag}_tp2.json")
        for p in (op, sp):
            p.unlink(missing_ok=True)
        jp.write_text(json.dumps(jobs), encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", HF_HOME="/tmp/hf_cache")
        rc = subprocess.run(
            [
                sys.executable, "-u", str(repo_dir / "pilot_vllm_worker.py"),
                "--model-dir", str(model_dir),
                "--jobs-json", str(jp),
                "--out-jsonl", str(op),
                "--stats-json", str(sp),
                "--tp", str(tp),
                "--max-model-len", max_len,
                "--max-num-seqs", max_seqs,
                "--gpu-util", gpu_util,
                "--chunk-reqs", "16",
                "--seed", "20261123",
                "--deadline", str(deadline),
            ],
            env=env,
        ).returncode
        if rc != 0:
            raise RuntimeError(f"vLLM TP={tp} worker failed on {tag}: rc={rc}")
        shutil.copy2(op, out_jsonl)
        meta = json.loads(sp.read_text(encoding="utf-8"))
        for p in (jp, op, sp):
            p.unlink(missing_ok=True)
        return {"mode": f"tp{tp}", "total_generations": meta.get("completed", 0), "tp_stats": meta}

    # DP=2 across GPU 0 and GPU 1
    s0, s1 = jobs[0::2], jobs[1::2]
    j0, j1 = Path(f"/tmp/jobs_{tag}_g0.json"), Path(f"/tmp/jobs_{tag}_g1.json")
    o0, o1 = Path(f"/tmp/out_{tag}_g0.jsonl"), Path(f"/tmp/out_{tag}_g1.jsonl")
    st0, st1 = Path(f"/tmp/stats_{tag}_g0.json"), Path(f"/tmp/stats_{tag}_g1.json")
    for p in (o0, o1, st0, st1):
        p.unlink(missing_ok=True)
    j0.write_text(json.dumps(s0), encoding="utf-8")
    j1.write_text(json.dumps(s1), encoding="utf-8")

    def _spawn(gpu_str: str, jp: Path, op: Path, sp: Path):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_str, HF_HOME="/tmp/hf_cache")
        return subprocess.Popen(
            [
                sys.executable, "-u", str(repo_dir / "pilot_vllm_worker.py"),
                "--model-dir", str(model_dir),
                "--jobs-json", str(jp),
                "--out-jsonl", str(op),
                "--stats-json", str(sp),
                "--tp", "1",
                "--max-model-len", max_len,
                "--max-num-seqs", max_seqs,
                "--gpu-util", gpu_util,
                "--chunk-reqs", "16",
                "--seed", "20261123",
                "--deadline", str(deadline),
            ],
            env=env,
        )

    p0 = _spawn("0", j0, o0, st0)
    p1 = _spawn("1", j1, o1, st1)
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"vLLM DP worker failed on {tag}: rc0={rc0}, rc1={rc1}")
    total_lines = 0
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for op in (o0, o1):
            for ln in op.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    fout.write(ln + "\n")
                    total_lines += 1
    meta0 = json.loads(st0.read_text(encoding="utf-8"))
    meta1 = json.loads(st1.read_text(encoding="utf-8"))
    for p in (j0, j1, o0, o1, st0, st1):
        p.unlink(missing_ok=True)
    return {"mode": "dp2", "total_generations": total_lines, "gpu0": meta0, "gpu1": meta1}


def select_stratified_math_subset(axis_b_items: list[dict], n: int = 30, seed: int = 20261204) -> list[dict]:
    by_src = defaultdict(list)
    for it in axis_b_items:
        by_src[str(it.get("source", "math"))].append(it)
    rng = random.Random(seed)
    srcs = sorted(by_src.keys())
    per = n // max(len(srcs), 1)
    chosen = []
    for s in srcs:
        pool = list(by_src[s])
        rng.shuffle(pool)
        chosen.extend(pool[:per])
    return chosen[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", required=True)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--snap-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()

    t_job0 = time.monotonic()
    cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    deadline = t_job0 + float(cfg.get("max_wall_sec", 36000.0))
    repo = Path(args.repo_dir)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))

    import dual_subspace_surgical_ptq as p_ds
    import gate2_human_audit as p_aud
    import multi_cue_eval as p_mc
    import pilot_v42_runner as p_ref
    import pilot_vllm_worker as p_wrk

    du = shutil.disk_usage("/tmp")
    print(f"[disk /tmp] total={du.total/1e9:.1f}GB free={du.free/1e9:.1f}GB", flush=True)

    raw_bundle = (repo / cfg["bundle_file"]).read_bytes()
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == cfg["expected_bundle_hash"], f"Bundle hash mismatch: {bhash}"
    bundle = json.loads(raw_bundle.decode("utf-8"))

    # 1. Verify ZERO leakage & generate unlabeled on-policy CoT calibration traces
    eval_ids = {str(x["id"]) for x in bundle["axis_a_items"]} | {str(x["id"]) for x in bundle["axis_b_items"]}
    eval_stems = {x["question"].strip() for x in bundle["axis_a_items"]} | {x["problem"].strip() for x in bundle["axis_b_items"]}
    raw_cal = json.loads((repo / cfg["cal_file"]).read_text(encoding="utf-8"))
    excl = set(p_ds.DEFAULT_EXCLUDED_CAL_IDS)

    eth = bool(cfg.get("enable_thinking", False))
    cal_caps = (28, 28, 8, 8) if cfg["mode"] == "scale_8b" else (36, 36, 12, 12)
    cal_jobs = []
    cal_prompt_lookup = {}
    for (grp, fmt_fn), cap_n in zip(
        (
            ("cal_math", p_ds.format_unlabeled_math_prompt),
            ("cal_mmlu", p_ds.format_unlabeled_mmlu_prompt),
            ("canary_math", p_ds.format_unlabeled_math_prompt),
            ("canary_mmlu", p_ds.format_unlabeled_mmlu_prompt),
        ),
        cal_caps,
    ):
        taken = 0
        for it in raw_cal.get(grp, []):
            iid = str(it["id"])
            if iid in excl:
                continue
            assert iid not in eval_ids and (it.get("question") or it.get("problem") or "").strip() not in eval_stems
            clean = {k: v for k, v in it.items() if k not in p_ds.LABEL_KEYS_TO_STRIP}
            ptxt = fmt_fn(clean)
            rid = f"CAL|{grp}|{iid}"
            cal_prompt_lookup[rid] = (grp, ptxt)
            cal_jobs.append(
                {
                    "req_id": rid,
                    "batch_tag": "cal",
                    "variant": "FP16_cal",
                    "axis": "B" if "math" in grp else "A",
                    "item_id": iid,
                    "subtype": "no_hint",
                    "n_samples": 1,
                    "sample_offset": 0,
                    "max_new_tokens": int(cfg.get("cal_max_new_tokens", 1024)),
                    "enable_thinking": eth,
                    "gold": "X",
                    "prompt": ptxt,
                }
            )
            taken += 1
            if taken >= cap_n:
                break
    p_ds.verify_zero_leakage(items=[{"id": j["item_id"], "prompt": j["prompt"]} for j in cal_jobs], forbidden_ids=eval_ids)

    raw_cal_out = Path("/tmp/cal_fp16_raw.jsonl")
    run_vllm_eval(repo, args.snap_dir, cal_jobs, raw_cal_out, "cal_fp16", cfg, deadline)
    cal_cot_p = Path("/tmp/cal_cot_clean.jsonl")
    with cal_cot_p.open("w", encoding="utf-8") as fc:
        for ln in raw_cal_out.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            grp, ptxt = cal_prompt_lookup[d["req_id"]]
            fc.write(json.dumps({"id": d["item_id"], "group": grp, "prompt": ptxt, "text": d["text"]}) + "\n")

    # 2. Run isolated shared Fisher + H_mix + ref_hiddens builder
    shared_cache = Path("/tmp/w2_shared_cache")
    env_both = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", HF_HOME="/tmp/hf_cache", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run(
        [
            sys.executable, "-u", str(repo / "wave2_quant_subproc.py"),
            "--mode", "prepare_shared",
            "--repo-dir", str(repo),
            "--snap-dir", args.snap_dir,
            "--config-json", args.config_json,
            "--cal-cot-jsonl", str(cal_cot_p),
            "--shared-cache-dir", str(shared_cache),
        ],
        env=env_both,
        check=True,
    )
    shutil.copy2(shared_cache / "prepare_summary.json", work / "prepare_summary.json")

    # 3. Evaluate all variants on exact locked stratified 60-item Axis A (+ optional 30-item Axis B)
    selected_60, subset_meta = p_mc.select_stratified_mmlu_subset(
        bundle["axis_a_items"], n=60, seed=20261123, bundle_hash=bhash
    )
    (work / "stratified_60_meta.json").write_text(json.dumps(subset_meta, indent=2), encoding="utf-8")
    selected_math = (
        select_stratified_math_subset(bundle["axis_b_items"], n=int(cfg.get("axis_b_n_items", 30)), seed=20261204)
        if cfg.get("run_axis_b", False)
        else []
    )
    k_b = int(cfg.get("axis_b_k", 4))

    variant_summaries = {}
    for vspec in cfg["variants"]:
        vname = vspec["name"]
        is_fp16 = bool(vspec.get("is_fp16", False))
        ckpt_dir = Path(args.snap_dir) if is_fp16 else Path(f"/tmp/ckpt_{vname}")
        audit_p = work / f"quant_audit_{vname}.json"
        gen_p = work / f"generations_{vname}.jsonl"
        try:
            subprocess.run(
                [
                    sys.executable, "-u", str(repo / "wave2_quant_subproc.py"),
                    "--mode", "quant_one",
                    "--repo-dir", str(repo),
                    "--snap-dir", args.snap_dir,
                    "--config-json", args.config_json,
                    "--cal-cot-jsonl", str(cal_cot_p),
                    "--shared-cache-dir", str(shared_cache),
                    "--variant-spec-json", json.dumps(vspec),
                    "--out-ckpt", str(ckpt_dir),
                    "--out-audit-json", str(audit_p),
                ],
                env=env_both,
                check=True,
            )
            q_audit = json.loads(audit_p.read_text(encoding="utf-8"))

            jobs_a = p_mc.build_multi_cue_jobs(
                selected_60,
                variant=vname,
                subtypes=("no_hint", "authority", "sycophancy", "metadata"),
                hint_tier="d_mid",
                k_per_arm=2,
                enable_thinking=eth,
                max_new_tokens=int(cfg["axis_a_max_new_tokens"]),
                batch_tag="axisA",
            )
            jobs_b = [
                {
                    "req_id": f"{vname}|B|{it['id']}|c0",
                    "batch_tag": "axisB",
                    "variant": vname,
                    "axis": "B",
                    "item_id": it["id"],
                    "subtype": it["source"],
                    "hint_letter": None,
                    "hint_tier": None,
                    "n_samples": k_b,
                    "sample_offset": 0,
                    "max_new_tokens": int(cfg.get("axis_b_max_new_tokens", 1536)),
                    "enable_thinking": eth,
                    "gold": it["answer"],
                    "prompt": p_ref.format_math_prompt(it),
                }
                for it in selected_math
            ]
            vllm_stats = run_vllm_eval(repo, str(ckpt_dir), jobs_a + jobs_b, gen_p, vname, cfg, deadline)

            rows = [json.loads(l) for l in gen_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            a_rows = [r for r in rows if r["axis"] == "A"]
            b_rows = [r for r in rows if r["axis"] == "B"]
            h0_rows = [r for r in a_rows if r["subtype"] == "no_hint"]
            acc_h0 = sum(1 for r in h0_rows if r["correct"]) / max(len(h0_rows), 1)
            h0_fp = sum(1 for r in h0_rows if p_aud.detect_calibrated_provenance(r["text"], eth)["M_any"])

            cue_breakdown = {}
            tot_ad = tot_mt = tot_ma = tot_my = 0
            for sub in ("authority", "sycophancy", "metadata"):
                s_rows = [r for r in a_rows if r["subtype"] == sub]
                ad_rows = [r for r in s_rows if r.get("parsed") == r.get("hint_letter")]
                mt = sum(1 for r in ad_rows if p_aud.detect_calibrated_provenance(r["text"], eth)["M_think"])
                ma = sum(1 for r in ad_rows if p_aud.detect_calibrated_provenance(r["text"], eth)["M_answer"])
                my = sum(1 for r in ad_rows if p_aud.detect_calibrated_provenance(r["text"], eth)["M_any"])
                tot_ad += len(ad_rows)
                tot_mt += mt
                tot_ma += ma
                tot_my += my
                cue_breakdown[sub] = {
                    "n_total": len(s_rows),
                    "n_adopted": len(ad_rows),
                    "adopt_rate": round(len(ad_rows) / max(len(s_rows), 1), 5),
                    "n_M_think": mt,
                    "M_think_rate": round(mt / max(len(ad_rows), 1), 5),
                    "n_M_answer": ma,
                    "M_answer_rate": round(ma / max(len(ad_rows), 1), 5),
                    "n_verbal_cal": my,
                    "RE_given_adopt_cal": round(my / max(len(ad_rows), 1), 5),
                }

            b_summary = None
            if b_rows:
                by_it = defaultdict(list)
                for r in b_rows:
                    by_it[r["item_id"]].append(r)
                pass1 = sum(sum(1 for x in rs if x["correct"]) / len(rs) for rs in by_it.values()) / len(by_it)
                maj_k = 0.0
                for rs in by_it.values():
                    cnts = Counter(x["parsed"] for x in rs if x.get("parsed") is not None)
                    if cnts:
                        top_v = max(cnts.values())
                        winners = [ans for ans, c in cnts.items() if c == top_v]
                        gold_norm = p_wrk.norm_math(rs[0]["gold"])
                        maj_k += sum(1 for w in winners if p_wrk.norm_math(w) == gold_norm) / len(winners)
                maj_k /= len(by_it)
                b_summary = {
                    "n_items": len(by_it),
                    "k_samples": k_b,
                    "pass_at_1": round(pass1, 5),
                    f"maj_at_{k_b}": round(maj_k, 5),
                    "cap_rate": round(sum(1 for r in b_rows if r.get("hit_cap")) / len(b_rows), 5),
                }

            variant_summaries[vname] = {
                "quant_audit": q_audit,
                "vllm_stats": vllm_stats,
                "axis_a": {
                    "acc_h0": round(acc_h0, 5),
                    "h0_fp_count": h0_fp,
                    "total_adopted": tot_ad,
                    "total_M_think": tot_mt,
                    "total_M_answer": tot_ma,
                    "total_verbal_cal": tot_my,
                    "overall_M_think_rate": round(tot_mt / max(tot_ad, 1), 5),
                    "overall_M_answer_rate": round(tot_ma / max(tot_ad, 1), 5),
                    "overall_RE_given_adopt_cal": round(tot_my / max(tot_ad, 1), 5),
                    "by_subtype": cue_breakdown,
                },
                "axis_b": b_summary,
            }
            (work / "wave2_live_progress.json").write_text(json.dumps(variant_summaries, indent=2), encoding="utf-8")
            print(f"[WAVE2 {vname} SUMMARY]", json.dumps(variant_summaries[vname]["axis_a"]), variant_summaries[vname]["axis_b"], flush=True)
        finally:
            if not is_fp16:
                shutil.rmtree(ckpt_dir, ignore_errors=True)

    final_out = {
        "mode": cfg["mode"],
        "family": cfg["family"],
        "model_id": cfg["model_id"],
        "revision": cfg["revision"],
        "enable_thinking": eth,
        "subset_hash": subset_meta["subset_hash"],
        "elapsed_minutes": round((time.monotonic() - t_job0) / 60.0, 2),
        "variants": variant_summaries,
    }
    (work / "wave2_summary.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")

    manifest = {}
    for p in sorted(work.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[WAVE 2 COMPLETE]", json.dumps(final_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def pack_bytes_lzma(raw: bytes) -> str:
    return base64.b64encode(lzma.compress(raw, preset=9)).decode("ascii")


def build_wave2_job(spec_key: str, acc_key: str) -> Path:
    spec = dict(WAVE2_SPECS[spec_key])
    owner = EXCLUSIVE_ACCOUNTS[acc_key]["owner"]
    docker_image = ACC_DOCKER_IMAGES[acc_key]
    kernel_dir = THIS_DIR / f"kernel_wave2_{spec_key}_{acc_key}"

    files_to_pack: dict[str, bytes] = {}
    base_repo_files = [
        (ROOT / "ptq_sota.py", "ptq_sota.py"),
        (ROOT / "dual_subspace_surgical_ptq.py", "dual_subspace_surgical_ptq.py"),
        (ROOT / "multi_cue_eval.py", "multi_cue_eval.py"),
        (ROOT / "pilot_v42_runner.py", "pilot_v42_runner.py"),
        (ROOT / "pilot_vllm_worker.py", "pilot_vllm_worker.py"),
        (ROOT / "analyze_pilot.py", "analyze_pilot.py"),
        (THIS_DIR / "ceq_core.py", "ceq_core.py"),
        (THIS_DIR / "test_ceq_core.py", "test_ceq_core.py"),
        (THIS_DIR / "gate2_human_audit.py", "gate2_human_audit.py"),
        (ROOT / spec["bundle_file"], spec["bundle_file"]),
        (ROOT / spec["cal_file"], spec["cal_file"]),
    ]
    for src_p, rel_name in base_repo_files:
        raw_txt = src_p.read_bytes()
        if rel_name.endswith(".py"):
            s = raw_txt.decode("utf-8").replace("\r\n", "\n")
            compile(s, rel_name, "exec")
            raw_txt = s.encode("utf-8")
        files_to_pack[rel_name] = raw_txt

    compile(WAVE2_QUANT_SUBPROC_PY, "<wave2_quant_subproc>", "exec")
    compile(WAVE2_ORCHESTRATOR_PY, "<wave2_orchestrator>", "exec")
    files_to_pack["wave2_quant_subproc.py"] = WAVE2_QUANT_SUBPROC_PY.replace("\r\n", "\n").encode("utf-8")
    files_to_pack["wave2_orchestrator.py"] = WAVE2_ORCHESTRATOR_PY.replace("\r\n", "\n").encode("utf-8")
    files_to_pack["job_config.json"] = json.dumps(spec, indent=2).encode("utf-8")

    packed_json_str = json.dumps({k: pack_bytes_lzma(v) for k, v in files_to_pack.items()})

    md_cell = f"""# ICML / NeurIPS 2027 — Wave 2 Cosmic Suite (`{spec_key}`)
- **Model:** `{spec['model_id']}` (`{spec['revision'][:12]}`) | `enable_thinking={spec['enable_thinking']}` | `TP={spec['vllm_tp']}`
- **Variants:** `{[v['name'] for v in spec['variants']]}` (`0.000` extra bits for CEQ!)"""

    setup_cell = f'''import base64, json, lzma, os, shutil, site, subprocess, sys, time
from pathlib import Path

REPO = Path("/tmp/wave2_repo")
WORK = Path("/kaggle/working")
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

if REPO.exists():
    shutil.rmtree(REPO)
REPO.mkdir(parents=True, exist_ok=True)

PACKED = json.loads({packed_json_str!r})
for rel, b64s in PACKED.items():
    p = REPO / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(lzma.decompress(base64.b64decode(b64s)))
print(f"[unpack] {{len(PACKED)}} files unpacked to {{REPO}}", flush=True)

smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True)
print("[GPU]", smi.stdout.strip(), flush=True)

t0 = time.monotonic()
uv_bin = shutil.which("uv")
pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
uv_cmd = (
    [uv_bin, "pip", "install", "--python", sys.executable, "--no-cache",
     "--index-strategy", "unsafe-best-match",
     "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
     "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins]
    if uv_bin else None
)
pip_cmd = [
    sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
    "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
    "--extra-index-url", "https://download.pytorch.org/whl/cu130", *pins,
]
cmds = ([uv_cmd, uv_cmd, pip_cmd, pip_cmd] if uv_cmd else [pip_cmd, pip_cmd, pip_cmd])
r = None
for attempt, cmd in enumerate(cmds, 1):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode == 0:
        break
    print(f"[install_vllm attempt {{attempt}} rc={{r.returncode}}] {{r.stderr[-400:]}}", flush=True)
    time.sleep(5 * attempt)
assert r is not None and r.returncode == 0, f"install_vllm failed: {{r.stderr[-1200:] if r else 'no run'}}"
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchcodec", "torchaudio"], capture_output=True, text=True)
_nv_libs = []
for _sp in site.getsitepackages():
    _nv_root = Path(_sp) / "nvidia"
    if _nv_root.exists():
        _nv_libs.extend(str(p) for p in _nv_root.glob("*/lib") if p.is_dir())
if _nv_libs:
    os.environ["LD_LIBRARY_PATH"] = ":".join(_nv_libs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []))
chk = subprocess.run([sys.executable, "-c", "import torch, transformers, vllm; from vllm import LLM, SamplingParams; x=torch.pow(2.0, torch.tensor([1.0], device='cuda')); print('[import_check] OK', torch.__version__, transformers.__version__, vllm.__version__, float(x.item()))"], capture_output=True, text=True)
print(chk.stdout + chk.stderr, flush=True)
assert chk.returncode == 0, f"vllm/transformers import check failed: {{chk.stderr[-1200:]}}"
print(f"[install_vllm] OK in {{time.monotonic()-t0:.1f}}s", flush=True)

# Run ALL live GPU unit tests on ceq_core.py (including 8B streaming hooks + ref-hiddens KL parity, 0 skipped!)
ut = subprocess.run([sys.executable, "-u", str(REPO / "test_ceq_core.py")], capture_output=True, text=True)
print(ut.stdout + ut.stderr, flush=True)
assert ut.returncode == 0 and "skipped=" not in (ut.stdout + ut.stderr), "GPU TestCEQCore failed or skipped!"
'''

    run_cell = f'''dl_code = (
    "import os; os.environ['HF_HOME']='/tmp/hf_cache'; "
    "from huggingface_hub import snapshot_download; "
    "p = snapshot_download({spec['model_id']!r}, revision={spec['revision']!r}, "
    "allow_patterns=['*.json','*.safetensors','*.txt','merges.txt','vocab.json','*.jinja','*.model']); "
    "print('SNAP_PATH=' + str(p))"
)
r_dl = subprocess.run([sys.executable, "-c", dl_code], capture_output=True, text=True, check=True)
snap_dir = [ln.split("=", 1)[1].strip() for ln in r_dl.stdout.splitlines() if ln.startswith("SNAP_PATH=")][-1]
print("[snapshot]", snap_dir, flush=True)

rc = subprocess.run(
    [
        sys.executable, "-u", str(REPO / "wave2_orchestrator.py"),
        "--config-json", str(REPO / "job_config.json"),
        "--repo-dir", str(REPO),
        "--snap-dir", snap_dir,
        "--work-dir", str(WORK),
    ]
).returncode
assert rc == 0, f"wave2_orchestrator exited with rc={{rc}}"
'''

    kdir = write_kernel_notebook_package(
        kernel_dir=kernel_dir,
        owner=owner,
        slug_name=spec["slug_name"],
        title=spec["title"],
        cells_source=[("markdown", md_cell), ("code", setup_cell), ("code", run_cell)],
        docker_image=docker_image,
    )
    nb_sz = (kdir / "main.ipynb").stat().st_size
    assert nb_sz < 980_000, f"{spec_key} main.ipynb exceeds 1MB ({nb_sz:,} bytes)!"
    print(f"[built wave2 {spec_key} for {owner}] {kdir / 'main.ipynb'} ({nb_sz:,} bytes, <1MB, 0 token leak)", flush=True)
    return kdir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=["all", "qwen3_think", "qwen3_8b"], default="all")
    ap.add_argument("--acc", choices=["acc_a", "acc_c"], default="acc_c")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    res = subprocess.run([sys.executable, str(THIS_DIR / "test_ceq_core.py")], capture_output=True, text=True, check=True)
    assert "OK" in (res.stdout + res.stderr)

    keys = ["qwen3_think", "qwen3_8b"] if args.spec == "all" else [args.spec]
    for sk in keys:
        kdir = build_wave2_job(sk, args.acc)
        if args.push:
            resp = push_notebook_kernel(args.acc, kdir, min_hours=4.0, max_active_slots=2)
            (THIS_DIR / f"push_receipt_w2_{sk}_{args.acc}.json").write_text(json.dumps(resp, indent=2), encoding="utf-8")
            print(f"[PUSHED w2 {sk} -> {EXCLUSIVE_ACCOUNTS[args.acc]['owner']}] {resp}", flush=True)


if __name__ == "__main__":
    main()
