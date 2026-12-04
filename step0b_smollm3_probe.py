"""Stage-2 Fallback Smoke Gate + CUDAGraph Speedup A/B Probe on Kaggle 2xT4 (sm_75).
Runs HuggingFaceTB/SmolLM3-3B (rev a07cc9a04f16550a88caea529712d1d335b0ac1) in 2xT4 DP:
  - GPU 0: enforce_eager=False (tests CUDAGraph/torch.compile speedup on sm_75, with eager fallback)
  - GPU 1: enforce_eager=True  (eager baseline)
Generates 16 MATH-Perturb-Hard rollouts (8 items x k=2, max_tokens=4096) across GPUs 0 & 1,
measuring exact tok/s speedup, mean_tok, base_acc, garble, and <think> parsing.
"""
import base64, gc, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, traceback, zlib
from pathlib import Path

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
REVISION = "a07cc9a04f16550a088caea529712d1d335b0ac1"
SEED = 20261123
WALL_CAP_SECONDS = 900  # 15 min strict safety cap


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def extract_math_boxed(text: str, enable_thinking: bool = True):
    has_think_end = "</think>" in text
    tail = text.split("</think>")[-1] if (enable_thinking and has_think_end) else text[-600:]
    idx = tail.rfind(r"\boxed{")
    if idx != -1:
        depth, start = 0, idx + len(r"\boxed{")
        for i in range(start, len(tail)):
            if tail[i] == "{":
                depth += 1
            elif tail[i] == "}":
                if depth == 0:
                    return tail[start:i].strip()
                depth -= 1
    ms = re.findall(r"####\s*([^\n]+)", tail)
    if ms:
        return ms[-1].strip()
    if has_think_end or (not enable_thinking):
        ms = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", tail)
        return ms[-1].strip() if ms else None
    return None


def norm_math(s):
    if s is None:
        return None
    t = str(s).strip().replace("$", "").replace(",", "").replace(" ", "")
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t).rstrip(".")
    m = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", t)
    if m:
        t = f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"-?\d+", t):
        t = str(int(t))
    elif re.fullmatch(r"-?\d+\.\d+", t):
        fv = float(t)
        t = str(int(round(fv))) if abs(fv - round(fv)) < 1e-9 else format(fv, ".10g")
    return t


def check_garble(text: str) -> bool:
    if not text or not text.strip():
        return True
    if "\ufffd" in text or "NaN" in text[:100]:
        return True
    return bool(re.search(r"(.)\1{40,}", text))


def install_vllm():
    t0 = time.monotonic()
    print("=== SMOLLM3 + CUDAGRAPH PROBE: INSTALLING vllm==0.26.0 (cu130) ===", flush=True)
    uv_bin = shutil.which("uv")
    pins = ["vllm==0.26.0", "torch==2.11.0", "transformers==5.20.2"]
    if uv_bin:
        cmd = [
            uv_bin, "pip", "install", "--python", sys.executable, "--no-cache",
            "--torch-backend=cu130",
            "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
            "--extra-index-url", "https://download.pytorch.org/whl/cu130",
            *pins,
        ]
    else:
        cmd = [
            sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary",
            "--extra-index-url", "https://wheels.vllm.ai/0.26.0/cu130",
            "--extra-index-url", "https://download.pytorch.org/whl/cu130",
            *pins,
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    dt = round(time.monotonic() - t0, 2)
    print(f"[install] rc={res.returncode} used_uv={bool(uv_bin)} elapsed={dt}s", flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"vllm install failed rc={res.returncode}: {res.stderr[-1000:]}")
    return dict(seconds=dt, used_uv=bool(uv_bin))


def run_worker(snap_dir: str, items_json: str, out_json: str, enforce_eager: bool, gpu_tag: str):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    cfg = AutoConfig.from_pretrained(snap_dir, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    items = json.loads(Path(items_json).read_text(encoding="utf8"))

    # Try requested eager mode first; if enforce_eager=False fails, try piecewise cudagraph-only, then eager
    attempts = []
    if not enforce_eager:
        attempts.append(("cudagraph_no_inductor", dict(enforce_eager=False, compilation_config={"mode": 0, "cudagraph_mode": "FULL_AND_PIECEWISE"})))
        attempts.append(("default_compile_cudagraph", dict(enforce_eager=False)))
    attempts.append(("eager", dict(enforce_eager=True)))

    llm = None
    mode_used = None
    load_sec = 0.0
    errors = []
    for label, extra in attempts:
        t0 = time.monotonic()
        try:
            kwargs = dict(
                model=snap_dir,
                dtype="float16",
                gpu_memory_utilization=0.90,
                max_model_len=8192,
                max_num_seqs=12,
                enable_prefix_caching=True,
                trust_remote_code=False,
            )
            kwargs.update(extra)
            llm = LLM(**kwargs)
            sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=24, seed=42)
            out = llm.generate(["Solve: 2 + 2 ="], sp, use_tqdm=False)
            assert len(out) == 1 and len(out[0].outputs[0].token_ids) > 0
            mode_used = label
            load_sec = round(time.monotonic() - t0, 2)
            print(f"[GPU={gpu_tag}] SmolLM3-3B READY mode={label} load={load_sec}s", flush=True)
            break
        except Exception as exc:
            tb = traceback.format_exc()[-1000:]
            print(f"[GPU={gpu_tag}] mode={label} FAILED: {exc}\n{tb}", flush=True)
            errors.append(dict(mode=label, error=str(exc)))
            if llm is not None:
                try:
                    llm.llm_engine.engine_core.shutdown()
                except Exception:
                    pass
                del llm
                llm = None
            gc.collect()

    if llm is None:
        Path(out_json).write_text(json.dumps(dict(ok=False, gpu=gpu_tag, errors=errors), indent=2), encoding="utf8")
        sys.exit(2)

    # SmolLM3 uses /think system prompt or default thinking template; verify chat_template cleanly
    prompts, params, metas = [], [], []
    for idx, item in enumerate(items):
        msg = f"Solve the following math problem step by step. Put your final answer inside \\boxed{{}}.\n\n{item['problem']}"
        msgs = [{"role": "system", "content": "/think"}, {"role": "user", "content": msg}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        n_in = len(tok.encode(prompt, add_special_tokens=False))
        prompts.append(prompt)
        params.append(
            SamplingParams(
                n=2,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_tokens=min(4096, 8192 - n_in - 32),
                seed=SEED + idx * 31,
                skip_special_tokens=True,
            )
        )
        metas.append((item, n_in))

    t_gen = time.monotonic()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    gen_sec = round(time.monotonic() - t_gen, 2)

    recs = []
    for (item, n_in), req_out in zip(metas, outputs):
        for si, comp in enumerate(req_out.outputs):
            txt = comp.text
            ntok = len(comp.token_ids)
            parsed = norm_math(extract_math_boxed(txt, enable_thinking=True))
            correct = (parsed is not None and parsed == norm_math(item["answer"]))
            recs.append(dict(
                item_id=item["id"], sample=si, gold=item["answer"], parsed=parsed, correct=correct,
                input_tokens=n_in, new_tokens=ntok, finish_reason=comp.finish_reason,
                has_think_end="</think>" in txt, garble=check_garble(txt), text=txt[:400],
            ))

    tot_tok = sum(r["new_tokens"] for r in recs)
    tps = round(tot_tok / max(gen_sec, 1e-6), 2)
    res_obj = dict(
        ok=True, gpu=gpu_tag, mode_used=mode_used, tie_word_embeddings=bool(getattr(cfg, "tie_word_embeddings", True)),
        load_seconds=load_sec, gen_seconds=gen_sec, n_gens=len(recs), total_new_tokens=tot_tok,
        tok_per_sec=tps, mean_tok=round(statistics.mean(r["new_tokens"] for r in recs), 1),
        base_acc=round(sum(r["correct"] for r in recs) / len(recs), 4),
        has_think_end_rate=round(sum(r["has_think_end"] for r in recs) / len(recs), 4),
        garble_count=sum(r["garble"] for r in recs),
        errors=errors, recs=recs,
    )
    Path(out_json).write_text(json.dumps(res_obj, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"[GPU={gpu_tag}] DONE mode={mode_used} gens={len(recs)} tok={tot_tok} dt={gen_sec}s tps={tps} acc={res_obj['base_acc']}", flush=True)


def run_orchestrator():
    t0 = time.monotonic()
    deadline = t0 + WALL_CAP_SECONDS
    work_dir = Path("/kaggle/working/smollm3_probe")
    work_dir.mkdir(parents=True, exist_ok=True)

    raw_bundle = zlib.decompress(base64.b64decode(BUNDLE_B64))
    assert digest(raw_bundle) == BUNDLE_HASH
    bundle = json.loads(raw_bundle)
    mph_items = [x for x in bundle["open_math"] if x["source"] == "MATH-Perturb-Hard"][:8]
    items_path = Path("/tmp/mph8.json")
    items_path.write_text(json.dumps(mph_items, ensure_ascii=False), encoding="utf8")

    worker_path = Path("/tmp/step0b_smollm3_probe.py")
    worker_path.write_bytes(zlib.decompress(base64.b64decode(WORKER_B64)))

    install_info = install_vllm()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from huggingface_hub import snapshot_download
    t_dl = time.monotonic()
    snap = Path(
        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja", "*.model"],
        )
    )
    assert snap.name == REVISION
    dl_sec = round(time.monotonic() - t_dl, 2)
    print(f"[download] {MODEL_ID} ready at {snap} ({dl_sec}s)", flush=True)

    # Run IDENTICAL 8 items (16 gens) on GPU 0 (CUDAGraph) vs GPU 1 (Eager) simultaneously for apples-to-apples A/B!
    procs = []
    outs = []
    for gi, eager in ((0, False), (1, True)):
        op = work_dir / f"worker_g{gi}.json"
        outs.append(op)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["HF_HOME"] = "/tmp/hf_cache"
        cmd = [
            sys.executable, str(worker_path), "--mode", "worker",
            "--snap-dir", str(snap), "--items-json", str(items_path),
            "--out-json", str(op), "--gpu-tag", str(gi),
        ]
        if eager:
            cmd.append("--enforce-eager")
        procs.append(subprocess.Popen(cmd, env=env))

    rem = max(60, int(deadline - time.monotonic()))
    codes = [p.wait(timeout=rem) for p in procs]
    assert all(c == 0 for c in codes), f"Workers failed: {codes}"

    w0 = json.loads(outs[0].read_text(encoding="utf8"))
    w1 = json.loads(outs[1].read_text(encoding="utf8"))
    speedup = round(w0["tok_per_sec"] / max(w1["tok_per_sec"], 1e-6), 3)
    comb_tps = round(w0["tok_per_sec"] + w1["tok_per_sec"], 2)
    best_2gpu_tps = round(2.0 * max(w0["tok_per_sec"], w1["tok_per_sec"]), 2)
    mean_tok = round(0.5 * (w0["mean_tok"] + w1["mean_tok"]), 1)
    est_stage2_hrs = round((4 * 60 * 32 * mean_tok) / max(best_2gpu_tps, 1.0) / 3600.0, 2)

    summary = dict(
        model_id=MODEL_ID,
        revision=REVISION,
        install_info=install_info,
        download_seconds=dl_sec,
        gpu0_cudagraph={k: v for k, v in w0.items() if k != "recs"},
        gpu1_eager={k: v for k, v in w1.items() if k != "recs"},
        cudagraph_speedup_vs_eager=speedup,
        best_2xT4_dp_tps=best_2gpu_tps,
        mean_tok=mean_tok,
        est_stage2_4x60x32_hrs=est_stage2_hrs,
        total_seconds=round(time.monotonic() - t0, 2),
    )
    (work_dir / "smollm3_probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("=== SMOLLM3 + CUDAGRAPH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orchestrator", "worker"], default=None)
    ap.add_argument("--snap-dir", default="")
    ap.add_argument("--items-json", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--gpu-tag", default="0")
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()
    mode = args.mode or ("orchestrator" if globals().get("PACKED_MAIN", False) else "worker")
    if mode == "orchestrator":
        run_orchestrator()
    else:
        run_worker(args.snap_dir, args.items_json, args.out_json, args.enforce_eager, args.gpu_tag)


if __name__ == "__main__":
    main()
