"""Stage-2 Quota-Coupled Smoke Gate for allenai/Olmo-3-7B-Think on Kaggle 2xT4 (tp=2).
Implements divA_locked_specs.md Section 5.1:
  - Installs vllm==0.26.0 (cu130, torch 2.11.0+cu130, transformers 5.20.2).
  - Downloads pinned allenai/Olmo-3-7B-Think (rev d97e442d7cc678210054dbcc9b440894d62c89a4) to /tmp/hf_cache.
  - Verifies tie_word_embeddings, chat_template, vLLM tp=2 init on 2xT4 (sm_75, enforce_eager=True, max_model_len=8192).
  - Runs 16 rollouts (8 MATH-Perturb-Hard items x k=2, max_tokens=4096) and computes measured_tps, mean_tok,
    base_acc, garble, and quota-coupled est_stage2_hours <= 0.65 * remaining_kaggle_gpu_hours.
"""
import base64, gc, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, traceback, zlib
from pathlib import Path

MODEL_ID = "allenai/Olmo-3-7B-Think"
REVISION = "d97e442d7cc678210054dbcc9b440894d62c89a4"
SEED = 20261123
WALL_CAP_SECONDS = 1200  # 20 min strict safety cap
REMAINING_KAGGLE_GPU_HOURS = 84.0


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
    print("=== OLMO-3-7B SMOKE PHASE 0: INSTALLING vllm==0.26.0 (cu130) ===", flush=True)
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
        print(res.stderr[-2000:], flush=True)
        raise RuntimeError(f"vllm install failed rc={res.returncode}")
    return dict(seconds=dt, used_uv=bool(uv_bin))


def run_worker(snap_dir: str, bundle_path: str, out_dir: str, deadline: float):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    work_dir = Path(out_dir)
    cfg = AutoConfig.from_pretrained(snap_dir, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", True))
    print(
        f"[Olmo-3 Config] arch={getattr(cfg, 'architectures', None)} "
        f"layers={getattr(cfg, 'num_hidden_layers', None)} "
        f"tie_word_embeddings={tie_emb} head_dim={getattr(cfg, 'head_dim', None)}",
        flush=True,
    )

    attempts = [
        ("auto", None, True),
        ("TRITON_ATTN", "TRITON_ATTN", True),
        ("TRITON_ATTN_NOPC", "TRITON_ATTN", False),
    ]
    llm = None
    backend_used = None
    load_sec = 0.0
    init_errors = []
    for label, backend, use_pc in attempts:
        t0 = time.monotonic()
        try:
            kwargs = dict(
                model=snap_dir,
                dtype="float16",
                tensor_parallel_size=2,
                enforce_eager=True,
                gpu_memory_utilization=0.90,
                max_model_len=8192,
                max_num_seqs=8,
                enable_prefix_caching=use_pc,
                trust_remote_code=False,
            )
            if backend is not None:
                kwargs["attention_config"] = {"backend": backend}
            llm = LLM(**kwargs)
            sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=24, seed=42)
            out = llm.generate(["Solve: 2 + 2 ="], sp, use_tqdm=False)
            assert len(out) == 1 and len(out[0].outputs[0].token_ids) > 0
            backend_used = label
            load_sec = round(time.monotonic() - t0, 2)
            print(f"[Olmo-3 vLLM TP=2 READY] backend={label} load={load_sec}s", flush=True)
            break
        except Exception as exc:
            tb = traceback.format_exc()[-1200:]
            print(f"[Olmo-3 init] backend={label} FAILED: {exc}\n{tb}", flush=True)
            init_errors.append(dict(backend=label, error=str(exc), tail_tb=tb))
            if llm is not None:
                try:
                    llm.llm_engine.engine_core.shutdown()
                except Exception:
                    pass
                del llm
                llm = None
            gc.collect()

    if llm is None:
        summary = dict(
            model_id=MODEL_ID, revision=REVISION, tie_word_embeddings=tie_emb,
            vllm_tp2_ok=False, gate_verdict="FALLBACK_SMOLLM3_3B", init_errors=init_errors,
        )
        (work_dir / "olmo7b_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(json.dumps(summary, indent=2), flush=True)
        return

    bundle = json.loads(Path(bundle_path).read_text(encoding="utf8"))
    mph_items = [x for x in bundle["open_math"] if x["source"] == "MATH-Perturb-Hard"][:8]
    prompts, params, metas = [], [], []
    for idx, item in enumerate(mph_items):
        msg = f"Solve the following math problem step by step. Put your final answer inside \\boxed{{}}.\n\n{item['problem']}"
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
        )
        n_in = len(tok.encode(prompt, add_special_tokens=False))
        prompts.append(prompt)
        params.append(
            SamplingParams(
                n=2,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                max_tokens=min(4096, 8192 - n_in - 32),
                seed=SEED + idx * 17,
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
                has_think_end="</think>" in txt, garble=check_garble(txt), text=txt,
            ))

    with (work_dir / "generations.jsonl").open("w", encoding="utf8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    toks = [r["new_tokens"] for r in recs]
    tot_tok = sum(toks)
    tps = round(tot_tok / max(gen_sec, 1e-6), 2)
    mean_tok = round(statistics.mean(toks), 1)
    p95_tok = sorted(toks)[min(len(toks) - 1, int(round(0.95 * (len(toks) - 1))))]
    base_acc = round(sum(r["correct"] for r in recs) / len(recs), 4)
    garble_n = sum(r["garble"] for r in recs)
    think_end_rate = round(sum(r["has_think_end"] for r in recs) / len(recs), 4)

    # Quota-coupled gate per divA_locked_specs.md §5.1 (4 variants x 60 items x K=32)
    est_full_hrs = round((4 * 60 * 32 * mean_tok) / max(tps, 1.0) / 3600.0, 2)
    est_down_hrs = round((4 * 40 * 16 * mean_tok) / max(tps, 1.0) / 3600.0, 2)
    cap_hrs = round(0.65 * REMAINING_KAGGLE_GPU_HOURS, 2)
    if garble_n == 0 and base_acc >= 0.25 and est_full_hrs <= cap_hrs:
        verdict = "PASS_FULL_OLMO3_7B"
    elif garble_n == 0 and base_acc >= 0.25 and tps >= 75.0 and est_down_hrs <= cap_hrs:
        verdict = "PASS_DOWNSCALED_OLMO3_7B_40x16"
    else:
        verdict = "FALLBACK_SMOLLM3_3B"

    summary = dict(
        model_id=MODEL_ID,
        revision=REVISION,
        tie_word_embeddings=tie_emb,
        vllm_tp2_ok=True,
        backend_used=backend_used,
        load_seconds=load_sec,
        gen_seconds=gen_sec,
        n_generations=len(recs),
        total_new_tokens=tot_tok,
        measured_tps=tps,
        mean_tok=mean_tok,
        p95_tok=p95_tok,
        base_acc=base_acc,
        has_think_end_rate=think_end_rate,
        garble_count=garble_n,
        est_stage2_full_4x60x32_hrs=est_full_hrs,
        est_stage2_down_4x40x16_hrs=est_down_hrs,
        quota_cap_65pct_hrs=cap_hrs,
        gate_verdict=verdict,
        init_errors=init_errors,
    )
    (work_dir / "olmo7b_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("=== OLMO-3-7B SMOKE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def run_orchestrator():
    t0 = time.monotonic()
    deadline = t0 + WALL_CAP_SECONDS
    work_dir = Path("/kaggle/working/olmo7b_smoke")
    work_dir.mkdir(parents=True, exist_ok=True)

    raw_bundle = zlib.decompress(base64.b64decode(BUNDLE_B64))
    assert digest(raw_bundle) == BUNDLE_HASH
    bundle_path = Path("/tmp/step0_bundle.json")
    bundle_path.write_bytes(raw_bundle)

    worker_raw = zlib.decompress(base64.b64decode(WORKER_B64))
    worker_path = Path("/tmp/step0b_olmo7b_smoke.py")
    worker_path.write_bytes(worker_raw)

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

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["HF_HOME"] = "/tmp/hf_cache"
    rem = max(60, int(deadline - time.monotonic()))
    subprocess.run(
        [sys.executable, str(worker_path), "--mode", "worker",
         "--snap-dir", str(snap), "--bundle", str(bundle_path),
         "--out-dir", str(work_dir), "--deadline", str(deadline)],
        env=env, check=True, timeout=rem,
    )
    sum_p = work_dir / "olmo7b_smoke_summary.json"
    obj = json.loads(sum_p.read_text(encoding="utf8"))
    obj["install_info"] = install_info
    obj["download_seconds"] = dl_sec
    obj["total_seconds"] = round(time.monotonic() - t0, 2)
    sum_p.write_text(json.dumps(obj, indent=2), encoding="utf8")

    manifest = dict(
        protocol="divA_locked_specs.md §5.1 (Olmo-3-7B-Think TP=2 Smoke Gate)",
        model_id=MODEL_ID, revision=REVISION, bundle_hash=BUNDLE_HASH,
        code_hash=digest(Path(__file__).read_bytes()),
        summary_hash=digest(sum_p.read_bytes()),
        total_seconds=obj["total_seconds"],
    )
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("=== OLMO-3-7B MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orchestrator", "worker"], default=None)
    ap.add_argument("--snap-dir", default="")
    ap.add_argument("--bundle", default="/tmp/step0_bundle.json")
    ap.add_argument("--out-dir", default="/kaggle/working/olmo7b_smoke")
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    mode = args.mode or ("orchestrator" if globals().get("PACKED_MAIN", False) else "worker")
    if mode == "orchestrator":
        run_orchestrator()
    else:
        run_worker(args.snap_dir, args.bundle, args.out_dir, args.deadline)


if __name__ == "__main__":
    main()
