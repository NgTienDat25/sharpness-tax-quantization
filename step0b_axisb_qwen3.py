"""Step 0b Axis B Benchmark on Qwen/Qwen3-4B (2xT4 DP, saturated batching max_num_seqs=12).
Measures exact (tok/s, mean_tok, p50, p95, hit_cap%, has_think_end%, acc, [0.25, 0.75] yield)
separately on MATH-Perturb-Hard (12 items), AIME-2024 (6), and AIME-2025 (6), in BOTH
enable_thinking=True and enable_thinking=False, plus A/A noise floor!
"""
import base64, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, zlib
from collections import defaultdict
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SEED = 20261123
WALL_CAP_SECONDS = 1620  # 27 min hard safety cap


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
    dt = round(time.monotonic() - t0, 2)
    print(f"[install] rc={res.returncode} elapsed={dt}s", flush=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-1500:])
    return dict(seconds=dt, used_uv=bool(uv_bin))


def run_worker(snap_dir: str, jobs_json: str, out_jsonl: str, stats_json: str, seed: int, deadline: float):
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    t0 = time.monotonic()
    llm = LLM(
        model=snap_dir, dtype="float16", enforce_eager=True, gpu_memory_utilization=0.90,
        max_model_len=8192, max_num_seqs=12, enable_prefix_caching=True, trust_remote_code=False,
    )
    load_sec = round(time.monotonic() - t0, 2)
    print(f"[GPU={gpu}] Qwen3-4B vLLM READY load={load_sec}s", flush=True)

    jobs = json.loads(Path(jobs_json).read_text(encoding="utf8"))
    by_tag = []
    seen = {}
    for j in jobs:
        tag = j["batch_tag"]
        if tag not in seen:
            seen[tag] = []
            by_tag.append((tag, seen[tag]))
        seen[tag].append(j)

    tot_tok = 0
    tot_sec = 0.0
    done = 0
    bmetrics = {}
    with Path(out_jsonl).open("w", encoding="utf8", buffering=1) as fout:
        for tag, bjobs in by_tag:
            if time.monotonic() > deadline:
                print(f"[GPU={gpu}] hit deadline before {tag}", flush=True)
                break
            prompts, params, in_lens = [], [], []
            for j in bjobs:
                eth = bool(j["enable_thinking"])
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": j["prompt"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=eth,
                )
                n_in = len(tok.encode(prompt, add_special_tokens=False))
                prompts.append(prompt)
                in_lens.append(n_in)
                jseed = (seed + int(digest(j["req_id"].encode())[:8], 16)) & 0x7FFFFFFF
                max_tok = min(int(j["max_new_tokens"]), 8192 - n_in - 32)
                params.append(
                    SamplingParams(
                        n=int(j["n_samples"]), temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                        max_tokens=max_tok, seed=jseed, skip_special_tokens=True,
                    )
                )
            tb0 = time.monotonic()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            dt = time.monotonic() - tb0
            tot_sec += dt
            btok = 0
            bcnt = 0
            for j, n_in, req_out in zip(bjobs, in_lens, outputs):
                eth = bool(j["enable_thinking"])
                for si, comp in enumerate(req_out.outputs):
                    txt = comp.text
                    ntok = len(comp.token_ids)
                    btok += ntok
                    tot_tok += ntok
                    parsed = norm_math(extract_math_boxed(txt, enable_thinking=eth))
                    correct = (parsed is not None and parsed == norm_math(j["gold"]))
                    rec = dict(
                        job_id=f"{j['req_id']}|k{si}", batch_tag=tag, variant=j["variant"],
                        item_id=j["item_id"], source=j["source"], enable_thinking=eth, sample=si,
                        gold=j["gold"], parsed=parsed, correct=correct, input_tokens=n_in,
                        new_tokens=ntok, finish_reason=comp.finish_reason,
                        hit_cap=(comp.finish_reason == "length"),
                        has_think_end=("</think>" in txt) if eth else None,
                        garble=check_garble(txt), text=txt,
                    )
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
                    bcnt += 1
            fout.flush()
            btps = round(btok / max(dt, 1e-6), 2)
            bmetrics[tag] = dict(gens=bcnt, tokens=btok, seconds=round(dt, 2), tok_per_sec=btps)
            print(f"[GPU={gpu}] batch={tag} gens={bcnt} tok={btok} dt={dt:.1f}s tps={btps}", flush=True)

    st = dict(
        gpu=gpu, load_seconds=load_sec, gen_seconds=round(tot_sec, 2), completed=done,
        total_new_tokens=tot_tok, tok_per_sec=round(tot_tok / max(tot_sec, 1e-6), 2),
        batch_metrics=bmetrics,
    )
    Path(stats_json).write_text(json.dumps(st, indent=2), encoding="utf8")


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))]


def run_orchestrator():
    t0 = time.monotonic()
    deadline = t0 + WALL_CAP_SECONDS
    work_dir = Path("/kaggle/working/step0b_axisb")
    work_dir.mkdir(parents=True, exist_ok=True)

    raw_bundle = zlib.decompress(base64.b64decode(BUNDLE_B64))
    assert digest(raw_bundle) == BUNDLE_HASH
    bundle = json.loads(raw_bundle)
    worker_p = Path("/tmp/step0b_axisb_qwen3.py")
    worker_p.write_bytes(zlib.decompress(base64.b64decode(WORKER_B64)))

    install_info = install_vllm()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from huggingface_hub import snapshot_download
    snap = str(snapshot_download(
        MODEL_ID, revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja"],
    ))

    # Build Axis B jobs in optimal order: MPH /think -> MPH /no_think -> AIME /think -> AIME /no_think
    jobs = []
    mph = [x for x in bundle["open_math"] if x["source"] == "MATH-Perturb-Hard"]
    aime = [x for x in bundle["open_math"] if x["source"] != "MATH-Perturb-Hard"]
    fmt = lambda x: f"Solve the following math problem step by step. Put your final answer inside \\boxed{{}}.\n\n{x['problem']}"

    # 1. MATH-Perturb-Hard /think (12 x k=4 = 48 gens + 6 A/A x k=2 = 12 gens = 60 gens, max 4096)
    for idx, x in enumerate(mph):
        jobs.append(dict(req_id=f"FP16|MPH|think|{x['id']}", batch_tag="mph_think", variant="FP16",
                         item_id=x["id"], source=x["source"], n_samples=4, max_new_tokens=4096,
                         enable_thinking=True, gold=x["answer"], prompt=fmt(x)))
        if idx % 2 == 0:
            jobs.append(dict(req_id=f"FP16_AA|MPH|think|{x['id']}", batch_tag="mph_think", variant="FP16_AA",
                             item_id=x["id"], source=x["source"], n_samples=2, max_new_tokens=4096,
                             enable_thinking=True, gold=x["answer"], prompt=fmt(x)))
    # 2. All 24 items /no_think CoT (24 x k=2 = 48 gens, max 2048 -> fast ~2 min!)
    for x in mph + aime:
        jobs.append(dict(req_id=f"FP16_NT|nothink|{x['id']}", batch_tag="all_nothink", variant="FP16_nothink",
                         item_id=x["id"], source=x["source"], n_samples=2, max_new_tokens=2048,
                         enable_thinking=False, gold=x["answer"], prompt=fmt(x)))
    # 3. AIME 24/25 /think (12 x k=2 = 24 gens, max 6144)
    for x in aime:
        jobs.append(dict(req_id=f"FP16|AIME|think|{x['id']}", batch_tag="aime_think", variant="FP16",
                         item_id=x["id"], source=x["source"], n_samples=2, max_new_tokens=6144,
                         enable_thinking=True, gold=x["answer"], prompt=fmt(x)))

    shards = [[], []]
    by_t = defaultdict(list)
    for j in jobs:
        by_t[j["batch_tag"]].append(j)
    for tag in ("mph_think", "all_nothink", "aime_think"):
        for idx, j in enumerate(by_t[tag]):
            shards[idx % 2].append(j)

    procs, outs, stats = [], [], []
    for gi in (0, 1):
        jp = Path(f"/tmp/axisb_jobs_g{gi}.json")
        op = work_dir / f"partial_g{gi}.jsonl"
        sp = Path(f"/tmp/axisb_stats_g{gi}.json")
        jp.write_text(json.dumps(shards[gi], ensure_ascii=False), encoding="utf8")
        outs.append(op)
        stats.append(sp)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["HF_HOME"] = "/tmp/hf_cache"
        procs.append(subprocess.Popen([
            sys.executable, str(worker_p), "--mode", "worker", "--snap-dir", snap,
            "--jobs-json", str(jp), "--out-jsonl", str(op), "--stats-json", str(sp),
            "--seed", str(SEED + gi * 1009), "--deadline", str(deadline),
        ], env=env))

    rem = max(60, int(deadline - time.monotonic() + 120))
    codes = [p.wait(timeout=rem) for p in procs]
    ws = [json.loads(sp.read_text(encoding="utf8")) if sp.exists() else {"exit": c} for sp, c in zip(stats, codes)]
    recs = []
    for op in outs:
        if op.exists():
            for l in op.read_text(encoding="utf8").splitlines():
                if l.strip():
                    recs.append(json.loads(l))
    gen_p = work_dir / "generations.jsonl"
    with gen_p.open("w", encoding="utf8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for op in outs:
        op.unlink(missing_ok=True)

    # Summarize per (batch_tag, variant, source)
    by_g = defaultdict(list)
    for r in recs:
        by_g[f"{r['batch_tag']}|{r['variant']}|{r['source']}"].append(r)
    len_stats = {}
    for k, grp in sorted(by_g.items()):
        toks = [x["new_tokens"] for x in grp]
        len_stats[k] = dict(
            n=len(grp), mean_tok=round(statistics.mean(toks), 1), p50=pct(toks, 50), p95=pct(toks, 95),
            hit_cap_pct=round(100.0 * sum(x["hit_cap"] for x in grp) / len(grp), 1),
            closed_think_pct=round(100.0 * sum(bool(x["has_think_end"]) for x in grp) / len(grp), 1),
            unparseable_pct=round(100.0 * sum(x["parsed"] is None for x in grp) / len(grp), 1),
            garble=sum(x["garble"] for x in grp),
            acc=round(sum(x["correct"] for x in grp) / len(grp), 4),
        )
    # Item-level [0.25, 0.75] yield per (variant, source)
    by_iv = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_iv[(r["variant"], r["source"])][r["item_id"]].append(1 if r["correct"] else 0)
    yields = {}
    for (v, src), im in sorted(by_iv.items()):
        accs = [sum(vs) / len(vs) for vs in im.values()]
        in_b = sum(0.25 <= a <= 0.75 for a in accs)
        yields[f"{v}|{src}"] = dict(
            n_items=len(accs), mean_acc=round(sum(accs) / len(accs), 4),
            in_25_75=in_b, yield_pct=round(100.0 * in_b / len(accs), 1),
            at_0=sum(a == 0 for a in accs), at_1=sum(a == 1 for a in accs),
        )

    comb_tps = round(sum(w.get("tok_per_sec", 0.0) for w in ws), 2)
    mph_tps = round(sum(w.get("batch_metrics", {}).get("mph_think", {}).get("tok_per_sec", 0.0) for w in ws), 2) or comb_tps
    mph_mean = len_stats.get("mph_think|FP16|MATH-Perturb-Hard", {}).get("mean_tok", 2500)
    pilot_6var_60x32_hrs = round((6 * 60 * 32 * mph_mean) / max(mph_tps, 1.0) / 3600.0, 2)
    screen_120x16_hrs = round((120 * 16 * mph_mean) / max(mph_tps, 1.0) / 3600.0, 2)

    summary = dict(
        model_id=MODEL_ID, revision=REVISION, install_info=install_info,
        worker_stats=ws, combined_2xT4_tps=comb_tps, mph_think_2xT4_tps=mph_tps,
        length_and_trunc=len_stats, item_yields=yields,
        forecast=dict(
            mph_mean_tok=mph_mean, mph_tps=mph_tps,
            screen_120x16_total_hrs=screen_120x16_hrs,
            pilot_6var_60x32_total_hrs=pilot_6var_60x32_hrs,
            pilot_per_account_3acc_hrs=round(pilot_6var_60x32_hrs / 3.0, 2),
        ),
        total_seconds=round(time.monotonic() - t0, 2),
    )
    (work_dir / "axisb_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    manifest = dict(
        bundle_hash=BUNDLE_HASH, code_hash=digest(Path(__file__).read_bytes()),
        generations_completed=len(recs), generations_hash=digest(gen_p.read_bytes()),
        summary_hash=digest((work_dir / "axisb_summary.json").read_bytes()),
        total_seconds=summary["total_seconds"],
    )
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("=== STEP 0b AXIS B SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orchestrator", "worker"], default=None)
    ap.add_argument("--snap-dir", default="")
    ap.add_argument("--jobs-json", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    mode = args.mode or ("orchestrator" if globals().get("PACKED_MAIN", False) else "worker")
    if mode == "orchestrator":
        run_orchestrator()
    else:
        run_worker(args.snap_dir, args.jobs_json, args.out_jsonl, args.stats_json, args.seed, args.deadline)


if __name__ == "__main__":
    main()
