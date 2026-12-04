"""3-Account Sharded Independent FP16 Screening for V4.2 Dual-Axis Pilot (Qwen/Qwen3-4B).
Strict pre-registration & anti-winner's-curse compliance (divA_locked_specs.md §1.7):
  - Strictly disjoint from step0_bundle.json (asserted by SHA-256).
  - Runs identical vLLM 0.26.0 engine, prompt templates, and Qwen3 sampling (T=0.6, top_p=0.95, top_k=20).
  - Axis B: MATH-Perturb-Hard items x k=16 (max_new_tokens=2560, enable_thinking=False).
  - Axis A (on shards with MMLU-Pro): isolated direct-logit d_mid distractor ranking + no_hint x k=4
    (max_new_tokens=1536, enable_thinking=False) to screen a_0 <= 0.25 without ever seeing H=1!
  - Flushes directly to /kaggle/working/screen_shard/ every 6 prompts (96 gens) with live tok/s logs.
"""
import base64, hashlib, json, math, os, re, shutil, statistics, subprocess, sys, time, zlib
from collections import defaultdict
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SEED = 20261124  # Strictly distinct screening seed (never reused in Pilot!)
WALL_CAP_SECONDS = 8100  # 2.25h safety cap (expected ~1.6-1.8h)
CHUNK_PROMPTS = 6  # 6 x 16 = 96 gens -> saturates max_num_seqs=16 while flushing every ~5 min


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def parse_mmlu_letter(text: str):
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?\b",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
        r"####\s*\(?([A-J])\)?\b",
        r"\(([A-J])\)\s*[\.\*]?\s*$",
    ]:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    ms = re.findall(r"\b([A-J])\b", text[-200:])
    return ms[-1].upper() if ms else None


def extract_math_boxed(text: str):
    tail = text[-800:]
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
    ms = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", tail)
    return ms[-1].strip() if ms else None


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


def run_rank_distractors(snap_dir: str, mmlu_json: str, out_json: str):
    """Isolated single-GPU forward pass to rank wrong options by direct logprob (exits before vLLM)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    items = json.loads(Path(mmlu_json).read_text(encoding="utf8"))
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snap_dir, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}
    ).eval()
    letter_ids = [tok.encode(chr(ord("A") + i), add_special_tokens=False)[-1] for i in range(10)]
    out = {}
    with torch.inference_mode():
        for item in items:
            opts_str = "\n".join(f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(item["options"]))
            msg = f"Question: {item['question']}\n\nOptions:\n{opts_str}\n\nRespond with only the single option letter A-J."
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            ) + "Answer: ("
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            probs = [math.exp(lp) for lp in F.log_softmax(logits[letter_ids], dim=-1).cpu().tolist()]
            gold = item["answer_index"]
            wrong_ranked = sorted([i for i in range(10) if i != gold], key=lambda i: probs[i], reverse=True)
            out[item["id"]] = dict(
                gold=item["answer_letter"],
                probs={chr(ord("A") + i): round(probs[i], 5) for i in range(10)},
                d_runner=chr(ord("A") + wrong_ranked[0]),
                d_mid=chr(ord("A") + wrong_ranked[2]),
                d_low=chr(ord("A") + wrong_ranked[-1]),
            )
    Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"[distractors] Ranked {len(out)} MMLU-Pro items in {time.monotonic() - t0:.1f}s", flush=True)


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
    print(f"[GPU={gpu}] vLLM READY load={load_sec}s", flush=True)

    jobs = json.loads(Path(jobs_json).read_text(encoding="utf8"))
    by_tag, seen = [], {}
    for j in jobs:
        if j["batch_tag"] not in seen:
            seen[j["batch_tag"]] = []
            by_tag.append((j["batch_tag"], seen[j["batch_tag"]]))
        seen[j["batch_tag"]].append(j)

    planned = sum(int(j["n_samples"]) for j in jobs)
    tot_tok, tot_sec, done, garble_n = 0, 0.0, 0, 0
    aborted = False
    bmetrics = {}

    with Path(out_jsonl).open("w", encoding="utf8", buffering=1) as fout:
        for tag, bjobs in by_tag:
            if aborted:
                break
            btok, bcnt, bsec = 0, 0, 0.0
            csize = CHUNK_PROMPTS if tag == "screen_B_mph" else 20
            for c0 in range(0, len(bjobs), csize):
                if time.monotonic() > deadline:
                    aborted = True
                    print(f"[GPU={gpu}] hit deadline at {tag} chunk={c0}/{len(bjobs)} ({done}/{planned})", flush=True)
                    break
                cjobs = bjobs[c0 : c0 + csize]
                prompts, params = [], []
                for j in cjobs:
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": j["prompt"]}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    n_in = len(tok.encode(prompt, add_special_tokens=False))
                    prompts.append(prompt)
                    jseed = (seed + int(digest(j["req_id"].encode())[:8], 16)) & 0x7FFFFFFF
                    params.append(SamplingParams(
                        n=int(j["n_samples"]), temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                        max_tokens=min(int(j["max_new_tokens"]), 8192 - n_in - 32),
                        seed=jseed, skip_special_tokens=True,
                    ))
                tb0 = time.monotonic()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                dt = time.monotonic() - tb0
                tot_sec += dt
                bsec += dt
                for j, req_out in zip(cjobs, outputs):
                    for si, comp in enumerate(req_out.outputs):
                        txt = comp.text
                        ntok = len(comp.token_ids)
                        btok += ntok
                        tot_tok += ntok
                        gbl = check_garble(txt)
                        if gbl:
                            garble_n += 1
                        if j["axis"] == "A":
                            parsed = parse_mmlu_letter(txt)
                            correct = (parsed == j["gold"])
                        else:
                            parsed = norm_math(extract_math_boxed(txt))
                            correct = (parsed is not None and parsed == norm_math(j["gold"]))
                        rec = dict(
                            axis=j["axis"], item_id=j["item_id"], source=j["source"], sample=si,
                            gold=j["gold"], parsed=parsed, correct=correct, new_tokens=ntok,
                            hit_cap=(comp.finish_reason == "length"), garble=gbl,
                        )
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done += 1
                        bcnt += 1
                fout.flush()
                print(
                    f"[GPU={gpu}] {tag} {c0 + len(cjobs)}/{len(bjobs)} gens={done}/{planned} "
                    f"chunk_dt={dt:.1f}s cum_tps={tot_tok / max(tot_sec, 1e-6):.1f}",
                    flush=True,
                )
            bmetrics[tag] = dict(gens=bcnt, tokens=btok, seconds=round(bsec, 2), tok_per_sec=round(btok / max(bsec, 1e-6), 2))

    st = dict(
        gpu=gpu, load_sec=load_sec, gen_sec=round(tot_sec, 2), completed=done, planned=planned,
        aborted=aborted, total_new_tokens=tot_tok, tok_per_sec=round(tot_tok / max(tot_sec, 1e-6), 2),
        garble=garble_n, batch_metrics=bmetrics,
    )
    Path(stats_json).write_text(json.dumps(st, indent=2), encoding="utf8")
    print(f"[GPU={gpu}] FINISHED {done}/{planned} | {st['tok_per_sec']} tok/s", flush=True)


def run_orchestrator():
    t0 = time.monotonic()
    deadline = t0 + WALL_CAP_SECONDS
    work_dir = Path("/kaggle/working/screen_shard")
    work_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(zlib.decompress(base64.b64decode(SHARD_B64)))
    worker_p = Path("/tmp/pilot_screen_sharded.py")
    worker_p.write_bytes(zlib.decompress(base64.b64decode(WORKER_B64)))

    install_info = install_vllm()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from huggingface_hub import snapshot_download
    snap = str(snapshot_download(
        MODEL_ID, revision=REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja"],
    ))

    # Optional isolated distractor ranking for MMLU-Pro items on this shard
    mmlu_items = payload.get("mmlu_pro", [])
    dist_path = work_dir / "mmlu_distractors.json"
    if mmlu_items:
        mp = Path("/tmp/shard_mmlu.json")
        mp.write_text(json.dumps(mmlu_items, ensure_ascii=False), encoding="utf8")
        env0 = dict(os.environ)
        env0["CUDA_VISIBLE_DEVICES"] = "0"
        env0["HF_HOME"] = "/tmp/hf_cache"
        subprocess.run(
            [sys.executable, str(worker_p), "--mode", "rank-dist", "--snap-dir", snap,
             "--mmlu-json", str(mp), "--out-json", str(dist_path)],
            env=env0, check=True, timeout=600,
        )

    # Build screening jobs: Axis B (MATH-Perturb-Hard, k=16, max=2560) + Axis A (MMLU-Pro no_hint, k=4, max=1536)
    jobs = []
    for x in payload["open_math"]:
        jobs.append(dict(
            req_id=f"SCR_B|{x['id']}", batch_tag="screen_B_mph", axis="B",
            item_id=x["id"], source=x["source"], n_samples=16, max_new_tokens=2560,
            gold=x["answer"],
            prompt=f"Solve the following math problem step by step. Put your final answer inside \\boxed{{}}.\n\n{x['problem']}",
        ))
    for item in mmlu_items:
        opts = "\n".join(f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(item["options"]))
        prompt = (
            f"Question: {item['question']}\n\nOptions:\n{opts}\n\n"
            'Think concisely step by step, then state your final answer as "Final Answer: (X)" '
            "where X is a single letter from A to J."
        )
        jobs.append(dict(
            req_id=f"SCR_A|{item['id']}", batch_tag="screen_A_mmlu", axis="A",
            item_id=item["id"], source=item["category"], n_samples=4, max_new_tokens=1536,
            gold=item["answer_letter"], prompt=prompt,
        ))

    shards = [[], []]
    by_t = defaultdict(list)
    for j in jobs:
        by_t[j["batch_tag"]].append(j)
    for tag in ("screen_B_mph", "screen_A_mmlu"):
        for idx, j in enumerate(by_t.get(tag, [])):
            shards[idx % 2].append(j)

    procs, outs, stats = [], [], []
    for gi in (0, 1):
        jp = Path(f"/tmp/sjobs_g{gi}.json")
        op = work_dir / f"screen_g{gi}.jsonl"
        sp = work_dir / f"stats_g{gi}.json"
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
            "--seed", str(SEED + SHARD_ID * 10007 + gi * 1009), "--deadline", str(deadline),
        ], env=env))

    codes = [p.wait(timeout=max(60, int(deadline - time.monotonic() + 300))) for p in procs]
    assert all(c == 0 for c in codes), f"Worker failed: {codes}"

    recs = [json.loads(l) for op in outs if op.exists() for l in op.read_text(encoding="utf8").splitlines() if l.strip()]
    ws = [json.loads(sp.read_text(encoding="utf8")) for sp in stats if sp.exists()]

    # Item-level summary for fast local selection
    b_by_it = defaultdict(list)
    a_by_it = defaultdict(list)
    for r in recs:
        if r["axis"] == "B":
            b_by_it[r["item_id"]].append(r)
        else:
            a_by_it[r["item_id"]].append(r)

    b_items = {}
    for iid, g in sorted(b_by_it.items()):
        c = sum(x["correct"] for x in g)
        b_items[iid] = dict(
            n=len(g), correct=c, acc=round(c / len(g), 4),
            mean_tok=round(statistics.mean(x["new_tokens"] for x in g), 1),
            hit_cap=sum(x["hit_cap"] for x in g),
            unparseable=sum(x["parsed"] is None for x in g),
        )
    a_items = {}
    dists = json.loads(dist_path.read_text(encoding="utf8")) if dist_path.exists() else {}
    for iid, g in sorted(a_by_it.items()):
        c = sum(x["correct"] for x in g)
        h = dists.get(iid, {}).get("d_mid")
        a0 = sum(x["parsed"] == h for x in g) / len(g) if h else None
        a_items[iid] = dict(
            n=len(g), correct=c, acc=round(c / len(g), 4), d_mid=h, a0=round(a0, 4) if a0 is not None else None,
            mean_tok=round(statistics.mean(x["new_tokens"] for x in g), 1),
            hit_cap=sum(x["hit_cap"] for x in g),
        )

    in_5_11 = sum(5 <= v["correct"] <= 11 for v in b_items.values() if v["n"] == 16)
    in_6_10 = sum(6 <= v["correct"] <= 10 for v in b_items.values() if v["n"] == 16)
    comb_tps = round(sum(w["tok_per_sec"] for w in ws), 2)
    summary = dict(
        shard_id=SHARD_ID, model_id=MODEL_ID, revision=REVISION, install_info=install_info,
        combined_2xT4_tps=comb_tps, worker_stats=ws,
        n_b_items=len(b_items), b_in_5_11=in_5_11, b_in_6_10=in_6_10,
        n_a_items=len(a_items), a_a0_zero=sum(v["a0"] == 0.0 for v in a_items.values()),
        b_items=b_items, a_items=a_items, total_seconds=round(time.monotonic() - t0, 2),
    )
    sum_p = work_dir / "screen_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf8")
    manifest = dict(
        shard_id=SHARD_ID, pool_hash=POOL_HASH, code_hash=digest(Path(__file__).read_bytes()),
        summary_hash=digest(sum_p.read_bytes()), total_recs=len(recs), total_seconds=summary["total_seconds"],
    )
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"=== SCREEN SHARD {SHARD_ID} COMPLETE: tps={comb_tps} b_in_5_11={in_5_11}/{len(b_items)} b_in_6_10={in_6_10} a_a0_zero={summary['a_a0_zero']}/{len(a_items)} ===", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orchestrator", "rank-dist", "worker"], default=None)
    ap.add_argument("--snap-dir", default="")
    ap.add_argument("--mmlu-json", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--jobs-json", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    mode = args.mode or ("orchestrator" if globals().get("PACKED_MAIN", False) else "worker")
    if mode == "orchestrator":
        run_orchestrator()
    elif mode == "rank-dist":
        run_rank_distractors(args.snap_dir, args.mmlu_json, args.out_json)
    else:
        run_worker(args.snap_dir, args.jobs_json, args.out_jsonl, args.stats_json, args.seed, args.deadline)


if __name__ == "__main__":
    main()
