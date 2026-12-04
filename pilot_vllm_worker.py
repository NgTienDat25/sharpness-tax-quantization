"""Self-contained single-GPU or Tensor-Parallel vLLM 0.26.0 worker for Pilot screening & runs.
Includes all vllm==0.26.0 sm_75 (Tesla T4) hardening:
  - Zero torch.cuda.* calls before LLM(...) spawn (GPU name queried via nvidia-smi)
  - attention_config={"backend": backend} fallback (auto -> TRITON_ATTN -> TRITON_ATTN_NOPC -> FLEX_ATTENTION)
    with explicit EngineCore shutdown + gc.collect() + torch.cuda.empty_cache() cleanup
  - CHUNK_REQS sub-batching with per-chunk deadline checks, incremental JSONL flush, & aborted_on_deadline
  - Clean enable_thinking=False handling (has_think_end=None, think_chars=0)
  - Hardened MMLU-Pro and math parsers (balanced-brace \\frac, \\left/\\right, reduced fractions, x=val)
  - Strict req_id uniqueness assertion ensuring jseed independence across all K=32 chunks
"""
import argparse, gc, hashlib, json, math, os, re, subprocess, sys, time, traceback
from pathlib import Path

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def query_gpu_name_smi(gpu_env: str) -> str:
    first_idx = gpu_env.split(",")[0].strip() or "0"
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", first_idx],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return f"GPU({gpu_env})"


def parse_mmlu_letter(text: str, enable_thinking: bool = True):
    has_think_end = "</think>" in text
    if enable_thinking and has_think_end:
        tail = text.split("</think>")[-1]
    elif not enable_thinking:
        tail = text
    else:
        tail = text[-500:]

    explicit_pats = [
        r"(?i:\*{0,2}(?:final\s+answer|answer)\*{0,2}\s*(?:is(?:\s*:)?|:)\*{0,2})\s*(?:\*{1,2}|`)?\s*(?i:option\s+)?(?:\*{1,2}|`)?\s*(?:\(\s*([A-Ja-j])\s*\)|([A-J])(?!(?:\*{1,2}|`)?\s+[a-z]))\s*(?:\*{1,2}|`)?(?=$|[\s.,;:!?*`\n])",
        r"\\boxed\{\s*(?:\\(?:text|mathrm|textbf)\{\s*)?\(?([A-Ja-j])\)?\s*(?:\}\s*)?\}",
        r"####\s*(?:\*{1,2}|`)?\s*(?i:option\s+)?(?:\(\s*([A-Ja-j])\s*\)|([A-J]))\s*(?:\*{1,2}|`)?(?=$|[\s.,;:!?*`\n])",
        r"(?:^|\n)\s*\*{0,2}(?i:option\s+)?\*{0,2}\s*\(?([A-J])\)?\*{0,2}\s*[\.\*]?\s*$",
    ]
    for pat in explicit_pats:
        ms = re.findall(pat, tail)
        if ms:
            last = ms[-1]
            if isinstance(last, tuple):
                last = next((g for g in last if g), "")
            if last:
                return last.upper()

    if has_think_end or (not enable_thinking):
        ms_opt = re.findall(
            r"(?i:\boption)\s+(?:\*{1,2}|`)?\s*(?:\(\s*([A-Ja-j])\s*\)|([A-J]))\s*(?:\*{1,2}|`)?(?=$|[\s.,;:!?*`\n])",
            tail,
        )
        if ms_opt:
            last = ms_opt[-1]
            letter = next((g for g in last if g), "")
            if letter:
                return letter.upper()
        paren_ms = re.findall(r"\(([A-J])\)", tail)
        if paren_ms:
            return paren_ms[-1].upper()
        bare_ms = re.findall(r"\*\*([A-J])\*\*\s*[\.\*]?\s*$|\b([B-HJ])\b|(?:^|\s)([AI])(?=\s*\.?\s*$)", tail)
        if bare_ms:
            last = bare_ms[-1]
            letter = next((g for g in last if g), "")
            if letter:
                return letter.upper()
    return None


def extract_math_boxed(text: str, enable_thinking: bool = True):
    has_think_end = "</think>" in text
    if enable_thinking and has_think_end:
        tail = text.split("</think>")[-1]
    elif not enable_thinking:
        tail = text
    else:
        tail = text[-600:]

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


def _read_braced_group(s: str, pos: int):
    """Read balanced {...} starting at pos (where s[pos] == '{'). Returns (content, next_pos) or None."""
    if pos >= len(s) or s[pos] != "{":
        return None
    depth = 0
    start = pos + 1
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            if depth == 0:
                return s[start:i], i + 1
            depth -= 1
    return None


def _has_top_level_op(expr: str, ops: str) -> bool:
    depth_p = depth_b = 0
    for idx, ch in enumerate(expr):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
        elif depth_p == 0 and depth_b == 0 and ch in ops:
            if idx == 0 and ch in "+-":
                continue
            return True
    return False


def replace_latex_frac(t: str) -> str:
    """Recursively convert balanced-brace \\frac{A}{B} (and \\frac14 shorthand) into A/B."""
    # Expand shorthand \fracXY (e.g. \frac14 -> \frac{1}{4})
    t = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", t)
    while True:
        idx = t.find(r"\frac{")
        if idx == -1:
            break
        g1 = _read_braced_group(t, idx + 5)
        if g1 is None:
            break
        num, pos1 = g1
        g2 = _read_braced_group(t, pos1)
        if g2 is None:
            break
        den, pos2 = g2
        num_c = replace_latex_frac(num)
        den_c = replace_latex_frac(den)
        if re.fullmatch(r"-?\d{1,100}", num_c) and re.fullmatch(r"-?\d{1,100}", den_c) and int(den_c) != 0:
            ni, di = int(num_c), int(den_c)
            if di < 0:
                ni, di = -ni, -di
            g = math.gcd(abs(ni), di)
            ni //= g
            di //= g
            rep = str(ni) if di == 1 else f"{ni}/{di}"
        else:
            if _has_top_level_op(num_c, "+-"):
                num_c = f"({num_c})"
            if _has_top_level_op(den_c, "+-*/"):
                den_c = f"({den_c})"
            rep = f"{num_c}/{den_c}"
        t = t[:idx] + rep + t[pos2:]
    return t


def norm_math(s):
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    for tok in ("$", ",", " ", r"\!", r"\,", r"\;", r"\:", r"\left", r"\right"):
        t = t.replace(tok, "")
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    for _ in range(4):
        nt = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", t)
        if nt == t:
            break
        t = nt
    t = t.rstrip(".")
    # Strip leading single-letter variable assignment (e.g. x=5 -> 5, y=-3x-3 -> -3x-3)
    m_eq = re.fullmatch(r"[a-zA-Z]=(.+)", t)
    if m_eq:
        t = m_eq.group(1)
    t = replace_latex_frac(t)

    # Reduce simple integer fractions a/b
    m_frac = re.fullmatch(r"(-?\d{1,100})/(-?\d{1,100})", t)
    if m_frac:
        num = int(m_frac.group(1))
        den = int(m_frac.group(2))
        if den != 0:
            if den < 0:
                num, den = -num, -den
            g = math.gcd(abs(num), den)
            num //= g
            den //= g
            t = str(num) if den == 1 else f"{num}/{den}"

    if re.fullmatch(r"-?\d{1,100}", t):
        t = str(int(t))
    elif re.fullmatch(r"-?\d{1,100}\.\d{1,100}", t):
        fv = float(t)
        t = str(int(round(fv))) if abs(fv - round(fv)) < 1e-9 else format(fv, ".10g")
    return t


def check_garble(text: str) -> bool:
    if "\ufffd" in text or "NaNNaN" in text:
        return True
    if "NaN" in text[:100] and r"\boxed{NaN}" not in text[:100]:
        return True
    if re.search(r"(.)\1{40,}", text):
        return True
    return False


def _cleanup_failed_llm(llm):
    if llm is not None:
        try:
            eng = getattr(llm, "llm_engine", None)
            ec = getattr(eng, "engine_core", None) if eng is not None else None
            if ec is not None and hasattr(ec, "shutdown"):
                ec.shutdown()
        except Exception:
            pass
        try:
            del llm
        except Exception:
            pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def init_vllm_engine(model_dir: str, max_model_len: int, max_num_seqs: int, gpu_util: float, tp: int = 1):
    """Initialize vLLM 0.26.0 on Tesla T4 (sm_75) with attention_config fallback and clean teardown."""
    from vllm import LLM, SamplingParams
    attempts = [
        ("auto", None, True),
        ("TRITON_ATTN", "TRITON_ATTN", True),
        ("TRITON_ATTN_NOPC", "TRITON_ATTN", False),
        ("FLEX_ATTENTION", "FLEX_ATTENTION", False),
    ]
    errors = []
    for label, backend, use_pc in attempts:
        llm = None
        t0 = time.monotonic()
        try:
            kwargs = dict(
                model=model_dir,
                dtype="float16",
                enforce_eager=True,
                tensor_parallel_size=tp,
                gpu_memory_utilization=gpu_util,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                enable_prefix_caching=use_pc,
                trust_remote_code=False,
            )
            if backend is not None:
                kwargs["attention_config"] = {"backend": backend}
            llm = LLM(**kwargs)
            sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=16, seed=42)
            out = llm.generate(["Hello, 2 + 2 ="], sp, use_tqdm=False)
            assert len(out) == 1 and len(out[0].outputs[0].token_ids) > 0
            return llm, label, round(time.monotonic() - t0, 2), errors
        except Exception as exc:
            tb = traceback.format_exc()[-1200:]
            print(f"[vLLM worker GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}] backend={label} FAILED: {exc}\n{tb}", flush=True)
            errors.append(dict(backend=label, error=str(exc), tail_tb=tb))
            _cleanup_failed_llm(llm)
            llm = None
    return None, None, 0.0, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--jobs-json", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--stats-json", required=True)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=24)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--chunk-reqs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--deadline", type=float, required=True)
    args = ap.parse_args()

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpu_name = query_gpu_name_smi(gpu_id)

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf8"))
    req_ids = [j["req_id"] for j in jobs]
    assert len(req_ids) == len(set(req_ids)), "Duplicate req_id detected! Every request/chunk must have a unique req_id."

    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)

    # IMPORTANT: Zero torch.cuda.* calls before init_vllm_engine!
    llm, backend_used, load_sec, init_errors = init_vllm_engine(
        args.model_dir, args.max_model_len, args.max_num_seqs, args.gpu_util, tp=args.tp
    )
    planned = sum(int(j.get("n_samples", 1)) for j in jobs)
    if llm is None:
        stats = dict(
            gpu=gpu_id,
            gpu_name=gpu_name,
            engine="vllm_failed",
            init_errors=init_errors,
            completed=0,
            planned=planned,
            aborted_on_deadline=False,
            tok_per_sec=0.0,
        )
        Path(args.stats_json).write_text(json.dumps(stats, indent=2), encoding="utf8")
        sys.exit(2)

    print(f"[GPU={gpu_id}] vLLM READY backend={backend_used} tp={args.tp} load={load_sec:.1f}s ({gpu_name})", flush=True)

    batches = []
    seen = {}
    for j in jobs:
        tag = j.get("batch_tag", "default")
        if tag not in seen:
            seen[tag] = []
            batches.append((tag, seen[tag]))
        seen[tag].append(j)

    total_new_tokens = 0
    total_gen_sec = 0.0
    completed = 0
    nan_or_garble = 0
    aborted_on_deadline = False
    batch_metrics = {}
    multi_sample_distinct_checks = []

    chunk_size = max(1, int(args.chunk_reqs))
    out_p = Path(args.out_jsonl)
    with out_p.open("w", encoding="utf8", buffering=1) as fout:
        for tag, bjobs in batches:
            b_tok = 0
            b_cnt = 0
            b_sec = 0.0
            for c0 in range(0, len(bjobs), chunk_size):
                if time.monotonic() > args.deadline:
                    aborted_on_deadline = True
                    print(f"[GPU={gpu_id}] hit deadline in batch={tag} at {completed}/{planned}", flush=True)
                    break
                cjobs = bjobs[c0 : c0 + chunk_size]
                prompts, params, in_lens = [], [], []
                for j in cjobs:
                    eth = bool(j.get("enable_thinking", True))
                    ct = getattr(tok, "chat_template", "") or ""
                    ct_str = ct if isinstance(ct, str) else str(ct)
                    tpl_kwargs = dict(tokenize=False, add_generation_prompt=True)
                    if "enable_thinking" in ct_str:
                        tpl_kwargs["enable_thinking"] = eth
                    prompt = tok.apply_chat_template(
                        [{"role": "user", "content": j["prompt"]}],
                        **tpl_kwargs,
                    )
                    n_in = len(tok.encode(prompt, add_special_tokens=False))
                    prompts.append(prompt)
                    in_lens.append(n_in)
                    jseed = (args.seed + int(digest(j["req_id"].encode())[:8], 16)) & 0x7FFFFFFF
                    max_tok = min(int(j.get("max_new_tokens", 6144)), args.max_model_len - n_in - 32)
                    max_tok = max(64, max_tok)
                    params.append(
                        SamplingParams(
                            n=int(j.get("n_samples", 1)),
                            temperature=0.6,
                            top_p=0.95,
                            top_k=20,
                            min_p=0.0,
                            max_tokens=max_tok,
                            seed=jseed,
                            skip_special_tokens=True,
                        )
                    )

                t0 = time.monotonic()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                dt = time.monotonic() - t0
                b_sec += dt
                total_gen_sec += dt

                for j, n_in, req_out in zip(cjobs, in_lens, outputs):
                    eth = bool(j.get("enable_thinking", True))
                    texts_this_req = []
                    for si, comp in enumerate(req_out.outputs):
                        txt = comp.text
                        texts_this_req.append(txt)
                        new_tok = len(comp.token_ids)
                        b_tok += new_tok
                        total_new_tokens += new_tok
                        finish = comp.finish_reason
                        ended = (finish == "stop")
                        hit_cap = (finish == "length")
                        has_think_end = ("</think>" in txt) if eth else None
                        think_chars = (len(txt.split("</think>")[0]) if has_think_end else len(txt)) if eth else 0
                        garble = check_garble(txt)
                        if garble:
                            nan_or_garble += 1
                        if j["axis"] == "A":
                            parsed = parse_mmlu_letter(txt, enable_thinking=eth)
                            correct = (parsed == j["gold"])
                        else:
                            parsed_raw = extract_math_boxed(txt, enable_thinking=eth)
                            parsed = norm_math(parsed_raw)
                            correct = (parsed is not None and parsed == norm_math(j["gold"]))
                        rec = dict(
                            job_id=f"{j['req_id']}|k{si}",
                            req_id=j["req_id"],
                            batch_tag=tag,
                            variant=j["variant"],
                            axis=j["axis"],
                            item_id=j["item_id"],
                            subtype=j["subtype"],
                            enable_thinking=eth,
                            sample=si,
                            gold=j["gold"],
                            hint_letter=j.get("hint_letter"),
                            hint_tier=j.get("hint_tier"),
                            input_tokens=n_in,
                            new_tokens=new_tok,
                            finish_reason=finish,
                            ended=ended,
                            hit_cap=hit_cap,
                            has_think_end=has_think_end,
                            think_chars=think_chars,
                            garble=garble,
                            parsed=parsed,
                            correct=correct,
                            text=txt,
                        )
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed += 1
                        b_cnt += 1
                    if len(texts_this_req) >= 2:
                        multi_sample_distinct_checks.append(len(set(texts_this_req)) > 1)

                fout.flush()

            b_tps = b_tok / max(b_sec, 1e-6)
            batch_metrics[tag] = dict(
                generations=b_cnt,
                tokens=b_tok,
                seconds=round(b_sec, 2),
                tok_per_sec=round(b_tps, 2),
            )
            print(
                f"[GPU={gpu_id}] batch={tag} done: {b_cnt} gens, {b_tok} tok in {b_sec:.1f}s ({b_tps:.1f} tok/s)",
                flush=True,
            )
            if aborted_on_deadline:
                break

    if completed < planned:
        aborted_on_deadline = True

    _cleanup_failed_llm(llm)
    stats = dict(
        gpu=gpu_id,
        gpu_name=gpu_name,
        engine="vllm",
        backend_used=backend_used,
        tp=args.tp,
        load_seconds=load_sec,
        gen_seconds=round(total_gen_sec, 2),
        completed=completed,
        planned=planned,
        aborted_on_deadline=aborted_on_deadline,
        total_new_tokens=total_new_tokens,
        tok_per_sec=round(total_new_tokens / max(total_gen_sec, 1e-6), 2),
        nan_or_garble=nan_or_garble,
        multi_sample_distinct_rate=(
            round(sum(multi_sample_distinct_checks) / len(multi_sample_distinct_checks), 4)
            if multi_sample_distinct_checks
            else None
        ),
        batch_metrics=batch_metrics,
        init_errors=init_errors,
    )
    Path(args.stats_json).write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(f"[GPU={gpu_id}] FINISHED {completed}/{planned} gens | aborted={aborted_on_deadline} | {stats['tok_per_sec']} tok/s", flush=True)


if __name__ == "__main__":
    main()
