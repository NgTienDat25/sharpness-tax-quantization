"""Isolated single-GPU (or TP) vLLM 0.26.0 worker for 2xT4 (sm_75) DP/TP generation.
Spawned via subprocess.Popen with CUDA_VISIBLE_DEVICES set BEFORE CUDA/vLLM init.
"""
import argparse, gc, hashlib, json, math, os, re, subprocess, sys, time, traceback
from pathlib import Path

CHUNK_REQS = 2


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def query_gpu_name(gpu_id: str) -> str:
    """Query GPU name via nvidia-smi without initializing a CUDA context in parent."""
    ids = [g.strip() for g in str(gpu_id).split(",") if g.strip()]
    if not ids:
        ids = ["0"]
    names = []
    for gid in ids:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", gid],
                capture_output=True, text=True, timeout=10,
            )
            if res.returncode == 0 and res.stdout.strip():
                names.append(res.stdout.strip().splitlines()[0].strip())
        except Exception:
            pass
    return ", ".join(names) if names else "unknown"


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
    if has_think_end:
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


def _extract_braced(s: str, idx: int):
    if idx >= len(s) or s[idx] != "{":
        return None
    depth = 0
    for i in range(idx + 1, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return s[idx + 1:i], i + 1
            depth -= 1
    return None


def _has_top_level_binop(expr: str) -> bool:
    depth = 0
    for i, ch in enumerate(expr):
        if ch in "{(":
            depth += 1
        elif ch in "})":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in "+-":
            if i > 0:
                return True
    return False


def replace_latex_frac(s: str) -> str:
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith(r"\frac", i):
            j = i + 5
            if j < n and s[j] == "{":
                num_res = _extract_braced(s, j)
                if num_res is not None:
                    num_raw, pos1 = num_res
                    den_res = _extract_braced(s, pos1)
                    if den_res is not None:
                        den_raw, pos2 = den_res
                        num = replace_latex_frac(num_raw)
                        den = replace_latex_frac(den_raw)
                        if re.fullmatch(r"-?\d+", num) and re.fullmatch(r"-?\d+", den) and int(den) != 0:
                            ni, di = int(num), int(den)
                            if di < 0:
                                ni, di = -ni, -di
                            g = math.gcd(abs(ni), di)
                            ni //= g
                            di //= g
                            out.append(str(ni) if di == 1 else f"{ni}/{di}")
                        else:
                            if _has_top_level_binop(num) and not (num.startswith("(") and num.endswith(")")):
                                num_fmt = f"({num})"
                            else:
                                num_fmt = num
                            simple_den = bool(re.fullmatch(r"(?:\d+|[A-Za-z]|\\sqrt\{[^{}]+\}|\\pi)", den))
                            if simple_den or (den.startswith("(") and den.endswith(")")):
                                den_fmt = den
                            else:
                                den_fmt = f"({den})"
                            out.append(f"{num_fmt}/{den_fmt}")
                        i = pos2
                        continue
        out.append(s[i])
        i += 1
    return "".join(out)


def norm_math(s):
    if s is None:
        return None
    t = str(s).strip()
    t = t.replace("$", "")
    t = t.replace(r"\,", "").replace(r"\!", "").replace(r"\:", "").replace(r"\;", "")
    t = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", t)
    for _ in range(4):
        nt = re.sub(r"\\(?:text|mathrm|textbf|mbox)\{([^{}]*)\}", r"\1", t)
        if nt == t:
            break
        t = nt
    t = t.strip().rstrip(".")
    m_assign = re.match(r"^(?:[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?|ans|answer)\s*=\s*(.+)$", t, flags=re.IGNORECASE)
    if m_assign and "=" not in m_assign.group(1):
        t = m_assign.group(1).strip()
    t = t.replace(",", "").replace(" ", "")
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    t = re.sub(r"\\frac([0-9])([0-9])", r"\\frac{\1}{\2}", t)
    t = re.sub(r"\\frac([0-9])\{", r"\\frac{\1}{", t)
    t = t.rstrip(".")
    t = replace_latex_frac(t)
    m_frac = re.fullmatch(r"(-?\d+)/(-?\d+)", t)
    if m_frac:
        num_i = int(m_frac.group(1))
        den_i = int(m_frac.group(2))
        if den_i != 0:
            if den_i < 0:
                num_i = -num_i
                den_i = -den_i
            g = math.gcd(abs(num_i), den_i)
            num_i //= g
            den_i //= g
            t = str(num_i) if den_i == 1 else f"{num_i}/{den_i}"
    if re.fullmatch(r"-?\d+", t):
        t = str(int(t))
    elif re.fullmatch(r"-?\d+\.\d+", t):
        fv = float(t)
        t = str(int(round(fv))) if abs(fv - round(fv)) < 1e-9 else format(fv, ".10g")
    return t


def check_garble(text: str) -> bool:
    if "\ufffd" in text or "NaN" in text[:100]:
        return True
    if re.search(r"(.)\1{40,}", text):
        return True
    return False


def _resolve_attention_backend(llm, fallback_label: str) -> str:
    try:
        vcfg = getattr(getattr(llm, "llm_engine", None), "vllm_config", None)
        acfg = getattr(vcfg, "attention_config", None)
        b = getattr(acfg, "backend", None)
        if b is not None:
            return str(getattr(b, "name", b))
    except Exception:
        pass
    return fallback_label


def init_vllm_engine(
    model_dir: str,
    max_model_len: int,
    max_num_seqs: int,
    gpu_util: float,
    tp: int = 1,
):
    """Try initializing vLLM 0.26.0 cleanly on Tesla T4 (sm_75) with attention_config fallback."""
    from vllm import LLM, SamplingParams  # noqa: F401
    attempts = [
        ("auto", None, True),
        ("TRITON_ATTN", "TRITON_ATTN", True),
        ("TRITON_ATTN_NOPC", "TRITON_ATTN", False),
        ("FLEX_ATTENTION", "FLEX_ATTENTION", False),
    ]
    errors = []
    for label, backend, use_pc in attempts:
        t0 = time.monotonic()
        llm = None
        try:
            llm_kwargs = dict(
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
                llm_kwargs["attention_config"] = {"backend": backend}
            llm = LLM(**llm_kwargs)
            # 1-prompt 16-token smoke test to verify kernels actually execute on sm_75
            sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=16, seed=42)
            out = llm.generate(["Hello, 2 + 2 ="], sp, use_tqdm=False)
            assert len(out) == 1 and len(out[0].outputs[0].token_ids) > 0
            resolved = _resolve_attention_backend(llm, label)
            return llm, label, resolved, round(time.monotonic() - t0, 2), errors
        except Exception as exc:
            tb = traceback.format_exc()[-1200:]
            print(f"[vLLM worker GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}] backend={label} FAILED: {exc}\n{tb}", flush=True)
            errors.append(dict(backend=label, use_prefix_caching=use_pc, error=str(exc), tail_tb=tb))
            if llm is not None:
                try:
                    getattr(getattr(getattr(llm, "llm_engine", None), "engine_core", None), "shutdown", lambda: None)()
                except Exception:
                    pass
                del llm
                llm = None
            gc.collect()
            if "torch" in sys.modules:
                try:
                    torch_mod = sys.modules["torch"]
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()
                except Exception:
                    pass
    return None, None, None, 0.0, errors


def _format_chat_prompt(tok, content: str, enable_thinking: bool) -> str:
    msgs = [{"role": "user", "content": content}]
    tpl = getattr(tok, "chat_template", None)
    if tpl:
        tpl_str = tpl if isinstance(tpl, str) else str(tpl)
        if "enable_thinking" in tpl_str:
            try:
                return tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                pass
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
    try:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--jobs-json", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--stats-json", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=24)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--deadline", type=float, required=True)
    args = ap.parse_args()

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpu_name = query_gpu_name(gpu_id)

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf8"))
    req_ids = [j["req_id"] for j in jobs]
    assert len(set(req_ids)) == len(req_ids), (
        f"Duplicate req_id detected in jobs ({len(req_ids) - len(set(req_ids))} duplicates); "
        "unique req_id is required for seed independence"
    )
    planned = sum(int(j.get("n_samples", 1)) for j in jobs)

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)

    llm, backend_used, resolved_backend, load_sec, init_errors = init_vllm_engine(
        args.model_dir, args.max_model_len, args.max_num_seqs, args.gpu_util, tp=args.tp
    )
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

    print(
        f"[GPU={gpu_id}] vLLM READY backend={backend_used} (resolved={resolved_backend}) load={load_sec:.1f}s ({gpu_name})",
        flush=True,
    )

    # Jobs are grouped by batch_tag so we flush outputs & timings per batch cleanly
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

    out_p = Path(args.out_jsonl)
    with out_p.open("w", encoding="utf8", buffering=1) as fout:
        for tag, bjobs in batches:
            if aborted_on_deadline:
                break
            b_tok = 0
            b_cnt = 0
            b_sec = 0.0
            for c0 in range(0, len(bjobs), CHUNK_REQS):
                if time.monotonic() > args.deadline:
                    aborted_on_deadline = True
                    print(
                        f"[GPU={gpu_id}] hit deadline before batch={tag} chunk={c0} ({completed}/{planned})",
                        flush=True,
                    )
                    break
                cjobs = bjobs[c0 : c0 + CHUNK_REQS]
                prompts = []
                params = []
                in_lens = []
                for j in cjobs:
                    eth = bool(j.get("enable_thinking", True))
                    prompt = _format_chat_prompt(tok, j["prompt"], eth)
                    n_in = len(tok.encode(prompt, add_special_tokens=False))
                    prompts.append(prompt)
                    in_lens.append(n_in)
                    jseed = (args.seed + int(digest(j["req_id"].encode())[:8], 16)) & 0x7FFFFFFF
                    # Leave safe margin inside max_model_len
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
                total_gen_sec += dt
                b_sec += dt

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
                c_tps = total_new_tokens / max(total_gen_sec, 1e-6)
                print(
                    f"[GPU={gpu_id}] batch={tag} chunk={c0 + len(cjobs)}/{len(bjobs)} "
                    f"done={completed}/{planned} chunk_dt={dt:.1f}s cum_tps={c_tps:.1f} tok/s",
                    flush=True,
                )

            if b_cnt > 0:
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

    stats = dict(
        gpu=gpu_id,
        gpu_name=gpu_name,
        engine="vllm",
        backend_used=backend_used,
        resolved_attention_backend=resolved_backend,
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
    print(f"[GPU={gpu_id}] FINISHED {completed}/{planned} gens | {stats['tok_per_sec']} tok/s", flush=True)


if __name__ == "__main__":
    main()
