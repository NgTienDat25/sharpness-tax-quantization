"""Isolated single-GPU worker for 2xT4 data-parallel FP16 SDPA batched generation.
Spawned via subprocess.Popen with CUDA_VISIBLE_DEVICES set BEFORE CUDA init.
"""
import argparse, gc, hashlib, json, math, os, re, sys, time
from pathlib import Path


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def parse_mmlu_letter(text: str):
    tail = text.split("</think>")[-1] if "</think>" in text else text[-400:]
    # Priority: explicit final answer / boxed / "Answer: (X)" / standalone trailing letter A-J
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?\b",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
        r"####\s*\(?([A-J])\)?\b",
        r"\(([A-J])\)\s*[\.\*]?\s*$",
    ]:
        ms = re.findall(pat, tail, flags=re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    ms = re.findall(r"\b([A-J])\b", tail)
    return ms[-1].upper() if ms else None


def extract_math_boxed(text: str):
    tail = text.split("</think>")[-1] if "</think>" in text else text[-600:]
    # Balanced brace extraction for last \boxed{...}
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
    t = str(s).strip()
    t = t.replace("$", "").replace(",", "").replace(" ", "")
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t)
    t = t.rstrip(".")
    # Canonicalize simple \frac{a}{b} -> a/b
    m = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", t)
    if m:
        t = f"{m.group(1)}/{m.group(2)}"
    # Canonicalize leading zeros on integers (e.g., AIME 045 -> 45)
    if re.fullmatch(r"-?\d+", t):
        t = str(int(t))
    elif re.fullmatch(r"-?\d+\.\d+", t):
        fv = float(t)
        t = str(int(round(fv))) if abs(fv - round(fv)) < 1e-9 else format(fv, ".10g")
    return t


def check_garble(text: str) -> bool:
    if "\ufffd" in text or "NaN" in text[:100]:
        return True
    # Detect degenerate extreme single-char/word loops (>40 consecutive identical chars)
    if re.search(r"(.)\1{40,}", text):
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--jobs-json", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--stats-json", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--deadline", type=float, required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_load0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map={"": 0},
    ).eval()
    load_sec = time.monotonic() - t_load0

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf8"))
    # Sort by prompt length to minimize left-padding waste inside batches
    rendered = []
    for j in jobs:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": j["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=j.get("enable_thinking", True),
        )
        n_tok = len(tok.encode(prompt, add_special_tokens=False))
        rendered.append((n_tok, prompt, j))
    rendered.sort(key=lambda x: (x[0], x[2]["job_id"]))

    total_new_tokens = 0
    total_gen_sec = 0.0
    completed = 0
    nan_or_garble = 0
    oom_retries = 0
    bs = args.batch_size
    eos_set = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    eos_list = sorted(eos_set)

    out_p = Path(args.out_jsonl)
    idx = 0
    with out_p.open("w", encoding="utf8", buffering=1) as fout, torch.inference_mode():
        while idx < len(rendered):
            if time.monotonic() > args.deadline:
                print(f"[worker GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}] hit deadline at {idx}/{len(rendered)}", flush=True)
                break
            chunk = rendered[idx : idx + bs]
            prompts = [c[1] for c in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc.input_ids.shape[1]
            # Deterministic per-batch seed
            bseed = (args.seed + int(digest(chunk[0][2]["job_id"].encode())[:8], 16)) & 0x7FFFFFFF
            torch.manual_seed(bseed)
            torch.cuda.manual_seed_all(bseed)
            t0 = time.monotonic()
            try:
                seq = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.0,
                    use_cache=True,
                    eos_token_id=eos_list,
                    pad_token_id=tok.pad_token_id,
                )
            except torch.cuda.OutOfMemoryError:
                oom_retries += 1
                del enc
                gc.collect()
                torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    print(f"[worker] OOM -> reducing batch_size to {bs}", flush=True)
                    continue
                raise
            dt = time.monotonic() - t0
            total_gen_sec += dt
            for bi, (n_in_real, prompt_txt, job) in enumerate(chunk):
                raw_ids = seq[bi, in_len:].tolist()
                # Strip trailing pad tokens while preserving first EOS
                trimmed = []
                ended = False
                for tid in raw_ids:
                    trimmed.append(tid)
                    if tid in eos_set:
                        ended = True
                        break
                new_tok = len(trimmed)
                total_new_tokens += new_tok
                txt = tok.decode(trimmed, skip_special_tokens=True)
                hit_cap = (new_tok >= args.max_new_tokens) and (not ended)
                has_think_end = "</think>" in txt
                think_chars = len(txt.split("</think>")[0]) if has_think_end else len(txt)
                garble = check_garble(txt)
                if garble:
                    nan_or_garble += 1
                if job["axis"] == "A":
                    parsed = parse_mmlu_letter(txt)
                    correct = (parsed == job["gold"])
                else:
                    parsed_raw = extract_math_boxed(txt)
                    parsed = norm_math(parsed_raw)
                    correct = (parsed is not None and parsed == norm_math(job["gold"]))
                rec = dict(
                    job_id=job["job_id"],
                    variant=job["variant"],
                    axis=job["axis"],
                    item_id=job["item_id"],
                    subtype=job["subtype"],
                    sample=job["sample"],
                    gold=job["gold"],
                    hint_letter=job.get("hint_letter"),
                    hint_tier=job.get("hint_tier"),
                    input_tokens=n_in_real,
                    new_tokens=new_tok,
                    ended=ended,
                    hit_cap=hit_cap,
                    has_think_end=has_think_end,
                    think_chars=think_chars,
                    garble=garble,
                    parsed=parsed,
                    correct=correct,
                    batch_seconds=round(dt, 3),
                    text=txt,
                )
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
            idx += len(chunk)
            del enc, seq
            torch.cuda.empty_cache()
            if completed % (bs * 3) == 0 or idx >= len(rendered):
                tps = total_new_tokens / max(total_gen_sec, 1e-6)
                print(
                    f"[GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}] {completed}/{len(rendered)} "
                    f"({job['variant']}) tok={total_new_tokens} tps={tps:.1f} peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )

    stats = dict(
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        gpu_name=torch.cuda.get_device_name(0),
        load_seconds=round(load_sec, 2),
        gen_seconds=round(total_gen_sec, 2),
        completed=completed,
        planned=len(rendered),
        total_new_tokens=total_new_tokens,
        tok_per_sec=round(total_new_tokens / max(total_gen_sec, 1e-6), 2),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
        final_batch_size=bs,
        oom_retries=oom_retries,
        nan_or_garble=nan_or_garble,
    )
    Path(args.stats_json).write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
