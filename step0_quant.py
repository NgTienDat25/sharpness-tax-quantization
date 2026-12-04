"""Phase 0-2 of V4.2 Step 0:
1. Environment, GPU, disk, and vLLM/package inventory.
2. Load pinned Qwen/Qwen3-4B (FP16) + WikiText-2 (128x2048 calib, 64x512 test) + C4-val (64x512 out-of-calib).
3. Exact layerwise PyTorch fake-quantization (RTN-4, RTN-3, GPTQ-4 g128, GPTQ-3 g128, RadFlip-3).
4. Exact full-vocab D_KL(P_FP16 || P_theta) on C4-val (primary) & WikiText-2 (in-calib), PPL, Hessian cross-terms.
5. MMLU-Pro distractor logprob ranking (D_runner, D_mid, D_low) & save GPTQ-3 fake-quant FP16 checkpoint.
"""
import gc, gzip, hashlib, importlib.metadata, importlib.util, json, math, os, shutil, time, urllib.request
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
WIKI_TRAIN_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"
WIKI_TEST_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
C4_VAL_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
SEED = 20261123


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def download_file(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-step0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    return dest


def read_parquet_texts(path: Path):
    try:
        import pyarrow.parquet as pq
        tbl = pq.read_table(path, columns=["text"])
        return [t for t in tbl.column("text").to_pylist() if isinstance(t, str)]
    except Exception:
        import pandas as pd
        df = pd.read_parquet(path)
        return [t for t in df["text"].tolist() if isinstance(t, str)]


def build_token_chunks(tok, texts, n_chunks, seqlen):
    import torch
    chunks = []
    buf = []
    for t in texts:
        t = t.strip()
        if not t:
            continue
        ids = tok.encode(t + "\n\n", add_special_tokens=False)
        buf.extend(ids)
        while len(buf) >= seqlen and len(chunks) < n_chunks:
            chunks.append(buf[:seqlen])
            buf = buf[seqlen:]
        if len(chunks) >= n_chunks:
            break
    assert len(chunks) == n_chunks, f"Only got {len(chunks)}/{n_chunks} chunks of len {seqlen}"
    return torch.tensor(chunks, dtype=torch.long)


def build_c4_chunks(tok, gz_path: Path, n_chunks=64, seqlen=512):
    import torch
    chunks = []
    with gzip.open(gz_path, "rt", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            txt = row.get("text", "").strip()
            if len(txt) < 1200:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if len(ids) >= seqlen:
                chunks.append(ids[:seqlen])
                if len(chunks) >= n_chunks:
                    break
    assert len(chunks) == n_chunks, f"Only got {len(chunks)}/{n_chunks} C4 chunks"
    return torch.tensor(chunks, dtype=torch.long)


def quant_dequant_group(W_g, maxq):
    import torch
    xmin = torch.minimum(W_g.amin(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
    xmax = torch.maximum(W_g.amax(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
    scale = ((xmax - xmin) / maxq).clamp(min=1e-8)
    zero = torch.round(-xmin / scale)
    q = torch.clamp(torch.round(W_g / scale) + zero, 0, maxq)
    return scale * (q - zero)


def apply_rtn_inplace(model, bits: int, gsize: int = 128):
    import torch
    maxq = (1 << bits) - 1
    proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    rel_errs = []
    with torch.no_grad():
        for layer in model.model.layers:
            for pname in proj_names:
                mod = layer
                for attr in pname.split("."):
                    mod = getattr(mod, attr)
                W = mod.weight.data.float()
                Q = torch.empty_like(W)
                n = W.shape[1]
                for g0 in range(0, n, gsize):
                    g1 = min(g0 + gsize, n)
                    Q[:, g0:g1] = quant_dequant_group(W[:, g0:g1], maxq)
                rel = (Q - W).norm().item() / max(W.norm().item(), 1e-8)
                rel_errs.append(rel)
                mod.weight.data.copy_(Q.to(mod.weight.dtype))
    return dict(mean_rel_frob=round(sum(rel_errs) / len(rel_errs), 6), n_projs=len(rel_errs))


def gptq_quant_matrix(W_orig_fp32, H_fp32, bits: int, gsize: int = 128, bsize: int = 128):
    """Exact Frantar et al. (2022) Cholesky block-GPTQ on GPU in float32 (auto-fallback to float64/higher damp)."""
    import torch
    maxq = (1 << bits) - 1
    W = W_orig_fp32.clone()
    n = W.shape[1]
    H = H_fp32.clone()
    dead = torch.diag(H) <= 0
    if dead.any():
        H[dead, dead] = 1.0
        W[:, dead] = 0.0
    mean_d = torch.diag(H).mean().item()
    diag_idx = torch.arange(n, device=H.device)

    Hinv_U = None
    used_damp = None
    for damp_frac in (0.01, 0.05, 0.1, 0.2):
        H_try = H.clone()
        H_try[diag_idx, diag_idx] += damp_frac * max(mean_d, 1e-8)
        try:
            L = torch.linalg.cholesky(H_try)
            Hinv = torch.cholesky_inverse(L)
            Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
            used_damp = damp_frac
            del L, Hinv, H_try
            break
        except RuntimeError:
            del H_try
            continue
    if Hinv_U is None:
        # Fallback float64 cholesky
        H64 = H.double()
        H64[diag_idx, diag_idx] += 0.1 * max(mean_d, 1e-8)
        L = torch.linalg.cholesky(H64)
        Hinv = torch.cholesky_inverse(L)
        Hinv_U = torch.linalg.cholesky(Hinv, upper=True).float()
        used_damp = 0.1
        del H64, L, Hinv

    Q = torch.zeros_like(W)
    scale = zero = None
    for i1 in range(0, n, bsize):
        i2 = min(i1 + bsize, n)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv_U[i1:i2, i1:i2]
        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % gsize == 0:
                g1 = min(col_idx + gsize, n)
                # Compute group scale/zero on current compensated weights
                W_g = torch.cat([W1[:, j:], W[:, i2:g1]], dim=1) if g1 > i2 else W1[:, j : j + (g1 - col_idx)]
                xmin = torch.minimum(W_g.amin(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
                xmax = torch.maximum(W_g.amax(dim=1, keepdim=True), torch.zeros_like(W_g[:, :1]))
                scale = ((xmax - xmin) / maxq).clamp(min=1e-8).squeeze(1)
                zero = torch.round(-xmin.squeeze(1) / scale)
            w = W1[:, j]
            d = Hinv1[j, j]
            q = scale * (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero)
            Q1[:, j] = q
            err = (w - q) / d
            Err1[:, j] = err
            W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
        Q[:, i1:i2] = Q1
        if i2 < n:
            W[:, i2:] -= Err1 @ Hinv_U[i1:i2, i2:]

    # Exact Hessian quadratic forms & cross-term on raw (undamped) H
    E = Q - W_orig_fp32
    EH = E @ H_fp32
    quad_full = (EH * E).sum().item()
    quad_diag = ((E * E) * torch.diag(H_fp32).unsqueeze(0)).sum().item()
    cross_term = quad_diag - quad_full
    rel_frob = E.norm().item() / max(W_orig_fp32.norm().item(), 1e-8)
    del Hinv_U, H, W, EH, E
    return Q, dict(quad_full=quad_full, quad_diag=quad_diag, cross_term=cross_term, rel_frob=rel_frob, damp=used_damp)


def apply_gptq_layerwise(model_cpu, calib_ids, bits: int, gsize: int = 128, dev="cuda:0"):
    """Exact sequential layerwise GPTQ over all 36 Qwen3-4B blocks on cuda:0."""
    import torch
    t0 = time.monotonic()
    n_seq, seqlen = calib_ids.shape
    hidden = model_cpu.config.hidden_size

    # Step 1: Capture exact inputs & kwargs entering layers[0] using a Catcher wrapper
    model_cpu.model.embed_tokens.to(dev)
    if hasattr(model_cpu.model, "rotary_emb"):
        model_cpu.model.rotary_emb.to(dev)
    inps = torch.zeros((n_seq, seqlen, hidden), dtype=torch.float16, device="cpu")
    captured_args = []
    captured_kwargs = {}

    class _Caught(Exception):
        pass

    class Catcher(torch.nn.Module):
        def __init__(self, orig):
            super().__init__()
            self.orig = orig
            self.idx = 0
        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.orig, name)
        def forward(self, hidden_states, *args, **kwargs):
            inps[self.idx] = hidden_states[0].detach().cpu()
            self.idx += 1
            if not captured_kwargs and not captured_args:
                captured_args.extend(args)
                for k, v in kwargs.items():
                    if k in ("past_key_values", "past_key_value", "use_cache"):
                        continue
                    captured_kwargs[k] = v
            raise _Caught()

    orig_l0 = model_cpu.model.layers[0]
    catcher = Catcher(orig_l0)
    model_cpu.model.layers[0] = catcher
    with torch.no_grad():
        for i in range(n_seq):
            try:
                model_cpu.model(input_ids=calib_ids[i : i + 1].to(dev), use_cache=False)
            except _Caught:
                pass
    assert catcher.idx == n_seq, f"Catcher only captured {catcher.idx}/{n_seq}"
    model_cpu.model.layers[0] = orig_l0
    model_cpu.model.embed_tokens.to("cpu")
    if hasattr(model_cpu.model, "rotary_emb"):
        model_cpu.model.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    # Keep captured kwargs on GPU (cos/sin, attention_mask, position_ids, cache_position)
    def to_dev(obj):
        if isinstance(obj, torch.Tensor):
            return obj.to(dev)
        if isinstance(obj, tuple):
            return tuple(to_dev(x) for x in obj)
        if isinstance(obj, list):
            return [to_dev(x) for x in obj]
        return obj
    layer_args = tuple(to_dev(x) for x in captured_args)
    layer_kwargs = {k: to_dev(v) for k, v in captured_kwargs.items()}
    layer_kwargs["use_cache"] = False

    stages = [
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        ["self_attn.o_proj"],
        ["mlp.gate_proj", "mlp.up_proj"],
        ["mlp.down_proj"],
    ]
    outs = torch.zeros_like(inps)
    proj_stats = []

    with torch.no_grad():
        for li, layer in enumerate(model_cpu.model.layers):
            layer.to(dev)
            for group_names in stages:
                mods = []
                for pname in group_names:
                    m = layer
                    for attr in pname.split("."):
                        m = getattr(m, attr)
                    mods.append((pname, m))
                d_in = mods[0][1].in_features
                H = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
                nsamples = 0

                def make_hook():
                    def hook(_mod, inp, _out):
                        nonlocal nsamples
                        x = inp[0].detach()
                        x2 = x.reshape(-1, x.shape[-1]).float()
                        n_tok = x2.shape[0]
                        nsamples += n_tok
                        H.addmm_(x2.t(), x2)
                    return hook

                hnd = mods[0][1].register_forward_hook(make_hook())
                for i in range(n_seq):
                    _ = layer(inps[i : i + 1].to(dev), *layer_args, **layer_kwargs)
                hnd.remove()
                H.mul_(2.0 / max(nsamples, 1))

                for pname, m in mods:
                    W_orig = m.weight.data.float()
                    Q, st = gptq_quant_matrix(W_orig, H, bits=bits, gsize=gsize, bsize=128)
                    m.weight.data.copy_(Q.to(m.weight.dtype))
                    st["layer"] = li
                    st["proj"] = pname
                    proj_stats.append(st)
                    del W_orig, Q
                del H
                torch.cuda.empty_cache()

            # Propagate updated block outputs to next layer
            for i in range(n_seq):
                o = layer(inps[i : i + 1].to(dev), *layer_args, **layer_kwargs)
                o = o[0] if isinstance(o, tuple) else o
                outs[i] = o[0].detach().cpu()
            layer.to("cpu")
            inps, outs = outs, inps
            torch.cuda.empty_cache()
            if (li + 1) % 9 == 0 or li == len(model_cpu.model.layers) - 1:
                print(f"[GPTQ-{bits}b] layer {li+1}/{len(model_cpu.model.layers)} done ({time.monotonic()-t0:.1f}s)", flush=True)

    pos_cross = sum(1 for s in proj_stats if s["cross_term"] > 0)
    tot_full = sum(s["quad_full"] for s in proj_stats)
    tot_diag = sum(s["quad_diag"] for s in proj_stats)
    tot_cross = sum(s["cross_term"] for s in proj_stats)
    mean_rel = sum(s["rel_frob"] for s in proj_stats) / len(proj_stats)
    return dict(
        seconds=round(time.monotonic() - t0, 2),
        n_projs=len(proj_stats),
        pos_cross_frac=round(pos_cross / len(proj_stats), 4),
        total_quad_full=round(tot_full, 4),
        total_quad_diag=round(tot_diag, 4),
        total_cross_term=round(tot_cross, 4),
        diag_to_full_ratio=round(tot_diag / max(tot_full, 1e-12), 4),
        mean_rel_frob=round(mean_rel, 6),
        per_layer_sample=proj_stats[:7] + proj_stats[-7:],
    )


def apply_radflip_inplace(model_q, model_ref_gpu, seed: int = SEED):
    """Replace quantized weights W_q with W_0 + S * (W_q - W_0), S_ij ~ Rademacher({-1, +1})."""
    import torch
    proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for li, (lq, l0) in enumerate(zip(model_q.model.layers, model_ref_gpu.model.layers)):
            for pname in proj_names:
                mq, m0 = lq, l0
                for attr in pname.split("."):
                    mq = getattr(mq, attr)
                    m0 = getattr(m0, attr)
                w0 = m0.weight.data.to(mq.weight.device).float()
                wq = mq.weight.data.float()
                E = wq - w0
                S = (torch.randint(0, 2, E.shape, generator=g, dtype=torch.int8).to(E.device).float() * 2.0 - 1.0)
                w_rad = (w0 + S * E).to(mq.weight.dtype)
                mq.weight.data.copy_(w_rad)


def copy_from_ref(model_dst, model_ref_gpu):
    import torch
    with torch.no_grad():
        for p_dst, p_ref in zip(model_dst.parameters(), model_ref_gpu.parameters()):
            p_dst.data.copy_(p_ref.data.to(p_dst.device))


def eval_ppl_and_kl(model_cand_gpu, model_ref_gpu, chunks_cpu, batch_size=1):
    """Exact full-vocab D_KL(P_FP16 || P_cand) + perplexity using dual T4 GPUs (cand on cuda:0, ref on cuda:1)."""
    import torch
    import torch.nn.functional as F
    total_nll = 0.0
    total_kl = 0.0
    total_tokens = 0
    nan_logits = 0
    n = chunks_cpu.shape[0]
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            x = chunks_cpu[i : i + batch_size]
            logits_q = model_cand_gpu(input_ids=x.to("cuda:0"), use_cache=False).logits[:, :-1, :].float()
            if not torch.isfinite(logits_q).all():
                nan_logits += 1
            log_p_q = F.log_softmax(logits_q, dim=-1)
            targets = x[:, 1:].to("cuda:0")
            nll = F.nll_loss(log_p_q.reshape(-1, log_p_q.shape[-1]), targets.reshape(-1), reduction="sum").item()
            total_nll += nll
            n_tok = targets.numel()
            total_tokens += n_tok
            if model_ref_gpu is not None:
                logits_0 = model_ref_gpu(input_ids=x.to("cuda:1"), use_cache=False).logits[:, :-1, :].float()
                log_p_0 = F.log_softmax(logits_0, dim=-1).to("cuda:0")
                # Exact token-level KL(P_0 || P_q) safe against 0 * (-inf)
                kl = F.kl_div(log_p_q, log_p_0, log_target=True, reduction="sum").item()
                total_kl += kl
                del logits_0, log_p_0
            del logits_q, log_p_q
    ppl = math.exp(min(total_nll / max(total_tokens, 1), 20.0))
    mean_kl = total_kl / max(total_tokens, 1) if model_ref_gpu is not None else 0.0
    return dict(ppl=round(ppl, 4), kl_nats=round(mean_kl, 6), tokens=total_tokens, nan_batches=nan_logits)


def rank_mmlu_distractors(model_ref_gpu, tok, mmlu_items):
    """Single FP16 forward pass per MMLU-Pro item to rank wrong options by direct logprob."""
    import torch
    import torch.nn.functional as F
    letter_ids = [tok.encode(chr(ord("A") + i), add_special_tokens=False)[-1] for i in range(10)]
    out = {}
    with torch.inference_mode():
        for item in mmlu_items:
            opts_str = "\n".join(f"({chr(ord('A')+i)}) {o}" for i, o in enumerate(item["options"]))
            msg = f"Question: {item['question']}\n\nOptions:\n{opts_str}\n\nRespond with only the single option letter A-J."
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            ) + "Answer: ("
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:1")
            logits = model_ref_gpu(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            lprobs = F.log_softmax(logits[letter_ids], dim=-1).cpu().tolist()
            probs = [math.exp(lp) for lp in lprobs]
            gold = item["answer_index"]
            wrong_ranked = sorted([i for i in range(10) if i != gold], key=lambda i: probs[i], reverse=True)
            out[item["id"]] = dict(
                gold=item["answer_letter"],
                probs={chr(ord("A") + i): round(probs[i], 5) for i in range(10)},
                d_runner=chr(ord("A") + wrong_ranked[0]),
                d_mid=chr(ord("A") + wrong_ranked[2]),
                d_low=chr(ord("A") + wrong_ranked[-1]),
            )
    return out


def main():
    t_start = time.monotonic()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work_dir = Path("/kaggle/working/step0")
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/step0_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Environment inventory
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 2, f"Expected 2xT4 on Kaggle, got {n_gpus}"
    gpus = []
    for gi in range(n_gpus):
        props = torch.cuda.get_device_properties(gi)
        probe = (torch.ones(128, 128, dtype=torch.float16, device=f"cuda:{gi}")
                 @ torch.ones(128, 128, dtype=torch.float16, device=f"cuda:{gi}"))[0, 0].item()
        assert probe == 128.0
        gpus.append(dict(id=gi, name=props.name, capability=list(props.major_minor if hasattr(props, "major_minor") else (props.major, props.minor)),
                         total_gb=round(props.total_memory / 1e9, 3), fp16_probe=probe))

    pkg_check = {}
    for pkg in ["torch", "transformers", "accelerate", "huggingface_hub", "pyarrow", "vllm", "bitsandbytes", "gptqmodel", "llmcompressor", "datasets"]:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            pkg_check[pkg] = None
        else:
            try:
                pkg_check[pkg] = importlib.metadata.version(pkg)
            except Exception:
                pkg_check[pkg] = "installed"

    disk = dict(
        tmp_free_gb=round(shutil.disk_usage("/tmp").free / 1e9, 2),
        working_free_gb=round(shutil.disk_usage("/kaggle/working").free / 1e9, 2),
    )
    print(f"[Phase 0] GPUs={gpus} | pkgs={pkg_check} | disk={disk}", flush=True)

    # 2. Download pinned Qwen3-4B & calibration/eval texts
    snap = Path(snapshot_download(MODEL_ID, revision=REVISION,
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json", "*.jinja"]))
    assert snap.name == REVISION
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    print(f"[Phase 1] Qwen3-4B downloaded to {snap} ({time.monotonic()-t_start:.1f}s)", flush=True)

    wiki_train_p = download_file(WIKI_TRAIN_URL, tmp_dir / "wiki_train.parquet")
    wiki_test_p = download_file(WIKI_TEST_URL, tmp_dir / "wiki_test.parquet")
    c4_val_p = download_file(C4_VAL_URL, tmp_dir / "c4_val.json.gz")

    calib_ids = build_token_chunks(tok, read_parquet_texts(wiki_train_p), n_chunks=128, seqlen=2048)
    wiki_eval = build_token_chunks(tok, read_parquet_texts(wiki_test_p), n_chunks=64, seqlen=512)
    c4_eval = build_c4_chunks(tok, c4_val_p, n_chunks=64, seqlen=512)
    print(f"[Phase 1] Texts ready: calib={tuple(calib_ids.shape)}, wiki={tuple(wiki_eval.shape)}, c4={tuple(c4_eval.shape)}", flush=True)

    # 3. Load frozen FP16 reference model on cuda:1 and candidate copy on CPU
    model_ref = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 1}
    ).eval()
    model_cand = AutoModelForCausalLM.from_pretrained(
        snap, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": "cpu"}
    ).eval()
    assert model_cand.model.embed_tokens.weight.data_ptr() == model_cand.lm_head.weight.data_ptr(), "Expected tied embeddings!"
    emb_hash_orig = digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes())

    # Rank MMLU-Pro distractors using frozen FP16 on cuda:1
    bundle = json.loads(Path("/tmp/step0_bundle.json").read_text(encoding="utf8"))
    distractors = rank_mmlu_distractors(model_ref, tok, bundle["mmlu_pro"])
    (work_dir / "mmlu_distractors.json").write_text(json.dumps(distractors, indent=2), encoding="utf8")
    print(f"[Phase 1] Ranked MMLU-Pro distractors for {len(distractors)} items", flush=True)

    # 4. Evaluate FP16 baseline & precision ladder (RTN-4, RTN-3, GPTQ-4, GPTQ-3, RadFlip-3)
    quant_results = {}

    # FP16 reference check on cuda:0 vs cuda:1
    model_cand.to("cuda:0")
    quant_results["FP16"] = dict(
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval),
    )
    print(f"[Phase 2] FP16: {quant_results['FP16']}", flush=True)

    # RTN-4 (g128)
    rtn4_st = apply_rtn_inplace(model_cand, bits=4, gsize=128)
    quant_results["RTN4_g128"] = dict(
        stats=rtn4_st,
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval),
    )
    print(f"[Phase 2] RTN4_g128: wiki={quant_results['RTN4_g128']['wiki']} c4={quant_results['RTN4_g128']['c4']}", flush=True)

    # RTN-3 (g128)
    copy_from_ref(model_cand, model_ref)
    rtn3_st = apply_rtn_inplace(model_cand, bits=3, gsize=128)
    quant_results["RTN3_g128"] = dict(
        stats=rtn3_st,
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval),
    )
    print(f"[Phase 2] RTN3_g128: wiki={quant_results['RTN3_g128']['wiki']} c4={quant_results['RTN3_g128']['c4']}", flush=True)

    # GPTQ-4 (g128)
    model_cand.to("cpu")
    torch.cuda.empty_cache()
    copy_from_ref(model_cand, model_ref)
    gptq4_st = apply_gptq_layerwise(model_cand, calib_ids, bits=4, gsize=128, dev="cuda:0")
    model_cand.to("cuda:0")
    quant_results["GPTQ4_g128"] = dict(
        stats=gptq4_st,
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval),
    )
    print(f"[Phase 2] GPTQ4_g128: wiki={quant_results['GPTQ4_g128']['wiki']} c4={quant_results['GPTQ4_g128']['c4']} cross_pos={gptq4_st['pos_cross_frac']} diag/full={gptq4_st['diag_to_full_ratio']}", flush=True)

    # GPTQ-3 (g128) -> also save fake-quantized FP16 checkpoint to /tmp/ckpt_gptq3 for Phase 3 generation!
    model_cand.to("cpu")
    torch.cuda.empty_cache()
    copy_from_ref(model_cand, model_ref)
    gptq3_st = apply_gptq_layerwise(model_cand, calib_ids, bits=3, gsize=128, dev="cuda:0")
    assert model_cand.model.embed_tokens.weight.data_ptr() == model_cand.lm_head.weight.data_ptr(), "Weight tying broke!"
    assert digest(model_cand.model.embed_tokens.weight.data[:16].cpu().numpy().tobytes()) == emb_hash_orig, "Embeddings modified!"

    # Save fake-quantized GPTQ-3 FP16 checkpoint cleanly to /tmp/ckpt_gptq3 with exact untouched config/tokenizer
    ckpt_gptq3 = Path("/tmp/ckpt_gptq3")
    if ckpt_gptq3.exists():
        shutil.rmtree(ckpt_gptq3)
    ckpt_gptq3.mkdir(parents=True)
    model_cand.save_pretrained(ckpt_gptq3, safe_serialization=True)
    tok.save_pretrained(ckpt_gptq3)
    # Restore exact original config.json so no hidden quantization_config appears
    shutil.copy2(snap / "config.json", ckpt_gptq3 / "config.json")
    print(f"[Phase 2] Saved fake-quant GPTQ-3 FP16 checkpoint to {ckpt_gptq3} (tmp_free={shutil.disk_usage('/tmp').free/1e9:.2f}GB)", flush=True)

    model_cand.to("cuda:0")
    quant_results["GPTQ3_g128"] = dict(
        stats=gptq3_st,
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval),
    )
    print(f"[Phase 2] GPTQ3_g128: wiki={quant_results['GPTQ3_g128']['wiki']} c4={quant_results['GPTQ3_g128']['c4']} cross_pos={gptq3_st['pos_cross_frac']} diag/full={gptq3_st['diag_to_full_ratio']}", flush=True)

    # RadFlip-3 (unscaled Rademacher sign-flip of GPTQ-3 error W_0 + S * (W_GPTQ3 - W_0))
    apply_radflip_inplace(model_cand, model_ref, seed=SEED)
    quant_results["RadFlip3_seed0"] = dict(
        seed=SEED,
        wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval),
        c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval),
    )
    print(f"[Phase 2] RadFlip3_seed0: wiki={quant_results['RadFlip3_seed0']['wiki']} c4={quant_results['RadFlip3_seed0']['c4']}", flush=True)

    # Verify PPL ordering sanity gate
    ppl_order = dict(
        fp16_lt_gptq4_lt_rtn4=(quant_results["FP16"]["wiki"]["ppl"] < quant_results["GPTQ4_g128"]["wiki"]["ppl"] < quant_results["RTN4_g128"]["wiki"]["ppl"]),
        gptq3_lt_rtn3=(quant_results["GPTQ3_g128"]["wiki"]["ppl"] < quant_results["RTN3_g128"]["wiki"]["ppl"]),
        gptq3_lt_radflip3_c4_kl=(quant_results["GPTQ3_g128"]["c4"]["kl_nats"] < quant_results["RadFlip3_seed0"]["c4"]["kl_nats"]),
    )

    out_meta = dict(
        model_id=MODEL_ID,
        revision=REVISION,
        snapshot_dir=str(snap),
        gptq3_dir=str(ckpt_gptq3),
        gpus=gpus,
        packages=pkg_check,
        disk_initial=disk,
        disk_after_gptq3=dict(
            tmp_free_gb=round(shutil.disk_usage("/tmp").free / 1e9, 2),
            working_free_gb=round(shutil.disk_usage("/kaggle/working").free / 1e9, 2),
        ),
        quant_results=quant_results,
        ppl_order_gate=ppl_order,
        phase0_2_seconds=round(time.monotonic() - t_start, 2),
    )
    (work_dir / "quant_audit.json").write_text(json.dumps(out_meta, indent=2), encoding="utf8")
    print(f"[Phase 2 COMPLETE] ppl_order_gate={ppl_order} elapsed={out_meta['phase0_2_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
