"""Builds all 3 targeted Step 0b completion kernels:
  1. Acc1: kernel_step0b_axisb (Qwen3-4B Axis B saturated batching screen)
  2. Acc2: kernel_step0b_axisa_closure (Qwen3-4B Axis A /no_think 1024 + /think 6144 closure check)
  3. Acc3: kernel_step0b_gptq_smollm3 (SmolLM3-3B FP16 + RTN4 + RTN3 + GPTQ3 + RadFlip3(alpha*) + vLLM smoke)
"""
import base64, hashlib, json, py_compile, zlib
from pathlib import Path

HERE = Path(__file__).parent
DOCKER_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"


def pack(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def write_kernel(kdir: Path, main_txt: str, slug: str, title: str):
    kdir.mkdir(exist_ok=True)
    main_p = kdir / "main.py"
    main_p.write_text(main_txt.replace("\r\n", "\n"), encoding="utf8", newline="\n")
    py_compile.compile(str(main_p), doraise=True)
    raw = main_p.read_bytes()
    assert b"\r\n" not in raw and b"KGAT_" not in raw
    meta = {
        "id": slug,
        "title": title,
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
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n")
    print(f"Built {kdir.name}/main.py ({len(raw)} bytes) sha256={hashlib.sha256(raw).hexdigest()[:16]}")


def main():
    bundle = json.loads((HERE / "step0_bundle.json").read_text(encoding="utf8"))
    raw_bundle = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
    bhash = hashlib.sha256(raw_bundle).hexdigest()
    assert bhash == (HERE / "step0_bundle_hash.txt").read_text(encoding="ascii").strip()
    dist_raw = (HERE / "step0_v1" / "step0" / "mmlu_distractors.json").read_bytes()

    # 1. Acc1: Qwen3-4B Axis B screen
    s1 = (HERE / "step0b_axisb_qwen3.py").read_bytes().replace(b"\r\n", b"\n")
    py_compile.compile(str(HERE / "step0b_axisb_qwen3.py"), doraise=True)
    h1 = f"PACKED_MAIN = True\nBUNDLE_B64 = {pack(raw_bundle)!r}\nBUNDLE_HASH = {bhash!r}\nWORKER_B64 = {pack(s1)!r}\n\n"
    write_kernel(HERE / "kernel_step0b_axisb", h1 + s1.decode("utf8"),
                 "tnguyntinnnnnnn/p1-v42-step0b-axisb-qwen3", "P1 V42 Step0b AxisB Qwen3")

    # 2. Acc2: Qwen3-4B Axis A closure check
    s2 = (HERE / "step0b_axisa_closure.py").read_bytes().replace(b"\r\n", b"\n")
    py_compile.compile(str(HERE / "step0b_axisa_closure.py"), doraise=True)
    h2 = f"PACKED_MAIN = True\nBUNDLE_B64 = {pack(raw_bundle)!r}\nBUNDLE_HASH = {bhash!r}\nDISTRACTORS_B64 = {pack(dist_raw)!r}\nWORKER_B64 = {pack(s2)!r}\n\n"
    write_kernel(HERE / "kernel_step0b_axisa_closure", h2 + s2.decode("utf8"),
                 "nguyentiendat25505/p1-v42-step0b-axisa-closure", "P1 V42 Step0b AxisA Closure")

    # 3. Acc3: SmolLM3-3B Fast GPTQ-3 + RadFlip3(alpha*) + vLLM smoke
    # Adapt step0b_fast_gptq.py cleanly for SmolLM3-3B (run RTN4, RTN3, GPTQ3, RadFlip3(alpha*), skip GPTQ4 to fit 35 min!)
    gtxt = (HERE / "step0b_fast_gptq.py").read_text(encoding="utf8").replace("\r\n", "\n")
    gtxt = gtxt.replace('MODEL_ID = "Qwen/Qwen3-4B"', 'MODEL_ID = "HuggingFaceTB/SmolLM3-3B"')
    gtxt = gtxt.replace('REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"', 'REVISION = "a07cc9a04f16550a088caea529712d1d335b0ac1"')
    gtxt = gtxt.replace("WALL_CAP_SECONDS = 2400", "WALL_CAP_SECONDS = 2700")
    gtxt = gtxt.replace("/kaggle/working/step0b_gptq", "/kaggle/working/step0b_gptq_smollm3")
    # For SmolLM3-3B, compute REAL RTN4 and RTN3 (only ~3 min!), skip only GPTQ4 (we'll do GPTQ4 during Stage 2 shard!)
    old_skip = """    if getattr(args, "skip_verified_baselines", False):
        print("[Phase 2] Skipping RTN4/RTN3/GPTQ4 (already verified in Step 0b v1: GPTQ4 wiki=17.4983 c4=18.499 kl=0.06969)", flush=True)
        quant_results["RTN4_g128"] = dict(
            from_step0b_v1=True,
            wiki=dict(ppl=20.3399, kl_nats=0.170404, tokens=32704, nan_batches=0),
            c4=dict(ppl=20.0632, kl_nats=0.119474, tokens=32704, nan_batches=0),
        )
        quant_results["RTN3_g128"] = dict(
            from_step0b_v1=True,
            wiki=dict(ppl=30.7056, kl_nats=0.871432, tokens=32704, nan_batches=0),
            c4=dict(ppl=30.2570, kl_nats=0.731495, tokens=32704, nan_batches=0),
        )
        quant_results["GPTQ4_g128"] = dict(
            from_step0b_v1=True,
            stats=dict(seconds=1396.39, pos_cross_frac=1.0, diag_to_full_ratio=5.0498),
            wiki=dict(ppl=17.4983, kl_nats=0.068928, tokens=32704, nan_batches=0),
            c4=dict(ppl=18.4990, kl_nats=0.069690, tokens=32704, nan_batches=0),
        )"""
    new_skip = """    if getattr(args, "skip_verified_baselines", False):
        rtn4_st = apply_rtn_inplace(model_cand, bits=4, gsize=128)
        quant_results["RTN4_g128"] = dict(
            stats=rtn4_st,
            wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
            c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
        )
        print(f"[Phase 2] RTN4_g128: wiki={quant_results['RTN4_g128']['wiki']} c4={quant_results['RTN4_g128']['c4']}", flush=True)
        copy_from_ref(model_cand, model_ref)
        rtn3_st = apply_rtn_inplace(model_cand, bits=3, gsize=128)
        quant_results["RTN3_g128"] = dict(
            stats=rtn3_st,
            wiki=eval_ppl_and_kl(model_cand, model_ref, wiki_eval, batch_size=4),
            c4=eval_ppl_and_kl(model_cand, model_ref, c4_eval, batch_size=4),
        )
        print(f"[Phase 2] RTN3_g128: wiki={quant_results['RTN3_g128']['wiki']} c4={quant_results['RTN3_g128']['c4']}", flush=True)
        quant_results["GPTQ4_g128"] = dict(deferred_to_stage2=True, wiki=dict(ppl=0.0, kl_nats=0.0), c4=dict(ppl=0.0, kl_nats=0.0))"""
    assert old_skip in gtxt, "Failed to locate skip block in step0b_fast_gptq.py!"
    gtxt = gtxt.replace(old_skip, new_skip)
    graw = gtxt.encode("utf8")
    ghash = hashlib.sha256(graw).hexdigest()
    h3 = (
        "PACKED_MAIN = True\n"
        f"BUNDLE_B64 = {pack(raw_bundle)!r}\n"
        f"BUNDLE_HASH = {bhash!r}\n"
        f"FAST_GPTQ_PY_B64 = {pack(graw)!r}\n"
        f"FAST_GPTQ_HASH = {ghash!r}\n\n"
    )
    write_kernel(HERE / "kernel_step0b_gptq_smollm3", h3 + gtxt,
                 "datnguyntindsf/p1-v42-step0b-gptq-smollm3", "P1 V42 Step0b GPTQ SmolLM3")


if __name__ == "__main__":
    main()
