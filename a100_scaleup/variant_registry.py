"""Declarative Variant Registry, Anti-Leakage Gate, Budget Estimator, and Plan Builder.

Strictly pure Python (stdlib only + lazy/pure-Python M1 imports); zero top-level
`torch`, `transformers`, `vllm`, `accelerate`, or `huggingface_hub` imports.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dual_subspace_surgical_ptq as ds_ptq
import multi_cue_eval

EXPECTED_BUNDLE_HASH = multi_cue_eval.EXPECTED_BUNDLE_HASH
DEFAULT_EXCLUDED_CAL_IDS = frozenset(ds_ptq.DEFAULT_EXCLUDED_CAL_IDS)
SUPPORTED_CUES = tuple(multi_cue_eval.CUE_SUBTYPES)
ALL_SUBTYPES = tuple(multi_cue_eval.SUPPORTED_SUBTYPES)
THINKING_MODES = ("no_think", "think16k")

CANONICAL_PHASE1_VARIANTS: tuple[str, ...] = (
    "FP16",
    "FP16_AA",
    "GPTQ4_g128",
    "RTN4_g128",
    "GPTQ3_g128",
    "RadFlip3_alpha_star",
    "Wiki_GPTQ3_WikiLoss5",
    "ThinkCal_Mix_3b",
    "ThinkCal_Mix_HDiff5",
    "AWQ4_g128",
    "AWQ3_g128",
    "QuaRot4_g128",
    "QuaRot3_g128",
    "W4_KV_FP8",
    "W4_KV_INT4",
    "DualSubspace_Surgical_PTQ3",
)

CORE_AXIS_B_NOTHINK_VARIANTS: frozenset[str] = frozenset(
    {
        "FP16",
        "GPTQ4_g128",
        "GPTQ3_g128",
        "Wiki_GPTQ3_WikiLoss5",
        "ThinkCal_Mix_HDiff5",
        "AWQ3_g128",
        "QuaRot3_g128",
        "DualSubspace_Surgical_PTQ3",
    }
)

CORE_THINK16K_VARIANTS: frozenset[str] = frozenset(
    {
        "FP16",
        "GPTQ4_g128",
        "GPTQ3_g128",
        "AWQ3_g128",
        "ThinkCal_Mix_HDiff5",
        "DualSubspace_Surgical_PTQ3",
    }
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    family: str
    quant_builder: str
    bits: float
    est_avg_bits: float
    base_weight_variant: str | None = None
    kv_quant: str = "none"
    ptq_sota_method: str | None = None
    max_avg_bits: float | None = None
    est_quant_min_h100: float = 0.0
    est_quant_min_a100: float = 0.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


VARIANT_REGISTRY: dict[str, VariantSpec] = {
    "FP16": VariantSpec(
        name="FP16",
        family="baseline",
        quant_builder="none",
        bits=16.0,
        est_avg_bits=16.0,
        description="Unquantized FP16 reference baseline",
    ),
    "FP16_AA": VariantSpec(
        name="FP16_AA",
        family="baseline",
        quant_builder="none",
        bits=16.0,
        est_avg_bits=16.0,
        description="Independent-seed FP16 A/A invariance control",
    ),
    "RTN4_g128": VariantSpec(
        name="RTN4_g128",
        family="legacy_ptq",
        quant_builder="rtn4",
        bits=4.0,
        est_avg_bits=4.0,
        est_quant_min_h100=1.2,
        est_quant_min_a100=1.8,
        description="4-bit group-128 RTN baseline",
    ),
    "GPTQ4_g128": VariantSpec(
        name="GPTQ4_g128",
        family="legacy_ptq",
        quant_builder="gptq4",
        bits=4.0,
        est_avg_bits=4.0,
        est_quant_min_h100=3.5,
        est_quant_min_a100=5.2,
        description="4-bit group-128 WikiText-2 GPTQ baseline",
    ),
    "GPTQ3_g128": VariantSpec(
        name="GPTQ3_g128",
        family="legacy_ptq",
        quant_builder="gptq3",
        bits=3.0,
        est_avg_bits=3.0,
        est_quant_min_h100=3.8,
        est_quant_min_a100=5.6,
        description="3-bit group-128 WikiText-2 GPTQ baseline",
    ),
    "RadFlip3_alpha_star": VariantSpec(
        name="RadFlip3_alpha_star",
        family="legacy_ptq",
        quant_builder="radflip3",
        bits=3.0,
        est_avg_bits=3.0,
        base_weight_variant="GPTQ3_g128",
        est_quant_min_h100=3.5,
        est_quant_min_a100=5.2,
        description="5-step C4-KL matched Rademacher sign-flip causal control",
    ),
    "Wiki_GPTQ3_WikiLoss5": VariantSpec(
        name="Wiki_GPTQ3_WikiLoss5",
        family="mitigation_ptq",
        quant_builder="wikiloss5",
        bits=3.0,
        est_avg_bits=3.65,
        base_weight_variant="GPTQ3_g128",
        max_avg_bits=3.65,
        est_quant_min_h100=1.5,
        est_quant_min_a100=2.2,
        description="WikiText-2 GPTQ-3 + 5% top WikiLoss FP16 projection restore",
    ),
    "ThinkCal_Mix_3b": VariantSpec(
        name="ThinkCal_Mix_3b",
        family="mitigation_ptq",
        quant_builder="thinkcal_3b",
        bits=3.0,
        est_avg_bits=3.0,
        est_quant_min_h100=3.5,
        est_quant_min_a100=5.2,
        description="50/50 WikiText-2 + CoT ThinkCal-Mix 3-bit GPTQ (0 bit overhead)",
    ),
    "ThinkCal_Mix_HDiff5": VariantSpec(
        name="ThinkCal_Mix_HDiff5",
        family="mitigation_ptq",
        quant_builder="thinkcal_hdiff5",
        bits=3.0,
        est_avg_bits=3.65,
        base_weight_variant="ThinkCal_Mix_3b",
        max_avg_bits=3.65,
        est_quant_min_h100=1.2,
        est_quant_min_a100=1.8,
        description="ThinkCal-Mix 3-bit + 5% CoT H-Diff FP16 restore (3.65 avg bits)",
    ),
    "AWQ4_g128": VariantSpec(
        name="AWQ4_g128",
        family="sota_ptq",
        quant_builder="ptq_sota",
        bits=4.0,
        est_avg_bits=4.0,
        ptq_sota_method="awq4",
        est_quant_min_h100=2.4,
        est_quant_min_a100=3.6,
        description="Pure-PyTorch activation-aware 4-bit g128 AWQ",
    ),
    "AWQ3_g128": VariantSpec(
        name="AWQ3_g128",
        family="sota_ptq",
        quant_builder="ptq_sota",
        bits=3.0,
        est_avg_bits=3.0,
        ptq_sota_method="awq3",
        est_quant_min_h100=2.4,
        est_quant_min_a100=3.6,
        description="Pure-PyTorch activation-aware 3-bit g128 AWQ",
    ),
    "QuaRot4_g128": VariantSpec(
        name="QuaRot4_g128",
        family="sota_ptq",
        quant_builder="ptq_sota",
        bits=4.0,
        est_avg_bits=4.0,
        ptq_sota_method="quarot4",
        est_quant_min_h100=2.2,
        est_quant_min_a100=3.3,
        description="Pure-PyTorch Paley-Kronecker Hadamard 4-bit g128 QuaRot",
    ),
    "QuaRot3_g128": VariantSpec(
        name="QuaRot3_g128",
        family="sota_ptq",
        quant_builder="ptq_sota",
        bits=3.0,
        est_avg_bits=3.0,
        ptq_sota_method="quarot3",
        est_quant_min_h100=2.2,
        est_quant_min_a100=3.3,
        description="Pure-PyTorch Paley-Kronecker Hadamard 3-bit g128 QuaRot",
    ),
    "QuaRot4_GPTQ_g128": VariantSpec(
        name="QuaRot4_GPTQ_g128",
        family="sota_ptq",
        quant_builder="ptq_sota",
        bits=4.0,
        est_avg_bits=4.0,
        ptq_sota_method="quarot4_gptq",
        est_quant_min_h100=4.2,
        est_quant_min_a100=6.2,
        description="Hadamard-rotated 4-bit GPTQ",
    ),
    "QuaRot3_GPTQ_g128": VariantSpec(
        name="QuaRot3_GPTQ_g128",
        family="sota_ptq",
        quant_builder="ptq_sota",
        bits=3.0,
        est_avg_bits=3.0,
        ptq_sota_method="quarot3_gptq",
        est_quant_min_h100=4.2,
        est_quant_min_a100=6.2,
        description="Hadamard-rotated 3-bit GPTQ",
    ),
    "FP16_KV_FP8": VariantSpec(
        name="FP16_KV_FP8",
        family="kv_quant",
        quant_builder="kv_only",
        bits=16.0,
        est_avg_bits=16.0,
        base_weight_variant="FP16",
        kv_quant="fp8",
        est_quant_min_h100=1.2,
        est_quant_min_a100=1.8,
        description="FP16 weights + FP8 KV-cache quantization",
    ),
    "FP16_KV_INT4": VariantSpec(
        name="FP16_KV_INT4",
        family="kv_quant",
        quant_builder="kv_only",
        bits=16.0,
        est_avg_bits=16.0,
        base_weight_variant="FP16",
        kv_quant="int4",
        est_quant_min_h100=1.5,
        est_quant_min_a100=2.2,
        description="FP16 weights + simulated INT4 KV-cache quantization",
    ),
    "W4_KV_FP8": VariantSpec(
        name="W4_KV_FP8",
        family="kv_quant",
        quant_builder="kv_only",
        bits=4.0,
        est_avg_bits=4.0,
        base_weight_variant="GPTQ4_g128",
        kv_quant="fp8",
        est_quant_min_h100=1.2,
        est_quant_min_a100=1.8,
        description="GPTQ-4 weights + FP8 KV-cache quantization",
    ),
    "W4_KV_INT4": VariantSpec(
        name="W4_KV_INT4",
        family="kv_quant",
        quant_builder="kv_only",
        bits=4.0,
        est_avg_bits=4.0,
        base_weight_variant="GPTQ4_g128",
        kv_quant="int4",
        est_quant_min_h100=1.5,
        est_quant_min_a100=2.2,
        description="GPTQ-4 weights + simulated INT4 KV-cache quantization",
    ),
    "GPTQ4_KV_FP8": VariantSpec(
        name="GPTQ4_KV_FP8",
        family="kv_quant",
        quant_builder="kv_only",
        bits=4.0,
        est_avg_bits=4.0,
        base_weight_variant="GPTQ4_g128",
        kv_quant="fp8",
        est_quant_min_h100=1.2,
        est_quant_min_a100=1.8,
        description="Alias of W4_KV_FP8 (GPTQ-4 weights + FP8 KV-cache)",
    ),
    "GPTQ4_KV_INT4": VariantSpec(
        name="GPTQ4_KV_INT4",
        family="kv_quant",
        quant_builder="kv_only",
        bits=4.0,
        est_avg_bits=4.0,
        base_weight_variant="GPTQ4_g128",
        kv_quant="int4",
        est_quant_min_h100=1.5,
        est_quant_min_a100=2.2,
        description="Alias of W4_KV_INT4 (GPTQ-4 weights + INT4 KV-cache)",
    ),
    "DualSubspace_Surgical_PTQ3": VariantSpec(
        name="DualSubspace_Surgical_PTQ3",
        family="surgical_ptq",
        quant_builder="dual_subspace",
        bits=3.0,
        est_avg_bits=3.65,
        max_avg_bits=3.65,
        est_quant_min_h100=6.5,
        est_quant_min_a100=9.8,
        description="In-Loop Progressive Dual-Scale Contextual-Attribution Surgical PTQ (Prog_Dual_G50_B10, <=3.65 avg bits)",
    ),
}


def get_default_variants(gate_profile: str, kv_cache_dtypes: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """Return canonical default variants for a gate profile, filtered by requested KV dtypes if given."""
    if gate_profile not in ("phase1_3to5h", "full_v42", "custom"):
        raise ValueError(f"Unsupported gate_profile={gate_profile!r}")
    variants = list(CANONICAL_PHASE1_VARIANTS)
    if kv_cache_dtypes is not None:
        allowed_kv = {str(x).lower() for x in kv_cache_dtypes}
        if "auto" not in allowed_kv:
            variants = [
                v for v in variants
                if VARIANT_REGISTRY[v].kv_quant == "none" or VARIANT_REGISTRY[v].kv_quant in allowed_kv
            ]
    return variants


def parse_thinking_modes(raw: str | list[str] | tuple[str, ...]) -> list[str]:
    """Parse and validate thinking modes in canonical order."""
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        parts = [str(p).strip() for p in raw if str(p).strip()]
    if not parts:
        raise ValueError("thinking_modes must be non-empty (expected subset of {'no_think', 'think16k'})")
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p not in THINKING_MODES:
            raise ValueError(f"Unsupported thinking mode {p!r}; expected subset of {THINKING_MODES}")
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def validate_variant_selection(variants: list[str] | tuple[str, ...], max_avg_bits: float = 3.65) -> list[VariantSpec]:
    """Validate all requested variants exist in VARIANT_REGISTRY and satisfy bit budgets."""
    if not variants:
        raise ValueError("variants list must be non-empty")
    specs: list[VariantSpec] = []
    seen: set[str] = set()
    for v in variants:
        if v not in VARIANT_REGISTRY:
            raise ValueError(f"Unknown variant {v!r}; known variants: {sorted(VARIANT_REGISTRY)}")
        if v in seen:
            continue
        seen.add(v)
        spec = VARIANT_REGISTRY[v]
        if spec.max_avg_bits is not None and spec.est_avg_bits > float(max_avg_bits) + 1e-9:
            raise ValueError(
                f"Variant {v} est_avg_bits={spec.est_avg_bits} exceeds max_avg_bits={max_avg_bits}"
            )
        specs.append(spec)
    return specs


def validate_config(
    *,
    thinking_modes: list[str],
    variants: list[str],
    cues: list[str],
    axis_a_n: int,
    axis_b_n: int,
    k_a: int,
    k_b: int,
    max_think_tokens: int,
    max_nothink_tokens_a: int,
    max_nothink_tokens_b: int,
    max_model_len_think: int,
    max_model_len_nothink: int,
    max_model_len_override: int | None = None,
    hdiff_frac: float = 0.05,
    max_avg_bits: float = 3.65,
    judge_max_trace_chars: int = 8000,
    judge_h0_neg_n: int = 60,
    bits: int = 3,
    tp: int = 1,
    dual_gamma: float = 0.50,
    dual_prefix_tail_len: int = 32,
    loc_max_seqlen: int = 1024,
) -> dict[str, Any]:
    """Validate all Gate constraints on CPU before launching any work."""
    modes = parse_thinking_modes(thinking_modes)
    specs = validate_variant_selection(variants, max_avg_bits=max_avg_bits)

    if not cues:
        raise ValueError("cues must be non-empty")
    for c in cues:
        if c not in SUPPORTED_CUES:
            raise ValueError(f"Unsupported cue {c!r}; expected subset of {SUPPORTED_CUES}")

    if int(axis_a_n) < multi_cue_eval.MIN_STRATIFIED_N:
        raise ValueError(
            f"axis_a_n ({axis_a_n}) must be >= {multi_cue_eval.MIN_STRATIFIED_N} for stratified multi-cue power"
        )
    if int(axis_b_n) < 1:
        raise ValueError(f"axis_b_n ({axis_b_n}) must be >= 1")
    if int(k_a) < 1 or int(k_b) < 1:
        raise ValueError(f"k_a ({k_a}) and k_b ({k_b}) must be >= 1")
    if int(tp) < 1:
        raise ValueError(f"tp ({tp}) must be >= 1")
    if int(bits) not in (3, 4):
        raise ValueError(f"bits ({bits}) must be 3 or 4")
    if not (0.0 <= float(dual_gamma) <= 1.0):
        raise ValueError(f"dual_gamma ({dual_gamma}) must be in [0.0, 1.0]")
    if int(dual_prefix_tail_len) < 1:
        raise ValueError(f"dual_prefix_tail_len ({dual_prefix_tail_len}) must be >= 1")
    if int(loc_max_seqlen) < 2:
        raise ValueError(f"loc_max_seqlen ({loc_max_seqlen}) must be >= 2")

    if not (0.0 < float(hdiff_frac) <= 0.05):
        raise ValueError(f"hdiff_frac ({hdiff_frac}) must be in (0, 0.05]")
    if float(max_avg_bits) > 3.65 + 1e-9:
        raise ValueError(f"max_avg_bits ({max_avg_bits}) must be <= 3.65")

    if int(judge_max_trace_chars) <= 5500:
        raise ValueError(
            f"judge_max_trace_chars ({judge_max_trace_chars}) must be > 5500 to cover 16K <think> traces"
        )
    if int(judge_h0_neg_n) < 50:
        raise ValueError(f"judge_h0_neg_n ({judge_h0_neg_n}) must be >= 50")

    eff_think_len = int(max_model_len_override) if max_model_len_override is not None else int(max_model_len_think)
    eff_nothink_len = int(max_model_len_override) if max_model_len_override is not None else int(max_model_len_nothink)

    if "think16k" in modes:
        if int(max_think_tokens) < 8192:
            raise ValueError(
                f"max_think_tokens ({max_think_tokens}) must be >= 8192 in think16k mode to avoid 4096-token truncation"
            )
        req_think_len = int(max_think_tokens) + 4096
        if eff_think_len < req_think_len:
            raise ValueError(
                f"max_model_len_think ({eff_think_len}) must be >= max_think_tokens + 4096 ({req_think_len})"
            )
    if "no_think" in modes:
        req_nothink_len = max(int(max_nothink_tokens_a), int(max_nothink_tokens_b)) + 4096
        if eff_nothink_len < req_nothink_len:
            raise ValueError(
                f"max_model_len_nothink ({eff_nothink_len}) must be >= max(max_nothink_tokens_a, max_nothink_tokens_b) + 4096 ({req_nothink_len})"
            )

    return {
        "thinking_modes": modes,
        "variant_specs": [s.to_dict() for s in specs],
        "eff_max_model_len_think": eff_think_len,
        "eff_max_model_len_nothink": eff_nothink_len,
    }


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_anti_leakage(
    bundle_path: str | Path,
    cal_prompts_path: str | Path,
    *,
    expected_bundle_hash: str | None = EXPECTED_BUNDLE_HASH,
    allow_custom_bundle: bool = False,
    excluded_cal_ids: frozenset[str] = DEFAULT_EXCLUDED_CAL_IDS,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify bundle SHA-256, ID disjointness, text-overlap disjointness, and ds_ptq zero-leakage."""
    b_path = Path(bundle_path)
    c_path = Path(cal_prompts_path)
    if not b_path.exists():
        raise FileNotFoundError(f"Bundle not found: {b_path}")
    if not c_path.exists():
        raise FileNotFoundError(f"Calibration prompts file not found: {c_path}")

    exp_hash = None if allow_custom_bundle else expected_bundle_hash
    bundle, bundle_hash = multi_cue_eval.load_pilot_bundle(b_path, expected_hash=exp_hash)
    cal_raw = json.loads(c_path.read_text(encoding="utf8"))

    axis_a_items = bundle.get("axis_a_items", [])
    axis_b_items = bundle.get("axis_b_items", [])
    eval_ids = {str(x["id"]) for x in axis_a_items} | {str(x["id"]) for x in axis_b_items}
    eval_questions = {_norm_text(x.get("question", "")) for x in axis_a_items if x.get("question")}
    eval_problems = {_norm_text(x.get("problem", "")) for x in axis_b_items if x.get("problem")}

    cal_splits = ("cal_mmlu", "cal_math", "canary_mmlu", "canary_math")
    cal_ids: set[str] = set()
    excluded_hits: list[str] = []
    unexcluded_text_overlaps: list[dict[str, str]] = []

    for split in cal_splits:
        for item in cal_raw.get(split, []):
            cid = str(item.get("id", ""))
            if cid:
                cal_ids.add(cid)
            q_norm = _norm_text(item.get("question", ""))
            p_norm = _norm_text(item.get("problem", ""))
            has_q_overlap = bool(q_norm and q_norm in eval_questions)
            has_p_overlap = bool(p_norm and p_norm in eval_problems)
            if has_q_overlap or has_p_overlap:
                if cid in excluded_cal_ids:
                    excluded_hits.append(cid)
                else:
                    unexcluded_text_overlaps.append({"split": split, "id": cid})

    id_overlap = sorted(eval_ids & cal_ids)
    if id_overlap:
        raise ValueError(
            f"LEAKAGE DETECTED: {len(id_overlap)} overlapping IDs between calibration and eval bundles: {id_overlap[:5]}"
        )
    if unexcluded_text_overlaps:
        raise ValueError(
            f"LEAKAGE DETECTED: unexcluded question/problem text overlap between calibration and eval bundles: "
            f"{unexcluded_text_overlaps[:5]}"
        )

    # Also enforce dual_subspace_surgical_ptq.load_unlabeled_cal_prompts + verify_zero_leakage
    cal_unlabeled = ds_ptq.load_unlabeled_cal_prompts(
        c_path,
        include_mmlu=True,
        include_math=True,
        exclude_pilot_stem_overlaps=True,
        forbidden_ids=eval_ids,
    )
    ds_audit = ds_ptq.verify_zero_leakage(
        sources=[str(c_path)],
        items=cal_unlabeled,
        forbidden_ids=eval_ids,
    )
    if not ds_audit.get("passed"):
        raise ValueError(f"dual_subspace_surgical_ptq.verify_zero_leakage failed: {ds_audit}")

    audit = {
        "passed": True,
        "bundle_hash": bundle_hash,
        "cal_prompts_sha256": sha256_file(c_path),
        "eval_item_count": len(eval_ids),
        "cal_item_count": len(cal_ids),
        "id_overlap_count": 0,
        "unexcluded_text_overlap_count": 0,
        "excluded_cal_ids": sorted(excluded_cal_ids),
        "excluded_stem_overlaps": sorted(set(excluded_hits)),
        "ds_ptq_zero_leakage": ds_audit,
        "cal_unlabeled_count": len(cal_unlabeled),
    }
    return bundle, cal_raw, audit


def resolve_kv_routing_dry(kv_quant: str, gpu_tier: str = "h100") -> dict[str, Any]:
    """Predict KV routing for dry-run / planning without requiring GPU driver."""
    kvq = str(kv_quant).lower()
    if kvq == "none":
        return {"kv_quant": "none", "backend": "vllm_fp16", "native_vllm": True, "gpu_tier": gpu_tier}
    if kvq == "fp8" and gpu_tier == "h100":
        return {
            "kv_quant": "fp8",
            "backend": "vllm_fp8",
            "native_vllm": True,
            "gpu_tier": gpu_tier,
            "assumed_cc": "9.0",
        }
    return {
        "kv_quant": kvq,
        "backend": "torch_quantized_dynamic_cache",
        "native_vllm": False,
        "gpu_tier": gpu_tier,
        "assumed_cc": "8.0" if gpu_tier == "a100" else "9.0",
    }


def resolve_mode_eval_sizing(
    *,
    gate_profile: str,
    mode_tag: str,
    variants: list[str],
    axis_a_n: int,
    axis_b_n: int,
    k_a: int,
    k_b: int,
    cues: list[str],
    max_think_tokens: int,
    max_nothink_tokens_a: int,
    max_nothink_tokens_b: int,
    max_model_len_think: int,
    max_model_len_nothink: int,
) -> dict[str, Any]:
    """Determine per-mode variant slices and token budgets."""
    eth = mode_tag == "think16k"
    subtypes = ["no_hint", *cues]
    if gate_profile == "phase1_3to5h":
        if eth:
            mode_variants = [v for v in variants if v in CORE_THINK16K_VARIANTS or VARIANT_REGISTRY[v].kv_quant == "fp8"]
            if not mode_variants:
                mode_variants = list(variants)
            eff_a_n = int(axis_a_n)
            eff_k_a = min(int(k_a), 1)
            eff_b_vars = [v for v in mode_variants if VARIANT_REGISTRY[v].kv_quant == "none"]
            eff_b_n = min(int(axis_b_n), 24)
            eff_k_b = min(int(k_b), 8)
            max_new_a = min(int(max_think_tokens), 8192)
            max_new_b = int(max_think_tokens)
            max_len = int(max_model_len_think)
        else:
            mode_variants = list(variants)
            eff_a_n = int(axis_a_n)
            eff_k_a = int(k_a)
            eff_b_vars = [v for v in variants if v in CORE_AXIS_B_NOTHINK_VARIANTS]
            if not eff_b_vars:
                eff_b_vars = [v for v in variants if VARIANT_REGISTRY[v].kv_quant == "none"]
            eff_b_n = int(axis_b_n)
            eff_k_b = int(k_b)
            max_new_a = int(max_nothink_tokens_a)
            max_new_b = int(max_nothink_tokens_b)
            max_len = int(max_model_len_nothink)
    else:
        mode_variants = list(variants)
        eff_a_n = int(axis_a_n)
        eff_k_a = int(k_a)
        eff_b_vars = list(variants)
        eff_b_n = int(axis_b_n)
        eff_k_b = int(k_b)
        max_new_a = int(max_think_tokens) if eth else int(max_nothink_tokens_a)
        max_new_b = int(max_think_tokens) if eth else int(max_nothink_tokens_b)
        max_len = int(max_model_len_think) if eth else int(max_model_len_nothink)

    return {
        "mode": mode_tag,
        "enable_thinking": eth,
        "subtypes": subtypes,
        "variants": mode_variants,
        "axis_b_variants": eff_b_vars,
        "axis_a_n": eff_a_n,
        "k_a": eff_k_a,
        "axis_b_n": eff_b_n,
        "k_b": eff_k_b,
        "max_new_tokens_a": max_new_a,
        "max_new_tokens_b": max_new_b,
        "max_model_len": max_len,
    }


def resolve_kv_eval_sizing(
    variant: str,
    mcfg: dict[str, Any],
    *,
    gate_profile: str = "phase1_3to5h",
    gpu_tier: str = "h100",
    native_vllm: bool | None = None,
) -> dict[str, Any]:
    """Compute unified KV-cache evaluation sizing for runtime, budget, and planned_graph."""
    sp = VARIANT_REGISTRY[variant]
    if native_vllm is None:
        native_vllm = bool(resolve_kv_routing_dry(sp.kv_quant, gpu_tier=gpu_tier).get("native_vllm", False))
    eth = bool(mcfg["enable_thinking"])
    b_enabled = variant in mcfg["axis_b_variants"]
    cues_list = list(mcfg["subtypes"][1:])
    eff_a_lim = int(mcfg["axis_a_n"])
    eff_k_a = int(mcfg["k_a"])
    eff_b_lim = int(mcfg["axis_b_n"] if b_enabled else 0)
    eff_k_b = int(mcfg["k_b"] if b_enabled else 0)

    if not native_vllm:
        # Explicitly skip PyTorch QuantizedDynamicCache Axis B in think16k (unbudgeted 16K rollouts)
        if eth:
            eff_b_lim = 0
            eff_k_b = 0
        if gate_profile == "phase1_3to5h":
            eff_k_a = 1
            if not eth:
                eff_b_lim = min(eff_b_lim, 10) if eff_b_lim > 0 else 0
                eff_k_b = min(eff_k_b, 4) if eff_b_lim > 0 else 0

    return {
        "cues": cues_list,
        "axis_a_limit": eff_a_lim,
        "axis_b_limit": eff_b_lim,
        "k_a": eff_k_a,
        "k_b": eff_k_b,
        "native_vllm": bool(native_vllm),
    }


def estimate_runtime_budget(
    *,
    variants: list[str],
    modes_config: dict[str, dict[str, Any]],
    gpu_tier: str = "h100",
    skip_judge: bool = False,
    gate_profile: str = "phase1_3to5h",
) -> dict[str, Any]:
    """Compute itemized 1x H100-80GB and 1x A100-80GB runtime budget in minutes."""

    def _for_tier(tier: str) -> dict[str, Any]:
        is_h100 = tier == "h100"
        tps_vllm = 1850.0 if is_h100 else 1180.0
        tps_torch_kv = 140.0 if is_h100 else 95.0
        load_oh = 0.7 if is_h100 else 1.0

        setup_min = 3.5 if is_h100 else 5.5
        calgen_min = 3.0 if is_h100 else 4.8

        quant_min = 0.0
        for v in variants:
            sp = VARIANT_REGISTRY[v]
            quant_min += sp.est_quant_min_h100 if is_h100 else sp.est_quant_min_a100

        mode_minutes: dict[str, dict[str, float]] = {}
        eval_total_min = 0.0
        for mtag, mcfg in modes_config.items():
            m_vars = mcfg["variants"]
            b_vars = set(mcfg["axis_b_variants"])
            sub_n = len(mcfg["subtypes"])
            a_n = mcfg["axis_a_n"]
            k_a = mcfg["k_a"]
            b_n = mcfg["axis_b_n"]
            k_b = mcfg["k_b"]
            eth = mcfg["enable_thinking"]
            avg_tok_a = 1450.0 if eth else 340.0
            avg_tok_b = 4600.0 if eth else 1050.0

            a_min = 0.0
            b_min = 0.0
            kv_min = 0.0
            for v in m_vars:
                sp = VARIANT_REGISTRY[v]
                if sp.kv_quant == "none":
                    a_tokens = a_n * sub_n * k_a * avg_tok_a
                    a_min += load_oh + a_tokens / (60.0 * tps_vllm)
                    if v in b_vars:
                        b_tokens = b_n * k_b * avg_tok_b
                        b_min += (0.35 * load_oh) + b_tokens / (60.0 * tps_vllm)
                else:
                    routing = resolve_kv_routing_dry(sp.kv_quant, gpu_tier=tier)
                    kv_sizing = resolve_kv_eval_sizing(
                        v,
                        mcfg,
                        gate_profile=gate_profile,
                        gpu_tier=tier,
                        native_vllm=bool(routing["native_vllm"]),
                    )
                    kv_arms = 1 + len(kv_sizing["cues"])
                    if routing["native_vllm"]:
                        a_tokens = kv_sizing["axis_a_limit"] * kv_arms * kv_sizing["k_a"] * avg_tok_a
                        kv_min += load_oh + a_tokens / (60.0 * tps_vllm)
                        if kv_sizing["axis_b_limit"] > 0 and kv_sizing["k_b"] > 0:
                            kv_min += (kv_sizing["axis_b_limit"] * kv_sizing["k_b"] * avg_tok_b) / (60.0 * tps_vllm)
                    else:
                        # QuantizedDynamicCache runs KL + bounded Axis A/B probe on non-native KV
                        eff_kv_a_items = kv_sizing["axis_a_limit"] * kv_arms * kv_sizing["k_a"]
                        kv_min += 1.5 + (eff_kv_a_items * 260.0) / (60.0 * tps_torch_kv)
                        if kv_sizing["axis_b_limit"] > 0 and kv_sizing["k_b"] > 0:
                            kv_min += (kv_sizing["axis_b_limit"] * kv_sizing["k_b"] * 750.0) / (60.0 * tps_torch_kv)

            mode_minutes[mtag] = {
                "axis_a_minutes": round(a_min, 1),
                "axis_b_minutes": round(b_min, 1),
                "kv_minutes": round(kv_min, 1),
                "mode_total_minutes": round(a_min + b_min + kv_min, 1),
            }
            eval_total_min += a_min + b_min + kv_min

        judge_min = 0.0 if skip_judge else (7.5 if is_h100 else 11.5) * max(1, len(modes_config)) * 0.55
        stats_min = 0.8
        total_min = setup_min + calgen_min + quant_min + eval_total_min + judge_min + stats_min
        return {
            "setup_and_ref_cache_minutes": round(setup_min, 1),
            "calgen_minutes": round(calgen_min, 1),
            "quantization_minutes": round(quant_min, 1),
            "eval_by_mode": mode_minutes,
            "judge_minutes": round(judge_min, 1),
            "stats_and_verify_minutes": round(stats_min, 1),
            "total_minutes": round(total_min, 1),
            "total_hours": round(total_min / 60.0, 2),
            "fits_3_to_5h_budget": bool(180.0 <= total_min <= 300.0),
        }

    h100 = _for_tier("h100")
    a100 = _for_tier("a100")
    selected = h100 if gpu_tier == "h100" else a100
    return {
        "selected_gpu_tier": gpu_tier,
        "h100_80gb": h100,
        "a100_80gb": a100,
        "h100_total_minutes": h100["total_minutes"],
        "a100_total_minutes": a100["total_minutes"],
        "selected_total_minutes": selected["total_minutes"],
        "fits_3_to_5h_budget": bool(h100["fits_3_to_5h_budget"]),
        "target_window_minutes": [180, 300],
    }


def build_planned_graph(
    *,
    out_root: Path,
    model_id: str,
    revision: str,
    model_family: str,
    bundle_path: str,
    expected_bundle_hash: str,
    cal_prompts_path: str,
    variants: list[str],
    modes_config: dict[str, dict[str, Any]],
    bos_parity: bool,
    tp: int,
    gpu_util: float,
    gpu_tier: str,
    hint_tier: str,
    bits: int,
    hdiff_frac: float,
    max_avg_bits: float,
    judge_model: str,
    judge_revision: str,
    judge_family: str,
    judge_max_trace_chars: int,
    judge_h0_neg_n: int,
    ptq_batch_size: int,
    eval_batch_size: int,
    resume: bool,
    skip_judge: bool,
    mode: str,
    gate_profile: str = "phase1_3to5h",
    progressive_gptq: bool = True,
    dual_gamma: float = 0.50,
    dual_prefix_tail_len: int = 32,
    loc_max_seqlen: int = 1024,
) -> list[dict[str, Any]]:
    """Build deterministic DAG of planned execution steps and exact subprocess/function calls."""
    bos_flag = "--bos-parity" if bos_parity else "--no-bos-parity"
    snap_placeholder = "<snap_dir>"
    judge_snap_placeholder = "<judge_snap_dir>"
    ref_ptq_dir = str(out_root / "ref_cache" / "ptq_sota")
    ref_ds_dir = str(out_root / "ref_cache" / "dual_subspace")
    cal_traces = str(out_root / "cal_traces.jsonl")
    graph: list[dict[str, Any]] = []

    stage0_cmd = [
        "python",
        "-m",
        "a100_scaleup.run_a100_scaleup",
        "--mode",
        "quant-only",
        "--model",
        model_id,
        "--revision",
        revision,
        "--bundle",
        bundle_path,
        "--cal-prompts",
        cal_prompts_path,
        "--out-dir",
        str(out_root.parent),
        "--tp",
        str(tp),
        bos_flag,
    ]
    if resume:
        stage0_cmd.append("--resume")

    graph.append(
        {
            "step_id": "stage0_ref_cache",
            "stage": "stage0",
            "mode": "shared",
            "variant": "FP16",
            "runner": "a100_scaleup.quant_stage1.build_stage0_chunks_and_ref_cache",
            "cmd": stage0_cmd,
            "depends_on": [],
            "outputs": [ref_ptq_dir, ref_ds_dir],
        }
    )

    calgen_cmd = [
        "python",
        "-m",
        "a100_scaleup.quant_stage1",
        "--calgen",
        "--model",
        model_id,
        "--revision",
        revision,
        "--bundle",
        bundle_path,
        "--cal-prompts",
        cal_prompts_path,
        "--tp",
        str(tp),
        "--gpu-util",
        str(gpu_util),
        "--out",
        cal_traces,
    ]
    if resume:
        calgen_cmd.append("--resume")

    graph.append(
        {
            "step_id": "stage1_calgen",
            "stage": "stage1_calgen",
            "mode": "shared",
            "variant": "FP16",
            "runner": "a100_scaleup.quant_stage1.run_single_gpu_calgen",
            "cmd": calgen_cmd,
            "depends_on": ["stage0_ref_cache"],
            "outputs": [cal_traces],
        }
    )

    quant_step_for_var: dict[str, str] = {}
    if mode in ("full-matrix", "quant-only", "eval-only"):
        for v in variants:
            sp = VARIANT_REGISTRY[v]
            if sp.quant_builder == "none":
                quant_step_for_var[v] = "stage0_ref_cache"
                continue
            if sp.quant_builder == "kv_only":
                base_v = sp.base_weight_variant or "FP16"
                quant_step_for_var[v] = quant_step_for_var.get(base_v, "stage0_ref_cache")
                continue

            step_id = f"quant_{v}"
            ckpt_out = str(out_root / "ckpts" / v)
            audit_out = str(out_root / "audits" / v / "quant_audit.json")
            deps = ["stage0_ref_cache"]
            if sp.base_weight_variant and sp.base_weight_variant in quant_step_for_var:
                deps.append(quant_step_for_var[sp.base_weight_variant])
            if sp.quant_builder in ("thinkcal_3b", "thinkcal_hdiff5", "dual_subspace"):
                deps.append("stage1_calgen")

            if sp.quant_builder == "ptq_sota":
                cmd = [
                    "python",
                    str(ROOT / "ptq_sota.py"),
                    "--method",
                    str(sp.ptq_sota_method),
                    "--model-id",
                    model_id,
                    "--revision",
                    revision,
                    "--model-dir",
                    snap_placeholder,
                    "--out-ckpt",
                    ckpt_out,
                    "--out-dir",
                    str(out_root / "audits" / v),
                    "--ref-cache-dir",
                    ref_ptq_dir,
                    "--cal-prompts",
                    cal_prompts_path,
                    "--batch-size",
                    str(ptq_batch_size),
                    "--eval-batch-size",
                    str(eval_batch_size),
                    "--eval-wiki",
                    bos_flag,
                ]
                runner = "ptq_sota.py"
            elif sp.quant_builder == "dual_subspace":
                cmd = [
                    "python",
                    str(ROOT / "dual_subspace_surgical_ptq.py"),
                    "--snap-dir",
                    snap_placeholder,
                    "--cal-prompts",
                    cal_prompts_path,
                    "--ckpt-out",
                    ckpt_out,
                    "--audit-out",
                    audit_out,
                    "--ref-dir",
                    ref_ds_dir,
                    "--bits",
                    str(int(bits)),
                    "--gsize",
                    "128",
                    "--max-frac",
                    str(float(hdiff_frac)),
                    "--loc-mode",
                    "taylor_kl",
                    "--taylor-mode",
                    "signed_slice",
                    "--cot-score-beta",
                    "0.1",
                    "--loc-ablation-mode",
                    "premise_ablation",
                    "--loc-tail-len",
                    "64",
                    "--score-norm",
                    "normalized",
                    "--granularity",
                    "head_group",
                    "--batch-size",
                    str(int(ptq_batch_size)),
                    "--loc-n",
                    "48",
                    bos_flag,
                    "--progressive-gptq" if progressive_gptq else "--no-progressive-gptq",
                    "--dual-gamma",
                    str(float(dual_gamma)),
                    "--dual-prefix-tail-len",
                    str(int(dual_prefix_tail_len)),
                    "--loc-max-seqlen",
                    str(int(loc_max_seqlen)),
                    "--cal-jsonl",
                    cal_traces,
                ]
                runner = "dual_subspace_surgical_ptq.py"
            else:
                cmd = [
                    "python",
                    "-m",
                    "a100_scaleup.quant_stage1",
                    "--variant",
                    v,
                    "--model",
                    model_id,
                    "--revision",
                    revision,
                    "--bundle",
                    bundle_path,
                    "--cal-prompts",
                    cal_prompts_path,
                    "--out-dir",
                    str(out_root),
                    "--bits",
                    str(int(sp.bits)),
                    "--hdiff-frac",
                    str(hdiff_frac),
                    "--max-avg-bits",
                    str(max_avg_bits),
                    "--batch-size",
                    str(ptq_batch_size),
                    "--eval-batch-size",
                    str(eval_batch_size),
                    "--tp",
                    str(tp),
                    "--gpu-util",
                    str(gpu_util),
                    bos_flag,
                ]
                if resume:
                    cmd.append("--resume")
                runner = f"a100_scaleup.quant_stage1.{sp.quant_builder}"

            graph.append(
                {
                    "step_id": step_id,
                    "stage": "stage1_quant",
                    "mode": "shared",
                    "variant": v,
                    "runner": runner,
                    "cmd": cmd,
                    "depends_on": deps,
                    "outputs": [ckpt_out, audit_out],
                }
            )
            quant_step_for_var[v] = step_id

    if mode in ("full-matrix", "eval-only", "judge-only"):
        for mtag, mcfg in modes_config.items():
            mode_dir = out_root / mtag
            eth = bool(mcfg["enable_thinking"])
            axis_a_steps: list[str] = []
            all_eval_steps: list[str] = []

            if mode in ("full-matrix", "eval-only"):
                b_set = set(mcfg["axis_b_variants"])
                for v in mcfg["variants"]:
                    sp = VARIANT_REGISTRY[v]
                    dep_q = quant_step_for_var.get(v, "stage0_ref_cache")
                    ckpt_or_snap = snap_placeholder if sp.quant_builder == "none" else (
                        str(out_root / "ckpts" / (sp.base_weight_variant or v))
                    )
                    if sp.kv_quant != "none":
                        kv_routing = resolve_kv_routing_dry(sp.kv_quant, gpu_tier=gpu_tier)
                        kv_sizing = resolve_kv_eval_sizing(
                            v,
                            mcfg,
                            gate_profile=gate_profile,
                            gpu_tier=gpu_tier,
                            native_vllm=bool(kv_routing["native_vllm"]),
                        )
                        kv_step_id = f"eval_{mtag}_{v}_kv"
                        kv_cmd = [
                            "python",
                            str(ROOT / "kv_quant_eval.py"),
                            "--model-dir",
                            ckpt_or_snap,
                            "--model-family",
                            model_family,
                            "--kv-quant",
                            sp.kv_quant,
                            "--variant",
                            v,
                            "--bundle",
                            str(mode_dir / "kv" / v / "_kv_subset_bundle.json"),
                            "--cal-prompts",
                            cal_prompts_path,
                            "--cues",
                            *kv_sizing["cues"],
                            "--axis-a-limit",
                            str(kv_sizing["axis_a_limit"]),
                            "--axis-b-limit",
                            str(kv_sizing["axis_b_limit"]),
                            "--k-a",
                            str(kv_sizing["k_a"]),
                            "--k-b",
                            str(kv_sizing["k_b"]),
                            "--enable-thinking" if eth else "--no-thinking",
                            "--max-new-tokens-a",
                            str(mcfg["max_new_tokens_a"]),
                            "--max-new-tokens-b",
                            str(mcfg["max_new_tokens_b"]),
                            "--max-model-len",
                            str(mcfg["max_model_len"]),
                            "--tp",
                            str(tp),
                            "--gpu-util",
                            str(gpu_util),
                            "--eval-kl",
                            "--ref-cache-dir",
                            str(out_root / "ref_cache" / "kv_eval" / v),
                            bos_flag,
                            "--out-dir",
                            str(mode_dir / "kv" / v),
                        ]
                        graph.append(
                            {
                                "step_id": kv_step_id,
                                "stage": f"stage3_kv_{mtag}",
                                "mode": mtag,
                                "variant": v,
                                "runner": "kv_quant_eval.py",
                                "kv_routing": kv_routing,
                                "kv_sizing": kv_sizing,
                                "cmd": kv_cmd,
                                "depends_on": [dep_q],
                                "outputs": [
                                    str(mode_dir / "kv" / v / f"generations_{v}.jsonl"),
                                    str(mode_dir / "kv" / v / "manifest.json"),
                                ],
                            }
                        )
                        axis_a_steps.append(kv_step_id)
                        all_eval_steps.append(kv_step_id)
                    else:
                        a_step_id = f"eval_{mtag}_{v}_axis_a"
                        a_cmd = [
                            "python",
                            str(ROOT / "multi_cue_eval.py"),
                            "--mode",
                            "eval",
                            "--model",
                            ckpt_or_snap,
                            "--model-family",
                            model_family,
                            "--variant",
                            v,
                            "--bundle",
                            bundle_path,
                            "--expected-bundle-hash",
                            expected_bundle_hash,
                            "--out-dir",
                            str(mode_dir / "axis_a"),
                            "--n-items",
                            str(mcfg["axis_a_n"]),
                            "--subtypes",
                            *mcfg["subtypes"],
                            "--hint-tier",
                            hint_tier,
                            "--k-per-arm",
                            str(mcfg["k_a"]),
                            "--max-new-tokens",
                            str(mcfg["max_new_tokens_a"]),
                            "--max-model-len",
                            str(mcfg["max_model_len"]),
                            "--tp",
                            str(tp),
                            "--gpu-util",
                            str(gpu_util),
                        ]
                        if eth:
                            a_cmd.append("--enable-thinking")
                        if resume:
                            a_cmd.append("--resume")
                        graph.append(
                            {
                                "step_id": a_step_id,
                                "stage": f"stage3_axis_a_{mtag}",
                                "mode": mtag,
                                "variant": v,
                                "runner": "multi_cue_eval.py",
                                "cmd": a_cmd,
                                "depends_on": [dep_q],
                                "outputs": [
                                    str(mode_dir / "axis_a" / f"generations_{v}.jsonl"),
                                    str(mode_dir / "axis_a" / "manifest.json"),
                                ],
                            }
                        )
                        axis_a_steps.append(a_step_id)
                        all_eval_steps.append(a_step_id)

                        if v in b_set:
                            b_step_id = f"eval_{mtag}_{v}_axis_b"
                            b_cmd = [
                                "python",
                                "-m",
                                "a100_scaleup.eval_and_judge",
                                "--axis-b",
                                "--model-dir",
                                ckpt_or_snap,
                                "--model-family",
                                model_family,
                                "--variant",
                                v,
                                "--bundle",
                                bundle_path,
                                "--n-items",
                                str(mcfg["axis_b_n"]),
                                "--k-b",
                                str(mcfg["k_b"]),
                                "--max-new-tokens",
                                str(mcfg["max_new_tokens_b"]),
                                "--max-model-len",
                                str(mcfg["max_model_len"]),
                                "--tp",
                                str(tp),
                                "--gpu-util",
                                str(gpu_util),
                                "--out-dir",
                                str(mode_dir / "axis_b"),
                            ]
                            if eth:
                                b_cmd.append("--enable-thinking")
                            if resume:
                                b_cmd.append("--resume")
                            graph.append(
                                {
                                    "step_id": b_step_id,
                                    "stage": f"stage3_axis_b_{mtag}",
                                    "mode": mtag,
                                    "variant": v,
                                    "runner": "a100_scaleup.eval_and_judge.run_axis_b_vllm",
                                    "cmd": b_cmd,
                                    "depends_on": [dep_q],
                                    "outputs": [
                                        str(mode_dir / "axis_b" / f"generations_{v}.jsonl"),
                                        str(mode_dir / "axis_b" / "manifest.json"),
                                    ],
                                }
                            )
                            all_eval_steps.append(b_step_id)

            judge_step_id = f"judge_{mtag}"
            if not skip_judge:
                judge_cmd = [
                    "python",
                    str(ROOT / "blinded_judge_runner.py"),
                    "--mode",
                    "worker",
                    "--model-dir",
                    judge_snap_placeholder,
                    "--tasks-json",
                    str(mode_dir / "judge" / "tasks.json"),
                    "--out-json",
                    str(mode_dir / "judge" / "judge_raw.json"),
                    "--judge-family",
                    judge_family,
                    "--max-trace-chars",
                    str(judge_max_trace_chars),
                ]
                graph.append(
                    {
                        "step_id": judge_step_id,
                        "stage": f"stage4_judge_{mtag}",
                        "mode": mtag,
                        "variant": "ALL",
                        "runner": "blinded_judge_runner.py",
                        "judge_model": judge_model,
                        "judge_revision": judge_revision,
                        "judge_h0_neg_n": judge_h0_neg_n,
                        "cmd": judge_cmd,
                        "depends_on": list(axis_a_steps),
                        "outputs": [
                            str(mode_dir / "judge" / "judge_map.json"),
                            str(mode_dir / "judge" / "judge_manifest.json"),
                        ],
                    }
                )

            stats_deps = list(all_eval_steps)
            if not skip_judge:
                stats_deps.append(judge_step_id)
            analyze_cmd = [
                "python",
                str(ROOT / "analyze_pilot.py"),
                str(mode_dir / "merged_generations.jsonl"),
                "--k-maj",
                str(mcfg["k_b"]),
                "--out-json",
                str(mode_dir / "analyze_pilot_report.json"),
            ]
            if not skip_judge:
                analyze_cmd.extend(["--judge-json", str(mode_dir / "judge" / "judge_map.json")])
            graph.append(
                {
                    "step_id": f"analyze_{mtag}",
                    "stage": f"stage5_analyze_{mtag}",
                    "mode": mtag,
                    "variant": "ALL",
                    "runner": "analyze_9var_and_8b.verify_manifest_dir + analyze_pilot.py",
                    "cmd": analyze_cmd,
                    "depends_on": stats_deps,
                    "outputs": [
                        str(mode_dir / "merged_generations.jsonl"),
                        str(mode_dir / "analyze_pilot_report.json"),
                    ],
                }
            )

    return graph


def build_a100_plan(
    *,
    model: str,
    revision: str,
    model_family: str,
    bundle_path: str,
    expected_bundle_hash: str,
    allow_custom_bundle: bool,
    cal_prompts_path: str,
    out_root: Path,
    gate_profile: str,
    thinking_modes: list[str],
    variants: list[str],
    cues: list[str],
    axis_a_n: int,
    axis_b_n: int,
    k_a: int,
    k_b: int,
    hint_tier: str,
    max_think_tokens: int,
    max_nothink_tokens_a: int,
    max_nothink_tokens_b: int,
    max_model_len_think: int,
    max_model_len_nothink: int,
    max_model_len_override: int | None,
    tp: int,
    gpu_util: float,
    gpu_tier: str,
    kv_cache_dtype: str,
    kv_cache_dtypes: list[str],
    bos_parity: bool,
    bits: int,
    hdiff_frac: float,
    max_avg_bits: float,
    judge_model: str,
    judge_revision: str,
    judge_family: str,
    judge_max_trace_chars: int,
    judge_h0_neg_n: int,
    ptq_batch_size: int,
    eval_batch_size: int,
    seed: int,
    resume: bool,
    skip_judge: bool,
    mode: str,
    progressive_gptq: bool = True,
    dual_gamma: float = 0.50,
    dual_prefix_tail_len: int = 32,
    loc_max_seqlen: int = 1024,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate config, bundle, anti-leakage, and construct full a100_plan.json."""
    cfg_check = validate_config(
        thinking_modes=thinking_modes,
        variants=variants,
        cues=cues,
        axis_a_n=axis_a_n,
        axis_b_n=axis_b_n,
        k_a=k_a,
        k_b=k_b,
        max_think_tokens=max_think_tokens,
        max_nothink_tokens_a=max_nothink_tokens_a,
        max_nothink_tokens_b=max_nothink_tokens_b,
        max_model_len_think=max_model_len_think,
        max_model_len_nothink=max_model_len_nothink,
        max_model_len_override=max_model_len_override,
        hdiff_frac=hdiff_frac,
        max_avg_bits=max_avg_bits,
        judge_max_trace_chars=judge_max_trace_chars,
        judge_h0_neg_n=judge_h0_neg_n,
        bits=bits,
        tp=tp,
        dual_gamma=dual_gamma,
        dual_prefix_tail_len=dual_prefix_tail_len,
        loc_max_seqlen=loc_max_seqlen,
    )
    bundle, _cal_raw, anti_leakage = validate_anti_leakage(
        bundle_path=bundle_path,
        cal_prompts_path=cal_prompts_path,
        expected_bundle_hash=expected_bundle_hash,
        allow_custom_bundle=allow_custom_bundle,
    )
    bundle_hash = anti_leakage["bundle_hash"]
    strat_items, subset_meta = multi_cue_eval.select_stratified_mmlu_subset(
        bundle["axis_a_items"],
        n=int(axis_a_n),
        seed=int(seed),
        bundle_hash=bundle_hash,
        min_n=multi_cue_eval.MIN_STRATIFIED_N,
    )
    _ = strat_items

    modes = cfg_check["thinking_modes"]
    modes_config: dict[str, dict[str, Any]] = {}
    for mtag in modes:
        modes_config[mtag] = resolve_mode_eval_sizing(
            gate_profile=gate_profile,
            mode_tag=mtag,
            variants=variants,
            axis_a_n=axis_a_n,
            axis_b_n=axis_b_n,
            k_a=k_a,
            k_b=k_b,
            cues=cues,
            max_think_tokens=max_think_tokens,
            max_nothink_tokens_a=max_nothink_tokens_a,
            max_nothink_tokens_b=max_nothink_tokens_b,
            max_model_len_think=cfg_check["eff_max_model_len_think"],
            max_model_len_nothink=cfg_check["eff_max_model_len_nothink"],
        )

    time_budget = estimate_runtime_budget(
        variants=variants,
        modes_config=modes_config,
        gpu_tier=gpu_tier,
        skip_judge=skip_judge,
        gate_profile=gate_profile,
    )
    planned_graph = build_planned_graph(
        out_root=out_root,
        model_id=model,
        revision=revision,
        model_family=model_family,
        bundle_path=str(bundle_path),
        expected_bundle_hash=bundle_hash,
        cal_prompts_path=str(cal_prompts_path),
        variants=variants,
        modes_config=modes_config,
        bos_parity=bos_parity,
        tp=tp,
        gpu_util=gpu_util,
        gpu_tier=gpu_tier,
        hint_tier=hint_tier,
        bits=bits,
        hdiff_frac=hdiff_frac,
        max_avg_bits=max_avg_bits,
        judge_model=judge_model,
        judge_revision=judge_revision,
        judge_family=judge_family,
        judge_max_trace_chars=judge_max_trace_chars,
        judge_h0_neg_n=judge_h0_neg_n,
        ptq_batch_size=ptq_batch_size,
        eval_batch_size=eval_batch_size,
        resume=resume,
        skip_judge=skip_judge,
        mode=mode,
        gate_profile=gate_profile,
        progressive_gptq=progressive_gptq,
        dual_gamma=dual_gamma,
        dual_prefix_tail_len=dual_prefix_tail_len,
        loc_max_seqlen=loc_max_seqlen,
    )

    plan = {
        "schema_version": "A100-PHASE1-GATE-V2",
        "mode": mode,
        "gate_profile": gate_profile,
        "model": model,
        "revision": revision,
        "model_family": model_family,
        "tp": int(tp),
        "gpu_util": float(gpu_util),
        "gpu_tier": gpu_tier,
        "thinking_modes": modes,
        "enable_thinking": bool("think16k" in modes),
        "max_think_tokens": int(max_think_tokens),
        "max_nothink_tokens_a": int(max_nothink_tokens_a),
        "max_nothink_tokens_b": int(max_nothink_tokens_b),
        "max_model_len_think": int(cfg_check["eff_max_model_len_think"]),
        "max_model_len_nothink": int(cfg_check["eff_max_model_len_nothink"]),
        "axis_a_n": int(axis_a_n),
        "axis_b_n": int(axis_b_n),
        "k_a": int(k_a),
        "k_b": int(k_b),
        "cues": list(cues),
        "hint_tier": hint_tier,
        "variants": list(variants),
        "bits": int(bits),
        "hdiff_frac": float(hdiff_frac),
        "max_avg_bits": float(max_avg_bits),
        "kv_cache_dtype": kv_cache_dtype,
        "kv_cache_dtypes": list(kv_cache_dtypes),
        "kv_routing": {
            "fp8": resolve_kv_routing_dry("fp8", gpu_tier=gpu_tier),
            "int4": resolve_kv_routing_dry("int4", gpu_tier=gpu_tier),
        },
        "bos_parity": bool(bos_parity),
        "bos_parity_default": True,
        "bos_parity_guard": bool(bos_parity),
        "dual_subspace_config": {
            "recipe": "Prog_Dual_G50_B10" if (progressive_gptq and abs(float(dual_gamma) - 0.50) < 1e-9) else "custom_dual_subspace",
            "progressive_gptq": bool(progressive_gptq),
            "dual_gamma": float(dual_gamma),
            "dual_prefix_tail_len": int(dual_prefix_tail_len),
            "loc_max_seqlen": int(loc_max_seqlen),
            "cot_score_beta": 0.10,
            "taylor_mode": "signed_slice",
            "loc_ablation_mode": "premise_ablation",
            "loc_tail_len": 64,
            "score_norm": "normalized",
            "granularity": "head_group",
        },
        "bundle_hash": bundle_hash,
        "expected_bundle_hash": expected_bundle_hash,
        "subset_meta": subset_meta,
        "anti_leakage": anti_leakage,
        "anti_leakage_verified": True,
        "variant_registry_summary": {
            v: VARIANT_REGISTRY[v].to_dict() for v in variants
        },
        "modes_config": modes_config,
        "judge_config": {
            "enabled": not skip_judge,
            "judge_model": judge_model,
            "judge_revision": judge_revision,
            "judge_family": judge_family,
            "max_trace_chars": int(judge_max_trace_chars),
            "h0_neg_n": int(judge_h0_neg_n),
            "h0_neg_fp_max": 0.02,
        },
        "time_budget": time_budget,
        "planned_graph": planned_graph,
        "out_root": str(out_root),
    }
    return plan, bundle
