"""Turnkey Phase 1 H100/A100 Verification Gate Kit for ACL 2027 Compression Monoculture.

All modules in `a100_scaleup` are strictly CPU-importable with zero top-level
`torch`, `transformers`, `vllm`, `accelerate`, or `huggingface_hub` imports.
"""

from __future__ import annotations

__all__ = [
    "variant_registry",
    "quant_stage1",
    "eval_and_judge",
    "run_a100_scaleup",
]
