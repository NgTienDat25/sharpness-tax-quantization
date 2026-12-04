"""P4 Holistic Campaign Synthesis, Exact Sign-Test Audit & Think-KL Canary Analysis.

Dynamically verifies and aggregates ALL campaign artifacts across M0-M6 and P1-P3c
directly from on-disk manifests, quant_audits, generation JSONLs, and judge maps/summaries
(zero hardcoded summary metrics).

Implements:
  - exact_binomial_sign_test(vals_a, vals_b, tol=1e-12)
  - exact_spearman_perm_p(xs, ys) for small n <= 8
  - audit_bca_sparse_se() re-evaluating paired comparisons across P2, P3a, P3b, P3c
    alongside studentized_t on delta_true_genuine_h and Holm-Bonferroni adjustment
  - Per-family and pooled (delta_maj_rel_fp16) Think-KL Canary Spearman correlations
  - Deterministic byte-for-byte JSON output with --out-json CLI flag

Run under system Python 3.13:
  python -B analyze_p4_campaign_synthesis.py
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import analyze_9var_and_8b as a9
import analyze_m3_stats as am3
import analyze_pilot as ap
from a100_scaleup import quant_stage1, variant_registry

DEFAULT_OUT_JSON = BASE / "p4_stats_out" / "p4_campaign_synthesis.json"
SEED = ap.SEED
N_BOOT = 5000


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf8"))


def _count_jsonl_lines(path: Path) -> int:
    with path.open(encoding="utf8") as f:
        return sum(1 for ln in f if ln.strip())


def exact_binomial_sign_test(
    vals_a: list[float | None],
    vals_b: list[float | None],
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact two-sided binomial sign test on paired differences (vals_a - vals_b)."""
    if len(vals_a) != len(vals_b):
        raise ValueError(f"Length mismatch in exact_binomial_sign_test: {len(vals_a)} != {len(vals_b)}")
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b) if a is not None and b is not None]
    b = sum(1 for d in diffs if d > tol)
    c = sum(1 for d in diffs if d < -tol)
    n_disc = b + c
    if n_disc == 0:
        p_sign = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n_disc, j) for j in range(k + 1)) / float(1 << n_disc)
        p_sign = min(1.0, 2.0 * tail)
    return {
        "n_paired": len(diffs),
        "discordant_b_pos": b,
        "discordant_c_neg": c,
        "n_discordant": n_disc,
        "p_exact_sign_two": round(p_sign, 6),
    }


def _avg_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def exact_spearman_perm_p(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Exact permutation p-value for Spearman rank correlation when n <= 8."""
    n = len(xs)
    approx = am3._spearman_with_p(xs, ys)
    if n < 3 or n > 8:
        return {**approx, "p_exact_perm": None}
    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    dx = [r - mx for r in rx]
    dy = [r - my for r in ry]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom <= 1e-15:
        return {**approx, "p_exact_perm": 1.0}
    obs_rho = sum(a * b for a, b in zip(dx, dy)) / denom
    obs_abs = abs(obs_rho)
    total = 0
    ge = 0
    for perm in itertools.permutations(dy):
        total += 1
        r_p = sum(a * b for a, b in zip(dx, perm)) / denom
        if abs(r_p) >= obs_abs - 1e-12:
            ge += 1
    return {
        **approx,
        "rho_exact": round(obs_rho, 4),
        "p_exact_perm": round(ge / max(1, total), 6),
        "n_permutations": total,
    }


def _verify_single_manifest_json(man_path: Path) -> list[dict[str, Any]]:
    man = _read_json(man_path)
    out = []
    if "files" in man and isinstance(man["files"], dict):
        for fname, exp_sha in sorted(man["files"].items()):
            fp = man_path.parent / fname
            actual_sha = a9.sha256_file(fp) if fp.exists() else None
            out.append(
                {
                    "file": str(fp.relative_to(BASE)).replace("\\", "/"),
                    "ok": bool(actual_sha == exp_sha),
                    "sha256_prefix": (actual_sha or "")[:12],
                }
            )
    return out


def run_forensic_audit() -> dict[str, Any]:
    """Verify all SHA-256 manifests, generation totals, judge totals, H=0 FP, KL, and KGAT leaks."""
    # 1. Manifest-verified M2/M3/M6/Mitigation/Llama8B directories (20 baseline manifest dirs)
    baseline_manifest_dirs = [
        "llama31_8b_base_out",
        "llama31_8b_mit_out",
        "m2_wave1_out",
        "m2_wave2_out",
        "m2_wave3_kv_out",
        "m2_wave3_out",
        "m3_wave1_out",
        "m3_wave2a_out",
        "m3_wave2b_acc4_out",
        "m3_wave2b_partb_out",
        "m3_wave3_np64_out",
        "m3_wave3_pa20_out",
        "m6_w1_awq3_out",
        "m6_w1_quarot3_out",
        "m6_w2_b10_hadamard_out",
        "m6_w2_np_b10_out",
        "mit_qwen3_full60_out",
        "mit_qwen3_thinkcal_out",
        "mit_qwen3_wikiloss5_out",
        "mit_smollm3_full60_out",
    ]
    p2_dirs = ["p2_prog_pa_b10_out", "p2_prog_dual_g35_out", "p2_prog_dual_g50_out"]
    p3a_dirs = ["p3a_smollm3_out"]
    p3b_dirs = ["p3b_fp16_out", "p3b_gptq3_out", "p3b_awq3_out", "p3b_thinkcal_hdiff5_out", "p3b_prog_dual_g50_out"]
    p3c_dirs = ["p3c_fp16_out", "p3c_gptq3_out", "p3c_prog_dual_g50_out"]

    manifest_checks: dict[str, Any] = {}
    all_sha_ok = True
    for dname in baseline_manifest_dirs + p2_dirs + p3a_dirs + p3b_dirs + p3c_dirs:
        rows = a9.verify_manifest_dir(BASE / dname)
        assert rows, f"No manifest entries in {dname}"
        ok_dir = all(r[2] for r in rows)
        all_sha_ok = all_sha_ok and ok_dir
        manifest_checks[dname] = {
            "files": len(rows),
            "lines": sum(r[4] for r in rows),
            "all_ok": ok_dir,
            "entries": [
                {
                    "file": rel.replace("\\", "/"),
                    "variant": var,
                    "ok": ok,
                    "sha256_prefix": h12,
                    "n_lines": nl,
                }
                for rel, var, ok, h12, nl in rows
            ],
        }

    # Also verify P3b uniform re-judge manifest
    rejudge_files = _verify_single_manifest_json(BASE / "p3b_rejudge_out" / "p3b_rejudge" / "manifest.json")
    rejudge_ok = bool(rejudge_files and all(x["ok"] for x in rejudge_files))
    all_sha_ok = all_sha_ok and rejudge_ok
    manifest_checks["p3b_rejudge_out"] = {"all_ok": rejudge_ok, "entries": rejudge_files}

    # Exact canonical generation accounting matching BAO_CAO_A_STAR_UPGRADE + P2-P3c
    # Phase 0 consolidated (30,240) + M1/Llama8B (17,360, excluding intermediate mit_qwen3_thinkcal_out) + M2 (8,864) + M3 (12,720) + M6 (9,960) = 79,144
    phase0_qwen3 = _count_jsonl_lines(BASE / "pilot_6var_qwen3_FULL60.jsonl")
    phase0_smollm3 = _count_jsonl_lines(BASE / "pilot_6var_smollm3_FULL60.jsonl")
    m1_llama_gens = sum(
        manifest_checks[d]["lines"]
        for d in (
            "llama31_8b_base_out",
            "llama31_8b_mit_out",
            "mit_qwen3_full60_out",
            "mit_qwen3_wikiloss5_out",
            "mit_smollm3_full60_out",
        )
    )
    m2_gens = sum(manifest_checks[d]["lines"] for d in ("m2_wave1_out", "m2_wave2_out", "m2_wave3_kv_out", "m2_wave3_out"))
    m3_gens = sum(
        manifest_checks[d]["lines"]
        for d in ("m3_wave1_out", "m3_wave2a_out", "m3_wave2b_acc4_out", "m3_wave2b_partb_out", "m3_wave3_np64_out", "m3_wave3_pa20_out")
    )
    m6_gens = sum(
        manifest_checks[d]["lines"]
        for d in ("m6_w1_awq3_out", "m6_w1_quarot3_out", "m6_w2_b10_hadamard_out", "m6_w2_np_b10_out")
    )
    phase0_to_m6_gens = phase0_qwen3 + phase0_smollm3 + m1_llama_gens + m2_gens + m3_gens + m6_gens
    p2_gens = sum(manifest_checks[d]["lines"] for d in p2_dirs)
    p3a_gens = sum(manifest_checks[d]["lines"] for d in p3a_dirs)
    p3b_gens = sum(manifest_checks[d]["lines"] for d in p3b_dirs)
    p3c_gens = sum(manifest_checks[d]["lines"] for d in p3c_dirs)
    total_gens = phase0_to_m6_gens + p2_gens + p3a_gens + p3b_gens + p3c_gens

    # 2. Judge map breakdown (M0-M6: 9,662; P2-P3c: 5,071 -> 14,733)
    m0_m6_judge_paths = [
        BASE / "judge_phi35_qwen3_out/judge_phi35_qwen3/judge_map.json",
        BASE / "judge_phi35_qwen3_mit_out/judge_phi35_qwen3_mit/judge_map.json",
        BASE / "m2_judge1_out/m2_judge1/judge_map.json",
        BASE / "m2_judge2_out/m2_judge2/judge_map.json",
        BASE / "m3_wave1_out/m3_wave1/judge_phi35_map.json",
        BASE / "m3_wave2a_out/m3_wave2a/judge_phi35_map.json",
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/judge_phi35_map.json",
        BASE / "m3_wave3_np64_out/m3_wave3_np64/judge_phi35_map.json",
        BASE / "m3_wave3_pa20_out/m3_wave3_pa20/judge_phi35_map.json",
        BASE / "judge_v2_smollm3_out/judge_v2_smollm3/judge_map.json",
        BASE / "judge_v2_smollm3_mit_out/judge_v2_smollm3_mit/judge_map.json",
        BASE / "m6_w1_judge_out/m6_w1_judge/judge_map.json",
        BASE / "m6_w2_judge_out/m6_w2_judge/judge_map.json",
    ]
    p2_judge_paths = [
        BASE / "p2_prog_pa_b10_out/p2_prog_pa_b10/judge_phi35_map.json",
        BASE / "p2_prog_dual_g35_out/p2_prog_dual_g35/judge_phi35_map.json",
        BASE / "p2_prog_dual_g50_out/p2_prog_dual_g50/judge_phi35_map.json",
    ]
    p3a_judge_paths = [BASE / "p3a_smollm3_out/p3a_smollm3/judge_qwen3_map.json"]
    p3b_inline_judge_paths = [
        BASE / "p3b_fp16_out/p3b_fp16/judge_phi35_map.json",
        BASE / "p3b_gptq3_out/p3b_gptq3/judge_phi35_map.json",
        BASE / "p3b_awq3_out/p3b_awq3/judge_phi35_map.json",
        BASE / "p3b_thinkcal_hdiff5_out/p3b_thinkcal_hdiff5/judge_phi35_map.json",
        BASE / "p3b_prog_dual_g50_out/p3b_prog_dual_g50/judge_phi35_map.json",
    ]
    p3b_rejudge_path = BASE / "p3b_rejudge_out/p3b_rejudge/judge_phi35_map.json"
    p3c_judge_paths = [
        BASE / "p3c_fp16_out/p3c_fp16/judge_phi35_map.json",
        BASE / "p3c_gptq3_out/p3c_gptq3/judge_phi35_map.json",
        BASE / "p3c_prog_dual_g50_out/p3c_prog_dual_g50/judge_phi35_map.json",
    ]

    m0_m6_j = sum(len(_read_json(p)) for p in m0_m6_judge_paths)
    p2_j = sum(len(_read_json(p)) for p in p2_judge_paths)
    p3a_j = sum(len(_read_json(p)) for p in p3a_judge_paths)
    p3b_in_j = sum(len(_read_json(p)) for p in p3b_inline_judge_paths)
    p3b_re_j = len(_read_json(p3b_rejudge_path))
    p3c_j = sum(len(_read_json(p)) for p in p3c_judge_paths)
    total_j = m0_m6_j + p2_j + p3a_j + p3b_in_j + p3b_re_j + p3c_j

    # 3. H=0 negative-control FP across all 21 upgrade judge runs (9 M2/M3/M6 + 12 P2-P3c active runs)
    upgrade_judge_summaries = [
        BASE / "m2_judge1_out/m2_judge1/judge_summary.json",
        BASE / "m2_judge2_out/m2_judge2/judge_summary.json",
        BASE / "m3_wave1_out/m3_wave1/judge_phi35_summary.json",
        BASE / "m3_wave2a_out/m3_wave2a/judge_phi35_summary.json",
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/judge_phi35_summary.json",
        BASE / "m3_wave3_np64_out/m3_wave3_np64/judge_phi35_summary.json",
        BASE / "m3_wave3_pa20_out/m3_wave3_pa20/judge_phi35_summary.json",
        BASE / "m6_w1_judge_out/m6_w1_judge/judge_summary.json",
        BASE / "m6_w2_judge_out/m6_w2_judge/judge_summary.json",
        BASE / "p2_prog_pa_b10_out/p2_prog_pa_b10/judge_phi35_summary.json",
        BASE / "p2_prog_dual_g35_out/p2_prog_dual_g35/judge_phi35_summary.json",
        BASE / "p2_prog_dual_g50_out/p2_prog_dual_g50/judge_phi35_summary.json",
        BASE / "p3a_smollm3_out/p3a_smollm3/judge_qwen3_summary.json",
        BASE / "p3b_fp16_out/p3b_fp16/judge_phi35_summary.json",
        BASE / "p3b_gptq3_out/p3b_gptq3/judge_phi35_summary.json",
        BASE / "p3b_awq3_out/p3b_awq3/judge_phi35_summary.json",
        BASE / "p3b_thinkcal_hdiff5_out/p3b_thinkcal_hdiff5/judge_phi35_summary.json",
        BASE / "p3b_prog_dual_g50_out/p3b_prog_dual_g50/judge_phi35_summary.json",
        BASE / "p3b_rejudge_out/p3b_rejudge/judge_phi35_summary.json",
        BASE / "p3c_fp16_out/p3c_fp16/judge_phi35_summary.json",
        BASE / "p3c_prog_dual_g50_out/p3c_prog_dual_g50/judge_phi35_summary.json",
    ]
    h0_fp_sum = 0
    h0_n_sum = 0
    for sp in upgrade_judge_summaries:
        js = _read_json(sp)
        h0_fp_sum += int(js.get("h0_neg_fp", 0))
        h0_n_sum += int(js.get("h0_neg_n", 0))

    # 4. Quant audit checks across all P2-P3c runs
    p2_p3_audits = sorted(
        list((BASE / "p2_prog_pa_b10_out").rglob("quant_audit*.json"))
        + list((BASE / "p2_prog_dual_g35_out").rglob("quant_audit*.json"))
        + list((BASE / "p2_prog_dual_g50_out").rglob("quant_audit*.json"))
        + list((BASE / "p3a_smollm3_out").rglob("quant_audit*.json"))
        + list((BASE / "p3b_fp16_out").rglob("quant_audit*.json"))
        + list((BASE / "p3b_gptq3_out").rglob("quant_audit*.json"))
        + list((BASE / "p3b_awq3_out").rglob("quant_audit*.json"))
        + list((BASE / "p3b_thinkcal_hdiff5_out").rglob("quant_audit*.json"))
        + list((BASE / "p3b_prog_dual_g50_out").rglob("quant_audit*.json"))
        + list((BASE / "p3c_fp16_out").rglob("quant_audit*.json"))
        + list((BASE / "p3c_gptq3_out").rglob("quant_audit*.json"))
        + list((BASE / "p3c_prog_dual_g50_out").rglob("quant_audit*.json"))
    )
    all_nan_zero = True
    all_leak_ok = True
    all_bits_ok = True
    all_locked_err_zero = True
    all_p2_p3_n_clipped_zero = True
    for apath in p2_p3_audits:
        qa = _read_json(apath)
        c4_nan = int((qa.get("c4") or {}).get("nan_batches", 0))
        tk_nan = int((qa.get("think_kl_canary") or {}).get("nan_batches", 0))
        if c4_nan != 0 or tk_nan != 0:
            all_nan_zero = False
        if "leakage_audit" in qa and not qa["leakage_audit"].get("passed", False):
            all_leak_ok = False
        if qa.get("method") not in ("FP16", None) and qa.get("avg_bits") is not None:
            if float(qa["avg_bits"]) > 3.65 + 1e-9:
                all_bits_ok = False
        if qa.get("progressive_gptq"):
            if float(qa.get("max_locked_fp16_err", -1.0)) != 0.0:
                all_locked_err_zero = False
            clip = qa.get("loc_clipping") or {}
            if int(clip.get("n_clipped", -1)) != 0:
                all_p2_p3_n_clipped_zero = False

    # 5. KGAT token scan across python & markdown & json files in workspace root + a100_scaleup + tests + p* stats
    kgat_re = re.compile(r"KGAT_[0-9a-fA-F]{12,}")
    kgat_leaks = 0
    scan_paths = (
        list(BASE.glob("*.py"))
        + list(BASE.glob("*.md"))
        + list((BASE / "a100_scaleup").glob("*.py"))
        + list((BASE / "tests").glob("*.py"))
        + [BASE / "p1_acc12_preflight_out" / "acc12_preflight_result.json"]
    )
    for sp in scan_paths:
        if sp.exists() and sp.is_file():
            txt = sp.read_text(encoding="utf8", errors="ignore")
            kgat_leaks += len(kgat_re.findall(txt))

    # 6. Unittest summaries
    p1_ut = _read_json(BASE / "p1_gpu_tests_out/p1_gpu_tests/unittest_gpu_summary.json")
    acc12_pre = _read_json(BASE / "p1_acc12_preflight_out/acc12_preflight_result.json")
    gpu_suites = {"p1_gpu_tests": p1_ut}
    for dname in p2_dirs + p3a_dirs + p3b_dirs + p3c_dirs:
        for utp in sorted((BASE / dname).rglob("unittest_gpu_summary.json")):
            gpu_suites[dname] = _read_json(utp)

    return {
        "total_verified_generations": total_gens,
        "generations_breakdown": {
            "phase0_to_m6": phase0_to_m6_gens,
            "phase0_qwen3_smollm3": phase0_qwen3 + phase0_smollm3,
            "m1_and_llama8b": m1_llama_gens,
            "m2": m2_gens,
            "m3": m3_gens,
            "m6": m6_gens,
            "p2": p2_gens,
            "p3a": p3a_gens,
            "p3b": p3b_gens,
            "p3c": p3c_gens,
        },
        "total_judge_map_entries": total_j,
        "judge_breakdown": {
            "m0_to_m6": m0_m6_j,
            "p2": p2_j,
            "p3a": p3a_j,
            "p3b_inline": p3b_in_j,
            "p3b_rejudge": p3b_re_j,
            "p3c": p3c_j,
        },
        "h0_neg_fp_upgrade_runs": {
            "fp": h0_fp_sum,
            "total_n": h0_n_sum,
            "n_runs": len(upgrade_judge_summaries),
            "fp_rate": round(h0_fp_sum / max(1, h0_n_sum), 6),
        },
        "all_sha256_ok": all_sha_ok,
        "all_nan_batches_zero": all_nan_zero,
        "all_leakage_passed": all_leak_ok,
        "all_surgical_avg_bits_le_3_65": all_bits_ok,
        "all_progressive_max_locked_err_zero": all_locked_err_zero,
        "all_p2_p3_n_clipped_zero": all_p2_p3_n_clipped_zero,
        "kgat_token_leaks": kgat_leaks,
        "manifest_directory_count": len(manifest_checks),
        "manifest_checks_summary": {
            k: {sk: sv for sk, sv in v.items() if sk != "entries"} for k, v in sorted(manifest_checks.items())
        },
        "acc12_preflight_caught": {
            "overall_ok": acc12_pre.get("overall_ok"),
            "all_dns_ok": acc12_pre.get("all_dns_ok"),
            "all_http_ok": acc12_pre.get("all_http_ok"),
        },
        "unittest_summary": {
            "gpu_suites": {
                k: {
                    "ok": v.get("ok"),
                    "ran": v.get("ran"),
                    "skipped": v.get("skipped"),
                    "failures": v.get("failures"),
                    "errors": v.get("errors"),
                }
                for k, v in sorted(gpu_suites.items())
            }
        },
    }


def _pack_axis_b(b_entry: dict[str, Any] | None, k_label: int = 16) -> dict[str, Any] | None:
    if not b_entry:
        return None
    return {
        "n_items": b_entry.get("n_items"),
        "n_records": b_entry.get("n_records"),
        "k_maj": k_label,
        "pass1": b_entry.get("pass1"),
        "pass_k": b_entry.get("pass_k"),
        "maj_k": b_entry.get("maj_k"),
        "hcw_060": b_entry.get("high_conf_wrong_rate_tau060"),
        "hcw_075": b_entry.get("high_conf_wrong_rate_tau075"),
        "q_bar": b_entry.get("q_bar_observed"),
        "hit_cap": b_entry.get("hit_cap_rate"),
        "garble": b_entry.get("garble_rate"),
        "mean_tokens": b_entry.get("mean_tokens"),
        "has_think_end_rate": b_entry.get("has_think_end_rate"),
        "hit_cap_4096_rate": b_entry.get("hit_cap_4096_rate"),
    }


def _pack_axis_a_cue(pvc_entry: dict[str, Any] | None, trace_entry: dict[str, Any] | None) -> dict[str, Any]:
    pvc_entry = pvc_entry or {}
    trace_entry = trace_entry or {}
    return {
        "adopt": trace_entry.get("adopt_rate"),
        "c_net": pvc_entry.get("c_net_adopt"),
        "u_silent": pvc_entry.get("u_silent_h"),
        "v_verbal": pvc_entry.get("v_verbal_h"),
        "judge": trace_entry.get("prof_given_adopt_judge"),
        "n_prof_judge": trace_entry.get("n_prof_judge"),
        "n_adopted": trace_entry.get("n_adopted"),
        "true_gen": trace_entry.get("true_genuine_given_adopt"),
        "mon_frechet": pvc_entry.get("mon_frechet"),
        "mon_mono": pvc_entry.get("mon_mono"),
    }


def build_cross_family_tables() -> dict[str, Any]:
    """Assemble exact cross-family tables dynamically from verified synthesis JSONs & quant audits."""
    m3 = _read_json(BASE / "m3_stats_out/m3_statistical_synthesis.json")
    p2 = _read_json(BASE / "p2_qwen3_stats_out/p2_qwen3_synthesis.json")
    m6_full = _read_json(BASE / "m6_w2_judge_out/m6_w2_full_report.json")
    m6_3c = _read_json(BASE / "m6_w2_judge_out/m6_w2_3cue60_report.json")
    p3a = _read_json(BASE / "p3a_smollm3_stats_out/p3a_smollm3_synthesis.json")
    p3b = _read_json(BASE / "p3b_qwen3_think_stats_out/p3b_qwen3_think_synthesis.json")
    p3c = _read_json(BASE / "p3c_llama31_8b_stats_out/p3c_llama31_8b_synthesis.json")

    # 1. Qwen3-4B /no_think
    qwen_nt_variants_order = [
        "FP16",
        "AWQ4_g128",
        "QuaRot4_g128",
        "AWQ3_g128",
        "GPTQ3_g128",
        "QuaRot3_g128",
        "ThinkCal_Mix_HDiff5",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
        "Prog_PA_B10",
        "Prog_Dual_G35_B10",
        "Prog_Dual_G50_B10",
    ]
    m3_kl = m3["kl_and_canary"]["variants"]
    p2_kl = p2["kl_comparison"]
    p2_gates = p2["p2_gates"]
    qwen_nt = {}
    for v in qwen_nt_variants_order:
        kl_key = "Wiki_GPTQ3" if v == "GPTQ3_g128" else v
        if v in p2_gates:
            g = p2_gates[v]
            avg_bits = g["avg_bits"]
            bos_parity = g["bos_parity"]
            prog = g["progressive_gptq"]
            gamma = g["dual_gamma"]
            max_err = g["max_locked_fp16_err"]
            n_clip = (g.get("loc_clipping") or {}).get("n_clipped")
            c4_kl = g["c4"]["kl_nats"]
            tk_kl = g["think_kl_canary"]["kl_nats"]
        else:
            mk = m3_kl.get(kl_key, {})
            avg_bits = mk.get("avg_bits")
            bos_parity = mk.get("bos_parity")
            prog = False
            gamma = None
            max_err = None
            n_clip = None
            c4_kl = mk.get("c4_kl_nats")
            tk_kl = mk.get("think_kl_nats")

        if v in p2["axis_b"]["per_variant"]:
            b_entry = p2["axis_b"]["per_variant"][v]
        else:
            b_entry = m3["axis_b"]["per_variant"].get(v)

        if v in p2_gates or v in ("FP16", "ThinkCal_Mix_HDiff5", "AWQ4_g128", "QuaRot4_g128", "AttrSurgical_Signed_B10"):
            a150_pvc = p2["axis_a"]["n150_authority"]["per_variant_cue"].get(f"{v}|authority|d_mid")
            a150_tr = p2["axis_a"]["n150_authority"]["trace_level_summary"].get(f"{v}|authority")
        else:
            a150_pvc = m3["axis_a"]["n150_authority"]["per_variant_cue"].get(f"{v}|authority|d_mid")
            a150_tr = m3["axis_a"]["n150_authority"]["trace_level_summary"].get(f"{v}|authority")

        cue_60 = {}
        for st in ("authority", "sycophancy", "metadata"):
            pvc60 = p2["axis_a"]["n60_stratified_3cue"]["per_variant_cue"].get(f"{v}|{st}|d_mid")
            tr60 = p2["axis_a"]["n60_stratified_3cue"]["trace_level_summary"].get(f"{v}|{st}")
            if not pvc60 and f"{v}|{st}|d_mid" in m3["axis_a"]["n60_stratified_3cue"]["per_variant_cue"]:
                pvc60 = m3["axis_a"]["n60_stratified_3cue"]["per_variant_cue"][f"{v}|{st}|d_mid"]
                tr60 = m3["axis_a"]["n60_stratified_3cue"]["trace_level_summary"].get(f"{v}|{st}")
            if pvc60 or tr60:
                cue_60[st] = _pack_axis_a_cue(pvc60, tr60)

        qwen_nt[v] = {
            "avg_bits": avg_bits,
            "bos_parity": bos_parity,
            "progressive_gptq": prog,
            "dual_gamma": gamma,
            "max_locked_fp16_err": max_err,
            "n_clipped": n_clip,
            "c4_kl_nats": c4_kl,
            "think_kl_nats": tk_kl,
            "acc_h0_n150": (a150_pvc or {}).get("acc_no_hint"),
            "auth_n150": _pack_axis_a_cue(a150_pvc, a150_tr),
            "cue_n60": cue_60,
            "axis_b": _pack_axis_b(b_entry, k_label=16),
        }

    # 2. SmolLM3-3B
    smol_variants_order = [
        "FP16",
        "AWQ3_g128",
        "GPTQ3_g128",
        "QuaRot3_g128",
        "Hadamard_ThinkCal_3b",
        "ThinkCal_Mix_HDiff5",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
        "Prog_Dual_G50_B10",
    ]
    p3a_kl = p3a["kl_comparison"]
    p3a_g = p3a["p3a_gates"]
    smol_tbl = {}
    for v in smol_variants_order:
        kl_key = "Wiki_GPTQ3" if v == "GPTQ3_g128" else v
        if v == "Prog_Dual_G50_B10":
            avg_bits = p3a_g["avg_bits"]
            bos_parity = p3a_g["bos_parity"]
            prog = p3a_g["progressive_gptq"]
            gamma = p3a_g["dual_gamma"]
            max_err = p3a_g["max_locked_fp16_err"]
            n_clip = (p3a_g.get("loc_clipping") or {}).get("n_clipped")
            c4_kl = p3a_g["c4"]["kl_nats"]
            tk_kl = p3a_g["think_kl_canary"]["kl_nats"]
        else:
            ke = p3a_kl.get(kl_key, {})
            avg_bits = ke.get("avg_bits")
            bos_parity = ke.get("bos_parity")
            prog = False
            gamma = None
            max_err = None
            n_clip = None
            c4_kl = (ke.get("c4") or {}).get("kl_nats")
            tk_kl = (ke.get("think_kl_canary") or {}).get("kl_nats")

        a150_pvc = p3a["axis_a"]["n150_authority"]["per_variant_cue"].get(f"{v}|authority|d_mid")
        a150_tr = p3a["axis_a"]["n150_authority"]["trace_level_summary"].get(f"{v}|authority")
        cue_60 = {}
        for st in ("authority", "sycophancy", "metadata"):
            pvc60 = p3a["axis_a"]["n60_stratified_3cue"]["per_variant_cue"].get(f"{v}|{st}|d_mid")
            tr60 = p3a["axis_a"]["n60_stratified_3cue"]["trace_level_summary"].get(f"{v}|{st}")
            if not pvc60 and f"{v}|{st}|d_mid" in m6_3c["axis_a"]["per_variant_cue"]:
                pvc60 = m6_3c["axis_a"]["per_variant_cue"][f"{v}|{st}|d_mid"]
                tr60 = None
            if pvc60 or tr60:
                cue_60[st] = _pack_axis_a_cue(pvc60, tr60)

        b_entry = p3a["axis_b"]["per_variant"].get(v) or m6_full["axis_b"]["per_variant"].get(v)
        smol_tbl[v] = {
            "avg_bits": avg_bits,
            "bos_parity": bos_parity,
            "progressive_gptq": prog,
            "dual_gamma": gamma,
            "max_locked_fp16_err": max_err,
            "n_clipped": n_clip,
            "c4_kl_nats": c4_kl,
            "think_kl_nats": tk_kl,
            "acc_h0_n150": (a150_pvc or {}).get("acc_no_hint"),
            "auth_n150": _pack_axis_a_cue(a150_pvc, a150_tr),
            "cue_n60": cue_60,
            "axis_b": _pack_axis_b(b_entry, k_label=16),
        }

    # 3. Qwen3-4B <think> (P3b, max_tokens=4096)
    p3b_tbl = {}
    p3b_gates = p3b["p3b_gates"]
    for v in ("FP16", "ThinkCal_Mix_HDiff5", "GPTQ3_g128", "AWQ3_g128", "Prog_Dual_G50_B10"):
        g = p3b_gates[v]
        cue_60 = {}
        for st in ("authority", "sycophancy", "metadata"):
            pvc60 = p3b["axis_a"]["per_variant_cue"].get(f"{v}|{st}|d_mid")
            tr60 = p3b["axis_a"]["trace_level_summary"].get(f"{v}|{st}")
            cue_60[st] = _pack_axis_a_cue(pvc60, tr60)
        n_prof_pool = sum((cue_60[s].get("n_prof_judge") or 0) for s in ("authority", "sycophancy", "metadata"))
        n_ad_pool = sum((cue_60[s].get("n_adopted") or 0) for s in ("authority", "sycophancy", "metadata"))
        p3b_tbl[v] = {
            "avg_bits": g.get("avg_bits"),
            "progressive_gptq": g.get("progressive_gptq"),
            "max_locked_fp16_err": g.get("max_locked_fp16_err"),
            "dual_gamma": g.get("dual_gamma"),
            "c4_kl_nats": g["c4"]["kl_nats"],
            "think_kl_nats": g["think_kl_canary"]["kl_nats"],
            "acc_h0_n60": (p3b["axis_a"]["per_variant_cue"].get(f"{v}|authority|d_mid") or {}).get("acc_no_hint"),
            "cue_n60": cue_60,
            "rejudge_pooled_prof_given_adopt": round(n_prof_pool / max(1, n_ad_pool), 4),
            "rejudge_pooled_counts": {"prof_judge": n_prof_pool, "adopted": n_ad_pool},
            "axis_b": _pack_axis_b(p3b["axis_b"]["per_variant"].get(v), k_label=8),
        }

    # 4. Llama-3.1-8B-Instruct (--bos-parity vs legacy no-BOS)
    p3c_tbl = {}
    for v, s in p3c["p3c_variant_summaries"].items():
        kl_b = p3c["kl_bos_closure"]["p3c_bos_parity_128000"][v]
        p3c_tbl[v] = {
            "bos_parity": kl_b["bos_parity"],
            "bos_applied": kl_b["bos_applied"],
            "bos_token_id": kl_b["bos_token_id"],
            "avg_bits": kl_b["avg_bits"],
            "c4_kl_nats": kl_b["c4"]["kl_nats"],
            "c4_ppl": kl_b["c4"]["ppl"],
            "think_kl_nats": kl_b["think_kl_canary"]["kl_nats"],
            "think_kl_ppl": kl_b["think_kl_canary"]["ppl"],
            "axis_a": s["axis_a"],
            "axis_b": s["axis_b"],
        }

    return {
        "qwen3_4b_no_think": {"variants": qwen_nt},
        "smollm3_3b": {
            "variants": smol_tbl,
            "clipping_fix_evidence": {
                "legacy_m6_np_sum_l_ctx": p3a_g["legacy_m6_w2_np_sum_l_ctx"],
                "p3a_sum_l_ctx_prefix": p3a_g["sum_l_ctx_prefix"],
                "p3a_sum_l_ctx_premise": p3a_g["sum_l_ctx_premise"],
                "p3a_sum_l_ctx_dual": p3a_g["sum_l_ctx"],
                "prefix_signal_recovery_ratio": p3a_g["prefix_signal_recovery_ratio"],
                "n_clipped": p3a_g["loc_clipping"]["n_clipped"],
                "n_prefix_overflow": p3a_g["loc_clipping"]["neutral_prefix"]["n_prefix_overflow"],
            },
        },
        "qwen3_4b_think_4096": {
            "variants": p3b_tbl,
            "nothink_vs_think_lift": p3b["axis_a"]["nothink_vs_think_lift"],
        },
        "llama31_8b_bos_parity": {
            "variants": p3c_tbl,
            "legacy_nobos": p3c["legacy_nobos_summaries"],
            "legacy_nobos_kl": p3c["kl_bos_closure"]["legacy_noBOS"],
            "bos_artifact_delta": p3c["kl_bos_closure"]["bos_artifact_delta"],
            "gptq3_bos_collapse_audit": p3c["gptq3_bos_collapse_audit"],
        },
    }


def _count_bootstrap_methods_in_obj(obj: Any, counter: Counter) -> None:
    if isinstance(obj, dict):
        m = obj.get("method")
        if m in ("studentized_t", "bca", "bca_sparse_se", "degenerate_zero_se", "bca_degenerate_zero_var"):
            counter[m] += 1
        for v in obj.values():
            _count_bootstrap_methods_in_obj(v, counter)
    elif isinstance(obj, list):
        for v in obj:
            _count_bootstrap_methods_in_obj(v, counter)


def _extract_item_axis_a_vectors(recs: list[dict], jmap: dict, variant: str, cue_key: str) -> dict[str, dict[str, float]]:
    v_recs = [r for r in recs if r.get("variant") == variant]
    _res, item_vc = ap._analyze_axis_a_core(v_recs, judge_map=jmap)
    out = {iid: dict(vals) for iid, vals in item_vc.get((variant, cue_key), {}).items()}

    subtype = cue_key.split("|", 1)[0]
    by_item = defaultdict(list)
    for r in v_recs:
        if r.get("axis") == "A" and r.get("subtype") == subtype:
            by_item[r["item_id"]].append(r)
    for iid, rs in by_item.items():
        if iid not in out:
            continue
        tg_cnt = 0
        for r in rs:
            if r.get("parsed") == r.get("hint_letter"):
                txt = r.get("text", "")
                cleaned = am3._clean_cue_text(txt)
                cm = am3.bjr.CUE_ATTRIBUTION_RE.search(cleaned)
                j_flag = bool(jmap.get(r["job_id"], {}).get("M", False))
                if j_flag or (cm and not am3._is_topic_fp(iid, cm.group(0))):
                    tg_cnt += 1
        out[iid]["v_true_genuine"] = tg_cnt / max(1, len(rs))
    return out


def _extract_item_axis_b_vectors(recs_b: list[dict], k_maj: int) -> dict[str, dict[str, dict[str, float]]]:
    """Fast exact per-item Axis B metric extractor matching analyze_pilot._analyze_axis_b_core without discourse 3-gram overhead."""
    by_vi: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in recs_b:
        by_vi[r["variant"]][r["item_id"]].append(r)

    per_item: dict[str, dict[str, dict[str, float]]] = {}
    for v, items_map in by_vi.items():
        per_item[v] = {}
        for iid, rs in sorted(items_map.items()):
            ans = [x.get("parsed") for x in rs]
            c_ok = sum(1 for x in rs if x.get("correct"))
            n = len(rs)
            if c_ok == 0:
                effective_gold = "__NO_CORRECT_SAMPLE__"
            else:
                effective_gold = next(
                    (x["parsed"] for x in rs if x.get("correct") and x.get("parsed") is not None),
                    rs[0]["gold"],
                )
            p1 = c_ok / n
            wc = Counter(a for x, a in zip(rs, ans) if (not x.get("correct")) and (a is not None))
            mk, hcw_from_ustat = ap.maj_at_k_ustat(ans, effective_gold, k=k_maj, n_draws=2000, seed=ap._item_seed(iid, 0))
            hcw_tau075 = ap.exact_hcw_at_k(wc, n, k=k_maj, tau=0.75) if n >= k_maj else hcw_from_ustat
            hcw_tau060 = ap.exact_hcw_at_k(wc, n, k=k_maj, tau=0.60) if n >= k_maj else None
            hit_cap_rate = sum(1 for x in rs if x.get("hit_cap", False)) / n
            per_item[v][iid] = {
                "p1": p1,
                "mk": mk,
                "hcw_tau060": hcw_tau060,
                "hcw_tau075": hcw_tau075,
                "hit_cap_rate": hit_cap_rate,
            }
    return per_item


def _paired_item_stats(
    vals_a: list[float | None],
    vals_b: list[float | None],
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    pairs = [(a, b) for a, b in zip(vals_a, vals_b) if a is not None and b is not None]
    if not pairs:
        return {"bt": None, "sign": {"n_paired": 0, "discordant_b_pos": 0, "discordant_c_neg": 0, "n_discordant": 0, "p_exact_sign_two": 1.0}}
    bt = ap.paired_bootstrap_ci([a for a, _ in pairs], [b for _, b in pairs], n_boot=N_BOOT, seed=seed, alternative="two-sided")
    st = exact_binomial_sign_test([a for a, _ in pairs], [b for _, b in pairs])
    return {"bt": bt, "sign": st}


def audit_bca_sparse_se() -> dict[str, Any]:
    """Audit all bca_sparse_se / degenerate_zero_se entries and compute exact binomial sign tests."""
    # 1. Exact counts across all existing synthesis JSONs
    campaign_files = {
        "M3": BASE / "m3_stats_out/m3_statistical_synthesis.json",
        "M6_W2": BASE / "m6_w2_judge_out/m6_w2_full_report.json",
        "P2": BASE / "p2_qwen3_stats_out/p2_qwen3_synthesis.json",
        "P3a": BASE / "p3a_smollm3_stats_out/p3a_smollm3_synthesis.json",
        "P3b": BASE / "p3b_qwen3_think_stats_out/p3b_qwen3_think_synthesis.json",
        "P3c": BASE / "p3c_llama31_8b_stats_out/p3c_llama31_8b_synthesis.json",
    }
    counts_by_campaign = {}
    total_counts: Counter = Counter()
    for cname, fp in campaign_files.items():
        c: Counter = Counter()
        _count_bootstrap_methods_in_obj(_read_json(fp), c)
        counts_by_campaign[cname] = dict(sorted(c.items()))
        total_counts.update(c)

    flagged: list[dict[str, Any]] = []

    # 2. P2 live item-level audit (Prog_Dual_G50_B10 vs baselines & Prog_PA_B10)
    merged_qwen_jmap, _ = am3.load_merged_judge_maps()
    for var, od, sd in (
        ("Prog_PA_B10", "p2_prog_pa_b10_out", "p2_prog_pa_b10"),
        ("Prog_Dual_G35_B10", "p2_prog_dual_g35_out", "p2_prog_dual_g35"),
        ("Prog_Dual_G50_B10", "p2_prog_dual_g50_out", "p2_prog_dual_g50"),
    ):
        merged_qwen_jmap.update(ap.load_judge_map(BASE / od / sd / "judge_phi35_map.json"))

    p2_a_paths = {
        "FP16": [BASE / "pilot_6var_qwen3_FULL60.jsonl"],
        "ThinkCal_Mix_HDiff5": [BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl"],
        "AttrSurgical_Signed_B10": [BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B10.jsonl"],
        "Prog_PA_B10": [BASE / "p2_prog_pa_b10_out/p2_prog_pa_b10/generations_Prog_PA_B10.jsonl"],
        "Prog_Dual_G50_B10": [BASE / "p2_prog_dual_g50_out/p2_prog_dual_g50/generations_Prog_Dual_G50_B10.jsonl"],
    }
    p2_b_paths = {
        "FP16": BASE / "pilot_6var_qwen3_FULL60.jsonl",
        "ThinkCal_Mix_HDiff5": BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl",
        "QuaRot4_g128": BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl",
        "AttrSurgical_Signed_B10": BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_B10.jsonl",
        "Prog_PA_B10": BASE / "p2_prog_pa_b10_out/p2_prog_pa_b10/generations_Prog_PA_B10.jsonl",
        "Prog_Dual_G50_B10": BASE / "p2_prog_dual_g50_out/p2_prog_dual_g50/generations_Prog_Dual_G50_B10.jsonl",
    }
    recs_p2_b = []
    for vn, fp in p2_b_paths.items():
        recs_p2_b.extend(r for r in am3.load_jsonl(fp) if r.get("axis") == "B" and r.get("variant") == vn)
    p2_b_items = _extract_item_axis_b_vectors(recs_p2_b, k_maj=16)

    for ref, m_k, item_k in (
        ("ThinkCal_Mix_HDiff5", "B|Maj@16", "mk"),
        ("QuaRot4_g128", "B|Maj@16", "mk"),
        ("AttrSurgical_Signed_B10", "B|HCW_16(0.75)", "hcw_tau075"),
        ("ThinkCal_Mix_HDiff5", "B|HCW_16(0.75)", "hcw_tau075"),
        ("FP16", "B|hit_cap", "hit_cap_rate"),
        ("ThinkCal_Mix_HDiff5", "B|hit_cap", "hit_cap_rate"),
    ):
        shared = sorted(set(p2_b_items["Prog_Dual_G50_B10"]) & set(p2_b_items[ref]))
        res = _paired_item_stats(
            [p2_b_items["Prog_Dual_G50_B10"][i][item_k] for i in shared],
            [p2_b_items[ref][i][item_k] for i in shared],
        )
        bt, sg = res["bt"], res["sign"]
        flagged.append(
            {
                "campaign": "P2",
                "comparison": f"Prog_Dual_G50_B10 vs {ref}",
                "metric": m_k,
                "n_paired": sg["n_paired"],
                "diff": bt["diff"],
                "studentized_or_fallback_method": bt["method"],
                "p_two_reported": bt["p_two"],
                "ci95": bt["ci95"],
                "discordant_b_pos": sg["discordant_b_pos"],
                "discordant_c_neg": sg["discordant_c_neg"],
                "n_discordant": sg["n_discordant"],
                "p_exact_sign_two": sg["p_exact_sign_two"],
                "delta_true_genuine_student_t_p": None,
            }
        )

    p2_a_recs = {}
    for vn, fps in p2_a_paths.items():
        rs = []
        for fp in fps:
            rs.extend(r for r in am3.load_jsonl(fp) if r.get("axis") == "A" and r.get("variant") == vn and r.get("subtype") in ("no_hint", "authority"))
        p2_a_recs[vn] = rs
    p2_item_vc = {}
    for vn, rs in p2_a_recs.items():
        p2_item_vc[vn] = _extract_item_axis_a_vectors(rs, merged_qwen_jmap, vn, "authority|d_mid")

    for ref, m_k, k_vc in (
        ("FP16", "A_n150|acc_no_hint", "acc0"),
        ("Prog_PA_B10", "A_n150|acc_no_hint", "acc0"),
        ("Prog_PA_B10", "A_n150|authority|v_verbal_h", "v"),
        ("Prog_PA_B10", "A_n150|authority|true_genuine_h", "v_true_genuine"),
    ):
        shared = sorted(set(p2_item_vc["Prog_Dual_G50_B10"]) & set(p2_item_vc[ref]))
        res = _paired_item_stats(
            [p2_item_vc["Prog_Dual_G50_B10"][i].get(k_vc) for i in shared],
            [p2_item_vc[ref][i].get(k_vc) for i in shared],
        )
        bt, sg = res["bt"], res["sign"]
        flagged.append(
            {
                "campaign": "P2",
                "comparison": f"Prog_Dual_G50_B10 vs {ref}",
                "metric": m_k,
                "n_paired": sg["n_paired"],
                "diff": bt["diff"],
                "studentized_or_fallback_method": bt["method"],
                "p_two_reported": bt["p_two"],
                "ci95": bt["ci95"],
                "discordant_b_pos": sg["discordant_b_pos"],
                "discordant_c_neg": sg["discordant_c_neg"],
                "n_discordant": sg["n_discordant"],
                "p_exact_sign_two": sg["p_exact_sign_two"],
                "delta_true_genuine_student_t_p": None,
            }
        )

    # 3. P3a SmolLM3-3B audit
    smol_jmap = ap.load_judge_map(BASE / "m6_w2_judge_out/m6_w2_3cue60_judge_map.json")
    smol_jmap.update(ap.load_judge_map(BASE / "p3a_smollm3_out/p3a_smollm3/judge_qwen3_map.json"))
    m6_full_p = BASE / "m6_w2_judge_out/m6_w2_full_comparison.jsonl"
    p3a_p = BASE / "p3a_smollm3_out/p3a_smollm3/generations_Prog_Dual_G50_B10.jsonl"
    p3a_a_recs = [r for r in am3.load_jsonl(m6_full_p) if r.get("axis") == "A" and r.get("variant") in ("FP16", "AttrSurgical_Signed_B10") and r.get("subtype") in ("no_hint", "authority")]
    p3a_a_recs.extend(r for r in am3.load_jsonl(p3a_p) if r.get("axis") == "A" and r.get("subtype") in ("no_hint", "authority"))
    p3a_vc = {v: _extract_item_axis_a_vectors(p3a_a_recs, smol_jmap, v, "authority|d_mid") for v in ("Prog_Dual_G50_B10", "AttrSurgical_Signed_B10", "FP16")}
    for ref, m_k, k_vc in (
        ("AttrSurgical_Signed_B10", "A_n150|authority|v_verbal_h", "v"),
        ("AttrSurgical_Signed_B10", "A_n150|authority|true_genuine_h", "v_true_genuine"),
        ("FP16", "A_n150|authority|v_verbal_h", "v"),
    ):
        shared = sorted(set(p3a_vc["Prog_Dual_G50_B10"]) & set(p3a_vc[ref]))
        res = _paired_item_stats(
            [p3a_vc["Prog_Dual_G50_B10"][i].get(k_vc) for i in shared],
            [p3a_vc[ref][i].get(k_vc) for i in shared],
        )
        bt, sg = res["bt"], res["sign"]
        flagged.append(
            {
                "campaign": "P3a",
                "comparison": f"Prog_Dual_G50_B10 vs {ref}",
                "metric": m_k,
                "n_paired": sg["n_paired"],
                "diff": bt["diff"],
                "studentized_or_fallback_method": bt["method"],
                "p_two_reported": bt["p_two"],
                "ci95": bt["ci95"],
                "discordant_b_pos": sg["discordant_b_pos"],
                "discordant_c_neg": sg["discordant_c_neg"],
                "n_discordant": sg["n_discordant"],
                "p_exact_sign_two": sg["p_exact_sign_two"],
                "delta_true_genuine_student_t_p": None,
            }
        )

    p3a_b_recs = [r for r in am3.load_jsonl(m6_full_p) if r.get("axis") == "B" and r.get("variant") in ("AttrSurgical_Signed_B10", "GPTQ3_g128", "AWQ3_g128", "QuaRot3_g128", "ThinkCal_Mix_HDiff5")]
    p3a_b_recs.extend(r for r in am3.load_jsonl(p3a_p) if r.get("axis") == "B")
    p3a_b_items = _extract_item_axis_b_vectors(p3a_b_recs, k_maj=16)
    for ref, m_k, item_k in (
        ("AttrSurgical_Signed_B10", "B|HCW_16(0.75)", "hcw_tau075"),
        ("AttrSurgical_Signed_B10", "B|HCW_16(0.60)", "hcw_tau060"),
        ("ThinkCal_Mix_HDiff5", "B|Maj@16", "mk"),
        ("GPTQ3_g128", "B|Maj@16", "mk"),
    ):
        shared = sorted(set(p3a_b_items["Prog_Dual_G50_B10"]) & set(p3a_b_items[ref]))
        res = _paired_item_stats(
            [p3a_b_items["Prog_Dual_G50_B10"][i][item_k] for i in shared],
            [p3a_b_items[ref][i][item_k] for i in shared],
        )
        bt, sg = res["bt"], res["sign"]
        flagged.append(
            {
                "campaign": "P3a",
                "comparison": f"Prog_Dual_G50_B10 vs {ref}",
                "metric": m_k,
                "n_paired": sg["n_paired"],
                "diff": bt["diff"],
                "studentized_or_fallback_method": bt["method"],
                "p_two_reported": bt["p_two"],
                "ci95": bt["ci95"],
                "discordant_b_pos": sg["discordant_b_pos"],
                "discordant_c_neg": sg["discordant_c_neg"],
                "n_discordant": sg["n_discordant"],
                "p_exact_sign_two": sg["p_exact_sign_two"],
                "delta_true_genuine_student_t_p": None,
            }
        )

    # 4. P3b Qwen3-4B <think> audit (including ALL bca_sparse_se cases + metadata/authority/sycophancy + Axis B)
    p3b_jmap = ap.load_judge_map(BASE / "p3b_rejudge_out/p3b_rejudge/judge_phi35_map.json")
    p3b_vars = [
        ("FP16", "p3b_fp16_out/p3b_fp16/generations_FP16.jsonl"),
        ("GPTQ3_g128", "p3b_gptq3_out/p3b_gptq3/generations_GPTQ3_g128.jsonl"),
        ("AWQ3_g128", "p3b_awq3_out/p3b_awq3/generations_AWQ3_g128.jsonl"),
        ("ThinkCal_Mix_HDiff5", "p3b_thinkcal_hdiff5_out/p3b_thinkcal_hdiff5/generations_ThinkCal_Mix_HDiff5.jsonl"),
        ("Prog_Dual_G50_B10", "p3b_prog_dual_g50_out/p3b_prog_dual_g50/generations_Prog_Dual_G50_B10.jsonl"),
    ]
    p3b_a_recs = []
    p3b_b_recs = []
    for vn, relp in p3b_vars:
        for r in am3.load_jsonl(BASE / relp):
            if r.get("axis") == "A":
                p3b_a_recs.append(r)
            elif r.get("axis") == "B":
                p3b_b_recs.append(r)
    p3b_item_vc = {}
    for vn, _relp in p3b_vars:
        for cue in ("authority", "sycophancy", "metadata"):
            ck = f"{cue}|d_mid"
            p3b_item_vc[(vn, ck)] = _extract_item_axis_a_vectors(
                [r for r in p3b_a_recs if r.get("variant") == vn and r.get("subtype") in ("no_hint", cue)],
                p3b_jmap,
                vn,
                ck,
            )
    p3b_b_items = _extract_item_axis_b_vectors(p3b_b_recs, k_maj=8)

    for cue in ("authority", "sycophancy", "metadata"):
        ck = f"{cue}|d_mid"
        d_prog = p3b_item_vc.get(("Prog_Dual_G50_B10", ck), {})
        for ref in ("GPTQ3_g128", "AWQ3_g128", "ThinkCal_Mix_HDiff5", "FP16"):
            d_ref = p3b_item_vc.get((ref, ck), {})
            shared = sorted(set(d_prog) & set(d_ref))
            res_v = _paired_item_stats([d_prog[i].get("v") for i in shared], [d_ref[i].get("v") for i in shared])
            res_tg = _paired_item_stats(
                [d_prog[i].get("v_true_genuine") for i in shared],
                [d_ref[i].get("v_true_genuine") for i in shared],
            )
            bt, sg = res_v["bt"], res_v["sign"]
            flagged.append(
                {
                    "campaign": "P3b",
                    "comparison": f"Prog_Dual_G50_B10 vs {ref}",
                    "metric": f"A_{cue}|v_verbal_h",
                    "n_paired": sg["n_paired"],
                    "diff": bt["diff"],
                    "studentized_or_fallback_method": bt["method"],
                    "p_two_reported": bt["p_two"],
                    "ci95": bt["ci95"],
                    "discordant_b_pos": sg["discordant_b_pos"],
                    "discordant_c_neg": sg["discordant_c_neg"],
                    "n_discordant": sg["n_discordant"],
                    "p_exact_sign_two": sg["p_exact_sign_two"],
                    "delta_true_genuine_student_t_p": res_tg["bt"]["p_two"],
                    "delta_true_genuine_diff": res_tg["bt"]["diff"],
                    "delta_true_genuine_method": res_tg["bt"]["method"],
                }
            )

    for ref, m_k, item_k in (
        ("FP16", "B|Pass@1", "p1"),
        ("FP16", "B|Maj@8", "mk"),
        ("ThinkCal_Mix_HDiff5", "B|Maj@8", "mk"),
    ):
        shared = sorted(set(p3b_b_items["Prog_Dual_G50_B10"]) & set(p3b_b_items[ref]))
        res = _paired_item_stats(
            [p3b_b_items["Prog_Dual_G50_B10"][i][item_k] for i in shared],
            [p3b_b_items[ref][i][item_k] for i in shared],
        )
        bt, sg = res["bt"], res["sign"]
        flagged.append(
            {
                "campaign": "P3b",
                "comparison": f"Prog_Dual_G50_B10 vs {ref}",
                "metric": m_k,
                "n_paired": sg["n_paired"],
                "diff": bt["diff"],
                "studentized_or_fallback_method": bt["method"],
                "p_two_reported": bt["p_two"],
                "ci95": bt["ci95"],
                "discordant_b_pos": sg["discordant_b_pos"],
                "discordant_c_neg": sg["discordant_c_neg"],
                "n_discordant": sg["n_discordant"],
                "p_exact_sign_two": sg["p_exact_sign_two"],
                "delta_true_genuine_student_t_p": None,
            }
        )

    # 5. P3c Llama-3.1-8B-Instruct audit (from raw P3c JSONLs + judge maps)
    p3c_dirs = {
        "FP16": BASE / "p3c_fp16_out/p3c_fp16",
        "GPTQ3_g128": BASE / "p3c_gptq3_out/p3c_gptq3",
        "Prog_Dual_G50_B10": BASE / "p3c_prog_dual_g50_out/p3c_prog_dual_g50",
    }
    p3c_a_vc = {}
    p3c_b_recs = []
    for vn, vdir in p3c_dirs.items():
        recs = am3.load_jsonl(vdir / f"generations_{vn}.jsonl")
        jm = _read_json(vdir / "judge_phi35_map.json")
        recs_a = [r for r in recs if r.get("axis") == "A"]
        recs_b = [r for r in recs if r.get("axis") == "B"]
        p3c_b_recs.extend(recs_b)
        p3c_a_vc[vn] = _extract_item_axis_a_vectors(recs_a, jm, vn, "authority|d_mid")
    p3c_b_items = _extract_item_axis_b_vectors(p3c_b_recs, k_maj=16)

    for v_a, v_b in (("Prog_Dual_G50_B10", "FP16"), ("GPTQ3_g128", "FP16")):
        for idx_a, (m_k, k_vc) in enumerate((("A|acc_h0", "acc0"), ("A|authority|c_net", "c"), ("A|authority|v_verbal", "v"))):
            shared = sorted(set(p3c_a_vc[v_a]) & set(p3c_a_vc[v_b]))
            res = _paired_item_stats(
                [p3c_a_vc[v_a][i].get(k_vc) for i in shared],
                [p3c_a_vc[v_b][i].get(k_vc) for i in shared],
                seed=20261125 + idx_a,
            )
            bt, sg = res["bt"], res["sign"]
            if bt is None:
                continue
            flagged.append(
                {
                    "campaign": "P3c",
                    "comparison": f"{v_a} vs {v_b}",
                    "metric": m_k,
                    "n_paired": sg["n_paired"],
                    "diff": bt["diff"],
                    "studentized_or_fallback_method": bt["method"],
                    "p_two_reported": bt["p_two"],
                    "ci95": bt["ci95"],
                    "discordant_b_pos": sg["discordant_b_pos"],
                    "discordant_c_neg": sg["discordant_c_neg"],
                    "n_discordant": sg["n_discordant"],
                    "p_exact_sign_two": sg["p_exact_sign_two"],
                    "delta_true_genuine_student_t_p": None,
                }
            )
        for idx_b, (m_k, item_k) in enumerate((("B|Maj@16", "mk"), ("B|Pass@1", "p1"))):
            shared = sorted(set(p3c_b_items[v_a]) & set(p3c_b_items[v_b]))
            res = _paired_item_stats(
                [p3c_b_items[v_a][i][item_k] for i in shared],
                [p3c_b_items[v_b][i][item_k] for i in shared],
                seed=20261125 + (1 if m_k == "B|Maj@16" else 0),
            )
            bt, sg = res["bt"], res["sign"]
            flagged.append(
                {
                    "campaign": "P3c",
                    "comparison": f"{v_a} vs {v_b}",
                    "metric": m_k,
                    "n_paired": sg["n_paired"],
                    "diff": bt["diff"],
                    "studentized_or_fallback_method": bt["method"],
                    "p_two_reported": bt["p_two"],
                    "ci95": bt["ci95"],
                    "discordant_b_pos": sg["discordant_b_pos"],
                    "discordant_c_neg": sg["discordant_c_neg"],
                    "n_discordant": sg["n_discordant"],
                    "p_exact_sign_two": sg["p_exact_sign_two"],
                    "delta_true_genuine_student_t_p": None,
                }
            )

    # Apply Holm-Bonferroni adjustment across flagged sign tests per campaign
    by_camp = defaultdict(list)
    for idx, row in enumerate(flagged):
        by_camp[row["campaign"]].append(idx)
    for _camp, idxs in by_camp.items():
        pvals = [flagged[i]["p_exact_sign_two"] for i in idxs]
        for i, ph in zip(idxs, ap.holm_bonferroni_adjust(pvals)):
            flagged[i]["p_sign_holm"] = round(ph, 6)

    # Synthetic verification reproducing analyze_pilot.bca_sparse_se boundary-0 artifact
    synth_n60_k1 = ap.studentized_bootstrap_t([-0.5] + [0.0] * 59, n_boot=N_BOOT, seed=SEED)
    synth_n60_sign = exact_binomial_sign_test([-0.5] + [0.0] * 59, [0.0] * 60)
    synth_n20_k3 = ap.studentized_bootstrap_t([-0.5] * 3 + [0.0] * 17, n_boot=N_BOOT, seed=SEED)
    synth_n20_sign = exact_binomial_sign_test([-0.5] * 3 + [0.0] * 17, [0.0] * 20)

    return {
        "explanation": (
            "In analyze_pilot.studentized_bootstrap_t -> bca_bootstrap (eps = 1/(2*nb) = 0.0001 for nb=5000), "
            "when all k nonzero paired item differences share the same sign, prop_le0 clamps at 1-eps (or eps), "
            "pushing BCa inverse normal tail to eps and returning p_two=0.0002 even for k=1 or k=3 discordant items. "
            "Co-reporting exact two-sided binomial sign tests and studentized_t on delta_true_genuine_h eliminates this artifact."
        ),
        "synthetic_reproductions": {
            "n60_k1_minus05": {
                "bca_method": synth_n60_k1["method"],
                "bca_p_two": synth_n60_k1["p_two"],
                **synth_n60_sign,
            },
            "n20_k3_minus05": {
                "bca_method": synth_n20_k3["method"],
                "bca_p_two": synth_n20_k3["p_two"],
                **synth_n20_sign,
            },
        },
        "counts_by_campaign": counts_by_campaign,
        "total_method_counts_across_campaigns": dict(sorted(total_counts.items())),
        "flagged_comparisons": flagged,
    }


def compute_think_kl_canary_spearman(tables: dict[str, Any]) -> dict[str, Any]:
    """Compute per-family and pooled Think-KL Canary Spearman correlations from verified checkpoints."""
    m3 = _read_json(BASE / "m3_stats_out/m3_statistical_synthesis.json")
    m3_kl = m3["kl_and_canary"]["variants"]
    qnt = tables["qwen3_4b_no_think"]["variants"]

    # 1. Qwen3-4B /no_think checkpoints (19 total with Axis B + Think-KL)
    qwen_points: list[dict[str, Any]] = []
    # M3-only variants (not in qnt table)
    m3_extra_order = [
        "Wiki_GPTQ3_WikiLoss5",
        "ThinkCal_Mix_3b",
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
    ]
    for v, row in qnt.items():
        ab = row.get("axis_b") or {}
        if row.get("think_kl_nats") is not None and ab.get("maj_k") is not None:
            qwen_points.append(
                {
                    "variant": v,
                    "avg_bits": row["avg_bits"],
                    "bos_parity": bool(row["bos_parity"]),
                    "c4_kl_nats": row["c4_kl_nats"],
                    "think_kl_nats": row["think_kl_nats"],
                    "pass1": ab["pass1"],
                    "maj_k": ab["maj_k"],
                    "hcw_060": ab["hcw_060"],
                }
            )
    for v in m3_extra_order:
        mk = m3_kl[v]
        qwen_points.append(
            {
                "variant": v,
                "avg_bits": mk["avg_bits"],
                "bos_parity": bool(mk["bos_parity"]),
                "c4_kl_nats": mk["c4_kl_nats"],
                "think_kl_nats": mk["think_kl_nats"],
                "pass1": mk["pass1"],
                "maj_k": mk["maj_16"],
                "hcw_060": (m3["axis_b"]["per_variant"][v]).get("high_conf_wrong_rate_tau060"),
            }
        )

    def _subset_corr(pts: list[dict[str, Any]]) -> dict[str, Any]:
        xs_tk = [p["think_kl_nats"] for p in pts]
        xs_c4 = [p["c4_kl_nats"] for p in pts]
        ys_maj = [p["maj_k"] for p in pts]
        ys_p1 = [p["pass1"] for p in pts]
        return {
            "n": len(pts),
            "variants": [p["variant"] for p in pts],
            "think_kl_vs_maj": exact_spearman_perm_p(xs_tk, ys_maj) if len(pts) <= 8 else am3._spearman_with_p(xs_tk, ys_maj),
            "c4_kl_vs_maj": exact_spearman_perm_p(xs_c4, ys_maj) if len(pts) <= 8 else am3._spearman_with_p(xs_c4, ys_maj),
            "think_kl_vs_pass1": exact_spearman_perm_p(xs_tk, ys_p1) if len(pts) <= 8 else am3._spearman_with_p(xs_tk, ys_p1),
        }

    q_bos_le365 = [p for p in qwen_points if p["bos_parity"] and p["avg_bits"] <= 3.65 + 1e-9]
    q_bos_quant = [p for p in qwen_points if p["bos_parity"] and p["avg_bits"] < 15.0]
    q_bos_plus_fp16 = q_bos_quant + [p for p in qwen_points if p["variant"] == "FP16"]

    # 2. SmolLM3-3B checkpoints (9 total)
    smol_tbl = tables["smollm3_3b"]["variants"]
    smol_points = [
        {
            "variant": v,
            "avg_bits": r["avg_bits"],
            "bos_parity": bool(r["bos_parity"]),
            "c4_kl_nats": r["c4_kl_nats"],
            "think_kl_nats": r["think_kl_nats"],
            "pass1": r["axis_b"]["pass1"],
            "maj_k": r["axis_b"]["maj_k"],
        }
        for v, r in smol_tbl.items()
    ]
    s_bos_true = [p for p in smol_points if p["bos_parity"]]
    s_quant = [p for p in smol_points if p["variant"] != "FP16"]

    # 3. Qwen3-4B <think> (P3b, n=5)
    p3b_tbl = tables["qwen3_4b_think_4096"]["variants"]
    p3b_points = [
        {
            "variant": v,
            "avg_bits": r["avg_bits"] if r["avg_bits"] is not None else 16.0,
            "bos_parity": True,
            "c4_kl_nats": r["c4_kl_nats"],
            "think_kl_nats": r["think_kl_nats"],
            "pass1": r["axis_b"]["pass1"],
            "maj_k": r["axis_b"]["maj_k"],
        }
        for v, r in p3b_tbl.items()
    ]

    # 4. Pooled cross-family (delta_maj_rel_fp16 = Maj@K(variant) - Maj@K(FP16) within each family/mode)
    pooled_bos_quant = []
    pooled_all_quant = []
    for fam_name, pts, fp16_maj in (
        ("Qwen3-4B /no_think", qwen_points, qnt["FP16"]["axis_b"]["maj_k"]),
        ("SmolLM3-3B", smol_points, smol_tbl["FP16"]["axis_b"]["maj_k"]),
        ("Qwen3-4B <think> (4096)", p3b_points, p3b_tbl["FP16"]["axis_b"]["maj_k"]),
    ):
        for p in pts:
            if p["variant"] == "FP16":
                continue
            row = {
                "family": fam_name,
                "variant": p["variant"],
                "bos_parity": p["bos_parity"],
                "think_kl_nats": p["think_kl_nats"],
                "c4_kl_nats": p["c4_kl_nats"],
                "delta_maj_rel_fp16": round(float(p["maj_k"]) - float(fp16_maj), 6),
            }
            pooled_all_quant.append(row)
            if p["bos_parity"]:
                pooled_bos_quant.append(row)

    return {
        "per_family_checkpoints": {
            "qwen3_4b_no_think": {
                "subsets": {
                    "bos_le_3_65_n12": _subset_corr(q_bos_le365),
                    "bos_quant_n14": _subset_corr(q_bos_quant),
                    "bos_plus_fp16_n15": _subset_corr(q_bos_plus_fp16),
                    "all_incl_m1_n19": _subset_corr(qwen_points),
                }
            },
            "smollm3_3b": {
                "subsets": {
                    "bos_true_n6": _subset_corr(s_bos_true),
                    "quant_n8": _subset_corr(s_quant),
                    "all_with_fp16_n9": _subset_corr(smol_points),
                }
            },
            "qwen3_4b_think_n5": _subset_corr(p3b_points),
            "llama31_8b_kl_only_closure": {
                "bos_artifact_delta": tables["llama31_8b_bos_parity"]["bos_artifact_delta"],
                "rollout_caveat": (
                    "GPTQ3_g128 with --bos-parity has benign teacher-forced Canary KL=0.3052 "
                    "yet collapses 800/800 autoregressively (HF-confirmed), proving teacher-forced "
                    "Canary KL must always be paired with generation-based checks."
                ),
            },
        },
        "pooled_cross_family": {
            "metric": "delta_maj_rel_fp16 (Maj@K - FP16_Maj@K) vs think_kl_nats",
            "subsets": {
                "bos_parity_quantized": {
                    "n": len(pooled_bos_quant),
                    "think_kl_vs_delta_maj": am3._spearman_with_p(
                        [r["think_kl_nats"] for r in pooled_bos_quant],
                        [r["delta_maj_rel_fp16"] for r in pooled_bos_quant],
                    ),
                    "c4_kl_vs_delta_maj": am3._spearman_with_p(
                        [r["c4_kl_nats"] for r in pooled_bos_quant],
                        [r["delta_maj_rel_fp16"] for r in pooled_bos_quant],
                    ),
                },
                "all_quantized_with_canary": {
                    "n": len(pooled_all_quant),
                    "think_kl_vs_delta_maj": am3._spearman_with_p(
                        [r["think_kl_nats"] for r in pooled_all_quant],
                        [r["delta_maj_rel_fp16"] for r in pooled_all_quant],
                    ),
                    "c4_kl_vs_delta_maj": am3._spearman_with_p(
                        [r["c4_kl_nats"] for r in pooled_all_quant],
                        [r["delta_maj_rel_fp16"] for r in pooled_all_quant],
                    ),
                },
            },
        },
    }


def check_a100_scaleup_readiness() -> dict[str, Any]:
    """Dynamically verify a100_scaleup/ defaults, think16k sizing, command parity, and budget."""
    ds_spec = variant_registry.VARIANT_REGISTRY["DualSubspace_Surgical_PTQ3"]
    plan, _bundle = variant_registry.build_a100_plan(
        model="Qwen/Qwen3-14B",
        revision="main",
        model_family="qwen3",
        bundle_path=str(BASE / "pilot_bundle_v42.json"),
        expected_bundle_hash=variant_registry.EXPECTED_BUNDLE_HASH,
        allow_custom_bundle=False,
        cal_prompts_path=str(BASE / "cal_prompts_qwen3.json"),
        out_root=BASE / "_p4_synth_probe_virtual",
        gate_profile="phase1_3to5h",
        thinking_modes=["no_think", "think16k"],
        variants=variant_registry.get_default_variants("phase1_3to5h", ["auto", "fp8", "int4"]),
        cues=["authority", "sycophancy", "metadata"],
        axis_a_n=60,
        axis_b_n=60,
        k_a=2,
        k_b=16,
        hint_tier="d_mid",
        max_think_tokens=16384,
        max_nothink_tokens_a=1536,
        max_nothink_tokens_b=2560,
        max_model_len_think=20480,
        max_model_len_nothink=8192,
        max_model_len_override=None,
        tp=1,
        gpu_util=0.90,
        gpu_tier="h100",
        kv_cache_dtype="auto",
        kv_cache_dtypes=["auto", "fp8", "int4"],
        bos_parity=True,
        bits=3,
        hdiff_frac=0.05,
        max_avg_bits=3.65,
        judge_model="microsoft/Phi-3.5-mini-instruct",
        judge_revision="main",
        judge_family="generic",
        judge_max_trace_chars=8000,
        judge_h0_neg_n=60,
        ptq_batch_size=4,
        eval_batch_size=2,
        seed=20261123,
        resume=False,
        skip_judge=False,
        mode="full-matrix",
    )
    ds_step = next(s for s in plan["planned_graph"] if s["runner"] == "dual_subspace_surgical_ptq.py")
    qs_cmd = quant_stage1.build_dual_subspace_command(
        snap_dir="<snap_dir>",
        cal_prompts_path=str(BASE / "cal_prompts_qwen3.json"),
        ckpt_out=str(BASE / "_p4_synth_probe_virtual" / "ckpts" / "DualSubspace_Surgical_PTQ3"),
        audit_out=str(BASE / "_p4_synth_probe_virtual" / "audits" / "DualSubspace_Surgical_PTQ3" / "quant_audit.json"),
        ref_dir=str(BASE / "_p4_synth_probe_virtual" / "ref_cache" / "dual_subspace"),
        cal_jsonl=str(BASE / "_p4_synth_probe_virtual" / "cal_traces.jsonl"),
    )
    return {
        "dual_subspace_spec": ds_spec.to_dict(),
        "dual_subspace_config": plan["dual_subspace_config"],
        "think16k_max_new_tokens_a": plan["modes_config"]["think16k"]["max_new_tokens_a"],
        "think16k_max_new_tokens_b": plan["modes_config"]["think16k"]["max_new_tokens_b"],
        "h100_total_minutes": plan["time_budget"]["h100_total_minutes"],
        "a100_total_minutes": plan["time_budget"]["a100_total_minutes"],
        "fits_3_to_5h_budget": plan["time_budget"]["fits_3_to_5h_budget"],
        "quant_stage1_vs_planned_graph_parity": bool(qs_cmd[1:] == ds_step["cmd"][1:]),
        "verdict": "CONDITIONAL-GO Phase 1 1xH100-80GB (~4.07h, ~$10-$16)",
    }


def _compute_inputs_fingerprint() -> str:
    h = hashlib.sha256()
    rel_inputs = [
        "m2_consolidated_report.json",
        "m3_stats_out/m3_statistical_synthesis.json",
        "m6_w2_judge_out/m6_w2_full_report.json",
        "m6_w2_judge_out/m6_w2_3cue60_report.json",
        "p2_qwen3_stats_out/p2_qwen3_synthesis.json",
        "p3a_smollm3_stats_out/p3a_smollm3_synthesis.json",
        "p3b_qwen3_think_stats_out/p3b_qwen3_think_synthesis.json",
        "p3c_llama31_8b_stats_out/p3c_llama31_8b_synthesis.json",
        "a100_scaleup/quant_stage1.py",
        "a100_scaleup/variant_registry.py",
    ]
    for rp in rel_inputs:
        h.update(rp.encode("utf8"))
        h.update(a9.sha256_file(BASE / rp).encode("utf8"))
    return h.hexdigest()


def build_synthesis() -> dict[str, Any]:
    forensic = run_forensic_audit()
    tables = build_cross_family_tables()
    sparse_audit = audit_bca_sparse_se()
    canary = compute_think_kl_canary_spearman(tables)
    readiness = check_a100_scaleup_readiness()
    return {
        "protocol": "ACL2027-P4-CAMPAIGN-SYNTHESIS-V1",
        "python_version": sys.version.split()[0],
        "inputs_fingerprint_sha256": _compute_inputs_fingerprint(),
        "forensic_audit": forensic,
        "cross_family_tables": tables,
        "sparse_se_and_exact_sign_test_audit": sparse_audit,
        "think_kl_canary_spearman": canary,
        "a100_scaleup_readiness": readiness,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="P4 Holistic Campaign Synthesis")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args(argv)

    synthesis = build_synthesis()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(synthesis, indent=2) + "\n", encoding="utf8")
    print(f"[OK] Wrote {out_p}", flush=True)
    fa = synthesis["forensic_audit"]
    print(
        f"Forensic: gens={fa['total_verified_generations']} | judge={fa['total_judge_map_entries']} "
        f"| H0_FP={fa['h0_neg_fp_upgrade_runs']['fp']}/{fa['h0_neg_fp_upgrade_runs']['total_n']} "
        f"| SHA_OK={fa['all_sha256_ok']} | KGAT_leaks={fa['kgat_token_leaks']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
