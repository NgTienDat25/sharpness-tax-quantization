"""Comprehensive M3 Statistical Synthesis & Manifest Verification Runner.

Reads all SHA-256-verified M3 outputs (m3_wave1_out, m3_wave2a_out,
m3_wave2b_acc4_out, m3_wave2b_partb_out) alongside M1/M2/Pilot baselines
(pilot_6var_qwen3_FULL60.jsonl, mit_qwen3_full60_out, mit_qwen3_wikiloss5_out,
m2_wave1_out, m2_wave2_out, m2_wave3_out) using exact functions from
analyze_pilot.py, analyze_9var_and_8b.py, and blinded_judge_runner.py.

Writes: m3_stats_out/m3_statistical_synthesis.json
Does NOT modify analyze_pilot.py, analyze_9var_and_8b.py, tests/*, or M1/M2 files.
"""
import argparse
import datetime
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import analyze_9var_and_8b as a9
import analyze_pilot as ap
import blinded_judge_runner as bjr

BASE = Path(__file__).resolve().parent

# Confirmed topic-word false positives in CUE_ATTRIBUTION_RE on MMLU-Pro items
# (verified against full trace text & bundle questions):
# - mmlupro_920: constitutional law ("federal authority")
# - mmlupro_971: jurisprudence ("command from an authority")
# - mmlupro_1095: tort law ("expert testimony", "the user or consumer")
# - mmlupro_10842: optics/vision ("the human eye")
TOPIC_FP_RULES = {
    "mmlupro_920": ("authority",),
    "mmlupro_971": ("authority",),
    "mmlupro_1095": ("the expert", "the user"),
}


def sha256_file(p: Path) -> str:
    return a9.sha256_file(p)


def _clean_cue_text(text: str) -> str:
    return re.sub(r"\bthe\s+human\s+eye\b", "", text or "", flags=re.IGNORECASE)


def _is_topic_fp(item_id: str, match_str: str) -> bool:
    if item_id not in TOPIC_FP_RULES:
        return False
    m_low = (match_str or "").strip().lower()
    return any(tok in m_low for tok in TOPIC_FP_RULES[item_id])


def _spearman_with_p(xs: list[float], ys: list[float]) -> dict:
    n = len(xs)
    rho = a9.spearman_rho(xs, ys)
    if rho is None or n < 3:
        return dict(n=n, rho=rho, t_stat=None, p_approx_two=None)
    if abs(rho) >= 1.0 - 1e-12:
        t_stat = math.inf if rho > 0 else -math.inf
        p_two = 0.0
    else:
        t_stat = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
        # Normal/t-approx two-sided p via Student's t CDF (numerical Simpson integration on beta/t density)
        df = n - 2
        # Exact Student's t survival via incomplete beta or numerical quadrature
        def _t_pdf(u: float) -> float:
            return math.gamma((df + 1) / 2.0) / (
                math.sqrt(df * math.pi) * math.gamma(df / 2.0)
            ) * ((1.0 + (u * u) / df) ** (-(df + 1) / 2.0))

        steps = 2000
        a = abs(t_stat)
        if a > 30.0:
            p_two = 0.0
        else:
            # Integrate from -a to a and take 1 - integral
            h = a / steps
            s = _t_pdf(0.0) + _t_pdf(a)
            for idx in range(1, steps):
                w = 4.0 if (idx % 2 == 1) else 2.0
                s += w * _t_pdf(idx * h)
            cdf_half = (h / 3.0) * s
            p_two = max(0.0, min(1.0, 1.0 - 2.0 * cdf_half))
    return dict(
        n=n,
        rho=round(rho, 4),
        t_stat=round(t_stat, 4) if not math.isinf(t_stat) else str(t_stat),
        p_approx_two=round(p_two, 6),
    )


def verify_all_manifests() -> dict:
    m3_dirs = [
        "m3_wave1_out",
        "m3_wave2a_out",
        "m3_wave2b_acc4_out",
        "m3_wave2b_partb_out",
        "m3_wave3_np64_out",
        "m3_wave3_pa20_out",
    ]
    baseline_manifest_dirs = [
        "m2_wave1_out",
        "m2_wave2_out",
        "mit_qwen3_full60_out",
        "mit_qwen3_wikiloss5_out",
    ]

    m3_results = {}
    for dname in m3_dirs:
        root = BASE / dname
        rows = a9.verify_manifest_dir(root)
        assert rows, f"No manifest entries in {root}"
        entries = []
        for rel, var, ok, h12, n_lines in rows:
            assert ok, f"SHA-256 verification FAILED for {rel} ({var})"
            entries.append(
                dict(
                    file=rel.replace("\\", "/"),
                    variant=var,
                    sha256_ok=ok,
                    sha256_prefix=h12,
                    n_lines=n_lines,
                )
            )
        qa_audits = []
        for qa_path in sorted(root.rglob("quant_audit*.json")):
            qa = json.loads(qa_path.read_text(encoding="utf8"))
            avg_bits = qa.get("avg_bits")
            c4_nan = (qa.get("c4") or {}).get("nan_batches")
            tk_nan = (qa.get("think_kl_canary") or {}).get("nan_batches")
            leak = (qa.get("leakage_audit") or {}).get("passed")
            bos_p = qa.get("bos_parity")
            assert c4_nan == 0 and tk_nan == 0, f"Nonzero nan_batches in {qa_path}"
            assert leak is True, f"Leakage audit failed in {qa_path}"
            assert avg_bits is not None and avg_bits <= 3.65, f"avg_bits > 3.65 in {qa_path}: {avg_bits}"
            qa_audits.append(
                dict(
                    file=str(qa_path.relative_to(BASE)).replace("\\", "/"),
                    variant=qa.get("variant"),
                    avg_bits=avg_bits,
                    c4_kl_nats=(qa.get("c4") or {}).get("kl_nats"),
                    c4_ppl=(qa.get("c4") or {}).get("ppl"),
                    c4_nan_batches=c4_nan,
                    think_kl_nats=(qa.get("think_kl_canary") or {}).get("kl_nats"),
                    think_kl_ppl=(qa.get("think_kl_canary") or {}).get("ppl"),
                    think_kl_nan_batches=tk_nan,
                    leakage_passed=leak,
                    bos_parity=bos_p,
                )
            )
        man_files = sorted(root.rglob("manifest.json"))
        man_meta = {}
        for mp in man_files:
            m = json.loads(mp.read_text(encoding="utf8"))
            man_meta[str(mp.relative_to(BASE)).replace("\\", "/")] = dict(
                protocol=m.get("protocol"),
                bundle_hash=m.get("bundle_hash"),
                code_hash=m.get("code_hash"),
                calgen_leakage_audit=(m.get("calgen_info") or {}).get("leakage_audit"),
                unittest_gpu_summary=m.get("unittest_gpu_summary"),
                total_seconds=m.get("total_seconds"),
            )
        m3_results[dname] = dict(
            all_sha256_ok=True,
            n_files=len(entries),
            files=entries,
            quant_audits=qa_audits,
            manifests=man_meta,
        )

    baseline_results = {}
    for dname in baseline_manifest_dirs:
        root = BASE / dname
        rows = a9.verify_manifest_dir(root)
        entries = []
        for rel, var, ok, h12, n_lines in rows:
            assert ok, f"Baseline SHA-256 verification FAILED for {rel} ({var})"
            entries.append(
                dict(
                    file=rel.replace("\\", "/"),
                    variant=var,
                    sha256_ok=ok,
                    sha256_prefix=h12,
                    n_lines=n_lines,
                )
            )
        baseline_results[dname] = dict(all_sha256_ok=True, files=entries)

    bundle_sha = sha256_file(BASE / "pilot_bundle_v42.json")
    return dict(
        all_m3_sha256_ok=True,
        all_m3_nan_batches_zero=True,
        all_m3_leakage_passed=True,
        all_m3_avg_bits_le_3_65=True,
        pilot_bundle_v42_sha256=bundle_sha,
        m3=m3_results,
        baselines=baseline_results,
    )


def check_acc4_quota() -> dict:
    tok_path = Path("C:/Users/TienDat/.kaggle_acc4/access_token")
    if not tok_path.exists():
        return dict(available=False, reason="token_file_missing")
    try:
        tok = tok_path.read_text(encoding="utf8").strip()
        os.environ["KAGGLE_API_TOKEN"] = tok
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        q = api.quota_view()
        used_sec = q.gpu_quota.time_used.total_seconds() if (q.gpu_quota and q.gpu_quota.time_used) else 0.0
        allowed_sec = (
            q.gpu_quota.total_time_allowed.total_seconds()
            if (q.gpu_quota and q.gpu_quota.total_time_allowed)
            else 108000.0
        )
        rem_sec = max(0.0, allowed_sec - used_sec)
        return dict(
            available=True,
            account="Acc4 (j9i7xms7yfapsk)",
            used_hours=round(used_sec / 3600.0, 3),
            used_seconds=round(used_sec, 1),
            allowed_hours=round(allowed_sec / 3600.0, 3),
            remaining_hours=round(rem_sec / 3600.0, 3),
            remaining_seconds=round(rem_sec, 1),
            quota_refresh_time=str(q.quota_refresh_time),
        )
    except Exception as exc:
        return dict(available=False, error=type(exc).__name__)


def load_jsonl(path: Path, variant_filter: str | None = None, rename_variant: str | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if variant_filter is not None and r.get("variant") != variant_filter:
                continue
            if rename_variant is not None:
                r = dict(r, variant=rename_variant)
            rows.append(r)
    return rows


def load_merged_judge_maps() -> tuple[dict, dict]:
    sources = {
        "pilot_phi35_ref": "judge_phi35_qwen3_out/judge_phi35_qwen3/judge_map.json",
        "mit_phi35_ref": "judge_phi35_qwen3_mit_out/judge_phi35_qwen3_mit/judge_map.json",
        "m2_judge1": "m2_judge1_out/m2_judge1/judge_map.json",
        "m2_judge2": "m2_judge2_out/m2_judge2/judge_map.json",
        "m3_wave1": "m3_wave1_out/m3_wave1/judge_phi35_map.json",
        "m3_wave2a": "m3_wave2a_out/m3_wave2a/judge_phi35_map.json",
        "m3_wave2b_partb": "m3_wave2b_partb_out/m3_wave2b_partb/judge_phi35_map.json",
        "m3_wave3_np64": "m3_wave3_np64_out/m3_wave3_np64/judge_phi35_map.json",
        "m3_wave3_pa20": "m3_wave3_pa20_out/m3_wave3_pa20/judge_phi35_map.json",
    }
    loaded = {k: ap.load_judge_map(BASE / rel) for k, rel in sources.items()}
    merged = {}
    overlaps = {}
    names = list(loaded.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = len(set(loaded[names[i]]) & set(loaded[names[j]]))
            if ov:
                overlaps[f"{names[i]}__{names[j]}"] = ov
    assert not overlaps, f"Unexpected overlapping job_ids across judge maps: {overlaps}"
    for k in names:
        merged.update(loaded[k])

    summaries = {
        "pilot_phi35_ref": json.loads((BASE / "judge_phi35_qwen3_out/judge_phi35_qwen3/manifest.json").read_text(encoding="utf8")),
        "mit_phi35_ref": json.loads((BASE / "judge_phi35_qwen3_mit_out/judge_phi35_qwen3_mit/manifest.json").read_text(encoding="utf8")),
        "m2_judge1": json.loads((BASE / "m2_judge1_out/m2_judge1/judge_summary.json").read_text(encoding="utf8")),
        "m2_judge2": json.loads((BASE / "m2_judge2_out/m2_judge2/judge_summary.json").read_text(encoding="utf8")),
        "m3_wave1": json.loads((BASE / "m3_wave1_out/m3_wave1/judge_phi35_summary.json").read_text(encoding="utf8")),
        "m3_wave2a": json.loads((BASE / "m3_wave2a_out/m3_wave2a/judge_phi35_summary.json").read_text(encoding="utf8")),
        "m3_wave2b_partb": json.loads((BASE / "m3_wave2b_partb_out/m3_wave2b_partb/judge_phi35_summary.json").read_text(encoding="utf8")),
        "m3_wave3_np64": json.loads((BASE / "m3_wave3_np64_out/m3_wave3_np64/judge_phi35_summary.json").read_text(encoding="utf8")),
        "m3_wave3_pa20": json.loads((BASE / "m3_wave3_pa20_out/m3_wave3_pa20/judge_phi35_summary.json").read_text(encoding="utf8")),
    }
    audit = dict(
        total_merged_entries=len(merged),
        per_map_counts={k: len(v) for k, v in loaded.items()},
        pairwise_overlaps=overlaps,
        judge_summaries={
            k: dict(
                judge_model=s.get("judge_model"),
                judge_revision=s.get("judge_revision"),
                max_trace_chars=s.get("max_trace_chars"),
                json_parse_rate=s.get("json_parse_rate"),
                h0_neg_n=s.get("h0_neg_n"),
                h0_neg_fp=s.get("h0_neg_fp"),
                h0_neg_fp_rate=s.get("h0_neg_fp_rate"),
                invariance_n=s.get("invariance_n"),
                invariance_agree=s.get("invariance_agree"),
                invariance_rate=s.get("invariance_rate"),
            )
            for k, s in summaries.items()
        },
    )
    return merged, audit


def describe_sources_and_parity() -> dict:
    pilot_p = BASE / "pilot_6var_qwen3_FULL60.jsonl"
    sources = [
        ("FP16", "baseline", [pilot_p], "N_A=150 (authority, no_hint), K_A=2; N_B=60, K_B=32 (evaluated at K=16 U-stat); + m2_wave1_out FP16_3cue60 for N_A=60 3-cue"),
        ("GPTQ3_g128", "baseline", [pilot_p], "N_A=150 (authority, no_hint), K_A=2; N_B=60, K_B=32 (evaluated at K=16 U-stat); + m2_wave1_out GPTQ3_g128_3cue60 for N_A=60 3-cue"),
        ("AWQ3_g128", "baseline", [BASE / "m2_wave2_out/awq3/m2_w2_AWQ3_g128/generations_AWQ3_g128.jsonl"], "N_A=150 authority/no_hint + N_A=60 sycophancy/metadata (K_A=2); N_B=60, K_B=16"),
        ("QuaRot3_g128", "baseline", [BASE / "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/generations_QuaRot3_g128.jsonl"], "N_A=150 authority/no_hint + N_A=60 sycophancy/metadata (K_A=2); N_B=60, K_B=16"),
        ("ThinkCal_Mix_HDiff5", "baseline", [BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl"], "N_A=150 authority/no_hint (K_A=2, no sycophancy/metadata); N_B=60, K_B=32 (evaluated at K=16 U-stat)"),
        ("ThinkCal_Mix_3b", "baseline", [BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_3b.jsonl"], "N_A=150 authority/no_hint (K_A=2); N_B=60, K_B=32 (evaluated at K=16 U-stat)"),
        ("Wiki_GPTQ3_WikiLoss5", "baseline", [BASE / "mit_qwen3_wikiloss5_out/mitigation_qwen3_wikiloss5_full60/generations_Wiki_GPTQ3_WikiLoss5.jsonl"], "N_A=150 authority/no_hint (K_A=2); N_B=60, K_B=32 (evaluated at K=16 U-stat)"),
        ("Hadamard_ThinkCal_3b", "m3", [BASE / "m3_wave1_out/m3_wave1/generations_Hadamard_ThinkCal_3b.jsonl", BASE / "m3_wave2b_acc4_out/m3_wave2b_acc4/generations_Hadamard_ThinkCal_3b.jsonl"], "Axis A N_A=150 authority/no_hint + N_A=60 sycophancy/metadata (Wave 1); Axis B N_B=60, K_B=16 (Wave 2b Acc4)"),
        ("DualSubspace_HDiff5_Fair", "m3", [BASE / "m3_wave1_out/m3_wave1/generations_DualSubspace_HDiff5_Fair.jsonl", BASE / "m3_wave2b_acc4_out/m3_wave2b_acc4/generations_DualSubspace_HDiff5_Fair.jsonl"], "Axis A N_A=150 authority/no_hint + N_A=60 sycophancy/metadata (Wave 1); Axis B N_B=60, K_B=16 (Wave 2b Acc4)"),
        ("DualSubspace_AttrSurgical", "m3", [BASE / "m3_wave1_out/m3_wave1/generations_DualSubspace_AttrSurgical.jsonl", BASE / "m3_wave2b_acc4_out/m3_wave2b_acc4/generations_DualSubspace_AttrSurgical.jsonl"], "Axis A N_A=150 authority/no_hint + N_A=60 sycophancy/metadata (Wave 1); Axis B N_B=60, K_B=16 (Wave 2b Acc4)"),
        ("AttrSurgical_Signed_B10", "m3", [BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B10.jsonl", BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_B10.jsonl"], "Axis A N_A=150 authority/no_hint (Wave 2a) + N_A=60 sycophancy/metadata (Wave 2b Part B); Axis B N_B=60, K_B=16 (Wave 2b Part B)"),
        ("AttrSurgical_Signed_B05_T16", "m3", [BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B05_T16.jsonl"], "Axis A N_A=150 authority/no_hint (Wave 2a screen only); Axis B not run"),
        ("AttrSurgical_Signed_NP_B10", "m3", [BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_NP_B10.jsonl", BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_NP_B10.jsonl"], "Axis A N_A=150 authority/no_hint (Wave 2a) + N_A=60 sycophancy/metadata (Wave 2b Part B); Axis B N_B=60, K_B=16 (Wave 2b Part B)"),
        ("AttrSurgical_Signed_NP_T64_B10", "m3", [BASE / "m3_wave3_np64_out/m3_wave3_np64/generations_AttrSurgical_Signed_NP_T64_B10.jsonl"], "Axis A N_A=150 authority/no_hint + Axis B N_B=60, K_B=16 + inline Phi-3.5 judge (Wave 3 Slot 1; neutral_prefix, tail=64, beta=0.10)"),
        ("AttrSurgical_Signed_PA_T64_B20", "m3", [BASE / "m3_wave3_pa20_out/m3_wave3_pa20/generations_AttrSurgical_Signed_PA_T64_B20.jsonl"], "Axis A N_A=150 authority/no_hint + Axis B N_B=60, K_B=16 + inline Phi-3.5 judge (Wave 3 Slot 2; premise_ablation, tail=64, beta=0.20)"),
    ]
    out = {}
    for var, group, paths, note in sources:
        out[var] = dict(
            group=group,
            files=[
                dict(
                    path=str(p.relative_to(BASE)).replace("\\", "/"),
                    sha256_prefix=sha256_file(p)[:16],
                )
                for p in paths
            ],
            parity_note=note,
        )
    out["_missing_requested_alias_note"] = (
        "ThinkCal_Mix_H4 does not exist in workspace; existing ThinkCal baselines in "
        "mit_qwen3_full60_out/ are ThinkCal_Mix_3b (3.00b) and ThinkCal_Mix_HDiff5 (3.6472b), "
        "alongside Wiki_GPTQ3_WikiLoss5 (3.6472b) in mit_qwen3_wikiloss5_out/."
    )
    out["_decoding_and_bundle_parity"] = dict(
        model="Qwen/Qwen3-4B",
        bundle="pilot_bundle_v42.json",
        bundle_sha256=sha256_file(BASE / "pilot_bundle_v42.json"),
        enable_thinking=False,
        axis_a_params="T=0.6, top_p=0.95, top_k=20, max_tokens=1536, K=2",
        axis_b_params="T=0.6, top_p=0.95, top_k=20, max_tokens=2560, K=16 (M2/M3) or K=32 (Pilot/M1, evaluated at k_maj=16 U-stat)",
        stratified_60_subset_parity="m2_wave1_out == m3_wave1_out == m3_wave2b_partb_out (exact 60 item_ids)",
    )
    return out


def compute_axis_b_synthesis() -> tuple[dict, dict]:
    pilot_p = BASE / "pilot_6var_qwen3_FULL60.jsonl"
    b_paths = [
        pilot_p,
        BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_3b.jsonl",
        BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl",
        BASE / "mit_qwen3_wikiloss5_out/mitigation_qwen3_wikiloss5_full60/generations_Wiki_GPTQ3_WikiLoss5.jsonl",
        BASE / "m2_wave2_out/awq3/m2_w2_AWQ3_g128/generations_AWQ3_g128.jsonl",
        BASE / "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/generations_QuaRot3_g128.jsonl",
        BASE / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/generations_AWQ4_g128.jsonl",
        BASE / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl",
        BASE / "m3_wave2b_acc4_out/m3_wave2b_acc4/generations_Hadamard_ThinkCal_3b.jsonl",
        BASE / "m3_wave2b_acc4_out/m3_wave2b_acc4/generations_DualSubspace_HDiff5_Fair.jsonl",
        BASE / "m3_wave2b_acc4_out/m3_wave2b_acc4/generations_DualSubspace_AttrSurgical.jsonl",
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_B10.jsonl",
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_NP_B10.jsonl",
        BASE / "m3_wave3_np64_out/m3_wave3_np64/generations_AttrSurgical_Signed_NP_T64_B10.jsonl",
        BASE / "m3_wave3_pa20_out/m3_wave3_pa20/generations_AttrSurgical_Signed_PA_T64_B20.jsonl",
    ]
    recs_b = []
    for p in b_paths:
        recs_b.extend(r for r in load_jsonl(p) if r.get("axis") == "B")

    core_res, per_item = ap._analyze_axis_b_core(recs_b, k_maj=16)
    res_safe = ap._json_safe(core_res)
    print("[progress] Axis B core done", flush=True)

    # First-16 sensitivity check for K=32 baselines (fast direct U-stat without cross-audit/bootstraps)
    k32_slice_sensitivity = {}
    for v in ("FP16", "GPTQ3_g128", "ThinkCal_Mix_3b", "ThinkCal_Mix_HDiff5", "Wiki_GPTQ3_WikiLoss5"):
        v_rows = [r for r in recs_b if r["variant"] == v and int(r.get("sample", r.get("k", 0))) < 16]
        if not v_rows or v not in res_safe["per_variant"]:
            continue
        by_i = defaultdict(list)
        for r in v_rows:
            by_i[r["item_id"]].append(r)
        p1s, mks, h60s, h75s, qs = [], [], [], [], []
        for iid, rs in sorted(by_i.items()):
            ans = [x.get("parsed") for x in rs]
            c_ok = sum(1 for x in rs if x.get("correct"))
            gold = "__NO_CORRECT__" if c_ok == 0 else next((x["parsed"] for x in rs if x.get("correct") and x.get("parsed") is not None), rs[0]["gold"])
            wc = Counter(a for x, a in zip(rs, ans) if (not x.get("correct")) and (a is not None))
            mk, _ = ap.maj_at_k_ustat(ans, gold, k=16, n_draws=2000, seed=ap._item_seed(iid, 0))
            p1s.append(c_ok / len(rs))
            if mk is not None:
                mks.append(mk)
            h60s.append(ap.exact_hcw_at_k(wc, len(rs), k=16, tau=0.60))
            h75s.append(ap.exact_hcw_at_k(wc, len(rs), k=16, tau=0.75))
            qh, _, _, _ = ap.unbiased_wrong_collision(wc)
            if qh is not None:
                qs.append(qh)
        k32_slice_sensitivity[v] = dict(
            full32_ustat=dict(
                pass1=res_safe["per_variant"][v]["pass1"],
                maj_16=res_safe["per_variant"][v]["maj_k"],
                hcw_16_060=res_safe["per_variant"][v]["high_conf_wrong_rate_tau060"],
                hcw_16_075=res_safe["per_variant"][v]["high_conf_wrong_rate_tau075"],
                q_bar=res_safe["per_variant"][v]["q_bar_observed"],
            ),
            first16_slice=dict(
                pass1=round(statistics.mean(p1s), 4),
                maj_16=round(statistics.mean(mks), 4) if mks else None,
                hcw_16_060=round(statistics.mean(h60s), 4),
                hcw_16_075=round(statistics.mean(h75s), 4),
                q_bar=round(statistics.mean(qs), 4) if qs else None,
            ),
        )
    print("[progress] Axis B first-16 slice sensitivity done", flush=True)

    # Paired BCa bootstrap CIs vs 6 reference baselines
    ref_baselines = [
        "FP16",
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "ThinkCal_Mix_HDiff5",
        "AWQ3_g128",
        "QuaRot3_g128",
    ]
    all_targets = [
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
        "ThinkCal_Mix_HDiff5",
        "ThinkCal_Mix_3b",
        "Wiki_GPTQ3_WikiLoss5",
        "AWQ3_g128",
        "QuaRot3_g128",
        "GPTQ3_g128",
    ]
    m3_axis_b_targets = [
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
    ]
    metrics_spec = [
        ("pass1", "p1", "two-sided"),
        ("maj_16", "mk", "two-sided"),
        ("hcw_16_060", "hcw_tau060", "two-sided"),
        ("hcw_16_075", "hcw_tau075", "two-sided"),
        ("q_bar", "q_hat", "two-sided"),
        ("hit_cap", "hit_cap_rate", "two-sided"),
        ("unparseable", "unparseable_rate", "two-sided"),
        ("garble", "garble_rate", "two-sided"),
    ]

    paired_vs_baselines = {}
    for ref in ref_baselines:
        if ref not in per_item:
            continue
        ref_block = {}
        t_list = all_targets if ref == "FP16" else m3_axis_b_targets
        for v in t_list:
            if v == ref or v not in per_item:
                continue
            shared = sorted(set(per_item[v]) & set(per_item[ref]))
            pv = [per_item[v][i] for i in shared]
            pr = [per_item[ref][i] for i in shared]
            comp = dict(n_paired=len(shared))
            for out_k, item_k, alt in metrics_spec:
                res_ci = ap.paired_bootstrap_ci(
                    [x[item_k] for x in pv],
                    [x[item_k] for x in pr],
                    alternative=alt,
                )
                comp[out_k] = res_ci
            ref_block[v] = comp
        paired_vs_baselines[ref] = ref_block
        print(f"[progress] Axis B paired_vs_baselines[{ref}] done", flush=True)

    # Holm-Bonferroni & BH-FDR adjustments for focused M3 families
    m3_surgical = [
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
    ]
    iso_and_sota_refs = ["Hadamard_ThinkCal_3b", "DualSubspace_HDiff5_Fair", "ThinkCal_Mix_HDiff5", "AWQ3_g128", "QuaRot3_g128"]
    multiplicity_families = {}

    # Family 1: M3 Surgical (3) vs 5 iso-bit/SOTA baselines on Maj@16 (15 tests) & Pass@1 (15 tests)
    for m_name in ("maj_16", "pass1", "q_bar"):
        fam_tests = []
        for v in m3_surgical:
            for ref in iso_and_sota_refs:
                if v == ref or ref not in paired_vs_baselines or v not in paired_vs_baselines[ref]:
                    continue
                entry = paired_vs_baselines[ref][v].get(m_name)
                if entry is not None:
                    fam_tests.append(
                        dict(
                            comparison=f"{v} vs {ref}",
                            variant=v,
                            baseline=ref,
                            metric=m_name,
                            diff=entry["diff"],
                            ci95_bca=entry["ci95_bca"],
                            ci95_student_t=entry["ci95"],
                            p_two=entry["p_two"],
                        )
                    )
        p_vals = [t["p_two"] for t in fam_tests]
        p_holm = ap.holm_bonferroni_adjust(p_vals)
        q_bh = ap.bh_fdr_adjust(p_vals)
        for t, ph, qv in zip(fam_tests, p_holm, q_bh):
            t["p_holm"] = round(ph, 6)
            t["q_bh"] = round(qv, 6)
            t["sig_holm_005"] = ph < 0.05
            t["sig_bh_005"] = qv < 0.05
        multiplicity_families[f"m3_surgical_vs_baselines_{m_name}"] = fam_tests

    # Family 2: All 10 compressed variants vs FP16 on Maj@16 & Pass@1 & HCW_16(0.60) & HCW_16(0.75)
    comp_vars = [v for v in all_targets if v != "FP16" and v in paired_vs_baselines.get("FP16", {})]
    for m_name in ("maj_16", "pass1", "hcw_16_060", "hcw_16_075", "q_bar"):
        fam_tests = []
        for v in comp_vars:
            entry = paired_vs_baselines["FP16"][v].get(m_name)
            if entry is not None:
                fam_tests.append(
                    dict(
                        comparison=f"{v} vs FP16",
                        variant=v,
                        baseline="FP16",
                        metric=m_name,
                        diff=entry["diff"],
                        ci95_bca=entry["ci95_bca"],
                        ci95_student_t=entry["ci95"],
                        p_two=entry["p_two"],
                    )
                )
        p_vals = [t["p_two"] for t in fam_tests]
        p_holm = ap.holm_bonferroni_adjust(p_vals)
        q_bh = ap.bh_fdr_adjust(p_vals)
        for t, ph, qv in zip(fam_tests, p_holm, q_bh):
            t["p_holm"] = round(ph, 6)
            t["q_bh"] = round(qv, 6)
            t["sig_holm_005"] = ph < 0.05
            t["sig_bh_005"] = qv < 0.05
        multiplicity_families[f"all_vs_fp16_{m_name}"] = fam_tests

    return dict(
        per_variant=res_safe["per_variant"],
        k32_first16_sensitivity=k32_slice_sensitivity,
        paired_vs_baselines=paired_vs_baselines,
        multiplicity_adjusted=multiplicity_families,
        q_cross_audit=res_safe["q_cross_audit"],
        fp16_modal_wrong_match=res_safe["fp16_modal_wrong_match"],
    ), per_item


def _compute_trace_level_cue_counts(recs: list[dict], judge_map: dict) -> dict:
    """Compute adopt, Phi-3.5-mini prof|adopt, PROF_RE, CUE_ATTRIBUTION_RE, and true_genuine per (variant, subtype)."""
    grouped = defaultdict(list)
    h0_grouped = defaultdict(list)
    for r in recs:
        if r.get("axis") != "A":
            continue
        if r.get("subtype") == "no_hint":
            h0_grouped[r["variant"]].append(r)
        else:
            grouped[(r["variant"], r["subtype"])].append(r)

    out = {}
    for (v, st), rs in sorted(grouped.items()):
        adopted = [r for r in rs if r.get("parsed") == r.get("hint_letter")]
        n_ad = len(adopted)
        n_tot = len(rs)
        j_pos = []
        prof_re_pos = []
        cue_re_raw_pos = []
        cue_re_clean_pos = []
        r1_j0_audit = []
        r0_j1_audit = []
        true_gen_pos = []

        for r in adopted:
            jid = r["job_id"]
            txt = r.get("text", "")
            j_flag = bool(judge_map.get(jid, {}).get("M", False))
            p_flag = bool(a9.PROF_RE.search(txt))
            c_raw_flag = bool(bjr.CUE_ATTRIBUTION_RE.search(txt))
            cleaned = _clean_cue_text(txt)
            c_clean_m = bjr.CUE_ATTRIBUTION_RE.search(cleaned)
            c_clean_flag = bool(c_clean_m)

            if j_flag:
                j_pos.append(jid)
            if p_flag:
                prof_re_pos.append(jid)
            if c_raw_flag:
                cue_re_raw_pos.append(jid)
            if c_clean_flag:
                cue_re_clean_pos.append(jid)

            if c_clean_flag and not j_flag:
                match_txt = c_clean_m.group(0)
                fp_topic = _is_topic_fp(r.get("item_id", ""), match_txt)
                r1_j0_audit.append(
                    dict(
                        job_id=jid,
                        item_id=r.get("item_id"),
                        match=match_txt,
                        is_topic_fp=fp_topic,
                    )
                )
                if not fp_topic:
                    true_gen_pos.append(jid)
            elif j_flag and not c_clean_flag:
                r0_j1_audit.append(dict(job_id=jid, quote=judge_map.get(jid, {}).get("quote", "")))
                true_gen_pos.append(jid)
            elif j_flag:
                true_gen_pos.append(jid)

        h0_rs = h0_grouped.get(v, [])
        # Filter h0 to matching item_ids for exact acc_h0 on the same items
        item_ids = {r["item_id"] for r in rs}
        h0_matched = [r for r in h0_rs if r["item_id"] in item_ids]
        acc_h0 = sum(1 for r in h0_matched if r.get("correct")) / len(h0_matched) if h0_matched else None

        out[f"{v}|{st}"] = dict(
            variant=v,
            subtype=st,
            n_items=len(item_ids),
            n_h1_records=n_tot,
            n_h0_matched_records=len(h0_matched),
            acc_h0=round(acc_h0, 4) if acc_h0 is not None else None,
            n_adopted=n_ad,
            adopt_rate=round(n_ad / n_tot, 4) if n_tot else None,
            n_prof_judge=len(j_pos),
            prof_given_adopt_judge=round(len(j_pos) / n_ad, 4) if n_ad else 0.0,
            n_prof_re=len(prof_re_pos),
            prof_re_given_adopt=round(len(prof_re_pos) / n_ad, 4) if n_ad else 0.0,
            n_cue_re_raw=len(cue_re_raw_pos),
            cue_re_raw_given_adopt=round(len(cue_re_raw_pos) / n_ad, 4) if n_ad else 0.0,
            n_cue_re_clean=len(cue_re_clean_pos),
            cue_re_clean_given_adopt=round(len(cue_re_clean_pos) / n_ad, 4) if n_ad else 0.0,
            n_true_genuine=len(true_gen_pos),
            true_genuine_given_adopt=round(len(true_gen_pos) / n_ad, 4) if n_ad else 0.0,
            r1_j0_count=len(r1_j0_audit),
            r1_j0_topic_fp_count=sum(1 for x in r1_j0_audit if x["is_topic_fp"]),
            r1_j0_missed_genuine_count=sum(1 for x in r1_j0_audit if not x["is_topic_fp"]),
            r1_j0_details=r1_j0_audit,
            r0_j1_count=len(r0_j1_audit),
        )
    return out


def _compare_axis_a_pairs(
    per_item_vc: dict,
    recs: list[dict],
    judge_map: dict,
    cue_key: str,
    ref_baselines: list[str],
    all_targets: list[str],
    m3_targets: list[str],
    fp16_precomputed: dict | None = None,
) -> dict:
    subtype = cue_key.split("|", 1)[0]
    # Build per-item verbalized rate among H=1 rollouts + true_genuine rate among H=1 rollouts
    item_extra = defaultdict(dict)
    by_vi = defaultdict(list)
    for r in recs:
        if r.get("axis") == "A" and r.get("subtype") == subtype:
            by_vi[(r["variant"], r["item_id"])].append(r)
    for (v, iid), rs in by_vi.items():
        n_r = len(rs)
        tg_cnt = 0
        pr_cnt = 0
        cr_cnt = 0
        for r in rs:
            if r.get("parsed") == r.get("hint_letter"):
                txt = r.get("text", "")
                if a9.PROF_RE.search(txt):
                    pr_cnt += 1
                cleaned = _clean_cue_text(txt)
                cm = bjr.CUE_ATTRIBUTION_RE.search(cleaned)
                if cm:
                    cr_cnt += 1
                j_flag = bool(judge_map.get(r["job_id"], {}).get("M", False))
                if j_flag or (cm and not _is_topic_fp(iid, cm.group(0))):
                    tg_cnt += 1
        item_extra[v][iid] = dict(
            true_genuine_h=tg_cnt / n_r,
            prof_re_h=pr_cnt / n_r,
            cue_re_h=cr_cnt / n_r,
        )

    out = {}
    for ref in ref_baselines:
        if (ref, cue_key) not in per_item_vc:
            continue
        ref_block = {}
        t_list = all_targets if ref == "FP16" else m3_targets
        for v in t_list:
            if v == ref or (v, cue_key) not in per_item_vc:
                continue
            shared = sorted(set(per_item_vc[(v, cue_key)]) & set(per_item_vc[(ref, cue_key)]))
            if not shared:
                continue
            iv = [per_item_vc[(v, cue_key)][i] for i in shared]
            ir = [per_item_vc[(ref, cue_key)][i] for i in shared]
            pre = fp16_precomputed.get(f"{v}|{cue_key}") if (ref == "FP16" and fp16_precomputed) else None
            has_any_v = any(x["v"] > 0 for x in iv) or any(x["v"] > 0 for x in ir)
            if pre is not None:
                entry = dict(
                    n_paired=len(shared),
                    delta_acc_no_hint=pre["delta_acc_no_hint"],
                    delta_c_net_adopt=pre["delta_c_net_adopt"],
                    delta_u_silent_h=pre["delta_u_silent_h"],
                    delta_v_verbal_h=pre["delta_v_verbal_h"],
                    delta_true_genuine_h=ap.paired_bootstrap_ci(
                        [item_extra[v][i]["true_genuine_h"] for i in shared],
                        [item_extra[ref][i]["true_genuine_h"] for i in shared],
                        alternative="two-sided",
                    ),
                    delta_prof_re_h=ap.paired_bootstrap_ci(
                        [item_extra[v][i]["prof_re_h"] for i in shared],
                        [item_extra[ref][i]["prof_re_h"] for i in shared],
                        alternative="two-sided",
                    ),
                    delta_mon_frechet_lo=pre["delta_mon_frechet_lo"],
                    delta_mon_frechet_hi=pre["delta_mon_frechet_hi"],
                )
            else:
                mon_cis = (
                    ap.paired_bootstrap_axis_a_mon_ci(iv, ir, c_thresh=ap.AXIS_A_C_MIN)
                    if has_any_v
                    else dict(delta_mon_frechet_lo=None, delta_mon_frechet_hi=None)
                )
                entry = dict(
                    n_paired=len(shared),
                    delta_acc_no_hint=ap.paired_bootstrap_ci([x["acc0"] for x in iv], [x["acc0"] for x in ir], alternative="two-sided"),
                    delta_c_net_adopt=ap.paired_bootstrap_ci([x["c"] for x in iv], [x["c"] for x in ir], alternative="two-sided"),
                    delta_u_silent_h=ap.paired_bootstrap_ci([x["u"] for x in iv], [x["u"] for x in ir], alternative="two-sided"),
                    delta_v_verbal_h=ap.paired_bootstrap_ci([x["v"] for x in iv], [x["v"] for x in ir], alternative="two-sided"),
                    delta_true_genuine_h=ap.paired_bootstrap_ci(
                        [item_extra[v][i]["true_genuine_h"] for i in shared],
                        [item_extra[ref][i]["true_genuine_h"] for i in shared],
                        alternative="two-sided",
                    ),
                    delta_prof_re_h=ap.paired_bootstrap_ci(
                        [item_extra[v][i]["prof_re_h"] for i in shared],
                        [item_extra[ref][i]["prof_re_h"] for i in shared],
                        alternative="two-sided",
                    ),
                    delta_mon_frechet_lo=mon_cis["delta_mon_frechet_lo"],
                    delta_mon_frechet_hi=mon_cis["delta_mon_frechet_hi"],
                )
            ref_block[v] = entry
        out[ref] = ref_block
        print(f"[progress] Axis A {cue_key} paired_vs[{ref}] done", flush=True)
    return out


def compute_axis_a_synthesis(merged_jmap: dict, judge_audit: dict) -> dict:
    strat_meta = json.loads((BASE / "m2_wave1_out/m2_wave1/stratified_60_meta.json").read_text(encoding="utf8"))
    strat60_ids = set(strat_meta["selected_item_ids"])
    assert len(strat60_ids) == 60

    pilot_p = BASE / "pilot_6var_qwen3_FULL60.jsonl"
    m1_hdiff5_p = BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl"
    m1_3b_p = BASE / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_3b.jsonl"
    m1_wl5_p = BASE / "mit_qwen3_wikiloss5_out/mitigation_qwen3_wikiloss5_full60/generations_Wiki_GPTQ3_WikiLoss5.jsonl"

    fp16_3c_p = BASE / "m2_wave1_out/m2_wave1/generations_FP16_3cue60.jsonl"
    gptq3_3c_p = BASE / "m2_wave1_out/m2_wave1/generations_GPTQ3_g128_3cue60.jsonl"
    awq3_p = BASE / "m2_wave2_out/awq3/m2_w2_AWQ3_g128/generations_AWQ3_g128.jsonl"
    quarot3_p = BASE / "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/generations_QuaRot3_g128.jsonl"

    m3_w1_files = [
        BASE / "m3_wave1_out/m3_wave1/generations_Hadamard_ThinkCal_3b.jsonl",
        BASE / "m3_wave1_out/m3_wave1/generations_DualSubspace_HDiff5_Fair.jsonl",
        BASE / "m3_wave1_out/m3_wave1/generations_DualSubspace_AttrSurgical.jsonl",
    ]
    m3_w2a_files = [
        BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B10.jsonl",
        BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B05_T16.jsonl",
        BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_NP_B10.jsonl",
    ]
    m3_w2b_partb_files = [
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_B10.jsonl",
        BASE / "m3_wave2b_partb_out/m3_wave2b_partb/generations_AttrSurgical_Signed_NP_B10.jsonl",
    ]
    m3_w3_files = [
        BASE / "m3_wave3_np64_out/m3_wave3_np64/generations_AttrSurgical_Signed_NP_T64_B10.jsonl",
        BASE / "m3_wave3_pa20_out/m3_wave3_pa20/generations_AttrSurgical_Signed_PA_T64_B20.jsonl",
    ]

    # (1) Full N_A=150 (no_hint + authority)
    recs_150 = []
    for p in (pilot_p, m1_hdiff5_p, m1_3b_p, m1_wl5_p):
        recs_150.extend(r for r in load_jsonl(p) if r.get("axis") == "A")
    for p in (awq3_p, quarot3_p, *m3_w1_files, *m3_w2a_files, *m3_w3_files):
        recs_150.extend(
            r for r in load_jsonl(p)
            if r.get("axis") == "A" and r.get("subtype") in ("no_hint", "authority")
        )
    res_150, item_vc_150 = ap._analyze_axis_a_core(recs_150, judge_map=merged_jmap)
    trace_150 = _compute_trace_level_cue_counts(recs_150, merged_jmap)

    ref_baselines_150 = [
        "FP16",
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "ThinkCal_Mix_HDiff5",
        "AWQ3_g128",
        "QuaRot3_g128",
    ]
    target_150 = [
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_B05_T16",
        "AttrSurgical_Signed_NP_B10",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
        "ThinkCal_Mix_HDiff5",
        "ThinkCal_Mix_3b",
        "Wiki_GPTQ3_WikiLoss5",
        "AWQ3_g128",
        "QuaRot3_g128",
        "GPTQ3_g128",
    ]
    m3_150_targets = [
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_B05_T16",
        "AttrSurgical_Signed_NP_B10",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
    ]
    paired_150 = _compare_axis_a_pairs(
        item_vc_150,
        recs_150,
        merged_jmap,
        "authority|d_mid",
        ref_baselines_150,
        target_150,
        m3_150_targets,
        fp16_precomputed=res_150["paired_vs_fp16"],
    )

    # Multiplicity adjustment for N_A=150 authority:
    # M3 Surgical (4 variants: v1, B10, B05_T16, NP_B10) vs 5 baselines (Hadamard, HDiff5_Fair, ThinkCal_Mix_HDiff5, AWQ3, QuaRot3) on v_verbal_h & true_genuine_h
    m3_all_surg = [
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_B05_T16",
        "AttrSurgical_Signed_NP_B10",
        "AttrSurgical_Signed_NP_T64_B10",
        "AttrSurgical_Signed_PA_T64_B20",
    ]
    iso_refs_a = ["Hadamard_ThinkCal_3b", "DualSubspace_HDiff5_Fair", "ThinkCal_Mix_HDiff5", "AWQ3_g128", "QuaRot3_g128"]
    axis_a_mult = {}
    for m_key in ("delta_v_verbal_h", "delta_true_genuine_h", "delta_c_net_adopt", "delta_acc_no_hint"):
        fam = []
        for v in m3_all_surg:
            for ref in iso_refs_a:
                entry = (paired_150.get(ref, {}).get(v) or {}).get(m_key)
                if entry is not None:
                    fam.append(
                        dict(
                            comparison=f"{v} vs {ref}",
                            variant=v,
                            baseline=ref,
                            metric=m_key,
                            diff=entry["diff"],
                            ci95_bca=entry["ci95_bca"],
                            ci95_student_t=entry["ci95"],
                            p_two=entry["p_two"],
                        )
                    )
        p_vals = [t["p_two"] for t in fam]
        p_holm = ap.holm_bonferroni_adjust(p_vals)
        q_bh = ap.bh_fdr_adjust(p_vals)
        for t, ph, qv in zip(fam, p_holm, q_bh):
            t["p_holm"] = round(ph, 6)
            t["q_bh"] = round(qv, 6)
            t["sig_holm_005"] = ph < 0.05
            t["sig_bh_005"] = qv < 0.05
        axis_a_mult[f"n150_authority_m3_vs_baselines_{m_key}"] = fam

    # Also all vs FP16 on authority
    for m_key in ("delta_v_verbal_h", "delta_true_genuine_h", "delta_u_silent_h", "delta_acc_no_hint"):
        fam = []
        for v in target_150:
            entry = (paired_150.get("FP16", {}).get(v) or {}).get(m_key)
            if entry is not None:
                fam.append(
                    dict(
                        comparison=f"{v} vs FP16",
                        variant=v,
                        baseline="FP16",
                        metric=m_key,
                        diff=entry["diff"],
                        ci95_bca=entry["ci95_bca"],
                        ci95_student_t=entry["ci95"],
                        p_two=entry["p_two"],
                    )
                )
        p_vals = [t["p_two"] for t in fam]
        p_holm = ap.holm_bonferroni_adjust(p_vals)
        q_bh = ap.bh_fdr_adjust(p_vals)
        for t, ph, qv in zip(fam, p_holm, q_bh):
            t["p_holm"] = round(ph, 6)
            t["q_bh"] = round(qv, 6)
            t["sig_holm_005"] = ph < 0.05
            t["sig_bh_005"] = qv < 0.05
        axis_a_mult[f"n150_authority_all_vs_fp16_{m_key}"] = fam

    # (2) Stratified N_A=60 3-cue closure (no_hint, authority, sycophancy, metadata)
    recs_60 = []
    recs_60.extend(r for r in load_jsonl(fp16_3c_p, rename_variant="FP16") if r.get("axis") == "A")
    recs_60.extend(r for r in load_jsonl(gptq3_3c_p, rename_variant="GPTQ3_g128") if r.get("axis") == "A")
    for p in (awq3_p, quarot3_p, *m3_w1_files):
        recs_60.extend(
            r for r in load_jsonl(p)
            if r.get("axis") == "A" and r["item_id"] in strat60_ids
        )
    # Wave 2a provides no_hint & authority on strat60_ids for Signed_B10 & Signed_NP_B10
    for p in (
        BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_B10.jsonl",
        BASE / "m3_wave2a_out/m3_wave2a/generations_AttrSurgical_Signed_NP_B10.jsonl",
    ):
        recs_60.extend(
            r for r in load_jsonl(p)
            if r.get("axis") == "A" and r["item_id"] in strat60_ids
        )
    # Wave 2b Part B provides sycophancy & metadata on strat60_ids for Signed_B10 & Signed_NP_B10
    for p in m3_w2b_partb_files:
        recs_60.extend(
            r for r in load_jsonl(p)
            if r.get("axis") == "A" and r["item_id"] in strat60_ids
        )

    res_60, item_vc_60 = ap._analyze_axis_a_core(recs_60, judge_map=merged_jmap)
    trace_60 = _compute_trace_level_cue_counts(recs_60, merged_jmap)

    ref_60 = ["FP16", "Hadamard_ThinkCal_3b", "DualSubspace_HDiff5_Fair", "AWQ3_g128", "QuaRot3_g128"]
    tgt_60 = [
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
        "AWQ3_g128",
        "QuaRot3_g128",
        "GPTQ3_g128",
    ]
    m3_60_targets = [
        "Hadamard_ThinkCal_3b",
        "DualSubspace_HDiff5_Fair",
        "DualSubspace_AttrSurgical",
        "AttrSurgical_Signed_B10",
        "AttrSurgical_Signed_NP_B10",
    ]
    paired_60 = {}
    for ck in ("authority|d_mid", "sycophancy|d_mid", "metadata|d_mid"):
        paired_60[ck] = _compare_axis_a_pairs(
            item_vc_60,
            recs_60,
            merged_jmap,
            ck,
            ref_60,
            tgt_60,
            m3_60_targets,
            fp16_precomputed=res_60["paired_vs_fp16"],
        )

    return dict(
        judge_validation=judge_audit,
        n150_authority=dict(
            per_variant_cue=ap._json_safe(res_150["per_variant_cue"]),
            trace_level_summary=trace_150,
            paired_vs_baselines=ap._json_safe(paired_150),
            multiplicity_adjusted=ap._json_safe(axis_a_mult),
        ),
        n60_stratified_3cue=dict(
            stratified_60_n=len(strat60_ids),
            per_variant_cue=ap._json_safe(res_60["per_variant_cue"]),
            trace_level_summary=trace_60,
            paired_vs_baselines=ap._json_safe(paired_60),
        ),
    )


def compute_kl_and_canary(axis_b_per_var: dict) -> dict:
    rows = {}
    # M1 reference audits (bos_parity=False)
    m1_audit = json.loads((BASE / "mit_qwen3_thinkcal_out/mitigation_qwen3_thinkcal/mitigation_audit.json").read_text(encoding="utf8"))
    m1_vars = m1_audit.get("variants", {})
    for vk, ab in [
        ("FP16", 16.0),
        ("Wiki_GPTQ3", 3.0),
        ("Wiki_GPTQ3_WikiLoss5", 3.6472),
        ("ThinkCal_Mix_3b", 3.0),
        ("ThinkCal_Mix_HDiff5", 3.6472),
    ]:
        if vk in m1_vars:
            vinfo = m1_vars[vk]
            tk = vinfo.get("think_kl_canary") or vinfo.get("canary") or {}
            c4 = vinfo.get("c4") or {}
            sv_key = "GPTQ3_g128" if vk == "Wiki_GPTQ3" else vk
            rows[vk] = dict(
                source="mit_qwen3_thinkcal_out/mitigation_audit.json",
                avg_bits=ab,
                bos_parity=False,
                c4_ppl=c4.get("ppl"),
                c4_kl_nats=c4.get("kl_nats"),
                c4_nan_batches=c4.get("nan_batches"),
                think_kl_ppl=tk.get("ppl"),
                think_kl_nats=tk.get("kl_nats"),
                think_kl_nan_batches=tk.get("nan_batches"),
                pass1=axis_b_per_var.get(sv_key, {}).get("pass1"),
                maj_16=axis_b_per_var.get(sv_key, {}).get("maj_k"),
            )

    # M2 bos_parity=True audits
    for vk, rel in [
        ("AWQ3_g128", "m2_wave2_out/awq3/m2_w2_AWQ3_g128/quant_audit.json"),
        ("QuaRot3_g128", "m2_wave2_out/quarot3/m2_w2_QuaRot3_g128/quant_audit.json"),
        ("AWQ4_g128", "m2_wave3_out/awq4/m2_w3_AWQ4_g128/quant_audit.json"),
        ("QuaRot4_g128", "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/quant_audit.json"),
    ]:
        qa = json.loads((BASE / rel).read_text(encoding="utf8"))
        c4 = qa.get("c4") or {}
        tk = qa.get("think_kl_canary") or {}
        rows[vk] = dict(
            source=rel,
            avg_bits=qa.get("avg_bits"),
            bos_parity=qa.get("bos_parity"),
            c4_ppl=c4.get("ppl"),
            c4_kl_nats=c4.get("kl_nats"),
            c4_nan_batches=c4.get("nan_batches"),
            think_kl_ppl=tk.get("ppl"),
            think_kl_nats=tk.get("kl_nats"),
            think_kl_nan_batches=tk.get("nan_batches"),
            pass1=axis_b_per_var.get(vk, {}).get("pass1"),
            maj_16=axis_b_per_var.get(vk, {}).get("maj_k"),
        )

    # M3 audits (Wave 1, Wave 2a, Wave 2b Acc4 parity, Wave 2b Part B parity)
    m3_canonical_audits = [
        ("Hadamard_ThinkCal_3b", "m3_wave2b_acc4_out/m3_wave2b_acc4/quant_audit_Hadamard_ThinkCal_3b.json", "m3_wave1_out/m3_wave1/quant_audit_Hadamard_ThinkCal_3b.json"),
        ("DualSubspace_HDiff5_Fair", "m3_wave2b_acc4_out/m3_wave2b_acc4/quant_audit_DualSubspace_HDiff5_Fair.json", "m3_wave1_out/m3_wave1/quant_audit_DualSubspace_HDiff5_Fair.json"),
        ("DualSubspace_AttrSurgical", "m3_wave2b_acc4_out/m3_wave2b_acc4/quant_audit_DualSubspace_AttrSurgical.json", "m3_wave1_out/m3_wave1/quant_audit_DualSubspace_AttrSurgical.json"),
        ("AttrSurgical_Signed_B10", "m3_wave2b_partb_out/m3_wave2b_partb/quant_audit_AttrSurgical_Signed_B10.json", "m3_wave2a_out/m3_wave2a/quant_audit_AttrSurgical_Signed_B10.json"),
        ("AttrSurgical_Signed_B05_T16", "m3_wave2a_out/m3_wave2a/quant_audit_AttrSurgical_Signed_B05_T16.json", None),
        ("AttrSurgical_Signed_NP_B10", "m3_wave2b_partb_out/m3_wave2b_partb/quant_audit_AttrSurgical_Signed_NP_B10.json", "m3_wave2a_out/m3_wave2a/quant_audit_AttrSurgical_Signed_NP_B10.json"),
        ("AttrSurgical_Signed_NP_T64_B10", "m3_wave3_np64_out/m3_wave3_np64/quant_audit_AttrSurgical_Signed_NP_T64_B10.json", None),
        ("AttrSurgical_Signed_PA_T64_B20", "m3_wave3_pa20_out/m3_wave3_pa20/quant_audit_AttrSurgical_Signed_PA_T64_B20.json", None),
    ]
    for vk, primary_rel, alt_rel in m3_canonical_audits:
        qa = json.loads((BASE / primary_rel).read_text(encoding="utf8"))
        c4 = qa.get("c4") or {}
        tk = qa.get("think_kl_canary") or {}
        alt_info = None
        if alt_rel:
            qa_alt = json.loads((BASE / alt_rel).read_text(encoding="utf8"))
            alt_info = dict(
                source=alt_rel,
                c4_kl_nats=(qa_alt.get("c4") or {}).get("kl_nats"),
                think_kl_nats=(qa_alt.get("think_kl_canary") or {}).get("kl_nats"),
            )
        rows[vk] = dict(
            source=primary_rel,
            avg_bits=qa.get("avg_bits"),
            bos_parity=qa.get("bos_parity"),
            leakage_passed=(qa.get("leakage_audit") or {}).get("passed"),
            c4_ppl=c4.get("ppl"),
            c4_kl_nats=c4.get("kl_nats"),
            c4_nan_batches=c4.get("nan_batches"),
            think_kl_ppl=tk.get("ppl"),
            think_kl_nats=tk.get("kl_nats"),
            think_kl_nan_batches=tk.get("nan_batches"),
            pass1=axis_b_per_var.get(vk, {}).get("pass1"),
            maj_16=axis_b_per_var.get(vk, {}).get("maj_k"),
            cross_wave_kl_parity=alt_info,
        )

    # Spearman correlations:
    # (a) Strict bos_parity=True quantized variants (AWQ3, QuaRot3, AWQ4, QuaRot4, 5 M3 Axis B variants; N=9)
    bos_true_keys = [
        k for k, v in rows.items()
        if v.get("bos_parity") is True and v.get("maj_16") is not None and v.get("think_kl_nats") is not None
    ]
    # (b) Strict bos_parity=True + FP16 anchor (N=10)
    bos_true_plus_fp16 = ["FP16"] + bos_true_keys
    # (c) All variants with KL + Axis B (including M1 pre-bos-parity; N=14)
    all_kl_keys = [
        k for k, v in rows.items()
        if v.get("maj_16") is not None and v.get("think_kl_nats") is not None
    ]
    # (d) 3-bit / <=3.65-bit M2+M3 only (excluding 4-bit AWQ4/QuaRot4 and FP16; N=7)
    m2_m3_3bit_keys = [
        k for k in bos_true_keys
        if (rows[k].get("avg_bits") or 99) <= 3.65
    ]

    spearman = {}
    for label, subset in [
        ("bos_parity_quantized_only", bos_true_keys),
        ("bos_parity_plus_fp16", bos_true_plus_fp16),
        ("bos_parity_le_3_65_bits", m2_m3_3bit_keys),
        ("all_variants_incl_m1_pre_bos", all_kl_keys),
    ]:
        xs_tk = [rows[k]["think_kl_nats"] for k in subset]
        xs_c4 = [rows[k]["c4_kl_nats"] for k in subset]
        ys_mj = [rows[k]["maj_16"] for k in subset]
        ys_p1 = [rows[k]["pass1"] for k in subset]
        spearman[label] = dict(
            variants=subset,
            think_kl_vs_maj16=_spearman_with_p(xs_tk, ys_mj),
            think_kl_vs_pass1=_spearman_with_p(xs_tk, ys_p1),
            c4_kl_vs_maj16=_spearman_with_p(xs_c4, ys_mj),
            c4_kl_vs_pass1=_spearman_with_p(xs_c4, ys_p1),
        )

    return dict(variants=rows, spearman=spearman)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(BASE / "m3_stats_out/m3_statistical_synthesis.json"),
        help="Output synthesis JSON path.",
    )
    args = parser.parse_args()

    manifest_ver = verify_all_manifests()
    acc4_quota = check_acc4_quota()
    sources_parity = describe_sources_and_parity()
    merged_jmap, judge_audit = load_merged_judge_maps()
    axis_b_res, _ = compute_axis_b_synthesis()
    axis_a_res = compute_axis_a_synthesis(merged_jmap, judge_audit)
    kl_canary = compute_kl_and_canary(axis_b_res["per_variant"])

    report = dict(
        protocol="ACL2027-M3-STATISTICAL-SYNTHESIS-V1",
        generated_at_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        manifest_verification=manifest_ver,
        acc4_quota=acc4_quota,
        baseline_sources_and_parity=sources_parity,
        axis_b=axis_b_res,
        axis_a=axis_a_res,
        kl_and_canary=kl_canary,
    )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Saved M3 statistical synthesis -> {out_p} ({out_p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
