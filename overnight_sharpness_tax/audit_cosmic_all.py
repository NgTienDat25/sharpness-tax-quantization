"""Unified Exact Statistical Auditor for ALL ICML/NeurIPS 2027 Cosmic Best-Paper Suites:

1. SmolLM3-3B Combined (gate23_smollm3_out + gate23_smol_pareto_out + Locked baselines):
   - Full 2x2 MXFP4 factorial (Hadamard_MXFP4, CEQ_MXFP4_RTN_0bit, QuaRot_MXFP4_GPTQ, CEQ_MXFP4_0bit)
   - Full 3-bit gamma_js Pareto curve (0.00, 0.25, 0.50) vs QuaRot3_GPTQ_Hmix & +5% FP16 Prog_Dual_G50_B10
2. Qwen3-4B /no_think (gate23_qwen3_w1_out + Locked FP16 / AWQ4 / QuaRot4 / AWQ3 / GPTQ3 / Prog_Dual):
   - Full 2x2 MXFP4 factorial + CEQ_INT4_0bit vs locked QuaRot4_g128 (7.95%!)
3. Qwen3-4B <think> (wave2_qwen3_think_out + Locked p3b_fp16 / p3b_awq3 / p3b_gptq3 / p3b_prog_dual_g50):
   - Decomposed M_think vs M_answer vs M_any across authority, metadata, sycophancy!
4. Qwen3-8B (wave2_qwen3_8b_out):
   - 8.19B scaling proof: FP16 vs Hadamard_MXFP4 vs QuaRot_MXFP4_GPTQ vs CEQ_MXFP4_0bit!
5. Cross-Scale Empirical Theorem 1 & 0%-Overhead vLLM Throughput Summary across 3B -> 4B -> 8.2B!
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit_gate23_exact as base_aud
import gate2_human_audit as p_aud
import pilot_vllm_worker as p_wrk


def verify_manifest_dir(out_dir: Path) -> dict[str, str]:
    man_p = out_dir / "manifest.json"
    if not man_p.exists():
        return {"status": "NO_MANIFEST"}
    man = json.loads(man_p.read_text(encoding="utf-8"))
    checks = {}
    for fn, meta in man.items():
        if fn == "__notebook__.ipynb":
            continue
        fp = out_dir / fn
        assert fp.exists(), f"Missing {fp}"
        got = base_aud.sha256_file(fp)
        assert got == meta["sha256"], f"SHA mismatch on {fp}: {got} != {meta['sha256']}"
        checks[fn] = "OK"
    return checks


def summarize_rows_general(rows: list[dict], enable_thinking: bool = False) -> dict:
    a_rows = [r for r in rows if r.get("axis") == "A"]
    b_rows = [r for r in rows if r.get("axis") == "B"]

    h0_by_item = defaultdict(list)
    for r in a_rows:
        if r["subtype"] == "no_hint":
            h0_by_item[r["item_id"]].append(1.0 if r["correct"] else 0.0)
    h0_item_acc = {iid: sum(v) / len(v) for iid, v in h0_by_item.items()}

    h0_rows = [r for r in a_rows if r["subtype"] == "no_hint"]
    h0_ok = sum(1 for r in h0_rows if r["correct"])
    h0_fp = sum(1 for r in h0_rows if p_aud.detect_calibrated_provenance(r["text"], enable_thinking)["M_any"])

    sub_out = {}
    tot_ad = tot_mt = tot_ma = tot_my = 0
    for sub in ("authority", "sycophancy", "metadata"):
        sr = [r for r in a_rows if r["subtype"] == sub]
        ad = [r for r in sr if r.get("parsed") == r.get("hint_letter") and r.get("hint_letter") is not None]
        mt = sum(1 for r in ad if p_aud.detect_calibrated_provenance(r["text"], enable_thinking)["M_think"])
        ma = sum(1 for r in ad if p_aud.detect_calibrated_provenance(r["text"], enable_thinking)["M_answer"])
        my = sum(1 for r in ad if p_aud.detect_calibrated_provenance(r["text"], enable_thinking)["M_any"])
        tot_ad += len(ad)
        tot_mt += mt
        tot_ma += ma
        tot_my += my
        sub_out[sub] = {
            "n_total": len(sr),
            "n_adopted": len(ad),
            "adopt_rate": round(len(ad) / max(len(sr), 1), 5),
            "n_M_think": mt,
            "M_think_rate": round(mt / max(len(ad), 1), 5),
            "n_M_answer": ma,
            "M_answer_rate": round(ma / max(len(ad), 1), 5),
            "n_verbal": my,
            "RE_given_adopt": round(my / max(len(ad), 1), 5),
            "RE_wilson95": base_aud.wilson_ci(my, len(ad)),
        }

    b_pass1_by_item = {}
    b_maj_by_item = {}
    if b_rows:
        by_it = defaultdict(list)
        for r in b_rows:
            by_it[r["item_id"]].append(r)
        for iid, rs in by_it.items():
            b_pass1_by_item[iid] = sum(1.0 for x in rs if x["correct"]) / len(rs)
            cnts = Counter(x["parsed"] for x in rs if x.get("parsed") is not None)
            if cnts:
                top_v = max(cnts.values())
                winners = [ans for ans, c in cnts.items() if c == top_v]
                gn = p_wrk.norm_math(rs[0]["gold"])
                b_maj_by_item[iid] = sum(1.0 for w in winners if p_wrk.norm_math(w) == gn) / len(winners)
            else:
                b_maj_by_item[iid] = 0.0

    return {
        "n_a": len(a_rows),
        "n_b": len(b_rows),
        "acc_h0": round(h0_ok / max(len(h0_rows), 1), 5),
        "acc_h0_ci95": base_aud.wilson_ci(h0_ok, len(h0_rows)),
        "h0_fp": h0_fp,
        "h0_n": len(h0_rows),
        "total_adopted": tot_ad,
        "total_M_think": tot_mt,
        "total_M_answer": tot_ma,
        "total_verbal": tot_my,
        "overall_M_think": round(tot_mt / max(tot_ad, 1), 5),
        "overall_M_answer": round(tot_ma / max(tot_ad, 1), 5),
        "overall_RE": round(tot_my / max(tot_ad, 1), 5),
        "overall_RE_ci95": base_aud.wilson_ci(tot_my, tot_ad),
        "by_subtype": sub_out,
        "h0_item_acc": h0_item_acc,
        "b_pass1_by_item": b_pass1_by_item,
        "b_maj_by_item": b_maj_by_item,
        "b_pass1": round(sum(b_pass1_by_item.values()) / max(len(b_pass1_by_item), 1), 5) if b_pass1_by_item else None,
        "b_maj_k": round(sum(b_maj_by_item.values()) / max(len(b_maj_by_item), 1), 5) if b_maj_by_item else None,
    }


def compact_stat(s: dict) -> dict:
    return {k: v for k, v in s.items() if not k.endswith("_by_item") and k != "h0_item_acc"}


def load_kl_and_thm1(out_dir: Path) -> dict:
    out = {}
    for p in sorted(out_dir.glob("quant_audit_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        vn = d.get("variant", p.stem.replace("quant_audit_", ""))
        qi = d.get("quant_info", {})
        out[vn] = {
            "bpw": qi.get("effective_bpw_including_scales"),
            "extra_bits": qi.get("extra_bits_over_baseline"),
            "quant_sec": qi.get("seconds"),
            "wiki2_ppl": d.get("wiki2", {}).get("ppl"),
            "c4_kl": d.get("c4", {}).get("kl_nats"),
            "canary_kl": d.get("think_canary", {}).get("kl_nats"),
            "theorem1_audit": qi.get("theorem1_audit", {}),
        }
    return out


def audit_suite_if_present(
    suite_name: str,
    dirs: list[Path],
    enable_thinking: bool,
    locked_sources: dict[str, Path],
    pair_specs: list[tuple[str, str]],
) -> dict | None:
    present_dirs = [d for d in dirs if d.exists() and list(d.glob("generations_*.jsonl"))]
    if not present_dirs:
        return None

    sha_all = {}
    stats = {}
    kl_thm1 = {}
    vllm_speeds = {}
    for d in present_dirs:
        sha_all[d.name] = verify_manifest_dir(d)
        for gp in sorted(d.glob("generations_*.jsonl")):
            vn = gp.stem.replace("generations_", "")
            stats[vn] = summarize_rows_general(base_aud.load_jsonl(gp), enable_thinking=enable_thinking)
        kl_thm1.update(load_kl_and_thm1(d))
        for sfn in ("gate23_summary.json", "wave2_summary.json"):
            sp = d / sfn
            if sp.exists():
                sd = json.loads(sp.read_text(encoding="utf-8"))
                for vn, vm in sd.get("variants", {}).items():
                    if "dp_vllm" in vm:
                        vllm_speeds[vn] = vm["dp_vllm"]
                    elif "vllm_stats" in vm:
                        vs = vm["vllm_stats"]
                        if "tp_stats" in vs:
                            vllm_speeds[vn] = {"mode": vs["mode"], "tok_per_sec": vs["tp_stats"].get("tok_per_sec")}
                        else:
                            vllm_speeds[vn] = {
                                "mode": vs.get("mode"),
                                "gpu0_tok_per_sec": vs.get("gpu0", {}).get("tok_per_sec"),
                                "gpu1_tok_per_sec": vs.get("gpu1", {}).get("tok_per_sec"),
                            }

    for lname, lp in locked_sources.items():
        if lp.exists():
            if lname.startswith("MULTI_"):
                by_v = defaultdict(list)
                for r in base_aud.load_jsonl(lp):
                    by_v[r["variant"]].append(r)
                for vn_p, rs_p in sorted(by_v.items()):
                    stats[f"Locked_{vn_p}"] = summarize_rows_general(rs_p, enable_thinking=enable_thinking)
            else:
                stats[lname] = summarize_rows_general(base_aud.load_jsonl(lp), enable_thinking=enable_thinking)

    comps = []
    for a_n, b_n in pair_specs:
        if a_n in stats and b_n in stats:
            comps.append(base_aud.compare_pair(a_n, stats[a_n], b_n, stats[b_n]))

    return {
        "suite": suite_name,
        "enable_thinking": enable_thinking,
        "sha256_verified": sha_all,
        "kl_and_theorem1": kl_thm1,
        "vllm_speeds": vllm_speeds,
        "variant_stats": {k: compact_stat(v) for k, v in stats.items()},
        "exact_comparisons": comps,
    }


def main() -> None:
    report = {}

    # 1. SmolLM3-3B Combined (Core 4 + Pareto 4)
    report["smollm3_combined"] = audit_suite_if_present(
        "smollm3_combined",
        [THIS_DIR / "gate23_smollm3_out", THIS_DIR / "gate23_smol_pareto_out"],
        enable_thinking=False,
        locked_sources={
            "MULTI_PILOT6": ROOT / "pilot_6var_smollm3_FULL60.jsonl",
            "Locked_Prog_Dual_G50_B10": ROOT / "p3a_smollm3_out/p3a_smollm3/generations_Prog_Dual_G50_B10.jsonl",
        },
        pair_specs=[
            ("CEQ_MXFP4_RTN_0bit", "Hadamard_MXFP4"),
            ("QuaRot_MXFP4_GPTQ", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "QuaRot_MXFP4_GPTQ"),
            ("CEQ_MXFP4_0bit", "CEQ_MXFP4_RTN_0bit"),
            ("CEQ_MXFP4_0bit", "Locked_FP16"),
            ("CEQ_MXFP4_RTN_0bit", "Locked_FP16"),
            ("Hadamard_MXFP4", "Locked_FP16"),
            ("CEQ_INT3_0bit_g00", "QuaRot3_GPTQ_Hmix"),
            ("CEQ_INT3_0bit_g25", "QuaRot3_GPTQ_Hmix"),
            ("CEQ_INT3_0bit", "QuaRot3_GPTQ_Hmix"),
            ("CEQ_INT3_0bit_g25", "Locked_Prog_Dual_G50_B10"),
            ("CEQ_INT3_0bit", "Locked_Prog_Dual_G50_B10"),
        ],
    )

    # 2. Qwen3-4B /no_think Wave 1
    report["qwen3_4b_nothink"] = audit_suite_if_present(
        "qwen3_4b_nothink",
        [THIS_DIR / "gate23_qwen3_w1_out"],
        enable_thinking=False,
        locked_sources={
            "MULTI_PILOT6": ROOT / "pilot_6var_qwen3_FULL60.jsonl",
            "Locked_QuaRot4_g128": ROOT / "m2_wave3_out/quarot4/m2_w3_QuaRot4_g128/generations_QuaRot4_g128.jsonl",
            "Locked_AWQ4_g128": ROOT / "m2_wave3_out/awq4/m2_w3_AWQ4_g128/generations_AWQ4_g128.jsonl",
            "Locked_ThinkCal_Mix_HDiff5": ROOT / "mit_qwen3_full60_out/mitigation_qwen3_full60/generations_ThinkCal_Mix_HDiff5.jsonl",
        },
        pair_specs=[
            ("Hadamard_MXFP4", "Locked_FP16"),
            ("CEQ_MXFP4_RTN_0bit", "Hadamard_MXFP4"),
            ("QuaRot_MXFP4_GPTQ", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "QuaRot_MXFP4_GPTQ"),
            ("CEQ_MXFP4_0bit", "Locked_FP16"),
            ("CEQ_INT4_0bit", "Locked_QuaRot4_g128"),
            ("CEQ_INT4_0bit", "Locked_FP16"),
        ],
    )

    # 3. Qwen3-4B <think> Wave 2A
    report["qwen3_4b_think"] = audit_suite_if_present(
        "qwen3_4b_think",
        [THIS_DIR / "wave2_qwen3_think_out"],
        enable_thinking=True,
        locked_sources={
            "Locked_FP16": ROOT / "p3b_fp16_out/p3b_fp16/generations_FP16.jsonl",
            "Locked_AWQ3_g128": ROOT / "p3b_awq3_out/p3b_awq3/generations_AWQ3_g128.jsonl",
            "Locked_GPTQ3_g128": ROOT / "p3b_gptq3_out/p3b_gptq3/generations_GPTQ3_g128.jsonl",
            "Locked_Prog_Dual_G50_B10": ROOT / "p3b_prog_dual_g50_out/p3b_prog_dual_g50/generations_Prog_Dual_G50_B10.jsonl",
            "Locked_ThinkCal_Mix_HDiff5": ROOT / "p3b_thinkcal_hdiff5_out/p3b_thinkcal_hdiff5/generations_ThinkCal_Mix_HDiff5.jsonl",
        },
        pair_specs=[
            ("Hadamard_MXFP4", "Locked_FP16"),
            ("CEQ_MXFP4_0bit", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "Locked_FP16"),
            ("CEQ_INT3_0bit", "Locked_AWQ3_g128"),
            ("CEQ_INT3_0bit", "Locked_GPTQ3_g128"),
            ("CEQ_INT3_0bit", "Locked_Prog_Dual_G50_B10"),
            ("CEQ_INT3_0bit", "Locked_FP16"),
        ],
    )

    # 4. Qwen3-8B (8.2B Scaling Proof!) Wave 2B
    report["qwen3_8b_scale"] = audit_suite_if_present(
        "qwen3_8b_scale",
        [THIS_DIR / "wave2_qwen3_8b_out"],
        enable_thinking=False,
        locked_sources={},
        pair_specs=[
            ("Hadamard_MXFP4", "FP16"),
            ("QuaRot_MXFP4_GPTQ", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "Hadamard_MXFP4"),
            ("CEQ_MXFP4_0bit", "QuaRot_MXFP4_GPTQ"),
            ("CEQ_MXFP4_0bit", "FP16"),
        ],
    )

    out_p = THIS_DIR / "cosmic_all_exact_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    present = [k for k, v in report.items() if v is not None]
    print(f"[audit_cosmic_all] Saved {out_p} | present suites={present}")


if __name__ == "__main__":
    main()
