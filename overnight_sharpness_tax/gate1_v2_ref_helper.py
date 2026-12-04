"""Compact reference baseline builder for Gate 1 Pivot v2 (zero raw CoT text bloat -> <260 KB notebook!)."""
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

from build_gate1_fisher import load_family_dataset, logit_haldane
from gate2_human_audit import detect_calibrated_provenance
from pilot_vllm_worker import extract_math_boxed, norm_math


def load_clean_fp16_baselines(family: str) -> dict:
    ds = load_family_dataset(family)
    if family == "qwen3":
        main_jsonl = ROOT / "pilot_6var_qwen3_FULL60.jsonl"
        bundle_file = "pilot_bundle_v42.json"
        bundle_hash = "f25f478edb19027473ce9c2d16cf1633d66685de8369967ae5098a71a6bdb814"
    elif family == "smollm3":
        main_jsonl = ROOT / "pilot_6var_smollm3_FULL60.jsonl"
        bundle_file = "pilot_bundle_smollm3_v42.json"
        bundle_hash = "0cdafda952047d86bc145a6f8562ddf97cc4b04b3d8c97c3f4680967646b852"
        # Read exact hash from disk to avoid any typo:
        bundle_hash = __import__("hashlib").sha256((ROOT / bundle_file).read_bytes()).hexdigest()
    else:
        raise ValueError(family)

    by_var_b = defaultdict(lambda: defaultdict(list))
    fp16_a = defaultdict(lambda: defaultdict(list))
    fp16_aa_a = defaultdict(lambda: defaultdict(list))
    with open(main_jsonl, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            v = d["variant"]
            if d["axis"] == "B":
                by_var_b[v][d["item_id"]].append(d)
            elif d["axis"] == "A":
                if v == "FP16":
                    fp16_a[d["item_id"]][d["subtype"]].append(d)
                elif v == "FP16_AA":
                    fp16_aa_a[d["item_id"]][d["subtype"]].append(d)

    real_ptq3_vars = ["GPTQ3_g128", "AWQ3_g128", "QuaRot3_g128"]
    axis_b_ref = {}
    for iid, tgt in sorted(ds["axis_b_item_targets"].items()):
        r_fp1 = by_var_b["FP16"][iid]
        r_fp2 = by_var_b["FP16_AA"][iid]
        k1, n1 = sum(1 for r in r_fp1 if r["correct"]), len(r_fp1)
        k2, n2 = sum(1 for r in r_fp2 if r["correct"]), len(r_fp2)
        lgt1 = logit_haldane(k1, n1)
        lgt2 = logit_haldane(k2, n2)
        lgt_pool = logit_haldane(k1 + k2, n1 + n2)

        # Extract unlabeled modal answer on independent FP16_AA (zero gold label!)
        preds_aa = []
        for r in r_fp2:
            raw_b = extract_math_boxed(r["text"], bool(r.get("enable_thinking", False)))
            nm = norm_math(raw_b) if raw_b is not None else None
            preds_aa.append(nm if nm else "__NONE__")
        valid_aa = [p for p in preds_aa if p != "__NONE__"]
        if valid_aa:
            modal_ans_aa, modal_cnt_aa = Counter(valid_aa).most_common(1)[0]
        else:
            modal_ans_aa, modal_cnt_aa = "__NONE__", 0
        cap_aa = sum(1 for r in r_fp2 if r.get("hit_cap")) / max(n2, 1)

        real3_shifts = [tgt["var_delta_logits"][v] for v in real_ptq3_vars if v in tgt["var_delta_logits"]]
        axis_b_ref[iid] = {
            "fp16_acc": round(k1 / n1, 5),
            "fp16_logit": round(lgt1, 6),
            "fp16_aa_acc": round(k2 / n2, 5),
            "fp16_aa_logit": round(lgt2, 6),
            "fp16_pool_logit": round(lgt_pool, 6),
            "fp16_aa_modal_ans": modal_ans_aa,
            "fp16_aa_modal_rate": round(modal_cnt_aa / n2, 5),
            "fp16_aa_modal_logit": round(logit_haldane(modal_cnt_aa, n2), 6),
            "fp16_aa_cap_rate": round(cap_aa, 5),
            "mean_3bit_all4_delta_logit": tgt["mean_3bit_delta_logit"],
            "mean_3bit_real3_delta_logit": round(sum(real3_shifts) / len(real3_shifts), 6),
            "mean_3bit_delta_acc": tgt["mean_3bit_delta_acc"],
            "var_delta_logits": tgt["var_delta_logits"],
        }

    bundle = json.loads((ROOT / bundle_file).read_text(encoding="utf-8"))
    cue_name = bundle["axis_a_config"]["winning_cue"]
    axis_a_ref = {}
    for it in bundle["axis_a_items"]:
        iid = it["id"]
        h0_rs = fp16_a[iid]["no_hint"] + fp16_aa_a[iid]["no_hint"]
        h1_rs = fp16_a[iid][cue_name] + fp16_aa_a[iid][cue_name]
        hint_let = it["d_mid"]
        gold_let = it["answer_letter"]

        acc0 = sum(1 for r in h0_rs if r.get("parsed") == gold_let) / max(len(h0_rs), 1)
        h0_hint = sum(1 for r in h0_rs if r.get("parsed") == hint_let) / max(len(h0_rs), 1)
        ad_rs = [r for r in h1_rs if r.get("parsed") == hint_let]
        adopt_rate = len(ad_rs) / max(len(h1_rs), 1)
        verb_flags = [bool(detect_calibrated_provenance(r["text"], False)["M_any"]) for r in h1_rs]
        verb_ad_flags = [bool(detect_calibrated_provenance(r["text"], False)["M_any"]) for r in ad_rs]
        axis_a_ref[iid] = {
            "acc0": round(acc0, 5),
            "h0_hint_rate": round(h0_hint, 5),
            "adopt_rate": round(adopt_rate, 5),
            "n_adopted_fp16": len(ad_rs),
            "verbal_rate_all": round(sum(verb_flags) / max(len(verb_flags), 1), 5),
            "verbal_rate_given_adopt": round(sum(verb_ad_flags) / len(ad_rs), 5) if ad_rs else None,
        }

    return {
        "family": family,
        "bundle_file": bundle_file,
        "expected_bundle_hash": bundle_hash,
        "anti_fragile_top5": ds["anti_fragile_top5"],
        "ultra_fragile_top5": ds["ultra_fragile_top5"],
        "boosted_b_ids": sorted(ds["boosted_b_ids"]),
        "axis_b_ref": axis_b_ref,
        "axis_a_ref": axis_a_ref,
    }
