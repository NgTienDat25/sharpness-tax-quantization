"""Static AST, cross-module call signature, and real-bundle dry-run verifier for Wave 2 notebooks."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

OD = Path(__file__).resolve().parent
ROOT = OD.parent
for p in (str(OD), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_cosmic_wave2 as w2
import ceq_core
import dual_subspace_surgical_ptq as ds
import gate2_human_audit as aud
import multi_cue_eval as mc
import pilot_v42_runner as ref
import pilot_vllm_worker as wrk
import ptq_sota


def check_script(name: str, src: str, alias_map: dict) -> None:
    tree = ast.parse(src)
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            al = node.func.value.id
            if al in alias_map:
                mod = alias_map[al]
                fn_name = node.func.attr
                assert hasattr(mod, fn_name), f"{name}: missing {al}.{fn_name}"
                fn = getattr(mod, fn_name)
                if callable(fn):
                    sig = inspect.signature(fn)
                    kws = {kw.arg: None for kw in node.keywords if kw.arg is not None}
                    args_dummy = [None] * len(node.args)
                    sig.bind(*args_dummy, **kws)
                    checked += 1
    print(f"[{name}] ALL {checked} cross-module signatures VERIFIED!")


def main() -> None:
    check_script("WAVE2_QUANT_SUBPROC_PY", w2.WAVE2_QUANT_SUBPROC_PY, {"ds_mod": ds, "ptq_sota": ptq_sota, "ceq_core": ceq_core})
    check_script("WAVE2_ORCHESTRATOR_PY", w2.WAVE2_ORCHESTRATOR_PY, {"p_ds": ds, "p_aud": aud, "p_mc": mc, "p_ref": ref, "p_wrk": wrk})

    for sk, spec in w2.WAVE2_SPECS.items():
        raw_b = (ROOT / spec["bundle_file"]).read_bytes()
        bh = hashlib.sha256(raw_b).hexdigest()
        assert bh == spec["expected_bundle_hash"], f"Hash mismatch on {sk}"
        b = json.loads(raw_b.decode("utf-8"))
        sel60, meta60 = mc.select_stratified_mmlu_subset(b["axis_a_items"], n=60, seed=20261123, bundle_hash=bh)
        assert meta60["subset_hash"] == "7bbf688e63195c94fa8e3471eb142768e0d72825215de82c7c8c19d4e711e28d"
        jobs_a = mc.build_multi_cue_jobs(
            sel60,
            variant="TEST",
            subtypes=("no_hint", "authority", "sycophancy", "metadata"),
            hint_tier="d_mid",
            k_per_arm=2,
            enable_thinking=spec["enable_thinking"],
            max_new_tokens=spec["axis_a_max_new_tokens"],
            batch_tag="axisA",
        )
        assert len(jobs_a) == 240 and sum(j["n_samples"] for j in jobs_a) == 480
        # Verify zero leakage on calibration items
        eval_ids = {str(x["id"]) for x in b["axis_a_items"]} | {str(x["id"]) for x in b["axis_b_items"]}
        raw_cal = json.loads((ROOT / spec["cal_file"]).read_text(encoding="utf-8"))
        excl = set(ds.DEFAULT_EXCLUDED_CAL_IDS)
        cal_cnt = 0
        for grp in ("cal_math", "cal_mmlu", "canary_math", "canary_mmlu"):
            for it in raw_cal.get(grp, []):
                if str(it["id"]) in excl:
                    continue
                assert str(it["id"]) not in eval_ids
                cal_cnt += 1
        assert cal_cnt >= 96
        vnames = [v["name"] for v in spec["variants"]]
        print(f"[DRY-RUN {sk}] subset_hash=EXACT MATCH, jobs_a={len(jobs_a)} (480 gens), cal_pool={cal_cnt}, variants={vnames}")

    print("ALL WAVE 2 STATIC + SIGNATURE + REAL-BUNDLE DRY-RUN CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
