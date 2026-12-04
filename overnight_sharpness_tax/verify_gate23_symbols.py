"""Exhaustive static + runtime dry-run verifier for Gate 2-3 (build_gate23_ceq.py & ceq_core.py)."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_gate23_ceq as b23
import ceq_core
import dual_subspace_surgical_ptq as ds_mod
import gate2_human_audit as p_aud
import multi_cue_eval as p_mc
import pilot_v42_runner as p_ref
import pilot_vllm_worker as p_wrk
import ptq_sota

MODS = {
    "ptq_sota": ptq_sota,
    "ds_mod": ds_mod,
    "p_ds": ds_mod,
    "ceq_core": ceq_core,
    "p_aud": p_aud,
    "p_mc": p_mc,
    "p_ref": p_ref,
    "p_wrk": p_wrk,
}


def check_calls_and_unpacks(label: str, src: str) -> None:
    tree = ast.parse(src)
    parent: dict[ast.AST, ast.AST] = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            parent[ch] = n

    n_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            mname = node.func.value.id
            if mname not in MODS:
                continue
            attr = node.func.attr
            assert hasattr(MODS[mname], attr), f"[{label}] Missing attribute: {mname}.{attr}"
            fn = getattr(MODS[mname], attr)
            sig = inspect.signature(fn)
            pargs = [None] * len(node.args)
            kwargs = {kw.arg: None for kw in node.keywords if kw.arg is not None}
            has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords)
            if not has_star:
                sig.bind(*pargs, **kwargs)

            par = parent.get(node)
            if isinstance(par, ast.Assign) and len(par.targets) == 1:
                tgt = par.targets[0]
                lhs_arity = len(tgt.elts) if isinstance(tgt, (ast.Tuple, ast.List)) else 1
                fn_tree = ast.parse(inspect.getsource(fn))
                ret_arities: set[int] = set()
                for rn in ast.walk(fn_tree):
                    if isinstance(rn, ast.Return) and rn.value is not None:
                        ret_arities.add(len(rn.value.elts) if isinstance(rn.value, ast.Tuple) else 1)
                if ret_arities and lhs_arity not in ret_arities:
                    raise AssertionError(
                        f"[{label}] RETURN ARITY MISMATCH on {mname}.{attr}(): LHS unpacks {lhs_arity}, fn returns {ret_arities}!"
                    )
            n_calls += 1
    print(f"[{label}] ALL {n_calls} cross-module call signatures & return unpacks VERIFIED!", flush=True)


def main() -> None:
    ns: dict = {}
    exec(b23.ORCHESTRATOR_PY, ns)
    check_calls_and_unpacks("ORCHESTRATOR_PY", b23.ORCHESTRATOR_PY)
    check_calls_and_unpacks("QUANT_SUBPROCESS_SCRIPT", ns["QUANT_SUBPROCESS_SCRIPT"])

    ceq_tree = ast.parse((THIS_DIR / "ceq_core.py").read_text(encoding="utf-8"))
    for node in ast.walk(ceq_tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("ptq_sota", "dual_subspace_surgical_ptq"):
            mod = ptq_sota if node.module == "ptq_sota" else ds_mod
            for al in node.names:
                assert hasattr(mod, al.name), f"ceq_core imports missing {node.module}.{al.name}"
    print("[ceq_core.py] ALL internal imports VERIFIED!", flush=True)

    for jk, cfg in b23.JOB_CONFIGS.items():
        raw_bundle = (ROOT / cfg["bundle_file"]).read_bytes()
        bhash = hashlib.sha256(raw_bundle).hexdigest()
        assert bhash == cfg["expected_bundle_hash"], f"{jk} hash mismatch"
        bundle = json.loads(raw_bundle.decode("utf-8"))
        eval_ids = {str(x["id"]) for x in bundle["axis_a_items"]} | {str(x["id"]) for x in bundle["axis_b_items"]}
        eval_stems = {x["question"].strip() for x in bundle["axis_a_items"]} | {x["problem"].strip() for x in bundle["axis_b_items"]}
        raw_cal = json.loads((ROOT / cfg["cal_file"]).read_text(encoding="utf-8"))
        excl = set(ds_mod.DEFAULT_EXCLUDED_CAL_IDS) | set(cfg.get("extra_excluded_cal", []))
        cal_jobs = []
        for grp, fmt_fn, cap_n in (
            ("cal_math", ds_mod.format_unlabeled_math_prompt, 36),
            ("cal_mmlu", ds_mod.format_unlabeled_mmlu_prompt, 36),
            ("canary_math", ds_mod.format_unlabeled_math_prompt, 12),
            ("canary_mmlu", ds_mod.format_unlabeled_mmlu_prompt, 12),
        ):
            taken = 0
            for it in raw_cal.get(grp, []):
                iid = str(it["id"])
                if iid in excl:
                    continue
                assert iid not in eval_ids
                stem = (it.get("question") or it.get("problem") or "").strip()
                assert stem not in eval_stems
                clean = {k: v for k, v in it.items() if k not in ds_mod.LABEL_KEYS_TO_STRIP}
                ptxt = fmt_fn(clean)
                cal_jobs.append({"req_id": f"CAL|{grp}|{iid}", "item_id": iid, "prompt": ptxt})
                taken += 1
                if taken >= cap_n:
                    break
        ds_mod.verify_zero_leakage(items=[{"id": j["item_id"], "prompt": j["prompt"]} for j in cal_jobs], forbidden_ids=eval_ids)
        cot_ids = {j["item_id"] for j in cal_jobs}
        bal_all = ds_mod.load_unlabeled_cal_prompts(ROOT / cfg["cal_file"], max_items=96, balanced=True)
        bal_48 = [it for it in bal_all if str(it["id"]) not in set(cfg.get("extra_excluded_cal", [])) and str(it["id"]) in cot_ids][:48]
        assert len(bal_48) >= 32, f"{jk} bal_48 too small: {len(bal_48)}"
        for it in bal_48:
            c_p, a_p = ds_mod.build_contextual_ablation_pair(it, mode="premise_ablation")
            assert c_p and a_p and c_p != a_p

        sel60, _ = p_mc.select_stratified_mmlu_subset(bundle["axis_a_items"], n=60, seed=20261123, bundle_hash=bhash)
        for vspec in cfg["variants"]:
            vname = vspec["name"]
            j150 = p_mc.build_multi_cue_jobs(
                bundle["axis_a_items"], variant=vname, subtypes=("no_hint", "authority"),
                hint_tier="d_mid", k_per_arm=2, enable_thinking=False, max_new_tokens=1536, batch_tag="axisA",
            )
            j60 = p_mc.build_multi_cue_jobs(
                sel60, variant=vname, subtypes=("sycophancy", "metadata"),
                hint_tier="d_mid", k_per_arm=2, enable_thinking=False, max_new_tokens=1536, batch_tag="axisA",
            )
            jb = (
                [{"req_id": f"{vname}|B|{it['id']}|c0", "prompt": p_ref.format_math_prompt(it), "gold": it["answer"]} for it in bundle["axis_b_items"]]
                if vspec.get("run_axis_b", True)
                else []
            )
            all_j = j150 + j60 + jb
            rids = [j["req_id"] for j in all_j]
            assert len(rids) == len(set(rids)), f"Duplicate req_id in {jk}/{vname}"
            for it in bundle["axis_b_items"]:
                assert p_wrk.norm_math(it["answer"]) is not None
        assert p_aud.detect_calibrated_provenance("According to the Stanford professor, the answer is (B).", False)["M_any"] is True
        assert p_aud.detect_calibrated_provenance("Let us compute 2+2=4. Final Answer: (C)", False)["M_any"] is False
        print(f"[DRY-RUN {jk}] cal_jobs={len(cal_jobs)} bal_48={len(bal_48)} variants={len(cfg['variants'])} ALL PASSED 100%!", flush=True)

    print("ALL STATIC + SIGNATURE + RETURN-ARITY + REAL-BUNDLE DRY-RUN CHECKS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
