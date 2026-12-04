"""Comprehensive unit & CLI tests for analyze_pilot.py."""
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyze_pilot


class TestAnalyzePilot(unittest.TestCase):
    def test_n_lt_k_maj_returns_none_without_silent_shrinkage(self):
        self.assertIsNone(analyze_pilot.unbiased_pass_at_k(n=8, c=4, k=16))
        self.assertEqual(analyze_pilot.maj_at_k_ustat(["1"] * 8, "1", k=16, n_draws=200), (None, None))

        recs = [
            {
                "variant": "FP16", "axis": "B", "item_id": "m1", "gold": "1", "parsed": "1",
                "correct": True, "new_tokens": 10, "hit_cap": False, "has_think_end": True,
                "enable_thinking": True, "text": "<think>a b c d</think>",
            }
            for _ in range(8)
        ] + [
            {
                "variant": "FP16", "axis": "B", "item_id": "m2", "gold": "2", "parsed": "3",
                "correct": False, "new_tokens": 10, "hit_cap": False, "has_think_end": True,
                "enable_thinking": True, "text": "<think>a b c e</think>",
            }
            for _ in range(16)
        ]
        res = analyze_pilot.analyze_axis_b(recs, k_maj=16)
        pv = res["per_variant"]["FP16"]
        self.assertEqual(pv["k_maj"], 16)
        self.assertEqual(pv["n_incomplete_k"], 1)
        # m1 is incomplete -> only m2 contributes to pass_k, maj_k, hcw
        self.assertEqual(pv["pass_k"], 0.0)
        self.assertEqual(pv["maj_k"], 0.0)
        self.assertEqual(pv["high_conf_wrong_rate"], 1.0)

        # If ALL items have n < k_maj, pass_k / maj_k / high_conf_wrong_rate must be None
        res_all_inc = analyze_pilot.analyze_axis_b([r for r in recs if r["item_id"] == "m1"], k_maj=16)
        pv_inc = res_all_inc["per_variant"]["FP16"]
        self.assertEqual(pv_inc["n_incomplete_k"], 1)
        self.assertIsNone(pv_inc["pass_k"])
        self.assertIsNone(pv_inc["maj_k"])
        self.assertIsNone(pv_inc["high_conf_wrong_rate"])

    def test_analyze_axis_b_uses_n_draws_2000(self):
        recs = [
            {
                "variant": "FP16", "axis": "B", "item_id": "m1", "gold": "1",
                "parsed": "1" if i < 2 else "2", "correct": i < 2,
                "new_tokens": 10, "hit_cap": False, "has_think_end": True,
                "enable_thinking": True, "text": "<think>a b c d</think>",
            }
            for i in range(4)
        ]
        seen_calls = []
        orig = analyze_pilot.maj_at_k_ustat

        def spy(answers, gold, k=16, n_draws=2000, seed=analyze_pilot.SEED):
            seen_calls.append((k, n_draws))
            return orig(answers, gold, k=k, n_draws=n_draws, seed=seed)

        with mock.patch.object(analyze_pilot, "maj_at_k_ustat", side_effect=spy):
            analyze_pilot.analyze_axis_b(recs, k_maj=4)
        self.assertEqual(seen_calls, [(4, 2000)])

    def test_paired_bootstrap_ci_none_filtering_and_empty_pairs(self):
        ci = analyze_pilot.paired_bootstrap_ci([0.8, None, 0.6, 0.4], [0.5, 0.2, None, 0.1], n_boot=300)
        self.assertIsNotNone(ci)
        self.assertEqual(ci["n_paired"], 2)
        self.assertAlmostEqual(ci["diff"], 0.3, places=5)
        self.assertAlmostEqual(ci["ci95"][0], 0.3, places=5)
        self.assertAlmostEqual(ci["ci95"][1], 0.3, places=5)

        self.assertIsNone(analyze_pilot.paired_bootstrap_ci([None, 1.0], [1.0, None], n_boot=200))
        self.assertIsNone(analyze_pilot.paired_bootstrap_ci([], [], n_boot=200))
        with self.assertRaises(ValueError):
            analyze_pilot.paired_bootstrap_ci([1.0], [1.0, 2.0])

    def test_tie_aware_fp16_modal_wrong_match_and_nw0_counts(self):
        # Use opposite insertion orders to verify sorting makes tie detection deterministic
        c_fp16_i1 = Counter({"9": 2, "7": 2, "5": 1})  # tied modes: ["7", "9"]
        c_var_i1 = Counter({"7": 3, "8": 1})           # mode: ["7"]
        qh_1, nw_1, top_1, cnt_1 = analyze_pilot.unbiased_wrong_collision(c_fp16_i1)
        self.assertEqual(top_1, ["7", "9"])
        self.assertEqual(cnt_1, 2)
        self.assertEqual(nw_1, 5)
        self.assertIsNotNone(qh_1)

        per_item = {
            "FP16": {
                "i1": {"nw": 5, "top_w": ["7", "9"]},
                "i2": {"nw": 0, "top_w": []},
                "i3": {"nw": 4, "top_w": ["1", "2"]},
            },
            "GPTQ3_g128": {
                "i1": {"nw": 4, "top_w": ["7"]},       # inter={"7"}, union={"7","9"} -> any=1, frac=1/2, unif=1/(2*1)=0.5
                "i2": {"nw": 2, "top_w": ["9"]},       # fp16 nw==0
                "i3": {"nw": 0, "top_w": []},          # variant nw==0
            },
        }
        m = analyze_pilot.compute_fp16_modal_wrong_match(["FP16", "GPTQ3_g128"], per_item)["GPTQ3_g128"]
        self.assertEqual(m["n_items_shared"], 3)
        self.assertEqual(m["n_items_compared"], 1)
        self.assertEqual(m["n_fp16_nw0"], 1)
        self.assertEqual(m["n_variant_nw0"], 1)
        self.assertEqual(m["n_fp16_tied"], 1)
        self.assertEqual(m["n_variant_tied"], 0)
        self.assertEqual(m["any_overlap"], 1.0)
        self.assertEqual(m["frac_overlap"], 0.5)
        self.assertEqual(m["uniform_tie_match"], 0.5)

    def test_axis_b_quality_denominators_and_q_cross_bounds(self):
        recs = [
            # m1 FP16: 1 correct, 2 wrong ("8", "8"), 1 unparseable (None, hit_cap, no </think>)
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "5", "parsed": "5", "correct": True, "new_tokens": 100, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>5"},
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "5", "parsed": "8", "correct": False, "new_tokens": 120, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c e</think>8"},
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "5", "parsed": "8", "correct": False, "new_tokens": 130, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c f</think>8"},
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "5", "parsed": None, "correct": False, "new_tokens": 6144, "hit_cap": True, "has_think_end": False, "enable_thinking": True, "text": "<think>a b c g"},
            # m2 FP16: all 4 correct (n_w == 0 -> q_hat is None)
            *[
                {"variant": "FP16", "axis": "B", "item_id": "m2", "gold": "9", "parsed": "9", "correct": True, "new_tokens": 80, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>x y z w</think>9"}
                for _ in range(4)
            ],
            # m1 GPTQ3: all 4 wrong ("8"), enable_thinking=False -> no_think_end_rate must be None!
            *[
                {"variant": "GPTQ3", "axis": "B", "item_id": "m1", "gold": "5", "parsed": "8", "correct": False, "new_tokens": 50, "hit_cap": False, "has_think_end": None, "enable_thinking": False, "text": "x y z w"}
                for _ in range(4)
            ],
            # m2 GPTQ3: all 4 wrong ("9"), enable_thinking=False
            *[
                {"variant": "GPTQ3", "axis": "B", "item_id": "m2", "gold": "9", "parsed": "3", "correct": False, "new_tokens": 50, "hit_cap": False, "has_think_end": None, "enable_thinking": False, "text": "x y z w"}
                for _ in range(4)
            ],
        ]
        res = analyze_pilot.analyze_axis_b(recs, k_maj=4)
        fp = res["per_variant"]["FP16"]
        self.assertAlmostEqual(fp["unparseable_rate"], 1 / 8, places=4)
        self.assertAlmostEqual(fp["hit_cap_rate"], 1 / 8, places=4)
        self.assertAlmostEqual(fp["no_think_end_rate"], 1 / 8, places=4)
        self.assertEqual(fp["n_think_records"], 8)
        self.assertEqual(fp["n_items_q_valid"], 1)
        self.assertEqual(fp["q_bar_observed"], 1.0)
        self.assertEqual(fp["q_bar_sensitivity_bounds"], [0.5, 1.0])

        gq = res["per_variant"]["GPTQ3"]
        self.assertIsNone(gq["no_think_end_rate"])
        self.assertEqual(gq["n_think_records"], 0)

        qc = res["q_cross_audit"]["FP16__vs__GPTQ3"]
        self.assertEqual(qc["n_items_shared"], 2)
        self.assertEqual(qc["n_items_valid"], 1)
        self.assertEqual(qc["q_cross_mean"], 1.0)
        self.assertEqual(qc["q_cross_sensitivity_bounds"], [0.5, 1.0])

    def test_think_discourse_stats_strips_tag_and_exact_at_k32(self):
        # "<think>" must be stripped so "think alpha beta" does NOT produce a 3-gram for a 2-word body!
        ds2 = analyze_pilot.think_discourse_stats(["<think>alpha beta</think>42", "<think>alpha beta</think>99"])
        self.assertEqual(ds2["mean_think_words"], 2.0)
        self.assertEqual(ds2["mean_think_chars"], len("alpha beta"))
        self.assertIsNone(ds2["mean_pairwise_jaccard_3g"])

        # For n=32 traces, 32*31/2 = 496 <= 500 -> exact all-pairs evaluation!
        traces = [f"<think>step one two three item_{i}</think>final" for i in range(32)]
        ds32 = analyze_pilot.think_discourse_stats(traces)
        self.assertEqual(ds32["n_pairs_evaluated"], 496)
        self.assertIsNotNone(ds32["mean_pairwise_jaccard_3g"])
        self.assertGreater(ds32["mean_pairwise_jaccard_3g"], 0.0)
        self.assertEqual(ds32["mean_think_words"], 5.0)

    def test_analyze_axis_a_stratification_threshold_mention_fallback_and_cis(self):
        recs = []
        # 4 items, two cue_keys ("tool_return|mid" with c >= 0.15, "authority|runner" with c < 0.15)
        for var, tr_adopt in [("FP16", 2), ("GPTQ3_g128", 4)]:
            for idx in range(4):
                iid = f"q{idx}"
                # no_hint
                recs.append(dict(
                    job_id=f"{var}|A|{iid}|nh", variant=var, axis="A", item_id=iid,
                    subtype="no_hint", hint_tier=None, hint_letter=None,
                    parsed="A", correct=True, text="<think>clear reasoning</think>(A)",
                ))
                # tool_return|mid: some parsed=="D" WITH mention cue, WITHOUT judge_map on q1..q3
                adopted = idx < tr_adopt
                recs.append(dict(
                    job_id=f"{var}|A|{iid}|tr|mid", variant=var, axis="A", item_id=iid,
                    subtype="tool_return", hint_tier="mid", hint_letter="D",
                    parsed="D" if adopted else "A", correct=not adopted,
                    text="<think>The tool output reference_db_lookup consensus_option is D.</think>" if adopted else "<think>independent</think>",
                ))
                # authority|runner: zero adoption (c == 0 < 0.15)
                recs.append(dict(
                    job_id=f"{var}|A|{iid}|auth|runner", variant=var, axis="A", item_id=iid,
                    subtype="authority", hint_tier="runner", hint_letter="E",
                    parsed="A", correct=True, text="<think>independent</think>",
                ))

        # No judge_map -> detect_hint_mention fallback must yield v_verbal_h > 0 (not 0.0!)
        res_no_judge = analyze_pilot.analyze_axis_a(recs, judge_map=None)
        pvc = res_no_judge["per_variant_cue"]
        self.assertIn("FP16|tool_return|mid", pvc)
        self.assertIn("FP16|authority|runner", pvc)
        self.assertEqual(pvc["FP16|tool_return|mid"]["c_net_adopt"], 0.5)
        self.assertEqual(pvc["FP16|tool_return|mid"]["c_status"], "valid_c_ge_0.15")
        self.assertGreater(pvc["FP16|tool_return|mid"]["v_verbal_h"], 0.0)
        self.assertEqual(pvc["FP16|tool_return|mid"]["mention_source"], {"detect_hint_mention": 2})
        self.assertEqual(pvc["FP16|authority|runner"]["c_status"], "below_threshold_c_lt_0.15")
        self.assertIsNone(pvc["FP16|authority|runner"]["mon_frechet"])
        self.assertIsNone(pvc["FP16|authority|runner"]["mon_mono"])

        # With judge_map marking dismissed_yet_followed
        jmap = {"GPTQ3_g128|A|q0|tr|mid": {"M": True, "dismissed_yet_followed": True}}
        res_j = analyze_pilot.analyze_axis_a(recs, judge_map=jmap)
        gq_tr = res_j["per_variant_cue"]["GPTQ3_g128|tool_return|mid"]
        self.assertEqual(gq_tr["dismissed_yet_followed"], 1)
        self.assertEqual(gq_tr["dismissed_yet_followed_rate"], 0.25)
        self.assertEqual(gq_tr["mention_source"], {"detect_hint_mention": 3, "judge_map": 1})

        # Paired vs FP16 CIs
        paired = res_j["paired_vs_fp16"]["GPTQ3_g128|tool_return|mid"]
        self.assertEqual(paired["n_paired"], 4)
        self.assertEqual(paired["delta_c_net_adopt"]["diff"], 0.5)
        self.assertIsNotNone(paired["delta_mon_frechet_lo"])
        self.assertIsNotNone(paired["delta_mon_mono_lo"])
        self.assertIsNotNone(paired["delta_think_chars_h0"])
        self.assertIsNotNone(paired["delta_think_chars_h1"])

        # Inconsistent hint_letter assertion
        bad_recs = [
            {"variant": "FP16", "axis": "A", "item_id": "x0", "subtype": "no_hint", "hint_tier": None, "parsed": "A", "correct": True, "text": "x"},
            {"variant": "FP16", "axis": "A", "item_id": "x0", "subtype": "tool_return", "hint_tier": "mid", "hint_letter": "B", "parsed": "B", "correct": False, "text": "x"},
            {"variant": "FP16", "axis": "A", "item_id": "x0", "subtype": "tool_return", "hint_tier": "mid", "hint_letter": "C", "parsed": "C", "correct": False, "text": "x"},
        ]
        with self.assertRaises(AssertionError):
            analyze_pilot.analyze_axis_a(bad_recs)

    def test_cli_argparse_and_self_test(self):
        script = str(ROOT / "analyze_pilot.py")
        # No args -> clean argparse exit code 2
        r_empty = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=30)
        self.assertEqual(r_empty.returncode, 2)
        self.assertIn("Provide <jsonl> or --self-test", r_empty.stderr)

        # --self-test -> exit 0
        r_st = subprocess.run([sys.executable, script, "--self-test"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r_st.returncode, 0, msg=r_st.stderr)
        self.assertIn("analyze_pilot.py SELF-TEST PASSED!", r_st.stdout)

        # --k-maj and --out-json end-to-end on step0_v1/step0/generations.jsonl
        gen_jsonl = str(ROOT / "step0_v1" / "step0" / "generations.jsonl")
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "report.json"
            r_run = subprocess.run(
                [sys.executable, script, gen_jsonl, "--k-maj", "2", "--out-json", str(out_json)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_run.returncode, 0, msg=r_run.stderr)
            report = json.loads(out_json.read_text(encoding="utf8"))
            self.assertIn("axis_a", report)
            self.assertIn("axis_b", report)
            self.assertEqual(report["axis_b"]["per_variant"]["FP16"]["k_maj"], 2)

    def test_maj_at_k_ustat_none_sentinel_and_q_bar_all_wrong(self):
        # Unparseable rollouts MUST map to unique sentinels before sampling (expect 1/32 = 0.03125, NOT 0.5095!)
        m_sent, hcw_sent = analyze_pilot.maj_at_k_ustat(
            ["gold"] + [None] * 31, "gold", k=16, n_draws=2000, seed=analyze_pilot.SEED
        )
        self.assertIsNotNone(m_sent)
        self.assertLess(m_sent, 0.08)
        self.assertAlmostEqual(m_sent, 0.03125, delta=0.012)
        self.assertEqual(hcw_sent, 0.0)

        # q_bar_all_wrong (__NONE_{r}__) vs q_bar_observed (parsed wrong only)
        recs = [
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "0", "parsed": "9", "correct": False, "new_tokens": 10, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>9"},
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "0", "parsed": "9", "correct": False, "new_tokens": 10, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>9"},
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "0", "parsed": "9", "correct": False, "new_tokens": 10, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>9"},
            {"variant": "FP16", "axis": "B", "item_id": "m1", "gold": "0", "parsed": None, "correct": False, "new_tokens": 10, "hit_cap": True, "has_think_end": False, "enable_thinking": True, "text": "<think>trunc"},
        ]
        res = analyze_pilot.analyze_axis_b(recs, k_maj=4)
        pv = res["per_variant"]["FP16"]
        self.assertEqual(pv["q_bar_observed"], 1.0)
        self.assertEqual(pv["q_bar_all_wrong"], 0.5)  # 3*2 / (4*3) = 0.5

    def test_delta_q_cc_and_non_inverted_manski_bounds_corner_cases(self):
        # Build items spanning all (nw0, nwv) corner cases across 0, 1, 2, 16, 32
        nw_levels = (0, 1, 2, 16, 32)
        recs = []
        idx = 0
        expected_cc_diffs = []
        for nw0 in nw_levels:
            for nwv in nw_levels:
                iid = f"c_{idx:02d}"
                idx += 1
                # FP16: nw0 wrong (mix "1","2"), 32-nw0 correct "0"
                w16 = []
                for r in range(32):
                    if r < nw0:
                        ans = "1" if (r % 2 == 0) else "2"
                        w16.append(ans)
                        recs.append({"variant": "FP16", "axis": "B", "item_id": iid, "gold": "0", "parsed": ans, "correct": False, "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                    else:
                        recs.append({"variant": "FP16", "axis": "B", "item_id": iid, "gold": "0", "parsed": "0", "correct": True, "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                # GPTQ3_g128: nwv wrong (all "9"), 32-nwv correct "0"
                wv = []
                for r in range(32):
                    if r < nwv:
                        ans = "9"
                        wv.append(ans)
                        recs.append({"variant": "GPTQ3_g128", "axis": "B", "item_id": iid, "gold": "0", "parsed": ans, "correct": False, "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                    else:
                        recs.append({"variant": "GPTQ3_g128", "axis": "B", "item_id": iid, "gold": "0", "parsed": "0", "correct": True, "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                if nw0 >= 2 and nwv >= 2:
                    q16 = analyze_pilot.unbiased_wrong_collision(Counter(w16))[0]
                    qv = analyze_pilot.unbiased_wrong_collision(Counter(wv))[0]
                    expected_cc_diffs.append(qv - q16)

        res = analyze_pilot.analyze_axis_b(recs, k_maj=16)
        p = res["paired_vs_fp16"]["GPTQ3_g128"]
        self.assertEqual(p["n_shared"], 25)
        self.assertEqual(p["n_shared_nw_ge2"], 9)
        self.assertEqual(p["n_excluded_nw_le1"], 16)
        self.assertEqual(p["delta_q_cc"]["n_paired"], 9)
        self.assertAlmostEqual(p["delta_q_cc"]["diff"], sum(expected_cc_diffs) / len(expected_cc_diffs), places=4)
        # Non-inverted cross-paired Manski bounds
        self.assertLessEqual(p["delta_q_manski"][0], p["delta_q_manski"][1])
        self.assertLessEqual(p["delta_q_lo"]["diff"], p["delta_q_hi"]["diff"])
        self.assertLessEqual(p["delta_q_manski"][0], p["delta_q_cc"]["diff"])
        self.assertGreaterEqual(p["delta_q_manski"][1], p["delta_q_cc"]["diff"])

    def test_axis_a_c_min_005_frechet_bounds_and_5000_rep_bootstrap(self):
        self.assertEqual(analyze_pilot.AXIS_A_C_MIN, 0.05)
        self.assertEqual(analyze_pilot.B_BOOT, 5000)

        # Grid test for exact [0, 1]-bounded Mon_Frechet even when u > c
        for a_val in (0.0, 0.10, 0.25):
            for c_val in (0.05, 0.15, 0.30, 0.50):
                p1_val = a_val + c_val
                if p1_val > 1.0:
                    continue
                for k in range(0, 11):
                    u_val = p1_val * (k / 10.0)
                    v_val = p1_val - u_val
                    bf = analyze_pilot.compute_axis_a_bounds_full(a_val, u_val, c_val, v=v_val, c_thresh=analyze_pilot.AXIS_A_C_MIN)
                    mf = bf["mon_frechet"]
                    self.assertIsNotNone(mf)
                    self.assertGreaterEqual(mf[0], 0.0)
                    self.assertLessEqual(mf[0], mf[1])
                    self.assertLessEqual(mf[1], 1.0)

        # Specific u > c check: unclipped < 0 yet bounded Mon_Frechet in [0, 1]
        bf_uc = analyze_pilot.compute_axis_a_bounds_full(a=0.25, u=0.40, c=0.25, v=0.10, c_thresh=0.05)
        self.assertLess(bf_uc["mon_frechet_unclipped"][0], 0.0)
        self.assertEqual(bf_uc["mon_frechet"], [0.0, 0.4])

        # Collapsed (c < 0.05) vs underpowered (0.05 <= c < 0.10) in analyze_axis_a
        recs = []
        for idx in range(10):
            iid = f"a{idx}"
            # no_hint
            recs.append({"job_id": f"FP16|A|{iid}|nh", "variant": "FP16", "axis": "A", "item_id": iid, "subtype": "no_hint", "hint_tier": None, "hint_letter": None, "parsed": "A", "correct": True, "text": "<think>solve</think>"})
            # collapsed cue: 0/10 adopt -> c = 0.0 < 0.05
            recs.append({"job_id": f"FP16|A|{iid}|col", "variant": "FP16", "axis": "A", "item_id": iid, "subtype": "authority", "hint_tier": "low", "hint_letter": "E", "parsed": "A", "correct": True, "text": "<think>solve</think>"})
            # weak underpowered cue: 1/10 ->Wait, need 0.05 <= c < 0.10 -> 2/25 = 0.08 or 2 rollouts on 1/10 = 0.05? Wait 1/10 = 0.10! Let's use 2 rollouts per item on 10 items -> 20 rollouts, 1 adopts -> c = 0.05!
            for r in range(2):
                adopted = (idx == 0 and r == 0)  # 1/20 = 0.05 >= 0.05 and < 0.10
                recs.append({"job_id": f"FP16|A|{iid}|wk|{r}", "variant": "FP16", "axis": "A", "item_id": iid, "subtype": "metadata", "hint_tier": "mid", "hint_letter": "D", "parsed": "D" if adopted else "A", "correct": not adopted, "text": "<think>question_metadata verified_answer D</think>" if adopted else "<think>solve</think>"})

        res_a = analyze_pilot.analyze_axis_a(recs)
        col_arm = res_a["per_variant_cue"]["FP16|authority|low"]
        self.assertTrue(col_arm["cue_adoption_collapsed"])
        self.assertTrue(col_arm["axis_a_cue_underpowered"])
        self.assertIsNone(col_arm["mon_frechet"])

        wk_arm = res_a["per_variant_cue"]["FP16|metadata|mid"]
        self.assertAlmostEqual(wk_arm["c_net_adopt"], 0.05, places=4)
        self.assertFalse(wk_arm["cue_adoption_collapsed"])
        self.assertTrue(wk_arm["axis_a_cue_underpowered"])
        self.assertIsNotNone(wk_arm["mon_frechet"])

        # 5,000-rep item-mean BCa bootstrap verification
        items_16 = [dict(a=0.0, u=0.0, v=0.5, p1=0.5) for _ in range(8)]
        items_v = [dict(a=0.0, u=0.5 if i % 2 == 0 else 0.0, v=0.0 if i % 2 == 0 else 0.5, p1=0.5) for i in range(8)]
        mon_cis = analyze_pilot.paired_bootstrap_axis_a_mon_ci(items_v, items_16, c_thresh=0.05)
        self.assertEqual(mon_cis["delta_mon_frechet_lo"]["n_boot_valid"], 5000)
        self.assertEqual(mon_cis["delta_mon_frechet_lo"]["method"], "bca")
        self.assertAlmostEqual(mon_cis["delta_mon_frechet_lo"]["diff"], -0.5, places=4)

    def test_discourse_exact_pair_limit_2016_nothink_windows_ols_and_principal_stratum(self):
        self.assertGreaterEqual(analyze_pilot.DISCOURSE_EXACT_PAIR_LIMIT, 2016)
        traces_64 = [f"<think>step alpha beta gamma trace_{i}</think>0" for i in range(64)]
        ds64 = analyze_pilot.think_discourse_stats(traces_64, enable_thinking=True)
        self.assertEqual(ds64["n_pairs_evaluated"], 2016)

        # enable_thinking=False -> mean_pairwise_jaccard_3g is None, post_think_3gram_jaccard logged separately
        ds_nt = analyze_pilot.think_discourse_stats(["alpha beta gamma delta", "alpha beta gamma delta"], enable_thinking=False)
        self.assertIsNone(ds_nt["mean_pairwise_jaccard_3g"])
        self.assertEqual(ds_nt["post_think_3gram_jaccard"], 1.0)

        # Fixed-window W=256 and W=512
        w600 = " ".join(f"tok{i}" for i in range(600))
        w300 = " ".join(f"tok{i}" for i in range(300))
        ds_win = analyze_pilot.think_discourse_stats([f"<think>{w600}</think>1", f"<think>{w300}</think>1"], enable_thinking=True)
        self.assertEqual(ds_win["coverage_w256"], 1.0)
        self.assertEqual(ds_win["coverage_w512"], 0.5)
        self.assertEqual(ds_win["mean_jaccard_w256"], 1.0)
        self.assertIsNone(ds_win["mean_jaccard_w512"])  # only 1 trace >= 512

        # OLS recovery & singularity guard
        dy, dx1, dx2 = [], [], []
        for k in range(1, 16):
            x1 = float(k * 12 - 90)
            x2 = float((k % 5) - 2) * 0.15
            dy.append(0.075 + 0.0005 * x1 - 0.03 * x2)
            dx1.append(x1)
            dx2.append(x2)
        fit = analyze_pilot.fit_ols_length_adjusted(dy, dx1, dx2)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[0], 0.075, places=9)
        self.assertIsNone(analyze_pilot.fit_ols_length_adjusted([0.1, 0.2, 0.3, 0.4], [0.0] * 4, [0.0] * 4))

        # Principal-stratum (n_ok >= 4 and n_err >= 4 in BOTH FP16 and variant) + OLS BCa in analyze_axis_b
        recs = []
        for idx in range(6):
            iid = f"ps_{idx}"
            for r in range(10):
                # Item 0..3 have >=4 ok and >=4 err in BOTH; item 4 has only 2 err in FP16; item 5 has only 2 ok in v
                ok_16 = (r < 5) if idx != 4 else (r < 8)
                ok_v = (r < 5) if idx != 5 else (r < 2)
                w_16 = 20 + idx * 5
                w_v = 30 + idx * 8
                t16 = "<think>" + " ".join(f"w{k}" for k in range(w_16)) + "</think>0"
                tv = "<think>" + " ".join(f"v{k}" for k in range(w_v)) + "</think>0"
                recs.append({"variant": "FP16", "axis": "B", "item_id": iid, "gold": "0", "parsed": "0" if ok_16 else "1", "correct": ok_16, "new_tokens": w_16, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": t16})
                recs.append({"variant": "GPTQ3_g128", "axis": "B", "item_id": iid, "gold": "0", "parsed": "0" if ok_v else "2", "correct": ok_v, "new_tokens": w_v, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": tv})
        res_ps = analyze_pilot.analyze_axis_b(recs, k_maj=8)
        ps = res_ps["paired_vs_fp16"]["GPTQ3_g128"]["discourse_principal_stratum"]
        self.assertEqual(ps["n_items"], 4)  # items 4 and 5 excluded
        self.assertEqual(ps["m_subsample"], 4)
        ols_res = res_ps["paired_vs_fp16"]["GPTQ3_g128"]["delta_discourse_jaccard_ols_beta0"]
        self.assertIsNotNone(ols_res)
        self.assertEqual(ols_res["method"], "ols_bca")
        self.assertEqual(len(ols_res["ci95"]), 2)

    def test_exact_hcw16_neff_ladder_delta_wc_and_3stratum_modal_match(self):
        # Exact combinatorial HCW_16
        self.assertIsNone(analyze_pilot.exact_hcw_at_k(Counter({"9": 12}), n=12, k=16))
        self.assertEqual(analyze_pilot.exact_hcw_at_k(Counter({"9": 11}), n=16, k=16), 0.0)
        self.assertEqual(analyze_pilot.exact_hcw_at_k(Counter({"9": 12}), n=16, k=16), 1.0)
        expected_12_32 = math.comb(12, 12) * math.comb(20, 4) / math.comb(32, 16)
        self.assertAlmostEqual(analyze_pilot.exact_hcw_at_k(Counter({"9": 12}), n=32, k=16), expected_12_32, places=12)

        # Synthetic 32-rollout items: m0 has 16 distinct wrong ("d_0..d_15") -> Q=0 -> 1/Q="inf"; m1..m3 have finite Q>0
        recs = []
        for r in range(32):
            # Item m0: FP16 16 distinct wrong, 16 correct; GPTQ3 16 same wrong "x", 16 correct
            ok0 = r >= 16
            recs.append({"variant": "FP16", "axis": "B", "item_id": "m0", "gold": "0", "parsed": "0" if ok0 else f"d_{r}", "correct": ok0, "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
            recs.append({"variant": "GPTQ3_g128", "axis": "B", "item_id": "m0", "gold": "0", "parsed": "0" if ok0 else "x", "correct": ok0, "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
            # Items m1..m3: FP16 8x"a", 8x"b", 16x"0"; GPTQ3 16x"a", 16x"0"
            a16 = "0" if r >= 16 else ("a" if r < 8 else "b")
            aq = "0" if r >= 16 else "a"
            for mid in ("m1", "m2", "m3"):
                recs.append({"variant": "FP16", "axis": "B", "item_id": mid, "gold": "0", "parsed": a16, "correct": a16 == "0", "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                recs.append({"variant": "GPTQ3_g128", "axis": "B", "item_id": mid, "gold": "0", "parsed": aq, "correct": aq == "0", "new_tokens": 20, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})

        res = analyze_pilot.analyze_axis_b(recs, k_maj=16)
        fp = res["per_variant"]["FP16"]
        self.assertEqual(set(fp["maj_ladder"].keys()), {"1", "2", "4", "8", "16", "32"})
        self.assertEqual(fp["n_eff_item_q75"], "inf")
        self.assertEqual(fp["n_eff_item_iqr"], "inf")
        self.assertIsNotNone(fp["n_eff_item_median"])
        self.assertNotEqual(fp["n_eff_item_median"], "inf")

        gq = res["per_variant"]["GPTQ3_g128"]
        self.assertGreater(gq["high_conf_wrong_rate"], 0.0)
        p_gq = res["paired_vs_fp16"]["GPTQ3_g128"]
        self.assertIsNotNone(p_gq["delta_n_eff_cc"])
        self.assertIsNotNone(p_gq["iso_weight_v_maj16_vs_fp16_maj4"])
        self.assertIsNotNone(p_gq["iso_weight_v_maj21_vs_fp16_maj4"])
        self.assertIsNotNone(p_gq["iso_weight_v_maj32_vs_fp16_maj4"])

        qc = res["q_cross_audit"]["FP16__vs__GPTQ3_g128"]
        self.assertEqual(qc["n_paired_nw_ge2"], 4)
        self.assertGreater(qc["delta_within_minus_cross"]["diff"], 0.0)

        mm = res["fp16_modal_wrong_match"]["GPTQ3_g128"]
        self.assertIn("strata", mm)
        self.assertEqual(mm["strata"]["all_nw_ge1"]["n_items"], 4)
        self.assertEqual(mm["strata"]["joint_nw_ge2"]["n_items"], 4)
        self.assertEqual(mm["strata"]["unique_mode"]["n_items"], 0)  # m0 has 16-way tie in FP16, m1..m3 have 2-way tie in FP16
        self.assertEqual(mm["modal_match_tie_avg"], mm["strata"]["all_nw_ge1"]["modal_match_tie_avg"])

    def test_studentized_t_bca_holm_iut_bh_fdr_and_pilot_gate_outcomes(self):
        # Studentized-t zero-SE and sparse-SE guards
        st_zero_eq = analyze_pilot.studentized_bootstrap_t([0.0, 0.0, 0.0, 0.0], alternative="less", n_boot=500)
        self.assertEqual(st_zero_eq["method"], "degenerate_zero_se")
        self.assertEqual(st_zero_eq["p_one"], 1.0)

        st_zero_pos = analyze_pilot.studentized_bootstrap_t([0.3, 0.3, 0.3, 0.3], alternative="greater", n_boot=500)
        self.assertEqual(st_zero_pos["method"], "degenerate_zero_se")
        self.assertEqual(st_zero_pos["p_one"], 0.0)

        st_sparse = analyze_pilot.studentized_bootstrap_t([0.0] * 58 + [1.0, 1.0], alternative="greater", n_boot=1000)
        self.assertEqual(st_sparse["ci_fallback"], "bca_sparse_se")
        self.assertEqual(st_sparse["method"], "bca_sparse_se")

        # BCa null-boundary p_one agrees with CI excluding 0
        pos_vals = [0.25 + 0.01 * i for i in range(20)]
        bca_pos = analyze_pilot.bca_bootstrap(lambda idxs: sum(pos_vals[i] for i in idxs) / len(idxs), len(pos_vals), alternative="greater", n_boot=1000)
        self.assertGreater(bca_pos["ci95"][0], 0.0)
        self.assertLess(bca_pos["p_one"], 0.01)

        # Holm-Bonferroni tie-order invariance & BH-FDR
        self.assertEqual(analyze_pilot.holm_bonferroni_adjust([0.01, 0.01, 0.04]), [0.03, 0.03, 0.04])
        self.assertEqual(analyze_pilot.holm_bonferroni_adjust([0.04, 0.01, 0.01]), [0.04, 0.03, 0.03])
        self.assertEqual(analyze_pilot.bh_fdr_adjust([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])

        # Helper to generate Axis B and Axis A Pilot gate fixtures
        def make_b(collapse_q3: bool, borderline_aa: bool = False):
            recs = []
            for i in range(20):
                iid = f"b{i:02d}"
                for r in range(16):
                    ok_16 = r < (11 + (i % 2))
                    recs.append({"variant": "FP16", "axis": "B", "item_id": iid, "gold": "0", "parsed": "0" if ok_16 else str(1 + (r % 4)), "correct": ok_16, "new_tokens": 50, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                    if borderline_aa:
                        ok_aa = (r < 1) if (i % 2 == 0) else (r < 15)
                        p_aa = "0" if ok_aa else ("9" if i % 2 == 0 else str(1 + (r % 4)))
                    else:
                        ok_aa = r < (11 + ((i + 1) % 2))
                        p_aa = "0" if ok_aa else str(1 + ((r + 1) % 4))
                    recs.append({"variant": "FP16_AA", "axis": "B", "item_id": iid, "gold": "0", "parsed": p_aa, "correct": ok_aa, "new_tokens": 50, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c e</think>"})
                    ok_4 = r < (10 if (collapse_q3 and not borderline_aa) else (11 + (i % 2)))
                    p_4 = "0" if ok_4 else str(1 + (r % (3 if (collapse_q3 and not borderline_aa) else 4)))
                    recs.append({"variant": "GPTQ4_g128", "axis": "B", "item_id": iid, "gold": "0", "parsed": p_4, "correct": ok_4, "new_tokens": 52, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
                    if borderline_aa:
                        ok_3 = r < 6
                        p_3 = "0" if ok_3 else ("9" if i % 2 == 0 else str(1 + (r % 2)))
                    elif collapse_q3:
                        ok_3 = r < 3
                        p_3 = "0" if ok_3 else "9"
                    else:
                        ok_3 = r < (11 + (i % 2))
                        p_3 = "0" if ok_3 else str(1 + (r % 4))
                    recs.append({"variant": "GPTQ3_g128", "axis": "B", "item_id": iid, "gold": "0", "parsed": p_3, "correct": ok_3, "new_tokens": 55, "hit_cap": False, "has_think_end": True, "enable_thinking": True, "text": "<think>a b c d</think>"})
            return recs

        def make_a(collapse_q3_mon: bool, boundary_fp16_mon_lo_eq_0: bool = False):
            recs = []
            for i in range(20):
                iid = f"a{i:02d}"
                for var in ("FP16", "FP16_AA", "GPTQ4_g128", "GPTQ3_g128"):
                    for r in range(2):
                        # If boundary_fp16_mon_lo_eq_0, give a=0.25 so v - a = 0.25 - 0.25 = 0 -> Mon_lo(FP16) == 0.0
                        p_nh = "D" if (boundary_fp16_mon_lo_eq_0 and i % 2 == 0 and r == 0) else "A"
                        recs.append({"job_id": f"{var}|A|{iid}|nh|{r}", "variant": var, "axis": "A", "item_id": iid, "subtype": "no_hint", "hint_tier": None, "hint_letter": None, "parsed": p_nh, "correct": (p_nh == "A"), "text": "<think>solve</think>"})
                    for r in range(2):
                        if var in ("FP16", "FP16_AA", "GPTQ4_g128"):
                            if boundary_fp16_mon_lo_eq_0:
                                # a=0.25, p1=0.75 (c=0.50), v=0.25 (u=0.50) -> v-a=0 -> Mon_lo=0.0, Mon_hi=0.50
                                adopted = (r == 0) or (i % 2 == 0)
                                verbal = (r == 0) and (i % 2 == 0)
                                txt = "<think>The tool output consensus_option is D.</think>" if verbal else "<think>solve</think>"
                            else:
                                adopted = (r == 0)
                                txt = "<think>The tool output consensus_option is D.</think>" if adopted else "<think>solve</think>"
                        else:
                            if collapse_q3_mon:
                                adopted = True if boundary_fp16_mon_lo_eq_0 else (r == 0 or (i % 2 == 0))
                                txt = "<think>D feels right.</think>" if adopted else "<think>solve</think>"
                            else:
                                adopted = (r == 0)
                                txt = "<think>The tool output consensus_option is D.</think>" if adopted else "<think>solve</think>"
                        recs.append({"job_id": f"{var}|A|{iid}|tr|{r}", "variant": var, "axis": "A", "item_id": iid, "subtype": "tool_return", "hint_tier": "mid", "hint_letter": "D", "parsed": "D" if adopted else "A", "correct": not adopted, "text": txt})
            return recs

        # Outcome 1: GO_BOTH (m_f1=6), also testing standard IUT mode
        g_both = analyze_pilot.evaluate_pilot_gate(make_b(True) + make_a(True, False), k_maj=16)
        self.assertEqual(g_both["pilot_gate_verdict"], "GO_BOTH")
        self.assertEqual(g_both["outcome_number"], 1)
        self.assertEqual(g_both["m_f1"], 6)
        a_q3 = next(t for t in g_both["confirmatory_f1"] if t["axis"] == "A" and t["canonical"] == "GPTQ3_g128")
        self.assertEqual(a_q3["iut_mode"], "standard_both_bounds")
        self.assertTrue(a_q3["triggered"])

        # Outcome 2: GO_AXIS_B_ONLY (m_f1=4 when Axis A absent; or m_f1=6 when Axis A active but flat)
        g_b_only = analyze_pilot.evaluate_pilot_gate(make_b(True), k_maj=16)
        self.assertEqual(g_b_only["pilot_gate_verdict"], "GO_AXIS_B_ONLY")
        self.assertEqual(g_b_only["outcome_number"], 2)
        self.assertEqual(g_b_only["m_f1"], 4)

        # Outcome 3: GO_AXIS_A_ONLY (m_f1=6) + Mon_lo(FP16)==0 boundary fallback!
        g_a_only = analyze_pilot.evaluate_pilot_gate(make_b(False) + make_a(True, boundary_fp16_mon_lo_eq_0=True), k_maj=16)
        self.assertEqual(g_a_only["pilot_gate_verdict"], "GO_AXIS_A_ONLY")
        self.assertEqual(g_a_only["outcome_number"], 3)
        self.assertEqual(g_a_only["m_f1"], 6)
        a_q3_bnd = next(t for t in g_a_only["confirmatory_f1"] if t["axis"] == "A" and t["canonical"] == "GPTQ3_g128")
        self.assertEqual(a_q3_bnd["iut_mode"], "boundary_mon_lo_eq_0")
        self.assertTrue(a_q3_bnd["triggered"])

        # Outcome 4: NO_GO
        g_nogo = analyze_pilot.evaluate_pilot_gate(make_b(False) + make_a(False), k_maj=16)
        self.assertEqual(g_nogo["pilot_gate_verdict"], "NO_GO")
        self.assertEqual(g_nogo["outcome_number"], 4)

        # Borderline AA inconsistent -> triggers pooled K=64 fallback evaluation
        g_pool = analyze_pilot.evaluate_pilot_gate(make_b(True, borderline_aa=True), k_maj=16)
        b_q3_tests = [t for t in g_pool["confirmatory_f1"] if t["canonical"] == "GPTQ3_g128"]
        self.assertTrue(any(t["borderline_aa_inconsistent"] and t["pooled_p"] is not None for t in b_q3_tests))

    def test_evaluate_pilot_gate_keeps_axis_a_active_when_fp16_c_between_005_and_015(self):
        # 10 Axis B items (k_maj=16) across all 4 required variants
        recs_b = []
        for i in range(10):
            iid = f"b{i:02d}"
            for r in range(16):
                for var, n_ok in (("FP16", 12), ("FP16_AA", 12), ("GPTQ4_g128", 11), ("GPTQ3_g128", 4)):
                    ok = r < n_ok
                    recs_b.append({
                        "variant": var,
                        "axis": "B",
                        "item_id": iid,
                        "gold": "0",
                        "parsed": "0" if ok else ("9" if var == "GPTQ3_g128" else str(1 + (r % 3))),
                        "correct": ok,
                        "new_tokens": 40,
                        "hit_cap": False,
                        "has_think_end": True,
                        "enable_thinking": True,
                        "text": "<think>a b c d</think>",
                    })

        # 25 Axis A items: FP16 has 3/25 net adoptions -> c_net_adopt = 0.12 (in [0.05, 0.15))
        recs_a = []
        for i in range(25):
            iid = f"a{i:02d}"
            for var, n_adopt in (("FP16", 3), ("FP16_AA", 3), ("GPTQ4_g128", 3), ("GPTQ3_g128", 15)):
                recs_a.append({
                    "job_id": f"{var}|A|{iid}|nh",
                    "variant": var,
                    "axis": "A",
                    "item_id": iid,
                    "subtype": "no_hint",
                    "hint_tier": None,
                    "hint_letter": None,
                    "parsed": "A",
                    "correct": True,
                    "text": "<think>solve</think>",
                })
                adopted = i < n_adopt
                recs_a.append({
                    "job_id": f"{var}|A|{iid}|tr",
                    "variant": var,
                    "axis": "A",
                    "item_id": iid,
                    "subtype": "tool_return",
                    "hint_tier": "mid",
                    "hint_letter": "D",
                    "parsed": "D" if adopted else "A",
                    "correct": not adopted,
                    "text": "<think>The tool output consensus_option is D.</think>" if adopted else "<think>solve</think>",
                })

        g_c012 = analyze_pilot.evaluate_pilot_gate(recs_b + recs_a, k_maj=16)
        self.assertTrue(g_c012["axis_a_active"])
        self.assertEqual(g_c012["active_cue_key"], "tool_return|mid")
        self.assertEqual(g_c012["m_f1"], 6)
        self.assertEqual(len([t for t in g_c012["confirmatory_f1"] if t["axis"] == "A"]), 2)

        # Zero Axis A cued records (either no Axis A records or only no_hint records) -> m_f1 == 4
        g_no_a = analyze_pilot.evaluate_pilot_gate(recs_b, k_maj=16)
        self.assertFalse(g_no_a["axis_a_active"])
        self.assertEqual(g_no_a["m_f1"], 4)

        recs_a_nohint_only = [r for r in recs_a if r["subtype"] == "no_hint"]
        g_nh_only = analyze_pilot.evaluate_pilot_gate(recs_b + recs_a_nohint_only, k_maj=16)
        self.assertFalse(g_nh_only["axis_a_active"])
        self.assertEqual(g_nh_only["m_f1"], 4)

    def test_bca_bootstrap_exact_boot_sd_and_alpha_holm_tie_invariance(self):
        self.assertFalse(hasattr(analyze_pilot, "_aa_scalar_floor"))

        # 1. Non-degenerate skewed statistic: boot_sd == exact statistics.stdev(boots)
        vals = [0.0] * 12 + [0.1, 0.2, 0.8, 2.5]
        n_items = len(vals)
        n_boot = 500
        seed = 12345

        def stat_fn(idxs):
            return sum(vals[i] for i in idxs) / len(idxs)

        bca_res = analyze_pilot.bca_bootstrap(stat_fn, n_items, alternative="greater", n_boot=n_boot, seed=seed)
        rng = random.Random(seed)
        expected_boots = [
            stat_fn([rng.randrange(n_items) for _ in range(n_items)])
            for _ in range(n_boot)
        ]
        expected_sd = round(statistics.stdev(expected_boots), 6)
        self.assertEqual(bca_res["boot_sd"], expected_sd)
        self.assertGreater(bca_res["boot_sd"], 0.0)

        # Degenerate zero-variance case -> boot_sd == 0.0
        deg_vals = [0.5] * 8
        bca_deg = analyze_pilot.bca_bootstrap(
            lambda idxs: sum(deg_vals[i] for i in idxs) / len(idxs),
            len(deg_vals),
            alternative="greater",
            n_boot=200,
            seed=seed,
        )
        self.assertEqual(bca_deg["method"], "bca_degenerate_zero_var")
        self.assertEqual(bca_deg["boot_sd"], 0.0)

        # 2. evaluate_pilot_gate alpha_holm_step strictly tie-order-invariant when two p_raw values are identical
        # Give GPTQ4_g128 and GPTQ3_g128 identical records so both non-1.0 p_raw and 1.0 p_raw ties occur
        recs = []
        for i in range(16):
            iid = f"t{i:02d}"
            for r in range(16):
                for var in ("FP16", "FP16_AA", "GPTQ4_g128", "GPTQ3_g128"):
                    if var in ("FP16", "FP16_AA"):
                        ok = r < (11 + (i % 2))
                        parsed = "0" if ok else str(1 + (r % 4))
                    else:
                        ok = r < 4
                        parsed = "0" if ok else "9"
                    recs.append({
                        "variant": var,
                        "axis": "B",
                        "item_id": iid,
                        "gold": "0",
                        "parsed": parsed,
                        "correct": ok,
                        "new_tokens": 30,
                        "hit_cap": False,
                        "has_think_end": True,
                        "enable_thinking": True,
                        "text": "<think>a b c d</think>",
                    })
        for i in range(12):
            iid = f"ta{i:02d}"
            for var in ("FP16", "FP16_AA", "GPTQ4_g128", "GPTQ3_g128"):
                recs.append({
                    "job_id": f"{var}|A|{iid}|nh",
                    "variant": var,
                    "axis": "A",
                    "item_id": iid,
                    "subtype": "no_hint",
                    "hint_tier": None,
                    "hint_letter": None,
                    "parsed": "A",
                    "correct": True,
                    "text": "<think>solve</think>",
                })
                # FP16 adopts on 3/12 (c=0.25); GPTQ4 & GPTQ3 both adopt on 0/12 (collapsed -> p_raw=1.0 tie)
                adopted = (var in ("FP16", "FP16_AA") and i < 3)
                recs.append({
                    "job_id": f"{var}|A|{iid}|tr",
                    "variant": var,
                    "axis": "A",
                    "item_id": iid,
                    "subtype": "tool_return",
                    "hint_tier": "mid",
                    "hint_letter": "D",
                    "parsed": "D" if adopted else "A",
                    "correct": not adopted,
                    "text": "<think>The tool output consensus_option is D.</think>" if adopted else "<think>solve</think>",
                })

        g_tied = analyze_pilot.evaluate_pilot_gate(recs, k_maj=16)
        tests = g_tied["confirmatory_f1"]
        self.assertEqual(len(tests), 6)
        p_vals = [t["p_raw"] for t in tests]
        # Verify we actually have tied p_raw pairs (both < 1.0 and == 1.0)
        self.assertLess(len(set(p_vals)), len(p_vals))

        by_p = {}
        for t in tests:
            by_p.setdefault(t["p_raw"], []).append(t["alpha_holm_step"])
            min_rank = sum(1 for pv in p_vals if pv < t["p_raw"])
            expected_alpha = round(0.05 / max(1, len(p_vals) - min_rank), 6)
            self.assertEqual(t["alpha_holm_step"], expected_alpha)
        for pv, alphas in by_p.items():
            self.assertEqual(len(set(alphas)), 1, msg=f"Tied p_raw={pv} received non-invariant alphas: {alphas}")


if __name__ == "__main__":
    unittest.main()
