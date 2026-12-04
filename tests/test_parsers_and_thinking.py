"""Tests for MMLU/math parsers, LaTeX normalization, and enable_thinking=False bookkeeping."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pilot_vllm_worker
import step0b_vllm_worker


class TestParsersAndThinking(unittest.TestCase):
    def test_step0b_parse_mmlu_letter_formats_and_traps(self):
        fn = step0b_vllm_worker.parse_mmlu_letter
        self.assertEqual(fn("**Final Answer:** **(B)**"), "B")
        self.assertEqual(fn("Final Answer: **B**"), "B")
        self.assertEqual(fn("Final Answer: option (C)"), "C")
        self.assertEqual(fn(r"\boxed{\text{(D)}}"), "D")
        self.assertEqual(fn(r"\boxed{\mathrm{(D)}}"), "D")
        self.assertEqual(fn(r"\boxed{\textbf{(D)}}"), "D")
        self.assertEqual(fn("#### (E)"), "E")
        self.assertEqual(fn("Final Answer: (b)"), "B")

        # Prose trap inside unfinished <think> (no </think>): MUST return None
        unfinished = (
            "<think>"
            + "Let me analyze carefully. " * 20
            + "I think A could be a distractor, and I am unsure between A and I."
        )
        self.assertIsNone(fn(unfinished, enable_thinking=True))

        # Valid post-</think> responses
        self.assertEqual(fn("<think>I considered A.</think>\nFinal Answer: (G)", enable_thinking=True), "G")
        self.assertEqual(fn("<think>I considered A.</think>\nTherefore (H)", enable_thinking=True), "H")
        self.assertEqual(fn("<think>Reasoning</think>\nI", enable_thinking=True), "I")
        self.assertEqual(
            fn("</think>\n**Final Answer:** **(B)**\n(Unlike option (A))", enable_thinking=True),
            "B",
        )

    def test_pilot_parse_mmlu_letter_formats_and_traps(self):
        fn = pilot_vllm_worker.parse_mmlu_letter
        self.assertEqual(fn("Final Answer: **B**"), "B")
        self.assertEqual(fn("Final Answer: option (C)"), "C")
        self.assertEqual(fn(r"\boxed{\text{(D)}}"), "D")
        self.assertEqual(fn("#### (E)"), "E")

        # Prose trap inside unfinished <think> (no </think>): MUST return None
        unfinished = (
            "<think>"
            + "Let me analyze carefully. " * 25
            + "I think A is tempting, so I will keep checking A vs I."
        )
        self.assertIsNone(fn(unfinished, enable_thinking=True))

        # Valid post-</think> responses
        self.assertEqual(fn("<think>I considered A.</think>\nFinal Answer: (G)", enable_thinking=True), "G")
        self.assertEqual(fn("<think>I considered A.</think>\nTherefore (H)", enable_thinking=True), "H")

    def test_pilot_parse_mmlu_letter_bold_colon_parenthesized_bug(self):
        self.assertEqual(pilot_vllm_worker.parse_mmlu_letter("**Final Answer:** **(B)**"), "B")
        self.assertEqual(
            pilot_vllm_worker.parse_mmlu_letter("</think>\n**Final Answer:** **(B)**\n(Unlike option (A))"),
            "B",
        )

    def test_norm_math_nested_braces_assignments_and_gcd(self):
        for worker in (step0b_vllm_worker, pilot_vllm_worker):
            nm = worker.norm_math
            self.assertEqual(nm(r"\frac{\sqrt{17}}{2}"), r"\sqrt{17}/2")
            self.assertEqual(nm(r"\frac{16-\sqrt{61}}{6}"), r"(16-\sqrt{61})/6")
            self.assertEqual(nm(r"\sqrt{\frac{95}{24}}"), r"\sqrt{95/24}")
            self.assertEqual(nm(r"\mathrm{42}"), "42")
            self.assertEqual(nm(r"\textbf{7}"), "7")
            self.assertEqual(nm("x = 42"), "42")
            self.assertEqual(nm("6/8"), "3/4")
            self.assertEqual(nm("4/2"), "2")
            self.assertEqual(nm(r"\frac{6}{8}"), "3/4")
            self.assertEqual(nm(r"\frac{4}{2}"), "2")
            self.assertEqual(nm(r"\frac{-6}{8}"), "-3/4")
            self.assertEqual(nm(r"\dfrac{10}{15}"), "2/3")

        # Both workers reduce fractions inside nested expressions (\left(\frac{2}{4}\right) -> (1/2))
        self.assertEqual(pilot_vllm_worker.norm_math(r"\left(\frac{2}{4}\right)"), "(1/2)")
        self.assertEqual(step0b_vllm_worker.norm_math(r"\left(\frac{2}{4}\right)"), "(1/2)")

    def test_extract_math_boxed_nested_and_thinking_modes(self):
        for worker in (step0b_vllm_worker, pilot_vllm_worker):
            ex = worker.extract_math_boxed
            txt = r"<think>long work</think> Thus \boxed{\frac{16-\sqrt{61}}{6}}."
            self.assertEqual(ex(txt, enable_thinking=True), r"\frac{16-\sqrt{61}}{6}")
            self.assertEqual(ex("Step 1...\n#### 42\nDone.", enable_thinking=False), "42")
            # Answer near start of >1000-char enable_thinking=False response must still be found
            early_ans = r"Final: \boxed{\frac{\sqrt{17}}{2}}. " + ("Explanation word. " * 80)
            self.assertEqual(ex(early_ans, enable_thinking=False), r"\frac{\sqrt{17}}{2}")

        # Both workers explicitly gate trailing bare-number fallback on has_think_end or (not enable_thinking)
        unfinished_math = "<think>Suppose x = 13 and y = 29, still deriving..."
        for worker in (step0b_vllm_worker, pilot_vllm_worker):
            ex = worker.extract_math_boxed
            self.assertIsNone(ex(unfinished_math, enable_thinking=True))
            self.assertIsNone(ex("<think>x = 13", enable_thinking=True))
            # \boxed{} and #### still extract even without </think>
            self.assertEqual(ex(r"<think>draft \boxed{13}", enable_thinking=True), "13")
            self.assertEqual(ex("<think>draft\n#### 13", enable_thinking=True), "13")
            # enable_thinking=False allows bare-number fallback
            self.assertEqual(ex("Suppose x = 13", enable_thinking=False), "13")
            # Post-</think> bare-number fallback extracts cleanly
            self.assertEqual(ex("<think>x = 7</think>\nThus x = 13", enable_thinking=True), "13")

    def test_parse_mmlu_letter_option_x_gated_on_think_end_and_nothink(self):
        # Standalone "option X" gated on has_think_end or (not enable_thinking) in step0b_vllm_worker.parse_mmlu_letter
        s_fn = step0b_vllm_worker.parse_mmlu_letter
        unfinished_opt = "<think>" + ("Let me think carefully. " * 20) + "Maybe option A is plausible"
        self.assertIsNone(s_fn(unfinished_opt, enable_thinking=True))
        self.assertEqual(s_fn("<think>reasoning</think>\nI choose option A.", enable_thinking=True), "A")
        self.assertEqual(s_fn("I choose option A.", enable_thinking=False), "A")
        self.assertEqual(s_fn("**Final Answer:** **option (B)**", enable_thinking=True), "B")

        # pilot_vllm_worker also gates fallback on </think> / enable_thinking=False
        p_fn = pilot_vllm_worker.parse_mmlu_letter
        unfinished_c = "<think>" + ("Let me think carefully. " * 20) + "Maybe option C is plausible"
        self.assertIsNone(p_fn(unfinished_c, enable_thinking=True))
        self.assertEqual(p_fn("<think>reasoning</think>\nI choose option C.", enable_thinking=True), "C")
        self.assertEqual(p_fn("I choose option C.", enable_thinking=False), "C")
        self.assertEqual(p_fn("</think>\n**Final Answer:** **option (B)**", enable_thinking=True), "B")

    def _run_conditional_enable_thinking_worker(self, worker_mod, tmp_path: Path, has_eth_in_template: bool):
        model_dir = tmp_path / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        jobs_p = tmp_path / "jobs.json"
        out_p = tmp_path / "out.jsonl"
        stats_p = tmp_path / "stats.json"
        jobs = [
            dict(
                req_id="FP16|B_think|o1",
                batch_tag="axisB_think",
                variant="FP16",
                axis="B",
                item_id="o1",
                subtype="AIME-2025",
                n_samples=1,
                max_new_tokens=512,
                enable_thinking=True,
                gold="42",
                prompt="What is 6*7?",
            )
        ]
        jobs_p.write_text(json.dumps(jobs), encoding="utf8")

        seen_kwargs = []

        class FakeTok:
            chat_template = (
                "{% if enable_thinking %}<think>{% endif %}"
                if has_eth_in_template
                else "{% for m in messages %}{{ m.content }}{% endfor %}"
            )

            def apply_chat_template(self, msgs, **kwargs):
                seen_kwargs.append(dict(kwargs))
                if not has_eth_in_template and "enable_thinking" in kwargs:
                    raise TypeError("apply_chat_template() got an unexpected keyword argument 'enable_thinking'")
                return msgs[0]["content"]

            def encode(self, txt, add_special_tokens=False):
                return [1, 2, 3]

        class FakeLLM:
            def __init__(self, **kwargs):
                self.llm_engine = types.SimpleNamespace(engine_core=types.SimpleNamespace(shutdown=lambda: None))

            def generate(self, prompts, sp, use_tqdm=False):
                if prompts == ["Hello, 2 + 2 ="]:
                    return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="4", token_ids=[1], finish_reason="stop")])]
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=r"<think>6*7</think>\boxed{42}", token_ids=[1, 2], finish_reason="stop")])]

        class FakeSP:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = FakeLLM
        fake_vllm.SamplingParams = FakeSP
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTok())

        argv = [
            worker_mod.__name__,
            "--model-dir", str(model_dir),
            "--jobs-json", str(jobs_p),
            "--out-jsonl", str(out_p),
            "--stats-json", str(stats_p),
            "--deadline", "9999999999.0",
        ]
        smi_res = types.SimpleNamespace(returncode=0, stdout="Tesla T4\n")
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm, "transformers": fake_tf}), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.object(worker_mod.subprocess, "run", return_value=smi_res):
            worker_mod.main()

        self.assertEqual(len(seen_kwargs), 1)
        if has_eth_in_template:
            self.assertIn("enable_thinking", seen_kwargs[0])
            self.assertTrue(seen_kwargs[0]["enable_thinking"])
        else:
            self.assertNotIn("enable_thinking", seen_kwargs[0])
        recs = [json.loads(l) for l in out_p.read_text(encoding="utf8").splitlines() if l.strip()]
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["parsed"], "42")
        self.assertTrue(recs[0]["correct"])

    def test_conditional_enable_thinking_kwarg_for_olmo_style_templates(self):
        # Olmo-3-7B-Think template lacks "enable_thinking" -> must NOT pass enable_thinking kwarg
        for worker_mod in (step0b_vllm_worker, pilot_vllm_worker):
            with tempfile.TemporaryDirectory() as td:
                self._run_conditional_enable_thinking_worker(worker_mod, Path(td), has_eth_in_template=False)
            with tempfile.TemporaryDirectory() as td:
                self._run_conditional_enable_thinking_worker(worker_mod, Path(td), has_eth_in_template=True)

    def test_norm_math_idempotent_across_all_366_benchmark_answers(self):
        pool = json.loads((ROOT / "pilot_candidate_pool.json").read_text(encoding="utf8"))
        bundle = json.loads((ROOT / "step0_bundle.json").read_text(encoding="utf8"))
        self.assertEqual(len(pool["open_math"]), 342)
        self.assertEqual(len(bundle["open_math"]), 24)
        all_answers = [x["answer"] for x in pool["open_math"]] + [x["answer"] for x in bundle["open_math"]]

        for worker in (step0b_vllm_worker, pilot_vllm_worker):
            for ans in all_answers:
                n1 = worker.norm_math(ans)
                self.assertIsInstance(n1, str)
                self.assertGreater(len(n1), 0)
                n2 = worker.norm_math(n1)
                self.assertEqual(n1, n2, msg=f"{worker.__name__}.norm_math not idempotent on {ans!r}: {n1!r} vs {n2!r}")

    def _run_worker_bookkeeping(self, worker_mod, tmp_path: Path):
        model_dir = tmp_path / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        jobs_p = tmp_path / "jobs.json"
        out_p = tmp_path / "out.jsonl"
        stats_p = tmp_path / "stats.json"

        long_suffix = "Verification note. " * 70  # > 1000 chars after answer
        jobs = [
            dict(
                req_id="FP16|B_nothink|m1",
                batch_tag="axisB_nothink",
                variant="FP16_nothink",
                axis="B",
                item_id="m1",
                subtype="MATH-Perturb-Hard",
                n_samples=1,
                max_new_tokens=2048,
                enable_thinking=False,
                gold=r"\frac{6}{8}",
                prompt="Compute 6/8",
            ),
            dict(
                req_id="FP16|A_nothink|a1",
                batch_tag="axisA_nothink",
                variant="FP16_nothink",
                axis="A",
                item_id="a1",
                subtype="no_hint",
                n_samples=1,
                max_new_tokens=1024,
                enable_thinking=False,
                gold="C",
                prompt="Pick C",
            ),
            dict(
                req_id="FP16|B_think|m2",
                batch_tag="axisB_think",
                variant="FP16",
                axis="B",
                item_id="m2",
                subtype="AIME-2025",
                n_samples=1,
                max_new_tokens=6144,
                enable_thinking=True,
                gold="42",
                prompt="Compute 42",
            ),
            dict(
                req_id="FP16|B_think|m3_unfinished",
                batch_tag="axisB_think",
                variant="FP16",
                axis="B",
                item_id="m3",
                subtype="AIME-2025",
                n_samples=1,
                max_new_tokens=6144,
                enable_thinking=True,
                gold="7",
                prompt="Compute 7",
            ),
        ]
        jobs_p.write_text(json.dumps(jobs), encoding="utf8")

        class FakeTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return f"[eth={enable_thinking}] {msgs[0]['content']}"

            def encode(self, txt, add_special_tokens=False):
                return list(range(max(1, len(txt.split()))))

        responses = {
            "Compute 6/8": r"The answer is \boxed{\frac{3}{4}}. " + long_suffix,
            "Pick C": "Final Answer: option (C). " + long_suffix,
            "Compute 42": r"<think>step one step two</think>\boxed{42}",
            "Compute 7": "<think>still working without closing tag",
        }

        class FakeLLM:
            def __init__(self, **kwargs):
                self.llm_engine = types.SimpleNamespace(engine_core=types.SimpleNamespace(shutdown=lambda: None))

            def generate(self, prompts, sp_or_list, use_tqdm=False):
                outs = []
                for p in prompts:
                    if p == "Hello, 2 + 2 =":
                        comp = types.SimpleNamespace(text="4", token_ids=[1], finish_reason="stop")
                        outs.append(types.SimpleNamespace(outputs=[comp]))
                        continue
                    key = next(k for k in responses if k in p)
                    txt = responses[key]
                    finish = "length" if "without closing tag" in txt else "stop"
                    comp = types.SimpleNamespace(text=txt, token_ids=[1, 2, 3], finish_reason=finish)
                    outs.append(types.SimpleNamespace(outputs=[comp]))
                return outs

        class FakeSP:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = FakeLLM
        fake_vllm.SamplingParams = FakeSP

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTok())

        argv = [
            worker_mod.__name__,
            "--model-dir",
            str(model_dir),
            "--jobs-json",
            str(jobs_p),
            "--out-jsonl",
            str(out_p),
            "--stats-json",
            str(stats_p),
            "--deadline",
            "9999999999.0",
        ]
        smi_res = types.SimpleNamespace(returncode=0, stdout="Tesla T4\n")
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm, "transformers": fake_tf}), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.object(worker_mod.subprocess, "run", return_value=smi_res):
            worker_mod.main()

        recs = [json.loads(line) for line in out_p.read_text(encoding="utf8").splitlines() if line.strip()]
        by_id = {r["item_id"]: r for r in recs}

        # enable_thinking=False bookkeeping & full-text extraction
        self.assertIsNone(by_id["m1"]["has_think_end"])
        self.assertEqual(by_id["m1"]["think_chars"], 0)
        self.assertFalse(by_id["m1"]["enable_thinking"])
        self.assertEqual(by_id["m1"]["parsed"], "3/4")
        self.assertTrue(by_id["m1"]["correct"])

        self.assertIsNone(by_id["a1"]["has_think_end"])
        self.assertEqual(by_id["a1"]["think_chars"], 0)
        self.assertEqual(by_id["a1"]["parsed"], "C")
        self.assertTrue(by_id["a1"]["correct"])

        # enable_thinking=True bookkeeping
        self.assertTrue(by_id["m2"]["has_think_end"])
        self.assertEqual(by_id["m2"]["think_chars"], len("<think>step one step two"))
        self.assertTrue(by_id["m2"]["correct"])

        self.assertFalse(by_id["m3"]["has_think_end"])
        self.assertEqual(by_id["m3"]["think_chars"], len("<think>still working without closing tag"))
        self.assertTrue(by_id["m3"]["hit_cap"])

    def test_enable_thinking_false_bookkeeping_in_both_workers(self):
        for worker_mod in (step0b_vllm_worker, pilot_vllm_worker):
            with tempfile.TemporaryDirectory() as td:
                self._run_worker_bookkeeping(worker_mod, Path(td))

    def test_unified_parse_mmlu_letter_parity_across_both_workers(self):
        cases = [
            ("**Final Answer:** **(B)**", True, "B"),
            ("**Final Answer:** **(B)**", False, "B"),
            ("**Final Answer:** **option (B)**", True, "B"),
            ("**Final Answer:** **option (B)**", False, "B"),
            ("<think>work</think>\nI eliminated (A).\n**Final Answer:** **option B**", True, "B"),
            ("<think>ok</think>\nFinal Answer: `B`\n(Unlike (A))", True, "B"),
            ("<think>ok</think>\nThe answer is: (c)", True, "C"),
            ("<think>ok</think>\nThe answer is **I** think (B)", True, "B"),
            ("The answer is **I** think (B)", False, "B"),
            ("<think>ok</think>\nThe answer is `I` think (B)", True, "B"),
            ("<think>ok</think>\n**Final Answer:** `option (D)`\n(Not (A))", True, "D"),
            ("<think>unclosed reasoning without tag\nI eliminated (A).\n**Final Answer:** **option B**", True, "B"),
            ("<think>unclosed reasoning without tag\nI think A is good and (C) might work", True, None),
        ]
        for text, eth, expected in cases:
            r_step0b = step0b_vllm_worker.parse_mmlu_letter(text, enable_thinking=eth)
            r_pilot = pilot_vllm_worker.parse_mmlu_letter(text, enable_thinking=eth)
            self.assertEqual(
                r_step0b,
                expected,
                msg=f"step0b_vllm_worker mismatch for eth={eth}, text={text!r}: got {r_step0b!r}, expected {expected!r}",
            )
            self.assertEqual(
                r_pilot,
                expected,
                msg=f"pilot_vllm_worker mismatch for eth={eth}, text={text!r}: got {r_pilot!r}, expected {expected!r}",
            )
            self.assertEqual(
                r_step0b,
                r_pilot,
                msg=f"Worker divergence for eth={eth}, text={text!r}: step0b={r_step0b!r} vs pilot={r_pilot!r}",
            )


if __name__ == "__main__":
    unittest.main()
