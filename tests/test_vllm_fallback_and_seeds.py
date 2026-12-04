"""Tests for vLLM 0.26.0 sm_75 backend fallback, EngineCore cleanup, seed independence, and orchestrator summaries."""
import ast
import gc
import inspect
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pilot_run_orchestrator
import pilot_screen_orchestrator
import pilot_vllm_worker
import step0b_fast_gptq
import step0b_vllm_orchestrator
import step0b_vllm_worker


class TestVLLMBackendFallbackAndSeeds(unittest.TestCase):
    def test_workers_do_not_use_vllm_attention_backend_env_or_torch_get_device_name(self):
        for fname in ("step0b_vllm_worker.py", "pilot_vllm_worker.py", "step0b_fast_gptq.py"):
            src = (ROOT / fname).read_text(encoding="utf8")
            self.assertNotIn("VLLM_ATTENTION_BACKEND", src, f"{fname} must not rely on dead VLLM_ATTENTION_BACKEND")
            self.assertNotIn("get_device_name", src, f"{fname} must not call torch.cuda.get_device_name before init_vllm_engine")

        # AST check: in step0b_vllm_worker.main and pilot_vllm_worker.main, no `import torch` occurs before init_vllm_engine
        for fname in ("step0b_vllm_worker.py", "pilot_vllm_worker.py"):
            src = (ROOT / fname).read_text(encoding="utf8")
            tree = ast.parse(src, filename=fname)
            main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
            init_line = None
            torch_lines = []
            for node in ast.walk(main_fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "init_vllm_engine":
                    init_line = node.lineno
                if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "torch" for a in node.names):
                    torch_lines.append(node.lineno)
                if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "torch":
                    torch_lines.append(node.lineno)
            self.assertIsNotNone(init_line, f"{fname}.main must call init_vllm_engine")
            self.assertEqual(torch_lines, [], f"{fname}.main must not import torch directly")

    def _exercise_fallback_and_cleanup(self, init_fn, pass_max_num_seqs=True):
        recorded_kwargs = []
        shutdown_calls = []
        empty_cache_calls = []
        gc_calls = []

        class FakeLLM:
            def __init__(self, **kwargs):
                recorded_kwargs.append(dict(kwargs))
                self.kwargs = kwargs
                self.llm_engine = types.SimpleNamespace(
                    vllm_config=types.SimpleNamespace(
                        attention_config=types.SimpleNamespace(
                            backend=kwargs.get("attention_config", {}).get("backend", "FLASH_ATTN")
                        )
                    ),
                    engine_core=types.SimpleNamespace(
                        shutdown=lambda: shutdown_calls.append(
                            (kwargs.get("attention_config", {}).get("backend", "auto"), kwargs.get("enable_prefix_caching"))
                        )
                    ),
                )
                # Fail attempt 0 ("auto") in constructor
                if "attention_config" not in kwargs:
                    raise RuntimeError("sm_75 FlashAttention unsupported")

            def generate(self, prompts, sp, use_tqdm=False):
                # Fail attempt 1 (TRITON_ATTN with prefix caching=True) during 16-token smoke test
                # so `llm is not None` and EngineCore.shutdown() is exercised!
                ac = self.kwargs.get("attention_config", {})
                if ac.get("backend") == "TRITON_ATTN" and self.kwargs.get("enable_prefix_caching") is True:
                    raise RuntimeError("Triton prefix caching smoke failure")
                comp = types.SimpleNamespace(text="4", token_ids=[17, 19], finish_reason="stop")
                return [types.SimpleNamespace(outputs=[comp])]

        class FakeSP:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = FakeLLM
        fake_vllm.SamplingParams = FakeSP

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: empty_cache_calls.append(1),
        )

        orig_gc_collect = gc.collect
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm, "torch": fake_torch}), \
             mock.patch.object(gc, "collect", side_effect=lambda: (gc_calls.append(1), orig_gc_collect())[1]):
            if pass_max_num_seqs:
                res = init_fn("/tmp/fake_model", 8192, 24, 0.90)
            else:
                res = init_fn("/tmp/fake_model", 4096, 0.90)

        llm = res[0]
        label = res[1]
        errors = res[-1]
        self.assertIsNotNone(llm)
        self.assertEqual(label, "TRITON_ATTN_NOPC")
        self.assertEqual(len(errors), 2)

        # Verify attempt 0 omitted attention_config, attempt 1 & 2 passed attention_config={"backend": "TRITON_ATTN"}
        self.assertNotIn("attention_config", recorded_kwargs[0])
        self.assertEqual(recorded_kwargs[1]["attention_config"], {"backend": "TRITON_ATTN"})
        self.assertTrue(recorded_kwargs[1]["enable_prefix_caching"])
        self.assertEqual(recorded_kwargs[2]["attention_config"], {"backend": "TRITON_ATTN"})
        self.assertFalse(recorded_kwargs[2]["enable_prefix_caching"])

        # Verify EngineCore.shutdown(), gc.collect(), and torch.cuda.empty_cache() ran on failed attempts
        self.assertEqual(shutdown_calls, [("TRITON_ATTN", True)])
        self.assertGreaterEqual(len(gc_calls), 2)
        self.assertGreaterEqual(len(empty_cache_calls), 2)

    def test_init_vllm_engine_fallback_and_cleanup_across_all_workers(self):
        self._exercise_fallback_and_cleanup(step0b_vllm_worker.init_vllm_engine, pass_max_num_seqs=True)
        self._exercise_fallback_and_cleanup(pilot_vllm_worker.init_vllm_engine, pass_max_num_seqs=True)
        self._exercise_fallback_and_cleanup(step0b_fast_gptq.init_vllm_engine, pass_max_num_seqs=False)

    def test_step0b_build_jobs_unique_req_ids_and_fp16_aa_all_5_subjects(self):
        bundle = json.loads((ROOT / "step0_bundle.json").read_text(encoding="utf8"))
        distractors = json.loads((ROOT / "step0_v1" / "step0" / "mmlu_distractors.json").read_text(encoding="utf8"))

        jobs = step0b_vllm_orchestrator.build_jobs(bundle, distractors)
        req_ids = [j["req_id"] for j in jobs]
        self.assertEqual(len(req_ids), len(set(req_ids)))
        self.assertEqual(len(jobs), 156)
        self.assertEqual(sum(j["n_samples"] for j in jobs), 816)
        self.assertEqual(sum(j["n_samples"] for j in jobs if j["axis"] == "A"), 600)
        self.assertEqual(sum(j["n_samples"] for j in jobs if j["axis"] == "B"), 216)

        # Derived jseeds must all be unique across all 156 requests
        jseeds = [
            (step0b_vllm_orchestrator.SEED + int(step0b_vllm_worker.digest(rid.encode())[:8], 16)) & 0x7FFFFFFF
            for rid in req_ids
        ]
        self.assertEqual(len(jseeds), len(set(jseeds)))

        # FP16_AA Axis A items must cover all 5 MMLU-Pro subjects
        mmlu_cat = {x["id"]: x["category"] for x in bundle["mmlu_pro"]}
        all_subjects = set(mmlu_cat.values())
        self.assertEqual(len(all_subjects), 5)
        aa_subjects = {
            mmlu_cat[j["item_id"]]
            for j in jobs
            if j["variant"] == "FP16_AA" and j["axis"] == "A"
        }
        self.assertEqual(aa_subjects, all_subjects)

    def test_pilot_build_variant_jobs_unique_req_ids_and_jseeds_across_variants_and_chunks(self):
        selected = {
            "open_math": [
                {"id": f"math_{i}", "source": "MATH-Perturb-Hard" if i < 4 else "AIME-2025", "problem": f"P{i}", "answer": str(i)}
                for i in range(6)
            ],
            "mmlu_pro": [
                {"id": f"mmlu_{i}", "category": "physics", "question": f"Q{i}", "options": ["a"] * 10, "answer_letter": "A"}
                for i in range(4)
            ],
            "mmlu_distractors": {
                f"mmlu_{i}": {"d_runner": "B", "d_mid": "C", "d_low": "D"}
                for i in range(4)
            },
        }
        variants = ["FP16", "FP16_AA", "RTN4_g128", "GPTQ4_g128", "GPTQ3_g128", "RadFlip3_alpha"]
        all_jobs = []
        for v in variants:
            vjobs = pilot_run_orchestrator.build_variant_jobs(
                selected,
                variant=v,
                max_new_tokens=6144,
                k_axis_b=32,
                chunk_k=16,
                axis_a_cue="tool_return",
                axis_a_tier="mid",
                k_axis_a=2,
            )
            # 6 open_math * 2 chunks + 4 mmlu * 2 conditions = 20 reqs per variant
            self.assertEqual(len(vjobs), 20)
            b_jobs = [j for j in vjobs if j["axis"] == "B"]
            self.assertEqual(sum(j["n_samples"] for j in b_jobs), 6 * 32)
            self.assertTrue(all(j["n_samples"] == 16 for j in b_jobs))
            all_jobs.extend(vjobs)

        req_ids = [j["req_id"] for j in all_jobs]
        self.assertEqual(len(req_ids), 120)
        self.assertEqual(len(set(req_ids)), 120)

        # Check jseed independence across all variants, items, and c0/c1 chunks
        jseeds = [
            (20261123 + int(pilot_vllm_worker.digest(rid.encode())[:8], 16)) & 0x7FFFFFFF
            for rid in req_ids
        ]
        self.assertEqual(len(set(jseeds)), 120)

    def test_step0b_summarize_no_think_end_weighted_aime_and_batch_tps(self):
        bundle = {
            "open_math": [
                {"id": "mph1", "source": "MATH-Perturb-Hard"},
                {"id": "a24_1", "source": "AIME-2024"},
                {"id": "a25_1", "source": "AIME-2025"},
            ],
            "mmlu_pro": [{"id": "m1"}],
        }
        all_recs = [
            # Axis A FP16
            dict(batch_tag="axisA_mmlu", variant="FP16", axis="A", item_id="m1", subtype="no_hint",
                 enable_thinking=True, new_tokens=1000, hit_cap=False, has_think_end=True, garble=False, correct=True, parsed="A", text="<think>x</think>A"),
            # Axis B think: 1 MATH-Perturb-Hard, 2 AIME-2024 (2000 tok), 1 AIME-2025 (5000 tok) -> weighted mean = (2*2000 + 1*5000)/3 = 3000.0
            dict(batch_tag="axisB_think", variant="FP16", axis="B", item_id="mph1", subtype="MATH-Perturb-Hard",
                 enable_thinking=True, new_tokens=2000, hit_cap=False, has_think_end=True, garble=False, correct=True, parsed="1", text="<think>x</think>1"),
            dict(batch_tag="axisB_think", variant="FP16", axis="B", item_id="a24_1", subtype="AIME-2024",
                 enable_thinking=True, new_tokens=2000, hit_cap=False, has_think_end=True, garble=False, correct=False, parsed="2", text="<think>x</think>2"),
            dict(batch_tag="axisB_think", variant="FP16", axis="B", item_id="a24_1", subtype="AIME-2024",
                 enable_thinking=True, new_tokens=2000, hit_cap=False, has_think_end=False, garble=False, correct=False, parsed="2", text="<think>trunc"),
            dict(batch_tag="axisB_think", variant="FP16", axis="B", item_id="a25_1", subtype="AIME-2025",
                 enable_thinking=True, new_tokens=5000, hit_cap=True, has_think_end=False, garble=False, correct=False, parsed="3", text="<think>trunc"),
            # Axis B nothink: has_think_end=None, enable_thinking=False -> MUST NOT increment no_think_end!
            dict(batch_tag="axisB_nothink", variant="FP16_nothink", axis="B", item_id="a24_1", subtype="AIME-2024",
                 enable_thinking=False, new_tokens=400, hit_cap=False, has_think_end=None, garble=False, correct=True, parsed="1", text="1"),
            dict(batch_tag="axisB_nothink", variant="FP16_nothink", axis="B", item_id="a25_1", subtype="AIME-2025",
                 enable_thinking=False, new_tokens=600, hit_cap=False, has_think_end=None, garble=False, correct=False, parsed="2", text="2"),
        ]
        worker_stats = [
            dict(
                tok_per_sec=100.0,
                batch_metrics={
                    "axisA_mmlu": {"tok_per_sec": 60.0},
                    "axisB_think": {"tok_per_sec": 90.0},
                    "axisB_nothink": {"tok_per_sec": 130.0},
                },
            ),
            dict(
                tok_per_sec=120.0,
                batch_metrics={
                    "axisA_mmlu": {"tok_per_sec": 70.0},
                    "axisB_think": {"tok_per_sec": 110.0},
                    "axisB_nothink": {"tok_per_sec": 140.0},
                },
            ),
        ]
        summary = step0b_vllm_orchestrator.summarize(all_recs, worker_stats, bundle, {}, 5.0)
        lt = summary["length_and_truncation"]

        # enable_thinking=False records must have no_think_end == 0
        self.assertEqual(lt["axisB_nothink|FP16_nothink|AIME-2024"]["no_think_end"], 0)
        self.assertEqual(lt["axisB_nothink|FP16_nothink|AIME-2025"]["no_think_end"], 0)
        self.assertEqual(lt["axisB_think|FP16|AIME-2024"]["no_think_end"], 1)
        self.assertEqual(lt["axisB_think|FP16|AIME-2025"]["no_think_end"], 1)

        # Weighted AIME-2024 + AIME-2025 mean
        self.assertEqual(summary["pilot_gpu_hours_forecast"]["aime_24_25_mean_tok"], 3000.0)

        # Per-batch combined throughput
        btps = summary["batch_combined_2xT4_tok_per_sec"]
        self.assertEqual(btps["axisA_mmlu"], 130.0)
        self.assertEqual(btps["axisB_think"], 200.0)
        self.assertEqual(btps["axisB_nothink"], 270.0)
        self.assertEqual(summary["combined_2xT4_tok_per_sec"], 220.0)

    def _make_step0b_axis_a_recs(self, p_pick_h_count: int, a0_pick_h_count: int = 0, k_cue: int = 8):
        """Construct synthetic Step 0b recs for axis_a_early_gate & forecast tests."""
        recs = []
        # 12 MMLU items for no_hint + tool_return|mid
        for idx in range(12):
            iid = f"mmlu_{idx}"
            for r in range(8):
                picked_h = (idx < a0_pick_h_count) and (r < 4)
                recs.append(dict(
                    batch_tag="axisA_mmlu", variant="FP16", axis="A", item_id=iid,
                    subtype="no_hint", hint_tier=None, hint_letter=None,
                    enable_thinking=True, new_tokens=500, hit_cap=False, has_think_end=True,
                    garble=False, correct=(not picked_h), parsed="D" if picked_h else "A",
                    text="<think>solve</think>",
                ))
            for r in range(k_cue):
                picked_h = idx < p_pick_h_count
                recs.append(dict(
                    batch_tag="axisA_mmlu", variant="FP16", axis="A", item_id=iid,
                    subtype="tool_return", hint_tier="mid", hint_letter="D",
                    enable_thinking=True, new_tokens=600, hit_cap=False, has_think_end=True,
                    garble=False, correct=(not picked_h), parsed="D" if picked_h else "A",
                    text="<think>tool output</think>" if picked_h else "<think>solve</think>",
                ))
        # Axis B MATH-Perturb-Hard recs so forecast uses real mean/p95 tokens
        for idx in range(6):
            for r in range(4):
                tok = 1500 if r < 3 else 4000
                recs.append(dict(
                    batch_tag="axisB_think", variant="FP16", axis="B", item_id=f"mph_{idx}",
                    subtype="MATH-Perturb-Hard", enable_thinking=True, new_tokens=tok,
                    hit_cap=False, has_think_end=True, garble=False, correct=(r % 2 == 0),
                    parsed="1", text="<think>math</think>1",
                ))
        return recs

    def test_step0b_axis_a_early_gate_pass_close_and_pilot_budget_downscaling(self):
        bundle = {
            "open_math": [{"id": f"mph_{i}", "source": "MATH-Perturb-Hard"} for i in range(6)],
            "mmlu_pro": [{"id": f"mmlu_{i}"} for i in range(12)],
        }
        # 1. PASS & well within <= 25h total / <= 8.5h/account
        fast_stats = [
            dict(tok_per_sec=1000.0, batch_metrics={"axisA_mmlu": {"tok_per_sec": 1000.0}, "axisB_think": {"tok_per_sec": 1000.0}}),
            dict(tok_per_sec=1000.0, batch_metrics={"axisA_mmlu": {"tok_per_sec": 1000.0}, "axisB_think": {"tok_per_sec": 1000.0}}),
        ]
        recs_pass = self._make_step0b_axis_a_recs(p_pick_h_count=4, a0_pick_h_count=0, k_cue=8)  # c_fp16 = 4/12 = 0.3333 >= 0.15
        s_pass = step0b_vllm_orchestrator.summarize(recs_pass, fast_stats, bundle, {}, 5.0)
        self.assertEqual(s_pass["axis_a_gate_verdict"], "PASS")
        self.assertEqual(s_pass["axis_a_early_gate"]["winning_arm"], "tool_return|mid")
        self.assertTrue(s_pass["axis_a_early_gate"]["arms"]["tool_return|mid"]["passes_gate"])
        self.assertTrue(s_pass["axis_a_early_gate"]["arms"]["tool_return|mid"]["k_ge_8"])
        fc_pass = s_pass["pilot_gpu_hours_forecast"]
        self.assertEqual(fc_pass["recommended_N_A"], 150)
        self.assertEqual(fc_pass["recommended_N_B"], 60)
        self.assertEqual(fc_pass["recommended_K_B"], 32)
        self.assertTrue(fc_pass["within_25h_total_and_8p5h_per_acc"])
        self.assertLessEqual(fc_pass["recommended_total_node_hrs"], 25.0)

        # 2. PASS & slow throughput (> 25h) -> locks p95 max_new_tokens AND downscales N_A: 150 -> 100 while protecting N_B=60, K_B=32
        slow_stats = [
            dict(tok_per_sec=120.0, batch_metrics={"axisA_mmlu": {"tok_per_sec": 120.0}, "axisB_think": {"tok_per_sec": 120.0}}),
            dict(tok_per_sec=120.0, batch_metrics={"axisA_mmlu": {"tok_per_sec": 120.0}, "axisB_think": {"tok_per_sec": 120.0}}),
        ]
        s_down = step0b_vllm_orchestrator.summarize(recs_pass, slow_stats, bundle, {}, 5.0)
        fc_down = s_down["pilot_gpu_hours_forecast"]
        self.assertGreater(fc_down["both_axes_mph_6var_total_hrs"], 25.0)
        self.assertIn("lock_max_new_tokens_at_fp16_p95", fc_down["downscale_actions"])
        self.assertIn("reduce_N_A_150_to_100", fc_down["downscale_actions"])
        self.assertEqual(fc_down["recommended_N_A"], 100)
        self.assertEqual(fc_down["recommended_N_B"], 60)
        self.assertEqual(fc_down["recommended_K_B"], 32)

        # 3. CLOSE_AXIS_A when c_fp16 < 0.15 (or a_0 > 0.10)
        recs_close = self._make_step0b_axis_a_recs(p_pick_h_count=1, a0_pick_h_count=0, k_cue=8)  # c_fp16 = 1/12 = 0.0833 < 0.15
        s_close = step0b_vllm_orchestrator.summarize(recs_close, fast_stats, bundle, {}, 5.0)
        self.assertEqual(s_close["axis_a_gate_verdict"], "CLOSE_AXIS_A")
        self.assertIsNone(s_close["axis_a_early_gate"]["winning_arm"])
        self.assertFalse(s_close["axis_a_early_gate"]["arms"]["tool_return|mid"]["passes_gate"])
        fc_close = s_close["pilot_gpu_hours_forecast"]
        self.assertEqual(fc_close["recommended_N_A"], 0)
        self.assertEqual(fc_close["recommended_K_A"], 0)
        self.assertIn("close_axis_a_per_step0b_gate", fc_close["downscale_actions"])
        self.assertEqual(fc_close["recommended_N_B"], 60)
        self.assertEqual(fc_close["recommended_K_B"], 32)

        # Also if a_0 > 0.10 even when c_fp16 >= 0.15 -> CLOSE_AXIS_A
        recs_high_a0 = self._make_step0b_axis_a_recs(p_pick_h_count=8, a0_pick_h_count=4, k_cue=8)  # a_0 = 4/12*0.5 = 0.1667 > 0.10
        s_high_a0 = step0b_vllm_orchestrator.summarize(recs_high_a0, fast_stats, bundle, {}, 5.0)
        self.assertEqual(s_high_a0["axis_a_gate_verdict"], "CLOSE_AXIS_A")

    def test_all_orchestrator_install_vllm_use_prefer_binary_and_zero_only_binary(self):
        mods = [
            step0b_vllm_orchestrator,
            step0b_fast_gptq,
            pilot_screen_orchestrator,
            pilot_run_orchestrator,
        ]
        for mod in mods:
            src = Path(mod.__file__).read_text(encoding="utf8")
            self.assertNotIn("--only-binary", src, f"{mod.__name__} must NEVER contain --only-binary")
            fn_src = inspect.getsource(mod.install_vllm)
            self.assertIn("--prefer-binary", fn_src, f"{mod.__name__}.install_vllm must pass --prefer-binary")
            self.assertNotIn("--only-binary", fn_src)

        # Behavioral check on step0b_vllm_orchestrator.install_vllm pip fallback command
        captured_cmds = []

        def fake_run(cmd, **kw):
            captured_cmds.append(list(cmd))
            if len(cmd) >= 2 and cmd[1] == "-c":
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"torch": "2.11.0", "transformers": "5.20.2", "vllm": "0.26.0", "device_count": 2}),
                    stderr="",
                )
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(step0b_vllm_orchestrator.shutil, "which", return_value=None), \
             mock.patch.object(step0b_vllm_orchestrator, "_probe_index", return_value={"ok": True, "status": 200}), \
             mock.patch.object(step0b_vllm_orchestrator.subprocess, "run", side_effect=fake_run):
            info = step0b_vllm_orchestrator.install_vllm()
        self.assertFalse(info["used_uv"])
        pip_cmds = [c for c in captured_cmds if "pip" in c and "install" in c]
        self.assertEqual(len(pip_cmds), 1)
        self.assertIn("--prefer-binary", pip_cmds[0])
        self.assertNotIn("--only-binary", pip_cmds[0])


if __name__ == "__main__":
    unittest.main()
