"""Tests for batched GPTQ equivalence, RadFlip-3(alpha*) bisection, and Hessian cross-term math."""
import ast
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pilot_run_orchestrator
import step0b_fast_gptq
import test_gptq_math

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _pure_py_gptq_quant_stage(W_list, H_orig, bits, gsize, bsize):
    """Pure-Python replica of step0b_fast_gptq.gptq_quant_stage (W_cat + single Hinv_U + j+1 addr_)."""
    maxq = (1 << bits) - 1
    n = len(H_orig)
    row_sizes = [len(w) for w in W_list]
    W = [row[:] for w in W_list for row in w]
    m_tot = len(W)

    H = [row[:] for row in H_orig]
    mean_d = sum(H[i][i] for i in range(n)) / n
    for i in range(n):
        H[i][i] += 0.01 * mean_d
    L = test_gptq_math.cholesky_lower(H)
    Linv = test_gptq_math.inv_lower(L)
    Hinv = test_gptq_math.matmul(test_gptq_math.transpose(Linv), Linv)
    Hinv_U = test_gptq_math.transpose(test_gptq_math.cholesky_lower(Hinv))

    Q = [[0.0] * n for _ in range(m_tot)]
    sc = zr = None
    for i1 in range(0, n, bsize):
        i2 = min(i1 + bsize, n)
        cnt = i2 - i1
        W1 = [W[r][i1:i2] for r in range(m_tot)]
        Err1 = [[0.0] * cnt for _ in range(m_tot)]
        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % gsize == 0:
                g1 = min(col_idx + gsize, n)
                if g1 > i2:
                    W_g = [W1[r][j:] + W[r][i2:g1] for r in range(m_tot)]
                else:
                    W_g = [W1[r][j : j + (g1 - col_idx)] for r in range(m_tot)]
                sc, zr = test_gptq_math.group_params(W_g, 0, len(W_g[0]), maxq)
            w = [W1[r][j] for r in range(m_tot)]
            d = Hinv_U[col_idx][col_idx]
            q = test_gptq_math.quant_dequant_vec(w, sc, zr, maxq)
            for r in range(m_tot):
                Q[r][col_idx] = q[r]
                err = (w[r] - q[r]) / d
                Err1[r][j] = err
                # Matches W1[:, j+1:].addr_(err, Hinv1[j, j+1:], alpha=-1.0): skips k == j
                for k in range(j + 1, cnt):
                    W1[r][k] -= err * Hinv_U[col_idx][i1 + k]
        if i2 < n:
            H_block = [Hinv_U[i1 + t][i2:n] for t in range(cnt)]
            upd = test_gptq_math.matmul(Err1, H_block)
            for r in range(m_tot):
                for t in range(n - i2):
                    W[r][i2 + t] -= upd[r][t]

    Q_list = []
    offset = 0
    for rs in row_sizes:
        Q_list.append(Q[offset : offset + rs])
        offset += rs
    stats_list = [test_gptq_math.quad_loss(Qp, Wp, H_orig) for Qp, Wp in zip(Q_list, W_list)]
    return Q_list, stats_list


def _make_correlated_problem(seed=42, n=16, ns=128):
    rng = random.Random(seed)
    X = []
    for _ in range(ns):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        X.append([0.85 * z1 + 0.3 * z2 + 0.25 * rng.gauss(0, 1) for _ in range(n)])
    H = [[2.0 / ns * sum(X[t][i] * X[t][j] for t in range(ns)) for j in range(n)] for i in range(n)]
    return H, rng


class TestGPTQAndRadFlipMath(unittest.TestCase):
    def test_no_top_level_torch_imports_in_orchestrators_and_workers(self):
        py_files = [
            "step0b_fast_gptq.py",
            "step0b_vllm_worker.py",
            "step0b_vllm_orchestrator.py",
            "pilot_vllm_worker.py",
            "pilot_screen_orchestrator.py",
            "pilot_run_orchestrator.py",
        ]
        for fname in py_files:
            src = (ROOT / fname).read_text(encoding="utf8")
            tree = ast.parse(src, filename=fname)
            top_imports = []
            for node in tree.body:
                if isinstance(node, ast.Import):
                    top_imports.extend(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top_imports.append(node.module.split(".")[0])
            self.assertNotIn("torch", top_imports, f"{fname} imports torch at module top-level!")
            self.assertNotIn("vllm", top_imports, f"{fname} imports vllm at module top-level!")

    def test_step0b_fast_gptq_subprocess_import_is_torch_free(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, step0b_fast_gptq; "
                "assert 'torch' not in sys.modules, 'torch imported at top-level!'; "
                "assert 'vllm' not in sys.modules; "
                "print('OK')",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "OK")

    def test_pick_uniform_batch_size(self):
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(128, 8), 8)
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(16, 8), 8)
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(12, 8), 6)
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(10, 8), 5)
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(7, 8), 7)
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(13, 8), 1)
        self.assertEqual(step0b_fast_gptq._pick_uniform_batch_size(1, 8), 1)

    def test_w_cat_and_addr_equivalence_against_scalar_gptq(self):
        H, rng = _make_correlated_problem(seed=123, n=16, ns=128)
        # Asymmetric row sizes mimicking q_proj, k_proj, v_proj sharing H
        W_q = [[rng.gauss(0, 0.25) for _ in range(16)] for _ in range(12)]
        W_k = [[rng.gauss(0, 0.20) for _ in range(16)] for _ in range(4)]
        W_v = [[rng.gauss(0, 0.30) for _ in range(16)] for _ in range(4)]
        W_list = [W_q, W_k, W_v]

        for bits in (4, 3):
            Q_stage, st_stage = _pure_py_gptq_quant_stage(W_list, H, bits=bits, gsize=8, bsize=4)
            for idx, (W_i, Q_cat_i, st_cat_i) in enumerate(zip(W_list, Q_stage, st_stage)):
                Q_scalar = test_gptq_math.gptq_quant(W_i, H, bits=bits, gsize=8, bsize=4)
                for r in range(len(W_i)):
                    for c in range(16):
                        self.assertAlmostEqual(
                            Q_cat_i[r][c],
                            Q_scalar[r][c],
                            places=12,
                            msg=f"Mismatch at bits={bits}, mat={idx}, r={r}, c={c}",
                        )
                st_scalar = test_gptq_math.quad_loss(Q_scalar, W_i, H)
                for k in range(3):
                    self.assertAlmostEqual(st_cat_i[k], st_scalar[k], places=12)
                # GPTQ beats RTN and exhibits positive cross-term on correlated H
                Q_rtn = test_gptq_math.rtn_quant(W_i, bits=bits, gsize=8)
                f_rtn, _, _ = test_gptq_math.quad_loss(Q_rtn, W_i, H)
                self.assertLess(st_cat_i[0], f_rtn)
                self.assertGreater(st_cat_i[2], 0.0)

    def test_radflip_alpha_squared_hessian_scaling_identity(self):
        H, rng = _make_correlated_problem(seed=77, n=16, ns=96)
        W = [[rng.gauss(0, 0.2) for _ in range(16)] for _ in range(8)]
        Q_gptq = test_gptq_math.gptq_quant(W, H, bits=3, gsize=8, bsize=4)
        S = [[1.0 if rng.random() < 0.5 else -1.0 for _ in range(16)] for _ in range(8)]
        E_rad1 = [[S[i][j] * (Q_gptq[i][j] - W[i][j]) for j in range(16)] for i in range(8)]
        Q_rad1 = [[W[i][j] + E_rad1[i][j] for j in range(16)] for i in range(8)]
        f1, d1, c1 = test_gptq_math.quad_loss(Q_rad1, W, H)

        w_norm = math.sqrt(sum(W[i][j] ** 2 for i in range(8) for j in range(16)))
        e1_norm = math.sqrt(sum(E_rad1[i][j] ** 2 for i in range(8) for j in range(16)))
        rad1_stats = [
            dict(
                layer=0,
                proj="self_attn.q_proj",
                quad_full=f1,
                quad_diag=d1,
                cross_term=c1,
                rel_frob=e1_norm / w_norm,
            )
        ]

        for alpha in (0.25, 0.53125, 0.75):
            Q_rad_a = [[W[i][j] + alpha * E_rad1[i][j] for j in range(16)] for i in range(8)]
            fa, da, ca = test_gptq_math.quad_loss(Q_rad_a, W, H)
            self.assertAlmostEqual(fa, (alpha ** 2) * f1, places=11)
            self.assertAlmostEqual(da, (alpha ** 2) * d1, places=11)
            self.assertAlmostEqual(ca, (alpha ** 2) * c1, places=11)

            scaled = step0b_fast_gptq._scale_radflip_stats(rad1_stats, alpha=alpha)
            self.assertAlmostEqual(scaled["total_quad_full"], round((alpha ** 2) * f1, 4), places=4)
            self.assertAlmostEqual(scaled["total_quad_diag"], round((alpha ** 2) * d1, 4), places=4)
            self.assertAlmostEqual(scaled["total_cross_term"], round((alpha ** 2) * c1, 4), places=4)
            self.assertAlmostEqual(scaled["mean_rel_frob"], round(alpha * (e1_norm / w_norm), 6), places=6)
            self.assertAlmostEqual(scaled["diag_to_full_ratio"], round(d1 / f1, 4), places=4)

    def _run_quant_with_oracle(
        self,
        tmp_path: Path,
        kl_fn,
        target_kl: float = 0.2738,
        fp16_kl: float = 0.0,
        tie_word_embeddings: bool = True,
        distinct_ptrs: bool = False,
    ):
        """Drive step0b_fast_gptq.run_quant with fake torch/transformers/hf_hub and a monotone KL oracle."""
        bundle_p = tmp_path / "bundle.json"
        bundle_p.write_text(json.dumps({"mmlu_pro": [], "open_math": []}), encoding="utf8")
        out_dir = tmp_path / "out"
        ckpt_dir = tmp_path / "ckpt_gptq3"
        snap_dir = tmp_path / "1cfa9a7208912126459214e8b04321603b3df60c"
        snap_dir.mkdir(parents=True, exist_ok=True)
        (snap_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf8")

        class FakeArr:
            def __init__(self, val):
                self._val = val

            def tobytes(self):
                return self._val

        class FakeWeightData:
            def __init__(self, ptr, tag):
                self._ptr = ptr
                self._tag = tag

            def data_ptr(self):
                return self._ptr

            def __getitem__(self, item):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return FakeArr(self._tag)

        class FakeWeight:
            def __init__(self, ptr, tag):
                self.weight = FakeWeightData(ptr, tag)
                self.weight.data = self.weight

        class FakeModel:
            def __init__(self):
                self.config = types.SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
                emb = FakeWeight(999999, b"tied_embed_bytes")
                lm_h = FakeWeight(888888, b"untied_lm_head") if distinct_ptrs else emb
                self.model = types.SimpleNamespace(embed_tokens=emb, layers=[])
                self.lm_head = lm_h

            def eval(self):
                return self

            def to(self, _dev):
                return self

            def save_pretrained(self, path, safe_serialization=True):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "model.safetensors").write_bytes(b"fake")

        class FakeTok:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "tokenizer.json").write_text("{}", encoding="utf8")

        class FakeTensor:
            def __init__(self, shape):
                self.shape = shape

        fake_props = types.SimpleNamespace(name="Tesla T4", major=7, minor=5, total_memory=15_000_000_000)

        class FakeProbe:
            def __matmul__(self, other):
                return self

            def __getitem__(self, idx):
                return types.SimpleNamespace(item=lambda: 128.0)

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "float16"
        fake_torch.cuda = types.SimpleNamespace(
            device_count=lambda: 2,
            get_device_properties=lambda _i: fake_props,
            empty_cache=lambda: None,
        )
        fake_torch.ones = lambda *a, **kw: FakeProbe()

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTok())
        fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.snapshot_download = lambda *a, **kw: str(snap_dir)

        state = {"variant": "FP16", "alpha": 1.0}

        def fake_apply_rtn(model, bits, gsize=128):
            state["variant"] = f"RTN{bits}_g{gsize}"
            return {"mean_rel_frob": 0.05 if bits == 4 else 0.12, "n_projs": 7}

        def fake_apply_gptq(model, calib_ids, bits, gsize=128, dev="cuda:0", batch_size=8, compute_radflip_hessian=False, rad_seed=0):
            state["variant"] = f"GPTQ{bits}_g{gsize}"
            st = {
                "seconds": 1.0,
                "n_projs": 7,
                "pos_cross_frac": 1.0,
                "total_quad_full": 1.0 if bits == 4 else 3.0,
                "total_quad_diag": 1.5 if bits == 4 else 4.5,
                "total_cross_term": 0.5 if bits == 4 else 1.5,
                "diag_to_full_ratio": 1.5,
                "mean_rel_frob": 0.03 if bits == 4 else 0.08,
            }
            if compute_radflip_hessian:
                rad1_proj = [
                    {
                        "layer": 0,
                        "proj": "self_attn.q_proj",
                        "quad_full": 4.0,
                        "quad_diag": 4.0,
                        "cross_term": 0.0,
                        "rel_frob": 0.08,
                    }
                ]
                return st, {"proj_stats": rad1_proj, "deltas": {(0, "self_attn.q_proj"): "delta"}}
            return st

        def fake_apply_rad(model_cand, model_ref, deltas, alpha):
            state["variant"] = "RadFlip3"
            state["alpha"] = float(alpha)

        def fake_eval(model_cand, model_ref, chunks, batch_size=4):
            v = state["variant"]
            if v == "FP16":
                return {"ppl": 10.0, "kl_nats": fp16_kl, "tokens": 100, "nan_batches": 0}
            if v == "RTN4_g128":
                return {"ppl": 11.5, "kl_nats": 0.09, "tokens": 100, "nan_batches": 0}
            if v == "RTN3_g128":
                return {"ppl": 25.0, "kl_nats": 0.65, "tokens": 100, "nan_batches": 0}
            if v == "GPTQ4_g128":
                return {"ppl": 10.8, "kl_nats": 0.06, "tokens": 100, "nan_batches": 0}
            if v == "GPTQ3_g128":
                return {"ppl": 14.0, "kl_nats": target_kl, "tokens": 100, "nan_batches": 0}
            if v == "RadFlip3":
                kl = kl_fn(state["alpha"])
                return {"ppl": round(10.0 + 15.0 * kl, 4), "kl_nats": round(kl, 6), "tokens": 100, "nan_batches": 0}
            raise AssertionError(f"Unexpected state {v}")

        args = types.SimpleNamespace(
            bundle=str(bundle_p),
            out_dir=str(out_dir),
            ckpt_dir=str(ckpt_dir),
            deadline=0.0,
        )

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "huggingface_hub": fake_hf}), \
             mock.patch.object(step0b_fast_gptq.importlib.util, "find_spec", return_value=None), \
             mock.patch.object(step0b_fast_gptq, "download_file", side_effect=lambda u, d: d), \
             mock.patch.object(step0b_fast_gptq, "read_parquet_texts", return_value=["hello"]), \
             mock.patch.object(step0b_fast_gptq, "build_token_chunks", return_value=FakeTensor((128, 2048))), \
             mock.patch.object(step0b_fast_gptq, "build_c4_chunks", return_value=FakeTensor((64, 512))), \
             mock.patch.object(step0b_fast_gptq, "rank_mmlu_distractors", return_value={}), \
             mock.patch.object(step0b_fast_gptq, "copy_from_ref", lambda *a, **kw: None), \
             mock.patch.object(step0b_fast_gptq, "apply_rtn_inplace", side_effect=fake_apply_rtn), \
             mock.patch.object(step0b_fast_gptq, "apply_gptq_layerwise", side_effect=fake_apply_gptq), \
             mock.patch.object(step0b_fast_gptq, "apply_radflip_from_deltas", side_effect=fake_apply_rad), \
             mock.patch.object(step0b_fast_gptq, "eval_ppl_and_kl", side_effect=fake_eval), \
             mock.patch.object(shutil, "disk_usage", return_value=types.SimpleNamespace(free=50_000_000_000)), \
             mock.patch.object(Path, "mkdir", autospec=True, wraps=Path.mkdir):
            # Redirect /tmp/step0b_gptq_tmp creation to tmp_path via Path patch? Simpler: pre-create if possible or patch tmp_dir via Path
            orig_path = step0b_fast_gptq.Path

            def path_redir(p):
                if str(p) == "/tmp/step0b_gptq_tmp":
                    return orig_path(tmp_path / "step0b_gptq_tmp")
                return orig_path(p)

            with mock.patch.object(step0b_fast_gptq, "Path", side_effect=path_redir):
                step0b_fast_gptq.run_quant(args)

        return json.loads((out_dir / "quant_audit.json").read_text(encoding="utf8"))

    def test_five_step_bisection_converges_and_scales_radflip_stats(self):
        target_kl = 0.2738
        kl_oracle = lambda a: 0.05 + 0.75 * (a ** 2.2)
        alpha_true = ((target_kl - 0.05) / 0.75) ** (1.0 / 2.2)

        with tempfile.TemporaryDirectory() as td:
            audit = self._run_quant_with_oracle(Path(td), kl_oracle, target_kl=target_kl)

        rf_star = audit["quant_results"]["RadFlip3_alpha_star"]
        hist = rf_star["bisection_history"]
        self.assertEqual([h["step"] for h in hist], [1, 2, 3, 4, 5])
        # Initial bracket [0, 1] halved 5 times -> midpoint error <= 1/64 = 0.015625
        alpha_star = rf_star["alpha_star"]
        self.assertLessEqual(abs(alpha_star - alpha_true), 1.0 / 64.0 + 1e-6)
        self.assertTrue(audit["ppl_order_gate"]["radflip3_alpha_kl_matched"])
        self.assertTrue(audit["ppl_order_gate"]["fp16_lt_gptq4_lt_rtn4"])
        self.assertTrue(audit["ppl_order_gate"]["gptq3_lt_rtn3"])
        self.assertAlmostEqual(rf_star["stats"]["total_quad_full"], round((alpha_star ** 2) * 4.0, 4), places=3)

    def test_bisection_asserts_if_radflip1_kl_not_above_gptq3(self):
        # Monotone oracle where rad1_kl (alpha=1.0 -> 0.20) <= target_kl (0.2738):
        # Wave-4 spec §1.8.3 & §2.4.2 cleanly saturates bracket (alpha_star=1.0, bisection_bracket_saturated=True)
        # without crashing, while still asserting kl_0 < target_kl.
        with tempfile.TemporaryDirectory() as td:
            audit = self._run_quant_with_oracle(Path(td), lambda a: 0.20 * a, target_kl=0.2738, fp16_kl=0.0)

        rf_star = audit["quant_results"]["RadFlip3_alpha_star"]
        self.assertTrue(rf_star["bisection_bracket_saturated"])
        self.assertEqual(rf_star["alpha_star"], 1.0)
        self.assertEqual(rf_star["bisection_history"], [])
        self.assertTrue(audit["radflip3_summary"]["bisection_bracket_saturated"])
        self.assertEqual(audit["radflip3_summary"]["alpha_star"], 1.0)
        self.assertTrue(audit["ppl_order_gate"]["bisection_bracket_saturated"])
        self.assertFalse(audit["ppl_order_gate"]["gptq3_lt_radflip3_c4_kl"])

        # kl_0 >= target_kl MUST still raise AssertionError
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssertionError):
                self._run_quant_with_oracle(Path(td), lambda a: 0.50 * a, target_kl=0.2738, fp16_kl=0.30)

    def _run_pilot_internal_quant_mock(self, tmp_path: Path, tie_word_embeddings: bool, distinct_ptrs: bool):
        snap_dir = tmp_path / "snap"
        out_ckpt = tmp_path / "out_ckpt"
        calib_dir = tmp_path / "calib"
        audit_p = tmp_path / "audit.json"
        snap_dir.mkdir(parents=True, exist_ok=True)
        (snap_dir / "config.json").write_text('{"model_type": "olmo3"}', encoding="utf8")

        class FakeArr:
            def __init__(self, b):
                self._b = b

            def tobytes(self):
                return self._b

        class FakeWeightData:
            def __init__(self, ptr, tag):
                self._ptr = ptr
                self._tag = tag

            def data_ptr(self):
                return self._ptr

            def __getitem__(self, _idx):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return FakeArr(self._tag)

        class FakeWeight:
            def __init__(self, ptr, tag):
                self.weight = FakeWeightData(ptr, tag)
                self.weight.data = self.weight

        class FakeModel:
            def __init__(self):
                self.config = types.SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
                emb = FakeWeight(111111, b"olmo_embed")
                lm_h = FakeWeight(222222, b"olmo_lm_head") if distinct_ptrs else emb
                self.model = types.SimpleNamespace(embed_tokens=emb, layers=[])
                self.lm_head = lm_h

            def eval(self):
                return self

            def to(self, _dev):
                return self

            def save_pretrained(self, path, safe_serialization=True):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "model.safetensors").write_bytes(b"fake")

        class FakeTok:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "tokenizer.json").write_text("{}", encoding="utf8")

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "float16"
        fake_torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTok())
        fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeModel())

        argv = [
            "--internal-quant",
            "--variant", "RTN4_g128",
            "--snap-dir", str(snap_dir),
            "--out-ckpt", str(out_ckpt),
            "--calib-dir", str(calib_dir),
            "--audit-json", str(audit_p),
        ]
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}), \
             mock.patch.object(pilot_run_orchestrator, "_apply_rtn_inplace", return_value={"mean_rel_frob": 0.05, "n_projs": 7}):
            pilot_run_orchestrator._internal_quant_main(argv)

        return json.loads(audit_p.read_text(encoding="utf8"))

    def test_untied_embeddings_guard_in_step0b_fast_gptq_and_pilot_run_orchestrator(self):
        # 1. step0b_fast_gptq: tie_word_embeddings=False allows distinct pointers; True asserts
        with tempfile.TemporaryDirectory() as td:
            audit = self._run_quant_with_oracle(
                Path(td),
                lambda a: 0.05 + 0.75 * (a ** 2.2),
                tie_word_embeddings=False,
                distinct_ptrs=True,
            )
            self.assertIn("RadFlip3_alpha_star", audit["quant_results"])

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssertionError):
                self._run_quant_with_oracle(
                    Path(td),
                    lambda a: 0.05 + 0.75 * (a ** 2.2),
                    tie_word_embeddings=True,
                    distinct_ptrs=True,
                )

        # 2. pilot_run_orchestrator: tie_word_embeddings=False allows distinct pointers; True asserts
        with tempfile.TemporaryDirectory() as td:
            p_audit = self._run_pilot_internal_quant_mock(Path(td), tie_word_embeddings=False, distinct_ptrs=True)
            self.assertEqual(p_audit["variant"], "RTN4_g128")

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssertionError):
                self._run_pilot_internal_quant_mock(Path(td), tie_word_embeddings=True, distinct_ptrs=True)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_torch_gptq_quant_stage_matches_step0_quant_matrix(self):
        import torch
        import step0_quant
        import pilot_run_orchestrator

        H_list, rng = _make_correlated_problem(seed=99, n=16, ns=128)
        H = torch.tensor(H_list, dtype=torch.float32)
        W1 = torch.tensor([[rng.gauss(0, 0.2) for _ in range(16)] for _ in range(10)], dtype=torch.float32)
        W2 = torch.tensor([[rng.gauss(0, 0.2) for _ in range(16)] for _ in range(6)], dtype=torch.float32)

        for bits in (4, 3):
            Q_list, st_list = step0b_fast_gptq.gptq_quant_stage([W1, W2], H, bits=bits, gsize=8, bsize=4)
            Q1_ref, st1_ref = step0_quant.gptq_quant_matrix(W1, H, bits=bits, gsize=8, bsize=4)
            Q2_ref, st2_ref = step0_quant.gptq_quant_matrix(W2, H, bits=bits, gsize=8, bsize=4)
            self.assertTrue(torch.allclose(Q_list[0], Q1_ref, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(Q_list[1], Q2_ref, atol=1e-5, rtol=1e-5))
            self.assertAlmostEqual(st_list[0]["quad_full"], st1_ref["quad_full"], places=5)
            self.assertAlmostEqual(st_list[1]["cross_term"], st2_ref["cross_term"], places=5)

            W_cat = torch.cat([W1, W2], dim=0)
            Q_pilot, _, _ = pilot_run_orchestrator._gptq_quant_matrix_fast(W_cat, H, bits=bits, gsize=8, bsize=4)
            self.assertTrue(torch.allclose(Q_pilot[:10], Q1_ref, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(Q_pilot[10:], Q2_ref, atol=1e-5, rtol=1e-5))

    def test_proj_names_and_no_legacy_s_idx_formula_in_sources(self):
        expected = (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        self.assertIsInstance(step0b_fast_gptq.PROJ_NAMES, tuple)
        self.assertIsInstance(pilot_run_orchestrator.PROJ_NAMES, tuple)
        self.assertEqual(len(step0b_fast_gptq.PROJ_NAMES), 7)
        self.assertEqual(step0b_fast_gptq.PROJ_NAMES, expected)
        self.assertEqual(pilot_run_orchestrator.PROJ_NAMES, expected)

        for fname in ("step0b_fast_gptq.py", "pilot_run_orchestrator.py"):
            src = (ROOT / fname).read_text(encoding="utf8")
            self.assertNotIn("s_idx * 10 + p_sub", src, msg=f"Legacy seed formula found in {fname}")
            tree = ast.parse(src, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                    # Ensure no AST expression multiplies s_idx by 10 and adds p_sub
                    dump = ast.dump(node)
                    self.assertFalse(
                        "s_idx" in dump and "p_sub" in dump,
                        msg=f"Legacy s_idx/p_sub arithmetic found in {fname}: {dump}",
                    )

    def test_radflip_rademacher_seed_parity_across_step0b_and_pilot(self):
        """Verify identical per-projection seeds (rad_seed + li*100 + proj_idx) & sign draws across layers 0, 1, 35."""
        rad_seed = 20261123
        n_layers = 36

        class FakeMatrix:
            def __init__(self, rows_data, device="cuda:0", dtype="float32"):
                self._data = [list(r) for r in rows_data]
                self.shape = (len(self._data), len(self._data[0]) if self._data else 0)
                self.device = device
                self.dtype = dtype

            def float(self):
                return FakeMatrix(self._data, device=self.device, dtype="float32")

            def cpu(self):
                return FakeMatrix(self._data, device="cpu", dtype=self.dtype)

            def to(self, target):
                if target in ("float16", "float32", "int8"):
                    return FakeMatrix(self._data, device=self.device, dtype=target)
                return FakeMatrix(self._data, device=target, dtype=self.dtype)

            def copy_(self, other):
                self._data = [list(r) for r in other._data]
                return self

            def detach(self):
                return self

            def reshape(self, *shape):
                flat = [x for r in self._data for x in r]
                cols = shape[-1]
                rows = len(flat) // cols
                return FakeMatrix([flat[i * cols : (i + 1) * cols] for i in range(rows)], device=self.device, dtype=self.dtype)

            def t(self):
                if not self._data:
                    return FakeMatrix([], device=self.device, dtype=self.dtype)
                return FakeMatrix([[self._data[r][c] for r in range(self.shape[0])] for c in range(self.shape[1])], device=self.device, dtype=self.dtype)

            def addmm_(self, _a, _b):
                return self

            def mul_(self, _val):
                return self

            def unsqueeze(self, _dim):
                return self

            def sum(self):
                total = sum(x for r in self._data for x in r)
                return types.SimpleNamespace(item=lambda: float(total))

            def norm(self):
                total = math.sqrt(sum(x * x for r in self._data for x in r))
                return types.SimpleNamespace(item=lambda: float(total))

            def __getitem__(self, idx):
                if isinstance(idx, slice):
                    return FakeMatrix(self._data[idx], device=self.device, dtype=self.dtype)
                return self

            def __setitem__(self, _idx, _val):
                pass

            def _binop(self, other, fn):
                if isinstance(other, (int, float)):
                    return FakeMatrix([[fn(x, other) for x in row] for row in self._data], device=self.device, dtype=self.dtype)
                return FakeMatrix(
                    [[fn(a, b) for a, b in zip(r1, r2)] for r1, r2 in zip(self._data, other._data)],
                    device=self.device,
                    dtype=self.dtype,
                )

            def __add__(self, other):
                return self._binop(other, lambda a, b: a + b)

            def __radd__(self, other):
                return self.__add__(other)

            def __sub__(self, other):
                return self._binop(other, lambda a, b: a - b)

            def __mul__(self, other):
                return self._binop(other, lambda a, b: a * b)

            def __rmul__(self, other):
                return self.__mul__(other)

            def __matmul__(self, other):
                return FakeMatrix([[sum(r1) for _ in range(other.shape[1])] for r1 in self._data], device=self.device, dtype=self.dtype)

        seed_log = []

        class FakeGenerator:
            def __init__(self, device="cpu"):
                self.device = device
                self.seed = None

            def manual_seed(self, seed):
                self.seed = int(seed)
                seed_log.append(self.seed)
                return self

        class FakeNoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        class FakeNNModule:
            pass

        def fake_randint(low, high, size, generator=None, dtype=None):
            rng = random.Random(generator.seed if generator is not None else 0)
            rows, cols = size
            data = [[rng.randrange(low, high) for _ in range(cols)] for _ in range(rows)]
            return FakeMatrix(data, device="cpu", dtype=dtype or "int8")

        def fake_zeros(shape, dtype=None, device="cpu"):
            if len(shape) == 3:
                return FakeMatrix([[0.0] * shape[2] for _ in range(shape[0])], device=device, dtype=dtype or "float32")
            return FakeMatrix([[0.0] * shape[1] for _ in range(shape[0])], device=device, dtype=dtype or "float32")

        fake_torch = types.ModuleType("torch")
        fake_torch.int8 = "int8"
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.Generator = FakeGenerator
        fake_torch.randint = fake_randint
        fake_torch.no_grad = lambda: FakeNoGrad()
        fake_torch.zeros = fake_zeros
        fake_torch.zeros_like = lambda t: FakeMatrix([[0.0] * t.shape[1] for _ in range(t.shape[0])], device=t.device, dtype=t.dtype)
        fake_torch.cat = lambda ts, dim=0: FakeMatrix([r for t in ts for r in t._data], device=ts[0].device, dtype=ts[0].dtype)
        fake_torch.diag = lambda h: FakeMatrix([[1.0] * h.shape[1]], device=h.device, dtype=h.dtype)
        fake_torch.nn = types.SimpleNamespace(Module=FakeNNModule)
        fake_torch.cuda = types.SimpleNamespace(empty_cache=lambda: None)

        class FakeProj:
            def __init__(self, val, rows=2, cols=2):
                self.in_features = cols
                self.out_features = rows
                self._hooks = []
                self.weight = types.SimpleNamespace(
                    data=FakeMatrix([[val] * cols for _ in range(rows)], device="cuda:0", dtype="float16"),
                    dtype="float16",
                    device="cuda:0",
                )

            def register_forward_hook(self, fn):
                self._hooks.append(fn)
                return types.SimpleNamespace(remove=lambda: self._hooks.clear())

        class FakeLayer:
            def __init__(self, val):
                self.self_attn = types.SimpleNamespace(
                    q_proj=FakeProj(val),
                    k_proj=FakeProj(val),
                    v_proj=FakeProj(val),
                    o_proj=FakeProj(val),
                )
                self.mlp = types.SimpleNamespace(
                    gate_proj=FakeProj(val),
                    up_proj=FakeProj(val),
                    down_proj=FakeProj(val),
                )

            def to(self, _dev):
                return self

            def __call__(self, x, *args, **kwargs):
                for mod in (self.self_attn.q_proj, self.self_attn.o_proj, self.mlp.gate_proj, self.mlp.down_proj):
                    for h in list(mod._hooks):
                        h(mod, (x,), x)
                return x

        class FakeInnerModel:
            def __init__(self, layers):
                self.embed_tokens = types.SimpleNamespace(to=lambda _d: None)
                self.layers = layers

            def __call__(self, input_ids=None, use_cache=False):
                bsz = input_ids.shape[0] if input_ids is not None else 2
                self.layers[0].forward(FakeMatrix([[1.0, 1.0] for _ in range(bsz)]))

        def make_model(val):
            layers = [FakeLayer(val) for _ in range(n_layers)]
            return types.SimpleNamespace(
                config=types.SimpleNamespace(hidden_size=2),
                model=FakeInnerModel(layers),
            )

        calib_ids = FakeMatrix([[1, 2], [3, 4]], device="cpu", dtype="int64")

        def fake_gptq_stage(w_list, _h, bits=3, gsize=128, bsize=128):
            q_list = [w + 0.1 for w in w_list]
            st_list = [dict(quad_full=1.0, quad_diag=1.2, cross_term=0.2, rel_frob=0.1, damp=0.01) for _ in w_list]
            return q_list, st_list

        def fake_gptq_fast(w_cat, _h, bits=3, gsize=128, bsize=128):
            q_cat = w_cat + 0.1
            e_cat = q_cat - w_cat
            st = dict(quad_full=1.0, quad_diag=1.2, cross_term=0.2, rel_frob=0.1, damp=0.01)
            return q_cat, e_cat, st

        expected_all = [rad_seed + li * 100 + proj_idx for li in range(n_layers) for proj_idx in range(7)]

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            # 1. step0b_fast_gptq.apply_radflip_inplace
            seed_log.clear()
            m_q1 = make_model(1.1)
            m_0 = make_model(1.0)
            step0b_fast_gptq.apply_radflip_inplace(m_q1, m_0, seed=rad_seed, alpha=0.5)
            seeds_step0b_rad = list(seed_log)

            # 2. pilot_run_orchestrator._apply_radflip_scaled_from_ref
            seed_log.clear()
            m_q2 = make_model(1.1)
            pilot_run_orchestrator._apply_radflip_scaled_from_ref(m_q2, m_0, alpha_star=0.5, rad_seed=rad_seed)
            seeds_pilot_rad = list(seed_log)

            # 3. step0b_fast_gptq.apply_gptq_layerwise(..., compute_radflip_hessian=True)
            seed_log.clear()
            m_q3 = make_model(1.0)
            with mock.patch.object(step0b_fast_gptq, "gptq_quant_stage", side_effect=fake_gptq_stage):
                _st3, rf3 = step0b_fast_gptq.apply_gptq_layerwise(
                    m_q3, calib_ids, bits=3, gsize=128, dev="cuda:0", batch_size=2, compute_radflip_hessian=True, rad_seed=rad_seed
                )
            seeds_step0b_gptq = list(seed_log)

            # 4. pilot_run_orchestrator._apply_gptq_2pass_batched(..., alpha_star=0.5)
            seed_log.clear()
            m_q4 = make_model(1.0)
            with mock.patch.object(pilot_run_orchestrator, "_gptq_quant_matrix_fast", side_effect=fake_gptq_fast):
                pilot_run_orchestrator._apply_gptq_2pass_batched(
                    m_q4, calib_ids, bits=3, gsize=128, batch_size=2, dev="cuda:0", rad_seed=rad_seed, alpha_star=0.5
                )
            seeds_pilot_gptq = list(seed_log)

        self.assertEqual(seeds_step0b_rad, expected_all)
        self.assertEqual(seeds_pilot_rad, expected_all)
        self.assertEqual(seeds_step0b_gptq, expected_all)
        self.assertEqual(seeds_pilot_gptq, expected_all)

        # Spot-check layers 0, 1, 35 across all 7 projections (0..6) and bit-for-bit weight parity
        for li in (0, 1, 35):
            lo, hi = li * 7, (li + 1) * 7
            layer_expected = [rad_seed + li * 100 + p for p in range(7)]
            self.assertEqual(seeds_step0b_rad[lo:hi], layer_expected)
            self.assertEqual(seeds_pilot_rad[lo:hi], layer_expected)
            self.assertEqual(seeds_step0b_gptq[lo:hi], layer_expected)
            self.assertEqual(seeds_pilot_gptq[lo:hi], layer_expected)
            for pname in step0b_fast_gptq.PROJ_NAMES:
                w1 = step0b_fast_gptq._get_submod(m_q1.model.layers[li], pname).weight.data._data
                w2 = step0b_fast_gptq._get_submod(m_q2.model.layers[li], pname).weight.data._data
                self.assertEqual(w1, w2, msg=f"RadFlip weight mismatch at layer {li} proj {pname}")
                self.assertIn((li, pname), rf3["deltas"])

    def test_eval_ppl_and_kl_deletes_logits_q_before_log_p_0_and_uv_cu130(self):
        # 1. Runtime & AST verification that eval_ppl_and_kl deletes logits_q before loading log_p_0
        src = (ROOT / "step0b_fast_gptq.py").read_text(encoding="utf8")
        tree = ast.parse(src, filename="step0b_fast_gptq.py")
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eval_ppl_and_kl"
        )
        fn_src = ast.get_source_segment(src, fn_node)
        self.assertIsNotNone(fn_src)
        self.assertLess(fn_src.index("del logits_q"), fn_src.index("log_p_0 ="))

        events = []

        class TrackedLogits:
            def __init__(self, tag):
                self.tag = tag

            def __getitem__(self, _idx):
                return self

            def float(self):
                return self

            def __del__(self):
                events.append(f"del_{self.tag}")

        class DummyTensor:
            def __init__(self, shape=(1, 4)):
                self.shape = shape

            def __getitem__(self, _idx):
                return self

            def to(self, _dev):
                return self

            def reshape(self, *_args):
                return self

            def numel(self):
                return 3

        class DummyCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.inference_mode = lambda: DummyCtx()
        fake_torch.isfinite = lambda _x: types.SimpleNamespace(all=lambda: True)
        fake_F = types.ModuleType("torch.nn.functional")

        def fake_log_softmax(x, dim=-1):
            events.append(f"log_softmax_{x.tag}")
            return DummyTensor((1, 3, 10))

        fake_F.log_softmax = fake_log_softmax
        fake_F.nll_loss = lambda *a, **kw: types.SimpleNamespace(item=lambda: 1.5)
        fake_F.kl_div = lambda *a, **kw: types.SimpleNamespace(item=lambda: 0.3)
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.functional = fake_F
        fake_torch.nn = fake_nn

        def cand_model(input_ids=None, use_cache=False):
            events.append("call_cand")
            return types.SimpleNamespace(logits=TrackedLogits("logits_q"))

        def ref_model(input_ids=None, use_cache=False):
            events.append("call_ref")
            return types.SimpleNamespace(logits=TrackedLogits("logits_0"))

        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch, "torch.nn": fake_nn, "torch.nn.functional": fake_F},
        ):
            res = step0b_fast_gptq.eval_ppl_and_kl(cand_model, ref_model, DummyTensor((1, 4)), batch_size=1)

        self.assertEqual(res["tokens"], 3)
        self.assertIn("del_logits_q", events)
        self.assertIn("call_ref", events)
        self.assertLess(events.index("del_logits_q"), events.index("call_ref"))

        # 2. Verify install_vllm() uv_cmd includes https://download.pytorch.org/whl/cu130
        captured_cmds = []

        def fake_run(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            return types.SimpleNamespace(returncode=0, stdout="2.11.0 2 0.26.0 5.20.2\n", stderr="")

        with mock.patch.object(step0b_fast_gptq.shutil, "which", return_value="/usr/local/bin/uv"), \
             mock.patch.object(step0b_fast_gptq.subprocess, "run", side_effect=fake_run):
            install_meta = step0b_fast_gptq.install_vllm()

        self.assertTrue(install_meta["used_uv"])
        uv_cmds = [c for c in captured_cmds if c and c[0] == "/usr/local/bin/uv"]
        self.assertEqual(len(uv_cmds), 1)
        uv_cmd = uv_cmds[0]
        self.assertIn("https://download.pytorch.org/whl/cu130", uv_cmd)
        self.assertIn("https://wheels.vllm.ai/0.26.0/cu130", uv_cmd)
        self.assertIn("--torch-backend=cu130", uv_cmd)


if __name__ == "__main__":
    unittest.main()
