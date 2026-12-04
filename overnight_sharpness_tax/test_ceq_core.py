"""Unit tests for ceq_core.py (runs on local Python with or without torch!)."""
from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ceq_core


def pure_python_quant_e2m1(val: float, scale: float) -> float:
    u = val / scale
    idx = 0
    for m in ceq_core.E2M1_MIDPOINTS:
        if u >= m:
            idx += 1
        else:
            break
    return ceq_core.E2M1_VALUES[idx] * scale


class TestCEQCorePureMath(unittest.TestCase):
    def test_e2m1_codebook_and_midpoints(self):
        vals = ceq_core.E2M1_VALUES
        mids = ceq_core.E2M1_MIDPOINTS
        self.assertEqual(len(vals), 15)
        self.assertEqual(len(mids), 14)
        for i in range(14):
            self.assertAlmostEqual(mids[i], 0.5 * (vals[i] + vals[i + 1]), places=12)
        for v in vals:
            self.assertAlmostEqual(pure_python_quant_e2m1(v, 1.0), v, places=12)
            self.assertAlmostEqual(pure_python_quant_e2m1(v * 0.25, 0.25), v * 0.25, places=12)

    def test_cauchy_schwarz_ceq_strictly_beats_hadamard_on_anisotropic_fisher(self):
        """Prove numerically that g_j* = (F_j / M_j)^0.25 strictly beats standard Hadamard (g_j=1)."""
        d = 64
        # 4 sparse provenance/reasoning channels have 100x higher Fisher curvature F_j than bulk channels!
        F = [100.0 if j < 4 else 1.0 for j in range(d)]
        M = [1.0 for _ in range(d)]
        # Under Hadamard rotation + uniform-variance quantizer, total Fisher distortion is proportional to:
        # L(g) = (sum_k g_k^2 M_k) * (sum_j F_j / g_j^2)
        loss_hadamard = sum(M) * sum(F)
        g_star = [(F[j] / M[j]) ** 0.25 for j in range(d)]
        # Normalize geometric mean to 1 (invariant in L(g))
        geo = math.exp(sum(math.log(x) for x in g_star) / d)
        g_star = [min(4.0, max(0.25, x / geo)) for x in g_star]
        loss_ceq = sum((g_star[k] ** 2) * M[k] for k in range(d)) * sum(F[j] / (g_star[j] ** 2) for j in range(d))
        reduction_ratio = loss_hadamard / loss_ceq
        self.assertGreater(reduction_ratio, 2.5, f"Expected >2.5x Sharpness Tax reduction, got {reduction_ratio}")

    def test_symmetric_js_fisher_maximizes_at_conflict_boundary(self):
        """Verify midpoint q_bar = 0.5*(P^c + P^a) stays ~0.25 variance at conflict boundary where single-branch KL vanishes 500x!"""
        # Conflict boundary: clean puts 0.999 on y1, ablated puts 0.999 on y2
        pc = [0.999, 0.001]
        pa = [0.001, 0.999]
        dz = [1.0, -1.0]  # unit directional logit contrast
        # Single-branch p_c variance: Var_{y~pc}(dz)
        mean_c = sum(p * z for p, z in zip(pc, dz))
        var_single = sum(p * ((z - mean_c) ** 2) for p, z in zip(pc, dz))
        # Symmetric JS-Fisher midpoint variance: Var_{y~q_bar}(dz)
        q_bar = [0.5 * (a + b) for a, b in zip(pc, pa)]
        mean_js = sum(q * z for q, z in zip(q_bar, dz))
        var_js = sum(q * ((z - mean_js) ** 2) for q, z in zip(q_bar, dz))
        self.assertLess(var_single, 0.005)
        self.assertAlmostEqual(var_js, 1.0, places=5)
        self.assertGreater(var_js / var_single, 200.0)

    def test_theorem1_hadamard_smudging_and_ceq_dominates_both(self):
        """Theorem 1: when Cov(M, F) < 0, Hadamard is strictly worse than unrotated, while CEQ strictly beats BOTH!"""
        d = 64
        # Quiet high-Fisher provenance channels (small M_j, huge F_j) vs bulk channels (large M_j, small F_j)
        M = [0.25 if j < 8 else 4.0 for j in range(d)]
        F = [64.0 if j < 8 else 1.0 for j in range(d)]
        t_unrot = sum(m * f for m, f in zip(M, F))
        t_had = (sum(M) * sum(F)) / d
        t_ceq_opt = (sum(math.sqrt(m * f) for m, f in zip(M, F)) ** 2) / d
        self.assertGreater(t_had, t_unrot * 1.5, "Hadamard must smudge curvature worse than unrotated when Cov(M,F)<0")
        self.assertLess(t_ceq_opt, min(t_unrot, t_had) * 0.99, "CEQ must strictly dominate min(T_unrot, T_Had)")


@unittest.skipUnless(ceq_core.TORCH_AVAILABLE, "torch not installed on host")
class TestCEQCoreTorch(unittest.TestCase):
    def test_mxfp4_idempotency_and_gptq_beats_rtn(self):
        import torch
        from ptq_sota import paley_hadamard_matrix

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(42)
        W = torch.randn(32, 128, device=dev) * 0.4
        Q1 = ceq_core.quant_dequant_mxfp4_rtn_torch(W)
        Q2 = ceq_core.quant_dequant_mxfp4_rtn_torch(Q1)
        self.assertLess((Q1 - Q2).abs().max().item(), 1e-6)

        # Hadamard-rotated anisotropic input activation X_rot = (Z * s_x) @ R -> off-diagonal H_rot lets GPTQ crush RTN!
        hm = torch.tensor(paley_hadamard_matrix(128), dtype=torch.float32, device=dev) / math.sqrt(128.0)
        scales_x = torch.linspace(0.2, 5.0, 128, device=dev)
        X = (torch.randn(512, 128, device=dev) * scales_x.unsqueeze(0)) @ hm
        H = (2.0 / X.shape[0]) * (X.t() @ X)
        Q_gptq_list, _ = ceq_core.gptq_quant_stage_general_torch([W], H, quant_format="mxfp4")
        Q_gptq = Q_gptq_list[0]
        err_rtn = ((X @ (W - Q1).t()) ** 2).mean().item()
        err_gptq = ((X @ (W - Q_gptq).t()) ** 2).mean().item()
        self.assertLess(err_gptq, err_rtn * 0.70)

    def test_gqa_lossless_scale_absorption(self):
        import torch

        torch.manual_seed(7)
        num_kv, kv_rep, hd = 4, 4, 16
        d_in = num_kv * kv_rep * hd
        F_col = torch.rand(d_in) * 10.0 + 0.1
        W_o = torch.randn(64, d_in)
        g_kv, g_o = ceq_core.compute_ceq_stage_scale_torch(
            F_col, [W_o], alpha=0.25, max_scale=4.0, num_kv_heads=num_kv, kv_repeat=kv_rep, head_dim=hd
        )
        # Simulate V output [B, num_kv, hd] expanded across kv_rep -> [B, d_in]
        V_kv = torch.randn(8, num_kv * hd)
        V_exp = V_kv.view(8, num_kv, 1, hd).expand(8, num_kv, kv_rep, hd).reshape(8, d_in)
        Y_orig = V_exp @ W_o.t()
        V_kv_scaled = V_kv / g_kv.unsqueeze(0)
        V_exp_scaled = V_kv_scaled.view(8, num_kv, 1, hd).expand(8, num_kv, kv_rep, hd).reshape(8, d_in)
        W_o_scaled = W_o * g_o.unsqueeze(0)
        Y_new = V_exp_scaled @ W_o_scaled.t()
        self.assertLess((Y_orig - Y_new).abs().max().item(), 1e-5)

    def test_ceq_gptq_phi_metric_prevents_cholesky_cancellation(self):
        """Verify Phi*H_tilde*Phi fixes G^-1(G H^-1 G)G^-1 = H^-1 cancellation and beats QuaRot-GPTQ on MXFP4!"""
        import torch
        from ptq_sota import apply_kronecker_hadamard_torch, paley_hadamard_matrix

        torch.manual_seed(20261203)
        d_out, d_in = 48, 128
        act_std = torch.ones(d_in)
        act_std[:8] = 0.25
        act_std[8:16] = 4.0
        X = torch.randn(1024, d_in) * act_std.unsqueeze(0)
        H = (X.t() @ X) / X.shape[0]
        W = torch.randn(d_out, d_in) * 0.05

        sens = torch.ones(d_in)
        sens[:8] = 16.0
        sens[8:16] = 0.25
        Phi_true = torch.diag(torch.sqrt(sens))
        C_true = Phi_true @ H @ Phi_true
        F_col = torch.diag(C_true).clone()

        hm = torch.tensor(paley_hadamard_matrix(128), dtype=torch.float32) / math.sqrt(128.0)
        fmats = [hm]

        # Baseline QuaRot-MXFP4-GPTQ (g=1, unweighted H)
        W_rot_0 = apply_kronecker_hadamard_torch(W, fmats, transpose=False)
        H_rot_0 = apply_kronecker_hadamard_torch(apply_kronecker_hadamard_torch(H, fmats, False).t(), fmats, False).t()
        Q_rot_0, _ = ceq_core.gptq_quant_stage_general_torch([W_rot_0], 0.5 * (H_rot_0 + H_rot_0.t()), quant_format="mxfp4")
        W_eff_0 = apply_kronecker_hadamard_torch(Q_rot_0[0], fmats, transpose=True)
        D0 = W_eff_0 - W
        loss_quarot_gptq = float(torch.trace(D0 @ C_true @ D0.t()).item())

        # CEQ-MXFP4-GPTQ (g*=(F/M)^0.25 + Phi*H_tilde*Phi with beta=0.75)
        _, g = ceq_core.compute_ceq_stage_scale_torch(F_col, [W], alpha=0.25, max_scale=4.0)
        W_sc = W * g.unsqueeze(0)
        H_tilde = (H / g.unsqueeze(1)) / g.unsqueeze(0)
        h_orig_diag = (g * g) * torch.diag(H_tilde)
        h_rel = h_orig_diag / h_orig_diag.mean()
        f_rel = F_col / F_col.mean()
        c_rel = 0.25 * h_rel + 0.75 * f_rel
        phi = torch.sqrt(c_rel / h_rel.clamp(min=1e-3)).clamp(min=0.25, max=4.0)
        H_ceq = (phi.unsqueeze(1) * H_tilde) * phi.unsqueeze(0)

        W_rot_c = apply_kronecker_hadamard_torch(W_sc, fmats, transpose=False)
        H_rot_c = apply_kronecker_hadamard_torch(apply_kronecker_hadamard_torch(H_ceq, fmats, False).t(), fmats, False).t()
        Q_rot_c, _ = ceq_core.gptq_quant_stage_general_torch([W_rot_c], 0.5 * (H_rot_c + H_rot_c.t()), quant_format="mxfp4")
        W_eff_c = apply_kronecker_hadamard_torch(Q_rot_c[0], fmats, transpose=True) / g.unsqueeze(0)
        Dc = W_eff_c - W
        loss_ceq_gptq = float(torch.trace(Dc @ C_true @ Dc.t()).item())
        self.assertLess(loss_ceq_gptq, loss_quarot_gptq * 0.85)

    def test_theorem1_stage_audit_torch(self):
        import torch

        torch.manual_seed(42)
        d = 64
        W = torch.randn(32, d)
        # Quiet high-Fisher provenance channels (small norm, huge Fisher) vs bulk channels (large norm, small Fisher)
        W[:, :8] *= 0.2
        W[:, 8:] *= 2.0
        F = torch.ones(d)
        F[:8] = 800.0
        _, g = ceq_core.compute_ceq_stage_scale_torch(F, [W], alpha=0.25, max_scale=4.0)
        aud = ceq_core.compute_theorem1_stage_audit_torch(F, [W], g)
        self.assertLess(aud["corr_M_F"], -0.3)
        self.assertGreater(aud["had_over_unrot"], 10.0)
        self.assertGreater(aud["had_over_ceq_used"], 20.0)
        self.assertGreater(aud["unrot_over_ceq_opt"], 1.10)

    def test_streaming_grad_hooks_and_ref_hiddens_kl_exact_parity(self):
        import torch
        import torch.nn as nn
        import ptq_sota

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(1234)
        V, D, M = 64, 32, 48

        class _Out:
            def __init__(self, h, logits=None):
                self.last_hidden_state = h
                self.logits = logits

        class _TinyAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(D, D, bias=False)
                self.k_proj = nn.Linear(D, D, bias=False)
                self.v_proj = nn.Linear(D, D, bias=False)
                self.o_proj = nn.Linear(D, D, bias=False)

            def forward(self, x, attn_mask=None):
                q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
                scores = (q @ k.transpose(-1, -2)) / math.sqrt(D)
                L = x.shape[1]
                causal = torch.triu(torch.ones((L, L), dtype=torch.bool, device=x.device), diagonal=1)
                scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
                if attn_mask is not None:
                    scores = scores.masked_fill((attn_mask == 0).unsqueeze(1), -1e9)
                s = torch.softmax(scores, dim=-1)
                return self.o_proj(s @ v)

        class _TinyMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(D, M, bias=False)
                self.up_proj = nn.Linear(D, M, bias=False)
                self.down_proj = nn.Linear(M, D, bias=False)

            def forward(self, x):
                return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

        class _TinyLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _TinyAttn()
                self.mlp = _TinyMLP()

            def forward(self, x, attn_mask=None):
                x = x + 0.25 * self.self_attn(x, attn_mask=attn_mask)
                x = x + 0.25 * self.mlp(x)
                return x

        class _TinyBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(V, D)
                self.layers = nn.ModuleList([_TinyLayer(), _TinyLayer()])

            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
                h = self.embed_tokens(input_ids)
                for lyr in self.layers:
                    h = lyr(h, attn_mask=attention_mask)
                return _Out(h)

        class _TinyCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Cfg", (), {"use_cache": False, "attention_dropout": 0.0, "pad_token_id": 0})()
                self.model = _TinyBackbone()
                self.lm_head = nn.Linear(D, V, bias=False)

            def enable_input_require_grads(self):
                pass

            def gradient_checkpointing_enable(self, **kw):
                pass

            def gradient_checkpointing_disable(self):
                pass

            def forward(self, input_ids, use_cache=False):
                h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
                return _Out(h, logits=self.lm_head(h))

        m_ref = _TinyCausalLM().to(dev).float()
        traj = [torch.randint(0, V, (12,), dtype=torch.long) for _ in range(2)]
        pairs = [
            (torch.randint(0, V, (10,)).tolist(), torch.randint(0, V, (14,)).tolist(), 6, "prefix"),
            (torch.randint(0, V, (13,)).tolist(), torch.randint(0, V, (11,)).tolist(), 6, "premise"),
        ]
        t0, j0, _ = ceq_core.collect_symmetric_js_and_traj_fisher_columns(
            m_ref, traj, pairs, dev=dev, loss_scale=16.0, seed=77, streaming_grad_hooks=False
        )
        t1, j1, meta1 = ceq_core.collect_symmetric_js_and_traj_fisher_columns(
            m_ref, traj, pairs, dev=dev, loss_scale=16.0, seed=77, streaming_grad_hooks=True
        )
        self.assertTrue(meta1["streaming_grad_hooks"])
        for k in t0:
            self.assertLess((t0[k] - t1[k]).abs().max().item(), 1e-5, f"traj mismatch on {k}")
            self.assertLess((j0[k] - j1[k]).abs().max().item(), 1e-5, f"js mismatch on {k}")

        # Verify ref-hiddens single-model KL matches dual-model ptq_sota.eval_ppl_and_kl!
        chunks = torch.randint(0, V, (4, 16), dtype=torch.long)
        ref_h = ceq_core.capture_ref_hiddens_torch(m_ref, chunks, batch_size=2)
        m_cand = _TinyCausalLM().to(dev).float()
        m_cand.load_state_dict(m_ref.state_dict())
        with torch.no_grad():
            m_cand.model.layers[0].mlp.down_proj.weight.add_(0.05)
        r_dual = ptq_sota.eval_ppl_and_kl(m_cand, m_ref, chunks, batch_size=2, cand_dev=dev, ref_dev=dev)
        r_hid = ceq_core.eval_ppl_and_kl_from_ref_hiddens(m_cand, ref_h, chunks, batch_size=2, chunk_tok=5)
        self.assertAlmostEqual(r_dual["ppl"], r_hid["ppl"], places=3)
        self.assertAlmostEqual(r_dual["kl_nats"], r_hid["kl_nats"], places=4)
        self.assertEqual(r_dual["tokens"], r_hid["tokens"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
