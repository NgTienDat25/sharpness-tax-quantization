import numpy as np
from sim_ceq_algebra import W, H, R, C_true, F_col, M_col, g, G, Ginv, eval_loss, cholesky_gptq, rtn_quant

E2M1_VALS = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_MIDS = np.array([-5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])

def mxfp4_rtn(Mat):
    d_o, d_i = Mat.shape
    wb = Mat.reshape(d_o, d_i // 32, 32)
    amax = np.maximum(np.abs(wb).max(axis=-1, keepdims=True), 1e-12)
    ef = np.clip(np.floor(np.log2(amax)) - 2.0, -127, 127)
    best_q = None
    best_e = np.full((d_o, d_i // 32, 1), np.inf)
    for de in (-1.0, 0.0, 1.0):
        sc = np.exp2(np.clip(ef + de, -127, 127))
        idx = np.digitize(wb / sc, E2M1_MIDS, right=False)
        qc = E2M1_VALS[idx] * sc
        er = ((wb - qc) ** 2).sum(axis=-1, keepdims=True)
        m = er < best_e
        best_e = np.where(m, er, best_e)
        best_q = qc if best_q is None else np.where(m, qc, best_q)
    return best_q.reshape(d_o, d_i)

def mxfp4_gptq(Mat, H_in):
    W_work = Mat.copy()
    n = H_in.shape[0]
    H_d = H_in + 0.01 * np.mean(np.diag(H_in)) * np.eye(n)
    U = np.linalg.cholesky(np.linalg.inv(H_d)).T
    Q = np.zeros_like(W_work)
    sc = None
    for j in range(n):
        if j % 32 == 0:
            wg = W_work[:, j:j+32]
            amax = np.maximum(np.abs(wg).max(axis=-1, keepdims=True), 1e-12)
            ef = np.clip(np.floor(np.log2(amax)) - 2.0, -127, 127)
            best_sc = np.exp2(ef)
            best_e = np.full((wg.shape[0], 1), np.inf)
            for de in (-1.0, 0.0, 1.0):
                s_try = np.exp2(np.clip(ef + de, -127, 127))
                qc = E2M1_VALS[np.digitize(wg / s_try, E2M1_MIDS)] * s_try
                er = ((wg - qc) ** 2).sum(axis=-1, keepdims=True)
                m = er < best_e
                best_e = np.where(m, er, best_e)
                best_sc = np.where(m, s_try, best_sc)
            sc = best_sc[:, 0]
        w = W_work[:, j]
        q = E2M1_VALS[np.digitize(w / sc, E2M1_MIDS)] * sc
        Q[:, j] = q
        err = (w - q) / U[j, j]
        if j + 1 < n:
            W_work[:, j+1:] -= err[:, None] * U[j, j+1:][None, :]
    return Q

print("=== MXFP4 SIMULATION ===")
for name, Qe in [
    ("Hadamard_MXFP4 (RTN)", mxfp4_rtn(W @ R) @ R.T),
    ("CEQ_MXFP4_RTN (0-bit, NO GPTQ)", mxfp4_rtn(W @ G @ R) @ R.T @ Ginv),
    ("QuaRot_MXFP4_GPTQ (g=1, H)", mxfp4_gptq(W @ R, R.T @ H @ R) @ R.T),
]:
    lt, lm = eval_loss(Qe)
    print(f"{name:38s} | Fisher={lt:.6f} | ActMSE={lm:.6f}")

H_tilde = Ginv @ H @ Ginv
h_orig_rec = (g ** 2) * np.diag(H_tilde)
assert np.allclose(h_orig_rec, np.diag(H))

for beta in (0.0, 0.5, 0.75, 1.0):
    f_rel = F_col / F_col.mean()
    h_rel = h_orig_rec / h_orig_rec.mean()
    target_rel = (1.0 - beta) * h_rel + beta * f_rel
    phi = np.clip(np.sqrt(target_rel / np.maximum(h_rel, 1e-3)), 0.25, 4.0)
    Phi = np.diag(phi)
    # Also match g to target metric C_mix diag = target_rel!
    g_b = np.clip(((target_rel) / (M_col / M_col.mean())) ** 0.25, 0.25, 4.0)
    g_b = np.clip(g_b / np.exp(np.mean(np.log(g_b))), 0.25, 4.0)
    Gb, Gbinv = np.diag(g_b), np.diag(1.0 / g_b)
    H_tilde_b = Gbinv @ H @ Gbinv
    H_ceq_b = Phi @ H_tilde_b @ Phi
    Qb = mxfp4_gptq(W @ Gb @ R, R.T @ H_ceq_b @ R) @ R.T @ Gbinv
    lt, lm = eval_loss(Qb)
    print(f"CEQ_MXFP4_GPTQ (beta={beta:.2f})             | Fisher={lt:.6f} | ActMSE={lm:.6f}")
