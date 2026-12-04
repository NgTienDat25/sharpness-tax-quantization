import numpy as np

rng = np.random.default_rng(20261203)
d_out, d_in, n_tok = 64, 128, 2048

# Synthetic realistic LLM stage: heavy-tailed activations X, weights W, and downstream Jacobian J_out
# Suppose channels 0..7 are "quiet provenance channels": small activation std (0.2), HIGH downstream Jacobian sensitivity (10.0)!
act_std = np.ones(d_in)
act_std[:8] = 0.25
act_std[8:16] = 4.0  # outlier activation channels with low downstream sensitivity

# Correlated Gaussian activations X [n_tok, d_in]
Z_base = rng.standard_normal((n_tok, d_in))
mix = np.eye(d_in) + 0.25 * rng.standard_normal((d_in, d_in)) / np.sqrt(d_in)
X = (Z_base @ mix) * act_std[None, :]
H = (X.T @ X) / n_tok  # [d_in, d_in]

W = rng.standard_normal((d_out, d_in)) * 0.05

# Downstream sensitivity per channel: true loss L(Q) = E_x || (Q - W) x ||_{Lambda}^2?
# More generally, channel-dependent Jacobian sensitivity where channels 0..7 feed critical attention heads / circuits!
# True quadratic objective: J(Q) = tr((Q - W) C_true (Q - W)^T) where C_true = Phi_true H Phi_true
sens = np.ones(d_in)
sens[:8] = 16.0     # provenance / reasoning channels: 16x per-unit-output curvature!
sens[8:16] = 0.25   # syntactic outlier channels: 0.25x curvature!
Phi_true = np.diag(np.sqrt(sens))
C_true = Phi_true @ H @ Phi_true
F_col = np.diag(C_true).copy()  # What Symmetric JS-Fisher + Tunneling-Fisher measures!
M_col = (W ** 2).sum(axis=0)

# Sylvester Hadamard 128x128
H_mat = np.array([[1.0]])
while H_mat.shape[0] < d_in:
    H_mat = np.block([[H_mat, H_mat], [H_mat, -H_mat]])
R = H_mat / np.sqrt(d_in)

def rtn_quant(Mat, bits=4):
    maxq = (1 << bits) - 1
    xmin = np.minimum(Mat.min(axis=1, keepdims=True), 0.0)
    xmax = np.maximum(Mat.max(axis=1, keepdims=True), 0.0)
    sc = np.maximum((xmax - xmin) / maxq, 1e-8)
    z = np.round(-xmin / sc)
    q = np.clip(np.round(Mat / sc) + z, 0, maxq)
    return sc * (q - z)

def cholesky_gptq(Mat, H_in, bits=4):
    maxq = (1 << bits) - 1
    W_work = Mat.copy()
    n = H_in.shape[0]
    H_d = H_in + 0.01 * np.mean(np.diag(H_in)) * np.eye(n)
    Hinv = np.linalg.inv(H_d)
    # Upper cholesky of Hinv: U^T U = Hinv? Wait: in GPTQ, Hinv_U = cholesky(Hinv, upper=True) satisfies Hinv_U^T @ Hinv_U = Hinv?
    # Note torch.linalg.cholesky(A, upper=True) returns U such that U.T @ U = A!
    U = np.linalg.cholesky(Hinv).T
    Q = np.zeros_like(W_work)
    xmin = np.minimum(W_work.min(axis=1, keepdims=True), 0.0)
    xmax = np.maximum(W_work.max(axis=1, keepdims=True), 0.0)
    sc = np.maximum((xmax - xmin) / maxq, 1e-8)[:, 0]
    z = np.round(-xmin[:, 0] / sc)
    for j in range(n):
        w = W_work[:, j]
        q = sc * (np.clip(np.round(w / sc) + z, 0, maxq) - z)
        Q[:, j] = q
        err = (w - q) / U[j, j]
        if j + 1 < n:
            W_work[:, j+1:] -= err[:, None] * U[j, j+1:][None, :]
    return Q

def eval_loss(W_eff):
    D = W_eff - W
    loss_true = float(np.trace(D @ C_true @ D.T))
    loss_mse = float(np.trace(D @ H @ D.T))
    return loss_true, loss_mse

# 1. Hadamard + RTN
Q1 = rtn_quant(W @ R) @ R.T
# 2. CEQ + Hadamard + RTN
g = ((F_col / F_col.mean()) / (M_col / M_col.mean())) ** 0.25
g = np.clip(g / np.exp(np.mean(np.log(g))), 0.25, 4.0)
G = np.diag(g)
Ginv = np.diag(1.0 / g)
Q2 = rtn_quant(W @ G @ R) @ R.T @ Ginv

# 3. QuaRot + GPTQ(H)
H_rot = R.T @ H @ R
Q3 = cholesky_gptq(W @ R, H_rot) @ R.T

# 4. Old CEQ + GPTQ(Ginv H Ginv) [WITHOUT Phi metric!]
H_tilde_old = Ginv @ H @ Ginv
Q4 = cholesky_gptq(W @ G @ R, R.T @ H_tilde_old @ R) @ R.T @ Ginv

# 5. True CEQ + GPTQ(Ginv (Phi H Phi) Ginv) [WITH Correlation-Preserving Fisher Metric!]
phi_diag = np.sqrt((F_col / F_col.mean()) / np.maximum(np.diag(H) / np.mean(np.diag(H)), 1e-3))
phi_diag = np.clip(phi_diag, 0.25, 4.0)
Phi_est = np.diag(phi_diag)
H_ceq = Ginv @ (Phi_est @ H @ Phi_est) @ Ginv
Q5 = cholesky_gptq(W @ G @ R, R.T @ H_ceq @ R) @ R.T @ Ginv

for name, Qe in [
    ("1. Hadamard + RTN (QuaRot4/MXFP4)", Q1),
    ("2. CEQ + Hadamard + RTN (0-bit)",   Q2),
    ("3. Hadamard + GPTQ(H)",             Q3),
    ("4. Old CEQ + GPTQ(G^-1 H G^-1)",    Q4),
    ("5. True CEQ + GPTQ(Phi H Phi)",     Q5),
]:
    lt, lm = eval_loss(Qe)
    print(f"{name:36s} | True Fisher Loss = {lt:10.6f} | Raw Act MSE = {lm:10.6f}")
