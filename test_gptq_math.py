"""Pure-stdlib unit test verifying exact Frantar et al. (2022) Cholesky GPTQ block update,
RTN, Rademacher sign-flip, and Hessian cross-term identities before deploying to Kaggle GPU.
"""
import math, random


def cholesky_lower(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                v = A[i][i] - s
                assert v > 0, f"Not SPD at {i}: {v}"
                L[i][j] = math.sqrt(v)
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def matmul(A, B):
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]


def transpose(A):
    return [list(col) for col in zip(*A)]


def inv_lower(L):
    n = len(L)
    inv = [[0.0] * n for _ in range(n)]
    for i in range(n):
        inv[i][i] = 1.0 / L[i][i]
        for j in range(i):
            s = sum(L[i][k] * inv[k][j] for k in range(j, i))
            inv[i][j] = -s / L[i][i]
    return inv


def quant_dequant_vec(col, scale, zero, maxq):
    out = []
    for v, s, z in zip(col, scale, zero):
        q = max(0, min(maxq, round(v / s) + z))
        out.append(s * (q - z))
    return out


def group_params(W, g0, g1, maxq):
    scales, zeros = [], []
    for row in W:
        seg = row[g0:g1]
        xmin = min(0.0, min(seg))
        xmax = max(0.0, max(seg))
        s = max((xmax - xmin) / maxq, 1e-8)
        z = round(-xmin / s)
        scales.append(s)
        zeros.append(z)
    return scales, zeros


def rtn_quant(W, bits, gsize):
    maxq = (1 << bits) - 1
    m, n = len(W), len(W[0])
    Q = [[0.0] * n for _ in range(m)]
    for g0 in range(0, n, gsize):
        g1 = min(g0 + gsize, n)
        sc, zr = group_params(W, g0, g1, maxq)
        for j in range(g0, g1):
            col = quant_dequant_vec([W[i][j] for i in range(m)], sc, zr, maxq)
            for i in range(m):
                Q[i][j] = col[i]
    return Q


def gptq_quant(W_orig, H_orig, bits, gsize, bsize):
    maxq = (1 << bits) - 1
    m, n = len(W_orig), len(W_orig[0])
    W = [row[:] for row in W_orig]
    H = [row[:] for row in H_orig]
    mean_d = sum(H[i][i] for i in range(n)) / n
    for i in range(n):
        H[i][i] += 0.01 * mean_d
    L = cholesky_lower(H)
    Linv = inv_lower(L)
    Hinv = matmul(transpose(Linv), Linv)
    # Upper Cholesky of Hinv: Hinv = U^T U => U = cholesky_lower(Hinv)^T
    Hinv_U = transpose(cholesky_lower(Hinv))
    Q = [[0.0] * n for _ in range(m)]
    sc, zr = None, None
    for i1 in range(0, n, bsize):
        i2 = min(i1 + bsize, n)
        cnt = i2 - i1
        W1 = [W[r][i1:i2] for r in range(m)]
        Err1 = [[0.0] * cnt for _ in range(m)]
        for j in range(cnt):
            col_idx = i1 + j
            if col_idx % gsize == 0:
                # Recompute group params on CURRENT compensated weights W[:, col_idx : col_idx+gsize]
                # Sync updated W1 slice first!
                for r in range(m):
                    W[r][i1:i2] = W1[r]
                sc, zr = group_params(W, col_idx, min(col_idx + gsize, n), maxq)
            w = [W1[r][j] for r in range(m)]
            d = Hinv_U[col_idx][col_idx]
            q = quant_dequant_vec(w, sc, zr, maxq)
            for r in range(m):
                Q[r][col_idx] = q[r]
                err = (w[r] - q[r]) / d
                Err1[r][j] = err
                for k in range(j, cnt):
                    W1[r][k] -= err * Hinv_U[col_idx][i1 + k]
        # Propagate block error to remaining columns i2..n
        if i2 < n:
            H_block = [Hinv_U[i1 + t][i2:n] for t in range(cnt)]
            upd = matmul(Err1, H_block)
            for r in range(m):
                for t in range(n - i2):
                    W[r][i2 + t] -= upd[r][t]
    return Q


def quad_loss(Q, W, H):
    m, n = len(W), len(W[0])
    E = [[Q[i][j] - W[i][j] for j in range(n)] for i in range(m)]
    EH = matmul(E, H)
    full = sum(EH[i][j] * E[i][j] for i in range(m) for j in range(n))
    diag = sum(E[i][j] * E[i][j] * H[j][j] for i in range(m) for j in range(n))
    return full, diag, diag - full


def main():
    rng = random.Random(42)
    m, n, ns = 12, 16, 128
    # Strongly correlated inputs X so off-diagonal Hessian compensation matters!
    X = []
    for _ in range(ns):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        row = [0.85 * z1 + 0.3 * z2 + 0.25 * rng.gauss(0, 1) for _ in range(n)]
        X.append(row)
    H = [[2.0 / ns * sum(X[t][i] * X[t][j] for t in range(ns)) for j in range(n)] for i in range(n)]
    W = [[rng.gauss(0, 0.2) for _ in range(n)] for _ in range(m)]

    for bits in (4, 3):
        Q_rtn = rtn_quant(W, bits, gsize=8)
        Q_gptq = gptq_quant(W, H, bits, gsize=8, bsize=4)
        f_r, d_r, c_r = quad_loss(Q_rtn, W, H)
        f_g, d_g, c_g = quad_loss(Q_gptq, W, H)
        # Empirical Rademacher sign-flip on GPTQ error
        rad_fulls = []
        for s in range(20):
            r2 = random.Random(100 + s)
            Q_rad = [[W[i][j] + (1 if r2.random() < 0.5 else -1) * (Q_gptq[i][j] - W[i][j]) for j in range(n)] for i in range(m)]
            rad_fulls.append(quad_loss(Q_rad, W, H)[0])
        mean_rad = sum(rad_fulls) / len(rad_fulls)
        print(f"bits={bits}: RTN_quad={f_r:.6f} | GPTQ_quad={f_g:.6f} (ratio={f_g/f_r:.3f}) | GPTQ_diag={d_g:.6f} | cross={c_g:.6f} | mean_RadFlip_quad={mean_rad:.6f}")
        assert f_g < f_r, f"GPTQ failed to beat RTN at {bits}-bit!"
        assert c_g > 0, "Expected positive cross-term on correlated Hessian!"
        assert abs(mean_rad - d_g) / d_g < 0.25, "Rademacher expectation should track tr(E diag(H) E^T)!"
    print("ALL GPTQ + RADEMACHER MATH ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
