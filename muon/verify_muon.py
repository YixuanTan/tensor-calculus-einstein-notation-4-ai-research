"""
Numerical verification of all tensor identities for Topic 06:
Muon / Shampoo / K-FAC — Kronecker Factorization of 4th-Order Curvature Tensors.

Verifies:
  1. Showdown 1: 4th-order Kronecker contraction via torch.einsum vs.
     row-major and column-major vec() identities (exposing the classic L/R swap trap).
  2. Showdown 2a: K-FAC 4th-order empirical Fisher factorization F_{kdk'd'} = A_{kk'} S_{dd'}
     (exact when activations X and backprop gradients dY are independent).
  3. Showdown 2b: Shampoo -1/4 exponent identity — single-step L^{-1/4} G R^{-1/4}
     equals the exact polar factor U V^T (and (G G^T)^{-1/2} G) to machine precision.
  4. Showdown 4: Newton-Schulz 5-step quintic iteration (Muon) vs. classic cubic iteration,
     verifying that the matrix polynomial equals the 1D scalar map on singular values
     and reporting BF16 Tensor Core accuracy.
"""

import torch


def verify_showdown_1_kronecker_contraction():
    print("=" * 72)
    print("Showdown 1: 4th-Order Curvature Tensor & Kronecker Contraction")
    print("=" * 72)
    torch.manual_seed(42)
    D_in, D_out = 6, 8

    # Construct symmetric positive definite L (D_in x D_in) and R (D_out x D_out)
    A = torch.randn(D_in, D_in, dtype=torch.float64)
    B = torch.randn(D_out, D_out, dtype=torch.float64)
    L = A @ A.T + torch.eye(D_in, dtype=torch.float64)
    R = B @ B.T + torch.eye(D_out, dtype=torch.float64)
    G = torch.randn(D_in, D_out, dtype=torch.float64)

    # 1. Einstein index notation (explicit 4th-order tensor H_{k d k' d'} = L_{k k'} R_{d d'})
    H_4d = torch.einsum("ac,bd->abcd", L, R)
    out_4d = torch.einsum("abcd,cd->ab", H_4d, G)

    # 2. Factored Einstein contraction (never materializes D^4 tensor!)
    out_factored = torch.einsum("ac,cd,bd->ab", L, G, R)

    # 3. Matrix formula: L @ G @ R.T
    out_mat = L @ G @ R.T

    # 4. Row-major vec() (PyTorch default .reshape(-1)): (L ⊗ R) vec_row(G)
    out_kron_row = (torch.kron(L, R) @ G.reshape(-1)).reshape(D_in, D_out)

    # 5. Column-major vec() (textbook math): (R ⊗ L) vec_col(G)
    #    Note that column-major flatten of G is G.T.reshape(-1)
    out_kron_col = (torch.kron(R, L) @ G.T.reshape(-1)).reshape(D_out, D_in).T

    # 6. The classic bug: using textbook (R ⊗ L) with PyTorch row-major reshape(-1)!
    buggy_kron = (torch.kron(R, L) @ G.reshape(-1)).reshape(D_in, D_out)

    assert torch.allclose(out_4d, out_factored, atol=1e-12)
    assert torch.allclose(out_4d, out_mat, atol=1e-12)
    assert torch.allclose(out_4d, out_kron_row, atol=1e-12)
    assert torch.allclose(out_4d, out_kron_col, atol=1e-12)

    print(f"  Max diff (4D H vs factored einsum):     {(out_4d - out_factored).abs().max():.2e}")
    print(f"  Max diff (factored einsum vs L G R^T):  {(out_factored - out_mat).abs().max():.2e}")
    print(f"  Max diff (row-major L⊗R vs einsum):     {(out_kron_row - out_factored).abs().max():.2e}")
    print(f"  Max diff (col-major R⊗L vs einsum):     {(out_kron_col - out_factored).abs().max():.2e}")
    print(f"  Buggy mix (textbook R⊗L + row-major):   {(buggy_kron - out_factored).abs().max():.2e}  <-- FAILS as expected!")

    # Verify inverse contraction: (H^{-1})_{kdk'd'} G_{k'd'} = L^{-1}_{kk'} G_{k'd'} R^{-1}_{dd'}
    L_inv = torch.linalg.inv(L)
    R_inv = torch.linalg.inv(R)
    H_mat_inv = torch.linalg.inv(torch.kron(L, R))
    inv_via_4d = (H_mat_inv @ G.reshape(-1)).reshape(D_in, D_out)
    inv_via_einsum = torch.einsum("ac,cd,bd->ab", L_inv, G, R_inv)
    assert torch.allclose(inv_via_4d, inv_via_einsum, atol=1e-12)
    print(f"  Max diff (H^-1 G vs L^-1 G R^-1):       {(inv_via_4d - inv_via_einsum).abs().max():.2e}")
    print("  [PASS] Showdown 1 verified!\n")


def verify_showdown_2_kfac_and_shampoo():
    print("=" * 72)
    print("Showdown 2: K-FAC Factorization & Shampoo -1/4 Polar Factor Identity")
    print("=" * 72)
    torch.manual_seed(7)

    # --- Part A: K-FAC exactness under independence ---
    D_in, D_out = 5, 4
    N = 20000
    # Independent zero-mean Gaussians with non-trivial covariances
    C_x = torch.randn(D_in, D_in, dtype=torch.float64)
    C_y = torch.randn(D_out, D_out, dtype=torch.float64)
    X = torch.randn(N, D_in, dtype=torch.float64) @ C_x.T
    dY = torch.randn(N, D_out, dtype=torch.float64) @ C_y.T

    # Per-sample gradients G_{nkd} = X_{nk} dY_{nd}
    G_samples = torch.einsum("nk,nd->nkd", X, dY)
    F_exact = torch.einsum("nkd,nab->kdab", G_samples, G_samples) / N

    A_cov = torch.einsum("nk,na->ka", X, X) / N
    S_cov = torch.einsum("nd,nb->db", dY, dY) / N
    F_kfac = torch.einsum("ka,db->kdab", A_cov, S_cov)

    rel_err = (F_exact - F_kfac).norm() / F_exact.norm()
    print(f"  K-FAC Monte Carlo relative error (N={N}, independent X & dY): {rel_err:.4f}")
    assert rel_err < 0.03

    # --- Part B: Shampoo -1/4 single-step == Polar Factor U V^T ---
    D_in, D_out = 12, 16
    G = torch.randn(D_in, D_out, dtype=torch.float64)
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    polar_exact = U @ Vh  # U_{kr} V_{dr}

    # Shampoo left and right preconditioners (single step)
    L = torch.einsum("kd,ad->ka", G, G)  # G G^T  (D_in x D_in)
    R = torch.einsum("kd,kb->db", G, G)  # G^T G  (D_out x D_out)

    # Compute L^{-1/4} and R^{-1/4} via eigendecomposition (pinv-style for rank-deficient R when D_out > D_in)
    def sym_pow(M, power, eps=1e-12):
        eigvals, eigvecs = torch.linalg.eigh(M)
        powered = torch.where(eigvals > eps, eigvals.clamp(min=eps).pow(power), torch.zeros_like(eigvals))
        return (eigvecs * powered) @ eigvecs.T

    L_m14 = sym_pow(L, -0.25)
    R_m14 = sym_pow(R, -0.25)
    L_m12 = sym_pow(L, -0.5)

    shampoo_update = torch.einsum("ka,ab,db->kd", L_m14, G, R_m14)
    left_only_polar = torch.einsum("ka,ad->kd", L_m12, G)

    assert torch.allclose(shampoo_update, polar_exact, atol=1e-11)
    assert torch.allclose(left_only_polar, polar_exact, atol=1e-11)

    s_after = torch.linalg.svdvals(shampoo_update)
    print(f"  Max diff (L^-1/4 G R^-1/4 vs U V^T):    {(shampoo_update - polar_exact).abs().max():.2e}")
    print(f"  Max diff ((G G^T)^-1/2 G vs U V^T):     {(left_only_polar - polar_exact).abs().max():.2e}")
    print(f"  Singular values before Shampoo:         [{S.min():.3f}, ..., {S.max():.3f}]")
    print(f"  Singular values after  Shampoo (-1/4):  [{s_after.min():.6f}, ..., {s_after.max():.6f}]")
    print("  [PASS] Showdown 2 verified!\n")


def newton_schulz_steps(M, steps=5, coeffs=(3.4445, -4.7750, 2.0315)):
    a, b, c = coeffs
    X = M / (M.norm() + 1e-7)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    history = [torch.linalg.svdvals(X.float())]
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
        history.append(torch.linalg.svdvals(X.float()))
    if transposed:
        X = X.T
    return X, history


def verify_showdown_4_newton_schulz():
    print("=" * 72)
    print("Showdown 4: Newton-Schulz 5-Step Iteration (Matrix == 1D Scalar Map)")
    print("=" * 72)
    torch.manual_seed(0)
    D = 32

    # Build an ill-conditioned matrix with power-law singular values (kappa = 100)
    Q1, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))
    Q2, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))
    sigma_raw = torch.logspace(0, -2, D, dtype=torch.float64)  # 1.0 down to 0.01
    M = Q1 @ torch.diag(sigma_raw) @ Q2.T

    # 1. Verify exact equivalence between matrix polynomial and 1D scalar map phi(s) = a s + b s^3 + c s^5
    a, b, c = 3.4445, -4.7750, 2.0315
    X_muon, hist_muon = newton_schulz_steps(M, steps=5, coeffs=(a, b, c))

    s_1d = sigma_raw / (M.norm() + 1e-7)
    for _ in range(5):
        s_1d = a * s_1d + b * s_1d.pow(3) + c * s_1d.pow(5)
    X_from_1d = Q1 @ torch.diag(s_1d) @ Q2.T

    assert torch.allclose(X_muon, X_from_1d, atol=1e-12)
    print(f"  Max diff (Matrix NS-5 vs 1D scalar map): {(X_muon - X_from_1d).abs().max():.2e}")

    # 2. Compare Classic Cubic NS vs Muon Quintic NS over 5 steps
    _, hist_cubic = newton_schulz_steps(M, steps=5, coeffs=(1.5, -0.5, 0.0))

    print("\n  Singular value range [min, max] across 5 steps (initial kappa = 100):")
    print("  Step | Classic Cubic (1.5, -0.5, 0) | Muon Quintic (3.4445, -4.775, 2.0315)")
    print("  -----+------------------------------+--------------------------------------")
    for t in range(6):
        c_min, c_max = hist_cubic[t].min().item(), hist_cubic[t].max().item()
        m_min, m_max = hist_muon[t].min().item(), hist_muon[t].max().item()
        print(f"   t={t} | [{c_min:8.5f}, {c_max:8.5f}]         | [{m_min:8.5f}, {m_max:8.5f}]")

    # 3. Verify BF16 stability (the whole reason Muon flies on Tensor Cores)
    X_bf16, _ = newton_schulz_steps(M.to(torch.bfloat16), steps=5, coeffs=(a, b, c))
    bf16_rel_diff = (X_bf16.double() - X_muon).norm() / X_muon.norm()
    print(f"\n  BF16 vs FP64 relative Frobenius diff after 5 steps: {bf16_rel_diff:.4f}")
    assert bf16_rel_diff < 0.05
    print("  [PASS] Showdown 4 verified!\n")


def verify_bonus_3d_tensor_shampoo():
    print("=" * 72)
    print("Bonus: 3D Tensor Shampoo (N=3, exponent -1/(2N) = -1/6) via einsum")
    print("=" * 72)
    torch.manual_seed(123)
    E, D_in, D_out = 3, 4, 5
    G = torch.randn(E, D_in, D_out, dtype=torch.float64)

    # Mode-1, Mode-2, Mode-3 Gram matrices via einsum (contracting out the other two axes)
    L1 = torch.einsum("ekd,akd->ea", G, G) + 1e-6 * torch.eye(E, dtype=torch.float64)
    L2 = torch.einsum("ekd,ebd->kb", G, G) + 1e-6 * torch.eye(D_in, dtype=torch.float64)
    L3 = torch.einsum("ekd,ekc->dc", G, G) + 1e-6 * torch.eye(D_out, dtype=torch.float64)

    def sym_pow(M, power):
        vals, vecs = torch.linalg.eigh(M)
        return (vecs * vals.clamp(min=1e-12).pow(power)) @ vecs.T

    L1_p = sym_pow(L1, -1 / 6)
    L2_p = sym_pow(L2, -1 / 6)
    L3_p = sym_pow(L3, -1 / 6)

    # 1. Einstein notation (1 clean line, zero vec() or nested Kronecker!)
    out_einsum = torch.einsum("ea,kb,dc,abc->ekd", L1_p, L2_p, L3_p, G)

    # 2. Nested row-major Kronecker product: (L1 ⊗ L2 ⊗ L3) vec_row(G)
    K_3d = torch.kron(torch.kron(L1_p, L2_p), L3_p)
    out_kron = (K_3d @ G.reshape(-1)).reshape(E, D_in, D_out)

    assert torch.allclose(out_einsum, out_kron, atol=1e-12)
    print(f"  Max diff (3D einsum vs nested L1⊗L2⊗L3): {(out_einsum - out_kron).abs().max():.2e}")

    # 3. Verify scale invariance of -1/(2N) = -1/6: scaling G -> 10*G leaves update unchanged!
    scale = 10.0
    Gs = scale * G
    L1s = torch.einsum("ekd,akd->ea", Gs, Gs)
    L2s = torch.einsum("ekd,ebd->kb", Gs, Gs)
    L3s = torch.einsum("ekd,ekc->dc", Gs, Gs)
    L1_0 = torch.einsum("ekd,akd->ea", G, G)
    L2_0 = torch.einsum("ekd,ebd->kb", G, G)
    L3_0 = torch.einsum("ekd,ekc->dc", G, G)
    out_unscaled = torch.einsum("ea,kb,dc,abc->ekd", sym_pow(L1_0, -1 / 6), sym_pow(L2_0, -1 / 6), sym_pow(L3_0, -1 / 6), G)
    out_scaled = torch.einsum("ea,kb,dc,abc->ekd", sym_pow(L1s, -1 / 6), sym_pow(L2s, -1 / 6), sym_pow(L3s, -1 / 6), Gs)
    assert torch.allclose(out_unscaled, out_scaled, atol=1e-11)
    print(f"  Scale invariance check (G vs 10*G with -1/6): {(out_unscaled - out_scaled).abs().max():.2e}")
    print("  [PASS] Bonus 3D tensor Shampoo verified!\n")


if __name__ == "__main__":
    verify_showdown_1_kronecker_contraction()
    verify_showdown_2_kfac_and_shampoo()
    verify_showdown_4_newton_schulz()
    verify_bonus_3d_tensor_shampoo()
    print("ALL MUON / SHAMPOO / K-FAC IDENTITIES VERIFIED SUCCESSFULLY.")
