"""Numerical verification for Topic 04: Mamba-2 (State Space Duality / SSD).

Verifies to float64 precision (atol=1e-10) every Einstein-notation identity on
mamba2/matrix_vs_tensor_mamba2.html:
  1. Mamba-2 SSD 3-way equivalence: sequential recurrence == quadratic masked
     attention == chunkwise SSD (intra-chunk GEMM + inter-chunk state scan).
  2. L = 4, Q = 2 off-diagonal rank-1 decay factorization check.
  3. Log-space cumulative decay stability (avoids 0/0 underflow at small alpha).
  4. Chunkwise backward adjoint equivalence vs. PyTorch autograd.
"""

import torch


def build_decay_mask(alpha: torch.Tensor) -> torch.Tensor:
    """Build causal 1-semiseparable mask M[..., i, j] = prod_{m=j+1..i} alpha_m (j <= i)."""
    log_a = torch.log(alpha)
    cs = torch.cumsum(log_a, dim=-1)
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    L = alpha.shape[-1]
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=alpha.device))
    diff = diff.masked_fill(~causal, float("-inf"))
    return torch.exp(diff)


def verify_mamba2_ssd_three_ways() -> None:
    """Verify Pure Recurrence == Quadratic Masked Attention == Chunkwise SSD."""
    torch.manual_seed(0)
    B, H, N_c, Q_sz, D_k, D_v = 2, 3, 4, 8, 16, 12
    L = N_c * Q_sz

    Q = torch.randn(B, H, L, D_k, dtype=torch.float64)
    K = torch.randn(B, H, L, D_k, dtype=torch.float64)
    V = torch.randn(B, H, L, D_v, dtype=torch.float64)
    alpha = torch.empty(B, H, L, dtype=torch.float64).uniform_(0.5, 0.99)

    # 1. Pure Recurrence (Q = 1): O(L * D_k * D_v), L sequential steps
    S = torch.zeros(B, H, D_k, D_v, dtype=torch.float64)
    O_rec_list = []
    for i in range(L):
        S = torch.einsum("bh,bhkd->bhkd", alpha[:, :, i], S) + torch.einsum(
            "bhk,bhd->bhkd", K[:, :, i], V[:, :, i]
        )
        O_rec_list.append(torch.einsum("bhk,bhkd->bhd", Q[:, :, i], S))
    O_rec = torch.stack(O_rec_list, dim=2)
    S_final_rec = S

    # 2. Quadratic Masked Attention (Q = L): O(L^2 * (D_k + D_v)), 1 parallel step
    M = build_decay_mask(alpha)
    A = torch.einsum("bhij,bhik,bhjk->bhij", M, Q, K)
    O_quad = torch.einsum("bhij,bhjd->bhid", A, V)

    # 3. Chunkwise SSD: split i -> (c, t), j -> (c', s)
    Q_c = Q.view(B, H, N_c, Q_sz, D_k)
    K_c = K.view(B, H, N_c, Q_sz, D_k)
    V_c = V.view(B, H, N_c, Q_sz, D_v)
    a_c = alpha.view(B, H, N_c, Q_sz)

    log_gamma = torch.cumsum(torch.log(a_c), dim=-1)
    gamma = torch.exp(log_gamma)
    Gamma = gamma[..., -1]

    diff_intra = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
    causal_q = torch.tril(torch.ones(Q_sz, Q_sz, dtype=torch.bool))
    M_intra = torch.exp(diff_intra.masked_fill(~causal_q, float("-inf")))

    # Stage 1 (parallel GEMMs): Intra-chunk quadratic attention
    O_intra = torch.einsum("bhcts,bhctk,bhcsk,bhcsd->bhctd", M_intra, Q_c, K_c, V_c)

    # Stage 2 (parallel GEMMs): Per-chunk state increments Delta S_{ckd}
    decay_to_end = torch.exp(log_gamma[..., -1:] - log_gamma)
    dS = torch.einsum("bhcs,bhcsk,bhcsd->bhckd", decay_to_end, K_c, V_c)

    # Stage 3 (short N_c-step scan): Inter-chunk state passing
    S_prev = torch.zeros(B, H, N_c, D_k, D_v, dtype=torch.float64)
    state = torch.zeros(B, H, D_k, D_v, dtype=torch.float64)
    for c in range(N_c):
        S_prev[:, :, c] = state
        state = torch.einsum("bh,bhkd->bhkd", Gamma[:, :, c], state) + dS[:, :, c]
    S_final_chunk = state

    # Stage 4 (parallel GEMMs): Inter-chunk output readout
    O_inter = torch.einsum("bhct,bhctk,bhckd->bhctd", gamma, Q_c, S_prev)

    O_chunk = (O_intra + O_inter).reshape(B, H, L, D_v)

    assert torch.allclose(O_rec, O_quad, atol=1e-10)
    assert torch.allclose(O_rec, O_chunk, atol=1e-10)
    assert torch.allclose(S_final_rec, S_final_chunk, atol=1e-10)
    print(
        f"✓ Mamba-2 SSD 3-way equivalence verified "
        f"(max err: {(O_rec - O_chunk).abs().max().item():.2e})"
    )


def verify_l4_q2_rank1_block() -> None:
    """Verify the L=4, Q=2 worked example's bottom-left off-diagonal rank-1 factorization."""
    a1, a2, a3, a4 = 0.7, 0.8, 0.9, 0.6
    alpha = torch.tensor([a1, a2, a3, a4], dtype=torch.float64)
    M = build_decay_mask(alpha)
    bottom_left = M[2:, :2]
    col = torch.tensor([a3, a4 * a3], dtype=torch.float64)
    row = torch.tensor([a2, 1.0], dtype=torch.float64)
    rank1 = torch.einsum("t,s->ts", col, row)
    assert torch.allclose(bottom_left, rank1, atol=1e-14)
    print(
        f"✓ L=4, Q=2 off-diagonal rank-1 block verified "
        f"(max err: {(bottom_left - rank1).abs().max().item():.2e})"
    )


def verify_log_space_stability() -> None:
    """Demonstrate naive cumprod division hits NaN in float16 while log-space stays finite."""
    alpha_f16 = torch.full((64,), 0.5, dtype=torch.float16)
    naive_gamma = torch.cumprod(alpha_f16, dim=-1)
    naive_ratio = naive_gamma.unsqueeze(-1) / naive_gamma.unsqueeze(-2)
    assert torch.isnan(naive_ratio).any(), "Expected NaN from 0/0 underflow in float16"

    # Stable log-space computation in float32 (standard kernel practice)
    log_g = torch.cumsum(torch.log(alpha_f16.float()), dim=-1)
    diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)
    causal = torch.tril(torch.ones(64, 64, dtype=torch.bool))
    stable_M = torch.exp(diff.masked_fill(~causal, float("-inf")))
    assert torch.isfinite(stable_M).all()
    assert torch.allclose(torch.diag(stable_M), torch.ones(64))
    print("✓ Log-space decay stability verified (naive fp16 cumprod -> NaN; log-space -> finite)")


def verify_chunkwise_backward_adjoint() -> None:
    """Verify reverse chunkwise adjoint scan for Mamba-2 SSD vs. torch.autograd."""
    torch.manual_seed(99)
    B, H, N_c, Q_sz, D_k, D_v = 2, 2, 4, 6, 8, 6
    Q_c = torch.randn(B, H, N_c, Q_sz, D_k, dtype=torch.float64, requires_grad=True)
    K_c = torch.randn(B, H, N_c, Q_sz, D_k, dtype=torch.float64, requires_grad=True)
    V_c = torch.randn(B, H, N_c, Q_sz, D_v, dtype=torch.float64, requires_grad=True)
    a_c = torch.empty(B, H, N_c, Q_sz, dtype=torch.float64).uniform_(0.6, 0.98)

    log_gamma = torch.cumsum(torch.log(a_c), dim=-1)
    gamma = torch.exp(log_gamma)
    Gamma = gamma[..., -1]
    diff_intra = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
    causal_q = torch.tril(torch.ones(Q_sz, Q_sz, dtype=torch.bool))
    M_intra = torch.exp(diff_intra.masked_fill(~causal_q, float("-inf")))
    decay_to_end = torch.exp(log_gamma[..., -1:] - log_gamma)

    O_intra = torch.einsum("bhcts,bhctk,bhcsk,bhcsd->bhctd", M_intra, Q_c, K_c, V_c)
    dS = torch.einsum("bhcs,bhcsk,bhcsd->bhckd", decay_to_end, K_c, V_c)
    states = []
    state = torch.zeros(B, H, D_k, D_v, dtype=torch.float64)
    for c in range(N_c):
        states.append(state)
        state = torch.einsum("bh,bhkd->bhkd", Gamma[:, :, c], state) + dS[:, :, c]
    S_prev = torch.stack(states, dim=2)
    O_inter = torch.einsum("bhct,bhctk,bhckd->bhctd", gamma, Q_c, S_prev)
    O = O_intra + O_inter

    O_bar = torch.randn_like(O)
    loss = (O * O_bar).sum()
    Q_bar_auto, K_bar_auto, V_bar_auto = torch.autograd.grad(loss, (Q_c, K_c, V_c))

    # Reverse N_c-step adjoint scan
    dS_bar = torch.zeros_like(S_prev)
    S_prev_bar = torch.zeros_like(S_prev)
    s_next_bar = torch.zeros(B, H, D_k, D_v, dtype=torch.float64)
    for c in reversed(range(N_c)):
        dS_bar[:, :, c] = s_next_bar
        s_bar_c = torch.einsum("bh,bhkd->bhkd", Gamma[:, :, c], s_next_bar) + torch.einsum(
            "bht,bhtk,bhtd->bhkd", gamma[:, :, c], Q_c[:, :, c], O_bar[:, :, c]
        )
        S_prev_bar[:, :, c] = s_bar_c
        s_next_bar = s_bar_c

    # Zero-transpose 1-line index matching
    Q_bar = torch.einsum("bhcts,bhcsk,bhcsd,bhctd->bhctk", M_intra, K_c, V_c, O_bar) + torch.einsum(
        "bhct,bhckd,bhctd->bhctk", gamma, S_prev, O_bar
    )
    K_bar = torch.einsum("bhcts,bhctk,bhcsd,bhctd->bhcsk", M_intra, Q_c, V_c, O_bar) + torch.einsum(
        "bhcs,bhcsd,bhckd->bhcsk", decay_to_end, V_c, dS_bar
    )
    V_bar = torch.einsum("bhcts,bhctk,bhcsk,bhctd->bhcsd", M_intra, Q_c, K_c, O_bar) + torch.einsum(
        "bhcs,bhcsk,bhckd->bhcsd", decay_to_end, K_c, dS_bar
    )

    assert torch.allclose(Q_bar, Q_bar_auto, atol=1e-10)
    assert torch.allclose(K_bar, K_bar_auto, atol=1e-10)
    assert torch.allclose(V_bar, V_bar_auto, atol=1e-10)
    max_err = max(
        (Q_bar - Q_bar_auto).abs().max().item(),
        (K_bar - K_bar_auto).abs().max().item(),
        (V_bar - V_bar_auto).abs().max().item(),
    )
    print(f"✓ Chunkwise backward adjoint verified vs. autograd (max err: {max_err:.2e})")


if __name__ == "__main__":
    verify_mamba2_ssd_three_ways()
    verify_l4_q2_rank1_block()
    verify_log_space_stability()
    verify_chunkwise_backward_adjoint()
