# Tensor Calculus and Einstein Notation for AI Research

A systematic collection of mathematical derivations and visual comparisons applying **Einstein notation tensor calculus** to modern deep learning architectures and hardware-aware operators.

---

## 🎯 Motivation

Traditional machine learning literature relies heavily on **matrix calculus** (whole-matrix transposes, traces, Hadamard products, and trace cyclic permutations). While suitable for shallow 2D operations, matrix calculus quickly becomes cumbersome, opaque, and error-prone when dealing with:
- Multi-dimensional attention tensors (batch, head, sequence, hidden dimension)
- Hardware memory hierarchy mappings (SRAM vs. HBM tiling)
- Backpropagation through nonlinear elementwise reductions and softmax

By contrast, **Einstein Notation Tensor Calculus** (used extensively in continuum mechanics and theoretical physics):
1. **Preserves Index Semantics**: Every index ($i, j, k, d$) has an invariant geometric/hardware meaning.
2. **Eliminates Ad-Hoc Rules**: Chain rules and product rules apply directly at the scalar component level; contractions occur naturally via repeated indices.
3. **Maps Directly to Kernels**: The index expression translates 1-to-1 into GPU thread indexing and loop scheduling (e.g. Triton, CUDA, CUTLASS).

---

## 📚 Topics & Repository Structure

### Topic 00: Foundations — Einstein Notation for AI & LLMs (`einstein_basics/`)
A 10-minute beginner's guide to Einstein notation for deep learning (3 minimal rules, Kronecker delta backpropagation, Linear Attention, and an open-source Agent Skill).

- **[English Blog Post (Web)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/einstein_basics/blog/einstein_notation_for_ai.html)** ([Markdown](einstein_basics/blog/einstein_notation_for_ai.md)): Complete walkthrough from 1D dot products to 4D attention and $\delta_{ij}$ differentiation.
- **[Interactive Slides & Playground (`einstein_notation_intro.html`)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/einstein_basics/einstein_notation_intro.html)**: Live interactive index highlighter, Kronecker delta visualizer, and Linear Attention complexity slider.
- **[1-Page Beginner's Cheatsheet (PDF)](einstein_basics/einstein_notation_cheatsheet.pdf)** ([Markdown](einstein_basics/einstein_notation_cheatsheet.md)): Printable landscape reference covering rules, Rosetta Stone, pitfalls, and Kronecker delta backprop.
- **[Agent Skill (`tensor-index-convention/SKILL.md`)](tensor-index-convention/SKILL.md)**: Drop-in skill for Claude Code / Cursor / Antigravity to make AI derive clean index notation & `torch.einsum`.

### Topic 01: FlashAttention Backward Pass (`flash_attention/`)
Complete mathematical derivation of the FlashAttention backward kernel, comparing standard matrix calculus against Einstein notation side by side.

- **[Interactive Visualizer (`matrix_vs_tensor_flash_attention.html`)](flash_attention/matrix_vs_tensor_flash_attention.html)**: Clean, horizontally-aligned side-by-side comparison with expandable intermediate steps and HBM/SRAM memory maps.

### Topic 02: Sparse Attention Backward Pass (`sparse_attention/`)
Interactive and mathematical comparison showing why $\bar{Q}$ sweeps rows (CSR), $\bar{K}/\bar{V}$ sweep columns (CSC), and how index notation reveals `atomicAdd` write conflicts hidden by matrix transposes.

- **[Interactive Row-vs-Column Visualizer (`sparse_attention_rows_vs_columns.html`)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/sparse_attention/sparse_attention_rows_vs_columns.html)**: Interactive $6 \times 6$ sparse mask grid demonstrating row sweeps (CSR), atomic write contention (`atomicAdd`), and lock-free column sweeps (CSC).

### Topic 03: DeepSeek Multi-Head Latent Attention (`mla/`)
Matrix calculus vs. Einstein notation derivation of MLA weight absorption ($W^{UK}$ absorbed into $W^Q$) and decoupled RoPE, shrinking the KV cache by 93.3%.

- **[Interactive Comparison (`matrix_vs_tensor_mla.html`)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/mla/matrix_vs_tensor_mla.html)** · **[Verification (`verify_mla_absorption.py`)](mla/verify_mla_absorption.py)**

### Topic 04: Mamba-2 & Structured State Space Duality (`mamba2/`)
Splitting the sequence axis $i \to (c, t)$ and moving parentheses to derive chunkwise SSD in one line, unifying linear attention and SSMs with constant state memory.

- **[Interactive Comparison (`matrix_vs_tensor_mamba2.html`)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/mamba2/matrix_vs_tensor_mamba2.html)** · **[Verification (`verify_mamba2_ssd.py`)](mamba2/verify_mamba2_ssd.py)**

### Topic 05: Gated DeltaNet & the WY Trick (`gated_deltanet/`)
Index-notation derivation of Gated DeltaNet's Householder-like key overwrite and chunkwise WY representation, solving independent $64\times 64$ lower-triangular systems on the SSD backbone.

- **[Interactive Comparison (`matrix_vs_tensor_gated_deltanet.html`)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/gated_deltanet/matrix_vs_tensor_gated_deltanet.html)**

### Topic 06: Muon, Shampoo & K-FAC — Second-Order Optimizers (`muon/`)
Factoring the 4th-order Hessian $H_{kdk'd'} \approx L_{kk'} R_{dd'}$ without $\operatorname{vec}(\cdot)$ or $\otimes$ flip traps, proving single-step Shampoo $= UV^\top$, unifying four generations of optimizers under one 4D tensor, and collapsing 5-step BF16 Newton–Schulz into a 1D singular-value map $\phi(\sigma)$.

- **[Interactive Comparison (`matrix_vs_tensor_muon.html`)](https://yixuantan.github.io/tensor-calculus-einstein-notation-4-ai-research/muon/matrix_vs_tensor_muon.html)** · **[Verification (`verify_muon.py`)](muon/verify_muon.py)**

---

## 🗺️ Series Roadmap

- [x] **00. Einstein Notation Foundations**: 3 rules, Kronecker delta $\delta_{ij}$ backprop, and Linear Attention.
- [x] **01. FlashAttention**: Exact backward pass, row reduction $D_i$, and on-chip SRAM lifecycle.
- [x] **02. Sparse Attention**: Masking $M_{ij}$, CSR vs. CSC schedules, and hardware write-conflict analysis.
- [x] **03. DeepSeek MLA**: Latent KV compression and weight absorption.
- [x] **04. Mamba-2 (SSD)**: Chunkwise duality via index splitting $i \to (c, t)$.
- [x] **05. Gated DeltaNet**: Delta rule key overwrite and chunkwise WY representation.
- [x] **06. Muon / Shampoo / K-FAC**: 4th-order curvature tensors, Kronecker factorization, and 5-step Newton–Schulz.

---

## 📄 License

MIT License.
