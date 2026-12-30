# Manuscript review · v0.3

[日本語](REVIEW.ja.md) · [Manuscript](pdf/cst.pdf) · [Roadmap](ROADMAP.md)

This is an author-side consistency and provenance audit. Independent mathematical and peer review remain open.

| Claim / Section | Check | Scope & Limit |
|---|---|---|
| Theorem 1 (Sec. 3) | Orthogonal change of basis and integral bound on the squared tail (`check_theory.py`). | Uniformity requires width-independent constants, including second moments for the block bound. |
| Proposition 2 (Sec. 4) | Input offset leaves at least one row misaligned; output rotation preserves column norms. | Comparator uses one shifted basis for the entire matrix. |
| Proposition 3 (Sec. 4) | Half-frequency window runs from index −1 through $2q-1$; triangular target has bounded inverse. | Count lower bound concerns exact recovery; error bound shrinks with width. |
| Theorem 2 & Lemma 1 (Sec. 5–7) | Degree-one projection has rank $\le h$ even with biases; degree-ten bound uses fifth and sixth Gram spectra (`D=8..128`). | Single Gaussian example; nonlinear constant is $7.75 \times 10^{-10}$; no training or generalization guarantee. |
| Proposition 4 (Sec. 8) | Autodiff recovers the diagonal metric for one atom, including at zero amplitude. | Cross-atom interactions are omitted; guarded transport is approximate. |
| Proposition 5 (Sec. 9) | Verified stationarity and perturbation equation relating local step to full Gram step. | Both models are linearized; neither implies loss descent or convergence. |
| Proposition 6 (Sec. 10) | Checked dual quadratic identity against orthogonal projection, including rank loss at either end. | Clipping breaks the exact identity. |
| Algorithm 1 (Sec. 11) | Matched 20 public `CSTAdam` transitions across all 4 penalty/transport combinations. | Setting $\lambda=0$ also switches RMS timing; fix RMS index to isolate penalty alone. |
| Sections 12–13 | Checked inverse retention, grouped response, and two-point calibration. | Transferring across widths assumes comparable response and $u \propto D^{-1/2}$. |
| Proposition 7 (Sec. 14) | FP64 autograd verification of directional match (`0.00e+00`–`4.44e-16`) & $\mu$P width cancellation (`check_theory.py`); SHA256-pinned empirical probe across $D=512..4096$ (`eta_calibration_fanin_d512_4096.json`, SHA256 `adfb9ae9...`). | Exact identity assumes isotropic unit-norm gradient projections; real neural gradients deviate by $\sim 5\%$–$10\%$. |
| Proposition 8 & Systems (Sec. 15) | FP64 check of $O_n^\top O_n = I_n$ and $WX = O_{n_o}^\top(\widehat W (O_{n_i} X))$ (`check_theory.py`); 439/439 SM120a GPU tests + FP64 oracle + peak VRAM on SM120a (`sm120_fp8_01`) and dedicated SM89 (`sm89_clean_audit_01`, SHA256 `f542ad91...`), plus single-48GB-Ada 8B full-training throughput crossover (`8b_all_mb16` `ed529492...` vs `8b_dense` `f0a99444...`). | Shared RTX PRO 6000 had 91–96% concurrent load during the SM120a audit; isolated SM120a throughput awaits an idle Blackwell GPU. |
| Initial transfer & thin controls (Sec. 16) | Audited `cst-research` studies `tp26` (`split-ffn-transfer-20261226`) and `tf26` (`split-ffn-thin-fast-20261226`), SHA256-verified CSVs. | Three-layer WikiText-103 raw byte decoder, 3 seeds, repeated validation slices; `tf26` changes width, representation, init, and optimizer together. |
| Wide transfer & precision (Sec. 17) | Audited `cst-research` studies `fg26`, `fj26`, `fw26` (`D=256..2048`) and `px26` (TF32/BF16 GEMMs, RTX 6000 Ada), SHA256-verified archives. | FFN-only replacement in a 3-layer byte decoder (7,680 updates); no test split touched. |
| Modern All-CST pilot, density & GQA (Sec. 18) | Audited FineWeb-Edu GPT-2 BPE `pilot512` (100M tok FP8 vs BF16-IO), role-free Proposition 7 + penalty U-curve (`opt6_pen005` `02224f16...`, `opt7_pen000` `87d15217...`), and zero-retuning $D=1024$ GQA transfer (`p1024_all_bestpen` `3cedd4d5...`), SHA256-pinned on RTX 6000 Ada. | Single seed (`42`) at $D=512,1024$; matched 2B / 4B / 8B $O(D)$ vs $O(D^2)$ scaling ladder is currently executing on Ada. |

## Reproducibility

- **CPU proofs (`make check`)**: Double precision (`float64`) covering coordinates, Gram spectra (`D=8..128`), Hermite coefficient $b_{10} = 0.00534497351366$, Proposition 7 density law & $\mu$P invariance, Proposition 8 real orthonormal spectral equivalence (`16×12`, `32×16`, `64×32`), local step, ideal transport, and calibration. With `--torchcst`, cross-checks Fourier factors, diagonal metric, guarded transport thresholds, and 20 public `CSTAdam` updates against `torchcst`.
- **Systems & empirical provenance**: Every table entry in Sections 14–18 traces to an exact `torchcst` commit/PR or `cst-research` registered study ID and SHA256-pinned JSON/CSV artifact listed in [ROADMAP.md](ROADMAP.md).

## Before public distribution

- Seek independent mathematical review of Theorems 1–2 and Propositions 1–8.
- Complete zero-parameter `lr_rule=density` GQA verification ($D=512, 1024$), the 2B / 4B / 8B Full-Scratch Modern All-CST FineWeb-Edu scaling ladder, and isolated SM120a latency benchmarking before finalizing v1.0.
- Confirm author details, license terms, and public artifact/checkpoint release links.
