# Paper Organization & Roadmap (v0.3 → v1.0)

English (canonical) | [日本語](ROADMAP.ja.md)

This document maps every section of `cst-paper` to its implementation in `torchcst` and audited experiment provenance in `cst-research`, and defines the exact drop-in slots prepared for the active 2B / 4B / 8B full-scratch LLM campaign.

## Ecosystem boundary

| Repository | Canonical responsibility |
|---|---|
| `takumiecd/cst-paper` | Bilingual LaTeX manuscript (`\bi{EN}{JA}`), 1-page-per-section layout, self-contained FP64 proofs (`proofs/check_theory.py`), publication figures (`figures/*.tex`). |
| `takumiecd/torchcst` | Public PyTorch modules (`CSTLinear`, `CSTAdam`), CUDA/Triton spectral execution (`nufft_weight_packed`, BF16-IO, dynamic FP8 `E4M3`), unit/oracle tests. |
| `takumiecd/cst-research` | Frozen study protocols, training runners, SHA256-verified result tables, CSVs, and reproducible verification scripts. |

## Manuscript structure and provenance map (v0.3)

| Page / Sec | File | Status | Source / Evidence Provenance |
|---:|---|---|---|
| 1 / Sec. 1 | `paper/theory.tex` | Complete | Framing, parameter budget table (`Dense 8D^2` vs `CST 10mD` vs `Thin Dense h=5m`). |
| 2–7 / Sec. 2–7 | `representation.tex`, `approximation.tex`, `coordinates.tex`, `width.tex`, `proofs/proof.tex`, `proofs/spectrum.tex` | Complete | Theorems 1–2, Propositions 1–3, Lemma 1; verified by `proofs/check_theory.py`. |
| 8–13 / Sec. 8–13 | `geometry.tex`, `penalty.tex`, `transport.tex`, `algorithm.tex`, `scaling.tex`, `response.tex` | Complete | Propositions 4–6, Algorithm 1, $K(D,m)$, two-point rule; verified by `proofs/check_optimizer.py --torchcst`. |
| 14 / Sec. 14 | `paper/spectral_execution.tex` | Audited (VRAM + Oracle); timing pending idle GPU | Proposition 7 (`check_theory.py`); `torchcst` PR #192 (`f3a592f7`, `sm120_fp8_01`, 439/439 SM120a GPU tests, `sm120_audit_01.json` SHA256 `e22659b9...`). |
| 15 / Sec. 15 | `paper/empirical_calibration.tex` | Complete (audited) | `cst-research` `tp26` (`split-ffn-transfer-20261226`) & `tf26` (`split-ffn-thin-fast-20261226`, metadata SHA256 `0ec4c56c...`). |
| 16 / Sec. 16 | `paper/empirical_scaling.tex` + `figures/width_transfer.tex` | Complete (audited) | `cst-research` `fg26` (`342cd0d4...`), `fj26` (`a8dc5c1a...`), `fw26` (`4fea2859...`), `px26` (`72cdc54e...`). |
| 17 / Sec. 17 | `paper/discussion.tex` | Complete (v0.3) | Related work, explicit scope limits, active large-scale validation plan. |

## Drop-in slots for v1.0 (active campaign — NOT yet included in v0.3)

No unmeasured numbers are entered in v0.3. Once audited on an idle RTX PRO 6000 (SM120a), the following three additions elevate v0.3 to the full v1.0 preprint:

1. **Isolated SM120a Wall-Clock Throughput Table (updates Sec. 14)**:
   - Source: `torchcst` `sm120_fp8_wide_audit.py --skip-vram --iters 40` on idle RTX PRO 6000 (`util <= 5%`).
   - Compares Dense BF16 vs All-CST BF16-IO vs All-CST FP8 (`retain` and `noretain`) across `2048`, `3072`, `4096`, `12288`, `16384`.
2. **New Section 17 (`paper/modern_llm_ladder.tex` + `figures/llm_scaling_ladder.tex`) — Full-Scratch 2B / 4B / 8B $O(D)$ vs $O(D^2)$ Modern All-CST Ladder**:
   - Source: `cst-research` branch `feat/modern-all-cst-llm` (`modern_cst_llm.py`, `train_modern_cst_llm.py`, FineWeb-Edu GPT-2 BPE).
   - Architecture: RoPE + RMSNorm + QK-Norm + GQA + SwiGLU replacing all Attention ($Q,K,V,O$) and FFN (`gate/up/down`) projections.
   - Panel A (Pilot `D=512, 1024`): FP8 vs BF16 vs Dense parity + SwiGLU/GQA transfer validation.
   - Panel B (Scaling Ladder `ladder2b`, `ladder4b`, `flagship8b`): Matched-token validation loss vs trainable backbone parameters proving linear $O(D)$ parameter scaling (`13.5× → 17.6× → 21–24×` compression) against quadratic $O(D^2)$ Dense controls.
3. **Flagship 8B Full-Scratch Continuation & Public Weights Appendix (v1.0)**:
   - Extended FineWeb-Edu training of `flagship8b` on a single RTX PRO 6000 (`~10.7 GiB` peak without GC), standard downstream evals, and HuggingFace / GitHub open-weights release metadata.
