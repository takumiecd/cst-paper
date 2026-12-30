# Paper Organization & Roadmap (v0.3 → v1.0)

English (canonical) | [日本語](ROADMAP.ja.md)

This document maps every section of `cst-paper` to its implementation in `torchcst` and audited experiment provenance in `cst-research`, and defines the exact drop-in slots prepared for the active 2B / 4B / 8B full-scratch LLM campaign.

## Ecosystem boundary

| Repository | Canonical responsibility |
|---|---|
| `takumiecd/cst-paper` | Bilingual LaTeX manuscript (`\bi{EN}{JA}`), 1-page-per-section layout, self-contained FP64 proofs (`proofs/check_theory.py`), publication figures (`figures/*.tex`). |
| `takumiecd/torchcst` | Public PyTorch modules (`CSTLinear`, `CSTAdam`), CUDA/Triton spectral execution (`nufft_weight_packed`, BF16-IO, dynamic FP8 `E4M3`), unit/oracle tests. |
| `takumiecd/cst-research` | Frozen study protocols, training runners, SHA256-verified result tables, CSVs, and reproducible verification scripts. |

## Manuscript structure and provenance map (v0.3, 20 pages)

| Page / Sec | File | Status | Source / Evidence Provenance |
|---:|---|---|---|
| 1 / Sec. 1 | `paper/theory.tex` | Complete | Framing, parameter budget table (`Dense 8D^2` vs `CST 10mD` vs `Thin Dense h=5m`). |
| 2–7 / Sec. 2–7 | `representation.tex`, `approximation.tex`, `coordinates.tex`, `width.tex`, `proofs/proof.tex`, `proofs/spectrum.tex` | Complete | Theorems 1–2, Propositions 1–3, Lemma 1; verified by `proofs/check_theory.py`. |
| 8–13 / Sec. 8–13 | `geometry.tex`, `penalty.tex`, `transport.tex`, `algorithm.tex`, `scaling.tex`, `response.tex` | Complete | Propositions 4–6, Algorithm 1, $K(D,m)$, two-point rule; verified by `proofs/check_optimizer.py --torchcst`. |
| 14 / Sec. 14 | `paper/density_law.tex` | Complete (audited) | Proposition 7 (`check_theory.py`); `cst-research` `9557b4e` (`eta_calibration_fanin_d512_4096.json` SHA256 `adfb9ae9...`, RTX 6000 Ada). |
| 15 / Sec. 15 | `paper/spectral_execution.tex` | Audited (SM120a+SM89 VRAM/Oracle + SM89 timing + 8B speed crossover); SM120a timing pending idle GPU | Proposition 8 (`check_theory.py`); `torchcst` PR #192 (`f3a592f7`, `sm120_audit_01` `e22659b9...`, `sm89_clean_audit_01` `f542ad91...`, `8b_all_mb16` `ed529492...` vs `8b_dense` `f0a99444...`). |
| 16 / Sec. 16 | `paper/empirical_calibration.tex` | Complete (audited) | `cst-research` `tp26` (`split-ffn-transfer-20261226`) & `tf26` (`split-ffn-thin-fast-20261226`, metadata SHA256 `0ec4c56c...`). |
| 17 / Sec. 17 | `paper/empirical_scaling.tex` + `figures/width_transfer.tex` | Complete (audited) | `cst-research` `fg26` (`342cd0d4...`), `fj26` (`a8dc5c1a...`), `fw26` (`4fea2859...`), `px26` (`72cdc54e...`). |
| 18 / Sec. 18 | `paper/empirical_modern_llm.tex` | Complete (audited pilot + penalty U-curve + $D=1024$ GQA transfer) | `cst-research` `feat/modern-all-cst-llm`: `p512` 100M (`6c32eefe...`, `cc77c1a2...`), `opt6_pen005` (`02224f16...`), `opt7_pen000` (`87d15217...`), `p1024_all_bestpen` (`3cedd4d5...`), FineWeb-Edu `0e0d2d75...`. |
| 19–20 / Sec. 19 + Refs | `paper/discussion.tex` + `paper/references.bib` | Complete (v0.3, 20 refs) | Related work (Monarch, ACDC, DCLS, LoRA, GaLore, $\mu$P, QuaRot, AdaShift, RAdam), explicit scope limits, full references. |

## Drop-in slots for v1.0 (active campaign — NOT yet included in v0.3)

No unmeasured numbers are entered in v0.3. Once audited on dedicated RTX 6000 Ada / idle RTX PRO 6000, the following additions elevate v0.3 directly to the v1.0 arXiv preprint:

1. **Zero-Free-Parameter `lr_rule=density` Verification ($D=512, 1024$ GQA — updates Sec. 18)**:
   - Currently running on dedicated RTX 6000 Ada (`ada_density_verify`, FineWeb-Edu, `packed_retain_fp8`, `5.85×` backbone compression at $D=1024$ GQA).
2. **New Section 19 (`paper/modern_llm_ladder.tex` + `figures/llm_scaling_ladder.tex`) — Full-Scratch 2B / 4B / 8B $O(D)$ vs $O(D^2)$ Modern All-CST Ladder**:
   - Source: `cst-research` branch `feat/modern-all-cst-llm` (`ladder2b`, `ladder4b`, `flagship8b`, FineWeb-Edu GPT-2 BPE).
   - Matched-token held-out validation CE / perplexity vs trainable backbone parameters proving linear $O(D)$ parameter scaling (`11.7× → 16.0× → 23.2×` backbone compression) against quadratic $O(D^2)$ Dense controls.
3. **Isolated SM120a Wall-Clock Throughput Table (updates Sec. 15) & Flagship 8B Continuation Appendix (v1.0)**:
   - Isolated RTX PRO 6000 (`util <= 5%`) timings across `2048`–`16384`, extended `flagship8b` FineWeb-Edu training, standard downstream evals, and open-weights release metadata.
