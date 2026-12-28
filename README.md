# Split Fourier Atoms and CSTAdam for Wide Neural Networks

**Takumi Ishida** · Working draft v0.3 · [日本語](README.ja.md)

[English PDF](pdf/cst.pdf) · [Japanese PDF](pdf/cst-ja.pdf) · [Citation](CITATION.cff) · [Review notes](REVIEW.md) · [Roadmap](ROADMAP.md)

How much hidden width can a layer retain when trainable parameters scale linearly in width $D$ rather than quadratically?
A Split Fourier atom has a signed amplitude and a position and spectral angle on each axis.
With $mD$ atoms per projection, a width-$4D$ feed-forward block uses $10mD$ trainable scalars (versus $8D^2$ dense); a budget-matched bias-free dense block has width $5m$.

This draft unifies four components into one 20-page bilingual manuscript:
1. **Theory & Optimizer (Sections 1–14)**: Split Fourier representation, linear-budget approximation, coordinate/angle lower bounds, width separation for GELU, CSTAdam local geometry, guarded first-moment transport, two-point calibration, and **Proposition 7 (zero-free-parameter layer-local density law)** yielding $\mu$P width invariance with zero role-specific constants.
2. **Spectral Execution & Systems (Section 15)**: Real orthonormal half-frequency equivalence (**Proposition 8**), single-pass NUFFT synthesis up to $n=16384$, zero-$\widehat W$ (`noretain`) execution, dynamic FP8 (`E4M3`) spectral GEMM (with built-in orthogonal outlier delocalization), verified single-GPU FP32-CSTAdam VRAM peaks on Blackwell SM120a & Ada SM89 (8B in `10.67 GiB` without GC / `7.04 GiB` with GC; 32B in `20.33 GiB` with GC), and dedicated SM89 single-layer throughput audits.
3. **Audited Empirical Validation (Sections 16–18)**: Frozen two-point transfer (`2.17%` held-out GPU error), equal-parameter narrow-Dense controls (CST wins `18/18` seeds at `56D`/`112D`), width transfer of fixed `112D` across $D=256\text{–}2048$ (`6.84%` FFN share, `14.6×` reduction, monotonically shrinking validation gap), mixed-precision GEMM parity/speedup, and **modern All-CST subword Transformer (RoPE+RMSNorm+QK-Norm+GQA+SwiGLU on FineWeb-Edu)** verifying stacked FP8 parity (`+0.025` nats/tok vs. BF16-IO, lower VRAM than Dense BF16) and the `-0.197` nats/tok Attention gain predicted by Proposition 7.
4. **Related Work & Bibliography (Sections 19–20)**: Structured comparisons against Monarch, ACDC, DCLS, LoRA, GaLore, $\mu$P, QuaRot, AdaShift, and Riemannian Adam, plus explicit scope limits and active 2B/4B/8B scaling slots (20 references).

## Reading guide

- [Sections 1–2](paper/representation.tex) define the representation and exact coordinate interpolation (Proposition 1).
- [Section 3](paper/approximation.tex) gives a sufficient condition for linear-budget approximation (Theorem 1).
- [Section 4](paper/coordinates.tex) gives lower bounds for tied centers and zero spectral angles (Propositions 2–3).
- [Sections 5–7](paper/width.tex) establish a Gaussian-input width separation for GELU (Theorem 2, [proof](proofs/proof.tex), [spectral lemma](proofs/spectrum.tex)).
- [Sections 8](paper/geometry.tex) and [9](paper/penalty.tex) derive CSTAdam from the local atom metric and bound omitted cross-atom interactions (Propositions 4–5).
- [Sections 10](paper/transport.tex) and [11](paper/algorithm.tex) derive ideal and guarded first-moment transport and specify Algorithm 1 (Proposition 6).
- [Sections 12](paper/scaling.tex) and [13](paper/response.tex) derive penalty scaling $K(D,m)$ and the two-point response calibration rule.
- [Section 14](paper/density_law.tex) derives the zero-free-parameter layer-local density law (Proposition 7) and verifies it across $D=512\text{–}4096$.
- [Section 15](paper/spectral_execution.tex) proves real orthonormal spectral equivalence (Proposition 8) and summarizes single-pass NUFFT, dynamic FP8 spectral GEMM, SM120a/SM89 peak VRAM, and dedicated SM89 throughput audits.
- [Section 16](paper/empirical_calibration.tex) summarizes audited initial-transfer (`tp26`) and equal-parameter narrow-Dense control (`tf26`) studies.
- [Section 17](paper/empirical_scaling.tex) summarizes linear-budget width transfer through $D=2048$ (`fg26`, `fj26`, `fw26`) and mixed-precision GEMM parity (`px26`).
- [Section 18](paper/empirical_modern_llm.tex) summarizes the modern All-CST subword Transformer FineWeb-Edu pilot (end-to-end FP8 vs. BF16-IO parity and controlled Attention step-size ablation).
- [Section 19 & References](paper/discussion.tex) review related work, scope limits, active 2B/4B/8B scaling milestones, and references (20 citations).

This draft has not undergone independent peer review. The implementation lives in [torchcst](https://github.com/takumiecd/torchcst) and audited experiment protocols/records live in [cst-research](https://github.com/takumiecd/cst-research). See [ROADMAP.md](ROADMAP.md) for the exact study-ID mapping and pending large-scale slots.

## Reproduce

Run from the repository root. The PDF build uses LuaLaTeX, latexmk, BibTeX, Libertinus, Harano Aji, LuaTeX-ja and TikZ (TeX Live 2025). Numerical checks use Python 3.11+ and PyTorch on CPU.

~~~sh
make pdf
make check
~~~

The committed PDFs under `pdf/` are snapshots. Fresh builds go to `output/pdf/`. Edit the shared [manuscript](paper/theory.tex), modular section files under `paper/`, [figures](figures/), and [bibliography](paper/references.bib). The first argument of `\bi{English}{Japanese}` is canonical. Entry points are [main.tex](paper/main.tex) and [main-ja.tex](paper/main-ja.tex).

The optional cross-check compares Fourier factors, metric, guarded transport, and public `CSTAdam` updates against [torchcst](https://github.com/takumiecd/torchcst) (verified against both historical `e5805484` and current `main`/PR #192):

~~~sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=../torchcst/src python3 proofs/check_theory.py --torchcst
~~~
