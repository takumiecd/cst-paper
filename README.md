# Split Fourier Atoms and CSTAdam for Wide Feed-Forward Networks

**Takumi Ishida** · Theory draft v0.2 · [日本語](README.ja.md)

[English PDF](pdf/cst.pdf) · [Japanese PDF](pdf/cst-ja.pdf) · [Citation](CITATION.cff) · [Review notes](REVIEW.md)

How much hidden width can a feed-forward network retain at a fixed parameter count?
A Split Fourier atom has a signed amplitude and a position and shape on each axis.
With $mD$ atoms per projection, a width-$4D$ block uses $10mD$ trainable scalars.
A bias-free dense block with the same budget has width $5m$.

CSTAdam assigns a cost to each atom’s motion in weight space and transforms the stored first moment after each step. The derivation separates local identities from assumptions about how to transfer hyperparameters.

## Reading guide

- [Sections 1–2](paper/representation.tex) define the representation and show how a continuous center recovers individual matrix entries.
- [Section 3](paper/approximation.tex) gives a sufficient condition for approximation using a linear number of atoms.
- [Section 4](paper/coordinates.tex) gives examples where tying centers or removing the shape angle increases the number of terms needed for exact recovery.
- [Sections 5–7](paper/width.tex) establish a width separation for a Gaussian input. See the [proof](proofs/proof.tex) and [spectral lemma](proofs/spectrum.tex).
- [Sections 8](paper/geometry.tex) and [9](paper/penalty.tex) derive CSTAdam from the atom metric and bound the effect of omitting interactions.
- [Sections 10](paper/transport.tex) and [11](paper/algorithm.tex) describe first-moment transport and the complete update order.
- [Sections 12](paper/scaling.tex) and [13](paper/response.tex) calibrate the learning rate and regularization using $K=\eta\lambda$ and the initial output response.
- [Section 14](paper/discussion.tex) discusses related work, limitations and empirical questions.

This draft has not undergone independent review. It does not establish a minimum trained atom count or report benchmark results. The implementation lives in [torchcst](https://github.com/takumiecd/torchcst) and experiments live in [cst-research](https://github.com/takumiecd/cst-research).

## Reproduce

Run from the repository root. The PDF build uses LuaLaTeX, latexmk, BibTeX, Libertinus, Harano Aji, LuaTeX-ja and TikZ (TeX Live 2025). Numerical checks use Python 3.11 and PyTorch 2.13 on CPU.

~~~sh
make pdf
make check
~~~

The included PDFs are snapshots. New builds go to `output/pdf/`. Edit the shared [manuscript](paper/theory.tex), [figures](figures/) and [bibliography](paper/references.bib). The first argument of `\bi{English}{Japanese}` is canonical. Entry points are [main.tex](paper/main.tex) and [main-ja.tex](paper/main-ja.tex).

The optional reference check expects a [torchcst checkout at e5805484](https://github.com/takumiecd/torchcst/tree/e5805484733e931bb4ea7bc9351a104a13d392b4). Adjust the path to its source directory.

~~~sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=../torchcst/src python3 proofs/check_theory.py --torchcst
~~~

The initial manuscript came from the local torchcst draft `ca1cf57585ac6882f652e17144db9e5dbfd6b3f8`. This repository builds independently.
