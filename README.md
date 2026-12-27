# CST with Split Fourier Atoms for Wide Feed-Forward Networks

**Takumi Ishida** · Theory draft v0.1 · [日本語](README.ja.md)

[English PDF](pdf/cst.pdf) · [Japanese PDF](pdf/cst-ja.pdf) · [Citation](CITATION.cff) · [Review notes](REVIEW.md)

How much hidden width can a feed-forward network retain at a fixed parameter count?
A Split Fourier atom has a signed amplitude and a position and shape on each axis.
With $mD$ atoms per projection, a width-$4D$ block uses $10mD$ trainable scalars.
A bias-free dense block with the same budget has width $5m$.

## Reading guide

- [Sections 1–2](paper/representation.tex) define the representation and show how a continuous center recovers individual matrix entries.
- [Section 3](paper/approximation.tex) gives a sufficient condition for approximation using a linear number of atoms.
- [Section 4](paper/coordinates.tex) gives examples where tying centers or removing the shape angle increases the number of terms needed for exact recovery.
- [Section 5](paper/geometry.tex) derives the local metric and explains the omitted interactions.
- [Sections 6–8](paper/width.tex) construct a GELU block that no narrower single-hidden-layer network can approximate arbitrarily well under Gaussian inputs. See the [proof](proofs/proof.tex) and [spectral lemma](proofs/spectrum.tex).
- [Section 9](paper/discussion.tex) discusses limitations and empirical questions.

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
