# Theory review · v0.1

[日本語](REVIEW.ja.md) · [Manuscript](pdf/cst.pdf)

This is an author-side consistency check. Independent mathematical review and a literature review for priority claims remain open.

| Claim | Check | Limit |
|---|---|---|
| Theorem 1 | Orthogonal change of basis and integral bound on the squared tail. | Uniformity requires width-independent constants, including second moments for the block bound. |
| Proposition 2 | An input offset leaves at least one row misaligned. Output rotation preserves column norms. | The comparator uses one shifted basis for the entire matrix. |
| Proposition 3 | The half-frequency window runs from index −1 through 2q−1. The target matrix is triangular with a bounded inverse. | The count lower bound concerns exact recovery. The error bound shrinks with width. |
| Proposition 4 | Automatic differentiation recovers the diagonal metric for one atom, including at zero amplitude. | Interactions between different atoms are omitted. The guarded transport is approximate. |
| Theorem 2 | The degree-one projection has rank at most h even with biases. Degree ten supplies the remaining bound via the spectra of the fifth and sixth powers. | One Gaussian example. The nonlinear constant is only about 7.75 × 10⁻¹⁰. No training or generalization guarantee. |

## Reproducibility

The [CPU checks](proofs/check_theory.py) use double precision. Coordinate and Gram tests cover widths 8, 12, 16, 32, 64 and 128. The tenth Hermite coefficient from numerical integration is 0.00534497351366. The optional check compares Fourier factors, metric and moment transport to torchcst at `e5805484`. Finite examples can reveal implementation mistakes but cannot prove universal quantifiers.

## Before public distribution

- Seek an independent check of the lower bounds and compare the constructions with prior work.
- Confirm author details and reuse terms for text, figures and code. No license selection is implied by this draft.
- Keep performance claims tied to the actual training protocol. No benchmark results or public identifiers have been assigned to this draft.
