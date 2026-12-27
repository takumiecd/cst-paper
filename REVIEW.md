# Theory review · v0.2

[日本語](REVIEW.ja.md) · [Manuscript](pdf/cst.pdf)

This is an author-side consistency check. Independent mathematical review and a literature review for priority claims remain open.

| Claim | Check | Limit |
|---|---|---|
| Theorem 1 | Orthogonal change of basis and integral bound on the squared tail. | Uniformity requires width-independent constants, including second moments for the block bound. |
| Proposition 2 | An input offset leaves at least one row misaligned. Output rotation preserves column norms. | The comparator uses one shifted basis for the entire matrix. |
| Proposition 3 | The half-frequency window runs from index −1 through 2q−1. The target matrix is triangular with a bounded inverse. | The count lower bound concerns exact recovery. The error bound shrinks with width. |
| Proposition 4 | Automatic differentiation recovers the diagonal metric for one atom, including at zero amplitude. | Interactions between different atoms are omitted. The guarded transport is approximate. |
| Theorem 2 | The degree-one projection has rank at most h even with biases. Degree ten supplies the remaining bound via the spectra of the fifth and sixth powers. | One Gaussian example. The nonlinear constant is only about 7.75 × 10⁻¹⁰. No training or generalization guarantee. |
| Proposition 5 | Verified stationarity and the equation relating the local step to the full Gram step. | Both models are linearized. Neither implies loss descent or convergence. |
| Proposition 6 | Checked the dual quadratic identity against orthogonal projection, including rank loss at either end. | Clipping changes the map. |
| Algorithm 1 | Compared five steps each with or without the penalty and first-moment transport, in all four combinations. | Setting the penalty to zero also selects the current RMS. Fix RMS timing to isolate the penalty. |
| Sections 12–13 | Checked the inverse retention formula, grouped response and two-point calibration. | Transferring the model across widths is conditional. The numerical example is illustrative. |

## Reproducibility

The [CPU checks](proofs/check_theory.py) use double precision. Coordinate and Gram tests cover widths 8, 12, 16, 32, 64 and 128. The tenth Hermite coefficient from numerical integration is 0.00534497351366. The optional check compares Fourier factors, metric and moment transport to torchcst at `e5805484`. Finite examples can reveal implementation mistakes but cannot prove universal quantifiers.

[Optimizer checks](proofs/check_optimizer.py) use synthetic gradients. With the --torchcst option, the checks compare parameters and both moments at each step to the public CSTAdam implementation. Separate tests exercise the small-amplitude thresholds.

## Before public distribution

- Seek an independent check of the lower bounds and compare the constructions with prior work.
- Confirm author details and reuse terms for text, figures and code. No license selection is implied by this draft.
- Keep performance claims tied to the actual training protocol. No benchmark results or public identifiers have been assigned to this draft.
