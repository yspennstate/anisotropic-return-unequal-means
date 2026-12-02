# Local return asymptotics for anisotropic random walks with unequal one-sided means

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

For the nearest-neighbor anisotropic random walk on $\mathbb{Z}^2$ with vertical step probability $p_j \in (0, 1/2]$ and horizontal step probability $1/2 - p_j$, assuming only Cesàro convergence $n^{-1} \sum_{j = 1}^n p_{\pm j}^{-1} \to 2\gamma_\pm \in [2, \infty)$ with $\max(\gamma_+, \gamma_-) > 1$, we prove
$$\mathbb{P}_o(C_{2n} = o) \sim \frac{1}{2\pi p_0\bigl(\sqrt{\gamma_+ - 1} + \sqrt{\gamma_- - 1}\bigr) n}$$
without any rate assumption, uniform lower bound on $p_j$, or parity-tail condition, resolving Question 9 of Csáki and Földes (2024).

## Contents

- `main.tex` / `main.pdf`: Full paper in `amsart` format.
- `figures/`: Vector PDF figures (`fig1_return_constant_surface.pdf`, `fig2_direct_markov_evolution_convergence.pdf`, `fig3_fourier_fiber_spectral_profile.pdf`).
- `verify_exact.py`: Standalone verification script auditing the exact antiderivative identity, constant-half-line formulas, exponential envelope, exact rational vs Fourier returns, and resolvent-derivative quadrature.

## Reproducing checks

```bash
python verify_exact.py
pdflatex main.tex && pdflatex main.tex
```
