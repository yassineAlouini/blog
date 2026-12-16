<p class="eyebrow">Series roadmap · updated 11 December 2026</p>

> **Status: work-in-progress series hub.** The thesis, per-post hooks, dependency
> graph and runnable companion code live here; each post links out as its draft
> is published. Post 1 is already scaffolded at
> [Free Probability &amp; Deep Learning (draft)](free-probability-deep-learning.html),
> and the broader non-RMT landscape is surveyed in
> [Deep Learning Theory After Roberts, Yaida &amp; Hanin](deep-learning-theory-2026.html).

**The thesis.** The central objects of deep learning are *large random matrices*:
weight matrices, input–output Jacobians, loss Hessians, kernels (CK/NTK), and
data covariances. Random Matrix Theory (RMT) is the physics of their **eigenvalue
spectra**. What makes the connection compelling is not merely that RMT *applies*,
but that it keeps producing genuinely **surprising** predictions: empirical
phenomena discovered by practitioners—double descent, neural scaling laws, the
trainability of ultra-deep networks, and outlier "spikes" in the Hessian—turn
out to follow spectral laws derived decades earlier for nuclear physics and
high-dimensional statistics.

**Editorial rule for the series.** Every post is built around *one* unexpected
link: *"you'd never guess that [DL phenomenon] is really [RMT object]."* Lead
with the surprise, earn the mathematics step by step, illustrate it with runnable
NumPy/PyTorch code, and close with an honest **"where it breaks"** section.

<nav aria-label="Article contents">
<ol>
<li><a href="#overview">Series map &amp; at-a-glance index</a></li>
<li><a href="#arc">The seven-post arc</a></li>
<li><a href="#reading-order">Dependency &amp; reading order</a></li>
<li><a href="#toolkit">Companion <code>rmtdl</code> toolkit &amp; runnable examples</a></li>
<li><a href="#references">Series-wide references</a></li>
</ol>
</nav>

<h2 id="overview">Series map &amp; at-a-glance index</h2>

<figure class="figure">
<img src="../assets/rmt-series-map.svg" width="760" height="476" loading="lazy" alt="Series dependency map: Post 1 (Free Probability and Spectral Toolbox) feeds five independent posts (Post 2 Heavy Tails, Post 3 Double Descent, Post 4 Scaling Laws, Post 5 Spectral Universality, Post 6 Spikes and BBP), all converging into Post 7 (Where RMT Breaks Down).">
<figcaption class="cap">Dependency structure of the series. Post 1 builds the shared spectral toolbox (\(\boxplus\), \(\boxtimes\), Marchenko–Pastur and Wigner semicircle); Posts 2–6 can be read in any order, and Post 7 collects the regimes where clean random-matrix assumptions break down.</figcaption>
</figure>

| Post | RMT tool | Deep learning phenomenon | Companion code | Status |
| --- | --- | --- | --- | --- |
| **1** | Free convolution ($\boxplus$, $\boxtimes$) | Hessian curvature &amp; deep Jacobian isometry | `01`, `02`, `03` | [Draft live](free-probability-deep-learning.html) |
| **2** | Heavy-tailed spectra ($\rho(\lambda)\sim\lambda^{-\alpha}$) | Weight-only generalization gauges (HT-SR) | `04_heavy_tails.py` | Planned |
| **3** | Marchenko–Pastur lower edge ($\lambda_-\to 0$) | Double descent at the interpolation peak | `05_double_descent.py` | Planned |
| **4** | Power-law covariance resolvents | Neural scaling-law exponents | Planned | Planned |
| **5** | Bulk &amp; edge universality (Tracy–Widom) | Architecture-invariant spectral edges | `01`–`03` | Planned |
| **6** | Spiked models &amp; BBP threshold | Hessian / Gram outliers tracking classes | `06_spikes_bbp.py` | Planned |
| **7** | Finite-$n$ &amp; non-Gaussian departures | Feature learning &amp; non-Wishart Hessians | [DL Theory 2026](deep-learning-theory-2026.html) | Capstone |

<h2 id="arc">The seven-post arc</h2>

Each entry below pairs the spectral mechanism with its deep-learning counterpart
and notes upfront where the clean asymptotic picture stops holding.

### Post 1 — The semicircle hiding in your loss landscape

- **RMT idea:** free probability and free convolution—the $R$-transform for additive sums ($\boxplus$) and the $S$-transform for multiplicative products ($\boxtimes$).
- **DL objects:** the **loss Hessian** (decomposed as a sum, $\mathrm{Wishart} \boxplus \mathrm{Wigner}$) and the **input–output Jacobian** (a layerwise matrix product $J = \prod_{\ell=1}^L D^{(\ell)} W^{(\ell)}$).
- **Unexpected link:** you can train a 10,000-layer vanilla network without skip connections by tuning a free-multiplicative-convolution spectrum to **dynamical isometry** ($\sigma_i(J) \approx 1$), while the loss Hessian's transition from convex bowl to saddle-riddled surface follows a $\mathrm{Wishart} \boxplus \mathrm{Wigner}$ density that shifts with the loss value.
- **Where it breaks:** asymptotic freeness holds cleanly at initialization and in simplified models, whereas trained networks develop correlated weights and heavy-tailed spectra that violate clean free-product independence.
- **Status &amp; code:** [Free Probability &amp; Deep Learning (draft)](free-probability-deep-learning.html) — outline complete, prose in progress; paired with `code/examples/01_asymptotic_freeness.py`, `02_hessian_wishart_wigner.py` and `03_jacobian_isometry.py`. **Theory backbone for the series.**

### Post 2 — Heavy tails know your test accuracy

- **RMT idea:** heavy-tailed empirical spectral densities $\rho(\lambda) \sim \lambda^{-\alpha}$ compared against the finite-support Marchenko–Pastur bulk.
- **DL object:** trained **layer weight matrices** $W^{(\ell)}$ (via $W^{(\ell)\top}W^{(\ell)}$).
- **Unexpected link:** fitting a power-law tail exponent $\alpha$ to a trained weight matrix's eigenvalue density tracks generalization quality—*without touching the test set, labels, or even the input data*. Martin and Mahoney's Heavy-Tailed Self-Regularization (HT-SR) framework maps training through "5+1 phases" (from random bulk to bulk+spikes to moderately heavy-tailed $2 \le \alpha \le 4$), operationalized in `weightwatcher`.
- **Where it breaks:** tail-exponent estimation can be sensitive to layer shape, explicit weight decay, normalization layers and fitting cutoffs; correlation with test accuracy across checkpoints is empirical rather than a worst-case generalization bound.
- **Status &amp; code:** planned; companion simulation ready in `code/examples/04_heavy_tails.py`.

### Post 3 — Double descent is a Marchenko–Pastur edge

- **RMT idea:** the **Marchenko–Pastur law** for aspect ratio $\gamma = p/n$, whose support edges are $\lambda_\pm = \sigma^2(1 \pm \sqrt{\gamma})^2$, so the smallest nonzero eigenvalue collapses as $\lambda_- \to 0$ when $\gamma \to 1$.
- **DL phenomenon:** the **double-descent** test-error curve across the interpolation threshold ($n \approx p$).
- **Unexpected link:** the notorious test-error spike at $n \approx p$ is simply the Marchenko–Pastur edge hitting zero—the feature Gram matrix becomes maximally ill-conditioned right at $\gamma = 1$, amplifying label noise, while adding *more* parameters ($\gamma > 1$) pushes the nonzero spectrum back away from zero and lowers minimum-norm interpolation variance.
- **Where it breaks:** exact Stieltjes-transform risk curves describe ridgeless linear and random-feature models; full nonlinear deep networks also exhibit epoch-wise double descent and feature-learning shifts beyond fixed random features.
- **Status &amp; code:** planned; companion simulation ready in `code/examples/05_double_descent.py`.

### Post 4 — Scaling laws fall out of a power-law spectrum

- **RMT idea:** resolvents and spectra of random-feature / kernel Gram matrices when the **data covariance eigenvalues decay as a power law**, $\lambda_k \sim k^{-\alpha}$.
- **DL phenomenon:** empirical **neural scaling laws**, $\mathcal{L}(N, D) - \mathcal{L}_\infty \propto N^{-\alpha_N} + D^{-\alpha_D}$.
- **Unexpected link:** solvable random-feature models reproduce empirical power-law scaling exponents analytically, showing that the exponent is governed directly by the spectral decay of the underlying data covariance and target projections.
- **Where it breaks:** fixed-feature RMT predicts kernel-regime exponents; as discussed in [Section 4 of Deep Learning Theory After Roberts, Yaida &amp; Hanin](deep-learning-theory-2026.html#scaling-laws), strong feature learning can improve scaling exponents on hard targets outside the initial kernel's RKHS.
- **Status &amp; code:** planned.

### Post 5 — Universality: the spectral edge ignores your architecture

- **RMT idea:** **universality**—limiting bulk shapes (Wigner semicircle, Marchenko–Pastur) and microscopic edge fluctuations (**Tracy–Widom** distribution, local eigenvalue spacing) that depend only on symmetry class and low-order moments.
- **DL object:** Hessian, Jacobian and weight-matrix spectra across diverse architectures, initializations and nonlinearities.
- **Unexpected link:** swap Gaussian weights for uniform or Rademacher weights, or change microscopic architectural details, and both the limiting bulk and edge statistics stay invariant—which is why RMT predictions transfer across models at all.
- **Where it breaks:** heavy-tailed weights, structured low-rank updates after training, and finite-width $O(L/n)$ fluctuations break standard Gaussian-moment universality classes.
- **Status &amp; code:** planned; reuses `code/examples/01`–`03`.

### Post 6 — Signal vs. noise: spikes, BBP, and what the network learned

- **RMT idea:** **spiked random-matrix models** and the **Baik–Ben Arous–Péché (BBP) phase transition**—adding a low-rank perturbation of strength $\theta$ to a random noise bulk pops an outlier eigenvalue outside the bulk *if and only if* $\theta$ exceeds a sharp threshold $\theta_c$.
- **DL object:** the handful of large **outlier eigenvalues** sitting far above the near-zero bulk in trained Hessians and feature Gram matrices.
- **Unexpected link:** the count and eigenvector geometry of Hessian "spikes" mirror the task's class and cross-class structure (e.g., roughly $C$ or $C-1$ top outliers in a $C$-class classifier). Learned signal literally separates from random noise across a sharp spectral phase transition.
- **Where it breaks:** real trained Hessians exhibit interacting multi-scale outlier blocks and edge-of-stability dynamics ($\lambda_{\max}(H) \approx 2/\eta$) rather than isolated rank-$k$ perturbations on an i.i.d. Wigner bulk.
- **Status &amp; code:** planned; companion simulation ready in `code/examples/06_spikes_bbp.py`.

### Post 7 (capstone) — Where RMT breaks, and why that's interesting too

- **The honest chapter:** Gaussian-equivalence failures, finite-width $1/n$ and $L/n$ corrections (four-point vertices), non-perturbative $O(1)$ feature learning ($\mu$P, CompleteP, DMFT), correlated weights after training, and the unresolved gap between empirical Hessians and clean Wishart models.
- **Bridge:** connects the spectral series directly to [Deep Learning Theory After Roberts, Yaida &amp; Hanin](deep-learning-theory-2026.html), where non-perturbative feature dynamics, Central Flows and singular learning theory take over.

<h2 id="reading-order">Dependency &amp; reading order</h2>

- **Start with Post 1** ([Free Probability &amp; Deep Learning](free-probability-deep-learning.html)) for the shared toolbox: Stieltjes transforms, $R$- and $S$-transforms, Marchenko–Pastur and Wigner semicircle laws.
- **Read Posts 2–6 in any order:** each is designed to stand alone, re-introducing only the single spectral tool it needs while linking back to Post 1 for derivations.
- **Recommended entry points by hook:** **Post 3 (double descent as an MP edge)** and **Post 2 (heavy tails predicting accuracy)** are the fastest standalone hooks into why spectral thinking matters for practice.
- **Close with Post 7** (or pair the series with [Deep Learning Theory After Roberts, Yaida &amp; Hanin](deep-learning-theory-2026.html)) to see exactly where static and perturbative random-matrix approximations give way to feature-learning mechanics.

<h2 id="toolkit">Companion <code>rmtdl</code> toolkit &amp; runnable examples</h2>

A lightweight NumPy/Matplotlib toolkit (`code/rmtdl/`) and six runnable scripts
already live in this repository so every link in the series can be checked
numerically on a laptop:

- **`code/rmtdl/spectra.py`** — sample Wigner, Wishart and Haar-orthogonal ensembles; closed-form semicircle, Marchenko–Pastur and arcsine densities.
- **`code/rmtdl/free.py`** — numerical free additive convolution ($\boxplus$) via the subordination fixed-point iteration.
- **`code/rmtdl/plotting.py`** — shared watercolor figure styling and export helper.
- **`code/examples/01`–`06`** — self-contained scripts reproducing asymptotic freeness (`01`), Wishart $\boxplus$ Wigner Hessians (`02`), deep Jacobian dynamical isometry (`03`), heavy-tailed trained spectra (`04`), double descent at the MP edge (`05`), and the BBP spike threshold (`06`).

For example, reproducing the BBP signal-detachment transition from Post 6 takes
only a few lines with `rmtdl.spectra`:

```python
import numpy as np
from rmtdl import spectra

rng = np.random.default_rng(5)
n = 1500
v = rng.standard_normal(n)
v /= np.linalg.norm(v)
noise = spectra.sample_wigner(n, sigma=1.0, rng=rng)  # bulk on [-2, 2]

for theta in [0.6, 1.0, 1.8]:
    top_eig = np.linalg.eigvalsh(noise + theta * np.outer(v, v))[-1]
    pred = 2.0 if theta <= 1.0 else theta + 1.0 / theta
    print(f"theta={theta:.1f} | empirical={top_eig:.3f} | BBP prediction={pred:.3f}")
```

To run the full set of companion scripts locally from the repository root:

```bash
cd code && for f in examples/*.py; do python3 "$f"; done
```

<h2 id="references">Series-wide references</h2>

Core papers across Posts 2–7 (Post 1 carries the dedicated free-probability and
dynamical-isometry reading list):

- Martin &amp; Mahoney, [Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory](https://arxiv.org/abs/1810.01075), *JMLR* 22 (2021) · [`WeightWatcher` tool](https://github.com/CalculatedContent/WeightWatcher).
- Belkin, Hsu, Ma &amp; Mandal, [Reconciling modern machine-learning practice and the classical bias–variance trade-off](https://arxiv.org/abs/1812.11118), *PNAS* 116 (2019).
- Hastie, Montanari, Rosset &amp; Tibshirani, [Surprises in High-Dimensional Ridgeless Least Squares Interpolation](https://arxiv.org/abs/1903.08560), *Annals of Statistics* (2022; preprint 2019).
- Mei &amp; Montanari, [The Generalization Error of Random Features Regression: Precise Asymptotics and the Double Descent Curve](https://arxiv.org/abs/1908.05355), *CPAM* (2022; preprint 2019).
- Nakkiran et al., [Deep Double Descent: Where Bigger Models and More Data Hurt](https://arxiv.org/abs/1912.02292), *ICLR* 2020.
- Maloney, Roberts &amp; Sully, [A Solvable Model of Neural Scaling Laws](https://arxiv.org/abs/2210.16859) (2022).
- Bahri, Dyer, Kaplan, Lee &amp; Sharma, [Explaining Neural Scaling Laws](https://arxiv.org/abs/2102.06701), *PNAS* 121 (2024; preprint 2021).
- Papyan, [Traces of Class/Cross-Class Structure Pervade Deep Learning Spectra](https://arxiv.org/abs/2008.11865), *JMLR* 21 (2020).
- Pastur, [On Random Matrices Arising in Deep Neural Networks: Gaussian Case](https://arxiv.org/abs/2102.06740) (survey, 2021).

Related on this blog: start the series with
[Free Probability &amp; Deep Learning (draft)](free-probability-deep-learning.html),
or read [Deep Learning Theory After Roberts, Yaida &amp; Hanin](deep-learning-theory-2026.html)
for how finite-width perturbations, feature-learning limits and edge-of-stability
optimization extend beyond pure RMT.
