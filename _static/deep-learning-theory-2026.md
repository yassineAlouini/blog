<p class="eyebrow">Research notes · updated 11 December 2026</p>

Give two predictors the same 2,048 examples. One learns to weight a fixed
set of features. The other can also learn new features, such as the
product of two inputs. On the [small regression task below](#compositional),
their mean squared errors on unseen examples are 0.566 and 0.029.

What would a theory have to track to explain that gap? One question
I kept coming back to after reading Roberts, Yaida and Hanin's
*The Principles of Deep Learning Theory* was how training changes the
way a network compares two inputs.

The book starts with a network so wide that its statistics simplify. It
then asks how much changes when each layer has a finite number of neurons.
I'll start there and follow eight developments, from models that track
features throughout training to experiments that measure what changes
after a network fits its training set.

<nav aria-label="Article contents">
<strong>In this article</strong>
<a href="#starting-point">Starting point · What changes with width?</a>
<ol>
<li><a href="#feature-dynamics">Following features through training</a></li>
<li><a href="#depth-data-width">Depth, data and width</a></li>
<li><a href="#parameterization">Transferring a learning rate</a></li>
<li><a href="#scaling-laws">What sets a scaling exponent?</a></li>
<li><a href="#optimization">The edge of stability</a></li>
<li><a href="#in-context">Depth and in-context learning</a></li>
<li><a href="#compositional">Learning to reuse parts</a></li>
<li><a href="#singular-geometry">Geometry after memorization</a></li>
</ol>
<a href="#reading">Reproduce the experiments · Further reading</a>
</nav>

The five figures come from small PyTorch experiments on a local RTX 3090.
They isolate individual effects. For the papers, I give the preprint and
publication dates separately where the distinction matters.

<h2 id="starting-point">What changes with width?</h2>

Pick a handful of inputs. Initialize a network at random, record its
predictions, and repeat. If those predictions have a joint Gaussian
distribution for every finite choice of inputs, the random function is a
**Gaussian process**. This is the infinite-width starting point in
[Roberts, Yaida and Hanin (Cambridge University Press, 2022)](https://arxiv.org/abs/2106.10165).

Now take a training step on one input. How much does that change the
prediction on another? A **kernel** assigns a similarity to each pair of
inputs. The **neural tangent kernel** (NTK) compares the directions and
sizes of the two prediction gradients. For a network with one output,
the empirical NTK is their dot product.

$$
K_t(x,x') =
\nabla_\theta f_t(x)^\top \nabla_\theta f_t(x').
$$

Here $x$ and $x'$ are inputs. The prediction $f_t(x)$ at time $t$ uses
parameters $\theta_t$. Each gradient lists the derivatives with respect
to those parameters. The superscript $\top$ denotes a transpose.
A positive $K_t(x,x')$ means that a small step to raise one prediction
also tends to raise the other.

**Gradient flow** is the continuous-time limit of ordinary gradient descent.
Let the loss $\mathcal L$ be half the sum of squared errors on training pairs
$(x_j,y_j)$. The chain rule gives the change in each prediction.

$$
\begin{aligned}
\mathcal L &= \tfrac12\sum_j (f_t(x_j)-y_j)^2,\\
\dot\theta_t &= -\nabla_\theta \mathcal L,\\
\frac{d f_t(x_i)}{dt}
&= -\sum_j K_t(x_i,x_j)\,(f_t(x_j)-y_j).
\end{aligned}
$$

The dot denotes a time derivative. Averaging the loss over $P$ examples
divides the last sum by $P$. An optimizer that rescales the gradient
before each update changes the kernel in that sum.

So far the equations are exact. Replacing $K_t$ by its initial value
$K_0$ gives a simpler model with fixed gradient features. It leaves out
any change in which examples influence one another.

## How small departures from Gaussian behavior add up

A neuron's **preactivation** is its input before the activation function
acts. Feed the same input to two distinct neurons in layer $\ell$ and
square their preactivations. Do the two squares tend to be large together
across random initializations?

Their covariance is the **connected four-point vertex** in the convention
used here. It contains four factors, two from each neuron. Subtracting
the product of the means removes the part we would get from independent
neurons. For zero-mean, uncorrelated preactivations $z_i,z_j$ with common
variance $q_\ell$, write

$$
\begin{aligned}
q_\ell &= \mathbb E[z_i^2],\\
V_\ell &= \mathbb E[z_i^2 z_j^2]-q_\ell^2,\quad i\ne j,\\
v_\ell &= V_\ell/q_\ell^2.
\end{aligned}
$$

The expectation averages over networks. Dividing by $q_\ell^2$ lets us
compare layers even if their overall signal strengths differ.

The book tracks a few statistics as we pass from one layer to the next.
This repeated update is a **renormalization-group recursion**. To see
which effects survive at large width $n$, the authors expand around the
Gaussian limit in powers of $1/n$. This is **perturbation theory**.

For a concrete case, take the rectified linear unit (ReLU), which keeps
positive inputs and sets negative ones to zero. Use independent Gaussian
hidden weights of variance $2/n$ at width $n$ and zero biases. This choice
is **critical** for signal variance. A small change in variance passes
through a layer with gain $\chi_\parallel=1$.

Here we can write the recursion exactly. The next layer's conditional
variance is twice the mean of the squared ReLU outputs. For a standard
Gaussian $Z$, the random variable $2\max(0,Z)^2$ has mean 1 and variance
5. Averaging over $n$ neurons gives the factor $5/n$.

$$
\begin{aligned}
1+v_{\ell+1} &= (1+5/n)(1+v_\ell),\\
v_\ell &= (1+5/n)^{\ell-1}-1\\
&\approx 5r,\qquad r=\frac{\ell-1}{n}\ll 1.
\end{aligned}
$$

The first layer has independent neurons for a fixed input, so $v_1=0$.
At depth $L$ the leading correction grows like $L/n$. In the book's training analysis,
finite width also allows the NTK to drift at order $L/n$. Once that
ratio is of order one, higher powers can matter as much as the first.
The straight line in the next figure should then miss the curve.

For each of five widths I used 3,000 independent networks and followed
them through 24 layers. The excerpt shows the calculation for one
ensemble of $M$ networks. Each row of $h$ starts with the same input,
scaled to length $\sqrt n$. The script processes 500 networks at a time
and combines the moments before dividing.

```python
for layer in range(24):
    std = math.sqrt((1 if layer == 0 else 2) / n)
    W = torch.randn(M, n, n, device=device) * std
    z = torch.bmm(W, h.unsqueeze(-1)).squeeze(-1)
    z2 = z.square()
    q = z2.mean()
    pairs = z2[:, 0::2] * z2[:, 1::2]
    v = (pairs.mean() - q.square()) / q.square()
    h = F.relu(z)
```

<figure class="figure">
<div class="plot" tabindex="0" role="region" aria-label="Figure 1, scroll horizontally on small screens">
<img src="../assets/dlt-four-point-collapse.svg" width="760" height="360" loading="lazy" alt="Five curves separate by width when plotted by layer and nearly coincide at small depth-to-width ratios.">
</div>
<figcaption class="cap"><strong>Fig. 1.</strong> At a fixed layer, narrower networks show larger fluctuations (left). Plot the same measurements against \(r=(\ell-1)/n\) and the curves nearly coincide at small \(r\) (right). Across widths 32, 64, 128, 256 and 512, the slope fitted through the origin for \(0&lt;r\le 0.06\) is 5.44. The dashed line has slope 5.00.</figcaption>
</figure>

## How much does a layer stretch a signal?

The input–output **Jacobian** maps a small change in the input to the resulting
change in the output. Its singular values give the stretch factors along
different directions. If they all stay close to one, signals keep their
size in every direction of a square layer. This is **dynamical isometry**.

Each layer contributes a weight matrix $W_\ell$ and a diagonal matrix
$D_\ell$ of activation derivatives. The chain rule puts the first layer
on the right of the product.

$$
J = D_L W_L \cdots D_2 W_2 D_1 W_1.
$$

**Random matrix theory** studies how the singular values of such products
are distributed. Their collection is the singular value **spectrum**.
For large matrices, **free probability** gives rules for
combining spectra under a form of independence called freeness. Its
**free S-transform** turns the corresponding product law into ordinary
multiplication.

[Pennington, Schoenholz and Ganguli (NeurIPS 2017)](https://arxiv.org/abs/1711.04735)
used this tool to show why preserving the average squared stretch can
still leave some directions nearly flat. With independent Gaussian
weights the spectrum broadens with depth, even at criticality.
Orthogonal weights with suitably tuned smooth, saturating activations
can keep singular values near one.

The ratio $L/n$ appears again in a separate result.
[Hanin and Nica (December 2018 preprint, *Communications in Mathematical Physics* 2020)](https://arxiv.org/abs/1812.05994)
showed how it controls fluctuations in the length of a vector passed
through deep ReLU matrix products as width and depth grow together.

<h2 id="feature-dynamics">1. Following features through training</h2>

What if the features move by an amount that stays appreciable as width
grows? To follow that motion, compare the activations of two examples
at two training times. Do the same for the gradients passed back through
the network. **Dynamical mean-field theory** (DMFT) tracks these
correlations in place of every individual weight.

[Bordelon and Pehlevan (first posted in 2022)](https://arxiv.org/abs/2205.09653)
derived equations in which the correlations determine how a typical neuron
evolves. Averaging over those neurons must give back the same correlations.
This consistency condition lets them follow changes of order one, $O(1)$,
even when a fixed NTK or a first correction to it misses the dynamics.

Width alone therefore tells us little about feature learning. We also
need to know how the initial weights and updates scale with width.

In a transformer, each attention head learns how much weight to give
other tokens. [Bordelon, Chaudhry and Pehlevan (NeurIPS 2024)](https://arxiv.org/abs/2405.15712)
let those weights change during training. They took three different
limits by increasing the size of each head, the number of heads or the
depth. The limits can give different learned features. The authors
tested convergence numerically.

> **Scope.** These equations describe the specified limits. A finite
> transformer can still differ from the limiting prediction.

<h2 id="depth-data-width">2. Depth, data and width</h2>

A Bayesian calculation asks which networks remain plausible after we
observe the training data. The distribution of their weights after
conditioning on the data is the **posterior**.

Hanin and Zlokapa study a **shaped multilayer perceptron** (MLP), a
fully connected network whose activation gets closer to a straight line
as depth increases. In their [May 2024 preprint](https://arxiv.org/abs/2405.16630),
*Bayesian Inference with Deep Weakly Nonlinear Networks*, the activation
adds a cubic term to its input, $\phi(z)=z+\psi z^3/L$, with strength
set by $\psi$.

They use diagrams to group terms in a perturbation expansion.
Each of the $P$ examples can contribute to the accumulated correction.
For depth $L$ and layer width $N$, the relevant ratio is

$$
\rho = \frac{LP}{N}.
$$

- As $\rho$ tends to zero, the posterior agrees with that of a kernel method.
- When $\rho$ tends to a positive constant, the kernel depends on the data.
  The paper gives the first correction to the features.

Taking width to infinity first can thus hide an effect that survives
when all three quantities grow together. The journal article appeared
in February 2026 as [*Gibbs Measures from Deep Shaped Multilayer Perceptrons*, Physical Review Letters 136, 067301](https://doi.org/10.1103/xm8d-v66z).

> **Scope.** The preprint gives a physics-level perturbative argument.
> It takes the input dimension large too, with fewer training examples
> than input dimensions. This Bayesian calculation gives no general
> threshold for stochastic gradient descent (SGD) or Adam.

<h2 id="parameterization">3. Transferring a learning rate</h2>

Suppose a learning rate works well on a small network. Can we reuse it
when we double the width? **Maximal-update parameterization** ($\mu$P)
scales initial weights and training settings with width so that typical
feature updates stay of order one. That gives a reason to try tuning a
small model first.

[Yang and Hu's construction](https://arxiv.org/abs/2011.14522) predates
the book's publication. The preprint appeared in November 2020 and the
paper at ICML 2021. [Tensor Programs V (2022)](https://arxiv.org/abs/2203.03466)
developed the practical transfer method.

## What changes when we add layers?

A residual block adds a correction to its input. In a **Pre-LayerNorm**
block the branch that computes the correction first normalizes its input.
With $L$ blocks, we can scale each correction by $L^{-\alpha}$.

$$
\begin{aligned}
u_\ell &= \mathrm{LN}(h_\ell),\\
h_{\ell+1} &= h_\ell + L^{-\alpha}\mathcal F_\ell(u_\ell,W_\ell).
\end{aligned}
$$

Here $h_\ell$ is the running representation, $\mathrm{LN}$ is layer
normalization, and $\mathcal F_\ell$ is the branch with weights $W_\ell$.
The exponent $\alpha$ controls how much each branch contributes.

| Branch multiplier | What it controls |
| --- | --- |
| $1$ | With uncorrelated, equal-variance increments, the variance grows linearly with depth. |
| $1/\sqrt L$ | This keeps the initial variance bounded. Learning rates can still fail to transfer, and some blocks can stay close to their initial linear approximation, a regime called **lazy learning**. |
| $1/L$ | Each block makes a smaller contribution. To keep all layers learning as depth grows, the optimizer settings must change too. |

AdamW adapts the step size for each weight using past gradients and
applies weight decay separately. **CompleteP** pairs $1/L$ branch scaling
with learning rates and AdamW settings matched to each module.
[Dey and colleagues (NeurIPS 2025)](https://arxiv.org/abs/2505.01618)
study how this combination transfers across depths while keeping layers
out of the lazy regime.

> **What the percentages measure.** For transformers with about 1.5 billion
> non-embedding parameters trained on Cerebras CS-3, the authors fitted
> loss against compute. At matched loss, they estimate **11.8% fewer
> floating-point operations** than $\mu$P for the optimized shape and
> **34.4% fewer** for the 179-layer model. These are fitted FLOP savings.
> They do not measure elapsed time.

## Measuring the size of an update

Two weight changes of the same length can have very different effects
on a layer's output. A **modular norm** measures the size of a change
in each layer and combines those measures according to how the layers
connect. [Large and colleagues (May 2024 preprint, NeurIPS 2024)](https://arxiv.org/abs/2405.14813)
use this construction to bound how fast gradients can change and to
study learning-rate transfer across width and depth.

Once we set a size budget, which direction decreases the loss fastest?
**Modular duality** turns a gradient into an update using the size
measure chosen for each module. [Bernstein and Newhouse (September 2024)](https://arxiv.org/abs/2409.20325)
show that several optimizers, with exponential moving averages switched
off, perform steepest descent under particular norms.

For a linear layer, measure a vector by its root mean square (RMS).
The **RMS-to-RMS operator norm** of an update is the largest output
RMS it can produce from an input of unit RMS. Factor the weight gradient
$G$ into input directions $V$, output directions $U$ and positive
singular values on the diagonal of $\Sigma$. Dropping those values
leaves the polar factor $UV^\top$.

$$
\begin{aligned}
G &= U\Sigma V^\top,\\
\mathrm{msign}(G) &= UV^\top,\\
\Delta W &= -\eta\sqrt{\frac{n_{\mathrm{out}}}{n_{\mathrm{in}}}}\,
             \mathrm{msign}(G).
\end{aligned}
$$

For input and output dimensions $n_{\mathrm{in}}$ and $n_{\mathrm{out}}$,
this step minimizes the linearized loss change $\langle G,\Delta W\rangle$
subject to an RMS-to-RMS budget $\eta$. The square root converts between
the two RMS scales. **Muon** applies a related update to momentum,
a running accumulation of gradients. A few **Newton–Schulz iterations**
approximate the polar factor with matrix
multiplications that run efficiently on a GPU.

## A learning-rate sweep

I trained four sizes of residual MLP to predict the output of a fixed
nonlinear function. For each base rate $\eta$, I measured the mean
squared error (MSE) on 512 held-out examples after 80 AdamW steps.

The standard model uses one rate throughout. The simplified $\mu$P +
CompleteP model uses $2\eta$ at the input and output and $64\eta/n$
in the residual blocks of width $n$. It also starts the output weights
at zero. Here is the part of the model that applies the scaling.

```python
def forward(self, x):
    scaled = self.mode == "completep"
    gain = 1.0 / self.depth if scaled else 1.0
    h = self.emb(x)
    for block in self.blocks:
        h = h + gain * block(h)
    out = self.head(h).squeeze(-1)
    return out / self.width if scaled else out
```

<figure class="figure">
<div class="plot" tabindex="0" role="region" aria-label="Figure 2, scroll horizontally on small screens">
<img src="../assets/dlt-completep-transfer.svg" width="760" height="360" loading="lazy" alt="The standard model loses usable learning rates as it grows. The three larger scaled models share a minimum.">
</div>
<figcaption class="cap"><strong>Fig. 2.</strong> Dots mark the best visible settings. With standard scaling (left), the smallest model does best at \(\log_2\eta=-8\). The sweep extends down to \(-15\), a 128-fold reduction, yet the 384-wide, 24-layer run has no usable point. With scaled updates (right), the three larger models share a minimum at \(-4\), with validation MSE between 0.27 and 0.31.</figcaption>
</figure>

The four pairs of width and depth are $(64,4)$, $(128,8)$, $(256,16)$
and $(384,24)$. The plot omits losses of 2.45 or more, including runs
stopped for divergence. This comparison changes several settings at
once. It cannot tell us how much of the gain comes from $1/L$ alone.

<h2 id="scaling-laws">4. What sets a scaling exponent?</h2>

Suppose we double the compute budget. How much of the remaining error
disappears? A **scaling law** summarizes the measured relation with a
power of the compute budget $C$.

$$
\mathcal E(C)-\mathcal E_\infty \approx A C^{-\alpha}.
$$

Here $\mathcal E$ is error, $\mathcal E_\infty$ is its fitted floor and
$A$ sets the scale. Doubling compute multiplies the gap above the floor
by $2^{-\alpha}$. A change in $A$ shifts the curve. A change in $\alpha$
alters the return on every doubling.

Think of fitting a function by weighting the kernel's features. The
smallest length of a weight vector that represents the function gives
its norm. Functions with finite norm form the kernel's
**reproducing kernel Hilbert space** (RKHS). This gives a precise
sense in which a target can be hard for the initial features.

[Bordelon, Atanasov and Pehlevan (2024 preprint, ICLR 2025)](https://arxiv.org/abs/2409.17858)
study a solvable model in which the features can move. For hard targets
outside the initial kernel's RKHS, feature learning can improve the
exponents for both training time and compute. For easier targets the
exponents can stay the same.

> **Scope.** Experiments on nonlinear networks support the mechanism.
> The model leaves open which exponent to expect for a given language model.

<h2 id="optimization">5. The edge of stability</h2>

On a quadratic loss, a gradient descent step multiplies the displacement
along a direction of positive curvature $\lambda$ by $1-\eta\lambda$.
Here $\eta$ is the learning rate. At $\eta\lambda=2$ the displacement
reverses sign without shrinking.

In a network, the matrix of second derivatives of the loss, the
**Hessian** $H$, changes as training proceeds. Its largest eigenvalue
measures the sharpest upward curvature. Training often spends time
near the **edge of stability**, where the sharpest direction is close
to the quadratic threshold.

$$
S(\theta)=\lambda_{\max}(H(\theta)),\qquad
\eta S(\theta)\approx 2.
$$

Here $S$ denotes sharpness at parameters $\theta$. Loss can rise on one
step and fall on the next. If we average over those oscillations, we
often see a slow decrease.

A **Central Flow** is a differential equation for that smoothed path.
[Cohen, Damian and colleagues (ICLR 2025)](https://centralflows.github.io/)
show how the size of the oscillations feeds back into the path. For
ordinary gradient descent with one active sharp direction, their
equation on the boundary takes the form

$$
\begin{aligned}
\frac{d\bar\theta}{dt}
&= -\eta\nabla\mathcal L(\bar\theta)
   -\frac{\eta}{2}\sigma^2(t)\nabla S(\bar\theta),\\
S(\bar\theta)&=2/\eta.
\end{aligned}
$$

Time $t$ counts steps. The first term follows the loss gradient at the
averaged parameters $\bar\theta$. The second points toward lower
sharpness. Its strength depends on the oscillation variance
$\sigma^2(t)\ge 0$. The authors also compare their predictions with
the trajectories of adaptive optimizers.

> **Scope.** The clearest tests use deterministic updates. Sampling a
> minibatch introduces another source of noise. The boundary $2/\eta$
> belongs to ordinary gradient descent. An optimizer that rescales
> directions can have a different boundary.

## Two checks on small networks

For the first plot I used full-batch gradient descent on a three-layer
MLP with hyperbolic tangent activations. Automatic differentiation
computes Hessian–vector products. Applying them repeatedly steers a
random vector toward the eigenvector with the largest absolute eigenvalue.
The script uses 14 iterations, so this is a sharpness estimate when
positive curvature dominates.

The second plot compares optimizers on a separate regression task.
Input directions have unequal variances, with the variance of direction
$k$ proportional to $k^{-1.3}$. The Muon implementation uses five
Newton–Schulz steps on the larger matrices and a normalized update for
the output layer.

```python
def top_hessian_eig(net, X, y, n_iter=14):
    params = list(net.parameters())
    loss = F.mse_loss(net(X), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    v = [torch.randn_like(p) for p in params]
    norm = math.sqrt(sum(u.square().sum().item() for u in v))
    v = [vi / norm for vi in v]
    for _ in range(n_iter):
        gv = sum((g * vi).sum() for g, vi in zip(grads, v))
        hv = torch.autograd.grad(gv, params, retain_graph=True)
        eig = sum((u * w).sum().item() for u, w in zip(hv, v))
        norm = math.sqrt(sum((hvi * hvi).sum().item() for hvi in hv)) + 1e-12
        v = [hvi.detach() / norm for hvi in hv]
    return abs(eig)

def newton_schulz_msign(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() / (G.norm() + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if transposed else X
```

<figure class="figure">
<div class="plot" tabindex="0" role="region" aria-label="Figure 3, scroll horizontally on small screens">
<img src="../assets/dlt-eos-muon.svg" width="760" height="360" loading="lazy" alt="Sharpness oscillates near two different thresholds. On a separate task, Muon finishes with the lowest training error.">
</div>
<figcaption class="cap"><strong>Fig. 3.</strong> With learning rates 0.14 and 0.22, estimated sharpness crosses the dashed thresholds of 14.3 and 9.1 (left). Loss falls unevenly from 0.98 to 0.11. On the separate regression task (right), the final recorded training MSE is 0.023 for Muon, 0.033 for AdamW and 0.179 for SGD with momentum.</figcaption>
</figure>

<h2 id="in-context">6. Depth and in-context learning</h2>

In **in-context learning**, examples in the input change a model's
prediction while its weights stay fixed. If a transformer gets more
examples, does it still need as many layers?

[Bordelon, Letey and Pehlevan (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24d36eee157559e0d2549455fba28f6a-Abstract-Conference.html)
study this question for regression with deep linear self-attention.
Their [October 2025 preprint](https://arxiv.org/abs/2510.01098)
analyzes prediction error as width, depth, context length and training
time grow together. The answer depends on the covariance, which describes
how input variation is distributed across directions.

- **Fixed covariance.** When every context has the same covariance,
  including equal variance in all directions, depth helps only while
  the context is short enough to limit performance.
- **Rotating covariance.** When the directions of large and small
  variance rotate randomly between contexts, depth can still help
  with unlimited examples.

There is a second reason to care about depth. Some computations need
the result of one step before the next can start. The circuit class
$\mathsf{TC}^0$ allows a polynomial number of threshold gates in a
constant number of parallel layers. Each gate can read many bits and
check whether their sum reaches a threshold.

For fixed depth and precision growing logarithmically with input
length, a transformer that answers immediately has this circuit upper
bound. A **chain of thought** gives it extra serial steps because each
generated token becomes input to the next pass.
[Merrill and Sabharwal (October 2023 preprint, ICLR 2024)](https://arxiv.org/abs/2310.07923)
study how the number of such steps changes what it can compute.

The regression result concerns the usefulness of extra layers for
a particular distribution. The circuit bound concerns what an idealized
model can compute at all. Neither settles how a language model reasons
about a particular prompt.

<h2 id="compositional">7. Learning to reuse parts</h2>

Imagine a label that can be written as several different groups of
symbols. Each symbol can in turn be written several ways. A learner
that recognizes two groups as synonyms can reuse what it knows about
one whenever it sees the other.

This is the idea behind the **Random Hierarchy Model** of
[Cagnetta, Petrini, Tomasini, Favero and Wyart (July 2023 preprint, *Physical Review X*, July 2024)](https://arxiv.org/abs/2307.02129).
A random grammar assigns each symbol $m$ synonymous groups of $s$
children. Each group identifies its parent unambiguously. Starting
from one of $n_c$ classes, repeat the expansion for $L$ levels using a
vocabulary of size $v$ at each level.

The input has $d=s^L$ symbols. The number of possible inputs per class
grows much faster than the number of examples the authors' deep
networks needed.

$$
\begin{aligned}
\text{Inputs per class} &= m^{(d-1)/(s-1)},\\
P_* &\approx n_c\,m^L.
\end{aligned}
$$

The first line counts independent choices at every internal node.
The second is the empirical sample size $P_*$ at which test error
falls below a tenth of the random-guess error for the matched deep
architectures. At fixed $m$ and $s$, it grows as a power of $d$.

The networks begin to group synonyms when local correlations with
the label rise above sampling noise. In the maximal case
$n_c=v$ and $m=v^{s-1}$, the paper's fixed convolutional NTK still
makes substantial errors even with nearly all possible examples.

## Which part comes first?

For a polynomial in Boolean inputs, order the terms and count how
many previously unseen variables each term introduces. The smallest
possible value of the largest such jump is its **leap complexity**.
For example, consider the target from the opening.

$$
y = 0.25\,x_0 x_1 + 0.75\,x_0 x_1 x_2 x_3.
$$

Each of the 24 inputs is either $-1$ or $1$. Starting with the pair
$x_0 x_1$ introduces two variables. The four-way product adds just
two more. Starting with the larger term would require four at once.

[Abbe, Boix-Adserà and Misiakiewicz (February 2023 preprint, COLT 2023)](https://arxiv.org/abs/2302.11055)
study how SGD can learn such terms in stages. The network spends time
near a partially learned solution before another direction opens up.
They call this **saddle-to-saddle dynamics**. They prove results for
specific settings and conjecture a broader relation between leap
complexity and training time.

I compared two MLPs with a fixed infinite-width ReLU NTK. The code
computes the kernel between rows of two input matrices. It clips the
cosines just inside the endpoints before taking the inverse cosine.
Ridge regression then fits the labels with a small penalty on the
size of the solution.

```python
def relu_ntk_gram(A, B, d=24):
    c = torch.clamp((A @ B.T) / d, -0.9999, 0.9999)
    theta = torch.acos(c)
    gate = (math.pi - theta) / math.pi
    return torch.sin(theta) / math.pi + 2 * c * gate
```

<figure class="figure">
<div class="plot" tabindex="0" role="region" aria-label="Figure 4, scroll horizontally on small screens">
<img src="../assets/dlt-compositional-vs-ntk.svg" width="680" height="340" loading="lazy" alt="The fixed kernel leads with 64 examples. Both MLPs have lower test error at 2,048 examples.">
</div>
<figcaption class="cap"><strong>Fig. 4.</strong> On 1,500 test examples, the frozen NTK has the lowest MSE at 64 training examples. At 2,048 the order reverses. Test MSE is 0.566 for the frozen kernel, 0.054 for the shallow MLP and 0.029 for the four-layer MLP. The kernel error is \(19.6\times\) the four-layer error.</figcaption>
</figure>

> **Scope.** This Boolean example tests reuse of a pair of variables.
> It does not reproduce the random grammar or isolate depth from every
> other training choice. Language and images also involve rare events,
> memorized facts and highly uneven frequencies.

<h2 id="singular-geometry">8. Geometry after memorization</h2>

Two networks can make the same predictions even when their weights
differ. For instance, multiply a ReLU unit's incoming weights and bias
by two and halve its outgoing weights. Its contribution stays the same.

This matters when we count parameters. The **Fisher information matrix**
measures how sensitively a probability model responds to small parameter
changes. A direction that leaves the distribution unchanged can make
the matrix singular. Continuous rescalings, inactive units and redundant
factors can create such directions. Permuting neurons also gives
equivalent solutions, though a discrete permutation alone need not make
the local matrix singular.

## How much room is there near a good fit?

Bayesian evidence $Z_n$ averages the likelihood of $n$ observations
over the prior. It rewards a good fit that persists over a large region
of parameter space. Its negative logarithm is the **Bayesian free energy**
$F_n$.

For a regular model with $d$ identifiable parameters, the Bayesian
information criterion uses a penalty of $(d/2)\ln n$ on this scale.
Watanabe's **singular learning theory** describes how the penalty
changes when the usual local quadratic approximation fails.
The **real log canonical threshold** (RLCT), $\lambda$, measures how
quickly the prior mass near the best fit shrinks as we tighten the
allowed error.

$$
\begin{aligned}
F_n &= -\ln Z_n\\
&= n L_n(w^*) + \lambda\ln n\\
&\quad -(m-1)\ln\ln n + O_p(1).
\end{aligned}
$$

- $L_n(w^*)$ is the mean negative log likelihood at a population optimum.
- $\lambda$ replaces $d/2$ and can be smaller in a singular model.
  The integer $m$ is the multiplicity of the leading singularity.
- $O_p(1)$ denotes a remainder bounded in probability as $n$ grows.

At equal fit, a smaller $\lambda$ gives a smaller leading penalty.
Can we see a related change during training?

## A local measurement at a checkpoint

The **local learning coefficient** (LLC) describes the geometry near
one solution. [Lau, Furman, Wang, Murfet and Wei (August 2023 preprint)](https://arxiv.org/abs/2308.12108)
estimate it by measuring the excess loss of nearby weights.
**Stochastic gradient Langevin dynamics** (SGLD) adds Gaussian noise to
gradient steps to sample such weights. A restoring force keeps the
samples near the checkpoint $w^*$.

Write $\hat L_n$ for mean training loss. The following distribution
weights nearby samples by both their loss and their distance from $w^*$.

$$
\begin{aligned}
E(w) &= n\beta\,\hat L_n(w)
       + \tfrac{\gamma}{2}\lVert w-w^*\rVert^2,\\
p(w) &\propto \exp(-E(w)),\\
\hat\lambda(w^*) &= n\beta\bigl(
\mathbb E_p[\hat L_n(w)]-\hat L_n(w^*)\bigr).
\end{aligned}
$$

Here $E$ is the sampling energy and $\beta$ the inverse temperature.
The product $n\beta$ sets the weight on loss,
and $\gamma$ controls localization. The expectation averages over
weights drawn from $p$. Larger $\gamma$ keeps them closer to the checkpoint.

In [*The Developmental Landscape of In-Context Learning* (February 2024)](https://arxiv.org/abs/2402.02364),
plateaus and turns in the estimated LLC help identify **developmental
stages**, intervals during which a transformer learns particular
behaviors. Other geometric measurements look directly at features.
In **neural collapse**, the centers of the final-layer classes approach
a symmetric arrangement with equal pairwise angles. In **superposition**,
a layer represents more sparse features than it has dimensions by
letting their directions overlap.

## Addition modulo 59

I trained a network with AdamW and weight decay 0.8 to predict the
remainder of $a+b$ after division by 59. It fits the training pairs
long before it gets nearly all held-out pairs right. This delayed
generalization is called **grokking**.

Every 60 steps I estimated the LLC and measured the **effective rank**
of the hidden weight matrix. This counts how many singular directions
carry appreciable weight. The script normalizes the squared singular
values into probabilities and exponentiates their entropy.

For the LLC it takes 45 noisy full-batch steps, discards the first 12
and clips negative estimates to zero. Here $n\beta=120$ and $\gamma=12$.

```python
def estimate_llc_sgld(net, a_tr, b_tr, y_tr, n_steps=45,
                      eps=1.5e-4, gamma=12.0, nbeta=120.0):
    w_star = [p.detach().clone() for p in net.parameters()]
    base_loss = F.cross_entropy(net(a_tr, b_tr), y_tr).item()
    w_cur = [w.clone().requires_grad_(True) for w in w_star]
    losses = []
    for s in range(n_steps):
        inputs = w_cur[0][a_tr] + w_cur[0][b_tr]
        h = F.relu(F.linear(inputs, w_cur[1]))
        loss = F.cross_entropy(F.linear(h, w_cur[2]), y_tr)
        if s >= 12:
            losses.append(loss.item())
        grads = torch.autograd.grad(loss, w_cur)
        with torch.no_grad():
            for w, ws, g in zip(w_cur, w_star, grads):
                w.add_(nbeta * g + gamma * (w - ws), alpha=-0.5 * eps)
                w.add_(torch.randn_like(w), alpha=math.sqrt(eps))
    return max(0.0, nbeta * (sum(losses) / len(losses) - base_loss))
```

<figure class="figure">
<div class="plot" tabindex="0" role="region" aria-label="Figure 5, scroll horizontally on small screens">
<img src="../assets/dlt-grokking-llc.svg" width="760" height="360" loading="lazy" alt="Test accuracy catches up with training accuracy as the estimated local learning coefficient and effective rank decline.">
</div>
<figcaption class="cap"><strong>Fig. 5.</strong> At step 120, training accuracy is 100%, test accuracy is 45% and the estimated LLC is 102.4. By step 1,800, test accuracy reaches 99.7% and the estimate falls about \(12\times\) to 8.5. Effective rank falls from 59.0 at initialization to 33.0 at the end.</figcaption>
</figure>

> **Scope.** Watanabe's expansion describes exact Bayesian inference
> as $n\to\infty$. AdamW follows a path through parameter space.
> A short sampling run around one point on that path depends on the
> localization strength, temperature and step count. The two curves
> alone cannot establish what caused generalization.

<h2 id="reading">Reproduce the experiments</h2>

Run the [companion script](../code/dl_theory_experiments.py) from the
repository root with PyTorch and NumPy installed.

```bash
python3 code/dl_theory_experiments.py --run
```

The script writes measurements to `code/outputs/dl_theory_experiments.json` and regenerates all five SVGs.
The original run took about 40 seconds on one RTX 3090. Allow a few
minutes on CPU. Results can vary with hardware and PyTorch version.
To redraw the plots from a saved run, pass `--render-only path/to/results.json`.

## Further reading

| Question | Reading | Key assumption or quantity |
| --- | --- | --- |
| Finite width | [Roberts–Yaida–Hanin](https://arxiv.org/abs/2106.10165) | Criticality, $1/n$ expansion and the $L/n$ four-point vertex |
| Random matrix products &amp; isometry | [Pennington–Schoenholz–Ganguli](https://arxiv.org/abs/1711.04735) &amp; [Hanin–Nica](https://arxiv.org/abs/1812.05994) | S-transform at initialization and $L/n$ fluctuations |
| Bayesian inference | [Hanin–Zlokapa](https://doi.org/10.1103/xm8d-v66z) | Shaped nonlinearities and joint $\rho = LP/N$ limits |
| Changing features | [Bordelon–Pehlevan DMFT](https://arxiv.org/abs/2205.09653) | Parameterization and evolving collective kernels |
| Practical scaling &amp; operator norms | [CompleteP](https://arxiv.org/abs/2505.01618) &amp; [Modular Norm](https://arxiv.org/abs/2405.14813) | $1/L$ residual scaling, RMS-to-RMS norms and experimental scope |
| Why scaling exponents change | [Feature learning and scaling laws](https://arxiv.org/abs/2409.17858) | Target difficulty relative to the initial kernel |
| Oscillatory optimization | [Central flows](https://centralflows.github.io/) | Finite learning rates and deterministic versus stochastic dynamics |
| Why transformer depth helps | [In-context regression scaling](https://arxiv.org/abs/2510.01098) &amp; [CoT expressivity](https://arxiv.org/abs/2310.07923) | Task covariance, context length and circuit depth |
| Compositional depth advantage | [Random Hierarchy Model](https://arxiv.org/abs/2307.02129) &amp; [Leap complexity](https://arxiv.org/abs/2302.11055) | Tree grammars and stages of training |
| Singular geometry &amp; grokking | [Local Learning Coefficient](https://arxiv.org/abs/2308.12108) &amp; [Developmental landscape](https://arxiv.org/abs/2402.02364) | RLCT and local sampling estimates |

[Simon and colleagues (April 2026)](https://arxiv.org/abs/2604.21691)
use the term *learning mechanics* for the broader effort to connect
solvable models, scaling rules and observations about training. Their
perspective, *There Will Be a Scientific Theory of Deep Learning*, is a
guide to open questions.

I would start with the example that opened this post.
At 64 examples the fixed kernel wins. At 2,048 it trails both networks.
Can we predict where the curves cross from the way training changes
the similarity between inputs that share the same pair $x_0 x_1$?
That would connect a measurement made during training to an error on
examples the model has yet to see.

The [Random Matrices Meet Deep Learning series roadmap](rmt-deep-learning-series.html)
and the [Free Probability &amp; Deep Learning draft](free-probability-deep-learning.html)
go further into the spectral tools used here.
