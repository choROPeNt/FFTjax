# Structure-Property Surrogates

:::info[What you will learn]
- what a structure-property map is and why it is learned instead of computed everywhere,
- how Gaussian process regression predicts a property and, with it, its own uncertainty,
- what the kernel and its hyperparameters mean and how they are fitted,
- how active learning uses the uncertainty to choose the next simulation,
- what FFTjax provides for this and where its limits are.
:::

One simulation answers one question: what is the property of *this* microstructure? Materials
design asks a different one: how does the property change *across* microstructures? Answering it
by brute force means simulating every realization. A fracture simulation of one cell takes minutes
to hours, and an ensemble of micrograph windows easily has hundreds of realizations.

A surrogate model closes the gap. A few simulations train a cheap regression model that predicts
the property of all other realizations. The model used here, a Gaussian process, also says how sure
it is, and that second piece of information tells us which simulation to run next.

## 1. The map to be learned

Three ingredients define the task.

| Ingredient | Symbol | Example |
|---|---|---|
| Descriptor vector of a microstructure | $\mathcal{D} \in \mathbb{R}^d$ | fiber volume fraction and a few principal-component scores of the two-point statistics |
| Property from a simulation | $\mathcal{P}$ | effective modulus, transverse strength, permeability |
| Ensemble | $\{\mathcal{D}_1, \dots, \mathcal{D}_M\}$ | all realizations, for example the windows cut from a set of micrographs |

The descriptors come from the previous page,
[Microstructure Descriptors](descriptors.md). They have to be few: a regression in $d$ dimensions
needs a number of realizations that grows quickly with $d$, so a full correlation map is first reduced
to a handful of scores. The property comes from any FFTjax problem. A function that maps a
microstructure to one scalar by one solve is called an *extractor*
(`fftjax.learning.extractors.effective_modulus` is the built-in example).

Each simulation yields one labeled pair $(\mathcal{D}_i, \mathcal{P}_i)$. The surrogate is a
function fitted to these pairs.

## 2. Gaussian process regression

A Gaussian process (GP) does not assume a formula for the map, such as a line or a polynomial. It
assumes only how *similar* the property is at two nearby descriptor vectors, and lets the data
decide the rest:

$$
\mathcal{P}(\mathcal{D}) \sim \mathcal{GP}\big(\mathcal{M}(\mathcal{D}),\, \mathcal{K}(\mathcal{D}, \mathcal{D}')\big).
$$

- The **mean function** $\mathcal{M}$ is what the model predicts far away from all data. FFTjax
  uses a constant, $\mathcal{M}(\mathcal{D}) = m_0$.
- The **kernel** $\mathcal{K}$ is the covariance of the property at two points. It encodes the
  similarity assumption.

### The kernel

The default is the Matérn-5/2 kernel,

$$
\mathcal{K}(\mathcal{D}, \mathcal{D}') = s_f^2 \Big(1 + \sqrt{5}\, r + \tfrac{5}{3}\, r^2\Big) \exp\big(-\sqrt{5}\, r\big),
\qquad
r = \frac{\lVert \mathcal{D} - \mathcal{D}' \rVert}{\ell} .
$$

It depends only on the distance between the two descriptor vectors, measured in units of the
length scale $\ell$. Three numbers control the model:

| Hyperparameter | Meaning | Too small | Too large |
|---|---|---|---|
| length scale $\ell$ | distance over which the property stays similar | wiggly fit, no generalization | flat fit, real structure smoothed away |
| signal standard deviation $s_f$ | how far the property moves away from $m_0$ | overconfident | uncertainty inflated |
| noise standard deviation $s_n$ | scatter of the property at one descriptor value | forced through every point | data explained away as noise |

:::note[Why there is noise in a deterministic simulation]
The same simulation always returns the same number, yet $s_n$ is not zero. Two realizations
with the same descriptor vector are still different microstructures: a few scores do not fix the
position of every fiber. The part of the property that the descriptors do not explain appears to
the model as noise. A large fitted $s_n$ therefore says that the descriptors are missing
something.
:::

### The prediction

Let the $n$ simulated descriptors give the kernel matrix
$\mathbf{K}_{ij} = \mathcal{K}(\mathcal{D}_i, \mathcal{D}_j)$ and the property vector $\mathbf{y}$,
and let $\mathbf{k}_*$ hold the kernel between a new point $\mathcal{D}_*$ and all simulated ones.
Conditioning the process on the data gives a normal distribution for the property at the new
point, with

$$
\mu_{\mathrm{GP}}(\mathcal{D}_*) = m_0 + \mathbf{k}_*^\top \big(\mathbf{K} + s_n^2 \mathbf{I}\big)^{-1} (\mathbf{y} - m_0),
\qquad
s_{\mathrm{GP}}^2(\mathcal{D}_*) = \mathcal{K}(\mathcal{D}_*, \mathcal{D}_*) - \mathbf{k}_*^\top \big(\mathbf{K} + s_n^2 \mathbf{I}\big)^{-1} \mathbf{k}_* .
$$

Read the two formulas as follows. The mean is $m_0$ plus a weighted sum of the observed deviations,
with large weights for simulated points close to $\mathcal{D}_*$. The variance starts at the prior
value $s_f^2$ and is *reduced* by every nearby simulation. It does not depend on the simulated
values $\mathbf{y}$ at all, only on where simulations were made.

### Fitting the hyperparameters

The hyperparameters $m_0$, $s_f$, $\ell$ and $s_n$ are not set by hand. They are chosen to maximize
the probability of the observed data under the model, the marginal likelihood

$$
\log p(\mathbf{y}) = -\tfrac{1}{2} (\mathbf{y} - m_0)^\top \mathbf{K}_y^{-1} (\mathbf{y} - m_0)
- \tfrac{1}{2} \log \lvert \mathbf{K}_y \rvert - \tfrac{n}{2} \log 2\pi,
\qquad \mathbf{K}_y = \mathbf{K} + s_n^2 \mathbf{I} .
$$

The first term rewards fitting the data, the second penalizes needlessly flexible models, so the
balance between the two failure columns of the table above is found automatically. FFTjax
minimizes $-\log p(\mathbf{y})$ with the Adam optimizer of Optax, with the gradient from automatic
differentiation in GPJax.

## 3. Active learning

The variance formula has a consequence worth stating on its own: **the model knows where it knows
little before any simulation is run there.** Active learning uses exactly that.

![One active-learning step in one dimension](/img/theory/datadriven_active_learning.png)

*A GP fitted to eight simulations (dots) of a map that is unknown in practice (dashed). The band is
$\mu_{\mathrm{GP}} \pm 2 s_{\mathrm{GP}}$. It is tight near the data and wide in the gap, and the
next simulation (diamond) goes where it is widest.*

The loop:

1. **Initial set.** Choose a few realizations that are spread out in descriptor space by
   farthest-point sampling: start with the realization nearest the center of the ensemble, then
   repeatedly add the realization that is farthest from all chosen ones.
2. **Simulate** the chosen realizations.
3. **Fit** the GP to all simulated pairs.
4. **Predict** $\mu_{\mathrm{GP}}$ and $s_{\mathrm{GP}}$ for the whole ensemble.
5. **Acquire.** Pick the realization with the largest $s_{\mathrm{GP}}$ among those not yet
   simulated.
6. **Repeat** from step 2 until the largest posterior variance in the ensemble,
   $\max s_{\mathrm{GP}}^2$, falls below a tolerance, or a budget of rounds is spent.

Simulations are spent where the surrogate is least certain. A grid or random sampling of the
descriptor space puts most of its points where the map is already known.

:::tip[A free test set]
Before a newly acquired realization is simulated, the GP has already predicted it. Keeping this
prediction and comparing it with the simulation afterwards gives an honest error measure in every
round, on points the model has not seen.
:::

Two refinements matter in practice:

- **Batches.** If several simulations can run side by side, a round should pick several
  realizations. Taking simply the top few would put them all in the same uncertain spot. A greedy
  selection that lowers the score around each pick spreads the batch.
- **Several properties.** With one GP per property, the acquisition can sum their variances, each
  divided by the variance of that property's training values so that units and magnitudes do not
  decide.

:::note[Exploring is not optimizing]
Maximum-variance acquisition learns the map everywhere. If the goal is the best microstructure,
not the whole map, the same posterior feeds a target-seeking acquisition (Bayesian optimization),
which trades the predicted mean against the uncertainty.
:::

## 4. In FFTjax

`fftjax.learning.surrogates.GPSurrogate` wraps exact GP regression in GPJax.

```python
import numpy as np
from fftjax.learning.surrogates import GPSurrogate

lo, hi = X_ensemble.min(axis=0), X_ensemble.max(axis=0)            # descriptor bounds of the whole ensemble
gp = GPSurrogate().fit(X_ensemble[simulated], y, x_bounds=(lo, hi), verbose=False)

mean, var = gp.predict(X_ensemble)                             # original units of y
score = np.sqrt(var)
score[simulated] = -np.inf
next_index = int(np.argmax(score))                         # simulate this one next
```

| Detail | What the class does |
|---|---|
| Kernel and mean | Matérn-5/2 and constant by default; any GPJax kernel or mean function can be passed, including sums and products |
| Scaling | inputs are min-max normalized, the property is standardized; predictions come back in original units |
| Fit | Adam on the negative marginal log-likelihood, `num_iters=500`, `lr=0.01` by default |
| `predict(X, noise=False)` | mean and variance of the latent map; `noise=True` adds $s_n^2$, the variance of a new observation |
| `noise_std` | the fitted $s_n$ in original units |

:::warning[Fix the normalization in a growing loop]
Without `x_bounds`, the inputs are normalized by the range of the current training set, which
changes in every round and with it the meaning of the length scale. Pass the bounds of the whole
ensemble, as in the snippet above.
:::

For the acquisition, use the variance of the latent map (`noise=False`). The noise is the same
everywhere and cannot be reduced by another simulation.

The loop itself is a few lines of Python around the simulation. The
[structure-property example](../../examples/structure-property.md) fits the surrogate for the
effective modulus over the fiber volume fraction on an evenly spaced sweep and refits it as the
data grows. The scripts behind the paper's application (`scripts/paper/spr_active_learning*.py`)
run the full loop on micrograph windows, with the fiber volume fraction and principal-component
scores as inputs and transverse strength and permeability as properties. They run a fixed number of
rounds instead of testing a variance tolerance.

### A class instead of a number

Some outcomes are classes, not numbers: whether the crack runs through the cell or stops, for
example. `fftjax.learning.surrogates.GPClassifier` handles the binary case. A latent function
$f$ with a GP prior is squashed to a probability with the standard normal distribution function
$\Phi$ (probit),

$$
p(\text{class 1} \mid \mathbf{x}) = \Phi\big(f(\mathbf{x})\big) ,
$$

and the posterior of $f$, no longer Gaussian, is approximated by a Gaussian at its mode (Laplace
approximation; Rasmussen & Williams 2006, Chapter 3). The predicted probability averages $\Phi$
over the uncertainty of $f$: far from all labels it returns to the overall rate, not to 0 or 1.

```python
from fftjax.learning.surrogates import GPClassifier

clf = GPClassifier().fit(X_ensemble[simulated], through, x_bounds=(lo, hi))   # labels 0 / 1
p = clf.predict(X_ensemble)                                                   # p(through crack)
```

The kernel is a Matérn-5/2 with one length per input. The hyperparameters carry weak log-normal
priors, because a handful of labels alone drives the likelihood to a zero length or an infinite
variance. Judge the classifier against the constant rate of the labels (log-loss or Brier score,
leave-one-out or on a test set): with few labels it will often not beat it.

## 5. Limits

- **Dimension.** A stationary kernel on Euclidean distance works for a handful of descriptors.
  With tens of inputs all points are far from each other and the uncertainty stops being
  informative. Reduce first.
- **Cost.** Exact GP regression factorizes an $n \times n$ matrix, $\mathcal{O}(n^3)$. This is
  negligible next to the simulations for hundreds of realizations and becomes the bottleneck for many
  thousands.
- **The ensemble is the world.** The surrogate interpolates within the ensemble. Far outside the
  simulated descriptors it returns $m_0$ with large uncertainty, which is honest but not useful.
- **Descriptors decide.** No surrogate recovers information the descriptors have discarded. A
  noise level that stays high as data is added points to the descriptors, not to the model.

## Summary

- A structure-property map takes a short descriptor vector to a simulated property. It is learned
  from a few simulations because each one is expensive.
- A Gaussian process predicts a mean and a standard deviation. The kernel states how similar the
  property is at nearby descriptors; its hyperparameters are fitted by maximizing the marginal
  likelihood.
- The posterior variance depends only on where simulations were made. Active learning simulates
  the realization where it is largest.
- Start from a farthest-point set, keep the pre-simulation predictions as a test, spread batches,
  and normalize with the bounds of the whole ensemble.

## Check yourself

<details>
<summary>The posterior variance does not depend on the simulated property values. Why does the next pick still change after a new simulation?</summary>

For two reasons. The new point reduces the variance in its neighborhood directly. And the
hyperparameters are refitted with the new value included, which changes the length scale and the
noise level and thereby the variance everywhere.
</details>

<details>
<summary>After 50 simulations the fitted noise standard deviation is a third of the scatter of the property. What does that tell you?</summary>

About a ninth of the variance of the property (the square of one third) comes from differences
between microstructures that the descriptors cannot tell apart. More simulations will not remove
it. A further descriptor that captures the missing feature would.
</details>

<details>
<summary>Why is farthest-point sampling preferred over random sampling for the initial set?</summary>

A random selection follows the density of the ensemble and puts most points in its crowded center. The GP
then starts with large uncertainty at the edges, where the property often differs most.
Farthest-point sampling covers the ensemble evenly with the same number of simulations.
</details>

<details>
<summary>Should the acquisition use predict(X, noise=True)?</summary>

No. Adding the noise variance raises the score by the same amount everywhere, and the noise at a
point is not reduced by simulating there. The variance of the latent map is the part that a new
simulation can lower.
</details>

## Further reading

- C. E. Rasmussen, C. K. I. Williams (2006). *Gaussian Processes for Machine Learning.* MIT Press.
- T. Pinder, D. Dodd (2022). GPJax: A Gaussian Process Framework in JAX. *J. Open Source Softw.*
  7(75), 4455.
- S. Torquato (2002). *Random Heterogeneous Materials.* Springer.
- Example: [Structure-Property Linkage](../../examples/structure-property.md).

This is the last page of the theory part. The [Examples](../../examples/index.mdx) show the
methods at work.
