# Material Models

:::info[What you will learn]
- the one method a material has to provide so that the solvers can use it,
- which models ship with FFTjax,
- how stress and tangent stiffness follow from a single energy function by automatic
  differentiation, so that no tangent has to be derived by hand,
- how the stiffness field is stored: one small matrix per phase instead of 81 numbers per voxel,
- how a fiber direction per voxel is handled.
:::

The solvers of [Three Formulations](formulations.md) need the material in exactly one place: when
they turn a strain field into a stress field, voxel by voxel. Everything a material model does
serves this step. This page describes the contract between solver and material, the two ways to
fulfill it, and the data structure that carries the result.

## 1. The contract

A linear elastic material is a fourth-order tensor $\mathbb{C}$ with
$\sigma = \mathbb{C}:\varepsilon$. The base class `MechanicalModel`
(`materialmodels/base.py`) asks for nothing else:

```python
from abc import ABC, abstractmethod
import jax.numpy as jnp

class MechanicalModel(ABC):
    """Stress-strain law as the FFT solver needs it: sigma = C : eps."""

    @abstractmethod
    def elastic_stiffness_tensor(self) -> jnp.ndarray:
        """(3, 3, 3, 3) elastic stiffness C_ijkl."""
        ...
```

A new linear material is a class with this one method. The problem functions take a list
`materials`, one model per phase, and an integer array `phase` that assigns a phase to each voxel
(see [Grid Discretization](../foundations/discretization.mdx#1-from-microstructure-to-voxels)).

For a nonlinear material the elastic tensor is only the stiffness of the virgin state. It still has
a use, for example for the reference medium, but the solver needs more: the stress at a given
strain and state, and the tangent. These models derive from `StatefulMechanicalModel` and implement
one more method for a single voxel:

```python
def stress(self, eps, state, d=None):      # (3, 3), state tuple, damage
    ...
    return sigma, new_state                # (3, 3), state tuple
```

`state` is the tuple of history variables, for example the plastic strain and the accumulated
plastic strain. `d` is the damage of a phase-field material and `None` for all others. The class
checks this: a damageable model called without `d` raises, and so does a plain model called with
one. Everything else, the tangent and the versions for whole fields, is derived from `stress`
(Section 3).

## 2. Models that ship with FFTjax

| Model | YAML `model:` key | Parameters | Kind |
|---|---|---|---|
| `LinearElasticIsotropic` | `isotropic_elastic` | $E$, $\nu$ | linear |
| `TransverseIsotropic` | `transverse_isotropic` | $E_L$, $E_T$, $G_{LT}$, $\nu_{LT}$, and one of $\nu_{TT}$, $G_{TT}$; `fiber_dir` | linear |
| `J2Plasticity` | `j2_plasticity` | $E$, $\nu$, hardening law | history |
| `DruckerPrager` | `drucker_prager` | as J2, plus friction $a_f$, dilatancy $a_g$ | history |
| `PhaseFieldIsotropic` | `phasefield_isotropic` | $E$, $\nu$, $\mathcal{G}_c$, energy split | damage |
| `PhaseFieldDruckerPrager` | `phasefield_drucker_prager` | Drucker-Prager plus $\mathcal{G}_c$ | history and damage |

`fftjax.materialmodels.factory.build_material` builds any of them from one entry of a `materials:`
list in a YAML config:

```yaml
materials:
  - {model: isotropic_elastic, name: epoxy, E: 3.0e3, nu: 0.35}
  - {model: transverse_isotropic, name: fiber, E_L: 242.0e3, E_T: 15.0e3,
     G_LT: 15.0e3, nu_LT: 0.2, G_TT: 7.0e3, fiber_dir: [0, 0, 1]}
```

Three remarks on the table:

- **Transverse isotropy has five constants.** The transverse plane is isotropic, so
  $G_{TT} = E_T / (2(1+\nu_{TT}))$. Give exactly one of $\nu_{TT}$ and $G_{TT}$; giving both or
  neither raises an error.
- **`fiber_dir` is required** for a transversely isotropic model in a config. There is no silent
  default along $z$.
- **`k_res` and `Gc`** appear on every mechanical model. They are read by fracture problems only
  (see [Phase-Field Fracture](../coupled/fracture.md)); an elastic solve ignores them.

The plasticity models are the subject of the [next page](plasticity.md). Transport problems use the
analogous `ConductivityModel` and `DiffusivityModel` with a second-order tensor, see
[Transport](../transport.md).

## 3. Stress and tangent by automatic differentiation

### 3.1 From an energy

Many material laws are most naturally written as a strain energy density $\psi(\varepsilon)$.
Stress and tangent stiffness are its first and second derivative:

$$
\sigma = \frac{\partial\psi}{\partial\varepsilon},
\qquad
\mathbb{C}_{\text{tan}} = \frac{\partial\sigma}{\partial\varepsilon}
= \frac{\partial^2\psi}{\partial\varepsilon\,\partial\varepsilon} .
$$

Deriving these by hand is where errors enter a material implementation, above all in the tangent.
JAX computes both from the code of $\psi$ itself ([Vigliotti and Auricchio 2021](../references.mdx#vigliotti-auricchio-2021); [Pundir and Kammer
2025](../references.mdx#pundir-kammer-2025)). The phase-field material is the clearest example. Its energy is split into a part that
damage degrades and a part that it does not,

$$
\psi(\varepsilon, d) = g(d)\,\psi^{+}(\varepsilon) + \psi^{-}(\varepsilon),
$$

and the model in `materialmodels/phasefield/isotropic.py` is, in essence:

```python
class PhaseFieldIsotropic(LinearElasticIsotropic, StatefulMechanicalModel):

    def psi(self, eps, d):
        psi_pos, psi_neg = self.psi_split(eps)                 # "amor" or "miehe"
        return degradation_at2(d, k=self.k_res) * psi_pos + psi_neg

    def stress(self, eps, state=(), d=None):
        eps = 0.5 * (eps + eps.T)
        return jax.grad(lambda e: self.psi(e, d))(eps), ()     # sigma = d psi / d eps
```

There is no tangent formula in the class. The base class obtains it by differentiating `stress`
once more.

A tangent that is the second derivative of a scalar is symmetric in its two index pairs,
$\mathbb{C}_{\text{tan},ijkl} = \mathbb{C}_{\text{tan},klij}$, and it is consistent with the stress
by construction. Both properties are what CG and Newton rely on.

:::note[Why not simply degrade the stiffness?]
A common shortcut is $\sigma = g(d)\,\mathbb{C}:\varepsilon$. It degrades tension and compression
alike, so a crack would not close under pressure. Differentiating the split energy leaves
$\psi^{-}$, and with it the compressive response, untouched.
:::

### 3.2 From a stress update

Plasticity has no closed-form energy to differentiate. Its stress follows from a return mapping
(see [Plasticity](plasticity.md)). The same machinery applies one level lower: the tangent is the
derivative of the stress update with respect to the strain,
$\mathbb{C}_{\text{tan}} = \partial\sigma/\partial\varepsilon$, taken by `jax.jacfwd` through the
return-mapping code. This is the consistent (algorithmic) tangent that Newton needs.

### 3.3 Six directions instead of nine

A symmetric strain has six independent components. `stress_and_mandel_tangent`
(`materialmodels/tensors.py`) therefore differentiates in Mandel coordinates (Section 4.1): it maps
a 6-vector to a strain, calls `stress`, and maps the result back to a 6-vector. Forward-mode
differentiation of this function needs six directions instead of nine and returns the
$6\times6$ tangent directly.

`StatefulMechanicalModel.stress_and_tangent_field` applies this to all voxels with `jax.vmap`.

:::warning[Two rules for a differentiable stress function]
- **Symmetrize the strain inside `stress`.** The derivative is taken with respect to independent
  components. Without `eps = 0.5 * (eps + eps.T)` the tangent comes out wrong for the shear terms.
- **Keep discarded branches finite.** `jnp.where(cond, a, b)` differentiates both `a` and `b`. If
  the branch that is thrown away evaluates to `inf` or `nan`, for example a division by a yield
  radius of zero, the derivative of the *kept* branch becomes `nan` as well. Guard denominators and
  square roots before the `where`.
:::

## 4. How the stiffness field is stored

### 4.1 Mandel notation

A minor-symmetric fourth-order tensor has 36 independent entries and fits into a $6\times6$
matrix. FFTjax uses the Mandel form, in which the shear rows and columns carry a factor
$\sqrt2$:

$$
\varepsilon_{\text{M}} = \big(\varepsilon_{11}, \varepsilon_{22}, \varepsilon_{33},
\sqrt2\,\varepsilon_{12}, \sqrt2\,\varepsilon_{13}, \sqrt2\,\varepsilon_{23}\big),
\qquad
\sigma_{\text{M}} = \mathbb{C}_{\text{M}}\,\varepsilon_{\text{M}} .
$$

Stress and strain are converted by the same rule, so the inner product is preserved:
$\sigma_{\text{M}}\cdot\varepsilon_{\text{M}} = \sigma:\varepsilon$. As a consequence
$\mathbb{C}_{\text{M}}$ is symmetric whenever $\mathbb{C}$ is major-symmetric, and the CG operator
keeps its symmetry. Voigt order, without these factors, is used only for writing result files.

### 4.2 One matrix per phase

A dense stiffness field holds $3^4 = 81$ numbers per voxel, 648 bytes in double precision. For a
two-phase composite almost all of that is repetition. `assemble_C_field(materials, phase)` returns
a `PhaseStiffness` instead (`materialmodels/stiffness.py`):

$$
\mathbb{C}(\mathbf{x}) = s(\mathbf{x})\; \mathbf{R}(\mathbf{x}) \star \mathbb{C}_{\text{M}}^{\,(p(\mathbf{x}))}
$$

| Part | Shape | Content |
|---|---|---|
| `C_stack` | `(n_phase, 6, 6)` | one Mandel matrix per phase |
| `phase` | `(Nv,)` | phase index $p(\mathbf{x})$ |
| `scale` | `(Nv,)` or absent | scalar factor $s(\mathbf{x})$ per voxel |
| `direction` | `(3, Nv)` or absent | fiber direction per voxel, defines the rotation $\mathbf{R}(\mathbf{x})$ |

The memory per voxel drops from 648 bytes to the few bytes of the phase index. The solvers never
ask for the tensor itself. They call `C_field.apply(eps)`, which returns the stress field, and
`C_field.mean()`, the voxel average used for reference media and preconditioners.

All stiffness containers share this small interface (`StiffnessField`):

| Class | Stores per voxel | Used for |
|---|---|---|
| `PhaseStiffness` | phase index, optional scale and direction | phase-wise constant elasticity |
| `MandelStiffness` | a $6\times6$ matrix, 36 numbers | strain-dependent tangents (plasticity, fracture) |
| `DenseStiffness` | the full $3\times3\times3\times3$ tensor, 81 numbers | tests and comparison |

A raw `(3, 3, 3, 3, Nv)` array is still accepted wherever a stiffness field is expected and is
wrapped in a `DenseStiffness`.

:::tip[The scale field]
`scale` covers the frequent case that only one modulus varies in space. In the
[cure simulation](../coupled/cure.md) the matrix modulus depends on the local degree of cure and
temperature; the field is stored as the phase matrix times one number per voxel.
:::

### 4.3 Fiber directions per voxel

In a woven or CT-derived microstructure the fiber direction changes from voxel to voxel. A
`TransverseIsotropic` material accepts `fiber_dir` either as one direction or as a field of shape
`(3, Nv)` over the whole grid (`fiber_dir: from_input` in a config passes the orientations read
from the geometry file).

The stiffness is not rotated and stored per voxel. `PhaseStiffness` keeps the reference matrix,
with the fiber along the local $z$ axis, and applies the rotation on the fly:

$$
\sigma = \mathbf{R}\,\big[\mathbb{C}_{\text{ref}} : (\mathbf{R}^{\mathsf T}\varepsilon\,\mathbf{R})\big]\,\mathbf{R}^{\mathsf T},
\qquad \mathbf{R}\,\mathbf{e}_z = \mathbf{a}(\mathbf{x}) .
$$

The strain is rotated into the fiber frame, multiplied with the reference matrix, and the stress
is rotated back. A voxel whose direction is zero is left unrotated, so isotropic phases share the
same field.

:::warning[A direction is not a full orientation]
A direction fixes the rotation only up to a spin about the fiber. This is harmless for a
transversely isotropic material, which does not change under that spin, and wrong for an
orthotropic one. `assemble_C_field` checks the reference tensor and raises if it is not invariant
under a rotation about its local $z$ axis.
:::

## 5. Writing your own model

For a new **linear** material, implement `elastic_stiffness_tensor()` and return a
`(3, 3, 3, 3)` array. It then works with all three formulations, with mixed boundary conditions
and with domain decomposition.

For a new **nonlinear** material, derive from `StatefulMechanicalModel`, declare `state_names` and
`state_shapes`, and implement `stress(eps, state, d=None)` for one voxel, either as the gradient
of an energy or as a stress update. The tangent, the field versions and the Mandel storage come
from the base class. Write the function with `jax.numpy` only and follow the two rules of Section
3.3.

## Summary

- A material is a `MechanicalModel`. A linear one provides `elastic_stiffness_tensor()`, a
  nonlinear one additionally `stress(eps, state, d)` for a single voxel.
- The tangent stiffness is not coded by hand. It is the derivative of the stress, taken by
  `jax.jacfwd` in Mandel coordinates; the stress may itself be `jax.grad` of an energy.
- Stiffness is stored as Mandel $6\times6$ matrices. The $\sqrt2$ on the shear terms keeps the
  matrix symmetric.
- Phase-wise constant elasticity stores one matrix per phase and an index per voxel, with an
  optional scale and fiber direction per voxel. A dense field of 81 numbers per voxel is never
  built.

## Check yourself

<details>
<summary>A grid has 512³ voxels. How much memory would a dense stiffness field need in double precision?</summary>

$512^3 \approx 1.34\cdot10^8$ voxels times 648 bytes is about 87 GB. The phase index of the same
grid needs well under 1 GB.
</details>

<details>
<summary>Why is the autodiff tangent of an energy always major-symmetric?</summary>

It is a matrix of second derivatives of a scalar, and the order of differentiation does not
matter: $\partial^2\psi/\partial\varepsilon_{ij}\partial\varepsilon_{kl} =
\partial^2\psi/\partial\varepsilon_{kl}\partial\varepsilon_{ij}$.
</details>

<details>
<summary>Why do stress and strain get the same factor √2 on their shear components?</summary>

With the same factor on both, the product of the two 6-vectors equals the tensor contraction,
$\sigma_{\text{M}}\cdot\varepsilon_{\text{M}} = \sigma:\varepsilon$. A major-symmetric tensor
then becomes a symmetric $6\times6$ matrix, and an operator that is symmetric on tensor fields
stays symmetric on the stored vectors.
</details>

<details>
<summary>Your new plasticity model returns NaN tangents in elastic voxels, although the stress is correct. Where do you look first?</summary>

At a `jnp.where` whose discarded branch divides by zero or takes the square root of zero in the
elastic case. The value is discarded, its derivative is not.
</details>

## Further reading

- A. Vigliotti, F. Auricchio (2021). Automatic differentiation for solid mechanics. *Arch. Comput.
  Methods Eng.* 28, 875-895.
- M. Pundir, D. S. Kammer (2025). Simplifying FFT-based methods for solid mechanics with automatic
  differentiation. *Comput. Methods Appl. Mech. Engrg.* 435, 117572.
- S. Lucarini, M. V. Upadhyay, J. Segurado (2022). FFT based approaches in micromechanics:
  fundamentals, methods and applications. *Modelling Simul. Mater. Sci. Eng.* 30, 023002.
  Section 3.5 on nonlinear material behavior.

Next: [Plasticity](plasticity.md) applies the stress-update route to J2 and Drucker-Prager
plasticity and solves the resulting nonlinear cell problem with Newton's method.
