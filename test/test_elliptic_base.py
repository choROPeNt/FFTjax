"""
Standalone test for EllipticSolver (solvers/elliptic/base.py) /
EllipticSolution (solvers/types.py) and the problem increments wrapping it.

1. EllipticSolver is a real ABC: neither it nor a subclass without solve()
   can be instantiated.
2. EllipticSolution (with its SolveStatus) is a genuine JAX pytree;
   potential=None adds no leaf; bool() of a SolveStatus raises.
3. A minimal concrete solver satisfies the contract for both ranks:
   (3, 3, Nv) elasticity and (3, Nv) conduction fields.
4. ElasticIncrement/TransportIncrement expose the solution under physics
   names and stay pytrees.

Usage
-----
    python -m pytest test/test_elliptic_base.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import pytest

from problems.elastic import ElasticIncrement
from problems.transport import TransportIncrement
from solvers.elliptic.base import EllipticSolver
from solvers.types import EllipticSolution, SolveStatus


# ── 1. EllipticSolver is a real ABC ──────────────────────────────────────────

with pytest.raises(TypeError):
    EllipticSolver()  # type: ignore[abstract]


class _Incomplete(EllipticSolver):
    pass


with pytest.raises(TypeError):
    _Incomplete()  # type: ignore[abstract]


# ── 2. EllipticSolution is a genuine pytree ──────────────────────────────────

sol = EllipticSolution(
    grad=jnp.zeros((3, 3, 4)), flux=jnp.ones((3, 3, 4)), delta=jnp.zeros((3, 3, 4)),
    grad_bar=jnp.zeros((3, 3)), status=SolveStatus(jnp.array(True), jnp.array(7), jnp.array(1e-8)),
)
leaves, treedef = jax.tree_util.tree_flatten(sol)
assert len(leaves) == 7, f"expected 7 leaves (potential=None adds none), got {len(leaves)}"
assert bool(sol.converged) and int(sol.status.iterations) == 7
with pytest.raises(TypeError):
    bool(sol.status)  # a status is not a flag: refuse rather than always be truthy
rebuilt = jax.tree_util.tree_unflatten(treedef, [x * 2 for x in leaves])
assert jnp.array_equal(rebuilt.flux, sol.flux * 2), "pytree round-trip must preserve field mapping"


# ── 3. minimal concrete solver, both ranks ───────────────────────────────────

class _Uniform(EllipticSolver):
    """Toy solver: grad = grad_bar broadcast, flux = K grad, no correction."""

    def __init__(self, Nv: int):
        self.Nv = Nv

    def solve(self, K_field, grad_bar, flux_goal=None):
        grad = jnp.broadcast_to(grad_bar[..., None], (*grad_bar.shape, self.Nv))
        if grad_bar.ndim == 2:
            flux = jnp.einsum("ijklm,klm->ijm", K_field, grad)
        else:
            flux = -jnp.einsum("ijm,jm->im", K_field, grad)
        return EllipticSolution(grad, flux, jnp.zeros_like(grad), grad_bar,
                                SolveStatus(jnp.array(True), 0, 0.0))


Nv = 8
I2 = jnp.eye(3)
I4s = 0.5 * (jnp.einsum('ik,jl->ijkl', I2, I2) + jnp.einsum('il,jk->ijkl', I2, I2))
C_field = jnp.broadcast_to(60.0 * I4s[..., None], (3, 3, 3, 3, Nv))
K_field = jnp.broadcast_to(2.0 * I2[..., None], (3, 3, Nv))

mech = _Uniform(Nv).solve(C_field, jnp.eye(3) * 1e-3)
assert isinstance(mech, EllipticSolution) and mech.grad.shape == (3, 3, Nv)
therm = _Uniform(Nv).solve(K_field, jnp.array([1.0, 0.0, 0.0]))
assert therm.grad.shape == (3, Nv) and jnp.allclose(therm.flux[0], -2.0)


# ── 4. problem increments: physics names over the same solution ──────────────

inc = ElasticIncrement(mech)
assert inc.eps is mech.grad and inc.sigma is mech.flux and inc.eps_bar is mech.grad_bar
assert bool(inc.converged)
assert len(jax.tree_util.tree_leaves(inc)) == 7
assert inc.statuses()["cg"] is mech.status

tinc = TransportIncrement(therm._replace(potential=jnp.zeros(Nv)))
assert tinc.grad is therm.grad and tinc.flux is therm.flux and tinc.u_prime.shape == (Nv,)
assert set(tinc.macroscopic()) >= {"grad_T_bar", "flux_bar"}
assert len(jax.tree_util.tree_leaves(tinc)) == len(jax.tree_util.tree_leaves(tinc.solution))

print("test_elliptic_base: all checks passed")
