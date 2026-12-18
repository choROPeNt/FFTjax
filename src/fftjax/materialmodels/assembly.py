"""Per-voxel property fields from a materials list and a phase-index field."""

from collections.abc import Sequence
from typing import Any, cast

import jax
import jax.numpy as jnp

from fftjax.materialmodels.base import MechanicalModel, TransportModel
from fftjax.materialmodels.phasefield.degradation import degradation_at2
from fftjax.materialmodels.phasefield.driving_force import strain_energy_split
from fftjax.materialmodels.stiffness import MandelStiffness, PhaseStiffness
from fftjax.materialmodels.tensors import check_spin_invariant, isotropic_equivalent_lame, tensor4_to_mandel


def _per_voxel_direction(m) -> jnp.ndarray | None:
    """A material's per-voxel fiber direction (3, Nv), or None if it has none."""
    d = getattr(m, "fiber_dir", None)
    return d if d is not None and jnp.ndim(d) > 1 else None


def assemble_C_field(
    materials: Sequence[MechanicalModel],
    phase: jnp.ndarray,
) -> PhaseStiffness:
    """
    Per-voxel stiffness from a sharp phase assignment, as a PhaseStiffness:
    one Mandel matrix per phase, plus a per-voxel direction when a material
    has a per-voxel ``fiber_dir`` (TransverseIsotropic; its reference tensor,
    rotated on the fly). Never a dense (3, 3, 3, 3, Nv) field; the solvers
    shard it themselves. Nonlinear materials contribute their elastic tensor
    (see ``assemble_local_update`` for the tangent).

    Parameters
    ----------
    materials : MechanicalModel per phase (0-based)
    phase     : (Nv,) int phase index

    Returns
    -------
    C_field : PhaseStiffness
    """
    Nv = phase.shape[0]
    C_list, direction = [], None
    for i, m in enumerate(cast(Sequence[Any], materials)):
        d = _per_voxel_direction(m)
        if d is None:
            C = m.elastic_stiffness_tensor()
            if C.ndim != 4:
                raise ValueError(f"materials[{i}] ({m}) has a per-voxel stiffness but no "
                                 "per-voxel fiber_dir; assemble_C_field cannot compress it")
            C_list.append(C)
            continue
        if d.shape[-1] != Nv:
            raise ValueError(
                f"materials[{i}] ({m}) has a per-voxel fiber_dir spanning {d.shape[-1]} "
                f"voxels, but the grid has Nv={Nv} -- it must span the whole grid, "
                "not just this material's own phase"
            )
        C_ref = m.reference_stiffness_tensor()
        check_spin_invariant(C_ref, f"materials[{i}] ({m}) reference stiffness")
        C_list.append(C_ref)
        direction = jnp.zeros((3, Nv), dtype=d.dtype) if direction is None else direction
        direction = jnp.where(phase == i, d, direction)
    return PhaseStiffness.from_tensors(C_list, phase, direction=direction)


def assemble_K_field(
    materials: Sequence[TransportModel],
    phase: jnp.ndarray,
) -> jnp.ndarray:
    """
    Per-voxel transport tensor (conductivity or diffusivity) from a sharp
    phase assignment (assemble_C_field for rank 2).

    Parameters
    ----------
    materials : TransportModel per phase (0-based)
    phase     : (Nv,) int phase index

    Returns
    -------
    K_field : (3, 3, Nv)
    """
    K_per_material = [m.transport_tensor() for m in materials]

    if all(K.ndim == 2 for K in K_per_material):
        K_stack = jnp.stack(K_per_material, axis=-1)
        return K_stack[..., phase]

    Nv = phase.shape[0]
    K_field = jnp.zeros((3, 3, Nv), dtype=K_per_material[0].dtype)
    for i, K_i in enumerate(K_per_material):
        if K_i.ndim == 2:
            K_i_field = jnp.broadcast_to(K_i[..., None], (3, 3, Nv))
        else:
            if K_i.shape[-1] != Nv:
                raise ValueError(
                    f"materials[{i}] ({materials[i]}) returned a per-voxel "
                    f"conductivity field spanning {K_i.shape[-1]} voxels, but the "
                    f"grid has Nv={Nv}"
                )
            K_i_field = K_i
        K_field = jnp.where(phase == i, K_i_field, K_field)
    return K_field


def assemble_capacity_field(materials: Sequence[TransportModel], phase: jnp.ndarray) -> jnp.ndarray:
    """(Nv,) storage capacity (rho c_p, or 1 for diffusion) from a sharp phase assignment."""
    return jnp.asarray([float(m.capacity) for m in materials])[phase]


def describe_materials(materials: Sequence[MechanicalModel | TransportModel]) -> None:
    """Print each material with its phase index."""
    for i, m in enumerate(materials):
        print(f"phase {i}: {m}")


def assemble_local_update(materials: Sequence[MechanicalModel], phase: jnp.ndarray):
    """
    ``local_update(eps_field, state) -> (sigma, C_tan, new_state)`` for
    ``solve_displacement_based_nonlinear``.

    Stateful materials are those with ``stress_and_tangent_field(eps,
    eps_p, alpha)`` (e.g. J2Plasticity, DruckerPrager); the rest are elastic.
    One shared ``(eps_p, alpha)`` state spans the grid; each material updates
    only its own phase's voxels.

    Parameters
    ----------
    materials : material per phase (0-based), any mix of stateless and stateful
    phase     : (Nv,) int phase index

    Returns
    -------
    local_update : callable
    state0       : zero ``(eps_p_field, alpha_field)``
    """
    Nv = phase.shape[0]

    def local_update(eps_field, state):
        eps_p_field, alpha_field = state
        sigma  = jnp.zeros((3, 3, Nv))
        C_tan  = jnp.zeros((6, 6, Nv))
        eps_p_out = eps_p_field
        alpha_out = alpha_field

        for i, m in enumerate(cast(Sequence[Any], materials)):
            mask = (phase == i)
            if hasattr(m, "driving_force_field"):
                raise TypeError(
                    f"materials[{i}] ({m}) is a phase-field material: its stress "
                    "depends on the damage field, which this combinator has no "
                    "way to supply, so driving it here would silently return "
                    "UNDEGRADED stresses. Use "
                    "assemble_inelastic_pff_local_update and a fracture solve "
                    "(problems.phasefield_fracture), or swap the material for a plain "
                    "DruckerPrager if damage is not wanted"
                )
            if hasattr(m, "stress_and_tangent_field"):
                sigma_i, C_i, (eps_p_i, alpha_i) = m.stress_and_tangent_field(
                    eps_field, eps_p_field, alpha_field
                )
                eps_p_out = jnp.where(mask, eps_p_i, eps_p_out)
                alpha_out = jnp.where(mask, alpha_i, alpha_out)
            else:
                C_el = m.elastic_stiffness_tensor()
                sigma_i = jnp.einsum("ijkl,klm->ijm", C_el, eps_field)
                C_i = tensor4_to_mandel(C_el)[..., None]
            sigma = jnp.where(mask, sigma_i, sigma)
            C_tan = jnp.where(mask, C_i, C_tan)

        return sigma, MandelStiffness(C_tan), (eps_p_out, alpha_out)

    state0 = (jnp.zeros((3, 3, Nv)), jnp.zeros(Nv))
    return local_update, state0


def assemble_pff_local_update(materials: Sequence[MechanicalModel], phase: jnp.ndarray):
    """
    ``local_update(eps_field, d_field) -> (sigma, C_tan)`` for the phase-field staggered loop.

    Materials with ``psi_split`` (PhaseFieldIsotropic) use their autodiff
    ``stress_and_tangent_field``; others use ``degradation_at2(d) * C``.

    Parameters
    ----------
    materials : material per phase (0-based)
    phase     : (Nv,) int phase index

    Returns
    -------
    local_update : callable, (3, 3, Nv) and (Nv,) -> (3, 3, Nv), MandelStiffness
    """
    Nv = phase.shape[0]

    def local_update(eps_field, d_field):
        sigma = jnp.zeros((3, 3, Nv))
        C_tan = jnp.zeros((6, 6, Nv))

        for i, m in enumerate(cast(Sequence[Any], materials)):
            mask = (phase == i)
            if hasattr(m, "driving_force_field"):
                raise TypeError(
                    f"materials[{i}] ({m}) is a stateful phase-field material "
                    "(it carries plastic state), which this combinator cannot "
                    "drive -- its stress_and_tangent_field takes (eps, d, eps_p, "
                    "alpha, W_p), not (eps, d). Use "
                    "assemble_inelastic_pff_local_update, which problems.phasefield_fracture "
                    "selects automatically for such a material"
                )
            if hasattr(m, "psi_split"):
                sigma_i, C_i, _psi_pos_i = m.stress_and_tangent_field(eps_field, d_field)
            else:
                g = degradation_at2(d_field, k=m.k_res)
                C_elastic = m.elastic_stiffness_tensor()
                sigma_i = g * jnp.einsum("ijkl,klm->ijm", C_elastic, eps_field)
                C_i = tensor4_to_mandel(C_elastic)[..., None] * g
            sigma = jnp.where(mask, sigma_i, sigma)
            C_tan = jnp.where(mask, C_i, C_tan)

        return sigma, MandelStiffness(C_tan)

    # Called eagerly once per staggered sweep: op-by-op it took 155 ms at 256^2
    # (5.5 ms jitted) and landed on one device when eps was sharded.
    return jax.jit(local_update)


def _psi_pos_field(m: MechanicalModel, eps_field: jnp.ndarray) -> jnp.ndarray:
    """
    psi_pos (Nv,) of one material on every voxel: its own ``psi_split``, else
    the Amor split of its isotropized (lam, mu) -- exact for an isotropic
    material, an approximation for an anisotropic one.
    """
    psi_split = getattr(m, "psi_split", None)
    if psi_split is not None:
        return jax.vmap(psi_split)(eps_field.transpose(2, 0, 1))[0]
    lam, mu = isotropic_equivalent_lame(m.elastic_stiffness_tensor())
    return strain_energy_split(eps_field, lam, mu, "amor")[0]


def assemble_pff_driving_force(materials: Sequence[MechanicalModel], phase: jnp.ndarray):
    """
    ``driving_force(eps_field) -> psi_pos`` (3, 3, Nv) -> (Nv,), each phase by
    its own split (``_psi_pos_field``); the stateless counterpart of
    ``assemble_inelastic_pff_local_update``'s driving force.
    """
    Nv = phase.shape[0]

    def driving_force(eps_field):
        psi_pos = jnp.zeros(Nv)
        for i, m in enumerate(materials):
            psi_pos = jnp.where(phase == i, _psi_pos_field(m, eps_field), psi_pos)
        return psi_pos

    return jax.jit(driving_force)


def assemble_inelastic_pff_local_update(
    materials: Sequence[MechanicalModel], phase: jnp.ndarray,
):
    """
    Callables for problems.phasefield_fracture when a phase is both plastic and damageable
    (PhaseFieldDruckerPrager, duck-typed on ``driving_force_field``); other
    materials fall back and leave the plastic slots untouched, so phases mix
    freely.

    Returns
    -------
    local_update  : (eps (3, 3, Nv), d (Nv,), state) -> (sigma, C_tan, new_state)
    driving_force : (eps, state) -> (drive, psi_pos), (Nv,) each
    state0        : (eps_p, alpha, W_p), zeros -- three slots, W_p the plastic work
    """
    Nv = phase.shape[0]

    def local_update(eps_field, d_field, state):
        eps_p_field, alpha_field, W_p_field = state
        sigma = jnp.zeros((3, 3, Nv))
        C_tan = jnp.zeros((6, 6, Nv))
        eps_p_out, alpha_out, W_p_out = eps_p_field, alpha_field, W_p_field

        for i, m in enumerate(cast(Sequence[Any], materials)):
            mask = (phase == i)
            if hasattr(m, "driving_force_field"):
                sigma_i, C_i, (eps_p_i, alpha_i, W_p_i) = m.stress_and_tangent_field(
                    eps_field, d_field, eps_p_field, alpha_field, W_p_field
                )
                eps_p_out = jnp.where(mask, eps_p_i, eps_p_out)
                alpha_out = jnp.where(mask, alpha_i, alpha_out)
                W_p_out   = jnp.where(mask, W_p_i, W_p_out)
            elif hasattr(m, "psi_split"):
                # PhaseFieldIsotropic-style: damage but no plastic state, so
                # its state slots stay exactly as they came in.
                sigma_i, C_i, _psi_pos_i = m.stress_and_tangent_field(eps_field, d_field)
            else:
                # Plain elastic: uniform AT2 degradation of a constant
                # stiffness, identical to assemble_pff_local_update's fallback.
                g = degradation_at2(d_field, k=m.k_res)
                C_elastic = m.elastic_stiffness_tensor()
                sigma_i = g * jnp.einsum("ijkl,klm->ijm", C_elastic, eps_field)
                C_i = tensor4_to_mandel(C_elastic)[..., None] * g
            sigma = jnp.where(mask, sigma_i, sigma)
            C_tan = jnp.where(mask, C_i, C_tan)

        return sigma, MandelStiffness(C_tan), (eps_p_out, alpha_out, W_p_out)

    def driving_force(eps_field, state):
        eps_p_field, _alpha_field, W_p_field = state
        drive   = jnp.zeros(Nv)
        psi_pos = jnp.zeros(Nv)

        for i, m in enumerate(cast(Sequence[Any], materials)):
            mask = (phase == i)
            if hasattr(m, "driving_force_field"):
                # Evaluated on the ELASTIC strain, and carrying the plastic
                # work -- the material owns both, since only it knows beta_p.
                drive_i, psi_pos_i = m.driving_force_field(
                    eps_field, eps_p_field, W_p_field)
            else:
                # No plastic strain in this phase, so elastic strain IS the
                # total strain and psi_pos alone drives the crack.
                psi_pos_i = _psi_pos_field(m, eps_field)
                drive_i = psi_pos_i
            drive   = jnp.where(mask, drive_i, drive)
            psi_pos = jnp.where(mask, psi_pos_i, psi_pos)

        return drive, psi_pos

    state0 = (jnp.zeros((3, 3, Nv)), jnp.zeros(Nv), jnp.zeros(Nv))
    return local_update, driving_force, state0
