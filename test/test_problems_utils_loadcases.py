"""
problems/utils/loadcases.py: config -> load-case resolution (many load cases
on one microstructure). Pure config logic, no solve.

1. base6 is the six cases in post.fields.to_voigt's order (11, 22, 33, 12, 13, 23).
2. free_surfaces derives a different control mask per case.
3. No ``cases`` key: one case from the loading block (old single-case configs).
4. Arbitrary cases: component, per-case cycle overrides, explicit gammas.
5. BC precedence: case control > free_surfaces > run-level control.
6. Driving a stress-controlled component is rejected at resolve time.
7. eps_bar is symmetric and gamma is the engineering measure (eps_ij = gamma/2).
8. strain_symbol/stress_symbol match voigt_label.
9. driven_component finds the one loaded entry of a tensor eps_bar.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import numpy as np
import pytest

from fftjax.post.fields import _VOIGT_IJ
from fftjax.problems.utils.loadcases import (
    BASE_COMPONENTS, BASE_SIX, cycle_gammas, driven_component, free_surface_control,
    resolve_cases, select_cases, strain_symbol, stress_symbol, voigt_label,
)


def test_base6_in_voigt_order():
    cases = resolve_cases({"cases": "base6", "gamma_max": 0.02, "n_load": 2, "n_unload": 0, "n_reload": 0})
    assert [c.name for c in cases] == list(BASE_SIX)
    assert [(c.i, c.j) for c in cases] == list(_VOIGT_IJ)
    assert all(c.control is None for c in cases), "base6 must default to pure strain BC"
    assert [c.name for c in resolve_cases({"cases": ["xx", "yz"]})] == ["uniaxial_x", "shear_yz"]


def test_free_surfaces_mask_per_case():
    free = resolve_cases({"cases": "base6", "free_surfaces": True})
    by_name = {c.name: c for c in free}
    assert by_name["uniaxial_x"].control == ((0, 1, 1), (1, 1, 1), (1, 1, 1))
    assert by_name["shear_xy"].control == ((1, 0, 1), (0, 1, 1), (1, 1, 1))
    for c in free:
        expected = tuple(tuple(int({a, b} != {c.i, c.j}) for b in range(3)) for a in range(3))
        assert c.control == expected, f"{c.name}: only the driven pair may be strain-controlled"
        assert c.stress_bar is not None and not np.any(c.stress_bar)
        assert c.control is not None and not c.control[c.i][c.j]
    assert len({c.control for c in free}) == 6


def test_single_case_from_loading_block():
    single = resolve_cases({"component": [0, 1], "gamma_max": 0.03, "n_load": 10, "n_unload": 15, "n_reload": 15})
    assert len(single) == 1
    assert (single[0].i, single[0].j) == (0, 1) and single[0].name == "xy"
    assert single[0].control is None
    assert np.allclose(single[0].gammas, cycle_gammas(0.03, 10, 15, 15))
    assert len(single[0].gammas) == 1 + 10 + 15 + 15
    assert single[0].gammas[0] == 0.0 and np.isclose(single[0].gammas[10], 0.03)
    assert (resolve_cases({})[0].i, resolve_cases({})[0].j) == (0, 1), "default component is the shear"


def test_arbitrary_cases():
    arb = resolve_cases({
        "gamma_max": 0.02, "n_load": 2, "n_unload": 0, "n_reload": 0,
        "cases": [
            "uniaxial_x",
            {"name": "monotonic_x", "component": [0, 0], "gammas": [0.005, 0.01, 0.04]},
            {"name": "deep_shear", "component": [0, 1], "gamma_max": 0.1, "n_load": 4},
            {"component": [1, 2]},                      # unnamed -> named after its label
        ],
    })
    assert [c.name for c in arb] == ["uniaxial_x", "monotonic_x", "deep_shear", "yz"]
    assert np.allclose(arb[0].gammas, [0.0, 0.01, 0.02]), "inherits the loading-level cycle"
    assert np.allclose(arb[1].gammas, [0.0, 0.005, 0.01, 0.04]), "explicit path, 0.0 prepended"
    assert np.allclose(arb[2].gammas, cycle_gammas(0.1, 4, 0, 0)), "per-case overrides win"
    assert arb[3].name == voigt_label(1, 2)


def test_bc_precedence():
    run_level = ((0, 0, 0), (0, 1, 0), (0, 0, 1))
    own = ((0, 0, 0), (0, 0, 0), (0, 0, 1))
    prec = resolve_cases(
        {"cases": [
            "uniaxial_x",
            {"name": "derived", "component": [0, 0], "free_surfaces": True},
            {"name": "own", "component": [0, 0], "control": own,
             "stress_bar": [[0, 0, 0], [0, -5.0, 0], [0, 0, 0]]},
        ]},
        control=run_level, stress_bar=np.zeros((3, 3)),
    )
    assert prec[0].control == run_level
    assert prec[1].control == free_surface_control(0, 0)
    assert prec[2].control == own and prec[2].stress_bar is not None and prec[2].stress_bar[1][1] == -5.0
    assert resolve_cases({"cases": ["uniaxial_x"]}, control=run_level)[0].control == run_level
    # free_surfaces derives the mask; a run-level stress_bar is still the target on it
    confined = resolve_cases({"cases": ["uniaxial_x"], "free_surfaces": True},
                             stress_bar=[[0, 0, 0], [0, -2.0, 0], [0, 0, -2.0]])[0]
    assert confined.stress_bar is not None
    assert confined.control == free_surface_control(0, 0) and confined.stress_bar[2][2] == -2.0


@pytest.mark.parametrize("bad", [
    {"cases": [{"name": "bad", "component": [1, 1], "control": free_surface_control(0, 0)}]},
    {"component": [1, 1], "cases": None},   # run-level control, same conflict
])
def test_driving_stress_controlled_component_rejected(bad):
    with pytest.raises(ValueError, match="stress-controlled"):
        resolve_cases(bad, control=free_surface_control(0, 0))


def test_derived_masks_never_conflict():
    for i, j in BASE_COMPONENTS.values():
        assert not free_surface_control(i, j)[i][j]


def test_eps_bar_engineering_gamma():
    shear_case, normal_case = resolve_cases({"cases": ["shear_xy", "uniaxial_x"]})
    eps_s = shear_case.eps_bar(0.02)
    assert np.allclose(eps_s, eps_s.T)
    assert eps_s[0, 1] == eps_s[1, 0] == 0.01 and np.isclose(np.trace(eps_s), 0.0)
    eps_n = normal_case.eps_bar(0.02)
    assert eps_n[0, 0] == 0.02 and np.count_nonzero(eps_n) == 1
    assert eps_s[0, 1] * 2 == eps_n[0, 0], "shear and normal at the same gamma are the same load"
    assert np.allclose(normal_case.eps_bar(0.0), 0.0)


def test_select_cases():
    six = resolve_cases({"cases": "base6"})
    assert [c.name for c in select_cases(six, ["shear_yz", "uniaxial_x"])] == ["shear_yz", "uniaxial_x"]
    assert [c.name for c in select_cases(six, None)] == list(BASE_SIX)
    with pytest.raises(ValueError, match="nope"):
        select_cases(six, ["nope"])
    with pytest.raises(ValueError, match="duplicate"):
        resolve_cases({"cases": ["xx", "uniaxial_x"]})


def test_symbols():
    assert strain_symbol(0, 0) == "εxx" and stress_symbol(0, 0) == "σxx"
    assert strain_symbol(0, 1) == "εxy" and stress_symbol(2, 2) == "σzz"
    for i in range(3):
        for j in range(i, 3):
            assert strain_symbol(i, j) == f"ε{voigt_label(i, j)}"
            assert stress_symbol(i, j) == f"σ{voigt_label(i, j)}"


def test_driven_component():
    for name, (i, j) in BASE_COMPONENTS.items():
        eps = np.zeros((3, 3))
        eps[j, i] = 0.02          # lower triangle on purpose for the shears
        assert driven_component(eps) == (i, j), name
        assert driven_component(eps.T) == (i, j), name
    for bad in (np.zeros((3, 3)), np.diag([0.02, 0.01, 0.0])):
        with pytest.raises(ValueError, match="exactly one"):
            driven_component(bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
