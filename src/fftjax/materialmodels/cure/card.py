"""
Literature material card (configs/materials/*.yaml): every value is
``{value, source[, unit, verified, note]}``; ``load_card`` strips the
provenance and ``build_cure_materials`` builds the matrix and fiber models.
"""

from pathlib import Path

import yaml

from fftjax.materialmodels.cure.kinetics import DiBenedetto, StruzzieroKinetics
from fftjax.materialmodels.cure.thermal import ResinThermal
from fftjax.materialmodels.cure.thermoset import CuringThermoset, ThermoelasticFiber
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic


def _is_entry(node) -> bool:
    return isinstance(node, dict) and "value" in node


def _strip(node, path, unverified):
    if _is_entry(node):
        if node.get("verified", True) is False:
            unverified.append((path, node["value"], node.get("source", "?"), node.get("note", "")))
        return node["value"]
    if isinstance(node, dict):
        return {k: _strip(v, f"{path}.{k}" if path else k, unverified) for k, v in node.items()}
    return node


def load_card(path: str | Path) -> tuple[dict, dict, list]:
    """
    Returns
    -------
    values     : the card with every entry replaced by its ``value``
    sources    : ``{key: citation}``
    unverified : ``[(dotted path, value, source, note)]`` of ``verified: false`` entries
    """
    raw = yaml.safe_load(Path(path).read_text())
    sources = raw.pop("sources", {})
    unverified: list = []
    return _strip(raw, "", unverified), sources, unverified


def build_cure_materials(values: dict, fiber_dir=(0.0, 0.0, 1.0)) -> tuple[CuringThermoset, ThermoelasticFiber]:
    """Matrix and fiber from a stripped card; ``fiber_dir`` (3,) or per-voxel (3, Nv)."""
    m = values["matrix"]
    kin = dict(m["kinetics"])
    if kin.pop("model") != "struzziero":
        raise ValueError("only the 'struzziero' kinetics model is implemented")
    kin.pop("H_tot", None)
    tg = DiBenedetto(**m["glass_transition"])
    kinetics = StruzzieroKinetics(**kin, tg=tg)
    s, x = m["stiffness"], m["expansion"]
    matrix = CuringThermoset(
        kinetics, s["E_glassy"], s["E_rubbery"], s["nu"], s["Tc1"], s["Tc2"],
        m["gelation"]["alpha_gel"], x["cte_glassy"], x["cte_rubbery"], x["shrinkage_vol"],
        cte_glassy_T=x.get("cte_glassy_T"), name=m.get("name", "matrix"),
    )
    f = values["fiber"]
    elastic = TransverseIsotropic(f["E_L"], f["E_T"], f["G_LT"], f["nu_LT"], nu_TT=f["nu_TT"],
                                  fiber_dir=fiber_dir, name=f.get("name", "fiber"))
    return matrix, ThermoelasticFiber(elastic, f["cte_L"], f["cte_T"])


def build_cure_thermal(values: dict, tg: DiBenedetto) -> tuple[ResinThermal, dict]:
    """Resin thermal model and the fiber's ``{density, cp [J/(kg K)], k_L, k_T}``."""
    m, f = values["matrix"], values["fiber"]
    resin = ResinThermal(tg, H_tot=m["kinetics"]["H_tot"], **m["thermal"])
    fiber = {"density": f["density"], "cp": 1e3 * f["cp"], "k_L": f["k_L"], "k_T": f["k_T"]}
    return resin, fiber
