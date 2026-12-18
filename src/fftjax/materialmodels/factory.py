"""Build a material model (mechanical, thermal, diffusion) from a YAML config entry, selected by its ``model`` key."""

from typing import Any, TypeVar, overload

from fftjax.materialmodels.base import MechanicalModel, TransportModel
from fftjax.materialmodels.diffusion.fickian import DiffusivityIsotropic, DiffusivityTransverseIsotropic
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.materialmodels.inelastic.hardening import build_hardening
from fftjax.materialmodels.inelastic.plasticity_drucker_prager import DruckerPrager
from fftjax.materialmodels.inelastic.plasticity_j2 import J2Plasticity
from fftjax.materialmodels.phasefield.drucker_prager import PhaseFieldDruckerPrager
from fftjax.materialmodels.phasefield.isotropic import PhaseFieldIsotropic
from fftjax.materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from fftjax.materialmodels.thermal.transverse_isotropic import ThermalConductivityTransverseIsotropic

_MODELS = {
    "isotropic_elastic":              LinearElasticIsotropic,
    "transverse_isotropic":           TransverseIsotropic,
    "phasefield_isotropic":           PhaseFieldIsotropic,
    "j2_plasticity":                  J2Plasticity,
    "drucker_prager":                 DruckerPrager,
    "phasefield_drucker_prager":      PhaseFieldDruckerPrager,
    "thermal_isotropic":              ThermalConductivityIsotropic,
    "thermal_transverse_isotropic":   ThermalConductivityTransverseIsotropic,
    "diffusion_isotropic":            DiffusivityIsotropic,
    "diffusion_transverse_isotropic": DiffusivityTransverseIsotropic,
}


M = TypeVar("M", MechanicalModel, TransportModel)


@overload
def build_material(cfg: dict, orientations=None, *, kind: type[M]) -> M: ...
@overload
def build_material(cfg: dict, orientations=None, *, kind: None = None) -> MechanicalModel | TransportModel: ...


def build_material(cfg: dict, orientations=None, *, kind: type | None = None):
    """
    Material from one ``materials:`` entry, e.g.
    ``{"model": "isotropic_elastic", "E": 3.0e3, "nu": 0.35, "name": "epoxy"}``.

    Every key but ``model`` becomes a kwarg; values are cast to float except
    ``name`` (YAML reads "3.0e3" as a string). Special keys:

    - ``hardening`` (plasticity): a ``{"law": ...}`` mapping, built into an
      IsotropicHardening; without it, ``sigma_y0``/``H`` give linear hardening.
    - ``fiber_dir`` (required for every ``*transverse_isotropic`` model, no silent Z default):
      ``[x, y, z]`` for one direction, or ``from_input`` for the per-voxel
      ``orientations`` passed in.
    - ``phasefield_drucker_prager``: ``Gc`` and ``a_f`` are required; this
      model switches problems.phasefield_fracture to its Newton mechanical sub-solve,
      which needs ``formulation: displacement``.

    Parameters
    ----------
    cfg          : one ``materials:`` entry
    orientations : (3, Nv) fiber directions, used only for ``fiber_dir: from_input``
    kind         : MechanicalModel or TransportModel: the family the caller needs;
                   narrows the return type and raises TypeError on another family
    """
    cfg = dict(cfg)
    model = cfg.pop("model", None)
    if model not in _MODELS:
        raise ValueError(f"unknown material model {model!r}, expected one of {list(_MODELS)}")

    fiber_dir_cfg = cfg.pop("fiber_dir", None)
    hardening_cfg = cfg.pop("hardening", None)
    # Strings (name, split) as given, numbers as float.
    kwargs: dict[str, Any] = {k: (v if isinstance(v, str) and k in ("name", "split") else float(v))
                              for k, v in cfg.items()}

    if hardening_cfg is not None:
        kwargs["hardening"] = build_hardening(hardening_cfg)

    if model.endswith("transverse_isotropic") and fiber_dir_cfg is None:
        raise ValueError(
            f"material {cfg.get('name', '')!r}: model {model!r} requires "
            "an explicit fiber_dir -- either a literal direction "
            "(fiber_dir: [x, y, z]) or fiber_dir: from_input for a per-voxel "
            "orientation field. There's no config-level default: silently assuming "
            "the reference axis Z = [0, 0, 1] would be easy to get wrong without "
            "noticing."
        )

    if fiber_dir_cfg is not None:
        if fiber_dir_cfg == "from_input":
            if orientations is None:
                raise ValueError(
                    f"material {cfg.get('name', '')!r} sets fiber_dir: from_input, "
                    "but no per-voxel orientation field was provided -- the geometry "
                    "file has no orientation data, or the caller didn't pass it "
                    "through to build_material(cfg, orientations=...)"
                )
            kwargs["fiber_dir"] = orientations
        else:
            kwargs["fiber_dir"] = [float(v) for v in fiber_dir_cfg]

    material = _MODELS[model](**kwargs)
    if kind is not None and not isinstance(material, kind):
        raise TypeError(f"material {kwargs.get('name', '')!r}: model {model!r} is a "
                        f"{'MechanicalModel' if isinstance(material, MechanicalModel) else 'TransportModel'}, "
                        f"this problem needs a {kind.__name__}")
    return material
