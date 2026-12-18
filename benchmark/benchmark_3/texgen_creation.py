"""
TexGen geometry of benchmark 3: an N-layer nested plain weave, exported as
voxel .vtu files (weave_n<layers>_<nx>x<ny>x<nz>.vtu) for elastic_solve.py.

Needs TexGen's Python bindings (TexGen.Core); exits cleanly without them.
Run with a Python that has TexGen, or paste into the TexGen script console:

    python benchmark/benchmark_3/texgen_creation.py                       # 25 .. 700, into .
    python benchmark/benchmark_3/texgen_creation.py --res 100 200 --out data/benchmark_3

Each export has the same isotropic voxel size; the Z voxel count follows the
domain's thinner Z extent (700 -> 700x700x99). Large resolutions take long and
write GB-sized files (700: 6.6 GB).
"""

import argparse
import os
import sys

try:
    from TexGen.Core import (AddTextile,  # pyright: ignore[reportMissingImports] -- optional, not on PyPI
                             CRectangularVoxelMesh, CTextileLayered, CTextileWeave2D,
                             GetTextile, PLANE, VTU_EXPORT, XYZ)
except ImportError:
    print("TexGen (TexGen.Core) is not installed in this Python -- nothing generated.\n"
          "Install TexGen with its Python bindings (https://github.com/louisepb/TexGen) "
          "or run this script from the TexGen script console.")
    sys.exit(0)

# ── geometry, mm ─────────────────────────────────────────────────────────────
NUM_LAYERS     = 2            # stacked weave layers
NUM_X_YARNS    = 2            # yarns per repeat, X
NUM_Y_YARNS    = 2            # yarns per repeat, Y
GAP_SIZE       = 0.0          # gap between adjacent yarns
ROVING_WIDTH   = 1.577        # tow width, both directions
ROVING_HEIGHT  = 0.133        # tow height, both directions
ROVING_SPACING = 3.746 / 2    # tow spacing, both directions
FIBRE_DIAMETER = 7e-3         # mm
FIBRES_PER_YARN = 3000

WEAVE_THICKNESS = 2 * ROVING_HEIGHT             # over/under: two tow layers
LAYER_Z_OFFSET  = WEAVE_THICKNESS + GAP_SIZE    # z spacing between layers

RESOLUTIONS = [25, 50, 100, 150, 200, 300, 400, 500, 600, 700]   # voxels along X


def build_textile():
    """The nested layered plain weave, registered with TexGen; returns the CTextile."""
    weave = CTextileWeave2D(NUM_X_YARNS, NUM_Y_YARNS, ROVING_SPACING, WEAVE_THICKNESS)
    weave.SetGapSize(GAP_SIZE)
    weave.SetYarnWidths(ROVING_WIDTH)
    for i in range(NUM_X_YARNS):                 # plain weave: checkerboard over/under
        for j in range(NUM_Y_YARNS):
            if (i + j) % 2 == 1:
                weave.SwapPosition(i, j)
    for i in range(NUM_X_YARNS):
        weave.SetXYarnWidths(i, ROVING_WIDTH)
        weave.SetXYarnHeights(i, ROVING_HEIGHT)
        weave.SetXYarnSpacings(i, ROVING_SPACING)
    for i in range(NUM_Y_YARNS):
        weave.SetYYarnWidths(i, ROVING_WIDTH)
        weave.SetYYarnHeights(i, ROVING_HEIGHT)
        weave.SetYYarnSpacings(i, ROVING_SPACING)

    layered = CTextileLayered()
    offset = XYZ()
    for _ in range(NUM_LAYERS):
        layered.AddLayer(weave, offset)
        offset.z += LAYER_Z_OFFSET

    # One weave's default domain, its bottom plane lowered to hold every layer.
    weave.AssignDefaultDomain(False, False)
    domain = weave.GetDefaultDomain(False, False)
    plane = PLANE()
    index = domain.GetPlane(XYZ(0, 0, -1), plane)
    plane.d -= LAYER_Z_OFFSET * (NUM_LAYERS - 1)
    domain.SetPlane(index, plane)
    layered.AssignDomain(domain)

    textile = GetTextile(AddTextile(layered))
    textile.GetLayeredTextile().MaxNestLayers()

    for i in range((NUM_X_YARNS + NUM_Y_YARNS) * NUM_LAYERS):
        textile.GetYarn(i).SetFibreDiameter(FIBRE_DIAMETER, "mm")
        textile.GetYarn(i).SetFibresPerYarn(FIBRES_PER_YARN)
    print(f"{NUM_LAYERS} layers, {(NUM_X_YARNS + NUM_Y_YARNS) * NUM_LAYERS} yarns")
    return textile


def export(textile, resolutions, out_dir):
    """One periodic voxel .vtu per X resolution."""
    x_width = ROVING_SPACING * NUM_X_YARNS                             # domain X/Y size
    z_thickness = WEAVE_THICKNESS + LAYER_Z_OFFSET * (NUM_LAYERS - 1)  # domain Z size
    os.makedirs(out_dir, exist_ok=True)
    for nx in resolutions:
        ny = nx                                   # NUM_X_YARNS == NUM_Y_YARNS: square domain
        nz = max(1, round(nx * z_thickness / x_width))
        path = os.path.join(out_dir, f"weave_n{NUM_LAYERS}_{nx}x{ny}x{nz}.vtu")
        print(f"Exporting {path}  ({nx * ny * nz / 1e6:.2f} M voxels)")
        # A fresh mesh per resolution: reusing one left stale CellData lengths in the VTU.
        mesh = CRectangularVoxelMesh("CPeriodicBoundaries")
        mesh.SaveVoxelMesh(textile, path, nx, ny, nz, True, True, 0, 0, VTU_EXPORT)
    # The CellData fields elastic_solve.py reads (YarnIndex, YarnTangent / Orientation)
    # depend on SaveVoxelMesh's boolean flags, whose order can differ between TexGen
    # versions: help(CTextileVoxelMesh.SaveVoxelMesh) if a field is missing.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--res", type=int, nargs="+", default=RESOLUTIONS,
                         help=f"voxels along X, one export each (default: {RESOLUTIONS})")
    parser.add_argument("--out", default=".", help="output folder (default: .)")
    args = parser.parse_args()
    export(build_textile(), args.res, args.out)
    print("Done.")


if __name__ == "__main__":
    main()
