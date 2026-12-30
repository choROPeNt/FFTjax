"""FFTjax logo: the two-ply nested weave of benchmark 3 as plasma-colored cubes, being assembled.

Run:  python scripts/logo/make_logo.py

Writes to docs/static/img/:
    fftjax_logo_banner.png       the half-built block (readme)
    fftjax_logo_assembling.gif   the build as an animation that plays once (docs home page banner)
    fftjax_logo_assembled.png    its last frame, shown under prefers-reduced-motion

weave.npz holds `yarn_direction` (axes z, y, x) of weave_n2_150x150x21.vtu, every 4th voxel in the
plane and every 2nd through the thickness: -1 matrix, 0 yarn along x, 1 yarn along y.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "docs" / "static" / "img"

# matplotlib's plasma map at t = 0, 1/8, ..., 1
PLASMA = np.array([(13, 8, 135), (84, 2, 163), (139, 10, 165), (185, 50, 137), (219, 92, 104),
                   (244, 136, 73), (254, 188, 43), (248, 228, 37), (240, 249, 33)], float)


def plasma(t: float) -> np.ndarray:
    """Color of the plasma map at t in 0..1."""
    t = float(np.clip(t, 0, 1)) * (len(PLASMA) - 1)
    i = min(int(t), len(PLASMA) - 2)
    return PLASMA[i] * (1 - (t - i)) + PLASMA[i + 1] * (t - i)


def project(x, y, z, S):
    """Isometric screen position of a point in cube units; S is the cube edge in pixels."""
    return (x - y) * S * 0.866, (x + y) * S * 0.5 - z * S


def draw_cubes(items, S: int, bounds=None):
    """Draw (x, y, z, color, scale) cubes back to front on a transparent image.

    Returns the image and the screen bounds it used; pass them back to keep frames aligned.
    """
    if bounds is None:
        pts = [project(x + a, y + b, z + c, S) for x, y, z, _, _ in items
               for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        bounds = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    x0, y0, x1, y1 = bounds
    img = Image.new("RGBA", (int(x1 - x0) + 4, int(y1 - y0) + 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for x, y, z, col, k in sorted(items, key=lambda c: (c[0] + c[1] + c[2], c[2])):
        g = (1 - 0.86 * k) / 2                                   # gap around the cube

        def corner(a, b, c):
            px, py = project(x + g + a * (1 - 2 * g), y + g + b * (1 - 2 * g), z + g + c * (1 - 2 * g), S)
            return px - x0 + 2, py - y0 + 2

        def shade(f):
            return tuple(int(v * f) for v in col) + (255,)

        d.polygon([corner(0, 0, 1), corner(1, 0, 1), corner(1, 1, 1), corner(0, 1, 1)], fill=shade(1.0))
        d.polygon([corner(0, 1, 0), corner(1, 1, 0), corner(1, 1, 1), corner(0, 1, 1)], fill=shade(0.72))
        d.polygon([corner(1, 0, 0), corner(1, 1, 0), corner(1, 1, 1), corner(1, 0, 1)], fill=shade(0.52))
    return img, bounds


def weave_cubes(vox: np.ndarray, seed: int = 245, quarter_turns: int = 2) -> list:
    """One (x, y, z, color, order, random) entry per yarn voxel.

    Yarns along x take the bright half of plasma, yarns along y the dark half, both brighter with
    height. `order` is the arrival rank: across the block, bottom before top, with some noise.
    """
    rng = np.random.default_rng(seed)
    v = np.rot90(vox, quarter_turns, axes=(1, 2))
    cz, cy, cx = v.shape
    cubes = []
    for z in range(cz):
        for y in range(cy):
            for x in range(cx):
                if v[z, y, x] < 0:
                    continue
                order = (1 - x / cx) + 0.15 * (y / cy - 0.5) + 0.30 * z / cz + rng.normal(0, 0.05)
                h = z / max(cz - 1, 1)
                col = plasma(0.55 + 0.42 * h) if v[z, y, x] % 2 == 0 else plasma(0.04 + 0.40 * h)
                cubes.append((x, y, z, col, order, rng.random(3)))
    return cubes


def placed(cubes: list, progress: float) -> list:
    """Cubes at a build progress: 1 is the finished block, below that the rest is flying in."""
    lo, hi = min(c[4] for c in cubes), max(c[4] for c in cubes)
    items = []
    for x, y, z, col, order, r in cubes:
        p = ((order - lo) / (hi - lo) - progress) / 0.45         # > 0: not yet in place
        if p <= 0:
            items.append((x, y, z, col, 1.0))
        elif p < 1 and r[0] > 0.80 * p:                          # farther cubes are sparser
            e = p ** 1.6
            items.append((x - 9 * e - 1.5 * p * r[1], y + 1.5 * e, z + 14 * e + 2 * p * r[2], col, 1 - 0.45 * p))
    return items


def animation(cubes: list, S: int, n_frames: int = 36) -> list:
    """Frames of the whole build on a common canvas, cropped to what any frame touches."""
    full = [(x + dx, y + dy, z + dz, col, 1.0) for x, y, z, col, _, _ in cubes
            for dx, dy, dz in ((0, 0, 0), (-11, 2, 16))]         # room for the flying cubes
    _, bounds = draw_cubes(full, S)
    frames = [draw_cubes(placed(cubes, t), S, bounds)[0] for t in np.linspace(-0.45, 1.0, n_frames)]
    alpha = np.any([np.array(f)[..., 3] > 0 for f in frames], axis=0)
    ys, xs = np.where(alpha)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    return [f.crop(box) for f in frames]


if __name__ == "__main__":
    cubes = weave_cubes(np.load(HERE / "weave.npz")["yarn_direction"])

    still, _ = draw_cubes(placed(cubes, 0.62), S=21)
    still.save(OUT / "fftjax_logo_banner.png")

    frames = animation(cubes, S=7)
    # no `loop` argument: the GIF plays once and stops on the finished block
    frames[0].save(OUT / "fftjax_logo_assembling.gif", save_all=True, append_images=frames[1:],
                   duration=[70] * (len(frames) - 1) + [910], disposal=2, optimize=False)
    frames[-1].save(OUT / "fftjax_logo_assembled.png")
    print("still", still.size, "| animation", frames[0].size, len(frames), "frames")
