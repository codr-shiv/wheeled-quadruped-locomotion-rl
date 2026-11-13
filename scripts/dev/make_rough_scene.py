"""dev: a long, rough MuJoCo strip for watching a policy (not an evaluator scene).

  python scripts/dev/make_rough_scene.py [--bump 0.10] [--box 0.10] [--length 200] [--seed 0]
  -> xterra_loco/mjlab/assets/dhav1w/xmls/scene_rough_dev.xml

Ground = flat plane + (a) half-buried smooth spheres on a jittered grid, each
poking ``0.35..1.0 x bump`` above the ground (the same construction as xTerra's
``build_uneven_scene``, which is only 16 m square), and (b) sharp-edged boxes
``0.4..1.0 x box`` tall every 1.5-3 m (kerb-like edges). Strip: x 1.5..length,
y +-3 m; the first 1.5 m is clear for the spawn.
"""
import argparse
import pathlib
import random

ap = argparse.ArgumentParser()
ap.add_argument("--bump", type=float, default=0.10)
ap.add_argument("--box", type=float, default=0.10)
ap.add_argument("--length", type=float, default=200.0)
ap.add_argument("--half-width", type=float, default=3.0)
ap.add_argument("--spacing", type=float, default=0.55)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="scene_rough_dev.xml")
# "very random" variant: wider spread of bump heights/sizes, random bare patches,
# bigger boxes (platforms the robot must climb onto and drop off).
ap.add_argument("--bump-min-frac", type=float, default=0.35, help="lowest bump = this x --bump")
ap.add_argument("--radius", type=float, nargs=2, default=(0.224, 0.392), help="bump sphere radius range [m]")
ap.add_argument("--gap-frac", type=float, default=0.0, help="share of grid cells left bare")
ap.add_argument("--jitter", type=float, default=0.35, help="bump position jitter, in grid spacings")
ap.add_argument("--box-w", type=float, nargs=2, default=(0.4, 1.4), help="box width (across track) range [m]")
ap.add_argument("--box-l", type=float, nargs=2, default=(0.3, 0.9), help="box length (along track) range [m]")
ap.add_argument("--box-gap", type=float, nargs=2, default=(1.5, 3.0), help="distance between boxes [m]")
ap.add_argument("--box-density", type=float, default=None,
                help="boxes per m^2 scattered over the WHOLE field (wide fields); "
                     "default: one line of boxes along the centre")
ap.add_argument("--box-min-frac", type=float, default=0.4, help="lowest box = this x --box")
a = ap.parse_args()
rng = random.Random(a.seed)
xmls = pathlib.Path(__file__).resolve().parents[2] / "xterra_loco/mjlab/assets/dhav1w/xmls"
flat = (xmls / "scene_flat.xml").read_text()

geoms = []
nx, ny = int((a.length - 1.5) / a.spacing), int(a.half_width / a.spacing)
for i in range(nx):
    for j in range(-ny, ny + 1):
        if rng.random() < a.gap_frac:
            continue
        x = 1.5 + i * a.spacing + rng.uniform(-a.jitter, a.jitter) * a.spacing
        y = j * a.spacing + rng.uniform(-a.jitter, a.jitter) * a.spacing
        h = rng.uniform(a.bump_min_frac, 1.0) * a.bump
        r = max(rng.uniform(*a.radius), h * 0.6)  # never a steep-sided ball
        geoms.append(f'    <geom name="bump_{len(geoms)}" type="sphere" size="{r:.3f}" '
                     f'pos="{x:.3f} {y:.3f} {h - r:.4f}" material="stair" contype="1" conaffinity="1"/>')
n_bumps = len(geoms)
def _box(x, y):
    w, l = rng.uniform(*a.box_w), rng.uniform(*a.box_l)
    h = rng.uniform(a.box_min_frac, 1.0) * a.box
    geoms.append(f'    <geom name="box_{len(geoms)}" type="box" size="{l/2:.3f} {w/2:.3f} {h/2:.3f}" '
                 f'pos="{x:.2f} {y:.2f} {h/2:.3f}" euler="0 0 {rng.uniform(-0.6, 0.6):.2f}" '
                 f'rgba="0.6 0.45 0.3 1" contype="1" conaffinity="1"/>')
    return l


if a.box_density:
    for _ in range(int(a.box_density * (a.length - 4.0) * 2 * a.half_width)):
        _box(rng.uniform(4.0, a.length), rng.uniform(-a.half_width, a.half_width))
else:
    x = 4.0
    while x < a.length:
        x += _box(x, rng.uniform(-1.5, 1.5)) / 2 + rng.uniform(*a.box_gap)
out = flat.replace('model="dhav1w_flat"', 'model="dhav1w_rough_dev"').replace(
    "  </worldbody>", "\n".join(geoms) + "\n  </worldbody>")
(xmls / a.out).write_text(out)
print(f"{a.out}: {n_bumps} bumps up to {a.bump*100:.0f} cm, {len(geoms)-n_bumps} boxes up to {a.box*100:.0f} cm, "
      f"{a.length:.0f} m long, +-{a.half_width:.0f} m wide")
