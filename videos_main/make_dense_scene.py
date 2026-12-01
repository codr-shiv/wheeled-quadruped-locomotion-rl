"""A denser version of our combined course (myo_mixed) for the videos, built with the same generator and
helpers as gym-quadruped/examples/import_myoassist_scenes.py. Same PS envelope (obstacles 2.5-10 cm tall,
boulder radii 4-10 cm), only the density goes up (obstacles 0.4 -> 1.2 per m^2, boulders 0.3 -> 0.9 per m^2).

Course along +x (8 m tiles, 0.5 m connectors, start pad at x = -4..4):
  dense obstacles | dense boulders | rough (10 cm relief) | stepping stones 8 cm | 8 deg slope | dense obstacles
Writes gym_quadruped/robot_model/scene_myo_dense.xml (a new file; nothing existing is touched).
"""
import shutil
import sys
from pathlib import Path

GQ = Path.home() / 'Desktop/code/xterra/gym-quadruped'
sys.path.insert(0, str(GQ / 'examples'))
import import_myoassist_scenes as ims  # noqa: E402

sys.path.insert(0, str(ims.DEFAULT_SRC / 'src'))
from myoassist_terrains import build_terrain  # noqa: E402
from myoassist_terrains.composer import compute_cell_layouts  # noqa: E402
from myoassist_terrains.config import config_from_dict  # noqa: E402


def obstacles(seed, density=1.2):
    return ('discrete_obstacles', {'density': density, 'size_range': [0.15, 0.5], 'height_range': [0.025, 0.10],
                                   'edge_margin': 0.3, 'seed': seed})


def boulders(seed, density=0.9):
    return ('boulders', {'density': density, 'size_range': [0.04, 0.10], 'edge_margin': 0.3, 'seed': seed})


name = 'myo_dense'
raw = ims.strip(name, [obstacles(511), boulders(512), ims.rough(513), ims.stones(0.08, 514), ims.slope(8.0),
                       obstacles(516)])
cfg = config_from_dict(raw)
work = ims.EXT / '_build_dense'
work.mkdir(parents=True, exist_ok=True)
spec = build_terrain(cfg, output_dir=work)
shift = -float(compute_cell_layouts(cfg)[(0, 0)].center_x)
out = ims.ROBOT_MODEL / f'scene_{name}.xml'
ims.to_scene(spec, cfg, name, shift).write(out)
shutil.rmtree(work)
print(f'wrote {out}  (course shifted {shift:+.2f} m: start pad x = -4..4, obstacles from x = 4.5)')
