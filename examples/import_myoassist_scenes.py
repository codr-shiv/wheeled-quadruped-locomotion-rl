"""Generate PS-scale terrains with myoassist.terrains (github.com/neumovelab/myoassist.terrains) as
robot-free gym-quadruped scenes.

myoassist.terrains is a procedural MJCF terrain generator (Apache-2.0): a JSON-like config of tiles
(flat, discrete_obstacles, boulders, rough, stepping_stones, slope, stairs, pyramid_stairs, gap) or a
uniform surface (random / sinusoidal heightfield). Its defaults are sized for human gait (20-40 cm
obstacles); every value below is re-chosen for the DHAV PS envelope (obstacles up to ~10 cm).

Each tiled course is a 1-row strip along +x: a flat 8 m start tile under the spawn point, then the test
tiles, 0.5 m flat connectors between tiles, flat ground (2 mm lower) beyond the ends.

  myo_obstacles  4 tiles of box obstacles, 2.5-10 cm tall, 0.15-0.5 m footprint, 0.4 per m^2   (~34 m)
  myo_boulders   4 tiles of half-buried ellipsoid rocks, radii 4-10 cm per axis, 0.3 per m^2     (~34 m)
  myo_rough      4 tiles of naturalistic rough ground (hills, pits, terraces), 10 cm peak-to-trough
  myo_stones     stepping-stone plates 5 / 8 / 10 / 10 cm high, 0.6 m wide, jittered grid
  myo_slopes     up-and-down ramps of 5 / 8 / 12 / 15 deg
  myo_waves      uniform sinusoidal ground along +x: 5 cm amplitude, 1.5 m period, 60 x 60 m
  myo_mixed      one course through all of them: obstacles, boulders, rough, stones, 8 deg slope

Generated files: ``gym_quadruped/robot_model/scene_myo_*.xml``; heightmap images and the generator's
LICENSE in ``gym_quadruped/robot_model/external/myoassist/``. The generator is imported from the clone
(``--src``), nothing is installed.

    python examples/import_myoassist_scenes.py              # all scenes
    python examples/import_myoassist_scenes.py --seed 7     # a different random instance of every scene
    python examples/dhav1w_policy.py --scenes myo_obstacles --vx 2 --duration 20 --render --realtime
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROBOT_MODEL = Path(__file__).resolve().parents[1] / 'gym_quadruped' / 'robot_model'
EXT = ROBOT_MODEL / 'external' / 'myoassist'
DEFAULT_SRC = Path.home() / 'Desktop/code/xterra/myoassist.terrains'

TILE = 8.0     # m, square tiles
BORDER = 0.5   # m, flat connector between tiles


def strip(name, tiles):
    """Grid config: one row, flat start tile then ``tiles`` (list of (type, params))."""
    cells = [{'row': 0, 'col': 0, 'type': 'flat', 'params': {'height': 0.0}}]
    cells += [{'row': 0, 'col': i + 1, 'type': t, 'params': p} for i, (t, p) in enumerate(tiles)]
    return {'terrain_name': name, 'grid': {'rows': 1, 'cols': len(cells), 'tile_size': [TILE, TILE]},
            'border': {'width': BORDER, 'match_mode': 'min'}, 'palette_preset': 'diverse', 'tiles': cells}


def obstacles(seed):
    return ('discrete_obstacles', {'density': 0.4, 'size_range': [0.15, 0.5], 'height_range': [0.025, 0.10],
                                   'edge_margin': 0.5, 'seed': seed})


def boulders(seed):
    return ('boulders', {'density': 0.3, 'size_range': [0.04, 0.10], 'edge_margin': 0.5, 'seed': seed})


def rough(seed):
    return ('rough', {'vertical_relief': 0.10, 'seed': seed})


def stones(h, seed):
    return ('stepping_stones', {'rows': 5, 'cols': 5, 'stone_size': 0.6, 'stone_height': h, 'jitter_frac': 0.2,
                                'seed': seed})


def slope(deg):
    return ('slope', {'angle_deg': deg, 'axis': 'x', 'plateau_ratio': 0.1, 'cross_ratio': 0.9})


def configs(seed):
    s = seed * 100
    return {
        'myo_obstacles': strip('myo_obstacles', [obstacles(s + i) for i in range(4)]),
        'myo_boulders': strip('myo_boulders', [boulders(s + i) for i in range(4)]),
        'myo_rough': strip('myo_rough', [rough(s + i) for i in range(4)]),
        'myo_stones': strip('myo_stones', [stones(h, s + i) for i, h in enumerate((0.05, 0.08, 0.10, 0.10))]),
        'myo_slopes': strip('myo_slopes', [slope(d) for d in (5.0, 8.0, 12.0, 15.0)]),
        'myo_mixed': strip('myo_mixed', [obstacles(s + 11), boulders(s + 12), rough(s + 13), stones(0.08, s + 14),
                                         slope(8.0)]),
        'myo_waves': {'terrain': 'sinusoidal', 'terrain_name': 'myo_waves', 'amplitude': 0.05, 'period': 1.5,
                      'extent': 60.0, 'resolution': 512, 'safe_zone_radius': 2.0},
    }


def to_scene(spec, cfg, name, shift_x):
    root = ET.fromstring(spec.to_xml())
    for tag in ('compiler', 'option', 'size', 'statistic', 'visual', 'default'):
        for el in root.findall(tag):
            root.remove(el)
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    for h in asset.findall('hfield'):
        if h.get('file'):
            src = Path(h.get('file'))
            dst = EXT / f'{name}__{src.name}'
            shutil.copyfile(src, dst)
            h.set('file', str(dst.relative_to(ROBOT_MODEL)))  # relative: the repo can move
    asset.insert(0, ET.fromstring('<texture type="skybox" builtin="gradient" rgb1="0.99 0.99 0.99" '
                                  'rgb2="0.99 0.99 0.99" width="512" height="3072"/>'))
    asset.append(ET.fromstring('<texture type="2d" name="outside" builtin="checker" mark="edge" rgb1="0.93 0.93 0.93" '
                               'rgb2="0.93 0.93 0.93" markrgb="0 0 0" width="250" height="250"/>'))
    asset.append(ET.fromstring('<material name="outside" texture="outside" texuniform="true" texrepeat="5 5" '
                               'reflectance="0.05"/>'))
    wb = root.find('worldbody')
    kids = list(wb)
    for k in kids:
        wb.remove(k)
    frame = ET.SubElement(wb, 'frame', pos=f'{shift_x:.4f} 0 0')
    frame.extend(kids)
    wb.insert(0, ET.fromstring('<light pos="0 0 5.0" dir="0 0 -1" directional="true" castshadow="true"/>'))
    wb.append(ET.fromstring('<geom name="floor_outside" type="plane" size="0 0 0.05" pos="0 0 -0.002" '
                            'material="outside"/>'))
    vis = ET.Element('visual')
    ET.SubElement(vis, 'headlight', diffuse='0.4 0.4 0.4', ambient='0.25 0.25 0.25', specular='0.25 0.25 0.25')
    ET.SubElement(vis, 'global', azimuth='-130', elevation='-20')
    root.insert(0, vis)
    root.insert(0, ET.Comment(f' generated by examples/import_myoassist_scenes.py with myoassist.terrains '
                              f'(Apache-2.0, see external/myoassist/LICENSE); course shifted +{shift_x:.2f} m in x so '
                              f'the flat start tile sits under the spawn point '))
    root.set('model', name)
    tree = ET.ElementTree(root)
    ET.indent(tree)
    return tree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, default=DEFAULT_SRC, help='myoassist.terrains clone')
    ap.add_argument('--seed', type=int, default=0, help='seed offset for every random tile')
    args = ap.parse_args()
    sys.path.insert(0, str(args.src / 'src'))
    from myoassist_terrains import build_terrain
    from myoassist_terrains.composer import compute_cell_layouts
    from myoassist_terrains.config import config_from_dict

    EXT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.src / 'LICENSE', EXT / 'LICENSE')
    work = EXT / '_build'
    work.mkdir(exist_ok=True)
    for name, raw in configs(args.seed).items():
        cfg = config_from_dict(raw)
        spec = build_terrain(cfg, output_dir=work)
        if 'grid' in raw:
            shift = -float(compute_cell_layouts(cfg)[(0, 0)].center_x)  # flat start tile -> origin
        else:
            shift = 0.0
        to_scene(spec, cfg, name, shift).write(ROBOT_MODEL / f'scene_{name}.xml')
        print(f'wrote gym_quadruped/robot_model/scene_{name}.xml')
    shutil.rmtree(work)


if __name__ == '__main__':
    main()
