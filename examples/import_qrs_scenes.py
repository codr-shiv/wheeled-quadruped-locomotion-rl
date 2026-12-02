"""Import the terrain of quadruped-robotics-stack's Go2 MuJoCo scenes as robot-free gym-quadruped scenes.

quadruped-robotics-stack (github.com/darshmenon/quadruped-robotics-stack) writes the Go2 straight into each
scene file. This script keeps only the world (terrain geoms, lights, the materials / textures they use),
drops the Go2 body, its actuators / sensors / meshes and the scene <option> (the robot file's own <option>
then governs), and writes ``gym_quadruped/robot_model/scene_<name>.xml``. QuadrupedEnv picks such a file
up by name, so any robot runs on it, e.g. ``python examples/dhav1w_policy.py --scenes qrs_steps_h10``.

The scene's top-level <default> (geom condim / friction) would leak into the robot's model through the
include, so it is not copied; instead its values are written onto every terrain geom that relied on it.

Scenes:
  qrs_stairs           stairs + ledges course (go2_stairs_scene.xml): easy / mid / hard stairs and descents
  qrs_steps_h03 .. h20 four solid steps of 3 / 4 / 5 / 10 / 15 / 20 cm, 0.30 m treads, long top platform
  qrs_office           office room with furniture (go2_office_scene.xml)
  qrs_rough_surface    qrs_rough's heightfield alone (no boxes)
  qrs_rough            go2_rough_scene.xml baked once: the vision env's generator (Go2MujocoVisionEnv.
                       _randomize_terrain / _randomize_obstacles) at full difficulty (level 1.0), fixed seed.
                       12 x 12 m heightfield up to 0.18 m plus box obstacles; a flat floor at z = 0 is added
                       around it so the robot does not drop into the void when it drives off the patch.

    python examples/import_qrs_scenes.py                    # all of the above
    python examples/import_qrs_scenes.py --rough-seed 3     # a different rough-terrain instance
"""

from __future__ import annotations

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / 'gym_quadruped' / 'robot_model'
DEFAULT_QRS = Path.home() / 'Desktop/code/xterra/quadruped-robotics-stack'

STATIC = {
    'qrs_stairs': 'go2_stairs_scene.xml',
    'qrs_steps_h03': 'go2_steps_h03.xml',
    'qrs_steps_h04': 'go2_steps_h04.xml',
    'qrs_steps_h05': 'go2_steps_h05.xml',
    'qrs_steps_h10': 'go2_steps_h10.xml',
    'qrs_steps_h15': 'go2_steps_h15.xml',
    'qrs_steps_h20': 'go2_steps_h20.xml',
    'qrs_office': 'go2_office_scene.xml',
}
ROBOT_ROOT_BODY = 'base'

SKY = ('<texture type="skybox" builtin="gradient" rgb1="0.99 0.99 0.99" rgb2="0.99 0.99 0.99" '
       'width="512" height="3072"/>')


def _defaults(root):
    """{class name: {element tag: attrs}} for the scene's <default> tree ('main' = top level)."""
    out = {}

    def walk(node, cls, inherited):
        here = {k: dict(v) for k, v in inherited.items()}
        for child in node:
            if child.tag != 'default':
                here.setdefault(child.tag, {}).update(child.attrib)
        out[cls] = here
        for child in node:
            if child.tag == 'default':
                walk(child, child.get('class'), here)

    d = root.find('default')
    if d is not None:
        walk(d, 'main', {})
    return out


def _bake_geom(geom, defaults):
    cls = geom.attrib.pop('class', 'main')
    for k, v in defaults.get(cls, defaults.get('main', {})).get('geom', {}).items():
        geom.attrib.setdefault(k, v)


def convert(src: Path) -> ET.ElementTree:
    root = ET.parse(src).getroot()
    defaults = _defaults(root)
    out = ET.Element('mujoco', model=f'qrs_{src.stem}')
    out.append(ET.Comment(f' terrain imported from quadruped-robotics-stack training/envs/{src.name} '
                          '(Go2 body, actuators, sensors, option and defaults removed) '))
    visual = ET.SubElement(out, 'visual')
    ET.SubElement(visual, 'headlight', diffuse='0.4 0.4 0.4', ambient='0.25 0.25 0.25', specular='0.25 0.25 0.25')
    ET.SubElement(visual, 'global', azimuth='-130', elevation='-20')

    wb_src = root.find('worldbody')
    wb = ET.SubElement(out, 'worldbody')
    used_mat = set()
    for child in wb_src:
        if child.tag == 'body' and child.get('name') == ROBOT_ROOT_BODY:
            continue
        if child.tag == 'body':
            raise ValueError(f'{src.name}: unexpected world body {child.get("name")!r}; refusing to guess')
        node = copy.deepcopy(child)
        for g in ([node] if node.tag == 'geom' else []) + node.findall('.//geom'):
            if g.get('type') == 'mesh':
                raise ValueError(f'{src.name}: terrain geom {g.get("name")!r} uses a mesh; not supported')
            _bake_geom(g, defaults)
            if g.get('material'):
                used_mat.add(g.get('material'))
        wb.append(node)

    asset = ET.SubElement(out, 'asset')
    asset.append(ET.fromstring(SKY))
    a_src = root.find('asset')
    used_tex = set()
    if a_src is not None:
        for m in a_src.findall('material'):
            if m.get('name') in used_mat:
                asset.append(copy.deepcopy(m))
                if m.get('texture'):
                    used_tex.add(m.get('texture'))
        for t in a_src.findall('texture'):
            if t.get('name') in used_tex:
                t = copy.deepcopy(t)
                if t.get('file'):
                    t.set('file', str((src.parent / t.get('file')).resolve()))
                asset.append(t)
        for h in a_src.findall('hfield'):
            asset.append(copy.deepcopy(h))
    return ET.ElementTree(out)


# -------------------------------------------------------------------------------------------------------
# qrs_rough: their per-episode generator, run once at full difficulty
# -------------------------------------------------------------------------------------------------------
def bake_rough(qrs: Path, seed: int) -> ET.ElementTree:
    import importlib.util
    src = qrs / 'training/envs/go2_rough_scene.xml'
    tree = convert(src)
    root = tree.getroot()
    hf = root.find('asset/hfield[@name="terrain"]')
    nrow, ncol = int(hf.get('nrow')), int(hf.get('ncol'))
    xr, yr, elev, _base = map(float, hf.get('size').split())

    # Constants from their module (read, not imported: importing it pulls in their whole env stack).
    consts = {}
    for line in (qrs / 'training/envs/go2_mujoco_vision_env.py').read_text().splitlines():
        for name in ('N_OBSTACLES', 'SPAWN_CLEARANCE'):
            if line.startswith(name + ' ') or line.startswith(name + '='):
                consts[name] = float(eval(line.split('=', 1)[1].split('#')[0]))  # noqa: S307 (numeric literal)
    n_obstacles, spawn_clear = int(consts['N_OBSTACLES']), consts['SPAWN_CLEARANCE']

    rng = np.random.default_rng(seed)
    level = 1.0
    # _randomize_terrain
    grid = np.zeros((nrow, ncol), dtype=np.float32)
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, ncol), np.linspace(-1.0, 1.0, nrow))
    for _ in range(int(rng.integers(1, 4))):
        fx, fy = rng.uniform(0.5, 2.5, size=2)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.1, 0.4) * level
        grid += amp * np.sin(fx * np.pi * gx + fy * np.pi * gy + phase)
    grid += rng.uniform(-0.15, 0.15, size=grid.shape).astype(np.float32) * level
    cx, cy = ncol // 2, nrow // 2
    pad = max(2, int(0.15 * min(ncol, nrow)))
    grid[cy - pad:cy + pad, cx - pad:cx + pad] = 0.0
    grid -= grid.min()
    if grid.max() > 1e-6:
        grid /= grid.max()
    grid[cy - pad:cy + pad, cx - pad:cx + pad] = 0.0
    hf.set('elevation', ' '.join(f'{v:.6f}' for v in grid.reshape(-1)))

    # _randomize_obstacles
    def height_at(x, y):
        col = int(np.clip((x / xr + 1.0) / 2.0 * (ncol - 1), 0, ncol - 1))
        row = int(np.clip((y / yr + 1.0) / 2.0 * (nrow - 1), 0, nrow - 1))
        return float(grid[row, col]) * elev

    obstacles = [g for g in root.find('worldbody').findall('geom') if (g.get('name') or '').startswith('obstacle_')]
    n_active = int(round(n_obstacles * np.clip(level * 1.25, 0.0, 1.0)))
    for i, g in enumerate(obstacles):
        if i >= n_active:
            continue  # stays parked at z = -5
        for _ in range(10):
            x = float(rng.uniform(-xr + 0.5, xr - 0.5))
            y = float(rng.uniform(-yr + 0.5, yr - 0.5))
            if np.hypot(x, y) >= spawn_clear:
                break
        s = 0.4 + 0.6 * level
        hx, hy, hz = (float(rng.uniform(0.1, 0.35)) * s, float(rng.uniform(0.1, 0.35)) * s,
                      float(rng.uniform(0.03, 0.12)) * s)
        yaw = float(rng.uniform(0.0, 2 * np.pi))
        g.set('size', f'{hx:.4f} {hy:.4f} {hz:.4f}')
        g.set('pos', f'{x:.4f} {y:.4f} {height_at(x, y) + hz:.4f}')
        g.set('quat', f'{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}')

    # Flat ground beyond the 12 x 12 m patch (the heightfield's lowest level is z = 0).
    wb = root.find('worldbody')
    plane = ET.Element('geom', name='floor_outside', type='plane', size='0 0 0.05', pos='0 0 0',
                       rgba='0.7 0.75 0.7 1', condim='3', friction='1.0 0.005 0.0001', group='1')
    wb.insert(1, plane)
    root.insert(1, ET.Comment(f' qrs_rough: their generator at level 1.0, numpy default_rng seed {seed}; '
                              f'{n_active} obstacles; heights up to {elev:.2f} m '))
    return tree


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--qrs', type=Path, default=DEFAULT_QRS, help='quadruped-robotics-stack checkout')
    ap.add_argument('--rough-seed', type=int, default=0)
    args = ap.parse_args()
    envs = args.qrs / 'training/envs'
    for name, fname in STATIC.items():
        tree = convert(envs / fname)
        ET.indent(tree)
        out = OUT_DIR / f'scene_{name}.xml'
        tree.write(out)
        print(f'wrote {out.relative_to(OUT_DIR.parents[1])}')
    tree = bake_rough(args.qrs, args.rough_seed)
    ET.indent(tree)
    out = OUT_DIR / 'scene_qrs_rough.xml'
    tree.write(out)
    print(f'wrote {out.relative_to(OUT_DIR.parents[1])}  (seed {args.rough_seed})')
    # Same heightfield, boxes removed.
    root = tree.getroot()
    wb = root.find('worldbody')
    for g in [g for g in wb.findall('geom') if (g.get('name') or '').startswith('obstacle_')]:
        wb.remove(g)
    root.set('model', 'qrs_rough_surface')
    out = OUT_DIR / 'scene_qrs_rough_surface.xml'
    tree.write(out)
    print(f'wrote {out.relative_to(OUT_DIR.parents[1])}  (seed {args.rough_seed}, heightfield only)')


if __name__ == '__main__':
    main()
