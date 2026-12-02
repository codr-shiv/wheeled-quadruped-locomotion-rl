"""Import two terrains from Google DeepMind repos as robot-free gym-quadruped scenes.

  mjp_rough   MuJoCo Playground (rss2025 locomotion suite, Go1 / G1 / T1 / Berkeley-humanoid rough scene):
              20 x 20 m heightfield from a 256 x 256 noise image, up to 5 cm, ~8 cm between samples,
              rocky texture. Flat ground is added around it so the robot does not drop off the edge.
  mjpc_hill   MuJoCo MPC quadruped "hill" task: 10 x 10 m fractal-noise heightfield up to 1 m, Mars
              texture, on their 100 x 100 m floor plane.

The images (heightmaps and textures) are copied into ``gym_quadruped/robot_model/external/`` together
with each repo's Apache-2.0 LICENSE, so the scenes no longer depend on the two clones. Both scenes are
written as ``gym_quadruped/robot_model/scene_<name>.xml``; QuadrupedEnv picks them up by name:

    python examples/import_deepmind_scenes.py
    python examples/dhav1w_policy.py --scenes mjp_rough mjpc_hill --vx 2 --render --realtime

Changes from the originals, all to the terrain only:
  * mjp_rough: the floor's ``priority="1"`` is dropped. With it, the floor and our wheels (also priority 1)
    tie and MuJoCo takes the larger friction, so ``dhav1w_policy.py --friction`` below 1.0 would have no
    effect. Without it the wheel's friction governs as in every other scene; pass ``--friction 1.0`` to
    reproduce Playground's floor friction.
  * Robot, sensors, keyframes, MPC goal marker and planner settings are not copied.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROBOT_MODEL = Path(__file__).resolve().parents[1] / 'gym_quadruped' / 'robot_model'
EXT = ROBOT_MODEL / 'external'
CODE = Path.home() / 'Desktop/code/xterra'

VISUAL = '''  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.25 0.25 0.25" specular="0.25 0.25 0.25"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>'''
SKY = '<texture type="skybox" builtin="gradient" rgb1="0.99 0.99 0.99" rgb2="0.99 0.99 0.99" width="512" height="3072"/>'
CHECKER = ('<texture type="2d" name="outside" builtin="checker" mark="edge" rgb1="0.93 0.93 0.93" '
           'rgb2="0.93 0.93 0.93" markrgb="0 0 0" width="250" height="250"/>\n'
           '    <material name="outside" texture="outside" texuniform="true" texrepeat="5 5" reflectance="0.05"/>')


def _copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def mjp_rough(playground: Path):
    xmls = playground / 'rss2025/mujoco_playground/_src/locomotion/go1/xmls'
    d = EXT / 'mujoco_playground'
    _copy(xmls / 'assets/hfield.png', d / 'hfield.png')
    _copy(xmls / 'assets/rocky_texture.png', d / 'rocky_texture.png')
    _copy(playground / 'LICENSE', d / 'LICENSE')
    return f'''<mujoco model="mjp_rough">
  <!-- MuJoCo Playground rss2025 locomotion rough terrain (go1/xmls/scene_mjx_feetonly_rough_terrain.xml),
       Apache-2.0, see external/mujoco_playground/LICENSE. Robot removed; floor priority dropped (see
       examples/import_deepmind_scenes.py); flat ground added outside the 20 x 20 m patch. -->
{VISUAL}
  <asset>
    {SKY}
    <!-- https://polyhaven.com/a/rock_face -->
    <texture type="2d" name="groundplane" file="{(d / 'rocky_texture.png').relative_to(ROBOT_MODEL)}"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance=".8"/>
    <hfield name="hfield" file="{(d / 'hfield.png').relative_to(ROBOT_MODEL)}" size="10 10 .05 1.0"/>
    {CHECKER}
  </asset>
  <worldbody>
    <light pos="0 0 5.0" dir="0 0 -1" directional="true" castshadow="true"/>
    <geom name="floor" type="hfield" hfield="hfield" material="groundplane" contype="1" conaffinity="0" friction="1.0"/>
    <geom name="floor_outside" type="plane" size="0 0 0.05" pos="0 0 0" material="outside"/>
  </worldbody>
</mujoco>
'''


def mjpc_hill(mpc: Path):
    a = mpc / 'mjpc/tasks/quadruped/assets'
    d = EXT / 'mujoco_mpc'
    _copy(a / 'fractal_noise.png', d / 'fractal_noise.png')
    _copy(a / 'martian.png', d / 'martian.png')
    _copy(mpc / 'LICENSE', d / 'LICENSE')
    return f'''<mujoco model="mjpc_hill">
  <!-- MuJoCo MPC quadruped hill task (mjpc/tasks/quadruped/task_hill.xml + assets/fractal.xml),
       Apache-2.0, see external/mujoco_mpc/LICENSE. Robot, goal marker and planner settings removed. -->
{VISUAL}
  <asset>
    {SKY}
    <hfield name="fractal_noise" file="{(d / 'fractal_noise.png').relative_to(ROBOT_MODEL)}" size="5 5 1 2"/>
    <texture type="2d" name="martian" file="{(d / 'martian.png').relative_to(ROBOT_MODEL)}"/>
    <material name="martian" texture="martian"/>
    {CHECKER}
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.7 0.7 0.7" specular="0.3 0.3 0.3" directional="true" castshadow="true"/>
    <geom name="floor" size="50 50 0.05" pos="0 0 -0.01" type="plane" material="outside"/>
    <geom name="terrain" type="hfield" hfield="fractal_noise" rgba=".25 .25 .33 1"/>
  </worldbody>
</mujoco>
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--playground', type=Path, default=CODE / 'mujoco_playground')
    ap.add_argument('--mpc', type=Path, default=CODE / 'mujoco_mpc')
    args = ap.parse_args()
    for name, xml in (('mjp_rough', mjp_rough(args.playground)), ('mjpc_hill', mjpc_hill(args.mpc))):
        out = ROBOT_MODEL / f'scene_{name}.xml'
        out.write_text(xml)
        print(f'wrote {out.relative_to(ROBOT_MODEL.parents[1])}')


if __name__ == '__main__':
    main()
