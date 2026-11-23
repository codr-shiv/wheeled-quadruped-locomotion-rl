#!/usr/bin/env python3
"""Keyboard teleop on a plain MuJoCo checkerboard floor.

Runs Terrain.py forced to gamma 0 (no payload, 0.80 friction on every wheel,
no shoves, no obstacles) with the stock MuJoCo checker plane instead of grass.
The live CoG marker and height graph come from Terrain.py (--no-cog hides them).

    python3 scripts/teleop_flat.py                       # submission/final.pt
    python3 scripts/teleop_flat.py --model path/to/final.pt
    python3 scripts/teleop_flat.py --gamma 1             # randomisation on, floor stays flat
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _scene_builder as scenebuild  # noqa: E402
import Terrain  # noqa: E402


def _checker_scene(gamma: float = 0.0, seed: int = 101, robot: str = "dhav1w") -> Path:
    xml = scenebuild.build_flat_scene(robot=robot)
    xml = xml.replace('material="grass"', 'material="groundplane"')
    xml = xml.replace('reflectance="0.2"', 'reflectance="0"')  # no mirror floor
    return scenebuild.write_scene(xml, "scene_teleop_checker.xml", robot=robot)


if __name__ == "__main__":
    Terrain.build_gamma_scene = _checker_scene
    args = list(sys.argv[1:])
    if "--gamma" not in args and "-g" not in args:
        args += ["--gamma", "0"]
    sys.argv = [sys.argv[0]] + args
    Terrain.main()
