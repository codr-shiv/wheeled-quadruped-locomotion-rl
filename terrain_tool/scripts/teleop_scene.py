#!/usr/bin/env python3
"""Terrain.py's viewer (HUD, CoG graphs, keyboard, --rc transmitter, --gamma) on ANY scene of this gym branch.

This is the unchanged Terrain.py tool from the ultimate_test branch (scripts/, xterra_loco/ copied here); only the
terrain is swapped for a gym-quadruped scene from gym_quadruped/robot_model/scene_<name>.xml.

    python terrain_tool/scripts/teleop_scene.py --rc --model <final.pt> --scene ramps
    python terrain_tool/scripts/teleop_scene.py --rc --model <final.pt> --scene dash_endless --gamma 0
    python terrain_tool/scripts/teleop_scene.py --model <final.pt> --scene myo_dense          # keyboard only

--scene dash_endless runs the endless lane exactly as teleop_dash.py does (tiles move ahead of you, [LANE] lines,
the ramp tile included); every other name is a fixed scene. All other flags are Terrain.py's own.
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # the gym branch
os.environ.setdefault("XT_GQ", str(ROOT))
sys.path.insert(0, str(HERE))
import teleop_dash as td  # noqa: E402  (imports Terrain)

RM = Path(td.GQ) / "gym_quadruped" / "robot_model"


def _absolute_copy(name: str) -> Path:
    """The scene with its asset file paths made absolute, so it can be wrapped from another folder."""
    src = RM / f"scene_{name}.xml"
    if not src.exists():
        have = sorted(p.stem[6:] for p in RM.glob("scene_*.xml"))
        sys.exit(f"unknown scene '{name}'. Available: {' '.join(have)}")
    tree = ET.parse(src)
    root = tree.getroot()
    # prefix the scene's asset names: Terrain.py's scene header defines its own (e.g. 'groundplane')
    asset = root.find("asset")
    names = {e.get("name") for e in (asset if asset is not None else []) if e.get("name")}
    for el in root.iter():
        f = el.get("file")
        if f and not os.path.isabs(f):
            el.set("file", str((RM / f).resolve()))
        for attr in ("name", "texture", "material", "hfield", "mesh"):
            v = el.get(attr)
            if v in names and (attr != "name" or el in list(asset)):
                el.set(attr, f"g_{v}")
    out = HERE.parent / ".cache"
    out.mkdir(exist_ok=True)
    dst = out / f"scene_{name}.xml"
    tree.write(dst)
    return dst


def main():
    argv = sys.argv[1:]
    name = "dash_endless"
    if "--scene" in argv:
        i = argv.index("--scene")
        name = argv[i + 1]
        del argv[i:i + 2]
    sys.argv = [sys.argv[0]] + argv
    if name == "dash_endless":
        td.Terrain.build_gamma_scene = td._endless_scene
        td.Terrain.STEP_HOOKS.append(td._endless_hook())
    else:
        path = _absolute_copy(name)

        def scene(gamma: float = 0.0, seed: int = 101, robot: str = "dhav1w") -> Path:
            print(f"  Terrain     : gym scene '{name}' (fixed; gamma changes the robot only)")
            return td._wrap(path, f"gym_{name}", robot)  # gym_ prefix: never overwrite Terrain.py's own scenes

        td.Terrain.build_gamma_scene = scene
    td.Terrain.main()


if __name__ == "__main__":
    main()
