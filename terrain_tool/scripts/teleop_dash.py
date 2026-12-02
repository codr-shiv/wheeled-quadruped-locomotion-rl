#!/usr/bin/env python3
"""Steering practice in Terrain.py's viewer on an ENDLESS dash lane built from the gym-quadruped terrains.

Runs Terrain.py unchanged in behaviour (HUD, CoG graphs, keyboard, --rc transmitter, --gamma) but swaps its
terrain for gym-quadruped's endless lane (``examples/endless_lane.py``): 4 m wide, every feature <= 10 cm,
25 m tiles that jump to the front once they are 8 m behind you, each time with a new random obstacle layout
that always leaves a robot-wide way through (corridors and slalom gates). A sign (SAND, GRASS, ROAD, MARBLE, ...)
stands where each surface starts. gamma (and the G key) sets the obstacle density (none at 0, densest at 1) and,
as in Terrain.py, the robot: payload / COM offset, wheel friction, motor scaling, delay, noise, shoves.

The terminal prints [LANE] lines: the tile you enter, and every 100 m the split time and how many
obstacles you have touched. R resets to the start line and rebuilds the lane.

    python3 scripts/teleop_dash.py --rc --model <final.pt>              # transmitter (keyboard when it is not on)
    python3 scripts/teleop_dash.py --rc --model <final.pt> --gamma 0.5  # about half the obstacles, heavier robot
    python3 scripts/teleop_dash.py --model <final.pt> --lane100         # the fixed 100 m lane instead

Rebuild the endless lane (obstacle shapes, corridor width, density) in gym-quadruped:
    python examples/endless_lane.py [--seed N] [--gap 1.0] [--density 1.0]
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _scene_builder as scenebuild  # noqa: E402
import Terrain  # noqa: E402

GQ = Path(os.environ.get("XT_GQ", Path(__file__).resolve().parents[2]))  # the gym branch root (XT_GQ: another checkout)
LANE100_XML = GQ / "gym_quadruped/robot_model/scene_dash100.xml"
ENDLESS_XML = GQ / "gym_quadruped/robot_model/scene_dash_endless.xml"


def _wrap(lane_xml: Path, name: str, robot: str) -> Path:
    """Terrain.py's scene: our robot + visual header, the lane's materials / heightfields / geoms / bodies."""
    if not lane_xml.exists():
        raise FileNotFoundError(f"{lane_xml} missing: build it in gym-quadruped/examples first")
    root = ET.parse(lane_xml).getroot()
    assets = "".join("    " + ET.tostring(e, encoding="unicode").strip() + "\n"
                     for e in root.find("asset") if not (e.tag == "texture" and e.get("type") == "skybox"))
    world = "".join("    " + ET.tostring(e, encoding="unicode").strip() + "\n" for e in root.find("worldbody")
                    if e.tag != "light")  # Terrain.py's scene header already lights the scene
    header = scenebuild._scene_header(f"dhav1w_{name}", robot).replace("  </asset>\n", assets + "  </asset>\n", 1)
    xml = header + "  <worldbody>\n" + scenebuild._SCENE_LIGHT + world + "  </worldbody>\n</mujoco>\n"
    return scenebuild.write_scene(xml, f"scene_{name}.xml", robot=robot)


def _lane100_scene(gamma: float = 0.0, seed: int = 101, robot: str = "dhav1w") -> Path:
    print("  Terrain     : dash100 lane (fixed; gamma changes the robot only), finish line at x = 100 m")
    return _wrap(LANE100_XML, "dash100", robot)


def _endless_scene(gamma: float = 0.0, seed: int = 101, robot: str = "dhav1w") -> Path:
    print("  Terrain     : endless steering lane (gamma = obstacle density + robot DR); [LANE] lines report progress")
    return _wrap(ENDLESS_XML, "dash_endless", robot)


def _endless_hook():
    sys.path.insert(0, str(GQ / "examples"))
    import endless_lane  # noqa: PLC0415

    state = {}

    def hook(model, data, viewer, gamma=1.0):
        if "lane" not in state:  # lays out the first tiles; obstacle density = gamma (none at 0, all at 1)
            state["lane"] = endless_lane.EndlessLane(model, data, density=gamma)
        state["lane"].update(lock=viewer.lock, density=gamma)  # a new gamma (G key) re-lays the tiles ahead
        if hasattr(state["lane"], "cull"):  # collide only with obstacles near the robot (~1100 slots otherwise)
            with viewer.lock():
                state["lane"].cull()
        with viewer.lock():
            state["lane"].draw_labels(viewer)  # SAND / GRASS / MARBLE ... signs beside the lane

    return hook


if __name__ == "__main__":
    if "--lane100" in sys.argv:
        sys.argv.remove("--lane100")
        Terrain.build_gamma_scene = _lane100_scene
    else:
        Terrain.build_gamma_scene = _endless_scene
        Terrain.STEP_HOOKS.append(_endless_hook())
    Terrain.main()
