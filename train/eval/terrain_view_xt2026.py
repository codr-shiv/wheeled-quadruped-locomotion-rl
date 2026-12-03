"""Watch a policy in the REAL Terrain.py (xterra_ultimate_test, with its viewer and keys) on the official XTerra
leg curve. Same in-process patch as terrain_headless.py's XT_ACT_LAW=xterra2026: this repo's ActuatorModel (which
has the official curve) replaces Terrain's, and the bundle's actuator law is set to xterra2026. Nothing in
xterra_ultimate_test is modified.

usage: python train/eval/terrain_view_xt2026.py --model <ABS>/final.pt --gamma 1.0 [other Terrain.py args]
"""
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UT = Path(os.environ.get("XT_ULTIMATE_TEST", str(Path(__file__).resolve().parents[2] / "third_party" / "xterra_ultimate_test")))  # organisers' Terrain.py, vendored in this repo (unmodified, commit 6f3d298)
sys.path.insert(0, str(UT / "scripts"))
import Terrain as TR  # noqa: E402

spec = importlib.util.spec_from_file_location("_xt_actuator_repo", str(REPO / "scripts" / "_actuator.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
TR.pdr.ActuatorModel = mod.ActuatorModel
_lb = TR.pdr.load_policy_bundle


def _load(*a, **k):
    b = _lb(*a, **k)
    b.actuator_args.actuator_model = "xterra2026"
    print("[terrain_view_xt2026] actuator law: official XTerra leg curve (xterra2026)")
    return b


TR.pdr.load_policy_bundle = _load

# wheel top-speed hardware change (XT_WHEEL_W; scripts/_wheel_limit.py), drawn from --seed (Terrain.py default 42)
_s_wl = importlib.util.spec_from_file_location("_xt_wheel_limit", str(REPO / "scripts" / "_wheel_limit.py"))
_wl = importlib.util.module_from_spec(_s_wl); _s_wl.loader.exec_module(_wl)
_wl.patch_terrain(TR, int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 42)

sys.argv = ["Terrain.py", *sys.argv[1:]]
os.chdir(UT)
TR.main()
