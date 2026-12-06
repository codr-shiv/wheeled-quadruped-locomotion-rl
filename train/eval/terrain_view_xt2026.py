"""Watch a policy in the REAL Terrain.py (xterra_ultimate_test, with its viewer and keys) on the official XTerra
leg curve. Same in-process patch as terrain_headless.py's XT_ACT_LAW=xterra2026: this repo's ActuatorModel (which
has the official curve) replaces Terrain's, and the bundle's actuator law is set to xterra2026. Nothing in
xterra_ultimate_test is modified.

Own flags (everything else passes through to Terrain.py):
  --rc-vx-max V      transmitter full right stick forward = V m/s (default 7.0 = the trained / exported cap;
                     the vendored _rc_input default is 6.0). Set in process; third_party is not edited.
  --ramps            add terrain_ramps.py's ramp course in front of the spawn (+x): inclines up at --ramp-angles
                     (default 10 15 20 25 deg), each followed by a flat plateau, then back down in reverse order
  --ramp-angles A..  --ramp-len L (8 m)  --ramp-plateau P (6 m)  --ramp-start X (12 m)  --ramp-width W (12 m)
  --no-obstacles     (with --ramps) drop Terrain.py's obstacles for clean ramps
  --payload-kg KG    override the corner payload Terrain.py derives from gamma (10 kg at gamma 1; 0 = no payload);
                     everything else gamma sets stays (obstacle height, friction, shoves, delay, noise)

usage: python train/eval/terrain_view_xt2026.py --model final.pt --gamma 1.0 [--rc /dev/ttyUSB0] [--ramps] [...]
       python train/eval/terrain_view_xt2026.py --model final.pt --gamma 1.0 --rc --ramps --no-obstacles
"""
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UT = Path(os.environ.get("XT_ULTIMATE_TEST", str(Path(__file__).resolve().parents[2] / "third_party" / "xterra_ultimate_test")))  # organisers' Terrain.py, vendored in this repo (unmodified, commit 6f3d298)
sys.path.insert(0, str(REPO / "train" / "eval"))
from wheel_eval_hook import install_from_env as _install_wheel_eval  # noqa: E402
_install_wheel_eval()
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

import argparse  # noqa: E402
import terrain_ramps as RAMPS  # noqa: E402  (ramp_course, install_ramps, set_rc_vx_max: one implementation)

ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)   # a bare --rc must stay Terrain.py's
ap.add_argument("--rc-vx-max", type=float, default=RAMPS.RC_VX_MAX)
ap.add_argument("--ramps", action="store_true")
ap.add_argument("--payload-kg", type=float, default=None)
RAMPS.add_ramp_args(ap, prefix="ramp-")
mine, rest = ap.parse_known_args()
RAMPS.set_rc_vx_max(mine.rc_vx_max)
if mine.ramps:
    RAMPS.install_ramps(TR, mine.ramp_angles, mine.ramp_len, mine.ramp_plateau, mine.ramp_start, mine.ramp_width,
                        mine.no_obstacles)
elif mine.no_obstacles:
    raise SystemExit("--no-obstacles needs --ramps")
if mine.payload_kg is not None:   # Terrain.py calls this at start and on every live gamma change (G / Shift+G)
    _dr = TR.get_gamma_dr_params

    def _dr_payload(gamma, rng):
        d = _dr(gamma, rng)
        d.payload_kg = float(mine.payload_kg)
        return d
    TR.get_gamma_dr_params = _dr_payload
print(f"[terrain_view_xt2026] transmitter vx full stick {mine.rc_vx_max:g} m/s"
      + (f"; ramps {' / '.join(f'{x:g}' for x in mine.ramp_angles)} deg" if mine.ramps else "")
      + (f"; payload {mine.payload_kg:g} kg (gamma's payload overridden)" if mine.payload_kg is not None else ""))
sys.argv = ["Terrain.py", *RAMPS.resolve_model_args(rest)]
os.chdir(UT)
TR.main()
