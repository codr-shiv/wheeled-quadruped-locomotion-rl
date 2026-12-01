"""teleop_dash.py (endless practice lane, transmitter or keyboard) with a heavier payload.

Terrain.py sets the payload to 10 kg x gamma at the (+7, +7, +14) cm corner. This launcher keeps that
offset and the rest of the gamma randomisation, and only scales the mass: --payload-kg K gives K x gamma kg.
Nothing in ultimate_test is edited.

    python teleop_dash_payload.py --payload-kg 15 --rc --model <final.pt>      # transmitter
    python teleop_dash_payload.py --payload-kg 15 --model <final.pt>           # keyboard
"""
import sys
from pathlib import Path

SCRIPTS = Path.home() / 'Desktop/code/xterra/ultimate_test/scripts'
sys.path.insert(0, str(SCRIPTS))

kg = 15.0
if '--payload-kg' in sys.argv:
    i = sys.argv.index('--payload-kg')
    kg = float(sys.argv[i + 1])
    del sys.argv[i:i + 2]

import Terrain  # noqa: E402
import teleop_dash  # noqa: E402  (endless lane scene + per-tick lane hook)

_orig = Terrain.get_gamma_dr_params


def _heavier(gamma, rng):
    p = _orig(gamma, rng)
    p.payload_kg = float(kg * max(0.0, min(1.0, float(gamma))))
    return p


Terrain.get_gamma_dr_params = _heavier
print(f'[payload] {kg:g} kg x gamma (Terrain.py default: 10 kg x gamma), same corner offset')

if '--lane100' in sys.argv:
    sys.argv.remove('--lane100')
    Terrain.build_gamma_scene = teleop_dash._lane100_scene
else:
    Terrain.build_gamma_scene = teleop_dash._endless_scene
    Terrain.STEP_HOOKS.append(teleop_dash._endless_hook())
Terrain.main()
