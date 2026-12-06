"""Terrain.py (the team's vendored stress test, unmodified) + a ramp course added to its scene (user 2026-12-01:
"add ramps to that with no cliffs so just ground level getting higher").

The vendored script is imported by path and run as is; only its scene builder is wrapped: after Terrain.py writes its
scene XML, static ramp geoms are inserted into the worldbody. Along the driving direction (+x) the course is
continuous, with no drop-offs: incline up -> flat plateau -> steeper incline up -> ... -> plateau -> inclines back down to
the ground in reverse order. The ramps are --ramp-width wide (default 12 m, centred on y = 0): driving off a plateau
SIDEWAYS is a drop.

Terrain.py's obstacles stay. Its streamed obstacles sit at ground level, so on the ramps and plateaus they are
underneath the surface (hidden); only near a ramp's foot can one stick out. Use --no-obstacles for clean ramps.

Motor law: like Terrain.py, the organisers' DC default; XT_ACT_LAW=xterra2026 swaps in the training law (as in
train/eval/terrain_headless.py).

Transmitter (Terrain.py --rc): full right stick forward = --rc-vx-max (default 7.0 m/s, the trained cap; the vendored
_rc_input default is 6.0), set in process.

usage (from the repo root; every Terrain.py option passes through):
  python train/eval/terrain_ramps.py --model logs/pipeline/S4V/gates/3000/export/final.pt --gamma 1.0
  python train/eval/terrain_ramps.py --model <final.pt> --angles 10 15 20 25 --ramp-len 8 --plateau 6 --start 12
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import importlib.util
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / "third_party" / "xterra_ultimate_test"
SURF = 'contype="1" conaffinity="1" solref="0.002 1" solimp="0.95 0.99 0.001 0.5 2"'


def ramp_course(angles: list[float], ramp_len: float, plateau: float, start: float, width: float,
                thick: float = 0.10, mat: str = "stone_light") -> tuple[list[str], dict]:
    """Geoms for: [incline up at a_i, plateau] for each angle, then the inclines down in reverse order.
    Each incline is a thin box whose top surface runs exactly from (x0, z0) to (x0 + L cos a, z0 +- L sin a);
    plateaus are solid blocks from the ground to their top. Returns (geom XML lines, summary)."""
    g, x, z, i = [], float(start), 0.0, 0
    hy = width / 2.0

    def incline(x0: float, z0: float, a_deg: float, up: bool) -> tuple[float, float]:
        nonlocal i
        a = math.radians(a_deg) * (1.0 if up else -1.0)
        x1, z1 = x0 + ramp_len * math.cos(a), z0 + ramp_len * math.sin(a)
        xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
        n = (-math.sin(a), math.cos(a))                     # top-surface normal (x, z)
        cx, cz = xm - n[0] * thick / 2, zm - n[1] * thick / 2
        q = (math.cos(-a / 2), 0.0, math.sin(-a / 2), 0.0)  # rotation about y: +x tilts up by a
        g.append(f'    <geom name="ramp_{i}" type="box" material="{mat}" size="{ramp_len / 2 + 0.05:.3f} {hy:.3f} '
                 f'{thick / 2:.3f}" pos="{cx:.4f} 0 {cz:.4f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" {SURF}/>')
        i += 1
        return x1, z1

    def block(x0: float, top: float, length: float):
        nonlocal i
        g.append(f'    <geom name="ramp_{i}" type="box" material="{mat}" size="{length / 2:.3f} {hy:.3f} {top / 2:.4f}" '
                 f'pos="{x0 + length / 2:.4f} 0 {top / 2:.4f}" {SURF}/>')
        i += 1

    for a in angles:                      # up
        x, z = incline(x, z, a, True)
        block(x, z, plateau)
        x += plateau
    for a in reversed(angles):            # back down to the ground
        x, z = incline(x, z, a, False)
        if z > 1e-3:
            block(x, z, plateau)
            x += plateau
    return g, {"x_start": start, "x_end": x, "top_m": sum(ramp_len * math.sin(math.radians(a)) for a in angles)}


RC_VX_MAX = 7.0   # full right stick forward = the trained / exported forward cap (final.pt clamps vx to 7.0)


def set_rc_vx_max(vx_max: float) -> None:
    """Full-stick forward command of the FlySky transmitter (Terrain.py --rc). The vendored _rc_input.LIMITS has
    vx +-6 m/s; this raises the forward end in process (reverse unchanged), so nothing in third_party is edited.
    RCInput copies LIMITS when Terrain.py creates it, after this runs."""
    import _rc_input   # Terrain.py's scripts folder is on sys.path; the same module object Terrain.py imports
    _rc_input.LIMITS["vx"] = (_rc_input.LIMITS["vx"][0], float(vx_max))


def add_ramp_args(ap: argparse.ArgumentParser, prefix: str = "") -> None:
    ap.add_argument(f"--{prefix}angles", type=float, nargs="*", default=[10.0, 15.0, 20.0, 25.0],
                    help="incline angles in degrees, climbed in this order, then descended in reverse")
    ap.add_argument(f"--{prefix}ramp-len" if not prefix else f"--{prefix}len", type=float, default=8.0,
                    help="length of each incline along its surface (m)")
    ap.add_argument(f"--{prefix}plateau", type=float, default=6.0, help="flat length between inclines (m)")
    ap.add_argument(f"--{prefix}start", type=float, default=12.0, help="x of the first ramp's foot (spawn at x ~ 0)")
    ap.add_argument(f"--{prefix}ramp-width" if not prefix else f"--{prefix}width", type=float, default=12.0)
    ap.add_argument("--no-obstacles", action="store_true", help="drop Terrain.py's obstacles (clean ramps)")


def install_ramps(TR, angles, ramp_len, plateau, start, width, no_obstacles) -> None:
    """Wrap Terrain.py's scene builder: after it writes its scene XML, insert the ramp course into the worldbody."""
    orig = TR.build_gamma_scene

    def build_with_ramps(*a, **k):
        path = Path(orig(*a, **k))
        xml = path.read_text()
        if no_obstacles:
            # mocap obstacle bodies are one line each (_as_mocap_body): drop every line holding a tr_obs_ geom
            xml = "\n".join(ln for ln in xml.splitlines() if "tr_obs_" not in ln) + "\n"
        geoms, info = ramp_course(angles, ramp_len, plateau, start, width)
        xml = xml.replace("  </worldbody>", "\n".join(geoms) + "\n  </worldbody>", 1)
        path.write_text(xml)
        print(f"  Ramps       : {' / '.join(f'{x:g}' for x in angles)} deg up then down, "
              f"x {info['x_start']:.0f} -> {info['x_end']:.0f} m, top {info['top_m']:.2f} m, "
              f"width {width:g} m" + (" (obstacles removed)" if no_obstacles else ""))
        return path

    TR.build_gamma_scene = build_with_ramps


def resolve_model_args(rest: list[str]) -> list[str]:
    """Model paths are given relative to where the user runs this; resolve them before changing directory."""
    rest = list(rest)
    for j, tok in enumerate(rest):
        if tok in ("--model", "-m") and j + 1 < len(rest):
            rest[j + 1] = str(Path(rest[j + 1]).resolve())
        elif tok.startswith("--model="):
            rest[j] = "--model=" + str(Path(tok.split("=", 1)[1]).resolve())
        elif tok.endswith(".pt") and not tok.startswith("-") and (j == 0 or rest[j - 1] not in ("--model", "-m")):
            rest[j] = str(Path(tok).resolve())
    return rest


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)   # a bare --rc must stay Terrain.py's
    ap.add_argument("--angles", type=float, nargs="*", default=[10.0, 15.0, 20.0, 25.0])
    ap.add_argument("--ramp-len", type=float, default=8.0, help="length of each incline along its surface (m)")
    ap.add_argument("--plateau", type=float, default=6.0, help="flat length between inclines (m)")
    ap.add_argument("--start", type=float, default=12.0, help="x of the first ramp's foot (spawn at x ~ 0)")
    ap.add_argument("--ramp-width", type=float, default=12.0)
    ap.add_argument("--no-obstacles", action="store_true", help="drop Terrain.py's obstacles (clean ramps)")
    ap.add_argument("--rc-vx-max", type=float, default=RC_VX_MAX,
                    help=f"transmitter full-stick forward speed, m/s (default {RC_VX_MAX:g}; vendored default 6)")
    mine, rest = ap.parse_known_args()
    rest = resolve_model_args(rest)
    os.chdir(VENDOR)                      # Terrain.py's own paths are relative to the evaluator root
    sys.path.insert(0, str(VENDOR / "scripts"))
    spec = importlib.util.spec_from_file_location("Terrain", str(VENDOR / "scripts" / "Terrain.py"))
    TR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TR)

    law = os.environ.get("XT_ACT_LAW", "xterra2026")
    if law != "auto":   # this repo's ActuatorModel (adds the official leg curve); the vendored copy stays untouched
        s2 = importlib.util.spec_from_file_location("_xt_actuator_repo", str(REPO / "scripts" / "_actuator.py"))
        mod = importlib.util.module_from_spec(s2); s2.loader.exec_module(mod)
        TR.pdr.ActuatorModel = mod.ActuatorModel
        _lb = TR.pdr.load_policy_bundle

        def _load(*a, **k):
            b = _lb(*a, **k); b.actuator_args.actuator_model = law; return b
        TR.pdr.load_policy_bundle = _load

    install_ramps(TR, mine.angles, mine.ramp_len, mine.plateau, mine.start, mine.ramp_width, mine.no_obstacles)
    set_rc_vx_max(mine.rc_vx_max)
    sys.path.insert(0, str(REPO / "train" / "eval"))
    from wheel_eval_hook import install_from_env as _install_wheel_eval  # noqa: E402
    _install_wheel_eval()
    sys.argv = [str(VENDOR / "scripts" / "Terrain.py")] + rest
    TR.main()


if __name__ == "__main__":
    main()
