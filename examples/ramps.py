"""Ramp course: up 15 / 20 / 25 deg, then down 15 / 20 / 25 deg, with a flat landing after every ramp. No obstacles.

Profile along +x (local x = 0 at the start of the course, z = 0 at both ends), all values in metres:

    lead flat 2 | UP 15 | flat 4 | UP 20 | flat 4 | UP 25 | flat 4 (top, 4.10 high)
                | DOWN 15 | flat 4 | DOWN 20 | flat 4 | DOWN 25 | flat 2

Each ramp is RAMP_SLOPE_LEN = 4 m measured along the slope (rise 1.04 / 1.37 / 1.69 m), long enough for the robot to
settle on the incline: 4 m at 2 m/s is 2 s. Total length about 46.5 m, top 4.10 m.

The surface is solid boxes: flats are blocks down to z = 0, each ramp is a thick plank whose top face runs exactly from
one landing edge to the next, so there are no steps or gaps at the joins (only the slope change). Wheels use their own
friction (0.8; tan 25 deg = 0.47, so the steepest ramp holds a parked robot). The lane is 4 m wide and the raised part
has no side walls: driving off the side is a fall.

Used by:
  examples/endless_lane.py      tile 'H ramps' of the endless lane (shuffled in between the other tiles)
  examples/make_ramp_scene.py   stand-alone scene 'ramps' (scene_ramps.xml)
"""
from __future__ import annotations

import math

import numpy as np

ANGLES = (15.0, 20.0, 25.0)
RAMP_SLOPE_LEN = 4.0
FLAT = 4.0
LEAD = 2.0
TAIL = 2.0
PLANK = 0.4  # ramp plank thickness (m)


def segments():
    """[(kind, x0, x1, z0, z1)] with kind 'flat' or 'ramp'."""
    segs, x, z = [], 0.0, 0.0

    def add(kind, dx, dz):
        nonlocal x, z
        segs.append((kind, x, x + dx, z, z + dz))
        x, z = x + dx, z + dz

    add('flat', LEAD, 0.0)
    for a in ANGLES:
        r = math.radians(a)
        add('ramp', RAMP_SLOPE_LEN * math.cos(r), RAMP_SLOPE_LEN * math.sin(r))
        add('flat', FLAT, 0.0)
    for i, a in enumerate(ANGLES):
        r = math.radians(a)
        add('ramp', RAMP_SLOPE_LEN * math.cos(r), -RAMP_SLOPE_LEN * math.sin(r))
        add('flat', FLAT if i < len(ANGLES) - 1 else TAIL, 0.0)
    return segs


def length() -> float:
    return segments()[-1][2]


def height(x):
    """Surface height at local x (vectorised)."""
    s = segments()
    xp = [s[0][1]] + [g[2] for g in s]
    zp = [s[0][3]] + [g[4] for g in s]
    return np.interp(x, xp, zp)


def geoms(half_w: float, material: str, fmt=lambda v: ' '.join(f'{x:.5g}' for x in v)) -> list[str]:
    """MJCF <geom> boxes for the course, local frame (x along the course, lane y in [-half_w, half_w])."""
    out = []
    for kind, x0, x1, z0, z1 in segments():
        if kind == 'flat':
            if z0 <= 1e-9:
                hz = 0.1  # ground-level flat: a 20 cm slab whose top is z = 0
                out.append(f'<geom type="box" pos="{fmt(((x0 + x1) / 2, 0, -hz))}" '
                           f'size="{fmt(((x1 - x0) / 2, half_w, hz))}" material="{material}"/>')
            else:
                out.append(f'<geom type="box" pos="{fmt(((x0 + x1) / 2, 0, z0 / 2))}" '
                           f'size="{fmt(((x1 - x0) / 2, half_w, z0 / 2))}" material="{material}"/>')
            continue
        th = math.atan2(z1 - z0, x1 - x0)
        L = math.hypot(x1 - x0, z1 - z0)
        # centre of the plank: midpoint of the top face moved PLANK/2 along the inward normal (-sin, cos) * -1
        cx = (x0 + x1) / 2 + math.sin(th) * PLANK / 2
        cz = (z0 + z1) / 2 - math.cos(th) * PLANK / 2
        out.append(f'<geom type="box" pos="{fmt((cx, 0, cz))}" size="{fmt((L / 2, half_w, PLANK / 2))}" '
                   f'euler="0 {-th:.6f} 0" material="{material}"/>')
        # fill under the plank down to z = 0 (looks solid; also catches a robot that rolls back off the edge)
        lo = min(z0, z1)
        if lo > 1e-9:
            out.append(f'<geom type="box" pos="{fmt(((x0 + x1) / 2, 0, lo / 2))}" '
                       f'size="{fmt(((x1 - x0) / 2 - 0.05, half_w, lo / 2))}" material="{material}"/>')
    return out


def describe() -> str:
    rows = [f'{k:<5} x {x0:6.2f} -> {x1:6.2f}   z {z0:5.2f} -> {z1:5.2f}' for k, x0, x1, z0, z1 in segments()]
    return '\n'.join(rows) + f'\nlength {length():.2f} m, top {max(s[4] for s in segments()):.2f} m'


if __name__ == '__main__':
    print(describe())
