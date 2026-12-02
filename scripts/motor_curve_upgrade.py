"""Upgrade YAML records (deploy.yaml, params/env.yaml) from the retired linear leg law to the posted curve's numbers
(user 2026-12-02: "forget about the old curve entirely"). Hip/thigh: effort / saturation 40 -> XT_PLATEAU (38.71 N*m),
velocity limit 19.0315 -> XT_ZERO_SPEED (24.3 rad/s); knee x KNEE_REDUCTION torque, / KNEE_REDUCTION speed
(77.42 N*m, 12.15 rad/s). Wheels unchanged. Only these three fields are touched, in lists (deploy.yaml) and
`key: value` lines (env.yaml); everything else stays byte-identical. The torque the policy was trained with is the
curve in every case (xt_curve_actuator.py), so this only corrects the descriptor.

scripts/_actuator.py refuses a deploy.yaml that still carries the retired numbers under the curve law: run this first.
usage: python scripts/motor_curve_upgrade.py <file or dir> [...]   (dirs: every *.yaml below, third_party/ skipped)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

def _constants():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xterra_loco import actuator_curves as xtc   # loads dhav1w_constants by path (no mjlab import needed)
    return xtc.constants()


def mapping() -> dict[str, dict[str, str]]:
    C = _constants()
    old_e, old_v = C.RETIRED_LEG_EFFORT, C.RETIRED_LEG_NO_LOAD_SPEED
    k = C.KNEE_REDUCTION
    e = {repr(float(old_e)): repr(float(C.EFFORT_HIP)), repr(float(old_e * k)): repr(round(C.EFFORT_HIP * k, 6))}
    v = {repr(float(old_v)): repr(float(C.HIP_NO_LOAD_SPEED)), repr(float(old_v / k)): repr(round(C.HIP_NO_LOAD_SPEED / k, 6))}
    return {"effort_limit": e, "saturation_effort": e, "velocity_limit": v}


def upgrade_text(text: str, M: dict) -> tuple[str, bool]:
    cur, ind, out, hit = None, 0, [], False
    for ln in text.split("\n"):
        m = re.match(r"^(\s*)(effort_limit|saturation_effort|velocity_limit):\s*$", ln)
        if m:
            cur, ind = m.group(2), len(m.group(1))
            out.append(ln)
            continue
        if cur is not None:
            li = re.match(r"^(\s*)- ([0-9.]+)\s*$", ln)
            if li and len(li.group(1)) >= ind:
                v = M[cur].get(li.group(2))
                if v:
                    ln, hit = f"{li.group(1)}- {v}", True
                out.append(ln)
                continue
            cur = None
        kv = re.match(r"^(\s*)(effort_limit|saturation_effort|velocity_limit): ([0-9.]+)\s*$", ln)
        if kv and kv.group(3) in M[kv.group(2)]:
            ln, hit = f"{kv.group(1)}{kv.group(2)}: {M[kv.group(2)][kv.group(3)]}", True
        out.append(ln)
    return "\n".join(out), hit


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    M = mapping()
    n = 0
    for a in argv:
        p = Path(a)
        files = sorted(p.rglob("*.yaml")) if p.is_dir() else [p]
        for f in files:
            if "third_party" in f.parts or not f.is_file():
                continue
            t, hit = upgrade_text(f.read_text(), M)
            if hit:
                f.write_text(t)
                n += 1
    print(f"[motor_curve_upgrade] {n} file(s) upgraded to the posted curve's numbers")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
