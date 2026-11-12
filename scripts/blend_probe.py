"""Blend two deployed policies in MuJoCo: is there a walkable path from one gait to the other?

    python scripts/blend_probe.py --policy <student final.pt> --deploy-cfg <student deploy.yaml> \
        --teacher <teacher final.pt> [--speed 7] [--betas 0 0.25 0.5 0.75 1] [--legs-only]

Every control step both policies see the same 360-d observation and the robot gets
``(1 - beta) * student + beta * teacher``. If speed rises with beta and nothing falls, the
student can be pulled toward the teacher's gait in small steps, which is what a fading teacher
term in training relies on (kickstarting, Schmitt et al. arXiv 1803.03835; action priors, APEX
arXiv 2505.10022). A fall or a dead band between the two means the gaits are not connected and
a teacher term would first break the student. ``--legs-only`` keeps the student's wheel actions.
Also prints the stroke split (thigh / knee) per beta. CPU only; official step 0.0005 s.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Blend:
    def __init__(self, student, teacher, beta: float, legs_only: bool):
        import torch

        self.s, self.t, self.beta = student, teacher, beta
        self.mask = torch.ones(16)
        if legs_only:
            self.mask[3::4] = 0.0

    def reset(self):
        for p in (self.s, self.t):
            try:
                p.reset()
            except Exception:
                pass

    @property
    def psi(self):
        return self.s.psi

    def __call__(self, obs):
        a_s = self.s(obs)
        if self.beta <= 0.0:
            return a_s
        w = self.beta * self.mask.to(a_s)
        return (1.0 - w) * a_s + w * self.t(obs)


def _one(job: tuple) -> dict:
    import torch
    import drift_check as dc
    import stroke_probe as sp

    policy, deploy, teacher, beta, legs_only, speed, kg = job
    dc._init(policy, deploy)
    student = dc._RT.policy
    blend = Blend(student, torch.jit.load(teacher, map_location="cpu").eval(), beta, legs_only)

    def patched_init(*_a, **_k):  # stroke_probe calls dc._init again; keep the blended policy
        dc._RT.policy = blend

    dc._init = patched_init
    r = sp.probe(policy, deploy, speed, kg, 12.0, 6.0)
    r.update(beta=beta, kg=kg, fell=bool(sp.LAST.get("fell", False)), self_hits=int(sp.LAST.get("self", 0)))
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy-cfg", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--speed", type=float, default=7.0)
    ap.add_argument("--kg", type=float, nargs="+", default=[0.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--legs-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    jobs = [(a.policy, a.deploy_cfg, a.teacher, b, a.legs_only, a.speed, kg) for kg in a.kg for b in a.betas]
    with mp.get_context("spawn").Pool(min(a.jobs, len(jobs))) as pool:
        rows = pool.map(_one, jobs)
    print(f"blend at a {a.speed:g} m/s command{' (legs only)' if a.legs_only else ''}")
    print("  kg  beta  speed  fell self | front hub = thigh + knee, thigh rad/s | rear hub = thigh + knee, thigh rad/s")
    for r in rows:
        f, b = r["front"], r["rear"]
        print(f"{r['kg']:4g}  {r['beta']:.2f}  {r['speed']:5.2f}  {'FELL' if r['fell'] else '    '} {r['self_hits']:4d} | "
              f"{f['hub']:+.2f} = {f['thigh']:+.2f} {f['knee']:+.2f}, {f['thigh_w']:4.1f} | {b['hub']:+.2f} = {b['thigh']:+.2f} {b['knee']:+.2f}, {b['thigh_w']:4.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
