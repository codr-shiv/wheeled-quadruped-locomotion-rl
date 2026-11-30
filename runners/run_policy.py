"""50 Hz inference loop for final.pt on the robot side (no simulator code).

Policy: the stateful LSTM of runners/policy.py. The observation is ONE 60-d frame per step (deploy.yaml
``history_size: 1``): the concatenation, in deploy.yaml order, of ``velocity_commands`` (3), ``base_ang_vel`` (3,
x 0.25), ``projected_gravity`` (3), ``joint_pos_rel`` (16, relative to default, wheels zeroed), ``joint_vel_rel``
(16, x 0.05), ``last_action`` (16, the previous raw action) and ``pose_commands`` (3, the nominal pose = 0). The LSTM
memory (h, c) is zero at power-on (``PolicyRunner.__init__`` / ``power_on()``) and then carried across every step;
it is never reset during operation (trained that way). For the first ``stand_s`` seconds after power-on (1 s) the
runner sends a stand-still command whatever the caller asks, so the memory settles on the standing robot before the
dash command (standing start of the 100 m dash). Actions: leg target = default_pos + scale x action (position),
wheel target = scale x action (velocity, clipped to deploy.yaml's wheel clip).

    from runners.run_policy import PolicyRunner
    r = PolicyRunner("final.pt", "deploy.yaml")          # power-on: h = c = 0
    targets = r.step(cmd=(vx, vy, wz), gyro=..., gravity=..., q=..., dq=...)   # every 20 ms
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from runners.policy import ACTION_DIM, load_policy

POLICY_DT = 0.02


class PolicyRunner:
    def __init__(self, policy_path: str | Path = "final.pt", deploy_yaml: str | Path = "deploy.yaml",
                 stand_s: float = 1.0):
        self.policy = load_policy(policy_path)
        self.dep = yaml.safe_load(open(deploy_yaml))
        hist = int(self.dep.get("history_size", 1))
        if hist != 1:
            raise ValueError(f"deploy.yaml history_size {hist}: this runner feeds one frame per step (LSTM policy)")
        self.terms = [(t["name"], float(t.get("scale", 1.0))) for t in self.dep["observations"]]
        order = self.dep["action_joint_order"]
        scale, kind, lo, hi = {}, {}, {}, {}
        for grp in self.dep["actions"].values():
            for i, jn in enumerate(grp["joint_names"]):
                scale[jn] = float(grp["scale"][i])
                kind[jn] = grp["kind"]
                c = (grp.get("clip") or {}).get(jn, [-np.inf, np.inf])
                lo[jn], hi[jn] = float(c[0]), float(c[1])
        dj = self.dep["default_joint_pos"]
        dj = [dj[jn] for jn in order] if isinstance(dj, dict) else dj
        self.default = np.asarray(dj, dtype=np.float32)
        self.scale = np.asarray([scale[j] for j in order], dtype=np.float32)
        self.is_wheel = np.asarray([kind[j] == "velocity" for j in order])
        self.lo = np.asarray([lo[j] for j in order], dtype=np.float32)
        self.hi = np.asarray([hi[j] for j in order], dtype=np.float32)
        self.raw_clip = float(self.dep.get("raw_action_clip", 100.0))
        self.stand_steps = int(round(float(stand_s) / POLICY_DT))
        self.power_on()

    def power_on(self) -> None:
        """Power-on state: LSTM memory zero, no previous action, stand-still window restarts. Call it only when the
        robot is (re)powered, never between runs of a session (the policy was trained with a kept memory)."""
        self.policy.reset_state(1)
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.n = 0

    def _frame(self, cmd, gyro, gravity, q, dq) -> np.ndarray:
        jp = np.asarray(q, np.float32) - self.default
        jp[self.is_wheel] = 0.0
        vals = {"velocity_commands": np.asarray(cmd, np.float32), "base_ang_vel": np.asarray(gyro, np.float32),
                "projected_gravity": np.asarray(gravity, np.float32), "joint_pos_rel": jp,
                "joint_vel_rel": np.asarray(dq, np.float32), "last_action": self.last_action.copy(),
                "pose_commands": np.zeros(3, np.float32)}
        out = []
        for name, sc in self.terms:
            if name not in vals:
                raise KeyError(f"observation term {name!r} has no builder here; see deploy.yaml")
            out.append(vals[name] * sc)
        return np.concatenate(out)[None].astype(np.float32)

    def step(self, cmd, gyro, gravity, q, dq) -> np.ndarray:
        """One 50 Hz step -> 16 joint targets (legs: positions, wheels: velocities), in action_joint_order."""
        if self.n < self.stand_steps:
            cmd = (0.0, 0.0, 0.0)
        self.n += 1
        obs = self._frame(cmd, gyro, gravity, q, dq)
        with torch.inference_mode():
            a = self.policy(torch.from_numpy(obs)).numpy()[0]
        a = np.clip(a, -self.raw_clip, self.raw_clip).astype(np.float32)
        self.last_action = a
        tgt = np.where(self.is_wheel, self.scale * a, self.default + self.scale * a)
        return np.clip(tgt, self.lo, self.hi)
