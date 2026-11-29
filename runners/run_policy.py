"""50 Hz inference loop for final.pt on the robot side (no simulator code).

The observation builder follows deploy.yaml exactly (the organisers' contract, also used by
scripts/sim2sim_mujoco_dhav1w.py): each 60-d frame is the concatenation, in deploy.yaml order, of
``velocity_commands`` (3), ``base_ang_vel`` (3, x 0.25), ``projected_gravity`` (3), ``joint_pos_rel`` (16, relative
to default, wheels zeroed), ``joint_vel_rel`` (16, x 0.05), ``last_action`` (16, the previous raw action) and
``pose_commands`` (3, the nominal pose = 0); the 6 frames are stacked TERM-major, oldest first, the first frame
backfilled. Actions: leg target = default_pos + scale x action (position), wheel target = scale x action (velocity,
clipped to deploy.yaml's wheel clip).

    from runners.run_policy import PolicyRunner
    r = PolicyRunner("final.pt", "deploy.yaml")
    targets = r.step(cmd=(vx, vy, wz), gyro=..., gravity=..., q=..., dq=...)   # every 20 ms
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from runners.policy import ACTION_DIM, HISTORY, load_policy


class PolicyRunner:
    def __init__(self, policy_path: str | Path = "final.pt", deploy_yaml: str | Path = "deploy.yaml"):
        self.policy = load_policy(policy_path)
        self.dep = yaml.safe_load(open(deploy_yaml))
        assert self.dep.get("history_layout") == "term_major_oldest_first", self.dep.get("history_layout")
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
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.hist: dict[str, deque] = {}
        self.history = int(self.dep.get("history_size", HISTORY))
        # Stateful policies (LSTM, docs/LSTM_HEADING_HOLD.md): memory persists across steps; reset ONCE per run.
        self.stateful = bool(self.dep.get("stateful", False)) or hasattr(self.policy, "reset_state")
        self.reset()

    def reset(self) -> None:
        """Call once when the robot starts (never between control steps)."""
        self.last_action[:] = 0.0
        self.hist.clear()
        if getattr(self, "stateful", False):
            self.policy.reset_state(1)

    def _frame_terms(self, cmd, gyro, gravity, q, dq) -> dict[str, np.ndarray]:
        jp = np.asarray(q, np.float32) - self.default
        jp[self.is_wheel] = 0.0
        vals = {"velocity_commands": np.asarray(cmd, np.float32), "base_ang_vel": np.asarray(gyro, np.float32),
                "projected_gravity": np.asarray(gravity, np.float32), "joint_pos_rel": jp,
                "joint_vel_rel": np.asarray(dq, np.float32), "last_action": self.last_action.copy(),
                "pose_commands": np.zeros(3, np.float32)}
        out = {}
        for name, sc in self.terms:
            if name not in vals:
                raise KeyError(f"observation term {name!r} has no builder here; see deploy.yaml")
            out[name] = vals[name] * sc
        return out

    def step(self, cmd, gyro, gravity, q, dq) -> np.ndarray:
        """One 50 Hz step -> 16 joint targets (legs: positions, wheels: velocities), in action_joint_order."""
        frame = self._frame_terms(cmd, gyro, gravity, q, dq)
        for name, v in frame.items():
            h = self.hist.setdefault(name, deque([v] * self.history, maxlen=self.history))   # backfill on the first step
            h.append(v)
        obs = np.concatenate([np.concatenate(list(self.hist[n])) for n, _ in self.terms])[None].astype(np.float32)
        with torch.inference_mode():
            a = self.policy(torch.from_numpy(obs)).numpy()[0]
        a = np.clip(a, -self.raw_clip, self.raw_clip).astype(np.float32)
        self.last_action = a
        tgt = np.where(self.is_wheel, self.scale * a, self.default + self.scale * a)
        return np.clip(tgt, self.lo, self.hi)
