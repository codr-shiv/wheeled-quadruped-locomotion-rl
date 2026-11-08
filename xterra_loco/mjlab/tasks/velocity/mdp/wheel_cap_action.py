"""Training-only wheel-speed cap for the stride-roll ladder.

A subclass of mjlab's ``JointVelocityAction`` that, after xTerra's own scale and +-45 rad/s
clip, also clips the wheel velocity TARGET to ``+-omega_cap``. xTerra's wheel loop and DC-motor
model are untouched, so with the target clipped the wheel cannot be driven past the cap: every
ladder step is a scaled copy of the 3.44 m/s rolling ceiling, and any speed above
``omega_cap * r`` needs leg strokes.

The cap is read every step from ``env._xt_speed_stride["wheel_cap"]`` (set by the ladder
curriculum; ``None`` = no override). The config's ``clip`` stays +-45, and the class name
contains "Velocity", so ``deploy.yaml`` describes the real, uncapped wheel action.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions.actions import JointVelocityAction, JointVelocityActionCfg


class WheelCapVelocityAction(JointVelocityAction):
    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        st = getattr(self._env, "_xt_speed_stride", None)
        cap = st.get("wheel_cap", self.cfg.initial_cap) if st else self.cfg.initial_cap
        if cap is not None:
            self._processed_actions = torch.clamp(self._processed_actions, -float(cap), float(cap))


@dataclass(kw_only=True)
class WheelCapVelocityActionCfg(JointVelocityActionCfg):
    initial_cap: float | None = None
    """Cap used before the ladder curriculum has written its state (None = no cap)."""

    def build(self, env) -> WheelCapVelocityAction:
        return WheelCapVelocityAction(self, env)
