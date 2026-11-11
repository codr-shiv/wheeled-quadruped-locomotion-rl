"""Left/right (sagittal-plane) mirror operator for DHAV-Hy observations and actions.

Used by the MUJICA trainer's mirror loss (Mittal et al., ICRA 2024 style):
``|| pi(mirror(o)) - mirror(pi(o)) ||^2``. A policy that is equivariant under the
sagittal mirror cannot carry a systematic left/right bias, which is the main
source of yaw and lateral DRIFT on a straight-line command: with ``v_y = w_z = 0``
commanded, the mirrored situation is the same situation, so the action must be
its own mirror image.

Geometry (y -> -y reflection; joint axes from ``xmls/dhav1w.xml``):

* linear vectors (velocity command, gravity, base velocity): ``y`` flips.
* angular (pseudo-)vectors (base angular velocity, yaw-rate command): ``x`` and
  ``z`` flip, ``y`` keeps its sign.
* joints: legs swap FL<->FR and RL<->RR. Hip abduction rotates about the body
  ``x`` axis -> its angle, velocity and action flip sign. Thigh, calf and wheel
  all rotate about ``+y`` on BOTH sides -> they keep their sign (a forward-rolling
  left wheel mirrors to a forward-rolling right wheel).
* base-pose command ``(height, pitch, roll)``: roll flips.

The operator is a gather + sign over the flat, term-major, oldest-first history
vector, built once from the env's actor-group term list.
"""

from __future__ import annotations

from typing import Sequence

import torch

LEG_ORDER = ("FL", "FR", "RL", "RR")
_LEG_MIRROR = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
_JOINTS_PER_LEG = ("hip", "thigh", "calf", "wheel")


def joint_mirror(num_joints: int = 16) -> tuple[list[int], list[float]]:
    """(source index, sign) for each slot of a 16-wide interleaved joint vector."""
    if num_joints != 16:
        raise ValueError(f"DHAV-Hy joint vectors are 16 wide, got {num_joints}")
    perm: list[int] = []
    sign: list[float] = []
    for leg in LEG_ORDER:
        src_leg = LEG_ORDER.index(_LEG_MIRROR[leg])
        for j, jn in enumerate(_JOINTS_PER_LEG):
            perm.append(src_leg * 4 + j)
            sign.append(-1.0 if jn == "hip" else 1.0)
    return perm, sign


# Per-term mirror rules for one frame: term name -> (perm, sign) or a callable(width).
_VEC3_LINEAR = ([0, 1, 2], [1.0, -1.0, 1.0])
_VEC3_ANGULAR = ([0, 1, 2], [-1.0, 1.0, -1.0])
_TWIST_CMD = ([0, 1, 2], [1.0, -1.0, -1.0])  # (vx, vy, wz)
_POSE_CMD = ([0, 1, 2], [1.0, 1.0, -1.0])  # (height, pitch, roll)

TERM_RULES: dict[str, tuple[list[int], list[float]]] = {
    "command": _TWIST_CMD,
    "velocity_commands": _TWIST_CMD,
    "base_ang_vel": _VEC3_ANGULAR,
    "projected_gravity": _VEC3_LINEAR,
    "base_lin_vel": _VEC3_LINEAR,
    "joint_pos": joint_mirror(16),
    "joint_vel": joint_mirror(16),
    "actions": joint_mirror(16),
    "last_action": joint_mirror(16),
    "pose_commands": _POSE_CMD,
}


class MirrorOperator:
    """Gather+sign mirror for a flat term-major history vector and for actions."""

    def __init__(
        self,
        term_names: Sequence[str],
        term_dims: Sequence[int],
        history_length: int,
        num_actions: int = 16,
        device: str | torch.device = "cpu",
    ) -> None:
        idx: list[int] = []
        sgn: list[float] = []
        off = 0
        for name, w in zip(term_names, term_dims):
            if name not in TERM_RULES:
                raise KeyError(
                    f"no mirror rule for actor obs term '{name}'. Add one to "
                    "xterra_loco/mjlab/rl/mujica/symmetry.py:TERM_RULES or disable "
                    "the mirror loss."
                )
            perm, sign = TERM_RULES[name]
            if len(perm) != w:
                raise ValueError(f"term '{name}' width {w} != mirror rule width {len(perm)}")
            for h in range(history_length):
                base = off + h * w
                idx.extend(base + p for p in perm)
                sgn.extend(sign)
            off += w * history_length
        self.obs_index = torch.tensor(idx, dtype=torch.long, device=device)
        self.obs_sign = torch.tensor(sgn, dtype=torch.float32, device=device)
        a_perm, a_sign = joint_mirror(num_actions)
        self.act_index = torch.tensor(a_perm, dtype=torch.long, device=device)
        self.act_sign = torch.tensor(a_sign, dtype=torch.float32, device=device)
        self.obs_dim = off

    def to(self, device: str | torch.device) -> "MirrorOperator":
        for k in ("obs_index", "obs_sign", "act_index", "act_sign"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def obs(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(-1, self.obs_index) * self.obs_sign

    def actions(self, a: torch.Tensor) -> torch.Tensor:
        return a.index_select(-1, self.act_index) * self.act_sign
