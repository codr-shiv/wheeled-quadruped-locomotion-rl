"""Left-right mirror of the actor observation and action, for a mirror LOSS (run 15).

Maps follow the deploy contract: 360-d term-major actor window, 16-d interleaved
action. Mirroring swaps left and right legs; hip abduction (axis x) flips sign,
thigh, calf and wheel (axis y) keep theirs.

Used through rsl_rl's Symmetry extension with ``use_mirror_loss`` only. Data
augmentation is off on purpose: it reuses each sample's old log-prob for its
mirrored copy, which assumes a near-symmetric policy, and it collapsed a
warm-started run on main (R1, 84 % falls).
"""

from __future__ import annotations

import torch

TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
JOINT_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
JOINT_SIGN = tuple(-1.0 if i % 4 == 0 else 1.0 for i in range(16))
TERM_MAPS = (
    ((0, 1, 2), (1.0, -1.0, -1.0)),  # command: vx, -vy, -wz
    ((0, 1, 2), (-1.0, 1.0, -1.0)),  # angular velocity (pseudovector)
    ((0, 1, 2), (1.0, -1.0, 1.0)),  # projected gravity
    (JOINT_PERM, JOINT_SIGN),  # joint_pos
    (JOINT_PERM, JOINT_SIGN),  # joint_vel
    (JOINT_PERM, JOINT_SIGN),  # last action
    ((0, 1, 2), (1.0, 1.0, -1.0)),  # pose command: height, pitch, -roll
)
_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def actor_mirror_index(history: int, device: torch.device | str = "cpu"):
    key = (history, str(device))
    if key not in _CACHE:
        idx, sgn, off = [], [], 0
        for width, (perm, sign) in zip(TERM_WIDTHS, TERM_MAPS):
            for f in range(history):
                base = off + f * width
                idx.extend(base + p for p in perm)
                sgn.extend(sign)
            off += width * history
        _CACHE[key] = (torch.tensor(idx, dtype=torch.long, device=device),
                       torch.tensor(sgn, dtype=torch.float32, device=device))
    return _CACHE[key]


def mirror_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    frame = sum(TERM_WIDTHS)
    if obs.shape[-1] % frame:
        raise ValueError(f"actor obs width {obs.shape[-1]} is not a multiple of {frame}")
    idx, sgn = actor_mirror_index(obs.shape[-1] // frame, obs.device)
    return obs[..., idx] * sgn.to(obs.dtype)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(JOINT_PERM, dtype=torch.long, device=actions.device)
    sign = torch.tensor(JOINT_SIGN, dtype=actions.dtype, device=actions.device)
    return actions[..., perm] * sign


def lr_mirror(env=None, obs=None, actions=None):
    """rsl_rl Symmetry function: returns ``[original; mirrored]``. Critic obs are repeated."""
    del env
    obs_out = act_out = None
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = mirror_actor_obs(obs["actor"])
        obs_out = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        act_out = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_out, act_out
