"""Left-right mirror data augmentation for rsl_rl's ``symmetry_cfg`` (PB 6.5 item 5).

Each PPO batch is doubled with its left-right mirror image (Mittal et al., arXiv
2403.04359; Su et al., arXiv 2403.17320). Started from scratch this is safe; added to
an already lopsided policy (run on ``main``) it collapsed with 84 % falls, because
rsl_rl reuses each sample's old log-probability for its mirrored copy.

Mirror plane: the base x-z plane. The actor input is TERM-MAJOR over the history
(each term holds its own frames contiguously, oldest first), with one 60-d frame of
command 3, gyro 3, gravity 3, joint pos 16, joint vel 16, last action 16, pose command
3. Joints are interleaved per leg FL, FR, RL, RR x (hip, thigh, calf, wheel).

In ``dhav1w.xml`` all four legs share one joint class per joint (hip abduction axis
x, thigh / calf / wheel axis y, symmetric ranges, no rotated bodies), so mirroring
swaps the left and right legs, flips the sign of hip abduction and keeps thigh,
calf and wheel as they are.

The critic group is duplicated unchanged: a mirrored state has the same value, and
rsl_rl repeats returns and advantages for the mirrored half.
"""

from __future__ import annotations

import torch

TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
FRAME = sum(TERM_WIDTHS)  # 60

JOINT_PERM = (4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11)
JOINT_SIGN = tuple(-1.0 if i % 4 == 0 else 1.0 for i in range(16))

_TERM_MAPS = (
    ((0, 1, 2), (1.0, -1.0, -1.0)),  # command: vx, -vy, -wz
    ((0, 1, 2), (-1.0, 1.0, -1.0)),  # angular velocity (pseudovector): -wx, wy, -wz
    ((0, 1, 2), (1.0, -1.0, 1.0)),  # projected gravity: gx, -gy, gz
    (JOINT_PERM, JOINT_SIGN),  # joint position (relative to the symmetric default)
    (JOINT_PERM, JOINT_SIGN),  # joint velocity
    (JOINT_PERM, JOINT_SIGN),  # last action
    ((0, 1, 2), (1.0, 1.0, -1.0)),  # pose command: height, pitch, -roll
)

_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def actor_mirror_index(history: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """``(index, sign)`` so that ``mirrored = obs[..., index] * sign``."""
    key = (history, str(device))
    if key not in _CACHE:
        idx, sgn, off = [], [], 0
        for width, (perm, sign) in zip(TERM_WIDTHS, _TERM_MAPS):
            for f in range(history):
                base = off + f * width
                idx.extend(base + p for p in perm)
                sgn.extend(sign)
            off += width * history
        _CACHE[key] = (
            torch.tensor(idx, dtype=torch.long, device=device),
            torch.tensor(sgn, dtype=torch.float32, device=device),
        )
    return _CACHE[key]


def mirror_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    if obs.shape[-1] % FRAME:
        raise ValueError(f"actor obs width {obs.shape[-1]} is not a multiple of {FRAME}")
    idx, sgn = actor_mirror_index(obs.shape[-1] // FRAME, obs.device)
    return obs[..., idx] * sgn.to(obs.dtype)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    perm = torch.tensor(JOINT_PERM, dtype=torch.long, device=actions.device)
    sign = torch.tensor(JOINT_SIGN, dtype=actions.dtype, device=actions.device)
    return actions[..., perm] * sign


def lr_mirror_augmentation(env=None, obs=None, actions=None):
    """rsl_rl data-augmentation function: returns ``[original; mirror]`` along the batch."""
    del env
    obs_out = act_out = None
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = mirror_actor_obs(obs["actor"])
        obs_out = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        act_out = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_out, act_out
