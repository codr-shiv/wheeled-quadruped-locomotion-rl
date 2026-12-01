"""Left/right (sagittal-plane) mirror maps for the DHAV-1W deploy contract.

For rsl_rl's ``Symmetry`` extension (Mittal et al., "Symmetry Considerations
for Learning Task Symmetric Robot Policies", ICRA 2024, arXiv 2403.04359).

Mirroring reflects the world in the robot's x-z plane (y -> -y):
  * velocity command (vx, vy, wz)        -> (vx, -vy, -wz)
  * base angular velocity (wx, wy, wz)   -> (-wx, wy, -wz)
  * projected gravity (gx, gy, gz)       -> (gx, -gy, gz)
  * pose command (height, pitch, roll)   -> (height, pitch, -roll)
  * joints / actions (16, interleaved per leg FL, FR, RL, RR x hip, thigh, calf,
    wheel): swap FL<->FR and RL<->RR; hip abduction changes sign (every hip
    axis is +x in dhav1w.xml); thigh, calf and wheel keep their sign (every
    one of those axes is +y, which a y-reflection maps onto itself as an axial
    vector).

Verified against MuJoCo by mirroring a physical state: outputs/diag/check_symmetry.py.

The actor observation is TERM-MAJOR with H frames per term, oldest first (each
term's frames contiguous, each frame ``dim`` wide), in the order of
``ACTOR_TERMS``.
"""

from __future__ import annotations

import torch

ACTOR_TERMS = (  # (name, per-frame dim), in env order
    ("command", 3), ("base_ang_vel", 3), ("projected_gravity", 3),
    ("joint_pos", 16), ("joint_vel", 16), ("actions", 16), ("pose_commands", 3),
)
NUM_ONE_STEP = sum(d for _, d in ACTOR_TERMS)  # 60

_LEG_SWAP = (1, 0, 3, 2)  # FL<->FR, RL<->RR


def joint_perm_sign() -> tuple[list[int], list[float]]:
    perm, sign = [], []
    for leg in range(4):
        src = _LEG_SWAP[leg]
        for j in range(4):  # hip, thigh, calf, wheel
            perm.append(src * 4 + j)
            sign.append(-1.0 if j == 0 else 1.0)
    return perm, sign


_TERM_MAPS = {
    "command": ([0, 1, 2], [1.0, -1.0, -1.0]),
    "base_ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
    "projected_gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
    "joint_pos": joint_perm_sign(),
    "joint_vel": joint_perm_sign(),
    "actions": joint_perm_sign(),
    "pose_commands": ([0, 1, 2], [1.0, 1.0, -1.0]),
}


def actor_perm_sign(history: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Index/sign vectors so that ``mirrored = obs[:, perm] * sign`` for the flat actor obs."""
    perm, sign, off = [], [], 0
    for name, d in ACTOR_TERMS:
        p, s = _TERM_MAPS[name]
        for h in range(history):
            base = off + h * d
            perm += [base + i for i in p]
            sign += s
        off += d * history
    return torch.tensor(perm, dtype=torch.long), torch.tensor(sign)


def mirror_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    history = obs.shape[-1] // NUM_ONE_STEP
    assert history * NUM_ONE_STEP == obs.shape[-1], obs.shape
    perm, sign = actor_perm_sign(history)
    return obs[..., perm.to(obs.device)] * sign.to(obs.device, obs.dtype)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    perm, sign = joint_perm_sign()
    p = torch.tensor(perm, device=actions.device)
    s = torch.tensor(sign, device=actions.device, dtype=actions.dtype)
    return actions[..., p] * s


def data_augmentation_func(env=None, obs=None, actions=None):
    """rsl_rl ``Symmetry`` callback: returns ([orig; mirrored] obs, [orig; mirrored] actions).

    Mirrors ``obs["actor"]`` and, when ``obs["critic"]`` has the same width as
    ``obs["actor"]`` (symmetric-critic ablation: 360-d actor obs), mirrors
    ``obs["critic"]`` with the same sagittal-plane map. Legacy privileged critic
    tensors (e.g. 414-d) are duplicated unchanged. Used with
    ``use_data_augmentation=True`` (rl_cfg ``_SYMMETRY_CFG``, every Deploy / E2E
    task): mirrored samples reuse the original advantages (the task is left/right
    symmetric)."""
    del env
    out_obs = out_act = None
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = mirror_actor_obs(obs["actor"])
        if "critic" in obs.keys() and obs["critic"].shape[-1] == obs["actor"].shape[-1]:
            mirrored["critic"] = mirror_actor_obs(obs["critic"])
        out_obs = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        out_act = torch.cat([actions, mirror_actions(actions)], dim=0)
    return out_obs, out_act
