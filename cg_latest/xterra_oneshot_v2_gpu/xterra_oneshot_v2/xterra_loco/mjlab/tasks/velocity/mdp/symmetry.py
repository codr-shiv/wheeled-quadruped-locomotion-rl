"""Left-right (sagittal-plane) mirror for DHAV-1W, for rsl_rl's Symmetry extension.

Taken from the team's ``kachua`` branch (SprintV3) and extended for Skate10:
the critic's ``payload`` descriptor and the estimator's ``est_target`` group.
The Skate10 heading error rides in the wheel slots of ``joint_pos`` as
(+k e, -k e, +k e, -k e) for (FL, FR, RL, RR); the joint rule below swaps the
legs and keeps the wheel sign, giving (-k e, +k e, ...) = the slots of the
mirrored heading error -e, so no extra rule is needed for it.

Reflection M = diag(1, -1, 1) about the robot's x-z plane. Under M:

* polar vectors (velocity, gravity, force)  v -> ( vx, -vy,  vz)
* axial vectors (angular velocity)          w -> (-wx,  wy, -wz)
* legs swap FL<->FR, RL<->RR. Every joint has the same axis on both sides
  (hip x, thigh/calf/wheel y; checked against dhav1w.xml), so the hip
  (rotation about x) flips sign and thigh / calf / wheel keep theirs. The
  model is mirror-exact (masses, link offsets, inertial frames).

The mirror of every observation group is a fixed permutation + sign per
element, built once from the live observation manager (term order, per-frame
width, history length, ray-pattern offsets) and cached on the env. Applying it
is one gather and one multiply on the GPU. Unknown terms raise, so a new
observation term cannot silently be mirrored wrong.

Approximation: ``foot_contact_forces`` are WORLD-frame; flipping world y is
exact only at zero heading. They feed the critic only.
"""

from __future__ import annotations

import torch

_LEGS = ("FL", "FR", "RL", "RR")
_LEG_SWAP = (1, 0, 3, 2)  # FL<->FR, RL<->RR
_JOINTS_PER_LEG = 4  # hip, thigh, calf, wheel (deploy contract order)


def _joint16() -> tuple[list[int], list[float]]:
    perm, sign = [], []
    for leg in range(4):
        src = _LEG_SWAP[leg]
        for j in range(_JOINTS_PER_LEG):
            perm.append(src * _JOINTS_PER_LEG + j)
            sign.append(-1.0 if j == 0 else 1.0)  # hip abduction flips
    return perm, sign


def _per_foot(width: int, inner_perm=None, inner_sign=None):
    """Swap 4 per-foot blocks of ``width``; optional within-block perm/sign."""
    inner_perm = inner_perm or list(range(width))
    inner_sign = inner_sign or [1.0] * width
    perm, sign = [], []
    for foot in range(4):
        src = _LEG_SWAP[foot]
        perm += [src * width + p for p in inner_perm]
        sign += list(inner_sign)
    return perm, sign


def _mirror_points(offsets: torch.Tensor) -> list[int]:
    """Index of the point at (x, -y) for each ray offset (exact grid match)."""
    o = offsets[:, :2].double().cpu()
    target = o * torch.tensor([1.0, -1.0], dtype=torch.float64)
    d = torch.cdist(target, o)
    perm = d.argmin(dim=1)
    if d.min(dim=1).values.max() > 1e-5:
        raise ValueError("ray pattern is not mirror-symmetric in y")
    return perm.tolist()


def _term_frame(env, name: str, frame_dim: int) -> tuple[list[int], list[float]]:
    """Permutation/sign over ONE frame (history step) of term ``name``."""
    vec = {
        "command": [1.0, -1.0, -1.0],          # (vx, vy, wz)
        "base_ang_vel": [-1.0, 1.0, -1.0],      # axial
        "projected_gravity": [1.0, -1.0, 1.0],  # polar
        "base_lin_vel": [1.0, -1.0, 1.0],
        "pose_commands": [1.0, 1.0, -1.0],      # (height, pitch, roll)
    }
    if name == "friction":
        assert frame_dim == 1, (name, frame_dim)
        return [0], [1.0]
    if name == "payload":
        # payload_system_privileged: [mass, system mass, com x, com y, com z,
        # principal moments x3]; a reflection flips the COM's y only.
        assert frame_dim == 8, (name, frame_dim)
        return list(range(8)), [1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
    if name == "cg_label":
        # cg_terms.cg_label: v_b 3 | (F_n, F_head, F_side) x 4 | contact 4 | mass | cg x, y | h | mu
        assert frame_dim == 24, (name, frame_dim)
        fp, fs = _per_foot(3, [0, 1, 2], [1.0, 1.0, -1.0])
        cp, cs = _per_foot(1)
        perm = [0, 1, 2] + [3 + i for i in fp] + [15 + i for i in cp] + [19, 20, 21, 22, 23]
        sign = [1.0, -1.0, 1.0] + fs + cs + [1.0, 1.0, -1.0, 1.0, 1.0]
        return perm, sign
    if name == "cg_privileged":
        # cg_terms.cg_privileged: cg_b 3 | h | band 3 | r_lat, r_lon | LTR | F_n x4 | (F_head, F_side) x4 | a_c
        assert frame_dim == 23, (name, frame_dim)
        np_, ns = _per_foot(1)
        tp, ts = _per_foot(2, [0, 1], [1.0, -1.0])
        perm = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] + [10 + i for i in np_] + [14 + i for i in tp] + [22]
        sign = [1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0] + ns + ts + [-1.0]
        return perm, sign
    if name == "stability_privileged":
        # observations.stability_privileged: support | h - h_min | knee_dz x4 (legs) | gap | wheel d | stage | cg d
        assert frame_dim == 10, (name, frame_dim)
        kp, ks = _per_foot(1)
        return [0, 1] + [2 + i for i in kp] + [6, 7, 8, 9], [1.0, 1.0] + ks + [1.0, 1.0, 1.0, 1.0]
    if name in vec:
        assert frame_dim == 3, (name, frame_dim)
        return [0, 1, 2], vec[name]
    if name in ("joint_pos", "joint_vel", "actions"):
        assert frame_dim == 16, (name, frame_dim)
        return _joint16()
    if name in ("foot_air_time", "foot_contact"):
        assert frame_dim == 4, (name, frame_dim)
        return _per_foot(1)
    if name == "foot_contact_forces":
        assert frame_dim == 12, (name, frame_dim)
        return _per_foot(3, [0, 1, 2], [1.0, -1.0, 1.0])
    if name == "height_scan":
        perm = _mirror_points(env.scene["terrain_scan"]._local_offsets)
        assert len(perm) == frame_dim, (name, frame_dim)
        return perm, [1.0] * frame_dim
    if name == "foot_terrain_history":
        pts = _mirror_points(env.scene["foot_terrain_patch"]._local_offsets)
        p = len(pts)
        block_perm, block_sign = _per_foot(p, pts)  # one history step: [F, P]
        width = 4 * p
        assert frame_dim % width == 0, (name, frame_dim)
        perm, sign = [], []
        for h in range(frame_dim // width):  # [hist, F, P], newest first
            perm += [h * width + i for i in block_perm]
            sign += block_sign
        return perm, sign
    raise KeyError(f"symmetry: no mirror rule for observation term {name!r}")


def _build_group(env, group: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    om = env.observation_manager
    names = om.active_terms[group]
    dims = om.group_obs_term_dim[group]
    cfgs = om._group_obs_term_cfgs[group]
    perm, sign, offset = [], [], 0
    for name, dim, tc in zip(names, dims, cfgs):
        total = int(torch.tensor(dim).prod())
        hist = max(int(tc.history_length or 0), 1)
        if not getattr(tc, "flatten_history_dim", True) and hist > 1:
            raise NotImplementedError("unflattened history")
        frame = total // hist
        assert frame * hist == total, (name, dim, hist)
        fp, fs = _term_frame(env, name, frame)
        for h in range(hist):  # term-major history: frames contiguous
            base = offset + h * frame
            perm += [base + i for i in fp]
            sign += fs
        offset += total
    return (torch.tensor(perm, dtype=torch.long, device=device),
            torch.tensor(sign, dtype=torch.float32, device=device))


def _tables(env, device):
    base = getattr(env, "unwrapped", env)
    key = (str(device),)
    cache = getattr(base, "_lr_mirror_cache", None)
    if cache is None or cache[0] != key:
        groups = {g: _build_group(base, g, device) for g in base.observation_manager.active_terms}
        p, s = _joint16()
        act = (torch.tensor(p, dtype=torch.long, device=device),
               torch.tensor(s, dtype=torch.float32, device=device))
        cache = (key, groups, act)
        base._lr_mirror_cache = cache
    return cache[1], cache[2]


def mirror_obs_group(env, group: str, x: torch.Tensor) -> torch.Tensor:
    groups, _ = _tables(env, x.device)
    perm, sign = groups[group]
    return x[..., perm] * sign


def mirror_actions(env, a: torch.Tensor) -> torch.Tensor:
    _, (perm, sign) = _tables(env, a.device)
    return a[..., perm] * sign


def lr_mirror_augment(env, obs=None, actions=None):
    """rsl_rl data_augmentation_func: returns [original; mirrored] along batch."""
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone()
        for g in obs.keys():
            if g in ("cgp", "cgp_m", "cgh", "cgh_m"):  # CgPPO caches: the mirrored sample's copy is precomputed
                mirrored[g] = obs[{"cgp": "cgp_m", "cgp_m": "cgp", "cgh": "cgh_m", "cgh_m": "cgh"}[g]]
                continue
            mirrored[g] = mirror_obs_group(env, g, obs[g])
        obs_aug = torch.cat([obs, mirrored], dim=0)
    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, mirror_actions(env, actions)], dim=0)
    return obs_aug, act_aug
