"""Custom observation functions for xTerra velocity tracking.

These supplement MJLab's built-in observations with xTerra-specific terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class ElevatedPatternCfg:
    """Wrap any ray pattern, lifting the ray ORIGINS by ``origin_height`` [m].

    mjlab ray origins sit at the physical frame position (a foot site is
    ~2.5 cm above ground), so any terrain cell rising above the frame — a stair
    riser ahead, an uphill slope cell — starts its ray INSIDE the terrain
    volume: heightfield tiles then report their base prism (metres-wrong
    ground) and box tiles hit backfaces (clearance censored to 0).
    ``TerrainHeightSensor`` computes ``heights = frame_z - hit_z`` from the
    FRAME position, not the ray origin, so elevating the origin fixes hit
    validity without changing the clearance semantics.
    """

    inner: Any
    origin_height: float = 2.0

    def generate_rays(self, mj_model: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, directions = self.inner.generate_rays(mj_model, device)
        offsets = offsets.clone()
        offsets[:, 2] += self.origin_height
        return offsets, directions


def joint_pos_rel_without_wheel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    wheel_joint_names: tuple[str, ...] = (".*_wheel_joint",),
    biased: bool = False,
) -> torch.Tensor:
    """``joint_pos_rel`` over ``asset_cfg`` with the wheel columns zeroed.

    A spinning wheel's absolute angle is unbounded and meaningless, so its
    columns are zeroed; the full 16-slot interleaved layout is kept (same order
    as ``joint_vel`` and ``actions``). Deploy contract: the controller feeds
    literal zeros in the wheel slots via ``zero_dof_pos``.

    NOTE: the observation manager applies term noise AFTER this function, so
    under corrupted training the wheel columns carry noise around zero rather
    than exact zeros — the policy is trained robust to that gap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    jnt_ids = asset_cfg.joint_ids
    # biased: encoder-calibration DR — actor reads joint_pos_biased, critic
    # the true positions.
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    jp = joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]

    cols = getattr(env, "_xt_wheel_zero_cols", None)
    if cols is None:
        # Resolve which columns of the sliced obs are wheel joints, once.
        if isinstance(jnt_ids, slice):
            sel_names = list(asset.joint_names)
        else:
            sel_names = [asset.joint_names[i] for i in jnt_ids]
        import re

        patterns = [re.compile(p) for p in wheel_joint_names]
        cols = [
            i
            for i, n in enumerate(sel_names)
            if any(p.fullmatch(n) for p in patterns)
        ]
        assert cols, f"no wheel joints matched {wheel_joint_names} in {sel_names}"
        env._xt_wheel_zero_cols = cols

    jp = jp.clone()
    jp[:, cols] = 0.0
    return jp


def foot_terrain_height_history(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str = "foot_terrain_patch",
    history_len: int = 4,
    stride: int = 4,
) -> torch.Tensor:
    """Privileged terrain memory for the critic (the last 144 critic dims).

    Per step, ``sensor_name`` (a ``TerrainHeightSensor`` with
    ``reduction="none"``, one frame per foot site FL/FR/RL/RR, a patch
    ``GridPatternCfg`` and ``ray_alignment="yaw"``) yields per-ray clearances
    ``[B, F, P]``. Ground height is ``site_z − clearance``, and the whole patch
    is expressed relative to the mean of the four under-foot (centre-cell)
    heights — offset-invariant (3×3 grid ⇒ ``4·9 = 36`` dims per frame).

    Sensor requirements:

    * pattern MUST be wrapped in ``ElevatedPatternCfg`` (the task uses
      ``ElevatedPatternCfg(GridPatternCfg(...))``): the elevated origin keeps
      rays outside terrain rising above the foot (else those cells read the
      heightfield base prism or a censored backface, metres wrong).
    * MUST restrict raycasting to the terrain (``include_geom_groups=(0,)``):
      elevated origins put the whole robot under the rays, and the default
      group set includes opaque group-2 visual meshes whose trunk/thigh hits
      fake +0.3..0.7 m walls in the target.

    Ray misses are detected from the raw ``distances`` (< 0 = no hit, covering
    both the partial-miss ``max_distance`` sentinel and the all-miss
    ``frame_z`` fallback) and repaired to ground = the foot's own z.

    Known deviation: patch yaw comes from each foot SITE, not the base. Hip
    roll composed with leg pitch tilts the projected site x-axis ~±3.7° at the
    nominal pose, i.e. ≤ ~0.01 m cell-offset error at the 0.14 m corner-cell
    radius — well under the 0.10 m cell pitch.

    A ring buffer keeps the last ``(history_len−1)·stride + 1`` descriptors;
    the obs stacks ``[d_t, d_{t−stride}, …]`` newest-first
    (``history_len · F · P`` dims — 144 with the defaults). The ring advances
    once per control step (guarded by ``common_step_counter``); freshly-reset
    envs have every slot filled with the current descriptor, so a teleport
    never injects a phantom past.

    **Contract:** this term must be the LAST critic obs term and the
    estimator's ``terrain_target_dim`` must equal its width — the terrain head
    slices its target from the tail of the critic obs.
    """
    sensor = env.scene[sensor_name]
    heights = sensor.data.heights  # [B, F, P] clearance = frame_z - hit_z
    asset: Entity = env.scene[asset_cfg.name]
    site_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, F]
    ground = site_z.unsqueeze(-1) - heights  # [B, F, P] absolute ground z
    # Repair ray misses to ground = the foot's own z. Detect them from the RAW
    # distances (< 0 = no hit), never from the substituted clearance values,
    # which differ by miss mode (partial miss -> max_distance sentinel, a fake
    # 10 m hole; all rays of a frame missing -> frame_z, fake ground at z=0).
    miss = (sensor.data.distances < 0).view_as(heights)
    ground = torch.where(miss, site_z.unsqueeze(-1).expand_as(ground), ground)

    num_envs, num_feet, num_pts = ground.shape
    # Centre cell = under-foot height (odd-sized symmetric grid, so the
    # zero-offset ray is at index P//2); patch is relative to the mean of the
    # four under-foot heights.
    centre = ground[:, :, num_pts // 2]  # [B, F]
    mean_ground = centre.mean(dim=1).view(num_envs, 1, 1)
    d = (ground - mean_ground).reshape(num_envs, num_feet * num_pts)  # [B, F·P]

    desc_dim = d.shape[1]
    buf_len = (history_len - 1) * stride + 1
    buf = getattr(env, "_xt_foot_terrain_hist_buf", None)
    step_now = int(env.common_step_counter)
    just_reset = env.episode_length_buf <= 1
    if buf is None or buf.shape[0] != num_envs or buf.shape[1] != buf_len or buf.shape[2] != desc_dim:
        buf = d.unsqueeze(1).expand(num_envs, buf_len, desc_dim).contiguous()
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    elif getattr(env, "_xt_foot_terrain_hist_step", None) != step_now:
        buf = torch.cat([d.unsqueeze(1), buf[:, :-1]], dim=1)
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    else:
        # Repeat compute within the same control step: don't advance the ring,
        # but envs reset since the first compute still purge their history.
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)

    idx = torch.arange(0, history_len * stride, stride, device=env.device)
    return buf[:, idx, :].reshape(num_envs, history_len * desc_dim)


# --------------------------------------------------------------------------- #
# DHAV-Hy observation model (CURRICULUM_PLAN 6.1, 7.1-7.2; guide WP3 steps 8-11).
#
# Actor (noisy, raw units, noise BEFORE scale): every noise term is drawn inside the term function, so
# the mjlab ``noise`` cfg of these terms stays None:
#   base_ang_vel   heading.actor_gyro: true + per-episode bias + per-episode-level noise (the SAME sample
#                  the heading integrator uses; level and bias come from ``gyro_noise_reset`` below)
#   joint_pos      encoder-biased, +-NOISE_JOINT_POS on the 12 leg columns, heading error in the wheel slots
#   joint_vel      +-NOISE_JOINT_VEL on legs, +-NOISE_WHEEL_VEL on wheels
#   projected_gravity  mjlab Unoise +-NOISE_GRAVITY (static level, fine for it)
# Critic and predictor labels: clean, true state.
# --------------------------------------------------------------------------- #
import math  # noqa: E402

WHEEL_SLOTS = (3, 7, 11, 15)
WHEEL_SLOT_SIGN = (1.0, -1.0, 1.0, -1.0)
LEG_SLOTS = tuple(i for i in range(16) if i not in WHEEL_SLOTS)


def _C():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


def _noise_on(env) -> bool:
    return bool(getattr(env.cfg.observations.get("actor"), "enable_corruption", True))


# ---------------------------------------------------------------- gyro noise level and bias (per episode)
def gyro_noise_state(env: ManagerBasedRlEnv) -> dict:
    """{"level": [B] rad/s, "bias": [B,3] rad/s}: per-episode gyro noise level (CP 6.1: NOISE_GYRO in
    90 %, NOISE_GYRO_TAIL in NOISE_GYRO_TAIL_FRAC of episodes) and gyro bias (+-GYRO_BIAS per axis).
    Published as blackboard keys ``gyro_noise_level`` / ``gyro_bias`` (read by ``heading.heading_state``)."""
    st = getattr(env, "_xt_gyro_noise", None)
    if st is None or st["level"].shape[0] != env.num_envs:
        C = _C()
        n, dev = env.num_envs, env.device
        st = {"level": torch.full((n,), C.NOISE_GYRO, device=dev), "bias": torch.zeros(n, 3, device=dev)}
        env._xt_gyro_noise = st
    return st


def gyro_noise_reset(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, enable: bool = True) -> None:
    """Reset event: draw each reset robot's gyro noise level and bias for the episode, then publish."""
    C = _C()
    st = gyro_noise_state(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()
    n = ids.numel()
    if n:
        if enable:
            tail = torch.rand(n, device=env.device) < C.NOISE_GYRO_TAIL_FRAC
            st["level"][ids] = torch.where(tail, C.NOISE_GYRO_TAIL, C.NOISE_GYRO)
            st["bias"][ids] = (torch.rand(n, 3, device=env.device) * 2.0 - 1.0) * C.GYRO_BIAS
        else:
            st["level"][ids] = 0.0
            st["bias"][ids] = 0.0
    publish_gyro_noise(env)


def publish_gyro_noise(env: ManagerBasedRlEnv) -> None:
    from . import xt_state

    st = gyro_noise_state(env)
    xt_state.put(env, "gyro_noise_level", st["level"])
    xt_state.put(env, "gyro_bias", st["bias"])


def _heading_slots(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """[B,4] +k e left / -k e right, from the commands agent's ``heading`` module."""
    publish_gyro_noise(env)
    from . import heading

    return heading.heading_slot_values(env, command_name)


def gyro_obs(env: ManagerBasedRlEnv, sensor_name: str = "robot/imu_ang_vel", command_name: str = "twist",
             noisy: bool = True) -> torch.Tensor:
    """Actor gyro (``noisy``: the heading module's sample, true + bias + noise) or the clean IMU gyro."""
    if not noisy:
        return env.scene[sensor_name].data
    publish_gyro_noise(env)
    from . import heading

    return heading.actor_gyro(env, sensor_name, command_name)


def joint_pos_obs(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, command_name: str = "twist",
                  biased: bool = True, noise: float = 0.0) -> torch.Tensor:
    """16 joint positions relative to the default stance (interleaved order); leg columns encoder-biased
    (``biased``) plus U(-noise, noise) rad; the four wheel slots carry the heading error, exact."""
    jp = joint_pos_rel_without_wheel(env, asset_cfg, biased=biased).clone()
    if noise > 0.0 and _noise_on(env):
        legs = list(LEG_SLOTS)
        jp[:, legs] += (torch.rand(jp.shape[0], len(legs), device=jp.device) * 2.0 - 1.0) * noise
    jp[:, list(WHEEL_SLOTS)] = _heading_slots(env, command_name).to(jp.dtype)
    return jp


def joint_vel_obs(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                  leg_noise: float = 0.0, wheel_noise: float = 0.0) -> torch.Tensor:
    """``joint_vel_rel`` (16, interleaved) with U(-leg_noise, leg_noise) on legs and U(-wheel_noise,
    wheel_noise) on the wheel speeds, raw rad/s (the term's ``scale`` is applied after)."""
    a: Entity = env.scene[asset_cfg.name]
    jv = (a.data.joint_vel[:, asset_cfg.joint_ids] - a.data.default_joint_vel[:, asset_cfg.joint_ids]).clone()
    if (leg_noise > 0.0 or wheel_noise > 0.0) and _noise_on(env):
        amp = torch.full((jv.shape[1],), float(leg_noise), device=jv.device)
        amp[list(WHEEL_SLOTS)] = float(wheel_noise)
        jv += (torch.rand_like(jv) * 2.0 - 1.0) * amp
    return jv


# ---------------------------------------------------------------- critic / predictor (true state)
def payload_system_privileged(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Payload / system descriptor (8), read from the ``payload`` child body (CP 16):
    [payload kg / 20, system mass / 40, trunk-plus-payload COM in the base frame / (0.30, 0.20, 0.25),
    trunk-plus-payload principal moments about that COM (diagonal, kg m^2)]. Same layout and mirror rule
    (COM y flips) as v2's base-body descriptor, which the trunk + payload rigid body replaces."""
    from .domain_randomization import payload_body_id

    a: Entity = env.scene["robot"]
    model = env.sim.model
    base = int(a.indexing.root_body_id)
    pid = payload_body_id(env)
    B = env.num_envs

    def field(name):
        f = getattr(model, name)
        return f.unsqueeze(0).expand(B, *f.shape) if f.dim() == len(getattr(env.sim.mj_model, name).shape) else f

    bm, bi, bp, bI = field("body_mass"), field("body_ipos"), field("body_pos"), field("body_inertia")
    mb, mp = bm[:, base], bm[:, pid]
    cb = bi[:, base]
    cp = bp[:, pid] + bi[:, pid]
    m = (mb + mp).clamp(min=1e-6)
    com = (mb.unsqueeze(-1) * cb + mp.unsqueeze(-1) * cp) / m.unsqueeze(-1)

    def shift(mass, c):   # parallel-axis diagonal terms about the combined COM
        d = c - com
        return mass.unsqueeze(-1) * torch.stack([d[:, 1] ** 2 + d[:, 2] ** 2, d[:, 0] ** 2 + d[:, 2] ** 2,
                                                 d[:, 0] ** 2 + d[:, 1] ** 2], -1)

    inertia = bI[:, base] + bI[:, pid] + shift(mb, cb) + shift(mp, cp)
    system = bm[:, a.indexing.body_ids].sum(dim=1, keepdim=True)
    norm = torch.tensor((0.30, 0.20, 0.25), device=env.device, dtype=torch.float32)
    return torch.cat([(mp / 20.0).unsqueeze(-1), system / 40.0, com / norm, inertia], dim=1)


def est_body_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """True base linear velocity in the base frame (m/s): P1 target."""
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b


def est_wheel_friction(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", geom_names=(".*_wheel_collision",))) -> torch.Tensor:
    """Mean sliding friction of the four wheel geoms (B, 1): P1 target and critic input."""
    a = env.scene[asset_cfg.name]
    ids = a.indexing.geom_ids[asset_cfg.geom_ids]
    fr = env.sim.model.geom_friction
    if fr.ndim == 2:
        return fr[ids, 0].mean().expand(env.num_envs, 1)
    return fr[:, ids, 0].mean(dim=1, keepdim=True)


def cg_label(env: ManagerBasedRlEnv, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """P2 labels (25, true): v_b 3 | per wheel (F_n, F_head, F_side) 12 | contact 4 | mass 1 |
    CG horizontal (base x, y) 2 | CG height 1 | mu 1 | h0 1 (D11: stance CG height with this payload,
    ``cg_state(env)["h0"]``, the rewards agent's). Same order as the P2 outputs."""
    from .cg_state import cg_state

    s = cg_state(env, sensor_name)
    F = torch.stack([s["fn_l"], s["fhead_l"], s["fside_l"]], -1).reshape(-1, 12)
    h0 = s["h0"] if "h0" in s else 2.0 * s["h_min"]
    return torch.cat([s["v_b"], F, s["contact_frac"], s["mass"].unsqueeze(-1), s["cg_proj"][:, :2],
                      s["h"].unsqueeze(-1), s["mu"].unsqueeze(-1), h0.unsqueeze(-1)], dim=-1)


def cg_privileged(env: ManagerBasedRlEnv, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """Critic extras (23, true): CG_b 3 | h 1 | band lo/safe/limit 3 | r_lat, r_lon 2 | LTR 1 |
    F_n 4 | (F_head, F_side) x 4 = 8 | a_c 1."""
    from .cg_state import cg_state

    s = cg_state(env, sensor_name)
    Ft = torch.stack([s["f_head"], s["f_side"]], -1).reshape(-1, 8)
    return torch.cat([s["cg_b"], s["h"].unsqueeze(-1), torch.stack([s["h_lo"], s["h_safe"], s["h_limit"]], -1),
                      torch.stack([s["r_lat"].clamp(max=3.0), s["r_lon"].clamp(max=3.0)], -1),
                      s["ltr"].unsqueeze(-1), s["fn"] / 60.0, Ft / 60.0, s["a_c"].unsqueeze(-1) / 10.0], dim=-1)


def stability_privileged(env: ManagerBasedRlEnv, sensor_name: str = "wheels_ground_contact") -> torch.Tensor:
    """Critic extras (10, true, metres): support margin 1 | h - h_min 1 | knee height above the hip-pitch
    joint (base z) x 4 (FL FR RL RR) | minimum self-collision gap 1 | minimum wheel-pair distance 1 |
    curriculum stage index / 6 1 | CG-to-trunk-centre horizontal distance 1."""
    from . import xt_state
    from .cg_state import cg_state

    C = _C()
    s = cg_state(env, sensor_name)
    try:
        k = C.STAGES.index(xt_state.stage(env))
    except ValueError:
        k = 0
    st = torch.full_like(s["h"], k / float(len(C.STAGES) - 1))
    h_min = s["h_min"] if "h_min" in s else 0.5 * s["h0"]
    gap = s["self_gap"]
    gap = gap.min(-1).values if gap.dim() == 2 else gap
    return torch.cat([s["support"].unsqueeze(-1), (s["h"] - h_min).unsqueeze(-1), s["knee_dz"],
                      gap.clamp(-0.2, 0.5).unsqueeze(-1),
                      s["wheel_pair_d"].min(-1).values.unsqueeze(-1), st.unsqueeze(-1),
                      s["cg_proj"].norm(dim=-1).clamp(max=0.5).unsqueeze(-1)], dim=-1)
