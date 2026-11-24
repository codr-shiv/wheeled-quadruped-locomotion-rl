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
# One-shot CG task (ported from gallop_experiment: observations / finetune10 / #
# cg_terms). Critic and predictor-label terms are privileged; the actor only  #
# gets the gyro and joint_pos variants below (same 60-d frame contract).      #
# --------------------------------------------------------------------------- #
import math  # noqa: E402

WHEEL_SLOTS = (3, 7, 11, 15)
WHEEL_SLOT_SIGN = (1.0, -1.0, 1.0, -1.0)


def payload_system_privileged(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    mass_norm: float = 20.0,
    system_mass_norm: float = 40.0,
    com_norm: tuple[float, float, float] = (0.30, 0.20, 0.25),
    inertia_norm: float = 1.0,
) -> torch.Tensor:
    """Payload / system descriptor (8): [payload mass / 20, system mass / 40, base COM in the base
    frame / (0.30, 0.20, 0.25), base principal moments]. Payload mass = base mass above its
    pristine value (signed). Critic input and P1 predictor target."""
    asset: Entity = env.scene[asset_cfg.name]
    row = getattr(env, "_xt_payload_obs_row", None)
    if row is None:
        name = asset_cfg.body_names[0] if asset_cfg.body_names else "base"
        row = int(asset.indexing.body_ids[list(asset.body_names).index(name)])
        env._xt_payload_obs_row = row
    model = env.sim.model
    default_mass = env.sim.get_default_field("body_mass")
    payload = (model.body_mass[:, row] - default_mass[row])[:, None] / mass_norm
    system_mass = model.body_mass[:, asset.indexing.body_ids].sum(dim=1, keepdim=True) / system_mass_norm
    com = model.body_ipos[:, row, :] / torch.tensor(com_norm, device=env.device, dtype=torch.float32)
    inertia = model.body_inertia[:, row, :] / inertia_norm
    return torch.cat((payload, system_mass, com, inertia), dim=1)


def heading_error_update(yaw_est, ref, wz_gyro, wz_cmd, dt: float, e_max: float):
    """One control step of the heading-error integrator (pure; the deploy wrapper uses the same).
    ``ref`` is pulled back so |ref - yaw_est| never exceeds e_max (anti-windup)."""
    yaw_est = yaw_est + wz_gyro * dt
    ref = ref + wz_cmd * dt
    e = torch.remainder(ref - yaw_est + math.pi, 2.0 * math.pi) - math.pi
    e = torch.clamp(e, -e_max, e_max)
    return yaw_est, yaw_est + e, e


def _hslot_state(env: ManagerBasedRlEnv, command_name: str, gyro_bias: float, e_max: float) -> dict:
    """Per-env gyro bias + heading-error integrator, advanced once per control step."""
    n, dev = env.num_envs, env.device
    st = getattr(env, "_xt_hslot", None)
    if st is None or st["e"].shape[0] != n:
        st = {"bias": (torch.rand(n, 3, device=dev) * 2 - 1) * gyro_bias, "yaw": torch.zeros(n, device=dev),
              "ref": torch.zeros(n, device=dev), "e": torch.zeros(n, device=dev), "step": -1}
        env._xt_hslot = st
    step = int(env.common_step_counter)
    if st["step"] != step:
        wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2] + st["bias"][:, 2]
        wz_cmd = env.command_manager.get_command(command_name)[:, 2]
        st["yaw"], st["ref"], st["e"] = heading_error_update(st["yaw"], st["ref"], wz, wz_cmd, env.step_dt, e_max)
        st["step"] = step
    reset = env.episode_length_buf == 0
    if bool(reset.any()):
        k = int(reset.sum())
        st["bias"][reset] = (torch.rand(k, 3, device=dev) * 2 - 1) * gyro_bias
        st["yaw"][reset] = 0.0
        st["ref"][reset] = 0.0
        st["e"][reset] = 0.0
    return st


def biased_gyro_shared(env: ManagerBasedRlEnv, sensor_name: str, command_name: str = "twist",
                       gyro_bias: float = 0.01, e_max: float = 0.5) -> torch.Tensor:
    """IMU gyro + the per-episode zero-rate bias the heading integrator also sees (actor only)."""
    st = _hslot_state(env, command_name, gyro_bias, e_max)
    return env.scene[sensor_name].data + st["bias"]


def joint_pos_heading_slots(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, command_name: str = "twist",
                            biased: bool = False, k_slot: float = 2.0, gyro_bias: float = 0.01,
                            e_max: float = 0.5) -> torch.Tensor:
    """``joint_pos_rel_without_wheel`` with the heading error in the four (always-zero) wheel slots:
    +k e on the left wheels, -k e on the right. ``final.pt`` computes the same from its inputs."""
    jp = joint_pos_rel_without_wheel(env, asset_cfg, biased=biased).clone()
    st = _hslot_state(env, command_name, gyro_bias, e_max)
    sign = torch.tensor(WHEEL_SLOT_SIGN, device=env.device, dtype=jp.dtype)
    jp[:, list(WHEEL_SLOTS)] = k_slot * st["e"].unsqueeze(1) * sign
    return jp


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
    """P2 labels (24, true): v_b 3 | per wheel (F_n, F_head, F_side) 12 | contact 4 | mass 1 |
    CG horizontal (base x, y) 2 | CG height 1 | mu 1 (same order as the P2 outputs)."""
    from .cg_state import cg_state

    s = cg_state(env, sensor_name)
    F = torch.stack([s["fn_l"], s["fhead_l"], s["fside_l"]], -1).reshape(-1, 12)
    return torch.cat([s["v_b"], F, s["contact_frac"], s["mass"].unsqueeze(-1), s["cg_proj"][:, :2],
                      s["h"].unsqueeze(-1), s["mu"].unsqueeze(-1)], dim=-1)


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
    """Critic extras for the one-shot hard limits (9, true, metres): support margin 1 | h - h_min 1 |
    knee height above the hip-pitch joint (base z) x 4 (FL FR RL RR) | minimum self-collision gap 1 |
    minimum wheel-pair distance 1 | curriculum stage / 5 1 | CG-to-trunk-centre horizontal distance d 1."""
    from .cg_state import cg_state, stage

    s = cg_state(env, sensor_name)
    st = torch.full_like(s["h"], stage(env) / 5.0)
    return torch.cat([s["support"].unsqueeze(-1), (s["h"] - s["h_min"]).unsqueeze(-1), s["knee_dz"],
                      s["self_gap"].min(-1).values.clamp(-0.2, 0.5).unsqueeze(-1),
                      s["wheel_pair_d"].min(-1).values.unsqueeze(-1), st.unsqueeze(-1),
                      s["cg_proj"].norm(dim=-1).clamp(max=0.5).unsqueeze(-1)], dim=-1)
