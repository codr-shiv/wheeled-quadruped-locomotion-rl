"""Speed curriculum keyed on terrain difficulty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def speed_from_terrain_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
) -> dict[str, torch.Tensor]:
    """Raise the forward speed ceiling as the fleet earns harder terrain.

    One ceiling for the whole fleet, linear in the mean terrain level:
    ``cap = x_min + (x_max - x_min) * mean_level / (max_level - 1)``. Terrain
    levels are promoted per environment by the ``terrain_levels`` curriculum,
    so this ties "how fast may I be asked to go" to "how rough a surface the
    fleet has shown it can cross".
    """
    del env_ids  # fleet-wide

    terrain = env.scene.terrain
    assert terrain is not None
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    levels = terrain.terrain_levels.float()
    span = max(int(terrain.max_terrain_level) - 1, 1)
    frac = (levels.mean() / span).clamp(0.0, 1.0)
    cap = x_min + (x_max - x_min) * float(frac)

    command_term.cfg.ranges.lin_vel_x = (-cap, cap)

    return {
        "speed_cap_x": torch.tensor(cap),
        "terrain_level_mean": levels.mean(),
    }


def atros_terrain_levels_vel(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    asset_cfg: object | None = None,
) -> dict[str, torch.Tensor]:
    """Curriculum function for ATRos: adapt promotion distance to commanded velocity.

    In standard ``terrain_levels_vel``, promotion is hardcoded to
    ``distance > tile_size[0] / 2`` (12.0 m for 24 m tiles), which is mathematically
    unreachable at the starting speed cap of 0.5 m/s (7.0 m max displacement in 14 s).

    This function sets the promotion bar adaptively to 65% of required distance
    (capped at tile half-width), making level promotion reachable at 0.5 m/s
    while enforcing the full tile traversal at high speed.
    """
    from mjlab.scene import SceneEntityCfg

    if asset_cfg is None:
        asset_cfg = SceneEntityCfg("robot")

    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    assert terrain is not None
    terrain_generator = terrain.cfg.terrain_generator
    assert terrain_generator is not None

    command = env.command_manager.get_command(command_name)
    assert command is not None

    distance = torch.norm(
        asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
        dim=1,
    )

    cmd_speed = torch.norm(command[env_ids, :2], dim=1)
    req_dist = cmd_speed * env.max_episode_length_s

    tile_half = terrain_generator.size[0] / 2.0
    promotion_bar = torch.clamp(req_dist * 0.65, min=2.5, max=tile_half)

    move_up = distance > promotion_bar
    move_down = (distance < req_dist * 0.5) * (~move_up)

    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)

    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    result: dict[str, torch.Tensor] = {
        "mean": torch.mean(levels),
        "max": torch.max(levels),
    }

    sub_terrain_names = list(terrain_generator.sub_terrains.keys())
    terrain_origins = terrain.terrain_origins
    if terrain_origins is not None and terrain_origins.shape[1] == len(sub_terrain_names):
        types = terrain.terrain_types
        for i, name in enumerate(sub_terrain_names):
            mask = types == i
            if mask.any():
                result[name] = torch.mean(levels[mask])

    return result


def _bar_at(cap: float, low_bar: float, high_bar: float | None, high_from: float) -> float:
    """The error bar in force at ``cap``: ``high_bar`` on high rungs when set."""
    return high_bar if (high_bar is not None and cap >= high_from) else low_bar


def tracking_gated_speed_levels(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    speed_ladder: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0),
    rel_err_threshold: float = 0.25,
    survival_rate_threshold: float = 0.90,
    min_samples: int = 16,
    ema_alpha: float = 0.1,
    promote_consecutive: int = 2,
    demote_consecutive: int = 4,
    demote_rel_err: float = 0.40,
    demote_survival_rate: float = 0.70,
    cooldown_steps: int = 100,
    rel_err_threshold_high: float | None = None,
    demote_rel_err_high: float | None = None,
    high_rung_from: float = 4.0,
    floor_cap: float | None = None,
    start_cap: float | None = None,
    survival_from_certifying: bool = False,
    min_survival_events: int = 30,
) -> dict[str, torch.Tensor]:
    """Tracking-gated forward speed curriculum independent of terrain difficulty.

    B0 options (default off, so existing tasks are unchanged):

    * ``floor_cap``: never demote below this rung. R1b's ladder fell from 6.0 to
      0.5 four times although rolling at 3 m/s was already solved; a floor keeps
      the solved band out of the demotion path.
    * ``start_cap``: initial rung = the first ladder value >= this, so a warm
      start (G2 from B1) does not re-climb what its donor already holds.
    * ``survival_from_certifying``: the survival EMA counts only at-cap-lane
      robots on flat tiles (``command_term.is_atcap_env & on_flat``), i.e. the
      robots the error gate certifies, not the whole fleet (rough-tile or
      standing robots). Their time-outs are COUNTED over each evaluation window
      (>= ``min_survival_events`` resets) and the window ratio enters the EMA
      once per cycle with weight 0.5, instead of a per-step EMA over ~1 event.

    ``rel_err_threshold_high`` / ``demote_rel_err_high`` (default None = off)
    replace the promote / demote error bars while the cap is at or above
    ``high_rung_from``. Above the wheels' rolling limit a rolling policy's
    relative error grows with the cap (3.4 m/s at a 5 m/s rung is 0.32), so the
    low-rung bar would pin the ladder before the fleet ever trains at the
    speeds that need leg propulsion.

    Progresses through `speed_ladder` when the fleet demonstrates tracking competence
    and stability at the current speed cap:
    1. High-band EMA relative tracking error <= `rel_err_threshold` (default 0.25).
    2. Fleet episode survival rate EMA >= `survival_rate_threshold` (default 0.90).
    3. Hysteresis: requires `promote_consecutive` check cycles.
    4. Demotion: if persistent tracking failure (error >= `demote_rel_err`) or fall rate
       (survival <= `demote_survival_rate`) persists for `demote_consecutive` cycles.
    5. Persistence: state attributes on `env.unwrapped` match `_CURRICULUM_PREFIXES`
       ('_xt_speed*'), ensuring automated serialization into `ckpt['xt_curriculum']`.
    """
    uenv = env.unwrapped
    if not hasattr(uenv, "_xt_speed_level_idx"):
        start_idx = 0
        if start_cap is not None:
            start_idx = next((i for i, v in enumerate(speed_ladder) if v >= start_cap - 1e-9),
                             len(speed_ladder) - 1)
        uenv._xt_speed_level_idx = start_idx
    floor_idx = 0
    if floor_cap is not None:
        floor_idx = next((i for i, v in enumerate(speed_ladder) if v >= floor_cap - 1e-9), 0)
    if not hasattr(uenv, "_xt_speed_max_x"):
        uenv._xt_speed_max_x = float(speed_ladder[uenv._xt_speed_level_idx])
    if not hasattr(uenv, "_xt_speed_relerr_ema_x"):
        uenv._xt_speed_relerr_ema_x = None
    if not hasattr(uenv, "_xt_speed_surv_ema"):
        uenv._xt_speed_surv_ema = None
    if not hasattr(uenv, "_xt_speed_promote_counter"):
        uenv._xt_speed_promote_counter = 0
    if not hasattr(uenv, "_xt_speed_demote_counter"):
        uenv._xt_speed_demote_counter = 0
    if not hasattr(uenv, "_xt_speed_last_adjust"):
        uenv._xt_speed_last_adjust = 0
    if not hasattr(uenv, "_xt_speed_accum_samples"):
        uenv._xt_speed_accum_samples = 0

    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    num_valid = 0
    batch_rel_err = None
    batch_survived = None
    if env_ids is not None and isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
        band_x_err = command_term.metrics.get("band_x_err")
        band_x_mag = command_term.metrics.get("band_x_mag")
        band_x_cnt = command_term.metrics.get("band_x_cnt")

        if band_x_err is not None and band_x_mag is not None and band_x_cnt is not None:
            err_sub = band_x_err[env_ids]
            mag_sub = band_x_mag[env_ids]
            cnt_sub = band_x_cnt[env_ids]
            # A robot whose state blew up for a step carries a NaN accumulator; one
            # NaN would make the EMA NaN forever and freeze the ladder silently.
            valid = (cnt_sub > 0) & torch.isfinite(err_sub) & torch.isfinite(mag_sub)
            num_valid = int(valid.sum().item())

            if num_valid > 0:
                batch_err = float(err_sub[valid].sum().item())
                batch_mag = float(mag_sub[valid].sum().item())
                batch_rel_err = batch_err / max(batch_mag, 1e-6)
                if uenv._xt_speed_relerr_ema_x is None:
                    uenv._xt_speed_relerr_ema_x = batch_rel_err
                else:
                    uenv._xt_speed_relerr_ema_x = (
                        (1.0 - ema_alpha) * uenv._xt_speed_relerr_ema_x + ema_alpha * batch_rel_err
                    )
                uenv._xt_speed_accum_samples += num_valid

        surv_ids = env_ids
        if survival_from_certifying:
            atcap = getattr(command_term, "is_atcap_env", None)
            on_flat = getattr(command_term, "on_flat", None)
            if atcap is not None:
                keep = atcap[env_ids]
                if on_flat is not None:
                    keep = keep & on_flat[env_ids]
                surv_ids = env_ids[keep]
        if (
            survival_from_certifying
            and hasattr(env, "reset_time_outs")
            and env.reset_time_outs is not None
            and surv_ids.numel() > 0
        ):
            # Only ~1 certifying reset per step at 8192 envs: a per-step EMA of
            # binary outcomes would carry +-0.09 noise at the 0.90 bar. Count
            # over the whole evaluation window instead; the cycle below turns
            # the window into one survival estimate (~300+ events).
            uenv._xt_speed_surv_num = getattr(uenv, "_xt_speed_surv_num", 0.0) + float(
                env.reset_time_outs[surv_ids].float().sum().item())
            uenv._xt_speed_surv_den = getattr(uenv, "_xt_speed_surv_den", 0.0) + float(surv_ids.numel())
        elif (
            hasattr(env, "reset_time_outs")
            and env.reset_time_outs is not None
            and surv_ids.numel() > 0
        ):
            time_outs = env.reset_time_outs[surv_ids]
            batch_survived = float(time_outs.float().mean().item())
            if uenv._xt_speed_surv_ema is None:
                uenv._xt_speed_surv_ema = batch_survived
            else:
                uenv._xt_speed_surv_ema = (
                    (1.0 - ema_alpha) * uenv._xt_speed_surv_ema + ema_alpha * batch_survived
                )

    step = getattr(env, "common_step_counter", 0)
    cooldown_ok = (step - uenv._xt_speed_last_adjust) >= cooldown_steps
    if survival_from_certifying and cooldown_ok and getattr(uenv, "_xt_speed_surv_den", 0.0) >= min_survival_events:
        window = uenv._xt_speed_surv_num / uenv._xt_speed_surv_den
        uenv._xt_speed_surv_ema = (
            window if uenv._xt_speed_surv_ema is None
            else 0.5 * uenv._xt_speed_surv_ema + 0.5 * window
        )
        uenv._xt_speed_surv_num = 0.0
        uenv._xt_speed_surv_den = 0.0
    samples_ok = uenv._xt_speed_accum_samples >= min_samples

    # An evaluation cycle occurs only when cooldown has elapsed, sufficient high-speed
    # episode samples have accumulated at this level, and fleet EMAs are initialized.
    if (
        cooldown_ok
        and samples_ok
        and uenv._xt_speed_relerr_ema_x is not None
        and uenv._xt_speed_surv_ema is not None
    ):
        cap_now = uenv._xt_speed_max_x
        promote_bar = _bar_at(cap_now, rel_err_threshold, rel_err_threshold_high, high_rung_from)
        demote_bar = _bar_at(cap_now, demote_rel_err, demote_rel_err_high, high_rung_from)
        ema_err_ok = uenv._xt_speed_relerr_ema_x <= promote_bar
        ema_surv_ok = uenv._xt_speed_surv_ema >= survival_rate_threshold
        ema_err_fail = uenv._xt_speed_relerr_ema_x >= demote_bar
        ema_surv_fail = uenv._xt_speed_surv_ema <= demote_survival_rate

        # Reset sample accumulator for the cycle so consecutive cycles require newly accumulated evidence
        uenv._xt_speed_accum_samples = 0

        # Promotion requires sustained fleet-level tracking competence and high survival
        if ema_err_ok and ema_surv_ok:
            uenv._xt_speed_promote_counter += 1
            uenv._xt_speed_demote_counter = 0
            if (
                uenv._xt_speed_promote_counter >= promote_consecutive
                and uenv._xt_speed_level_idx < len(speed_ladder) - 1
            ):
                uenv._xt_speed_level_idx += 1
                uenv._xt_speed_max_x = float(speed_ladder[uenv._xt_speed_level_idx])
                uenv._xt_speed_promote_counter = 0
                uenv._xt_speed_demote_counter = 0
                uenv._xt_speed_accum_samples = 0
                uenv._xt_speed_last_adjust = step
                uenv._xt_speed_relerr_ema_x = max(
                    uenv._xt_speed_relerr_ema_x,
                    _bar_at(uenv._xt_speed_max_x, rel_err_threshold,
                            rel_err_threshold_high, high_rung_from) * 1.1,
                )
        # Demotion triggers on persistent severe failure across demote_consecutive cycles
        elif ema_err_fail or ema_surv_fail:
            uenv._xt_speed_demote_counter += 1
            uenv._xt_speed_promote_counter = 0
            if (
                uenv._xt_speed_demote_counter >= demote_consecutive
                and uenv._xt_speed_level_idx > floor_idx
            ):
                uenv._xt_speed_level_idx -= 1
                uenv._xt_speed_max_x = float(speed_ladder[uenv._xt_speed_level_idx])
                uenv._xt_speed_demote_counter = 0
                uenv._xt_speed_promote_counter = 0
                uenv._xt_speed_accum_samples = 0
                uenv._xt_speed_last_adjust = step
                # Reset EMA to mid-level so it doesn't immediately re-demote
                uenv._xt_speed_relerr_ema_x = (
                    _bar_at(uenv._xt_speed_max_x, rel_err_threshold,
                            rel_err_threshold_high, high_rung_from)
                    + _bar_at(uenv._xt_speed_max_x, demote_rel_err,
                              demote_rel_err_high, high_rung_from)
                ) / 2.0
        else:
            # Fleet metrics are in normal operating band; reset counters
            uenv._xt_speed_promote_counter = 0
            uenv._xt_speed_demote_counter = 0

    cap = uenv._xt_speed_max_x
    command_term.cfg.ranges.lin_vel_x = (-min(cap, 0.5), cap)

    relerr_val = float(uenv._xt_speed_relerr_ema_x) if uenv._xt_speed_relerr_ema_x is not None else 1.0
    surv_val = float(uenv._xt_speed_surv_ema) if uenv._xt_speed_surv_ema is not None else 1.0

    fwd_vel_val = torch.tensor(0.0)
    wheel_vel_val = torch.tensor(0.0)
    torque_sat_val = torch.tensor(0.0)
    if hasattr(env, "scene") and env.scene is not None:
        try:
            asset = env.scene["robot"]
            if hasattr(asset, "data"):
                if hasattr(asset.data, "root_link_lin_vel_b"):
                    fwd_vel_val = torch.mean(asset.data.root_link_lin_vel_b[:, 0]).detach().cpu()
                if hasattr(asset.data, "joint_vel"):
                    wheel_indices = [3, 7, 11, 15]
                    wheel_vel_val = torch.mean(torch.abs(asset.data.joint_vel[:, wheel_indices])).detach().cpu()
                if hasattr(asset.data, "qfrc_actuator"):
                    limits = torch.tensor(
                        [35.0, 45.0, 80.0, 14.0, 35.0, 45.0, 80.0, 14.0,
                         35.0, 45.0, 80.0, 14.0, 35.0, 45.0, 80.0, 14.0],
                        device=asset.data.qfrc_actuator.device,
                    )
                    torque_sat_val = torch.mean((torch.abs(asset.data.qfrc_actuator) >= 0.95 * limits).float()).detach().cpu()
        except Exception:
            pass

    return {
        "speed_cap_x": torch.tensor(cap),
        "level_idx": torch.tensor(float(uenv._xt_speed_level_idx)),
        "relerr_ema_x": torch.tensor(relerr_val),
        "surv_ema": torch.tensor(surv_val),
        "promote_counter": torch.tensor(float(uenv._xt_speed_promote_counter)),
        "demote_counter": torch.tensor(float(uenv._xt_speed_demote_counter)),
        "accum_samples": torch.tensor(float(uenv._xt_speed_accum_samples)),
        "fwd_vel_mean": fwd_vel_val,
        "wheel_vel_mean": wheel_vel_val,
        "torque_sat_ratio": torque_sat_val,
    }

