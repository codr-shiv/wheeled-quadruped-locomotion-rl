"""CG band recalibration (D1, CP 9.1) and the legacy one-shot v2 curriculum terms.

The doomsday curriculum lives in ``curriculum_machine.py``; from this file it uses only
``cg_band_calibration`` / ``cg_band_step`` / ``BandCalibCfg`` (cg_implementation's rules, unchanged) and the
band-table helpers the runner calls on save and resume (``band_table``, ``restore_band_table``).
``speed_from_terrain_level`` and ``one_shot_*`` are v2 code kept only so older configs still import.
"""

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


# =========================================================================== #
# One-shot curriculum (2026-11-23): stages S1-S5 on top of the two-fold       #
# command curriculum, decided by gates on logged metrics, each with an        #
# anti-stall timer, so one launch runs to the end without restarts.           #
# =========================================================================== #
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
from dataclasses import dataclass  # noqa: E402

from . import cg_state as cgs  # noqa: E402
from .twofold_curriculum import _STATE_ATTR, _apply, twofold_command_curriculum  # noqa: E402

STAGE_ATTR = "_xt_speed_stage"  # the runner saves every _xt_speed* attribute in the checkpoint
STAGE_NAMES = {1: "stand", 2: "roll", 3: "trot", 4: "speed", 5: "polish"}


@dataclass
class OneShotStageCfg:
    steps_per_iter: int = 24  # PPO num_steps_per_env (iterations = env steps / this)
    # S1 stand & balance
    s1_cap_x: float = 1.0
    s1_rho_max: float = 0.5
    s1_terrain_max_row: int = 2
    s1_standing_frac: float = 0.40
    s1_stand_fall_max: float = 0.05
    s1_fall_max: float = 0.05
    s1_stance_err_max: float = 0.05  # rad, mean |q - q0| of thigh + calf while standing
    s1_passes: int = 2
    s1_max_iters: int = 1500
    # S2 roll & track
    s2_standing_frac: float = 0.15
    s2_terrain_max_row: int = 5
    s2_exit_cap_x: float = 3.2
    s2_exit_rho: float = 0.8
    s2_max_iters: int = 3000
    # S3 trot-stroke
    s3_terrain_max_row: int = 10
    s3_exit_cap_x: float = 3.6
    s3_diag_share: float = 0.8
    s3_max_iters: int = 3000
    # v2 gates: S2 needs the turn-rate error below this share of the turn command; S3 needs this share
    # of kerb-tile episodes to end without a fall
    s2_yaw_err_rel_max: float = 0.70  # 2026-11-25 user: 0.40 -> 0.70 so S3 starts sooner (turns keep training in S3)
    s3_kerb_success_min: float = 0.80
    # Deployability gate (xTerra review 2026-11-24), required to leave S2 and S3: posture near stance,
    # no near self-collision, front wheels in front of the CG.
    gate_low_frac_max: float = 0.05  # moving envs with the CG > 5 cm below stance
    gate_near_collision_max: float = 0.01  # envs with a capsule gap < 2 cm
    gate_front_support_min: float = 0.90  # envs with the CG >= 15 cm behind the front contact line
    gate_cg_in8_min: float = 0.95  # moving envs with the CG within 8 cm of the trunk centre (CG zones 1-2)
    # S4 speed (flight banned, user 2026-11-24): leaves when the speed cap plateaus
    s4_plateau_decisions: int = 80
    # skate-practice lane: targets just above the current cap, so they stay reachable (review:
    # no heavy leg use "at 5 m/s without actually reaching the speed")
    skate_margin: tuple[float, float] = (0.25, 1.0)


def cap_ceiling() -> float | None:
    """Forward-cap ceiling from ``$XT_CAP_CEILING_FILE`` (written by the MuJoCo goal watcher: best
    recent flat top speed + margin). None when unset / missing / unreadable."""
    p = os.environ.get("XT_CAP_CEILING_FILE")
    if not p:
        return None
    try:
        with open(p) as fh:
            v = float(fh.read().split()[0])
        return v if math.isfinite(v) and v > 0.0 else None
    except (OSError, ValueError, IndexError):
        return None


def _new_stage() -> dict:
    return {"stage": 1, "start_step": 0, "passes": 0, "decisions": 0, "last_decision": 0, "flat_decisions": 0,
            "last_cap_x": 0.0,
            "acc": {"st_eps": 0.0, "st_falls": 0.0, "eps": 0.0, "falls": 0.0, "st_err": 0.0, "st_n": 0.0,
                    "diag": 0.0, "pairs": 0.0, "snap": 0.0, "low": 0.0, "near": 0.0, "front": 0.0, "in8": 0.0,
                    "kerb_eps": 0.0, "kerb_falls": 0.0},
            "terrain_max_row": None}


def _p2_blend_started(env) -> bool:
    st = getattr(env, "_xt_speed_cg", None) or {}
    return float(st.get("alpha", 1.0)) > 0.0 or int(st.get("alpha_on_at", -1)) >= 0


def one_shot_curriculum(env, env_ids, command_name: str = "twist", friction_phased: bool = True,
                        cfg: OneShotStageCfg | None = None) -> dict[str, torch.Tensor]:
    """Two-fold command curriculum + the S1-S5 stage machine (CLEAN_REPO_GUIDE / plan)."""
    if not isinstance(cfg, OneShotStageCfg):
        cfg = OneShotStageCfg()
    term = env.command_manager.get_term(command_name)
    tf = term.cfg.twofold
    st = getattr(env, STAGE_ATTR, None)
    if st is None:
        st = _new_stage()
        st["x_limit"] = float(tf.x_limit)
        st["lanes"] = {"skate_frac": float(tf.skate_frac), "fullstick_frac": float(tf.fullstick_frac)}
        setattr(env, STAGE_ATTR, st)
    stage = int(st["stage"])
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

    # ---- stage constraints on the two-fold curriculum (before it decides) ----
    tf.x_limit = cfg.s1_cap_x if stage == 1 else st["x_limit"]
    # MuJoCo ceiling: blocks GROWTH of the forward cap; it never pulls an existing cap down (2026-11-24: a
    # ceiling written from an old checkpoint once dropped a 3.4 m/s cap to 0.5)
    ceil = cap_ceiling()
    tw_now = getattr(env, _STATE_ATTR, None)
    if ceil is not None and stage > 1:
        tf.x_limit = min(tf.x_limit, max(ceil, float(tw_now["cap_x"]) if tw_now else ceil))
    # speed lanes: none while standing is learned; full-stick launches from S2; skate practice from S3
    lanes = st.get("lanes") or {"skate_frac": tf.skate_frac, "fullstick_frac": tf.fullstick_frac}
    tf.fullstick_frac = lanes["fullstick_frac"] if stage >= 2 else 0.0
    tf.skate_frac = lanes["skate_frac"] if stage >= 3 else 0.0
    tw0 = getattr(env, _STATE_ATTR, None)
    if tw0 is not None:
        c = float(tw0["cap_x"])
        tf.skate_vx_range = (min(c + cfg.skate_margin[0], tf.x_limit), min(c + cfg.skate_margin[1], tf.x_limit))
    term.cfg.rel_standing_envs = cfg.s1_standing_frac if stage == 1 else cfg.s2_standing_frac
    st["terrain_max_row"] = {1: cfg.s1_terrain_max_row, 2: cfg.s2_terrain_max_row}.get(stage, cfg.s3_terrain_max_row)
    out = twofold_command_curriculum(env, env_ids, command_name, friction_phased)
    tw = getattr(env, _STATE_ATTR)
    changed = False
    if stage == 1 and tw["rho"] > cfg.s1_rho_max:
        tw["rho"], changed = cfg.s1_rho_max, True
    if changed:
        _apply(env, term, tw, tf, friction_phased)

    # ---- evidence: episodes ending now, and a fleet snapshot ----
    acc = st["acc"]
    if env.common_step_counter > 0 and env_ids.numel() > 0:
        fell = env.termination_manager.terminated[env_ids].float()
        standing = term.is_standing_env[env_ids].float()
        acc["eps"] += float(env_ids.numel())
        acc["falls"] += float(fell.sum())
        acc["st_eps"] += float(standing.sum())
        acc["st_falls"] += float((fell * standing).sum())
        terr = env.scene.terrain
        names = list(terr.cfg.terrain_generator.sub_terrains.keys()) if terr is not None and \
            terr.cfg.terrain_generator is not None else []
        if "kerbs" in names and terr.terrain_types is not None:
            on_kerb = (terr.terrain_types[env_ids] == names.index("kerbs")).float()
            acc["kerb_eps"] = acc.get("kerb_eps", 0.0) + float(on_kerb.sum())
            acc["kerb_falls"] = acc.get("kerb_falls", 0.0) + float((fell * on_kerb).sum())
    a = env.scene["robot"]
    still = term.is_standing_env & (env.episode_length_buf.float() * env.step_dt > 1.0)
    if bool(still.any()):
        legs = [j for j in range(16) if j % 4 in (1, 2)]
        err = (a.data.joint_pos[still][:, legs] - a.data.default_joint_pos[still][:, legs]).abs().mean()
        acc["st_err"] += float(err)
        acc["st_n"] += 1.0
    s_cg = cgs.cg_state(env)
    mv = (env.command_manager.get_command(command_name)[:, :2].norm(dim=-1) > 0.3)
    if bool(mv.any()):
        acc["snap"] += 1.0
        acc["low"] += float((s_cg["h"][mv] < 2.0 * s_cg["h_min"][mv] - 0.05).float().mean())
        acc["near"] += float((s_cg["self_gap"][mv].min(-1).values < 0.02).float().mean())
        d_front = 0.5 * (s_cg["c_b"][:, 0, 0] + s_cg["c_b"][:, 1, 0]) - s_cg["cg_proj"][:, 0]
        acc["front"] += float((d_front[mv] >= 0.15).float().mean())
        acc["in8"] += float((s_cg["cg_proj"][mv].norm(dim=-1) <= 0.08).float().mean())
    air = env.scene["wheels_ground_contact"].data.current_air_time > 0.0
    fast = env.command_manager.get_command(command_name)[:, 0] > 3.0
    two = air.sum(-1) == 2
    if bool((fast & two).any()):
        diag = (air[:, 0] & air[:, 3]) | (air[:, 1] & air[:, 2])
        acc["diag"] += float((diag & two & fast).sum())
        acc["pairs"] += float((two & fast).sum())

    # ---- stage decisions, at the two-fold cadence ----
    iters = (env.common_step_counter - st["start_step"]) / max(1, cfg.steps_per_iter)
    if env.common_step_counter - st["last_decision"] >= tf.decision_interval_steps:
        st["last_decision"] = int(env.common_step_counter)
        st["decisions"] += 1
        fall = acc["falls"] / acc["eps"] if acc["eps"] > 0 else 1.0
        st_fall = acc["st_falls"] / acc["st_eps"] if acc["st_eps"] > 0 else 1.0
        st_err = acc["st_err"] / acc["st_n"] if acc["st_n"] > 0 else 1.0
        diag_share = acc["diag"] / acc["pairs"] if acc["pairs"] > 0 else 0.0
        n = max(acc["snap"], 1.0)
        low, near, front, in8 = acc["low"] / n, acc["near"] / n, acc["front"] / n, acc.get("in8", 0.0) / n
        kerb_ok_frac = 1.0 - acc.get("kerb_falls", 0.0) / acc["kerb_eps"] if acc.get("kerb_eps", 0.0) > 0 else 0.0
        tl = tw.get("log") or {}
        yaw_rel = (tl.get("yaw_err", float("nan")) / max(tl.get("yaw_tgt", 0.0), 1e-3)) if tl.get("yaw_tgt") else 1.0
        yaw_rel = 1.0 if yaw_rel != yaw_rel else yaw_rel  # nan -> not passed
        gate_ok = acc["snap"] > 0 and low <= cfg.gate_low_frac_max and near <= cfg.gate_near_collision_max \
            and front >= cfg.gate_front_support_min and in8 >= cfg.gate_cg_in8_min
        st["log"] = {"fall_frac": fall, "stand_fall_frac": st_fall, "stance_err_rad": st_err,
                     "diag_share": diag_share, "gate_low_frac": low, "gate_near_collision_frac": near,
                     "gate_front_support_frac": front, "gate_cg_in8_frac": in8, "deploy_gate_ok": float(gate_ok),
                     "kerb_success_frac": kerb_ok_frac, "yaw_err_rel": yaw_rel}
        nxt = False
        if stage == 1:
            ok = (st_fall <= cfg.s1_stand_fall_max and fall <= cfg.s1_fall_max and st_err <= cfg.s1_stance_err_max
                  and tw["rho"] >= cfg.s1_rho_max - 1e-6 and _p2_blend_started(env))
            st["passes"] = st["passes"] + 1 if ok else 0
            nxt = st["passes"] >= cfg.s1_passes or iters >= cfg.s1_max_iters
        elif stage == 2:
            nxt = (tw["cap_x"] >= cfg.s2_exit_cap_x - 1e-6 and tw["rho"] >= cfg.s2_exit_rho - 1e-6 and gate_ok
                   and yaw_rel <= cfg.s2_yaw_err_rel_max) or iters >= cfg.s2_max_iters
        elif stage == 3:
            nxt = (tw["cap_x"] >= cfg.s3_exit_cap_x - 1e-6 and diag_share >= cfg.s3_diag_share and gate_ok
                   and kerb_ok_frac >= cfg.s3_kerb_success_min) or iters >= cfg.s3_max_iters
        elif stage == 4:
            st["flat_decisions"] = st["flat_decisions"] + 1 if abs(tw["cap_x"] - st["last_cap_x"]) < 1e-6 else 0
            nxt = st["flat_decisions"] >= cfg.s4_plateau_decisions
        st["last_cap_x"] = tw["cap_x"]
        if nxt and stage < 5:
            st.update(stage=stage + 1, start_step=int(env.common_step_counter), passes=0, decisions=0,
                      flat_decisions=0)
            print(f"[stage] S{stage} {STAGE_NAMES[stage]} -> S{stage + 1} {STAGE_NAMES[stage + 1]} "
                  f"after {iters:.0f} iterations ({st.get('log')})", flush=True)
        st["acc"] = {k: 0.0 for k in acc}

    log = {"stage": float(st["stage"]), "stage_iters": float(iters), "cap_ceiling": float(ceil) if ceil is not None else 0.0, **(st.get("log") or {})}
    out.update({f"stage_{k}": torch.tensor(float(v)) for k, v in log.items()})
    return out


def one_shot_monitor(env, env_ids, command_name: str = "twist", sensor_name: str = "knee_terrain") -> dict[str, torch.Tensor]:
    """Logged as Curriculum/monitor/*: the requirement metrics, CG band, gait shares (true state)."""
    del env_ids
    s = cgs.cg_state(env)
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=-1) > 0.3) | (cmd[:, 2].abs() > 0.3)
    fast = cmd[:, 0] > 4.0
    sel = lambda x, m: x[m] if bool(m.any()) else x  # noqa: E731
    q = lambda x, p: torch.nanquantile(x.float().flatten(), p)  # noqa: E731
    a = env.scene["robot"]
    sens = env.scene[sensor_name]
    kh = torch.where((sens.data.distances < 0).view_as(sens.data.heights), torch.ones_like(sens.data.heights),
                     sens.data.heights).min(-1).values  # knee joint height above ground, (B, 4)
    air = env.scene["wheels_ground_contact"].data.current_air_time > 0.0
    n_air = air.sum(-1)
    nb = sum((air[:, i] & air[:, j]).float() for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)))
    out = {
        "front_power_share": sel(getattr(env, "_xt_front_share", torch.full_like(s["h"], float("nan"))), moving).mean(),
        "front_knee_h_p01": q(kh[:, :2], 0.01),
        "front_thigh_dz_max": s["knee_dz"][:, :2].max(),
        "cg_h_p01": q(s["h"], 0.01),
        "below_half_stance_frac": (s["h"] < s["h_min"]).float().mean(),
        "below_band_frac": (s["h"] < s["h_lo"]).float().mean(),
        "h_min_mean": s["h_min"].mean(),
        "band_inside_frac": sel(((s["h"] > s["h_lo"]) & (s["h"] < s["h_safe"])).float(), moving).mean(),
        "h_safe_2ms": cgs.band(env)(torch.tensor([2.0], device=env.device))[1][0],
        "h_lo_6ms": cgs.band(env)(torch.tensor([6.0], device=env.device))[0][0],
        "support_p05": q(s["support"], 0.05),
        "cg_d_p95": q(sel(s["cg_proj"].norm(dim=-1), moving), 0.95),
        "cg_zone1_frac": sel((s["cg_proj"].norm(dim=-1) <= 0.05).float(), moving).mean(),
        "cg_zone3_frac": sel(((s["cg_proj"].norm(dim=-1) > 0.08) & (s["support"] >= 0.0)).float(), moving).mean(),
        "cg_zone4_frac": sel((s["support"] < 0.0).float(), moving).mean(),
        "self_gap_min": s["self_gap"].min(),
        "self_overlap_frac": (s["self_gap"].min(-1).values < 0.0).float().mean(),
        "wheel_d_min": s["wheel_pair_d"].min(),
        "r_lat_p95": q(sel(s["r_lat"], moving).clamp(max=5.0), 0.95),
        "friction_use_p95": q(sel(s["fuse"].max(-1).values, moving).clamp(max=5.0), 0.95),
        "hip_abs_p99": q(a.data.joint_pos[:, [0, 4, 8, 12]].abs(), 0.99),
        "fast_one_wheel_frac": sel((n_air == 3).float(), fast).mean(),
        "fast_flight_frac": sel((n_air == 4).float(), fast).mean(),
        "near_collision_frac": (s["self_gap"].min(-1).values < 0.02).float().mean(),
        "front_support_p05": q(0.5 * (s["c_b"][:, 0, 0] + s["c_b"][:, 1, 0]) - s["cg_proj"][:, 0], 0.05),
        "h_minus_stance_mean_moving": sel(s["h"] - 2.0 * s["h_min"], moving).mean(),
        "hip_abs_mean": a.data.joint_pos[:, [0, 4, 8, 12]].abs().mean(),
        "fast_neighbor_pairs": sel(nb, fast).mean(),
        "band_version": torch.tensor(float(getattr(env, "_xt_cg_band_version", 0))),
    }
    # push recovery: sideways speed error 0.3 s after a push ends (the quiet counter reaches 1)
    qt = getattr(env, "_xt_push_quiet", None)
    if qt is not None:
        rec = qt == 1
        if bool(rec.any()):
            out["post_push_vy_err"] = (a.data.root_link_lin_vel_b[rec, 1] - cmd[rec, 1]).abs().mean()
    hs = getattr(env, "_xt_hslot", None)
    if hs is not None:
        out["heading_err_abs"] = hs["e"].abs().mean()
    term = env.command_manager.get_term(command_name)
    m = getattr(term, "is_fullstick_env", None)
    if m is not None and bool(m.any()):
        out["fullstick_vx"] = a.data.root_link_lin_vel_b[m, 0].mean()
    return {k: torch.as_tensor(v).detach().float().cpu() for k, v in out.items()}


# =========================================================================== #
# CG limit curves, recalibrated from the training rollouts themselves        #
# =========================================================================== #
@dataclass
class BandCalibCfg:
    """The gallop design re-measured the curves with separate GPU sweeps; on this 16 GB card training
    already uses ~15 GB, so the same statistics are collected from the training fleet instead:
    for every moving step, (speed bin, CG-height bin) counts, and for every fall the bins of that
    env's last ``window_steps`` (1 s before the fall). P(fall within 1 s | v, h) per bin gives the
    curves: h_safe = lowest h above the median where it reaches ``p_safe``, h_limit where it reaches
    ``p_limit``; h_lo may only RISE (its initial curve is the hard floor). Safe update rule as the
    gallop plan 5.5: 50/50 blend, <= 1.5 cm per update (h_lo 1 cm), bins with too little data keep
    their value, h_safe <= h_limit - 0.01, h_safe >= h_lo + 0.03, regression guard."""

    every_iters: int = 250
    steps_per_iter: int = 24
    window_steps: int = 50
    h_min: float = 0.15
    h_max: float = 0.70
    h_step: float = 0.01
    p_safe: float = 0.10
    p_limit: float = 0.50
    min_steps_bin: int = 20000  # env-steps in a speed bin before it may move
    min_cell: int = 500  # env-steps in a height cell before its fall rate counts
    max_step_m: float = 0.015
    max_step_lo_m: float = 0.01
    max_drop_2_m: float = 0.03


BAND_CALIB_ATTR = "_xt_speed_band_calib"   # calibrator counters, rings, history: saved in every checkpoint
BAND_TABLE_ATTR = "_xt_speed_band_table"   # the band table itself: saved in every checkpoint (CP 14)


def band_file() -> Path | None:
    """The run's own band file (CP 9.1: per run, never shared): $XTERRA_CG_BAND, else <run>/cg_band/current.json."""
    p = os.environ.get("XTERRA_CG_BAND")
    if p:
        return Path(p)
    rd = os.environ.get("XT_RUN_DIR")
    return Path(rd) / "cg_band" / "current.json" if rd else None


def band_table(env) -> dict | None:
    """The env's current band table as plain lists (None before the band exists)."""
    b = getattr(env, "_xt_cg_band", None)
    if b is None:
        return getattr(env, BAND_TABLE_ATTR, None)
    return {"v": [float(x) for x in b.v], "h_lo": [float(x) for x in b.h_lo], "h_safe": [float(x) for x in b.h_safe],
            "h_limit": [float(x) for x in b.h_limit], "version": int(getattr(env, "_xt_cg_band_version", 0))}


def _write_band_file(table: dict, it: int | None = None) -> None:
    p = band_file()
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    if it is not None:
        (p.parent / f"table_{it}.json").write_text(json.dumps(table, indent=1))
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(table, indent=1))
    tmp.replace(p)


def restore_band_table(env, table: dict) -> None:
    """Resume (CP 14): the checkpoint's band table goes into the env's band and over the run's current.json,
    so file readers (cg_state.band, the actor's band poller) see the checkpoint's table, never a newer one
    left by the abandoned iterations after the checkpoint."""
    b = cgs.band(env)
    b.set_table(table["v"], table["h_safe"], table["h_limit"], table.get("h_lo"))
    env._xt_cg_band_version = int(table.get("version", 0))
    setattr(env, BAND_TABLE_ATTR, dict(table))
    try:
        _write_band_file(dict(table))
        p = band_file()
        if p is not None:
            env._xt_cg_band_src = (str(p), os.path.getmtime(p))
    except OSError as e:
        print(f"[band] current.json not rewritten on resume: {e}", flush=True)


def _band_state(env, cfg: BandCalibCfg, nv: int) -> dict:
    st = getattr(env, BAND_CALIB_ATTR, None)
    nh = int(round((cfg.h_max - cfg.h_min) / cfg.h_step)) + 1
    dev = env.device
    with torch.inference_mode(False):
        if st is None or tuple(st["steps"].shape) != (nv, nh):
            st = {"steps": torch.zeros(nv, nh, device=dev), "falls": torch.zeros(nv, nh, device=dev),
                  "ring": torch.full((env.num_envs, cfg.window_steps), -1, dtype=torch.long, device=dev),
                  "pos": 0, "step": -1, "last_iter": 0, "history": []}
            setattr(env, BAND_CALIB_ATTR, st)
        if st["ring"].shape != (env.num_envs, cfg.window_steps):   # --num_envs changed: only the ring restarts
            st["ring"] = torch.full((env.num_envs, cfg.window_steps), -1, dtype=torch.long, device=dev)
            st["pos"] = 0
        for k in ("steps", "falls", "ring"):
            if st[k].device != torch.device(dev):
                st[k] = st[k].to(dev)
        st["history"] = [h.cpu() if torch.is_tensor(h) else torch.tensor(h) for h in st["history"]]
    return st


def _band_mode(env) -> str:
    """D1 / CP 9.1: "off" in S1 (falls come from learning to stand), "on" in S2-S4, "frozen" in S5."""
    from .xt_state import curr

    stg = str(curr(env)["stage"])
    if stg == "S1":
        return "off"
    return "frozen" if stg.startswith("S5") else "on"


def cg_band_step(env, command_name: str = "twist", cfg: BandCalibCfg | None = None) -> None:
    """Per-control-step evidence (once per step; called from the curriculum machine's step event, or from
    the curriculum term when the step event is not wired)."""
    cfg = cfg if isinstance(cfg, BandCalibCfg) else BandCalibCfg()
    if _band_mode(env) != "on":
        return
    band = cgs.band(env)
    v_grid = band.v
    nv = v_grid.numel()
    st = _band_state(env, cfg, nv)
    nh = st["steps"].shape[1]
    step = int(env.common_step_counter)
    if st["step"] == step:
        return
    st["step"] = step
    s = cgs.cg_state(env)
    vx = s["v_b"][:, 0].abs()
    vi = torch.clamp(torch.searchsorted(v_grid, vx.contiguous()), 0, nv - 1)
    hi = torch.clamp(((s["h"] - cfg.h_min) / cfg.h_step).round().long(), 0, nh - 1)
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=-1) > 0.3) & (env.episode_length_buf > 25)
    cell = torch.where(moving, vi * nh + hi, torch.full_like(vi, -1))
    st["ring"][:, st["pos"]] = cell
    st["pos"] = (st["pos"] + 1) % cfg.window_steps
    ok = cell >= 0
    st["steps"].view(-1).index_add_(0, cell[ok], torch.ones(int(ok.sum()), device=env.device))


def cg_band_calibration(env, env_ids, command_name: str = "twist", cfg: BandCalibCfg | None = None) -> dict:
    """cg_implementation's band recalibration, rules unchanged (D1, RR 4.1), with the doomsday changes:
    off in S1, frozen in S5, files in the run folder, state (counters, rings, history, table) saved in the
    checkpoint through the ``_xt_speed`` prefix."""
    import json

    cfg = cfg if isinstance(cfg, BandCalibCfg) else BandCalibCfg()
    band = cgs.band(env)
    v_grid = band.v
    nv = v_grid.numel()
    st = _band_state(env, cfg, nv)
    step = int(env.common_step_counter)
    it = step // max(1, cfg.steps_per_iter)
    mode = _band_mode(env)
    if getattr(env, BAND_TABLE_ATTR, None) is None:
        setattr(env, BAND_TABLE_ATTR, band_table(env))
    out = {"version": float(getattr(env, "_xt_cg_band_version", 0)), "mode": {"off": 0.0, "on": 1.0, "frozen": 2.0}[mode]}
    if mode == "off":
        st["last_iter"] = it          # the first update comes every_iters after S2 starts
    elif mode == "on":
        if not getattr(env, "_xt_cm", {}) or not env._xt_cm.get("event_seen", False):
            cg_band_step(env, command_name, cfg)
        # falls among the envs resetting now (terminated = not a time-out)
        if isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0 and env.common_step_counter > 0:
            fell = env_ids[env.termination_manager.terminated[env_ids]]
            if fell.numel() > 0:
                cells = st["ring"][fell].flatten()
                cells = cells[cells >= 0]
                if cells.numel() > 0:
                    st["falls"].view(-1).index_add_(0, cells, torch.ones(cells.numel(), device=env.device))
                st["ring"][fell] = -1
        if it - st["last_iter"] >= cfg.every_iters:
            st["last_iter"] = it
            upd = _recalibrate(env, band, st, cfg)
            if upd is not None:
                ver = int(getattr(env, "_xt_cg_band_version", 0)) + 1
                table = {"v": [float(x) for x in band.v], "h_lo": upd[0], "h_safe": upd[1], "h_limit": upd[2],
                         "version": ver, "iteration": it, "source": "training rollouts (cg_band_calibration)"}
                band.set_table(table["v"], table["h_safe"], table["h_limit"], table["h_lo"])
                env._xt_cg_band_version = ver
                setattr(env, BAND_TABLE_ATTR, dict(table))
                try:
                    _write_band_file(table, it)
                    p = band_file()
                    if p is not None:
                        env._xt_cg_band_src = (str(p), os.path.getmtime(p))
                except OSError as e:
                    print(f"[band] table file not written: {e}", flush=True)
                print(f"[band] v{ver} at iteration {it}: h_safe {[round(x, 3) for x in table['h_safe']]} "
                      f"h_lo {[round(x, 3) for x in table['h_lo']]}", flush=True)
            st["steps"].zero_()
            st["falls"].zero_()
    lo, hs, hl = band(torch.tensor([2.0, 4.0, 6.0], device=env.device))
    out.update({"h_safe_2ms": hs[0], "h_safe_4ms": hs[1], "h_safe_6ms": hs[2], "h_limit_4ms": hl[1],
                "h_lo_2ms": lo[0], "h_lo_6ms": lo[2], "evidence_steps": st["steps"].sum() / 1e6})
    return {k: torch.as_tensor(v).detach().float().cpu() for k, v in out.items()}


def _recalibrate(env, band, st: dict, cfg: BandCalibCfg):
    """New (h_lo, h_safe, h_limit) lists, or None when no speed bin had enough evidence."""
    from xterra_loco.mjlab.rl.cg_physics import H_LO_FLOOR

    steps, falls = st["steps"].cpu(), st["falls"].cpu()
    h_grid = torch.arange(steps.shape[1]) * cfg.h_step + cfg.h_min
    old_lo, old_hs, old_hl = band.h_lo.cpu().clone(), band.h_safe.cpu().clone(), band.h_limit.cpu().clone()
    lo, hs, hl = old_lo.clone(), old_hs.clone(), old_hl.clone()
    moved = False
    for i in range(steps.shape[0]):
        n = steps[i]
        if float(n.sum()) < cfg.min_steps_bin:
            continue
        p = torch.where(n >= cfg.min_cell, falls[i] / n.clamp(min=1.0), torch.full_like(n, float("nan")))
        med = int(torch.searchsorted(torch.cumsum(n, 0), n.sum() / 2))
        up = [j for j in range(med, len(n)) if not torch.isnan(p[j])]
        dn = [j for j in range(med, -1, -1) if not torch.isnan(p[j])]
        cand_s = next((float(h_grid[j]) for j in up if p[j] >= cfg.p_safe), None)
        cand_l = next((float(h_grid[j]) for j in up if p[j] >= cfg.p_limit), None)
        cand_lo = next((float(h_grid[j]) for j in dn if p[j] >= cfg.p_safe), None)
        step_to = lambda old, new, m: old + max(-m, min(m, 0.5 * (new - old)))  # noqa: E731
        if cand_s is not None:
            hs[i] = step_to(float(old_hs[i]), cand_s, cfg.max_step_m)
            moved = True
        if cand_l is not None:
            hl[i] = step_to(float(old_hl[i]), cand_l, cfg.max_step_m)
            moved = True
        if cand_lo is not None and cand_lo > float(old_lo[i]):  # the floor may only rise
            lo[i] = step_to(float(old_lo[i]), cand_lo, cfg.max_step_lo_m)
            moved = True
    if not moved:
        return None
    # regression guard: h_safe may not fall more than max_drop_2_m over the last two updates
    hist = st["history"]
    ref = hist[-1] if hist else old_hs
    hs = torch.maximum(hs, ref - cfg.max_drop_2_m)
    lo = torch.maximum(torch.minimum(lo, hs - 0.03), torch.full_like(lo, H_LO_FLOOR))  # the floor wins
    lo = torch.maximum(lo, old_lo)  # h_lo never falls (hard lower limit)
    hs = torch.maximum(hs, lo + 0.03)
    hl = torch.maximum(hl, hs + 0.01)
    hist.append(old_hs)
    del hist[:-2]
    return lo.tolist(), hs.tolist(), hl.tolist()
