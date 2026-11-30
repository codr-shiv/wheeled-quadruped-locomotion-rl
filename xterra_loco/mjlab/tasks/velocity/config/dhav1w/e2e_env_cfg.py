"""End-to-end pipeline tasks ``xTerra-Mjlab-Velocity-Dhav1w-E2E-S0 .. S6`` (one run from iteration 0 to final.pt).

Every stage is the SAME task family with the SAME reward set as baselines/best_s2 (s2_v1), plus, from S1 on, the fall
penalty (S0 learns to stand and roll without it), on the official XTerra leg curve with flipped braking from
iteration 0. Stages only open difficulty:

  S0 foundation   commands from +-1 m/s up to the wheel limit (3.44), run A's obstacle grid under the terrain
                  curriculum, payload box, base pushes, per-wheel friction 0.3-1.6
  S1 speed        forward cap 3.44 -> 5.5 (hysteresis), friction 0.15-1.6
  S2 payload      corner-payload lane 0.3; cap frozen at S1's
  S3 motor DR     ADR over kp / kd / effort / motor noise / link mass / damping / wheel spin+roll / obs noise
  S4 forces       forces anywhere (trunk point, vertical, leg / wheel kicks, pulls), one per event, ADR
  S5 latency      total sensor-to-actuation latency 20 -> 40 ms (sensor ticks + leg AND wheel actuator lag), ADR
  S6 speed polish wide x kernel, cap 5.75 / 6.0 (XT_E2E_CAP), accepted only if it passes the gates

Settings: configs/pipeline.yaml (XT_E2E_CONFIG overrides the path). Robot constants: dhav1w_constants.py only.
Per-run inputs set by train/run_pipeline.py: XT_E2E_CAP (frozen forward cap from S2 on), XT_E2E_CARRIED (JSON of
the ADR ranges reached by earlier stages, frozen as "fixed" dims).
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.mdp import adr, forces
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

from .deploy_env_cfg import dhav1w_deploy_ride_env_cfg

_REPO = Path(__file__).resolve().parents[6]
CONFIG_PATH = Path(os.environ.get("XT_E2E_CONFIG", _REPO / "configs" / "pipeline.yaml"))
_DELAY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")
# Stages built on top of an index stage (no index logic of their own). S4Z (user 2026-11-30): S4 + vertical CG bound.
EXTRA_STAGES = ("S4Z",)


def load_pipeline_cfg(path: Path | str | None = None) -> dict:
    import yaml

    with open(path or CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def phase_overlay(P: dict) -> dict:
    """S6 fixed-cap mode: the orchestrator sets XT_E2E_PHASE=<tag>; that phase's `overlay` (e.g. command.acs,
    reward.thigh_drive) is merged into the config for this trainer only. Unset -> the config as written."""
    tag = os.environ.get("XT_E2E_PHASE", "")
    if not tag:
        return P
    ph = next((p for p in (P.get("s6_fixed") or {}).get("phases", []) if p["tag"] == tag), None)
    if ph is None:
        raise SystemExit(f"[ERROR] XT_E2E_PHASE={tag} is not a phase in s6_fixed.phases of {CONFIG_PATH}")
    return _deep_merge(P, ph.get("overlay") or {})


def _dims(d: dict) -> dict:
    return {k: {kk: float(vv) for kk, vv in v.items()} for k, v in d.items()}


def carried_dims(P: dict, names: tuple[str, ...]) -> dict:
    """ADR ranges reached by earlier stages, frozen as "fixed" dims (sampled, never moved). From XT_E2E_CARRIED
    (written by the orchestrator from the donor checkpoint); without it, the full limits (what the stages aim at)."""
    spec = {**_dims(P["dr_dims"]), **_dims(P["force_dims"])}
    path = os.environ.get("XT_E2E_CARRIED", "")
    rng = json.load(open(path)) if path and os.path.isfile(path) else {}
    out = {}
    for k in names:
        v = spec[k]
        lo, hi = rng.get(k, [v["lim_lo"], v["lim_hi"]])
        out[k] = {**v, "fixed": True, "init_lo": float(lo), "init_hi": float(hi)}
    return out


def _swap_to_official_curve(cfg: ManagerBasedRlEnvCfg) -> None:
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    if art == C.DHAV1W_ARTICULATION_DELAYED:
        robot.articulation = C.DHAV1W_ARTICULATION_XT_DELAYED
    elif art == C.DHAV1W_ARTICULATION:
        robot.articulation = C.DHAV1W_ARTICULATION_XT
    else:
        raise RuntimeError("unexpected robot articulation; refusing to guess the actuator swap")


def _set_cap(cfg: ManagerBasedRlEnvCfg, P: dict, cap: float, play: bool, curriculum_to: float | None = None) -> None:
    """Forward range: train range / curriculum maxima up to ``curriculum_to`` (S0 / S1) or frozen at ``cap``."""
    cl = cfg.curriculum.get("command_levels")
    top = cap if curriculum_to is None else curriculum_to
    mx = {"lin_vel_x": (P["command"]["min_x"], top), "lin_vel_y": (-P["command"]["max_y"], P["command"]["max_y"]),
          "ang_vel_z": (-P["command"]["max_yaw"], P["command"]["max_yaw"])}
    if cl is not None:
        b = P["command"]["band"]
        cl.params["maxima"] = mx
        cl.params.update({"x_band_rel_err": b["promote_err"], "x_band_demote_err": b["demote_err"],
                          "x_band_min_windows": int(b["min_windows"]), "x_band_min_steps": float(b["min_steps"]),
                          "fine_steps": {"lin_vel_x": (C.WHEEL_ROLL_LIMIT, b["fine_step"])},
                          "x_band_floor": C.WHEEL_ROLL_LIMIT if curriculum_to is not None else cap})
    if not play and curriculum_to is None:
        for a, v in mx.items():
            setattr(cfg.commands["twist"].ranges, a, v)


def _fix_axes(cfg: ManagerBasedRlEnvCfg, P: dict, stage: str, play: bool) -> None:
    """From ``command.fixed_axes_from`` on: hold ``command.fixed_axes`` (vy, yaw) at their full ranges."""
    c = P["command"]
    start = c.get("fixed_axes_from")
    if not start or STAGES.index(stage) < STAGES.index(start):
        return
    full = {"lin_vel_y": (-c["max_y"], c["max_y"]), "ang_vel_z": (-c["max_yaw"], c["max_yaw"])}
    axes = tuple(c.get("fixed_axes", ()))
    cl = cfg.curriculum.get("command_levels")
    if cl is not None:
        cl.params["fixed_axes"] = axes
    if not play:
        for a in axes:
            setattr(cfg.commands["twist"].ranges, a, full[a])


def _base(play: bool, P: dict) -> ManagerBasedRlEnvCfg:
    """S0: best_s2's env family (run B's terrain / terms / lanes) on the official curve, from scratch."""
    cfg = dhav1w_deploy_ride_env_cfg(play=play)
    _swap_to_official_curve(cfg)
    cfg.rewards["soft_torque_limit"].params["law"] = "plant"
    # cg bound parameters from the pipeline config (novelty; same values as best_s2)
    g = P["reward"]["cg"]
    cfg.rewards["cg_circle"] = dataclasses.replace(cfg.rewards["cg_circle"], weight=g["w_circle"],
                                                   params={"component": "quad", "r_circle": g["r_circle"]})
    cfg.rewards["cg_rate"] = dataclasses.replace(cfg.rewards["cg_rate"], weight=g["w_rate"])
    cfg.rewards["cg_outside"] = dataclasses.replace(cfg.rewards["cg_outside"], weight=g["w_outside"],
                                                    params={"component": "outside", "out_scale": g["out_scale"]})
    # commands: legged_gym curriculum from the start ranges up to the wheel limit
    if not play:
        for a, v in P["command"]["start"].items():
            setattr(cfg.commands["twist"].ranges, a, tuple(v))
    _set_cap(cfg, P, cap=C.WHEEL_ROLL_LIMIT, play=play, curriculum_to=C.WHEEL_ROLL_LIMIT)
    if "wheel_friction" in cfg.events:
        cfg.events["wheel_friction"].params["ranges"] = tuple(P["friction"]["s0"])
    return cfg


def fall_penalty_for(P: dict, stage: str) -> float:
    """Reward units per fall in ``stage``: 0 before ``reward.fall_penalty_from`` (S0 learns to stand and roll first),
    ``reward.fall_penalty`` from then on."""
    start = P["reward"].get("fall_penalty_from", STAGES[0])
    stage = "S4" if stage == "S4Z" else stage   # S4Z is built on S4
    return float(P["reward"]["fall_penalty"]) if STAGES.index(stage) >= STAGES.index(start) else 0.0


def _add_fall_penalty(cfg: ManagerBasedRlEnvCfg, P: dict, stage: str) -> None:
    """Exactly ``fall_penalty_for(P, stage)`` reward units per fall (weights are per second, x step_dt); no term at 0."""
    pen = fall_penalty_for(P, stage)
    if pen > 0:
        step_dt = cfg.sim.mujoco.timestep * cfg.decimation
        cfg.rewards["fall_penalty"] = RewardTermCfg(func=dt.fall_event, weight=-pen / step_dt, params={})


def corner_lane_for(P: dict, stage: str) -> float:
    """Corner-payload share for a stage (S2 on). `corner_lane` is either one number for every stage from S2, or a
    map {stage: share} read as "from this stage on" (e.g. {S2: 0.3, S3: 0.6}: S2 0.3, S3-S6 0.6), so a change at a
    stage boundary keeps the earlier stages' value and the run stays reproducible from the config alone."""
    v = P["corner_lane"]
    if not isinstance(v, dict):
        return float(v)
    k = STAGES.index(stage)
    keys = [s for s in v if STAGES.index(s) <= k]
    return float(v[max(keys, key=STAGES.index)]) if keys else 0.0


def _frozen_cap(P: dict) -> float:
    return float(os.environ.get("XT_E2E_CAP", P["command"]["speed_cap"]))


def _adr_events(cfg: ManagerBasedRlEnvCfg, P: dict, dims: dict, play: bool, moving: bool) -> None:
    a = P["adr"]
    if play:
        nom = {k: {**v, "fixed": False, "lim_lo": v["nominal"], "lim_hi": v["nominal"]} for k, v in dims.items()}
        cfg.events["xt_adr_sample"] = EventTermCfg(func=adr.adr_sample_dr, mode="reset", params={"dims": nom, "p_b": 0.0})
        return
    cfg.events["xt_adr_sample"] = EventTermCfg(
        func=adr.adr_sample_dr, mode="reset",
        params={"dims": dims, "p_b": a["p_b"] if moving else 0.0, "p_ref": a["p_ref"]})
    if moving:
        cfg.curriculum["xt_adr"] = CurriculumTermCfg(
            func=adr.adr_curriculum,
            params={"dims": dims, "m": int(a["m"]), "t_lo": a["t_lo"], "t_hi": a["t_hi"],
                    "track_min": dict(a["track_min"]), "relative": True})
    else:
        cfg.curriculum.pop("xt_adr", None)


def _add_cg_height(cfg: ManagerBasedRlEnvCfg, P: dict) -> None:
    """S4Z (user 2026-11-30): vertical CG bound. Rewards `com_height_bound` (0 inside [lo, hi], linear to 1 over the
    band, quadratic beyond) and `com_height_rate` (|dh/dt|, m/s), weights from reward.cg_height; the COM height above
    the ground is appended LAST to the critic group (privileged; the actor and the deploy contract are unchanged).
    Zero weights keep the terms out of the reward (the critic input stays)."""
    from mjlab.managers.observation_manager import ObservationTermCfg

    g = P["reward"]["cg_height"]
    prm = {"lo": float(g["lo"]), "lo_quad": float(g["lo_quad"]), "hi": float(g["hi"]), "hi_quad": float(g["hi_quad"]),
           "sensor_name": "terrain_scan"}
    if float(g["w_bound"]) != 0.0:
        cfg.rewards["com_height_bound"] = RewardTermCfg(func=dt.com_height_guard, weight=-abs(float(g["w_bound"])),
                                                        params={**prm, "component": "bound"})
    if float(g["w_rate"]) != 0.0:
        cfg.rewards["com_height_rate"] = RewardTermCfg(func=dt.com_height_guard, weight=-abs(float(g["w_rate"])),
                                                       params={**prm, "component": "rate"})
    cfg.observations["critic"].terms["com_height"] = ObservationTermCfg(
        func=dt.com_height_obs, params={"sensor_name": "terrain_scan"})


def e2e_env_cfg(stage: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    if stage == "S4Z":   # S4's environment (forces ADR carries on) + the vertical CG bound
        cfg = e2e_env_cfg("S4", play=play)
        _add_cg_height(cfg, phase_overlay(load_pipeline_cfg()))
        return cfg
    assert stage in STAGES, stage
    P = phase_overlay(load_pipeline_cfg())
    k = STAGES.index(stage)
    cfg = _base(play, P)
    _add_fall_penalty(cfg, P, stage)
    _fix_axes(cfg, P, stage, play)
    if k == 0:
        return cfg
    # ---- S1: speed above the wheel limit ----
    if "wheel_friction" in cfg.events:
        cfg.events["wheel_friction"].params["ranges"] = tuple(P["friction"]["s1_plus"])
    if k == 1:
        _set_cap(cfg, P, cap=P["command"]["speed_cap"], play=play, curriculum_to=float(P["command"]["speed_cap"]))
        return cfg
    _set_cap(cfg, P, cap=_frozen_cap(P), play=play)
    # ---- S2: heavy corner payload lane ----
    lane = corner_lane_for(P, stage)
    if "base_inertia" in cfg.events and lane > 0:
        bi = cfg.events["base_inertia"]
        cfg.events["base_inertia"] = dataclasses.replace(
            bi, func=xdr.pseudo_inertia_corner_lane, params={**bi.params, "corner_frac": lane})
    if k == 2:
        return cfg
    # ---- S3: motor / body / sensor DR (ADR) ----
    for name, term in list(cfg.observations["actor"].terms.items()):
        nz = getattr(term, "noise", None)
        if nz is not None and hasattr(nz, "n_min"):
            cfg.observations["actor"].terms[name] = dataclasses.replace(
                term, func=adr.obs_noise_scaled(term.func, float(nz.n_min), float(nz.n_max)))
    dr_names = tuple(P["dr_dims"])
    if k == 3:
        _adr_events(cfg, P, _dims(P["dr_dims"]), play, moving=True)
        return cfg
    # ---- S4: forces anywhere (ADR), S3's DR frozen ----
    if not play:
        pb = cfg.events.pop("push_base")
        pp = pb.params
        cfg.events["omni_forces"] = EventTermCfg(
            func=forces.omni_forces, mode="step",
            params={"push_force_range": pp["force_range"], "push_duration_s": pp["duration_s"],
                    "push_cooldown_s": pp["cooldown_s"], "push_lateral_frac": pp["lateral_frac"],
                    "schedule": P["forces"]["schedule"], "channel_weights": tuple(P["forces"]["channel_weights"])})
    carried = carried_dims(P, dr_names)
    if k == 4:
        _adr_events(cfg, P, {**carried, **_dims(P["force_dims"])}, play, moving=True)
        return cfg
    carried = carried_dims(P, dr_names + tuple(P["force_dims"]))
    # ---- S5: total loop latency 20 -> 40 ms (sensor ticks + leg and wheel actuator lag) ----
    for name in _DELAY_TERMS:
        t = cfg.observations["actor"].terms[name]
        cfg.observations["actor"].terms[name] = dataclasses.replace(t, func=adr.obs_delayed(t.func, name))
    robot = cfg.scene.entities["robot"]
    acts = []
    for a in robot.articulation.actuators:
        is_wheel = any("wheel" in e for e in a.target_names_expr)
        a = dataclasses.replace(a, delay_min_lag=0 if is_wheel else 1, delay_max_lag=dt.LAG_CAPACITY,
                                delay_hold_prob=1.0, delay_update_period=0)
        acts.append(a)
    robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))
    lat = {"loop_latency_ms": _dims({"x": P["latency"]["dim"]})["x"]}
    ceil = os.environ.get("XT_E2E_LAT_CEIL", "")
    if k == 5 and ceil:   # P3 (user 2026-11-30 02:20): S5 in fixed latency steps; total latency U(lim_lo, ceil) ms
        lat = {"loop_latency_ms": {**lat["loop_latency_ms"], "fixed": True,
                                   "init_lo": float(lat["loop_latency_ms"]["lim_lo"]), "init_hi": float(ceil)}}
        _adr_events(cfg, P, {**carried, **lat}, play, moving=False)
    elif k == 5:
        _adr_events(cfg, P, {**carried, **lat}, play, moving=True)
    else:   # S6: latency range frozen at what S5 reached
        lat_c = json.load(open(os.environ["XT_E2E_CARRIED"])) if os.path.isfile(os.environ.get("XT_E2E_CARRIED", "")) else {}
        lo, hi = lat_c.get("loop_latency_ms", [lat["loop_latency_ms"]["lim_lo"], lat["loop_latency_ms"]["lim_hi"]])
        lat = {"loop_latency_ms": {**lat["loop_latency_ms"], "fixed": True, "init_lo": float(lo), "init_hi": float(hi)}}
        _adr_events(cfg, P, {**carried, **lat}, play, moving=False)
    if not play:
        L = P["latency"]
        cfg.events["loop_latency"] = EventTermCfg(func=dt.loop_latency_reset, mode="reset",
                                                  params={"p_nominal": L["p_nominal"], "obs_prob": L["obs_prob"]})
        cfg.curriculum["loop_latency"] = CurriculumTermCfg(func=dt.loop_latency_log, params={})
    if k == 5:
        return cfg
    # ---- S6: speed polish (wide x kernel; cap step from XT_E2E_CAP) ----
    w = P["reward"]["wide_x_kernel"]
    cfg.rewards["track_lin_vel_x_wide"] = RewardTermCfg(
        func=dt.track_lin_vel_x_wide_gated, weight=float(w["weight"]),
        params={"command_name": "twist", "std": float(w["std"]), "v0": C.WHEEL_ROLL_LIMIT})
    acs = P["command"].get("acs")   # S6_G / S6_I phase overlay (branch G); absent -> S6 unchanged
    if acs and not play:
        tw = cfg.commands["twist"]
        tw.acs_delta = float(acs["delta"])
        tw.acs_floor = float(C.WHEEL_ROLL_LIMIT) if acs.get("floor") == "wheel_limit" else float(acs.get("floor", 0.0))
    td = P["reward"].get("thigh_drive")   # S6_I phase overlay (branch I); absent -> S6 unchanged
    if td:
        cfg.rewards["thigh_drive"] = RewardTermCfg(
            func=dt.thigh_drive, weight=abs(float(td["weight"])),
            params={"cap": float(td["cap"]), "gate_v": float(C.WHEEL_ROLL_LIMIT)})
    return cfg


def e2e_stage_builder(stage: str):
    def build(play: bool = False) -> ManagerBasedRlEnvCfg:
        return e2e_env_cfg(stage, play=play)
    build.__name__ = f"dhav1w_e2e_{stage.lower()}_env_cfg"
    return build


__all__ = ["e2e_env_cfg", "e2e_stage_builder", "load_pipeline_cfg", "STAGES", "EXTRA_STAGES"]
