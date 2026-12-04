"""End-to-end pipeline tasks ``xTerra-Mjlab-Velocity-Dhav1w-E2E-S0 .. S6`` (one run from iteration 0 to final.pt).

Every stage is the SAME task family with the SAME reward set as baselines/best_s2 (s2_v1), plus, from S1 on, the fall
penalty (S0 learns to stand and roll without it), on the official XTerra leg curve with flipped braking from
iteration 0. Stages only open difficulty:

  S0 foundation   commands from +-1 m/s up to the wheel limit (3.01), run A's obstacle grid under the terrain
                  curriculum, payload box, base pushes, per-wheel friction 0.3-1.6
  S1 speed        forward cap 3.01 -> 5.5 (hysteresis), friction 0.15-1.6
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
import math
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
# Stages built on top of S4 without index logic of their own (docs/handover/e2e_live/SLOPE_PLAN.md):
# S4S = S4 + slopes (2026-11-30).
EXTRA_STAGES = ("S4S", "S4T", "S4V")
BASE_OF = {"S4S": "S4", "S4T": "S4", "S4V": "S4"}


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
    stage = BASE_OF.get(stage, stage)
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


def _add_slopes(cfg: ManagerBasedRlEnvCfg, P: dict, play: bool, block: str = "slope") -> None:
    """S4S (SLOPE_PLAN.md 4-6): S4's environment plus
    * terrain: S4's columns (flat, rough, 4 box columns) re-weighted and two smooth pyramid-slope columns appended
      (up = inverted pyramid, the robot starts at the bottom; down = pyramid, it starts on top), slope 0 -> max_deg
      along the curriculum rows; no stairs, no obstacles on slopes;
    * rewards, only where the terrain-scan plane fit detects a slope (gate): posture terms x (1 - r * gate), vertical
      velocity along the slope normal, `slope_hold` (zero command -> no roll-back), optional CG-guard factor k;
    * wheel friction raised to tan(tile slope) + margin on slope tiles.
    Network inputs are unchanged (warm start from S4)."""
    import copy

    from mjlab.terrains import HfPyramidSlopedTerrainCfg

    S = P[block]
    gate = {"lo_deg": float(S["gate"]["lo_deg"]), "hi_deg": float(S["gate"]["hi_deg"]),
            "rms_max": float(S["gate"]["rms_max"])}
    if S.get("tilt"):   # S4T: S4's terrain unchanged; inclines come from tilted gravity (sustained, any length)
        _add_slope_terms(cfg, S, gate, play, cols=())
        y = S.get("yaw_track")   # tighter yaw tracking (SLOPE_ROOT_CAUSE.md 17: turning while driving 0.72 of command)
        if y:
            t = cfg.rewards["track_ang_vel_z_exp"]
            cfg.rewards["track_ang_vel_z_exp"] = dataclasses.replace(
                t, weight=float(y["weight"]), params={**t.params, "std": float(y["std"])})
        if not play:
            T = S["tilt"]
            cfg.events["tilt_gravity"] = EventTermCfg(
                func=dt.tilt_gravity, mode="reset",
                params={"share": float(T["share"]), "max_deg": float(T["max_deg"]), "margin": float(S["friction_margin"])})
        return
    g = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    for name, share in S["terrain"]["shares"].items():
        g.sub_terrains[name] = dataclasses.replace(g.sub_terrains[name], proportion=float(share))
    tan = math.tan(math.radians(float(S["terrain"]["max_deg"])))
    for name, inv in (("slope_up", True), ("slope_down", False)):
        g.sub_terrains[name] = HfPyramidSlopedTerrainCfg(
            proportion=float(S["terrain"]["slope_share"]) / 2.0, slope_range=(0.0, tan),
            platform_width=float(S["terrain"]["platform_m"]), inverted=inv,
            horizontal_scale=float(S["terrain"]["horizontal_scale"]))
    cfg.scene.terrain.terrain_generator = g
    _add_slope_terms(cfg, S, gate, play, cols=tuple(i for i, n in enumerate(g.sub_terrains) if n.startswith("slope")))


def _add_slope_terms(cfg: ManagerBasedRlEnvCfg, S: dict, gate: dict, play: bool, cols: tuple) -> None:
    """Slope-only reward / command / curriculum / friction changes (S4S pyramids and S4T tilted gravity)."""
    if play:
        return
    if float(S.get("row_mix", 0.0)) > 0.0 and "terrain_levels" in cfg.curriculum:   # F1
        cl = cfg.curriculum["terrain_levels"]
        cfg.curriculum["terrain_levels"] = dataclasses.replace(
            cl, func=dt.terrain_levels_slope_mix,
            params={**cl.params, "frac": float(S["row_mix"]), "cols": cols})
    if float(S.get("incline_spawn", 0.0)) > 0.0:   # robots start ON the incline (SLOPE_ROOT_CAUSE.md section 6)
        cfg.events["incline_spawn"] = EventTermCfg(func=dt.spawn_on_slope, mode="reset",
                                                   params={"frac": float(S["incline_spawn"]), "margin": 0.6})
        if "terrain_levels" in cfg.curriculum:
            cl = cfg.curriculum["terrain_levels"]
            cfg.curriculum["terrain_levels"] = dataclasses.replace(cl, func=dt.terrain_levels_incline_aware)
    if float(S.get("slope_standing", 0.0)) > 0.0:   # F3
        tw = cfg.commands["twist"]
        tw.slope_standing = float(S["slope_standing"])
        tw.slope_cols = cols
    if float(S.get("track_widen", 0.0)) > 0.0:   # F2
        t = cfg.rewards["track_lin_vel_x_exp"]
        cfg.rewards["track_lin_vel_x_exp"] = RewardTermCfg(
            func=dt.track_lin_vel_x_slope_widened, weight=t.weight,
            params={**t.params, "widen": float(S["track_widen"]), "gate": gate})
    r = float(S["relax_r"])
    for name in S["relax_terms"]:
        t = cfg.rewards[name]
        cfg.rewards[name] = RewardTermCfg(func=dt.slope_scaled, weight=t.weight,
                                          params={**t.params, "inner": t.func, "r": r, "gate": gate})
    if S.get("normal_vz", True):   # change 2 (off only for the terrain-only control of the screen)
        t = cfg.rewards["lin_vel_z_l2"]
        cfg.rewards["lin_vel_z_l2"] = RewardTermCfg(func=dt.lin_vel_z_slope_l2, weight=t.weight,
                                                    params={**t.params, "gate": gate})
    if "stand_hold" in S:   # S4T: one ungated zero-command rule on all terrain (SLOPE_ROOT_CAUSE.md section 11)
        h = S["stand_hold"]
        cfg.rewards["stand_hold"] = RewardTermCfg(func=dt.stand_hold, weight=-abs(float(h["weight"])),
                                                  params={"command_name": "twist", "cmd_thr": float(h["cmd_thr"]),
                                                          "yaw_coef": float(h["yaw_coef"]), "cap": float(h["cap"])})
        w = S.get("stand_wheel", {})
        if float(w.get("weight", 0.0)) > 0:   # zero command => zero wheel target (SLOPE_ROOT_CAUSE.md section 12)
            cfg.rewards["stand_wheel"] = RewardTermCfg(func=dt.stand_wheel_hold, weight=-abs(float(w["weight"])),
                                                       params={"command_name": "twist", "cmd_thr": float(h["cmd_thr"]),
                                                               "cap": float(w.get("cap", 10.0))})
    else:   # S4S as it ran: slope-gated hold
        cfg.rewards["slope_hold"] = RewardTermCfg(func=dt.slope_hold, weight=-abs(float(S["hold"]["weight"])),
                                                  params={"command_name": "twist", "cmd_thr": float(S["hold"]["cmd_thr"]),
                                                          "cap": float(S["hold"]["cap"]), "gate": gate})
    if S.get("cg_contact", False):   # horizontal CG guard on contact points, projected along gravity (all terrain)
        for name in ("cg_circle", "cg_rate", "cg_outside"):
            t = cfg.rewards[name]
            cfg.rewards[name] = dataclasses.replace(t, params={**t.params, "contact": True, "gate": gate})
    k = float(S.get("cg_k", 1.0))
    if k != 1.0:   # add-on 1 (SLOPE_PLAN.md 7.2): horizontal CG guard x k on slopes
        for name in ("cg_circle", "cg_outside"):
            t = cfg.rewards[name]
            cfg.rewards[name] = RewardTermCfg(func=dt.slope_scaled, weight=t.weight,
                                              params={**t.params, "inner": t.func, "k": k, "gate": gate})
    ev = cfg.events["wheel_friction"]
    cfg.events["wheel_friction"] = dataclasses.replace(
        ev, func=dt.slope_friction, params={**ev.params, "margin": float(S["friction_margin"])})


def _add_speed(cfg: ManagerBasedRlEnvCfg, P: dict, play: bool) -> None:
    """S4V (SLOPE_PLAN.md 10): S4S's environment plus branch G's speed recipe (the forward cap comes from XT_E2E_CAP =
    the stage's `cap`, set by the orchestrator): adaptive command scheduling, S6's wide forward-tracking kernel above
    the wheel limit; the same-side front-rear clearance floor on the existing self_clearance term; optionally a light
    thigh-stroke term (speed.thigh_drive.weight > 0)."""
    V = P["speed"]
    w = P["reward"]["wide_x_kernel"]
    cfg.rewards["track_lin_vel_x_wide"] = RewardTermCfg(
        func=dt.track_lin_vel_x_wide_gated, weight=float(w["weight"]),
        params={"command_name": "twist", "std": float(w["std"]), "v0": C.WHEEL_ROLL_LIMIT})
    if (P.get("speed6") or {}).get("enabled"):   # speed-6 curriculum (configs/branches/speed6_*.yaml only)
        from .speed6_cfg import apply_speed6
        apply_speed6(cfg, P, play)
    if play:
        return
    acs = V["acs"]
    tw = cfg.commands["twist"]
    tw.acs_delta = float(acs["delta"])
    tw.acs_floor = float(C.WHEEL_ROLL_LIMIT) if acs.get("floor") == "wheel_limit" else float(acs.get("floor", 0.0))
    ss = dict(V.get("same_side") or {})
    if ss and ss.pop("enabled", True):   # enabled: false = today's 2 cm rule (the G-only reference screen, SLOPE_PLAN 10.4)
        t = cfg.rewards["self_clearance"]
        cfg.rewards["self_clearance"] = dataclasses.replace(t, params={**t.params, "same_side": ss})
    td = V.get("thigh_drive") or {}
    if float(td.get("weight", 0.0)) > 0.0:
        cfg.rewards["thigh_drive"] = RewardTermCfg(
            func=dt.thigh_drive, weight=abs(float(td["weight"])),
            params={"cap": float(td["cap"]), "gate_v": float(C.WHEEL_ROLL_LIMIT)})


def e2e_env_cfg(stage: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    if stage == "S4T":   # S4's environment + tilted-gravity inclines (SLOPE_ROOT_CAUSE.md 10-11)
        cfg = e2e_env_cfg("S4", play=play)
        _add_slopes(cfg, phase_overlay(load_pipeline_cfg()), play, block="slope_tilt")
        return cfg
    if stage == "S4V":
        cfg = e2e_env_cfg("S4T", play=play)
        _add_speed(cfg, phase_overlay(load_pipeline_cfg()), play)
        return cfg
    if stage == "S4S":
        cfg = e2e_env_cfg("S4", play=play)
        _add_slopes(cfg, phase_overlay(load_pipeline_cfg()), play)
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
        if _PBT_FREEZE_FORCES[0]:   # PBT search v2 option B (user 2026-12-02): force ranges frozen at REF's (sampled,
            _adr_events(cfg, P, carried_dims(P, dr_names + tuple(P["force_dims"])), play, moving=False)   # never moved)
            return cfg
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


# --------------------------------------------------------------------------- #
# PBT reward-group search (fine_tune/PBT_PORT_PLAN.md; mechanism of the old fine_tuning branch's
# docs/PBT_IMPLEMENTATION_PLAN.md G.2). REF = S4V's selected checkpoint; the task is S4V's environment unchanged
# (user 2026-12-01: wide x kernel kept, S4V's moving force ADR kept) with four reward GROUPS multiplied by the
# member's scales. Tracking + stand_hold = anchor (x1), constraints = fixed (x1). The scales come from the config
# (`fine_tune.scales`, a per-segment copy of configs/pipeline.yaml via XT_E2E_CONFIG), never from an env var.
# --------------------------------------------------------------------------- #
REWARD_GROUPS = {
    "G1": ("lin_vel_z_l2", "ang_vel_xy_l2", "flat_orientation_l2", "upward", "nose_down_rate",
           "ride_attitude_rate", "cg_circle", "cg_rate"),
    "G2": ("joint_pos_penalty", "joint_deviation_hip", "joint_mirror", "stand_still"),
    "G3": ("feet_air_time_step", "feet_air_time_variance", "diagonal_pair_gait", "stroke_headroom",
           "stumble_reflex"),
    "G4": ("joint_torques_l2", "joint_acc_l2", "joint_acc_wheel_l2", "joint_power", "action_rate_l2",
           "smoothness_legs", "contact_forces"),
}
REWARD_ANCHOR = ("track_lin_vel_x_exp", "track_lin_vel_x_progress", "track_lin_vel_y_exp", "track_ang_vel_z_exp",
                 "track_lin_vel_x_wide", "stand_hold")
REWARD_FIXED = ("base_height", "cg_outside", "joint_pos_limits", "soft_torque_limit", "undesired_contacts",
                "self_clearance", "fall_penalty")
PBT_BASE_STAGE = "S4V"
_PBT_SHOWN: set = set()
# speedmax (docs/speed6/SPEEDMAX_METHOD.md, user 2026-12-02): the speed-6 env (REF's config: payload critic,
# thigh_drive, sustained_torque) with a fifth group G5 = thigh_drive (own speed lever, range x0.5-x2) and
# sustained_torque FIXED (motor protection). Selected by `fine_tune.mode: speedmax` in the segment config; every
# reward term must then fall in exactly one bucket (checked when the env is built).
SPEEDMAX_GROUPS = {**REWARD_GROUPS, "G5": ("thigh_drive",)}
SPEEDMAX_FIXED = REWARD_FIXED + ("sustained_torque",)


def reward_buckets(mode: str | None) -> tuple[dict, tuple, tuple]:
    """(groups, anchor, fixed) of a PBT mode: None = search v2 on S4V, "speedmax"/"robustmaxnew" = speed-6 search."""
    if mode in (None, "", "v2"):
        return REWARD_GROUPS, REWARD_ANCHOR, REWARD_FIXED
    if mode in ("speedmax", "robustmaxnew"):
        return SPEEDMAX_GROUPS, REWARD_ANCHOR, SPEEDMAX_FIXED
    raise ValueError(f"fine_tune.mode: unknown {mode!r} (allowed: v2, speedmax, robustmaxnew)")


def check_partition(rewards: dict, mode: str | None) -> None:
    """Every reward term in exactly one of groups / anchor / fixed (speedmax: nothing may be left unclassified)."""
    groups, anchor, fixed = reward_buckets(mode)
    buckets = [n for g in groups.values() for n in g] + list(anchor) + list(fixed)
    dup = sorted({n for n in buckets if buckets.count(n) > 1})
    if dup or set(buckets) != set(rewards):
        raise ValueError(f"fine_tune.mode {mode}: reward buckets do not partition the task's rewards: duplicates "
                         f"{dup}, unclassified {sorted(set(rewards) - set(buckets))}, missing "
                         f"{sorted(set(buckets) - set(rewards))}")


def apply_reward_scales(rewards: dict, scales: dict, groups: dict | None = None, strict: bool = True) -> dict:
    """Copy of ``rewards`` with every term of each named group x its factor (dict order kept). strict=False (speedmax
    play env only, which has no training-only terms such as thigh_drive) skips absent terms."""
    groups = REWARD_GROUPS if groups is None else groups
    out = dict(rewards)
    for group, factor in scales.items():
        if group not in groups:
            raise ValueError(f"fine_tune.scales: unknown group {group!r}; allowed {sorted(groups)}")
        factor = float(factor)
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"fine_tune.scales: factor for {group} must be finite and > 0, got {factor}")
        for name in groups[group]:
            if name not in out and not strict:
                continue
            if name not in out:
                raise KeyError(f"fine_tune.scales: term {name!r} of {group} is not in this task's rewards")
            out[name] = dataclasses.replace(out[name], weight=out[name].weight * factor)
    return out


def pbt_scales(P: dict | None = None) -> dict:
    """The member's scales from the config's `fine_tune.scales` ({} = every group x1)."""
    P = load_pipeline_cfg() if P is None else P
    scales = (P.get("fine_tune") or {}).get("scales") or {}
    if not isinstance(scales, dict):
        raise ValueError("fine_tune.scales must be a mapping, e.g. {G3: 2.0}")
    return scales


_PBT_FREEZE_FORCES = [False]


def pbt_freeze_forces(P: dict | None = None) -> bool:
    """`fine_tune.freeze_forces` (search v2 option B): S4's force ADR ranges frozen at XT_E2E_CARRIED (REF's)."""
    P = load_pipeline_cfg() if P is None else P
    return bool((P.get("fine_tune") or {}).get("freeze_forces", False))


def pbt_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """REF's environment (S4V: cap from XT_E2E_CAP, DR from XT_E2E_CARRIED) with the reward groups scaled; with
    fine_tune.freeze_forces the force ranges are frozen at XT_E2E_CARRIED too (no force ADR)."""
    freeze = pbt_freeze_forces()
    _PBT_FREEZE_FORCES[0] = freeze
    try:
        cfg = e2e_env_cfg(PBT_BASE_STAGE, play=play)
    finally:
        _PBT_FREEZE_FORCES[0] = False
    if freeze and ("frozen", play) not in _PBT_SHOWN:
        _PBT_SHOWN.add(("frozen", play))
        d = cfg.events["xt_adr_sample"].params["dims"] if "xt_adr_sample" in cfg.events else {}
        print("[XT_PBT_FORCES] frozen " + json.dumps({k: [v.get("init_lo"), v.get("init_hi")] for k, v in d.items()
                                                      if k in load_pipeline_cfg()["force_dims"]}, sort_keys=True))
    scales = pbt_scales()
    mode = (load_pipeline_cfg().get("fine_tune") or {}).get("mode")
    is_sm = mode in ("speedmax", "robustmaxnew")
    if is_sm and not play:   # the play env (built at task registration) drops training-only terms
        check_partition(cfg.rewards, mode)
    cfg.rewards = apply_reward_scales(cfg.rewards, scales, reward_buckets(mode)[0],
                                      strict=not (play and is_sm))
    key = json.dumps({k: float(v) for k, v in scales.items()}, sort_keys=True)
    if key not in _PBT_SHOWN:          # printed once per process (the cfg is built at import for task registration)
        _PBT_SHOWN.add(key)
        print(f"[XT_PBT_SCALES] {key}")
        for n, t in cfg.rewards.items():
            print(f"[XT_PBT_SCALES]   {n:28s} {t.weight:+.6g}")
    return cfg


def e2e_stage_builder(stage: str):
    def build(play: bool = False) -> ManagerBasedRlEnvCfg:
        return e2e_env_cfg(stage, play=play)
    build.__name__ = f"dhav1w_e2e_{stage.lower()}_env_cfg"
    return build


__all__ = ["e2e_env_cfg", "e2e_stage_builder", "load_pipeline_cfg", "STAGES", "EXTRA_STAGES", "BASE_OF"]
