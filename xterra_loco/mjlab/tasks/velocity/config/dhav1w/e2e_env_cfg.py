"""Curriculum v2 tasks ``xTerra-Mjlab-Velocity-Dhav1w-E2E-<stage>`` (one scripted run from iteration 0 to final.pt).

Plan: docs/handover/e2e_live/CURRICULUM_V2_PLAN.md (branch ``lstm_scratch``). The policy is a stateful LSTM on a
60-d single-frame observation (``policy.history`` = 1; the memory replaces the 6-frame stack). Every stage is the
same task family (best_s2's env on the official XTerra leg curve with flipped braking) and only opens difficulty:

  S0 foundation   commands from +-1 m/s widened to the wheel limit 3.44 (legged_gym rule), obstacle grid on 20 x 10 m
                  tiles + long ramps (25 % of robots, 0 -> 15 deg, spawned ON the incline, ramp curriculum),
                  vertical CG bound (no rate) + COM-height critic input, horizontal CG on contact points projected
                  along gravity, slope gate (posture relaxation, slope-normal lin_vel_z, slope_hold, friction floor),
                  lateral drift (gated until yaw is learned), friction 0.3-1.6
  S1 speed        forward -1.5 .. 7.0 from the start with ACS (command <= speed + 1, ceiling >= 4.44) and a 20 %
                  at-cap lane, thigh_drive, wide x kernel, same-side clearance floor 4 cm, fall penalty, ramps
                  0 -> 33 deg + slope command mix, slope_slip_lateral, friction 0.15-1.6
  S2 payload      10 kg corner-payload lane (30 % of draws)
  S3 motor DR     ADR over kp / kd / effort / motor noise / link mass / damping / wheel spin+roll / obs noise
  S4 forces       forces anywhere (push / kick / pull ADR), S3's DR frozen
  S5 latency      total loop latency in fixed steps (XT_E2E_LAT_CEIL), S3 + S4 ranges frozen
  S7 convergence  S5's env with the latency range S5 reached frozen; the std anneal is in the PPO (orchestrator env)

S1's forward range, ACS, at-cap lane, thigh_drive and the wide kernel stay in S2-S5 (no cap freeze), so every
robustness stage hardens the fast stroke. Settings: configs/pipeline.yaml (XT_E2E_CONFIG overrides the path).
Robot constants: dhav1w_constants.py only. Per-run inputs from train/run_pipeline.py: XT_E2E_CARRIED (JSON of the ADR
ranges reached by earlier stages, frozen as "fixed" dims), XT_E2E_LAT_CEIL (S5 latency step).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.mdp import adr, forces
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import ramp_terrain as rt
from xterra_loco.mjlab.tasks.velocity.mdp import slope_drift_terms as sd

from .deploy_env_cfg import dhav1w_deploy_ride_env_cfg

_REPO = Path(__file__).resolve().parents[6]
CONFIG_PATH = Path(os.environ.get("XT_E2E_CONFIG", _REPO / "configs" / "pipeline.yaml"))
_DELAY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
# S6 (the plan's optional speed polish) is not a stage: S1 already trains the full -1.5 .. 7.0 range.
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S7")
EXTRA_STAGES: tuple[str, ...] = ()


def stage_index(stage: str) -> int:
    return STAGES.index(stage)


def load_pipeline_cfg(path: Path | str | None = None) -> dict:
    import yaml

    with open(path or CONFIG_PATH) as f:
        return yaml.safe_load(f)


def from_stage(v, stage: str, default=None):
    """A config value that is either one value for every stage or a map {stage: value} read as "from this stage
    on" (e.g. {S0: a, S1: b}: S0 a, S1-S7 b)."""
    if not isinstance(v, dict) or not v or not all(k in STAGES for k in v):
        return v if v is not None else default
    k = stage_index(stage)
    keys = [s for s in v if stage_index(s) <= k]
    return v[max(keys, key=stage_index)] if keys else default


def active_from(P_value: str | None, stage: str) -> bool:
    return P_value is None or stage_index(stage) >= stage_index(P_value)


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


# --------------------------------------------------------------------------- commands
def _maxima(P: dict, x_top: float) -> dict:
    c = P["command"]
    return {"lin_vel_x": (c["min_x"], x_top), "lin_vel_y": (-c["max_y"], c["max_y"]),
            "ang_vel_z": (-c["max_yaw"], c["max_yaw"])}


def _commands(cfg: ManagerBasedRlEnvCfg, P: dict, stage: str, play: bool) -> None:
    """S0: legged_gym widening from command.start to the wheel limit. From command.speed_from (S1) on: forward
    -1.5 .. speed_cap from the start, vy / yaw at their full ranges (command.fixed_axes), ACS, at-cap lane."""
    c = P["command"]
    tw = cfg.commands["twist"]
    cl = cfg.curriculum.get("command_levels")
    fast = active_from(c.get("speed_from", "S1"), stage)
    top = float(c["speed_cap"]) if fast else C.WHEEL_ROLL_LIMIT
    mx = _maxima(P, top)
    if cl is not None:
        cl.params["maxima"] = mx
        cl.params["x_band_floor"] = C.WHEEL_ROLL_LIMIT
        cl.params["fixed_axes"] = tuple(c.get("fixed_axes", ())) if fast else ()
    if not fast:   # S0: no at-cap lane (an S1 feature; the ride base config carries one)
        tw.rel_atcap_envs = 0.0
        tw.atcap_band_frac = 0.0
    if play:
        return
    if not fast:
        for a, v in c["start"].items():
            setattr(tw.ranges, a, tuple(v))
        return
    for a, v in mx.items():
        setattr(tw.ranges, a, v)
    acs = c.get("acs")
    if acs:
        tw.acs_delta = float(acs["delta"])
        tw.acs_floor = C.WHEEL_ROLL_LIMIT if acs.get("floor") == "wheel_limit" else float(acs.get("floor", 0.0))
    lane = c.get("atcap_lane")
    if lane:
        tw.rel_atcap_envs = float(lane["share"])
        tw.atcap_band_frac = float(lane.get("band_frac", 0.0))
    mix = c.get("slope_mix")
    if mix and active_from(mix.get("from"), stage):
        tw.slope_mix = (float(mix["top_speed"]), float(mix["lateral"]), float(mix["standstill"]), float(mix["yaw"]))


# --------------------------------------------------------------------------- terrain
def _terrain(cfg: ManagerBasedRlEnvCfg, P: dict, stage: str, play: bool) -> None:
    """Plan section 6: tiles of terrain.tile (20 m along x = the ramp fall line); box obstacles keep their density
    (num_boxes x area ratio); heightfield sub-terrains laid out isotropically (ramp_terrain.iso_hf); the ramp share
    terrain.ramps[stage] goes to terrain.ramp.columns consecutive ramp columns (one wide band, same profile per row),
    the other columns keep their relative proportions."""
    T = P.get("terrain") or {}
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    old = (float(gen.size[0]), float(gen.size[1]))
    tile = tuple(float(x) for x in T.get("tile", old))
    area = (tile[0] * tile[1]) / (old[0] * old[1])
    s = from_stage(T.get("ramps"), stage) or {}
    share = float(s.get("share", 0.0))
    subs = {}
    for k, v in gen.sub_terrains.items():
        v = dataclasses.replace(v, proportion=float(v.proportion) * (1.0 - share))
        if hasattr(v, "num_boxes"):
            v = dataclasses.replace(v, num_boxes=int(round(int(v.num_boxes) * area)))
        if hasattr(v, "horizontal_scale") and type(v).__name__.startswith("Hf"):
            v = rt.iso_hf(v)
        subs[k] = v
    if share > 0.0:
        R = T["ramp"]
        n = int(R.get("columns", 3))
        tan = math.tan(math.radians(float(s["max_deg"])))
        for i in range(n):
            subs[f"{rt.RAMP_PREFIX}_{chr(97 + i)}"] = rt.HfRampTerrainCfg(
                proportion=share / n, slope_range=(0.0, tan), platform_width=float(R.get("platform", 1.0)),
                apron=float(R.get("apron", 1.0)),
                horizontal_scale=float(R.get("horizontal_scale", 0.2)))
    gen.size = tile
    gen.sub_terrains = subs
    cfg.scene.terrain.terrain_generator = gen
    if share <= 0.0 or play:
        if "terrain_levels" in cfg.curriculum and not play:
            cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
                func=rt.terrain_levels_ramp, params={"command_name": "twist", "up_dist": float(T.get("up_dist", 5.0))})
        return
    R = T["ramp"]
    cfg.events["ramp_spawn"] = EventTermCfg(
        func=rt.ramp_spawn, mode="reset",
        params={"margin_x": 0.6, "margin_y": float(R.get("margin_y", 1.0)),
                "fall_line_share": float(R.get("fall_line_share", 0.6)),
                "heading_jitter_deg": float(R.get("heading_jitter_deg", 15.0))})
    cfg.events["ramp_tracker"] = EventTermCfg(func=rt.ramp_tracker, mode="step", params={"command_name": "twist"})
    C_ = T.get("ramp_curriculum") or {}
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
        func=rt.terrain_levels_ramp,
        params={"command_name": "twist", "up_dist": float(T.get("up_dist", 5.0)),
                **{k: float(v) for k, v in C_.items()}})


def _add_slope_terms(cfg: ManagerBasedRlEnvCfg, P: dict, stage: str, play: bool) -> None:
    """Slope rules from S0 (S4S's, kept by plan 4.4 / 4.3 / 4.8 / 6.6), active only where the terrain-scan plane fit
    sees a smooth slope (gate): posture terms x (1 - r * gate), lin_vel_z along the ground normal, slope_hold, wheel
    friction >= tan(tile slope) + margin on ramp tiles."""
    S = P["reward"]["slope"]
    G = S["gate"]
    gate = {"lo_deg": float(G["lo_deg"]), "hi_deg": float(G["hi_deg"]), "rms_max": float(G["rms_max"])}
    r = float(S.get("relax_r", 0.0))
    if r > 0.0:
        for name in S.get("relax_terms", []):
            t = cfg.rewards[name]
            cfg.rewards[name] = RewardTermCfg(func=dt.slope_scaled, weight=t.weight,
                                              params={**t.params, "inner": t.func, "r": r, "gate": gate})
    if S.get("normal_vz", True):
        t = cfg.rewards["lin_vel_z_l2"]
        cfg.rewards["lin_vel_z_l2"] = RewardTermCfg(func=dt.lin_vel_z_slope_l2, weight=t.weight,
                                                    params={**t.params, "gate": gate})
    h = S.get("hold") or {}
    if float(h.get("weight", 0.0)) != 0.0 and active_from(h.get("from"), stage):
        cfg.rewards["slope_hold"] = RewardTermCfg(func=dt.slope_hold, weight=-abs(float(h["weight"])),
                                                  params={"command_name": "twist", "cmd_thr": float(h["cmd_thr"]),
                                                          "cap": float(h["cap"]), "gate": gate})
    if "wheel_friction" in cfg.events and float(S.get("friction_margin", 0.0)) > 0.0:
        ev = cfg.events["wheel_friction"]
        cfg.events["wheel_friction"] = dataclasses.replace(
            ev, func=dt.slope_friction, params={**ev.params, "margin": float(S["friction_margin"])})


# --------------------------------------------------------------------------- rewards
def _rw(func, weight: float, **params) -> RewardTermCfg:
    return RewardTermCfg(func=func, weight=float(weight), params=params)


def _add_cg(cfg: ManagerBasedRlEnvCfg, P: dict) -> None:
    """CG bound (the novelty), from S0: horizontal (cg_circle / cg_rate / cg_outside, on wheel contact points projected
    along gravity) and the vertical height bound (com_height_bound; the rate term exists but its weight is 0: it made
    the policy vertically stiff, plan 1). The COM height above ground is appended LAST to the critic group."""
    g = P["reward"]["cg"]
    cfg.rewards["cg_circle"] = dataclasses.replace(cfg.rewards["cg_circle"], weight=g["w_circle"],
                                                   params={"component": "quad", "r_circle": g["r_circle"]})
    cfg.rewards["cg_rate"] = dataclasses.replace(cfg.rewards["cg_rate"], weight=g["w_rate"])
    cfg.rewards["cg_outside"] = dataclasses.replace(cfg.rewards["cg_outside"], weight=g["w_outside"],
                                                    params={"component": "outside", "out_scale": g["out_scale"]})
    if g.get("contact", False):   # plan 4.2: support polygon = wheel contact points, projected along gravity
        G = P["reward"]["slope"]["gate"]
        gate = {"lo_deg": float(G["lo_deg"]), "hi_deg": float(G["hi_deg"]), "rms_max": float(G["rms_max"])}
        for name in ("cg_circle", "cg_rate", "cg_outside"):
            t = cfg.rewards[name]
            cfg.rewards[name] = dataclasses.replace(t, params={**t.params, "contact": True, "gate": gate})
    h = P["reward"]["cg_height"]
    prm = {"lo": float(h["lo"]), "lo_quad": float(h["lo_quad"]), "hi": float(h["hi"]), "hi_quad": float(h["hi_quad"]),
           "sensor_name": "terrain_scan"}
    if float(h["w_bound"]) != 0.0:
        cfg.rewards["com_height_bound"] = RewardTermCfg(func=dt.com_height_guard, weight=-abs(float(h["w_bound"])),
                                                        params={**prm, "component": "bound"})
    if float(h["w_rate"]) != 0.0:
        cfg.rewards["com_height_rate"] = RewardTermCfg(func=dt.com_height_guard, weight=-abs(float(h["w_rate"])),
                                                       params={**prm, "component": "rate"})
    cfg.observations["critic"].terms["com_height"] = ObservationTermCfg(
        func=dt.com_height_obs, params={"sensor_name": "terrain_scan"}, clip=(-100.0, 100.0))


def fall_penalty_for(P: dict, stage: str) -> float:
    """Reward units per fall in ``stage``: 0 before ``reward.fall_penalty_from`` (S0 learns to stand and roll first),
    ``reward.fall_penalty`` from then on."""
    return float(P["reward"]["fall_penalty"]) if active_from(P["reward"].get("fall_penalty_from"), stage) else 0.0


def _add_rewards(cfg: ManagerBasedRlEnvCfg, P: dict, stage: str, play: bool) -> None:
    R = P["reward"]
    step_dt = cfg.sim.mujoco.timestep * cfg.decimation
    pen = fall_penalty_for(P, stage)
    if pen > 0:   # exactly `pen` reward units per fall (weights are per second, x step_dt)
        cfg.rewards["fall_penalty"] = RewardTermCfg(func=dt.fall_event, weight=-pen / step_dt, params={})
    w = R["wide_x_kernel"]
    if active_from(w.get("from"), stage):
        cfg.rewards["track_lin_vel_x_wide"] = _rw(dt.track_lin_vel_x_wide_gated, w["weight"], command_name="twist",
                                                  std=float(w["std"]), v0=C.WHEEL_ROLL_LIMIT)
    td = R["thigh_drive"]
    if active_from(td.get("from"), stage):
        cfg.rewards["thigh_drive"] = _rw(dt.thigh_drive, abs(float(td["weight"])), cap=float(td["cap"]),
                                         gate_v=float(C.WHEEL_ROLL_LIMIT))
    sl = R["slope"]
    _add_slope_terms(cfg, P, stage, play)
    ss = (R.get("clearance") or {}).get("same_side")
    if ss and active_from(ss.get("from"), stage) and "self_clearance" in cfg.rewards:
        t = cfg.rewards["self_clearance"]
        cfg.rewards["self_clearance"] = dataclasses.replace(
            t, params={**t.params, "same_side": {k: float(ss[k]) for k in ("floor", "soft", "steep")}})
    if active_from(sl.get("slip_from"), stage) and float(sl["slip_lateral"]) != 0.0:
        cfg.rewards["slope_slip_lateral"] = _rw(sd.slope_slip_lateral, -abs(float(sl["slip_lateral"])),
                                                command_name="twist", vy_min=0.1, sensor_name="terrain_scan")
    dr = R["drift"]
    terms = []
    if float(dr["heading"]) != 0.0:
        cfg.rewards["heading_drift"] = _rw(sd.heading_drift, -abs(float(dr["heading"])), command_name="twist",
                                           yaw_quiet=0.05)
        terms.append("heading_drift")
    if float(dr["lateral"]) != 0.0:
        cfg.rewards["lateral_drift"] = _rw(sd.lateral_drift, -abs(float(dr["lateral"])), command_name="twist",
                                           quiet=0.05)
        terms.append("lateral_drift")
    if terms and not play:
        u = dr["unlock"]
        steps = int((P.get("policy") or {}).get("num_steps_per_env", 64))
        cfg.curriculum["drift_unlock"] = CurriculumTermCfg(
            func=sd.drift_unlock,
            params={"command_name": "twist", "ang_term": "track_ang_vel_z_exp",
                    "max_yaw": float(P["command"]["max_yaw"]), "threshold": float(u["threshold"]),
                    "hold_iters": int(u["hold_iters"]), "steps_per_iter": steps, "terms": tuple(terms)})


# --------------------------------------------------------------------------- base (S0)
def _base(stage: str, play: bool, P: dict) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_deploy_ride_env_cfg(play=play)
    _swap_to_official_curve(cfg)
    cfg.rewards["soft_torque_limit"].params["law"] = "plant"
    # 60-d single frame: the LSTM's memory replaces the 6-frame history (deploy.yaml history_size follows this)
    cfg.observations["actor"].history_length = int((P.get("policy") or {}).get("history", 1))
    _add_cg(cfg, P)
    _terrain(cfg, P, stage, play)
    _commands(cfg, P, stage, play)
    _add_rewards(cfg, P, stage, play)
    if "wheel_friction" in cfg.events:
        key = "s0" if stage_index(stage) == 0 else "s1_plus"
        cfg.events["wheel_friction"].params["ranges"] = tuple(P["friction"][key])
    return cfg


def corner_lane_for(P: dict, stage: str) -> float:
    """Corner-payload share for a stage (S2 on): one number for every stage from S2, or a {stage: share} map."""
    if stage_index(stage) < stage_index("S2"):
        return 0.0
    return float(from_stage(P["corner_lane"], stage, 0.0))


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


def e2e_env_cfg(stage: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    assert stage in STAGES, stage
    P = load_pipeline_cfg()
    k = stage_index(stage)
    cfg = _base(stage, play, P)
    if k <= stage_index("S1"):
        return cfg
    # ---- S2: heavy corner payload lane ----
    lane = corner_lane_for(P, stage)
    if "base_inertia" in cfg.events and lane > 0:
        bi = cfg.events["base_inertia"]
        cfg.events["base_inertia"] = dataclasses.replace(
            bi, func=xdr.pseudo_inertia_corner_lane, params={**bi.params, "corner_frac": lane})
    if k == stage_index("S2"):
        return cfg
    # ---- S3: motor / body / sensor DR (ADR) ----
    for name, term in list(cfg.observations["actor"].terms.items()):
        nz = getattr(term, "noise", None)
        if nz is not None and hasattr(nz, "n_min"):
            cfg.observations["actor"].terms[name] = dataclasses.replace(
                term, func=adr.obs_noise_scaled(term.func, float(nz.n_min), float(nz.n_max)))
    dr_names = tuple(P["dr_dims"])
    if k == stage_index("S3"):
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
    if k == stage_index("S4"):
        _adr_events(cfg, P, {**carried, **_dims(P["force_dims"])}, play, moving=True)
        return cfg
    carried = carried_dims(P, dr_names + tuple(P["force_dims"]))
    # ---- S5: total loop latency in fixed steps (sensor ticks + leg and wheel actuator lag) ----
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
    if k == stage_index("S5") and ceil:   # fixed latency step: total latency U(lim_lo, ceil) ms
        lat = {"loop_latency_ms": {**lat["loop_latency_ms"], "fixed": True,
                                   "init_lo": float(lat["loop_latency_ms"]["lim_lo"]), "init_hi": float(ceil)}}
        _adr_events(cfg, P, {**carried, **lat}, play, moving=False)
    elif k == stage_index("S5"):
        _adr_events(cfg, P, {**carried, **lat}, play, moving=True)
    else:   # S7: latency range frozen at what S5 reached
        path = os.environ.get("XT_E2E_CARRIED", "")
        lat_c = json.load(open(path)) if path and os.path.isfile(path) else {}
        lo, hi = lat_c.get("loop_latency_ms", [lat["loop_latency_ms"]["lim_lo"], lat["loop_latency_ms"]["lim_hi"]])
        lat = {"loop_latency_ms": {**lat["loop_latency_ms"], "fixed": True, "init_lo": float(lo), "init_hi": float(hi)}}
        _adr_events(cfg, P, {**carried, **lat}, play, moving=False)
    if not play:
        L = P["latency"]
        cfg.events["loop_latency"] = EventTermCfg(func=dt.loop_latency_reset, mode="reset",
                                                  params={"p_nominal": L["p_nominal"], "obs_prob": L["obs_prob"]})
        cfg.curriculum["loop_latency"] = CurriculumTermCfg(func=dt.loop_latency_log, params={})
    return cfg


def e2e_stage_builder(stage: str):
    def build(play: bool = False) -> ManagerBasedRlEnvCfg:
        return e2e_env_cfg(stage, play=play)
    build.__name__ = f"dhav1w_e2e_{stage.lower()}_env_cfg"
    return build


__all__ = ["e2e_env_cfg", "e2e_stage_builder", "load_pipeline_cfg", "STAGES", "EXTRA_STAGES", "stage_index",
           "from_stage", "fall_penalty_for", "corner_lane_for", "carried_dims"]
