"""Speed-6 curriculum on top of S4V (rebuilt from s4v_high_speed.md; docs/speed6/SPEED6_REBUILD.md).

Called at the END of e2e_env_cfg._add_speed only when the config has `speed6: {enabled: true}`
(configs/branches/speed6_*.yaml). configs/pipeline.yaml has no such block, so S0-S4V build exactly as before.
"""
from __future__ import annotations

import dataclasses

from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6

BOX_COLS = ("boxes_a", "boxes_b", "boxes_c", "boxes_d")


def speed6_block(P: dict) -> dict | None:
    S = P.get("speed6") or {}
    return S if S.get("enabled") else None


def apply_speed6(cfg, P: dict, play: bool) -> None:
    S = speed6_block(P)
    if S is None:
        return
    # ---- doc 2.A.4: critic-only payload (also in play, so a checkpoint with the 418-d critic loads) ----
    if S.get("payload_critic"):
        cfg.observations["critic"].terms["payload"] = ObservationTermCfg(func=s6.payload_privileged, clip=(-100.0, 100.0))
    # ---- optional 3D geometric ramps + low-mu downhill slice ----
    st_cfg = S.get("slope_terrain") or {}
    gen = cfg.scene.terrain.terrain_generator
    if st_cfg.get("enabled"):
        import math
        from mjlab.terrains import HfPyramidSlopedTerrainCfg
        for name, share in (st_cfg.get("shares") or {}).items():
            gen.sub_terrains[name] = dataclasses.replace(gen.sub_terrains[name], proportion=float(share))
        tan = math.tan(math.radians(float(st_cfg.get("max_deg", 25.0))))
        plat = float(st_cfg.get("platform_m", 2.0))
        hscale = float(st_cfg.get("horizontal_scale", 0.2))
        for name, inv, key in (("slope_up", True, "slope_up_share"), ("slope_down", False, "slope_down_share")):
            prop = float(st_cfg.get(key, 0.0))
            if prop > 0.0:
                gen.sub_terrains[name] = HfPyramidSlopedTerrainCfg(
                    proportion=prop, slope_range=(0.0, tan), platform_width=plat,
                    inverted=inv, horizontal_scale=hscale)
    # ---- doc 2.A.5: tall boxes on boxes_c / boxes_d (terrain geometry, same grid) ----
    om = S.get("obstacle_mix") or {}
    if om.get("enabled"):
        for name in om.get("height_cols", ("boxes_c", "boxes_d")):
            gen.sub_terrains[name] = dataclasses.replace(gen.sub_terrains[name],
                                                         box_height_range=tuple(float(x) for x in om["heights"]))
    if play:
        return
    names = list(gen.sub_terrains)
    box_cols = tuple(names.index(n) for n in om.get("mix_cols", BOX_COLS) if n in names)
    slope_cols = tuple(i for i, n in enumerate(names) if n.startswith("slope"))
    if st_cfg.get("enabled"):
        low_mu = float(st_cfg.get("low_mu_frac", 0.0))
        if "tilt_gravity" in cfg.events:
            tg = cfg.events["tilt_gravity"]
            tg_p = {**tg.params, "skip_cols": slope_cols}
            if low_mu > 0.0:
                tg_p["low_mu_frac"] = low_mu
            cfg.events["tilt_gravity"] = dataclasses.replace(tg, params=tg_p)
        if low_mu > 0.0 and "wheel_friction" in cfg.events:
            wf = cfg.events["wheel_friction"]
            cfg.events["wheel_friction"] = dataclasses.replace(wf, params={**wf.params, "low_mu_frac": low_mu})
    if om.get("enabled") and float(om.get("row_mix", 0.0)) > 0 and "terrain_levels" in cfg.curriculum:
        cl = cfg.curriculum["terrain_levels"]
        cl_params = {"command_name": cl.params.get("command_name", "twist"), "frac": float(om["row_mix"]),
                     "row_lo": int(om.get("row_lo", 7)), "cols": box_cols}
        if slope_cols and float(st_cfg.get("row_mix", 0.0)) > 0.0:
            cl_params.update({"slope_cols": slope_cols, "slope_frac": float(st_cfg["row_mix"]),
                              "slope_row_lo": int(st_cfg.get("row_lo", 6))})
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=s6.terrain_levels_box_mix, params=cl_params)
    # ---- corner payload share ----
    if S.get("corner_lane") is not None:
        bi = cfg.events["base_inertia"]
        cfg.events["base_inertia"] = dataclasses.replace(bi, params={**bi.params, "corner_frac": float(S["corner_lane"])})
    # ---- doc 2.A.1-2: dash episodes + speed lane + edge lanes (ACS floors per lane) ----
    wa = S.get("wheel_adapt") or {}
    wa_shift = bool(wa.get("enabled") and wa.get("shift_gates"))
    v0_end = float(wa.get("v0_end", C.WHEEL_ROLL_LIMIT))
    v_lo_end = float(wa.get("v_lo_end", 3.0))
    vw_end = float(wa.get("v_wheel_target_end", 3.0))
    d = S.get("dash") or {}
    lane = S.get("lane") or {}
    edge = S.get("edge") or {}
    lane_lo = float(lane.get("lo", 5.0))
    dash_lo = float(S["dash_lane_lo"]) if S.get("dash_lane_lo") is not None else float(d.get("lo", lane_lo))
    edge_on = bool(edge.get("enabled"))
    s6.upgrade_to_speed6_command_cfg(
        cfg, lane_share=float(lane.get("share", 0.0)), lane_lo=lane_lo, dash_lo=dash_lo,
        acs_floor_end=v0_end if wa_shift else None,
        edge_box_share=float(edge.get("box_share", 0.0)) if edge_on else 0.0,
        edge_box_cols=box_cols if edge_on else (),
        edge_slope_share=float(edge.get("slope_share", 0.0)) if edge_on else 0.0,
        edge_slope_cols=slope_cols if edge_on else (),
        mid_brake_p=float(edge.get("mid_brake_p", 0.0)) if edge_on else 0.0,
    )
    if float(d.get("p", 0.0)) > 0:
        dp = {"p": float(d["p"]), "back": float(d.get("back", 3.0)), "yaw": float(d.get("yaw", 0.1)),
              "column": d.get("column", "flat")}
        if edge_on and float(edge.get("dash_tilt_keep_p", 0.0)) > 0.0:
            dp["tilt_keep_p"] = float(edge["dash_tilt_keep_p"])
        cfg.events["dash_reset"] = EventTermCfg(   # appended: runs after reset_base and tilt_gravity
            func=s6.dash_reset, mode="reset", params=dp)
    if edge_on and (float(edge.get("box_yaw_p", 0.0)) > 0.0 or float(edge.get("slope_yaw_p", 0.0)) > 0.0):
        cfg.events["edge_reset"] = EventTermCfg(
            func=s6.edge_reset, mode="reset",
            params={"box_cols": tuple(n for n in om.get("mix_cols", BOX_COLS) if n in names),
                    "slope_cols": tuple(n for n in names if n.startswith("slope")),
                    "box_yaw_p": float(edge.get("box_yaw_p", 0.35)),
                    "slope_yaw_p": float(edge.get("slope_yaw_p", 0.70))})
    if wa.get("enabled"):
        w_cap = float(C.WHEEL_MAX_SPEED)
        cfg.events["wheel_max_speed"] = EventTermCfg(   # appended after xt_adr_sample so ADR damping scales cleanly
            func=s6.wheel_max_speed_reset, mode="reset",
            params={"mode": str(wa.get("mode", "damping")),
                    "steps_per_iter": int(wa.get("steps_per_iter", 24)),
                    "anneal_iters": int(wa.get("anneal_iters", 350)),
                    "w_start": min(float(wa.get("w_start", w_cap)), w_cap),
                    "w_lo_end": min(float(wa.get("w_lo_end", 33.0)), w_cap),
                    "w_hi_end": min(float(wa.get("w_hi_end", w_cap)), w_cap)})
    lat_cfg = S.get("latency") or {}
    if lat_cfg.get("enabled"):
        from xterra_loco.mjlab.tasks.velocity.mdp import adr
        from .e2e_env_cfg import _DELAY_TERMS
        for name in _DELAY_TERMS:
            t = cfg.observations["actor"].terms[name]
            cfg.observations["actor"].terms[name] = dataclasses.replace(t, func=adr.obs_delayed(t.func, name))
        robot = cfg.scene.entities["robot"]
        acts = []
        for a in robot.articulation.actuators:
            is_wheel = any("wheel" in e for e in a.target_names_expr)
            acts.append(dataclasses.replace(a, delay_min_lag=0 if is_wheel else 1, delay_max_lag=dt.LAG_CAPACITY,
                                            delay_hold_prob=1.0, delay_update_period=0))
        robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))
        lo_ms = float(lat_cfg.get("min_ms", 25.0))
        hi_ms = float(lat_cfg.get("max_ms", 25.0))
        if "xt_adr_sample" in cfg.events:
            ae = cfg.events["xt_adr_sample"]
            dims = {**ae.params["dims"],
                    "loop_latency_ms": {"nominal": 20.0, "lim_lo": 20.0, "lim_hi": max(25.0, hi_ms), "delta": 5.0,
                                        "fixed": True, "init_lo": lo_ms, "init_hi": hi_ms}}
            cfg.events["xt_adr_sample"] = dataclasses.replace(ae, params={**ae.params, "dims": dims})
            if "xt_adr" in cfg.curriculum:
                ac = cfg.curriculum["xt_adr"]
                cfg.curriculum["xt_adr"] = dataclasses.replace(ac, params={**ac.params, "dims": dims})
        cfg.events["loop_latency"] = EventTermCfg(
            func=dt.loop_latency_reset, mode="reset",
            params={"p_nominal": float(lat_cfg.get("p_nominal", 0.45)),
                    "obs_prob": float(lat_cfg.get("obs_prob", 0.70)),
                    "exact_obs_20ms": bool(lat_cfg.get("exact_obs_20ms", False))})
        cfg.curriculum["loop_latency"] = CurriculumTermCfg(func=dt.loop_latency_log, params={})
    # ---- doc 2.B: rewards ----
    R = cfg.rewards
    if S.get("extra_self_clearance") and "self_clearance" in R:
        sc_t = R["self_clearance"]
        R["self_clearance"] = dataclasses.replace(sc_t, params={**sc_t.params, "extra_pairs": True})
    st = S.get("stumble") or {}
    if st:
        t = R["stumble_reflex"]
        R["stumble_reflex"] = RewardTermCfg(   # same key, same (first) position: the ride gate reads its windows
            func=s6.stumble_reflex6, weight=float(st.get("weight", t.weight)),
            params={**t.params, "frames": int(st.get("frames", 1)),
                    "rear_anticipation": bool(st.get("rear_anticipation", True))})
    td = S.get("thigh_drive") or {}
    if float(td.get("weight", 0.0)) > 0:
        R["thigh_drive"] = RewardTermCfg(func=dt.thigh_drive, weight=abs(float(td["weight"])),
                                         params={"cap": float(td["cap"]), "gate_v": float(C.WHEEL_ROLL_LIMIT)})
    sq = S.get("sustained_torque") or {}
    if float(sq.get("weight", 0.0)) != 0:
        R["sustained_torque"] = RewardTermCfg(func=s6.sustained_torque_rms, weight=-abs(float(sq["weight"])),
                                              params={"frac": float(sq["frac"]), "window_s": float(sq.get("window_s", 5.0))})
    if S.get("progress_weight") is not None and "track_lin_vel_x_progress" in R:
        R["track_lin_vel_x_progress"] = dataclasses.replace(
            R["track_lin_vel_x_progress"], weight=float(S["progress_weight"]))
    if S.get("stroke_weight") is not None and "stroke_headroom" in R:
        R["stroke_headroom"] = dataclasses.replace(
            R["stroke_headroom"], weight=float(S["stroke_weight"]))
    if S.get("joint_pos_s_min") is not None and "joint_pos_penalty" in R:
        jp = R["joint_pos_penalty"]
        R["joint_pos_penalty"] = dataclasses.replace(
            jp, params={**jp.params, "s_min": float(S["joint_pos_s_min"])})
    if S.get("x_track_k") is not None and "track_lin_vel_x_exp" in R:
        tx = R["track_lin_vel_x_exp"]
        R["track_lin_vel_x_exp"] = dataclasses.replace(
            tx, params={**tx.params, "k": float(S["x_track_k"])})
    if S.get("drag_scale") is not None:
        ds = float(S["drag_scale"])
        for dname in ("action_rate_l2", "smoothness_legs"):
            if dname in R:
                R[dname] = dataclasses.replace(R[dname], weight=float(R[dname].weight) * ds)
    if wa_shift:
        shift_specs = {
            "joint_pos_penalty": {"v_lo": (3.0, v_lo_end), "v_hi": (float(C.WHEEL_ROLL_LIMIT), v0_end)},
            "track_lin_vel_x_exp": {"v0": (float(C.WHEEL_ROLL_LIMIT), v0_end)},
            "track_lin_vel_x_wide": {"v0": (float(C.WHEEL_ROLL_LIMIT), v0_end)},
            "diagonal_pair_gait": {"v0": (float(C.WHEEL_ROLL_LIMIT), v0_end)},
            "thigh_drive": {"gate_v": (float(C.WHEEL_ROLL_LIMIT), v0_end)},
            "stroke_headroom": {"v0": (float(C.WHEEL_ROLL_LIMIT), v0_end),
                                "v_wheel_target": (3.0, vw_end)},
        }
        for name, shifts in shift_specs.items():
            if name not in R:
                continue
            t = R[name]
            if t.func is dt.slope_scaled:
                R[name] = RewardTermCfg(
                    func=dt.slope_scaled, weight=t.weight,
                    params={**t.params, "shift_inner": t.params["inner"], "wheel_shifts": shifts,
                            "inner": s6.wheel_gate_shift})
            else:
                R[name] = RewardTermCfg(
                    func=s6.wheel_gate_shift, weight=t.weight,
                    params={**t.params, "shift_inner": t.func, "wheel_shifts": shifts})
    ir = S.get("impact_relax") or {}
    if ir:
        for name in ir["terms"]:
            if name not in R:
                continue   # e.g. thigh_drive when off
            t = R[name]
            relax_params = {**t.params, "inner": t.func, "relax_sensor": "wheels_edge_contact",
                            "relax_hold_s": float(ir["hold_s"]), "relax_scale": float(ir["scale"]),
                            "relax_force_min": 30.0, "relax_tilt_deg": 45.0,
                            "relax_v_gate": float(C.WHEEL_ROLL_LIMIT)}
            if wa_shift:
                relax_params["relax_v_gate_end"] = v0_end
            R[name] = RewardTermCfg(func=s6.impact_speed_relax, weight=t.weight, params=relax_params)
    assert list(R)[0] == "stumble_reflex"
