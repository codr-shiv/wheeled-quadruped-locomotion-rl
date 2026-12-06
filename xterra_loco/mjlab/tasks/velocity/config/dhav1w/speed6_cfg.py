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
    # ---- doc 2.A.5: tall boxes on boxes_c / boxes_d (terrain geometry, same grid) ----
    om = S.get("obstacle_mix") or {}
    gen = cfg.scene.terrain.terrain_generator
    if om.get("enabled"):
        for name in om.get("height_cols", ("boxes_c", "boxes_d")):
            gen.sub_terrains[name] = dataclasses.replace(gen.sub_terrains[name],
                                                         box_height_range=tuple(float(x) for x in om["heights"]))
    # ---- stage 4B (E75, REPRODUCE_SX_TO_C75.md 4B.1): 3D pyramid slopes <= max_deg (terrain geometry) ----
    sl = S.get("slope_terrain") or {}
    if sl.get("enabled"):
        import math
        from mjlab.terrains import HfPyramidSlopedTerrainCfg
        for name, share in (sl.get("shares") or {}).items():
            gen.sub_terrains[name] = dataclasses.replace(gen.sub_terrains[name], proportion=float(share))
        tan = math.tan(math.radians(float(sl.get("max_deg", 25.0))))
        for name, inv, key in (("slope_up", True, "slope_up_share"), ("slope_down", False, "slope_down_share")):
            gen.sub_terrains[name] = HfPyramidSlopedTerrainCfg(
                proportion=float(sl[key]), slope_range=(0.0, tan), platform_width=float(sl.get("platform_m", 2.0)),
                inverted=inv, horizontal_scale=float(sl.get("horizontal_scale", 0.2)))
    slope_cols = tuple(i for i, n in enumerate(gen.sub_terrains) if n.startswith("slope"))
    box_cols = tuple(i for i, n in enumerate(gen.sub_terrains) if n in BOX_COLS)
    # ---- stage 4B: exact 20 ms sensor delay (actor sensor terms delayed; actuator lag buffers set per episode) ----
    la = S.get("latency") or {}
    if la.get("enabled"):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import _DELAY_TERMS
        from xterra_loco.mjlab.tasks.velocity.mdp import adr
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
    # ---- stage 4B: extra self-clearance pairs (left-right calves / wheel-calf, same-side wheel-hip) ----
    if S.get("extra_self_clearance") and "self_clearance" in cfg.rewards:
        sc = cfg.rewards["self_clearance"]
        cfg.rewards["self_clearance"] = dataclasses.replace(sc, params={**sc.params, "extra_pairs": True})
    if S.get("self_clearance_weight") is not None and "self_clearance" in cfg.rewards:
        cfg.rewards["self_clearance"] = dataclasses.replace(cfg.rewards["self_clearance"],
                                                            weight=-abs(float(S["self_clearance_weight"])))
    wa = S.get("wheel_adapt") or {}
    if wa.get("enabled"):
        w_cap = float(C.WHEEL_MAX_SPEED)
        cfg.events["wheel_max_speed"] = EventTermCfg(   # registered for both train & play so wheel physics match
            func=s6.wheel_max_speed_reset, mode="reset",
            params={"mode": str(wa.get("mode", "damping")),
                    "steps_per_iter": int(wa.get("steps_per_iter", 24)),
                    "anneal_iters": int(wa.get("anneal_iters", 350)),
                    "w_start": min(float(wa.get("w_start", w_cap)), w_cap),
                    "w_lo_end": min(float(wa.get("w_lo_end", 33.0)), w_cap),
                    "w_hi_end": min(float(wa.get("w_hi_end", w_cap)), w_cap),
                    "w_bias": float(wa.get("bias", 1.0))})
    if play:
        return
    names = list(gen.sub_terrains)
    if om.get("enabled") and float(om.get("row_mix", 0.0)) > 0 and "terrain_levels" in cfg.curriculum:
        cols = tuple(names.index(n) for n in om.get("mix_cols", BOX_COLS))
        cl = cfg.curriculum["terrain_levels"]
        mix = {"command_name": cl.params.get("command_name", "twist"), "frac": float(om["row_mix"]),
               "row_lo": int(om.get("row_lo", 7)), "cols": cols}
        if sl.get("enabled") and float(sl.get("row_mix", 0.0)) > 0:   # stage 4B: steep slope rows
            mix.update(slope_cols=slope_cols, slope_frac=float(sl["row_mix"]), slope_row_lo=int(sl.get("row_lo", 6)))
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=s6.terrain_levels_box_mix, params=mix)
    if slope_cols and "tilt_gravity" in cfg.events:   # geometric slopes are never also tilted by gravity
        tg = cfg.events["tilt_gravity"]
        cfg.events["tilt_gravity"] = dataclasses.replace(
            tg, params={**tg.params, "skip_cols": slope_cols, "low_mu_frac": float(sl.get("low_mu_frac", 0.0))})
    # ---- corner payload share ----
    if S.get("corner_lane") is not None:
        bi = cfg.events["base_inertia"]
        cfg.events["base_inertia"] = dataclasses.replace(bi, params={**bi.params, "corner_frac": float(S["corner_lane"])})
    # ---- doc 2.A.1-2: dash episodes + speed lane (ACS floors per lane) ----
    wa_shift = bool(wa.get("enabled") and wa.get("shift_gates"))
    v0_end = float(wa.get("v0_end", C.WHEEL_ROLL_LIMIT))
    v_lo_end = float(wa.get("v_lo_end", 3.0))
    vw_end = float(wa.get("v_wheel_target_end", 3.0))
    d = S.get("dash") or {}
    lane = S.get("lane") or {}
    lane_lo = float(lane.get("lo", 5.0))
    dash_lo = float(S["dash_lane_lo"]) if S.get("dash_lane_lo") is not None else float(d.get("lo", lane_lo))
    ed = (S.get("edge") or {}) if (S.get("edge") or {}).get("enabled") else {}
    ln = (S.get("launch") or {}) if (S.get("launch") or {}).get("enabled") else {}
    if float(ed.get("dash_tilt_keep_p", 0.0)) != 0.0:
        raise ValueError("edge.dash_tilt_keep_p is not used (stage 4B keeps it 0.0)")
    # r75 (ROBUST_NO_SPEED_LOSS_PLAN.md): downhill braking lane (edge.mid_brake_p + brake block), edge-box lane only
    # for moving robots (edge.box_min_v), gap lane on named columns (gap block). Absent = E75 / earlier behaviour.
    gp = (S.get("gap") or {}) if (S.get("gap") or {}).get("enabled") else {}
    if gp:
        names = list(gen.sub_terrains)
        gp = {**gp, "cols": tuple(names.index(c) for c in gp.get("cols", ("flat", "random_rough")))}
    # r75r yaw-at-speed lane: the edge lane's turn / diagonal / compound commands on the named columns (default: boxes)
    lane_cols = (tuple(i for i, n in enumerate(gen.sub_terrains) if n in ed["lane_cols"]) if ed.get("lane_cols")
                 else box_cols)
    s6.upgrade_to_speed6_command_cfg(cfg, lane_share=float(lane.get("share", 0.0)), lane_lo=lane_lo,
                                     dash_lo=dash_lo, acs_floor_end=v0_end if wa_shift else None,
                                     edge_box_share=float(ed.get("box_share", 0.0)), edge_box_cols=lane_cols,
                                     edge_slope_share=float(ed.get("slope_share", 0.0)), edge_slope_cols=slope_cols,
                                     mid_brake_p=float(ed.get("mid_brake_p", 0.0)),
                                     launch_share=float(ln.get("share", 0.0)), launch_lo=float(ln.get("lo", 3.0)),
                                     launch_rest_v=float(ln.get("rest_v", 0.5)), brake=S.get("brake") or {},
                                     edge_box_min_v=float(ed.get("box_min_v", 0.0)), gap=gp)
    if gp and not ln:   # gap lane share in the training log (same flag as the launch lane)
        cfg.curriculum["launch"] = CurriculumTermCfg(func=s6.launch_log, params={})
    if ln:   # optional launch lane: launch-lane share in the training log
        cfg.curriculum["launch"] = CurriculumTermCfg(func=s6.launch_log, params={})
    if float(d.get("p", 0.0)) > 0:
        cfg.events["dash_reset"] = EventTermCfg(   # appended: runs after reset_base and tilt_gravity
            func=s6.dash_reset, mode="reset",
            params={"p": float(d["p"]), "back": float(d.get("back", 3.0)), "yaw": float(d.get("yaw", 0.1)),
                    "column": d.get("column", "flat")})
    if ed:   # stage 4B: random spawn yaw on box / slope tiles (after dash_reset)
        cfg.events["edge_reset"] = EventTermCfg(
            func=s6.edge_reset, mode="reset",
            params={"box_cols": box_cols, "slope_cols": slope_cols, "box_yaw_p": float(ed.get("box_yaw_p", 0.0)),
                    "slope_yaw_p": float(ed.get("slope_yaw_p", 0.0))})
    if la.get("enabled"):   # stage 4B: loop latency fixed at 20 ms, sampled with the ADR dims, split per episode
        lo_ms, hi_ms = float(la.get("min_ms", 20.0)), float(la.get("max_ms", 20.0))
        dim = {"nominal": 20.0, "lim_lo": 20.0, "lim_hi": max(25.0, hi_ms), "delta": 5.0, "fixed": True,
               "init_lo": lo_ms, "init_hi": hi_ms}
        seen = set()
        for key, store in (("xt_adr_sample", cfg.events), ("xt_adr", cfg.curriculum)):
            if key in store and id(store[key].params["dims"]) not in seen:
                seen.add(id(store[key].params["dims"]))
                store[key].params["dims"]["loop_latency_ms"] = dict(dim)
        cfg.events["loop_latency"] = EventTermCfg(
            func=dt.loop_latency_reset, mode="reset",
            params={"p_nominal": float(la.get("p_nominal", 0.5)), "obs_prob": float(la.get("obs_prob", 1.0)),
                    "exact_obs_20ms": bool(la.get("exact_obs_20ms", False))})
        cfg.curriculum["loop_latency"] = CurriculumTermCfg(func=dt.loop_latency_log, params={})
    # ---- doc 2.B: rewards ----
    R = cfg.rewards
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
                            "relax_hold_s": float(ir["hold_s"]),
                            "relax_scale": float((ir.get("scale_by_term") or {}).get(name, ir["scale"])),
                            "relax_force_min": 30.0, "relax_tilt_deg": 45.0,
                            "relax_v_gate": float(C.WHEEL_ROLL_LIMIT)}
            if wa_shift:
                relax_params["relax_v_gate_end"] = v0_end
            R[name] = RewardTermCfg(func=s6.impact_speed_relax, weight=t.weight, params=relax_params)
    assert list(R)[0] == "stumble_reflex"
