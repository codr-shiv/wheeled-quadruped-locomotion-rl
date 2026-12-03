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
    if play:
        return
    names = list(gen.sub_terrains)
    if om.get("enabled") and float(om.get("row_mix", 0.0)) > 0 and "terrain_levels" in cfg.curriculum:
        cols = tuple(names.index(n) for n in om.get("mix_cols", BOX_COLS))
        cl = cfg.curriculum["terrain_levels"]
        cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=s6.terrain_levels_box_mix,
            params={"command_name": cl.params.get("command_name", "twist"), "frac": float(om["row_mix"]),
                    "row_lo": int(om.get("row_lo", 7)), "cols": cols})
    # ---- corner payload share ----
    if S.get("corner_lane") is not None:
        bi = cfg.events["base_inertia"]
        cfg.events["base_inertia"] = dataclasses.replace(bi, params={**bi.params, "corner_frac": float(S["corner_lane"])})
    # ---- doc 2.A.1-2: dash episodes + speed lane (ACS floors per lane) ----
    d = S.get("dash") or {}
    lane = S.get("lane") or {}
    lane_lo = float(lane.get("lo", 5.0))
    dash_lo = float(S["dash_lane_lo"]) if S.get("dash_lane_lo") is not None else float(d.get("lo", lane_lo))
    s6.upgrade_to_speed6_command_cfg(cfg, lane_share=float(lane.get("share", 0.0)), lane_lo=lane_lo, dash_lo=dash_lo)
    if float(d.get("p", 0.0)) > 0:
        cfg.events["dash_reset"] = EventTermCfg(   # appended: runs after reset_base and tilt_gravity
            func=s6.dash_reset, mode="reset",
            params={"p": float(d["p"]), "back": float(d.get("back", 3.0)), "yaw": float(d.get("yaw", 0.1)),
                    "column": d.get("column", "flat")})
    gp = S.get("gap") or {}
    if float(gp.get("share", 0.0)) > 0:   # wheel34 plan A: instant command steps exempt from ACS
        cfg.commands["twist"].gap_share = float(gp["share"])
    # ---- doc 2.B: rewards ----
    R = cfg.rewards
    if S.get("progress_norm") is not None and "track_lin_vel_x_progress" in R:   # plan A: before impact_relax wraps it
        t = R["track_lin_vel_x_progress"]
        R["track_lin_vel_x_progress"] = dataclasses.replace(t, params={**t.params, "norm": float(S["progress_norm"])})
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
    tl = S.get("thigh_legs") or {}
    if float(tl.get("weight", 0.0)) > 0:   # wheel34 plan B: per-leg thigh drive (rear x2), same key -> impact_relax wraps it
        R["thigh_drive"] = RewardTermCfg(func=s6.thigh_drive_legs, weight=abs(float(tl["weight"])),
                                         params={"cap": float(tl["cap"]), "gate_v": float(C.WHEEL_ROLL_LIMIT),
                                                 "weights": tuple(float(x) for x in tl.get("weights", (1, 1, 2, 2)))})
    kw = S.get("knee_wall") or {}
    if float(kw.get("weight", 0.0)) != 0:   # plan B: calf speed past thr x its zero-torque speed
        R["knee_wall"] = RewardTermCfg(func=s6.knee_wall, weight=-abs(float(kw["weight"])),
                                       params={"thr": float(kw["thr"]), "gate_v": float(C.WHEEL_ROLL_LIMIT)})
    sm = S.get("sweep_match") or {}
    if float(sm.get("weight", 0.0)) > 0:   # plan B2: grounded wheels roll at their rim speed (no braking)
        R["sweep_match"] = RewardTermCfg(func=s6.sweep_match, weight=abs(float(sm["weight"])),
                                         params={"sensor_name": "wheels_ground_contact", "sigma": float(sm["sigma"]),
                                                 "gate_v": float(C.WHEEL_ROLL_LIMIT)})
    sq = S.get("sustained_torque") or {}
    if float(sq.get("weight", 0.0)) != 0:
        R["sustained_torque"] = RewardTermCfg(func=s6.sustained_torque_rms, weight=-abs(float(sq["weight"])),
                                              params={"frac": float(sq["frac"]), "window_s": float(sq.get("window_s", 5.0))})
    ir = S.get("impact_relax") or {}
    if ir:
        for name in ir["terms"]:
            if name not in R:
                continue   # e.g. thigh_drive when off
            t = R[name]
            R[name] = RewardTermCfg(
                func=s6.impact_speed_relax, weight=t.weight,
                params={**t.params, "inner": t.func, "relax_sensor": "wheels_edge_contact",
                        "relax_hold_s": float(ir["hold_s"]), "relax_scale": float(ir["scale"]),
                        "relax_force_min": 30.0, "relax_tilt_deg": 45.0, "relax_v_gate": float(C.WHEEL_ROLL_LIMIT)})
    assert list(R)[0] == "stumble_reflex"
