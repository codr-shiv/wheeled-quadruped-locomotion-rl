"""dhav1w ``sprint v3`` env: 50 Hz policy (PS), gait / launch / turn / drift fixes.

Registered as ``xTerra-Mjlab-Velocity-SprintV3-Dhav1w`` (PPO + symmetry +
velocity estimator, ``rl_cfg.dhav1w_sprint_v3_ppo_runner_cfg``). Trained FROM
SCRATCH. Robot model, motor limits, PD gains, action scales, the 50 Hz policy
rate (PS: "Policy will run at 50Hz") and the 360-in/16-out contract are
untouched.

Changes vs SprintV2 (see mdp/sprint_v3.py for the measured reason each exists):

1. Episodes 16 -> 20 s with 10 s command segments (the PS's 100 m dash from
   standing takes ~18-20 s), terrain border 50 -> 150 m (at 7 m/s a robot near
   the grid edge drove off the 50 m border inside one episode -> spurious
   high-speed "falls").
2. Command: SprintV3Command lanes -- 20% instant launches, 15% instant jumps,
   8% stick releases, 10% turn lane, 40% straight lane with RAW zero yaw;
   heading-controlled share 0.8 -> 0.4; at-cap 25 -> 35%; low-speed 15%.
3. Rewards: stance_width, wheel_clearance, joint_stop_proximity, calf and
   hip/thigh overspeed, low_speed_linear, speed_beyond_rolling,
   stopping_speed, heading_hold, straight_line_bias, track_ang_vel_z_lin;
   lateral/yaw kernels widened (0.1-0.25 -> 0.3-0.5 / 0.3-0.8).
4. Payload 0-12 kg on the REAL 8.08 kg trunk (25% unloaded). PS: "the
   robot's COM could easily vary with at least +-7 cm in x & y and +14 cm in
   z" -- the WHOLE ROBOT's COM. The trunk-COM offset that does that with a
   10 kg payload (trunk 18.08 of 32.91 kg) is +-12.8 cm / +25.5 cm (measured:
   whole-robot COM +7.0 / +14.1 cm). ``payload_disturbance_ramp`` widens the
   band from SprintV2's level to that, and the push to ~250 N x 0.1 s, one ramp
   at a time with the speed cap.
5. Friction (0.04, 1.5) -> (0.2, 1.25): very slippery worlds cost top speed and
   very grippy ones teach edge-gripping that does not transfer.
6. Terrain adds discrete 2-10 cm obstacles (the PS's 10 cm requirement;
   taller than the 8.6 cm wheel radius, so the leg must lift).
7. Falls: + bad_orientation at 70 deg, the PS's fall definition.
8. Self-collision ON: robot geoms conaffinity 0 -> 1, matching the evaluator's
   dhav1w.xml (training cfg had robot-robot contact disabled). Penalised two
   ways: ``self_collision`` (lower-leg segment distance < 0.20 m, a gradient
   before contact) and ``self_contact`` (actual leg contacts, sensor). Costs
   ~12% throughput (4.7 -> 5.25 s/iteration at 4096 x 48).
9. ``coordinated_stroke`` (team's run-12/14 form): grounded wheels' backward
   hub speed relative to the body, once the body is past rolling speed.
10. Gyro bias: the actor's base_ang_vel carries a constant per-episode bias
   (+-0.01 rad/s per axis), the zero-rate offset a real IMU keeps; noise alone
   averages out, a bias does not (training only, not in play/eval).
"""

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gp
from xterra_loco.mjlab.tasks.velocity.mdp import sprint_v3 as v3
from xterra_loco.mjlab.tasks.velocity.mdp.sprint import RampedVelocityCommandCfg

from .sprint_v2_env_cfg import dhav1w_sprint_v2_env_cfg

DECIMATION = 4  # PS: "Policy will run at 50Hz" (4 x 5 ms). The submission uses this.
PAYLOAD_KG = (0.0, 12.0)
PAYLOAD_ZERO_FRAC = 0.25


def dhav1w_sprint_v3_env_cfg(play: bool = False, decimation: int = DECIMATION) -> ManagerBasedRlEnvCfg:
    """``decimation=2`` (100 Hz) is the EXPERIMENT variant (SprintV3-D2); the PS
    runs the policy at 50 Hz, so a submission must come from decimation 4.
    At 2: contact histories follow the decimation, action-rate/smoothness
    weights x2 (a smooth signal's per-second penalty falls ~4x at 100 Hz,
    white exploration noise's does not change), curriculum step-count
    constants x2 (same simulated time)."""
    cfg = dhav1w_sprint_v2_env_cfg(play=play)
    smooth_scale = {4: 1.0, 2: 2.0}[decimation]
    steps_scale = 4 // decimation

    # ---- 1. 50 Hz policy; dash-length episodes; no running off the world ----
    cfg.episode_length_s = 20.0
    cfg.scene.terrain.terrain_generator = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    cfg.scene.terrain.terrain_generator.border_width = 150.0 if not play else 10.0
    cfg.decimation = decimation
    for s in cfg.scene.sensors or ():
        if getattr(s, "history_length", 0) == 4:
            s.history_length = decimation
    for name in ("action_rate", "smoothness", "wheel_action_rate", "wheel_action_smoothness"):
        if name in cfg.rewards:
            cfg.rewards[name].weight *= smooth_scale

    # ---- 2. command lanes ----
    old = cfg.commands["twist"]
    assert isinstance(old, RampedVelocityCommandCfg)
    twist = v3.SprintV3CommandCfg(**{f.name: getattr(old, f.name) for f in dataclasses.fields(old)})
    cfg.commands["twist"] = twist

    # ---- 8. self-collision ON (matches the evaluator's dhav1w.xml) ----
    # xTerra's training collision cfg sets contype=1, conaffinity=0 on every
    # robot geom, so robot-robot pairs never collide in mjlab; dhav1w.xml (the
    # evaluator / sim2sim model) uses contype=conaffinity=1, where they do
    # (FL_wheel|RL_wheel at 6 m/s, model_9999). conaffinity -> 1 makes training
    # collide them too. MuJoCo still filters parent-child pairs. Nothing else in
    # the collision cfg (friction, condim, solimp, priority) changes.
    robot = copy.deepcopy(cfg.scene.entities["robot"])
    robot.collisions = tuple(dataclasses.replace(c, conaffinity=1) for c in robot.collisions)
    cfg.scene.entities["robot"] = robot
    leg_geoms = (".*_hip_collision", ".*_thigh_collision.*", ".*_calf_collision.*",
                 ".*_wheel_collision")
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (ContactSensorCfg(
        name="self_contact",
        primary=ContactMatch(mode="geom", pattern=leg_geoms, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=decimation,
    ),)

    # ---- 7. PS fall definition ----
    cfg.terminations["bad_orientation"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})

    # ---- 3. rewards ----
    R = cfg.rewards
    R["track_lin_vel_y"].weight = 1.5
    R["track_lin_vel_y"].params = {**R["track_lin_vel_y"].params, "std_min": 0.3, "std_max": 0.5}
    R["track_ang_vel_z"].weight = 1.5
    R["track_ang_vel_z"].params = {**R["track_ang_vel_z"].params, "std_min": 0.3, "std_max": 0.8}
    R["track_lin_vel_y_lin"].weight = 1.2
    tw = {"command_name": "twist"}
    R["track_ang_vel_z_lin"] = RewardTermCfg(func=v3.track_ang_vel_z_lin, weight=3.0,
                                             params={**tw, "scale": 1.0})
    R["low_speed_linear"] = RewardTermCfg(func=v3.low_speed_linear, weight=3.0, params=dict(tw))
    R["speed_beyond_rolling"] = RewardTermCfg(func=v3.speed_beyond_rolling, weight=2.0,
                                              params=dict(tw))
    R["stance_width"] = RewardTermCfg(func=v3.stance_width, weight=-4.0,
                                      params={"near_m": 0.30, "far_m": 0.55})
    R["wheel_clearance"] = RewardTermCfg(func=v3.wheel_clearance, weight=-4.0,
                                         params={"min_m": 0.25})
    R["self_collision"] = RewardTermCfg(func=v3.self_collision_proximity, weight=-4.0,
                                        params={"min_m": 0.20})
    R["self_contact"] = RewardTermCfg(func=gp.undesired_contacts, weight=-1.0,
                                      params={"sensor_name": "self_contact", "threshold": 1.0})
    R["stride_air_time"] = RewardTermCfg(func=v3.stride_air_time, weight=0.5, params=dict(tw))
    R["coordinated_stroke"] = RewardTermCfg(func=v3.coordinated_stroke, weight=3.0,
                                            params=dict(tw))
    # largest positive term: forward progress of the WHOLE-BODY centre of mass
    R["com_forward_progress"] = RewardTermCfg(func=v3.com_forward_progress, weight=4.0,
                                              params=dict(tw))
    R["com_off_direction"] = RewardTermCfg(func=v3.com_off_direction, weight=-1.0,
                                           params=dict(tw))
    R["joint_stop_proximity"] = RewardTermCfg(func=v3.joint_stop_proximity, weight=-5.0,
                                              params={"margin": 0.1})
    R["calf_overspeed"] = RewardTermCfg(func=v3.joint_overspeed, weight=-2.0,
                                        params={"frac": 0.9, "which": "calf"})
    R["hip_thigh_overspeed"] = RewardTermCfg(func=v3.joint_overspeed, weight=-2.0,
                                             params={"frac": 0.9, "which": "hip_thigh"})
    R["cost_of_transport"] = RewardTermCfg(func=v3.cost_of_transport, weight=-0.4,
                                           params=dict(tw))
    R["stopping_speed"] = RewardTermCfg(func=v3.stopping_speed, weight=-1.0, params=dict(tw))
    R["heading_hold"] = RewardTermCfg(func=v3.heading_hold, weight=-2.0, params=dict(tw))
    R["straight_line_bias"] = RewardTermCfg(func=v3.straight_line_bias, weight=2.5,
                                            params=dict(tw))

    # anti-skating penalties relaxed from 0.5 -> 1.5 m/s commands: strokes are
    # never discouraged while moving (a policy taught to "just roll" at low
    # speed learns strokes are risky and stalls at the 3.44 m/s rolling
    # ceiling, as SprintV2 did on flat); full strength only standing/crawling
    for name, inner, relax in (("wheel_air_dwell", "wheel_air_dwell", 0.9),
                               ("wheel_contact_cycles", "wheel_touchdown_rate", 0.9),
                               ("joint_pos_penalty", "joint_pos_penalty", 0.8),
                               ("joint_deviation_hip", "joint_deviation_l1", 0.5),
                               ("ground_reaction_force_moving",
                                "ground_reaction_force_when_moving", 0.5)):
        t = R[name]
        assert getattr(t.func, "__name__", "") == inner, (name, t.func)
        t.params = {**t.params, "inner": inner, "relax": relax, "gate": (0.5, 1.5)}
        t.func = v3.speed_relaxed

    # ---- 4/5. payload, friction (push + COM band are ramped below) ----
    E = cfg.events
    if "base_inertia" in E:
        E["base_inertia"].params = {
            **E["base_inertia"].params,
            "alpha_range": v3.payload_alpha_range(*PAYLOAD_KG),
            "zero_frac": PAYLOAD_ZERO_FRAC,
        }
    if "foot_friction" in E:
        E["foot_friction"].params = {**E["foot_friction"].params, "ranges": (0.2, 1.25)}

    # ---- 6. terrain: + discrete obstacles (2 -> 10 cm with difficulty) ----
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    subs = dict(gen.sub_terrains)
    subs["flat"].proportion = 0.35
    subs["random_rough"].proportion = 0.45
    subs["obstacles"] = HfDiscreteObstaclesTerrainCfg(
        proportion=0.20,
        obstacle_height_mode="fixed",
        obstacle_width_range=(0.3, 1.2),
        obstacle_height_range=(0.02, 0.10),
        num_obstacles=40,
        platform_width=2.0,
        horizontal_scale=0.1,
    )
    gen.sub_terrains = subs
    cfg.scene.terrain.terrain_generator = gen

    if play:
        for k in ("launch_step_frac", "step_segment_frac", "stop_frac", "turn_lane_frac",
                  "straight_lane_frac"):
            setattr(twist, k, 0.0)
        return cfg

    # ---- 10. gyro bias (training only): +-0.01 rad/s per axis, per episode ----
    ang = cfg.observations["actor"].terms["base_ang_vel"]
    ang.func = v3.biased_gyro
    ang.params = {**ang.params, "bias": 0.01}

    twist.rel_heading_envs = 0.4
    twist.hold_heading_frac = 0.5
    twist.rel_atcap_envs = 0.35
    twist.rel_lowspeed_envs = 0.15

    # ---- curricula: speed cap (step-count constants doubled for 100 Hz) ----
    sp = cfg.curriculum["sprint"]
    sp.params = {**sp.params, "fall_bar": 0.08, "cooldown_steps": 2400 * steps_scale,
                 "min_band_steps": 2000.0 * steps_scale}
    twist.resampling_time_range = (10.0, 10.0)
    cfg.curriculum["robust"] = CurriculumTermCfg(
        func=v3.payload_disturbance_ramp,
        params={"command_name": "twist", "cooldown_steps": 2400 * steps_scale,
                # whole-robot COM +-7 / +14 cm with 10 kg (PS) <- trunk offsets
                "com_xy_end": 0.128, "com_z_top_end": 0.255})
    return cfg
