"""dhav1w B0: the PS-complete task of MASTER_PLAN.md §5, with two stages.

* ``stage="B1"``: the rolling baseline. Every stock reward term at its stock
  weight (it gave 3.21 m/s and 0 falls in R1b), plus an alive bonus, the CoT
  term and a leg-power term, on the PS envelope: 60 deg tilt and self-contact
  terminations, -1..+12.7 kg payload with the trunk COM moved +-7.5 cm (x, y) and
  -3..+15 cm (z) per episode, pushes ramped to 1.2 m/s, friction 0.3-1.2, flat +
  rough (<= 10 cm) + obstacle (<= 10 cm) tiles. The COM band and the push force
  (250 N x 0.1 s, as a force) ramp to the PS envelope over 1500 iterations. Ladder
  0.5 -> 3.5 m/s (3.0 on rough tiles).
* ``stage="G2"``: B1 + the gait regime (§5.3) above 3.1-3.4 m/s commanded:
  the terms that tax a stroke are faded out, and the stroke reward, the
  longitudinal grip penalty, an impact cap and a torque-margin guard come in.
  Ladder floor 3.0, up to 6.0 m/s. Warm-starts from a B1 checkpoint.

Observation and action contracts are E2's (360-d actor = 6 x 60, 16 actions),
so B1 and G2 checkpoints load into each other and into the stock exporter.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import AXLE_SITES
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    _HIGHSPEED_TERRAIN_CFG,
    _STANCE_HEIGHT_M,
    dhav1w_phase1_highspeed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_baseline_e2_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import b0
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import tracking_gated_speed_levels
from xterra_loco.mjlab.tasks.velocity.mdp.r1 import r1_diagnostics, speed_scaled

TOP_SPEED = 6.0
"""G2's top rung. The tracking kernels and caps are sized for it in BOTH stages,
so the rolling band (<= 3.5 m/s) is scored identically in B1 and G2 and G2's
rolling-band regression check compares like with like."""

B1_LADDER = (0.5, 1.0, 2.0, 3.0, 3.5)
G2_LADDER = (0.5, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)

_AXLES = SceneEntityCfg("robot", site_names=AXLE_SITES)

# Trunk-body COM offset bands [m]: R1b's band (start of the B1 ramp) and the PS
# envelope (+-7 cm x/y, +14 cm z, with margin).
_COM_XY_START, _COM_XY_END = (-0.025, 0.025), (-0.075, 0.075)
_COM_Z_START, _COM_Z_END = (-0.03, 0.10), (-0.03, 0.15)
_RAMP_STEPS = 24 * int(os.environ.get("XT_RAMP_ITERS", "1500"))   # fastest push/COM ramp, env steps
"""Push and COM ramps reach the PS envelope after 1500 iterations x 24 steps.
The first B1 probe ramped over 1000 and its survival slid as the ramps rose."""

# G2 gait-regime scales for stock terms (1.0 = unchanged). Every term not listed
# keeps 1.0 in both regimes. MASTER_PLAN.md E3: these are the terms that tax the
# pose deviation, vertical motion, pitch and fast leg motion a stroke needs.
_G2_GAIT_SCALE = {
    "action_rate": 0.25,
    "smoothness": 0.25,
    "joint_pos_penalty": 0.0,
    "lin_vel_z": 0.0,
    "ang_vel_xy": 0.0,
    "ground_reaction_force_moving": 0.0,
    "wheel_air_dwell": 0.0,
    "wheel_contact_cycles": 0.0,
    "soft_landing": 0.0,
    "flat_orientation": 0.0,  # -> tilt_beyond (free inside +-25 deg)
    "base_height": 0.0,       # -> height_band (+-8 cm)
}


def dhav1w_b0_env_cfg(stage: str = "B1", play: bool = False) -> ManagerBasedRlEnvCfg:
    if stage not in ("B1", "G2"):
        raise ValueError(f"stage must be B1 or G2, got {stage!r}")
    g2 = stage == "G2"
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    cfg.episode_length_s = 20.0

    # ---------------------------------------------------------------- terrain
    gen = copy.deepcopy(_HIGHSPEED_TERRAIN_CFG)
    gen.sub_terrains = {
        # Column 0 MUST stay "flat": b0.flat_tile_mask keys on flat_col=0.
        "flat": BoxFlatTerrainCfg(proportion=0.60),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.30, noise_range=(0.005, 0.10), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2,
        ),
        "obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10, obstacle_height_mode="fixed",
            obstacle_width_range=(0.4, 1.0), obstacle_height_range=(0.02, 0.10),
            num_obstacles=40, platform_width=3.0, horizontal_scale=0.2,
        ),
    }
    # World edge: robots spawn with yaw in +-pi and run up to 6 m/s x 20 s =
    # 120 m. With phase1's 50 m apron a robot heading for the near edge drives
    # off the world (row 0 sits 62 m from it) -- a fall the blind policy cannot
    # avoid. 130 m of flat border on every side keeps any 120 m run on ground.
    gen.border_width = 130.0
    if not play:
        # Wheel command latency 0-2 physics steps (0-10 ms). The legs already get
        # 1-4 steps (dhav1w_constants *_DELAYED_CFG); the wheels got none, and the
        # doubt session notes the sim models no delays while the robot has them.
        # Training-only copy of the wheel actuator cfg: the robot's limits are untouched.
        robot = cfg.scene.entities["robot"]
        acts = list(robot.articulation.actuators)
        for i, a in enumerate(acts):
            if any("wheel" in e for e in a.target_names_expr):
                acts[i] = dataclasses.replace(a, delay_min_lag=0, delay_max_lag=2, delay_update_period=0)
        robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))
    if play:
        gen.num_rows = 5
        gen.border_width = 10.0
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1 if play else 0

    # ------------------------------------------------------ NaN containment
    # A rare contact-solver blow-up (rough/obstacle tiles at speed) can leave one
    # robot's state non-finite for a step before bad_root_state resets it. E2 (and
    # so R1b) sanitised obs for exactly this; B0 is built from phase1_highspeed,
    # which does not, and B1 probe 2 (job 581349) died at iteration 321 on
    # rsl_rl's NaN check. Rewards are already nan_to_num'd per term by mjlab.
    cfg.observations["actor"].nan_policy = "sanitize"
    cfg.observations["critic"].nan_policy = "sanitize"

    # ------------------------------------------------------- self-contact sensor
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )

    # Hip/thigh/calf vs ground (both stages; a sensor adds no observation). Hard
    # rule (user, 2026-11-07): only the wheels may touch the ground, so this
    # ENDS the episode (termination below); G2 also keeps the WTW penalty.
    cfg.scene.sensors = cfg.scene.sensors + (
        ContactSensorCfg(
            name="leg_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot",
                                 pattern=r".*_(hip|thigh|calf)_collision\d*"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="netforce",
            num_slots=1,
        ),
    )

    # ----------------------------------------------------------- terminations
    cfg.terminations["tilt"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
    )
    cfg.terminations["self_contact"] = TerminationTermCfg(
        func=b0.self_contact, params={"sensor_name": "self_collision", "force_threshold": 5.0}
    )
    # Off by default (user, 2026-11-07): as a TRAINING termination it ended ~4
    # episodes per log line in b1_gate4 for 1000 iterations without declining,
    # froze the push gate at 120 N, while xTerra's evaluator showed 0 non-wheel
    # contacts in normal driving. The rule is checked in EVALUATION instead
    # (eval_battery `ground` column). XT_LEG_GROUND_TERM=1 re-enables it.
    if os.environ.get("XT_LEG_GROUND_TERM", "0") == "1":
        cfg.terminations["leg_ground"] = TerminationTermCfg(
            func=b0.leg_ground_termination, params={"sensor_name": "leg_ground_touch"}
        )

    # ------------------------------------------------------------------ events
    # Play mode pops the randomisation events; only reshape what exists.
    if "base_inertia" in cfg.events:
        _reshape_events(cfg)

    # ---------------------------------------------------------------- commands
    # Rough-tile cap: 3.0 in B1 (the PS judges speed on flat AND uneven ground,
    # and rolling sustains ~3.2; the terrain curriculum keeps hard rows for robots
    # that earn them), 3.1 in G2 = G_LO so rough ground stays in the rolling
    # regime (g = 0); a gait on rough ground is Phase 4.
    b0.upgrade_twist_to_b0(cfg, rough_cap_x=3.1 if g2 else 3.0, flat_col=0)
    twist = cfg.commands["twist"]
    twist.acs_delta = 1.0
    twist.resampling_time_range = (1.0, 2.0)
    twist.rel_standing_envs = 0.10
    twist.dash_frac = float(os.environ.get("XT_DASH_FRAC", "0.10"))   # standing-start dash lane
    twist.rel_heading_envs = 0.20
    twist.rel_atcap_envs = 0.25
    twist.atcap_band_frac = 0.15
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
    pose = cfg.commands["base_pose"]
    pose.rel_default_envs = 0.8
    pose.ranges.height = (-0.05, 0.05)
    pose.ranges.pitch = (-0.1, 0.1)
    pose.ranges.roll = (-0.1, 0.1)

    # ----------------------------------------------------------------- rewards
    r = cfg.rewards
    _set(r, "track_lin_vel_x", std_max=0.4 * TOP_SPEED)
    # Speed-tracking tolerance k (std = k * |cmd|). 0.4 forgave 0.13 m/s at the top
    # (b1_gate5 model_4498 gave up 3.24 -> 3.11 m/s for stability at ~1-2% reward)
    # and 0.25 m/s of overshoot at 2.5. XT_TRACK_K=0.25 makes both cost ~4x more.
    _set(r, "track_lin_vel_x", k=float(os.environ.get("XT_TRACK_K", "0.4")))
    _set(r, "track_avg_lin_vel_xy", std_max=0.27 * TOP_SPEED)
    _set(r, "track_lin_vel_x_lin", scale=TOP_SPEED + 0.5)
    _set(r, "directional_progress", max_progress_rate=TOP_SPEED + 0.5)
    # Progress paid only up to the commanded speed (+0.1): uncapped, B1 learned to
    # run flat out at mid commands (model_2700: 2.0 -> 2.40, 2.5 -> 3.25 m/s).
    # XT_PROGRESS_CAP=0 restores the old term.
    if os.environ.get("XT_PROGRESS_CAP", "1") != "0":
        r["directional_progress"].func = b0.progress_capped_at_command(r["directional_progress"].func)
    r["track_lin_vel_x"].func = speed_scaled(r["track_lin_vel_x"].func)
    r["track_lin_vel_x"].params = {**r["track_lin_vel_x"].params, "v_ref": 7.0}
    r["track_ang_vel_z"].func = b0.yaw_speed_scaled(r["track_ang_vel_z"].func)
    # Yaw kernel: relative error, std = clip(|cmd_yaw|, 0.1, 0.5). Phase1's
    # clip(0.4|cmd|, 0.1, 0.25) only paid near-perfect turns (not turning at
    # cmd 1.0 -> exp(-16); half a turn -> exp(-4)), so there was no gradient
    # toward turning and B1 model_500 ignored yaw entirely in xTerra's evaluator
    # (+-0.01 rad/s at every command up to +-2). Now half a turn pays exp(-1) =
    # 0.37 at any command, and zero-yaw commands keep the tight 0.1 (heading
    # hold on the dash). Rudin 2109.11978 uses a fixed sigma 0.5.
    _set(r, "track_ang_vel_z", k=1.0, std_min=0.1, std_max=0.5)
    if g2:
        for name, scale in _G2_GAIT_SCALE.items():
            term = r.get(name)
            if term is None:
                raise KeyError(f"B0 expects stock reward term {name!r}")
            term.func = b0.regime_mix(term.func)
            term.params = {**term.params, "roll_scale": 1.0, "gait_scale": scale}

    R = RewardTermCfg
    r["alive"] = R(func=b0.alive, weight=0.5)
    r["cot"] = R(func=b0.cost_of_transport, weight=-0.15, params={"joints": "all"})
    # Legs stay passive while rolling (Lee 2024: leg CoT ~0.01); off in the gait band.
    r["leg_cot"] = R(func=b0.regime_mix(b0.cost_of_transport), weight=-1.0,
                     params={"joints": "legs", "roll_scale": 1.0,
                             "gait_scale": 0.0 if g2 else 1.0})
    # Grip: small while rolling, the stroke's shaper in the gait band.
    # Rolling-regime slip weight XT_ROLL_SLIP (default 0.2 of -0.1): b1_gate5's final
    # checkpoint lost its top speed to slip (0.10 -> 0.18 m/s at the same wheel speed).
    r["long_slip"] = R(func=b0.regime_mix(b0.longitudinal_slip), weight=-0.1,
                       params={"asset_cfg": _AXLES, "roll_scale": float(os.environ.get("XT_ROLL_SLIP", "0.2")),
                               "gait_scale": 1.0 if g2 else 0.2})
    if g2:
        r["stroke"] = R(func=b0.stroke, weight=0.1, params={"asset_cfg": _AXLES})
        gait_only = {"roll_scale": 0.0, "gait_scale": 1.0}
        r["wheel_impact"] = R(func=b0.regime_mix(b0.wheel_impact), weight=-0.5, params=gait_only)
        r["torque_margin"] = R(func=b0.regime_mix(b0.torque_margin), weight=-0.2, params=gait_only)
        r["tilt_beyond"] = R(func=b0.regime_mix(b0.tilt_beyond), weight=-2.5, params=gait_only)
        r["height_band"] = R(func=b0.regime_mix(b0.height_band), weight=-5.0,
                             params={**gait_only, "nominal": _STANCE_HEIGHT_M})
        # Walk These Ways (2212.03238) Table 1 fixed auxiliaries a stroke makes
        # relevant: thigh/calf ground strikes and joint-limit slams. Gait regime
        # only, so G2's rolling band stays identical to B1's.
        r["leg_ground"] = R(func=b0.regime_mix(b0.leg_ground_contact), weight=-0.5,
                            params={**gait_only, "sensor_name": "leg_ground_touch"})
        r["joint_limits"] = R(func=b0.regime_mix(envs_mdp.joint_pos_limits), weight=-2.0,
                              params={**gait_only,
                                      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))})

    if play:
        cfg.curriculum = {}
        return cfg

    # -------------------------------------------------------------- curriculum
    ladder = G2_LADDER if g2 else B1_LADDER
    # Both stages ramp push/COM through the fall gate from the B1 start values: a
    # G2 donor may not handle the full PS disturbance yet (B1 model_500 fell to a
    # standing 250 N push), and the gate climbs fast if it does.
    _gated = os.environ.get("XT_DIST_GATE", "1") != "0"
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=mjlab_mdp.terrain_levels_vel, params={"command_name": "twist"}
        ),
        "speed_levels": CurriculumTermCfg(
            func=tracking_gated_speed_levels,
            params={
                "command_name": "twist",
                "speed_ladder": ladder,
                "rel_err_threshold": 0.25,
                "survival_rate_threshold": 0.90,
                "min_samples": 16,
                "ema_alpha": 0.1,
                "promote_consecutive": 2,
                "demote_consecutive": 4,
                "demote_rel_err": 0.40,
                "demote_survival_rate": 0.70,
                "cooldown_steps": 300,
                "rel_err_threshold_high": 0.35,
                "demote_rel_err_high": 0.50,
                "high_rung_from": 4.0,
                "floor_cap": 3.0 if g2 else 1.0,
                "start_cap": 3.0 if g2 else None,
                "survival_from_certifying": True,
                "min_survival_events": 150,   # +-0.025 at the 0.90 bar
            },
        ),
        # B1 ramps the lateral push force 120 -> 300 N (x 0.1 s: 0.5 -> 1.3 m/s
        # unloaded, 0.35 -> 0.9 m/s with 10 kg) over 1500 iters (24 steps each).
        # G2 inherits a robust donor and keeps the full force.
        # B1: both ramps advance only while the fall share stays low (b0.disturbance_gate;
        # XT_DIST_GATE=0 restores the fixed clock of job 581379). Must precede the ramps.
        "dist_gate": CurriculumTermCfg(
            func=b0.disturbance_gate,
            params={"num_steps": _RAMP_STEPS,
                    "advance_below": float(os.environ.get("XT_DIST_ADV", "0.20")),
                    "retreat_above": float(os.environ.get("XT_DIST_RET", "0.35"))},
        ),
        "push_ramp": CurriculumTermCfg(
            func=b0.event_param_ramp,
            params={"event_name": "push_impulse", "num_steps": _RAMP_STEPS, "gated": _gated,
                    "ramps": {"force_y_max": (120.0, 300.0), "sway_scale": (0.3, 1.0)}},
        ),
        # COM offset ramp (B1): R1b's +-2.5 cm / -3..+10 cm band -> the PS envelope
        # over 1500 iterations. G2 inherits a donor trained on the full band.
        "com_ramp": CurriculumTermCfg(
            func=b0.event_param_ramp,
            params={"event_name": "base_inertia", "num_steps": _RAMP_STEPS, "gated": _gated,
                    "ramps": {"t1_range": (_COM_XY_START, _COM_XY_END),
                              "t2_range": (_COM_XY_START, _COM_XY_END),
                              "t3_range": (_COM_Z_START, _COM_Z_END)}},
        ),
        # vx_hi = mean speed of robots commanded above hi_cmd. B1's ladder tops out at
        # 3.5, so hi_cmd 3.3 makes it a live top-speed monitor (3.6 left it empty).
        "r1_diag": CurriculumTermCfg(func=r1_diagnostics,
                                     params={"lo_cmd": 3.0, "hi_cmd": 3.6 if g2 else 3.3}),
        "b0_diag": CurriculumTermCfg(func=b0.b0_diagnostics, params={"asset_cfg": _AXLES}),
    }
    return cfg


def _reshape_events(cfg) -> None:
    inertia = cfg.events["base_inertia"]
    cfg.events["base_inertia"] = dataclasses.replace(
        inertia, mode="reset", interval_range_s=None, is_global_time=False,
        params={
            **inertia.params,
            "alpha_range": (-0.0735, 0.4856),   # trunk (7.71 kg in the MJCF) -1.1 .. +12.7 kg
            "t1_range": (-0.075, 0.075),        # COM x
            "t2_range": (-0.075, 0.075),        # COM y
            "t3_range": (-0.03, 0.15),          # COM z (payload on top)
            "zero_frac": 0.2,
            "fixed_zero": False,
        },
    )
    friction = cfg.events["foot_friction"]
    cfg.events["foot_friction"] = dataclasses.replace(
        friction, mode="reset", params={**friction.params, "ranges": (0.2, 1.2)}   # 0.2: marble (doubt session)
    )
    # The PS push is a force (250 N x 0.1 s), so the velocity change scales with
    # the robot's own mass: see b0.push_impulse. Replaces the mass-independent
    # velocity kick, which pushed loaded, high-COM robots ~50% beyond the PS.
    cfg.events.pop("push_robot", None)
    cfg.events["push_impulse"] = EventTermCfg(
        func=b0.push_impulse, mode="step",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "force_y_max": 300.0, "force_x_max": 100.0,
                "duration_s": 0.1, "cooldown_s": (3.0, 6.0), "sway_scale": 1.0},
    )
    # Weaker motors (doubt session: 7S battery voltage sag lowers torque and top
    # speed): every actuator's effort limit x U(0.85, 1.0), per episode.
    cfg.events["motor_strength"] = EventTermCfg(
        func=envs_mdp.dr.effort_limits, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "effort_limit_range": (0.85, 1.0),
                "operation": "scale"},
    )


class B0Runner(Dhav1wVelocityRunner):
    """Dhav1w runner + four training guards (MASTER_PLAN.md §5.4), all through
    ``torch.optim`` step hooks so rsl_rl itself is untouched:

    * per-joint std caps (legs ``XT_STD_CAP_LEG`` 0.8, wheels ``XT_STD_CAP_WHEEL``
      1.0): legs just above R1b's runaway peak; wheels at R1b's calm level;
    * entropy coefficient ``XT_ENT_START`` 0.01 -> ``XT_ENT_END`` 0.005, linear over
      ``XT_ENT_ITERS`` 1500 iterations;
    * critic-only warm-up for ``XT_CRITIC_WARMUP`` iterations (0 = off; G2 uses
      50): actor grads are dropped and the learning rate is held, so a critic
      that has not yet seen the new reward cannot steer the policy;
    * ``XT_CLIP_REWARD=1``: clip per-step reward at 0 (legged_gym backstop; off by
      default, the alive bonus is the primary fix).

    Schedules use rsl_rl's ``current_learning_iteration``: 0 on a fresh run or a
    warm start, the checkpoint's iteration on ``--resume``.
    """

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        env_f = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
        self._leg_cap = env_f("XT_STD_CAP_LEG", 0.8)
        # 1.0, not 1.3: in B1's first probe the wheel std rose to exactly 1.3 (the
        # cap) -- near top speed the wheel target saturates at its clip, so noise
        # costs no reward and the entropy bonus grows it (rl_cfg.py documents this
        # channel). R1b trained well at wheel std ~1.0-1.1.
        self._wheel_cap = env_f("XT_STD_CAP_WHEEL", 1.0)
        self._ent = (env_f("XT_ENT_START", 0.01), env_f("XT_ENT_END", 0.005), env_f("XT_ENT_ITERS", 1500))
        self._warmup = int(env_f("XT_CRITIC_WARMUP", 0))
        alg = self.alg
        self._steps_per_it = int(alg.num_learning_epochs) * int(alg.num_mini_batches)
        self._opt_steps = 0
        self._base_lr = float(alg.learning_rate)
        std = getattr(getattr(alg.actor, "distribution", None), "std_param", None)
        if std is None:
            raise SystemExit("[ERROR] B0Runner needs a 'scalar' std_param Gaussian actor")
        self._std = std
        wheel = [3, 7, 11, 15]
        self._wheel_idx = torch.tensor(wheel, device=std.device)
        self._leg_idx = torch.tensor([i for i in range(std.shape[0]) if i not in wheel], device=std.device)
        actor_params = [p for p in alg.actor.parameters()]
        runner = self

        # Schedules key on rsl_rl's own iteration counter: 0 on a fresh run and on
        # a warm start (warm_start() zeroes it), the restored value on --resume,
        # so a resumed run continues its entropy schedule instead of restarting it.
        def _pre(opt, args, kwargs):
            if runner.current_learning_iteration < runner._warmup:
                for p in actor_params:
                    p.grad = None

        def _post(opt, args, kwargs):
            runner._opt_steps += 1
            it = runner.current_learning_iteration
            with torch.no_grad():
                runner._std[runner._leg_idx] = runner._std[runner._leg_idx].clamp(max=runner._leg_cap)
                runner._std[runner._wheel_idx] = runner._std[runner._wheel_idx].clamp(max=runner._wheel_cap)
            s, e, n = runner._ent
            alg.entropy_coef = s + (e - s) * min(it / max(n, 1.0), 1.0)
            if it < runner._warmup:
                alg.learning_rate = runner._base_lr
                for g in opt.param_groups:
                    g["lr"] = runner._base_lr

        alg.optimizer.register_step_pre_hook(_pre)
        alg.optimizer.register_step_post_hook(_post)
        if os.environ.get("XT_CLIP_REWARD", "0") == "1":
            inner_step = self.env.step

            def _clipped_step(actions):
                obs, rew, dones, extras = inner_step(actions)
                return obs, torch.clamp(rew, min=0.0), dones, extras

            self.env.step = _clipped_step
        print(f"[INFO] B0Runner: std caps legs {self._leg_cap} wheels {self._wheel_cap}; "
              f"entropy {self._ent[0]}->{self._ent[1]} over {int(self._ent[2])} it; "
              f"critic warm-up {self._warmup} it; reward clip "
              f"{os.environ.get('XT_CLIP_REWARD', '0') == '1'}")


def _set(rewards, name: str, **params) -> None:
    term = rewards.get(name)
    if term is None:
        raise KeyError(f"B0 expects stock reward term {name!r}")
    term.params = {**term.params, **params}


def dhav1w_b0_runner_cfg(stage: str = "B1"):
    """E2 runner (stock MLP, 8192 x 24) + a mirror LOSS (Mittal 2403.04359; no
    augmentation, which collapsed R1 on an asymmetric donor)."""
    from mjlab.rl import RslRlPpoAlgorithmCfg

    @dataclasses.dataclass
    class _PpoWithSymmetryCfg(RslRlPpoAlgorithmCfg):
        symmetry_cfg: dict | None = None

    cfg = dhav1w_baseline_e2_runner_cfg()
    alg = cfg.algorithm
    cfg.algorithm = _PpoWithSymmetryCfg(
        **{f.name: getattr(alg, f.name) for f in dataclasses.fields(alg)},
        symmetry_cfg={
            "data_augmentation_func": "xterra_loco.mjlab.tasks.velocity.mdp.r1:lr_mirror_augmentation",
            "use_data_augmentation": False,
            "use_mirror_loss": True,
            # Default 0.5, overridable per job with XT_MIRROR_COEF (read when the
            # task registers, i.e. inside the training job). Not verifiable
            # offline: Mittal 2403.04359 notes the mirror-loss weight needs
            # tuning. R1b (no symmetry term) drifted 64 m sideways in a 40 s dash.
            "mirror_loss_coeff": float(os.environ.get("XT_MIRROR_COEF", "0.5")),
        },
    )
    cfg.experiment_name = f"mjlab/dhav1w/{stage.lower()}"
    cfg.max_iterations = 3000 if stage == "B1" else 1500
    cfg.save_interval = 100
    return cfg
