"""dhav1w HInf ``phase1`` env — a standalone flat recipe.

Registered as ``xTerra-Mjlab-Velocity-Flat-HInf-Dhav1w-Phase1``.

Command is 6-D: twist (vx, vy, yaw rate) + ``base_pose`` (height, pitch, roll).

Network inputs::

    history (60 x 6 = 360) --> estimator --> velocity (3), z (16)
      |                                          |
      +-- newest frame (60) ---------------------+--> actor (79) --> 16 actions

    critic obs (414, training only) --> critic --> value

* **Actor, 79** = newest frame (60) + estimated velocity (3) + z (16).
  The frame is command 3, base_ang_vel 3, projected_gravity 3, joint_pos 16,
  joint_vel 16, actions 16, pose_commands 3: the 57-dim deploy contract with
  ``pose_commands`` appended LAST, so ``command`` stays term 0.
* **Estimator** reads the 360-dim history and outputs velocity (3) + z (16).
  It trains against slices of the NEXT step's critic obs: velocity regresses
  onto ``critic[:, 60:63]``, z is contrastive against ``critic[:, :60]``, and a
  terrain head regresses z onto ``critic[:, 270:414]``.
* **Critic, 414**::

      [  0: 60]  the actor's newest frame, noise-free
      [ 60: 63]  base_lin_vel x 2.0 (true velocity)
      [ 63:250]  height_scan, 187 rays
      [250:270]  wheel air time 4, contact flag 4, contact forces 12
      [270:414]  foot_terrain_history: 3x3 patch per wheel x 4 frames

  The estimator's slices depend on this order; ``foot_terrain_history`` MUST
  stay the last term.

  A flat env still carries a height scan, to keep the critic at 414 across a
  warm start: ``him_runner`` transfers the critic and the action std together,
  so a critic shape mismatch silently resets the trained std to
  ``init_std=1.0``. These terms are critic-only, so the policy is unaffected.
* A **randomized payload**: the shared band (-1/+10 kg, COM z -0.03/+0.10 m —
  ``PAYLOAD_*`` in ``env_cfgs.py``), applied in full from step 0.
  ``base_inertia`` is an ``interval`` event, not ``startup``, so the payload is
  re-drawn every few seconds instead of once per run. See the ``base_inertia``
  block in the builder.
"""

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    speed_from_terrain_level,
)
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
    upgrade_twist_command_cfg,
)

from .env_cfgs import (
    AXLE_SITES,
    PAYLOAD_ALPHA_RANGE,
    PAYLOAD_T3_RANGE,
    PAYLOAD_ZERO_FRAC,
    dhav1w_flat_env_cfg,
)
from .reward_weights import build_rewards

_PAYLOAD_RESAMPLE_S = (4.0, 6.0)

_PHASE1_DROP_M = 2.0
"""Cliff height at difficulty 1.0, in metres.

Matches the 2 m drop eval scene (`scene_drop2m_v2`) so the training
ceiling and the graded article are the same height.
"""

_PHASE1_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=20,
    num_cols=10,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.20),
        # horizontal_scale 0.2 everywhere: the measured MJ_MAXCONPAIR
        # overflow bound.
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.35,
            noise_range=(0.005, 0.05),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, 0.364),  # tan(20 deg)
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, 0.364),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
        "drop2m": HfDropPlatformTerrainCfg(
            proportion=0.15,
            drop_height=_PHASE1_DROP_M,
            min_drop=0.2,
            platform_size=3.0,
            horizontal_scale=0.2,
        ),
    },
)


def dhav1w_phase1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Standalone dhav1w HInf ``phase1`` flat env.

    Base scene/action/obs/event plumbing from :func:`.env_cfgs.dhav1w_flat_env_cfg`;
    everything below (6-D command, 60-d obs, minimal rewards, curriculum
    stripped) inlined here so ``phase1`` owns its full recipe.
    """
    cfg = dhav1w_flat_env_cfg(play=play)

    base_inertia = cfg.events["base_inertia"]
    cfg.events["base_inertia"] = dataclasses.replace(
        base_inertia,
        func=xdr.pseudo_inertia_with_zero_frac,
        mode="interval",
        interval_range_s=_PAYLOAD_RESAMPLE_S,
        # All envs on ONE timer, so the whole fleet re-draws its payload
        # together rather than drifting out of phase.
        is_global_time=True,
        params={
            **base_inertia.params,
            "alpha_range": PAYLOAD_ALPHA_RANGE,
            "t3_range": PAYLOAD_T3_RANGE,
            "zero_frac": PAYLOAD_ZERO_FRAC,
            # Fixed zero set: under interval mode a random permutation would
            # churn the zero-payload envs every 4-6 s redraw, so pin the first
            # 20% of the fleet as a stable nominal-mass/nominal-COM population.
            "fixed_zero": True,
        },
    )

    # ---- commands: curriculum-ramped envelope + the base_pose triplet ----
    upgrade_twist_command_cfg(cfg)
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    # lin_vel_x is overwritten every tick by the `speed_levels` curriculum,
    # which scales the forward cap with the fleet's mean terrain level; the
    # value here only sets where it starts. y and yaw are fixed.
    twist.ranges.lin_vel_x = (-0.5, 0.5)
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
    twist.rel_standing_envs = 0.15
    twist.rel_probe_envs = 0.0
    twist.rel_lowspeed_envs = 0.0
    twist.rel_atcap_envs = 0.25
    twist.atcap_band_frac = 0.10

    pose_cmd = UniformBasePoseCommandCfg(
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
        height_sensor_name=None,
        default_height=0.44049,  # hip 0.0 stance; 0.43844 at hip +-0.0175
    )
    pose_cmd.ranges.height = (-0.30, 0.05)
    cfg.commands["base_pose"] = pose_cmd

    _base_scan = next(
        s
        for s in make_velocity_env_cfg().scene.sensors or ()
        if s.name == "terrain_scan"
    )
    terrain_scan = copy.deepcopy(_base_scan)
    assert isinstance(terrain_scan.frame, ObjRef)
    terrain_scan.frame.name = "base"  # dhav1w override (see env_cfgs.py).
    terrain_scan.debug_vis = False
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (terrain_scan,)


    cfg.observations["actor"].terms["pose_commands"] = ObservationTermCfg(
        func=mjlab_mdp.generated_commands,
        params={"command_name": "base_pose"},
    )
    
    critic_terms = cfg.observations["critic"].terms
    reordered: dict[str, ObservationTermCfg] = {}
    for name in list(critic_terms):
        reordered[name] = critic_terms[name]
        if name == "actions":
            reordered["pose_commands"] = ObservationTermCfg(
                func=mjlab_mdp.generated_commands,
                params={"command_name": "base_pose"},
            )
        if name == "base_lin_vel":
            reordered["height_scan"] = ObservationTermCfg(
                func=envs_mdp.height_scan,
                params={"sensor_name": "terrain_scan"},
            )
    reordered["base_lin_vel"].scale = 2.0
    reordered["foot_terrain_history"] = ObservationTermCfg(
        func=xo.foot_terrain_height_history,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "sensor_name": "foot_terrain_patch",
            "history_len": 4,
            "stride": 2,
        },
    )
    cfg.observations["critic"].terms = reordered

    # Re-apply the +-100 obs clip to the terms added or rebuilt above
    # (pose_commands, foot_terrain_history).
    for group in ("actor", "critic"):
        for term in cfg.observations[group].terms.values():
            term.clip = (-100.0, 100.0)

    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        TerrainHeightSensorCfg(
            name="foot_terrain_patch",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in AXLE_SITES),
            pattern=xo.ElevatedPatternCfg(
                inner=GridPatternCfg(size=(0.2, 0.2), resolution=0.1),
                origin_height=2.0,
            ),
            max_distance=8.0,
            include_geom_groups=(0,),
            ray_alignment="yaw",
            reduction="none",
        ),
    )

    # ---- rewards: the whole table lives in reward_weights.py ----
    cfg.rewards = build_rewards()

    # ---- terminations: time_out + trunk contact ----
    cfg.terminations.pop("fell_over", None)
    cfg.terminations.pop("illegal_contact", None)
    if not any(s.name == "trunk_ground_touch" for s in cfg.scene.sensors or ()):
        cfg.scene.sensors = (cfg.scene.sensors or ()) + (
            ContactSensorCfg(
                name="trunk_ground_touch",
                primary=ContactMatch(
                    mode="geom", entity="robot", pattern=("trunk_collision",)
                ),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="none",
                num_slots=1,
                history_length=4,
            ),
        )
    cfg.terminations["base_contact"] = TerminationTermCfg(
        func=mjlab_mdp.illegal_contact,
        params={"sensor_name": "trunk_ground_touch", "force_threshold": 1.0},
    )

    cfg.terminations["bad_root_state"] = TerminationTermCfg(
        func=xt.bad_root_state,
        params={"max_ang_vel": 20.0, "max_lin_vel": 10.0},
    )

    generator = copy.deepcopy(_PHASE1_TERRAIN_CFG)
    if play:
        generator.num_rows = 5
        generator.num_cols = 5
        generator.border_width = 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = generator
    cfg.scene.terrain.max_init_terrain_level = (
        generator.num_rows - 1 if play else 0
    )

    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=mjlab_mdp.terrain_levels_vel,
            params={"command_name": "twist"},
        ),
        # Forward speed ceiling scales with the fleet's mean terrain level, so
        # the command box only widens once the fleet is crossing rougher
        # ground. Lateral and yaw ranges stay at their configured values.
        "speed_levels": CurriculumTermCfg(
            func=speed_from_terrain_level,
            params={"command_name": "twist", "x_min": 0.5, "x_max": 2.0},
        ),
    }

    if play:
        cfg.curriculum = {}
        twist.ranges.lin_vel_x = (1.0, 1.0)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
        twist.ranges.heading = None
        twist.heading_command = False
        twist.rel_standing_envs = 0.0
        pose = cfg.commands["base_pose"]
        assert isinstance(pose, UniformBasePoseCommandCfg)
        pose.ranges.height = (0.0, 0.0)  # 0 deviation = nominal height
        pose.ranges.pitch = (0.0, 0.0)
        pose.ranges.roll = (0.0, 0.0)
        pose.rel_default_envs = 1.0
        cfg.events.pop("base_mass", None)  # legacy key (pre-2026-07-20)
        cfg.events.pop("base_inertia", None)
        cfg.events.pop("foot_friction", None)

    return cfg
