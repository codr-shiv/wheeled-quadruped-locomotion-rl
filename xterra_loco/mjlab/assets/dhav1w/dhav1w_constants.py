"""xTerra DHAV-1W (wheeled) robot constants and configuration for MJLab.

DHAV 1.3 body on the 0.086 m wheel: 12 position-controlled leg joints
(hip / thigh / calf x 4) driven by the 40 N.m gear-10 actuator, plus 4
velocity-controlled wheels (14 N.m). Total mass 22.914 kg.
"""

import os
from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

DHAV1W_XML: Path = Path(__file__).parent / "xmls" / "dhav1w.xml"
assert DHAV1W_XML.exists(), f"DHAV1W XML not found at {DHAV1W_XML}"


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(DHAV1W_XML))
    if WHEEL_ERA != "w35":   # the MJCF carries the w35 damping; other eras set their own derived value
        for j in spec.joints:
            if j.name.endswith("_wheel_joint"):
                d = list(j.damping)
                d[0] = WHEEL_JOINT_DAMPING
                j.damping = d
    return spec


GEAR_RATIO = 10.0
KNEE_REDUCTION = 2.0

# Leg motor = the organisers' posted o40 curve (joint side, hip / thigh MOTORING side; P50 torque-sensor fit):
#     tau(w) = min(XT_PLATEAU, XT_C0 - XT_C1 w - XT_C2 w^2),  0 <= w <= XT_ZERO_SPEED   (full comment below)
# Its stall torque and zero-torque speed are the leg effort / no-load speed everywhere (actuator cfgs, deploy.yaml
# actuator block, audit thresholds). The earlier linear law is retired (user 2026-12-02; RETIRED_* below).
XT_PLATEAU = 38.71
XT_C0 = 53.34
XT_C1 = 0.9759
XT_C2 = 0.04997
XT_ZERO_SPEED = 24.3

STIFFNESS_HIP = 40.0
DAMPING_HIP = 1.0
EFFORT_HIP = XT_PLATEAU
HIP_NO_LOAD_SPEED = XT_ZERO_SPEED
# The RETIRED linear law's numbers, kept ONLY so old records can be recognised and upgraded
# (scripts/motor_curve_upgrade.py) and so scripts/_actuator.py can refuse an un-upgraded deploy.yaml. Never use them
# as motor limits.
RETIRED_LEG_EFFORT = 40.0
RETIRED_LEG_NO_LOAD_SPEED = 19.0315

STIFFNESS_KNEE = 40.0
DAMPING_KNEE = 1.0
EFFORT_KNEE = EFFORT_HIP * KNEE_REDUCTION
KNEE_NO_LOAD_SPEED = HIP_NO_LOAD_SPEED / KNEE_REDUCTION

ARMATURE_LEG = 0.013841
ARMATURE_WHEEL = 0.01

WHEEL_DAMPING = 0.5
EFFORT_WHEEL = 14.0
WHEEL_SATURATION_EFFORT = EFFORT_WHEEL

# Both wheel speeds are operator spec, hence literals:
#   WHEEL_NO_LOAD_SPEED -- zero-torque intercept, carried by `velocity_limit` /
#     deploy.yaml (`14*(1 - 35.0/38.85) = 0.2 + 0.0339*35.0`). Not reachable.
#   WHEEL_MAX_SPEED -- the speed the wheel actually reaches; sets the forward
#     ceiling (x DHAV1W_WHEEL_RADIUS 0.086 m = 3.01 m/s).
# Wheel era (XT_WHEEL_ERA), so `train/run_all.py --from-zero` rebuilds every stage on the wheels it was trained on:
#   "w35" (default): organisers' 2026-12-03 limit, 35.0 rad/s actual / 38.85 no-load (3.01 m/s) -- SW1 onward;
#   "w40": the plant S0 -> SX were trained on, 40 rad/s actual / 45 no-load (3.44 m/s, damping 0.03388889).
# The plain literals below are the shipped (w35) values: deploy.yaml, the MJCF and every parser of this file
# (xterra_loco/actuator_curves.py reads plain assignments only) see them; the w40 override is for training only.
WHEEL_NO_LOAD_SPEED = 38.85
WHEEL_MAX_SPEED = 35.0
WHEEL_ERA = os.environ.get("XT_WHEEL_ERA", "w35").strip() or "w35"
if WHEEL_ERA == "w40":
    WHEEL_NO_LOAD_SPEED, WHEEL_MAX_SPEED = 45.0, 40.0
elif WHEEL_ERA != "w35":
    raise ValueError(f"XT_WHEEL_ERA={WHEEL_ERA!r}: allowed w35, w40")
WHEEL_JOINT_FRICTIONLOSS = 0.2
# DERIVED from the two speeds above, which over-determine the joint: the viscous
# term is whatever puts the free-spin balance at WHEEL_MAX_SPEED, i.e. available
# torque exactly cancelling passive losses:
#     sat*(1 - W/v_nl) = frictionloss + damping*W
# At v_nl 38.85 only 14*(1 - 35.0/38.85) = 1.3874 N.m is left at 35.0 rad/s, so
# losses must stay under that; the result is 0.0339 (0.033925).
# MUST MATCH `damping` on the `wheel` joint class in xmls/dhav1w.xml -- MuJoCo
# reads the XML, this constant only feeds the arithmetic above.
WHEEL_JOINT_DAMPING = (
    WHEEL_SATURATION_EFFORT * (1.0 - WHEEL_MAX_SPEED / WHEEL_NO_LOAD_SPEED)
    - WHEEL_JOINT_FRICTIONLOSS
) / WHEEL_MAX_SPEED

DHAV1W_HIP_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
DHAV1W_KNEE_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
DHAV1W_WHEEL_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_wheel_joint",),
    stiffness=0.0,
    damping=WHEEL_DAMPING,
    effort_limit=EFFORT_WHEEL,
    saturation_effort=WHEEL_SATURATION_EFFORT,
    velocity_limit=WHEEL_NO_LOAD_SPEED,
    armature=ARMATURE_WHEEL,
)

DHAV1W_HIP_DELAYED_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)
DHAV1W_KNEE_DELAYED_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)

SOFT_JOINT_POS_LIMIT_FACTOR = 0.9

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.45),
    joint_pos={
        # Hip abduction 0.0: a commanded wide stance that ground friction
        # blocks shows up as static hip torque. Stance height is then
        # 0.44049 m (FK on the compiled model, all four wheels grounded).
        "FL_hip_joint": 0.0,
        "FR_hip_joint": 0.0,
        "RL_hip_joint": 0.0,
        "RR_hip_joint": 0.0,
        "FL_thigh_joint": 0.65,
        "FR_thigh_joint": 0.65,
        "RL_thigh_joint": 0.87,
        "RR_thigh_joint": 0.87,
        "FL_calf_joint": -1.44,
        "FR_calf_joint": -1.44,
        "RL_calf_joint": -1.37528,
        "RR_calf_joint": -1.37528,
        ".*_wheel_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)

_wheel_regex = "^[FR][LR]_wheel_collision$"

# Collision model = the evaluation MJCF (xmls/dhav1w.xml), which every deploy-era run trained on:
#   conaffinity 1  -> robot parts collide with each other, so self-collision exists (and terminates) in training;
#   wheel condim 6 -> torsional + rolling friction (MJCF wheel friction "... 0.02 0.01");
#   wheel solimp width 0.001 -> MuJoCo's default stiffness, as in the MJCF (no solimp attribute there).
# Sliding friction 0.6 is the nominal; training re-samples it per wheel (0.15-1.6), so the MJCF's 0.8 is covered.
WHEEL_CONDIM = 6
WHEEL_FRICTION = (0.6, 0.02, 0.01)   # sliding, torsional (spin), rolling
WHEEL_SOLIMP = (0.9, 0.95, 0.001)

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_wheel_regex: WHEEL_CONDIM, ".*_collision": 1},
    priority={_wheel_regex: 1},
    friction={_wheel_regex: WHEEL_FRICTION},
    solimp={_wheel_regex: WHEEL_SOLIMP},
    contype=1,
    conaffinity=1,
)

DHAV1W_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_ACTUATOR_CFG,
        DHAV1W_KNEE_ACTUATOR_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT_FACTOR,
)

DHAV1W_ARTICULATION_DELAYED = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_DELAYED_CFG,
        DHAV1W_KNEE_DELAYED_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT_FACTOR,
)


def get_dhav1w_robot_cfg(delayed: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=DHAV1W_ARTICULATION_DELAYED if delayed else DHAV1W_ARTICULATION,
    )


# Official XTerra leg-actuator curve (organisers, 2026-11-27, docs/handover/image.png): o40 actuator, G = 10,
# torque-sensor P50 fit, joint side, hip / thigh MOTORING side:
#     tau(w) = min(XT_PLATEAU, XT_C0 - XT_C1 w - XT_C2 w^2),  0 <= w <= XT_ZERO_SPEED
# Knee (KNEE_REDUCTION after the actuator): tau_k(w) = KNEE_REDUCTION * tau(KNEE_REDUCTION * w).
# Negative speed mirrored. BRAKING = the same curve flipped (Review Meet 1: "For braking, flip the existing curve for
# now"), so |tau| <= tau(|w|) in all four quadrants. Wheels keep the DC law above (wheel curve not yet published).
# The training actuator (xt_curve_actuator.py) and the test tools (scripts/_actuator.py) both read these through
# xterra_loco/actuator_curves.py.
# (XT_PLATEAU, XT_C0..C2, XT_ZERO_SPEED are defined at the top: EFFORT_HIP / HIP_NO_LOAD_SPEED derive from them)
XT_BRAKING = "flipped"

from .xt_curve_actuator import XtCurveActuatorCfg  # noqa: E402


def _as_xt_curve(cfg: DcMotorActuatorCfg) -> XtCurveActuatorCfg:
    """Same leg actuator, field for field (gains, effort, armature, delays); only the torque law changes."""
    import dataclasses

    return XtCurveActuatorCfg(**{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)})


DHAV1W_HIP_XT_CFG = _as_xt_curve(DHAV1W_HIP_ACTUATOR_CFG)
DHAV1W_KNEE_XT_CFG = _as_xt_curve(DHAV1W_KNEE_ACTUATOR_CFG)
DHAV1W_HIP_XT_DELAYED_CFG = _as_xt_curve(DHAV1W_HIP_DELAYED_CFG)
DHAV1W_KNEE_XT_DELAYED_CFG = _as_xt_curve(DHAV1W_KNEE_DELAYED_CFG)

DHAV1W_ARTICULATION_XT = EntityArticulationInfoCfg(
    actuators=(DHAV1W_HIP_XT_CFG, DHAV1W_KNEE_XT_CFG, DHAV1W_WHEEL_ACTUATOR_CFG),
    soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT_FACTOR,
)
DHAV1W_ARTICULATION_XT_DELAYED = EntityArticulationInfoCfg(
    actuators=(DHAV1W_HIP_XT_DELAYED_CFG, DHAV1W_KNEE_XT_DELAYED_CFG, DHAV1W_WHEEL_ACTUATOR_CFG),
    soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT_FACTOR,
)


def get_dhav1w_xt_robot_cfg(delayed: bool = True) -> EntityCfg:
    """The robot on the official leg curve (every E2E pipeline stage uses this, delayed=True)."""
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=DHAV1W_ARTICULATION_XT_DELAYED if delayed else DHAV1W_ARTICULATION_XT,
    )


DHAV1W_ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
}

DHAV1W_WHEEL_ACTION_SCALE: dict[str, float] = {".*_wheel_joint": 5.0}

# Action clip for actions.Vel_*.clip (kept unchanged at +-45.0 so exported policy contract stays fixed).
DHAV1W_WHEEL_VEL_LIMIT = 45.0

DHAV1W_WHEEL_RADIUS = 0.086

# Stance height: FK on the compiled model at INIT_STATE with all four wheels grounded (see INIT_STATE comment).
STANCE_HEIGHT = 0.44049
INIT_BASE_Z = INIT_STATE.pos[2]
# Fastest pure rolling: WHEEL_MAX_SPEED (35.0 rad/s) x DHAV1W_WHEEL_RADIUS (0.086 m) = 3.01 m/s.
WHEEL_ROLL_LIMIT = WHEEL_MAX_SPEED * DHAV1W_WHEEL_RADIUS


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get_dhav1w_robot_cfg())
    viewer.launch(robot.spec.compile())
