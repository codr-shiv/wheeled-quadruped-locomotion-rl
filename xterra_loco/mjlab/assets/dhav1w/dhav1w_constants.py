"""xTerra DHAV-1W (wheeled) robot constants and configuration for MJLab.

DHAV 1.3 body on the 0.086 m wheel: 12 position-controlled leg joints
(hip / thigh / calf x 4) driven by the o40 gear-10 actuator, plus 4
velocity-controlled wheels (14 N.m). Total mass 22.914 kg.

Leg torque-speed law: xTerra's measured dyno curve (``measured_actuator.py``, 2026-11-24):
38.71 N.m flat to 9.9 rad/s, zero at 24.3 rad/s (hip, thigh); x2 torque, /2 speed at the knee;
braking limited by the same curve. The wheel keeps the linear DC model until its curve arrives.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from .measured_actuator import CURVE_PLATEAU, CURVE_ZERO_SPEED, MeasuredDcMotorActuatorCfg

DHAV1W_XML: Path = Path(__file__).parent / "xmls" / "dhav1w.xml"
assert DHAV1W_XML.exists(), f"DHAV1W XML not found at {DHAV1W_XML}"


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(DHAV1W_XML))


GEAR_RATIO = 10.0
KNEE_REDUCTION = 2.0

STIFFNESS_HIP = 40.0
DAMPING_HIP = 1.0
# Measured (xTerra dyno, 2026-11-24): plateau torque and zero-torque speed of the o40 actuator.
# Was 40.0 N.m / 19.0315 rad/s with a linear torque-speed line.
EFFORT_HIP = CURVE_PLATEAU  # 38.71
HIP_NO_LOAD_SPEED = CURVE_ZERO_SPEED  # 24.3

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
#     the action clip / deploy.yaml. Not reachable.
#   WHEEL_MAX_SPEED -- the speed the wheel actually reaches; sets the forward
#     ceiling (x DHAV1W_WHEEL_RADIUS 0.086 m = 3.44 m/s).
WHEEL_NO_LOAD_SPEED = 45.0
WHEEL_MAX_SPEED = 40.0
WHEEL_JOINT_FRICTIONLOSS = 0.2
# DERIVED from the two speeds above, which over-determine the joint: the viscous
# term is whatever puts the free-spin balance at WHEEL_MAX_SPEED, i.e. available
# torque exactly cancelling passive losses:
#     sat*(1 - W/v_nl) = frictionloss + damping*W
# At v_nl 45 only 14*(1 - 40/45) = 1.5556 N.m is left at 40 rad/s, so losses
# must stay under that; the result is 0.0339.
# MUST MATCH `damping` on the `wheel` joint class in xmls/dhav1w.xml -- MuJoCo
# reads the XML, this constant only feeds the arithmetic above.
WHEEL_JOINT_DAMPING = (
    WHEEL_SATURATION_EFFORT * (1.0 - WHEEL_MAX_SPEED / WHEEL_NO_LOAD_SPEED)
    - WHEEL_JOINT_FRICTIONLOSS
) / WHEEL_MAX_SPEED

DHAV1W_HIP_ACTUATOR_CFG = MeasuredDcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
DHAV1W_KNEE_ACTUATOR_CFG = MeasuredDcMotorActuatorCfg(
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

DHAV1W_HIP_DELAYED_CFG = MeasuredDcMotorActuatorCfg(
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
DHAV1W_KNEE_DELAYED_CFG = MeasuredDcMotorActuatorCfg(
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

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    # Starter's training wheel contact (condim 3, sliding friction only). Rolling resistance is the
    # calibrated drag force in mdp/events.py (CURRICULUM_PLAN 6.4, decision D9), never condim 6 here
    # as well, or it is counted twice. conaffinity and the wheel solimp are set to the evaluator's
    # MJCF values in env_cfg.py (CURRICULUM_PLAN 6.7, D2 / D6).
    condim={_wheel_regex: 3, ".*_collision": 1},
    priority={_wheel_regex: 1},
    friction={_wheel_regex: (0.6,)},
    solimp={_wheel_regex: (0.9, 0.95, 0.023)},
    contype=1,
    conaffinity=0,
)

DHAV1W_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_ACTUATOR_CFG,
        DHAV1W_KNEE_ACTUATOR_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)

DHAV1W_ARTICULATION_DELAYED = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_DELAYED_CFG,
        DHAV1W_KNEE_DELAYED_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_dhav1w_robot_cfg(delayed: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=DHAV1W_ARTICULATION_DELAYED if delayed else DHAV1W_ARTICULATION,
    )


DHAV1W_ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
}

DHAV1W_WHEEL_ACTION_SCALE: dict[str, float] = {".*_wheel_joint": 5.0}

DHAV1W_WHEEL_VEL_LIMIT = WHEEL_NO_LOAD_SPEED

DHAV1W_WHEEL_RADIUS = 0.086


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get_dhav1w_robot_cfg())
    viewer.launch(robot.spec.compile())
