"""Every number of the training design, in one place (CURRICULUM_PLAN.md v2.6, REWARD_REFERENCE.md v2.4).

Each constant names the design section it comes from (``CP x.y`` = curriculum plan, ``RR x.y`` = reward
reference, ``Dn`` = decision n in IMPLEMENTATION_GUIDE.md section 0.4). Code never retypes these numbers:
it imports them from here. If a number you need is not here, it is not decided; ask, don't invent it.

The rolling limit ``V_ROLL`` is measured before launch (CP 6.4, ``scripts/calibrate_rolling.py``) and read
from ``calibration/rolling.json``; until that file exists the expected value 3.0 m/s is used and
``V_ROLL_MEASURED`` is False (the launcher refuses a long run then).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

_REPO = Path(__file__).resolve().parents[6]
CALIBRATION_FILE = _REPO / "calibration" / "rolling.json"


def _calibration() -> dict:
    try:
        return json.loads(CALIBRATION_FILE.read_text())
    except (OSError, ValueError):
        return {}


_CAL = _calibration()

# --------------------------------------------------------------------------- #
# Decisions (IMPLEMENTATION_GUIDE 0.4). Defaults are the decided values.       #
# --------------------------------------------------------------------------- #
CG_BAND_RULES = "branch"              # D1
SELF_CONTACT_PHYSICS = True           # D2
YAW_GATE_SPEED_REWARDS = True         # D3
CMD_FF_HEAD = True                    # D3
HIGH_GRIP_TAIL_FROM = "S5a"           # D4
CEILING_MARGIN = 0.3                  # D5
HIPS_FREE_IN_TURNS = True             # D6
EVAL_WHEEL_SOLIMP = True              # D6
PUSH_ANYWHERE = True                  # D6
PLACEMENT_AGILITY_RELAX = False       # D6 (not taken)
LR_FLOOR = 1.0e-4                     # D7
MAX_DEMOTIONS_PER_DECISION = 1        # D7
RATE_HINGE = True                     # D8
ROLLING_MODEL = "drag"                # D9
GOVERNOR = False                      # D10
H0_FROM_P2 = True                     # D11
BANK_INTO_TURN = False                # D12
STANDING_GATE_INCLUDES_YAW = True     # D13
YAW_TARGET_CORRECTS_HEADING = True    # D14
DIAGONAL_GAIT_RATE_CAP = True         # D15
STOP_TRACKS_PROFILE = True            # D16
PROGRESS_SCALED_TRACKING = True       # D17
KERB_LIFT_PAST_EDGE = True            # D18
KERB_SINGLE_WHEEL_OK = True           # D18
PENALTY_SUM_CAP = 60.0                # D19, per second

# --------------------------------------------------------------------------- #
# Timing (CP A.1)                                                             #
# --------------------------------------------------------------------------- #
SIM_DT = 0.005
DECIMATION = 4
STEP_DT = SIM_DT * DECIMATION          # 0.02 s, 50 Hz
EPISODE_S = 14.0
SEGMENT_S = 7.0
STEPS_PER_ITER = 24
NUM_ENVS = 4096
ACTOR_HISTORY_LEN = 50
LSTM_FRAMES = 6
DECISION_STEPS = 350                   # CP 4.2: one decision every 7 s
POOL_WINDOWS = 3                       # CP 4.2
PAUSE_DECISIONS_AFTER_CHANGE = 3       # CP 3.1

# --------------------------------------------------------------------------- #
# Robot geometry and limits (RR 0.3)                                          #
# --------------------------------------------------------------------------- #
WHEEL_RADIUS = 0.086
WHEEL_FREE_SPIN_SPEED = 3.44
V_ROLL = float(_CAL.get("v_roll", 3.0))       # measured rolling limit (CP 6.4)
V_ROLL_MEASURED = "v_roll" in _CAL
DRAG_COEFF = float(_CAL.get("c", 0.116))     # rolling drag c (CP 6.4)
FRONT_HIP_X = 0.224
TRUNK_FRONT_X = 0.178
TRUNK_HALF = (0.178, 0.10)
TRUNK_FRONT_EDGE_STANCE_H = 0.384
TRUNK_TOP_STANCE_H = 0.497              # payload heights are measured from here (RR 4.1)
STANCE_BASE_HEIGHT = 0.44049
STANCE_CG_OFFSET_X = -0.031
HIP_CLIP_RAD = 0.419
TILT_TERMINATE_RAD = 0.9                # RR 12.1 (52 deg)
FRONT_EDGE_TERMINATE_H = 0.192          # RR 12.1
CG_HARD_FLOOR_ABS = 0.24                # RR 4.1
CG_HARD_FLOOR_BELOW_H0 = 0.08
CG_HARD_FLOOR_STEPS = 3
CG_HARD_FLOOR_PUSH_GRACE_S = 0.3

# --------------------------------------------------------------------------- #
# Stages (CP 2, CP 10)                                                        #
# --------------------------------------------------------------------------- #
STAGES = ("S1", "S2", "S3", "S4", "S5a", "S5b", "S5c")


@dataclass(frozen=True)
class StageLimits:
    cap_x_max: float            # forward cap ceiling inside the stage (inf = MuJoCo ceiling only)
    row_cap_max: int
    rho_max: float
    max_iters: int | None       # None = until its exit holds
    dials: tuple[str, ...]      # dials that may promote in this stage


STAGE_LIMITS = {
    "S1": StageLimits(1.0, 2, 0.5, 2000, ("rho",)),
    "S2": StageLimits(float("nan"), 5, 0.8, 3000, ("cap_x", "row_cap", "cap_y", "rho")),   # nan = V_ROLL
    "S3": StageLimits(float("inf"), 10, 0.85, 4000, ("cap_x", "cap_obs", "row_cap", "cap_y", "rho")),
    "S4": StageLimits(float("inf"), 10, 0.85, None, ("cap_x", "cap_obs")),
    "S5a": StageLimits(float("inf"), 10, 1.0, 750, ("rho",)),
    "S5b": StageLimits(float("inf"), 10, 1.0, 500, ()),
    "S5c": StageLimits(float("inf"), 10, 1.0, 750, ()),
}
PROMOTION_PRIORITY = ("cap_x", "cap_obs", "row_cap", "cap_y", "rho")   # CP 3.1
STAGE_EXIT_CONSECUTIVE = 2                                             # CP 10

# S1 exit (CP 10)
S1_MAX_FALLS = 0.05
S1_MAX_POSE_ERR = 0.05
S1_MAX_DRIFT = 0.10
S1_SPOT_TURN_REL_ERR = 0.30
# S2 exit
S2_CAP_X_BELOW_VROLL = 0.1
S2_RHO = 0.8
S2_ROW_CAP = 5
S2_LARGE_TURN_REL_ERR = 0.70
S2_STOP_FALLS = 0.02
# S3 exit
S3_CAP_X_ABOVE_VROLL = 0.6
S3_CAP_Y = 0.5
S3_CAP_Y_REL_ERR = 0.30
S3_KERB_SUCCESS = 0.80
# S4 exit
S4_CAP_X_STABLE_DECISIONS = 80
S4_CAP_X_AT_CEILING_DECISIONS = 40
S4_CAP_OBS_STABLE_DECISIONS = 40
S4_LARGE_TURN_REL_ERR = 0.50
# S5 guards
S5_MAX_FALLS = 0.08
S5_MAX_FLIGHT = 0.02
S5_MAX_SPEED_DROP = 0.15

# Deployability gate (CP 10)
DEPLOY_CG_LOW_FRAC = 0.05            # CG more than 5 cm below stance
DEPLOY_CG_LOW_M = 0.05
DEPLOY_ZONE1_MIN = 0.90
DEPLOY_ZONE4_MAX = 0.01
DEPLOY_SELF_GAP_M = 0.02
DEPLOY_SELF_GAP_FRAC = 0.01
DEPLOY_FRONT_WHEEL_BEHIND_HIP_M = 0.02
DEPLOY_FRONT_WHEEL_OK_MIN = 0.95
DEPLOY_HIP_P99_DEG = 10.0
DEPLOY_FRONT_KNEE_P01_M = 0.19

# --------------------------------------------------------------------------- #
# Predictor (CP 3.3)                                                          #
# --------------------------------------------------------------------------- #
P2_SPEED_BANDS = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0))
P2_GATES = {
    "vel_mps": 0.25, "vel_fast_mps": 0.50,   # fast = 5-8 m/s band
    "h_cm": 2.0, "cg_xy_cm": 1.5, "mass_kg": 1.0,
    "contact_acc": 0.92, "fn_frac": 0.20, "mu": 0.25,
    "h0_cm": 2.0,                            # D11
}
P2_GATE_STREAK = 50
P2_MIN_WARMUP_ITERS = 300
P2_BLEND_ITERS = 300
P2_GIVE_UP_ITER = 2000
P2_BAND_HOLD_FACTOR = 1.5

# --------------------------------------------------------------------------- #
# Caps (CP 4)                                                                 #
# --------------------------------------------------------------------------- #
CAP_X_START = 1.0
CAP_X_STEP = 0.2
CAP_X_STEP_FINE = 0.1          # above 4.5 m/s
CAP_X_FINE_ABOVE = 4.5
CAP_X_ABS_MAX = 10.0
CAP_X_MIN_SAMPLES = 2000
CAP_X_PROMOTE_REL, CAP_X_PROMOTE_ABS = 0.14, 0.15
CAP_X_DEMOTE_REL, CAP_X_DEMOTE_ABS = 0.30, 0.30
CAP_X_MAX_FALLS = 0.08
CAP_X_MAX_SLOW_ERR = 0.25
CAP_X_MAX_STAND_DRIFT = 0.15
CAP_X_MAX_FLIGHT = 0.02        # from S3
CAP_X_MIN_DIAGONAL = 0.80      # from S3
CAP_X_MIN_GAIT_SAMPLES = 500
DEMOTE_FALLS = 0.30            # any cap
EMERGENCY_FALLS = 0.30         # D7: above it every demotion fires
REVERSE_MAX = 2.0

CAP_Y_START, CAP_Y_MAX, CAP_Y_STEP = 0.2, 0.6, 0.1
CAP_Y_MIN_SAMPLES = 500
CAP_Y_PROMOTE_REL, CAP_Y_PROMOTE_ABS = 0.30, 0.10
CAP_Y_DEMOTE_REL, CAP_Y_DEMOTE_ABS = 0.50, 0.20
CAP_Y_MAX_FALLS = 0.08

YAW_RANGE_S1 = 1.0
YAW_RANGE = 2.0

# Top-band thresholds: min(max(k*c, floor), 0.9*c)
BAND_FRAC, BAND_CEIL_FRAC = 0.75, 0.9
BAND_FLOOR_X, BAND_FLOOR_Y = 0.5, 0.2
SLOW_BAND = (0.15, 0.5)
LARGE_TURN_MIN = 0.6
SMALL_TURN = (0.15, 0.6)
SMALL_TURN_MAX_VX = 2.0
SPEED_TURN_MIN_VX = 3.5
SPEED_TURN_MIN_WZ = 0.15
FLIGHT_SPEED = 3.0
EMA_S = 0.5
SETTLE_ACC = 1.5               # m/s^2
SETTLE_EXTRA_S = 1.5

# MuJoCo ceiling (CP 4.3)
CEILING_RAMP_ACC = 0.5

# --------------------------------------------------------------------------- #
# Obstacle cap (CP 5)                                                         #
# --------------------------------------------------------------------------- #
CAP_OBS_START, CAP_OBS_STEP, CAP_OBS_FLOOR = 2.5, 0.25, 2.0
CAP_OBS_MIN_STRIKES = 200
CAP_OBS_PROMOTE = {"success": 0.90, "falls": 0.05, "stalls": 0.05}
CAP_OBS_DEMOTE = {"success": 0.75, "falls": 0.12}
STRIKE_CMD_FRAC = 0.75
STRIKE_WINDOW_S = 2.0
STRIKE_FORCE_N = 30.0
STRIKE_TILT_DEG = 45.0
STALL_FRAC_OF_TARGET = 0.5
STALL_MIN_S = 1.0

# --------------------------------------------------------------------------- #
# Robustness rho (CP 6.2, 6.3)                                                #
# --------------------------------------------------------------------------- #
RHO_STEP = 0.025
RHO_HEALTHY_STREAK = 2
RHO_MAX_FALLS_UP = 0.08
RHO_DEMOTE_FALLS = 0.20
RHO_MAX_ZONE4 = 0.01
ROBUST_LOCK_CAP_X = 2.0
ROBUST_LOCK_RHO = 0.5
ROBUST_LOCK_MAX_DECISIONS = 60
ROBUST_LOCK_ROW_CAP = 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# (rho = 0, rho = 1)
PAYLOAD_COM_X = (0.025, 0.10)
PAYLOAD_COM_Y = (0.07, 0.10)
PAYLOAD_COM_Z_MAX = (0.10, 0.18)       # above the trunk top surface
PUSH_FORCE_LO = (50.0, 150.0)
PUSH_FORCE_HI = (120.0, 300.0)
FRICTION_LO = (0.35, 0.25)
FRICTION_HI = (1.2, 1.25)
FRICTION_LOW_TAIL = (0.2, 0.25)        # 15 % of draws at rho = 1, scaled by rho
FRICTION_LOW_TAIL_FRAC = 0.15
FRICTION_HIGH_TAIL = (1.25, 1.6)       # D4: from S5a
FRICTION_HIGH_TAIL_FRAC = 0.15

# Always on (CP 6.2)
PAYLOAD_UNLOADED_FRAC = 0.40
PAYLOAD_KG = (0.0, 12.0)
PAYLOAD_BOX_HALF = (0.10, 0.08, 0.05)
MOVING_PAYLOAD_FRAC = 0.15
MOVING_PAYLOAD_MAX_M = 0.05
MOVING_PAYLOAD_DURATION_S = (1.0, 2.0)
FRICTION_REDRAW_S = (2.5, 4.0)
FRICTION_REDRAW_FRAC = 0.5
FRICTION_HIGH_GRIP_FRAC = 0.2
FRICTION_HIGH_GRIP = (1.0, 1.25)
PUSH_INTERVAL_S = (4.0, 8.0)
PUSH_DURATION_S = (0.08, 0.12)
PUSH_LATERAL_FRAC = 0.7
PUSH_LATERAL_SPREAD_DEG = 30.0
PUSH_LONG_FRAC = 0.2
PUSH_LONG_DURATION_S = (0.3, 1.0)
PUSH_LONG_SCALE = 0.35
PUSH_TRUNK_FRAC = 0.4                  # D6: 60 % on leg and wheel bodies
PUSH_LEG_SCALE = 0.5

# Evaluator realism (CP 6.1)
NOISE_JOINT_POS = 0.01
NOISE_JOINT_VEL = 0.5
NOISE_GYRO = 0.05
NOISE_GYRO_TAIL = 0.2
NOISE_GYRO_TAIL_FRAC = 0.10
NOISE_GRAVITY = 0.05
NOISE_WHEEL_VEL = 0.5
GYRO_BIAS = 0.01
ENCODER_BIAS = 0.015
CMD_JITTER_ABS = 0.05
CMD_JITTER_REL = 0.02
CMD_DEAD_BAND = 0.05
ACTUATOR_DELAY_STEPS = (1, 4)

# Rolling drag fallback ramp (CP 6.4)
DRAG_RAMP_HOLD_FLIGHT = 0.07
DRAG_RAMP_BACK_FLIGHT = 0.12

# Collision matched to the evaluator's MJCF (CP 6.7)
EVAL_WHEEL_SOLIMP_VALUE = (0.9, 0.95, 0.001)

# --------------------------------------------------------------------------- #
# Lanes (CP 7.1). One draw per robot per new target from these tables.         #
# --------------------------------------------------------------------------- #
LANES = ("stop", "at_cap", "low_speed", "probe", "skate", "transition", "turn", "speed_turn",
         "obstacle", "slippery", "uniform")
LANE_ID = {n: i for i, n in enumerate(LANES)}
LANE_ID.update({"dash": 11, "full_stick": 12})   # episode-start overlays (commands agent); -1 = standing
CMD_FF_WZ_GAIN = 4.5                  # D3 CmdFFHead init gain (v2 value)
CMD_JITTER_SMOOTH = 0.5               # CP 6.1 "lightly smoothed" (EMA factor, commands agent)
STANDING_SHARE = {"S1": 0.40, "S2": 0.12, "S3": 0.12, "S4": 0.12, "S5a": 0.12, "S5b": 0.12, "S5c": 0.12}
LANE_SHARES = {   # % of moving robots; each sums to 100
    "S1": {"at_cap": 20, "low_speed": 15, "turn": 20, "uniform": 45},
    "S2": {"stop": 8, "at_cap": 30, "low_speed": 15, "probe": 5, "turn": 20, "speed_turn": 10, "uniform": 12},
    "S3": {"stop": 6.2, "at_cap": 30, "low_speed": 9.3, "probe": 3.9, "skate": 7.8, "transition": 7.8,
           "turn": 15.5, "speed_turn": 7.8, "obstacle": 11.7},
    "S4": {"stop": 6.6, "at_cap": 40, "low_speed": 8.2, "probe": 4.1, "skate": 8.2, "transition": 4.1,
           "turn": 8.2, "speed_turn": 8.2, "obstacle": 12.4},
    "S5a": {"stop": 8, "at_cap": 35, "low_speed": 12, "transition": 5, "turn": 10, "speed_turn": 10,
            "obstacle": 10, "uniform": 10},
    "S5b": {"stop": 8, "at_cap": 35, "low_speed": 12, "transition": 5, "turn": 10, "speed_turn": 10,
            "obstacle": 10, "uniform": 10},
    "S5c": {"stop": 8, "at_cap": 35, "low_speed": 12, "transition": 5, "turn": 10, "speed_turn": 10,
            "obstacle": 10, "slippery": 10},
}
DASH_SHARE = 0.15            # of episode starts
FULL_STICK_SHARE = {"S1": 0.0}   # 0.05 from S2
FULL_STICK_SHARE_DEFAULT = 0.05
LANE_NO_GATE = ("stop", "probe", "skate", "transition", "speed_turn", "slippery")
AT_CAP_BAND = 0.10
LOW_SPEED_RANGE = (0.15, 0.5)
PROBE_GAIN, PROBE_ABS = 1.2, 0.5
DASH_FRAC = (0.7, 1.0)
STOP_FIRST_FRAC = (0.6, 1.0)
SKATE_MARGIN = {"S3": (0.25, 0.5), "S4": (0.25, 1.0)}
TRANSITION_START = 2.0
TRANSITION_BELOW = 0.3
TRANSITION_ABOVE = (0.3, 1.0)
TRANSITION_RAMP = (1.0, 3.0)
TURN_SIDESTEP_VX = (0.0, 0.5)
TURN_SIDESTEP_VY_FRAC = (0.1, 1.0)
TURN_SPOT_VX = (0.0, 2.0)
SPEED_TURN_VX_MIN = 3.0
SPEED_TURN_WZ = (0.3, 0.8)
FAST_TURN_FRAC = 0.30
OBSTACLE_CMD_FRAC = (0.75, 1.0)
OBSTACLE_MAX_WZ = 0.3
OBSTACLE_FAST_RUN_FRAC = 0.5
SLIPPERY_FRICTION = (0.1, 0.35)
SLIPPERY_MAX_SPEED = 3.0

# Lane leash shares (CP 7.1 column "Leashed"); 1.0 = always
LANE_LEASH = {"at_cap": 0.75, "low_speed": 0.75, "probe": 0.75, "skate": 1.0, "transition": 1.0,
              "turn": 0.75, "speed_turn": 1.0, "obstacle": 0.5, "slippery": 0.75, "stop": 0.0, "uniform": 0.75}

# Shaping (CP 7.2)
RAMP_X_ACC = (1.0, 4.0)
RAMP_Y_ACC = 2.0
RAMP_YAW_ACC = (1.0, 4.0)
LEASH_AHEAD = 1.0
JUMP_FRAC = 0.15
DELAYED_TURN_FRAC = 0.5
DELAYED_TURN_S = (1.0, 3.0)
TURN_LAT_ACC = 3.0
TURN_MU_FRAC = 0.9
TURN_LIMIT_CLIP = (0.3, 2.0)
SIDEWAYS_FADE = (1.5, 2.0, 0.2)        # full below 1.5, -100 % per 2 m/s, floor 20 %
WRAPPER_IN_LOOP_FRAC = 0.40            # from S2, straight segments
WRAPPER_LANES = ("at_cap", "skate", "transition")

# Deploy wrapper (CP 12.4)
DEPLOY_ACC = 3.0
DEPLOY_BRAKE = 3.0
DEPLOY_VY_MAX = 0.6
DEPLOY_WZ_MAX = 2.0
HEADING_SLOT_K = 2.0
HEADING_SLOT_EMAX = 0.5
GOVERNOR_RATE = 1.5
GOVERNOR_BELOW_VROLL = 0.4
GOVERNOR_HOLD_S = 1.0
GOVERNOR_RELEASE_ACC = 1.5

# --------------------------------------------------------------------------- #
# Terrain (CP 8)                                                              #
# --------------------------------------------------------------------------- #
TILE_SIZE = 24.0
TERRAIN_ROWS = 20
TERRAIN_BORDER = 150.0
ROW_CAP_ABS_MAX = 10
TERRAIN_SHARES = {"flat": 0.35, "random_rough": 0.14, "slopes": 0.08, "blocks": 0.10, "kerbs": 0.15,
                  "step_downs": 0.08, "fast_obstacles": 0.10}
OBSTACLE_TILES = ("blocks", "kerbs", "step_downs", "fast_obstacles")
TRACKING_TILES = ("flat",)
FALL_TILES = ("flat", "random_rough", "slopes")
ROUGH_RANGE = (0.005, 0.10)
SLOPE_DEG = 20.0
BLOCKS_RANGE = (0.04, 0.14)
KERB_RANGE = (0.07, 0.13)
KERB_SPACING = 2.5
STEP_DOWN_RANGE = (0.05, 0.10)
FAST_OBSTACLE_RANGE = (0.04, 0.16)
TERRAIN_UP_REL = 0.2
TERRAIN_DOWN_REL = 0.5
TERRAIN_SLACK_M = 0.71
TERRAIN_MIN_EXPECTED_M = 2.0
ROW_CAP_PROMOTE_WITHIN = 1.0
ROW_CAP_MAX_FALLS_UP = 0.10
ROW_CAP_DEMOTE_FALLS = 0.20
ROW_CAP_LIMIT = {"S1": 2, "S2": 5, "S3": 10, "S4": 10, "S5a": 10, "S5b": 10, "S5c": 10}

# Grass (S5b)
GRASS_FRAC = (0.2, 0.3)
GRASS_CRR_MAX = 0.03

# --------------------------------------------------------------------------- #
# CG band (CP 9.1, RR 4.1, D1)                                                #
# --------------------------------------------------------------------------- #
# The starting table and its interpolation are cg_implementation's, unchanged (D1): BAND_V, BAND_H_SAFE,
# BAND_H_LIMIT and H_LO_FLOOR in rl/cg_physics.py (CgBand interpolates linearly between speed bins).
CG_BAND_H_LO_START = 0.28           # = cg_physics.H_LO_FLOOR
CG_BAND_ABOVE_H0 = 0.04
CG_BAND_BELOW_H0 = 0.05
CG_BAND_UPPER_FACTOR = 0.2          # RR 4.1 lambda_hi
CG_BAND_EVERY_ITERS = 250

# --------------------------------------------------------------------------- #
# Reward schedule (RR 12.3, CP 9)                                             #
# --------------------------------------------------------------------------- #
WHEEL_PLACEMENT_W = (-0.3, -0.5)
WHEEL_PLACEMENT_RAMP_ITERS = 1000
WHEEL_SLIP_W = {"S5a": -0.05, "S5b": -0.05, "S5c": -0.1}
STRAIGHT_YAW_BIAS_FROM = "S2"

# --------------------------------------------------------------------------- #
# PPO and exploration (CP 11)                                                 #
# --------------------------------------------------------------------------- #
PPO_KL = 0.005
PPO_CLIP = 0.2
PPO_EPOCHS = 5
PPO_MINI_BATCHES = 8
PPO_GAMMA = 0.99
PPO_LAMBDA = 0.95
PPO_LR = 1.0e-3
ENTROPY = (0.005, 0.0012, 3000)      # start, end, by iteration
STD_CAP_LEGS, STD_CAP_WHEELS = 2.0, 1.0
STD_FLOOR_LEGS, STD_FLOOR_WHEELS = 0.2, 0.1   # from S4
NOISE_WATCH_RISE = 0.15
NOISE_WATCH_ITERS = 300
LANE_SPEED_ALARM_DROP = 0.30
LANE_SPEED_ALARM_ITERS = 300


@dataclass
class Paths:
    """Per-run files (never shared between runs; CP 14)."""

    ceiling: str = "cap_ceiling.txt"
    cg_band_dir: str = "cg_band"
    checks_dir: str = "_goal"
    git_commit: str = "git_commit.txt"
    git_diff: str = "git_diff.patch"
    extra: dict = field(default_factory=dict)


PATHS = Paths()


def turn_limit(vx: float, mu_min: float = 10.0) -> float:
    """|wz| limit (CP 7.2): clip(a_lat / |vx|, 0.3, 2.0), a_lat = min(3.0, 0.9 mu g)."""
    a_lat = min(TURN_LAT_ACC, TURN_MU_FRAC * mu_min * 9.81)
    lo, hi = TURN_LIMIT_CLIP
    return min(max(a_lat / max(abs(vx), 1e-6), lo), hi)


assert all(abs(sum(v.values()) - 100.0) < 1e-6 for v in LANE_SHARES.values()), "lane shares must sum to 100"
assert abs(sum(TERRAIN_SHARES.values()) - 1.0) < 1e-9
assert math.isclose(STEP_DT, 0.02)
