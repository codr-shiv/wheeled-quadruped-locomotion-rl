"""Shared state between commands, events, gates, rewards and the curriculum: the one interface contract.

Two stores live on the env:

* ``curr(env)`` -- the **persistent curriculum state** (stage, every dial, windows, streaks, flags). It is
  a plain dict under ``env._xt_speed_curr``; the runner saves every ``_xt_speed*`` attribute into each
  checkpoint and restores it on ``--resume`` (CURRICULUM_PLAN 14), so a restart continues at the same
  stage, caps, rho, row cap, obstacle cap, blend and terrain levels. Only the curriculum machine writes it
  (``mdp/curriculum_machine.py``); everything else reads it.

* ``step_info(env)`` -- the **per-step blackboard**, cleared at every control step. Producers write their
  keys once per step; consumers read them. Keys and their producer (shapes: B = num_envs):

  ===================  ========================  ===================================================
  key                  producer                  meaning
  ===================  ========================  ===================================================
  lane                 commands                  long[B], LANE_ID of the robot's lane, -1 standing
  target               commands                  [B,3] the segment's target (vx, vy, wz), pre-jitter
  cmd_clean            commands                  [B,3] shaped command before jitter (rewards read it)
  v_ref_xy             commands                  [B,2] tracking target: cmd_clean xy, or the 3 m/s^2
                                                 stop profile during a stop (RR 0.2, D16)
  stopping             commands                  bool[B] inside a stop profile
  settled              commands                  bool[B] judged step (CP 4.1 filter 1)
  standing             commands                  bool[B] standing lane
  wrapper              commands                  bool[B] this segment goes through deploy/wrapper.py
  wz_target            commands                  [B] yaw target incl. the corrective omega* (D14)
  mu_wheel             events                    [B,4] each wheel's current sliding friction
  mu_min               events                    [B] lowest of the four
  push_recent          events                    bool[B] push active or ended < 1 s ago
  push_active          events                    bool[B] push acting now
  payload_kg           events                    [B]
  h0                   events / cg_state         [B] stance CG height with this robot's payload
  air_set              gates                     long[B] bitmask of airborne wheels FL=1 FR=2 RL=4 RR=8
  g_gait               gates                     [B] RR 0.4 gait gate
  leg_need, hip_need   gates                     [B]
  K                    gates                     [B,4] struck-leg exemption (0 inside the 0.3 s window)
  strike_new           gates                     bool[B,4] a new edge strike on an obstacle tile
  strike_past          gates                     bool[B,4] the struck wheel got past its edge
  stall_s              gates                     [B] seconds stalled under a moving command
  tile                 xt_state.tile_ids         long[B] terrain type index (TERRAIN_SHARES order)
  ===================  ========================  ===================================================

Rules: a producer writes each key at most once per step; a consumer that finds a key missing uses the
documented default (``get(env, key, default)``), never computes it itself. Tile ids come from
``tile_ids(env)``, built from the terrain generator's sub-terrain order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

CURR_ATTR = "_xt_speed_curr"
STEP_ATTR = "_xt_step_info"
PREV_ATTR = "_xt_step_info_prev"

WHEELS = ("FL", "FR", "RL", "RR")
WHEEL_BIT = {"FL": 1, "FR": 2, "RL": 4, "RR": 8}
DIAGONAL_SETS = (0, 1 | 8, 2 | 4)          # none, {FL,RR}, {FR,RL}


def _defaults() -> dict:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return {
        "version": 1,
        "stage": "S1",
        "stage_iter0": 0,                 # iteration the current stage began
        "iteration": 0,
        "decision": 0,
        "cap_x": C.CAP_X_START,
        "cap_y": C.CAP_Y_START,
        "cap_obs": C.CAP_OBS_START,
        "rho": 0.0,
        "row_cap": 2,
        "yaw_range": C.YAW_RANGE_S1,
        "ceiling": float("inf"),          # MuJoCo ceiling, per run (CP 4.3)
        "frozen": False,                  # cap_x and cap_obs frozen (end of S4)
        "robust_lock_released": False,
        "lock_decisions": 0,
        "pause": 0,                       # interlock pause, decisions left
        "rotation": 0,                    # interlock rotation position
        "ramp": None,                     # name of the continuous ramp running, or None
        "ramp_iter0": 0,
        "p2_streak": 0, "p2_blend": 0.0, "p2_passed": False,
        "wheel_placement_w": C.WHEEL_PLACEMENT_W[0],
        "rho_streak": 0,
        "windows": {},                    # dial -> list of window dicts (last POOL_WINDOWS)
        "stable": {"cap_x": 0, "cap_obs": 0, "at_ceiling": 0},
        "exit_streak": 0,
        "noise_ref": None,                # (iteration, std_legs, std_wheels)
        "noise_rising": False,
        "lane_speed_ref": {},
        "flags": [],                      # log lines of anything flagged
        "history": [],                    # one record per decision (trimmed)
    }


def curr(env: "ManagerBasedRlEnv") -> dict:
    """The persistent curriculum state (created with defaults on first use; restored by the runner)."""
    st = getattr(env, CURR_ATTR, None)
    if st is None:
        st = _defaults()
        setattr(env, CURR_ATTR, st)
    else:
        for k, v in _defaults().items():   # forward-compatible resume: new keys get their defaults
            st.setdefault(k, v)
    return st


def step_info(env: "ManagerBasedRlEnv") -> dict:
    """The per-step blackboard, cleared when the control step changes."""
    step = int(env.common_step_counter)
    info = getattr(env, STEP_ATTR, None)
    if info is None or info.get("_step") != step:
        if info is not None:
            setattr(env, PREV_ATTR, info)
        info = {"_step": step}
        setattr(env, STEP_ATTR, info)
    return info


def put(env: "ManagerBasedRlEnv", key: str, value: Any) -> None:
    step_info(env)[key] = value


def get(env: "ManagerBasedRlEnv", key: str, default: Any = None) -> Any:
    """This step's value; else the previous step's (producers that run after the consumer, e.g. commands
    and events after rewards, are one step late); else ``default``."""
    info = step_info(env)
    if key in info:
        return info[key]
    prev = getattr(env, PREV_ATTR, None)
    if prev is not None and key in prev:
        return prev[key]
    return default


def tile_names(env: "ManagerBasedRlEnv") -> list[str]:
    t = env.scene.terrain
    gen = None if t is None else t.cfg.terrain_generator
    return [] if gen is None else list(gen.sub_terrains.keys())


def tile_ids(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """long[B]: each robot's terrain-type index (column type), -1 without a generator."""
    info = step_info(env)
    if "tile" in info:
        return info["tile"]
    t = env.scene.terrain
    if t is None or getattr(t, "terrain_types", None) is None:
        ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    else:
        ids = t.terrain_types.long()
    info["tile"] = ids
    return ids


def tile_mask(env: "ManagerBasedRlEnv", names) -> torch.Tensor:
    """bool[B]: robot is on a tile whose type is in ``names``."""
    ids = tile_ids(env)
    all_names = tile_names(env)
    m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for n in names:
        if n in all_names:
            m |= ids == all_names.index(n)
    return m


def stage(env: "ManagerBasedRlEnv") -> str:
    return str(curr(env)["stage"])


def stage_at_least(env: "ManagerBasedRlEnv", name: str) -> bool:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.curriculum_cfg import STAGES

    return STAGES.index(stage(env)) >= STAGES.index(name)
