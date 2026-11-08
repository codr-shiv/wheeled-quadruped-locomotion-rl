"""Wheel-cap ladder for the stride-roll task (plan: "Server 1: wheel-cap line").

State lives in ``env._xt_speed_stride`` (a plain dict, persisted by the runner's ``_xt_speed*``
convention): ladder step ``k``, ``wheel_cap`` (read by ``WheelCapVelocityAction``), the gate band
``v_lo``/``v_hi`` (read by ``stride_terms.gate``), the command cap, and the decision window.

Promotion (every ``decision_interval_steps``): over settled steps whose forward TARGET exceeds
``cap_speed + exceed_margin``, the mean achieved forward speed must itself exceed
``cap_speed + exceed_margin`` (impossible by rolling: the wheels are capped), and fewer than
``max_fall_frac`` of those episodes may end in a fall. ``passes_to_promote`` consecutive passes
move the ladder up one step; the last step removes the override.

Per-env statistics are accumulated once per control step by ``accumulate`` (called from
``stride_terms.leg_state`` when it computes a new step) and collected here at reset, before
the command term's reset clears anything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_STATE = "_xt_speed_stride"
_ACC = "_xt_stride_acc"
_ACC_KEYS = ("n", "vx", "contrib", "alt")


def accumulate(env, s: dict) -> None:
    """Add this step's settled above-cap samples to the per-env accumulators."""
    st = getattr(env, _STATE, None)
    if not st or st.get("cap_speed") is None:
        return
    term = env.command_manager.get_term("twist")
    target = getattr(term, "target", None)
    settle = getattr(term, "settle_left", None)
    if target is None or settle is None:
        return
    acc = getattr(env, _ACC, None)
    if acc is None:
        acc = {k: torch.zeros(env.num_envs, device=env.device) for k in _ACC_KEYS}
        setattr(env, _ACC, acc)
    thr = st["cap_speed"] + st["exceed_margin"]
    sel = ((target[:, 0] > thr) & (settle <= 0.0) & ~term.is_standing_env).float()
    acc["n"] += sel
    acc["vx"] += sel * torch.nan_to_num(s["vx"])
    acc["contrib"] += sel * torch.nan_to_num(s["contrib"])
    acc["alt"] += sel * torch.nan_to_num(s["alternation"])


def _set_step(env, st: dict, cfg, k: int) -> None:
    # Lazy: importing the config package registers the tasks, which import this module.
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.stride_roll_cfg import ladder_values

    v = ladder_values(cfg, k)
    st.update(k=v["k"], wheel_cap=v["wheel_cap"], cap_speed=v["cap_speed"], cmd_cap=v["cmd_cap"],
              v_lo=v["v_lo"], v_hi=v["v_hi"], streak=0)


def stride_ladder(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    cfg=None,
) -> dict[str, torch.Tensor]:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.stride_roll_cfg import STRIDE_ROLL

    cfg = cfg or STRIDE_ROLL
    st = getattr(env, _STATE, None)
    if st is None:
        st = {"exceed_margin": cfg.exceed_margin, "last_decision": 0, "eps": 0.0, "falls": 0.0,
              "sums": {k: 0.0 for k in _ACC_KEYS}, "log": {}}
        _set_step(env, st, cfg, 0)
        setattr(env, _STATE, st)
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

    acc = getattr(env, _ACC, None)
    if acc is not None and env.common_step_counter > 0 and env_ids.numel() > 0:
        had = acc["n"][env_ids] > 0
        for k in _ACC_KEYS:
            st["sums"][k] += float(acc[k][env_ids].sum())
            acc[k][env_ids] = 0.0
        st["eps"] += float(had.sum())
        st["falls"] += float((had & env.termination_manager.terminated[env_ids]).sum())

    if env.common_step_counter - st["last_decision"] >= cfg.decision_interval_steps:
        st["last_decision"] = int(env.common_step_counter)
        s = st["sums"]
        n = s["n"]
        fall_frac = st["falls"] / st["eps"] if st["eps"] > 0 else 0.0
        mean_vx = s["vx"] / n if n > 0 else float("nan")
        status = 0.0  # 0 wait / final, 1 hold, 2 pass, 3 promote
        if st["cap_speed"] is not None and n >= cfg.min_eval_steps:
            need = st["cap_speed"] + cfg.exceed_margin
            falls_ok = st["eps"] < cfg.min_fall_episodes or fall_frac <= cfg.max_fall_frac
            if mean_vx >= need and falls_ok:
                st["streak"] += 1
                status = 2.0
                if st["streak"] >= cfg.passes_to_promote:
                    _set_step(env, st, cfg, st["k"] + 1)
                    status = 3.0
            else:
                st["streak"] = 0
                status = 1.0
        st["log"] = {
            "above_vx": mean_vx,
            "above_leg_contrib": s["contrib"] / n if n > 0 else float("nan"),
            "above_alternation": s["alt"] / n if n > 0 else float("nan"),
            "above_steps": n,
            "above_falls": fall_frac,
            "status": status,
        }
        st["sums"] = {k: 0.0 for k in _ACC_KEYS}
        st["eps"] = 0.0
        st["falls"] = 0.0

    # Command ranges follow the ladder; lateral and yaw are fixed.
    term = env.command_manager.get_term(command_name)
    r = term.cfg.ranges
    r.lin_vel_x = (-min(st["cmd_cap"], cfg.x_reverse_limit), st["cmd_cap"])
    r.lin_vel_y = (-cfg.y_range, cfg.y_range)
    r.ang_vel_z = (-cfg.yaw_range, cfg.yaw_range)

    out = {
        "step": st["k"],
        "wheel_cap": st["wheel_cap"] if st["wheel_cap"] is not None else 0.0,
        "cap_speed": st["cap_speed"] if st["cap_speed"] is not None else 0.0,
        "cmd_cap": st["cmd_cap"],
        "v_lo": st["v_lo"],
        "v_hi": st["v_hi"],
        "streak": st["streak"],
        **st["log"],
    }
    return {k: torch.tensor(float(v)) for k, v in out.items()}
