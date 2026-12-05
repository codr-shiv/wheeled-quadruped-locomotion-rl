"""Removed 2026-12-06 from the training package (PBT fine-tune discarded): the PBT reward-group env of e2e_env_cfg.py
(lines 455-584 + the _PBT_FREEZE_FORCES hook, default off) and the E2E-PBT task registration of __init__.py. Exact
previous files: git show HEAD:<path>."""
            params={"cap": float(td["cap"]), "gate_v": float(C.WHEEL_ROLL_LIMIT)})
    return cfg


# --------------------------------------------------------------------------- #
# PBT reward-group search (fine_tune/PBT_PORT_PLAN.md; mechanism of the old fine_tuning branch's
# docs/PBT_IMPLEMENTATION_PLAN.md G.2). REF = S4V's selected checkpoint; the task is S4V's environment unchanged
# (user 2026-12-01: wide x kernel kept, S4V's moving force ADR kept) with four reward GROUPS multiplied by the
# member's scales. Tracking + stand_hold = anchor (x1), constraints = fixed (x1). The scales come from the config
# (`fine_tune.scales`, a per-segment copy of configs/pipeline.yaml via XT_E2E_CONFIG), never from an env var.
# --------------------------------------------------------------------------- #
REWARD_GROUPS = {
    "G1": ("lin_vel_z_l2", "ang_vel_xy_l2", "flat_orientation_l2", "upward", "nose_down_rate",
           "ride_attitude_rate", "cg_circle", "cg_rate"),
    "G2": ("joint_pos_penalty", "joint_deviation_hip", "joint_mirror", "stand_still"),
    "G3": ("feet_air_time_step", "feet_air_time_variance", "diagonal_pair_gait", "stroke_headroom",
           "stumble_reflex"),
    "G4": ("joint_torques_l2", "joint_acc_l2", "joint_acc_wheel_l2", "joint_power", "action_rate_l2",
           "smoothness_legs", "contact_forces"),
}
REWARD_ANCHOR = ("track_lin_vel_x_exp", "track_lin_vel_x_progress", "track_lin_vel_y_exp", "track_ang_vel_z_exp",
                 "track_lin_vel_x_wide", "stand_hold")
REWARD_FIXED = ("base_height", "cg_outside", "joint_pos_limits", "soft_torque_limit", "undesired_contacts",
                "self_clearance", "fall_penalty")
PBT_BASE_STAGE = "S4V"
_PBT_SHOWN: set = set()
# speedmax (docs/speed6/SPEEDMAX_METHOD.md, user 2026-12-02): the speed-6 env (REF's config: payload critic,
# thigh_drive, sustained_torque) with a fifth group G5 = thigh_drive (own speed lever, range x0.5-x2) and
# sustained_torque FIXED (motor protection). Selected by `fine_tune.mode: speedmax` in the segment config; every
# reward term must then fall in exactly one bucket (checked when the env is built).
SPEEDMAX_GROUPS = {**REWARD_GROUPS, "G5": ("thigh_drive",)}
SPEEDMAX_FIXED = REWARD_FIXED + ("sustained_torque",)


def reward_buckets(mode: str | None) -> tuple[dict, tuple, tuple]:
    """(groups, anchor, fixed) of a PBT mode: None = search v2 on S4V, "speedmax"/"robustmaxnew" = speed-6 search."""
    if mode in (None, "", "v2"):
        return REWARD_GROUPS, REWARD_ANCHOR, REWARD_FIXED
    if mode in ("speedmax", "robustmaxnew"):
        return SPEEDMAX_GROUPS, REWARD_ANCHOR, SPEEDMAX_FIXED
    raise ValueError(f"fine_tune.mode: unknown {mode!r} (allowed: v2, speedmax, robustmaxnew)")


def check_partition(rewards: dict, mode: str | None) -> None:
    """Every reward term in exactly one of groups / anchor / fixed (speedmax: nothing may be left unclassified)."""
    groups, anchor, fixed = reward_buckets(mode)
    buckets = [n for g in groups.values() for n in g] + list(anchor) + list(fixed)
    dup = sorted({n for n in buckets if buckets.count(n) > 1})
    if dup or set(buckets) != set(rewards):
        raise ValueError(f"fine_tune.mode {mode}: reward buckets do not partition the task's rewards: duplicates "
                         f"{dup}, unclassified {sorted(set(rewards) - set(buckets))}, missing "
                         f"{sorted(set(buckets) - set(rewards))}")


def apply_reward_scales(rewards: dict, scales: dict, groups: dict | None = None, strict: bool = True) -> dict:
    """Copy of ``rewards`` with every term of each named group x its factor (dict order kept). strict=False (speedmax
    play env only, which has no training-only terms such as thigh_drive) skips absent terms."""
    groups = REWARD_GROUPS if groups is None else groups
    out = dict(rewards)
    for group, factor in scales.items():
        if group not in groups:
            raise ValueError(f"fine_tune.scales: unknown group {group!r}; allowed {sorted(groups)}")
        factor = float(factor)
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"fine_tune.scales: factor for {group} must be finite and > 0, got {factor}")
        for name in groups[group]:
            if name not in out and not strict:
                continue
            if name not in out:
                raise KeyError(f"fine_tune.scales: term {name!r} of {group} is not in this task's rewards")
            out[name] = dataclasses.replace(out[name], weight=out[name].weight * factor)
    return out


def pbt_scales(P: dict | None = None) -> dict:
    """The member's scales from the config's `fine_tune.scales` ({} = every group x1)."""
    P = load_pipeline_cfg() if P is None else P
    scales = (P.get("fine_tune") or {}).get("scales") or {}
    if not isinstance(scales, dict):
        raise ValueError("fine_tune.scales must be a mapping, e.g. {G3: 2.0}")
    return scales


_PBT_FREEZE_FORCES = [False]


def pbt_freeze_forces(P: dict | None = None) -> bool:
    """`fine_tune.freeze_forces` (search v2 option B): S4's force ADR ranges frozen at XT_E2E_CARRIED (REF's)."""
    P = load_pipeline_cfg() if P is None else P
    return bool((P.get("fine_tune") or {}).get("freeze_forces", False))


def pbt_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """REF's environment (S4V: cap from XT_E2E_CAP, DR from XT_E2E_CARRIED) with the reward groups scaled; with
    fine_tune.freeze_forces the force ranges are frozen at XT_E2E_CARRIED too (no force ADR)."""
    freeze = pbt_freeze_forces()
    _PBT_FREEZE_FORCES[0] = freeze
    try:
        cfg = e2e_env_cfg(PBT_BASE_STAGE, play=play)
    finally:
        _PBT_FREEZE_FORCES[0] = False
    if freeze and ("frozen", play) not in _PBT_SHOWN:
        _PBT_SHOWN.add(("frozen", play))
        d = cfg.events["xt_adr_sample"].params["dims"] if "xt_adr_sample" in cfg.events else {}
        print("[XT_PBT_FORCES] frozen " + json.dumps({k: [v.get("init_lo"), v.get("init_hi")] for k, v in d.items()
                                                      if k in load_pipeline_cfg()["force_dims"]}, sort_keys=True))
    scales = pbt_scales()
    mode = (load_pipeline_cfg().get("fine_tune") or {}).get("mode")
    is_sm = mode in ("speedmax", "robustmaxnew")
    if is_sm and not play:   # the play env (built at task registration) drops training-only terms
        check_partition(cfg.rewards, mode)
    cfg.rewards = apply_reward_scales(cfg.rewards, scales, reward_buckets(mode)[0],
                                      strict=not (play and is_sm))
    key = json.dumps({k: float(v) for k, v in scales.items()}, sort_keys=True)
    if key not in _PBT_SHOWN:          # printed once per process (the cfg is built at import for task registration)
        _PBT_SHOWN.add(key)
        print(f"[XT_PBT_SCALES] {key}")
        for n, t in cfg.rewards.items():
            print(f"[XT_PBT_SCALES]   {n:28s} {t.weight:+.6g}")
    return cfg


def e2e_stage_builder(stage: str):
    def build(play: bool = False) -> ManagerBasedRlEnvCfg:
        return e2e_env_cfg(stage, play=play)
    build.__name__ = f"dhav1w_e2e_{stage.lower()}_env_cfg"
    return build


__all__ = ["e2e_env_cfg", "e2e_stage_builder", "load_pipeline_cfg", "STAGES", "EXTRA_STAGES", "BASE_OF"]

# --- __init__.py ---
#     )
# 
# # PBT reward-group search (fine_tune/PBT_PORT_PLAN.md): S4V's environment with the config's fine_tune.scales applied.
# from .e2e_env_cfg import pbt_env_cfg as _pbt_env_cfg  # noqa: E402
# 
# register_mjlab_task(
#     task_id="xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT",
#     env_cfg=_pbt_env_cfg(),
#     play_env_cfg=_pbt_env_cfg(play=True),
#     rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
#     runner_cls=Dhav1wSymmetryRunner,
# )
# 
# register_mjlab_task(
#     task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
