"""Write a ``params/deploy.yaml`` for mjlab training runs.

Schema-identical to the descriptor :mod:`xterra_loco.deploy.isaaclab_writer`
emits, so consumers read mjlab and IsaacLab runs through the same code path:
per-joint action scales, kp/kd/effort, the ordered policy obs contract, spawn
height and control rate all come from the run itself rather than defaults.

``observations`` term names are emitted under the IsaacLab canonical names
(``velocity_commands``/``joint_pos_rel``/…); the mjlab cfg-dict keys
(``command``/``joint_pos``/…) are just different labels for the same tensors.

Schema v2 (``schema_version: 2``) contract:

* ``history_size`` is the TOTAL number of stacked frames the policy input
  holds; the deprecated ``history_length`` alias means PAST frames
  (= ``history_size - 1``) so legacy ``length + 1`` consumers stay correct.
  mjlab's obs-group ``history_length`` is already the total frame count, so
  we emit ``history_size = H`` and ``history_length = H - 1``.
* ``history_layout`` names how the stacked frames are laid out in the policy
  input vector. mjlab flattens each obs term's history buffer oldest->newest
  and concatenates PER TERM, and the stock ``MLPModel`` actor eats that vector
  verbatim, so mjlab runs emit ``term_major_oldest_first``::

      [cmd_t0..cmd_t5, angvel_t0..angvel_t5, ..., pose_t0..pose_t5]

  A descriptor with NO ``history_layout`` field is a legacy HIM/IsaacLab run
  and means ``step_major_newest_first`` (``[frame_t, frame_t-1, ...]``, each
  frame all terms) — the layout the deleted HIM estimator was trained on.
  Consumers MUST honour this: feeding the wrong layout produces silent garbage,
  never an error.
* ``history_backfill_first_frame: true``: on reset every history slot is
  seeded with the first live frame (mjlab ``CircularBuffer`` first-append
  semantics), not zeros.
* ``raw_action_clip`` is the symmetric bound the RAW policy output was
  clamped to during training (null = unclamped).
* ``pose_command`` carries the base-pose trained bounds plus the reference
  ``nominal_height`` the height command deviates from (null when the run has
  no base-pose command term). The height command is a DEVIATION in metres,
  0 = nominal; ``height_range`` is in that same frame.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# mjlab actor-obs key -> IsaacLab canonical deploy.yaml name.
_OBS_NAME_MAP = {
    "command": "velocity_commands",
    "joint_pos": "joint_pos_rel",
    "joint_vel": "joint_vel_rel",
    "actions": "last_action",
}


def _resolve_per_joint(value, joint_names: list[str], what: str) -> list[float]:
    """Resolve a scalar / {regex: value} mapping to a per-joint list."""
    if isinstance(value, (int, float)):
        return [float(value)] * len(joint_names)
    if isinstance(value, dict):
        out = []
        for jn in joint_names:
            for pat, v in value.items():
                if pat == jn or re.fullmatch(pat, jn):
                    out.append(float(v))
                    break
            else:
                raise RuntimeError(f"no {what} entry matches joint {jn!r}")
        return out
    raise RuntimeError(f"unsupported {what} spec type {type(value).__name__}")


def _per_joint_actuator_params(entity_cfg, joint_names: list[str]) -> dict[str, list]:
    """kp / kd / effort per joint from the entity's actuator cfgs.

    Also carries the torque-speed model when the actuator has one
    (``DcMotorActuatorCfg``): ``saturation_effort`` (stall torque) and
    ``velocity_limit`` (no-load speed), both JOINT-side — the space the
    actuator clips in, so a geared joint like the DHAV-1 knee reports 2x the
    motor torque and half the motor speed. Consumers need these to reproduce
    the training torque limit instead of assuming a flat effort cap.
    """
    actuators = getattr(getattr(entity_cfg, "articulation", None), "actuators", None) or ()
    out: dict[str, list] = {
        "stiffness": [], "damping": [], "effort_limit": [],
        "kind": [], "saturation_effort": [], "velocity_limit": [],
    }
    for jn in joint_names:
        matched = None
        for act in actuators:
            for expr in getattr(act, "target_names_expr", ()):  # regex over joint names
                if expr == jn or re.fullmatch(expr, jn):
                    matched = act
                    break
            if matched is not None:
                break
        if matched is None:
            raise RuntimeError(f"no actuator cfg matches joint {jn!r}")
        # Velocity actuators (e.g. dhav1w wheels) carry no stiffness — the
        # drive is pure damping toward the velocity target; kp = 0 matches the
        # deploy-side implicit-velocity-drive convention.
        out["stiffness"].append(float(getattr(matched, "stiffness", 0.0) or 0.0))
        out["damping"].append(float(matched.damping))
        out["effort_limit"].append(float(matched.effort_limit))
        sat = getattr(matched, "saturation_effort", None)
        v_nl = getattr(matched, "velocity_limit", None)
        if sat is not None and v_nl is not None:
            # measured_curve: xTerra's dyno curve (sat = plateau torque, velocity_limit = zero-torque
            # speed, same limit when braking); dc_motor: mjlab's linear law
            is_measured = type(matched).__name__ == "MeasuredDcMotorActuatorCfg"
            out["kind"].append("measured_curve" if is_measured else "dc_motor")
            out["saturation_effort"].append(float(sat))
            out["velocity_limit"].append(float(v_nl))
        else:
            # Ideal PD / builtin drive: flat torque cap, no torque-speed droop.
            out["kind"].append("ideal_pd")
            out["saturation_effort"].append(None)
            out["velocity_limit"].append(None)
    return out


def _serialize_obs_terms(actor_group_cfg) -> list[dict]:
    """Ordered policy obs terms with canonical names, scale, clip, noise."""
    out = []
    for name, term in actor_group_cfg.terms.items():
        entry: dict = {
            "name": _OBS_NAME_MAP.get(name, name),
            "func": getattr(term.func, "__name__", str(term.func)),
        }
        if term.scale is not None:
            entry["scale"] = (
                float(term.scale)
                if isinstance(term.scale, (int, float))
                else list(term.scale)
            )
        if term.clip is not None:
            entry["clip"] = [float(term.clip[0]), float(term.clip[1])]
        if term.noise is not None:
            noise_out = {"type": type(term.noise).__name__}
            for attr in ("n_min", "n_max", "mean", "std"):
                v = getattr(term.noise, attr, None)
                if v is not None:
                    noise_out[attr] = float(v)
            entry["noise"] = noise_out
        params_out = {
            k: v for k, v in (term.params or {}).items()
            if isinstance(v, (str, int, float, bool))
        }
        if params_out:
            entry["params"] = params_out
        out.append(entry)
    return out


def dump_deploy_descriptor(
    env: "ManagerBasedRlEnv",
    log_dir: str,
    num_one_step_obs: int | None = None,
    raw_action_clip: float | None = None,
) -> None:
    """Write ``<log_dir>/params/deploy.yaml`` for an mjlab velocity run."""
    import yaml

    cfg = env.cfg
    robot = env.scene["robot"]
    entity_cfg_ = cfg.scene.entities["robot"]
    actuator_cfgs = getattr(getattr(entity_cfg_, "articulation", None), "actuators", None) or ()

    def _actuated(jn: str) -> bool:
        return any(
            expr == jn or re.fullmatch(expr, jn)
            for act in actuator_cfgs
            for expr in getattr(act, "target_names_expr", ())
        )

    # Model joint order minus unactuated joints (e.g. the floating base) —
    # this is the action-vector order the policy emits.
    joint_names = [jn for jn in robot.all_joint_names if _actuated(jn)]

    def _term_joint_names(act_cfg) -> list[str]:
        """The joints an action term drives, in natural model order (mjlab
        resolves actuator_names against model order regardless of pattern
        order — see Entity.find_joints_by_actuator_names)."""
        pats = tuple(getattr(act_cfg, "actuator_names", ()) or ())
        if not pats:
            return list(joint_names)
        return [
            jn
            for jn in joint_names
            if any(p == jn or re.fullmatch(p, jn) for p in pats)
        ]

    # One entry per ActionTerm, declaration order; each term's joint_names /
    # scale cover ONLY that term's joints, so concatenating the per-term blocks
    # reproduces the policy's flat action layout (dhav1w interleaves position
    # and velocity terms per leg).
    actions_block: dict = {}
    action_joint_order: list[str] = []
    for term_name, act_cfg in cfg.actions.items():
        scale = getattr(act_cfg, "scale", None)
        if scale is None:
            continue
        term_joints = _term_joint_names(act_cfg)
        action_joint_order.extend(term_joints)
        kind = "position" if "Position" in type(act_cfg).__name__ else (
            "velocity" if "Velocity" in type(act_cfg).__name__ else "other"
        )
        block: dict = {
            "kind": kind,
            "joint_names": term_joints,
            "scale": _resolve_per_joint(scale, term_joints, "action scale"),
            "use_default_offset": bool(getattr(act_cfg, "use_default_offset", True)),
        }
        clip = getattr(act_cfg, "clip", None)
        if clip:
            # {regex: (lo, hi)} -> {joint_name: [lo, hi]} (sim2sim reads by name).
            clip_out = {}
            for jn in term_joints:
                for pat, bounds in clip.items():
                    if pat == jn or re.fullmatch(pat, jn):
                        clip_out[jn] = [float(bounds[0]), float(bounds[1])]
                        break
            if clip_out:
                block["clip"] = clip_out
        actions_block[term_name] = block

    entity_cfg = cfg.scene.entities["robot"]
    gains = _per_joint_actuator_params(entity_cfg, joint_names)

    default_joint_pos = [float(v) for v in robot.data.default_joint_pos[0].tolist()]
    init_pos = getattr(entity_cfg.init_state, "pos", (0.0, 0.0, 0.0))

    actor_group = cfg.observations["actor"]
    sim_dt = float(cfg.sim.mujoco.timestep)
    decimation = int(cfg.decimation)

    # mjlab obs-group history_length is the TOTAL stacked frame count.
    history_size = int(getattr(actor_group, "history_length", 1) or 1)

    # Command metadata (duck-typed over cfg.commands): the deployed
    # controller needs the trained bounds to clamp operator input — neither
    # is recoverable from the obs terms alone.
    #   pose_command:  any cfg exposing default_height + ranges.height/pitch/roll
    #   twist_command: any cfg exposing ranges.lin_vel_x/lin_vel_y/ang_vel_z
    #                  (the trained velocity envelope; the controller refuses
    #                  a configured deploy envelope beyond it)
    pose_command = None
    twist_command = None
    commands_cfg = getattr(cfg, "commands", None) or {}
    for _cname, ccfg in (commands_cfg.items() if hasattr(commands_cfg, "items") else ()):
        ranges = getattr(ccfg, "ranges", None)
        if ranges is None:
            continue
        if (
            pose_command is None
            and getattr(ccfg, "default_height", None) is not None
            and all(hasattr(ranges, a) for a in ("height", "pitch", "roll"))
        ):
            # The height command is a DEVIATION from the nominal stance
            # height: 0 = nominal, height_range in the same frame.
            # `nominal_height` is the reference the deviation applies to —
            # informational, NOT a command value (the nominal command is
            # [0, 0, 0]).
            #
            # The key deliberately REPLACES the pre-2026-07-25
            # `nominal: [h, 0, 0]`, which carried an ABSOLUTE height command.
            # The swap is the compatibility gate: neither a new consumer nor an
            # old one can silently misread the other's descriptor.
            pose_command = {
                "nominal_height": float(ccfg.default_height),
                "height_range": [float(ranges.height[0]), float(ranges.height[1])],
                "pitch_range": [float(ranges.pitch[0]), float(ranges.pitch[1])],
                "roll_range": [float(ranges.roll[0]), float(ranges.roll[1])],
            }
        if (
            twist_command is None
            and all(hasattr(ranges, a)
                    for a in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
        ):
            twist_command = {
                "lin_vel_x": [float(ranges.lin_vel_x[0]), float(ranges.lin_vel_x[1])],
                "lin_vel_y": [float(ranges.lin_vel_y[0]), float(ranges.lin_vel_y[1])],
                "ang_vel_z": [float(ranges.ang_vel_z[0]), float(ranges.ang_vel_z[1])],
            }

    deploy = {
        "schema_version": 2,
        "joint_names": joint_names,
        # Flat action-vector joint order = per-term joints concatenated in
        # term declaration order. Equals joint_names for single-term robots.
        "action_joint_order": action_joint_order,
        "actions": actions_block,
        "default_joint_pos": default_joint_pos,
        "init_pos_z": float(init_pos[2]),
        "stiffness": gains["stiffness"],
        "damping": gains["damping"],
        "effort_limit": gains["effort_limit"],
        # Torque-speed model, per joint, JOINT-side (optional key: descriptors
        # written before 2026-07-23 omit it and consumers must fall back to a
        # flat effort cap). kind is "dc_motor" or "ideal_pd" per joint; the
        # dc_motor law applied at training time is
        #   v_corner = v_nl * (1 + effort_limit / sat)
        #   v_c      = clamp(dq, -v_corner, +v_corner)
        #   tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
        #   tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
        #   tau      = clamp(tau_desired, tau_min, tau_max)
        # and the measured_curve law (legs, CP 6.6) is the one in actuator.measured_curve:
        #   tau_max(w) = (sat / plateau) * clamp(min(plateau, c0 - c1 w' - c2 w'^2), 0),  w' = |dq| * w0 / v_nl
        #   (zero for w' >= w0), the same limit when braking: tau = clamp(tau_desired, -tau_max, tau_max)
        "actuator": {
            "kind": gains["kind"],
            "saturation_effort": gains["saturation_effort"],
            "velocity_limit": gains["velocity_limit"],
            # kind "measured_curve" (xTerra's dyno fit, CP 6.6): its formula and coefficients
            **({"measured_curve": measured_curve_block()} if "measured_curve" in gains["kind"] else {}),
        },
        "observations": _serialize_obs_terms(actor_group),
        "policy_dt": sim_dt * decimation,
        "decimation": decimation,
        "sim_dt": sim_dt,
        # Canonical v2 field: TOTAL stacked frames. The deprecated alias
        # history_length below means PAST frames (history_size - 1) so
        # legacy "+ 1" consumers keep working against v2 files.
        "history_size": history_size,
        "history_length": history_size - 1,
        # See the module docstring: mjlab's obs manager concatenates each
        # term's own oldest->newest history, so the actor input is term-major.
        "history_layout": "term_major_oldest_first",
        "history_backfill_first_frame": True,
        "num_one_step_obs": num_one_step_obs,
        # Symmetric bound the RAW policy action was clamped to during training
        # (RslRlVecEnvWrapper clip_actions). Per-joint target bounds are
        # raw_action_clip * scale; consumers must use this, not legacy defaults.
        "raw_action_clip": float(raw_action_clip) if raw_action_clip else None,
        "pose_command": pose_command,
        "twist_command": twist_command,
    }
    out_path = os.path.join(log_dir, "params", "deploy.yaml")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump(deploy, f, sort_keys=False)
    print(f"[INFO] Wrote deploy descriptor: {out_path}")


# --------------------------------------------------------------------------- #
# Final-model additions (IMPLEMENTATION_GUIDE WP9, CP 6.6, 9.1, 12.4)           #
# --------------------------------------------------------------------------- #
def measured_curve_block() -> dict:
    """xTerra's measured leg torque-speed curve (CP 6.6), as ``assets/dhav1w/measured_actuator.py`` applies it."""
    from xterra_loco.mjlab.assets.dhav1w import measured_actuator as ma

    return {
        "source": "xTerra dyno fit 2026-11-24 (hip/thigh motoring side, joint side)",
        "plateau": float(ma.CURVE_PLATEAU),
        "c0": float(ma.CURVE_C0),
        "c1": float(ma.CURVE_C1),
        "c2": float(ma.CURVE_C2),
        "zero_speed": float(ma.CURVE_ZERO_SPEED),
        "formula": ("w = |dq| * zero_speed / velocity_limit; "
                    "f = 0 if w >= zero_speed else clamp(min(plateau, c0 - c1*w - c2*w^2), 0); "
                    "tau_max = f * saturation_effort / plateau; tau = clamp(tau_desired, -tau_max, tau_max) "
                    "(braking uses the same limit)"),
        "per_joint": "saturation_effort = plateau torque, velocity_limit = zero-torque speed (knee: 2x torque, "
                     "half speed)",
    }


def cg_band_block(table: dict, above_h0: float, below_h0: float, floor_abs: float, floor_below_h0: float) -> dict:
    """The CG height band the policy was polished with (CP 9.1, RR 4.1): the speed table (linear interpolation,
    end values held) and the stance-relative bounds (delta_lo = ``below_h0``)."""
    r = lambda xs, k=4: [round(float(x), k) for x in xs]  # noqa: E731
    return {
        "v": r(table["v"], 3),
        "h_lo": r(table["h_lo"]),
        "h_safe": r(table["h_safe"]),
        "h_limit": r(table["h_limit"]),
        "interpolation": "linear in |v|, end values held",
        "upper_above_h0": float(above_h0),
        "lower_below_h0": float(below_h0),
        "lower_bound": "max(h_lo(v), h0 - lower_below_h0)",
        "hard_floor": f"max({floor_abs}, h0 - {floor_below_h0})",
    }


def stateful_wrapper_block(limits: list[float], frames: int, k_slot: float, e_max: float, gyro_scale: float,
                           governor: dict) -> dict:
    """``final.pt``'s hidden state and its reset rule (CP 12.4: allowed only when deploy.yaml declares it).
    ``limits`` = ``DeployWrapper.limits()``: [vx_min, vx_max, vy_max, wz_max, acc, brake, a_lat, wz_floor, gov]."""
    vx_min, vx_max, vy_max, wz_max, acc, brake, a_lat, wz_floor, _ = (float(x) for x in limits)
    return {
        "stateful": True,
        "kind": "command_shaper_and_heading_slots",
        "module": "xterra_loco/deploy/wrapper.py:DeployWrapper",
        "state": ["shaped forward command per robot", "governor hold timer and speed limit per robot",
                  "integrated gyro yaw and heading reference per robot",
                  f"rings of the last {frames} shaped vx / wz commands and heading errors per robot"],
        "reset_rule": ("a robot's state resets when its input is a back-filled first observation: every one of "
                       "the history frames identical in base_ang_vel, projected_gravity and joint_vel "
                       "(history_backfill_first_frame); a change of batch size resets every robot"),
        "order": ["clamp", "governor", "shaper", "turn_limit", "rewrite command in every history frame",
                  "heading slots"],
        "vx_clip": [round(vx_min, 3), round(vx_max, 3)],
        "vy_clip": [round(-vy_max, 3), round(vy_max, 3)],
        "wz_clip": [round(-wz_max, 3), round(wz_max, 3)],
        "vx_rise_mps2": acc,
        "vx_fall_mps2": brake,
        "turn_limit": f"|wz| <= clip({a_lat} / |vx_shaped|, {wz_floor}, {wz_max})",
        "governor": governor,
        "heading_slots": {"joint_pos_slots": [3, 7, 11, 15], "sign": [1.0, -1.0, 1.0, -1.0], "gain": float(k_slot),
                          "e_max_rad": float(e_max),
                          "integrates": f"newest base_ang_vel z / {gyro_scale} and the shaped wz, dt = policy_dt"},
    }


def finalize_deploy_descriptor(deploy: dict, *, wrapper_limits: list[float], frames: int, k_slot: float,
                               e_max: float, gyro_scale: float, governor: dict, band: dict | None,
                               band_cfg: dict | None = None) -> dict:
    """The deploy.yaml of ``final.pt``: the run's descriptor plus the command limits = the frozen cap (the wrapper
    clamp), the pose command at zero, the measured actuator curve, the CG band and the wrapper declaration."""
    out = dict(deploy)
    vx_min, vx_max, vy_max, wz_max = (float(x) for x in wrapper_limits[:4])
    out["history_size"] = int(frames)
    out["history_length"] = int(frames) - 1
    out["twist_command"] = {"lin_vel_x": [vx_min, vx_max], "lin_vel_y": [-vy_max, vy_max],
                            "ang_vel_z": [-wz_max, wz_max]}
    pc = dict(out.get("pose_command") or {})
    pc.update({"height_range": [0.0, 0.0], "pitch_range": [0.0, 0.0], "roll_range": [0.0, 0.0],
               "note": "pose command held at 0 in training and at deploy (CP 7.2)"})
    out["pose_command"] = pc
    act = dict(out.get("actuator") or {})
    act["measured_curve"] = measured_curve_block()
    out["actuator"] = act
    if band is not None:
        if band_cfg is None:
            from xterra_loco.deploy.wrapper import curriculum_cfg

            C = curriculum_cfg()
            band_cfg = {"above_h0": C.CG_BAND_ABOVE_H0, "below_h0": C.CG_BAND_BELOW_H0,
                        "floor_abs": C.CG_HARD_FLOOR_ABS, "floor_below_h0": C.CG_HARD_FLOOR_BELOW_H0}
        out["cg_band"] = cg_band_block(band, **band_cfg)
    out["stateful_wrapper"] = stateful_wrapper_block(wrapper_limits, frames, k_slot, e_max, gyro_scale, governor)
    return out
