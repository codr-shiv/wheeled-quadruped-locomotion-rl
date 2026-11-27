"""Shared MuJoCo rollout engine for the checks outside training (CURRICULUM_PLAN 12, WP10).

Every check tool (``goal_watch.py``, ``drift_battery.py``, ``speed_sweep.py``, ``stress_terrain.py``,
``audit/deploy_audit.py``, ``view_cog.py``) rolls the exported ``final.pt`` out through this module, so
they all share one control law, one observation builder and one fall definition:

* **Policy and robot** exactly as the evaluator replays them: ``eval_policy_dhav1w.build_runtime`` reads
  ``deploy.yaml`` (joint order, scales, clips, PD gains, history layout and back-fill) and the measured
  leg actuator curve (``_actuator.ActuatorModel`` -> ``measured_actuator``); the robot MJCF is the
  evaluator's (``dhav1w.xml``, conaffinity 1, RK4, 0.5 ms). The deploy wrapper (clamp, 3 m/s^2 shaper,
  turn limit, heading slots) is INSIDE ``final.pt``; the checks feed it the raw stick command.
* **Only the environment changes** (CP 12.1 "No physics-changing evaluators"): payload as a child body
  of ``base`` at (kg, x, y, z) in the base frame, pushes as forces, terrain, ground friction
  (``_scene_builder.with_ground_friction``), sensor noise and gyro bias added to the RAW sensor values
  before clip and scale (CP 6.1), commands, and the physics time step (CP 12.1 time-step check).
* **Fall** = the evaluator's definition: |roll| or |pitch| >= 70 deg, or any contact between a non-wheel
  robot geom and the ground / an obstacle. Self-contact (robot-robot, the MJCF has conaffinity 1) is
  logged separately and counted as a failure by the gates, not as a fall.

``Scenario`` is a plain picklable record; ``run_many`` runs a list of them on a process pool (CPU only,
``OMP_NUM_THREADS=1``, at most 18 workers) and writes one gzipped CSV per rollout. ``summarize`` turns a
trace into the scalar metrics the gates read; it is pure numpy and unit-tested on synthetic traces.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import importlib.util
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
for _p in (str(SCRIPTS), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_curriculum_cfg():
    """``curriculum_cfg.py`` loaded by path (its package ``__init__`` pulls in mjlab and the GPU stack)."""
    name = "xt_curriculum_cfg"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "xterra_loco/mjlab/tasks/velocity/config/dhav1w/curriculum_cfg.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


CFG = load_curriculum_cfg()

# --------------------------------------------------------------------------- constants (with sources)
FALL_TILT_DEG = 70.0                      # evaluator / PS: 70 deg pitch or roll is a fall (CP 12, task brief)
STANCE_CG_H = 0.354                       # CP 9.1 example: unloaded stance CG height h0
STANCE_BASE_H = CFG.STANCE_BASE_HEIGHT    # 0.44049 m, base height at the calibrated stance
PUSH_N, PUSH_S = 250.0, 0.10              # PS / CP 6.2: 250 N lateral push for 0.1 s
# CP 6.1 sensor noise in RAW units (added before clip and scale) and the constant gyro bias
NOISE_RAW = {"gyro": CFG.NOISE_GYRO, "grav": CFG.NOISE_GRAVITY, "jpos": CFG.NOISE_JOINT_POS,
             "jvel": CFG.NOISE_JOINT_VEL, "wheel_vel": CFG.NOISE_WHEEL_VEL}
GYRO_BIAS = CFG.GYRO_BIAS
ENCODER_BIAS = CFG.ENCODER_BIAS
HIP, THIGH, CALF, WHEEL = [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
LEGS = sorted(HIP + THIGH + CALF)
LEG_NAMES = ("FL", "FR", "RL", "RR")
MAX_WORKERS = 18                          # IMPLEMENTATION_GUIDE 0.2 rule 5


def row_height(rng: tuple[float, float], row: int = CFG.ROW_CAP_ABS_MAX) -> float:
    """Obstacle size of a terrain type at ``row`` (CP 8.2 ranges are row 0 -> row 19, linear)."""
    lo, hi = rng
    return float(lo + (hi - lo) * row / (CFG.TERRAIN_ROWS - 1))


# --------------------------------------------------------------------------- scenario record
@dataclass
class Scenario:
    """One rollout. Plain data (picklable): the command is a spec, not a closure.

    cmd kinds:
      {"kind": "const", "v": [vx, vy, wz]}
      {"kind": "ramp", "acc": 0.5, "vmax": 10.0, "t0": 0.5, "vy": 0, "wz": 0}   forward command rising at acc
      {"kind": "steps", "segs": [[t_start, [vx, vy, wz]], ...]}                 piecewise constant (instant)
      {"kind": "lin", "v": [vx, vy, wz], "t0": 1.0, "t_ramp": 1.0}               linear ramp of every axis
    pushes: ((t_start, force_n, [dx, dy, dz] in the BODY frame, duration_s), ...)
    payload: (kg, x, y, z) of the payload box centre in the base frame.
    """

    name: str
    duration: float
    cmd: dict
    scene: str = "flat"
    payload: tuple = (0.0, 0.0, 0.0, 0.10)
    pushes: tuple = ()
    noise: float = 0.0          # multiple of the CP 6.1 sensor noise
    gyro_bias: float = 0.0      # multiple of the CP 6.1 gyro bias (fixed sign pattern +,-,+ per axis)
    encoder_bias: float = 0.0   # multiple of the CP 6.1 encoder bias (fixed alternating pattern)
    timestep: float | None = None
    policy: str = "main"        # key into the policy map given to run_many
    seed: int = 0
    delay_steps: int = 0        # actuator latency in physics sub-steps (stress test only)
    stop_on_fall: bool = True
    spawn_dz: float | None = None
    tags: tuple = ()
    wheel_mu: tuple | None = None   # stress: sliding friction under each wheel (FL, FR, RL, RR)
    extra: dict = field(default_factory=dict)


def cmd_at(spec: dict, t: float) -> np.ndarray:
    k = spec["kind"]
    if k == "const":
        return np.asarray(spec["v"], dtype=np.float32)
    if k == "ramp":
        vx = float(np.clip(spec["acc"] * (t - spec.get("t0", 0.5)), 0.0, spec["vmax"]))
        return np.asarray([vx, spec.get("vy", 0.0), spec.get("wz", 0.0)], dtype=np.float32)
    if k == "lin":   # every axis ramped linearly from 0 at t0 to v over t_ramp (deploy_audit's ramp)
        a = min(max((t - spec.get("t0", 1.0)) / max(spec.get("t_ramp", 1.0), 1e-6), 0.0), 1.0)
        return np.asarray(spec["v"], dtype=np.float32) * np.float32(a)
    if k == "steps":
        c = [0.0, 0.0, 0.0]
        for ts, v in spec["segs"]:
            if t >= ts:
                c = v
        return np.asarray(c, dtype=np.float32)
    raise ValueError(f"unknown command kind {k!r}")


# --------------------------------------------------------------------------- model + runtime
def build_model(sc: Scenario):
    """Compile the scene with the payload as a rigid child body of ``base`` (no qpos change)."""
    import mujoco

    import _scene_builder as sb

    path = sb.resolve_check_scene(sc.scene)
    kg, px, py, pz = sc.payload
    if kg:
        spec = mujoco.MjSpec.from_file(str(path))
        body = spec.body("base").add_body(name="eval_payload", pos=[px, py, pz])
        g = body.add_geom(name="eval_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=list(CFG.PAYLOAD_BOX_HALF), contype=0, conaffinity=0, rgba=[0.9, 0.4, 0.1, 1])
        g.mass = float(kg)
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(str(path))
    if sc.timestep:
        model.opt.timestep = float(sc.timestep)
    if sc.wheel_mu is not None:
        set_wheel_friction(model, sc.wheel_mu)
    return model


def set_wheel_friction(model, mus) -> None:
    """Sliding friction under each wheel (the stress test's per-wheel ground friction, Terrain.py).
    Only the sliding coefficient; torsion and rolling keep the MJCF values."""
    import mujoco

    import sim2sim_mujoco_dhav1w as drv

    for name, mu in zip(drv.FOOT_GEOM_NAMES, mus):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        model.geom_friction[g, 0] = float(mu)


def load_runtime(policy_path: str, deploy_cfg: str | None = None, raw: bool = False, quiet: bool = True):
    """The evaluator's per-policy setup (``eval_policy_dhav1w.build_runtime``). ``raw``: bypass the deploy
    wrapper -- use ``final_raw.pt`` next to ``final.pt`` if the exporter wrote one, else the wrapper's
    ``actor`` submodule (heading slots then stay zero)."""
    import eval_policy_dhav1w as ev

    buf = io.StringIO()
    with redirect_stdout(buf if quiet else sys.stdout):
        rt = ev.build_runtime(Path(policy_path).stem, str(policy_path), deploy_cfg, False, None,
                              actuator_args=argparse.Namespace(actuator_model="auto", actuator_report=False))
    rt.spawn_yaw = 0.0
    rt.raw_source = None
    if raw:
        import torch

        side = Path(policy_path).with_name("final_raw.pt")
        if side.exists() and side != Path(policy_path):
            rt.policy = torch.jit.load(str(side), map_location="cpu").eval()
            rt.raw_source = "final_raw.pt"
        elif hasattr(rt.policy, "actor"):
            rt.policy = rt.policy.actor
            rt.raw_source = "actor_submodule"
        else:
            raise RuntimeError(f"{policy_path}: no final_raw.pt and no 'actor' submodule; raw probes unavailable")
    return rt


# --------------------------------------------------------------------------- the rollout
class ContactScan:
    """Per physics step: self contacts, non-wheel ground contacts, wheel normal forces."""

    def __init__(self, model, base_id: int):
        import mujoco

        import sim2sim_mujoco_dhav1w as drv
        from _contacts import SelfContactProbe

        root = int(model.body_rootid[base_id])
        self.robot = np.asarray(model.body_rootid)[np.asarray(model.geom_bodyid)] == root
        self.wheel = np.zeros(model.ngeom, dtype=bool)
        self.wheel_slot = {}
        for i, n in enumerate(drv.FOOT_GEOM_NAMES):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
            self.wheel[g] = True
            self.wheel_slot[g] = i
        self.self_probe = SelfContactProbe(model)
        self._f6 = np.zeros(6)
        self.reset_tick()

    def reset_tick(self):
        self.self_n = 0
        self.ground_n = 0
        self.fz = np.zeros(4)
        self.ground_geoms: set[int] = set()

    def step(self, model, data):
        import mujoco

        for ci in range(data.ncon):
            c = data.contact[ci]
            r1, r2 = self.robot[c.geom1], self.robot[c.geom2]
            if r1 and r2:
                continue  # counted by the self probe below
            if r1 != r2:
                g = c.geom1 if r1 else c.geom2
                if self.wheel[g]:
                    mujoco.mj_contactForce(model, data, ci, self._f6)
                    s = self.wheel_slot[g]
                    self.fz[s] = max(self.fz[s], abs(float(self._f6[0])))
                else:
                    self.ground_n += 1
                    self.ground_geoms.add(int(g))
        n, _, _ = self.self_probe.read(model, data)
        self.self_n += n


def ground_below(model, data, p, robot_root: int, geomid=None) -> float:
    """z of the first non-robot surface straight below p (0 if none)."""
    import mujoco

    geomid = np.zeros(1, np.int32) if geomid is None else geomid
    start = np.array(p, np.float64)
    down = np.array([0.0, 0.0, -1.0])
    for _ in range(8):
        dist = mujoco.mj_ray(model, data, start, down, None, 1, -1, geomid)
        if dist < 0:
            return 0.0
        hit = start + down * dist
        if int(model.body_rootid[model.geom_bodyid[int(geomid[0])]]) != robot_root:
            return float(hit[2])
        start = hit + down * 1e-4
    return 0.0


TRACE_KEYS = ("t", "cmd", "pos", "rpy", "v", "w", "cg", "cg_h", "q", "dq", "tau", "tau_lim",
              "wheel_fz", "self_n", "ground_n", "clear", "knee_h", "act")


def rollout(model, data, rt, duration: float, cmd_fn, *, noise: float = 0.0, gyro_bias: float = 0.0,
            encoder_bias: float = 0.0, seed: int = 0, delay_steps: int = 0, spawn_dz: float = 0.0,
            pushes=(), stop_on_fall: bool = True, tick_hook=None, step_hook=None, viewer_hook=None) -> dict:
    """Roll ``rt`` out for ``duration`` s; returns the per-policy-tick trace (``TRACE_KEYS``) plus
    ``fell`` / ``fell_at`` / ``fall_reason`` / ``self_contact_ticks``.

    The control law is ``eval_policy_dhav1w.rollout``'s (PD on legs, damping on wheels, the measured
    torque-speed clip every physics step). ``tick_hook(data, info)`` runs every policy tick and may
    return True to stop; ``step_hook(data)`` runs before every ``mj_step`` (pushes, friction changes);
    ``viewer_hook(data)`` runs after each policy tick (live viewer).
    """
    import mujoco
    import torch

    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv

    idx = ev.index_model(model)
    base = idx.base_id
    nj = drv.NUM_JOINTS
    rng = np.random.default_rng(seed)
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    max_steps = int(round(duration / sim_dt))
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qidx = np.asarray(idx.qpos_idx, dtype=int)
    didx = np.asarray(idx.dof_idx, dtype=int)
    aidx = np.asarray(idx.act_idx, dtype=int)
    wheel_cols = list(drv.WHEEL_COLUMN_IDX)
    leg_cols = [i for i in range(nj) if i not in wheel_cols]
    gbias = gyro_bias * GYRO_BIAS * np.array([1.0, -1.0, 1.0], dtype=np.float32)
    ebias = np.zeros(nj, dtype=np.float32)
    ebias[leg_cols] = encoder_bias * ENCODER_BIAS * np.resize([1.0, -1.0, 1.0], len(leg_cols))
    calf_bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{n}_calf_link") for n in LEG_NAMES]
    robot_root = int(model.body_rootid[base])
    geomid = np.zeros(1, np.int32)

    mujoco.mj_resetData(model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = rt.spawn_z + spawn_dz
    data.qpos[qadr + 3:qadr + 7] = [math.cos(0.5 * rt.spawn_yaw), 0.0, 0.0, math.sin(0.5 * rt.spawn_yaw)]
    data.qpos[qidx] = rt.default_joint_pos
    mujoco.mj_forward(model, data)
    reset = getattr(rt.policy, "reset", None)
    if callable(reset):
        try:
            reset()
        except Exception:  # noqa: BLE001  (a module without a usable reset relies on back-fill detection)
            pass

    scan = ContactScan(model, base)
    T: dict[str, list] = {k: [] for k in TRACE_KEYS}
    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    primed = False
    last_action = np.zeros(nj, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    targets[~pos_mask] = 0.0
    delay_buf: list[np.ndarray] = []
    pose_cmd = rt.cmd_pose
    push_list = [(float(p[0]), float(p[1]), np.asarray(p[2], dtype=np.float64), float(p[3])) for p in pushes]
    fell, fell_at, reason = False, None, None
    self_ticks = 0
    tilt_lim = math.radians(FALL_TILT_DEG)
    torch.set_num_threads(1)

    def _term(name, raw, scale=1.0):
        clip = rt.term_clips.get(name)
        if clip is not None:
            raw = np.clip(raw, clip[0], clip[1])
        return raw * scale

    step = 0
    while step < max_steps:
        if step % decimation == 0:
            t = float(data.time)
            jpos = data.qpos[qidx].astype(np.float32)
            jvel = data.qvel[didx].astype(np.float32)
            rot = drv._rot_from_quat(data.xquat[base])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[base][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, base, rot)
            rpy = drv._rpy_from_rot(rot)
            cmd = cmd_fn(t)

            # ---- fall check on the state reached (evaluator definition) ----
            if t > 0.0 and (abs(rpy[0]) >= tilt_lim or abs(rpy[1]) >= tilt_lim or scan.ground_n > 0):
                if not fell:
                    fell, fell_at = True, t
                    reason = ("tilt" if abs(rpy[0]) >= tilt_lim or abs(rpy[1]) >= tilt_lim else
                              "ground_contact:" + ",".join(sorted(
                                  mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g)
                                  for g in scan.ground_geoms)))

            # ---- observation: raw -> noise (CP 6.1, raw units) -> clip -> scale ----
            av, pg = ang_vel.copy(), proj_grav.copy()
            jp = jpos - rt.default_joint_pos + ebias
            jv = jvel.copy()
            if noise > 0.0:
                s = noise
                av += rng.uniform(-NOISE_RAW["gyro"] * s, NOISE_RAW["gyro"] * s, 3).astype(np.float32)
                pg += rng.uniform(-NOISE_RAW["grav"] * s, NOISE_RAW["grav"] * s, 3).astype(np.float32)
                jp += rng.uniform(-NOISE_RAW["jpos"] * s, NOISE_RAW["jpos"] * s, nj).astype(np.float32)
                jv[leg_cols] += rng.uniform(-NOISE_RAW["jvel"] * s, NOISE_RAW["jvel"] * s, len(leg_cols)).astype(np.float32)
                jv[wheel_cols] += rng.uniform(-NOISE_RAW["wheel_vel"] * s, NOISE_RAW["wheel_vel"] * s,
                                              len(wheel_cols)).astype(np.float32)
            av += gbias
            jp[wheel_cols] = 0.0
            if rt.legacy_jvel_perm is not None:
                jv = jv[rt.legacy_jvel_perm]
            parts = [_term("velocity_commands", cmd), _term("base_ang_vel", av, rt.ang_vel_scale),
                     _term("projected_gravity", pg), _term("joint_pos_rel", jp),
                     _term("joint_vel_rel", jv, rt.joint_vel_scale), _term("last_action", last_action)]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", pose_cmd))
            cur = np.concatenate(parts).astype(np.float32)
            if not primed and rt.backfill_history:
                obs_history = np.tile(cur, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([cur, obs_history[: rt.num_obs_history - rt.num_one_step_obs]])
            primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            net_in = drv._policy_input(obs_history.astype(np.float32), rt.history_layout,
                                       rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                x = torch.from_numpy(np.ascontiguousarray(net_in)).unsqueeze(0)
                a = rt.policy.act_inference(x) if rt.kind == "mlp" else rt.policy(x)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(nj, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()
            for ai in range(nj):
                j = int(rt.action_to_joint[ai])
                raw_t = (float(rt.default_joint_pos[j]) if pos_mask[j] else 0.0) + float(actions[ai]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))

            tau_des = np.where(pos_mask, rt.kp * (targets - jpos) + rt.kd * (-jvel), rt.kd * (targets - jvel))
            tau, lo, hi = rt.actuator.clip(tau_des, jvel)
            cg = data.subtree_com[base].copy()
            gz = ground_below(model, data, cg, robot_root, geomid)
            knee = np.array([data.xpos[b][2] for b in calf_bodies]) - gz
            T["t"].append(t); T["cmd"].append(cmd.copy()); T["pos"].append(data.xpos[base].copy())
            T["rpy"].append(rpy); T["v"].append(lin_vel.astype(np.float64)); T["w"].append(ang_vel.astype(np.float64))
            T["cg"].append(cg); T["cg_h"].append(cg[2] - gz); T["q"].append(jpos.astype(np.float64))
            T["dq"].append(jvel.astype(np.float64)); T["tau"].append(tau)
            T["tau_lim"].append(np.where(tau >= 0, np.abs(hi), np.abs(lo)))
            T["wheel_fz"].append(scan.fz.copy()); T["self_n"].append(scan.self_n); T["ground_n"].append(scan.ground_n)
            T["clear"].append(float(scan.self_probe._last_dmin)); T["knee_h"].append(knee)
            T["act"].append(actions.astype(np.float64))
            if scan.self_n > 0:
                self_ticks += 1
            info = {"t": t, "cmd": cmd, "lin_vel": lin_vel, "ang_vel": ang_vel, "proj_grav": proj_grav,
                    "jpos": jpos, "jvel": jvel, "targets": targets.copy(), "tau": tau, "tau_lo": lo, "tau_hi": hi,
                    "actions": actions, "rpy": rpy, "fell": fell, "scan": scan}
            scan.reset_tick()
            stop = bool(tick_hook(data, info)) if tick_hook is not None else False
            if viewer_hook is not None and viewer_hook(data) is False:
                stop = True
            if stop or (fell and stop_on_fall):
                break

        if delay_steps > 0:
            delay_buf.append(targets.copy())
            if len(delay_buf) > delay_steps + 1:
                delay_buf.pop(0)
            eff = delay_buf[0]
        else:
            eff = targets
        q = data.qpos[qidx]
        dq = data.qvel[didx]
        tau_s = rt.actuator.clip(np.where(pos_mask, rt.kp * (eff - q) + rt.kd * (-dq), rt.kd * (eff - dq)), dq)[0]
        ok = np.isfinite(tau_s)
        data.ctrl[aidx[ok]] = tau_s[ok]
        data.xfrc_applied[base, :] = 0.0
        for (t0, f, d, dur) in push_list:
            if t0 <= data.time < t0 + dur:
                R = data.xmat[base].reshape(3, 3)
                data.xfrc_applied[base, :3] += R @ (f * d / max(np.linalg.norm(d), 1e-9))
        if step_hook is not None:
            step_hook(data)
        mujoco.mj_step(model, data)
        scan.step(model, data)
        step += 1

    out = {k: np.asarray(v, dtype=np.float64) for k, v in T.items()}
    out.update(fell=fell, fell_at=fell_at, fall_reason=reason, self_contact_ticks=self_ticks,
               min_self_clearance=float(scan.self_probe.min_clearance),
               min_clearance_pair=scan.self_probe.min_clearance_pair,
               self_contact_pairs=dict(sorted(scan.self_probe.pair_counts.items(), key=lambda kv: -kv[1])[:6]),
               mass=float(model.body_subtreemass[base]), policy_dt=float(rt.policy_dt),
               sim_dt=float(sim_dt))
    return out


# --------------------------------------------------------------------------- metrics (pure numpy)
def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _pre_fall_mask(t: np.ndarray, tr: dict, margin: float = 0.5) -> np.ndarray:
    if tr.get("fell") and tr.get("fell_at") is not None:
        return t < float(tr["fell_at"]) - margin
    return np.ones_like(t, dtype=bool)


def best_held_speed(t, vx, mask=None, window_s: float = 1.0) -> float:
    """Best ``window_s`` mean of ``vx`` over the samples in ``mask`` (CP 4.3: best 1 s average before
    any fall)."""
    t = np.asarray(t, float)
    vx = np.asarray(vx, float)
    if mask is not None:
        t, vx = t[mask], vx[mask]
    if vx.size == 0:
        return 0.0
    dt = (t[-1] - t[0]) / max(len(t) - 1, 1) if len(t) > 1 else 0.02
    n = max(1, int(round(window_s / max(dt, 1e-6))))
    if vx.size < n:
        return float(vx.mean())
    c = np.convolve(vx, np.ones(n) / n, mode="valid")
    return float(c.max())


def steady_window(t, tr, last_s: float = 3.0) -> np.ndarray:
    t = np.asarray(t, float)
    m = _pre_fall_mask(t, tr)
    if not m.any():
        return m
    end = t[m][-1]
    return m & (t >= end - last_s)


def summarize(tr: dict, sc: Scenario | None = None) -> dict:
    """Scalar metrics of one trace. Works on synthetic traces (tests) with the TRACE_KEYS arrays."""
    t = np.asarray(tr["t"], float)
    out: dict = {"fell": bool(tr.get("fell", False)), "fell_at": tr.get("fell_at"),
                 "fall_reason": tr.get("fall_reason"), "n": int(t.size)}
    if t.size < 3:
        out["fell"] = True
        return out
    cmd = np.asarray(tr["cmd"], float)
    v = np.asarray(tr["v"], float)
    w = np.asarray(tr["w"], float)
    rpy = np.asarray(tr["rpy"], float)
    pos = np.asarray(tr["pos"], float)
    pre = _pre_fall_mask(t, tr)
    W = steady_window(t, tr)
    self_n = np.asarray(tr.get("self_n", np.zeros_like(t)), float)
    out["self_contact_ticks"] = int((self_n > 0).sum())
    out["self_contact"] = bool(out["self_contact_ticks"] > 0)
    clear = np.asarray(tr.get("clear", np.full_like(t, 0.1)), float)
    out["min_self_clearance_m"] = round(float(min(clear.min(), tr.get("min_self_clearance", 1.0))), 4)
    out["roll_max_deg"] = round(math.degrees(float(np.abs(rpy[pre, 0]).max() if pre.any() else np.abs(rpy[:, 0]).max())), 2)
    out["pitch_max_deg"] = round(math.degrees(float(np.abs(rpy[pre, 1]).max() if pre.any() else np.abs(rpy[:, 1]).max())), 2)
    out["speed_best_1s"] = round(best_held_speed(t, v[:, 0], pre), 3)
    out["speed_peak"] = round(float(v[pre, 0].max()) if pre.any() else 0.0, 3)
    out["speed_last3"] = round(float(v[W, 0].mean()) if W.any() else 0.0, 3)
    out["vy_last3"] = round(float(v[W, 1].mean()) if W.any() else 0.0, 3)
    out["wz_last3"] = round(float(w[W, 2].mean()) if W.any() else 0.0, 3)
    c_last = cmd[W].mean(axis=0) if W.any() else cmd[-1]
    if abs(c_last[0]) > 1e-6:
        out["vx_ratio"] = round(out["speed_last3"] / float(c_last[0]), 3)
    if abs(c_last[1]) > 1e-6:
        out["vy_ratio"] = round(out["vy_last3"] / float(c_last[1]), 3)
    if abs(c_last[2]) > 1e-6:
        out["yaw_ratio"] = round(out["wz_last3"] / float(c_last[2]), 3)
    yaw = np.unwrap(rpy[:, 2])
    i_end = np.nonzero(pre)[0][-1] if pre.any() else len(t) - 1
    out["heading_change_deg"] = round(math.degrees(float(yaw[i_end] - yaw[0])), 2)
    out["distance_m"] = round(float(np.linalg.norm(pos[i_end, :2] - pos[0, :2])), 2)
    out["x_end_m"] = round(float(pos[i_end, 0]), 2)
    out["mean_speed"] = round(float(np.linalg.norm(pos[i_end, :2] - pos[0, :2]) / max(t[i_end] - t[0], 1e-6)), 3)
    # bank (CP 12.1 D12; RR 8.1 sign: positive roll lifts the left side, a left turn banks with negative roll)
    if W.any():
        vxw = v[W, 0].mean()
        wzw = w[W, 2].mean()
        lean = -math.copysign(1.0, wzw) * rpy[W, 0].mean() if abs(wzw) > 1e-3 else 0.0
        out["bank_deg"] = round(math.degrees(float(lean)), 2)
        out["bank_target_deg"] = round(math.degrees(min(abs(math.atan(0.9 * vxw * wzw / 9.81)), 0.25)), 2)
    q = np.asarray(tr.get("q", np.zeros((t.size, 16))), float)
    if q.size:
        hip = np.abs(q[:, HIP])
        out["hip_abs_max_deg"] = round(math.degrees(float(hip[pre].max() if pre.any() else hip.max())), 2)
        out["hip_p95_deg"] = round(math.degrees(float(np.percentile(hip[W] if W.any() else hip, 95))), 2)
    tau = np.asarray(tr.get("tau", np.zeros((t.size, 16))), float)
    lim = np.asarray(tr.get("tau_lim", np.ones((t.size, 16))), float)
    if tau.size:
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(lim > 1e-6, np.abs(tau) / lim, 0.0)
        leg = share[:, LEGS][W] if W.any() else share[:, LEGS]
        out["leg_torque_share_mean"] = round(float(leg.mean()), 3)
        out["leg_torque_share_p95"] = round(float(np.percentile(leg, 95)), 3)
        out["hip_torque_share_p95"] = round(float(np.percentile(share[:, HIP][W] if W.any() else share[:, HIP], 95)), 3)
    knee = np.asarray(tr.get("knee_h", np.full((t.size, 4), 0.3)), float)
    if knee.size:
        out["knee_min_m"] = round(float(knee[pre].min() if pre.any() else knee.min()), 4)
    cg_h = np.asarray(tr.get("cg_h", np.full(t.size, STANCE_CG_H)), float)
    out["cg_h_mean"] = round(float(cg_h[W].mean() if W.any() else cg_h.mean()), 4)
    out["base_h_mean"] = round(float(pos[W, 2].mean() if W.any() else pos[:, 2].mean()), 4)
    out["stall_s"] = round(stall_seconds(t[pre], v[pre, 0], cmd[pre, 0]), 2)
    drift_m = (sc.extra.get("drift_m") if sc is not None else None) or tr.get("drift_m")
    if drift_m:
        out.update(drift_at(t, pos, rpy[:, 2], float(drift_m), pre))
    return out


def drift_at(t, pos, yaw, dist: float, mask=None) -> dict:
    """Heading change (from the orientation quaternion, never the integrated gyro: CP 12.1) and sideways
    offset from the starting line of travel when the robot has gone ``dist`` m along its initial heading."""
    pos = np.asarray(pos, float)
    yaw = np.unwrap(np.asarray(yaw, float))
    m = np.ones(len(pos), bool) if mask is None else np.asarray(mask, bool)
    y0 = yaw[0]
    d = pos[:, :2] - pos[0, :2]
    along = d[:, 0] * math.cos(y0) + d[:, 1] * math.sin(y0)
    lat = -d[:, 0] * math.sin(y0) + d[:, 1] * math.cos(y0)
    hit = np.nonzero(m & (along >= dist))[0]
    i = int(hit[0]) if hit.size else int(np.nonzero(m)[0][-1] if m.any() else len(pos) - 1)
    return {"drift_reached": bool(hit.size), "drift_along_m": round(float(along[i]), 2),
            "drift_lateral_m": round(float(lat[i]), 3), "drift_heading_deg": round(math.degrees(float(yaw[i] - y0)), 3),
            "drift_time_s": round(float(np.asarray(t, float)[i]), 2)}


def settled_mask(t, vcmd, acc: float = CFG.SETTLE_ACC, extra: float = CFG.SETTLE_EXTRA_S) -> np.ndarray:
    """CP 4.1 settled steps: after a command change, |dv| / 1.5 m/s^2 + 1.5 s."""
    t, vcmd = np.asarray(t, float), np.asarray(vcmd, float)
    out = np.zeros(t.size, bool)
    until, prev = -1.0, 0.0
    for i in range(t.size):
        if abs(vcmd[i] - prev) > 0.05:
            until = t[i] + abs(vcmd[i] - prev) / acc + extra
            prev = vcmd[i]
        out[i] = t[i] >= until
    return out


def stall_seconds(t, vx, vcmd, frac: float = CFG.STALL_FRAC_OF_TARGET, min_s: float = CFG.STALL_MIN_S) -> float:
    """Seconds spent in stalls: on settled steps (CP 4.1), below ``frac`` x the command (command
    > 0.5 m/s) for at least ``min_s`` in a row (CP 5 stall definition)."""
    t, vx, vcmd = (np.asarray(a, float) for a in (t, vx, vcmd))
    if t.size < 2:
        return 0.0
    dt = float(np.median(np.diff(t)))
    slow = settled_mask(t, vcmd) & (vcmd > 0.5) & (vx < frac * vcmd)
    total, run = 0.0, 0
    for s in list(slow) + [False]:
        if s:
            run += 1
        else:
            if run * dt >= min_s:
                total += run * dt
            run = 0
    return total


# --------------------------------------------------------------------------- trace I/O
def write_trace_csv(path: Path, tr: dict) -> None:
    """One gzipped CSV per rollout (v2 filled the disk at ~1.2 GB per check with plots and raw CSVs)."""
    cols, blocks = [], []
    for k in TRACE_KEYS:
        a = np.asarray(tr.get(k, []), float)
        if a.ndim == 1:
            a = a[:, None]
        if a.size == 0:
            continue
        cols += [k] if a.shape[1] == 1 else [f"{k}{i}" for i in range(a.shape[1])]
        blocks.append(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        if blocks:
            n = min(b.shape[0] for b in blocks)
            for row in np.hstack([b[:n] for b in blocks]):
                w.writerow([f"{x:.5g}" for x in row])


def read_trace_csv(path: Path) -> dict[str, np.ndarray]:
    with gzip.open(path, "rt") as f:
        r = csv.reader(f)
        cols = next(r)
        data = np.array([[float(x) for x in row] for row in r])
    return {c: data[:, i] if data.size else np.zeros(0) for i, c in enumerate(cols)}


# --------------------------------------------------------------------------- one scenario, many scenarios
def run_scenario(sc: Scenario, policies: dict, deploy_cfgs: dict | None = None, trace_dir: str | None = None) -> dict:
    """Build, roll out, summarise one scenario (worker entry point)."""
    import mujoco

    import _scene_builder as sb

    t0 = time.perf_counter()
    key = sc.policy
    raw = key.endswith(":raw")
    base_key = key.split(":")[0]
    path = policies[base_key]
    rt = load_runtime(path, (deploy_cfgs or {}).get(base_key), raw=raw)
    model = build_model(sc)
    data = mujoco.MjData(model)
    dz = sc.spawn_dz if sc.spawn_dz is not None else sb.check_scene_spawn_dz(sc.scene)
    tr = rollout(model, data, rt, sc.duration, lambda t: cmd_at(sc.cmd, t), noise=sc.noise,
                 gyro_bias=sc.gyro_bias, encoder_bias=sc.encoder_bias, seed=sc.seed, delay_steps=sc.delay_steps,
                 spawn_dz=dz, pushes=sc.pushes, stop_on_fall=sc.stop_on_fall)
    res = summarize(tr, sc)
    res.update(mass_kg=round(tr["mass"], 2), wall_s=round(time.perf_counter() - t0, 1),
               min_clearance_pair=tr["min_clearance_pair"], self_contact_pairs=tr["self_contact_pairs"],
               sim_dt=tr["sim_dt"], cmd_spec=sc.cmd, scene=sc.scene, payload=list(sc.payload),
               noise=sc.noise, gyro_bias=sc.gyro_bias)
    if raw:
        res["raw_source"] = rt.raw_source
    if trace_dir:
        write_trace_csv(Path(trace_dir) / f"{sc.name}.csv.gz", tr)
    return res


def _worker(args):
    sc, policies, deploy_cfgs, trace_dir = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return sc.name, run_scenario(sc, policies, deploy_cfgs, trace_dir), None
    except Exception:  # noqa: BLE001  (one bad scenario must not stop the battery)
        return sc.name, None, traceback.format_exc()


def prepare_scenes(scenarios) -> None:
    """Write every scene once before the workers start (content-hashed files, so races are harmless)."""
    import _scene_builder as sb

    for tok in sorted({s.scene for s in scenarios}):
        sb.resolve_check_scene(tok)


def run_many(scenarios: list[Scenario], policies: dict, workers: int = 8, trace_dir: str | Path | None = None,
             deploy_cfgs: dict | None = None, log=print) -> dict:
    """Run scenarios on a spawn-context process pool. Returns {name: summary or {"error": traceback}}."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    prepare_scenes(scenarios)
    td = str(trace_dir) if trace_dir else None
    jobs = [(s, policies, deploy_cfgs, td) for s in scenarios]
    res: dict = {}
    workers = max(1, min(int(workers), MAX_WORKERS, len(jobs)))
    if workers == 1:
        for j in jobs:
            name, r, err = _worker(j)
            res[name] = r if err is None else {"error": err[-2000:]}
            log(f"[check] {name}: {'ERROR' if err else 'done'}")
        return res
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for name, r, err in ex.map(_worker, jobs):
            res[name] = r if err is None else {"error": err[-2000:]}
            if err:
                log(f"[check] {name}: ERROR {err.strip().splitlines()[-1]}")
    return res


def scenario_dict(sc: Scenario) -> dict:
    return asdict(sc)


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def export_vx_clamp(policy_path, deploy_cfg: str | None = None) -> float | None:
    """The forward clamp of an exported final.pt, from its deploy.yaml ``stateful_wrapper.vx_clip``."""
    import yaml

    p = Path(deploy_cfg) if deploy_cfg else Path(policy_path).with_name("deploy.yaml")
    try:
        d = yaml.safe_load(p.read_text()) or {}
        return float((d.get("stateful_wrapper") or {}).get("vx_clip")[1])
    except (OSError, TypeError, ValueError, IndexError, yaml.YAMLError):
        return None
