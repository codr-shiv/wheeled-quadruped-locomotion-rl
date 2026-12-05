"""Rigorous 1,000-run worst-case Terrain.py evaluation (gamma = 1.0 + broad 4-corner payload + worst-case ADR + full telemetry).

Runs the unmodified third_party/xterra_ultimate_test/scripts/Terrain.py in headless worker processes
with in-process worst-case DR overrides and 2 kHz physics-rate contact/self-collision instrumentation.

Worst-case envelope (per run, deterministic from [seed, SALT]):
  - Terrain: gamma=1.0 rough heightfield (0.018 m) + dense 10 cm streaming obstacles (solref 0.002, 1)
  - Payload: 10.0 kg at extreme corners (+-7 cm, +-7 cm, +14 cm), cycling via seed % 4 (250/corner)
  - Friction: independent per-wheel mu0 ~ U(0.15, 1.25) + periodic 2.5-4.0 s shifts ~ U(0.15, 1.25)
  - Motor DR: kp_scale ~ U(0.75, 1.25), kd_scale ~ U(0.75, 1.25), effort_scale ~ U(0.85, 1.00)
  - Inertial/damping DR: link_mass_scale ~ U(0.92, 1.08), joint_damping_scale ~ U(0.85, 1.15)
  - Wheel spin/roll friction: spin ~ U(0.003, 0.05), roll ~ U(0.001, 0.025)
  - Sensor/actuation lag: encoder_bias_max = 0.03 rad, obs_noise_scale = 1.5, physics_delay_steps in {2, 3, 4}
  - Disturbances: Terrain.py native 250 N x 0.10 s lateral shoves every 6.0 s
  - Scenarios (5 x 200 seeds = 1,000 runs, T = 60 s): full9, cruise55, stopgo, steer4, low2

Self-collision detection fixes SelfContactProbe's world-body assumption: checks pairs where BOTH geoms belong
to the robot's kinematic tree (body_rootid == root), excluding same-body, parent-child, and payload geoms.

usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 XT_ACT_LAW=xterra2026 \\
    python train/eval/terrain_worstcase_1k.py --model <final.pt> --out <out_dir> [--seeds 200] [--workers 8]
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses as dc
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import terrain_headless as TH  # noqa: E402

SALT = 891401
CORNERS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
WHEELS = ("FL", "FR", "RL", "RR")
SCENARIOS = ("full9", "cruise55", "stopgo", "steer4", "low2")
MAX_TASKS = 4
G_ACC = 9.81

DEFAULT_SPEC = {
    "payload_kg": 10.0,
    "corner_xy": 0.07,
    "payload_dz": 0.14,
    "mu_lo": 0.15,
    "mu_hi": 1.25,
    "kp_lo": 0.75,
    "kp_hi": 1.25,
    "kd_lo": 0.75,
    "kd_hi": 1.25,
    "eff_lo": 0.85,
    "eff_hi": 1.00,
    "mass_lo": 0.92,
    "mass_hi": 1.08,
    "damp_lo": 0.85,
    "damp_hi": 1.15,
    "spin_lo": 0.003,
    "spin_hi": 0.05,
    "roll_lo": 0.001,
    "roll_hi": 0.025,
    "enc_bias_max": 0.03,
    "obs_noise_scale": 1.5,
    "delay_lo": 2,
    "delay_hi": 4,
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return (max(0.0, ctr - rad), min(1.0, ctr + rad))


def draw_worstcase_dr(seed: int, spec: dict) -> tuple[dict, np.random.Generator]:
    """Deterministic per-seed worst-case DR draws, independent of Terrain.py's internal rng."""
    rng = np.random.default_rng([int(seed), SALT])
    sx, sy = CORNERS[int(seed) % 4]
    mu0 = {w: float(rng.uniform(spec["mu_lo"], spec["mu_hi"])) for w in WHEELS}
    rec = {
        "spec": dict(spec),
        "salt": SALT,
        "corner": [sx, sy],
        "payload": [
            float(spec["payload_kg"]),
            sx * float(spec["corner_xy"]),
            sy * float(spec["corner_xy"]),
            float(spec["payload_dz"]),
        ],
        "mu0": mu0,
        "kp_scale": float(rng.uniform(spec["kp_lo"], spec["kp_hi"])),
        "kd_scale": float(rng.uniform(spec["kd_lo"], spec["kd_hi"])),
        "effort_scale": float(rng.uniform(spec["eff_lo"], spec["eff_hi"])),
        "link_mass_scale": float(rng.uniform(spec["mass_lo"], spec["mass_hi"])),
        "joint_damping_scale": float(rng.uniform(spec["damp_lo"], spec["damp_hi"])),
        "wheel_mu_spin": float(rng.uniform(spec["spin_lo"], spec["spin_hi"])),
        "wheel_mu_roll": float(rng.uniform(spec["roll_lo"], spec["roll_hi"])),
        "encoder_bias_max_rad": float(spec["enc_bias_max"]),
        "obs_noise_scale": float(spec["obs_noise_scale"]),
        "physics_delay_steps": int(rng.integers(int(spec["delay_lo"]), int(spec["delay_hi"]) + 1)),
        "shifts": 0,
    }
    return rec, rng


def _install_worstcase_patches(TR, seed: int, spec: dict, holder: dict) -> dict:
    """Install worst-case DR and actuator/heading telemetry hooks on imported Terrain module."""
    rec, rng = draw_worstcase_dr(seed, spec)
    kg, dx, dy, dz = rec["payload"]

    if not hasattr(TR, "_wc_orig_dr"):
        TR._wc_orig_dr = TR.get_gamma_dr_params
        TR._wc_orig_np = TR.np
        TR._wc_orig_build_act = TR.pdr.build_scaled_actuator
        TR._wc_orig_apply_dr = TR.pdr.apply_dr_to_model
        TR._wc_orig_hh = TR.drv.HeadingHold

    orig_dr = TR._wc_orig_dr
    real_np = TR._wc_orig_np

    def dr_params(gamma, trng):
        p = orig_dr(gamma, trng)  # consume Terrain's rng identically
        return dc.replace(
            p,
            payload_kg=kg,
            payload_dx=dx,
            payload_dy=dy,
            payload_dz=dz,
            wheel_mu_per_leg=dict(rec["mu0"]),
            kp_scale=rec["kp_scale"],
            kd_scale=rec["kd_scale"],
            effort_scale=rec["effort_scale"],
            link_mass_scale=rec["link_mass_scale"],
            joint_damping_scale=rec["joint_damping_scale"],
            wheel_mu_spin=rec["wheel_mu_spin"],
            wheel_mu_roll=rec["wheel_mu_roll"],
            encoder_bias_max_rad=rec["encoder_bias_max_rad"],
            obs_noise_scale=rec["obs_noise_scale"],
            physics_delay_steps=rec["physics_delay_steps"],
        )

    TR.get_gamma_dr_params = dr_params

    def wrapped_apply_dr(model, data, handles, dr):
        mass = TR._wc_orig_apply_dr(model, data, handles, dr)
        holder["robot_mass"] = float(mass)
        holder["wheel_gids"] = set(g for g in handles.get("wheel_gids", []) if g >= 0)
        return mass

    TR.pdr.apply_dr_to_model = wrapped_apply_dr

    def wrapped_build_act(bundle, dr):
        act, kp, kd = TR._wc_orig_build_act(bundle, dr)
        orig_clip = act.clip

        def tracked_clip(tau_des, dq):
            tau_app, lo, hi = orig_clip(tau_des, dq)
            sat = (np.abs(tau_des - tau_app) > 1e-4)
            holder["last_tau_app"] = tau_app.copy()
            holder["last_tau_sat"] = sat.copy()
            return tau_app, lo, hi

        act.clip = tracked_clip
        holder["actuator"] = act
        return act, kp, kd

    TR.pdr.build_scaled_actuator = wrapped_build_act

    orig_hh = TR._wc_orig_hh

    class TrackedHH(orig_hh):
        def apply(self, cmd_vel, yaw):
            eff = super().apply(cmd_vel, yaw)
            holder["cmd_vel"] = np.array(cmd_vel, dtype=np.float64)
            holder["heading_target"] = self.target
            return eff

    TR.drv.HeadingHold = TrackedHH

    lo, hi = float(spec["mu_lo"]), float(spec["mu_hi"])

    def clip(a, a_min, a_max, *aa, **kk):
        if real_np.isscalar(a) and a_min == 0.15 and a_max == 1.25:
            rec["shifts"] += 1
            return float(rng.uniform(lo, hi))
        return real_np.clip(a, a_min, a_max, *aa, **kk)

    proxy = type(sys)("np_wc")
    proxy.__dict__.update(real_np.__dict__)
    proxy.clip = clip
    TR.np = proxy
    return rec


class RigorousViewer:
    """Headless viewer that drives Terrain.py keys and captures 2 kHz contacts + 50 Hz full telemetry."""

    def __init__(self, model, data, key_callback, events, T, holder):
        import mujoco

        self.mj = mujoco
        self.m = model
        self.d = data
        self.cb = key_callback
        self.ev = list(events)
        self.T = float(T)
        self.holder = holder
        self.cam = type("C", (), {})()
        self.user_scn = None

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")
        self.bid = int(model.jnt_bodyid[jid])
        self.qadr = int(model.jnt_qposadr[jid])
        self.vadr = int(model.jnt_dofadr[jid])
        self.trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")

        # Exact robot kinematic tree bodies (immune to mocap obstacles!)
        root = int(model.body_rootid[self.bid])
        self.rbody = {b for b in range(model.nbody) if int(model.body_rootid[b]) == root}
        self.par = {b: int(model.body_parentid[b]) for b in range(model.nbody)}
        self.geom_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
            for g in range(model.ngeom)
        ]
        self.is_payload_geom = [("payload" in nm) for nm in self.geom_names]

        # Joint indices in POLICY_JOINT_NAMES order: FL(0..3), FR(4..7), RL(8..11), RR(12..15)
        import sim2sim_mujoco_dhav1w as drv
        self.qpos_idx = np.asarray(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in drv.POLICY_JOINT_NAMES],
            dtype=np.intp,
        )
        self.dof_idx = np.asarray(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in drv.POLICY_JOINT_NAMES],
            dtype=np.intp,
        )

        # Cross-leg & trunk-lower clearance pairs (same definition as _contacts.py SelfContactProbe)
        legs = ("FL", "FR", "RL", "RR")
        by_leg = {leg: [] for leg in legs}
        trunk_g, lower_g = [], []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) not in self.rbody:
                continue
            nm = self.geom_names[g]
            if "collision" not in nm:
                continue
            if nm.startswith("trunk"):
                trunk_g.append(g)
            for leg in legs:
                if nm.startswith(leg + "_") and any(k in nm for k in ("thigh", "calf", "wheel", "foot")):
                    by_leg[leg].append(g)
                    if any(k in nm for k in ("calf", "wheel", "foot")):
                        lower_g.append(g)
        self.clear_pairs = []
        for i, la in enumerate(legs):
            for lb in legs[i + 1:]:
                self.clear_pairs += [(a, b) for a in by_leg[la] for b in by_leg[lb]]
        self.clear_pairs += [(t, g) for t in trunk_g for g in lower_g]
        self._fromto = np.zeros(6, dtype=np.float64)
        self._f6 = np.zeros(6, dtype=np.float64)

        self._next_log = 0.0
        self.fell = None
        self.fall_reason = None
        self.log = []

        # Physics-rate (2 kHz) contact accumulators (after t > 0.3 s settle)
        self.sc_phys_ticks = 0
        self.sc_ctrl_ticks = 0
        self.sc_max_force_n = 0.0
        self.sc_pair_counts = {}
        self.sc_events = []
        self._last_sc_event_t = -1.0
        self.sc_first_t = None

        self.nonwheel_ground_phys_ticks = 0
        self.nonwheel_ground_pairs = {}
        self.min_clearance_m = float("inf")
        self.min_clearance_pair = None
        self.near_miss_lt2cm_ticks = 0

        # 50 Hz actuator/kinematic accumulators (t > 1.0 s)
        self.tau_sq_sum = np.zeros(16, dtype=np.float64)
        self.sat_sum = np.zeros(16, dtype=np.int64)
        self.power_sum = 0.0
        self.wheel_abs_samples = []
        self.hip_abs_samples = []
        self.thigh_abs_samples = []
        self.calf_abs_samples = []
        self.hdg_err_deg = []
        self.act_samples = 0

    def lock(self):
        return contextlib.nullcontext()

    def _scan_contacts_2khz(self, t: float, vf: float):
        m, d = self.m, self.d
        wheel_gids = self.holder.get("wheel_gids", set())
        sc_hit = False
        nw_hit = False
        for ci in range(d.ncon):
            c = d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self.is_payload_geom[g1] or self.is_payload_geom[g2]:
                continue
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            in1, in2 = (b1 in self.rbody), (b2 in self.rbody)
            if in1 and in2:
                if b1 != b2 and self.par[b1] != b2 and self.par[b2] != b1:
                    sc_hit = True
                    self.mj.mj_contactForce(m, d, ci, self._f6)
                    fn = abs(float(self._f6[0]))
                    if fn > self.sc_max_force_n:
                        self.sc_max_force_n = fn
                    key = " | ".join(sorted((self.geom_names[g1], self.geom_names[g2])))
                    self.sc_pair_counts[key] = self.sc_pair_counts.get(key, 0) + 1
                    if self.sc_first_t is None:
                        self.sc_first_t = round(t, 4)
                    if t - self._last_sc_event_t >= 0.10:
                        self._last_sc_event_t = t
                        self.sc_events.append({
                            "t": round(t, 3),
                            "pair": key,
                            "dist": round(float(c.dist), 5),
                            "force_n": round(fn, 1),
                            "vf": round(vf, 2),
                        })
            elif in1 != in2:
                rg = g1 if in1 else g2
                og = g2 if in1 else g1
                if rg not in wheel_gids and rg != self.trunk:
                    nw_hit = True
                    nkey = f"{self.geom_names[rg]} | {self.geom_names[og]}"
                    self.nonwheel_ground_pairs[nkey] = self.nonwheel_ground_pairs.get(nkey, 0) + 1
        if sc_hit:
            self.sc_phys_ticks += 1
        if nw_hit:
            self.nonwheel_ground_phys_ticks += 1
        return sc_hit

    def _trunk_hit_detail(self) -> str | None:
        d = self.d
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 == self.trunk or c.geom2 == self.trunk:
                other = int(c.geom2 if c.geom1 == self.trunk else c.geom1)
                return self.geom_names[other]
        return None

    def is_running(self):
        d = self.d
        t = float(d.time)
        while self.ev and self.ev[0][0] <= t:
            self.cb(TH.KEY[self.ev.pop(0)[1]])

        q = d.qpos[self.qadr:self.qadr + 7]
        w, x, y, z = float(q[3]), float(q[4]), float(q[5]), float(q[6])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        v = d.qvel[self.vadr:self.vadr + 3]
        vf = math.cos(yaw) * float(v[0]) + math.sin(yaw) * float(v[1])

        sc_hit_now = False
        if t > 0.30:
            sc_hit_now = self._scan_contacts_2khz(t, vf)

        if t >= self._next_log:
            self._next_log = t + 0.02
            wb = d.qvel[self.vadr + 3:self.vadr + 6]
            mod = getattr(self.holder.get("bundle"), "module", None)
            cap = float(mod.v_cap[0]) if mod is not None and hasattr(mod, "v_cap") else float("nan")
            self.log.append((
                round(t, 3), float(q[0]), float(q[1]), float(q[2]), float(vf),
                yaw, roll, pitch, float(wb[0]), float(wb[1]), float(wb[2]), cap,
            ))

            if t > 0.30:
                if sc_hit_now:
                    self.sc_ctrl_ticks += 1
                # Clearance check at 50 Hz
                dmin = 0.10
                pmin = None
                for a, b in self.clear_pairs:
                    dist = self.mj.mj_geomDistance(self.m, d, a, b, 0.10, self._fromto)
                    if dist < dmin:
                        dmin = dist
                        pmin = (a, b)
                if dmin < self.min_clearance_m:
                    self.min_clearance_m = float(dmin)
                    if pmin is not None:
                        self.min_clearance_pair = " | ".join(sorted((self.geom_names[pmin[0]], self.geom_names[pmin[1]])))
                if dmin < 0.02:
                    self.near_miss_lt2cm_ticks += 1

            # Collect joint/actuator telemetry for t > 1.0 s (after command onset)
            if t > 1.0:
                jq = d.qpos[self.qpos_idx]
                jdq = d.qvel[self.dof_idx]
                self.wheel_abs_samples.append(np.abs(jdq[[3, 7, 11, 15]]).copy())
                self.hip_abs_samples.append(np.abs(jq[[0, 4, 8, 12]]).copy())
                self.thigh_abs_samples.append(np.abs(jq[[1, 5, 9, 13]]).copy())
                self.calf_abs_samples.append(np.abs(jq[[2, 6, 10, 14]]).copy())
                tau_app = self.holder.get("last_tau_app")
                tau_sat = self.holder.get("last_tau_sat")
                if tau_app is not None:
                    self.tau_sq_sum += tau_app * tau_app
                    self.sat_sum += tau_sat.astype(np.int64)
                    self.power_sum += float(np.sum(np.maximum(tau_app * jdq, 0.0)))
                    self.act_samples += 1
                htgt = self.holder.get("heading_target")
                if htgt is not None:
                    dyaw = (yaw - float(htgt) + math.pi) % (2.0 * math.pi) - math.pi
                    self.hdg_err_deg.append(abs(math.degrees(dyaw)))

            # Fall check (identical thresholds to Terrain.py & terrain_headless.py)
            if t > 0.30:
                tilt = max(abs(roll), abs(pitch))
                th = self._trunk_hit_detail()
                if tilt > math.radians(70.0):
                    self.fell = t
                    self.fall_reason = f"tilt:{math.degrees(tilt):.1f}deg"
                    return False
                if float(q[2]) < 0.14:
                    self.fell = t
                    self.fall_reason = f"low_z:{float(q[2]):.3f}m"
                    return False
                if th is not None:
                    self.fell = t
                    self.fall_reason = f"trunk_hit:{th}"
                    return False
        return t < self.T

    def sync(self):
        pass

    def set_texts(self, *_):
        pass

    def close(self):
        pass


def run_one(job: tuple) -> dict:
    """Run one worst-case Terrain.py episode and return reduced metrics."""
    model_path, scen, seed, gamma, T, spec = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(TH.UT / "scripts"))
    import torch
    torch.set_num_threads(1)
    import mujoco
    import mujoco.viewer
    import Terrain as TR

    holder = {}
    cwd = os.getcwd()
    os.chdir(TH.UT)
    try:
        rec = _install_worstcase_patches(TR, seed, spec, holder)
    finally:
        os.chdir(cwd)

    def launch_passive(model, data, key_callback=None, **_):
        holder["v"] = RigorousViewer(model, data, key_callback, TH.schedule(scen, T), T, holder)
        return holder["v"]

    class NoKeys:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def poll_keys(self): return []

    mujoco.viewer.launch_passive = launch_passive
    if not hasattr(TR.pdr, "_wc_orig_load_bundle"):
        TR.pdr._wc_orig_load_bundle = TR.pdr.load_policy_bundle
    _lb = TR.pdr._wc_orig_load_bundle

    law = os.environ.get("XT_ACT_LAW", "xterra2026")
    if law != "auto" and not getattr(TR.pdr, "_wc_act_patched", False):
        import importlib.util
        aspec = importlib.util.spec_from_file_location("_xt_actuator_repo", str(REPO / "scripts" / "_actuator.py"))
        mod = importlib.util.module_from_spec(aspec)
        aspec.loader.exec_module(mod)
        TR.pdr.ActuatorModel = mod.ActuatorModel
        TR.pdr._wc_act_patched = True

    def _load(*a, **k):
        holder["bundle"] = _lb(*a, **k)
        if law != "auto":
            holder["bundle"].actuator_args.actuator_model = law
        return holder["bundle"]

    TR.pdr.load_policy_bundle = _load
    TR._TerminalKeyReader = NoKeys
    if not getattr(TR.scenebuild, "_hl_patched", False):
        _ws = TR.scenebuild.write_scene
        TR.scenebuild.write_scene = lambda xml, name, **kw: _ws(xml, name.replace(".xml", f"_hl{os.getpid()}.xml"), **kw)
        TR.scenebuild._hl_patched = True
    time.sleep = lambda *_: None
    sys.argv = ["Terrain.py", "--model", str(model_path), "--gamma", str(gamma), "--seed", str(seed), "--no-hud", "--no-cog"]

    buf = io.StringIO()
    os.chdir(TH.UT)
    try:
        with contextlib.redirect_stdout(buf):
            TR.main()
    finally:
        os.chdir(cwd)

    used = [l for l in buf.getvalue().splitlines() if "Model       :" in l]
    loaded = used[0].split(":", 1)[1].strip() if used else "?"
    if Path(loaded).resolve() != Path(model_path).resolve():
        raise SystemExit(f"Terrain.py loaded {loaded} instead of {model_path}")

    v: RigorousViewer = holder["v"]
    base_m = TH.metrics({"scen": scen, "fell": v.fell, "log": v.log}, T)
    L = v.log
    n = len(L)
    if n > 50:
        vf_arr = np.array([x[4] for x in L[50:]], dtype=np.float64)
        roll_arr = np.degrees(np.array([x[6] for x in L[50:]], dtype=np.float64))
        pitch_arr = np.degrees(np.array([x[7] for x in L[50:]], dtype=np.float64))
        wx_arr = np.array([x[8] for x in L[50:]], dtype=np.float64)
        wy_arr = np.array([x[9] for x in L[50:]], dtype=np.float64)
        wz_arr = np.array([x[10] for x in L[50:]], dtype=np.float64)
        t_arr = np.array([x[0] for x in L[50:]], dtype=np.float64)
        vf_steady = vf_arr[t_arr >= 2.5] if (t_arr >= 2.5).any() else vf_arr
        v_p50 = float(np.percentile(vf_arr, 50))
        v_p95 = float(np.percentile(vf_arr, 95))
        v_max = float(np.max(vf_arr))
        v_steady = float(np.mean(vf_steady))
        roll_rms_deg = float(np.sqrt(np.mean(roll_arr ** 2)))
        pitch_rms_deg = float(np.sqrt(np.mean(pitch_arr ** 2)))
        max_roll_deg = float(np.max(np.abs(roll_arr)))
        max_pitch_deg = float(np.max(np.abs(pitch_arr)))
        max_tilt_deg = float(max(max_roll_deg, max_pitch_deg))
        wx_rms = float(np.sqrt(np.mean(wx_arr ** 2)))
        wy_rms = float(np.sqrt(np.mean(wy_arr ** 2)))
        wz_rms = float(np.sqrt(np.mean(wz_arr ** 2)))
        # Path distance (integrated xy step lengths)
        xy = np.array([[x[1], x[2]] for x in L], dtype=np.float64)
        path_dist = float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))
    else:
        v_p50 = v_p95 = v_max = v_steady = float("nan")
        roll_rms_deg = pitch_rms_deg = max_roll_deg = max_pitch_deg = max_tilt_deg = float("nan")
        wx_rms = wy_rms = wz_rms = path_dist = float("nan")

    # Joint & actuator metrics
    act_n = max(1, v.act_samples)
    tau_rms = np.sqrt(v.tau_sq_sum / act_n)
    sat_frac = v.sat_sum / act_n
    hip_idx = [0, 4, 8, 12]
    thigh_idx = [1, 5, 9, 13]
    calf_idx = [2, 6, 10, 14]
    wheel_idx = [3, 7, 11, 15]

    power_w = float(v.power_sum / act_n) if v.act_samples > 0 else float("nan")
    robot_mass = float(holder.get("robot_mass", 31.0))
    cot_mech = (
        float(power_w / (robot_mass * G_ACC * base_m["v_mean"]))
        if (v.act_samples > 0 and base_m["v_mean"] > 0.2)
        else float("nan")
    )

    if v.wheel_abs_samples:
        w_mat = np.stack(v.wheel_abs_samples, axis=0)
        wheel_rad_s_mean = float(np.mean(w_mat))
        wheel_rad_s_p95 = float(np.percentile(w_mat, 95))
        wheel_rad_s_max = float(np.max(w_mat))
        hip_p95_rad = float(np.percentile(np.stack(v.hip_abs_samples), 95))
        thigh_p95_rad = float(np.percentile(np.stack(v.thigh_abs_samples), 95))
        calf_p95_rad = float(np.percentile(np.stack(v.calf_abs_samples), 95))
    else:
        wheel_rad_s_mean = wheel_rad_s_p95 = wheel_rad_s_max = float("nan")
        hip_p95_rad = thigh_p95_rad = calf_p95_rad = float("nan")

    hdg_rms = float(np.sqrt(np.mean(np.square(v.hdg_err_deg)))) if v.hdg_err_deg else float("nan")
    hdg_max = float(np.max(v.hdg_err_deg)) if v.hdg_err_deg else float("nan")

    rec["mu_shift_draws"] = rec.pop("shifts")

    return {
        "model": str(model_path),
        "scen": scen,
        "seed": int(seed),
        **base_m,
        "fall_reason": v.fall_reason,
        "path_dist": path_dist,
        "v_steady": v_steady,
        "v_p50": v_p50,
        "v_p95": v_p95,
        "v_max": v_max,
        "roll_rms_deg": roll_rms_deg,
        "pitch_rms_deg": pitch_rms_deg,
        "max_roll_deg": max_roll_deg,
        "max_pitch_deg": max_pitch_deg,
        "max_tilt_deg": max_tilt_deg,
        "wx_rms": wx_rms,
        "wy_rms": wy_rms,
        "wz_rms": wz_rms,
        "hdg_err_rms_deg": hdg_rms,
        "hdg_err_max_deg": hdg_max,
        # Self-collisions & clearances
        "sc_has_contact": v.sc_phys_ticks > 0,
        "sc_phys_ticks": v.sc_phys_ticks,
        "sc_ctrl_ticks": v.sc_ctrl_ticks,
        "sc_event_count": len(v.sc_events),
        "sc_first_t": v.sc_first_t,
        "sc_max_force_n": v.sc_max_force_n,
        "sc_pair_counts": v.sc_pair_counts,
        "sc_events": v.sc_events[:20],
        "min_clearance_m": None if math.isinf(v.min_clearance_m) else float(v.min_clearance_m),
        "min_clearance_pair": v.min_clearance_pair,
        "near_miss_lt2cm_ticks": v.near_miss_lt2cm_ticks,
        "nonwheel_ground_phys_ticks": v.nonwheel_ground_phys_ticks,
        "nonwheel_ground_pairs": v.nonwheel_ground_pairs,
        # Actuators & joints
        "robot_mass_kg": robot_mass,
        "power_w": power_w,
        "cot_mech": cot_mech,
        "tau_rms_hip": float(np.mean(tau_rms[hip_idx])),
        "tau_rms_thigh": float(np.mean(tau_rms[thigh_idx])),
        "tau_rms_calf": float(np.mean(tau_rms[calf_idx])),
        "tau_rms_wheel": float(np.mean(tau_rms[wheel_idx])),
        "tau_rms_thigh_maxleg": float(np.max(tau_rms[thigh_idx])),
        "tau_rms_calf_maxleg": float(np.max(tau_rms[calf_idx])),
        "sat_frac_hip": float(np.mean(sat_frac[hip_idx])),
        "sat_frac_thigh": float(np.mean(sat_frac[thigh_idx])),
        "sat_frac_calf": float(np.mean(sat_frac[calf_idx])),
        "sat_frac_wheel": float(np.mean(sat_frac[wheel_idx])),
        "wheel_rad_s_mean": wheel_rad_s_mean,
        "wheel_rad_s_p95": wheel_rad_s_p95,
        "wheel_rad_s_max": wheel_rad_s_max,
        "hip_p95_rad": hip_p95_rad,
        "thigh_p95_rad": thigh_p95_rad,
        "calf_p95_rad": calf_p95_rad,
        "dr": rec,
    }


def _finite(vals):
    return [float(x) for x in vals if x is not None and not math.isnan(float(x))]


def _stats(vals):
    arr = np.asarray(_finite(vals), dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _classify_sc_pair(pair_key: str) -> str:
    """Classify geom pair like 'FL_calf_collision3 | FL_hip_collision' into standard self-col kinds."""
    a, b = [s.strip() for s in pair_key.split("|", 1)]
    la = a[:2] if a[:2] in WHEELS else ""
    lb = b[:2] if b[:2] in WHEELS else ""
    if "trunk" in a or "trunk" in b or "base" in a or "base" in b:
        return "trunk_leg"
    if "wheel" in a and "wheel" in b and la and lb and la[1] == lb[1] and la[0] != lb[0]:
        return "wheel_wheel_same_side"
    if la and la == lb and (("calf" in a and "hip" in b) or ("hip" in a and "calf" in b)):
        return "calf_hip"
    if la and la == lb:
        return "same_leg_other"
    return "cross_leg_other"


def summarize(rows: list[dict]) -> dict:
    """Compute comprehensive overall, per-scenario, and per-corner summaries."""
    n = len(rows)
    falls = sum(1 for r in rows if r["fell"] is not None)
    sc_runs = sum(1 for r in rows if r["sc_has_contact"])
    nw_runs = sum(1 for r in rows if r["nonwheel_ground_phys_ticks"] > 0)
    near_miss_runs = sum(1 for r in rows if r["near_miss_lt2cm_ticks"] > 0)

    # Aggregate pair counts, kinds & fall reasons
    sc_pairs_total = {}
    sc_pair_runs = {}
    sc_kinds_total = {}
    sc_kind_runs = {}
    fall_reasons = {}
    nw_pairs_total = {}
    for r in rows:
        if r["fall_reason"]:
            kind = r["fall_reason"].split(":", 1)[0]
            fall_reasons[kind] = fall_reasons.get(kind, 0) + 1
        kinds_seen = set()
        for k, cnt in r["sc_pair_counts"].items():
            sc_pairs_total[k] = sc_pairs_total.get(k, 0) + cnt
            sc_pair_runs[k] = sc_pair_runs.get(k, 0) + 1
            kd = _classify_sc_pair(k)
            sc_kinds_total[kd] = sc_kinds_total.get(kd, 0) + cnt
            kinds_seen.add(kd)
        for kd in kinds_seen:
            sc_kind_runs[kd] = sc_kind_runs.get(kd, 0) + 1
        for k, cnt in r["nonwheel_ground_pairs"].items():
            nw_pairs_total[k] = nw_pairs_total.get(k, 0) + cnt

    def block(sub: list[dict]) -> dict:
        sn = len(sub)
        sf = sum(1 for r in sub if r["fell"] is not None)
        ssc = sum(1 for r in sub if r["sc_has_contact"])
        snw = sum(1 for r in sub if r["nonwheel_ground_phys_ticks"] > 0)
        snm = sum(1 for r in sub if r["near_miss_lt2cm_ticks"] > 0)
        tot_dur_min = sum(r["dur"] for r in sub) / 60.0
        tot_trips = sum(r["trips"] for r in sub)
        tot_unrec = sum(r["rec_unrecovered"] for r in sub)
        return {
            "runs": sn,
            "falls": sf,
            "fall_rate": sf / sn if sn else 0.0,
            "fall_ci95": list(wilson_ci(sf, sn)),
            "fall_time_s": _stats([r["fell"] for r in sub if r["fell"] is not None]),
            "selfcol_runs": ssc,
            "selfcol_rate": ssc / sn if sn else 0.0,
            "selfcol_ci95": list(wilson_ci(ssc, sn)),
            "selfcol_phys_ticks_total": sum(r["sc_phys_ticks"] for r in sub),
            "selfcol_ctrl_ticks_total": sum(r["sc_ctrl_ticks"] for r in sub),
            "selfcol_events_total": sum(r["sc_event_count"] for r in sub),
            "selfcol_max_force_n": max((r["sc_max_force_n"] for r in sub), default=0.0),
            "min_clearance_m": _stats([r["min_clearance_m"] for r in sub]),
            "near_miss_lt2cm_runs": snm,
            "nonwheel_ground_runs": snw,
            "nonwheel_ground_phys_ticks_total": sum(r["nonwheel_ground_phys_ticks"] for r in sub),
            "v_mean": _stats([r["v_mean"] for r in sub]),
            "v_steady": _stats([r["v_steady"] for r in sub]),
            "v_p95": _stats([r["v_p95"] for r in sub]),
            "v_max": _stats([r["v_max"] for r in sub]),
            "dist_m": _stats([r["dist"] for r in sub]),
            "path_dist_m": _stats([r["path_dist"] for r in sub]),
            "dur_s": _stats([r["dur"] for r in sub]),
            "trips_total": tot_trips,
            "trips_per_min": tot_trips / tot_dur_min if tot_dur_min > 0 else 0.0,
            "rec_med_s": _stats([r["rec_med"] for r in sub]),
            "trips_unrecovered": tot_unrec,
            "h_med_m": _stats([r["h_med"] for r in sub]),
            "h_min_m": _stats([r["h_min"] for r in sub]),
            "h_dips6cm_total": sum(r["h_dips6cm"] for r in sub),
            "roll_rms_deg": _stats([r["roll_rms_deg"] for r in sub]),
            "pitch_rms_deg": _stats([r["pitch_rms_deg"] for r in sub]),
            "max_tilt_deg": _stats([r["max_tilt_deg"] for r in sub]),
            "wx_rms": _stats([r["wx_rms"] for r in sub]),
            "wy_rms": _stats([r["wy_rms"] for r in sub]),
            "wz_rms": _stats([r["wz_rms"] for r in sub]),
            "hdg_err_rms_deg": _stats([r["hdg_err_rms_deg"] for r in sub]),
            "hdg_err_max_deg": _stats([r["hdg_err_max_deg"] for r in sub]),
            "power_w": _stats([r["power_w"] for r in sub]),
            "cot_mech": _stats([r["cot_mech"] for r in sub]),
            "tau_rms_hip": _stats([r["tau_rms_hip"] for r in sub]),
            "tau_rms_thigh": _stats([r["tau_rms_thigh"] for r in sub]),
            "tau_rms_calf": _stats([r["tau_rms_calf"] for r in sub]),
            "tau_rms_wheel": _stats([r["tau_rms_wheel"] for r in sub]),
            "tau_rms_thigh_maxleg": _stats([r["tau_rms_thigh_maxleg"] for r in sub]),
            "tau_rms_calf_maxleg": _stats([r["tau_rms_calf_maxleg"] for r in sub]),
            "sat_frac_hip": _stats([r["sat_frac_hip"] for r in sub]),
            "sat_frac_thigh": _stats([r["sat_frac_thigh"] for r in sub]),
            "sat_frac_calf": _stats([r["sat_frac_calf"] for r in sub]),
            "sat_frac_wheel": _stats([r["sat_frac_wheel"] for r in sub]),
            "wheel_rad_s_mean": _stats([r["wheel_rad_s_mean"] for r in sub]),
            "wheel_rad_s_p95": _stats([r["wheel_rad_s_p95"] for r in sub]),
            "wheel_rad_s_max": _stats([r["wheel_rad_s_max"] for r in sub]),
            "hip_p95_rad": _stats([r["hip_p95_rad"] for r in sub]),
            "thigh_p95_rad": _stats([r["thigh_p95_rad"] for r in sub]),
            "calf_p95_rad": _stats([r["calf_p95_rad"] for r in sub]),
        }

    per_scen = {}
    for s in sorted({r["scen"] for r in rows}):
        per_scen[s] = block([r for r in rows if r["scen"] == s])

    per_corner = {}
    for c in sorted({tuple(r["dr"]["corner"]) for r in rows}):
        lbl = f"{'+' if c[0] > 0 else '-'}x{'+' if c[1] > 0 else '-'}y"
        per_corner[lbl] = block([r for r in rows if tuple(r["dr"]["corner"]) == c])

    return {
        "overall": block(rows),
        "fall_reasons": fall_reasons,
        "selfcol_kinds_runs": dict(sorted(sc_kind_runs.items(), key=lambda kv: -kv[1])),
        "selfcol_kinds_phys_ticks": dict(sorted(sc_kinds_total.items(), key=lambda kv: -kv[1])),
        "selfcol_pairs_phys_ticks": dict(sorted(sc_pairs_total.items(), key=lambda kv: -kv[1])),
        "selfcol_pairs_runs": dict(sorted(sc_pair_runs.items(), key=lambda kv: -kv[1])),
        "nonwheel_ground_pairs_phys_ticks": dict(sorted(nw_pairs_total.items(), key=lambda kv: -kv[1])),
        "per_scenario": per_scen,
        "per_corner": per_corner,
        "summary_counts": {
            "runs": n,
            "falls": falls,
            "selfcol_runs": sc_runs,
            "near_miss_lt2cm_runs": near_miss_runs,
            "nonwheel_ground_runs": nw_runs,
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--scen", nargs="*", default=list(SCENARIOS))
    a = ap.parse_args(argv)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(Path(a.model).resolve())
    spec = dict(DEFAULT_SPEC)
    jobs = [(model_path, s, a.seed0 + k, float(a.gamma), float(a.T), spec) for s in a.scen for k in range(a.seeds)]

    part = out_dir / "runs.partial.jsonl"
    done = {}
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("dr", {}).get("spec") == spec:
                done[(row["model"], row["scen"], row["seed"])] = row
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(
        f"[worstcase_1k] model={model_path} | total={len(jobs)} | resumed={len(done)} | todo={len(todo)} | workers={a.workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    completed = 0
    with open(part, "a") as fp, mp.get_context("spawn").Pool(a.workers, maxtasksperchild=MAX_TASKS) as pool:
        for row in pool.imap_unordered(run_one, todo, chunksize=1):
            done[(row["model"], row["scen"], row["seed"])] = row
            fp.write(json.dumps(row) + "\n")
            fp.flush()
            completed += 1
            if completed % 25 == 0 or completed == len(todo):
                elapsed = time.perf_counter() - t0
                rate = completed / max(elapsed, 1e-6)
                rem_min = (len(todo) - completed) / max(rate, 1e-6) / 60.0
                tot_done = len(done)
                f_so_far = sum(1 for r in done.values() if r["fell"] is not None)
                sc_so_far = sum(1 for r in done.values() if r["sc_has_contact"])
                print(
                    f"[progress] {tot_done}/{len(jobs)} ({completed}/{len(todo)} new) | "
                    f"falls={f_so_far} selfcol_runs={sc_so_far} | elapsed={elapsed/60:.1f}m | eta={rem_min:.1f}m",
                    flush=True,
                )

    ordered = [done[(j[0], j[1], j[2])] for j in jobs]
    (out_dir / "runs.json").write_text(json.dumps(ordered, indent=1))
    summary = summarize(ordered)
    summary["config"] = {
        "model": model_path,
        "gamma": a.gamma,
        "T": a.T,
        "scenarios": list(a.scen),
        "seeds": a.seeds,
        "seed0": a.seed0,
        "spec": spec,
        "actuator_law": os.environ.get("XT_ACT_LAW", "xterra2026"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if part.exists():
        part.unlink()
    print(json.dumps(summary["summary_counts"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
