#!/usr/bin/env python3
"""E3 Stage 2: Scripted Gait Feasibility Simulator on CPU MuJoCo.

Tests whether stride-augmented rolling can physically surpass the 3.44 m/s
wheel-only speed ceiling of the DHAV-Hy platform without RL training.

Simulates 3 distinct locomotion modes:
- Mode A: Pure wheel rolling (legs stationary at nominal stand height).
- Mode B: Wheels rolling + synchronized scripted leg stepping (grounded hybrid trot).
- Mode C: Intermittent wheel unloading + ballistic leg thrust (dynamic leaping/bounding).

Physics Model:
- Authoritative mass: 22.914 kg
- Wheel radius: 0.086 m
- Exact DC motor torque-speed curve (tau_sat=14 Nm, v_nl=45 rad/s, zero-torque at 40 rad/s)
- Passive joint damping b=0.03389 Nm/(rad/s), friction=0.2 Nm
- Ground friction: mu = 0.6
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# ==============================================================================
# AUTHORITATIVE PHYSICAL CONSTANTS
# ==============================================================================
SCENE_XML = "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"
TOTAL_MASS_KG = 22.914
GRAVITY_MSS = 9.81
WHEEL_RADIUS_M = 0.086
WHEEL_MAX_SPEED_RAD_S = 40.0
WHEEL_NO_LOAD_RAD_S = 45.0
GROUND_MU = 0.6

# Actuator Limits
EFFORT_HIP = 40.0
EFFORT_THIGH = 40.0
EFFORT_CALF = 80.0
EFFORT_WHEEL = 14.0

V_NL_HIP = 19.0315
V_NL_THIGH = 19.0315
V_NL_CALF = 9.5157
V_NL_WHEEL = 45.0

# PD Gains for leg position control
KP_HIP = 80.0
KD_HIP = 2.5
KP_THIGH = 80.0
KD_THIGH = 2.5
KP_CALF = 120.0
KD_CALF = 3.5

# Wheel velocity control gain (torque desired = KD_WHEEL * (w_des - w))
KD_WHEEL = 1.0

# Default Nominal Stance
DEFAULT_JOINT_POS = np.array([
    0.0, 0.65, -1.44, 0.0,   # FL: hip, thigh, calf, wheel
    0.0, 0.65, -1.44, 0.0,   # FR
    0.0, 0.87, -1.375, 0.0,  # RL
    0.0, 0.87, -1.375, 0.0,  # RR
], dtype=np.float64)

# Joint index mappings in qpos / qvel (skipping 7 for floating base qpos, 6 for qvel)
# Joints: 4 legs x 4 joints = 16 actuated DoFs
WHEEL_ACT_INDICES = [3, 7, 11, 15]
LEG_ACT_INDICES = [i for i in range(16) if i not in WHEEL_ACT_INDICES]
THIGH_ACT_INDICES = [1, 5, 9, 13]
CALF_ACT_INDICES = [2, 6, 10, 14]


def dc_motor_clip(tau_des: float, dq: float, sat: float, v_nl: float, effort_limit: float) -> float:
    """Exact mjlab DcMotorActuator clipping law."""
    v_corner = v_nl * (1.0 + effort_limit / sat)
    v_c = np.clip(dq, -v_corner, v_corner)
    tau_max = min(sat * (1.0 - v_c / v_nl), effort_limit)
    tau_min = max(sat * (-1.0 - v_c / v_nl), -effort_limit)
    return float(np.clip(tau_des, tau_min, tau_max))


class ScriptedGaitSimulator:
    def __init__(self, xml_path: str = SCENE_XML):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep  # 0.0005 s
        self.control_dt = 0.002  # 500 Hz controller update

        # Extract geom IDs for wheel contact probing
        self.wheel_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_wheel_collision")
            for prefix in ["FL", "FR", "RL", "RR"]
        ]
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    def reset(self, init_vx: float = 0.0):
        mujoco.mj_resetData(self.model, self.data)
        # Set base pose: z=0.432m (settled stand height), zero yaw
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = 0.4320
        self.data.qpos[3] = 1.0  # quat w
        self.data.qpos[4] = 0.0  # quat x
        self.data.qpos[5] = 0.0  # quat y
        self.data.qpos[6] = 0.0  # quat z

        # Set default joint positions
        for i in range(16):
            self.data.qpos[7 + i] = DEFAULT_JOINT_POS[i]

        # Initial forward velocity if requested
        self.data.qvel[0] = init_vx
        if init_vx > 0.0:
            init_w = init_vx / WHEEL_RADIUS_M
            for w_idx in WHEEL_ACT_INDICES:
                self.data.qvel[6 + w_idx] = init_w

        mujoco.mj_forward(self.model, self.data)

        # Settle for 0.2s if starting from rest
        if init_vx == 0.0:
            for _ in range(400):
                for leg in range(4):
                    base_j = leg * 4
                    self.data.ctrl[base_j + 0] = np.clip(80.0 * (DEFAULT_JOINT_POS[base_j + 0] - self.data.qpos[7 + base_j + 0]) - 2.5 * self.data.qvel[6 + base_j + 0], -40, 40)
                    self.data.ctrl[base_j + 1] = np.clip(80.0 * (DEFAULT_JOINT_POS[base_j + 1] - self.data.qpos[7 + base_j + 1]) - 2.5 * self.data.qvel[6 + base_j + 1], -40, 40)
                    self.data.ctrl[base_j + 2] = np.clip(120.0 * (DEFAULT_JOINT_POS[base_j + 2] - self.data.qpos[7 + base_j + 2]) - 3.5 * self.data.qvel[6 + base_j + 2], -80, 80)
                    self.data.ctrl[base_j + 3] = 0.0
                mujoco.mj_step(self.model, self.data)

    def extract_ground_reaction_forces(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extracts normal (Fz) and tangential (Fx, Fy) ground reaction forces per wheel."""
        f_x = np.zeros(4, dtype=np.float64)
        f_y = np.zeros(4, dtype=np.float64)
        f_z = np.zeros(4, dtype=np.float64)

        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            for leg_i, w_gid in enumerate(self.wheel_geom_ids):
                if (g1 == w_gid and g2 == self.floor_geom_id) or (g2 == w_gid and g1 == self.floor_geom_id):
                    # Contact force in contact frame
                    c_force = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(self.model, self.data, c_idx, c_force)
                    # Normal force is c_force[0] (along contact normal)
                    # Tangential forces are c_force[1], c_force[2]
                    # Transform contact frame normal to world frame
                    c_frame = con.frame.reshape(3, 3)
                    world_force = c_frame.T @ c_force[:3]
                    f_x[leg_i] += world_force[0]
                    f_y[leg_i] += world_force[1]
                    f_z[leg_i] += world_force[2]
        return f_x, f_y, f_z

    def run_trial(
        self,
        mode: str,
        duration_s: float = 6.0,
        stepping_freq_hz: float = 2.5,
        stride_amp_thigh: float = 0.20,
        stride_amp_calf: float = 0.25,
        leap_force_thigh: float = 0.30,
        leap_force_calf: float = 0.45,
        target_wheel_rad_s: float = 40.0,
        init_vx: float = 0.0,
    ) -> dict[str, Any]:
        """Runs a complete simulation trial for a given gait mode."""
        self.reset(init_vx=init_vx)
        n_steps = int(duration_s / self.dt)
        ctrl_decimation = int(self.control_dt / self.dt)

        times = []
        vx_list = []
        ax_list = []
        w_vel_list = []
        slip_list = []
        fx_legs = []
        fz_legs = []
        tau_list = []
        p_mech_list = []
        pitch_list = []
        roll_list = []
        base_z_list = []

        prev_vx = init_vx

        for step in range(n_steps):
            t = step * self.dt

            # Controller update at 500 Hz
            if step % ctrl_decimation == 0:
                phase = 2.0 * math.pi * stepping_freq_hz * t

                # Smooth wheel ramp if starting from rest
                if init_vx == 0.0:
                    current_target_w = min(target_wheel_rad_s, target_wheel_rad_s * (t / 1.5))
                else:
                    current_target_w = target_wheel_rad_s

                # Base orientation feedback for attitude stabilization
                q_w, q_x, q_y, q_z = self.data.qpos[3:7]
                roll = math.atan2(2 * (q_w * q_x + q_y * q_z), 1 - 2 * (q_x**2 + q_y**2))
                pitch = math.asin(np.clip(2 * (q_w * q_y - q_z * q_x), -1.0, 1.0))
                dq_roll = float(self.data.qvel[3])
                dq_pitch = float(self.data.qvel[4])

                pitch_corr = -1.2 * pitch - 0.15 * dq_pitch
                roll_corr = -1.0 * roll - 0.10 * dq_roll

                q_des = DEFAULT_JOINT_POS.copy()

                if mode == "A" or mode == "D":  # Pure Wheel Rolling
                    pass  # Keep nominal stance

                elif mode == "B":  # Synchronized Leg Stepping (Trot Gait)
                    # Diagonal pair 1: FL (idx 0..2) & RR (idx 12..14)
                    # Diagonal pair 2: FR (idx 4..6) & RL (idx 8..10)
                    sin_p1 = math.sin(phase)
                    sin_p2 = math.sin(phase + math.pi)

                    # Backward sweep pushes horizontally against ground
                    # Pair 1: FL & RR
                    q_des[1] += stride_amp_thigh * sin_p1
                    q_des[2] += stride_amp_calf * sin_p1
                    q_des[13] += stride_amp_thigh * sin_p1
                    q_des[14] += stride_amp_calf * sin_p1

                    # Pair 2: FR & RL
                    q_des[5] += stride_amp_thigh * sin_p2
                    q_des[6] += stride_amp_calf * sin_p2
                    q_des[9] += stride_amp_thigh * sin_p2
                    q_des[10] += stride_amp_calf * sin_p2

                elif mode == "C":  # Intermittent Wheel Unloading (Bounding / Leaping)
                    # Bounding: Front legs (FL+FR) in phase, Rear legs (RL+RR) anti-phase
                    sin_front = math.sin(phase)
                    sin_rear = math.sin(phase + math.pi)

                    # Extension phase launches body upward, retraction unweights wheel
                    q_des[1] += leap_force_thigh * sin_front
                    q_des[2] += leap_force_calf * sin_front
                    q_des[5] += leap_force_thigh * sin_front
                    q_des[6] += leap_force_calf * sin_front

                    q_des[9] += leap_force_thigh * sin_rear
                    q_des[10] += leap_force_calf * sin_rear
                    q_des[13] += leap_force_thigh * sin_rear
                    q_des[14] += leap_force_calf * sin_rear

                # Compute PD torques for legs + velocity torques for wheels
                q = self.data.qpos[7:23]
                dq = self.data.qvel[6:22]

                tau_act = np.zeros(16, dtype=np.float64)

                for leg_i in range(4):
                    base_j = leg_i * 4
                    p_sign = 1.0 if leg_i < 2 else -1.0
                    r_sign = 1.0 if leg_i in [0, 2] else -1.0

                    q_h_target = q_des[base_j] + r_sign * roll_corr
                    q_t_target = q_des[base_j + 1] + p_sign * pitch_corr
                    q_c_target = q_des[base_j + 2]

                    # Hip abduction
                    tau_h = KP_HIP * (q_h_target - q[base_j]) - KD_HIP * dq[base_j]
                    tau_act[base_j] = dc_motor_clip(tau_h, dq[base_j], EFFORT_HIP, V_NL_HIP, EFFORT_HIP)

                    # Thigh
                    tau_t = KP_THIGH * (q_t_target - q[base_j + 1]) - KD_THIGH * dq[base_j + 1]
                    tau_act[base_j + 1] = dc_motor_clip(tau_t, dq[base_j + 1], EFFORT_THIGH, V_NL_THIGH, EFFORT_THIGH)

                    # Calf
                    tau_c = KP_CALF * (q_c_target - q[base_j + 2]) - KD_CALF * dq[base_j + 2]
                    tau_act[base_j + 2] = dc_motor_clip(tau_c, dq[base_j + 2], EFFORT_CALF, V_NL_CALF, EFFORT_CALF)

                    # Wheel: Velocity target control towards current_target_w
                    w_err = current_target_w - dq[base_j + 3]
                    tau_w_des = KD_WHEEL * w_err * 2.0
                    tau_act[base_j + 3] = dc_motor_clip(tau_w_des, dq[base_j + 3], EFFORT_WHEEL, V_NL_WHEEL, EFFORT_WHEEL)

                self.data.ctrl[:] = tau_act

            # Step physics
            mujoco.mj_step(self.model, self.data)

            # Sample metrics at 100 Hz (every 20 steps)
            if step % 20 == 0:
                vx = float(self.data.qvel[0])
                ax = (vx - prev_vx) / 0.01 if step > 0 else 0.0
                prev_vx = vx

                w_vels = [self.data.qvel[6 + w_idx] for w_idx in WHEEL_ACT_INDICES]
                mean_w = float(np.mean(w_vels))

                # Wheel slip: S = (w * r - vx) / max(w * r, vx, 0.05)
                w_surf = mean_w * WHEEL_RADIUS_M
                denom = max(w_surf, vx, 0.05)
                slip = float((w_surf - vx) / denom)

                # Ground reaction forces
                fx, fy, fz = self.extract_ground_reaction_forces()

                # Mechanical power
                torques = np.abs(self.data.qfrc_actuator[6:22])
                jvels = np.abs(self.data.qvel[6:22])
                p_mech = float(np.sum(torques * jvels))

                # Pitch and Roll from quaternion
                q_w, q_x, q_y, q_z = self.data.qpos[3:7]
                roll = math.atan2(2 * (q_w * q_x + q_y * q_z), 1 - 2 * (q_x**2 + q_y**2))
                pitch = math.asin(np.clip(2 * (q_w * q_y - q_z * q_x), -1.0, 1.0))

                times.append(t)
                vx_list.append(vx)
                ax_list.append(ax)
                w_vel_list.append(mean_w)
                slip_list.append(slip)
                fx_legs.append(fx)
                fz_legs.append(fz)
                tau_list.append(torques)
                p_mech_list.append(p_mech)
                pitch_list.append(math.degrees(pitch))
                roll_list.append(math.degrees(roll))
                base_z_list.append(float(self.data.qpos[2]))

        # Summarize results over steady-state (last 3 seconds: t in [3.0, 6.0])
        ss_idx = [i for i, t in enumerate(times) if t >= 3.0]
        ss_vx = np.array([vx_list[i] for i in ss_idx])
        ss_ax = np.array([ax_list[i] for i in ss_idx])
        ss_w = np.array([w_vel_list[i] for i in ss_idx])
        ss_slip = np.array([slip_list[i] for i in ss_idx])
        ss_p = np.array([p_mech_list[i] for i in ss_idx])
        ss_pitch = np.array([pitch_list[i] for i in ss_idx])
        ss_roll = np.array([roll_list[i] for i in ss_idx])
        ss_z = np.array([base_z_list[i] for i in ss_idx])

        # Net horizontal impulse over full trial per leg: integral(Fx dt)
        dt_sample = times[1] - times[0] if len(times) > 1 else 0.01
        all_fx = np.array(fx_legs)  # (N, 4)
        net_impulses_ns = np.sum(all_fx, axis=0) * dt_sample

        # Cost of Transport: CoT = P_mech / (m * g * v_x)
        mean_p = float(np.mean(ss_p))
        mean_vx = float(np.mean(ss_vx))
        cot = mean_p / (TOTAL_MASS_KG * GRAVITY_MSS * max(mean_vx, 0.05))

        # Peak instantaneous speed
        max_inst_vx = float(np.max(vx_list))

        return {
            "mode": mode,
            "steady_state_mean_vx": mean_vx,
            "steady_state_std_vx": float(np.std(ss_vx)),
            "steady_state_median_vx": float(np.median(ss_vx)),
            "max_instantaneous_vx": max_inst_vx,
            "peak_acceleration_m_s2": float(np.max(ax_list)),
            "mean_wheel_vel_rad_s": float(np.mean(ss_w)),
            "mean_slip_ratio": float(np.mean(ss_slip)),
            "mean_mechanical_power_w": mean_p,
            "cost_of_transport": cot,
            "mean_pitch_deg": float(np.mean(ss_pitch)),
            "std_pitch_deg": float(np.std(ss_pitch)),
            "mean_roll_deg": float(np.mean(ss_roll)),
            "std_roll_deg": float(np.std(ss_roll)),
            "mean_base_height_m": float(np.mean(ss_z)),
            "net_horizontal_impulse_per_leg_ns": {
                "FL": float(net_impulses_ns[0]),
                "FR": float(net_impulses_ns[1]),
                "RL": float(net_impulses_ns[2]),
                "RR": float(net_impulses_ns[3]),
                "total": float(np.sum(net_impulses_ns)),
            },
            "flight_phase_pct": float(np.mean([np.sum(fz) < 1.0 for fz in fz_legs])) * 100.0,
        }


def main():
    print("================================================================================")
    print("E3 STAGE 2: CPU MUJOCO SCRIPTED GAIT FEASIBILITY EXPERIMENT")
    print("================================================================================")

    sim = ScriptedGaitSimulator()

    results = {}

    # 1. Mode A: Pure Wheel Rolling Reference
    print("\n[Running Mode A: Pure Wheels Rolling (Legs Stationary)]...")
    res_a = sim.run_trial(mode="A", duration_s=6.0)
    results["Mode_A_pure_rolling"] = res_a
    print(f"  Mode A Result: Mean Speed = {res_a['steady_state_mean_vx']:.3f} m/s | Max Inst = {res_a['max_instantaneous_vx']:.3f} m/s | Wheel = {res_a['mean_wheel_vel_rad_s']:.1f} rad/s | CoT = {res_a['cost_of_transport']:.3f}")

    # 2. Mode B: Wheels Rolling with Scripted Leg Stepping (Grounded Trot)
    # Test across multiple stepping frequencies (1.5 Hz, 2.5 Hz, 3.5 Hz)
    for freq in [1.5, 2.5, 3.5]:
        print(f"\n[Running Mode B: Wheels + Scripted Stepping Trot ({freq:.1f} Hz)]...")
        res_b = sim.run_trial(mode="B", duration_s=6.0, stepping_freq_hz=freq, stride_amp_thigh=0.25, stride_amp_calf=0.35)
        results[f"Mode_B_stride_trot_{freq}Hz"] = res_b
        print(f"  Mode B ({freq}Hz) Result: Mean Speed = {res_b['steady_state_mean_vx']:.3f} m/s | Max Inst = {res_b['max_instantaneous_vx']:.3f} m/s | CoT = {res_b['cost_of_transport']:.3f} | Total Impulse = {res_b['net_horizontal_impulse_per_leg_ns']['total']:.2f} N.s")

    # 3. Mode C: Intermittent Wheel Unloading with Scripted Stepping (Dynamic Bounding)
    for freq in [2.0, 3.0]:
        print(f"\n[Running Mode C: Dynamic Leaping / Bounding ({freq:.1f} Hz)]...")
        res_c = sim.run_trial(mode="C", duration_s=6.0, stepping_freq_hz=freq, leap_force_thigh=0.30, leap_force_calf=0.45)
        results[f"Mode_C_dynamic_leaping_{freq}Hz"] = res_c
        print(f"  Mode C ({freq}Hz) Result: Mean Speed = {res_c['steady_state_mean_vx']:.3f} m/s | Max Inst = {res_c['max_instantaneous_vx']:.3f} m/s | Flight = {res_c['flight_phase_pct']:.1f}% | CoT = {res_c['cost_of_transport']:.3f}")

    # 4. Mode D: High-Speed Wheel Back-EMF Drag Test (Init vx = 5.0 m/s)
    print("\n[Running Mode D: Initial 5.0 m/s Back-EMF Drag Deceleration Test]...")
    res_d = sim.run_trial(mode="D", duration_s=4.0, init_vx=5.0, target_wheel_rad_s=40.0)
    results["Mode_D_high_speed_drag_test"] = res_d
    print(f"  Mode D Result: Steady Speed = {res_d['steady_state_mean_vx']:.3f} m/s | Wheel = {res_d['mean_wheel_vel_rad_s']:.1f} rad/s | Peak Decel = {res_d['peak_acceleration_m_s2']:.2f} m/s^2")

    out_json = "audit/e3_scripted_gait_results.json"
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[INFO] Scripted gait results saved to: {out_json}")
    print("================================================================================")


if __name__ == "__main__":
    main()
