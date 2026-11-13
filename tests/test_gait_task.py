"""CPU tests for the TwoFold-Gait task: config wiring, symmetry, heading hold, command lanes.

    PYTHONPATH=. python -m unittest tests.test_gait_task -v

No simulator: the env config is built (cheap) but never stepped; the command term runs
on the stub robot from ``tests/test_twofold_curriculum.py``.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

import torch

from xterra_loco.mjlab.rl.heading_hold import HeadingHold, euler_yaw_rate, pi_step
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import GAIT, WIDE_ROBUST, DriftCfg, GaitCfg, RobustCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_env_cfg import dhav1w_gait_env_cfg, payload_alpha
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_gait_ppo_runner_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import symmetry as sym

_CFG = None


def built():
    global _CFG
    if _CFG is None:
        _CFG = dhav1w_gait_env_cfg()
    return _CFG


class ConfigTest(unittest.TestCase):
    def test_robust_limits_reach_rho_one(self):
        rb = RobustCfg(com_xy_max=0.11, com_z_max=0.2, push_force_min=260.0, push_force_max=320.0,
                       friction_min=0.2, friction_max=1.3, payload_max_kg=13.0, obstacle_height_m=(0.02, 0.13))
        c = dhav1w_gait_env_cfg(g=replace(GaitCfg(), robust=rb))
        tf = c.commands["twist"].twofold
        self.assertEqual(tf.com_xy_range[1], 0.11)
        self.assertEqual(tf.com_z_max_range[1], 0.2)
        self.assertEqual(tf.push_force_lo_range[1], 260.0)
        self.assertEqual(tf.push_force_hi_range[1], 320.0)
        self.assertEqual(tf.friction_lo_range[1], 0.2)
        self.assertEqual(tf.friction_hi_range[1], 1.3)
        self.assertAlmostEqual(c.events["base_inertia"].params["alpha_range"][1], payload_alpha(13.0))
        self.assertEqual(c.scene.terrain.terrain_generator.sub_terrains["obstacles"].obstacle_height_range[1], 0.13)
        self.assertEqual(GAIT.curriculum.com_xy_range[1], 0.07)  # the shared default is not mutated

    def test_wide_robust_exceeds_problem_statement(self):
        self.assertGreater(WIDE_ROBUST.com_xy_max, 0.07)
        self.assertGreater(WIDE_ROBUST.com_z_max, 0.14)
        self.assertGreater(WIDE_ROBUST.obstacle_height_m[1], 0.10)
        self.assertGreaterEqual(RobustCfg().payload_max_kg, 10.0)
        self.assertGreaterEqual(RobustCfg().push_force_min, 250.0)

    def test_defaults_from_the_playbook(self):
        tf, rb = GAIT.curriculum, GAIT.robust
        self.assertEqual((tf.rho_first, tf.rho_full_before_cap_x, tf.rho_unlock_at, tf.lock_max_decisions),
                         (False, 2.0, 0.8, 60))  # gait_v2: no speed lock
        self.assertEqual((tf.rho_step, tf.terrain_max_row_until_unlock), (0.025, 5))
        self.assertEqual((tf.dash_frac, tf.step_frac, tf.stop_frac, tf.leash_frac), (0.20, 0.15, 0.08, 0.75))
        self.assertTrue(0.12 <= tf.x_up_rel <= 0.14)
        self.assertEqual((rb.payload_min_kg, rb.payload_max_kg, rb.payload_zero_frac), (0.0, 12.0, 0.40))
        self.assertEqual((rb.friction_min, rb.friction_max), (0.25, 1.25))
        self.assertFalse(rb.grass_drag)  # added late, after a one-change test
        self.assertTrue(rb.soft_ground)

    def test_rewards_world_frame_and_safety(self):
        R = built().rewards
        self.assertNotIn("track_lin_vel_x", R)  # body-frame exp kernels replaced (PB 6.4)
        self.assertNotIn("track_lin_vel_y", R)
        for name in ("track_lin_vel_world", "track_lin_vel_world_lin", "straight_yaw_rate", "alive",
                     "coordinated_stroke", "speed_beyond_rolling", "joint_stop_proximity", "calf_overspeed",
                     "self_collision", "body_contact", "wheel_nominal_velocity", "stopping_speed"):
            self.assertIn(name, R)
        self.assertEqual(R["wheel_nominal_velocity"].params["action_scale"], 5.0)  # the deploy wheel scale
        self.assertEqual(R["track_ang_vel_z"].func.__name__, "track_ang_vel_z_exp_gated")
        self.assertEqual(R["track_ang_vel_z_lin"].func.__name__, "track_ang_vel_z_lin_gated")
        for gone in ("heading_hold", "straight_line_bias", "landing_window", "stance_balance", "thigh_stroke"):
            self.assertNotIn(gone, R)  # did not help (PB 6.2, run 21, run 10)

    def test_gait_v2_rewards(self):
        R = built().rewards
        for gone in ("wheel_air_dwell", "wheel_contact_cycles", "stance_leg_push", "position_progress"):
            self.assertNotIn(gone, R)  # nothing charges a wheel lift while moving
        for name in ("gait_lr_balance", "air_time_variance", "world_vel_drift", "world_heading_drift",
                     "world_pos_drift", "stance_contact_when_still", "ground_reaction_force_stalled",
                     "wheel_action_saturation"):
            self.assertIn(name, R)
            self.assertLess(R[name].weight, 0.0)  # stage 6: drift penalties back (stage 5 drifted without them)
        self.assertEqual(R["wheel_action_saturation"].params["threshold"], 9.0)  # 45 rad/s / scale 5
        # Stage 2
        for name in ("load_lr_balance", "hip_range"):
            self.assertIn(name, R)
            self.assertLess(R[name].weight, 0.0)
        self.assertEqual(R["self_collision"].weight, -10.0)
        self.assertEqual(R["hip_range"].params["soft"], 0.45)
        self.assertEqual((R["calf_overspeed"].weight, R["calf_overspeed"].params["frac"]), (-2.0, 0.9))
        self.assertEqual(R["hip_thigh_overspeed"].params["frac"], 0.9)
        self.assertEqual(R["world_heading_drift"].params["knee"], 0.02)
        self.assertEqual(list(built().observations["critic"].terms)[-1], "payload")
        self.assertEqual(R["ground_reaction_force_moving"].params["reference_force"], 170.0)
        self.assertEqual(R["joint_pos_penalty"].params["moving_scale"], 0.25)
        self.assertEqual(R["joint_pos_penalty"].params["stand_still_scale"], 15.0)
        self.assertEqual(R["coordinated_stroke"].params["balance_tau_s"], 0.8)
        self.assertEqual(tuple(R["coordinated_stroke"].params["cmd_ramp"]), (1.8, 2.8))
        self.assertEqual(R["diagonal_stroke"].params["max_air_s"], 0.35)
        self.assertEqual(R["straight_yaw_rate"].params["restore_kp"], 1.5)  # the heading hold is off
        self.assertLess(GAIT.reward.coord_ramp[0], 3.27)  # gait_v1 rolled at 3.27 m/s and never reached 3.4

    def test_heading_observation_keeps_the_contract(self):
        c = built()
        self.assertFalse(GAIT.drift.heading_hold)
        jp = c.observations["actor"].terms["joint_pos"]
        self.assertEqual(jp.func.__wrapped__.__name__, "joint_pos_rel_heading_in_wheel_slots")
        self.assertEqual(c.observations["actor"].history_length, 6)
        self.assertEqual(list(c.observations["actor"].terms), ["command", "base_ang_vel", "projected_gravity",
                                                               "joint_pos", "joint_vel", "actions", "pose_commands"])
        self.assertIn("held_line_error", c.observations["critic"].terms)
        self.assertIn("gait", c.curriculum)

    def test_terrain_stairs_share_and_gate_exclusion(self):
        c = built()
        sub = c.scene.terrain.terrain_generator.sub_terrains
        total = sum(t.proportion for t in sub.values())
        self.assertAlmostEqual(sub["stairs"].proportion / total, GAIT.robust.stairs_share, places=6)
        self.assertEqual(tuple(sub["stairs"].step_height_range), GAIT.robust.stairs_step_m)
        self.assertIn("stairs", c.commands["twist"].twofold.gate_exclude_terrains)
        self.assertEqual(c.curriculum["terrain_levels"].params["max_row_until_unlock"], 5)

    def test_noise_payload_and_push(self):
        c = built()
        t = c.observations["actor"].terms
        self.assertEqual((t["base_ang_vel"].noise.n_min, t["base_ang_vel"].noise.n_max), (-0.05, 0.05))
        self.assertEqual((t["command"].noise.n_min, t["command"].noise.n_max), (-0.05, 0.05))
        self.assertEqual(c.events["base_inertia"].params["zero_frac"], 0.40)
        self.assertNotIn("push_robot", c.events)
        self.assertIn("push_impulse", c.events)
        self.assertNotIn("ground_rolling_drag", c.events)

    def test_decimation_two_at_50_hz(self):
        c = built()
        self.assertEqual(c.decimation, 2)
        self.assertAlmostEqual(c.sim.mujoco.timestep, 0.01)
        self.assertAlmostEqual(c.decimation * c.sim.mujoco.timestep, 0.02)
        for s in c.scene.sensors:
            if getattr(s, "history_length", 0):
                self.assertEqual(s.history_length, 2, s.name)  # one policy step of substeps
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.gait_cfg import SimCfg

        with self.assertRaises(ValueError):
            dhav1w_gait_env_cfg(g=replace(GaitCfg(), sim=SimCfg(decimation=2, sim_dt=0.005)))

    def test_ppo(self):
        rl = dhav1w_gait_ppo_runner_cfg()
        self.assertEqual(rl.algorithm.entropy_coef, 0.0025)  # stage 2: the action std was climbing
        self.assertEqual(rl.experiment_name, "mjlab/dhav1w")
        self.assertEqual(rl.actor.distribution_cfg["std_range"][1], 1.5)
        self.assertEqual(tuple(rl.actor.hidden_dims), (512, 256, 128))
        self.assertTrue(rl.algorithm.symmetry_cfg["use_data_augmentation"])
        self.assertIsNone(dhav1w_gait_ppo_runner_cfg(symmetry=False).algorithm.symmetry_cfg)


class SymmetryTest(unittest.TestCase):
    def test_involution_and_width(self):
        x = torch.randn(7, 360)
        self.assertTrue(torch.equal(sym.mirror_actor_obs(sym.mirror_actor_obs(x)), x))
        a = torch.randn(7, 16)
        self.assertTrue(torch.equal(sym.mirror_actions(sym.mirror_actions(a)), a))
        with self.assertRaises(ValueError):
            sym.mirror_actor_obs(torch.zeros(1, 359))

    def test_term_major_layout(self):
        """Command wz of every frame (index 2 + 3f) flips; FL hip pos of frame f swaps with FR's, sign flipped."""
        x = torch.zeros(1, 360)
        H = 6
        for f in range(H):
            x[0, 3 * f + 2] = 0.5  # command wz, frame f
            x[0, 3 * f + 0] = 2.0  # command vx
        jp = 9 * H  # joint_pos block starts after command, gyro, gravity
        x[0, jp + 16 * 3 + 0] = 0.3  # frame 3, FL hip
        x[0, jp + 16 * 3 + 1] = 0.7  # frame 3, FL thigh
        m = sym.mirror_actor_obs(x)
        for f in range(H):
            self.assertEqual(m[0, 3 * f + 2].item(), -0.5)
            self.assertEqual(m[0, 3 * f + 0].item(), 2.0)
        self.assertAlmostEqual(m[0, jp + 16 * 3 + 4].item(), -0.3)  # -> FR hip, sign flipped
        self.assertAlmostEqual(m[0, jp + 16 * 3 + 5].item(), 0.7)  # -> FR thigh, sign kept
        self.assertEqual(m[0, jp + 16 * 3 + 0].item(), 0.0)

    def test_gravity_and_gyro(self):
        x = torch.zeros(1, 360)
        H = 6
        x[0, 3 * H + 5 * 3 + 0] = 0.1  # newest gyro wx (roll rate)
        x[0, 6 * H + 5 * 3 + 1] = 0.2  # newest gravity gy (rolled)
        m = sym.mirror_actor_obs(x)
        self.assertAlmostEqual(m[0, 3 * H + 15].item(), -0.1)
        self.assertAlmostEqual(m[0, 6 * H + 16].item(), -0.2)

    def test_augmentation_shapes(self):
        from tensordict import TensorDict

        obs = TensorDict({"actor": torch.randn(4, 360), "critic": torch.randn(4, 414)}, batch_size=[4])
        o, a = sym.lr_mirror_augmentation(obs=obs, actions=torch.randn(4, 16))
        self.assertEqual(o.batch_size[0], 8)
        self.assertEqual(a.shape, (8, 16))
        self.assertTrue(torch.equal(o["critic"][4:], obs["critic"]))
        self.assertTrue(torch.equal(o["actor"][4:], sym.mirror_actor_obs(obs["actor"])))


def _quat_from_euler(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def _rot(q):
    w, x, y, z = q
    return torch.tensor([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=torch.float64)


class HeadingMathTest(unittest.TestCase):
    def test_euler_rate_matches_finite_difference(self):
        """psi_dot from gyro + gravity equals the numerical yaw derivative, tilted and rotating."""
        torch.manual_seed(1)
        dt = 1e-5
        for _ in range(20):
            e0 = torch.empty(3).uniform_(-0.5, 0.5).tolist()
            de = torch.empty(3).uniform_(-1.0, 1.0).tolist()  # Euler rates (roll, pitch, yaw)
            e1 = [a + b * dt for a, b in zip(e0, de)]
            R0, R1 = _rot(_quat_from_euler(*e0)), _rot(_quat_from_euler(*e1))
            W = R0.T @ (R1 - R0) / dt  # body-frame skew matrix
            w = torch.tensor([[W[2, 1], W[0, 2], W[1, 0]]], dtype=torch.float32)
            g = (R0.T @ torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)).float().unsqueeze(0)
            self.assertAlmostEqual(euler_yaw_rate(w, g).item(), de[2], places=3)

    def test_pi_step(self):
        psi, integ = torch.zeros(2), torch.zeros(2)
        active = torch.tensor([True, False])
        for _ in range(50):  # 1 s turning at -0.05 rad/s
            psi, integ, corr = pi_step(psi, integ, torch.full((2,), -0.05), active, 2.0, 0.5, 0.3, 0.02)
        self.assertAlmostEqual(psi[0].item(), -0.05, places=5)
        self.assertGreater(corr[0].item(), 0.1)  # turns back
        self.assertEqual(corr[1].item(), 0.0)  # inactive: no correction, state reset
        self.assertEqual(psi[1].item(), 0.0)
        psi, integ, corr = pi_step(torch.tensor([-1.0]), torch.zeros(1), torch.zeros(1), torch.tensor([True]),
                                   2.0, 0.5, 0.3, 0.02)
        self.assertAlmostEqual(corr.item(), 0.3, places=6)  # clipped


from tests.test_twofold_curriculum import make_command, step_robot  # noqa: E402


class CommandLaneTest(unittest.TestCase):
    def _term(self, **kw):
        term, env, data = make_command(dash_frac=0.0, **kw)
        data.projected_gravity_b = torch.tensor([[0.0, 0.0, -1.0]]).repeat(term.num_envs, 1)
        return term, env, data

    def test_skate_lane_waits_for_unlock(self):
        term, env, data = self._term(skate_frac=1.0)
        term.reset(torch.arange(term.num_envs))
        self.assertFalse(bool(term.is_skate_env.any()))
        env._xt_speed_twofold = {"speed_unlocked": True}
        term.reset(torch.arange(term.num_envs))
        self.assertGreater(int(term.is_skate_env.sum()), term.num_envs // 2)

    def test_stairs_commands_limited_and_not_certified(self):
        from types import SimpleNamespace

        term, env, data = self._term()
        n = term.num_envs
        types = torch.zeros(n, dtype=torch.long)
        types[: n // 2] = 6
        env.scene.terrain = SimpleNamespace(terrain_types=types)
        term._stairs_col = 6
        env._xt_speed_twofold = {"speed_unlocked": True}
        term.cfg.ranges.lin_vel_x = (-2.0, 6.0)
        term.reset(torch.arange(n))
        on = types == 6
        self.assertTrue(bool((term.target[on, 0] <= 1.5 + 1e-6).all()))
        self.assertTrue(bool((term.target[on, 0] >= -1.0 - 1e-6).all()))
        self.assertTrue(bool((term.target[on, 1:].abs() <= 0.5 + 1e-6).all()))
        self.assertTrue(bool(term.is_probe_env[on].all()))  # excluded from every gate
        self.assertGreater(float(term.target[~on, 0].max()), 1.5)  # other columns keep the cap

    def test_heading_hold_in_the_loop_matches_the_wrapper(self):
        """The training correction equals what HeadingHold adds at deploy for the same IMU data."""
        dc = replace(DriftCfg(), heading_hold=True, heading_offset_frac=0.0)
        term, env, data = self._term()
        term.cfg.drift, term.cfg.gyro_noise = dc, 0.0
        ids = torch.arange(term.num_envs)
        term.reset(ids)
        term.target[:] = torch.tensor([3.0, 0.0, 0.0])
        term.cmd[:] = torch.tensor([3.0, 0.0, 0.0])
        term.yaw_delay[:] = 0.0
        term.is_standing_env[:] = False
        hh = HeadingHold(torch.nn.Identity(), kp=dc.hh_kp, ki=dc.hh_ki, limit=dc.hh_limit,
                         wz_deadband=dc.hh_deadband, min_speed=dc.hh_min_speed)
        x = torch.zeros(term.num_envs, 360)
        x[:, 0:18] = torch.tensor([3.0, 0.0, 0.0]).repeat(6)
        x[:, 36:54] = torch.tensor([0.0, 0.0, -1.0]).repeat(6)  # gravity block (term-major)
        data.root_link_ang_vel_b[:, 2] = -0.04  # steady drift to the right
        x[:, 18:36] = 0.25 * torch.tensor([0.0, 0.0, -0.04]).repeat(6)  # back-filled: the wrapper resets
        for k in range(100):
            term._update_command()
            y = hh(x)
            x[:, 18] = 1e-4 * (k + 1)  # oldest gyro frame differs: no longer a fresh history
        shown = term.vel_command_b[:, 2]
        self.assertTrue(torch.allclose(shown, y[:, 17], atol=1e-5))  # newest command wz frame
        self.assertTrue(bool((shown > 0.05).all()))  # it turns back left
        self.assertTrue(torch.allclose(term.driver_command[:, 2], torch.zeros(term.num_envs)))
        term.target[:, 2] = 0.5  # the driver turns: the hold lets go at once
        term.accel_yaw[:] = 100.0
        term._update_command()
        self.assertTrue(torch.allclose(term.hh_corr, torch.zeros(term.num_envs)))

    def test_heading_observation_matches_the_wrapper(self):
        from types import SimpleNamespace

        """HeadingObs writes into the wheel slots what the training observation puts there."""
        from xterra_loco.mjlab.rl.heading_hold import HeadingObs
        from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo

        dc = replace(DriftCfg(), heading_offset_frac=0.0)  # deploy: no offset practice
        self.assertTrue(dc.heading_obs)
        term, env, data = self._term()
        term.cfg.drift, term.cfg.gyro_noise = dc, 0.0
        n = term.num_envs
        term.reset(torch.arange(n))
        term.target[:] = torch.tensor([3.0, 0.0, 0.0])
        term.cmd[:] = torch.tensor([3.0, 0.0, 0.0])
        term.yaw_delay[:] = 0.0
        term.is_standing_env[:] = False
        data.joint_pos = torch.zeros(n, 16)
        data.default_joint_pos = torch.zeros(n, 16)
        env.scene.robot.joint_names = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
        term._pose_term = False
        env.command_manager.get_term = lambda name: term
        asset = SimpleNamespace(name="robot", joint_ids=slice(None))
        wrap = torch.jit.script(HeadingObs(torch.nn.Identity(), scale=dc.heading_obs_scale, max_rad=dc.heading_obs_max_rad,
                                           wz_deadband=dc.hh_deadband, min_speed=dc.hh_min_speed))
        x = torch.zeros(n, 360)
        x[:, 0:18] = torch.tensor([3.0, 0.0, 0.0]).repeat(6)
        x[:, 36:54] = torch.tensor([0.0, 0.0, -1.0]).repeat(6)
        hist = []
        for k in range(60):
            data.root_link_ang_vel_b[:, 2] = -0.04 - 0.001 * k  # drifting right, faster and faster
            x[:, 18:36] = torch.cat((x[:, 21:36], 0.25 * data.root_link_ang_vel_b), dim=1)  # roll the gyro frames
            if k == 0:
                x[:, 18:36] = (0.25 * data.root_link_ang_vel_b).repeat(1, 6)  # back-filled: the wrapper resets
            term._update_command()
            hist.append(xo.joint_pos_rel_heading_in_wheel_slots(env, asset, scale=dc.heading_obs_scale,
                                                                 max_rad=dc.heading_obs_max_rad))
            y = wrap(x)
        self.assertTrue(torch.equal(term.vel_command_b, term.cmd))  # the command is not touched
        newest = hist[-1]
        self.assertTrue(bool((newest[:, 3] < -0.1).all()))  # psi < 0 (turned right), x 5
        self.assertTrue(torch.equal(newest[:, [3, 11]], -newest[:, [7, 15]]))  # + left, - right
        self.assertEqual(float(newest[:, [0, 1, 2, 4, 5, 6]].abs().max()), 0.0)
        for j in range(6):  # all six frames of the joint-position term, oldest first
            self.assertTrue(torch.allclose(y[:, 54 + 16 * j:70 + 16 * j], hist[-6 + j], atol=1e-5))
        other = torch.ones(360, dtype=torch.bool)
        for j in range(6):
            other[[54 + 16 * j + c for c in (3, 7, 11, 15)]] = False
        self.assertTrue(torch.equal(y[:, other], x[:, other]))  # nothing else is changed
        # Mirror: swapping left and right wheel slots flips the sign of the heading error.
        m = sym.mirror_actor_obs(y)
        self.assertTrue(torch.allclose(m[:, 54 + 3], -y[:, 54 + 3]))
        # True heading error and sideways offset follow the simulator, not the IMU.
        data.heading_w[:] = 0.2
        data.root_link_lin_vel_w[:, 1] = 0.5
        term._update_command()
        self.assertTrue(torch.allclose(term.hh_true, torch.full((n,), 0.2)))
        self.assertTrue(torch.allclose(term.hh_cross, torch.full((n,), 0.5 * 0.02), atol=1e-6))
        term.target[:, 2] = 0.5  # the driver turns: estimate and line reset
        term.accel_yaw[:] = 100.0
        term._update_command()
        self.assertEqual(float(term.hh_psi.abs().max()), 0.0)
        self.assertEqual(float(term.hh_true.abs().max()), 0.0)
        self.assertEqual(float(term.hh_cross.abs().max()), 0.0)

    def test_heading_offset_practice(self):
        """Stage 2: a share of robots starts off its line; estimate and true line move together."""
        dc = replace(DriftCfg(), heading_offset_frac=0.5, heading_offset_max=0.35)
        term, env, data = self._term()
        term.cfg.drift, term.cfg.gyro_noise = dc, 0.0
        n = term.num_envs
        term.reset(torch.arange(n))
        term.target[:] = torch.tensor([3.0, 0.0, 0.0])
        term.cmd[:] = torch.tensor([3.0, 0.0, 0.0])
        term.yaw_delay[:] = 0.0
        term.is_standing_env[:] = False
        data.heading_w[:] = 0.4
        term._update_command()
        off = term.hh_psi.clone()
        picked = off.abs() > 1e-6
        self.assertTrue(0.35 < float(picked.float().mean()) < 0.65)
        self.assertLessEqual(float(off.abs().max()), 0.35)
        self.assertTrue(torch.allclose(term.hh_true, off, atol=1e-6))  # what the actor sees is the true error
        self.assertTrue(torch.allclose(term.hh_yaw0, 0.4 - off, atol=1e-6))  # the line to turn back onto
        term._update_command()  # no new offset while the hold stays engaged
        self.assertTrue(torch.allclose(term.hh_psi, off, atol=1e-6))
        # The robot turns onto the line: both errors go to zero together.
        data.heading_w[:] = term.hh_yaw0
        term._update_command()
        self.assertLess(float(term.hh_true.abs().max()), 1e-5)

    def test_turn_lane_has_in_place_turns(self):
        term, env, data = self._term(turn_frac=1.0, turn_in_place_frac=0.5, skate_frac=0.0)
        env._xt_speed_twofold = {"speed_unlocked": True}
        term.reset(torch.arange(term.num_envs))
        yaw = (term.target[:, 2] != 0.0) & (term.target[:, 1] == 0.0)
        spot = yaw & (term.target[:, 0] == 0.0)
        self.assertTrue(0.3 < float(spot.sum()) / float(yaw.sum()) < 0.7)

    def test_heading_hold_off_without_drift_cfg(self):
        term, env, data = self._term()
        term.reset(torch.arange(term.num_envs))
        data.root_link_ang_vel_b[:, 2] = -0.1
        for _ in range(20):
            term.compute(0.02)
            step_robot(data, term.cmd, 0.02)
        self.assertTrue(torch.equal(term.vel_command_b, term.cmd))


class DriftMetricsTest(unittest.TestCase):
    def test_velocity_angle(self):
        """Drift angle = angle from the desired to the measured world velocity, straight commands only."""
        from types import SimpleNamespace

        from xterra_loco.mjlab.tasks.velocity.mdp.drift_metrics import drift_metrics

        drv = torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 1.0]])  # last one turns
        term = SimpleNamespace(driver_command=drv, cfg=SimpleNamespace(drift=DriftCfg()))
        cmd_w = torch.tensor([[0.0, 3.0], [0.0, 3.0], [0.0, 3.0]])  # desired: world +y
        v_w = torch.tensor([[-math.sin(math.radians(10)), math.cos(math.radians(10))],  # 10 deg left
                            [math.sin(math.radians(4)), math.cos(math.radians(4))],  # 4 deg right
                            [1.0, 0.0]]) * 3.0
        env = SimpleNamespace(num_envs=3, command_manager=SimpleNamespace(get_term=lambda n: term),
                              _xt_world_err={"e": v_w - cmd_w, "cmd_w": cmd_w})
        out = drift_metrics(env, None, "twist")
        self.assertAlmostEqual(out["vel_angle_deg"].item(), 7.0, places=3)
        self.assertAlmostEqual(out["vel_angle_signed_deg"].item(), 3.0, places=3)


if __name__ == "__main__":
    unittest.main()
