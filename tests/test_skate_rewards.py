"""CPU tests for the skate reward terms (no simulator).

    PYTHONPATH=. python -m unittest tests.test_skate_rewards -v
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import skate_rewards as skr

AXLES = ("FL_axle", "FR_axle", "RL_axle", "RR_axle")
NOM = torch.tensor(skr.nominal_axle_offsets_b(AXLES))


class _Scene(dict):
    pass


def make_env(n=2, dt=0.02):
    data = SimpleNamespace(
        root_link_pos_w=torch.zeros(n, 3),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
        root_link_lin_vel_w=torch.zeros(n, 3),
        root_link_ang_vel_w=torch.zeros(n, 3),
        heading_w=torch.zeros(n),
        site_pos_w=NOM.unsqueeze(0).repeat(n, 1, 1).clone(),
        site_lin_vel_w=torch.zeros(n, 4, 3),
        joint_vel=torch.zeros(n, 16),
        qfrc_actuator=torch.zeros(n, 16),
        root_link_lin_vel_b=torch.zeros(n, 3),
    )
    sensor = SimpleNamespace(data=SimpleNamespace(current_air_time=torch.zeros(n, 4),
                                                  last_air_time=torch.zeros(n, 4)))
    sensor.first = torch.zeros(n, 4, dtype=torch.bool)
    sensor.compute_first_contact = lambda dt: sensor.first
    cmd = torch.zeros(n, 3)
    term = SimpleNamespace(command_counter=torch.ones(n, dtype=torch.long), time_left=torch.full((n,), 7.0),
                           is_skate_env=torch.zeros(n, dtype=torch.bool))
    cm = SimpleNamespace(get_command=lambda name: cmd, get_term=lambda name: term)
    env = SimpleNamespace(
        num_envs=n, device="cpu", step_dt=dt, common_step_counter=0,
        episode_length_buf=torch.full((n,), 100), command_manager=cm,
    )
    env.scene = _Scene(robot=SimpleNamespace(data=data), wheels=sensor)
    env.cmd, env.term = cmd, term
    return env


ASSET = SceneEntityCfg("robot", site_names=AXLES)
ASSET.site_ids = [0, 1, 2, 3]
WHEELS = SceneEntityCfg("robot")
WHEELS.joint_ids = [3, 7, 11, 15]


class NominalTest(unittest.TestCase):
    def test_default_stance_geometry(self):
        # Symmetric left/right, front/rear axles at the same height (README stance).
        self.assertAlmostEqual(NOM[0, 1].item(), -NOM[1, 1].item(), places=5)
        self.assertAlmostEqual(NOM[0, 0].item(), NOM[1, 0].item(), places=5)
        self.assertGreater(NOM[0, 0].item(), 0.0)
        self.assertLess(NOM[2, 0].item(), 0.0)
        self.assertAlmostEqual(NOM[0, 2].item(), NOM[2, 2].item(), places=3)


class UtilityTest(unittest.TestCase):
    def test_ellipse(self):
        pos = NOM.clone().unsqueeze(0)
        u = skr.leg_utility(pos, NOM, 0.2, 0.1)
        self.assertTrue(torch.allclose(u, torch.ones(1, 4)))
        pos[0, 0, 0] -= 0.1  # half the along-axis reach
        pos[0, 1, 1] += 0.1  # full lateral reach
        u = skr.leg_utility(pos, NOM, 0.2, 0.1)
        self.assertAlmostEqual(u[0, 0].item(), 0.5, places=5)
        self.assertAlmostEqual(u[0, 1].item(), 0.0, places=5)

    def test_swing_reward_sign(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        # Leg 0 swept 0.2 m back (u = 0) and airborne: paid +1.
        d.site_pos_w[0, 0, 0] -= 0.2
        env.scene["wheels"].data.current_air_time[0, 0] = 0.05
        r = skr.leg_utility_swing(env, "wheels", ASSET, 0.2, 0.1, 0.25)
        self.assertAlmostEqual(r.item(), 0.25, places=5)  # mean over 4 legs
        # Same leg airborne at full utility: needless step, -1.
        d.site_pos_w[0, 0, 0] += 0.2
        r = skr.leg_utility_swing(env, "wheels", ASSET, 0.2, 0.1, 0.25)
        self.assertAlmostEqual(r.item(), -0.25, places=5)
        # Grounded and dragged past reach (u = -0.5): penalised.
        env.scene["wheels"].data.current_air_time[0, 0] = 0.0
        d.site_pos_w[0, 0, 0] -= 0.3
        r = skr.leg_utility_swing(env, "wheels", ASSET, 0.2, 0.1, 0.25)
        self.assertAlmostEqual(r.item(), -0.125, places=5)

    def test_diagonal_stroke(self):
        env = make_env(n=1)
        air = env.scene["wheels"].data.current_air_time
        air[0, 0] = air[0, 3] = 0.1  # FL + RR
        env.cmd[0, 0] = 2.0  # rolling speed: off
        self.assertEqual(skr.diagonal_stroke(env, "wheels", "twist").item(), 0.0)
        env.cmd[0, 0] = 4.0
        self.assertEqual(skr.diagonal_stroke(env, "wheels", "twist").item(), 1.0)
        air[0, 1] = 0.1  # three legs up: not a trot
        self.assertEqual(skr.diagonal_stroke(env, "wheels", "twist").item(), 0.0)

    def test_neighbor_pairs(self):
        env = make_env(n=1)
        air = env.scene["wheels"].data.current_air_time
        air[0, 0] = air[0, 3] = 0.1  # diagonal FL + RR: a trot, allowed
        self.assertEqual(skr.neighbor_swing(env, "wheels").item(), 0.0)
        air[0, 1] = 0.1  # FR joins: FL-FR and FR-RR are neighbours
        self.assertEqual(skr.neighbor_swing(env, "wheels").item(), 2.0)


class PushTest(unittest.TestCase):
    def push(self, env):
        return skr.stance_leg_push(env, "wheels", ASSET, WHEELS, "twist", 34.0, 40.0, 2.0, 1.0)

    def test_gated_by_wheel_speed(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.site_lin_vel_w[0, :, 0] = -1.0  # all axles sweep back at 1 m/s
        env.cmd[0, 0] = 4.0
        d.joint_vel[0, WHEELS.joint_ids] = 30.0  # wheels below 34 rad/s: still pushing
        self.assertEqual(self.push(env).item(), 0.0)
        d.joint_vel[0, WHEELS.joint_ids] = 40.0  # at the limit
        self.assertAlmostEqual(self.push(env).item(), 0.5, places=5)
        d.joint_vel[0, WHEELS.joint_ids] = 37.0  # half-way up the ramp
        self.assertAlmostEqual(self.push(env).item(), 0.25, places=5)
        d.joint_vel[0, WHEELS.joint_ids] = 40.0
        env.scene["wheels"].data.current_air_time[0, :2] = 0.1  # only grounded legs count
        self.assertAlmostEqual(self.push(env).item(), 0.25, places=5)
        env.cmd[0, 0] = 0.5  # slow command: off
        self.assertEqual(self.push(env).item(), 0.0)

    def test_rigid_rotation_is_not_a_push(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        w = torch.tensor([0.0, 0.0, 1.0])
        d.root_link_ang_vel_w[0] = w
        d.site_lin_vel_w[0] = torch.cross(w.expand(4, 3), d.site_pos_w[0], dim=-1)
        d.joint_vel[0, WHEELS.joint_ids] = 40.0
        env.cmd[0, 0] = 4.0
        self.assertAlmostEqual(self.push(env).item(), 0.0, places=5)


class SlipAndStabilityTest(unittest.TestCase):
    def test_touchdown_slip(self):
        env = make_env(n=1, dt=0.02)
        d = env.scene["robot"].data
        d.site_lin_vel_w[0, :, 0] = 3.0
        d.joint_vel[0, WHEELS.joint_ids] = 3.0 / 0.086  # rolling: no slip
        sens = env.scene["wheels"]
        sens.first[0, 0] = True
        r = skr.touchdown_slip(env, "wheels", ASSET, WHEELS, 0.086, 3.0)
        self.assertAlmostEqual(r.item(), 0.0, places=4)
        d.joint_vel[0, 3] = 0.0  # FL lands not spinning: 3 m/s slip
        r = skr.touchdown_slip(env, "wheels", ASSET, WHEELS, 0.086, 3.0)
        self.assertAlmostEqual(r.item(), 3.0 / 0.02, places=3)
        sens.first[0, 0] = False  # no landing this step: nothing
        self.assertEqual(skr.touchdown_slip(env, "wheels", ASSET, WHEELS, 0.086, 3.0).item(), 0.0)

    def test_touchdown_slip_ignores_bounces_and_low_speed(self):
        env = make_env(n=1, dt=0.02)
        d = env.scene["robot"].data
        d.site_lin_vel_w[0, :, 0] = 3.0  # wheels not spinning: 3 m/s slip if counted
        sens = env.scene["wheels"]
        sens.first[0, 0] = True
        kw = dict(min_air_s=0.05, command_name="twist", gate_lo=2.0, gate_hi=3.0)
        env.cmd[0, 0] = 4.0
        sens.data.last_air_time[0, 0] = 0.01  # a bounce
        self.assertEqual(skr.touchdown_slip(env, "wheels", ASSET, WHEELS, **kw).item(), 0.0)
        sens.data.last_air_time[0, 0] = 0.2  # a real stride
        self.assertAlmostEqual(skr.touchdown_slip(env, "wheels", ASSET, WHEELS, **kw).item(), 3.0 / 0.02, places=2)
        env.cmd[0, 0] = 1.5  # below the speed gate
        self.assertEqual(skr.touchdown_slip(env, "wheels", ASSET, WHEELS, **kw).item(), 0.0)

    def test_stride_air_time(self):
        env = make_env(n=1, dt=0.02)
        sens = env.scene["wheels"]
        sens.first[0, :2] = True
        sens.data.last_air_time[0, 0] = 0.25  # pays 0.15 s
        sens.data.last_air_time[0, 1] = 0.05  # micro-hop: 0
        env.cmd[0, 0] = 4.0
        r = skr.stride_air_time(env, "wheels", "twist", 0.10, 0.30, 3.0, 3.6)
        self.assertAlmostEqual(r.item(), 0.15 / 0.02, places=3)
        sens.data.last_air_time[0, 0] = 2.0  # hanging in the air: capped at 0.30
        self.assertAlmostEqual(skr.stride_air_time(env, "wheels", "twist", 0.10, 0.30, 3.0, 3.6).item(), 0.30 / 0.02, places=3)
        env.cmd[0, 0] = 2.0  # rolling speed: off
        self.assertEqual(skr.stride_air_time(env, "wheels", "twist", 0.10, 0.30, 3.0, 3.6).item(), 0.0)

    def test_cot_skate_lane_is_eased(self):
        env = make_env(n=2)
        d = env.scene["robot"].data
        d.qfrc_actuator[:] = 10.0
        d.joint_vel[:] = 1.0  # 160 W per env
        d.root_link_lin_vel_b[:, 0] = 1.0
        env._xt_speed_twofold = {"cap_x": 1.0}  # main cap low: full CoT price
        env.term.is_skate_env[1] = True
        r = skr.cost_of_transport_phased(env, mass_kg=22.914, caps=(3.0, 3.4, 5.0), dip=0.3)
        self.assertAlmostEqual((r[1] / r[0]).item(), 0.3, places=5)

    def test_cot_phase(self):
        caps = (3.0, 3.4, 5.0)
        self.assertEqual(skr.cot_phase_scale(1.0, caps, 0.3), 1.0)
        self.assertAlmostEqual(skr.cot_phase_scale(3.4, caps, 0.3), 0.3)
        self.assertAlmostEqual(skr.cot_phase_scale(3.2, caps, 0.3), 0.65)
        self.assertAlmostEqual(skr.cot_phase_scale(4.2, caps, 0.3), 0.65)
        self.assertEqual(skr.cot_phase_scale(6.0, caps, 0.3), 1.0)


class FilteredTrackingTest(unittest.TestCase):
    def test_filter_smooths_stroke_oscillation(self):
        env = make_env(n=1)
        env.cmd[0, 0] = 4.0
        d = env.scene["robot"].data
        d.root_link_lin_vel_b = torch.zeros(1, 3)
        # Settle at the commanded speed, then oscillate +-1 m/s around it.
        for i in range(200):
            env.common_step_counter += 1
            d.root_link_lin_vel_b[0, 0] = 4.0 + (1.0 if i % 10 < 5 else -1.0) * (i >= 100)
            r = skr.track_lin_vel_x_filtered(env, "twist")
        inst = math.exp(-((1.0 / 1.6) ** 2))  # instantaneous kernel at 1 m/s error
        self.assertGreater(r.item(), inst + 0.2)

    def test_resets_at_episode_start(self):
        env = make_env(n=1)
        env.cmd[0, 0] = 2.0
        d = env.scene["robot"].data
        d.root_link_lin_vel_b = torch.zeros(1, 3)
        d.root_link_lin_vel_b[0, 0] = 2.0
        for _ in range(50):
            env.common_step_counter += 1
            skr.track_lin_vel_x_filtered(env, "twist")
        env.episode_length_buf[0] = 1
        d.root_link_lin_vel_b[0, 0] = 0.0
        env.common_step_counter += 1
        r = skr.track_lin_vel_x_filtered(env, "twist")
        self.assertAlmostEqual(r.item(), torch.exp(torch.tensor(-(2.0 / 0.8) ** 2)).item(), places=5)


class StanceAndSpeedTest(unittest.TestCase):
    def test_stance_width(self):
        env = make_env(n=1)
        self.assertEqual(skr.stance_width(env, ASSET).item(), 0.0)  # default stance 0.395 m
        d = env.scene["robot"].data
        d.site_pos_w[0, 0, 1] -= 0.075  # front pair narrowed to 0.32 m: still fine
        self.assertEqual(skr.stance_width(env, ASSET).item(), 0.0)
        d.site_pos_w[0, 0, 1] -= 0.07  # front pair 0.25 m: half the band below 0.30
        self.assertAlmostEqual(skr.stance_width(env, ASSET).item(), 0.5, places=2)
        d.site_pos_w[0, 2, 1] -= 0.3  # rear pair 0.095 m: saturates at 1
        self.assertAlmostEqual(skr.stance_width(env, ASSET).item(), 1.5, places=2)

    def test_speed_beyond_rolling(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.root_link_lin_vel_b = torch.zeros(1, 3)
        env.cmd[0, 0] = 3.0  # below the rolling regime: off
        d.root_link_lin_vel_b[0, 0] = 3.0
        self.assertEqual(skr.speed_beyond_rolling(env, "twist").item(), 0.0)
        env.cmd[0, 0] = 5.2
        d.root_link_lin_vel_b[0, 0] = 4.2  # half way from 3.2 to 5.2
        self.assertAlmostEqual(skr.speed_beyond_rolling(env, "twist").item(), 0.5, places=5)
        d.root_link_lin_vel_b[0, 0] = 6.0  # overspeed pays no more than the command
        self.assertAlmostEqual(skr.speed_beyond_rolling(env, "twist").item(), 1.0, places=5)


class LowSpeedPrecisionTest(unittest.TestCase):
    def test_kernel_and_band(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.root_link_lin_vel_b = torch.zeros(1, 3)
        env.cmd[0, 0] = 1.0
        d.root_link_lin_vel_b[0, 0] = 1.0  # exact
        self.assertAlmostEqual(skr.low_speed_precision(env, "twist").item(), 1.0, places=5)
        d.root_link_lin_vel_b[0, 0] = 0.86  # 14 % slow, as measured: much less credit
        self.assertAlmostEqual(skr.low_speed_precision(env, "twist").item(), math.exp(-((0.14 / 0.15) ** 2)), places=4)
        env.cmd[0, 0] = 4.0  # above the band: off
        d.root_link_lin_vel_b[0, 0] = 4.0
        self.assertEqual(skr.low_speed_precision(env, "twist").item(), 0.0)
        env.cmd[0, 0] = 0.0  # standing: off (stand_still terms handle it)
        self.assertEqual(skr.low_speed_precision(env, "twist").item(), 0.0)


class Run8Test(unittest.TestCase):
    def test_low_speed_linear(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        env.cmd[0, 0] = 3.0
        d.root_link_lin_vel_b[0, 0] = 3.0
        self.assertAlmostEqual(skr.low_speed_linear(env, "twist").item(), 1.0, places=5)
        d.root_link_lin_vel_b[0, 0] = 2.31  # run 7 at a 3 m/s command
        a = skr.low_speed_linear(env, "twist").item()
        d.root_link_lin_vel_b[0, 0] = 2.41
        b = skr.low_speed_linear(env, "twist").item()
        self.assertAlmostEqual(a, 0.31, places=4)
        self.assertAlmostEqual(b - a, 0.1, places=4)  # constant credit per 0.1 m/s
        d.root_link_lin_vel_b[0, 0] = 1.5  # beyond the scale: floored at 0
        self.assertEqual(skr.low_speed_linear(env, "twist").item(), 0.0)
        env.cmd[0, 0] = 4.5  # above the band: off
        d.root_link_lin_vel_b[0, 0] = 4.5
        self.assertEqual(skr.low_speed_linear(env, "twist").item(), 0.0)
        env.cmd[0, 0] = 0.0  # standing: off
        self.assertEqual(skr.low_speed_linear(env, "twist").item(), 0.0)

    def test_joint_stop_proximity(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.joint_pos = torch.tensor([[-1.44, -0.90, -0.80]])  # calf: clear, 40 mrad inside, 60 mrad past
        d.joint_pos_limits = torch.tensor([[[-2.80, -0.86]] * 3])
        cfg = SceneEntityCfg("robot")
        cfg.joint_ids = [0, 1, 2]
        r = skr.joint_stop_proximity(env, margin=0.1, asset_cfg=cfg).item()
        self.assertAlmostEqual(r, 0.0 + 0.06 + 0.16, places=5)

    def test_joint_speed_over_no_load(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.joint_vel = torch.zeros(1, 16)
        d.joint_vel[0, 2] = 12.1  # FR calf peak in run 7: 127 % of 9.52
        d.joint_vel[0, 6] = -8.0  # 84 %: below the knee, free
        cfg = SceneEntityCfg("robot")
        cfg.joint_ids = [2, 6]
        r = skr.joint_speed_over_no_load(env, no_load_speed=9.5158, frac=0.9, asset_cfg=cfg).item()
        self.assertAlmostEqual(r, 12.1 / 9.5158 - 0.9, places=4)


class Run9Test(unittest.TestCase):
    def test_linear_tracking_width_grows_with_command(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        env.cmd[0, 0] = 5.0
        d.root_link_lin_vel_b[0, 0] = 4.41  # run 8 at a 5 m/s command
        r = skr.low_speed_linear(env, "twist", scale=1.0, max_cmd=7.5, scale_k=0.3).item()
        self.assertAlmostEqual(r, 1.0 - 0.59 / 1.5, places=4)
        env.cmd[0, 0] = 7.0
        d.root_link_lin_vel_b[0, 0] = 5.0  # 2 m/s short of 7: still a slope (width 2.1)
        self.assertGreater(skr.low_speed_linear(env, "twist", scale=1.0, max_cmd=7.5, scale_k=0.3).item(), 0.0)
        env.cmd[0, 0] = 2.0
        d.root_link_lin_vel_b[0, 0] = 1.83  # low speed: width floored at 1 m/s
        self.assertAlmostEqual(skr.low_speed_linear(env, "twist", scale=1.0, max_cmd=7.5, scale_k=0.3).item(),
                               0.83, places=4)

    def test_thigh_stroke(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.joint_pos = torch.zeros(1, 16)
        d.joint_vel = torch.zeros(1, 16)
        thigh, calf = SceneEntityCfg("robot"), SceneEntityCfg("robot")
        thigh.joint_ids, calf.joint_ids = [1, 5, 9, 13], [2, 6, 10, 14]
        for i in (1, 5, 9, 13):
            d.joint_pos[0, i] = 0.65
        for i in (2, 6, 10, 14):
            d.joint_pos[0, i] = -1.44
        d.joint_vel[0, [3, 7, 11, 15]] = 40.0  # wheels at their limit
        env.cmd[0, 0] = 6.0
        d.joint_vel[0, 1] = 6.0  # FL thigh swinging back at 6 rad/s, the rest still
        lever = skr.THIGH_LEN * math.cos(0.65) + skr.CALF_LEN * math.cos(0.65 - 1.44)
        r = skr.thigh_stroke(env, "wheels", thigh, calf, WHEELS, "twist", v_max=3.0).item()
        self.assertAlmostEqual(r, min(6.0 * lever, 3.0) / 3.0 / 4.0, places=4)
        self.assertAlmostEqual(lever, 0.355, places=2)  # hub moves ~0.35 m per rad of thigh
        d.joint_vel[0, [3, 7, 11, 15]] = 20.0  # wheels slow: sweep could be braking, not paid
        self.assertEqual(skr.thigh_stroke(env, "wheels", thigh, calf, WHEELS, "twist").item(), 0.0)
        d.joint_vel[0, [3, 7, 11, 15]] = 40.0
        env.cmd[0, 0] = 3.0  # below the command ramp: off
        self.assertEqual(skr.thigh_stroke(env, "wheels", thigh, calf, WHEELS, "twist").item(), 0.0)
        env.cmd[0, 0] = 6.0
        d.joint_vel[0, 1] = -6.0  # swinging forward: not a stroke
        self.assertEqual(skr.thigh_stroke(env, "wheels", thigh, calf, WHEELS, "twist").item(), 0.0)


class CoordinatedStrokeTest(unittest.TestCase):
    def test_pays_real_flat_sweep_past_rolling(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        env.cmd[0, 0] = 6.0
        d.root_link_lin_vel_b[0, 0] = 5.0
        f = lambda: skr.coordinated_stroke(env, "wheels", ASSET, "twist", v_max=3.5, sigma_z=0.8).item()
        d.site_lin_vel_w[0, 0, 0] = -2.0  # FL hub sweeping back flat at 2 m/s, all wheels down
        self.assertAlmostEqual(f(), 2.0 / 3.5 / 4.0, places=5)
        air = env.scene["wheels"].data.current_air_time
        air[0, 1:] = 0.1  # only FL grounded: the pay is unchanged, FL still sweeps
        self.assertAlmostEqual(f(), 2.0 / 3.5 / 4.0, places=5)
        d.site_lin_vel_w[0, 0, 2] = 0.8  # same sweep while the hub rises
        self.assertAlmostEqual(f(), 2.0 / 3.5 / 4.0 * math.exp(-1.0), places=5)
        d.site_lin_vel_w[0, 0, 2] = 0.0
        d.site_lin_vel_w[0, 0, 0] = 0.0  # thigh and knee cancel: hub still -> nothing
        self.assertEqual(f(), 0.0)
        d.site_lin_vel_w[0, 0, 0] = -2.0
        d.root_link_lin_vel_b[0, 0] = 2.5  # below rolling speed: could be the wheel braking
        self.assertEqual(f(), 0.0)
        d.root_link_lin_vel_b[0, 0] = 5.0
        air[0, 0] = 0.1  # all airborne: nothing, no crash
        self.assertEqual(f(), 0.0)


class ActionRelaxTest(unittest.TestCase):
    def test_scale(self):
        env = make_env(n=4)
        env.cmd[:, 0] = torch.tensor([2.0, 4.0, 4.75, 6.0])
        r = skr._action_relax(env, "twist", 0.6, (4.0, 5.5))
        self.assertTrue(torch.allclose(r, torch.tensor([1.0, 1.0, 0.7, 0.4]), atol=1e-5))


class StraightLineBiasTest(unittest.TestCase):
    def test_filter_gate_and_reset(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.root_link_ang_vel_b = torch.zeros(1, 3)
        env.cmd[0, 0] = 5.0
        env.episode_length_buf[:] = 1
        self.assertAlmostEqual(skr.straight_line_bias(env, "twist").item(), 1.0, places=5)
        env.episode_length_buf[:] = 100
        d.root_link_ang_vel_b[0, 2] = 0.2  # steady yaw bias: the filter climbs toward it
        first = skr.straight_line_bias(env, "twist").item()
        for _ in range(200):
            last = skr.straight_line_bias(env, "twist").item()
        self.assertGreater(first, 0.95)  # one step barely moves the filter
        self.assertLess(last, 0.05)  # sustained bias costs the whole term
        env.cmd[0, 2] = 0.5  # commanded turn: off
        self.assertEqual(skr.straight_line_bias(env, "twist").item(), 0.0)
        env.cmd[0, 2] = 0.0
        env.cmd[0, 0] = 2.0  # below the ramp: off
        self.assertEqual(skr.straight_line_bias(env, "twist").item(), 0.0)


class HeadingHoldTest(unittest.TestCase):
    def test_uncommanded_drift_charged_commanded_turn_free(self):
        env = make_env(n=2)
        d = env.scene["robot"].data
        env.cmd[:, 0] = 5.0
        env.cmd[1, 2] = 0.5  # env 1 is commanded to turn
        env.episode_length_buf[:] = 1  # episode start: reference = current heading
        self.assertEqual(skr.heading_hold(env, "twist").abs().sum().item(), 0.0)
        env.episode_length_buf[:] = 100
        for k in range(1, 11):  # both robots turn at 0.5 rad/s for 0.2 s
            env.common_step_counter = k
            d.heading_w = torch.full((2,), 0.5 * 0.02 * k)
            r = skr.heading_hold(env, "twist")
        self.assertAlmostEqual(r[0].item(), 0.1, places=5)  # uncommanded: 0.1 rad charged
        self.assertAlmostEqual(r[1].item(), 0.0, places=5)  # commanded: free
        env.common_step_counter = 11
        env.cmd[:, 0] = 2.5  # half way up the speed ramp
        d.heading_w = torch.full((2,), 0.5 * 0.02 * 10)
        self.assertAlmostEqual(skr.heading_hold(env, "twist")[0].item(), 0.05, places=5)
        env.common_step_counter = 12
        env.term.command_counter[:] = 2  # new segment: kept if straight, reset if turning
        r = skr.heading_hold(env, "twist")
        self.assertAlmostEqual(r[0].item(), 0.05, places=5)
        self.assertAlmostEqual(r[1].item(), 0.0, places=5)


class Run6Test(unittest.TestCase):
    def test_agility_scale(self):
        env = make_env(n=1)
        self.assertEqual(skr.agility_scale(env, "twist", 0.8).item(), 1.0)  # straight: no relax
        env.cmd[0, 1] = 0.2  # half of vy_ref 0.4
        self.assertAlmostEqual(skr.agility_scale(env, "twist", 0.8).item(), 0.6, places=5)
        env.cmd[0, 1] = 1.0  # saturates
        self.assertAlmostEqual(skr.agility_scale(env, "twist", 0.8).item(), 0.2, places=5)

    def test_sidestep_not_punished_as_needless(self):
        env = make_env(n=1)
        env.scene["wheels"].data.current_air_time[0, 0] = 0.05  # leg in reach, lifted
        straight = skr.leg_utility_swing(env, "wheels", ASSET, command_name="twist", agility_relax=0.8)
        env.cmd[0, 1] = 0.5  # sideways command
        side = skr.leg_utility_swing(env, "wheels", ASSET, command_name="twist", agility_relax=0.8)
        self.assertAlmostEqual(straight.item(), -0.25, places=5)
        self.assertAlmostEqual(side.item(), -0.05, places=5)  # 80 % relaxed

    def test_cot_by_command(self):
        env = make_env(n=3)
        d = env.scene["robot"].data
        d.qfrc_actuator[:] = 10.0
        d.joint_vel[:] = 1.0
        d.root_link_lin_vel_b[:, 0] = 1.0
        env.cmd[:, 0] = torch.tensor([2.0, 4.0, 5.5])
        r = skr.cost_of_transport_phased(env, mass_kg=22.914, dip=0.3, command_name="twist", cmd_ramp=(3.5, 4.5))
        self.assertAlmostEqual((r[1] / r[0]).item(), 0.65, places=5)  # half way down the ramp
        self.assertAlmostEqual((r[2] / r[0]).item(), 0.3, places=5)  # fully eased


class PositionTest(unittest.TestCase):
    def _step(self, env):
        env.common_step_counter += 1

    def test_error_integrates_and_resets(self):
        env = make_env(n=1, dt=0.1)
        env.cmd[0, 0] = 1.0  # robot stays still: falls behind 0.1 m per step
        for _ in range(10):
            self._step(env)
            skr.position_stall(env, "twist")
        e = env._xt_skate_pos["e"]
        self.assertAlmostEqual(e[0, 0].item(), 1.0, places=5)
        # Cached: a second term in the same step does not integrate again.
        skr.segment_position_goal(env, "twist")
        self.assertAlmostEqual(env._xt_skate_pos["e"][0, 0].item(), 1.0, places=5)
        # A new segment resets it.
        env.term.command_counter[0] += 1
        self._step(env)
        skr.position_stall(env, "twist")
        self.assertAlmostEqual(env._xt_skate_pos["e"][0, 0].item(), 0.1, places=5)

    def test_heading_frame(self):
        env = make_env(n=1, dt=0.1)
        env.scene["robot"].data.heading_w[0] = math.pi / 2
        env.cmd[0, 0] = 1.0  # body-forward is world +y
        env.scene["robot"].data.root_link_lin_vel_w[0, 1] = 1.0
        self._step(env)
        skr.position_stall(env, "twist")
        self.assertLess(env._xt_skate_pos["e"].abs().max().item(), 1e-6)

    def test_stall_and_goal_window(self):
        env = make_env(n=1, dt=0.1)
        env.cmd[0, 0] = 1.0
        for _ in range(4):
            self._step(env)
            r = skr.position_stall(env, "twist")
        self.assertEqual(r.item(), 0.0)  # 0.4 m behind: under 0.5
        for _ in range(2):
            self._step(env)
            r = skr.position_stall(env, "twist")
        self.assertEqual(r.item(), 1.0)  # 0.6 m behind
        self.assertEqual(skr.segment_position_goal(env, "twist").item(), 0.0)  # 7 s left
        env.term.time_left[0] = 1.0
        g = skr.segment_position_goal(env, "twist", t_r=2.0, sigma=1.0)
        self.assertAlmostEqual(g.item(), 0.5 / (1 + 0.6**2), places=4)

    def test_progress_is_potential_difference(self):
        env = make_env(n=1, dt=0.1)
        env.cmd[0, 0] = 1.0
        for _ in range(5):  # stands still: falls behind 0.1 m per step
            self._step(env)
            r = skr.position_progress(env, "twist")
        self.assertAlmostEqual(r.item(), -1.0, places=4)
        env.scene["robot"].data.root_link_lin_vel_w[0, 0] = 2.0  # catches up at 1 m/s net
        self._step(env)
        self.assertAlmostEqual(skr.position_progress(env, "twist").item(), 1.0, places=4)
        env.term.command_counter[0] += 1  # new segment: no spurious reward from the reset
        self._step(env)
        self.assertLess(abs(skr.position_progress(env, "twist").item()), 1.0 + 1e-4)

    def test_error_clip(self):
        env = make_env(n=1, dt=1.0)
        env.cmd[0, 0] = 10.0
        self._step(env)
        skr.position_stall(env, "twist", e_max=5.0)
        self.assertAlmostEqual(torch.norm(env._xt_skate_pos["e"]).item(), 5.0, places=4)


class Run18GaitTest(unittest.TestCase):
    def _env(self, front=(0.20, 0.10), rear=(0.0, 0.10), cmd=7.0):
        env = make_env(n=1)
        d = env.scene["robot"].data
        hip = (0.224, 0.224, -0.224, -0.224)
        for i, x in enumerate((*front, *rear)):
            d.site_pos_w[0, i, 0] = hip[i] + x
        env.scene["wheels"].data.last_air_time[0] = torch.full((4,), 0.1)
        env.scene["wheels"].first[0] = True
        env.cmd[0, 0] = cmd
        return env

    def test_landing_window_charges_only_outside(self):
        r = skr.landing_window(self._env(), "wheels", ASSET, "twist")
        # FL 5 cm too far ahead, FR inside, RL 5 cm short, RR inside; per landing (/dt).
        self.assertAlmostEqual(r.item() * 0.02, 0.05 + 0.05, places=4)

    def test_landing_window_off_when_slow_or_chatter(self):
        self.assertEqual(skr.landing_window(self._env(cmd=4.0), "wheels", ASSET, "twist").item(), 0.0)
        env = self._env()
        env.scene["wheels"].data.last_air_time[0] = torch.full((4,), 0.01)  # chatter, not a landing
        self.assertEqual(skr.landing_window(env, "wheels", ASSET, "twist").item(), 0.0)

    def test_landing_window_ramp(self):
        r = skr.landing_window(self._env(cmd=5.0), "wheels", ASSET, "twist")
        self.assertAlmostEqual(r.item() * 0.02, 0.5 * 0.10, places=4)

    def test_stance_balance(self):
        env = make_env(n=1, dt=0.02)
        env.cmd[0, 0] = 7.0
        env.episode_length_buf[:] = 100
        air = env.scene["wheels"].data.current_air_time
        air[0, 1] = air[0, 2] = 0.1  # FR and RL always in the air: fully lopsided
        for _ in range(600):
            r = skr.stance_balance(env, "wheels", "twist", tau_s=1.0)
        self.assertGreater(r.item(), 1.9)  # both pairs differ by about 1
        env.cmd[0, 2] = 0.5  # a turn may load one side
        self.assertEqual(skr.stance_balance(env, "wheels", "twist", tau_s=1.0).item(), 0.0)

    def test_stance_balance_zero_when_even_and_on_reset(self):
        env = make_env(n=1)
        env.cmd[0, 0] = 7.0
        self.assertEqual(skr.stance_balance(env, "wheels", "twist").item(), 0.0)
        air = env.scene["wheels"].data.current_air_time
        air[0, 1] = 0.1
        env.episode_length_buf[:] = 1  # reset: filter restarts at the current contact state
        skr.stance_balance(env, "wheels", "twist")
        self.assertEqual(env._xt_stance_duty[0, 1].item(), 0.0)
        self.assertEqual(env._xt_stance_duty[0, 0].item(), 1.0)

    def _leash_env(self, v, shown, target):
        env = make_env(n=1)
        env.cmd[0, 0] = shown
        env.term.target = torch.tensor([[target, 0.0, 0.0]])
        env.scene["robot"].data.root_link_lin_vel_b[0, 0] = v
        return env

    def test_target_reference_only_when_fast_and_held(self):
        ramp = (4.5, 5.5)
        ref = skr._speed_reference(self._leash_env(6.0, 7.0, 7.2), "twist", ramp, ASSET)
        self.assertAlmostEqual(ref[0, 0].item(), 7.2, places=5)  # fast and leashed: real target
        ref = skr._speed_reference(self._leash_env(2.0, 3.0, 7.2), "twist", ramp, ASSET)
        self.assertAlmostEqual(ref[0, 0].item(), 3.0, places=5)  # launch: shown command
        ref = skr._speed_reference(self._leash_env(5.0, 6.0, 7.0), "twist", ramp, ASSET)
        self.assertAlmostEqual(ref[0, 0].item(), 6.5, places=5)  # half way up the ramp
        ref = skr._speed_reference(self._leash_env(6.0, 6.0, 5.0), "twist", ramp, ASSET)
        self.assertAlmostEqual(ref[0, 0].item(), 6.0, places=5)  # braking: shown command
        ref = skr._speed_reference(self._leash_env(6.0, 7.0, 7.2), "twist", None, ASSET)
        self.assertAlmostEqual(ref[0, 0].item(), 7.0, places=5)  # off: shown command

    def test_speed_terms_regain_slope_under_the_leash(self):
        ramp = (4.5, 5.5)
        def lin(v, tr):
            return skr.low_speed_linear(self._leash_env(v, min(7.2, v + 1.0), 7.2), "twist", scale=1.0, max_cmd=7.5,
                                        scale_k=0.3, target_ramp=tr).item()
        def sbr(v, tr):
            return skr.speed_beyond_rolling(self._leash_env(v, min(7.2, v + 1.0), 7.2), "twist", target_ramp=tr).item()
        self.assertGreater(lin(6.0, ramp) - lin(5.6, ramp), 3 * (lin(6.0, None) - lin(5.6, None)))
        self.assertGreater(sbr(6.0, ramp) - sbr(5.6, ramp), sbr(6.0, None) - sbr(5.6, None))


class Run22Test(unittest.TestCase):
    def test_straight_reward_needs_commanded_speed(self):
        env = make_env(n=1)
        env.episode_length_buf[:] = 100
        env.cmd[0, 0] = 2.0
        d = env.scene["robot"].data
        d.root_link_ang_vel_b = torch.zeros(1, 3)
        d.root_link_lin_vel_b[0, 0] = 0.0
        slow = skr.straight_line_bias(env, "twist", ramp=(0.3, 0.6), speed_gate_ratio=0.85).item()
        d.root_link_lin_vel_b[0, 0] = 2.0
        full = skr.straight_line_bias(env, "twist", ramp=(0.3, 0.6), speed_gate_ratio=0.85).item()
        self.assertEqual(slow, 0.0)
        self.assertAlmostEqual(full, 1.0, places=5)
        d.root_link_lin_vel_b[0, 0] = 0.0
        self.assertAlmostEqual(skr.straight_line_bias(env, "twist", ramp=(0.3, 0.6)).item(), 1.0, places=5)


class Run20Test(unittest.TestCase):
    def _env(self, v, shown, target):
        env = make_env(n=1)
        env.cmd[0, 0] = shown
        env.term.target = torch.tensor([[target, 0.0, 0.0]])
        env.scene["robot"].data.root_link_lin_vel_b[0, 0] = v
        return env

    def test_speed_reference(self):
        ramp = (4.5, 5.5)
        self.assertAlmostEqual(skr._speed_reference(self._env(6.0, 7.0, 7.2), "twist", ramp, ASSET)[0, 0].item(), 7.2, places=5)
        self.assertAlmostEqual(skr._speed_reference(self._env(2.0, 3.0, 7.2), "twist", ramp, ASSET)[0, 0].item(), 3.0, places=5)
        self.assertAlmostEqual(skr._speed_reference(self._env(6.0, 6.0, 5.0), "twist", ramp, ASSET)[0, 0].item(), 6.0, places=5)
        self.assertAlmostEqual(skr._speed_reference(self._env(6.0, 7.0, 7.2), "twist", None, ASSET)[0, 0].item(), 7.0, places=5)

    def test_stopping_speed_only_at_zero_command(self):
        env = make_env(n=1)
        env.scene["robot"].data.root_link_lin_vel_b[0, 0] = 5.0
        self.assertAlmostEqual(skr.stopping_speed(env, "twist").item(), 5.0, places=5)
        env.cmd[0, 0] = 3.0
        self.assertEqual(skr.stopping_speed(env, "twist").item(), 0.0)

    def test_heading_reference_survives_straight_segments(self):
        env = make_env(n=1)
        env.episode_length_buf[:] = 100
        d = env.scene["robot"].data
        skr._heading_ref(env, "twist", ASSET)
        env.common_step_counter = 1
        d.heading_w[:] = 0.2
        env.term.command_counter[:] += 1  # new straight segment: reference kept
        self.assertAlmostEqual(skr._heading_ref(env, "twist", ASSET).item(), 0.0, places=5)
        env.common_step_counter = 2
        env.cmd[0, 2] = 0.5  # a commanded turn starts
        env.term.command_counter[:] += 1
        self.assertAlmostEqual(skr._heading_ref(env, "twist", ASSET).item(), 0.2, places=5)

    def test_rolling_drag(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.disturbances import rolling_drag_force as drag

        f = drag(torch.tensor([[100.0, 0.0]]), torch.tensor([[[3.0, 0.0], [3.0, 0.0]]]), torch.tensor([0.1]))
        self.assertAlmostEqual(f[0, 0, 0].item(), -10.0, places=4)  # opposes motion
        self.assertAlmostEqual(f[0, 1, 0].item(), 0.0, places=4)  # wheel off the ground
        f = drag(torch.tensor([[100.0]]), torch.tensor([[[0.01, 0.0]]]), torch.tensor([0.1]))
        self.assertAlmostEqual(f[0, 0, 0].item(), 0.0, places=4)  # standing still


if __name__ == "__main__":
    unittest.main()
