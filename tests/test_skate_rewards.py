"""CPU tests for the gait task reward terms (no simulator).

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


class Run20Test(unittest.TestCase):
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


class StraightYawRateTest(unittest.TestCase):
    """PB 6.5 item 3: tight, filtered, only on straight commands, only at commanded speed."""

    def _env(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.root_link_ang_vel_b = torch.zeros(1, 3)
        env.cmd[0, 0] = 2.0
        d.root_link_lin_vel_b[0, 0] = 2.0
        return env, d

    def test_bias_costs_the_term(self):
        env, d = self._env()
        env.episode_length_buf[:] = 1
        self.assertAlmostEqual(skr.straight_yaw_rate(env, "twist").item(), 1.0, places=5)
        env.episode_length_buf[:] = 100
        d.root_link_ang_vel_b[0, 2] = 0.04  # the measured payload bias (PB 6.1)
        first = skr.straight_yaw_rate(env, "twist").item()
        for _ in range(300):  # 6 s, several filter time constants
            last = skr.straight_yaw_rate(env, "twist").item()
        self.assertGreater(first, 0.99)  # one step barely moves the 1 s filter
        self.assertAlmostEqual(last, math.exp(-(0.04 / 0.05) ** 2), places=2)

    def test_gates(self):
        env, d = self._env()
        d.root_link_lin_vel_b[0, 0] = 0.0  # slowing down cannot earn it (rule 5)
        self.assertEqual(skr.straight_yaw_rate(env, "twist").item(), 0.0)
        d.root_link_lin_vel_b[0, 0] = 2.0
        env.cmd[0, 2] = 0.5  # a commanded turn: off
        self.assertEqual(skr.straight_yaw_rate(env, "twist").item(), 0.0)
        env.cmd[0, 2] = 0.0
        env.cmd[0, 0] = 0.2  # below the 0.3 m/s ramp: off
        self.assertEqual(skr.straight_yaw_rate(env, "twist").item(), 0.0)

    def test_follows_the_heading_hold_correction(self):
        """Turning at the shown correction is not an error; the driver's zero yaw decides 'straight'."""
        env, d = self._env()
        shown = env.cmd.clone()
        shown[0, 2] = 0.1  # heading hold asks for +0.1 rad/s
        env.term.driver_command = env.cmd  # driver: straight
        env.command_manager.get_command = lambda name: shown
        d.root_link_ang_vel_b[0, 2] = 0.1
        env.episode_length_buf[:] = 1
        self.assertAlmostEqual(skr.straight_yaw_rate(env, "twist").item(), 1.0, places=5)


class HeadingReferenceTest(unittest.TestCase):
    def test_reference_integrates_driver_not_correction(self):
        env = make_env(n=1)
        shown = env.cmd.clone()
        shown[0, 2] = 0.3  # heading-hold correction only
        env.term.driver_command = env.cmd
        env.command_manager.get_command = lambda name: shown
        env.episode_length_buf[:] = 1
        skr._heading_ref(env, "twist", ASSET)
        env.episode_length_buf[:] = 100
        for k in range(1, 51):
            env.common_step_counter = k
            ref = skr._heading_ref(env, "twist", ASSET)
        self.assertAlmostEqual(ref.item(), 0.0, places=6)  # a correction is not a commanded turn
        env.cmd[0, 2] = 0.5  # the driver turns: the reference follows
        env.common_step_counter = 51
        self.assertAlmostEqual(skr._heading_ref(env, "twist", ASSET).item(), 0.5 * 0.02, places=6)


class WheelNominalTest(unittest.TestCase):
    """Yang et al. arXiv 2601.10723 eq. 3, as a reward prior on the wheel targets."""

    def _env(self, vx, wz, targets, vy=0.0):
        env = make_env(n=1)
        env.cmd[0] = torch.tensor([vx, vy, wz])
        actions = torch.zeros(1, 16)
        actions[0, [3, 7, 11, 15]] = torch.tensor(targets) / 5.0
        env.action_manager = SimpleNamespace(
            action=actions, active_terms=[f"{k}_{l}" for l in ("FL", "FR", "RL", "RR") for k in ("Pos", "Vel")],
            action_term_dim=[3, 1] * 4,
        )
        return env

    def _r(self, env, **kw):
        return skr.wheel_nominal_velocity(env, "twist", "wheels", ASSET, ("Vel_FL", "Vel_FR", "Vel_RL", "Vel_RR"),
                                          5.0, **kw).item()

    def test_differential_drive(self):
        y = NOM[:, 1]
        vx, wz = 2.0, 1.0
        nom = ((vx - y * wz) / 0.086).tolist()
        self.assertLess(nom[0], nom[1])  # turning left: left wheels slower
        self.assertAlmostEqual(self._r(self._env(vx, wz, nom)), 1.0, places=5)
        equal = [vx / 0.086] * 4  # ignoring the turn costs reward
        self.assertLess(self._r(self._env(vx, wz, equal)), 0.9)

    def test_straight_equal_speeds_and_clip(self):
        self.assertAlmostEqual(self._r(self._env(1.0, 0.0, [1.0 / 0.086] * 4)), 1.0, places=5)
        # 3.5 m/s asks 40.7 rad/s: clipped to 40, so a 40 rad/s target is exact; the fade leaves 1/6
        self.assertAlmostEqual(self._r(self._env(3.5, 0.0, [40.0] * 4)), 1.0 / 6.0, places=4)

    def test_fades_past_rolling_and_with_sideways(self):
        self.assertEqual(self._r(self._env(5.0, 0.0, [0.0] * 4)), 0.0)
        self.assertEqual(self._r(self._env(0.5, 0.0, [0.5 / 0.086] * 4, vy=0.5)), 0.0)

    def test_airborne_wheels_ignored(self):
        env = self._env(1.0, 0.0, [1.0 / 0.086, 1.0 / 0.086, 1.0 / 0.086, -40.0])
        env.scene["wheels"].data.current_air_time[0, 3] = 0.1  # RR in the air: its target is free
        self.assertAlmostEqual(self._r(env), 1.0, places=5)


class GaitBalanceTest(unittest.TestCase):
    """gait_v2: all four legs share the work; one pumping leg earns about nothing."""

    def _run(self, pattern, steps=200, cmd=5.0):
        """pattern(k) -> (airborne[4], rearward hub speed[4]); returns the env after ``steps``."""
        env = make_env(n=1)
        env.cmd[0, 0] = cmd
        d = env.scene["robot"].data
        d.root_link_lin_vel_b[0, 0] = cmd
        out = {"bal": [], "coord": [], "diag": []}
        for k in range(steps):
            env.common_step_counter = k + 1
            air, push = pattern(k)
            env.scene["wheels"].data.current_air_time[0] = torch.tensor(air, dtype=torch.float32) * 0.05
            d.site_lin_vel_w[0, :, 0] = -torch.tensor(push, dtype=torch.float32)
            out["bal"].append(skr.gait_lr_balance_penalty(env, "wheels", ASSET, "twist").item())
            out["coord"].append(skr.coordinated_stroke(env, "wheels", ASSET, "twist", cmd_ramp=(2.4, 3.2),
                                                       body_ramp=(2.0, 2.8), balance_tau_s=0.8).item())
            out["diag"].append(skr.diagonal_stroke(env, "wheels", "twist", 2.2, 3.0, max_air_s=0.35).item())
        return {k: sum(v[-100:]) / 100 for k, v in out.items()}

    @staticmethod
    def trot(k):  # 0.32 s stride: FL+RR push while FR+RL fly, then swap
        a = (k // 8) % 2 == 0
        air = [0, 1, 1, 0] if a else [1, 0, 0, 1]
        return air, [0.0 if x else 2.0 for x in air]

    def test_trot_is_balanced_and_paid(self):
        r = self._run(self.trot)
        self.assertLess(r["bal"], 0.15)
        self.assertGreater(r["coord"], 0.2)  # mean push 2/3.5 on half the legs, x balance ~1
        self.assertGreater(r["diag"], 0.9)  # every flight alternates

    def test_one_leg_pumping_is_charged_and_unpaid(self):
        one = self._run(lambda k: ([0, 0, 0, 0], [2.0, 0.0, 0.0, 0.0]))
        trot = self._run(self.trot)
        self.assertGreater(one["bal"], 0.8)
        self.assertLess(one["coord"], 0.02)
        self.assertLess(one["coord"], 0.1 * trot["coord"])

    def test_one_side_lifted_is_charged(self):
        r = self._run(lambda k: ([1, 0, 1, 0], [0.0, 0.0, 0.0, 0.0]))  # left wheels held up
        self.assertGreater(r["bal"], 0.8)

    def test_held_or_repeated_diagonal_pays_nothing(self):
        held = self._run(lambda k: ([1, 0, 0, 1], [0.0] * 4))
        self.assertEqual(held["diag"], 0.0)
        hop = self._run(lambda k: ([1, 0, 0, 1] if (k // 8) % 2 == 0 else [0, 0, 0, 0], [0.0] * 4))
        self.assertEqual(hop["diag"], 0.0)

    def test_turns_are_not_charged(self):
        env = make_env(n=1)
        env.cmd[0] = torch.tensor([2.0, 0.0, 1.0])
        env.scene["wheels"].data.current_air_time[0, 0] = 0.1
        for k in range(50):
            env.common_step_counter = k + 1
            r = skr.gait_lr_balance_penalty(env, "wheels", ASSET, "twist")
        self.assertEqual(r.item(), 0.0)

    def test_moving_scale_leaves_standing_alone(self):
        env = make_env(n=2)
        d = env.scene["robot"].data
        d.joint_pos = torch.full((2, 16), 0.1)
        d.default_joint_pos = torch.zeros(2, 16)
        d.projected_gravity_b = torch.tensor([[0.0, 0.0, -1.0]]).repeat(2, 1)
        env.cmd[0, 0] = 1.0  # env 0 moves, env 1 stands
        legs = SimpleNamespace(name="robot", joint_ids=[i for i in range(16) if i % 4 != 3])
        kw = dict(command_name="twist", asset_cfg=legs, stand_still_scale=15.0, velocity_threshold=0.1,
                  command_threshold=0.1, gate_lo=2.5, gate_hi=3.4, relax=0.8)
        full = skr.joint_pos_penalty_agility(env, **kw)
        quarter = skr.joint_pos_penalty_moving_scaled(env, moving_scale=0.25, **kw)
        self.assertAlmostEqual(quarter[0].item(), 0.25 * full[0].item(), places=6)
        self.assertAlmostEqual(quarter[1].item(), full[1].item(), places=6)
        self.assertAlmostEqual(full[1].item(), 15.0 * full[0].item(), places=4)


class Stage2Test(unittest.TestCase):
    def test_load_balance(self):
        """A side payload loads one side; the term charges it on straight commands only."""
        env = make_env(n=2)
        env.cmd[:, 0] = 2.0
        env.cmd[1, 2] = 1.0  # env 1 is turning
        f = torch.zeros(2, 4, 3)
        f[:, :, 2] = torch.tensor([90.0, 70.0, 90.0, 70.0])  # left 180 N, right 140 N
        env.scene["wheels"].data.force = f
        for k in range(100):
            env.common_step_counter = k + 1
            r = skr.load_lr_balance_penalty(env, "wheels", ASSET, "twist", dead=0.02)
        self.assertAlmostEqual(r[0].item(), 40.0 / 321.0 - 0.02, places=4)
        self.assertEqual(r[1].item(), 0.0)
        f[:, :, 2] = 80.0  # even
        for k in range(100, 400):
            env.common_step_counter = k + 1
            r = skr.load_lr_balance_penalty(env, "wheels", ASSET, "twist", dead=0.02)
        self.assertEqual(r[0].item(), 0.0)

    def test_hip_range(self):
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.joint_pos = torch.zeros(1, 16)
        d.default_joint_pos = torch.zeros(1, 16)
        hips = SimpleNamespace(name="robot", joint_ids=[0, 4, 8, 12])
        d.joint_pos[0, 0] = -0.60  # where the thigh meets the trunk pad
        d.joint_pos[0, 4] = 0.40  # inside the free range
        self.assertAlmostEqual(skr.joint_range_soft(env, 0.45, hips).item(), 0.15, places=5)

    def test_reference_follows_the_held_line(self):
        env = make_env(n=1)
        env.cmd[0, 0] = 3.0
        env.term.hh_yaw0 = torch.tensor([-0.3])  # offset practice: the line is 0.3 rad to the right
        env.term.hh_active = torch.tensor([True])
        env.common_step_counter = 1
        self.assertAlmostEqual(skr._heading_ref(env, "twist", ASSET).item(), -0.3, places=6)
        env.term.hh_active = torch.tensor([False])
        env.common_step_counter = 2
        self.assertAlmostEqual(skr._heading_ref(env, "twist", ASSET).item(), -0.3, places=6)  # carried on


class RestoringYawTest(unittest.TestCase):
    def test_turning_back_is_paid(self):
        """Heading 0.1 rad left of the line: the paid yaw rate is -0.15 rad/s, not 0."""
        env = make_env(n=1)
        d = env.scene["robot"].data
        d.root_link_ang_vel_b = torch.zeros(1, 3)
        env.cmd[0, 0] = 2.0
        d.root_link_lin_vel_b[0, 0] = 2.0
        env.term.hh_true = torch.tensor([0.1])
        env.term.hh_active = torch.tensor([True])
        env.episode_length_buf[:] = 1
        still = skr.straight_yaw_rate(env, "twist", restore_kp=1.5).item()
        d.root_link_ang_vel_b[0, 2] = -0.15
        back = skr.straight_yaw_rate(env, "twist", restore_kp=1.5).item()
        self.assertAlmostEqual(back, 1.0, places=5)
        self.assertLess(still, 0.01)


class BodyContactTest(unittest.TestCase):
    def test_count(self):
        env = make_env(n=2)
        env.scene["body"] = SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[0, 1, 2], [0, 0, 0]])))
        self.assertEqual(skr.body_contact_count(env, "body").tolist(), [2.0, 0.0])


if __name__ == "__main__":
    unittest.main()
