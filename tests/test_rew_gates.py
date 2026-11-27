"""RR 0.4 gates on hand-built state sequences (no simulator): G_gait, leg_need, hip_need, K_i, edge strikes,
kerb_lift edges, diagonal lift-offs. Run: OMP_NUM_THREADS=1 python -m pytest tests/test_rew_gates.py -q"""

import math
import unittest

import torch

from _rew_fake import FakeEnv, patched_cg_state
from xterra_loco.mjlab.tasks.velocity.mdp import gates as G
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

FL, FR, RL, RR = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
NONE, D1, D2, ALL = (0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 1, 1)
FRONT, REAR = (1, 1, 0, 0), (0, 0, 1, 1)


def run(env, seq, key="g_gait"):
    """Step the fake env through airborne sets; return the gate value at each step."""
    out = []
    for m in seq:
        env.step()
        env.set_air(m)
        out.append(G.gates(env)[key].clone())
    return torch.stack(out)


class GaitGate(unittest.TestCase):
    def setUp(self):
        self.p = patched_cg_state()
        self.p.__enter__()

    def tearDown(self):
        self.p.__exit__(None, None, None)

    def test_pure_step(self):
        bits = torch.tensor([0, 9, 6, 1, 3, 7, 15])
        g, t_out, allowed = G.gait_gate_step(bits, torch.zeros(7), 0.02, 0.06)
        self.assertEqual(g.tolist(), [1, 1, 1, 1, 0, 0, 0])
        self.assertEqual(allowed.tolist(), [True, True, True, False, False, False, False])

    def test_grounded_trot_keeps_gate(self):
        env = FakeEnv(cmd=(4.0, 0, 0))
        seq = ([NONE] * 3 + [FL] + [D1] * 8 + [NONE] * 2 + [D2] * 9 + [NONE]) * 3
        self.assertTrue(bool((run(env, seq) == 1).all()))

    def test_single_leg_step_after_grace(self):
        env = FakeEnv(cmd=(1.0, 0, 0))
        g = run(env, [NONE] + [FL] * 6)[:, 0].tolist()
        self.assertEqual(g, [1, 1, 1, 1, 0, 0, 0])     # 0.06 s of grace = 3 steps

    def test_three_and_four_and_pairs_no_grace(self):
        for m in (ALL, (1, 1, 1, 0), FRONT, REAR, (1, 0, 1, 0)):
            env = FakeEnv(cmd=(1.0, 0, 0))
            self.assertEqual(run(env, [NONE, m])[:, 0].tolist(), [1, 0], m)

    def test_bound_through_short_sets_is_caught(self):
        env = FakeEnv(cmd=(5.0, 0, 0))
        g = run(env, [NONE, FL, FRONT, (1, 1, 1, 0), ALL, REAR, RL, NONE])[:, 0].tolist()
        self.assertEqual(g, [1, 1, 0, 0, 0, 0, 0, 1])
        # single wheels hopping from one to another: t_out keeps counting from the last allowed set
        env = FakeEnv(cmd=(5.0, 0, 0))
        g = run(env, [NONE, FL, FL, FR, FR, FR])[:, 0].tolist()
        self.assertEqual(g, [1, 1, 1, 1, 0, 0])

    def test_flying_trot_is_gated(self):
        env = FakeEnv(cmd=(6.0, 0, 0))
        seq = ([D1] * 5 + [ALL] * 2 + [D2] * 5 + [ALL] * 3) * 2   # 0.04-0.06 s of four-wheel flight
        g = run(env, seq)[:, 0]
        flight = torch.tensor([m == ALL for m in seq])
        self.assertTrue(bool((g[flight] == 0).all()))
        self.assertTrue(bool((g[~flight] == 1).all()))

    def test_kerb_exception_single_struck_wheel(self):
        env = FakeEnv(cmd=(2.0, 0, 0), tile="kerbs")
        env.step()
        env.set_air(NONE)
        e = env.scene["wheels_edge_contact"].data
        e.found[:, 0] = 1
        e.force[:, 0, 0] = 80.0
        e.normal[:, 0] = torch.tensor([-0.8, 0.0, 0.6])
        g0 = G.gates(env)
        self.assertEqual(g0["K"][0].tolist(), [0.0, 1.0, 1.0, 1.0])
        self.assertTrue(bool(g0["strike_new"][0, 0]))
        e.found[:, 0] = 0
        out = run(env, [FL] * 18)
        self.assertTrue(bool((out[:17] == 1).all()))    # 0.3 s window (allowed), then the 0.06 s grace
        self.assertEqual(out[-1, 0].item(), 0.0)         # window and grace over: gated
        # same lift on a flat tile: no strike, plain single-wheel grace
        env = FakeEnv(cmd=(2.0, 0, 0), tile="flat")
        env.step()
        e = env.scene["wheels_edge_contact"].data
        e.found[:, 0] = 1
        e.force[:, 0, 0] = 80.0
        e.normal[:, 0] = torch.tensor([-0.8, 0.0, 0.6])
        self.assertEqual(G.gates(env)["K"][0].tolist(), [1.0] * 4)


class LegHipNeed(unittest.TestCase):
    P = None

    def setUp(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import reward_weights as RW

        self.p = RW.GATE
        self.v = C.V_ROLL

    def test_leg_need_parts(self):
        cmd = torch.tensor([[0.0, 0, 0], [self.v + 0.4, 0, 0], [self.v + 0.4, 0, 0], [0, 0.15, 0], [0, 0, 1.2],
                            [0, 0, 1.0], [0.5, 0, 0], [0.5, 0, 0], [0.5, 0, 0]])
        vx = torch.tensor([0.0, self.v, 0.0, 0, 0, 0, 0, 0, 0])
        kerb = torch.tensor([True, False, False, False, False, False, True, True, False])
        ts = torch.tensor([0.0, 0, 0, 0, 0, 0, 0.5, 2.5, 0.0])
        ln = G.leg_need_value(cmd, vx, kerb, ts, self.v, self.p)
        self.assertEqual([round(x, 4) for x in ln.tolist()], [0.0, 1.0, 0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 0.0])
        # zero command next to a kerb: 0 (v2.3), and diagonal_gait's pi = 0 without NaN
        self.assertEqual(ln[0].item(), 0.0)
        pi = R.diagonal_pi(torch.zeros(1, 2), torch.zeros(1, 3), torch.zeros(1))
        self.assertEqual(pi.tolist(), [0.0])

    def test_hip_need(self):
        cmd = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.025, 0.0], [1.0, 0.0, 0.1], [1.0, 0, 0], [1.0, 0, 0]])
        push = torch.tensor([False, False, False, True, False])
        z = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4])
        h = G.hip_need_value(cmd, push, z, self.p, turns_free=True)
        self.assertEqual([round(x, 3) for x in h.tolist()], [0.0, 0.5, 1.0, 1.0, 0.4])
        self.assertEqual(G.hip_need_value(cmd, push, z, self.p, turns_free=False)[2].item(), 0.0)

    def test_stall_and_kerb_rule_on_env(self):
        with patched_cg_state():
            env = FakeEnv(cmd=(1.0, 0, 0), tile="kerbs")
            env.scene["foot_terrain_patch"].data.heights[:, 0, :3] = 0.086 - 0.10   # a 10 cm step under FL
            vals = []
            for _ in range(130):                     # stalled: no progress for 2.6 s
                env.step()
                vals.append(G.gates(env)["leg_need"].item())
            self.assertEqual(vals[0], 1.0)
            self.assertEqual(vals[99], 1.0)          # t_stall 2.0 s
            self.assertEqual(vals[-1], 0.0)          # past 2 s: legs locked again
            env.state["v_yaw"][:, 0] = 1.0           # progress resets the stall timer
            env.step()
            self.assertEqual(G.gates(env)["leg_need"].item(), 1.0)
            env.cmd[:] = 0.0                         # zero command next to the kerb
            env.step()
            g = G.gates(env)
            self.assertEqual(g["leg_need"].item(), 0.0)


class StrikesAndKerbLift(unittest.TestCase):
    def setUp(self):
        self.p = patched_cg_state()
        self.p.__enter__()

    def tearDown(self):
        self.p.__exit__(None, None, None)

    def _strike(self, env, on=True):
        e = env.scene["wheels_edge_contact"].data
        e.found[:, 0] = 1.0 if on else 0.0
        e.force[:, 0, 0] = 80.0
        e.normal[:, 0] = torch.tensor([-0.8, 0.0, 0.6])

    def _lift(self, env, dz):
        env.robot.site_pos_w[:, 0, 2] = 0.086 + dz

    def _drive(self, env, metres):
        env.robot.site_pos_w[:, 0, 0] += metres
        env.robot.root_link_pos_w[:, 0] += metres

    def test_single_wheel_kerb_lift_pays_once_past_the_edge(self):
        env = FakeEnv(cmd=(1.5, 0, 0), tile="kerbs")
        env.step()
        self._strike(env)
        self.assertEqual(R.kerb_lift(env).item(), 0.0)
        self._strike(env, False)
        paid = []
        for k in range(10):                           # FL alone lifts 12 cm inside the window (D18)
            env.step()
            env.set_air(FL)
            self._lift(env, 0.012 * (k + 1))
            paid.append(R.kerb_lift(env).item())
        self.assertEqual(sum(paid), 0.0)              # not past the edge yet
        env.step()
        env.set_air(NONE)
        self._drive(env, 0.10)                        # wheel lands beyond the edge
        pay = R.kerb_lift(env).item() * env.step_dt
        self.assertAlmostEqual(pay, 1.0, places=4)    # kappa_front x clamp(0.12 / 0.12) once
        # struck-leg exemption during the window: knee_height / placement terms see K = 0 on FL
        # second strike on a NEW edge later pays again; hitting the same edge again before passing does not
        env.step()
        self.assertEqual(R.kerb_lift(env).item(), 0.0)

    def test_hit_lift_drop_hit_pays_nothing_more(self):
        env = FakeEnv(cmd=(1.5, 0, 0), tile="kerbs")
        total = 0.0
        for rep in range(3):                          # hit, lift, drop back, hit again: never past
            for k in range(16):
                env.step()
                self._strike(env, k == 0)
                env.set_air(FL if 0 < k < 10 else NONE)
                self._lift(env, 0.1 if 0 < k < 10 else 0.0)
                total += R.kerb_lift(env).item() * env.step_dt
        self.assertEqual(total, 0.0)
        env.step()
        self._drive(env, 0.2)
        self.assertAlmostEqual(R.kerb_lift(env).item() * env.step_dt, 0.1 / 0.12, places=4)  # paid once

    def test_rough_tile_strikes_pay_nothing(self):
        env = FakeEnv(cmd=(1.5, 0, 0), tile="random_rough")
        total = 0.0
        for k in range(12):
            env.step()
            self._strike(env, k == 0)
            env.set_air(D1 if 0 < k < 8 else NONE)
            self._lift(env, 0.12 if 0 < k < 8 else 0.0)
            total += R.kerb_lift(env).item()
        self._drive(env, 0.3)
        env.step()
        total += R.kerb_lift(env).item()
        self.assertEqual(total, 0.0)

    def test_struck_leg_exemption(self):
        env = FakeEnv(cmd=(1.5, 0, 0), tile="kerbs")
        env.step()
        self._strike(env)
        env.state["knee_h"][:, 0] = 0.15              # FL knee folded low for the lift
        env.state["knee_dz"][:, 0] = 0.05             # FL thigh above parallel
        env.state["k_b"][:, 0, 0] = 0.20              # FL knee ahead of the trunk edge
        env.state["c_w"][:, 0, 0] = 0.10              # FL wheel tucked under the trunk
        self.assertEqual(G.gates(env)["K"][0, 0].item(), 0.0)
        for name in ("knee_height", "front_knee_limit", "front_thigh_above_parallel", "wheel_placement"):
            self.assertEqual(getattr(R, name)(env).item(), 0.0, name)
        for _ in range(15):                           # 0.3 s later the leg is charged again
            env.step()
            self._strike(env, False)
            G.gates(env)                              # the gates run every step (state machines)
        for name in ("knee_height", "front_knee_limit", "front_thigh_above_parallel", "wheel_placement"):
            self.assertGreater(getattr(R, name)(env).item(), 0.0, name)


class DiagonalLiftoffs(unittest.TestCase):
    def setUp(self):
        self.p = patched_cg_state()
        self.p.__enter__()

    def tearDown(self):
        self.p.__exit__(None, None, None)

    def _trot(self, env, seq, v=None):
        pays, reps = [], []
        for m in seq:
            env.step()
            env.set_air(m)
            if v is not None:
                env.state["v_yaw"][:, 0] = v
            pays.append(R.diagonal_gait(env).item() * env.step_dt)
            reps.append(G.gates(env)["repeat"].item())
        return pays, reps

    def test_alternating_trot_pays_capped_by_cadence(self):
        env = FakeEnv(cmd=(0.0, 0.3, 0.0))            # sideways: leg_need 1
        env.state["v_yaw"][:, 1] = 0.3                # full progress
        cyc = [D1] * 5 + [NONE] * 5 + [D2] * 5 + [NONE] * 5   # a lift-off every 0.2 s
        pays, reps = self._trot(env, cyc * 4)
        n = sum(1 for p in pays if p > 0)
        self.assertEqual(n, 7)                        # first lift-off has no predecessor
        self.assertAlmostEqual(max(pays), 0.2 / 0.35, places=4)   # D15 cadence cap
        self.assertEqual(sum(reps), 0.0)

    def test_limping_on_one_diagonal_charged(self):
        env = FakeEnv(cmd=(0.0, 0.3, 0.0))
        env.state["v_yaw"][:, 1] = 0.3
        pays, reps = self._trot(env, ([D1] * 5 + [NONE] * 10) * 4)
        self.assertEqual(sum(pays), 0.0)
        self.assertEqual(sum(reps), 3.0)

    def test_desync_partner_is_not_a_liftoff(self):
        env = FakeEnv(cmd=(0.0, 0.3, 0.0))
        env.state["v_yaw"][:, 1] = 0.3
        seq = [NONE, FL, FL, FL, FL, D1, D1, NONE, D2, D2]   # RR joins FL 0.08 s late: not a lift-off
        which = []
        for m in seq:
            env.step()
            env.set_air(m)
            which.append(G.gates(env)["liftoff"].item())
        self.assertEqual(which, [-1, -1, -1, -1, -1, -1, -1, -1, 1, -1])


if __name__ == "__main__":
    unittest.main()
