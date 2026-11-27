"""Stance CG with a payload child body (RR 4.1 table), total mass, and RR 12.5 "every posture and CG term is
about 0 at the default stance with every payload corner". MuJoCo kinematics of dhav1w.xml with a payload box
added as a child body of ``base`` (as the environment does, CP 6.2).

Run: OMP_NUM_THREADS=1 python -m unittest tests.test_rew_stance"""

import unittest
from types import SimpleNamespace as NS

import torch

from _rew_fake import FakeEnv, mj_model, patched_cg_state, stance, term_values
from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cgs
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as R

POSTURE_AND_CG = R.CAPPED + ("stance_hold", "flat_orientation", "tip_margin_lateral", "tip_margin_longitudinal",
                             "cost_of_transport", "actuator_saturation", "no_command_motion", "wheel_air_dwell",
                             "non_diagonal_gait", "leg_motion_when_rolling", "heading_hold")
CORNERS_PS = [(kg, x, y, dz) for kg in (10.0, 12.0) for x in (-0.07, 0.07) for y in (-0.07, 0.07) for dz in (0.0, 0.14)]
CORNERS_RHO1 = [(12.0, x, y, 0.18) for x in (-0.10, 0.10) for y in (-0.10, 0.10)]


def model_env(payload):
    """A fake env exposing the MuJoCo model the way mjlab does (sim.mj_model, per-world model tensors)."""
    m = mj_model(payload)
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    sim = NS(mj_model=m, model=NS(body_mass=t(m.body_mass), body_pos=t(m.body_pos), body_quat=t(m.body_quat),
                                   body_ipos=t(m.body_ipos)))
    robot = NS(indexing=NS(root_body_id=m.body("base").id))
    return NS(num_envs=2, sim=sim, scene={"robot": robot})


class StanceCg(unittest.TestCase):
    def test_h0_matches_rr_table_and_mujoco(self):
        for payload, rr in ((None, 0.354), ((10.0, 0.0, 0.0, 0.0), 0.398), ((10.0, 0.0, 0.0, 0.14), 0.440),
                            ((12.0, 0.0, 0.0, 0.14), 0.451)):
            env = model_env(payload)
            h0 = cgs.stance_cg_height(env)
            self.assertEqual(tuple(h0.shape), (2,))
            self.assertAlmostEqual(h0[0].item(), stance(payload)["cg_w"][2], delta=1e-4, msg=str(payload))
            self.assertAlmostEqual(h0[0].item(), rr, delta=0.003, msg=str(payload))
            self.assertAlmostEqual(cgs.total_mass(env)[0].item(), stance(payload)["mass"], delta=1e-3)
        self.assertGreater(len(cgs._topology(model_env((10.0, 0, 0, 0)))["extra"]), 0)   # the payload body
        self.assertEqual(len(cgs._topology(model_env(None))["extra"]), 0)

    def test_posture_terms_zero_at_stance_every_payload_corner(self):
        with patched_cg_state():
            for payload in [None] + CORNERS_PS + CORNERS_RHO1:
                env = FakeEnv(B=1, cmd=(0.0, 0.0, 0.0), payload=payload)
                for _ in range(3):
                    env.step()
                    v = term_values(env)
                self.assertEqual(env.state["zone"].item(), 1, payload)
                for name in POSTURE_AND_CG:
                    self.assertAlmostEqual(v[name].item(), 0.0, delta=1e-6, msg=f"{name} {payload}")
                self.assertGreater(v["cg_xy_zone_reward"].item(), 0.5, payload)

    def test_posture_terms_zero_rolling_at_stance(self):
        """Rolling at 2 m/s in the stance pose: no posture / CG penalty either."""
        with patched_cg_state():
            for payload in (None, (12.0, -0.07, 0.07, 0.14)):
                env = FakeEnv(B=1, cmd=(2.0, 0.0, 0.0), payload=payload)
                env.state["v_yaw"][:, 0] = 2.0
                for _ in range(3):
                    env.step()
                    v = term_values(env)
                for name in R.CAPPED + ("flat_orientation", "tip_margin_lateral", "tip_margin_longitudinal"):
                    self.assertAlmostEqual(v[name].item(), 0.0, delta=1e-6, msg=f"{name} {payload}")


if __name__ == "__main__":
    unittest.main()
