"""Vertical CG (COM-height) bound, stage S4Z (user 2026-11-30): penalty shape, rate term, critic input, warm start
into the wider critic, and the stage's place in the pipeline."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.rl.runner import pad_critic_input  # noqa: E402

S4_WINNER = REPO / "logs/pipeline/S4/selected/model_1500.pt"


class TestBound(unittest.TestCase):
    def v(self, h):
        return float(dt.com_height_bound_value(torch.tensor([h]), 0.25, 0.20, 0.48, 0.53))

    def test_shape(self):
        self.assertEqual(self.v(0.30), 0.0)                    # inside the band
        self.assertEqual(self.v(0.354), 0.0)                   # stance COM (FK)
        self.assertAlmostEqual(self.v(0.225), 0.5, places=5)   # linear in the lower band
        self.assertAlmostEqual(self.v(0.20), 1.0, places=5)    # 1 at the quadratic edge
        self.assertAlmostEqual(self.v(0.15), 2.0, places=5)    # 1 + (0.05 / 0.05)^2
        self.assertAlmostEqual(self.v(0.505), 0.5, places=5)   # mirrored above
        self.assertAlmostEqual(self.v(0.60), 1.0 + (0.07 / 0.05) ** 2, places=5)

    def test_continuous_at_edges(self):
        for e in (0.20, 0.25, 0.48, 0.53):
            self.assertAlmostEqual(self.v(e - 1e-6), self.v(e + 1e-6), places=4)


def _fake_env(h, ep_len):
    n = len(h)
    sub = torch.zeros(n, 2, 3)
    sub[:, 0, 2] = torch.tensor(h)
    robot = SimpleNamespace(data=SimpleNamespace(data=SimpleNamespace(subtree_com=sub)),
                            indexing=SimpleNamespace(root_body_id=0))
    scan = SimpleNamespace(data=SimpleNamespace(hit_pos_w=torch.zeros(n, 5, 3)))
    return SimpleNamespace(scene={"robot": robot, "terrain_scan": scan}, step_dt=0.02,
                           episode_length_buf=torch.tensor(ep_len))


class TestGuard(unittest.TestCase):
    def test_rate_and_fresh_episode(self):
        g = dt.com_height_guard(None, _fake_env([0.35, 0.35], [5, 5]))
        g(_fake_env([0.35, 0.35], [5, 5]), "rate")
        r = g(_fake_env([0.33, 0.30], [6, 1]), "rate")         # robot 1 just reset
        self.assertAlmostEqual(float(r[0]), 0.02 / 0.02, places=4)
        self.assertEqual(float(r[1]), 0.0)

    def test_obs_and_ground_offset(self):
        e = _fake_env([0.45], [3])
        e.scene["terrain_scan"].data.hit_pos_w[..., 2] = 0.10   # standing on a 10 cm box
        self.assertAlmostEqual(float(dt.com_height_obs(e)[0, 0]), 0.35, places=5)


class TestCriticPad(unittest.TestCase):
    def _sd(self, n_in):
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(n_in, 8), torch.nn.ELU(), torch.nn.Linear(8, 1))
        return m, {f"mlp.{k}": v for k, v in m.state_dict().items()}

    def test_pads_and_keeps_value(self):
        old, sd_old = self._sd(5)
        new, sd_new = self._sd(6)
        sd, n = pad_critic_input(sd_old, sd_new)
        self.assertEqual(n, 1)
        new.load_state_dict({k[4:]: v for k, v in sd.items()})
        x = torch.randn(4, 5)
        x6 = torch.cat([x, torch.randn(4, 1)], dim=1)           # any value of the new input
        self.assertTrue(torch.allclose(old(x), new(x6), atol=1e-6))

    def test_other_mismatch_not_padded(self):
        _, a = self._sd(5)
        _, b = self._sd(4)                                       # narrower: never padded
        self.assertEqual(pad_critic_input(a, b)[1], 0)
        _, c = self._sd(6)
        c = {**c, "mlp.2.weight": torch.zeros(1, 9)}             # hidden layer differs too
        self.assertEqual(pad_critic_input(a, c)[1], 0)


class TestStage(unittest.TestCase):
    def test_cg_height_from_s0_in_every_stage(self):
        """Curriculum v2: the vertical CG bound and the COM-height critic input are part of every stage from S0."""
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            cfgs = {s: E.e2e_env_cfg(s) for s in E.STAGES}
        finally:
            E.CONFIG_PATH = old
        P = rp.load_cfg()
        g = P["reward"]["cg_height"]
        self.assertLess(abs(g["w_rate"]), abs(g["w_bound"]))     # user: rate weight below the bound's
        for s, c in cfgs.items():
            self.assertEqual(c.rewards["com_height_bound"].weight, -abs(g["w_bound"]), s)
            self.assertEqual(c.rewards["com_height_rate"].weight, -abs(g["w_rate"]), s)
            self.assertEqual(list(c.observations["critic"].terms)[-1], "com_height", s)   # appended LAST
            self.assertNotIn("com_height", c.observations["actor"].terms)               # privileged only

    def test_no_s4z_stage(self):
        self.assertNotIn("S4Z", [s["name"] for s in rp.load_cfg()["stages"]])


if __name__ == "__main__":
    unittest.main()
