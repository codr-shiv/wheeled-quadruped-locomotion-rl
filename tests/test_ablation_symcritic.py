"""Unit tests for the SYMMETRIC-CRITIC (symcritic) ablation."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_HAS_MJLAB = importlib.util.find_spec("mjlab") is not None
_HAS_TENSORDICT = importlib.util.find_spec("tensordict") is not None


def _load_symmetry_module():
    path = REPO / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "mdp" / "symmetry_dhav1w.py"
    spec = importlib.util.spec_from_file_location("symmetry_dhav1w", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestSymmetryDhav1wSymCritic(unittest.TestCase):
    """Verify symmetry_dhav1w.data_augmentation_func handles symmetric critic obs."""

    def test_mirror_actor_obs_and_actions(self):
        sym = _load_symmetry_module()
        obs = torch.randn(4, 360)
        mir = sym.mirror_actor_obs(obs)
        self.assertEqual(tuple(mir.shape), (4, 360))
        # Involution: mirroring twice returns the original tensor.
        self.assertTrue(torch.allclose(sym.mirror_actor_obs(mir), obs))
        act = torch.randn(4, 16)
        self.assertTrue(torch.allclose(sym.mirror_actions(sym.mirror_actions(act)), act))

    @unittest.skipUnless(_HAS_TENSORDICT, "tensordict not installed in this python environment")
    def test_symmetric_critic_is_mirrored(self):
        from tensordict import TensorDict
        sym = _load_symmetry_module()

        obs = TensorDict(
            {"actor": torch.randn(8, 360), "critic": torch.randn(8, 360)},
            batch_size=[8],
        )
        act = torch.randn(8, 16)
        o, a = sym.data_augmentation_func(obs=obs, actions=act)
        self.assertEqual(tuple(o["actor"].shape), (16, 360))
        self.assertEqual(tuple(o["critic"].shape), (16, 360))
        self.assertEqual(tuple(a.shape), (16, 16))
        self.assertTrue(torch.allclose(o["actor"][:8], obs["actor"]))
        self.assertTrue(torch.allclose(o["actor"][8:], sym.mirror_actor_obs(obs["actor"])))
        self.assertTrue(torch.allclose(o["critic"][:8], obs["critic"]))
        self.assertTrue(torch.allclose(o["critic"][8:], sym.mirror_actor_obs(obs["critic"])))
        self.assertTrue(torch.allclose(a[8:], sym.mirror_actions(act)))

    @unittest.skipUnless(_HAS_TENSORDICT, "tensordict not installed in this python environment")
    def test_actor_only_tensordict(self):
        from tensordict import TensorDict
        sym = _load_symmetry_module()

        obs = TensorDict({"actor": torch.randn(4, 360)}, batch_size=[4])
        o, a = sym.data_augmentation_func(obs=obs, actions=torch.randn(4, 16))
        self.assertEqual(tuple(o["actor"].shape), (8, 360))
        self.assertTrue(torch.allclose(o["actor"][4:], sym.mirror_actor_obs(obs["actor"])))
        self.assertEqual(tuple(a.shape), (8, 16))

    @unittest.skipUnless(_HAS_TENSORDICT, "tensordict not installed in this python environment")
    def test_legacy_privileged_critic_fallback(self):
        from tensordict import TensorDict
        sym = _load_symmetry_module()

        obs = TensorDict(
            {"actor": torch.randn(4, 360), "critic": torch.randn(4, 414)},
            batch_size=[4],
        )
        o, _ = sym.data_augmentation_func(obs=obs, actions=torch.randn(4, 16))
        self.assertTrue(torch.allclose(o["critic"][4:], obs["critic"]))


class TestConfigAndPipelineConsistency(unittest.TestCase):
    """Verify configs, submission/agent.yaml, and run_pipeline.py are consistent."""

    def test_submission_agent_yaml_obs_groups(self):
        with open(REPO / "submission" / "agent.yaml") as f:
            agent = yaml.unsafe_load(f)
        self.assertEqual(tuple(agent["obs_groups"]["actor"]), ("actor",))
        self.assertEqual(tuple(agent["obs_groups"]["critic"]), ("actor",))

    def test_pipeline_yaml_and_plan(self):
        text = (REPO / "configs" / "pipeline.yaml").read_text()
        self.assertIn("symcritic", text.lower())
        cfg = yaml.safe_load(text)
        self.assertEqual(
            [s["name"] for s in cfg["stages"]],
            ["S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V"],
        )
        self.assertEqual(cfg["total_iterations"], 32500)

        proc = subprocess.run(
            [sys.executable, "train/run_pipeline.py", "plan"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for st in ("S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V"):
            self.assertIn(f"== {st} ", proc.stdout)

    def test_rl_and_env_cfg_sources(self):
        dhav_dir = REPO / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "config" / "dhav1w"

        rl_src = (dhav_dir / "rl_cfg.py").read_text()
        tree = ast.parse(rl_src)
        self.assertIn('obs_groups={"actor": ("actor",), "critic": ("actor",)}', rl_src)
        self.assertIsNotNone(tree)

        env_src = (dhav_dir / "env_cfgs.py").read_text()
        for priv in ("base_lin_vel", "foot_air_time", "foot_contact", "foot_contact_forces"):
            self.assertNotIn(f'"{priv}"', env_src)
        self.assertIn('cfg.observations["critic"] = copy.deepcopy(cfg.observations["actor"])', env_src)

        p1_src = (dhav_dir / "phase1_env_cfg.py").read_text()
        self.assertNotIn('"foot_terrain_history"', p1_src)
        self.assertNotIn('"base_lin_vel"', p1_src)
        self.assertIn('cfg.observations["critic"] = copy.deepcopy(cfg.observations["actor"])', p1_src)

        e2e_src = (dhav_dir / "e2e_env_cfg.py").read_text()
        self.assertGreaterEqual(
            e2e_src.count('cfg.observations["critic"] = copy.deepcopy(cfg.observations["actor"])'),
            2,
        )


@unittest.skipUnless(_HAS_MJLAB, "mjlab not installed in this python environment")
class TestMjlabRuntimeSymCritic(unittest.TestCase):
    """Runtime checks when mjlab is available."""

    def test_runner_cfg_obs_groups(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_phase1_ppo_runner_cfg

        cfg = dhav1w_phase1_ppo_runner_cfg()
        self.assertEqual(cfg.obs_groups, {"actor": ("actor",), "critic": ("actor",)})

    def test_e2e_stages_have_identical_actor_and_critic(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import (
            EXTRA_STAGES,
            STAGES,
            e2e_env_cfg,
        )

        for st in STAGES + EXTRA_STAGES:
            env_cfg = e2e_env_cfg(st)
            actor = env_cfg.observations["actor"]
            critic = env_cfg.observations["critic"]
            self.assertEqual(list(critic.terms), list(actor.terms), msg=st)
            self.assertEqual(critic.history_length, actor.history_length, msg=st)
            self.assertEqual(critic.enable_corruption, actor.enable_corruption, msg=st)
            for k in actor.terms:
                self.assertEqual(
                    getattr(critic.terms[k].func, "__name__", critic.terms[k].func),
                    getattr(actor.terms[k].func, "__name__", actor.terms[k].func),
                    msg=f"{st}/{k}",
                )


if __name__ == "__main__":
    unittest.main()
