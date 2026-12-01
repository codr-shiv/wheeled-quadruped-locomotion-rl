"""Unit tests for the HIS50 (50-frame / 3000-d actor) ablation."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestHis50PolicyAndRunner(unittest.TestCase):
    def test_policy_dims_and_forward(self):
        sys.path.insert(0, str(REPO))
        import runners.policy as rp

        self.assertEqual(rp.OBS_DIM, 3000)
        self.assertEqual(rp.ONE_STEP_OBS, 60)
        self.assertEqual(rp.HISTORY, 50)
        self.assertEqual(rp.ACTION_DIM, 16)

        actor = rp.DhavActor()
        with torch.inference_mode():
            out = actor(torch.zeros(4, 3000))
        self.assertEqual(tuple(out.shape), (4, 16))
        with self.assertRaises(RuntimeError):
            actor(torch.zeros(1, 360))

    def test_load_policy_3000d_checkpoint_and_torchscript(self):
        sys.path.insert(0, str(REPO))
        import runners.policy as rp

        actor = rp.DhavActor()
        ckpt = {"actor_state_dict": {f"mlp.{k}": v for k, v in actor.mlp.state_dict().items()}}
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_p = td_p / "model_0.pt"
            ts_p = td_p / "final.pt"
            torch.save(ckpt, raw_p)
            torch.jit.script(actor).save(str(ts_p))

            x = torch.randn(3, 3000)
            p_raw = rp.load_policy(raw_p)
            p_ts = rp.load_policy(ts_p)
            with torch.inference_mode():
                torch.testing.assert_close(p_raw(x), actor(x))
                torch.testing.assert_close(p_ts(x), actor(x))

    def test_run_policy_50_frames(self):
        sys.path.insert(0, str(REPO))
        import yaml
        import runners.policy as rp
        from runners.run_policy import PolicyRunner

        dep = yaml.safe_load((REPO / "deploy.yaml").read_text())
        dep["history_size"] = 50
        dep["history_length"] = 49
        actor = rp.DhavActor().eval()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ts_p = td_p / "final.pt"
            dep_p = td_p / "deploy.yaml"
            torch.jit.script(actor).save(str(ts_p))
            dep_p.write_text(yaml.safe_dump(dep, sort_keys=False))

            runner = PolicyRunner(ts_p, dep_p)
            self.assertEqual(runner.history, 50)
            tgt = runner.step(
                cmd=(1.0, 0.0, 0.0),
                gyro=(0.0, 0.0, 0.0),
                gravity=(0.0, 0.0, -1.0),
                q=[0.0] * 16,
                dq=[0.0] * 16,
            )
            self.assertEqual(tgt.shape, (16,))


class TestHis50Symmetry(unittest.TestCase):
    def test_mirror_3000d_involution_and_signs(self):
        sym = _load_module(
            "symmetry_dhav1w",
            REPO / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "mdp" / "symmetry_dhav1w.py",
        )
        x = torch.randn(4, 3000)
        torch.testing.assert_close(sym.mirror_actor_obs(sym.mirror_actor_obs(x)), x)

        # Term-major, 50 frames, oldest first: each term's newest frame is the last slot of its block.
        # command 0:150 (newest 147:150), base_ang_vel 150:300 (newest 297:300), projected_gravity 300:450
        # (newest 447:450), pose_commands 2850:3000 (newest 2997:3000).
        obs = torch.zeros(1, 3000)
        obs[0, 147:150] = torch.tensor([1.0, 0.5, 0.3])      # command -> (vx, -vy, -wz)
        obs[0, 297:300] = torch.tensor([0.2, 0.4, 0.6])      # base_ang_vel -> (-wx, wy, -wz)
        obs[0, 447:450] = torch.tensor([0.1, 0.2, -0.9])     # projected_gravity -> (gx, -gy, gz)
        obs[0, 2997:3000] = torch.tensor([0.3, 0.1, 0.2])    # pose_commands -> (h, p, -r)
        obs[0, 0:3] = torch.tensor([2.0, 0.7, 0.1])          # oldest command frame mirrors the same way
        m = sym.mirror_actor_obs(obs)[0]
        torch.testing.assert_close(m[147:150], torch.tensor([1.0, -0.5, -0.3]))
        torch.testing.assert_close(m[297:300], torch.tensor([-0.2, 0.4, -0.6]))
        torch.testing.assert_close(m[447:450], torch.tensor([0.1, -0.2, -0.9]))
        torch.testing.assert_close(m[2997:3000], torch.tensor([0.3, 0.1, -0.2]))
        torch.testing.assert_close(m[0:3], torch.tensor([2.0, -0.7, -0.1]))

    @unittest.skipIf(importlib.util.find_spec("tensordict") is None, "tensordict not installed")
    def test_data_augmentation_3000d_actor_unchanged_critic(self):
        from tensordict import TensorDict

        sym = _load_module(
            "symmetry_dhav1w",
            REPO / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "mdp" / "symmetry_dhav1w.py",
        )
        obs = TensorDict({"actor": torch.randn(8, 3000), "critic": torch.randn(8, 414)}, batch_size=[8])
        o, a = sym.data_augmentation_func(obs=obs, actions=torch.randn(8, 16))
        self.assertEqual(tuple(o["actor"].shape), (16, 3000))
        self.assertEqual(tuple(o["critic"].shape), (16, 414))
        self.assertEqual(tuple(a.shape), (16, 16))
        torch.testing.assert_close(o["critic"][8:], obs["critic"])
        torch.testing.assert_close(o["actor"][8:], sym.mirror_actor_obs(obs["actor"]))


class TestHis50ExportAndConfig(unittest.TestCase):
    def test_export_final_3000d_roundtrip_and_check(self):
        sys.path.insert(0, str(REPO))
        import runners.policy as rp
        ef = _load_module("export_final", REPO / "scripts" / "export_final.py")

        actor = rp.DhavActor()
        ckpt = {"actor_state_dict": {f"mlp.{k}": v for k, v in actor.mlp.state_dict().items()}}
        net, dims = ef.build_stock_actor(ckpt, "elu")
        self.assertEqual(dims, [3000, 512, 256, 128, 16])

        with tempfile.TemporaryDirectory() as td:
            ts_p = Path(td) / "final.pt"
            torch.jit.script(net).save(str(ts_p))
            self.assertEqual(ef.check(ts_p), 0)

    def test_env_cfgs_history_default_is_50(self):
        src = (REPO / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "config" / "dhav1w" / "env_cfgs.py").read_text()
        tree = ast.parse(src)
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "XT_ACTOR_HISTORY_LEN":
                    found.append(node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None)
        self.assertEqual(found, [50])

    def test_pipeline_yaml_and_runner_consistent(self):
        import yaml

        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp

        cfg = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
        s0 = next(s for s in cfg["stages"] if s["name"] == "S0")
        self.assertIsNone(s0["warm"])
        self.assertFalse(s0["anchor"])

        rp_src = (REPO / "train" / "run_pipeline.py").read_text()
        self.assertIn("MLP 3000 -> 512 -> 256 -> 128 -> 16", rp_src)
        self.assertNotIn("MLP 360 -> 512 -> 256 -> 128 -> 16", rp_src)


if __name__ == "__main__":
    unittest.main()
