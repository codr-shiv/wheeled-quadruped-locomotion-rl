"""Stage L75 (launch lane, user 2026-12-05): L75.yaml = E75.yaml + the launch block; the command cfg carries it; E75
and every earlier stage build without it. CPU only (configs are built, not stepped)."""
from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
E75 = REPO / "configs/branches/E75.yaml"
L75 = REPO / "configs/branches/L75.yaml"


def build(cfg_path: Path):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
    env = {"XT_E2E_CONFIG": str(cfg_path), "XT_E2E_CAP": "7.5",
           "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json")}
    with mock.patch.dict(os.environ, env):
        importlib.reload(E)
        cfg = E.e2e_env_cfg("S4V", play=False)
    importlib.reload(E)
    return cfg


class TestLaunchStage(unittest.TestCase):
    def test_yaml_is_e75_plus_launch(self):
        a, b = yaml.safe_load(open(E75)), yaml.safe_load(open(L75))
        self.assertEqual({k for k in b if b[k] != a.get(k)}, {"speed6"})
        self.assertEqual(set(b["speed6"]) - set(a["speed6"]), {"launch"})
        for k, v in a["speed6"].items():
            self.assertEqual(b["speed6"][k], v, k)
        self.assertEqual(b["speed6"]["launch"], {"enabled": True, "share": 0.35, "lo": 3.0, "rest_v": 0.5})

    @unittest.skipUnless(os.environ.get("XT_TEST_ENV_CFG", "1") == "1", "env cfg build disabled")
    def test_env_cfg(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import speed6_terms as s6
        l75, e75 = build(L75), build(E75)
        tw, te = l75.commands["twist"], e75.commands["twist"]
        self.assertEqual((tw.launch_share, tw.launch_lo, tw.launch_rest_v), (0.35, 3.0, 0.5))
        self.assertEqual(te.launch_share, 0.0)                     # E75 unchanged
        self.assertIn("launch", l75.curriculum)
        self.assertIs(l75.curriculum["launch"].func, s6.launch_log)
        self.assertNotIn("launch", e75.curriculum)
        self.assertEqual(list(l75.rewards), list(e75.rewards))     # rewards unchanged
        for n in l75.rewards:
            self.assertEqual(l75.rewards[n].weight, e75.rewards[n].weight, n)
        self.assertEqual(list(l75.events), list(e75.events))       # events unchanged


if __name__ == "__main__":
    unittest.main()
