"""Speed branches F / G (docs/handover/e2e_live/SPEED_RESEARCH.md): ACS command clip, config wiring, anchor compatibility."""
from legacy_stages import legacy  # noqa: E402  (S5 / S6 set aside 2026-11-30)
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
S5_WINNER = REPO / "logs/pipeline/S4/selected/model_1500.pt"
# the offline branch configs of the adopted S6 phases (provenance, run_pipeline.adopt; 2026-11-30 16:16)
G_CFG = "logs/pipeline/_superseded_20261130_s5_s6_GI/S6_G/adopted/s6_G_acs.yaml"
I_CFG = "logs/pipeline/_superseded_20261130_s5_s6_GI/S6_I/adopted/s6_I_thigh.yaml"


def _fake_cmd(vx_body, cmd_x, delta, floor):
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import DeployRampVelocityCommand
    n = len(cmd_x)
    o = SimpleNamespace(
        cfg=SimpleNamespace(acs_delta=delta, acs_floor=floor),
        robot=SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=torch.tensor([[v, 0.0, 0.0] for v in vx_body]))),
        vel_command_b=torch.tensor([[c, 0.3, 0.1] for c in cmd_x]),
        vel_command_w=torch.zeros(n, 3))
    DeployRampVelocityCommand._acs_clip(o, torch.arange(n))
    return o


class TestACS(unittest.TestCase):
    def test_clip(self):
        o = _fake_cmd([0.0, 4.0, 5.0, 2.0, 0.0], [5.5, 5.5, 5.5, -1.5, 3.0], 1.0, 3.44)
        got = [round(x, 4) for x in o.vel_command_b[:, 0].tolist()]
        self.assertEqual(got, [4.44, 5.0, 5.5, -1.5, 3.0])           # from rest <= floor + delta; reverse untouched
        self.assertTrue(torch.allclose(o.vel_command_b[:, 1], torch.full((5,), 0.3)))   # lateral untouched
        self.assertEqual(o.vel_command_w[:, 0].tolist(), o.vel_command_b[:, 0].tolist())

    def test_off_by_default(self):
        o = _fake_cmd([0.0], [5.5], 0.0, 3.44)
        self.assertEqual(o.vel_command_b[0, 0].item(), 5.5)


@unittest.skipUnless((REPO / G_CFG).exists(), "S6 G/I archive removed from the speedmax branch: dropped, not on the curriculum path")
class TestBranchConfigs(unittest.TestCase):
    def _s6(self, cfg_name):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / cfg_name
            return E.e2e_env_cfg("S6")
        finally:
            E.CONFIG_PATH = old

    def test_run_config_has_no_acs(self):
        tw = self._s6("configs/pipeline.yaml").commands["twist"]
        self.assertEqual(tw.acs_delta, 0.0)

    def test_g_has_acs_and_f_equals_run(self):
        tw = self._s6(G_CFG).commands["twist"]
        self.assertEqual((tw.acs_delta, round(tw.acs_floor, 2)), (1.0, 3.44))
        self.assertEqual((tw.rel_atcap_envs, tw.atcap_band_frac), (0.2, 0.1))   # at-cap lane already in S6
        # (branch F, anchored to best_s2, was rejected by the user 2026-11-30 13:55: not reproducible)

    def test_cap_55_reaches_s6(self):
        old = os.environ.get("XT_E2E_CAP")
        os.environ["XT_E2E_CAP"] = "5.5"
        try:
            tw = self._s6(G_CFG).commands["twist"]
            self.assertEqual(tw.ranges.lin_vel_x[1], 5.5)
        finally:
            if old is None:
                os.environ.pop("XT_E2E_CAP")
            else:
                os.environ["XT_E2E_CAP"] = old

    def test_launcher_syntax(self):
        subprocess.run(["bash", "-n", str(REPO / "logs/pipeline/_superseded_20261130_s5_s6_GI/S6_G/adopted/launch_speed_branch.sh")], check=True)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless((REPO / G_CFG).exists(), "S6 G/I archive removed from the speedmax branch: dropped, not on the curriculum path")
class TestBranchI(unittest.TestCase):
    def test_thigh_drive_value(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        self.assertAlmostEqual(dt.THIGH_ZERO_SPEED, 24.3, places=3)
        v = dt.thigh_drive_value(torch.tensor([[24.3, -12.15, 0.0, 48.6]]), 0.6)
        self.assertAlmostEqual(float(v), (0.6 + 0.5 + 0.0 + 0.6) / 4, places=5)   # |dq|, capped, mean over thighs

    def test_wiring(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / I_CFG
            c = E.e2e_env_cfg("S6")
            r = c.rewards["thigh_drive"]
            self.assertEqual((r.weight, r.params["cap"], round(r.params["gate_v"], 2)), (3.0, 0.6, 3.44))
            self.assertEqual(c.commands["twist"].acs_delta, 1.0)                     # G's ACS kept
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            self.assertNotIn("thigh_drive", E.e2e_env_cfg("S6").rewards)
        finally:
            E.CONFIG_PATH = old


@unittest.skipUnless((REPO / G_CFG).exists(), "S6 G/I archive removed from the speedmax branch: dropped, not on the curriculum path")
class TestS6FixedMode(unittest.TestCase):
    """The speed branches as pipeline curriculum (configs/pipeline.yaml s6_mode / s6_fixed): each phase must rebuild
    the same S6 environment and anchor as the offline branch it reproduces."""

    def _env_with_phase(self, tag):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old_p, old_e = E.CONFIG_PATH, os.environ.get("XT_E2E_PHASE")
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            if tag:
                os.environ["XT_E2E_PHASE"] = tag
            else:
                os.environ.pop("XT_E2E_PHASE", None)
            return E.e2e_env_cfg("S6")
        finally:
            E.CONFIG_PATH = old_p
            if old_e is None:
                os.environ.pop("XT_E2E_PHASE", None)
            else:
                os.environ["XT_E2E_PHASE"] = old_e

    def test_run_mode_unchanged(self):
        import yaml
        P = yaml.safe_load(open(REPO / "configs/pipeline.yaml"))
        self.assertEqual(P["s6_mode"], "fixed")    # user 2026-11-30 16:15: S6 = S6_G -> S6_I (was "steps" until then)
        c = self._env_with_phase(None)
        self.assertEqual(c.commands["twist"].acs_delta, 0.0)
        self.assertNotIn("thigh_drive", c.rewards)

    def test_phase_g_equals_branch_g(self):
        c = self._env_with_phase("S6_G")
        self.assertEqual((c.commands["twist"].acs_delta, round(c.commands["twist"].acs_floor, 2)), (1.0, 3.44))
        self.assertNotIn("thigh_drive", c.rewards)

    def test_phase_i_equals_branch_i(self):
        c = self._env_with_phase("S6_I")
        self.assertEqual(c.commands["twist"].acs_delta, 1.0)
        r = c.rewards["thigh_drive"]
        self.assertEqual((r.weight, r.params["cap"]), (3.0, 0.6))
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / I_CFG
            b = E.e2e_env_cfg("S6")
        finally:
            E.CONFIG_PATH = old
        self.assertEqual(sorted(c.rewards), sorted(b.rewards))
        self.assertEqual({k: v.weight for k, v in c.rewards.items()}, {k: v.weight for k, v in b.rewards.items()})

    def test_unknown_phase_fails(self):
        with self.assertRaises(SystemExit):
            self._env_with_phase("S6_nope")

    def test_orchestrator_chains_phases(self):
        import sys
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = legacy(rp.load_cfg())
        P["s6_mode"] = "fixed"
        calls = []
        st = {"stages": {"S1": {"cap": 4.19}, "S5": {"selected": str(S5_WINNER)}}, "events": []}

        def fake_run_stage(P_, st_, name, cap_override=None, iters=None, tag=None, env_extra=None, take_last=False, **kw):
            calls.append((tag, rp.stage_spec(P_, "S6")["warm"], cap_override, iters, take_last, dict(env_extra)))
            return {"selected": f"/x/{tag}/model_{iters - 1}.pt", "selected_iter": iters - 1}
        saved = {k: getattr(rp, k) for k in ("run_stage", "s6_reference", "save_state", "log", "selfcol", "top_speed")}
        try:
            rp.run_stage = fake_run_stage
            rp.s6_reference = lambda P_, st_: None
            rp.save_state = lambda st_: None
            rp.log = lambda st_, m: None
            rp.run_s6(P, st)
        finally:
            for k, v in saved.items():
                setattr(rp, k, v)
        self.assertEqual([c[0] for c in calls], ["S6_G", "S6_I"])
        self.assertEqual([c[1] for c in calls], ["S5", "S6_G"])                 # warm-start chain
        self.assertEqual([(c[2], c[3], c[4]) for c in calls], [(5.5, 601, True), (5.5, 700, False)])
        self.assertEqual([c[5]["XT_ANCHOR_BETA"] for c in calls], ["0.3", "0.1"])
        self.assertTrue(all(c[5]["XT_ANCHOR_CKPT"] == str(S5_WINNER) for c in calls))   # anchored to the S5 winner
        self.assertEqual([c[5]["XT_E2E_PHASE"] for c in calls], ["S6_G", "S6_I"])
        self.assertNotIn("accepted_tag", st["stages"].get("S6", {}))            # no gate -> not accepted

    def test_stage_env_applies_phase(self):
        import sys
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = legacy(rp.load_cfg())
        st = {"stages": {"S1": {"cap": 4.19}, "S5": {"selected": str(S5_WINNER)}}}
        e = rp.stage_env(P, st, "S6", 5.5, env_extra={"XT_E2E_PHASE": "S6_I", "XT_ANCHOR_BETA": "0.1",
                                                        "XT_ANCHOR_CKPT": str(S5_WINNER)})
        self.assertEqual((e["XT_E2E_CAP"], e["XT_E2E_PHASE"], e["XT_ANCHOR_BETA"]), ("5.5", "S6_I", "0.1"))
        self.assertEqual(e["XT_CARRY_CURRICULUM"], "1")
