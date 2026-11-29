"""Pure parts of the end-to-end pipeline: orchestrator rules, latency split, wide kernel, forces schedule, config.
Run: python -m unittest tests/test_pipeline.py"""

import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))

import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import adr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_governor_is_best_s2_setting_export_only(self):
        P = rp.load_cfg()
        self.assertEqual(rp.slowdown_arg(P), "3.0,0.6,1.5,1.5")   # best_s2's deployed governor
        self.assertEqual(rp.slowdown_arg({"governor": {"enabled": False}}), "")
        self.assertEqual(rp.slowdown_arg({}), "")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import e2e_env_cfg
        for s in ("S0", "S5"):   # never in the training loop (run G)
            cfg = e2e_env_cfg(s)
            self.assertFalse(any("governed" in str(getattr(t, "func", "")) for t in cfg.observations["actor"].terms.values()))

    def test_budget_and_stage_chain(self):
        P = rp.load_cfg()
        self.assertEqual(sum(int(s["iterations"]) for s in P["stages"]), P["total_iterations"])
        names = [s["name"] for s in P["stages"]]
        self.assertEqual(names, ["S0", "S1", "S2", "S3", "S4", "S5", "S6"])
        for s in P["stages"]:
            self.assertLessEqual(int(s["min"]), int(s["iterations"]))
            if s["warm"]:
                self.assertLess(names.index(s["warm"]), names.index(s["name"]))
        self.assertFalse(stage(P, "S0")["anchor"] or stage(P, "S1")["anchor"])
        self.assertTrue(all(stage(P, n)["anchor"] for n in names[2:]))
        self.assertNotIn("fall_penalty", P["reward"])
        self.assertEqual(P["latency"]["dim"]["lim_hi"], 40.0)
        self.assertLessEqual(P["gates"]["workers"], 14)

    def test_plan_env_never_leaks_legacy_vars(self):
        import os
        P = rp.load_cfg()
        os.environ["XT_TERM_PEN"] = "60"
        try:
            env = rp.stage_env(P, {"stages": {}}, "S3", check=False)
            self.assertNotIn("XT_TERM_PEN", env)
            self.assertEqual(env["XT_ANCHOR_BETA"], str(P["anchor_beta"]))
        finally:
            del os.environ["XT_TERM_PEN"]


def stage(P, n):
    return next(s for s in P["stages"] if s["name"] == n)


class TestOrchestratorRules(unittest.TestCase):
    def test_wilson(self):
        lo, hi = rp.wilson(3, 288)
        self.assertAlmostEqual(lo, 0.0036, places=3)
        self.assertAlmostEqual(hi, 0.0302, places=3)

    def test_selection_only_at_furthest_curriculum(self):
        P = rp.load_cfg()
        S0, S1, S3, S2 = (rp.stage_spec(P, n) for n in ("S0", "S1", "S3", "S2"))
        full = {"lin_vel_x": [-1.5, 3.44], "lin_vel_y": [-1, 1], "ang_vel_z": [-1.5, 1.5]}
        half = {"lin_vel_x": [-1.5, 2.0], "lin_vel_y": [-1, 1], "ang_vel_z": [-1.5, 1.5]}
        self.assertEqual(rp.stage_progress(P, S0, {"_xt_speed_deploy_curr": {"ranges": full}}), (True, 1.0))
        ok, p = rp.stage_progress(P, S0, {"_xt_speed_deploy_curr": {"ranges": half}})
        self.assertFalse(ok); self.assertAlmostEqual(p, 2.0 / 3.44)
        s1 = {"_xt_speed_deploy_curr": {"ranges": {**full, "lin_vel_x": [-1.5, 5.0]}}}
        self.assertAlmostEqual(rp.stage_progress(P, S1, s1)[1], 5.0 / 5.5)
        adr_half = {"dims": {"kp": {"nominal": 1.0, "lim_lo": 0.75, "lim_hi": 1.25, "lo": 0.875, "hi": 1.25},
                             "noise": {"nominal": 1.0, "lim_lo": 1.0, "lim_hi": 1.5, "lo": 1.0, "hi": 1.25},
                             "frozen": {"fixed": True, "nominal": 0, "lim_lo": 0, "lim_hi": 1, "lo": 0, "hi": 0}}}
        self.assertAlmostEqual(rp.adr_progress(adr_half), (0.5 + 1.0 + 0.5) / 3)
        self.assertEqual(rp.stage_progress(P, S2, {}), (True, 1.0))   # no curriculum: always complete
        self.assertFalse(rp.stage_progress(P, S3, {"_xt_speed_adr": adr_half})[0])
        gates = [{"iter": 500, "falls": 0, "progress": 0.6}, {"iter": 1000, "falls": 3, "progress": 1.0},
                 {"iter": 1500, "falls": 5, "progress": 1.0}]
        self.assertEqual([g["iter"] for g in rp.eligible(gates)], [1000, 1500])   # the 0-fall early gate is out
        self.assertEqual(rp.base_stage("S6_5.75"), "S6")
        self.assertEqual(rp.stage_spec(P, "S6_6.0")["name"], "S6")

    def test_improved_falls_first(self):
        self.assertTrue(rp.improved({"falls": 2, "cruise_v": 3.0}, {"falls": 3, "cruise_v": 4.0}))
        self.assertFalse(rp.improved({"falls": 3, "cruise_v": 3.9}, {"falls": 2, "cruise_v": 3.0}))
        self.assertTrue(rp.improved({"falls": 2, "cruise_v": 3.2}, {"falls": 2, "cruise_v": 3.0}))
        self.assertFalse(rp.improved({"falls": 2, "cruise_v": 3.01}, {"falls": 2, "cruise_v": 3.0}))

    def test_held_since(self):
        self.assertEqual(rp.held_since([(100, False), (200, True), (300, True)]), 200)
        self.assertIsNone(rp.held_since([(100, True), (200, False)]))

    def test_adr_complete_ignores_fixed(self):
        st = adr.new_state({"a": {"nominal": 1.0, "lim_lo": 0.8, "lim_hi": 1.2, "delta": 0.1},
                            "f": {"nominal": 0.0, "lim_lo": 0.0, "lim_hi": 1.0, "delta": 0.1, "fixed": True}})
        self.assertFalse(rp.adr_complete(st))
        st["dims"]["a"]["lo"], st["dims"]["a"]["hi"] = 0.8, 1.2
        self.assertTrue(rp.adr_complete(st))
        self.assertEqual(rp.adr_ranges(st)["a"], [0.8, 1.2])

    def test_hard_failure_signature(self):
        P = rp.load_cfg()
        vl = [0.5] * 400 + [6.9] * 50
        std = [1.5] * 400 + [2.2] * 50
        self.assertIn("value loss", rp.hard_failure(vl, std, [100.0] * 450, P))
        self.assertIsNone(rp.hard_failure([0.5] * 450, [1.5] * 450, [100.0] * 450, P))
        rew = [100.0] * 1000 + [10.0] * 60
        self.assertIn("mean reward", rp.hard_failure([0.5] * 1060, [1.5] * 1060, rew, P))

    def test_s6_acceptance(self):
        P = rp.load_cfg()
        ref = {"falls": 3, "runs": 144, "audit_failed": ["a|x"], "lat40_falls": 2}
        self.assertTrue(rp.s6_accepts(P, ref, {"falls": 3, "runs": 144, "audit_failed": ["a|x"], "lat40_falls": 2})[0])
        self.assertFalse(rp.s6_accepts(P, ref, {"falls": 3, "runs": 144, "audit_failed": ["turn|self-clearance"],
                                                "lat40_falls": 2})[0])
        self.assertFalse(rp.s6_accepts(P, ref, {"falls": 3, "runs": 144, "audit_failed": [], "lat40_falls": 5})[0])


class TestS4Guard(unittest.TestCase):
    def test_guard(self):
        ref = {"falls": 2, "runs": 72, "cruise_v": 3.8, "turn_yaw_err": 0.24}
        self.assertTrue(rp.s4_guard(ref, {"falls": 2, "runs": 72, "cruise_v": 3.7, "turn_yaw_err": 0.26})[0])
        self.assertFalse(rp.s4_guard(ref, {"falls": 2, "runs": 72, "cruise_v": 3.8, "turn_yaw_err": 0.38})[0])
        self.assertFalse(rp.s4_guard(ref, {"falls": 2, "runs": 72, "cruise_v": 3.1, "turn_yaw_err": 0.24})[0])
        self.assertFalse(rp.s4_guard(ref, {"falls": 20, "runs": 72, "cruise_v": 3.8, "turn_yaw_err": 0.24})[0])


class TestLatencySplit(unittest.TestCase):
    def test_total_never_exceeds_budget_and_nominal_band(self):
        g = torch.Generator().manual_seed(0)
        n = 4096
        lat = 20.0 + torch.rand(n, generator=g) * 20.0
        nominal = torch.rand(n, generator=g) < 0.3
        coin = torch.rand(n, generator=g) < 0.5
        nl = torch.randint(1, 5, (n,), generator=g)
        ob, lag = dt.split_loop_latency(lat, nominal, coin, nl)
        total = ob.float() * dt.OBS_TICK_MS + lag.float() * dt.SUBSTEP_MS
        self.assertTrue(bool((total <= lat + dt.SUBSTEP_MS / 2 + 1e-6)[~nominal].all()))
        self.assertTrue(bool((lag[nominal] == nl[nominal]).all()))
        self.assertTrue(bool((ob[nominal] == 0).all()))
        self.assertTrue(bool(((lag >= 1) & (lag <= dt.LAG_CAPACITY)).all()))
        self.assertGreater(float((ob > 0).float().mean()), 0.2)
        self.assertLessEqual(float(total.max()), 40.0 + 1e-6)

    def test_forty_ms_split(self):
        ob, lag = dt.split_loop_latency(torch.tensor([40.0, 40.0]), torch.tensor([False, False]),
                                        torch.tensor([True, False]), torch.tensor([2, 2]))
        self.assertEqual(ob.tolist(), [1, 0])
        self.assertEqual(lag.tolist(), [4, 8])


class TestWideKernel(unittest.TestCase):
    def test_wide_kernel_gated(self):
        v = dt.wide_x_kernel_value(torch.tensor([3.0, 4.0, 5.5]), torch.tensor([3.0, 5.5, 5.5]), 2.0, 3.44)
        self.assertEqual(float(v[0]), 0.0)
        self.assertAlmostEqual(float(v[2]), 1.0)
        self.assertGreater(float(v[1]), 0.5)


class TestObsDelay(unittest.TestCase):
    def test_delayed_by_k_ticks(self):
        env = type("E", (), {})()
        env.common_step_counter = 0
        env.episode_length_buf = torch.tensor([5, 5])
        env._xt_obs_delay_ticks = torch.tensor([0, 1])
        val = {"x": None}
        f = adr.obs_delayed(lambda e: val["x"], "t")
        outs = []
        for step in range(4):
            env.common_step_counter = step
            val["x"] = torch.tensor([[float(step)], [float(step)]])
            outs.append(f(env).squeeze(-1).tolist())
        self.assertEqual(outs[3], [3.0, 2.0])


if __name__ == "__main__":
    unittest.main()


class TestRunnersAndLayout(unittest.TestCase):
    def test_root_and_submission_final_identical(self):
        a, b = REPO / "final.pt", REPO / "submission" / "final.pt"
        self.assertTrue(a.exists(), "final.pt must be at the repository root (endterm guidelines 1.1)")
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual((REPO / "deploy.yaml").read_bytes(), (REPO / "submission" / "deploy.yaml").read_bytes())

    def test_runner_rebuilds_the_actor_of_the_checkpoint(self):
        sys.path.insert(0, str(REPO))
        from runners.policy import load_policy

        base = REPO / "baselines" / "best_s2"
        raw = load_policy(base / "final_weights.pt")
        ts = load_policy(base / "final_nogov.pt")
        g = torch.Generator().manual_seed(0)
        x = (torch.rand(16, 360, generator=g) * 2 - 1) * 0.9   # commands inside the trained range: clamp inactive
        torch.testing.assert_close(raw(x), ts(x), atol=1e-5, rtol=0)

    def test_guideline_folders_exist(self):
        for p in ("runners", "train", "configs", "logs", "report", "presentation", "README.md"):
            self.assertTrue((REPO / p).exists(), p)
