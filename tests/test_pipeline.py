"""Pure parts of the end-to-end pipeline: orchestrator rules, latency split, fall penalty, forces schedule, config.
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
        self.assertEqual(P["reward"]["fall_penalty"], 250.0)
        self.assertEqual(P["reward"]["fall_penalty_from"], "S1")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import fall_penalty_for
        self.assertEqual([fall_penalty_for(P, s) for s in names], [0.0] + [250.0] * 6)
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

    def test_improved_falls_first(self):
        R = {"runs": 72}
        self.assertTrue(rp.improved({**R, "falls": 2, "cruise_v": 3.0}, {**R, "falls": 3, "cruise_v": 4.0}))
        self.assertFalse(rp.improved({**R, "falls": 3, "cruise_v": 3.9}, {**R, "falls": 2, "cruise_v": 3.0}))
        self.assertTrue(rp.improved({**R, "falls": 2, "cruise_v": 3.2}, {**R, "falls": 2, "cruise_v": 3.0}))
        self.assertFalse(rp.improved({**R, "falls": 2, "cruise_v": 3.01}, {**R, "falls": 2, "cruise_v": 3.0}))

    def test_zero_run_gate_is_invalid(self):
        # 2026-11-29 S1 gate 4500: Terrain.py missing -> 0 runs, logged as "falls 0/0 -> IMPROVED"
        bad = {"falls": 0, "runs": 0, "cruise_v": 0.0}
        self.assertFalse(rp.gate_valid(bad))
        self.assertFalse(rp.gate_valid({"falls": 0, "runs": 0, "invalid": True}))
        self.assertTrue(rp.gate_valid({"falls": 40, "runs": 72}))
        self.assertFalse(rp.improved(bad, {"falls": 42, "runs": 72, "cruise_v": 3.9}))
        self.assertFalse(rp.improved(bad, None))

    def test_terrain_ref_pinned(self):
        P = rp.load_cfg()
        d = rp.terrain_ref_dir(P)
        self.assertTrue((d / "scripts" / "Terrain.py").exists())
        self.assertTrue((d / "scripts" / "_ps_dr.py").exists())
        self.assertNotIn("xterra_ultimate_test", str(d))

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
        # value-loss blow-up + std rise WITHOUT degradation (S1 2026-11-29: fall penalty appears) -> not a collapse
        self.assertIsNone(rp.hard_failure(vl, std, [100.0] * 450, P, [0.02] * 450))
        # ... with falls doubling -> collapse
        self.assertIn("falls doubled", rp.hard_failure(vl, std, [100.0] * 450, P, [0.02] * 400 + [0.08] * 50))
        # a few rare falls from a ~0 early rate (S1 2026-11-29) are not "doubled"
        self.assertIsNone(rp.hard_failure(vl, std, [100.0] * 450, P, [0.0] * 400 + [0.03] * 50))
        # spiky value loss (rare large rewards): median stays low -> not a collapse even with degradation
        spiky = [0.5, 0.5, 0.5, 0.5, 12.0] * 90
        self.assertIsNone(rp.hard_failure(spiky, std, [100.0] * 450, P, [0.02] * 400 + [0.08] * 50))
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


class TestStageTags(unittest.TestCase):
    def test_s6_cap_step_tags_resolve(self):
        P = rp.load_cfg()
        self.assertEqual(rp.base_stage("S6_5.75"), "S6")
        self.assertEqual(rp.stage_spec(P, "S6_6.0")["name"], "S6")
        self.assertEqual(rp.stage_spec(P, "S3")["name"], "S3")


class TestFreezeKeepsParams(unittest.TestCase):
    def test_selected_copy_has_params(self):
        import tempfile
        import torch as _t
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = d / "run"; (run / "params").mkdir(parents=True)
            (run / "params" / "deploy.yaml").write_text("x: 1\n")
            ck = run / "model_100.pt"
            _t.save({"xt_curriculum": {"_xt_speed_deploy_curr": {"ranges": {"lin_vel_x": [-1.5, 5.5]}}}}, ck)
            old = rp.PIPE
            rp.PIPE = d / "pipe"
            try:
                P = rp.load_cfg()
                st = {"stages": {"S1": {}}, "events": []}
                rp.freeze(P, st, "S1", ck)
                self.assertTrue((d / "pipe" / "S1" / "selected" / "params" / "deploy.yaml").exists())
                self.assertEqual(st["stages"]["S1"]["cap"], 5.5)
            finally:
                rp.PIPE = old


class TestSelectionPrefersClean(unittest.TestCase):
    def test_audit_flags_and_pool(self):
        self.assertEqual(rp.audit_flags({"audit_self_contact": 1, "audit_falls": 0}), (1, 0))
        gates = [{"iter": 500, "falls": 1, "runs": 72, "cruise_v": 3.0, "audit_self_contact": 1, "audit_falls": 0},
                 {"iter": 1000, "falls": 3, "runs": 72, "cruise_v": 3.0, "audit_self_contact": 0, "audit_falls": 0}]
        clean = [g for g in gates if rp.audit_flags(g) == (0, 0)]
        self.assertEqual([g["iter"] for g in clean], [1000])


class TestExitAxes(unittest.TestCase):
    def test_s0_exit_ignores_yaw(self):
        P = rp.load_cfg()
        r = {"lin_vel_x": [-1.5, 3.44], "lin_vel_y": [-1.0, 1.0], "ang_vel_z": [-1.0, 1.0]}
        self.assertFalse(rp.ranges_at_max(r, P, 3.44))                                  # all axes: yaw blocks
        spec = rp.stage_spec(P, "S0")
        self.assertEqual(spec["exit_axes"], ["lin_vel_x", "lin_vel_y"])
        self.assertTrue(rp.ranges_at_max(r, P, 3.44, tuple(spec["exit_axes"])))      # S0: forward + sideways
        self.assertNotIn("exit_axes", rp.stage_spec(P, "S1"))                           # S1 still checks all three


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


class TestFallPenaltyAndWideKernel(unittest.TestCase):
    def test_fall_event_only_falls(self):
        class TM:
            active_terms = ["time_out", "fell_over", "base_contact", "self_collision"]

            def get_term(self, n):
                return {"time_out": torch.tensor([1, 0, 0, 0]), "fell_over": torch.tensor([0, 1, 0, 0]),
                        "base_contact": torch.tensor([0, 0, 1, 0]),
                        "self_collision": torch.tensor([0, 0, 0, 1])}[n].bool()

        env = type("E", (), {"termination_manager": TM(), "num_envs": 4, "device": "cpu"})()
        self.assertEqual(dt.fall_event(env).tolist(), [0.0, 1.0, 1.0, 0.0])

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
