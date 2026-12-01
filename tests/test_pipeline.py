"""Pure parts of the curriculum-v2 pipeline: orchestrator rules, selection, latency split, fall penalty, config.
Run: python -m pytest -q tests/test_pipeline.py"""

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
        P = rp.load_cfg()   # curriculum v2: S0..S5 + S7 (std convergence, last), final on
        self.assertEqual(sum(int(s["iterations"]) for s in P["stages"]), P["total_iterations"])
        names = [s["name"] for s in P["stages"]]
        self.assertEqual(names, ["S0", "S1", "S2", "S3", "S4", "S5", "S7"])
        self.assertEqual(names[-1], "S7")                    # the std convergence is the LAST training step
        self.assertTrue(P["final"]["enabled"])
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
        self.assertLessEqual(P["gates"]["workers"], 10)
        self.assertEqual(P["command"]["speed_cap"], 7.0)    # user 2026-11-30: train up to 7 m/s
        self.assertEqual(P["gates"]["target_speed"], 5.5)   # ... at least 5.5 delivered
        self.assertEqual(P["policy"]["history"], 1)
        self.assertLess(P["convergence"]["std_target"], P["convergence"]["max_std"])
        self.assertLessEqual(P["convergence"]["max_std"], 0.3)

    def test_s7_env_is_the_convergence(self):
        P = rp.load_cfg()
        env = rp.stage_env(P, {"stages": {}}, "S7", check=False)
        self.assertEqual(env["XT_ENTROPY_COEF"], "0")
        self.assertEqual(env["XT_STD_ANNEAL"], "0.25,1000")
        self.assertEqual(env["XT_ANCHOR_SCALE"], "current")
        self.assertEqual(env["XT_ANCHOR_BETA"], "0.3")
        self.assertEqual(env["XT_ACT_PERTURB"], "1")
        for st_ in ("S0", "S1", "S2", "S3", "S4", "S5"):   # nothing before S7 sets the anneal / entropy 0
            e = rp.stage_env(P, {"stages": {}}, st_, check=False)
            self.assertNotIn("XT_STD_ANNEAL", e)
            self.assertNotIn("XT_ENTROPY_COEF", e)
            self.assertNotIn("XT_E2E_CAP", e)                # no forward-cap freeze in v2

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

    def test_corner_lane_per_stage(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        self.assertEqual([E.corner_lane_for({"corner_lane": 0.3}, s) for s in ("S1", "S2", "S7")], [0.0, 0.3, 0.3])
        m = {"corner_lane": {"S2": 0.3, "S3": 0.6}}
        self.assertEqual([E.corner_lane_for(m, s) for s in ("S1", "S2", "S3", "S4", "S7")], [0.0, 0.3, 0.6, 0.6, 0.6])
        P = rp.load_cfg()
        self.assertEqual(E.corner_lane_for(P, "S2"), 0.3)    # the running S2 keeps its value whatever S3+ gets

    def test_gave_up_speed_guard(self):
        import json, tempfile
        P = rp.load_cfg()
        with tempfile.TemporaryDirectory() as d:
            old = rp.PIPE
            rp.PIPE = Path(d)
            try:
                def mk(stage, n, v0):
                    G = rp.PIPE / stage / "gates" / str(n)
                    G.mkdir(parents=True)
                    json.dump([{"v_cmd": 4.0, "kg": 0.0, "vx_mean": 3.9}, {"v_cmd": 5.5, "kg": 0.0, "vx_mean": v0},
                               {"v_cmd": 5.5, "kg": 10.0, "vx_mean": 4.2}], open(G / "speedprobe.json", "w"))
                    return {"stage": stage, "iter": n}
                self.assertTrue(rp.gave_up_speed(P, "S2", mk("S2", 1000, 3.06)))     # S2 model_1000, 2026-11-29
                self.assertFalse(rp.gave_up_speed(P, "S2", mk("S2", 1100, 4.18)))
                self.assertFalse(rp.gave_up_speed(P, "S0", mk("S0", 500, 3.2)))      # S0: cap is the wheel limit
                self.assertTrue(rp.gave_up_speed(P, "S5_25", mk("S5_25", 500, 3.0)))
                self.assertFalse(rp.gave_up_speed(P, "S2", {"stage": "S2", "iter": 7}))   # no probe: not excluded
            finally:
                rp.PIPE = old

    def test_terrain_ref_pinned(self):
        P = rp.load_cfg()
        d = rp.terrain_ref_dir(P).resolve()
        self.assertTrue((d / "scripts" / "Terrain.py").exists())
        self.assertTrue((d / "scripts" / "_ps_dr.py").exists())
        self.assertTrue(d.is_relative_to(REPO.resolve()), f"evaluator must live inside the repository, got {d}")
        self.assertEqual((d / "PINNED_COMMIT").read_text().strip(), str(P["gates"]["terrain_ref"]))

    def test_vendored_evaluator_matches_pin(self):
        """Every file of third_party/xterra_ultimate_test is byte-identical to `git archive <terrain_ref>` of the same
        paths (scripts/, xterra_loco/mjlab/assets/dhav1w/); a file of the pin may be absent only if REMOVED.txt lists it
        (unused by every Terrain.py run, traced with strace 2026-11-29 23:35), and the files Terrain.py needs exist."""
        import io, subprocess, tarfile
        P = rp.load_cfg()
        ref, d = str(P["gates"]["terrain_ref"]), rp.terrain_ref_dir(P)
        try:
            arc = subprocess.run(["git", "archive", ref, "scripts", "xterra_loco/mjlab/assets/dhav1w"], cwd=REPO,
                                 check=True, capture_output=True).stdout
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.skipTest(f"commit {ref} not available (shallow clone?)")
        removed = set((d / "REMOVED.txt").read_text().split()) if (d / "REMOVED.txt").exists() else set()
        for need in ("scripts/Terrain.py", "scripts/_ps_dr.py", "scripts/_scene_builder.py", "scripts/_actuator.py",
                     "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml", "xterra_loco/mjlab/assets/dhav1w/LICENSE",
                     "xterra_loco/mjlab/assets/dhav1w/meshes/hfield_lrough03.png"):
            self.assertNotIn(need, removed)
        n = 0
        with tarfile.open(fileobj=io.BytesIO(arc)) as t:
            for m in t.getmembers():
                if not m.isfile():
                    continue
                n += 1
                f = d / m.name
                if m.name in removed:
                    self.assertFalse(f.exists(), f"{m.name} is listed in REMOVED.txt but present")
                    continue
                self.assertTrue(f.exists(), f"missing vendored file {m.name}")
                self.assertEqual(f.read_bytes(), t.extractfile(m).read(), f"vendored file differs: {m.name}")
        self.assertGreater(n, 40)

    def test_eval_tools_default_to_repo(self):
        """No tool falls back to a path outside the repository when XT_ULTIMATE_TEST is unset."""
        import re
        for f in sorted((REPO / "train" / "eval").glob("*.py")) + [REPO / "train" / "run_pipeline.py"]:
            src = f.read_text()
            self.assertNotRegex(src, r"Path\.home\(\)", f"{f.name} reads from the home directory")
            self.assertIsNone(re.search(r"\.cache/terrain_ref", src), f"{f.name} reads the old .cache extract")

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
        # a reward drop alone is not a collapse (S0 2026-12-01: terrain + noise, episodes steady, falls down) ...
        self.assertIsNone(rp.hard_failure([0.5] * 1060, [1.5] * 1060, rew, P, None, [800.0] * 1060))
        # ... it is with episodes shortening
        self.assertIn("episode length fell",
                      rp.hard_failure([0.5] * 1060, [1.5] * 1060, rew, P, None, [800.0] * 1000 + [300.0] * 60))

    def test_selfcol_probe_kinds(self):
        import ast
        src = (REPO / "train" / "eval" / "selfcol_probe.py").read_text()
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kind")
        ns: dict = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "kind", "exec"), ns)
        k = ns["kind"]
        self.assertEqual(k({"pairs": [("FL_calf", "FL_hip")]}), "calf_hip")
        self.assertEqual(k({"pairs": [("FR_wheel", "RR_wheel")]}), "wheel_wheel_same_side")
        self.assertEqual(k({"pairs": [("FL_wheel", "RR_wheel")]}), "other")          # cross wheels
        self.assertEqual(k({"pairs": [("FL_thigh", "base")]}), "thigh_trunk")
        self.assertEqual(k({"pairs": []}), "other")


class TestStageTags(unittest.TestCase):
    def test_latency_step_tags_resolve(self):
        P = rp.load_cfg()
        self.assertEqual(rp.base_stage("S5_25"), "S5")
        self.assertEqual(rp.stage_spec(P, "S5_40")["name"], "S5")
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
        self.assertEqual(rp.stage_spec(P, "S1")["exit"], "top_speed_held_1500")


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


class TestRunnersAndLayout(unittest.TestCase):
    def test_root_and_submission_final_identical_when_shipped(self):
        a, b = REPO / "final.pt", REPO / "submission" / "final.pt"
        if not a.exists():
            self.skipTest("final.pt is written only by `run_pipeline.py final` (fresh run, nothing shipped yet)")
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual((REPO / "deploy.yaml").read_bytes(), (REPO / "submission" / "deploy.yaml").read_bytes())

    def test_guideline_folders_exist(self):
        for p in ("runners", "train", "configs", "logs", "report", "presentation", "README.md"):
            self.assertTrue((REPO / p).exists(), p)

    def test_no_run1_artifacts(self):
        """Branch lstm_scratch starts from scratch: no run-1 MLP training files or baselines."""
        for p in ("baselines", "logs/pipeline/S4", "tests/legacy_stages.py", "train/adopt_check.py"):
            self.assertFalse((REPO / p).exists(), p)
        # train/branches holds only the generic screen launcher (plan 12), no run-1 branch scripts
        self.assertEqual(sorted(x.name for x in (REPO / "train/branches").iterdir() if x.suffix in (".py", ".sh")),
                         ["launch_screen.py"])


class TestSelectionV2(unittest.TestCase):
    def test_top_speeds_and_target(self):
        P = rp.load_cfg()
        rows = [{"v_cmd": 5.5, "kg": 0.0, "vx_mean": 5.3}, {"v_cmd": 7.0, "kg": 0.0, "vx_mean": 5.9},
                {"v_cmd": 7.0, "kg": 10.0, "vx_mean": 5.6}, {"v_cmd": 5.5, "kg": 10.0, "vx_mean": 5.2}]
        sp = rp.top_speeds(rows, 7.0)
        self.assertEqual(sp, {0.0: 5.9, 10.0: 5.6})
        self.assertTrue(rp.meets_target(P, sp))
        self.assertFalse(rp.meets_target(P, {0.0: 5.9, 10.0: 5.4}))
        self.assertFalse(rp.meets_target(P, {0.0: 5.9}))                       # 10 kg missing

    def test_pick_safe_then_target_then_speed(self):
        P = rp.load_cfg()
        r = lambda it, f, top, met, sl=0, v=3.5: {"iter": it, "sel_falls": f, "sel_runs": 288, "sel_cruise_v": v,  # noqa
                                                  "top_speed": top, "meets_target": met, "slope_falls": sl}
        res = [r(1, 10, 5.2, False), r(2, 12, 5.7, True), r(3, 40, 6.3, True)]
        self.assertEqual(rp.pick_candidate(P, "S2", res)["iter"], 2)           # 3 is significantly worse in falls
        res = [r(1, 10, 5.2, False), r(2, 11, 5.6, True, sl=3), r(4, 12, 5.8, True, sl=1)]
        self.assertEqual(rp.pick_candidate(P, "S3", res)["iter"], 4)           # fewer slope falls first
        self.assertEqual(rp.pick_candidate(P, "S0", res)["iter"], 1)           # S0: fewest falls
        lat = [dict(x, sel_lat_falls=0, sel_lat_runs=288) for x in res]
        self.assertEqual(rp.pick_candidate(P, "S5_25", lat, lat=True)["iter"], 4)

    def test_top_band_exit(self):
        P = rp.load_cfg()
        self.assertTrue(rp.top_band_ok({"_xt_speed_deploy_curr": {"band_x_rel_err": 0.15}}, P))
        self.assertFalse(rp.top_band_ok({"_xt_speed_deploy_curr": {"band_x_rel_err": 0.35}}, P))
        self.assertFalse(rp.top_band_ok({"_xt_speed_deploy_curr": {"band_x_rel_err": float("nan")}}, P))
        self.assertFalse(rp.top_band_ok({}, P))

    def test_final_accepts(self):
        P = rp.load_cfg()
        ref = {"falls": 20, "runs": 576, "slope_falls": 2, "slope_runs": 80, "lat40_falls": 10, "lat40_runs": 288}
        ok = {**ref, "mean_std": 0.25}
        self.assertTrue(rp.final_accepts(P, ref, ok)[0])
        self.assertFalse(rp.final_accepts(P, ref, {**ok, "mean_std": 0.31})[0])
        self.assertFalse(rp.final_accepts(P, ref, {**ok, "mean_std": None})[0])
        self.assertFalse(rp.final_accepts(P, ref, {**ok, "falls": 60})[0])
        self.assertFalse(rp.final_accepts(P, ref, {**ok, "slope_falls": 20})[0])

    def test_speed_stage(self):
        P = rp.load_cfg()
        self.assertEqual([rp.speed_stage(P, s) for s in ("S0", "S1", "S5_30", "S7")], [False, True, True, True])


if __name__ == "__main__":
    unittest.main()


def test_speed_probe_fall_rows_count_as_zero(tmp_path, monkeypatch):
    """speed_probe.py writes {"error": ...} (no vx_mean) for a run that fell; the readers must not crash."""
    import json as _json
    rows = [{"v_cmd": 5.5, "kg": 0.0, "vx_mean": 5.2}, {"v_cmd": 7.0, "kg": 0.0, "error": "fell or too short"}]
    assert rp.top_speeds(rows, 7.0) == {0.0: 0.0}
    d = tmp_path / "S5" / "gates" / "100"
    d.mkdir(parents=True)
    _json.dump(rows, open(d / "speedprobe.json", "w"))
    monkeypatch.setattr(rp, "PIPE", tmp_path)
    assert rp.top_speed_0kg({"stage": "S5", "iter": 100}) == 0.0


def _g(it, falls, cruise=1.0, top=0.0):
    return {"iter": it, "falls": falls, "runs": 72, "cruise_v": cruise, "top_speed": top, "stage": "S1"}


def test_plateau_detection():
    cfg = {"window": 2, "reward_win": 100, "reward_tol": 0.03, "speed_tol": 0.1}
    flat_rew = [10.0] * 400
    gs = [_g(500, 20), _g(1000, 10), _g(1500, 11), _g(2000, 12)]
    assert rp.plateau(gs, flat_rew, cfg, speed=False)[0]
    assert not rp.plateau(gs[:3], flat_rew, cfg, speed=False)[0]                        # too few gates
    assert not rp.plateau(gs[:3] + [_g(2000, 5)], flat_rew, cfg, speed=False)[0]       # last gate improved
    assert not rp.plateau(gs, [10.0 + 0.01 * i for i in range(400)], cfg, speed=False)[0]   # reward still rising
    assert not rp.plateau([_g(500, 20, top=4.0), _g(1000, 10, top=4.5), _g(1500, 11, top=4.6), _g(2000, 12, top=5.0)],
                          flat_rew, cfg, speed=True)[0]                                 # top speed rising


def test_strong_progress_for_cap_extension():
    cfg = {"speed_gain": 0.2, "reward_win": 100, "reward_gain": 0.03}
    up = [10.0 + 0.01 * i for i in range(400)]
    gs = [_g(500, 30), _g(1000, 20), _g(1500, 12)]
    assert rp.strong_progress(gs, up, cfg, speed=False)[0]
    assert not rp.strong_progress(gs, [10.0] * 400, cfg, speed=False)[0]               # reward flat
    assert not rp.strong_progress([_g(500, 30), _g(1000, 20), _g(1500, 25)], up, cfg, speed=False)[0]
    assert rp.strong_progress([_g(500, 30, top=4.0), _g(1000, 30, top=4.2), _g(1500, 30, top=4.4)], up, cfg,
                              speed=True)[0]                                            # speed rising


def test_stage_log_written(tmp_path, monkeypatch):
    import yaml as _yaml
    monkeypatch.setattr(rp, "PIPE", tmp_path)
    rp.stage_log("S0", event={"plateau_promotion": 2500, "why": "x"})
    rp.stage_log("S0", end_iter=2500, cap=4500, final_cap=4500, end_reason="plateau")
    d = _yaml.safe_load(open(tmp_path / "stage_log.yaml"))
    assert d["stages"]["S0"]["end_iter"] == 2500 and d["stages"]["S0"]["events"][0]["plateau_promotion"] == 2500
    assert not rp.STAGE_LOG.exists() or rp.STAGE_LOG != tmp_path / "stage_log.yaml"
