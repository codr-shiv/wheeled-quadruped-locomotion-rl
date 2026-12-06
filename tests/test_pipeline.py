"""Pure parts of the end-to-end pipeline: orchestrator rules, latency split, fall penalty, forces schedule, config.
Run: python -m unittest tests/test_pipeline.py"""

from legacy_stages import legacy  # noqa: E402  (S5 / S6 set aside 2026-11-30)
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))

import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import adr  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402



# Vendored Terrain.py: the ONLY allowed edits to the pinned commit (user-approved 2026-12-04, recorded in
# third_party/xterra_ultimate_test/PINNED_COMMIT): the organisers' 35 rad/s wheels (no-load 45 -> 38.85, wheel
# joint damping 0.03388889 -> 0.0339). path -> (sha256 of the patched file, value it must contain)
TEAM_PATCH = {
    "scripts/_actuator.py": ("c149b8f4d6fc04154693ac462d51035fe8d5f402afbc9c273dff66312fe0696c",
                             '"_wheel_joint": (14.0, 38.85)'),
    "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml": (
        "ef0e562bc61fcb26a7d46d8f9f91a2a45b80834a7ca57e9d3d0e5433d48626ea", 'damping="0.0339"'),
}

class TestConfig(unittest.TestCase):
    def test_budget_and_stage_chain(self):
        P = rp.load_cfg()   # user 2026-11-30: S0..S4 + S4S slopes (S5 / S6 set aside), final off
        self.assertEqual(sum(int(s["iterations"]) for s in P["stages"]), P["total_iterations"])
        names = [s["name"] for s in P["stages"]]
        self.assertEqual(names, ["S0", "S1", "S2", "S3", "S4", "S4S", "S4T", "S4V"])
        self.assertEqual(stage(P, "S4S")["warm"], "S4")
        self.assertTrue(P["final"]["enabled"])   # 2026-12-01: final from the accepted S4V winner (S4T as fallback)
        self.assertEqual(P["final"]["candidates"], ["S4V"])
        self.assertEqual(P["final"]["fallback"], {"S4V": "S4T"})
        for s in P["stages"]:
            self.assertLessEqual(int(s["min"]), int(s["iterations"]))
            if s["warm"]:
                self.assertLess(names.index(s["warm"]), names.index(s["name"]))
        self.assertFalse(stage(P, "S0")["anchor"] or stage(P, "S1")["anchor"])
        self.assertTrue(all(stage(P, n)["anchor"] for n in names[2:]))
        self.assertEqual(P["reward"]["fall_penalty"], 250.0)
        self.assertEqual(P["reward"]["fall_penalty_from"], "S1")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import fall_penalty_for
        self.assertEqual([fall_penalty_for(P, s) for s in names], [0.0] + [250.0] * 7)
        self.assertEqual(P["latency"]["dim"]["lim_hi"], 40.0)
        self.assertLessEqual(P["gates"]["workers"], 14)

    def test_plan_env_never_leaks_legacy_vars(self):
        import os
        P = legacy(rp.load_cfg())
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

    def test_s6_cap_steps(self):
        P = legacy(rp.load_cfg())
        caps = rp.s6_cap_steps(P, 4.4399999999999995)       # S1 stalled at 4.44 (2026-11-29)
        self.assertEqual(caps, [4.69, 4.94, 5.19, 5.44, 5.69, 5.94])
        self.assertLessEqual(len(caps) * P["command"]["s6_steps"]["iters"], rp.stage_spec(P, "S6")["iterations"])
        self.assertEqual(rp.s6_cap_steps(P, 5.5), [5.75, 6.0])   # the original plan if S1 had reached 5.5
        self.assertEqual(rp.base_stage("S6_4.69"), "S6")

    def test_corner_lane_per_stage(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        self.assertEqual([E.corner_lane_for({"corner_lane": 0.3}, s) for s in ("S2", "S6")], [0.3, 0.3])
        m = {"corner_lane": {"S2": 0.3, "S3": 0.6}}
        self.assertEqual([E.corner_lane_for(m, s) for s in ("S1", "S2", "S3", "S4", "S6")], [0.0, 0.3, 0.6, 0.6, 0.6])
        P = legacy(rp.load_cfg())
        self.assertEqual(E.corner_lane_for(P, "S2"), 0.3)    # the running S2 keeps its value whatever S3+ gets

    def test_gave_up_speed_guard(self):
        import json, tempfile
        P = legacy(rp.load_cfg())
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
                self.assertTrue(rp.gave_up_speed(P, "S2", mk("S2", 1000, 2.95)))     # < WHEEL_ROLL_LIMIT (3.01)
                self.assertFalse(rp.gave_up_speed(P, "S2", mk("S2", 1100, 4.18)))
                self.assertFalse(rp.gave_up_speed(P, "S0", mk("S0", 500, 3.2)))      # S0: cap is the wheel limit
                self.assertTrue(rp.gave_up_speed(P, "S6_4.69", mk("S6_4.69", 500, 3.0)))
                self.assertFalse(rp.gave_up_speed(P, "S2", {"stage": "S2", "iter": 7}))   # no probe: not excluded
            finally:
                rp.PIPE = old

    def test_gave_up_speed_real_s2_gates(self):
        P = legacy(rp.load_cfg())
        P["gates"]["min_top_speed_0kg"] = 3.44  # S2 gate artifacts were recorded under 3.44 m/s rolling limit (2026-11-29)
        g = {n: {"stage": "S2", "iter": n} for n in (500, 1000, 1500)}
        if not all((rp.PIPE / "S2" / "gates" / str(n) / "speedprobe.json").exists() for n in g):
            self.skipTest("live S2 gate records not present")
        self.assertTrue(rp.gave_up_speed(P, "S2", g[1000]))
        self.assertFalse(rp.gave_up_speed(P, "S2", g[500]))
        self.assertFalse(rp.gave_up_speed(P, "S2", g[1500]))

    def test_final_variants_clamps(self):
        P = {"final": {"vx_clamps": [3.01, 3.8]}}
        v = rp.final_variants(P, {"S5": 4.1899999999999995, "S6": 5.19})
        self.assertEqual(sorted(v), ["S5@3.01", "S5@3.80", "S5@4.19", "S6@3.01", "S6@3.80", "S6@4.19", "S6@5.19"])
        self.assertEqual(v["S6@4.19"], ("S6", 4.19))
        self.assertEqual(sorted(rp.final_variants(P, {"S5": 3.6})), ["S5@3.01", "S5@3.60"])   # never above the cap
        self.assertEqual(rp.final_variants({}, {"S5": None}), {"S5@cap": ("S5", None)})
        self.assertEqual(sorted(rp.final_variants(legacy(rp.load_cfg()), {"S5": 4.19})), ["S5@3.01", "S5@3.80", "S5@4.19"])

    def test_final_pick_fastest_meeting_bar(self):
        r = lambda f, v: {"falls": f, "runs": 576, "cruise_v": v}  # noqa: E731
        variants = {"S5@3.01": 0, "S5@4.19": 0, "S6@4.19": 0, "S6@5.19": 0}
        res = {"best_s2_nogov": r(62, 3.52), "S5@3.01": r(40, 3.30), "S5@4.19": r(90, 3.60),
               "S6@4.19": r(60, 3.62), "S6@5.19": r(120, 3.90)}
        self.assertEqual(rp.final_pick(res, variants), ("S6@4.19", "meets the bar"))
        res["S6@4.19"] = r(70, 3.62)
        self.assertEqual(rp.final_pick(res, variants)[0], "S5@3.01")
        res = {"best_s2_nogov": r(10, 3.5), "S5@3.01": r(40, 3.3), "S5@4.19": r(90, 3.6), "S6@4.19": r(40, 3.5),
               "S6@5.19": r(0, 0.0) | {"runs": 0}}
        k, why = rp.final_pick(res, variants)
        self.assertEqual(k, "S6@4.19")                       # fewest falls, then fastest; 0-run variant ignored
        self.assertIn("BAR NOT MET", why)

    def test_terrain_ref_pinned(self):
        P = legacy(rp.load_cfg())
        d = rp.terrain_ref_dir(P).resolve()
        self.assertTrue((d / "scripts" / "Terrain.py").exists())
        self.assertTrue((d / "scripts" / "_ps_dr.py").exists())
        self.assertTrue(d.is_relative_to(REPO.resolve()), f"evaluator must live inside the repository, got {d}")
        # first line = the pinned commit; the lines after it record the user-approved team patch (2026-12-04)
        self.assertEqual((d / "PINNED_COMMIT").read_text().splitlines()[0].strip(), str(P["gates"]["terrain_ref"]))

    def test_vendored_evaluator_matches_pin(self):
        """Every file of third_party/xterra_ultimate_test is byte-identical to `git archive <terrain_ref>` of the same
        paths (scripts/, xterra_loco/mjlab/assets/dhav1w/); a file of the pin may be absent only if REMOVED.txt lists it
        (unused by every Terrain.py run, traced with strace 2026-11-29 23:35), and the files Terrain.py needs exist."""
        import io, subprocess, tarfile
        P = legacy(rp.load_cfg())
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
                if m.name in TEAM_PATCH:   # user-approved 35 rad/s wheel patch: exactly these bytes, nothing else
                    import hashlib
                    self.assertNotEqual(f.read_bytes(), t.extractfile(m).read(), f"{m.name}: patch missing")
                    self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), TEAM_PATCH[m.name][0],
                                     f"vendored file differs from the recorded team patch: {m.name}")
                    self.assertIn(TEAM_PATCH[m.name][1], f.read_text())
                    continue
                self.assertEqual(f.read_bytes(), t.extractfile(m).read(), f"vendored file differs: {m.name}")
        self.assertGreater(n, 40)
        pin = (d / "PINNED_COMMIT").read_text()
        for name in TEAM_PATCH:   # every patched file is declared in PINNED_COMMIT
            self.assertIn(name, pin)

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
        P = legacy(rp.load_cfg())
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
        P = legacy(rp.load_cfg())
        ref = {"falls": 3, "runs": 144, "audit_failed": ["a|x"], "lat40_falls": 2}
        self.assertTrue(rp.s6_accepts(P, ref, {"falls": 3, "runs": 144, "audit_failed": ["a|x"], "lat40_falls": 2})[0])
        self.assertFalse(rp.s6_accepts(P, ref, {"falls": 3, "runs": 144, "audit_failed": ["turn|self-clearance"],
                                                "lat40_falls": 2})[0])
        self.assertFalse(rp.s6_accepts(P, ref, {"falls": 3, "runs": 144, "audit_failed": [], "lat40_falls": 5})[0])

    def test_s6_wheel_wheel_selfcol(self):
        P = legacy(rp.load_cfg())
        ref = {"falls": 3, "runs": 144, "audit_failed": [], "lat40_falls": 2, "ww_events": 7}
        ok = {**ref, "ww_events": 12}                 # 7 + 2 sqrt(8) + 2 = 14.66: within noise
        bad = {**ref, "ww_events": 15}
        self.assertTrue(rp.s6_accepts(P, ref, ok)[0])
        acc, why = rp.s6_accepts(P, ref, bad)
        self.assertFalse(acc)
        self.assertIn("wheel", why)
        self.assertTrue(rp.s6_accepts(P, {k: v for k, v in ref.items() if k != "ww_events"}, bad)[0])  # no probe
        self.assertFalse(rp.ww_worse(0, 4))           # 0 + 2 + 2 = 4: not worse at 4
        self.assertTrue(rp.ww_worse(0, 5))

    def test_s6_speed_progress(self):
        """P1: a step must beat the previous accepted step's flat top speed at 0 and 10 kg; missing probe rejects."""
        P = legacy(rp.load_cfg())
        self.assertEqual(P["gates"]["s6_speed_progress"]["payloads"], [0, 10])
        ref = {"falls": 3, "runs": 144, "audit_failed": [], "lat40_falls": 2}
        prev = {"0": 4.20, "10": 4.10}
        self.assertTrue(rp.s6_accepts(P, ref, {**ref, "top_speed": {"0": 4.45, "10": 4.30}}, prev)[0])
        acc, why = rp.s6_accepts(P, ref, {**ref, "top_speed": {"0": 4.45, "10": 4.05}}, prev)
        self.assertFalse(acc)
        self.assertIn("10 kg", why)
        self.assertFalse(rp.s6_accepts(P, ref, {**ref, "top_speed": {"0": 4.20, "10": 4.30}}, prev)[0])  # equal != gain
        self.assertFalse(rp.s6_accepts(P, ref, {**ref, "top_speed": {"error": "x"}}, prev)[0])
        self.assertFalse(rp.s6_accepts(P, ref, ref, prev)[0])                     # no probe at all
        self.assertTrue(rp.s6_accepts(P, ref, ref)[0])                            # no reference: P1 not judged
        P2 = {**P, "gates": {**P["gates"], "s6_speed_progress": {"min_gain": 0.3, "payloads": [0, 10]}}}
        self.assertFalse(rp.s6_accepts(P2, ref, {**ref, "top_speed": {"0": 4.45, "10": 4.30}}, prev)[0])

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
    def test_s6_cap_step_tags_resolve(self):
        P = legacy(rp.load_cfg())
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
                P = legacy(rp.load_cfg())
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
        P = legacy(rp.load_cfg())
        r = {"lin_vel_x": [-1.5, 3.01], "lin_vel_y": [-1.0, 1.0], "ang_vel_z": [-1.0, 1.0]}
        self.assertFalse(rp.ranges_at_max(r, P, 3.01))                                  # all axes: yaw blocks
        spec = rp.stage_spec(P, "S0")
        self.assertEqual(spec["exit_axes"], ["lin_vel_x", "lin_vel_y"])
        self.assertTrue(rp.ranges_at_max(r, P, 3.01, tuple(spec["exit_axes"])))      # S0: forward + sideways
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
        v = dt.wide_x_kernel_value(torch.tensor([3.0, 4.0, 5.5]), torch.tensor([3.0, 5.5, 5.5]), 2.0, 3.01)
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

        raw = load_policy(REPO / "submission" / "final_weights.pt")   # the training checkpoint, rebuilt by the runner
        ts = load_policy(REPO / "final.pt")                             # the shipped TorchScript (wrappers + actor)
        g = torch.Generator().manual_seed(0)
        x = (torch.rand(16, 360, generator=g) * 2 - 1) * 0.9
        # every wrapper inactive: commands inside the trained range (clamp), |vx| <= 1 with |wz| <= 0.5 (lateral
        # envelope 2.943 / |vx|), a non-zero yaw command (heading hold passes it through, wheel lock off)
        c = x[:, :18].reshape(16, 6, 3)
        c[:, :, 0] = c[:, :, 0].abs() * 0.9 + 0.1
        c[:, :, 2] = torch.where(c[:, :, 2] >= 0, 1.0, -1.0) * (c[:, :, 2].abs() * 0.4 + 0.1)
        x[:, :18] = c.reshape(16, 18)
        torch.testing.assert_close(raw(x), ts(x), atol=1e-5, rtol=0)

    def test_guideline_folders_exist(self):
        # endterm guidelines section 2 (the novelty presentation is given in person, not stored here)
        for p in ("final.pt", "runners", "train", "configs", "logs", "report/team8914_technical_report.pdf",
                  "README.md"):
            self.assertTrue((REPO / p).exists(), p)
