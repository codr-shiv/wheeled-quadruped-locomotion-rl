"""P3 (user 2026-11-30 02:20): S5 as fixed latency steps. Orchestrator logic with stubbed stages; S5 env with a ceiling."""
from legacy_stages import legacy  # noqa: E402  (S5 / S6 set aside 2026-11-30)
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402


class TestP3(unittest.TestCase):
    def test_config(self):
        P = legacy(rp.load_cfg())
        L = P["latency"]["steps"]
        self.assertEqual(L["ceilings"], [25, 30, 35, 40])
        self.assertLessEqual(L["iters"] * len(L["ceilings"]), int(rp.stage_spec(P, "S5")["iterations"]))
        d = P["latency"]["dim"]
        self.assertTrue(all(d["lim_lo"] < c <= d["lim_hi"] for c in L["ceilings"]))

    def test_end_gate_points(self):
        ck = {n: Path(f"m{n}") for n in (100, 200, 300, 400, 499)}
        self.assertEqual(rp.end_gate_points(ck, 500, 500, step=True), [499])          # fresh 500-iteration step
        self.assertEqual(rp.end_gate_points(ck, 500, 500, step=False), [])            # old behaviour (would pause)
        ck2 = {n: Path(f"m{n}") for n in (500, 1000, 1499)}
        self.assertEqual(rp.end_gate_points(ck2, 500, 3000, step=False), [500, 1000])  # normal stages unchanged
        self.assertEqual(rp.end_gate_points({100: Path("a")}, 500, 500, step=True), [])  # cap not reached: no gate

    def test_s5_accepts(self):
        P = legacy(rp.load_cfg())
        prev = {"falls0": 24, "runs0": 288, "cruise0": 3.90, "lat_falls": 40, "lat_runs": 288}
        ok = {"falls0": 26, "runs0": 288, "cruise0": 3.85, "lat_falls": 30, "lat_runs": 288}
        self.assertTrue(rp.s5_accepts(P, prev, ok)[0])
        self.assertIn("0 ms", rp.s5_accepts(P, prev, {**ok, "falls0": 60})[1])          # significantly worse at 0 ms
        self.assertIn("cruise", rp.s5_accepts(P, prev, {**ok, "cruise0": 3.70})[1])     # > 3 % slower
        self.assertIn("40 ms", rp.s5_accepts(P, prev, {**ok, "lat_falls": 41})[1])      # more falls at 40 ms
        self.assertTrue(rp.s5_accepts(P, prev, {**ok, "lat_falls": 40})[0])             # equal is kept

    def test_stage_env_ceiling(self):
        P = legacy(rp.load_cfg())
        st = {"stages": {"S1": {"cap": 4.19}, "S4": {"selected": __file__}}}
        env = rp.stage_env(P, st, "S5", lat_ceil=30.0, check=False)
        self.assertEqual(env["XT_E2E_LAT_CEIL"], "30")
        self.assertNotIn("XT_E2E_LAT_CEIL", rp.stage_env(P, st, "S5", check=False))

    def test_run_s5_chain(self):
        """Steps 25 and 30 accepted, 35 rejected: S5 = step 30, latency [20, 30] carried to S6, 40 never run."""
        P = legacy(rp.load_cfg())
        P["stages"] = [dict(s) for s in P["stages"]]
        ran = []
        results = {"S5_25": (22, 3.92, 30), "S5_30": (23, 3.90, 25), "S5_35": (25, 3.70, 20)}   # 35: cruise -5 %
        old = (rp.PIPE, rp.run_stage, rp.log, rp.save_state)
        with tempfile.TemporaryDirectory() as d:
            try:
                rp.PIPE = Path(d)
                rp.log = lambda st, msg: None
                rp.save_state = lambda st: None

                def fake_run_stage(P_, st, name, iters=None, tag=None, lat_ceil=None, lat_ref=None, **k):
                    ran.append((tag, lat_ceil, lat_ref, rp.stage_spec(P_, "S5")["warm"]))
                    f0, cr, lf = results[tag]
                    sel = rp.PIPE / tag / "selection"
                    sel.mkdir(parents=True)
                    json.dump({"winner": {"sel_falls": f0, "sel_runs": 288, "sel_cruise_v": cr, "sel_lat_falls": lf,
                                          "sel_lat_runs": 288},
                               "latency_reference": {"falls0": 24, "runs0": 288, "cruise0": 3.91, "falls": 40,
                                                     "runs": 288}}, open(sel / "selection.json", "w"))
                    json.dump({"kp_scale": [0.75, 1.25]}, open(rp.PIPE / tag / "carried_ranges.json", "w"))
                    s = st["stages"].setdefault(tag, {})
                    s.update({"status": "done", "selected": f"/x/{tag}/model_499.pt", "selected_iter": 499})
                    return s
                rp.run_stage = fake_run_stage
                st = {"stages": {"S1": {"cap": 4.19}, "S4": {"selected": "/x/S4/model_2000.pt"}}}
                rp.run_s5(P, st)
                carried = json.load(open(rp.PIPE / "S5" / "carried_ranges.json"))
            finally:
                rp.PIPE, rp.run_stage, rp.log, rp.save_state = old
        self.assertEqual([r[0] for r in ran], ["S5_25", "S5_30", "S5_35"])
        self.assertEqual([r[1] for r in ran], [25.0, 30.0, 35.0])
        self.assertEqual([r[2] for r in ran], ["S4", "S5_25", "S5_30"])     # reference = last accepted step
        self.assertEqual([r[3] for r in ran], ["S4", "S5_25", "S5_30"])     # warm start = last accepted step
        s5 = st["stages"]["S5"]
        self.assertEqual((s5["status"], s5["accepted_tag"], s5["lat_ceil_ms"]), ("done", "S5_30", 30.0))
        self.assertEqual(s5["selected"], "/x/S5_30/model_499.pt")
        self.assertEqual(carried, {"kp_scale": [0.75, 1.25], "loop_latency_ms": [20.0, 30.0]})
        self.assertEqual(rp.stage_spec(P, "S5")["warm"], "S4")              # spec restored

    def test_s6_reference_when_s5_kept_no_step(self):
        """S5 = the S4 checkpoint (no step accepted): S6's reference is that checkpoint gated as S5, with lat40."""
        P = legacy(rp.load_cfg())
        calls = []
        old = (rp.gate, rp.log, rp.save_state)
        try:
            rp.gate = lambda P_, stage, ck, n, seeds: calls.append((stage, str(ck), n)) or {
                "falls": 9, "runs": 72, "cruise_v": 3.9, "lat40_falls": 40, "lat40_runs": 72, "lat20_20_falls": 50,
                "lat20_20_runs": 72}
            rp.log = lambda st, m: None
            rp.save_state = lambda st: None
            st = {"stages": {"S5": {"accepted_tag": "S4", "selected": "/x/S4/model_1500.pt", "selected_iter": 1500}}}
            g = rp.s6_reference(P, st)
            self.assertEqual(calls, [("S5", "/x/S4/model_1500.pt", 1500)])
            self.assertEqual(g["lat40_falls"], 40)
            self.assertIs(st["stages"]["S5"]["winner_gate"], g)
            rp.s6_reference(P, st)                                   # cached: not gated twice
            self.assertEqual(len(calls), 1)
        finally:
            rp.gate, rp.log, rp.save_state = old

    def test_run_dirs_ignore_aborted(self):
        with tempfile.TemporaryDirectory() as d:
            old = rp.TB_ROOT
            try:
                rp.TB_ROOT = Path(d)
                for name in ("2026_e2e_S6_4.44", "2026_e2e_S6_4.44_r1_ABORTED-cap4.19", "2026_e2e_S6_4.69"):
                    (Path(d) / name / "params").mkdir(parents=True)
                self.assertEqual([p.name for p in rp.run_dirs("e2e_S6_4.44")], ["2026_e2e_S6_4.44"])
            finally:
                rp.TB_ROOT = old

    def test_raise_to_floor(self):
        """A carried curriculum never keeps the forward cap below the stage's frozen cap (S6 steps); S2-S5 unchanged."""
        from types import SimpleNamespace
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        r = SimpleNamespace(lin_vel_x=(-1.5, 4.19)); st = {"ranges": {"lin_vel_x": [-1.5, 4.19]}}
        dt.raise_to_floor(r, st, 4.44)                                   # S6 step 4.44 after S5's carried 4.19
        self.assertEqual((r.lin_vel_x, st["ranges"]["lin_vel_x"]), ((-1.5, 4.44), [-1.5, 4.44]))
        r = SimpleNamespace(lin_vel_x=(-1.5, 4.19)); st = {"ranges": {"lin_vel_x": [-1.5, 4.19]}}
        dt.raise_to_floor(r, st, 4.1899999999999995)                     # S2-S5: floor = restored cap
        self.assertEqual(r.lin_vel_x, (-1.5, 4.19))
        r = SimpleNamespace(lin_vel_x=(-1.5, 4.44)); dt.raise_to_floor(r, {}, 3.44)   # S1: wheel-limit floor
        self.assertEqual(r.lin_vel_x, (-1.5, 4.44))
        dt.raise_to_floor(r, {}, None)
        self.assertEqual(r.lin_vel_x, (-1.5, 4.44))

    def test_std_anneal_schedule(self):
        """Convergence stage: std goes geometrically from its start to the target and is held and frozen there."""
        import types
        import torch
        from xterra_loco.mjlab.rl import anchored_ppo as A
        actor = torch.nn.Module(); actor.std_param = torch.nn.Parameter(torch.tensor([1.6, 3.3, 0.2]))
        fake = types.SimpleNamespace(actor=actor, _std0=None)
        old = os.environ.get("XT_STD_ANNEAL")
        try:
            os.environ["XT_STD_ANNEAL"] = "0.25,4"
            vals = [A.AnchoredPPO._std_schedule_step(fake) for _ in range(6)]
        finally:
            if old is None:
                os.environ.pop("XT_STD_ANNEAL", None)
            else:
                os.environ["XT_STD_ANNEAL"] = old
        s = actor.std_param.detach()
        self.assertTrue(torch.allclose(s, torch.tensor([0.25, 0.25, 0.2])))      # held at target; 0.2 untouched
        self.assertFalse(actor.std_param.requires_grad)
        self.assertGreater(vals[0], vals[2])                                       # decreasing
        self.assertAlmostEqual(vals[-1], (0.25 + 0.25 + 0.2) / 3, places=5)

    def test_s5_env_with_ceiling(self):
        """The S5 env reads XT_E2E_LAT_CEIL: latency fixed at [lim_lo, ceiling], no ADR curriculum."""
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = os.environ.get("XT_E2E_LAT_CEIL")
        try:
            os.environ["XT_E2E_LAT_CEIL"] = "30"
            cfg = E.e2e_env_cfg("S5")
        finally:
            if old is None:
                os.environ.pop("XT_E2E_LAT_CEIL", None)
            else:
                os.environ["XT_E2E_LAT_CEIL"] = old
        dims = cfg.events["xt_adr_sample"].params["dims"]
        self.assertTrue(dims["loop_latency_ms"]["fixed"])
        self.assertEqual((dims["loop_latency_ms"]["init_lo"], dims["loop_latency_ms"]["init_hi"]), (20.0, 30.0))
        self.assertNotIn("xt_adr", cfg.curriculum)
        self.assertIn("loop_latency", cfg.events)


if __name__ == "__main__":
    unittest.main()
