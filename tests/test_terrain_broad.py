"""Broad-DR selection screen (train/eval/terrain_broad.py): per-seed determinism, corner coverage, patch scope.
No MuJoCo needed: Terrain.py is replaced by a stand-in module."""
from legacy_stages import legacy  # noqa: E402  (S5 / S6 set aside 2026-11-30)
import dataclasses as dc
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train" / "eval"))
import terrain_broad as TB  # noqa: E402


@dc.dataclass
class FakeDR:
    payload_kg: float = 10.0
    payload_dx: float = 0.07
    payload_dy: float = 0.07
    payload_dz: float = 0.14
    wheel_mu_per_leg: dict = dc.field(default_factory=lambda: {"FL": 0.35, "FR": 0.95, "RL": 0.6, "RR": 0.25})
    kp_scale: float = 1.0


def fake_terrain():
    TR = type(sys)("Terrain")
    TR.np = np

    def get_gamma_dr_params(gamma, rng):
        return FakeDR(kp_scale=float(1.0 + rng.uniform(-0.2, 0.2)))
    TR.get_gamma_dr_params = get_gamma_dr_params
    return TR


class TestBroad(unittest.TestCase):
    def test_draws_deterministic_and_seed_dependent(self):
        a, _ = TB.draws(201, TB.DEFAULT_SPEC)
        b, _ = TB.draws(201, TB.DEFAULT_SPEC)
        c, _ = TB.draws(202, TB.DEFAULT_SPEC)
        self.assertEqual(a, b)
        self.assertNotEqual(a["mu0"], c["mu0"])
        for v in a["mu0"].values():
            self.assertTrue(0.25 <= v <= 1.25)

    def test_corners_cycle_and_balance(self):
        cs = [tuple(TB.draws(s, TB.DEFAULT_SPEC)[0]["corner"]) for s in range(200, 296)]
        self.assertEqual(set(cs), set(TB.CORNERS))
        self.assertTrue(all(cs.count(c) == 24 for c in TB.CORNERS))
        p = TB.draws(201, TB.DEFAULT_SPEC)[0]["payload"]       # 201 % 4 = 1 -> (+x, -y)
        self.assertEqual(p, [10.0, 0.07, -0.07, 0.14])

    def test_patch_keeps_terrain_rng_and_overrides_payload_friction(self):
        TR = fake_terrain()
        rec = TB.install(TR, 203, TB.DEFAULT_SPEC)             # 203 % 4 = 3 -> (-x, -y)
        p = TR.get_gamma_dr_params(1.0, np.random.default_rng(5))
        ref = TR._xt_orig_dr(1.0, np.random.default_rng(5))
        self.assertEqual(p.kp_scale, ref.kp_scale)             # Terrain's own draws untouched
        self.assertEqual((p.payload_dx, p.payload_dy, p.payload_dz), (-0.07, -0.07, 0.14))
        self.assertEqual(p.wheel_mu_per_leg, rec["mu0"])

    def test_clip_proxy_only_intercepts_friction_shift(self):
        TR = fake_terrain()
        rec = TB.install(TR, 200, TB.DEFAULT_SPEC)
        self.assertEqual(TR.np.clip(3.0, 0.0, 1.0), 1.0)                     # other clips unchanged
        self.assertTrue(np.array_equal(TR.np.clip(np.array([2.0]), 0.15, 1.25), np.array([1.25])))  # arrays unchanged
        v = [TR.np.clip(0.3, 0.15, 1.25) for _ in range(4)]
        self.assertEqual(rec["shifts"], 4)
        self.assertTrue(all(0.25 <= x <= 1.25 for x in v))
        TR2 = fake_terrain()
        TB.install(TR2, 200, TB.DEFAULT_SPEC)
        self.assertEqual(v, [TR2.np.clip(0.3, 0.15, 1.25) for _ in range(4)])   # same seed -> same shifts

    def test_reinstall_does_not_stack(self):
        TR = fake_terrain()
        TB.install(TR, 200, TB.DEFAULT_SPEC)
        TB.install(TR, 201, TB.DEFAULT_SPEC)
        self.assertIs(TR._xt_orig_np, np)
        self.assertEqual(TR.get_gamma_dr_params(1.0, np.random.default_rng(0)).payload_dy, -0.07)


class TestSweepBase(unittest.TestCase):
    def test_sweep_reset_keeps_current_job(self):
        sys.path.insert(0, str(REPO / "train" / "eval"))
        import terrain_headless_sweep as SW
        TR = fake_terrain()
        TR.pdr = type(sys)("pdr")
        TR.pdr.apply_obs_noise_and_bias = lambda *a: a
        TR.pdr.compile_model_with_payload_slot = lambda *a: a
        TR.deque = __import__("collections").deque
        for seed, dy in ((200, 0.07), (201, -0.07), (202, 0.07), (203, -0.07)):
            TB.install(TR, seed, TB.DEFAULT_SPEC)
            SW._install_sweep_patches(TR)                      # what the sweep base does inside its run_one
            self.assertEqual(TR.get_gamma_dr_params(1.0, np.random.default_rng(0)).payload_dy, dy)


class TestPipelineScreen(unittest.TestCase):
    def test_screen_switch(self):
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = legacy(rp.load_cfg())
        self.assertEqual(P["gates"]["screen"], {"default": "broad"})   # curriculum_till_speed: broad in every stage
        P1 = {**P, "gates": {**P["gates"], "screen": "pinned"}}
        tool, extra = rp.screen_tool(P1)
        self.assertEqual((tool.name, extra), ("terrain_headless.py", []))
        P2 = {**P, "gates": {**P["gates"], "screen": "broad"}}
        tool, extra = rp.screen_tool(P2)
        self.assertEqual(tool.name, "terrain_broad.py")
        self.assertEqual(extra[extra.index("--corner-xy") + 1], "0.07")
        self.assertEqual({k: float(P["gates"]["broad"][k]) for k in TB.DEFAULT_SPEC}, TB.DEFAULT_SPEC)  # one spec
        self.assertEqual(extra[:2], ["--base", "headless"])
        tool, extra = rp.screen_tool(P2, sweep=True)
        self.assertEqual((tool.name, extra[:2]), ("terrain_broad.py", ["--base", "sweep"]))
        self.assertEqual(rp.screen_tool(P1, sweep=True)[0].name, "terrain_headless_sweep.py")


class TestScreenMap(unittest.TestCase):
    def test_per_stage_screen(self):
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = legacy(rp.load_cfg())
        m = {**P, "gates": {**P["gates"], "screen": {"S0": "pinned", "S1": "pinned", "S2": "pinned", "default": "broad"}}}
        self.assertEqual([rp.screen_of(m, s) for s in ("S0", "S2", "S3", "S6_4.44", "final")],
                         ["pinned", "pinned", "broad", "broad", "broad"])
        self.assertEqual(rp.screen_tool(m, stage="S1")[0].name, "terrain_headless.py")
        self.assertEqual(rp.screen_tool(m, stage="S3")[0].name, "terrain_broad.py")
        self.assertEqual(rp.screen_tool(m, sweep=True, stage="S5")[1][:2], ["--base", "sweep"])
        P2 = {**P, "gates": {**P["gates"], "screen": "broad"}}
        self.assertEqual(rp.screen_of(P2, "S0"), rp.screen_of(P2, "final"))        # a plain value covers every stage


class TestGateScreen(unittest.TestCase):
    def test_gate_cache_respects_screen(self):
        import json, tempfile
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = legacy(rp.load_cfg())
        P = {**P, "gates": {**P["gates"], "screen": "pinned"}}
        old_pipe, old_export = rp.PIPE, rp.export
        with tempfile.TemporaryDirectory() as d:
            try:
                rp.PIPE = Path(d)
                G = Path(d) / "S3" / "gates" / "500"
                (G / "audit").mkdir(parents=True)
                rec = {"falls": 21, "runs": 72, "stage": "S3", "iter": 500}   # pre-switch record: no "screen" key
                json.dump(rec, open(G / "gate.json", "w"))
                (G / "terrain.json").write_text("[]")
                (G / "audit" / "audit.json").write_text("{}")
                (G / "speedprobe.json").write_text("[]")
                self.assertEqual(rp.gate_screen(rec), "pinned")
                self.assertEqual(rp.gate(P, "S3", Path("x.pt"), 500, 24)["falls"], 21)   # same screen: cached

                class Stop(Exception):
                    pass

                def no_export(*a, **k):
                    raise Stop
                rp.export = no_export
                P2 = {**P, "gates": {**P["gates"], "screen": "broad"}}
                with self.assertRaises(Stop):                                           # other screen: re-gated
                    rp.gate(P2, "S3", Path("x.pt"), 500, 24)
                self.assertFalse((G / "gate.json").exists())
                self.assertTrue((G / "gate.pinned.json").exists())
                self.assertTrue((G / "pinned.terrain.json").exists())
                self.assertTrue((G / "audit" / "audit.json").exists())                  # reused, not deleted
            finally:
                rp.PIPE, rp.export = old_pipe, old_export


class TestLatencySelection(unittest.TestCase):
    def test_p2_scores_and_excludes(self):
        import tempfile
        sys.path.insert(0, str(REPO / "train"))
        import run_pipeline as rp
        P = legacy(rp.load_cfg())
        self.assertEqual(P["gates"]["latency"], {"screen_seeds": 24, "select_ms": 40, "select_stages": ["S5"]})
        self.assertEqual(rp.lat_screen_seeds(P, 24), 24)
        self.assertEqual(rp.lat_screen_seeds({"gates": {}}, 24), 8)                 # pre-P2 default
        st = {"stages": {"S4": {"selected": "/x/S4/model_2000.pt"}}}
        falls = {"a": 30, "b": 80, "c": 10, "ref": 35}                              # at 40 ms, of 288
        saved = (rp.export, rp.terrain, rp.summarize_terrain)
        try:
            rp.export = lambda ck, out, *a: Path(f"/p/{'ref' if 'ref' in out.name else out.name}")
            rp.terrain = lambda pols, out, *a, **k: [str(p) for p in pols]
            rp.summarize_terrain = lambda rows, m: {"falls": falls[Path(m).name], "runs": 288, "cruise_v": 3.9}
            res = [{"iter": 1, "sel_falls": 20, "sel_runs": 288, "sel_cruise_v": 3.9},
                   {"iter": 2, "sel_falls": 5, "sel_runs": 288, "sel_cruise_v": 3.9},
                   {"iter": 3, "sel_falls": 25, "sel_runs": 288, "sel_cruise_v": 3.8}]
            with tempfile.TemporaryDirectory() as d:
                out, ref = rp.latency_selection(P, st, "S5", res, [Path("/p/a"), Path("/p/b"), Path("/p/c")], Path(d))
        finally:
            rp.export, rp.terrain, rp.summarize_terrain = saved
        self.assertEqual((ref["stage"], ref["falls0"], ref["cruise0"]), ("S4", 35, 3.9))   # reference also at 0 ms
        self.assertEqual([r["sel_lat_falls"] for r in out], [30, 80, 10])
        self.assertEqual([r["lat_worse"] for r in out], [False, True, False])      # 80/288 vs 35/288: no overlap
        pool = [r for r in out if not r["lat_worse"]]
        best = min(pool, key=lambda r: (r["sel_falls"] + r["sel_lat_falls"], -r["sel_cruise_v"]))
        self.assertEqual(best["iter"], 3)       # iter 2 is best at 0 ms but drops out at 40 ms; 3 beats 1 on 0+40 ms


if __name__ == "__main__":
    unittest.main()


class TestTbHints(unittest.TestCase):
    def test_direction_labels(self):
        sys.path.insert(0, str(REPO / "train" / "eval"))
        import tb_sync as T
        for tag, want in (("Gate/terrain_mean_speed_mps/cruise55", "UP"), ("Gate/cot/top_speed_0kg", "DOWN"),
                          ("Gate/terrain_fall_rate", "DOWN"), ("Gate/max_speed_mps/top_speed_0kg", "UP"),
                          ("Metrics/twist/error_vel_xy", "DOWN")):
            self.assertTrue(T.hint(tag, [0.0]).startswith(want), tag)
