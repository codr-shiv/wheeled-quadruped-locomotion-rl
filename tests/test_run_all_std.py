"""Step 18 (action-std convergence) as finalised 2026-12-04 (docs/handover/e2e_live/STD_CONVERGENCE.md section 7)."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
sys.path.insert(0, str(REPO / "tests"))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RA = _load("run_all_mod", "train/run_all.py")
SEL = _load("select_std_mod", "train/branches/select_std.py")
from test_robustmaxnew import LIM, _make_metrics  # noqa: E402


class TestStdRecipe(unittest.TestCase):
    def test_recipe_values(self):
        S = RA.STD
        self.assertEqual((S["anneal"], S["iters"], S["beta"], S["perturb"], S["cap"]), (1000, 1200, 0.3, 1.0, 7.0))
        self.assertEqual(S["from"], "18_speedtune")
        self.assertEqual(tuple(S["select_its"]), (1000, 1100, 1199))

    def test_selected_checkpoints_are_below_0_3(self):
        s0, target, A = 1.84, 0.25, RA.STD["anneal"]
        for it in RA.STD["select_its"]:
            self.assertLess(s0 * (target / s0) ** min(it / A, 1.0), 0.3)
        self.assertGreater(s0 * (target / s0) ** (900 / A), 0.3)   # 900 is not yet below 0.3

    def test_env_is_the_start_models_own(self):
        real = RA.SP6
        with tempfile.TemporaryDirectory() as t:
            try:
                RA.SP6 = Path(t)
                cfg, task, _ = RA.std_env()
                self.assertEqual((cfg, task), RA.HI7_ENV)           # no fine-tune winner: hi7's env
                d = Path(t) / RA.FT["dir"]   # only the robustness winner: its env
                d.mkdir(parents=True)
                (d / "train_env.yaml").write_text("fine_tune: {scales: {G1: 1.4}}\n")
                RA.REPO, real_repo = Path(t), RA.REPO
                try:
                    cfg, task, _ = RA.std_env()
                finally:
                    RA.REPO = real_repo
                self.assertTrue(cfg.endswith("17_finetune/train_env.yaml"))
                self.assertEqual(task, "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT")
                d2 = Path(t) / RA.FTS["dir"]   # a speed winner too: the speed winner's env wins
                d2.mkdir(parents=True)
                (d2 / "train_env.yaml").write_text("fine_tune: {scales: {G1: 1.75}}\n")
                RA.REPO = Path(t)
                try:
                    cfg, _, _ = RA.std_env()
                finally:
                    RA.REPO = real_repo
                self.assertTrue(cfg.endswith("18_speedtune/train_env.yaml"))
            finally:
                RA.SP6 = real


class TestChoose(unittest.TestCase):
    def test_vetoed_candidates_are_never_chosen(self):
        start = _make_metrics()
        cands = {"m1000": _make_metrics(falls=9, fresh_falls=9),   # over the fall caps
                 "m1100": _make_metrics(),
                 "m1199": _make_metrics(torque=27.5)}               # torque above 26.5
        res = SEL.choose(cands, start, LIM)
        self.assertEqual(res["chosen"], "m1100")
        self.assertTrue(res["verdict"]["m1000"]["vetoes"])
        self.assertTrue(res["verdict"]["m1199"]["vetoes"])

    def test_safer_beats_faster_outside_tie_band(self):
        start = _make_metrics(falls=3, fresh_falls=3)
        cands = {"m1000": _make_metrics(falls=3, fresh_falls=3, v34=(6.0, 5.55)),
                 "m1199": _make_metrics(falls=0, fresh_falls=0)}
        self.assertEqual(SEL.choose(cands, start, LIM)["chosen"], "m1199")

    def test_none_passes(self):
        start = _make_metrics()
        res = SEL.choose({"m1199": {"eval_failed": "x"}}, start, LIM)
        self.assertIsNone(res["chosen"])


if __name__ == "__main__":
    unittest.main()
