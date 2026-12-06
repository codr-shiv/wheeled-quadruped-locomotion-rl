"""Step 4, stage 19 C75 (user 2026-12-06): action-std convergence of FT1_300 with method B
(docs/convergence/ACTION_STD_CONVERGENCE.md): conv2 with anchor beta 0.3 in FT1's own environment, checkpoint chosen
automatically by the evaluation battery + eval_actionreduction vetoes, logs in logs/convergence/C75, the continuous
TensorBoard run S0 -> FT1 -> C75. These tests pin the settings and the run_all wiring without a GPU."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(REPO / "train/branches"))

import run_all as R  # noqa: E402


class TestC75Settings(unittest.TestCase):
    def test_method_b_on_ft1_in_ft1_env(self):
        C = R.CONV
        self.assertEqual(C["stage"], "C75")
        self.assertEqual(C["beta"], 0.3)                               # method B (method A: 3.0)
        self.assertEqual((C["anneal"], C["iters"], C["perturb"], C["seed"]), (1000, 1200, 1.0, 42))
        ft = R.FT[-1]
        self.assertEqual(C["from"], ft[0])                             # starts from the last FT stage = FT1
        self.assertEqual((C["config"], C["cap"]), (ft[2], ft[3]))      # FT1's own config and cap (7.0)
        self.assertEqual(C["task"], "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT")
        self.assertTrue(all(C["anneal"] <= n < C["iters"] for n in C["cands"]))   # every candidate at std 0.25
        self.assertEqual(C["cands"][-1], C["iters"] - 1)

    def test_folders(self):
        import eval_ft
        self.assertEqual(R.stage_dir("C75"), REPO / "logs/convergence/C75")
        self.assertEqual(eval_ft.stage_root("C75"), REPO / "logs/convergence/C75")
        self.assertEqual(eval_ft.stage_root("FT1"), REPO / "logs/finetune/FT1")
        self.assertEqual(R.stage_dir("FT1"), REPO / "logs/finetune/FT1")
        self.assertEqual(R.start_tag("FT1"), "FT1_300")
        self.assertEqual(R.start_tag("17_S75"), "S75_300")

    def test_launcher(self):
        f = REPO / "train/branches/launch_conv2.sh"
        subprocess.run(["bash", "-n", str(f)], check=True)
        sh = f.read_text()
        for s in ("XT_ANCHOR_SCALE=current", "XT_ENTROPY_COEF=0.0", "XT_STD_ANNEAL=0.25,$AN", "XT_STD_TIMING=after",
                  "XT_ACT_PERTURB=$PERT", "XT_ANCHOR_CKPT=$CK", "XT_CARRY_CURRICULUM=1", "--seed $SEED",
                  "--warm_start $CK", "--num_envs 4096", 'SEED=${11:-42}', '"--run_name $RUN "'):
            self.assertIn(s, sh)
        unset = sh[sh.index("for v in"):sh.index("done", sh.index("for v in"))]
        for v in ("XT_ANCHOR_CMD_MAX", "XT_WHEEL_ERA", "XT_PBT_SCALES", "XT_REWARD_SCALES"):
            self.assertIn(v, unset)                                    # anchor at every command, 35 rad/s wheels

    def test_tensorboard_stage(self):
        import tb_sync_final as F
        self.assertEqual(F.T.STAGES[-2:], ("FT1", "C75"))              # stage 18, 19
        self.assertEqual(F._dir("C75"), REPO / "logs/convergence/C75")
        for t in ("Loss/anchor", "Loss/std_schedule_mean", "Loss/act_perturb_sigma", "Policy/mean_std",
                  "Policy/std_max"):
            self.assertIn(t, F.T.IMPORTANT)

    def test_gitignore_tracks_convergence_logs(self):
        def ignored(p):
            return subprocess.run(["git", "check-ignore", "-q", p], cwd=REPO).returncode == 0
        self.assertFalse(ignored("logs/convergence/C75/selected/model_1199.pt"))
        self.assertFalse(ignored("logs/convergence/C75/runs/x_C75/events.out.tfevents.1"))
        self.assertFalse(ignored("logs/convergence/C75/eval/selection.json"))
        self.assertTrue(ignored("logs/convergence/C75/export/final.pt"))
        self.assertTrue(ignored("logs/convergence/C75.train.log"))   # duplicate of C75/train.log


class TestC75Wiring(unittest.TestCase):
    """step_convergence end to end with the GPU / CPU work replaced: launch command, battery, choice, collection."""

    def _run(self, chosen):
        tmp = Path(tempfile.mkdtemp())
        saved = {k: getattr(R, k) for k in ("TB", "CVD", "LOG", "sh", "eval_ft")}
        run = tmp / "tb" / "2026-12-06_20-00-00_C75"
        (run / "params").mkdir(parents=True)
        (run / "params" / "agent.yaml").write_text("x: 1\n")
        (run / "events.out.tfevents.1.host").write_bytes(b"")
        for n in range(0, 1200, 100):
            (run / f"model_{n}.pt").write_bytes(b"ck%d" % n)
        (run / "model_1199.pt").write_bytes(b"ck1199")
        calls, evals = [], []

        def sh(cmd, out=None, env=None):
            calls.append(([str(c) for c in cmd], env))
            if "select" in [str(c) for c in cmd]:
                E = Path(str(cmd[cmd.index("--eval-dir") + 1]))
                E.mkdir(parents=True, exist_ok=True)
                json.dump({"chosen": chosen, "rows": {}}, open(E / "selection.json", "w"))
            return 0
        R.TB, R.CVD, R.LOG = tmp / "tb", tmp / "convergence", tmp / "run_all.log"
        R.sh = sh
        R.eval_ft = lambda tag, t, p, cap, dry: evals.append((tag, t, Path(p).name, cap))
        try:
            try:
                out = R.step_convergence(False)
            except SystemExit as e:
                out = e
        finally:
            for k, v in saved.items():
                setattr(R, k, v)
        return out, calls, evals, tmp

    def test_launch_battery_choice_collect(self):
        out, calls, evals, tmp = self._run("C75_m1100")
        self.assertEqual(out, tmp / "convergence/C75/selected/model_1100.pt")
        self.assertEqual(out.read_bytes(), b"ck1100")
        self.assertTrue((out.parent / "params/agent.yaml").exists())                 # the exporter reads it
        self.assertTrue(list((tmp / "convergence/C75/runs/2026-12-06_20-00-00_C75").glob("events.out.tfevents.*")))
        # the model_1199 exists, so training is not relaunched; the battery covers the start and every candidate
        self.assertFalse(any("launch_conv2.sh" in " ".join(c) for c, _ in calls))
        self.assertEqual(evals, [("C75", "FT1_300", "model_300.pt", 7.0), ("C75", "C75_m1000", "model_1000.pt", 7.0),
                                 ("C75", "C75_m1100", "model_1100.pt", 7.0), ("C75", "C75_m1199", "model_1199.pt", 7.0)])
        sel = [c for c, _ in calls if "select" in c][0]
        self.assertEqual(sel[sel.index("--start") + 1], "FT1_300")
        self.assertEqual(sel[sel.index("--cands") + 1:], ["C75_m1000", "C75_m1100", "C75_m1199"])

    def test_no_passer_stops(self):
        out, _, _, tmp = self._run(None)
        self.assertIsInstance(out, SystemExit)
        self.assertFalse((tmp / "convergence/C75/selected").exists())

    def test_launch_command(self):
        tmp = Path(tempfile.mkdtemp())
        saved = {k: getattr(R, k) for k in ("TB", "CVD", "LOG", "sh")}
        calls = []
        R.TB, R.CVD, R.LOG = tmp / "tb", tmp / "convergence", tmp / "run_all.log"
        R.sh = lambda cmd, out=None, env=None: calls.append(([str(c) for c in cmd], env)) or 0
        try:
            with self.assertRaises(SystemExit):                       # nothing trained -> no candidates
                R.step_convergence(False)
        finally:
            for k, v in saved.items():
                setattr(R, k, v)
        cmd, env = calls[0]
        self.assertEqual(cmd, ["bash", "train/branches/launch_conv2.sh", "C75", "logs/finetune/FT1/selected/model_300.pt",
                               "configs/branches/FT1.yaml", "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT", "7",
                               "logs/pipeline/S4V/carried_ranges.json", "1000", "1200", "0.3", "1", "42"])
        self.assertEqual(env, {"XT_PYTHON": R.PY})

    def test_export_stage(self):
        st = R.export_stage("FT1")
        self.assertEqual((st["tag"], st["cap"], st["used"], st["warm"]), ("FT1", 7.0, 300, "17_S75"))
        if not R.ckpt_of("C75"):
            self.assertIsNone(R.export_stage("C75"))


if __name__ == "__main__":
    unittest.main()
