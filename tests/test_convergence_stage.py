"""Convergence stage C75 (docs/convergence/C75.md): FT1_300 -> mean action std 0.25 with method A of
docs/convergence/ACTION_STD_CONVERGENCE.md, as step 19 of train/run_all.py.

Pins: the run_all row is method A exactly as it ran (beta 3.0, std 0.25 over 1000 it, held to 1200, perturbation 1.0,
seed 42, model_1000 used) in FT1's own environment; the launcher passes exactly conv2's switches and scrubs every stale
XT_* switch; the logs go to logs/convergence/C75 and the TensorBoard run continues from FT1 into C75.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
C75 = REPO / "logs/convergence/C75"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(REPO / "train/branches"))

import run_all as R  # noqa: E402

FAKE_PY = """#!/usr/bin/env python3
import json, os, sys
json.dump({"argv": sys.argv[1:], "env": {k: v for k, v in os.environ.items() if k.startswith(("XT_", "OMP_"))}},
          open(os.environ["FAKE_OUT"], "w"))
"""


class TestC75Row(unittest.TestCase):
    def test_method_a_after_last_ft(self):
        self.assertEqual(len(R.CONV), 1)
        tag, run, cfg, cap, iters, used, warm, beta, seed, std, anneal, perturb = R.CONV[0]
        self.assertEqual((tag, run), ("C75", "C75"))
        self.assertEqual(warm, R.FT[-1][0])                  # starts from the last fine-tune stage (FT1)
        ft = R.FT[-1]
        self.assertEqual((cfg, cap), (ft[2], ft[3]))         # FT1's own environment: config and cap
        self.assertEqual(beta, 3.0)                          # method A (B = 0.3)
        self.assertEqual((std, anneal, iters, used), (0.25, 1000, 1200, 1000))
        self.assertLess(std, 0.3)                            # organisers' guideline
        self.assertEqual((perturb, seed), (1.0, 42))
        self.assertGreaterEqual(used, anneal)                # the used checkpoint is fully annealed

    def test_folders(self):
        self.assertEqual(R.stage_dir("C75"), REPO / "logs/convergence/C75")
        self.assertEqual(R.stage_dir("FT1"), REPO / "logs/finetune/FT1")
        self.assertEqual(R.stage_dir("17_S75"), REPO / "logs/speed6/17_S75")
        self.assertEqual(R.stage_doc("C75"), "docs/convergence/C75.md")
        self.assertTrue((REPO / R.stage_doc("C75")).exists())

    def test_dry_plan(self):
        with tempfile.TemporaryDirectory() as d:
            old = R.LOG
            R.LOG = Path(d) / "run_all.log"
            try:
                ck, row = R.step_convergence(dry=True)
                txt = R.LOG.read_text()
            finally:
                R.LOG = old
        self.assertIn("C75", txt)
        if row is None:   # not trained yet: the plan names method A's settings
            self.assertIn("beta 3", txt)
            self.assertIn("std -> 0.25 over 1000 it", txt)


class TestC75Launcher(unittest.TestCase):
    def test_exact_switches(self):
        """Run the launcher with a fake python: the training command and every XT_* switch it receives."""
        tag, run, cfg, cap, iters, used, warm, beta, seed, std, anneal, perturb = R.CONV[0]
        ck = R.ckpt_of(warm)
        if ck is None:
            self.skipTest(f"{warm} not selected")
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "py"
            fake.write_text(FAKE_PY)
            fake.chmod(0o755)
            out = Path(d) / "out.json"
            stale = {"XT_ANCHOR_CMD_MAX": "5.5", "XT_WHEEL_ERA": "w40", "XT_PBT_SCALES": "G1=9",
                     "XT_WARM_STD_SCALE": "2", "XT_ENTROPY_COEF": "0.01", "XT_E2E_PHASE": "x"}
            env = {**os.environ, **stale, "XT_PYTHON": str(fake), "FAKE_OUT": str(out)}
            rc = subprocess.run(["bash", "train/branches/launch_convergence.sh", f"test_conv_{os.getpid()}", cfg,
                                 str(ck.relative_to(REPO)), f"{beta:g}", str(iters), f"{cap:g}", str(seed),
                                 f"{std:g}", str(anneal), f"{perturb:g}"], cwd=REPO, env=env).returncode
            self.assertEqual(rc, 0)
            got = json.load(open(out))
        a, e = got["argv"], got["env"]
        self.assertEqual(a[0], "scripts/mjlab/train.py")
        self.assertEqual(a[a.index("--task") + 1], "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT")   # FT1's task
        self.assertEqual(a[a.index("--warm_start") + 1], str(ck))
        self.assertEqual(int(a[a.index("--max_iterations") + 1]), iters)
        self.assertEqual(int(a[a.index("--seed") + 1]), seed)
        self.assertEqual(a[a.index("--num_envs") + 1], "4096")
        want = {"XT_E2E_CONFIG": str(REPO / cfg), "XT_E2E_CAP": f"{cap:g}",
                "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json"), "XT_CARRY_CURRICULUM": "1",
                "XT_ANCHOR_BETA": "3", "XT_ANCHOR_CKPT": str(ck), "XT_ANCHOR_SCALE": "current",
                "XT_ENTROPY_COEF": "0.0", "XT_STD_ANNEAL": "0.25,1000", "XT_STD_TIMING": "after",
                "XT_ACT_PERTURB": "1"}
        for k, v in want.items():
            self.assertEqual(e.get(k), v, k)
        for k in ("XT_ANCHOR_CMD_MAX", "XT_WHEEL_ERA", "XT_PBT_SCALES", "XT_WARM_STD_SCALE", "XT_E2E_PHASE"):
            self.assertNotIn(k, e)                            # stale switches scrubbed (anchor at every command, w35)

    def test_same_env_as_ft1(self):
        """C75 trains in exactly FT1's environment: the launcher scrubs at least what launch_finetune.sh scrubs and
        sets the same task, carried ranges and curriculum carry."""
        ft = (REPO / "train/branches/launch_finetune.sh").read_text()
        cv = (REPO / "train/branches/launch_convergence.sh").read_text()
        scrub = lambda t: set(t.split("for v in ")[1].split("; do unset")[0].replace("\\\n", " ").split())  # noqa: E731
        self.assertLessEqual(scrub(ft), scrub(cv))
        for s in ("xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT", "logs/pipeline/S4V/carried_ranges.json",
                  "XT_CARRY_CURRICULUM=1", "--num_envs 4096"):
            self.assertIn(s, cv)


class TestC75Wiring(unittest.TestCase):
    def test_eval_dirs(self):
        src = (REPO / "train/branches/eval_ft.py").read_text()
        self.assertIn('"convergence" if a.ft.startswith("C")', src)
        self.assertIn("XT_EVAL6_OUT", (REPO / "train/branches/eval_speed6.py").read_text())

    def test_tensorboard_chain(self):
        import tb_sync_final as S
        tags = [c[0] for c in S.CHAIN]
        self.assertEqual(tags[-2:], ["FT1", "C75"])           # C75 continues FT1's run
        self.assertEqual(S._dir("C75"), REPO / "logs/convergence/C75")
        for t in S.CONV_TAGS:
            self.assertIn(t, S.T.IMPORTANT)
        self.assertEqual(S.T.STAGES.index("C75"), 19)

    def test_from_zero_moves_convergence(self):
        import inspect
        self.assertIn('"convergence"', inspect.getsource(R.from_zero))


@unittest.skipUnless(list((C75 / "selected").glob("model_*.pt")), "C75 not trained yet")
class TestC75Logs(unittest.TestCase):
    def test_folder(self):
        tag, run, cfg, cap, iters, used, *_ = R.CONV[0]
        self.assertTrue((C75 / "selected" / f"model_{used}.pt").exists())
        for p in ("agent.yaml", "deploy.yaml", "env.yaml"):
            self.assertTrue((C75 / "selected/params" / p).exists())
        runs = sorted((C75 / "runs").glob("*_C75"))
        self.assertEqual(len(runs), 1)
        self.assertTrue(list(runs[0].glob("events.out.tfevents.*")))
        self.assertTrue((C75 / "train.log").exists())

    def test_std_converged(self):
        import torch
        used = R.CONV[0][5]
        sd = torch.load(C75 / "selected" / f"model_{used}.pt", map_location="cpu", weights_only=False)
        stds = [v for k, v in sd["actor_state_dict"].items() if k.endswith("std_param")]
        self.assertTrue(stds)
        self.assertLess(float(torch.cat([s.flatten() for s in stds]).max()), 0.2501)

    def test_curriculum_tensorboard_continuous_to_c75(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        f = sorted(glob.glob(str(REPO / "logs/tensorboard/curriculum/events.out.tfevents.*")))
        self.assertEqual(len(f), 1)
        ea = EventAccumulator(f[0], size_guidance={"scalars": 0})
        ea.Reload()
        steps = sorted(e.step for e in ea.Scalars("Loss/value"))
        self.assertEqual(steps, list(range(steps[-1] + 1)))            # every iteration, S0 -> C75, no gap
        st = {e.step: int(e.value) for e in ea.Scalars("Pipeline/stage")}
        self.assertEqual(max(st.values()), 19)                         # C75 = stage 19, the last
        c = [s for s, v in st.items() if v == 19]
        self.assertEqual(steps[-1] - min(c), R.CONV[0][5])              # C75 cut at model_1000
        self.assertIn("Loss/anchor", ea.Tags()["scalars"])


if __name__ == "__main__":
    unittest.main()
