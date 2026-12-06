"""Fine-tune stage FT1 (docs/finetune/FT1.md, user 2026-12-06): S75_300 -> FT1 model_300 = final.pt.

FT1 was trained on GPU3 with commit 055e690's code and a config that was never committed; this repository rebuilds it.
These tests pin the rebuild to GPU3's own records: the config's data, the reward weights and frozen force ranges the run
printed, the launch settings, the checkpoint lineage, the TensorBoard rebuild from the console log, and the
continuous S0 -> FT1 TensorBoard run.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml
import torch

REPO = Path(__file__).resolve().parents[1]
FT1 = REPO / "logs/finetune/FT1"
GPU3 = FT1 / "gpu3_r01_m1"
S75 = REPO / "logs/speed6/17_S75/selected/model_300.pt"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(REPO / "train/branches"))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class TestFT1Config(unittest.TestCase):
    def test_config_is_s75_config_plus_bias_and_fine_tune(self):
        sw2 = yaml.safe_load(open(REPO / "configs/branches/SW2.yaml"))
        ft1 = yaml.safe_load(open(REPO / "configs/branches/FT1.yaml"))
        sw2["speed6"]["wheel_adapt"]["bias"] = 2.0
        sw2["fine_tune"] = {"mode": "robustmaxnew", "scales": {"G1": 1.4}, "freeze_forces": True}
        self.assertEqual(ft1, sw2)

    def test_launch_matches_gpu3_record(self):
        import run_all as R
        tag, run, cfg, cap, iters, used, warm, anchor, beta, seed = R.FT[0]
        L = json.load(open(GPU3 / "work/launch.json"))
        ins = json.load(open(GPU3 / "instruction.json"))
        cmd = L["cmd"]
        self.assertEqual(cmd[cmd.index("--task") + 1], "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT")
        self.assertEqual(int(cmd[cmd.index("--max_iterations") + 1]), iters)
        self.assertEqual(int(cmd[cmd.index("--seed") + 1]), seed)
        self.assertEqual(int(cmd[cmd.index("--num_envs") + 1]), 4096)
        self.assertEqual(float(L["env"]["XT_E2E_CAP"]), cap)
        self.assertEqual(float(L["env"]["XT_ANCHOR_BETA"]), beta)
        self.assertEqual(L["env"]["XT_CARRY_CURRICULUM"], "1")
        self.assertNotIn("XT_ANCHOR_CMD_MAX", L["env"])
        self.assertEqual(ins["scales"], {"G1": 1.4})
        self.assertTrue(ins["env"]["freeze_forces"])
        self.assertEqual((warm, anchor, used), ("17_S75", "17_S75", 300))
        sh = (REPO / "train/branches/launch_finetune.sh").read_text()
        for s in ("xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT", "--num_envs 4096", "XT_CARRY_CURRICULUM=1",
                  "logs/pipeline/S4V/carried_ranges.json", "XT_ANCHOR_CMD_MAX"):
            self.assertIn(s, sh)
        subprocess.run(["bash", "-n", str(REPO / "train/branches/launch_finetune.sh")], check=True)

    def test_lineage(self):
        ins = json.load(open(GPU3 / "instruction.json"))
        self.assertEqual(ins["parent"]["sha256"], sha256(S75))          # FT1 started from S75_300
        self.assertTrue(sha256(FT1 / "selected/model_300.pt").startswith("c0d8c0eff1c52357"))
        shipped = torch.load(REPO / "submission/final_weights.pt", map_location="cpu", weights_only=False)
        src = REPO / shipped["source"]                               # weights only, written by run_all.write_submission
        self.assertIn(src.parent.parent.name, ("FT1", "C75"))
        full = torch.load(src, map_location="cpu", weights_only=False)
        for k in ("actor_state_dict", "critic_state_dict"):
            self.assertTrue(all(torch.equal(shipped[k][n], full[k][n]) for n in full[k]), k)
        m = json.load(open(GPU3 / "metrics.json"))
        self.assertEqual(Path(m["ckpt"]).name, "model_300.pt")         # the search's Stage A choice

    def test_rebuilt_env_prints_gpu3_reward_weights(self):
        """Build the FT1 task's env cfg with this code + FT1.yaml: the [XT_PBT_SCALES] / [XT_PBT_FORCES] lines (every
        reward weight after the G1 x1.4 scale, the frozen force ranges) equal the ones GPU3's train.log printed."""
        env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_E2E_CONFIG": str(REPO / "configs/branches/FT1.yaml"),
               "XT_E2E_CAP": "7.0", "XT_E2E_CARRIED": str(REPO / "logs/pipeline/S4V/carried_ranges.json"),
               "XT_CARRY_CURRICULUM": "1"}
        code = ("import sys; sys.path.insert(0, %r)\nimport mjlab.tasks, xterra_loco.mjlab.tasks\n"
                "from mjlab.tasks.registry import load_env_cfg\nload_env_cfg('xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT')\n" % str(REPO))
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        pick = lambda text: sorted({l for l in text.splitlines() if l.startswith(("[XT_PBT_SCALES]", "[XT_PBT_FORCES]"))})  # noqa: E731
        with open(FT1 / "train.log") as f:
            head = "".join(next(f) for _ in range(60))
        want = pick(head)
        self.assertEqual(len(want), 41)
        self.assertEqual(pick(out.stdout), want)


class TestFT1Logs(unittest.TestCase):
    def test_folder(self):
        import tb_from_console as T
        rows = T.parse(FT1 / "train.log")
        self.assertEqual(sorted(rows), list(range(501)))
        run = sorted((FT1 / "runs").glob("*_FT1"))
        self.assertEqual(len(run), 1)
        self.assertTrue(list(run[0].glob("events.out.tfevents.*")))
        for p in ("agent.yaml", "deploy.yaml", "env.yaml"):
            self.assertTrue((run[0] / "params" / p).exists())
            self.assertTrue((FT1 / "selected/params" / p).exists())

    def test_tb_rebuild_matches_real_events_on_s75(self):
        """The console -> TensorBoard rebuild reproduces a run that kept its event file (S75) to printed precision."""
        import tb_from_console as T
        ev = glob.glob(str(REPO / "logs/speed6/17_S75/runs/*/events.out.tfevents.*"))[0]
        err = T.check(REPO / "logs/speed6/17_S75/train.log", Path(ev))
        self.assertGreater(len(err), 100)
        big = {t: e for t, e in err.items() if e > 0.05}
        self.assertEqual(big, {})

    def test_curriculum_tensorboard_continuous_through_ft1(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        f = sorted(glob.glob(str(REPO / "logs/tensorboard/curriculum/events.out.tfevents.*")))
        self.assertEqual(len(f), 1)
        ea = EventAccumulator(f[0], size_guidance={"scalars": 0})
        ea.Reload()
        steps = sorted(e.step for e in ea.Scalars("Loss/value"))
        self.assertEqual(steps, list(range(steps[-1] + 1)))            # every iteration, no gap
        st = {e.step: int(e.value) for e in ea.Scalars("Pipeline/stage")}
        ft = [s for s, v in st.items() if v == 18]                     # FT1 = stage 18
        c75 = sorted(REPO.glob("logs/convergence/C75/selected/model_*.pt"))
        if c75:   # C75 (stage 19, action-std convergence of FT1_300) follows FT1 and is the last stage
            self.assertEqual(max(st.values()), 19)
            cv = [s for s, v in st.items() if v == 19]
            self.assertEqual(min(cv) - min(ft), 301)                   # FT1 cut at model_300
            self.assertEqual(steps[-1] - min(cv), int(c75[-1].stem.split("_")[1]))   # C75 cut at its chosen checkpoint
        else:
            self.assertEqual(max(st.values()), 18)                     # FT1 the last
            self.assertEqual(steps[-1] - min(ft), 300)                 # FT1 cut at model_300


if __name__ == "__main__":
    unittest.main()
