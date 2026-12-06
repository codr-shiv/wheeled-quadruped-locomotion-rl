"""`run_pipeline.py adopt` (user 2026-11-30 16:15): the offline branch runs G (iterations 0-600) and I become the S6
fixed-mode phases S6_G / S6_I without re-training, only when they are provably the runs the orchestrator would have
launched; the adopted stage then goes through the normal gates / take_last / selection; curves stop at the phase's
last checkpoint."""
from legacy_stages import legacy  # noqa: E402  (S5 / S6 set aside 2026-11-30)
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402

RUNS = REPO / "logs/him_rsl_rl/mjlab/e2e/dhav1w"
REAL_G = RUNS / "2026-11-30_13-51-55_branch_s6_G_acs"
REAL_I = RUNS / "2026-11-30_14-52-11_branch_s6_I_thigh"
S5_WINNER = REPO / "logs/pipeline/S4/selected/model_1500.pt"


class _Patch:
    """Temporarily replace run_pipeline attributes."""

    def __init__(self, **kw):
        self.kw, self.old = kw, {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = getattr(rp, k)
            setattr(rp, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(rp, k, v)


def _fake_run(d: Path, iters, events_to=None):
    d.mkdir(parents=True)
    (d / "params").mkdir()
    for n in iters:
        (d / f"model_{n}.pt").write_bytes(f"ckpt {d.name} {n}".encode())
    if events_to is not None:
        from torch.utils.tensorboard import SummaryWriter
        w = SummaryWriter(str(d))
        for it in range(events_to + 1):
            w.add_scalar("Policy/mean_std", 1.0 + it, it)
        w.close()


class TestTruncateEvents(unittest.TestCase):
    def test_keeps_steps_up_to_cut(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "src"
            _fake_run(src, [], events_to=20)
            f = next(src.glob("events.out.tfevents.*"))
            out = Path(t) / "out"
            out.mkdir()
            rp.truncate_events(f, out / f.name, 12)
            ea = EventAccumulator(str(out))
            ea.Reload()
            steps = [e.step for e in ea.Scalars("Policy/mean_std")]
            self.assertEqual(steps, list(range(13)))


class TestAdoptedRunStage(unittest.TestCase):
    """run_stage of an adopted phase: no trainer, checkpoints after `upto` invisible, gates at 500 + last."""

    def _run(self, take_last):
        with tempfile.TemporaryDirectory() as t:
            run = Path(t) / "2026_branch_s6_G_acs"
            _fake_run(run, [0, 100, 500, 600, 650])
            P = legacy(rp.load_cfg())
            gated, frozen, selected = [], [], []

            def fake_gate(P_, tag, ckpt, n, seeds):
                gated.append(n)
                return {"iter": n, "stage": tag, "falls": 1, "runs": 72, "cruise_v": 3.9, "ckpt": str(ckpt),
                        "screen": rp.screen_of(P_, tag)}

            class NoTrainer:
                def __init__(self, *a, **k):
                    raise AssertionError("an adopted stage must not train")

            st = {"stages": {"S1": {"cap": 4.19}, "S5": {"selected": str(S5_WINNER)},
                             "S6_G": {"adopted": {"run_dir": str(run), "upto": 600, "checks": "test",
                                                  "train_log": str(run / "x.log")}}}, "events": []}
            spec = rp.stage_spec(P, "S6")
            spec["warm"] = "S5"
            with _Patch(PIPE=Path(t) / "pipe", gate=fake_gate, Trainer=NoTrainer, save_state=lambda s: None,
                        curriculum_of=lambda ck: {},
                        log=lambda s, m: None, record_provenance=lambda d: None,
                        freeze=lambda P_, st_, tag, ck: frozen.append(ck.name),
                        select=lambda P_, st_, tag, g, lat_ref=None: selected.append([x["iter"] for x in g]) or
                        {"ckpt": g[-1]["ckpt"], "iter": g[-1]["iter"], "sel_falls": 1, "sel_runs": 288,
                         "sel_cruise_v": 3.9}):
                real_sleep = time.sleep
                time.sleep = lambda s: None
                try:
                    s = rp.run_stage(P, st, "S6", cap_override=5.5, iters=601, tag="S6_G",
                                     env_extra={"XT_E2E_PHASE": "S6_G"}, take_last=take_last)
                finally:
                    time.sleep = real_sleep
            return s, sorted(gated), frozen, selected

    def test_take_last_phase(self):
        s, gated, frozen, selected = self._run(take_last=True)
        self.assertEqual(gated, [500, 600])          # 650 (after the phase's last checkpoint) is never gated
        self.assertEqual(frozen, ["model_600.pt"])   # take_last: the phase's last checkpoint, not the run's
        self.assertEqual(selected, [])
        self.assertEqual(s["status"], "done")
        self.assertTrue(s["end_reason"].startswith("iteration cap"))

    def test_selection_phase(self):
        s, gated, frozen, selected = self._run(take_last=False)
        self.assertEqual(selected, [[500, 600]])
        self.assertEqual(frozen, ["model_600.pt"])


class TestAdoptChecks(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        T = Path(self.t.name)
        self.pipe = T / "pipe"
        (self.pipe / "S5").mkdir(parents=True)
        (self.pipe / "S5" / "carried_ranges.json").write_text("{}")
        self.s5 = T / "s5_winner.pt"
        self.s5.write_bytes(b"S5 winner")
        self.run = T / "2026_branch_s6_G_acs"
        _fake_run(self.run, [0, 600])
        self.P = legacy(rp.load_cfg())
        self.P["s6_mode"] = "fixed"
        self.st = {"stages": {"S1": {"cap": 4.19}, "S5": {"selected": str(self.s5)}}, "events": []}

    def tearDown(self):
        self.t.cleanup()

    def _log(self, warm, ref, beta="0.3"):
        p = Path(self.t.name) / "train.log"
        p.write_text(f"[INFO] AnchoredPPO: beta={beta} reference={ref}\n[INFO] warm start from {warm}\n")
        return p

    def _adopt(self, log, diff=None):
        class R:
            returncode = 0
            stdout = json.dumps(diff or {"env_diff": [], "agent_diff": []})
            stderr = ""
        import subprocess
        real = subprocess.run
        subprocess.run = lambda *a, **k: R()
        try:
            with _Patch(PIPE=self.pipe, save_state=lambda s: None, log=lambda s, m: None):
                return rp.adopt(self.P, self.st, "S6_G", self.run, log)
        finally:
            subprocess.run = real

    def test_accepts_identical_run(self):
        copy = Path(self.t.name) / "copy_of_s5.pt"
        copy.write_bytes(self.s5.read_bytes())          # same bytes, other path: accepted (sha256)
        s = self._adopt(self._log(copy, self.s5))
        self.assertEqual(s["adopted"]["upto"], 600)

    def test_rejects_steps_mode(self):
        self.P["s6_mode"] = "steps"
        with self.assertRaises(SystemExit):
            self._adopt(self._log(self.s5, self.s5))

    def test_rejects_other_warm_start(self):
        other = Path(self.t.name) / "other.pt"
        other.write_bytes(b"not the S5 winner")
        with self.assertRaises(SystemExit):
            self._adopt(self._log(other, self.s5))

    def test_rejects_other_anchor_beta(self):
        with self.assertRaises(SystemExit):
            self._adopt(self._log(self.s5, self.s5, beta="0.1"))

    def test_rejects_config_diff(self):
        with self.assertRaises(SystemExit):
            self._adopt(self._log(self.s5, self.s5), diff={"env_diff": ["-x", "+y"], "agent_diff": []})

    def test_rejects_short_run(self):
        for f in self.run.glob("model_600.pt"):
            f.unlink()
        with self.assertRaises(SystemExit):
            self._adopt(self._log(self.s5, self.s5))

    def test_i_needs_g_first(self):
        with _Patch(PIPE=self.pipe):
            with self.assertRaises(SystemExit):
                rp.adopt(self.P, self.st, "S6_I", self.run, self._log(self.s5, self.s5, "0.1"))


@unittest.skipUnless((REAL_I / "params" / "env.yaml").exists() and S5_WINNER.exists(), "offline runs not on this machine")
class TestAdoptCheckReal(unittest.TestCase):
    """train/adopt_check.py on the real I run: identical with S6_I's environment, different with S6_G's (no
    thigh_drive): the check discriminates."""

    def _check(self, phase):
        import subprocess
        env = {**os.environ, "OMP_NUM_THREADS": "1", "XT_E2E_CONFIG": str(REPO / "configs/pipeline.yaml"),
               "XT_E2E_PHASE": phase, "XT_CARRY_CURRICULUM": "1", "XT_E2E_CAP": "5.5",
               "XT_E2E_CARRIED": str(REPO / "discarded_logs/pipeline_superseded_20261130_s5_s6_GI/S5/carried_ranges.json"),
               "XT_ANCHOR_BETA": "0.1", "XT_ANCHOR_CKPT": str(S5_WINNER)}   # agent.yaml records the AnchoredPPO class
        r = subprocess.run([rp.PY, str(REPO / "train/adopt_check.py"), "xTerra-Mjlab-Velocity-Dhav1w-E2E-S6", str(REAL_I),
                            "42", "mjlab/dhav1w/e2e"], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_identical_to_phase_i(self):
        d = self._check("S6_I")
        self.assertEqual((d["env_diff"], d["agent_diff"]), ([], []))

    def test_differs_from_phase_g(self):
        self.assertTrue(any("thigh_drive" in ln for ln in self._check("S6_G")["env_diff"]))


if __name__ == "__main__":
    unittest.main()
