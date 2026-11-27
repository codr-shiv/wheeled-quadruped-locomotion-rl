"""scripts/train_doomsday.sh --dry-run: picks the newest checkpoint that loads, skips a truncated one, shows
the stage / caps it continues from, honours an S5 revert, and starts fresh in an empty run folder.

    OMP_NUM_THREADS=1 /home/robotics/miniconda3/envs/dhav/bin/python tests/test_resume_launcher.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "train_doomsday.sh"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _curr_stub  # noqa: E402


def _ckpt(path: Path, it: int, stage: str, cap_x: float) -> None:
    curr = {"stage": stage, "stage_iter0": 100, "cap_x": cap_x, "cap_y": 0.4, "cap_obs": 2.5, "rho": 0.8,
            "row_cap": 5, "p2_blend": 1.0, "ceiling": 4.25, "frozen": False, "decision": 42}
    torch.save({"actor_state_dict": {"w": torch.zeros(2)}, "iter": it, "infos": {},
                "xt_curriculum": {"_xt_speed_curr": curr}, "xt_terrain": {"levels": torch.full((8,), 3)},
                "xt_runner": {"learning_rate": 2.5e-4}}, path)


def _dry(root: Path, run: str, **env) -> str:
    e = dict(os.environ, ROOT=str(root), RUN_NAME=run, PY=sys.executable, GOAL="0", TB="0", **env)
    p = subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=REPO, env=e, capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def test_dry_run_picks_newest_valid_checkpoint_and_skips_corrupt():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "r1"
        run.mkdir()
        _ckpt(run / "model_100.pt", 100, "S2", 2.0)
        _ckpt(run / "model_200.pt", 200, "S3", 3.4)
        good = (run / "model_200.pt").read_bytes()
        (run / "model_300.pt").write_bytes(good[: len(good) // 3])       # truncated by a crash
        (run / "model_400.pt.tmp").write_bytes(b"partial")               # interrupted atomic save
        out = _dry(Path(d), "r1", TARGET="1000")
        assert "RESUME from model_200.pt (iteration 200, +800 iterations)" in out, out
        assert "model_300.pt" in out and "skipped" in out, out
        assert "stage S3" in out and "c_x 3.40" in out and "rho 0.800" in out and "row cap 5" in out, out
        assert "--resume_checkpoint model_200.pt" in out and "--max_iterations 800" in out, out
        assert "dry run: nothing started" in out


def test_dry_run_fresh_and_calibration_refusal():
    with tempfile.TemporaryDirectory() as d:
        out = _dry(Path(d), "new", TARGET="20000")
        assert "FRESH start" in out and "--resume_checkpoint" not in out, out
        if not (REPO / "calibration" / "rolling.json").exists():
            assert "would REFUSE" in out, out
            out = _dry(Path(d), "new", TARGET="20000", ALLOW_UNCALIBRATED="1")
            assert "would REFUSE" not in out, out


def test_dry_run_s5_revert_goes_back_and_skips():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "r2"
        run.mkdir()
        _ckpt(run / "model_9000.pt", 9000, "S5a", 4.8)
        _ckpt(run / "model_9600.pt", 9600, "S5b", 4.8)
        (run / "_s5_revert.json").write_text(json.dumps({"failed_stage": "S5b", "back_to_iteration": 9100,
                                                          "reason": "falls 0.12"}))
        out = _dry(Path(d), "r2", TARGET="20000")
        assert "RESUME from model_9000.pt" in out and "S5 steps skipped: S5b" in out, out
        assert (run / "_s5_revert.json").exists()                         # a dry run consumes nothing


if __name__ == "__main__":
    raise SystemExit(_curr_stub.run_all(dict(globals())))
