"""Fast tests of train/eval/slope_probe.py: summarize(), argument parsing, slope geometry, and one short real rollout
of a randomly initialised stateful LSTM (deploy.yaml: tests/fixtures/deploy_lstm.yaml)."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train" / "eval"))
import slope_probe as sp  # noqa: E402

FIXTURE = REPO / "tests/fixtures/deploy_lstm.yaml"   # deploy.yaml of an LSTM export (60-d, history_size 1)


def _row(angle, scen, seed, fell, selfcol=0, vx=None, slip=None, down=None):
    return {"angle": angle, "scen": scen, "seed": seed, "fell": fell, "selfcol": selfcol, "vx_mean": vx,
            "slip_m": slip, "downhill_mps": down}


def test_summarize_groups_and_totals():
    rows = [
        _row(15, "up", 0, False, vx=5.0), _row(15, "up", 1, True, selfcol=3, vx=None),
        _row(15, "stand", 0, False, slip=0.10, down=0.02), _row(15, "stand", 1, False, slip=0.30, down=0.06),
        _row(25, "vy", 0, True, selfcol=2, slip=float("nan"), down=None),
    ]
    out = sp.summarize(rows)
    assert out["runs"] == 5 and out["falls"] == 2 and out["selfcol"] == 5
    s = out["summary"]
    assert list(s) == ["15/up", "15/stand", "25/vy"]          # angle, then scenario order
    assert s["15/up"]["falls"] == 1 and s["15/up"]["n"] == 2 and s["15/up"]["fall_rate"] == 0.5
    assert s["15/up"]["vx_mean"] == pytest.approx(5.0)          # None ignored
    assert s["15/up"]["selfcol"] == 3 and s["15/up"]["selfcol_runs"] == 1
    assert s["15/stand"]["slip_m"] == pytest.approx(0.20) and s["15/stand"]["downhill_mps"] == pytest.approx(0.04)
    assert s["25/vy"]["slip_m"] is None and s["25/vy"]["vx_mean"] is None   # NaN / None -> None
    assert sp.summarize([]) == {"summary": {}, "falls": 0, "runs": 0, "selfcol": 0}


def test_parser_defaults_and_overrides():
    a = sp.build_parser().parse_args(["p.pt"])
    assert a.angles == [15.0, 25.0] and a.seeds == 4 and a.vx == 5.5 and a.workers == 8 and a.out is None
    assert a.actuator_model == "xterra2026" and a.payload_kg == 0.0 and tuple(a.scens) == sp.SCENARIOS
    a = sp.build_parser().parse_args(["p.pt", "--angles", "10", "--seeds", "1", "--vx", "4", "--workers", "2",
                                      "--out", "x.json", "--payload-kg", "10", "--scens", "stand", "vy"])
    assert a.angles == [10.0] and a.seeds == 1 and a.vx == 4.0 and a.workers == 2 and a.out == "x.json"
    assert a.payload_kg == 10.0 and a.scens == ["stand", "vy"]
    with pytest.raises(SystemExit):
        sp.build_parser().parse_args(["p.pt", "--scens", "jump"])


def test_scenarios_and_slope_frame():
    assert sp.scenario_spec("up", 5.5) == (0.0, (5.5, 0.0, 0.0))
    assert sp.scenario_spec("down", 5.5) == (math.pi, (5.5, 0.0, 0.0))
    assert sp.scenario_spec("stand", 5.5)[1] == (0.0, 0.0, 0.0)
    assert sp.scenario_spec("vy", 5.5)[1] == (0.0, 1.0, 0.0) and sp.scenario_spec("yaw", 5.5)[1] == (0.0, 0.0, 1.5)
    R, q, up = sp.slope_frame(25.0)
    th = math.radians(25.0)
    np.testing.assert_allclose(up, [math.cos(th), 0.0, math.sin(th)], atol=1e-12)      # rises towards +x
    np.testing.assert_allclose(R @ [0, 0, 1], [-math.sin(th), 0.0, math.cos(th)], atol=1e-12)
    assert abs(float(R[:, 2] @ up)) < 1e-12 and abs(np.linalg.norm(q) - 1) < 1e-12
    assert 'quat="' in sp.slope_scene_xml(15.0)


@pytest.fixture(scope="module")
def random_lstm(tmp_path_factory):
    """A randomly initialised stateful LSTM next to the committed deploy.yaml fixture (an export of this branch)."""
    import shutil
    torch = pytest.importorskip("torch")
    d = tmp_path_factory.mktemp("slope") / "exp"
    d.mkdir()
    shutil.copy(FIXTURE, d / "deploy.yaml")
    sys.path.insert(0, str(REPO))
    from runners.policy import StatefulLSTMPolicy
    torch.manual_seed(0)
    torch.jit.script(StatefulLSTMPolicy().eval()).save(str(d / "rand.pt"))   # deploy.yaml sits next to it
    return d / "rand.pt"


def test_short_real_rollout(random_lstm):
    r = sp.run_one(str(random_lstm), 15.0, "stand", 0, duration=1.5)
    assert {"angle", "scen", "seed", "fell", "selfcol", "vx_mean", "slip_m", "downhill_mps"} <= set(r)
    assert r["angle"] == 15.0 and r["scen"] == "stand" and isinstance(r["fell"], bool)
    assert r["selfcol"] >= 0 and 0.0 < r["t_end"] <= 1.5
    if not r["fell"]:
        assert r["slip_m"] is not None and np.isfinite(r["slip_m"])
    out = sp.summarize([r])
    assert out["runs"] == 1 and "15/stand" in out["summary"]
