"""WP2: the MuJoCo halves of scripts/calibrate_rolling.py on the CPU (short runs)."""

from __future__ import annotations

import sys

import pytest

from _env_testlib import REPO, bare_dhav1w

bare_dhav1w()
sys.path.insert(0, str(REPO / "scripts"))
import calibrate_rolling as cr  # noqa: E402

TM = cr.Timing(settle=0.5, drive=4.0, avg=1.0, coast=1.0)


def test_reference_is_the_evaluator_model():
    m = cr.reference_model(0.0, 0.0)
    assert m.opt.timestep == pytest.approx(0.0005) and m.opt.impratio == pytest.approx(100)
    g = next(i for i in range(m.ngeom) if m.geom(i).name == "FL_wheel_collision")
    assert m.geom_condim[g] == 6 and m.geom_friction[g][2] == pytest.approx(0.01)


def test_training_model_matches_training_physics():
    m = cr.training_model(0.0, 0.0)
    assert m.opt.timestep == pytest.approx(cr.C.SIM_DT)
    g = next(i for i in range(m.ngeom) if m.geom(i).name.endswith("FL_wheel_collision"))
    assert m.geom_condim[g] == 3 and m.geom_friction[g][0] == pytest.approx(0.6)


def test_locked_leg_top_speed_and_drag_effect():
    ref = cr.top_and_coast(cr.reference_model(0.0, 0.0), None, TM)
    assert 2.5 < ref["top"] < cr.C.WHEEL_FREE_SPIN_SPEED          # CP 6.4: "probably about 3.0 m/s"
    tm = cr.training_model(0.0, 0.0)
    v0 = cr.top_and_coast(tm, 0.0, TM)["top"]
    v1 = cr.top_and_coast(tm, 0.2, TM)["top"]
    assert v1 < v0 - 0.1, "more drag must lower the training top speed"
