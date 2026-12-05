"""CPU tests of the action-reduction vetoes and choice (train/branches/eval_actionreduction.py; ported from branch
`actionreduction`, + organiser step-command vetoes and the strictly-better-first choice, 2026-12-05)."""
import copy
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "eval_ar", Path(__file__).resolve().parents[1] / "train" / "branches" / "eval_actionreduction.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

START = {
    "tag": "start", "std": 1.8917, "falls_screen": 5, "falls_fresh": 4,
    "speed": {"0kg@5.5": 5.81, "0kg@7.5": 6.89, "10kg@5.5": 5.59, "10kg@7.5": 5.22},
    "obstacle": {"cruise55": 3.04, "steer4": 3.91, "stopgo": 2.17},
    "audit_pass": 273, "audit_fall_scen": [], "audit_selfc_scen": ["x"],
    "slope_falls": 0, "thigh_win5s_max": 29.9,
    "org": {"0kg@6.0": 6.29, "10kg@6.0": 5.75, "10kg@7.0": 5.69},
}


def cand(**kw):
    c = copy.deepcopy(START)
    c["std"] = 0.25
    for k, v in kw.items():
        c[k] = v
    return c


def test_identical_low_std_passes():
    assert E.vetoes(cand(), START) == []


def test_std_veto():
    assert any("std" in v for v in E.vetoes(cand(std=0.3), START))


def test_falls_limit_is_start_plus_two():
    assert E.vetoes(cand(falls_screen=7), START) == []
    assert any("falls" in v for v in E.vetoes(cand(falls_screen=8), START))


def test_speed_cell_and_mean():
    sp = dict(START["speed"]); sp["0kg@7.5"] -= 0.11
    assert any("0kg@7.5" in v for v in E.vetoes(cand(speed=sp), START))
    sp = {k: v - 0.06 for k, v in START["speed"].items()}
    vs = E.vetoes(cand(speed=sp), START)
    assert vs == [v for v in vs if "speed mean" in v] and len(vs) == 1   # -0.06 per cell: mean veto only


def test_speed_cell_fell_is_veto():
    sp = dict(START["speed"]); sp["10kg@7.5"] = None
    assert any("fell" in v for v in E.vetoes(cand(speed=sp), START))


def test_obstacle_veto():
    ob = dict(START["obstacle"]); ob["steer4"] -= 0.16
    assert any("steer4" in v for v in E.vetoes(cand(obstacle=ob), START))
    ob["steer4"] = START["obstacle"]["steer4"] - 0.14
    assert E.vetoes(cand(obstacle=ob), START) == []


def test_audit_slope_torque_vetoes():
    assert any("audit pass" in v for v in E.vetoes(cand(audit_pass=269), START))
    assert E.vetoes(cand(audit_pass=270), START) == []
    assert any("new audit falls" in v for v in E.vetoes(cand(audit_fall_scen=["a"]), START))
    assert any("self-contact" in v for v in E.vetoes(cand(audit_selfc_scen=["x", "y"]), START))
    assert E.vetoes(cand(audit_selfc_scen=[]), START) == []
    assert any("slope" in v for v in E.vetoes(cand(slope_falls=1), START))
    assert any("thigh" in v for v in E.vetoes(cand(thigh_win5s_max=30.5), START))
    assert any("errored" in v for v in E.vetoes(cand(slope_errors=["slope15_hold_0kg"]), START))


def test_choose_closest_fewest_falls_then_speed():
    sp_far = {k: v - 0.04 for k, v in START["speed"].items()}
    C = {"a": cand(falls_screen=6), "b": cand(speed=sp_far), "c": cand(), "d": cand(std=0.5)}
    best, rows = E.choose(C, START)
    assert best == "c"
    assert rows["d"]["vetoes"]
    del C["c"]
    assert E.choose(C, START)[0] == "b"   # 0 extra falls beats 1 extra fall despite a larger speed change


def test_choose_none_when_all_vetoed():
    best, rows = E.choose({"x": cand(std=0.31)}, START)
    assert best is None and rows["x"]["vetoes"]


def test_organiser_cell_and_stall():
    org = dict(START["org"]); org["0kg@6.0"] -= 0.16
    assert any("organiser 0kg@6.0" in v for v in E.vetoes(cand(org=org), START))
    org = dict(START["org"]); org["10kg@7.0"] = 0.58   # the 10 kg stall of 2026-12-05
    vs = E.vetoes(cand(org=org), START)
    assert any("stall" in v for v in vs)
    org = dict(START["org"]); org["10kg@6.0"] = None
    assert any("fell" in v for v in E.vetoes(cand(org=org), START))
    org = dict(START["org"]); org["0kg@6.0"] -= 0.14
    assert E.vetoes(cand(org=org), START) == []


def test_strictly_better_first():
    fast = {k: v + 0.05 for k, v in START["speed"].items()}
    C = {"same": cand(), "fewer_falls": cand(falls_screen=3), "faster": cand(speed=fast)}
    best, rows = E.choose(C, START)
    assert rows["fewer_falls"]["better"] and rows["faster"]["better"] and not rows["same"]["better"]
    assert best == "fewer_falls"          # most falls removed first
    del C["fewer_falls"]
    assert E.choose(C, START)[0] == "faster"
    slower_org = {k: v - 0.05 for k, v in START["org"].items()}
    C = {"same": cand(), "trade": cand(falls_screen=3, org=slower_org)}
    best, rows = E.choose(C, START)
    assert not rows["trade"]["better"] and best == "trade"   # not better -> closest rule: fewest extra falls first


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f(); n += 1
    print(f"{n} passed")
