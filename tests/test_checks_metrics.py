"""WP10 metric functions on synthetic trajectories (no MuJoCo rollouts)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _check_sim as cs  # noqa: E402
import best_models  # noqa: E402
import drift_battery  # noqa: E402
import speed_sweep  # noqa: E402

DT = 0.02


def trace(n=500, vx=0.0, vy=0.0, wz=0.0, roll=0.0, yaw=0.0, pos=None, cmd=(1.0, 0.0, 0.0), **kw):
    t = np.arange(n) * DT
    z = np.zeros(n)

    def full(a):
        return np.asarray(a, float) if np.ndim(a) else np.full(n, float(a))

    v = np.stack([full(vx), full(vy), z], 1)
    w = np.stack([z, z, full(wz)], 1)
    rpy = np.stack([full(roll), z, full(yaw)], 1)
    if pos is None:
        pos = np.stack([np.cumsum(v[:, 0]) * DT, np.cumsum(v[:, 1]) * DT, z + 0.44], 1)
    tr = {"t": t, "cmd": np.tile(np.asarray(cmd, float), (n, 1)), "v": v, "w": w, "rpy": rpy, "pos": pos,
          "fell": False, "fell_at": None}
    tr.update(kw)
    return tr


def test_best_held_speed_ignores_after_fall():
    t = np.arange(1000) * DT
    vx = np.minimum(t * 0.5, 10)
    tr = {"fell": True, "fell_at": 10.0}
    m = cs._pre_fall_mask(t, tr)
    # best 1 s mean before fall - 0.5 s: window ending just before 9.5 s
    assert cs.best_held_speed(t, vx, m) == pytest.approx(0.5 * (9.48 - 0.49), abs=0.02)
    assert cs.best_held_speed(t, vx) == pytest.approx(0.5 * (19.98 - 0.49), abs=0.02)


def test_summarize_fall_and_ratios():
    n = 500
    tr = trace(n, vx=2.0, wz=0.8, cmd=(2.0, 0.0, 1.0))
    s = cs.summarize(tr)
    assert not s["fell"]
    assert s["yaw_ratio"] == pytest.approx(0.8)
    assert s["vx_ratio"] == pytest.approx(1.0)
    tr2 = trace(n, vx=2.0, cmd=(2.0, 0, 0), fell=True, fell_at=5.0)
    s2 = cs.summarize(tr2)
    assert s2["fell"] and s2["fell_at"] == 5.0


def test_bank_sign_left_turn_leaning_left_is_positive():
    """RR 8.1: positive roll lifts the left side; a left turn (wz > 0) banks INTO the turn with negative roll."""
    tr = trace(500, vx=5.0, wz=0.5, roll=-math.radians(6.0), cmd=(5.0, 0, 0.5))
    s = cs.summarize(tr)
    assert s["bank_deg"] == pytest.approx(6.0, abs=1e-6)
    assert s["bank_target_deg"] == pytest.approx(math.degrees(math.atan(0.9 * 2.5 / 9.81)), abs=0.01)
    tr_out = trace(500, vx=5.0, wz=0.5, roll=+math.radians(3.0), cmd=(5.0, 0, 0.5))
    assert cs.summarize(tr_out)["bank_deg"] < 0
    tr_right = trace(500, vx=5.0, wz=-0.5, roll=+math.radians(4.0), cmd=(5.0, 0, -0.5))
    assert cs.summarize(tr_right)["bank_deg"] == pytest.approx(4.0, abs=1e-6)


def test_drift_at_100m():
    n = 3000
    t = np.arange(n) * DT
    x = 4.0 * t
    y = 0.03 * x                         # 3 m sideways per 100 m
    yaw = np.full(n, math.radians(2.0))
    yaw[0] = 0.0
    pos = np.stack([x, y, np.full(n, 0.44)], 1)
    d = cs.drift_at(t, pos, yaw, 100.0)
    assert d["drift_reached"]
    assert d["drift_lateral_m"] == pytest.approx(3.0, abs=0.01)
    assert d["drift_heading_deg"] == pytest.approx(2.0, abs=1e-6)
    short = cs.drift_at(t[:500], pos[:500], yaw[:500], 100.0)
    assert not short["drift_reached"]


def test_drift_uses_initial_heading_frame():
    n = 2000
    t = np.arange(n) * DT
    h = math.radians(30)
    s = 5.0 * t
    pos = np.stack([s * math.cos(h), s * math.sin(h), np.full(n, 0.44)], 1)
    d = cs.drift_at(t, pos, np.full(n, h), 100.0)
    assert d["drift_lateral_m"] == pytest.approx(0.0, abs=1e-6) and d["drift_heading_deg"] == pytest.approx(0.0)


def test_stall_counts_crawl_not_launch():
    t = np.arange(600) * DT
    cmd = np.full_like(t, 5.0)
    vx = np.minimum(t * 3.0, 5.0)        # 3 m/s^2 launch: never a stall (settle time excluded)
    assert cs.stall_seconds(t, vx, cmd) == 0.0
    crawl = vx.copy()
    crawl[(t > 6) & (t < 8)] = 0.7        # CP 5: a 0.7 m/s crawl under a 5 m/s command is a stall
    assert cs.stall_seconds(t, crawl, cmd) == pytest.approx(2.0, abs=0.05)
    brief = vx.copy()
    brief[(t > 6) & (t < 6.5)] = 0.7      # shorter than 1 s: not a stall
    assert cs.stall_seconds(t, brief, cmd) == 0.0


def test_speed_sweep_gives_up_and_confirmed_cap():
    cap = 5.0
    cmds = speed_sweep.commands(cap)
    assert cmds == [3.0, 3.5, 4.0, 4.5, 5.0]
    assert speed_sweep.commands(4.2) == [3.0, 3.5, 4.0, 4.2]
    ok = {f"sweep_{v:.2f}": {"fell": False, "speed_last3": v - 0.1} for v in cmds}
    e = speed_sweep.evaluate(ok, cap)
    assert not e["gives_up"] and e["confirmed_cap"] == 5.0
    gu = dict(ok)
    gu["sweep_4.50"] = {"fell": False, "speed_last3": 3.6}        # more command, less speed
    e = speed_sweep.evaluate(gu, cap)
    assert e["gives_up"] and e["gives_up_at"] == 4.5 and e["confirmed_cap"] == 4.0
    noise = dict(ok)
    noise["sweep_4.50"] = {"fell": False, "speed_last3": 3.88}    # 0.02 below 3.9: noise, not giving up
    e = speed_sweep.evaluate(noise, cap)
    assert not e["gives_up"] and e["confirmed_cap"] == 5.0        # 4.5 is 0.62 off, inside the 0.63 bar
    fall = dict(ok)
    fall["sweep_4.00"] = {"fell": True, "speed_last3": 3.9}
    assert speed_sweep.evaluate(fall, cap)["confirmed_cap"] == 3.5


def test_drift_evaluate_pass_fail():
    good = {"drift_reached": True, "drift_heading_deg": 2.0, "drift_lateral_m": -3.0, "fell": False}
    res = {f"drift_{v:g}ms_{p}": dict(good) for v in drift_battery.SPEEDS for p in drift_battery.PAYLOADS}
    assert drift_battery.evaluate(res)["pass"]
    res["drift_7ms_10kg_left7"] = dict(good, drift_lateral_m=5.5)
    e = drift_battery.evaluate(res)
    assert not e["pass"] and e["worst_lateral_m"] == 5.5
    res["drift_7ms_10kg_left7"] = dict(good, drift_reached=False)
    assert not drift_battery.evaluate(res)["pass"]
    assert len(drift_battery.scenarios(cap=4.0)) == 15


def test_best_models_candidates_and_update(tmp_path):
    run = tmp_path / "logs" / "2026-12-01_00-00-00_doomsday"
    (run / "params").mkdir(parents=True)
    (run / "params" / "agent.yaml").write_text("x: 1\n")
    ck = run / "model_400.pt"
    ck.write_bytes(b"ckpt")
    ex = run / "_goal" / "400" / "export"
    ex.mkdir(parents=True)
    (ex / "final.pt").write_bytes(b"ts")
    (ex / "deploy.yaml").write_text("a: 1\n")
    s = {"top_speed_0kg": 4.0, "top_speed_10kg": 3.0, "strict_no_fall": False, "no_kerbs_no_fall": True,
         "self_contact_strict": False, "self_contact_no_kerbs": False, "fullstick_no_fall": True,
         "drift_pass_this_checkpoint": True, "push_pass": True}
    c = best_models.candidates(s)
    assert c == {"best_strict": None, "best_no_kerbs": 3.5, "best_speed": 4.0, "best_robust": 3.0}
    r = best_models.update(run, 400, s, ckpt=ck, export_dir=ex, log=lambda *_: None)
    assert sorted(r["improved"]) == ["best_no_kerbs", "best_robust", "best_speed"]
    root = run.parent / "best" / run.name
    assert (root / "best_speed" / "model_400.pt").exists() and (root / "best_speed" / "params" / "agent.yaml").exists()
    assert (root / "best_speed" / "final.pt").exists()
    # a worse check improves nothing; two of them in a row trip the stop rule
    worse = dict(s, top_speed_0kg=3.0, top_speed_10kg=2.0)
    r = best_models.update(run, 600, worse, ckpt=ck, export_dir=ex, log=lambda *_: None)
    assert r["improved"] == [] and not r["stop_rule"]["flag"]
    r = best_models.update(run, 800, worse, ckpt=ck, export_dir=ex, log=lambda *_: None)
    assert r["stop_rule"]["flag"] and r["stop_rule"]["checks_without_improvement"] == 2
    st = best_models.status(run)
    assert st["best_speed"]["iteration"] == 400


def test_row_heights_follow_cp_ranges():
    assert cs.row_height(cs.CFG.KERB_RANGE, 0) == pytest.approx(0.07)
    assert cs.row_height(cs.CFG.KERB_RANGE, 19) == pytest.approx(0.13)
    assert cs.row_height(cs.CFG.FAST_OBSTACLE_RANGE) == pytest.approx(0.04 + 0.12 * 10 / 19)


def test_cmd_specs():
    assert cs.cmd_at({"kind": "ramp", "acc": 0.5, "vmax": 10.0, "t0": 0.5}, 4.5)[0] == pytest.approx(2.0)
    assert cs.cmd_at({"kind": "ramp", "acc": 0.5, "vmax": 10.0, "t0": 0.5}, 100)[0] == pytest.approx(10.0)
    st = {"kind": "steps", "segs": [[0.0, [0, 0, 0]], [2.0, [2, 0, 0]], [6.0, [0, 0, 1]]]}
    assert list(cs.cmd_at(st, 3.0)) == [2, 0, 0] and list(cs.cmd_at(st, 7.0)) == [0, 0, 1]
    assert cs.cmd_at({"kind": "lin", "v": [4, 0, 0], "t0": 1.0, "t_ramp": 2.0}, 2.0)[0] == pytest.approx(2.0)
