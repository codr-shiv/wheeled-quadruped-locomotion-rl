"""WP10 pipeline on a dummy exported policy: rollouts, noise in raw units, fall definition, raw probes,
gzipped traces, goal_watch summary / results / latest / ceiling schema, curriculum-state reading.

The dummy ``final.pt`` is TorchScript with the contract's shapes ((B, 3000) -> (B, 16)), an ``actor``
submodule (the raw-probe path) and a ``reset``; it outputs zeros, so the robot holds its stance. The
``deploy.yaml`` is written here with the schema-v2 fields the evaluator reads.

    PYTHONPATH=<pytest> OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -m pytest tests/test_checks_pipeline.py -q
    XT_SLOW_TESTS=1 ...   # also runs the full goal suite end to end (about 1-2 min on 12 workers)
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("mujoco")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _check_sim as cs  # noqa: E402
import goal_watch as gw  # noqa: E402

JOINTS = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
DEFAULT_Q = [0.0, 0.65, -1.44, 0.0] * 2 + [0.0, 0.87, -1.37528, 0.0] * 2
FRAMES = 50


class _Actor(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 16, dtype=x.dtype)


class _Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = _Actor()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x)

    @torch.jit.export
    def reset(self) -> None:
        pass


def deploy_yaml(vx_max: float = 3.0) -> dict:
    actions = {}
    for leg in ("FL", "FR", "RL", "RR"):
        actions[f"Pos_{leg}"] = {"kind": "position", "joint_names": [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf")],
                                 "scale": [0.125, 0.25, 0.25], "use_default_offset": True,
                                 "clip": {f"{leg}_hip_joint": [-0.419, 0.419]}}
        actions[f"Vel_{leg}"] = {"kind": "velocity", "joint_names": [f"{leg}_wheel_joint"], "scale": [5.0],
                                 "use_default_offset": True, "clip": {f"{leg}_wheel_joint": [-45.0, 45.0]}}
    leg = lambda a, b, c, w: [a, b, c, w] * 4  # noqa: E731
    obs = [{"name": "velocity_commands", "clip": [-100.0, 100.0]},
           {"name": "base_ang_vel", "scale": 0.25, "clip": [-100.0, 100.0]},
           {"name": "projected_gravity", "clip": [-100.0, 100.0]},
           {"name": "joint_pos_rel", "clip": [-100.0, 100.0]},
           {"name": "joint_vel_rel", "scale": 0.05, "clip": [-100.0, 100.0]},
           {"name": "last_action", "clip": [-100.0, 100.0]},
           {"name": "pose_commands", "clip": [-100.0, 100.0]}]
    return {"schema_version": 2, "joint_names": JOINTS, "action_joint_order": JOINTS, "actions": actions,
            "default_joint_pos": DEFAULT_Q, "init_pos_z": 0.45,
            "stiffness": leg(40.0, 40.0, 40.0, 0.0), "damping": leg(1.0, 1.0, 1.0, 0.5),
            "effort_limit": leg(38.71, 38.71, 77.42, 14.0),
            "actuator": {"kind": leg("measured_curve", "measured_curve", "measured_curve", "dc_motor"),
                         "saturation_effort": leg(38.71, 38.71, 77.42, 14.0),
                         "velocity_limit": leg(24.3, 24.3, 12.15, 45.0)},
            "observations": obs, "policy_dt": 0.02, "decimation": 4, "sim_dt": 0.005,
            "history_size": FRAMES, "history_length": FRAMES - 1, "history_layout": "term_major_oldest_first",
            "history_backfill_first_frame": True, "num_one_step_obs": 60, "raw_action_clip": 100.0,
            "pose_command": {"nominal_height": 0.44049, "height_range": [-0.15, 0.05], "pitch_range": [-0.3, 0.3],
                             "roll_range": [-0.2, 0.2]},
            "stateful_wrapper": {"kind": "test", "vx_clip": [-2.0, vx_max]}}


@pytest.fixture(scope="module")
def export_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("export")
    torch.jit.script(_Wrapper()).save(str(d / "final.pt"))
    (d / "deploy.yaml").write_text(yaml.safe_dump(deploy_yaml()))
    y = torch.jit.load(str(d / "final.pt"))(torch.zeros(2, 60 * FRAMES))
    assert tuple(y.shape) == (2, 16)
    return d


def test_standing_rollout_no_fall_and_trace(export_dir, tmp_path):
    sc = cs.Scenario("stand", 2.0, {"kind": "const", "v": [0.0, 0.0, 0.0]})
    r = cs.run_scenario(sc, {"main": str(export_dir / "final.pt")}, trace_dir=str(tmp_path))
    assert not r["fell"] and not r["self_contact"]
    assert r["mass_kg"] == pytest.approx(22.914, abs=0.01)
    assert r["cg_h_mean"] == pytest.approx(cs.STANCE_CG_H, abs=0.04)     # CP 9.1 h0 (zero actions sag ~2.5 cm)
    tr = cs.read_trace_csv(tmp_path / "stand.csv.gz")
    assert len(tr["t"]) == 100 and "q15" in tr and "wheel_fz3" in tr
    with gzip.open(tmp_path / "stand.csv.gz", "rt") as f:
        assert f.readline().startswith("t,cmd0")


def test_payload_is_child_body_at_offset(export_dir):
    import mujoco

    sc = cs.Scenario("p", 1.0, {"kind": "const", "v": [0, 0, 0]}, payload=(10.0, 0.0, -0.07, 0.14))
    m = cs.build_model(sc)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "eval_payload")
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    assert m.body_parentid[b] == base and m.body_mass[b] == pytest.approx(10.0)
    assert np.allclose(m.body_pos[b], [0.0, -0.07, 0.14])
    plain = cs.build_model(cs.Scenario("q", 1.0, {"kind": "const", "v": [0, 0, 0]}))
    assert m.nq == plain.nq and m.nv == plain.nv and m.nu == plain.nu     # the contract's indices unchanged


class _Recorder:
    """Stands in for the TorchScript module and records what the policy sees."""

    def __init__(self):
        self.x = []

    def __call__(self, x):
        self.x.append(x.numpy().copy())
        return torch.zeros(x.shape[0], 16)


def _obs_run(export_dir, noise, gyro_bias):
    import mujoco

    rt = cs.load_runtime(str(export_dir / "final.pt"))
    rec = _Recorder()
    rt.policy = rec
    sc = cs.Scenario("n", 1.0, {"kind": "const", "v": [0, 0, 0]})
    m = cs.build_model(sc)
    cs.rollout(m, mujoco.MjData(m), rt, 1.0, lambda t: cs.cmd_at(sc.cmd, t), noise=noise, gyro_bias=gyro_bias)
    X = np.concatenate(rec.x)
    gyro = X[:, 3 * FRAMES:6 * FRAMES].reshape(-1, FRAMES, 3)[:, -1]       # newest frame, scaled by 0.25
    jvel = X[:, 25 * FRAMES:41 * FRAMES].reshape(-1, FRAMES, 16)[:, -1]   # scaled by 0.05
    return gyro, jvel


def test_noise_is_raw_units_and_2x(export_dir):
    """CP 6.1: noise is added to the RAW sensor value, before clip and scale; the noisy variant is 2x."""
    g0, v0 = _obs_run(export_dir, 0.0, 0.0)
    g2, v2 = _obs_run(export_dir, 2.0, 2.0)
    bound_g = (2 * cs.NOISE_RAW["gyro"] + 2 * cs.GYRO_BIAS) * 0.25 + np.abs(g0).max() + 1e-6
    assert np.abs(g2).max() <= bound_g
    assert np.abs(g2 - g0).max() > 0.5 * 2 * cs.NOISE_RAW["gyro"] * 0.25      # noise is there
    bound_v = 2 * cs.NOISE_RAW["jvel"] * 0.05 + np.abs(v0).max() + 1e-6
    assert np.abs(v2).max() <= bound_v                                         # not 20x (the old _ps_dr bug)
    # constant gyro bias: mean of the noisy gyro (z axis) is shifted by +2 x 0.01 rad/s (scaled)
    assert np.mean(g2[:, 2] - g0[:, 2]) == pytest.approx(2 * cs.GYRO_BIAS * 0.25, abs=0.004)


def test_fall_on_big_push(export_dir):
    sc = cs.Scenario("shove", 3.0, {"kind": "const", "v": [0, 0, 0]},
                     pushes=((0.5, 1500.0, [0.0, 1.0, 0.0], 0.4),))
    r = cs.run_scenario(sc, {"main": str(export_dir / "final.pt")})
    assert r["fell"] and r["fell_at"] is not None and r["fall_reason"]


def test_raw_probe_uses_actor_submodule(export_dir):
    rt = cs.load_runtime(str(export_dir / "final.pt"), raw=True)
    assert rt.raw_source == "actor_submodule"


def test_ground_mu_scenario_runs(export_dir):
    sc = cs.Scenario("mu", 1.0, {"kind": "const", "v": [0, 0, 1.0]}, scene="flat@mu1.6")
    r = cs.run_scenario(sc, {"main": str(export_dir / "final.pt")})
    assert not r["fell"] and "hip_abs_max_deg" in r and "leg_torque_share_p95" in r and "knee_min_m" in r


def test_run_many_parallel_and_errors(export_dir, tmp_path):
    scs = [cs.Scenario("a", 0.5, {"kind": "const", "v": [0, 0, 0]}),
           cs.Scenario("b", 0.5, {"kind": "const", "v": [1, 0, 0]}, timestep=0.010),
           cs.Scenario("bad", 0.5, {"kind": "nope"})]
    r = cs.run_many(scs, {"main": str(export_dir / "final.pt")}, workers=2, trace_dir=tmp_path, log=lambda *_: None)
    assert "error" not in r["a"] and "error" not in r["b"] and "error" in r["bad"]
    assert r["b"]["sim_dt"] == pytest.approx(0.010)
    assert (tmp_path / "a.csv.gz").exists()


# --------------------------------------------------------------------------- goal_watch schema
def _fake_goal_results(fell=(), speed0=3.0, speed10=2.5, self_contact=()):
    names = [s.name for s in gw.goal_scenarios(3.0, 2.5)]
    out = {}
    for n in names:
        out[n] = {"fell": n in fell, "self_contact": n in self_contact, "speed_best_1s": speed0 if n == "ramp_0kg" else speed10,
                  "speed_last3": 2.0, "yaw_ratio": 0.9, "vy_ratio": 0.8, "bank_deg": 1.0, "bank_target_deg": 7.0,
                  "hip_abs_max_deg": 10.0, "leg_torque_share_p95": 0.5, "knee_min_m": 0.2,
                  "min_self_clearance_m": 0.05, "mean_speed": 2.0, "stall_s": 0.0}
    return out


def test_summary_keys_documented_and_present():
    clean = _fake_goal_results(fell=("kerbs_cobs",))
    s = gw.summarize_goal(clean, clean, 3.0, 2.5, 10.0)
    keys = set(s) | set(gw.PERIODIC_KEYS)
    doc = gw.__doc__
    missing = [k for k in keys if not re.search(rf"\b{re.escape(k)}\b", doc)]
    assert not missing, f"summary keys not documented in goal_watch's schema: {missing}"
    # CP 10 stage exits need these
    for k in ("kerb_2ms_pass", "fullstick_no_fall", "speed_sweep_gives_up", "drift_pass", "top_speed_0kg",
              "top_speed_10kg", "spot_turn_ratio_2", "turn_5ms_ratio", "self_contact_any", "falls", "banks"):
        assert k in keys
    assert s["kerb_2ms_pass"] and not s["kerb_cobs_pass"] and not s["strict_no_fall"] and s["no_kerbs_no_fall"]
    assert s["falls"]["kerbs_cobs"] and s["falls_count"] == 1


def test_ramp_and_raw_never_count_as_falls():
    clean = _fake_goal_results(fell=("ramp_0kg", "raw_step_4"))
    s = gw.summarize_goal(clean, {}, 3.0, 2.5, 10.0)
    assert s["strict_no_fall"] and s["falls_count"] == 0 and s["raw_step4_fell"]


def test_finish_writes_results_latest_and_ceiling(tmp_path):
    run = tmp_path / "logs" / "2026-12-01_00-00-00_doomsday"
    goal = run / "_goal"
    run.mkdir(parents=True)
    for it, sp in ((200, 3.0), (400, 3.4), (600, 3.2), (800, 3.1)):
        clean = _fake_goal_results(speed0=sp)
        res = {"schema": gw.SCHEMA, "iteration": it, "stage": "S2", "cap_x": 3.0, "cap_obs": 2.5,
               "variants": {"clean": clean, "noisy": clean},
               "summary": gw.summarize_goal(clean, clean, 3.0, 2.5, 10.0),
               "periodic": {"drift": {"pass": it == 400}} if it % 400 == 0 else {}}
        gw.finish(res, run, goal, None, None, None, log=lambda *_: None)
    latest = json.loads((goal / "latest.json").read_text())
    assert latest["iteration"] == 800 and latest["schema"] == gw.SCHEMA
    assert "variants" not in latest and "periodic" not in latest
    assert latest["summary"]["drift_pass"] is False and latest["summary"]["drift_iteration"] == 800
    r600 = json.loads((goal / "600" / "results.json").read_text())
    assert r600["summary"]["drift_pass"] is True and r600["summary"]["drift_iteration"] == 400
    assert r600["summary"]["drift_pass_this_checkpoint"] is None
    # ceiling: best of the newest 3 (3.4 / 3.2 / 3.1), floored by best_speed's saved best (3.4) + 0.3
    val, src_it = (run / "cap_ceiling.txt").read_text().split()
    assert float(val) == pytest.approx(3.4 + gw.CEILING_MARGIN) and int(src_it) == 800
    flat = json.loads((goal / "800.json").read_text())        # what the stage machine globs
    assert flat["checks"]["drift_battery_pass"] is False and flat["checks"]["full_stick_pass"] is True
    assert json.loads((goal / "600.json").read_text())["checks"]["drift_battery_pass"] is None   # not run at 600
    assert latest["ceiling"]["source_iterations"] == [400, 600, 800]
    assert latest["best"]["improved"] == [] and latest["best"]["stop_rule"]["n"] == 2


def test_stage_machine_reads_our_files(tmp_path):
    """curriculum_machine.read_goal / read_ceiling consume the files goal_watch writes (if importable)."""
    try:
        from xterra_loco.mjlab.tasks.velocity.mdp import curriculum_machine as cm
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"stage machine not importable: {e!r}")
    run = tmp_path / "run"
    run.mkdir()
    goal = run / "_goal"
    for it, sweep in ((400, None), (800, {"gives_up": False, "confirmed_cap": 4.5})):
        clean = _fake_goal_results(speed0=4.0)
        res = {"schema": gw.SCHEMA, "iteration": it, "stage": "S4", "cap_x": 4.6, "cap_obs": 3.0,
               "variants": {"clean": clean, "noisy": clean}, "summary": gw.summarize_goal(clean, clean, 4.6, 3.0, 10.0),
               "periodic": {"drift": {"pass": True}, **({"sweep": sweep} if sweep else {})}}
        gw.finish(res, run, goal, None, None, None, log=lambda *_: None)
    g = cm.read_goal(run, 0, 1000)
    assert g["kerb_2ms_pass"] == (True, 800) and g["full_stick_pass"] == (True, 800)
    assert g["drift_battery_pass"] == (True, 800) and g["speed_sweep_no_give_up"] == (True, 800)
    assert g["speed_sweep_confirmed"] == (4.5, 800) and g["clean_top_speed"] == (4.0, 800)
    assert cm.read_ceiling(run / "cap_ceiling.txt", 800) == pytest.approx(4.3)
    assert cm.read_ceiling(run / "cap_ceiling.txt", 600) is None          # measured on a newer checkpoint


def test_censored_ramp_not_used_for_ceiling(tmp_path):
    goal = tmp_path / "_goal"
    for it, sp, cens in ((200, 4.9, True), (400, 3.0, False)):
        (goal / str(it)).mkdir(parents=True)
        (goal / str(it) / "results.json").write_text(json.dumps(
            {"iteration": it, "summary": {"top_speed_0kg": sp, "ramp_censored": cens}}))
    c = gw.ceiling_value(goal, None)
    assert c["value"] == pytest.approx(3.3) and c["source_iterations"] == [400]
    assert gw.ceiling_value(tmp_path / "_goal", 3.5)["value"] == pytest.approx(3.8)


def test_plan_suites_schedule():
    assert gw.plan_suites(200, "S2", "S2") == ["goal"]
    assert gw.plan_suites(400, "S2", "S2") == ["goal", "drift"]
    assert set(gw.plan_suites(400, "S3", "S3")) == {"goal", "drift", "battery", "selfcol"}
    assert set(gw.plan_suites(1200, "S4", "S4")) == {"goal", "drift", "battery", "selfcol", "sweep"}
    assert set(gw.plan_suites(2000, "S4", "S4")) >= {"timestep", "audit", "stress", "sweep"}
    assert set(gw.plan_suites(600, "S4", "S3")) >= {"timestep", "audit"}        # stage change
    assert "timestep" in gw.plan_suites(200, "S2", "S2", dt_check=True)


def test_read_curriculum_state(tmp_path):
    ck = tmp_path / "model_400.pt"
    torch.save({"actor_state_dict": {"w": torch.zeros(2)}, "iter": 400,
                "xt_curriculum": {"machine": {"stage": 3, "dials": {"cap_x": torch.tensor(4.2), "cap_obs": 3.0,
                                                                    "rho": 0.85}}}}, ck)
    st = gw.read_curriculum_state(ck)
    assert st["stage"] == "S4" and st["cap_x"] == pytest.approx(4.2) and st["cap_obs"] == 3.0
    assert gw.read_curriculum_state(None)["stage"] is None


def test_goal_scenarios_cover_cp_12_1():
    names = {s.name for s in gw.goal_scenarios(4.0, 3.0)}
    need = {"ramp_0kg", "ramp_10kg", "fullstick_0kg", "spot_05", "spot_2", "sideways_05", "turn_5ms_05rad",
            "kerbs_2ms_0kg", "kerbs_cobs", "course_capx", "push_moving", "push_stand", "raw_step_4", "raw_side_1",
            "raw_spot_2", "spot_mu10", "spot_mu16"}
    assert need <= names
    cobs = next(s for s in gw.goal_scenarios(4.0, 3.0) if s.name == "kerbs_cobs")
    assert cobs.cmd["v"][0] == 3.0
    raw = [s for s in gw.goal_scenarios(4.0, 3.0) if s.name.startswith("raw_")]
    assert all(s.policy == "main:raw" for s in raw)
    noisy = gw.goal_scenarios(4.0, 3.0, **gw.NOISY)
    assert all(s.noise == 2.0 and s.gyro_bias == 2.0 for s in noisy)
    assert len(gw.selfcol_scenarios()) == 10 and len(gw.battery_scenarios(4.0)) == 14


@pytest.mark.skipif(not os.environ.get("XT_SLOW_TESTS"), reason="set XT_SLOW_TESTS=1 for the end-to-end goal suite")
def test_check_final_end_to_end(export_dir, tmp_path):
    res = gw.run_checks(str(export_dir / "final.pt"), None, tmp_path, iteration=0, cap_x=None, cap_obs=None,
                        stage=None, suites=["goal"], workers=12, log=lambda *_: None)
    res = gw._finish_flat(res, tmp_path)
    s = res["summary"]
    assert s["scenario_errors"] == [] and s["top_speed_0kg"] is not None
    assert json.loads((tmp_path / "latest.json").read_text())["schema"] == gw.SCHEMA
    assert len(list(tmp_path.glob("clean/*.csv.gz"))) == len(gw.goal_scenarios(3.0, 2.5))
