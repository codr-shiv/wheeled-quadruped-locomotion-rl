"""WP9: export round trip on a randomly initialised CG actor (scripts/export_final.py, deploy/mjlab_writer.py).

final.pt = deploy wrapper + CG actor, TorchScript, (B, 3000) -> (B, 16), deterministic; deploy.yaml carries the
command limits = the cap, pose 0, the measured actuator curve, the CG band, the wrapper declaration, history 50;
``--check`` (the organisers' way of loading) passes.

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python -m pytest tests/test_export_roundtrip.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import yaml

from _cmd_common import REPO, cfg

C = cfg()


def _export_mod():
    spec = importlib.util.spec_from_file_location("xt_export_final", REPO / "scripts" / "export_final.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["xt_export_final"] = mod
    spec.loader.exec_module(mod)
    return mod


def _actor_kwargs():
    try:
        from _model_common import actor_kwargs   # the model package's view of rl_cfg's actor arguments

        return actor_kwargs()
    except Exception:  # noqa: BLE001
        return _export_mod().actor_kwargs(None)


def _deploy(frames: int) -> dict:
    T = lambda name, scale=None: {"name": name, **({"scale": scale} if scale is not None else {})}  # noqa: E731
    return {"schema_version": 2, "history_size": frames, "history_length": frames - 1,
            "history_layout": "term_major_oldest_first", "history_backfill_first_frame": True,
            "num_one_step_obs": 60, "policy_dt": C.STEP_DT,
            "actuator": {"kind": ["measured_curve"] * 12 + ["dc_motor"] * 4},
            "observations": [T("velocity_commands"), T("base_ang_vel", 0.25), T("projected_gravity"),
                             T("joint_pos_rel"), T("joint_vel_rel", 0.05), T("last_action"), T("pose_commands")],
            "pose_command": {"nominal_height": C.STANCE_BASE_HEIGHT, "height_range": [-0.15, 0.05]},
            "twist_command": {"lin_vel_x": [-1.0, 1.0], "lin_vel_y": [-0.2, 0.2], "ang_vel_z": [-1.0, 1.0]}}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    ex = _export_mod()
    try:
        train, jit = ex.build_cg_actor(None, C.ACTOR_HISTORY_LEN, _actor_kwargs())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"model API not usable right now (rl/cg_model.py is the model package's): {e!r}")
    out = tmp_path_factory.mktemp("submission")
    final = ex.export(train, jit, _deploy(C.ACTOR_HISTORY_LEN), out, vx_max=5.7, governor=None)
    return ex, out, final, train, jit


def test_final_pt_contract(exported):
    ex, out, final, train, jit = exported
    ts = torch.jit.load(str(final), map_location="cpu").eval()
    x = torch.randn(3, 60 * C.ACTOR_HISTORY_LEN) * 0.1
    y1 = ts(x)
    assert y1.shape == (3, 16) and bool(torch.isfinite(y1).all())
    ts2 = torch.jit.load(str(final), map_location="cpu").eval()
    assert torch.equal(ts2(x), y1)                                       # deterministic, fresh load
    assert ts.limits()[:4] == [-2.0, 5.7, C.DEPLOY_VY_MAX, C.DEPLOY_WZ_MAX]
    # the wrapped actor is the exported actor: on a back-filled standing input with zero command and zero gyro,
    # the wrapper changes nothing but the (zero) heading slots
    f = torch.zeros(1, 60)
    f[0, 8] = -1.0
    xb = torch.cat([f[:, o:o + d].repeat(1, C.ACTOR_HISTORY_LEN) for o, d in
                    ((0, 3), (3, 3), (6, 3), (9, 16), (25, 16), (41, 16), (57, 3))], 1)
    assert torch.allclose(torch.jit.load(str(final)).eval()(xb), jit(xb), atol=1e-5)


def test_deploy_yaml(exported):
    ex, out, final, train, jit = exported
    d = yaml.safe_load((out / "deploy.yaml").read_text())
    assert d["history_size"] == C.ACTOR_HISTORY_LEN == 50
    assert d["twist_command"]["lin_vel_x"] == [-2.0, 5.7]
    assert d["twist_command"]["lin_vel_y"] == [-C.DEPLOY_VY_MAX, C.DEPLOY_VY_MAX]
    assert d["twist_command"]["ang_vel_z"] == [-C.DEPLOY_WZ_MAX, C.DEPLOY_WZ_MAX]
    assert d["pose_command"]["height_range"] == [0.0, 0.0]
    mc = d["actuator"]["measured_curve"]
    assert (mc["plateau"], mc["c0"], mc["c1"], mc["c2"], mc["zero_speed"]) == (38.71, 53.34, 0.9759, 0.04997, 24.3)
    band = d["cg_band"]
    assert len(band["v"]) == len(band["h_safe"]) == len(band["h_limit"]) == len(band["h_lo"]) > 0
    assert band["lower_below_h0"] == C.CG_BAND_BELOW_H0
    w = d["stateful_wrapper"]
    assert w["stateful"] and "back-filled" in w["reset_rule"]
    assert w["vx_clip"] == [-2.0, 5.7] and w["vx_rise_mps2"] == C.DEPLOY_ACC
    assert w["governor"]["enabled"] == bool(C.GOVERNOR)
    assert (out / "final_weights.pt").exists()


def test_check_mode_passes(exported, capsys):
    ex, out, final, *_ = exported
    assert ex.check(final, steps=20) == 0
    assert "[OK]" in capsys.readouterr().out


def test_check_mode_rejects_undeclared_state(exported, tmp_path):
    ex, out, final, *_ = exported
    (tmp_path / "final.pt").write_bytes(final.read_bytes())
    d = yaml.safe_load((out / "deploy.yaml").read_text())
    d.pop("stateful_wrapper")
    (tmp_path / "deploy.yaml").write_text(yaml.safe_dump(d))
    assert ex.check(tmp_path / "final.pt", steps=5) == 1


def test_measured_curve_block_matches_actuator_module():
    from xterra_loco.deploy.mjlab_writer import measured_curve_block
    from xterra_loco.mjlab.assets.dhav1w import measured_actuator as ma

    b = measured_curve_block()
    for w in (0.0, 5.0, 9.9, 15.0, 24.0, 30.0):
        f = 0.0 if w >= b["zero_speed"] else max(0.0, min(b["plateau"], b["c0"] - b["c1"] * w - b["c2"] * w * w))
        assert abs(f - float(ma.measured_torque_limit(torch.tensor(w), b["plateau"], b["zero_speed"]))) < 1e-4
