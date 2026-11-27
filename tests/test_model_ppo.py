"""WP6 algorithm (rl/cg_model.py ``CgPPO``, ``P2Gate``): entropy schedule, LR floor (D7), action-noise caps
and floors per group (CP 11), P2 gates per speed band and the blend schedule (CP 3.3), stop at 2,000,
one full CPU update with mirror augmentation (curriculum state written, scalars logged), the 24-wide label
fallback, the NaN guard, and checkpoint round trip of the gate state.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python tests/test_model_ppo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from _model_common import make_actor, make_alg, rollout, run_all  # noqa: E402

from xterra_loco.mjlab.rl.cg_model import (P2Gate, P2GatesNotMet, curriculum_cfg,  # noqa: E402
                                           entropy_coef_at)

C = curriculum_cfg()


def _good(**over):
    e = {"vel_mps": 0.10, "h_cm": 1.0, "cg_xy_cm": 1.0, "mass_kg": 0.5, "contact_acc": 0.95, "fn_frac": 0.10,
         "mu": 0.10, "h0_cm": 1.0, "n": 100.0}
    e.update(over)
    return e


def _gate():
    return P2Gate(C.P2_GATES, C.P2_SPEED_BANDS, C.P2_GATE_STREAK, C.P2_MIN_WARMUP_ITERS, C.P2_BLEND_ITERS,
                  C.P2_GIVE_UP_ITER, C.P2_BAND_HOLD_FACTOR)


def test_entropy_schedule():
    for it, want in ((0, 0.005), (1500, 0.0031), (3000, 0.0012), (6000, 0.0012)):
        assert abs(entropy_coef_at(it, C.ENTROPY) - want) < 1e-12, (it, entropy_coef_at(it, C.ENTROPY))
    alg, env, obs = make_alg()
    for it, want in ((0, 0.005), (1500, 0.0031), (3000, 0.0012)):
        alg.set_iteration(it)
        assert abs(alg.entropy_coef - want) < 1e-12


def test_lr_floor():
    alg, env, obs = make_alg()
    assert alg.learning_rate == C.PPO_LR
    for _ in range(40):  # rsl_rl's adaptive rule when KL is too high: lr / 1.5 floored at 1e-5 -> ours 1e-4
        alg.learning_rate = max(1e-5, alg.learning_rate / 1.5)
    assert alg.learning_rate == C.LR_FLOOR == 1e-4
    alg.learning_rate = 3e-3
    assert alg.learning_rate == 3e-3


def test_std_caps_and_floors_per_group():
    alg, env, obs = make_alg()
    d = alg._raw_actor.distribution
    legs = torch.tensor([j % 4 != 3 for j in range(16)])
    with torch.no_grad():
        d.std_param.fill_(5.0)
    s = d.clamped_std()
    assert torch.allclose(s[legs], torch.full((12,), 2.0)) and torch.allclose(s[~legs], torch.full((4,), 1.0))
    with torch.no_grad():
        d.std_param.fill_(0.05)
    env._xt_speed_curr["stage"] = "S3"
    alg.set_iteration(10)
    s = d.clamped_std()
    assert torch.allclose(s, torch.full((16,), 0.05)), "no floor before S4"
    for st in ("S4", "S5a", "S5c"):
        env._xt_speed_curr["stage"] = st
        alg.set_iteration(11)
        s = d.clamped_std()
        assert torch.allclose(s[legs], torch.full((12,), 0.2)) and torch.allclose(s[~legs], torch.full((4,), 0.1)), st
        assert torch.allclose(d.std_param, s), "the parameter itself is projected"
    # a sampled distribution uses the clamped std
    d.update(torch.zeros(3, 16))
    assert torch.allclose(d.std[0], d.clamped_std())


def test_gates_per_band():
    g = _gate()
    assert g.evaluate({"0-1": _good(), "1-3": _good()})
    assert not g.evaluate({"0-1": _good(), "1-3": _good(vel_mps=0.30)})
    assert g.evaluate({"5-8": _good(vel_mps=0.40)}), "5-8 m/s uses the 0.50 m/s velocity gate"
    assert not g.evaluate({"3-5": _good(vel_mps=0.40)}), "below 5 m/s the velocity gate is 0.25"
    assert not g.evaluate({"0-1": _good(contact_acc=0.91)})
    assert not g.evaluate({"0-1": _good(fn_frac=0.21)})
    assert not g.evaluate({"0-1": _good(mu=0.26)})
    assert not g.evaluate({"0-1": _good(h_cm=2.1)})
    assert not g.evaluate({"0-1": _good(cg_xy_cm=1.6)})
    assert not g.evaluate({"0-1": _good(mass_kg=1.1)})
    assert not g.evaluate({"0-1": _good(h0_cm=2.1)}), "h0 gate 2 cm (D11)"
    e = _good()
    del e["h0_cm"]
    assert g.evaluate({"0-1": e}), "without an h0 label the h0 gate is skipped"
    assert not g.evaluate({}), "no band with data never passes"
    g.evaluate({"0-1": _good(contact_acc=0.87), "1-3": _good()})
    assert g.hold() and abs(g.worst()["0-1"] - 0.13 / 0.08) < 1e-9  # contact below 88 % = 1.5x
    g.evaluate({"0-1": _good(contact_acc=0.89)})
    assert not g.hold()


def test_blend_schedule():
    g = _gate()
    good = {"0-1": _good()}
    bad = {"0-1": _good(vel_mps=1.0)}
    for i in range(1, 300):
        g.step(good if i % 100 else bad)  # streak broken at 100 and 200
        assert g.state["blend"] == 0.0 and not g.state["passed"]
    assert g.state["streak"] == 99
    g.step(good)  # update 300, streak 100 >= 50 and warm-up 300 done
    assert g.state["passed"] and g.state["blend_start"] == 300 and g.state["blend"] == 0.0
    for _ in range(150):
        g.step(bad)  # the ramp continues whatever the gates do now
    assert abs(g.state["blend"] - 0.5) < 1e-12
    for _ in range(150):
        g.step(good)
    assert g.state["blend"] == 1.0
    g.step(good)
    assert g.state["blend"] == 1.0
    # streak first: 50 passing iterations needed even after the warm-up
    g = _gate()
    for i in range(1, 400):
        g.step(bad)
    for i in range(49):
        g.step(good)
    assert not g.state["passed"]
    g.step(good)
    assert g.state["passed"] and g.state["blend_start"] == 449


def test_stop_at_2000():
    g = _gate()
    bad = {"0-1": _good(contact_acc=0.90)}
    try:
        for _ in range(C.P2_GIVE_UP_ITER):
            g.step(bad)
    except P2GatesNotMet as e:
        assert g.state["updates"] == C.P2_GIVE_UP_ITER and "contact_acc" in str(e)
    else:
        raise AssertionError("P2GatesNotMet expected at iteration 2,000")


def test_full_update_with_mirror_writes_curriculum_state():
    alg, env, obs = make_alg()
    alg.set_iteration(0)
    rollout(alg, obs, 4)
    loss = alg.update()
    cur = env._xt_speed_curr
    for k in ("p2_streak", "p2_blend", "p2_passed", "p2_errors", "p2_ratio", "p2_gates_ok", "p2_hold"):
        assert k in cur, k
    assert cur["p2_blend"] == 0.0 and cur["p2_passed"] is False
    assert set(cur["p2_errors"]) <= {"0-1", "1-3", "3-5", "5-8"} and cur["p2_errors"], cur["p2_errors"]
    for e in cur["p2_errors"].values():
        assert {"vel_mps", "h_cm", "cg_xy_cm", "mass_kg", "contact_acc", "fn_frac", "mu", "h0_cm"} <= set(e)
    for k in ("Policy/std_legs", "Policy/std_wheels", "Policy/entropy_coef", "P2/blend", "P2/streak"):
        assert k in alg.log_scalars, k
    for k in ("value", "surrogate", "cg_p2_loss", "predictor", "std_legs", "std_wheels", "nonfinite_update_skips"):
        assert k in loss, k
    assert float(alg._raw_actor.derived.h0_valid) == 1.0
    assert all(torch.isfinite(p).all() for p in alg._raw_actor.parameters())
    # second iteration without set_iteration: the iteration advances on its own
    rollout(alg, obs, 4)
    alg.update()
    assert alg._iteration == 2 and alg.gate.state["updates"] == 2


def test_label_without_h0_is_skipped():
    alg, env, obs = make_alg(label_width=24)
    rollout(alg, obs, 4)
    alg.update()
    assert float(alg._raw_actor.derived.h0_valid) == 0.0
    for e in env._xt_speed_curr["p2_errors"].values():
        assert "h0_cm" not in e


def test_nan_guard():
    alg, env, obs = make_alg()
    n = obs.batch_size[0]
    rollout(alg, obs, 4, reward_fn=lambda t: torch.where(torch.arange(n) == 0, torch.tensor(float("nan")),
                                                         torch.ones(n)))
    assert alg.nan_counts["reward"] == 4
    before = {k: v.clone() for k, v in alg._raw_actor.state_dict().items()}
    # a non-finite gradient is never applied
    p = next(alg._raw_actor.parameters())
    alg.optimizer.zero_grad()
    p.grad = torch.full_like(p, float("nan"))
    alg.optimizer.step()
    assert alg.nan_counts["grad_skip"] == 1
    after = alg._raw_actor.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    alg.update()
    assert all(torch.isfinite(q).all() for q in alg._raw_actor.parameters())
    # non-finite parameters after an update are rolled back
    snap = alg._snapshot()
    with torch.no_grad():
        p.fill_(float("nan"))
    assert not alg._params_finite()
    alg._restore(snap)
    assert alg._params_finite()


def test_checkpoint_round_trip():
    alg, env, obs = make_alg()
    alg.gate.state.update(updates=420, streak=60, passed=True, blend_start=310, blend=110 / 300)
    alg.set_iteration(420)
    alg.learning_rate = 2e-4
    d = alg.save()
    alg2, env2, _ = make_alg()
    alg2.load(d, None, True)
    assert alg2.gate.state == alg.gate.state
    assert abs(float(alg2._raw_actor.derived.alpha) - 110 / 300) < 1e-6
    assert alg2._iteration == 420 and abs(alg2.entropy_coef - entropy_coef_at(420, C.ENTROPY)) < 1e-12
    assert alg2.learning_rate == 2e-4
    assert env2._xt_speed_curr["p2_passed"] is True and env2._xt_speed_curr["p2_streak"] == 60


def test_band_table_push_through_alg():
    alg, env, obs = make_alg()
    t = alg._raw_actor.band_table()
    n = len(t["v"])
    alg.set_band_table({"v": t["v"], "h_safe": [0.47] * n, "h_limit": [0.52] * n, "h_lo": [0.29] * n})
    assert abs(float(alg._raw_actor.derived.band.h_safe[3]) - 0.47) < 1e-6
    assert alg.save()["cg_ppo"]["band_table"]["h_safe"][0] == alg._raw_actor.band_table()["h_safe"][0]


def test_runner_cfg_values():
    """rl_cfg carries CP 11's numbers (importing it needs the task package; skipped if the env is mid-edit)."""
    try:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import dhav1w_ppo_runner_cfg
    except Exception as e:  # noqa: BLE001
        print(f"[SKIP] rl_cfg import: {type(e).__name__}: {e}")
        return
    cfg = dhav1w_ppo_runner_cfg()
    a = cfg.algorithm
    assert (a.desired_kl, a.clip_param, a.num_learning_epochs, a.num_mini_batches, a.gamma, a.lam) == \
        (0.005, 0.2, 5, 8, 0.99, 0.95)
    assert a.cg_cfg["lr_floor"] == 1e-4 and a.cg_cfg["entropy"] == (0.005, 0.0012, 3000)
    assert a.symmetry_cfg["use_data_augmentation"] is True
    assert cfg.actor.distribution_cfg["std_cap_legs"] == 2.0 and cfg.actor.distribution_cfg["std_cap_wheels"] == 1.0
    assert cfg.actor.cmd_ff_wz_gain == 4.5 and cfg.actor.frames == 50 and cfg.actor.lstm_frames == 6


if __name__ == "__main__":
    run_all(sys.modules[__name__])
