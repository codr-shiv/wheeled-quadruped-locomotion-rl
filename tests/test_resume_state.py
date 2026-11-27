"""Resume round trip of everything CURRICULUM_PLAN 14 lists, through the real runner save()/load() on a fake
env and a tiny fake algorithm (CPU, no simulator): curr (incl. windows and the window in flight), the CG
band calibrator (counters, rings, history), the band table (env, actor, run file), terrain rows, optimizer
moments, adaptive learning rate, entropy halving.

    OMP_NUM_THREADS=1 /home/robotics/miniconda3/envs/dhav/bin/python tests/test_resume_state.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _curr_stub  # noqa: E402

_curr_stub.install()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.mdp import curriculum_machine as cm  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import xt_state as xt  # noqa: E402

B = 16
NAMES = ["flat", "random_rough", "kerbs"]


class Actor(nn.Linear):
    def __init__(self):
        super().__init__(3, 16)
        self.band = None
        self.output_std = torch.full((16,), 0.5)

    def set_band(self, v, h_safe, h_limit, h_lo=None):
        self.band = (list(v), list(h_safe), list(h_limit), None if h_lo is None else list(h_lo))


class FakeAlg:
    def __init__(self):
        torch.manual_seed(0)
        self.actor, self.critic = Actor(), nn.Linear(3, 1)
        self._raw_actor, self._raw_critic = self.actor, self.critic
        self.optimizer = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=1e-3)
        self.learning_rate = 1e-3
        self.entropy_coef = 0.005

    def step(self):
        loss = self.actor(torch.randn(8, 3)).pow(2).sum() + self.critic(torch.randn(8, 3)).pow(2).sum()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def get_policy(self):
        return self.actor

    def save(self):
        return {"actor_state_dict": self.actor.state_dict(), "critic_state_dict": self.critic.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict()}

    def load(self, d, load_cfg, strict):
        load_cfg = load_cfg or {"actor": True, "critic": True, "optimizer": True, "iteration": True}
        if load_cfg.get("actor"):
            self.actor.load_state_dict(d["actor_state_dict"], strict=strict)
        if load_cfg.get("critic"):
            self.critic.load_state_dict(d["critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            self.optimizer.load_state_dict(d["optimizer_state_dict"])
        return load_cfg.get("iteration", False)


def fake_env(seed: int):
    g = torch.Generator().manual_seed(seed)
    rows, cols = 20, 6
    origins = torch.rand(rows, cols, 3, generator=g)
    types = torch.randint(0, len(NAMES), (B,), generator=g)
    levels = torch.randint(0, 5, (B,), generator=g)
    terrain = SimpleNamespace(terrain_levels=levels, terrain_types=types, terrain_origins=origins,
                              env_origins=origins[levels, types].clone(),
                              cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={n: None for n in NAMES})))
    env = SimpleNamespace(num_envs=B, device="cpu", common_step_counter=24 * 4321, step_dt=0.02,
                          scene=SimpleNamespace(terrain=terrain), episode_length_buf=torch.zeros(B, dtype=torch.long))
    env.unwrapped = env
    return env


def fake_runner(env):
    from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner

    r = XTerraOnPolicyRunner.__new__(XTerraOnPolicyRunner)
    r.env, r.device, r.alg, r.cfg = env, "cpu", FakeAlg(), {"upload_model": False}
    r._xt = {"entropy_scale": 1.0, "first_update": True, "band_pushed": None, "resumed_from": None}
    r._log_dir = None
    r.current_learning_iteration = 4321
    return r


def test_full_state_round_trip():
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as cu

    with tempfile.TemporaryDirectory() as d:
        os.environ["XTERRA_CG_BAND"] = str(Path(d) / "cg_band" / "current.json")
        (Path(d) / "cg_band").mkdir()
        os.environ.pop("XT_RUN_DIR", None)
        # ---- the run before the crash
        env = fake_env(1)
        r = fake_runner(env)
        for _ in range(3):
            r.alg.step()
        r.alg.learning_rate = 3.3e-4
        for gr in r.alg.optimizer.param_groups:
            gr["lr"] = 3.3e-4
        curr = xt.curr(env)
        curr.update(stage="S3", stage_iter0=3900, cap_x=3.6, cap_y=0.4, cap_obs=2.75, rho=0.85, row_cap=7,
                    ceiling=4.75, robust_lock_released=True, pause=2, rotation=1, last_promoted="cap_obs",
                    rho_streak=1, p2_blend=1.0, p2_passed=True, p2_streak=77, decision=288,
                    wheel_placement_w=-0.42, ramp="wheel_placement", ramp_iter0=3900, entropy_halve_pending=True)
        curr["windows"] = {"cap_x": [{"x_n": 2500.0, "x_err": 300.0, "x_tgt": 8000.0}], "all": [{"eps": 900.0}]}
        s = cm._state(env)
        s["acc"][cm.ACC_INDEX["x_n"]] = 777.0
        s["acc"][cm.ACC_INDEX["falls"]] = 12.0
        cfg = cu.BandCalibCfg()
        st = cu._band_state(env, cfg, 13)
        st["steps"] += torch.rand_like(st["steps"]) * 1000
        st["falls"] += torch.rand_like(st["falls"]) * 10
        st["ring"][:, :5] = 77
        st["pos"], st["last_iter"], st["history"] = 5, 4250, [torch.linspace(0.4, 0.5, 13)]
        band = cu.cgs.band(env)
        table = {"v": [float(x) for x in band.v], "h_safe": [0.47] * 13, "h_limit": [0.53] * 13,
                 "h_lo": [0.29] * 13, "version": 3}
        band.set_table(table["v"], table["h_safe"], table["h_limit"], table["h_lo"])
        env._xt_cg_band_version = 3
        setattr(env, cu.BAND_TABLE_ATTR, dict(table))
        ck = str(Path(d) / "model_4321.pt")
        r.save(ck)
        assert not Path(ck + ".tmp").exists()
        before = {"curr": copy.deepcopy(xt.curr(env)), "levels": env.scene.terrain.terrain_levels.clone(),
                  "types": env.scene.terrain.terrain_types.clone(),
                  "calib": {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in st.items()},
                  "opt": copy.deepcopy(r.alg.optimizer.state_dict())}
        # a newer band file from abandoned iterations after the checkpoint
        Path(os.environ["XTERRA_CG_BAND"]).write_text(json.dumps({**table, "h_safe": [0.40] * 13, "version": 9}))

        # ---- a new process: fresh env and runner, then --resume
        env2 = fake_env(2)
        r2 = fake_runner(env2)
        r2.current_learning_iteration = 0
        cm._state(env2)                       # the env's construction already used the default curr
        r2.load(ck)
        c2 = xt.curr(env2)
        for k in ("stage", "stage_iter0", "cap_x", "cap_y", "cap_obs", "rho", "row_cap", "ceiling", "pause",
                  "rotation", "last_promoted", "rho_streak", "p2_blend", "p2_streak", "decision", "windows",
                  "wheel_placement_w", "ramp", "robust_lock_released"):
            assert c2[k] == before["curr"][k], (k, c2[k], before["curr"][k])
        assert c2["acc"]["x_n"] == 777.0
        s2 = cm._state(env2)
        assert float(s2["acc"][cm.ACC_INDEX["x_n"]]) == 777.0 and float(s2["acc"][cm.ACC_INDEX["falls"]]) == 12.0
        assert torch.equal(env2.scene.terrain.terrain_levels, before["levels"])
        assert torch.equal(env2.scene.terrain.terrain_types, before["types"])
        t = env2.scene.terrain
        assert torch.equal(t.env_origins, t.terrain_origins[t.terrain_levels, t.terrain_types])
        st2 = getattr(env2, cu.BAND_CALIB_ATTR)
        for k in ("steps", "falls", "ring"):
            assert torch.equal(st2[k], before["calib"][k]), k
        assert st2["pos"] == 5 and st2["last_iter"] == 4250 and torch.equal(st2["history"][0], before["calib"]["history"][0])
        b2 = cu.cgs.band(env2)
        assert torch.allclose(b2.h_safe, torch.tensor(table["h_safe"])) and env2._xt_cg_band_version == 3
        on_disk = json.loads(Path(os.environ["XTERRA_CG_BAND"]).read_text())
        assert on_disk["version"] == 3 and torch.allclose(torch.tensor(on_disk["h_safe"]), torch.tensor(table["h_safe"]))
        assert r2.alg.actor.band is not None and torch.allclose(torch.tensor(r2.alg.actor.band[1]), torch.tensor(table["h_safe"]))
        o1, o2 = before["opt"], r2.alg.optimizer.state_dict()
        for i in o1["state"]:
            for k in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(o1["state"][i][k], o2["state"][i][k])
        assert abs(r2.alg.learning_rate - 3.3e-4) < 1e-12
        assert r2._xt["entropy_scale"] == 0.5 and not c2["entropy_halve_pending"]
        assert r2.current_learning_iteration == 4321 and env2.common_step_counter == 24 * 4321


def test_lr_floor_entropy_schedule_and_noise_publish():
    from xterra_loco.mjlab.rl.runner import entropy_coef_at

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    assert abs(entropy_coef_at(0) - 0.005) < 1e-12
    assert abs(entropy_coef_at(1500) - (0.005 + 0.0012) / 2) < 1e-12
    assert abs(entropy_coef_at(3000) - 0.0012) < 1e-12 and abs(entropy_coef_at(9000) - 0.0012) < 1e-12
    env = fake_env(3)
    r = fake_runner(env)
    r._alg_update = lambda: {"loss": 0.0}
    r.alg.learning_rate = 2e-5
    r.current_learning_iteration = 1500
    r._xt_update()
    assert r.alg.learning_rate == C.LR_FLOOR and all(g["lr"] == C.LR_FLOOR for g in r.alg.optimizer.param_groups)
    assert abs(r.alg.entropy_coef - entropy_coef_at(1500)) < 1e-12
    assert env._xt_noise["it"] == 1500 and abs(env._xt_noise["std_legs"] - 0.5) < 1e-6
    r._xt_update()
    assert env._xt_noise["it"] == 1501


def test_terrain_restore_with_other_fleet_size():
    env = fake_env(4)
    r = fake_runner(env)
    terr = r._terrain_state()
    env2 = fake_env(5)
    env2.num_envs = B
    t2 = env2.scene.terrain
    t2.terrain_levels = torch.zeros(B * 2, dtype=torch.long)
    t2.terrain_types = torch.arange(B * 2) % len(NAMES)
    t2.env_origins = torch.zeros(B * 2, 3)
    fake_runner(env2)._restore_terrain(terr)
    for j, n in enumerate(NAMES):
        src = set(terr["levels"][terr["types"] == j].tolist())
        got = set(t2.terrain_levels[t2.terrain_types == j].tolist())
        assert got <= src, (n, got, src)


if __name__ == "__main__":
    raise SystemExit(_curr_stub.run_all(dict(globals())))
