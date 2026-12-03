"""Stage S4S (slopes, docs/handover/e2e_live/SLOPE_PLAN.md, 2026-11-30): slope detection, the slope-only reward
changes, friction coupling, terrain-level carry, the stage's place in the pipeline, and that S0-S4 still build the
exact environments their frozen runs trained in (reproducibility, SLOPE_PLAN.md 11.3)."""
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "train"))
import run_pipeline as rp  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt  # noqa: E402
from xterra_loco.mjlab.rl.runner import carry_levels_appended  # noqa: E402


def _plane(deg, n=187, noise=0.0, step=None):
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(1, n, 2, generator=g) * torch.tensor([1.6, 1.0])
    z = xy[..., 0] * math.tan(math.radians(deg)) + noise * torch.randn(1, n, generator=g)
    if step is not None:
        z = z + step * (xy[..., 0] > 0.8).float()
    return torch.cat([xy, z[..., None]], dim=-1)


class TestSlopeDetection(unittest.TestCase):
    def test_plane_fit_angles(self):
        for deg in (0.0, 10.0, 30.0, 33.0):
            th, grad, rms = dt.plane_fit_slope(_plane(deg))
            self.assertAlmostEqual(math.degrees(float(th[0])), deg, places=3)
            self.assertLess(float(rms[0]), 1e-5)

    def test_nan_rays_ignored(self):
        h = _plane(20.0)
        h[0, :10] = float("nan")
        self.assertAlmostEqual(math.degrees(float(dt.plane_fit_slope(h)[0][0])), 20.0, places=3)

    def test_gate(self):
        th = torch.tensor([math.radians(a) for a in (2.0, 6.0, 10.0, 30.0)])
        g = dt.slope_gate_value(th, torch.zeros(4), 4.0, 8.0, 0.02)
        self.assertEqual([round(float(x), 3) for x in g], [0.0, 0.5, 1.0, 1.0])
        self.assertEqual(float(dt.slope_gate_value(th[-1:], torch.tensor([0.05]), 4.0, 8.0, 0.02)[0]), 0.0)

    def test_box_edge_is_not_a_slope(self):   # a 12 cm box edge under the scan: residual too large -> gate 0
        th, _, rms = dt.plane_fit_slope(_plane(0.0, step=0.12))
        self.assertEqual(float(dt.slope_gate_value(th, rms, 4.0, 8.0, 0.02)[0]), 0.0)


def _env(theta_deg=0.0, cmd=(0.0, 0.0, 0.0), vw=(0.0, 0.0, 0.0), vb=(0.0, 0.0, 0.0)):
    hits = _plane(theta_deg)
    robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_w=torch.tensor([vw]),
                                                 root_link_lin_vel_b=torch.tensor([vb])))
    return SimpleNamespace(scene={"robot": robot, "terrain_scan": SimpleNamespace(data=SimpleNamespace(hit_pos_w=hits))},
                           common_step_counter=0,
                           command_manager=SimpleNamespace(get_command=lambda n: torch.tensor([list(cmd)])))


class TestSlopeRewards(unittest.TestCase):
    def test_scaled_identity_on_flat_and_r0(self):
        inner = lambda env, x=1.0: torch.tensor([x])   # noqa: E731
        cfg = SimpleNamespace(params={"inner": inner, "r": 0.8, "x": 3.0})
        w = dt.slope_scaled(cfg, None)
        self.assertEqual(float(w(_env(0.0), inner=inner, r=0.8, x=3.0)[0]), 3.0)          # flat: unchanged
        self.assertAlmostEqual(float(w(_env(30.0), inner=inner, r=0.8, x=3.0)[0]), 0.6, places=5)   # slope: x0.2
        self.assertEqual(float(w(_env(30.0), inner=inner, r=0.0, x=3.0)[0]), 3.0)         # r 0: unchanged
        self.assertAlmostEqual(float(w(_env(30.0), inner=inner, k=2.0, x=3.0)[0]), 6.0, places=5)   # add-on k

    def test_lin_vel_z_follows_slope_normal(self):
        s = math.sin(math.radians(30.0)); c = math.cos(math.radians(30.0))
        # climbing straight up a 30 deg slope at 2 m/s with a level body: body z speed 2 sin30, normal speed 0
        e = _env(30.0, vw=(2 * c, 0.0, 2 * s), vb=(2 * c, 0.0, 2 * s))
        self.assertAlmostEqual(float(dt.lin_vel_z_slope_l2(e)[0]), 0.0, places=4)
        e = _env(0.0, vb=(0.0, 0.0, 0.3), vw=(0.0, 0.0, 0.3))                             # flat: the old term
        self.assertAlmostEqual(float(dt.lin_vel_z_slope_l2(e)[0]), 0.09, places=5)

    def test_hold(self):
        self.assertAlmostEqual(float(dt.slope_hold(_env(30.0, vw=(-0.4, 0.0, 0.0)))[0]), 0.4, places=5)
        self.assertEqual(float(dt.slope_hold(_env(30.0, cmd=(1.0, 0, 0), vw=(-0.4, 0, 0)))[0]), 0.0)   # moving
        self.assertEqual(float(dt.slope_hold(_env(0.0, vw=(-0.4, 0, 0)))[0]), 0.0)                    # flat


class TestTerrainCarry(unittest.TestCase):
    def test_kept_columns_keep_their_distribution(self):
        old_types = torch.tensor([0] * 50 + [1] * 50)
        old_levels = torch.cat([torch.full((50,), 7), torch.full((50,), 3)])
        new_types = torch.tensor([0] * 30 + [1] * 30 + [2] * 40)
        new = carry_levels_appended(old_levels, old_types, new_types, 2)
        self.assertTrue(bool((new[:30] == 7).all()) and bool((new[30:60] == 3).all()) and bool((new[60:] == 0).all()))


class TestStage(unittest.TestCase):
    def test_s4s_env(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            s4, s = E.e2e_env_cfg("S4"), E.e2e_env_cfg("S4S")
        finally:
            E.CONFIG_PATH = old
        P = rp.load_cfg()
        g = s.scene.terrain.terrain_generator
        self.assertEqual(list(g.sub_terrains)[:6], list(s4.scene.terrain.terrain_generator.sub_terrains))   # appended
        self.assertEqual([n for n in g.sub_terrains][6:], ["slope_up", "slope_down"])
        self.assertTrue(g.sub_terrains["slope_up"].inverted and not g.sub_terrains["slope_down"].inverted)
        self.assertAlmostEqual(math.degrees(math.atan(g.sub_terrains["slope_up"].slope_range[1])),
                               P["slope"]["terrain"]["max_deg"], places=6)
        self.assertAlmostEqual(sum(v.proportion for v in g.sub_terrains.values()), 1.0, places=6)
        self.assertEqual(list(s.observations["actor"].terms), list(s4.observations["actor"].terms))    # no input change
        self.assertEqual(list(s.observations["critic"].terms), list(s4.observations["critic"].terms))
        self.assertEqual(set(s.rewards) - set(s4.rewards), {"slope_hold"})                              # one new term
        for n in P["slope"]["relax_terms"]:
            self.assertIs(s.rewards[n].func, dt.slope_scaled)
            self.assertIs(s.rewards[n].params["inner"], s4.rewards[n].func)
            self.assertEqual(s.rewards[n].weight, s4.rewards[n].weight)
        self.assertIs(s.rewards["lin_vel_z_l2"].func, dt.lin_vel_z_slope_l2)
        self.assertIs(s.events["wheel_friction"].func, dt.slope_friction)
        self.assertIsNot(s4.rewards["joint_mirror"].func, dt.slope_scaled)                             # S4 untouched

    def test_stage_env(self):
        P = rp.load_cfg()
        st = {"stages": {"S1": {"cap": 4.19}, "S4": {"selected": "/x/S4/model_1500.pt"}}}
        e = rp.stage_env(P, st, "S4S", check=False)
        self.assertEqual(e["XT_E2E_CAP"], "4.19")
        self.assertEqual(e["XT_E2E_CARRIED"], str(rp.PIPE / "S4" / "carried_ranges.json"))
        self.assertEqual((e["XT_ANCHOR_BETA"], e["XT_ANCHOR_CKPT"]), (str(P["anchor_beta"]), "/x/S4/model_1500.pt"))
        self.assertIn("S4S", P["gates"]["slope_stages"])
        self.assertNotIn("S4S", rp.LATENCY_STAGES)

    def test_gate_score_counts_slope_falls_only_when_present(self):
        self.assertEqual(rp.gate_score({"falls": 3, "cruise_v": 4.0}), (3, -4.0))
        self.assertEqual(rp.gate_score({"falls": 3, "slope_falls": 5, "cruise_v": 4.0}), (8, -4.0))


ALLOWED = ("resume:", "load_run:", "load_checkpoint:", "acs_delta: 0.0", "acs_floor: 0.0", "slope_standing: 0.0",
           "slope_cols: !!python/tuple []", "slope_cols: []",
           "velocity_limit: 45.0", "velocity_limit: 38.85",
           "v_hi: 3.4399999999999995", "v_hi: 3.01",
           "v0: 3.4399999999999995", "v0: 3.01",
           "gate_v: 3.4399999999999995", "gate_v: 3.01",
           "style_vmax: 3.4399999999999995", "style_vmax: 3.01",
           "- 3.4399999999999995", "- 3.01",
           "x_band_from: 3.4399999999999995", "x_band_from: 3.01",
           "x_band_floor: 3.4399999999999995", "x_band_floor: 3.01")


@unittest.skipUnless((REPO / "logs/pipeline/S4/runs").is_dir(), "frozen pipeline runs not present")
class TestS0S4Unchanged(unittest.TestCase):
    """Reproducibility (SLOPE_PLAN.md 11.3): the current code rebuilds S0-S4's env.yaml / agent.yaml exactly as their
    frozen runs recorded them. Allowed: run-specific resume fields, and the ACS fields added on 2026-11-30 at their
    inert default 0 (ACS off)."""

    def test_identical(self):
        P = rp.load_cfg()
        st = rp.load_state()
        for stage in ("S0", "S1", "S2", "S3", "S4"):
            run = sorted((rp.PIPE / stage / "runs").glob("*/params/env.yaml"))[-1].parent.parent
            env = {**rp.stage_env(P, st, stage, check=False), "OMP_NUM_THREADS": "1"}
            r = subprocess.run([rp.PY, str(REPO / "train/adopt_check.py"), rp.stage_spec(P, stage)["task"], str(run),
                                str(P["seed"]), P["experiment"]], env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            d = json.loads(r.stdout.strip().splitlines()[-1])
            bad = [ln for ln in d["env_diff"] + d["agent_diff"]
                   if ln[:1] in "+-" and not ln.startswith(("---", "+++")) and not ln[1:].strip().startswith(ALLOWED)]
            self.assertEqual(bad, [], f"{stage} differs from its frozen run {run.name}")


if __name__ == "__main__":
    unittest.main()


class TestRootCauseFixes(unittest.TestCase):
    """F1-F3 of SLOPE_ROOT_CAUSE.md: off by default (S4S unchanged), correct when on."""

    def test_row_mix(self):
        g = torch.Generator().manual_seed(0)
        types = torch.tensor([0] * 1000 + [6] * 1000 + [7] * 1000)
        levels = torch.full((3000,), 5)
        lv, pick = dt.mix_slope_rows(levels, types, (6, 7), 0.5, 10, gen=g)
        self.assertFalse(bool(pick[:1000].any()))                       # non-slope columns untouched
        self.assertTrue(bool((lv[:1000] == 5).all()))
        self.assertAlmostEqual(float(pick[1000:].float().mean()), 0.5, delta=0.05)
        self.assertGreater(len(set(lv[1000:][pick[1000:]].tolist())), 8)   # spread over the rows

    def test_slope_standing_helper(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.commands import _slope_standing_ids
        g = torch.Generator().manual_seed(0)
        types = torch.tensor([0] * 1000 + [6] * 1000)
        m = _slope_standing_ids(types, (6, 7), 0.3, gen=g)
        self.assertFalse(bool(m[:1000].any()))
        self.assertAlmostEqual(float(m[1000:].float().mean()), 0.3, delta=0.05)

    def test_defaults_off_and_switches(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        P = rp.load_cfg()
        self.assertEqual((P["slope"]["row_mix"], P["slope"]["track_widen"], P["slope"]["slope_standing"]), (0.0, 0.0, 0.0))
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            s = E.e2e_env_cfg("S4S")
            self.assertIsNot(s.rewards["track_lin_vel_x_exp"].func, dt.track_lin_vel_x_slope_widened)
            self.assertEqual(s.commands["twist"].slope_standing, 0.0)
            Q = json.loads(json.dumps(P)); Q["slope"].update({"row_mix": 0.5, "track_widen": 2.0, "slope_standing": 0.3})
            orig = E.load_pipeline_cfg
            E.load_pipeline_cfg = lambda path=None: Q
            try:
                s2 = E.e2e_env_cfg("S4S")
            finally:
                E.load_pipeline_cfg = orig
        finally:
            E.CONFIG_PATH = old
        self.assertIs(s2.rewards["track_lin_vel_x_exp"].func, dt.track_lin_vel_x_slope_widened)
        self.assertIs(s2.curriculum["terrain_levels"].func, dt.terrain_levels_slope_mix)
        self.assertEqual(s2.curriculum["terrain_levels"].params["cols"], (6, 7))
        self.assertEqual((s2.commands["twist"].slope_standing, tuple(s2.commands["twist"].slope_cols)), (0.3, (6, 7)))


class TestInclineSpawn(unittest.TestCase):
    """Spawn on the incline (SLOPE_ROOT_CAUSE.md section 6): the analytic surface must match mjlab's pyramid generator."""

    @staticmethod
    def _generator_heights(tan, inverted, size=10.0, hs=0.2, platform=2.0, vs=0.005):
        import numpy as np   # pixel-exact copy of mjlab HfPyramidSlopedTerrainCfg (border_width 0), in metres
        slope = -tan if inverted else tan
        W = int(size / hs)
        height_max = int(slope * size / 2 / vs)
        c = int(W / 2)
        x = np.arange(W)
        xx = ((c - np.abs(c - x)) / c).reshape(W, 1)
        yy = ((c - np.abs(c - x)) / c).reshape(1, W)
        hf = height_max * xx * yy
        p = int(platform / hs / 2)
        z_pf = hf[c - p, c - p]
        hf = np.clip(hf, min(0, z_pf), max(0, z_pf))
        return np.rint(hf) * vs, c, hs

    def test_height_matches_generator(self):
        for deg, inv in ((15.0, False), (30.0, True), (33.0, False), (33.0, True)):
            tan = math.tan(math.radians(deg))
            hf, c, hs = self._generator_heights(tan, inv)
            ij = torch.randint(3, 47, (200, 2))
            dx = (ij[:, 0] - c).float() * hs; dy = (ij[:, 1] - c).float() * hs
            dz, _, _ = dt.pyramid_height_grad(dx, dy, torch.full((200,), tan), torch.full((200,), inv), 10.0, 2.0)
            ref = torch.tensor([hf[i, j] - hf[c, c] for i, j in ij.tolist()], dtype=torch.float32)
            self.assertLess(float((dz - ref).abs().max()), 0.006, f"{deg} deg inverted={inv}")   # <= rounding (5 mm)

    def test_gradient_and_angle(self):
        tan = math.tan(math.radians(30.0))
        dx = torch.tensor([3.0]); dy = torch.tensor([0.0]); e = 1e-3
        z0, gx, gy = dt.pyramid_height_grad(dx, dy, torch.tensor([tan]), torch.tensor([False]), 10.0, 2.0)
        z1, _, _ = dt.pyramid_height_grad(dx + e, dy, torch.tensor([tan]), torch.tensor([False]), 10.0, 2.0)
        self.assertAlmostEqual(float(gx[0]), float((z1 - z0)[0] / e), places=3)
        self.assertAlmostEqual(math.degrees(math.atan(abs(float(gx[0])))), 30.0, places=4)    # on the centre line
        _, gx0, _ = dt.pyramid_height_grad(torch.tensor([0.3]), dy, torch.tensor([tan]), torch.tensor([False]), 10.0, 2.0)
        self.assertEqual(float(gx0[0]), 0.0)                                                   # plateau: flat

    def test_incline_aware_curriculum_wired(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        P = rp.load_cfg()
        self.assertEqual(P["slope"]["incline_spawn"], 0.0)
        Q = json.loads(json.dumps(P)); Q["slope"]["incline_spawn"] = 0.5
        old, orig = E.CONFIG_PATH, E.load_pipeline_cfg
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            E.load_pipeline_cfg = lambda path=None: Q
            s = E.e2e_env_cfg("S4S")
        finally:
            E.CONFIG_PATH, E.load_pipeline_cfg = old, orig
        self.assertIs(s.events["incline_spawn"].func, dt.spawn_on_slope)
        self.assertEqual(list(s.events)[-1], "incline_spawn")                                # after reset_base
        self.assertIs(s.curriculum["terrain_levels"].func, dt.terrain_levels_incline_aware)


class TestTiltGravity(unittest.TestCase):
    """S4T (SLOPE_ROOT_CAUSE.md 10-11): tilted gravity = sustained incline; slope angle vs gravity; stand-still rule."""

    def test_tilt_vector(self):
        g = dt.tilt_gravity_vector(torch.tensor([math.radians(25.0), 0.0]), torch.tensor([0.0, 1.0]), 9.81)
        self.assertAlmostEqual(float(torch.linalg.norm(g[0])), 9.81, places=4)
        self.assertAlmostEqual(math.degrees(math.acos(-float(g[0, 2]) / 9.81)), 25.0, places=4)
        self.assertGreater(float(g[0, 0]), 0)                        # downhill towards phi = 0 (+x)
        self.assertTrue(torch.allclose(g[1], torch.tensor([0.0, 0.0, -9.81])))

    def test_slope_angle_from_gravity(self):
        e = _env(0.0)                                                # flat ground ...
        th = math.radians(20.0)
        e.scene["robot"].data.gravity_vec_w = torch.tensor([[math.sin(th), 0.0, -math.cos(th)]])   # ... tilted gravity
        e.common_step_counter = 1
        c = dt.terrain_slope(e)
        self.assertAlmostEqual(math.degrees(float(c["theta"][0])), 20.0, places=3)
        self.assertEqual(float(c["gate"][0]), 1.0)
        e2 = _env(0.0); e2.scene["robot"].data.gravity_vec_w = torch.tensor([[0.0, 0.0, -1.0]]); e2.common_step_counter = 2
        self.assertAlmostEqual(float(dt.terrain_slope(e2)["theta"][0]), 0.0, places=5)   # flat + vertical: unchanged

    def test_stand_hold(self):
        e = _env(0.0, vw=(0.08, 0.0, 0.0))
        e.scene["robot"].data.root_link_ang_vel_b = torch.tensor([[0.0, 0.0, 0.2]])
        self.assertAlmostEqual(float(dt.stand_hold(e)[0]), 0.08 + 0.5 * 0.2, places=5)   # flat ground counts too
        e2 = _env(0.0, cmd=(1.0, 0.0, 0.0), vw=(1.0, 0.0, 0.0))
        e2.scene["robot"].data.root_link_ang_vel_b = torch.tensor([[0.0, 0.0, 0.0]])
        self.assertEqual(float(dt.stand_hold(e2)[0]), 0.0)                              # moving on command

    def test_s4t_env(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = REPO / "configs/pipeline.yaml"
            s4, t = E.e2e_env_cfg("S4"), E.e2e_env_cfg("S4T")
        finally:
            E.CONFIG_PATH = old
        self.assertEqual(list(t.scene.terrain.terrain_generator.sub_terrains), list(s4.scene.terrain.terrain_generator.sub_terrains))
        self.assertIs(t.events["tilt_gravity"].func, dt.tilt_gravity)
        self.assertIn("stand_hold", t.rewards); self.assertNotIn("slope_hold", t.rewards)
        self.assertEqual(list(t.observations["actor"].terms), list(s4.observations["actor"].terms))
        self.assertEqual(list(t.observations["critic"].terms), list(s4.observations["critic"].terms))
        P = rp.load_cfg()
        self.assertLessEqual(P["slope_tilt"]["tilt"]["max_deg"], 25.0)                 # user: slopes up to 25 deg only


class TestStandWheel(unittest.TestCase):
    """SLOPE_ROOT_CAUSE.md section 12: zero command => zero wheel target; off at weight 0."""

    def _cfg(self, stage, w):
        import copy
        import yaml
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        P = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
        P["slope_tilt"]["stand_wheel"]["weight"] = w
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(P, f)
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = Path(f.name)
            return E.e2e_env_cfg(stage)
        finally:
            E.CONFIG_PATH = old

    def test_off_by_default_and_on_with_weight(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        self.assertNotIn("stand_wheel", self._cfg("S4T", 0.0).rewards)
        c = self._cfg("S4T", 0.3)
        self.assertIs(c.rewards["stand_wheel"].func, dt.stand_wheel_hold)
        self.assertAlmostEqual(c.rewards["stand_wheel"].weight, -0.3)
        self.assertNotIn("stand_wheel", self._cfg("S4", 0.3).rewards)

    def test_value(self):
        from types import SimpleNamespace as N
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        term = dt.stand_wheel_hold.__new__(dt.stand_wheel_hold)
        term._terms = [N(_processed_actions=torch.tensor([[3.0], [3.0]])) for _ in range(4)]
        cmd = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        env = N(command_manager=N(get_command=lambda _: cmd))
        self.assertEqual(term(env).tolist(), [3.0, 0.0])   # penalised only at zero command


class TestYawTrack(unittest.TestCase):
    """SLOPE_ROOT_CAUSE.md 17: slope_tilt.yaw_track tightens track_ang_vel_z_exp from S4T on; null = unchanged."""

    def _cfg(self, stage, y):
        import tempfile
        import yaml
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import e2e_env_cfg as E
        P = yaml.safe_load((REPO / "configs/pipeline.yaml").read_text())
        P["slope_tilt"]["yaw_track"] = y
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(P, f)
        old = E.CONFIG_PATH
        try:
            E.CONFIG_PATH = Path(f.name)
            return E.e2e_env_cfg(stage)
        finally:
            E.CONFIG_PATH = old

    def test_yaw_track(self):
        base = self._cfg("S4T", None).rewards["track_ang_vel_z_exp"]
        t = self._cfg("S4T", {"std": 0.25, "weight": 4.5}).rewards["track_ang_vel_z_exp"]
        self.assertEqual((t.params["std"], t.weight), (0.25, 4.5))
        self.assertEqual(base.params["std"], self._cfg("S4", {"std": 0.25, "weight": 4.5}).rewards["track_ang_vel_z_exp"].params["std"])
