"""Slope machinery from the S4S work (SLOPE_PLAN.md, ported into curriculum v2 from S0): slope detection, the
slope-gated reward changes, friction coupling, terrain-level carry, pyramid incline spawn helpers, tilted-gravity
helpers. Stage wiring of the v2 ramps: tests/test_ramp_terrain.py and tests/test_e2e_v2_cfg.py."""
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
    def test_gate_score_counts_slope_falls_only_when_present(self):
        self.assertEqual(rp.gate_score({"falls": 3, "cruise_v": 4.0}), (3, -4.0))
        self.assertEqual(rp.gate_score({"falls": 3, "slope_falls": 5, "cruise_v": 4.0}), (8, -4.0))


ALLOWED = ("resume:", "load_run:", "load_checkpoint:", "acs_delta: 0.0", "acs_floor: 0.0", "slope_standing: 0.0",
           "slope_cols: !!python/tuple []", "slope_cols: []")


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

    def test_value(self):
        from types import SimpleNamespace as N
        from xterra_loco.mjlab.tasks.velocity.mdp import deploy_terms as dt
        term = dt.stand_wheel_hold.__new__(dt.stand_wheel_hold)
        term._terms = [N(_processed_actions=torch.tensor([[3.0], [3.0]])) for _ in range(4)]
        cmd = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        env = N(command_manager=N(get_command=lambda _: cmd))
        self.assertEqual(term(env).tolist(), [3.0, 0.0])   # penalised only at zero command


if __name__ == "__main__":
    unittest.main()
