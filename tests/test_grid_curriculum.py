"""Unit tests for the grid curriculum. Needs no simulator or GPU.

    python -m unittest tests.test_grid_curriculum -v
"""

import dataclasses
import unittest

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.grid_curriculum_cfg import (
    GridCurriculumCfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.grid_curriculum import (
    BestPolicyTracker,
    CommandGrid,
)


def make_grid(**overrides):
    return CommandGrid(dataclasses.replace(GridCurriculumCfg(), **overrides))


def frontier_episodes(grid, n, score):
    commands = torch.zeros(n, 3)
    commands[:, 0] = grid.active[0, 1]
    full = torch.full((n,), float(score))
    yes = torch.ones(n, dtype=torch.bool)
    return commands, full, full, yes, yes


class GeometryTests(unittest.TestCase):
    def test_paper_default_is_4000_bins(self):
        self.assertEqual(make_grid().num_bins, 4000)

    def test_bin_index_matches_bin_bounds(self):
        grid = make_grid()
        commands = grid.limits[:, 0] + torch.rand(500, 3) * (
            grid.limits[:, 1] - grid.limits[:, 0]
        )
        idx = grid.bin_index(commands)
        self.assertTrue((commands >= grid.bin_lo[idx] - 1e-5).all())
        self.assertTrue((commands <= grid.bin_hi[idx] + 1e-5).all())

    def test_upper_limit_stays_in_last_bin(self):
        grid = make_grid()
        top = grid.limits[:, 1].unsqueeze(0)
        self.assertEqual(int(grid.bin_index(top)), grid.num_bins - 1)

    def test_start_outside_limits_is_rejected(self):
        with self.assertRaises(ValueError):
            make_grid(x_start=(-1.0, 9.0))


class SamplingTests(unittest.TestCase):
    def test_commands_stay_inside_active_range(self):
        grid = make_grid()
        commands, _ = grid.sample(5000)
        self.assertTrue((commands >= grid.active[:, 0] - 1e-5).all())
        self.assertTrue((commands <= grid.active[:, 1] + 1e-5).all())

    def test_frontier_is_straight_and_at_top_speed(self):
        grid = make_grid(frontier_frac=1.0, uniform_frac=0.0)
        commands, is_frontier = grid.sample(1000)
        self.assertTrue(is_frontier.all())
        self.assertTrue((commands[:, 1:] == 0).all())
        top = grid.active[0, 1]
        self.assertTrue((commands[:, 0] >= top - grid.cfg.frontier_band - 1e-5).all())
        self.assertTrue((commands[:, 0] <= top + 1e-5).all())

    def test_lane_shares_match_config(self):
        grid = make_grid(frontier_frac=0.3, uniform_frac=0.1)
        _, is_frontier = grid.sample(50_000)
        self.assertAlmostEqual(is_frontier.float().mean().item(), 0.3, delta=0.02)

    def test_weights_steer_sampling(self):
        grid = make_grid(frontier_frac=0.0, uniform_frac=0.0, epsilon=1e-6)
        target = int(grid.eligible().nonzero()[7])
        grid.weights[:] = 0.0
        grid.weights[target] = 1.0
        commands, _ = grid.sample(2000)
        # Not exactly 1.0: epsilon deliberately keeps every bin reachable.
        share = (grid.bin_index(commands) == target).float().mean()
        self.assertGreater(share, 0.98)


class ExpansionTests(unittest.TestCase):
    def test_good_tracking_raises_top_speed(self):
        grid = make_grid(gate_min_episodes=10)
        moved = grid.observe(*frontier_episodes(grid, 10, 0.9))
        self.assertIn("x_hi", moved)
        self.assertAlmostEqual(float(grid.active[0, 1]), 1.25)

    def test_poor_tracking_holds_top_speed(self):
        grid = make_grid(gate_min_episodes=10)
        self.assertEqual(grid.observe(*frontier_episodes(grid, 10, 0.2)), [])
        self.assertAlmostEqual(float(grid.active[0, 1]), 1.0)

    def test_gate_waits_for_enough_episodes(self):
        grid = make_grid(gate_min_episodes=10)
        self.assertEqual(grid.observe(*frontier_episodes(grid, 9, 0.9)), [])

    def test_excluded_terrain_does_not_count(self):
        grid = make_grid(gate_min_episodes=10)
        commands, r_lin, r_ang, frontier, _ = frontier_episodes(grid, 50, 0.9)
        none = torch.zeros(50, dtype=torch.bool)
        self.assertEqual(grid.observe(commands, r_lin, r_ang, frontier, none), [])

    def test_range_never_passes_hard_limit(self):
        grid = make_grid(gate_min_episodes=1)
        for _ in range(100):
            grid.observe(*frontier_episodes(grid, 1, 0.9))
        self.assertAlmostEqual(float(grid.active[0, 1]), grid.cfg.x_limit[1])

    def test_episodes_from_before_an_expansion_cannot_expand_again(self):
        """Regression: x_hi once ran 1 -> 4 m/s on one batch's still-running episodes."""
        grid = make_grid(gate_min_episodes=10)
        stale = frontier_episodes(grid, 10, 0.9)
        self.assertIn("x_hi", grid.observe(*stale))
        for _ in range(20):
            self.assertEqual(grid.observe(*stale), [])
        self.assertAlmostEqual(float(grid.active[0, 1]), 1.25)

    def _x_hi_batch(self, grid, n, score, reached_ratio=1.0, falls=0):
        commands, r_lin, r_ang, frontier, gate = frontier_episodes(grid, n, score)
        fell = torch.zeros(n, dtype=torch.bool)
        fell[:falls] = True
        return grid.observe(
            commands, r_lin, r_ang, frontier, gate,
            reached_vx=commands[:, 0] * reached_ratio, fell=fell,
        )

    def _grid_at(self, top, **overrides):
        grid = make_grid(gate_min_episodes=100, **overrides)
        grid.active[0, 1] = top
        return grid

    def test_range_stays_shut_when_speed_lags_the_command(self):
        """Regression: x_hi reached 4.0 with the robot near 2.9 m/s."""
        grid = self._grid_at(3.0)
        self.assertEqual(self._x_hi_batch(grid, 100, 0.8, reached_ratio=0.85), [])
        self.assertAlmostEqual(float(grid.active[0, 1]), 3.0)

    def test_range_stays_shut_when_falling_too_often(self):
        grid = self._grid_at(3.0)
        self.assertEqual(self._x_hi_batch(grid, 100, 0.8, falls=20), [])
        self.assertAlmostEqual(float(grid.active[0, 1]), 3.0)

    def test_range_opens_when_every_check_passes(self):
        grid = self._grid_at(3.0)
        self.assertIn("x_hi", self._x_hi_batch(grid, 100, 0.8, 0.95, falls=10))
        self.assertAlmostEqual(float(grid.active[0, 1]), 3.25)

    def test_limit_caps_top_speed_below_wheel_overrun(self):
        grid = make_grid(gate_min_episodes=1)
        for _ in range(100):
            grid.observe(*frontier_episodes(grid, 1, 0.9))
        self.assertAlmostEqual(float(grid.active[0, 1]), 3.5)

    def test_poor_tracking_steps_back(self):
        grid = self._grid_at(3.0)
        self.assertIn("x_hi", self._x_hi_batch(grid, 100, 0.1))
        self.assertAlmostEqual(float(grid.active[0, 1]), 2.75)

    def test_many_falls_step_back(self):
        grid = self._grid_at(3.0)
        self.assertIn("x_hi", self._x_hi_batch(grid, 100, 0.8, falls=40))
        self.assertAlmostEqual(float(grid.active[0, 1]), 2.75)

    def test_step_back_stops_at_the_starting_range(self):
        grid = self._grid_at(1.0)
        self.assertEqual(self._x_hi_batch(grid, 100, 0.1), [])
        self.assertAlmostEqual(float(grid.active[0, 1]), 1.0)

    def test_episodes_from_before_a_step_back_do_not_count(self):
        grid = self._grid_at(3.0)
        self._x_hi_batch(grid, 100, 0.1)  # steps back to 2.75
        commands = torch.zeros(100, 3)
        commands[:, 0] = 3.0  # still running at the old top speed
        low = torch.full((100,), 0.1)
        yes = torch.ones(100, dtype=torch.bool)
        self.assertEqual(grid.observe(commands, low, low, yes, yes), [])
        self.assertAlmostEqual(float(grid.active[0, 1]), 2.75)

    def test_lower_edge_moves_down(self):
        grid = make_grid(gate_min_episodes=5)
        commands = torch.zeros(5, 3)
        commands[:, 0] = grid.active[0, 0]
        score = torch.full((5,), 0.9)
        yes = torch.ones(5, dtype=torch.bool)
        moved = grid.observe(commands, score, score, ~yes, yes)
        self.assertIn("x_lo", moved)
        self.assertAlmostEqual(float(grid.active[0, 0]), -1.25)


class ModelTests(unittest.TestCase):
    def _train(self, grid, score, rounds=3):
        n = grid.cfg.update_every_episodes
        for _ in range(rounds):
            commands = torch.zeros(n, 3)
            scores = torch.full((n,), float(score))
            no = torch.zeros(n, dtype=torch.bool)
            grid.observe(commands, scores, scores, no, no)

    def test_trains_inside_inference_mode(self):
        """rsl_rl calls env.step under inference_mode; this must still learn."""
        grid = make_grid(update_every_episodes=32)
        before = [p.clone() for p in grid.head.parameters()]
        with torch.inference_mode():
            self._train(grid, 0.8)
        changed = any(
            not torch.equal(a, b) for a, b in zip(before, grid.head.parameters())
        )
        self.assertTrue(changed)
        self.assertGreater(grid.last_loss, 0.0)

    def test_prediction_error_falls(self):
        grid = make_grid(update_every_episodes=64)
        self._train(grid, 0.9, rounds=1)
        first = grid.last_loss
        self._train(grid, 0.9, rounds=200)
        self.assertLess(grid.last_loss, first * 0.5)

    def test_weights_separate_easy_bins_from_hard_ones(self):
        """Works even when every score is low, as it is early in training."""
        grid = make_grid(update_every_episodes=128, rnn_lr=3e-3)
        for _ in range(150):
            commands = grid.active[:, 0] + torch.rand(128, 3) * (
                grid.active[:, 1] - grid.active[:, 0]
            )
            # Forward bins track a little better than reverse ones.
            scores = torch.where(commands[:, 0] > 0, 0.3, 0.05)
            no = torch.zeros(128, dtype=torch.bool)
            grid.observe(commands, scores, scores, no, no)
        active = grid.eligible()
        forward = grid.bin_coords[:, 0] > (2.0 * 2.0 / 7.0 - 1.0)  # vx > 0
        easy = grid.weights[active & forward].mean()
        hard = grid.weights[active & ~forward].mean()
        self.assertGreater(easy, hard + 0.2)

    def test_all_rnn_types_run(self):
        for kind in ("gru", "rnn", "lstm"):
            with self.subTest(kind=kind):
                grid = make_grid(rnn_type=kind, update_every_episodes=16)
                with torch.inference_mode():
                    self._train(grid, 0.7, rounds=2)
                self.assertGreater(grid.last_loss, 0.0)


class BestPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tracker = BestPolicyTracker(max_fall_frac=0.10, min_improvement=0.02)

    def test_first_acceptable_policy_is_best(self):
        self.assertTrue(self.tracker.consider(1.0, 0.05))

    def test_faster_policy_replaces_best(self):
        self.tracker.consider(1.0, 0.05)
        self.assertTrue(self.tracker.consider(1.5, 0.05))
        self.assertEqual(self.tracker.best_speed, 1.5)

    def test_degrading_policy_keeps_best(self):
        self.tracker.consider(3.0, 0.05)
        self.assertFalse(self.tracker.consider(2.0, 0.05))
        self.assertEqual(self.tracker.best_speed, 3.0)

    def test_fast_policy_that_falls_too_much_is_rejected(self):
        self.tracker.consider(2.0, 0.05)
        self.assertFalse(self.tracker.consider(4.0, 0.30))
        self.assertEqual(self.tracker.best_speed, 2.0)

    def test_noise_sized_gains_do_not_replace_best(self):
        self.tracker.consider(3.0, 0.05)
        self.assertFalse(self.tracker.consider(3.01, 0.05))


class CheckpointTests(unittest.TestCase):
    def test_round_trip_keeps_everything(self):
        for kind in ("gru", "lstm"):
            with self.subTest(kind=kind):
                grid = make_grid(
                    rnn_type=kind, gate_min_episodes=4, update_every_episodes=4
                )
                grid.observe(*frontier_episodes(grid, 4, 0.9))
                other = make_grid(rnn_type=kind)
                other.load_state_dict(grid.state_dict())
                self.assertTrue(torch.equal(other.active, grid.active))
                self.assertTrue(torch.equal(other.weights, grid.weights))
                self.assertIsNotNone(other.hidden)
                # A resumed grid must keep training.
                other.observe(*frontier_episodes(other, 4, 0.9))

    def test_changing_bin_counts_is_refused(self):
        state = make_grid().state_dict()
        with self.assertRaises(ValueError):
            make_grid(x_bins=10).load_state_dict(state)


if __name__ == "__main__":
    unittest.main()
