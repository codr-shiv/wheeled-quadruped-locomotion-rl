"""HACL-style command grid: which velocity command should each episode get?

Based on "History-Aware Curriculum Learning for Fast Locomotion" (arXiv
2505.18429v2). Each finished episode reports its command bin and its tracking
scores. From those, this class does three things:

1. An RNN learns to predict each bin's scores from the recent history, and the
   predictions move per-bin sampling weights (paper Eqs. 3-8, 11).
2. Each edge of the active command range moves out once tracking near that edge
   is good enough (Eq. 10).
3. New commands are drawn from the weights, plus the frontier and uniform lanes
   (Eq. 9).

It only reads scores and writes commands. No PPO gradient reaches the RNN, and
it does not depend on the policy's observation or action size.

All tunable values live in ``config/dhav1w/grid_curriculum_cfg.py``.
"""

from __future__ import annotations

import torch
from torch import nn

# name -> (axis, side). Side 0 is the range's lower bound, 1 its upper.
EDGES: dict[str, tuple[int, int]] = {
    "x_hi": (0, 1),
    "x_lo": (0, 0),
    "y_hi": (1, 1),
    "y_lo": (1, 0),
    "yaw_hi": (2, 1),
    "yaw_lo": (2, 0),
}
_YAW_AXIS = 2
_EDGE_TOLERANCE = 1e-4  # float32 rounding when comparing a command to an edge

_RNNS = {"gru": nn.GRU, "rnn": nn.RNN, "lstm": nn.LSTM}


def _detach(state):
    if isinstance(state, tuple):
        return tuple(s.detach() for s in state)
    return state.detach()


class BestPolicyTracker:
    """Decides whether a measured policy beats the best one so far."""

    def __init__(self, max_fall_frac: float, min_improvement: float) -> None:
        self.max_fall_frac = max_fall_frac
        self.min_improvement = min_improvement
        self.best_speed: float | None = None

    def consider(self, speed: float, fall_frac: float) -> bool:
        """True if this measurement is the new best."""
        if fall_frac > self.max_fall_frac:
            return False
        if (
            self.best_speed is not None
            and speed < self.best_speed + self.min_improvement
        ):
            return False
        self.best_speed = speed
        return True


class CommandGrid:
    """Bin weights, the active range, and the RNN that predicts bin scores."""

    def __init__(self, cfg, device: str | torch.device = "cpu") -> None:
        if cfg.rnn_type not in _RNNS:
            raise ValueError(f"rnn_type must be one of {sorted(_RNNS)}")
        if cfg.frontier_frac + cfg.uniform_frac > 1.0:
            raise ValueError("frontier_frac + uniform_frac must not exceed 1")

        self.cfg = cfg
        self.device = torch.device(device)
        self.counts = (cfg.x_bins, cfg.y_bins, cfg.yaw_bins)
        self.num_bins = cfg.x_bins * cfg.y_bins * cfg.yaw_bins

        d = self.device
        self.limits = torch.tensor(
            [cfg.x_limit, cfg.y_limit, cfg.yaw_limit], dtype=torch.float32, device=d
        )
        self.steps = torch.tensor(
            [cfg.x_step, cfg.y_step, cfg.yaw_step], dtype=torch.float32, device=d
        )
        self.active = torch.tensor(
            [cfg.x_start, cfg.y_start, cfg.yaw_start], dtype=torch.float32, device=d
        )
        if (self.active[:, 0] < self.limits[:, 0]).any() or (
            self.active[:, 1] > self.limits[:, 1]
        ).any():
            raise ValueError("the starting range must lie inside the hard limits")

        self.widths = (self.limits[:, 1] - self.limits[:, 0]) / torch.tensor(
            self.counts, dtype=torch.float32, device=d
        )
        # Every bin's (x, y, yaw) index, in the order `bin_index` produces.
        grids = torch.meshgrid(
            *[torch.arange(c, device=d) for c in self.counts], indexing="ij"
        )
        self.bin_ijk = torch.stack([g.flatten() for g in grids], dim=1)
        self.bin_lo = self.limits[:, 0] + self.bin_ijk.float() * self.widths
        self.bin_hi = self.bin_lo + self.widths
        # Bin centres in [-1, 1]. Used instead of the paper's one-hot bin ID so
        # that predictions generalise to bins that have not been visited yet.
        centres = 0.5 * (self.bin_lo + self.bin_hi)
        self.bin_coords = (
            2.0 * (centres - self.limits[:, 0]) / (self.limits[:, 1] - self.limits[:, 0])
            - 1.0
        )

        self.weights = torch.full((self.num_bins,), float(cfg.init_weight), device=d)
        self.edge_sum = {name: 0.0 for name in EDGES}
        self.edge_count = {name: 0 for name in EDGES}
        self.edge_score = {name: 0.0 for name in EDGES}
        self._x_hi_window = {"reached": 0.0, "commanded": 0.0, "falls": 0}
        self.x_hi_ratio = 0.0
        self.x_hi_falls = 0.0

        # Input: bin coordinates + the two observed scores (Eq. 3).
        self.rnn = _RNNS[cfg.rnn_type](
            input_size=5, hidden_size=cfg.rnn_hidden, batch_first=True
        ).to(d)
        # Output: predicted (r_lin, r_ang) from h_{t-1} and a bin (Eq. 5).
        self.head = nn.Sequential(
            nn.Linear(cfg.rnn_hidden + 3, cfg.head_hidden),
            nn.ELU(),
            nn.Linear(cfg.head_hidden, 2),
            nn.Sigmoid(),
        ).to(d)
        self.optimizer = torch.optim.Adam(
            [*self.rnn.parameters(), *self.head.parameters()], lr=cfg.rnn_lr
        )
        self.hidden = None
        self.last_loss = 0.0
        self._buffer: list[torch.Tensor] = []
        self._buffered = 0

    # ---------------------------------------------------------------- geometry
    def bin_index(self, commands: torch.Tensor) -> torch.Tensor:
        """Flat bin index of each ``[n, 3]`` command."""
        ijk = ((commands - self.limits[:, 0]) / self.widths).floor().long()
        idx = torch.zeros(commands.shape[0], dtype=torch.long, device=commands.device)
        for axis, count in enumerate(self.counts):
            idx = idx * count + ijk[:, axis].clamp(0, count - 1)
        return idx

    def eligible(self) -> torch.Tensor:
        """Bins that overlap the active range (``b ∩ V`` is non-empty)."""
        return (
            (self.bin_lo < self.active[:, 1]) & (self.bin_hi > self.active[:, 0])
        ).all(dim=1)

    def sampling_probs(self) -> torch.Tensor:
        """Eq. 8, restricted to bins that overlap the active range."""
        p = (self.weights + self.cfg.epsilon) * self.eligible().float()
        return p / p.sum()

    # ---------------------------------------------------------------- sampling
    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw ``n`` commands.

        Returns ``(commands [n, 3], is_frontier [n])``. Each env falls into one
        lane: frontier, uniform, or RNN-weighted (the rest).
        """
        d = self.device
        lane = torch.rand(n, device=d)
        is_frontier = lane < self.cfg.frontier_frac
        is_uniform = ~is_frontier & (
            lane < self.cfg.frontier_frac + self.cfg.uniform_frac
        )
        is_meta = ~is_frontier & ~is_uniform

        # Uniform over the active range; this also fills the other lanes' slots
        # until they are overwritten below.
        low, high = self.active[:, 0], self.active[:, 1]
        commands = low + torch.rand(n, 3, device=d) * (high - low)

        if is_meta.any():
            # Eq. 9: b ~ pi, then c ~ Uniform(b ∩ V).
            bins = torch.multinomial(
                self.sampling_probs(), int(is_meta.sum()), replacement=True
            )
            bin_low = torch.maximum(self.bin_lo[bins], low)
            bin_high = torch.minimum(self.bin_hi[bins], high)
            u = torch.rand_like(bin_low)
            commands[is_meta] = bin_low + u * (bin_high - bin_low)

        if is_frontier.any():
            top = self.active[0, 1]
            floor = torch.maximum(top - self.cfg.frontier_band, self.active[0, 0])
            k = int(is_frontier.sum())
            cmd = torch.zeros(k, 3, device=d)
            cmd[:, 0] = floor + torch.rand(k, device=d) * (top - floor)
            commands[is_frontier] = cmd

        return commands, is_frontier

    # ---------------------------------------------------------------- learning
    def observe(
        self,
        commands: torch.Tensor,
        r_lin: torch.Tensor,
        r_ang: torch.Tensor,
        is_frontier: torch.Tensor,
        counts_for_gate: torch.Tensor,
        reached_vx: torch.Tensor | None = None,
        fell: torch.Tensor | None = None,
    ) -> list[str]:
        """Record finished episodes. Returns the names of any edges that moved.

        ``counts_for_gate`` marks episodes on terrain that may decide expansion.
        ``reached_vx`` and ``fell`` feed the x_hi gate; if omitted, the episode
        is treated as having reached its command without falling.
        """
        if commands.shape[0] == 0:
            return []
        if reached_vx is None:
            reached_vx = commands[:, 0]
        if fell is None:
            fell = torch.zeros_like(is_frontier)
        moved = self._update_edges(
            commands, r_lin, r_ang, is_frontier, counts_for_gate, reached_vx, fell
        )

        coords = self.bin_coords[self.bin_index(commands)]
        self._buffer.append(
            torch.cat([coords, r_lin.unsqueeze(1), r_ang.unsqueeze(1)], dim=1)
        )
        self._buffered += commands.shape[0]
        if self._buffered >= self.cfg.update_every_episodes:
            self._update_model()
        return moved

    def _update_edges(
        self, commands, r_lin, r_ang, is_frontier, counts_for_gate, reached_vx, fell
    ):
        """Eq. 10, per edge, with a tracking score as the success signal."""
        moved = []
        for name, (axis, side) in EDGES.items():
            # Only commands between the edge's previous position and the edge
            # count. Episodes started before the last move are still finishing,
            # and letting them vote would move it again on stale evidence.
            edge = self.active[axis, side]
            step = self.steps[axis]
            if side == 1:
                in_band = (commands[:, axis] > edge - step) & (
                    commands[:, axis] <= edge + _EDGE_TOLERANCE
                )
            else:
                in_band = (commands[:, axis] < edge + step) & (
                    commands[:, axis] >= edge - _EDGE_TOLERANCE
                )
            # Top speed is judged only on the straight-line frontier lane.
            lane = is_frontier if name == "x_hi" else ~is_frontier
            sel = in_band & lane & counts_for_gate
            score = r_ang if axis == _YAW_AXIS else r_lin
            self.edge_sum[name] += float(score[sel].sum())
            self.edge_count[name] += int(sel.sum())
            if name == "x_hi":
                window = self._x_hi_window
                window["reached"] += float(reached_vx[sel].sum())
                window["commanded"] += float(commands[sel, 0].sum())
                window["falls"] += int(fell[sel].sum())

            if self.edge_count[name] < self.cfg.gate_min_episodes:
                continue
            count = self.edge_count[name]
            mean = self.edge_sum[name] / count
            self.edge_score[name] = mean
            self.edge_sum[name], self.edge_count[name] = 0.0, 0
            if name == "x_hi":
                changed = self._decide_x_hi(mean, count)
            else:
                changed = mean >= self.cfg.gate_threshold and self._expand(axis, side)
            if changed:
                moved.append(name)
        return moved

    def _decide_x_hi(self, score: float, count: int) -> bool:
        """Open, hold or step back the top speed. True if it moved."""
        window = self._x_hi_window
        self.x_hi_ratio = window["reached"] / max(window["commanded"], 1e-6)
        self.x_hi_falls = window["falls"] / count
        self._x_hi_window = {"reached": 0.0, "commanded": 0.0, "falls": 0}
        cfg = self.cfg
        if score < cfg.gate_retreat_score or self.x_hi_falls > cfg.gate_retreat_fall_frac:
            return self._retreat_x_hi()
        if (
            score >= cfg.gate_threshold
            and self.x_hi_ratio >= cfg.gate_min_speed_ratio
            and self.x_hi_falls <= cfg.gate_max_fall_frac
        ):
            return self._expand(0, 1)
        return False

    def _retreat_x_hi(self) -> bool:
        """Step the top speed back by one step, but not below where it started."""
        old = float(self.active[0, 1])
        new = max(old - float(self.steps[0]), self.cfg.x_start[1])
        self.active[0, 1] = new
        return new != old

    def _expand(self, axis: int, side: int) -> bool:
        """Move one edge out by its step, stopping at the hard limit."""
        old = float(self.active[axis, side])
        step = float(self.steps[axis])
        limit = float(self.limits[axis, side])
        new = min(old + step, limit) if side == 1 else max(old - step, limit)
        self.active[axis, side] = new
        return new != old

    def _update_model(self) -> None:
        """Train the RNN on the buffered episodes, then update the bin weights.

        rsl_rl runs ``env.step`` inside ``torch.inference_mode()``, where nothing
        can be trained, so this explicitly steps out of it. The clone turns the
        buffered inference tensors into ordinary ones.
        """
        with torch.inference_mode(False), torch.enable_grad():
            seq = torch.cat(self._buffer, dim=0).clone().unsqueeze(0)
            self._buffer, self._buffered = [], 0

            hidden = None if self.hidden is None else _detach(self.hidden)
            outputs, new_hidden = self.rnn(seq, hidden)
            h_last = new_hidden[0] if isinstance(new_hidden, tuple) else new_hidden

            # Eq. 5: predict step t from the history before step t.
            first = (
                torch.zeros_like(outputs[:, :1])
                if hidden is None
                else (hidden[0] if isinstance(hidden, tuple) else hidden)
                .transpose(0, 1)
                .detach()
            )
            h_before = torch.cat([first, outputs[:, :-1]], dim=1)
            prediction = self.head(torch.cat([h_before, seq[..., :3]], dim=-1))

            # Eq. 11.
            loss = torch.mean((prediction - seq[..., 3:]) ** 2)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            self.hidden = _detach(new_hidden)
            self.last_loss = float(loss.detach())

            with torch.no_grad():
                # Eqs. 5-7 over every bin in the active range.
                mask = self.eligible()
                ids = mask.nonzero().flatten()
                h = h_last[-1].detach().expand(ids.numel(), -1)
                pred = self.head(torch.cat([h, self.bin_coords[ids]], dim=1))
                alpha = self.cfg.alpha
                utility = alpha * pred[:, 0] + (1.0 - alpha) * pred[:, 1]
                # Centred on the active bins' mean, so bins are always ranked
                # against each other. A fixed baseline sent every weight to 0
                # while tracking was still poor, which made sampling uniform.
                delta = self.cfg.kappa * (utility - utility.mean())
                updated = self.weights.clone()
                updated[ids] = (updated[ids] + delta).clamp(0.0, 1.0)
                self.weights = updated

    # ----------------------------------------------------------------- logging
    def stats(self) -> dict[str, float]:
        out = {name: float(self.active[a, s]) for name, (a, s) in EDGES.items()}
        for name in EDGES:
            out[f"gate_{name}"] = self.edge_score[name]
        out["gate_n_x_hi"] = float(self.edge_count["x_hi"])
        out["gate_x_hi_ratio"] = self.x_hi_ratio
        out["gate_x_hi_falls"] = self.x_hi_falls
        out["rnn_loss"] = self.last_loss
        mask = self.eligible()
        out["active_bins"] = float(mask.sum())
        out["weight_mean"] = float(self.weights[mask].mean())
        return out

    # ------------------------------------------------------------- checkpoints
    def state_dict(self) -> dict:
        return {
            "active": self.active.detach().cpu(),
            "weights": self.weights.detach().cpu(),
            "edge_sum": dict(self.edge_sum),
            "edge_count": dict(self.edge_count),
            "edge_score": dict(self.edge_score),
            "x_hi_window": dict(self._x_hi_window),
            "rnn": {k: v.cpu() for k, v in self.rnn.state_dict().items()},
            "head": {k: v.cpu() for k, v in self.head.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "hidden": (
                None
                if self.hidden is None
                else tuple(s.cpu() for s in self.hidden)
                if isinstance(self.hidden, tuple)
                else self.hidden.cpu()
            ),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["weights"].shape[0] != self.num_bins:
            raise ValueError(
                f"checkpoint has {state['weights'].shape[0]} bins, this config "
                f"has {self.num_bins}; bin counts cannot change across a resume"
            )
        d = self.device
        self.active = state["active"].to(d).clone()
        self.weights = state["weights"].to(d).clone()
        self.edge_sum = dict(state["edge_sum"])
        self.edge_count = dict(state["edge_count"])
        self.edge_score = dict(state["edge_score"])
        if "x_hi_window" in state:
            self._x_hi_window = dict(state["x_hi_window"])
        self.rnn.load_state_dict(state["rnn"])
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        hidden = state["hidden"]
        if isinstance(hidden, tuple):
            self.hidden = tuple(s.to(d) for s in hidden)
        else:
            self.hidden = None if hidden is None else hidden.to(d)
        self._buffer, self._buffered = [], 0
