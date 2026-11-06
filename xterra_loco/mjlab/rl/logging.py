"""Organized console logging for the xTerra mjlab runners.

:class:`OrganizedLogger` overrides only the console block of rsl-rl 5.4's
``Logger.log``, giving it deterministic sections and correct labels. Every
TensorBoard/W&B tag, value, buffer update and side effect stays byte-identical
to upstream (pinned rsl-rl-lib==5.4.0).

Installed by ``HIMVelocityRunner`` via a state-preserving class swap
(``self.logger.__class__ = OrganizedLogger``), so construction stays upstream's.
"""

from __future__ import annotations

import datetime
import pathlib
import statistics

import torch
from rsl_rl.utils.logger import Logger

try:  # wandb writer only exists when the wandb extra is installed
    from rsl_rl.utils.logger import LogWriter
except ImportError:  # pragma: no cover
    LogWriter = ()  # isinstance(x, ()) is always False

# Console labels for loss_dict entries that are not losses. TB tags unaffected.
_NON_LOSS_LABELS = {
    "learning_rate": "learning rate",
    "nonfinite_update_skips": "non-finite update skips",
    "disturber/lr": "lr",
    "disturber/mean_energy": "mean applied energy",
    "disturber/nonfinite_skips": "non-finite skips",
    "diag/obs_clip_saturation": "obs clip saturation (peak)",
    "diag/obs_abs_max": "obs |max| (post-clip)",
}
_EXTRA_GROUPS = (
    "Episode_Reward/",
    "Episode_Termination/",
    "Episode_Metrics/",
    "Curriculum/",
    "Metrics/",
)


_WHEEL_ACTION_DIMS = (3, 7, 11, 15)
"""Wheel slots in the interleaved 16-d action (hip, thigh, calf, wheel per leg)."""

_GRID_EDGES = ("x_hi", "x_lo", "y_hi", "y_lo", "yaw_hi", "yaw_lo")


class OrganizedLogger(Logger):
    """Upstream Logger with a deterministic, sectioned console block."""

    # Set by the runner when the task uses a grid curriculum. 0 turns it off.
    grid_summary_every = 0
    grid_gate_threshold = 0.0
    last_checkpoint = None
    best_policy_text = None
    best_fast_text = None
    iteration_hook = None  # called once per iteration, after the policy update
    _previous_edges = None

    def _print_grid_summary(self, it, total_it, extras, std_legs, std_wheels) -> None:
        """Print what changed over the last ``grid_summary_every`` iterations."""
        if not self.grid_summary_every or (it + 1) % self.grid_summary_every:
            return

        def grid(key: str, fmt: str = ".2f") -> str:
            value = extras.get(f"Curriculum/grid/{key}")
            return "n/a" if value is None else format(value, fmt)

        edges = {e: extras.get(f"Curriculum/grid/{e}") for e in _GRID_EDGES}
        moved = []
        if self._previous_edges is not None:
            for name, value in edges.items():
                old = self._previous_edges.get(name)
                if value is not None and old is not None and abs(value - old) > 1e-3:
                    moved.append(f"{name} {old:.2f} -> {value:.2f}")
        self._previous_edges = edges

        reward = statistics.mean(self.rewbuffer) if self.rewbuffer else float("nan")
        length = statistics.mean(self.lenbuffer) if self.lenbuffer else float("nan")
        ends = ", ".join(
            f"{k.split('/', 1)[1]} {v:.2f}"
            for k, v in sorted(extras.items())
            if k.startswith("Episode_Termination/")
        )
        terrain = extras.get("Curriculum/terrain_levels/mean")
        lines = [
            f"{f' GRID SUMMARY  iteration {it + 1}/{total_it} ':=^80}",
            f"  forward range     : {grid('x_lo')} to {grid('x_hi')} m/s"
            f"   (y +-{grid('y_hi')} m/s, yaw +-{grid('yaw_hi')} rad/s)",
            f"  edges moved       : {', '.join(moved) if moved else 'none'}",
            f"  top-speed commands: reached {grid('frontier_vx')} of "
            f"{grid('frontier_cmd')} m/s",
            f"  x_hi gate         : last score {grid('gate_x_hi')} "
            f"(needs {self.grid_gate_threshold:.2f}), "
            f"reached/commanded {grid('gate_x_hi_ratio')}, "
            f"falls {grid('gate_x_hi_falls')}, "
            f"{grid('gate_n_x_hi', '.0f')} episodes to next decision",
            f"  reward / length   : {reward:.2f} / {length:.0f} steps",
            f"  episode endings   : {ends or 'n/a'}",
            "  terrain level     : "
            + ("n/a" if terrain is None else f"{terrain:.2f} mean (rows 0-19)"),
            f"  RNN               : loss {grid('rnn_loss', '.4f')}, "
            f"{grid('active_bins', '.0f')} active bins, "
            f"mean weight {grid('weight_mean')}",
        ]
        if std_legs is not None:
            lines.append(f"  action noise      : legs {std_legs:.2f}, wheels {std_wheels:.2f}")
        lines.append(f"  latest checkpoint : {self.last_checkpoint or 'none yet'}")
        lines.append(f"  best policy       : {self.best_policy_text or 'none yet'}")
        lines.append(f"  fastest (best_fast): {self.best_fast_text or 'none yet'}")
        lines.append("=" * 80)
        print("\n".join(lines), flush=True)

    def log(
        self,
        it: int,
        start_it: int,
        total_it: int,
        collect_time: float,
        learn_time: float,
        loss_dict: dict,
        learning_rate: float,
        action_std: torch.Tensor,
        rnd_weight: float | None,
        print_minimal: bool = False,
        width: int = 80,
        pad: int = 46,
    ) -> None:
        if self.writer is None:
            return
        # ------------------------- TB/W&B section: verbatim upstream 5.4 --
        collection_size = self.cfg["num_steps_per_env"] * self.num_envs * self.gpu_world_size
        iteration_time = collect_time + learn_time
        self.tot_timesteps += collection_size
        self.tot_time += iteration_time

        extras: dict[str, float] = {}
        if self.ep_extras:
            for key in {k for ep_info in self.ep_extras for k in ep_info}:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in self.ep_extras:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                if "/" in key:
                    self.writer.add_scalar(key, value, it)
                else:
                    self.writer.add_scalar("Episode/" + key, value, it)
                extras[key] = float(value)

        for key, value in loss_dict.items():
            self.writer.add_scalar(f"Loss/{key}", value, it)
        self.writer.add_scalar("Loss/learning_rate", learning_rate, it)
        # Per-dimension action std: std is a per-dim vector (rsl_rl
        # ``std_type="scalar"`` names the linear parameterization, not the
        # shape), so ``Policy/mean_std`` alone hides a per-axis blow-up. On
        # dhav1w the 4 wheel dims ran to 84 with the 12 leg dims at 0.68, and
        # mean_std read 21.5 -- looks like a uniform drift.
        std_vec = action_std.detach()
        if std_vec.dim() > 1:  # (B, N) broadcast -> per-dim
            std_vec = std_vec.reshape(-1, std_vec.shape[-1]).mean(dim=0)
        self.writer.add_scalar("Policy/mean_std", action_std.mean().item(), it)
        self.writer.add_scalar("Policy/std_min", std_vec.min().item(), it)
        self.writer.add_scalar("Policy/std_max", std_vec.max().item(), it)
        self.writer.add_scalar("Policy/std_p50", std_vec.median().item(), it)
        # std_max/std_min: 1.0 means uniform, >>1 means one group ran away.
        self.writer.add_scalar(
            "Policy/std_spread",
            (std_vec.max() / std_vec.min().clamp(min=1e-8)).item(),
            it,
        )
        for i, v in enumerate(std_vec.tolist()):
            self.writer.add_scalar(f"Policy/std/dim_{i:02d}", v, it)
        std_legs, std_wheels = None, None
        if std_vec.numel() == len(_WHEEL_ACTION_DIMS) * 4:
            is_wheel = torch.zeros_like(std_vec, dtype=torch.bool)
            is_wheel[list(_WHEEL_ACTION_DIMS)] = True
            std_legs = std_vec[~is_wheel].mean().item()
            std_wheels = std_vec[is_wheel].mean().item()
            self.writer.add_scalar("Policy/std_legs", std_legs, it)
            self.writer.add_scalar("Policy/std_wheels", std_wheels, it)

        fps = int(collection_size / (collect_time + learn_time))
        self.writer.add_scalar("Perf/total_fps", fps, it)
        self.writer.add_scalar("Perf/collection_time", collect_time, it)
        self.writer.add_scalar("Perf/learning_time", learn_time, it)

        if len(self.rewbuffer) > 0:
            if self.cfg["algorithm"]["rnd_cfg"]:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(self.erewbuffer), it)
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(self.irewbuffer), it)
                self.writer.add_scalar("Rnd/weight", rnd_weight, it)
            self.writer.add_scalar("Train/mean_reward", statistics.mean(self.rewbuffer), it)
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(self.lenbuffer), it)
            if self.logger_type != "WandbLogWriter":
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(self.rewbuffer), int(self.tot_time))
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(self.lenbuffer), int(self.tot_time)
                )

        # ------------------------------------ console: organized sections --
        def row(label: str, value: str) -> str:
            return f"{label + ':':>{pad}} {value}\n"

        def section(title: str) -> str:
            return f"{' ' + title + ' ':-^{width}}\n"

        s = f"{'#' * width}\n"
        s += f"\033[1m{f' Learning iteration {it}/{total_it} '.center(width)}\033[0m\n\n"
        run_name = self.cfg.get("run_name")
        if run_name:
            s += row("Run name", str(run_name))
        s += row("Total steps", f"{self.tot_timesteps:,}")
        s += row("Steps per second", f"{fps:,}")
        s += row("Collection / learning time", f"{collect_time:.3f}s / {learn_time:.3f}s")

        def loss_row(key: str) -> str:
            label = _NON_LOSS_LABELS.get(key)
            if label is None:
                label = f"mean {key.split('/', 1)[-1]} loss"
            return row(label, f"{loss_dict[key]:.4f}")

        core = [k for k in ("value", "surrogate", "entropy") if k in loss_dict]
        est = sorted(k for k in loss_dict if k.startswith("estimator/"))
        adv = sorted(k for k in loss_dict if k.startswith("disturber/"))
        diag = sorted(k for k in loss_dict if k.startswith("diag/"))
        shown = set(core) | set(est) | set(adv) | set(diag)
        rest = [k for k in loss_dict if k not in shown]

        s += section("PPO")
        for k in core + rest:
            s += loss_row(k)
        s += row("learning rate", f"{learning_rate:.2e}")
        s += row("mean action std", f"{action_std.mean().item():.2f}")
        # Range, not just the mean: a wide spread flags one actuator group
        # running away while the mean still looks survivable.
        _sv = action_std.detach()
        if _sv.dim() > 1:
            _sv = _sv.reshape(-1, _sv.shape[-1]).mean(dim=0)
        s += row(
            "action std min/med/max",
            f"{_sv.min().item():.2f} / {_sv.median().item():.2f} / {_sv.max().item():.2f}",
        )
        if len(self.rewbuffer) > 0:
            if self.cfg["algorithm"]["rnd_cfg"]:
                s += row("mean extrinsic reward", f"{statistics.mean(self.erewbuffer):.2f}")
                s += row("mean intrinsic reward", f"{statistics.mean(self.irewbuffer):.2f}")
            s += row("mean reward", f"{statistics.mean(self.rewbuffer):.2f}")
            s += row("mean episode length", f"{statistics.mean(self.lenbuffer):.2f}")
        if est:
            s += section("Estimator")
            for k in est:
                s += loss_row(k)
        if adv:
            s += section("Adversary")
            for k in adv:
                s += loss_row(k)
        if diag:
            s += section("Diagnostics")
            for k in diag:
                s += loss_row(k)

        if extras and not print_minimal:
            remaining = dict(sorted(extras.items()))
            for prefix in _EXTRA_GROUPS:
                keys = [k for k in remaining if k.startswith(prefix)]
                if not keys:
                    continue
                s += section(prefix.rstrip("/").replace("_", " "))
                for k in keys:
                    s += row(k[len(prefix):], f"{remaining.pop(k):.4f}")
            if remaining:
                s += section("Other")
                for k, v in remaining.items():
                    s += row(k, f"{v:.4f}")

        done_it = it + 1 - start_it
        remaining_it = total_it - start_it - done_it
        eta = self.tot_time / done_it * remaining_it
        s += (
            f"{'-' * width}\n"
            + row("Iteration time", f"{iteration_time:.2f}s")
            + row("Time elapsed", str(datetime.timedelta(seconds=int(self.tot_time))))
            + row("ETA", str(datetime.timedelta(seconds=int(eta))))
        )
        print(s)
        if self.iteration_hook is not None:
            self.iteration_hook(it)
        self._print_grid_summary(it, total_it, extras, std_legs, std_wheels)

        # ------------------------------- side effects: verbatim upstream --
        if isinstance(self.writer, LogWriter):
            for video in pathlib.Path(self.log_dir).rglob("*.mp4"):
                self.writer.save_video(video, it)
        self.ep_extras.clear()
