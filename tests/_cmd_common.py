"""Shared helpers for the WP4 / WP9 tests (``tests/test_cmd_*.py``, ``tests/test_export_*.py``). CPU only.

``import_mdp(name)`` imports a module of ``xterra_loco.mjlab.tasks.velocity.mdp``. The task package registers the
task on import (building env_cfg, rewards, ...); when that chain fails (other work packages mid-edit), the
packages are stubbed so the module under test loads on its own. ``FakeEnv`` carries just what the command term,
the heading term and ``xt_state`` read; its "physics" is a first-order lag of the robot speed toward the clean
command.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_PKGS = ("xterra_loco.mjlab.tasks", "xterra_loco.mjlab.tasks.velocity", "xterra_loco.mjlab.tasks.velocity.mdp",
         "xterra_loco.mjlab.tasks.velocity.config", "xterra_loco.mjlab.tasks.velocity.config.dhav1w")


def _stub_packages() -> None:
    root = REPO / "xterra_loco" / "mjlab" / "tasks"
    paths = (root, root / "velocity", root / "velocity" / "mdp", root / "velocity" / "config",
             root / "velocity" / "config" / "dhav1w")
    for name, path in zip(_PKGS, paths):
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "__path__"):
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            sys.modules[name] = mod


def import_mdp(name: str):
    full = f"xterra_loco.mjlab.tasks.velocity.mdp.{name}"
    if full in sys.modules:
        return sys.modules[full]
    try:
        return importlib.import_module(full)
    except Exception:  # noqa: BLE001  (another package's work in progress)
        for k in [k for k in sys.modules if k.startswith("xterra_loco.mjlab.tasks")]:
            if not getattr(sys.modules[k], "__file__", None) or k in _PKGS:
                del sys.modules[k]
        _stub_packages()
        return importlib.import_module(full)


def cfg():
    import_mdp("xt_state")
    return importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.curriculum_cfg")


class _Scene(dict):
    terrain = None


class FakeEnv:
    """A ManagerBasedRlEnv stand-in for command / heading terms (no terrain, so no obstacle tiles)."""

    def __init__(self, n: int, stage: str = "S1", cap_x: float | None = None, cap_y: float | None = None,
                 seed: int = 0, **curr):
        torch.manual_seed(seed)
        self.num_envs, self.device, self.step_dt = n, "cpu", 0.02
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        z3 = torch.zeros(n, 3)
        self.data = SimpleNamespace(root_link_lin_vel_b=z3.clone(), root_link_ang_vel_b=z3.clone(),
                                    heading_w=torch.zeros(n))
        self.scene = _Scene(robot=SimpleNamespace(data=self.data))
        xt = import_mdp("xt_state")
        st = xt.curr(self)
        st["stage"] = stage
        if cap_x is not None:
            st["cap_x"] = cap_x
        if cap_y is not None:
            st["cap_y"] = cap_y
        if stage != "S1":
            st["yaw_range"] = cfg().YAW_RANGE
        st.update(curr)
        self.term = None
        self.command_manager = SimpleNamespace(get_command=lambda name: self.term.command,
                                               get_term=lambda name: self.term)

    def build_twist(self):
        tc = import_mdp("twofold_commands")
        self.term = tc.build_twist_command_cfg().build(self)
        self.reset(torch.arange(self.num_envs))
        return self.term

    def reset(self, ids: torch.Tensor) -> None:
        self.data.root_link_lin_vel_b[ids] = 0.0
        self.data.root_link_ang_vel_b[ids] = 0.0
        self.term.reset(ids)
        self.episode_length_buf[ids] = 0
        self.term.compute(self.step_dt)

    def step(self, lag: float = 0.2, pre=None) -> None:
        """One control step: "physics" (speed lags the clean command), counters, resets at 14 s, commands."""
        d = self.data
        cmd = self.term.cmd_clean
        d.root_link_lin_vel_b[:, :2] += lag * (cmd[:, :2] - d.root_link_lin_vel_b[:, :2])
        d.root_link_ang_vel_b[:, 2] += lag * (cmd[:, 2] - d.root_link_ang_vel_b[:, 2])
        d.heading_w = d.heading_w + d.root_link_ang_vel_b[:, 2] * self.step_dt
        self.common_step_counter += 1
        self.episode_length_buf += 1
        if pre is not None:
            pre(self)
        done = (self.episode_length_buf >= int(round(cfg().EPISODE_S / self.step_dt))).nonzero().flatten()
        if done.numel():
            self.data.root_link_lin_vel_b[done] = 0.0
            self.data.root_link_ang_vel_b[done] = 0.0
            self.term.reset(done)
            self.episode_length_buf[done] = 0
        self.term.compute(self.step_dt)
