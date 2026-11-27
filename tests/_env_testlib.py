"""Helpers for the environment tests (tests/test_env_*.py).

Importing ``xterra_loco.mjlab.tasks.velocity.config.dhav1w`` registers the task, which builds the FULL env
config (rewards, curriculum machine) at import time. The environment tests must not depend on the other work
packages importing cleanly, so ``bare_dhav1w()`` puts a bare package object for ``...config.dhav1w`` into
``sys.modules`` (same ``__path__``, no ``__init__`` side effects) before anything imports it. Submodules
(curriculum_cfg, env_cfg) then import normally.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = "xterra_loco.mjlab.tasks.velocity.config.dhav1w"


def bare_dhav1w():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if PKG not in sys.modules:
        mod = types.ModuleType(PKG)
        mod.__path__ = [str(REPO / "xterra_loco/mjlab/tasks/velocity/config/dhav1w")]
        mod.__package__ = PKG
        sys.modules[PKG] = mod
    import importlib

    return importlib.import_module(PKG + ".curriculum_cfg")


def gpu_free_enough(min_mb: int = 3000) -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        free, _ = torch.cuda.mem_get_info(0)
        return free / 2**20 > min_mb
    except Exception:  # noqa: BLE001
        return False
