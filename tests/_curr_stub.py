"""Import the curriculum modules even when the task packages' ``__init__`` (every env, reward and command
module) does not import: the real packages are used when they import, namespace stubs otherwise.

Usage (first lines of a test file)::

    import _curr_stub; _curr_stub.install()
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_PKGS = {
    "xterra_loco.mjlab.tasks": "xterra_loco/mjlab/tasks",
    "xterra_loco.mjlab.tasks.velocity": "xterra_loco/mjlab/tasks/velocity",
    "xterra_loco.mjlab.tasks.velocity.config": "xterra_loco/mjlab/tasks/velocity/config",
    "xterra_loco.mjlab.tasks.velocity.config.dhav1w": "xterra_loco/mjlab/tasks/velocity/config/dhav1w",
    "xterra_loco.mjlab.tasks.velocity.mdp": "xterra_loco/mjlab/tasks/velocity/mdp",
}


def install() -> None:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import xterra_loco.mjlab  # noqa: F401  (light: docstring only)

    try:   # the real packages when they import (keeps task registration intact for other tests)
        import xterra_loco.mjlab.tasks  # noqa: F401
        import xterra_loco.mjlab.tasks.velocity.mdp  # noqa: F401
        return
    except Exception as e:  # noqa: BLE001
        print(f"[_curr_stub] task packages do not import ({type(e).__name__}: {e}); using namespace stubs")
        for name in list(sys.modules):
            if name.startswith("xterra_loco.mjlab.tasks"):
                del sys.modules[name]
    for name, rel in _PKGS.items():
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(REPO / rel)]
            sys.modules[name] = m


def run_all(ns: dict) -> int:
    """Run every ``test_*`` function of a module namespace (no pytest in the dhav env)."""
    import traceback

    fails = 0
    tests = [(k, v) for k, v in ns.items() if k.startswith("test_") and callable(v)]
    for k, fn in tests:
        try:
            fn()
            print(f"PASS {k}")
        except Exception:  # noqa: BLE001
            fails += 1
            print(f"FAIL {k}")
            traceback.print_exc()
    print(f"{len(tests) - fails}/{len(tests)} passed")
    return 1 if fails else 0
