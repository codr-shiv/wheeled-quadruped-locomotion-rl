"""Save a TorchScript module without machine-specific debug information.

``torch.jit.save`` stores ``*.debug_pkl`` source ranges that embed the absolute path of every source file the module was
scripted from (the exporter script and the Python environment's torch files), i.e. the exporting machine's directory
layout. They are only used for error messages; loading and running do not need them. ``save_portable`` writes the
module, then rewrites the archive without them. Weights, code and outputs are unchanged.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import torch


def strip_debug_info(path: str | os.PathLike) -> None:
    """Rewrite the TorchScript archive at `path` in place without its ``*.debug_pkl`` entries."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w") as zout:
        for info in zin.infolist():
            if not info.filename.endswith(".debug_pkl"):
                zout.writestr(info, zin.read(info.filename))
    os.replace(tmp, path)


def save_portable(module: torch.jit.ScriptModule, path: str | os.PathLike) -> None:
    """``module.save(path)`` without the exporting machine's file paths."""
    module.save(str(path))
    strip_debug_info(path)
