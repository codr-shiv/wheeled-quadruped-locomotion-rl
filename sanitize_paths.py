#!/usr/bin/env python3
"""Remove every cluster-specific path (institute / account names) from a repo checkout.

    python3 ~/Desktop/code/xterra/sanitize_paths.py <repo dir>

Rewrites, in every *.sbatch / *.sh / *.py / *.md / *.yaml file under the repo:
  #SBATCH --output=<abs ws>/logs/...     -> #SBATCH --output=../logs/...   (same folder: jobs are
                                             submitted from <ws>/<repo>, so ../logs = <ws>/logs)
  WS="${WS:-<abs ws>}"                   -> WS derived from the submit directory's parent
  <conda root>/lib, <conda root>/etc/... -> "$CONDA_ROOT" (export CONDA_ROOT=... once per login)
Then scans for anything identifying and exits 1 if something is left.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", "logs", "analysis", "outputs", "videos", "__pycache__"}
EXTS = {".sbatch", ".sh", ".py", ".md", ".yaml", ".yml", ".txt", ".cfg", ".toml"}
WS_ABS = "/scratch/data/interiit_ps1/ws_hs2"
CONDA_ABS = "/iitjhome/interiit_ps1/miniconda3"
IDENTIFYING = re.compile(r"iitj|jodhpur|interiit_ps1|/scratch/data|/iitjhome|172\.25\.|192\.168\.|codr|gmail\.com|/home/shiv", re.I)


def fix(text: str) -> str:
    text = text.replace(f"#SBATCH --output={WS_ABS}/logs/", "#SBATCH --output=../logs/")
    text = text.replace(f'WS="${{WS:-{WS_ABS}}}"', 'WS="${WS:-$(dirname "${SLURM_SUBMIT_DIR:-$PWD}")}"')
    text = text.replace(
        f'export LD_LIBRARY_PATH="{CONDA_ABS}/lib:${{LD_LIBRARY_PATH:-}}"',
        'CONDA_ROOT="${CONDA_ROOT:?export CONDA_ROOT=<path to your miniconda3> before sbatch}"\n'
        'export LD_LIBRARY_PATH="$CONDA_ROOT/lib:${LD_LIBRARY_PATH:-}"')
    text = text.replace(f"source {CONDA_ABS}/etc/profile.d/conda.sh", 'source "$CONDA_ROOT/etc/profile.d/conda.sh"')
    text = text.replace(WS_ABS, "$WS")            # any remaining mention (comments, defaults)
    text = text.replace(CONDA_ABS, "$CONDA_ROOT")
    return text


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    changed, left = [], []
    for p in root.rglob("*"):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if p.suffix not in EXTS or p.name.startswith("scene_"):
            continue
        try:
            t = p.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        n = fix(t)
        if n != t:
            p.write_text(n)
            changed.append(str(p.relative_to(root)))
        for i, line in enumerate(n.splitlines(), 1):
            if IDENTIFYING.search(line):
                left.append(f"{p.relative_to(root)}:{i}: {line.strip()[:120]}")
    print(f"[sanitize] rewrote {len(changed)} file(s)")
    for c in changed:
        print(f"  {c}")
    if left:
        print(f"[sanitize] STILL IDENTIFYING ({len(left)}):")
        for l in left:
            print(f"  {l}")
        return 1
    print("[sanitize] clean: no institute / account / personal identifiers left")
    return 0


if __name__ == "__main__":
    sys.exit(main())
