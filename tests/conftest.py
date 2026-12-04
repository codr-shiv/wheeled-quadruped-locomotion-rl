"""This repo's own code first on sys.path for every test (also with a bare `pytest`): the dhav env has an editable
`xterra_loco` install that points at another worktree (tests/test_self_contained.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
