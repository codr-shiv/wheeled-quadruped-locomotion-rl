"""The folder depends only on itself (user 2026-12-04).

The dhav conda env has an editable `xterra_loco` install pointing at ANOTHER worktree. Its finder sits at the end of
sys.meta_path, so a script that puts this repo's root on sys.path before importing gets this repo's code; one that does
not silently gets the other worktree's (8 scripts did, incl. export_deploy.py, speed_probe.py, deploy_audit.py).
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INSERT = re.compile(r"sys\.path\.insert\(\s*0\s*,\s*str\(\s*(REPO|ROOT|_ROOT|_REPO|_R|R)\s*\)\s*\)"
                    r"|sys\.path\.insert\(0, *str\((_?pathlib\.)?Path\(__file__\)\.resolve\(\)\.parents\[\d\]\)\)")
USES = re.compile(r"^\s*(from|import)\s+(xterra_loco|_actuator|_rewards|_scene_builder|_wheel_limit|wheel_eval_hook|"
                  r"speed_probe|deploy_audit|terrain_headless)\b|import_module\(", re.M)   # real imports (also lazy, indented)
# folders whose scripts may run as `python path/to/script.py` (sys.path[0] = the script's folder, not the repo)
ENTRY = re.compile(r"^(scripts|train)/")
# on the submitted path: must not name another worktree / download folder / machine
ON_PATH = ("train/run_all.py", "train/run_pipeline.py", "train/branches/launch_speedlane.sh",
           "train/branches/launch_finetune.sh", "train/branches/tb_sync_final.py", "train/branches/tb_from_console.py",
           "train/branches/eval_ft.py", "train/branches/launch_conv2.sh", "train/branches/eval_actionreduction.py",
           "train/branches/eval_c75.py", "train/branches/evaluation_from_search.py", "scripts/mjlab/train.py", "scripts/export_deploy.py", "scripts/export_final.py",
           "configs/pipeline.yaml", "configs/branches/FT1.yaml")
FOREIGN = re.compile(r"/home/\w+/|/Users/\w+/|Downloads/")
# no machine-specific absolute path anywhere in the repository (logs/ = recorded runs, checked separately)
MACHINE_PATH = re.compile(rb"/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|[A-Za-z]:\\\\Users\\\\")


def tracked(pattern: str) -> list[str]:
    return subprocess.run(["git", "ls-files", pattern], cwd=REPO, capture_output=True, text=True).stdout.split()


class TestSelfContained(unittest.TestCase):
    def test_every_script_puts_this_repo_first(self):
        bad = []
        for f in tracked("*.py"):
            if not ENTRY.match(f):
                continue
            s = (REPO / f).read_text()
            use = USES.search(s)
            if not use:
                continue
            ins = INSERT.search(s)
            if ins is None or ins.start() > use.start():
                bad.append(f)
        self.assertEqual(bad, [], "these import repo code before putting the repo root on sys.path")

    def test_scripts_resolve_to_this_repo_from_outside(self):
        """Run as a user would (`python <path>`, cwd elsewhere): xterra_loco must come from this folder."""
        for f in ("scripts/export_deploy.py", "train/eval/speed_probe.py", "train/eval/torque_rms_probe.py",
                  "scripts/deploy_audit.py", "scripts/_actuator.py"):
            code = (f"import runpy, sys; sys.argv = [{str(REPO / f)!r}, '--help']; sys.path[0] = {str((REPO / f).parent)!r}\n"
                    f"try:\n    runpy.run_path(sys.argv[0], run_name='__main__')\nexcept SystemExit:\n    pass\n"
                    f"import xterra_loco; print('XT', xterra_loco.__file__)")
            with tempfile.TemporaryDirectory() as d:
                out = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True, timeout=300,
                                     env={**os.environ, "OMP_NUM_THREADS": "1"})
            line = [x for x in out.stdout.splitlines() if x.startswith("XT ")]
            self.assertTrue(line, f"{f}: {out.stderr[-500:]}")
            self.assertTrue(line[-1][3:].startswith(str(REPO / "xterra_loco")), f"{f} -> {line[-1]}")

    def test_submitted_path_names_no_other_folder(self):
        for f in ON_PATH:
            s = (REPO / f).read_text()
            self.assertIsNone(FOREIGN.search(s), f"{f} refers outside this folder: {FOREIGN.search(s)}")


    def test_no_machine_paths_in_tracked_files(self):
        """Text files and the TorchScript archives (final.pt keeps no *.debug_pkl source paths) outside logs/."""
        import zipfile
        bad = []
        for f in subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split():
            p = REPO / f
            if f.startswith("logs/") or f.endswith(".gz") or not p.is_file():
                continue
            data = p.read_bytes()
            if zipfile.is_zipfile(p):
                with zipfile.ZipFile(p) as z:
                    data = b"".join(z.read(n) for n in z.namelist())
            m = MACHINE_PATH.search(data)
            if m:
                bad.append(f"{f}: {m.group(0)!r}")
        self.assertEqual(bad, [])

if __name__ == "__main__":
    unittest.main()
