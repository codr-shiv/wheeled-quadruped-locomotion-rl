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
           "train/branches/eval_ft.py", "train/branches/evaluation_from_search.py", "scripts/mjlab/train.py", "scripts/export_deploy.py", "scripts/export_final.py",
           "configs/pipeline.yaml", "configs/branches/FT1.yaml")
# A path that exists on one PC only: a home folder (Linux / macOS / Windows) or a conda install. Built from parts so
# this file does not match itself.
MACHINE_PATH = re.compile("/" + "home/[A-Za-z0-9_.-]+|/" + "Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\" + "Users\\\\"
                          "|(?:mini|ana)" + "conda3|~/" + "interiit")
FOREIGN = re.compile(r"/home/\w+/interiit/(?!xterra_final_submission)|Downloads/|x_constrained_test")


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

    def test_no_machine_specific_paths(self):
        """No tracked file outside logs/ names a path of one PC (a home folder, a conda install). Run records under
        logs/ (and archived console logs) are excluded: they record where each run happened."""
        bad = []
        for f in tracked("*"):
            if f.startswith("logs/") or ".log" in Path(f).name:
                continue
            data = (REPO / f).read_bytes()
            if b"\0" in data[:8192]:   # binary: TorchScript files are checked below
                continue
            for m in MACHINE_PATH.finditer(data.decode("utf-8", "replace")):
                line = data[:m.start()].count(b"\n") + 1
                bad.append(f"{f}:{line}: {m.group(0)}")
        self.assertEqual(bad, [], "machine-specific paths")

    def test_torchscript_has_no_debug_paths(self):
        """final.pt keeps no TorchScript debug info: those records hold the exporting machine's absolute source
        paths (scripts/export_final.py save_portable)."""
        import zipfile
        for f in ("final.pt", "submission/final.pt"):
            with zipfile.ZipFile(REPO / f) as z:
                names = z.namelist()
                self.assertEqual([n for n in names if n.endswith(".debug_pkl")], [], f)
                for n in names:
                    self.assertIsNone(MACHINE_PATH.search(z.read(n).decode("latin-1")), f"{f}:{n}")

    def test_save_portable_drops_debug_info_only(self):
        import torch
        sys.path.insert(0, str(REPO / "scripts"))
        from export_final import save_portable

        net = torch.jit.script(torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ELU()))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.pt"
            save_portable(net, p)
            import zipfile
            self.assertFalse(any(n.endswith(".debug_pkl") for n in zipfile.ZipFile(p).namelist()))
            x = torch.randn(5, 4)
            self.assertTrue(torch.equal(torch.jit.load(str(p))(x), net(x)))


if __name__ == "__main__":
    unittest.main()
