"""fine_tune/pbt/resume.py (auto-resume after a reboot): opt-out files, archiving of interrupted segments. CPU only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
import common as K  # noqa: E402
import resume as R  # noqa: E402


def setup_hub(d: Path) -> tuple[dict, Path, Path]:
    H = d / "hub"
    C = {"members": ["m0", "m1"], "run_prefix": "pbt", "_path": str(d / "pbt.yaml"), "hub": {"root": str(H)}}
    K.write_json(H / "state.json", {"round": 2, "phase": "round", "running_train": "r02/m0", "running_eval": None,
                                    "code_hash": "x", "decisions_log": []})
    for m in ("m0", "m1"):
        K.write_json(K.mdir(H, 2, m) / "instruction.json", {"round": 2, "member": m, "seed": 2000})
    (K.mdir(H, 2, "m0") / "train.log").write_text("Learning iteration 494/501\n")
    (K.mdir(H, 2, "m0") / "work").mkdir()
    run = d / "tb" / "2026-12-02_02-20-11_pbt_r02_m0"
    (run / "params").mkdir(parents=True)
    (run / "model_400.pt").write_text("x")
    return C, H, run


class TestResume(unittest.TestCase):
    def run_main(self, C, H, run, args=("--no-launch",)):
        with mock.patch.object(R.K, "load_cfg", return_value=C), mock.patch.object(R.K, "hub", return_value=H), \
                mock.patch.object(R, "unit_active", return_value=False), \
                mock.patch.object(R, "run_dirs", side_effect=lambda C_, r, m: [run] if (m == "m0" and run.exists()) else []), \
                mock.patch.object(sys, "argv", ["resume.py", *args]):
            return R.main()

    def test_interrupted_segment_is_archived_whole_and_state_cleared(self):
        with tempfile.TemporaryDirectory() as d:
            C, H, run = setup_hub(Path(d))
            self.assertEqual(self.run_main(C, H, run), 0)
            M = K.mdir(H, 2, "m0")
            self.assertEqual(sorted(p.name for p in M.iterdir()), ["instruction.json"])   # ready to re-run
            arch = list((H / "_discarded").glob("r02_m0_interrupted_*"))
            self.assertEqual(len(arch), 1)
            self.assertTrue((arch[0] / "runs" / run.name / "model_400.pt").exists())
            self.assertTrue((arch[0] / "r02" / "m0" / "train.log").exists())
            self.assertIn("NOT evidence", json.load(open(arch[0] / "MOVED.json"))["why"])
            st = K.read_json(H / "state.json")
            self.assertIsNone(st["running_train"])
            self.assertIn("[recovery]", st["decisions_log"][-1]["what"])
            self.assertEqual(list(K.mdir(H, 2, "m1").iterdir())[0].name, "instruction.json")   # untouched

    def test_opt_out_files_block_resume(self):
        for f in ("NO_AUTORESUME", "STOPPED", "STOP"):
            with tempfile.TemporaryDirectory() as d:
                C, H, run = setup_hub(Path(d))
                (H / f).write_text("x")
                self.assertEqual(self.run_main(C, H, run), 0)
                self.assertTrue((K.mdir(H, 2, "m0") / "train.log").exists(), f)   # nothing moved
                self.assertFalse((H / "_discarded").exists(), f)

    def test_dry_moves_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            C, H, run = setup_hub(Path(d))
            self.run_main(C, H, run, ("--dry",))
            self.assertTrue((K.mdir(H, 2, "m0") / "train.log").exists())
            self.assertTrue(run.exists())


if __name__ == "__main__":
    unittest.main()
