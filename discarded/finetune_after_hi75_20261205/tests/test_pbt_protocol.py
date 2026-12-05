"""PBT protocol pieces (fine_tune/PBT_PORT_PLAN.md D.1, D.2, D.6, G.3, G.6, J.4): CPU only, synthetic hub."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
import common as K  # noqa: E402
import coordinator as CO  # noqa: E402
import worker as W  # noqa: E402


def cfg(tmp: Path) -> dict:
    C = K.load_cfg()
    C = copy.deepcopy(C)
    C["hub"]["root"] = str(tmp)
    return C


class TestConfig(unittest.TestCase):
    def test_answers_in_config(self):   # user 2026-12-01 answers (plan header)
        C = K.load_cfg()
        self.assertEqual(C["members"], ["m0", "m1", "m2", "m3", "m4"])
        self.assertEqual(C["initial_scales"], {"m0": {}, "m1": {"G1": 2.0}, "m2": {"G2": 0.5}, "m3": {"G3": 2.0},
                                               "m4": {"G4": 0.5}})
        self.assertEqual((C["iters_arg"], C["rounds_max"], C["anchor_beta"]), (501, 8, 0.3))
        self.assertEqual(C["ref"]["stage"], "S4V")
        self.assertEqual(C["eval"]["speed_cmds"], [5.0, 5.5, 6.0, 6.5])
        self.assertNotIn("deadline", C)
        P = yaml.safe_load(open(REPO / "configs/pipeline.yaml"))
        self.assertEqual(P["gates"]["screen"]["default"], "broad")   # Q6
        self.assertEqual(P["gates"]["workers"], 8)                   # Q17

    def test_validate_instruction(self):
        C = K.load_cfg()
        ins = {"round": 1, "member": "m1", "parent": {"path": "ref/model_REF.pt", "sha256": "x"}, "scales": {"G1": 2.0},
               "seed": 1001, "iters_arg": 501, "code_hash": "h"}
        self.assertIsNone(K.validate_instruction(ins, C))
        for k, v in (("scales", {"G9": 1.0}), ("scales", {"G1": 5.0}), ("iters_arg", 500)):
            bad = {**ins, k: v}
            self.assertIsNotNone(K.validate_instruction(bad, C), (k, v))
        self.assertIsNotNone(K.validate_instruction({k: v for k, v in ins.items() if k != "seed"}, C))


class TestSegment(unittest.TestCase):
    def test_segment_config_differs_only_in_fine_tune(self):
        with tempfile.TemporaryDirectory() as d:
            p = W.segment_config({"scales": {"G3": 2.0}}, Path(d) / "pipeline.yaml")
            a = yaml.safe_load(open(p))
            b = yaml.safe_load(open(REPO / "configs/pipeline.yaml"))
            self.assertEqual(a.pop("fine_tune"), {"scales": {"G3": 2.0}, "freeze_forces": False})   # no env: as round 1
            self.assertEqual(a, b)
            p = W.segment_config({"scales": {"G3": 2.0}, "env": {"freeze_forces": True}}, Path(d) / "p2.yaml")
            a = yaml.safe_load(open(p))
            self.assertEqual(a.pop("fine_tune"), {"scales": {"G3": 2.0}, "freeze_forces": True})      # v2 option B
            self.assertEqual(a, b)

    def test_env_and_cmd(self):
        with tempfile.TemporaryDirectory() as d:
            H = Path(d)
            C = cfg(H)
            K.write_json(H / "ref" / "ref_meta.json", {"cap": 6.5, "sha256": "x"})
            ins = {"round": 2, "member": "m3", "seed": 2003, "iters_arg": 501, "scales": {"G3": 2.0},
                   "parent": {"path": "rounds/r01/m3/out/model_500.pt"}}
            import os
            os.environ["XT_REWARD_SCALES"] = "{}"
            os.environ["XT_E2E_PHASE"] = "S6_G"
            try:
                env = W.segment_env(C, H, ins, H / "cfg.yaml")
            finally:
                os.environ.pop("XT_REWARD_SCALES")
                os.environ.pop("XT_E2E_PHASE")
            self.assertNotIn("XT_REWARD_SCALES", env)
            self.assertNotIn("XT_E2E_PHASE", env)
            self.assertEqual(env["XT_E2E_CAP"], "6.5")
            self.assertEqual(env["XT_ANCHOR_BETA"], "0.3")
            self.assertEqual(env["XT_ANCHOR_CKPT"], str(H / "ref" / "model_REF.pt"))
            self.assertEqual(env["XT_CARRY_CURRICULUM"], "1")
            self.assertEqual(env["XT_E2E_CONFIG"], str(H / "cfg.yaml"))
            cmd = W.train_cmd(C, H, ins)
            for a, b in (("--task", "xTerra-Mjlab-Velocity-Dhav1w-E2E-PBT"), ("--max_iterations", "501"),
                         ("--seed", "2003"), ("--run_name", "pbt_r02_m3"), ("--num_envs", "4096"),
                         ("--warm_start", str(H / "rounds/r01/m3/out/model_500.pt"))):
                self.assertEqual(cmd[cmd.index(a) + 1], b)

    def test_log_checks(self):
        with tempfile.TemporaryDirectory() as d:
            H = Path(d)
            C = cfg(H)
            ref = H / "ref" / "model_REF.pt"
            ok = (f'[XT_PBT_SCALES] {{}}\n[XT_PBT_SCALES] {{"G3": 2.0}}\n[INFO] AnchoredPPO: beta=0.3 reference={ref}\n'
                  "[INFO] warm start: actor + critic transferred; optimizer\n[INFO] terrain levels restored (mean 5.9)\n")
            c = W.log_checks(C, H, {"scales": {"G3": 2.0}}, ok)
            self.assertTrue(c["scales_ok"] and c["warm_start_ok"] and c["anchor_ok"])
            self.assertFalse(W.log_checks(C, H, {"scales": {"G1": 2.0}}, ok)["scales_ok"])
            self.assertFalse(W.log_checks(C, H, {"scales": {}}, ok.replace("beta=0.3", "beta=0.1"))["anchor_ok"])
            self.assertFalse(W.log_checks(C, H, {"scales": {}}, ok.replace("terrain levels", "x"))["warm_start_ok"])
            self.assertEqual(W.health_of(c, None, None), "crashed")
            self.assertEqual(W.health_of({**c, "anchor_ok": False}, None, Path("x")), "anchor_missing")
        self.assertAlmostEqual(W.s_per_it("Iteration time: 2.00s\nIteration time: 3.00s\nIteration time: 2.50s"), 2.5)


def fake_hub(H: Path, C: dict, rounds: int) -> None:
    """Instructions / done / decisions of a 2-member search: r1 both from REF, r2 m1 copies m0."""
    K.write_json(H / "ref" / "ref_meta.json", {"source": "logs/pipeline/S4V/selected/model_3000.pt", "sha256": "R",
                                                "cap": 6.5})
    K.write_json(H / "state.json", {"code_hash": "c", "git_head": "g", "members": {}, "best_F_by_round": {},
                                    "history": []})
    for r in range(1, rounds + 1):
        for m in ("m0", "m1"):
            if r == 1:
                par = {"kind": "REF", "path": "ref/model_REF.pt", "sha256": "R"}
            else:
                pm = "m0"
                par = {"kind": "member", "round": r - 1, "member": pm, "path": f"rounds/r{r - 1:02d}/{pm}/out/model_500.pt",
                       "sha256": f"o{r - 1}{pm}"}
            K.write_json(K.mdir(H, r, m) / "instruction.json", {"round": r, "member": m, "seed": 1000 * r + int(m[1]),
                                                                "iters_arg": 501, "scales": {"G1": float(r)},
                                                                "parent": par})
            K.write_json(K.mdir(H, r, m) / "done.json", {"health": "ok", "sha256": f"o{r}{m}",
                                                         "path": f"rounds/r{r:02d}/{m}/out/model_500.pt"})


class TestCoordinator(unittest.TestCase):
    def test_stop_rules(self):
        C = K.load_cfg()
        st = {"best_F_by_round": {"1": 1.0, "2": 1.5, "3": 2.0, "4": 1.9}}
        self.assertIn("stalled", CO.stop_reason(C, st, 4))          # 1.9 < 1.0 + 1.0
        st["best_F_by_round"]["4"] = 2.0
        self.assertIsNone(CO.stop_reason(C, st, 4))                  # 2.0 >= 2.0
        self.assertIsNone(CO.stop_reason(C, {"best_F_by_round": {"1": 0, "2": 0, "3": 0}}, 3))   # never before round 4
        self.assertIn("round limit", CO.stop_reason(C, {"best_F_by_round": {}}, 8))
        two = {"best_F_by_round": {}, "history": [{"round": 1, "rank": []}, {"round": 2, "rank": ["m0"]},
                                                    {"round": 3, "rank": []}]}
        self.assertIn("vetoed", CO.stop_reason(C, two, 3))
        self.assertIsNone(CO.stop_reason(C, {**two, "history": two["history"][:2]}, 2))
        st = {"best_F_by_round": {"1": None, "4": None}}
        self.assertIn("stalled", CO.stop_reason(C, st, 4))           # nobody eligible in either round

    def test_lineage_and_instructions(self):
        with tempfile.TemporaryDirectory() as d:
            H = Path(d)
            C = cfg(H)
            fake_hub(H, C, 3)
            L = CO.lineage(C, H, "m1", 3)
            self.assertEqual([(s["round"], s["member"]) for s in L["segments"]], [(1, "m0"), (2, "m0"), (3, "m1")])
            self.assertEqual(L["segments"][0]["parent_sha256"], "R")
            self.assertEqual(L["segments"][-1]["out_sha256"], "o3m1")
            self.assertEqual(L["ref"]["cap"], 6.5)

    def test_write_instructions_from_decision(self):
        with tempfile.TemporaryDirectory() as d:
            H = Path(d)
            C = cfg(H)
            C["members"] = ["m0", "m1", "m2"]
            fake_hub(H, C, 1)
            K.write_json(K.mdir(H, 1, "m2") / "done.json", {"health": "ok", "sha256": "o1m2",
                                                            "path": "rounds/r01/m2/out/model_500.pt"})
            K.write_json(K.rdir(H, 1) / "decision.json", {"actions": {
                "m0": {"action": "continue", "parent": "m0", "scales": {"G1": 2.0}},
                "m1": {"action": "exploit", "parent": "m0", "scales": {"G1": 2.5, "G2": 0.8, "G3": 1.0, "G4": 1.25}},
                "m2": {"action": "restart_from_ref", "parent": "REF", "scales": {"G3": 2.0}}}})
            st = {"code_hash": "c", "members": {m: {"scales": {}} for m in C["members"]}}
            CO.write_instructions(C, H, st, 2)
            i0, i1, i2 = (K.read_json(K.mdir(H, 2, m) / "instruction.json") for m in C["members"])
            self.assertEqual((i0["parent"]["member"], i0["parent"]["sha256"], i0["seed"]), ("m0", "o1m0", 2000))
            self.assertEqual((i1["parent"]["member"], i1["scales"]["G1"], i1["seed"]), ("m0", 2.5, 2001))
            self.assertEqual((i2["parent"]["kind"], i2["scales"]), ("REF", {"G3": 2.0}))
            self.assertEqual(st["members"]["m1"]["scales"]["G4"], 1.25)


if __name__ == "__main__":
    unittest.main()


class TestStopOnlyWithoutProgress(unittest.TestCase):
    """user 2026-12-05: 'everyone vetoed twice' ends the search only if the vetoed members stopped improving."""

    def test_progress_keeps_running_stall_stops(self):
        import tempfile
        sys.path.insert(0, str(REPO / "fine_tune" / "pbt"))
        import common as K2
        import coordinator as CO2
        with tempfile.TemporaryDirectory() as t:
            C = {"hub": {"root": t}, "rounds_max": 6, "early_stop": {"from_round": 9, "window": 2, "min_gain": 0.5}}
            st = {"history": [{"round": 1, "rank": []}, {"round": 2, "rank": []}], "best_F_by_round": {}}
            def dec(r, rows):
                K2.write_json(K2.rdir(Path(t), r) / "decision.json", {"rows": rows})
            dec(1, {"m0": {"F": 30.0, "P_pen": 10.0}, "m1": {"F": None, "P_pen": None}})
            dec(2, {"m0": {"F": 70.0, "P_pen": 9.0}})
            self.assertIsNone(CO2.stop_reason(C, st, 2))              # 20 -> 61: still improving
            dec(2, {"m0": {"F": 25.0, "P_pen": 5.0}})
            self.assertIn("no progress", CO2.stop_reason(C, st, 2))   # 20 -> 20
