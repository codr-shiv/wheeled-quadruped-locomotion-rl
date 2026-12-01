"""The S5 (latency steps) and S6 (speed) stage entries as they were in configs/pipeline.yaml until 2026-11-30 ~16:50,
when the user set S5 / S6 aside and the stage list became S0..S4. Their orchestrator logic (run_s5, run_s6,
S6 fixed phases, adopt, latency selection) is kept for later, so its tests run against this legacy stage list."""
import copy

LEGACY_S5_S6 = [
    {"name": "S5", "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S5", "iterations": 5000, "min": 2000, "warm": "S4",
     "anchor": True, "exit": "adr_complete_1000"},
    {"name": "S6", "task": "xTerra-Mjlab-Velocity-Dhav1w-E2E-S6", "iterations": 3500, "min": 1000, "warm": "S5",
     "anchor": True, "exit": "cap_steps", "optional": True},
]


def legacy(P: dict) -> dict:
    """P with stages S0..S4 followed by the legacy S5 and S6."""
    Q = copy.deepcopy(P)
    Q["stages"] = [s for s in Q["stages"] if s["name"] in ("S0", "S1", "S2", "S3", "S4")] + copy.deepcopy(LEGACY_S5_S6)
    # final of the S5 / S6 chain (before 2026-12-01): S5 / S6 candidates, clamps 3.44 / 3.8
    Q["final"] = {k: v for k, v in Q.get("final", {}).items() if k not in ("candidates", "fallback")}
    Q["final"]["vx_clamps"] = [3.44, 3.8]
    return Q
