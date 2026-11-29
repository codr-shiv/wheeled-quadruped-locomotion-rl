# Team 8914: technical report (outline; the PDF is built from this after the run)

1. Problem and constraints (problem statement, Review Meet 1, endterm guidelines).
2. Robot and motor model: official leg curve from iteration 0, flipped braking, DC wheel; constants as the single
   source of truth.
3. Training setup: PPO, symmetry, privileged critic, 6-frame history; the seven-stage pipeline (configs/pipeline.yaml).
4. Reward: the best_s2 reward set, with no explicit fall / termination penalty (a fixed one degraded yaw and power
   in the earlier lineage); the centre-of-gravity bound (novelty).
5. Sim-to-real measures:
   - per-wheel friction;
   - payload with the corner lane;
   - ADR over gains, effort, motor noise, mass, damping, wheel spin / roll friction and sensor noise;
   - forces anywhere;
   - 0-40 ms loop latency;
   - the IMU slow-down governor in the export (3.0 m/s cap for 0.6 s after a roll / pitch-rate jolt > 1.5 rad/s),
     never in training; `final_nogov.pt` as the fallback.

   Each measure is mapped to the sim-to-real gap review.
6. Evaluation:
   - deployability audit;
   - Terrain.py fresh seeds with Wilson intervals;
   - speed and CoT;
   - push recovery;
   - payload;
   - latency;
   - the sensitivity sweep.
7. Ablations and the earlier lineage. Evaluation-only, from docs/: corner lane, KL anchor, ride term, fix 10, forces
   stage, governor.
8. Timeline (docs/DEPLOYABILITY_RESEARCH.md, docs/handover/AUTONOMOUS_RUN_REPORT.md, logs/pipeline/pipeline.log).
9. Sources and licences (licenses/README.md): mjlab, rsl_rl, MuJoCo / MuJoCo-Warp, PyTorch; papers as cited in the
   code docstrings:
   - robot_lab, legged_gym, Lee et al. 2405.01792, Hound 2312.17507, Akkaya et al. 1910.07113;
   - Extreme Parkour 2309.14341, CaT 2403.18765, Kim et al. 2308.12517, Mittal et al. 2403.04359;
   - HIMLoco 2312.11460, Margolis et al. 2205.02824.
