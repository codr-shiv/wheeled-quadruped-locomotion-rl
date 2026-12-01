# DHAV-Hy High-Speed Locomotion — Research Compendium (team document)

| | |
|---|---|
| Source | Internal team compendium dated 29 Oct 2026, 26 pages, written **before the challenge repo was shared** |
| File | `resources/rest/DHAV-Hy High-Speed Locomotion — Research Compendium.pdf` |
| Type | **A secondary source:** a literature survey and plan, not a paper |
| Relevance | **High as a map of the field and a checklist.** Some of its assumptions are now **superseded by facts from the repo**; see below. |

## What it contains
1. A breakdown of the problem statement: scoring weights, requirements, design implications.
2. A table of comparable wheeled-legged robots.
3. Foundations of the standard RL recipe.
4. Blind velocity estimation methods.
5. High-speed tricks.
6. Wheeled-legged RL literature and wheel-specific tricks.
7. Cost of transport and energy.
8. How to train for each robustness requirement.
9. Sim-to-real and Raspberry Pi deployment.
10. Simulators and codebases.
11. A **reward-term catalogue with weights from many papers**.
12. A recommended approach, training plan and our own evaluation suite.
13. Open questions for xTerra.

## Facts from it worth keeping
- **Scoring:** real 100 m dash 60%; **hidden simulation evaluation 25%** ("more rigorous" than the real run, and a **safety gate** before the robot run); report 10%; novelty presentation 5%.
- **The push:** 250 N for 0.1 s = 25 N·s, a velocity kick of about 0.8 m/s on 22 + 10 kg, or 1.1 m/s without payload. **Test pushes at every payload.**
- **Wheel-specific tricks gathered from the literature:**
  - Keep wheel velocities in the input; drop wheel angles (DHAV already zeroes them).
  - Exclude wheels from action-rate and joint-velocity penalties.
  - Penalise wheel slip as rim speed against ground speed.
  - Give wheel acceleration only a tiny penalty.
  - Exclude wheel contacts from the collision penalty.
  - Add a feed-forward **v_cmd / r** to the wheel targets so the policy only learns a correction. This can be done **inside `final.pt`**, because the command is an input; that keeps the contract.
- **Velocity projection bonus** (Lee 2024): a reward v_cmd·v that pays for going faster in the commanded direction. Good for a dash.
- **Stall penalty** (Chamorro 2024): −1 if speed < 0.1 m/s while far from the goal. Stops the "stand still" optimum at the start line.
- **Tighten posture penalties at high speed** (BlackPanther2): orientation −5 → −100, and **terminate around 45°** in training to keep a margin below the 70° failure.
- **Our evaluation suite** (Section 12.3): 100 m from standstill over 100 seeds, payload and centre-of-mass corners, pushes at 0, 2 and max speed, 10 cm obstacles, yaw steps at top speed, friction 0.3-1.2, cost of transport at 1, 3 and max speed, self-collision count, MuJoCo replay.
- **Licence caution:** HIMLoco code is CC BY-NC-SA, so reimplement it rather than copying.

## Assumptions now superseded by the repo
| Compendium assumption | What the repo says |
|---|---|
| About 5 m/s on wheels; wheel specs unknown | Wheel limit **40 rad/s × 0.086 m = 3.44 m/s** for rolling (45 rad/s is the zero-torque no-load speed). Faster than that **needs the legs**. xTerra's baseline reaches 5.54 m/s. |
| Motor models still to be added | The repo already has a linear DC-motor torque-speed drop-off in `dhav1w_constants.py`. **Hardware constants must not change.** |
| Isaac Lab / robot_lab as the training stack; export to ONNX | The repo uses **mjlab (MuJoCo-Warp) + rsl_rl**. Submission is a **TorchScript `final.pt` + `deploy.yaml`**. The evaluator only builds the fixed 57/60-input frame. |
| Leaderboard: "velocity plus stability pass/fail" | Leaderboard = max vx without falling, scored from `main` every 4 days. Our estimate is that it commands at the policy's `lin_vel_x` maximum from `deploy.yaml`. |
| Randomise mass 0-12 kg; friction 0.2-1.5 | The repo already randomises payload (trunk 6.8-18.65 kg, centre of mass redrawn every 4-6 s) and friction. Widen only with care, since too much randomisation slows the policy (HACL, xTerra's README). |

## Verdict
**Use it as the survey layer and checklist.** Its reward catalogue and evaluation suite are directly reusable. Where it conflicts with the repo, the repo wins.
