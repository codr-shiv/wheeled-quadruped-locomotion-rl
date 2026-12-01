# Learning-Based Hybrid Locomotion Control for a Heavy Wheeled-Legged Robot in Challenging Terrains

| | |
|---|---|
| Authors | Jinmian Hou, Kang Wang, Hui Chai, Wei Xu, Yibin Li, Rui Song, Tuo Liu, Guoteng Zhang (Shandong University, China North Vehicle Research Institute) |
| Source | Journal of Intelligent & Robotic Systems (2026) 112:92, DOI 10.1007/s10846-026-02423-8 |
| File | `resources/rest/s10846-026-02423-8.pdf` |
| Robot | HWS: **340 kg** wheeled-legged quadruped, 16 joints, solid wheels, about 98 cm tall |
| Topic | End-to-end RL for a heavy wheeled-legged robot: asymmetric actor-critic, history estimator, heuristic foot-placement reward |
| Relevance to DHAV-Hy top speed | **Medium-high.** Same morphology (16 joints, wheels on legs), **3.80 m/s measured outdoors**, and two rewards aimed squarely at **high-speed stability** and **load balancing**. |

## Summary
Asymmetric actor-critic PPO with a history-based state estimator trained from privileged information. The reward has three parts: r = r_task + r_regularise + r_heuristic.
- **Task:** velocity tracking.
- **Regularisation:** action smoothing, collisions.
- **Heuristic:** a planned foot position that stops the wheels drifting.

Heavy robots rarely lift their legs, so rolling wheels **drift** away from their nominal positions under the shoulders, especially on soft or slippery ground. The heuristic term corrects for that. Field tests on gobi desert, gravel, meadow and wetland on a high plateau; **3.80 m/s** maximum outdoors. Degrades gracefully with slow actuators.

## Method details
- **Planned wheel position (Eq. 2):** p_xy,d^i = p_hip^i + k·ṗ_torso,d with **k = 0.5**, horizontal plane only. That's the hip position projected forward by half the commanded velocity, a Raibert-style placement.
- **Heuristic reward (Eq. 3):** r_th = Σ_i ‖p_xy,d^i − p_xy,f^i‖², penalised. The authors find it **"critical for maintaining limb symmetry, reducing joint strain, and improving high-speed stability."**
- **Power-distribution reward:** penalises **variance of power across motors**, so no single motor overheats first.
- **Estimator:** MLP over a bounded proprioceptive history (they warn that too long a window hurts). It's trained with privileged supervision, and its output goes to the actor.

## Mapping onto DHAV-Hy
| Component | Applicable? | Notes |
|---|---|---|
| **Wheel position target p_hip + 0.5·v_cmd, as a penalty** | **Yes**: reward only, from simulator wheel positions | Directly targets high-speed stability and symmetric legs on a wheeled robot. k = 0.5 is given. |
| **Power-variance penalty across motors** | **Yes** | Addresses the same "one motor saturates first" problem as Hound's gait reward, but without a contact-pattern assumption. A better fit for a rolling robot. |
| History estimator | Yes (inside `final.pt`) | Same family as HIM and concurrent estimation |

## Proposed experiments
| ID | Change from the control | Hypothesis | Read |
|---|---|---|---|
| W1 | + wheel-placement penalty (k = 0.5) | Straighter, more stable running near top speed; less splaying | max vx, sideways drift, hip-joint deviation |
| W2 | + motor power-variance penalty | Load spread across legs and wheels; delayed saturation | max vx; per-motor torque and power at top speed |

## Verdict
**One of the most directly relevant wheeled-legged papers.** Both reward terms are simple, specified (k = 0.5) and contract-safe.
