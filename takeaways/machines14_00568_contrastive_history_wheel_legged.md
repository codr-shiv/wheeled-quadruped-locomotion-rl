# Robust Locomotion Control of Quadrupedal Wheel-Legged Robots via Contrastive History-Aware Reinforcement Learning in Complex Environments

| | |
|---|---|
| Source | *Machines* 2026, 14, 568 (MDPI), 29 pages |
| File | `resources/rest/machines-14-00568-v2.pdf` |
| Robot | Quadrupedal wheel-legged robot; checked across simulators, then real robot |
| Topic | HIM-style implicit state estimation (prototypical contrastive learning over proprioceptive history), applied to a **wheel-legged** robot |
| Relevance to DHAV-Hy top speed | **Medium.** Confirms that the HIM recipe transfers to wheeled-legged robots. Reports robustness gains rather than speed. |

## Summary
One-stage training: from proprioceptive history, the network extracts an **explicit kinematic response** (velocity) and **implicit terrain and external-force representations**, using SwAV-style prototypical contrastive learning (as in HIM, 2312.11460). This avoids explicit terrain regression and force sensors, and the two-stage imitation information loss. It adds a composite reward and a **progressive curriculum with large-scale randomisation**. Zero-shot sim-to-real.

## Key numbers
- Under external disturbances, **sideways velocity tracking error drops from 0.2421 to 0.1319 m/s**.
- Better sample efficiency than two-stage baselines.

## Method notes
- Observations are scaled by fixed factors before entering the network.
- Reward (their Table 1): linear and angular tracking, height tracking, z-velocity, joint torque, joint velocity, joint-limit dead zones, joint acceleration, second-order action smoothness, collisions, base orientation. A standard set, close to xTerra's.
- It uses a history window (length in their Section 2) as the contrastive source.

## Mapping onto DHAV-Hy
| Component | Applicable? | Notes |
|---|---|---|
| HIM-style contrastive estimator on a wheel-legged robot | **Yes, inside `final.pt`** | Evidence that experiment I2 (HIM latent) should transfer to DHAV |
| Robustness to pushes and sideways error | Relevant to the 250 N push test | Measure sideways error after the push |

## Verdict
**Corroborating evidence for the HIM-style estimator on wheeled-legged robots.** No new mechanism beyond HIM.
