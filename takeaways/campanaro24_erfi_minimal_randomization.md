# Learning and Deploying Robust Locomotion Policies with Minimal Dynamics Randomization (ERFI)

| | |
|---|---|
| Authors | Luigi Campanaro, Siddhant Gangapurwala, Wolfgang Merkt, Ioannis Havoutis (Oxford) |
| Source | L4DC 2024, PMLR vol 242 |
| File | `resources/highp/campanaro24a.pdf` |
| Robots | ANYmal C, Unitree A1 |
| Topic | Replacing broad randomisation of physical parameters with random joint-torque injection |
| Relevance to DHAV-Hy top speed | **Medium.** It offers a lighter route to robustness. Heavy randomisation makes policies conservative (slow), as HACL and xTerra's README both warn. |

## Summary
Instead of randomising mass, centre of mass, gains, friction and so on, ERFI uses only two random torques:
- **RFI:** a random torque τ_r ~ U(±τ_r^lim) added to each joint at every PD step
- **RAO:** a random offset τ_o ~ U(±τ_o^lim) per joint, held constant for the whole episode

**ERFI-50** uses RFI in half the environments and RAO in the other half. Perturbing the base directly (forces above 5 N, torques above 3 N·m) led to an inefficient pronking gait, so only the joints are perturbed.

## Method details
- Torque: τ = K_p(q* − q) − K_d·q̇ + τ_r (+ τ_o). The extra torques exist only in training.
- Limits tested: 20/20, 30/30 and 40/40 N·m. **40 + 40 was most robust to added mass**, while 30/30 helped part of the range.
- Baseline "ActNetRand": actuator network + broad randomisation (as in Rudin 2021).
- Robustness tests: base mass, pushes 0-150 N, friction, gravity −18 to −2, an unmodelled Kinova arm mounted on top.

## Results
- ERFI-50 is about **53% better than RFI** on mass variation, and +61% with the unmodelled arm. It matches or beats ActNetRand.
- Deployed on ANYmal C (perceptive) and A1 (blind) without actuator modelling or explicit randomisation.

## Mapping onto DHAV-Hy
| Component | Applicable? | Notes |
|---|---|---|
| Per-episode joint torque offset (RAO) | **Yes, as training randomisation** | Mimics payload and centre-of-mass shifts (DHAV: 10 kg or more, ±7 cm in x and y, +14 cm in z) without changing hardware constants. The offset sizes must be scaled to DHAV's torques: legs 40 N·m (knee 80), wheel 14 N·m. |
| Per-step random torque (RFI) | Yes | Adds robustness to pushes |
| **Replacing** xTerra's randomisation | **Caution** | xTerra's payload, push, delay and noise randomisation is part of the task. ERFI should be **added** or used to **replace a subset**, not to remove the stock settings. |

## Proposed experiments
| ID | Change from the control | Hypothesis | Read |
|---|---|---|---|
| X1 | Replace the stock payload/centre-of-mass randomisation with ERFI-50 (offsets scaled to about 25% of each joint's limit) | Equal robustness to payload with less conservatism, so higher max vx | max vx; falls with 10 kg and centre-of-mass offsets |

## Verdict
**A useful robustness tool that is lighter than broad randomisation.** Worth one controlled experiment if randomisation turns out to cap speed.
