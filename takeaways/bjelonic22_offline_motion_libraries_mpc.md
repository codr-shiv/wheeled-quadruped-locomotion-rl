# Offline Motion Libraries and Online MPC for Advanced Mobility Skills

| | |
|---|---|
| Authors | Marko Bjelonic, Ruben Grandia, Moritz Geilinger, Oliver Harley, Vivian S. Medeiros, Vuk Pajovic, Edo Jelavic, Stelian Coros, Marco Hutter (ETH Zurich) |
| Source | International Journal of Robotics Research, 2022 |
| File | `resources/rest/bjelonic-et-al-2022-offline-motion-libraries-and-online-mpc-for-advanced-mobility-skills.pdf` |
| Robots | ANYmal and its wheeled ("roller-walking") version |
| Topic | Reusing offline-optimised trajectories as the cost of an online MPC, to perform complex manoeuvres reliably |
| Relevance to DHAV-Hy top speed | **Low.** A model-based pipeline for acrobatic and long-horizon skills. |

## Summary
Trajectories are generated offline (by trajectory optimisation or sampling) and composed from a **motion library**. They then serve as the tracking cost for an online MPC, which blends smoothly between motions even at discontinuous transitions and corrects for disturbances. Five planning algorithms are compared. An obstacle course is completed at up to 1.5 m/s.

## Takeaways for DHAV-Hy
- Reference motions can guide behaviour without hand-tuning on the robot. The RL equivalent is motion priors or imitation (see AMP, 2203.15103). One option for teaching a leg-assisted sprint gait above 3.44 m/s: generate a reference offline, then use it as a style or imitation reward.
- Otherwise, MPC isn't applicable to a single-policy submission.

## Verdict
**Background.**
