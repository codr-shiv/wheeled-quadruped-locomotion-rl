# Kinematics Modeling of a Hybrid Wheeled-Leg Planetary Rover

| | |
|---|---|
| Authors | Javier Hidalgo, Florian Cordes (DFKI Robotics Innovation Center) |
| Source | i-SAIRAS (space robotics symposium) |
| File | `resources/highp/6453_121004_Kinematics_Modeling_of_a_Hybrid_Wheeled-Leg_Planetary_Rover_iSAIRAS_Hidalgo.pdf` |
| Robot | Sherpa: a planetary rover with actively actuated wheeled legs |
| Topic | A full 6-DoF kinematic model for wheeled-leg rovers, used for odometry (dead reckoning) and pose estimation |
| Relevance to DHAV-Hy top speed | **Very low.** Slow rover odometry, no control or learning. |

## Summary
Builds the composite kinematics of a hybrid wheeled-leg rover by chaining per-leg transforms and Jacobians, including the wheel-ground contact angle and slip around the contact. The model propagates the rover's pose for a pose estimator. Simulation results only.

## Takeaways for DHAV-Hy
- Leg-wheel kinematics and slip terms could, in principle, give a velocity estimate from joint encoders. In our RL setup, a learned estimator (HIM, MUJICA, Ji 2022) does that job.

## Verdict
**Background only.**
