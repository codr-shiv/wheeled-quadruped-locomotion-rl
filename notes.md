Wheeled Quadruped Modelling
intro-to-quaternions
2003.01440 - Section II, Appendix
1809.03557 - Section II
6453_121004 - Sections II and IV
2606.26313 - Skip irrelevant parts

RL Stuff
2010.11251v1
2109.11978v3
campanaro24a
2111.01674

Isaac Sim
2502.07380v2


https://github.com/DeepRoboticsLab/rl_training
https://github.com/DeepRoboticsLab/Lite3_rl_deploy
https://github.com/ZhichengSong6/FLORES



https://arxiv.org/pdf/2609.13289

https://arxiv.org/abs/2312.17507

https://arxiv.org/html/2403.10723v4

https://arxiv.org/pdf/2605.27909

https://arxiv.org/pdf/2505.18429v2
Body pitch and roll rates: penalise them, weighted up strongly at high command
angular acceleration (rate of change of the body’s rotation): penalise it to discourage the slamming pitch oscillations a gallop produces.
31-oct : install mujocu, do baselining on repos


Evaluation Process and Leaderboard
 * The initial leaderboard acts as a stability check; policies must pass this simulation check to be deployed on actual hardware.
 * While the leaderboard displays the maximum achievable speed, this metric is only a signal and does not impact the final evaluation score.
 * The final evaluation in Guwahati consists of a rigorous hidden simulation test followed by a physical hardware run.
 * Before the 100-meter dash, teams undergo a 30-second hardware test to evaluate basic controllability, payload handling, and obstacle clearance (e.g., 10cm obstacles).
 * Missing inference deadlines results in invalid outputs, leading to high penalties or a failed run.
100-Meter Dash Mechanics and Scoring
 * The dash takes place in a straight line on a football or hockey field.
 * If it rains, the event moves indoors onto low-friction marble tiles, requiring teams to use domain randomization to handle unpredictable surface slip.
 * Scoring is heavily weighted toward peak/instantaneous velocity and Cost of Transport (COT).
 * COT is calculated by summing the instantaneous power draw (torque multiplied by velocity) at every step and dividing it by the 100-meter distance.
 * A human pilot uses a drone remote with velocity commands (VX, VY, VR) to steer the robot like an RC car, keep it in a straight line, avoid natural ground obstacles, and manually bring it to a stop without assist features.
 * A teammate is responsible for manually starting and stopping the clock.
Payload and Stability Rules
 * Robots may be tested with no payload, a 2kg payload, or a 5kg payload.
 * Payloads may be asymmetric or actively moving (e.g., a swinging mechanism), forcing the policy to dynamically adjust to a shifting center of mass.
 * Successfully carrying heavier payloads does not award extra points for the run itself, though it benefits the team's technical presentation.
 * Stability failures are strictly defined as falling over (exceeding a 70-degree angle), self-collision, or highly erratic motions like drifting at zero velocity or jumping in place.
 * If a robot falls due to a policy error, the team will not receive a second attempt.
Hardware Specifications and Policy Constraints
 * Teams must use a single end-to-end policy running at 50 Hz, meaning mode-switching mid-run is strictly prohibited.
 * Recurrent architectures like GRUs and Transformers are permitted for the policy.
 * The low-level control loop runs at 200 Hz.
 * There are 16 action outputs, formulated as the difference from the robot's nominal stance position angles.
 * Actuator limits are 40 Nm of torque and 19 rad/s for hips and thighs.
 * Knee limits are 80 Nm of torque and 9 to 9.5 rad/s.
 * Wheel limits are 14 Nm of torque and a maximum speed of 40 rad/s.
 * The robot operates on a 7S battery, which will experience voltage sag under load, naturally reducing top speed and torque.
 * Teams are advised to rely on filtered IMU data, joint states, and encoder-derived velocity/position rather than torque or current readings.
 * The simulation currently does not model delays or latency, and domain randomization fails at boundary extremes (e.g., commanding 70 rad/s when the physical wheel caps at 40 rad/s).
 * Teams cannot rent the official robot for pre-event testing, but they can test policies on similar institutional robots, as minor hardware variances in gear ratios and efficiency drops should be handled by a robust policy.



5 nov - galloping karo, single policy, wheel lagake