# Showreel: main-branch submission (official XTerra leg curve)

All clips: 10 kg payload at a random offset, pushes up to 250 N, robot parameters randomised within best_s2 training ranges. Pushes: 250 N down on the front of the hull or sideways on the body, 100 N on a wheel.

## 1. 100 m dash
The scored event: top speed held over 100 m from a standing start, command 5.5 m/s.

Result: no fall, 100.0 m in 20.02 s, max tilt 20.8 deg, payload offset [6.4, 3.8, 7.9] cm, **100 m in 20.02 s**

| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |
|---|---|---|---|
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [5.15, 0.06, -0.0] | 20.8 |

## 2. Turning at speed
Turns at 5.5 m/s and 3 m/s, each at the highest yaw rate the controller allows at that speed.

Result: no fall, 52.9 m in 17.0 s, max tilt 7.0 deg, payload offset [3.8, -0.9, 13.0] cm

| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |
|---|---|---|---|
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [3.16, -0.02, 0.02] | 6.1 |
| Turn left at 5.5 m/s | [5.5, 0.0, 0.5] | [5.61, 0.17, 0.16] | 4.3 |
| Turn right at 5.5 m/s | [5.5, 0.0, -0.5] | [5.6, -0.1, -0.14] | 2.8 |
| Slow to 3 m/s | [3.0, 0.0, 0.0] | [2.97, -0.0, -0.01] | 3.4 |
| Turn left at 3 m/s | [3.0, 0.0, 0.98] | [3.02, 0.05, 0.67] | 3.0 |
| Turn right at 3 m/s | [3.0, 0.0, -0.98] | [3.04, -0.05, -0.68] | 4.5 |

## 3. Omnidirectional control
Sideways +/-1 m/s, spin +/-1.5 rad/s, forward and sideways together, reverse, and holding still.

Result: no fall, 3.2 m in 20.0 s, max tilt 9.7 deg, payload offset [2.1, -6.4, 7.1] cm

| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |
|---|---|---|---|
| Sideways left, 1 m/s | [0.0, 1.0, 0.0] | [-0.05, 0.87, 0.0] | 7.6 |
| Sideways right, 1 m/s | [0.0, -1.0, 0.0] | [-0.03, -0.89, -0.01] | 2.8 |
| Spin left, 1.5 rad/s | [0.0, 0.0, 1.5] | [0.1, 0.03, 1.45] | 2.3 |
| Spin right, 1.5 rad/s | [0.0, 0.0, -1.5] | [0.09, -0.07, -1.42] | 3.8 |
| Diagonal, 3 m/s forward + 1 m/s left | [3.0, 1.0, 0.0] | [2.76, 0.87, 0.03] | 5.6 |
| Reverse, 1.5 m/s | [-1.5, 0.0, 0.0] | [-1.41, -0.0, 0.02] | 9.7 |
| Stop and hold | [0.0, 0.0, 0.0] | [0.04, 0.0, -0.0] | 1.0 |

## 4. Standing still under pushes
Zero command: pushed down on the front of the hull, sideways on the body and on a wheel.

Result: no fall, 0.2 m in 15.0 s, max tilt 5.7 deg, payload offset [3.4, 3.6, 10.3] cm

| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |
|---|---|---|---|
| Standing still, zero command | [0.0, 0.0, 0.0] | [0.02, -0.0, 0.0] | 5.7 |

## 5. Every surface, full speed
All 175 m of the practice lane: soil, mud, marble, sand, grass, road, a 10 cm ramp and drop, obstacles up to 10 cm. No steering around obstacles: it drives straight through.

Result: no fall, 175.0 m in 65.5 s, max tilt 14.1 deg, payload offset [-5.3, -3.4, 9.8] cm

| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |
|---|---|---|---|
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [2.7, 0.0, 0.0] | 14.1 |

## 6. Manoeuvres among obstacles
Turns at full speed, sideways moves and spins on the dense obstacle field.

Result: no fall, 28.1 m in 21.0 s, max tilt 9.2 deg, payload offset [1.0, 0.4, 12.3] cm

| manoeuvre | command vx vy wz | robot vx vy wz | max tilt |
|---|---|---|---|
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [2.72, 0.04, -0.04] | 4.9 |
| Turn left at 5.5 m/s | [5.5, 0.0, 0.5] | [2.76, 0.05, 0.31] | 3.5 |
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [2.42, 0.15, -0.16] | 4.7 |
| Turn right at 5.5 m/s | [5.5, 0.0, -0.5] | [1.94, 0.01, 0.07] | 2.4 |
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [1.52, -0.04, 0.01] | 4.5 |
| Sideways left, 1 m/s | [0.0, 1.0, 0.0] | [0.0, 0.86, -0.02] | 4.6 |
| Sideways right, 1 m/s | [0.0, -1.0, 0.0] | [0.01, -0.85, 0.0] | 6.0 |
| Spin left, 1.5 rad/s | [0.0, 0.0, 1.5] | [0.04, 0.06, 1.25] | 6.8 |
| Spin right, 1.5 rad/s | [0.0, 0.0, -1.5] | [0.08, -0.1, -1.26] | 4.7 |
| Full speed, 5.5 m/s | [5.5, 0.0, 0.0] | [2.28, -0.01, 0.04] | 5.3 |
