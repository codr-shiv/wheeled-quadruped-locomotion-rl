# Adaptive Multi-Mode Locomotion for Bipedal Wheel-Legged Robots via Sparse Mixture-of-Experts Deep RL

| | |
|---|---|
| Authors | Pan He, Zeang Zhao, Shengyu Duan, Panding Wang, Hongshuai Lei (Beijing Institute of Technology) |
| Source | Frontiers in Robotics and AI 13:1788395 (2026), a *Brief Research Report*. DOI 10.3389/frobt.2026.1788395 |
| File | `resources/rest/frobt-13-1788395.pdf` |
| Robot | Diablo (Direct Drive Tech), a **bipedal** wheel-legged robot, 6 actuated DoF. Isaac Gym, **simulation only** |
| Topic | A sparse mixture-of-experts (MoE) actor inside PPO, so rolling and leg-lifting skills don't fight over one network |
| Relevance to DHAV-Hy top speed | **Low-medium, as a contingency.** It's the only paper in our set that names the "rolling vs leg-use gradient conflict" and gives a single-network fix the PS allows. The evidence is weak, and its trigger (obstacles at 0.6 m/s) isn't our problem (speed above 3.4 m/s). |

## Summary
- **The problem it targets.** One PPO network that must both roll smoothly and lift its legs over stairs ends up with a compromise. Learning to step makes it partly forget how to roll, and the other way round. The authors call this gradient conflict / catastrophic forgetting.
- **The fix.** The actor becomes a small **gating network plus 2 expert networks**. The gate reads the **same input** as the experts (proprioception plus 10 frames of joint history; no terrain map, no mode flag). It outputs a softmax over the experts, and with **Top-K, K = 1**, only the highest-weight expert produces the action each step. A load-balancing loss stops one expert from taking every state.
- **Curriculum.** Phase 1 (6000 iterations): flat ground, slopes and vertical stairs up to 14 cm. Phase 2 (6000 iterations): the same plus wave and discrete terrain, with 6 cm Perlin noise. Within each phase, terrain level rises or falls on the usual Rudin rule (promote if the robot gets past half the terrain); robots at the top level are sent back to random middle levels.
- **Result.** In Phase 1, the single-network PPO's reward **declines after about 1600 iterations**, a parameter-matched "large PPO" [768, 384, 192] stays flat, and the MoE keeps rising. In Phase 2, both single networks are unstable and the MoE isn't. Stair-crossing success (500 robots per test, obstacle heights 6-12 cm) is clearly higher for the MoE. The gate's expert usage shifts: in Phase 1 the leg-lifting expert is called rarely, and in Phase 2 usage evens out.

## Key numbers and settings
| Item | Value |
|---|---|
| Actor input | 153 = 33 (base linear vel 3, ang vel 3, gravity 3, command 6, joint error 6, joint vel 6, last action 6) + 120 (10 frames of joint error and velocity) |
| Actions | 6, position offsets: q* = q_nom + σ·a, then PD |
| Baseline net | actor and critic [512, 256, 128] |
| MoE | gate [128, 64] → softmax over N = 2; experts [512, 256, 128] each; Top-1 |
| Load-balance loss | L_aux = Σ w̄ᵢ ln w̄ᵢ + 0.5 · (1/N) Σ \|w̄ᵢ − 1/N\| (w̄ = batch-mean gate weight), coefficient c_moe **not given** |
| Envs / episode | 4096 / 20 s, RTX 3090 Ti |
| Iterations | 6000 + 6000 (a 12,000-iteration unphased ablation is in the supplement) |
| Randomisation | friction U(0.5, 1.25), ±1 m spawn offset, uniform observation noise, a 1.0 m/s velocity push every 15 s |
| Rewards (selected) | lin-vel tracking 5.5, yaw tracking 5.5, **leg lifting +20** (mean \|z_wheelL − z_wheelR\|), **no moonwalk −2.5**, collision −180, orientation −5.5, action rate −0.008, torque −1e-5 |
| Test speed | stair demo at **0.6 m/s** commanded (12 cm step cleared in about 0.4 s). No speed results at all. |

## Is it allowed by the PS? Yes, with conditions
PS line 211: *"The driver cannot toggle between policies, a single policy is expected."*
- **Allowed:** this MoE is **one network**. The gate is a learned function of the same input, there's no mode input, and nobody switches anything. Exported as one TorchScript `final.pt`, it maps 360 → 16 like any MLP. Rule 4 in our README (extra networks inside `final.pt` reading the same input) covers it exactly.
- **Not allowed:** training a "rolling policy" and a "galloping policy" separately and switching between them by commanded speed, or giving the network a mode/skill flag (rule 2: not in the 60-input frame).
- **Pi 5 cost (rule 5):** two [512, 256, 128] experts plus a tiny gate is about twice our MLP actor. That's still small. A traced Top-1 usually computes both experts and selects one, so measure inference time; don't assume the sparsity saves anything.

## What transfers to DHAV-Hy, and what doesn't
1. **The diagnosis transfers. It's our exact worry.** R1b asks one MLP to (a) roll cleanly at ≤ 3 m/s, where the air penalties still apply, and (b) use the legs above 3.6 m/s, where they're switched off. That's two regimes with opposite rules for "is a wheel allowed in the air". The paper's failure mode, where single-network reward *falls* once the harder skill starts to be needed, is what to watch for as the ladder passes 3.5 m/s.
2. **The trigger doesn't transfer.** Their mode switch is set off by **obstacles**, which arrive suddenly and show up only through contact shocks in proprioception. Ours is set off by the **commanded speed**, which sits right in the input (cmd_x) and changes smoothly. A plain MLP conditions on a clean, explicit input like that easily, so the "the network can't tell which mode it's in" argument is much weaker for us. Any gradient conflict we get would come from shared features, not from mode ambiguity.
3. **Hard Top-1 is a bad fit for a speed sweep.** It switches experts abruptly, so the action can jump at the switching point. For us that point is around 3.0-3.6 m/s, right in the middle of the 100 m dash's acceleration and of xTerra's speed sweep. A jerk there means a fall, and a fall zeroes the score. If we ever try this, use a **soft (dense) gate** or Top-2, so the blend is continuous.
4. **Their leg use is forced, not emergent.** The leg-lifting reward (+20, rewarding a height difference between the two wheels) is the largest weight in the table. The authors say it's there to stop training "converging to the local optimum of pure rolling". So this paper is **not** evidence for emergent gaits. If anything, it's another report that RL on wheel-legged robots defaults to pure rolling unless something pushes it off. In our case, the push is tracking reward for commands above the 3.44 m/s wheel limit. Their reward is also bipedal (a left-vs-right wheel height gap) and would penalise a quadruped bound or gallop for nothing, so don't copy it.
5. **Their actor sees base linear velocity.** Ours doesn't (the 60-input frame has angular velocity, gravity, joints, actions and commands, but no linear velocity). Their gate has a cleaner speed signal than we would.

## Weak points (why the evidence is thin)
- **As written, the gate gets no task gradient.** With K = 1 and the selected weight renormalised, that weight is always 1, so the action doesn't depend on the gate's parameters, and PPO's loss sends the gate nothing. The only thing training the gate is the load-balancing loss, which pushes usage toward 50/50. "The gating network learning the optimal switching logic" can't happen in that setup. The split of states between experts comes from initialisation and the balancing pressure, and the experts then adapt to whatever states they're handed. Either the implementation differs from the text or the specialisation is partly accidental. No code is released ("available on request").
- **Single-PPO reward *declining* after 1600 iterations** on a curriculum that's only getting harder is just as consistent with the curriculum outpacing the policy, or with entropy/learning-rate settings, as with gradient conflict. No PPO hyperparameters are given, and there's no entropy or σ trace.
- **Simulation only, low speed (0.6 m/s demo), a brief report.** No real-robot test, no speed or energy numbers, c_moe isn't given, and the seed spread is only in the supplement.
- **Parameter-matched control:** good that they ran one ("large PPO"), but it has 1.5× wider layers, not two separate stacks, so capacity layout is still mixed in with the MoE effect.

## What we could implement (only if R1b shows the symptom)
**Trigger, judged from R1b's own logs, no new runs:** once `speed_cap_x` passes about 3.5, check whether low-speed quality regresses. Watch for these:
- falls or demotions at low rungs reappear
- `air_frac_lo` creeps up
- the reward stalls or drops while the cap is still climbing

That's the paper's forgetting signature. If R1b climbs cleanly, the MoE isn't needed.

**If it's triggered: "R1b-MoE"**, R1b changed in exactly one respect:
- Actor = gate [128, 64] → softmax(2) plus 2 experts with the same hidden sizes as our current actor. **Dense softmax blend** (μ = Σ gᵢ·Eᵢ), so the gate gets a real gradient and the speed sweep stays continuous. Top-1 can be tried later as a variant.
- Load-balancing loss on the batch-mean weights, small coefficient (start at 0.01; the paper gives no value).
- The critic and the state-independent action σ stay as they are. Note that σ is shared by both experts, so the "leg" expert can't explore more than the "wheel" one. That's a limitation, not a blocker.
- **From scratch** (a different network can't warm-start from our MLP), same seed, robot count, iterations and evaluation as R1b.
- **Integration work, not checked yet:** a custom actor module that rsl-rl-lib 5.4.0 will accept, plus making sure the export path traces it into one `final.pt` with the 360 → 16 contract. I haven't read how 5.4.0 instantiates and exports its policy class; that comes first.

**Extra things to log:** the gate weight against cmd_x (does the split line up with speed, as hoped, or with something arbitrary?), plus everything R1b already logs.

**What would count as success:** compared with R1b at the same iteration count, the low-speed band holds steady while the cap climbs higher, without new falls in the 3.0-3.6 m/s transition band.

## Verdict
**★☆☆ for now: a contingency architecture, not a next step.**
- It's the cleanest PS-compliant way to give rolling and leg propulsion separate parameters inside one policy, which makes it worth keeping in reserve.
- But our mode signal is explicit (cmd_x in the input), the paper's gate as described doesn't actually learn from the task, its leg use was forced by a reward, and it shows nothing about speed.
- Use it only if R1b shows low-speed forgetting as the ladder climbs, and then with a soft gate rather than Top-1.
