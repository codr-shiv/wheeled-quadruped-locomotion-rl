# Terrain shortlist

Policy under test: `constrained_test/submission/final.pt` (with its `deploy.yaml`).

## gym-quadruped (`~/Desktop/code/xterra/gym-quadruped`)

| Scene | Source | What it is |
|---|---|---|
| `slippery` | gym-quadruped built-in | 1 m wide strip: μ 0.8 patch (x 0–5 m), then μ 0.03 (x 5–31 m) |
| `perlin` | gym-quadruped built-in | smooth rolling hills, 44 × 44 m, up to 0.88 m |
| `qrs_rough_surface` | quadruped-robotics-stack (`go2_rough_scene.xml`, baked once, boxes removed) | 12 × 12 m heightfield up to 18 cm, flat ground around it |
| `mjp_rough` | MuJoCo Playground (rss2025 locomotion rough terrain) | 20 × 20 m heightfield, 0–5 cm bumps every 7.8 cm, flat ground around it |
| `mjpc_hill` | MuJoCo MPC (quadruped hill task) | 10 × 10 m fractal hill up to 1 m, slopes up to ~51° |
| `myo_boulders` | myoassist.terrains (generated, PS-scaled) | 8 m flat start, then 4 tiles of half-buried rocks up to 9 cm, 0.3 per m², to x ≈ 38 m |
| `myo_rough` | myoassist.terrains (generated, PS-scaled) | 8 m flat start, then 4 tiles of natural rough ground (hills, pits, terraces) up to 5 cm, to x ≈ 38 m |
| `myo_stones` | myoassist.terrains (generated, PS-scaled) | 8 m flat start, then raised plates 5 / 8 / 10 / 10 cm high, 0.6 m wide, jittered grid, to x ≈ 38 m |
| `mj_soft` | MuJoCo contact parameters (solref / solimp / friction per patch; MuJoCo discussion #2536) | flat 4 m wide course of different ground behaviour: hard (x 0–4), turf (4–10, 1 mm sink), soil (10–16, 14.5 mm sink, μ 0.7), mud (16–22, 27.6 mm sink, μ 0.4), bouncy rubber (22–28), hard/mud 1 m checkerboard (28–40) |

```bash
cd ~/Desktop/code/xterra/gym-quadruped
python examples/dhav1w_policy.py --scenes slippery          --vx 2 --duration 15 --render --realtime
python examples/dhav1w_policy.py --scenes perlin            --vx 2 --duration 15 --render --realtime
python examples/dhav1w_policy.py --scenes qrs_rough_surface --vx 2 --duration 10 --render --realtime
python examples/dhav1w_policy.py --scenes mjp_rough         --vx 2 --duration 15 --render --realtime
python examples/dhav1w_policy.py --scenes mjpc_hill         --vx 1 --duration 15 --render --realtime
python examples/dhav1w_policy.py --scenes myo_boulders      --vx 2 --duration 25 --stop-x 38 --render --realtime
python examples/dhav1w_policy.py --scenes myo_rough         --vx 2 --duration 25 --stop-x 38 --render --realtime
python examples/dhav1w_policy.py --scenes myo_stones        --vx 2 --duration 25 --stop-x 38 --render --realtime
python examples/dhav1w_policy.py --scenes mj_soft           --vx 2 --duration 25 --stop-x 40 --render --realtime
```

**Difficulty `--gamma 0..1`** (terrain unchanged; same mapping as `Terrain.py --gamma`): payload 0 → 10 kg at the
(+7, +7, +14) cm corner, per-wheel friction 0.8 → FL 0.35 / FR 0.95 / RL 0.60 / RR 0.25 (re-drawn every 2.5–4 s),
ground patches μ × (1 − 0.25γ), kp / kd ± 20 %, effort −0…15 %, link mass ± 6 %, damping ± 15 %, 0 → 1 ms delay,
sensor noise and encoder bias, 0 → 250 N lateral push every 6 s from t = 5 s. `--seed N` picks the random parts.
Heading hold (as in Terrain.py) is on; `--no-heading-hold` turns it off. Example:
`python examples/dhav1w_policy.py --scenes myo_boulders --vx 2 --duration 25 --stop-x 38 --gamma 1 --seed 0 --render --realtime`

The imported scenes are already generated. Rebuild them only if needed:
`python examples/import_qrs_scenes.py` (qrs_rough_surface), `python examples/import_deepmind_scenes.py` (mjp_rough, mjpc_hill),
`python examples/import_myoassist_scenes.py [--seed N]` (myo_boulders, myo_rough, myo_stones; `--seed` gives a new random layout),
`python examples/make_contact_scenes.py` (mj_soft; edit the patch values in that file).
`mj_soft` looks flat on purpose: the patches differ in softness and grip, not shape, and `--friction` does not apply to them.

## Endless steering lane (`teleop_dash.py`)

```bash
cd ~/Desktop/code/xterra/ultimate_test
python scripts/teleop_dash.py --rc --model ~/Desktop/code/xterra/constrained_test/submission/final.pt --gamma 1
```

A 4 m wide lane (y from −2 to +2 m) that never ends. It starts with a grass pad from x = −8 to 6 m; the green
line at x = 0 is the start. After the pad come seven **25 m** tiles, A to G. Nothing on the lane is higher than
10 cm.

**Signs.** One sign (a white post with the name) stands beside the lane where each surface starts: GRASS, SAND,
ROUGH GRASS, UNEVEN GRASS, ROAD, SOIL, MUD, MARBLE, CONCRETE. It is on the left (+y) side, or on the right when
the surface only covers the right half of the lane. Names and colours say what the ground looks like; the grip
is in the tiles table below.

**Gamma = obstacle density.** `--gamma 0` places no obstacles at all; `--gamma 1` places all of them (the
densest layout); in between, that share of them (gamma 0.5 gives about 60 % as many as gamma 1, because not all
of them fit at full density). Pressing **G** (gamma +0.1) re-lays every tile still ahead of you with the new
density, and the terminal prints `[LANE] obstacle density …`. Gamma also still sets the robot randomisation as
in Terrain.py (payload, COM, per-wheel friction, motor scaling, delay, noise, shoves).

**Order of the tiles.** The seven tiles are shuffled at launch and whenever you press R. Once a tile is 8 m
behind you, it moves to the front with a new random obstacle layout. The order then repeats lap after lap (for
example C E A G B F D C E A …); the layouts change every time. Each layout is checked by a grid search for a
way through that is wide enough for the robot (0.58 m); if none is found in 8 tries, the tile is left clear.
The terminal prints `[LANE] x=… entering: <tile>` at each tile and the split time every 100 m.

**The tiles:**

"Grip" is the friction between wheel and ground. On normal ground the wheel's own friction is used: μ 0.8 at
gamma 0, and gamma changes it per wheel. Soil, mud and marble set their own friction (they have a higher
contact priority than the wheel), and gamma does not change that.

| Tile (as printed in `[LANE]`) | Sign(s) | Colour | Grip | Ground shape | Obstacles (most it can hold) |
|---|---|---|---|---|---|
| start pad (x −8 to 6 m) | GRASS | grass green | normal (μ 0.8) | flat | none |
| **A sand** | SAND | sand | normal | small sharp bumps every ~8 cm, up to 4 cm (from MuJoCo Playground's rough terrain) | winding corridor: mostly boulders, some boxes and plates (129) |
| **B rough grass** | ROUGH GRASS | dry-grass olive | normal | gentle natural hills and pits up to 4 cm (from myoassist) | slalom gates of boxes, boulders and logs; plates between the rows (176) |
| **C uneven grass** | UNEVEN GRASS | dark meadow green | normal | smooth rolling hills up to 3.7 cm (gym-quadruped's perlin) | dense corridor: boxes, boulders, logs, plates (172) |
| **D grass** | GRASS | grass green | normal | flat | slalom gates of boxes and boulders; field of 3–5 cm plates between the rows (226) |
| **E road** | ROAD | dark asphalt grey | normal | smooth, with broken patches (sharp edges up to 3.6 cm) in its first and last 5 m (from quadruped-robotics-stack) | the tightest corridor, all four types (215) |
| **F soil mud marble** | SOIL, MUD, MARBLE, then GRASS on the right | brown → dark brown → white; grass green right half at the end | 0–6 m soil μ 0.7, wheels sink ~14.5 mm; 6–12 m mud μ 0.4, sink ~27.6 mm (both from `mj_soft`); 12–25 m marble μ 0.03, hard (gym-quadruped's `slippery`); 19–25 m left half marble, right half normal | flat | corridor of boulders and boxes over soil and mud; marble 12–19 m clear (hold straight, there is almost no grip to steer with); one row of boxes at 20.5 m on the split, its opening within ±0.3 m of the middle, so the two sides of the robot have very different grip (97) |
| **G concrete ramp** | CONCRETE | light grey | normal | ramp up from 0 to 10 cm over 0–3 m, flat at 10 cm for 3–6 m, a 10 cm drop at 6 m, flat after | none on the ramp; corridor of boulders and plates over 6–25 m (98) |

The ground shapes on A, B, C and E are scaled down to at most 4 cm and sloped to 0 at the tile edges, so tiles
join flat; the first 12.5 m of each is taken from the source scene and mirrored for the second half.

**Two kinds of obstacle layout:**
- **corridor:** a winding gap through the obstacles. Its centre line is two sine waves added together (wavelengths
  5–9 m and 2.5–4 m), swinging up to ±1.45 m from the middle of the lane, straight for the first and last 1.5 m.
- **gates:** rows across the lane, each with one opening as wide as the gap. The first row is 2 m into the tile,
  then every 2.5–3.5 m, each opening 0.5–1.2 m to the side of the one before.

| Obstacle | Colour | Size | Drive over? |
|---|---|---|---|
| box | red-orange | 15–45 cm footprint, 6–10 cm high | no, steer around |
| boulder | grey | half-buried rock, 4–12.5 cm radius, 5–10 cm high | no |
| log | dark brown | 0.5–1 m long, 8–10 cm thick; lies across the lane in gate rows | no |
| plate | blue | 35–60 cm square, 3–5 cm high | yes. Kept out of the gap, except that 15 % of a corridor's plates may sit on it. |

Only boxes, boulders and logs count in "obstacles touched". Outside the lane there is flat dark grey-green
ground out to ±12 m; white lines mark the lane edges and yellow posts the start of each tile.

The current build used `--seed 0 --gap 0.8 --density 1.3`: 0.8 m openings (about 11 cm each side of the robot)
and 1.3 × the normal density at gamma 1. The script's defaults are `--gap 1.0 --density 1.0`, so give the flags
again to keep this layout when rebuilding:
`cd ~/Desktop/code/xterra/gym-quadruped && python examples/endless_lane.py --seed 0 --gap 0.8 --density 1.3`.
Tile contents are in `TILES`, colours in `GROUND_RGBA` and signs in `LABELS`, all in `examples/endless_lane.py`.

## Our own (`~/Desktop/code/xterra/ultimate_test`)

| Scene / tool | What it is |
|---|---|
| `scene_ps_obstacles.xml` | grass field with discrete obstacles ≤ 10 cm |
| `scene_ps_uneven_long.xml` | long track of 5–9 cm uneven bumps |
| drop, 10 cm | drive off a 10 cm ledge (`--drop-height` is in metres) |
| `eval_extreme_ps_200.py` | inspiration / reference: all PS terrains with full PS randomisation (payload, COM, friction, push, delays) |

```bash
cd ~/Desktop/code/xterra/ultimate_test
POL=~/Desktop/code/xterra/constrained_test/submission/final.pt
X=xterra_loco/mjlab/assets/dhav1w/xmls

python scripts/sim2sim_mujoco_dhav1w.py --policy $POL --model $X/scene_ps_obstacles.xml   --cmd-vel 2 0 0 --duration 20 --viewer
python scripts/sim2sim_mujoco_dhav1w.py --policy $POL --model $X/scene_ps_uneven_long.xml --cmd-vel 2 0 0 --duration 20 --viewer
python scripts/eval_policy_dhav1w.py --policy $POL --terrain drop --drop-height 0.1 --axes forward --vx 1 2 --duration 8 --viewer

# reference (headless, uses all CPU cores; try --n-iters 20 first)
python scripts/eval_extreme_ps_200.py --model $POL --terrains flat obstacles steps uneven uneven_long stairs ps_gauntlet --n-iters 200 --out analysis/ps_extreme_all
```
