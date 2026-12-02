"""Run an exported DHAV-Hy (dhav1w) locomotion policy inside gym-quadruped.

The policy is the team's TorchScript export (``submission/final.pt``) and its ``deploy.yaml`` (the
observation / action / gain contract). This script is the adapter between that contract and
gym-quadruped, which only takes raw joint torques:

* every policy step (``policy_dt`` = 0.02 s) it builds the 60-d observation frame exactly as the
  team's ``scripts/sim2sim_mujoco_dhav1w.py`` does (command, gyro x0.25, projected gravity, joint
  positions relative to the default stance with the wheels zeroed, joint velocities x0.05, last
  action, pose command), keeps 6 frames, feeds them term-major / oldest-first (360-d) and turns the
  16-d action into PD position targets (legs) and velocity targets (wheels);
* every simulator step it computes the PD torques, limits them with the actuator torque-speed law and
  passes them to ``QuadrupedEnv.step``.

Actuator law (``--actuator``):
  measured  (default) legs follow xTerra's measured o40 curve (dyno, 2026-11-24):
            hip/thigh |tau| <= min(38.71, 53.34 - 0.9759 |w| - 0.04997 w^2), 0 for |w| >= 24.3 rad/s;
            calf x2 torque at half the speed; the same limit when braking. Wheels: linear DC law.
  trained   every joint on the linear DC law described in deploy.yaml (what the policy trained on).

Difficulty ``--gamma`` (0 .. 1): the terrain stays fixed; gamma scales the ROBOT-side domain
randomisation with the same mapping as the team's ``scripts/Terrain.py::get_gamma_dr_params`` and its run
loop, so a given gamma means the same robot in both tools:
  payload            10*g kg, offset (+7*g, +7*g, +10+4*g) cm from the base origin (COM shift)
  wheel friction     per wheel 0.8 + (-0.45, +0.15, -0.20, -0.55)*g (FL, FR, RL, RR), torsional / rolling
                     x(1 - 0.5*g); re-drawn every 2.5-4 s from t = 3 s around 0.8 + (-0.55, +0.15, -0.20,
                     -0.50)*g +- 0.25*g, clipped to 0.15..1.25. 0.8 is ``--friction``.
  ground friction    patches that set their own contact (priority above the wheels: slippery, mj_soft)
                     get mu x (1 - 0.25*g)  [our addition; Terrain.py has no such patches]
  motor              kp, kd x (1 +- 0.20*g), effort x (1 - 0..0.15*g)
  body               link masses / inertias x (1 +- 0.06*g), joint damping x (1 +- 0.15*g)
  actuation delay    round(2*g) physics steps (0.5 ms each)
  sensors            leg encoder bias +-0.025*g rad, observation noise 0.5*g x the deploy.yaml noise
  push               250*g N lateral (random side) for 0.1 s at t = 5 s, then every 6 s (when g > 0.05)
The random parts are drawn from ``--seed``; the same seed gives the same robot on every scene.

Heading hold (on by default, ``--no-heading-hold`` turns it off): a copy of the team's
``sim2sim_mujoco_dhav1w.HeadingHold`` as Terrain.py uses it (stiffness 2.0). While the commanded yaw
rate is ~0 it holds the starting heading by commanding wz = clip(2.0 * yaw error, deploy ang_vel_z range);
the policy has no heading input, so without it any yaw bias (payload offset, uneven wheel friction,
pushes) turns into drift off the line.

Examples::

    python examples/dhav1w_policy.py --render                       # flat, 3 m/s, viewer
    python examples/dhav1w_policy.py --scenes flat perlin random_boxes stairs ramp slippery --vx 2
    python examples/dhav1w_policy.py --vx 5.5 --duration 20 --actuator trained
    python examples/dhav1w_policy.py --scenes myo_boulders --gamma 1 --seed 3 --stop-x 38 --duration 25
    python examples/dhav1w_policy.py --policy /any/final.pt --scenes all --json out.json   # any .pt, every scene
    python examples/dhav1w_policy.py --policy logs/.../model_2999.pt --deploy /path/deploy.yaml  # raw checkpoint

Any .pt works: a TorchScript export (MLP or recurrent, any history length) or a raw rsl-rl checkpoint with an
MLP actor. deploy.yaml is looked up next to the .pt, then one folder up, then the bundled policies/example one;
the history length is taken from the policy's input width (60 x frames).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from gym_quadruped.quadruped_env import QuadrupedEnv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / 'policies' / 'example' / 'final.pt'
BUNDLED_DEPLOY = ROOT / 'policies' / 'example' / 'deploy.yaml'  # contract used when a .pt comes without one
ALL_SCENES = ['flat', 'perlin', 'random_boxes', 'random_pyramids', 'stairs', 'ramp', 'slippery', 'mjflat', 'mj_soft',
              'mjp_rough', 'mjpc_hill', 'myo_obstacles', 'myo_boulders', 'myo_rough', 'myo_stones', 'myo_slopes',
              'myo_waves', 'myo_mixed', 'myo_dense', 'qrs_stairs', 'qrs_steps_h03', 'qrs_steps_h04', 'qrs_steps_h05',
              'qrs_steps_h10', 'qrs_steps_h15', 'qrs_steps_h20', 'qrs_office', 'qrs_rough', 'qrs_rough_surface',
              'dash100', 'dash_endless', 'ramps']


# One-step observation terms in the trained order, with their widths.
OBS_ORDER = ['velocity_commands', 'base_ang_vel', 'projected_gravity', 'joint_pos_rel', 'joint_vel_rel',
             'last_action', 'pose_commands']
OBS_DIMS = {'velocity_commands': 3, 'base_ang_vel': 3, 'projected_gravity': 3, 'joint_pos_rel': 16,
            'joint_vel_rel': 16, 'last_action': 16, 'pose_commands': 3}

FALL_TILT_DEG = 70.0  # the scored fall criterion: 70 deg of pitch or roll


# ---------------------------------------------------------------------------------------------------------
# Actuator torque-speed laws (joint side)
# ---------------------------------------------------------------------------------------------------------
def measured_leg_limit(speed, sat, v_nl):
    """xTerra's measured o40 curve, scaled to a joint with plateau ``sat`` and zero-torque speed ``v_nl``
    (hip/thigh 38.71 / 24.3, calf 77.42 / 12.15). Identical to the team's ``measured_torque_limit_np``."""
    plateau, c0, c1, c2, w0 = 38.71, 53.34, 0.9759, 0.04997, 24.3
    w = np.abs(speed) * (w0 / np.asarray(v_nl))
    f = np.clip(np.minimum(c0 - c1 * w - c2 * w * w, plateau), 0.0, None)
    f = np.where(w >= w0, 0.0, f)
    return f * (np.asarray(sat) / plateau)


def linear_dc_limits(dq, sat, v_nl, effort):
    """mjlab's ``dc_motor_clip`` (linear DC curve, continuous cap ``effort``): returns (tau_min, tau_max)."""
    v_corner = v_nl * (1.0 + effort / sat)
    v_c = np.clip(dq, -v_corner, v_corner)
    hi = np.minimum(sat * (1.0 - v_c / v_nl), effort)
    lo = np.maximum(sat * (-1.0 - v_c / v_nl), -effort)
    return lo, hi


class Actuators:
    def __init__(self, deploy: dict, joint_names: list[str], law: str):
        act = deploy['actuator']
        assert all(k == 'dc_motor' for k in act['kind']), f'unsupported actuator kinds {set(act["kind"])}'
        self.sat = np.asarray(act['saturation_effort'], dtype=np.float64)
        self.v_nl = np.asarray(act['velocity_limit'], dtype=np.float64)
        self.effort = np.asarray(deploy['effort_limit'], dtype=np.float64)
        self.law = law
        self.is_leg = np.array([not n.endswith('_wheel_joint') for n in joint_names])
        is_calf = np.array([n.endswith('_calf_joint') for n in joint_names])
        self.leg_sat = np.where(is_calf, 77.42, 38.71)
        self.leg_vnl = np.where(is_calf, 12.15, 24.3)

    def limits(self, dq):
        lo, hi = linear_dc_limits(dq, self.sat, self.v_nl, self.effort)
        if self.law == 'measured':
            m = self.is_leg
            lim = np.minimum(measured_leg_limit(dq[m], self.leg_sat[m], self.leg_vnl[m]), self.effort[m])
            lo[m], hi[m] = -lim, lim
        return lo, hi


# ---------------------------------------------------------------------------------------------------------
# Difficulty gamma: robot-side domain randomisation (mapping from Terrain.py::get_gamma_dr_params)
# ---------------------------------------------------------------------------------------------------------
LEGS = ('FL', 'FR', 'RL', 'RR')
PAYLOAD_HALF_SIZE = (0.09, 0.07, 0.045)  # the team's eval payload crate (_ps_dr.PAYLOAD_HALF_SIZE)
WHEEL_PRIORITY = 1


class GammaDR:
    def __init__(self, gamma: float, seed: int, base_mu: float = 0.8):
        g = float(np.clip(gamma, 0.0, 1.0))
        self.g, self.base_mu = g, base_mu
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        self.payload_kg = 10.0 * g
        self.payload_pos = (0.07 * g, 0.07 * g, 0.10 + 0.04 * g)
        self.mu = dict(zip(LEGS, (base_mu - 0.45 * g, base_mu + 0.15 * g, base_mu - 0.20 * g, base_mu - 0.55 * g)))
        self.mu_spin, self.mu_roll = 0.02 * (1.0 - 0.5 * g), 0.01 * (1.0 - 0.5 * g)
        self.kp_s = 1.0 + g * rng.uniform(-0.20, 0.20)
        self.kd_s = 1.0 + g * rng.uniform(-0.20, 0.20)
        self.eff_s = 1.0 - g * rng.uniform(0.0, 0.15)
        self.mass_s = 1.0 + g * rng.uniform(-0.06, 0.06)
        self.damp_s = 1.0 + g * rng.uniform(-0.15, 0.15)
        self.delay = int(round(2.0 * g))
        self.push_n = 250.0 * g
        self.noise = 0.5 * g
        self.enc_bias_max = 0.025 * g
        self.ground_mu_s = 1.0 - 0.25 * g

    def describe(self):
        x, y, z = (100 * v for v in self.payload_pos)
        return (f'gamma {self.g:.2f}: payload {self.payload_kg:.1f} kg at ({x:+.1f}, {y:+.1f}, {z:+.1f}) cm | '
                f'wheel mu ' + ' '.join(f'{k} {v:.2f}' for k, v in self.mu.items()) +
                f' | kp x{self.kp_s:.2f} kd x{self.kd_s:.2f} effort x{self.eff_s:.2f} mass x{self.mass_s:.3f} '
                f'damping x{self.damp_s:.2f} | delay {self.delay} steps | noise x{self.noise:.2f} '
                f'enc bias {self.enc_bias_max:.3f} rad | push {self.push_n:.0f} N')

    # -- model-level changes -------------------------------------------------------------------------
    def add_payload(self, env, scene_xml: Path):
        """Recompile the env's scene with the payload crate as a rigid child of 'base'. The new body and geom
        come after every existing one, so all ids the env and the driver use stay valid (checked)."""
        if self.payload_kg <= 0.0:
            return
        old = env.mjModel
        spec = mujoco.MjSpec.from_file(str(scene_xml))
        body = spec.body('base').add_body(name='dr_payload', pos=list(self.payload_pos))
        sx, sy, sz = (2.0 * v for v in PAYLOAD_HALF_SIZE)
        m_ = self.payload_kg
        body.mass = m_
        body.inertia = [m_ * (sy * sy + sz * sz) / 12, m_ * (sx * sx + sz * sz) / 12, m_ * (sx * sx + sy * sy) / 12]
        body.explicitinertial = True
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PAYLOAD_HALF_SIZE), contype=0, conaffinity=0,
                      group=2, rgba=[1.0, 0.42, 0.05, 0.92], mass=0)
        new = spec.compile()
        for obj, n in ((mujoco.mjtObj.mjOBJ_BODY, old.nbody), (mujoco.mjtObj.mjOBJ_GEOM, old.ngeom),
                       (mujoco.mjtObj.mjOBJ_JOINT, old.njnt), (mujoco.mjtObj.mjOBJ_ACTUATOR, old.nu)):
            for i in range(n):
                assert mujoco.mj_id2name(old, obj, i) == mujoco.mj_id2name(new, obj, i), (obj, i)
        assert (new.nq, new.nv, new.nu) == (old.nq, old.nv, old.nu)
        new.opt.timestep = old.opt.timestep
        new.geom_friction[:old.ngeom] = old.geom_friction  # keep what the env set up
        env.mjModel, env.mjData, env._ghost_mjData = new, mujoco.MjData(new), mujoco.MjData(new)

    def apply_model(self, env):
        m = env.mjModel
        self.wheel_gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f'{leg}_wheel_collision') for leg in LEGS]
        payload = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'dr_payload')
        robot = [b for b in range(1, m.nbody) if b != payload]
        m.body_mass[robot] *= self.mass_s
        m.body_inertia[robot] *= self.mass_s
        free = {m.jnt_dofadr[j] + k for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                for k in range(6)}
        dofs = [i for i in range(m.nv) if i not in free]
        m.dof_damping[dofs] *= self.damp_s
        for g in range(m.ngeom):  # ground patches that override the wheels' contact parameters
            if m.geom_bodyid[g] == 0 and m.geom_priority[g] > WHEEL_PRIORITY:
                m.geom_friction[g, 0] *= self.ground_mu_s
        self.set_wheel_mu(m)
        mujoco.mj_setConst(m, mujoco.MjData(m))
        self.next_mu_t = 3.0
        self.next_push_t, self.push_until, self.push_vec = 5.0, -1.0, np.zeros(3)

    def set_wheel_mu(self, m):
        for leg, gid in zip(LEGS, self.wheel_gid):
            m.geom_friction[gid] = [self.mu[leg], self.mu_spin, self.mu_roll]

    # -- per-physics-step events (Terrain.py run loop) -------------------------------------------------
    def step_events(self, m, d, base):
        g, rng = self.g, self.rng
        if g > 0.02 and d.time >= self.next_mu_t:
            self.next_mu_t = d.time + float(rng.uniform(2.5, 4.0))
            b = self.base_mu
            for leg, off in zip(LEGS, (-0.55, 0.15, -0.20, -0.50)):
                self.mu[leg] = float(np.clip(b + off * g + rng.uniform(-0.25, 0.25) * g, 0.15, 1.25))
            self.set_wheel_mu(m)
        if g > 0.05 and self.push_n > 1.0 and d.time >= self.next_push_t:
            self.push_vec = np.array([0.0, float(rng.choice([-1.0, 1.0])) * self.push_n, 0.0])
            self.push_until = d.time + 0.10
            self.next_push_t = d.time + 6.0
        d.xfrc_applied[base, :3] = self.push_vec if d.time <= self.push_until else 0.0


class HeadingHold:
    """Copy of sim2sim_mujoco_dhav1w.HeadingHold (deploy-side replica of mjlab's heading_command loop)."""

    def __init__(self, stiffness=2.0, wz_limits=(-0.5, 0.5), deadband=0.02):
        self.k, (self.lo, self.hi), self.deadband = float(stiffness), map(float, wz_limits), float(deadband)
        self.target = None

    @classmethod
    def from_deploy_cfg(cls, cfg, stiffness=2.0):
        rng = (cfg.get('twist_command') or {}).get('ang_vel_z')
        return cls(stiffness, (float(rng[0]), float(rng[1])) if rng is not None and len(rng) == 2 else (-0.5, 0.5))

    def apply(self, cmd_vel, yaw):
        out = np.array(cmd_vel, dtype=np.float32, copy=True)
        if abs(float(cmd_vel[2])) > self.deadband:
            self.target = float(yaw)
            return out
        if self.target is None:
            self.target = float(yaw)
        err = (self.target - float(yaw) + np.pi) % (2 * np.pi) - np.pi
        out[2] = float(np.clip(self.k * err, self.lo, self.hi))
        return out


def base_yaw(d, base):
    r = d.xmat[base].reshape(3, 3)
    return float(np.arctan2(r[1, 0], r[0, 0]))


# ---------------------------------------------------------------------------------------------------------
# Loading any .pt
# ---------------------------------------------------------------------------------------------------------
class _MlpActor(torch.nn.Module):
    """rsl-rl MLP actor rebuilt from a raw training checkpoint (``mlp.0.weight`` ... ``mlp.<2k>.weight``, ELU)."""

    def __init__(self, sd: dict):
        super().__init__()
        idx = sorted({int(k.split('.')[1]) for k in sd if k.startswith('mlp.') and k.endswith('.weight')})
        layers = []
        for i, j in enumerate(idx):
            w = sd[f'mlp.{j}.weight']
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(sd[f'mlp.{j}.bias'])
            layers.append(lin)
            if i < len(idx) - 1:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, obs):
        return self.mlp(obs)


def load_any_policy(path: Path):
    """Return (module, kind). Accepts a TorchScript export (final.pt from export_deploy.py, MLP or recurrent) or a
    raw rsl-rl checkpoint (model_N.pt / final_weights.pt) whose actor is a plain MLP. A raw checkpoint has no
    command clamp, no wheel lock and no normaliser beyond what the MLP holds: export it for submission numbers."""
    try:
        return torch.jit.load(str(path), map_location='cpu').eval(), 'torchscript'
    except RuntimeError:
        pass
    ck = torch.load(str(path), map_location='cpu', weights_only=False)
    sd = ck.get('actor_state_dict') if isinstance(ck, dict) else None
    if sd is None and isinstance(ck, dict) and 'model_state_dict' in ck:  # older rsl-rl: actor.* inside one dict
        sd = {k[len('actor.'):]: v for k, v in ck['model_state_dict'].items() if k.startswith('actor.')}
        sd = {('mlp.' + k if not k.startswith('mlp.') else k): v for k, v in sd.items()}
    if sd is None and isinstance(ck, dict) and any(k.startswith('mlp.') for k in ck):
        sd = ck
    if not sd or not any(k.startswith('mlp.') for k in sd):
        raise SystemExit(f'{path}: neither TorchScript nor a checkpoint with an MLP actor (keys: {list(ck)[:8]})')
    extra = sorted({k.split('.')[0] for k in sd if not k.startswith(('mlp.', 'distribution', 'std', 'log_std'))})
    if extra:
        raise SystemExit(f'{path}: the actor has extra modules {extra} (recurrent / encoder): export it to TorchScript '
                         f'with the branch that trained it (scripts/export_deploy.py), then pass the final.pt')
    return _MlpActor(sd).eval(), 'checkpoint'


def policy_input_dim(policy) -> int | None:
    """First-layer input width, read from the weights (MLP) or found by probing (TorchScript)."""
    params = list(policy.named_parameters())
    if any(t in n.lower() for n, _ in params for t in ('rnn', 'lstm', 'gru', 'memory', 'encoder')):
        return None  # recurrent / encoder front end: the first weight is not the observation width, probe instead
    for name, p in params:
        if p.dim() == 2 and name.endswith('weight'):
            return int(p.shape[1])
    return None


def probe_input_dim(policy, n1: int = 60, max_hist: int = 64) -> int:
    for h in (6, 1, 50, *range(2, max_hist + 1)):
        try:
            if hasattr(policy, 'reset_state'):
                policy.reset_state(1)
            with torch.no_grad():
                out = policy(torch.zeros(1, n1 * h))
            if tuple(out.shape)[-1] == 16:
                return n1 * h
        except Exception:  # noqa: BLE001 - wrong width raises inside the scripted module
            continue
    raise SystemExit('could not find the policy input width (tried 60 x 1..64 frames)')


def resolve_deploy(policy_path: Path, deploy: Path | None) -> tuple[dict, Path]:
    """deploy.yaml: --deploy, else next to the .pt, else ../deploy.yaml or ../submission/deploy.yaml (run folders),
    else the bundled example (the 60-d / 50 Hz contract shared by every team branch; history set from the policy)."""
    cands = [deploy] if deploy else [policy_path.with_name('deploy.yaml'), policy_path.parent.parent / 'deploy.yaml',
                                     policy_path.parent.parent / 'submission' / 'deploy.yaml', BUNDLED_DEPLOY]
    for c in cands:
        if c is not None and Path(c).is_file():
            return yaml.safe_load(open(c)), Path(c)
    raise SystemExit(f'no deploy.yaml found (tried {cands})')


# ---------------------------------------------------------------------------------------------------------
# Policy adapter
# ---------------------------------------------------------------------------------------------------------
class Dhav1wPolicyDriver:
    def __init__(self, env: QuadrupedEnv, policy_path: Path, deploy_path: Path, law: str, dr: GammaDR | None = None):
        self.env = env
        self.dr = dr
        self.m, self.d = env.mjModel, env.mjData
        self.cfg, self.deploy_path = resolve_deploy(Path(policy_path), deploy_path)
        cfg = self.cfg
        self.policy, self.policy_kind = load_any_policy(Path(policy_path))
        assert cfg.get('history_layout') == 'term_major_oldest_first', cfg.get('history_layout')
        assert [o['name'] for o in cfg['observations']] == OBS_ORDER, [o['name'] for o in cfg['observations']]
        self.n1 = int(cfg['num_one_step_obs'])
        assert self.n1 == sum(OBS_DIMS.values()) == 60, self.n1
        # History length: the policy's input width decides (6 frames = 360 main, 1 = nohist / LSTM, 50 = his50);
        # a deploy.yaml that disagrees with the policy is reported, the policy wins.
        n_in = policy_input_dim(self.policy) or probe_input_dim(self.policy, self.n1)
        assert n_in % self.n1 == 0, f'policy input {n_in} is not a multiple of {self.n1}'
        self.hist = n_in // self.n1
        if self.hist != int(cfg['history_size']):
            print(f'[policy] deploy.yaml says history_size {cfg["history_size"]}, the policy takes {n_in} = '
                  f'{self.hist} x {self.n1}: using {self.hist}')
        self.cmd_lo = self.cmd_hi = None
        tc = cfg.get('twist_command') or {}
        if self.policy_kind == 'checkpoint' and tc:  # a raw checkpoint has no in-policy clamp: clamp here
            keys = ('lin_vel_x', 'lin_vel_y', 'ang_vel_z')
            self.cmd_lo = np.array([float(tc[k][0]) for k in keys], dtype=np.float32)
            self.cmd_hi = np.array([float(tc[k][1]) for k in keys], dtype=np.float32)

        self.names = list(cfg['joint_names'])
        assert list(cfg['action_joint_order']) == self.names
        m = self.m
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.names]
        assert min(jid) >= 0, 'joint missing in the model'
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace('_joint', '')) for n in self.names]
        assert min(aid) >= 0 and sorted(aid) == list(range(m.nu)), 'actuator missing in the model'
        self.act_id = np.array(aid)
        self.base = int(m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'floating_base')])

        # Action layout (sim2sim's _resolve_action_layout, schema v2).
        n = len(self.names)
        self.kind = [''] * n
        self.scale = np.zeros(n)
        self.t_lo = np.full(n, -np.inf)
        self.t_hi = np.full(n, np.inf)
        for block in cfg['actions'].values():
            clip = block.get('clip') or {}
            for slot, jn in enumerate(block['joint_names']):
                j = self.names.index(jn)
                self.kind[j] = block['kind']
                self.scale[j] = float(block['scale'][slot])
                if jn in clip:
                    self.t_lo[j], self.t_hi[j] = map(float, clip[jn])
        assert all(k in ('position', 'velocity') for k in self.kind)
        self.is_pos = np.array([k == 'position' for k in self.kind])
        self.default_q = np.asarray(cfg['default_joint_pos'], dtype=np.float64)
        self.kp = np.asarray(cfg['stiffness'], dtype=np.float64)
        self.kd = np.asarray(cfg['damping'], dtype=np.float64)
        self.eff_s = 1.0
        if dr is not None:
            self.kp, self.kd, self.eff_s = self.kp * dr.kp_s, self.kd * dr.kd_s, dr.eff_s
        self.raw_clip = cfg.get('raw_action_clip')
        self.decimation = max(1, int(round(float(cfg['policy_dt']) / m.opt.timestep)))
        self.wheel_cols = [i for i, k in enumerate(self.kind) if k == 'velocity']

        obs_cfg = {o['name']: o for o in cfg['observations']}
        self.obs_clip = {k: o.get('clip') for k, o in obs_cfg.items()}
        self.obs_scale = {k: float(o.get('scale', 1.0)) for k, o in obs_cfg.items()}

        self.actuators = Actuators(cfg, self.names, law)
        self.cmd_pose = np.zeros(3, dtype=np.float32)  # v2 pose command: deviation from nominal, neutral = 0
        self.reset_state()

    def reset_state(self):
        self.frames = None  # list of one-step frames, oldest first
        self.last_action = np.zeros(len(self.names), dtype=np.float32)
        self.targets = np.where(self.is_pos, self.default_q, 0.0)
        self.delay_buf = []
        n = len(self.names)
        self.enc_bias = np.zeros(n, dtype=np.float32)
        if self.dr is not None and self.dr.enc_bias_max > 0.0:
            self.enc_bias = self.dr.rng.uniform(-self.dr.enc_bias_max, self.dr.enc_bias_max, n).astype(np.float32)
            self.enc_bias[self.wheel_cols] = 0.0
        if hasattr(self.policy, 'reset_state'):
            self.policy.reset_state(1)  # the in-policy slow-down governor is stateful

    def _frame(self, cmd_vel):
        d = self.d
        jpos = d.qpos[self.qadr].astype(np.float32)
        jvel = d.qvel[self.vadr].astype(np.float32)
        rot = d.xmat[self.base].reshape(3, 3)
        proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        ang_vel = (rot.T @ d.cvel[self.base][:3]).astype(np.float32)
        jpos_rel = jpos - self.default_q.astype(np.float32) + self.enc_bias
        jpos_rel[self.wheel_cols] = 0.0
        ns = self.dr.noise if self.dr is not None else 0.0
        if ns > 0.0:  # deploy.yaml noise, in raw sensor units (before clip and scale), x ns
            u = self.dr.rng.uniform
            ang_vel = ang_vel + u(-0.2 * ns, 0.2 * ns, 3).astype(np.float32)
            proj_grav = proj_grav + u(-0.05 * ns, 0.05 * ns, 3).astype(np.float32)
            jpos_rel = jpos_rel + u(-0.01 * ns, 0.01 * ns, len(jpos_rel)).astype(np.float32)
            jpos_rel[self.wheel_cols] = 0.0
            jvel = jvel + u(-0.5 * ns, 0.5 * ns, len(jvel)).astype(np.float32)
        raw = {'velocity_commands': np.asarray(cmd_vel, dtype=np.float32), 'base_ang_vel': ang_vel,
               'projected_gravity': proj_grav, 'joint_pos_rel': jpos_rel, 'joint_vel_rel': jvel,
               'last_action': self.last_action, 'pose_commands': self.cmd_pose}
        parts = []
        for name in OBS_ORDER:  # raw -> per-term clip -> scale (mjlab's observation manager)
            x = raw[name]
            c = self.obs_clip.get(name)
            if c is not None:
                x = np.clip(x, c[0], c[1])
            parts.append(x * self.obs_scale[name])
        return np.concatenate(parts).astype(np.float32)

    def policy_step(self, cmd_vel):
        if self.cmd_lo is not None:
            cmd_vel = np.clip(np.asarray(cmd_vel, dtype=np.float32), self.cmd_lo, self.cmd_hi)
        f = self._frame(cmd_vel)
        if self.frames is None:  # history backfilled with the first live frame
            self.frames = [f] * self.hist
        else:
            self.frames = self.frames[1:] + [f]
        out, off = [], 0
        for name in OBS_ORDER:  # term-major, oldest first
            w = OBS_DIMS[name]
            out.extend(fr[off:off + w] for fr in self.frames)
            off += w
        obs = torch.from_numpy(np.concatenate(out).astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            a = self.policy(obs).squeeze(0).numpy().astype(np.float32)
        if not np.all(np.isfinite(a)):
            a = np.zeros_like(a)
        if self.raw_clip is not None:
            a = np.clip(a, -self.raw_clip, self.raw_clip)
        self.last_action = a.copy()
        tgt = np.where(self.is_pos, self.default_q + a * self.scale, a * self.scale)
        self.targets = np.clip(tgt, self.t_lo, self.t_hi)
        return a

    def torques(self):
        q = self.d.qpos[self.qadr]
        dq = self.d.qvel[self.vadr]
        tgt = self.targets
        if self.dr is not None and self.dr.delay > 0:  # actuation delay in physics steps (Terrain.py)
            self.delay_buf = (self.delay_buf + [tgt.copy()])[-16:]
            tgt = self.delay_buf[-1 - min(self.dr.delay, len(self.delay_buf) - 1)]
        tau_des = np.where(self.is_pos, self.kp * (tgt - q) - self.kd * dq,
                           self.kd * (tgt - dq))
        lo, hi = self.actuators.limits(dq)
        lo, hi = lo * self.eff_s, hi * self.eff_s
        tau = np.clip(tau_des, lo, hi)
        ctrl = np.zeros(self.m.nu)
        ctrl[self.act_id] = tau
        return ctrl, tau_des, lo, hi


# ---------------------------------------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------------------------------------
def ground_height(m, d, x, y):
    """Terrain height under (x, y): a downward ray that sees only geom groups 0-1, i.e. the scene and never
    the robot (its geoms are in groups 2 (visual) and 3 (collision))."""
    geomid = np.array([-1], dtype=np.int32)
    groups = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 20.0]), np.array([0.0, 0.0, -1.0]), groups, 1, -1, geomid)
    return 20.0 - dist if dist >= 0 else 0.0


def spawn(env, drv, friction, x=0.0, y=0.0):
    m, d = env.mjModel, env.mjData
    qpos = m.qpos0.copy()
    qpos[0:3] = [x, y, 50.0]
    qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    qpos[drv.qadr] = drv.default_q
    env.reset(qpos=qpos, qvel=np.zeros(m.nv))  # also sets the ground / feet friction
    # Wheels have contact priority 1, so THEIR friction is the contact friction. gym-quadruped wrote
    # (mu, 0.005, 0) into them; restore the model's torsional / rolling terms with the requested mu.
    for gid in env._feet_geom_id.to_list():
        m.geom_friction[gid] = [friction, 0.02, 0.01]
    mujoco.mj_forward(m, d)
    z0 = ground_height(m, d, x, y)
    d.qpos[:] = qpos
    d.qpos[2] = z0 + float(drv.cfg['init_pos_z'])
    d.qvel[:] = 0.0
    d.qacc_warmstart[:] = 0.0
    d.ctrl[:] = 0.0
    d.time = 0.0
    mujoco.mj_forward(m, d)
    drv.reset_state()


def run_episode(scene, args, policy_path, deploy_path):
    env = QuadrupedEnv(robot='dhav1w', scene=scene, sim_dt=0.0005, base_vel_command_type='forward',
                       ground_friction_coeff=args.friction)
    dr = GammaDR(args.gamma, args.seed, args.friction)
    dr.add_payload(env, Path(__import__('gym_quadruped').__file__).parent / 'utils' / 'mujoco' / 'assets'
                   / f'dhav1w-{scene}.xml')
    m, d = env.mjModel, env.mjData
    if abs(m.opt.timestep - 0.0005) > 1e-12:
        raise RuntimeError(f'unexpected timestep {m.opt.timestep}')
    drv = Dhav1wPolicyDriver(env, policy_path, deploy_path, args.actuator, dr)
    spawn(env, drv, args.friction)
    dr.apply_model(env)
    lane = None
    if scene == 'dash_endless':  # tiles are mocap bodies that the lane object moves ahead of the robot
        import endless_lane
        lane = endless_lane.EndlessLane(m, d, seed=args.seed, verbose=False, density=args.density)
        mujoco.mj_forward(m, d)  # tiles have moved: put the robot back on the ground under it
        d.qpos[2] = ground_height(m, d, d.qpos[0], d.qpos[1]) + float(drv.cfg['init_pos_z'])
        d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    print(f'[{scene}] {dr.describe()}  | total mass {m.body_subtreemass[drv.base]:.2f} kg')
    cmd = np.array([args.vx, args.vy, args.wz], dtype=np.float32)
    hold = None if args.no_heading_hold else HeadingHold.from_deploy_cfg(drv.cfg, stiffness=2.0)
    yaw0 = base_yaw(d, drv.base)

    n_policy = int(round(args.duration / float(drv.cfg['policy_dt'])))
    x0 = d.qpos[0:2].copy()
    sat_steps = sim_steps = 0
    fell, reason, t_end = False, 'time limit', None
    vx_body, heights, tilts = [], [], []
    wall0 = time.perf_counter()
    for k in range(n_policy):
        if lane is not None:
            lane.update()
        drv.policy_step(cmd if hold is None else hold.apply(cmd, base_yaw(d, drv.base)))
        for _ in range(drv.decimation):
            ctrl, tau_des, lo, hi = drv.torques()
            sat_steps += int(np.any((tau_des > hi + 1e-9) | (tau_des < lo - 1e-9)))
            sim_steps += 1
            dr.step_events(m, d, drv.base)
            _, _, terminated, _, info = env.step(ctrl)
            if terminated:
                break
        rot = d.xmat[drv.base].reshape(3, 3)
        tilt = np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))
        v_b = rot.T @ d.qvel[0:3]
        vx_body.append(v_b[0])
        heights.append(d.xpos[drv.base][2] - ground_height(m, d, *d.xpos[drv.base][:2]))
        tilts.append(tilt)
        if tilt > FALL_TILT_DEG:
            fell, reason, t_end = True, f'tilt {tilt:.0f} deg', d.time
            break
        if args.stop_x is not None and d.qpos[0] - x0[0] >= args.stop_x:
            reason, t_end = f'reached x = {args.stop_x:g} m', d.time
            break
        if terminated:
            if info.get('invalid_contacts'):
                fell = True
                reason = 'body contact: ' + ', '.join(sorted({c.split('_')[0] for c in info['invalid_contacts']}))
            else:
                reason = 'left the terrain'
            t_end = d.time
            break
        if args.render:
            env.render()
            if args.realtime:
                lag = d.time - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
    t = d.time if t_end is None else t_end
    disp = d.qpos[0:2] - x0
    settle = int(round(2.0 / float(drv.cfg['policy_dt'])))  # skip the first 2 s (acceleration) in vx stats
    vxs = np.asarray(vx_body[settle:]) if len(vx_body) > settle else np.asarray(vx_body)
    res = {
        'scene': scene, 't': t, 'fell': fell, 'end': reason, 'dist_x': disp[0], 'dist_y': disp[1],
        'mean_vx': disp[0] / max(t, 1e-6), 'vx_after_2s': float(vxs.mean()) if vxs.size else float('nan'),
        'min_h': float(np.min(heights)), 'max_tilt': float(np.max(tilts)),
        'sat_frac': sat_steps / max(sim_steps, 1),
        'yaw_deg': float(np.degrees((base_yaw(d, drv.base) - yaw0 + np.pi) % (2 * np.pi) - np.pi)),
        'policy_kind': drv.policy_kind, 'history': drv.hist, 'deploy': str(drv.deploy_path),
    }
    env.close()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', type=Path, default=DEFAULT_POLICY, help='TorchScript export (final.pt)')
    ap.add_argument('--deploy', type=Path, default=None, help='deploy.yaml (default: next to --policy)')
    ap.add_argument('--scenes', nargs='+', default=['flat'],
                    help='scene names (see XTERRA_GYM.md), or "all" for every scene: ' + ' '.join(ALL_SCENES))
    ap.add_argument('--vx', type=float, default=3.0)
    ap.add_argument('--vy', type=float, default=0.0)
    ap.add_argument('--wz', type=float, default=0.0)
    ap.add_argument('--duration', type=float, default=15.0, help='seconds of simulated time per scene')
    ap.add_argument('--friction', type=float, default=0.8,
                    help='wheel-ground friction (0.8 = the model value; patches with their own priority win)')
    ap.add_argument('--stop-x', type=float, default=None,
                    help='end a run once the robot is this far along +x (m), e.g. the end of a course')
    ap.add_argument('--gamma', type=float, default=0.0,
                    help='difficulty 0..1: payload / COM offset, wheel and ground friction, motor and mass '
                         'scaling, delay, sensor noise, pushes (terrain unchanged; see the docstring)')
    ap.add_argument('--no-heading-hold', action='store_true',
                    help='disable the heading-hold loop (Terrain.py / sim2sim HeadingHold, stiffness 2.0)')
    ap.add_argument('--seed', type=int, default=0, help='seed for the random parts of the gamma randomisation')
    ap.add_argument('--actuator', choices=('measured', 'trained'), default='measured')
    ap.add_argument('--density', type=float, default=1.0, help='dash_endless obstacle density 0..1')
    ap.add_argument('--json', type=Path, default=None, help='also write the result rows to this JSON file')
    ap.add_argument('--render', action='store_true')
    ap.add_argument('--realtime', action='store_true', help='with --render: pace to real time')
    args = ap.parse_args()
    deploy = args.deploy
    if args.scenes == ['all']:
        args.scenes = ALL_SCENES
    print(f'policy {args.policy}\ndeploy {deploy or "(auto)"}\ncommand vx={args.vx} vy={args.vy} wz={args.wz}  '
          f'actuator={args.actuator}  friction={args.friction}  gamma={args.gamma}  seed={args.seed}  '
          f'duration={args.duration}s')
    rows = [run_episode(s, args, args.policy, deploy) for s in args.scenes]
    print(f'\n{"scene":<19}{"time s":>7}{"dist x m":>10}{"drift y":>8}{"yaw":>6}{"mean vx":>9}{"vx>2s":>8}'
          f'{"min h":>7}{"tilt":>6}{"sat %":>7}  result')
    for r in rows:
        print(f'{r["scene"]:<19}{r["t"]:7.1f}{r["dist_x"]:10.2f}{r["dist_y"]:8.2f}{r["yaw_deg"]:6.0f}'
              f'{r["mean_vx"]:9.2f}{r["vx_after_2s"]:8.2f}{r["min_h"]:7.3f}{r["max_tilt"]:6.0f}'
              f'{100 * r["sat_frac"]:7.1f}  {"FELL" if r["fell"] else "ok"} ({r["end"]})')
    if args.json:
        import json
        args.json.write_text(json.dumps(rows, indent=1, default=float))
        print(f'results -> {args.json}')
    if args.render:
        # The MuJoCo passive viewer can crash during interpreter teardown (seen on Wayland) after the run
        # is complete; everything is printed by now, so leave without running the teardown.
        sys.stdout.flush()
        os._exit(0)


if __name__ == '__main__':
    main()
