"""PS domain randomisation + scenes + simulation core for the live / batch tester.

Lives OUTSIDE the team repo. It imports the repo's own sim2sim driver
(``scripts/sim2sim_mujoco_dhav1w.py``) and reuses its ``build_context`` for every
contract detail (deploy.yaml parsing, joint order, obs clips/scales, history
layout, action scales, target clips, PD gains, DC-motor torque-speed law), so
the observation the policy sees here is built exactly as sim2sim builds it.
Only the things sim2sim cannot do live are new: a re-massable payload slot,
DR re-sampling, actuator delay, obs noise / encoder bias, shoves, and the
PS test scenes.

Randomisation ranges
--------------------
``train``   the ranges the MUJICA stroke4 run trained on (params/env.yaml).
``ps``      the PS test envelope: training DR, plus the PS payload
            (0/2/5/10 kg, COM +-7 cm x/y, 0..+14 cm z), low-friction floors
            (rain -> marble tiles) and the PS 250 N x 0.1 s lateral push.
``extreme`` beyond the PS: 10-12 kg corner payloads, mu down to 0.2, +-30 %
            gains, 85 % torque, up to 30 ms leg delay, 1.5x noise.
"""

from __future__ import annotations

import copy
import math
import os
import shutil
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO = Path(os.environ.get("XTERRA_REPO", TOOLS_DIR.parent / "xterra_high_speed_challenge")).resolve()
SCRIPTS = REPO / "scripts"
LOCAL_OUT = TOOLS_DIR.parent / "mujica_local"
for _p in (str(REPO), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sim2sim_mujoco_dhav1w as drv  # noqa: E402
import _scene_builder as sb  # noqa: E402

# Training physics step: decimation 4 at policy_dt 0.02 s (params/env.yaml).
# mjlab actuator lags are counted in THESE steps.
TRAIN_PHYS_DT = 0.005
PAYLOAD_BODY = "ps_payload"
PAYLOAD_HALF = np.array([0.10, 0.08, 0.05])
WHEEL_GEOMS = drv.FOOT_GEOM_NAMES


# --------------------------------------------------------------------------- #
# Policy resolution
# --------------------------------------------------------------------------- #
def find_default_policy() -> Path | None:
    """Newest ``models/*/model_*.pt`` in the repo (the latest trained run)."""
    cands = sorted((REPO / "models").glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def prepare_policy(policy: str, deploy_override: str | None, skill: int = 0,
                   use_selector: bool = False) -> tuple[str, str | None]:
    """Return ``(torchscript_or_mlp_path, deploy_yaml_path)``.

    A raw MUJICA checkpoint (``mujica_actor_meta``) is exported to TorchScript
    once with the repo's own ``export_final.build_mujica_policy`` into
    ``mujica_local/<run>/live_s<skill>[_sel]/`` (never into submission/), with
    the run's deploy.yaml and its trained command envelope beside it.
    """
    import torch

    p = Path(policy).expanduser().resolve()
    if not p.is_file():
        raise SystemExit(f"[ERROR] no such policy: {p}")
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    except Exception:  # TorchScript archive
        ckpt = None
    if not (isinstance(ckpt, dict) and "mujica_actor_meta" in ckpt):
        return str(p), deploy_override

    import export_final as ef

    out_dir = LOCAL_OUT / p.parent.name / f"live_s{skill}{'_sel' if use_selector else ''}"
    out = out_dir / "final.pt"
    dy = out_dir / "deploy.yaml"
    if not out.exists() or out.stat().st_mtime < p.stat().st_mtime or not dy.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        net, _ = ef.build_mujica_policy(ckpt, skill, use_selector)
        torch.jit.script(net).save(str(out))
        src = next((c for c in (p.parent / "params" / "deploy.yaml", p.parent / "deploy.yaml")
                    if c.exists()), None)
        if src is None and deploy_override is None:
            raise SystemExit(f"[ERROR] no deploy.yaml next to {p}; pass --deploy-cfg")
        if src is not None:
            shutil.copy2(src, dy)
            lim = ckpt.get("mujica_twist_command")
            if lim:
                import yaml
                doc = yaml.safe_load(dy.read_text()) or {}
                doc["twist_command"] = lim
                dy.write_text(yaml.safe_dump(doc, sort_keys=False))
        print(f"[LIVE] exported MUJICA checkpoint -> {out}")
    return str(out), (deploy_override or (str(dy) if dy.exists() else None))


# --------------------------------------------------------------------------- #
# Scenes (written next to the robot MJCF, gitignored as xmls/scene_**)
# --------------------------------------------------------------------------- #
def _sphere_field(rng, x0, x1, half_w, spacing, h_max, h_min_frac, r0, tag) -> list[str]:
    """Half-buried spheres: smooth bumps whose caps rise h_min_frac..1 x h_max."""
    out, k = [], 0
    for x in np.arange(x0, x1, spacing):
        for y in np.arange(-half_w, half_w + 1e-9, spacing):
            xx = x + rng.uniform(-0.35, 0.35) * spacing
            yy = y + rng.uniform(-0.35, 0.35) * spacing
            h = rng.uniform(h_min_frac, 1.0) * h_max
            r = r0 * rng.uniform(0.8, 1.4)
            out.append(f'    <geom name="{tag}_{k}" type="sphere" size="{r:.3f}" '
                       f'pos="{xx:.3f} {yy:.3f} {h - r:.4f}" material="stair" contype="1" conaffinity="1"/>')
            k += 1
    return out


def _curbs(rng, x0, x1, every, half_w, h_lo, h_hi, tag) -> list[str]:
    """Rounded curbs across the lane: capsules buried so h_lo..h_hi pokes out."""
    out = []
    for k, x in enumerate(np.arange(x0, x1, every)):
        h = rng.uniform(h_lo, h_hi)
        r = max(h, 0.06)
        out.append(f'    <geom name="{tag}_{k}" type="capsule" size="{r:.3f} {half_w:.2f}" '
                   f'pos="{x:.2f} 0 {h - r:.4f}" quat="0.7071068 0.7071068 0 0" '
                   f'material="stair" contype="1" conaffinity="1"/>')
    return out


def _platforms(rng, x0, x1, length, gap, half_w, h_lo, h_hi, tag) -> list[str]:
    """Square-edged steps: a platform h_lo..h_hi tall, then back down to ground."""
    out, x, k = [], x0, 0
    while x + length < x1:
        h = rng.uniform(h_lo, h_hi)
        out.append(f'    <geom name="{tag}_{k}" type="box" size="{length / 2:.2f} {half_w:.2f} {h / 2:.4f}" '
                   f'pos="{x + length / 2:.2f} 0 {h / 2:.4f}" material="stair" contype="1" conaffinity="1"/>')
        x += length + gap
        k += 1
    return out


def _lane_marks(x1) -> list[str]:
    """Visual-only 10 m distance posts so speed and drift are readable by eye."""
    out = []
    for k, x in enumerate(range(10, int(x1) + 1, 10)):
        out.append(f'    <geom name="mark_{k}" type="box" size="0.05 0.05 0.25" pos="{x} 4.2 0.25" '
                   f'rgba="1 0.85 0.15 1" contype="0" conaffinity="0"/>')
    return out


def _no_mirror(xml: str) -> str:
    # The stock floor is a 0.2-reflectance mirror: it reflects the BURIED halves
    # of the bump spheres, which then hang below the floor. Matte it.
    # An "infinite" plane (size 0 0) is only DRAWN a few metres around the
    # origin, so a robot doing 6 m/s soon drives off the visible floor; give it
    # a 400 m draw size (plane collision is infinite regardless).
    return (xml.replace('reflectance="0.2"', 'reflectance="0"')
               .replace('type="plane" size="0 0 0.05"', 'type="plane" size="400 400 0.05"'))


def _write(name: str, geoms: list[str], seed: int) -> Path:
    body = (sb._scene_header(f"dhav1w_ps_{name}") + "  <worldbody>\n" + sb._SCENE_LIGHT
            + sb._FLOOR_GEOM + "\n".join(geoms) + "\n  </worldbody>\n</mujoco>\n")
    return sb.write_scene(_no_mirror(body), f"scene_ps_{name}_s{seed}.xml")


def resolve_ps_scene(terrain: str, seed: int = 0) -> Path:
    """Scene path for ``terrain``. The robot spawns at the origin facing +x."""
    rng = np.random.default_rng(seed)
    if terrain in ("flat", "uneven", "stairs", "drop"):
        src = sb.resolve_scene(terrain)
        return sb.write_scene(_no_mirror(src.read_text()), f"scene_ps_{terrain}.xml")
    if terrain == "uneven_long":     # 6 cm training-style rough ground, 200 m
        return _write(terrain, _sphere_field(rng, 2.0, 200.0, 2.5, 0.7, 0.06, 0.35, 0.28, "b")
                      + _lane_marks(200), seed)
    if terrain == "obstacles":       # PS "~10 cm obstacles": bumps + rounded curbs, 250 m
        g = (_sphere_field(rng, 4.0, 250.0, 3.0, 1.3, 0.10, 0.4, 0.30, "b")
             + _curbs(rng, 10.0, 250.0, 7.0, 3.5, 0.03, 0.10, "c"))
        return _write(terrain, g + _lane_marks(250), seed)
    if terrain == "steps":           # square-edged 3-10 cm up/down steps, 200 m
        return _write(terrain, _platforms(rng, 5.0, 200.0, 2.5, 2.5, 3.5, 0.03, 0.10, "p")
                      + _lane_marks(200), seed)
    if terrain == "ps_gauntlet":
        # 0-8 flat | 8-30 uneven 6 cm | 30-55 sprint | 55-80 10 cm bumps+curbs |
        # 80-100 3-10 cm steps | 100-300 sprint
        g = (_sphere_field(rng, 8.0, 30.0, 3.0, 0.65, 0.06, 0.35, 0.28, "u")
             + _sphere_field(rng, 55.0, 80.0, 3.0, 1.2, 0.10, 0.4, 0.30, "b")
             + _curbs(rng, 57.0, 80.0, 5.0, 3.5, 0.03, 0.10, "c")
             + _platforms(rng, 80.0, 100.0, 2.5, 2.5, 3.5, 0.03, 0.10, "p")
             + _lane_marks(300))
        return _write(terrain, g, seed)
    raise ValueError(f"unknown terrain {terrain!r}")


# --------------------------------------------------------------------------- #
# Domain randomisation parameters
# --------------------------------------------------------------------------- #
@dataclass
class DRParams:
    payload_kg: float = 0.0
    payload_dx: float = 0.0
    payload_dy: float = 0.0
    payload_dz: float = 0.10
    wheel_mu_slide: float = 0.8
    wheel_mu_spin: float = 0.02
    wheel_mu_roll: float = 0.01
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    effort_scale: float = 1.0
    leg_lag_train_steps: int = 0      # mjlab DelayedActuator lag, 5 ms steps
    wheel_lag_train_steps: int = 0
    extra_control_delay: int = 0      # whole policy steps (20 ms)
    obs_noise_scale: float = 0.0
    encoder_bias_max_rad: float = 0.0
    push_force_n: float = 250.0
    push_dur_s: float = 0.10
    push_jitter_rad: float = math.radians(30.0)

    def short(self) -> str:
        return (f"load {self.payload_kg:4.1f}kg@({self.payload_dx*100:+.0f},{self.payload_dy*100:+.0f},"
                f"{self.payload_dz*100:+.0f})cm mu {self.wheel_mu_slide:.2f} kp {self.kp_scale:.2f} "
                f"kd {self.kd_scale:.2f} eff {self.effort_scale:.2f} lag {self.leg_lag_train_steps*5}ms "
                f"+{self.extra_control_delay*20}ms noise {self.obs_noise_scale:.1f}x")


def sample_dr_params(rng: np.random.Generator, mode: str = "ps") -> DRParams:
    if mode == "off":
        return DRParams()
    if mode == "train":
        return DRParams(
            payload_kg=0.0, wheel_mu_slide=rng.uniform(0.4, 1.25),
            wheel_mu_spin=rng.uniform(0.005, 0.04), wheel_mu_roll=rng.uniform(0.002, 0.02),
            kp_scale=rng.uniform(0.8, 1.2), kd_scale=rng.uniform(0.8, 1.2),
            leg_lag_train_steps=int(rng.integers(1, 5)), obs_noise_scale=1.0,
            encoder_bias_max_rad=0.015)
    if mode == "ps":
        return DRParams(
            payload_kg=float(rng.choice([0.0, 2.0, 5.0, 10.0])),
            payload_dx=rng.uniform(-0.07, 0.07), payload_dy=rng.uniform(-0.07, 0.07),
            payload_dz=rng.uniform(0.0, 0.14),
            wheel_mu_slide=rng.uniform(0.3, 1.25),
            wheel_mu_spin=rng.uniform(0.005, 0.04), wheel_mu_roll=rng.uniform(0.002, 0.02),
            kp_scale=rng.uniform(0.8, 1.2), kd_scale=rng.uniform(0.8, 1.2),
            leg_lag_train_steps=int(rng.integers(1, 5)), obs_noise_scale=1.0,
            encoder_bias_max_rad=0.015)
    if mode == "extreme":
        sx, sy = rng.choice([-1.0, 1.0], size=2)
        return DRParams(
            payload_kg=rng.uniform(10.0, 12.0),
            payload_dx=sx * 0.07, payload_dy=sy * 0.07, payload_dz=0.14,
            wheel_mu_slide=rng.uniform(0.2, 1.5),
            wheel_mu_spin=rng.uniform(0.003, 0.05), wheel_mu_roll=rng.uniform(0.001, 0.03),
            kp_scale=rng.uniform(0.7, 1.3), kd_scale=rng.uniform(0.7, 1.3),
            effort_scale=rng.uniform(0.85, 1.0),
            leg_lag_train_steps=int(rng.integers(1, 7)), wheel_lag_train_steps=int(rng.integers(0, 3)),
            extra_control_delay=int(rng.integers(0, 2)), obs_noise_scale=1.5,
            encoder_bias_max_rad=0.03,
            push_force_n=rng.uniform(250.0, 320.0), push_dur_s=rng.uniform(0.08, 0.15))
    raise ValueError(f"unknown DR mode {mode!r}")


# Training obs noise (params/env.yaml, uniform additive, RAW units pre-clip/scale)
NOISE_ANG_VEL = 0.2
NOISE_GRAV = 0.05
NOISE_JPOS = 0.01
NOISE_JVEL = 0.5


class HeadingHold:
    """Closed-loop yaw like training's heading command: wz = k * wrap(psi* - psi).

    While the pilot commands a yaw rate it passes through and the held heading
    follows; the moment wz returns to 0 the current heading is latched.
    NOTE: the PS dash is flown by a human with no assist features, so this is a
    diagnostic, not what the leaderboard sees.
    """

    def __init__(self, k: float, lo: float, hi: float) -> None:
        self.k, self.lo, self.hi = float(k), float(lo), float(hi)
        self.target: float | None = None

    @classmethod
    def from_deploy_cfg(cls, deploy_cfg: dict, stiffness: float = 2.0) -> "HeadingHold":
        rng = ((deploy_cfg or {}).get("twist_command") or {}).get("ang_vel_z") or [-1.5, 1.5]
        return cls(stiffness, rng[0], rng[1])

    def reset(self) -> None:
        self.target = None

    def apply(self, cmd: np.ndarray, yaw: float) -> np.ndarray:
        if abs(float(cmd[2])) > 1e-3:
            self.target = None
            return cmd
        if self.target is None:
            self.target = yaw
        err = (self.target - yaw + math.pi) % (2.0 * math.pi) - math.pi
        out = cmd.copy()
        out[2] = float(np.clip(self.k * err, self.lo, self.hi))
        return out


# --------------------------------------------------------------------------- #
# Simulation core (shared by the live viewer and the headless batch)
# --------------------------------------------------------------------------- #
@dataclass
class StepInfo:
    fall_reason: str | None = None
    self_contact: bool = False
    push_vec: np.ndarray | None = None


@dataclass
class Metrics:
    max_tilt_deg: float = 0.0
    self_col_steps: int = 0
    first_self_col_t: float | None = None
    self_pairs: dict = field(default_factory=dict)


class DRSim:
    """One robot in one scene, with live-changeable DR. Not thread-safe."""

    def __init__(self, policy_path: str, deploy_cfg_path: str | None, scene: Path,
                 rng: np.random.Generator, dr_mode: str = "ps", quiet: bool = False) -> None:
        argv = ["--model", str(scene), "--policy", policy_path]
        if deploy_cfg_path:
            argv += ["--deploy-cfg", deploy_cfg_path]
        args = drv._build_parser().parse_args(argv)
        if quiet:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                ctx = drv.build_context(args)
        else:
            ctx = drv.build_context(args)
        self.ctx = ctx
        self.rng = rng
        self.dr_mode = dr_mode

        # Re-compile the scene with a payload slot: a child body of `base`, so
        # nq/nv/nu and every joint index stay exactly what build_context found.
        spec = mujoco.MjSpec.from_file(str(scene))
        pb = spec.body("base").add_body(name=PAYLOAD_BODY, pos=[0.0, 0.0, 0.0])
        pg = pb.add_geom(name=f"{PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=list(PAYLOAD_HALF), contype=0, conaffinity=0, group=1,
                         rgba=[0.95, 0.45, 0.1, 0.9])
        pg.mass = 1e-3
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._scratch = mujoco.MjData(self.model)
        m = self.model
        n = drv.NUM_JOINTS

        def _jid(nm):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)

        self.qpos_idx = np.array([m.jnt_qposadr[_jid(j)] for j in drv.POLICY_JOINT_NAMES], dtype=np.intp)
        self.dof_idx = np.array([m.jnt_dofadr[_jid(j)] for j in drv.POLICY_JOINT_NAMES], dtype=np.intp)
        self.act_idx = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                                 for a in drv.POLICY_ACT_NAMES], dtype=np.intp)
        assert (self.act_idx >= 0).all()
        self.base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.bjid = _jid("floating_base")
        self.payload_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, PAYLOAD_BODY)
        self.payload_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{PAYLOAD_BODY}_geom")
        self.wheel_gids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in WHEEL_GEOMS])
        self.trunk_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "trunk_collision")
        self.robot_geom = np.asarray(m.geom_bodyid) != 0
        self.geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
                           for g in range(m.ngeom)]
        self._ray_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)   # terrain = group 0
        self._ray_gid = np.zeros(1, dtype=np.int32)

        # Contract pieces straight from build_context.
        self.default_joint_pos = np.asarray(ctx.default_joint_pos, dtype=np.float32)
        self.is_pos = np.asarray(ctx._is_position_joint, dtype=bool)
        self.wheel_cols = np.array(drv.WHEEL_COLUMN_IDX)
        a2j = np.asarray(ctx.action_to_joint, dtype=np.intp)
        self.a2j = a2j
        scale = np.asarray(ctx.per_joint_scale, dtype=np.float64)
        self.act_scale_j = scale
        self.target_lo = np.asarray(ctx.target_lo, dtype=np.float64)
        self.target_hi = np.asarray(ctx.target_hi, dtype=np.float64)
        self.base_kp = np.asarray(ctx.kp_arr, dtype=np.float64)
        self.base_kd = np.asarray(ctx.kd_arr, dtype=np.float64)
        self.base_actuator = ctx.actuator
        self.policy = ctx.torch_policy
        self.policy_kind = ctx.torch_policy_kind
        self.n1 = int(ctx.num_one_step_obs)
        self.nh = int(ctx.num_obs_history)
        self.has_pose = bool(ctx.has_pose_cmd)
        self.term_clips = ctx.term_clips
        self.ang_vel_scale = float(ctx.ang_vel_scale)
        self.joint_vel_scale = float(ctx.joint_vel_scale)
        self.is_v2 = bool(ctx.is_v2)
        self.raw_clip = ctx.raw_action_clip
        self.backfill = bool(ctx.backfill_history)
        self.layout = ctx.history_layout
        self.jvel_perm = ctx.legacy_jvel_perm
        self.policy_dt = float(ctx.policy_dt)
        self.spawn_z = float(ctx.spawn_base_z)
        self.deploy_cfg = ctx.deploy_cfg or {}
        self.default_pose = np.asarray(ctx.cmd_pose_list, dtype=np.float32)
        pose_meta = self.deploy_cfg.get("pose_command") or {}
        self.height_range = tuple(pose_meta.get("height_range", (-0.30, 0.05)))
        self.sim_dt = float(m.opt.timestep)
        self.decimation = max(1, int(round(self.policy_dt / self.sim_dt)))
        self.substeps_per_train_step = max(1, int(round(TRAIN_PHYS_DT / self.sim_dt)))
        self.vel_cols = ~self.is_pos

        self.cmd_vel = np.zeros(3, dtype=np.float32)
        self.cmd_pose = self.default_pose.copy()
        self.heading_hold: HeadingHold | None = None
        self.dr = DRParams()
        self.apply_dr(sample_dr_params(rng, dr_mode))
        self.reset()

    # ----- DR ---------------------------------------------------------------
    def apply_dr(self, dr: DRParams) -> float:
        """Push ``dr`` into the model / actuator / delay state. Returns robot mass."""
        self.dr = dr
        m = self.model
        kg = max(float(dr.payload_kg), 1e-3)
        off = np.array([dr.payload_dx, dr.payload_dy, dr.payload_dz])
        a, b, c = PAYLOAD_HALF
        m.body_mass[self.payload_bid] = kg
        m.body_ipos[self.payload_bid] = off
        m.body_iquat[self.payload_bid] = [1.0, 0.0, 0.0, 0.0]
        m.body_inertia[self.payload_bid] = kg / 3.0 * np.array([b*b + c*c, a*a + c*c, a*a + b*b])
        m.geom_pos[self.payload_gid] = off
        m.geom_rgba[self.payload_gid, 3] = 0.9 if dr.payload_kg > 0.05 else 0.0
        m.geom_friction[self.wheel_gids] = [dr.wheel_mu_slide, dr.wheel_mu_spin, dr.wheel_mu_roll]
        # Derived constants on a scratch MjData. mj_setConst also recomputes the
        # visual statistic (extent/center); on a 250 m scene that pushes the
        # near clip plane (znear * extent) out past a metre and the viewer cuts
        # away the floor near the camera, so keep the scene's own values.
        ext, ctr = float(m.stat.extent), m.stat.center.copy()
        mujoco.mj_setConst(m, self._scratch)
        m.stat.extent, m.stat.center[:] = ext, ctr

        self.kp = self.base_kp * np.where(self.is_pos, dr.kp_scale, 1.0)
        self.kd = self.base_kd * dr.kd_scale
        act = copy.deepcopy(self.base_actuator)
        act.effort = act.effort * dr.effort_scale
        act.sat = act.sat * dr.effort_scale
        with np.errstate(invalid="ignore", divide="ignore"):
            act.v_corner = np.where(act.active, act.v_nl * (1.0 + act.effort / act.sat), np.inf)
        self.actuator = act

        k = self.substeps_per_train_step
        self.lag = np.where(self.is_pos, dr.leg_lag_train_steps * k,
                            dr.wheel_lag_train_steps * k).astype(np.intp)
        L = int(self.lag.max()) + 1
        if not hasattr(self, "_tbuf") or self._tbuf.shape[0] != L:
            fill = getattr(self, "targets", self._rest_targets())
            self._tbuf = np.tile(fill, (L, 1))
            self._tptr = 0
        self.encoder_bias = (self.rng.uniform(-1, 1, drv.NUM_JOINTS) * dr.encoder_bias_max_rad
                             ).astype(np.float32)
        self.encoder_bias[self.wheel_cols] = 0.0
        self._ctrl_q = deque(maxlen=dr.extra_control_delay + 1)
        base_sub = float(m.body_subtreemass[self.base_id])
        return base_sub

    def robot_mass(self) -> float:
        return float(self.model.body_subtreemass[self.base_id])

    def _rest_targets(self) -> np.ndarray:
        t = self.default_joint_pos.astype(np.float64).copy()
        t[~self.is_pos] = 0.0
        return t

    # ----- episode ----------------------------------------------------------
    def reset(self) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        adr = m.jnt_qposadr[self.bjid]
        d.qpos[adr:adr + 3] = [0.0, 0.0, self.spawn_z]
        d.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.qpos_idx] = self.default_joint_pos
        mujoco.mj_forward(m, d)
        self.obs_history = np.zeros(self.nh, dtype=np.float32)
        self.primed = False
        self.last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
        self.targets = self._rest_targets()
        self._tbuf[:] = self.targets
        self._tptr = 0
        self._ctrl_q.clear()
        self.push_vec = None
        self.push_end_t = -1.0
        self.step_count = 0
        self.metrics = Metrics()
        if self.heading_hold is not None:
            self.heading_hold.reset()
        est = getattr(self.policy, "estimator", None)
        if hasattr(est, "reset"):
            est.reset()

    def trigger_push(self, angle_w: float | None = None, force: float | None = None,
                     dur: float | None = None, side: float | None = None) -> np.ndarray:
        """250 N shove. Default: lateral in the heading frame, +-30 deg jitter."""
        if angle_w is None:
            yaw = self.yaw()
            s = side if side is not None else float(self.rng.choice([-1.0, 1.0]))
            angle_w = yaw + s * math.pi / 2 + self.rng.uniform(-1, 1) * self.dr.push_jitter_rad
        f = float(force if force is not None else self.dr.push_force_n)
        self.push_vec = np.array([math.cos(angle_w), math.sin(angle_w), 0.0]) * f
        self.push_end_t = float(self.data.time) + float(dur if dur is not None else self.dr.push_dur_s)
        return self.push_vec

    # ----- state readouts ---------------------------------------------------
    def rot(self) -> np.ndarray:
        return drv._rot_from_quat(self.data.xquat[self.base_id])

    def yaw(self) -> float:
        return float(drv._rpy_from_rot(self.rot())[2])

    def lin_vel_b(self) -> np.ndarray:
        return drv.root_link_lin_vel_b(self.data, self.base_id, self.rot())

    def height_above_ground(self) -> float:
        p = self.data.xpos[self.base_id].copy()
        dist = mujoco.mj_ray(self.model, self.data, p, np.array([0.0, 0.0, -1.0]),
                             self._ray_groups, 1, -1, self._ray_gid)
        return float(dist) if dist >= 0 else float(p[2])

    # ----- control ----------------------------------------------------------
    def _policy_step(self) -> None:
        d = self.data
        rot = self.rot()
        jpos = d.qpos[self.qpos_idx].astype(np.float32)
        jvel = d.qvel[self.dof_idx].astype(np.float32)
        proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        ang_vel = (rot.T @ d.cvel[self.base_id][:3]).astype(np.float32)
        ns = self.dr.obs_noise_scale
        if ns > 0:
            u = self.rng.uniform
            ang_vel = ang_vel + u(-1, 1, 3).astype(np.float32) * NOISE_ANG_VEL * ns
            proj_grav = proj_grav + u(-1, 1, 3).astype(np.float32) * NOISE_GRAV * ns
            jpos = jpos + u(-1, 1, drv.NUM_JOINTS).astype(np.float32) * NOISE_JPOS * ns
            jvel = jvel + u(-1, 1, drv.NUM_JOINTS).astype(np.float32) * NOISE_JVEL * ns
        jpos = jpos + self.encoder_bias
        joint_pos_rel = jpos - self.default_joint_pos
        joint_pos_rel[self.wheel_cols] = 0.0
        jv = jvel[self.jvel_perm] if self.jvel_perm is not None else jvel

        cmd = self.cmd_vel
        if self.heading_hold is not None:
            cmd = self.heading_hold.apply(self.cmd_vel, self.yaw())
        self.cmd_obs = cmd

        clips = self.term_clips

        def term(name, raw, scale=1.0):
            c = clips.get(name)
            if c is not None:
                raw = np.clip(raw, c[0], c[1])
            return raw * scale

        parts = [term("velocity_commands", cmd), term("base_ang_vel", ang_vel, self.ang_vel_scale),
                 term("projected_gravity", proj_grav), term("joint_pos_rel", joint_pos_rel),
                 term("joint_vel_rel", jv, self.joint_vel_scale), term("last_action", self.last_action)]
        if self.has_pose:
            parts.append(term("pose_commands", self.cmd_pose))
        cur = np.concatenate(parts).astype(np.float32)
        if not self.primed and self.backfill:
            self.obs_history = np.tile(cur, self.nh // self.n1)
        else:
            self.obs_history = np.concatenate([cur, self.obs_history[: self.nh - self.n1]])
        self.primed = True
        if not self.is_v2:
            self.obs_history = np.clip(self.obs_history, -100.0, 100.0)
        net_in = drv._policy_input(self.obs_history.astype(np.float32), self.layout, self.n1, self.has_pose)

        import torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(net_in)).unsqueeze(0)
            a = self.policy.act_inference(x) if self.policy_kind == "mlp" else self.policy(x)
            act = a.squeeze(0).numpy().astype(np.float32)
        if not np.all(np.isfinite(act)):
            act = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
        if self.raw_clip is not None:
            act = np.clip(act, -self.raw_clip, self.raw_clip)
        self.last_action = act.copy()

        new_t = self.targets.copy()
        j = self.a2j
        raw = act.astype(np.float64) * self.act_scale_j[j]
        raw = np.where(self.is_pos[j], self.default_joint_pos[j] + raw, raw)
        new_t[j] = np.clip(raw, self.target_lo[j], self.target_hi[j])
        self._ctrl_q.append(new_t)
        self.targets = self._ctrl_q[0] if len(self._ctrl_q) == self._ctrl_q.maxlen else new_t

    def step(self) -> StepInfo:
        """One physics substep (policy runs every ``decimation`` substeps)."""
        m, d = self.model, self.data
        if self.step_count % self.decimation == 0:
            self._policy_step()
        L = self._tbuf.shape[0]
        self._tptr = (self._tptr + 1) % L
        self._tbuf[self._tptr] = self.targets
        eff = self._tbuf[(self._tptr - self.lag) % L, np.arange(drv.NUM_JOINTS)]
        q = d.qpos[self.qpos_idx]
        dq = d.qvel[self.dof_idx]
        tau = np.where(self.is_pos, self.kp * (eff - q) - self.kd * dq, self.kd * (eff - dq))
        tau, _, _ = self.actuator.clip(tau, dq)
        d.ctrl[self.act_idx] = np.where(np.isfinite(tau), tau, 0.0)

        info = StepInfo()
        if self.push_vec is not None and d.time <= self.push_end_t:
            d.xfrc_applied[self.base_id, :3] = self.push_vec
            info.push_vec = self.push_vec
        else:
            d.xfrc_applied[self.base_id, :3] = 0.0
            self.push_vec = None
        mujoco.mj_step(m, d)
        self.step_count += 1

        # contacts: self-collision and trunk-vs-terrain, vectorised
        nc = d.ncon
        if nc:
            g = d.contact.geom[:nc]
            rob = self.robot_geom[g]
            selfc = rob[:, 0] & rob[:, 1]
            if selfc.any():
                info.self_contact = True
                mt = self.metrics
                mt.self_col_steps += 1
                if mt.first_self_col_t is None:
                    mt.first_self_col_t = float(d.time)
                for g1, g2 in g[selfc]:
                    key = " | ".join(sorted((self.geom_names[g1], self.geom_names[g2])))
                    mt.self_pairs[key] = mt.self_pairs.get(key, 0) + 1
            trunk = ((g[:, 0] == self.trunk_gid) & ~rob[:, 1]) | ((g[:, 1] == self.trunk_gid) & ~rob[:, 0])
            if trunk.any() and d.time >= 0.3:
                info.fall_reason = "trunk/body touched terrain"
        if self.step_count % self.decimation == 0 and info.fall_reason is None:
            rpy = drv._rpy_from_rot(self.rot())
            tilt = max(abs(math.degrees(rpy[0])), abs(math.degrees(rpy[1])))
            self.metrics.max_tilt_deg = max(self.metrics.max_tilt_deg, tilt)
            if d.time >= 0.3:
                if tilt >= 70.0:
                    info.fall_reason = f"tilt {tilt:.0f} deg >= 70"
                else:
                    h = self.height_above_ground()
                    if h < 0.14:
                        info.fall_reason = f"base {h:.2f} m above ground < 0.14"
        return info


def parse_cmd_stages(raw_items: list[str] | None, default_dur: float) -> list[tuple[float, float, float, float]]:
    """``--cmd-stages`` -> [(vx, vy, wz, dur_s)].

    Tokens: ``5`` (default duration), ``5.5:4`` (vx:dur) or ``vx,vy,wz:dur``.
    """
    stages = []
    for item in raw_items or []:
        for tok in item.replace(";", " ").split():
            cmd_part, _, dur_part = tok.partition(":")
            dur = max(0.2, float(dur_part)) if dur_part else max(0.2, float(default_dur))
            vals = [float(x) for x in cmd_part.split(",") if x.strip()]
            if not 1 <= len(vals) <= 3:
                raise ValueError(f"bad --cmd-stages token {tok!r}")
            vals += [0.0] * (3 - len(vals))
            stages.append((float(np.clip(vals[0], -2.0, 7.0)), float(np.clip(vals[1], -1.5, 1.5)),
                           float(np.clip(vals[2], -2.0, 2.0)), dur))
    return stages
