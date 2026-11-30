"""Shared helpers for live MuJoCo DR testing and 200-iter extreme PS evaluation.

Provides:
1. Universal policy loader (supports raw MUJICA checkpoints with
   ``mujica_actor_meta``, exported TorchScript ``final.pt``, and stock rsl-rl
   MLP checkpoints) plus ``deploy.yaml`` resolution.
2. High-contrast MuJoCo scene builders with visible steps, discrete obstacles
   (up to 10 cm), uneven bumps, ramps, and an open 100 m sprint lane.
3. Dynamic rigid payload attachment with 3D COM offset ``(dx, dy, dz)`` and
   live ``mj_setConst`` mutation so mass and extreme corner offsets can be
   switched on the fly or randomized per rollout.
4. Full PS Domain Randomization sampler & applier (wheel/ground friction,
   torsional/rolling friction, motor kp/kd/effort scaling, link mass jitter,
   joint encoder bias, observation noise, action delay buffer, and 250 N x 0.1 s
   shoves).
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sim2sim_mujoco_dhav1w as drv  # noqa: E402
from _actuator import ActuatorModel  # noqa: E402
from _contacts import ContactProbe, SelfContactProbe  # noqa: E402
import _scene_builder as scenebuild  # noqa: E402

PAYLOAD_BODY_NAME = "eval_payload"
PAYLOAD_GEOM_NAME = "eval_payload_geom"
PAYLOAD_HALF_SIZE = (0.09, 0.07, 0.045)

PS_CORNERS_XY = (
    (0.07, 0.07),
    (0.07, -0.07),
    (-0.07, 0.07),
    (-0.07, -0.07),
)


# --------------------------------------------------------------------------- #
# 1. Universal Policy + deploy.yaml Loader
# --------------------------------------------------------------------------- #
def find_default_policy() -> Path | None:
    """Pick the best default policy present in the repo."""
    candidates = [
        _REPO_ROOT / "models" / "mujica_stroke4" / "model_499.pt",
        _REPO_ROOT / "submission" / "final.pt",
        _REPO_ROOT / "models" / "bestmodel.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def resolve_deploy_cfg(policy_path: str | Path, override: str | None = None) -> dict:
    """Find and parse ``deploy.yaml`` next to a checkpoint or exported final.pt."""
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"deploy.yaml not found at {p}")
        import yaml
        print(f"[INFO] Reading deploy descriptor: {p}")
        with open(p) as f:
            return yaml.unsafe_load(f) or {}

    pp = Path(policy_path)
    candidates = [
        pp.parent / "params" / "deploy.yaml",
        pp.parent / "deploy.yaml",
        pp.parent.parent / "params" / "deploy.yaml",
        _REPO_ROOT / "submission" / "deploy.yaml",
    ]
    for c in candidates:
        if c.is_file():
            import yaml
            print(f"[INFO] Reading deploy descriptor: {c}")
            with open(c) as f:
                return yaml.unsafe_load(f) or {}
    return drv._resolve_deploy_cfg(str(policy_path), None)


def load_policy_universal(
    policy_path: str | Path,
    deploy_cfg: dict | None = None,
    *,
    skill: int = 0,
    use_selector: bool = False,
) -> tuple[str, Any, int, int]:
    """Load MUJICA checkpoints, TorchScript ``final.pt``, or stock MLP checkpoints.

    Returns ``(kind, callable_module, num_one_step_obs, history_length)`` where
    ``kind`` is ``"jit"`` or ``"mlp"``.
    """
    import torch

    pp = str(policy_path)
    # Try TorchScript first if it's already a scripted module (or torch.load dict).
    try:
        ckpt = torch.load(pp, map_location="cpu", weights_only=False)
    except Exception:
        scripted = torch.jit.load(pp, map_location="cpu")
        scripted.eval()
        n1, hist = drv._resolve_obs_split(None, deploy_cfg)
        print(f"[INFO] Loaded TorchScript policy: {pp} (n1={n1}, hist={hist})")
        return ("jit", scripted, n1, hist)

    if isinstance(ckpt, dict) and "mujica_actor_meta" in ckpt:
        from xterra_loco.mjlab.rl.mujica.networks import MujicaActor, SkillSelectorNet

        meta = ckpt["mujica_actor_meta"]
        actor = MujicaActor.from_meta(meta)
        actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
        actor.eval()
        selector = None
        if use_selector:
            if "selector_state_dict" not in ckpt:
                raise ValueError("--selector requested, but checkpoint has no selector_state_dict")
            sm = ckpt["selector_meta"]
            selector = SkillSelectorNet(
                sm["input_dim"], sm["num_skills"], sm["hidden_dims"], sm["activation"]
            )
            selector.load_state_dict(ckpt["selector_state_dict"])
            selector.eval()
        mod = actor.as_jit(skill_index=skill, selector=selector)
        mod.eval()
        n1 = int(sum(meta["term_dims"]))
        hist = int(meta["history_length"])
        mode_s = "selector" if selector is not None else f"skill={skill}"
        print(
            f"[INFO] Loaded MUJICA checkpoint: {pp} "
            f"(iter={ckpt.get('iter')}, obs={n1}x{hist}={n1*hist}, {mode_s})"
        )
        return ("jit", mod, n1, hist)

    if isinstance(ckpt, torch.jit.ScriptModule):
        ckpt.eval()
        n1, hist = drv._resolve_obs_split(None, deploy_cfg)
        print(f"[INFO] Loaded TorchScript policy: {pp} (n1={n1}, hist={hist})")
        return ("jit", ckpt, n1, hist)

    return drv._build_torch_policy(pp, legacy=False, deploy_cfg=deploy_cfg)


@dataclass
class PolicyBundle:
    """Resolved runtime contract + weights for a DHAV-1W policy."""

    policy_path: Path
    kind: str
    module: Any
    deploy_cfg: dict
    num_one_step_obs: int
    history_length: int
    num_obs_history: int
    has_pose_cmd: bool
    history_layout: str
    backfill_history: bool
    is_v2: bool
    raw_action_clip: float | None
    policy_dt: float
    default_joint_pos: np.ndarray
    init_pos_z: float
    per_joint_scale: np.ndarray
    per_joint_kind: list[str]
    target_lo: np.ndarray
    target_hi: np.ndarray
    action_to_joint: np.ndarray
    kp_base: np.ndarray
    kd_base: np.ndarray
    effort_base: np.ndarray
    ang_vel_scale: float
    joint_vel_scale: float
    term_clips: dict[str, tuple[float, float]]
    default_pose_cmd: np.ndarray
    pose_meta: dict | None
    legacy_jvel_perm: np.ndarray | None
    actuator_args: Any


def load_policy_bundle(
    policy_path: str | Path,
    deploy_cfg_override: str | None = None,
    *,
    skill: int = 0,
    use_selector: bool = False,
    actuator_model: str = "auto",
) -> PolicyBundle:
    """Build a complete :class:`PolicyBundle` ready for live or batched rollouts."""
    pp = Path(policy_path)
    if not pp.is_file():
        raise FileNotFoundError(f"Policy file not found: {pp}")

    deploy_cfg = resolve_deploy_cfg(pp, deploy_cfg_override)
    obs_names_raw = [t.get("name") for t in (deploy_cfg.get("observations") or []) if isinstance(t, dict)]
    if not obs_names_raw or "joint_vel_rel_legs" in obs_names_raw:
        legacy_jvel_perm = drv._detect_legacy_jvel_split(str(pp), deploy_cfg)
    else:
        legacy_jvel_perm = None
    default_joint_pos = np.asarray(
        deploy_cfg.get("default_joint_pos", drv.DEFAULT_JOINT_POS), dtype=np.float32
    )
    deploy_joint_names = deploy_cfg.get("joint_names")
    if deploy_joint_names and list(deploy_joint_names) != drv.POLICY_JOINT_NAMES:
        raise ValueError(
            f"deploy.yaml joint_names mismatch: expected {drv.POLICY_JOINT_NAMES}, got {deploy_joint_names}"
        )

    layout = drv._resolve_action_layout(deploy_cfg)
    kp_base, kd_base, effort_base = drv._per_joint_gains_from_deploy(
        deploy_cfg, layout["per_joint_kind"], drv.NUM_JOINTS
    )
    obs_scales, obs_order, term_clips = drv._parse_obs_terms(deploy_cfg)
    ang_vel_scale = float(obs_scales.get("base_ang_vel", drv.ANG_VEL_SCALE)) if obs_scales else drv.ANG_VEL_SCALE
    joint_vel_scale = float(obs_scales.get("joint_vel_rel", drv.JOINT_VEL_SCALE)) if obs_scales else drv.JOINT_VEL_SCALE

    is_v2 = bool(deploy_cfg) and deploy_cfg.get("schema_version") == 2
    raw_action_clip = deploy_cfg.get("raw_action_clip")
    if raw_action_clip is not None:
        raw_action_clip = float(raw_action_clip)
    backfill_history = bool(deploy_cfg.get("history_backfill_first_frame", False))
    history_layout = drv.resolve_history_layout(deploy_cfg)
    policy_dt = float(deploy_cfg.get("policy_dt", drv.POLICY_DT))
    init_pos_z = float(deploy_cfg.get("init_pos_z", 0.45))

    kind, module, n1, hist = load_policy_universal(
        pp, deploy_cfg, skill=skill, use_selector=use_selector
    )
    has_pose_cmd = (n1 == drv.NUM_ONE_STEP_OBS_POSE)
    if n1 not in (drv.NUM_ONE_STEP_OBS, drv.NUM_ONE_STEP_OBS_POSE):
        raise ValueError(f"Unsupported one-step obs dim {n1} for DHAV-1W")

    pose_meta = deploy_cfg.get("pose_command")
    if pose_meta and pose_meta.get("nominal"):
        cmd_pose = np.asarray(pose_meta["nominal"], dtype=np.float32)
    elif pose_meta and pose_meta.get("nominal_height") is not None:
        cmd_pose = np.zeros(3, dtype=np.float32)
    else:
        cmd_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    class _ActArgs:
        pass

    aargs = _ActArgs()
    aargs.actuator_model = actuator_model
    aargs.actuator_report = False

    return PolicyBundle(
        policy_path=pp,
        kind=kind,
        module=module,
        deploy_cfg=deploy_cfg,
        num_one_step_obs=n1,
        history_length=hist,
        num_obs_history=n1 * hist,
        has_pose_cmd=has_pose_cmd,
        history_layout=history_layout,
        backfill_history=backfill_history,
        is_v2=is_v2,
        raw_action_clip=raw_action_clip,
        policy_dt=policy_dt,
        default_joint_pos=default_joint_pos,
        init_pos_z=init_pos_z,
        per_joint_scale=layout["per_joint_scale"],
        per_joint_kind=layout["per_joint_kind"],
        target_lo=layout["per_joint_target_lo"],
        target_hi=layout["per_joint_target_hi"],
        action_to_joint=layout["action_to_joint"],
        kp_base=kp_base,
        kd_base=kd_base,
        effort_base=effort_base,
        ang_vel_scale=ang_vel_scale,
        joint_vel_scale=joint_vel_scale,
        term_clips=term_clips,
        default_pose_cmd=cmd_pose,
        pose_meta=pose_meta,
        legacy_jvel_perm=legacy_jvel_perm,
        actuator_args=aargs,
    )


# --------------------------------------------------------------------------- #
# 2. High-Visibility Scenes (Grass, Stones, Bumps, Speed Bumps, Obstacles)
# --------------------------------------------------------------------------- #
_EXTRA_MATERIALS = """\
    <!-- Natural obstacle materials (stones, rocks, speed bumps, timber, turf) -->
    <material name="stone_dark" rgba="0.32 0.34 0.36 1" specular="0.15" roughness="0.85"/>
    <material name="stone_light" rgba="0.60 0.58 0.54 1" specular="0.2" roughness="0.75"/>
    <material name="stone_sand" rgba="0.64 0.52 0.38 1" specular="0.1" roughness="0.9"/>
    <material name="speedbump_yellow" rgba="0.94 0.78 0.12 1" specular="0.35" shininess="0.5"/>
    <material name="speedbump_white" rgba="0.88 0.88 0.88 1" specular="0.25" shininess="0.4"/>
    <material name="bump_turf" rgba="0.20 0.44 0.16 1" specular="0.08" roughness="0.95"/>
    <material name="wood_log" rgba="0.42 0.26 0.15 1" specular="0.12" roughness="0.85"/>

    <!-- High-visibility & legacy materials -->
    <material name="obs_low"  rgba="0.20 0.78 0.85 1" specular="0.2" shininess="0.3"/>
    <material name="obs_mid"  rgba="0.95 0.78 0.15 1" specular="0.2" shininess="0.3"/>
    <material name="obs_high" rgba="0.92 0.32 0.18 1" specular="0.2" shininess="0.3"/>
    <material name="step_mat" rgba="0.30 0.65 0.95 1" specular="0.2" shininess="0.3"/>
    <material name="bump_mat" rgba="0.72 0.68 0.55 1"/>
    <material name="ramp_mat" rgba="0.38 0.72 0.45 1"/>
"""


def _wrap_scene(model_name: str, body_geoms: list[str], robot: str = "dhav1w", grassy: bool = True) -> str:
    hdr = scenebuild._scene_header(model_name, robot)
    # Inject high-contrast materials right before </asset>
    hdr = hdr.replace("  </asset>", _EXTRA_MATERIALS + "  </asset>")
    floor_geom = (
        '    <geom name="floor" type="plane" size="0 0 0.05" material="grass" contype="1" conaffinity="1"/>\n'
        if grassy
        else scenebuild._FLOOR_GEOM
    )
    return (
        hdr
        + "  <worldbody>\n"
        + scenebuild._SCENE_LIGHT
        + floor_geom
        + "\n".join(body_geoms)
        + "\n  </worldbody>\n"
        + "</mujoco>\n"
    )


def _mat_for_height(h: float) -> str:
    if h <= 0.045:
        return "obs_low"
    if h <= 0.075:
        return "obs_mid"
    return "obs_high"


def build_ps_gauntlet_scene(seed: int = 7, robot: str = "dhav1w") -> str:
    """Rich interactive live-test course visible in MuJoCo:

    - Clear flat spawn pad around (0, 0).
    - Center lane (y in [-2.6, +2.6], x in [3..72]):
        * Visible steps / curbs 3..10 cm high (colour-coded cyan/yellow/orange)
        * Discrete 2..10 cm rectangular block obstacles
        * 5..9 cm uneven cobblestone bumps
    - Left lane (y in [+3.8, +8.2], x in [3..45]):
        * Ascending 6 cm -> 8 cm -> 10 cm stairs + ramp
    - Right lane (y in [-8.5, -3.5]):
        * Wide flat 100 m high-speed sprint lane with edge hurdle markers
    """
    rng = np.random.default_rng(seed)
    geoms: list[str] = []
    idx = 0

    # --- Center lane: sequential wide curbs / steps (x = 3.5 .. 22.0 m) ---
    step_specs = [
        (4.0, 1.4, 0.03),
        (7.5, 1.5, 0.05),
        (11.0, 1.6, 0.08),
        (14.5, 1.5, 0.10),
        (18.0, 1.5, 0.06),
        (21.5, 1.6, 0.09),
    ]
    for cx, lx, h in step_specs:
        mat = _mat_for_height(h)
        geoms.append(
            f'    <geom name="g_step_{idx}" type="box" material="{mat}" contype="1" conaffinity="1" '
            f'size="{lx/2:.3f} 2.400 {h/2:.4f}" pos="{cx:.3f} 0.0 {h/2:.4f}"/>'
        )
        idx += 1

    # --- Center lane: discrete 2..10 cm obstacles (x = 24 .. 48 m) ---
    for x_band in np.arange(24.5, 48.0, 1.5):
        n_obs = int(rng.integers(2, 4))
        for _ in range(n_obs):
            cx = float(x_band + rng.uniform(-0.4, 0.4))
            cy = float(rng.uniform(-2.1, 2.1))
            hx = float(rng.uniform(0.18, 0.55))
            hy = float(rng.uniform(0.20, 0.65))
            h = float(rng.uniform(0.025, 0.10))
            mat = _mat_for_height(h)
            geoms.append(
                f'    <geom name="g_obs_{idx}" type="box" material="{mat}" contype="1" conaffinity="1" '
                f'size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{cx:.3f} {cy:.3f} {h/2:.4f}"/>'
            )
            idx += 1

    # --- Center lane: uneven cobblestone bumps (x = 49 .. 68 m) ---
    for xi in np.arange(49.5, 68.0, 0.65):
        for yi in np.arange(-2.2, 2.3, 0.65):
            x = float(xi + rng.uniform(-0.2, 0.2))
            y = float(yi + rng.uniform(-0.2, 0.2))
            h = float(rng.uniform(0.035, 0.095))
            r = float(rng.uniform(0.24, 0.38))
            geoms.append(
                f'    <geom name="g_bump_{idx}" type="sphere" material="bump_mat" contype="1" conaffinity="1" '
                f'size="{r:.3f}" pos="{x:.3f} {y:.3f} {h - r:.4f}"/>'
            )
            idx += 1

    # --- Negative-x reverse/turning challenge area (x = -14 .. -3.5 m, y = -3 .. +3) ---
    for rx, h in [(-4.5, 0.05), (-7.5, 0.08), (-10.5, 0.10)]:
        mat = _mat_for_height(h)
        geoms.append(
            f'    <geom name="g_rev_{idx}" type="box" material="{mat}" contype="1" conaffinity="1" '
            f'size="0.700 2.400 {h/2:.4f}" pos="{rx:.3f} 0.0 {h/2:.4f}"/>'
        )
        idx += 1

    # --- Left lane (y = +5.8): 8 cm ascending stairs + flat plateau + ramp ---
    stair_h = 0.08
    stair_run = 0.35
    for k in range(1, 9):
        top = k * stair_h
        cx = 4.0 + (k - 0.5) * stair_run
        geoms.append(
            f'    <geom name="g_stair_{idx}" type="box" material="step_mat" contype="1" conaffinity="1" '
            f'size="{stair_run/2:.3f} 1.800 {top/2:.4f}" pos="{cx:.3f} 5.800 {top/2:.4f}"/>'
        )
        idx += 1
    top_p = 8 * stair_h
    plat_cx = 4.0 + 8 * stair_run + 2.0
    geoms.append(
        f'    <geom name="g_plat_{idx}" type="box" material="step_mat" contype="1" conaffinity="1" '
        f'size="2.000 1.800 {top_p/2:.4f}" pos="{plat_cx:.3f} 5.800 {top_p/2:.4f}"/>'
    )
    idx += 1
    # Gentle down-ramp back to ground (rotated box)
    ramp_len = 3.2
    ramp_ang = math.atan2(top_p, ramp_len)
    ramp_cx = plat_cx + 2.0 + ramp_len / 2.0
    ramp_cz = top_p / 2.0 - 0.02
    geoms.append(
        f'    <geom name="g_ramp_{idx}" type="box" material="ramp_mat" contype="1" conaffinity="1" '
        f'size="{math.hypot(ramp_len, top_p)/2:.3f} 1.800 0.030" '
        f'pos="{ramp_cx:.3f} 5.800 {ramp_cz:.4f}" euler="0 {ramp_ang:.4f} 0"/>'
    )
    idx += 1

    # --- Distance markers every 10 m along the right-side sprint lane (visual side rails) ---
    for mx in range(10, 101, 10):
        geoms.append(
            f'    <geom name="g_mark_{idx}" type="box" material="obs_high" contype="0" conaffinity="0" '
            f'size="0.06 0.06 0.25" pos="{mx:.1f} -9.2 0.25"/>'
        )
        idx += 1

    return _wrap_scene("dhav1w_ps_gauntlet", geoms, robot=robot)


def build_ps_obstacles_track(
    max_height: float = 0.08,
    x_start: float = 2.5,
    x_end: float = 95.0,
    y_half: float = 2.4,
    seed: int = 101,
    robot: str = "dhav1w",
) -> str:
    """Diverse outdoor all-terrain park with grass, stones, bumps, speed bumps, logs, and rock slabs."""
    rng = np.random.default_rng(seed)
    geoms: list[str] = []
    idx = 0

    # 1. Periodic Speed Bumps across the path every 5.5..8 meters
    for sb_x in np.arange(x_start + 2.5, x_end, 6.5):
        r_sb = float(rng.uniform(0.32, 0.48))
        h_sb = float(rng.uniform(0.035, 0.065))  # 3.5 to 6.5 cm rise above grass
        w_sb = float(rng.uniform(2.0, 2.8))      # half-width along Y
        y_center = float(rng.uniform(-0.3, 0.3))
        mat = "speedbump_yellow" if rng.random() < 0.65 else "speedbump_white"
        yaw_deg = float(rng.uniform(-8.0, 8.0))
        yaw_rad = math.radians(yaw_deg)
        c_y, s_y = math.cos(yaw_rad / 2), math.sin(yaw_rad / 2)
        q0 = c_y * 0.707107
        q1 = c_y * 0.707107
        q2 = -s_y * 0.707107
        q3 = s_y * 0.707107
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="cylinder" material="{mat}" '
            f'size="{r_sb:.3f} {w_sb:.3f}" pos="{sb_x:.3f} {y_center:.3f} {h_sb - r_sb:.4f}" '
            f'quat="{q0:.5f} {q1:.5f} {q2:.5f} {q3:.5f}" contype="1" conaffinity="1" solref="0.005 1"/>'
        )
        idx += 1

    # 2. Dense natural distribution of stones, mounds, boulders, logs, and slabs
    for x_band in np.arange(x_start, x_end, 1.1):
        n_items = int(rng.integers(2, 5))
        for _ in range(n_items):
            cx = float(x_band + rng.uniform(-0.40, 0.40))
            cy = float(rng.uniform(-y_half, y_half))
            choice = rng.random()

            if choice < 0.28:
                # River stone / rounded boulder (sphere)
                r = float(rng.uniform(0.09, 0.20))
                h = float(rng.uniform(0.025, min(0.075, max_height)))
                mat = str(rng.choice(["stone_dark", "stone_light", "stone_sand"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="sphere" material="{mat}" '
                    f'size="{r:.3f}" pos="{cx:.3f} {cy:.3f} {h - r:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            elif choice < 0.52:
                # Oblong granite rock (ellipsoid)
                rx = float(rng.uniform(0.12, 0.26))
                ry = float(rng.uniform(0.10, 0.22))
                rz = float(rng.uniform(0.06, 0.13))
                h = float(rng.uniform(0.025, min(0.075, max_height)))
                mat = str(rng.choice(["stone_dark", "stone_light", "stone_sand"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="ellipsoid" material="{mat}" '
                    f'size="{rx:.3f} {ry:.3f} {rz:.3f}" pos="{cx:.3f} {cy:.3f} {h - rz:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            elif choice < 0.72:
                # Smooth turf mound / grass mogul (gentle hillock)
                r = float(rng.uniform(0.40, 0.80))
                h = float(rng.uniform(0.03, min(0.065, max_height)))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="sphere" material="bump_turf" '
                    f'size="{r:.3f}" pos="{cx:.3f} {cy:.3f} {h - r:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            elif choice < 0.85:
                # Fallen timber log (horizontal cylinder)
                r_log = float(rng.uniform(0.035, 0.055))
                len_log = float(rng.uniform(0.9, 1.8))
                ang = float(rng.uniform(-30.0, 30.0))
                ang_rad = math.radians(ang)
                c_a, s_a = math.cos(ang_rad / 2), math.sin(ang_rad / 2)
                q0, q1, q2, q3 = c_a * 0.707107, c_a * 0.707107, -s_a * 0.707107, s_a * 0.707107
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="cylinder" material="wood_log" '
                    f'size="{r_log:.3f} {len_log/2:.3f}" pos="{cx:.3f} {cy:.3f} {r_log:.4f}" '
                    f'quat="{q0:.5f} {q1:.5f} {q2:.5f} {q3:.5f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            else:
                # Low natural stone slab / flat stepping curb
                hx = float(rng.uniform(0.18, 0.40))
                hy = float(rng.uniform(0.20, 0.50))
                h = float(rng.uniform(0.025, min(0.060, max_height)))
                mat = str(rng.choice(["stone_light", "stone_sand", "stone_dark"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="box" material="{mat}" '
                    f'size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{cx:.3f} {cy:.3f} {h/2:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            idx += 1

    return _wrap_scene("dhav1w_ps_obstacles", geoms, robot=robot, grassy=True)


def build_complex_grass_scene(
    roughness: float = 0.035,
    max_height: float = 0.08,
    x_start: float = 2.5,
    x_end: float = 95.0,
    y_half: float = 2.2,
    seed: int = 101,
    robot: str = "dhav1w",
) -> str:
    """Complex 3D outdoor terrain: rolling rough grass heightfield with dense multi-scale obstacles:
    - 3D undulating grass heightfield surface (ripples, mounds, depressions)
    - Warning-striped speed bumps across driving path
    - Granite boulders & river stones
    - Fallen timber logs at varied angles
    - Natural stone slabs and stepping curbs
    - Earth mounds and turf moguls
    - Corrugated washboard rumble sections
    - Seamless infinite grass bedrock base
    """
    rng = np.random.default_rng(seed)
    geoms: list[str] = []
    idx = 0

    # 1. Periodic Speed Bumps across the path every 6.0..7.5 meters
    for sb_x in np.arange(x_start + 2.5, x_end, 6.5):
        r_sb = float(rng.uniform(0.32, 0.48))
        h_sb = float(rng.uniform(0.035, 0.065))  # 3.5 to 6.5 cm rise above grass
        w_sb = float(rng.uniform(2.0, 2.8))      # half-width along Y
        y_center = float(rng.uniform(-0.3, 0.3))
        mat = "speedbump_yellow" if rng.random() < 0.65 else "speedbump_white"
        yaw_deg = float(rng.uniform(-8.0, 8.0))
        yaw_rad = math.radians(yaw_deg)
        c_y, s_y = math.cos(yaw_rad / 2), math.sin(yaw_rad / 2)
        q0 = c_y * 0.707107
        q1 = c_y * 0.707107
        q2 = -s_y * 0.707107
        q3 = s_y * 0.707107
        geoms.append(
            f'    <geom name="tr_obs_{idx}" type="cylinder" material="{mat}" '
            f'size="{r_sb:.3f} {w_sb:.3f}" pos="{sb_x:.3f} {y_center:.3f} {h_sb - r_sb:.4f}" '
            f'quat="{q0:.5f} {q1:.5f} {q2:.5f} {q3:.5f}" contype="1" conaffinity="1" solref="0.005 1"/>'
        )
        idx += 1

    # 2. Dense multi-scale distribution of stones, boulders, logs, slabs, and moguls
    for x_band in np.arange(x_start, x_end, 1.15):
        n_items = int(rng.integers(2, 5))
        for _ in range(n_items):
            cx = float(x_band + rng.uniform(-0.45, 0.45))
            cy = float(rng.uniform(-y_half, y_half))
            choice = rng.random()

            if choice < 0.28:
                # River stone / rounded boulder (sphere)
                r = float(rng.uniform(0.09, 0.20))
                h = float(rng.uniform(0.025, min(0.075, max_height)))
                mat = str(rng.choice(["stone_dark", "stone_light", "stone_sand"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="sphere" material="{mat}" '
                    f'size="{r:.3f}" pos="{cx:.3f} {cy:.3f} {h - r:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            elif choice < 0.52:
                # Oblong granite rock (ellipsoid)
                rx = float(rng.uniform(0.12, 0.26))
                ry = float(rng.uniform(0.10, 0.22))
                rz = float(rng.uniform(0.06, 0.13))
                h = float(rng.uniform(0.025, min(0.075, max_height)))
                mat = str(rng.choice(["stone_dark", "stone_light", "stone_sand"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="ellipsoid" material="{mat}" '
                    f'size="{rx:.3f} {ry:.3f} {rz:.3f}" pos="{cx:.3f} {cy:.3f} {h - rz:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            elif choice < 0.70:
                # Smooth turf mound / grass mogul (gentle hillock)
                r = float(rng.uniform(0.40, 0.85))
                h = float(rng.uniform(0.03, min(0.065, max_height)))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="sphere" material="bump_turf" '
                    f'size="{r:.3f}" pos="{cx:.3f} {cy:.3f} {h - r:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            elif choice < 0.85:
                # Fallen timber log (horizontal cylinder)
                r_log = float(rng.uniform(0.035, 0.055))
                len_log = float(rng.uniform(0.9, 1.8))
                ang = float(rng.uniform(-30.0, 30.0))
                ang_rad = math.radians(ang)
                c_a, s_a = math.cos(ang_rad / 2), math.sin(ang_rad / 2)
                q0, q1, q2, q3 = c_a * 0.707107, c_a * 0.707107, -s_a * 0.707107, s_a * 0.707107
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="cylinder" material="wood_log" '
                    f'size="{r_log:.3f} {len_log/2:.3f}" pos="{cx:.3f} {cy:.3f} {r_log:.4f}" '
                    f'quat="{q0:.5f} {q1:.5f} {q2:.5f} {q3:.5f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            else:
                # Low natural stone slab / flat stepping curb
                hx = float(rng.uniform(0.18, 0.40))
                hy = float(rng.uniform(0.20, 0.50))
                h = float(rng.uniform(0.025, min(0.060, max_height)))
                mat = str(rng.choice(["stone_light", "stone_sand", "stone_dark"]))
                geoms.append(
                    f'    <geom name="tr_obs_{idx}" type="box" material="{mat}" '
                    f'size="{hx:.3f} {hy:.3f} {h/2:.4f}" pos="{cx:.3f} {cy:.3f} {h/2:.4f}" contype="1" conaffinity="1" solref="0.005 1"/>'
                )
            idx += 1

    hfield_asset = (
        f'    <hfield name="rough_grass" file="../meshes/hfield_lrough03.png" '
        f'size="55 12 {roughness:.4f} 0.1"/>\n'
    )
    hdr = scenebuild._scene_header(f"{robot}_complex_grass", robot)
    hdr = hdr.replace("  </asset>", _EXTRA_MATERIALS + hfield_asset + "  </asset>")
    # 3D rolling rough grass heightfield floor + infinite safety bedrock grass plane beneath
    floor_geoms = (
        '    <geom name="bedrock" type="plane" size="0 0 0.05" material="grass" pos="0 0 -0.05" contype="1" conaffinity="1"/>\n'
        '    <geom name="floor" type="hfield" hfield="rough_grass" material="grass" pos="50 0 0" contype="1" conaffinity="1" solref="0.005 1"/>\n'
    )
    return (
        hdr
        + "  <worldbody>\n"
        + scenebuild._SCENE_LIGHT
        + floor_geoms
        + "\n".join(geoms)
        + "\n  </worldbody>\n"
        + "</mujoco>\n"
    )


def build_ps_grass_rough_scene(
    roughness: float = 0.035,
    seed: int = 101,
    robot: str = "dhav1w",
) -> str:
    return build_complex_grass_scene(roughness=roughness, seed=seed, robot=robot)


def build_ps_steps_track(
    max_height: float = 0.10,
    x_start: float = 2.5,
    x_end: float = 72.0,
    y_half: float = 6.0,
    seed: int = 202,
    robot: str = "dhav1w",
) -> str:
    """70 m track of wide visible steps/curbs up to 10 cm high."""
    rng = np.random.default_rng(seed)
    geoms: list[str] = []
    idx = 0
    x = x_start
    while x < x_end:
        lx = float(rng.uniform(1.2, 2.8))
        h = float(rng.choice([0.04, 0.06, 0.08, max_height]))
        mat = _mat_for_height(h)
        cx = x + lx * 0.5
        geoms.append(
            f'    <geom name="tr_step_{idx}" type="box" material="{mat}" contype="1" conaffinity="1" '
            f'size="{lx/2:.3f} {y_half:.2f} {h/2:.4f}" pos="{cx:.3f} 0.0 {h/2:.4f}"/>'
        )
        idx += 1
        x += lx + float(rng.uniform(1.2, 2.4))
    return _wrap_scene("dhav1w_ps_steps", geoms, robot=robot)


def build_ps_uneven_track(
    max_height: float = 0.09,
    x_start: float = 1.8,
    x_end: float = 70.0,
    y_half: float = 4.5,
    seed: int = 303,
    robot: str = "dhav1w",
) -> str:
    """70 m strip of half-buried smooth spheres up to ``max_height`` high."""
    rng = np.random.default_rng(seed)
    geoms: list[str] = []
    idx = 0
    for xi in np.arange(x_start, x_end, 0.72):
        for yi in np.arange(-y_half, y_half + 0.01, 0.72):
            x = float(xi + rng.uniform(-0.22, 0.22))
            y = float(yi + rng.uniform(-0.22, 0.22))
            h = float(rng.uniform(0.30, 1.0) * max_height)
            r = float(rng.uniform(0.24, 0.40))
            geoms.append(
                f'    <geom name="tr_bump_{idx}" type="sphere" material="bump_mat" contype="1" conaffinity="1" '
                f'size="{r:.3f}" pos="{x:.3f} {y:.3f} {h - r:.4f}"/>'
            )
            idx += 1
    return _wrap_scene("dhav1w_ps_uneven", geoms, robot=robot)


def resolve_ps_scene(token: str, robot: str = "dhav1w", seed: int = 7) -> Path:
    """Resolve PS terrain tokens or delegate standard tokens to ``_scene_builder``."""
    if token == "ps_gauntlet":
        return scenebuild.write_scene(
            build_ps_gauntlet_scene(seed=seed, robot=robot),
            "scene_ps_gauntlet.xml",
            robot=robot,
        )
    if token in ("complex_grass", "complex", "default"):
        return scenebuild.write_scene(
            build_complex_grass_scene(seed=seed, robot=robot),
            "scene_complex_grass.xml",
            robot=robot,
        )
    if token in ("obstacles", "grass_obstacles"):
        scenebuild.write_scene(
            build_complex_grass_scene(seed=seed, robot=robot),
            "scene_complex_grass.xml",
            robot=robot,
        )
        return scenebuild.write_scene(
            build_complex_grass_scene(seed=seed, robot=robot),
            "scene_ps_obstacles.xml",
            robot=robot,
        )
    if token in ("rough", "grass_rough", "hfield") or token.startswith("rough:"):
        h = float(token.split(":", 1)[1]) if ":" in token else 0.035
        return scenebuild.write_scene(
            build_complex_grass_scene(roughness=h, seed=seed, robot=robot),
            "scene_grass_rough.xml",
            robot=robot,
        )
    if token in ("grass", "park", "flat"):
        return scenebuild.write_scene(
            scenebuild.build_flat_scene(robot=robot),
            "scene_flat.xml",
            robot=robot,
        )
    if token == "steps":
        return scenebuild.write_scene(
            build_ps_steps_track(seed=seed, robot=robot),
            "scene_ps_steps.xml",
            robot=robot,
        )
    if token == "uneven_long":
        return scenebuild.write_scene(
            build_ps_uneven_track(seed=seed, robot=robot),
            "scene_ps_uneven_long.xml",
            robot=robot,
        )
    return scenebuild.resolve_scene(token, robot=robot)


# --------------------------------------------------------------------------- #
# 3. Dynamic Payload + Domain Randomization Engine
# --------------------------------------------------------------------------- #
@dataclass
class DRParams:
    """All domain randomization parameters applied to a single episode / instant."""

    payload_kg: float = 10.0
    payload_dx: float = 0.07
    payload_dy: float = 0.07
    payload_dz: float = 0.14
    wheel_mu_slide: float = 0.60
    wheel_mu_spin: float = 0.02
    wheel_mu_roll: float = 0.01
    wheel_mu_per_leg: dict[str, float] | None = None  # e.g. {"FL": 0.35, "FR": 0.95, "RL": 0.60, "RR": 0.25}
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    effort_scale: float = 1.0
    link_mass_scale: float = 1.0
    joint_damping_scale: float = 1.0
    encoder_bias_max_rad: float = 0.02
    obs_noise_scale: float = 1.0
    physics_delay_steps: int = 2       # @ 2 kHz physics steps (0..4 => 0..2 ms)
    extra_control_delay: int = 0       # extra 50 Hz control ticks (0 or 1 => +20 ms)
    push_force_n: float = 250.0
    push_dur_s: float = 0.10
    push_start_s: float = 3.5
    push_angle_rad: float = 1.5708     # pi/2 = +Y lateral


def sample_dr_params(rng: np.random.Generator, mode: str = "extreme") -> DRParams:
    """Sample a full PS domain-randomization draw.

    Modes:
      - ``"off"``: clean nominal plant (0 kg payload, nominal friction/gains, no bias/noise).
      - ``"ps"``: Problem Statement operating envelope (10 kg, ±7 cm XY / +14 cm Z,
        wide friction, ±20% motor gains, encoder bias, IMU/joint noise, delay, 250 N push).
      - ``"extreme"``: Worst-case PS stress test (10..14 kg heavy bias + forced extreme corners
        (±7 cm, ±7 cm, +14..16 cm) on 50% of runs, slippery-to-sticky friction 0.25..1.25,
        ±25% motor gains, ±15% effort, ±8% link mass jitter, ±0.03 rad encoder bias, 1.5x noise,
        delay up to 4 physics steps + occasional +1 control step, 225..280 N shoves).
    """
    if mode == "off":
        return DRParams(
            payload_kg=0.0, payload_dx=0.0, payload_dy=0.0, payload_dz=0.10,
            wheel_mu_slide=0.60, wheel_mu_spin=0.02, wheel_mu_roll=0.01,
            kp_scale=1.0, kd_scale=1.0, effort_scale=1.0,
            link_mass_scale=1.0, joint_damping_scale=1.0,
            encoder_bias_max_rad=0.0, obs_noise_scale=0.0,
            physics_delay_steps=0, extra_control_delay=0,
            push_force_n=0.0, push_dur_s=0.0, push_start_s=999.0,
        )

    if mode == "ps":
        # Pick random corner or interior offset within ±7 cm XY, +0..+14 cm Z
        if rng.random() < 0.6:
            dx, dy = PS_CORNERS_XY[int(rng.integers(0, 4))]
        else:
            dx = float(rng.uniform(-0.07, 0.07))
            dy = float(rng.uniform(-0.07, 0.07))
        dz = float(rng.uniform(0.05, 0.14))
        pkg = 10.0 if rng.random() < 0.7 else float(rng.uniform(0.0, 12.0))
        ang = float(rng.choice([math.pi / 2, -math.pi / 2])) if rng.random() < 0.7 else float(rng.uniform(-math.pi, math.pi))
        return DRParams(
            payload_kg=pkg,
            payload_dx=dx,
            payload_dy=dy,
            payload_dz=dz,
            wheel_mu_slide=float(rng.uniform(0.35, 1.25)),
            wheel_mu_spin=float(rng.uniform(0.005, 0.04)),
            wheel_mu_roll=float(rng.uniform(0.002, 0.02)),
            kp_scale=float(rng.uniform(0.80, 1.20)),
            kd_scale=float(rng.uniform(0.80, 1.20)),
            effort_scale=float(rng.uniform(0.90, 1.10)),
            link_mass_scale=float(rng.uniform(0.95, 1.05)),
            joint_damping_scale=float(rng.uniform(0.90, 1.10)),
            encoder_bias_max_rad=0.02,
            obs_noise_scale=1.0,
            physics_delay_steps=int(rng.integers(1, 5)),
            extra_control_delay=0,
            push_force_n=250.0,
            push_dur_s=0.10,
            push_start_s=float(rng.uniform(2.5, 5.5)),
            push_angle_rad=ang,
        )

    # mode == "extreme"
    u = float(rng.random())
    if u < 0.15:
        pkg = 0.0
    elif u < 0.55:
        pkg = 10.0
    else:
        pkg = float(rng.uniform(10.0, 14.0))

    if rng.random() < 0.55:
        dx, dy = PS_CORNERS_XY[int(rng.integers(0, 4))]
        dz = float(rng.uniform(0.12, 0.16))
    else:
        dx = float(rng.uniform(-0.075, 0.075))
        dy = float(rng.uniform(-0.075, 0.075))
        dz = float(rng.uniform(0.0, 0.16))

    # Mostly lateral +/-90 deg shoves per PS, plus diagonal surprises
    ang = float(rng.choice([math.pi / 2, -math.pi / 2])) if rng.random() < 0.70 else float(rng.uniform(-math.pi, math.pi))
    return DRParams(
        payload_kg=pkg,
        payload_dx=dx,
        payload_dy=dy,
        payload_dz=dz,
        wheel_mu_slide=float(rng.uniform(0.25, 1.25)),
        wheel_mu_spin=float(rng.uniform(0.003, 0.05)),
        wheel_mu_roll=float(rng.uniform(0.001, 0.025)),
        kp_scale=float(rng.uniform(0.75, 1.25)),
        kd_scale=float(rng.uniform(0.75, 1.25)),
        effort_scale=float(rng.uniform(0.85, 1.15)),
        link_mass_scale=float(rng.uniform(0.92, 1.08)),
        joint_damping_scale=float(rng.uniform(0.85, 1.15)),
        encoder_bias_max_rad=0.03,
        obs_noise_scale=1.5,
        physics_delay_steps=int(rng.integers(1, 5)),
        extra_control_delay=1 if rng.random() < 0.25 else 0,
        push_force_n=float(rng.uniform(225.0, 275.0)),
        push_dur_s=float(rng.uniform(0.09, 0.12)),
        push_start_s=float(rng.uniform(2.5, 5.5)),
        push_angle_rad=ang,
    )


def compile_model_with_payload_slot(scene_xml_path: str | Path) -> tuple[mujoco.MjModel, dict]:
    """Compile ``scene_xml_path`` with a mutable ``eval_payload`` child body on ``base``.

    Also snapshots nominal physics parameters (link masses, inertias, joint
    damping, geom friction) so any :class:`DRParams` can be applied or reset in
    milliseconds via ``mj_setConst`` without recompiling the MJCF.
    """
    spec = mujoco.MjSpec.from_file(str(scene_xml_path))
    base = spec.body("base")
    if base is None:
        raise RuntimeError(f"{scene_xml_path}: body 'base' not found")
    pb = base.add_body(name=PAYLOAD_BODY_NAME, pos=[0.0, 0.0, 0.10])
    pg = pb.add_geom(
        name=PAYLOAD_GEOM_NAME,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(PAYLOAD_HALF_SIZE),
        contype=0,
        conaffinity=0,
        rgba=[1.0, 0.42, 0.05, 0.92],
    )
    pg.mass = 1e-6
    model = spec.compile()

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    payload_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PAYLOAD_BODY_NAME)
    payload_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PAYLOAD_GEOM_NAME)

    wheel_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
        for gn in drv.FOOT_GEOM_NAMES
    ]
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    robot_bids = [
        b for b in range(1, model.nbody)
        if b != payload_bid
    ]
    robot_dofs = [
        d for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
        for d in [model.jnt_dofadr[j]]
    ]

    handles = {
        "base_id": base_id,
        "payload_bid": payload_bid,
        "payload_gid": payload_gid,
        "wheel_gids": wheel_gids,
        "floor_gid": floor_gid,
        "robot_bids": robot_bids,
        "robot_dofs": robot_dofs,
        "nom_body_mass": model.body_mass.copy(),
        "nom_body_inertia": model.body_inertia.copy(),
        "nom_dof_damping": model.dof_damping.copy(),
        "nom_geom_friction": model.geom_friction.copy(),
        "scratch_data": mujoco.MjData(model),
    }
    return model, handles


def apply_dr_to_model(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handles: dict,
    dr: DRParams,
) -> float:
    """Apply payload mass/offset, friction, and robot inertia/damping jitter to ``model``."""
    # 1. Link mass / inertia jitter on non-payload robot bodies
    for b in handles["robot_bids"]:
        model.body_mass[b] = handles["nom_body_mass"][b] * dr.link_mass_scale
        model.body_inertia[b] = handles["nom_body_inertia"][b] * dr.link_mass_scale

    # 2. Joint damping jitter on actuated DOFs
    for d in handles["robot_dofs"]:
        model.dof_damping[d] = handles["nom_dof_damping"][d] * dr.joint_damping_scale

    # 3. Payload mass & 3D COM offset on base child body
    pid = handles["payload_bid"]
    pgid = handles["payload_gid"]
    mass = max(float(dr.payload_kg), 1e-6)
    model.body_mass[pid] = mass
    model.body_pos[pid] = [float(dr.payload_dx), float(dr.payload_dy), float(dr.payload_dz)]
    # Box inertia of (2*sx, 2*sy, 2*sz) uniform crate
    sx, sy, sz = (2.0 * v for v in PAYLOAD_HALF_SIZE)
    model.body_inertia[pid] = [
        mass * (sy * sy + sz * sz) / 12.0,
        mass * (sx * sx + sz * sz) / 12.0,
        mass * (sx * sx + sy * sy) / 12.0,
    ]
    model.geom_rgba[pgid, 3] = 0.94 if dr.payload_kg > 1e-3 else 0.0

    # 4. Wheel & floor friction (wheels have priority=1 so wheel friction dominates)
    leg_keys = ["FL", "FR", "RL", "RR"]
    for i, g in enumerate(handles["wheel_gids"]):
        if g >= 0:
            mu_s = dr.wheel_mu_slide
            if dr.wheel_mu_per_leg and i < len(leg_keys):
                mu_s = float(dr.wheel_mu_per_leg.get(leg_keys[i], dr.wheel_mu_slide))
            model.geom_friction[g] = [mu_s, dr.wheel_mu_spin, dr.wheel_mu_roll]
    if handles["floor_gid"] >= 0:
        model.geom_friction[handles["floor_gid"]][0] = dr.wheel_mu_slide

    mujoco.mj_setConst(model, handles["scratch_data"])
    mujoco.mj_forward(model, data)
    return float(model.body_subtreemass[handles["base_id"]])


def apply_obs_noise_and_bias(
    ang_vel: np.ndarray,
    proj_grav: np.ndarray,
    joint_pos_rel: np.ndarray,
    jvel: np.ndarray,
    encoder_bias: np.ndarray,
    noise_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inject PS / deploy.yaml uniform sensor noise + leg encoder zero bias."""
    # Encoder bias affects legs (non-wheel joints); wheels already get zeroed
    jp = joint_pos_rel + encoder_bias
    for j in drv.WHEEL_COLUMN_IDX:
        jp[j] = 0.0

    if noise_scale <= 0.0:
        return ang_vel, proj_grav, jp, jvel

    # deploy.yaml noise is in RAW sensor units: mjlab's ObservationManager adds the noise to the
    # term's raw value BEFORE clip and scale (func -> noise -> clip -> scale). So:
    # base_ang_vel noise ±0.2 -> raw gyro noise ±0.2 rad/s (NOT ±0.2 / 0.25 = ±0.8)
    # projected_gravity noise ±0.05
    # joint_pos_rel noise ±0.01 rad
    # joint_vel_rel noise ±0.5 -> raw dq noise ±0.5 rad/s (NOT ±0.5 / 0.05 = ±10)
    # The old ±0.8 / ±10 values were 4x / 20x the trained noise and stalled policies that run
    # fine under their real training noise.
    av = ang_vel + rng.uniform(-0.2 * noise_scale, 0.2 * noise_scale, size=3).astype(np.float32)
    pg = proj_grav + rng.uniform(-0.05 * noise_scale, 0.05 * noise_scale, size=3).astype(np.float32)
    jp = jp + rng.uniform(-0.01 * noise_scale, 0.01 * noise_scale, size=drv.NUM_JOINTS).astype(np.float32)
    for j in drv.WHEEL_COLUMN_IDX:
        jp[j] = 0.0
    jv = jvel + rng.uniform(-0.5 * noise_scale, 0.5 * noise_scale, size=drv.NUM_JOINTS).astype(np.float32)
    return av, pg, jp, jv


def sample_encoder_bias(rng: np.random.Generator, max_rad: float) -> np.ndarray:
    """Sample per-leg-joint encoder calibration offset in [-max_rad, +max_rad]."""
    bias = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    if max_rad > 0.0:
        bias = rng.uniform(-max_rad, max_rad, size=drv.NUM_JOINTS).astype(np.float32)
        for j in drv.WHEEL_COLUMN_IDX:
            bias[j] = 0.0
    return bias


def build_scaled_actuator(bundle: PolicyBundle, dr: DRParams) -> tuple[ActuatorModel, np.ndarray, np.ndarray]:
    """Apply ``dr.kp_scale``, ``dr.kd_scale``, ``dr.effort_scale`` on top of ``bundle``."""
    kp = bundle.kp_base * float(dr.kp_scale)
    kd = bundle.kd_base * float(dr.kd_scale)
    eff = bundle.effort_base * float(dr.effort_scale)
    # Scale saturation_effort in deploy_cfg copy proportionally so DC droop scales consistently
    dcfg = copy.deepcopy(bundle.deploy_cfg) if bundle.deploy_cfg else {}
    act_block = dcfg.get("actuator")
    if isinstance(act_block, dict) and act_block.get("saturation_effort"):
        act_block["saturation_effort"] = [
            (float(s) * float(dr.effort_scale) if s is not None else None)
            for s in act_block["saturation_effort"]
        ]
    actuator = ActuatorModel(drv.POLICY_JOINT_NAMES, eff, dcfg, bundle.actuator_args)
    return actuator, kp, kd
