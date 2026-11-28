"""Automatic Domain Randomization, Akkaya et al. 2019 (arXiv 1910.07113, "Solving Rubik's Cube with a Robot Hand"),
section 5 and Algorithm 1, on mjlab's vectorised envs.

Paper -> here:
* Each randomised parameter lambda_i ~ U(phi_i^L, phi_i^H) (boundaries inclusive); the policy model starts at
  phi^L = phi^H = lambda_calib (a point at the calibrated / nominal value).
* Boundary sampling: with probability p_b (Table 15: 0.5) a dimension i is drawn uniformly and, with x ~ U(0, 1),
  pinned to phi_i^L (x < 0.5) or phi_i^H; the other dimensions are sampled from P_phi. The episode's performance p
  goes to buffer D_i^L or D_i^H. Here a "worker iteration" is one robot episode: at every reset a robot becomes a
  boundary evaluator with probability p_b. Its data is also used for PPO, as the paper does for the policy
  ("we also use this data to train the policy", section 5.3).
* When len(D_i) >= m (Table 15: 240): p_bar = mean(D_i), clear D_i; p_bar >= t_H widens that boundary by Delta,
  p_bar <= t_L narrows it by Delta, else no change. Algorithm 1 is applied to phi^L and phi^H separately; widening
  moves phi^L down and phi^H up. Two clips are ours: a boundary never crosses the nominal value (the range always
  contains the calibrated plant) and never passes a per-dimension physical limit.
* ADR entropy (section 5.2): H = (1/d) sum_i log(phi_i^H - phi_i^L) nats per dimension (logged over the dimensions
  with a non-zero width).

Performance p of one episode (our analogue of the paper's successes per episode): 1 if the episode did not end in
a fall / self-collision termination and its mean x / y / yaw tracking kernels reach the calibrated minima, else 0.
So t_H / t_L are bounds on the success RATE over the m episodes in a buffer.

State lives in ``env._xt_speed_adr`` (a plain dict), so ``XTerraOnPolicyRunner`` saves it in the checkpoint's
``xt_curriculum`` and ``--resume`` restores it. Per-env boundary assignments are not persisted: after a resume the
in-flight episodes are simply not scored.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

STATE_ATTR = "_xt_speed_adr"


# --------------------------------------------------------------------------- #
# Pure ADR core (no env, no tensors): unit-tested in tests/test_xt_curve.py.
# --------------------------------------------------------------------------- #
def new_state(dims: dict[str, dict]) -> dict:
    """dims[name] = {"nominal", "lim_lo", "lim_hi", "delta"}; ranges start as the point {nominal}."""
    st = {"dims": {}, "updates": 0}
    for name, d in dims.items():
        assert d["lim_lo"] <= d["nominal"] <= d["lim_hi"], name
        st["dims"][name] = {
            "nominal": float(d["nominal"]), "lim_lo": float(d["lim_lo"]), "lim_hi": float(d["lim_hi"]),
            "delta": float(d["delta"]), "lo": float(d["nominal"]), "hi": float(d["nominal"]),
            "buf_lo": [], "buf_hi": [], "last_lo": float("nan"), "last_hi": float("nan"),
            "moves_lo": 0, "moves_hi": 0, "fixed": bool(d.get("fixed", False)),
        }
        if d.get("fixed"):   # a range carried over from an earlier stage: sampled, never moved by ADR
            st["dims"][name]["lo"] = float(d.get("init_lo", d["nominal"]))
            st["dims"][name]["hi"] = float(d.get("init_hi", d["nominal"]))
    return st


def movable_sides(st: dict) -> list[tuple[str, str]]:
    """(dim, side) pairs that can ever move (a side whose limit equals the nominal is pinned, e.g. alpha's lower
    side at 0). Boundary sampling draws only from these."""
    out = []
    for name, d in st["dims"].items():
        if d.get("fixed"):
            continue
        if d["lim_lo"] < d["nominal"]:
            out.append((name, "lo"))
        if d["lim_hi"] > d["nominal"]:
            out.append((name, "hi"))
    return out


def record(st: dict, name: str, side: str, perf: list[float], m: int, t_lo: float, t_hi: float) -> list[str]:
    """Algorithm 1's buffer step for one (dimension, side). Returns the decisions taken ("widen" / "narrow" /
    "hold"), one per full buffer."""
    d = st["dims"][name]
    buf = d["buf_" + side]
    events = []
    for p in perf:
        buf.append([float(x) for x in p] if isinstance(p, (tuple, list)) else float(p))
        if len(buf) >= m:
            if isinstance(buf[0], list):   # relative mode: (success, reference rate) pairs
                p_bar = sum(x[0] for x in buf) / max(sum(x[1] for x in buf), 1e-9)
            else:
                p_bar = sum(buf) / len(buf)
            buf.clear()
            d["last_" + side] = p_bar
            st["updates"] += 1
            step = d["delta"]
            if p_bar >= t_hi:
                if side == "hi":
                    d["hi"] = min(d["hi"] + step, d["lim_hi"])
                else:
                    d["lo"] = max(d["lo"] - step, d["lim_lo"])
                d["moves_" + side] += 1
                events.append("widen")
            elif p_bar <= t_lo:
                if side == "hi":
                    d["hi"] = max(d["hi"] - step, d["nominal"])
                else:
                    d["lo"] = min(d["lo"] + step, d["nominal"])
                d["moves_" + side] -= 1
                events.append("narrow")
            else:
                events.append("hold")
            # float hygiene: keep boundaries on the Delta grid around the nominal
            for s in ("lo", "hi"):
                k = round((d[s] - d["nominal"]) / step)
                d[s] = min(max(d["nominal"] + k * step, d["lim_lo"]), d["lim_hi"])
    return events


def entropy(st: dict) -> float:
    w = [d["hi"] - d["lo"] for d in st["dims"].values() if d["hi"] - d["lo"] > 0 and not d.get("fixed")]
    return sum(math.log(x) for x in w) / len(w) if w else float("nan")


# --------------------------------------------------------------------------- #
# Dimension appliers: write a sampled value (one per env) into the simulation.
# --------------------------------------------------------------------------- #
def _apply_xt_alpha(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, values: torch.Tensor) -> None:
    from xterra_loco.mjlab.assets.dhav1w.xt_curve_actuator import XtCurveDcMotorActuator

    acts = [a for a in env.scene["robot"]._actuators if isinstance(a, XtCurveDcMotorActuator)]
    if not acts:
        raise RuntimeError("ADR dimension xt_alpha needs XtCurveDcMotorActuator leg actuators")
    for a in acts:
        a.set_alpha(env_ids, values)
    env._xt_adr_alpha_env[env_ids] = values  # per-env copy for the soft-torque-limit reward and logging


def _leg_acts(env):
    from xterra_loco.mjlab.assets.dhav1w.xt_curve_actuator import XtCurveDcMotorActuator

    return [a for a in env.scene["robot"]._actuators if isinstance(a, XtCurveDcMotorActuator)]


def _col(v):
    return v.reshape(-1, 1)


def _apply_kp(env, env_ids, v):
    """Leg PD stiffness x scale around the UNCHANGED nominal (in place: fused views)."""
    for a in _leg_acts(env):
        a.stiffness[env_ids] = a.default_stiffness[env_ids] * _col(v)


def _apply_kd(env, env_ids, v):
    for a in _leg_acts(env):
        a.damping[env_ids] = a.default_damping[env_ids] * _col(v)


def _apply_effort(env, env_ids, v):
    """Effort limit x scale on every robot actuator (legs: also scales the official curve; wheels)."""
    for a in env.scene["robot"]._actuators:
        if getattr(a, "force_limit", None) is not None and getattr(a, "default_force_limit", None) is not None:
            a.force_limit[env_ids] = a.default_force_limit[env_ids] * _col(v)
    _per_env(env, "_xt_adr_effort_env", 1.0)[env_ids] = v


def _apply_motor_noise(env, env_ids, v):
    for a in _leg_acts(env):
        a.xt_noise[env_ids] = _col(v)


def _robot_links(env):
    cache = getattr(env, "_xt_adr_links", None)
    if cache is None:
        robot = env.scene["robot"]
        names = robot.body_names
        local = [i for i, n in enumerate(names) if n != "base" and not n.startswith("eval_payload")]
        cache = robot.indexing.body_ids[torch.tensor(local, device=robot.indexing.body_ids.device)].to(env.device)
        env._xt_adr_links = cache
    return cache


def _apply_link_mass(env, env_ids, v):
    """Leg-link mass AND inertia x scale (uniform density change; the base keeps the payload event's values)."""
    b = _robot_links(env)
    m = env.sim.model
    ei = env_ids.reshape(-1, 1)
    m.body_mass[ei, b] = env.sim.get_default_field("body_mass")[b].unsqueeze(0) * _col(v)
    m.body_inertia[ei, b] = env.sim.get_default_field("body_inertia")[b].unsqueeze(0) * v.reshape(-1, 1, 1)


def _apply_joint_damping(env, env_ids, v):
    robot = env.scene["robot"]
    dofs = robot.indexing.joint_v_adr.to(env.device)
    m = env.sim.model
    m.dof_damping[env_ids.reshape(-1, 1), dofs] = env.sim.get_default_field("dof_damping")[dofs].unsqueeze(0) * _col(v)


def _wheel_geoms(env):
    cache = getattr(env, "_xt_adr_wheel_geoms", None)
    if cache is None:
        robot = env.scene["robot"]
        local, _ = robot.find_geoms("^[FR][LR]_wheel_collision$")
        cache = robot.indexing.geom_ids[torch.tensor(local, device=robot.indexing.geom_ids.device)].to(env.device)
        env._xt_adr_wheel_geoms = cache
    return cache


def _apply_wheel_friction_axis(axis):
    def f(env, env_ids, v):
        g = _wheel_geoms(env)
        env.sim.model.geom_friction[env_ids.reshape(-1, 1), g, axis] = _col(v).expand(-1, len(g))
    return f


def _apply_obs_noise(env, env_ids, v):
    _per_env(env, "_xt_adr_obsnoise_env", 1.0)[env_ids] = v


def _per_env(env, attr, fill):
    t = getattr(env, attr, None)
    if t is None or t.shape[0] != env.num_envs:
        t = torch.full((env.num_envs,), float(fill), device=env.device)
        setattr(env, attr, t)
    return t


APPLIERS: dict[str, Callable] = {
    "xt_alpha": _apply_xt_alpha,
    "kp_scale": _apply_kp,
    "kd_scale": _apply_kd,
    "effort_scale": _apply_effort,
    "motor_noise": _apply_motor_noise,
    "link_mass_scale": _apply_link_mass,
    "joint_damping_scale": _apply_joint_damping,
    "wheel_mu_spin": _apply_wheel_friction_axis(1),
    "wheel_mu_roll": _apply_wheel_friction_axis(2),
    "obs_noise_scale": _apply_obs_noise,
}


def _force_applier(name):
    def f(env, env_ids, v):
        from xterra_loco.mjlab.tasks.velocity.mdp.forces import per_env
        per_env(env, name)[env_ids] = v
    return f


for _n in ("push_offset", "push_vertical", "kick_force", "pull_force"):
    APPLIERS[_n] = _force_applier(_n)


def _apply_obs_delay(env, env_ids, v):
    t = getattr(env, "_xt_adr_obs_delay", None)
    if t is None or t.shape[0] != env.num_envs:
        t = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._xt_adr_obs_delay = t
    t[env_ids] = torch.round(v).long().clamp(min=0)


APPLIERS["obs_delay_ticks"] = _apply_obs_delay
OBS_DELAY_MAX = 2   # ticks (x 20 ms = 40 ms)


def obs_delayed(func, name: str):
    """Wrap an actor sensor term: the policy sees its value from k control ticks ago, k = ``env._xt_adr_obs_delay``
    per robot (section 12 stage 5, sensor-to-actuation latency). History frames are built from the delayed values,
    exactly as on hardware. The ring buffer advances once per env step (repeat calls in the same step overwrite
    the newest slot) and is refilled with the current value at an episode start."""
    attr = f"_xt_obsdelay_buf_{name}"

    def wrapped(env, **kw):
        cur = func(env, **kw)
        kd = getattr(env, "_xt_adr_obs_delay", None)
        buf = getattr(env, attr, None)
        if buf is None or buf.shape[0] != cur.shape[0]:
            buf = cur.unsqueeze(1).repeat(1, OBS_DELAY_MAX + 1, *([1] * (cur.dim() - 1))).clone()
            setattr(env, attr, buf); setattr(env, attr + "_step", -1)
        step = int(env.common_step_counter)
        if getattr(env, attr + "_step") != step:
            buf[:] = torch.roll(buf, 1, dims=1)
            setattr(env, attr + "_step", step)
        buf[:, 0] = cur
        fresh = env.episode_length_buf <= 0
        if fresh.any():
            buf[fresh] = cur[fresh].unsqueeze(1)
        if kd is None:
            return cur
        idx = kd.clamp(max=OBS_DELAY_MAX).view(-1, *([1] * cur.dim()))
        idx = idx.expand(-1, 1, *cur.shape[1:])
        return torch.gather(buf, 1, idx).squeeze(1)
    wrapped.__name__ = f"obs_delayed_{getattr(func, '__name__', name)}"
    return wrapped


def obs_noise_scaled(func, n_min: float, n_max: float):
    """Wrap an actor observation term: add (s - 1) x U(n_min, n_max) per robot, s = ``env._xt_adr_obsnoise_env``
    (the ADR obs-noise scale), on top of the manager's own U(n_min, n_max). s = 1 adds nothing."""
    def wrapped(env, **kw):
        out = func(env, **kw)
        s = getattr(env, "_xt_adr_obsnoise_env", None)
        if s is None:
            return out
        k = (s - 1.0).reshape(-1, *([1] * (out.dim() - 1)))
        return out + k * (torch.rand_like(out) * (n_max - n_min) + n_min)
    wrapped.__name__ = f"obs_noise_scaled_{getattr(func, '__name__', 'term')}"
    return wrapped


# --------------------------------------------------------------------------- #
# Env side.
# --------------------------------------------------------------------------- #
def reconcile(st: dict, dims: dict) -> None:
    """Make a (restored) state follow the cfg: limits / nominal / delta come from the cfg, boundaries are clipped
    into the new limits and always contain the nominal, buffers of a changed dimension restart, new dims are added,
    dropped dims removed. A resume with an unchanged cfg is a no-op."""
    for name, d in dims.items():
        if name not in st["dims"]:
            st["dims"][name] = new_state({name: d})["dims"][name]
            continue
        cur = st["dims"][name]
        if d.get("fixed") or cur.get("fixed"):
            st["dims"][name] = new_state({name: d})["dims"][name]
            continue
        changed = any(float(d[k]) != cur[k] for k in ("nominal", "lim_lo", "lim_hi", "delta"))
        for k in ("nominal", "lim_lo", "lim_hi", "delta"):
            cur[k] = float(d[k])
        cur["lo"] = min(max(cur["lo"], cur["lim_lo"]), cur["nominal"])
        cur["hi"] = max(min(cur["hi"], cur["lim_hi"]), cur["nominal"])
        if changed:
            cur["buf_lo"], cur["buf_hi"] = [], []
    for name in [n for n in st["dims"] if n not in dims]:
        del st["dims"][name]


def _env_state(env, dims: dict) -> dict:
    st = getattr(env, STATE_ATTR, None)
    if st is None:
        st = new_state(dims)
        setattr(env, STATE_ATTR, st)
    if getattr(env, "_xt_adr_reconciled", None) is not st:   # once per (restored) state object
        reconcile(st, dims)
        env._xt_adr_reconciled = st
    if getattr(env, "_xt_adr_bnd_side", None) is None or env._xt_adr_bnd_side.shape[0] != env.num_envs:
        n = env.num_envs
        env._xt_adr_bnd_dim = torch.full((n,), -1, dtype=torch.long, device=env.device)
        env._xt_adr_bnd_side = torch.zeros(n, dtype=torch.long, device=env.device)  # 0 = lo, 1 = hi
        env._xt_adr_alpha_env = torch.zeros(n, device=env.device)
        env._xt_adr_ref = torch.zeros(n, dtype=torch.bool, device=env.device)
        env._xt_adr_level = torch.zeros(n, dtype=torch.long, device=env.device)
    return st


def _terrain_level(env, env_ids):
    t = getattr(env.scene, "terrain", None)
    lv = getattr(t, "terrain_levels", None) if t is not None else None
    return lv[env_ids].long() if lv is not None else torch.zeros(len(env_ids), dtype=torch.long, device=env.device)


def episode_success(env, env_ids: torch.Tensor, fail_terms: tuple[str, ...], track_min: dict | None,
                    min_len_s: float) -> torch.Tensor:
    """1.0 / 0.0 per resetting env (see module doc). ``track_min`` = {"x": , "y": , "z": } minimum mean tracking
    kernels over the episode (None = falls only)."""
    tm = env.termination_manager
    fail = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    for t in fail_terms:
        fail |= tm.get_term(t)[env_ids]
    ok = ~fail
    if track_min:
        L = env.episode_length_buf[env_ids].float().clamp_min(1.0) * env.step_dt
        rm = env.reward_manager
        k = {}
        acc = getattr(env, "_xt_trk_x_unscaled", None)
        if "x" in track_min and acc is not None:
            k["x"] = acc[env_ids] / L
        for ax, term in (("y", "track_lin_vel_y_exp"), ("z", "track_ang_vel_z_exp")):
            if ax in track_min:
                k[ax] = rm._episode_sums[term][env_ids] / (L * rm.get_term_cfg(term).weight)
        for ax, v in k.items():
            ok &= v >= track_min[ax]
    long_enough = env.episode_length_buf[env_ids].float() * env.step_dt >= min_len_s
    return torch.where(long_enough | fail, ok.float(), torch.full_like(ok, float("nan"), dtype=torch.float))


REF_DECAY = 0.99      # per-level reference success: exponentially weighted over ~100 reference episodes
REF_MIN_N = 20.0      # a level's reference needs this many (weighted) episodes before boundary episodes count


def adr_curriculum(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, dims: dict, m: int = 240,
                   t_lo: float = 0.5, t_hi: float = 0.9, fail_terms: tuple[str, ...] = ("fell_over", "self_collision"),
                   track_min: dict | None = None, min_len_s: float = 2.0,
                   relative: bool = False) -> dict[str, torch.Tensor]:
    """Curriculum term: score the boundary-sampled episodes that are ending and run Algorithm 1's update.
    Runs at the start of ``_reset_idx`` (before termination / episode buffers are cleared).

    ``relative=True`` (section 12, fix 1 in handover/AUTONOMOUS_RUN_REPORT.md): the terrain curriculum is a second,
    independent source of difficulty, so an absolute success rate falls as robots climb terrain rows even when the
    randomisation is harmless. Each boundary episode is then scored against the success rate of REFERENCE robots
    (all dimensions at nominal, ``adr_sample(p_ref=...)``) on the same terrain level, and the buffer mean is
    p_bar = sum(success) / sum(reference rate), compared with t_hi / t_lo (e.g. 0.95 / 0.80)."""
    st = _env_state(env, dims)
    names = list(st["dims"])
    if len(env_ids) > 0 and env.common_step_counter > 0:
        bdim = env._xt_adr_bnd_dim[env_ids]
        sel = bdim >= 0
        if relative:
            ref = st.setdefault("ref", {})   # level -> [weighted successes, weighted episodes]
            rsel = env._xt_adr_ref[env_ids]
            if rsel.any():
                rids = env_ids[rsel]
                rp = episode_success(env, rids, fail_terms, track_min, min_len_s)
                for p, lv in zip(rp.tolist(), env._xt_adr_level[rids].tolist()):
                    if p == p:
                        c = ref.setdefault(str(lv), [0.0, 0.0])
                        c[0] = c[0] * REF_DECAY + p
                        c[1] = c[1] * REF_DECAY + 1.0
            env._xt_adr_ref[env_ids] = False
        if sel.any():
            ids = env_ids[sel]
            perf = episode_success(env, ids, fail_terms, track_min, min_len_s)
            dims_sel, sides_sel = bdim[sel].tolist(), env._xt_adr_bnd_side[ids].tolist()
            levels = env._xt_adr_level[ids].tolist()
            groups: dict[tuple[str, str], list] = {}
            for p, di, si, lv in zip(perf.tolist(), dims_sel, sides_sel, levels):
                if p != p:  # skip nan (too short to judge)
                    continue
                if relative:
                    c = st.get("ref", {}).get(str(lv))
                    if c is None or c[1] < REF_MIN_N:
                        continue
                    p = (p, c[0] / c[1])
                groups.setdefault((names[di], "hi" if si else "lo"), []).append(p)
            for (name, side), ps in groups.items():
                for ev in record(st, name, side, ps, m, t_lo, t_hi):
                    st.setdefault("log", []).append((int(env.common_step_counter), name, side, ev))
                    st["log"] = st["log"][-200:]
            env._xt_adr_bnd_dim[env_ids] = -1
    out = {"entropy": torch.tensor(entropy(st)), "updates": torch.tensor(float(st["updates"]))}
    if relative and st.get("ref"):
        tot = [sum(c[0] for c in st["ref"].values()), sum(c[1] for c in st["ref"].values())]
        out["ref_success"] = torch.tensor(tot[0] / max(tot[1], 1e-9))
    for name, d in st["dims"].items():
        out[f"{name}_lo"] = torch.tensor(d["lo"])
        out[f"{name}_hi"] = torch.tensor(d["hi"])
        out[f"{name}_perf_lo"] = torch.tensor(d["last_lo"])
        out[f"{name}_perf_hi"] = torch.tensor(d["last_hi"])
        out[f"{name}_fill_hi"] = torch.tensor(float(len(d["buf_hi"])))
    return out


class adr_sample:
    """Reset event: draw every ADR dimension for the resetting robots (U(phi^L, phi^H)); with probability p_b pin
    one movable (dimension, side) to its boundary (Algorithm 1). ``collapse_at_limit``: dimensions listed there are
    sampled AT phi^H once phi^H reaches its limit (stage 1: once alpha_max = 1 every robot drives the official
    curve; if performance then drops, ADR narrows phi^H and sampling widens again)."""

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        self._dims = cfg.params["dims"]
        self._gen = torch.Generator(device=env.device)
        self._gen.manual_seed(random.randrange(2**31))

    def __call__(self, env, env_ids, dims: dict, p_b: float = 0.5, collapse_at_limit: tuple[str, ...] = (),
                 p_ref: float = 0.0, ref_all_nominal: bool = False):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        st = _env_state(env, dims)
        names = list(st["dims"])
        n = len(env_ids)
        if n == 0:
            return
        sides = movable_sides(st)
        is_b = torch.rand(n, device=env.device, generator=self._gen) < p_b if sides else torch.zeros(
            n, dtype=torch.bool, device=env.device)
        pick = torch.randint(0, max(len(sides), 1), (n,), device=env.device, generator=self._gen)
        bdim = torch.full((n,), -1, dtype=torch.long, device=env.device)
        bside = torch.zeros(n, dtype=torch.long, device=env.device)
        for k, (name, side) in enumerate(sides):
            sel = is_b & (pick == k)
            bdim[sel] = names.index(name)
            bside[sel] = 1 if side == "hi" else 0
        env._xt_adr_bnd_dim[env_ids] = bdim
        env._xt_adr_bnd_side[env_ids] = bside
        # reference robots (relative mode): every dimension at nominal; never also a boundary robot
        is_ref = (~is_b) & (torch.rand(n, device=env.device, generator=self._gen) < p_ref)
        env._xt_adr_ref[env_ids] = is_ref
        env._xt_adr_level[env_ids] = _terrain_level(env, env_ids)
        for i, name in enumerate(names):
            d = st["dims"][name]
            lo, hi = d["lo"], d["hi"]
            if name in collapse_at_limit and hi >= d["lim_hi"]:
                v = torch.full((n,), hi, device=env.device)
            else:
                v = lo + (hi - lo) * torch.rand(n, device=env.device, generator=self._gen)
            on = bdim == i
            v = torch.where(on & (bside == 1), torch.full_like(v, hi), v)
            v = torch.where(on & (bside == 0), torch.full_like(v, lo), v)
            if ref_all_nominal or not d.get("fixed"):   # reference robots at nominal (fix 6: also carried-over dims)
                v = torch.where(is_ref, torch.full_like(v, d["nominal"]), v)
            APPLIERS[name](env, env_ids, v)


class adr_sample_dr(adr_sample):
    """``adr_sample`` for stage 2 (motor / body DR): declares the per-world model fields its appliers write, so
    mjlab expands them per env, and asks for ``set_const`` after it fires (link mass / inertia changed)."""

    from mjlab.managers.event_manager import RecomputeLevel as _RL

    model_fields = ("dof_damping", "body_mass", "body_inertia", "geom_friction", "body_subtreemass",
                    "dof_invweight0", "body_invweight0", "tendon_length0", "tendon_invweight0", "actuator_acc0")
    recompute = _RL.set_const
