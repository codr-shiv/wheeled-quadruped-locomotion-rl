"""The deploy wrapper: ONE module, used by training (wrapper lanes, heading slots) and inside ``final.pt``.

CURRICULUM_PLAN 12.4, 7.1 (heading error in every segment), 7.2 (turn limit); IMPLEMENTATION_GUIDE WP4 step 4.

``final.pt`` = :class:`DeployWrapper` around the CG actor. Every call, per robot (batched, per-robot state):

1. **clamp** the newest command: ``vx`` to ``[vx_min, vx_max]`` (``vx_min = -min(cap, 2)``, ``vx_max`` = the frozen
   cap), ``|vy| <= 0.6``, ``|wz| <= 2.0``;
2. **governor** (D10: built, exported OFF): roll or pitch rate above 1.5 rad/s limits ``|vx|`` to
   ``V_ROLL - 0.4`` for 1 s, then the limit is released at 1.5 m/s^2;
3. **shaper**: ``vx`` moves toward the clamped target at 3 m/s^2 (accelerating) / 3 m/s^2 (braking);
4. **turn limit**: ``|wz| <= clip(a_lat / |vx|, 0.3, 2.0)`` with ``a_lat = 3.0`` (the shaped ``vx``);
5. **rewrites the command in EVERY history frame** (each frame holds the shaped command of its own step, kept in
   rings), so the actor sees the history it trained on;
6. **heading slots**: integrates the gyro (newest frame, unscaled) and the shaped yaw-rate command into a heading
   error ``e`` (anti-windup at ``|e| <= 0.5``) and writes ``+k e`` (left wheels) / ``-k e`` (right wheels),
   ``k = 2``, into the four wheel slots of ``joint_pos`` of every frame (ring of past ``e``);
7. **state reset** on a back-filled first observation (every history frame identical in gyro, gravity and joint
   velocity, as ``history_backfill_first_frame`` produces at episode start), per robot.

Training uses the same code: :class:`CommandShaper` (steps 1-4, state passed in and out) drives the wrapper
lanes of ``mdp/twofold_commands.py``; :func:`heading_error_update` is the integrator ``mdp/heading.py`` runs
every step on the noisy, biased gyro. No numbers are typed here: every default comes from ``curriculum_cfg.py``
(loaded by file so this module, and the exporter, need nothing else of the training stack).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn

# The 60-d frame (README section 1): command 3 | gyro 3 | gravity 3 | joint_pos 16 | joint_vel 16 | action 16 |
# pose command 3, term-major, oldest frame first.
FRAME_TERMS = (3, 3, 3, 16, 16, 16, 3)
FRAME_DIM = 60
WHEEL_SLOTS = (3, 7, 11, 15)              # wheel columns of joint_pos (FL, FR, RL, RR interleaved order)
WHEEL_SLOT_SIGN = (1.0, -1.0, 1.0, -1.0)  # +k e on the left wheels, -k e on the right (CP 7.1)
BIG = 1.0e3                               # "no governor limit" (any speed below it)

_CFG_PATH = (Path(__file__).resolve().parents[1] / "mjlab" / "tasks" / "velocity" / "config" / "dhav1w"
             / "curriculum_cfg.py")


def curriculum_cfg():
    """``curriculum_cfg.py`` (stdlib only), from ``sys.modules`` when the training stack has it loaded, else by
    file, so the exporter and the wrapper tests don't import the task package."""
    name = "xterra_loco.mjlab.tasks.velocity.config.dhav1w.curriculum_cfg"
    mod = sys.modules.get(name) or sys.modules.get("_xt_curriculum_cfg")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_xt_curriculum_cfg", _CFG_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_xt_curriculum_cfg"] = mod
        spec.loader.exec_module(mod)
    return mod


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def turn_limit(vx: torch.Tensor, a_lat: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """CP 7.2: |wz| <= clip(a_lat / |vx|, lo, hi)."""
    return torch.clamp(a_lat / vx.abs().clamp(min=1.0e-6), min=lo, max=hi)


def heading_error_update(yaw: torch.Tensor, ref: torch.Tensor, wz_gyro: torch.Tensor, wz_cmd: torch.Tensor,
                         dt: float, e_max: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One control step of the heading integrator (CP 7.1). ``yaw`` integrates the gyro, ``ref`` the commanded
    yaw rate; ``e = clamp(wrap(ref - yaw), +-e_max)`` and ``ref`` is pulled back to ``yaw + e`` (anti-windup).
    Returns ``(yaw, ref, e)``. The training term (``mdp/heading.py``) and ``final.pt`` both call this."""
    yaw = yaw + wz_gyro * dt
    ref = ref + wz_cmd * dt
    e = torch.clamp(wrap_to_pi(ref - yaw), min=-e_max, max=e_max)
    return yaw, yaw + e, e


class CommandShaper(nn.Module):
    """Clamp -> governor -> 3 m/s^2 shaper -> turn limit (CP 12.4 order). Stateless module: the per-robot state
    ``(vx, gov_hold, gov_lim)`` goes in and out of :meth:`step`, so training can run it for 4,096 robots with its
    own state tensors and ``final.pt`` keeps it in buffers. ``init_state`` gives the reset state."""

    def __init__(self, vx_max: float, vx_min: float, vy_max: float, wz_max: float, acc: float, brake: float,
                 wz_floor: float, dt: float, governor: bool, gov_rate: float, gov_speed: float, gov_hold_s: float,
                 gov_release: float) -> None:
        super().__init__()
        self.vx_max, self.vx_min = float(vx_max), float(vx_min)
        self.vy_max, self.wz_max = float(vy_max), float(wz_max)
        self.acc, self.brake = float(acc), float(brake)
        self.wz_floor, self.dt = float(min(wz_floor, wz_max)), float(dt)
        self.governor = bool(governor)
        self.gov_rate, self.gov_speed = float(gov_rate), float(gov_speed)
        self.gov_hold_s, self.gov_release = float(gov_hold_s), float(gov_release)
        self.big = BIG

    @torch.jit.ignore
    def init_state(self, n: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor,
                                                                                     torch.Tensor]:
        z = torch.zeros(n, device=device, dtype=dtype)
        return z, z.clone(), torch.full_like(z, BIG)

    @torch.jit.export
    def step(self, raw: torch.Tensor, vx_prev: torch.Tensor, gov_hold: torch.Tensor, gov_lim: torch.Tensor,
             rate_rp: torch.Tensor, a_lat: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``raw`` [B,3] stick command; ``rate_rp`` [B] max |roll rate|, |pitch rate| (rad/s, governor input);
        ``a_lat`` [B] lateral-acceleration budget of the turn limit. Returns ``(cmd [B,3], vx, gov_hold, gov_lim)``."""
        vx_t = torch.clamp(raw[:, 0], min=self.vx_min, max=self.vx_max)
        vy = torch.clamp(raw[:, 1], min=-self.vy_max, max=self.vy_max)
        wz_t = torch.clamp(raw[:, 2], min=-self.wz_max, max=self.wz_max)
        if self.governor:
            trig = rate_rp > self.gov_rate
            hold = torch.clamp(gov_hold - self.dt, min=0.0)
            gov_hold = torch.where(trig, torch.full_like(hold, self.gov_hold_s), hold)
            released = torch.clamp(gov_lim + self.gov_release * self.dt, max=self.big)
            gov_lim = torch.where(trig, torch.full_like(gov_lim, self.gov_speed),
                                  torch.where(gov_hold > 0.0, gov_lim, released))
            vx_t = torch.maximum(torch.minimum(vx_t, gov_lim), -gov_lim)
        rising = vx_t.abs() > vx_prev.abs()
        step = torch.where(rising, torch.full_like(vx_t, self.acc * self.dt), torch.full_like(vx_t, self.brake * self.dt))
        vx = vx_prev + torch.maximum(torch.minimum(vx_t - vx_prev, step), -step)
        lim = turn_limit(vx, a_lat, self.wz_floor, self.wz_max)
        wz = torch.maximum(torch.minimum(wz_t, lim), -lim)
        return torch.stack([vx, vy, wz], dim=1), vx, gov_hold, gov_lim


def shaper_kwargs(vx_max: float, governor: bool | None = None, **over) -> dict:
    """The :class:`CommandShaper` arguments of the deploy wrapper (CP 12.4) for a forward cap ``vx_max``."""
    C = curriculum_cfg()
    kw = dict(vx_max=float(vx_max), vx_min=-min(float(vx_max), C.REVERSE_MAX), vy_max=C.DEPLOY_VY_MAX,
              wz_max=C.DEPLOY_WZ_MAX, acc=C.DEPLOY_ACC, brake=C.DEPLOY_BRAKE, wz_floor=C.TURN_LIMIT_CLIP[0],
              dt=C.STEP_DT, governor=C.GOVERNOR if governor is None else bool(governor), gov_rate=C.GOVERNOR_RATE,
              gov_speed=C.V_ROLL - C.GOVERNOR_BELOW_VROLL, gov_hold_s=C.GOVERNOR_HOLD_S,
              gov_release=C.GOVERNOR_RELEASE_ACC)
    kw.update(over)
    return kw


class DeployWrapper(nn.Module):
    """``final.pt``: shaper + heading slots around ``actor`` ((B, 60 F) -> (B, 16)). See the module docstring.

    Hidden state (declared in ``deploy.yaml``): per robot the shaped forward command, the governor timer and
    limit, the integrated gyro yaw and heading reference, and rings of the last F shaped commands and heading
    errors. A robot's state resets when its input is a back-filled first observation."""

    def __init__(self, actor: nn.Module, frames: int, shaper: CommandShaper, a_lat: float, k_slot: float,
                 e_max: float, gyro_scale: float) -> None:
        super().__init__()
        F = int(frames)
        self.actor = actor
        self.shaper = shaper
        self.F = F
        self.a_lat = float(a_lat)
        self.k, self.e_max, self.dt = float(k_slot), float(e_max), float(shaper.dt)
        self.gyro_scale = float(gyro_scale)
        z1 = torch.zeros(1)
        self.register_buffer("vx", z1.clone())
        self.register_buffer("gov_hold", z1.clone())
        self.register_buffer("gov_lim", torch.full((1,), BIG))
        self.register_buffer("yaw", z1.clone())
        self.register_buffer("ref", z1.clone())
        self.register_buffer("vx_ring", torch.zeros(1, F))
        self.register_buffer("wz_ring", torch.zeros(1, F))
        self.register_buffer("e_ring", torch.zeros(1, F))
        self.register_buffer("vx_idx", torch.arange(0, 3 * F, 3, dtype=torch.long))
        self.register_buffer("vy_idx", torch.arange(1, 3 * F, 3, dtype=torch.long))
        self.register_buffer("wz_idx", torch.arange(2, 3 * F, 3, dtype=torch.long))
        idx = [9 * F + 16 * f + w for f in range(F) for w in WHEEL_SLOTS]
        self.register_buffer("slot_idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("slot_frame", torch.tensor([f for f in range(F) for _ in WHEEL_SLOTS], dtype=torch.long))
        self.register_buffer("slot_sign", torch.tensor([s for _ in range(F) for s in WHEEL_SLOT_SIGN]))

    def _backfilled(self, obs: torch.Tensor) -> torch.Tensor:
        B, F = obs.size(0), self.F
        av = obs[:, 3 * F:6 * F].reshape(B, F, 3)
        gv = obs[:, 6 * F:9 * F].reshape(B, F, 3)
        jv = obs[:, 25 * F:41 * F].reshape(B, F, 16)
        return ((av == av[:, :1]).all(dim=2).all(dim=1)
                & (gv == gv[:, :1]).all(dim=2).all(dim=1)
                & (jv == jv[:, :1]).all(dim=2).all(dim=1))

    def _resize(self, B: int, obs: torch.Tensor) -> None:
        z = torch.zeros(B, dtype=obs.dtype, device=obs.device)
        self.vx, self.gov_hold, self.yaw, self.ref = z.clone(), z.clone(), z.clone(), z.clone()
        self.gov_lim = torch.full_like(z, self.shaper.big)
        self.vx_ring = torch.zeros(B, self.F, dtype=obs.dtype, device=obs.device)
        self.wz_ring = torch.zeros(B, self.F, dtype=obs.dtype, device=obs.device)
        self.e_ring = torch.zeros(B, self.F, dtype=obs.dtype, device=obs.device)

    @torch.jit.export
    def shape(self, obs: torch.Tensor) -> torch.Tensor:
        """The observation the actor gets: commands shaped in every frame, heading error in the wheel slots."""
        B, F = obs.size(0), self.F
        same = self._backfilled(obs)
        if self.vx.size(0) != B:
            self._resize(B, obs)
            same = torch.ones(B, dtype=torch.bool, device=obs.device)
        zero = torch.zeros_like(self.vx)
        vx_prev = torch.where(same, zero, self.vx)
        hold = torch.where(same, zero, self.gov_hold)
        glim = torch.where(same, torch.full_like(zero, self.shaper.big), self.gov_lim)
        raw = obs[:, 3 * F - 3:3 * F]
        gyro = obs[:, 6 * F - 3:6 * F] / self.gyro_scale
        rate_rp = torch.maximum(gyro[:, 0].abs(), gyro[:, 1].abs())
        cmd, vx, hold, glim = self.shaper.step(raw, vx_prev, hold, glim, rate_rp, torch.full_like(zero, self.a_lat))
        self.vx, self.gov_hold, self.gov_lim = vx, hold, glim
        wz = cmd[:, 2]
        self.vx_ring = torch.where(same.unsqueeze(1), vx.unsqueeze(1).expand(B, F),
                                   torch.cat([self.vx_ring[:, 1:], vx.unsqueeze(1)], dim=1))
        self.wz_ring = torch.where(same.unsqueeze(1), wz.unsqueeze(1).expand(B, F),
                                   torch.cat([self.wz_ring[:, 1:], wz.unsqueeze(1)], dim=1))
        yaw0 = torch.where(same, zero, self.yaw)
        ref0 = torch.where(same, zero, self.ref)
        yaw, ref, e = heading_error_update(yaw0, ref0, gyro[:, 2], wz, self.dt, self.e_max)
        yaw = torch.where(same, zero, yaw)
        ref = torch.where(same, zero, ref)
        e = torch.where(same, zero, e)
        self.yaw, self.ref = yaw, ref
        self.e_ring = torch.where(same.unsqueeze(1), e.unsqueeze(1).expand(B, F),
                                  torch.cat([self.e_ring[:, 1:], e.unsqueeze(1)], dim=1))
        out = obs.clone()
        out[:, self.vx_idx] = self.vx_ring
        out[:, self.vy_idx] = torch.clamp(obs[:, self.vy_idx], min=-self.shaper.vy_max, max=self.shaper.vy_max)
        out[:, self.wz_idx] = self.wz_ring
        out[:, self.slot_idx] = self.slot_sign * self.k * self.e_ring[:, self.slot_frame]
        return out

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.shape(obs))

    @torch.jit.export
    def reset(self) -> None:
        """Forget every robot's state (the next call re-initialises from a back-filled observation)."""
        self.vx = torch.zeros_like(self.vx[:0])
        self.gov_hold = torch.zeros_like(self.gov_hold[:0])
        self.gov_lim = torch.zeros_like(self.gov_lim[:0])
        self.yaw = torch.zeros_like(self.yaw[:0])
        self.ref = torch.zeros_like(self.ref[:0])
        self.vx_ring = torch.zeros_like(self.vx_ring[:0])
        self.wz_ring = torch.zeros_like(self.wz_ring[:0])
        self.e_ring = torch.zeros_like(self.e_ring[:0])

    @torch.jit.export
    def limits(self) -> List[float]:
        """[vx_min, vx_max, vy_max, wz_max, acc, brake, a_lat, wz_floor, governor(0/1)]."""
        s = self.shaper
        return [s.vx_min, s.vx_max, s.vy_max, s.wz_max, s.acc, s.brake, self.a_lat, s.wz_floor,
                1.0 if s.governor else 0.0]


def build_deploy_wrapper(actor: nn.Module, vx_max: float, frames: int | None = None, gyro_scale: float = 0.25,
                         governor: bool | None = None, **over) -> DeployWrapper:
    """The exported wrapper with the CP 12.4 limits; ``vx_max`` = the frozen forward cap. ``gyro_scale`` is the
    actor ``base_ang_vel`` observation scale (the exporter reads it from deploy.yaml)."""
    C = curriculum_cfg()
    shaper = CommandShaper(**shaper_kwargs(vx_max, governor=governor, **over))
    return DeployWrapper(actor, int(frames or C.ACTOR_HISTORY_LEN), shaper, a_lat=C.TURN_LAT_ACC,
                         k_slot=C.HEADING_SLOT_K, e_max=C.HEADING_SLOT_EMAX, gyro_scale=gyro_scale)
