"""Section 12, stage 3: external forces in any direction, at any point, wheels included.

One step-mode event owns every external wrench on the robot (base + 12 leg bodies), so the channels cannot
overwrite each other's ``xfrc_applied``. Channels (per robot, independent timers):

* ``push``: run B's base push, unchanged at the nominal: 50-300 N for 0.08-0.12 s every 4-8 s, 70 % lateral
  (``deploy_terms.lateral_push_impulse``), PLUS two ADR dimensions read per robot:
    - ``push_offset`` in [0, 1]: the force acts at a point drawn uniformly in the trunk box scaled by this fraction
      (torque r x F, so roll / pitch / yaw kicks appear); 0 = at the CoM (run B);
    - ``push_vertical`` in [0, 0.7]: sine of the push elevation, drawn in [-v, v] (up or down); 0 = horizontal.
* ``kick``: a random thigh / calf / wheel body gets a force with a uniformly random 3-D direction and magnitude
  U(0, ``kick_force``) N for 0.05-0.2 s every 3-6 s (``kick_force`` is an ADR dimension, nominal 0 = off).
  Applied at the body CoM (for a wheel, the axle line).
* ``pull``: a sustained horizontal base force U(0, ``pull_force``) N in a random direction for 1-3 s every
  6-12 s (ADR dimension, nominal 0 = off).

ADR writes the per-robot values into ``env._xt_force_<name>`` (``adr.APPLIERS``); with every value at its nominal
this event reproduces run B's base push distribution.

``schedule="single"`` (E2E stage S4, the default there): ONE disturbance timer per robot at the validated push
cadence (every 4-8 s after the previous disturbance ended). Each event is one of push / kick / pull with weights
``channel_weights`` among the channels enabled for that robot (kick / pull only when their ADR force > 0). The
earlier stage 3 ran the three channels on independent timers (~3x the disturbance density) and the policy became
defensive (turn yaw 0.24 -> 0.38, obstacle speed -16 %); the single schedule keeps the density of run B's pushes
while the location and direction can be anything. ``schedule="independent"`` is the old behaviour.
"""

from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

TRUNK_HALF = (0.1781, 0.10, 0.057)   # dhav1w.xml trunk_collision box half-sizes (m)
LEG_BODY_EXPR = (r"[FR][LR]_thigh_link", r"[FR][LR]_calf_link", r"[FR][LR]_wheel")
FORCE_DIMS = ("push_offset", "push_vertical", "kick_force", "pull_force")


def _quat_rotate(q, v):
    """Rotate v (n, 3) by quaternion q (n, 4) in (w, x, y, z)."""
    w, xyz = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def per_env(env, name: str) -> torch.Tensor:
    attr = f"_xt_force_{name}"
    t = getattr(env, attr, None)
    if t is None or t.shape[0] != env.num_envs:
        t = torch.zeros(env.num_envs, device=env.device)
        setattr(env, attr, t)
    return t


class omni_forces:
    def __init__(self, cfg, env):
        p = cfg.params
        self._asset = env.scene["robot"]
        base_ids, _ = self._asset.find_bodies(("base",))
        leg_ids, _ = self._asset.find_bodies(LEG_BODY_EXPR)
        self._bodies = list(base_ids) + list(leg_ids)          # local body ids; slot 0 = base
        self._nleg = len(leg_ids)
        self._dev = env.device
        self._dt = env.step_dt
        n = env.num_envs
        z = lambda: torch.zeros(n, device=self._dev)  # noqa: E731
        self._F = torch.zeros(n, len(self._bodies), 3, device=self._dev)
        self._T = torch.zeros(n, len(self._bodies), 3, device=self._dev)
        # per channel: remaining active time, wait until next, active flag
        self._ch = {}
        defaults = {"push": (4.0, 8.0), "kick": (3.0, 6.0), "pull": (6.0, 12.0)}   # = the __call__ defaults
        for c in ("push", "kick", "pull"):
            cd = p.get(c + "_cooldown_s", defaults[c])
            self._ch[c] = {"remain": z(), "wait": self._u(cd, n), "on": torch.zeros(n, dtype=torch.bool, device=self._dev)}
        self._single = p.get("schedule", "independent") == "single"
        if self._single:   # one master timer at the push cadence; per-channel timers unused
            self._master_wait = self._u(p.get("push_cooldown_s", defaults["push"]), n)
        self._push_f = torch.zeros(n, 3, device=self._dev); self._push_t = torch.zeros(n, 3, device=self._dev)
        self._kick_f = torch.zeros(n, 3, device=self._dev); self._kick_b = torch.zeros(n, dtype=torch.long, device=self._dev)
        self._pull_f = torch.zeros(n, 3, device=self._dev)

    def _u(self, rng, n):
        lo, hi = rng
        return torch.rand(n, device=self._dev) * (hi - lo) + lo

    def _tick(self, name, cooldown):
        c = self._ch[name]
        c["remain"][c["on"]] -= self._dt
        done = c["on"] & (c["remain"] <= 0)
        if done.any():
            c["on"][done] = False
            c["wait"][done] = self._u(cooldown, int(done.sum()))
        c["wait"] -= self._dt
        go = (~c["on"]) & (c["wait"] <= 0)
        return done, go

    def __call__(self, env, env_ids, push_force_range=(50.0, 300.0), push_duration_s=(0.08, 0.12),
                 push_cooldown_s=(4.0, 8.0), push_lateral_frac=0.7, kick_duration_s=(0.05, 0.2),
                 kick_cooldown_s=(3.0, 6.0), pull_duration_s=(1.0, 3.0), pull_cooldown_s=(6.0, 12.0),
                 schedule="independent", channel_weights=(0.5, 0.25, 0.25)):
        del env_ids
        dev = self._dev
        quat = self._asset.data.root_link_quat_w
        if self._single:
            go_push, go_kick, go_pull = self._single_schedule(env, push_cooldown_s, channel_weights)
        else:
            go_push = go_kick = go_pull = None
        # ---- push (run B's base push + ADR offset / vertical) ----
        done, go = self._tick("push", push_cooldown_s) if go_push is None else (None, go_push)
        if go.any():
            ids = go.nonzero().squeeze(-1); m = len(ids)
            q = quat[ids]
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            lateral = torch.rand(m, device=dev) < push_lateral_frac
            side = torch.where(torch.rand(m, device=dev) < 0.5, -1.0, 1.0)
            ang = torch.where(lateral, yaw + side * torch.pi / 2, torch.rand(m, device=dev) * 2 * torch.pi)
            mag = self._u(push_force_range, m)
            sv = (torch.rand(m, device=dev) * 2 - 1) * per_env(env, "push_vertical")[ids]      # sin(elevation)
            ch = torch.sqrt(torch.clamp(1 - sv * sv, min=0.0))
            f = torch.stack([mag * ch * torch.cos(ang), mag * ch * torch.sin(ang), mag * sv], dim=-1)
            half = torch.tensor(TRUNK_HALF, device=dev)
            r_b = (torch.rand(m, 3, device=dev) * 2 - 1) * half * per_env(env, "push_offset")[ids].unsqueeze(-1)
            r_w = _quat_rotate(q, r_b)
            self._push_f[ids] = f
            self._push_t[ids] = torch.cross(r_w, f, dim=-1)
            self._ch["push"]["remain"][ids] = self._u(push_duration_s, m)
            self._ch["push"]["on"][ids] = True
        # ---- kick on a leg body ----
        kf = per_env(env, "kick_force")
        if go_kick is None:
            done_k, go = self._tick("kick", kick_cooldown_s)
            go = go & (kf > 0)
        else:
            go = go_kick
        if go.any():
            ids = go.nonzero().squeeze(-1); m = len(ids)
            d = torch.randn(m, 3, device=dev); d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self._kick_f[ids] = d * (torch.rand(m, device=dev) * kf[ids]).unsqueeze(-1)
            self._kick_b[ids] = torch.randint(0, self._nleg, (m,), device=dev)
            self._ch["kick"]["remain"][ids] = self._u(kick_duration_s, m)
            self._ch["kick"]["on"][ids] = True
        # ---- sustained pull on the base ----
        pf = per_env(env, "pull_force")
        st = self._ch["pull"]
        if go_pull is None:
            self._tick("pull", pull_cooldown_s)
            go = (~st["on"]) & (st["wait"] <= 0) & (pf > 0)
        else:
            go = go_pull
        if go.any():
            ids = go.nonzero().squeeze(-1); m = len(ids)
            a = torch.rand(m, device=dev) * 2 * torch.pi
            mag = torch.rand(m, device=dev) * pf[ids]
            self._pull_f[ids] = torch.stack([mag * torch.cos(a), mag * torch.sin(a), torch.zeros_like(mag)], -1)
            st["remain"][ids] = self._u(pull_duration_s, m)
            st["on"][ids] = True
        # ---- compose and write every wrench ----
        self._F.zero_(); self._T.zero_()
        pon = self._ch["push"]["on"].unsqueeze(-1)
        self._F[:, 0] += torch.where(pon, self._push_f, 0.0)
        self._T[:, 0] += torch.where(pon, self._push_t, 0.0)
        self._F[:, 0] += torch.where(self._ch["pull"]["on"].unsqueeze(-1), self._pull_f, 0.0)
        kon = self._ch["kick"]["on"]
        if kon.any():
            ids = kon.nonzero().squeeze(-1)
            self._F[ids, 1 + self._kick_b[ids]] += self._kick_f[ids]
        self._asset.write_external_wrench_to_sim(self._F, self._T, env_ids=None, body_ids=self._bodies)

    def _single_schedule(self, env, cooldown, weights):
        """Master timer: count down active channels; when none is active, wait the cooldown, then fire ONE channel
        chosen among those enabled for the robot (push always; kick / pull when their ADR force > 0)."""
        for c in self._ch.values():
            c["remain"][c["on"]] -= self._dt
            ended = c["on"] & (c["remain"] <= 0)
            if ended.any():
                c["on"][ended] = False
                self._master_wait[ended] = self._u(cooldown, int(ended.sum()))
        busy = self._ch["push"]["on"] | self._ch["kick"]["on"] | self._ch["pull"]["on"]
        self._master_wait = torch.where(busy, self._master_wait, self._master_wait - self._dt)
        go = (~busy) & (self._master_wait <= 0)
        n = go.shape[0]
        w = torch.tensor(weights, device=self._dev).unsqueeze(0).repeat(n, 1)
        w[:, 1] *= (per_env(env, "kick_force") > 0).float()
        w[:, 2] *= (per_env(env, "pull_force") > 0).float()
        pick = torch.multinomial(w / w.sum(-1, keepdim=True), 1).squeeze(-1)
        return go & (pick == 0), go & (pick == 1), go & (pick == 2)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        for c in self._ch.values():
            c["on"][env_ids] = False
