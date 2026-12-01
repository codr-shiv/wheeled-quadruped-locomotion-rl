"""CG policy: run-14/11,400 LSTM actor + P1 (existing predictor) + physics wrapper (Layer A)
+ predictor P2 (CG height, friction, residuals) + Layer C, and ``CgPPO`` (staged training).

CG_IMPLEMENTATION_PLAN.md sections 2-3 and 7. Head input
    [LSTM 128 | newest frame 60 | P1 20 | A newest 57 + window 7 | P2 30 | C 28] = 330
11,400's head has 208 inputs; on loading it the 122 new columns start at ZERO, so the
policy is unchanged at the first step. P1 and P2 outputs are detached: only their own
supervised losses (own Adam optimizers) shape them. Layers A and C are formulas.

Stages (``CgPPO``; state saved in the checkpoint and mirrored to ``env._xt_speed_cg``):
  0  P2 warm-up: policy and critic frozen (no PPO step), P1 + P2 learn; ends when every gate
     holds for ``p2_streak`` iterations (between ``p2_min_iters`` and ``p2_max_iters``)
  1  critic warm-up: ``critic_iters`` iterations, actor parameters frozen (PPO step on the
     critic only, learning rate held), new rewards on
  2  fine-tune: everything trains; speed / turn curricula move; P1 / P2 keep training
"""

from __future__ import annotations

import copy
import json
import math
import os

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

from .cg_physics import (CgBand, CgDerived, N_DERIVED, N_FRAME, N_P2, N_P2_HEAD, N_WINDOW, P2_NLL, PhysicsWrapper,
                         pack_physics, unpack_physics)
from .predictor import PredictorPPO, PredictorWindowRNNModel, TorchPredictorActor
from .. import _fast
from .window_rnn import term_major_to_frames

P1_HEAD = 20
HEAD_CACHE = P1_HEAD + N_FRAME + N_WINDOW + N_P2_HEAD + N_DERIVED  # 20 + 57 + 7 + 30 + 30 = 144
CONTACT_SL = slice(15, 19)
SPEED_BANDS = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 20.0))


class CgP2(nn.Module):
    """1-D CNN over (time x (60 raw + 57 physics)) -> 24 normalised means + 6 log-variances."""

    def __init__(self, frames: int = 50, in_dim: int = 60 + N_FRAME, channels=(96, 96, 64), hidden=(256, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.conv = nn.Sequential(nn.Conv1d(in_dim, c1, 5, stride=2), nn.ELU(),
                                  nn.Conv1d(c1, c2, 5, stride=2), nn.ELU(),
                                  nn.Conv1d(c2, c3, 3, stride=2), nn.ELU())
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, in_dim, frames)).numel()
        layers: list[nn.Module] = []
        d = flat + N_WINDOW
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, N_P2 + len(P2_NLL)))
        self.mlp = nn.Sequential(*layers)
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("tgt_mean", torch.zeros(N_P2))
        self.register_buffer("tgt_std", torch.ones(N_P2))
        self.register_buffer("stats_ready", torch.zeros(1))
        self.register_buffer("nll_idx", torch.tensor(P2_NLL, dtype=torch.long))

    def forward(self, x: torch.Tensor, window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, T, 117), window (B, 7) -> (z (B, 24), logvar (B, 6))."""
        xn = (x - self.in_mean) / self.in_std
        h = self.conv(xn.transpose(1, 2)).flatten(1)
        o = self.mlp(torch.cat([h, window], dim=1))
        return o[:, :24], torch.clamp(o[:, 24:], -6.0, 4.0)

    def physical(self, z: torch.Tensor) -> torch.Tensor:
        """Residuals / estimates in physical units (contact residual stays a logit)."""
        p = self.tgt_mean + self.tgt_std * z
        return torch.cat([p[:, :15], z[:, 15:19], p[:, 19:]], dim=1)


class CmdFFHead(nn.Module):
    """The actor head plus a learnable linear path from the command to the actions (one-shot v2).

    v1 never learned to turn: the wheel speed loop gives only 0.5 N.m per rad/s of error, so a skid
    turn needs wheel targets of 20-40 rad/s in opposite directions, far outside the policy's
    exploration (+-2 rad/s), and it learned to cancel any wheel difference. ``ff`` (3 x 16) adds
    command (vx, vy, wz) @ ff to the head's output; it is initialised from ``wz_gain`` (rl_cfg: 4.5, so wz = 0.5 rad/s asks
    for -/+11 rad/s on the left / right wheels), and PPO tunes it like any other weight. The command is
    the first 3 values of the newest frame, which sits at ``offset`` in the head's input, so
    ``final.pt`` computes the same from its own observation (contract unchanged)."""

    def __init__(self, mlp: nn.Module, offset: int, wz_gain: float = 8.0) -> None:
        super().__init__()
        self.mlp = mlp
        self.offset = int(offset)
        ff = torch.zeros(3, 16)
        for j, sgn in ((3, -1.0), (11, -1.0), (7, 1.0), (15, 1.0)):  # FL, RL left back; FR, RR right forward
            ff[2, j] = sgn * wz_gain  # action units per rad/s (wheel action scale 5 rad/s per unit)
        self.ff = nn.Parameter(ff)

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        return self.mlp(lat) + lat[:, self.offset:self.offset + 3] @ self.ff


class CgPredictorWindowRNNModel(PredictorWindowRNNModel):
    """See module docstring. Name contains 'Predictor' so train.py keeps the class."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, p2_channels=(96, 96, 64), p2_hidden=(256, 128),
                 hip_clip: float = 0.419, cmd_ff_wz_gain: float = 0.0, **kwargs) -> None:
        self._p2_args = (tuple(p2_channels), tuple(p2_hidden), float(hip_clip))
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.physics = PhysicsWrapper(frames=self._frames, hip_clip=float(hip_clip))
        self.p2 = CgP2(self._frames, self._frame_dim + N_FRAME, tuple(p2_channels), tuple(p2_hidden))
        self.derived = CgDerived(CgBand())
        if cmd_ff_wz_gain:  # one-shot v2: command -> action path (see CmdFFHead)
            self.mlp = CmdFFHead(self.mlp, self._rnn_hidden, float(cmd_ff_wz_gain))
        # From-scratch blend (one-shot run): P2 + Layer C reach the head scaled by alpha, which CgPPO
        # ramps 0 -> 1 once P2 first passes its accuracy gates. Exported actors use the saved value.
        self.derived.register_buffer("alpha", torch.ones(()))
        self.last_cg: torch.Tensor | None = None

    def _get_latent_dim(self) -> int:
        return self._rnn_hidden + self._frame_dim + P1_HEAD + N_FRAME + N_WINDOW + N_P2_HEAD + N_DERIVED

    def physics_of(self, obs, seq: torch.Tensor):
        """Layer A for this batch: from the cache ``obs["cgp"]`` (CgPPO precomputes it once per
        update) when present; else incrementally (rollout: only the newest frame of an env whose
        history just shifted by one step is new) or in full."""
        cached = obs.get("cgp", None) if hasattr(obs, "get") else None
        if cached is not None:
            return unpack_physics(cached, self._frames)
        with torch.no_grad():
            return self._physics_incremental(seq)

    @torch.no_grad()
    def _physics_incremental(self, seq: torch.Tensor):
        ph = self.physics
        rc = getattr(self, "_rc", None)
        B = seq.shape[0]
        if rc is None or rc[0].shape != seq.shape or rc[0].device != seq.device:
            f, c, Fh, up = ph.frame_stage(seq)
        else:
            last, f0, c0, F0, u0 = rc
            cont = (seq[:, :-1] == last[:, 1:]).flatten(1).all(-1)
            fn, cn, Fn, un = ph.frame_stage(seq[:, -1:])
            f = torch.cat([f0[:, 1:], fn], 1)
            c = torch.cat([c0[:, 1:], cn], 1)
            Fh = torch.cat([F0[:, 1:], Fn], 1)
            up = torch.cat([u0[:, 1:], un], 1)
            bad = ~cont
            if bool(bad.any()):
                fb, cb, Fb, ub = ph.frame_stage(seq[bad])
                f[bad], c[bad], Fh[bad], up[bad] = fb, cb, Fb, ub
        self._rc = (seq.clone(), f, c, Fh, up)
        return f, ph.window_stage(f, c, Fh, up), c[:, -1], Fh[:, -1], up[:, -1]

    @torch.no_grad()
    def head_cache(self, obs) -> torch.Tensor:
        """(B, HEAD_CACHE) = [P1 20 | A newest 57 | window 7 | P2 30 | C 30]: everything in the head input
        except the LSTM summary and the newest frame. PPO does not change P1 / P2 / the formulas, so
        CgPPO computes this once per update and the PPO mini-batches reuse it."""
        seq = self._seq(obs)
        z1, lv1 = self.predictor(seq)
        est1 = self.predictor.head_inputs(z1, lv1)
        feats, window, c, F, up, z2, lv2 = self.cg_forward(seq, obs)
        phys2 = self.p2.physical(z2)
        der = self.derived(seq[:, -1], feats[:, -1], window, c, F, up, phys2, self.physics.m0)
        a = self.derived.alpha
        return torch.cat((est1, feats[:, -1], window, a * torch.cat([phys2, lv2], 1), a * der), -1)

    def cg_forward(self, seq: torch.Tensor, obs=None):
        """(A feats, window, c, F, up, z2, lv2) with P2 differentiable (for its loss)."""
        feats, window, c, F, up = self.physics_of(obs if obs is not None else {}, seq)
        z2, lv2 = self.p2(torch.cat([seq, feats], dim=-1), window)
        return feats, window, c, F, up, z2, lv2

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        seq = self._seq(obs)
        out = self.rnn(seq[:, -self._lstm_frames:])[0]
        hc = obs.get("cgh", None) if hasattr(obs, "get") else None
        if hc is not None:
            return torch.cat((out[:, -1], seq[:, -1], hc.float()), -1)
        z1, lv1 = self.predictor(seq)
        est1 = self.predictor.head_inputs(z1, lv1).detach()
        with torch.no_grad():
            feats, window, c, F, up, z2, lv2 = self.cg_forward(seq, obs)
            phys2 = self.p2.physical(z2)
            der = self.derived(seq[:, -1], feats[:, -1], window, c, F, up, phys2, self.physics.m0)
        self.last_pred = est1
        self.last_cg = phys2
        a = self.derived.alpha
        return torch.cat((out[:, -1], seq[:, -1], est1, feats[:, -1], window, a * torch.cat([phys2, lv2], 1),
                          a * der), -1)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        if any(k.startswith("predictor.") for k in sd) and not any(k.startswith("p2.") for k in sd):
            own = self.state_dict()
            w = sd["mlp.0.weight"]
            head = own["mlp.0.weight"].new_zeros(own["mlp.0.weight"].shape)
            head[:, :w.shape[1]] = w
            sd["mlp.0.weight"] = head
            for k, v in own.items():
                if k.startswith(("p2.", "physics.", "derived.")):
                    sd[k] = v
            print(f"[INFO] CgPredictorWindowRNNModel: donor head {tuple(w.shape)} -> {tuple(head.shape)} "
                  "(new physics / P2 / derived columns = 0); P2 starts fresh")
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def set_band(self, v, h_safe, h_limit, h_lo=None) -> None:
        self.derived.band.set_table(v, h_safe, h_limit, h_lo)

    def as_jit(self) -> nn.Module:
        det = self.distribution.as_deterministic_output_module() if self.distribution is not None else nn.Identity()
        return TorchCgActor(copy.deepcopy(self.rnn), copy.deepcopy(self.mlp), copy.deepcopy(self.predictor),
                            copy.deepcopy(self.physics), copy.deepcopy(self.p2), copy.deepcopy(self.derived),
                            det, copy.deepcopy(self.obs_normalizer), self._term_dims, self._frames, self._lstm_frames)


class TorchCgActor(TorchPredictorActor):
    """TorchScript-ready deterministic CG actor: (B, frames*60) -> (B, 16)."""

    def __init__(self, rnn, mlp, predictor, physics, p2, derived, deterministic_output=None, obs_normalizer=None,
                 term_dims=(3, 3, 3, 16, 16, 16, 3), frames: int = 50, lstm_frames: int = 6) -> None:
        super().__init__(rnn, mlp, predictor, deterministic_output, obs_normalizer, term_dims, frames, lstm_frames)
        self.physics = physics
        self.p2 = p2
        self.derived = derived

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        seq = term_major_to_frames(x, self.term_dims, self.frames)
        out = self.rnn(seq[:, -self.lstm_frames:])[0]
        z1, lv1 = self.predictor(seq)
        est1 = self.predictor.head_inputs(z1, lv1)
        feats, window, c, F, up = self.physics(seq)
        z2, lv2 = self.p2(torch.cat([seq, feats], dim=-1), window)
        phys2 = self.p2.physical(z2)
        der = self.derived(seq[:, -1], feats[:, -1], window, c, F, up, phys2, self.physics.m0)
        a = self.derived.alpha
        lat = torch.cat((out[:, -1], seq[:, -1], est1, feats[:, -1], window, a * torch.cat([phys2, lv2], 1),
                         a * der), -1)
        return self.deterministic_output(self.mlp(lat))

    @torch.jit.export
    def cg_estimates(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 28) Layer C: velocity, mass, CG, tip ratios, band, ... (plan 2.7)."""
        seq = term_major_to_frames(self.obs_normalizer(x), self.term_dims, self.frames)
        feats, window, c, F, up = self.physics(seq)
        z2, lv2 = self.p2(torch.cat([seq, feats], dim=-1), window)
        return self.derived(seq[:, -1], feats[:, -1], window, c, F, up, self.p2.physical(z2), self.physics.m0)


# --------------------------------------------------------------------------- algorithm
@torch.no_grad()
def pack_rollout_windows(ph, fU, cU, FU, uU, T: int, Fr: int, out: torch.Tensor, chunk: int = 8) -> None:
    """XT_FAST=1 form of the per-step loop in ``CgPPO._phys_rollout``: ``out[t]`` (fp16) =
    ``pack_physics`` of the window ``[t, t + Fr)`` of the per-frame results (N, Fr + T - 1, ...), for
    every t at once. Same formulas (``window_core``), strided copies instead of T concatenations."""
    N = fU.shape[0]
    n = Fr * 57
    out[:, :, :n].view(T, N, Fr, 57).copy_(fU.unfold(1, Fr, 1).permute(1, 0, 3, 2))  # feats windows
    out[:, :, n + 7:n + 19].view(T, N, 4, 3).copy_(cU[:, Fr - 1:Fr - 1 + T].transpose(0, 1))  # newest c
    out[:, :, n + 19:n + 31].view(T, N, 4, 3).copy_(FU[:, Fr - 1:Fr - 1 + T].transpose(0, 1))  # newest F
    out[:, :, n + 31:n + 34].copy_(uU[:, Fr - 1:Fr - 1 + T].transpose(0, 1))  # newest up
    v = fU[..., 53:56]
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        k = t1 - t0
        win = lambda x: x.unfold(1, Fr, 1)[:, t0:t1].movedim(-1, 2).reshape(N * k, Fr, *x.shape[2:])  # noqa: E731
        w = ph.window_core(win(v), win(cU), win(FU), win(uU))  # (N * k, 7)
        out[t0:t1, :, n:n + 7].copy_(w.view(N, k, 7).transpose(0, 1))


def _band_from_file(path: str):
    t = json.load(open(path))
    return t["v"], t["h_safe"], t["h_limit"], t.get("h_lo"), int(t.get("version", 0))


def contact_force_scores(cont_est: torch.Tensor, frac_true: torch.Tensor, fn_est: torch.Tensor,
                         fn_true: torch.Tensor, w_scale: torch.Tensor) -> tuple[float, float, float]:
    """(contact agreement on unambiguous wheel-steps, share of chattering wheel-steps, median
    normal-force error relative to the wheel's own load floored at m g / 4). A wheel-step whose
    substeps disagree (0 < loaded fraction < 1) has no right answer for a 50 Hz estimate."""
    clear = (frac_true <= 0.0) | (frac_true >= 1.0)
    chatter = float((~clear).float().mean())
    acc = float((cont_est[clear] == (frac_true[clear] >= 1.0)).float().mean()) if bool(clear.any()) else 1.0
    loaded = frac_true >= 1.0
    if bool(loaded.any()):
        rel = (fn_est - fn_true).abs() / torch.maximum(fn_true.abs(), w_scale.expand_as(fn_true))
        efn = float(rel[loaded].median())
    else:
        efn = 0.0
    return acc, chatter, efn


class CgPPO(PredictorPPO):
    """PredictorPPO (P1) + supervised P2 + the three training stages (module docstring)."""

    def __init__(self, actor, critic, storage, cg_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        c = {"target_group": "cg_target", "learning_rate": 1e-3, "num_epochs": 2, "num_mini_batches": 4,
             "mu_weight": 0.25, "p2_min_iters": 300, "p2_max_iters": 1500, "p2_streak": 50, "critic_iters": 150,
             "gates": {}, "stat_momentum": 0.02,
             # one-shot from scratch: P2 / Layer C blend into the head (alpha 0 -> 1)
             "alpha_start": 1.0, "alpha_gate_streak": 20, "alpha_ramp_iters": 300, "alpha_max_wait": 1500,
             **(cg_cfg or {})}
        for key, env_name in (("p2_min_iters", "XTERRA_CG_P2_MIN"), ("p2_max_iters", "XTERRA_CG_P2_MAX"),
                              ("p2_streak", "XTERRA_CG_P2_STREAK"), ("critic_iters", "XTERRA_CG_CRITIC_ITERS")):
            if os.environ.get(env_name):
                c[key] = int(os.environ[env_name])
        self.ccfg = c
        raw = self._raw_actor
        if not hasattr(raw, "p2"):
            raise TypeError("CgPPO needs a CgPredictorWindowRNNModel actor")
        self.p2_optimizer = torch.optim.Adam(raw.p2.parameters(), lr=c["learning_rate"])
        if _fast.enabled():  # XT_FAST=1: see xterra_loco/mjlab/_fast.py (same maths, fewer GPU waits)
            _fast.install_runner_patch()
            for nm in ("optimizer", "pred_optimizer", "p2_optimizer"):
                if getattr(self, nm, None) is not None:
                    _fast.fuse_adam(getattr(self, nm), nm)
        self.cg_state = {"phase": int(c.get("start_phase", 0)), "phase_iters": 0, "streak": 0, "ft_iters": 0,
                         "alpha": float(c["alpha_start"]), "alpha_streak": 0, "alpha_on_at": -1}
        raw.derived.alpha.fill_(self.cg_state["alpha"])
        forced = os.environ.get("XTERRA_CG_PHASE")
        if forced:
            self.cg_state["phase"] = {"p2": 0, "critic": 1, "finetune": 2}[forced]
            self._forced = True
        else:
            self._forced = False
        self._band_src = (None, None)
        print(f"[INFO] CgPPO stages: P2 warm-up {c['p2_min_iters']}-{c['p2_max_iters']} (gates x{c['p2_streak']}), "
              f"critic {c['critic_iters']}, then fine-tune. Starting in phase {self.cg_state['phase']}.")
        self._publish()

    # ---------------------------------------------------------------- checkpoint
    def save(self) -> dict:
        d = super().save()
        d["p2_optimizer_state_dict"] = self.p2_optimizer.state_dict()
        d["cg_state"] = dict(self.cg_state)
        return d

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        out = super().load(loaded_dict, load_cfg, strict)
        if "p2_optimizer_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("optimizer", True)):
            self.p2_optimizer.load_state_dict(loaded_dict["p2_optimizer_state_dict"])
        if "cg_state" in loaded_dict and not self._forced:
            self.cg_state.update(loaded_dict["cg_state"])
            self._raw_actor.derived.alpha.fill_(float(self.cg_state.get("alpha", 1.0)))
            print(f"[INFO] CgPPO: resumed in phase {self.cg_state['phase']} ({self.cg_state})")
        elif "cg_state" in loaded_dict:  # forced phase (critic warm-up after new rewards): keep ft_iters
            self.cg_state["ft_iters"] = int(loaded_dict["cg_state"].get("ft_iters", 0))
            print(f"[INFO] CgPPO: forced phase {self.cg_state['phase']}, ft_iters kept ({self.cg_state})")
        self._publish()
        return out

    # ---------------------------------------------------------------- env mirror / band
    def _env(self):
        e = getattr(self.symmetry, "env", None) if self.symmetry is not None else None
        return getattr(e, "unwrapped", e)

    def _publish(self) -> None:
        env = self._env()
        if env is not None:
            env._xt_speed_cg = {"phase": int(self.cg_state["phase"]), "ft_iters": int(self.cg_state["ft_iters"]),
                                "alpha": float(self.cg_state.get("alpha", 1.0)),
                                "alpha_on_at": int(self.cg_state.get("alpha_on_at", -1))}
        path = os.environ.get("XTERRA_CG_BAND")
        if path and os.path.exists(path):
            mt = os.path.getmtime(path)
            if self._band_src != (path, mt):
                try:
                    v, hs, hl, lo, ver = _band_from_file(path)
                    self._raw_actor.set_band(v, hs, hl, lo)
                    self._band_src = (path, mt)
                    print(f"[cg] actor band table updated (version {ver})", flush=True)
                except (OSError, ValueError, KeyError) as e:
                    print(f"[cg] band file {path} unreadable: {e}", flush=True)
                    self._band_src = (path, mt)

    # ---------------------------------------------------------------- update
    @torch.no_grad()
    def _phys_rollout(self, xa: torch.Tensor) -> torch.Tensor:
        """Packed Layer A for every stored sample, (T, N, 2884) fp16, from the stored actor obs
        (T, N, D). Consecutive samples of one env share 49 of their 50 frames, so the per-frame stage
        runs once per UNIQUE frame (F + T - 1 per env instead of T * F); samples after a reset (history
        restarted) are computed directly. Works one step at a time to keep GPU memory low."""
        raw = self._raw_actor
        ph = raw.physics
        T, N, D = xa.shape
        Fr = raw._frames
        seq_of = lambda t: raw._seq({"actor": xa[t]})  # noqa: E731  (N, F, 60)
        first = seq_of(0)
        newest = [first[:, -1]]
        ok = torch.ones(T, N, dtype=torch.bool, device=xa.device)
        prev = first
        for t in range(1, T):
            cur = seq_of(t)
            ok[t] = ok[t - 1] & (cur[:, :-1] == prev[:, 1:]).flatten(1).all(-1)
            newest.append(cur[:, -1])
            prev = cur
        U = torch.cat([first, torch.stack(newest[1:], 1)], dim=1) if T > 1 else first  # (N, F + T - 1, 60)
        del newest, prev
        fU, cU, FU, uU = ph.frame_stage(U)
        out = torch.empty(T, N, Fr * 57 + 34, dtype=torch.float16, device=xa.device)
        if _fast.enabled():  # all T windows in a few batched ops; one wait instead of T
            pack_rollout_windows(ph, fU, cU, FU, uU, T, Fr, out)
            for t, has_bad in enumerate((~ok).any(dim=1).tolist()):
                if has_bad:
                    bad = ~ok[t]
                    pk = out[t].float()
                    pk[bad] = pack_physics(*ph(seq_of(t)[bad]))
                    out[t] = pk.half()
            return out
        for t in range(T):
            f, c, Fh, up = fU[:, t:t + Fr], cU[:, t:t + Fr], FU[:, t:t + Fr], uU[:, t:t + Fr]
            pk = pack_physics(f, ph.window_stage(f, c, Fh, up), c[:, -1], Fh[:, -1], up[:, -1])
            bad = ~ok[t]
            if bool(bad.any()):
                pk[bad] = pack_physics(*ph(seq_of(t)[bad]))
            out[t] = pk.half()
        return out

    @torch.no_grad()
    def _precompute_physics(self) -> None:
        obs = self.storage.observations
        xa = obs["actor"]
        obs["cgp"] = self._phys_rollout(xa)
        if self.symmetry is not None and self.symmetry.use_data_augmentation:
            from xterra_loco.mjlab.tasks.velocity.mdp.symmetry import mirror_obs_group

            T, N, D = xa.shape
            xm = torch.empty_like(xa)
            for t in range(T):
                xm[t] = mirror_obs_group(self.symmetry.env, "actor", xa[t])
            obs["cgp_m"] = self._phys_rollout(xm)
            obs["cgh_m"] = self._head_rollout({"actor": xm, "cgp": obs["cgp_m"]})
            del xm
        obs["cgh"] = self._head_rollout({"actor": xa, "cgp": obs["cgp"]})
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _head_rollout(self, d: dict, chunk: int = 16384) -> torch.Tensor:
        raw = self._raw_actor
        T, N, D = d["actor"].shape
        xa = d["actor"].reshape(T * N, D)
        cp = d["cgp"].reshape(T * N, -1)
        out = torch.empty(T * N, HEAD_CACHE, device=xa.device)
        for i in range(0, T * N, chunk):
            out[i:i + chunk] = raw.head_cache({"actor": xa[i:i + chunk], "cgp": cp[i:i + chunk]})
        return out.reshape(T, N, HEAD_CACHE)

    def _drop_physics(self) -> None:
        for k in ("cgp", "cgp_m", "cgh", "cgh_m"):
            if k in self.storage.observations.keys():
                del self.storage.observations[k]

    def update(self) -> dict[str, float]:
        self._it += 1
        if _fast.enabled():
            _fast.raise_deferred_nan()  # the rollout's NaN check, read once per iteration
        self._publish()
        self._precompute_physics()
        phase = self.cg_state["phase"]
        if phase == 0:
            loss_dict = {"cg_phase": 0.0}
        else:
            clear = self.storage.clear
            self.storage.clear = lambda: None
            frozen = []
            lr = self.learning_rate
            if phase == 1:  # critic only: freeze the actor's own parameters (estimators train separately)
                for n, p in self._raw_actor.named_parameters():
                    if not n.startswith(("predictor.", "p2.")) and p.requires_grad:
                        p.requires_grad_(False)
                        frozen.append(p)
            try:
                loss_dict = PPO.update(self)
            finally:
                self.storage.clear = clear
                for p in frozen:
                    p.requires_grad_(True)
                if phase == 1:  # adaptive KL schedule sees KL = 0 and would inflate the lr
                    self.learning_rate = lr
                    for g in self.optimizer.param_groups:
                        g["lr"] = lr
            loss_dict["cg_phase"] = float(phase)
        loss_dict.update(self._update_predictor())  # P1, own optimizer
        p2 = self._update_p2()
        loss_dict.update(p2)
        self._drop_physics()
        self.storage.clear()
        torch.cuda.empty_cache()  # kept with XT_FAST too: MuJoCo-Warp allocates outside torch's cache (OOM on 16 GB)
        self._dist_mean_buffers(self._raw_actor.p2)  # P2 running statistics
        self._advance(p2)
        self._dist_sync_state()
        loss_dict.update({"cg_streak": float(self.cg_state["streak"]), "cg_ft_iters": float(self.cg_state["ft_iters"]),
                          "cg_p2_alpha": float(self.cg_state["alpha"])})
        return loss_dict

    def _dist_sync_state(self) -> None:
        """Multi-GPU: GPU 0 decides the CG phase / P2 blend; every GPU adopts it.

        Each GPU computes its own P2 gate metrics, so without this the GPUs could sit in
        different phases. In phase 0 PPO.update is skipped, so a GPU in phase 0 and one in
        phase 1+ would wait on each other's gradient all-reduce forever."""
        if not self.is_multi_gpu:
            return
        obj = [dict(self.cg_state)]
        torch.distributed.broadcast_object_list(obj, src=0)
        self.cg_state.clear()
        self.cg_state.update(obj[0])
        self._raw_actor.derived.alpha.fill_(float(self.cg_state.get("alpha", 1.0)))
        self._publish()

    def _advance(self, m: dict[str, float]) -> None:
        st, c = self.cg_state, self.ccfg
        st["phase_iters"] += 1
        if st["phase"] == 0:
            st["streak"] = st["streak"] + 1 if m.get("cg_gates_ok", 0.0) > 0.5 else 0
            done = (st["phase_iters"] >= c["p2_min_iters"] and st["streak"] >= c["p2_streak"]) \
                or st["phase_iters"] >= c["p2_max_iters"]
            if done:
                print(f"[cg] P2 warm-up done after {st['phase_iters']} iterations "
                      f"({'gates held' if st['streak'] >= c['p2_streak'] else 'max iterations, gates NOT all met'}); "
                      "critic warm-up next", flush=True)
                st.update(phase=1, phase_iters=0)
        elif st["phase"] == 1:
            if st["phase_iters"] >= c["critic_iters"]:
                print("[cg] critic warm-up done; fine-tune (everything trains)", flush=True)
                st.update(phase=2, phase_iters=0)
        else:
            st["ft_iters"] += 1
            self._advance_alpha(m)
        self._publish()

    def _advance_alpha(self, m: dict[str, float]) -> None:
        """Blend P2 + Layer C into the head: start once P2 has held its gates for
        ``alpha_gate_streak`` iterations (or after ``alpha_max_wait``), then ramp linearly."""
        st, c = self.cg_state, self.ccfg
        if st["alpha"] >= 1.0:
            return
        if st["alpha_on_at"] < 0:
            st["alpha_streak"] = st["alpha_streak"] + 1 if m.get("cg_gates_ok", 0.0) > 0.5 else 0
            if st["alpha_streak"] >= c["alpha_gate_streak"] or st["ft_iters"] >= c["alpha_max_wait"]:
                st["alpha_on_at"] = st["ft_iters"]
                print(f"[cg] P2 blend starts at iteration {st['ft_iters']} "
                      f"({'gates held' if st['alpha_streak'] >= c['alpha_gate_streak'] else 'max wait'})", flush=True)
            return
        k = (st["ft_iters"] - st["alpha_on_at"]) / max(1, c["alpha_ramp_iters"])
        st["alpha"] = float(min(1.0, c["alpha_start"] + (1.0 - c["alpha_start"]) * k))
        self._raw_actor.derived.alpha.fill_(st["alpha"])

    # ---------------------------------------------------------------- P2
    @torch.no_grad()
    def _p2_stats(self, x: torch.Tensor, tgt: torch.Tensor) -> None:
        p = self._raw_actor.p2
        k = float(p.stats_ready) + 1.0
        m = max(1.0 / k, self.ccfg["stat_momentum"])
        flat = x.reshape(-1, x.shape[-1])
        p.in_mean.lerp_(flat.mean(0), m)
        p.in_std.lerp_(flat.std(0).clamp(min=1e-2), m)
        p.tgt_mean.lerp_(tgt.mean(0), m)
        p.tgt_std.lerp_(tgt.std(0), m)
        floor = torch.full_like(p.tgt_std, 0.05)
        floor[3:15] = 2.0  # forces (N)
        p.tgt_std.copy_(torch.maximum(p.tgt_std, floor))
        p.tgt_mean[CONTACT_SL] = 0.0
        p.tgt_std[CONTACT_SL] = 1.0
        p.stats_ready.add_(1.0)

    def _targets(self, label, feats_new, window):
        """Residual targets (24) from the true labels and the wrapper's newest-frame values."""
        v_odo = feats_new[:, 53:56] * 10.0
        fscale = self._raw_actor.physics.m0 * 9.81 / 4.0
        F_w = feats_new[:, 37:49] * fscale
        m_hat = window[:, 0:1] * 40.0
        cop = window[:, 1:3] * 0.3
        return torch.cat([label[:, 0:3] - v_odo, label[:, 3:15] - F_w, label[:, 15:19], label[:, 19:20] - m_hat,
                          label[:, 20:22] - cop, label[:, 22:23], label[:, 23:24]], dim=1)

    def _p2_loss(self, z, lv, tgt, logit_a, contact):
        p = self._raw_actor.p2
        tn = (tgt - p.tgt_mean) / p.tgt_std
        nll_idx = list(P2_NLL)
        mse_idx = [i for i in range(24) if i not in nll_idx and not (15 <= i < 19)]
        se = (z - tn) ** 2
        # forces only where the wheel touches the ground
        w = torch.ones_like(se)
        w[:, 3:15] = contact.repeat_interleave(3, dim=1)
        mse = (se[:, mse_idx] * w[:, mse_idx]).sum() / w[:, mse_idx].sum().clamp(min=1.0)
        nll = 0.5 * (lv + se[:, nll_idx] * torch.exp(-lv))
        wn = torch.ones(len(nll_idx), device=z.device)
        wn[-1] = self.ccfg["mu_weight"]
        nll = (nll * wn).mean()
        bce = nn.functional.binary_cross_entropy_with_logits(logit_a + z[:, 15:19], contact)
        return mse + nll + bce, mse.detach(), nll.detach(), bce.detach()

    def _update_p2(self) -> dict[str, float]:
        raw = self._raw_actor
        g = self.ccfg["target_group"]
        tot, n = 0.0, 0
        first = True
        obs = None
        for batch in self.storage.mini_batch_generator(self.ccfg["num_mini_batches"], self.ccfg["num_epochs"]):
            obs = batch.observations
            if self.symmetry is not None and self.symmetry.use_data_augmentation:
                obs, _ = self.symmetry.data_augmentation_func(env=self.symmetry.env, obs=obs, actions=None)
            seq = raw._seq(obs)
            with torch.no_grad():
                feats, window, c, F, up = raw.physics_of(obs, seq)
                tgt = self._targets(obs[g], feats[:, -1], window)
                pa = feats[:, -1, 49:53].clamp(1e-4, 1 - 1e-4)
                logit_a = torch.log(pa / (1 - pa))
                contact = obs[g][:, 15:19].clamp(0, 1)
            x = torch.cat([seq, feats], dim=-1)
            if first:
                self._p2_stats(x, tgt)
                first = False
            z, lv = raw.p2(x, window)
            loss, mse, nll, bce = self._p2_loss(z, lv, tgt, logit_a, contact)
            self.p2_optimizer.zero_grad()
            loss.backward()
            self._dist_mean_grads(raw.p2.parameters())
            nn.utils.clip_grad_norm_(raw.p2.parameters(), self.max_grad_norm)
            self.p2_optimizer.step()
            tot += loss.detach() if _fast.enabled() else loss.item()  # XT_FAST: read once below
            n += 1
        out = {"cg_p2_loss": float(tot) / max(n, 1)}
        if obs is not None:
            out.update(self._p2_metrics(obs))
        return out

    @torch.no_grad()
    def _p2_metrics(self, obs) -> dict[str, float]:
        """Corrected (wrapper + P2) errors vs truth, per speed band; gate flag."""
        raw = self._raw_actor
        lab = obs[self.ccfg["target_group"]]
        seq = raw._seq(obs)
        feats, window, c, F, up, z2, lv2 = raw.cg_forward(seq, obs)
        ph = raw.p2.physical(z2)
        fn_new = feats[:, -1]
        v = fn_new[:, 53:56] * 10.0 + ph[:, 0:3]
        fscale = raw.physics.m0 * 9.81 / 4.0
        Fc = fn_new[:, 37:49] * fscale + ph[:, 3:15]
        pa = fn_new[:, 49:53].clamp(1e-4, 1 - 1e-4)
        cont = torch.sigmoid(torch.log(pa / (1 - pa)) + ph[:, 15:19]) > 0.5
        mass = window[:, 0] * 40.0 + ph[:, 19]
        cg = window[:, 1:3] * 0.3 + ph[:, 20:22]
        h = ph[:, 22]
        mu = ph[:, 23]
        speed = lab[:, 0].abs()
        tc = lab[:, 15:19] > 0.5
        G = self.ccfg["gates"]
        out, ok = {}, True
        for lo, hi in SPEED_BANDS:
            m = (speed >= lo) & (speed < hi)
            if int(m.sum()) < 50:
                continue
            tag = f"{int(lo)}_{int(hi) if hi < 20 else 'up'}"
            ev = float((v[m] - lab[m, 0:3]).norm(dim=1).median())
            eh = float((h[m] - lab[m, 22]).abs().median()) * 100.0
            ecg = float((cg[m] - lab[m, 20:22]).norm(dim=1).median()) * 100.0
            em = float((mass[m] - lab[m, 19]).abs().median())
            fn_true = lab[m, 3:15].reshape(-1, 4, 3)[..., 0]
            fn_est = Fc[m].reshape(-1, 4, 3)[..., 0]
            acc, chatter, efn = contact_force_scores(cont[m], lab[m, 15:19], fn_est, fn_true, fscale)
            emu = float((mu[m] - lab[m, 23]).abs().median())
            out.update({f"cg_vel_err_{tag}": ev, f"cg_h_err_cm_{tag}": eh, f"cg_xy_err_cm_{tag}": ecg,
                        f"cg_mass_err_{tag}": em, f"cg_contact_acc_{tag}": acc, f"cg_fn_err_{tag}": efn,
                        f"cg_contact_chatter_{tag}": chatter,
                        f"cg_mu_err_{tag}": emu})
            vg = G.get("vel_fast_mps", 0.30) if lo >= 5.0 else G.get("vel_mps", 0.15)
            ok = ok and ev < vg and eh < G.get("h_cm", 2.0) and ecg < G.get("cg_xy_cm", 1.5) \
                and em < G.get("mass_kg", 1.0) and acc > G.get("contact_acc", 0.95) \
                and efn < G.get("fn_frac", 0.15) and emu < G.get("mu", 0.15)
        out["cg_gates_ok"] = 1.0 if ok and out else 0.0
        return out
