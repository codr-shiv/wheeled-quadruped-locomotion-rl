"""CG actor (Layer A physics wrapper + P1 + P2 + Layer C + LSTM head + CmdFFHead) and ``CgPPO``.

Design: CURRICULUM_PLAN.md (CP) 3.3 (predictor gates and blend), 9.1 (CG band), 11 (PPO, exploration),
14 (resume); REWARD_REFERENCE.md (RR) 4.1 (band relative to h0); IMPLEMENTATION_GUIDE.md WP6, D3, D7, D11.

Actor (``CgPredictorWindowRNNModel``), head input

    [LSTM 128 | newest frame 60 | P1 20 | A newest 57 + window 7 | alpha * P2 31 | alpha * C 31] = 334

* Layer A (``cg_physics.PhysicsWrapper``): formulas on the 50 noisy frames (torques, FK, contact forces,
  leg odometry, mass, CoP, moment-balance CG height).
* P1 (``predictor.TemporalPredictor``): 50-frame CNN, velocity / payload / contact / friction; trains with
  its own optimizer from iteration 0 and reaches the head at full weight from iteration 0.
* P2 (``CgP2``): 50-frame 1-D CNN on (raw frame + Layer A) -> residuals on Layer A, CG height, friction and
  the stance CG height h0 (D11, ``P2_H0``). Own optimizer, supervised on the true labels (``cg_target``),
  DETACHED from PPO.
* Layer C (``cg_physics.CgDerived``): derived features incl. the actor's place in the CG band,
  h_hi = min(h_safe(v), h0_hat + 0.04), h_lo = max(h_lo_tab(v), h0_hat - 0.05) (RR 4.1).
* P2 and Layer C reach the head scaled by the blend ``alpha`` (0 until P2 passes its gates, CP 3.3).
* LSTM(128) over the newest 6 frames; MLP head; ``CmdFFHead`` adds command @ ff (wz gain 4.5, D3).
  The head's last layer starts at zero, so at initialisation the action is the (mirror-equivariant)
  feed-forward alone: a mirrored state gives the mirrored action.

Algorithm (``CgPPO``), from scratch: everything trains from iteration 0 (no warm-up stages).
* P2 gates per speed band (``P2Gate``), median errors; blend 0 -> 1 over 300 iterations after 50
  consecutive passing iterations and at least 300 iterations; ``P2GatesNotMet`` at 2,000 if never passed.
  State published to ``xt_state.curr(env)``: ``p2_streak``, ``p2_blend``, ``p2_passed``, ``p2_errors``
  (+ ``p2_ratio``, ``p2_gates_ok``, ``p2_hold``).
* PPO (CP 11): adaptive LR, KL 0.005, LR floor 1e-4 (D7); entropy 0.005 -> 0.0012 by iteration 3,000
  (``set_iteration``); action-noise caps legs 2.0 / wheels 1.0 and, from S4, floors 0.2 / 0.1
  (``GroupGaussianDistribution``); NaN guard on rewards, gradients and parameters; mirror augmentation.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.algorithms import PPO
from rsl_rl.modules.distribution import GaussianDistribution

from .cg_physics import (CgBand, CgDerived, N_DERIVED, N_FRAME, N_P2, N_P2_HEAD, N_P2_V2, N_WINDOW, P2_NLL,
                         PhysicsWrapper, pack_physics, unpack_physics)
from .predictor import PredictorPPO, PredictorWindowRNNModel, TorchPredictorActor
from .window_rnn import term_major_to_frames

P1_HEAD = 20
HEAD_CACHE = P1_HEAD + N_FRAME + N_WINDOW + N_P2_HEAD + N_DERIVED  # 20 + 57 + 7 + 31 + 31 = 146
CONTACT_SL = slice(15, 19)
H0_COL = 24                                   # h0 column of the P2 label and output (D11)
WHEEL_IDX = (3, 7, 11, 15)                    # interleaved FL, FR, RL, RR x hip, thigh, calf, wheel
LEG_IDX = tuple(j for j in range(16) if j % 4 != 3)

_CFG_MOD = "xterra_loco.mjlab.tasks.velocity.config.dhav1w.curriculum_cfg"


def curriculum_cfg():
    """``curriculum_cfg`` (every number of the design). Importing it through its package registers the tasks
    and builds the whole env, so when it is not loaded yet (unit tests) the file is loaded on its own."""
    mod = sys.modules.get(_CFG_MOD) or sys.modules.get("_xt_curriculum_cfg")
    if mod is not None:
        return mod
    path = Path(__file__).resolve().parents[1] / "tasks" / "velocity" / "config" / "dhav1w" / "curriculum_cfg.py"
    spec = importlib.util.spec_from_file_location("_xt_curriculum_cfg", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_xt_curriculum_cfg"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- networks
class CgP2(nn.Module):
    """1-D CNN over (time x (60 raw + 57 physics)) -> 25 normalised means + 6 log-variances."""

    def __init__(self, frames: int = 50, in_dim: int = 60 + N_FRAME, channels=(96, 96, 64), hidden=(256, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.n_out: int = N_P2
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
        """x (B, T, 117), window (B, 7) -> (z (B, 25), logvar (B, 6))."""
        xn = (x - self.in_mean) / self.in_std
        h = self.conv(xn.transpose(1, 2)).flatten(1)
        o = self.mlp(torch.cat([h, window], dim=1))
        return o[:, :self.n_out], torch.clamp(o[:, self.n_out:], -6.0, 4.0)

    def physical(self, z: torch.Tensor) -> torch.Tensor:
        """Residuals / estimates in physical units (contact residual stays a logit); h0 in metres."""
        p = self.tgt_mean + self.tgt_std * z
        return torch.cat([p[:, :15], z[:, 15:19], p[:, 19:]], dim=1)


class CmdFFHead(nn.Module):
    """The actor head plus a learnable linear path from the command to the actions (one-shot v2, D3).

    The wheel speed loop gives only 0.5 N.m per rad/s of error, so a skid turn needs wheel targets of
    20-40 rad/s in opposite directions, far outside the policy's exploration. ``ff`` (3 x 16) adds
    command (vx, vy, wz) @ ff to the head's output; it starts from ``wz_gain`` (rl_cfg: 4.5, so wz = 0.5 rad/s
    asks for -/+11 rad/s on the left / right wheels) and PPO tunes it like any other weight. The command is
    the first 3 values of the newest frame, at ``offset`` in the head's input, so ``final.pt`` computes the
    same from its own observation. Mirror-equivariant: left wheels -g, right wheels +g."""

    def __init__(self, mlp: nn.Module, offset: int, wz_gain: float = 4.5) -> None:
        super().__init__()
        self.mlp = mlp
        self.offset = int(offset)
        ff = torch.zeros(3, 16)
        for j, sgn in ((3, -1.0), (11, -1.0), (7, 1.0), (15, 1.0)):  # FL, RL left back; FR, RR right forward
            ff[2, j] = sgn * wz_gain  # action units per rad/s (wheel action scale 5 rad/s per unit)
        self.ff = nn.Parameter(ff)

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        return self.mlp(lat) + lat[:, self.offset:self.offset + 3] @ self.ff


class GroupGaussianDistribution(GaussianDistribution):
    """Gaussian with a state-independent std, capped and floored per action group (CP 11).

    ``std_hi``: legs 2.0, wheels 1.0 (always). ``std_lo``: 1e-6 until ``CgPPO`` sets the S4-S5 floors
    (legs 0.2, wheels 0.1). The std parameter itself is projected into [lo, hi] after every optimizer step
    (``project_``), so it can't drift past a cap where the clamp would hide it."""

    def __init__(self, output_dim: int, init_std: float = 1.0, std_type: str = "scalar",
                 std_cap_legs: float = 2.0, std_cap_wheels: float = 1.0, wheel_idx=WHEEL_IDX,
                 learn_std: bool = True, std_range=None) -> None:
        if std_type != "scalar":
            raise ValueError("GroupGaussianDistribution supports std_type='scalar' only")
        hi = max(float(std_cap_legs), float(std_cap_wheels))
        super().__init__(output_dim, init_std=init_std, std_range=(1e-6, hi), std_type="scalar", learn_std=learn_std)
        wheel = torch.zeros(output_dim, dtype=torch.bool)
        wheel[list(wheel_idx)] = True
        self.register_buffer("wheel_mask", wheel)
        self.register_buffer("std_hi", torch.where(wheel, torch.tensor(float(std_cap_wheels)),
                                                    torch.tensor(float(std_cap_legs))))
        self.register_buffer("std_lo", torch.full((output_dim,), 1e-6))
        self.project_()

    def clamped_std(self) -> torch.Tensor:
        return torch.maximum(torch.minimum(self.std_param, self.std_hi), self.std_lo)

    def update(self, mlp_output: torch.Tensor) -> None:
        self._distribution = Normal(mlp_output, self.clamped_std().expand_as(mlp_output))

    @torch.no_grad()
    def project_(self) -> None:
        self.std_param.copy_(self.clamped_std())

    @torch.no_grad()
    def set_floors(self, legs: float, wheels: float) -> None:
        self.std_lo.copy_(torch.where(self.wheel_mask, torch.full_like(self.std_lo, float(wheels)),
                                      torch.full_like(self.std_lo, float(legs))))
        self.std_lo.clamp_(min=1e-6)
        self.project_()

    def group_std(self) -> tuple[float, float]:
        s = self.clamped_std().detach()
        return float(s[~self.wheel_mask].mean()), float(s[self.wheel_mask].mean())


class CgPredictorWindowRNNModel(PredictorWindowRNNModel):
    """See module docstring. Name contains 'Predictor' so train.py keeps the class."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, p2_channels=(96, 96, 64), p2_hidden=(256, 128),
                 hip_clip: float = 0.419, cmd_ff_wz_gain: float = 0.0, band_above_h0: float = 0.04,
                 band_below_h0: float = 0.05, zero_init_output: bool = True, **kwargs) -> None:
        self._p2_args = (tuple(p2_channels), tuple(p2_hidden), float(hip_clip))
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.physics = PhysicsWrapper(frames=self._frames, hip_clip=float(hip_clip))
        self.p2 = CgP2(self._frames, self._frame_dim + N_FRAME, tuple(p2_channels), tuple(p2_hidden))
        self.derived = CgDerived(CgBand(), float(band_above_h0), float(band_below_h0))
        # From scratch: P2 + Layer C reach the head scaled by alpha (CgPPO ramps it 0 -> 1 once P2 passes its
        # gates, CP 3.3). Exported actors use the saved value.
        self.derived.register_buffer("alpha", torch.zeros(()))
        if zero_init_output:  # action = feed-forward only at initialisation (mirror-equivariant)
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        if cmd_ff_wz_gain:  # D3: command -> action path (see CmdFFHead)
            self.mlp = CmdFFHead(self.mlp, self._rnn_hidden, float(cmd_ff_wz_gain))
        self.last_cg: torch.Tensor | None = None

    def _get_latent_dim(self) -> int:
        return self._rnn_hidden + self._frame_dim + P1_HEAD + N_FRAME + N_WINDOW + N_P2_HEAD + N_DERIVED

    # ---------------------------------------------------------------- Layer A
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

    # ---------------------------------------------------------------- head input
    @torch.no_grad()
    def head_cache(self, obs) -> torch.Tensor:
        """(B, HEAD_CACHE) = [P1 20 | A newest 57 | window 7 | P2 31 | C 31]: everything in the head input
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

    # ---------------------------------------------------------------- loading
    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Same-layout checkpoints load as is. A v2 (``cg_implementation``) CG checkpoint, whose P2 has no h0
        output (24 means) and whose Layer C has 30 values, is widened for CP 14's warm start: the new head
        columns (P2 h0, Layer C ``margin_lo``) and the new P2 output row start at zero."""
        sd = dict(state_dict)
        if "p2.tgt_mean" in sd and sd["p2.tgt_mean"].numel() == N_P2_V2:
            sd = self._widen_v2(sd)
        return nn.Module.load_state_dict(self, sd, strict=strict, assign=assign)

    def _widen_v2(self, sd: dict) -> dict:
        own = self.state_dict()
        base = self._rnn_hidden + self._frame_dim + P1_HEAD + N_FRAME + N_WINDOW
        # old head: [base | P2 means 24 | P2 logvar 6 | C 30]; new: [base | 25 | 6 | 31]
        old_cols = list(range(base)) + [base + i for i in range(24)] + [base + 25 + i for i in range(6)] \
            + [base + N_P2_HEAD + i for i in range(30)]
        hk = "mlp.mlp.0.weight" if "mlp.mlp.0.weight" in own else "mlp.0.weight"
        sk = hk if hk in sd else ("mlp.0.weight" if "mlp.0.weight" in sd else "mlp.mlp.0.weight")
        w_old = sd.pop(sk)
        w = own[hk].new_zeros(own[hk].shape)
        w[:, old_cols] = w_old
        sd[hk] = w
        for k in list(sd):  # head moved under CmdFFHead or not
            if k.startswith("mlp.") and k not in own:
                alt = ("mlp." + k) if ("mlp." + k) in own else k[len("mlp."):]
                if alt in own:
                    sd[alt] = sd.pop(k)
        last = [k for k in own if k.startswith("p2.mlp.") and k.endswith(".weight")][-1]
        lb = last[:-len("weight")] + "bias"
        rows = list(range(24)) + list(range(25, 31))
        for k in (last, lb):
            t = own[k].new_zeros(own[k].shape)
            t[rows] = sd[k]
            sd[k] = t
        for k in ("p2.tgt_mean", "p2.tgt_std"):
            t = own[k].clone()
            t[:24] = sd[k]
            sd[k] = t
        for k, v in own.items():
            if k not in sd:
                sd[k] = v
        print(f"[INFO] CgPredictorWindowRNNModel: v2 CG checkpoint widened (P2 h0 output and Layer C margin_lo "
              f"start at 0; head {tuple(w_old.shape)} -> {tuple(w.shape)})", flush=True)
        return sd

    # ---------------------------------------------------------------- band (CP 9.1)
    def set_band_table(self, table: dict) -> None:
        """Push a CG band table ``{v, h_safe, h_limit, h_lo, ...}`` (RR 4.1 calibration) into the live actor's
        Layer C. The grid and interpolation are CgBand's (D1); h_lo never below ``H_LO_FLOOR``."""
        self.derived.band.set_table(table["v"], table["h_safe"], table["h_limit"], table.get("h_lo"))

    def set_band(self, v, h_safe, h_limit, h_lo=None) -> None:
        self.derived.band.set_table(v, h_safe, h_limit, h_lo)

    def band_table(self) -> dict:
        b = self.derived.band
        return {"v": b.v.tolist(), "h_lo": b.h_lo.tolist(), "h_safe": b.h_safe.tolist(), "h_limit": b.h_limit.tolist()}

    # ---------------------------------------------------------------- export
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
        """(B, 31) Layer C: velocity, mass, CG, tip ratios, band h_hi / h_lo and margins, ... (DERIVED_NAMES)."""
        seq = term_major_to_frames(self.obs_normalizer(x), self.term_dims, self.frames)
        feats, window, c, F, up = self.physics(seq)
        z2, lv2 = self.p2(torch.cat([seq, feats], dim=-1), window)
        return self.derived(seq[:, -1], feats[:, -1], window, c, F, up, self.p2.physical(z2), self.physics.m0)

    @torch.jit.export
    def p2_estimates(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 25) P2 in physical units (layout ``cg_physics.P2_*``; column 24 = h0)."""
        seq = term_major_to_frames(self.obs_normalizer(x), self.term_dims, self.frames)
        feats, window, c, F, up = self.physics(seq)
        z2, lv2 = self.p2(torch.cat([seq, feats], dim=-1), window)
        return self.p2.physical(z2)


# --------------------------------------------------------------------------- P2 gates (CP 3.3)
class P2GatesNotMet(RuntimeError):
    """CP 3.3: the predictor gates have not passed by ``P2_GIVE_UP_ITER``: stop and diagnose."""


def band_tag(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g}"


def contact_force_scores(cont_est: torch.Tensor, frac_true: torch.Tensor, fn_est: torch.Tensor,
                         fn_true: torch.Tensor, w_scale: torch.Tensor) -> tuple[float, float, float]:
    """(contact agreement on unambiguous wheel-steps, share of chattering wheel-steps, median
    normal-force error relative to max(own load, m0 g / 4)) -- as the branch measures it. A wheel-step whose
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


def gate_ratios(err: dict, gates: dict, lo: float) -> dict[str, float]:
    """Each error over its gate (< 1 passes). Contact: disagreement over allowed disagreement. The velocity
    gate is ``vel_fast_mps`` in the band starting at 5 m/s. h0 only when measured."""
    vg = gates["vel_fast_mps"] if lo >= 5.0 else gates["vel_mps"]
    r = {"vel_mps": err["vel_mps"] / vg, "h_cm": err["h_cm"] / gates["h_cm"],
         "cg_xy_cm": err["cg_xy_cm"] / gates["cg_xy_cm"], "mass_kg": err["mass_kg"] / gates["mass_kg"],
         "contact_acc": (1.0 - err["contact_acc"]) / max(1e-9, 1.0 - gates["contact_acc"]),
         "fn_frac": err["fn_frac"] / gates["fn_frac"], "mu": err["mu"] / gates["mu"]}
    if "h0_cm" in err:
        r["h0_cm"] = err["h0_cm"] / gates["h0_cm"]
    return r


class P2Gate:
    """CP 3.3 state machine. ``step(errors)`` once per iteration with the per-band median errors
    ``{band_tag: {gate: value}}`` (bands without data absent). Gates pass when every band with data passes
    every gate; ``streak`` counts consecutive passing iterations. The blend starts once ``streak >= 50`` and
    at least 300 P2 updates have run, then ramps linearly to 1 over 300 iterations. Not passed after
    ``give_up`` updates -> ``P2GatesNotMet``."""

    def __init__(self, gates: dict, bands, streak: int, min_warmup: int, blend_iters: int, give_up: int,
                 hold_factor: float) -> None:
        self.gates = dict(gates)
        self.bands = tuple(tuple(b) for b in bands)
        self.need_streak, self.min_warmup = int(streak), int(min_warmup)
        self.blend_iters, self.give_up, self.hold_factor = int(blend_iters), int(give_up), float(hold_factor)
        self.state = {"updates": 0, "streak": 0, "passed": False, "blend_start": -1, "blend": 0.0, "ok": False}
        self.ratios: dict[str, dict[str, float]] = {}
        self.errors: dict[str, dict[str, float]] = {}

    def lo_of(self, tag: str) -> float:
        for lo, hi in self.bands:
            if band_tag(lo, hi) == tag:
                return float(lo)
        raise KeyError(tag)

    def evaluate(self, errors: dict) -> bool:
        self.errors = errors
        self.ratios = {t: gate_ratios(e, self.gates, self.lo_of(t)) for t, e in errors.items()}
        return bool(errors) and all(v < 1.0 for r in self.ratios.values() for v in r.values())

    def worst(self) -> dict[str, float]:
        return {t: max(r.values()) for t, r in self.ratios.items()}

    def step(self, errors: dict) -> float:
        st = self.state
        st["updates"] += 1
        ok = self.evaluate(errors)
        st["ok"] = ok
        st["streak"] = st["streak"] + 1 if ok else 0
        if not st["passed"]:
            if st["streak"] >= self.need_streak and st["updates"] >= self.min_warmup:
                st["passed"] = True
                st["blend_start"] = st["updates"]
                print(f"[cg] P2 gates held {st['streak']} iterations after {st['updates']} updates: blend 0 -> 1 "
                      f"over {self.blend_iters} iterations starts", flush=True)
            elif st["updates"] >= self.give_up:
                raise P2GatesNotMet(self.diagnosis())
        if st["passed"]:
            st["blend"] = float(min(1.0, (st["updates"] - st["blend_start"]) / max(1, self.blend_iters)))
        return st["blend"]

    def hold(self) -> bool:
        """CP 3.3 item 4: some band more than ``hold_factor`` x a gate (the curriculum holds cap_x)."""
        return any(v > self.hold_factor for v in self.worst().values())

    def diagnosis(self) -> str:
        lines = [f"P2 gates not passed after {self.state['updates']} iterations (CP 3.3: stop and diagnose; "
                 f"the blend is never forced on). Median errors per speed band (ratio to gate, < 1 passes):"]
        if not self.errors:
            lines.append("  no speed band had data")
        for t, e in self.errors.items():
            r = self.ratios.get(t, {})
            lines.append(f"  {t} m/s: " + ", ".join(f"{k} {v:.3f} (x{r[k]:.2f})" for k, v in e.items() if k in r))
        return "\n".join(lines)

    def state_dict(self) -> dict:
        return dict(self.state)

    def load_state_dict(self, d: dict) -> None:
        self.state.update({k: d[k] for k in self.state if k in d})


def entropy_coef_at(it: int, schedule) -> float:
    """CP 11: linear from ``schedule[0]`` at iteration 0 to ``schedule[1]`` at ``schedule[2]``, then held."""
    a, b, n = schedule
    t = min(max(float(it) / float(n), 0.0), 1.0)
    return float(a + (b - a) * t)


# --------------------------------------------------------------------------- algorithm
class CgPPO(PredictorPPO):
    """PredictorPPO (P1) + supervised P2 + CP 3.3 gates / blend + CP 11 PPO settings (module docstring).

    Runner API: ``set_iteration(it)`` every iteration before ``update()``; ``bind_env(env)`` optional (else
    the symmetry extension's env is used); ``log_scalars`` (TensorBoard tag -> value) after each update;
    ``set_band_table(table)``; ``P2GatesNotMet`` propagates out of ``update()``."""

    _lr_floor: float = 0.0

    def __init__(self, actor, critic, storage, cg_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        C = curriculum_cfg()
        c = {"target_group": "cg_target", "learning_rate": 1e-3, "num_epochs": 2, "num_mini_batches": 8,
             "mu_weight": 0.25, "stat_momentum": 0.02, "min_band_samples": 50,
             "gates": dict(C.P2_GATES), "speed_bands": C.P2_SPEED_BANDS, "gate_streak": C.P2_GATE_STREAK,
             "min_warmup_iters": C.P2_MIN_WARMUP_ITERS, "blend_iters": C.P2_BLEND_ITERS,
             "give_up_iter": C.P2_GIVE_UP_ITER, "band_hold_factor": C.P2_BAND_HOLD_FACTOR,
             "entropy": C.ENTROPY, "lr_floor": C.LR_FLOOR,
             "std_floor_legs": C.STD_FLOOR_LEGS, "std_floor_wheels": C.STD_FLOOR_WHEELS, "std_floor_from": "S4",
             "critic_warmup_iters": 0,   # CP 14 warm start only (critic-only PPO); 0 from scratch
             **(cg_cfg or {})}
        self.ccfg = c
        self._stages = tuple(C.STAGES)
        raw = self._raw_actor
        if not hasattr(raw, "p2"):
            raise TypeError("CgPPO needs a CgPredictorWindowRNNModel actor")
        self.p2_optimizer = torch.optim.Adam(raw.p2.parameters(), lr=c["learning_rate"])
        self.gate = P2Gate(c["gates"], c["speed_bands"], c["gate_streak"], c["min_warmup_iters"], c["blend_iters"],
                           c["give_up_iter"], c["band_hold_factor"])
        self._lr_floor = float(c["lr_floor"])
        self.learning_rate = self.learning_rate  # apply the floor
        self._iteration = 0
        self._it_called = False
        self._last_errors: dict = {}
        self._bound_env = None
        self._h0_warned = False
        self.nan_counts = {"reward": 0, "grad_skip": 0, "restore": 0, "p2_skip": 0}
        self.log_scalars: dict[str, float] = {}
        raw.derived.alpha.fill_(self.gate.state["blend"])
        if self.symmetry is not None and self.symmetry.use_data_augmentation and self._env() is not None:
            mod = sys.modules[self.symmetry.data_augmentation_func.__module__]
            if hasattr(mod, "build_tables"):  # an observation term without a mirror rule fails here, at startup
                mod.build_tables(self.symmetry.env, self.device)
        self._install_step_guard()
        self.set_iteration(0)
        self._it_called = False
        print(f"[INFO] CgPPO: from scratch, P1 / P2 / PPO train from iteration 0; P2 blend after "
              f"{c['gate_streak']} passing iterations (>= {c['min_warmup_iters']}), over {c['blend_iters']}; "
              f"stop at {c['give_up_iter']} if not passed. Entropy {c['entropy']}, LR floor {self._lr_floor:g}.",
              flush=True)

    # ---------------------------------------------------------------- learning rate floor (D7)
    @property
    def learning_rate(self) -> float:
        return self._lr

    @learning_rate.setter
    def learning_rate(self, v: float) -> None:
        self._lr = max(float(v), self._lr_floor)

    # ---------------------------------------------------------------- runner hooks
    def set_iteration(self, it: int) -> None:
        """Entropy coefficient (CP 11) and std limits for training iteration ``it``. The runner calls it every
        iteration before ``update()``; without the call the iteration advances by one per update."""
        self._iteration = int(it)
        self._it_called = True
        self.entropy_coef = entropy_coef_at(it, self.ccfg["entropy"])
        self._apply_std_limits()

    def bind_env(self, env) -> None:
        self._bound_env = env

    def set_band_table(self, table: dict) -> None:
        self._raw_actor.set_band_table(table)

    def _env(self):
        e = self._bound_env
        if e is None and self.symmetry is not None:
            e = getattr(self.symmetry, "env", None)
        return getattr(e, "unwrapped", e)

    def _curr(self) -> dict | None:
        env = self._env()
        if env is None:
            return None
        st = getattr(env, "_xt_speed_curr", None)
        if st is not None:
            return st
        from xterra_loco.mjlab.tasks.velocity.mdp import xt_state

        return xt_state.curr(env)

    # ---------------------------------------------------------------- action noise (CP 11)
    def _dist(self):
        d = getattr(self._raw_actor, "distribution", None)
        return d if isinstance(d, GroupGaussianDistribution) else None

    def _apply_std_limits(self) -> None:
        d = self._dist()
        if d is None:
            return
        cur = self._curr()
        stage = str(cur.get("stage", self._stages[0])) if cur is not None else self._stages[0]
        frm = self.ccfg["std_floor_from"]
        on = stage in self._stages and self._stages.index(stage) >= self._stages.index(frm)
        if on:
            d.set_floors(self.ccfg["std_floor_legs"], self.ccfg["std_floor_wheels"])
        else:
            d.set_floors(1e-6, 1e-6)

    # ---------------------------------------------------------------- NaN guard
    def _install_step_guard(self) -> None:
        opt = self.optimizer
        orig = opt.step

        def guarded(*a, **k):
            gs = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
            if gs and not bool(torch.isfinite(torch.stack(torch._foreach_norm(gs))).all()):
                opt.zero_grad(set_to_none=True)
                self.nan_counts["grad_skip"] += 1
                return None
            out = orig(*a, **k)
            d = self._dist()
            if d is not None:
                d.project_()
            return out

        opt.step = guarded

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        bad = ~torch.isfinite(rewards)
        if bool(bad.any()):
            self.nan_counts["reward"] += int(bad.sum())
            rewards = torch.where(bad, torch.zeros_like(rewards), rewards)
        super().process_env_step(obs, rewards, dones, extras)

    def _snapshot(self) -> dict:
        return {"actor": {k: v.detach().clone() for k, v in self._raw_actor.state_dict().items()},
                "critic": {k: v.detach().clone() for k, v in self._raw_critic.state_dict().items()},
                "opt": copy.deepcopy(self.optimizer.state_dict()), "lr": self.learning_rate}

    def _params_finite(self) -> bool:
        ps = [p.detach() for p in list(self._raw_actor.parameters()) + list(self._raw_critic.parameters())]
        return bool(torch.isfinite(torch.stack(torch._foreach_norm(ps))).all())

    def _restore(self, snap: dict) -> None:
        self._raw_actor.load_state_dict(snap["actor"])
        self._raw_critic.load_state_dict(snap["critic"])
        self.optimizer.load_state_dict(snap["opt"])
        self.learning_rate = snap["lr"]
        self.nan_counts["restore"] += 1
        print("[cg] NaN guard: non-finite parameters after the PPO update; update discarded", flush=True)

    # ---------------------------------------------------------------- checkpoint (CP 14)
    def save(self) -> dict:
        d = super().save()
        d["p2_optimizer_state_dict"] = self.p2_optimizer.state_dict()
        d["p2_gate"] = self.gate.state_dict()
        d["cg_ppo"] = {"iteration": self._iteration, "learning_rate": self.learning_rate,
                       "entropy_coef": self.entropy_coef, "nan_counts": dict(self.nan_counts),
                       "band_table": self._raw_actor.band_table()}
        return d

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        out = super().load(loaded_dict, load_cfg, strict)
        if "p2_optimizer_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("optimizer", True)):
            self.p2_optimizer.load_state_dict(loaded_dict["p2_optimizer_state_dict"])
        resume = load_cfg is None or load_cfg.get("iteration", True)
        if resume and "p2_gate" in loaded_dict:
            self.gate.load_state_dict(loaded_dict["p2_gate"])
            self._raw_actor.derived.alpha.fill_(float(self.gate.state["blend"]))
            cp = loaded_dict.get("cg_ppo") or {}
            if cp.get("iteration") is not None:
                self.set_iteration(int(cp["iteration"]))
            if cp.get("learning_rate") is not None and (load_cfg is None or load_cfg.get("optimizer", True)):
                self.learning_rate = float(cp["learning_rate"])
            print(f"[INFO] CgPPO: resumed P2 gate {self.gate.state}, iteration {self._iteration}", flush=True)
        self._publish()
        return out

    # ---------------------------------------------------------------- state -> curriculum
    def _publish(self) -> None:
        st = self.gate.state
        cur = self._curr()
        if cur is not None:
            cur["p2_streak"] = int(st["streak"])
            cur["p2_blend"] = float(st["blend"])
            cur["p2_passed"] = bool(st["passed"])
            cur["p2_gates_ok"] = bool(st["ok"])
            cur["p2_errors"] = {t: dict(e) for t, e in self.gate.errors.items()}
            cur["p2_ratio"] = self.gate.worst()
            cur["p2_hold"] = bool(st["passed"] and self.gate.hold())
        env = self._env()
        if env is not None:  # read by the old one-shot curriculum (mdp/curriculums.py) until it is replaced
            env._xt_speed_cg = {"alpha": float(st["blend"]),
                                "alpha_on_at": int(st["blend_start"]) if st["passed"] else -1}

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
        for t in range(T):
            f, c, Fh, up = fU[:, t:t + Fr], cU[:, t:t + Fr], FU[:, t:t + Fr], uU[:, t:t + Fr]
            pk = pack_physics(f, ph.window_stage(f, c, Fh, up), c[:, -1], Fh[:, -1], up[:, -1])
            bad = ~ok[t]
            if bool(bad.any()):
                pk[bad] = pack_physics(*ph(seq_of(t)[bad]))
            out[t] = pk.half()
        return out

    def _mirror_actor(self, x: torch.Tensor) -> torch.Tensor:
        mod = sys.modules[self.symmetry.data_augmentation_func.__module__]
        return mod.mirror_obs_group(self.symmetry.env, "actor", x)

    @torch.no_grad()
    def _precompute_physics(self) -> None:
        obs = self.storage.observations
        xa = obs["actor"]
        obs["cgp"] = self._phys_rollout(xa)
        if self.symmetry is not None and self.symmetry.use_data_augmentation:
            T = xa.shape[0]
            xm = torch.empty_like(xa)
            for t in range(T):
                xm[t] = self._mirror_actor(xa[t])
            obs["cgp_m"] = self._phys_rollout(xm)
            obs["cgh_m"] = self._head_rollout({"actor": xm, "cgp": obs["cgp_m"]})
            del xm
        obs["cgh"] = self._head_rollout({"actor": xa, "cgp": obs["cgp"]})
        if xa.is_cuda:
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

    def _tick(self) -> float:
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def update(self) -> dict[str, float]:
        prof = {}
        t0 = self._tick()
        self._it += 1
        if not self._it_called:
            self.set_iteration(self._iteration)
        self.learning_rate = self.learning_rate
        for g in self.optimizer.param_groups:
            g["lr"] = self.learning_rate
        self._apply_std_limits()
        st = self.storage
        for name in ("advantages", "returns", "values"):  # NaN guard: a non-finite target never reaches the loss
            t = getattr(st, name, None)
            if t is not None and not bool(torch.isfinite(t).all()):
                self.nan_counts["reward"] += int((~torch.isfinite(t)).sum())
                t.copy_(torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0))
        self._precompute_physics()
        t1 = self._tick()
        prof["prof_precompute_s"] = t1 - t0
        clear = st.clear
        st.clear = lambda: None
        frozen = []
        critic_only = self.gate.state["updates"] < int(self.ccfg["critic_warmup_iters"])
        lr = self.learning_rate
        if critic_only:  # CP 14 warm start: actor frozen (estimators train separately), learning rate held
            for n, p in self._raw_actor.named_parameters():
                if not n.startswith(("predictor.", "p2.")) and p.requires_grad:
                    p.requires_grad_(False)
                    frozen.append(p)
        snap = self._snapshot()
        skips0 = self.nan_counts["grad_skip"]
        try:
            loss_dict = PPO.update(self)
        finally:
            st.clear = clear
            for p in frozen:
                p.requires_grad_(True)
            if critic_only:
                self.learning_rate = lr
                for g in self.optimizer.param_groups:
                    g["lr"] = lr
        if not self._params_finite():
            self._restore(snap)
        del snap
        t2 = self._tick()
        prof["prof_ppo_s"] = t2 - t1
        loss_dict.update(self._update_predictor())  # P1, own optimizer
        t3 = self._tick()
        prof["prof_p1_s"] = t3 - t2
        p2 = self._update_p2()
        loss_dict.update(p2)
        t4 = self._tick()
        prof["prof_p2_s"] = t4 - t3
        self._drop_physics()
        st.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t5 = self._tick()
        prof["prof_update_total_s"] = t5 - t0
        loss_dict.update(prof)
        try:
            blend = self.gate.step(self._last_errors)
        finally:
            self._raw_actor.derived.alpha.fill_(float(self.gate.state["blend"]))
            self._publish()
        self._iteration += 1
        self._it_called = False
        legs, wheels = self._dist().group_std() if self._dist() is not None else (float("nan"), float("nan"))
        gs = self.gate.state
        loss_dict.update({"cg_streak": float(gs["streak"]), "cg_p2_alpha": float(blend),
                          "cg_gates_ok": 1.0 if gs["ok"] else 0.0, "cg_passed": 1.0 if gs["passed"] else 0.0,
                          "std_legs": legs, "std_wheels": wheels, "entropy_coef": float(self.entropy_coef),
                          "nonfinite_update_skips": float(self.nan_counts["grad_skip"] - skips0),
                          "nonfinite_restores": float(self.nan_counts["restore"]),
                          "nonfinite_rewards": float(self.nan_counts["reward"])})
        self.log_scalars = {"Policy/std_legs": legs, "Policy/std_wheels": wheels,
                            "Policy/entropy_coef": float(self.entropy_coef),
                            "Policy/learning_rate": float(self.learning_rate),
                            "P2/blend": float(blend), "P2/streak": float(gs["streak"]),
                            "P2/gates_ok": 1.0 if gs["ok"] else 0.0, "P2/passed": 1.0 if gs["passed"] else 0.0,
                            "P2/hold": 1.0 if (gs["passed"] and self.gate.hold()) else 0.0}
        for t, e in self.gate.errors.items():
            for k, v in e.items():
                self.log_scalars[f"P2/{t}/{k}"] = float(v)
        for t, r in self.gate.worst().items():
            self.log_scalars[f"P2/{t}/worst_ratio"] = float(r)
        return loss_dict

    # ---------------------------------------------------------------- P2
    def _label_width(self, lab: torch.Tensor) -> bool:
        """True when the label carries h0 (25 columns, D11); a 24-wide v2 label skips h0 (logged once)."""
        w = int(lab.shape[-1])
        if w == N_P2:
            return True
        if w == N_P2_V2:
            if not self._h0_warned:
                print("[cg] cg_target has 24 columns (no h0): the P2 h0 loss and gate are skipped and Layer C "
                      "uses the band table alone until the env appends h0 (D11)", flush=True)
                self._h0_warned = True
            return False
        raise ValueError(f"cg_target has {w} columns; expected {N_P2} (with h0) or {N_P2_V2}")

    @torch.no_grad()
    def _p2_stats(self, x: torch.Tensor, tgt: torch.Tensor, n: int) -> None:
        p = self._raw_actor.p2
        k = float(p.stats_ready) + 1.0
        m = max(1.0 / k, self.ccfg["stat_momentum"])
        flat = x.reshape(-1, x.shape[-1])
        p.in_mean.lerp_(flat.mean(0), m)
        p.in_std.lerp_(flat.std(0).clamp(min=1e-2), m)
        p.tgt_mean[:n].lerp_(tgt[:, :n].mean(0), m)
        p.tgt_std[:n].lerp_(tgt[:, :n].std(0), m)
        floor = torch.full_like(p.tgt_std, 0.05)
        floor[3:15] = 2.0  # forces (N)
        p.tgt_std.copy_(torch.maximum(p.tgt_std, floor))
        p.tgt_mean[CONTACT_SL] = 0.0
        p.tgt_std[CONTACT_SL] = 1.0
        p.stats_ready.add_(1.0)

    def _targets(self, label, feats_new, window, have_h0: bool):
        """Targets (25): residuals on Layer A's newest-frame values, CG height, mu, h0 (absolute)."""
        v_odo = feats_new[:, 53:56] * 10.0
        fscale = self._raw_actor.physics.m0 * 9.81 / 4.0
        F_w = feats_new[:, 37:49] * fscale
        m_hat = window[:, 0:1] * 40.0
        cop = window[:, 1:3] * 0.3
        h0 = label[:, H0_COL:H0_COL + 1] if have_h0 else torch.zeros_like(label[:, :1])
        return torch.cat([label[:, 0:3] - v_odo, label[:, 3:15] - F_w, label[:, 15:19], label[:, 19:20] - m_hat,
                          label[:, 20:22] - cop, label[:, 22:23], label[:, 23:24], h0], dim=1)

    def _p2_loss(self, z, lv, tgt, logit_a, contact, have_h0: bool):
        p = self._raw_actor.p2
        tn = (tgt - p.tgt_mean) / p.tgt_std
        nll_idx = list(P2_NLL)
        mse_idx = [i for i in range(N_P2) if i not in nll_idx and not (15 <= i < 19) and (i != H0_COL or have_h0)]
        se = (z - tn) ** 2
        w = torch.ones_like(se)  # forces only where the wheel touches the ground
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
        have_h0 = False
        for batch in self.storage.mini_batch_generator(self.ccfg["num_mini_batches"], self.ccfg["num_epochs"]):
            obs = batch.observations
            if self.symmetry is not None and self.symmetry.use_data_augmentation:
                obs, _ = self.symmetry.data_augmentation_func(env=self.symmetry.env, obs=obs, actions=None)
            have_h0 = self._label_width(obs[g])
            seq = raw._seq(obs)
            with torch.no_grad():
                feats, window, c, F, up = raw.physics_of(obs, seq)
                tgt = self._targets(obs[g], feats[:, -1], window, have_h0)
                pa = feats[:, -1, 49:53].clamp(1e-4, 1 - 1e-4)
                logit_a = torch.log(pa / (1 - pa))
                contact = obs[g][:, 15:19].clamp(0, 1)
            x = torch.cat([seq, feats], dim=-1)
            if first:
                self._p2_stats(x, tgt, N_P2 if have_h0 else N_P2_V2)
                first = False
            z, lv = raw.p2(x, window)
            loss, mse, nll, bce = self._p2_loss(z, lv, tgt, logit_a, contact, have_h0)
            self.p2_optimizer.zero_grad()
            if not bool(torch.isfinite(loss)):
                self.nan_counts["p2_skip"] += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(raw.p2.parameters(), self.max_grad_norm)
            self.p2_optimizer.step()
            tot += loss.item()
            n += 1
        if have_h0:
            raw.derived.h0_valid.fill_(1.0)
        out = {"cg_p2_loss": tot / max(n, 1), "cg_p2_nonfinite_skips": float(self.nan_counts["p2_skip"])}
        self._last_errors = {}
        if obs is not None:
            self._last_errors = self.p2_errors(obs, have_h0)
            for t, e in self._last_errors.items():
                out.update({f"cg_{k}_{t}": v for k, v in e.items()})
        return out

    @torch.no_grad()
    def p2_errors(self, obs, have_h0: bool | None = None) -> dict[str, dict[str, float]]:
        """Median errors of the corrected (Layer A + P2) estimates against the true labels, per speed band
        (``P2_SPEED_BANDS`` by |true v_x|; the top band also takes anything faster). Bands with fewer than
        ``min_band_samples`` samples are absent."""
        raw = self._raw_actor
        lab = obs[self.ccfg["target_group"]]
        if have_h0 is None:
            have_h0 = self._label_width(lab)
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
        h, mu, h0 = ph[:, 22], ph[:, 23], ph[:, H0_COL]
        speed = lab[:, 0].abs()
        bands = self.ccfg["speed_bands"]
        out = {}
        for i, (lo, hi) in enumerate(bands):
            top = i == len(bands) - 1
            m = (speed >= lo) & ((speed < hi) | torch.tensor(top, device=speed.device))
            if int(m.sum()) < int(self.ccfg["min_band_samples"]):
                continue
            fn_true = lab[m, 3:15].reshape(-1, 4, 3)[..., 0]
            fn_est = Fc[m].reshape(-1, 4, 3)[..., 0]
            acc, chatter, efn = contact_force_scores(cont[m], lab[m, 15:19], fn_est, fn_true, fscale)
            e = {"vel_mps": float((v[m] - lab[m, 0:3]).norm(dim=1).median()),
                 "h_cm": float((h[m] - lab[m, 22]).abs().median()) * 100.0,
                 "cg_xy_cm": float((cg[m] - lab[m, 20:22]).norm(dim=1).median()) * 100.0,
                 "mass_kg": float((mass[m] - lab[m, 19]).abs().median()),
                 "contact_acc": acc, "fn_frac": efn,
                 "mu": float((mu[m] - lab[m, 23]).abs().median())}
            if have_h0:
                e["h0_cm"] = float((h0[m] - lab[m, H0_COL]).abs().median()) * 100.0
            e["chatter"] = chatter
            e["n"] = float(m.sum())
            out[band_tag(lo, hi)] = e
        return out
