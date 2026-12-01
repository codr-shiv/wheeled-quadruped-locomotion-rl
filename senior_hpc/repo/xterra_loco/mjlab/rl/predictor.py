"""50-frame CNN predictor in front of the window-LSTM actor (task ``...-TwoFold-Skate10P``).

Design (discussed with the user 2026-11-14, ``IMPLEMENTATION_GUIDE.md`` section 19):

* The actor input is ``frames`` (50) x 60, term-major, oldest first (xTerra's
  evaluator builds it from ``deploy.yaml`` ``history_size``).
* The LSTM reads only the NEWEST ``lstm_frames`` (6) frames, exactly what it
  read in run 14 / Skate10, so a loaded checkpoint acts identically.
* A temporal CNN (``TemporalPredictor``) reads all 50 frames (1 s, ~3 strides)
  and predicts, in physical units:
    body velocity 3, payload descriptor 8 (added mass, system mass, COM xyz,
    principal moments), wheel contact probability 4, wheel friction 1,
  plus a log-variance (confidence) for the COM xyz and the friction.
* The actor head reads ``[LSTM summary 128, newest frame 60, predictions 20]``.
  The predictions are DETACHED: PPO learns how to use them, only the supervised
  loss shapes them, so a COM stays a COM (and can be checked in MuJoCo against
  the payload actually placed). The actor is trained on the PREDICTED values,
  never the true ones, so it learns how far to trust each.
* Loading a checkpoint without a predictor (run 14's 10,100 or a Skate10
  checkpoint) copies the LSTM and head and gives the 20 prediction inputs ZERO
  weights (a Skate10 head's old estimate columns are zeroed too, the predictor
  replaces that estimator): the policy is unchanged at the first step.
* ``PredictorPPO`` trains the predictor every iteration (own Adam, mirrored
  batch, per-output normalisation so velocity cannot dominate, cross-entropy for
  contact, Gaussian NLL for the outputs with a confidence, friction at a quarter
  weight) and can hold the policy FROZEN for ``warmup_iters`` iterations, so the
  predictor is accurate before the actor starts reading it.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

from .. import _fast

from .window_rnn import DHAV1W_TERM_DIMS, WindowRNNModel, term_major_to_frames

# Prediction layout (physical units), 16 values:
#   0:3 body velocity (m/s, base frame)   3:11 payload descriptor (observations.payload_system_privileged)
#   11:15 wheel contact (FL, FR, RL, RR)   15 wheel friction coefficient
N_PRED = 16
VEL = (0, 1, 2)
PAYLOAD = tuple(range(3, 11))
COM = (5, 6, 7)  # payload descriptor [2:5] = system COM / (0.30, 0.20, 0.25)
CONTACT = (11, 12, 13, 14)
FRICTION = (15,)
NLL_DIMS = COM + FRICTION  # outputs that also predict a log-variance
MSE_DIMS = tuple(i for i in range(N_PRED) if i not in NLL_DIMS + CONTACT)
HEAD_DIM = N_PRED + len(NLL_DIMS)  # 20 inputs to the actor head
COM_NORM = (0.30, 0.20, 0.25)
LOGVAR_RANGE = (-6.0, 4.0)
# Wheel slots of joint_pos inside one 60-d frame (heading error since Skate10).
FRAME_WHEEL_COLS = (12, 16, 20, 24)


# --------------------------------------------------------------------------- #
# Engineered features (optional; computed from the history inside final.pt)    #
# --------------------------------------------------------------------------- #
class HistoryFeatures(nn.Module):
    """Fixed features of the 50-frame history, appended after the convolutions.

    ``mode`` 0: none (default). 1: "basic" (44 values): rotation integrated over
    the window (gyro sum x dt), mean tilt (gravity), mean joint velocity, and
    5-frame differences of gyro, gravity and joint velocity (smoothed slopes,
    not raw derivatives, which multiply sensor noise ~50x). Frame layout:
    command 0:3, gyro 3:6 (x0.25), gravity 6:9, joint_pos 9:25,
    joint_vel 25:41 (x0.05), actions 41:57, pose 57:60. Add your own here;
    keep it TorchScript-able and change ``dim`` accordingly.
    """

    def __init__(self, mode: int = 0) -> None:
        super().__init__()
        self.mode = int(mode)
        self.dim = {0: 0, 1: 44}[self.mode]

    def forward(self, seq: torch.Tensor) -> torch.Tensor:  # seq (B, T, 60)
        if self.mode == 0:
            return seq.new_zeros(seq.shape[0], 0)
        gyro = seq[:, :, 3:6]
        grav = seq[:, :, 6:9]
        jvel = seq[:, :, 25:41]
        return torch.cat([
            gyro.sum(dim=1) * 0.02,
            grav.mean(dim=1),
            jvel.mean(dim=1),
            gyro[:, -1] - gyro[:, -6],
            grav[:, -1] - grav[:, -6],
            jvel[:, -1] - jvel[:, -6],
        ], dim=1)


class TemporalPredictor(nn.Module):
    """1-D CNN over (time x 60 channels) -> 16 normalised means + 4 log-variances."""

    def __init__(self, frames: int = 50, frame_dim: int = 60, channels: int = 64,
                 hidden: tuple[int, ...] = (256, 128), features: int = 0) -> None:
        super().__init__()
        self.frames = int(frames)
        self.n_pred: int = N_PRED
        self.lv_lo: float = LOGVAR_RANGE[0]
        self.lv_hi: float = LOGVAR_RANGE[1]
        self.conv = nn.Sequential(
            nn.Conv1d(frame_dim, channels, 5, stride=2), nn.ELU(),
            nn.Conv1d(channels, channels, 5, stride=2), nn.ELU(),
            nn.Conv1d(channels, channels, 3, stride=2), nn.ELU(),
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, frame_dim, self.frames)).numel()
        self.features = HistoryFeatures(features)
        layers: list[nn.Module] = []
        d = flat + self.features.dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, N_PRED + len(NLL_DIMS)))
        self.mlp = nn.Sequential(*layers)
        # Running statistics (EMA, updated by PredictorPPO): input channels and targets.
        self.register_buffer("in_mean", torch.zeros(frame_dim))
        self.register_buffer("in_std", torch.ones(frame_dim))
        self.register_buffer("tgt_mean", torch.zeros(N_PRED))
        self.register_buffer("tgt_std", torch.ones(N_PRED))
        self.register_buffer("stats_ready", torch.zeros(1))
        self.register_buffer("contact_idx", torch.tensor(CONTACT, dtype=torch.long))
        self.register_buffer("nll_idx", torch.tensor(NLL_DIMS, dtype=torch.long))

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """seq (B, T, 60) -> (z: normalised means (B, 16), logvar (B, 4))."""
        x = (seq - self.in_mean) / self.in_std
        h = self.conv(x.transpose(1, 2)).flatten(1)
        h = torch.cat([h, self.features(seq)], dim=1)
        o = self.mlp(h)
        lv = torch.clamp(o[:, self.n_pred:], self.lv_lo, self.lv_hi)
        return o[:, :self.n_pred], lv

    def head_inputs(self, z: torch.Tensor, lv: torch.Tensor) -> torch.Tensor:
        """Physical predictions for the actor head: (B, 20)."""
        phys = self.tgt_mean + self.tgt_std * z
        prob = torch.sigmoid(z[:, self.contact_idx])
        phys = phys.clone()
        phys[:, self.contact_idx] = prob
        return torch.cat([phys, lv], dim=1)


def frames_to_term_major(seq: torch.Tensor, term_dims: list[int]) -> torch.Tensor:
    """Inverse of ``term_major_to_frames``: (B, T, sum dims) -> (B, T * sum dims)."""
    out = []
    o = 0
    for d in term_dims:
        out.append(seq[:, :, o:o + d].reshape(seq.shape[0], -1))
        o += d
    return torch.cat(out, dim=1)


# --------------------------------------------------------------------------- #
# Actor                                                                        #
# --------------------------------------------------------------------------- #
class PredictorWindowRNNModel(WindowRNNModel):
    """LSTM over the newest 6 frames + CNN predictor over all 50; see module docstring."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, lstm_frames: int = 6,
                 predictor_channels: int = 64, predictor_hidden: tuple[int, ...] = (256, 128),
                 predictor_features: int = 0, **kwargs) -> None:
        self._lstm_frames = int(lstm_frames)
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.predictor = TemporalPredictor(self._frames, self._frame_dim, predictor_channels,
                                           tuple(predictor_hidden), predictor_features)
        self.last_pred: torch.Tensor | None = None

    def _get_latent_dim(self) -> int:
        return self._rnn_hidden + self._frame_dim + HEAD_DIM

    def _seq(self, obs) -> torch.Tensor:
        x = self.obs_normalizer(torch.cat([obs[g] for g in self.obs_groups], dim=-1))
        return term_major_to_frames(x, self._term_dims, self._frames)

    def predict(self, obs) -> tuple[torch.Tensor, torch.Tensor]:
        """(z, logvar) WITH gradient, for the supervised update."""
        return self.predictor(self._seq(obs))

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        seq = self._seq(obs)
        out = self.rnn(seq[:, -self._lstm_frames:])[0]
        z, lv = self.predictor(seq)
        est = self.predictor.head_inputs(z, lv).detach()
        self.last_pred = est
        return torch.cat((out[:, -1], seq[:, -1], est), dim=-1)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        if not any(k.startswith("predictor.") for k in sd):
            own = self.state_dict()
            w = sd["mlp.0.weight"]
            base = self._rnn_hidden + self._frame_dim  # LSTM summary + newest frame
            head = own["mlp.0.weight"].new_zeros(own["mlp.0.weight"].shape)
            head[:, :base] = w[:, :base]  # any old estimate columns are dropped (= 0)
            had_estimator = any(k.startswith("estimator.") for k in sd)
            if not had_estimator:  # run-14 era: wheel slots only ever saw zeros
                head[:, [self._rnn_hidden + c for c in FRAME_WHEEL_COLS]] = 0.0
                ih = sd["rnn.weight_ih_l0"].clone()
                ih[:, list(FRAME_WHEEL_COLS)] = 0.0
                sd["rnn.weight_ih_l0"] = ih
            sd["mlp.0.weight"] = head
            sd = {k: v for k, v in sd.items() if not k.startswith("estimator.")}
            for k, v in own.items():
                if k.startswith("predictor."):
                    sd[k] = v
            print(f"[INFO] PredictorWindowRNNModel: donor head {tuple(w.shape)} -> {tuple(head.shape)} "
                  f"(prediction columns = 0{', wheel-slot weights zeroed' if not had_estimator else ''}); "
                  "predictor starts fresh")
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def load_predictor_from(self, path: str) -> None:
        """Plug a trained predictor (e.g. from the warm-up) into this actor."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = {k[len("predictor."):]: v for k, v in ck["actor_state_dict"].items() if k.startswith("predictor.")}
        if not sd:
            raise SystemExit(f"[ERROR] {path} has no predictor.* weights")
        self.predictor.load_state_dict(sd)
        print(f"[INFO] predictor weights + statistics loaded from {path}")

    def as_jit(self) -> nn.Module:
        det = self.distribution.as_deterministic_output_module() if self.distribution is not None else nn.Identity()
        return TorchPredictorActor(copy.deepcopy(self.rnn), copy.deepcopy(self.mlp), copy.deepcopy(self.predictor),
                                   det, copy.deepcopy(self.obs_normalizer), self._term_dims, self._frames,
                                   self._lstm_frames)


class TorchPredictorActor(nn.Module):
    """TorchScript-ready deterministic actor: (B, frames*60) -> (B, 16); ``predict`` exposes the estimates."""

    def __init__(self, rnn, mlp, predictor, deterministic_output=None, obs_normalizer=None,
                 term_dims=DHAV1W_TERM_DIMS, frames: int = 50, lstm_frames: int = 6) -> None:
        super().__init__()
        self.obs_normalizer = obs_normalizer if obs_normalizer is not None else nn.Identity()
        self.rnn = rnn
        self.mlp = mlp
        self.predictor = predictor
        self.deterministic_output = deterministic_output if deterministic_output is not None else nn.Identity()
        self.term_dims: list[int] = [int(d) for d in term_dims]
        self.frames: int = int(frames)
        self.lstm_frames: int = int(lstm_frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.obs_normalizer(x)
        seq = term_major_to_frames(x, self.term_dims, self.frames)
        out = self.rnn(seq[:, -self.lstm_frames:])[0]
        z, lv = self.predictor(seq)
        est = self.predictor.head_inputs(z, lv)
        return self.deterministic_output(self.mlp(torch.cat((out[:, -1], seq[:, -1], est), dim=-1)))

    @torch.jit.export
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Physical predictions (B, 20): vel 3, payload 8, contact prob 4, friction 1, logvar 4."""
        seq = term_major_to_frames(self.obs_normalizer(x), self.term_dims, self.frames)
        z, lv = self.predictor(seq)
        return self.predictor.head_inputs(z, lv)

    @torch.jit.export
    def reset(self) -> None:
        pass


# --------------------------------------------------------------------------- #
# Algorithm                                                                    #
# --------------------------------------------------------------------------- #
def predictor_loss(z, lv, target, tgt_mean, tgt_std, friction_weight: float = 0.25):
    """Per-output normalised loss. Returns (total, parts dict)."""
    tn = (target - tgt_mean) / tgt_std
    mse = ((z[:, list(MSE_DIMS)] - tn[:, list(MSE_DIMS)]) ** 2).mean()
    nll_t = tn[:, list(NLL_DIMS)]
    nll = 0.5 * (lv + (z[:, list(NLL_DIMS)] - nll_t) ** 2 * torch.exp(-lv))
    w = torch.ones(len(NLL_DIMS), device=z.device)
    w[-1] = friction_weight
    nll = (nll * w).mean()
    bce = nn.functional.binary_cross_entropy_with_logits(z[:, list(CONTACT)], target[:, list(CONTACT)].clamp(0, 1))
    return mse + nll + bce, {"mse": mse.detach(), "nll": nll.detach(), "bce": bce.detach()}


class PredictorPPO(PPO):
    """PPO + supervised training of the CNN predictor; optional frozen-policy warm-up."""

    def __init__(self, actor, critic, storage, predictor_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        import os

        cfg = {"target_group": "est_target", "learning_rate": 1e-3, "num_epochs": 2, "num_mini_batches": 4,
               "warmup_iters": 0, "friction_weight": 0.25, "stat_momentum": 0.02,
               "target_std_floor": 0.05, **(predictor_cfg or {})}
        if os.environ.get("XTERRA_PREDICTOR_WARMUP"):
            cfg["warmup_iters"] = int(os.environ["XTERRA_PREDICTOR_WARMUP"])
        self.pcfg = cfg
        self._it = 0
        raw = self._raw_actor
        if not hasattr(raw, "predictor"):
            raise TypeError("PredictorPPO needs a PredictorWindowRNNModel actor")
        self.pred_optimizer = torch.optim.Adam(raw.predictor.parameters(), lr=cfg["learning_rate"])
        if cfg["warmup_iters"] > 0:
            print(f"[INFO] predictor warm-up: policy and critic FROZEN for {cfg['warmup_iters']} iterations")
        # Logged-only mirror loss: compute once per update (see estimator.EstimatorPPO).
        if self.symmetry is not None and not self.symmetry.use_mirror_loss:
            real = self.symmetry.compute_loss
            state = {"n": 0, "v": None}
            per_update = self.num_learning_epochs * self.num_mini_batches

            def cached(actor, batch, original_batch_size):
                if state["n"] % per_update == 0 or state["v"] is None:
                    state["v"] = real(actor, batch, original_batch_size)
                state["n"] += 1
                return state["v"]

            self.symmetry.compute_loss = cached

    def save(self) -> dict:
        d = super().save()
        d["predictor_optimizer_state_dict"] = self.pred_optimizer.state_dict()
        return d

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        out = super().load(loaded_dict, load_cfg, strict)
        if "predictor_optimizer_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("optimizer", True)):
            self.pred_optimizer.load_state_dict(loaded_dict["predictor_optimizer_state_dict"])
        return out

    def update(self) -> dict[str, float]:
        self._it += 1
        warm = self._it <= self.pcfg["warmup_iters"]
        if warm:
            loss_dict = {"warmup": 1.0}
        else:
            clear = self.storage.clear
            self.storage.clear = lambda: None
            try:
                loss_dict = super().update()
            finally:
                self.storage.clear = clear
            loss_dict["warmup"] = 0.0
        loss_dict.update(self._update_predictor())
        self.storage.clear()
        return loss_dict

    # ---------------------------------------------------------------- multi-GPU
    # rsl_rl's PPO.update averages the actor/critic gradients across GPUs, but the
    # supervised estimators below have their own optimizers and running statistics.
    # Without these two helpers every GPU would train its own, diverging estimator.
    def _dist_mean_grads(self, params) -> None:
        """Average the gradients of ``params`` across GPUs (no-op on one GPU)."""
        if not self.is_multi_gpu:
            return
        ps = [p for p in params if p.grad is not None]
        if not ps:
            return
        flat = torch.cat([p.grad.reshape(-1) for p in ps])
        torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
        flat /= self.gpu_world_size
        off = 0
        for p in ps:
            n = p.numel()
            p.grad.copy_(flat[off:off + n].view_as(p.grad))
            off += n

    @torch.no_grad()
    def _dist_mean_buffers(self, module) -> None:
        """Average the floating-point buffers (running statistics) of ``module`` across GPUs."""
        if not self.is_multi_gpu:
            return
        for b in module.buffers():
            if b.is_floating_point():
                torch.distributed.all_reduce(b, op=torch.distributed.ReduceOp.SUM)
                b /= self.gpu_world_size

    @torch.no_grad()
    def _update_stats(self, raw, obs) -> None:
        p = raw.predictor
        seq = raw._seq(obs)
        tgt = obs[self.pcfg["target_group"]]
        # Running AVERAGE over the first updates (m = 1/k), then a slow EMA. A
        # first batch can be unrepresentative: at a resume the payload is not
        # re-drawn yet, which collapsed the payload scales to ~0 and blew the
        # normalised loss up to ~240 (14 Nov warm-up, first attempt).
        k = float(p.stats_ready) + 1.0
        m = max(1.0 / k, self.pcfg["stat_momentum"])
        flat = seq.reshape(-1, seq.shape[-1])
        p.in_mean.lerp_(flat.mean(0), m)
        p.in_std.lerp_(flat.std(0).clamp(min=1e-2), m)
        p.tgt_mean.lerp_(tgt.mean(0), m)
        p.tgt_std.lerp_(tgt.std(0), m)
        p.tgt_std.clamp_(min=self.pcfg["target_std_floor"])
        p.tgt_mean[list(CONTACT)] = 0.0  # contacts are logits, not normalised
        p.tgt_std[list(CONTACT)] = 1.0
        p.stats_ready.add_(1.0)

    def _update_predictor(self) -> dict[str, float]:
        raw = self._raw_actor
        g = self.pcfg["target_group"]
        tot, n, parts = 0.0, 0, {"mse": 0.0, "nll": 0.0, "bce": 0.0}
        first = True
        for batch in self.storage.mini_batch_generator(self.pcfg["num_mini_batches"], self.pcfg["num_epochs"]):
            obs = batch.observations
            if self.symmetry is not None and self.symmetry.use_data_augmentation:
                obs, _ = self.symmetry.data_augmentation_func(env=self.symmetry.env, obs=obs, actions=None)
            if first:
                self._update_stats(raw, obs)
                first = False
            z, lv = raw.predict(obs)
            p = raw.predictor
            loss, pr = predictor_loss(z, lv, obs[g], p.tgt_mean, p.tgt_std, self.pcfg["friction_weight"])
            self.pred_optimizer.zero_grad()
            loss.backward()
            self._dist_mean_grads(p.parameters())
            nn.utils.clip_grad_norm_(p.parameters(), self.max_grad_norm)
            self.pred_optimizer.step()
            if _fast.enabled():  # accumulate on the GPU, read once below
                tot = tot + loss.detach()
                for k in parts:
                    parts[k] = parts[k] + torch.as_tensor(pr[k]).detach()
            else:
                tot += loss.item()
                for k in parts:
                    parts[k] += float(pr[k])
            n += 1
        self._dist_mean_buffers(raw.predictor)  # running target/input statistics
        # Accuracy in physical units on the last mini-batch (cheap, logged).
        with torch.no_grad():
            est = raw.predictor.head_inputs(*raw.predict(obs))
            t = obs[g]
            vel = (est[:, list(VEL)] - t[:, list(VEL)]).norm(dim=1).mean()
            com_n = torch.tensor(COM_NORM, device=t.device)
            com_cm = ((est[:, list(COM)] - t[:, list(COM)]) * com_n).norm(dim=1).mean() * 100.0
            mass = (est[:, 3] - t[:, 3]).abs().mean() * 20.0  # payload descriptor [0] = kg / 20
            acc = ((est[:, list(CONTACT)] > 0.5).float() == (t[:, list(CONTACT)] > 0.5).float()).float().mean()
            fr = (est[:, 15] - t[:, 15]).abs().mean()
        out = {"predictor": float(tot) / max(n, 1), "predictor_vel_err_mps": float(vel),
               "predictor_com_err_cm": float(com_cm), "predictor_mass_err_kg": float(mass),
               "predictor_contact_acc": float(acc), "predictor_friction_err": float(fr)}
        out.update({f"predictor_{k}": float(v) / max(n, 1) for k, v in parts.items()})
        return out
