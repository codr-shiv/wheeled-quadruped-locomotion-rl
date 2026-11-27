"""Shared helpers for the WP6 model tests (``tests/test_model_*.py``). CPU only, random inputs, no env.

The task package registers tasks on import (and builds the whole env), so ``symmetry.py`` is loaded on its
own from its file, and a fake env carries just what the mirror tables and ``CgPPO`` read.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FRAMES = 50
TERMS = (("command", 3), ("base_ang_vel", 3), ("projected_gravity", 3), ("joint_pos", 16), ("joint_vel", 16),
         ("actions", 16), ("pose_commands", 3))
CRITIC_TERMS = (("command", 3), ("base_ang_vel", 3), ("projected_gravity", 3), ("joint_pos", 16),
                ("joint_vel", 16), ("actions", 16), ("pose_commands", 3), ("base_lin_vel", 3),
                ("foot_air_time", 4), ("foot_contact", 4), ("foot_contact_forces", 12), ("payload", 8),
                ("friction", 1), ("cg_privileged", 23), ("stability_privileged", 10))
EST_TERMS = (("base_lin_vel", 3), ("payload", 8), ("foot_contact", 4), ("friction", 1))


def load_symmetry():
    name = "xt_symmetry_standalone"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "xterra_loco" / "mjlab" / "tasks" / "velocity" / "mdp" / "symmetry.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fake_env(label_width: int = 25, stage: str = "S1", extra_critic=()):
    """Just enough of a ManagerBasedRlEnv for symmetry._build_group and CgPPO."""
    def group(terms, hist=0):
        names = [n for n, _ in terms]
        h = max(hist, 1)
        dims = [(d * h,) for _, d in terms]
        cfgs = [SimpleNamespace(history_length=hist, flatten_history_dim=True) for _ in terms]
        return names, dims, cfgs

    groups = {"actor": group(TERMS, FRAMES), "critic": group(tuple(CRITIC_TERMS) + tuple(extra_critic)),
              "est_target": group(EST_TERMS), "cg_target": group((("cg_label", label_width),))}
    om = SimpleNamespace(active_terms={g: v[0] for g, v in groups.items()},
                         group_obs_term_dim={g: v[1] for g, v in groups.items()},
                         _group_obs_term_cfgs={g: v[2] for g, v in groups.items()})
    return SimpleNamespace(observation_manager=om, _xt_speed_curr={"stage": stage}, num_envs=0)


def actor_obs(B: int, seed: int = 0, speed: float = 1.0) -> torch.Tensor:
    """Plausible noisy (B, 3000) term-major actor observations (gravity near -z, small joint offsets)."""
    g = torch.Generator().manual_seed(seed)
    parts = []
    for name, d in TERMS:
        x = 0.1 * torch.randn(B, FRAMES, d, generator=g)
        if name == "projected_gravity":
            x = x * 0.3 + torch.tensor([0.0, 0.0, -1.0])
        if name == "command":
            x[..., 0] += speed
        if name == "pose_commands":
            x = torch.zeros_like(x)
        parts.append(x.reshape(B, FRAMES * d))
    return torch.cat(parts, 1)


def cg_label(B: int, width: int = 25, seed: int = 1, speeds=(0.5, 2.0, 4.0, 6.5)) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    lab = torch.zeros(B, width)
    sp = torch.tensor(speeds)[torch.arange(B) % len(speeds)]
    lab[:, 0] = sp
    lab[:, 1:3] = 0.1 * torch.randn(B, 2, generator=g)
    lab[:, 3:15] = 30.0 + 5.0 * torch.randn(B, 12, generator=g)
    lab[:, 15:19] = (torch.rand(B, 4, generator=g) > 0.2).float()
    lab[:, 19] = 20.0 + 3.0 * torch.rand(B, generator=g)
    lab[:, 20:22] = 0.02 * torch.randn(B, 2, generator=g)
    lab[:, 22] = 0.38 + 0.03 * torch.rand(B, generator=g)
    lab[:, 23] = 0.6 + 0.3 * torch.rand(B, generator=g)
    if width == 25:
        lab[:, 24] = 0.354 + 0.09 * torch.rand(B, generator=g)
    return lab


def obs_dict(B: int, label_width: int = 25, seed: int = 0) -> TensorDict:
    g = torch.Generator().manual_seed(seed + 7)
    critic_dim = sum(d for _, d in CRITIC_TERMS)
    return TensorDict({"actor": actor_obs(B, seed), "critic": torch.randn(B, critic_dim, generator=g),
                       "est_target": torch.randn(B, 16, generator=g),
                       "cg_target": cg_label(B, label_width, seed + 1)}, batch_size=[B])


def actor_kwargs() -> dict:
    """The actor's constructor arguments exactly as the task's rl_cfg builds them (imports rl_cfg's
    dataclass defaults without importing the task package)."""
    from xterra_loco.mjlab.rl.cg_model import curriculum_cfg

    C = curriculum_cfg()
    return dict(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False, rnn_type="lstm",
                rnn_hidden_dim=128, rnn_num_layers=1,
                distribution_cfg={"class_name": "xterra_loco.mjlab.rl.cg_model:GroupGaussianDistribution",
                                  "init_std": 1.0, "std_type": "scalar", "std_cap_legs": C.STD_CAP_LEGS,
                                  "std_cap_wheels": C.STD_CAP_WHEELS},
                frames=C.ACTOR_HISTORY_LEN, lstm_frames=C.LSTM_FRAMES, hip_clip=C.HIP_CLIP_RAD,
                cmd_ff_wz_gain=4.5, band_above_h0=C.CG_BAND_ABOVE_H0, band_below_h0=C.CG_BAND_BELOW_H0)


def make_actor(**over):
    from xterra_loco.mjlab.rl.cg_model import CgPredictorWindowRNNModel

    kw = actor_kwargs()
    kw.update(over)
    obs = TensorDict({"actor": torch.zeros(1, 3000)}, batch_size=[1])
    return CgPredictorWindowRNNModel(obs, {"actor": ["actor"]}, "actor", 16, **kw)


def make_alg(num_envs: int = 16, steps: int = 4, label_width: int = 25, stage: str = "S1", cg_over=None):
    """A real CgPPO (actor, critic, storage, mirror augmentation) on CPU with a fake env."""
    from rsl_rl.storage import RolloutStorage

    from xterra_loco.mjlab.rl.cg_model import CgPPO, CgPredictorWindowRNNModel, curriculum_cfg
    from xterra_loco.mjlab.rl.estimator import WideningMLPModel

    C = curriculum_cfg()
    sym = load_symmetry()
    env = fake_env(label_width, stage)
    obs = obs_dict(num_envs, label_width)
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = CgPredictorWindowRNNModel(obs, groups, "actor", 16, **actor_kwargs())
    critic = WideningMLPModel(obs, groups, "critic", 1, hidden_dims=(64, 64), activation="elu")
    storage = RolloutStorage("rl", num_envs, steps, obs, [16], "cpu")
    cg_cfg = {"num_mini_batches": 2, "num_epochs": 1, "min_band_samples": 2, **(cg_over or {})}
    alg = CgPPO(actor, critic, storage, cg_cfg=cg_cfg,
                predictor_cfg={"target_group": "est_target", "num_epochs": 1, "num_mini_batches": 2},
                symmetry_cfg={"env": env, "data_augmentation_func": sym.lr_mirror_augment,
                              "use_data_augmentation": True, "use_mirror_loss": False, "mirror_loss_coeff": 0.0},
                num_learning_epochs=1, num_mini_batches=2, clip_param=C.PPO_CLIP, gamma=C.PPO_GAMMA,
                lam=C.PPO_LAMBDA, learning_rate=C.PPO_LR, desired_kl=C.PPO_KL, schedule="adaptive",
                entropy_coef=C.ENTROPY[0], device="cpu")
    return alg, env, obs


def rollout(alg, obs, steps: int, reward_fn=None) -> None:
    for t in range(steps):
        with torch.no_grad():
            alg.act(obs)
        r = torch.randn(obs.batch_size[0]) if reward_fn is None else reward_fn(t)
        alg.process_env_step(obs, r, torch.zeros(obs.batch_size[0], dtype=torch.bool), {})
    with torch.no_grad():
        alg.compute_returns(obs)


def run_all(mod) -> None:
    names = [n for n in dir(mod) if n.startswith("test_")]
    for n in names:
        getattr(mod, n)()
        print(f"[PASS] {mod.__name__}.{n}", flush=True)
    print(f"[OK] {len(names)} tests", flush=True)
