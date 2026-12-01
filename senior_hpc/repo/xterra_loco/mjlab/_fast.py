"""Opt-in training speed-ups that leave the maths and the exported policy unchanged (``XT_FAST=1``).

Training is launch-bound: one Python thread issues many small CUDA kernels, and every ``bool(t)``,
``float(t)``, ``.item()`` or ``.cpu()`` on a GPU tensor makes that thread wait until the GPU has
finished everything queued so far. With ``XT_FAST=1``:

1. ``nan_guard``: the per-term ``bool(finite.all())`` check is removed (35 waits per env step).
   Every term output always goes through ``nan_to_num``, which is the identity on finite values.
   The flag and reset logic uses tensor masks only. Counts are printed every ``NAN_FLUSH_STEPS``
   steps instead of at once.
2. rsl_rl's per-step ``check_nan`` (one wait per observation group per step) is replaced by a
   deferred check: flags are accumulated on the GPU and checked once per iteration at the start
   of ``CgPPO.update``, raising the same ``ValueError``.
3. ``one_shot_monitor`` (TensorBoard-only diagnostics, about 30 ``.cpu()`` copies, called at every
   reset, i.e. almost every step) is recomputed every ``MONITOR_EVERY`` env steps; the cached
   values are returned in between.
4. ``CgPPO``: ``_phys_rollout`` builds all rollout windows in a few batched ops and reads all
   "history restarted" flags with one wait instead of one per step; the P1 / P2 loss logging is
   accumulated on the GPU and read once. (``torch.cuda.empty_cache()`` is KEPT: MuJoCo-Warp
   allocates outside torch's caching allocator, and without it 4096 envs ran out of memory on a
   16 GB GPU.)
6. Stateless stage-gated reward terms return zeros without computing while their stage is off.
5. Fused Adam for the PPO, P1 and P2 optimizers (same update rule, one kernel per step), also after
   a resume (``load_state_dict`` would otherwise restore ``fused=False``).

Default off. ``final.pt`` (TorchScript export) does not depend on any of this.
"""

from __future__ import annotations

import os

import torch

NAN_FLUSH_STEPS = 1000
MONITOR_EVERY = int(os.environ.get("XT_FAST_MONITOR_EVERY", "24"))


def enabled() -> bool:
    return os.environ.get("XT_FAST", "0") == "1"


# --------------------------------------------------------------------------- deferred check_nan
_nan_acc: torch.Tensor | None = None
_nan_keys: list[str] | None = None


def deferred_check_nan(obs, rewards: torch.Tensor, dones: torch.Tensor) -> None:
    """Same test as ``rsl_rl.utils.check_nan`` but without reading the result: the flags are
    OR-ed into one GPU tensor; ``raise_deferred_nan`` reads it once per iteration."""
    global _nan_acc, _nan_keys
    keys = list(obs.keys())
    flags = [torch.isnan(obs[k]).any() for k in keys]
    flags += [torch.isnan(rewards).any(), torch.isnan(dones).any()]
    f = torch.stack(flags)
    keys = keys + ["<rewards>", "<dones>"]
    if _nan_acc is None or _nan_keys != keys or _nan_acc.device != f.device:
        _nan_acc, _nan_keys = f.clone(), keys
    else:
        _nan_acc |= f


def raise_deferred_nan() -> None:
    """One wait per iteration; raises like rsl_rl's check would have (just later in the rollout)."""
    global _nan_acc, _nan_keys
    if _nan_acc is None:
        return
    acc, keys = _nan_acc, _nan_keys
    _nan_acc = None
    hit = acc.tolist()
    bad = [k for k, h in zip(keys, hit) if h]
    if not bad:
        return
    if bad[0] == "<rewards>":
        raise ValueError("The rewards returned by the environment contain NaN values (XT_FAST deferred check).")
    if bad[0] == "<dones>":
        raise ValueError("The dones returned by the environment contain NaN values (XT_FAST deferred check).")
    raise ValueError(f"The observation group '{bad[0]}' returned by the environment contains NaN values "
                     "(XT_FAST deferred check: detected during the last rollout).")


def install_runner_patch() -> None:
    """Point rsl_rl's runner at the deferred check (idempotent). Called from CgPPO.__init__, so it
    also runs in every spawned worker (multi-GPU / --procs_per_gpu)."""
    try:
        import rsl_rl.runners.on_policy_runner as opr
    except ImportError:
        return
    if not hasattr(opr, "check_nan"):
        print("[fast] this rsl_rl has no runner-level check_nan; nothing to defer", flush=True)
    elif opr.check_nan is not deferred_check_nan:
        opr.check_nan = deferred_check_nan
        print("[fast] rsl_rl check_nan deferred to once per iteration", flush=True)


# --------------------------------------------------------------------------- fused Adam
def _fuse_groups(opt: torch.optim.Optimizer) -> bool:
    params = [p for g in opt.param_groups for p in g["params"]]
    if not params or not all(p.is_cuda and p.is_floating_point() for p in params):
        return False
    for g in opt.param_groups:
        if g.get("differentiable", False):
            return False
    for g in opt.param_groups:
        g["fused"] = True
        g["foreach"] = None
        if "capturable" in g:
            g["capturable"] = False
        for p in g["params"]:
            st = opt.state.get(p)
            if st and torch.is_tensor(st.get("step")):  # fused keeps the step count on the param's device
                st["step"] = st["step"].to(device=p.device, dtype=torch.float32)
    return True


def fuse_adam(opt: torch.optim.Optimizer, name: str) -> None:
    """Switch an Adam/AdamW optimizer to the fused CUDA kernel, now and after every load_state_dict."""
    if not isinstance(opt, (torch.optim.Adam, torch.optim.AdamW)) or getattr(opt, "_xt_fused", False):
        return
    if not _fuse_groups(opt):
        print(f"[fast] {name}: fused Adam not applicable, kept as is", flush=True)
        return
    orig = opt.load_state_dict

    def load_state_dict(state_dict):
        orig(state_dict)
        _fuse_groups(opt)

    opt.load_state_dict = load_state_dict
    opt._xt_fused = True
    print(f"[fast] {name}: fused Adam", flush=True)
