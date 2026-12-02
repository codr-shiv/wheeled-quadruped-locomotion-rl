"""Stock PPO actor-critic runner for the xTerra mjlab velocity tasks.

Replaces the former HIM / H-Infinity runners. PPO, the actor, the critic and
the rollout loop are all inherited unchanged from
``mjlab.rl.MjlabOnPolicyRunner`` -> ``rsl_rl.runners.OnPolicyRunner``. The
actor is rsl-rl's ``MLPModel`` and it consumes the env's ``actor`` obs group
verbatim: mjlab flattens each obs term's history buffer oldest->newest and
concatenates per term, so the 360-d input is TERM-MAJOR (6 frames of a 60-d
one-step obs, each term holding its own 6 frames contiguously). There is no
history permutation and no estimator.

Only three things are added on top of the stock runner:

1. ``params/deploy.yaml`` at construction, so the sim2sim driver and the eval
   suite read this run's true action, obs and gain contract instead of
   guessing it.
2. The speed curriculum state (the env's ``_xt_speed*`` attributes) is
   carried through save/load, or a ``--resume`` silently restarts the speed
   ramp at its floor while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import math
import os

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"

# Weights only: a fresh optimizer, iteration 0, and no curriculum state. This
# is what separates a warm start from a resume.
_WARM_START_LOAD_CFG = {
    "actor": True,
    "critic": True,
    "optimizer": False,
    "iteration": False,
    "rnd": False,
}

# Env attributes that hold curriculum state. ``curriculums.py`` names
# everything it persists with this prefix precisely so a checkpoint can
# round-trip it without enumeration.
_CURRICULUM_PREFIXES = ("_xt_speed",)


def carry_levels_appended(old_levels: torch.Tensor, old_types: torch.Tensor, new_types: torch.Tensor,
                          old_cols: int, seed: int = 0) -> torch.Tensor:
    """Terrain levels for a grid that keeps the donor's columns (same sub-terrains, same order) and appends new ones
    (stage S4S appends the slope columns, SLOPE_PLAN.md 6.2). A robot on a kept column gets a level drawn from the
    donor's robots on that column (the reached distribution is kept, whatever the new robot-to-column assignment);
    a robot on a new column starts at row 0."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(new_types)
    for c in range(old_cols):
        src = old_levels[old_types == c]
        dst = (new_types == c).nonzero(as_tuple=True)[0]
        if len(dst) and len(src):
            out[dst] = src[torch.randint(len(src), (len(dst),), generator=g)]
    return out


class XTerraOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock actor-critic runner + deploy descriptor + curriculum persistence."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # Deploy descriptor (shared deploy.yaml schema). Non-fatal: without it
        # the run simply has no deploy.yaml, and the eval suite says so.
        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                dump_deploy_descriptor(
                    self.env.unwrapped,
                    log_dir,
                    num_one_step_obs=self._num_one_step_obs(),
                    raw_action_clip=_tc.get("clip_actions"),
                )
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not written: {e}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        """Transfer actor + critic weights from another run, then train fresh.

        A warm start is NOT a resume. Only the two networks cross over; the
        optimizer, the iteration counter, ``common_step_counter`` and the
        curriculum all begin at zero, so every schedule in the new task runs
        its full length against the donated policy.

        The point is staged training: converge something easy, then raise one
        difficulty at a time, each stage starting from a policy that already
        knows how to stand and roll. Each stage spends its gradient on the new
        difficulty instead of rediscovering locomotion.

        The donor must have the SAME observation and action widths. Loading is
        strict, so a mismatch raises here rather than silently half-loading a
        network -- a partially transferred policy is worse than a fresh one.
        """
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        print(f"[INFO] warm start from {path}")
        path = self._pad_critic_input(path)
        try:
            self.load(path, load_cfg=dict(_WARM_START_LOAD_CFG), strict=True)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(
                f"[ERROR] --warm_start: {path} does not fit this task's "
                f"networks.\n        {e}\n"
                "        Warm start requires identical observation and action "
                "widths. Check that the donor run used the same obs terms, "
                "history length and action space."
            ) from e

        # `MjlabOnPolicyRunner.load` restores `common_step_counter` from the
        # checkpoint's infos regardless of load_cfg, which is right for a
        # resume and wrong here: it would start every iteration-keyed schedule
        # mid-way through. Reset both counters so this run starts at zero.
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0

        print(
            "[INFO] warm start: actor + critic transferred; optimizer and "
            "iteration counter start fresh"
        )
        # End-to-end pipeline stage transitions (train/run_pipeline.py sets XT_CARRY_CURRICULUM=1): carry the
        # command / ADR curriculum state and the terrain levels of the donor stage, so the next stage does not
        # restart every robot on terrain row 0 (the ~400-iteration transient of every earlier warm start). The new
        # stage's cfg still wins: ADR reconciles its dims with the cfg, command maxima come from the cfg.
        if os.environ.get("XT_CARRY_CURRICULUM", "0") == "1":
            ck = torch.load(path, map_location="cpu", weights_only=False)
            xt = ck.get("xt_curriculum") or {}
            if xt:
                self._restore_curriculum(xt)
            self._restore_terrain(ck.get("xt_terrain"))
        else:
            print("[INFO] warm start: curriculum starts fresh")

        # Optional exploration-noise scale for fine-tunes (run G, DEPLOYABILITY_RESEARCH.md 11.17): with B 500's
        # learned std the training rollouts shake the body enough to keep the in-loop governor capped 99.7 % of
        # the time, against 36.6 % for the mean policy (= deployment). XT_WARM_STD_SCALE multiplies every
        # ``std_param`` of the donated actor; unset = unchanged.
        scale = os.environ.get("XT_WARM_STD_SCALE")
        if scale:
            k = float(scale)
            n = 0
            with torch.no_grad():
                seen = set()
                for mod in (getattr(self.alg, "actor", None), getattr(self.alg, "policy", None)):
                    if mod is None:
                        continue
                    for pname, prm in mod.named_parameters():
                        if id(prm) in seen:
                            continue
                        if pname.endswith("std_param") or pname.endswith("std") or pname.endswith("log_std"):
                            seen.add(id(prm))
                            if pname.endswith("log_std"):
                                prm.add_(math.log(k))
                            else:
                                prm.mul_(k)
                            n += 1
                            print(f"[INFO] warm start: {pname} x{k} -> {prm.detach().cpu().numpy().round(3)}")
            if n == 0:
                raise SystemExit("[ERROR] XT_WARM_STD_SCALE set but no std parameter found on the actor")

    # ------------------------------------------------------------------ obs
    def _pad_critic_input(self, path: str) -> str:
        """Speed-6 payload_critic (s4v_high_speed.md 2.A.4): the critic gains input columns appended at the END of its
        observation. A donor whose critic first layer is narrower gets zero weights for the new columns (identical
        value function at the start); the padded copy is written next to this run's checkpoints and loaded instead.
        Any other mismatch is left to the strict load below (which raises)."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        key = "mlp.0.weight"
        w = ck.get("critic_state_dict", {}).get(key)
        cur = getattr(self.alg, "critic", None)
        if w is None or cur is None:
            return path
        want = dict(cur.state_dict()).get(key)
        if want is None or tuple(w.shape) == tuple(want.shape) or w.shape[0] != want.shape[0] or w.shape[1] > want.shape[1]:
            return path
        extra = want.shape[1] - w.shape[1]
        ck["critic_state_dict"][key] = torch.cat([w, torch.zeros(w.shape[0], extra, dtype=w.dtype)], dim=1)
        d = getattr(getattr(self, "logger", None), "log_dir", None)
        if not d:
            import tempfile
            d = tempfile.mkdtemp(prefix="xt_warm_pad_")
        out = os.path.join(d, "warm_start_critic_padded.pt")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(ck, out)
        print(f"[INFO] warm start: critic input {w.shape[1]} -> {want.shape[1]} (+{extra} zero columns): {out}")
        return out

    def _num_one_step_obs(self) -> int:
        """Width of ONE frame of the actor group (360 / 6 = 60 for dhav1w).

        Derived from the env rather than pinned, so an obs-term edit cannot
        leave deploy.yaml describing a stale frame width.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(
                f"actor obs group dim {total} is not divisible by "
                f"history_length={history} — non-uniform history is unsupported."
            )
        return total // history

    # ----------------------------------------------------------- curriculum
    def _curriculum_state(self) -> dict:
        """The env's curriculum attributes, CPU-side and JSON/torch-saveable.

        Tensors with ndim > 1 are skipped: nothing the curriculum owns is wider
        than per-env, so a 2-D attribute is someone else's buffer.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        return {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in vars(uenv).items()
            if k.startswith(_CURRICULUM_PREFIXES)
            and (not torch.is_tensor(v) or v.ndim <= 1)
        }

    def _restore_curriculum(self, xt: dict) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        skipped = []
        for k, v in xt.items():
            if torch.is_tensor(v) and v.ndim == 1:
                # Per-env buffer (e.g. ``_xt_speed_cap_vec_x``): only valid at
                # the same fleet size, so drop it when --num_envs changed.
                if v.shape[0] != uenv.num_envs:
                    skipped.append(k)
                    continue
                v = v.to(self.device)
            elif torch.is_tensor(v):
                v = v.to(self.device)
            setattr(uenv, k, v)
        shown = {
            k: (
                float(v)
                if torch.is_tensor(v) and v.ndim == 0
                else f"<tensor{tuple(v.shape)}>"
                if torch.is_tensor(v)
                else v
            )
            for k, v in xt.items()
            if k not in skipped
        }
        print(f"[INFO] restored speed-curriculum state: {shown}")
        if skipped:
            print(
                "[WARN] curriculum per-env buffers dropped (num_envs changed): "
                f"{skipped}"
            )

    # -------------------------------------------------------------- terrain
    def _terrain_state(self) -> dict | None:
        uenv = getattr(self.env, "unwrapped", self.env)
        t = getattr(getattr(uenv, "scene", None), "terrain", None)
        lv = getattr(t, "terrain_levels", None)
        if t is None or lv is None or getattr(t, "terrain_origins", None) is None:
            return None
        return {"levels": lv.detach().cpu().clone(), "types": t.terrain_types.detach().cpu().clone(),
                "grid": tuple(t.terrain_origins.shape[:2])}

    def _restore_terrain(self, st: dict | None) -> None:
        """Terrain levels of a donor checkpoint, only if the terrain grid and fleet size match."""
        if not st:
            print("[INFO] warm start: no terrain state in the donor; terrain levels start at the cfg's init level")
            return
        uenv = getattr(self.env, "unwrapped", self.env)
        t = uenv.scene.terrain
        grid = None if t.terrain_origins is None else tuple(t.terrain_origins.shape[:2])
        if grid is not None and grid[0] == st["grid"][0] and grid[1] != st["grid"][1] \
                and st["levels"].shape[0] == uenv.num_envs:   # columns appended (S4S) or dropped (S4T): common prefix
            new = carry_levels_appended(st["levels"].cpu(), st["types"].cpu(), t.terrain_types.cpu(),
                                        min(int(st["grid"][1]), int(grid[1])))
            t.terrain_levels[:] = new.to(t.terrain_levels.device, t.terrain_levels.dtype)
            t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
            print(f"[INFO] terrain levels carried onto a changed grid {st['grid']} -> {grid}: common columns from "
                  f"the donor, new columns at row 0 (mean {t.terrain_levels.float().mean():.2f})")
            return
        if t.terrain_origins is None or tuple(t.terrain_origins.shape[:2]) != tuple(st["grid"]) \
                or st["levels"].shape[0] != uenv.num_envs:
            print(f"[WARN] warm start: terrain state not carried (grid {st['grid']} vs "
                  f"{None if t.terrain_origins is None else tuple(t.terrain_origins.shape[:2])}, "
                  f"envs {st['levels'].shape[0]} vs {uenv.num_envs})")
            return
        t.terrain_levels[:] = st["levels"].to(t.terrain_levels.device, t.terrain_levels.dtype)
        t.terrain_types[:] = st["types"].to(t.terrain_types.device, t.terrain_types.dtype)
        t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
        print(f"[INFO] terrain levels restored (mean {t.terrain_levels.float().mean():.2f})")

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        xt = self._curriculum_state()
        terr = self._terrain_state()
        if not xt and terr is None:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if xt:
            ckpt["xt_curriculum"] = xt
        if terr is not None:
            ckpt["xt_terrain"] = terr
        torch.save(ckpt, path)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        infos = super().load(path, load_cfg, strict, map_location)
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        # a crash / restart resume also keeps the terrain rows reached (no ~400-iteration re-climb)
        self._restore_terrain(loaded.get("xt_terrain"))
        return infos
