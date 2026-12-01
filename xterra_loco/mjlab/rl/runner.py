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


def pad_critic_input(donor: dict, target: dict, first: str = "mlp.0.weight") -> tuple[dict, int]:
    """Warm start into a critic with MORE inputs (privileged terms appended LAST to the critic group, e.g. the COM
    height of stage S4Z, 2026-11-30). If the only difference between the donor's and the target's critic state is
    the first layer's input width (target wider), return the donor state with the new input columns zero-initialised
    and the number of new columns: the value function is unchanged on the old inputs and the new input starts with no
    effect. Otherwise return the donor state unchanged and 0 (the strict load then reports any real mismatch)."""
    if set(donor) != set(target) or first not in donor:
        return donor, 0
    for k in donor:
        if k != first and tuple(donor[k].shape) != tuple(target[k].shape):
            return donor, 0
    d, t = donor[first], target[first]
    if d.dim() != 2 or t.dim() != 2 or d.shape[0] != t.shape[0] or t.shape[1] <= d.shape[1]:
        return donor, 0
    w = torch.zeros(tuple(t.shape), dtype=d.dtype)
    w[:, : d.shape[1]] = d.detach().cpu()
    return {**donor, first: w}, int(t.shape[1] - d.shape[1])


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


def column_max_tan(t) -> list[float]:
    """Per terrain column: the tangent at the top row of a sloped sub-terrain (0 for the others)."""
    out = []
    for sub in t.cfg.terrain_generator.sub_terrains.values():
        sr = getattr(sub, "slope_range", None)
        out.append(abs(float(sr[1])) if sr is not None else 0.0)
    return out


def remap_levels_by_tan(levels: torch.Tensor, types: torch.Tensor, old_tan: list[float], new_tan: list[float],
                        rows: int) -> torch.Tensor:
    """Levels on columns whose top-row tangent changed (both > 0), mapped to the row with the same slope angle in the
    new grid (rounded down, clipped to the grid). Rows are linear in tan (0 at row 0)."""
    out = levels.clone()
    for c, (a, b) in enumerate(zip(old_tan, new_tan)):
        if a > 0 and b > 0 and abs(a - b) > 1e-9:
            m = types == c
            out[m] = torch.clamp(torch.floor(levels[m].float() * a / b), 0, rows - 1).to(levels.dtype)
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
        self._donor_weights = None
        self._donor_vl = None
        if warm:
            self.warm_start(warm)
        self._init_reward_schedule(warm_start=bool(warm))

    # ------------------------------------------------------ reward schedule
    def _init_reward_schedule(self, warm_start: bool) -> None:
        """Critic warm-up + weight ramp (plan 4.9; xterra_loco/mjlab/rl/reward_schedule.py). Active when the
        pipeline config has ``training.critic_warmup`` (E2E tasks); otherwise the runner behaves as before."""
        from xterra_loco.mjlab.rl import reward_schedule as RS

        self._rs = None
        uenv = getattr(self.env, "unwrapped", self.env)
        try:
            from xterra_loco.mjlab.tasks.velocity.config.dhav1w.e2e_env_cfg import load_pipeline_cfg

            wcfg = (load_pipeline_cfg().get("training") or {}).get("critic_warmup")
        except Exception:  # noqa: BLE001
            wcfg = None
        if not wcfg or not hasattr(uenv, "reward_manager"):
            return
        rm = uenv.reward_manager
        full = {n: float(rm.get_term_cfg(n).weight) for n in rm.active_terms}
        cl = getattr(uenv.cfg, "curriculum", None) or {}
        du = cl.get("drift_unlock") if isinstance(cl, dict) else None
        gated = tuple(du.params.get("terms", ())) if du is not None else ()
        sched = RS.RewardSchedule(cfg=RS.WarmupCfg.from_dict(wcfg), full=full, gated=gated)
        self._rs = sched
        unlocked = int(getattr(uenv, RS.UNLOCK_ATTR, -1)) >= 0
        if os.environ.get("XT_FORCE_DRIFT_UNLOCK", "0") == "1" and not unlocked:
            # plan 4.8: not unlocked by the end of S1 -> forced on at S2's start (the orchestrator logs a [decision])
            setattr(uenv, RS.UNLOCK_ATTR, 0)
            print("[INFO] drift terms: unlock FORCED at this stage start (XT_FORCE_DRIFT_UNLOCK=1)")
        elif warm_start and unlocked:
            sched.released = [k for k in gated if k in full]   # unlocked in an earlier stage: no new event
        if warm_start:
            ev = sched.stage_start(self._donor_weights)
            if ev is not None and self._donor_vl is not None:
                ev.ref_vl = float(self._donor_vl)
            # an unlock at this stage's start (forced, or carried but not yet released) uses the donor's value loss
            ev = sched.check_unlock(int(getattr(uenv, RS.UNLOCK_ATTR, -1)) >= 0)
            if ev is not None and self._donor_vl is not None:
                ev.ref_vl = float(self._donor_vl)
        for line in sched.log:
            print(line)
        sched.log.clear()
        self._apply_reward_weights()
        setattr(uenv, RS.STATE_ATTR, sched.to_dict())
        self.alg.xt_hooks = self

    def _apply_reward_weights(self) -> None:
        if self._rs is None:
            return
        rm = getattr(self.env, "unwrapped", self.env).reward_manager
        full = self._rs.full
        cur = self._rs.weights()
        for n in full:
            rm.get_term_cfg(n).weight = float(cur.get(n, full[n]))

    def pre_update(self, alg) -> None:
        from xterra_loco.mjlab.rl import reward_schedule as RS

        if self._rs is None:
            return
        uenv = getattr(self.env, "unwrapped", self.env)
        ev = self._rs.check_unlock(int(getattr(uenv, RS.UNLOCK_ATTR, -1)) >= 0)
        if ev is not None:
            self._apply_reward_weights()
        alg._critic_only = self._rs.in_warmup()

    def post_update(self, alg, out: dict) -> None:
        from xterra_loco.mjlab.rl import reward_schedule as RS

        if self._rs is None:
            return
        rs = self._rs
        it = rs.it
        warm = 1.0 if alg._critic_only else 0.0
        rs.after_update(float(out.get("value", float("nan"))))
        self._apply_reward_weights()
        for line in rs.log:
            print(line)
        rs.log.clear()
        uenv = getattr(self.env, "unwrapped", self.env)
        setattr(uenv, RS.STATE_ATTR, rs.to_dict())
        w = getattr(self.logger, "writer", None)
        if w is not None:
            w.add_scalar("Train/critic_warmup", warm, it)
            for k, v in rs.scales().items():
                w.add_scalar(f"Train/new_term_scale/{k}", v, it)
            ref = rs.ref_value_loss()
            if ref is not None:
                w.add_scalar("Train/value_loss_ref", ref, it)
            w.add_scalar("Train/drift_unlocked", 1.0 if int(getattr(uenv, RS.UNLOCK_ATTR, -1)) >= 0 else 0.0, it)
            for m, tag in ((getattr(alg, "actor", None), "actor"),):
                if m is not None and getattr(m, "n_resets", 0):
                    w.add_scalar("Train/rnn_zero_state_frac", m.n_zeroed / max(1, m.n_resets), it)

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
        try:
            donor = torch.load(path, map_location="cpu", weights_only=False)
            self._donor_weights = donor.get("xt_reward_weights")
            self._donor_vl = donor.get("xt_value_loss")
            crit, n_new = pad_critic_input(donor.get("critic_state_dict", {}), self.alg._raw_critic.state_dict())
            if n_new:
                d_in = donor["critic_state_dict"]["mlp.0.weight"].shape[1]
                print(f"[INFO] warm start: critic input {d_in} -> {d_in + n_new}, {n_new} new column(s) "
                      "zero-initialised (privileged input appended last; donor value function unchanged)")
                self.alg.load({**donor, "critic_state_dict": crit}, dict(_WARM_START_LOAD_CFG), True)
            else:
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
                "grid": tuple(t.terrain_origins.shape[:2]), "col_tan": column_max_tan(t)}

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
        # Columns (sub-terrain types) are assigned by robot index from THIS stage's proportions (e.g. the slope share
        # grows from 15 % in S0 to 20 % from S1): keep them, carry the level only where the column type is unchanged,
        # and start robots that moved to a different column at level 0.
        lv = st["levels"].to(t.terrain_levels.device, t.terrain_levels.dtype)
        same = st["types"].to(t.terrain_types.device, t.terrain_types.dtype) == t.terrain_types
        t.terrain_levels[:] = torch.where(same, lv, torch.zeros_like(lv))
        old_tan = st.get("col_tan")
        if old_tan:   # ramp columns whose max angle changed (S0 15 deg -> S1 33 deg): keep the reached ANGLE
            rows = int(t.terrain_origins.shape[0])
            t.terrain_levels[:] = remap_levels_by_tan(t.terrain_levels, t.terrain_types, old_tan, column_max_tan(t), rows)
        t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
        print(f"[INFO] terrain levels restored (mean {t.terrain_levels.float().mean():.2f}; "
              f"{int((~same).sum())} robots on a changed column start at level 0)")

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        xt = self._curriculum_state()
        terr = self._terrain_state()
        rs = getattr(self, "_rs", None)
        if not xt and terr is None and rs is None:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if rs is not None:
            rm = getattr(self.env, "unwrapped", self.env).reward_manager
            ckpt["xt_reward_weights"] = {n: float(rm.get_term_cfg(n).weight) for n in rm.active_terms}
            ckpt["xt_value_loss"] = rs.ref_value_loss()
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
        rs = getattr(self, "_rs", None)
        if rs is not None:
            from xterra_loco.mjlab.rl import reward_schedule as RS

            rs.load_dict(xt.get(RS.STATE_ATTR))
            self._apply_reward_weights()
            print(f"[INFO] reward schedule restored at iteration {rs.it} ({len(rs.events)} open event(s))")
        return infos
