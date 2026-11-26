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

import os
import shutil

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
                self._raw_action_clip = _tc.get("clip_actions")
                dump_deploy_descriptor(
                    self.env.unwrapped,
                    log_dir,
                    num_one_step_obs=self._num_one_step_obs(),
                    raw_action_clip=self._raw_action_clip,
                )
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not written: {e}")

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)

        # ``XTERRA_PREDICTOR_INIT=<ckpt>``: plug a trained 50-frame predictor
        # (rl/predictor.py, e.g. from the frozen-policy warm-up) into this
        # actor, whatever else is loaded. Used by the from-scratch run.
        pinit = os.environ.get("XTERRA_PREDICTOR_INIT")
        if pinit:
            actor = self.alg.get_policy()
            if not hasattr(actor, "load_predictor_from"):
                raise SystemExit("[ERROR] XTERRA_PREDICTOR_INIT needs a PredictorWindowRNNModel actor")
            actor.load_predictor_from(pinit)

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
            "[INFO] warm start: actor + critic transferred; optimizer, "
            "iteration counter and curriculum start fresh"
        )
        self._raise_leg_std_after_warm_start()

    def _raise_leg_std_after_warm_start(self) -> None:
        """Floor the 12 LEG action stds at ``$XTERRA_WARM_START_LEG_STD``.

        A converged donor has a small leg std, so a warm-started run that must
        discover new leg behaviour barely explores it. Only raises (never
        lowers) the leg dims; the 4 wheel dims keep the donor's std. Unset =
        no-op, so plain warm starts are unchanged.
        """
        floor = os.environ.get("XTERRA_WARM_START_LEG_STD")
        if not floor:
            return
        dist = getattr(self.alg.actor, "distribution", None)
        param = getattr(dist, "std_param", None)
        if param is None:
            raise SystemExit(
                "[ERROR] XTERRA_WARM_START_LEG_STD needs a 'scalar' std_param "
                "Gaussian actor; this actor has none."
            )
        wheel = {3, 7, 11, 15}  # per-leg interleaved order: hip, thigh, calf, wheel
        legs = torch.tensor(
            [i for i in range(param.shape[0]) if i not in wheel], device=param.device
        )
        with torch.no_grad():
            before = param[legs].clone()
            param[legs] = torch.clamp(param[legs], min=float(floor))
        print(
            f"[INFO] warm start: leg std floored at {float(floor)} "
            f"(mean {before.mean().item():.3f} -> {param[legs].mean().item():.3f}); "
            f"wheel std kept at {param[sorted(wheel)].detach().cpu().tolist()}"
        )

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

    # -------------------------------------------------------- deploy.yaml
    def _refresh_deploy_descriptor(self, ckpt_path: str) -> None:
        """Rewrite ``params/deploy.yaml`` at every save and keep a per-checkpoint copy.

        A curriculum widens the command ranges during training, but deploy.yaml
        was written once, at construction, with the STARTING range, and the
        controller clamps operator input to that envelope. Refreshing it here
        records the range trained so far; ``params/deploy_<model_N>.yaml``
        pins it to its checkpoint, and ``scripts/export_final.py`` prefers that
        copy.
        """
        log_dir = os.path.dirname(ckpt_path)
        if not log_dir:
            return
        try:
            dump_deploy_descriptor(
                self.env.unwrapped,
                log_dir,
                num_one_step_obs=self._num_one_step_obs(),
                raw_action_clip=getattr(self, "_raw_action_clip", None),
            )
            stem = os.path.splitext(os.path.basename(ckpt_path))[0]
            src = os.path.join(log_dir, "params", "deploy.yaml")
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(log_dir, "params", f"deploy_{stem}.yaml"))
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] deploy.yaml not refreshed: {e}")

    # ----------------------------------------------------------- checkpoint
    def _remap_optimizer(self, path: str) -> None:
        """Carry the checkpoint's Adam statistics over BY PARAMETER NAME.

        Used when the networks gained inputs since the checkpoint (Skate10 from
        10,100). A brand-new Adam's first step moves every weight by ~lr
        (m/sqrt(v) = sign(g)), which wrecked the converged 10,100 policy in one
        update (MuJoCo: 5.9 -> 0.7 m/s). Here unchanged parameters keep their
        moments and step count; a widened weight keeps them on its old columns
        and gets m = 0, v = per-row mean of the old v on the new ones; brand-new
        parameters (the estimator) start with no state (Adam initialises it).
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        osd = ck.get("optimizer_state_dict")
        if not osd:
            print("[WARN] no optimizer state in checkpoint; Adam starts fresh")
            return
        # Parameter names only: a state dict also holds buffers (e.g. the predictor's running
        # statistics), which have no Adam state. Every parameter of the checkpoint still exists
        # in the new model (networks only gain inputs / modules), so the new model's parameter
        # names identify them; state-dict order filtered to parameters = parameters() order.
        act_p = {n for n, _ in self.alg._raw_actor.named_parameters()}
        cri_p = {n for n, _ in self.alg._raw_critic.named_parameters()}
        old_names = [k for k in ck["actor_state_dict"].keys() if k in act_p] + \
                    [f"critic::{k}" for k in ck["critic_state_dict"].keys() if k in cri_p]
        old_ids = osd["param_groups"][0]["params"]
        if len(old_ids) != len(old_names):
            print(f"[WARN] optimizer has {len(old_ids)} params, checkpoint {len(old_names)} tensors; Adam starts fresh")
            return
        old_state = {n: osd["state"].get(i) for n, i in zip(old_names, old_ids)}
        alg = self.alg
        new_named = [(n, p) for n, p in alg._raw_actor.named_parameters()] + \
                    [(f"critic::{n}", p) for n, p in alg._raw_critic.named_parameters()]
        opt = alg.optimizer
        new_params = [p for g in opt.param_groups for p in g["params"]]
        if len(new_params) != len(new_named) or any(a is not b for a, b in zip(new_params, (p for _, p in new_named))):
            print("[WARN] optimizer parameter order differs from actor+critic; Adam starts fresh")
            return
        kept, widened, fresh = 0, 0, 0
        for name, p in new_named:
            s = old_state.get(name)
            if s is None or "exp_avg" not in s:
                fresh += 1
                continue
            ea, eas = s["exp_avg"].to(p.device), s["exp_avg_sq"].to(p.device)
            if ea.shape == p.shape:
                kept += 1
            elif ea.dim() == 2 and ea.shape[0] == p.shape[0] and ea.shape[1] < p.shape[1]:
                n_old = ea.shape[1]
                ea = torch.cat([ea, ea.new_zeros(p.shape[0], p.shape[1] - n_old)], dim=1)
                fill = eas.mean(dim=1, keepdim=True).expand(-1, p.shape[1] - n_old)
                eas = torch.cat([eas, fill], dim=1)
                widened += 1
            else:
                fresh += 1
                continue
            opt.state[p] = {"step": s["step"].clone() if torch.is_tensor(s["step"]) else torch.tensor(float(s["step"])),
                            "exp_avg": ea.clone(), "exp_avg_sq": eas.clone()}
        # The adaptive learning rate the checkpoint had settled at (10,100:
        # 7.6e-5), not the cfg's 1e-3, as a plain resume would have.
        lr = float(osd["param_groups"][0].get("lr", alg.learning_rate))
        alg.learning_rate = lr
        for g in opt.param_groups:
            g["lr"] = lr
        print(f"[INFO] resume: Adam state carried over by name (kept {kept}, widened {widened}, "
              f"fresh {fresh}); learning rate {alg.learning_rate:g}")

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        self._refresh_deploy_descriptor(path)
        xt = self._curriculum_state()
        terr = self._terrain_state()
        if xt or terr:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            if xt:
                ckpt["xt_curriculum"] = xt
            if terr:
                ckpt["xt_terrain"] = terr
            torch.save(ckpt, path)
        self._update_best(path)

    # ------------------------------------------------------- terrain rows
    # 2026-11-25 (user): the terrain row of each robot lives in the env, not in the checkpoint, so every resume
    # sent every robot back to row 0 (kerb tiles back to 7 cm; ~10 resumes on the v2 run). The rows are now
    # saved per sub-terrain name and restored on resume.
    def _terrain_state(self) -> dict:
        try:
            uenv = getattr(self.env, "unwrapped", self.env)
            t = uenv.scene.terrain
            if getattr(t, "terrain_origins", None) is None or getattr(t, "terrain_levels", None) is None:
                return {}
            names = list(t.cfg.terrain_generator.sub_terrains.keys())
            return {"names": names, "levels": t.terrain_levels.detach().cpu().clone(),
                    "types": t.terrain_types.detach().cpu().clone()}
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] terrain rows not saved: {e}")
            return {}

    def _restore_terrain(self, terr: dict) -> None:
        """Per sub-terrain name, give this run's robots on that terrain rows drawn from the saved rows of the
        robots that were on it (works when --num_envs or the terrain proportions changed)."""
        try:
            uenv = getattr(self.env, "unwrapped", self.env)
            t = uenv.scene.terrain
            if getattr(t, "terrain_origins", None) is None:
                return
            names = list(t.cfg.terrain_generator.sub_terrains.keys())
            old_lv, old_ty, old_names = terr["levels"], terr["types"], list(terr["names"])
            n_rows = int(t.terrain_origins.shape[0])
            dev = t.terrain_levels.device
            shown = {}
            for j, name in enumerate(names):
                if name not in old_names:
                    continue
                src = old_lv[old_ty == old_names.index(name)]
                dst = (t.terrain_types == j).nonzero(as_tuple=True)[0]
                if src.numel() == 0 or dst.numel() == 0:
                    continue
                pick = src[torch.randint(0, src.numel(), (dst.numel(),))].clamp(0, n_rows - 1)
                t.terrain_levels[dst] = pick.to(dev, dtype=t.terrain_levels.dtype)
                shown[name] = round(float(pick.float().mean()), 2)
            t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
            print(f"[INFO] restored terrain rows (mean per terrain): {shown}")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] terrain rows not restored: {e}")

    # ------------------------------------------------------- best policy
    # A checkpoint qualifies once the policy is robust (rho >= BEST_MIN_RHO) and
    # top-speed falls are at most BEST_MAX_FALLS; the best is the highest forward
    # cap reached, ties broken by fewer falls. Unattended runs then need no
    # manual search: export <run>/best/model_best.pt.
    BEST_MIN_RHO = 0.8
    BEST_MAX_FALLS = 0.08

    def _update_best(self, ckpt_path: str) -> None:
        try:
            st = getattr(self.env.unwrapped, "_xt_speed_twofold", None)
            if not st or not st.get("log"):
                return
            cap, rho = float(st["cap_x"]), float(st["rho"])
            falls = float(st["log"].get("hi_falls", 1.0))
            if rho < self.BEST_MIN_RHO or falls > self.BEST_MAX_FALLS:
                return
            prev = getattr(self, "_xt_best", None)
            if prev is not None and (cap, -falls) <= (prev["cap_x"], -prev["hi_falls"]):
                return
            run_dir = os.path.dirname(ckpt_path)
            stem = os.path.splitext(os.path.basename(ckpt_path))[0]
            best = os.path.join(run_dir, "best")
            os.makedirs(os.path.join(best, "params"), exist_ok=True)
            shutil.copy2(ckpt_path, os.path.join(best, "model_best.pt"))
            for src, dst in (
                (os.path.join(run_dir, "params", f"deploy_{stem}.yaml"), "deploy.yaml"),
                (os.path.join(run_dir, "params", "agent.yaml"), "agent.yaml"),
            ):
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(best, "params", dst))
            info = {
                "checkpoint": stem, "cap_x": cap, "rho": rho, "hi_falls": falls,
                "hi_err": float(st["log"].get("hi_err", float("nan"))),
            }
            with open(os.path.join(best, "best_info.yaml"), "w") as f:
                for k, v in info.items():
                    f.write(f"{k}: {v}\n")
            self._xt_best = info
            print(f"[BEST] {stem}: cap_x {cap:.2f} m/s, rho {rho:.2f}, top-speed falls {falls:.3f}")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] best policy not updated: {e}")

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        # ``XTERRA_RESUME_FRESH_OPTIMIZER=1``: a resume (weights, iteration,
        # curriculum) whose networks gained inputs since the checkpoint (Skate10
        # from 10,100): the Adam state no longer matches the parameter shapes,
        # so it starts fresh while everything else continues.
        remap = load_cfg is None and bool(os.environ.get("XTERRA_RESUME_FRESH_OPTIMIZER"))
        if remap:
            load_cfg = {"actor": True, "critic": True, "optimizer": False, "iteration": True, "rnd": True}
        infos = super().load(path, load_cfg, strict, map_location)
        if remap:
            self._remap_optimizer(path)
        elif load_cfg is None or load_cfg.get("optimizer", True):
            # A resume continues at the learning rate the run had adapted to
            # (rsl_rl does not save it and would restart the adaptive schedule
            # at the cfg's 1e-3).
            groups = getattr(self.alg.optimizer, "param_groups", None)
            if groups:
                self.alg.learning_rate = float(groups[0]["lr"])
                print(f"[INFO] resume: learning rate {self.alg.learning_rate:g} (from the checkpoint)")
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        terr = loaded.get("xt_terrain") or {}
        if terr:
            self._restore_terrain(terr)
        return infos
