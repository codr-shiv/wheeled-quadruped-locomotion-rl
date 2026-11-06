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
2. The curriculum state (the env's ``_xt_speed*`` attributes and the command
   grid) is carried through save/load, or a ``--resume`` silently restarts the
   speed ramp at its floor while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import os
import shutil

import torch
import yaml
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor
from xterra_loco.mjlab.tasks.velocity.mdp.grid_curriculum import BestPolicyTracker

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

# Checkpoint key for the command grid. It holds whole networks and a per-bin
# weight vector, which the per-env buffer handling above would drop.
_GRID_CKPT_KEY = "xt_grid_curriculum"

# <run>/best/ holds the best policy with the params/ that describe it.
_BEST_DIR = "best"
# <run>/best_fast/ is the same, under a looser fall limit.
_BEST_FAST_DIR = "best_fast"
_BEST_TAGS = {_BEST_DIR: "Best/speed", _BEST_FAST_DIR: "Best/fast_speed"}
_BEST_CKPT = "model_best.pt"
_BEST_INFO = "best_info.yaml"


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

        grid_term = self._grid_command_term()
        if grid_term is not None:
            grid_cfg = grid_term.grid.cfg
            self.logger.grid_summary_every = grid_cfg.print_every_iters
            self.logger.grid_gate_threshold = grid_cfg.gate_threshold
            self.cfg["save_interval"] = grid_cfg.checkpoint_every_iters
            self._best_trackers = {
                _BEST_DIR: BestPolicyTracker(
                    grid_cfg.best_max_fall_frac, grid_cfg.best_min_improvement
                ),
                _BEST_FAST_DIR: BestPolicyTracker(
                    grid_cfg.best_fast_max_fall_frac, grid_cfg.best_min_improvement
                ),
            }
            self.logger.iteration_hook = self._check_best_policy

        self._deploy_log_dir = log_dir
        _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
        self._raw_action_clip = _tc.get("clip_actions")
        self._write_deploy_descriptor()

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)

    # --------------------------------------------------------------- deploy
    def _write_deploy_descriptor(self) -> None:
        """Write ``params/deploy.yaml``.

        Non-fatal: without it the run simply has no deploy.yaml, and the eval
        suite says so.
        """
        if self._deploy_log_dir is None:
            return
        try:
            dump_deploy_descriptor(
                self.env.unwrapped,
                self._deploy_log_dir,
                num_one_step_obs=self._num_one_step_obs(),
                raw_action_clip=self._raw_action_clip,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] deploy.yaml not written: {e}")

    # ---------------------------------------------------------- best policy
    def _check_best_policy(self, it: int) -> None:
        """Save the policy to ``<run>/best/`` if the latest measurement beats the best."""
        term = self._grid_command_term()
        window = None if term is None else term.take_finished_window()
        if window is None or self._deploy_log_dir is None:
            return
        writer = self.logger.writer
        writer.add_scalar("Best/window_speed", window["speed"], it)
        writer.add_scalar("Best/window_fall_frac", window["fall_frac"], it)
        for slot, tracker in self._best_trackers.items():
            if tracker.consider(window["speed"], window["fall_frac"]):
                self._save_best_policy(slot, it, window, qualified=True)
            if tracker.best_speed is not None:
                writer.add_scalar(_BEST_TAGS[slot], tracker.best_speed, it)

    def _save_best_policy(
        self, slot: str, it: int, window: dict | None, qualified: bool
    ) -> None:
        """Write the checkpoint and the yamls describing it, as one unit.

        The layout is what ``scripts/export_final.py`` and the evaluator expect
        next to a checkpoint, so the best policy exports like any other. The
        folder is built aside and swapped in, so a crash cannot leave a best
        policy paired with another policy's deploy.yaml.
        """
        run_dir = self._deploy_log_dir
        best_dir = os.path.join(run_dir, slot)
        tmp_dir = best_dir + ".tmp"
        old_dir = best_dir + ".old"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(os.path.join(tmp_dir, "params"))

        self._write_checkpoint(os.path.join(tmp_dir, _BEST_CKPT))
        dump_deploy_descriptor(
            self.env.unwrapped,
            tmp_dir,
            num_one_step_obs=self._num_one_step_obs(),
            raw_action_clip=self._raw_action_clip,
        )
        for name in ("agent.yaml", "env.yaml"):
            source = os.path.join(run_dir, "params", name)
            if os.path.exists(source):
                shutil.copy2(source, os.path.join(tmp_dir, "params", name))

        grid = self._grid_command_term().grid
        info = {
            "iteration": int(it),
            "qualified": qualified,
            "speed_mps": None if window is None else float(window["speed"]),
            "commanded_mps": None if window is None else float(window["commanded"]),
            "fall_frac": None if window is None else float(window["fall_frac"]),
            "episodes": None if window is None else int(window["episodes"]),
            "forward_range_mps": [float(v) for v in grid.active[0].tolist()],
        }
        with open(os.path.join(tmp_dir, _BEST_INFO), "w") as f:
            yaml.safe_dump(info, f, sort_keys=False)

        shutil.rmtree(old_dir, ignore_errors=True)
        if os.path.isdir(best_dir):
            os.rename(best_dir, old_dir)
        os.rename(tmp_dir, best_dir)
        shutil.rmtree(old_dir, ignore_errors=True)
        text = self._describe_best_policy(slot, info)
        print(f"[BEST] new {slot} policy: {text}", flush=True)

    def _describe_best_policy(self, slot: str, info: dict) -> str:
        if info["speed_mps"] is None:
            text = f"iteration {info['iteration']} (none met the fall limit)"
        else:
            text = (
                f"{info['speed_mps']:.2f} m/s at iteration {info['iteration']}, "
                f"falls {info['fall_frac'] * 100:.0f}%"
            )
        if slot == _BEST_DIR:
            self.logger.best_policy_text = text
        else:
            self.logger.best_fast_text = text
        return text

    def _restore_best_policy(self, checkpoint_path: str) -> None:
        """On resume, carry the earlier run's bests over, so they can only be beaten."""
        for slot, tracker in self._best_trackers.items():
            source = os.path.join(os.path.dirname(checkpoint_path), slot)
            info_path = os.path.join(source, _BEST_INFO)
            if not os.path.exists(info_path):
                continue
            with open(info_path) as f:
                info = yaml.safe_load(f)
            if info["qualified"]:
                tracker.best_speed = info["speed_mps"]
            text = self._describe_best_policy(slot, info)
            target = os.path.join(self._deploy_log_dir or "", slot)
            if self._deploy_log_dir and os.path.abspath(source) != os.path.abspath(
                target
            ):
                shutil.copytree(source, target, dirs_exist_ok=True)
            print(f"[BEST] restored {slot}: {text}", flush=True)

    def learn(self, *args, **kwargs) -> None:
        super().learn(*args, **kwargs)
        if self._grid_command_term() is None or self._deploy_log_dir is None:
            return
        best_dir = os.path.join(self._deploy_log_dir, _BEST_DIR)
        if not os.path.exists(os.path.join(best_dir, _BEST_CKPT)):
            # So a finished run always ends with something to export.
            print(
                "[BEST] WARNING: no measurement met the fall limit, so best/ holds "
                "the final policy. Check it before submitting.",
                flush=True,
            )
            self._save_best_policy(
                _BEST_DIR, self.current_learning_iteration, None, qualified=False
            )
        fast_ckpt = os.path.join(self._deploy_log_dir, _BEST_FAST_DIR, _BEST_CKPT)
        print(
            f"\n{' BEST POLICY ':=^80}\n"
            f"  {self.logger.best_policy_text}\n"
            f"  checkpoint : {os.path.join(best_dir, _BEST_CKPT)}\n"
            f"  details    : {os.path.join(best_dir, _BEST_INFO)}\n"
            f"  export     : python scripts/export_final.py "
            f"{os.path.join(best_dir, _BEST_CKPT)}\n"
            f"  fastest    : {self.logger.best_fast_text or 'none'}"
            + (f"\n  checkpoint : {fast_ckpt}" if os.path.exists(fast_ckpt) else "")
            + f"\n{'=' * 80}",
            flush=True,
        )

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

    def _grid_command_term(self):
        """The twist command term if it runs a grid curriculum, else None."""
        uenv = getattr(self.env, "unwrapped", self.env)
        manager = uenv.command_manager
        if "twist" not in getattr(manager, "active_terms", ()):
            return None
        term = manager.get_term("twist")
        return term if hasattr(term, "grid") else None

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

    # ----------------------------------------------------------- checkpoint
    def save(self, path: str, infos=None) -> None:
        self._write_checkpoint(path, infos)
        self.logger.last_checkpoint = os.path.basename(path)
        if self._grid_command_term() is not None:
            # The command range grows during training, and the file was first
            # written at the starting range. Keep it describing the range the
            # latest checkpoint was trained to.
            self._write_deploy_descriptor()

    def _write_checkpoint(self, path: str, infos=None) -> None:
        super().save(path, infos)
        grid_term = self._grid_command_term()
        xt = self._curriculum_state()
        if not xt and grid_term is None:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if xt:
            ckpt["xt_curriculum"] = xt
        if grid_term is not None:
            ckpt[_GRID_CKPT_KEY] = grid_term.grid.state_dict()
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
        grid_term = self._grid_command_term()
        if grid_term is not None and _GRID_CKPT_KEY in loaded:
            grid_term.grid.load_state_dict(loaded[_GRID_CKPT_KEY])
            grid_term.sync_ranges()
            print(f"[INFO] restored grid curriculum: {grid_term.grid.stats()}")
            self._restore_best_policy(path)
        return infos
