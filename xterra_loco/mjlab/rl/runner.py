"""The xTerra runner: rsl_rl's PPO loop plus everything a restart must not lose (CURRICULUM_PLAN.md 14, WP8).

PPO, the actor, the critic and the rollout loop are rsl_rl's (``mjlab.rl.MjlabOnPolicyRunner`` ->
``rsl_rl.runners.OnPolicyRunner``). On top of them:

1. **Checkpoint = the whole run state.** Every save (written atomically: ``model_N.pt.tmp`` then renamed,
   so a crash never leaves a truncated newest checkpoint) holds, besides the networks and the optimizer:

   * ``xt_curriculum``: every env attribute named ``_xt_speed*`` -- the curriculum machine's ``curr`` (stage,
     caps and their windows, interlock pause and rotation, rho and its streak, row cap, c_obs, ceiling,
     ramps, noise watch, flags; the window being collected is flushed into it first), the CG band
     calibrator (counters, rings, history) and the band table;
   * ``xt_terrain``: every robot's terrain row and column;
   * ``xt_band_table``: the CG band table (also pushed into the actor and the run's ``current.json``);
   * ``xt_runner``: adaptive learning rate, entropy coefficient and its scale, optimizer parameter names.
   The predictor's weights, optimizer, blend and gate streak are in the algorithm's own ``save()``.

2. **Resume restores all of it** (``--resume``): the optimizer by parameter name (positional when the
   layout is identical, remapped by name otherwise; never a fresh optimizer unless
   ``XTERRA_RESUME_FRESH_OPTIMIZER=1``), the adaptive learning rate, the curriculum, the terrain rows, the
   band table. A summary line ``[resume] ...`` shows the stage, caps, rho, row cap and iteration.
   A warm start (``--warm_start``) copies only the networks (CP 14: avoid once the curriculum has moved).

3. **Hooks around every PPO update** (CP 11, D7): ``alg.set_iteration(it)`` (the PPO class runs the entropy
   schedule 0.005 -> 0.0012 and its LR floor; without it the runner does both), times 0.5 per noise-watch
   halving; the adaptive learning rate is clamped at >= 1e-4; ``alg.log_scalars`` go to TensorBoard;
   the leg / wheel action std is published to ``env._xt_noise`` for the noise watch; a new CG band table is
   pushed into the actor (``alg.set_band_table``).

4. **Run record** (CP 14): ``git_commit.txt`` and ``git_diff.patch`` (tracked changes plus untracked
   source files as new-file diffs) in the run folder at the start of every launch.

5. **Curriculum stops** (``CurriculumStop`` from the env: run complete, S1 predictor failure, S5 revert;
   ``P2GatesNotMet`` from the PPO class counts as the S1 predictor failure, code 3):
   save a checkpoint and exit with the stop's code (0, 3, 4) so the launcher can act on it.

Plus the deploy descriptor (``params/deploy.yaml``) and the organized console log, unchanged.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this env var (mjlab builds
# runners as ``runner_cls(env, train_cfg, log_dir, device)``).
_WARM_START_ENV = "XTERRA_WARM_START"
_WARM_START_LOAD_CFG = {"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False}

# Env attributes saved with every checkpoint: everything the curriculum owns carries this prefix.
_CURRICULUM_PREFIXES = ("_xt_speed",)
_WHEEL_DIMS = (3, 7, 11, 15)          # interleaved FL, FR, RL, RR x hip, thigh, calf, wheel
_GIT_SUFFIXES = (".py", ".sh", ".md", ".yaml", ".yml", ".json", ".toml", ".txt", ".xml", ".cfg", ".ini")
_GIT_MAX_BYTES = 2_000_000


def _cfg():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


def _deep_cpu(v):
    if torch.is_tensor(v):
        return v.detach().cpu().clone()
    if isinstance(v, dict):
        return {k: _deep_cpu(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_deep_cpu(x) for x in v)
    return v


def _deep_to(v, device):
    if torch.is_tensor(v):
        return v.to(device)
    if isinstance(v, dict):
        return {k: _deep_to(x, device) for k, x in v.items()}
    if isinstance(v, list):
        return [_deep_to(x, device) for x in v]
    return v


def entropy_coef_at(it: int, scale: float = 1.0) -> float:
    """CP 11: 0.005 at the start, linearly to 0.0012 by iteration 3,000, then constant."""
    start, end, by = _cfg().ENTROPY
    f = min(max(it / float(by), 0.0), 1.0)
    return (start + (end - start) * f) * scale


def curriculum_summary(curr: dict | None, it: int | None = None) -> str:
    """One line of the state a restart must continue from."""
    if not curr:
        return "no curriculum state"
    ceil = curr.get("ceiling", float("inf"))
    ceil_s = f"{ceil:.2f}" if isinstance(ceil, (int, float)) and ceil == ceil and ceil != float("inf") else "none"
    return (f"iteration {it if it is not None else curr.get('iteration')}, stage {curr.get('stage')} "
            f"(since it {curr.get('stage_iter0')}), c_x {float(curr.get('cap_x', 0)):.2f}, "
            f"c_y {float(curr.get('cap_y', 0)):.2f}, c_obs {float(curr.get('cap_obs', 0)):.2f}, "
            f"rho {float(curr.get('rho', 0)):.3f}, row cap {curr.get('row_cap')}, "
            f"P2 blend {float(curr.get('p2_blend', 0)):.2f}, ceiling {ceil_s}, frozen {bool(curr.get('frozen'))}, "
            f"robust lock released {bool(curr.get('robust_lock_released'))}, decision {curr.get('decision')}")


class XTerraOnPolicyRunner(MjlabOnPolicyRunner):
    """rsl_rl PPO runner + full-state checkpoints + PPO hooks + run record + deploy descriptor."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu",
                 **kwargs) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger
        self._log_dir = log_dir
        self._xt = {"entropy_scale": 1.0, "first_update": True, "band_pushed": None, "resumed_from": None}
        self._alg_update = self.alg.update
        self.alg.update = self._xt_update      # instance attribute: hooks around every PPO update
        if hasattr(self.alg, "bind_env"):
            self.alg.bind_env(self._uenv)

        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                self._raw_action_clip = _tc.get("clip_actions")
                dump_deploy_descriptor(self.env.unwrapped, log_dir, num_one_step_obs=self._num_one_step_obs(),
                                       raw_action_clip=self._raw_action_clip)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml not written: {e}")

        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)
        pinit = os.environ.get("XTERRA_PREDICTOR_INIT")
        if pinit:
            actor = self.alg.get_policy()
            if not hasattr(actor, "load_predictor_from"):
                raise SystemExit("[ERROR] XTERRA_PREDICTOR_INIT needs an actor with load_predictor_from()")
            actor.load_predictor_from(pinit)

    @property
    def _uenv(self):
        return getattr(self.env, "unwrapped", self.env)

    # ------------------------------------------------------------ PPO hooks
    def _xt_update(self, *args, **kwargs):
        if self._xt["first_update"]:
            it = int(self.current_learning_iteration)
            self._xt["first_update"] = False
        else:
            it = int(self.current_learning_iteration) + 1
        if hasattr(self.alg, "set_iteration"):
            self.alg.set_iteration(it)            # the PPO class's own entropy schedule and std limits (CP 11)
            if self._xt["entropy_scale"] != 1.0:
                self.alg.entropy_coef = float(self.alg.entropy_coef) * self._xt["entropy_scale"]
        elif os.environ.get("XT_ENTROPY_SCHEDULE", "1") != "0":
            self.alg.entropy_coef = entropy_coef_at(it, self._xt["entropy_scale"])
        out = self._alg_update(*args, **kwargs)
        self._post_update(it)
        return out

    def _set_lr(self, lr: float) -> None:
        self.alg.learning_rate = float(lr)
        for g in self.alg.optimizer.param_groups:
            g["lr"] = float(lr)

    def _post_update(self, it: int) -> None:
        floor = _cfg().LR_FLOOR                      # D7
        if float(self.alg.learning_rate) < floor:
            self._set_lr(floor)
        try:
            std = self.alg.get_policy().output_std.detach().flatten()
            wheel = torch.zeros(std.numel(), dtype=torch.bool, device=std.device)
            wheel[[i for i in _WHEEL_DIMS if i < std.numel()]] = True
            self._uenv._xt_noise = {"it": it, "std_legs": float(std[~wheel].mean()),
                                    "std_wheels": float(std[wheel].mean()) if bool(wheel.any()) else float("nan"),
                                    "lr": float(self.alg.learning_rate), "entropy_coef": float(self.alg.entropy_coef)}
        except Exception as e:  # noqa: BLE001
            if not self._xt.get("noise_warned"):
                self._xt["noise_warned"] = True
                print(f"[WARN] action std not published for the noise watch: {e}")
        self._push_band()
        scal = getattr(self.alg, "log_scalars", None)
        writer = getattr(getattr(self, "logger", None), "writer", None)
        if scal and writer is not None:
            for k, v in scal.items():
                try:
                    writer.add_scalar(k, float(v), it)
                except (TypeError, ValueError):
                    pass

    def _push_band(self, force: bool = False) -> None:
        table = getattr(self._uenv, "_xt_speed_band_table", None)
        if not table:
            return
        ver = (int(table.get("version", 0)), tuple(table.get("h_safe", ())))
        if not force and ver == self._xt["band_pushed"]:
            return
        pushed = False
        if hasattr(self.alg, "set_band_table"):
            self.alg.set_band_table(dict(table))
            self._xt["band_pushed"] = ver
            print(f"[cg] actor band table set to version {ver[0]}", flush=True)
            return
        for m in (self.alg.get_policy(), getattr(self.alg, "_raw_actor", None)):
            if m is not None and hasattr(m, "set_band"):
                m.set_band(table["v"], table["h_safe"], table["h_limit"], table.get("h_lo"))
                pushed = True
                break
        self._xt["band_pushed"] = ver
        if pushed:
            print(f"[cg] actor band table set to version {ver[0]}", flush=True)

    # ------------------------------------------------------------ learn
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        from xterra_loco.mjlab.tasks.velocity.mdp.curriculum_machine import CurriculumStop

        try:
            from xterra_loco.mjlab.rl.cg_model import P2GatesNotMet
        except ImportError:
            class P2GatesNotMet(Exception):  # noqa: N818
                pass
        self._write_git_record()
        self._xt["first_update"] = True
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        except (CurriculumStop, P2GatesNotMet) as e:
            if not isinstance(e, CurriculumStop):
                e = CurriculumStop(3, f"CG predictor gates not met (CP 3.3), stop and diagnose: {e}")
            it = int(self.current_learning_iteration)
            print(f"[curriculum] stop (code {e.code}) at iteration {it}: {e.reason}", flush=True)
            if self._log_dir is not None:
                self.save(os.path.join(self._log_dir, f"model_{it}.pt"))
                try:
                    self.logger.stop_logging_writer()
                except Exception:  # noqa: BLE001
                    pass
            raise SystemExit(e.code) from None

    # ------------------------------------------------------------ run record
    def _write_git_record(self) -> None:
        """git_commit.txt + git_diff.patch in the run folder (CP 14). A later launch with different code
        adds git_resume_<it>_commit.txt / .patch instead of overwriting the first record."""
        if self._log_dir is None:
            return
        try:
            repo = Path(__file__).resolve().parents[3]
            run = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True,  # noqa: E731
                                            timeout=120)
            head = run("rev-parse", "HEAD").stdout.strip()
            if not head:
                return
            branch = run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
            status = run("status", "--short").stdout
            diff = run("diff", "HEAD", "--no-color", "--binary").stdout
            for f in run("ls-files", "--others", "--exclude-standard").stdout.splitlines():
                p = repo / f
                if f.startswith("logs/") or not f.endswith(_GIT_SUFFIXES) or not p.is_file() \
                        or p.stat().st_size > _GIT_MAX_BYTES:
                    continue
                diff += run("diff", "--no-index", "--no-color", "--", "/dev/null", f).stdout
            it = int(self.current_learning_iteration)
            text = (f"commit {head}\nbranch {branch}\ntime {datetime.datetime.now().isoformat(timespec='seconds')}\n"
                    f"iteration {it}\nrepo {repo}\n\n# git status --short\n{status}")
            d = Path(self._log_dir)
            d.mkdir(parents=True, exist_ok=True)
            C = _cfg()
            first_c, first_d = d / C.PATHS.git_commit, d / C.PATHS.git_diff
            if not first_c.exists():
                first_c.write_text(text)
                first_d.write_text(diff)
            else:
                h = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731
                prev = first_d.read_text() if first_d.exists() else ""
                last = sorted(d.glob("git_resume_*_diff.patch"))
                if last:
                    prev = last[-1].read_text()
                if h(prev) != h(diff) or head not in first_c.read_text():
                    (d / f"git_resume_{it:06d}_commit.txt").write_text(text)
                    (d / f"git_resume_{it:06d}_diff.patch").write_text(diff)
            print(f"[INFO] git record: {head[:10]} on {branch}, diff {len(diff) // 1024} kB -> {d}")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] git record not written: {e}")

    # ------------------------------------------------------------ warm start
    def warm_start(self, path: str) -> None:
        """Networks only, from another run: a fresh optimizer, iteration counter and curriculum. CP 14:
        resume, don't warm-start, once the curriculum has moved."""
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")
        print(f"[INFO] warm start from {path} (networks only; the curriculum starts fresh)")
        try:
            super().load(path, load_cfg=dict(_WARM_START_LOAD_CFG), strict=True)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(f"[ERROR] --warm_start: {path} does not fit this task's networks.\n        {e}") from e
        self.current_learning_iteration = 0
        if hasattr(self._uenv, "common_step_counter"):
            self._uenv.common_step_counter = 0
        self._raise_leg_std_after_warm_start()

    def _raise_leg_std_after_warm_start(self) -> None:
        floor = os.environ.get("XTERRA_WARM_START_LEG_STD")
        if not floor:
            return
        param = getattr(getattr(self.alg.actor, "distribution", None), "std_param", None)
        if param is None:
            raise SystemExit("[ERROR] XTERRA_WARM_START_LEG_STD needs a 'scalar' std_param Gaussian actor")
        legs = torch.tensor([i for i in range(param.shape[0]) if i not in _WHEEL_DIMS], device=param.device)
        with torch.no_grad():
            param[legs] = torch.clamp(param[legs], min=float(floor))

    # ------------------------------------------------------------ obs
    def _num_one_step_obs(self) -> int:
        uenv = self._uenv
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(f"actor obs group dim {total} is not divisible by history_length={history}")
        return total // history

    def _refresh_deploy_descriptor(self, ckpt_path: str) -> None:
        log_dir = os.path.dirname(ckpt_path)
        if not log_dir:
            return
        try:
            dump_deploy_descriptor(self._uenv, log_dir, num_one_step_obs=self._num_one_step_obs(),
                                   raw_action_clip=getattr(self, "_raw_action_clip", None))
            stem = os.path.splitext(os.path.basename(ckpt_path))[0]
            src = os.path.join(log_dir, "params", "deploy.yaml")
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(log_dir, "params", f"deploy_{stem}.yaml"))
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] deploy.yaml not refreshed: {e}")

    # ------------------------------------------------------------ state pieces
    def _curriculum_state(self) -> dict:
        """Every ``_xt_speed*`` env attribute, CPU-side (nested dicts / lists / tensors kept). A top-level
        tensor wider than per-env is someone else's buffer and is skipped."""
        return {k: _deep_cpu(v) for k, v in vars(self._uenv).items()
                if k.startswith(_CURRICULUM_PREFIXES) and (not torch.is_tensor(v) or v.ndim <= 1)}

    def _restore_curriculum(self, xt: dict) -> None:
        uenv = self._uenv
        skipped = []
        for k, v in xt.items():
            if torch.is_tensor(v) and v.ndim == 1 and v.shape[0] != uenv.num_envs:
                skipped.append(k)       # per-env buffer from another fleet size
                continue
            setattr(uenv, k, _deep_to(v, self.device))
        if skipped:
            print(f"[WARN] curriculum per-env buffers dropped (num_envs changed): {skipped}")

    def _terrain_state(self) -> dict:
        try:
            t = self._uenv.scene.terrain
            if getattr(t, "terrain_origins", None) is None or getattr(t, "terrain_levels", None) is None:
                return {}
            return {"names": list(t.cfg.terrain_generator.sub_terrains.keys()),
                    "levels": t.terrain_levels.detach().cpu().clone(),
                    "types": t.terrain_types.detach().cpu().clone()}
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] terrain rows not saved: {e}")
            return {}

    def _restore_terrain(self, terr: dict) -> None:
        """Exactly per robot when the fleet and its columns are the same; otherwise, per terrain name, rows
        drawn from the saved rows of the robots that were on that terrain."""
        try:
            t = self._uenv.scene.terrain
            if getattr(t, "terrain_origins", None) is None:
                return
            names = list(t.cfg.terrain_generator.sub_terrains.keys())
            old_lv, old_ty, old_names = terr["levels"], terr["types"], list(terr["names"])
            n_rows = int(t.terrain_origins.shape[0])
            dev = t.terrain_levels.device
            if old_names == names and old_lv.shape == t.terrain_levels.shape:
                t.terrain_types[:] = old_ty.to(dev, dtype=t.terrain_types.dtype)
                t.terrain_levels[:] = old_lv.clamp(0, n_rows - 1).to(dev, dtype=t.terrain_levels.dtype)
                how = "per robot"
            else:
                for j, name in enumerate(names):
                    if name not in old_names:
                        continue
                    src = old_lv[old_ty == old_names.index(name)]
                    dst = (t.terrain_types == j).nonzero(as_tuple=True)[0]
                    if src.numel() == 0 or dst.numel() == 0:
                        continue
                    pick = src[torch.randint(0, src.numel(), (dst.numel(),))].clamp(0, n_rows - 1)
                    t.terrain_levels[dst] = pick.to(dev, dtype=t.terrain_levels.dtype)
                how = "per terrain (fleet or terrain layout changed)"
            t.env_origins[:] = t.terrain_origins[t.terrain_levels, t.terrain_types]
            shown = {n: round(float(t.terrain_levels[t.terrain_types == j].float().mean()), 2)
                     for j, n in enumerate(names) if bool((t.terrain_types == j).any())}
            print(f"[resume] terrain rows restored {how}: {shown}")
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] terrain rows not restored: {e}")

    def _param_names(self) -> list:
        a = getattr(self.alg, "_raw_actor", self.alg.actor)
        c = getattr(self.alg, "_raw_critic", self.alg.critic)
        return [[n, list(p.shape)] for n, p in a.named_parameters()] + \
               [[f"critic::{n}", list(p.shape)] for n, p in c.named_parameters()]

    # ------------------------------------------------------------ save / load
    def save(self, path: str, infos=None) -> None:
        uenv = self._uenv
        try:
            from xterra_loco.mjlab.tasks.velocity.mdp import curriculum_machine as cm

            cm.flush(uenv)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] curriculum window not flushed: {e}")
        infos = {**(infos or {}), "env_state": {"common_step_counter": uenv.common_step_counter}}
        d = self.alg.save()
        d["iter"] = self.current_learning_iteration
        d["infos"] = infos
        d["xt_curriculum"] = self._curriculum_state()
        terr = self._terrain_state()
        if terr:
            d["xt_terrain"] = terr
        try:
            from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import band_table

            d["xt_band_table"] = band_table(uenv)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] CG band table not saved: {e}")
        d["xt_runner"] = {"learning_rate": float(self.alg.learning_rate),
                          "entropy_coef": float(getattr(self.alg, "entropy_coef", float("nan"))),
                          "entropy_scale": float(self._xt["entropy_scale"]), "num_envs": int(uenv.num_envs),
                          "param_names": self._param_names(),
                          "time": datetime.datetime.now().isoformat(timespec="seconds")}
        tmp = f"{path}.tmp"
        torch.save(d, tmp)
        os.replace(tmp, path)
        if self.cfg.get("upload_model"):
            self.logger.save_model(path, self.current_learning_iteration)
        self._refresh_deploy_descriptor(path)

    def _remap_optimizer(self, ck: dict, saved_names: list | None) -> None:
        """Carry Adam's statistics over BY PARAMETER NAME (CP 11: never a fresh optimizer). A widened weight
        keeps its moments on the old columns (new columns: m = 0, v = row mean); unknown parameters start
        without state."""
        osd = ck.get("optimizer_state_dict")
        if not osd:
            print("[WARN] no optimizer state in checkpoint; Adam starts fresh")
            return
        alg = self.alg
        actor = getattr(alg, "_raw_actor", alg.actor)
        critic = getattr(alg, "_raw_critic", alg.critic)
        if saved_names is not None:
            old_names = [n for n, _ in saved_names]
        else:
            act_p = {n for n, _ in actor.named_parameters()}
            cri_p = {n for n, _ in critic.named_parameters()}
            old_names = [k for k in ck["actor_state_dict"].keys() if k in act_p] + \
                        [f"critic::{k}" for k in ck["critic_state_dict"].keys() if k in cri_p]
        old_ids = [i for g in osd["param_groups"] for i in g["params"]]
        if len(old_ids) != len(old_names):
            print(f"[WARN] optimizer has {len(old_ids)} params, names {len(old_names)}; Adam starts fresh")
            return
        old_state = {n: osd["state"].get(i) for n, i in zip(old_names, old_ids)}
        new_named = [(n, p) for n, p in actor.named_parameters()] + \
                    [(f"critic::{n}", p) for n, p in critic.named_parameters()]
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
                eas = torch.cat([eas, eas.mean(dim=1, keepdim=True).expand(-1, p.shape[1] - n_old)], dim=1)
                widened += 1
            else:
                fresh += 1
                continue
            step = s["step"].clone() if torch.is_tensor(s["step"]) else torch.tensor(float(s["step"]))
            opt.state[p] = {"step": step, "exp_avg": ea.clone(), "exp_avg_sq": eas.clone()}
        self._set_lr(float(osd["param_groups"][0].get("lr", alg.learning_rate)))
        print(f"[resume] Adam state carried over by name (kept {kept}, widened {widened}, fresh {fresh})")

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[ERROR] checkpoint {path} cannot be read ({e}); the launcher picks the newest "
                             "readable one (scripts/train_doomsday.sh)") from e
        xr = ck.get("xt_runner") or {}
        saved_names = xr.get("param_names")
        resume = load_cfg is None or load_cfg.get("iteration", True)
        mismatch = saved_names is not None and [list(x) for x in saved_names] != self._param_names()
        fresh_opt = bool(os.environ.get("XTERRA_RESUME_FRESH_OPTIMIZER"))
        remap = load_cfg is None and (mismatch or fresh_opt)
        if remap:
            load_cfg = {"actor": True, "critic": True, "optimizer": False, "iteration": True, "rnd": True}
        infos = super().load(path, load_cfg, strict, map_location)
        if remap:
            if fresh_opt and not mismatch:
                print("[resume] XTERRA_RESUME_FRESH_OPTIMIZER=1: the optimizer starts fresh (not recommended)")
            else:
                self._remap_optimizer(ck, saved_names)
        elif load_cfg is None or load_cfg.get("optimizer", True):
            lr = xr.get("learning_rate")
            if lr is None:
                groups = getattr(self.alg.optimizer, "param_groups", None)
                lr = float(groups[0]["lr"]) if groups else self.alg.learning_rate
            self._set_lr(max(float(lr), _cfg().LR_FLOOR))
            print(f"[resume] optimizer carried over (same parameter layout); learning rate {self.alg.learning_rate:g}")
        if not resume:
            return infos
        self._xt["entropy_scale"] = float(xr.get("entropy_scale", 1.0))
        self._xt["resumed_from"] = path
        xt = ck.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        terr = ck.get("xt_terrain") or {}
        if terr:
            self._restore_terrain(terr)
        table = ck.get("xt_band_table") or (xt.get("_xt_speed_band_table") if xt else None)
        if table:
            try:
                from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import restore_band_table

                restore_band_table(self._uenv, table)
                self._push_band(force=True)
                print(f"[resume] CG band table version {table.get('version', 0)} restored from the checkpoint")
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] CG band table not restored: {e}")
        curr = getattr(self._uenv, "_xt_speed_curr", None)
        if curr and curr.get("entropy_halve_pending"):
            self._xt["entropy_scale"] *= 0.5
            curr["entropy_halve_pending"] = False
            curr.setdefault("flags", []).append(
                f"[curriculum flag] resume at {ck.get('iter')}: entropy coefficient halved (noise watch), "
                f"scale now {self._xt['entropy_scale']:g}")
            print(f"[resume] noise watch: entropy coefficient halved, scale {self._xt['entropy_scale']:g}")
        print(f"[resume] {path}: {curriculum_summary(curr, ck.get('iter'))}; learning rate "
              f"{self.alg.learning_rate:g}; entropy scale {self._xt['entropy_scale']:g}", flush=True)
        return infos
