"""MUJICA runner: XTerra runner (deploy.yaml, warm start, curriculum persistence)
driving the :class:`MujicaP3O` algorithm.

The rollout loop is rsl_rl's ``OnPolicyRunner.learn`` unchanged; everything
MUJICA-specific sits behind the algorithm interface. Extra here:

* ``deploy.yaml`` gains a ``policy_architecture`` block (informational; the
  evaluator only reads the obs/action contract, which is unchanged).
* :meth:`export_mujica` writes the stateless TorchScript policy.
"""

from __future__ import annotations

import os
import time

import torch
import yaml

from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner


WALLCLOCK_ENV = "XTERRA_WALLCLOCK_S"


class _WallClockReached(Exception):
    pass


def current_twist_limits(env) -> dict | None:
    """The command envelope the policy is CURRENTLY trained against (curriculum-updated)."""
    uenv = getattr(env, "unwrapped", env)
    try:
        r = uenv.command_manager.get_term("twist").cfg.ranges
        return {
            "lin_vel_x": [float(r.lin_vel_x[0]), float(r.lin_vel_x[1])],
            "lin_vel_y": [float(r.lin_vel_y[0]), float(r.lin_vel_y[1])],
            "ang_vel_z": [float(r.ang_vel_z[0]), float(r.ang_vel_z[1])],
        }
    except Exception:  # noqa: BLE001
        return None


class MujicaOnPolicyRunner(XTerraOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu", **kwargs) -> None:
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        if log_dir is not None:
            self._annotate_deploy_yaml(log_dir)

    def _annotate_deploy_yaml(self, log_dir: str) -> None:
        path = os.path.join(log_dir, "params", "deploy.yaml")
        if not os.path.isfile(path):
            return
        try:
            with open(path) as f:
                doc = yaml.safe_load(f) or {}
            actor = self.alg.get_policy()
            doc["policy_architecture"] = {
                "type": "mujica",
                "stateless": True,
                "input": "actor obs history (history_layout above), exactly as for an MLP policy",
                "estimator": "per-frame MLP -> GRU over the window (zero initial state) -> v_hat, c_hat, u_hat, e_hat",
                "num_skills": int(actor.num_skills),
                "deployed_skill": "locomotion (0) unless exported with the skill selector",
                "constraints": list(getattr(self.alg, "cost_names", [])),
            }
            with open(path, "w") as f:
                yaml.safe_dump(doc, f, sort_keys=False)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] could not annotate deploy.yaml: {e}")

    # ------------------------------------------------------------ checkpoints
    def save(self, path: str, infos=None) -> None:
        """Also record the trained command envelope (deploy.yaml twist_command).

        deploy.yaml is written at startup, when the speed curriculum is still at
        its floor; an evaluator that reads ``twist_command`` would otherwise
        command the starting range (1.5 m/s) instead of what was learned.
        """
        super().save(path, infos)
        lim = current_twist_limits(self.env)
        if lim is None:
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ck["mujica_twist_command"] = lim
        torch.save(ck, path)
        dy = os.path.join(os.path.dirname(path), "params", "deploy.yaml")
        if os.path.isfile(dy):
            try:
                with open(dy) as f:
                    doc = yaml.safe_load(f) or {}
                doc["twist_command"] = lim
                with open(dy, "w") as f:
                    yaml.safe_dump(doc, f, sort_keys=False)
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] deploy.yaml twist_command not refreshed: {e}")

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """rsl_rl learn, optionally bounded by wall-clock (env XTERRA_WALLCLOCK_S).

        On the deadline the CURRENT policy is saved and logging closed cleanly, so
        a fixed-length HPC allocation never loses the last <save_interval> iterations.
        """
        limit = float(os.environ.get(WALLCLOCK_ENV, "0") or 0)
        if limit <= 0:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        t_end = time.time() + limit
        orig = self.alg.update

        def bounded_update():
            out = orig()
            if time.time() > t_end:
                raise _WallClockReached
            return out

        self.alg.update = bounded_update
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        except _WallClockReached:
            self.current_learning_iteration += 1
            print(f"[INFO] wall-clock limit {limit:.0f}s reached at iteration "
                  f"{self.current_learning_iteration}; saving and stopping")
            if self.logger.writer is not None:
                self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
                self.logger.stop_logging_writer()
        finally:
            self.alg.update = orig

    def export_mujica(self, path: str, skill_index: int = 0, selector: torch.nn.Module | None = None) -> str:
        actor = self.alg.get_policy()
        actor.eval()
        ts = torch.jit.script(actor.as_jit(skill_index=skill_index, selector=selector))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ts.save(path)
        return path

    def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
        self.export_mujica(os.path.join(path, filename))
