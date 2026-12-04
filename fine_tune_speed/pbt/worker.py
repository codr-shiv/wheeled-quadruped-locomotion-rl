"""Train ONE PBT segment from its instruction (fine_tune/PBT_PORT_PLAN.md C.2 steps 2-5, D.1, D.2, G.3).

usage: worker.py segment <instruction.json> [--config fine_tune/pbt.yaml] [--no-code-check] [--no-ww] [--dry]

  D.1  instruction valid, code hash = hub state, REF bundle SHA, parent SHA + params/, GPU free (<= 2 trainings)
  G.3  scripts/mjlab/train.py, task E2E-PBT, warm start from the parent with curriculum carry, KL anchor to REF,
       a per-segment copy of configs/pipeline.yaml with fine_tune.scales = the member's scales (user Q5)
  D.2  [XT_PBT_SCALES] line = the instruction's scales, warm start + terrain carry + anchor lines, last checkpoint,
       training health = run_pipeline.hard_failure on the segment's tfevents (user Q21)
  Q7   ww_probe (GPU, S4V env at its cap) right after training, before the next segment starts
  push out/ (checkpoint, params/, tfevents, console.log.gz), done.json LAST.
Exit 0 = done.json written (whatever the health); 3 = code mismatch / broken REF bundle (stop everything).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pathlib  # this repo's own code first, never the env's editable xterra_loco install
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import gzip
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import run_pipeline as rp  # noqa: E402

WARM_OK = "warm start: actor + critic transferred"
TERRAIN_OK = "terrain levels restored"


def segment_env(C: dict, H: Path, ins: dict, cfg_copy: Path) -> dict:
    import os

    meta = K.read_json(H / "ref" / "ref_meta.json")
    env = {k: v for k, v in os.environ.items() if k not in rp.LEGACY_ENV and k not in K.EXTRA_SCRUB}
    env.update({"XT_E2E_CONFIG": str(cfg_copy), "XT_E2E_CAP": repr(float(meta["cap"])),
                "XT_E2E_CARRIED": str(H / "ref" / "carried_ranges.json"), "XT_CARRY_CURRICULUM": "1",
                "XT_ANCHOR_BETA": f"{float(C['anchor_beta']):g}", "XT_ANCHOR_CKPT": str(H / "ref" / "model_REF.pt"),
                "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "4"),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    return env


def train_cmd(C: dict, H: Path, ins: dict) -> list[str]:
    import os

    return [K.PY, "scripts/mjlab/train.py", "--task", C["task"], "--num_envs", str(C["num_envs"]),
            "--device", os.environ.get("XT_DEVICE", "cuda:0"), "--max_iterations", str(ins["iters_arg"]),
            "--experiment_name", C["experiment"], "--run_name", K.run_name(C, ins["round"], ins["member"]),
            "--logger", "tensorboard", "--headless", "--seed", str(ins["seed"]),
            "--warm_start", str(H / ins["parent"]["path"])]


ENV_GROUPS = ("G1", "G2", "G3", "G4", "G5")   # e2e_env_cfg's speed-6 reward groups (G5 = the thigh_drive slot)


def env_scales(ins: dict, C: dict | None) -> dict:
    """speedmaxnew: the reward scales the ENV gets = REF's own scales (ref.scales: the robustness winner's G1..G5)
    x the member's G1..G5. G6 is not an env group (knee_wall weight, set in segment_config)."""
    base = ((C or {}).get("ref") or {}).get("scales") or {}
    return {g: round(float(base.get(g, 1.0)) * float(ins["scales"].get(g, 1.0)), 6) for g in ENV_GROUPS}


def segment_config(ins: dict, out: Path, C: dict | None = None) -> Path:
    """Per-segment copy of the base config whose ONLY difference is the fine_tune block (user Q5): scales, and
    freeze_forces from the instruction's env (search v2 option B; absent = False, i.e. round 1 as trained).
    Base = configs/pipeline.yaml (search v2) or, in speedmax mode, REF's own training config (C["ref"]["config"],
    e.g. configs/branches/speed6_stage5.yaml for X2) with fine_tune.mode = speedmax (five groups, G5 = thigh_drive)."""
    sm = C is not None and K.is_sm(C)
    base = rp.REPO / (C["ref"]["config"] if sm else "configs/pipeline.yaml")
    P = rp.load_cfg(base)
    if "fine_tune" in P:
        raise SystemExit(f"{base} already has a fine_tune block: the PBT owns fine_tune.scales")
    P["fine_tune"] = {"scales": dict(sorted(env_scales(ins, C).items())),
                      "freeze_forces": bool((ins.get("env") or {}).get("freeze_forces", False))}
    kw = (P.get("speed6") or {}).get("knee_wall")
    if kw:   # G6 = knee_wall weight multiplier (REF's base G6 x the member's)
        g6 = float((((C or {}).get("ref") or {}).get("scales") or {}).get("G6", 1.0)) * float(ins["scales"].get("G6", 1.0))
        kw["weight"] = round(float(kw["weight"]) * g6, 6)
    if sm:
        P["fine_tune"]["mode"] = "robustmaxnew"   # the env's group map (G1..G5) is robustmaxnew's; G6 is knee_wall above
        P["fine_tune"]["base_config"] = str(C["ref"]["config"])
        P["fine_tune"]["base_config_sha256"] = K.sha256(base)
    out.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(P, open(out, "w"), sort_keys=False)
    return out


def find_run(C: dict, ins: dict) -> Path | None:
    name = K.run_name(C, ins["round"], ins["member"])
    dirs = sorted((p for p in rp.TB_ROOT.rglob(f"*_{name}") if p.is_dir() and (p / "params").exists()),
                  key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def log_checks(C: dict, H: Path, ins: dict, text: str) -> dict:
    want = json.dumps({g: float(f) for g, f in env_scales(ins, C).items()}, sort_keys=True)
    seen = [ln.split("[XT_PBT_SCALES] ", 1)[1].strip() for ln in text.splitlines()
            if ln.startswith("[XT_PBT_SCALES] {")]
    m = rp.ANCHOR_LINE.findall(text)
    ref = str(H / "ref" / "model_REF.pt")
    frozen = [ln for ln in text.splitlines() if ln.startswith("[XT_PBT_FORCES] frozen ")]
    want_frozen = bool((ins.get("env") or {}).get("freeze_forces", False))
    return {"scales_seen": seen, "scales_ok": want in seen,
            "forces_frozen_seen": frozen[:1], "forces_ok": bool(frozen) == want_frozen,
            "warm_start_ok": WARM_OK in text and TERRAIN_OK in text,
            "anchor_ok": any(abs(float(b) - float(C["anchor_beta"])) < 1e-12 and r == ref for b, r in m)}


def s_per_it(text: str) -> float | None:
    v = [float(x) for x in re.findall(r"Iteration time:\s*([0-9.]+)s", text)]
    return statistics.median(v) if v else None


def health_of(chk: dict, run: Path | None, ckpt: Path | None) -> str:
    if ckpt is None:
        return "crashed"
    if not chk["scales_ok"]:
        return "hook_missing"
    if not chk.get("forces_ok", True):
        return "forces_mismatch"
    if not chk["warm_start_ok"]:
        return "warm_start_failed"
    if not chk["anchor_ok"]:
        return "anchor_missing"
    dirs = [run]
    P = rp.load_cfg()
    why = rp.hard_failure(rp.tb_series(dirs, "Loss/value"), rp.tb_series(dirs, "Policy/mean_std"),
                          rp.tb_series(dirs, "Train/mean_reward"), P,
                          [a + b for a, b in zip(rp.tb_series(dirs, "Episode_Termination/fell_over"),
                                                 rp.tb_series(dirs, "Episode_Termination/base_contact"))])
    return f"hard_failure: {why}" if why else "ok"


def ww_probe(C: dict, H: Path, ckpt: Path, out: Path) -> int:
    """Same-side wheel contacts, the S4V acceptance probe (run_pipeline.ww_count: S4V's env at its cap, 1024 robots
    x 1500 steps, seed 7). GPU: only between trainings."""
    K.wait_gpu(C, H, f"ww_probe {out}")
    return rp.ww_count(rp.load_cfg(), rp.load_state(), C["eval"]["ww_stage"], ckpt, out)


def gpu_probes(C: dict, H: Path, ckpt: Path, out: Path) -> dict:
    """speedmax GPU probes (docs/speed6/SPEEDMAX_METHOD.md), between trainings:
    * ww_probe exactly as train/branches/eval_speed6.py ran it for X2 (S4V's env, configs/pipeline.yaml, cap 6.5,
      S4V carried ranges, 1024 robots x 1500 steps, seed 7): same-side wheel contacts, falls after, near-miss shares;
    * selfcol_probe in REF's own training env (REF config, REF cap, hub carried ranges; 1024 x 1000 steps, seed 7):
      self-contact counts per kind.
    -> out/ww.json, out/selfcol.json, out/gpu.json ({"ww": .., "selfcol": ..})."""
    import speedmax as S

    out.mkdir(parents=True, exist_ok=True)
    meta = K.read_json(H / "ref" / "ref_meta.json")
    base = {k: v for k, v in __import__("os").environ.items() if k not in rp.LEGACY_ENV and k not in K.EXTRA_SCRUB}
    jobs = (("ww", [K.PY, "train/eval/ww_probe.py", "--task", "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V", "--ckpt",
                    str(ckpt), "--out", str(out / "ww.json")],
             {"OMP_NUM_THREADS": "2", "XT_E2E_CONFIG": str(K.REPO / "configs/pipeline.yaml"), "XT_E2E_CAP": "6.5",
              "XT_E2E_CARRIED": str(K.REPO / "logs/pipeline/S4V/carried_ranges.json")}),
            ("selfcol", [K.PY, "train/eval/selfcol_probe.py", "--task", "xTerra-Mjlab-Velocity-Dhav1w-E2E-S4V",
                         "--ckpt", str(ckpt), "--num-envs", "1024", "--steps", "1000", "--seed", "7",
                         "--out", str(out / "selfcol.json")],
             {"OMP_NUM_THREADS": "2", "XT_E2E_CONFIG": str(K.REPO / C["ref"]["config"]),
              "XT_E2E_CAP": repr(float(meta["cap"])), "XT_E2E_CARRIED": str(H / "ref" / "carried_ranges.json")}))
    for name, cmd, env in jobs:
        if (out / f"{name}.json").exists():
            continue
        env = {**env, "PYTHONPATH": str(K.REPO)}   # the probes import xterra_loco: THIS checkout's, not the editable install's
        K.wait_gpu(C, H, f"{name}_probe {out}")
        with open(out / f"{name}.log", "w") as f:
            rc = subprocess.call(cmd, cwd=K.REPO, stdout=f, stderr=subprocess.STDOUT, env={**base, **env})
        if not (out / f"{name}.json").exists():
            raise RuntimeError(f"{name}_probe rc {rc}, no {out / f'{name}.json'} (see {out / f'{name}.log'})")
    g = {"ww": S.ww_fields(K.read_json(out / "ww.json")), "selfcol": S.selfcol_fields(K.read_json(out / "selfcol.json")),
         "sha256": {f: K.sha256(out / f) for f in ("ww.json", "selfcol.json")}}
    K.write_json(out / "gpu.json", g)
    return g


def check_ref(H: Path) -> str | None:
    meta = K.read_json(H / "ref" / "ref_meta.json")
    if not meta:
        return "no ref_meta.json"
    if K.sha256(H / "ref" / "model_REF.pt") != meta["sha256"]:
        return "REF sha256 mismatch"
    if not (H / "ref" / "carried_ranges.json").exists():
        return "no ref/carried_ranges.json"
    return None


def run_segment(C: dict, H: Path, ins_path: Path, code_check: bool = True, do_ww: bool = True,
                dry: bool = False) -> int:
    ins = K.read_json(ins_path)
    M = ins_path.parent
    tag = f"r{ins['round']:02d}/{ins['member']}"
    if code_check and ins.get("code_hash") != K.code_hash(C):
        K.log(H, f"[worker] {tag}: code hash differs from the instruction's: STOP (all members must run the same code)")
        return 3
    why = check_ref(H)
    if why:
        K.log(H, f"[worker] {tag}: broken REF bundle ({why}): STOP")
        return 3
    started = K.now()

    def done(health: str, **kw) -> int:
        K.write_json(M / "done.json", {"round": ins["round"], "member": ins["member"], "health": health,
                                       "started": started, "ended": K.now(), "host": "local1", **kw})
        K.log(H, f"[worker] {tag}: done, health {health}")
        return 0

    bad = K.validate_instruction(ins, C)
    if bad:
        if dry:
            raise SystemExit(f"bad instruction: {bad}")
        return done("bad_instruction", reason=bad)
    parent = H / ins["parent"]["path"]
    if not dry and (not parent.exists() or K.sha256(parent) != ins["parent"]["sha256"]):
        return done("bad_parent", reason=f"{parent} missing or sha256 mismatch")
    if not dry and not (parent.parent / "params" / "deploy.yaml").exists():
        return done("bad_parent", reason=f"no params/deploy.yaml next to {parent}")
    cfg = segment_config(ins, M / "work" / "pipeline.yaml", C)
    env = segment_env(C, H, ins, cfg)
    cmd = train_cmd(C, H, ins)
    K.write_json(M / "work" / "launch.json", {"cmd": cmd, "env": {k: v for k, v in env.items()
                                                                  if k.startswith(("XT_", "OMP", "PYTORCH"))}})
    if dry:
        print(json.dumps(K.read_json(M / "work" / "launch.json"), indent=1))
        return 0
    run = ckpt = None
    text = ""
    for attempt in (1, 2):   # source D.2: a missing checkpoint is retried once, then "crashed"
        K.wait_gpu(C, H, f"segment {tag}")
        K.log(H, f"[worker] {tag}: training (attempt {attempt}) seed {ins['seed']} scales {ins['scales']} "
                 f"parent {ins['parent']['path']}")
        with open(M / "train.log", "w") as f:
            rc = subprocess.call(cmd, cwd=K.REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
        text = (M / "train.log").read_text(errors="replace")
        run = find_run(C, ins)
        c = run / K.last_ckpt_name(C) if run else None
        if c is not None and c.exists():
            ckpt = c
            break
        K.log(H, f"[worker] {tag}: no {K.last_ckpt_name(C)} after training (rc {rc})")
    chk = log_checks(C, H, ins, text)
    health = health_of(chk, run, ckpt)
    extra = {**chk, "run_dir": str(run) if run else None, "s_per_it": s_per_it(text)}
    if ckpt is None:
        return done(health, **extra)
    out = M / "out"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(ckpt, out / ckpt.name)
    shutil.copytree(run / "params", out / "params")
    for ev in run.glob("events.out.tfevents.*"):
        shutil.copy2(ev, out / ev.name)
    with open(M / "train.log", "rb") as fi, gzip.open(out / "console.log.gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    ww = None
    if do_ww and K.is_sm(C):
        ckpts_meta = {}
        extra_ck = run / "model_300.pt"
        if K.mode(C) == "speedmaxnew" and extra_ck.exists() and extra_ck.name != ckpt.name:
            shutil.copy2(extra_ck, out / "model_300.pt")
        for tag, ck_file, gdir in (
                [("m300", out / "model_300.pt", M / "eval_m300")]
                if (K.mode(C) == "speedmaxnew" and (out / "model_300.pt").exists()) else []
        ) + [("last", out / ckpt.name, M / "eval")]:
            for attempt in (1, 2):
                try:
                    g = gpu_probes(C, H, ck_file, gdir)
                    if tag == "last":
                        ww = g["ww"]["ww_events"]
                    ckpts_meta[tag] = {"ckpt": str(ck_file), "gpu": str(gdir / "gpu.json")}
                    break
                except Exception as e:  # noqa: BLE001
                    K.log(H, f"[worker] {tag} ({ck_file.name}): GPU probes failed (attempt {attempt}): {e}")
                    for f in ("ww.json", "selfcol.json", "gpu.json"):
                        (gdir / f).unlink(missing_ok=True)
        if K.mode(C) == "speedmaxnew" and ckpts_meta:
            (M / "eval").mkdir(parents=True, exist_ok=True)
            K.write_json(M / "eval" / "ckpts.json", ckpts_meta)
    elif do_ww:
        for attempt in (1, 2):
            try:
                ww = ww_probe(C, H, out / ckpt.name, M / "eval" / "ww.json")
                break
            except Exception as e:  # noqa: BLE001
                K.log(H, f"[worker] {tag}: ww_probe failed (attempt {attempt}): {e}")
                (M / "eval" / "ww.json").unlink(missing_ok=True)
    return done(health, path=str((out / ckpt.name).relative_to(H)), sha256=K.sha256(out / ckpt.name),
                ww_events=ww, **extra)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["segment"])
    ap.add_argument("instruction", type=Path)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-code-check", action="store_true")
    ap.add_argument("--no-ww", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    C = K.load_cfg(a.config)
    return run_segment(C, K.hub(C), a.instruction.resolve(), code_check=not a.no_code_check, do_ww=not a.no_ww,
                       dry=a.dry)


if __name__ == "__main__":
    sys.exit(main())
