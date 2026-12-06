"""Health check of a fine-tune run from its console log (smoke and during / after training; docs/finetune/FT2.md).

Reads every iteration block (train/branches/tb_from_console.parse) and flags, against the run's own early window
(iterations 50-99, after the warm-start reset recovers):
  HARD (exit 1):
    - a non-finite loss or metric; non-finite-observation terminations in > 5 % of iterations or > 0.5 in one
      (healthy runs: 0-2 of 300-500 iterations, <= 0.09; fewer is a WARN);
    - value loss > 5 x the run's median together with the action std up > 25 % (the collapse signature of S1);
    - mean reward < 50 % of the early window, or mean episode length < 70 % of it (training collapse / stall in the
      training env), over the last 20 iterations;
    - fell_over termination > 3 x the early window + 0.05 over the last 20 iterations;
  WARN (exit 0, printed):
    - self_collision termination > 1.5 x early + 0.2 over the last 20 iterations;
    - mean action std moved > 10 % from its start (FT2 keeps the std; entropy 0.01 can drift it);
    - anchor loss > 4 x the early window (the policy is leaving the anchor);
    - forward tracking (Episode_Reward/track_lin_vel_x_exp) < 80 % of the early window (speed loss in training);
    - --lanes: a configured lane that never fires (Curriculum/launch/share, launch/brake_share,
      loop_latency/obs_delay_share all > 0 at least once).
Smoke runs (< 100 iterations) only check HARD non-finite values and the lanes.

usage: check_training.py <train.log> [--lanes] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tb_from_console as T  # noqa: E402

LANES = ("Curriculum/launch/share", "Curriculum/launch/brake_share", "Curriculum/loop_latency/obs_delay_share")


def _mean(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if key in r and math.isfinite(r[key])]
    return sum(v) / len(v) if v else None


def check(rows: dict[int, dict], lanes: bool = False) -> dict:
    its = sorted(rows)
    hard, warn = [], []
    # A robot whose physics blew up (non-finite contact force, on a box edge) is reset; its first command is computed from
    # the NaN state and the env's NaN guard terminates it (nonfinite_obs). That iteration's command-tracking Metrics/*
    # read NaN. Seen 1-2 x per run in S70, S75, FT1, r75c: a WARN when it coincides with a nonfinite_obs termination.
    for it in its:
        d = rows[it]
        bad = [k for k, v in d.items() if not math.isfinite(v) and not k.startswith("Curriculum/xt_adr/")]
        guard_only = bad and all(k.startswith("Metrics/") for k in bad) and d.get("Episode_Termination/nonfinite_obs", 0) > 0
        if guard_only:
            warn.append(f"it {it}: non-finite {bad[:2]} with a NaN-guard reset (known, 1-2 per run)")
        elif bad:
            hard.append(f"it {it}: non-finite {bad[:4]}")
            break
    # the env's nonfinite_obs guard fires in healthy runs too (S70 / S75 / FT1: 1-2 of 300-500 iterations, <= 0.09)
    nf = [(i, rows[i].get("Episode_Termination/nonfinite_obs", 0.0)) for i in its]
    hits = [(i, v) for i, v in nf if v > 0]
    if hits and (len(hits) > 0.05 * len(its) or max(v for _, v in hits) > 0.5):
        hard.append(f"nonfinite_obs terminations in {len(hits)} / {len(its)} iterations (max {max(v for _, v in hits)})")
    elif hits:
        warn.append(f"nonfinite_obs terminations in {len(hits)} / {len(its)} iterations (normal: 0-2, <= 0.09)")
    if lanes:
        for k in LANES:
            if not any(rows[i].get(k, 0.0) > 0 for i in its):
                warn.append(f"lane never fired: {k}")
    out = {"iterations": len(its), "last": its[-1] if its else None}
    if len(its) >= 100:
        early = [rows[i] for i in its if 50 <= i < 100]
        late = [rows[i] for i in its[-20:]]
        vl = [rows[i]["Loss/value"] for i in its if "Loss/value" in rows[i]]
        med = statistics.median(vl)
        s0 = rows[its[0]].get("Policy/mean_std")
        for i in its:
            d = rows[i]
            if d.get("Loss/value", 0) > 5 * med and s0 and d.get("Policy/mean_std", s0) > 1.25 * s0:
                hard.append(f"it {i}: value loss {d['Loss/value']:.2f} > 5 x median {med:.2f} with std "
                            f"{s0:.2f} -> {d['Policy/mean_std']:.2f}")
                break
        cmp = {k: (_mean(early, k), _mean(late, k)) for k in (
            "Train/mean_reward", "Train/mean_episode_length", "Episode_Termination/fell_over",
            "Episode_Termination/self_collision", "Loss/anchor", "Episode_Reward/track_lin_vel_x_exp",
            "Policy/mean_std")}
        out["early_vs_last20"] = cmp
        e, l = cmp["Train/mean_reward"]
        if e and l is not None and l < 0.5 * e:
            hard.append(f"mean reward {l:.1f} < 50 % of early {e:.1f}")
        e, l = cmp["Train/mean_episode_length"]
        if e and l is not None and l < 0.7 * e:
            hard.append(f"episode length {l:.0f} < 70 % of early {e:.0f}")
        e, l = cmp["Episode_Termination/fell_over"]
        if e is not None and l is not None and l > 3 * e + 0.05:
            hard.append(f"fell_over {l:.3f} > 3 x early {e:.3f} + 0.05")
        e, l = cmp["Episode_Termination/self_collision"]
        if e is not None and l is not None and l > 1.5 * e + 0.2:
            warn.append(f"self_collision {l:.3f} > 1.5 x early {e:.3f} + 0.2")
        e, l = cmp["Loss/anchor"]
        if e and l is not None and l > 4 * e:
            warn.append(f"anchor loss {l:.4f} > 4 x early {e:.4f}")
        e, l = cmp["Episode_Reward/track_lin_vel_x_exp"]
        if e and l is not None and l < 0.8 * e:
            warn.append(f"forward tracking {l:.3f} < 80 % of early {e:.3f}")
        sl = cmp["Policy/mean_std"][1]
        if s0 and sl is not None and abs(sl - s0) > 0.1 * s0:
            warn.append(f"action std {s0:.2f} -> {sl:.2f} (> 10 %)")
    out.update({"hard": hard, "warn": warn, "ok": not hard})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--lanes", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    r = check(T.parse(a.log), a.lanes)
    for x in r["hard"]:
        print("HARD", x)
    for x in r["warn"]:
        print("WARN", x)
    for k, (e, l) in (r.get("early_vs_last20") or {}).items():
        print(f"     {k}: early {e} -> last20 {l}")
    print(f"{'OK' if r['ok'] else 'FAIL'}: {r['iterations']} iterations (last {r['last']})")
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
