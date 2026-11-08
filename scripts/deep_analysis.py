#!/usr/bin/env python3
"""Deep analysis of one rsl_rl / mjlab training run.

Reads everything it can find about the run and writes plots, tables and a report:
  * TensorBoard event files (every logged scalar, every iteration)
  * the training stdout log (iteration tables, [NAN-GUARD] events, warnings, tracebacks)
  * the model_*.pt checkpoints (how much the weights changed between saves)
  * optional eval output: a speed-sweep CSV and/or the eval_policy runs.csv

Works on a run that is still training. If the event files are missing it rebuilds the
scalars from the stdout log instead.

  python scripts/deep_analysis.py logs/him_rsl_rl/mjlab/highspeed/highspeed/<run> \\
      --stdout-log logs/twofold_6k.stdout.log --sweep sweep_3600.csv

Options:
  --out DIR            output folder (default analysis/deep/<run name>)
  --smooth N           moving-average window in iterations (default about n/40)
  --sweep CSV          speed-sweep CSV (columns like cmd_vx, p50, p90, frac_reach90, fell_frac)
  --eval-runs CSV      eval_policy runs.csv (default: auto-find under analysis/hs_dhav1w/<run>/)
  --no-checkpoints     skip loading model_*.pt (needs torch; loads at most --max-ckpts files)
  --max-ckpts N        sample at most N checkpoints (default 40)

Outputs in the output folder: report.md, deep_report.pdf (all figures), all_scalars_summary.csv,
milestones.csv, phases.csv and numbered PNGs (01_overview.png ...).

Everything labelled "heuristic" below is a rule of thumb for orientation, not a ground truth.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

RET, LEN = "Train/mean_reward", "Train/mean_episode_length"
FPS, STD, LR = "Perf/total_fps", "Policy/mean_std", "Loss/learning_rate"
TERM, REW, CUR, MET = "Episode_Termination/", "Episode_Reward/", "Curriculum/", "Metrics/"
TW = "Curriculum/twofold/"
ROLLING_LIMIT = 3.44      # README: wheels cannot exceed 40 rad/s -> 40 * 0.086 m
LEADERBOARD = [(5.15, "best team (README, 4 Nov)"), (5.54, "xTerra baseline (README)")]


# ----------------------------------------------------------------------------- utils
def smooth(y, w):
    y = np.asarray(y, float)
    if len(y) == 0:
        return y
    c = np.cumsum(np.insert(np.nan_to_num(y), 0, 0.0))
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(i - w, 0)
    return (c[i] - c[lo]) / (i - lo)


def rolling_std(y, w):
    y = np.nan_to_num(np.asarray(y, float))
    c1, c2 = np.cumsum(np.insert(y, 0, 0.0)), np.cumsum(np.insert(y * y, 0, 0.0))
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(i - w, 0)
    n = i - lo
    m = (c1[i] - c1[lo]) / n
    return np.sqrt(np.maximum((c2[i] - c2[lo]) / n - m * m, 0.0))


def stats(y):
    n = len(y)
    k = max(3, n // 10)
    last10 = float(np.nanmean(y[-k:]))
    prev10 = float(np.nanmean(y[-2 * k:-k])) if n >= 2 * k else float("nan")
    span = float(np.nanmax(y) - np.nanmin(y)) or 1e-12
    trend = (last10 - prev10) / span if prev10 == prev10 else float("nan")
    return dict(n=n, first=float(y[0]), last=float(y[-1]), min=float(np.nanmin(y)),
                max=float(np.nanmax(y)), last10=last10, prev10=prev10, trend=trend)


def tword(t):
    if t != t:
        return "n/a"
    return "rising" if t > 0.05 else "falling" if t < -0.05 else "flat"


def first_cross(x, y, thr, above=True):
    idx = np.where(y >= thr)[0] if above else np.where(y <= thr)[0]
    return float(x[idx[0]]) if len(idx) else None


def clean(x, y, wt):
    o = np.argsort(x, kind="stable")
    x, y, wt = x[o], y[o], wt[o]
    keep = np.ones(len(x), bool)
    keep[:-1] = x[1:] != x[:-1]          # duplicate steps (resumed runs): keep the last
    return x[keep], y[keep], wt[keep]


class Out:
    def __init__(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.d, self.n = d, 0
        self.pdf = PdfPages(d / "deep_report.pdf")

    def save(self, fig, name):
        self.n += 1
        p = self.d / f"{self.n:02d}_{name}.png"
        fig.savefig(p, dpi=130)
        self.pdf.savefig(fig)
        plt.close(fig)
        print(f"[deep] figure {p.name}")
        return p

    def close(self):
        self.pdf.close()


# ----------------------------------------------------------------------------- loading
def load_tb(run: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("[deep] tensorboard is not installed; will try the stdout log only")
        return {}
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for t in acc.Tags().get("scalars", []):
        ev = acc.Scalars(t)
        if not ev:
            continue
        data[t] = clean(np.array([e.step for e in ev], float), np.array([e.value for e in ev], float),
                        np.array([e.wall_time for e in ev], float))
    return data


ANSI = re.compile(r"\x1b\[[0-9;]*m|\[\d+m")
IT_RE = re.compile(r"Learning iteration\s+(\d+)\s*/\s*(\d+)")
SEC_RE = re.compile(r"^-{3,}\s*([A-Za-z ]+?)\s*-{3,}\s*$")
KV_RE = re.compile(r"^\s*([A-Za-z0-9_./ \-%]+?):\s+(-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?)\s*$")
SEC_PREFIX = {"Episode Reward": REW, "Episode Termination": TERM, "Episode Metrics": "Episode_Metrics/",
              "Curriculum": CUR, "Metrics": MET}
PPO_MAP = {"mean value loss": "Loss/value", "mean surrogate loss": "Loss/surrogate",
           "mean entropy loss": "Loss/entropy", "learning rate": LR, "mean action std": STD,
           "mean reward": RET, "mean episode length": LEN, "Steps per second": FPS}


def parse_stdout(path: Path):
    """Return (scalars dict rebuilt from iteration tables, nan_guard_events, warning counter, tracebacks)."""
    rows, cur, section = {}, None, ""
    nan_events, pending = [], []
    warns, tracebacks = Counter(), 0
    for raw in path.read_text(errors="ignore").splitlines():
        line = ANSI.sub("", raw)
        if "NAN-GUARD" in line:
            pending.append(line.strip())
        if "UserWarning" in line:
            warns[line.split("UserWarning:")[-1].strip()[:90]] += 1
        elif line.startswith("WARNING"):
            warns[line.strip()[:90]] += 1
        if line.startswith("Traceback"):
            tracebacks += 1
        m = IT_RE.search(line)
        if m:
            cur = int(m.group(1))
            rows.setdefault(cur, {})
            nan_events += [(cur, p) for p in pending]
            pending, section = [], "PPO"
            continue
        if cur is None:
            continue
        s = SEC_RE.match(line.strip())
        if s:
            section = s.group(1).strip()
            continue
        mt = re.search(r"Collection / learning time:\s*([\d.]+)s\s*/\s*([\d.]+)s", line)
        if mt:
            rows[cur]["Perf/collection_time"], rows[cur]["Perf/learning_time"] = float(mt.group(1)), float(mt.group(2))
            continue
        kv = KV_RE.match(line)
        if not kv:
            continue
        key, val = kv.group(1).strip(), float(kv.group(2).replace(",", ""))
        if section in SEC_PREFIX:
            rows[cur][SEC_PREFIX[section] + key] = val
        elif key in PPO_MAP:
            rows[cur][PPO_MAP[key]] = val
    data = {}
    tags = {t for r in rows.values() for t in r}
    for t in tags:
        xs = np.array(sorted(i for i, r in rows.items() if t in r), float)
        ys = np.array([rows[int(i)][t] for i in xs], float)
        data[t] = (xs, ys, np.full(len(xs), np.nan))
    return data, nan_events, warns, tracebacks


# ----------------------------------------------------------------------------- derived series
def fall_share(data):
    if TERM + "fell_over" not in data:
        return None
    x, f, _ = data[TERM + "fell_over"]
    tot = np.zeros_like(f)
    for t, v in data.items():
        if t.startswith(TERM) and len(v[1]) == len(f):
            tot = tot + v[1]
    return x, np.where(tot > 0, f / np.where(tot > 0, tot, 1), 0.0)


def pick(data, *cands):
    for c in cands:
        if c in data:
            return c
    return None


def sub(data, prefix, *subs):
    for t in data:
        if t.startswith(prefix) and all(s in t.lower() for s in subs):
            return t
    return None


def panel(ax, x, y, title, w, ylim=None, raw=True):
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)
    if raw:
        ax.plot(x, y, color="tab:blue", alpha=0.3, linewidth=0.7)
    ax.plot(x, smooth(y, w), color="tab:orange", linewidth=1.5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("iteration", fontsize=7)


def missing(ax, title, why=""):
    ax.set_title(title, fontsize=9)
    ax.text(0.5, 0.5, f"not available\n{why}", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    ax.set_xticks([]), ax.set_yticks([])


# ----------------------------------------------------------------------------- figures
def fig_overview(data, out, w, name):
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    for a, (tag, title) in zip(ax.ravel()[:2], [(RET, "episode return"), (LEN, "episode length")]):
        panel(a, data[tag][0], data[tag][1], title, w) if tag in data else missing(a, title, tag)
    fs = fall_share(data)
    panel(ax[0, 2], fs[0], fs[1], "fall share of episode ends", w, (0, 1)) if fs else missing(ax[0, 2], "fall share")
    for a, (tag, title) in zip(ax[1], [(pick(data, MET + "twist/error_vel_xy"), "velocity error xy [m/s]"),
                                       (pick(data, TW + "cap_x"), "forward cap_x [m/s]"),
                                       (pick(data, FPS), "env steps / s")]):
        panel(a, data[tag][0], data[tag][1], title, w) if tag else missing(a, title)
    fig.suptitle(f"{name}: overview", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.save(fig, "overview")


def fig_learning(data, out, w, name):
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    if RET in data:
        x, y, _ = data[RET]
        sm = smooth(y, w)
        panel(ax[0, 0], x, y, "return (raw, smoothed) with best-so-far", w)
        ax[0, 0].plot(x, np.maximum.accumulate(sm), color="green", linewidth=1, linestyle="--")
        gap = max(w, 5)
        slope = (sm[gap:] - sm[:-gap]) / gap * 100
        ax[0, 1].plot(x[gap:], slope, color="tab:purple")
        ax[0, 1].axhline(0, color="k", linewidth=0.6)
        ax[0, 1].set_title("return improvement per 100 iterations", fontsize=9)
        ax[0, 2].plot(x, rolling_std(y, w), color="tab:red")
        ax[0, 2].set_title("return noise (rolling std)", fontsize=9)
        ax[1, 0].plot(x, np.maximum.accumulate(sm) - sm, color="tab:brown")
        ax[1, 0].set_title("drawdown from best smoothed return", fontsize=9)
    for a in ax[0, 1:].ravel().tolist() + [ax[1, 0]]:
        a.grid(alpha=0.3), a.tick_params(labelsize=7), a.set_xlabel("iteration", fontsize=7)
    if LEN in data:
        panel(ax[1, 1], data[LEN][0], data[LEN][1], "episode length", w)
    fs = fall_share(data)
    panel(ax[1, 2], fs[0], fs[1], "fall share of episode ends", w, (0, 1)) if fs else missing(ax[1, 2], "fall share")
    fig.suptitle(f"{name}: learning dynamics", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.save(fig, "learning_dynamics")


def fig_curriculum(data, out, w, name):
    fig, ax = plt.subplots(3, 3, figsize=(14, 10))
    A = ax.ravel()

    def lines(a, tags, title, hlines=()):
        a.set_title(title, fontsize=9), a.grid(alpha=0.3), a.tick_params(labelsize=7)
        got = False
        for t in tags:
            if t in data:
                got = True
                a.plot(data[t][0], smooth(data[t][1], w), label=t.split("/")[-1], linewidth=1.3)
        for v, lab in hlines:
            a.axhline(v, color="k", linestyle="--", linewidth=0.8)
        if got:
            a.legend(fontsize=6)
        else:
            missing(a, title)

    lines(A[0], [TW + "cap_x"], "forward cap_x", [(ROLLING_LIMIT, "rolling limit")])
    A[0].text(0.02, 0.9, f"dashed = {ROLLING_LIMIT} m/s rolling limit", transform=A[0].transAxes, fontsize=7)
    lines(A[1], [TW + "cap_y", TW + "cap_yaw"], "lateral / yaw caps")
    xs = data.get(TW + "x_status")
    A[2].set_title("forward-gate status share (windowed)", fontsize=9)
    if xs is not None:
        x, s, _ = xs
        names = [(-1, "retreat"), (0, "wait"), (1, "hold"), (2, "pass"), (3, "expand")]
        ww = max(w, 10)
        stack = [smooth((np.round(s) == v).astype(float), ww) for v, _ in names]
        A[2].stackplot(x, stack, labels=[n for _, n in names], alpha=0.8)
        A[2].legend(fontsize=6, loc="upper right"), A[2].set_ylim(0, 1)
    else:
        missing(A[2], "gate status")
    he, ht = data.get(TW + "hi_err"), data.get(TW + "hi_tgt")
    A[3].set_title("high-speed band: error and target [m/s]", fontsize=9)
    if he and ht:
        A[3].plot(he[0], smooth(he[1], w), label="hi_err"), A[3].plot(ht[0], smooth(ht[1], w), label="hi_tgt")
        A[3].legend(fontsize=6)
    else:
        missing(A[3], "hi_err/hi_tgt")
    A[4].set_title("gates (dashed = friend's limits)", fontsize=9)
    got = False
    for t, lim, c in [(TW + "hi_falls", 0.15, "tab:red"), (TW + "lo_err", 0.25, "tab:blue"),
                      (TW + "stand_speed", 0.25, "tab:green")]:
        if t in data:
            got = True
            A[4].plot(data[t][0], smooth(data[t][1], w), color=c, label=t.split("/")[-1])
            A[4].axhline(lim, color=c, linestyle="--", linewidth=0.8)
    A[4].legend(fontsize=6) if got else missing(A[4], "gates")
    A[4].grid(alpha=0.3), A[4].tick_params(labelsize=7)
    lines(A[5], [TW + "y_err", TW + "yaw_err"], "lateral / yaw error")
    terr = sorted(t for t in data if t.startswith(CUR + "terrain_levels/"))
    A[6].set_title("terrain levels", fontsize=9), A[6].grid(alpha=0.3), A[6].tick_params(labelsize=7)
    for t in terr:
        A[6].plot(data[t][0], smooth(data[t][1], w), label=t.split("/")[-1], linewidth=1.8 if t.endswith("mean") else 1)
    A[6].legend(fontsize=5) if terr else missing(A[6], "terrain levels")
    lines(A[7], [TW + "rho"], "rho (robustness level)")
    caps = data.get(TW + "cap_x")
    A[8].set_title("cap_x milestones (iteration of first crossing)", fontsize=9), A[8].axis("off")
    if caps:
        txt = []
        for thr in (1.0, 1.4, 2.0, 3.0, ROLLING_LIMIT, 4.0, 5.0):
            it = first_cross(caps[0], caps[1], thr)
            txt.append(f"cap_x >= {thr:<5}: " + (f"iteration {it:.0f}" if it is not None else "never"))
        A[8].text(0.05, 0.9, "\n".join(txt), va="top", family="monospace", fontsize=9)
    fig.suptitle(f"{name}: curriculum", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.save(fig, "curriculum")


def fig_rewards(data, out, w, name):
    rew = sorted(t for t in data if t.startswith(REW))
    if not rew:
        return {}
    n = len(rew)
    cols = 6
    fig, ax = plt.subplots((n + cols - 1) // cols, cols, figsize=(3.4 * cols, 2.3 * ((n + cols - 1) // cols)), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, t in zip(ax.ravel(), rew):
        a.axis("on")
        panel(a, data[t][0], data[t][1], t[len(REW):], w)
    fig.suptitle(f"{name}: every reward term", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.save(fig, "reward_terms")

    # stacked contribution
    L = min(len(data[t][1]) for t in rew)
    xs = data[rew[0]][0][:L]
    M = np.array([smooth(data[t][1][:L], w) for t in rew])
    order = np.argsort(-np.abs(M.mean(axis=1)))
    top = [i for i in order[:8]]
    rest = [i for i in order[8:]]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for sign, a, title in ((1, ax[0], "positive terms"), (-1, ax[1], "negative terms")):
        sel = [i for i in top if (M[i].mean() > 0) == (sign > 0)]
        ys = [M[i] for i in sel]
        labs = [rew[i][len(REW):] for i in sel]
        other = sum((M[i] for i in rest if (M[i].mean() > 0) == (sign > 0)), np.zeros(L))
        if np.any(other != 0):
            ys.append(other), labs.append("other")
        if ys:
            a.stackplot(xs, ys, labels=labs, alpha=0.85)
            a.legend(fontsize=7, loc="best")
        a.set_title(f"{title} (smoothed, per-episode)", fontsize=10), a.grid(alpha=0.3), a.set_xlabel("iteration")
    fig.tight_layout()
    out.save(fig, "reward_stack")

    # phase heatmap + correlation with return
    th = np.array_split(np.arange(L), 3)
    P = np.array([[data[t][1][:L][ix].mean() for ix in th] for t in rew])
    fig, ax = plt.subplots(1, 2, figsize=(14, max(5, 0.25 * n)))
    sc = np.abs(P).max(axis=1, keepdims=True)
    sc[sc == 0] = 1
    im = ax[0].imshow(P / sc, aspect="auto", cmap="coolwith" if False else "coolwarm", vmin=-1, vmax=1)
    ax[0].set_xticks(range(3)), ax[0].set_xticklabels(["early third", "middle third", "late third"], fontsize=8)
    ax[0].set_yticks(range(n)), ax[0].set_yticklabels([t[len(REW):] for t in rew], fontsize=6)
    ax[0].set_title("term mean per phase (each row scaled to its own max)", fontsize=9)
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    corr = {}
    if RET in data:
        r = np.diff(smooth(data[RET][1][:L], w))
        for t in rew:
            d = np.diff(smooth(data[t][1][:L], w))
            if d.std() > 0 and r.std() > 0:
                corr[t] = float(np.corrcoef(d, r)[0, 1])
        items = sorted(corr.items(), key=lambda kv: kv[1])
        ax[1].barh([k[len(REW):] for k, _ in items], [v for _, v in items], color="tab:blue")
        ax[1].tick_params(labelsize=6), ax[1].grid(alpha=0.3)
        ax[1].set_title("correlation of term changes with return changes\n(smoothed first differences; correlation, not causation)", fontsize=9)
    fig.tight_layout()
    out.save(fig, "reward_phases_and_correlation")
    return corr


def fig_terminations(data, out, w, name):
    term = sorted(t for t in data if t.startswith(TERM))
    if not term:
        return
    L = min(len(data[t][1]) for t in term)
    xs = data[term[0]][0][:L]
    M = np.array([smooth(data[t][1][:L], w) for t in term])
    tot = M.sum(axis=0)
    tot[tot == 0] = 1
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].stackplot(xs, M / tot, labels=[t[len(TERM):] for t in term], alpha=0.85)
    ax[0].set_ylim(0, 1), ax[0].legend(fontsize=7, loc="lower right")
    ax[0].set_title("share of episode ends by cause", fontsize=10)
    for t in term:
        if not t.endswith("time_out"):
            ax[1].plot(data[t][0], smooth(data[t][1], w), label=t[len(TERM):])
    ax[1].legend(fontsize=7), ax[1].set_title("failure terminations (raw units, smoothed)", fontsize=10)
    for a in ax:
        a.grid(alpha=0.3), a.set_xlabel("iteration")
    fig.suptitle(f"{name}: terminations", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.save(fig, "terminations")


def fig_ppo(data, out, w, name):
    tags = [t for t in data if t.startswith(("Loss/", "Policy/"))]
    if not tags:
        return
    cols = 3
    fig, ax = plt.subplots((len(tags) + cols - 1) // cols, cols, figsize=(13, 3 * ((len(tags) + cols - 1) // cols)), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, t in zip(ax.ravel(), sorted(tags)):
        a.axis("on")
        panel(a, data[t][0], data[t][1], t, w)
    if RET in data and STD in data:
        L = min(len(data[RET][1]), len(data[STD][1]))
        a = ax.ravel()[len(tags)] if len(tags) < ax.size else None
        if a is not None:
            a.axis("on")
            sc = a.scatter(data[STD][1][:L], data[RET][1][:L], c=data[RET][0][:L], s=5, cmap="viridis")
            a.set_xlabel("mean action std", fontsize=7), a.set_ylabel("return", fontsize=7)
            a.set_title("return vs action std (colour = iteration)", fontsize=9), a.tick_params(labelsize=7)
    fig.suptitle(f"{name}: PPO diagnostics", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out.save(fig, "ppo_diagnostics")


def fig_perf(data, out, w, name):
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    if FPS in data:
        panel(ax[0, 0], data[FPS][0], data[FPS][1], "env steps / s", w)
    else:
        missing(ax[0, 0], "env steps/s")
    for a, (t, ti) in zip(ax[0, 1:], [("Perf/collection_time", "simulation time / iter [s]"),
                                      ("Perf/learning_time", "PPO update time / iter [s]")]):
        panel(a, data[t][0], data[t][1], ti, w) if t in data else missing(a, ti)
    ref = data.get(RET) or next(iter(data.values()))
    wt = ref[2]
    if np.isfinite(wt).all() and len(wt) > 2:
        dt = np.diff(wt)
        ok = (dt > 0)
        med = np.median(dt[ok])
        ax[1, 0].plot(ref[0][1:][ok], dt[ok], color="tab:blue", alpha=0.4, linewidth=0.7)
        ax[1, 0].plot(ref[0][1:][ok], smooth(dt[ok], w), color="tab:orange")
        ax[1, 0].set_ylim(0, min(np.percentile(dt[ok], 99.5) * 1.2, med * 6))
        ax[1, 0].set_title(f"wall seconds per iteration (median {med:.2f})", fontsize=9)
        ax[1, 1].plot(ref[0], (wt - wt[0]) / 3600, color="tab:green")
        ax[1, 1].set_title("cumulative wall time [h]", fontsize=9)
        ax[1, 2].hist(dt[ok], bins=60, color="tab:gray")
        ax[1, 2].set_title("iteration-time histogram", fontsize=9)
        slow = int((dt[ok] > 1.5 * med).sum())
        ax[1, 2].text(0.55, 0.85, f"{slow} iterations > 1.5x median", transform=ax[1, 2].transAxes, fontsize=8)
    else:
        for a, t in zip(ax[1], ["wall s/iter", "cumulative h", "histogram"]):
            missing(a, t, "no wall-clock times (rebuilt from stdout)")
    for a in ax.ravel():
        a.grid(alpha=0.3), a.tick_params(labelsize=7)
    fig.suptitle(f"{name}: throughput and wall-clock", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.save(fig, "throughput")


def fig_tracking(data, out, w, name):
    lanes = sorted({m.group(1) for t in data for m in [re.match(MET + r"twist/((?:band|lo)_[a-z]+)_cnt$", t)] if m})
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    A = ax.ravel()
    k = 0
    for title, f in [("mean error per sample (err / cnt)", lambda e, c, m: e / np.where(c > 0, c, np.nan)),
                     ("relative error (err / mag)", lambda e, c, m: e / np.where(m > 0, m, np.nan))]:
        a = A[k]
        k += 1
        a.set_title(title, fontsize=9), a.grid(alpha=0.3), a.tick_params(labelsize=7)
        got = False
        for ln in lanes:
            e, c, m = (data.get(f"{MET}twist/{ln}_{s}") for s in ("err", "cnt", "mag"))
            if e and c and m:
                got = True
                L = min(len(e[1]), len(c[1]), len(m[1]))
                a.plot(e[0][:L], smooth(np.nan_to_num(f(e[1][:L], c[1][:L], m[1][:L])), w), label=ln)
        a.legend(fontsize=6) if got else missing(a, title)
    for a, tags, title in [(A[2], [TW + "hi_err", TW + "lo_err", TW + "y_err", TW + "yaw_err"], "curriculum tracking errors"),
                           (A[3], [MET + "twist/error_vel_xy", MET + "twist/error_vel_yaw"], "twist error (xy, yaw)"),
                           (A[4], [MET + "base_pose/error_height", MET + "base_pose/error_orientation"], "base pose errors")]:
        a.set_title(title, fontsize=9), a.grid(alpha=0.3), a.tick_params(labelsize=7)
        got = False
        for t in tags:
            if t in data:
                got = True
                a.plot(data[t][0], smooth(data[t][1], w), label=t.split("/")[-1])
        a.legend(fontsize=6) if got else missing(a, title)
    nd = [t for t in (MET + "twist/expected_net_dx", MET + "twist/expected_net_dy") if t in data]
    A[5].set_title("expected net displacement", fontsize=9), A[5].grid(alpha=0.3), A[5].tick_params(labelsize=7)
    for t in nd:
        A[5].plot(data[t][0], smooth(data[t][1], w), label=t.split("/")[-1])
    A[5].legend(fontsize=6) if nd else missing(A[5], "expected net displacement")
    fig.suptitle(f"{name}: command tracking", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.save(fig, "tracking")


def fig_heatmap(data, out, w, name):
    tags = sorted(t for t in data if len(data[t][1]) > 5 and np.nanstd(data[t][1]) > 1e-12)
    if not tags:
        return
    xmax = max(data[t][0].max() for t in tags)
    grid = np.linspace(0, xmax, 240)
    rows = []
    for t in tags:
        x, y, _ = data[t]
        s = smooth(y, w)
        z = np.interp(grid, x, s)
        rows.append((z - z.mean()) / (z.std() or 1))
    fig, ax = plt.subplots(figsize=(13, max(6, 0.17 * len(tags))))
    im = ax.imshow(np.array(rows), aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5,
                   extent=[0, xmax, len(tags), 0])
    ax.set_yticks(np.arange(len(tags)) + 0.5), ax.set_yticklabels(tags, fontsize=5)
    ax.set_xlabel("iteration")
    ax.set_title(f"{name}: every metric, z-scored over time (blue low, red high)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    out.save(fig, "all_metrics_heatmap")


def load_ckpts(run: Path, every_max: int):
    import torch
    files = sorted(run.glob("model_*.pt"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if len(files) > every_max:
        idx = sorted({int(round(i)) for i in np.linspace(0, len(files) - 1, every_max)})
        files = [files[i] for i in idx]
    res, keys_seen = [], None
    for p in files:
        d = torch.load(p, map_location="cpu", weights_only=False)
        keys_seen = list(d.keys()) if isinstance(d, dict) else None
        parts = {}
        for k, v in (d.items() if isinstance(d, dict) else []):
            if "state_dict" in k and k != "optimizer_state_dict" and isinstance(v, dict):
                tag = "actor" if "actor" in k else "critic" if "critic" in k else k
                vs = [t.detach().cpu().numpy().astype(np.float64).ravel() for t in v.values() if hasattr(t, "detach")]
                if vs:
                    parts[tag] = np.concatenate(vs)
        res.append((int(re.search(r"(\d+)", p.stem).group(1)), parts))
    return res, keys_seen


def fig_checkpoints(run, out, name, max_ckpts):
    try:
        res, keys = load_ckpts(run, max_ckpts)
    except ImportError:
        return "torch is not installed here, checkpoint analysis skipped.", None
    except Exception as e:  # noqa: BLE001
        return f"checkpoint loading failed: {e}", None
    if len(res) < 3 or not any(p for _, p in res):
        return f"fewer than 3 usable checkpoints (top-level keys seen: {keys}).", None
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    summary = []
    for part in sorted({k for _, p in res for k in p}):
        its = [i for i, p in res if part in p]
        W = [p[part] for _, p in res if part in p]
        rel, cos, xs = [], [], []
        prev_d = None
        for j in range(1, len(W)):
            d = W[j] - W[j - 1]
            gap = max(its[j] - its[j - 1], 1)
            rel.append(np.linalg.norm(d) / (np.linalg.norm(W[j - 1]) or 1) / gap * 100)
            if prev_d is not None:
                cos.append(float(d @ prev_d / ((np.linalg.norm(d) * np.linalg.norm(prev_d)) or 1)))
            else:
                cos.append(np.nan)
            prev_d = d
            xs.append(its[j])
        ax[0].plot(xs, rel, marker="o", markersize=3, label=part)
        ax[1].plot(xs, cos, marker="o", markersize=3, label=part)
        ax[2].plot(its, [np.linalg.norm(x) for x in W], marker="o", markersize=3, label=part)
        k = max(2, len(rel) // 4)
        summary.append(f"- {part}: relative weight change per 100 iterations went from {np.mean(rel[:k]):.4f} (early) "
                       f"to {np.mean(rel[-k:]):.4f} (late); late-stage update direction consistency (cosine) "
                       f"{np.nanmean(cos[-k:]):+.2f}")
    ax[0].set_title("relative weight change per 100 iterations", fontsize=9)
    ax[1].set_title("cosine of successive weight updates\n(near 0 = noisy/settled, near 1 = still drifting one way)", fontsize=9)
    ax[2].set_title("weight norm", fontsize=9)
    for a in ax:
        a.grid(alpha=0.3), a.legend(fontsize=7), a.set_xlabel("checkpoint iteration"), a.tick_params(labelsize=7)
    fig.suptitle(f"{name}: checkpoints ({len(res)} sampled)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.save(fig, "checkpoint_drift")
    return "\n".join(summary), keys


def fig_nan(nan_events, n_it, out, name):
    if not nan_events:
        return
    its = np.array([i for i, _ in nan_events], float)
    bins = np.linspace(0, max(n_it, its.max() + 1), 60)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.hist(its, bins=bins, color="tab:red")
    ax.set_title(f"{name}: [NAN-GUARD] events per iteration range ({len(nan_events)} total)", fontsize=10)
    ax.set_xlabel("iteration"), ax.grid(alpha=0.3)
    fig.tight_layout()
    out.save(fig, "nan_guard_events")


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_csv_cols(path):
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    cols = {}
    for h in rd.fieldnames or []:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[h]))
            except (TypeError, ValueError):
                vals.append(np.nan)
        cols[h] = np.array(vals)
    return cols, rows


def find_col(cols, *pats):
    for p in pats:
        for h in cols:
            if p in _norm(h):
                return h
    return None


def fig_sweep(path, out, name):
    cols, _ = read_csv_cols(path)
    cmd = find_col(cols, "cmdvx", "cmd")
    if not cmd:
        return f"sweep CSV columns not recognised: {list(cols)}"
    o = np.argsort(cols[cmd])
    X = cols[cmd][o]
    m, p50, p90 = (find_col(cols, *k) for k in (("achievedmean", "meanvx", "achieved"), ("p50", "median"), ("p90",)))
    reach, fell, err = (find_col(cols, *k) for k in (("reach90",), ("fellfrac", "fell"), ("errmean", "err")))
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    a.plot([0, X.max()], [0, X.max()], "k:", linewidth=0.8, label="ideal")
    for c, lab in ((m, "mean"), (p50, "p50"), (p90, "p90")):
        if c:
            a.plot(X, cols[c][o], marker="o", label=lab)
    a.axvline(ROLLING_LIMIT, color="gray", linestyle="--", linewidth=0.8)
    a.text(ROLLING_LIMIT, 0.02, " rolling limit", fontsize=7, transform=a.get_xaxis_transform())
    for v, lab in LEADERBOARD:
        if v < max(X.max(), 6):
            a.axhline(v, color="tab:green", linestyle=":", linewidth=0.8)
            a.text(0.01, v, lab, fontsize=6, color="tab:green")
    a.set_title("achieved vx vs commanded vx", fontsize=10), a.legend(fontsize=7)
    a = ax[0, 1]
    for c, lab in ((reach, "fraction reaching 90% of command"), (fell, "fall fraction")):
        if c:
            a.plot(X, cols[c][o], marker="o", label=lab)
    a.set_title("reliability across the command range", fontsize=10), a.legend(fontsize=7)
    a = ax[1, 0]
    if err:
        a.plot(X, cols[err][o], marker="o", color="tab:red")
    a.set_title("mean tracking error", fontsize=10)
    a = ax[1, 1]
    extra = [h for h in cols if any(k in _norm(h) for k in ("tqp99", "torque", "wheelspeed"))]
    for h in extra[:6]:
        a.plot(X, cols[h][o], marker="o", label=h)
    a.legend(fontsize=6) if extra else a.text(0.5, 0.5, "no torque / wheel-speed columns", ha="center", transform=a.transAxes)
    a.set_title("actuator usage", fontsize=10)
    for a in ax.ravel():
        a.grid(alpha=0.3), a.set_xlabel("commanded vx [m/s]", fontsize=8), a.tick_params(labelsize=7)
    fig.suptitle(f"{name}: speed sweep ({Path(path).name})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.save(fig, "speed_sweep")
    lines = []
    if p50:
        i = int(np.nanargmax(cols[p50][o]))
        lines.append(f"- highest median achieved speed (p50): **{cols[p50][o][i]:.2f} m/s**, at command {X[i]:.2f} m/s")
    if m:
        i = int(np.nanargmax(cols[m][o]))
        lines.append(f"- highest mean achieved speed: {cols[m][o][i]:.2f} m/s at command {X[i]:.2f}")
    if reach and fell:
        ok = [(x, r, f) for x, r, f in zip(X, cols[reach][o], cols[fell][o]) if r >= 0.9 and f == 0]
        lines.append("- fastest command with 90%+ reaching and zero falls: "
                     + (f"**{max(ok)[0]:.2f} m/s**" if ok else "none in this sweep"))
    return "\n".join(lines)


def fig_eval_runs(path, out, name):
    cols, rows = read_csv_cols(path)
    axcol = next((h for h in cols if h == "axis"), None)
    cmd = find_col(cols, "cmdvx")
    if not cmd:
        return f"runs.csv columns not recognised: {list(cols)[:12]}"
    sel = np.array([r.get("axis") == "forward" for r in rows]) if axcol else np.ones(len(rows), bool)
    if sel.sum() < 2:
        return "runs.csv has no forward-axis rows."
    X = cols[cmd][sel]
    o = np.argsort(X)
    skip = {"cmdvx", "cmdvy", "cmdwz", "cmdh", "cmdpitch", "cmdroll"}
    cand = [h for h, v in cols.items() if _norm(h) not in skip and np.isfinite(v[sel]).sum() >= 2
            and np.nanstd(v[sel]) > 1e-12][:24]
    if not cand:
        return "runs.csv: no varying numeric columns on the forward axis."
    n = len(cand)
    fig, ax = plt.subplots((n + 3) // 4, 4, figsize=(15, 2.6 * ((n + 3) // 4)), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, h in zip(ax.ravel(), cand):
        a.axis("on")
        a.plot(X[o], cols[h][sel][o], marker="o", markersize=3)
        a.set_title(h, fontsize=8), a.grid(alpha=0.3), a.tick_params(labelsize=6)
    fig.suptitle(f"{name}: eval_policy forward sweep (every numeric column vs commanded vx)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.save(fig, "eval_forward_columns")
    return f"- {n} forward-axis columns plotted from {Path(path).name}"


# ----------------------------------------------------------------------------- report
def milestones(data, w):
    rows = []
    if RET in data:
        x, y, _ = data[RET]
        sm = smooth(y, w)
        k = max(3, len(y) // 10)
        start, end = float(sm[:max(3, k // 2)].mean()), float(y[-k:].mean())
        for f in (0.5, 0.9):
            it = first_cross(x, sm, start + f * (end - start))
            rows.append((f"return reached {int(f * 100)}% of its total gain", it))
    if LEN in data:
        x, y, _ = data[LEN]
        end = float(y[-max(3, len(y) // 10):].mean())
        rows.append(("episode length reached 90% of its final level", first_cross(x, smooth(y, w), 0.9 * end)))
    fs = fall_share(data)
    if fs:
        rows.append(("fall share first at or below 10%", first_cross(fs[0], smooth(fs[1], w), 0.10, above=False)))
    if TW + "cap_x" in data:
        x, y, _ = data[TW + "cap_x"]
        for thr in (1.4, 2.0, 3.0, ROLLING_LIMIT, 4.0):
            rows.append((f"cap_x first >= {thr}", first_cross(x, y, thr)))
    t = CUR + "terrain_levels/mean"
    if t in data:
        for thr in (5, 10):
            rows.append((f"mean terrain level first >= {thr}", first_cross(data[t][0], data[t][1], thr)))
    return rows


def phases(data, w):
    keys = [(RET, "return"), (LEN, "episode length"), (STD, "action std"), (TW + "cap_x", "cap_x"),
            (TW + "hi_err", "hi_err"), (TW + "hi_falls", "hi_falls"), (TW + "lo_err", "lo_err"),
            (CUR + "terrain_levels/mean", "terrain mean"), (FPS, "env steps/s"),
            (MET + "twist/error_vel_xy", "velocity error xy")]
    rows = []
    for t, lab in keys:
        if t in data:
            y = data[t][1]
            parts = np.array_split(y, 3)
            rows.append((lab, *(float(np.nanmean(p)) for p in parts)))
    fs = fall_share(data)
    if fs:
        parts = np.array_split(fs[1], 3)
        rows.append(("fall share", *(float(p.mean()) for p in parts)))
    return rows


def collapses(data, w):
    if RET not in data or len(data[RET][1]) < 60:
        return []
    x, y, _ = data[RET]
    b = max(10, len(y) // 100)
    nb = len(y) // b
    bm = y[:nb * b].reshape(nb, b).mean(axis=1)
    d = np.diff(bm)
    mad = np.median(np.abs(d - np.median(d))) * 1.4826 or 1e-9
    return [(int(x[(i + 1) * b]), float(d[i])) for i in np.argsort(d)[:5] if d[i] < -3 * mad]


def scorecard(data, S):
    """README: a run that has gone flat on reward, per-term breakdown, episode length, action std and curriculum level is finished."""
    rows = []

    def flat(tag):
        return tag in S and tword(S[tag]["trend"]) == "flat"

    rows.append(("episode reward flat", flat(RET), f"trend {tword(S[RET]['trend'])}" if RET in S else "n/a"))
    rt = [t for t in S if t.startswith(REW) and S[t]["max"] > S[t]["min"]]
    nf = sum(1 for t in rt if flat(t))
    rows.append(("per-term rewards flat (>= 80% of terms)", bool(rt) and nf / len(rt) >= 0.8,
                 f"{nf}/{len(rt)} terms flat"))
    rows.append(("episode length flat", flat(LEN), f"trend {tword(S[LEN]['trend'])}" if LEN in S else "n/a"))
    rows.append(("action std flat", flat(STD), f"trend {tword(S[STD]['trend'])}" if STD in S else "n/a"))
    cur = [t for t in (TW + "cap_x", CUR + "terrain_levels/mean") if t in S]
    rows.append(("curriculum levels flat", bool(cur) and all(flat(t) for t in cur),
                 ", ".join(f"{t.split('/')[-1]} {tword(S[t]['trend'])}" for t in cur) or "n/a"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="Run folder with events.out.tfevents.* and model_*.pt files.")
    ap.add_argument("--stdout-log", default=None)
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--eval-runs", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smooth", type=int, default=None)
    ap.add_argument("--no-checkpoints", action="store_true")
    ap.add_argument("--max-ckpts", type=int, default=40)
    a = ap.parse_args()

    run = Path(a.run) if a.run else None
    if not run and not a.stdout_log:
        sys.exit("give a run folder and/or --stdout-log")
    name = run.name if run else Path(a.stdout_log).stem
    out = Out(Path(a.out or f"analysis/deep/{name}"))

    data = load_tb(run) if run and run.is_dir() else {}
    source = "TensorBoard event files"
    nan_events, warns, tb_count = [], Counter(), 0
    if a.stdout_log and Path(a.stdout_log).exists():
        sdata, nan_events, warns, tb_count = parse_stdout(Path(a.stdout_log))
        if not data:
            data, source = sdata, "the stdout log (no event files found)"
    if not data:
        sys.exit("no scalars found in the run folder or the stdout log")

    n_it = int(max(v[0].max() for v in data.values())) + 1
    w = a.smooth or max(5, n_it // 40)
    S = {t: stats(v[1]) for t, v in data.items()}
    print(f"[deep] {len(data)} tags, ~{n_it} iterations, smoothing window {w}, source: {source}")

    fig_overview(data, out, w, name)
    fig_learning(data, out, w, name)
    fig_curriculum(data, out, w, name)
    corr = fig_rewards(data, out, w, name) or {}
    fig_terminations(data, out, w, name)
    fig_ppo(data, out, w, name)
    fig_perf(data, out, w, name)
    fig_tracking(data, out, w, name)
    fig_heatmap(data, out, w, name)
    fig_nan(nan_events, n_it, out, name)

    ck_text = "skipped (--no-checkpoints or no run folder)."
    if run and run.is_dir() and not a.no_checkpoints:
        ck_text, _ = fig_checkpoints(run, out, name, a.max_ckpts)
    sweep_text = "no sweep CSV given (use --sweep)."
    if a.sweep and Path(a.sweep).exists():
        sweep_text = fig_sweep(a.sweep, out, name)
    er = a.eval_runs or next(iter(sorted(glob.glob(f"analysis/hs_dhav1w/{name}/*/flat/runs.csv"))[-1:]), None)
    eval_text = "no eval runs.csv found (run scripts/eval_hs_dhav1w.sh, or pass --eval-runs)."
    if er and Path(er).exists():
        eval_text = fig_eval_runs(er, out, name)

    # ---- markdown report
    L = [f"# Deep analysis: {name}\n", f"- source of scalars: {source}; {len(data)} tags; about {n_it} iterations; smoothing window {w}"]
    ref = data.get(RET)
    if ref and np.isfinite(ref[2]).all() and len(ref[2]) > 2:
        dt = np.diff(ref[2])
        dt = dt[dt > 0]
        L.append(f"- wall time covered {(ref[2][-1] - ref[2][0]) / 3600:.2f} h, median {np.median(dt):.2f} s per iteration")
    if FPS in data:
        L.append(f"- median throughput {np.median(data[FPS][1]):,.0f} env steps/s")

    L.append("\n## 1. Has it converged? (the README's five signals; heuristic)\n")
    L.append("| signal | flat? | detail |\n|---|---|---|")
    sc = scorecard(data, S)
    for lab, ok, det in sc:
        L.append(f"| {lab} | {'yes' if ok else 'no'} | {det} |")
    n_ok = sum(1 for _, ok, _ in sc if ok)
    L.append(f"\n{n_ok}/5 signals are flat. The README says a run flat on all of them is finished; "
             f"a stalled curriculum can also look flat while being stuck, so check section 3.")

    L.append("\n## 2. Milestones (iteration of first crossing)\n")
    ms = milestones(data, w)
    for lab, it in ms:
        L.append(f"- {lab}: " + (f"iteration {it:.0f}" if it is not None else "not reached"))
    with open(out.d / "milestones.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["milestone", "iteration"])
        cw.writerows([(l, "" if i is None else int(i)) for l, i in ms])

    L.append("\n## 3. Curriculum\n")
    for t in (TW + "cap_x", TW + "cap_y", TW + "cap_yaw"):
        if t in data:
            x, y, _ = data[t]
            if y.max() - y.min() < 1e-9:
                L.append(f"- {t.split('/')[-1]}: has not moved from {y[0]:.2f} for the whole run")
            else:
                L.append(f"- {t.split('/')[-1]}: {y[0]:.2f} -> {y[-1]:.2f} (max {y.max():.2f}), "
                         f"{int((np.diff(y) < -1e-9).sum())} retreat(s)")
    if TW + "x_status" in data:
        s = np.round(data[TW + "x_status"][1][-max(5, n_it // 5):]).astype(int)
        names = {-1: "retreat", 0: "wait", 1: "hold", 2: "pass", 3: "expand"}
        v, c = np.unique(s, return_counts=True)
        L.append("- forward gate over the last 20%: " + ", ".join(f"{names.get(int(a_), a_)} {b_ / c.sum():.0%}" for a_, b_ in zip(v, c)))
    for t in sorted(t for t in data if t.startswith(CUR + "terrain_levels/") and not t.endswith(("max", "mean"))):
        pass
    terr = sorted((t for t in data if t.startswith(CUR + "terrain_levels/") and not t.endswith(("max", "mean"))),
                  key=lambda t: S[t]["last10"])
    if terr:
        L.append("- terrain levels (lowest first): " + ", ".join(f"{t.split('/')[-1]} {S[t]['last10']:.1f}" for t in terr))
    if TW + "hi_err" in S and TW + "hi_tgt" in S and S[TW + "hi_tgt"]["last10"] > 0:
        L.append(f"- top band: error {S[TW + 'hi_err']['last10']:.2f} m/s on a target of {S[TW + 'hi_tgt']['last10']:.2f} m/s "
                 f"({S[TW + 'hi_err']['last10'] / S[TW + 'hi_tgt']['last10']:.0%}); the rolling limit is {ROLLING_LIMIT} m/s, "
                 f"so targets above it rely on the legs")

    L.append("\n## 4. Early / middle / late thirds\n")
    L.append("| metric | early | middle | late |\n|---|---|---|---|")
    ph = phases(data, w)
    for lab, e, m, l in ph:
        L.append(f"| {lab} | {e:.4g} | {m:.4g} | {l:.4g} |")
    with open(out.d / "phases.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["metric", "early", "middle", "late"])
        cw.writerows(ph)

    rew = sorted((t for t in S if t.startswith(REW)), key=lambda t: S[t]["last10"])
    if rew:
        L.append("\n## 5. Reward terms (per-episode mean, last 10%)\n")
        L.append("Biggest penalties: " + ", ".join(f"{t[len(REW):]} {S[t]['last10']:.3f}" for t in rew[:6] if S[t]["last10"] < 0))
        L.append("\nBiggest rewards: " + ", ".join(f"{t[len(REW):]} {S[t]['last10']:.3f}" for t in rew[::-1][:6] if S[t]["last10"] > 0))
        wors = [t[len(REW):] for t in rew if S[t]["last10"] < 0 and S[t]["trend"] < -0.05]
        bett = [t[len(REW):] for t in rew if S[t]["last10"] > 0 and S[t]["trend"] > 0.05]
        L.append("\nPenalties still getting worse: " + (", ".join(wors) or "none"))
        L.append("\nRewards still rising: " + (", ".join(bett) or "none"))
        if corr:
            cs = sorted(corr.items(), key=lambda kv: -abs(kv[1]))[:5]
            L.append("\nTerms whose changes track return changes most (correlation only): "
                     + ", ".join(f"{k[len(REW):]} {v:+.2f}" for k, v in cs))

    L.append("\n## 6. Stability\n")
    cl = collapses(data, w)
    L.append("- sudden return drops (heuristic: block means falling more than 3 robust sigmas): "
             + (", ".join(f"near iteration {i} ({d:+.2f})" for i, d in cl) if cl else "none found"))
    for t in (TERM + "nonfinite_obs", TERM + "bad_root_state"):
        if t in data:
            y = data[t][1]
            L.append(f"- {t.split('/')[-1]}: nonzero in {int((y > 0).sum())} of {len(y)} iterations (max {y.max():.4f})")
    L.append(f"- [NAN-GUARD] events in the stdout log: {len(nan_events)}")
    for it, line in nan_events[:5]:
        L.append(f"    - iteration {it}: {line[:140]}")
    if warns:
        L.append("- warnings in the stdout log: " + "; ".join(f"{k} x{v}" for k, v in warns.most_common(4)))
    L.append(f"- tracebacks in the stdout log: {tb_count}")

    L.append("\n## 7. Checkpoints\n")
    L.append(ck_text)
    L.append("\n## 8. Speed sweep\n")
    L.append(sweep_text)
    L.append("\n## 9. Eval forward sweep\n")
    L.append(eval_text)
    L.append("\nOutput files: deep_report.pdf (all figures), numbered PNGs, all_scalars_summary.csv, milestones.csv, phases.csv.")
    (out.d / "report.md").write_text("\n".join(L) + "\n")

    with open(out.d / "all_scalars_summary.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["tag", "n", "first", "last", "min", "max", "last10pct_mean", "prev10pct_mean", "trend", "trend_word"])
        for t in sorted(S):
            s = S[t]
            cw.writerow([t, s["n"], s["first"], s["last"], s["min"], s["max"], s["last10"], s["prev10"], s["trend"], tword(s["trend"])])

    out.close()
    print("\n" + "\n".join(L))
    print(f"\n[deep] wrote everything to {out.d}/")


if __name__ == "__main__":
    main()