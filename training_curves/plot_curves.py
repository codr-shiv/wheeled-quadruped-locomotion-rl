"""Training curves along the chain that produced bg2_sc model_2499:
B1 (b1_gate4, iterations 1500-2700, the last part of the model_2700 run)
-> bg2_full (warm start from model_2700, iterations 0-2100)
-> bg2_sc (warm start from bg2_full model_2100, self-collision on, iterations 0-2499).

    ~/.conda/envs/plantest/bin/python plot_curves.py
Writes training_curves.png / .pdf and training_curves.csv (smoothed values) here.
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "xterra_high_speed_challenge" / "scripts"))
from analyze_log import parse  # noqa: E402

# (log, first it kept, last it kept, x offset, stage label)
STAGES = [
    ("b1_gate4_581450.log", 1500, 2700, 0, "B1 rolling\n(model_2700 run)"),
    ("bg2_full_581991.log", 0, 2100, 2700, "bg2_full: wheel-cap curriculum\n+ leg stroke + speed ladder"),
    ("bg2_sc_582028.log", 0, 2499, 4800, "bg2_sc: self-collision on"),
]
MARKS = [(2700, "model_2700\n(submitted)"), (4800, "bg2_full\nmodel_2100"), (6700, "sc\nmodel_1900"), (7299, "sc\nmodel_2499")]
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1-4, fixed order
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURF = "#fcfcfb"
WIN = 25


def load():
    xs, rows = [], []
    for log, lo, hi, off, _ in STAGES:
        for r in parse(str(HERE / log)):
            if lo <= r["it"] <= hi:
                xs.append(r["it"] + off)
                rows.append(r)
    return np.asarray(xs, float), rows


def series(rows, key, fn=None):
    out = []
    for r in rows:
        v = r.get(key, math.nan)
        v = math.nan if v is None else float(v)
        out.append(fn(v, r) if fn else v)
    return np.asarray(out, float)


def smooth(y, w=WIN):
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1): i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = seg.mean()
    out[~np.isfinite(y)] = np.nan
    return out


def main():
    x, rows = load()
    stage_of = np.searchsorted([2700.5, 4800.5], x)

    def cut_at_stage_edges(y):
        y = y.copy()
        y[np.r_[False, np.diff(stage_of) != 0]] = np.nan   # no line across a warm start
        return y

    def no_zero(v, r):
        return math.nan if v == 0 else v

    def no_ask(v, r):   # no robot asked above the wheel limit this iteration -> no reading
        return v if r.get("bg2_diag/ask_share", 0) else math.nan

    panels = [
        ("Forward speed (m/s)", [
            ("robots commanded > 3.6 m/s", series(rows, "r1_diag/vx_hi", no_zero)),
            ("rolling-keep lane, cmd >= 3.3", series(rows, "bg2_diag/roll_lane_vx_hi",
                                                     lambda v, r: v if r.get("bg2_diag/roll_lane_n", 0) else math.nan)),
            ("all moving robots", series(rows, "speed_levels/fwd_vel_mean")),
        ], [(3.35, "wheels-only top speed 3.35")]),
        ("Speed ladder: top training command (m/s)", [
            ("ladder top", series(rows, "speed_levels/speed_cap_x")),
        ], []),
        ("Training-only wheel-speed cap (rad/s)", [
            ("cap (45 = removed)", series(rows, "wheel_cap/cap_rad_s")),
        ], []),
        ("Leg stroke (m/s)", [
            ("stance sweep, robots asked above wheel limit", series(rows, "bg2_diag/sweep_atcap", no_ask)),
            ("speed gained over the wheels-only limit", series(rows, "bg2_diag/vx_minus_vw", no_ask)),
        ], [(0.0, "")]),
        ("Share of robots in the leg (gait) regime", [
            ("gait share", series(rows, "b0_diag/gait_share")),
        ], []),
        ("Falls: share of episode endings", [
            ("rolling regime", series(rows, "bg2_diag/fall_rolling")),
            ("gait regime", series(rows, "bg2_diag/fall_gait")),
            ("dash lane", series(rows, "bg2_diag/fall_dash")),
            ("standing robots", series(rows, "bg2_diag/fall_standing")),
        ], []),
        ("Terminations (logged value per iteration)", [
            ("self-contact", series(rows, "self_contact")),
            ("tilt", series(rows, "tilt")),
        ], []),
        ("Push curriculum: max lateral push (N)", [
            ("push force ceiling", series(rows, "push_ramp/force_y_max")),
        ], [(250.0, "PS 250 N")]),
        ("Mean episode length (s)", [
            ("episode length", series(rows, "mean_episode_length") * 0.02),
        ], []),
        ("Mean episode reward (scale differs per stage)", [
            ("reward", series(rows, "mean_reward")),
        ], []),
        ("Forward tracking relative error (ladder gate)", [
            ("rel. error EMA, top band", series(rows, "speed_levels/relerr_ema_x")),
        ], []),
        ("Policy action std (mean)", [
            ("action std", series(rows, "mean_action_std")),
        ], []),
        ("Critic value loss", [
            ("value loss", series(rows, "mean_value_loss")),
        ], []),
        ("Learning rate (log scale)", [
            ("learning rate", series(rows, "learning_rate")),
        ], []),
    ]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                         "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(5, 3, figsize=(19, 22), facecolor=SURF)
    axes = axes.ravel()
    table = {"x": x}
    for ax, (title, lines, refs) in zip(axes, panels):
        ax.set_facecolor(SURF)
        for (lo, hi), shade in zip(((x.min(), 2700), (2700, 4800), (4800, x.max())), ("#f3f2ee", SURF, "#f3f2ee")):
            ax.axvspan(lo, hi, color=shade, zorder=0, lw=0)
        for xm, _ in MARKS:
            ax.axvline(xm, color=AXIS, lw=0.8, ls=(0, (3, 3)), zorder=1)
        for v, lab in refs:
            ax.axhline(v, color=MUTED, lw=0.9, ls="--", zorder=1)
            if lab:
                ax.text(x.min() + 30, v, lab, color=INK2, fontsize=8, va="bottom")
        for i, (lab, y) in enumerate(lines):
            ys = cut_at_stage_edges(smooth(y))
            table[f"{title} | {lab}"] = ys
            ax.plot(x, ys, color=C[i], lw=2.0, label=lab, zorder=3)
        if "log scale" in title:
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=16)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(x.min(), x.max())
        if len(lines) > 1 or True:
            ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=INK2)
    # last cell: notes
    axn = axes[-1]
    axn.axis("off")
    notes = ("How to read\n\n"
             "x axis: training iterations along the chain.\n"
             "  1500-2700   B1 (end of the model_2700 run)\n"
             "  2700-4800   bg2_full, warm start from model_2700\n"
             "  4800-7299   bg2_sc, warm start from bg2_full\n"
             "               model_2100, self-collision on\n\n"
             "Dashed verticals: model_2700, bg2_full model_2100,\n"
             "bg2_sc model_1900, bg2_sc model_2499.\n\n"
             f"Lines: {WIN}-iteration rolling mean of the training log\n"
             "(exploration noise and full randomisation on, so\n"
             "speeds read lower than the deterministic evaluator:\n"
             "model_2499 = 5.24 m/s at cmd 5, 5.38 at cmd 6).\n\n"
             "Falls are EMAs over ended episodes (BG2 stages only).\n"
             "Rewards changed between stages, so reward levels\n"
             "are comparable only within a stage.")
    axn.text(0.0, 1.0, notes, va="top", ha="left", fontsize=10, color=INK2, family="DejaVu Sans")
    # stage labels and checkpoint labels on the top row
    import matplotlib.transforms as mt
    for ax in axes[:-1]:
        tr = mt.blended_transform_factory(ax.transData, ax.transAxes)
        for (_, lo, hi, off, _), short in zip(STAGES, ("B1", "bg2_full", "bg2_sc")):
            ax.text((max(lo + off, x.min()) + hi + off) / 2, 1.005, short, transform=tr, ha="center",
                    va="bottom", fontsize=8, color=MUTED)
    fig.suptitle("Training curves: B1 → bg2_full → bg2_sc model_2499", x=0.01, ha="left",
                 fontsize=16, fontweight="bold", color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(HERE / "training_curves.png", dpi=110, facecolor=SURF)
    fig.savefig(HERE / "training_curves.pdf", facecolor=SURF)
    with open(HERE / "training_curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(table)
        w.writerow(keys)
        for i in range(len(x)):
            w.writerow([f"{table[k][i]:.6g}" for k in keys])
    print("wrote training_curves.png / .pdf / .csv")


if __name__ == "__main__":
    main()
