"""Every curve of the continuous TensorBoard run (logs/tensorboard/curriculum, S0 iteration 0 -> the last stage) in one
PDF, one curve per page. x = cumulative iteration; the stages are shaded alternately and named along the top
(Pipeline/stage). Gate/... curves are sparse evaluation points (markers); the others are per-iteration values (light)
with an exponential moving average (dark, weight 0.9 as TensorBoard's default, restarted at each stage boundary).

usage: tb_curves_pdf.py [--out logs/tensorboard/curriculum_curves.pdf]
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "train" / "branches"))

INK, INK2, GRID, SERIES = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
RAW, SMOOTH = "#86b6ef", "#1c5cab"      # one hue: raw values light, the smoothed line dark
EMA = 0.9                               # TensorBoard's default smoothing; restarted at every stage boundary
BAND = "#f1f0ec"


def load(path: str) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    return {t: sorted((e.step, e.value) for e in ea.Scalars(t)) for t in ea.Tags()["scalars"]}


def stage_spans(stage: list[tuple[int, float]]) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for it, v in stage:
        if out and out[-1][2] == int(v):
            out[-1] = (out[-1][0], it, int(v))
        else:
            out.append((it, it, int(v)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "logs" / "tensorboard" / "curriculum_curves.pdf")
    a = ap.parse_args()
    f = sorted(glob.glob(str(REPO / "logs/tensorboard/curriculum/events.out.tfevents.*")))
    if len(f) != 1:
        raise SystemExit(f"expected one event file in logs/tensorboard/curriculum, found {len(f)}")
    import tb_sync_final as S   # stage names in path order (its import only sets module globals)
    names, hint = list(S.T.STAGES), S.T.HINT
    data = load(f[0])
    spans = stage_spans(data["Pipeline/stage"])
    last = spans[-1][1]
    tags = sorted(t for t in data if t != "Pipeline/stage")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(a.out) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.06, 0.88, "Continuous training run: S0 iteration 0 -> " + names[spans[-1][2]], fontsize=18, color=INK)
        lines = [f"Source: {Path(f[0]).relative_to(REPO)} (train/branches/tb_sync_final.py)",
                 f"{len(tags)} curves, one per page; x = cumulative iteration (0 .. {last}).",
                 "Each stage is cut at the checkpoint the next stage warm-started from.", "",
                 "Stage spans (cumulative iterations):"]
        lines += [f"  {v:2d}  {names[v]:<5} {s:>6} .. {e:>6}" for s, e, v in spans]
        fig.text(0.06, 0.82, "\n".join(lines), fontsize=9, color=INK2, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        for t in tags:
            pts = data[t]
            fig, ax = plt.subplots(figsize=(11.69, 8.27))
            fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.08)
            for i, (s, e, v) in enumerate(spans):
                if i % 2:
                    ax.axvspan(s - 0.5, e + 0.5, color=BAND, lw=0, zorder=0)
                ax.text((s + e) / 2, 1.005, names[v], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        rotation=90, fontsize=6.5, color=INK2)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            if t.startswith("Gate/"):
                ax.plot(xs, ys, color=SERIES, lw=1.0, marker="o", ms=5, mec="white", mew=1.5, zorder=3)
            elif len(pts) > 200:
                ax.plot(xs, ys, color=RAW, lw=0.5, zorder=2)
                sm, prev, bounds = [], None, {s for s, _, _ in spans}
                for x, y in pts:
                    prev = y if prev is None or x in bounds else EMA * prev + (1 - EMA) * y
                    sm.append(prev)
                ax.plot(xs, sm, color=SMOOTH, lw=1.2, zorder=3)
            else:
                ax.plot(xs, ys, color=SERIES, lw=1.0, zorder=3)
            ax.set_xlim(0, last)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_xlabel("cumulative iteration")
            fig.suptitle(t, x=0.08, ha="left", fontsize=14, color=INK, y=0.975)
            sub = f"{len(pts)} points" + ("  -  light: raw, dark: smoothed (EMA 0.9)" if len(pts) > 200 and not t.startswith("Gate/") else "")
            if t in hint:
                sub += f"  -  {hint[t]}"
            fig.text(0.08, 0.925, sub, fontsize=9, color=INK2)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {a.out.relative_to(REPO)}: {len(tags) + 1} pages ({len(tags)} curves)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
