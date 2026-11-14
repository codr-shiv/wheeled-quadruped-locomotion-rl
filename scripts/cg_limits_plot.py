"""Fit and plot the CG stability limits measured by scripts/cg_limits.py.

    python scripts/cg_limits.py plot analysis/cg_limits/<stamp>

Also called live by the sweep (``main(run, writer, step)``): every figure goes to
TensorBoard's Images tab as well as to a PNG. Works on partial data.

Writes into the run folder:
  summary.json      fitted constants (support distances, policy boundary, lower bound)
  h_max_table.csv   upper CG-height bound over (speed, yaw rate) for the training reward band
  fig_*.png         figures (see the tags in TensorBoard: figs/...)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

G = 9.81
COLORS = {"ok": "tab:green", "slid": "tab:orange", "tilt60": "tab:red", "fell": "black", "err": "grey"}


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if v in ("", "None", "null", None):
                    row[k] = None
                    continue
                try:
                    row[k] = float(v)
                except ValueError:
                    row[k] = v
            out.append(row)
    return out


def load_series(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written last line while the sweep is running
    return out


def col(rows, k):
    return np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows], dtype=float)


def fit_support(rows):
    """a_lift * h_lift / g = c + b * y_cg0  (sideways force toward -y). Returns c, b, n."""
    a, h, y = col(rows, "a_lift"), col(rows, "h_lift"), col(rows, "y_cg0")
    ok = np.isfinite(a) & np.isfinite(h) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan"), int(ok.sum())
    X = np.c_[np.ones(ok.sum()), y[ok]]
    c, b = np.linalg.lstsq(X, a[ok] * h[ok] / G, rcond=None)[0]
    return float(c), float(b), int(ok.sum())


def main(run: Path, writer=None, step: int = 0) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(run / f"fig_{name}.png", dpi=120)
        if writer is not None:
            writer.add_figure(f"figs/{name}", fig, step)  # closes the figure
        else:
            plt.close(fig)

    A, B = load(run / "partA.csv"), load(run / "partB.csv")
    S: dict = {"runs_A": len(A), "runs_B": len(B), "errors": sum(1 for r in A + B if r.get("error"))}
    lat = [r for r in A if r.get("test") == "lateral" and not r.get("error")]
    bank = [r for r in A if r.get("test") == "lateral_bank" and not r.get("error")]
    c_lat, b_lat, n_lat = fit_support(lat)
    d_stand = float(np.nanmean(col(lat, "d0"))) if lat else float("nan")
    h_all = col(lat, "h_cg0")
    h_top = float(np.nanmax(h_all)) if np.isfinite(h_all).any() else 0.5
    h_min = None

    # ---------------- Part A: tipping law
    if lat:
        S["lateral"] = {"d_eff_m": round(c_lat, 4), "d_per_m_cg_offset": round(b_lat, 3), "n": n_lat,
                        "d_standing_m": round(d_stand, 4),
                        "law": "a_tip = g * (d_eff + k * y_cg) / h_cg   (legs on the deploy PD gains, no bank)"}
        a_l, a_g = col(lat, "a_lift"), col(lat, "a_geom")
        ok = np.isfinite(a_l) & np.isfinite(a_g)
        if ok.any():
            S["lateral"]["passive_over_rigid"] = round(float(np.median(a_l[ok] / a_g[ok])), 3)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        ys = sorted({r["payload_y"] for r in lat if r.get("payload_kg") == 10.0})
        cmap = plt.get_cmap("coolwarm")
        for i, yv in enumerate(ys):
            rr = [r for r in lat if r.get("payload_kg") == 10.0 and r.get("payload_y") == yv]
            ax[0].scatter(col(rr, "h_lift"), col(rr, "a_lift"), s=14, color=cmap(i / max(1, len(ys) - 1)),
                          label=f"10 kg, payload y {yv:+.3f} m ({'outside' if yv < 0 else 'inside' if yv > 0 else 'centre'})")
        r0 = [r for r in lat if r.get("payload_kg") == 0.0]
        ax[0].scatter(col(r0, "h_lift"), col(r0, "a_lift"), s=18, c="k", marker="x", label="no payload")
        hh = np.linspace(0.15, 0.6, 60)
        if np.isfinite(c_lat):
            ax[0].plot(hh, G * c_lat / hh, "k--", label=f"fit g·{c_lat:.3f}/h")
        if np.isfinite(d_stand):
            ax[0].plot(hh, G * d_stand / hh, "k:", label=f"rigid legs g·{d_stand:.3f}/h")
        ax[0].set(xlabel="CG height at wheel lift-off (m)", ylabel="sideways accel at lift-off (m/s²)",
                  title="Tilt table: sideways tipping limit", ylim=(0, 12))
        ax[0].legend(fontsize=6)
        # passive vs rigid
        ax[1].scatter(col(lat, "a_geom"), col(lat, "a_lift"), s=10, c=col(lat, "h_cg0"), cmap="viridis")
        ax[1].plot([0, 12], [0, 12], "k--", lw=0.8)
        ax[1].set(xlabel="rigid-legs limit g·d0/h0 (m/s²)", ylabel="measured lift-off (m/s²)",
                  title="Leg compliance cost (colour = CG height)", xlim=(0, 12), ylim=(0, 12))
        save(fig, "A_tilt_table")

    if bank:
        S["bank"] = []
        fig, ax = plt.subplots(figsize=(7, 4.6))
        groups = sorted({(r["payload_kg"], r["payload_z"], r["pose_d"]) for r in bank})
        for kg, z, pd in groups:
            rr = [r for r in bank if (r["payload_kg"], r["payload_z"], r["pose_d"]) == (kg, z, pd)]
            rr += [r for r in lat if r.get("payload_kg") == kg and r.get("payload_z") == z and r.get("payload_y") == 0.0
                   and r.get("pose_d") == pd]
            rr.sort(key=lambda r: -r["roll0"] if r.get("roll0") is not None else 0)
            ax.plot(-col(rr, "roll0"), col(rr, "a_lift"), "o-", ms=3, label=f"{kg:.0f} kg z{z:.2f} pose{pd:+.2f}")
        ax.set(xlabel="bank into the turn (deg)", ylabel="sideways accel at lift-off (m/s²)",
               title="Banking raises the tipping limit")
        ax.legend(fontsize=6)
        save(fig, "A_bank")
        for r in bank:
            S["bank"].append({"pose_d": r["pose_d"], "payload": f"{r['payload_kg']:.0f}kg z{r['payload_z']:.2f}",
                              "bank_deg": None if r.get("roll0") is None else round(-r["roll0"], 1),
                              "a_lift": r.get("a_lift"), "h_lift": r.get("h_lift")})

    for test in ("brake", "accel"):
        rr = [r for r in A if r.get("test") == test and not r.get("error")]
        if not rr:
            continue
        a, h = col(rr, "a_lift"), col(rr, "h_lift")
        k = np.isfinite(a) & np.isfinite(h)
        S[test] = {"d_eff_m": round(float(np.median(a[k] * h[k] / G)), 4) if k.any() else None,
                   "d_standing_m": round(float(np.nanmean(col(rr, "d0"))), 4), "n": int(k.sum())}
    ho_a = [r for r in A if r.get("test") in ("brake", "accel") and not r.get("error")]
    if ho_a:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for test, mk in (("brake", "o"), ("accel", "^")):
            rr = [r for r in ho_a if r["test"] == test]
            ax.scatter(col(rr, "h_lift"), col(rr, "a_lift"), marker=mk, s=16,
                       label=f"{test} ({'rear' if test == 'brake' else 'front'} wheels lift)")
        ax.set(xlabel="CG height at lift-off (m)", ylabel="forward/backward accel at lift-off (m/s²)",
               title="Head-on (tilt table): braking and accelerating limits")
        ax.legend()
        save(fig, "A_head_on")

    # ---------------- lower bound: knee clearance vs CG height
    lo = [r for r in lat if r.get("payload_y") == 0.0]
    if lo:
        hc, kz, tq = col(lo, "h_cg0"), col(lo, "knee_z0"), col(lo, "calf_tau0")
        k = np.isfinite(hc) & np.isfinite(kz)
        if k.sum() > 3:
            p = np.polyfit(hc[k], kz[k], 1)
            h_min = float((0.08 - p[1]) / p[0])
            S["lower"] = {"h_min_knee8cm_m": round(h_min, 4), "knee_vs_h_fit": [round(float(x), 4) for x in p],
                          "calf_tau_max_Nm": round(float(np.nanmax(tq)), 1)}
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
        sc = ax[0].scatter(hc, kz, c=col(lo, "payload_z"), cmap="viridis", s=14)
        fig.colorbar(sc, ax=ax[0], label="payload z (m)")
        ax[0].axhline(0.08, color="r", ls="--", label="knee clearance 8 cm")
        if h_min is not None:
            ax[0].axvline(h_min, color="k", ls=":", label=f"h_min ≈ {h_min:.3f} m")
        ax[0].set(xlabel="CG height standing (m)", ylabel="lowest knee height (m)", title="Lower bound: knee clearance")
        ax[0].legend(fontsize=7)
        ax[1].scatter(hc, tq, c=col(lo, "payload_kg"), cmap="viridis", s=14)
        ax[1].axhline(80, color="r", ls="--", label="calf limit 80 N·m")
        ax[1].set(xlabel="CG height standing (m)", ylabel="max calf torque holding still (N·m)",
                  title="Calf load vs crouch")
        ax[1].legend(fontsize=7)
        save(fig, "A_lower_bound")

    # ---------------- Part B: per-run map
    turns = [r for r in B if r.get("test") == "turn" and not r.get("error")]
    if turns:
        oc = np.array([r.get("outcome") or "err" for r in turns])
        v, wz, h, ac, srm = (col(turns, k) for k in ("v", "wz", "h_cg", "a_c", "sr_max"))
        fail = (oc == "fell") | (oc == "tilt60")
        S["policy"] = {"turn_runs": len(turns), "outcomes": {o: int((oc == o).sum()) for o in COLORS if (oc == o).any()},
                       "max_yaw_rate_achieved": round(float(np.nanmax(np.abs(wz))), 3)}
        if (oc == "ok").any():
            S["policy"]["max_abs_a_c_survived"] = round(float(np.nanmax(np.abs(ac[oc == "ok"]))), 3)
            S["policy"]["sr_max_survived_p95"] = round(float(np.nanpercentile(srm[oc == "ok"], 95)), 3)
        if fail.any():
            S["policy"]["min_abs_a_c_failed"] = round(float(np.nanmin(np.abs(ac[fail]))), 3)
            S["policy"]["sr_max_failed_median"] = round(float(np.nanmedian(srm[fail])), 3)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        for o, cc in COLORS.items():
            k = oc == o
            if k.any():
                ax[0].scatter(np.abs(ac[k]), h[k], c=cc, s=10, label=o)
                ax[1].scatter(np.abs(ac[k]), srm[k], c=cc, s=10, label=o)
        aa = np.linspace(0.3, 8, 100)
        if np.isfinite(c_lat):
            ax[0].plot(aa, G * c_lat / aa, "k--", label="tilt-table limit, no bank")
        ax[0].set(xlabel="|centripetal accel| = speed × yaw rate (m/s²)", ylabel="mean CG height in the turn (m)",
                  ylim=(0.1, 0.65), title="Best policy, one point per run")
        ax[0].legend(fontsize=7)
        ax[1].axhline(1.0, color="k", ls="--")
        ax[1].set(xlabel="|centripetal accel| (m/s²)", ylabel="peak stability ratio a·h/(g·d)",
                  title="Stability ratio (>1 = tipping moment exceeds the restoring one)")
        save(fig, "B_policy_runs")

        # command map: outcome per (speed cmd, yaw cmd), one panel per payload
        pays = sorted({(r["payload_kg"], r["payload_z"], r["payload_y"]) for r in turns})
        nc = min(3, len(pays))
        nr = int(np.ceil(len(pays) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(5 * nc, 3.6 * nr), squeeze=False)
        code = {"ok": 0, "slid": 1, "tilt60": 2, "fell": 3}
        for i, pay in enumerate(pays):
            axx = axs[i // nc][i % nc]
            rr = [r for r in turns if (r["payload_kg"], r["payload_z"], r["payload_y"]) == pay]
            axx.scatter(col(rr, "cmd_vx"), col(rr, "cmd_wz"), c=[COLORS.get(r.get("outcome") or "err", "grey") for r in rr],
                        s=30, marker="s")
            axx.set(title=f"{pay[0]:.0f} kg z{pay[1]:.2f} y{pay[2]:+.2f}", xlabel="speed command (m/s)",
                    ylabel="yaw command (rad/s)")
        for j in range(len(pays), nr * nc):
            axs[j // nc][j % nc].axis("off")
        save(fig, "B_command_map")

    # ---------------- Part B: dense instantaneous states from the 10 Hz series
    SB = [s for s in load_series(run / "series_B.jsonl") if s.get("test") == "turn"]
    if SB:
        pts, risk = [], []
        for s in SB:
            arr = np.asarray(s["series"], dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 10:
                continue
            t_turn = s.get("cmd_t_turn") or 0.0
            tf = s.get("t60") or s.get("fell_t")
            k = arr[:, 0] >= 0.5
            if tf is not None:
                k &= arr[:, 0] <= tf
            sub = arr[k]
            if not len(sub):
                continue
            pre = np.zeros(len(sub), bool) if tf is None else sub[:, 0] >= tf - 1.0
            pts.append(sub)
            risk.append(pre)
        if pts:
            P, R = np.concatenate(pts), np.concatenate(risk)
            ac_i, h_i, sr_i = np.abs(P[:, 3]), P[:, 4], P[:, 6]
            S["policy_states"] = {"samples": int(len(P)), "pre_fall_samples": int(R.sum())}
            fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
            ax[0].scatter(ac_i[~R], h_i[~R], s=2, c="tab:green", alpha=0.25, label="safe (>1 s before any fall)")
            ax[0].scatter(ac_i[R], h_i[R], s=4, c="tab:red", alpha=0.6, label="last 1 s before a 60° tilt")
            aa = np.linspace(0.3, 9, 100)
            if np.isfinite(c_lat):
                ax[0].plot(aa, G * c_lat / aa, "k--", label="tilt-table limit")
            ax[0].set(xlabel="|centripetal accel| (m/s²)", ylabel="CG height (m)", ylim=(0.1, 0.65), xlim=(0, 9),
                      title="Every 0.1 s of every turn")
            ax[0].legend(fontsize=7, markerscale=4)
            # risk heat map
            ab = np.arange(0, 9.01, 0.5)
            hb = np.arange(0.10, 0.651, 0.025)
            tot, _, _ = np.histogram2d(ac_i, h_i, bins=[ab, hb])
            bad, _, _ = np.histogram2d(ac_i[R], h_i[R], bins=[ab, hb])
            frac = np.where(tot >= 3, bad / np.maximum(tot, 1), np.nan)
            im = ax[1].imshow(frac.T, origin="lower", aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1,
                              extent=[ab[0], ab[-1], hb[0], hb[-1]])
            fig.colorbar(im, ax=ax[1], label="fraction of samples < 1 s before a tip")
            ax[1].set(xlabel="|centripetal accel| (m/s²)", ylabel="CG height (m)", title="Tip risk map")
            # stability-ratio histograms
            bins = np.linspace(0, 2, 41)
            ax[2].hist(sr_i[~R], bins=bins, alpha=0.6, density=True, color="tab:green", label="safe")
            if R.any():
                ax[2].hist(sr_i[R], bins=bins, alpha=0.6, density=True, color="tab:red", label="pre-tip")
                S["policy_states"]["sr_pre_tip_p10"] = round(float(np.percentile(sr_i[R], 10)), 3)
            S["policy_states"]["sr_safe_p99"] = round(float(np.percentile(sr_i[~R], 99)), 3) if (~R).any() else None
            ax[2].axvline(1.0, color="k", ls="--")
            ax[2].set(xlabel="stability ratio a·h/(g·d)", ylabel="density", title="Where tipping starts")
            ax[2].legend()
            save(fig, "B_dense_states")

            # empirical upper bound: per accel bin, the CG height below which 95 % of safe samples sit,
            # and the lowest CG height seen in the last second before a tip
            emp = []
            for lo_a, hi_a in zip(ab[:-1], ab[1:]):
                k = (ac_i >= lo_a) & (ac_i < hi_a)
                hs, hr = h_i[k & ~R], h_i[k & R]
                emp.append([0.5 * (lo_a + hi_a), np.percentile(hs, 95) if len(hs) > 10 else np.nan,
                            np.percentile(hr, 5) if len(hr) > 5 else np.nan, int(k.sum())])
            emp = np.array(emp)
            S["policy_states"]["empirical_bound"] = [
                {"a": round(float(e[0]), 2), "h_safe_p95": None if np.isnan(e[1]) else round(float(e[1]), 3),
                 "h_pretip_p5": None if np.isnan(e[2]) else round(float(e[2]), 3), "n": int(e[3])} for e in emp]

            fig = plt.figure(figsize=(10, 7.5))
            ax3 = fig.add_subplot(111, projection="3d")
            vg, wg = np.meshgrid(np.linspace(0.25, 10, 40), np.linspace(0.05, 4, 40))
            hb_ = h_min if h_min is not None else 0.2
            if np.isfinite(c_lat):
                ax3.plot_surface(vg, wg, np.clip(G * c_lat / (vg * wg), hb_, h_top), alpha=0.3, cmap="viridis")
            sel = np.random.default_rng(0).choice(len(P), size=min(len(P), 15000), replace=False)
            cc = np.where(R[sel], "tab:red", "tab:green")
            ax3.scatter(P[sel, 1], np.abs(P[sel, 2]), P[sel, 4], c=cc, s=2, alpha=0.4)
            ax3.set(xlabel="speed (m/s)", ylabel="|yaw rate| (rad/s)", zlabel="CG height (m)",
                    title="CG height vs speed and yaw rate: surface = tilt-table bound (no bank), dots = policy states")
            save(fig, "B_cg_surface_3d")

    # ---------------- time series: CG height, speed and yaw rate against time
    SBall = load_series(run / "series_B.jsonl")
    if SBall:
        def pick(pred, n=99):
            return [s for s in SBall if pred(s)][:n]

        def panel(runs, name, title, align_fall=False):
            if not runs:
                return
            fig, ax = plt.subplots(3, 1, figsize=(13, 9.5), sharex=True)
            cm = plt.get_cmap("tab10")
            for i, s in enumerate(runs):
                arr = np.asarray(s["series"], dtype=float)
                if arr.ndim != 2 or len(arr) < 3:
                    continue
                t = arr[:, 0]
                tf = s.get("t60") or s.get("fell_t")
                shift = tf if (align_fall and tf) else 0.0
                c = cm(i % 10)
                lab = (f"{s['test']} vx{s.get('cmd_vx') or 0:.1f} wz{s.get('cmd_wz') or 0:+.2f}  "
                       f"{s['payload_kg']:.0f}kg z{s['payload_z']:.2f} y{s['payload_y']:+.2f}  -> {s.get('outcome')}")
                ax[0].plot(t - shift, arr[:, 4], color=c, lw=1.2, label=lab)
                ax[1].plot(t - shift, arr[:, 1], color=c, lw=1.2)
                ax[2].plot(t - shift, arr[:, 2], color=c, lw=1.2)
                if not align_fall:  # commands, dashed (forward command rises at 3 m/s^2 in the wrapper)
                    vx_c = float(s.get("cmd_vx") or 0.0)
                    up = 1000.0 if s.get("test") == "dash" else 3.0
                    vc = np.clip(up * (t - 0.5), 0.0, min(vx_c, 10.0))
                    if s.get("cmd_t_stop") is not None:
                        vc = np.where(t >= s["cmd_t_stop"], 0.0, vc)
                    ax[1].plot(t, vc, color=c, ls="--", lw=0.8)
                    if s.get("cmd_t_turn") is not None:
                        ax[2].plot(t, np.where(t >= s["cmd_t_turn"], float(s.get("cmd_wz") or 0.0), 0.0),
                                   color=c, ls="--", lw=0.8)
                if tf:
                    for a_ in ax:
                        a_.axvline(tf - shift, color=c, ls=":", lw=0.8)
            ax[0].set(ylabel="CG height (m)", title=title)
            ax[1].set(ylabel="speed (m/s)")
            ax[2].set(ylabel="yaw rate (rad/s)",
                      xlabel="time to the 60° tilt (s)" if align_fall else "time (s)   (dashed = command, dotted = 60° tilt)")
            ax[0].legend(fontsize=6, ncol=2, loc="lower left")
            for a_ in ax:
                a_.grid(alpha=0.3)
            save(fig, name)

        def is_pay(s, p):
            return (s["payload_kg"], s["payload_z"], s["payload_y"]) == p

        ref = (10.0, 0.10, 0.0)
        panel(sorted(pick(lambda s: s.get("test") == "turn" and is_pay(s, ref) and s.get("cmd_vx") in (2.0, 4.0, 6.0)
                          and s.get("cmd_wz") in (1.0, 2.0)), key=lambda s: (s["cmd_vx"], s["cmd_wz"])),
              "T_turns_10kg", "Turns, 10 kg payload at +10 cm: CG height, speed, yaw rate")
        panel(sorted(pick(lambda s: s.get("test") == "turn" and s.get("cmd_vx") == 4.0 and s.get("cmd_wz") == 1.5),
                     key=lambda s: (s["payload_kg"], s["payload_z"], s["payload_y"])),
              "T_payloads_4ms", "Same turn (4 m/s, +1.5 rad/s), every payload")
        falls = [s for s in SBall if s.get("test") == "turn" and (s.get("t60") or s.get("fell_t"))]
        if falls:
            idx = np.linspace(0, len(falls) - 1, min(10, len(falls))).astype(int)
            panel([falls[i] for i in idx], "T_falls_aligned", "Runs that tipped, aligned to the 60° moment",
                  align_fall=True)
        panel(sorted(pick(lambda s: s.get("test") in ("brake", "bar", "dash") and is_pay(s, ref)
                          and (s.get("test") == "dash" or s.get("cmd_vx") in (3.0, 4.5, 6.0))),
                     key=lambda s: (s["test"], s.get("cmd_vx") or 0)),
              "T_head_on_10kg", "Head-on with 10 kg: hard stop, 10 cm bar, instant 10 m/s")

    # ---------------- head-on (policy)
    ho = [r for r in B if r.get("test") in ("brake", "bar", "dash") and not r.get("error")]
    if ho:
        S["head_on"] = [{"test": r["test"], "cmd_vx": r.get("cmd_vx"),
                         "payload": f"{r['payload_kg']:.0f}kg z{r['payload_z']:.2f} y{r['payload_y']:+.2f}",
                         "outcome": r.get("outcome"), "pitch_max": r.get("pitch_max"), "ax_min": r.get("ax_min"),
                         "h_cg": r.get("h_cg"), "v": r.get("v")} for r in ho]
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
        for t, mk in (("brake", "o"), ("bar", "s"), ("dash", "*")):
            rr = [r for r in ho if r["test"] == t]
            cc = [COLORS.get(r.get("outcome") or "err", "grey") for r in rr]
            ax[0].scatter(col(rr, "v"), col(rr, "pitch_max"), c=cc, marker=mk, s=30, label=t)
            ax[1].scatter(col(rr, "h_cg"), col(rr, "pitch_max"), c=cc, marker=mk, s=30, label=t)
        ax[0].set(xlabel="speed reached (m/s)", ylabel="max pitch (deg)",
                  title="Head-on: hard stop (o), 10 cm bar (■), instant 10 m/s (*)")
        ax[1].set(xlabel="CG height (m)", ylabel="max pitch (deg)", title="Head-on vs CG height")
        save(fig, "B_head_on")

    # ---------------- table for training
    if np.isfinite(c_lat):
        with (run / "h_max_table.csv").open("w", newline="") as f:
            w = csv.writer(f)
            ws = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
            w.writerow(["speed_mps \\ yaw_rad_s"] + ws)
            for sp in range(1, 11):
                w.writerow([sp] + [round(min(h_top, G * c_lat / (sp * om)), 3) for om in ws])
        if writer is not None:
            writer.add_scalar("fit/lateral_d_eff_m", c_lat, step)
            if h_min is not None:
                writer.add_scalar("fit/h_min_m", h_min, step)

    (run / "summary.json").write_text(json.dumps(S, indent=2, default=float))
    print(json.dumps({k: v for k, v in S.items() if k not in ("head_on", "bank")}, indent=1, default=float))
    return 0
