"""Fall anatomy from terrain_headless --save-logs: for every run that ends in a fall (t < 59.9 s), the state in the
last 1.5 s: speed, roll / pitch at the end, peak rates, governor cap, height, and the stopgo command phase.
usage: fall_analysis.py LOGDIR [LOGDIR2 ...]"""
import glob, sys, numpy as np
for D in sys.argv[1:]:
    print(f"== {D}")
    rows = []
    for f in sorted(glob.glob(f"{D}/*.npy")):
        _, scen, seed = f.split("/")[-1][:-4].split("__")
        L = np.load(f)
        t = L[:, 0]
        if t[-1] > 59.5:
            continue
        w = t > t[-1] - 1.5
        vf, z, roll, pitch, wx, wy, cap = (L[w, i] for i in (4, 3, 6, 7, 8, 9, 11))
        ax = "ROLL" if abs(roll[-1]) > abs(pitch[-1]) else "PITCH"
        phase = ""
        if scen == "stopgo":
            k = int((t[-1] - 1.0) // 8.0)
            phase = f"{'hi5.5' if k % 2 == 0 else 'lo1.5'}+{(t[-1] - 1.0) - 8 * k:.1f}s"
        rows.append((scen, seed, t[-1], vf[0], vf.max(), z.min(), roll[-1], pitch[-1], np.abs(wx).max(), np.abs(wy).max(),
                     cap.min(), ax, phase))
        print(f"  {scen:8s} {seed} t={t[-1]:5.1f} v(-1.5s)={vf[0]:4.2f} vmax={vf.max():4.2f} zmin={z.min():.3f} "
              f"roll={roll[-1]:+.2f} pitch={pitch[-1]:+.2f} |wx|max={np.abs(wx).max():.1f} |wy|max={np.abs(wy).max():.1f} "
              f"cap={cap.min():.1f} {ax} {phase}")
    if rows:
        print(f"  falls {len(rows)}: roll {sum(r[11]=='ROLL' for r in rows)} pitch {sum(r[11]=='PITCH' for r in rows)}; "
              f"mean speed 1.5 s before {np.mean([r[3] for r in rows]):.2f} m/s; capped at fall {sum(r[10] < 5.4 for r in rows)}")
