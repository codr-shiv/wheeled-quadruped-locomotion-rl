"""Governor trip analysis from terrain_headless --save-logs (cols: t x y z vf yaw roll pitch wx wy wz cap)."""
import glob, sys, numpy as np, collections
D = sys.argv[1]; scen = sys.argv[2] if len(sys.argv) > 2 else "cruise55"
SHOVES = np.arange(5.0, 200, 6.0)
rows = collections.defaultdict(list)
for f in sorted(glob.glob(f"{D}/*__{scen}__*.npy")):
    tag = f.split("/")[-1].split("__")[0]
    L = np.load(f); t, vf, z, wx, wy, cap = L[:, 0], L[:, 4], L[:, 3], L[:, 8], L[:, 9], L[:, 11]
    m = t > 3.0                                   # past the launch
    capped = cap < 5.49
    on = np.where(capped[1:] & ~capped[:-1])[0] + 1
    on = on[t[on] > 3.0]
    dur_T = t[m][-1] - t[m][0]
    trips = []
    for i in on:
        pre = vf[max(0, i - 25):i].mean()
        rate = np.maximum(np.abs(wx[max(0, i - 3):i + 1]), np.abs(wy[max(0, i - 3):i + 1]))
        ax = "roll" if np.abs(wx[max(0, i - 3):i + 1]).max() >= np.abs(wy[max(0, i - 3):i + 1]).max() else "pitch"
        push = np.any((t[i] - SHOVES >= -0.05) & (t[i] - SHOVES <= 0.4))
        # back to speed: first time after the cap releases that vf >= pre - 0.3 (or end)
        j = i
        while j < len(t) and capped[j]:
            j += 1
        k = i
        while k < len(t) and vf[k] < min(pre, 5.0) - 0.3:
            k += 1
        k = max(k, j)
        trips.append(dict(pre=pre, vmin=vf[i:min(len(t), i + 75)].min(), ax=ax, push=push,
                          capdur=t[min(j, len(t) - 1)] - t[i], back=(t[k] - t[i]) if k < len(t) else np.nan,
                          peak=rate.max()))
    r = np.maximum(np.abs(wx[m]), np.abs(wy[m]))
    rows[tag].append(dict(T=dur_T, trips=trips, capfrac=capped[m].mean(), v_free=vf[m][~capped[m]].mean() if (~capped[m]).any() else np.nan,
                          v=vf[m].mean(), p_above=(r > 1.5).mean(), p95=np.percentile(r, 95), fell=t[-1] < 59.5))
print(f"scenario {scen}")
print(f"{'model':28s} trips/min  push%  pitch%  capped%  cap_dur  back_to_speed(med/p75)  v_drop  v_mean  v_uncapped  t>1.5rad/s  p95rate falls")
for tag, R in rows.items():
    T = sum(x["T"] for x in R) / 60
    tr = [y for x in R for y in x["trips"]]
    back = np.array([y["back"] for y in tr]); back = back[~np.isnan(back)]
    print(f"{tag[-28:]:28s} {len(tr)/T:9.1f} {100*np.mean([y['push'] for y in tr]):5.0f}% {100*np.mean([y['ax']=='pitch' for y in tr]):5.0f}% "
          f"{100*np.mean([x['capfrac'] for x in R]):7.0f}% {np.median([y['capdur'] for y in tr]):6.2f}s "
          f"{np.median(back):10.2f}s/{np.percentile(back,75):5.2f}s {np.median([y['pre']-y['vmin'] for y in tr]):9.2f} "
          f"{np.mean([x['v'] for x in R]):6.2f} {np.nanmean([x['v_free'] for x in R]):10.2f} {100*np.mean([x['p_above'] for x in R]):9.1f}% "
          f"{np.mean([x['p95'] for x in R]):7.2f} {sum(x['fell'] for x in R)}/{len(R)}")
