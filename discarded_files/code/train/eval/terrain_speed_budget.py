"""Where does Terrain.py cruise speed go? From terrain_headless 50 Hz logs (t,x,y,z,vf,yaw,roll,pitch,wx,wy,wz,cap):
time share and mean speed (a) with the IMU governor's cap below the command, (b) in a trip (speed < 0.8 x cmd,
governor open), (c) at speed. usage: terrain_speed_budget.py LOGDIR [scen=cruise55] [cmd=5.5]"""
import glob, sys
import numpy as np
D = sys.argv[1]; S = sys.argv[2] if len(sys.argv) > 2 else "cruise55"; C = float(sys.argv[3]) if len(sys.argv) > 3 else 5.5
rows = []
for f in sorted(glob.glob(f"{D}/*__{S}__*.npy")):
    L = np.load(f); t, vf, cap = L[:, 0], L[:, 4], L[:, 11]
    w = t > 3.0                                    # skip the start ramp
    vf, cap = vf[w], cap[w]
    gov = np.isfinite(cap) & (cap < C - 0.05)
    trip = ~gov & (vf < 0.8 * C)
    ok = ~gov & ~trip
    rows.append((gov.mean(), trip.mean(), ok.mean(), vf.mean(), vf[gov].mean() if gov.any() else np.nan,
                 cap[gov].mean() if gov.any() else np.nan, vf[trip].mean() if trip.any() else np.nan,
                 vf[ok].mean() if ok.any() else np.nan))
R = np.array(rows)
print(f"{D}  {S}  runs={len(R)}")
print(f"  mean speed {R[:,3].mean():.2f} m/s | time: governor-capped {R[:,0].mean():.1%} (v {np.nanmean(R[:,4]):.2f}, cap {np.nanmean(R[:,5]):.2f})"
      f" | trip/slow, governor open {R[:,1].mean():.1%} (v {np.nanmean(R[:,6]):.2f}) | at speed {R[:,2].mean():.1%} (v {np.nanmean(R[:,7]):.2f})")
