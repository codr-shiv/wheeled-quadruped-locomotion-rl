import csv, json, math, sys
for d in sys.argv[1:]:
    try:
        rows=list(csv.DictReader(open(f"{d}/timeseries_policy.csv"))); m=json.load(open(f"{d}/metrics.json"))
    except Exception as e:
        print(d, "missing", e); continue
    st=m["stability"]; sc=m["self_collision"]
    t=[float(r["t"]) for r in rows]; x=[float(r["base_x"]) for r in rows]; y=[float(r["base_y"]) for r in rows]; yaw=[float(r["yaw"]) for r in rows]; vx=[float(r["v_x"]) for r in rows]
    tot=sum(math.atan2(math.sin(b-a),math.cos(b-a)) for a,b in zip(yaw,yaw[1:]))
    ss=[v for ti,v in zip(t,vx) if ti>=3]
    print(f"{d.split('/')[-1]:32s} vx {sum(ss)/len(ss):5.2f} | dist {x[-1]-x[0]:6.1f} m | y end {y[-1]:+6.2f} (max |{max(abs(v) for v in y):.2f}|) | heading end {math.degrees(tot):+7.1f} deg | fell {st['fell']} selfcol {sc['steps_frac']:.3f}")
