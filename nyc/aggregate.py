"""Aggregate the NYC runs: served %, solve statistics, and pilot-site comparison (site shares, hourly profile) with the NYC DOT pilot."""
import json, numpy as np
import pilot_targets as PT
L = ["optimized", "density", "pilot+requested", "pilot4"]; R = {}
for P in ("none", "8"):
    rs = [json.load(open(f"result_seed{s}_S30_P{P}.json")) for s in range(5)]; R[P] = rs
    print(f"== power={P}")
    for k in L:
        v = [r[k]["served_pct"] for r in rs]
        print(f"  {k:16s} " + " ".join(f"{x:5.1f}" for x in v) + f"  mean {np.mean(v):5.1f}")
    o = [r["optimized"] for r in rs]
    print("  opt sec", [round(x["sec"]) for x in o], "gap%", [round(100 * x["gap"], 2) for x in o], "nodes", [int(x["nodes"]) for x in o])
    print("  in vs out", [(round(x["insample"]), round(x["served"])) for x in o])
    d = [r["optimized"]["served_pct"] / r["density"]["served_pct"] - 1 for r in rs]; q = [r["optimized"]["served_pct"] / r["pilot+requested"]["served_pct"] for r in rs]
    print(f"  opt/density -1 mean {100*np.mean(d):.1f}% range {100*min(d):.1f}..{100*max(d):.1f};  opt/pilot+req mean {np.mean(q):.2f}x")
rs = R["none"]; names = rs[0]["names"]; pil = ["Cooper Square", "Essex Market", "Plaza de las Americas", "Brooklyn Army Terminal"]
sh = np.zeros(4); H = np.zeros(30)
for r in rs:
    b = np.array(r["pilot4"]["by_site"]); idx = [r["names"].index(n) for n in pil]; sh += b[idx]; H += np.array(r["pilot4"]["by_period"])
sh = 100 * sh / sh.sum()
print("site shares model:", dict(zip(pil, sh.round(1))), "\n  PopWheels", PT.SITE_SHARE["PopWheels"], "\n  Swobbee", PT.SITE_SHARE["Swobbee"])
hm, pm = PT.hourly_model(H), PT.hourly_pilot(); print("hourly corr", round(np.corrcoef(hm, pm)[0, 1], 2), "L1", round(np.abs(hm - pm).sum(), 1))
for h, a, c in zip(range(9, 24), pm, hm): print(f"  {h:02d} pilot {a:4.1f} model {c:4.1f}")
d = rs[0]["describe"]; print("describe", d)
for r in rs: print(r["seed"], "opt sites", r["optimized"]["sites"], r["optimized"]["y"])
