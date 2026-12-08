"""Print the scalability table (S=100,300; seeds 0-2) from cmp_*.json, as LaTeX rows and a plain summary."""
import json, os

def cell(meth, S, sd):
    f = f"cmp_{meth}_S{S}_seed{sd}.json"
    if not os.path.exists(f): return "n/a", None
    d = json.load(open(f))
    if d["status"] == 2:
        return f"{d['sec']:,.0f} ({int(d['nodes']):,})".replace(",", "{,}"), d["sec"]
    return f"limit, gap {100 * d['gap']:.1f}\\%", None

for S in (100, 300):
    secs = {m: [] for m in ("EF", "EFS", "BBCS")}
    for sd in range(3):
        row = []
        for m in ("EF", "EFS", "BBCS"):
            c, s = cell(m, S, sd); row.append(c); secs[m].append(s)
        print(f"{S} & {sd} & " + " & ".join(row) + r" \\")
    print("% mean (solved only):", {m: (sum(v for v in s if v) / max(1, sum(1 for v in s if v)), sum(1 for v in s if v)) for m, s in secs.items()})
for S in (100, 300):
    for sd in range(3):
        d = json.load(open(f"cmp_BBCS_S{S}_seed{sd}.json"))
        print(f"% BBCS S={S} sd={sd}: warm {d['t_warm']:.0f}s, lp_bound {d['lp_bound']:.2f}, obj {d['obj']:.2f}, "
              f"lpgap {100*(d['lp_bound']/d['obj']-1):.2f}%, lazy {d['lazy']}, t_sub {d['t_sub']:.0f}s, n_sub {d['n_sub']}")
