"""
Calibrate leg-type shares and shift windows to the pilot's hourly swap profile (Figure 3), with the pilot's four
swap sites open (32 batteries each). Site shares (Figure 6) are NOT used here; they are kept as a plausibility check.
Loss: L1 distance (percentage points) between model and pilot hourly shares, 9:00-23:59, averaged over seeds 0-4.
"""
import itertools, json, sys
import numpy as np
import instance as I
import benders as B
import pilot_targets as PT

SEEDS, S = range(5), 20
CANDS = None


def profile(p, env):
    global CANDS
    H, shares = 0, 0
    for sd in SEEDS:
        inst = I.make_instance(sd, p); m = I.scenarios(inst, S, 300 + sd)
        x = np.array([1 if n in I.PILOT_SWAP else 0 for n in inst["names"]]); ev = B.evaluate(inst, x, 32 * x, m, p, env)
        H = H + np.array(ev["by_period"]); shares = shares + np.array(ev["by_site"])
    hm = PT.hourly_model(H); sh = {n: 100 * shares[j] / shares.sum() for j, n in enumerate(inst["names"]) if n in I.PILOT_SWAP}
    return hm, sh


if __name__ == "__main__":
    env = B._env(False, 1); pm = PT.hourly_pilot(); rows = []
    grid = dict(s_in=(0.15, 0.25, 0.35), s_out=(0.1, 0.15), t_in_l=((2, 6),), t_in_d=((12, 17), (13, 18)),
                p_out_l=(0.4,))
    for vals in itertools.product(*grid.values()):
        g = dict(zip(grid, vals)); p = dict(I.P)
        p["share"] = dict(commute_in=g["s_in"], order=1 - g["s_in"] - g["s_out"], commute_out=g["s_out"])
        p["t_in"] = (g["t_in_l"], g["t_in_d"]); p["p_out_lunch"] = g["p_out_l"]
        hm, sh = profile(p, env); loss = float(np.abs(hm - pm).sum()); corr = float(np.corrcoef(hm, pm)[0, 1])
        rows.append(dict(**{k: v for k, v in g.items()}, loss=loss, corr=corr, hourly=hm.tolist(), site_share=sh))
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("hourly", "site_share")}), flush=True)
    rows.sort(key=lambda r: r["loss"])
    json.dump(dict(pilot=pm.tolist(), rows=rows), open("calibrate_refine.json", "w"), indent=1)
    b = rows[0]; print("best", {k: b[k] for k in grid}, "loss", round(b["loss"], 1), "corr", round(b["corr"], 2))
    for h, a, c in zip(range(9, 24), pm, b["hourly"]): print(f"  {h:02d}:00 pilot {a:5.1f} model {c:5.1f}")
    print("site shares (validation):", {k: round(v, 1) for k, v in b["site_share"].items()})
