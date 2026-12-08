"""
How much does the anticipative recourse matter?  For the optimized and density layouts (no power cap), out of sample:
  LP, G=10  : anticipative recourse as in the model (rebalancing knows the whole day)
  LP, G=0   : no rebalancing
  greedy    : serve whenever a charged battery is on hand, no rebalancing (a non-anticipative policy)
A non-anticipative operator who rebalances serves between 'greedy' and 'LP, G=10'.  Writes anticipation_check.json.
"""
import json
import numpy as np
import instance as I
import benders as B

V = B.V


def greedy(yv, D, L):
    J, T = D.shape; F = np.array(yv, float); ret = np.zeros((J, T + L)); served = 0.0
    for t in range(T):
        avail = F + ret[:, t]; u = np.minimum(D[:, t], avail); F = avail - u; ret[:, t + L] += u; served += u.sum()
    return served


if __name__ == "__main__":
    env = B._env(False, 1); out = {}
    for sd in range(5):
        r = json.load(open(f"result_seed{sd}_S30_Pnone.json")); p = dict(I.P)
        inst = I.make_instance(sd, p); m = I.scenarios(inst, 100, 200 + sd); names = inst["names"]
        for lay in ("optimized", "density"):
            x = np.array([1 if n in r[lay]["sites"] else 0 for n in names]); y = np.zeros(len(names))
            for n, k in zip(r[lay]["sites"], r[lay]["y"]): y[names.index(n)] = k
            res = {}
            for G in (10, 0):
                q = dict(p); q["G"] = G; res[f"LP_G{G}"] = B.evaluate(inst, x, y, m, q, env)["served"]
            z = V.mnl_shares(inst, x.astype(float))
            res["greedy"] = float(np.mean([greedy(y, V.loads(inst, z, m[s], p), p["L"]) for s in range(m.shape[0])]))
            out[f"{sd}_{lay}"] = res
            print(sd, lay, {k: round(v, 2) for k, v in res.items()}, flush=True)
    json.dump(out, open("anticipation_check.json", "w"), indent=1)
    for lay in ("optimized", "density"):
        a = np.array([[out[f"{s}_{lay}"][k] for k in ("LP_G10", "LP_G0", "greedy")] for s in range(5)])
        print(lay, "mean", a.mean(0).round(1), "G0/G10 loss %", (100 * (1 - a[:, 1] / a[:, 0])).round(2))
    o = np.array([out[f"{s}_optimized"]["greedy"] / out[f"{s}_density"]["greedy"] - 1 for s in range(5)])
    print("optimized vs density under greedy policy: +", (100 * o).round(1), "mean", round(100 * o.mean(), 1))
