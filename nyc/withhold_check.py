"""
With rebalancing, does the recourse LP ever leave a request unserved while charged batteries are on hand at that site
(kept in stock or loaded on the van)?  withheld_jt = min(D_jt - u_jt, F_jt + sum_out g_jt).  Optimal layouts, no power cap,
100 out-of-sample scenarios.  Note: the LP may have alternative optima; this measures the one Gurobi returns.
"""
import json
import numpy as np
import instance as I
import benders as B

V = B.V
if __name__ == "__main__":
    env = B._env(False, 1)
    for sd in range(5):
        r = json.load(open(f"result_seed{sd}_S30_Pnone.json"))["optimized"]; p = dict(I.P)
        inst = I.make_instance(sd, p); m = I.scenarios(inst, 100, 200 + sd); names = inst["names"]
        x = np.array([1 if n in r["sites"] else 0 for n in names]); y = np.zeros(len(names))
        for n, k in zip(r["sites"], r["y"]): y[names.index(n)] = k
        sub = B.Sub(inst, p, env); z = V.mnl_shares(inst, x.astype(float)); J, T = sub.J, sub.T; A_ = inst["arcs"]; nA = len(A_)
        wh, unmet, srv, moved = 0.0, 0.0, 0.0, 0.0
        for s in range(m.shape[0]):
            D = V.loads(inst, z, m[s], p); Q, u = sub.served(y, D); X = np.array(sub.m.getAttr("X"))
            F = X[J * T:2 * J * T].reshape(J, T); g = X[2 * J * T:2 * J * T + nA * T].reshape(nA, T)
            out = np.zeros((J, T))
            for a, (j, k) in enumerate(A_): out[j] += g[a]
            wh += np.minimum(np.maximum(D - u, 0), F + out).sum(); unmet += np.maximum(D - u, 0).sum(); srv += u.sum(); moved += g.sum()
        n = m.shape[0]
        print(f"seed {sd}: served {srv/n:.1f}/day, unmet {unmet/n:.1f}, unmet while batteries on hand {wh/n:.2f} "
              f"({100*wh/max(unmet,1e-9):.2f}% of unmet), van moves {moved/n:.1f}/day", flush=True)


def run_tiebreak():
    """Same, but break ties toward serving earlier (objective coefficient on u_jt: 1 + 1e-4 (T - t)/T).
    Any withholding left is then strictly profitable (or traded against the eps cost of van moves)."""
    env = B._env(False, 1)
    for sd in range(5):
        r = json.load(open(f"result_seed{sd}_S30_Pnone.json"))["optimized"]; p = dict(I.P)
        inst = I.make_instance(sd, p); m = I.scenarios(inst, 100, 200 + sd); names = inst["names"]
        x = np.array([1 if n in r["sites"] else 0 for n in names]); y = np.zeros(len(names))
        for n, k in zip(r["sites"], r["y"]): y[names.index(n)] = k
        sub = B.Sub(inst, p, env); J, T = sub.J, sub.T; A_ = inst["arcs"]; nA = len(A_)
        w = sub.m.getVars(); tt = np.tile(np.arange(1, T + 1), J)
        for i in range(J * T): w[i].Obj = -(1 + 1e-4 * (T - tt[i]) / T)
        z = V.mnl_shares(inst, x.astype(float)); wh, Qd, Qtb = 0.0, 0.0, 0.0
        sub0 = B.Sub(inst, p, env)
        for s in range(m.shape[0]):
            D = V.loads(inst, z, m[s], p); sub.solve(y, D); X = np.array(sub.m.getAttr("X"))
            u = X[:J * T].reshape(J, T); F = X[J * T:2 * J * T].reshape(J, T); g = X[2 * J * T:2 * J * T + nA * T].reshape(nA, T)
            out = np.zeros((J, T))
            for a, (j, k) in enumerate(A_): out[j] += g[a]
            wh += np.minimum(np.maximum(D - u, 0), F + out).sum()
            Qtb += u.sum() - p["eps"] * g.sum(); Qd += sub0.solve(y, D)[0]
        n = m.shape[0]
        print(f"seed {sd} tie-break: value {Qtb/n:.2f} vs {Qd/n:.2f}; unmet while batteries on hand {wh/n:.2f}/day", flush=True)


if __name__ == "__main__":
    run_tiebreak()
