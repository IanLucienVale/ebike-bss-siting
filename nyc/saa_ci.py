"""
SAA quality for the NYC instances (no power cap), following Mak, Morton & Wood (1999) / Kleywegt et al. (2002).
Maximization: the expected SAA optimum E[v_N] >= v*, so
  upper bound  : M independent SAA replications with N scenarios each; UB = mean(v_N) + t_{0.95,M-1} s/sqrt(M)
                 (uses the solver's best bound, so it stays valid if a replication stops at the time limit)
  lower bound  : candidate = the replication solution that is best on N_sel selection scenarios, re-evaluated on
                 N_eval fresh scenarios; LB = mean - z_{0.95} s/sqrt(N_eval)
  gap estimate : UB - LB (one-sided 95% bounds), absolute and relative to LB.
Writes saa_ci.json after every replication.   python saa_ci.py [M] [N]
"""
import json, os, sys, time
import numpy as np
from scipy import stats
import instance as I
import benders as B

V = B.V


def per_scenario(inst, x, y, m, p, env):
    sub = B.Sub(inst, p, env); z = V.mnl_shares(inst, np.asarray(x, float))
    return np.array([sub.solve(np.asarray(y, float), V.loads(inst, z, m[s], p))[0] for s in range(m.shape[0])])


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    N_sel, N_eval, TL = 200, 1000, 1800
    th = int(os.environ.get("GRB_THREADS", "0")); env = B._env(False, 1); out = dict(M=M, N=N, N_sel=N_sel, N_eval=N_eval, seeds={})
    for sd in range(5):
        p = dict(I.P); inst = I.make_instance(sd, p); reps = []
        for k in range(M):
            m = I.scenarios(inst, N, 1000 + 100 * sd + k)
            r = B.solve_bbc(inst, m, p, time_limit=TL, threads=th, strengthen=True)
            bound = max(float(r["bound"]), r["obj"])   # Gurobi best bound (valid even at the time limit)
            reps.append(dict(obj=r["obj"], bound=bound, gap=r.get("gap"), sec=r["sec"], x=np.asarray(r["x"]).tolist(), y=np.asarray(r["y"]).tolist()))
            print(f"seed {sd} rep {k}: v_N {r['obj']:.2f} bound {bound:.2f} gap {100*(r.get('gap') or 0):.3f}% {r['sec']:.0f}s", flush=True)
            out["seeds"][sd] = dict(reps=reps); json.dump(out, open("saa_ci.json", "w"), indent=1)
        b = np.array([q["bound"] for q in reps]); mu, se = b.mean(), b.std(ddof=1) / np.sqrt(M)
        ub = mu + stats.t.ppf(0.95, M - 1) * se
        m_sel = I.scenarios(inst, N_sel, 7000 + sd)
        sel = [per_scenario(inst, q["x"], q["y"], m_sel, p, env).mean() for q in reps]; best = int(np.argmax(sel))
        q = per_scenario(inst, reps[best]["x"], reps[best]["y"], I.scenarios(inst, N_eval, 5000 + sd), p, env)
        lb_mean, lb_se = q.mean(), q.std(ddof=1) / np.sqrt(N_eval); lb = lb_mean - stats.norm.ppf(0.95) * lb_se
        names = inst["names"]; xb = np.array(reps[best]["x"])
        out["seeds"][sd].update(ub_mean=mu, ub_se=se, ub95=ub, sel_values=sel, best_rep=best, lb_mean=lb_mean, lb_se=lb_se, lb95=lb,
                                gap95=ub - lb, gap95_rel=(ub - lb) / lb, distinct_layouts=len({tuple(np.flatnonzero(np.array(q_["x"]) > .5)) for q_ in reps}),
                                best_sites=[names[j] for j in np.flatnonzero(xb > .5)])
        print(f"== seed {sd}: UB95 {ub:.2f} (mean {mu:.2f} se {se:.2f})  LB95 {lb:.2f} (mean {lb_mean:.2f} se {lb_se:.2f})  "
              f"gap {ub-lb:.2f} ({100*(ub-lb)/lb:.2f}%)  distinct layouts {out['seeds'][sd]['distinct_layouts']}/{M}", flush=True)
        json.dump(out, open("saa_ci.json", "w"), indent=1)
