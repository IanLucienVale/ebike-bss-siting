"""
Follow-up for the power-capped runs (power = 8 concurrent charges per site).
For each seed, take the sites of the unconstrained optimum (result_seed{sd}_S30_Pnone.json) and, under the power cap,
  (a) 'blind':     keep its battery allocation y as is;
  (b) 'refit':     re-optimize y with the sites fixed (BBC with fix_x).
Both evaluated out of sample on the same 100 scenarios (seed 200+sd) as run.py.  Writes power_followup.json.
"""
import json, os
import numpy as np
import instance as I
import benders as B

if __name__ == "__main__":
    th = int(os.environ.get("GRB_THREADS", "0")); env = B._env(False, 1); out = {}
    for sd in range(5):
        p = dict(I.P); p["power"] = 8.0
        inst = I.make_instance(sd, p); m_in = I.scenarios(inst, 30, 100 + sd); m_out = I.scenarios(inst, 100, 200 + sd)
        names = inst["names"]; r0 = json.load(open(f"result_seed{sd}_S30_Pnone.json"))["optimized"]
        x = np.array([1 if n in r0["sites"] else 0 for n in names]); y = np.zeros(len(names), int)
        for n, k in zip(r0["sites"], r0["y"]): y[names.index(n)] = k
        blind = B.evaluate(inst, x, y, m_out, p, env)
        rf = B.solve_bbc(inst, m_in, p, time_limit=600, threads=th, strengthen=True, fix_x=x)
        refit = B.evaluate(inst, rf["x"], rf["y"], m_out, p, env)
        out[sd] = dict(blind=blind["served_pct"], refit=refit["served_pct"], refit_sec=rf["sec"], refit_gap=rf.get("gap"))
        print(sd, {k: round(v, 2) if isinstance(v, float) else v for k, v in out[sd].items()}, flush=True)
    json.dump(out, open("power_followup.json", "w"), indent=1)
