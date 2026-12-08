"""
NYC experiments.  python run.py SEED S [power] [time_limit]
For one instance: optimal layout (BBC + MNL strengthening) and two reference sitings with optimized batteries
(pilot + requested sites; top restaurant-density candidates), evaluated out of sample (100 scenarios), plus the
pilot's four swap sites with 32 batteries each (for comparison with the pilot's observed site shares).
"""
import sys, json, time
import numpy as np
import instance as I
import benders as B

if __name__ == "__main__":
    sd, S = int(sys.argv[1]), int(sys.argv[2])
    power = None if len(sys.argv) < 4 or sys.argv[3] == "none" else float(sys.argv[3])
    tl = float(sys.argv[4]) if len(sys.argv) > 4 else 3600
    p = dict(I.P); p["power"] = power
    inst = I.make_instance(sd, p); m_in = I.scenarios(inst, S, 100 + sd); m_out = I.scenarios(inst, 100, 200 + sd)
    J, names = inst["J"], inst["names"]; env = B._env(False, 1)
    th = int(__import__("os").environ.get("GRB_THREADS", "0"))
    out = dict(seed=sd, S=S, power=power, describe=I.describe(inst, p), names=names)
    lay = {}
    r = B.solve_bbc(inst, m_in, p, time_limit=tl, threads=th, strengthen=True)
    lay["optimized"] = r
    x_named = np.array([1 if n in I.NAMED else 0 for n in names])
    lay["pilot+requested"] = B.solve_bbc(inst, m_in, p, time_limit=tl, threads=th, strengthen=True, fix_x=x_named)
    dens = [j for j, n in enumerate(names) if n.startswith("rest")][:p["n_st"]]
    x_d = np.zeros(J, int); x_d[dens] = 1
    lay["density"] = B.solve_bbc(inst, m_in, p, time_limit=tl, threads=th, strengthen=True, fix_x=x_d)
    x_p = np.array([1 if n in I.PILOT_SWAP else 0 for n in names]); y_p = 32 * x_p
    lay["pilot4"] = dict(x=x_p, y=y_p, obj=None, sec=0.0)
    for k, rr in lay.items():
        ev = B.evaluate(inst, rr["x"], rr["y"], m_out, p, env)
        out[k] = dict(insample=rr["obj"], sec=rr["sec"], gap=rr.get("gap"), nodes=rr.get("nodes"),
                      sites=[names[j] for j in np.flatnonzero(rr["x"])], y=[int(rr["y"][j]) for j in np.flatnonzero(rr["x"])],
                      lp_bound=rr.get("lp_bound"), **ev)
        print(f"{k:16s} in-sample {rr['obj'] if rr['obj'] is None else round(rr['obj'],2)}  out-of-sample {ev['served']:.1f} "
              f"of {ev['need']:.1f} ({ev['served_pct']:.1f}%)  {rr['sec']:.0f}s", flush=True)
    tag = "none" if power is None else f"{power:g}"
    json.dump(out, open(f"result_seed{sd}_S{S}_P{tag}.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
