"""
Algorithm comparison on the synthetic instances (in-sample scenarios: seed 100 + instance).
  python compare.py METHOD S SEED [time_limit]
    METHOD: EF   extensive form (Gurobi)            EFS   EF + MNL strengthening (Haase rows + tangent cuts)
            BBC  branch-and-Benders-cut             BBCS  BBC + MNL strengthening
Results: cmp_{method}_S{S}_seed{seed}.json
"""
import sys, json, time
import numpy as np
import benders as B
import instance as I3

if __name__ == "__main__":
    meth, S, sd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tl = float(sys.argv[4]) if len(sys.argv) > 4 else 1800
    inst = I3.make_instance(sd); m = I3.scenarios(inst, S, 100 + sd)
    th = int(__import__("os").environ.get("GRB_THREADS", "0"))
    if meth in ("BBC", "BBCS"):
        r = B.solve_bbc(inst, m, I3.P3, time_limit=tl, threads=th, strengthen=(meth == "BBCS"))
    elif meth in ("EF", "EFS"):
        r = B.solve_ef(inst, m, I3.P3, time_limit=tl, threads=th, strengthen=(meth == "EFS"))
    else:
        raise SystemExit("unknown method")
    if r["x"] is None: r["x"] = np.zeros(inst["J"], int); r["y"] = np.zeros(inst["J"], int)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
    out.update(method=meth, S=S, seed=sd, sites=np.flatnonzero(r["x"]).tolist())
    print(json.dumps({k: v for k, v in out.items() if k not in ("x", "y")}, default=float), flush=True)
    json.dump(out, open(f"cmp_{meth}_S{S}_seed{sd}.json", "w"), indent=1, default=float)
