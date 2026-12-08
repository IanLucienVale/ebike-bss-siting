"""
Core model components shared by the synthetic and NYC experiments:
  grid-city base instance and Poisson scenarios, first-stage builder with the exact MNL linearization,
  station-period loads D(z), the time-expanded battery-inventory recourse, and reference solvers
  (extensive form and an L-shaped method) on HiGHS via scipy.
"""
import time, json, math
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, csr_matrix

# ============================================================ parameters
P = dict(rows=12, cols=4, cell=0.5,
         n_paths=50, soc_bins=(0.5, 1.0, 2.0, 3.5),   # km of range above the reserve
         soc_prob=(0.15, 0.25, 0.35, 0.25),
         start_periods=(4, 6, 9, 16, 19),              # 30-min periods from 10:00
         start_prob=(0.25, 0.20, 0.10, 0.20, 0.25),
         T=24, L=4, Delta=1, G=10, eps=0.01,          # periods, charge lag, van lag, van cap
         speed=6.0,                                    # km per period (12 km/h)
         beta=2.0, d0=0.75, gamma=0.8, delta=0.75,     # choice and detour
         daily_need=1200.0,
         n_st=8, Y=200, ymax=40, arc_km=1.0)

# ============================================================ instance
def make_instance(seed=0, p=P, n_paths=None, soc_bins=None, soc_prob=None):
    rng = np.random.default_rng(seed)
    rows, cols, cell = p["rows"], p["cols"], p["cell"]
    n_paths = n_paths or p["n_paths"]
    soc_bins = soc_bins or p["soc_bins"]; soc_prob = soc_prob or p["soc_prob"]
    nodes = np.array([((c + .5) * cell, (r + .5) * cell) for r in range(rows) for c in range(cols)])
    N = len(nodes)
    sites = np.array([k for k in range(N) if (k // cols + k % cols) % 2 == 0])
    J = len(sites)
    dist = lambda a, b: np.abs(a - b).sum(-1)
    dNJ = dist(nodes[:, None, :], nodes[sites][None, :, :]) + 0.25       # node -> site (with access)
    y = nodes[:, 1]
    w_rest = 0.2 + 3 * np.exp(-((y - 4.5) ** 2) / (2 * .6 ** 2)) + 2 * np.exp(-((y - 1.0) ** 2) / (2 * .5 ** 2))
    w_cust = np.ones(N)
    # delivery paths: restaurant -> customer, L1 route (cross-street first, then avenue)
    paths, pw = [], []
    while len(paths) < n_paths:
        a = rng.choice(N, p=w_rest / w_rest.sum()); b = rng.choice(N, p=w_cust / w_cust.sum())
        ra, ca = divmod(a, cols); rb, cb = divmod(b, cols)
        if abs(ra - rb) + abs(ca - cb) < p.get("min_len", 2):
            continue
        seq = [a]; r, c = ra, ca
        while c != cb: c += 1 if cb > c else -1; seq.append(r * cols + c)
        while r != rb: r += 1 if rb > r else -1; seq.append(r * cols + c)
        paths.append(seq); pw.append(w_rest[a])
    pw = np.array(pw) / np.sum(pw)
    # classes r = (path, soc bin, start period)
    cls, K, tarr, detour = [], [], [], []
    for pi, seq in enumerate(paths):
        cum = np.concatenate([[0], np.cumsum([cell] * (len(seq) - 1))])
        for ei, e in enumerate(soc_bins):
            for ti, t0 in enumerate(p["start_periods"]):
                best = {}
                for n, s_n in zip(seq, cum):
                    for j in range(J):
                        d = dNJ[n, j]
                        if d <= p["delta"] and s_n + d <= e and (j not in best or d < best[j][0]):
                            best[j] = (d, s_n)
                ks = sorted(best)
                cls.append((pi, ei, ti))
                K.append(np.array(ks, int))
                tarr.append(np.array([min(p["T"], t0 + int(math.floor((best[j][1] + best[j][0]) / p["speed"]))) for j in ks], int))
                detour.append(np.array([best[j][0] for j in ks]))
    R = len(cls)
    base = np.array([p["daily_need"] * pw[pi] * soc_prob[ei] * p["start_prob"][ti] for (pi, ei, ti) in cls])
    v = [np.exp(-p["beta"] * dt) for dt in detour]
    v0 = np.array([math.exp(-p["beta"] * p["d0"]) * math.exp(p["gamma"] * (soc_bins[ei] - soc_bins[0])) for (_, ei, _) in cls])
    # rebalancing arcs between nearby sites
    dJJ = dist(nodes[sites][:, None, :], nodes[sites][None, :, :])
    arcs = [(j, k) for j in range(J) for k in range(J) if j != k and dJJ[j, k] <= p["arc_km"]]
    return dict(nodes=nodes, sites=sites, J=J, R=R, cls=cls, K=K, tarr=tarr, v=v, v0=v0,
                base=base, arcs=arcs, paths=paths, path_w=pw, n_paths=n_paths, soc_bins=soc_bins)

def scenarios(inst, S, seed, p=P):
    rng = np.random.default_rng(seed)
    day = rng.lognormal(-0.02, 0.2, S)
    path = rng.lognormal(-0.045, 0.3, (S, inst["n_paths"]))
    blk = rng.lognormal(-0.011, 0.15, (S, len(p["start_periods"])))
    pi = np.array([c[0] for c in inst["cls"]]); ti = np.array([c[2] for c in inst["cls"]])
    return inst["base"][None, :] * day[:, None] * path[:, pi] * blk[:, ti]     # (S, R)

# ============================================================ sparse model builder
class Builder:
    def __init__(self):
        self.n = 0; self.lb = []; self.ub = []; self.c = []; self.integ = []
        self.ri, self.ci, self.vals = [], [], []; self.lo = []; self.hi = []; self.m = 0
    def var(self, n, lb=0., ub=np.inf, c=0., integer=False):
        idx = np.arange(self.n, self.n + n); self.n += n
        self.lb.append(np.full(n, lb, float)); self.ub.append(np.full(n, ub, float))
        self.c.append(np.broadcast_to(np.asarray(c, float), n).copy()); self.integ.append(np.full(n, int(integer)))
        return idx
    def row(self, idx, coef, lo, hi):
        idx = np.asarray(idx); self.ri.append(np.full(len(idx), self.m)); self.ci.append(idx)
        self.vals.append(np.asarray(coef, float)); self.lo.append(lo); self.hi.append(hi); self.m += 1
        return self.m - 1
    def matrices(self):
        A = coo_matrix((np.concatenate(self.vals), (np.concatenate(self.ri), np.concatenate(self.ci))),
                       shape=(self.m, self.n)).tocsr()
        return (A, np.array(self.lo, float), np.array(self.hi, float), np.concatenate(self.c),
                np.concatenate(self.lb), np.concatenate(self.ub), np.concatenate(self.integ))
    def solve_milp(self, time_limit=3600, gap=1e-4, extra=None):
        A, lo, hi, c, lb, ub, integ = self.matrices()
        cons = [LinearConstraint(A, lo, hi)]
        if extra is not None: cons.append(extra)
        return milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=cons,
                    options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False))

# ============================================================ first stage
def first_stage(b, inst, p=P):
    J = inst["J"]
    x = b.var(J, 0, 1, integer=True); y = b.var(J, 0, p["ymax"], integer=True)
    b.row(x, np.ones(J), -np.inf, p["n_st"]); b.row(y, np.ones(J), -np.inf, p["Y"])
    for j in range(J): b.row([y[j], x[j]], [1, -p["ymax"]], -np.inf, 0)
    z, z0 = [], b.var(inst["R"], 0, 1)
    for r in range(inst["R"]):
        Kr = inst["K"][r]; zr = b.var(len(Kr), 0, 1); z.append(zr)
        b.row(np.r_[z0[r], zr], np.ones(1 + len(Kr)), 1, 1)
        for jj, j in enumerate(Kr):
            a = inst["v"][r][jj] / inst["v0"][r]
            b.row([zr[jj], x[j]], [1, -1], -np.inf, 0)
            b.row([zr[jj], z0[r]], [1, -a], -np.inf, 0)
            b.row([zr[jj], z0[r], x[j]], [1, -a, -a], -a, np.inf)
    return x, y, z, z0

def load_terms(inst, z, m_s):
    """D_{jt} = sum_r m_rs z_rj [t_rj = t] as {(j,t): (var idx list, coef list)}."""
    D = {}
    for r in range(inst["R"]):
        if m_s[r] <= 0: continue
        for jj, j in enumerate(inst["K"][r]):
            key = (j, inst["tarr"][r][jj]); e = D.setdefault(key, ([], []))
            e[0].append(z[r][jj]); e[1].append(m_s[r])
    return D

def mnl_shares(inst, xv):
    """Exact z given a layout x (what constraints (3) force)."""
    out = []
    for r in range(inst["R"]):
        w = inst["v"][r] * xv[inst["K"][r]]
        out.append(w / (inst["v0"][r] + w.sum()))
    return out

def loads(inst, zval, m_s, p=P):
    D = np.zeros((inst["J"], p["T"] + 1))
    for r in range(inst["R"]):
        np.add.at(D, (inst["K"][r], inst["tarr"][r]), m_s[r] * zval[r])
    return D[:, 1:]                                                       # (J, T) for t = 1..T

# ============================================================ second stage LP (one scenario)
class Recourse:
    """max sum u - eps sum g  s.t. balance (=), u <= D, van cap. Built once; RHS changes."""
    def __init__(self, inst, p=P):
        J, T, L, Dl = inst["J"], p["T"], p["L"], p["Delta"]; A_ = inst["arcs"]; nA = len(A_)
        self.J, self.T, self.nA = J, T, nA
        nu, nF, ng = J * T, J * T, nA * T
        self.n = nu + nF + ng
        U = lambda j, t: j * T + (t - 1); Fv = lambda j, t: nu + j * T + (t - 1); Gv = lambda a, t: nu + nF + a * T + (t - 1)
        ri, ci, va = [], [], []; row = 0
        out_arcs = [[a for a, (j, k) in enumerate(A_) if j == jj] for jj in range(J)]
        in_arcs = [[a for a, (j, k) in enumerate(A_) if k == jj] for jj in range(J)]
        for j in range(J):
            for t in range(1, T + 1):
                ent = [(Fv(j, t), 1.0), (U(j, t), 1.0)]
                if t >= 2: ent.append((Fv(j, t - 1), -1.0))
                if t - L >= 1: ent.append((U(j, t - L), -1.0))
                ent += [(Gv(a, t), 1.0) for a in out_arcs[j]]
                if t - Dl >= 1: ent += [(Gv(a, t - Dl), -1.0) for a in in_arcs[j]]
                for c_, v_ in ent: ri.append(row); ci.append(c_); va.append(v_)
                row += 1
        self.Aeq = csr_matrix((va, (ri, ci)), shape=(J * T, self.n))
        ri, ci, va = [], [], []
        for t in range(1, T + 1):
            for a in range(nA): ri.append(t - 1); ci.append(Gv(a, t)); va.append(1.0)
        self.Aub = csr_matrix((va, (ri, ci)), shape=(T, self.n))
        self.c = np.zeros(self.n); self.c[:nu] = -1.0; self.c[nu + nF:] = p["eps"]
        self.G = p["G"]; self.nu = nu
    def solve(self, yv, D):
        """D: (J,T). Returns value Q and supergradients dQ/dy (J,), dQ/dD (J,T)."""
        J, T = self.J, self.T
        beq = np.zeros(J * T); beq[np.arange(J) * T] = yv                # t = 1 rows carry y_j
        ub = np.full(self.n, np.inf); ub[:self.nu] = D.reshape(-1)
        res = linprog(self.c, A_ub=self.Aub, b_ub=np.full(T, self.G), A_eq=self.Aeq, b_eq=beq,
                      bounds=np.c_[np.zeros(self.n), ub], method="highs")
        assert res.status == 0, res.message
        Q = -res.fun
        gy = -res.eqlin.marginals[np.arange(J) * T]
        gD = -res.upper.marginals[:self.nu].reshape(J, T)
        return Q, gy, gD

# ============================================================ extensive form
def solve_extensive(inst, m, p=P, time_limit=3600):
    S = m.shape[0]; J, T, L, Dl = inst["J"], p["T"], p["L"], p["Delta"]; A_ = inst["arcs"]; nA = len(A_)
    b = Builder(); x, y, z, z0 = first_stage(b, inst, p)
    out_arcs = [[a for a, (j, k) in enumerate(A_) if j == jj] for jj in range(J)]
    in_arcs = [[a for a, (j, k) in enumerate(A_) if k == jj] for jj in range(J)]
    for s in range(S):
        u = b.var(J * T, 0, np.inf, -1.0 / S).reshape(J, T)
        F = b.var(J * T, 0, np.inf).reshape(J, T)
        g = b.var(nA * T, 0, np.inf, p["eps"] / S).reshape(nA, T)
        Dt = load_terms(inst, z, m[s])
        for j in range(J):
            for t in range(1, T + 1):
                idx = [F[j, t - 1], u[j, t - 1]]; co = [1, 1]
                if t >= 2: idx.append(F[j, t - 2]); co.append(-1)
                if t - L >= 1: idx.append(u[j, t - L - 1]); co.append(-1)
                idx += [g[a, t - 1] for a in out_arcs[j]]; co += [1] * len(out_arcs[j])
                if t - Dl >= 1:
                    idx += [g[a, t - Dl - 1] for a in in_arcs[j]]; co += [-1] * len(in_arcs[j])
                if t == 1: idx.append(y[j]); co.append(-1)
                b.row(idx, co, 0, 0)
                vi, vc = Dt.get((j, t), ([], []))
                b.row([u[j, t - 1]] + vi, [1] + [-q for q in vc], -np.inf, 0)
        for t in range(T):
            b.row(g[:, t], np.ones(nA), -np.inf, p["G"])
    t0 = time.time(); res = b.solve_milp(time_limit)
    sec = time.time() - t0
    return dict(x=np.round(res.x[x]).astype(int), y=np.round(res.x[y]).astype(int), obj=-res.fun,
                sec=sec, nvar=b.n, ncon=b.m, status=res.message,
                bound=-getattr(res, "mip_dual_bound", np.nan) if getattr(res, "mip_dual_bound", None) is not None else None)

# ============================================================ L-shaped
def solve_lshaped(inst, m, p=P, multicut=True, inout=False, lam=0.5, lp_phase=False, lp_iters=40,
                  lp_tol=1e-3, tol=1e-4, max_it=200, time_limit=3600, master_gap=1e-4, verbose=False):
    """Multi-cut (or single-cut) L-shaped method (scipy reference implementation).
       lp_phase: first run cut loops on the LP relaxation of the master (McDaniel-Devine style),
                 then switch to the MILP master keeping all cuts.
       inout:    separate cuts at lam*master + (1-lam)*core (core = best solution so far)."""
    from scipy.sparse import vstack
    S = m.shape[0]; J, T = inst["J"], p["T"]
    rec = Recourse(inst, p)
    b = Builder(); x, y, z, z0 = first_stage(b, inst, p)
    nth = S if multicut else 1
    th = b.var(nth, -np.inf, np.inf, -1.0 / S if multicut else -1.0)
    zflat = np.concatenate(z)
    rflat = np.concatenate([np.full(len(inst["K"][r]), r) for r in range(inst["R"])])
    Kflat = np.concatenate(inst["K"]); Tflat = np.concatenate(inst["tarr"]) - 1
    for k in range(nth):                                   # theta <= total load (valid)
        coef = m[k][rflat] if multicut else m.mean(0)[rflat]
        b.row(np.r_[th[k], zflat], np.r_[1, -coef], -np.inf, 0)
    A0, lo0, hi0, c, lb, ub, integ = b.matrices()
    cuts = []                                              # (sparse row, rhs)
    stats = dict(lp_iters=0, milp_iters=0, nsub=0, t_master=0.0, t_sub=0.0)
    best_lb, best, core = -np.inf, None, None
    t0 = time.time(); hist = []

    def master(relax):
        if cuts:
            A = vstack([A0] + [r for r, _ in cuts]).tocsr(); hi = np.r_[hi0, [h for _, h in cuts]]
            lo = np.r_[lo0, np.full(len(cuts), -np.inf)]
        else:
            A, lo, hi = A0, lo0, hi0
        tm = time.time()
        res = milp(c=c, integrality=np.zeros_like(integ) if relax else integ, bounds=Bounds(lb, ub),
                   constraints=[LinearConstraint(A, lo, hi)],
                   options=dict(time_limit=max(10, time_limit - (time.time() - t0)), mip_rel_gap=master_gap, disp=False))
        stats["t_master"] += time.time() - tm
        return res

    def separate(yv, zv, ycut, zcut, evaluate_point):
        """returns mean Q at (yv,zv) if evaluate_point, and list of cuts at (ycut,zcut)"""
        Qs = np.zeros(S); new = []
        ts = time.time()
        for s in range(S):
            if evaluate_point:
                Qs[s] = rec.solve(yv, loads(inst, zv, m[s], p))[0]; stats["nsub"] += 1
            Dc = loads(inst, zcut, m[s], p); Qc, gy, gD = rec.solve(ycut, Dc); stats["nsub"] += 1
            new.append((s, Qc, gy, gD, Dc))
        stats["t_sub"] += time.time() - ts
        return Qs.mean() if evaluate_point else None, new

    def add_cuts(new):
        if multicut:
            for (s, Qc, gy, gD, Dc) in new:
                idx = np.r_[th[s], y, zflat]
                val = np.r_[1.0, -gy, -m[s][rflat] * gD[Kflat, Tflat]]
                rhs = Qc - gy @ new_y[0] - (gD * Dc).sum()
                cuts.append((csr_matrix((val, (np.zeros(len(idx), int), idx)), shape=(1, b.n)), rhs))
        else:
            val_y = np.zeros(J); val_z = np.zeros(len(zflat)); rhs = 0.0
            for (s, Qc, gy, gD, Dc) in new:
                val_y -= gy / S; val_z -= m[s][rflat] * gD[Kflat, Tflat] / S
                rhs += (Qc - gy @ new_y[0] - (gD * Dc).sum()) / S
            idx = np.r_[th[0], y, zflat]; val = np.r_[1.0, val_y, val_z]
            cuts.append((csr_matrix((val, (np.zeros(len(idx), int), idx)), shape=(1, b.n)), rhs))

    new_y = [None]
    # ---------------- phase 1: LP relaxation of the master
    if lp_phase:
        lp_core = None
        for it in range(1, lp_iters + 1):
            res = master(relax=True); ubd = -res.fun
            yv = res.x[y]; zv = [res.x[zr] for zr in z]
            if inout and lp_core is not None:
                ycut = lam * yv + (1 - lam) * lp_core[0]; zcut = [lam * a + (1 - lam) * q for a, q in zip(zv, lp_core[1])]
            else:
                ycut, zcut = yv, zv
            new_y[0] = ycut
            _, new = separate(None, None, ycut, zcut, False)
            Qcut = np.mean([q[1] for q in new])
            lp_core = (yv, zv) if lp_core is None else (0.5 * lp_core[0] + 0.5 * yv, [0.5 * a + 0.5 * q for a, q in zip(lp_core[1], zv)])
            stats["lp_iters"] = it
            hist.append(("LP", it, ubd, Qcut, time.time() - t0))
            if verbose: print("LP", it, round(ubd, 2), round(Qcut, 2), round(time.time() - t0, 1), flush=True)
            add_cuts(new)
            if not inout and ubd - Qcut <= lp_tol * max(1, abs(Qcut)):
                break
            if inout and it > 3 and abs(hist[-1][2] - hist[-4][2]) <= lp_tol * abs(ubd):
                break
    # ---------------- phase 2: MILP master
    for it in range(1, max_it + 1):
        res = master(relax=False)
        # a valid upper bound only comes from a master solved to optimality (or its dual bound)
        ubd = -res.fun if res.status == 0 else -getattr(res, "mip_dual_bound", -np.inf)
        xv = np.round(res.x[x]).astype(int); yv = res.x[y]; zv = [res.x[zr] for zr in z]
        if inout and core is not None:
            ycut = lam * yv + (1 - lam) * core[0]; zcut = [lam * a + (1 - lam) * q for a, q in zip(zv, core[1])]
            new_y[0] = ycut
            lbd, _ = separate(yv, zv, yv, zv, True)        # value at master point
            _, new = separate(None, None, ycut, zcut, False)
        else:
            new_y[0] = yv
            # evaluate and cut at the master point in one pass
            Qs = []; new = []; ts = time.time()
            for s in range(S):
                D = loads(inst, zv, m[s], p); Q, gy, gD = rec.solve(yv, D); stats["nsub"] += 1
                Qs.append(Q); new.append((s, Q, gy, gD, D))
            stats["t_sub"] += time.time() - ts
            lbd = float(np.mean(Qs))
        if lbd > best_lb:
            best_lb, best = lbd, (xv.copy(), np.round(yv).astype(int), zv)
        core = (best[1].astype(float), best[2])
        stats["milp_iters"] = it
        hist.append(("MILP", it, ubd, best_lb, time.time() - t0))
        if verbose: print("MILP", it, round(ubd, 2), round(best_lb, 2), round(time.time() - t0, 1), flush=True)
        if ubd - best_lb <= tol * max(1, abs(best_lb)) or time.time() - t0 > time_limit:
            break
        add_cuts(new)
    return dict(x=best[0], y=best[1], obj=best_lb, ub=ubd, gap=(ubd - best_lb) / max(1, abs(best_lb)),
                sec=time.time() - t0, ncuts=len(cuts), hist=hist, **stats)

# ============================================================ evaluation
def evaluate(inst, xv, yv, m, p=P):
    rec = Recourse(inst, p); zv = mnl_shares(inst, np.asarray(xv, float))
    Q = [rec.solve(np.asarray(yv, float), loads(inst, zv, m[s], p))[0] for s in range(m.shape[0])]
    tot = m.sum(1)
    return dict(served=float(np.mean(Q)), need=float(tot.mean()), served_pct=float(100 * np.mean(np.array(Q) / tot)))
