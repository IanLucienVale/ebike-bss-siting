"""
Branch-and-Benders-cut (single tree) on Gurobi, with the NYC recourse (InventoryRecourse below): the battery-inventory
network of synthetic/benders.py plus a depleted-battery queue and an optional per-site power cap
(with power=None it reduces to the recourse in core/bss_core.py).

Master:   max (1/S) sum_s theta_s
          s.t. first-stage siting/battery budgets + exact MNL linearization (bss_core.first_stage)
               theta_s <= sum_{j,t} D_jts(z)                       (initial valid bound)
               optimality cuts (lazy, at MIPSOL; optional user cuts at the root)
Sub (s):  Q_s(y, D) = max sum u - eps sum g  over the time-expanded inventory network
          (one persistent Gurobi LP; only the RHS changes between scenarios).
Cut:      theta_s <= Q_s(yhat, Dhat) + gy'(y - yhat) + gD'(D_s(z) - Dhat),
          gy = dQ/dy_j (duals of the t=1 balance rows), gD = dQ/dD_jt (duals of u_jt <= D_jt).
          Valid because Q_s is concave in its RHS (LP duality), D_s(z) is linear in z.

Also: an iterative (multi-cut L-shaped) variant using the same master and subproblem, for comparison.
"""
import time, os, sys
import numpy as np
import scipy.sparse as sp
import gurobipy as gp
from gurobipy import GRB

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))
import bss_core as V
from mnl_strength import MNLStrength


def _env(verbose=False, threads=0):
    env = gp.Env(empty=True); env.setParam("OutputFlag", int(verbose))
    if threads: env.setParam("Threads", threads)
    env.start(); return env


# ============================================================ subproblem
class InventoryRecourse:
    """Time-expanded battery network for one scenario, variables w = [u, F, g, c, E]:
         u_jt swaps served, F_jt charged stock, g_at van moves (full batteries), c_jt charging starts,
         E_jt depleted batteries waiting to be charged.
       charged:   F_jt = F_j,t-1 - u_jt + c_j,t-L + sum_in g - sum_out g      (+ y_j at t = 1)
       depleted:  E_jt = E_j,t-1 + u_jt - c_jt
       van:       sum_a g_at <= G
       power:     sum_{tau = t-L+1..t} c_j,tau <= P_j   (batteries charging at once; only if P is given)
       demand:    u_jt <= D_jt
       objective: max sum u - eps sum g.
    With no power cap c = u is optimal and the model equals bss_core.Recourse."""
    def __init__(self, inst, p):
        J, T, L, Dl = inst["J"], p["T"], p["L"], p["Delta"]; A_ = inst["arcs"]; nA = len(A_)
        self.J, self.T = J, T
        nu = J * T; o = dict(u=0, F=nu, g=2 * nu, c=2 * nu + nA * T, E=3 * nu + nA * T); self.n = 4 * nu + nA * T
        ix = lambda k, j, t: o[k] + j * T + (t - 1)
        gx = lambda a, t: o["g"] + a * T + (t - 1)
        out_arcs = [[a for a, (j, k) in enumerate(A_) if j == jj] for jj in range(J)]
        in_arcs = [[a for a, (j, k) in enumerate(A_) if k == jj] for jj in range(J)]
        ri, ci, va = [], [], []; row = 0
        for j in range(J):                                   # charged balance rows: j*T + t-1 (t = 1 carries y_j)
            for t in range(1, T + 1):
                ent = [(ix("F", j, t), 1.0), (ix("u", j, t), 1.0)]
                if t >= 2: ent.append((ix("F", j, t - 1), -1.0))
                if t - L >= 1: ent.append((ix("c", j, t - L), -1.0))
                ent += [(gx(a, t), 1.0) for a in out_arcs[j]]
                if t - Dl >= 1: ent += [(gx(a, t - Dl), -1.0) for a in in_arcs[j]]
                for c_, v_ in ent: ri.append(row); ci.append(c_); va.append(v_)
                row += 1
        for j in range(J):                                   # depleted balance rows
            for t in range(1, T + 1):
                ent = [(ix("E", j, t), 1.0), (ix("u", j, t), -1.0), (ix("c", j, t), 1.0)]
                if t >= 2: ent.append((ix("E", j, t - 1), -1.0))
                for c_, v_ in ent: ri.append(row); ci.append(c_); va.append(v_)
                row += 1
        self.Aeq = sp.csr_matrix((va, (ri, ci)), shape=(2 * nu, self.n))
        ri, ci, va = [], [], []; bub = []
        for t in range(1, T + 1):
            for a in range(nA): ri.append(t - 1); ci.append(gx(a, t)); va.append(1.0)
            bub.append(p["G"])
        row = T
        if inst.get("power") is not None:
            for j in range(J):
                for t in range(1, T + 1):
                    for tau in range(max(1, t - L + 1), t + 1): ri.append(row); ci.append(ix("c", j, tau)); va.append(1.0)
                    bub.append(float(inst["power"][j])); row += 1
        self.Aub = sp.csr_matrix((va, (ri, ci)), shape=(row, self.n)); self.bub = np.array(bub, float)
        self.c = np.zeros(self.n); self.c[:nu] = -1.0; self.c[o["g"]:o["g"] + nA * T] = p["eps"]
        self.G = p["G"]; self.nu = nu


class Sub:
    """Persistent recourse LP. Solve as min c'w (c = -1 on u, +eps on g); Q = -obj."""
    def __init__(self, inst, p, env):
        rec = InventoryRecourse(inst, p)
        self.J, self.T, self.nu, self.G = rec.J, rec.T, rec.nu, rec.G
        m = gp.Model(env=env); m.Params.Method = 1     # dual simplex: warm starts across RHS changes
        w = m.addMVar(rec.n, lb=0.0, obj=rec.c)
        self.eq = m.addMConstr(rec.Aeq, w, "=", np.zeros(rec.Aeq.shape[0]))
        m.addMConstr(rec.Aub, w, "<", rec.bub)
        Iu = sp.csr_matrix((np.ones(self.nu), (np.arange(self.nu), np.arange(self.nu))), shape=(self.nu, rec.n))
        self.dem = m.addMConstr(Iu, w, "<", np.zeros(self.nu))
        self.m = m; self.t1 = np.arange(self.J) * self.T; self.n_solves = 0; self.sec = 0.0
        self.n_eq = rec.Aeq.shape[0]
        m.update()

    def solve(self, yv, D):
        """D: (J, T). Returns Q, gy (J,), gD (J, T) with gy = dQ/dy, gD = dQ/dD."""
        t0 = time.time()
        rhs = np.zeros(self.n_eq); rhs[self.t1] = yv
        self.eq.RHS = rhs; self.dem.RHS = np.asarray(D).reshape(-1)
        self.m.optimize()
        if self.m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"recourse LP status {self.m.Status} (min y = {np.min(yv):.3g}, min D = {np.min(D):.3g})")
        Q = -self.m.ObjVal
        gy = -np.asarray(self.eq.Pi)[self.t1]            # min-form shadow price -> max-form supergradient
        gD = -np.asarray(self.dem.Pi).reshape(self.J, self.T)
        self.n_solves += 1; self.sec += time.time() - t0
        return Q, gy, gD

    def served(self, yv, D):
        """Q and the served swaps u (J, T) at the optimum."""
        Q = self.solve(yv, D)[0]
        u = np.array(self.m.getAttr("X"))[:self.nu].reshape(self.J, self.T)
        return Q, u


def evaluate(inst, xv, yv, m, p, env=None):
    """Out-of-sample value of a layout: mean served swaps, need, served %, served by site and by period."""
    env = env or _env(False, 1); sub = Sub(inst, p, env)
    zv = V.mnl_shares(inst, np.asarray(xv, float)); Qs, U = [], 0
    for s in range(m.shape[0]):
        Q, u = sub.served(np.asarray(yv, float), V.loads(inst, zv, m[s], p)); Qs.append(Q); U = U + u
    U = U / m.shape[0]; tot = m.sum(1)
    return dict(served=float(np.mean(Qs)), need=float(tot.mean()), served_pct=float(100 * np.mean(np.array(Qs) / tot)),
                by_site=U.sum(1).tolist(), by_period=U.sum(0).tolist())


def check_duals(inst, m_s, xv, yv, p, env, n_checks=6, seed=0):
    """Finite-difference check of the supergradients (one-sided, +1 and -1)."""
    sub = Sub(inst, p, env); zv = V.mnl_shares(inst, np.asarray(xv, float))
    D = V.loads(inst, zv, m_s, p); Q, gy, gD = sub.solve(yv, D)
    rng = np.random.default_rng(seed); rows = []
    opened = np.flatnonzero(xv)
    for j in rng.choice(opened, min(n_checks, len(opened)), replace=False):
        for h in (+1, -1):
            y2 = np.array(yv, float); y2[j] += h
            rows.append(("y", int(j), None, h, gy[j], sub.solve(y2, D)[0] - Q))
    nz = np.argwhere(D > 1e-6)
    for (j, t) in nz[rng.choice(len(nz), min(n_checks, len(nz)), replace=False)]:
        for h in (+1, -1):
            hh = h if D[j, t] + h >= 0 else -D[j, t]
            D2 = D.copy(); D2[j, t] += hh
            rows.append(("D", int(j), int(t) + 1, hh, gD[j, t], sub.solve(yv, D2)[0] - Q))
    return Q, rows


# ============================================================ master
class Master:
    def __init__(self, inst, m, p, env, strengthen=False):
        S = m.shape[0]; self.S = S; J, T = inst["J"], p["T"]
        b = V.Builder(); x, y, z, z0 = V.first_stage(b, inst, p)
        A, lo, hi, c, lb, ub, integ = b.matrices()
        M = gp.Model(env=env)
        v = M.addMVar(b.n, lb=lb, ub=np.where(np.isinf(ub), GRB.INFINITY, ub),
                      vtype=np.where(integ > 0, GRB.INTEGER, GRB.CONTINUOUS))
        eq = (lo == hi); le = np.isfinite(hi) & ~eq; ge = np.isfinite(lo) & ~eq
        M.addMConstr(A[eq], v, "=", lo[eq]); M.addMConstr(A[le], v, "<", hi[le]); M.addMConstr(A[ge], v, ">", lo[ge])
        # load map: D_s = B @ (m_s[r_k] * zf)
        zf = np.concatenate(z); r_k = np.concatenate([np.full(len(zr), r) for r, zr in enumerate(z)])
        row_k = np.concatenate([inst["K"][r] * T + (inst["tarr"][r] - 1) for r in range(inst["R"])])
        self.zf, self.r_k, self.row_k = zf, r_k, row_k
        self.mk = m[:, r_k]                                     # (S, nz): m_{r_k, s}
        theta = M.addMVar(S, lb=0.0, ub=m.sum(1))
        self.vars = v.tolist(); self.theta = theta.tolist()
        self.yvars = [self.vars[i] for i in y]; self.zvars = [self.vars[i] for i in zf]
        for s in range(S):                                     # theta_s <= total load
            M.addLConstr(gp.LinExpr(self.mk[s], self.zvars), GRB.GREATER_EQUAL, self.theta[s])
        M.setObjective(gp.quicksum(self.theta) * (1.0 / S), GRB.MAXIMIZE)
        self.M, self.x, self.y, self.J, self.T = M, x, y, J, T
        self.inst, self.p, self.m = inst, p, m
        self.xvars = [self.vars[i] for i in x]; self.z0vars = [self.vars[i] for i in z0]
        self.intvars = [self.vars[i] for i in np.flatnonzero(integ)]
        self.mnl = MNLStrength(inst, self.xvars, [[self.vars[i] for i in zr] for zr in z], self.z0vars)
        self.n_haase = self.n_tan = 0
        if strengthen:                                         # (H) rows + tangents at x = 0 and x = P/J
            for c in self.mnl.haase_rows(): M.addLConstr(c); self.n_haase += 1
            for xh in (np.zeros(J), np.full(J, p["n_st"] / J)):
                for c in self.mnl.tangent_rows(xh): M.addLConstr(c); self.n_tan += 1
        M.update()

    def loads(self, s, zhat):
        D = np.bincount(self.row_k, weights=self.mk[s] * zhat, minlength=self.J * self.T)
        return D.reshape(self.J, self.T)

    def cut(self, s, Q, gy, gD, yhat, zhat):
        """theta_s <= const + gy'y + coef'z  (returns LinExpr rhs)."""
        ck = self.mk[s] * gD.reshape(-1)[self.row_k]           # dQ/dz_k
        const = Q - float(np.sum(gy * yhat)) - float(np.sum(ck * zhat))   # (avoid spurious Accelerate matmul warnings)
        keep = np.abs(ck) > 1e-10
        e = gp.LinExpr(gy, self.yvars); e.addTerms(ck[keep], [zv for zv, kp in zip(self.zvars, keep) if kp])
        e.addConstant(const)
        return e


# ============================================================ branch-and-Benders-cut
def solve_bbc(inst, m, p, time_limit=3600, gap=1e-4, warm_lp=True, lp_iters=60, inout=True, lam=0.5,
              root_user_cuts=False, tol=1e-6, verbose=False, threads=0, strengthen=False, fix_x=None):
    t_start = time.time()
    env = _env(verbose, threads); mas = Master(inst, m, p, env, strengthen); sub = Sub(inst, p, _env(False, 1))
    if fix_x is not None:                                  # evaluate a given siting: only batteries are optimized
        for xv_, val in zip(mas.xvars, fix_x): xv_.LB = xv_.UB = float(val)
        mas.M.update()
    M, S = mas.M, mas.S
    stats = dict(lazy=0, user=0, warm_cuts=0, tan_cuts=0, cb_calls=0, t_warm=0.0)

    def separate(yhat, zhat, thhat, add, kind):
        # solver tolerances can give y = -1e-9 etc.; the subproblem needs y >= 0. The cut stays valid
        # at any point (any dual-feasible solution gives a valid cut), so clipping is safe.
        yhat = np.clip(yhat, 0, None); zhat = np.clip(zhat, 0, 1)
        n = 0
        for s in range(S):
            D = mas.loads(s, zhat); Q, gy, gD = sub.solve(yhat, D)
            if thhat is None or thhat[s] > Q + tol * max(1.0, abs(Q)):
                add(mas.theta[s] <= mas.cut(s, Q, gy, gD, yhat, zhat)); n += 1
        stats[kind] += n
        return n

    # ---- phase 1: Kelley loop on the LP relaxation of the master (in place), in-out stabilized;
    #      Benders cuts and (if strengthen) MNL tangent cuts are kept as rows of the MIP master
    if warm_lp:
        t0 = time.time()
        for v in mas.intvars: v.VType = GRB.CONTINUOUS
        core = None; ub = np.nan
        for it in range(lp_iters):
            M.optimize(); ub = M.ObjVal
            yv = np.array(M.getAttr("X", mas.yvars)); zv = np.array(M.getAttr("X", mas.zvars))
            xv = np.array(M.getAttr("X", mas.xvars)); z0v = np.array(M.getAttr("X", mas.z0vars))
            new_t = 0
            if strengthen:
                for c in mas.mnl.separate(xv, z0v): M.addLConstr(c); new_t += 1
                stats["tan_cuts"] += new_t
            core = (yv, zv) if core is None else core
            ys, zs = ((lam * yv + (1 - lam) * core[0], lam * zv + (1 - lam) * core[1]) if inout else (yv, zv))
            ys = np.clip(ys, 0, None); zs = np.clip(zs, 0, 1)
            th = np.array(M.getAttr("X", mas.theta)); val = 0.0; new = 0
            for s_ in range(S):
                D = mas.loads(s_, zs); Q, gy, gD = sub.solve(ys, D); val += Q / S
                if inout or th[s_] > Q + tol * max(1.0, abs(Q)):
                    M.addLConstr(mas.theta[s_] <= mas.cut(s_, Q, gy, gD, ys, zs)); new += 1
            core = (ys, zs); stats["warm_cuts"] += new
            if verbose: print(f"  LP it {it}: bound {ub:.3f}, value at sep. point {val:.3f}, cuts {new}+{new_t}", flush=True)
            if new_t == 0 and (ub - val) / max(1, abs(ub)) < 1e-4:
                break
        for v in mas.intvars: v.VType = GRB.INTEGER
        stats["lp_iters"] = it + 1; stats["lp_bound"] = ub; stats["t_warm"] = time.time() - t0

    # ---- phase 2: one branch-and-bound tree, Benders cuts as lazy constraints
    yidx = mas.yvars; zidx = mas.zvars; th = mas.theta
    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            stats["cb_calls"] += 1
            yhat = np.array(model.cbGetSolution(yidx)); zhat = np.array(model.cbGetSolution(zidx))
            thhat = np.array(model.cbGetSolution(th))
            separate(yhat, zhat, thhat, model.cbLazy, "lazy")
        elif root_user_cuts and where == GRB.Callback.MIPNODE:
            if model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL and model.cbGet(GRB.Callback.MIPNODE_NODCNT) == 0:
                yhat = np.array(model.cbGetNodeRel(yidx)); zhat = np.array(model.cbGetNodeRel(zidx))
                thhat = np.array(model.cbGetNodeRel(th))
                separate(yhat, zhat, thhat, model.cbCut, "user")
    M.Params.LazyConstraints = 1; M.Params.MIPGap = gap
    M.Params.TimeLimit = max(1.0, time_limit - (time.time() - t_start))
    M.optimize(cb)

    xv = np.round(np.array([mas.vars[i].X for i in mas.x])).astype(int)
    yv = np.round(np.array([mas.vars[i].X for i in mas.y])).astype(int)
    # exact objective of the returned solution
    zv = V.mnl_shares(inst, xv.astype(float)); Qs = [sub.solve(yv, V.loads(inst, zv, m[s], p))[0] for s in range(S)]
    out = dict(x=xv, y=yv, obj=float(np.mean(Qs)), incumbent=M.ObjVal, bound=M.ObjBound, gap=M.MIPGap,
               nodes=M.NodeCount, status=M.Status, sec=time.time() - t_start, t_sub=sub.sec, n_sub=sub.n_solves,
               strengthen=strengthen, n_haase=mas.n_haase, n_tan_init=mas.n_tan, **stats)
    M.dispose()
    return out


# ============================================================ extensive form on Gurobi (optionally strengthened)
def solve_ef(inst, m, p, time_limit=3600, gap=1e-4, strengthen=False, sep_rounds=10, verbose=False, threads=0):
    """Same EF as bss_core.solve_extensive (built by it), solved directly in gurobipy."""
    t_start = time.time(); cap = {}
    def grab(self, *a, **k): cap["b"] = self; raise StopIteration
    old = V.Builder.solve_milp; V.Builder.solve_milp = grab
    try: V.solve_extensive(inst, m, p)
    except StopIteration: pass
    finally: V.Builder.solve_milp = old
    b = cap["b"]; A, lo, hi, c, lb, ub, integ = b.matrices()
    b0 = V.Builder(); x, y, z, z0 = V.first_stage(b0, inst, p)          # same leading index layout
    env = _env(verbose, threads); M = gp.Model(env=env)
    v = M.addMVar(b.n, lb=lb, ub=np.where(np.isinf(ub), GRB.INFINITY, ub),
                  vtype=np.where(integ > 0, GRB.INTEGER, GRB.CONTINUOUS), obj=c)
    eq = (lo == hi); le = np.isfinite(hi) & ~eq; ge = np.isfinite(lo) & ~eq
    M.addMConstr(A[eq], v, "=", lo[eq]); M.addMConstr(A[le], v, "<", hi[le]); M.addMConstr(A[ge], v, ">", lo[ge])
    vl = v.tolist(); xv_, z0v_ = [vl[i] for i in x], [vl[i] for i in z0]
    st = dict(n_haase=0, tan_cuts=0, sep_rounds=0, t_sep=0.0, lp_bound=None)
    if strengthen:
        t0 = time.time()
        mnl = MNLStrength(inst, xv_, [[vl[i] for i in zr] for zr in z], z0v_)
        for cn in mnl.haase_rows(): M.addLConstr(cn); st["n_haase"] += 1
        J = inst["J"]
        for xh in (np.zeros(J), np.full(J, p["n_st"] / J)):
            for cn in mnl.tangent_rows(xh): M.addLConstr(cn); st["tan_cuts"] += 1
        ints = [vl[i] for i in np.flatnonzero(integ)]
        for vv in ints: vv.VType = GRB.CONTINUOUS
        for rd in range(sep_rounds):
            M.optimize(); st["lp_bound"] = -M.ObjVal
            cuts = mnl.separate(np.array(M.getAttr("X", xv_)), np.array(M.getAttr("X", z0v_)))
            for cn in cuts: M.addLConstr(cn)
            st["tan_cuts"] += len(cuts); st["sep_rounds"] = rd + 1
            if verbose: print(f"  EF sep round {rd}: LP bound {-M.ObjVal:.3f}, tangents {len(cuts)}", flush=True)
            if not cuts: break
        for vv in ints: vv.VType = GRB.INTEGER
        st["t_sep"] = time.time() - t0
    M.Params.MIPGap = gap; M.Params.TimeLimit = max(1.0, time_limit - (time.time() - t_start))
    M.optimize()
    has = M.SolCount > 0
    out = dict(x=np.round(np.array(M.getAttr("X", xv_))).astype(int) if has else None,
               y=np.round(np.array(M.getAttr("X", [vl[i] for i in y]))).astype(int) if has else None,
               obj=-M.ObjVal if has else None, bound=-M.ObjBound, gap=M.MIPGap if has else np.inf,
               nodes=M.NodeCount, status=M.Status, sec=time.time() - t_start, nvar=M.NumVars, ncon=M.NumConstrs,
               strengthen=strengthen, **st)
    M.dispose(); return out
