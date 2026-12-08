"""
Synthetic grid-city instances with structured swap demand (model and recourse from core/bss_core.py).

  1. Path weights: ODs are sampled from the densities, so each sampled path has weight 1/n_paths.
  2. Two leg types, each a sampled path:
       delivery   : restaurant -> customer
       reposition : last customer -> next restaurant (gravity: nearby restaurants likelier)
  3. Space-time structure: order intensity has a lunch and a dinner peak; lunch orders go
     to office areas, dinner orders to residential areas (customer density depends on t).
  4. Start periods drawn from the order profile over t = 2..21 (10:30-20:30), not 5 fixed times.
  5. Scenarios: Cox process. m_rs ~ Poisson(base_r * day_s * shock_{s, region(r), block(r)}),
     region = origin band (south / middle / north), block = lunch / afternoon / dinner.

Synthetic data, not NYC.
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))
import bss_core as V

P3 = dict(V.P)
P3.update(n_paths=250, share_reposition=0.5, gravity_km=1.5, min_len=2,
          t_first=2, t_last=21,                       # start periods (30-min from 10:00)
          lunch_peak=6, dinner_peak=18, peak_sd=2.5, dinner_ratio=1.3, base_rate=0.15,
          sd_day=0.2, sd_regblk=0.25)


def _bump(y, mu, sd): return np.exp(-((y - mu) ** 2) / (2 * sd ** 2))


def densities(nodes):
    y = nodes[:, 1]
    w_rest = 0.2 + 3 * _bump(y, 4.5, .6) + 2 * _bump(y, 1.0, .5)
    w_office = 0.2 + 2.5 * _bump(y, 1.25, .6) + 2 * _bump(y, 4.25, .6)  # lunch customers
    w_home = 0.4 + 2 * _bump(y, 2.75, .7) + 1.5 * _bump(y, 5.5, .5)     # dinner customers
    return w_rest, w_office, w_home


def order_profile(p=P3):
    t = np.arange(p["t_first"], p["t_last"] + 1)
    lam = p["base_rate"] + _bump(t, p["lunch_peak"], p["peak_sd"] / 1.5) \
        + p["dinner_ratio"] * _bump(t, p["dinner_peak"], p["peak_sd"])
    return t, lam / lam.sum()


def lunch_share(t, p=P3):
    """weight of office (vs home) customers at start period t: 1 at lunch, 0 at dinner."""
    return float(np.clip((14 - t) / (14 - 9), 0, 1))


def block_of(t):
    return 0 if t <= 10 else (1 if t <= 14 else 2)   # lunch / afternoon / dinner


def make_instance(seed=0, p=P3):
    rng = np.random.default_rng(seed)
    rows, cols, cell = p["rows"], p["cols"], p["cell"]
    nodes = np.array([((c + .5) * cell, (r + .5) * cell) for r in range(rows) for c in range(cols)])
    N = len(nodes)
    sites = np.array([k for k in range(N) if (k // cols + k % cols) % 2 == 0]); J = len(sites)
    L1 = lambda a, b: np.abs(a - b).sum(-1)
    dNN = L1(nodes[:, None, :], nodes[None, :, :])
    dNJ = L1(nodes[:, None, :], nodes[sites][None, :, :]) + 0.25
    w_rest, w_office, w_home = densities(nodes)
    tgrid, tprob = order_profile(p)
    norm = lambda w: w / w.sum()

    paths, leg, tstart = [], [], []
    while len(paths) < p["n_paths"]:
        t0 = int(rng.choice(tgrid, p=tprob)); a_l = lunch_share(t0, p)
        w_cust = a_l * norm(w_office) + (1 - a_l) * norm(w_home)
        if rng.random() < p["share_reposition"]:
            a = rng.choice(N, p=norm(w_cust))                                   # last drop-off
            b = rng.choice(N, p=norm(w_rest * np.exp(-dNN[a] / p["gravity_km"])))
            kind = "reposition"
        else:
            a = rng.choice(N, p=norm(w_rest)); b = rng.choice(N, p=norm(w_cust)); kind = "delivery"
        ra, ca = divmod(a, cols); rb, cb = divmod(b, cols)
        if abs(ra - rb) + abs(ca - cb) < p["min_len"]:
            continue
        seq = [a]; r, c = ra, ca
        while c != cb: c += 1 if cb > c else -1; seq.append(r * cols + c)
        while r != rb: r += 1 if rb > r else -1; seq.append(r * cols + c)
        paths.append(seq); leg.append(kind); tstart.append(t0)
    n_paths = len(paths)

    soc_bins, soc_prob = p["soc_bins"], p["soc_prob"]
    cls, K, tarr, detour = [], [], [], []
    for pi, seq in enumerate(paths):
        cum = np.concatenate([[0], np.cumsum([cell] * (len(seq) - 1))])
        t0 = tstart[pi]
        for ei, e in enumerate(soc_bins):
            best = {}
            for n, s_n in zip(seq, cum):
                for j in range(J):
                    d = dNJ[n, j]
                    if d <= p["delta"] and s_n + d <= e and (j not in best or d < best[j][0]):
                        best[j] = (d, s_n)
            ks = sorted(best)
            cls.append((pi, ei, t0)); K.append(np.array(ks, int))
            tarr.append(np.array([min(p["T"], t0 + int(math.floor((best[j][1] + best[j][0]) / p["speed"]))) for j in ks], int))
            detour.append(np.array([best[j][0] for j in ks]))
    base = np.array([p["daily_need"] / n_paths * soc_prob[ei] for (_, ei, _) in cls])
    v = [np.exp(-p["beta"] * dt) for dt in detour]
    v0 = np.array([math.exp(-p["beta"] * p["d0"]) * math.exp(p["gamma"] * (soc_bins[ei] - soc_bins[0])) for (_, ei, _) in cls])
    dJJ = L1(nodes[sites][:, None, :], nodes[sites][None, :, :])
    arcs = [(j, k) for j in range(J) for k in range(J) if j != k and dJJ[j, k] <= p["arc_km"]]
    region = np.array([min(2, int(nodes[paths[c[0]][0], 1] // 2.0)) for c in cls])     # origin band
    block = np.array([block_of(c[2]) for c in cls])
    return dict(nodes=nodes, sites=sites, J=J, R=len(cls), cls=cls, K=K, tarr=tarr, v=v, v0=v0,
                base=base, arcs=arcs, paths=paths, leg=leg, tstart=np.array(tstart),
                path_w=np.full(n_paths, 1 / n_paths), n_paths=n_paths, soc_bins=soc_bins,
                region=region, block=block)


def scenarios(inst, S, seed, p=P3):
    rng = np.random.default_rng(seed)
    day = rng.lognormal(-p["sd_day"] ** 2 / 2, p["sd_day"], S)
    rb = rng.lognormal(-p["sd_regblk"] ** 2 / 2, p["sd_regblk"], (S, 3, 3))
    mean = inst["base"][None, :] * day[:, None] * rb[:, inst["region"], inst["block"]]
    return rng.poisson(mean).astype(float)                                     # (S, R)


def describe(inst, p=P3):
    """Summary statistics used in the notes."""
    nK = np.array([len(k) for k in inst["K"]])
    lens = np.array([len(s) - 1 for s in inst["paths"]]) * p["cell"]
    t_arr = np.concatenate([t for t in inst["tarr"] if len(t)])
    return dict(R=inst["R"], n_paths=inst["n_paths"],
                share_reposition=float(np.mean([l == "reposition" for l in inst["leg"]])),
                path_km_mean=float(lens.mean()), mean_choice_set=float(nK.mean()),
                classes_no_site=int((nK == 0).sum()),
                need_by_block=[float(inst["base"][inst["block"] == b].sum()) for b in range(3)],
                need_by_region=[float(inst["base"][inst["region"] == g].sum()) for g in range(3)],
                arrival_period_range=[int(t_arr.min()), int(t_arr.max())])
