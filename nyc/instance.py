"""
NYC instances: geography from public data, swap timing informed by the NYC DOT 2024 pilot.

Geography (prep_data.py -> data/grid.npz): 0.5-km cells aligned with the Manhattan street grid over Manhattan and
north-west Brooklyn, with restaurant counts (DOHMH inspections), jobs (LODES WAC; lunch customers) and employed
residents (LODES RAC; dinner customers). Travel distance = L1 in the street-aligned frame.

Rider legs (each a sampled route; a class r = (leg, state of charge, start period)):
  commute_in   home/entry point -> first restaurant of a shift   (start before the lunch and the dinner shift)
  order        delivery (restaurant -> customer) or reposition (customer -> next restaurant), lunch/dinner peaks
  commute_out  last customer -> home/exit point                     (after the lunch shift, after the dinner shift)
Where riders live follows the pilot's baseline survey (Brooklyn 28%, Manhattan 26%, Queens 22%, Bronx 22%; most
Manhattan residents in Upper Manhattan). Queens and Bronx riders enter Manhattan at bridgeheads; Brooklyn riders who
work in Manhattan cross the Brooklyn, Manhattan or Williamsburg Bridge.

Candidate sites: the five pilot sites, three areas requested by pilot participants (Midtown, Upper East Side,
Upper West Side), and further cells chosen greedily by restaurant count with a minimum spacing.

Periods: 30 minutes from 9:00 (t = 1) to 24:00 (t = T = 30).
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_data import to_uv

GRID = np.load(os.path.join(HERE, "data", "grid.npz"))

NAMED = {  # lat, lon
    "Plaza de las Americas": (40.8395, -73.9405), "Cooper Square": (40.7286, -73.9910),
    "Essex Market": (40.7187, -73.9880), "Willoughby St": (40.6921, -73.9870),
    "Brooklyn Army Terminal": (40.6455, -74.0240),
    "Midtown (Bryant Park)": (40.7536, -73.9832), "Upper East Side (E 86 St)": (40.7795, -73.9555),
    "Upper West Side (W 72 St)": (40.7781, -73.9817)}
PILOT = ["Plaza de las Americas", "Cooper Square", "Essex Market", "Willoughby St", "Brooklyn Army Terminal"]
PILOT_SWAP = ["Plaza de las Americas", "Cooper Square", "Essex Market", "Brooklyn Army Terminal"]  # had swap cabinets
BRIDGES_BK = [((40.7003, -73.9904), (40.7115, -74.0043)),      # Brooklyn Br.: Brooklyn end, Manhattan end
              ((40.6995, -73.9875), (40.7163, -73.9963)),      # Manhattan Br.
              ((40.7106, -73.9622), (40.7177, -73.9860))]      # Williamsburg Br.
ENTRY_QN = [(40.7605, -73.9640)]                               # Queensboro Br., Manhattan end
ENTRY_BX = [(40.8046, -73.9340), (40.8288, -73.9349), (40.8466, -73.9270)]  # Willis/3rd Ave, Macombs Dam, Washington Br.

P = dict(T=30, L=4, Delta=1, G=10, eps=0.01, speed=6.0,
          beta=2.0, d0=0.75, delta=0.75, access=0.1, arc_km=2.0,
          n_paths=300, J=40, min_spacing=1.0, gravity_km=1.5,
          share=dict(commute_in=0.25, order=0.65, commute_out=0.10),     # calibrated (calibrate_refine)
          soc_bins=dict(commute_in=(1.0, 2.5, 5.0, 10.0), order=(0.5, 1.0, 2.0, 3.5), commute_out=(1.0, 2.5, 5.0, 10.0)),
          soc_prob=dict(commute_in=(0.25, 0.30, 0.30, 0.15), order=(0.15, 0.25, 0.35, 0.25), commute_out=(0.35, 0.30, 0.25, 0.10)),
          gamma=dict(commute_in=0.3, order=0.8, commute_out=0.2),    # outside-option gain per km of range
          home=dict(BK=0.28, MN=0.26, QN=0.22, BX=0.22), bk_works_in_bk=0.4, mn_upper=0.7, upper_v=9.0,
          t_in=((2, 6), (13, 18)), p_in_lunch=0.5,                    # 9:30-12:00, 15:00-18:00 (calibrated)
          t_out=((11, 13), (25, 29)), p_out_lunch=0.4,                # 14:00-15:30, 21:00-23:30 (calibrated)
          lunch_peak=8, dinner_peak=21, peak_sd=2.0, dinner_ratio=1.4, base_rate=0.1, t_ord=(3, 29),
          daily_need=4000.0, n_st=10, Y=240, ymax=32, power=None,     # power: concurrent charges per site (None = no limit)
          sd_day=0.2, sd_regblk=0.25)


def _uv(ll): return np.array(to_uv(ll[0], ll[1]))


def _bump(y, mu, sd): return np.exp(-((y - mu) ** 2) / (2 * sd ** 2))


def l1(a, b): return np.abs(a - b).sum(-1)


def route(a, b, cell=0.5):
    """Points every ~cell km along an L1 route a -> b (cross-street first, then along the avenue)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    corner = np.array([b[0], a[1]]); pts = [a]
    for s, e in ((a, corner), (corner, b)):
        n = int(math.ceil(l1(s, e) / cell))
        pts += [s + (e - s) * k / n for k in range(1, n + 1)] if n else []
    return np.array(pts)


def candidates(p=P):
    """Named sites, then cells taken alternately from two rankings (restaurant count; rider-route traffic from a
    fixed reference sample of 3,000 legs), skipping cells closer than min_spacing to a chosen site."""
    uv, rest = GRID["uv"], GRID["rest"]
    ref = sample_legs(np.random.default_rng(12345), p, 3000)
    traffic = np.zeros(len(uv))
    for _, pts, _, _ in ref:
        traffic[np.unique(np.argmin(l1(pts[:, None, :], uv[None, :, :]), 1))] += 1
    names = list(NAMED); pts = [_uv(NAMED[k]) for k in names]
    ranks = [list(np.argsort(-rest)), list(np.argsort(-traffic))]; tags = ["rest", "traffic"]; k = 0
    while len(pts) < p["J"] and any(ranks):
        r = ranks[k % 2]
        while r:
            i = r.pop(0)
            if min(l1(uv[i], q) for q in pts) >= p["min_spacing"]:
                pts.append(uv[i].copy()); names.append(f"{tags[k % 2]} cell {tuple(int(a) for a in GRID['ij'][i])}"); break
        k += 1
    return np.array(pts), names


def order_profile(p=P):
    t = np.arange(p["t_ord"][0], p["t_ord"][1] + 1)
    lam = p["base_rate"] + _bump(t, p["lunch_peak"], p["peak_sd"]) + p["dinner_ratio"] * _bump(t, p["dinner_peak"], p["peak_sd"] * 1.25)
    return t, lam / lam.sum()


def sample_legs(rng, p, n):
    """n sampled rider legs: list of (kind, route points (k, 2), start period, region)."""
    uv, boro = GRID["uv"], GRID["boro"]
    norm = lambda w: w / w.sum()
    w_rest = {b: norm(GRID["rest"] * (boro == b)) for b in (0, 1)}
    w_jobs = {b: norm(GRID["jobs"] * (boro == b)) for b in (0, 1)}
    w_res = {b: norm(GRID["res"] * (boro == b)) for b in (0, 1)}
    upper = (uv[:, 1] >= p["upper_v"]) & (boro == 0)
    w_res_upper = norm(GRID["res"] * upper)
    tg, tp = order_profile(p)
    jit = lambda q: q + rng.uniform(-0.25, 0.25, 2)              # position within the cell
    pick = lambda w: jit(uv[rng.choice(len(uv), p=w)])

    def home_and_work():
        h = rng.choice(list(p["home"]), p=norm(np.array(list(p["home"].values()))))
        if h == "BK":
            home = pick(w_res[1])
            if rng.random() < p["bk_works_in_bk"]: return [home], 1
            br = BRIDGES_BK[rng.integers(3)]; return [home, _uv(br[0]), _uv(br[1])], 0
        if h == "MN":
            return [pick(w_res_upper) if rng.random() < p["mn_upper"] else pick(w_res[0])], 0
        ent = ENTRY_QN if h == "QN" else ENTRY_BX
        return [_uv(ent[rng.integers(len(ent))])], 0

    legs = []                                                    # (kind, waypoints, t0, region)
    kinds = list(p["share"]); kp = np.array([p["share"][k] for k in kinds])
    while len(legs) < n:
        kind = kinds[rng.choice(3, p=kp)]
        if kind == "order":
            t0 = int(rng.choice(tg, p=tp)); b = 0 if rng.random() < 0.75 else 1
            a_l = float(np.clip((16 - t0) / 6, 0, 1))             # lunch -> jobs, dinner -> residents
            w_c = norm(a_l * w_jobs[b] + (1 - a_l) * w_res[b])
            if rng.random() < 0.5:                                # delivery: customer near the restaurant
                a = pick(w_rest[b]); wp = [a, pick(norm(w_c * np.exp(-l1(uv, a) / p["gravity_km"])))]
            else:                                                 # reposition: next restaurant near the customer
                a = pick(w_c); g = w_rest[b] * np.exp(-l1(uv, a) / p["gravity_km"]); wp = [a, pick(norm(g))]
        else:
            hw, b = home_and_work()
            lunch = rng.random() < (p["p_in_lunch"] if kind == "commute_in" else p["p_out_lunch"])
            lo, hi = (p["t_in"] if kind == "commute_in" else p["t_out"])[0 if lunch else 1]
            t0 = int(rng.integers(lo, hi + 1))
            if kind == "commute_in":
                wp = hw + [pick(w_rest[b])]
            else:
                w_c = w_jobs[b] if lunch else w_res[b]
                wp = [pick(w_c)] + hw[::-1]
        pts = np.concatenate([route(wp[i], wp[i + 1])[(1 if i else 0):] for i in range(len(wp) - 1)])
        if l1(pts[0], pts[-1]) < 0.75 and len(wp) == 2: continue
        reg = 3 if GRID["boro"][np.argmin(l1(uv, pts[0]))] == 1 else (0 if pts[0][1] < -1.0 else (1 if pts[0][1] < 6.0 else 2))
        legs.append((kind, pts, t0, reg))
    return legs


def make_instance(seed=0, p=P):
    rng = np.random.default_rng(seed)
    sites, names = candidates(p); J = len(sites)
    kinds = list(p["share"])
    legs = sample_legs(rng, p, p["n_paths"])
    n_paths = len(legs); cls, K, tarr, detour, base, v0, region, block, lkind = [], [], [], [], [], [], [], [], []
    share_by_kind = {k: sum(l[0] == k for l in legs) for k in kinds}
    for pi, (kind, pts, t0, reg) in enumerate(legs):
        cum = np.concatenate([[0], np.cumsum(l1(pts[1:], pts[:-1]))])
        dPS = l1(pts[:, None, :], sites[None, :, :]) + p["access"]      # (n_pts, J)
        bins, probs = p["soc_bins"][kind], p["soc_prob"][kind]
        w_leg = p["share"][kind] / share_by_kind[kind]                   # each kind keeps its share of need
        for ei, e in enumerate(bins):
            best = {}
            for k in range(len(pts)):
                for j in np.flatnonzero(dPS[k] <= p["delta"]):
                    d = dPS[k, j]
                    if cum[k] + d <= e and (j not in best or d < best[j][0]): best[j] = (d, cum[k])
            ks = sorted(best)
            cls.append((pi, ei, t0)); K.append(np.array(ks, int)); lkind.append(kind)
            tarr.append(np.array([min(p["T"], t0 + int((best[j][1] + best[j][0]) // p["speed"])) for j in ks], int))
            detour.append(np.array([best[j][0] for j in ks]))
            base.append(p["daily_need"] * w_leg * probs[ei])
            v0.append(math.exp(-p["beta"] * p["d0"]) * math.exp(p["gamma"][kind] * (e - bins[0])))
            region.append(reg); block.append(0 if t0 <= 10 else (1 if t0 <= 18 else 2))
    v = [np.exp(-p["beta"] * d) for d in detour]
    dJJ = l1(sites[:, None, :], sites[None, :, :])
    arcs = [(j, k) for j in range(J) for k in range(J) if j != k and dJJ[j, k] <= p["arc_km"]]
    power = None if p["power"] is None else np.broadcast_to(np.asarray(p["power"], float), J).copy()
    return dict(sites=sites, names=names, J=J, R=len(cls), cls=cls, K=K, tarr=tarr, v=v, v0=np.array(v0),
                base=np.array(base), arcs=arcs, legs=legs, n_paths=n_paths, kind=np.array(lkind),
                region=np.array(region), block=np.array(block), power=power)


def scenarios(inst, S, seed, p=P):
    rng = np.random.default_rng(seed)
    day = rng.lognormal(-p["sd_day"] ** 2 / 2, p["sd_day"], S)
    rb = rng.lognormal(-p["sd_regblk"] ** 2 / 2, p["sd_regblk"], (S, 4, 3))
    mean = inst["base"][None, :] * day[:, None] * rb[:, inst["region"], inst["block"]]
    return rng.poisson(mean).astype(float)


def describe(inst, p=P):
    nK = np.array([len(k) for k in inst["K"]])
    out = dict(R=inst["R"], J=inst["J"], n_paths=inst["n_paths"], arcs=len(inst["arcs"]),
               mean_choice_set=float(nK.mean()), need_no_site=float(inst["base"][nK == 0].sum() / inst["base"].sum()),
               need_by_kind={k: float(inst["base"][inst["kind"] == k].sum()) for k in p["share"]},
               leg_km={k: float(np.mean([l1(l[1][0], l[1][-1]) for l in inst["legs"] if l[0] == k])) for k in p["share"]})
    return out
