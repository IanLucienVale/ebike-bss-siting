"""
Aggregate public NYC data to a 0.5-km grid aligned with the Manhattan street grid.

Inputs (data/):
  restaurants_mn_bk.csv   NYC DOHMH Restaurant Inspection Results (data.cityofnewyork.us, 43nn-pn8j),
                          one row per restaurant (CAMIS), Manhattan + Brooklyn
  ny_wac_2021.csv.gz      LEHD LODES8 Workplace Area Characteristics (jobs by work block)   -> lunch customers
  ny_rac_2021.csv.gz      LEHD LODES8 Residence Area Characteristics (workers by home block) -> dinner customers
  ny_xwalk.csv.gz         LODES geography crosswalk (block internal-point lat/lon, county)
Output: data/grid.npz with cell coordinates (km, rotated frame) and weights.

Frame: local equirectangular projection around (40.75, -73.98), rotated by 29 degrees so that Manhattan
avenues are vertical (v axis, uptown positive) and streets horizontal (u axis). Travel distance = L1 in
this frame (street-grid metric). Study area: Manhattan + Brooklyn within 6.5 km of Downtown Brooklyn.
"""
import os, gzip, csv, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data")
LAT0, LON0, ROT = 40.75, -73.98, math.radians(29.0)
KY, KX = 111.0, 111.32 * math.cos(math.radians(LAT0))
CELL = 0.5
DTBK = (40.6928, -73.9903)          # Downtown Brooklyn (Borough Hall)


def to_uv(lat, lon):
    e = (np.asarray(lon) - LON0) * KX; n = (np.asarray(lat) - LAT0) * KY
    return e * math.cos(ROT) - n * math.sin(ROT), e * math.sin(ROT) + n * math.cos(ROT)


def in_area(lat, lon, county):
    if county == "36061": return True
    if county == "36047":
        dk = math.hypot((lat - DTBK[0]) * KY, (lon - DTBK[1]) * KX)
        return dk <= 6.5
    return False


def main():
    blk = {}
    with gzip.open(os.path.join(D, "ny_xwalk.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            c = r["cty"]
            if c in ("36061", "36047"):
                blk[r["tabblk2020"]] = (float(r["blklatdd"]), float(r["blklondd"]), c)
    pts = {"jobs": [], "res": [], "rest": []}
    for key, fn in (("jobs", "ny_wac_2021.csv.gz"), ("res", "ny_rac_2021.csv.gz")):
        col = "w_geocode" if key == "jobs" else "h_geocode"
        with gzip.open(os.path.join(D, fn), "rt") as f:
            for r in csv.DictReader(f):
                b = blk.get(r[col])
                if b and in_area(*b): pts[key].append((b[0], b[1], float(r["C000"]), b[2]))
    with open(os.path.join(D, "restaurants_mn_bk.csv")) as f:
        for r in csv.DictReader(f):
            la, lo = float(r["lat"]), float(r["lon"]); c = "36061" if r["boro"] == "Manhattan" else "36047"
            if in_area(la, lo, c): pts["rest"].append((la, lo, 1.0, c))
    cells = {}
    for key, L in pts.items():
        a = np.array([(p[0], p[1], p[2]) for p in L]); u, v = to_uv(a[:, 0], a[:, 1])
        iu, iv = np.floor(u / CELL).astype(int), np.floor(v / CELL).astype(int)
        for k, (i, j) in enumerate(zip(iu, iv)):
            e = cells.setdefault((i, j), dict(rest=0., jobs=0., res=0., mn=0., bk=0.))
            e[key] += a[k, 2]; e["mn" if L[k][3] == "36061" else "bk"] += 1
    keys = sorted(cells)
    uv = np.array([((i + .5) * CELL, (j + .5) * CELL) for i, j in keys])
    W = {k: np.array([cells[c][k] for c in keys]) for k in ("rest", "jobs", "res")}
    boro = np.array([0 if cells[c]["mn"] >= cells[c]["bk"] else 1 for c in keys])   # 0 Manhattan, 1 Brooklyn
    np.savez(os.path.join(D, "grid.npz"), uv=uv, boro=boro, **W, ij=np.array(keys))
    print(f"cells {len(keys)} (Manhattan {int((boro == 0).sum())}, Brooklyn {int((boro == 1).sum())}); "
          f"restaurants {W['rest'].sum():.0f}, jobs {W['jobs'].sum():.0f}, resident workers {W['res'].sum():.0f}")


if __name__ == "__main__":
    main()
