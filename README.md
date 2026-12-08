# Behavior-Aware Siting of E-Bike Battery-Swapping Stations

**Embedding logit choice in two-stage stochastic optimization, solved by strengthened branch-and-Benders-cut**

Where should battery-swapping cabinets for food-delivery e-bikes go, and how many batteries should each hold?
Riders choose among the cabinets near their route, so the demand each cabinet receives depends on the whole layout.
Batteries also need about two hours to recharge, so *when* that demand arrives matters as much as how much of it there is.

This repository contains the model, the algorithm, the experiments and a working paper
([`report/BSS_report.pdf`](report/BSS_report.pdf)).

## Model

- **First stage:** site opening `x`, battery allocation `y`, and rider choice shares `z`.
  - Riders choose by a multinomial logit (MNL) among route-feasible sites.
  - The MNL is linearized exactly for binary `x`.
- **Layout-dependent loads:** the requests at site `j` in period `t` are `D_jts = Σ_r m_rs z_rj`. They are linear in `z`, so the problem remains a standard two-stage stochastic program.
- **Second stage (per scenario):** a time-expanded battery-inventory network with
  - charging lag,
  - van rebalancing,
  - optionally, a per-site charging-power cap.
- **Sample average approximation** over Cox–Poisson demand scenarios, with day-level and region × time-block shocks.

## Algorithm

- **Branch-and-Benders-cut:** single tree with Gurobi lazy-constraint callbacks, one optimality cut per scenario (multi-cut), and an in-out stabilized LP warm start.
- **Two families of valid inequalities for the MNL linearization**, adapted from choice-based facility location:
  - single-site share bounds;
  - tangent (outer-approximation) cuts on the no-swap share.

## Key results

| | |
|---|---|
| Root relaxation gap (synthetic, 5 instances) | 29–37% → **0.4–1.1%** with the inequalities |
| 30 scenarios | strengthened BBC solves all instances in 86–114 s, **6.2× faster** on average than the extensive form |
| 300 scenarios (1.29M-variable extensive form) | strengthened BBC solves all 3 instances in 657–920 s; of the other methods tested, the strengthened extensive form solves 2 of 3 within an hour and the plain one none |
| SAA quality (NYC, 10 replications × 5 instances) | selected layouts within **1.5–4.5%** of the true optimum (95% confidence) |
| NYC case study (5 instances, out of sample) | optimal layouts serve **47%** more swaps than restaurant-density siting (38–60%), and 37% more under a non-anticipative policy without rebalancing |

Without the inequalities, branch-and-Benders-cut is *slower* than the extensive form. Strengthening and decomposition are complementary.
Limitations are discussed in Section 8 of the report. Among them:
- the rider behavior parameters are assumed, not estimated;
- the per-site power cap is not solved to optimality within an hour.

## Repository layout

```
core/bss_core.py       MNL shares, station-period loads, recourse builder, extensive form (scipy)
synthetic/             grid-city instances and the algorithm comparison (report Section 6)
  benders.py           branch-and-Benders-cut, subproblem, cut generation
  mnl_strength.py      valid inequalities (single-site bounds, tangent cuts)
  instance.py          instance and scenario generator
  compare.py           EF / EF+S / BBC / BBC+S runs              ->  cmp_*.json
  scal_table.py        scalability table from cmp_*.json
nyc/                   Manhattan + western Brooklyn case study (report Section 7)
  prep_data.py         public data -> 0.5-km grid (data/grid.npz)
  instance.py          rider legs, candidate sites, scenarios
  benders.py           recourse with charging queue and power cap; branch-and-Benders-cut
  pilot_targets.py     targets from the NYC DOT 2024 pilot report
  calibrate.py         calibration to the pilot's hourly profile (grid search; calibrate_refine.py refines it)
  run.py               optimized vs reference layouts            ->  result_seed*_S30_P*.json
  aggregate.py         tables in the report
  power_followup.py, anticipation_check.py, withhold_check.py, saa_ci.py    robustness checks
report/                working paper (LaTeX + PDF)
```

## Running

Requires Python 3.10+, `numpy`, `scipy` and `gurobipy`. Gurobi needs a license; free academic licenses are available.

```bash
pip install -r requirements.txt

# synthetic: algorithm comparison (METHOD in EF, EFS, BBC, BBCS)
cd synthetic && python compare.py BBCS 30 0

# NYC case study: one instance, 30 scenarios, no power cap, 1-hour limit
cd nyc && python run.py 0 30 none 3600
python aggregate.py
```

`GRB_THREADS` sets the number of Gurobi threads. The result files of the runs in the report are included.

## Data

- **Restaurants:** NYC DOHMH Restaurant Inspection Results ([NYC Open Data, 43nn-pn8j](https://data.cityofnewyork.us/Health/DOHMH-New-York-City-Restaurant-Inspection-Results/43nn-pn8j)), deduplicated by establishment. Included as `nyc/data/restaurants_mn_bk.csv`.
- **Jobs and employed residents:** U.S. Census Bureau LEHD LODES8, New York, 2021 (WAC, RAC, crosswalk). Download with `nyc/data/download_data.sh`. The processed grid `nyc/data/grid.npz` is included.
- **Calibration targets:** NYC DOT, *Safer Charging, Safer Deliveries: Lessons from NYC DOT's Public E-Bike Charging Pilot* (2024), [PDF](https://www.nyc.gov/html/dot/downloads/pdf/safer-charging-safer-deliveries.pdf). The hourly profile was read from a chart, so it is approximate; the report is linked here, not redistributed.

## Author

Hongyi (Ian) Zhu. Working paper, December 2026.

## License

Code: MIT (see [`LICENSE`](LICENSE)). The restaurant data are from NYC Open Data and the LODES data from the U.S. Census Bureau, under their respective terms.
