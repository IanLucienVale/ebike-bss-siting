#!/usr/bin/env bash
# Raw inputs for nyc/prep_data.py (not stored in the repository; grid.npz and restaurants_mn_bk.csv are included).
set -e
cd "$(dirname "$0")"
B=https://lehd.ces.census.gov/data/lodes/LODES8/ny
curl -fLO $B/wac/ny_wac_S000_JT00_2021.csv.gz && mv ny_wac_S000_JT00_2021.csv.gz ny_wac_2021.csv.gz
curl -fLO $B/rac/ny_rac_S000_JT00_2021.csv.gz && mv ny_rac_S000_JT00_2021.csv.gz ny_rac_2021.csv.gz
curl -fLO $B/ny_xwalk.csv.gz
# restaurants_mn_bk.csv: NYC DOHMH Restaurant Inspection Results, https://data.cityofnewyork.us/resource/43nn-pn8j.json
# (Manhattan and Brooklyn, one row per CAMIS); included in this folder.
