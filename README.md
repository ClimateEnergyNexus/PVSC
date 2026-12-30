# PVSC Climate-Impact Analysis

This repository contains the station-level photovoltaic-storage-charging (PVSC) capacity optimization model and figure production scripts for the paper *"Climate change drives divergent returns to solar-integrated charging infrastructure across cities worldwide"*.

## Repository structure

```text
PVSC/
├── README.md
├── requirements.txt
├── Model/
│   └── station_level_optimization.py
└── Figure/
    ├── figstyle.py
    ├── Figure2.py
    ├── Figure3.py
    ├── Figure4.py
    ├── Figure5.py
    └── Figure6.py
```

## Requirements

Python 3.10+ with the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Model (`Model/station_level_optimization.py`)

The station-level model simulates 2,657 open-air EV charging stations across six cities (Amsterdam `AMS`, Johannesburg `JHB`, Los Angeles `LOA`, Melbourne `MEL`, São Paulo `SPO`, and Shenzhen `SZH`) at hourly resolution over a 15-year lifetime (131,400 hours).

Main model settings:

- Hourly PV generation is referenced to the 1986-2000 ERA5 baseline and scaled with bias-corrected projections from five CMIP6 GCMs under SSP1-2.6, SSP2-4.5, and SSP5-8.5.
- Time-of-use (TOU) tariff schedules (`valley`, `flat`, `peak`; +/-30% around the flat retail price) are indexed in local wall-clock time, with 2023 daylight saving time shifts applied in `AMS`, `LOA`, and `MEL`.
- Rule-based hourly dispatch enforces continuous SOC between 10% and 90%, a 0.5C hourly power limit, 90% one-way charge/discharge efficiencies, and annual throughput-driven SOH capacity fade (20% loss over 6,000 full-equivalent cycles at 80% usable DoD).
- Financial valuation uses a 7% real after-tax WACC, 10% untaxed Year-15 salvage value, user charging price `1.20 * p_TOU(t)` plus a US$0.04/kWh service fee, surplus PV export at the flat retail price, a US$0.007/kWh PV carbon credit, a 25% host/platform fee on positive charging gross margin, annual O&M (US$10/kW for PV, US$4/kWh for BESS, and 2% of charger CAPEX), 0.5%/yr PV degradation, and a 25% corporate tax rate with 15-year straight-line depreciation.
- PV and BESS capacities (`0 <= CAP_PV <= CAP_PV_max`, `0 <= CAP_BESS <= 5 * CAP_PV`) are optimized under historical climate using 10-start L-BFGS-B and held fixed across future scenarios. The script also evaluates Grid-only (`G`), PV-only (`P`), and PV+BESS (`S`) counterfactuals and two-factor Shapley decomposition.

Example command:

```bash
python Model/station_level_optimization.py \
  --city MEL \
  --sites-csv MEL_sites.csv \
  --pv-npz MEL_climate.npz \
  --load-npy MEL_loads.npy \
  --output-csv MEL_baseline_opt.csv
```

External TOU tariff or charger CAPEX tables can be passed via `--tou-excel` and `--charger-cost-excel` (run with `--help` for all options).

## Figures (`Figure/`)

Each script reads CSV summary tables and exports `.pdf`, `.svg`, and 600-DPI `.png` outputs using shared styling in `figstyle.py`.

- `Figure2.py`: historical diurnal load/PV profiles, station-level SSR, operational-phase CO2 reduction, and incremental retrofit NPV (`S-G`) and payback.
- `Figure3.py`: PV capacity factor changes, radiation/temperature/interaction decomposition, EV load shifts, and extreme-hour frequencies under SSP5-8.5.
- `Figure4.py`: whole-station NPV changes, end-of-century Shapley decomposition, and cumulative citywide annualized NPV differences through 2070 and 2100 (with Monte Carlo medians and 95% UI).
- `Figure5.py`: trajectories of relative SSR changes and operational-phase CO2 reduction across scenarios.
- `Figure6.py`: sensitivity of baseline NPV and end-of-century SSP5-8.5 climate signals to peak TOU price, PV cost, and BESS cost.

Example commands:

```bash
python Figure/Figure2.py --diurnal-data diurnal_profiles.csv --station-data baseline_stations_G_P_S.csv --output-base outputs/Figure2
python Figure/Figure3.py --ensemble-data pv_temp_ensemble_summary.csv --attribution-data fig3b_pv_attribution.csv --extreme-data fig3d_extreme_hours.csv --output-base outputs/Figure3
python Figure/Figure4.py --climate-data climate_impact_summary.csv --citywide-data citywide_UI.csv --output-base outputs/Figure4
python Figure/Figure5.py --climate-data climate_impact_summary.csv --output-base outputs/Figure5
python Figure/Figure6.py --sensitivity-data sensitivity.csv --output-base outputs/Figure6
```

Run any figure script with `--help` to view the required CSV columns.

## Data availability

Raw input datasets are not redistributed in this repository and are available from their original sources:

- Hourly EV charging station data (2023): Zenodo (https://doi.org/10.5281/zenodo.15814263)
- ERA5 hourly reanalysis (1986-2000): Copernicus Climate Data Store (https://cds.climate.copernicus.eu)
- CMIP6 projections (BCC-CSM2-MR, CNRM-CM6-1, MIROC6, MIROC-ES2H, MRI-ESM2-0): Earth System Grid Federation (https://esgf-node.llnl.gov)

## Citation

If you use this code, please cite the accompanying article. Citation details will be updated after publication.
