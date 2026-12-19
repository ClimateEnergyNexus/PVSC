import glob
import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=FutureWarning)

TZ_OFFSET = {'AMS': 1, 'JHB': 2, 'LOA': -8, 'MEL': 10, 'SPO': -3, 'SZH': 8}

def _build_tou_data():
    path = r"D:\data\TOU.xlsx"
    if not os.path.exists(path):
        raise FileNotFoundError(f"TOU file not found: {path}")
    df = pd.read_excel(path)
    df["hour"] = pd.to_datetime(df["time"], format="%H:%M:%S").dt.hour

    tou_data = {}
    for city in df["city"].unique():
        city_df = df[df["city"] == city]
        tou_prices = {}
        tou_periods = {}
        for period_type in city_df["Type"].unique():
            period_df = city_df[city_df["Type"] == period_type]
            hours = tuple(sorted(period_df["hour"].tolist()))
            price = period_df["tou_prices"].iloc[0]
            tou_prices[period_type] = price
            tou_periods[period_type] = {"hours": hours}
        base_price = tou_prices.get("flat", float(np.mean(list(tou_prices.values()))))
        tou_data[city] = {
            "tou_prices": tou_prices,
            "tou_periods": tou_periods,
            "tou_sell_prices": {k: base_price for k in tou_prices},
        }
    return tou_data


DEFAULT_TECH_SPECS = {
    "AMS": {"pv_cost_per_kw": 990.0, "ess_cost_per_kwh": 177.0},
    "JHB": {"pv_cost_per_kw": 800.0, "ess_cost_per_kwh": 125.0},
    "LOA": {"pv_cost_per_kw": 1120.0, "ess_cost_per_kwh": 219.0},
    "MEL": {"pv_cost_per_kw": 720.0, "ess_cost_per_kwh": 160.0},
    "SPO": {"pv_cost_per_kw": 680.0, "ess_cost_per_kwh": 125.0},
    "SZH": {"pv_cost_per_kw": 550.0, "ess_cost_per_kwh": 73.0},
}


def _build_tech_specs():
    path = r"D:\data\Technical and Economic Specifications.xlsx"
    if not os.path.exists(path):
        return dict(DEFAULT_TECH_SPECS)
    df = pd.read_excel(path)
    tech_specs = dict(DEFAULT_TECH_SPECS)
    for _, row in df.iterrows():
        city = row["city"]
        tech_specs[city] = {
            "pv_cost_per_kw": float(row["pv_cost_per_kw"]),
            "ess_cost_per_kwh": float(row["ess_cost_per_kwh"]),
        }
    return tech_specs


TOU_DATA = _build_tou_data()
TECH_SPECS = _build_tech_specs()


def _build_charger_cost_func():
    path = r"D:\data\per charger cost.xlsx"
    df = pd.read_excel(path)
    power_kw = df.iloc[:, 1].values.astype(float)
    cost_usd = df.iloc[:, 2].values.astype(float)
    last_slope = (cost_usd[-1] - cost_usd[-2]) / (power_kw[-1] - power_kw[-2])
    def per_charger_cost(avg_power_kw):
        if avg_power_kw > power_kw[-1]:
            return float(cost_usd[-1] + last_slope * (avg_power_kw - power_kw[-1]))
        return float(np.interp(avg_power_kw, power_kw, cost_usd))
    return per_charger_cost


per_charger_cost = _build_charger_cost_func()


@dataclass
class EconomicConfig:
    # R1 private after-tax commercial parameters (Option C-1)
    discount_rate: float = 0.07                 # 7% real after-tax WACC
    project_lifetime: int = 15
    depreciation_years: int = 15                # 15-year straight-line tax depreciation
    charge_multiplier: float = 1.0              # 1.0x TOU electricity price on charging revenue
    charge_service_price: float = 0.04          # US$/kWh service fee
    carbon_credit_per_kwh_pv: float = 0.007     # US$/kWh PV carbon credit (taxable revenue)
    host_fee_rate: float = 0.25                 # 25% host/platform share of charging gross margin
    corporate_tax_rate: float = 0.25            # 25% corporate income tax on positive taxable income
    salvage_rate: float = 0.10
    pv_degradation_per_year: float = 0.005      # 0.5%/yr PV degradation
    charger_om_fraction: float = 0.02           # 2%/yr charger O&M on installed charger CAPEX
    charger_capex_multiplier: float = 1.0       # 1.0x charger hardware cost (confirmed for R1)

    pv_cost_per_kw: float = 550
    ess_cost_per_kwh: float = 73
    om_cost_pv_per_kw_year: float = 10
    om_cost_ess_per_kwh_year: float = 4

    ess_charge_eff: float = 0.90
    ess_discharge_eff: float = 0.90
    ess_soc_min: float = 0.10
    ess_soc_max: float = 0.90
    ess_c_rate: float = 0.5

    ess_cycle_life: int = 6000
    ess_avg_dod: float = 0.80
    max_storage_duration_h: float = 5.0

    max_pv_capacity_kw: float = 100
    max_ess_capacity_kwh: float = 500

    tou_prices: Dict[str, float] = None
    tou_periods: Dict = None
    tou_sell_prices: Dict[str, float] = None

    city: str = "SZH"

    def __post_init__(self):
        if self.city not in TOU_DATA:
            available_cities = list(TOU_DATA.keys())
            raise ValueError(
                f"City '{self.city}' is missing from TOU data: {available_cities}"
            )
        city_tou = TOU_DATA[self.city]
        if self.tou_prices is None:
            self.tou_prices = city_tou["tou_prices"]
        if self.tou_periods is None:
            self.tou_periods = city_tou["tou_periods"]
        if self.tou_sell_prices is None:
            self.tou_sell_prices = city_tou["tou_sell_prices"]
        if self.city in TECH_SPECS:
            self.pv_cost_per_kw = TECH_SPECS[self.city]["pv_cost_per_kw"]
            self.ess_cost_per_kwh = TECH_SPECS[self.city]["ess_cost_per_kwh"]


class StationPVESSOptimizer:
    def __init__(self, config: EconomicConfig, site_info: Dict):
        self.config = config
        self.city = config.city
        self.site_info = site_info
        self.site_id = site_info["site_id"]
        self.pv_data: Optional[pd.DataFrame] = None
        self.charge_series: Optional[pd.Series] = None
        self.current_ssp = None
        self.current_period = None

    def set_pv_data(self, df: pd.DataFrame):
        self.pv_data = df.copy()

    def set_charge_data(self, series: pd.Series):
        self.charge_series = series.copy()

    def align_data(self):
        if self.pv_data is None or self.charge_series is None:
            raise ValueError("PV and charging data must be loaded before alignment")

        common_index = self.pv_data.index.intersection(self.charge_series.index)
        if len(common_index) == 0:
            raise ValueError(f"Site {self.site_id}: PV and charging data do not overlap")

        self.pv_data = self.pv_data.reindex(common_index)
        self.charge_series = self.charge_series.reindex(common_index)

        valid = self.pv_data.notna().all(axis=1) & self.charge_series.notna()
        self.pv_data = self.pv_data.loc[valid]
        self.charge_series = self.charge_series.loc[valid]

        hours = self.pv_data["hour"].values.astype(int)
        self._tou_buy_prices = np.array([self._get_tou_price(h) for h in hours])
        self._tou_sell_prices = np.array([self._get_tou_sell_price(h) for h in hours])
        self._tou_periods_arr = np.array([self._get_tou_period(h) for h in hours])


    def _get_tou_price(self, hour: int) -> float:
        for period, info in self.config.tou_periods.items():
            if hour in info["hours"]:
                return self.config.tou_prices[period]
        return self.config.tou_prices.get("flat", 0.15)

    def _get_tou_sell_price(self, hour: int) -> float:
        for period, info in self.config.tou_periods.items():
            if hour in info["hours"]:
                return self.config.tou_sell_prices[period]
        return self.config.tou_sell_prices.get("flat", 0.15)

    def _get_tou_period(self, hour: int) -> str:
        for period, info in self.config.tou_periods.items():
            if hour in info["hours"]:
                return str(period)
        return "flat"

    def simulate_with_capacities(
        self,
        pv_capacity_kw: float,
        ess_capacity_kwh: float,
    ) -> Dict[int, Dict]:
        cfg = self.config
        dt = 1.0

        years = sorted(set(self.pv_data["year"]))
        year_results = {y: {
            "pv_gen_kwh": 0.0,
            "battery_throughput_kwh": 0.0,
            "revenue_charge_usd": 0.0,
            "charging_margin_usd": 0.0,
            "carbon_credit_usd": 0.0,
            "host_fee_usd": 0.0,
            "charger_om_cost_usd": 0.0,
            "year_revenue": 0.0,
            "pv_value_usd": 0.0,
            "ess_degradation_cost_usd": 0.0,
        } for y in years}

        charger_num = int(self.site_info.get("charger_num", 0))
        avg_power = float(self.site_info.get("avg_power", 0))
        charger_capex = (
            charger_num
            * per_charger_cost(avg_power)
            * cfg.charger_capex_multiplier
        )
        charger_om = charger_capex * cfg.charger_om_fraction

        if ess_capacity_kwh > 0:
            degradation_cost_per_kwh = (
                cfg.ess_cost_per_kwh
                / (cfg.ess_cycle_life * cfg.ess_avg_dod)
            )
        else:
            degradation_cost_per_kwh = 0.0

        soc = 0.5 * ess_capacity_kwh

        pv_unit_arr = self.pv_data["pv_unit_power_kw"].values
        charge_arr = self.charge_series.values
        year_arr = self.pv_data["year"].values

        tou_buy_all = self._tou_buy_prices
        tou_sell_all = self._tou_sell_prices
        tou_periods_all = self._tou_periods_arr

        eta_c = cfg.ess_charge_eff
        eta_d = cfg.ess_discharge_eff

        for year_index, year in enumerate(years):
            if ess_capacity_kwh <= 0:
                effective_ess_kwh = 0.0
                soc_min = 0.0
                soc_max = 0.0
                p_max = 0.0
            else:
                effective_ess_kwh = ess_capacity_kwh
                soc_min = cfg.ess_soc_min * effective_ess_kwh
                soc_max = cfg.ess_soc_max * effective_ess_kwh
                p_max = cfg.ess_c_rate * effective_ess_kwh

            soc = max(soc_min, min(soc, soc_max))

            mask = year_arr == year
            y_pv_unit = pv_unit_arr[mask]
            y_charge = charge_arr[mask]
            y_tou_buy = tou_buy_all[mask]
            y_tou_sell = tou_sell_all[mask]
            y_tou_periods = tou_periods_all[mask]

            yr = year_results[year]
            pv_eff = max(0.0, 1.0 - cfg.pv_degradation_per_year * year_index)
            for pv_unit, load, price_buy, price_sell, tou_period in zip(
                y_pv_unit,
                y_charge,
                y_tou_buy,
                y_tou_sell,
                y_tou_periods,
            ):
                pv_unit = float(pv_unit)
                load = float(load)
                pv_power = pv_capacity_kw * pv_unit * pv_eff

                pv_to_load = min(pv_power, load)
                residual_load = load - pv_to_load
                surplus_pv = pv_power - pv_to_load

                pv_to_batt = 0.0
                pv_to_grid = 0.0
                batt_to_load = 0.0
                batt_to_grid = 0.0
                grid_to_load = 0.0
                grid_to_batt = 0.0
                chg_rem = p_max
                dis_rem = p_max

                if surplus_pv > 1e-6 and effective_ess_kwh > 0 and tou_period != "peak":
                    available_space = max(0.0, soc_max - soc)
                    max_charge_power = min(chg_rem, available_space / dt / eta_c)
                    pv_to_batt = min(surplus_pv, max_charge_power)
                    soc += pv_to_batt * dt * eta_c
                    soc = min(soc, soc_max)
                    chg_rem -= pv_to_batt
                    surplus_pv -= pv_to_batt

                if surplus_pv > 1e-6:
                    pv_to_grid = surplus_pv

                if residual_load > 1e-6 and effective_ess_kwh > 0 and tou_period == "peak":
                    available_energy = max(0.0, soc - soc_min)
                    max_discharge_power = min(dis_rem, available_energy / dt * eta_d)
                    batt_to_load = min(residual_load, max_discharge_power)
                    soc -= batt_to_load * dt / eta_d
                    soc = max(soc, soc_min)
                    dis_rem -= batt_to_load
                    residual_load -= batt_to_load

                if residual_load > 1e-6:
                    grid_to_load = residual_load

                if effective_ess_kwh > 0 and tou_period == "valley" and chg_rem > 1e-6:
                    available_space = max(0.0, soc_max - soc)
                    if available_space > 1e-6:
                        max_charge_power_grid = min(chg_rem, available_space / dt / eta_c)
                        if max_charge_power_grid > 1e-6:
                            grid_to_batt = max_charge_power_grid
                            soc += grid_to_batt * dt * eta_c
                            soc = min(soc, soc_max)
                            chg_rem -= grid_to_batt

                if effective_ess_kwh > 0 and tou_period == "peak" and dis_rem > 1e-6:
                    available_energy = max(0.0, soc - soc_min)
                    if available_energy > 1e-6:
                        max_discharge_power_grid = min(dis_rem, available_energy / dt * eta_d)
                        if max_discharge_power_grid > 1e-6:
                            batt_to_grid = max_discharge_power_grid
                            soc -= batt_to_grid * dt / eta_d
                            soc = max(soc, soc_min)
                            dis_rem -= batt_to_grid

                batt_through = batt_to_load + batt_to_grid

                yr["pv_gen_kwh"] += pv_power * dt
                yr["battery_throughput_kwh"] += batt_through * dt

                revenue_charge = load * dt * (
                    cfg.charge_multiplier * price_buy + cfg.charge_service_price
                )
                charging_margin = load * dt * (
                    (cfg.charge_multiplier - 1.0) * price_buy
                    + cfg.charge_service_price
                )
                cost_grid_buy = (grid_to_load + grid_to_batt) * dt * price_buy
                revenue_grid_sell = (pv_to_grid + batt_to_grid) * dt * price_sell

                yr["revenue_charge_usd"] += revenue_charge
                yr["charging_margin_usd"] += charging_margin
                yr["year_revenue"] += revenue_charge + revenue_grid_sell - cost_grid_buy
                yr["pv_value_usd"] += (pv_to_load * price_buy + pv_to_grid * price_sell) * dt

            degradation_cost = yr["battery_throughput_kwh"] * degradation_cost_per_kwh
            yr["ess_degradation_cost_usd"] = degradation_cost

            om_cost = (pv_capacity_kw * cfg.om_cost_pv_per_kw_year +
                       ess_capacity_kwh * cfg.om_cost_ess_per_kwh_year)
            carbon_credit = yr["pv_gen_kwh"] * cfg.carbon_credit_per_kwh_pv
            host_fee = yr["charging_margin_usd"] * cfg.host_fee_rate
            yr["carbon_credit_usd"] = carbon_credit
            yr["host_fee_usd"] = host_fee
            yr["charger_om_cost_usd"] = charger_om
            yr["year_revenue"] = (
                yr["year_revenue"]
                + carbon_credit
                - host_fee
                - om_cost
                - charger_om
                - degradation_cost
            )

        return year_results

    def compute_npv(
        self,
        pv_capacity_kw: float,
        ess_capacity_kwh: float,
        year_results: Optional[Dict[int, Dict]] = None,
    ) -> float:
        cfg = self.config
        if year_results is None:
            year_results = self.simulate_with_capacities(pv_capacity_kw, ess_capacity_kwh)
        years_sorted = sorted(year_results.keys())

        lifetime = cfg.project_lifetime or len(years_sorted)

        capex_pv = pv_capacity_kw * cfg.pv_cost_per_kw
        capex_ess = ess_capacity_kwh * cfg.ess_cost_per_kwh
        charger_num = int(self.site_info.get("charger_num", 0))
        avg_power = float(self.site_info.get("avg_power", 0))
        capex_charger = (
            charger_num
            * per_charger_cost(avg_power)
            * cfg.charger_capex_multiplier
        )
        capex_total = capex_pv + capex_ess + capex_charger

        npv = -capex_total
        depreciation_annual = capex_total / cfg.depreciation_years

        for i, y in enumerate(years_sorted, start=1):
            if i > lifetime:
                break
            ebitda = year_results[y]["year_revenue"]
            taxable = ebitda - depreciation_annual
            tax = cfg.corporate_tax_rate * taxable if taxable > 0.0 else 0.0
            net_cf = ebitda - tax
            npv += net_cf / ((1 + cfg.discount_rate) ** i)

        # Salvage is added after tax (the simplified R1 tax model does not tax it).
        salvage = capex_total * cfg.salvage_rate
        npv += salvage / ((1 + cfg.discount_rate) ** lifetime)

        return npv

    def optimize(self) -> Tuple[float, float]:
        cfg = self.config
        max_pv = max(cfg.max_pv_capacity_kw, 0.0)
        max_ess = max(cfg.max_ess_capacity_kwh, 0.0)
        max_dur = max(cfg.max_storage_duration_h, 0.0)

        def objective(x):
            pv_kw, dur_h = x
            ess_kwh = min(pv_kw * dur_h, max_ess)
            return -self.compute_npv(pv_kw, ess_kwh)

        bounds = [(0.0, max_pv), (0.0, max_dur)]
        x0 = [max_pv * 0.3, max_dur * 0.3]

        result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 50})

        opt_pv_kw = max(0.0, result.x[0])
        opt_ess_kwh = min(max(0.0, opt_pv_kw * result.x[1]), max_ess)
        return opt_pv_kw, opt_ess_kwh

    def get_summary(self, pv_kw: float, ess_kwh: float) -> Dict:
        cfg = self.config
        year_results = self.simulate_with_capacities(pv_kw, ess_kwh)
        years = sorted(year_results.keys())

        avg_charge_rev = np.mean([year_results[y]["revenue_charge_usd"] for y in years])
        avg_pv_gen = np.mean([year_results[y]["pv_gen_kwh"] for y in years])
        avg_pv_val = np.mean([year_results[y]["pv_value_usd"] for y in years])
        avg_ess_degr = np.mean([year_results[y]["ess_degradation_cost_usd"] for y in years])
        avg_host_fee = np.mean([year_results[y]["host_fee_usd"] for y in years])
        avg_carbon_credit = np.mean([year_results[y]["carbon_credit_usd"] for y in years])
        avg_charger_om = np.mean([year_results[y]["charger_om_cost_usd"] for y in years])

        charger_num = int(self.site_info.get("charger_num", 0))
        avg_power = float(self.site_info.get("avg_power", 0))
        capex_pv = pv_kw * cfg.pv_cost_per_kw
        capex_ess = ess_kwh * cfg.ess_cost_per_kwh
        capex_charger = (
            charger_num
            * per_charger_cost(avg_power)
            * cfg.charger_capex_multiplier
        )
        capex_total = capex_pv + capex_ess + capex_charger

        npv = self.compute_npv(pv_kw, ess_kwh, year_results)

        grid_results = self.simulate_with_capacities(0.0, 0.0)
        grid_npv = self.compute_npv(0.0, 0.0, grid_results)

        def _after_tax_cf(results: Dict[int, Dict], capex: float):
            dep = capex / cfg.depreciation_years
            cfs = []
            taxes = []
            for y in years:
                ebitda = results[y]["year_revenue"]
                taxable = ebitda - dep
                tax = cfg.corporate_tax_rate * taxable if taxable > 0.0 else 0.0
                taxes.append(tax)
                cfs.append(ebitda - tax)
            return float(np.mean(cfs)), float(np.mean(taxes))

        avg_cf, avg_tax = _after_tax_cf(year_results, capex_total)
        grid_avg_cf, _ = _after_tax_cf(grid_results, capex_charger)
        inc_npv = npv - grid_npv
        inc_capex = capex_pv + capex_ess
        inc_cf = avg_cf - grid_avg_cf
        inc_payback = (inc_capex / inc_cf) if inc_cf > 1e-6 else float("inf")

        payback = (capex_total / avg_cf) if avg_cf > 1e-6 else float("inf")

        return {
            "city": self.city,
            "site_id": self.site_id,
            "ssp": self.current_ssp,
            "period": self.current_period,
            "pv_capacity_kw": pv_kw,
            "ess_capacity_kwh": ess_kwh,
            "max_pv_kw": cfg.max_pv_capacity_kw,
            "max_ess_kwh": cfg.max_ess_capacity_kwh,
            "charger_num": charger_num,
            "avg_power_kw": avg_power,
            "per_charger_cost_usd": per_charger_cost(avg_power),
            "capex_pv_usd": capex_pv,
            "capex_ess_usd": capex_ess,
            "capex_charger_usd": capex_charger,
            "capex_total_usd": capex_total,
            "avg_annual_cf_usd": avg_cf,
            "avg_charge_revenue_usd": avg_charge_rev,
            "avg_pv_gen_kwh": avg_pv_gen,
            "avg_pv_value_usd": avg_pv_val,
            "avg_ess_degradation_cost_usd": avg_ess_degr,
            "avg_host_fee_usd": avg_host_fee,
            "avg_carbon_credit_usd": avg_carbon_credit,
            "avg_charger_om_usd": avg_charger_om,
            "avg_tax_usd": avg_tax,
            "npv_usd": npv,
            "payback_years": payback,
            "grid_only_npv_usd": grid_npv,
            "incremental_npv_usd": inc_npv,
            "incremental_payback_years": inc_payback,
        }


def load_pv_data(file_path: str, city: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    offset = TZ_OFFSET.get(city, 0)
    df["time"] = (
        pd.to_datetime(df["time"], utc=True) + pd.Timedelta(hours=offset)
    ).dt.tz_localize(None)

    df = df.drop_duplicates(subset=["time"], keep="first")
    df = df.set_index("time").sort_index()

    df["ac_power_kw"] = df["ac_power_w"] / 1000.0
    rated_kw = 0.375

    df["pv_unit_power_kw"] = df["ac_power_kw"] / rated_kw
    df["year"] = df.index.year
    df["hour"] = df.index.hour

    return df[["pv_unit_power_kw", "year", "hour"]]


def load_charge_data_full(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["time"] = pd.to_datetime(df["time"])

    df = df.drop_duplicates(subset=["time"], keep="first")
    df = df.set_index("time").sort_index()

    drop_cols = [c for c in ["total_power", "time"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df


def scan_pv_files(city: str) -> Dict[Tuple[str, str], str]:
    base_dir = rf"D:\data\{city}\PV"
    files = {}

    if not os.path.exists(base_dir):
        return files

    for f in glob.glob(os.path.join(base_dir, f"PV_*_{city}.csv")):
        fname = os.path.basename(f)
        parts = fname.replace(f"_{city}.csv", "").split("_")
        if "ERA5" in fname:
            ssp, period = "ERA5", parts[-1]
        else:
            ssp, period = parts[1].upper(), parts[2]
        files[(ssp, period)] = f

    return files


def scan_charge_files(city: str) -> Dict[Tuple[str, str], str]:
    base_dir = rf"D:\power_station\{city}\output"
    files = {}

    if not os.path.exists(base_dir):
        return files

    for f in glob.glob(os.path.join(base_dir, "*.csv.gz")):
        fname = os.path.basename(f)
        if "historical" in fname:
            parts = fname.replace(".csv.gz", "").split("_")
            ssp, period = "ERA5", parts[-1]
        else:
            parts = fname.replace(".csv.gz", "").split("_")
            ssp, period = parts[0].upper(), parts[2]
        files[(ssp, period)] = f

    return files


def load_sites(city: str) -> pd.DataFrame:
    path = rf"D:\power_station\{city}\output\sites.xlsx"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Site file not found: {path}")
    return pd.read_excel(path)


def run_station_level_optimization(
    cities: List[str] = None,
    output_file: str = "station_level_results.csv",
) -> pd.DataFrame:
    if cities is None:
        cities = ["AMS", "JHB", "LOA", "MEL", "SPO", "SZH"]

    all_results = []
    intermediate_file = "station_level_results_partial.csv"

    for city in cities:
        pv_files = scan_pv_files(city)
        charge_files = scan_charge_files(city)

        all_scenarios = set(pv_files.keys()) & set(charge_files.keys())
        if not all_scenarios:
            continue

        sites_df = load_sites(city)

        ordered_scenarios = sorted(
            all_scenarios,
            key=lambda s: (0 if s[0] == "ERA5" else 1, s[0], s[1]),
        )
        hist_caps = {}

        for ssp, period in ordered_scenarios:
            try:
                pv_df = load_pv_data(pv_files[(ssp, period)], city)
            except Exception:
                continue

            try:
                charge_df = load_charge_data_full(charge_files[(ssp, period)])
            except Exception:
                continue

            for _, row in sites_df.iterrows():
                site_id = str(int(row["site_id"]))
                site_info = {
                    "site_id": site_id,
                    "charger_num": float(row["charger_num"]),
                    "avg_power": float(row["avg_power"]),
                }

                if site_id not in charge_df.columns or site_info["avg_power"] <= 0:
                    continue
                if charge_df[site_id].sum() <= 0:
                    continue

                try:
                    max_pv = max(float(row["max_pv_capacity"]), 0.0)
                    max_ess = max_pv * 5

                    config = EconomicConfig(
                        city=city,
                        max_pv_capacity_kw=max_pv,
                        max_ess_capacity_kwh=max_ess,
                    )

                    optimizer = StationPVESSOptimizer(config, site_info)
                    optimizer.current_ssp = ssp
                    optimizer.current_period = period
                    optimizer.set_pv_data(pv_df)
                    optimizer.set_charge_data(charge_df[site_id])
                    optimizer.align_data()

                    if ssp == "ERA5":
                        opt_pv, opt_ess = optimizer.optimize()
                        hist_caps[site_id] = (opt_pv, opt_ess)
                    elif site_id in hist_caps:
                        opt_pv, opt_ess = hist_caps[site_id]
                    else:
                        opt_pv, opt_ess = optimizer.optimize()
                    all_results.append(optimizer.get_summary(opt_pv, opt_ess))
                except Exception:
                    continue

            if len(all_results) > 0:
                pd.DataFrame(all_results).to_csv(intermediate_file, index=False)

    results_df = pd.DataFrame(all_results)

    if len(results_df) > 0:
        results_df["npv_10k_usd"] = results_df["npv_usd"] / 1e4
        results_df["capex_total_10k_usd"] = results_df["capex_total_usd"] / 1e4
        results_df["avg_annual_cf_10k_usd"] = results_df["avg_annual_cf_usd"] / 1e4

        results_df.to_csv(output_file, index=False)

    return results_df

if __name__ == "__main__":
    CITIES = ["AMS", "JHB", "LOA", "MEL", "SPO", "SZH"]
    run_station_level_optimization(CITIES, "station_level_results.csv")
