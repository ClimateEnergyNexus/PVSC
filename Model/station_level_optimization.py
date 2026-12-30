from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

CITIES: Tuple[str, ...] = ("AMS", "JHB", "LOA", "MEL", "SPO", "SZH")

TZ_OFFSET: Dict[str, int] = {
    "AMS": 1,
    "JHB": 2,
    "LOA": -8,
    "MEL": 10,
    "SPO": -3,
    "SZH": 8,
}

DEFAULT_TECH_SPECS: Dict[str, Dict[str, float]] = {
    "AMS": {"pv_cost_per_kw": 990.0, "ess_cost_per_kwh": 177.0},
    "JHB": {"pv_cost_per_kw": 800.0, "ess_cost_per_kwh": 125.0},
    "LOA": {"pv_cost_per_kw": 1120.0, "ess_cost_per_kwh": 219.0},
    "MEL": {"pv_cost_per_kw": 720.0, "ess_cost_per_kwh": 160.0},
    "SPO": {"pv_cost_per_kw": 680.0, "ess_cost_per_kwh": 125.0},
    "SZH": {"pv_cost_per_kw": 550.0, "ess_cost_per_kwh": 73.0},
}

DEFAULT_CHARGER_COST_ANCHORS: Tuple[Tuple[float, float], ...] = (
    (1.5, 813.0),
    (7.0, 1182.0),
    (20.0, 3127.0),
    (50.0, 28401.0),
    (150.0, 75000.0),
    (350.0, 140000.0),
)

DEFAULT_TOU_SCHEDULES: Dict[str, Dict] = {
    "AMS": {
        "flat_price": 0.203,
        "peak_price": 0.264,
        "valley_price": 0.142,
        "valley_hours": tuple(range(10, 15)),
        "peak_hours": tuple(range(19, 24)),
    },
    "JHB": {
        "flat_price": 0.135,
        "peak_price": 0.175,
        "valley_price": 0.095,
        "valley_hours": (0, 1, 2, 3, 4, 5, 6, 22, 23),
        "peak_hours": (7, 8, 9, 10, 18, 19),
    },
    "LOA": {
        "flat_price": 0.270,
        "peak_price": 0.351,
        "valley_price": 0.189,
        "valley_hours": tuple(range(0, 11)) + tuple(range(20, 24)),
        "peak_hours": tuple(range(13, 18)),
    },
    "MEL": {
        "flat_price": 0.290,
        "peak_price": 0.377,
        "valley_price": 0.203,
        "valley_hours": (0, 1, 2, 3, 4, 5, 6, 22, 23),
        "peak_hours": (7, 8, 17, 18, 19),
    },
    "SPO": {
        "flat_price": 0.123,
        "peak_price": 0.160,
        "valley_price": 0.086,
        "valley_hours": tuple(range(0, 15)) + (22, 23),
        "peak_hours": (17, 18, 19, 20),
    },
    "SZH": {
        "flat_price": 0.150,
        "peak_price": 0.195,
        "valley_price": 0.105,
        "valley_hours": tuple(range(0, 9)),
        "peak_hours": (10, 11, 12, 14, 15, 16, 17, 18, 19),
    },
}

MULTISTART_GRID: Tuple[Tuple[float, float], ...] = (
    (0.00, 0.00),
    (0.30, 0.00),
    (0.70, 0.00),
    (1.00, 0.00),
    (0.50, 0.25),
    (1.00, 0.25),
    (0.50, 0.50),
    (1.00, 0.50),
    (1.00, 0.80),
    (1.00, 1.00),
)

DAYS_PER_MONTH: Tuple[int, ...] = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
DOY_8760: np.ndarray = np.repeat(np.arange(1, 366, dtype=np.int32), 24)


def make_tou_hours(city: str, standard_hours: np.ndarray) -> np.ndarray:
    h_std = np.asarray(standard_hours, dtype=np.int32)
    n_years = int(np.ceil(len(h_std) / 8760.0))
    doy = np.tile(DOY_8760, n_years)[: len(h_std)]

    if city == "AMS":
        is_dst = (doy >= 85) & (doy <= 302)
    elif city == "LOA":
        is_dst = (doy >= 71) & (doy <= 309)
    elif city == "MEL":
        is_dst = (doy >= 274) | (doy <= 92)
    else:
        return h_std.copy()

    return np.where(is_dst, (h_std + 1) % 24, h_std).astype(np.int32)


def build_charger_cost_func(
    excel_path: Optional[Path] = None,
) -> Callable[[float], float]:
    if excel_path is not None and Path(excel_path).exists():
        df = pd.read_excel(excel_path)
        power_kw = df.iloc[:, 1].values.astype(float)
        cost_usd = df.iloc[:, 2].values.astype(float)
    else:
        power_kw = np.array([p for p, _ in DEFAULT_CHARGER_COST_ANCHORS], dtype=float)
        cost_usd = np.array([c for _, c in DEFAULT_CHARGER_COST_ANCHORS], dtype=float)

    slope = (cost_usd[-1] - cost_usd[-2]) / (power_kw[-1] - power_kw[-2])

    def per_stall_cost(avg_power_kw: float) -> float:
        p = float(avg_power_kw)
        if p > power_kw[-1]:
            return float(cost_usd[-1] + slope * (p - power_kw[-1]))
        return float(np.interp(p, power_kw, cost_usd))

    return per_stall_cost


def load_tou_schedule(
    city: str,
    tou_excel: Optional[Path] = None,
    spread: float = 0.30,
    peak_scale: float = 1.0,
    feedin_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pb = np.zeros(24, dtype=float)
    pt = np.zeros(24, dtype=np.int32)

    if tou_excel is not None and Path(tou_excel).exists():
        df = pd.read_excel(tou_excel)
        g = df[df["city"] == city].copy()
        hours = pd.to_datetime(g["time"], format="%H:%M:%S").dt.hour.values
        base = float(g[g["Type"] == "flat"]["tou_prices"].iloc[0])
        for hh, ptype, price in zip(hours, g["Type"], g["tou_prices"]):
            code = {"peak": 1, "valley": 2}.get(str(ptype).lower(), 0)
            pt[int(hh)] = code
            if abs(spread - 0.30) > 1e-9:
                mult = 1.0 + spread * (1.0 if code == 1 else (-1.0 if code == 2 else 0.0))
                pb[int(hh)] = base * mult
            else:
                pb[int(hh)] = float(price) * (peak_scale if code == 1 else 1.0)
    else:
        spec = DEFAULT_TOU_SCHEDULES[city]
        base = float(spec["flat_price"])
        use_custom_spread = abs(spread - 0.30) > 1e-9
        peak_p = base * (1.0 + spread) if use_custom_spread else float(spec["peak_price"])
        valley_p = base * (1.0 - spread) if use_custom_spread else float(spec["valley_price"])
        for hh in range(24):
            if hh in spec["peak_hours"]:
                pt[hh] = 1
                pb[hh] = peak_p * peak_scale
            elif hh in spec["valley_hours"]:
                pt[hh] = 2
                pb[hh] = valley_p
            else:
                pt[hh] = 0
                pb[hh] = base

    ps = np.full(24, base * feedin_scale, dtype=float)
    return pb, ps, pt


def shapley_decompose(
    v_hh: float,
    v_fh: float,
    v_hf: float,
    v_ff: float,
) -> Dict[str, float]:
    if abs(v_hh) < 1e-12:
        return {"load_pct": np.nan, "pv_pct": np.nan, "total_pct": np.nan, "interaction_pct": np.nan}

    load_pct = 0.5 * ((v_fh - v_hh) + (v_ff - v_hf)) / v_hh * 100.0
    pv_pct = 0.5 * ((v_hf - v_hh) + (v_ff - v_fh)) / v_hh * 100.0
    total_pct = (v_ff - v_hh) / v_hh * 100.0
    interaction_pct = ((v_ff - v_fh) - (v_hf - v_hh)) / v_hh * 100.0
    return {
        "load_pct": float(load_pct),
        "pv_pct": float(pv_pct),
        "total_pct": float(total_pct),
        "interaction_pct": float(interaction_pct),
    }


@dataclass
class EconomicConfig:
    city: str = "SZH"
    discount_rate: float = 0.07
    project_lifetime: int = 15
    depreciation_years: int = 15
    charge_multiplier: float = 1.20
    charge_service_price: float = 0.04
    carbon_credit_per_kwh_pv: float = 0.007
    host_fee_rate: float = 0.25
    corporate_tax_rate: float = 0.25
    salvage_rate: float = 0.10
    pv_degradation_per_year: float = 0.005
    charger_om_fraction: float = 0.02

    pv_cost_per_kw: Optional[float] = None
    ess_cost_per_kwh: Optional[float] = None
    om_cost_pv_per_kw_year: float = 10.0
    om_cost_ess_per_kwh_year: float = 4.0

    ess_charge_eff: float = 0.90
    ess_discharge_eff: float = 0.90
    ess_soc_min: float = 0.10
    ess_soc_max: float = 0.90
    ess_c_rate: float = 0.50
    ess_eol_retention: float = 0.80
    ess_cycle_life: int = 6000
    ess_nominal_dod: float = 0.80
    max_storage_duration_h: float = 5.0

    max_pv_capacity_kw: float = 100.0
    tou_spread: float = 0.30
    peak_price_scale: float = 1.0
    feedin_scale: float = 1.0
    tou_excel: Optional[Path] = None
    charger_cost_excel: Optional[Path] = None

    tou_buy_24: np.ndarray = field(init=False)
    tou_sell_24: np.ndarray = field(init=False)
    tou_period_24: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.city not in DEFAULT_TECH_SPECS:
            raise ValueError(f"Unsupported city '{self.city}'. Expected one of {CITIES}.")
        specs = DEFAULT_TECH_SPECS[self.city]
        if self.pv_cost_per_kw is None:
            self.pv_cost_per_kw = specs["pv_cost_per_kw"]
        if self.ess_cost_per_kwh is None:
            self.ess_cost_per_kwh = specs["ess_cost_per_kwh"]
        self.tou_buy_24, self.tou_sell_24, self.tou_period_24 = load_tou_schedule(
            self.city,
            tou_excel=self.tou_excel,
            spread=self.tou_spread,
            peak_scale=self.peak_price_scale,
            feedin_scale=self.feedin_scale,
        )


class StationPVESSOptimizer:

    def __init__(
        self,
        config: EconomicConfig,
        site_info: Dict[str, float],
        per_stall_cost_fn: Optional[Callable[[float], float]] = None,
    ) -> None:
        self.config = config
        self.city = config.city
        self.site_info = site_info
        self.site_id = str(site_info["site_id"])
        self.per_stall_cost = per_stall_cost_fn or build_charger_cost_func(config.charger_cost_excel)

        self.pv_cf: Optional[np.ndarray] = None
        self.load_kw: Optional[np.ndarray] = None
        self.tou_hours: Optional[np.ndarray] = None
        self.carbon_factors: Optional[np.ndarray] = None

    def set_inputs(
        self,
        pv_cf: np.ndarray,
        load_kw: np.ndarray,
        standard_hours: np.ndarray,
        carbon_factors_kg_per_kwh: Optional[np.ndarray] = None,
        apply_dst: bool = True,
    ) -> None:
        pv_arr = np.asarray(pv_cf, dtype=np.float64)
        ld_arr = np.asarray(load_kw, dtype=np.float64)
        hr_arr = np.asarray(standard_hours, dtype=np.int32)
        if not (len(pv_arr) == len(ld_arr) == len(hr_arr)):
            raise ValueError("PV, load, and hour arrays must have identical length.")

        self.pv_cf = pv_arr
        self.load_kw = ld_arr
        self.tou_hours = make_tou_hours(self.city, hr_arr) if apply_dst else hr_arr.copy()

        n_years = self.config.project_lifetime
        if carbon_factors_kg_per_kwh is None:
            self.carbon_factors = np.zeros(n_years, dtype=np.float64)
        else:
            cf = np.asarray(carbon_factors_kg_per_kwh, dtype=np.float64)
            if len(cf) < n_years:
                raise ValueError(f"Expected at least {n_years} annual carbon emission factors.")
            self.carbon_factors = cf[:n_years]

    def _charger_capex(self) -> float:
        stalls = float(self.site_info.get("charger_num", 0.0))
        avg_power = float(self.site_info.get("avg_power", 0.0))
        return stalls * self.per_stall_cost(avg_power)

    def simulate(
        self,
        pv_capacity_kw: float,
        ess_capacity_kwh: float,
    ) -> Dict[str, float]:
        if self.pv_cf is None or self.load_kw is None or self.tou_hours is None:
            raise RuntimeError("Call set_inputs() before simulate().")

        cfg = self.config
        pv_kw = max(0.0, float(pv_capacity_kw))
        es_kwh = max(0.0, float(ess_capacity_kwh))

        c_chg = self._charger_capex()
        capex = pv_kw * cfg.pv_cost_per_kw + es_kwh * cfg.ess_cost_per_kwh + c_chg
        dep = capex / cfg.depreciation_years
        fixed_om = (
            pv_kw * cfg.om_cost_pv_per_kw_year
            + es_kwh * cfg.om_cost_ess_per_kwh_year
            + c_chg * cfg.charger_om_fraction
        )

        fade_rate = (
            (1.0 - cfg.ess_eol_retention)
            / (cfg.ess_cycle_life * cfg.ess_nominal_dod * es_kwh)
            if es_kwh > 0.0
            else 0.0
        )

        pb24 = cfg.tou_buy_24
        ps24 = cfg.tou_sell_24
        pt24 = cfg.tou_period_24
        eta_c = cfg.ess_charge_eff
        eta_d = cfg.ess_discharge_eff
        c_mult = cfg.charge_multiplier
        p_serv = cfg.charge_service_price
        k_cred = cfg.carbon_credit_per_kwh_pv

        soc = 0.50 * es_kwh
        cum_throughput = 0.0
        npv = -capex
        total_after_tax_cf = 0.0
        total_load = 0.0
        total_direct_pv = 0.0
        total_pv_gen = 0.0
        total_cr_kg = 0.0

        pv_arr = self.pv_cf
        ld_arr = self.load_kw
        hr_arr = self.tou_hours
        cf_arr = self.carbon_factors

        if es_kwh <= 0.0:
            n_years = cfg.project_lifetime
            n_hrs = n_years * 8760
            ld_mat = ld_arr[:n_hrs].reshape(n_years, 8760)
            pv_deg = np.maximum(0.0, 1.0 - cfg.pv_degradation_per_year * np.arange(n_years, dtype=np.float64))
            pp_mat = pv_kw * pv_arr[:n_hrs].reshape(n_years, 8760) * pv_deg[:, None]
            p_buy_mat = pb24[hr_arr[:n_hrs]].reshape(n_years, 8760)
            p_sell_mat = ps24[hr_arr[:n_hrs]].reshape(n_years, 8760)

            direct_mat = np.minimum(pp_mat, ld_mat)
            res_mat = ld_mat - direct_mat
            sur_mat = pp_mat - direct_mat
            pv_to_grid_mat = np.where(sur_mat > 1e-9, sur_mat, 0.0)

            cf_energy_y = np.sum(
                ld_mat * (c_mult * p_buy_mat + p_serv)
                + pv_to_grid_mat * p_sell_mat
                + pp_mat * k_cred
                - res_mat * p_buy_mat,
                axis=1,
            )
            margin_y = np.sum(ld_mat * ((c_mult - 1.0) * p_buy_mat + p_serv), axis=1)
            host_fee_y = cfg.host_fee_rate * np.maximum(0.0, margin_y)
            ebitda_y = cf_energy_y - host_fee_y - fixed_om
            tax_y = cfg.corporate_tax_rate * np.maximum(0.0, ebitda_y - dep)
            net_cf_y = ebitda_y - tax_y

            disc = (1.0 + cfg.discount_rate) ** np.arange(1, n_years + 1, dtype=np.float64)
            npv = -capex + float(np.sum(net_cf_y / disc))
            npv += (capex * cfg.salvage_rate) / ((1.0 + cfg.discount_rate) ** n_years)

            total_after_tax_cf = float(np.sum(net_cf_y))
            total_load = float(np.sum(ld_mat))
            total_direct_pv = float(np.sum(direct_mat))
            yr_pv_gen_y = np.sum(pp_mat, axis=1)
            total_pv_gen = float(np.sum(yr_pv_gen_y))
            total_cr_kg = float(np.sum(yr_pv_gen_y * cf_arr))

            mean_annual_cf = total_after_tax_cf / n_years
            payback_yr = capex / mean_annual_cf if mean_annual_cf > 1e-6 else float("inf")
            ssr_pct = (total_direct_pv / total_load * 100.0) if total_load > 0.0 else 0.0
            return {
                "pv_capacity_kw": pv_kw,
                "ess_capacity_kwh": 0.0,
                "capex_total_usd": capex,
                "capex_pv_usd": pv_kw * cfg.pv_cost_per_kw,
                "capex_ess_usd": 0.0,
                "capex_charger_usd": c_chg,
                "npv_usd": npv,
                "mean_annual_cf_usd": mean_annual_cf,
                "payback_years": payback_yr,
                "ssr_pct": ssr_pct,
                "cr_tonnes": total_cr_kg / 1000.0,
                "total_pv_gen_kwh": total_pv_gen,
                "mean_annual_throughput_kwh": 0.0,
                "final_soh": 1.0,
            }

        for y in range(cfg.project_lifetime):
            pv_eff = max(0.0, 1.0 - cfg.pv_degradation_per_year * y)
            soh = max(0.0, 1.0 - cum_throughput * fade_rate)
            batt_active = (es_kwh > 0.0) and (soh > 0.0)
            if batt_active:
                e_eff = es_kwh * soh
                smin = cfg.ess_soc_min * e_eff
                smax = cfg.ess_soc_max * e_eff
                pmax = cfg.ess_c_rate * e_eff
            else:
                smin = smax = pmax = 0.0

            soc = min(max(soc, smin), smax)

            cf_energy = 0.0
            charging_margin = 0.0
            yr_throughput = 0.0
            yr_pv_gen = 0.0
            base_idx = y * 8760

            for h in range(8760):
                idx = base_idx + h
                ld = ld_arr[idx]
                pp = pv_kw * pv_arr[idx] * pv_eff
                hh = hr_arr[idx]
                p_buy = pb24[hh]
                p_sell = ps24[hh]
                tp = pt24[hh]

                direct = pp if pp < ld else ld
                res = ld - direct
                sur = pp - direct

                batt_to_load = 0.0
                batt_to_grid = 0.0
                grid_to_batt = 0.0
                chg_rem = pmax
                dis_rem = pmax

                if batt_active:
                    if sur > 1e-9 and tp != 1:
                        headroom = smax - soc
                        if headroom > 1e-9:
                            max_chg = min(headroom / eta_c, chg_rem)
                            q = sur if sur < max_chg else max_chg
                            soc = min(soc + q * eta_c, smax)
                            chg_rem -= q
                            sur -= q

                    if tp == 1:
                        avail = soc - smin
                        if res > 1e-9 and avail > 1e-9:
                            max_dis = min(avail * eta_d, dis_rem)
                            batt_to_load = res if res < max_dis else max_dis
                            soc = max(soc - batt_to_load / eta_d, smin)
                            dis_rem -= batt_to_load
                            res -= batt_to_load
                        avail = soc - smin
                        if avail > 1e-9 and dis_rem > 1e-9:
                            batt_to_grid = min(avail * eta_d, dis_rem)
                            soc = max(soc - batt_to_grid / eta_d, smin)

                    if tp == 2 and chg_rem > 1e-9:
                        headroom = smax - soc
                        if headroom > 1e-9:
                            grid_to_batt = min(headroom / eta_c, chg_rem)
                            soc = min(soc + grid_to_batt * eta_c, smax)

                pv_to_grid = sur if sur > 1e-9 else 0.0
                yr_throughput += batt_to_load + batt_to_grid
                yr_pv_gen += pp
                total_load += ld
                total_direct_pv += direct

                r_user = ld * (c_mult * p_buy + p_serv)
                r_sell = (pv_to_grid + batt_to_grid) * p_sell
                c_buy = (res + grid_to_batt) * p_buy
                cf_energy += r_user + r_sell + pp * k_cred - c_buy
                charging_margin += ld * ((c_mult - 1.0) * p_buy + p_serv)

            cum_throughput += yr_throughput
            total_pv_gen += yr_pv_gen
            total_cr_kg += yr_pv_gen * cf_arr[y]

            host_fee = cfg.host_fee_rate * max(0.0, charging_margin)
            ebitda = cf_energy - host_fee - fixed_om
            taxable = ebitda - dep
            tax = cfg.corporate_tax_rate * taxable if taxable > 0.0 else 0.0
            net_cf = ebitda - tax

            npv += net_cf / ((1.0 + cfg.discount_rate) ** (y + 1))
            total_after_tax_cf += net_cf

        npv += (capex * cfg.salvage_rate) / ((1.0 + cfg.discount_rate) ** cfg.project_lifetime)

        mean_annual_cf = total_after_tax_cf / cfg.project_lifetime
        payback_yr = capex / mean_annual_cf if mean_annual_cf > 1e-6 else float("inf")
        ssr_pct = (total_direct_pv / total_load * 100.0) if total_load > 0.0 else 0.0

        return {
            "pv_capacity_kw": pv_kw,
            "ess_capacity_kwh": es_kwh,
            "capex_total_usd": capex,
            "capex_pv_usd": pv_kw * cfg.pv_cost_per_kw,
            "capex_ess_usd": es_kwh * cfg.ess_cost_per_kwh,
            "capex_charger_usd": c_chg,
            "npv_usd": npv,
            "mean_annual_cf_usd": mean_annual_cf,
            "payback_years": payback_yr,
            "ssr_pct": ssr_pct,
            "cr_tonnes": total_cr_kg / 1000.0,
            "total_pv_gen_kwh": total_pv_gen,
            "mean_annual_throughput_kwh": cum_throughput / cfg.project_lifetime,
            "final_soh": max(0.0, 1.0 - cum_throughput * fade_rate),
        }

    def optimize(
        self,
        starts: Sequence[Tuple[float, float]] = MULTISTART_GRID,
        allow_storage: bool = True,
        maxiter: int = 80,
    ) -> Tuple[float, float, Dict[str, float]]:
        cfg = self.config
        max_pv = max(0.0, float(cfg.max_pv_capacity_kw))
        max_dur = max(0.0, float(cfg.max_storage_duration_h)) if allow_storage else 0.0

        best_res = self.simulate(0.0, 0.0)
        best_pv, best_es = 0.0, 0.0

        if max_pv <= 1e-9:
            return best_pv, best_es, best_res

        if not allow_storage or max_dur <= 1e-9:
            def obj_pv(x: np.ndarray) -> float:
                return -self.simulate(float(x[0]), 0.0)["npv_usd"]

            for pv_frac in (0.0, 0.25, 0.50, 0.75, 1.0):
                res = minimize(
                    obj_pv,
                    x0=np.array([max_pv * pv_frac]),
                    method="L-BFGS-B",
                    bounds=[(0.0, max_pv)],
                    options={"maxiter": maxiter},
                )
                cand_pv = float(np.clip(res.x[0], 0.0, max_pv))
                sim = self.simulate(cand_pv, 0.0)
                if sim["npv_usd"] > best_res["npv_usd"]:
                    best_pv, best_es, best_res = cand_pv, 0.0, sim
            return best_pv, best_es, best_res

        def obj_joint(x: np.ndarray) -> float:
            pv_kw = float(x[0])
            dur_h = float(x[1])
            return -self.simulate(pv_kw, pv_kw * dur_h)["npv_usd"]

        bounds = [(0.0, max_pv), (0.0, max_dur)]
        for pv_frac, dur_frac in starts:
            x0 = np.array([max_pv * pv_frac, max_dur * dur_frac], dtype=float)
            res = minimize(
                obj_joint,
                x0=x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": maxiter},
            )
            cand_pv = float(np.clip(res.x[0], 0.0, max_pv))
            cand_es = float(np.clip(cand_pv * res.x[1], 0.0, max_dur * cand_pv))
            sim = self.simulate(cand_pv, cand_es)
            if sim["npv_usd"] > best_res["npv_usd"]:
                best_pv, best_es, best_res = cand_pv, cand_es, sim

        return best_pv, best_es, best_res

    def evaluate_configurations(self) -> Dict[str, float]:
        res_g = self.simulate(0.0, 0.0)
        pv_p, _, res_p = self.optimize(allow_storage=False)
        pv_s, es_s, res_s = self.optimize(allow_storage=True)

        inc_npv = res_s["npv_usd"] - res_g["npv_usd"]
        inc_capex = res_s["capex_pv_usd"] + res_s["capex_ess_usd"]
        inc_cf = res_s["mean_annual_cf_usd"] - res_g["mean_annual_cf_usd"]
        inc_payback = inc_capex / inc_cf if inc_cf > 1e-6 else float("inf")
        stalls = max(float(self.site_info.get("charger_num", 1.0)), 1.0)

        return {
            "city": self.city,
            "site_id": self.site_id,
            "stalls": stalls,
            "pv_only_kw": pv_p,
            "pv_opt_kw": pv_s,
            "bess_opt_kwh": es_s,
            "G_npv_usd": res_g["npv_usd"],
            "P_npv_usd": res_p["npv_usd"],
            "S_npv_usd": res_s["npv_usd"],
            "incremental_npv_usd": inc_npv,
            "incremental_npv_per_stall_usd": inc_npv / stalls,
            "incremental_payback_years": inc_payback,
            "whole_payback_years": res_s["payback_years"],
            "ssr_pct": res_s["ssr_pct"],
            "cr_tonnes_per_stall": res_s["cr_tonnes"] / stalls,
            "final_soh": res_s["final_soh"],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run station-level PVSC capacity optimization for a city dataset."
    )
    parser.add_argument("--city", required=True, choices=CITIES, help="City code.")
    parser.add_argument("--sites-csv", required=True, type=Path, help="Station metadata CSV.")
    parser.add_argument("--pv-npz", required=True, type=Path, help="Aligned hourly PV climate NPZ.")
    parser.add_argument("--load-npy", required=True, type=Path, help="Station hourly load array (n_sites x 131400).")
    parser.add_argument("--tou-excel", type=Path, default=None, help="Optional TOU tariff Excel file.")
    parser.add_argument("--charger-cost-excel", type=Path, default=None, help="Optional charger CAPEX Excel file.")
    parser.add_argument("--output-csv", required=True, type=Path, help="Output summary CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sites = pd.read_csv(args.sites_csv)
    clim = np.load(args.pv_npz)
    pv_hist = clim["pvh"].astype(np.float64)
    h_std = clim["h"].astype(np.int32)
    loads = np.load(args.load_npy)
    cost_fn = build_charger_cost_func(args.charger_cost_excel)

    rows: List[Dict[str, float]] = []
    for idx, row in sites.iterrows():
        cfg = EconomicConfig(
            city=args.city,
            max_pv_capacity_kw=max(0.0, float(row["max_pv_capacity"])),
            tou_excel=args.tou_excel,
            charger_cost_excel=args.charger_cost_excel,
        )
        site_info = {
            "site_id": row["site_id"],
            "charger_num": float(row["charger_num"]),
            "avg_power": float(row["avg_power"]),
        }
        opt = StationPVESSOptimizer(cfg, site_info, per_stall_cost_fn=cost_fn)
        opt.set_inputs(pv_hist, loads[idx], h_std, apply_dst=True)
        rows.append(opt.evaluate_configurations())

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
