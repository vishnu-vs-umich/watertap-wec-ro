from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.config import (
    CouplingConfig,
    EconomicConfig,
    OptimizationConfig,
    ROConfig,
)
from watertap_contrib.wec_ro.ro_runtime.ro_model import DesignCandidate, simulate_ro_scenario
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts


def optimize_design_and_control(
    traces: pd.DataFrame,
    ro_cfg: ROConfig,
    coupling_cfg: CouplingConfig,
    econ_cfg: EconomicConfig,
    opt_cfg: OptimizationConfig,
    ro_backend: str = "watertap",
    artifacts: SurrogateArtifacts | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenario_groups = list(traces.groupby("scenario", as_index=False))
    weights = (
        traces.groupby("scenario", as_index=False)["weight"]
        .first()
        .set_index("scenario")["weight"]
    )
    weights = weights / weights.sum()

    evaluations: list[dict[str, float]] = []
    best_summary: dict[str, float] | None = None
    best_scenario_kpis: pd.DataFrame | None = None
    best_timeseries: pd.DataFrame | None = None

    for pump_kw, area_m2, storage_kwh, min_load in product(
        opt_cfg.pump_size_kw,
        opt_cfg.membrane_area_m2,
        opt_cfg.storage_size_kwh,
        opt_cfg.min_load_fraction,
    ):
        design = DesignCandidate(
            pump_size_kw=float(pump_kw),
            membrane_area_m2=float(area_m2),
            storage_size_kwh=float(storage_kwh),
            min_load_fraction=float(min_load),
        )
        scenario_rows: list[dict[str, float]] = []
        scenario_traces: list[pd.DataFrame] = []
        for scenario_id, scenario_trace in scenario_groups:
            timeseries, kpi = simulate_ro_scenario(
                scenario_trace=scenario_trace,
                design=design,
                ro_cfg=ro_cfg,
                coupling_cfg=coupling_cfg,
                backend=ro_backend,
                artifacts=artifacts,
            )
            scenario_rows.append(
                {
                    "scenario": float(scenario_id),
                    "weight": float(weights.loc[scenario_id]),
                    **kpi,
                }
            )
            scenario_traces.append(timeseries)

        scenario_kpis = pd.DataFrame(scenario_rows)
        expected_kpis = _weighted_kpis(scenario_kpis, econ_cfg, design)
        record = {
            "pump_size_kw": design.pump_size_kw,
            "membrane_area_m2": design.membrane_area_m2,
            "storage_size_kwh": design.storage_size_kwh,
            "min_load_fraction": design.min_load_fraction,
            **expected_kpis,
        }
        evaluations.append(record)

        if best_summary is None or record["lcow_usd_m3"] < best_summary["lcow_usd_m3"]:
            best_summary = record
            best_scenario_kpis = scenario_kpis
            best_timeseries = pd.concat(scenario_traces, ignore_index=True)

    if best_summary is None or best_scenario_kpis is None or best_timeseries is None:
        raise RuntimeError("No design candidates were evaluated.")

    return (
        best_summary,
        pd.DataFrame(evaluations).sort_values("lcow_usd_m3"),
        best_scenario_kpis,
        best_timeseries,
    )


def _weighted_kpis(
    scenario_kpis: pd.DataFrame,
    econ_cfg: EconomicConfig,
    design: DesignCandidate,
) -> dict[str, float]:
    water = float(np.sum(scenario_kpis["water_m3"] * scenario_kpis["weight"]))
    energy = float(np.sum(scenario_kpis["energy_kwh"] * scenario_kpis["weight"]))
    uptime = float(np.sum(scenario_kpis["uptime_fraction"] * scenario_kpis["weight"]))
    variability = float(
        np.sum(scenario_kpis["water_variability_cv"] * scenario_kpis["weight"])
    )
    sec = energy / water if water > 0.0 else np.inf

    annual_water_m3 = water * 365.0
    annual_energy_kwh = energy * 365.0
    capex = (
        design.pump_size_kw * econ_cfg.pump_capex_per_kw
        + design.membrane_area_m2 * econ_cfg.membrane_capex_per_m2
        + design.storage_size_kwh * econ_cfg.storage_capex_per_kwh
    )
    crf = _capital_recovery_factor(econ_cfg.discount_rate, econ_cfg.asset_lifetime_years)
    annualized_capex = capex * crf
    annual_fixed_opex = capex * econ_cfg.fixed_opex_fraction
    annual_membrane_opex = (
        design.membrane_area_m2
        * econ_cfg.membrane_capex_per_m2
        * econ_cfg.membrane_replacement_fraction
    )
    annual_energy_cost = annual_energy_kwh * econ_cfg.electricity_price_per_kwh
    lcow = (
        annualized_capex
        + annual_fixed_opex
        + annual_membrane_opex
        + annual_energy_cost
    ) / max(annual_water_m3, 1e-6)

    return {
        "specific_energy_kwh_m3": sec,
        "water_variability_cv": variability,
        "uptime_fraction": uptime,
        "lcow_usd_m3": lcow,
        "annual_water_m3": annual_water_m3,
    }


def _capital_recovery_factor(rate: float, years: int) -> float:
    if rate <= 0.0:
        return 1.0 / years
    growth = (1.0 + rate) ** years
    return rate * growth / (growth - 1.0)
