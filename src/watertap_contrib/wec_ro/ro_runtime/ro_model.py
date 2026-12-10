from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.config import CouplingConfig, ROConfig
from watertap_contrib.wec_ro.ro_models.surrogate.ro.run_watertap_ro import run_watertap_ro_single
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts


@dataclass(frozen=True)
class DesignCandidate:
    pump_size_kw: float
    membrane_area_m2: float
    storage_size_kwh: float
    min_load_fraction: float


def simulate_ro_scenario(
    scenario_trace: pd.DataFrame,
    design: DesignCandidate,
    ro_cfg: ROConfig,
    coupling_cfg: CouplingConfig,
    backend: str = "watertap",
    artifacts: SurrogateArtifacts | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    dt_hr = float(
        (scenario_trace["time_s"].iloc[1] - scenario_trace["time_s"].iloc[0]) / 3600.0
    )
    conversion_eff = (
        coupling_cfg.pto_efficiency
        * coupling_cfg.electrical_efficiency
        * coupling_cfg.vfd_efficiency
    )
    p_available_kw = scenario_trace["p_wec_kw"].to_numpy(dtype=float) * conversion_eff

    p_pump_kw = np.zeros_like(p_available_kw)
    p_batt_kw = np.zeros_like(p_available_kw)
    soc = np.zeros_like(p_available_kw)
    water_m3_h = np.zeros_like(p_available_kw)
    sec_kwh_m3 = np.zeros_like(p_available_kw)
    pressure_bar = np.zeros_like(p_available_kw)
    recovery = np.zeros_like(p_available_kw)

    storage_power_kw = max(1.0, design.storage_size_kwh)
    soc_now = coupling_cfg.battery_soc_init
    point_cache: dict[tuple[float, float], dict[str, float]] = {}
    surrogate_cache: dict[tuple[bool, float, float], tuple[dict[str, float], str]] = {}
    surrogate_sources: list[str] = []

    for i, p_gen_kw in enumerate(p_available_kw):
        discharge_limit_kw = min(
            storage_power_kw,
            max(
                0.0,
                (soc_now - coupling_cfg.battery_soc_min)
                * design.storage_size_kwh
                / dt_hr,
            ),
        )
        charge_limit_kw = min(
            storage_power_kw,
            max(
                0.0,
                (coupling_cfg.battery_soc_max - soc_now)
                * design.storage_size_kwh
                / dt_hr,
            ),
        )
        min_load_kw = design.min_load_fraction * design.pump_size_kw

        if p_gen_kw >= min_load_kw:
            p_command = min(design.pump_size_kw, p_gen_kw)
            p_excess = max(0.0, p_gen_kw - p_command)
            p_charge = min(p_excess, charge_limit_kw)
            p_discharge = 0.0
        elif p_gen_kw + discharge_limit_kw >= min_load_kw:
            p_command = min(design.pump_size_kw, min_load_kw)
            p_discharge = max(0.0, p_command - p_gen_kw)
            p_charge = 0.0
        else:
            p_command = 0.0
            p_discharge = 0.0
            p_charge = min(p_gen_kw, charge_limit_kw)

        p_command = float(
            np.clip(
                p_command, coupling_cfg.ro_pump_min_kw, coupling_cfg.ro_pump_max_kw
            )
        )

        if design.storage_size_kwh > 0.0:
            e_delta_kwh = (
                p_charge * coupling_cfg.battery_round_trip_efficiency
                - p_discharge / coupling_cfg.battery_round_trip_efficiency
            ) * dt_hr
            soc_now = np.clip(
                soc_now + e_delta_kwh / design.storage_size_kwh,
                coupling_cfg.battery_soc_min,
                coupling_cfg.battery_soc_max,
            )
        else:
            soc_now = coupling_cfg.battery_soc_min

        if backend == "surrogate-formula":
            production = _ro_production_from_formula(
                p_pump_kw=p_command,
                membrane_area_m2=design.membrane_area_m2,
                min_load_kw=min_load_kw,
                ro_cfg=ro_cfg,
                pump_efficiency=coupling_cfg.pump_efficiency,
            )
        elif backend == "watertap":
            production = _ro_production_from_watertap(
                p_pump_kw=p_command,
                membrane_area_m2=design.membrane_area_m2,
                min_load_kw=min_load_kw,
                cache=point_cache,
            )
        elif backend == "ro-surrogate":
            if artifacts is None or not artifacts.ro_surrogate.exists():
                raise FileNotFoundError(
                    "RO surrogate file not found. Train surrogates first."
                )
            production, source = _ro_production_from_surrogate(
                p_pump_kw=p_command,
                membrane_area_m2=design.membrane_area_m2,
                min_load_kw=min_load_kw,
                artifacts=artifacts,
                cache=surrogate_cache,
            )
            surrogate_sources.append(source)
        else:
            raise ValueError(f"Unsupported RO backend '{backend}'.")

        p_pump_kw[i] = p_command
        p_batt_kw[i] = p_discharge - p_charge
        soc[i] = soc_now
        water_m3_h[i] = production["permeate_m3_h"]
        sec_kwh_m3[i] = production["specific_energy_kwh_m3"]
        pressure_bar[i] = production["pressure_bar"]
        recovery[i] = production["recovery"]

    result = scenario_trace.copy()
    result["p_available_kw"] = p_available_kw
    result["p_pump_kw"] = p_pump_kw
    result["p_battery_kw"] = p_batt_kw
    result["battery_soc"] = soc
    result["pressure_bar"] = pressure_bar
    result["recovery"] = recovery
    result["permeate_m3_h"] = water_m3_h
    result["specific_energy_kwh_m3"] = sec_kwh_m3
    if backend == "ro-surrogate":
        result["ro_surrogate_source"] = surrogate_sources

    total_water = float(np.sum(water_m3_h * dt_hr))
    total_energy = float(np.sum(p_pump_kw * dt_hr))
    active_mask = water_m3_h > 0.0
    mean_water_rate = float(np.mean(water_m3_h))
    std_water_rate = float(np.std(water_m3_h))
    scenario_kpi = {
        "water_m3": total_water,
        "energy_kwh": total_energy,
        "specific_energy_kwh_m3": total_energy / total_water
        if total_water > 0.0
        else np.inf,
        "uptime_fraction": float(np.mean(active_mask)),
        "water_variability_cv": std_water_rate / mean_water_rate
        if mean_water_rate > 0.0
        else np.inf,
    }
    return result, scenario_kpi


def _ro_production_from_formula(
    p_pump_kw: float,
    membrane_area_m2: float,
    min_load_kw: float,
    ro_cfg: ROConfig,
    pump_efficiency: float,
) -> dict[str, float]:
    if p_pump_kw <= 0.0 or p_pump_kw < min_load_kw:
        return {
            "permeate_m3_h": 0.0,
            "specific_energy_kwh_m3": np.inf,
            "pressure_bar": 0.0,
            "recovery": 0.0,
        }

    pressure_span = ro_cfg.max_feed_pressure_bar - ro_cfg.min_feed_pressure_bar
    pressure_bar = np.clip(
        ro_cfg.min_feed_pressure_bar + pressure_span * (p_pump_kw / (p_pump_kw + 60.0)),
        ro_cfg.min_feed_pressure_bar,
        ro_cfg.max_feed_pressure_bar,
    )
    specific_energy_kwh_m3 = (
        ro_cfg.base_specific_energy_kwh_m3
        * (ro_cfg.feed_salinity_g_per_l / 35.0) ** 0.2
        * (ro_cfg.target_recovery / 0.45) ** 0.15
        * (ro_cfg.nominal_pressure_bar / max(pressure_bar, 1.0)) ** 0.08
    )
    flux_lmh = ro_cfg.reference_flux_lmh * (pressure_bar / ro_cfg.nominal_pressure_bar)
    membrane_limited_m3_h = membrane_area_m2 * flux_lmh / 1000.0
    power_limited_m3_h = pump_efficiency * p_pump_kw / specific_energy_kwh_m3
    permeate_m3_h = max(0.0, min(membrane_limited_m3_h, power_limited_m3_h))
    recovery = min(ro_cfg.target_recovery, permeate_m3_h / 3.6)
    return {
        "permeate_m3_h": float(permeate_m3_h),
        "specific_energy_kwh_m3": float(specific_energy_kwh_m3),
        "pressure_bar": float(pressure_bar),
        "recovery": float(recovery),
    }


def _ro_production_from_watertap(
    p_pump_kw: float,
    membrane_area_m2: float,
    min_load_kw: float,
    cache: dict[tuple[float, float], dict[str, float]],
) -> dict[str, float]:
    if p_pump_kw <= 0.0 or p_pump_kw < min_load_kw:
        return {
            "permeate_m3_h": 0.0,
            "specific_energy_kwh_m3": np.inf,
            "pressure_bar": 0.0,
            "recovery": 0.0,
        }
    key = (round(p_pump_kw, 3), round(membrane_area_m2, 3))
    if key in cache:
        return cache[key]
    output = run_watertap_ro_single(
        p_pump_kw=p_pump_kw,
        membrane_area_m2=membrane_area_m2,
        backend="watertap",
    )
    cache[key] = output
    return output


def _ro_production_from_surrogate(
    p_pump_kw: float,
    membrane_area_m2: float,
    min_load_kw: float,
    artifacts: SurrogateArtifacts,
    cache: dict[tuple[bool, float, float], tuple[dict[str, float], str]],
) -> tuple[dict[str, float], str]:
    if p_pump_kw <= 0.0 or p_pump_kw < min_load_kw:
        return {
            "permeate_m3_h": 0.0,
            "specific_energy_kwh_m3": np.inf,
            "pressure_bar": 0.0,
            "recovery": 0.0,
        }, "pump_off"
    key = artifacts.ro_cache_key(p_pump_kw, membrane_area_m2)
    if key in cache:
        return cache[key]
    output = artifacts.eval_ro_with_source(
        p_pump_kw=p_pump_kw,
        membrane_area_m2=membrane_area_m2,
    )
    cache[key] = output
    return output
