from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.simulation.wec_runtime import (
    SeaState,
    default_sea_states,
    load_sea_states,
)
from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import (
    DEFAULT_CONVERSION_EFF,
    run_wave_single,
    wavebot_dimensions,
)

GALLON_TO_M3 = 0.003785411784
PTO_REFERENCE_VELOCITY_MPS = 1.0


@dataclass(frozen=True)
class DemandInput:
    water_demand_value: float
    water_demand_unit: str = "gpd"
    ro_specific_energy_kwh_m3: float = 5.0
    uptime_target: float = 0.9


@dataclass(frozen=True)
class ScaleSearchConfig:
    wec_backend: str = "wecopttool"
    rated_kw: float = 280.0
    max_pto_force_n: float | None = None
    scale_min: float = 1.0
    scale_max: float = 20.0
    n_scale_samples: int = 20
    wecopt_bem_dir: str = "data/bem_cache"


def _normalize_demand_unit(unit: str) -> str:
    key = unit.strip().lower().replace("-", "_").replace("/", "_")
    aliases = {
        "gpd": "gpd",
        "gallon_per_day": "gpd",
        "gallons_per_day": "gpd",
        "m3_day": "m3_day",
        "m3d": "m3_day",
        "m3_per_day": "m3_day",
    }
    if key not in aliases:
        raise ValueError(
            "water_demand_unit must be one of: gpd, m3_day, m3_per_day."
        )
    return aliases[key]


def demand_to_m3_day(water_demand_value: float, water_demand_unit: str) -> float:
    if water_demand_value <= 0.0:
        raise ValueError("water_demand_value must be > 0.")
    unit = _normalize_demand_unit(water_demand_unit)
    if unit == "gpd":
        return float(water_demand_value * GALLON_TO_M3)
    return float(water_demand_value)


def required_pump_power_kw(
    water_demand_value: float,
    water_demand_unit: str = "gpd",
    ro_specific_energy_kwh_m3: float = 5.0,
    uptime_target: float = 0.9,
) -> float:
    if ro_specific_energy_kwh_m3 <= 0.0:
        raise ValueError("ro_specific_energy_kwh_m3 must be > 0.")
    if uptime_target <= 0.0 or uptime_target > 1.0:
        raise ValueError("uptime_target must be in (0, 1].")

    demand_m3_day = demand_to_m3_day(water_demand_value, water_demand_unit)
    return float((demand_m3_day * ro_specific_energy_kwh_m3) / (24.0 * uptime_target))


def _pto_force_limit_from_pump_power_kw(
    p_pump_max_kw: float,
    conversion_efficiency: float = DEFAULT_CONVERSION_EFF,
    reference_velocity_mps: float = PTO_REFERENCE_VELOCITY_MPS,
) -> float:
    if p_pump_max_kw <= 0.0:
        raise ValueError("p_pump_max_kw must be > 0.")
    if conversion_efficiency <= 0.0:
        raise ValueError("conversion_efficiency must be > 0.")
    if reference_velocity_mps <= 0.0:
        raise ValueError("reference_velocity_mps must be > 0.")
    return (p_pump_max_kw * 1000.0) / (conversion_efficiency * reference_velocity_mps)


def _resolve_max_pto_force_n(config: ScaleSearchConfig) -> float:
    if config.max_pto_force_n is not None:
        if config.max_pto_force_n <= 0.0:
            raise ValueError("max_pto_force_n must be > 0 when provided.")
        return float(config.max_pto_force_n)
    return _pto_force_limit_from_pump_power_kw(config.rated_kw)


def _evaluate_scale_factor(
    scale_factor: float,
    sea_states: list[SeaState],
    config: ScaleSearchConfig,
) -> dict[str, float]:
    if config.wec_backend not in {"wecopttool", "synthetic"}:
        raise ValueError("wec_backend must be 'wecopttool' or 'synthetic'.")

    bem_dir = Path(config.wecopt_bem_dir)
    bem_dir.mkdir(parents=True, exist_ok=True)
    scale_tag = str(round(float(scale_factor), 4)).replace(".", "_")
    bem_path = bem_dir / f"bem_data_sf{scale_tag}.nc"

    max_pto_force_n = _resolve_max_pto_force_n(config)

    weighted_pump = 0.0
    weighted_wec = 0.0
    total_weight = 0.0
    for state in sea_states:
        out = run_wave_single(
            hs_m=state.hs_m,
            tp_s=state.tp_s,
            rated_kw=config.rated_kw,
            backend=config.wec_backend,
            bem_data_path=str(bem_path) if config.wec_backend == "wecopttool" else None,
            conversion_efficiency=DEFAULT_CONVERSION_EFF,
            max_pto_force_n=max_pto_force_n,
            wec_scale_factor=scale_factor,
        )
        weight = float(state.weight)
        total_weight += weight
        weighted_pump += weight * float(out["p_pump_mean_kw"])
        weighted_wec += weight * float(out["p_wec_mean_kw"])

    if total_weight <= 0.0:
        raise ValueError("Total sea-state weight must be > 0.")

    mean_pump_kw = weighted_pump / total_weight
    mean_wec_kw = weighted_wec / total_weight
    return {
        "scale_factor": float(scale_factor),
        "mean_pump_kw": float(mean_pump_kw),
        "mean_wec_kw": float(mean_wec_kw),
        "max_pto_force_n": float(max_pto_force_n),
    }


def optimize_wec_for_water_demand(
    demand: DemandInput,
    search: ScaleSearchConfig,
    sea_states: list[SeaState] | None = None,
) -> dict[str, float | bool | list[dict[str, float]] | dict[str, float]]:
    if sea_states is None:
        sea_states = default_sea_states()
    if search.n_scale_samples < 2:
        raise ValueError("n_scale_samples must be >= 2.")
    if search.scale_min <= 0.0 or search.scale_max <= search.scale_min:
        raise ValueError("scale bounds must satisfy 0 < scale_min < scale_max.")

    required_kw = required_pump_power_kw(
        water_demand_value=demand.water_demand_value,
        water_demand_unit=demand.water_demand_unit,
        ro_specific_energy_kwh_m3=demand.ro_specific_energy_kwh_m3,
        uptime_target=demand.uptime_target,
    )

    scales = np.linspace(search.scale_min, search.scale_max, search.n_scale_samples)
    evaluations: list[dict[str, float]] = []
    for scale in scales:
        eval_row = _evaluate_scale_factor(float(scale), sea_states, search)
        eval_row["required_pump_kw"] = required_kw
        eval_row["shortfall_kw"] = max(0.0, required_kw - eval_row["mean_pump_kw"])
        eval_row["objective"] = eval_row["shortfall_kw"] * 1e3 + eval_row["scale_factor"]
        evaluations.append(eval_row)

    best = min(evaluations, key=lambda r: r["objective"])
    meets_demand = bool(best["mean_pump_kw"] >= required_kw)
    dimensions = wavebot_dimensions(best["scale_factor"])

    estimated_m3_day = (
        best["mean_pump_kw"] * 24.0 * demand.uptime_target / demand.ro_specific_energy_kwh_m3
    )

    return {
        "water_demand_value": float(demand.water_demand_value),
        "water_demand_unit": _normalize_demand_unit(demand.water_demand_unit),
        "water_demand_m3_day": float(
            demand_to_m3_day(demand.water_demand_value, demand.water_demand_unit)
        ),
        "required_pump_kw": float(required_kw),
        "selected_scale_factor": float(best["scale_factor"]),
        "available_mean_pump_kw": float(best["mean_pump_kw"]),
        "available_mean_wec_kw": float(best["mean_wec_kw"]),
        "shortfall_kw": float(best["shortfall_kw"]),
        "meets_demand": meets_demand,
        "estimated_water_m3_day": float(estimated_m3_day),
        "estimated_water_gpd": float(estimated_m3_day / GALLON_TO_M3),
        "ro_specific_energy_kwh_m3": float(demand.ro_specific_energy_kwh_m3),
        "uptime_target": float(demand.uptime_target),
        "max_pto_force_n": float(best["max_pto_force_n"]),
        "wec_dimensions": dimensions,
        "scale_sweep": evaluations,
    }


def _print_summary(result: dict[str, float | bool | list[dict[str, float]] | dict[str, float]]) -> None:
    dims = result["wec_dimensions"]
    print("\nDemand-driven WEC sizing summary")
    print("-" * 40)
    print(f"Water demand: {result['water_demand_value']:.3f} {result['water_demand_unit']}")
    print(f"Water demand: {result['water_demand_m3_day']:.3f} m3/day")
    print(f"Required pump power: {result['required_pump_kw']:.3f} kW")
    print(f"Selected scale factor: {result['selected_scale_factor']:.3f}")
    print(f"Available mean pump power: {result['available_mean_pump_kw']:.3f} kW")
    print(f"Power shortfall: {result['shortfall_kw']:.3f} kW")
    print(f"PTO force cap: {result['max_pto_force_n']:.3f} N")
    print(f"Meets demand: {result['meets_demand']}")
    print(f"Estimated water: {result['estimated_water_m3_day']:.3f} m3/day")
    print(f"Estimated water: {result['estimated_water_gpd']:.3f} gpd")
    print("WaveBot dimensions [m]:")
    print(f"  r1={dims['r1_m']:.3f}, r2={dims['r2_m']:.3f}, h1={dims['h1_m']:.3f}, h2={dims['h2_m']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Size WaveBot dimensions from a user water-demand target by searching "
            "scale_factor against weighted sea-state mean pump power."
        )
    )
    parser.add_argument("--water-demand", type=float, required=True)
    parser.add_argument("--water-demand-unit", default="gpd")
    parser.add_argument("--sea-states-file", default=None)
    parser.add_argument("--ro-sec-kwh-m3", type=float, default=5.0)
    parser.add_argument("--uptime-target", type=float, default=0.9)
    parser.add_argument("--wec-backend", choices=["wecopttool", "synthetic"], default="wecopttool")
    parser.add_argument("--rated-kw", type=float, default=280.0)
    parser.add_argument(
        "--max-pto-force-n",
        type=float,
        default=None,
        help=(
            "Optional PTO force cap [N]. If omitted, uses power-based default "
            "Fmax = rated_kw*1000/(DEFAULT_CONVERSION_EFF*1.0)."
        ),
    )
    parser.add_argument("--scale-min", type=float, default=1.0)
    parser.add_argument("--scale-max", type=float, default=20.0)
    parser.add_argument("--n-scale-samples", type=int, default=20)
    parser.add_argument("--wecopt-bem-dir", default="data/bem_cache")
    parser.add_argument("--output", default="results/user_input_design_summary.json")
    args = parser.parse_args()

    states = load_sea_states(args.sea_states_file) if args.sea_states_file else default_sea_states()
    demand = DemandInput(
        water_demand_value=args.water_demand,
        water_demand_unit=args.water_demand_unit,
        ro_specific_energy_kwh_m3=args.ro_sec_kwh_m3,
        uptime_target=args.uptime_target,
    )
    search = ScaleSearchConfig(
        wec_backend=args.wec_backend,
        rated_kw=args.rated_kw,
        max_pto_force_n=args.max_pto_force_n,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        n_scale_samples=args.n_scale_samples,
        wecopt_bem_dir=args.wecopt_bem_dir,
    )

    result = optimize_wec_for_water_demand(demand=demand, search=search, sea_states=states)
    _print_summary(result)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    sweep = pd.DataFrame(result["scale_sweep"])
    sweep_path = out_path.with_name(f"{out_path.stem}_scale_sweep.csv")
    sweep.to_csv(sweep_path, index=False)
    print(f"Saved summary to {out_path}")
    print(f"Saved scale sweep to {sweep_path}")


if __name__ == "__main__":
    main()
