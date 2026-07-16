from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from watertap_contrib.wec_ro.config import (
    CouplingConfig,
    EconomicConfig,
    OptimizationConfig,
    ROConfig,
)
from watertap_contrib.wec_ro.coupling.coupler import optimize_design_and_control
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts
from watertap_contrib.wec_ro.simulation.train_surrogates import train_surrogates
from watertap_contrib.wec_ro.simulation.wec_runtime import (
    default_sea_states,
    generate_power_traces,
    load_sea_states,
)


def _print_terminal_summary(results: dict[str, pd.DataFrame | dict[str, float] | str]) -> None:
    best = results["best_design_summary"]
    rows = [
        ("WEC backend", results["wec_backend"], "-"),
        ("RO backend", results["ro_backend"], "-"),
        ("Quick test", results["quick_test"], "-"),
        ("Best pump size", f"{float(best['pump_size_kw']):.1f}", "kW"),
        ("Best membrane area", f"{float(best['membrane_area_m2']):.1f}", "m2"),
        ("Best storage size", f"{float(best['storage_size_kwh']):.1f}", "kWh"),
        ("Best min load fraction", f"{float(best['min_load_fraction']):.2f}", "-"),
        ("Specific energy", f"{float(best['specific_energy_kwh_m3']):.4f}", "kWh/m3"),
        ("Water variability (CV)", f"{float(best['water_variability_cv']):.6f}", "-"),
        ("Uptime", f"{float(best['uptime_fraction']):.4f}", "-"),
        ("LCOW", f"{float(best['lcow_usd_m3']):.6f}", "USD/m3"),
        ("Annual water", f"{float(best['annual_water_m3']):,.2f}", "m3/year"),
    ]

    w = 30
    title = "WEC-RO Optimization Summary"
    side = int(((3 * w) - len(title)) / 2) - 1
    header = "=" * side + f" {title} " + "=" * side
    print(f"\n{header}\n")
    print(f'{"Metric":<{w}s}{"Value":<{w}s}{"Units":<{w}s}')
    print("-" * (3 * w))
    for name, val, unit in rows:
        print(f"{name:<{w}s}{val:<{w}s}{unit:<{w}s}")
    print()


def run(
    wec_backend: str = "wecopttool",
    ro_backend: str = "watertap",
    wecopt_bem_path: str | None = None,
    quick_test: bool = False,
    train_surrogates_flag: bool = False,
    reset_surrogates: bool = False,
    sea_states_file: str | None = None,
    wec_scale_factor: float | None = None,
    design_summary_for_training: str | None = None,
) -> dict[str, pd.DataFrame | dict[str, float] | str]:
    artifacts = SurrogateArtifacts()
    if reset_surrogates:
        artifacts.reset()
    if train_surrogates_flag:
        train_surrogates(
            artifacts=artifacts,
            wec_backend="wecopttool" if wec_backend == "wave-surrogate" else "synthetic",
            ro_backend="watertap" if ro_backend == "ro-surrogate" else "surrogate-formula",
            wecopt_bem_path=wecopt_bem_path,
            wec_scale_factor=wec_scale_factor,
            design_summary_path=design_summary_for_training,
        )

    if wec_backend == "wave-surrogate" and not artifacts.wave_surrogate.exists():
        raise FileNotFoundError(
            "Wave surrogate backend selected but artifacts are missing. "
            "Run with --train-surrogates."
        )
    if ro_backend == "ro-surrogate" and not artifacts.ro_surrogate.exists():
        raise FileNotFoundError(
            "RO surrogate backend selected but artifacts are missing. "
            "Run with --train-surrogates."
        )

    if sea_states_file is not None:
        sea_states = load_sea_states(sea_states_file)
    else:
        sea_states = default_sea_states()
    trace_hours = 24
    trace_timestep_seconds = 300
    opt_cfg = OptimizationConfig()

    if quick_test:
        if sea_states_file is None:
            sea_states = sea_states[:3]
        trace_hours = 2
        trace_timestep_seconds = 600
        opt_cfg = OptimizationConfig(
            pump_size_kw=(120.0, 200.0),
            membrane_area_m2=(500.0, 900.0),
            storage_size_kwh=(0.0, 200.0),
            min_load_fraction=(0.30, 0.40),
        )

    traces = generate_power_traces(
        sea_states=sea_states,
        hours=trace_hours,
        timestep_seconds=trace_timestep_seconds,
        rated_kw=280.0,
        seed=21,
        backend=wec_backend,
        artifacts=artifacts,
        wecopt_bem_path=wecopt_bem_path,
    )

    best, ranking, best_scenarios, timeseries = optimize_design_and_control(
        traces=traces,
        ro_cfg=ROConfig(),
        coupling_cfg=CouplingConfig(),
        econ_cfg=EconomicConfig(),
        opt_cfg=opt_cfg,
        ro_backend=ro_backend,
        artifacts=artifacts,
    )

    representative_id = int(
        best_scenarios.sort_values("weight", ascending=False).iloc[0]["scenario"]
    )
    representative_timeseries = timeseries.loc[
        timeseries["scenario"] == representative_id
    ].reset_index(drop=True)

    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    traces.to_csv(output_dir / "wavebot_power_traces.csv", index=False)
    ranking.to_csv(output_dir / "design_ranking.csv", index=False)
    best_scenarios.to_csv(output_dir / "best_design_kpis_by_scenario.csv", index=False)
    timeseries.to_csv(output_dir / "timeseries.csv", index=False)
    representative_timeseries.to_csv(
        output_dir / "best_design_representative_timeseries.csv", index=False
    )

    with (output_dir / "best_design_summary.json").open("w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    return {
        "traces": traces,
        "ranking": ranking,
        "scenario_kpis": best_scenarios,
        "best_design_summary": best,
        "timeseries": timeseries,
        "representative_timeseries": representative_timeseries,
        "wec_backend": wec_backend,
        "ro_backend": ro_backend,
        "quick_test": str(quick_test),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run coupled WEC-RO simulation and optimization."
    )
    parser.add_argument(
        "--wec-backend",
        choices=["synthetic", "wecopttool", "wave-surrogate"],
        default="wecopttool",
    )
    parser.add_argument(
        "--ro-backend",
        choices=["surrogate-formula", "watertap", "ro-surrogate"],
        default="watertap",
    )
    parser.add_argument(
        "--wecopt-bem-path",
        default=None,
        help="Path to WecOptTool BEM NetCDF file.",
    )
    parser.add_argument(
        "--wec-scale-factor",
        type=float,
        default=None,
        help="Optional WaveBot scale factor for surrogate retraining.",
    )
    parser.add_argument(
        "--design-summary-for-training",
        default=None,
        help=(
            "Optional demand_design_optimization summary JSON with "
            "selected_scale_factor used when retraining surrogates."
        ),
    )
    parser.add_argument(
        "--quick-test", action="store_true", help="Run reduced-size test workload."
    )
    parser.add_argument(
        "--train-surrogates",
        action="store_true",
        help="Generate datasets and train wave/RO surrogate artifacts before run.",
    )
    parser.add_argument(
        "--reset-surrogates",
        action="store_true",
        help="Delete surrogate artifacts before run.",
    )
    parser.add_argument(
        "--sea-states-file",
        default=None,
        help=(
            "Path to a CSV file of sea states with columns hs_m, tp_s and an "
            "optional weight column. Overrides the built-in default sea states."
        ),
    )
    args = parser.parse_args()

    results = run(
        wec_backend=args.wec_backend,
        ro_backend=args.ro_backend,
        wecopt_bem_path=args.wecopt_bem_path,
        quick_test=args.quick_test,
        train_surrogates_flag=args.train_surrogates,
        reset_surrogates=args.reset_surrogates,
        sea_states_file=args.sea_states_file,
        wec_scale_factor=args.wec_scale_factor,
        design_summary_for_training=args.design_summary_for_training,
    )
    _print_terminal_summary(results)
