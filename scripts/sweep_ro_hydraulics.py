"""Sweep prescribed RO inlet conditions without a pump or surrogate model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from watertap.core.solvers import get_solver

from scripts.build_ro_candidate import AREA_M2, SOLVER_OPTIONS
from scripts.validate_ro_surrogate import (
    ROOT,
    _build_hydraulic_model,
    _solve_watertap_model,
    reference_feed_pressure_bar,
    ro_runner,
)

DESIGN_FEED = ro_runner.DESIGN_FEED_FLOW_KG_S
FEED_RATES_KG_S = (8.5, 12.75, 15.45, DESIGN_FEED)
ANCHOR_PRESSURE_BAR = reference_feed_pressure_bar(
    108.0, 0.8, DESIGN_FEED, ro_runner.MAX_FEED_PRESSURE_BAR
)
INLET_PRESSURES_BAR = (
    75.0, 65.0, 60.0, 55.0, ANCHOR_PRESSURE_BAR, 50.0, 45.0, 40.0,
    35.0, 30.0, 25.0, 15.0,
)
PRIORITY_POWERS_KW = (50, 48, 45, 42, 40, 37, 35, 34, 32, 30, 28, 25, 22, 20)
PRIORITY_FEEDS_KG_S = (4.25, 5.5, 8.5, 12.75, DESIGN_FEED)


def sweep(
    solver: Any,
    *,
    feeds: tuple[float, ...] | None = None,
    pressures_for_feed: Callable[[float], tuple[float, ...]] | None = None,
) -> pd.DataFrame:
    rows = []
    for feed in FEED_RATES_KG_S if feeds is None else feeds:
        seed = None
        seed_pressure = None
        pressures = INLET_PRESSURES_BAR if pressures_for_feed is None else pressures_for_feed(feed)
        for pressure in pressures:
            model, settings = _build_hydraulic_model(AREA_M2, feed, pressure)
            output, next_seed = _solve_watertap_model(
                model, settings, solver, seed, checked_reference=True
            )
            attempted_from = seed_pressure
            previous = {}
            if seed is not None and next_seed is None:
                previous = {
                    f"continuation_{key}": output.get(key)
                    for key in ("water_tap_status", "termination_condition", "error_message")
                }
                model, settings = _build_hydraulic_model(AREA_M2, feed, pressure)
                output, next_seed = _solve_watertap_model(
                    model, settings, solver, None, checked_reference=True
                )
            row = {
                "membrane_area_m2": AREA_M2,
                "feed_mass_flow_kg_s": feed,
                "ro_inlet_pressure_bar_abs": pressure,
                "continuation_from_pressure_bar_abs": attempted_from,
                "accepted": next_seed is not None,
                **{
                    key: output.get(key)
                    for key in (
                        "initialization_strategy", "initialization_status", "solver_status",
                        "termination_condition", "water_tap_status", "failure_stage",
                        "error_type", "error_message", "flux_residual_check_status",
                        "reference_scan_status",
                    )
                },
                **{
                    key: previous.get(key)
                    for key in (
                        "continuation_water_tap_status", "continuation_termination_condition",
                        "continuation_error_message",
                    )
                },
                "feed_volume_m3_h": None,
                "retentate_pressure_bar_abs": None,
                "channel_pressure_loss_bar": None,
                "permeate_water_equivalent_m3_h": None,
                "permeate_solution_m3_h": None,
            }
            if next_seed is not None:
                retentate_pressure = output["feed_outlet_pressure_bar"]
                row.update(
                    feed_volume_m3_h=output["feed_volume_m3_h"],
                    retentate_pressure_bar_abs=retentate_pressure,
                    channel_pressure_loss_bar=pressure - retentate_pressure,
                    permeate_water_equivalent_m3_h=output["permeate_m3_h"],
                    permeate_solution_m3_h=output["permeate_volume_m3_h"],
                )
                seed, seed_pressure = next_seed, pressure
            rows.append(row)
    return pd.DataFrame(rows)


def priority_power_sweep(solver: Any) -> pd.DataFrame:
    efficiency = ro_runner.DEFAULT_PUMP_EFFICIENCY
    cap = ro_runner.MAX_FEED_PRESSURE_BAR
    cases = pd.DataFrame(
        [
            {
                "shaft_power_kw": power,
                "priority_band": "32_to_50_kw" if power >= 32 else "20_to_below_32_kw",
                "feed_scenario": "fixed_feed" if feed == DESIGN_FEED else "reduced_feed_sensitivity",
                "feed_mass_flow_kg_s": feed,
                "ro_inlet_pressure_bar_abs": reference_feed_pressure_bar(power, efficiency, feed, cap),
                "uncapped_pressure_bar": reference_feed_pressure_bar(power, efficiency, feed, float("inf")),
                "pump_efficiency_assumed": efficiency,
            }
            for feed in PRIORITY_FEEDS_KG_S
            for power in PRIORITY_POWERS_KW
        ]
    )
    cases["pressure_cap_applied"] = cases["uncapped_pressure_bar"].gt(cap)

    def pressures(feed: float) -> tuple[float, ...]:
        values = cases.loc[cases["feed_mass_flow_kg_s"].eq(feed), "ro_inlet_pressure_bar_abs"]
        return tuple(sorted({cap, *values}, reverse=True))

    solved = sweep(solver, feeds=PRIORITY_FEEDS_KG_S, pressures_for_feed=pressures)
    keys = ["feed_mass_flow_kg_s", "ro_inlet_pressure_bar_abs"]
    result = cases.merge(solved, on=keys, how="left", validate="many_to_one", indicator=True)
    if not result["_merge"].eq("both").all():
        raise RuntimeError("Missing WaterTAP result for a requested priority power case.")
    return result.drop(columns="_merge")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path
    )
    parser.add_argument("--priority-low-power", action="store_true")
    args = parser.parse_args()
    solver = get_solver(options=SOLVER_OPTIONS.copy())
    if args.priority_low_power:
        frame = priority_power_sweep(solver)
        name = "ro_priority_low_power_sweep.csv"
    else:
        frame = sweep(solver)
        name = "ro_hydraulic_sweep.csv"
    output = args.output or ROOT / "results" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Wrote {len(frame)} cases to {output}; {frame['accepted'].sum()} accepted.")
    print(frame["water_tap_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
