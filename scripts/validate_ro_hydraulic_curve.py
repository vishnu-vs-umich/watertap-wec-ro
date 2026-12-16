"""Check fresh WaterTAP points along the saved pump-and-valve replay curve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from watertap.core.solvers import get_solver

from scripts.build_ro_candidate import SOLVER_OPTIONS, write_json
from scripts.replay_ro_hydraulic_setup import (
    AMBIENT_BAR,
    NOMINAL_POWER_KW,
    VALVE_RESIDUAL_LIMIT_BAR,
    Setup,
)
from scripts.sweep_ro_hydraulics import sweep
from scripts.validate_ro_surrogate import ROOT, _sha256

POWERS_KW = (20, 22, 25, 28, 29, 30, 32, 34, 36, 37, 38, 39, 40, 42, 45, 48, 50)


def validate(replay_summary: Path, output: Path) -> dict:
    replay = json.loads(replay_summary.read_text(encoding="utf-8"))
    setup = Setup(**replay["setup"])
    points = {
        power: setup.operating_point(power) for power in (*POWERS_KW, NOMINAL_POWER_KW)
    }
    by_feed = {point["feed_kg_s"]: power for power, point in points.items()}

    def pressures(feed: float) -> tuple[float, ...]:
        pressure = points[by_feed[feed]]["inlet_bar_abs"]
        nominal = setup.nominal_inlet_bar_abs
        return (nominal, pressure) if pressure < nominal - 1e-8 else (pressure,)

    rows = sweep(
        get_solver(options=SOLVER_OPTIONS.copy()),
        feeds=tuple(by_feed),
        pressures_for_feed=pressures,
    )
    # The last pressure for each feed is the requested curve point, not its seed.
    rows = rows.groupby("feed_mass_flow_kg_s", sort=False).tail(1).copy()
    rows["shaft_power_kw"] = rows["feed_mass_flow_kg_s"].map(by_feed)
    rows["curve_feed_m3_h"] = rows["shaft_power_kw"].map(
        {power: point["feed_m3_h"] for power, point in points.items()}
    )
    retentate_flow = rows["feed_volume_m3_h"] - rows["permeate_solution_m3_h"]
    rows["fixed_valve_pressure_bar_abs"] = (
        AMBIENT_BAR + setup.valve_coefficient * retentate_flow**2
    )
    rows["valve_residual_bar"] = (
        rows["retentate_pressure_bar_abs"] - rows["fixed_valve_pressure_bar_abs"]
    )
    rows["valve_consistent"] = (
        rows["accepted"]
        & retentate_flow.ge(0)
        & rows["valve_residual_bar"].abs().le(VALVE_RESIDUAL_LIMIT_BAR)
    )
    rows["required_shaft_power_kw"] = (
        rows["feed_volume_m3_h"]
        * (rows["ro_inlet_pressure_bar_abs"] - AMBIENT_BAR)
        / (36 * setup.pump_efficiency)
    )
    if rows["shaft_power_kw"].tolist() != list(points):
        raise RuntimeError("WaterTAP output did not cover the reserved operating curve.")
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "comparison.csv", index=False)
    summary = {
        "scope": "Fresh 700 m2 WaterTAP 0D solves on the assumed curve; no hardware validation",
        "replay_summary_sha256": _sha256(replay_summary),
        "valve_tolerance_bar": VALVE_RESIDUAL_LIMIT_BAR,
        "bands": {},
    }
    for name, band in (
        ("20_to_below_32_kw", rows["shaft_power_kw"].lt(32)),
        ("32_to_50_kw", rows["shaft_power_kw"].between(32, 50)),
        ("160_kw_anchor", rows["shaft_power_kw"].eq(NOMINAL_POWER_KW)),
    ):
        subset = rows.loc[band]
        summary["bands"][name] = {
            "checked_kw": subset.loc[subset["accepted"], "shaft_power_kw"].tolist(),
            "unresolved_kw": subset.loc[~subset["accepted"], "shaft_power_kw"].tolist(),
            "valve_consistent_kw": subset.loc[subset["valve_consistent"], "shaft_power_kw"].tolist(),
        }
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-summary", type=Path, default=ROOT / "results" / "ro_hydraulic_replay" / "summary.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "ro_hydraulic_curve_validation"
    )
    args = parser.parse_args()
    print(json.dumps(validate(args.replay_summary, args.output_dir), indent=2))
