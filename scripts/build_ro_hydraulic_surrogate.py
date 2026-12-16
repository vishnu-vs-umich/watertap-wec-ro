"""Build an offline, holdout-gated bilinear RO response at 700 m2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from watertap.core.solvers import get_solver

from scripts.build_ro_candidate import AREA_M2, SOLVER_OPTIONS, write_json
from scripts.sweep_ro_hydraulics import sweep
from scripts.validate_ro_surrogate import (
    POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
    POSITIVE_FLOW_RELATIVE_TOLERANCE,
    PRESSURE_MAE_TOLERANCE_BAR,
    ROOT,
    ro_runner,
)

FEEDS = (4.25, 5.0, 5.5, 6.5, 7.5, 8.5)
PRESSURES = (29.0, 32.0, 36.0, 40.0, 44.0, 48.0, 52.0)
HOLDOUT_FRACTIONS = ((0.25, 0.75), (0.75, 0.25))
OUTPUTS = (
    "permeate_water_equivalent_m3_h",
    "permeate_solution_m3_h",
    "retentate_pressure_bar_abs",
)
KEYS = ["feed_mass_flow_kg_s", "ro_inlet_pressure_bar_abs"]
FORMAT = "offline_ro_hydraulic_bilinear_v1"


def interpolate(cell: dict, feed: float, pressure: float) -> dict[str, float]:
    low_feed, high_feed = cell["feed_bounds_kg_s"]
    low_pressure, high_pressure = cell["pressure_bounds_bar_abs"]
    u = (feed - low_feed) / (high_feed - low_feed)
    v = (pressure - low_pressure) / (high_pressure - low_pressure)
    weights = ((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v)
    return {
        key: sum(weight * value for weight, value in zip(weights, cell["corners"][key]))
        for key in OUTPUTS
    }


def evaluate(artifact: dict, feed: float, pressure: float, area: float) -> dict[str, float]:
    if artifact["format"] != FORMAT or area != artifact["membrane_area_m2"]:
        raise ValueError("Expected the offline hydraulic artifact and its checked membrane area.")
    for cell in artifact["cells"]:
        f0, f1 = cell["feed_bounds_kg_s"]
        p0, p1 = cell["pressure_bounds_bar_abs"]
        if f0 <= feed <= f1 and p0 <= pressure <= p1:
            return interpolate(cell, feed, pressure)
    raise ValueError("Feed flow and inlet pressure are outside all checked hydraulic cells.")


def build(output: Path, solver: Any) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    grid = [
        (f0, f1, p0, p1)
        for f0, f1 in zip(FEEDS, FEEDS[1:])
        for p0, p1 in zip(PRESSURES, PRESSURES[1:])
    ]
    reserved = {
        cell: [
            (f0 + u * (f1 - f0), p0 + v * (p1 - p0))
            for u, v in HOLDOUT_FRACTIONS
        ]
        for cell in grid
        for f0, f1, p0, p1 in [cell]
    }
    write_json(
        output / "split.json",
        {"training": [(f, p) for f in FEEDS for p in PRESSURES],
         "holdout": [point for points in reserved.values() for point in points]},
    )
    cap = ro_runner.MAX_FEED_PRESSURE_BAR
    train = sweep(
        solver, feeds=FEEDS, pressures_for_feed=lambda _: (cap, *reversed(PRESSURES))
    )
    train = train[train[KEYS[1]].ne(cap)].set_index(KEYS)
    train.to_csv(output / "training_reference.csv")
    by_feed: dict[float, set[float]] = {}
    for points in reserved.values():
        for feed, pressure in points:
            by_feed.setdefault(feed, set()).add(pressure)
    holdout = sweep(
        solver,
        feeds=tuple(by_feed),
        pressures_for_feed=lambda feed: (cap, *sorted(by_feed[feed], reverse=True)),
    )
    holdout = holdout[holdout[KEYS[1]].ne(cap)].set_index(KEYS)

    cells = []
    for bounds, points in reserved.items():
        f0, f1, p0, p1 = bounds
        corners = train.loc[[(f0, p0), (f0, p1), (f1, p0), (f1, p1)]]
        cell = {
            "feed_bounds_kg_s": [f0, f1],
            "pressure_bounds_bar_abs": [p0, p1],
            "corners": {key: corners[key].tolist() for key in OUTPUTS},
        }
        passed = bool(corners["accepted"].all())
        for point in points:
            reference = holdout.loc[point]
            holdout.loc[point, "pass"] = False
            if corners["accepted"].all() and reference["accepted"]:
                prediction = interpolate(cell, *point)
                for key in OUTPUTS:
                    holdout.loc[point, f"predicted_{key}"] = prediction[key]
                flow_pass = all(
                    abs(prediction[key] - reference[key])
                    <= max(POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
                           POSITIVE_FLOW_RELATIVE_TOLERANCE * reference[key])
                    for key in OUTPUTS[:2]
                )
                point_pass = flow_pass and (
                    abs(prediction[OUTPUTS[2]] - reference[OUTPUTS[2]])
                    <= PRESSURE_MAE_TOLERANCE_BAR
                )
                holdout.loc[point, "pass"] = point_pass
                passed &= point_pass
            else:
                passed = False
        for point in points:
            holdout.loc[point, "cell_released"] = passed
        if passed:
            cells.append(cell)

    feed = holdout.index.get_level_values(KEYS[0])
    pressure = holdout.index.get_level_values(KEYS[1])
    # Planning proxy only: invert the same uncapped prescription as the earlier sweep.
    holdout["nominal_power_proxy_kw"] = feed * pressure / (10 * ro_runner.DEFAULT_PUMP_EFFICIENCY)
    holdout.to_csv(output / "holdout_comparison.csv")
    artifact = {"format": FORMAT, "membrane_area_m2": AREA_M2, "cells": cells}
    write_json(output / "offline_hydraulic_surrogate.json", artifact)
    bands = {}
    for lo, hi in ((20, 32), (32, 50)):
        power = holdout["nominal_power_proxy_kw"]
        in_band = power.ge(lo) & (power.lt(hi) if hi == 32 else power.le(hi))
        bands[f"{lo}-{hi}"] = {
            "reserved": int(in_band.sum()),
            "reference_checked": int((in_band & holdout["accepted"]).sum()),
            "inside_released_cells": int((in_band & holdout["cell_released"].eq(True)).sum()),
        }
    released = holdout[holdout["cell_released"].eq(True)]
    summary = {
        "training_checked": int(train["accepted"].sum()),
        "training_total": len(train),
        "holdout_checked": int(holdout["accepted"].sum()),
        "holdout_total": len(holdout),
        "released_cells": len(cells),
        "total_cells": len(grid),
        "released_holdout_mae": {
            key: float(np.mean(abs(released[key] - released[f"predicted_{key}"])))
            for key in OUTPUTS
        } if cells else None,
        "nominal_power_proxy_bands_kw": bands,
    }
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ro_hydraulic_surrogate")
    args = parser.parse_args()
    summary = build(args.output_dir, get_solver(options=SOLVER_OPTIONS.copy()))
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["released_cells"] else 1)
