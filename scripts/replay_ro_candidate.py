"""Compare offline RO candidates on an unchanged, timestamped pump trace."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_ro_candidate import ROCandidate, write_json
from scripts.validate_ro_surrogate import _sha256, evaluate_surrogate


def read_intervals(path: Path) -> pd.DataFrame:
    trace = pd.read_csv(path, usecols=["time_s", "p_pump_kw", "pump_on"])
    trace = trace.apply(pd.to_numeric)
    dt = trace["time_s"].shift(-1) - trace["time_s"]
    if (
        len(trace) < 2
        or not np.isfinite(trace).all().all()
        or not dt.iloc[:-1].gt(0).all()
        or not trace["pump_on"].isin([0, 1]).all()
        or not trace["p_pump_kw"].ge(0).all()
    ):
        raise ValueError(
            "Expected one finite, increasing trace with nonnegative kW and 0/1 pump state."
        )
    return trace.iloc[:-1].assign(dt_s=dt.iloc[:-1])


def replay(intervals, candidate, production):
    power = intervals["p_pump_kw"]
    on = intervals["pump_on"].eq(1)
    lo, hi = candidate.pump_knots_kw[0], candidate.pump_knots_kw[-1]
    regions = {
        "pump_off": ~on,
        "below_range": on & power.lt(lo),
        "in_range": on & power.between(lo, hi),
        "above_range": on & power.gt(hi),
    }
    shaft_energy = power * intervals["dt_s"] / 3600
    coverage = {
        region: {
            "seconds": float(intervals.loc[mask, "dt_s"].sum()),
            "shaft_kwh": float(shaft_energy[mask].sum()),
        }
        for region, mask in regions.items()
    }
    support = regions["in_range"]
    on_seconds = float(intervals.loc[on, "dt_s"].sum())
    on_energy = float(shaft_energy[on].sum())
    in_seconds = coverage["in_range"]["seconds"]
    in_energy = coverage["in_range"]["shaft_kwh"]
    by_power = intervals.loc[support].groupby("p_pump_kw")["dt_s"].sum() / 3600
    estimates = {}
    for label, evaluate in (
        ("candidate", candidate.evaluate),
        ("production", production),
    ):
        water = 0.0
        pressure_hours = 0.0
        for pump_kw, hours in by_power.items():
            prediction = evaluate(pump_kw, candidate.membrane_area_m2)
            flow = prediction["permeate_m3_h"]
            pressure = prediction["pressure_bar"]
            if not np.isfinite([flow, pressure]).all():
                raise ValueError(f"Non-finite {label} replay result at {pump_kw} kW.")
            water += hours * flow
            pressure_hours += hours * pressure
        estimates[label] = {
            "water_equivalent_subtotal_m3": water if in_seconds else None,
            "shaft_energy_per_water_kwh_m3": in_energy / water if water > 0 else None,
            "mean_ro_inlet_pressure_bar": (
                pressure_hours / (in_seconds / 3600) if in_seconds else None
            ),
        }
    return {
        "candidate_power_range_kw": [lo, hi],
        "membrane_area_m2": candidate.membrane_area_m2,
        "coverage": coverage,
        "run_time_fraction_supported": in_seconds / intervals["dt_s"].sum(),
        "pump_on_time_fraction_supported": (
            in_seconds / on_seconds if on_seconds else None
        ),
        "pump_on_energy_fraction_supported": (
            in_energy / on_energy if on_energy else None
        ),
        "in_range_only": estimates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    intervals = read_intervals(args.trace)
    comparisons = []
    for artifact in args.candidates:
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        candidate = ROCandidate(**payload["parameters"])
        comparisons.append(
            {
                "candidate_sha256": _sha256(artifact),
                **replay(intervals, candidate, evaluate_surrogate),
            }
        )
    write_json(
        args.output,
        {
            "trace_sha256": _sha256(args.trace),
            "interval_convention": "Left sample applies until next timestamp.",
            "comparisons": comparisons,
        },
    )


if __name__ == "__main__":
    main()
