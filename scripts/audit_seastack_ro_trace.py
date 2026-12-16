"""Audit the low-power RO assumptions and export a matched accumulator trace."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_ro_candidate import ROCandidate, write_json
from scripts.replay_ro_candidate import read_intervals, replay
from scripts.validate_ro_surrogate import (
    _sha256,
    evaluate_surrogate,
    reference_feed_pressure_bar,
)

MATCH_COLUMNS = (
    "time_s",
    "p_pump_kw",
    "pressure_bar",
    "water_m3_h",
    "recovery",
    "omega_rad_s",
)


def audit_low_power(frame, candidate):
    dt = frame["time_s"].shift(-1) - frame["time_s"]
    if (
        len(frame) < 2
        or not np.isfinite(frame[list(MATCH_COLUMNS)]).all().all()
        or not dt.iloc[:-1].gt(0).all()
        or frame["p_pump_kw"].lt(0).any()
    ):
        raise ValueError(
            "Expected finite diagnostics, nonnegative power and increasing timestamps."
        )
    frame = frame.iloc[:-1]
    dt = dt.iloc[:-1]
    power = frame["p_pump_kw"]
    low = power.gt(0) & power.lt(candidate.pump_knots_kw[0])
    defined = low & frame["recovery"].gt(0) & frame["water_m3_h"].gt(0)
    proxy_l_s = frame.loc[defined, "water_m3_h"] / frame.loc[defined, "recovery"] / 3.6
    inlet_pressure = power[low].map(
        lambda kw: reference_feed_pressure_bar(
            kw,
            candidate.pump_efficiency,
            candidate.feed_mass_kg_s,
            candidate.pressure_cap_bar,
        )
    )
    old_pressure = frame.loc[low, "pressure_bar"]
    low_seconds = float(dt[low].sum())
    return {
        "low_power_delivered_seconds": low_seconds,
        "surrogate_zero_pressure_seconds": float(
            dt[low & frame["pressure_bar"].eq(0)].sum()
        ),
        "surrogate_feed_proxy_available_seconds": float(dt[defined].sum()),
        "surrogate_feed_proxy_median_l_s": (
            float(proxy_l_s.median()) if defined.any() else None
        ),
        "watertap_fixed_feed_pressure_range_bar": (
            [float(inlet_pressure.min()), float(inlet_pressure.max())]
            if low_seconds
            else None
        ),
        "surrogate_pressure_range_bar": (
            [float(old_pressure.min()), float(old_pressure.max())]
            if low_seconds
            else None
        ),
        "pressure_mae_bar": (
            float(((inlet_pressure - old_pressure).abs() * dt[low]).sum() / low_seconds)
            if low_seconds
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_trace", type=Path)
    parser.add_argument("baseline_diagnostics", type=Path)
    parser.add_argument("matched_baseline_diagnostics", type=Path)
    parser.add_argument("accumulator_diagnostics", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    baseline = pd.read_csv(args.baseline_diagnostics)
    matched = pd.read_csv(args.matched_baseline_diagnostics)
    accumulator = pd.read_csv(args.accumulator_diagnostics)
    pd.testing.assert_frame_equal(
        baseline[list(MATCH_COLUMNS)], matched[list(MATCH_COLUMNS)], check_exact=True
    )
    if not accumulator["time_s"].equals(matched["time_s"]):
        raise ValueError(
            "Accumulator and reference runs do not have identical timestamps."
        )
    intervals = read_intervals(args.baseline_trace)
    pd.testing.assert_frame_equal(
        intervals[["time_s", "p_pump_kw"]],
        baseline[["time_s", "p_pump_kw"]].iloc[:-1],
        check_exact=True,
        check_dtype=False,
    )
    candidate = ROCandidate(
        **json.loads(args.candidate.read_text(encoding="utf-8"))["parameters"]
    )
    baseline_audit = audit_low_power(baseline, candidate)
    accumulator_audit = audit_low_power(accumulator, candidate)
    args.output_dir.mkdir(parents=True)
    trace_path = args.output_dir / "accumulator_trace.csv"
    accumulator[["time_s", "p_pump_kw"]].assign(
        pump_on=accumulator["p_pump_kw"].gt(0).astype(int)
    ).to_csv(trace_path, index=False)

    write_json(
        args.output_dir / "assumption_audit.json",
        {
            "baseline_trace_sha256": _sha256(args.baseline_trace),
            "accumulator_diagnostics_sha256": _sha256(args.accumulator_diagnostics),
            "candidate_sha256": _sha256(args.candidate),
            "exact_baseline_match_columns": list(MATCH_COLUMNS),
            "accumulator_pump_on_definition": "Positive delivered pump power; no controller flag in this export.",
            "watertap_mass_flow_kg_s": candidate.feed_mass_kg_s,
            "watertap_feed_volume_l_s": candidate.feed_volume_m3_h / 3.6,
            "surrogate_feed_proxy_definition": (
                "Water-equivalent permeate / volumetric recovery, only when both "
                "are positive. Not measured feed or proof of the fixed-feed assumption."
            ),
            "baseline_low_power": baseline_audit,
            "accumulator_low_power": accumulator_audit,
            "baseline_replay": replay(intervals, candidate, evaluate_surrogate),
            "accumulator_replay": replay(
                read_intervals(trace_path), candidate, evaluate_surrogate
            ),
        },
    )


if __name__ == "__main__":
    main()
