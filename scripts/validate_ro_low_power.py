"""Check the active RO runtime below 108 kW against unmodified WaterTAP 0D."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.build_ro_candidate import AREA_M2, collect_reference, write_json
from scripts.validate_ro_surrogate import (
    ARTIFACTS,
    POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
    POSITIVE_FLOW_RELATIVE_TOLERANCE,
    PRESSURE_MAE_TOLERANCE_BAR,
    PRESSURE_P95_TOLERANCE_BAR,
    ROOT,
    _sha256,
)

ANCHOR_KW = 108.0
POWERS_KW = (
    20, 25, 30, 32, 35, 40, 45, 50, 55, 59, 60, 65, 70, 75, 80, 85,
    90, 95, 100, 103, 105, 106, 106.5, 106.8, 107, 107.025, 107.05,
    107.15, 107.35, 107.65, 107.85, 107.99, ANCHOR_KW,
)


def validate(output: Path) -> None:
    rows = collect_reference(np.asarray(POWERS_KW), "low_power_validation")
    rows["is_anchor"] = rows["p_pump_kw"].eq(ANCHOR_KW)
    rows["reference_accepted"] = rows.get(
        "reference_scan_status", rows["water_tap_status"]
    ).eq("passed")
    # Extraction can precede a failed residual check; never score rejected outputs.
    accepted = rows["reference_accepted"]
    for column in (
        "permeate_m3_h", "permeate_volume_m3_h", "pressure_bar",
        "feed_outlet_pressure_bar", "recovery", "specific_energy_kwh_m3",
    ):
        rows[column] = rows[column].where(accepted) if column in rows else np.nan

    evaluations = [
        ARTIFACTS.eval_ro_with_source(power, AREA_M2) for power in rows["p_pump_kw"]
    ]
    rows["runtime_source"] = [source for _, source in evaluations]
    for column in ("permeate_m3_h", "pressure_bar"):
        rows[f"runtime_{column}"] = [values[column] for values, _ in evaluations]
        rows[f"absolute_error_{column}"] = (
            rows[f"runtime_{column}"] - rows[column]
        ).abs()

    anchor_passed = bool(rows.loc[rows["is_anchor"], "reference_accepted"].item())
    low = rows.loc[~rows["is_anchor"]]
    scored = low.loc[low["reference_accepted"]]
    summary = {
        "membrane_area_m2": AREA_M2,
        "reference": "WaterTAP 0D, original bounds and fixed design feed",
        "scope": "sampled pump-on inputs from 20 kW to below 108 kW",
        "sample_count": len(low),
        "anchor_passed": anchor_passed,
        "checked_count": len(scored),
        "unresolved_count": len(low) - len(scored),
        "lowest_checked_power_kw": None,
        "water_tap_status_counts": low["water_tap_status"].value_counts().to_dict(),
        "legacy_artifact_sha256": _sha256(ARTIFACTS.ro_surrogate),
        "checked_artifact_sha256": _sha256(ARTIFACTS.checked_ro_surrogate),
        "permeate_mae_m3_h": None,
        "positive_flow_pass_count": None,
        "pressure_mae_bar": None,
        "pressure_p95_bar": None,
        "sampled_range_passed": False,
    }
    if not scored.empty:
        flow_error = scored["absolute_error_permeate_m3_h"]
        pressure_error = scored["absolute_error_pressure_bar"]
        flow_passes = (
            flow_error <= np.maximum(
                POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
                POSITIVE_FLOW_RELATIVE_TOLERANCE * scored["permeate_m3_h"],
            )
        )
        summary.update(
            lowest_checked_power_kw=float(scored["p_pump_kw"].min()),
            permeate_mae_m3_h=float(flow_error.mean()),
            positive_flow_pass_count=int(flow_passes.sum()),
            pressure_mae_bar=float(pressure_error.mean()),
            pressure_p95_bar=float(pressure_error.quantile(0.95)),
            sampled_range_passed=bool(
                anchor_passed and len(scored) == len(low)
                and flow_passes.mean() >= 0.95
                and pressure_error.mean() <= PRESSURE_MAE_TOLERANCE_BAR
                and pressure_error.quantile(0.95) <= PRESSURE_P95_TOLERANCE_BAR
            ),
        )

    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "comparison.csv", index=False)
    write_json(output / "summary.json", summary)
    if not anchor_passed:
        raise RuntimeError(f"The 108 kW WaterTAP anchor failed; see {output / 'comparison.csv'}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "ro_low_power_validation"
    )
    validate(parser.parse_args().output_dir)
