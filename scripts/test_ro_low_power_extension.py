"""Evaluate a narrow offline RO extension against reserved WaterTAP holdouts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_ro_candidate import OUTPUTS, collect_reference, metrics, write_json
from scripts.validate_ro_surrogate import (
    ARTIFACTS,
    PRESSURE_MAE_TOLERANCE_BAR,
    PRESSURE_P95_TOLERANCE_BAR,
    RECOVERY_MAE_TOLERANCE,
    ROOT,
    _sha256,
)
from watertap_contrib.wec_ro.simulation.checked_ro_surrogate import ROCandidate

ANCHOR_KW = 108.0
TRAINING_KW = (107.05, 107.5, 107.8)
HOLDOUT_KW = tuple((1070600 + 460 * i) / 10000 for i in range(21))


def evaluate_extension(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    active_path = ROOT / "results" / "ro_candidate_700m2_cap" / "ro_candidate.json"
    active = ROCandidate.load(active_path)
    write_json(
        output / "split.json",
        {
            "training_kw": TRAINING_KW,
            "holdout_kw": HOLDOUT_KW,
            "continuation_anchor_kw": ANCHOR_KW,
            "active_artifact_sha256": _sha256(active_path),
        },
    )
    training = collect_reference(np.array([*TRAINING_KW, ANCHOR_KW]), "training")
    training.to_csv(output / "training_reference.csv", index=False)
    holdout = collect_reference(np.array([*HOLDOUT_KW, ANCHOR_KW]), "holdout")
    holdout.to_csv(output / "holdout_reference.csv", index=False)

    summary = {
        "scope": "Offline numerical agreement with WaterTAP 0D at 700 m2, original bounds",
        "extension_kw": [TRAINING_KW[0], ANCHOR_KW],
        "holdout_points": len(HOLDOUT_KW),
        "holdout_checked": int(
            (
                holdout["p_pump_kw"].lt(ANCHOR_KW)
                & holdout["water_tap_status"].eq("successful_production")
            ).sum()
        ),
        "passed": False,
    }
    if not all(
        frame["water_tap_status"].eq("successful_production").all()
        and frame["reference_scan_status"].eq("passed").all()
        for frame in (training, holdout)
    ):
        summary["failure"] = "At least one reserved reference or anchor was not checked."
        write_json(output / "summary.json", summary)
        return summary

    for frame in (training, holdout):
        anchor = frame.loc[frame["p_pump_kw"].eq(ANCHOR_KW)].iloc[0]
        if not all(
            np.isclose(anchor[key], value, atol=1e-8, rtol=0)
            for key, value in active.evaluate(ANCHOR_KW, active.membrane_area_m2).items()
        ):
            summary["failure"] = "The independently solved 108 kW anchor differs from production."
            write_json(output / "summary.json", summary)
            return summary

    lower = training.loc[training["p_pump_kw"].lt(ANCHOR_KW)]
    if not np.allclose(lower["feed_volume_m3_h"], active.feed_volume_m3_h, rtol=1e-9):
        raise ValueError("Extension reference feed volume differs from the active model.")
    anchor_index = active.pump_knots_kw.index(ANCHOR_KW)
    candidate = replace(
        active,
        pump_knots_kw=[*TRAINING_KW, *active.pump_knots_kw[anchor_index:]],
        water_equivalent_flow_m3_h=[
            *lower["permeate_m3_h"], *active.water_equivalent_flow_m3_h[anchor_index:]
        ],
        permeate_volume_m3_h=[
            *lower["permeate_volume_m3_h"], *active.permeate_volume_m3_h[anchor_index:]
        ],
    )
    comparison = holdout.loc[holdout["p_pump_kw"].lt(ANCHOR_KW)].copy()
    for prefix, predict in (
        ("candidate", candidate.evaluate),
        ("legacy", ARTIFACTS.eval_legacy_ro),
    ):
        estimates = pd.DataFrame(
            [predict(power, active.membrane_area_m2) for power in comparison["p_pump_kw"]],
            index=comparison.index,
        )
        comparison = comparison.join(estimates.add_prefix(f"{prefix}_"))
    comparison.to_csv(output / "comparison.csv", index=False)
    score = metrics(comparison, "candidate")
    checks = {
        "at_least_20_holdouts": len(comparison) >= 20,
        "finite_candidate_outputs": bool(
            np.isfinite(comparison[[f"candidate_{key}" for key in OUTPUTS]]).all().all()
        ),
        "flow_tolerance": score["positive_flow_pass_fraction"] >= 0.95,
        "pressure_mae": score["pressure_bar_mae"] <= PRESSURE_MAE_TOLERANCE_BAR,
        "pressure_p95": score["pressure_p95_bar"] <= PRESSURE_P95_TOLERANCE_BAR,
        "recovery_mae": score["recovery_mae"] <= RECOVERY_MAE_TOLERANCE,
        "production_class": score["production_class_agreement"] >= 0.95,
    }
    summary.update(
        candidate=score,
        legacy=metrics(comparison, "legacy"),
        checks=checks,
        passed=all(checks.values()),
    )
    if summary["passed"]:
        write_json(
            output / "offline_extension.json",
            {
                "format": "offline_ro_low_power_extension_v1",
                "parameters": asdict(candidate),
            },
        )
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "ro_candidate_700m2_low_extension"
    )
    result = evaluate_extension(parser.parse_args().output_dir)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
