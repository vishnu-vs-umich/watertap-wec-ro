"""Generate a checked 700 m2 reference and evaluate an offline RO candidate."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validate_ro_surrogate import (
    FLUX_RESIDUAL_ABSOLUTE_TOLERANCE_KG_M2_S,
    FLUX_RESIDUAL_RELATIVE_TOLERANCE,
    POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
    POSITIVE_FLOW_RELATIVE_TOLERANCE,
    PRESSURE_MAE_TOLERANCE_BAR,
    PRESSURE_P95_TOLERANCE_BAR,
    RECOVERY_MAE_TOLERANCE,
    _sha256,
    evaluate_surrogate,
    production_class,
    ro_runner,
    run_watertap_point,
)
from watertap_contrib.wec_ro.simulation.checked_ro_surrogate import CANDIDATE_FORMAT, ROCandidate

AREA_M2 = 700.0
SOLVER_OPTIONS = {"tol": 1e-10, "constr_viol_tol": 1e-12, "max_iter": 2000}
OUTPUTS = ("pressure_bar", "permeate_m3_h", "recovery", "specific_energy_kwh_m3")


def power_splits(*, check_pressure_cap: bool = False) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(108.0, 159.375, 43)
    training = grid[::2]
    holdout = np.sort(np.append(grid[1::2], 108.25))
    if check_pressure_cap:
        training = np.append(training, 160.25)
        holdout = np.append(holdout, [159.5, 159.75, 160.0])
    return training, holdout


def fit_candidate(training: pd.DataFrame) -> ROCandidate:
    rows = training.sort_values("p_pump_kw")
    volumes = rows["feed_volume_m3_h"].to_numpy(dtype=float)
    if not np.allclose(volumes, volumes[0], rtol=1e-9, atol=0):
        raise ValueError("Expected fixed WaterTAP feed volume across training rows.")
    return ROCandidate(
        membrane_area_m2=AREA_M2,
        pump_efficiency=ro_runner.DEFAULT_PUMP_EFFICIENCY,
        feed_mass_kg_s=ro_runner.DESIGN_FEED_FLOW_KG_S,
        pressure_cap_bar=ro_runner.MAX_FEED_PRESSURE_BAR,
        feed_volume_m3_h=float(volumes[0]),
        pump_knots_kw=rows["p_pump_kw"].tolist(),
        water_equivalent_flow_m3_h=rows["permeate_m3_h"].tolist(),
        permeate_volume_m3_h=rows["permeate_volume_m3_h"].tolist(),
    )


def collect_reference(powers: np.ndarray, split: str) -> pd.DataFrame:
    from watertap.core.solvers import get_solver

    solver = get_solver(options=SOLVER_OPTIONS.copy())
    seed = None
    last_power = None
    rows = []
    for power in reversed(powers):
        power = float(power)
        result, next_seed = run_watertap_point(
            power,
            AREA_M2,
            ro_runner.DEFAULT_PUMP_EFFICIENCY,
            solver,
            initial_values=seed,
            warm_start_source_pump_kw=last_power,
            checked_reference=True,
        )
        if seed is not None and result["water_tap_status"] == "solver_failure":
            failed_attempt = {
                key: result.get(key)
                for key in (
                    "water_tap_status",
                    "warm_start_source_pump_kw",
                    "termination_condition",
                    "error_message",
                    "error_traceback",
                )
            }
            result, next_seed = run_watertap_point(
                power,
                AREA_M2,
                ro_runner.DEFAULT_PUMP_EFFICIENCY,
                solver,
                checked_reference=True,
            )
            result["failed_continuation_attempt"] = json.dumps(failed_attempt)
        rows.append(
            {"split": split, "p_pump_kw": power, "membrane_area_m2": AREA_M2, **result}
        )
        print(f"{split} {power:.6f} kW: {result['water_tap_status']}", flush=True)
        if next_seed is not None:
            seed, last_power = next_seed, power
    return pd.DataFrame(rows).sort_values("p_pump_kw")


def metrics(rows: pd.DataFrame, prefix: str) -> dict:
    errors = {
        column: (rows[f"{prefix}_{column}"] - rows[column]).abs() for column in OUTPUTS
    }
    flow_tolerance = np.maximum(
        POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
        POSITIVE_FLOW_RELATIVE_TOLERANCE * rows["permeate_m3_h"],
    )
    return {
        **{
            f"{column}_mae": float(error.mean()) if np.isfinite(error).all() else None
            for column, error in errors.items()
        },
        "pressure_p95_bar": float(errors["pressure_bar"].quantile(0.95)),
        "flow_max_error_m3_h": float(errors["permeate_m3_h"].max()),
        "positive_flow_pass_fraction": float(
            (errors["permeate_m3_h"] <= flow_tolerance).mean()
        ),
        "production_class_agreement": float(
            (
                rows[f"{prefix}_permeate_m3_h"].map(production_class)
                == rows["permeate_m3_h"].map(production_class)
            ).mean()
        ),
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def build(output: Path, *, check_pressure_cap: bool = False) -> None:
    output.mkdir(parents=True)
    train_powers, holdout_powers = power_splits(check_pressure_cap=check_pressure_cap)
    write_json(
        output / "reference_metadata.json",
        {
            "model": "WaterTAP ReverseOsmosis0D, original bounds",
            "package_versions": {
                package: version(package)
                for package in ("watertap", "idaes-pse", "pyomo")
            },
            "membrane_area_m2": AREA_M2,
            "pump_powers_kw": {
                "training": train_powers.tolist(),
                "holdout": holdout_powers.tolist(),
            },
            "solver": "WaterTAP default IPOPT wrapper",
            "solver_options": SOLVER_OPTIONS,
            "continuation": (
                "Independent descending sweeps; each starts cold. A failed continuation "
                "solve is retried once from cold initialization at the same tolerances."
            ),
            "reference_checks": {
                "flux_residual_absolute_kg_m2_s": FLUX_RESIDUAL_ABSOLUTE_TOLERANCE_KG_M2_S,
                "flux_residual_relative": FLUX_RESIDUAL_RELATIVE_TOLERANCE,
                "constraint_and_bound_scan_absolute_in_stored_units": 1e-7,
            },
            "transport": {
                "water_permeability_m_pa_s": ro_runner.DEFAULT_A_COMP,
                "salt_permeability_m_s": ro_runner.DEFAULT_B_COMP,
                "channel_height_m": ro_runner.DEFAULT_CHANNEL_HEIGHT_M,
                "spacer_porosity": ro_runner.DEFAULT_SPACER_POROSITY,
                "membrane_length_m": ro_runner.DEFAULT_MEMBRANE_LENGTH_M,
                "concentration_polarization_mass_transfer_pressure_drop": "calculated",
            },
            "flow_definitions": {
                "permeate_m3_h": "H2O mass flow times 3.6, matching existing runtime units",
                "permeate_volume_m3_h": "True mixed-permeate volumetric flow; used for recovery",
                "specific_energy_kwh_m3": "Shaft kW divided by H2O-equivalent m3/h",
            },
            "product_quality": "NaCl report only; no product-quality approval.",
        },
    )
    train = collect_reference(train_powers, "training")
    train_path = output / "training_reference.csv"
    train.to_csv(train_path, index=False)
    holdout = collect_reference(holdout_powers, "holdout")
    holdout.to_csv(output / "holdout_reference.csv", index=False)
    for split, frame in (("training", train), ("holdout", holdout)):
        rejected = frame.loc[
            frame["water_tap_status"].ne("successful_production"), "p_pump_kw"
        ].tolist()
        if rejected:
            raise RuntimeError(
                f"Unchecked {split} points: {rejected}; inspect {output}."
            )

    artifact = output / "ro_candidate.json"
    write_json(
        artifact,
        {
            "format": CANDIDATE_FORMAT,
            "training_csv_sha256": _sha256(train_path),
            "parameters": asdict(fit_candidate(train)),
        },
    )
    candidate = ROCandidate(
        **json.loads(artifact.read_text(encoding="utf-8"))["parameters"]
    )
    for prefix, evaluate in (
        ("candidate", candidate.evaluate),
        ("production", evaluate_surrogate),
    ):
        estimates = pd.DataFrame(
            [evaluate(power, AREA_M2) for power in holdout["p_pump_kw"]],
            index=holdout.index,
        )
        if (
            prefix == "candidate"
            and not np.isfinite(estimates[list(OUTPUTS)]).all().all()
        ):
            raise ValueError("Candidate returned non-finite holdout predictions.")
        holdout = pd.concat([holdout, estimates.add_prefix(f"{prefix}_")], axis=1)
    holdout.to_csv(output / "holdout_comparison.csv", index=False)
    candidate_metrics = metrics(holdout, "candidate")
    checks = {
        "at_least_20_holdout_points": len(holdout) >= 20,
        "pressure_mae": candidate_metrics["pressure_bar_mae"]
        <= PRESSURE_MAE_TOLERANCE_BAR,
        "pressure_p95": candidate_metrics["pressure_p95_bar"]
        <= PRESSURE_P95_TOLERANCE_BAR,
        "positive_flow_tolerance": candidate_metrics["positive_flow_pass_fraction"]
        >= 0.95,
        "production_class_agreement": candidate_metrics["production_class_agreement"]
        >= 0.95,
        "recovery_mae": candidate_metrics["recovery_mae"] <= RECOVERY_MAE_TOLERANCE,
    }
    if check_pressure_cap:
        capped = holdout.loc[holdout["p_pump_kw"].gt(159.375)]
        checks["pressure_cap_holdout"] = (
            len(capped) == 3
            and np.allclose(
                capped["pressure_bar"],
                ro_runner.MAX_FEED_PRESSURE_BAR,
                atol=1e-8,
                rtol=0,
            )
            and bool(
                (capped["candidate_permeate_m3_h"] - capped["permeate_m3_h"])
                .abs()
                .le(POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H)
                .all()
            )
        )
    summary = {
        "training_points": len(train),
        "holdout_points": len(holdout),
        "candidate": candidate_metrics,
        "production_baseline_same_holdout": metrics(holdout, "production"),
        "positive_region_checks": checks,
        "passed_positive_region_checks": all(checks.values()),
        "near_zero_and_false_positive_checks": "Not evaluated: no such reference cases.",
        "scope": "Numerical WaterTAP agreement only; no runtime integration or physical validation.",
    }
    write_json(output / "holdout_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError(
            f"Candidate did not pass the positive-region checks; see {output}."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "ro_candidate_700m2",
        help="New directory for offline candidate and validation; must not exist.",
    )
    parser.add_argument(
        "--check-pressure-cap",
        action="store_true",
        help="Extend the offline candidate to 160.25 kW and independently check 160 kW.",
    )
    args = parser.parse_args()
    build(args.output_dir, check_pressure_cap=args.check_pressure_cap)
