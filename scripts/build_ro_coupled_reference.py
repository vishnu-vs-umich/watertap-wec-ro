"""Solve a single pump/valve policy jointly with the WaterTAP membrane model."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import numpy as np
from idaes.core.util.scaling import constraint_scaling_transform
from pyomo.environ import Constraint, value
from watertap.core.solvers import get_solver

from scripts.build_ro_candidate import AREA_M2, SOLVER_OPTIONS, metrics, write_json
from scripts.replay_ro_hydraulic_setup import AMBIENT_BAR, NOMINAL_POWER_KW, Setup
from scripts.validate_ro_surrogate import (
    ROOT,
    POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
    POSITIVE_FLOW_RELATIVE_TOLERANCE,
    PRESSURE_MAE_TOLERANCE_BAR,
    PRESSURE_P95_TOLERANCE_BAR,
    RECOVERY_MAE_TOLERANCE,
    _build_hydraulic_model,
    _solve_watertap_model,
    _sha256,
    ro_runner,
)
from watertap_contrib.wec_ro.simulation.coupled_ro_surrogate import FORMAT, OUTPUTS, evaluate_curve

MIN_POWER_KW = 20.0
POWER_TOL_KW = 1e-5
VALVE_TOL_BAR = 1e-5
STEP_KW = 2.0
INTERPOLATED_POWER_TOL_KW = 0.1
INTERPOLATED_VALVE_TOL_BAR = 0.1


def close_nominal_valve(setup, solver):
    model, settings = _build_hydraulic_model(
        AREA_M2, setup.nominal_feed_kg_s, setup.nominal_inlet_bar_abs
    )
    _, seed = _solve_watertap_model(model, settings, solver, None, checked_reference=True)
    if seed is None:
        raise RuntimeError("Could not reproduce the nominal WaterTAP sizing point.")
    outlet = model.fs.unit.feed_side.properties_out[0]
    flow = 3600 * value(outlet.flow_vol_phase["Liq"])
    return replace(
        setup, valve_coefficient=(value(outlet.pressure) / 1e5 - AMBIENT_BAR) / flow**2
    )


def solve_point(setup, solver, power, seed, *, outlet_floor=None):
    guess = setup.operating_point(power)
    model, settings = _build_hydraulic_model(
        AREA_M2, guess["feed_kg_s"], guess["inlet_bar_abs"]
    )
    unit = model.fs.unit
    inlet = unit.feed_side.properties_in[0]
    outlet = unit.feed_side.properties_out[0]
    water = unit.inlet.flow_mass_phase_comp[0, "Liq", "H2O"]
    salt = unit.inlet.flow_mass_phase_comp[0, "Liq", "NaCl"]
    pressure = unit.inlet.pressure[0]
    if outlet_floor is not None:
        unit.flux_mass_phase_comp[0, 1, "Liq", "H2O"].setlb(outlet_floor)
        settings["outlet_water_flux_lower_bound_kg_m2_s"] = outlet_floor
    salinity = settings["feed_salinity_g_per_l"] / 1000
    if seed is None:
        reference, seed = _solve_watertap_model(
            model, settings, solver, None, checked_reference=True
        )
        if seed is None:
            return reference, None
        seed.update({v.name: value(v) for v in (water, salt, pressure)})
    for variable in (water, salt, pressure):
        variable.unfix()

    feed_m3_h = 3600 * inlet.flow_vol_phase["Liq"]
    retentate_m3_h = 3600 * outlet.flow_vol_phase["Liq"]
    power_kw = feed_m3_h * (pressure / 1e5 - AMBIENT_BAR) / (36 * setup.pump_efficiency)
    valve_residual = (
        outlet.pressure / 1e5 - AMBIENT_BAR - setup.valve_coefficient * retentate_m3_h**2
    )
    model.feed_salinity = Constraint(expr=salt == salinity * (water + salt))
    model.pump_power = Constraint(expr=power_kw == power)
    model.retentate_valve = Constraint(expr=valve_residual == 0)
    constraint_scaling_transform(model.pump_power, 1 / NOMINAL_POWER_KW)
    constraint_scaling_transform(model.retentate_valve, 1 / setup.nominal_inlet_bar_abs)
    result, next_seed = _solve_watertap_model(
        model, {"outlet_water_flux_lower_bound_kg_m2_s": settings["outlet_water_flux_lower_bound_kg_m2_s"]},
        solver, seed, checked_reference=True, pump_kw=power
    )
    if next_seed is None:
        return result, None

    power_error = value(power_kw) - power
    valve_error = value(valve_residual)
    accepted = (
        abs(power_error) <= POWER_TOL_KW
        and abs(valve_error) <= VALVE_TOL_BAR
        and AMBIENT_BAR < value(pressure) / 1e5 <= setup.nominal_inlet_bar_abs + VALVE_TOL_BAR
        and 0 < value(feed_m3_h) <= setup.nominal_feed_m3_h + 1e-6
        and result["net_driving_pressure_x1_bar"] > 0
    )
    result.update(
        feed_mass_flow_kg_s=value(water + salt),
        retentate_volume_m3_h=value(retentate_m3_h),
        shaft_power_residual_kw=power_error,
        valve_residual_bar=valve_error,
    )
    if not accepted:
        result["water_tap_status"] = "coupled_acceptance_failure"
        result["error_message"] = "Coupled power, valve, pressure, or speed limit exceeded."
    return result, next_seed if accepted else None


def sweep(setup, solver, powers, *, outlet_floor=None, anchor=None):
    seed = None
    last_power = None
    if anchor is not None:
        _, seed = solve_point(setup, solver, anchor, None, outlet_floor=outlet_floor)
        if seed is None:
            raise RuntimeError("Could not initialize the independent holdout sweep.")
        last_power = anchor
    rows = []
    for power in powers:
        result, updated = solve_point(setup, solver, power, seed, outlet_floor=outlet_floor)
        if updated is None and last_power is not None:
            failures = [result]
            mid = (power + last_power) / 2
            _, mid_seed = solve_point(setup, solver, mid, seed, outlet_floor=outlet_floor)
            if mid_seed is not None:
                result, updated = solve_point(
                    setup, solver, power, mid_seed, outlet_floor=outlet_floor
                )
                if updated is None:
                    failures.append(result)
            if updated is None:
                result, updated = solve_point(setup, solver, power, None, outlet_floor=outlet_floor)
            result["failed_continuation_statuses"] = "; ".join(
                attempt["water_tap_status"] + ": " + attempt["error_message"]
                for attempt in failures
            )
        rows.append({"p_pump_kw": power, **result, "accepted": updated is not None})
        print(f"{power:.3f} kW: {result['water_tap_status']}", flush=True)
        if updated is not None:
            seed = updated
            last_power = power
    frame = pd.DataFrame(rows)
    for key in (
        "permeate_m3_h", "permeate_volume_m3_h", "pressure_bar", "recovery",
        "feed_volume_m3_h", "retentate_volume_m3_h", "feed_outlet_pressure_bar",
        "specific_energy_kwh_m3",
    ):
        if key in frame:
            frame[key] = frame[key].where(frame["accepted"])
    return frame


def evaluate(artifact, power):
    knots = artifact["pump_knots_kw"]
    if artifact["format"] != FORMAT or not knots[0] <= power <= knots[-1]:
        raise ValueError("Power or format outside the offline coupled surrogate envelope.")
    return evaluate_curve(knots, artifact, power)


def balance_errors(prediction, setup, power):
    required_power = (
        prediction["feed_volume_m3_h"] * (prediction["pressure_bar"] - AMBIENT_BAR)
        / (36 * setup.pump_efficiency)
    )
    valve_pressure = (
        AMBIENT_BAR + setup.valve_coefficient * prediction["retentate_volume_m3_h"] ** 2
    )
    return abs(required_power - power), abs(prediction["feed_outlet_pressure_bar"] - valve_pressure)


def replay(artifact, setup, run_dir):
    cases = {}
    for case in ("without_accumulator", "with_accumulator"):
        path = run_dir / case / "outputs" / "oswec_ro_pto_diagnostics.csv"
        trace = pd.read_csv(path, usecols=["time_s", "p_pump_kw"])
        dt = np.diff(trace["time_s"])
        power = trace["p_pump_kw"].to_numpy()[:-1]
        if (
            not len(dt) or not np.isfinite(trace.to_numpy()).all()
            or np.any(dt <= 0) or trace["p_pump_kw"].lt(0).any()
        ):
            raise ValueError(f"Invalid delivered-power trace: {path}")
        on = power > 0
        supported = on & (power >= artifact["pump_knots_kw"][0]) & (power <= artifact["pump_knots_kw"][-1])
        max_power_error = max_valve_error = 0.0
        for sample in np.unique(power[supported]):
            prediction = evaluate(artifact, sample)
            if not all(np.isfinite(x) for x in prediction.values()):
                raise ValueError(f"Non-finite offline surrogate prediction at {sample} kW.")
            power_error, valve_error = balance_errors(prediction, setup, sample)
            max_power_error = max(max_power_error, power_error)
            max_valve_error = max(max_valve_error, valve_error)
        cases[case] = {
            "trace_sha256": _sha256(path),
            "pump_on_seconds": float(dt[on].sum()),
            "covered_seconds": float(dt[supported].sum()),
            "covered_kwh": float((dt[supported] * power[supported]).sum() / 3600),
            "unsupported_pump_on_intervals": int((on & ~supported).sum()),
            "legacy_fallback_intervals": 0,
            "max_shaft_power_error_kw": max_power_error,
            "max_valve_error_bar": max_valve_error,
        }
    return cases


def check_candidate(frame, setup, solver, powers, output, run_dir, outlet_floor):
    if not frame["accepted"].all():
        return {"passed": False, "failure": "At least one training solve was unresolved."}
    holdouts = [(high + low) / 2 for high, low in zip(powers, powers[1:])]
    checked = sweep(setup, solver, holdouts, outlet_floor=outlet_floor, anchor=NOMINAL_POWER_KW)
    checked.to_csv(output / "holdout_reference.csv", index=False)
    if not checked["accepted"].all():
        return {
            "passed": False,
            "unresolved_holdout_kw": checked.loc[~checked["accepted"], "p_pump_kw"].tolist(),
        }
    fit = frame.sort_values("p_pump_kw")
    artifact = {
        "format": FORMAT,
        "membrane_area_m2": AREA_M2,
        "outlet_water_flux_floor_kg_m2_s": outlet_floor,
        "setup": asdict(setup),
        "pump_knots_kw": fit["p_pump_kw"].tolist(),
        **{key: fit[key].tolist() for key in OUTPUTS},
    }
    predictions = pd.DataFrame([evaluate(artifact, power) for power in holdouts])
    checked = checked.join(predictions.add_prefix("candidate_"))
    checked.to_csv(output / "holdout_comparison.csv", index=False)
    score = metrics(checked, "candidate")
    solution_flow_error = abs(checked["candidate_permeate_volume_m3_h"] - checked["permeate_volume_m3_h"])
    solution_flow_tol = np.maximum(
        POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
        POSITIVE_FLOW_RELATIVE_TOLERANCE * checked["permeate_volume_m3_h"],
    )
    retentate_pressure_error = abs(
        checked["candidate_feed_outlet_pressure_bar"] - checked["feed_outlet_pressure_bar"]
    )
    balance = [balance_errors(row, setup, power) for (_, row), power in zip(predictions.iterrows(), holdouts)]
    replay_results = replay(artifact, setup, run_dir)
    max_power_error = max(max(x[0] for x in balance), *(case["max_shaft_power_error_kw"] for case in replay_results.values()))
    max_valve_error = max(max(x[1] for x in balance), *(case["max_valve_error_bar"] for case in replay_results.values()))
    gates = {
        "flow": score["positive_flow_pass_fraction"] == 1.0,
        "mixed_solution_flow": bool(solution_flow_error.le(solution_flow_tol).all()),
        "pressure_mae": score["pressure_bar_mae"] <= PRESSURE_MAE_TOLERANCE_BAR,
        "pressure_p95": score["pressure_p95_bar"] <= PRESSURE_P95_TOLERANCE_BAR,
        "retentate_pressure_mae": retentate_pressure_error.mean() <= PRESSURE_MAE_TOLERANCE_BAR,
        "recovery_mae": score["recovery_mae"] <= RECOVERY_MAE_TOLERANCE,
        "production_class": score["production_class_agreement"] == 1.0,
        "trace_coverage": all(not case["unsupported_pump_on_intervals"] for case in replay_results.values()),
        "interpolated_power_balance": max_power_error <= INTERPOLATED_POWER_TOL_KW,
        "interpolated_valve_balance": max_valve_error <= INTERPOLATED_VALVE_TOL_BAR,
    }
    gates = {key: bool(passed) for key, passed in gates.items()}
    passed = all(gates.values())
    if passed:
        write_json(output / "offline_candidate.json", artifact)
    return {
        "passed": passed,
        "holdout_count": len(checked),
        "metrics": score,
        "retentate_pressure_mae_bar": float(retentate_pressure_error.mean()),
        "max_interpolated_power_error_kw": float(max_power_error),
        "max_interpolated_valve_error_bar": float(max_valve_error),
        "gates": gates,
        "replay": replay_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-summary", type=Path, default=ROOT / "results" / "ro_hydraulic_replay" / "summary.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "ro_coupled_reference"
    )
    floors = parser.add_mutually_exclusive_group()
    floors.add_argument("--diagnostic-outlet-water-floor", action="store_true")
    floors.add_argument("--check-outlet-floor-sensitivity", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.run_dir and not args.check_outlet_floor_sensitivity:
        parser.error("--run-dir requires --check-outlet-floor-sensitivity for offline candidate validation.")
    setup = Setup(**json.loads(args.replay_summary.read_text(encoding="utf-8"))["setup"])
    solver = get_solver(options=SOLVER_OPTIONS.copy())
    setup = close_nominal_valve(setup, solver)
    powers = [float(power) for power in range(int(NOMINAL_POWER_KW), int(MIN_POWER_KW) - 1, -int(STEP_KW))]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnostic = args.diagnostic_outlet_water_floor
    sensitivity = args.check_outlet_floor_sensitivity
    tag = "diagnostic_" if diagnostic else "sensitivity_" if sensitivity else ""
    if args.run_dir:
        write_json(
            args.output_dir / "split.json",
            {
                "training_kw": powers,
                "holdout_kw": [(high + low) / 2 for high, low in zip(powers, powers[1:])],
                "holdout_seed_only_kw": NOMINAL_POWER_KW,
            },
        )
    outlet_floor = 1e-9 if diagnostic else 5e-5 if sensitivity else None
    frame = sweep(setup, solver, powers, outlet_floor=outlet_floor)
    frame.to_csv(args.output_dir / f"{tag}reference.csv", index=False)
    candidate = check_candidate(
        frame, setup, solver, powers, args.output_dir, args.run_dir, outlet_floor
    ) if args.run_dir else None
    write_json(
        args.output_dir / f"{tag}summary.json",
        {
            "setup_summary_sha256": _sha256(args.replay_summary),
            "scope": "Coupled WaterTAP 0D reference, assumed fixed hardware",
            "setup": asdict(setup),
            "outlet_water_flux_floor_kg_m2_s": outlet_floor if outlet_floor is not None else 1e-4,
            "checked": int(frame["accepted"].sum()),
            "total": len(frame),
            "unresolved_kw": frame.loc[~frame["accepted"], "p_pump_kw"].tolist(),
            "offline_candidate_validation": candidate,
        },
    )
    if candidate is not None and not candidate["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
