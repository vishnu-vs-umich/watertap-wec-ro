#!/usr/bin/env python3
"""Compare the active RO surrogate with independent full WaterTAP solves."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from watertap_contrib.wec_ro.ro_models.surrogate.ro import run_watertap_ro as ro_runner
from watertap_contrib.wec_ro.simulation.checked_ro_surrogate import reference_feed_pressure_bar
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts

ARTIFACTS = SurrogateArtifacts(root=ROOT / "data" / "surrogates")
PRODUCTION_THRESHOLD_M3_H = 0.01
NUMERICAL_ZERO_M3_H = 1e-8
PUMP_OFF_KW = 10.0
PRESSURE_MAE_TOLERANCE_BAR = 2.0
PRESSURE_P95_TOLERANCE_BAR = 5.0
NEAR_ZERO_FLOW_TOLERANCE_M3_H = 0.1
POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H = 0.5
POSITIVE_FLOW_RELATIVE_TOLERANCE = 0.10
RECOVERY_MAE_TOLERANCE = 0.02
RELAXED_OUTLET_WATER_FLUX_LB_KG_M2_S = 1e-7
RELAXED_WATER_MASS_RECOVERY_LB = 1e-4
FLUX_RESIDUAL_ABSOLUTE_TOLERANCE_KG_M2_S = 1e-12
FLUX_RESIDUAL_RELATIVE_TOLERANCE = 0.01


def default_operating_points() -> pd.DataFrame:
    """Return independent 700-m² points, dense near expected production onset."""
    near_onset = np.arange(20.0, 72.0, 2.0)
    upper_range = np.array([70.0, 80.0, 90.0, 100.0, 115.0, 130.0, 145.0, 160.0, 175.0])
    transition = np.concatenate(
        (np.arange(105.0, 116.0), [59.0, 61.0, 65.0, 106.9, 106.8])
    )
    powers = np.unique(np.concatenate((near_onset, upper_range, transition)))
    rows = [
        {
            "p_pump_kw": float(power),
            "membrane_area_m2": 700.0,
            "input_source": "default_validation_grid",
            "input_row": "",
        }
        for power in powers
    ]
    rows.insert(
        0,
        {
            "p_pump_kw": 0.0,
            "membrane_area_m2": 700.0,
            "input_source": "intentional_pump_off",
            "input_row": "",
        },
    )
    return pd.DataFrame(rows)


def load_coupled_points(path: Path) -> pd.DataFrame:
    """Read coupled-run points with either supported pump-power column name."""
    source = pd.read_csv(path)
    power_column = next(
        (name for name in ("p_pump_kw", "pump_power_kw") if name in source.columns),
        None,
    )
    if power_column is None:
        raise ValueError("Coupled-points CSV must contain p_pump_kw or pump_power_kw.")
    if "membrane_area_m2" not in source:
        source["membrane_area_m2"] = 700.0
    points = source[[power_column, "membrane_area_m2"]].rename(
        columns={power_column: "p_pump_kw"}
    )
    points["input_source"] = str(path)
    points["input_row"] = np.arange(1, len(points) + 1)
    numeric = points[["p_pump_kw", "membrane_area_m2"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Coupled-points CSV contains missing or non-finite inputs.")
    if (numeric["p_pump_kw"] < 0).any() or (numeric["membrane_area_m2"] <= 0).any():
        raise ValueError("Pump power must be nonnegative and membrane area positive.")
    points[["p_pump_kw", "membrane_area_m2"]] = numeric
    return points


def point_region(
    pump_kw: float,
    area_m2: float,
    bounds: dict[str, list[float]],
) -> str:
    """Classify a point against the serialized artifact input bounds."""
    in_range = (
        bounds["p_pump_kw"][0] <= pump_kw <= bounds["p_pump_kw"][1]
        and bounds["membrane_area_m2"][0] <= area_m2 <= bounds["membrane_area_m2"][1]
    )
    return "in_training_bounds" if in_range else "extrapolation"


def in_training_data(
    pump_kw: float, area_m2: float, training_data: pd.DataFrame
) -> bool:
    """Return whether an exact input pair is present in the preserved dataset."""
    return bool(
        (
            np.isclose(training_data["p_pump_kw"], pump_kw, rtol=0.0, atol=1e-9)
            & np.isclose(
                training_data["membrane_area_m2"], area_m2, rtol=0.0, atol=1e-9
            )
        ).any()
    )


def production_class(flow_m3_h: float) -> str:
    if not math.isfinite(flow_m3_h) or flow_m3_h <= NUMERICAL_ZERO_M3_H:
        return "zero"
    if flow_m3_h < PRODUCTION_THRESHOLD_M3_H:
        return "negligible"
    return "production"


def error_record(exc: BaseException) -> dict[str, str]:
    return {
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "error_traceback": traceback.format_exc(),
    }


def _read_value(obj: Any) -> float:
    from pyomo.environ import value

    return float(value(obj))


def _osmotic_pressure_bar(state: Any) -> float:
    pressure = getattr(state, "pressure_osm_phase", None)
    if pressure is None:
        return float("nan")
    try:
        return _read_value(pressure["Liq"]) / 1e5
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _flux_residual_check(actual: float, expected: float) -> tuple[float, float, bool]:
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError("Non-finite local membrane flux or flux-equation prediction.")
    residual = actual - expected
    limit = FLUX_RESIDUAL_ABSOLUTE_TOLERANCE_KG_M2_S + (
        FLUX_RESIDUAL_RELATIVE_TOLERANCE * max(abs(actual), abs(expected))
    )
    return residual, limit, abs(residual) <= limit


def _mixed_permeate_quality(unit: Any, flow_m3_h: float) -> tuple[float, str]:
    if flow_m3_h <= NUMERICAL_ZERO_M3_H:
        return float("nan"), "not_applicable_no_production"
    nacl_mg_l = (
        _read_value(unit.mixed_permeate[0].conc_mass_phase_comp["Liq", "NaCl"])
        * 1000.0
    )
    if not math.isfinite(nacl_mg_l) or nacl_mg_l < 0:
        raise ValueError("WaterTAP returned invalid mixed-permeate NaCl.")
    return nacl_mg_l, "unassessed_no_project_limit"


def _local_flux_diagnostics(unit: Any) -> tuple[dict[str, Any], list[str]]:
    diagnostics: dict[str, Any] = {}
    failures: list[str] = []
    for x in unit.difference_elements:
        feed = unit.feed_side.properties[0, x]
        interface = unit.feed_side.properties_interface[0, x]
        permeate = unit.permeate_side[0, x]
        expected_fluxes = {
            "water": _read_value(
                unit.A_comp[0, "H2O"]
                * unit.dens_solvent
                * (
                    feed.pressure
                    - permeate.pressure
                    - interface.pressure_osm_phase["Liq"]
                    + permeate.pressure_osm_phase["Liq"]
                )
            ),
            "salt": _read_value(
                unit.B_comp[0, "NaCl"]
                * (
                    interface.conc_mass_phase_comp["Liq", "NaCl"]
                    - permeate.conc_mass_phase_comp["Liq", "NaCl"]
                )
            ),
        }
        for component, species in (("water", "H2O"), ("salt", "NaCl")):
            actual = _read_value(unit.flux_mass_phase_comp[0, x, "Liq", species])
            expected = expected_fluxes[component]
            residual, limit, passed = _flux_residual_check(actual, expected)
            prefix = f"{component}_flux_x{x:g}"
            diagnostics.update(
                {
                    f"{prefix}_kg_m2_s": actual,
                    f"{prefix}_equation_rhs_kg_m2_s": expected,
                    f"{prefix}_residual_kg_m2_s": residual,
                    f"{prefix}_residual_limit_kg_m2_s": limit,
                    f"{prefix}_residual_pass": passed,
                }
            )
            if not passed:
                failures.append(prefix)
    return diagnostics, failures


def _build_watertap_model(
    pump_kw: float,
    area_m2: float,
    pump_efficiency: float,
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
    *,
    finite_elements: int | None = None,
) -> tuple[Any, dict[str, float]]:
    """Build the same ReverseOsmosis0D model and settings as the truth runner."""
    feed_mass_kg_s = ro_runner.DESIGN_FEED_FLOW_KG_S
    feed_pressure_bar = reference_feed_pressure_bar(
        pump_kw, pump_efficiency, feed_mass_kg_s, ro_runner.MAX_FEED_PRESSURE_BAR
    )
    model, settings = _build_hydraulic_model(
        area_m2,
        feed_mass_kg_s,
        feed_pressure_bar,
        relax_outlet_flux_bound,
        relax_water_recovery_bound,
        finite_elements=finite_elements,
    )
    settings["pump_efficiency"] = pump_efficiency
    return model, settings


def _build_hydraulic_model(
    area_m2: float,
    feed_mass_kg_s: float,
    feed_pressure_bar: float,
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
    *,
    finite_elements: int | None = None,
) -> tuple[Any, dict[str, float]]:
    """Build the reference RO model with independently prescribed inlet conditions."""
    if relax_water_recovery_bound and not relax_outlet_flux_bound:
        raise ValueError(
            "The diagnostic water-recovery relaxation requires the outlet-flux relaxation."
        )
    from pyomo.environ import ConcreteModel
    from idaes.core import FlowsheetBlock
    from idaes.core.util.scaling import calculate_scaling_factors, set_scaling_factor
    from watertap.core import (
        ConcentrationPolarizationType,
        MassTransferCoefficient,
        PressureChangeType,
    )
    from watertap.property_models.NaCl_prop_pack import NaClParameterBlock
    from watertap.unit_models.reverse_osmosis_0D import ReverseOsmosis0D

    salt_mass_flow = feed_mass_kg_s * (ro_runner.DEFAULT_FEED_SALINITY_G_PER_L / 1000.0)
    water_mass_flow = feed_mass_kg_s - salt_mass_flow

    model = ConcreteModel()
    model.fs = FlowsheetBlock(dynamic=False)
    model.fs.properties = NaClParameterBlock()
    unit_model = ReverseOsmosis0D
    discretization = {}
    if finite_elements is not None:
        from watertap.unit_models.reverse_osmosis_1D import ReverseOsmosis1D

        unit_model = ReverseOsmosis1D
        discretization = dict(
            finite_elements=finite_elements,
            transformation_method="dae.finite_difference",
            transformation_scheme="BACKWARD",
        )
    model.fs.unit = unit_model(
        property_package=model.fs.properties,
        concentration_polarization_type=ConcentrationPolarizationType.calculated,
        mass_transfer_coefficient=MassTransferCoefficient.calculated,
        has_pressure_change=True,
        pressure_change_type=PressureChangeType.calculated,
        **discretization,
    )
    unit = model.fs.unit
    unit.inlet.flow_mass_phase_comp[0, "Liq", "NaCl"].fix(salt_mass_flow)
    unit.inlet.flow_mass_phase_comp[0, "Liq", "H2O"].fix(water_mass_flow)
    unit.inlet.pressure[0].fix(feed_pressure_bar * 1e5)
    unit.inlet.temperature[0].fix(298.15)
    unit.area.fix(area_m2)
    unit.A_comp.fix(ro_runner.DEFAULT_A_COMP)
    unit.B_comp.fix(ro_runner.DEFAULT_B_COMP)
    unit.permeate.pressure[0].fix(101325.0)
    unit.feed_side.channel_height.fix(ro_runner.DEFAULT_CHANNEL_HEIGHT_M)
    unit.feed_side.spacer_porosity.fix(ro_runner.DEFAULT_SPACER_POROSITY)
    unit.length.fix(ro_runner.DEFAULT_MEMBRANE_LENGTH_M)
    if relax_outlet_flux_bound:
        unit.flux_mass_phase_comp[0, 1, "Liq", "H2O"].setlb(
            RELAXED_OUTLET_WATER_FLUX_LB_KG_M2_S
        )
    if relax_water_recovery_bound:
        unit.recovery_mass_phase_comp[0, "Liq", "H2O"].setlb(
            RELAXED_WATER_MASS_RECOVERY_LB
        )

    flow_scale = 1.0 / max(water_mass_flow, 1e-3)
    model.fs.properties.set_default_scaling(
        "flow_mass_phase_comp", flow_scale, index=("Liq", "H2O")
    )
    model.fs.properties.set_default_scaling(
        "flow_mass_phase_comp", flow_scale * 1e2, index=("Liq", "NaCl")
    )
    set_scaling_factor(unit.area, 1e-2)
    calculate_scaling_factors(model)

    settings = {
        "feed_pressure_bar": feed_pressure_bar,
        "permeate_pressure_bar": 101325.0 / 1e5,
        "feed_mass_flow_kg_s": feed_mass_kg_s,
        "feed_salinity_g_per_l": ro_runner.DEFAULT_FEED_SALINITY_G_PER_L,
        "feed_temperature_K": 298.15,
        "outlet_water_flux_lower_bound_kg_m2_s": float(
            unit.flux_mass_phase_comp[0, 1, "Liq", "H2O"].lb
        ),
        "water_mass_recovery_lower_bound": float(
            unit.recovery_mass_phase_comp[0, "Liq", "H2O"].lb
        ),
    }
    return model, settings


def _snapshot_initial_values(model: Any) -> dict[str, float]:
    from pyomo.environ import Var, value

    snapshot = {}
    for variable in model.component_data_objects(Var, descend_into=True):
        if variable.fixed:
            continue
        current = value(variable, exception=False)
        if current is not None and math.isfinite(float(current)):
            snapshot[variable.name] = float(current)
    return snapshot


def _apply_initial_values(model: Any, initial_values: dict[str, float]) -> None:
    from pyomo.environ import Var

    for variable in model.component_data_objects(Var, descend_into=True):
        if not variable.fixed and variable.name in initial_values:
            variable.set_value(initial_values[variable.name])


def run_watertap_point(
    pump_kw: float,
    area_m2: float,
    pump_efficiency: float,
    solver: Any,
    initial_values: dict[str, float] | None = None,
    warm_start_source_pump_kw: float | None = None,
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
    *,
    checked_reference: bool = False,
) -> tuple[dict[str, Any], dict[str, float] | None]:
    """Run one WaterTAP case, optionally seeded from a converged higher-power solve."""
    if pump_kw < PUMP_OFF_KW:
        return {
            "water_tap_status": "intentional_pump_off",
            "initialization_status": "not_run",
            "solver_status": "not_run",
            "termination_condition": "not_run",
            "failure_stage": "",
            "error_type": "",
            "error_message": "",
            "error_traceback": "",
        }, None

    model, settings = _build_watertap_model(
        pump_kw,
        area_m2,
        pump_efficiency,
        relax_outlet_flux_bound,
        relax_water_recovery_bound,
    )
    return _solve_watertap_model(
        model, settings, solver, initial_values,
        pump_kw=pump_kw,
        warm_start_source_pump_kw=warm_start_source_pump_kw,
        checked_reference=checked_reference,
    )


def _solve_watertap_model(
    model: Any,
    settings: dict[str, float],
    solver: Any,
    initial_values: dict[str, float] | None,
    *,
    checked_reference: bool,
    pump_kw: float | None = None,
    warm_start_source_pump_kw: float | None = None,
) -> tuple[dict[str, Any], dict[str, float] | None]:
    unit = model.fs.unit
    if initial_values:
        _apply_initial_values(model, initial_values)
    output: dict[str, Any] = {
        **settings,
        "initialization_strategy": (
            "direct_continuation" if checked_reference and initial_values
            else "warm_start" if initial_values else "cold_start"
        ),
        "warm_start_source_pump_kw": warm_start_source_pump_kw,
        "initialization_status": "not_run",
        "solver_status": "not_run",
        "termination_condition": "not_run",
        "failure_stage": "",
        "error_type": "",
        "error_message": "",
        "error_traceback": "",
    }
    if not (checked_reference and initial_values):
        try:
            unit.initialize()
            output["initialization_status"] = "success"
        except Exception as exc:
            output.update(error_record(exc))
            output.update(
                water_tap_status="initialization_failure",
                initialization_status="failure",
                failure_stage="initialize",
            )
            return output, None

    try:
        results = solver.solve(model)
    except Exception as exc:
        output.update(error_record(exc))
        output.update(
            water_tap_status="solver_failure",
            solver_status="exception",
            termination_condition="exception",
            failure_stage="solve",
        )
        return output, None

    solver_info = results.solver
    output["solver_status"] = str(solver_info.status)
    output["termination_condition"] = str(solver_info.termination_condition)
    output["solver_message"] = str(getattr(solver_info, "message", "") or "")
    from pyomo.environ import check_optimal_termination, value

    if not check_optimal_termination(results):
        output.update(
            water_tap_status="solver_failure",
            failure_stage="solve",
            error_type="NonOptimalTermination",
            error_message=(
                f"Solver status={solver_info.status}; "
                f"termination={solver_info.termination_condition}; "
                f"message={output['solver_message']}"
            ),
            error_traceback="",
        )
        return output, None

    try:
        permeate_kg_s = _read_value(
            unit.mixed_permeate[0].flow_mass_phase_comp["Liq", "H2O"]
        )
        flow_m3_h = permeate_kg_s * 3.6
        if not math.isfinite(flow_m3_h) or flow_m3_h < 0:
            raise ValueError("WaterTAP returned a non-finite or negative permeate flow.")
        feed_pressure_bar = _read_value(unit.inlet.pressure[0]) / 1e5
        recovery = _read_value(unit.recovery_vol_phase[0, "Liq"])
        if not math.isfinite(feed_pressure_bar) or not math.isfinite(recovery):
            raise ValueError("WaterTAP returned non-finite pressure or recovery.")
        product_nacl_mg_l, product_quality_status = _mixed_permeate_quality(
            unit, flow_m3_h
        )
        flux_diagnostics, flux_failures = _local_flux_diagnostics(unit)
        output.update(
            permeate_m3_h=flow_m3_h,
            pressure_bar=feed_pressure_bar,
            recovery=recovery,
            product_nacl_mg_l=product_nacl_mg_l,
            product_quality_status=product_quality_status,
            flux_residual_check_status="failed" if flux_failures else "passed",
            flux_residual_failed_equations=", ".join(flux_failures),
            **flux_diagnostics,
            water_mass_recovery=_read_value(
                unit.recovery_mass_phase_comp[0, "Liq", "H2O"]
            ),
            outlet_water_flux_kg_m2_s=_read_value(
                unit.flux_mass_phase_comp[0, 1, "Liq", "H2O"]
            ),
            feed_outlet_pressure_bar=_read_value(
                unit.feed_side.properties_out[0].pressure
            )
            / 1e5,
            feed_inlet_pressure_bar=_read_value(
                unit.feed_side.properties_in[0].pressure
            )
            / 1e5,
            permeate_inlet_pressure_bar=_read_value(unit.permeate_side[0, 0].pressure)
            / 1e5,
            permeate_outlet_pressure_bar=_read_value(unit.permeate_side[0, 1].pressure)
            / 1e5,
            feed_interface_osmotic_pressure_x0_bar=_osmotic_pressure_bar(
                unit.feed_side.properties_interface[0, 0]
            ),
            feed_interface_osmotic_pressure_x1_bar=_osmotic_pressure_bar(
                unit.feed_side.properties_interface[0, 1]
            ),
            permeate_osmotic_pressure_x0_bar=_osmotic_pressure_bar(
                unit.permeate_side[0, 0]
            ),
            permeate_osmotic_pressure_x1_bar=_osmotic_pressure_bar(
                unit.permeate_side[0, 1]
            ),
        )
        if pump_kw is not None:
            output["specific_energy_kwh_m3"] = (
                pump_kw / flow_m3_h if flow_m3_h > NUMERICAL_ZERO_M3_H else float("nan")
            )
        output["hydraulic_pressure_difference_x0_bar"] = (
            output["feed_inlet_pressure_bar"] - output["permeate_inlet_pressure_bar"]
        )
        output["hydraulic_pressure_difference_x1_bar"] = (
            output["feed_outlet_pressure_bar"] - output["permeate_outlet_pressure_bar"]
        )
        for location in ("x0", "x1"):
            feed_osm = output[f"feed_interface_osmotic_pressure_{location}_bar"]
            perm_osm = output[f"permeate_osmotic_pressure_{location}_bar"]
            feed_hyd = output[
                (
                    "feed_inlet_pressure_bar"
                    if location == "x0"
                    else "feed_outlet_pressure_bar"
                )
            ]
            perm_hyd = output[
                (
                    "permeate_inlet_pressure_bar"
                    if location == "x0"
                    else "permeate_outlet_pressure_bar"
                )
            ]
            output[f"net_driving_pressure_{location}_bar"] = (
                feed_hyd - perm_hyd - (feed_osm - perm_osm)
                if math.isfinite(feed_osm) and math.isfinite(perm_osm)
                else float("nan")
            )
        if checked_reference:
            for name, state in (
                ("feed_volume_m3_h", unit.feed_side.properties_in[0]),
                ("permeate_volume_m3_h", unit.mixed_permeate[0]),
            ):
                volume = 3600.0 * _read_value(state.flow_vol_phase["Liq"])
                if not math.isfinite(volume) or volume <= 0:
                    raise ValueError(f"Invalid checked reference {name}: {volume}")
                output[name] = volume
    except Exception as exc:
        output.update(error_record(exc))
        output.update(
            water_tap_status="result_extraction_failure",
            failure_stage="result_extraction",
        )
        return output, None

    if flux_failures:
        output.update(
            water_tap_status="flux_residual_failure",
            failure_stage="flux_residual_check",
            error_type="FluxResidualToleranceExceeded",
            error_message=(
                "Local membrane flux equations exceed provisional residual limits: "
                + ", ".join(flux_failures)
            ),
        )
        return output, None

    if checked_reference:
        from pyomo.util.infeasible import find_infeasible_bounds, find_infeasible_constraints

        constraint_scan = [
            con.name for con, _, _ in find_infeasible_constraints(model, tol=1e-7)
        ]
        bound_scan = [var.name for var, _ in find_infeasible_bounds(model, tol=1e-7)]
        if constraint_scan or bound_scan:
            output.update(
                water_tap_status="reference_scan_failure",
                failure_stage="reference_scan",
                error_type="ReferenceScanViolation",
                error_message=f"Constraint violations: {constraint_scan}; bound violations: {bound_scan}",
            )
            return output, None
        output["reference_scan_status"] = "passed"

    output["water_tap_status"] = (
        "successful_zero_production"
        if flow_m3_h <= NUMERICAL_ZERO_M3_H
        else (
            "successful_low_production"
            if flow_m3_h < PRODUCTION_THRESHOLD_M3_H
            else "successful_production"
        )
    )
    output["failure_stage"] = ""
    output["error_type"] = ""
    output["error_message"] = ""
    output["error_traceback"] = ""
    return output, _snapshot_initial_values(model)


def evaluate_surrogate(pump_kw: float, area_m2: float) -> dict[str, float]:
    """Evaluate the same cached, clamped runtime surrogate used by production."""
    return ARTIFACTS.eval_legacy_ro(p_pump_kw=pump_kw, membrane_area_m2=area_m2)


def _absolute_error(reference: float, estimate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(estimate):
        return float("nan")
    return abs(estimate - reference)


def _signed_error(reference: float, estimate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(estimate):
        return float("nan")
    return estimate - reference


def compare_points(
    points: pd.DataFrame,
    training_data: pd.DataFrame,
    solver: Any,
    bounds: dict[str, list[float]],
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
) -> pd.DataFrame:
    results: list[dict[str, Any]] = []
    ordered_points = points.assign(validation_point_order=np.arange(len(points))).sort_values(
        ["membrane_area_m2", "p_pump_kw", "validation_point_order"],
        ascending=[True, False, True],
    )
    continuation_by_area: dict[float, tuple[dict[str, float], float]] = {}
    for row in ordered_points.itertuples(index=False):
        pump_kw = float(row.p_pump_kw)
        area_m2 = float(row.membrane_area_m2)
        prior_state = continuation_by_area.get(area_m2)
        region = point_region(pump_kw, area_m2, bounds)
        base: dict[str, Any] = {
            "p_pump_kw": pump_kw,
            "membrane_area_m2": area_m2,
            "input_source": row.input_source,
            "input_row": row.input_row,
            "outlet_flux_bound_mode": (
                "relaxed_diagnostic" if relax_outlet_flux_bound else "watertap_default"
            ),
            "water_recovery_bound_mode": (
                "relaxed_diagnostic"
                if relax_water_recovery_bound
                else "watertap_default"
            ),
            "validation_point_order": int(row.validation_point_order),
            "input_region": ("pump_off" if pump_kw < PUMP_OFF_KW else region),
            "training_data_pair": in_training_data(pump_kw, area_m2, training_data),
            "point_independent_of_training_data": not in_training_data(
                pump_kw, area_m2, training_data
            ),
        }
        if pump_kw < PUMP_OFF_KW:
            base.update(
                water_tap_status="intentional_pump_off",
                initialization_status="not_run",
                solver_status="not_run",
                termination_condition="not_run",
                failure_stage="",
                error_type="",
                error_message="Pump power is below configured minimum load; no solve run.",
                error_traceback="",
                surrogate_status="not_evaluated_pump_off",
                watertap_production_class="pump_off",
                surrogate_production_class="pump_off",
            )
            results.append(base)
            continue

        water_tap_result, updated_initial_values = run_watertap_point(
            pump_kw,
            area_m2,
            ro_runner.DEFAULT_PUMP_EFFICIENCY,
            solver,
            initial_values=prior_state[0] if prior_state else None,
            warm_start_source_pump_kw=prior_state[1] if prior_state else None,
            relax_outlet_flux_bound=relax_outlet_flux_bound,
            relax_water_recovery_bound=relax_water_recovery_bound,
        )
        if updated_initial_values is not None:
            continuation_by_area[area_m2] = (updated_initial_values, pump_kw)
        base.update(water_tap_result)
        try:
            surrogate = evaluate_surrogate(pump_kw, area_m2)
            base["surrogate_status"] = "evaluated"
            for name, value in surrogate.items():
                base[f"surrogate_{name}"] = value
            surrogate_flow = float(surrogate["permeate_m3_h"])
            base["surrogate_production_class"] = production_class(surrogate_flow)
        except Exception as exc:
            surrogate_error = error_record(exc)
            for name, message in surrogate_error.items():
                base[f"surrogate_{name}"] = message
            base["surrogate_status"] = "evaluation_failure"
            base["surrogate_production_class"] = "unavailable"
            surrogate = {}

        if base["water_tap_status"].startswith("successful_"):
            flow = float(base["permeate_m3_h"])
            base["watertap_production_class"] = production_class(flow)
            for output in (
                "permeate_m3_h",
                "pressure_bar",
                "recovery",
                "specific_energy_kwh_m3",
            ):
                estimate = float(surrogate.get(output, float("nan")))
                reference = float(base.get(output, float("nan")))
                base[f"surrogate_{output}_signed_error"] = _signed_error(
                    reference, estimate
                )
                base[f"surrogate_{output}_absolute_error"] = _absolute_error(
                    reference, estimate
                )
            base["production_class_agreement"] = (
                base["watertap_production_class"] == base["surrogate_production_class"]
            )
            base["meaningful_false_positive"] = (
                flow < PRODUCTION_THRESHOLD_M3_H
                and float(surrogate.get("permeate_m3_h", 0.0)) >= 0.1
            )
        else:
            base["watertap_production_class"] = "unknown_due_to_failure"
            base["production_class_agreement"] = None
            base["meaningful_false_positive"] = None
        results.append(base)
    return (
        pd.DataFrame(results)
        .sort_values("validation_point_order")
        .drop(columns="validation_point_order")
        .reset_index(drop=True)
    )


def _finite_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        return np.array([], dtype=float)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def summarize_results(
    results: pd.DataFrame,
    artifact_path: Path,
    training_path: Path,
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
) -> dict[str, Any]:
    successful = results[
        results["water_tap_status"].astype(str).str.startswith("successful_")
    ]
    in_bounds = successful[successful["input_region"] == "in_training_bounds"]

    def metric(frame: pd.DataFrame, column: str, op: str) -> float | None:
        values = _finite_values(frame, column)
        if len(values) == 0:
            return None
        if op == "mean":
            return float(np.mean(values))
        if op == "p95":
            return float(np.percentile(values, 95))
        if op == "max":
            return float(np.max(values))
        raise ValueError(f"Unknown metric operation: {op}")

    classes = in_bounds["production_class_agreement"].dropna()
    near_zero = in_bounds[
        in_bounds["watertap_production_class"].isin(["zero", "negligible"])
    ]
    positive = in_bounds[in_bounds["watertap_production_class"] == "production"]
    positive_flow_errors = _finite_values(
        positive, "surrogate_permeate_m3_h_absolute_error"
    )
    positive_truth = _finite_values(positive, "permeate_m3_h")
    positive_tolerance = np.maximum(
        POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H,
        POSITIVE_FLOW_RELATIVE_TOLERANCE * positive_truth,
    )
    failed = results[
        results["water_tap_status"].isin(
            [
                "initialization_failure",
                "solver_failure",
                "result_extraction_failure",
                "flux_residual_failure",
            ]
        )
    ]
    unresolved_positive = failed[
        pd.to_numeric(
            failed.get(
                "surrogate_permeate_m3_h",
                pd.Series(index=failed.index, dtype=float),
            ),
            errors="coerce",
        )
        >= PRODUCTION_THRESHOLD_M3_H
    ]
    if len(positive_flow_errors) == len(positive_tolerance) and len(
        positive_flow_errors
    ):
        positive_flow_pass_fraction = float(
            np.mean(positive_flow_errors <= positive_tolerance)
        )
    else:
        positive_flow_pass_fraction = None

    summary = {
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": _sha256(artifact_path),
        "training_data": str(training_path.resolve()),
        "training_data_sha256": _sha256(training_path),
        "validation_settings": {
            "feed_salinity_g_per_l": ro_runner.DEFAULT_FEED_SALINITY_G_PER_L,
            "feed_temperature_K": 298.15,
            "pump_efficiency": ro_runner.DEFAULT_PUMP_EFFICIENCY,
            "feed_mass_flow_kg_s": ro_runner.DESIGN_FEED_FLOW_KG_S,
            "minimum_load_kw": PUMP_OFF_KW,
            "permeate_pressure_Pa": 101325.0,
            "concentration_polarization": "calculated",
            "mass_transfer_coefficient": "calculated",
            "pressure_change": "calculated",
            "outlet_water_flux_bound_mode": (
                "relaxed_diagnostic" if relax_outlet_flux_bound else "watertap_default"
            ),
            "relaxed_outlet_water_flux_lower_bound_kg_m2_s": (
                RELAXED_OUTLET_WATER_FLUX_LB_KG_M2_S
                if relax_outlet_flux_bound
                else None
            ),
            "water_mass_recovery_bound_mode": (
                "relaxed_diagnostic"
                if relax_water_recovery_bound
                else "watertap_default"
            ),
            "relaxed_water_mass_recovery_lower_bound": (
                RELAXED_WATER_MASS_RECOVERY_LB
                if relax_water_recovery_bound
                else None
            ),
            "flux_residual_absolute_tolerance_kg_m2_s": (
                FLUX_RESIDUAL_ABSOLUTE_TOLERANCE_KG_M2_S
            ),
            "flux_residual_relative_tolerance": FLUX_RESIDUAL_RELATIVE_TOLERANCE,
            "flux_residual_check_scope": (
                "Water and NaCl transport equations at x=0 and x=1 only; "
                "not a check of every constraint or experimental validity."
            ),
            "product_quality_criterion": (
                "None specified. Report mixed-permeate NaCl in mg/L; "
                "do not classify drinking-water or freshwater quality."
            ),
            "watertap_initialization": (
                "Points are solved in descending pump-power order per membrane "
                "area. Each attempt seeds from the most recent successful "
                "higher-power solution; failed attempts do not replace the seed."
            ),
            "note": (
                "These are current runner settings. The training dataset/artifact "
                "does not record historical backend or settings; historical equivalence "
                "cannot be verified."
            ),
        },
        "locations_and_units": {
            "pressure_bar": "RO feed inlet pressure; bar",
            "feed_interface_osmotic_pressure": (
                "Calculated feed-side membrane-interface states at normalized "
                "positions x=0 and x=1; bar"
            ),
            "permeate_osmotic_pressure": (
                "WaterTAP permeate-side states at normalized positions x=0 and "
                "x=1; bar"
            ),
            "hydraulic_pressure_difference": (
                "Feed-side hydraulic pressure minus permeate-side pressure at "
                "matching x=0 and x=1 positions; bar"
            ),
            "net_driving_pressure": (
                "Local feed-interface minus permeate hydraulic pressure, less "
                "the local osmotic-pressure difference; bar. Includes calculated "
                "concentration polarization, not a fixed osmotic threshold."
            ),
            "product_nacl_mg_l": (
                "NaCl mass concentration in the mixed permeate; mg/L. "
                "Not a complete total-dissolved-solids or water-safety assessment."
            ),
            "accumulator_pressure": (
                "Not modeled or inferred by this single RO unit validation."
            ),
        },
        "training_data_provenance": _training_data_summary(training_path),
        "counts": {
            "total_points": int(len(results)),
            "successful_points": int(len(successful)),
            "in_bounds_successful_points": int(len(in_bounds)),
            "initialization_failures": int(
                (results["water_tap_status"] == "initialization_failure").sum()
            ),
            "solver_failures": int(
                (results["water_tap_status"] == "solver_failure").sum()
            ),
            "result_extraction_failures": int(
                (results["water_tap_status"] == "result_extraction_failure").sum()
            ),
            "flux_residual_failures": int(
                (results["water_tap_status"] == "flux_residual_failure").sum()
            ),
            "intentional_pump_off": int(
                (results["water_tap_status"] == "intentional_pump_off").sum()
            ),
            "water_tap_production_class_agreement_fraction": (
                float(classes.astype(bool).mean()) if len(classes) else None
            ),
            "production_class_agreement_evaluable_points": int(len(classes)),
            "production_class_agreement_scope": (
                "In-bounds successful WaterTAP points only; failed WaterTAP points "
                "are unresolved and excluded."
            ),
            "meaningful_false_positive_evaluable_points": int(len(near_zero)),
            "meaningful_false_positive_scope": (
                "Successful in-bounds WaterTAP zero/negligible-production points "
                "only; failed WaterTAP points are unresolved."
            ),
            "meaningful_false_positives": int(
                near_zero["meaningful_false_positive"].eq(True).sum()
            ),
            "unresolved_positive_surrogate_predictions_at_failed_points": int(
                len(unresolved_positive)
            ),
        },
        "unresolved_positive_surrogate_predictions": [
            {
                "p_pump_kw": float(row.p_pump_kw),
                "membrane_area_m2": float(row.membrane_area_m2),
                "surrogate_permeate_m3_h": float(row.surrogate_permeate_m3_h),
                "water_tap_status": str(row.water_tap_status),
            }
            for row in unresolved_positive.itertuples(index=False)
        ],
        "in_bounds_errors": {
            "pressure_mae_bar": metric(
                in_bounds, "surrogate_pressure_bar_absolute_error", "mean"
            ),
            "pressure_p95_absolute_error_bar": metric(
                in_bounds, "surrogate_pressure_bar_absolute_error", "p95"
            ),
            "pressure_max_absolute_error_bar": metric(
                in_bounds, "surrogate_pressure_bar_absolute_error", "max"
            ),
            "flow_mae_m3_h": metric(
                in_bounds, "surrogate_permeate_m3_h_absolute_error", "mean"
            ),
            "near_zero_flow_mae_m3_h": metric(
                in_bounds[in_bounds["permeate_m3_h"] < PRODUCTION_THRESHOLD_M3_H],
                "surrogate_permeate_m3_h_absolute_error",
                "mean",
            ),
            "near_zero_flow_max_absolute_error_m3_h": metric(
                in_bounds[in_bounds["permeate_m3_h"] < PRODUCTION_THRESHOLD_M3_H],
                "surrogate_permeate_m3_h_absolute_error",
                "max",
            ),
            "positive_flow_mae_m3_h": (
                float(positive_flow_errors.mean())
                if len(positive_flow_errors)
                else None
            ),
            "positive_flow_pass_fraction": positive_flow_pass_fraction,
            "recovery_mae_fraction": metric(
                in_bounds, "surrogate_recovery_absolute_error", "mean"
            ),
            "specific_energy_mae_kwh_m3": metric(
                in_bounds, "surrogate_specific_energy_kwh_m3_absolute_error", "mean"
            ),
        },
        "proposed_acceptance_criteria": {
            "minimum_in_bounds_converged_points": 20,
            "pressure_mae_bar_max": PRESSURE_MAE_TOLERANCE_BAR,
            "pressure_p95_absolute_error_bar_max": PRESSURE_P95_TOLERANCE_BAR,
            "near_zero_flow_absolute_error_m3_h_max": NEAR_ZERO_FLOW_TOLERANCE_M3_H,
            "positive_flow_absolute_error_m3_h_max": (
                f"max({POSITIVE_FLOW_ABSOLUTE_TOLERANCE_M3_H}, "
                f"{POSITIVE_FLOW_RELATIVE_TOLERANCE:.0%} of WaterTAP flow)"
            ),
            "positive_flow_points_meeting_tolerance_fraction_min": 0.95,
            "production_class_agreement_fraction_min": 0.95,
            "meaningful_false_positives_allowed": 0,
            "interpretation": (
                "Provisional engineering tolerances for agreement with this "
                "WaterTAP implementation, emphasizing false positive flow near "
                "onset. Passing does not establish agreement with experimental "
                "measurements or validate the physical model."
            ),
        },
        "conclusion_scope": (
            "This comparison assesses numerical agreement with the configured "
            "WaterTAP RO model only, not validation against experimental measurements."
        ),
    }
    return summary


def _training_data_summary(path: Path) -> dict[str, Any]:
    data = pd.read_pickle(path)
    required = {"p_pump_kw", "membrane_area_m2", "permeate_m3_h"}
    missing = required - set(data.columns)
    if missing:
        return {
            "rows": int(len(data)),
            "missing_required_columns": sorted(missing),
            "status_or_provenance_recorded": False,
        }
    return {
        "rows": int(len(data)),
        "pump_power_bounds_kw": [
            float(data["p_pump_kw"].min()),
            float(data["p_pump_kw"].max()),
        ],
        "pump_power_unique_count": int(data["p_pump_kw"].nunique()),
        "membrane_area_values_m2": sorted(
            float(value) for value in data["membrane_area_m2"].unique()
        ),
        "zero_flow_rows": int((data["permeate_m3_h"] <= NUMERICAL_ZERO_M3_H).sum()),
        "flow_column_missing_count": int(data["permeate_m3_h"].isna().sum()),
        "status_or_provenance_recorded": bool(
            any(
                "status" in column.lower() or "backend" in column.lower()
                for column in data
            )
        ),
        "historical_zero_flow_interpretation": (
            "Indistinguishable: the preserved table has no solve-status fields; "
            "zero-flow rows may be valid no-production results or values substituted "
            "after initialization/solver failures by the legacy runner."
        ),
        "historical_backend_and_settings_verified": False,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_metadata(artifact_path: Path) -> dict[str, Any]:
    data = json.loads(artifact_path.read_text(encoding="utf-8"))
    encodings = data.get("model_encoding", {})
    models = {}
    for name, model in encodings.items():
        attr = model.get("attr", {})
        centres = attr.get("centres", [])
        models[name] = {
            "basis_function": attr.get("basis_function"),
            "sigma": attr.get("sigma"),
            "regularization_parameter": attr.get("regularization_parameter"),
            "rmse": _json_finite_number(attr.get("rmse")),
            "R2": _json_finite_number(attr.get("R2")),
            "encoded_training_centres": len(centres),
            "contains_nonfinite_weights": bool(
                not np.isfinite(np.asarray(attr.get("weights", []), dtype=float)).all()
            ),
        }
    return {
        "path": str(artifact_path.resolve()),
        "sha256": _sha256(artifact_path),
        "surrogate_type": data.get("surrogate_type"),
        "input_labels": data.get("input_labels"),
        "output_labels": data.get("output_labels"),
        "input_bounds": data.get("input_bounds"),
        "output_models": models,
        "provenance_recorded": any(
            key in data
            for key in ("training_data", "training_backend", "training_settings")
        ),
    }


def _json_finite_number(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def make_plots(
    results: pd.DataFrame,
    output_dir: Path,
    bounds: dict[str, list[float]],
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
) -> tuple[Path, Path]:
    successful = results[
        results["water_tap_status"].astype(str).str.startswith("successful_")
    ].copy()
    in_bounds = successful[successful["input_region"] == "in_training_bounds"]
    extrapolated = successful[successful["input_region"] == "extrapolation"]
    failures = results[
        results["water_tap_status"].isin(
            [
                "initialization_failure",
                "solver_failure",
                "result_extraction_failure",
                "flux_residual_failure",
            ]
        )
    ]
    colors = {"WaterTAP": "#176B87", "Runtime surrogate": "#D97706"}

    comparison_path = output_dir / "ro_surrogate_validation_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    series = (
        (axes[0], "pressure_bar", "surrogate_pressure_bar", "Feed pressure [bar]"),
        (
            axes[1],
            "permeate_m3_h",
            "surrogate_permeate_m3_h",
            "Permeate flow [m³/h]",
        ),
    )
    for ax, truth_col, surrogate_col, ylabel in series:
        ax.axvspan(
            bounds["p_pump_kw"][0],
            bounds["p_pump_kw"][1],
            color="#dbeafe",
            alpha=0.4,
            label="Artifact pump-power bounds",
        )
        for boundary in bounds["p_pump_kw"]:
            ax.axvline(boundary, color="#64748b", linestyle="--", linewidth=1)
        for frame, marker, alpha, suffix in (
            (in_bounds, "o", 0.9, "in bounds"),
            (extrapolated, "^", 0.95, "extrapolation"),
        ):
            for label, column, color in (
                ("WaterTAP", truth_col, colors["WaterTAP"]),
                ("Runtime surrogate", surrogate_col, colors["Runtime surrogate"]),
            ):
                if column not in frame:
                    continue
                ax.scatter(
                    frame["p_pump_kw"],
                    frame[column],
                    marker=marker,
                    color=color,
                    alpha=alpha,
                    label=f"{label} ({suffix})",
                    s=31,
                )
        if len(failures):
            floor = ax.get_ylim()[0]
            ax.scatter(
                failures["p_pump_kw"],
                np.full(len(failures), floor),
                marker="x",
                color="#b91c1c",
                label="WaterTAP/flux-check failure (no valid reference)",
                zorder=5,
            )
        ax.set_xlabel("Pump-shaft power [kW]")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(), unique.keys(), loc="outside lower center", ncol=3, fontsize=8
    )
    mode_label = (
        "relaxed outlet-flux and water-recovery bounds"
        if relax_water_recovery_bound
        else "relaxed outlet-flux bound" if relax_outlet_flux_bound else "default bounds"
    )
    fig.suptitle(f"RO surrogate vs WaterTAP at 700 m² ({mode_label})")
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    error_path = output_dir / "ro_surrogate_validation_errors.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, error_col, ylabel in (
        (
            axes[0],
            "surrogate_pressure_bar_signed_error",
            "Surrogate − WaterTAP pressure [bar]",
        ),
        (
            axes[1],
            "surrogate_permeate_m3_h_signed_error",
            "Surrogate − WaterTAP flow [m³/h]",
        ),
    ):
        ax.axhline(0, color="#334155", linewidth=1)
        for boundary in bounds["p_pump_kw"]:
            ax.axvline(boundary, color="#64748b", linestyle="--", linewidth=1)
        for frame, marker, label in (
            (in_bounds, "o", "In training bounds"),
            (extrapolated, "^", "Extrapolation"),
        ):
            if error_col in frame:
                ax.scatter(
                    frame["p_pump_kw"],
                    frame[error_col],
                    marker=marker,
                    label=label,
                    color="#176B87" if marker == "o" else "#D97706",
                    s=32,
                )
        ax.set_xlabel("Pump-shaft power [kW]")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend()
    fig.suptitle(f"Surrogate errors on successful WaterTAP solves ({mode_label})")
    fig.savefig(error_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return comparison_path, error_path


def run_validation(
    points: pd.DataFrame,
    artifact_path: Path,
    training_path: Path,
    output_dir: Path,
    relax_outlet_flux_bound: bool = False,
    relax_water_recovery_bound: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Active RO surrogate not found: {artifact_path}")
    if not training_path.is_file():
        raise FileNotFoundError(f"RO training data not found: {training_path}")
    training_data = pd.read_pickle(training_path)
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    bounds = artifact["input_bounds"]

    # Keep the exact artifact and API used by production calls.
    ARTIFACTS.clear_cache()
    from watertap.core.solvers import get_solver

    results = compare_points(
        points,
        training_data,
        get_solver(),
        bounds,
        relax_outlet_flux_bound,
        relax_water_recovery_bound,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "ro_surrogate_validation.csv"
    results.to_csv(csv_path, index=False)
    comparison_plot, error_plot = make_plots(
        results, output_dir, bounds, relax_outlet_flux_bound, relax_water_recovery_bound
    )
    summary = summarize_results(
        results,
        artifact_path,
        training_path,
        relax_outlet_flux_bound,
        relax_water_recovery_bound,
    )
    summary["active_artifact_metadata"] = _artifact_metadata(artifact_path)
    summary_path = output_dir / "ro_surrogate_validation_summary.json"
    summary["output_files"] = {
        "csv": str(csv_path.resolve()),
        "comparison_plot": str(comparison_plot.resolve()),
        "error_plot": str(error_plot.resolve()),
        "summary_json": str(summary_path.resolve()),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return results, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the active RO runtime surrogate with status-aware full "
            "WaterTAP ReverseOsmosis0D runs."
        )
    )
    parser.add_argument(
        "--points-csv",
        type=Path,
        help=(
            "Optional coupled-run points to append. Requires p_pump_kw or "
            "pump_power_kw; membrane_area_m2 is optional and defaults to 700."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (defaults to a separate directory for each bound mode).",
    )
    parser.add_argument(
        "--relax-outlet-flux-bound",
        action="store_true",
        help=(
            "Diagnostic model only: reduce the outlet water-flux lower bound "
            "from WaterTAP's default to 1e-7 kg/m²/s."
        ),
    )
    parser.add_argument(
        "--relax-water-recovery-bound",
        action="store_true",
        help=(
            "Diagnostic model only: reduce the water mass-recovery lower bound "
            "from 0.01 to 1e-4; requires --relax-outlet-flux-bound."
        ),
    )
    args = parser.parse_args()
    if args.relax_water_recovery_bound and not args.relax_outlet_flux_bound:
        parser.error("--relax-water-recovery-bound requires --relax-outlet-flux-bound")

    points = default_operating_points()
    if args.points_csv:
        points = pd.concat(
            [points, load_coupled_points(args.points_csv)], ignore_index=True
        )
    artifact_path = ARTIFACTS.ro_surrogate
    training_path = ARTIFACTS.ro_data
    output_dir = args.output_dir or ROOT / "results" / (
        "ro_surrogate_validation_relaxed_flux_recovery"
        if args.relax_water_recovery_bound
        else "ro_surrogate_validation_relaxed_flux" if args.relax_outlet_flux_bound
        else "ro_surrogate_validation"
    )
    results, summary = run_validation(
        points,
        artifact_path,
        training_path,
        output_dir,
        args.relax_outlet_flux_bound,
        args.relax_water_recovery_bound,
    )
    print(f"Active artifact: {artifact_path}")
    print(f"Artifact bounds: {summary['active_artifact_metadata']['input_bounds']}")
    print(
        "WaterTAP outlet flux bound mode: "
        f"{summary['validation_settings']['outlet_water_flux_bound_mode']}"
    )
    print(
        "WaterTAP water mass-recovery bound mode: "
        f"{summary['validation_settings']['water_mass_recovery_bound_mode']}"
    )
    print(f"Points: {len(results)}; status counts:")
    print(results["water_tap_status"].value_counts(dropna=False).to_string())
    print("In-bounds comparison errors:")
    print(json.dumps(summary["in_bounds_errors"], indent=2))
    print("Training provenance:")
    print(json.dumps(summary["training_data_provenance"], indent=2))
    print(f"Summary: {summary['output_files']['summary_json']}")
    print(f"CSV: {summary['output_files']['csv']}")
    print(f"Plots: {summary['output_files']['comparison_plot']}")
    print(f"       {summary['output_files']['error_plot']}")
    print(summary["conclusion_scope"])


if __name__ == "__main__":
    main()
