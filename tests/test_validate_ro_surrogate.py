from __future__ import annotations

import math
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pyomo.environ import ConcreteModel, Var, value
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

from scripts import (
    build_ro_coupled_reference,
    build_ro_hydraulic_surrogate,
    replay_ro_hydraulic_setup,
    sweep_ro_hydraulics,
    validate_ro_low_power,
    validate_ro_surrogate,
)
from scripts.validate_ro_surrogate import (
    default_operating_points,
    in_training_data,
    load_coupled_points,
    point_region,
    production_class,
    run_watertap_point,
    summarize_results,
)


@pytest.mark.unit
def test_default_points_cover_pump_off_onset_and_independent_700_m2():
    points = default_operating_points()
    assert 0.0 in points["p_pump_kw"].values
    assert {20.0, 30.0, 32.0, 60.0, 175.0}.issubset(set(points["p_pump_kw"]))
    assert {106.8, 106.9, 107.0}.issubset(set(points["p_pump_kw"]))
    assert set(points["membrane_area_m2"]) == {700.0}
    assert points["p_pump_kw"].is_monotonic_increasing


@pytest.mark.unit
def test_point_region_uses_serialized_input_bounds():
    bounds = {
        "p_pump_kw": [30.0, 175.0],
        "membrane_area_m2": [400.0, 1000.0],
    }
    assert point_region(30.0, 700.0, bounds) == "in_training_bounds"
    assert point_region(20.0, 700.0, bounds) == "extrapolation"
    assert point_region(100.0, 1100.0, bounds) == "extrapolation"


@pytest.mark.unit
def test_training_pair_detection_requires_exact_pair():
    data = pd.DataFrame({"p_pump_kw": [30.0, 40.0], "membrane_area_m2": [400.0, 700.0]})
    assert in_training_data(30.0, 400.0, data)
    assert not in_training_data(30.0, 700.0, data)


@pytest.mark.unit
def test_production_class_keeps_zero_negligible_and_production_distinct():
    assert production_class(0.0) == "zero"
    assert production_class(0.005) == "negligible"
    assert production_class(0.01) == "production"


@pytest.mark.unit
def test_coupled_points_accept_runtime_diagnostics_columns(tmp_path):
    source = tmp_path / "coupled.csv"
    pd.DataFrame({"p_pump_kw": [20.0, 35.0]}).to_csv(source, index=False)
    points = load_coupled_points(source)
    assert points["membrane_area_m2"].tolist() == [700.0, 700.0]
    assert points["p_pump_kw"].tolist() == [20.0, 35.0]


@pytest.mark.unit
def test_coupled_points_reject_missing_power_column(tmp_path):
    source = tmp_path / "bad.csv"
    pd.DataFrame({"time_s": [1.0]}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="p_pump_kw or pump_power_kw"):
        load_coupled_points(source)


@pytest.mark.unit
def test_summary_does_not_count_failed_solves_as_zero_flow(tmp_path):
    artifact = tmp_path / "artifact.json"
    training = tmp_path / "training.pkl"
    artifact.write_text("{}", encoding="utf-8")
    pd.DataFrame(
        {
            "p_pump_kw": [30.0],
            "membrane_area_m2": [700.0],
            "permeate_m3_h": [0.0],
        }
    ).to_pickle(training)
    results = pd.DataFrame(
        [
            {
                "water_tap_status": "solver_failure",
                "p_pump_kw": 30.0,
                "membrane_area_m2": 700.0,
                "input_region": "in_training_bounds",
                "production_class_agreement": None,
                "meaningful_false_positive": None,
                "watertap_production_class": "unknown_due_to_failure",
                "permeate_m3_h": float("nan"),
                "surrogate_permeate_m3_h": 0.2,
            },
            {
                "water_tap_status": "successful_zero_production",
                "p_pump_kw": 40.0,
                "membrane_area_m2": 700.0,
                "input_region": "in_training_bounds",
                "production_class_agreement": True,
                "meaningful_false_positive": False,
                "watertap_production_class": "zero",
                "permeate_m3_h": 0.0,
                "surrogate_pressure_bar_absolute_error": 0.0,
                "surrogate_permeate_m3_h_absolute_error": 0.0,
                "surrogate_recovery_absolute_error": 0.0,
                "surrogate_specific_energy_kwh_m3_absolute_error": float("nan"),
            },
            {
                "water_tap_status": "flux_residual_failure",
                "p_pump_kw": 59.0,
                "membrane_area_m2": 700.0,
                "input_region": "in_training_bounds",
                "production_class_agreement": None,
                "meaningful_false_positive": None,
                "watertap_production_class": "unknown_due_to_failure",
                "permeate_m3_h": 0.4,
                "surrogate_permeate_m3_h": 0.2,
            },
        ]
    )
    summary = summarize_results(results, artifact, training)
    assert summary["counts"]["successful_points"] == 1
    assert summary["counts"]["solver_failures"] == 1
    assert summary["counts"]["flux_residual_failures"] == 1
    assert summary["counts"]["water_tap_production_class_agreement_fraction"] == 1.0
    assert summary["counts"]["production_class_agreement_evaluable_points"] == 1
    assert summary["counts"]["meaningful_false_positive_evaluable_points"] == 1
    assert (
        summary["counts"]["unresolved_positive_surrogate_predictions_at_failed_points"]
        == 2
    )
    assert summary["unresolved_positive_surrogate_predictions"][0]["p_pump_kw"] == 30.0


@pytest.mark.unit
def test_flux_residual_check_uses_absolute_and_relative_tolerances():
    check = validate_ro_surrogate._flux_residual_check
    assert check(1e-8, 1.4e-9)[2] is False
    assert check(1.0e-6, 1.005e-6)[2] is True
    assert check(5e-13, 0.0)[2] is True
    assert check(2e-12, 0.0)[2] is False
    with pytest.raises(ValueError, match="Non-finite"):
        check(float("nan"), 1e-8)


@pytest.mark.unit
@pytest.mark.parametrize("elements", [None, 4])
def test_flux_diagnostics_match_watertap_transport_equations(elements):
    model, _ = validate_ro_surrogate._build_watertap_model(
        100.0, 700.0, 0.8, finite_elements=elements
    )
    unit = model.fs.unit
    diagnostics, _ = validate_ro_surrogate._local_flux_diagnostics(unit)
    for x in unit.difference_elements:
        for component, species in (("water", "H2O"), ("salt", "NaCl")):
            equation = unit.eq_flux_mass[0, x, "Liq", species].expr
            prefix = f"{component}_flux_x{x:g}"
            assert diagnostics[f"{prefix}_kg_m2_s"] == pytest.approx(value(equation.arg(0)))
            assert diagnostics[f"{prefix}_equation_rhs_kg_m2_s"] == pytest.approx(
                value(equation.arg(1))
            )


@pytest.mark.unit
def test_mixed_permeate_quality_reports_nacl_without_approving_it():
    unit = SimpleNamespace(
        mixed_permeate={
            0: SimpleNamespace(conc_mass_phase_comp={("Liq", "NaCl"): 3.44})
        }
    )
    concentration, status = validate_ro_surrogate._mixed_permeate_quality(unit, 0.4)
    assert concentration == pytest.approx(3440.0)
    assert status == "unassessed_no_project_limit"
    concentration, status = validate_ro_surrogate._mixed_permeate_quality(unit, 0.0)
    assert math.isnan(concentration)
    assert status == "not_applicable_no_production"
    unit.mixed_permeate[0].conc_mass_phase_comp["Liq", "NaCl"] = float("nan")
    with pytest.raises(ValueError, match="invalid mixed-permeate NaCl"):
        validate_ro_surrogate._mixed_permeate_quality(unit, 0.4)


@pytest.mark.unit
def test_initialization_failure_preserves_error_and_has_no_water_output(monkeypatch):
    class FailingUnit:
        def initialize(self):
            raise RuntimeError("initialization detail")

    class UnexpectedSolver:
        def solve(self, model):
            raise AssertionError("solver must not run after initialization failure")

    class FakeModel:
        fs = type("Flowsheet", (), {"unit": FailingUnit()})()

    monkeypatch.setattr(
        validate_ro_surrogate,
        "_build_watertap_model",
        lambda pump_kw, area_m2, pump_efficiency, relax_outlet_flux_bound,
        relax_water_recovery_bound: (
            FakeModel(),
            {},
        ),
    )
    result, continuation_state = run_watertap_point(
        30.0, 700.0, 0.8, UnexpectedSolver()
    )
    assert result["water_tap_status"] == "initialization_failure"
    assert result["failure_stage"] == "initialize"
    assert result["error_type"] == "RuntimeError"
    assert result["error_message"] == "initialization detail"
    assert "RuntimeError: initialization detail" in result["error_traceback"]
    assert "permeate_m3_h" not in result
    assert continuation_state is None


@pytest.mark.unit
@pytest.mark.parametrize("feed,pressure", [(8.5, 60.0), (17.0, 60.0), (8.5, 40.0)])
def test_hydraulic_model_fixes_independent_inlet_conditions(feed, pressure):
    model, _ = validate_ro_surrogate._build_hydraulic_model(700.0, feed, pressure)
    inlet = model.fs.unit.inlet
    water = inlet.flow_mass_phase_comp[0, "Liq", "H2O"]
    salt = inlet.flow_mass_phase_comp[0, "Liq", "NaCl"]
    assert water.fixed and salt.fixed and inlet.pressure[0].fixed
    assert value(water + salt) == pytest.approx(feed)
    assert value(salt) / feed == pytest.approx(0.035)
    assert value(inlet.pressure[0]) == pytest.approx(pressure * 1e5)


@pytest.mark.unit
def test_coupled_candidate_rejects_unchecked_loads_and_keeps_recovery_consistent():
    coupled = build_ro_coupled_reference
    artifact = {
        "format": coupled.FORMAT,
        "pump_knots_kw": [20, 30],
        "permeate_m3_h": [1, 2],
        "permeate_volume_m3_h": [1.1, 2.2],
        "feed_volume_m3_h": [20, 25],
        "retentate_volume_m3_h": [19, 23],
        "pressure_bar": [25, 35],
        "feed_outlet_pressure_bar": [15, 25],
        "recovery": [0.055, 0.088],
    }
    result = coupled.evaluate(artifact, 25)
    assert result["recovery"] == pytest.approx(1.65 / 22.5)
    assert result["specific_energy_kwh_m3"] == pytest.approx(25 / 1.5)
    for power in (19.99, 30.01, float("nan")):
        with pytest.raises(ValueError, match="outside"):
            coupled.evaluate(artifact, power)


@pytest.mark.unit
def test_assumed_hydraulics_match_nominal_and_leave_unchecked_production_blank():
    replay = replay_ro_hydraulic_setup
    setup = replay.Setup.size(pd.Series({
        "feed_volume_m3_h": 59.91424040099464,
        "feed_mass_flow_kg_s": 17.0,
        "permeate_volume_m3_h": 23.007336003602177,
        "pressure_bar": 75.0,
        "feed_outlet_pressure_bar": 55.161630194873226,
    }))
    nominal = setup.operating_point(160)
    assert nominal["inlet_bar_abs"] == pytest.approx(75)
    assert nominal["load_model_retentate_bar_abs"] == pytest.approx(55.161630194873226)
    point = replay.predict(setup, {"cells": []}, 32)
    delivered = (
        point["feed_m3_h"] * (point["inlet_bar_abs"] - replay.AMBIENT_BAR)
        / (36 * setup.pump_efficiency)
    )
    assert delivered == pytest.approx(32)
    assert point["status"] == "outside_checked_hydraulics"
    assert "surrogate_permeate_solution_m3_h" not in point


@pytest.mark.unit
def test_hydraulic_candidate_does_not_bridge_unchecked_cells():
    hydraulic = build_ro_hydraulic_surrogate
    artifact = {
        "format": hydraulic.FORMAT,
        "membrane_area_m2": 700,
        "cells": [
            {
                "feed_bounds_kg_s": [5, 6],
                "pressure_bounds_bar_abs": [30, 34],
                "corners": {
                    hydraulic.OUTPUTS[0]: [1, 3, 2, 6],
                    hydraulic.OUTPUTS[1]: [2, 4, 3, 7],
                    hydraulic.OUTPUTS[2]: [25, 28, 24, 27],
                },
            }
        ],
    }
    result = hydraulic.evaluate(artifact, 5.5, 32, 700)
    assert result == pytest.approx(dict(zip(hydraulic.OUTPUTS, (3, 4, 26))))
    with pytest.raises(ValueError, match="outside"):
        hydraulic.evaluate(artifact, 5.5, 34.01, 700)
    with pytest.raises(ValueError, match="membrane area"):
        hydraulic.evaluate(artifact, 5.5, 32, 701)


@pytest.mark.unit
def test_priority_power_sweep_retains_distinct_power_rows_at_pressure_cap(monkeypatch):
    sweep = sweep_ro_hydraulics
    monkeypatch.setattr(sweep, "PRIORITY_FEEDS_KG_S", (4.25, 17.0))
    monkeypatch.setattr(sweep, "PRIORITY_POWERS_KW", (50, 45, 20))

    def solve(solver, *, feeds, pressures_for_feed):
        return pd.DataFrame(
            [
                {"feed_mass_flow_kg_s": feed, "ro_inlet_pressure_bar_abs": pressure}
                for feed in feeds
                for pressure in pressures_for_feed(feed)
            ]
        )

    monkeypatch.setattr(sweep, "sweep", solve)
    frame = sweep.priority_power_sweep(None)
    assert len(frame) == 6
    capped = frame[frame["pressure_cap_applied"]]
    assert capped["shaft_power_kw"].tolist() == [50, 45]
    assert capped["ro_inlet_pressure_bar_abs"].tolist() == [75, 75]
    assert frame.loc[frame["shaft_power_kw"].eq(20), "priority_band"].eq("20_to_below_32_kw").all()
    fixed = frame[frame["feed_scenario"].eq("fixed_feed")]
    assert fixed["ro_inlet_pressure_bar_abs"].max() == pytest.approx(50 * 8 / 17)


@pytest.mark.unit
def test_hydraulic_sweep_keeps_failed_outputs_blank_and_resets_continuation(monkeypatch):
    sweep = sweep_ro_hydraulics
    monkeypatch.setattr(sweep, "FEED_RATES_KG_S", (8.5, 17.0))
    monkeypatch.setattr(sweep, "INLET_PRESSURES_BAR", (60.0, 40.0))
    monkeypatch.setattr(sweep, "_build_hydraulic_model", lambda _, feed, p: ((feed, p), {}))
    attempts = []

    def solve(model, settings, solver, seed, *, checked_reference):
        assert checked_reference
        attempts.append((model, seed))
        output = dict(
            feed_outlet_pressure_bar=37.0 if model[1] == 40.0 else 57.0,
            feed_volume_m3_h=30.0,
            permeate_m3_h=2.0,
            permeate_volume_m3_h=2.01,
        )
        if model[1] == 40.0:
            return dict(output, water_tap_status="flux_residual_failure"), None
        return dict(output, water_tap_status="successful_production"), {"seed": model[0]}

    monkeypatch.setattr(sweep, "_solve_watertap_model", solve)
    frame = sweep.sweep(None)
    assert attempts == [
        ((8.5, 60.0), None), ((8.5, 40.0), {"seed": 8.5}), ((8.5, 40.0), None),
        ((17.0, 60.0), None), ((17.0, 40.0), {"seed": 17.0}), ((17.0, 40.0), None),
    ]
    assert frame["accepted"].tolist() == [True, False, True, False]
    assert frame.loc[0, "channel_pressure_loss_bar"] == pytest.approx(3.0)
    assert frame.loc[1, "continuation_water_tap_status"] == "flux_residual_failure"
    assert pd.isna(frame.loc[1, "permeate_water_equivalent_m3_h"])
    assert pd.isna(frame.loc[1, "retentate_pressure_bar_abs"])


@pytest.mark.unit
def test_optimal_solution_with_failed_flux_check_is_not_accepted(monkeypatch):
    state = SimpleNamespace(pressure=3e6)
    mixed = SimpleNamespace(
        flow_mass_phase_comp={("Liq", "H2O"): 0.1},
        conc_mass_phase_comp={("Liq", "NaCl"): 3.44},
    )
    unit = SimpleNamespace(
        initialize=lambda: None,
        mixed_permeate={0: mixed},
        inlet=SimpleNamespace(pressure={0: 3e6}),
        recovery_vol_phase={(0, "Liq"): 0.1},
        recovery_mass_phase_comp={(0, "Liq", "H2O"): 0.1},
        flux_mass_phase_comp={(0, 1, "Liq", "H2O"): 1e-7},
        feed_side=SimpleNamespace(
            properties_in={0: state},
            properties_out={0: state},
            properties_interface={(0, 0): state, (0, 1): state},
        ),
        permeate_side={(0, 0): state, (0, 1): state},
    )
    model = SimpleNamespace(fs=SimpleNamespace(unit=unit))
    result = SolverResults()
    result.solver.status = SolverStatus.ok
    result.solver.termination_condition = TerminationCondition.optimal
    monkeypatch.setattr(validate_ro_surrogate, "_build_watertap_model", lambda *args: (model, {}))
    monkeypatch.setattr(validate_ro_surrogate, "_osmotic_pressure_bar", lambda state: 1.0)
    monkeypatch.setattr(
        validate_ro_surrogate,
        "_local_flux_diagnostics",
        lambda unit: ({"salt_flux_x1_residual_kg_m2_s": 8.6e-9}, ["salt_flux_x1"]),
    )
    monkeypatch.setattr(
        validate_ro_surrogate,
        "_snapshot_initial_values",
        lambda model: pytest.fail("Rejected solutions must not become warm-start seeds."),
    )
    output, seed = run_watertap_point(
        59.0, 700.0, 0.8, SimpleNamespace(solve=lambda model: result)
    )
    assert output["termination_condition"] == "optimal"
    assert output["water_tap_status"] == "flux_residual_failure"
    assert output["salt_flux_x1_residual_kg_m2_s"] == pytest.approx(8.6e-9)
    assert output["product_nacl_mg_l"] == pytest.approx(3440.0)
    assert output["failure_stage"] == "flux_residual_check"
    assert seed is None


@pytest.mark.unit
def test_low_power_validation_does_not_score_rejected_results_or_anchor(tmp_path, monkeypatch):
    rows = pd.DataFrame(
        {
            "p_pump_kw": [100.0, 107.5, 108.0],
            "water_tap_status": ["flux_residual_failure", "successful_production", "successful_production"],
            "reference_scan_status": [None, "passed", "passed"],
            "permeate_m3_h": [100.0, 9.0, 25.0],
            "pressure_bar": [40.0, 50.0, 51.0],
        }
    )
    run = validate_ro_low_power
    monkeypatch.setattr(run, "collect_reference", lambda powers, split: rows.copy())
    monkeypatch.setattr(run, "_sha256", lambda path: "test")
    monkeypatch.setattr(
        run,
        "ARTIFACTS",
        SimpleNamespace(
            ro_surrogate="legacy",
            checked_ro_surrogate="checked",
            eval_ro_with_source=lambda power, area: (
                {"permeate_m3_h": 9.0, "pressure_bar": 50.0}, "legacy_unvalidated"
            ),
        ),
    )
    run.validate(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["checked_count"] == 1
    assert summary["unresolved_count"] == 1
    assert summary["permeate_mae_m3_h"] == 0
    assert not summary["sampled_range_passed"]
    comparison = pd.read_csv(tmp_path / "comparison.csv")
    assert pd.isna(comparison.loc[0, "permeate_m3_h"])
    assert pd.isna(comparison.loc[0, "absolute_error_permeate_m3_h"])


@pytest.mark.unit
def test_warm_start_updates_only_unfixed_variables():
    model = ConcreteModel()
    model.free_value = Var(initialize=1.0)
    model.fixed_value = Var(initialize=2.0)
    model.fixed_value.fix()

    validate_ro_surrogate._apply_initial_values(
        model,
        {
            "free_value": 3.0,
            "fixed_value": 4.0,
            "not_a_model_variable": 5.0,
        },
    )

    assert value(model.free_value) == 3.0
    assert value(model.fixed_value) == 2.0


@pytest.mark.unit
def test_comparison_uses_descending_warm_starts_and_preserves_input_order(monkeypatch):
    points = pd.DataFrame(
        {
            "p_pump_kw": [100.0, 120.0, 110.0],
            "membrane_area_m2": [700.0, 700.0, 700.0],
            "input_source": ["test"] * 3,
            "input_row": [1, 2, 3],
        }
    )
    calls = []

    def fake_run(
        pump_kw,
        area_m2,
        pump_efficiency,
        solver,
        initial_values=None,
        warm_start_source_pump_kw=None,
        relax_outlet_flux_bound=False,
        relax_water_recovery_bound=False,
    ):
        calls.append(
            (
                pump_kw,
                initial_values,
                warm_start_source_pump_kw,
                relax_outlet_flux_bound,
                relax_water_recovery_bound,
            )
        )
        if pump_kw == 110.0:
            return (
                {
                    "water_tap_status": "flux_residual_failure",
                    "permeate_m3_h": 0.5,
                    "pressure_bar": 10.0,
                    "recovery": 0.1,
                },
                None,
            )
        return (
            {
                "water_tap_status": "successful_production",
                "permeate_m3_h": 1.0,
                "pressure_bar": 10.0,
                "recovery": 0.1,
                "specific_energy_kwh_m3": 1.0,
            },
            {"seed_power": pump_kw},
        )

    monkeypatch.setattr(validate_ro_surrogate, "run_watertap_point", fake_run)
    monkeypatch.setattr(
        validate_ro_surrogate,
        "evaluate_surrogate",
        lambda pump_kw, area_m2: {
            "permeate_m3_h": 1.0,
            "pressure_bar": 10.0,
            "recovery": 0.1,
            "specific_energy_kwh_m3": 1.0,
        },
    )
    training = pd.DataFrame(
        {"p_pump_kw": [30.0], "membrane_area_m2": [400.0]}
    )
    result = validate_ro_surrogate.compare_points(
        points,
        training,
        solver=object(),
        bounds={"p_pump_kw": [30.0, 175.0], "membrane_area_m2": [400.0, 1000.0]},
        relax_outlet_flux_bound=True,
        relax_water_recovery_bound=True,
    )

    assert [call[0] for call in calls] == [120.0, 110.0, 100.0]
    assert calls[0][1:] == (None, None, True, True)
    assert calls[1][1:] == ({"seed_power": 120.0}, 120.0, True, True)
    assert calls[2][1:] == ({"seed_power": 120.0}, 120.0, True, True)
    rejected = result.loc[result["p_pump_kw"] == 110.0].iloc[0]
    assert rejected["watertap_production_class"] == "unknown_due_to_failure"
    assert pd.isna(rejected["surrogate_permeate_m3_h_absolute_error"])
    assert set(result["outlet_flux_bound_mode"]) == {"relaxed_diagnostic"}
    assert set(result["water_recovery_bound_mode"]) == {"relaxed_diagnostic"}
    assert result["p_pump_kw"].tolist() == [100.0, 120.0, 110.0]


@pytest.mark.unit
def test_relaxed_flux_mode_changes_only_outlet_water_flux_lower_bound():
    default, default_settings = validate_ro_surrogate._build_watertap_model(
        106.8, 700.0, 0.8
    )
    relaxed, relaxed_settings = validate_ro_surrogate._build_watertap_model(
        106.8, 700.0, 0.8, relax_outlet_flux_bound=True
    )
    default_flux = default.fs.unit.flux_mass_phase_comp
    relaxed_flux = relaxed.fs.unit.flux_mass_phase_comp
    for index in default_flux:
        if index == (0, 1, "Liq", "H2O"):
            assert relaxed_flux[index].lb == 1e-7
            assert default_flux[index].lb == 1e-4
        else:
            assert relaxed_flux[index].lb == default_flux[index].lb
        assert relaxed_flux[index].ub == default_flux[index].ub
    assert default_settings["outlet_water_flux_lower_bound_kg_m2_s"] == 1e-4
    assert relaxed_settings["outlet_water_flux_lower_bound_kg_m2_s"] == 1e-7


@pytest.mark.unit
def test_relaxed_recovery_changes_only_water_recovery_lower_bound():
    flux_only, flux_settings = validate_ro_surrogate._build_watertap_model(
        60.0, 700.0, 0.8, relax_outlet_flux_bound=True
    )
    relaxed, relaxed_settings = validate_ro_surrogate._build_watertap_model(
        60.0,
        700.0,
        0.8,
        relax_outlet_flux_bound=True,
        relax_water_recovery_bound=True,
    )
    default_recovery = flux_only.fs.unit.recovery_mass_phase_comp
    relaxed_recovery = relaxed.fs.unit.recovery_mass_phase_comp
    for index in default_recovery:
        if index == (0, "Liq", "H2O"):
            assert default_recovery[index].lb == 0.01
            assert relaxed_recovery[index].lb == 1e-4
        else:
            assert relaxed_recovery[index].lb == default_recovery[index].lb
        assert relaxed_recovery[index].ub == default_recovery[index].ub
    assert flux_settings["water_mass_recovery_lower_bound"] == 0.01
    assert relaxed_settings["water_mass_recovery_lower_bound"] == 1e-4


@pytest.mark.unit
def test_recovery_relaxation_requires_outlet_flux_relaxation():
    with pytest.raises(ValueError, match="requires the outlet-flux relaxation"):
        validate_ro_surrogate._build_watertap_model(
            60.0, 700.0, 0.8, relax_water_recovery_bound=True
        )
