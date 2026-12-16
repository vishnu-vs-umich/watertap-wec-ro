"""Reproduce the strict 700-m² WaterTAP low-power bound-sensitivity probe."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import pandas as pd
from pyomo.environ import check_optimal_termination, value
from pyomo.util.infeasible import find_infeasible_bounds, find_infeasible_constraints
from watertap.core.solvers import get_solver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_ro_surrogate import (
    _apply_initial_values,
    _build_watertap_model,
    _local_flux_diagnostics,
    _snapshot_initial_values,
)


def eq_residual(constraint):
    expr = constraint.expr
    lhs = float(value(expr.arg(0)))
    rhs = float(value(expr.arg(1)))
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-8)


def run():
    cases = [
        (
            "original",
            1e-4,
            1e-8,
            1e-2,
            [
                175,
                160,
                159.375,
                159,
                155,
                150,
                145,
                140,
                135,
                130,
                125,
                120,
                115,
                110,
                108,
                107.5,
                107.2,
                107.1,
                107.05,
                107,
                106.9,
                106.8,
                105,
                100,
                70,
            ],
        ),
        (
            "diagnostic_existing",
            1e-7,
            1e-8,
            1e-4,
            [
                70,
                65,
                62,
                60,
                59.8,
                59.5,
                59.3,
                59.2,
                59.1,
                59,
                58.95,
                58.9,
                58.8,
                58.5,
                58,
                50,
                30,
                20,
            ],
        ),
        (
            "diagnostic_lower_water",
            1e-9,
            1e-8,
            1e-4,
            [70, 60, 59.8, 59.5, 59.3, 59.2, 59.1, 59, 58.95, 58.9],
        ),
        (
            "diagnostic_lower_salt",
            1e-7,
            0,
            1e-4,
            [70, 60, 59.8, 59.5, 59.3, 59.2, 59.1, 59, 58.95, 58.9],
        ),
        (
            "diagnostic_lower_both",
            1e-9,
            0,
            1e-4,
            [
                70,
                65,
                62,
                60,
                59.8,
                59.5,
                59.3,
                59.2,
                59.1,
                59,
                58.98,
                58.95,
                58.9,
                58.8,
                58.5,
                58,
                50,
                30,
                20,
            ],
        ),
    ]
    solver = get_solver(
        options={"tol": 1e-10, "constr_viol_tol": 1e-12, "max_iter": 2000}
    )
    rows = []
    for mode, water_lb, salt_lb, recovery_lb, powers in cases:
        seed = None
        seed_power = None
        for power in powers:
            row = {
                "mode": mode,
                "p_pump_kw": power,
                "membrane_area_m2": 700,
                "outlet_water_flux_lb_kg_m2_s": water_lb,
                "outlet_salt_flux_lb_kg_m2_s": salt_lb,
                "water_recovery_lb": recovery_lb,
                "solver_tol": 1e-10,
                "solver_constr_viol_tol": 1e-12,
                "seed_pump_kw": seed_power,
                "strategy": (
                    "initialize_then_solve" if seed is None else "direct_continuation"
                ),
            }
            try:
                model, settings = _build_watertap_model(power, 700.0, 0.8)
                u = model.fs.unit
                u.flux_mass_phase_comp[0, 1, "Liq", "H2O"].setlb(water_lb)
                u.flux_mass_phase_comp[0, 1, "Liq", "NaCl"].setlb(salt_lb)
                u.recovery_mass_phase_comp[0, "Liq", "H2O"].setlb(recovery_lb)
                if seed is None:
                    u.initialize()
                else:
                    _apply_initial_values(model, seed)
                result = solver.solve(model)
                row["solver_status"] = str(result.solver.status)
                row["termination_condition"] = str(result.solver.termination_condition)
                row["solver_message"] = str(result.solver.message or "")
                row["feed_pressure_bar"] = settings["feed_pressure_bar"]
                if not check_optimal_termination(result):
                    row["status"] = "nonoptimal"
                    # These are failed solver iterates, not feasible model outputs.
                    for field, expression in (
                        (
                            "failed_iterate_water_flux_x1",
                            u.flux_mass_phase_comp[0, 1, "Liq", "H2O"],
                        ),
                        (
                            "failed_iterate_salt_flux_x1",
                            u.flux_mass_phase_comp[0, 1, "Liq", "NaCl"],
                        ),
                        (
                            "failed_iterate_feed_interface_nacl_x1",
                            u.feed_side.properties_interface[0, 1].conc_mass_phase_comp[
                                "Liq", "NaCl"
                            ],
                        ),
                        (
                            "failed_iterate_permeate_nacl_x1",
                            u.permeate_side[0, 1].conc_mass_phase_comp["Liq", "NaCl"],
                        ),
                    ):
                        row[field] = value(expression, exception=False)
                else:
                    diag, failures = _local_flux_diagnostics(u)
                    row.update(diag)
                    row["failed_flux_checks"] = ", ".join(failures)
                    row["status"] = (
                        "flux_check_failure" if failures else "accepted_diagnostic"
                    )
                    row["water_m3_h"] = (
                        value(u.mixed_permeate[0].flow_mass_phase_comp["Liq", "H2O"])
                        * 3.6
                    )
                    row["nacl_mg_l"] = (
                        value(u.mixed_permeate[0].conc_mass_phase_comp["Liq", "NaCl"])
                        * 1000
                    )
                    row["rejection"] = value(u.rejection_phase_comp[0, "Liq", "NaCl"])
                    row["water_mass_recovery"] = value(
                        u.recovery_mass_phase_comp[0, "Liq", "H2O"]
                    )
                    row["permeate_outlet_nacl_g_l"] = value(
                        u.permeate_side[0, 1].conc_mass_phase_comp["Liq", "NaCl"]
                    )
                    row["feed_interface_outlet_nacl_g_l"] = value(
                        u.feed_side.properties_interface[0, 1].conc_mass_phase_comp[
                            "Liq", "NaCl"
                        ]
                    )
                    row["net_driving_pressure_outlet_bar"] = (
                        value(u.feed_side.properties[0, 1].pressure)
                        - value(u.permeate_side[0, 1].pressure)
                        - value(
                            u.feed_side.properties_interface[0, 1].pressure_osm_phase[
                                "Liq"
                            ]
                        )
                        + value(u.permeate_side[0, 1].pressure_osm_phase["Liq"])
                    ) / 1e5
                    row["cp_max_relative_residual"] = max(
                        eq_residual(u.eq_concentration_polarization[0, x, "NaCl"])
                        for x in (0, 1)
                    )
                    row["water_permeate_production_relative_residual"] = eq_residual(
                        u.eq_permeate_production[0, "Liq", "H2O"]
                    )
                    row["salt_permeate_production_relative_residual"] = eq_residual(
                        u.eq_permeate_production[0, "Liq", "NaCl"]
                    )
                    row["constraint_violations_at_1e_7_stored_units"] = len(
                        list(find_infeasible_constraints(model, tol=1e-7))
                    )
                    row["variable_bound_violations_at_1e_7_stored_units"] = len(
                        list(find_infeasible_bounds(model, tol=1e-7))
                    )
                    if not failures:
                        seed = _snapshot_initial_values(model)
                        seed_power = power
            except Exception as exc:
                row["status"] = "exception"
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc()
            print(
                f"{mode} {power}: {row['status']} {row.get('termination_condition', '')}",
                flush=True,
            )
            rows.append(row)
    target = ROOT / "results" / "ro_low_power_investigation"
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        target / "strict_continuation_sensitivity.csv", index=False
    )
    (target / "method.json").write_text(
        json.dumps(
            {
                "models": "ReverseOsmosis0D; only listed outlet flux and water-recovery lower bounds differ",
                "base_conditions": "700 m2, 17 kg/s, 35 g/L nominal salinity, 298.15 K, pump efficiency 0.8, permeate pressure 101325 Pa",
                "solver_options": {
                    "tol": 1e-10,
                    "constr_viol_tol": 1e-12,
                    "max_iter": 2000,
                },
                "strategy": "Initialize first point, then directly solve from last point accepted by optimal termination and local water/salt flux residual checks.",
                "constraint_scan": "Pyomo absolute violation scan at 1e-7 in each constraint or variable's stored units; complementary only, not a dimensionless universal tolerance.",
                "warning": "Diagnostic modified bounds are not established physical limits; unsolved points are unknown, not zero production.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Results: {target}", flush=True)


if __name__ == "__main__":
    run()
