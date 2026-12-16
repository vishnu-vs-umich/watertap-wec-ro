"""Probe low-power WaterTAP RO with two spatial meshes; do not fit a surrogate."""

import argparse
from pathlib import Path

import pandas as pd
from pyomo.environ import check_optimal_termination, value
from pyomo.util.infeasible import find_infeasible_bounds, find_infeasible_constraints
from watertap.core.solvers import get_solver

from build_ro_candidate import AREA_M2, ROOT, SOLVER_OPTIONS
from validate_ro_surrogate import (
    _apply_initial_values,
    _build_watertap_model,
    _local_flux_diagnostics,
    _snapshot_initial_values,
    error_record,
    ro_runner,
)

POWERS_KW = (
    160,
    150,
    120,
    108,
    105,
    100,
    95,
    90,
    85,
    80,
    75,
    70,
    65,
    60,
    55,
    50,
    45,
    40,
    35,
    32,
    20,
)


def probe(elements, mode):
    seed = None
    seed_power = None
    solver = get_solver(options=SOLVER_OPTIONS.copy())
    rows = []
    powers = (160, 108) if mode == "original" else POWERS_KW
    for power in powers:
        row = {
            "finite_elements": elements,
            "bound_mode": mode,
            "p_pump_kw": power,
            "membrane_area_m2": AREA_M2,
            "seed_pump_kw": seed_power,
        }
        stage = "build"
        try:
            model, settings = _build_watertap_model(
                power,
                AREA_M2,
                ro_runner.DEFAULT_PUMP_EFFICIENCY,
                finite_elements=elements,
            )
            unit = model.fs.unit
            row.update(settings)
            if mode != "original":
                # WaterTAP's 1D total-drop floor is -10 bar; the matched
                # 0D runs already predict about 20–24 bar of loss.
                unit.deltaP[0].setlb(-75e5)
            row["total_pressure_drop_lower_bound_bar"] = unit.deltaP[0].lb / 1e5
            if mode == "drop_and_flux_floors_relaxed":
                for x in unit.difference_elements:
                    unit.flux_mass_phase_comp[0, x, "Liq", "H2O"].setlb(1e-9)
                    unit.flux_mass_phase_comp[0, x, "Liq", "NaCl"].setlb(0)
                unit.recovery_mass_phase_comp[0, "Liq", "H2O"].setlb(1e-6)
                row.update(
                    outlet_water_flux_lower_bound_kg_m2_s=1e-9,
                    water_mass_recovery_lower_bound=1e-6,
                )
            stage = "initialize"
            if seed is None:
                unit.initialize()
            else:
                _apply_initial_values(model, seed)
            stage = "solve"
            result = solver.solve(model)
            row.update(
                solver_status=str(result.solver.status),
                termination_condition=str(result.solver.termination_condition),
                solver_message=str(result.solver.message or ""),
            )
            if not check_optimal_termination(result):
                row["status"] = "nonoptimal"
            else:
                stage = "checks"
                _, failures = _local_flux_diagnostics(unit)
                constraint_failures = [
                    c.name for c, _, _ in find_infeasible_constraints(model, tol=1e-7)
                ]
                bound_failures = [
                    v.name for v, _ in find_infeasible_bounds(model, tol=1e-7)
                ]
                row.update(
                    flux_check_failures=", ".join(failures),
                    constraint_scan_failures=", ".join(constraint_failures),
                    bound_scan_failures=", ".join(bound_failures),
                    minimum_local_water_flux_kg_m2_s=min(
                        value(unit.flux_mass_phase_comp[0, x, "Liq", "H2O"])
                        for x in unit.difference_elements
                    ),
                    pressure_drop_bar=value(unit.deltaP[0]) / 1e5,
                )
                if failures or constraint_failures or bound_failures:
                    row["status"] = "numerical_check_failure"
                else:
                    mixed = unit.mixed_permeate[0]
                    row.update(
                        status="checked_solution",
                        permeate_m3_h=3.6
                        * value(mixed.flow_mass_phase_comp["Liq", "H2O"]),
                        product_nacl_mg_l=1000
                        * value(mixed.conc_mass_phase_comp["Liq", "NaCl"]),
                        recovery=value(unit.recovery_vol_phase[0, "Liq"]),
                    )
                    seed = _snapshot_initial_values(model)
                    seed_power = power
        except Exception as exc:
            row.update(status=f"{stage}_exception", **error_record(exc))
        print(f"{elements=} {mode=} {power=}: {row['status']}", flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "ro_spatial_probe.csv"
    )
    output = parser.parse_args().output
    modes = ("original", "drop_floor_relaxed", "drop_and_flux_floors_relaxed")
    rows = [row for mesh in (10, 20) for mode in modes for row in probe(mesh, mode)]
    pd.DataFrame(rows).to_csv(output, index=False)
