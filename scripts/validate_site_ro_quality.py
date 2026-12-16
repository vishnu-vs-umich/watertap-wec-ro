"""Screen site feed conditions with the coupled WaterTAP RO reference.

Feed concentration is NaCl in g/L. Membrane transport coefficients are fixed,
and the assumed reference hardware and positive outlet-flux bound are retained.
The sweep is not surrogate validation or proof of feasibility between samples.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from idaes.core.util.scaling import constraint_scaling_transform
from pyomo.environ import Constraint, value
from watertap.core.solvers import get_solver

from scripts.build_ro_candidate import AREA_M2, SOLVER_OPTIONS
from scripts.build_ro_coupled_reference import POWER_TOL_KW, VALVE_TOL_BAR
from scripts.replay_ro_hydraulic_setup import AMBIENT_BAR, NOMINAL_POWER_KW, Setup
from scripts.validate_ro_surrogate import _build_hydraulic_model, _solve_watertap_model

ROOT = Path(__file__).resolve().parents[1]


def solve_point(setup, solver, power_kw, salinity_g_l, temperature_c, seed=None):
    guess = setup.operating_point(power_kw)
    model, settings = _build_hydraulic_model(
        AREA_M2, guess["feed_kg_s"], guess["inlet_bar_abs"]
    )
    unit = model.fs.unit
    inlet = unit.feed_side.properties_in[0]
    outlet = unit.feed_side.properties_out[0]
    water = unit.inlet.flow_mass_phase_comp[0, "Liq", "H2O"]
    salt = unit.inlet.flow_mass_phase_comp[0, "Liq", "NaCl"]
    pressure = unit.inlet.pressure[0]
    unit.inlet.temperature[0].fix(temperature_c + 273.15)
    unit.flux_mass_phase_comp[0, 1, "Liq", "H2O"].setlb(5e-5)
    settings["outlet_water_flux_lower_bound_kg_m2_s"] = 5e-5
    settings["feed_salinity_g_per_l"] = salinity_g_l
    settings["feed_temperature_K"] = temperature_c + 273.15

    if seed is None:
        fraction_guess = salinity_g_l / 1000.0
        salt.fix(guess["feed_kg_s"] * fraction_guess)
        water.fix(guess["feed_kg_s"] * (1 - fraction_guess))
        initial, seed = _solve_watertap_model(
            model, settings, solver, None, checked_reference=True
        )
        if seed is None:
            return initial, None
        seed.update({v.name: value(v) for v in (water, salt, pressure)})

    for variable in (water, salt, pressure):
        variable.unfix()
    feed_m3_h = 3600 * inlet.flow_vol_phase["Liq"]
    retentate_m3_h = 3600 * outlet.flow_vol_phase["Liq"]
    pump_power = feed_m3_h * (pressure / 1e5 - AMBIENT_BAR) / (
        36 * setup.pump_efficiency
    )
    valve_residual = (
        outlet.pressure / 1e5 - AMBIENT_BAR - setup.valve_coefficient * retentate_m3_h**2
    )
    model.feed_salt_concentration = Constraint(
        expr=inlet.conc_mass_phase_comp["Liq", "NaCl"] == salinity_g_l
    )
    model.pump_power = Constraint(expr=pump_power == power_kw)
    model.retentate_valve = Constraint(expr=valve_residual == 0)
    constraint_scaling_transform(model.feed_salt_concentration, 1 / salinity_g_l)
    constraint_scaling_transform(model.pump_power, 1 / NOMINAL_POWER_KW)
    constraint_scaling_transform(model.retentate_valve, 1 / setup.nominal_inlet_bar_abs)
    result, next_seed = _solve_watertap_model(
        model, settings, solver, seed, checked_reference=True, pump_kw=power_kw
    )
    if next_seed is None:
        return result, None

    actual_concentration = value(inlet.conc_mass_phase_comp["Liq", "NaCl"])
    power_residual = value(pump_power) - power_kw
    pressure_bar = value(pressure) / 1e5
    volume = value(feed_m3_h)
    quality = result["product_nacl_mg_l"]
    accepted = (
        abs(actual_concentration - salinity_g_l) <= 1e-4
        and abs(power_residual) <= POWER_TOL_KW
        and abs(value(valve_residual)) <= VALVE_TOL_BAR
        and AMBIENT_BAR < pressure_bar <= setup.nominal_inlet_bar_abs + VALVE_TOL_BAR
        and 0 < volume <= setup.nominal_feed_m3_h + 1e-6
        and result["net_driving_pressure_x1_bar"] > 0
        and math.isfinite(quality)
    )
    result.update(
        feed_concentration_actual_g_l=actual_concentration,
        shaft_power_residual_kw=power_residual,
        valve_residual_bar=value(valve_residual),
        accepted=accepted,
        product_meets_400_mg_l=quality <= 400 if accepted else None,
    )
    if not accepted:
        result["water_tap_status"] = "coupled_acceptance_failure"
        result["error_message"] = "Feed concentration, hydraulic, pressure or quality checks failed."
        return result, None
    return result, next_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, required=True,
                        help="WaterTAP coupled reference sensitivity_summary.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--salinity", type=float, nargs="+", required=True, help="Feed NaCl, g/L")
    parser.add_argument("--temperature", type=float, nargs="+", required=True, help="Feed temperature, C")
    parser.add_argument("--power", type=float, nargs="+", required=True, help="Pump-shaft power, kW")
    args = parser.parse_args()
    if any(not math.isfinite(x) or not 0 < x < 1000 for x in args.salinity):
        parser.error("Salinity must be finite and between 0 and 1000 g/L.")
    if any(not math.isfinite(x) or x <= -273.15 for x in args.temperature):
        parser.error("Temperature must be finite and above absolute zero.")
    if any(not math.isfinite(x) or not 20 <= x <= 160 for x in args.power):
        parser.error("Power must be finite and between 20 and 160 kW.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    setup = Setup(**json.loads(args.setup.read_text(encoding="utf-8"))["setup"])
    solver = get_solver(options=SOLVER_OPTIONS.copy())
    rows = []
    for salinity in args.salinity:
        for temperature in args.temperature:
            seed = None
            for power in sorted(set(args.power), reverse=True):
                result, seed = solve_point(setup, solver, power, salinity, temperature, seed)
                result.setdefault("accepted", False)
                result.setdefault("product_meets_400_mg_l", None)
                rows.append(dict(salinity_g_l=salinity, temperature_c=temperature,
                                 power_kw=power, **result))
                print(f"{salinity:g} g/L, {temperature:g} C, {power:g} kW: "
                      f"{result['water_tap_status']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
