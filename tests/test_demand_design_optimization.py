import math

from watertap_contrib.wec_ro.simulation.demand_design_optimization import (
    DemandInput,
    ScaleSearchConfig,
    demand_to_m3_day,
    optimize_wec_for_water_demand,
    required_pump_power_kw,
)
from watertap_contrib.wec_ro.simulation.wec_runtime import SeaState


def test_demand_unit_conversion_gpd_matches_m3_day():
    gpd = 100000.0
    m3_day_from_gpd = demand_to_m3_day(gpd, "gpd")
    m3_day_direct = demand_to_m3_day(m3_day_from_gpd, "m3_day")
    assert math.isclose(m3_day_from_gpd, m3_day_direct, rel_tol=1e-12)


def test_required_pump_power_formula():
    req = required_pump_power_kw(
        water_demand_value=100.0,
        water_demand_unit="m3_day",
        ro_specific_energy_kwh_m3=5.0,
        uptime_target=1.0,
    )
    assert math.isclose(req, 100.0 * 5.0 / 24.0, rel_tol=1e-12)


def test_optimize_wec_for_demand_synthetic_backend():
    demand = DemandInput(
        water_demand_value=25000.0,
        water_demand_unit="gpd",
        ro_specific_energy_kwh_m3=5.0,
        uptime_target=0.9,
    )
    search = ScaleSearchConfig(
        wec_backend="synthetic",
        scale_min=1.0,
        scale_max=3.0,
        n_scale_samples=3,
    )
    states = [
        SeaState(1.0, 6.0, 0.6),
        SeaState(2.0, 8.0, 0.4),
    ]

    out = optimize_wec_for_water_demand(demand=demand, search=search, sea_states=states)

    assert out["selected_scale_factor"] >= 1.0
    assert out["selected_scale_factor"] <= 3.0
    assert out["required_pump_kw"] > 0.0
    assert out["available_mean_pump_kw"] >= 0.0
    assert len(out["scale_sweep"]) == 3

    dims = out["wec_dimensions"]
    assert math.isclose(dims["r1_m"], 0.88 * out["selected_scale_factor"], rel_tol=1e-12)
    assert math.isclose(dims["r2_m"], 0.35 * out["selected_scale_factor"], rel_tol=1e-12)
