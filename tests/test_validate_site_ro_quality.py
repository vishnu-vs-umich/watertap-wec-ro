import pytest
from watertap.core.solvers import get_solver

from scripts.build_ro_candidate import SOLVER_OPTIONS
from scripts.replay_ro_hydraulic_setup import Setup
from scripts.validate_site_ro_quality import solve_point


@pytest.mark.component
def test_site_quality_uses_feed_concentration_and_flags_noncompliant_water():
    setup = Setup(
        nominal_feed_m3_h=59.91424040099464,
        nominal_feed_kg_s=17.0,
        nominal_inlet_bar_abs=75.0,
        pump_efficiency=0.7695937371507449,
        valve_coefficient=0.03970134954356354,
        channel_coefficient=0.00846497239619526,
        permeance=0.637895459298342,
    )
    solver = get_solver(options=SOLVER_OPTIONS.copy())
    good, seed = solve_point(setup, solver, 96, 41, 22)
    assert seed is not None
    assert good["accepted"]
    assert good["feed_concentration_actual_g_l"] == pytest.approx(41, abs=1e-4)
    assert good["net_driving_pressure_x1_bar"] > 0
    assert good["product_meets_400_mg_l"] is True

    bad, seed = solve_point(setup, solver, 64, 41, 22, seed)
    assert seed is not None
    assert bad["accepted"]
    assert bad["feed_concentration_actual_g_l"] == pytest.approx(41, abs=1e-4)
    assert bad["product_nacl_mg_l"] > 400
    assert bad["product_meets_400_mg_l"] is False
