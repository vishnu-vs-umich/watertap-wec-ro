import json

import numpy as np
import pandas as pd
import pytest

from scripts import build_ro_candidate
from scripts.audit_seastack_ro_trace import audit_low_power
from scripts.build_ro_candidate import fit_candidate, power_splits
from scripts.test_ro_low_power_extension import ANCHOR_KW, HOLDOUT_KW, TRAINING_KW
from scripts.validate_ro_low_power import POWERS_KW


def test_low_extension_holdouts_are_fresh_and_cover_each_knot_interval():
    assert len(set(HOLDOUT_KW)) == len(HOLDOUT_KW) >= 20
    assert set(HOLDOUT_KW).isdisjoint((*POWERS_KW, *TRAINING_KW, ANCHOR_KW))
    knots = (*TRAINING_KW, ANCHOR_KW)
    assert min(knots) < min(HOLDOUT_KW) < max(HOLDOUT_KW) < max(knots)
    for low, high in zip(knots, knots[1:]):
        assert any(low < power < high for power in HOLDOUT_KW)
from scripts.replay_ro_candidate import read_intervals, replay


@pytest.fixture
def candidate():
    return fit_candidate(
        pd.DataFrame(
            {
                "p_pump_kw": [110.0, 108.0],
                "permeate_m3_h": [12.0, 10.0],
                "permeate_volume_m3_h": [12.24, 10.20],
                "feed_volume_m3_h": [60.0, 60.0],
            }
        )
    )


@pytest.mark.unit
def test_holdout_has_independent_interpolation_points():
    training, holdout = power_splits()
    assert len(np.unique(holdout)) >= 20
    assert not np.intersect1d(training, holdout).size
    assert training.min() < holdout.min() < holdout.max() < training.max()


@pytest.mark.unit
def test_cap_extension_holds_out_the_trace_maximum():
    training, holdout = power_splits(check_pressure_cap=True)
    assert not np.intersect1d(training, holdout).size
    assert 159.375 in training and training.max() > 160
    assert 160 in holdout


@pytest.mark.unit
def test_low_power_audit_does_not_interpret_undefined_feed_proxy_as_zero(candidate):
    frame = pd.DataFrame(
        {
            "time_s": [0, 2, 5, 9, 10],
            "p_pump_kw": [0, 40, 100, 109, 40],
            "pressure_bar": [0, 0, 20, 51, 0],
            "water_m3_h": [0, 0, 6, 11, 0],
            "recovery": [0, 0, 0.1, 0.2, 0],
            "omega_rad_s": [0, 1, 1, 1, 1],
        }
    )
    summary = audit_low_power(frame, candidate)
    assert summary["low_power_delivered_seconds"] == 7
    assert summary["surrogate_zero_pressure_seconds"] == 3
    assert summary["surrogate_feed_proxy_available_seconds"] == 4
    assert summary["surrogate_feed_proxy_median_l_s"] == pytest.approx(6 / 0.1 / 3.6)


@pytest.mark.unit
def test_replay_weights_intervals_and_excludes_unsupported_points(tmp_path, candidate):
    path = tmp_path / "trace.csv"
    path.write_text(
        "time_s,p_pump_kw,pump_on\n0,0,0\n2,20,1\n5,109,1\n9,160,1\n10,109,1\n",
        encoding="utf-8",
    )
    summary = replay(read_intervals(path), candidate, candidate.evaluate)
    assert summary["pump_on_time_fraction_supported"] == pytest.approx(4 / 8)
    assert summary["run_time_fraction_supported"] == pytest.approx(4 / 10)
    assert summary["pump_on_energy_fraction_supported"] == pytest.approx(
        (109 * 4) / (20 * 3 + 109 * 4 + 160)
    )
    assert summary["in_range_only"]["candidate"][
        "water_equivalent_subtotal_m3"
    ] == pytest.approx(11 * 4 / 3600)


@pytest.mark.unit
def test_candidate_interpolates_flow_and_uses_distinct_recovery_volume(candidate):
    result = candidate.evaluate(109.0, 700.0)
    assert result["permeate_m3_h"] == pytest.approx(11.0)
    assert result["recovery"] == pytest.approx(11.22 / 60.0)
    assert result["specific_energy_kwh_m3"] == pytest.approx(109.0 / 11.0)
    assert result["pressure_bar"] == pytest.approx(51.294117647)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("power", "area"), [(20, 700), (175, 700), (109, 699), (float("nan"), 700)]
)
def test_candidate_rejects_unsupported_inputs(candidate, power, area):
    with pytest.raises(ValueError, match="Outside candidate envelope"):
        candidate.evaluate(power, area)


@pytest.mark.unit
def test_reference_retries_same_power_without_reusing_failed_seed(monkeypatch):
    calls = []

    def solve(power, area, efficiency, solver, **kwargs):
        calls.append((power, kwargs.get("initial_values"), solver))
        assert kwargs["checked_reference"]
        if power == 109 and kwargs.get("initial_values"):
            return {
                "water_tap_status": "solver_failure",
                "error_message": "detail",
            }, None
        return {"water_tap_status": "successful_production"}, {"seed": power}

    monkeypatch.setattr(build_ro_candidate, "run_watertap_point", solve)
    solver = object()
    monkeypatch.setattr("watertap.core.solvers.get_solver", lambda **kwargs: solver)
    rows = build_ro_candidate.collect_reference(np.array([108, 109, 110]), "holdout")
    assert calls == [
        (110, None, solver),
        (109, {"seed": 110}, solver),
        (109, None, solver),
        (108, {"seed": 109}, solver),
    ]
    attempt = rows.loc[rows["p_pump_kw"].eq(109), "failed_continuation_attempt"].item()
    assert json.loads(attempt)["error_message"] == "detail"
