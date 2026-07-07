#################################################################################
# WaterTAP-WEC-RO Copyright (c) 2024
# National Renewable Energy Laboratory
#################################################################################

import os
import pytest
import numpy as np
import pandas as pd

from pyomo.environ import ConcreteModel, value, assert_optimal_termination
from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.surrogate.surrogate_block import SurrogateBlock

from watertap.core.solvers import get_solver

from watertap_contrib.wec_ro.ro_models.surrogate.ro.run_watertap_ro import (
    generate_ro_data,
    run_watertap_ro_single,
)
from watertap_contrib.wec_ro.ro_models.surrogate.ro.ro_surrogate import ROSurrogate

solver = get_solver()

__location__ = os.path.dirname(os.path.abspath(__file__))
_ro_data_dir = os.path.join(
    os.path.dirname(__location__),
    "src",
    "watertap_contrib",
    "wec_ro",
    "ro_models",
    "surrogate",
    "ro",
    "data",
)

RO_DATASET = os.path.join(_ro_data_dir, "test_ro_data.pkl")
RO_SURROGATE = os.path.join(_ro_data_dir, "test_ro_surrogate.json")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ro_dataset():
    """Generate a small RO dataset once per module (analytical backend)."""
    df = generate_ro_data(
        p_pump_values=np.linspace(20.0, 300.0, 10),
        membrane_area_values=np.array([400.0, 700.0, 1000.0]),
        backend="analytical",
        save_data=True,
        dataset_filename=RO_DATASET,
    )
    return df


@pytest.fixture(scope="module")
def ro_frame(ro_dataset):
    """Build and train an ROSurrogate from the test dataset."""
    ro_cfg = {
        "input_variables": {
            "labels": ["p_pump_kw", "membrane_area_m2"],
            "units": {"p_pump_kw": "kW", "membrane_area_m2": "m**2"},
        },
        "output_variables": {
            "labels": [
                "permeate_m3_h",
                "specific_energy_kwh_m3",
                "pressure_bar",
                "recovery",
            ],
            "units": {
                "permeate_m3_h": "m**3/hr",
                "specific_energy_kwh_m3": "kWh/m**3",
                "pressure_bar": "bar",
                "recovery": "dimensionless",
            },
        },
        "scale_training_data": False,
        "dataset_filename": RO_DATASET,
        "surrogate_filename_save": RO_SURROGATE,
    }
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.ro = ROSurrogate(**ro_cfg)
    return m


# ---------------------------------------------------------------------------
# Unit tests: data generation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_run_ro_single_analytical():
    result = run_watertap_ro_single(
        p_pump_kw=150.0,
        membrane_area_m2=700.0,
        backend="analytical",
    )
    assert "permeate_m3_h" in result
    assert "specific_energy_kwh_m3" in result
    assert "pressure_bar" in result
    assert "recovery" in result
    assert result["permeate_m3_h"] > 0.0
    assert result["specific_energy_kwh_m3"] > 0.0
    assert 0.0 <= result["recovery"] <= 1.0


@pytest.mark.unit
def test_run_ro_single_below_min_load():
    result = run_watertap_ro_single(
        p_pump_kw=5.0,
        membrane_area_m2=700.0,
        backend="analytical",
    )
    assert result["permeate_m3_h"] == 0.0
    assert result["recovery"] == 0.0


@pytest.mark.unit
def test_generate_ro_data_returns_dataframe(ro_dataset):
    assert isinstance(ro_dataset, pd.DataFrame)
    for col in [
        "p_pump_kw", "membrane_area_m2", "permeate_m3_h",
        "specific_energy_kwh_m3", "pressure_bar", "recovery",
    ]:
        assert col in ro_dataset.columns
    assert len(ro_dataset) == 30  # 10 pump x 3 area


@pytest.mark.unit
def test_ro_dataset_saved_to_disk(ro_dataset):
    assert os.path.exists(RO_DATASET)


# ---------------------------------------------------------------------------
# Unit tests: surrogate model build
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_ro_surrogate_build(ro_frame):
    ro = ro_frame.fs.ro
    assert isinstance(ro, ROSurrogate)
    assert isinstance(ro.surrogate_blk, SurrogateBlock)
    assert hasattr(ro, "p_pump_kw")
    assert hasattr(ro, "membrane_area_m2")
    assert hasattr(ro, "permeate_m3_h")
    assert hasattr(ro, "specific_energy_kwh_m3")
    assert hasattr(ro, "pressure_bar")
    assert hasattr(ro, "recovery")


@pytest.mark.unit
def test_ro_surrogate_dof(ro_frame):
    ro = ro_frame.fs.ro
    assert degrees_of_freedom(ro_frame) == 2
    ro.p_pump_kw.fix(150.0)
    ro.membrane_area_m2.fix(700.0)
    assert degrees_of_freedom(ro_frame) == 0


@pytest.mark.unit
def test_ro_surrogate_metrics(ro_frame):
    metrics = ro_frame.fs.ro.compute_fit_metrics()
    for label in ro_frame.fs.ro.output_labels:
        assert metrics[label]["R2"] > 0.5


# ---------------------------------------------------------------------------
# Component tests: initialization and solve
# ---------------------------------------------------------------------------


@pytest.mark.component
def test_ro_surrogate_initialize(ro_frame):
    ro_frame.fs.ro.p_pump_kw.fix(150.0)
    ro_frame.fs.ro.membrane_area_m2.fix(700.0)
    ro_frame.fs.ro.initialize()


@pytest.mark.component
def test_ro_surrogate_solve(ro_frame):
    ro_frame.fs.ro.p_pump_kw.fix(150.0)
    ro_frame.fs.ro.membrane_area_m2.fix(700.0)
    results = solver.solve(ro_frame)
    assert_optimal_termination(results)
    assert value(ro_frame.fs.ro.permeate_m3_h) > 0.0
    assert value(ro_frame.fs.ro.specific_energy_kwh_m3) > 0.0
    assert 0.0 <= value(ro_frame.fs.ro.recovery) <= 1.0
