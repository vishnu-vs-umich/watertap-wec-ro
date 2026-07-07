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
from idaes.core.util.model_statistics import (
    degrees_of_freedom,
    number_variables,
    number_total_constraints,
)
from idaes.core.surrogate.surrogate_block import SurrogateBlock

from watertap.core.solvers import get_solver

from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import (
    generate_wave_data,
    run_wave_single,
)
from watertap_contrib.wec_ro.wave_models.surrogate.wave.wave_surrogate import (
    WaveSurrogate,
)

solver = get_solver()

__location__ = os.path.dirname(os.path.abspath(__file__))
_wave_data_dir = os.path.join(
    os.path.dirname(__location__),
    "src",
    "watertap_contrib",
    "wec_ro",
    "wave_models",
    "surrogate",
    "wave",
    "data",
)

WAVE_DATASET = os.path.join(_wave_data_dir, "test_wave_data.pkl")
WAVE_SURROGATE = os.path.join(_wave_data_dir, "test_wave_surrogate.json")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wave_dataset():
    """Generate a small wave dataset once per module."""
    df = generate_wave_data(
        hs_values=np.array([1.0, 2.0, 3.0]),
        tp_values=np.array([6.0, 8.0, 10.0]),
        backend="synthetic",
        save_data=True,
        dataset_filename=WAVE_DATASET,
    )
    return df


@pytest.fixture(scope="module")
def wave_frame(wave_dataset):
    """Build and train a WaveSurrogate from the test dataset."""
    wave_cfg = {
        "input_variables": {
            "labels": ["hs_m", "tp_s"],
            "units": {"hs_m": "m", "tp_s": "s"},
        },
        "output_variables": {
            "labels": ["p_pump_mean_kw", "capacity_factor"],
            "units": {
                "p_pump_mean_kw": "kW",
                "capacity_factor": "dimensionless",
            },
        },
        "scale_training_data": False,
        "dataset_filename": WAVE_DATASET,
        "surrogate_filename_save": WAVE_SURROGATE,
    }
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.wave = WaveSurrogate(**wave_cfg)
    return m


# ---------------------------------------------------------------------------
# Unit tests: data generation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_run_wave_single_synthetic():
    result = run_wave_single(hs_m=2.0, tp_s=8.0, backend="synthetic")
    assert "hs_m" in result
    assert "tp_s" in result
    assert "p_pump_mean_kw" in result
    assert "capacity_factor" in result
    assert result["p_pump_mean_kw"] > 0.0
    assert 0.0 <= result["capacity_factor"] <= 1.0


@pytest.mark.unit
def test_generate_wave_data_returns_dataframe(wave_dataset):
    assert isinstance(wave_dataset, pd.DataFrame)
    for col in ["hs_m", "tp_s", "p_pump_mean_kw", "capacity_factor"]:
        assert col in wave_dataset.columns
    assert len(wave_dataset) == 9  # 3 hs x 3 tp


@pytest.mark.unit
def test_wave_dataset_saved_to_disk(wave_dataset):
    assert os.path.exists(WAVE_DATASET)


# ---------------------------------------------------------------------------
# Unit tests: surrogate model build
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_wave_surrogate_build(wave_frame):
    wave = wave_frame.fs.wave
    assert isinstance(wave, WaveSurrogate)
    assert isinstance(wave.surrogate_blk, SurrogateBlock)
    assert hasattr(wave, "hs_m")
    assert hasattr(wave, "tp_s")
    assert hasattr(wave, "p_pump_mean_kw")
    assert hasattr(wave, "capacity_factor")


@pytest.mark.unit
def test_wave_surrogate_dof(wave_frame):
    wave = wave_frame.fs.wave
    # No variables fixed yet -> 2 DOF (hs_m, tp_s)
    assert degrees_of_freedom(wave_frame) == 2
    wave.hs_m.fix(2.0)
    wave.tp_s.fix(8.0)
    assert degrees_of_freedom(wave_frame) == 0


@pytest.mark.unit
def test_wave_surrogate_metrics(wave_frame):
    metrics = wave_frame.fs.wave.compute_fit_metrics()
    for label in wave_frame.fs.wave.output_labels:
        assert metrics[label]["R2"] > 0.5


# ---------------------------------------------------------------------------
# Component tests: initialization and solve
# ---------------------------------------------------------------------------


@pytest.mark.component
def test_wave_surrogate_initialize(wave_frame):
    wave_frame.fs.wave.hs_m.fix(2.0)
    wave_frame.fs.wave.tp_s.fix(8.0)
    wave_frame.fs.wave.initialize()


@pytest.mark.component
def test_wave_surrogate_solve(wave_frame):
    wave_frame.fs.wave.hs_m.fix(2.0)
    wave_frame.fs.wave.tp_s.fix(8.0)
    results = solver.solve(wave_frame)
    assert_optimal_termination(results)
    assert value(wave_frame.fs.wave.p_pump_mean_kw) > 0.0
    assert 0.0 <= value(wave_frame.fs.wave.capacity_factor) <= 1.0
