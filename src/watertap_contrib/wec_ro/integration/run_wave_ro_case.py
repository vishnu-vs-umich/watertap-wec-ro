#################################################################################
# WaterTAP-WEC-RO Copyright (c) 2024
# National Renewable Energy Laboratory
#################################################################################

"""
Integrated WEC-RO pipeline runner.

Flowchart implemented here:

    (Hs, Tp) -> [WaveSurrogate] -> p_pump_mean_kw
                                        |
                                        v
                              [ROSurrogate or WaterTAP RO]
                                        |
                                        v
                          permeate_m3_h, SEC, recovery, LCOW

This script:
1. Generates synthetic wave and RO training datasets (if not already present).
2. Trains WaveSurrogate and ROSurrogate from those datasets.
3. Runs an example scenario: fixes a sea state, gets p_pump from the wave
   surrogate, then evaluates the RO surrogate.
4. Prints a summary report.

Can also be used as a module: import ``build_wave_ro_system`` and
``run_wave_ro_case`` for integration into larger flowsheets.
"""

import argparse
import os

import numpy as np
from pyomo.environ import (
    ConcreteModel,
    assert_optimal_termination,
    value,
    units as pyunits,
)
from idaes.core import FlowsheetBlock
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.scaling import calculate_scaling_factors

from watertap.core.solvers import get_solver

from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import (
    DEFAULT_CONVERSION_EFF,
    generate_wave_data,
    run_wave_single,
)
from watertap_contrib.wec_ro.ro_models.surrogate.ro.run_watertap_ro import (
    generate_ro_data,
)
from watertap_contrib.wec_ro.wave_models.surrogate.wave.wave_surrogate import (
    WaveSurrogate,
)
from watertap_contrib.wec_ro.ro_models.surrogate.ro.ro_surrogate import ROSurrogate

__author__ = "WaterTAP-WEC-RO Contributors"

_WAVE_DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "wave_models",
    "surrogate",
    "wave",
    "data",
)
_RO_DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "ro_models",
    "surrogate",
    "ro",
    "data",
)

WAVE_DATASET = os.path.normpath(os.path.join(_WAVE_DATA_DIR, "test_wave_data.pkl"))
WAVE_SURROGATE = os.path.normpath(
    os.path.join(_WAVE_DATA_DIR, "test_wave_surrogate.json")
)
RO_DATASET = os.path.normpath(os.path.join(_RO_DATA_DIR, "test_ro_data.pkl"))
RO_SURROGATE = os.path.normpath(os.path.join(_RO_DATA_DIR, "test_ro_surrogate.json"))

# Shared coupling knobs:
# - Change RO_P_PUMP_MIN_KW / RO_P_PUMP_MAX_KW to update both RO domain
#   and WecOptTool PTO force limit.
RO_P_PUMP_MIN_KW = 20.0
RO_P_PUMP_MAX_KW = 300.0
PTO_REFERENCE_VELOCITY_MPS = 1.0
WAVE_HS_VALUES = np.array([0.5, 1.5, 2.5, 3.5])
WAVE_TP_VALUES = np.array([5.0, 7.0, 9.0, 11.0])


def _pto_force_limit_from_pump_power_kw(
    p_pump_max_kw: float,
    conversion_efficiency: float = DEFAULT_CONVERSION_EFF,
    reference_velocity_mps: float = PTO_REFERENCE_VELOCITY_MPS,
) -> float:
    if p_pump_max_kw <= 0.0:
        raise ValueError("p_pump_max_kw must be > 0.")
    if conversion_efficiency <= 0.0:
        raise ValueError("conversion_efficiency must be > 0.")
    if reference_velocity_mps <= 0.0:
        raise ValueError("reference_velocity_mps must be > 0.")
    # P = F * v -> F = P / v. Convert kW to W and map through conversion losses.
    return (p_pump_max_kw * 1000.0) / (
        conversion_efficiency * reference_velocity_mps
    )


def _calibrate_reference_velocity_mps() -> float:
    """
    Two-pass physics calibration:
    1) Solve WecOptTool points with a provisional force cap.
    2) Extract PTO velocity RMS from each point.
    3) Use median RMS velocity as reference for power->force mapping.
    """
    provisional_force_n = _pto_force_limit_from_pump_power_kw(
        RO_P_PUMP_MAX_KW,
        reference_velocity_mps=PTO_REFERENCE_VELOCITY_MPS,
    )
    velocity_rms_samples = []
    for hs_m in WAVE_HS_VALUES:
        for tp_s in WAVE_TP_VALUES:
            result = run_wave_single(
                hs_m=float(hs_m),
                tp_s=float(tp_s),
                backend="wecopttool",
                conversion_efficiency=DEFAULT_CONVERSION_EFF,
                max_pto_force_n=provisional_force_n,
            )
            v_rms = result.get("pto_velocity_rms_m_s", np.nan)
            if np.isfinite(v_rms) and v_rms > 0.0:
                velocity_rms_samples.append(float(v_rms))

    if not velocity_rms_samples:
        raise RuntimeError(
            "Failed to calibrate PTO reference velocity from WecOptTool runs."
        )

    return float(np.median(np.asarray(velocity_rms_samples, dtype=float)))


def clear_generated_artifacts() -> None:
    """Delete generated datasets and surrogate JSON files."""
    artifacts = [
        WAVE_DATASET,
        WAVE_SURROGATE,
        RO_DATASET,
        RO_SURROGATE,
    ]
    print("Clearing generated artifacts ...")
    for path in artifacts:
        if os.path.exists(path):
            os.remove(path)
            print(f"Deleted: {path}")
        else:
            print(f"Not found (skip): {path}")


# ---------------------------------------------------------------------------
# Step 1 & 2 helpers: generate data + train surrogates
# ---------------------------------------------------------------------------


def ensure_wave_dataset():
    """Generate wave training data if not already on disk."""
    if not os.path.exists(WAVE_DATASET):
        calibrated_velocity_mps = _calibrate_reference_velocity_mps()
        max_pto_force_n = _pto_force_limit_from_pump_power_kw(
            RO_P_PUMP_MAX_KW,
            reference_velocity_mps=calibrated_velocity_mps,
        )
        print("Generating wave surrogate dataset with WecOptTool...")
        print(
            f"Using coupled limits: RO p_pump=[{RO_P_PUMP_MIN_KW}, {RO_P_PUMP_MAX_KW}] kW, "
            f"calibrated PTO v_ref={calibrated_velocity_mps:.3f} m/s, "
            f"PTO force cap={max_pto_force_n:.1f} N"
        )
        generate_wave_data(
            hs_values=WAVE_HS_VALUES,
            tp_values=WAVE_TP_VALUES,
            backend="wecopttool",  # ← CHANGED FROM SYNTHETIC
            dataset_filename=WAVE_DATASET,
            max_pto_force_n=max_pto_force_n,
        )
    else:
        print(f"Wave dataset found: {WAVE_DATASET}")


def ensure_ro_dataset():
    """Generate RO training data if not already on disk."""
    if not os.path.exists(RO_DATASET):
        print("Generating RO surrogate dataset (analytical backend) ...")
        generate_ro_data(
            p_pump_values=np.linspace(RO_P_PUMP_MIN_KW, RO_P_PUMP_MAX_KW, 25),
            membrane_area_values=np.array([400.0, 600.0, 800.0, 1000.0]),
            backend="analytical",
            dataset_filename=RO_DATASET,
        )
    else:
        print(f"RO dataset found: {RO_DATASET}")


# ---------------------------------------------------------------------------
# Step 3: build integrated Pyomo flowsheet
# ---------------------------------------------------------------------------


def build_wave_ro_system(
    wave_dataset: str = WAVE_DATASET,
    wave_surrogate_file: str | None = None,
    ro_dataset: str = RO_DATASET,
    ro_surrogate_file: str | None = None,
):
    """
    Build a Pyomo/IDAES model containing a WaveSurrogate and ROSurrogate
    on a single flowsheet.

    If surrogate JSON files exist they are loaded (fast); otherwise the
    surrogates are trained from the datasets and saved.

    Returns
    -------
    ConcreteModel
        Fully-built model with m.fs.wave and m.fs.ro.
    """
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
        "dataset_filename": wave_dataset,
    }
    if wave_surrogate_file is not None and os.path.exists(wave_surrogate_file):
        wave_cfg["surrogate_model_file"] = wave_surrogate_file

    ro_cfg = {
        "input_variables": {
            "labels": ["p_pump_kw", "membrane_area_m2"],
            "units": {"p_pump_kw": "kW", "membrane_area_m2": "m**2"},
            "bounds": {
                "p_pump_kw": (RO_P_PUMP_MIN_KW, RO_P_PUMP_MAX_KW),
                "membrane_area_m2": (400.0, 1000.0),
            },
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
        "dataset_filename": ro_dataset,
    }
    if ro_surrogate_file is not None and os.path.exists(ro_surrogate_file):
        ro_cfg["surrogate_model_file"] = ro_surrogate_file

    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.wave = WaveSurrogate(**wave_cfg)
    m.fs.ro = ROSurrogate(**ro_cfg)

    return m


# ---------------------------------------------------------------------------
# Step 4: run a scenario
# ---------------------------------------------------------------------------


def run_wave_ro_case(
    hs_m: float = 2.0,
    tp_s: float = 8.0,
    membrane_area_m2: float = 700.0,
    train_surrogates: bool = True,
) -> dict:
    """
    Run an end-to-end WEC -> RO evaluation for a single sea state.

    1. Fix Hs, Tp on the wave surrogate -> solve -> read p_pump_mean_kw.
    2. Pass p_pump_mean_kw to the RO surrogate -> solve -> read KPIs.

    Parameters
    ----------
    hs_m : float
        Significant wave height [m].
    tp_s : float
        Peak wave period [s].
    membrane_area_m2 : float
        RO membrane area [m2].
    train_surrogates : bool
        If True, generate datasets and train surrogates if files are missing.

    Returns
    -------
    dict
        Summary of results.
    """
    if train_surrogates:
        ensure_wave_dataset()
        ensure_ro_dataset()

    m = build_wave_ro_system(
        wave_surrogate_file=WAVE_SURROGATE,
        ro_surrogate_file=RO_SURROGATE,
    )

    # --- Wave surrogate solve ---
    m.fs.wave.hs_m.fix(hs_m)
    m.fs.wave.tp_s.fix(tp_s)

    assert degrees_of_freedom(m.fs.wave) == 0

    m.fs.wave.initialize()
    solver = get_solver()
    results = solver.solve(m.fs.wave)
    assert_optimal_termination(results)

    p_pump_kw_val = value(m.fs.wave.p_pump_mean_kw)
    capacity_factor_val = value(m.fs.wave.capacity_factor)

    # --- RO surrogate solve ---
    ro_pmin, ro_pmax = m.fs.ro.p_pump_kw.bounds
    p_pump_kw_to_ro = float(np.clip(p_pump_kw_val, ro_pmin, ro_pmax))
    m.fs.ro.p_pump_kw.fix(p_pump_kw_to_ro)
    m.fs.ro.membrane_area_m2.fix(membrane_area_m2)

    assert degrees_of_freedom(m.fs.ro) == 0

    m.fs.ro.initialize()
    results = solver.solve(m.fs.ro)
    assert_optimal_termination(results)

    permeate_m3_h = value(m.fs.ro.permeate_m3_h)
    sec = value(m.fs.ro.specific_energy_kwh_m3)
    pressure_bar = value(m.fs.ro.pressure_bar)
    recovery = value(m.fs.ro.recovery)

    summary = {
        "hs_m": hs_m,
        "tp_s": tp_s,
        "p_pump_mean_kw": p_pump_kw_val,
        "p_pump_to_ro_kw": p_pump_kw_to_ro,
        "capacity_factor": capacity_factor_val,
        "membrane_area_m2": membrane_area_m2,
        "permeate_m3_h": permeate_m3_h,
        "specific_energy_kwh_m3": sec,
        "pressure_bar": pressure_bar,
        "recovery": recovery,
        "annual_water_m3": permeate_m3_h * 8760.0,
    }
    return summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def print_wave_ro_report(results: dict, w: int = 35) -> None:
    title = "WEC-RO System Report"
    side = int(((3 * w) - len(title)) / 2) - 1
    header = "=" * side + f" {title} " + "=" * side
    print(f"\n{header}\n")
    print(f'{"Parameter":<{w}s}{"Value":<{w}s}{"Units":<{w}s}')
    print("-" * (3 * w))

    rows = [
        ("Wave: Hs", f"{results['hs_m']:.2f}", "m"),
        ("Wave: Tp", f"{results['tp_s']:.2f}", "s"),
        ("Wave: Mean Pump Power", f"{results['p_pump_mean_kw']:.2f}", "kW"),
        ("RO: Pump Power Used", f"{results['p_pump_to_ro_kw']:.2f}", "kW"),
        ("Wave: Capacity Factor", f"{results['capacity_factor']:.3f}", "-"),
        ("RO: Membrane Area", f"{results['membrane_area_m2']:.0f}", "m2"),
        ("RO: Permeate Production", f"{results['permeate_m3_h']:.2f}", "m3/hr"),
        ("RO: Specific Energy", f"{results['specific_energy_kwh_m3']:.3f}", "kWh/m3"),
        ("RO: Feed Pressure", f"{results['pressure_bar']:.1f}", "bar"),
        ("RO: Recovery", f"{results['recovery']:.3f}", "-"),
        ("Annual Water Production", f"{results['annual_water_m3']:,.0f}", "m3/year"),
    ]
    for name, val, unit in rows:
        print(f"{name:<{w}s}{val:<{w}s}{unit:<{w}s}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(
    hs_m: float = 2.0,
    tp_s: float = 8.0,
    membrane_area_m2: float = 700.0,
    reset_surrogates: bool = False,
):
    if reset_surrogates:
        clear_generated_artifacts()

    results = run_wave_ro_case(
        hs_m=hs_m,
        tp_s=tp_s,
        membrane_area_m2=membrane_area_m2,
    )
    print_wave_ro_report(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run integrated WEC-RO case and print summary report."
    )
    parser.add_argument(
        "--reset-surrogates",
        action="store_true",
        help="Delete generated datasets/surrogates before running.",
    )
    parser.add_argument(
        "--hs-m",
        type=float,
        default=2.0,
        help="Significant wave height [m].",
    )
    parser.add_argument(
        "--tp-s",
        type=float,
        default=8.0,
        help="Peak wave period [s].",
    )
    parser.add_argument(
        "--membrane-area-m2",
        type=float,
        default=700.0,
        help="RO membrane area [m2].",
    )
    args = parser.parse_args()

    main(
        hs_m=args.hs_m,
        tp_s=args.tp_s,
        membrane_area_m2=args.membrane_area_m2,
        reset_surrogates=args.reset_surrogates,
    )
