from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from idaes.core import FlowsheetBlock
from pyomo.environ import ConcreteModel

from watertap_contrib.wec_ro.ro_models.surrogate.ro.ro_surrogate import ROSurrogate
from watertap_contrib.wec_ro.ro_models.surrogate.ro.run_watertap_ro import generate_ro_data
from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import (
    DEFAULT_CONVERSION_EFF,
    generate_wave_data,
)
from watertap_contrib.wec_ro.wave_models.surrogate.wave.wave_surrogate import WaveSurrogate
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts

RO_PUMP_MIN_KW = 20.0
RO_PUMP_MAX_KW = 300.0
# RO surrogate training range for pump power [kW]. Chosen so that, at the fixed
# design feed flow, the pump power maps onto the sensitive membrane-pressure
# band (~40-75 bar). Below the lower bound the RO is starved (zero permeate);
# above the upper bound feed pressure clips at the membrane limit.
RO_TRAIN_PUMP_MIN_KW = 30.0
RO_TRAIN_PUMP_MAX_KW = 175.0
PTO_REFERENCE_VELOCITY_MPS = 1.0


def _resolve_wec_scale_factor(
    wec_scale_factor: float | None = None,
    design_summary_path: str | None = None,
) -> float:
    if wec_scale_factor is not None:
        if wec_scale_factor <= 0.0:
            raise ValueError("wec_scale_factor must be > 0.")
        return float(wec_scale_factor)

    if design_summary_path is None:
        return 1.0

    summary_path = Path(design_summary_path)
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Design summary file '{summary_path}' was not found."
        )

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if "selected_scale_factor" not in data:
        raise KeyError(
            f"Design summary '{summary_path}' does not contain 'selected_scale_factor'."
        )

    scale = float(data["selected_scale_factor"])
    if scale <= 0.0:
        raise ValueError("selected_scale_factor must be > 0.")
    return scale


def _pto_force_limit_from_pump_power_kw(
    p_pump_max_kw: float,
    conversion_efficiency: float = DEFAULT_CONVERSION_EFF,
    reference_velocity_mps: float = PTO_REFERENCE_VELOCITY_MPS,
) -> float:
    return (p_pump_max_kw * 1000.0) / (conversion_efficiency * reference_velocity_mps)


def _train_wave_surrogate(dataset_path: str, surrogate_path: str) -> None:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.wave = WaveSurrogate(
        input_variables={
            "labels": ["hs_m", "tp_s"],
            "units": {"hs_m": "m", "tp_s": "s"},
        },
        output_variables={
            "labels": ["p_pump_mean_kw", "capacity_factor"],
            "units": {"p_pump_mean_kw": "kW", "capacity_factor": "dimensionless"},
        },
        dataset_filename=dataset_path,
        surrogate_filename_save=surrogate_path,
    )


def _train_ro_surrogate(dataset_path: str, surrogate_path: str) -> None:
    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.ro = ROSurrogate(
        input_variables={
            "labels": ["p_pump_kw", "membrane_area_m2"],
            "units": {"p_pump_kw": "kW", "membrane_area_m2": "m**2"},
        },
        output_variables={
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
        dataset_filename=dataset_path,
        surrogate_filename_save=surrogate_path,
    )


def train_surrogates(
    artifacts: SurrogateArtifacts,
    wec_backend: str = "wecopttool",
    ro_backend: str = "watertap",
    wecopt_bem_path: str | None = None,
    wave_hs_values: np.ndarray | None = None,
    wave_tp_values: np.ndarray | None = None,
    ro_points: int = 25,
    wec_scale_factor: float | None = None,
    design_summary_path: str | None = None,
) -> SurrogateArtifacts:
    artifacts.ensure_dirs()

    hs_values = wave_hs_values if wave_hs_values is not None else np.array([0.5, 1.5, 2.5, 3.5])
    tp_values = wave_tp_values if wave_tp_values is not None else np.array([5.0, 7.0, 9.0, 11.0])
    max_pto_force_n = _pto_force_limit_from_pump_power_kw(RO_PUMP_MAX_KW)
    resolved_wec_scale_factor = _resolve_wec_scale_factor(
        wec_scale_factor=wec_scale_factor,
        design_summary_path=design_summary_path,
    )

    generate_wave_data(
        hs_values=hs_values,
        tp_values=tp_values,
        backend=wec_backend,
        bem_data_path=wecopt_bem_path,
        dataset_filename=str(artifacts.wave_data),
        max_pto_force_n=max_pto_force_n,
        wec_scale_factor=resolved_wec_scale_factor,
    )
    _train_wave_surrogate(str(artifacts.wave_data), str(artifacts.wave_surrogate))

    ro_backend_map = {"surrogate-formula": "analytical", "watertap": "watertap"}
    generate_ro_data(
        p_pump_values=np.linspace(RO_TRAIN_PUMP_MIN_KW, RO_TRAIN_PUMP_MAX_KW, ro_points),
        membrane_area_values=np.array([400.0, 600.0, 800.0, 1000.0]),
        backend=ro_backend_map[ro_backend],
        dataset_filename=str(artifacts.ro_data),
    )
    _train_ro_surrogate(str(artifacts.ro_data), str(artifacts.ro_surrogate))

    # Surrogate files were just (re)written; drop any cached instances so
    # subsequent evaluations reload the freshly trained surrogates.
    artifacts.clear_cache()

    return artifacts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train wave and RO surrogate artifacts."
    )
    parser.add_argument(
        "--wec-backend",
        choices=["synthetic", "wecopttool"],
        default="wecopttool",
    )
    parser.add_argument(
        "--ro-backend",
        choices=["surrogate-formula", "watertap"],
        default="watertap",
    )
    parser.add_argument("--wecopt-bem-path", default=None)
    parser.add_argument("--wec-scale-factor", type=float, default=None)
    parser.add_argument(
        "--design-summary",
        default=None,
        help=(
            "Optional JSON from demand_design_optimization containing "
            "selected_scale_factor. Ignored when --wec-scale-factor is provided."
        ),
    )
    parser.add_argument("--reset-surrogates", action="store_true")
    args = parser.parse_args()

    artifacts = SurrogateArtifacts()
    if args.reset_surrogates:
        artifacts.reset()
    train_surrogates(
        artifacts=artifacts,
        wec_backend=args.wec_backend,
        ro_backend=args.ro_backend,
        wecopt_bem_path=args.wecopt_bem_path,
        wec_scale_factor=args.wec_scale_factor,
        design_summary_path=args.design_summary,
    )
    print(
        {
            "wave_data": str(artifacts.wave_data),
            "wave_surrogate": str(artifacts.wave_surrogate),
            "ro_data": str(artifacts.ro_data),
            "ro_surrogate": str(artifacts.ro_surrogate),
        }
    )
