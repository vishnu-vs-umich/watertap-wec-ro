#################################################################################
# WaterTAP-WEC-RO Copyright (c) 2024
# National Renewable Energy Laboratory
#################################################################################

"""
WaterTAP RO truth runner and dataset generator.

The entry point ``generate_ro_data`` sweeps combinations of
(p_pump_kw, membrane_area_m2) through ``run_watertap_ro_single``,
runs the WaterTAP ReverseOsmosis0D model at each point, and saves a
pandas DataFrame to a .pkl or .csv file.

Dataset column names match ROSurrogate expectations:
    Inputs : p_pump_kw, membrane_area_m2
    Outputs: permeate_m3_h, specific_energy_kwh_m3, pressure_bar, recovery

A fast analytical fallback ``_ro_analytical`` is provided for testing
without the WaterTAP install.
"""

import multiprocessing
import os

import numpy as np
import pandas as pd

__author__ = "WaterTAP-WEC-RO Contributors"
__location__ = os.path.realpath(os.path.join(os.getcwd(), os.path.dirname(__file__)))

# Default RO operating parameters
DEFAULT_FEED_SALINITY_G_PER_L = 35.0
DEFAULT_NOMINAL_PRESSURE_PA = 50e5   # 50 bar
DEFAULT_PUMP_EFFICIENCY = 0.80
DEFAULT_MIN_LOAD_KW = 10.0
DEFAULT_A_COMP = 4.2e-12             # Water permeability [m/Pa/s]
DEFAULT_B_COMP = 3.5e-8              # Salt permeability [m/s]
DEFAULT_CHANNEL_HEIGHT_M = 7.0e-4    # Feed-channel height [m]
DEFAULT_SPACER_POROSITY = 0.97       # Feed-spacer porosity [-]
DEFAULT_MEMBRANE_LENGTH_M = 20.0     # Membrane length for geometry closure [m]

# Plant is designed around a fixed feed flow; pump power then sets the
# achievable feed pressure (dP = eta * P / Q). This makes permeate rise with
# available power over the sensitive pressure range instead of saturating.
DESIGN_FEED_FLOW_KG_S = 17.0         # Fixed RO feed mass flow [kg/s]
MAX_FEED_PRESSURE_BAR = 75.0         # Membrane pressure limit [bar]


# ---------------------------------------------------------------------------
# Low-level: single operating point
# ---------------------------------------------------------------------------


def run_watertap_ro_single(
    p_pump_kw: float,
    membrane_area_m2: float,
    feed_salinity_g_per_l: float = DEFAULT_FEED_SALINITY_G_PER_L,
    nominal_pressure_pa: float = DEFAULT_NOMINAL_PRESSURE_PA,
    pump_efficiency: float = DEFAULT_PUMP_EFFICIENCY,
    min_load_kw: float = DEFAULT_MIN_LOAD_KW,
    backend: str = "watertap",
) -> dict:
    """
    Run one RO operating point and return a result dictionary.

    Parameters
    ----------
    p_pump_kw : float
        Available pump-shaft power [kW].
    membrane_area_m2 : float
        RO membrane area [m2].
    feed_salinity_g_per_l : float
        Feed water salinity [g/L].
    nominal_pressure_pa : float
        Nominal operating pressure [Pa].
    pump_efficiency : float
        Pump hydraulic efficiency [-].
    min_load_kw : float
        Minimum power below which RO is offline [kW].
    backend : str
        'watertap' or 'analytical'.

    Returns
    -------
    dict with keys:
        p_pump_kw, membrane_area_m2, permeate_m3_h,
        specific_energy_kwh_m3, pressure_bar, recovery
    """
    if p_pump_kw < min_load_kw:
        return {
            "p_pump_kw": p_pump_kw,
            "membrane_area_m2": membrane_area_m2,
            "permeate_m3_h": 0.0,
            "specific_energy_kwh_m3": np.nan,
            "pressure_bar": 0.0,
            "recovery": 0.0,
        }

    if backend == "watertap":
        result = _ro_watertap(
            p_pump_kw=p_pump_kw,
            membrane_area_m2=membrane_area_m2,
            feed_salinity_g_per_l=feed_salinity_g_per_l,
            nominal_pressure_pa=nominal_pressure_pa,
            pump_efficiency=pump_efficiency,
        )
    elif backend == "analytical":
        result = _ro_analytical(
            p_pump_kw=p_pump_kw,
            membrane_area_m2=membrane_area_m2,
            feed_salinity_g_per_l=feed_salinity_g_per_l,
            nominal_pressure_pa=nominal_pressure_pa,
            pump_efficiency=pump_efficiency,
        )
    else:
        raise ValueError(f"Unsupported RO backend '{backend}'.")

    result["p_pump_kw"] = p_pump_kw
    result["membrane_area_m2"] = membrane_area_m2
    return result


# ---------------------------------------------------------------------------
# Dataset generator
# ---------------------------------------------------------------------------


def generate_ro_data(
    p_pump_values: np.ndarray | None = None,
    membrane_area_values: np.ndarray | None = None,
    feed_salinity_g_per_l: float = DEFAULT_FEED_SALINITY_G_PER_L,
    nominal_pressure_pa: float = DEFAULT_NOMINAL_PRESSURE_PA,
    pump_efficiency: float = DEFAULT_PUMP_EFFICIENCY,
    min_load_kw: float = DEFAULT_MIN_LOAD_KW,
    backend: str = "watertap",
    save_data: bool = True,
    use_multiprocessing: bool = False,
    processes: int = 4,
    dataset_filename: str | None = None,
) -> pd.DataFrame:
    """
    Generate the RO surrogate training dataset.

    Sweeps all combinations of (p_pump_kw, membrane_area_m2) through
    ``run_watertap_ro_single`` and saves the result.

    Parameters
    ----------
    p_pump_values : array-like of float
        Pump power values to sample [kW].
    membrane_area_values : array-like of float
        Membrane area values to sample [m2].
    feed_salinity_g_per_l : float
        Feed salinity [g/L].
    nominal_pressure_pa : float
        Nominal pressure [Pa].
    pump_efficiency : float
        Pump hydraulic efficiency [-].
    min_load_kw : float
        Minimum load cutoff [kW].
    backend : str
        'watertap' or 'analytical'.
    save_data : bool
        If True, save to ``dataset_filename``.
    use_multiprocessing : bool
        Run in parallel.
    processes : int
        Number of worker processes.
    dataset_filename : str or None
        Output file path (.pkl or .csv).

    Returns
    -------
    pd.DataFrame
        Training dataset with columns:
        p_pump_kw, membrane_area_m2, permeate_m3_h,
        specific_energy_kwh_m3, pressure_bar, recovery
    """
    if p_pump_values is None:
        p_pump_values = np.linspace(30.0, 175.0, 25)
    if membrane_area_values is None:
        membrane_area_values = np.array([400.0, 700.0, 1000.0])
    if dataset_filename is None:
        dataset_filename = os.path.join(__location__, "data", "test_ro_data.pkl")

    pump_grid, area_grid = np.meshgrid(p_pump_values, membrane_area_values)
    pump_flat = pump_grid.flatten()
    area_flat = area_grid.flatten()

    print(f"Saving RO data to {dataset_filename}")

    args = [
        (
            float(p), float(a),
            feed_salinity_g_per_l, nominal_pressure_pa,
            pump_efficiency, min_load_kw, backend,
        )
        for p, a in zip(pump_flat, area_flat)
    ]

    if use_multiprocessing:
        with multiprocessing.Pool(processes=processes) as pool:
            results = pool.starmap(run_watertap_ro_single, args)
    else:
        results = [run_watertap_ro_single(*a) for a in args]

    df = pd.DataFrame(results)

    if save_data:
        _save_dataframe(df, dataset_filename)

    return df


# ---------------------------------------------------------------------------
# Private: WaterTAP RO truth model
# ---------------------------------------------------------------------------


def _ro_watertap(
    p_pump_kw: float,
    membrane_area_m2: float,
    feed_salinity_g_per_l: float,
    nominal_pressure_pa: float,
    pump_efficiency: float,
) -> dict:
    """Call WaterTAP ReverseOsmosis0D for one operating point."""
    try:
        from pyomo.environ import (
            ConcreteModel,
            Expression,
            Objective,
            minimize,
            value,
            check_optimal_termination,
        )
        from idaes.core import FlowsheetBlock
        from idaes.core.util.scaling import (
            calculate_scaling_factors,
            set_scaling_factor,
        )
        from watertap.core import (
            ConcentrationPolarizationType,
            MassTransferCoefficient,
            PressureChangeType,
        )
        from watertap.core.solvers import get_solver
        from watertap.property_models.NaCl_prop_pack import NaClParameterBlock
        from watertap.unit_models.reverse_osmosis_0D import ReverseOsmosis0D
    except ImportError as exc:
        raise ImportError(
            "WaterTAP backend requires watertap and idaes_pse. "
            "Install with: pip install -e ."
        ) from exc

    # Fixed design feed flow; pump power sets the achievable feed pressure.
    # More available power -> higher pressure -> higher flux -> more permeate,
    # until the membrane pressure limit is reached.
    feed_mass_kg_s = DESIGN_FEED_FLOW_KG_S
    feed_vol_m3s = feed_mass_kg_s / 1000.0
    operating_pressure_pa = (p_pump_kw * 1e3 * pump_efficiency) / feed_vol_m3s
    operating_pressure_pa = float(
        np.clip(operating_pressure_pa, 0.0, MAX_FEED_PRESSURE_BAR * 1e5)
    )

    salinity_fraction = feed_salinity_g_per_l / 1000.0
    nacl_flow = feed_mass_kg_s * salinity_fraction
    water_flow = feed_mass_kg_s * (1.0 - salinity_fraction)

    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = NaClParameterBlock()
    m.fs.unit = ReverseOsmosis0D(
        property_package=m.fs.properties,
        concentration_polarization_type=ConcentrationPolarizationType.calculated,
        mass_transfer_coefficient=MassTransferCoefficient.calculated,
        has_pressure_change=True,
        pressure_change_type=PressureChangeType.calculated,
    )

    m.fs.unit.inlet.flow_mass_phase_comp[0, "Liq", "NaCl"].fix(nacl_flow)
    m.fs.unit.inlet.flow_mass_phase_comp[0, "Liq", "H2O"].fix(water_flow)
    m.fs.unit.inlet.pressure[0].fix(operating_pressure_pa)
    m.fs.unit.inlet.temperature[0].fix(298.15)
    m.fs.unit.area.fix(membrane_area_m2)
    m.fs.unit.A_comp.fix(DEFAULT_A_COMP)
    m.fs.unit.B_comp.fix(DEFAULT_B_COMP)
    m.fs.unit.permeate.pressure[0].fix(101325.0)
    m.fs.unit.feed_side.channel_height.fix(DEFAULT_CHANNEL_HEIGHT_M)
    m.fs.unit.feed_side.spacer_porosity.fix(DEFAULT_SPACER_POROSITY)
    m.fs.unit.length.fix(DEFAULT_MEMBRANE_LENGTH_M)

    flow_scale = 1.0 / max(water_flow, 1e-3)
    m.fs.properties.set_default_scaling(
        "flow_mass_phase_comp", flow_scale, index=("Liq", "H2O")
    )
    m.fs.properties.set_default_scaling(
        "flow_mass_phase_comp", flow_scale * 1e2, index=("Liq", "NaCl")
    )
    set_scaling_factor(m.fs.unit.area, 1e-2)
    calculate_scaling_factors(m)

    try:
        m.fs.unit.initialize()
    except Exception:
        return {
            "permeate_m3_h": 0.0,
            "specific_energy_kwh_m3": np.nan,
            "pressure_bar": 0.0,
            "recovery": 0.0,
        }

    solver = get_solver()
    res = solver.solve(m)

    if not check_optimal_termination(res):
        return {
            "permeate_m3_h": 0.0,
            "specific_energy_kwh_m3": np.nan,
            "pressure_bar": 0.0,
            "recovery": 0.0,
        }

    permeate_h2o_kg_s = value(
        m.fs.unit.mixed_permeate[0].flow_mass_phase_comp["Liq", "H2O"]
    )
    permeate_m3_h = permeate_h2o_kg_s * 3600.0 / 1000.0
    pressure_bar = value(m.fs.unit.inlet.pressure[0]) / 1e5
    recovery = value(m.fs.unit.recovery_vol_phase[0, "Liq"])
    energy_kwh = p_pump_kw / max(permeate_m3_h, 1e-6)

    return {
        "permeate_m3_h": float(permeate_m3_h),
        "specific_energy_kwh_m3": float(energy_kwh),
        "pressure_bar": float(pressure_bar),
        "recovery": float(recovery),
    }


def _ro_analytical(
    p_pump_kw: float,
    membrane_area_m2: float,
    feed_salinity_g_per_l: float,
    nominal_pressure_pa: float,
    pump_efficiency: float,
) -> dict:
    """
    Fast analytical RO approximation for testing without WaterTAP.
    Based on the surrogate model in wec-ro-desal.
    """
    nominal_pressure_bar = nominal_pressure_pa / 1e5
    min_p_bar = 35.0
    max_p_bar = 70.0
    pressure_span = max_p_bar - min_p_bar
    pressure_bar = float(
        np.clip(
            min_p_bar + pressure_span * (p_pump_kw / (p_pump_kw + 60.0)),
            min_p_bar,
            max_p_bar,
        )
    )

    sec = float(
        3.8
        * (feed_salinity_g_per_l / 35.0) ** 0.2
        * (nominal_pressure_bar / max(pressure_bar, 1.0)) ** 0.08
    )

    reference_flux_lmh = 22.0
    flux_lmh = reference_flux_lmh * (pressure_bar / nominal_pressure_bar)
    membrane_limited_m3_h = membrane_area_m2 * flux_lmh / 1000.0
    power_limited_m3_h = pump_efficiency * p_pump_kw / sec
    permeate_m3_h = float(max(0.0, min(membrane_limited_m3_h, power_limited_m3_h)))
    recovery = float(min(0.45, permeate_m3_h / max(permeate_m3_h / 0.45, 1e-6)))

    return {
        "permeate_m3_h": permeate_m3_h,
        "specific_energy_kwh_m3": sec,
        "pressure_bar": pressure_bar,
        "recovery": recovery,
    }


def _save_dataframe(df: pd.DataFrame, filename: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    if filename.endswith(".pkl"):
        df.to_pickle(filename)
    elif filename.endswith(".csv"):
        df.to_csv(filename, index=False)
    else:
        raise ValueError("dataset_filename must end in .pkl or .csv")


if __name__ == "__main__":
    df = generate_ro_data(
        p_pump_values=np.linspace(30.0, 175.0, 25),
        membrane_area_values=np.array([400.0, 600.0, 800.0, 1000.0]),
        backend="analytical",
        dataset_filename=os.path.join(__location__, "data", "test_ro_data.pkl"),
    )
    print(df.head(20))
