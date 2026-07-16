#################################################################################
# WaterTAP-WEC-RO Copyright (c) 2024
# National Renewable Energy Laboratory
#################################################################################

"""
Wave truth runner and dataset generator.

The entry point ``generate_wave_data`` sweeps a grid of sea states (Hs, Tp)
through ``setup_and_run_wave``, collects per-sea-state outputs, and saves a
pandas DataFrame to a .pkl or .csv file.

The resulting dataset column names match the WaveSurrogate expectations:
    Inputs : hs_m, tp_s
    Outputs: p_pump_mean_kw, p_pump_max_kw, capacity_factor

Two wave backends are supported:
    "synthetic"   – fast analytical stand-in (no extra dependencies).
    "wecopttool"  – WecOptTool + Capytaine BEM (requires ``.[wec]`` extras).
"""

import multiprocessing
import os

import numpy as np
import pandas as pd

__author__ = "WaterTAP-WEC-RO Contributors"
__location__ = os.path.realpath(os.path.join(os.getcwd(), os.path.dirname(__file__)))

# Coupling efficiencies (PTO -> pump shaft)
DEFAULT_PTO_EFFICIENCY = 0.90
DEFAULT_ELECTRICAL_EFFICIENCY = 0.95
DEFAULT_VFD_EFFICIENCY = 0.97

# Combined conversion from WEC mechanical output to pump shaft power
DEFAULT_CONVERSION_EFF = (
    DEFAULT_PTO_EFFICIENCY * DEFAULT_ELECTRICAL_EFFICIENCY * DEFAULT_VFD_EFFICIENCY
)

DEFAULT_WAVEBOT_R1_M = 0.88
DEFAULT_WAVEBOT_R2_M = 0.35
DEFAULT_WAVEBOT_H1_M = 0.17
DEFAULT_WAVEBOT_H2_M = 0.37
DEFAULT_WAVEBOT_FREEBOARD_M = 0.01


def wavebot_dimensions(scale_factor: float = 1.0) -> dict[str, float]:
    return {
        "scale_factor": float(scale_factor),
        "r1_m": DEFAULT_WAVEBOT_R1_M * float(scale_factor),
        "r2_m": DEFAULT_WAVEBOT_R2_M * float(scale_factor),
        "h1_m": DEFAULT_WAVEBOT_H1_M * float(scale_factor),
        "h2_m": DEFAULT_WAVEBOT_H2_M * float(scale_factor),
        "freeboard_m": DEFAULT_WAVEBOT_FREEBOARD_M * float(scale_factor),
    }


# ---------------------------------------------------------------------------
# Low-level: single sea-state runner
# ---------------------------------------------------------------------------


def run_wave_single(
    hs_m: float,
    tp_s: float,
    rated_kw: float = 280.0,
    backend: str = "synthetic",
    bem_data_path: str | None = None,
    conversion_efficiency: float = DEFAULT_CONVERSION_EFF,
    max_pto_force_n: float = 750.0,
    wec_scale_factor: float = 1.0,
) -> dict:
    """
    Run the wave model for one sea state and return a result dictionary.

    Parameters
    ----------
    hs_m : float
        Significant wave height [m].
    tp_s : float
        Peak wave period [s].
    rated_kw : float
        WEC nameplate capacity [kW].
    backend : str
        'synthetic' or 'wecopttool'.
    bem_data_path : str or None
        Path to BEM NetCDF cache (required for 'wecopttool' backend).
    conversion_efficiency : float
        Combined PTO + electrical + VFD efficiency applied to raw WEC output.

    Returns
    -------
    dict with keys:
        hs_m, tp_s, p_wec_mean_kw, p_pump_mean_kw, p_pump_max_kw, capacity_factor
    """
    pto_velocity_rms_m_s = np.nan

    if backend == "synthetic":
        p_wec_kw = _synthetic_power_trace(hs_m, tp_s, rated_kw)
    elif backend == "wecopttool":
        p_wec_kw, velocity_trace_m_s = _wecopttool_power_trace(
            hs_m,
            tp_s,
            bem_data_path,
            max_pto_force_n=max_pto_force_n,
            return_velocity_trace=True,
            wec_scale_factor=wec_scale_factor,
        )
        pto_velocity_rms_m_s = float(np.sqrt(np.mean(np.square(velocity_trace_m_s))))
    else:
        raise ValueError(f"Unsupported wave backend '{backend}'.")

    p_pump_kw = np.clip(p_wec_kw * conversion_efficiency, 0.0, rated_kw)

    return {
        "hs_m": hs_m,
        "tp_s": tp_s,
        "p_wec_mean_kw": float(np.mean(p_wec_kw)),
        "p_pump_mean_kw": float(np.mean(p_pump_kw)),
        "p_pump_max_kw": float(np.max(p_pump_kw)),
        "capacity_factor": float(np.mean(p_pump_kw) / rated_kw),
        "pto_velocity_rms_m_s": pto_velocity_rms_m_s,
    }


# ---------------------------------------------------------------------------
# Dataset generator
# ---------------------------------------------------------------------------


def generate_wave_data(
    hs_values: np.ndarray | None = None,
    tp_values: np.ndarray | None = None,
    rated_kw: float = 280.0,
    backend: str = "synthetic",
    bem_data_path: str | None = None,
    conversion_efficiency: float = DEFAULT_CONVERSION_EFF,
    max_pto_force_n: float = 750.0,
    wec_scale_factor: float = 1.0,
    save_data: bool = True,
    use_multiprocessing: bool = False,
    processes: int = 4,
    dataset_filename: str | None = None,
) -> pd.DataFrame:
    """
    Generate the wave surrogate training dataset.

    Sweeps a grid of (hs_m, tp_s) combinations through ``run_wave_single``,
    collects outputs, and optionally saves the result.

    Parameters
    ----------
    hs_values : array-like of float
        Significant wave heights to sample [m].
    tp_values : array-like of float
        Peak wave periods to sample [s].
    rated_kw : float
        WEC nameplate capacity [kW].
    backend : str
        'synthetic' or 'wecopttool'.
    bem_data_path : str or None
        Path to BEM NetCDF cache (required for 'wecopttool' backend).
    conversion_efficiency : float
        Combined efficiency from WEC output to pump shaft power.
    save_data : bool
        If True, save the DataFrame to ``dataset_filename``.
    use_multiprocessing : bool
        If True, run sea states in parallel using multiprocessing.
    processes : int
        Number of worker processes when ``use_multiprocessing=True``.
    dataset_filename : str or None
        Output file path (.pkl or .csv). Defaults to a test file location.

    Returns
    -------
    pd.DataFrame
        Training dataset with columns:
        hs_m, tp_s, p_wec_mean_kw, p_pump_mean_kw, p_pump_max_kw, capacity_factor
    """
    if hs_values is None:
        hs_values = np.array([1.0, 2.0, 3.0])
    if tp_values is None:
        tp_values = np.array([6.0, 8.0, 10.0])
    if dataset_filename is None:
        dataset_filename = os.path.join(__location__, "data", "test_wave_data.pkl")

    hs_grid, tp_grid = np.meshgrid(hs_values, tp_values)
    hs_flat = hs_grid.flatten()
    tp_flat = tp_grid.flatten()

    print(f"Saving wave data to {dataset_filename}")

    args = [
        (
            float(h),
            float(t),
            rated_kw,
            backend,
            bem_data_path,
            conversion_efficiency,
            max_pto_force_n,
            wec_scale_factor,
        )
        for h, t in zip(hs_flat, tp_flat)
    ]

    if use_multiprocessing:
        with multiprocessing.Pool(processes=processes) as pool:
            results = pool.starmap(run_wave_single, args)
    else:
        results = [run_wave_single(*a) for a in args]

    df = pd.DataFrame(results)

    if save_data:
        _save_dataframe(df, dataset_filename)

    return df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _synthetic_power_trace(
    hs_m: float,
    tp_s: float,
    rated_kw: float = 280.0,
    n_periods: int = 20,
) -> np.ndarray:
    """Return an analytical WEC power time trace for one sea state."""
    t = np.linspace(0, n_periods * tp_s, n_periods * 50)
    hs_factor = np.clip(hs_m / 3.2, 0.1, 1.2)
    tp_factor = np.clip((tp_s - 4.0) / 8.0, 0.1, 1.1)
    mean_fraction = np.clip(0.15 + 0.65 * hs_factor * tp_factor, 0.03, 0.90)
    signal = (
        mean_fraction
        * (1.0 + 0.3 * np.sin(2 * np.pi * t / tp_s))
    )
    return rated_kw * np.clip(signal, 0.0, 1.0)


def _wecopttool_power_trace(
    hs_m: float,
    tp_s: float,
    bem_data_path: str | None,
    max_pto_force_n: float = 750.0,
    return_velocity_trace: bool = False,
    wec_scale_factor: float = 1.0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Run WecOptTool for one sea state and return the mechanical power trace [kW].
    Requires the ``.[wec]`` extras.
    """
    from pathlib import Path

    try:
        import capytaine as cpy
        import jax.numpy as jnp
        import wecopttool as wot
        import xarray as xr
        from capytaine.io.meshio import load_from_meshio
    except ImportError as exc:
        raise ImportError(
            "WecOptTool backend requires optional dependencies. "
            "Install with: pip install \".[wec]\""
        ) from exc

    nfreq = 10
    f1 = 1.0 / tp_s
    freq = wot.frequency(f1, nfreq, False)

    if bem_data_path:
        bem_path = Path(bem_data_path)
    else:
        scale_tag = str(round(float(wec_scale_factor), 4)).replace('.', '_')
        bem_path = Path(f"data/bem_data_sf{scale_tag}.nc")
    bem_data = _load_or_create_bem_data(
        bem_path,
        freq,
        wot,
        xr,
        cpy,
        load_from_meshio,
        wec_scale_factor=wec_scale_factor,
    )

    amplitude = hs_m / 2.0
    waves = wot.waves.regular_wave(f1, nfreq, f1, amplitude, 0.0, 0.0)

    ndof = 1
    kinematics = np.eye(ndof)
    controller = wot.controllers.unstructured_controller()
    pto = wot.pto.PTO(ndof, kinematics, controller, None, None, ["PTO_Heave"])

    def const_f_pto(wec, x_wec, x_opt, wave):
        f = pto.force(wec, x_wec, x_opt, wave, nsubsteps=4)
        return max_pto_force_n - jnp.abs(f.flatten())

    constraints = [{"type": "ineq", "fun": const_f_pto}]
    wec = wot.WEC.from_bem(
        bem_data,
        constraints=constraints,
        friction=None,
        f_add={"PTO": pto.force_on_wec},
    )

    nstate_opt = 2 * nfreq
    results = wec.solve(
        waves,
        pto.mechanical_average_power,
        nstate_opt,
        scale_x_wec=1e1,
        scale_x_opt=1e-3,
        scale_obj=1e-2,
    )
    _, pto_tdom = pto.post_process(wec, results, waves, nsubsteps=5)
    power_w = np.asarray(
        pto_tdom["power"].sel(realization=0, type="mech").squeeze().values,
        dtype=float,
    )
    if float(np.mean(power_w)) < 0.0:
        power_w = -power_w
    p_wec_kw = np.clip(power_w, 0.0, None) / 1000.0

    if not return_velocity_trace:
        return p_wec_kw

    velocity_trace_m_s = _extract_pto_velocity_trace_m_s(pto_tdom, power_w)
    return p_wec_kw, velocity_trace_m_s


def _extract_pto_velocity_trace_m_s(pto_tdom, power_w: np.ndarray) -> np.ndarray:
    candidates = [
        "velocity",
        "vel",
        "pto_velocity",
        "x_dot",
        "xdot",
    ]
    for name in candidates:
        arr = _extract_mech_trace(pto_tdom, name)
        if arr is not None:
            return arr

    # Fallback: if force is available, infer velocity from P = F * v
    force_w = _extract_mech_trace(pto_tdom, "force")
    if force_w is not None:
        denom = np.where(np.abs(force_w) > 1e-9, force_w, np.nan)
        vel = power_w / denom
        vel = vel[np.isfinite(vel)]
        if vel.size > 0:
            return vel

    raise RuntimeError(
        "Unable to extract PTO velocity trace from WecOptTool post-process data."
    )


def _extract_mech_trace(pto_tdom, var_name: str) -> np.ndarray | None:
    if var_name not in pto_tdom:
        return None

    arr = pto_tdom[var_name]
    if "realization" in arr.dims:
        arr = arr.sel(realization=0)
    if "type" in arr.dims:
        type_values = [str(v) for v in arr.coords["type"].values.tolist()]
        type_key = "mech" if "mech" in type_values else type_values[0]
        arr = arr.sel(type=type_key)
    return np.asarray(arr.squeeze().values, dtype=float)


def _load_or_create_bem_data(
    bem_path,
    freq,
    wot,
    xr,
    cpy,
    load_from_meshio,
    wec_scale_factor: float = 1.0,
):
    expected_omega = 2.0 * np.pi * np.asarray(freq, dtype=float)
    if bem_path.exists():
        try:
            bem_data = xr.load_dataset(bem_path)
            actual = np.asarray(bem_data["omega"].values, dtype=float)
            if actual.shape == expected_omega.shape and np.allclose(
                actual, expected_omega, rtol=1e-8
            ):
                return bem_data
        except Exception:
            pass

    bem_path.parent.mkdir(parents=True, exist_ok=True)
    wb = wot.geom.WaveBot(scale_factor=wec_scale_factor)
    mesh = wb.mesh(mesh_size_factor=0.2)
    mesh_obj = load_from_meshio(mesh, "WaveBot")
    lid_mesh = mesh_obj.generate_lid(-2e-2)
    fb = cpy.FloatingBody(mesh=mesh_obj, lid_mesh=lid_mesh, name="WaveBot")
    fb.add_translation_dof(name="Heave")
    bem_data = wot.run_bem(fb, freq)
    try:
        wot.write_netcdf(str(bem_path), bem_data)
    except Exception:
        pass
    return bem_data


def _save_dataframe(df: pd.DataFrame, filename: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    if filename.endswith(".pkl"):
        df.to_pickle(filename)
    elif filename.endswith(".csv"):
        df.to_csv(filename, index=False)
    else:
        raise ValueError("dataset_filename must end in .pkl or .csv")


if __name__ == "__main__":
    df = generate_wave_data(
        hs_values=np.linspace(0.5, 4.0, 8),
        tp_values=np.linspace(5.0, 12.0, 8),
        backend="synthetic",
        dataset_filename=os.path.join(__location__, "data", "test_wave_data.pkl"),
    )
    print(df)
