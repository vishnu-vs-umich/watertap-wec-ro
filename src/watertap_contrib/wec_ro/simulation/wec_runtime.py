from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import (
    DEFAULT_CONVERSION_EFF,
    _wecopttool_power_trace,
)
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts


@dataclass(frozen=True)
class SeaState:
    hs_m: float
    tp_s: float
    weight: float = 1.0


def default_sea_states() -> list[SeaState]:
    return [
        SeaState(1.0, 6.0, 0.45),
        SeaState(1.0, 8.0, 0.25),
        SeaState(1.0, 10.0, 0.10),
        SeaState(2.0, 6.0, 0.12),
        SeaState(2.0, 8.0, 0.06),
        SeaState(3.0, 8.0, 0.02),
    ]


def load_sea_states(path: str) -> list[SeaState]:
    """
    Load sea states from a CSV file.

    The file must contain the columns ``hs_m`` and ``tp_s``. A ``weight``
    column is optional; if omitted, all sea states are weighted equally.

    Example CSV::

        hs_m,tp_s,weight
        1.5,7.0,0.5
        2.5,9.0,0.3
        3.5,11.0,0.2
    """
    df = pd.read_csv(path)

    required = {"hs_m", "tp_s"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Sea-state file '{path}' is missing required column(s): "
            f"{', '.join(sorted(missing))}. Required columns: hs_m, tp_s "
            f"(weight optional)."
        )

    if df.empty:
        raise ValueError(f"Sea-state file '{path}' contains no rows.")

    if "weight" in df.columns:
        weights = df["weight"].astype(float)
    else:
        weights = pd.Series([1.0] * len(df))

    return [
        SeaState(
            hs_m=float(row_hs),
            tp_s=float(row_tp),
            weight=float(row_w),
        )
        for row_hs, row_tp, row_w in zip(df["hs_m"], df["tp_s"], weights)
    ]

def generate_power_traces(
    sea_states: list[SeaState],
    hours: int = 24,
    timestep_seconds: int = 300,
    rated_kw: float = 280.0,
    seed: int = 21,
    backend: str = "wecopttool",
    artifacts: SurrogateArtifacts | None = None,
    wecopt_bem_path: str | None = None,
    max_pto_force_n: float = 750.0,
) -> pd.DataFrame:
    traces: list[pd.DataFrame] = []
    for idx, state in enumerate(sea_states):
        if backend == "synthetic":
            trace = _generate_synthetic_trace(
                state=state,
                hours=hours,
                timestep_seconds=timestep_seconds,
                rated_kw=rated_kw,
                seed=seed + idx,
            )
        elif backend == "wecopttool":
            p_wec_kw = _wecopttool_power_trace(
                hs_m=state.hs_m,
                tp_s=state.tp_s,
                bem_data_path=wecopt_bem_path,
                max_pto_force_n=max_pto_force_n,
            )
            time_s = np.arange(len(p_wec_kw), dtype=float) * timestep_seconds
            trace = pd.DataFrame(
                {
                    "time_s": time_s,
                    "hs_m": state.hs_m,
                    "tp_s": state.tp_s,
                    "p_wec_kw": p_wec_kw,
                }
            )
        elif backend == "wave-surrogate":
            if artifacts is None or not artifacts.wave_surrogate.exists():
                raise FileNotFoundError(
                    "Wave surrogate file not found. Train surrogates first."
                )
            wave = artifacts.eval_wave(state.hs_m, state.tp_s)
            mean_wec_kw = max(0.0, wave["p_pump_mean_kw"] / DEFAULT_CONVERSION_EFF)
            trace = _generate_profile_around_mean(
                state=state,
                mean_wec_kw=mean_wec_kw,
                hours=hours,
                timestep_seconds=timestep_seconds,
                seed=seed + idx,
            )
        else:
            raise ValueError(f"Unsupported WEC backend '{backend}'.")

        trace["scenario"] = idx
        trace["weight"] = state.weight
        traces.append(trace)

    return pd.concat(traces, ignore_index=True)


def _generate_synthetic_trace(
    state: SeaState,
    hours: int,
    timestep_seconds: int,
    rated_kw: float,
    seed: int,
) -> pd.DataFrame:
    n = int(hours * 3600 / timestep_seconds)
    t_s = np.arange(n) * timestep_seconds
    rng = np.random.default_rng(seed)
    hs_factor = np.clip(state.hs_m / 3.2, 0.2, 1.2)
    tp_factor = np.clip((state.tp_s - 4.0) / 8.0, 0.2, 1.1)
    mean_fraction = np.clip(0.18 + 0.62 * hs_factor * tp_factor, 0.05, 0.95)
    dominant = 0.22 * np.sin(2 * np.pi * t_s / (state.tp_s * 7.5))
    sub_harmonic = 0.10 * np.sin(2 * np.pi * t_s / (state.tp_s * 2.4))
    noise = 0.07 * rng.standard_normal(n)
    power_fraction = np.clip(
        mean_fraction * (1.0 + dominant + sub_harmonic) + noise, 0.0, 1.0
    )
    p_wec_kw = rated_kw * power_fraction
    return pd.DataFrame(
        {"time_s": t_s, "hs_m": state.hs_m, "tp_s": state.tp_s, "p_wec_kw": p_wec_kw}
    )


def _generate_profile_around_mean(
    state: SeaState,
    mean_wec_kw: float,
    hours: int,
    timestep_seconds: int,
    seed: int,
) -> pd.DataFrame:
    n = int(hours * 3600 / timestep_seconds)
    t_s = np.arange(n) * timestep_seconds
    rng = np.random.default_rng(seed)
    shape = (
        1.0
        + 0.22 * np.sin(2 * np.pi * t_s / (state.tp_s * 7.5))
        + 0.10 * np.sin(2 * np.pi * t_s / (state.tp_s * 2.4))
        + 0.05 * rng.standard_normal(n)
    )
    shape = np.clip(shape, 0.0, None)
    shape_mean = float(np.mean(shape)) if np.mean(shape) > 0 else 1.0
    p_wec_kw = np.clip(mean_wec_kw * shape / shape_mean, 0.0, None)
    return pd.DataFrame(
        {"time_s": t_s, "hs_m": state.hs_m, "tp_s": state.tp_s, "p_wec_kw": p_wec_kw}
    )
