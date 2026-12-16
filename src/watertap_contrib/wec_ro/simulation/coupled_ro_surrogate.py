"""Evaluate the checked single-area, coupled pump and valve RO curve."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "offline_ro_coupled_curve_v1"
OUTPUTS = (
    "permeate_m3_h", "permeate_volume_m3_h", "pressure_bar", "recovery",
    "feed_volume_m3_h", "retentate_volume_m3_h", "feed_outlet_pressure_bar",
)
RUNTIME_OUTPUTS = ("permeate_m3_h", "pressure_bar", "recovery", "specific_energy_kwh_m3")


def evaluate_curve(
    knots: list[float], values: dict[str, list[float]], power: float
) -> dict[str, float]:
    if not knots[0] <= power <= knots[-1]:
        raise ValueError("Power outside the coupled RO surrogate envelope.")
    result = {key: float(np.interp(power, knots, values[key])) for key in OUTPUTS if key != "recovery"}
    result["recovery"] = result["permeate_volume_m3_h"] / result["feed_volume_m3_h"]
    result["specific_energy_kwh_m3"] = power / result["permeate_m3_h"]
    return result


@dataclass(frozen=True)
class CoupledROCandidate:
    membrane_area_m2: float
    pump_knots_kw: list[float]
    values: dict[str, list[float]]

    @classmethod
    def from_payload(cls, payload: dict[str, Any], path: Path) -> CoupledROCandidate:
        knots = payload["pump_knots_kw"]
        values = {key: payload[key] for key in OUTPUTS}
        if (
            payload.get("format") != FORMAT
            or payload["membrane_area_m2"] != 700.0
            or len(knots) < 2 or knots[0] != 20.0 or knots[-1] != 160.0
            or not np.all(np.isfinite(knots)) or not np.all(np.diff(knots) > 0)
            or not all(
                len(series) == len(knots)
                and np.isfinite(series).all() and (np.asarray(series) > 0).all()
                for series in values.values()
            )
            or np.any(np.asarray(values["permeate_volume_m3_h"]) > values["feed_volume_m3_h"])
            or np.any(np.asarray(values["feed_outlet_pressure_bar"]) > values["pressure_bar"])
        ):
            raise ValueError(f"Invalid coupled RO surrogate parameters in {path}")
        return cls(payload["membrane_area_m2"], knots, values)

    def supports(self, pump_kw: float, area_m2: float) -> bool:
        return (
            area_m2 == self.membrane_area_m2
            and self.pump_knots_kw[0] <= pump_kw <= self.pump_knots_kw[-1]
        )

    def evaluate(self, pump_kw: float, area_m2: float) -> dict[str, float]:
        if not self.supports(pump_kw, area_m2):
            raise ValueError("Power or membrane area outside the coupled RO surrogate envelope.")
        result = evaluate_curve(self.pump_knots_kw, self.values, pump_kw)
        return {key: result[key] for key in RUNTIME_OUTPUTS}
