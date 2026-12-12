"""The checked, single-area RO surrogate used by the runtime and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CANDIDATE_FORMAT = "ro_700m2_piecewise_linear_v1"


def reference_feed_pressure_bar(
    pump_kw: float, pump_efficiency: float, feed_mass_kg_s: float, pressure_cap_bar: float
) -> float:
    feed_volume_m3_s = feed_mass_kg_s / 1000.0
    pressure_pa = pump_kw * 1e3 * pump_efficiency / feed_volume_m3_s
    return min(max(pressure_pa, 0.0), pressure_cap_bar * 1e5) / 1e5


@dataclass(frozen=True)
class ROCandidate:
    membrane_area_m2: float
    pump_efficiency: float
    feed_mass_kg_s: float
    pressure_cap_bar: float
    feed_volume_m3_h: float
    pump_knots_kw: list[float]
    water_equivalent_flow_m3_h: list[float]
    permeate_volume_m3_h: list[float]

    @classmethod
    def load(cls, path: Path) -> ROCandidate:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != CANDIDATE_FORMAT:
            raise ValueError(f"Unsupported checked RO surrogate format in {path}")
        candidate = cls(**payload["parameters"])
        knots = candidate.pump_knots_kw
        if (
            candidate.membrane_area_m2 != 700.0
            or len(knots) < 2
            or knots[0] not in (107.05, 108.0)
            or knots[-1] != 160.25
            or not np.all(np.isfinite(knots))
            or not np.all(np.diff(knots) > 0)
            or not 0 < candidate.pump_efficiency <= 1
            or not all(
                np.isfinite(x) and x > 0
                for x in (
                    candidate.feed_mass_kg_s,
                    candidate.feed_volume_m3_h,
                    candidate.pressure_cap_bar,
                )
            )
            or not all(
                len(flows) == len(knots) and np.all(np.isfinite(flows))
                and np.all(np.asarray(flows) > 0)
                for flows in (
                    candidate.water_equivalent_flow_m3_h,
                    candidate.permeate_volume_m3_h,
                )
            )
        ):
            raise ValueError(f"Invalid checked RO surrogate parameters in {path}")
        return candidate

    def supports(self, pump_kw: float, area_m2: float) -> bool:
        return (
            area_m2 == self.membrane_area_m2
            and self.pump_knots_kw[0] <= pump_kw <= self.pump_knots_kw[-1]
        )

    def evaluate(self, pump_kw: float, area_m2: float) -> dict[str, float]:
        if not self.supports(pump_kw, area_m2):
            lo, hi = self.pump_knots_kw[0], self.pump_knots_kw[-1]
            raise ValueError(
                f"Outside candidate envelope: expected {self.membrane_area_m2} m2 "
                f"and {lo}–{hi} kW, got {area_m2} m2 and {pump_kw} kW."
            )
        water_flow = float(
            np.interp(pump_kw, self.pump_knots_kw, self.water_equivalent_flow_m3_h)
        )
        permeate_volume = float(
            np.interp(pump_kw, self.pump_knots_kw, self.permeate_volume_m3_h)
        )
        return {
            "pressure_bar": reference_feed_pressure_bar(
                pump_kw, self.pump_efficiency, self.feed_mass_kg_s, self.pressure_cap_bar
            ),
            "permeate_m3_h": water_flow,
            "recovery": permeate_volume / self.feed_volume_m3_h,
            "specific_energy_kwh_m3": pump_kw / water_flow,
        }
