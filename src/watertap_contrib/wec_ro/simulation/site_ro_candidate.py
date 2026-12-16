"""Restricted, offline-validated RO model for fixed site feed conditions."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

FORMAT = "site_ro_quality_candidate_v1"
OUTPUTS = (
    "permeate_m3_h", "pressure_bar", "recovery",
    "product_nacl_mg_l", "net_driving_pressure_x1_bar",
)


@dataclass(frozen=True)
class SiteROCandidate:
    axes: tuple[tuple[float, ...], ...]
    values: dict[str, np.ndarray]

    @classmethod
    def from_payload(cls, payload):
        axes = tuple(tuple(float(x) for x in payload[name]) for name in (
            "salinity_g_l", "temperature_c", "power_kw"
        ))
        if payload["format"] != FORMAT or payload["membrane_area_m2"] != 700:
            raise ValueError("Invalid site RO candidate format or membrane area.")
        if any(len(axis) < 2 or not all(math.isfinite(x) for x in axis)
               or any(a >= b for a, b in zip(axis, axis[1:])) for axis in axes):
            raise ValueError("Invalid site RO candidate axes.")
        if any(axis[0] < low or axis[-1] > high for axis, (low, high) in
               zip(axes, ((25.0, 41.0), (7.0, 22.0), (96.0, 128.0)))):
            raise ValueError("Site RO candidate exceeds the checked envelope.")
        shape = tuple(len(axis) for axis in axes)
        values = {name: np.asarray(payload["values"][name], dtype=float) for name in OUTPUTS}
        if any(v.shape != shape or not np.isfinite(v).all() for v in values.values()):
            raise ValueError("Invalid site RO candidate output values.")
        if any((v <= 0).any() for v in values.values()):
            raise ValueError("Site RO candidate outputs must be positive.")
        if (values["recovery"] > 1).any():
            raise ValueError("Site RO candidate recovery cannot exceed one.")
        validation = payload["validation"]
        quality_error = float(validation["max_quality_error_mg_l"])
        if (validation["passed"] is not True or validation["holdout_count"] < 32
            or not math.isfinite(quality_error) or not 0 <= quality_error <= 20):
            raise ValueError("Site RO candidate did not pass the quality gate.")
        return cls(axes, values)

    @classmethod
    def load(cls, path):
        return cls.from_payload(json.loads(Path(path).read_text(encoding="utf-8")))

    def evaluate(self, salinity_g_l, temperature_c, power_kw, area_m2):
        point = (salinity_g_l, temperature_c, power_kw)
        if area_m2 != 700 or any(
            not math.isfinite(x) or not axis[0] <= x <= axis[-1]
            for x, axis in zip(point, self.axes)
        ):
            raise ValueError("Site RO input outside the validated candidate envelope.")
        indexes = [min(bisect_right(axis, x) - 1, len(axis) - 2)
                   for axis, x in zip(self.axes, point)]
        fractions = [
            (x - axis[i]) / (axis[i + 1] - axis[i])
            for x, axis, i in zip(point, self.axes, indexes)
        ]
        result = {}
        for name, grid in self.values.items():
            total = 0.0
            for offsets in product((0, 1), repeat=3):
                weight = math.prod(f if o else 1 - f for f, o in zip(fractions, offsets))
                total += weight * grid[tuple(i + o for i, o in zip(indexes, offsets))]
            result[name] = float(total)
        result["specific_energy_kwh_m3"] = power_kw / result["permeate_m3_h"]
        return result
