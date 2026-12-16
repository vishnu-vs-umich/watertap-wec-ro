from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd
from idaes.core.surrogate.pysmo_surrogate import PysmoSurrogate

from .checked_ro_surrogate import ROCandidate
from .coupled_ro_surrogate import FORMAT as COUPLED_FORMAT
from .coupled_ro_surrogate import CoupledROCandidate

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SurrogateArtifacts:
    root: Path = Path("data") / "surrogates"
    _cache: dict[str, PysmoSurrogate] = field(
        default_factory=dict, compare=False, repr=False
    )
    _warnings: set[str] = field(default_factory=set, compare=False, repr=False)

    @property
    def wave_data(self) -> Path:
        return self.root / "wave_data.pkl"

    @property
    def wave_surrogate(self) -> Path:
        return self.root / "wave_surrogate.json"

    @property
    def ro_data(self) -> Path:
        return self.root / "ro_data.pkl"

    @property
    def ro_surrogate(self) -> Path:
        return self.root / "ro_surrogate.json"

    @property
    def checked_ro_surrogate(self) -> Path:
        return self.root / "ro_checked_700m2.json"

    @cached_property
    def _checked_ro(self) -> ROCandidate | CoupledROCandidate | None:
        if self.checked_ro_surrogate.exists():
            payload = json.loads(self.checked_ro_surrogate.read_text(encoding="utf-8"))
            if payload.get("format") == COUPLED_FORMAT:
                return CoupledROCandidate.from_payload(payload, self.checked_ro_surrogate)
            return ROCandidate.load(self.checked_ro_surrogate)
        return None

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def reset(self) -> None:
        for p in [self.wave_data, self.wave_surrogate, self.ro_data, self.ro_surrogate]:
            if p.exists():
                p.unlink()
        self.clear_cache()

    def clear_cache(self) -> None:
        """Drop cached surrogate instances (call after retraining/deleting files)."""
        self._cache.clear()
        self.__dict__.pop("_checked_ro", None)
        self._warnings.clear()

    def all_exist(self) -> bool:
        return all(p.exists() for p in [self.wave_data, self.wave_surrogate, self.ro_data, self.ro_surrogate])

    def _load_cached(self, path: Path) -> PysmoSurrogate:
        key = str(path)
        surrogate = self._cache.get(key)
        if surrogate is None:
            surrogate = PysmoSurrogate.load_from_file(key)
            self._cache[key] = surrogate
        return surrogate

    def load_wave_surrogate(self) -> PysmoSurrogate:
        return self._load_cached(self.wave_surrogate)

    def load_ro_surrogate(self) -> PysmoSurrogate:
        return self._load_cached(self.ro_surrogate)

    def eval_wave(self, hs_m: float, tp_s: float) -> dict[str, float]:
        surrogate = self.load_wave_surrogate()
        df = pd.DataFrame({"hs_m": [hs_m], "tp_s": [tp_s]})
        out = surrogate.evaluate_surrogate(df).iloc[0]
        return {
            "p_pump_mean_kw": float(out["p_pump_mean_kw"]),
            "capacity_factor": float(out["capacity_factor"]),
        }

    def eval_ro(self, p_pump_kw: float, membrane_area_m2: float) -> dict[str, float]:
        values, _ = self.eval_ro_with_source(p_pump_kw, membrane_area_m2)
        return values

    def checked_ro_power_bounds(self, membrane_area_m2: float) -> tuple[float, float] | None:
        candidate = self._checked_ro
        if candidate is None or candidate.membrane_area_m2 != membrane_area_m2:
            return None
        return candidate.pump_knots_kw[0], candidate.pump_knots_kw[-1]

    def ro_cache_key(self, p_pump_kw: float, membrane_area_m2: float) -> tuple[bool, float, float]:
        candidate = self._checked_ro
        if candidate is not None and candidate.supports(p_pump_kw, membrane_area_m2):
            return True, p_pump_kw, membrane_area_m2
        # Preserve legacy cache granularity without aliasing across model boundaries.
        return False, round(p_pump_kw, 3), round(membrane_area_m2, 3)

    def eval_ro_with_source(
        self, p_pump_kw: float, membrane_area_m2: float
    ) -> tuple[dict[str, float], str]:
        if not math.isfinite(p_pump_kw) or not math.isfinite(membrane_area_m2):
            raise ValueError("RO surrogate inputs must be finite.")
        candidate = self._checked_ro
        if candidate is not None and candidate.supports(p_pump_kw, membrane_area_m2):
            source = (
                "watertap_coupled_700m2" if isinstance(candidate, CoupledROCandidate)
                else "watertap_checked_700m2"
            )
            return candidate.evaluate(p_pump_kw, membrane_area_m2), source

        source = "legacy_unvalidated"
        if p_pump_kw > 0 and source not in self._warnings:
            domain = (
                f"{candidate.pump_knots_kw[0]:g}-{candidate.pump_knots_kw[-1]:g} kW "
                f"at {candidate.membrane_area_m2:g} m2"
                if candidate is not None else "no checked artifact installed"
            )
            _logger.warning(
                "RO surrogate is using the unvalidated legacy RBF "
                "(first fallback: %.6g kW, %.6g m2; checked domain: %s).",
                p_pump_kw, membrane_area_m2, domain,
            )
            self._warnings.add(source)
        return self.eval_legacy_ro(p_pump_kw, membrane_area_m2), source

    def eval_legacy_ro(self, p_pump_kw: float, membrane_area_m2: float) -> dict[str, float]:
        surrogate = self.load_ro_surrogate()
        df = pd.DataFrame(
            {"p_pump_kw": [p_pump_kw], "membrane_area_m2": [membrane_area_m2]}
        )
        out = surrogate.evaluate_surrogate(df).iloc[0]
        # RBF surrogates can undershoot slightly near the zero-permeate floor;
        # clamp physical quantities to valid ranges.
        return {
            "permeate_m3_h": max(0.0, float(out["permeate_m3_h"])),
            "specific_energy_kwh_m3": float(out["specific_energy_kwh_m3"]),
            "pressure_bar": max(0.0, float(out["pressure_bar"])),
            "recovery": float(min(1.0, max(0.0, float(out["recovery"])))),
        }
