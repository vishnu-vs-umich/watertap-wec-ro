from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from idaes.core.surrogate.pysmo_surrogate import PysmoSurrogate


@dataclass(frozen=True)
class SurrogateArtifacts:
    root: Path = Path("data") / "surrogates"
    _cache: dict[str, PysmoSurrogate] = field(
        default_factory=dict, compare=False, repr=False
    )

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
