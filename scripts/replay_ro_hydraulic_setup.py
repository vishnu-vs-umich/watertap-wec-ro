"""Replay an assumed variable-speed pump and fixed restriction, offline only."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from scripts.build_ro_candidate import write_json
from scripts.build_ro_hydraulic_surrogate import evaluate
from scripts.validate_ro_surrogate import ARTIFACTS, ROOT, _sha256

AMBIENT_BAR = 1.01325
NOMINAL_POWER_KW = 160.0
NOMINAL_SPEED_RPM = 300.0
NET_PERMEATE_ONSET_BAR = 28.0
VALVE_RESIDUAL_LIMIT_BAR = 2.0


@dataclass(frozen=True)
class Setup:
    nominal_feed_m3_h: float
    nominal_feed_kg_s: float
    nominal_inlet_bar_abs: float
    pump_efficiency: float
    valve_coefficient: float
    channel_coefficient: float
    permeance: float

    @classmethod
    def size(cls, reference: pd.Series) -> Setup:
        feed = float(reference["feed_volume_m3_h"])
        permeate = float(reference["permeate_volume_m3_h"])
        inlet = float(reference["pressure_bar"])
        outlet = float(reference["feed_outlet_pressure_bar"])
        return cls(
            nominal_feed_m3_h=feed,
            nominal_feed_kg_s=float(reference["feed_mass_flow_kg_s"]),
            nominal_inlet_bar_abs=inlet,
            pump_efficiency=feed * (inlet - AMBIENT_BAR) / (36 * NOMINAL_POWER_KW),
            valve_coefficient=(outlet - AMBIENT_BAR) / (feed - permeate) ** 2,
            channel_coefficient=(inlet - outlet) / (feed - 0.5 * permeate) ** 2,
            permeance=permeate / (0.5 * (inlet + outlet) - AMBIENT_BAR - NET_PERMEATE_ONSET_BAR),
        )

    def hydraulics(self, feed: float) -> tuple[float, float, float]:
        def pressures(permeate: float) -> tuple[float, float]:
            outlet = AMBIENT_BAR + self.valve_coefficient * (feed - permeate) ** 2
            inlet = outlet + self.channel_coefficient * (feed - 0.5 * permeate) ** 2
            return inlet, outlet

        def residual(permeate: float) -> float:
            inlet, outlet = pressures(permeate)
            net = 0.5 * (inlet + outlet) - AMBIENT_BAR - NET_PERMEATE_ONSET_BAR
            return permeate - self.permeance * max(0.0, net)

        if residual(feed) < 0:
            raise ValueError("Assumed load requires permeate above the available feed.")
        permeate = brentq(residual, 0, feed) if feed else 0.0
        inlet, outlet = pressures(permeate)
        return inlet, outlet, permeate

    def operating_point(self, power: float) -> dict[str, float]:
        if not 0 < power <= NOMINAL_POWER_KW:
            raise ValueError("Pump-on power must be in (0, 160] kW.")

        def residual(feed: float) -> float:
            inlet, _, _ = self.hydraulics(feed)
            return feed * (inlet - AMBIENT_BAR) / (36 * self.pump_efficiency) - power

        feed = self.nominal_feed_m3_h if power == NOMINAL_POWER_KW else brentq(
            residual, 0, self.nominal_feed_m3_h
        )
        inlet, outlet, _ = self.hydraulics(feed)
        ratio = feed / self.nominal_feed_m3_h
        return {
            "feed_m3_h": feed,
            "feed_kg_s": ratio * self.nominal_feed_kg_s,
            "inlet_bar_abs": inlet,
            "load_model_retentate_bar_abs": outlet,
            "pump_rpm": ratio * NOMINAL_SPEED_RPM,
        }


def predict(setup: Setup, artifact: dict, power: float) -> dict:
    if power == 0:
        return {"status": "pump_off"}
    if power > NOMINAL_POWER_KW:
        return {"status": "outside_assumed_drive_range"}
    point = setup.operating_point(power)
    feed, inlet = point["feed_kg_s"], point["inlet_bar_abs"]
    if not any(
        cell["feed_bounds_kg_s"][0] <= feed <= cell["feed_bounds_kg_s"][1]
        and cell["pressure_bounds_bar_abs"][0] <= inlet <= cell["pressure_bounds_bar_abs"][1]
        for cell in artifact["cells"]
    ):
        return {**point, "status": "outside_checked_hydraulics"}
    out = evaluate(artifact, feed, inlet, 700.0)
    retentate_flow = point["feed_m3_h"] - out["permeate_solution_m3_h"]
    valve_pressure = AMBIENT_BAR + setup.valve_coefficient * retentate_flow**2
    mismatch = out["retentate_pressure_bar_abs"] - valve_pressure
    return {
        **point,
        **{f"surrogate_{key}": value for key, value in out.items()},
        "surrogate_valve_residual_bar": mismatch,
        "status": "inside_checked_hydraulics"
        if retentate_flow >= 0 and abs(mismatch) <= VALVE_RESIDUAL_LIMIT_BAR
        else "inside_checked_hydraulics_valve_mismatch",
    }


def coverage(rows: pd.DataFrame) -> dict:
    bands = {}
    power = rows["p_pump_kw"]
    for name, band in (
        ("all_pump_on", power.gt(0)),
        ("20_to_below_32_kw", power.ge(20) & power.lt(32)),
        ("32_to_50_kw", power.between(32, 50)),
    ):
        subset = rows.loc[band]
        total = float(subset["duration_s"].sum())
        energy = float((subset["duration_s"] * subset["p_pump_kw"]).sum() / 3600)
        statuses = {}
        for status, group in subset.groupby("status"):
            statuses[status] = {
                "seconds": float(group["duration_s"].sum()),
                "kwh": float((group["duration_s"] * group["p_pump_kw"]).sum() / 3600),
                "power_range_kw": [
                    float(group["p_pump_kw"].min()), float(group["p_pump_kw"].max())
                ],
            }
        bands[name] = {
            "seconds": total,
            "kwh": energy,
            "statuses": statuses,
            "calculated_hydraulic_range": {
                key: [float(values.min()), float(values.max())]
                for key in ("feed_kg_s", "inlet_bar_abs")
                if key in subset and not (values := subset[key].dropna()).empty
            },
        }
    return bands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ro_hydraulic_replay")
    args = parser.parse_args()
    artifact_path = ROOT / "results" / "ro_hydraulic_surrogate" / "offline_hydraulic_surrogate.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    reference_path = ROOT / "results" / "ro_candidate_700m2_cap" / "holdout_reference.csv"
    reference = pd.read_csv(reference_path).query("p_pump_kw == 160 and reference_scan_status == 'passed'")
    if len(reference) != 1:
        raise ValueError("Expected one checked WaterTAP reference at 160 kW.")
    setup = Setup.size(reference.iloc[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "scope": "Offline assumed setup, not actual hardware validation",
        "setup": asdict(setup),
        "nominal_speed_rpm_assumed": NOMINAL_SPEED_RPM,
        "effective_net_onset_bar_assumed": NET_PERMEATE_ONSET_BAR,
        "ambient_bar_abs": AMBIENT_BAR,
        "valve_residual_limit_bar": VALVE_RESIDUAL_LIMIT_BAR,
        "nominal_hydraulic_point": setup.operating_point(NOMINAL_POWER_KW),
        "hydraulic_artifact_sha256": _sha256(artifact_path),
        "nominal_reference_sha256": _sha256(reference_path),
        "production_artifact_sha256": _sha256(ARTIFACTS.checked_ro_surrogate),
        "cases": {},
    }
    cache = {}
    for case in ("without_accumulator", "with_accumulator"):
        path = args.run_dir / case / "outputs" / "oswec_ro_pto_diagnostics.csv"
        trace = pd.read_csv(path, usecols=["time_s", "p_pump_kw"])
        dt = np.diff(trace["time_s"])
        if (
            len(dt) == 0 or not np.isfinite(trace.to_numpy()).all()
            or np.any(dt <= 0) or trace["p_pump_kw"].lt(0).any()
        ):
            raise ValueError(f"Invalid delivered-power trace: {path}")
        intervals = trace.iloc[:-1].assign(duration_s=dt)
        for power in intervals["p_pump_kw"].unique():
            if power not in cache:
                cache[power] = predict(setup, artifact, float(power))
        rows = pd.concat(
            [intervals, pd.DataFrame([cache[power] for power in intervals["p_pump_kw"]])],
            axis=1,
        )
        rows.to_csv(args.output_dir / f"{case}.csv", index=False)
        summary["cases"][case] = {"trace_sha256": _sha256(path), "coverage": coverage(rows)}
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
