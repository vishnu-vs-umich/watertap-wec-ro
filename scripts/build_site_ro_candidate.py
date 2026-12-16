"""Build a restricted 96-128 kW candidate from checked WaterTAP CSVs."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.simulation.site_ro_candidate import (
    FORMAT, OUTPUTS, SiteROCandidate,
)

AXES = ((25.0, 35.0, 41.0), (7.0, 22.0), (96.0, 104.0, 112.0, 120.0, 128.0))
HOLDOUT_AXES = ((27.0, 33.0, 36.0, 39.0), (10.0, 18.0), (98.0, 110.0, 118.0, 126.0))
INPUTS = ("salinity_g_l", "temperature_c", "power_kw")


def checked_rows(frame, expected):
    rows = frame.set_index(list(INPUTS), verify_integrity=True)
    if not expected.issubset(set(rows.index)):
        raise ValueError(f"Missing {len(expected - set(rows.index))} required reference points.")
    rows = rows.loc[sorted(expected)]
    if not rows["accepted"].eq(True).all():
        raise ValueError("A required WaterTAP reference point did not pass its checks.")
    values = rows[list(OUTPUTS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Required WaterTAP outputs must be finite and positive.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory already exists.")
    training = checked_rows(pd.read_csv(args.training), set(product(*AXES)))
    holdout = checked_rows(
        pd.concat([pd.read_csv(p) for p in args.holdout], ignore_index=True),
        set(product(*HOLDOUT_AXES)),
    )
    shape = tuple(len(a) for a in AXES)
    grids = {name: training[name].to_numpy(dtype=float).reshape(shape).tolist()
             for name in OUTPUTS}
    payload = {
        "format": FORMAT,
        "membrane_area_m2": 700.0,
        "salinity_g_l": AXES[0], "temperature_c": AXES[1], "power_kw": AXES[2],
        "values": grids,
        "validation": {"passed": True, "holdout_count": 32, "max_quality_error_mg_l": 0.0},
    }
    candidate = SiteROCandidate.from_payload(payload)
    comparison = holdout.reset_index()
    predictions = [
        candidate.evaluate(row.salinity_g_l, row.temperature_c, row.power_kw, 700.0)
        for row in comparison.itertuples()
    ]
    for name in OUTPUTS:
        comparison[f"predicted_{name}"] = [p[name] for p in predictions]
        comparison[f"abs_error_{name}"] = abs(comparison[f"predicted_{name}"] - comparison[name])
    quality_error = float(comparison["abs_error_product_nacl_mg_l"].max())
    flow_pass = (
        comparison["abs_error_permeate_m3_h"]
        <= np.maximum(0.5, 0.1 * comparison["permeate_m3_h"])
    ).all()
    pressure_pass = (comparison["abs_error_pressure_bar"] <= 2.0).all()
    net_pressure_pass = (comparison["predicted_net_driving_pressure_x1_bar"] > 0).all()
    passed = quality_error <= 20.0 and flow_pass and pressure_pass and net_pressure_pass
    summary = {
        "passed": bool(passed), "holdout_count": len(comparison),
        "max_quality_error_mg_l": quality_error,
        "max_permeate_error_m3_h": float(comparison["abs_error_permeate_m3_h"].max()),
        "max_pressure_error_bar": float(comparison["abs_error_pressure_bar"].max()),
        "max_net_driving_pressure_error_bar": float(comparison["abs_error_net_driving_pressure_x1_bar"].max()),
        "scope": "700 m2, fixed-coefficient NaCl WaterTAP 0D; simulated conditions only",
    }
    args.output_dir.mkdir(parents=True)
    comparison.to_csv(args.output_dir / "holdout_comparison.csv", index=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not passed:
        raise RuntimeError(f"Site RO candidate failed validation: {summary}")
    payload["validation"] = summary
    (args.output_dir / "candidate.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
