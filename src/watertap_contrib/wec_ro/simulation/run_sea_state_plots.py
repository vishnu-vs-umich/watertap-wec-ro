"""Run every sea-state CSV in a folder and plot the combined response surface.

Discovers all ``sea_state_*.csv`` files under a directory (default
``data/climates``), evaluates each set of sea states through the surrogate
chain (wave surrogate -> delivered pump power -> RO surrogate -> water), writes
a combined history CSV, and renders the two-panel figure:

* Left  : WEC delivered pump power [kW].
* Right : RO water output [m3/h] at the chosen design.

Unlike calling ``plot_sea_states`` repeatedly, this rebuilds the history from
scratch on every invocation, so re-running never duplicates rows.

Usage
-----
::

    python -m watertap_contrib.wec_ro.simulation.run_sea_state_plots

    python -m watertap_contrib.wec_ro.simulation.run_sea_state_plots \
        --climates-dir data/climates --output results/sea_state_response.png
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from watertap_contrib.wec_ro.config import CouplingConfig
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts
from watertap_contrib.wec_ro.simulation.wec_runtime import load_sea_states
from watertap_contrib.wec_ro.simulation.plot_sea_states import (
    HISTORY_COLUMNS,
    build_response_grid,
    evaluate_state,
    plot_sea_states,
    _load_design,
)

DEFAULT_CLIMATES_DIR = "data/climates"


def _natural_key(path: Path) -> list:
    """Sort key that orders sea_state_2 before sea_state_10."""
    return [
        int(tok) if tok.isdigit() else tok
        for tok in re.split(r"(\d+)", path.stem)
    ]


def discover_sea_state_files(climates_dir: Path) -> list[Path]:
    files = sorted(climates_dir.glob("sea_state_*.csv"), key=_natural_key)
    return files


def build_history(
    files: list[Path],
    artifacts: SurrogateArtifacts,
    pump_size_kw: float,
    membrane_area_m2: float,
    coupling_cfg: CouplingConfig,
) -> pd.DataFrame:
    timestamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for path in files:
        label = path.stem  # e.g. "sea_state_1"
        sea_states = load_sea_states(str(path))
        for s in sea_states:
            r = evaluate_state(
                artifacts, s.hs_m, s.tp_s, pump_size_kw, membrane_area_m2, coupling_cfg
            )
            rows.append(
                {
                    "run_label": label,
                    "timestamp": timestamp,
                    "hs_m": s.hs_m,
                    "tp_s": s.tp_s,
                    "weight": s.weight,
                    "wec_mean_kw": r["wec_mean_kw"],
                    "delivered_pump_kw": r["delivered_pump_kw"],
                    "water_m3_h": r["water_m3_h"],
                    "pump_size_kw": pump_size_kw,
                    "membrane_area_m2": membrane_area_m2,
                }
            )
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--climates-dir",
        default=DEFAULT_CLIMATES_DIR,
        help="Directory containing sea_state_*.csv files.",
    )
    parser.add_argument(
        "--design-summary",
        default="results/best_design_summary.json",
        help="JSON with pump_size_kw and membrane_area_m2 for the heatmap design.",
    )
    parser.add_argument(
        "--history",
        default="results/sea_state_history.csv",
        help="Output CSV of per-sea-state results (rebuilt each run).",
    )
    parser.add_argument(
        "--output",
        default="results/sea_state_response.png",
        help="Output figure path.",
    )
    args = parser.parse_args()

    climates_dir = Path(args.climates_dir)
    files = discover_sea_state_files(climates_dir)
    if not files:
        raise SystemExit(f"No sea_state_*.csv files found in {climates_dir}")

    artifacts = SurrogateArtifacts()
    coupling_cfg = CouplingConfig()
    pump_size_kw, membrane_area_m2 = _load_design(Path(args.design_summary))

    print(f"Found {len(files)} sea-state files:")
    for f in files:
        print(f"  - {f.name}")

    history = build_history(
        files, artifacts, pump_size_kw, membrane_area_m2, coupling_cfg
    )

    history_path = Path(args.history)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(history_path, index=False)
    print(f"Wrote {len(history)} rows to {history_path}")

    grid = build_response_grid(
        artifacts, pump_size_kw, membrane_area_m2, coupling_cfg
    )
    out = plot_sea_states(
        grid, history, Path(args.output), pump_size_kw, membrane_area_m2
    )
    print(f"Saved figure to {out}")

    summary = (
        history.assign(_w=history["weight"])
        .groupby("run_label")
        .apply(
            lambda g: pd.Series(
                {
                    "states": len(g),
                    "mean_pump_kw": g["delivered_pump_kw"].mean(),
                    "weighted_water_m3_h": (g["water_m3_h"] * g["weight"]).sum()
                    / g["weight"].sum(),
                }
            ),
            include_groups=False,
        )
        .round(2)
    )
    print("\nPer sea-state summary:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
