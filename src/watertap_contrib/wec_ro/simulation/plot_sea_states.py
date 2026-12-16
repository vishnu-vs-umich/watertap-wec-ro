"""Plot sea states on the WEC-power / RO-water response surface.

Builds a two-panel figure over the Hs-Tp plane:

* Left  : WEC delivered pump power [kW] (heatmap).
* Right : RO permeate water output [m3/h] at a chosen design (heatmap).

Actual sea states are overlaid as scatter markers (size = weight). Results for
every run are appended to a persistent history CSV so that multiple runs -- each
with a different set of sea states -- can be plotted together on the same
response surface, colored by run label.

Usage
-----
Single run (uses data/sea_states.csv and results/best_design_summary.json)::

    python -m watertap_contrib.wec_ro.simulation.plot_sea_states \
        --sea-states-file data/sea_states.csv --label baseline

Overlay a second run with different sea states::

    python -m watertap_contrib.wec_ro.simulation.plot_sea_states \
        --sea-states-file data/storm_states.csv --label storm

Re-plot the accumulated history without adding a new run::

    python -m watertap_contrib.wec_ro.simulation.plot_sea_states --history-only
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.config import CouplingConfig
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts
from watertap_contrib.wec_ro.simulation.wec_runtime import load_sea_states, default_sea_states


HISTORY_COLUMNS = [
    "run_label",
    "timestamp",
    "hs_m",
    "tp_s",
    "weight",
    "wec_mean_kw",
    "delivered_pump_kw",
    "water_m3_h",
    "pump_size_kw",
    "membrane_area_m2",
]


def _conversion_efficiency(coupling_cfg: CouplingConfig) -> float:
    return (
        coupling_cfg.pto_efficiency
        * coupling_cfg.electrical_efficiency
        * coupling_cfg.vfd_efficiency
    )


def evaluate_state(
    artifacts: SurrogateArtifacts,
    hs_m: float,
    tp_s: float,
    pump_size_kw: float,
    membrane_area_m2: float,
    coupling_cfg: CouplingConfig,
) -> dict[str, float]:
    """Map one sea state to steady-state WEC power and RO water output.

    Uses the mean WEC power as the representative operating point (matches the
    dispatch model with no storage): the pump runs at
    ``min(pump_size_kw, wec_mean * conversion_eff)``, clipped to the RO pump
    limits, and that power sets the RO permeate via the RO surrogate.
    """
    conv_eff = _conversion_efficiency(coupling_cfg)
    wave = artifacts.eval_wave(hs_m, tp_s)
    wec_mean_kw = float(wave["p_pump_mean_kw"])

    delivered = min(pump_size_kw, wec_mean_kw * conv_eff)
    delivered = float(
        np.clip(delivered, coupling_cfg.ro_pump_min_kw, coupling_cfg.ro_pump_max_kw)
    )
    ro = artifacts.eval_ro(delivered, membrane_area_m2)
    return {
        "wec_mean_kw": wec_mean_kw,
        "delivered_pump_kw": delivered,
        "water_m3_h": float(ro["permeate_m3_h"]),
    }


def build_response_grid(
    artifacts: SurrogateArtifacts,
    pump_size_kw: float,
    membrane_area_m2: float,
    coupling_cfg: CouplingConfig,
    hs_values: np.ndarray | pd.Series | list[float] | None = None,
    tp_values: np.ndarray | pd.Series | list[float] | None = None,
    hs_range: tuple[float, float] = (0.4, 3.7),
    tp_range: tuple[float, float] = (4.8, 11.4),
    n_hs: int = 25,
    n_tp: int = 25,
) -> dict[str, np.ndarray]:
    """Sweep an Hs x Tp grid through the surrogate chain for the heatmaps.

    When sea-state values are provided, bounds are taken from those states to
    reduce extrapolation. The mesh is always at least 20 x 20.
    """
    if hs_values is not None:
        hs_vals = np.asarray(hs_values, dtype=float)
        hs_range = (float(np.min(hs_vals)), float(np.max(hs_vals)))
    if tp_values is not None:
        tp_vals = np.asarray(tp_values, dtype=float)
        tp_range = (float(np.min(tp_vals)), float(np.max(tp_vals)))

    if hs_range[0] == hs_range[1]:
        hs_range = (hs_range[0] - 0.05, hs_range[1] + 0.05)
    if tp_range[0] == tp_range[1]:
        tp_range = (tp_range[0] - 0.05, tp_range[1] + 0.05)

    n_hs = max(20, int(n_hs))
    n_tp = max(20, int(n_tp))
    hs_axis = np.linspace(hs_range[0], hs_range[1], n_hs)
    tp_axis = np.linspace(tp_range[0], tp_range[1], n_tp)
    power = np.zeros((n_hs, n_tp))
    water = np.zeros((n_hs, n_tp))
    for i, hs in enumerate(hs_axis):
        for j, tp in enumerate(tp_axis):
            r = evaluate_state(
                artifacts, hs, tp, pump_size_kw, membrane_area_m2, coupling_cfg
            )
            power[i, j] = r["delivered_pump_kw"]
            water[i, j] = r["water_m3_h"]
    return {"hs_axis": hs_axis, "tp_axis": tp_axis, "power": power, "water": water}


def append_history(history_path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Append per-sea-state rows to the persistent history CSV and return all."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if history_path.exists():
        existing = pd.read_csv(history_path)
        combined = pd.concat([existing, rows], ignore_index=True)
    else:
        combined = rows.copy()
    combined.to_csv(history_path, index=False)
    return combined


def plot_sea_states(
    grid: dict[str, np.ndarray],
    history: pd.DataFrame,
    output_path: Path,
    pump_size_kw: float,
    membrane_area_m2: float,
    marker_data: pd.DataFrame | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    tp_axis = grid["tp_axis"]
    hs_axis = grid["hs_axis"]

    panels = [
        (axes[0], grid["power"], "WEC delivered pump power [kW]", "viridis", "delivered_pump_kw", ".2f"),
        (axes[1], grid["water"], "RO water output [m3/h]", "YlGnBu", "water_m3_h", ".2f"),
    ]

    marker_rows = marker_data if marker_data is not None else history
    run_labels = list(dict.fromkeys(marker_rows["run_label"].tolist()))
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
    color_cycle = plt.get_cmap("tab10").colors
    run_colors = {
        label: color_cycle[k % len(color_cycle)]
        for k, label in enumerate(run_labels)
    }

    for ax, field, title, cmap, annot_col, annot_fmt in panels:
        cf = ax.contourf(tp_axis, hs_axis, field, levels=20, cmap=cmap)
        fig.colorbar(cf, ax=ax, shrink=0.9)
        ax.set_xlabel("Peak period Tp [s]")
        ax.set_ylabel("Significant wave height Hs [m]")
        ax.set_title(title)
        # Keep the heatmap full-bleed but let edge markers/labels draw fully.
        ax.set_xlim(tp_axis[0], tp_axis[-1])
        ax.set_ylim(hs_axis[0], hs_axis[-1])

        for k, label in enumerate(run_labels):
            sub = marker_rows[marker_rows["run_label"] == label]
            weights = sub["weight"].to_numpy(dtype=float)
            sizes = 80.0 + 400.0 * (weights / max(weights.max(), 1e-9))
            ax.scatter(
                sub["tp_s"],
                sub["hs_m"],
                s=sizes,
                marker=marker_cycle[k % len(marker_cycle)],
                edgecolors="black",
                facecolors=[run_colors[label]],
                linewidths=1.3,
                alpha=0.95,
                label=label,
                zorder=5,
                clip_on=False,
            )
        for _, row in marker_rows.iterrows():
            ax.annotate(
                f"{row[annot_col]:{annot_fmt}}",
                (row["tp_s"], row["hs_m"]),
                textcoords="offset points",
                xytext=(7, 7),
                fontsize=8,
                fontweight="bold",
                color="black",
                zorder=6,
                clip_on=False,
            )
        if len(run_labels) > 1:
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker=marker_cycle[k % len(marker_cycle)],
                    color="none",
                    markerfacecolor=run_colors[label],
                    markeredgecolor="black",
                    markeredgewidth=1.2,
                    markersize=10,
                    linestyle="none",
                    label=label,
                )
                for k, label in enumerate(run_labels)
            ]
            ax.legend(
                handles=handles,
                title="sea-state set",
                loc="upper left",
                fontsize=8,
                title_fontsize=9,
                labelspacing=1.6,
                borderpad=1.0,
                handletextpad=0.8,
                framealpha=0.85,
            )

    fig.suptitle(
        f"Sea-state response surface  "
        f"(design: pump {pump_size_kw:.0f} kW, membrane {membrane_area_m2:.0f} m2)",
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _load_design(design_path: Path) -> tuple[float, float]:
    if design_path.exists():
        with design_path.open(encoding="utf-8") as f:
            d = json.load(f)
        return float(d["pump_size_kw"]), float(d["membrane_area_m2"])
    # Fallback if no optimization has been run yet.
    return 160.0, 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sea-states-file",
        default="data/sea_states.csv",
        help="CSV of sea states (columns hs_m, tp_s, optional weight).",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Run label for this set of sea states (default: timestamp).",
    )
    parser.add_argument(
        "--design-summary",
        default="results/best_design_summary.json",
        help="JSON with pump_size_kw and membrane_area_m2 for the heatmap design.",
    )
    parser.add_argument(
        "--history",
        default="results/sea_state_history.csv",
        help="Persistent CSV accumulating per-sea-state results across runs.",
    )
    parser.add_argument(
        "--output",
        default="results/sea_state_response.png",
        help="Output figure path.",
    )
    parser.add_argument(
        "--history-only",
        action="store_true",
        help="Re-plot the existing history without adding a new run.",
    )
    args = parser.parse_args()

    artifacts = SurrogateArtifacts()
    coupling_cfg = CouplingConfig()
    pump_size_kw, membrane_area_m2 = _load_design(Path(args.design_summary))
    history_path = Path(args.history)

    marker_rows: pd.DataFrame
    if args.history_only:
        if not history_path.exists():
            raise SystemExit(f"No history file at {history_path}; run without --history-only first.")
        history = pd.read_csv(history_path)
        marker_rows = history
    else:
        if Path(args.sea_states_file).exists():
            sea_states = load_sea_states(args.sea_states_file)
        else:
            sea_states = default_sea_states()
        run_label = args.label or datetime.now().strftime("%Y%m%d-%H%M%S")
        timestamp = datetime.now().isoformat(timespec="seconds")

        rows = []
        for s in sea_states:
            r = evaluate_state(
                artifacts, s.hs_m, s.tp_s, pump_size_kw, membrane_area_m2, coupling_cfg
            )
            rows.append(
                {
                    "run_label": run_label,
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
        new_rows = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
        history = append_history(history_path, new_rows)
        marker_rows = new_rows
        print(f"Appended {len(new_rows)} sea states under run '{run_label}' to {history_path}")

    grid = build_response_grid(
        artifacts,
        pump_size_kw,
        membrane_area_m2,
        coupling_cfg,
        hs_values=marker_rows["hs_m"],
        tp_values=marker_rows["tp_s"],
    )
    out = plot_sea_states(
        grid,
        history,
        Path(args.output),
        pump_size_kw,
        membrane_area_m2,
        marker_data=marker_rows,
    )
    print(f"Saved figure to {out}")


if __name__ == "__main__":
    main()
