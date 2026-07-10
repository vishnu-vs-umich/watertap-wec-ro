"""Plot intra-day time-series dynamics of the best WEC-RO design.

Reads ``results/timeseries.csv`` (written by ``run_simulation``) and renders a
two-panel figure sharing a common time-of-day axis:

* Top    : delivered RO pump power [kW].
* Bottom : RO permeate water output [m3/h].

Every sea state is overlaid in its own color (consistent across both panels), so
the intra-day fluctuation -- and how water output tracks delivered power -- is
visible for each climate at once. The raw 5-minute trace is drawn faint with a
bold rolling mean on top to reveal the underlying level through the wave-driven
scatter.

Usage
-----
Plot the most recent run's time series::

    python -m watertap_contrib.wec_ro.simulation.plot_timeseries

Point at a specific time-series CSV / output path::

    python -m watertap_contrib.wec_ro.simulation.plot_timeseries \
        --timeseries-file results/timeseries.csv \
        --output results/timeseries_dynamics.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


def plot_timeseries(
    timeseries: pd.DataFrame,
    output_path: str | Path = "results/timeseries_dynamics.png",
    smoothing_window: int = 12,
) -> Path:
    """Render the stacked power / water time-series figure.

    Parameters
    ----------
    timeseries : pd.DataFrame
        Must contain columns ``time_s``, ``scenario``, ``hs_m``, ``tp_s``,
        ``p_pump_kw`` and ``permeate_m3_h``.
    output_path : str or Path
        PNG destination. A sibling ``.pdf`` is written alongside it.
    smoothing_window : int
        Rolling-mean window (in timesteps) used for the bold trend line.
        With a 300 s timestep, 12 steps is a 1-hour moving average.

    Returns
    -------
    Path
        The PNG path that was written.
    """
    required = {"time_s", "scenario", "hs_m", "tp_s", "p_pump_kw", "permeate_m3_h"}
    missing = required - set(timeseries.columns)
    if missing:
        raise ValueError(
            f"Time-series data is missing required column(s): "
            f"{', '.join(sorted(missing))}."
        )

    scenarios = sorted(timeseries["scenario"].unique())
    cmap = plt.get_cmap("tab10").colors

    fig, (ax_power, ax_water) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True
    )

    panels = [
        (ax_power, "p_pump_kw", "Delivered pump power [kW]"),
        (ax_water, "permeate_m3_h", "Water output [m$^3$/h]"),
    ]

    for i, scenario_id in enumerate(scenarios):
        sub = timeseries.loc[timeseries["scenario"] == scenario_id].sort_values(
            "time_s"
        )
        color = cmap[i % len(cmap)]
        hours = sub["time_s"].to_numpy() / 3600.0
        for ax, field, _ in panels:
            values = sub[field]
            ax.plot(hours, values, color=color, linewidth=0.7, alpha=0.30)
            trend = values.rolling(smoothing_window, center=True, min_periods=1).mean()
            ax.plot(hours, trend, color=color, linewidth=2.0)

    for ax, _, ylabel in panels:
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.3)

    ax_power.set_xlim(left=0.0)
    ax_water.set_xlabel("Time of day [h]")
    ax_power.set_title("WEC-RO intra-day dynamics (best design)")

    # Sea-state color legend (one entry per scenario) on the top panel.
    state_handles = []
    for i, scenario_id in enumerate(scenarios):
        first = timeseries.loc[timeseries["scenario"] == scenario_id].iloc[0]
        color = cmap[i % len(cmap)]
        state_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2.5,
                label=f"Hs {first['hs_m']:.2f} m, Tp {first['tp_s']:.1f} s",
            )
        )
    ax_power.legend(
        handles=state_handles,
        title="Sea state",
        loc="lower left",
        ncol=len(state_handles),
        framealpha=0.9,
        fontsize=9,
    )

    # Note explaining faint vs bold lines.
    ax_water.text(
        0.99,
        0.03,
        f"faint = 5-min trace · bold = {smoothing_window * 5}-min rolling mean",
        transform=ax_water.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        style="italic",
        color="#555",
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot intra-day WEC-RO power/water time-series dynamics."
    )
    parser.add_argument(
        "--timeseries-file",
        default="results/timeseries.csv",
        help="Path to the time-series CSV written by run_simulation.",
    )
    parser.add_argument(
        "--output",
        default="results/timeseries_dynamics.png",
        help="Output PNG path (a sibling .pdf is written alongside).",
    )
    args = parser.parse_args()

    ts_path = Path(args.timeseries_file)
    if not ts_path.exists():
        raise FileNotFoundError(
            f"Time-series file '{ts_path}' not found. Run the simulation first: "
            f"python -m watertap_contrib.wec_ro.simulation.run_simulation ..."
        )

    timeseries = pd.read_csv(ts_path)
    out = plot_timeseries(timeseries, output_path=args.output)
    print(f"Saved time-series plot to {out} (and {out.with_suffix('.pdf')})")


if __name__ == "__main__":
    main()
