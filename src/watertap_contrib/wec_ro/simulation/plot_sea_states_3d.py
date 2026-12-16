"""Plot 3D sea-state response surfaces with sea-state markers.

Builds two 3D panels over the Hs-Tp plane:

* Left  : WEC delivered pump power [kW]
* Right : RO water output [m3/h]

Markers show the currently provided sea states only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from watertap_contrib.wec_ro.config import CouplingConfig
from watertap_contrib.wec_ro.simulation.plot_sea_states import (
    build_response_grid,
    evaluate_state,
)
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts
from watertap_contrib.wec_ro.simulation.wec_runtime import default_sea_states, load_sea_states


def _load_design(design_path: Path) -> tuple[float, float]:
    if design_path.exists():
        with design_path.open(encoding="utf-8") as f:
            d = json.load(f)
        return float(d["pump_size_kw"]), float(d["membrane_area_m2"])
    return 160.0, 1000.0


def _natural_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", path.stem)]


def _evaluate_marker_rows(
    artifacts: SurrogateArtifacts,
    source_files: list[Path],
    pump_size_kw: float,
    membrane_area_m2: float,
    coupling_cfg: CouplingConfig,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for source in source_files:
        label = source.stem
        if source.exists():
            sea_states = load_sea_states(str(source))
        else:
            sea_states = default_sea_states()
            label = "default"

        for s in sea_states:
            r = evaluate_state(
                artifacts, s.hs_m, s.tp_s, pump_size_kw, membrane_area_m2, coupling_cfg
            )
            rows.append(
                {
                    "run_label": label,
                    "hs_m": s.hs_m,
                    "tp_s": s.tp_s,
                    "weight": s.weight,
                    "delivered_pump_kw": r["delivered_pump_kw"],
                    "water_m3_h": r["water_m3_h"],
                }
            )
    return pd.DataFrame(rows)


def plot_sea_states_3d(
    grid: dict[str, np.ndarray],
    marker_rows: pd.DataFrame,
    output_path: Path,
    pump_size_kw: float,
    membrane_area_m2: float,
    back_view: bool = False,
    reverse_axes: bool = False,
    interactive: bool = False,
    start_elev: float = 28.0,
    start_azim: float | None = None,
    start_roll: float = 0.0,
) -> Path:
    import matplotlib

    if interactive:
        backend_ok = False
        for gui_backend in ("qtagg", "tkagg"):
            try:
                matplotlib.use(gui_backend, force=True)
                backend_ok = True
                break
            except Exception:
                continue
        if not backend_ok:
            raise RuntimeError(
                "Interactive mode requires a GUI matplotlib backend (QtAgg/TkAgg). "
                "Install a supported GUI toolkit or run without --interactive."
            )
    else:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors

    tp_axis = grid["tp_axis"]
    hs_axis = grid["hs_axis"]
    tp_mesh, hs_mesh = np.meshgrid(tp_axis, hs_axis)
    run_labels = list(dict.fromkeys(marker_rows["run_label"].tolist()))
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
    color_cycle = plt.get_cmap("tab10").colors

    panels = [
        ("delivered_pump_kw", "WEC delivered pump power [kW]", grid["power"], "turbo"),
        ("water_m3_h", "RO water output [m3/h]", grid["water"], "turbo"),
    ]

    axes_3d = []
    figures = []

    def _apply_view(ax, elev: float, azim: float, roll: float) -> None:
        try:
            ax.view_init(elev=elev, azim=azim, roll=roll)
        except TypeError:
            ax.view_init(elev=elev, azim=azim)

    default_azim = 50.0 if back_view else -130.0
    azim = default_azim if start_azim is None else float(start_azim)

    state = {
        "elev": float(start_elev),
        "azim": float(azim),
        "roll": float(start_roll),
    }

    def _on_key(event) -> None:
        if event.key == "left":
            state["azim"] -= 5.0
        elif event.key == "right":
            state["azim"] += 5.0
        elif event.key == "up":
            state["elev"] += 5.0
        elif event.key == "down":
            state["elev"] -= 5.0
        elif event.key == "q":
            state["roll"] -= 5.0
        elif event.key == "e":
            state["roll"] += 5.0
        else:
            return
        for ax in axes_3d:
            _apply_view(
                ax,
                elev=state["elev"],
                azim=state["azim"],
                roll=state["roll"],
            )
        for f in figures:
            f.canvas.draw_idle()

    panel_suffixes = ["wec_power", "ro_water"]
    saved_paths: list[Path] = []

    for i, (z_col, title, z_field, cmap) in enumerate(panels, start=1):
        if interactive:
            fig = plt.figure(figsize=(9.5, 7.5), constrained_layout=True)
            ax = fig.add_subplot(1, 1, 1, projection="3d")
        else:
            if i == 1:
                fig = plt.figure(figsize=(16, 7), constrained_layout=True)
            ax = fig.add_subplot(1, 2, i, projection="3d")
        figures.append(fig)
        axes_3d.append(ax)
        surf = ax.plot_surface(
            tp_mesh,
            hs_mesh,
            z_field,
            cmap=cmap,
            norm=colors.PowerNorm(gamma=0.65),
            linewidth=0,
            antialiased=True,
            alpha=0.9,
        )
        for k, label in enumerate(run_labels):
            sub = marker_rows[marker_rows["run_label"] == label]
            weights = sub["weight"].to_numpy(dtype=float)
            sizes = 40.0 + 220.0 * (weights / max(weights.max(), 1e-9))
            ax.scatter(
                sub["tp_s"],
                sub["hs_m"],
                sub[z_col],
                s=sizes,
                c=[color_cycle[k % len(color_cycle)]],
                marker=marker_cycle[k % len(marker_cycle)],
                edgecolors="black",
                linewidths=1.1,
                depthshade=True,
                zorder=5,
                label=label,
            )
            for x, y, z in zip(sub["tp_s"], sub["hs_m"], sub[z_col]):
                ax.text(
                    float(x),
                    float(y),
                    float(z),
                    f"{float(z):.2f}",
                    fontsize=8.5,
                    color="black",
                    zorder=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.2},
                )
        ax.set_xlabel("Peak period Tp [s]")
        ax.set_ylabel("Significant wave height Hs [m]")
        ax.set_zlabel(title)
        ax.set_title(title)
        if reverse_axes:
            ax.set_xlim(tp_axis[-1], tp_axis[0])
            ax.set_ylim(hs_axis[-1], hs_axis[0])
        else:
            ax.set_xlim(tp_axis[0], tp_axis[-1])
            ax.set_ylim(hs_axis[0], hs_axis[-1])
        if interactive:
            z_base = float(np.nanmin(z_field))
            x_ref = float(ax.get_xlim()[0])
            y_ref = float(ax.get_ylim()[0])
            for k, label in enumerate(run_labels):
                sub = marker_rows[marker_rows["run_label"] == label]
                line_color = color_cycle[k % len(color_cycle)]
                for x, y, z in zip(sub["tp_s"], sub["hs_m"], sub[z_col]):
                    # Draw trails from marker to axes plus vertical drop to the base plane.
                    ax.plot([x, x], [y, y], [z_base, z], color=line_color, linestyle="--", linewidth=1.0, alpha=0.55)
                    ax.plot([x, x_ref], [y, y], [z, z], color=line_color, linestyle="--", linewidth=1.0, alpha=0.55)
                    ax.plot([x, x], [y, y_ref], [z, z], color=line_color, linestyle="--", linewidth=1.0, alpha=0.55)
        _apply_view(ax, elev=float(start_elev), azim=azim, roll=float(start_roll))
        # Left-click rotate, right-click pan.
        ax.mouse_init(rotate_btn=1, pan_btn=3)
        fig.colorbar(surf, ax=ax, shrink=0.75, pad=0.08)
        handles, labels = ax.get_legend_handles_labels()
        if interactive:
            legend = fig.legend(
                handles,
                labels,
                title="sea-state set",
                loc="upper left",
                bbox_to_anchor=(0.01, 0.95),
                bbox_transform=fig.transFigure,
                fontsize=10,
                title_fontsize=11,
                labelspacing=1.35,
                borderpad=1.3,
                handletextpad=0.9,
                framealpha=0.9,
            )
        else:
            legend = ax.legend(
                handles,
                labels,
                title="sea-state set",
                loc="upper left",
                bbox_to_anchor=(-0.15, 0.97),
                bbox_transform=ax.transAxes,
                fontsize=10,
                title_fontsize=11,
                labelspacing=1.35,
                borderpad=1.3,
                handletextpad=0.9,
                framealpha=0.9,
            )
        legend.set_draggable(False)
        if interactive:
            fig.suptitle(
                f"{title}  (design: pump {pump_size_kw:.0f} kW, membrane {membrane_area_m2:.0f} m2)",
                fontsize=12.5,
            )
            panel_output = output_path.with_name(
                f"{output_path.stem}_{panel_suffixes[i - 1]}{output_path.suffix}"
            )
            panel_output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(panel_output, dpi=150)
            saved_paths.append(panel_output)

    if not interactive:
        fig.suptitle(
            f"3D sea-state response surface  "
            f"(design: pump {pump_size_kw:.0f} kW, membrane {membrane_area_m2:.0f} m2)",
            fontsize=13,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    if interactive:
        for f in figures:
            f.canvas.mpl_connect("key_press_event", _on_key)
        print(
            "Interactive view enabled in two separate windows: mouse=rotate/pan, "
            "arrow keys=elev/azim, q/e=roll."
        )
        if saved_paths:
            print("Saved snapshots:")
            for p in saved_paths:
                print(f"  - {p}")
        plt.show(block=True)
    else:
        plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sea-states-file",
        default=None,
        help="Single CSV of sea states (columns hs_m, tp_s, optional weight).",
    )
    parser.add_argument(
        "--climates-dir",
        default="data/climates",
        help="Directory containing sea_state_*.csv files (used when --sea-states-file is not set).",
    )
    parser.add_argument(
        "--design-summary",
        default="results/best_design_summary.json",
        help="JSON with pump_size_kw and membrane_area_m2.",
    )
    parser.add_argument(
        "--output",
        default="results/sea_state_response_3d.png",
        help="Output 3D figure path.",
    )
    parser.add_argument(
        "--n-hs",
        type=int,
        default=100,
        help="Number of Hs grid points (minimum enforced: 20, default: 100).",
    )
    parser.add_argument(
        "--n-tp",
        type=int,
        default=100,
        help="Number of Tp grid points (minimum enforced: 20, default: 100).",
    )
    parser.add_argument(
        "--front-view",
        action="store_true",
        help="Use original front-side view (default is back-side view).",
    )
    parser.add_argument(
        "--normal-axes",
        action="store_true",
        help="Use normal axis directions (default is reversed axes).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive window for rotate/pan with keyboard roll controls.",
    )
    parser.add_argument(
        "--start-elev",
        type=float,
        default=28.0,
        help="Initial elevation angle (degrees).",
    )
    parser.add_argument(
        "--start-azim",
        type=float,
        default=None,
        help="Initial azimuth angle (degrees).",
    )
    parser.add_argument(
        "--start-roll",
        type=float,
        default=0.0,
        help="Initial roll angle (degrees).",
    )
    args = parser.parse_args()

    artifacts = SurrogateArtifacts()
    coupling_cfg = CouplingConfig()
    pump_size_kw, membrane_area_m2 = _load_design(Path(args.design_summary))

    if args.sea_states_file is not None:
        source_files = [Path(args.sea_states_file)]
    else:
        climates_dir = Path(args.climates_dir)
        source_files = sorted(climates_dir.glob("sea_state_*.csv"), key=_natural_key)
        if not source_files:
            source_files = [Path("data/sea_states.csv")]

    marker_rows = _evaluate_marker_rows(
        artifacts=artifacts,
        source_files=source_files,
        pump_size_kw=pump_size_kw,
        membrane_area_m2=membrane_area_m2,
        coupling_cfg=coupling_cfg,
    )
    grid = build_response_grid(
        artifacts=artifacts,
        pump_size_kw=pump_size_kw,
        membrane_area_m2=membrane_area_m2,
        coupling_cfg=coupling_cfg,
        hs_values=marker_rows["hs_m"],
        tp_values=marker_rows["tp_s"],
        n_hs=args.n_hs,
        n_tp=args.n_tp,
    )
    out = plot_sea_states_3d(
        grid=grid,
        marker_rows=marker_rows,
        output_path=Path(args.output),
        pump_size_kw=pump_size_kw,
        membrane_area_m2=membrane_area_m2,
        back_view=not args.front_view,
        reverse_axes=not args.normal_axes,
        interactive=args.interactive,
        start_elev=args.start_elev,
        start_azim=args.start_azim,
        start_roll=args.start_roll,
    )
    if args.interactive:
        print("Opened interactive 3D windows.")
    else:
        print(f"Saved 3D figure to {out}")


if __name__ == "__main__":
    main()
