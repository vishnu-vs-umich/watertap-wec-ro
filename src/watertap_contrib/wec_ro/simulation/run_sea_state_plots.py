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

import numpy as np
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


def plot_sea_state_reference(files: list[Path], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
    color_cycle = plt.get_cmap("tab10").colors

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    ax_scatter, ax_bar = axes
    state_rows: list[dict[str, float | str]] = []

    sc = None
    set_color = {p.stem: color_cycle[i % len(color_cycle)] for i, p in enumerate(files)}
    for k, path in enumerate(files):
        label = path.stem
        sea_states = load_sea_states(str(path))
        tp = [s.tp_s for s in sea_states]
        hs = [s.hs_m for s in sea_states]
        weights = np.array([max(float(s.weight), 0.0) for s in sea_states], dtype=float)
        prob = weights / max(weights.sum(), 1e-12)
        # Approximate deep-water wave power flux per meter crest width [kW/m]:
        # P ~= 0.49 * Hs^2 * Te, with Te ~= 0.9 * Tp.
        energy_kw_per_m = 0.49 * np.square(hs) * (0.9 * np.array(tp, dtype=float))
        max_prob = max(float(prob.max()) if prob.size else 0.0, 1e-9)
        sizes = [90.0 + 360.0 * (pi / max_prob) for pi in prob]

        sc = ax_scatter.scatter(
            tp,
            hs,
            s=sizes,
            marker=marker_cycle[k % len(marker_cycle)],
            c=energy_kw_per_m,
            cmap="plasma",
            vmin=0.0,
            edgecolors="black",
            linewidths=1.2,
            alpha=0.9,
            label=label,
            zorder=5,
        )

        for idx, (tpi, hsi, pi, eflux) in enumerate(zip(tp, hs, prob, energy_kw_per_m), start=1):
            state_id = f"{label}:{idx}"
            state_rows.append(
                {
                    "state_id": state_id,
                    "set_label": label,
                    "probability": float(pi),
                    "energy_kw_per_m": float(eflux),
                    "expected_energy_kw_per_m": float(pi * eflux),
                }
            )
            ax_scatter.annotate(
                f"p={pi:.2f}",
                (tpi, hsi),
                textcoords="offset points",
                xytext=(7, 6),
                fontsize=8,
                color="#222",
            )

    ax_scatter.set_xlabel("Peak period Tp [s]")
    ax_scatter.set_ylabel("Significant wave height Hs [m]")
    ax_scatter.set_title("Sea-state occurrence (size=probability, color=wave energy)")
    ax_scatter.grid(True, alpha=0.3)
    ax_scatter.legend(title="Sea-state set", loc="best", framealpha=0.9)
    if sc is not None:
        fig.colorbar(sc, ax=ax_scatter, shrink=0.9, label="Approx. wave power flux [kW/m]")

    state_df = pd.DataFrame(state_rows)
    if not state_df.empty:
        state_df = state_df.sort_values("expected_energy_kw_per_m", ascending=False)
        bar_colors = [set_color[set_label] for set_label in state_df["set_label"]]
        ax_bar.bar(
            state_df["state_id"],
            state_df["expected_energy_kw_per_m"],
            color=bar_colors,
            edgecolor="black",
            linewidth=0.8,
            alpha=0.85,
        )
    ax_bar.set_xlabel("Sea state (set:index)")
    ax_bar.set_ylabel("Probability-weighted wave energy [kW/m]")
    ax_bar.set_title("Expected energy contribution by sea state")
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.tick_params(axis="x", labelrotation=45)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _jonswap_spectrum(
    freq_hz: np.ndarray, hs_m: float, tp_s: float, gamma: float = 3.3
) -> np.ndarray:
    """Return JONSWAP spectrum S(f) [m^2/Hz], scaled to match Hs."""
    g = 9.81
    fp = 1.0 / max(tp_s, 1e-9)
    sigma = np.where(freq_hz <= fp, 0.07, 0.09)
    r = np.exp(-((freq_hz - fp) ** 2) / (2.0 * (sigma**2) * (fp**2)))

    # Use alpha=1 shape first, then scale so 4*sqrt(m0)=Hs.
    base = (
        (g**2)
        * ((2.0 * np.pi) ** -4)
        * np.maximum(freq_hz, 1e-6) ** -5
        * np.exp(-1.25 * (fp / np.maximum(freq_hz, 1e-6)) ** 4)
        * (gamma**r)
    )
    m0_base = np.trapezoid(base, freq_hz)
    target_m0 = (hs_m / 4.0) ** 2
    scale = target_m0 / max(m0_base, 1e-12)
    return scale * base


def plot_wave_spectra_reference(files: list[Path], output_path: Path) -> Path:
    """Plot per-set probability-weighted JONSWAP spectra."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    freq_hz = np.linspace(0.03, 0.50, 500)
    gamma = 3.3
    color_cycle = plt.get_cmap("tab10").colors

    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)

    for k, path in enumerate(files):
        set_label = path.stem
        set_color = color_cycle[k % len(color_cycle)]
        sea_states = load_sea_states(str(path))
        weights = np.array([max(float(s.weight), 0.0) for s in sea_states], dtype=float)
        probs = weights / max(weights.sum(), 1e-12)

        set_weighted = np.zeros_like(freq_hz)
        for i, (s, p) in enumerate(zip(sea_states, probs), start=1):
            spec = _jonswap_spectrum(freq_hz, s.hs_m, s.tp_s, gamma=gamma)
            set_weighted += p * spec

        ax.plot(
            freq_hz,
            set_weighted,
            color=set_color,
            linewidth=2.4,
            label=f"{set_label} weighted spectrum",
        )

    ax.set_title("Probability-weighted JONSWAP spectra by sea-state set")
    ax.set_xlabel("Frequency, $f$ [Hz]")
    ax.set_ylabel("Weighted spectral density, $S_{\\mathrm{set}}(f)$ [m$^2$/Hz]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    expr = (
        "\n"
        "Spectrum type: JONSWAP\n"
        r"$S(f)=\alpha g^2 (2\pi)^{-4} f^{-5}\exp\!\left[-1.25\left(\frac{f_p}{f}\right)^4\right]\gamma^{r}$" "\n"
        r"$r=\exp\!\left[-\frac{(f-f_p)^2}{2\sigma^2 f_p^2}\right]$" "\n"
        r"$\sigma=0.07\ (f\leq f_p),\ 0.09\ (f>f_p),\ \ f_p=\frac{1}{T_p}$" "\n"
        r"$m_0=\int S(f)\,df,\ \ 4\sqrt{m_0}=H_s,\ \ S_{\mathrm{set}}(f)=\sum_i p_i\,S_i(f)$"
    )
    ax.text(
        0.98,
        0.08,
        expr,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.70", facecolor="white", alpha=0.92, edgecolor="#555"),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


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
    parser.add_argument(
        "--reference-output",
        default="results/sea_state_sets_reference.png",
        help="Output path for separate sea-state probability/energy reference plot.",
    )
    parser.add_argument(
        "--spectra-output",
        default="results/sea_state_spectra.png",
        help="Output path for JONSWAP wave spectra figure.",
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
        artifacts,
        pump_size_kw,
        membrane_area_m2,
        coupling_cfg,
        hs_values=history["hs_m"],
        tp_values=history["tp_s"],
    )
    out = plot_sea_states(
        grid, history, Path(args.output), pump_size_kw, membrane_area_m2
    )
    print(f"Saved figure to {out}")

    ref_out = plot_sea_state_reference(files, Path(args.reference_output))
    print(f"Saved sea-state reference figure to {ref_out}")
    spec_out = plot_wave_spectra_reference(files, Path(args.spectra_output))
    print(f"Saved sea-state spectra figure to {spec_out}")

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
