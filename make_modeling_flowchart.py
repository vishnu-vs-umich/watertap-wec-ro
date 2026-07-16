"""Render the WaterTAP WEC-RO modeling pipeline flowchart.

Reproduces the three-phase pipeline diagram and adds a new front-end phase
(PHASE 0) for the community demand-driven WEC sizing workflow, whose selected
scale factor / WaveBot dimensions feed the surrogate retraining in PHASE 1.

Usage
-----
    python make_modeling_flowchart.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# Palette (matched to the original diagram)
# ---------------------------------------------------------------------------
ENTRY = "#3F5C9E"
ENTRY_B = "#2F4A86"
PROC = "#D6E0F3"
PROC_B = "#8CA6D8"
PHYS = "#F6D9A6"
PHYS_B = "#D9A94E"
DATA = "#C9E6C4"
DATA_B = "#7EBE77"
SURR = "#F6C6C6"
SURR_B = "#D98A8A"
OUT = "#F9E6A8"
OUT_B = "#E4C55E"
CFG = "#E3E3E3"
CFG_B = "#B0B0B0"

HDR1 = "#C6D3EC"
HDR2 = "#D2E9D2"
HDR3 = "#FAEFC8"
HDR0 = "#E6DAF0"

RED = "#C0392B"
GOLD = "#B9770E"
EDGE = "#3A3A3A"

DASH = (0, (6, 3))


def _fig():
    fig, ax = plt.subplots(figsize=(16.5, 13.2))
    ax.set_xlim(0, 164)
    ax.set_ylim(-14, 118)
    ax.axis("off")
    return fig, ax


def box(ax, cx, cy, w, h, text, fill, border, fontcolor="black", bold=False, fontsize=9.5):
    x, y = cx - w / 2.0, cy - h / 2.0
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,rounding_size=1.4,pad=0.95",
        linewidth=1.4,
        edgecolor=border,
        facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=fontcolor,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def header(ax, cx, cy, w, text, fill):
    box(ax, cx, cy, w, 3.4, text, fill, fill, bold=True, fontsize=11.0)


def subtitle(ax, cx, cy, text):
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=7.5,
        style="italic",
        family="monospace",
        color="#333333",
    )


def arrow(ax, p1, p2, color=EDGE, lw=1.7, style="-", rad=0.0, ms=14):
    a = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=ms,
        lw=lw,
        color=color,
        linestyle=style,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=1,
        shrinkB=1,
        zorder=3,
    )
    ax.add_patch(a)


def main() -> None:
    fig, ax = _fig()

    ax.text(
        82,
        115.5,
        "WaterTAP WEC\u2013RO  \u00b7  Modeling Pipeline",
        ha="center",
        va="center",
        fontsize=21,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # PHASE 0 : community demand-driven WEC sizing (new front-end band)
    # ------------------------------------------------------------------
    header(ax, 82, 108, 156, "PHASE 0 \u00b7 COMMUNITY DEMAND-DRIVEN WEC SIZING", HDR0)
    subtitle(
        ax,
        82,
        103.3,
        "python -m ...demand_design_optimization --water-demand 100000 "
        "--water-demand-unit gpd --wec-backend wecopttool",
    )

    y0 = 97.5
    box(ax, 18.5, y0, 27, 6.6, "Community water demand\n(gpd / m\u00b3\u00b7day)", DATA, DATA_B)
    box(
        ax,
        50.5,
        y0,
        27,
        6.6,
        "demand_design_optimization.py\noptimize_wec_for_water_demand()",
        ENTRY,
        ENTRY_B,
        fontcolor="white",
        bold=True,
        fontsize=7.4,
    )
    box(
        ax,
        82.5,
        y0,
        27,
        6.6,
        "required_pump_power_kw \u2192\nscale-factor sweep\n\u2192 WecOptTool WaveBot",
        PROC,
        PROC_B,
        fontsize=8.6,
    )
    box(
        ax,
        114.5,
        y0,
        27,
        6.6,
        "select scale meeting demand\n\u2192 wavebot_dimensions(scale)",
        PROC,
        PROC_B,
        fontsize=8.6,
    )
    box(
        ax,
        146.5,
        y0,
        27,
        6.6,
        "user_input_design_summary.json\n(selected_scale_factor,\nr1, r2, h1, h2)",
        OUT,
        OUT_B,
        fontsize=7.9,
    )

    arrow(ax, (32, y0), (37, y0))
    arrow(ax, (64, y0), (69, y0))
    arrow(ax, (96, y0), (101, y0))
    arrow(ax, (128, y0), (133, y0))

    # Hand-off: selected scale factor feeds PHASE 1 retraining (routed corridor)
    ax.plot([146.5, 146.5], [94.2, 88.3], color=GOLD, lw=2.2, solid_capstyle="round", zorder=2)
    ax.plot([146.5, 27], [88.3, 88.3], color=GOLD, lw=2.2, solid_capstyle="round", zorder=2)
    arrow(ax, (27, 88.3), (27, 83.9), color=GOLD, lw=2.2, ms=16)
    ax.text(
        86,
        90.6,
        "selected scale factor \u2192 retrain surrogates (--design-summary)",
        ha="center",
        va="center",
        fontsize=8.8,
        style="italic",
        color=GOLD,
    )

    # ------------------------------------------------------------------
    # PHASE 1 : surrogate training
    # ------------------------------------------------------------------
    header(ax, 27, 82.0, 48, "PHASE 1 \u00b7 SURROGATE TRAINING  (offline)", HDR1)
    subtitle(ax, 27, 77.6, "python -m ...run_simulation --train-surrogates")

    box(ax, 27, 73.0, 45, 5.2, "train_surrogates.py :: train_surrogates()", ENTRY, ENTRY_B,
        fontcolor="white", bold=True, fontsize=9.2)
    box(ax, 13, 62.3, 22, 5.2, "run_wec_wave.py\ngenerate_wave_data()", PROC, PROC_B, fontsize=7.9)
    box(ax, 41, 62.3, 22, 5.2, "run_watertap_ro.py\ngenerate_ro_data()", PROC, PROC_B, fontsize=7.9)
    box(ax, 13, 51.3, 22, 6.6, "WecOptTool +\nCapytaine (BEM)\nWaveBot geometry", PHYS, PHYS_B, fontsize=7.9)
    box(ax, 41, 51.3, 22, 6.6, "WaterTAP RO 0D\n_ro_watertap()\nfeed 17 kg/s, P\u221dpower", PHYS, PHYS_B, fontsize=7.9)
    box(ax, 13, 41.0, 22, 4.6, "wave_data.pkl", DATA, DATA_B, fontsize=8.6)
    box(ax, 41, 41.0, 22, 4.6, "ro_data.pkl", DATA, DATA_B, fontsize=8.6)
    box(ax, 13, 30.3, 22, 5.6, "_train_wave_surrogate()\nPySMO RBF", PROC, PROC_B, fontsize=7.9)
    box(ax, 41, 30.3, 22, 5.6, "_train_ro_surrogate()\nPySMO RBF", PROC, PROC_B, fontsize=7.9)
    box(ax, 13, 19.8, 22, 4.8, "wave_surrogate.json", SURR, SURR_B, fontsize=8.4)
    box(ax, 41, 19.8, 22, 4.8, "ro_surrogate.json", SURR, SURR_B, fontsize=8.4)

    arrow(ax, (27, 70.0), (14, 65.0), rad=0.05)
    arrow(ax, (27, 70.0), (40, 65.0), rad=-0.05)
    for x in (13, 41):
        arrow(ax, (x, 59.6), (x, 54.8))
        arrow(ax, (x, 47.9), (x, 43.5))
        arrow(ax, (x, 38.6), (x, 33.3))
        arrow(ax, (x, 27.4), (x, 22.4))

    # ------------------------------------------------------------------
    # PHASE 2 : simulation & optimization
    # ------------------------------------------------------------------
    header(ax, 82, 82.0, 52, "PHASE 2 \u00b7 SIMULATION & OPTIMIZATION", HDR2)
    subtitle(ax, 82, 77.6, "python -m ...run_simulation --wec-backend wave-surrogate --ro-backend ro-surrogate")

    box(ax, 68.5, 73.0, 21, 5.2, "data/sea_states.csv", DATA, DATA_B, fontsize=9)
    box(ax, 96, 73.0, 21, 5.2, "run_simulation.py\n:: run()", ENTRY, ENTRY_B,
        fontcolor="white", bold=True, fontsize=9)
    box(ax, 82, 62.8, 50, 5.6, "wec_runtime.py :: generate_power_traces()\neval_wave() \u2192 24 h power series / sea state", PROC, PROC_B, fontsize=9)
    box(ax, 82, 52.0, 50, 5.6, "coupler.py :: optimize_design_and_control()\nexhaustive grid search / brute-force\nenumeration \u2192 min LCOW (OptimizationConfig)", PROC, PROC_B, fontsize=8.4)
    box(ax, 82, 40.8, 50, 7.4, "ro_model.py :: simulate_ro_scenario()\np_avail=p_wec\u00b7conv_eff \u2192 pump cmd \u2192\neval_ro() \u2192 permeate", PROC, PROC_B, fontsize=9)
    box(ax, 82, 30.0, 50, 5.6, "coupler._weighted_kpis()\nLCOW \u00b7 SEC \u00b7 uptime \u00b7 CV (EconomicConfig)", PROC, PROC_B, fontsize=9)
    box(ax, 82, 19.8, 50, 5.6, "config.py \u2014\nCoupling / RO / Economic / Optimization", CFG, CFG_B, fontsize=9)
    box(ax, 82, 9.8, 50, 5.2, "results/*.csv \u00b7 best_design_summary.json", OUT, OUT_B, fontsize=9.2)

    arrow(ax, (80.45, 73.0), (84.55, 73.0))
    arrow(ax, (96, 70.2), (82, 65.7), rad=-0.35)
    arrow(ax, (82, 59.9), (82, 55.0))
    arrow(ax, (82, 49.1), (82, 44.7))
    arrow(ax, (82, 37.0), (82, 33.0))
    arrow(ax, (82, 27.1), (82, 22.8), color="#9AA1AA")
    arrow(ax, (82, 16.9), (82, 12.6))

    # ------------------------------------------------------------------
    # PHASE 3 : sea-state plots
    # ------------------------------------------------------------------
    header(ax, 136, 82.0, 52, "PHASE 3 \u00b7 SEA-STATE PLOTS", HDR3)
    subtitle(ax, 136, 77.6, "python -m ...run_sea_state_plots")

    box(ax, 136, 73.0, 50, 5.2, "data/climates/sea_state_*.csv", DATA, DATA_B, fontsize=9.5)
    box(ax, 136, 62.0, 50, 7.0, "run_sea_state_plots.py\ndiscovers sea_state_*.csv,\nrebuilds history", ENTRY, ENTRY_B,
        fontcolor="white", bold=True, fontsize=9.5)
    box(ax, 136, 48.5, 50, 8.8, "plot_sea_states.py :: evaluate_state()\neval_wave \u2192 pump power \u2192\neval_ro \u2192 water\nbuild_response_grid() + plot", PROC, PROC_B, fontsize=9)
    box(ax, 136, 34.0, 50, 9.2,
        "results/\nsea_state_response.png\nsea_state_sets_reference.png\nsea_state_spectra.png\nsea_state_history.csv",
        OUT, OUT_B, fontsize=9)

    arrow(ax, (136, 70.3), (136, 65.7))
    arrow(ax, (136, 58.4), (136, 53.1))
    arrow(ax, (136, 44.0), (136, 38.8))

    # ------------------------------------------------------------------
    # Cross-phase surrogate-reuse arrows (red dashed)
    # ------------------------------------------------------------------
    arrow(ax, (24, 22.4), (56, 62.5), color=RED, style=DASH, lw=1.6, rad=0.16)
    arrow(ax, (50, 22.4), (56, 41.5), color=RED, style=DASH, lw=1.6, rad=0.18)
    arrow(ax, (107, 51.5), (111, 49.5), color=RED, style=DASH, lw=1.6, rad=0.0)
    ax.text(105, 54.5, "surrogates\nreused", ha="center", va="center",
            fontsize=7.6, style="italic", color=RED)

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------
    lx, ly = 6, 11.5
    ax.text(lx, ly + 3.0, "Legend", fontsize=11, fontweight="bold")
    items = [
        ("Entry / orchestrator", ENTRY, ENTRY_B),
        ("Processing step", PROC, PROC_B),
        ("Physics truth model", PHYS, PHYS_B),
        ("Dataset / input", DATA, DATA_B),
        ("Surrogate artifact", SURR, SURR_B),
        ("Output", OUT, OUT_B),
        ("Configuration", CFG, CFG_B),
    ]
    for i, (label, fill, border) in enumerate(items):
        yy = ly - i * 3.1
        sw = FancyBboxPatch((lx, yy - 1.1), 4.2, 2.2, boxstyle="round,rounding_size=0.5,pad=0",
                            linewidth=1.2, edgecolor=border, facecolor=fill)
        ax.add_patch(sw)
        ax.text(lx + 5.5, yy, label, fontsize=9, va="center")

    y_reuse = ly - len(items) * 3.1
    ax.plot([lx, lx + 4.2], [y_reuse, y_reuse], color=RED, linestyle=DASH, lw=1.8)
    ax.text(lx + 5.5, y_reuse, "surrogate reuse", fontsize=9, va="center")

    out = Path("results/modeling_flowchart.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved flowchart to {out}")


if __name__ == "__main__":
    main()
