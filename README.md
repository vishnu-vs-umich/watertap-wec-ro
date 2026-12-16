# WaterTAP-WEC-RO
## Wave Energy + WaterTAP RO Surrogate Workflow

WaterTAP-WEC-RO is a REFLO-style surrogate workflow for coupled
wave energy converter (WEC) and reverse osmosis (RO) desalination systems.

### Workflow (flowchart)

```
[Sea states: Hs, Tp]
        |
        v
[WecOptTool truth simulations]
  (one sea state at a time)
        |
        v
[Wave dataset .pkl]
  columns: hs_m, tp_s, p_pump_mean_kw, capacity_factor
        |
        v
[Train WaveSurrogate (RBF)]  ->  wave_surrogate.json
        |
        v
[Scenario run]
  (Hs, Tp) -> WaveSurrogate -> p_pump_kw
                                   |
                                   v
                       [WaterTAP RO truth runs]
                         (one p_pump_kw at a time)
                                   |
                                   v
                       [RO dataset .pkl]
                         columns: p_pump_kw, membrane_area_m2,
                                  permeate_m3_h, specific_energy_kwh_m3,
                                  pressure_bar, recovery
                                   |
                                   v
                       [Train ROSurrogate (RBF)]  ->  ro_surrogate.json
                                   |
                                   v
                   [Integrated pipeline]
                   Hs,Tp -> WaveSurrogate
                         -> p_pump_kw
                         -> ROSurrogate
                         -> water, SEC, recovery, LCOW
```

## Installation

```powershell
conda create --yes --name watertap-wec-ro python=3.10
conda activate watertap-wec-ro
pip install -r requirements-dev.txt
```

For WecOptTool backend support:

```powershell
pip install -e ".[wec]"
```

## Run integrated example

```powershell
conda activate watertap-wec-ro
python .\src\watertap_contrib\wec_ro\integration\run_wave_ro_case.py
```

## Run scenario optimizer (wec-ro-desal style runtime)

The scenario optimizer runs the full coupled WEC->RO workflow: it builds WEC
power traces from a set of sea states, then grid-searches pump size, membrane
area, storage size, and minimum load fraction to minimize LCOW.

Quick run (fast, low-fidelity sanity check):

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.run_simulation --quick-test
```

Full run (reporting-quality; several minutes):

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.run_simulation `
  --wec-backend wave-surrogate --ro-backend ro-surrogate
```

`--quick-test` reduces the workload for fast iteration. Compared to a full run
it shortens the horizon (2 h vs 24 h), coarsens the timestep (600 s vs 300 s),
and searches a smaller design grid (16 vs 500 candidates). Because of this the
selected design and reported KPIs (LCOW, uptime, water variability, annual
water) can differ between quick and full runs; use the full run for numbers you
intend to report.

### Custom sea states (CSV input)

By default the optimizer uses a built-in set of sea states. To supply your own,
create a CSV with the required columns `hs_m` and `tp_s` and an optional
`weight` column (weights default to 1.0 each when omitted):

```csv
hs_m,tp_s,weight
0.5,5.0,0.4
0.75,6.0,0.35
1.0,7.0,0.25
```

Save it anywhere (a `data\` subfolder keeps things tidy), then pass it with
`--sea-states-file`:

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.run_simulation `
  --wec-backend wave-surrogate --ro-backend ro-surrogate `
  --sea-states-file data\sea_states.csv
```

Notes:

- The path is resolved relative to your current working directory; an absolute
  path also works.
- When `--sea-states-file` is given, every row in the file is used even with
  `--quick-test` (the default 3-state trim is skipped).
- Low-energy states (Hs 0.5-1.0 m) are power-limited and produce genuinely
  different results; high-energy states (Hs 2.5-3.5 m) may saturate the
  smallest pump and yield results identical to the defaults.

## User-input demand-driven WEC sizing

You can size WaveBot geometry from a community water-demand target by
back-calculating required RO pump power, then searching WaveBot scale factors
against weighted sea-state power from the selected wave backend.

Example (synthetic backend, fast):

```powershell
python -m watertap_contrib.wec_ro.simulation.demand_design_optimization `
  --water-demand 100000 --water-demand-unit gpd `
  --wec-backend synthetic --n-scale-samples 10
```

Example (WecOptTool backend, higher fidelity/slower):

```powershell
python -m watertap_contrib.wec_ro.simulation.demand_design_optimization `
  --water-demand 100000 --water-demand-unit gpd `
  --wec-backend wecopttool --n-scale-samples 10
```

Outputs:

- `results\user_input_design_summary.json`
- `results\user_input_design_summary_scale_sweep.csv`

The summary includes:

- required pump power from user demand
- selected `scale_factor`
- estimated WaveBot dimensions (`r1`, `r2`, `h1`, `h2`)
- whether the searched design meets demand

Use the demand summary directly during surrogate retraining:

```powershell
python -m watertap_contrib.wec_ro.simulation.run_simulation `
  --reset-surrogates --train-surrogates `
  --wec-backend wave-surrogate --ro-backend ro-surrogate `
  --design-summary-for-training results\user_input_design_summary.json `
  --sea-states-file data\sea_states.csv
```

You may also pass `--wec-scale-factor <value>` directly. When both are
provided, `--wec-scale-factor` takes precedence.

## Surrogate artifacts: training and reset

The surrogate backends require trained artifacts at
`data\surrogates\wave_surrogate.json` and `data\surrogates\ro_surrogate.json`
(plus their `.pkl` datasets). The commands below generate, retrain, or delete
them.

Train (or retrain) surrogates as part of a run:

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.run_simulation `
  --reset-surrogates --train-surrogates `
  --wec-backend wave-surrogate --ro-backend ro-surrogate --quick-test
```

- `--reset-surrogates` deletes the existing surrogate JSON/PKL artifacts (and
  clears any in-memory cache) before the run.
- `--train-surrogates` regenerates the datasets and fits fresh wave/RO
  surrogates before the optimizer runs.

Standalone surrogate training (writes the artifacts, no optimization):

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.train_surrogates --reset-surrogates
```

- Run this once to (re)build the artifacts, then reuse them across many
  optimizer runs without retraining.
- Omit `--reset-surrogates` to overwrite the artifacts in place; the training
  run always refreshes the cached surrogates so later evaluations pick up the
  new files.

## Run tests

```powershell
conda activate watertap-wec-ro
pytest
```

## 3D sea-state response surface plot

Generate a 3D response-surface figure (with current sea states as markers):

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.plot_sea_states_3d
```

By default this picks up all `data\climates\sea_state_*.csv` files (e.g., sea_state_1..4) and overlays all sets as markers.
The default 3D viewpoint is the back side with reversed Tp/Hs axes for clearer separation.

Optional custom inputs:

```powershell
python -m watertap_contrib.wec_ro.simulation.plot_sea_states_3d `
  --sea-states-file data\sea_states.csv `
  --output results\sea_state_response_3d.png `
  --n-hs 100 --n-tp 100
```

Use the original front-side / normal-axis view:

```powershell
python -m watertap_contrib.wec_ro.simulation.plot_sea_states_3d `
  --front-view --normal-axes `
  --output results\sea_state_response_3d_front.png
```

Interactive rotate/pan/roll view:

```powershell
python -m watertap_contrib.wec_ro.simulation.plot_sea_states_3d --interactive
```

Controls:
- Mouse left drag: rotate
- Mouse right drag: pan
- Arrow keys: azimuth/elevation
- `q` / `e`: roll

In `--interactive` mode, the two response surfaces open in separate windows
(WEC power and RO water).
