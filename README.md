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
