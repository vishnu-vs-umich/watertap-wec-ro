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

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.run_simulation --quick-test
```

Train surrogate artifacts and run with surrogate backends:

```powershell
conda activate watertap-wec-ro
python -m watertap_contrib.wec_ro.simulation.run_simulation `
  --reset-surrogates --train-surrogates `
  --wec-backend wave-surrogate --ro-backend ro-surrogate --quick-test
```

Standalone surrogate training command:

```powershell
python -m watertap_contrib.wec_ro.simulation.train_surrogates --reset-surrogates
```

## Run tests

```powershell
conda activate watertap-wec-ro
pytest
```
