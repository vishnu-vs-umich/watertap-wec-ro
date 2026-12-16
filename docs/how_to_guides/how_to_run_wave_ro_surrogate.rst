How to Create and Run a Wave-RO Surrogate Model
=================================================

This guide provides step-by-step instructions on how to create and run the
coupled WEC-RO surrogate model workflow.

Step 1: Generate wave surrogate training data
---------------------------------------------

.. code-block:: python

    import numpy as np
    from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import (
        generate_wave_data,
    )

    wave_data = generate_wave_data(
        hs_values=np.linspace(0.5, 4.0, 10),
        tp_values=np.linspace(5.0, 12.0, 10),
        backend="synthetic",           # use "wecopttool" for physics-based
        dataset_filename="wave_surrogate_data.pkl",
    )

Step 2: Train the wave surrogate
---------------------------------

.. code-block:: python

    from pyomo.environ import ConcreteModel
    from idaes.core import FlowsheetBlock
    from watertap_contrib.wec_ro.wave_models.surrogate.wave.wave_surrogate import (
        WaveSurrogate,
    )

    wave_cfg = {
        "input_variables": {
            "labels": ["hs_m", "tp_s"],
            "units": {"hs_m": "m", "tp_s": "s"},
        },
        "output_variables": {
            "labels": ["p_pump_mean_kw", "capacity_factor"],
            "units": {
                "p_pump_mean_kw": "kW",
                "capacity_factor": "dimensionless",
            },
        },
        "scale_training_data": False,
        "dataset_filename": "wave_surrogate_data.pkl",
    }

    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.wave = WaveSurrogate(**wave_cfg)

    fit_metrics = m.fs.wave.compute_fit_metrics()

Step 3: Generate RO surrogate training data
--------------------------------------------

.. code-block:: python

    from watertap_contrib.wec_ro.ro_models.surrogate.ro.run_watertap_ro import (
        generate_ro_data,
    )

    ro_data = generate_ro_data(
        p_pump_values=np.linspace(20, 300, 30),
        membrane_area_values=np.array([400, 700, 1000]),
        backend="watertap",            # use "analytical" for fast testing
        dataset_filename="ro_surrogate_data.pkl",
    )

Step 4: Train the RO surrogate
--------------------------------

.. code-block:: python

    from watertap_contrib.wec_ro.ro_models.surrogate.ro.ro_surrogate import ROSurrogate

    ro_cfg = {
        "input_variables": {
            "labels": ["p_pump_kw", "membrane_area_m2"],
            "units": {"p_pump_kw": "kW", "membrane_area_m2": "m**2"},
        },
        "output_variables": {
            "labels": [
                "permeate_m3_h", "specific_energy_kwh_m3",
                "pressure_bar", "recovery",
            ],
            "units": {
                "permeate_m3_h": "m**3/hr",
                "specific_energy_kwh_m3": "kWh/m**3",
                "pressure_bar": "bar",
                "recovery": "dimensionless",
            },
        },
        "scale_training_data": False,
        "dataset_filename": "ro_surrogate_data.pkl",
    }

    m.fs.ro = ROSurrogate(**ro_cfg)
    fit_metrics_ro = m.fs.ro.compute_fit_metrics()

Step 5: Run the integrated pipeline
-------------------------------------

.. code-block:: python

    from watertap_contrib.wec_ro.integration.run_wave_ro_case import run_wave_ro_case

    results = run_wave_ro_case(hs_m=2.0, tp_s=8.0, membrane_area_m2=700.0)
    print(f"Permeate: {results['permeate_m3_h']:.2f} m3/hr")
    print(f"SEC: {results['specific_energy_kwh_m3']:.3f} kWh/m3")
    print(f"Annual water: {results['annual_water_m3']:,.0f} m3/year")

Checked surrogate in the runtime
--------------------------------

The simulation's ``ro-surrogate`` backend uses
``data/surrogates/ro_checked_700m2.json`` at exactly 700 m² and
20--160 kW, inclusive. The coupled pump and fixed-valve curve passed
70 independent WaterTAP holdouts, with a water-equivalent permeate-flow
mean absolute error of 0.000825 m³/h. This checks agreement with WaterTAP
for the assumed setup, not with field data.

Outside that envelope or in a custom artifact directory without the
checked file, the runtime keeps the legacy RBF. The
``ro_surrogate_source`` timeseries column distinguishes
``watertap_coupled_700m2``, ``legacy_unvalidated``, and ``pump_off``.
Custom directories with the prior fixed-feed checked artifact retain
its original bounds and report ``watertap_checked_700m2``.
Totals that include legacy fallback are not fully validated, and the
two models can disagree at the boundaries.
