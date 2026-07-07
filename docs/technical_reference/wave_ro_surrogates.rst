Wave Surrogate
==============

.. code-block:: python

    from watertap_contrib.wec_ro.wave_models.surrogate.wave.wave_surrogate import WaveSurrogate

The WaveSurrogate model maps wave climate inputs to WEC-driven pump power.

Variables
---------

Input:

.. csv-table::
   :header: "Variable", "Name", "Units", "Description"

   "Significant wave height", "``hs_m``", ":math:`\text{m}`", "Hs"
   "Peak wave period", "``tp_s``", ":math:`\text{s}`", "Tp"

Output:

.. csv-table::
   :header: "Variable", "Name", "Units", "Description"

   "Mean pump power", "``p_pump_mean_kw``", ":math:`\text{kW}`", "Mean pump-shaft power"
   "Capacity factor", "``capacity_factor``", ":math:`-`", "p_pump_mean / rated"

RO Surrogate
============

.. code-block:: python

    from watertap_contrib.wec_ro.ro_models.surrogate.ro.ro_surrogate import ROSurrogate

The ROSurrogate model maps pump power and membrane area to RO performance.

Variables
---------

Input:

.. csv-table::
   :header: "Variable", "Name", "Units", "Description"

   "Pump power", "``p_pump_kw``", ":math:`\text{kW}`", "Shaft power to RO feed pump"
   "Membrane area", "``membrane_area_m2``", ":math:`\text{m}^2`", "Total RO membrane area"

Output:

.. csv-table::
   :header: "Variable", "Name", "Units", "Description"

   "Permeate production", "``permeate_m3_h``", ":math:`\text{m}^3/\text{hr}`", "Permeate flow rate"
   "Specific energy", "``specific_energy_kwh_m3``", ":math:`\text{kWh/m}^3`", "SEC"
   "Feed pressure", "``pressure_bar``", ":math:`\text{bar}`", "RO feed pressure"
   "Recovery", "``recovery``", ":math:`-`", "Volume recovery fraction"
