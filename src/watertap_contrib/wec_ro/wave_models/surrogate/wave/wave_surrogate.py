#################################################################################
# WaterTAP-WEC-RO Copyright (c) 2024
# National Renewable Energy Laboratory
#################################################################################

"""
WaveSurrogate – IDAES surrogate unit model for WEC power output.

Maps wave climate inputs (hs_m, tp_s) to pump-shaft power outputs
(p_pump_mean_kw, capacity_factor) via a trained RBF or polynomial surrogate
embedded as algebraic constraints in a Pyomo/IDAES flowsheet.

Analogous to ``PVSurrogate`` in watertap-reflo.
"""

from pyomo.environ import (
    Constraint,
    value,
    check_optimal_termination,
    units as pyunits,
)

from idaes.core import declare_process_block_class
import idaes.core.util.scaling as iscale
from idaes.core.util.exceptions import ConfigurationError, InitializationError
import idaes.logger as idaeslog

import pandas as pd

from watertap.core.solvers import get_solver
from watertap_contrib.wec_ro.core import WecRoSurrogateBaseData, SurrogateModelType

__author__ = "WaterTAP-WEC-RO Contributors"


@declare_process_block_class("WaveSurrogate")
class WaveSurrogateData(WecRoSurrogateBaseData):
    """
    WEC wave-power surrogate model.

    Input variable (1 DOF per sea-state dimension):
        hs_m  [m]   – significant wave height
        tp_s  [s]   – peak wave period

    Output variables:
        p_pump_mean_kw  [kW]           – mean pump-shaft power delivered to RO
        capacity_factor [dimensionless] – p_pump_mean_kw / rated capacity

    Usage
    -----
    Load from a pre-trained surrogate::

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
            "surrogate_model_file": "wave_surrogate.json",
        }

        m = ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.wave = WaveSurrogate(**wave_cfg)

        m.fs.wave.hs_m.fix(2.0)
        m.fs.wave.tp_s.fix(8.0)
        m.fs.wave.initialize()
        solver.solve(m)
    """

    CONFIG = WecRoSurrogateBaseData.CONFIG()

    def build(self):
        super().build()
        self._tech_type = "Wave"

        if self.config.surrogate_model_file is not None:
            self.load_surrogate()
        elif self.config.surrogate_model_type == SurrogateModelType.rbf:
            self.create_rbf_surrogate()
        elif self.config.surrogate_model_type == SurrogateModelType.polynomial:
            self.create_polynomial_surrogate()
        else:
            raise ConfigurationError(
                "WaveSurrogate requires either an existing surrogate_model_file "
                "or a valid surrogate_model_type ('rbf' or 'polynomial')."
            )

    def calculate_scaling_factors(self):
        if iscale.get_scaling_factor(self.hs_m) is None:
            iscale.set_scaling_factor(self.hs_m, 1.0)
        if iscale.get_scaling_factor(self.tp_s) is None:
            iscale.set_scaling_factor(self.tp_s, 0.1)
        if iscale.get_scaling_factor(self.p_pump_mean_kw) is None:
            iscale.set_scaling_factor(self.p_pump_mean_kw, 1e-2)
        if iscale.get_scaling_factor(self.capacity_factor) is None:
            iscale.set_scaling_factor(self.capacity_factor, 1.0)

    def initialize(self, outlvl=idaeslog.NOTSET, solver=None, optarg=None):
        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")

        if solver is None:
            opt = get_solver(optarg)
        else:
            opt = solver

        if self.config.surrogate_model_type == SurrogateModelType.rbf:
            init_data = pd.DataFrame(
                {
                    "hs_m": [value(self.hs_m)],
                    "tp_s": [value(self.tp_s)],
                }
            )
            self.surrogate.evaluate_surrogate(init_data)
            init_log.info_high(
                f"Initialization Step 1: Surrogate evaluated at "
                f"Hs={value(self.hs_m):.2f} m, Tp={value(self.tp_s):.2f} s."
            )

        res = opt.solve(self)
        init_log.info_high(f"Initialization Step 2: {idaeslog.condition(res)}")

        if not check_optimal_termination(res):
            raise InitializationError(
                f"WaveSurrogate {self.name} failed to initialize."
            )
        init_log.info(f"Initialization complete: {idaeslog.condition(res)}")

    @property
    def default_costing_method(self):
        return None
