#################################################################################
# WaterTAP-WEC-RO Copyright (c) 2024
# National Renewable Energy Laboratory
#
# This module contains the base class for all WEC-RO surrogate unit models,
# adapted from the REFLO solar_energy_base.py pattern.
#################################################################################

"""
Base class for WEC-RO surrogate models.
Provides common functionality for loading/training IDAES PySMO surrogates
and adding input/output Pyomo variables.
"""

import os
import sys
from io import StringIO

import numpy as np
import pandas as pd

from pyomo.common.config import ConfigBlock, ConfigValue, In
from pyomo.environ import (
    Param,
    Var,
    Suffix,
    NonNegativeReals,
    value,
    units as pyunits,
)

import idaes.logger as idaeslog
from idaes.core import UnitModelBlockData, declare_process_block_class
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.surrogate.metrics import compute_fit_metrics
from idaes.core.surrogate.surrogate_block import SurrogateBlock
from idaes.core.surrogate.pysmo_surrogate import (
    PysmoRBFTrainer,
    PysmoPolyTrainer,
    PysmoSurrogate,
)
from idaes.core.surrogate.sampling.data_utils import split_training_validation
from idaes.core.util.misc import StrEnum

from watertap.core.solvers import get_solver

__author__ = "WaterTAP-WEC-RO Contributors"


class SurrogateModelType(StrEnum):
    rbf = "rbf"
    polynomial = "polynomial"


@declare_process_block_class("WecRoSurrogateBase")
class WecRoSurrogateBaseData(UnitModelBlockData):
    """
    Base surrogate model class for WEC-RO unit models.

    Provides:
    - Shared ConfigBlock for dataset/surrogate file paths, input/output variable
      definitions, training fraction, and RBF/polynomial options.
    - Common build() logic that loads dataset, creates Pyomo Var objects for
      surrogate inputs and outputs, and either loads an existing surrogate or
      trains a new one.
    - load_surrogate(), create_rbf_surrogate(), create_polynomial_surrogate()
    - compute_fit_metrics()
    """

    CONFIG = ConfigBlock()

    CONFIG.declare(
        "dynamic",
        ConfigValue(
            domain=In([False]),
            default=False,
            description="Dynamic model flag - must be False",
            doc="WEC-RO surrogate models are steady-state only.",
        ),
    )
    CONFIG.declare(
        "has_holdup",
        ConfigValue(
            default=False,
            domain=In([False]),
            description="Holdup construction flag - must be False",
            doc="WEC-RO surrogate models do not include holdup.",
        ),
    )
    CONFIG.declare(
        "surrogate_model_type",
        ConfigValue(
            default=SurrogateModelType.rbf,
            domain=In(SurrogateModelType),
            description="Surrogate model type: 'rbf' or 'polynomial'",
        ),
    )
    CONFIG.declare(
        "surrogate_model_file",
        ConfigValue(
            default=None,
            domain=str,
            description="Path to an existing surrogate .json file. "
            "If provided, training is skipped.",
        ),
    )
    CONFIG.declare(
        "surrogate_filename_save",
        ConfigValue(
            default=None,
            domain=str,
            description="Filename to save the trained surrogate .json. "
            "Defaults to dataset filename with .json extension.",
        ),
    )
    CONFIG.declare(
        "dataset_filename",
        ConfigValue(
            default=None,
            domain=str,
            description="Path to training dataset file (.pkl or .csv).",
        ),
    )
    CONFIG.declare(
        "input_variables",
        ConfigValue(
            default=None,
            domain=dict,
            description="Dict with 'labels', 'units', and optional 'bounds' "
            "for surrogate input variables.",
        ),
    )
    CONFIG.declare(
        "output_variables",
        ConfigValue(
            default=None,
            domain=dict,
            description="Dict with 'labels' and 'units' for surrogate output variables.",
        ),
    )
    CONFIG.declare(
        "scale_training_data",
        ConfigValue(
            default=False,
            domain=bool,
            description="Scale output columns by their maximum before training.",
        ),
    )
    CONFIG.declare(
        "training_fraction",
        ConfigValue(
            default=0.8,
            domain=float,
            description="Fraction of dataset to use for training (rest for validation).",
        ),
    )
    CONFIG.declare(
        "rbf_basis_function",
        ConfigValue(
            default="gaussian",
            description="Basis function for PysmoRBFTrainer.",
        ),
    )
    CONFIG.declare(
        "rbf_solution_method",
        ConfigValue(
            default="algebraic",
            description="Solution method for PysmoRBFTrainer.",
        ),
    )
    CONFIG.declare(
        "rbf_regularization",
        ConfigValue(
            default=True,
            domain=bool,
            description="Use regularization in PysmoRBFTrainer.",
        ),
    )
    CONFIG.declare(
        "maximum_polynomial_order",
        ConfigValue(
            default=2,
            domain=int,
            description="Maximum polynomial order for PysmoPolyTrainer.",
        ),
    )

    def build(self):
        super().build()
        self.log = idaeslog.getLogger(self.name)
        self.scaling_factor = Suffix(direction=Suffix.EXPORT)

        if (
            self.config.dataset_filename is None
            and self.config.surrogate_model_file is None
        ):
            raise ConfigurationError(
                "Either 'dataset_filename' or 'surrogate_model_file' must be provided."
            )

        for key in ["labels", "units"]:
            if key not in self.config.input_variables:
                raise ConfigurationError(
                    f"'input_variables' config dict must contain '{key}'."
                )
            if key not in self.config.output_variables:
                raise ConfigurationError(
                    f"'output_variables' config dict must contain '{key}'."
                )

        self.input_labels = self.config.input_variables["labels"]
        self.input_units = self.config.input_variables["units"]
        self.output_labels = self.config.output_variables["labels"]
        self.output_units = self.config.output_variables["units"]

        self.input_bounds = self.config.input_variables.get("bounds", {})
        self.output_bounds = self.config.output_variables.get(
            "bounds", {ol: (0, None) for ol in self.output_labels}
        )

        self.get_surrogate_data()
        self.add_surrogate_variables()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def get_surrogate_data(self, return_data=False):
        if self.config.dataset_filename is None:
            return

        fn = self.config.dataset_filename
        if fn.endswith(".pkl"):
            self.data = pd.read_pickle(fn)
        elif fn.endswith(".csv"):
            self.data = pd.read_csv(fn)
        else:
            raise ConfigurationError(
                "dataset_filename must end in .pkl or .csv"
            )

        # Default bounds from dataset min/max if not user-provided
        if not self.input_bounds:
            for label in self.input_labels:
                self.input_bounds[label] = (
                    float(self.data[label].min()),
                    float(self.data[label].max()),
                )
        else:
            for label, (lo, hi) in self.input_bounds.items():
                self.data = self.data[
                    (self.data[label] >= lo) & (self.data[label] <= hi)
                ].copy()

        self.data_training, self.data_validation = split_training_validation(
            self.data, self.config.training_fraction, seed=len(self.data)
        )

        if return_data:
            return self.data_training, self.data_validation

    # ------------------------------------------------------------------
    # Variable construction
    # ------------------------------------------------------------------

    def add_surrogate_variables(self):
        self.surrogate_inputs = []
        for name, bounds in self.input_bounds.items():
            units = self.input_units[name]
            v = Var(
                initialize=float(np.mean(bounds)),
                bounds=bounds,
                units=getattr(pyunits, units),
                doc=f"Surrogate input: {name.replace('_', ' ')}",
            )
            self.surrogate_inputs.append(v)
            self.add_component(name, v)

        self.surrogate_outputs = []
        for name, bounds in self.output_bounds.items():
            units = self.output_units[name]
            v = Var(
                initialize=1.0,
                bounds=bounds,
                units=getattr(pyunits, units),
                doc=f"Surrogate output: {name.replace('_', ' ')}",
            )
            self.surrogate_outputs.append(v)
            self.add_component(name, v)

    # ------------------------------------------------------------------
    # Surrogate loading / training
    # ------------------------------------------------------------------

    def load_surrogate(self):
        self.log.info("Loading surrogate.")
        fn = self.config.surrogate_model_file

        if fn is None:
            raise ConfigurationError("No surrogate_model_file provided.")
        if not os.path.exists(fn):
            raise ConfigurationError(
                f"Surrogate model file '{fn}' does not exist."
            )

        stream = StringIO()
        oldstdout = sys.stdout
        sys.stdout = stream

        self.surrogate_blk = SurrogateBlock(concrete=True)
        self.surrogate = PysmoSurrogate.load_from_file(fn)
        self.surrogate_blk.build_model(
            self.surrogate,
            input_vars=self.surrogate_inputs,
            output_vars=self.surrogate_outputs,
        )
        sys.stdout = oldstdout
        self.log.info(
            f"Surrogate loaded from {os.path.basename(fn)}."
        )

    def create_rbf_surrogate(self):
        stream = StringIO()
        oldstdout = sys.stdout
        sys.stdout = stream

        self.trainer = PysmoRBFTrainer(
            input_labels=self.input_labels,
            output_labels=self.output_labels,
            training_dataframe=self.data_training,
        )
        self.trainer.config.basis_function = self.config.rbf_basis_function
        self.trainer.config.solution_method = self.config.rbf_solution_method
        self.trainer.config.regularization = self.config.rbf_regularization

        self.log.info(
            f"Training RBF surrogate with {self.config.rbf_basis_function} "
            f"basis function and {self.config.rbf_solution_method} solution method."
        )
        self.trained_rbf = self.trainer.train_surrogate()
        self.log.info("Training complete.")

        try:
            os.remove("solution.pickle")
        except FileNotFoundError:
            pass

        self.surrogate = PysmoSurrogate(
            self.trained_rbf,
            self.input_labels,
            self.output_labels,
            self.input_bounds,
        )
        save_path = self._resolve_save_path()
        self.surrogate.save_to_file(save_path, overwrite=True)

        sys.stdout = oldstdout

        self.surrogate_blk = SurrogateBlock(concrete=True)
        self.surrogate_blk.build_model(
            self.surrogate,
            input_vars=self.surrogate_inputs,
            output_vars=self.surrogate_outputs,
        )

    def create_polynomial_surrogate(self):
        stream = StringIO()
        oldstdout = sys.stdout
        sys.stdout = stream

        self.trainer = PysmoPolyTrainer(
            input_labels=self.input_labels,
            output_labels=self.output_labels,
            training_dataframe=self.data_training,
        )
        self.trainer.config.maximum_polynomial_order = (
            self.config.maximum_polynomial_order
        )

        self.log.info(
            f"Training polynomial surrogate with maximum order "
            f"{self.config.maximum_polynomial_order}."
        )
        self.trained_poly = self.trainer.train_surrogate()
        self.log.info("Training complete.")

        try:
            os.remove("solution.pickle")
        except FileNotFoundError:
            pass

        self.surrogate = PysmoSurrogate(
            self.trained_poly,
            self.input_labels,
            self.output_labels,
            self.input_bounds,
        )
        save_path = self._resolve_save_path()
        self.surrogate.save_to_file(save_path, overwrite=True)

        sys.stdout = oldstdout

        self.surrogate_blk = SurrogateBlock(concrete=True)
        self.surrogate_blk.build_model(
            self.surrogate,
            input_vars=self.surrogate_inputs,
            output_vars=self.surrogate_outputs,
        )

    def _resolve_save_path(self) -> str:
        if self.config.surrogate_filename_save is not None:
            return self.config.surrogate_filename_save.replace(".json", "") + ".json"
        base = (
            self.config.dataset_filename.replace(".pkl", "").replace(".csv", "")
        )
        return base + ".json"

    # ------------------------------------------------------------------
    # Fit metrics
    # ------------------------------------------------------------------

    def compute_fit_metrics(self):
        self.fit_metrics = compute_fit_metrics(self.surrogate, self.data)
        return self.fit_metrics

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self, outlvl=idaeslog.NOTSET, solver=None, optarg=None):
        """Initialize the surrogate block by evaluating at current input values."""
        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")

        if solver is None:
            opt = get_solver(optarg)
        else:
            opt = solver

        if self.config.surrogate_model_type == SurrogateModelType.rbf:
            init_data = pd.DataFrame(
                {label: [value(self.find_component(label))]
                 for label in self.input_labels}
            )
            self.surrogate.evaluate_surrogate(init_data)
            init_log.info_high("Initialization Step 1: Surrogate evaluated at inputs.")

        res = opt.solve(self)
        init_log.info_high(
            f"Initialization Step 2: {idaeslog.condition(res)}"
        )
        from pyomo.environ import check_optimal_termination
        if not check_optimal_termination(res):
            raise InitializationError(
                f"Unit model {self.name} failed to initialize."
            )
        init_log.info(f"Initialization complete: {idaeslog.condition(res)}")
