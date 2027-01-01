"""Examples menu catalog of the Qt GUI: a re-export of app_state.examples (shared with the browser GUI; new code goes
there). MainWindow._populate_examples_menu builds the Qt menu from it."""
from ..app_state.examples import (AXISYMMETRIC_LABEL, EXAMPLE_SPACES, EXAMPLES_DIR, MULTIPHYSICS_FOLDER,
                                  MULTIPHYSICS_LABEL, SPHERICAL_LABEL, START_LABEL, START_TOOLTIP, ExampleCatalog,
                                  ExampleModel)

__all__ = ['AXISYMMETRIC_LABEL', 'EXAMPLE_SPACES', 'EXAMPLES_DIR', 'MULTIPHYSICS_FOLDER', 'MULTIPHYSICS_LABEL',
           'SPHERICAL_LABEL', 'START_LABEL', 'START_TOOLTIP', 'ExampleCatalog', 'ExampleModel']
