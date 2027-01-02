"""Headless interface for agents and scripts: describe, load / save, check, run, selftest, Results, export_layout /
import_layout (fab files), check_layout (their design rules), read_process_stack / write_process_stack,
layout_cell_model / simulate_cell (the S matrix of a KLayout / gdsfactory cell), layout_lines_model (the line parameters
of its interconnect), load_circuit / save_circuit / check_circuit / run_circuit / run_circuit_variation /
tune_circuit_heaters (a photonic circuit file: spectrum or data link, sweeps, corners and random chips, heater powers)
and write_circuit_page (its page), fit_surrogate / save_surrogate / load_surrogate, optimize_parameters,
optimize_function and SurrogateSearch (a fast approximate model of a parameter study; the best parameters of a model, or
of any Python function, in few runs; the proposals of that search alone), find_peak and find_function_peak (a resonance
line or optimum over one parameter: position, height, linewidth, Q), DesignLoop (solves, objectives per frequency
channel and their gradients of a 2D density design for an optimiser of your own).
run and live Results use the GPU on the calling thread: never mix them with a GUI BackendWorker in one process.
This facade re-exports the public names of the submodules (app, common, check_report, run_pipeline, results, pages,
photonic_circuits, circuit_page, surrogates, peaks, selftest_runner); code patching one of their internals patches the
submodule that looks it up."""
from ..model.describe import describe
from ..model.study import (BuildFailed, Built, LogEvent, Progress, StudyFailed, StudyFinished, StudyStarted, SweepStep,
                           SweepValueDone)
from .app import app_page, run_app
from .check_report import check, profile_machine
from .design_loop import DesignLoop
from .common import (API_REFERENCE_PATH, export_layout, import_layout, load, read_process_stack, save, scene_figure,
                     write_process_stack)
from .layout_check import check_layout
from .layout_cells import layout_cell_model, layout_lines_model, simulate_cell
from .circuit_page import save_circuit_figures, write_circuit_page
from .photonic_circuits import (check_circuit, load_circuit, photonic_component_catalogue, run_circuit,
                                run_circuit_variation, save_circuit, save_circuit_result, tune_circuit_heaters)
from .peaks import PeakError, find_function_peak, find_peak
from .results import Results
from .run_pipeline import ProgressPrinter, RunError, RunMemoryError, export_session_html, run, save_session_run
from .selftest_runner import (BUILTIN_SELFTESTS, EXAMPLES_DIR, SELFTEST_REPORT_FILES,  # noqa: F401 (public, not in __all__)
                              selftest, selftest_examples)
from .surrogates import (SurrogateSearch, fit_surrogate, load_surrogate, optimize_function, optimize_parameters,
                         save_surrogate)

__all__ = ['API_REFERENCE_PATH', 'BUILTIN_SELFTESTS', 'describe', 'load', 'save', 'check', 'run',
           'save_session_run', 'export_session_html', 'scene_figure', 'export_layout', 'import_layout', 'read_process_stack',
           'write_process_stack', 'check_layout', 'layout_cell_model', 'layout_lines_model', 'simulate_cell',
           'load_circuit', 'save_circuit', 'check_circuit', 'run_circuit', 'run_circuit_variation',
           'tune_circuit_heaters', 'save_circuit_result', 'write_circuit_page', 'save_circuit_figures',
           'photonic_component_catalogue',
           'fit_surrogate', 'save_surrogate', 'load_surrogate', 'optimize_parameters', 'optimize_function',
           'SurrogateSearch', 'find_peak', 'find_function_peak', 'PeakError', 'DesignLoop',
           'selftest', 'selftest_examples', 'profile_machine', 'Results', 'RunError', 'RunMemoryError',
           'ProgressPrinter', 'run_app', 'app_page',
           # run() progress events (open_sol.model.study dataclasses)
           'LogEvent', 'SweepStep', 'SweepValueDone', 'Built', 'BuildFailed', 'StudyStarted', 'Progress',
           'StudyFinished', 'StudyFailed']
