"""Sweep sliders of the model canvas, shared by both GUIs (Qt `gui.canvas_sweep`, browser `web.scene_api`): the swept
parameters and their values (one slider each), the sweep value the canvas shows (a running sweep's, the shown
results', else the sliders' choice), its estimates (document.at_sweep_values) and the texts of the slider labels and
the size / memory status line. View only: validation, Compute, forms and the 3D preview stay the document's."""
from dataclasses import dataclass

from ..core.constants import TETRAHEDRON_MESH
from ..model.expressions import error_message
from ..model.schema import FREE_MESH_KINDS, solver_backend
from ..model.study import sweep_values_of
from .mesh_texts import memory_estimate_text, several_meshes
from .results_field import nearest_index  # noqa: F401 (canvas modules import it from here)

SWEEP_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError)   # a sweep value spec / estimate that fails
SLIDER_TIP = ('Show the geometry, materials and mesh with {parameter} at one of its sweep values (Model values: back '
              'to the model). Only the view changes: the model, its validation and Compute keep the model value.')
RESULTS_SLIDER_TIP = ('Show the results with {parameter} at one of its sweep values (as Sweep value on the Results Field '
                      'tab). Needs a sweep that keeps the fields of every value.')
BUILD_MESH_TIP = ('Mesh the shown mesh at the chosen sweep values (the model values until a slider is moved) and show '
                  'it in the mesh view. Its real element count then sets the memory estimate of this value.')
MODEL_VALUES_TIP = 'Show the model again with its own parameter values.'


def sweep_axes(spec) -> tuple:
    """((parameter, (values...)), ...) of the study's swept parameters, one canvas slider each; () without a sweep or
    when its values fail (validation reports why)."""
    if spec.study.sweep is None:
        return ()
    try:
        parameter, values = sweep_values_of(spec)
    except SWEEP_ERRORS:
        return ()
    return ((parameter, tuple(float(value) for value in values)),)


def valid_choice(choice, axes) -> dict:
    """The slider choice {parameter: value index} without parameters or indices the axes no longer have."""
    counts = dict(axes)
    return {parameter: index for parameter, index in choice.items()
            if parameter in counts and 0 <= index < len(counts[parameter])}


def chosen_sweep_value(axes, choice, running=None):
    """((parameter, value), ...) of the sliders: the running sweep's (parameter, value) when given, else the chosen
    values; None = the document's parameters."""
    if running is not None:
        return (tuple(running),)
    pairs = tuple((parameter, values[choice[parameter]]) for parameter, values in axes if parameter in choice)
    return pairs or None


def shown_sweep_value(axes, choice, mode, running=None, results_value=None):
    """((parameter, value), ...) the canvas shows: the running sweep's, else in the field view the shown results'
    sweep value (results_value: (parameter, value)), else the sliders'; None = the document's parameters."""
    if running is None and mode == 'field' and results_value is not None:
        return (tuple(results_value),)
    return chosen_sweep_value(axes, choice, running)


def value_estimates(document, values):
    """document.SweepValueEstimates of the shown sweep values; None at the document's parameters or when the values
    cannot be set (a running sweep's parameter gone)."""
    if values is None:
        return None
    estimates = document.at_sweep_values(values)
    try:
        estimates.spec
    except SWEEP_ERRORS:
        return None
    return estimates


@dataclass
class SliderRow:
    parameter: str
    count: int          # sweep values (positions 0 .. count - 1; the model value is no position)
    index: int          # handle position
    text: str           # value label
    enabled: bool


def slider_rows(axes, choice, parameters, running=None, results_value=None):
    """SliderRows of the sweep sliders (at the model value: the nearest sweep value's position); a running sweep moves
    its parameter's slider and disables them all. parameters: the document's evaluated parameters; results_value:
    (parameter, value) of the results the field view shows (its slider stands there), None in the other views."""
    rows = []
    for parameter, values in axes:
        index = choice.get(parameter)
        if running is not None and running[0] == parameter:
            index = nearest_index(values, running[1])
            number = f'{index + 1} of {len(values)}' if values.count(values[index]) == 1 else ''   # repeated: unknown
            text = f'running value {number}: {running[1]:.6g}'.replace(' :', ':')
        elif running is None and results_value is not None and results_value[0] == parameter:
            index = nearest_index(values, results_value[1])
            text = f'results at {results_value[1]:.6g}'
        elif index is None:
            model_value = parameters.get(parameter)
            numeric = isinstance(model_value, (int, float))
            index = nearest_index(values, model_value) if numeric else 0
            text = f'model value: {model_value:.6g}' if numeric else 'model value'
        else:
            text = f'value {index + 1} of {len(values)}: {values[index]:.6g}'
        rows.append(SliderRow(parameter, len(values), index, text, running is None))
    return rows


def model_values_enabled(choice, running=None) -> bool:
    return running is None and bool(choice)


@dataclass
class SweepStatus:
    text: str
    over: bool                  # over a memory budget, or no estimate (drawn as a problem)
    build_mesh: bool            # Build mesh is offered (an element mesh and a mesh store)
    build_mesh_enabled: bool


def sweep_status(document, estimates, mesh_name, store=None, running=None):
    """Build mesh button state and the size / memory line of the active mesh at the shown sweep values (estimates:
    value_estimates, None = the document); store: the mesh_store.ElementMeshStore (None: no Build mesh)."""
    source = document if estimates is None else estimates
    try:
        mesh, problem = source.mesh_estimate(mesh_name)
        memory = source.memory_estimate() if mesh is not None else None
        verdict = source.memory_verdict() if memory is not None else None
        backend = solver_backend(source.spec)
    except SWEEP_ERRORS as exc:
        mesh, problem = None, error_message(exc)
    element = mesh is not None and mesh.kind in FREE_MESH_KINDS and store is not None
    enabled = element and running is None and not store.pending(mesh_name, estimates)
    where = f"Mesh '{mesh_name}'" if several_meshes(document.spec) else 'Mesh'
    if mesh is None:
        return SweepStatus(f'{where}: {problem}', True, element, enabled)
    if mesh.kind in FREE_MESH_KINDS:
        noun = 'tetrahedra' if mesh.kind == TETRAHEDRON_MESH else 'triangles'
        size = (f'{mesh.n_elements:,} {noun} (built)' if mesh.counts_built else
                f'about {mesh.n_elements:,} {noun} (from the sizes; Build mesh counts them)')
    else:
        size = f'{int(mesh.n_cells):,} cells'
    over = verdict is not None and verdict.over
    memory_text = memory_estimate_text(memory, source.memory_budget, source.host_memory_budget, backend)
    over_text = ': over the limit (estimated; the built mesh decides).' if over and verdict.pending else (
        ': over the limit.' if over else '.')
    return SweepStatus(f'{where}: {size}. {memory_text}{over_text}', over, element, enabled)
