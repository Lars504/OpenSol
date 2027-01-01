"""Shared helpers of the api package (spec coercion and overrides, host field records, DFT stacks, issue records, log
and error texts) and its model-file entry points: template / load / save, the 3D scene_figure, export_layout /
import_layout (fab files), read_process_stack / write_process_stack."""
import os
import time
import warnings
from pathlib import Path

import numpy as np

from ..core.backend import gpu_available
from ..core.constants import TENSOR_MESH
from ..io.fab_export import GDS_DATABASE_UNIT, SOLID_FORMATS, fab_format, write_layout
from ..io.fab_import import read_layout
from ..io.model_io import load_model, save_model
from ..io.results_io import FieldRecord, MappedFieldRecord
from ..io.stack_io import read_stack, write_stack
from ..model.describe import REFERENCE_FILE, TEMPLATES_FILE
from ..model.expressions import error_message, evaluate_parameters
from ..model.fab_layout import plane_layout, solid_layout
from ..model.layout_import import layout_model
from ..model.process_stack import ProcessStack, mask_layers, parse_mask, process_stack_model
from ..model.scene_3d import build_scene
from ..model.schema import get_registry, node_label
from ..model.spec import ModelSpec, check_nested_specs
from ..model.templates import make_template
from ..viz.scene_figure import DEFAULT_VIEW, scene_figure as new_scene_figure

# where describe --update-reference writes a copy of the reference and of the templates: not in git nor in the package,
# so neither need exist (describe() gives the same texts)
API_REFERENCE_PATH = Path(__file__).resolve().parents[1] / REFERENCE_FILE
API_TEMPLATES_PATH = API_REFERENCE_PATH.parent / TEMPLATES_FILE


# ---- model files ----
def template(key) -> ModelSpec:
    """Fresh ModelSpec of a template (built-in or registered); KeyError listing the keys."""
    return make_template(key)


def load(path) -> ModelSpec:
    """ModelSpec of a JSON model file; ValueError naming the file for invalid content, OSError when unreadable."""
    return load_model(path)


def save(spec, path) -> None:
    """Write a spec (ModelSpec, dict or model file path) as a JSON model file."""
    save_model(_as_spec(spec), path)


# ---- 3D scene ----
def scene_figure(spec, path, parameters=None, highlight=(), z_stretch=1.0, view=None) -> str:
    """CPU-only perspective picture (.png / .pdf / .svg by suffix) of a 3D model's objects in their material colours,
    as the GUI 3D preview; parameters {name: expression} override the model, highlight = entity names drawn in the
    highlight colour, view (elevation, azimuth) [deg]. ValueError for a 2D model; returns str(path)."""
    model_spec = _as_spec(spec)
    apply_parameters(model_spec, parameters)
    return _save_scene_figure(model_spec, evaluate_parameters(model_spec.parameters, errors={}), path,
                              highlight=highlight, z_stretch=z_stretch, view=view)


def _save_scene_figure(spec, parameter_values, path, field_planes=(), highlight=(), z_stretch=1.0, view=None):
    """Save the scene_figure of spec's Scene3D (field_planes: FieldData cuts); objects that failed to resolve are a
    RuntimeWarning. Creates the parent directory; returns str(path)."""
    scene = build_scene(spec, parameter_values, get_registry(), highlight=highlight)
    if scene.problems:
        warnings.warn(f"3D scene: not drawn: {'; '.join(scene.problems)}", RuntimeWarning, stacklevel=3)
    figure = new_scene_figure(scene, field_planes=field_planes, z_stretch=float(z_stretch),
                              view=DEFAULT_VIEW if view is None else tuple(float(angle) for angle in view))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    return str(path)


_GERBER_TOLERANCE = 1e-6   # [m] default chord tolerance of Gerber (PCB) layouts


def export_layout(spec, path, parameters=None, layers='material', z=None, thickness=None, unit=None, tolerance=None,
                  background=False, unfold=True, clip=False, layer_numbers=None, database_unit=GDS_DATABASE_UNIT,
                  cell='TOP', design=None) -> dict:
    """CPU-only fabrication file of the model geometry by the suffix of path: .gds (GDSII), .dxf (DXF R12), .svg,
    .gbr (Gerber RS-274X, one file per layer) or .stl (binary, one file per layer). Layers: 'material' (each
    material's painted region, the paint order applied; the background material only with background) or 'object'
    (each top-level domain object as drawn). Plane formats: a 2D model's plane or a 3D model's cut at height z [m];
    STL: a 2D model extruded to thickness [m], a 3D model's objects. unit [m] = one file length unit (default 1e-6;
    Gerber: millimetres), tolerance [m] = chord error of curves (default: database_unit for GDS, 1e-6 for Gerber,
    unit / 1000 otherwise); unfold adds the mirror image on mirror planes, clip cuts to the simulated window; GDS:
    layer_numbers {layer: number or (number, datatype)} (several layers may share one), database_unit [m], cell.
    design (plane formats): a Results or saved run directory of an optimization study of this model: every
    design_region's finished shape (its solid part, the threshold crossing interpolated between the cells) and every
    shape_region's final polygon becomes the layer '<physics>.<feature>', and the material layers leave its region out;
    a poling_design adds the layer of its + domains over the crystal, which stays in its material layer.
    Returns {'files', 'layers': [{layer, file, items, gds_layer (GDS)}], 'notes'}; ValueError for a model or option the
    format cannot take."""
    suffix = fab_format(path)
    model_spec = _as_spec(spec)
    apply_parameters(model_spec, parameters)
    values = evaluate_parameters(model_spec.parameters)
    if tolerance is None:
        tolerance = (database_unit if suffix == '.gds' else _GERBER_TOLERANCE if suffix == '.gbr'
                     else 1e-3 * (1e-6 if unit is None else unit))
    options = dict(layers=layers, tolerance=tolerance, background=background, unfold=unfold, clip=clip)
    if suffix in SOLID_FORMATS:
        if z is not None:
            raise ValueError('z cuts plane formats only: an STL file holds the solid')
        if design is not None:
            raise ValueError('design adds mask outlines to plane formats only, not to an STL solid')
        layout = solid_layout(model_spec, values, thickness=thickness, **options)
    else:
        if thickness is not None:
            raise ValueError('thickness extrudes STL solids only: a plane format holds the region')
        layout = plane_layout(model_spec, values, z=z, designs=_finished_designs(model_spec, design), **options)
    records = write_layout(layout, path, unit=unit, database_unit=database_unit, layer_numbers=layer_numbers,
                           cell=cell)
    collapsed = [f"layer '{record['layer']}': {record['collapsed']} polygon(s) narrower than the file's grid "
                 'collapsed to no area: not written' for record in records if record.get('collapsed')]
    return {'files': list(dict.fromkeys(record['file'] for record in records)), 'layers': records,
            'notes': list(layout.notes) + collapsed}


def _finished_designs(spec, design) -> list:
    """[(physics, feature, layout)] (fab_layout.plane_layout designs) of the enabled design regions, shape regions and
    poling designs of spec, read from design: a Results or a saved run directory (None: []). ValueError without one or
    for a free 3D design."""
    if design is None:
        return []
    from ..core.design_density import DESIGN_FEATURE_TYPES, POLING_FEATURE
    from .results import Results   # results imports this module
    results = design if isinstance(design, Results) else Results.load(design)
    designs = []
    for physics in spec.physics:
        for feature in physics.features:
            if not (feature.enabled and feature.type in (*DESIGN_FEATURE_TYPES, POLING_FEATURE)):
                continue
            layout = results.result(physics.name, feature.name).get('layout')
            if layout is None or ('density' not in layout and 'outline' not in layout):
                raise ValueError(f"'{physics.name}.{feature.name}' has no planar design to draw: a 3D design needs "
                                 "extrude_axis 'z', a saved run its results.npz (saved with arrays); a design on a "
                                 'triangle mesh (solid_mechanics) has one density per triangle and no mask')
            designs.append((physics.name, feature.name, layout))
    if not designs:
        raise ValueError('the model has no enabled design_region, shape_region or poling_design: there is no design to '
                         'export')
    return designs


def import_layout(files, model=None, out=None, materials=None, stack=None, unit=None, cell=None, offset=None,
                  margin=None, slices=None, tolerance=None, title='Imported layout', layout=None, sidewalls=None,
                  process_stack=None, unlisted='warn') -> dict:
    """CPU-only model geometry from fabrication files (one path or a list): .gds (GDSII; layers named
    'layer/datatype'), .dxf, .svg (top-level groups), .gbr / .ger (Gerber, one layer per file) and .stl (one solid
    layer per file). Each layer becomes polygon objects (outer loops with holes: differences) painted by one material
    (materials {layer: name, or None to leave it out}; default: the layer name as an identifier). model: the model to
    add to (ModelSpec, dict or model file; its materials keep their place, the new ones paint after them), default a
    new model sized around the layout (margin [m] on every side, default a tenth of the largest extent). 3D: stack
    {layer: (z0, z1) [m]} extrudes plane layers (required for each of them in a 3D model; with no model a stack or an
    STL layer makes a new 3D one); STL solids are cut into z prisms, exactly when their faces are horizontal or
    vertical, else into slices steps. offset (dx, dy[, dz]) [m] moves the layout (default: a new model puts its lower
    corner at the margin, a given model keeps the file coordinates). unit [m] = one DXF / SVG / STL file unit (GDS
    and Gerber carry theirs), cell = the GDS top cell, tolerance [m] = chord error of curves. layout: the
    (Layout, sources) io.fab_import.read_layout already returned for these files, used instead of reading them again
    (then unit, cell and tolerance must be None). sidewalls {layer: angle [deg]} tilts the walls of plane layers in 3D
    (0 = vertical, positive = narrower toward the top, drawn size at the bottom). process_stack: a reusable process
    stack (model.process_stack: ProcessStack, dict or file) that gives every layer's material, height, thickness and
    sidewall angle, films and etched regions, and builds the 3D model alone: materials, stack, sidewalls and slices
    must then be None, offset only with model, margin (also (x, y)) only without; unlisted = layout layers the stack
    does not name: 'warn' (a note), 'ignore' or 'error'. out: also save the model there. Returns {'model', 'layers':
    [{layer, material, objects, file}], 'notes', 'file'} (process_stack: one record per stack layer, with mask, z0, z1
    and sidewall_angle; file '' for a film); ValueError for a file or option that does not fit."""
    base = None if model is None else _as_spec(model)
    if process_stack is not None:   # read first: a wrong stack file is refused before the layout is read
        given = [name for name, value in (('materials', materials), ('stack', stack), ('sidewalls', sidewalls),
                                          ('slices', slices)) if value]
        if given:
            raise ValueError(f"import_layout: the process stack decides about {', '.join(given)}: leave them out")
        process_stack = _as_process_stack(process_stack)
    elif unlisted != 'warn':
        raise ValueError('import_layout: unlisted is about the layers a process_stack does not name')
    if layout is None:
        layout, sources = read_layout(files, unit=unit, cell=cell, tolerance=tolerance)
    elif unit is not None or cell is not None or tolerance is not None:
        raise ValueError('import_layout: unit, cell and tolerance are read options: with a layout already read, '
                         'leave them out')
    else:
        layout, sources = layout
    if process_stack is None:
        spec, records, notes = layout_model(layout, base=base, materials=materials, stack=stack, offset=offset,
                                            margin=margin, slices=slices, title=title, sidewalls=sidewalls)
        for record in records:
            record['file'] = sources[record['layer']]
    else:
        spec, records, notes = process_stack_model(layout, process_stack, base=base, offset=offset, margin=margin,
                                                   unlisted=unlisted, title=title)
        for record in records:
            names = [] if record['mask'] is None else mask_layers(parse_mask(record['mask']))
            record['file'] = ', '.join(dict.fromkeys(sources[name] for name in sorted(names) if name in sources))
    if out is not None:
        save_model(spec, out)
    return {'model': spec, 'layers': records, 'notes': notes, 'file': None if out is None else str(out)}


def read_process_stack(path) -> ProcessStack:
    """The ProcessStack (model.process_stack) of a stack file; ValueError naming the file for a wrong one."""
    return read_stack(path)


def write_process_stack(stack, path) -> str:
    """Write a process stack (ProcessStack, dict or file) as a stack file; returns str(path)."""
    return write_stack(_as_process_stack(stack), path)


# ---- shared helpers ----
def _as_process_stack(stack) -> ProcessStack:
    """ProcessStack of a ProcessStack, dict or stack file path (as _as_spec for models)."""
    if isinstance(stack, ProcessStack):
        return stack
    if isinstance(stack, dict):
        return ProcessStack.from_dict(stack)
    if isinstance(stack, (str, os.PathLike)):
        return read_stack(stack)
    raise TypeError(f'process_stack must be a ProcessStack, a dict or a stack file path, got {type(stack).__name__}')


def _as_spec(spec) -> ModelSpec:
    """Fresh ModelSpec of a ModelSpec (copy), dict or JSON model file path; ValueError for invalid content, OSError
    for an unreadable file, TypeError for anything else and for entries of a wrong type in a ModelSpec."""
    if isinstance(spec, ModelSpec):
        check_nested_specs(spec)
        return spec.copy()
    if isinstance(spec, dict):
        return ModelSpec.from_dict(spec)
    if isinstance(spec, (str, os.PathLike)):
        return load_model(spec)
    raise TypeError(f'spec must be a ModelSpec, a dict or a model file path, got {type(spec).__name__}')


def _apply_backend(spec, backend):
    """Set solver_defaults.backend unless backend is None (validation reports a value outside SOLVER_BACKENDS); asks
    the driver once (gpu_available, cached) so schema.solver_backend's 'auto' sees a machine with cupy but no device."""
    if backend is not None:
        spec.solver_defaults.backend = backend
    gpu_available()


def apply_parameters(spec, parameters):
    """Set the expressions of {name: str | number} in spec (numbers as repr(float)); KeyError listing the known names
    before anything changes, TypeError for another value type."""
    if not parameters:
        return
    known_names = [parameter.name for parameter in spec.parameters]
    unknown_names = [name for name in parameters if name not in known_names]
    if unknown_names:
        raise KeyError(f"no parameter named {', '.join(map(repr, unknown_names))}; known: "
                       f"{', '.join(known_names) or 'none'}")
    for name, expression in parameters.items():
        if isinstance(expression, bool) or not isinstance(expression, (str, int, float)):
            raise TypeError(f'parameter {name!r}: the override must be an expression string or a number, got '
                            f'{expression!r}')
        spec.parameter(name).expression = expression if isinstance(expression, str) else repr(float(expression))


def _model_file(spec):
    """The model file path text when spec was given as a path, else None."""
    return os.fspath(spec) if isinstance(spec, (str, os.PathLike)) else None


def _host_field_record(session, physics, component):
    """Host FieldRecord of one output field on the native window cells of its physics' mesh, with the window cell
    edges; polar / spherical: the cells, painted over the sector's drawing-plane box when values are read;
    a triangle mesh: its raster pixels over the window plus the triangulation (node tables in results.npz)."""
    window_map = session.domain_map
    if window_map.mapped and not window_map.line and session.domain_of(physics).grid_kind == TENSOR_MESH:
        return MappedFieldRecord(session.stored_field(component, physics=physics, cells=True))
    field_data = session.field(component, physics=physics)   # 3D: the mid-height z cut
    if field_data.x_centers is None:   # triangle raster: pixels uniform over extent
        x_min, x_max, y_min, y_max = field_data.extent
        n_u, n_v = field_data.values.shape
        x_edges, y_edges = np.linspace(x_min, x_max, n_u + 1), np.linspace(y_min, y_max, n_v + 1)
    else:
        domain = session.domain_of(field_data.physics)
        window_x, window_y = domain.physical_window()[:2]
        all_x_edges, all_y_edges = domain.cell_edges()[:2]
        x_edges = np.array(all_x_edges[window_x.start:window_x.stop + 1])
        y_edges = np.array(all_y_edges[window_y.start:window_y.stop + 1])
    return FieldRecord(physics=physics, component=component, values=field_data.values,
                       x_edges=x_edges, y_edges=y_edges,
                       info=field_data.info, time=field_data.time, time_label=field_data.time_label,
                       plane=field_data.plane, mesh=field_data.mesh, triangulation=field_data.triangulation,
                       active_triangles=field_data.active_triangles, elements=field_data.elements)


def _dft_max_intensity(session, physics, feature, n_frequencies):
    """Max DFT intensity of the monitor quantity per frequency, fetched one frequency at a time (no stacked copy; a
    box has >= 1 cell)."""
    return [float(session.feature_result(physics, feature, freq_index=index)['intensity'].max())
            for index in range(n_frequencies)]


def _dft_intensity_stack(session, physics, feature, result):
    """Host float32 (n_f, mx, my) DFT intensity of the monitor quantity at every frequency of the dft_fields result
    (the solver's own precision: float64 doubled results.npz)."""
    n_x, n_y = result['shape']
    stack = np.empty((len(result['frequency']), n_x, n_y), dtype=np.float32)
    for index in range(stack.shape[0]):
        stack[index] = session.feature_result(physics, feature, freq_index=index)['intensity']
    return stack


def _issue_record(issue):
    """JSON record of an Issue: level, path (list of str), node label, message, and where too little free memory is the
    only reason 'memory_shortage' (core.memory_shortage.MemoryShortage.record)."""
    return {'level': issue.level, 'path': [str(part) for part in issue.path], 'node': node_label(issue.path),
            'message': issue.message,
            **({} if issue.memory is None else {'memory_shortage': issue.memory.record()})}


def _log_line(start, level, message):
    """log.txt line '[<elapsed s>] [<level>] <message>' (elapsed since start, a perf_counter value)."""
    return f'[{time.perf_counter() - start:.2f}] [{level}] {message}'


def _error_text(exc):
    return f'{type(exc).__name__}: {error_message(exc)}'
