"""Qt-free rules of the mesh forms both GUIs share (gui.mesh_form aliases them, web.forms_schema describes its mesh
forms with them): the refinement, axis, band, segment and memory override Params and tips, the Meshes overview, estimate
and automatic sizes texts, the mesh form's placeholders and the mesh edits as document.mutate apply functions (each
looks its mesh up by name inside the mutate)."""
from dataclasses import replace

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.mesh import SEGMENT_PROFILES
from ..core.time_estimate import format_seconds
from ..model.expressions import ExpressionError, evaluate_scalar
from ..model.meshing import PHYSICS_BASE_DIVISOR, PHYSICS_OBJECT_DIVISOR, line_block_hint
from ..model.meshing import mesh_values as model_mesh_values
from ..model.schema import (FREE_MESH_KINDS, MESH_KIND_DEFAULTS, MESH_KINDS, MESH_PARAMS, Param, fill_defaults,
                            memory_check_level, solver_backend, with_default_precision)
from ..model.spec import MeshAxisSpec, MeshBandSpec, MeshSegmentSpec, RefinementSpec
from .document import EstimateFailure, solver_fits
from .form_text import face_cell_counts_text, format_quantity
from .mesh_texts import (MESH_KIND_LABELS, memory_estimate_text, mesh_color, mesh_kind_problem, mesh_kind_shown,
                         mesh_summary_text, physics_mesh_name, several_meshes)
from .node_forms import param_label_of, smallest_automatic_size

REFINED_MESH_MODES = ('nonuniform', 'auto')   # mesh modes that apply the explicit refinements (model/meshing)
MESH_USERS_TIP = ('Physics that run on this mesh. Tick a physics to move it here; untick it to move it back to the '
                   'default (first) mesh.')
MESHES_INTRO = ('Each physics runs on one mesh, chosen by its Mesh setting. One mesh serves most models; a second mesh '
                 'lets a physics with slowly varying fields, such as heat, use larger cells than a wave physics, which '
                 'needs cells much smaller than the wavelength. Couplings carry fields and heat sources between meshes '
                 '(heat sources keep their total power). The first mesh is the default: new physics run on it.')
REFINEMENT_DX = Param('dx', 'float', 5e-9, label='Cell size', unit='m', min=0.0, min_exclusive=True,
                       help='Target cell size in and around the object',
                       tip='Cell size wanted in this object and its margin; used only where finer than the main cell '
                           'size.\n\n'
                           'Every grid row and column crossing that region is refined across the whole simulated '
                           'region.')
REFINEMENT_MARGIN = Param('margin', 'float', None, label='Margin', unit='m', min=0.0, optional=True,
                           help='Refined distance around the object; empty = 3 x cell size',
                           tip="Distance around the object that is refined too.\n\n"
                               "Empty: three times the refinement 'Cell size'.")
REFINEMENT_OBJECT_TIP = 'Geometry object whose region gets finer cells.'
MESH_AXES = ('x', 'y', 'z')
REFINEMENT_AXIS_DX = {
    axis: Param(f'dx_{axis}', 'float', None, label=f'Cell size along {axis}', unit='m', min=0.0, min_exclusive=True,
                optional=True, help=f'Cell size along {axis} in and around the object; empty = the refinement cell size',
                tip=f"Cell size along {axis} only. Empty: the refinement 'Cell size'.\n\n"
                    f'A size not finer than the main cell size leaves the {axis} cells alone, so a waveguide '
                    'crossing the whole domain can refine only across its width.')
    for axis in MESH_AXES}
REFINEMENT_AXIS_TIP = ('Cell sizes of this refinement along each axis. Empty boxes use its cell size; a size not finer '
                        'than the main cell size leaves that axis unrefined.')
REFINEMENT_WHERE_ENTRIES = (('inside', 'Inside the object'), ('edges', 'Along its edges'),
                             ('surface', 'At its surface'))
REFINEMENT_WHERE_TIP = ("Where the cell size applies (Gmsh tetrahedra only).\n\n"
                         "- Inside the object: the whole object.\n"
                         "- Along its edges: the edges of boxes and rectangles and the rims of cylinders and "
                         "circles, with straight walls. Other shapes have none.\n"
                         "- At its surface: only near its surface, growing coarser to both sides; for a combined "
                         "object its own surface, so a hole stays coarse.\n\n"
                         "Polygons, ellipses and shapes with slanted walls are refined by the box around them "
                         "('Inside' and 'At its surface').")
AUTOMATIC_REFINEMENT_TIP = ("Filled in from the automatic sizes when the mesh left Automatic mode. 'Reset to automatic "
                             "sizes' (or choosing Automatic again) recalculates it, also after you changed it.")
RESET_AUTOMATIC_SIZES_TIP = ('Switch back to Automatic mode: the cell size and the refinements marked automatic are '
                              'recalculated from the model; your own refinements stay.')
EDIT_AUTOMATIC_SIZES_TIP = ('Switch to Graded mode (Uniform for lattice Boltzmann flow) with these sizes filled into '
                             "the cell size and the refinements, so you can change them. The filled-in refinements are marked automatic: 'Reset to automatic "
                             "sizes' or choosing Automatic again recalculates them.")
AUTO_RULE_TEXTS = {
    'wavelength': ('From the shortest wavelength: the cell size in the background material, finer inside objects '
                   'whose material has a higher refractive index (metals: by their skin depth).'),
    'physics': (f'From the geometry: the longest domain side divided by {PHYSICS_BASE_DIVISOR:g}, and inside each '
                f'object the physics use its smallest side divided by {PHYSICS_OBJECT_DIVISOR:g}.'),
    'uniform_flow': 'Uniform cells for the lattice Boltzmann flow, sized by the smallest object.'}
AXIS_MAX_RATIO = Param('max_ratio', 'float', None, label='Maximum growth ratio', unit='1', min=1.0,
                        min_exclusive=True, optional=True,
                        help="Largest size ratio of neighbouring cells along this axis; empty = the mesh's",
                        tip="Largest size ratio between neighbouring cells along this axis. Empty: the mesh "
                            "'Maximum growth ratio'.")
AXIS_CELL_MODES = (('graded', 'Graded'), ('edges', 'Cell edges listed'), ('segments', 'Segments'))
AXIS_CELLS_TIP = ('How the cells along this axis are made.\n\n'
                   '- Graded: from the cell sizes, refinements and bands, growing smoothly in between.\n'
                   '- Cell edges listed: every cell edge given by position; nothing else changes them.\n'
                   '- Segments: pieces of the axis, each with a number of cells spaced evenly, growing steadily or '
                   'clustered toward both ends.')
AXIS_EDGES = Param('edges', 'float_list', (), label='Cell edges', unit='m',
                    help='Increasing cell edge positions from 0 to the domain size along this axis (0 and the end are '
                         'added when missing)',
                    tip='Positions of the cell edges along this axis, increasing, separated by commas. 0 and the '
                        'domain end are added when missing.')
BAND_PARAMS = (
    Param('lo', 'float', 0.0, label='From', unit='m', help='Start of the refined band along this axis',
          tip='Start of the band along this axis, measured from the domain edge.'),
    Param('hi', 'float', 0.0, label='To', unit='m', help='End of the refined band along this axis',
          tip='End of the band along this axis, measured from the domain edge.'),
    Param('dx', 'float', 5e-9, label='Cell size', unit='m', min=0.0, min_exclusive=True,
          help='Cell size inside the band',
          tip='Cell size wanted between From and To along this axis; the cells grow smoothly outside it.'),
)
SEGMENT_PROFILE_LABELS = {'uniform': 'Even', 'geometric': 'Growing', 'tanh': 'Clustered at both ends'}
SEGMENT_PROFILE_TIP = ('How the cells of the segment are spaced.\n\n'
                        '- Even: all cells equal.\n'
                        "- Growing: each cell a fixed factor larger than the previous one; 'Ratio' = last cell / first "
                        'cell (below 1 shrinks).\n'
                        "- Clustered at both ends: small cells at both ends, large in the middle; 'Ratio' = middle cell "
                        '/ end cell.')
SEGMENT_PARAMS = (
    Param('end', 'float', None, label='End', unit='m', optional=True,
          help='Where the segment ends along this axis; empty = the axis end (last segment only)',
          tip='Where this segment ends, measured from the domain edge; it starts where the previous one ends. Only '
              'the last segment may be left empty: it then ends at the domain edge.'),
    Param('cells', 'int', 10, label='Cells', unit='1', min=1, help='Number of cells of the segment',
          tip='Number of cells in this segment.'),
    Param('ratio', 'float', 1.0, label='Ratio', unit='1', min=0.0, min_exclusive=True,
          help='Growing: last / first cell; clustered: middle / end cell; ignored when even',
          tip="Size ratio of the segment's cells: last / first for Growing, middle / end for Clustered at both ends. "
              'Not used for Even.'),
)
EDGE_LIST_MAX_CELLS = 500   # switching an axis to listed edges copies the current cells up to this many
# the mesh form's tick box of solver_defaults.memory_check: ticked = 'warning', clear = 'error'
MEMORY_OVERRIDE = Param(
    'memory_override', 'bool', False, label='Override memory warning',
    help="Ticked: solver_defaults.memory_check 'warning' (describe SolverDefaultsSpec.memory_check), else 'error'",
    tip='The check estimates the memory a model needs before it is built and refuses a model that would not fit.\n\n'
        'Ticked, the model is built and run anyway and the error becomes a warning: for a model whose estimate is '
        'known to be too high. The solvers still stop cleanly when the graphics card really runs out of memory.\n\n'
        'The estimate of a triangle or tetrahedron mesh from its sizes is only approximate, so such a model is not '
        'refused on it: Compute makes the mesh first and then decides on its real size. Build mesh shows the result '
        'beforehand.')


def time_estimate_text(estimate, message=''):
    """Mesh-node line of the estimated run time on this computer (a range when it rests on guessed iteration counts),
    or why there is none (the error of an estimate that raised: validation never runs the time estimate)."""
    if estimate is None:
        if isinstance(message, EstimateFailure):
            return f'Run time: not estimated: {message}'
        if not message:
            return 'Run time: not available (see the Validation tab)'
        return ('Run time: not estimated; measure this computer once with "python -m open_sol profile" '
                '(about 30 seconds)')
    text = f'Run time on this computer: about {format_seconds(estimate.seconds_guess)}'
    text += (f' (between {format_seconds(estimate.seconds_low)} and {format_seconds(estimate.seconds_high)}: '
             'a rough guess, not a measurement)')
    text += estimate.outdated_text()
    if estimate.not_estimated:
        text += f"; without {', '.join(estimate.not_estimated)}"
    return text


def refinement_at(mesh_spec, index, object_name):
    """Refinement `index` of a MeshSpec, still refining `object_name` (KeyError otherwise)."""
    refinements = mesh_spec.refinements
    if not 0 <= index < len(refinements) or refinements[index].object != object_name:
        raise KeyError(f"refinement {index + 1} ({object_name}) changed; select the node again")
    return refinements[index]


def mesh_axis_at(mesh_spec, index, axis):
    """MeshSpec.axes entry `index`, still for `axis` (KeyError otherwise)."""
    entries = mesh_spec.axes
    if not 0 <= index < len(entries) or entries[index].axis != axis:
        raise KeyError(f"axis options {index + 1} ({axis}) changed; select the node again")
    return entries[index]


def mesh_axis_item(mesh_spec, index, axis, list_name, item_index):
    """Band / segment `item_index` of the axis entry (list_name 'bands' / 'segments'; KeyError when gone)."""
    items = getattr(mesh_axis_at(mesh_spec, index, axis), list_name)
    if not 0 <= item_index < len(items):
        raise KeyError(f'{list_name[:-1]} {item_index + 1} of axis {axis} no longer exists')
    return items[item_index]


def axis_cell_mode(axis_spec):
    """'edges', 'segments' or 'graded' (neither list set) of a MeshAxisSpec."""
    return 'edges' if axis_spec.edges else 'segments' if axis_spec.segments else 'graded'


def tensor_graded(mesh_spec):
    """True when the mesh is graded by the tensor rules (per-axis refinement sizes, per-axis options): rectangular
    cells, builtin and swept tetrahedra (model meshing.graded_window_edges; swept: only z, the layers)."""
    return mesh_spec.kind not in FREE_MESH_KINDS or (mesh_spec.kind == TETRAHEDRON_MESH and (
        mesh_spec.mesher == 'builtin' or mesh_spec.sweep_axis == 'z'))


def window_axis_edges(estimate, axis):
    """Float64 window cell edges (physical frame, 0 .. length) of a MeshEstimate along axis (builtin tetrahedra: the
    sizing's axis edges without the shell); None without one (or for a triangle / gmsh tetrahedron mesh)."""
    if estimate is not None and estimate.kind == TETRAHEDRON_MESH and estimate.sizing.axis_edges:
        sizing = estimate.sizing
        edges = sizing.axis_edges['xyz'.index(axis)]
        n_lo, n_hi = (round(sizing.pml_widths[f'{axis}_{side}'] / sizing.h_max) for side in ('lo', 'hi'))
        return edges[n_lo:len(edges) - n_hi]
    if estimate is not None and estimate.kind == TETRAHEDRON_MESH and axis == 'z' and len(estimate.sizing.layer_edges):
        sizing = estimate.sizing   # swept prism layers: the z layer planes without the shell
        n_lo, n_hi = (round(sizing.pml_widths[f'z_{side}'] / sizing.h_max) for side in ('lo', 'hi'))
        return sizing.layer_edges[n_lo:len(sizing.layer_edges) - n_hi]   # a float64 array (meshing.layer_edges)
    if estimate is None or estimate.kind != TENSOR_MESH:
        return None
    edges = {'x': estimate.x_edges, 'y': estimate.y_edges, 'z': estimate.z_edges}[axis]
    if edges is None:
        return None
    lo, hi = int(estimate.npml_sides.get(f'{axis}_lo', 0)), int(estimate.npml_sides.get(f'{axis}_hi', 0))
    return edges[lo:len(edges) - hi]


def rounded(value):
    """value rounded to 6 significant digits (readable editor text for generated defaults)."""
    return float(f'{value:.6g}')


def default_axis_edges(current_edges, length):
    """Interior edges of a newly listed axis: the current window edges (up to EDGE_LIST_MAX_CELLS cells, rounded),
    else 20 even cells; 0 and length are added by the mesher."""
    if current_edges is None or len(current_edges) - 1 > EDGE_LIST_MAX_CELLS:
        return [rounded(length * k / 20) for k in range(1, 20)]
    interior = []
    for edge in current_edges[1:-1]:
        edge = rounded(float(edge))
        if 0.0 < edge < length and (not interior or edge > interior[-1]):
            interior.append(edge)
    return interior


def axis_length(spec, axis, parameters):
    """Evaluated domain size along axis (ValueError for z in a 2D model; ExpressionError on bad input)."""
    size = getattr(spec.domain, f'size_{axis}')
    if size is None:
        raise ValueError(f'axis {axis} needs a 3D model (set the domain depth)')
    return evaluate_scalar(size, parameters)


def automatic_sizes_text(estimate):
    """Lines of the 'Automatic sizes' group: the base size, each refined object's size and how much finer, the rule."""
    size_name = 'Maximum element size' if estimate.kind != TENSOR_MESH else 'Cell size'
    lines = [f"{size_name} {format_quantity(estimate.auto_dx, 'm')}"]
    for object_name, size in estimate.auto_refinements:
        lines.append(f"    {object_name}: {format_quantity(size, 'm')}  ({estimate.auto_dx / size:.3g} × finer)")
    if not estimate.auto_refinements and estimate.auto_rule != 'uniform_flow':
        lines.append('    no object is refined')
    lines.append(AUTO_RULE_TEXTS.get(estimate.auto_rule, ''))
    lines.append('These sizes follow the model: they change with the geometry, materials and wavelength.')
    return '\n'.join(line for line in lines if line)


def base_cell_size(mesh_spec, parameters):
    """Evaluated 'Cell size' of a MeshSpec, else four times the default refinement size."""
    if mesh_spec.dx is None:   # auto mode without a smallest cell size
        return REFINEMENT_DX.default * 4
    try:
        return evaluate_scalar(mesh_spec.dx, parameters)
    except ExpressionError:
        return REFINEMENT_DX.default * 4


# ---- texts of the mesh forms (gui.mesh_form and web.forms_schema show them) ----
MESH_SIZE_POINTS_TIP = ('Points with their own element size: the elements near each point are at most that large and '
                        'grow away from it. One point per line, its position and the size, separated by commas; every '
                        'value can be an expression of the parameters, so that the points move with the drawing.\n\n'
                        'Adaptive mesh refinement adds such points too (kept with the mesh, e.g. by Keep adapted '
                        'mesh).')
SIZE_POINTS_LISTED = 200       # more points (adaptive refinement writes thousands) are counted, not listed
REFINEMENTS_TITLE = 'Refinements (graded and automatic modes)'
MESH_AXES_TITLE = 'Per-axis options (graded and automatic modes)'
BANDS_TIP = 'Bands between two coordinates of this axis with a finer cell size; only this axis is refined there.'
BANDS_UNUSED_TIP = 'Bands are not used while the cells of this axis are given directly.'
ADD_REFINEMENT_BLOCKER = 'Add a geometry object first'
REFINED_MODE_ONLY = 'Used in the Graded and Automatic mesh modes only (Mesh mode above).'


def mesh_values(mesh_spec) -> dict:
    """MESH_PARAMS values of a MeshSpec (the mesh form's fields)."""
    return {param.name: getattr(mesh_spec, param.name) for param in MESH_PARAMS}


def mesh_form_params(spec, mesh_spec):
    """MESH_PARAMS with the kind choices cut to the kinds the model offers (and the mesh's own kind)."""
    kinds = tuple(kind for kind in MESH_KINDS if mesh_kind_shown(spec, kind) or kind == mesh_spec.kind)
    return tuple(replace(param, choices=kinds, choice_labels=tuple(entry for entry in param.choice_labels
                                                                   if entry[0] in kinds))
                 if param.name == 'kind' else param for param in MESH_PARAMS)


def meshes_overview_rows(document) -> list:
    """(name, colour, default, size text, users text or '') of every mesh (the Meshes overview, one line each)."""
    spec = document.spec
    rows = []
    for index, mesh_spec in enumerate(spec.meshes):
        users = ', '.join(physics.name for physics in spec.physics_on(mesh_spec.name))
        estimate = document.mesh_estimate(mesh_spec.name)[0]
        rows.append((mesh_spec.name, mesh_color(spec, mesh_spec.name), index == 0,
                     mesh_summary_text(mesh_spec, estimate), users))
    return rows


MESH_UNUSED_TEXT = 'no physics (not built)'


def mesh_adders(spec) -> list:
    """(kind, button label, problem or '') of the 'Add mesh' buttons of the Meshes overview."""
    return [(kind, f'Add mesh: {MESH_KIND_LABELS.get(kind, kind).lower()}', mesh_kind_problem(spec, kind))
            for kind in MESH_KINDS if mesh_kind_shown(spec, kind)]


def whole_model_estimate_text(document) -> str:
    """'Estimate (whole model)' of the Meshes overview: memory and run time."""
    return (memory_estimate_text(document.memory_estimate(), document.memory_budget, document.host_memory_budget,
                                 solver_backend(document.spec))
            + '\n' + time_estimate_text(*document.time_estimate()))


def mesh_badge_text(spec, mesh_name) -> str:
    """Detail of the mesh form's badge: default mesh and the physics on it."""
    default = spec.meshes[0].name == mesh_name
    on_mesh = [physics.name for physics in spec.physics_on(mesh_name)]
    return (('default mesh; ' if default else '')
            + (f"used by {', '.join(on_mesh)}" if on_mesh else 'unused: not built'))


def mesh_user_entries(registry, spec) -> list:
    """(physics name, 'name (type label)', tooltip naming its current mesh) of every physics of the model."""
    entries = []
    for physics in spec.physics:
        try:
            type_label = registry.physics_type(physics.type).label
        except KeyError:
            type_label = str(physics.type)
        current = physics_mesh_name(spec, physics) or physics.mesh
        entries.append((physics.name, f'{physics.name}  ({type_label})', f"Now on mesh '{current}'."))
    return entries


def mesh_users(spec, mesh_name) -> list:
    return [physics.name for physics in spec.physics_on(mesh_name)]


def size_points_param(mesh_spec):
    """Table Param of MeshSpec.size_points: on the meshes that take them (triangles, gmsh tetrahedra without layers)
    and wherever some are set; None elsewhere and beyond SIZE_POINTS_LISTED (size_points_text counts those)."""
    count = len(mesh_spec.size_points)
    if count > SIZE_POINTS_LISTED or not count and tensor_graded(mesh_spec):
        return None
    names = 'xyzh' if mesh_spec.kind == TETRAHEDRON_MESH else 'xyh'
    return Param('size_points', 'table', None, label='Element size at points', optional=True,
                 columns=tuple((name, 'm') for name in names),
                 help='Points with their own element size h, one per row', tip=MESH_SIZE_POINTS_TIP)


def size_points_text(mesh_spec) -> str:
    """The count of size points too many for a table (size_points_param), else ''."""
    count = len(mesh_spec.size_points)
    return f'Element size at points: {count:,} points, too many to list' if count > SIZE_POINTS_LISTED else ''


def size_points_edit(mesh_name, rows):
    """(section, apply, label) setting MeshSpec.size_points to table rows (None: no points)."""
    return ('mesh', lambda spec: setattr(spec.mesh_by_name(mesh_name), 'size_points', rows or []),
            'Set mesh: Element size at points')


def mesh_methods_lines(document, mesh_spec) -> list:
    """'Methods on this mesh': (physics name, type label, how it solves on this mesh kind, [problems]) of each physics
    on the mesh whose type has a mesh_method."""
    spec = document.spec
    parameters = document.parameters()
    lines = []
    for physics in spec.physics_on(mesh_spec.name):
        try:
            physics_type = document.registry.physics_type(physics.type)
        except KeyError:   # reported by validation
            continue
        if physics_type.mesh_method is None:
            continue
        settings = fill_defaults(physics_type.settings, physics.settings if isinstance(physics.settings, dict)
                                 else {})
        text, problems = physics_type.mesh_method(spec, physics, settings, mesh_spec.kind, parameters)
        lines.append((physics.name, physics_type.label, text, list(problems)))
    return lines


def mesh_form_numbers(document, mesh_spec) -> tuple:
    """(placeholders, empty values, row enabled) of the mesh form's derived and empty fields: the defaults and resolved
    values as placeholders, an empty auto cell size / minimum element size read back as a value; the wavelength rows
    greyed out outside auto mode (points per wavelength also under a rule without a wavelength or while the cell size
    is set)."""
    estimate, _error = document.mesh_estimate(mesh_spec.name)
    try:
        resolved = model_mesh_values(mesh_spec, document.parameters())
    except (ValueError, KeyError, TypeError, ExpressionError):   # reported by the editors / validation
        resolved = {}
    auto = mesh_spec.mode == 'auto'
    auto_sizes = auto and estimate is not None and estimate.auto_dx is not None
    placeholders = {'outer_dx': 'off', 'dx': 'from the automatic rule' if auto else 'required'}
    empty_values = {'dx': smallest_automatic_size(estimate) if auto_sizes else None}
    by_wavelength = estimate is None or estimate.auto_rule in ('', 'wavelength')
    enabled = {'wavelength_min': auto,
               'points_per_wavelength': auto and by_wavelength and mesh_spec.dx is None}
    kind_defaults = MESH_KIND_DEFAULTS.get(mesh_spec.kind, MESH_KIND_DEFAULTS[TENSOR_MESH])
    for name in ('max_ratio', 'points_per_wavelength'):
        placeholders[name] = f'{kind_defaults[name]:g}  (default)'
    max_ratio = resolved.get('max_ratio')
    placeholders['outer_ratio'] = ('the maximum growth ratio' if max_ratio is None
                                   else f'{max_ratio:g}  (the maximum growth ratio)')
    wavelength = estimate.wavelength_min if auto and estimate is not None else None
    if wavelength is not None:
        placeholders['wavelength_min'] = (f"{format_quantity(wavelength, 'm')}  (from the physics "
                                          f"'{estimate.wavelength_source}')")
    elif auto and not by_wavelength:
        placeholders['wavelength_min'] = 'none: no wave physics on this mesh (a value sizes the cells by it)'
    else:
        placeholders['wavelength_min'] = 'from the physics'
    maximum_size = None
    if estimate is not None and estimate.kind in FREE_MESH_KINDS:
        maximum_size = estimate.sizing.h_max
    elif mesh_spec.kind in FREE_MESH_KINDS and not auto:
        maximum_size = resolved.get('dx')
    placeholders['h_min'] = 'maximum size / 100'
    empty_values['h_min'] = None if maximum_size is None else maximum_size / 100.0
    return placeholders, empty_values, enabled


def automatic_sizes_state(document, mesh_name) -> tuple:
    """(text, Edit these sizes enabled, mode it switches to) of the 'Automatic sizes' group of an auto-mode mesh."""
    estimate, error = document.mesh_estimate(mesh_name)
    available = estimate is not None and estimate.auto_dx is not None
    mode = 'uniform' if estimate is not None and estimate.auto_rule == 'uniform_flow' else 'nonuniform'
    if error:
        return f'Not available: {error}', False, mode
    if not available:
        return 'Not available: no mesh estimate.', False, mode
    return automatic_sizes_text(estimate), True, mode


def memory_override_value(spec) -> bool:
    return memory_check_level(spec) != 'error'


def memory_override_offered(document, mesh_name) -> bool:
    """True on the form of the mesh the memory budget issue is reported at (document.memory_verdict), while the
    estimate is over a budget or the override is on (so it can be taken back)."""
    verdict = document.memory_verdict()
    if verdict is None or verdict.mesh != mesh_name:
        return False
    return verdict.over or memory_check_level(document.spec) != 'error'


def memory_override_edit(overridden):
    """(section, apply, label) of the mesh form's memory override tick box: solver_defaults.memory_check."""
    level = 'warning' if overridden else 'error'
    return 'all', lambda spec: setattr(spec.solver_defaults, 'memory_check', level), 'Set solver default memory_check'


def line_block_fits(registry, spec) -> bool:
    """True when a line-block solver could take a job of a physics in this model and study."""
    try:
        solver_type = registry.solver_type('line_block')
    except KeyError:
        return False
    values = fill_defaults(solver_type.params, with_default_precision(spec, solver_type, {}))
    return any(not reason for _physics, _role, reason in solver_fits(spec, registry, solver_type, values))


def mesh_estimate_text(document, mesh_name) -> tuple:
    """(text, error) of the mesh form's Estimate: size, its memory part and the whole model's, sizes, absorbing layer,
    step; error: why the mesh estimate failed (text '')."""
    estimate, error = document.mesh_estimate(mesh_name)
    if error:
        return '', f'Mesh estimate failed: {error}'
    if estimate is None:
        return 'No mesh estimate.', ''
    spec = document.spec
    backend = solver_backend(spec)
    used = mesh_name in {mesh_spec.name for mesh_spec in spec.used_meshes()}
    memory_lines = ([memory_estimate_text(document.mesh_memory_estimate(mesh_name), document.memory_budget,
                                          document.host_memory_budget, backend, scope='This mesh and its physics:')]
                    if used and several_meshes(spec) else [])
    memory_lines.append(memory_estimate_text(document.memory_estimate(), document.memory_budget,
                                             document.host_memory_budget, backend,
                                             scope='Whole model:' if several_meshes(spec) else 'Estimated'))
    memory_lines.append(time_estimate_text(*document.time_estimate()))
    if not used:
        memory_lines.insert(0, 'Not built: no physics runs on this mesh.')
    if estimate.kind == TRIANGLE_MESH:
        sizing = estimate.sizing
        lines = [f'{estimate.n_elements:,} triangles, {estimate.n_nodes:,} nodes (the built mesh)'
                 if estimate.counts_built else
                 f'About {estimate.n_elements:,} triangles, {estimate.n_nodes:,} nodes (estimate from the sizes)',
                 *memory_lines,
                 f"Element size {format_quantity(sizing.h_min, 'm')} (minimum) to "
                 f"{format_quantity(sizing.h_max, 'm')} (maximum), growth rate {sizing.growth:g}",
                 'The memory estimate is that of these triangles.' if estimate.counts_built else
                 'The triangles themselves are made by Build mesh or when the model is built; the memory '
                 'estimate then uses their real number.']
    elif estimate.kind == TETRAHEDRON_MESH:
        sizing = estimate.sizing
        swept = bool(sizing.sweep_axis)
        builtin = sizing.mesher == 'builtin' and not swept
        counted = ('the built mesh' if estimate.counts_built else
                   'exact: grid boxes split into 6' if builtin else
                   f'exact: polar cells x 3 x {len(sizing.layer_edges) - 1} z layers' if sizing.polar_segments else
                   f'estimate: triangles x 3 x {len(sizing.layer_edges) - 1} z layers' if swept
                   else 'estimate from the sizes')
        # builtin: its finest grid cell (h_min unused); swept: the thinnest layer or smallest triangle
        smallest = estimate.dx_min if builtin or swept else sizing.h_min
        lines = [f'{estimate.film_triangles:,} triangles on the faces of the solids (the built mesh)'
                 if estimate.film_triangles else
                 f"{'' if estimate.counts_built else 'About '}{estimate.n_elements:,} tetrahedra, "
                 f'{estimate.n_nodes:,} nodes, {estimate.n_edges:,} edges ({counted})', *memory_lines,
                 f"Element size {format_quantity(smallest, 'm')} (minimum) to "
                 f"{format_quantity(sizing.h_max, 'm')} (maximum), growth rate {sizing.growth:g}",
                 f"The memory estimate is that of these {'triangles' if estimate.film_triangles else 'tetrahedra'}."
                 if estimate.counts_built else
                 'The tetrahedra themselves are made by Build mesh or when the model is built; the memory '
                 'estimate then uses their real number.']
    else:
        z_text = f' × {estimate.nz}' if estimate.dz_cells is not None else ''   # 3D
        lines = [f'Grid {estimate.nx} × {estimate.ny}{z_text} = {estimate.n_cells:,} cells', *memory_lines,
                 f"Cell size {format_quantity(estimate.dx_min, 'm')} to {format_quantity(estimate.dx_max, 'm')} "
                 f"({'uniform' if estimate.uniform else 'graded'})",
                 f'Absorbing layer: {face_cell_counts_text(estimate.npml_sides)} cells']
        if estimate.dt is not None:   # the EM Courant step only: other transient physics (heat, ...) set their own
            lines.append(f"Courant time step {format_quantity(estimate.dt, 's')}")
    if estimate.wavelength_min is not None:   # auto mode
        origin = ("from the 'Shortest wavelength' setting" if estimate.wavelength_source == 'mesh'
                  else f"from the physics '{estimate.wavelength_source}'")
        lines.append(f"Shortest wavelength {format_quantity(estimate.wavelength_min, 'm')} ({origin})")
    if estimate.note:   # why the grid differs from the requested mode
        lines.append(estimate.note)
    if estimate.custom_axes:
        lines.append(f"Cells given directly along {', '.join(estimate.custom_axes)}")
    hint = line_block_hint(estimate)
    if hint and line_block_fits(document.registry, spec):
        lines.append(hint)
    return '\n'.join(lines), ''


def element_build_texts(kind) -> tuple:
    """(group title, Build mesh tooltip, noun) of the element mesh build group."""
    noun = 'tetrahedra' if kind == TETRAHEDRON_MESH else 'triangles'
    tip = (f'Make the {noun} of this mesh now and show them in the mesh view, without building the model'
           + (' (cut by the shown layer or cut plane).' if kind == TETRAHEDRON_MESH else '.')
           + f'\n\nBuilding the model makes the same {noun} (the mesher gives the same mesh for the same model).')
    return noun.capitalize(), tip, noun


def refinement_rows(spec, mesh_spec) -> list:
    """Per refinement: (index, refinement, per-axis sizes shown, 'Refine' where shown)."""
    gmsh_tetrahedra = mesh_spec.kind == TETRAHEDRON_MESH and mesh_spec.mesher == 'gmsh'
    rows = []
    for index, refinement in enumerate(mesh_spec.refinements):
        per_axis = tensor_graded(mesh_spec) or any(getattr(refinement, param.name) is not None
                                                   for param in REFINEMENT_AXIS_DX.values())
        rows.append((index, refinement, per_axis, gmsh_tetrahedra or refinement.where != 'inside'))
    return rows


def refinement_axes(spec, refinement) -> list:
    """Axes whose per-axis size of a refinement is shown (z in 3D or while set)."""
    return [axis for axis in MESH_AXES
            if not (axis == 'z' and not spec.is_3d and getattr(refinement, REFINEMENT_AXIS_DX[axis].name) is None)]


def reset_automatic_offered(mesh_spec) -> bool:
    return mesh_spec.mode != 'auto' and any(refinement.automatic for refinement in mesh_spec.refinements)


def mesh_axes_shown(mesh_spec) -> bool:
    """The per-axis options group: tensor-graded meshes, elsewhere only while set (to remove them)."""
    return tensor_graded(mesh_spec) or bool(mesh_spec.axes)


def mesh_axes_hint(mesh_spec) -> str:
    return ('Options for one axis: its own growth ratio, finer bands between two coordinates, or cells given directly.'
            + (' Rectangular cells and built-in tetrahedra only: remove them on this mesh.'
               if not tensor_graded(mesh_spec) else ''))


def mesh_axis_adders(spec, mesh_spec) -> list:
    """Axes offered by the 'Add <axis> options' buttons."""
    present = {axis_spec.axis for axis_spec in mesh_spec.axes}
    return [axis for axis in (MESH_AXES if spec.is_3d else MESH_AXES[:2])
            if axis not in present and tensor_graded(mesh_spec)]


def refined_mode(mesh_spec) -> bool:
    """True when the mesh mode applies the refinements and axis options (their groups are enabled)."""
    return mesh_spec.mode in REFINED_MESH_MODES


SEGMENT_PROFILE_ENTRIES = tuple((profile, SEGMENT_PROFILE_LABELS.get(profile, profile)) for profile in SEGMENT_PROFILES)


# ---- edits: apply(spec) functions of document.mutate (section 'mesh' unless named) ----
def mesh_value_edit(mesh_name, attribute, value):
    """(section, apply, label) of a MESH_PARAMS field other than 'mode' (set_mesh_mode)."""
    if attribute == 'mode':
        raise ValueError("the mesh mode goes through set_mesh_mode")
    return ('mesh', lambda spec: setattr(spec.mesh_by_name(mesh_name), attribute, value),
            f'Set mesh: {param_label_of(MESH_PARAMS, attribute)}')


MESH_REBUILDING_FIELDS = frozenset({'kind', 'mesher', 'sweep_axis'})   # their groups depend on them (tensor_graded)


def mesh_users_edit(mesh_name, checked):
    """apply of 'Set the physics of a mesh' (section 'physics'): newly ticked physics move onto the mesh, unticked ones
    to the default mesh (ValueError for a physics on the default mesh)."""
    checked = set(checked)

    def apply(spec):
        default = spec.meshes[0].name
        on_mesh = {physics.name for physics in spec.physics_on(mesh_name)}
        for physics in spec.physics:
            if physics.name in checked and physics.name not in on_mesh:
                physics.mesh = '' if mesh_name == default else mesh_name
            elif physics.name not in checked and physics.name in on_mesh:
                if mesh_name == default:
                    raise ValueError(f"'{physics.name}' is on the default mesh: choose another mesh in its Mesh "
                                     'setting to move it')
                physics.mesh = ''
    return apply


def refinement_edit(mesh_name, index, object_name, attribute, value):
    def apply(spec):
        setattr(refinement_at(spec.mesh_by_name(mesh_name), index, object_name), attribute, value)
    return apply


def remove_refinement_edit(mesh_name, index, object_name):
    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        refinement_at(mesh_spec, index, object_name)
        del mesh_spec.refinements[index]
    return apply


def add_refinement_edit(mesh_name, parameters):
    """apply of 'Add refinement': the first geometry object, a quarter of the cell size."""
    def apply(spec):
        if not spec.geometry:
            raise ValueError('add a geometry object first')
        mesh_spec = spec.mesh_by_name(mesh_name)
        mesh_spec.refinements.append(RefinementSpec(object=spec.geometry[0].name,
                                                    dx=base_cell_size(mesh_spec, parameters) / 4))
    return apply


def add_mesh_axis_edit(mesh_name, axis):
    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        if any(axis_spec.axis == axis for axis_spec in mesh_spec.axes):
            raise ValueError(f'axis {axis} has options already')
        mesh_spec.axes.append(MeshAxisSpec(axis=axis))
    return apply


def remove_mesh_axis_edit(mesh_name, index, axis):
    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        mesh_axis_at(mesh_spec, index, axis)
        del mesh_spec.axes[index]
    return apply


def mesh_axis_edit(mesh_name, index, axis, attribute, value):
    def apply(spec):
        setattr(mesh_axis_at(spec.mesh_by_name(mesh_name), index, axis), attribute, value)
    return apply


def mesh_axis_cells_edit(document, mesh_name, index, axis, mode):
    """apply switching an axis between graded cells, listed edges (the current window cells, if few) and one
    segment (reads the mesh estimate and parameters now, outside the mutate)."""
    estimate, _error = document.mesh_estimate(mesh_name)
    parameters = document.parameters()

    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        axis_spec = mesh_axis_at(mesh_spec, index, axis)
        length = axis_length(spec, axis, parameters)
        current_edges = window_axis_edges(estimate, axis)
        axis_spec.edges = default_axis_edges(current_edges, length) if mode == 'edges' else []
        n_cells = (len(current_edges) - 1 if current_edges is not None
                   else max(1, round(length / base_cell_size(mesh_spec, parameters))))
        axis_spec.segments = [MeshSegmentSpec(cells=n_cells)] if mode == 'segments' else []
    return apply


def add_mesh_band_edit(mesh_name, index, axis, parameters):
    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        length = axis_length(spec, axis, parameters)
        mesh_axis_at(mesh_spec, index, axis).bands.append(
            MeshBandSpec(lo=rounded(0.4 * length), hi=rounded(0.6 * length),
                         dx=rounded(base_cell_size(mesh_spec, parameters) / 4)))
    return apply


def add_mesh_segment_edit(mesh_name, index, axis, parameters):
    """apply appending a segment; an open-ended last segment first gets an end halfway to the axis end."""
    def apply(spec):
        segments = mesh_axis_at(spec.mesh_by_name(mesh_name), index, axis).segments
        if segments and segments[-1].end is None:
            start = segments[-2].end if len(segments) > 1 else 0.0
            if start is None:
                raise ValueError(f'set the end of segment {len(segments) - 1} first')
            start = evaluate_scalar(start, parameters)
            segments[-1].end = rounded(0.5 * (start + axis_length(spec, axis, parameters)))
        segments.append(MeshSegmentSpec(cells=10))
    return apply


def mesh_axis_item_edit(mesh_name, index, axis, list_name, item_index, attribute, value):
    def apply(spec):
        setattr(mesh_axis_item(spec.mesh_by_name(mesh_name), index, axis, list_name, item_index), attribute, value)
    return apply


def remove_mesh_axis_item_edit(mesh_name, index, axis, list_name, item_index):
    """apply removing a band / segment; when the last segment goes, the new last one ends at the axis end."""
    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        mesh_axis_item(mesh_spec, index, axis, list_name, item_index)
        items = getattr(mesh_axis_at(mesh_spec, index, axis), list_name)
        del items[item_index]
        if list_name == 'segments' and items and item_index == len(items):
            items[-1].end = None
    return apply
