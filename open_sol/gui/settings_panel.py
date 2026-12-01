"""SettingsPanel: the editor form of the document's current model-tree node (GUI thread, CPU only).
Edits go through ModelDocument.mutate / node operations; refused edits are reported through status_message. The mesh,
material and result settings forms are mixins (mesh_form, material_form, result_settings_form; estimation_form)."""
import html
from dataclasses import replace
from functools import partial

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.backend import cupy_installed
from ..core.constants import TENSOR_MESH
from ..model.expressions import (CONSTANT_DESCRIPTIONS, FUNCTION_DESCRIPTIONS, ExpressionError, error_message,
                                 evaluate_parameters, evaluate_scalar)
from ..model.geometry import GEOMETRY_KINDS, PRISM_KINDS, Z_PARAM_NAMES, plane_axes
from ..model.schema import (ADAPTATION_METHODS, INTERFACE_SIDES, FREE_MESH_KINDS, PRECISIONS, SELECTION_KINDS,
                            SOLVER_BACKENDS, SOLVER_DEFAULT_PRECISIONS, SOLVER_ROLES, Param, coupling_type_accepts,
                            feature_precision_note, fill_defaults, known_physics, instance_space, param_in_space,
                            solver_backend, solver_grid, solver_misfit, expected_auto_choice, unavailable_reason,
                            with_node_precision)
from ..model.definition_helpers import DISCRETIZATION_SETTING
from ..model.spec import AdaptationSpec, SweepSpec
from .forms import (ERROR_COLOR, SELECTION_KIND_LABELS, CheckList, CommitLineEdit, ExpressionEdit,
                    FormContext, IntSpinBox, MarkdownTextEdit, NameEdit, NumberEdit, ParamForm, SelectionPicker, StoredCutsEdit,
                    ValueComboBox, display_number, error_label, face_labels_3d, growing_form, hint_label,
                    param_row_label, parse_number_or_text, rich_tooltip, selection_entries, tip_label, value_text,
                    wrapped_label)
from .canvas import DRAGGABLE_KINDS
from .document import ESTIMATION_NODE, MESHES_NODE, harmonic_channel_names, issue_node_path, solver_users
from .estimation_form import EstimationFormMixin
from .helpers import (coupling_mesh_text, mesh_color, mesh_summary_text, mesh_swatch_html, physics_mesh_name,
                      several_meshes)
from .model_tree import coupling_candidates, solver_candidates
from .solve_flow_view import show_solve_flow
from .material_form import MaterialFormMixin
from .mesh_form import MeshFormMixin
from .result_settings_form import ResultsFormMixin
from .settings_widgets import (_LEVEL_COLORS, _button_row, _collapsible_group, _form_label_of, _form_layout, _group,
                               _on_click, _remove_button, _slot)

_MAX_EVERY = 1_000_000_000
_ELEMENT_MESH_SETTINGS = frozenset({DISCRETIZATION_SETTING})   # physics settings shown only on an element mesh
# forms built from spec lists: rebuilt on every external edit
_LIST_BACKED_NODES = (('model',), ('parameters',), ('couplings',), MESHES_NODE, ('solvers',), ESTIMATION_NODE)
_ROOT_TITLES = {'model': 'Model', 'parameters': 'Parameters', 'geometry': 'Geometry: domain',
                'selections': 'Selections', 'materials': 'Materials', 'couplings': 'Couplings', 'meshes': 'Meshes',
                'solvers': 'Solvers', 'study': 'Study', 'results': 'Result settings', 'computed_results': 'Results',
                'derived_values': 'Derived values', 'analytic_curves': 'Analytic curves',
                'derived_curves': 'Derived curves', 'estimation': 'Study: parameter estimation'}
_NODE_TITLES ={'geometry': 'Geometry object', 'selection': 'Selection', 'material': 'Material',
                'physics': 'Physics', 'feature': 'Feature', 'coupling': 'Coupling', 'mesh': 'Mesh', 'solver': 'Solver',
                'derived': 'Derived value', 'curve': 'Analytic curve', 'derived_curve': 'Derived curve',
                'derived_plot': 'Derived curve plot'}
_NEW_MESH_ENTRY = '<new mesh>'   # Mesh combo entry of a physics: 'New mesh for this physics' (no identifier)
_PHYSICS_MESH_TIP = ('Mesh this physics runs on. Physics on different meshes exchange fields and heat sources through '
                     "their couplings automatically. 'New mesh for this physics' adds an automatic mesh sized for this "
                     'physics alone.')

_DOMAIN_PARAMS = (
    Param('size_x', 'float', 4e-6, label='Width (x)', unit='m', min=0.0, min_exclusive=True,
          help='Physical domain size along x (PML cells are added outside it)',
          tip='Width of the simulated region; x runs from 0 at its left edge.\n\n'
              'Absorbing layers, when used, are added outside this width. On a polar or spherical grid it is the '
              "radial depth outward from 'Inner radius'."),
    Param('size_y', 'float', 4e-6, label='Height (y)', unit='m', min=0.0, min_exclusive=True,
          help='Physical domain size along y (PML cells are added outside it)',
          tip='Height of the simulated region; y runs from 0 at its bottom edge.\n\n'
              'Absorbing layers, when used, are added outside this height. On a polar or spherical grid it is the '
              "angle the grid spans, in radians (the unit shown stays m), from 'Start angle'."),
    Param('size_z', 'float', None, label='Depth (z, 3D only)', unit='m', min=0.0, min_exclusive=True, optional=True,
          help='Physical domain size along z; empty = a 2D model',
          tip='Leave empty for a 2D model.\n\n'
              'A value makes the model 3D: every object is extruded over its own bottom / top z, the canvas shows '
              'one layer at a time and only physics that support 3D can be used.'),
    Param('coordinates', 'choice', 'cartesian', label='Grid', choices=('cartesian', 'polar', 'spherical'),
          choice_labels=(('cartesian', 'Rectangular (x, y)'), ('polar', 'Polar (r, angle)'),
                         ('spherical', 'Spherical (r, polar angle)')),
          help='In-plane grid of a 2D model (DomainSpec.coordinates)',
          tip='How the 2D domain is divided into cells.\n\n'
              '- Rectangular: rows and columns along x and y.\n'
              "- Polar: rings and spokes about the origin. 'Width' becomes the radial depth and 'Height' the angle "
              'in radians; circles and rings about the origin are then drawn exactly.\n'
              '- Spherical: the same cells in a half plane rotated about the vertical axis, for balls, shells and '
              'cones; every physics must be set to axisymmetric.\n\n'
              'Polar and spherical grids work for heat transfer and electric currents / electrostatics only.'),
    Param('radius_min', 'float', 0.0, label='Inner radius', unit='m', min=0.0,
          visible_if=(('coordinates', ('polar', 'spherical')),),
          help='Polar / spherical: r of the inner face (DomainSpec.radius_min)',
          tip='Radius of the inner edge of the grid; 0 puts the origin inside the domain.'),
    Param('angle_min', 'float', 0.0, label='Start angle', unit='rad',
          visible_if=(('coordinates', ('polar', 'spherical')),),
          help='Polar: phi of the first ray from +x; spherical: angle from the vertical axis (DomainSpec.angle_min)',
          tip='Angle of the first edge ray, in radians. Polar: measured from the +x direction toward +y. '
              'Spherical: measured from the vertical axis, 0 to pi.'),
    Param('angle_wrap', 'choice', 'none', label='Join edge rays', choices=('none', 'periodic', 'antiperiodic'),
          choice_labels=(('none', 'No (two separate edges)'), ('periodic', 'Repeating'),
                         ('antiperiodic', 'Repeating with flipped sign')),
          visible_if=(('coordinates', ('polar',)),),
          help='Polar: join the last ray to the first (DomainSpec.angle_wrap)',
          tip='Whether the two straight edges of the polar grid are joined into one.\n\n'
              '- No: both edges are boundaries with their own conditions.\n'
              '- Repeating: what leaves through the last edge enters through the first, as in a full ring or one '
              'slice of a pattern that repeats around the circle (the slice angle should divide a full turn).\n'
              '- Repeating with flipped sign: the same, but the solution changes sign from slice to slice (needs an '
              'even number of slices per turn).\n\n'
              'Joined edges cannot carry boundary conditions.'),
)
# (label, tip) of prism params extruded along x / y: {u}, {v} = the model axes of the shape's x, y, {axis} the
# extrusion axis (_axis_params; each tip then gets _AXIS_PLANE_TIP)
_AXIS_PARAM_TEXTS = {
    'x0': ('Corner 1, {u}', '{u} of one corner.\n\nAny two opposite corners work, in any order.'),
    'y0': ('Corner 1, {v}', "{v} of the same corner as 'Corner 1, {u}'."),
    'x1': ('Corner 2, {u}', '{u} of the opposite corner.'),
    'y1': ('Corner 2, {v}', '{v} of the opposite corner.'),
    'cx': ('Centre {u}', '{u} of the centre.'),
    'cy': ('Centre {v}', '{v} of the centre.'),
    'a': ('First semi-axis', "Half the length of the first axis, which lies along +{u} when 'Rotation' is 0."),
    'angle': ('Rotation', 'Counter-clockwise rotation of the first semi-axis away from +{u} toward +{v}.'),
    'points': ('Vertices', 'Corner points as {u}, {v} pairs separated by semicolons: at least 3, not all on one '
                           'line.\n\nThe last point connects back to the first. Overlapping parts of a self-crossing '
                           'polygon become holes.'),
    'z0': ('Extrusion start ({axis})', 'Where the object starts along {axis}; it must be set.\n\nSet it beyond the '
                                       'simulated region to run the object into the absorbing layers.'),
    'z1': ('Extrusion end ({axis})', 'Where the object ends along {axis}; it must be set.'),
    'sidewall_angle': ('Sidewall angle', 'Tilt of the side walls away from the {axis} axis.\n\n0 gives straight '
                                         'walls. A positive angle makes the object narrower toward Extrusion end '
                                         '({axis}), a negative one wider. The shape as entered sits at Extrusion '
                                         'start ({axis}).'),
}
_AXIS_PLANE_TIP = 'The shape is drawn in the {u}-{v} plane and extruded along {axis}.'
_SWEEP_RANGE_TIP = 'A number or an expression of other parameters, such as 500*nm or 1.3*a_lat.'
_SWEEP_LOWER = Param('lower', 'float', None, label='Lower bound', help='First value of the range',
                     tip='First value of the swept parameter.\n\n' + _SWEEP_RANGE_TIP
                         + ' May be larger than the upper bound (the sweep then runs downwards).')
_SWEEP_UPPER = Param('upper', 'float', None, label='Upper bound', help='Last value of the range',
                     tip='Last value of the swept parameter.\n\n' + _SWEEP_RANGE_TIP)
_SWEEP_COUNT = Param('count', 'int', 5, label='Points', unit='1', min=1,
                     help='Number of values, both bounds included',
                     tip='Number of runs from the lower to the upper bound, both bounds included (1 = the lower bound '
                         'only).')
_SWEEP_SPACING = Param('spacing', 'choice', 'linear', label='Spacing', choices=('linear', 'log', 'list'),
                       choice_labels=(('linear', 'Linear'), ('log', 'Logarithmic'), ('list', 'Custom values')),
                       help='Linear or logarithmic steps between the bounds, or the custom values below',
                       tip='Linear: equal steps between the bounds.\n'
                           'Logarithmic: equal ratios between the bounds (both non-zero, same sign).\n'
                           'Custom values: the list below, in its order; the bounds are not used.')
_SWEEP_VALUES = Param('values', 'float_list', (), label='Custom values',
                      help='Comma-separated numbers or expressions of other parameters',
                      tip='Values the swept parameter takes with Custom values spacing, one run each, in this order.\n\n'
                          'Separate them with commas. Each can be a number or an expression of other parameters, such '
                          'as 500*nm.')
_SWEEP_FORM_PARAMS = (_SWEEP_LOWER, _SWEEP_UPPER, _SWEEP_COUNT, _SWEEP_SPACING, _SWEEP_VALUES)
_SWEEP_PREVIEW_VALUES = 6   # values listed in the sweep preview line before '...'
_STORED_CUTS = Param('stored_cuts', 'float', None, label='Extra cut planes', unit='m',
                     help="Cut planes ['x' | 'y' | 'z', position m] the snapshots store besides the mid-height z cut",
                     tip='Planes through the 3D model whose stored fields are saved at each output time, in addition '
                         'to the horizontal plane at mid-height.\n\n'
                         'Write each as "axis, position" and separate them with ";", for example "z, 1e-6; x, '
                         'width/2". The axis is the direction the plane faces (z = horizontal plane), the position a '
                         'number or an expression of parameters in metres; the plane runs through the mesh cells at '
                         'that position.\n\n'
                         'Pick one under Results with Cut plane to replay its snapshots.')
# Study 'Mesh refinement' group (StudySpec.adaptation, S7.7; industry-standard adaptation and error estimates):
# AdaptationSpec attribute -> (row label, tooltip)
_ADAPTATION_METHOD_LABELS = {'adaptive': 'Adaptive: refine where the estimated error is largest',
                             'uniform': 'Uniform: refine everywhere (a mesh-convergence check)'}
_ADAPTATION_ROWS = {
    'method': ('Method', 'How each refinement level makes the meshes finer.\n\n'
                         '- Adaptive: an error estimate of the solution marks where cells or triangles are made '
                         'smaller; elsewhere they stay as they are.\n'
                         '- Uniform: every cell size shrinks by the same factor, which shows how the result converges '
                         'as the whole mesh gets finer.'),
    'target': ('Stop on derived value', 'Derived value watched from level to level: the refinement stops when it '
                                        'changes by no more than the tolerance. The Convergence tab of Results lists '
                                        'it for every level. With a scattering-parameter stop switched on it may be '
                                        'None: the scattering parameters alone decide.'),
    'delta_s': ('Stop on scattering-parameter change', 'Models with ports: the refinement stops when no scattering '
                                                       'parameter changes by more than this from one level to the '
                                                       'next, at any computed frequency (largest change of any '
                                                       'entry), for example 0.02. Together with a derived value both '
                                                       'must settle. Off: only the derived value decides.'),
    'tolerance': ('Tolerance (relative)', 'Largest change of the watched derived value between two levels, relative '
                                          'to its value, at which it counts as converged; for example 0.001 for 0.1 %.'),
    'max_levels': ('Maximum number of refinements', 'Refinement levels after the first run on the model meshes. '
                                                    'Reaching it without convergence gives a warning.'),
    'growth': ('Cell count growth per level', 'Factor by which the number of cells or triangles grows from one level '
                                              'to the next, for example 1.7. Larger factors need fewer levels, but '
                                              'each level costs more.'),
    'meshes': ('Meshes', 'Meshes that are refined. With none ticked, every mesh the physics use is refined.'),
    'max_cells': ('Maximum number of cells', 'The refinement stops before a level whose meshes would have more cells '
                                             'or triangles than this in total. The memory of the computer always '
                                             'limits it too.'),
    'anisotropic': ('Refine x and y separately', 'Rectangular cells: make cells narrower only along the direction in '
                                                 'which the estimated error is largest, so a thin layer is refined '
                                                 'across it but not along it. Off: both directions alike.'),
    'keep_levels': ('Keep fields of every level', 'Keep the stored snapshots of every refinement level, not only those '
                                                  'of the last one, so the Field tab can show each level (their labels '
                                                  'start with the level).'),
}
_ADAPTATION_TIP = ('Repeats the study on finer and finer meshes until a derived value stops changing, and reports how it '
                   'converged (Results, Convergence tab).\n\n'
                   'The results shown are those of the last level. Keep adapted mesh in the Convergence tab adds its '
                   'mesh to the model.')
_MAX_SPIN_INT = 2_147_483_647   # largest value of a Qt spin box
_DEFAULT_DELTA_S = 0.02         # AdaptationSpec.delta_s when the scattering-parameter stop is switched on
_SOLVER_BACKEND = Param(
    'backend', 'choice', 'auto', label='Run on', choices=SOLVER_BACKENDS,
    choice_labels=(('auto', 'Automatic (graphics card)' if cupy_installed() else 'Automatic (processor)'),
                   ('gpu', 'Graphics card'), ('cpu', 'Processor')),
    help="Where every physics and solver runs: auto = gpu when cupy is installed, else cpu; cpu needs every physics "
         "to declare it (describe: each physics type's Backends line; validation names the others)",
    tip='Where the physics and their solvers run.\n\n'
        'Automatic uses the graphics card when its software (cupy) is installed, else the processor. The processor '
        'runs only some physics: the Add physics menu greys out the others and the check names any already in '
        'the model.')
_SOLVER_PRECISION = Param(
    'precision', 'choice', 'auto', label='Precision', choices=SOLVER_DEFAULT_PRECISIONS,
    choice_labels=(('auto', 'Each solver its own'),
                   *((name, text[0].upper() + text[1:]) for name, text in PRECISIONS.items())),
    help='Model-wide solver precision (describe SolverDefaultsSpec.precision)',
    tip='Number precision of every solver that offers it, for example double precision everywhere.\n\n'
        'A solver you added keeps the precision set in its own settings. Solvers without that precision keep '
        'their own, and the check lists them. Each solver its own: every solver uses its usual precision.')
_SUBPIXEL_SMOOTHING = Param(
    'subpixel_smoothing', 'bool', False, label='Smooth material interfaces',
    help='Anisotropic permittivity averaging at material interfaces (describe SolverDefaultsSpec.subpixel_smoothing)',
    tip='Averages the permittivity of the cells and faces a material boundary cuts, so curved and slanted '
        'boundaries are no longer staircased: resonances and modes converge faster with the mesh.\n\n'
        'Used by the 2D time-domain and frequency-domain electromagnetic physics (not in an optimization study); '
        'the other physics ignore it, and the check lists them.')
_CONFORMAL_BOUNDARIES = Param(
    'conformal_boundaries', 'bool', False, label='Follow curved walls',
    help='Curved walls at their drawn position (describe SolverDefaultsSpec.conformal_boundaries)',
    tip='Places curved and slanted walls where they are drawn instead of on the nearest cell edges, so resonances '
        'and flows converge faster with the mesh.\n\n'
        'Used by the perfect electric conductors of the 2D time-domain electromagnetic physics and of the waveguide '
        'cross-section modes, the solid walls of laminar flow, and in heat and the electric physics by held '
        'temperatures and voltages, insulating walls and the heat flux, cooling, current and charge on object '
        'boundaries; the other physics ignore it, and the check lists them.')
_SOLVERS_INTRO = ('Each physics hands its equations to a solver. Without solver nodes every physics uses its automatic '
                  'choice, shown in the Solver group of its settings. Add a solver to change the method or its '
                  'precision: it is assigned at once to every physics that can use it, and each physics can pick '
                  'another one in its own settings.')
_SELECTION_KIND_TIP = ('What the selection holds.\n\n'
                       '- Domain: areas.\n'
                       '- Boundary: outer edges or object outlines.\n'
                       '- Point: point objects.\n'
                       '- Line: line segments.\n'
                       '- Interface: the outline of objects seen from one side, for values read just inside or just '
                       'outside a material edge (derived values and line profiles).\n\n'
                       'Changing the kind drops entries that do not fit.')
_SELECTION_SIDE_TIP = ('Which side of the outline the field is read from.\n\n'
                       '- Inside: from the cells inside the objects.\n'
                       '- Outside: from the cells around them.\n\n'
                       'The value is extended from cells one and two cells away right up to the edge, so it never '
                       'mixes the two materials.')
_PHYSICS_EVERY_TIP = ('Time-dependent studies only: this physics takes one step every so many time steps of the '
                      'fastest physics.\n\n'
                      "Waves need 1. Heat coupled to waves typically uses a few hundred; leave the coupling's "
                      "'Transfer every' on Automatic.")
_COUPLING_EVERY_TIP = ('How often the field is passed on, in time steps of the fastest physics.\n\n'
                       'Automatic: each time the slower of the two physics takes a step.')
_COUPLING_ROLE_TIPS = {'source': 'Physics whose field is read.', 'target': 'Physics that receives the field.'}
_ENABLED_TIP = 'Unchecked: it stays in the model but is ignored by checks and runs.'
_PARAMETER_COLUMN_TIPS = (
    'Name used to refer to this value in any field of the model.\n\n'
    'Letters, digits and underscores, not starting with a digit.',
    'A number or an expression of other parameters, constants and functions, such as 550*nm.',
    'The evaluated value in base units: metres, seconds, kelvin and so on.',
    'Free text, such as the meaning and the unit.')
_NUMBER_WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')
_SELECTION_NOUNS = {'domain': 'area', 'boundary': 'edge', 'point': 'point', 'line': 'line'}
_COUPLINGS_INTRO = ('Couplings pass a result of one physics into another: for example, light absorbed in a metal '
                    'heats it, or a rise in temperature changes the refractive index.')


# ---- module helpers ----
def _study_adaptation(spec):
    """spec.study.adaptation; KeyError when the study has none (a refresher then rebuilds the form)."""
    if spec.study.adaptation is None:
        raise KeyError('the study has no mesh refinement')
    return spec.study.adaptation


def _sweep_form_values(sweep) -> dict:
    """Values of the sweep range form (bounds, points, spacing, custom values) of a SweepSpec."""
    return {param.name: getattr(sweep, param.name) for param in _SWEEP_FORM_PARAMS}


def _sweep_preview(sweep, parameters) -> str:
    """'n runs: v1, v2, ..., vn' of the sweep at the current parameter values, or why they do not evaluate."""
    points = sweep.point_values()
    if not points:
        return 'No sweep values yet.'
    try:
        swept_numbers = [evaluate_scalar(point, parameters) for point in points]
    except ExpressionError as exc:
        return f'Sweep values not evaluated: {error_message(exc)}'
    shown = [display_number(number) for number in swept_numbers]
    if len(shown) > _SWEEP_PREVIEW_VALUES:
        shown = shown[:_SWEEP_PREVIEW_VALUES - 1] + ['...', shown[-1]]
    return f"{len(swept_numbers)} run{'s' if len(swept_numbers) != 1 else ''}: " + ', '.join(shown)


def _adaptation_blocker(spec, registry) -> str:
    """Why mesh refinement cannot be switched on for the study of spec (validation's S7.7 rules), '' when it can."""
    try:
        study_type = registry.study_type(spec.study.type)
    except KeyError:
        return 'Choose a known study type first.'
    if not study_type.supports_adaptation:
        return f'The {study_type.label} study does not refine meshes.'
    if spec.study.sweep is not None:
        return 'Not available together with a parameter sweep.'
    if spec.study.estimation is not None:
        return 'Not available together with parameter estimation (refine the mesh first, then estimate on it).'
    if isinstance(spec.study.settings, dict) and spec.study.settings.get('parity_sectors') is True:
        return 'Not available together with parity sectors.'
    return ''


def _node_title(path):
    if not path:
        return 'Settings'
    if len(path) == 1:
        return _ROOT_TITLES.get(path[0], str(path[0]))
    return f"{_NODE_TITLES.get(path[0], str(path[0]))}: {' / '.join(map(str, path[1:]))}"


def _axis_params(params, axis):
    """Prism params whose labels / tips name the model axes of an extrusion along axis 'x' / 'y' (help unchanged);
    any other axis returns params as they are."""
    if axis not in ('x', 'y'):
        return params
    first, second = plane_axes(axis)
    names = {'u': first, 'v': second, 'axis': axis}
    plane_tip = _AXIS_PLANE_TIP.format(**names)
    relabelled = []
    for param in params:
        texts = _AXIS_PARAM_TEXTS.get(param.name)
        if texts is None:
            relabelled.append(param)
            continue
        label, tip = (text.format(**names) for text in texts)
        relabelled.append(replace(param, label=label, tip=f'{tip}\n\n{plane_tip}'))
    return tuple(relabelled)


def _feature_params(physics, feature_type, space=''):
    """feature_type.params with the units of the physics' space (Param.space_units) and a text 'channel' param turned
    into a drop-down of the physics' harmonic channels (unchanged without channels)."""
    params = tuple(param_in_space(param, space) for param in feature_type.params)
    channels = tuple(harmonic_channel_names(physics))
    if not channels:
        return params
    return tuple(replace(param, kind='choice', choices=channels,
                         default=param.default if param.default in channels else None)
                 if param.kind == 'str' and param.name == 'channel' else param for param in params)


def _count_words(count):
    """'one' to 'ten', digits above."""
    return _NUMBER_WORDS[count] if 0 <= count < len(_NUMBER_WORDS) else str(count)


def _slot_display(slot, meaning):
    """Short drop-down text of a source slot: its meaning up to the first ':', ';' or ' (', plus the slot name."""
    short = meaning
    for separator in (':', ';', ' ('):
        short = short.split(separator, 1)[0]
    short = short.strip().rstrip('.')
    return f'{short}  ({slot})' if short else slot


def _selection_hint(feature_type):
    """'Select one point.', 'Select one to four lines.', plus the boundary and uniform-mesh notes."""
    minimum, maximum = feature_type.min_entities, feature_type.max_entities
    if maximum == minimum:
        count, plural = _count_words(minimum), minimum != 1
    elif maximum is None:
        count, plural = f'at least {_count_words(minimum)}', minimum != 1
    else:
        count, plural = f'{_count_words(minimum)} to {_count_words(maximum)}', True
    nouns = [('line' if name == 'line' else GEOMETRY_KINDS[name].label.lower()) if name in GEOMETRY_KINDS
             else str(name) for name in feature_type.object_kinds]
    if not nouns:
        nouns = [_SELECTION_NOUNS.get(feature_type.selection_kind, str(feature_type.selection_kind))]
    what = ' or '.join(f'{noun}s' if plural else noun for noun in nouns)
    sentences = [f'Select {count} {what}.']
    if feature_type.selection_kind == 'boundary':
        if not feature_type.allow_outer_faces:
            sentences.append('Domain edges cannot be selected.')
        if not feature_type.allow_interior:
            sentences.append('Object outlines cannot be selected.')
    if feature_type.requires_uniform_mesh:
        sentences.append('The mesh becomes uniform while this feature is enabled.')
    return ' '.join(sentences)


class SettingsPanel(EstimationFormMixin, MeshFormMixin, MaterialFormMixin, ResultsFormMixin, QtWidgets.QWidget):
    """Form of document.current_node, refreshed in place after edits; a node selection, an 'all' change or a
    structural own edit triggers one deferred rebuild."""

    status_message = QtCore.Signal(str)   # message of a refused edit (status bar / Messages log)
    show_results_requested = QtCore.Signal()   # 'Show results' of the Results node's form
    hover_entities = QtCore.Signal(object, bool)   # (entities, fill domains) of a hovered selection entry, [] = none

    def __init__(self, document, registry, parent=None):
        super().__init__(parent)
        self._document = document
        self._registry = registry
        self._node_path = None
        self._contexts = []
        self._refreshers = []
        self._issues_label = None
        self._pending_rebuild = False
        self._pending_refresh = False
        self._timer_armed = False
        self._expanded_material_groups = set()   # physics type names whose '(not in the model)' group was opened
        self._expanded_details = set()           # type keys whose 'Technical details' group was opened
        self._mesh_store = None                  # mesh_preview.ElementMeshStore (element mesh forms: Build mesh)

        self._header = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        header_font = self._header.font()
        header_font.setBold(True)
        self._header.setFont(header_font)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._header)
        layout.addWidget(self._scroll, 1)
        self.setMinimumWidth(320)

        document.changed.connect(self._on_document_changed)
        # a new memory budget or a built element mesh: the estimates, the node's issues and the override follow
        document.issues_invalidated.connect(partial(self._schedule, False))
        document.node_selected.connect(self._on_node_selected)
        self._schedule(rebuild=True)

    # ---- public ----
    def set_mesh_store(self, store):
        """Element mesh previews (mesh_preview.ElementMeshStore): the element mesh forms' Build mesh group."""
        self._mesh_store = store
        store.changed.connect(self._on_mesh_store_changed)

    def _on_mesh_store_changed(self, mesh_name):
        if self._node_path == ('mesh', mesh_name):
            self._schedule(rebuild=False)

    def rebuild(self):
        """Recreate the form of document.current_node (old editors are signal-blocked before deletion)."""
        path = self._current_path()
        scroll_bar = self._scroll.verticalScrollBar()
        scroll_value = scroll_bar.value() if path == self._node_path else 0
        self.hover_entities.emit([], False)   # the old form's pickers are signal-blocked before they could
        self._discard_form()
        self._node_path = path
        self._contexts, self._refreshers, self._issues_label = [], [], None
        self._header.setText(_node_title(path))
        form = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(form)
        fills_height = False
        if path is None or not self._document.node_exists(path):
            layout.addWidget(hint_label('Select a node in the model tree.'))
        else:
            fills_height = bool(self._build_node(path, layout))
            self._issues_label = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
            layout.addWidget(self._issues_label)
            self._update_issues()
        if not fills_height:
            layout.addStretch(1)
        for picker in form.findChildren(SelectionPicker):
            picker.entities_hovered.connect(self.hover_entities)
        self._scroll.setWidget(form)
        if scroll_value:
            QtCore.QTimer.singleShot(0, lambda: scroll_bar.setValue(scroll_value))

    def refresh(self):
        """Update checks, visibility, evaluated values and issues of the current form without recreating it."""
        path = self._current_path()
        if path is None or path != self._node_path or not self._document.node_exists(path):
            self.rebuild()
            return
        for ctx in self._contexts:
            ctx.update_from_document()
        try:
            for refresher in self._refreshers:
                refresher()
        except KeyError:   # a node the form addresses by name is gone
            self.rebuild()
            return
        self._update_issues()

    # ---- scheduling ----
    def _on_document_changed(self, section, origin):
        """Refresh in place (refresh() rebuilds when the node changed); rebuild on 'all' or, for an external edit,
        on the model / parameters forms, which list spec contents."""
        path = self._current_path()
        self._schedule(rebuild=section == 'all' or (origin is not self and path in _LIST_BACKED_NODES)
                       or (bool(path) and path[0] == 'derived_plot')   # its curve list follows every edit
                       or (origin is not self and bool(path) and path[0] == 'mesh'))   # its Used by list

    def _on_node_selected(self, _path):
        self._schedule(rebuild=True)

    def _schedule(self, rebuild):
        """Coalesce rebuild / refresh requests into one deferred call (never rebuild inside a signal handler)."""
        if rebuild:
            self._pending_rebuild = True
        else:
            self._pending_refresh = True
        if not self._timer_armed:
            self._timer_armed = True
            QtCore.QTimer.singleShot(0, self._run_pending)

    def _run_pending(self):
        rebuild, refresh = self._pending_rebuild, self._pending_refresh
        self._timer_armed = self._pending_rebuild = self._pending_refresh = False
        if rebuild:
            self.rebuild()
        elif refresh:
            self.refresh()

    def _current_path(self):
        current = self._document.current_node
        return tuple(current) if current is not None else None

    def _discard_form(self):
        """Block every signal of the current form, then detach and delete it later (blocking first: detaching
        reparents it, and the focus-out of a half-typed editor would otherwise commit onto the changed model)."""
        old_form = self._scroll.widget()
        if old_form is None:
            return
        old_form.blockSignals(True)
        for child in old_form.findChildren(QtCore.QObject):
            child.blockSignals(True)
        self._scroll.takeWidget()
        old_form.hide()
        old_form.deleteLater()

    def _update_issues(self):
        if self._issues_label is None:
            return
        issues = [issue for issue in self._document.issues() if issue_node_path(issue) == self._node_path]
        self._issues_label.setVisible(bool(issues))
        self._issues_label.setText('<br>'.join(
            f'<span style="color:{_LEVEL_COLORS.get(issue.level, ERROR_COLOR)}">'
            f'<b>{html.escape(issue.level.capitalize())}:</b></span> {html.escape(issue.message)}'
            for issue in issues))

    # ---- edit plumbing ----
    def _report(self, message):
        self.status_message.emit(message)

    def _commit(self, section, apply, label, rebuild=False):
        """One undoable document.mutate(origin=self); a refused edit is reported and the form rebuilt."""
        try:
            changed = self._document.mutate(section, apply, label=label, origin=self)
        except (ValueError, KeyError, ExpressionError) as exc:
            self._report(f'{label}: {error_message(exc)}')
            self._schedule(rebuild=True)
            return False
        if changed and rebuild:
            self._schedule(rebuild=True)
        return changed

    def _document_op(self, operation, label):
        """Run a document node operation; True, or False after reporting a refused edit."""
        try:
            operation()
        except (ValueError, KeyError, ExpressionError) as exc:
            self._report(f'{label}: {error_message(exc)}')
            self._schedule(rebuild=True)
            return False
        return True

    def _context(self, **options):
        """FormContext refreshed with the form (options: expression_names, exclude_names)."""
        ctx = FormContext(self._document, **options)
        self._contexts.append(ctx)
        return ctx

    def _add_name_row(self, form, path):
        name_edit = NameEdit(path[-1])
        name_edit.value_committed.connect(_slot(self._rename, path))
        form.addRow('Name', name_edit)

    def _rename(self, path, new_name):
        if new_name == path[-1]:
            return
        if not self._document_op(lambda: self._document.rename_node(path, new_name), f'Rename {path[-1]}'):
            return
        new_path = path[:-1] + (new_name,)
        if self._current_path() != new_path and self._document.node_exists(new_path):
            self._document.select(new_path)

    def _set_enabled(self, path, checked):
        self._document_op(lambda: self._document.set_enabled(path, bool(checked)), f'Enable {path[-1]}')

    def _enabled_checkbox(self, path, enabled_of):
        """'Enabled' checkbox of a feature / coupling; enabled_of() reads the stored flag (also on refresh)."""
        checkbox = QtWidgets.QCheckBox('Enabled')
        checkbox.setToolTip(rich_tooltip(_ENABLED_TIP))
        checkbox.setChecked(enabled_of() is True)
        checkbox.clicked.connect(_slot(self._set_enabled, path))
        self._refreshers.append(lambda: checkbox.setChecked(enabled_of() is True))
        return checkbox

    def _expression_edit(self, param, value, ctx, on_commit, placeholder=''):
        """ExpressionEdit committing to on_commit(value), its check re-run on every refresh; placeholder: its grey text
        while empty (else the Param's own)."""
        editor = ExpressionEdit(param, value, ctx)
        if placeholder:
            editor.setPlaceholderText(placeholder)
        editor.value_committed.connect(on_commit)
        self._refreshers.append(editor.refresh_check)
        return editor

    def _add_unknown_keys(self, layout, params, values, what, section, mapping_of):
        """Group of stored keys that `params` does not declare, each with a Remove button; mapping_of(spec) looks
        the owning dict up by name inside the mutate."""
        known = {param.name for param in params}
        unknown_keys = [key for key in values if key not in known] if isinstance(values, dict) else []
        if not unknown_keys:
            return
        box = QtWidgets.QGroupBox(f'Unknown {what}s')
        box_form = growing_form(box)
        box_form.addRow(hint_label(f'{what.capitalize()}s this type does not know, for example from an older model '
                                   'file. Remove them: until then the model check reports an error.'))
        for key in unknown_keys:
            row = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            value_label = wrapped_label(value_text(values[key]), QtCore.Qt.TextFormat.PlainText)
            row_layout.addWidget(value_label, 1)
            row_layout.addWidget(_remove_button(partial(self._remove_stored_key, section, mapping_of, key, what)))
            box_form.addRow(str(key), row)
        layout.addWidget(box)

    def _remove_stored_key(self, section, mapping_of, key, what):
        def apply(spec):
            mapping_of(spec).pop(key, None)
        self._commit(section, apply, f'Remove {what} {key}', rebuild=True)

    def _add_param_group(self, layout, title, params, ctx, section, mapping_of, label_prefix, what=None,
                         rebuild_keys=(), disabled_choices=None):
        """Titled ParamForm over the dict mapping_of(spec) (looked up by name on each commit / refresh); with
        `what`, also the group of stored keys `params` does not declare; an edit of a rebuild_keys param rebuilds;
        disabled_choices {param name: {choice: reason}} greys choices out."""
        values = mapping_of(self._document.spec)
        if params:
            key_labels = {param.name: param.label or param.name for param in params}   # Undo texts: the form labels
            param_form = ParamForm(params, values, ctx, partial(self._set_item, section, mapping_of, label_prefix,
                                                                rebuild_keys=rebuild_keys, key_labels=key_labels),
                                   disabled_choices=disabled_choices)
            layout.addWidget(_group(title, param_form))
            self._refreshers.append(lambda: param_form.refresh(mapping_of(self._document.spec)))
        if what is not None:
            self._add_unknown_keys(layout, params, values, what, section, mapping_of)

    def _type_adder_row(self, title_text, type_info, operation):
        """Row of a coupling / solver type to add: the title, an Add button running the document operation (Undo text
        'Add <type label>') and the type's summary (else description) below."""
        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QGridLayout(row)
        row_layout.setContentsMargins(0, 6, 0, 0)
        title = QtWidgets.QLabel(title_text)
        title.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        add_button = QtWidgets.QPushButton('Add')
        _on_click(add_button, partial(self._document_op, operation, f'Add {type_info.label}'))
        row_layout.addWidget(title, 0, 0)
        row_layout.addWidget(add_button, 0, 1, QtCore.Qt.AlignmentFlag.AlignTop)
        summary = type_info.summary or type_info.description
        if summary:
            row_layout.addWidget(hint_label(summary), 1, 0, 1, 2)
        row_layout.setColumnStretch(0, 1)
        return row

    def _add_summary(self, layout, type_info):
        """Grey GUI summary of a physics / feature / coupling / study type (its description when it has none)."""
        text = type_info.summary or type_info.description
        if text:
            layout.addWidget(hint_label(text))

    def _add_technical_details(self, layout, details_key, type_info):
        """Collapsed 'Technical details' group with the full description (only when a summary is shown instead);
        its open state is remembered per details_key for the session."""
        if not (type_info.summary and type_info.description):
            return
        group_widget, body = _collapsible_group('Technical details', details_key in self._expanded_details,
                                                _slot(self._set_details_expanded, details_key))
        details = hint_label(type_info.description)
        details.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        QtWidgets.QVBoxLayout(body).addWidget(details)
        layout.addWidget(group_widget)

    def _set_details_expanded(self, details_key, expanded):
        if expanded:
            self._expanded_details.add(details_key)
        else:
            self._expanded_details.discard(details_key)

    def _set_item(self, section, mapping_of, label_prefix, key, value, rebuild_keys=(), key_labels=None):
        """Store value under key; the Undo text names the form label of key (key_labels), else the key."""
        def apply(spec):
            mapping_of(spec)[key] = value
        key_text = (key_labels or {}).get(key, key)
        self._commit(section, apply, f'Set {label_prefix}: {key_text}', rebuild=key in rebuild_keys)

    # ---- builders: (path, layout) -> True when the form fills the height itself ----
    def _build_node(self, path, layout):
        builders = {
            'model': self._build_model, 'parameters': self._build_parameters, 'geometry': self._build_geometry,
            'selections': self._build_selections_root, 'selection': self._build_selection,
            'materials': self._build_materials_root, 'material': self._build_material,
            'physics': self._build_physics, 'feature': self._build_feature,
            'couplings': self._build_couplings_root, 'coupling': self._build_coupling,
            'meshes': self._build_meshes_root, 'mesh': self._build_mesh,
            'solvers': self._build_solvers_root, 'solver': self._build_solver,
            'study': self._build_study, 'estimation': self._build_estimation, 'results': self._build_results_root,
            'derived_values': self._build_derived_values_root, 'derived': self._build_derived,
            'analytic_curves': self._build_analytic_curves_root, 'curve': self._build_curve,
            'derived_curve': self._build_derived_curve, 'derived_curves': self._build_derived_curves_root,
            'derived_plot': self._build_derived_plot,
            'computed_results': self._build_computed_results,
        }
        builder = builders.get(path[0])
        if builder is None:
            layout.addWidget(hint_label(f'No settings for {path}.'))
            return False
        return builder(path, layout)

    def _build_model(self, path, layout):
        spec = self._document.spec
        form = _form_layout(layout)
        title_edit = CommitLineEdit(str(spec.title))
        title_edit.value_committed.connect(self._set_title)
        form.addRow(tip_label('Title', 'Free-text name of the model. It does not affect the simulation.'), title_edit)
        description_edit = MarkdownTextEdit(spec.description or '', 'What the model shows and how to read its results')
        description_edit.setToolTip('Free text saved with the model, shown formatted as Markdown (headings, **bold**, '
                                    'lists, tables). Double-click to edit. It does not affect the simulation.')
        description_edit.value_committed.connect(self._set_description)
        form.addRow('Description', description_edit)
        counts = ((len(spec.parameters), 'parameter'), (len(spec.geometry), 'geometry object'),
                  (len(spec.selections), 'selection'), (len(spec.materials), 'material'),
                  (len(spec.physics), 'physics'), (len(spec.couplings), 'coupling'),
                  (len(spec.derived_values), 'derived value'))
        layout.addWidget(hint_label(', '.join(f"{count} {noun}{'' if count == 1 or noun == 'physics' else 's'}"
                                              for count, noun in counts)))

    def _build_parameters(self, path, layout):
        spec = self._document.spec
        table = QtWidgets.QTableWidget(len(spec.parameters), 4)
        table.setHorizontalHeaderLabels(['Name', 'Expression', 'Value', 'Description'])
        for column, tip in enumerate(_PARAMETER_COLUMN_TIPS):
            table.horizontalHeaderItem(column).setToolTip(rich_tooltip(tip))
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setStretchLastSection(True)
        for row, parameter in enumerate(spec.parameters):
            name_item = QtWidgets.QTableWidgetItem(str(parameter.name))
            name_item.setData(QtCore.Qt.ItemDataRole.UserRole, parameter.name)
            table.setItem(row, 0, name_item)
            table.setItem(row, 1, QtWidgets.QTableWidgetItem(value_text(parameter.expression)))
            value_item = QtWidgets.QTableWidgetItem()
            value_item.setFlags(value_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            table.setItem(row, 2, value_item)
            table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(parameter.description)))
        self._update_parameter_values(table)
        table.resizeColumnsToContents()
        table.itemChanged.connect(_slot(self._on_parameter_item_changed, table))
        self._refreshers.append(partial(self._update_parameter_values, table))
        layout.addWidget(table, 1)

        add_button = QtWidgets.QPushButton('Add parameter')
        _on_click(add_button, lambda: self._document_op(self._document.add_parameter, 'Add parameter'))
        remove_button = QtWidgets.QPushButton('Remove selected')
        _on_click(remove_button, partial(self._remove_parameters, table))
        layout.addLayout(_button_row(add_button, remove_button))
        expression_hint = hint_label(
            'Double-click a cell to edit it.\n\n'
            'A value can be a number or an expression of other parameters, units such as nm or fs, physical '
            'constants and functions such as sine or square root. Hover over this text for the full list.')
        expression_hint.setToolTip(rich_tooltip(
            'Constants and units:\n' + '\n'.join(f'- {name}: {meaning}'
                                                 for name, meaning in CONSTANT_DESCRIPTIONS.items()),
            'Functions:\n' + '\n'.join(f'- {FUNCTION_DESCRIPTIONS[name]}' for name in sorted(FUNCTION_DESCRIPTIONS)),
            'Complex numbers: write the imaginary unit as 1j (for example 2 + 3j). Steps inside an expression may be '
            'complex, but the value itself must be real: take re(...), im(...), abs(...) or arg(...) of it.'))
        layout.addWidget(expression_hint)
        return True

    def _build_geometry(self, path, layout):
        if len(path) == 1:
            self._build_domain(layout)
        else:
            self._build_geometry_object(path, layout)

    def _build_domain(self, layout):
        ctx = self._context()
        size_form = ParamForm(_DOMAIN_PARAMS, self._domain_values(), ctx, self._set_domain_size)
        layout.addWidget(_group('Domain size', size_form))
        self._refreshers.append(lambda: size_form.refresh(self._domain_values()))
        layout.addWidget(hint_label('Add geometry objects by drawing them on the canvas, or right-click Geometry in '
                                    'the model tree.'))

    def _build_geometry_object(self, path, layout):
        name = path[1]
        spec = self._document.spec
        geometry_object = spec.geometry_object(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        kind = GEOMETRY_KINDS.get(geometry_object.kind)
        form.addRow('Kind', QtWidgets.QLabel(kind.label if kind is not None else str(geometry_object.kind)))
        if kind is None:
            layout.addWidget(error_label(f'Unknown geometry kind {geometry_object.kind!r}; valid: '
                                         + ', '.join(GEOMETRY_KINDS)))
            return
        non_domain = {other.name for other in spec.geometry
                      if other.kind not in GEOMETRY_KINDS or GEOMETRY_KINDS[other.kind].entity_kind != 'domain'}
        object_params = geometry_object.params if isinstance(geometry_object.params, dict) else {}
        shown_params = tuple(param for param in kind.params   # 2D models: z params only while set (to clear them)
                             if spec.is_3d or param.name not in Z_PARAM_NAMES
                             or object_params.get(param.name) is not None)
        axis = object_params.get('axis') if spec.is_3d and geometry_object.kind in PRISM_KINDS else None
        self._add_param_group(layout, 'Parameters', _axis_params(shown_params, axis),
                              self._context(exclude_names={name} | non_domain), 'geometry',
                              lambda spec: spec.geometry_object(name).params, name, rebuild_keys=('axis',))
        if axis in ('x', 'y'):
            first, second = plane_axes(axis)
            layout.addWidget(hint_label(f'Extruded along {axis}: the shape is drawn in the {first}-{second} plane '
                                        '(the labels above name those axes). Edit it here; the canvas shows it but '
                                        'cannot drag it.'))
        elif geometry_object.kind in DRAGGABLE_KINDS:   # not composites, not the 3D box / cylinder / sphere
            layout.addWidget(hint_label('You can also drag the object on the canvas while it is selected here. '
                                        'Objects placed with expressions cannot be dragged.'))

    def _build_selections_root(self, path, layout):
        layout.addWidget(hint_label('A selection is a named group of areas, edges, points or lines. Sources, '
                                    'materials and results can all use the same selection, so a change in one place '
                                    'updates them all.'))
        buttons = []
        for kind in SELECTION_KINDS:
            button = QtWidgets.QPushButton(f'Add {kind} selection')
            _on_click(button, partial(self._add_selection, kind))
            buttons.append(button)
        layout.addLayout(_button_row(*buttons))

    def _build_selection(self, path, layout):
        name = path[1]
        spec = self._document.spec
        selection = spec.selection(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        kind_texts = dict(SELECTION_KIND_LABELS)
        kind_combo = ValueComboBox([(kind, kind_texts.get(kind, kind)) for kind in SELECTION_KINDS], selection.kind,
                                   _SELECTION_KIND_TIP)
        kind_combo.value_committed.connect(_slot(self._set_selection_kind, name))
        form.addRow(tip_label('Kind', _SELECTION_KIND_TIP), kind_combo)
        if selection.kind not in SELECTION_KINDS:
            layout.addWidget(error_label(f'Unknown selection kind {selection.kind!r}; choose one above.'))
            return
        if selection.kind == 'interface':
            side_combo = ValueComboBox([('inside', 'Inside the objects'), ('outside', 'Outside the objects')],
                                       selection.side, _SELECTION_SIDE_TIP)
            side_combo.value_committed.connect(_slot(self._set_selection_side, name))
            form.addRow(tip_label('Side', _SELECTION_SIDE_TIP), side_combo)
        picker = SelectionPicker(spec, selection.kind, selection.entities,
                                 _slot(self._set_selection_entities, name), exclude=(name,))
        layout.addWidget(_group('Entities', picker))
        self._refreshers.append(lambda: picker.set_selected(self._document.spec.selection(name).entities))

    def _build_physics(self, path, layout):
        name = path[1]
        physics = self._document.spec.physics_by_name(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            physics_type = self._registry.physics_type(physics.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(physics.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        form.addRow('Type', QtWidgets.QLabel(physics_type.label))
        form.addRow(tip_label('Mesh', _PHYSICS_MESH_TIP), self._physics_mesh_row(name))
        every = IntSpinBox(1, _MAX_EVERY, physics.every, help_text=_PHYSICS_EVERY_TIP)
        every.value_committed.connect(_slot(self._set_physics_every, name))
        self._refreshers.append(lambda: every.refresh_value(self._document.spec.physics_by_name(name).every))
        form.addRow(tip_label('Step every [time steps]', _PHYSICS_EVERY_TIP), every)
        self._add_summary(layout, physics_type)
        study_labels = [self._study_label(study_name) for study_name in physics_type.supported_studies]
        layout.addWidget(hint_label('Works with the study types: ' + (', '.join(study_labels) or 'none') + '.'))
        self._add_param_group(layout, 'Settings', self._shown_physics_settings(physics, physics_type),
                              self._context(), 'physics', lambda spec: spec.physics_by_name(name).settings, name,
                              what='setting')
        self._add_solver_group(layout, name, physics_type)
        self._add_technical_details(layout, f'physics:{physics_type.name}', physics_type)

    def _shown_physics_settings(self, physics, physics_type):
        """Settings Params of the physics form: element-mesh-only settings (FEM 'discretization') only on a triangle /
        tetrahedron mesh, elsewhere only while stored (to clear them); in a 3D model the face names of settings shared
        with 2D read as 3D faces (forms.face_labels_3d)."""
        spec = self._document.spec
        try:
            on_elements = spec.mesh_of(physics).kind in FREE_MESH_KINDS
        except KeyError:   # unknown mesh name: the validation names it; show everything
            on_elements = True
        stored = physics.settings if isinstance(physics.settings, dict) else {}
        shown = tuple(param for param in physics_type.settings
                      if on_elements or param.name not in _ELEMENT_MESH_SETTINGS or param.name in stored)
        return tuple(face_labels_3d(param) for param in shown) if spec.is_3d else shown

    def _physics_mesh_row(self, physics_name):
        """Mesh combo of a physics (the model's meshes, then 'New mesh for this physics') beside a swatch in the
        chosen mesh's colour; both follow edits made elsewhere."""
        spec = self._document.spec
        entries = [(mesh.name,
                    f'{mesh.name}  ({mesh_summary_text(mesh, self._document.mesh_estimate(mesh.name)[0])})')
                   for mesh in spec.meshes]
        entries.append((_NEW_MESH_ENTRY, 'New mesh for this physics…'))
        tips = {_NEW_MESH_ENTRY: 'Add an automatic mesh sized for this physics alone and move the physics onto it.'}
        combo = ValueComboBox(entries, self._physics_mesh_value(physics_name), _PHYSICS_MESH_TIP, item_tips=tips)
        combo.value_committed.connect(_slot(self._set_physics_mesh, physics_name))
        swatch = QtWidgets.QLabel()
        swatch.setTextFormat(QtCore.Qt.TextFormat.RichText)

        def refresh():
            value = self._physics_mesh_value(physics_name)
            combo.set_value(value)
            swatch.setText(mesh_swatch_html(mesh_color(self._document.spec, value)))
        refresh()
        self._refreshers.append(refresh)
        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(swatch)
        row_layout.addWidget(combo, 1)
        return row

    def _physics_mesh_value(self, physics_name):
        """Name of the mesh the physics runs on; its stored (unknown) name when that does not resolve."""
        spec = self._document.spec
        return physics_mesh_name(spec, physics_name) or spec.physics_by_name(physics_name).mesh

    def _set_physics_mesh(self, physics_name, value):
        if value == _NEW_MESH_ENTRY:
            self._document_op(lambda: self._document.add_mesh(TENSOR_MESH, physics_name),
                              f'New mesh for {physics_name}')
            return
        if self._document_op(lambda: self._document.set_physics_mesh(physics_name, value), f'Set {physics_name} mesh'):
            self._schedule(rebuild=True)   # triangle-only settings follow the mesh kind

    def _add_solver_group(self, layout, physics_name, physics_type):
        """'Solver' group: one combo per role the physics uses in the current study (Automatic, then the solver nodes
        filling that role; misfits disabled with the reason); none for a type without solver roles."""
        if not physics_type.solver_roles:
            return
        spec = self._document.spec
        study = spec.study.type
        box = QtWidgets.QGroupBox('Solver')
        form = growing_form(box)
        for role, solver_role in physics_type.solver_roles.items():
            if not solver_role.used_in(study):
                continue
            entries, tips, disabled = self._solver_entries(spec, physics_type, role, solver_role,
                                                           solver_grid(spec, spec.physics_by_name(physics_name)))
            combo = ValueComboBox(entries, self._assigned_solver(physics_name, role),
                                  f'Solver for the {SOLVER_ROLES[role].lower()} of this physics.', item_tips=tips,
                                  disabled=disabled)
            combo.value_committed.connect(partial(self._set_physics_solver, physics_name, role))
            self._refreshers.append(lambda combo=combo, role=role:
                                    combo.set_value(self._assigned_solver(physics_name, role)))
            form.addRow(tip_label(SOLVER_ROLES[role], f'How this physics solves its {SOLVER_ROLES[role].lower()}.'),
                        combo)
        if form.rowCount() == 0:
            form.addRow(hint_label('This physics has no solver to choose in the current study.'))
        layout.addWidget(box)

    def _solver_entries(self, spec, physics_type, role, solver_role, grid):
        """(entries, item tips, disabled reasons) of a physics' role combo on its solver grid kind: Automatic, then the
        solver nodes whose type fills the role (misfits and nodes set to a back end this machine cannot run disabled
        with the reason)."""
        backend = solver_backend(spec)
        automatic_label, automatic_tip = self._automatic_solver_text(solver_role, backend, grid, spec.study.type)
        automatic_tip += ('\n\nUses the default solver settings and the precision chosen under Solvers; add a solver '
                          'under Solvers to change them, then choose it here.')
        entries, tips, disabled = [(None, f'Automatic ({automatic_label})')], {None: automatic_tip}, {}
        for node in spec.solvers:
            try:
                solver_type = self._registry.solver_type(node.type)
            except KeyError:
                continue
            if role not in solver_type.roles:
                continue
            entries.append((node.name, f'{node.name}  ({solver_type.label})'))
            tips[node.name] = solver_type.summary or solver_type.description
            settings = node.settings if isinstance(node.settings, dict) else {}
            values = fill_defaults(solver_type.params,
                                   with_node_precision(spec, solver_type, settings, solver_role, backend, grid,
                                                       spec.study.type))
            reason = (solver_misfit(solver_type, values, physics_type, role, spec.study.type, backend, grid)
                      or unavailable_reason(solver_type, values, backend) if backend in ('gpu', 'cpu') else '')
            if reason:
                disabled[node.name] = reason
        return entries, tips, disabled

    def _automatic_solver_text(self, solver_role, backend, grid, study):
        """(label, tip) of a role's Automatic solver on this machine: the type label plus, for a direct solver, the back
        end its 'auto' setting runs as here (schema.expected_auto_choice)."""
        type_name, settings = solver_role.automatic(backend, grid, study)
        try:
            solver_type = self._registry.solver_type(type_name)
        except KeyError:
            return str(type_name), ''
        label, tip = solver_type.label, solver_type.summary or solver_type.description
        if backend not in ('gpu', 'cpu'):
            return label, tip
        expected = expected_auto_choice(fill_defaults(solver_type.params, settings), solver_role, backend, grid)
        if expected is not None:
            key, value = expected
            param = next((param for param in solver_type.params if param.name == key), None)
            choice_text = dict(param.choice_labels).get(value, value) if param is not None else value
            label = f'{label}: {choice_text}'
            tip += f'\n\nOn this computer it runs as: {choice_text}.'
        return label, tip

    def _assigned_solver(self, physics_name, role):
        """Solver node assigned to a role of a physics (None = Automatic)."""
        solvers = self._document.spec.physics_by_name(physics_name).solvers
        return (solvers.get(role) or None) if isinstance(solvers, dict) else None

    def _set_physics_solver(self, physics_name, role, solver_name):
        self._document_op(lambda: self._document.set_physics_solver(physics_name, role, solver_name),
                          f'Set {physics_name} solver')

    def _study_label(self, study_name):
        """Label of a registered study type, else its name."""
        try:
            return self._registry.study_type(study_name).label
        except KeyError:
            return str(study_name)

    def _build_feature(self, path, layout):
        physics_name, feature_name = path[1], path[2]
        spec = self._document.spec
        physics = spec.physics_by_name(physics_name)
        feature = physics.feature(feature_name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            physics_type = self._registry.physics_type(physics.type)
            feature_type = physics_type.feature_type(feature.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(feature.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        space = instance_space(physics_type, fill_defaults(physics_type.settings, physics.settings), spec.is_3d)
        form.addRow('Type', QtWidgets.QLabel(f"{feature_type.label}  ({feature_type.category.replace('_', ' ')})"))
        form.addRow('', self._enabled_checkbox(
            path, lambda: self._document.spec.physics_by_name(physics_name).feature(feature_name).enabled))
        self._add_summary(layout, feature_type)
        if feature_precision_note(feature_type):
            layout.addWidget(hint_label(feature_precision_note(feature_type)))
        self._add_param_group(layout, 'Parameters', _feature_params(physics, feature_type, space), self._context(),
                              'physics',
                              lambda spec: spec.physics_by_name(physics_name).feature(feature_name).params,
                              feature_name, what='parameter')
        if feature_type.selection_kind is not None:
            picker = SelectionPicker(spec, feature_type.selection_kind, feature.selection,
                                     _slot(self._set_feature_selection, physics_name, feature_name),
                                     allow_outer_faces=feature_type.allow_outer_faces,
                                     allow_interior=feature_type.allow_interior,
                                     object_kinds=feature_type.object_kinds,
                                     max_entities=feature_type.max_entities)
            layout.addWidget(_group('Selection', hint_label(_selection_hint(feature_type)), picker))
            self._refreshers.append(lambda: picker.set_selected(
                self._document.spec.physics_by_name(physics_name).feature(feature_name).selection))
        self._add_technical_details(layout, f'feature:{physics.type}:{feature_type.name}', feature_type)

    def _build_couplings_root(self, path, layout):
        """Intro, then one row (label, summary, Add button) per coupling type and physics pair that fits the model."""
        spec = self._document.spec
        layout.addWidget(hint_label(_COUPLINGS_INTRO))
        candidates = coupling_candidates(spec, self._registry)
        for coupling_type, pairs in candidates:
            for source, target in pairs:
                layout.addWidget(self._type_adder_row(
                    f'{coupling_type.label}  ({source} → {target})', coupling_type,
                    partial(self._document.add_coupling, coupling_type.name, source, target)))
        if candidates:
            return
        if not spec.physics:
            layout.addWidget(hint_label('A coupling needs two physics, such as a wave physics and a heat physics. Add '
                                        'them first: right-click Model in the model tree and choose Add physics.'))
        elif len(spec.physics) == 1:
            layout.addWidget(hint_label('A coupling needs two physics, such as a wave physics and a heat physics. Add '
                                        'a second physics first: right-click Model in the model tree and choose Add '
                                        'physics.'))
        else:
            layout.addWidget(hint_label('None of the couplings fits the physics in this model.'))

    def _build_coupling(self, path, layout):
        name = path[1]
        spec = self._document.spec
        coupling = spec.coupling(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            coupling_type = self._registry.coupling_type(coupling.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(coupling.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        form.addRow('Type', QtWidgets.QLabel(coupling_type.label))
        for role, row_label in (('source', 'Source'), ('target', 'Target')):
            combo = ValueComboBox(self._physics_entries(spec, coupling_type, role), getattr(coupling, role),
                                  _COUPLING_ROLE_TIPS[role])
            combo.value_committed.connect(_slot(self._set_coupling_attribute, name, role))
            self._refreshers.append(lambda combo=combo, role=role:   # entries stay (a physics change rebuilds)
                                    combo.set_value(getattr(self._document.spec.coupling(name), role)))
            form.addRow(tip_label(row_label, _COUPLING_ROLE_TIPS[role]), combo)
        if several_meshes(spec):
            meshes_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)

            def refresh_meshes():
                current = self._document.spec
                meshes_label.setText(coupling_mesh_text(current, self._registry, current.coupling(name)) or '–')
            refresh_meshes()
            self._refreshers.append(refresh_meshes)
            form.addRow(tip_label('Meshes', 'Meshes of the source and the target physics. Across two meshes the '
                                             'coupling carries its field (interpolated) or its source density '
                                             '(conservative: the total is kept) from one mesh to the other.'),
                        meshes_label)
        every = IntSpinBox(0, _MAX_EVERY, coupling.every, special_text='Automatic', help_text=_COUPLING_EVERY_TIP)
        every.value_committed.connect(_slot(self._set_coupling_attribute, name, 'every'))
        self._refreshers.append(lambda: every.refresh_value(self._document.spec.coupling(name).every))
        form.addRow(tip_label('Transfer every [time steps]', _COUPLING_EVERY_TIP), every)
        form.addRow('', self._enabled_checkbox(path, lambda: self._document.spec.coupling(name).enabled))
        self._add_summary(layout, coupling_type)
        self._add_param_group(layout, 'Parameters', self._coupling_params(spec, coupling, coupling_type),
                              self._context(expression_names=('value',)), 'couplings',
                              lambda spec: spec.coupling(name).params, name, what='parameter')
        self._add_technical_details(layout, f'coupling:{coupling_type.name}', coupling_type)

    def _physics_type_named(self, spec, physics_name):
        """Registered PhysicsType of the physics called physics_name, or None."""
        try:
            return self._registry.physics_type(spec.physics_by_name(physics_name).type)
        except KeyError:
            return None

    def _coupling_params(self, spec, coupling, coupling_type):
        """coupling_type.params with the text params 'source_field' / 'target_slot' turned into drop-downs of the
        source physics' state fields / the target physics' source slots (unchanged when there are none)."""
        params = []
        for param in coupling_type.params:
            entries = ()   # (value, drop-down text, tip list line)
            if param.kind == 'str' and param.name == 'source_field':
                physics_type = self._physics_type_named(spec, coupling.source)
                if physics_type is not None:
                    entries = tuple((info.name, f'{info.label}  ({info.name})',
                                     f'{info.label}  ({info.name})' + (f' [{info.unit}]' if info.unit else ''))
                                    for info in physics_type.state_fields)
            elif param.kind == 'str' and param.name == 'target_slot':
                physics_type = self._physics_type_named(spec, coupling.target)
                if physics_type is not None:
                    entries = tuple((slot, _slot_display(slot, meaning),
                                     _slot_display(slot, meaning) + (f' [{unit}]' if unit not in ('', '1') else ''))
                                    for slot, (unit, meaning) in physics_type.source_slots.items())
            if entries:
                choices = tuple(value for value, _text, _line in entries)
                param = replace(param, kind='choice', choices=choices,
                                default=param.default if param.default in choices else None,
                                choice_labels=tuple((value, text) for value, text, _line in entries),
                                tip=(param.tip or param.help) + '\n\n'
                                    + '\n'.join(f'- {line}' for _value, _text, line in entries))
            params.append(param)
        return tuple(params)

    def _physics_entries(self, spec, coupling_type, role):
        """(name, label) of the physics in the spec whose type the coupling type accepts in `role`."""
        entries = []
        for physics in spec.physics:
            if not coupling_type_accepts(coupling_type, role, physics.type):
                continue
            try:
                type_label = self._registry.physics_type(physics.type).label
            except KeyError:
                type_label = str(physics.type)
            entries.append((physics.name, f'{physics.name}  ({type_label})'))
        return entries

    def _build_solvers_root(self, path, layout):
        """solver_defaults (backend), the solver each physics role uses now, and one Add row per fitting type."""
        spec = self._document.spec
        layout.addWidget(hint_label(_SOLVERS_INTRO))
        def default_values():
            defaults = self._document.spec.solver_defaults
            return {'backend': defaults.backend, 'precision': defaults.precision,
                    'subpixel_smoothing': defaults.subpixel_smoothing,
                    'conformal_boundaries': defaults.conformal_boundaries}
        defaults_form = ParamForm((_SOLVER_BACKEND, _SOLVER_PRECISION, _SUBPIXEL_SMOOTHING, _CONFORMAL_BOUNDARIES),
                                  default_values(),
                                  self._context(),
                                  self._set_solver_default)
        layout.addWidget(_group('Defaults', defaults_form))
        self._refreshers.append(lambda: defaults_form.refresh(default_values()))
        lines = []
        for physics, physics_type in known_physics(spec, self._registry):
            for role, solver_role in physics_type.solver_roles.items():
                if solver_role.used_in(spec.study.type):
                    node = self._assigned_solver(physics.name, role)
                    lines.append(f'{physics.name}, {SOLVER_ROLES[role].lower()}: '
                                 + (node or 'Automatic ({})'.format(self._automatic_solver_text(
                                     solver_role, solver_backend(spec), solver_grid(spec, physics),
                                     spec.study.type)[0])))
        layout.addWidget(_group('In use', hint_label('\n'.join(lines) if lines else
                                                     'No physics of this model has a solver to choose in the current '
                                                     'study.')))
        flow_button = QtWidgets.QPushButton('Show solve flow…')
        flow_button.setToolTip(rich_tooltip(
            'A flow chart of every step of a run of this model: meshes, materials, the solver each physics uses '
            'and why, the physics, couplings, the study loop and the results.',
            'Each step shows its estimated memory and run time; click a step to see the items and what they are '
            'computed from.'))
        _on_click(flow_button, lambda: show_solve_flow(self._document, self))
        flow_row = QtWidgets.QHBoxLayout()
        flow_row.addWidget(flow_button)
        flow_row.addStretch(1)
        layout.addLayout(flow_row)
        add_box = QtWidgets.QGroupBox('Add a solver')
        add_layout = QtWidgets.QVBoxLayout(add_box)
        fitting = [(role, solver_type) for role, solver_type, reason in solver_candidates(spec, self._registry)
                   if not reason]
        for role, solver_type in fitting:
            add_layout.addWidget(self._type_adder_row(
                f'{solver_type.label}  ({SOLVER_ROLES[role].lower()})', solver_type,
                partial(self._document.add_solver, solver_type.name)))
        if not fitting:
            add_layout.addWidget(hint_label('No solver type fits the physics of this model in the current study.'))
        layout.addWidget(add_box)

    def _build_solver(self, path, layout):
        name = path[1]
        solver = self._document.spec.solver(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        try:
            solver_type = self._registry.solver_type(solver.type)
        except KeyError as exc:
            form.addRow('Type', QtWidgets.QLabel(str(solver.type)))
            layout.addWidget(error_label(error_message(exc)))
            return
        form.addRow('Type', QtWidgets.QLabel(solver_type.label))
        used_by = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        used_by.setToolTip(rich_tooltip('Physics roles this solver fills. Assign it in the Solver group of a '
                                        "physics' settings."))

        def show_users():
            users = solver_users(self._document.spec, name)
            used_by.setText(', '.join(f'{physics} ({SOLVER_ROLES.get(role, role).lower()})' for physics, role in users)
                            or 'nothing yet: pick it in the Solver group of a physics')
        show_users()
        self._refreshers.append(show_users)
        form.addRow('Used by', used_by)
        self._add_summary(layout, solver_type)
        backend = solver_backend(self._document.spec)
        unavailable = (solver_type.unavailable_choices(backend)
                       if solver_type.unavailable_choices is not None and backend in ('gpu', 'cpu') else None)
        self._add_param_group(layout, 'Settings', solver_type.params, self._context(), 'solvers',
                              lambda spec: spec.solver(name).settings, name, what='setting',
                              disabled_choices=unavailable)
        self._add_technical_details(layout, f'solver:{solver_type.name}', solver_type)

    def _build_study(self, path, layout):
        spec = self._document.spec
        study = spec.study
        form = _form_layout(layout)
        study_types = self._registry.study_types()
        type_combo = ValueComboBox([(study_type.name, study_type.label) for study_type in study_types], study.type,
                                   'Settings that the new study type does not use are dropped',
                                   item_tips={study_type.name: study_type.summary or study_type.description
                                              for study_type in study_types})
        type_combo.value_committed.connect(self._set_study_type)
        form.addRow('Study type', type_combo)
        try:
            study_type = self._registry.study_type(study.type)
        except KeyError as exc:
            study_type = None
            layout.addWidget(error_label(error_message(exc)))
        else:
            self._add_summary(layout, study_type)
            self._add_param_group(layout, 'Settings', study_type.params, self._context(), 'study',
                                  lambda spec: spec.study.settings, 'study', what='setting')
        self._add_stored_fields(layout, spec)
        if spec.is_3d or spec.study.stored_cuts:   # 2D: shown only while set, to clear them
            self._add_stored_cuts(layout, spec)
        self._add_sweep(layout, spec)
        self._add_adaptation(layout, spec)
        self._add_estimation_group(layout, spec)
        if study_type is not None:
            self._add_technical_details(layout, f'study:{study_type.name}', study_type)

    def _add_stored_fields(self, layout, spec):
        entries = []
        for physics, physics_type in known_physics(spec, self._registry):
            for info in physics_type.output_fields:
                if not info.available_in(spec.study.type):
                    continue   # e.g. harmonic FDTD phasors exist only in a frequency_domain study
                key = f'{physics.name}.{info.name}'
                label = f'{physics.name}: {info.label}' + ('  (main field)' if info.primary else '')
                entries.append((key, label, key + (f'\nunit: {info.unit}' if info.unit else '')))
        stored = CheckList(entries, spec.study.stored_fields)
        stored.value_committed.connect(self._set_stored_fields)
        self._refreshers.append(lambda: stored.set_value(self._document.spec.study.stored_fields))
        layout.addWidget(_group('Stored fields', hint_label('Fields saved at each output time. With none checked, '
                                                            'every field is saved; check some to save memory.'),
                                stored))

    def _add_stored_cuts(self, layout, spec):
        cuts_editor = StoredCutsEdit(_STORED_CUTS, spec.study.stored_cuts, self._context())
        cuts_editor.value_committed.connect(self._set_stored_cuts)
        self._refreshers.append(lambda: (cuts_editor.set_value(self._document.spec.study.stored_cuts),
                                         cuts_editor.refresh_check()))
        box = QtWidgets.QGroupBox('Stored cut planes')
        form = growing_form(box)
        form.addRow(hint_label('3D models: the stored fields of these planes are saved too (besides the mid-height '
                               'horizontal plane).' if spec.is_3d else
                               'Cut planes apply to 3D models only: clear them.'))
        form.addRow(param_row_label(_STORED_CUTS), cuts_editor)
        layout.addWidget(box)

    def _add_sweep(self, layout, spec):
        sweep = spec.study.sweep
        parameter_names = [parameter.name for parameter in spec.parameters]
        box = QtWidgets.QGroupBox('Parameter sweep')
        box.setCheckable(True)
        box.setChecked(sweep is not None)
        box.clicked.connect(self._set_sweep_enabled)
        form = growing_form(box)
        if sweep is None:
            estimating = spec.study.estimation is not None   # its group's refresher rebuilds the form on a change
            form.addRow(hint_label('Repeat the study for several values of one parameter.'
                                   + ('' if parameter_names else ' Add a parameter first.')
                                   + (' Not available together with parameter estimation.' if estimating else '')))
            box.setEnabled(bool(parameter_names) and not estimating)
        else:
            parameter_combo = ValueComboBox([(name, name) for name in parameter_names], sweep.parameter)
            parameter_combo.value_committed.connect(_slot(self._set_sweep_attribute, 'parameter'))
            form.addRow('Parameter', parameter_combo)
            ctx = self._context()
            range_form = ParamForm(_SWEEP_FORM_PARAMS, _sweep_form_values(sweep), ctx, self._set_sweep_attribute)
            form.addRow(range_form)
            preview = hint_label('')
            form.addRow(preview)

            def refresh_range():
                current = self._document.spec.study.sweep
                if current is None:
                    return
                for name in ('lower', 'upper', 'count'):
                    range_form.set_row_enabled(name, current.spacing != 'list')
                range_form.set_row_enabled('values', current.spacing == 'list')
                range_form.refresh(_sweep_form_values(current))
                preview.setText(_sweep_preview(current, ctx.parameters))
            refresh_range()
            self._refreshers.append(refresh_range)
            keep_check = QtWidgets.QCheckBox('Keep fields of every value')
            keep_check.setChecked(bool(sweep.keep_fields))
            keep_check.setToolTip(rich_tooltip(
                'Keep the stored snapshots of every sweep value, not only those of the last one, so the Field tab '
                'can show each value.\n\n'
                'Takes memory: past 1 GB in total only the final snapshot of each value is kept.'))
            keep_check.clicked.connect(_slot(self._set_sweep_attribute, 'keep_fields'))
            form.addRow('', keep_check)
            reuse_check = QtWidgets.QCheckBox('Keep the build between values')
            reuse_check.setChecked(bool(sweep.reuse_build))
            reuse_check.setToolTip(rich_tooltip(
                'Build the model once and only change the loads for each value, which saves the build and the '
                'meshing of every later value.\n\n'
                'Works when the swept parameter changes only loads, prescribed displacements, results or study '
                'settings of a solid on a triangle or tetrahedron mesh; any other use is reported as an error. A '
                'nonlinear solid starts each value from the previous solution.'))
            reuse_check.clicked.connect(_slot(self._set_sweep_attribute, 'reuse_build'))
            form.addRow('', reuse_check)
        layout.addWidget(box)

    def _add_adaptation(self, layout, spec):
        """'Mesh refinement' group of StudySpec.adaptation (S7.7): off, disabled where validation would refuse it (a
        refresher follows study-setting edits); on, one row per AdaptationSpec field."""
        adaptation = spec.study.adaptation
        box = QtWidgets.QGroupBox('Mesh refinement')
        box.setCheckable(True)
        box.setChecked(adaptation is not None)
        box.setToolTip(rich_tooltip(_ADAPTATION_TIP))
        box.clicked.connect(self._set_adaptation_enabled)
        form = growing_form(box)
        layout.addWidget(box)
        if adaptation is None:
            hint = hint_label('')

            def refresh_blocker():
                blocker = _adaptation_blocker(self._document.spec, self._registry)
                hint.setText('Run the study again on finer meshes until a derived value stops changing.'
                             + (f' {blocker}' if blocker else ''))
                box.setEnabled(not blocker)
            refresh_blocker()
            self._refreshers.append(refresh_blocker)
            form.addRow(hint)
            return

        def row_label(attribute):
            text, tip = _ADAPTATION_ROWS[attribute]
            label = QtWidgets.QLabel(text)
            label.setToolTip(rich_tooltip(tip))
            return label

        def tip(attribute):
            return _ADAPTATION_ROWS[attribute][1]

        method_combo = ValueComboBox([(method, _ADAPTATION_METHOD_LABELS.get(method, method))
                                      for method in ADAPTATION_METHODS], adaptation.method, tip('method'))
        target_choices = [(derived.name, derived.name) for derived in spec.derived_values]
        if adaptation.delta_s is not None:   # validation allows no target only with the scattering-parameter stop
            target_choices.append(('', 'None (scattering parameters alone)'))
        target_combo = ValueComboBox(target_choices, adaptation.target, tip('target'))
        tolerance_edit = NumberEdit(adaptation.tolerance, tip('tolerance'))
        levels_spin = IntSpinBox(1, 100, adaptation.max_levels, help_text=tip('max_levels'))
        growth_edit = NumberEdit(adaptation.growth, tip('growth'))
        cells_spin = IntSpinBox(0, _MAX_SPIN_INT, adaptation.max_cells, special_text='No limit',
                                help_text=tip('max_cells'))
        cells_spin.setSingleStep(10_000)
        for attribute, editor in (('method', method_combo), ('target', target_combo), ('tolerance', tolerance_edit),
                                  ('max_levels', levels_spin), ('growth', growth_edit)):
            editor.value_committed.connect(_slot(self._set_adaptation_attribute, attribute))
            form.addRow(row_label(attribute), editor)
        used_meshes = [mesh_spec.name for mesh_spec in spec.used_meshes()]
        meshes_list = None
        if len(used_meshes) > 1 or adaptation.meshes:   # one mesh: shown only while set, to clear it
            meshes_list = CheckList([(name, name, '') for name in used_meshes], adaptation.meshes, tip('meshes'))
            meshes_list.value_committed.connect(_slot(self._set_adaptation_attribute, 'meshes'))
            form.addRow(row_label('meshes'), meshes_list)
        cells_spin.value_committed.connect(_slot(self._set_adaptation_attribute, 'max_cells'))
        form.addRow(row_label('max_cells'), cells_spin)
        delta_check = QtWidgets.QCheckBox(_ADAPTATION_ROWS['delta_s'][0])
        delta_check.setToolTip(rich_tooltip(tip('delta_s')))
        delta_check.setChecked(adaptation.delta_s is not None)
        delta_edit = NumberEdit(_DEFAULT_DELTA_S if adaptation.delta_s is None else adaptation.delta_s, tip('delta_s'))
        delta_edit.setEnabled(adaptation.delta_s is not None)
        delta_check.clicked.connect(lambda checked: self._set_adaptation_attribute(
            'delta_s', _DEFAULT_DELTA_S if checked else None))   # the edit is disabled (and shows it) while off
        delta_edit.value_committed.connect(_slot(self._set_adaptation_attribute, 'delta_s'))
        form.addRow(delta_check, delta_edit)
        checks = {}
        for attribute in ('anisotropic', 'keep_levels'):
            check = QtWidgets.QCheckBox(_ADAPTATION_ROWS[attribute][0])
            check.setToolTip(rich_tooltip(tip(attribute)))
            check.setChecked(getattr(adaptation, attribute) is True)
            check.clicked.connect(_slot(self._set_adaptation_attribute, attribute))
            check.setVisible(attribute != 'anisotropic' or adaptation.method == 'adaptive')   # uniform ignores it
            form.addRow('', check)
            checks[attribute] = check

        def refresh():
            current = _study_adaptation(self._document.spec)
            method_combo.set_value(current.method)
            target_combo.set_value(current.target)
            target_combo.refresh_check()
            for editor, value in ((tolerance_edit, current.tolerance), (growth_edit, current.growth)):
                editor.set_value(value)
                editor.refresh_check()
            levels_spin.refresh_value(current.max_levels)
            cells_spin.refresh_value(current.max_cells)
            delta_check.setChecked(current.delta_s is not None)
            if current.delta_s is not None:
                delta_edit.set_value(current.delta_s)
                delta_edit.refresh_check()
            if meshes_list is not None:
                meshes_list.set_value(current.meshes)
            for attribute, check in checks.items():
                check.setChecked(getattr(current, attribute) is True)
        self._refreshers.append(refresh)

    # ---- current values (read by name) ----
    def _domain_values(self):
        domain = self._document.spec.domain
        return {param.name: getattr(domain, param.name) for param in _DOMAIN_PARAMS}

    # ---- edits (each looks its node up by name inside the mutate fn) ----
    def _set_title(self, text):
        self._commit('model', lambda spec: setattr(spec, 'title', text), 'Set title')

    def _set_description(self, text):
        self._commit('model', lambda spec: setattr(spec, 'description', text), 'Set description')

    def _update_parameter_values(self, table):
        values = self._document.parameters()
        errors = self._document.evaluation_errors()
        normal_brush = table.palette().brush(QtGui.QPalette.ColorRole.Text)
        error_brush = QtGui.QBrush(QtGui.QColor(ERROR_COLOR))
        table.blockSignals(True)
        try:
            for row in range(table.rowCount()):
                name = table.item(row, 0).data(QtCore.Qt.ItemDataRole.UserRole)
                value_item = table.item(row, 2)
                if name in values:
                    value_item.setText(display_number(values[name]))
                    value_item.setForeground(normal_brush)
                    value_item.setToolTip('')
                else:
                    value_item.setText('error')
                    value_item.setForeground(error_brush)
                    value_item.setToolTip(str(errors.get(name, 'not evaluated')))
        finally:
            table.blockSignals(False)

    def _on_parameter_item_changed(self, table, item):
        name_item = table.item(item.row(), 0)
        if name_item is None:
            return
        name = name_item.data(QtCore.Qt.ItemDataRole.UserRole)
        text = item.text()
        if item.column() == 0:
            new_name = text.strip()
            if new_name != name:   # 'all': the rename rewrites expressions in every section
                self._commit('all', lambda spec: spec.rename_parameter(name, new_name, self._registry),
                             f'Rename parameter {name}', rebuild=True)
        elif item.column() == 1:
            if not text.strip():
                self._report(f"Parameter '{name}': an expression is required")
                self._schedule(rebuild=True)
                return
            expression = parse_number_or_text(text)
            self._commit('parameters', lambda spec: setattr(spec.parameter(name), 'expression', expression),
                         f'Set parameter {name}')
        elif item.column() == 3:
            self._commit('parameters', lambda spec: setattr(spec.parameter(name), 'description', text),
                         f'Describe parameter {name}')

    def _remove_parameters(self, table):
        rows = {index.row() for index in table.selectionModel().selectedRows()}
        names = {table.item(row, 0).data(QtCore.Qt.ItemDataRole.UserRole) for row in rows}
        if not names:
            self._report('Remove parameters: select whole rows first')
            return

        def apply(spec):
            spec.parameters = [parameter for parameter in spec.parameters if parameter.name not in names]
        self._commit('parameters', apply, 'Remove parameters', rebuild=True)

    def _set_domain_size(self, attribute, value):
        label = f'Set domain: {_form_label_of(_DOMAIN_PARAMS, attribute)}'
        if attribute in ('size_z', 'coordinates', 'angle_wrap'):   # changes outer faces, forms and menus everywhere
            self._commit('all', lambda spec: setattr(spec.domain, attribute, value), label, rebuild=True)
            return
        self._commit('geometry', lambda spec: setattr(spec.domain, attribute, value), label)

    def _add_selection(self, kind):
        self._document_op(lambda: self._document.add_selection(kind), f'Add {kind} selection')

    def _set_selection_kind(self, selection_name, kind):
        def apply(spec):
            selection = spec.selection(selection_name)
            eligible = {entity for entity, _label, _tooltip in selection_entries(spec, kind, exclude=(selection_name,))}
            selection.kind = kind
            selection.entities = [entity for entity in selection.entities if entity in eligible]
            selection.side = (selection.side or INTERFACE_SIDES[0]) if kind == 'interface' else ''
        self._commit('selections', apply, f'Set {selection_name} kind', rebuild=True)

    def _set_selection_side(self, selection_name, side):
        self._commit('selections', lambda spec: setattr(spec.selection(selection_name), 'side', side),
                     f'Set {selection_name} side')

    def _set_selection_entities(self, selection_name, entities):
        self._commit('selections', lambda spec: setattr(spec.selection(selection_name), 'entities', entities),
                     f'Select entities of {selection_name}')

    def _set_physics_every(self, physics_name, every):
        self._commit('physics', lambda spec: setattr(spec.physics_by_name(physics_name), 'every', every),
                     f'Set {physics_name} every')

    def _set_feature_selection(self, physics_name, feature_name, entities):
        def apply(spec):
            spec.physics_by_name(physics_name).feature(feature_name).selection = entities
        self._commit('physics', apply, f'Select entities of {feature_name}')

    def _set_coupling_attribute(self, coupling_name, attribute, value):
        """Set source / target / every; a new endpoint rebuilds (the field and input drop-downs follow it)."""
        self._commit('couplings', lambda spec: setattr(spec.coupling(coupling_name), attribute, value),
                     f'Set {coupling_name} {attribute}', rebuild=attribute in ('source', 'target'))

    def _set_solver_default(self, attribute, value):
        """Set a solver_defaults field ('all': the tree label and the physics' solver fits follow the backend)."""
        self._commit('all', lambda spec: setattr(spec.solver_defaults, attribute, value),
                     f'Set solver default {attribute}')

    def _set_study_type(self, type_name):
        def apply(spec):
            known = {param.name for param in self._registry.study_type(type_name).params}
            spec.study.type = type_name
            spec.study.settings = {key: value for key, value in spec.study.settings.items() if key in known}
        self._commit('study', apply, 'Set study type', rebuild=True)

    def _set_stored_fields(self, keys):
        self._commit('study', lambda spec: setattr(spec.study, 'stored_fields', keys), 'Set stored fields')

    def _set_stored_cuts(self, cuts):
        self._commit('study', lambda spec: setattr(spec.study, 'stored_cuts', cuts), 'Set stored cut planes')

    def _set_sweep_enabled(self, checked):
        def apply(spec):
            if not checked:
                spec.study.sweep = None
            elif spec.study.sweep is None:
                if not spec.parameters:
                    raise ValueError('add a parameter first')
                if spec.study.estimation is not None:
                    raise ValueError('not available together with parameter estimation')
                first = spec.parameters[0]
                value = evaluate_parameters(spec.parameters, errors={}).get(first.name)
                lower, upper = ((first.expression, f'2*({first.expression})') if value   # 0 / unresolved: no 0..0 range
                                else ('1', '2'))
                spec.study.sweep = SweepSpec(parameter=first.name, values=[first.expression], spacing='linear',
                                             lower=lower, upper=upper)
        self._commit('study', apply, 'Parameter sweep', rebuild=True)

    def _set_sweep_attribute(self, attribute, value):
        def apply(spec):
            sweep = spec.study.sweep
            if sweep is None:
                raise KeyError('the study has no parameter sweep')
            if attribute == 'spacing' and value == 'list' and not sweep.values:   # start from the range's points
                sweep.values = sweep.point_values()
            elif attribute == 'spacing' and value != 'list' and (sweep.lower is None or sweep.upper is None) \
                    and sweep.values:   # a custom list's ends and length become the range
                sweep.lower, sweep.upper, sweep.count = sweep.values[0], sweep.values[-1], len(sweep.values)
            setattr(sweep, attribute, value)
        self._commit('study', apply, f'Set sweep {attribute}')

    def _set_adaptation_enabled(self, checked):
        def apply(spec):
            if not checked:
                spec.study.adaptation = None
            elif spec.study.adaptation is None:
                blocker = _adaptation_blocker(spec, self._registry)
                if blocker:
                    raise ValueError(blocker)
                # no derived value yet: the scattering-parameter stop alone (validation accepts target '' with it)
                spec.study.adaptation = (AdaptationSpec(target=spec.derived_values[0].name) if spec.derived_values
                                         else AdaptationSpec(target='', delta_s=_DEFAULT_DELTA_S))
        self._commit('study', apply, 'Mesh refinement', rebuild=True)

    def _set_adaptation_attribute(self, attribute, value):
        def apply(spec):
            adaptation = _study_adaptation(spec)
            setattr(adaptation, attribute, value)
            if attribute == 'delta_s' and value is None and adaptation.target == '' and spec.derived_values:
                adaptation.target = spec.derived_values[0].name   # no target is valid only with the S stop
        # the method shows / hides 'Refine x and y separately', the scattering-parameter stop the 'None' target
        self._commit('study', apply, f'Set mesh refinement {_ADAPTATION_ROWS[attribute][0].lower()}',
                     rebuild=attribute in ('method', 'delta_s'))
