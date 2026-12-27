"""Qt-free rules of the node settings forms both GUIs share (gui.settings_panel / mesh_form import them, web.forms_schema
describes its forms with them): node titles, tips, the domain Params, Param rewrites (prism axes, feature channels and
space units, coupling field / slot drop-downs, physics settings shown) and the edits behind the domain and mesh mode
fields."""
from dataclasses import replace

from ..model.definition_helpers import DISCRETIZATION_SETTING
from ..core.backend import cupy_installed
from ..model.expressions import CONSTANT_DESCRIPTIONS, FUNCTION_DESCRIPTIONS
from ..model.geometry import GEOMETRY_KINDS, PRISM_KINDS, plane_axes
from ..model.schema import (FREE_MESH_KINDS, INTERFACE_SIDES, MESH_PARAMS, PRECISIONS, SOLVER_BACKENDS,
                            SOLVER_DEFAULT_PRECISIONS, SOLVER_ROLES, Param, expected_auto_choice, fill_defaults,
                            known_physics, model_check_level, param_in_space, param_on_polar_grid,
                            solver_backend, solver_grid,
                            solver_misfit, unavailable_reason, with_node_precision)
from ..model.spec import RefinementSpec
from .canvas_edit import DRAGGABLE_KINDS
from .document import harmonic_channel_names, solver_users
from .form_text import (PREFIXED_UNITS, display_number, face_labels_3d, format_quantity, parse_number_or_text,
                        selection_entries)
from .mesh_texts import mesh_summary_text, physics_mesh_name

MAX_EVERY = 1_000_000_000   # largest 'Step every' / 'Transfer every'
ELEMENT_MESH_SETTINGS = frozenset({DISCRETIZATION_SETTING})   # physics settings shown only on an element mesh
ROOT_TITLES = {'model': 'Model', 'parameters': 'Parameters', 'geometry': 'Geometry: domain',
               'selections': 'Selections', 'materials': 'Materials', 'couplings': 'Couplings', 'meshes': 'Meshes',
               'solvers': 'Solvers', 'study': 'Study', 'results': 'Result settings', 'computed_results': 'Results',
               'derived_values': 'Derived values', 'analytic_curves': 'Analytic curves',
               'derived_curves': 'Derived curves', 'estimation': 'Study: parameter estimation'}
NODE_TITLES = {'geometry': 'Geometry object', 'selection': 'Selection', 'material': 'Material',
               'physics': 'Physics', 'feature': 'Feature', 'coupling': 'Coupling', 'mesh': 'Mesh', 'solver': 'Solver',
               'derived': 'Derived value', 'curve': 'Analytic curve', 'derived_curve': 'Derived curve',
               'derived_plot': 'Derived curve plot'}
NEW_MESH_ENTRY = '<new mesh>'   # Mesh combo entry of a physics: 'New mesh for this physics' (no identifier)
PHYSICS_MESH_TIP = ('Mesh this physics runs on. Physics on different meshes exchange fields and heat sources through '
                    "their couplings automatically. 'New mesh for this physics' adds an automatic mesh sized for this "
                    'physics alone.')
NEW_MESH_LABEL = 'New mesh for this physics…'
NEW_MESH_TIP = 'Add an automatic mesh sized for this physics alone and move the physics onto it.'
SELECTION_SIDE_LABELS = (('inside', 'Inside the objects'), ('outside', 'Outside the objects'))
DOMAIN_RESHAPING = frozenset({'size_z', 'coordinates', 'angle_wrap'})   # domain fields that change faces, forms, menus

DOMAIN_PARAMS = (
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
              'Polar and spherical grids work for heat transfer and electric currents / electrostatics, polar ones '
              'also for light in 2D, frequency domain.'),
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
# extrusion axis (axis_params; each tip then gets _AXIS_PLANE_TIP)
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

SELECTION_KIND_TIP = ('What the selection holds.\n\n'
                      '- Domain: areas.\n'
                      '- Boundary: outer edges or object outlines.\n'
                      '- Point: point objects.\n'
                      '- Line: line segments.\n'
                      '- Interface: the outline of objects seen from one side, for values read just inside or just '
                      'outside a material edge (derived values and line profiles).\n\n'
                      'Changing the kind drops entries that do not fit.')
SELECTION_SIDE_TIP = ('Which side of the outline the field is read from.\n\n'
                      '- Inside: from the cells inside the objects.\n'
                      '- Outside: from the cells around them.\n\n'
                      'The value is extended from cells one and two cells away right up to the edge, so it never '
                      'mixes the two materials.')
PHYSICS_EVERY_TIP = ('Time-dependent studies only: this physics takes one step every so many time steps of the '
                     'fastest physics.\n\n'
                     "Waves need 1. Heat coupled to waves typically uses a few hundred; leave the coupling's "
                     "'Transfer every' on Automatic.")
COUPLING_EVERY_TIP = ('How often the field is passed on, in time steps of the fastest physics.\n\n'
                      'Automatic: each time the slower of the two physics takes a step.')
COUPLING_ROLE_TIPS = {'source': 'Physics whose field is read.', 'target': 'Physics that receives the field.'}
ENABLED_TIP = 'Unchecked: it stays in the model but is ignored by checks and runs.'


def node_title(path):
    """Settings header of a node: its root title, or its kind title and '/'-joined names."""
    if not path:
        return 'Settings'
    if len(path) == 1:
        return ROOT_TITLES.get(path[0], str(path[0]))
    return f"{NODE_TITLES.get(path[0], str(path[0]))}: {' / '.join(map(str, path[1:]))}"


def axis_params(params, axis):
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


def geometry_object_hint(spec, geometry_object):
    """Hint under a geometry object's parameters: how a prism extruded along x / y is drawn, or that a draggable
    object can also be moved on the canvas; None for the others (composites, the 3D box / cylinder / sphere)."""
    params = geometry_object.params if isinstance(geometry_object.params, dict) else {}
    axis = params.get('axis') if spec.is_3d and geometry_object.kind in PRISM_KINDS else None
    if axis in ('x', 'y'):
        first, second = plane_axes(axis)
        return (f'Extruded along {axis}: the shape is drawn in the {first}-{second} plane (the labels above name '
                'those axes). Edit it here; the canvas shows it but cannot drag it.')
    if geometry_object.kind in DRAGGABLE_KINDS:
        return ('You can also drag the object on the canvas while it is selected here. Objects placed with '
                'expressions cannot be dragged.')
    return None


def feature_params(physics, feature_type, space=''):
    """feature_type.params with the units of the physics' space (Param.space_units) and a text 'channel' param turned
    into a drop-down of the physics' harmonic channels (unchanged without channels)."""
    params = tuple(param_in_space(param, space) for param in feature_type.params)
    channels = tuple(harmonic_channel_names(physics))
    if not channels:
        return params
    return tuple(replace(param, kind='choice', choices=channels,
                         default=param.default if param.default in channels else None)
                 if param.kind == 'str' and param.name == 'channel' else param for param in params)


def slot_display(slot, meaning):
    """Short drop-down text of a source slot: its meaning up to the first ':', ';' or ' (', plus the slot name."""
    short = meaning
    for separator in (':', ';', ' ('):
        short = short.split(separator, 1)[0]
    short = short.strip().rstrip('.')
    return f'{short}  ({slot})' if short else slot


def shown_physics_settings(spec, physics, physics_type):
    """Settings Params of the physics form: element-mesh-only settings (FEM 'discretization') only on a triangle /
    tetrahedron mesh, elsewhere only while stored (to clear them); in a 3D model the face names of settings shared
    with 2D read as 3D faces (form_text.face_labels_3d); on a 2D polar domain the Param.polar_texts."""
    try:
        on_elements = spec.mesh_of(physics).kind in FREE_MESH_KINDS
    except KeyError:   # unknown mesh name: the validation names it; show everything
        on_elements = True
    stored = physics.settings if isinstance(physics.settings, dict) else {}
    shown = tuple(param for param in physics_type.settings
                  if on_elements or param.name not in ELEMENT_MESH_SETTINGS or param.name in stored)
    if spec.is_3d:
        return tuple(face_labels_3d(param) for param in shown)
    return tuple(param_on_polar_grid(param) for param in shown) if spec.domain.coordinates == 'polar' else shown


def coupling_params(registry, spec, coupling, coupling_type):
    """coupling_type.params with the text params 'source_field' / 'target_slot' turned into drop-downs of the
    source physics' state fields / the target physics' source slots (unchanged when there are none); the tip lists
    them with their units."""
    def physics_type_named(physics_name):
        try:
            return registry.physics_type(spec.physics_by_name(physics_name).type)
        except KeyError:
            return None
    params = []
    for param in coupling_type.params:
        entries = ()   # (value, drop-down text, tip list line)
        if param.kind == 'str' and param.name == 'source_field':
            physics_type = physics_type_named(coupling.source)
            if physics_type is not None:
                entries = tuple((info.name, f'{info.label}  ({info.name})',
                                 f'{info.label}  ({info.name})' + (f' [{info.unit}]' if info.unit else ''))
                                for info in physics_type.state_fields)
        elif param.kind == 'str' and param.name == 'target_slot':
            physics_type = physics_type_named(coupling.target)
            if physics_type is not None:
                entries = tuple((slot, slot_display(slot, meaning),
                                 slot_display(slot, meaning) + (f' [{unit}]' if unit not in ('', '1') else ''))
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


def param_label_of(params, name):
    """Label (else name) of the Param called name in params, for Undo texts; name when none matches."""
    return next((param.label or name for param in params if param.name == name), name)


# ---- edits ----
_GRID_LABELS_3D = (('cartesian', 'Rectangular (x, y, z)'), ('polar', 'Cylindrical (r, angle, z)'),
                   ('spherical', 'Spherical (r, polar angle)'))
_GRID_TIP_3D = ('How the 3D domain is divided into cells.\n\n'
                '- Rectangular: boxes along x, y and z.\n'
                "- Cylindrical: rings and spokes about the z axis, stacked along z. 'Width' becomes the radial depth "
                "and 'Height' the angle in radians.")


def domain_params(spec) -> tuple:
    """DOMAIN_PARAMS as the Domain size form shows them for this model: a 3D model's Grid choice names z."""
    if spec.domain.size_z is None:
        return DOMAIN_PARAMS
    return tuple(replace(param, choice_labels=_GRID_LABELS_3D, tip=_GRID_TIP_3D)
                 if param.name == 'coordinates' else param for param in DOMAIN_PARAMS)


def domain_values(spec):
    """{DOMAIN_PARAMS name: stored value} of the model's domain."""
    return {param.name: getattr(spec.domain, param.name) for param in DOMAIN_PARAMS}


def domain_edit(attribute, value):
    """(section, fn, label) of the document.mutate setting one DOMAIN_PARAMS field; section 'all' for the fields that
    change outer faces, forms and menus everywhere (DOMAIN_RESHAPING: the front end rebuilds its forms)."""
    if attribute not in {param.name for param in DOMAIN_PARAMS}:
        raise KeyError(f"no domain field {attribute!r}; valid: {', '.join(param.name for param in DOMAIN_PARAMS)}")
    label = f'Set domain: {param_label_of(DOMAIN_PARAMS, attribute)}'
    return ('all' if attribute in DOMAIN_RESHAPING else 'geometry',
            lambda spec: setattr(spec.domain, attribute, value), label)


MESH_MODE_LABEL = f"Set mesh: {param_label_of(MESH_PARAMS, 'mode')}"   # Undo text of set_mesh_mode


def rounded_size(size):
    """A filled-in automatic size [m] at 4 significant digits (readable in the editors)."""
    return float(f'{size:.4g}')


def smallest_automatic_size(estimate):
    """Finest size [m] an auto-mode estimate applies: its base size or its finest refinement."""
    return min([estimate.auto_dx] + [size for _object_name, size in estimate.auto_refinements])


def set_mesh_mode(document, mesh_name, mode, origin=None):
    """Set the mode of mesh `mesh_name` as one undoable edit (MESH_MODE_LABEL): entering auto keeps the cell size
    (auto's smallest cell size) and drops the automatic refinements; leaving auto to graded fills in its sizes
    (refinements marked automatic), to uniform keeps a set cell size, else fills in the smallest automatic size.
    Returns (changed, note): note names why automatic sizes that should have been filled in were not (no mesh
    estimate), else None. Errors of the edit propagate (document.mutate)."""
    form_mesh = document.spec.mesh_by_name(mesh_name)
    estimate, error = document.mesh_estimate(mesh_name)
    auto_dx = None if estimate is None else estimate.auto_dx
    leaving_auto = form_mesh.mode == 'auto' and mode != 'auto'
    keeps_dx = mode == 'uniform' and form_mesh.dx is not None   # auto's smallest size = the uniform size
    fills_in = leaving_auto and not keeps_dx

    def apply(spec):
        mesh_spec = spec.mesh_by_name(mesh_name)
        own_refinements = [refinement for refinement in mesh_spec.refinements if not refinement.automatic]
        if mode == 'auto':
            mesh_spec.refinements = own_refinements
        elif fills_in and auto_dx is not None:
            if mode == 'nonuniform':   # uniform meshes ignore refinements
                mesh_spec.dx = rounded_size(auto_dx)
                mesh_spec.refinements = [RefinementSpec(object_name, rounded_size(size), automatic=True)
                                         for object_name, size in estimate.auto_refinements] + own_refinements
            else:
                mesh_spec.dx = rounded_size(smallest_automatic_size(estimate))
        mesh_spec.mode = mode
    changed = document.mutate('mesh', apply, label=MESH_MODE_LABEL, origin=origin)
    note = (f'Automatic sizes not filled in: {error or "no mesh estimate"}'
            if changed and fills_in and auto_dx is None else None)
    return changed, note


# ---- solvers, parameters, selections (settings_panel) ----
SOLVER_BACKEND = Param(
    'backend', 'choice', 'auto', label='Run on', choices=SOLVER_BACKENDS,
    choice_labels=(('auto', 'Automatic (graphics card)' if cupy_installed() else 'Automatic (processor)'),
                   ('gpu', 'Graphics card'), ('cpu', 'Processor')),
    help="Where every physics and solver runs: auto = gpu when cupy is installed, else cpu; cpu needs every physics "
         "to declare it (describe: each physics type's Backends line; validation names the others)",
    tip='Where the physics and their solvers run.\n\n'
        'Automatic uses the graphics card when its software (cupy) is installed, else the processor. The processor '
        'runs only some physics: the Add physics menu greys out the others and the check names any already in '
        'the model.')
SOLVER_PRECISION = Param(
    'precision', 'choice', 'auto', label='Precision', choices=SOLVER_DEFAULT_PRECISIONS,
    choice_labels=(('auto', 'Each solver its own'),
                   *((name, text[0].upper() + text[1:]) for name, text in PRECISIONS.items())),
    help='Model-wide solver precision (describe SolverDefaultsSpec.precision)',
    tip='Number precision of every solver that offers it, for example double precision everywhere.\n\n'
        'A solver you added keeps the precision set in its own settings. Solvers without that precision keep '
        'their own, and the check lists them. Each solver its own: every solver uses its usual precision.')
SUBPIXEL_SMOOTHING = Param(
    'subpixel_smoothing', 'bool', False, label='Smooth material interfaces',
    help='Anisotropic permittivity averaging at material interfaces (describe SolverDefaultsSpec.subpixel_smoothing)',
    tip='Averages the permittivity of the cells and faces a material boundary cuts, so curved and slanted '
        'boundaries are no longer staircased: resonances and modes converge faster with the mesh.\n\n'
        'Used by the 2D time-domain and frequency-domain electromagnetic physics (not in an optimization study); '
        'the other physics ignore it, and the check lists them.')
CONFORMAL_BOUNDARIES = Param(
    'conformal_boundaries', 'bool', False, label='Follow curved walls',
    help='Curved walls at their drawn position (describe SolverDefaultsSpec.conformal_boundaries)',
    tip='Places curved and slanted walls where they are drawn instead of on the nearest cell edges, so resonances '
        'and flows converge faster with the mesh.\n\n'
        'Used by the perfect electric conductors of the 2D time-domain electromagnetic physics and of the waveguide '
        'cross-section modes, the solid walls of laminar flow, and in heat and the electric physics by held '
        'temperatures and voltages, insulating walls and the heat flux, cooling, current and charge on object '
        'boundaries; the other physics ignore it, and the check lists them.')
# the tick box of solver_defaults.model_check: ticked = 'warning', clear = 'error' (solver_default_values / _edit)
MODEL_OVERRIDE = Param(
    'model_check', 'bool', False, label='Override model checks',
    help="Ticked: solver_defaults.model_check 'warning' (describe SolverDefaultsSpec.model_check), else 'error'",
    tip='Some models are refused although they could be computed, because their result would be wrong or depend on how '
        'the model is drawn. The message says so and names this box.\n\n'
        'Ticked, such a model runs anyway and the refusal becomes a warning that says what is computed instead and '
        'what may be wrong with the result.')
SOLVERS_INTRO = ('Each physics hands its equations to a solver. Without solver nodes every physics uses its automatic '
                  'choice, shown in the Solver group of its settings. Add a solver to change the method or its '
                  'precision: it is assigned at once to every physics that can use it, and each physics can pick '
                  'another one in its own settings.')
PARAMETER_COLUMN_TIPS = (
    'Name used to refer to this value in any field of the model.\n\n'
    'Letters, digits and underscores, not starting with a digit.',
    'A number or an expression of other parameters, constants and functions, such as 550*nm.',
    'The evaluated value. It has a unit when the expression gives one, such as 2*um or 10*fs. Hover over it for the '
    'value without a prefix.\n\n'
    'A value without a unit is used in base units: metres, seconds, kelvin and so on.',
    'Free text, such as the meaning and the unit.')
NUMBER_WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')
SELECTION_NOUNS = {'domain': 'area', 'boundary': 'edge', 'point': 'point', 'line': 'line'}
COUPLINGS_INTRO = ('Couplings pass a result of one physics into another: for example, light absorbed in a metal '
                    'heats it, or a rise in temperature changes the refractive index.')


def count_words(count):
    """'one' to 'ten', digits above."""
    return NUMBER_WORDS[count] if 0 <= count < len(NUMBER_WORDS) else str(count)


def selection_hint(feature_type):
    """'Select one point.', 'Select one to four lines.', plus the boundary and uniform-mesh notes."""
    minimum, maximum = feature_type.min_entities, feature_type.max_entities
    if maximum == minimum:
        count, plural = count_words(minimum), minimum != 1
    elif maximum is None:
        count, plural = f'at least {count_words(minimum)}', minimum != 1
    else:
        count, plural = f'{count_words(minimum)} to {count_words(maximum)}', True
    nouns = [('line' if name == 'line' else GEOMETRY_KINDS[name].label.lower()) if name in GEOMETRY_KINDS
             else str(name) for name in feature_type.object_kinds]
    if not nouns:
        nouns = [SELECTION_NOUNS.get(feature_type.selection_kind, str(feature_type.selection_kind))]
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


def automatic_solver_text(registry, solver_role, backend, grid, study):
    """(label, tip) of a role's Automatic solver on this machine: the type label plus, for a direct solver, the back
    end its 'auto' setting runs as here (schema.expected_auto_choice)."""
    type_name, settings = solver_role.automatic(backend, grid, study)
    try:
        solver_type = registry.solver_type(type_name)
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


def solver_entries(registry, spec, physics_type, role, solver_role, grid):
    """(entries, item tips, disabled reasons) of a physics' role combo on its solver grid kind: Automatic (value
    None), then the solver nodes whose type fills the role (misfits and nodes set to a back end this machine cannot run
    disabled with the reason)."""
    backend = solver_backend(spec)
    automatic_label, automatic_tip = automatic_solver_text(registry, solver_role, backend, grid, spec.study.type)
    automatic_tip += ('\n\nUses the default solver settings and the precision chosen under Solvers; add a solver '
                      'under Solvers to change them, then choose it here.')
    entries, tips, disabled = [(None, f'Automatic ({automatic_label})')], {None: automatic_tip}, {}
    for node in spec.solvers:
        try:
            solver_type = registry.solver_type(node.type)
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


def assigned_solver(spec, physics_name, role):
    """Solver node assigned to a role of a physics (None = Automatic)."""
    solvers = spec.physics_by_name(physics_name).solvers
    return (solvers.get(role) or None) if isinstance(solvers, dict) else None


def solver_roles_in_study(spec, physics_type):
    """(role, solver_role) of a physics type the current study uses."""
    return [(role, solver_role) for role, solver_role in physics_type.solver_roles.items()
            if solver_role.used_in(spec.study.type)]


def solver_role_label(role):
    """'Linear system' style row label of a solver role."""
    return SOLVER_ROLES[role]


SOLVER_DEFAULT_PARAMS = (SOLVER_BACKEND, SOLVER_PRECISION, SUBPIXEL_SMOOTHING, CONFORMAL_BOUNDARIES, MODEL_OVERRIDE)
SOLVER_ROLE_TIP = 'How this physics solves its {role}.'
SOLVER_COMBO_TIP = 'Solver for the {role} of this physics.'
NO_SOLVER_TO_CHOOSE = 'This physics has no solver to choose in the current study.'
SOLVE_FLOW_TIP = ('A flow chart of every step of a run of this model: meshes, materials, the solver each physics uses '
                  'and why, the physics, couplings, the study loop and the results.\n\n'
                  'Each step shows its estimated memory and run time; click a step to see the items and what they are '
                  'computed from.')
SOLVER_USED_BY_TIP = "Physics roles this solver fills. Assign it in the Solver group of a physics' settings."


def solver_default_values(spec) -> dict:
    defaults = spec.solver_defaults
    return {**{param.name: getattr(defaults, param.name) for param in SOLVER_DEFAULT_PARAMS},
            MODEL_OVERRIDE.name: model_check_level(spec) != 'error'}


def solver_in_use_text(registry, spec) -> str:
    """One line per physics role the current study uses: the solver node, or Automatic (its type here)."""
    lines = []
    for physics, physics_type in known_physics(spec, registry):
        for role, solver_role in solver_roles_in_study(spec, physics_type):
            node = assigned_solver(spec, physics.name, role)
            lines.append(f'{physics.name}, {SOLVER_ROLES[role].lower()}: '
                         + (node or 'Automatic ({})'.format(automatic_solver_text(
                             registry, solver_role, solver_backend(spec), solver_grid(spec, physics),
                             spec.study.type)[0])))
    return ('\n'.join(lines) if lines else
            'No physics of this model has a solver to choose in the current study.')


def solver_used_by_text(spec, name) -> str:
    users = solver_users(spec, name)
    return (', '.join(f'{physics} ({SOLVER_ROLES.get(role, role).lower()})' for physics, role in users)
            or 'nothing yet: pick it in the Solver group of a physics')


def solver_default_edit(attribute, value):
    """(section, apply, label) of a solver_defaults field ('all': the tree label and the physics' solver fits follow
    the backend); the MODEL_OVERRIDE tick box as its level."""
    if attribute == MODEL_OVERRIDE.name:
        value = 'warning' if value else 'error'
    return 'all', lambda spec: setattr(spec.solver_defaults, attribute, value), f'Set solver default {attribute}'


def selection_kind_edit(selection_name, kind):
    """apply of 'Set <selection> kind': entities the new kind cannot hold are dropped, an interface gets a side."""
    def apply(spec):
        selection = spec.selection(selection_name)
        eligible = {entity for entity, _label, _tooltip in selection_entries(spec, kind, exclude=(selection_name,))}
        selection.kind = kind
        selection.entities = [entity for entity in selection.entities if entity in eligible]
        selection.side = (selection.side or INTERFACE_SIDES[0]) if kind == 'interface' else ''
    return apply


def remove_parameters_edit(names):
    """apply of 'Remove parameters' (ValueError without names)."""
    names = set(names)
    if not names:
        raise ValueError('Remove parameters: select whole rows first')

    def apply(spec):
        missing = names - {parameter.name for parameter in spec.parameters}
        if missing:
            raise KeyError(f"no parameter {', '.join(sorted(missing))}")
        spec.parameters = [parameter for parameter in spec.parameters if parameter.name not in names]
    return apply


def parameter_edit(registry, name, column, text):
    """(section, apply, label) of a Parameters table cell commit: column 'name' (a rename rewrites expressions in every
    section: 'all'), 'expression' (ValueError when empty) or 'description'; None when nothing changes."""
    if column == 'name':
        new_name = text.strip()
        if new_name == name:
            return None
        return 'all', lambda spec: spec.rename_parameter(name, new_name, registry), f'Rename parameter {name}'
    if column == 'expression':
        if not text.strip():
            raise ValueError(f"Parameter '{name}': an expression is required")
        expression = parse_number_or_text(text)
        return ('parameters', lambda spec: setattr(spec.parameter(name), 'expression', expression),
                f'Set parameter {name}')
    if column == 'description':
        return ('parameters', lambda spec: setattr(spec.parameter(name), 'description', text),
                f'Describe parameter {name}')
    raise ValueError(f'unknown parameter column {column!r}')


# ---- model, parameters, selections and couplings roots ----
MODEL_TITLE_TIP = 'Free-text name of the model. It does not affect the simulation.'
MODEL_DESCRIPTION_TIP = ('Free text saved with the model, shown formatted as Markdown (headings, **bold**, lists, '
                         'tables). Double-click to edit. It does not affect the simulation.')
MODEL_DESCRIPTION_PLACEHOLDER = 'What the model shows and how to read its results'
PARAMETERS_HINT = ('A value can be a number or an expression of other parameters, units such as nm or fs, physical '
                   'constants and functions such as sine or square root. Hover over this text for the full list.')
SELECTIONS_INTRO = ('A selection is a named group of areas, edges, points or lines. Sources, materials and results can '
                    'all use the same selection, so a change in one place updates them all.')
PARAMETER_COLUMNS = ('Name', 'Expression', 'Value', 'Description')


def model_counts(spec) -> list:
    """[(count, noun)] of the Model form, the noun in the count's number ('3', 'parameters')."""
    counts = ((len(spec.parameters), 'parameter'), (len(spec.geometry), 'geometry object'),
              (len(spec.selections), 'selection'), (len(spec.materials), 'material'),
              (len(spec.physics), 'physics'), (len(spec.couplings), 'coupling'),
              (len(spec.derived_values), 'derived value'))
    return [(count, f"{noun}{'' if count == 1 or noun == 'physics' else 's'}") for count, noun in counts]


def model_counts_text(spec) -> str:
    """'3 parameters, 1 geometry object, ...' of the Model form."""
    return ', '.join(f'{count} {noun}' for count, noun in model_counts(spec))


def expression_help_text() -> str:
    """Tooltip of the parameters hint: the constants and units, the functions and the complex-number rule."""
    return '\n\n'.join((
        'Constants and units:\n' + '\n'.join(f'- {name}: {meaning}' for name, meaning in CONSTANT_DESCRIPTIONS.items()),
        'Functions:\n' + '\n'.join(f'- {FUNCTION_DESCRIPTIONS[name]}' for name in sorted(FUNCTION_DESCRIPTIONS)),
        'Complex numbers: write the imaginary unit as 1j (for example 2 + 3j). Steps inside an expression may be '
        'complex, but the value itself must be real: take re(...), im(...), abs(...) or arg(...) of it.'))


def parameter_value_text(name, values, errors, units) -> tuple:
    """(text, problem, base unit text) of a parameter's evaluated value: '1.55 µm', None, '1.55e-06 m' (the third only
    for a prefixed value, else ''); 'error' and why when it fails. units: ModelDocument.parameter_units()."""
    if name not in values:
        return 'error', str(errors.get(name, 'not evaluated')), ''
    value, unit = values[name], units[name]
    base_text = f'{display_number(value)} {unit}' if unit else display_number(value)
    if unit not in PREFIXED_UNITS:
        return base_text, None, ''
    text = format_quantity(value, unit, digits=6)
    return text, None, base_text if base_text != text else ''


def couplings_empty_hint(spec) -> str:
    """Why the Couplings root offers no coupling to add."""
    if not spec.physics:
        return ('A coupling needs two physics, such as a wave physics and a heat physics. Add them first: right-click '
                'Model in the model tree and choose Add physics.')
    if len(spec.physics) == 1:
        return ('A coupling needs two physics, such as a wave physics and a heat physics. Add a second physics first: '
                'right-click Model in the model tree and choose Add physics.')
    return 'None of the couplings fits the physics in this model.'


def study_type_label(registry, study_name) -> str:
    """Label of a registered study type, else its name."""
    try:
        return registry.study_type(study_name).label
    except KeyError:
        return str(study_name)


def physics_studies_text(registry, physics_type) -> str:
    return ('Works with the study types: '
            + (', '.join(study_type_label(registry, name) for name in physics_type.supported_studies) or 'none') + '.')


def physics_mesh_entries(document) -> list:
    """(value, label) of a physics' Mesh drop-down: the model's meshes with their size, then 'New mesh'."""
    entries = [(mesh.name, f'{mesh.name}  ({mesh_summary_text(mesh, document.mesh_estimate(mesh.name)[0])})')
               for mesh in document.spec.meshes]
    entries.append((NEW_MESH_ENTRY, NEW_MESH_LABEL))
    return entries


def physics_mesh_value(spec, physics_name):
    """Name of the mesh the physics runs on; its stored (unknown) name when that does not resolve."""
    return physics_mesh_name(spec, physics_name) or spec.physics_by_name(physics_name).mesh
