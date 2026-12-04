"""Qt-free rules of the node settings forms both GUIs share (gui.settings_panel / mesh_form import them, web.forms_schema
describes its forms with them): node titles, tips, the domain Params, Param rewrites (prism axes, feature channels and
space units, coupling field / slot drop-downs, physics settings shown) and the edits behind the domain and mesh mode
fields."""
from dataclasses import replace

from ..model.definition_helpers import DISCRETIZATION_SETTING
from ..model.geometry import plane_axes
from ..model.schema import FREE_MESH_KINDS, MESH_PARAMS, Param, param_in_space
from ..model.spec import RefinementSpec
from .document import harmonic_channel_names
from .form_text import face_labels_3d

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
    with 2D read as 3D faces (form_text.face_labels_3d)."""
    try:
        on_elements = spec.mesh_of(physics).kind in FREE_MESH_KINDS
    except KeyError:   # unknown mesh name: the validation names it; show everything
        on_elements = True
    stored = physics.settings if isinstance(physics.settings, dict) else {}
    shown = tuple(param for param in physics_type.settings
                  if on_elements or param.name not in ELEMENT_MESH_SETTINGS or param.name in stored)
    return tuple(face_labels_3d(param) for param in shown) if spec.is_3d else shown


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
