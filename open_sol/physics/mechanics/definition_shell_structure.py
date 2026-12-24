"""Model-layer features of a shell built from several pieces (shell_patches.py): patch (a drawn domain placed
in space), joint (lines on which pieces meet); their parameters, validation and estimate items.
Used by definition_shell."""
from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values
from .shell_patches import PATCH_SURFACES, Joint, ShellPatch

PATCH_FEATURE, JOINT_FEATURE = 'patch', 'joint'


def _enabled(physics_spec, kind) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == kind]


def has_placement(physics_spec) -> bool:
    """Whether the shell has patches or joints."""
    return bool(_enabled(physics_spec, PATCH_FEATURE) or _enabled(physics_spec, JOINT_FEATURE))


# ---- parameters ----
def _direction_params(axis, default):
    return tuple(Param(f'{axis}_axis_{component}', 'float', default[index],
                       label=f'Drawn {axis} points along {component.upper()}', unit='1',
                       help=f'{component.upper()} component of the direction in space of the drawn {axis} direction '
                            '(any length; the two directions must be perpendicular). The normal, along which a '
                            'positive pressure pushes, is x direction cross y direction.',
                       tip=f'Together the three numbers say where the drawn {axis} direction points in space, for '
                           'example 0, 0, 1 for straight up.')
                 for index, component in enumerate('xyz'))


_PATCH_PARAMS = (
    Param('surface', 'choice', 'flat', label='Surface', choices=PATCH_SURFACES,
          choice_labels=(('flat', 'Flat'), ('cylinder', 'Cylinder (drawn x = arc length)')),
          help='flat: a rigid motion of the drawing. cylinder: the drawn x direction is bent to a circle of the '
               'radius, the drawn y direction stays straight (the axis); at the reference point the surface is tangent '
               'to the two directions.',
          tip='Flat plate, or a plate bent about the drawn y direction.'),
    Param('radius', 'float', 1.0, label='Radius', unit='m', visible_if=(('surface', ('cylinder',)),),
          help='Mid-surface radius. Positive: the axis lies behind the surface (the normal points outward); negative: '
               'in front of it (the normal points to the axis).',
          tip='Radius of the bend. A negative number bends the other way.'),
    Param('drawn_x', 'float', 0.0, label='Reference point x', unit='m',
          help='x of the drawn point that is placed at the position below (need not lie in the domain).',
          tip='A point of the drawing, for example a corner of the plate. It is put at the position given below.'),
    Param('drawn_y', 'float', 0.0, label='Reference point y', unit='m', help='y of the drawn reference point.',
          tip='y of that point in the drawing.'),
    *(Param(f'position_{axis}', 'float', 0.0, label=f'Position {axis.upper()}', unit='m',
            help=f'{axis.upper()} in space of the reference point.',
            tip=f'Where the reference point sits in space, {axis.upper()} coordinate.') for axis in 'xyz'),
    *_direction_params('x', (1.0, 0.0, 0.0)), *_direction_params('y', (0.0, 1.0, 0.0)))

_OUTLINES = Param('outlines', 'names', (), label='Outlines', ref_kind='geometry',
                  help='Domain objects whose whole outline is a line of its own beside the selected line objects (the '
                       'circle where a tube meets a plate). For one side of an object draw a line object along it.',
                  tip='Closed outlines to use as well, for example a circle. For a single straight edge, draw a line '
                      'along it and select that instead.')


# ---- runtime ----
def _lines(ctx, feature_spec, selection_kind, values) -> list:
    """[(name, mesh edge ids)] of a feature's line objects and outlines."""
    names = [*ctx.selection(feature_spec.selection, selection_kind).objects,
             *ctx.selection(list(values['outlines']), 'boundary').objects]
    return [(name, ctx.boundary_edges([name])) for name in dict.fromkeys(names)]


def placement(ctx, physics_spec) -> dict:
    """patches and joints keyword arguments of ShellPhysics, from the enabled features (needed before any feature
    applies: the joints decide which nodes own dofs)."""
    edges = ctx.domain.mesh.edges
    patches, joints = [], []
    for feature in _enabled(physics_spec, PATCH_FEATURE):
        values = resolve_values(_PATCH_PARAMS, feature.params, ctx.parameters)
        elements = to_host(ctx.domain_mask(feature.selection)).reshape(-1)
        patches.append(ShellPatch(
            feature.name, elements, (values['drawn_x'], values['drawn_y']),
            *([values[f'{name}_{axis}'] for axis in 'xyz'] for name in ('position', 'x_axis', 'y_axis')),
            values['surface'], values['radius']))
    for feature in _enabled(physics_spec, JOINT_FEATURE):
        values = resolve_values((_OUTLINES,), feature.params, ctx.parameters)
        joints.append(Joint(feature.name, tuple((name, edges[ids].astype('int64'))
                                                for name, ids in _lines(ctx, feature, 'line', values))))
    return {'patches': patches, 'joints': joints}


# ---- validation ----
def _validate_patch(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    try:   # the solver's own checks of the numbers, on one stand-in element
        ShellPatch(feature_spec.name, [True], (values['drawn_x'], values['drawn_y']),
                   *([values[f'{name}_{axis}'] for axis in 'xyz'] for name in ('position', 'x_axis', 'y_axis')),
                   values['surface'], values['radius'])
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    except TypeError:   # a value that did not resolve: reported at the parameter
        return []
    return []


def _outline_issues(vctx, physics_spec, feature_spec, values) -> list:
    from ...model.geometry import GEOMETRY_KINDS
    issues = []
    for name in values.get('outlines') or ():
        shape = vctx.shapes.get(name)
        if shape is not None and GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f"outlines: '{name}' is a {shape.kind}, not a domain object (select lines above)"))
    return issues


def _validate_joint(vctx, physics_spec, feature_spec, values):
    issues = _outline_issues(vctx, physics_spec, feature_spec, values)
    names = {*vctx.objects(feature_spec.selection), *(values.get('outlines') or ())}
    if len(names) < 2:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f"joint '{feature_spec.name}' needs at least two lines that meet in space, got "
                            f'{len(names)}: draw one line object along the edge of each piece and select them all'))
    return issues


def structure_issues(vctx, physics_spec, settings_values) -> list:
    """Issues of the patches and joints of a shell as a whole."""
    issues = []
    if _enabled(physics_spec, PATCH_FEATURE) and settings_values.get('closed_seam'):
        issues.append(Issue('info', ('physics', physics_spec.name),
                            'closed_seam joins x_lo to x_hi of the surface of the settings: keep the patches away '
                            'from those two faces'))
    return issues


# ---- estimates ----
def structure_memory_items(physics_spec, mesh, entries) -> tuple:
    """Host item: the second copies of K and M while a joint is eliminated."""
    items = ()
    if _enabled(physics_spec, JOINT_FEATURE):
        items += (('shell: joints, reduced copies of K and M (host CSR)', 2 * FLOAT64_CSR_ENTRY_BYTES * entries),)
    return items


def structure_time_items(physics_spec, entries) -> tuple:
    if not has_placement(physics_spec):
        return ()
    count = sum(len(_enabled(physics_spec, kind)) for kind in (PATCH_FEATURE, JOINT_FEATURE))
    return (te.TimeItem('shell: patches and joints', 'setup', 1.0, 'guess',
                        (te.HostStream(10 * FLOAT64_CSR_ENTRY_BYTES * entries), te.PythonCalls(60 * count))),)


STRUCTURE_FEATURES = (
    FeatureType(PATCH_FEATURE, 'Patch in space', 'domain_condition', 'domain', params=_PATCH_PARAMS,
                summary='Places a drawn piece anywhere in space, flat or bent, so that several pieces make up a box, '
                        'a bracket or a ribbed panel.',
                description='Places the selected drawn domains in space: a drawn reference point goes to a position, '
                            'the drawn x and y directions to two perpendicular directions (flat), or x is bent to a '
                            'circle (cylinder). The normal, along which pressure pushes, is x direction cross y '
                            'direction. Domains without a patch keep the surface of the physics settings. Pieces that '
                            'touch in the drawing are one shell there and must meet in space along the same line (a '
                            'fold); others need a gap without material between them in the drawing and a joint where '
                            'they meet. The fields position_x, position_y, position_z show the placement; fields are '
                            'drawn on the flat drawing.',
                validate=_validate_patch, grids=(TRIANGLE_MESH,)),
    FeatureType(JOINT_FEATURE, 'Joint of pieces', 'boundary_condition', 'line', object_kinds=('line',),
                params=(_OUTLINES,),
                summary='Welds the selected lines together: pieces that meet along one line in space (corner, T, '
                        'cross).',
                description='Rigid joint of two or more lines that are one line in space, each a line object drawn '
                            "along an edge or inside a piece (or the outline of a domain): all six dofs are common, so "
                            'forces and moments pass. Matching nodes are merged (exact; lines of equal length and '
                            'element size on a uniform mesh); other nodes follow the coarser line by linear '
                            'interpolation along its edges, eliminated from the equations (all rigid motions and total '
                            'forces exact, a local error of the order of the element size at the line). Lines further '
                            'apart than 1e-6 of the structure stop the run with the largest gap and its place. Not '
                            'here: hinges, joints across a gap (mid-surfaces must meet), interpolated nodes of one '
                            'joint on interpolated nodes of another, interpolated nodes with large_deflection.',
                validate=_validate_joint, grids=(TRIANGLE_MESH,)),
)
