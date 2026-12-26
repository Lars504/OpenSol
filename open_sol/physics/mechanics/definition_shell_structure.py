"""Model-layer features of a shell built from several pieces (shell_patches.py, shell_ribs.py): patch (a drawn domain
placed in space), joint (lines on which pieces meet), rib (a beam along lines of the shell); their parameters,
validation and estimate items. Used by definition_shell."""
from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values
from .definition_laminate import LAYER_FEATURE
from .shell_patches import PATCH_SURFACES, Joint, ShellPatch
from .shell_ribs import (FORCE_COLUMNS, FORCE_UNITS, RibMaterial, RibSection, ShellRib, frame_section,
                         rectangle_section)

PATCH_FEATURE, JOINT_FEATURE, RIB_FEATURE = 'patch', 'joint', 'rib'
_SHAPES = ('rectangle', 'properties')
_SIDES = ('above', 'below', 'centred', 'offset')
_OWN = (('rib_material', ('own',)),)
_RECTANGLE = (('shape', ('rectangle',)),)
_PROPERTIES = (('shape', ('properties',)),)
_RIB_ELEMENT_BYTES = 8 * (8 * 12 * 12 + 60)     # transform, local and global blocks, K / M / K_sigma sums
_EDGES_PER_NODE = 3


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


def _positive(name, default, label, unit, help_text, tip, visible_if):
    return Param(name, 'float', default, label=label, unit=unit, min=0.0, min_exclusive=True, visible_if=visible_if,
                 help=help_text, tip=tip)


_RIB_PARAMS = (
    Param('shape', 'choice', 'rectangle', label='Cross section', choices=_SHAPES,
          choice_labels=(('rectangle', 'Rectangle (flat bar)'), ('properties', 'Section properties')),
          help='rectangle: width x height; properties: area, second moments, torsion constant and fibre distances of '
               'any symmetric profile.',
          tip='A flat bar given by width and height, or any profile given by its table values.'),
    _positive('width', 0.005, 'Width', 'm', 'Width of the bar in the shell surface, across the line.',
              'Thickness of the rib, measured along the shell.', _RECTANGLE),
    _positive('height', 0.02, 'Height', 'm', 'Height of the bar along the shell normal.',
              'How far the rib stands out from the shell.', _RECTANGLE),
    _positive('area', 1e-4, 'Area', 'm^2', 'Cross-section area A.', 'Area of the profile.', _PROPERTIES),
    _positive('second_moment', 3e-9, 'Second moment, out of the surface', 'm^4',
              'I about the centroid axis parallel to the shell surface and across the rib: bending of the rib out of '
              'the surface. The part of the distance to the shell (A e^2) comes from the offset, do not include it.',
              'Stiffness of the profile against bending out of the shell, about its own centre.', _PROPERTIES),
    _positive('second_moment_lateral', 2e-10, 'Second moment, in the surface', 'm^4',
              'I about the centroid axis along the shell normal: bending of the rib in the surface.',
              'Stiffness of the profile against sideways bending.', _PROPERTIES),
    _positive('torsion_constant', 7e-10, 'Torsion constant', 'm^4', 'St Venant constant J (not the polar moment for '
              'open or rectangular profiles).', 'Stiffness of the profile against twisting.', _PROPERTIES),
    _positive('fibre_above', 0.01, 'Upper fibre distance', 'm',
              'Distance from the centroid to the outer fibre on the side the shell normal points to (stresses only).',
              'Centre of the profile to its edge on the normal side.', _PROPERTIES),
    _positive('fibre_below', 0.01, 'Lower fibre distance', 'm',
              'Distance from the centroid to the outer fibre on the other side (stresses only).',
              'Centre of the profile to its edge on the other side.', _PROPERTIES),
    _positive('half_width', 0.0025, 'Half width', 'm', 'Half the width across the rib (lateral bending stress only).',
              'Half the width of the profile.', _PROPERTIES),
    Param('side', 'choice', 'above', label='Placement', choices=_SIDES,
          choice_labels=(('above', 'On the side of the normal'), ('below', 'On the other side'),
                         ('centred', 'Centred on the shell'), ('offset', 'Given offset')),
          help='Position of the centroid along the shell normal (pressure > 0 pushes along it): above / below: the rib '
               'touches the shell face there, e = +-(thickness / 2 + height / 2) (properties: the fibre distance '
               'towards the shell); centred: e = 0; offset: the eccentricity given. Layered shells take centred or '
               'offset.',
          tip='On which face of the shell the rib stands. This matters: a rib on one side stiffens far more than a '
              'centred one.'),
    Param('eccentricity', 'float', 0.0, label='Offset of the centroid', unit='m', visible_if=(('side', ('offset',)),),
          help='Centroid of the rib above the shell reference surface, along the normal (negative: below).',
          tip='Distance from the middle of the shell to the centre of the rib.'),
    Param('rib_material', 'choice', 'shell', label='Material', choices=('shell', 'own'),
          choice_labels=(('shell', 'Same as the shell'), ('own', 'Own constants')),
          help='shell: E, nu, rho and loss factor of the shell elements beside the line; own: the constants below.',
          tip='Use the material of the shell, or give the rib its own.'),
    _positive('youngs_modulus', 2.1e11, "Young's modulus", 'Pa', 'E of the rib.', 'Stiffness of the rib material.',
              _OWN),
    Param('poisson_ratio', 'float', 0.3, label="Poisson's ratio", unit='1', min=-1.0, max=0.5, min_exclusive=True,
          visible_if=_OWN, help='nu of the rib: G = E / (2 (1 + nu)).', tip='About 0.3 for metals.'),
    Param('rho', 'float', 7850.0, label='Density', unit='kg/m^3', min=0.0, visible_if=_OWN,
          help='Mass density of the rib (modes, dynamics, frequency response).', tip='Mass density of the rib.'),
    Param('loss_factor', 'float', 0.0, label='Loss factor', unit='1', min=0.0, visible_if=_OWN,
          help='Structural loss factor of the rib in the frequency_response study: E (1 + j eta).',
          tip='Material damping of the rib, used by the frequency response only.'),
    _OUTLINES)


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


def _rib_section(name, values, thickness, layered) -> RibSection:
    rectangle = values['shape'] == 'rectangle'
    above, below = ((0.5 * values['height'],) * 2 if rectangle else (values['fibre_above'], values['fibre_below']))
    side = values['side']
    if side in ('above', 'below') and layered:
        raise ValueError(f"rib '{name}': the thickness of a layered shell is that of its layers: set the placement to "
                         "'offset' and give the eccentricity")
    offset = {'above': 0.5 * thickness + below, 'below': -0.5 * thickness - above, 'centred': 0.0,
              'offset': values['eccentricity']}[side]
    if rectangle:
        return rectangle_section(values['width'], values['height'], offset)
    return RibSection(frame_section(values['area'], values['second_moment'], values['second_moment_lateral'],
                                    values['torsion_constant']),
                      float(offset), above, below, values['half_width'])


def _apply_rib(ctx, solver, feature_spec, values, selection):
    layered = any(feature.enabled and feature.type == LAYER_FEATURE
                  for feature in ctx.spec.physics_by_name(solver.name).features)
    section = _rib_section(feature_spec.name, values, solver.thickness, layered)
    material = (RibMaterial(values['youngs_modulus'], values['poisson_ratio'], values['rho'], values['loss_factor'])
                if values['rib_material'] == 'own' else None)
    lines = _lines(ctx, feature_spec, 'line', values)
    edges = [edge for _, ids in lines for edge in ids]
    return solver.add_rib(ShellRib(feature_spec.name, edges, section, material))


_RIB_COLUMNS = ('line', 'element', 'distance', 'X', 'Y', 'Z', *FORCE_COLUMNS)
_RIB_UNITS = ('', '', 'm', 'm', 'm', 'm', *FORCE_UNITS)


def _rib_result(session, solver, rib, feature_spec, options):
    rows = solver.rib_rows(rib)
    column = _RIB_COLUMNS.index
    return {'kind': 'table', 'columns': list(_RIB_COLUMNS), 'units': list(_RIB_UNITS), 'rows': rows,
            'max_axial_force': max((row[column('axial_force')] for row in rows), key=abs),
            'max_bending_moment': max((row[column('bending_moment')] for row in rows), key=abs),
            'max_stress': max(row[column('stress_largest')] for row in rows)}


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
    """Issues of the patches, joints and ribs of a shell as a whole."""
    issues = []
    ribs = _enabled(physics_spec, RIB_FEATURE)
    if ribs and settings_values.get('large_deflection'):
        issues.append(Issue('error', ('physics', physics_spec.name),
                            f"large_deflection has no ribs ({', '.join(rib.name for rib in ribs)}): model the rib as a "
                            'patch of the shell on a joint, or switch large_deflection off'))
    if _enabled(physics_spec, PATCH_FEATURE) and settings_values.get('closed_seam'):
        issues.append(Issue('info', ('physics', physics_spec.name),
                            'closed_seam joins x_lo to x_hi of the surface of the settings: keep the patches away '
                            'from those two faces'))
    if _enabled(physics_spec, LAYER_FEATURE):
        for rib in ribs:
            params = rib.params or {}
            if params.get('side', 'above') in ('above', 'below'):
                issues.append(Issue('error', feature_path(physics_spec, rib),
                                    "a layered shell: set the placement of the rib to 'offset' (or 'centred') and give "
                                    'the eccentricity'))
            if params.get('rib_material', 'shell') == 'shell':
                issues.append(Issue('warning', feature_path(physics_spec, rib),
                                    'the rib takes the drawn material, not that of the layers: set its material to '
                                    "'own' unless that is meant"))
    return issues


# ---- estimates ----
def structure_memory_items(physics_spec, mesh, entries) -> tuple:
    """Host items: the element arrays of the ribs (an upper bound: every edge of a square mesh's two middle lines per
    rib line) and the second copies of K and M while a joint is eliminated."""
    items = ()
    ribs = _enabled(physics_spec, RIB_FEATURE)
    if ribs:
        edges = 2 * sum(max(1, len(rib.selection)) for rib in ribs) * int(max(int(mesh.n_nodes), 1) ** 0.5)
        items += (('shell: rib elements (host)', edges * _RIB_ELEMENT_BYTES),)
    if _enabled(physics_spec, JOINT_FEATURE):
        items += (('shell: joints, reduced copies of K and M (host CSR)', 2 * FLOAT64_CSR_ENTRY_BYTES * entries),)
    return items


def structure_time_items(physics_spec, entries) -> tuple:
    if not (has_placement(physics_spec) or _enabled(physics_spec, RIB_FEATURE)):
        return ()
    count = sum(len(_enabled(physics_spec, kind)) for kind in (PATCH_FEATURE, JOINT_FEATURE, RIB_FEATURE))
    return (te.TimeItem('shell: patches, joints and ribs', 'setup', 1.0, 'guess',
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
                            'apart than 1e-6 of the structure (curved ones: than the arc over an edge) stop the run '
                            'with the largest gap and its place. Not '
                            'here: hinges, joints across a gap (mid-surfaces must meet), interpolated nodes of one '
                            'joint on interpolated nodes of another, interpolated nodes with large_deflection.',
                validate=_validate_joint, grids=(TRIANGLE_MESH,)),
    FeatureType(RIB_FEATURE, 'Rib (beam stiffener)', 'boundary_condition', 'line', object_kinds=('line',),
                params=_RIB_PARAMS, result_kind='table',
                summary='Adds a beam along the selected lines of the shell (rib, stringer, edge stiffener).',
                description='Two-node Timoshenko beams along the mesh edges of the selected lines, welded to the nodes '
                            'of the shell with a rigid offset of the centroid along its normal: axial, bending in '
                            'both directions, torsion; consistent mass with rotary inertia, geometric stiffness of the '
                            'axial force (linear_buckling, prestressed_modes), loss factor. Rib and shell agree '
                            'exactly for constant curvature and stretch, elsewhere up to O(h^2). '
                            "Result 'table': per element end line, element, distance (along the line), X, Y, Z, "
                            'axial_force (tension > 0), shear_force and bending_moment out of the surface, '
                            'torsion_moment, shear_force_lateral, bending_moment_lateral, stress_above and '
                            'stress_below (outer fibre on the side of the normal and on the other side), '
                            'stress_largest (|stress| with the lateral bending); extras max_axial_force, '
                            'max_bending_moment, max_stress (frequency_response: of the real part). Curved lines are '
                            'chords with the length of the shell line. Not here: large_deflection, thermal strain and '
                            'film stress of the rib itself, warping.',
                apply=_apply_rib, result=_rib_result, validate=_outline_issues, grids=(TRIANGLE_MESH,)),
)
