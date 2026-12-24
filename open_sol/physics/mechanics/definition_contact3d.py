"""Contact features of the 'nonlinear_solid_3d' type (definition_nonlinear_solid3d imports CONTACT_FEATURES_3D):
rigid_contact (a rigid moving plane, sphere or cylinder; contact3d.RigidPlaneContact3D, round_obstacles3d) and
contact_pair (mortar contact between two deformable bodies of the physics; contact_pair3d.MortarContactPair3D), both with
Coulomb friction: Params, apply, results and validation. The Params shared with 2D come from definition_contact."""
import math

from ...core.constants import TETRAHEDRON_MESH
from ...fem.object_surfaces import object_facets
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_common import plain_value
from .definition_contact import (_FRICTION_TEXT, STOP_TEXT, _friction_params, _method_param, _penalty_param,
                                 contact_facets)
from .definition_object_surfaces import CUT_TEXT
from .round_obstacles3d import CONTACT_SHAPES_3D, ROUND_SHAPES

_AXES = ('x', 'y', 'z')
_AXIAL_SHAPES = tuple(shape for shape, (_, axial) in ROUND_SHAPES.items() if axial)
_PLANE_ONLY = (('shape', ('plane',)),)
_SIZE_TEXT = ('the mean size (side of the equilateral triangle of the same area) of the {faces} at the node')
_TABLE_TEXT = ("Result 'table' [feature, F_x, F_y, F_z, F_n, gap_min, pressure_max, contact_area, F_t, stick_area] of "
               'the last solve with the same extras')


# ---- rigid_contact ----
def _apply_contact(ctx, solver, feature_spec, values, selection):
    from .definition_nonlinear_solid import _time_function   # its package imports this module's importer
    shape = values['shape']
    round_values = {}
    if shape != 'plane':
        round_values['radius'] = ctx.eval_scalar(values['radius'])
    if shape in _AXIAL_SHAPES:
        round_values['axis'] = tuple(ctx.eval_scalar(values[f'axis_{axis}']) for axis in _AXES)
    motions = [_time_function(ctx, values[f'motion_{axis}']) for axis in _AXES]
    point, normal = (tuple(ctx.eval_scalar(values[f'{name}_{axis}']) for axis in _AXES) for name in ('point', 'normal'))
    faces = contact_facets(ctx, solver, selection, (point, normal) if shape == 'plane' else None)
    return solver.add_contact(feature_spec.name, faces, point, normal,
                              lambda t: tuple(motion(t) for motion in motions), values['penalty_factor'],
                              values['method'], friction=values['friction_coefficient'],
                              tangential_factor=values['tangential_factor'], shape=shape, **round_values)


def _contact_result(session, solver, contact, feature_spec, options):
    return solver.contact_table(contact)


def _validate_contact(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    shape = values.get('shape', 'plane')

    def zero(name):
        vector = [plain_value(values.get(f'{name}_{axis}'), vctx.parameters) for axis in _AXES]
        return None not in vector and math.hypot(*vector) == 0.0
    if shape == 'plane':
        return [Issue('error', path, 'the plane normal (normal_x, normal_y, normal_z) is zero')] if zero('normal') else []
    issues = []
    radius = plain_value(values.get('radius'), vctx.parameters)
    if values.get('radius') is None or (radius is not None and not radius > 0.0):
        issues.append(Issue('error', path, f'a {shape} needs a radius > 0'))
    if shape in _AXIAL_SHAPES and zero('axis'):
        issues.append(Issue('error', path, f'the axis of the {shape} (axis_x, axis_y, axis_z) is zero'))
    return issues


# ---- contact_pair ----
def _apply_contact_pair(ctx, solver, feature_spec, values, selection):
    distance = values.get('search_distance')
    return solver.add_contact_pair(feature_spec.name, contact_facets(ctx, solver, selection),
                                   object_facets(ctx, solver, list(values['master'])), values['penalty_factor'],
                                   values['method'], friction=values['friction_coefficient'],
                                   tangential_factor=values['tangential_factor'],
                                   search_distance=None if distance is None else ctx.eval_scalar(distance),
                                   contact_offset=ctx.eval_scalar(values['contact_offset']))


def _boxes_meet(first, second) -> bool:
    """True when two 'box' shapes touch or overlap (resolved values; corners in any order)."""
    for axis in _AXES:
        low, high = zip(*(sorted((shape.values[f'{axis}0'], shape.values[f'{axis}1'])) for shape in (first, second)))
        if max(low) - min(high) > 1e-9 * (max(high) - min(low)):
            return False
    return True


def _validate_contact_pair(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    master, slave = list(values.get('master') or ()), list(feature_spec.selection)
    if not master:
        return [Issue('error', path, 'contact_pair needs a master: the objects whose faces the selected (slave) faces '
                                     'press against')]
    shared = sorted(set(master) & set(slave))
    if shared:
        return [Issue('error', path, f"{', '.join(shared)} is both slave (selection) and master: self-contact is not "
                                     'supported; select the two bodies separately')]
    boxes = {name: vctx.shapes[name] for name in master + slave
             if name in vctx.shapes and vctx.shapes[name].kind == 'box'}
    welded = [f'{name} and {other}' for name in slave for other in master
              if name in boxes and other in boxes and _boxes_meet(boxes[name], boxes[other])]
    if welded:
        return [Issue('warning', path, f"{', '.join(welded)} touch or overlap: touching objects share their mesh nodes "
                                       '(welded) and the build refuses them, unless a later void object parts them. '
                                       'Draw a clearance about one element thick between the bodies and set '
                                       'contact_offset to it')]
    return []


# ---- Params ----
def _place_param(name, default, label, help_text, tip, visible_if=()):
    return Param(name, 'float', default, label=label, unit='m' if name.startswith('point') else '1', help=help_text,
                 tip=tip, visible_if=visible_if)


def _motion_param(axis):
    return Param(f'motion_{axis}', 'float', 0.0, label=f'Motion {axis}', unit='m', time_dependent=True,
                 help=f'Rigid translation of the obstacle along {axis} (may use t; stationary: ramped over load_steps).',
                 tip=f'How far the obstacle has moved along {axis}.')


CONTACT_FEATURES_3D = (
    FeatureType('rigid_contact', 'Rigid contact', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('shape', 'choice', 'plane', label='Obstacle', choices=CONTACT_SHAPES_3D,
                              choice_labels=(('plane', 'Plane'), ('sphere', 'Sphere (solid outside)'),
                                             ('socket', 'Socket (solid inside a sphere)'),
                                             ('cylinder', 'Cylinder (solid outside)'),
                                             ('bore', 'Bore (solid inside a cylinder)')),
                              help='plane: the half-space behind a plane through (point_x, point_y, point_z) with normal '
                                   '(normal_x, normal_y, normal_z) towards the solid; sphere: a rigid ball of radius '
                                   'about the point, the solid outside it (an indenter); socket: the solid inside the '
                                   'sphere; cylinder: an endless rigid cylinder of radius along (axis_x, axis_y, '
                                   'axis_z) through the point, the solid outside it (a roller, a pin in a hole); bore: '
                                   'the solid inside the cylinder (a shaft in a hole). All smooth: no end faces.',
                              tip='Shape of the rigid body the selected faces press against.'),
                        *(_place_param(f'point_{axis}', 0.0, f'Point / centre {axis}',
                                       'A point of the plane, the centre of the sphere or a point on the cylinder axis, '
                                       'at t = 0.', f'A point on the plane, the centre or a point on the axis, {axis}.')
                          for axis in _AXES),
                        *(_place_param(f'normal_{axis}', 1.0 if axis == 'z' else 0.0, f'Normal {axis}',
                                       'Plane normal pointing towards the solid (normalised; plane only).',
                                       f'Normal of the plane, towards the solid, {axis}.', _PLANE_ONLY)
                          for axis in _AXES),
                        Param('radius', 'float', None, label='Radius', unit='m', min=0.0, min_exclusive=True,
                              optional=True, visible_if=(('shape', tuple(ROUND_SHAPES)),),
                              help='Radius of the sphere, socket, cylinder or bore.',
                              tip='Radius of the round obstacle.'),
                        *(_place_param(f'axis_{axis}', 1.0 if axis == 'z' else 0.0, f'Axis {axis}',
                                       'Direction of the cylinder axis (normalised; cylinder and bore only).',
                                       f'Direction of the axis of the cylinder, {axis}.', (('shape', _AXIAL_SHAPES),))
                          for axis in _AXES),
                        *(_motion_param(axis) for axis in _AXES),
                        _method_param(),
                        _penalty_param(_SIZE_TEXT.format(faces='contact faces')),
                        *_friction_params()),
                summary='Keeps the selected faces from passing through a rigid plane, sphere or cylinder that may move, '
                        'optionally with friction.',
                description='Contact of the selected outer faces / object interface faces with a rigid obstacle through '
                            'or about (point_x, point_y, point_z) + motion(t): plane with normal n towards the solid, '
                            'gap g = (x - x_plane) . n; sphere / cylinder g = distance to the centre / axis - radius, '
                            'socket / bore radius - that distance; at the nodes of the '
                            'deformed faces (lumped area weights: P1 A / 3 per corner, P2 A / 12 per corner and A / 4 '
                            'per edge node), pressure p = eps <-g> (penalty) or <lambda - eps g> (augmented '
                            'Lagrangian), traction p n + q on the solid, q the friction vector along the surface '
                            '(round shapes: slip = the arc from the last position on the surface; an increment that slides a pressed '
                            'point more than a quarter turn round a sphere is halved). '
                            f'{CUT_TEXT} {STOP_TEXT} '
                            f'{_FRICTION_TEXT} A solid held only by contact is refused at assembly: hold or prescribe '
                            f'it elsewhere. {_TABLE_TEXT}: the force of the obstacle on the solid, its normal part '
                            'F_n and the size F_t of its part in the plane, N (round shapes: the sums of the sizes of '
                            'the normal / friction forces at the points); gap m; pressure Pa, the corner pressure '
                            'recovered from the nodal forces; contact_area / stick_area the active / sticking lumped '
                            'area, m^2.',
                apply=_apply_contact, result=_contact_result, validate=_validate_contact, grids=(TETRAHEDRON_MESH,)),
    FeatureType('contact_pair', 'Contact pair', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('master', 'names', (), label='Master objects', ref_kind='geometry',
                              help='Domain objects whose faces the selected (slave) faces press against; at least one, '
                                   'none of them in the selection (no self-contact). Take the more coarsely meshed or '
                                   'stiffer body as the master.',
                              tip='The other body: the objects the selected faces touch.'),
                        _method_param(),
                        _penalty_param(_SIZE_TEXT.format(faces='slave faces')),
                        *_friction_params(),
                        Param('contact_offset', 'float', 0.0, label='Contact offset', unit='m', min=0.0,
                              help='Gap of the drawn surfaces at which they touch: the gap is counted from it, so a '
                                   'meshed void clearance of this thickness is closed from the start. The surfaces '
                                   'stay this far apart in the results.',
                              tip='Distance between the drawn surfaces that counts as touching: set it to the empty '
                                  'gap left between the two bodies in the geometry.'),
                        Param('search_distance', 'float', None, label='Search distance', unit='m', min=0.0,
                              min_exclusive=True, optional=True,
                              help='Margin of the candidate search beyond contact_offset (empty: half the mean size of '
                                   'the contact faces). An increment in which the bodies move against each other by '
                                   'about this much is halved; a penetration deeper than it is not seen. Larger: fewer '
                                   'cut steps, a wider and slower tangent.',
                              tip='How far the two bodies may move against each other within one step; empty chooses '
                                  'it from the mesh.')),
                summary='Lets two bodies of this physics press and slide on each other without passing through, '
                        'optionally with friction.',
                description='Deformable-deformable contact of the selected (slave) object faces / outer faces with the '
                            'faces of the master objects: single-pass segment-to-segment mortar (a constant pressure '
                            'passes between non-matching meshes; force and moment balance exactly), multipliers at the '
                            'corners of the slave faces, linear between them, weighted gap by closest-point projection '
                            'onto the deformed master, pressure p_A = <lambda_A - eps_A g_A> with the mean gap g_A of '
                            'the covered part around the corner, nominal (per undeformed slave area). The bodies must '
                            'not share mesh nodes: draw them apart by a void clearance (elements of youngs_modulus 0) '
                            'and close it with contact_offset, else they are welded and refused; each body needs a '
                            f'support in every direction (contact does not hold it at assembly). {CUT_TEXT} '
                            f'{_FRICTION_TEXT} The '
                            'friction traction and slip are vectors in the tangent plane of the master. The faces are '
                            'flat: refine curved contact surfaces until h^2 / (8 R) is small against the approach of '
                            'the bodies. Self-contact is not supported. The Newton tangent is indefinite (LDL^T '
                            f'factor). {_TABLE_TEXT}: the force of the master on the slave body, F_n the integral of '
                            'the pressure, F_t the size of the summed friction force, N; gap_min m, counted from '
                            'contact_offset; pressure Pa; contact_area / stick_area the pressed / sticking covered '
                            'slave area, m^2.',
                apply=_apply_contact_pair, result=_contact_result, validate=_validate_contact_pair,
                grids=(TETRAHEDRON_MESH,)),
)
