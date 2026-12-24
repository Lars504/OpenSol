"""Contact features of the 'nonlinear_solid' type (definition_nonlinear_solid imports CONTACT_FEATURES): rigid_contact
(a rigid plane, disc or bore, moving, with Coulomb friction; contact.RigidPlaneContact), contact_pair (mortar contact
between two deformable bodies of the physics; contact_pair.MortarContactPair) and self_contact (an outline against
itself; self_contact.SelfContact): Params, apply, results and validation."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.mirror import mirror_faces, physics_mirror_faces
from ...fem.object_surfaces import object_facets, selected_facets, surface_facets
from ...model.schema import FeatureType, Issue, Param, feature_path
from .contact import CONTACT_METHODS, CONTACT_SHAPES
from .definition_common import plain_value
from .definition_object_surfaces import CUT_TEXT

PAIR_FEATURES = ('contact_pair', 'self_contact')   # mortar pairs: candidate rows, a new pattern per increment

_CIRCLES = (('shape', ('disc', 'bore')),)
_ON_PLANE = 1e-6        # of the window width: a rigid plane this close to a mirror plane lies on it
STOP_TEXT = ('A rigid plane that lies on a mirror plane made by another physics, with no Symmetry of this solid there, '
             'stops the body on it: the part of the outline on that plane then takes part.')
_TABLE_TEXT = ("Result 'table' [feature, F_x, F_y, F_n, gap_min, pressure_max, contact_length, F_t, stick_length] of "
               'the last solve with the same extras: F_n / F_t the sums of the normal / tangential (friction) nodal '
               'forces, N/m per m of depth or N axisymmetric; gap m; pressure Pa; contact_length / stick_length the '
               'pressed / sticking arc length, m.')
_FRICTION_TEXT = ('Coulomb friction (Laursen-Simo return map, symmetrised): the bound mu p is frozen within each Newton '
                  'solve and updated between them, so friction always runs rounds (contact_iterations, '
                  'contact_tolerance) like the augmented Lagrangian; stick |q| < mu p keeps the tangential position '
                  '(penalty: up to an elastic slip q / eps_T, augmented: exactly), slip sets |q| = mu p against the '
                  'slip. A stationary study ramps every load proportionally: loading in sequence (press, then shift) '
                  'needs a time_dependent study with ramps of t such as min(t, 1) and max(t - 1, 0).')


def _motion_param(name, axis, extra=''):
    return Param(name, 'float', 0.0, label=f'Motion {axis}', unit='m', time_dependent=True,
                 help=f'Rigid translation of the obstacle along {axis} (may use t){extra}.',
                 tip=f'How far the obstacle has moved along {axis} (may vary with time t).')


def _method_param():
    return Param('method', 'choice', 'penalty', label='Method', choices=CONTACT_METHODS,
                 choice_labels=(('penalty', 'Penalty'), ('augmented_lagrangian', 'Augmented Lagrangian')),
                 help='penalty: p = eps <-g> (penetration p / eps remains); augmented_lagrangian: Uzawa rounds p = '
                      '<lambda - eps g> until the pressures settle (contact_iterations, contact_tolerance): the '
                      'penetration vanishes.',
                 tip='How the no-penetration condition is enforced: penalty leaves a small overlap, augmented '
                     'Lagrangian removes it with a few extra solves.')


def _penalty_param(scale_text):
    return Param('penalty_factor', 'float', 100.0, label='Penalty factor', unit='1', min=0.0, min_exclusive=True,
                 help=f'eps = penalty_factor x the largest youngs_modulus / {scale_text} [Pa/m]. Larger: less '
                      'penetration, harder Newton.',
                 tip='Stiffness of the contact penalty relative to the material.')


def _search_param(sides):
    return Param('search_distance', 'float', None, label='Search distance', unit='m', min=0.0, min_exclusive=True,
                 optional=True,
                 help='Margin of the candidate search (empty: twice the longest contact edge). Pairs are searched at the '
                      'start of every increment; an increment in which a contact node moves more than half of it is '
                      'halved. Larger: fewer cut steps, wider pattern rows (at most 45 candidate master edges per slave '
                      'node).',
                 tip=f'How far apart {sides} may be and still be checked for contact; empty chooses it from the mesh.')


def _friction_params():
    return (Param('friction_coefficient', 'float', 0.0, label='Friction coefficient', unit='1', min=0.0,
                  help=f'Coulomb mu (0: frictionless). {_FRICTION_TEXT}',
                  tip='Ratio of the largest sideways friction force to the pressing force; 0 for frictionless '
                      'sliding.'),
            Param('tangential_factor', 'float', 1.0, label='Tangential penalty factor', unit='1', min=0.0,
                  min_exclusive=True,
                  help='eps_T / eps of the stick penalty (friction only). Larger: less elastic slip while sticking '
                       '(penalty), stiffer rounds.',
                  tip='Stiffness that holds sticking points in place, relative to the contact penalty.'))


# ---- the surface in contact ----
def _stopping_planes(ctx, solver, point, normal) -> set:
    """Mirror planes of the model that are the rigid plane (point, normal towards the solid) itself and that this solid
    does not set: its body ends there instead of going on into its image."""
    own = physics_mirror_faces(ctx.spec, ctx.spec.physics_by_name(solver.name))
    window, normal = np.asarray(solver.domain.mesh.window, dtype=np.float64), np.asarray(normal, dtype=np.float64)
    dimensions = normal.size
    planes = set()
    for face in set(mirror_faces(ctx.spec)) - set(own):
        axis, high = 'xyz'.index(face[0]), face.endswith('hi')
        width = window[axis + dimensions] - window[axis]
        inward = -normal[axis] if high else normal[axis]
        if (inward >= (1.0 - 1e-9) * np.linalg.norm(normal) and inward > 0.0
                and abs(point[axis] - window[axis + dimensions * high]) <= _ON_PLANE * width):
            planes.add(face)
    return planes


def contact_facets(ctx, solver, selection, rigid_plane=None) -> np.ndarray:
    """Mesh facets in contact: outer faces whole, of objects the surface part (object_surfaces). A facet on a cut would
    add its lumped weight to the nodes the contact zone has on the plane: the same force, a smaller pressure.
    rigid_plane: (point, normal) of a rigid plane, which keeps the facets on a mirror plane it lies on
    (_stopping_planes)."""
    stopping = _stopping_planes(ctx, solver, *rigid_plane) if rigid_plane and selection.objects else set()
    if not stopping:
        return selected_facets(ctx, solver, selection)
    drawn = ctx.boundary_faces if solver.domain.grid_kind == TETRAHEDRON_MESH else ctx.boundary_edges
    surface = surface_facets(solver, drawn(selection.objects), set(mirror_faces(ctx.spec)) - stopping)
    return np.union1d(drawn(selection.outer_faces), surface)


# ---- rigid_contact ----
def _apply_contact(ctx, solver, feature_spec, values, selection):
    from .definition_nonlinear_solid import _time_function   # definition_nonlinear_solid imports this module
    motion_x, motion_y = _time_function(ctx, values['motion_x']), _time_function(ctx, values['motion_y'])
    shape = values['shape']
    radius = None if shape == 'plane' else ctx.eval_scalar(values['radius'])
    point = (ctx.eval_scalar(values['point_x']), ctx.eval_scalar(values['point_y']))
    normal = (ctx.eval_scalar(values['normal_x']), ctx.eval_scalar(values['normal_y']))
    edges = contact_facets(ctx, solver, selection, (point, normal) if shape == 'plane' else None)
    return solver.add_contact(feature_spec.name, edges, point, normal,
                              lambda t: (motion_x(t), motion_y(t)), values['penalty_factor'], values['method'],
                              friction=values['friction_coefficient'], tangential_factor=values['tangential_factor'],
                              shape=shape, radius=radius)


def _contact_result(session, solver, contact, feature_spec, options):
    return solver.contact_table(contact)


def _validate_contact(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    shape = values.get('shape', 'plane')
    if shape == 'plane':
        normal = [plain_value(values.get(name), vctx.parameters) for name in ('normal_x', 'normal_y')]
        if None not in normal and math.hypot(*normal) == 0.0:
            return [Issue('error', path, 'the plane normal (normal_x, normal_y) is zero')]
        return []
    radius = plain_value(values.get('radius'), vctx.parameters)
    if values.get('radius') is None or (radius is not None and not radius > 0.0):
        return [Issue('error', path, f'a {shape} needs a radius > 0')]
    return []


# ---- contact_pair ----
def _apply_contact_pair(ctx, solver, feature_spec, values, selection):
    distance = values.get('search_distance')
    return solver.add_contact_pair(feature_spec.name, contact_facets(ctx, solver, selection),
                                   object_facets(ctx, solver, list(values['master'])), values['penalty_factor'],
                                   values['method'], friction=values['friction_coefficient'],
                                   tangential_factor=values['tangential_factor'],
                                   search_distance=None if distance is None else ctx.eval_scalar(distance))


def _validate_contact_pair(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    master = list(values.get('master') or ())
    if not master:
        return [Issue('error', path, 'contact_pair needs a master: the objects whose outlines the selected (slave) '
                                     'edges press against')]
    shared = sorted(set(master) & set(feature_spec.selection))
    if shared:
        return [Issue('error', path, f"{', '.join(shared)} is both slave (selection) and master: select the two bodies "
                                     'separately, or use a Self-contact feature for an outline that touches itself')]
    return []


# ---- self_contact ----
def _apply_self_contact(ctx, solver, feature_spec, values, selection):
    distance = values.get('search_distance')
    return solver.add_self_contact(feature_spec.name, contact_facets(ctx, solver, selection),
                                   values['penalty_factor'], values['method'], friction=values['friction_coefficient'],
                                   tangential_factor=values['tangential_factor'],
                                   search_distance=None if distance is None else ctx.eval_scalar(distance))


CONTACT_FEATURES = (
    FeatureType('rigid_contact', 'Rigid contact', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('shape', 'choice', 'plane', label='Obstacle', choices=CONTACT_SHAPES,
                              choice_labels=(('plane', 'Plane'), ('disc', 'Disc (solid outside)'),
                                             ('bore', 'Bore (solid inside)')),
                              help='plane: the half-space behind a line through (point_x, point_y) with normal '
                                   '(normal_x, normal_y) towards the solid; disc: a rigid circle of radius centred at '
                                   '(point_x, point_y), the solid outside it (an indenter, a roller; a sphere '
                                   'axisymmetric with the centre on the axis); bore: the solid inside the circle (a '
                                   'shaft in a hole, a die).',
                              tip='Shape of the rigid body the selected edges press against.'),
                        Param('point_x', 'float', 0.0, label='Point / centre x', unit='m',
                              help='A point of the plane, or the circle centre, at t = 0.',
                              tip='A point on the plane, or the centre of the circle, x.'),
                        Param('point_y', 'float', 0.0, label='Point / centre y', unit='m',
                              help='A point of the plane, or the circle centre, at t = 0.',
                              tip='A point on the plane, or the centre of the circle, y.'),
                        Param('normal_x', 'float', 0.0, label='Normal x', unit='1',
                              visible_if=(('shape', ('plane',)),),
                              help='Plane normal pointing towards the solid (normalised; plane only).',
                              tip='Normal of the plane, towards the solid, x.'),
                        Param('normal_y', 'float', 1.0, label='Normal y', unit='1',
                              visible_if=(('shape', ('plane',)),),
                              help='Plane normal pointing towards the solid (normalised; plane only).',
                              tip='Normal of the plane, towards the solid, y.'),
                        Param('radius', 'float', None, label='Radius', unit='m', min=0.0, min_exclusive=True,
                              optional=True, visible_if=_CIRCLES, help='Circle radius (disc, bore).',
                              tip='Radius of the rigid circle.'),
                        _motion_param('motion_x', 'x'),
                        _motion_param('motion_y', 'y', '; stationary: ramped over load_steps'),
                        _method_param(),
                        _penalty_param('the mean length of the contact edges at the node'),
                        *_friction_params()),
                summary='Keeps the selected edges from passing through a rigid plane or circle that may move, '
                        'optionally with friction.',
                description='Contact of the selected outer faces / object outlines with a rigid obstacle moved by '
                            'motion(t): a plane (normal towards the solid), a disc (the solid outside a circle) or a '
                            'bore (the solid inside it). Gap g at the nodes of the deformed boundary (lumped '
                            'weights), pressure p = eps <-g> (penalty) or <lambda - eps g> (augmented Lagrangian), '
                            'traction p grad g + q grad s on the solid, q the friction traction along the obstacle '
                            '(plane: s along tau = (n_y, -n_x); circle: counter-clockwise arc). '
                            f'{CUT_TEXT} {STOP_TEXT} '
                            f'{_FRICTION_TEXT} A solid held only by contact is refused at assembly: hold or prescribe '
                            'it elsewhere in both directions. A circle makes the Newton tangent indefinite (LDL^T '
                            f'factor). {_TABLE_TEXT}',
                apply=_apply_contact, result=_contact_result, validate=_validate_contact, grids=(TRIANGLE_MESH,)),
    FeatureType('contact_pair', 'Contact pair', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('master', 'names', (), label='Master objects', ref_kind='geometry',
                              help='Domain objects whose outlines the selected (slave) edges press against; at '
                                   'least one, none of them in the selection (one outline against itself: '
                                   'Self-contact).',
                              tip='The other body: the objects the selected edges touch.'),
                        _method_param(),
                        _penalty_param('the mean length of the slave edges at the node'),
                        *_friction_params(),
                        _search_param('the two bodies')),
                summary='Lets two bodies of this physics press and slide on each other without passing through, '
                        'optionally with friction.',
                description='Deformable-deformable contact of the selected (slave) outer faces / object outlines '
                            'with the outlines of the master objects: single-pass segment-to-segment mortar (it '
                            'passes the patch test on non-matching meshes), multipliers at the slave nodes, weighted '
                            'gap G_A = int N_A g dS (g by closest-point projection onto the deformed master), pressure '
                            'p_A = <lambda_A - eps_A G_A / m_A>, the consistent tangent with the projection terms. '
                            'The bodies must not share mesh nodes: draw them apart by a void clearance (elements of '
                            'youngs_modulus 0), else they are welded and refused; each body needs a support in both '
                            f'directions (contact does not hold it at assembly). {CUT_TEXT} {_FRICTION_TEXT} Friction '
                            'slip is measured along the master outline (reference arc length). An outline that '
                            'touches itself: Self-contact. '
                            f'The Newton tangent is indefinite (LDL^T factor). {_TABLE_TEXT} (F_x, F_y: the force of '
                            'the master on the slave body.)',
                apply=_apply_contact_pair, result=_contact_result, validate=_validate_contact_pair,
                grids=(TRIANGLE_MESH,)),
    FeatureType('self_contact', 'Self-contact', 'boundary_condition', 'boundary', result_kind='table',
                params=(_method_param(),
                        _penalty_param('the mean length of the contact edges at the node'),
                        *_friction_params(),
                        _search_param('two parts of the outline')),
                summary='Keeps an outline from passing through itself, e.g. a strip that folds or a slot that closes, '
                        'optionally with friction.',
                description='Contact of the selected outer faces / object outlines with themselves: select the objects '
                            'whose outline touches itself (for a closing slot or hole the void object is enough). Edges '
                            'inside the body take no part. The mortar method of Contact pair, each pair of opposite '
                            'edges in one direction: the edge that comes first along the outline (reference arc length '
                            'from the freest point of a closed outline) is the slave. Edges that share a node are left '
                            'out, so the last edges at a sharp notch stay open; so are the two faces of a thin wall. '
                            'An overlap of more than 0.05 edge lengths stops the run (raise penalty_factor or take the '
                            'augmented Lagrangian). The two sides need not have matching meshes; they are apart by void '
                            f'(youngs_modulus 0) as drawn. {CUT_TEXT} {_FRICTION_TEXT} With quadratic elements the '
                            'nodes that carry pressure are settled by rounds too (contact_iterations). '
                            'Two faces that land all at once can take many step cuts. The Newton tangent is indefinite '
                            f'(LDL^T factor). {_TABLE_TEXT} (F_x, F_y: the summed force on the slave sides of all contact '
                            'zones, which may cancel: read F_n.)',
                apply=_apply_self_contact, result=_contact_result, grids=(TRIANGLE_MESH,)),
)
