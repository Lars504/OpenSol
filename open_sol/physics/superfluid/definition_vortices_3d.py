"""The vortex features of the 3D superfluid film type: vortices and persistent currents on the surface of a solid,
their tables and the splitting of the waves that run with and against the flow."""
# Runtime: vortices_surface.SurfaceVortices. The features have the names of their planar relatives (definition_vortices), whose
# refusals by other topics (filled volumes, corner helium, mode_nonlinearity) therefore hold here too.
from functools import partial

from ...core.constants import TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICS_STUDY, STATIONARY_STUDY,
                             FeatureType, Issue, Param, feature_path)
from .definition_common import SURFACE_TYPE_NAME, enabled
from .definition_vortices import (_CORE_RADIUS, _ON_A_SOLID, CURRENT_FEATURE, FLOW_TABLE_FEATURE, SOLVED_TEXT,
                                  SPLITTING_FEATURE, START_FEATURE, VORTEX_FEATURE, VORTEX_TABLE_FEATURE, _START_FROM,
                                  _START_TIME, _apply_hole_current, _apply_splitting, _apply_start, _apply_table,
                                  _hole_marks_text, _require_solved, _table, _validate_quantum_number,
                                  _validate_splitting, _validate_start, _vortices, body_start_result)
from .definition_vortices import _splitting_result as _planar_splitting_result

STUDIES_WITH_FLOW = (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, OPTOMECHANICS_STUDY)
_GRIDS = (TETRAHEDRON_MESH,)
_PLACE = (('x', 'm'), ('y', 'm'), ('z', 'm'))
_SPLITTING_COLUMNS = (('resonance_at_rest', '1'), ('frequency_at_rest', 'Hz'), ('source', '1'), ('number', '1'), *_PLACE,
                      ('quantum_number', '1'), ('splitting_at_rest', 'Hz'), ('first_order_splitting', 'Hz'),
                      ('solved_splitting', 'Hz'), ('axis_x', '1'), ('axis_y', '1'), ('axis_z', '1'))
_VORTEX_COLUMNS = (('source', '1'), ('number', '1'), *_PLACE, ('quantum_number', '1'), ('axis', '1'),
                   ('velocity_x', 'm/s'), ('velocity_y', 'm/s'), ('velocity_z', 'm/s'), ('edge_distance', 'm'),
                   ('velocity_error', 'm/s'))
_START_COLUMNS = (('source', '1'), ('number', '1'), ('earlier_number', '1'), *_PLACE, ('quantum_number', '1'),
                  ('held', '1'), ('earlier_x', 'm'), ('earlier_y', 'm'))
_FLOW_COLUMNS = (('kinetic_energy', 'J'), *((f'angular_momentum_{axis}', 'kg m^2/s') for axis in 'xyz'),
                 ('largest_speed', 'm/s'), ('largest_speed_over_third_sound', '1'))


# ---- apply ----
def _apply_vortex(ctx, solver, feature_spec, values, selection):
    if not values['positions']:
        raise ValueError(f"{VORTEX_FEATURE} '{feature_spec.name}': type positions")
    _vortices(solver).add_vortices(feature_spec.name, values['positions'],
                                   [int(values['quantum_number'])] * len(values['positions']))
    return None


# ---- results ----
def _splitting_result(session, solver, record, feature_spec, options):
    return _planar_splitting_result(session, solver, record, feature_spec, options, _SPLITTING_COLUMNS)


def _vortex_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    vortices = solver.vortices
    return _table(_VORTEX_COLUMNS, vortices.rows(core_radius), warnings=vortices.unsure_speeds(core_radius))


def _flow_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    totals = solver.vortices.totals(core_radius)
    return _table(_FLOW_COLUMNS, [[totals['kinetic_energy'], *map(float, totals['angular_momentum']),
                                   *solver.vortices.fastest()]])


# ---- validation ----
def _validate_vortex(vctx, physics_spec, feature_spec, values):
    path, issues = feature_path(physics_spec, feature_spec), _validate_quantum_number(vctx, physics_spec, feature_spec, values)
    if not values['positions']:
        issues.append(Issue('error', path, 'has no place: type positions on the surface of the coated object'))
    if abs(values['quantum_number']) > 1:
        issues.append(Issue('info', path, 'a vortex of several quanta costs more energy than as many single ones and falls apart '
                                          'in a real film; only around a hole do several stay together (persistent_current)'))
    return issues


def _validate_current(vctx, physics_spec, feature_spec, values):
    problem = _hole_marks_text(bool(feature_spec.selection), values)
    return [Issue('error', feature_path(physics_spec, feature_spec), problem)] if problem else []


def validate(vctx, physics_spec, values) -> list:
    """What the flow on a 3D film does not go with (filled volumes, corner helium, mode_nonlinearity: refused there)."""
    if physics_spec.type != SURFACE_TYPE_NAME:
        return []
    flows = enabled(physics_spec, VORTEX_FEATURE, CURRENT_FEATURE, START_FEATURE)
    if not flows:
        return [Issue('info', feature_path(physics_spec, feature), 'the film has no vortex and no persistent current: every '
                                                                   'value will be 0, a splitting has no rows')
                for feature in enabled(physics_spec, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE)]
    problems, mirrors = [], mirror_faces(vctx.spec)
    if mirrors:
        problems.append(f"the model is cut by a mirror plane ({', '.join(mirrors)}): a flow is not even about it. Draw the "
                        'whole object')
    if vctx.study_type not in STUDIES_WITH_FLOW:
        problems.append(f"a flow on a 3D film works in {', '.join(STUDIES_WITH_FLOW)} studies (this study: {vctx.study_type}): "
                        'change the study or disable the feature')
    return [Issue('error', feature_path(physics_spec, feature), text) for feature in flows for text in problems]


# ---- features ----
_QUANTUM_NUMBER = Param(
    'quantum_number', 'int', 1, label='Circulation quanta', min=-10000, max=10000,
    help='Circulation in units of h / m_4 = 9.97e-8 m^2/s. Not 0. A vortex > 0: counter-clockwise seen from outside the solid. '
         'A current > 0: counter-clockwise seen from the + side of the axis (x, y or z) nearest to the axis of the hole.',
    tip='How many quanta the flow turns with. Positive: counter-clockwise, negative: clockwise.')
SURFACE_FEATURES = (
    FeatureType(
        VORTEX_FEATURE, 'Vortex', 'domain_condition', None,
        params=(_QUANTUM_NUMBER,
                Param('positions', 'table', None, label='Positions', optional=True, columns=_PLACE,
                      help='One vortex per row, on the surface of a coated object (up to a quarter of a mesh face off it: the '
                           'nearest point of the film is taken).',
                      tip='Where the vortices sit, as x, y, z on the surface.')),
        summary='Whirls in the film: the helium circles around each of them with a fixed, quantised strength.',
        description='One quantised vortex at every position. Flow along the surface, around edges and corners: '
                    'rho_s h v0 = n x grad psi, div(grad psi / (rho_s h)) = kappa sum n_i delta_i. On a closed film (a coated '
                    'sphere) the quanta must add up to 0: a vortex on top needs one of the opposite sign, e.g. -1 below, or a '
                    'post without film (uncoated_solid), around which the flow then runs. Mesh for the waves only: for the flow '
                    'the elements near a vortex are halved until its edge, corner or the far side of a thin plate is resolved. '
                    'Within 0.2 element sizes of a vortex the liquid turns like a solid body. Vortices do not move. Refused: '
                    'runs in time, mirror planes, filled_volume, corner_helium. '
                    f'{_ON_A_SOLID}',
        apply=_apply_vortex, validate=_validate_vortex, grids=_GRIDS),
    FeatureType(
        START_FEATURE, 'Vortices of an earlier run', 'domain_condition', None, result_kind='table',
        params=(_START_FROM, _START_TIME,
                Param('axis_position', 'float_list', None, label='Origin in the flat drawing', unit='m', optional=True,
                      help='x, y of the point of the flat drawing that lies at x = y = 0 of this model; x and y point '
                           'the same way in both. Empty: the middles of the flat film and of the face lie on each '
                           'other, the notes give the shift.',
                      tip='Where the point x = y = 0 of this model lies in the drawing of the earlier run.\n\nEmpty: '
                          'the middles of both films are laid on each other.'),
                Param('face_height', 'float', None, label='Height of the face', unit='m', optional=True,
                      help='z of the level face of this body that was drawn flat, seen from above; it may look down. '
                           'Empty: the highest one that looks up, the notes give it.',
                      tip='Which flat face of the body the earlier film lies on.\n\nEmpty: the highest one.'),
                Param('edge_distance', 'float', None, label='Least distance from an edge', unit='m', min=0.0,
                      optional=True,
                      help='A vortex nearer to an edge of the face than this is an error. Empty: 0.2 x the size of '
                           'the film element there, within which its flow is smoothed.',
                      tip='How close to the rim a vortex may lie.\n\nEmpty: a fifth of a mesh element.')),
        summary='Lays the vortices that a run on a flat film left behind onto a flat face of a solid.',
        description='For vortices made or moved in time on superfluid_film and then detected by the waves or '
                    'vibrations of the whole body, whose film goes on around the rim. Vortices keep their places on '
                    'the face, currents their holes, coated bores included; the current along the outer edge of the '
                    'flat film goes on to the '
                    f'edge of this film (rule and further edges: {CURRENT_FEATURE}, which may be added for those the '
                    'flat film did not have). The vortices stay where they are: for free ones the result holds for one '
                    'instant. An error: a face of another shape (5 %), another temperature (1 %) or mean thickness '
                    'on the face (5 %), a vortex beside the face or too close to its edge, holes that do not fit, '
                    'a current with nothing to run around here. No vortex left is a result: a note says so. '
                    'Rows: source (vortex or current), number, earlier_number, x, y, z, quantum_number '
                    '(vortex: seen from outside), held, earlier_x, earlier_y in the flat drawing. '
                    f'Not together with {VORTEX_FEATURE}. Notes: face and shift, where the currents go. The run keeps '
                    f'a copy, <feature>.start.json. {_ON_A_SOLID}',
        apply=_apply_start, result=partial(body_start_result, _START_COLUMNS), validate=_validate_start, grids=_GRIDS),
    FeatureType(
        CURRENT_FEATURE, 'Persistent current', 'domain_condition', 'domain', min_entities=0, max_entities=1,
        params=(_QUANTUM_NUMBER,
                Param('positions', 'table', None, label='Positions', optional=True, columns=_PLACE,
                      help='Instead of an object: one point per current, in the middle of the hole at the height of its edge or '
                           'wall, or inside the solid of an arm to let the flow run around the arm.',
                      tip='Points that mark the holes or arms, one in each, if you do not select an object.'),
                Param('quantum_numbers', 'float_list', None, label='Quanta per hole', optional=True, min=-10000, max=10000,
                      help='One whole number per row of positions. Empty: quantum_number for every one.',
                      tip='Different numbers of quanta for the list of positions.\n\nEmpty: the same for all.')),
        summary='A flow that never stops around a hole of the film or of the object, or around an arm of it.',
        description='Sets the circulation, quantum_number x h / m_4, around one closed line: an edge of the film (a hole, a post '
                    'without film) or, where a hole goes through a coated object and its wall carries film, the line around '
                    'that hole or around the solid beside it. The smallest line around the marked place is taken; an object '
                    'marks the edge it touches all along, else its centre. Lines without this feature carry 0, except that what '
                    'comes in must go out: the currents around all edges of a film part add up to its vortices, and the '
                    'longest edge that is not named takes the rest (the only edge: the vortices alone decide). Around the wall '
                    'of a through-hole with vortices beside it the line counts: vortex_table lists all lines and their '
                    f'quanta. {_ON_A_SOLID}',
        apply=_apply_hole_current, validate=_validate_current, grids=_GRIDS),
    FeatureType(
        SPLITTING_FEATURE, 'Splitting of the waves', 'monitor', None, result_kind='table',
        summary='How far vortices and currents pull apart the frequencies of two waves that run around in opposite senses, in '
                'total and by vortex.',
        description="Eigenfrequency study. The flow makes two running waves of two standing ones of (nearly) the same frequency; "
                    "rows per such pair: source 'total', then every vortex and current alone (first-order parts add up). "
                    'frequency_at_rest: without flow; first_order_splitting [Hz] from the waves at rest; solved_splitting [Hz] '
                    'from the solve with flow (needs both waves in the study: ask for enough resonances); splitting_at_rest [Hz] '
                    'of a body or mesh that is not round, part of both totals. axis_x, _y, _z: axis about which the two '
                    'waves run; > 0: the wave that is counter-clockwise seen from the tip of the axis is faster. No axis (waves '
                    'around the arm of a ring): > 0 where the wave that runs with a positive quantum of the first source is '
                    f'faster; these waves count as counter-clockwise. {SOLVED_TEXT}'
                    'A vortex of a closed film counts alone with its return flow spread over the surface. On a '
                    'vibrating solid the rows are pairs of joint modes, with solid_share (energy of the solid / total) '
                    'of the pair without flow. Pairs that the flow splits by less than 0.001 of the largest have no '
                    'row, nor do waves that the shape of the film holds more than 2 % apart (a warning names them). '
                    'Costs one more resonance solve.',
        apply=_apply_splitting, result=_splitting_result, validate=_validate_splitting, grids=_GRIDS),
    FeatureType(
        VORTEX_TABLE_FEATURE, 'Vortex table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Lists the vortices and all lines a current can run around: place, strength, drift of each vortex.',
        description="Rows of source 'vortex': number, x, y, z [m] on the surface, quantum_number, velocity_x, _y, _z [m/s] with "
                    'which the flow of all others, the shape of the surface and the slope of the film would carry it (it is '
                    'held still), edge_distance [m]: straight distance to the nearest edge of the film, velocity_error [m/s]: '
                    'what the mesh leaves open of the velocity (a warning follows where that is a '
                    'large part), with what a corner of the mesh nearby does: flat facets on a round shape '
                    '(geometry_order 1) meet in tips that drive a vortex the faster the closer it is. Take order 2 there. '
                    "Sources 'edge' (every edge of the film) and 'handle' (lines around holes through coated objects and around "
                    'their arms): x, y, z the centre of the line, quantum_number around it, counter-clockwise '
                    'seen from the + side of axis.',
        apply=_apply_table, result=_vortex_table_result, grids=_GRIDS),
    FeatureType(
        FLOW_TABLE_FEATURE, 'Flow table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Energy and angular momentum of the steady flow of all vortices and currents, and how fast it is.',
        description='One row: kinetic_energy [J] outside cores of core_radius (hollow, no energy of their own), '
                    'angular_momentum_x, _y, _z [kg m^2/s] about any point (the flow is closed), largest_speed [m/s] at '
                    'the mesh points and largest_speed_over_third_sound (a run warns above 0.5 and refuses 1).',
        apply=_apply_table, result=_flow_table_result, grids=_GRIDS),
)
