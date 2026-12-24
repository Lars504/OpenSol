"""The vortex features of the superfluid film types: vortices, random clusters, persistent currents, their tables, the
splitting of waves that run with and against the flow, and the motion of vortices."""
# Runtime: vortices.FilmVortices (one per film solver, made by the first of these features), vortex_flow, vortex_motion.
# A stream function needs a surface that unrolls onto the drawing plane or a flow uniform around an axis: no feature of
# this module exists for the 3D type (NOT_ON_SURFACES), and none for 1D models (grids: triangles only).
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import validate_points_inside
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import AXISYMMETRIC_TYPE_NAME, EIGEN_STUDIES, SURFACE_TYPE_NAME, enabled
from .laws import CIRCULATION_QUANTUM

VORTEX_FEATURE, CLUSTER_FEATURE, CURRENT_FEATURE = 'vortex', 'vortex_cluster', 'persistent_current'
SPREAD_FEATURE, MOTION_FEATURE = 'spread_vortices', 'vortex_motion'
SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE = 'vortex_splitting', 'vortex_table', 'flow_table'
FLOW_FEATURES = (VORTEX_FEATURE, CLUSTER_FEATURE, CURRENT_FEATURE, SPREAD_FEATURE)      # those that make a flow
CORE_RADIUS = 1e-10            # = vortices.CORE_RADIUS (source there); the runtime modules load with the solver only
COUNTER_CLOCKWISE, CLOCKWISE, MIXED = 'counter_clockwise', 'clockwise', 'mixed'
_SIGNS = {COUNTER_CLOCKWISE: 1, CLOCKWISE: -1, MIXED: 0}
MAX_TRACKS = 50                # vortices whose paths the motion result lists
_GRIDS = (TRIANGLE_MESH,)


def _vortices(solver):
    from .vortices import film_vortices
    return film_vortices(solver)


# ---- apply ----
def _apply_vortex(ctx, solver, feature_spec, values, selection):
    places = [ctx.point(name) for name in selection.objects] + [tuple(row) for row in values['positions'] or ()]
    if not places:
        raise ValueError(f"vortex '{feature_spec.name}': select point objects or type positions")
    _vortices(solver).add_vortices(feature_spec.name, places, [int(values['quantum_number'])] * len(places))
    return None


def _apply_cluster(ctx, solver, feature_spec, values, selection):
    _vortices(solver).add_cluster(feature_spec.name, count=values['count'], sign=_SIGNS[values['sense']],
                                  centre=ctx.point(selection.objects[0]), radius=values['radius'],
                                  spacing=values['smallest_distance'], seed=values['seed'])
    return None


def _apply_hole_current(ctx, solver, feature_spec, values, selection):
    _vortices(solver).add_hole_current(feature_spec.name, ctx.domain_mask(selection.entities), values['quantum_number'])
    return None


def _apply_ring_current(ctx, solver, feature_spec, values, selection):
    _vortices(solver).add_ring(feature_spec.name, values['quantum_number'], values['part'])
    return None


def _apply_spread(ctx, solver, feature_spec, values, selection):
    inner, outer = _spread_radii(values)
    _vortices(solver).add_ring(feature_spec.name, values['net_quanta'], values['part'], (inner, outer))
    return None


def _spread_radii(values) -> tuple:
    """(inner, outer) radius [m]; an empty outer one: all vortices at the inner radius."""
    inner = float(values['inner_radius'])
    return inner, inner if values['outer_radius'] is None else float(values['outer_radius'])


def _apply_table(ctx, solver, feature_spec, values, selection):
    _vortices(solver)
    return float(values['core_radius'])


class _Splitting:
    """What the last resonance solve gave (vortices.FilmVortices.splitting)."""

    def __init__(self):
        self.solve, self.rows, self.notes = None, [], []

    def observe(self, solver, eigen_solve) -> None:
        self.rows, self.notes = _vortices(solver).splitting(eigen_solve)
        self.solve = eigen_solve


def _apply_splitting(ctx, solver, feature_spec, values, selection):
    record = _Splitting()
    _vortices(solver)
    solver.add_mode_observer(feature_spec.name, record.observe)
    return record


class _Motion:
    """Settings of one vortex_motion feature and the path it solved over a resting film."""

    def __init__(self, duration, samples):
        self.duration, self.samples = duration, samples
        self.solved, self.path = None, None    # (static solve, VortexHistory)

    def history(self, solver):
        """VortexHistory: the live one of a time-dependent run, else that over `duration` on the film at rest."""
        vortices = _vortices(solver)
        if solver.time_stepper is not None:
            return vortices.history
        if self.duration is None or solver._profile is None:
            return None
        if self.solved is not solver._profile:
            self.path, self.solved = vortices.trajectories(self.duration, self.samples), solver._profile
        return self.path


def _apply_motion(ctx, solver, feature_spec, values, selection):
    from .vortex_motion import VortexMotion
    vortices = _vortices(solver)
    vortices.set_motion(VortexMotion(values['friction'], values['transverse_friction'], values['core_radius'],
                                     values['capture_distance'], name=solver.label))
    solver.add_time_participant(feature_spec.name, vortices)
    return _Motion(values['duration'], values['samples'])


# ---- results ----
_SPLITTING_COLUMNS = (('resonance_at_rest', '1'), ('frequency_at_rest', 'Hz'), ('source', '1'), ('number', '1'),
                      ('x', 'm'), ('y', 'm'), ('quantum_number', '1'), ('splitting_at_rest', 'Hz'),
                      ('first_order_splitting', 'Hz'), ('solved_splitting', 'Hz'))
_VORTEX_COLUMNS = (('source', '1'), ('number', '1'), ('x', 'm'), ('y', 'm'), ('quantum_number', '1'),
                   ('velocity_x', 'm/s'), ('velocity_y', 'm/s'), ('edge_distance', 'm'))
_FLOW_COLUMNS = (('kinetic_energy', 'J'), ('angular_momentum', 'kg m^2/s'), ('circulation', 'm^2/s'),
                 ('circulation_quanta', '1'), ('largest_speed', 'm/s'), ('largest_speed_over_third_sound', '1'))


def _table(columns, rows, **extra) -> dict:
    return {'kind': 'table', 'columns': [name for name, _ in columns], 'units': [unit for _, unit in columns],
            'rows': [list(row) for row in rows], **extra}


def _splitting_result(session, solver, record, feature_spec, options):
    if record.solve is None or record.solve is not solver.eigen_solve:
        raise ResultNotSolved(f"{SPLITTING_FEATURE} '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    return _table(_SPLITTING_COLUMNS, record.rows, warnings=list(record.notes))


def _require_solved(solver, feature_spec) -> None:
    if solver._profile is None:
        raise ResultNotSolved(f"{feature_spec.type} '{feature_spec.name}': needs a solve first")


def _vortex_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    return _table(_VORTEX_COLUMNS, solver.vortices.rows(core_radius))


def _flow_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    totals, (speed, mach) = solver.vortices.totals(core_radius), solver.vortices.fastest()
    circulation = totals['circulation']
    return _table(_FLOW_COLUMNS, [[totals['kinetic_energy'], totals['angular_momentum'], circulation,
                                   circulation / CIRCULATION_QUANTUM, speed, mach]])


def _motion_result(session, solver, motion, feature_spec, options):
    history = motion.history(solver)
    if history is None or not history.times:
        raise ResultNotSolved(f"{MOTION_FEATURE} '{feature_spec.name}': nothing solved yet (a {TIME_DEPENDENT_STUDY} study "
                              'moves the vortices with the film; any other one needs a duration)')
    places = np.array(history.positions)                                                        # (t, n, 2)
    series = {'vortices': np.array(history.numbers, dtype=np.float64), 'kinetic_energy': np.array(history.energies),
              'angular_momentum': np.array(history.momenta)}
    units = {'vortices': '1', 'kinetic_energy': 'J', 'angular_momentum': 'kg m^2/s'}
    shown = min(history.count, MAX_TRACKS)
    for number in range(shown):
        for axis, name in enumerate(('x', 'y')):
            series[f'{name}_{number + 1}'], units[f'{name}_{number + 1}'] = places[:, number, axis], 'm'
    return {'kind': 'xy', 'x': np.array(history.times), 'x_label': 'Time', 'x_unit': 's', 'y_label': 'vortex motion',
            'series': series, 'series_units': units, 'paths_left_out': history.count - shown,
            'lost': [{'time': time, 'where': where, 'vortices': list(numbers)}
                     for time, where, numbers in (history.lost or solver.vortices.present.lost)]}


# ---- validation ----
def _validate_quantum_number(vctx, physics_spec, feature_spec, values):
    name = 'net_quanta' if feature_spec.type == SPREAD_FEATURE else 'quantum_number'
    if values[name] == 0:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f'{name} is 0, which is no flow: use 1, -1, .. or disable the feature')]
    return []


def _validate_vortex(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = (_validate_quantum_number(vctx, physics_spec, feature_spec, values)
              + validate_points_inside(vctx, physics_spec, feature_spec, values))
    positions = [tuple(row) for row in values['positions'] or ()]
    if not positions and not feature_spec.selection:
        issues.append(Issue('error', path, 'has no place: select point objects on the film, or type positions'))
    if vctx.domain_map is not None:
        issues += [Issue('error', path, f'the typed position ({x:.6g}, {y:.6g}) m lies outside the drawing')
                   for x, y in positions if not vctx.domain_map.contains(x, y)]
    if abs(values['quantum_number']) > 1:
        issues.append(Issue('info', path, 'a vortex of several quanta costs more energy than as many single ones and falls '
                                          'apart in a real film; only around a hole do several stay together '
                                          '(persistent_current)'))
    return issues


def _validate_cluster(vctx, physics_spec, feature_spec, values):
    issues = validate_points_inside(vctx, physics_spec, feature_spec, values)
    path = feature_path(physics_spec, feature_spec)
    if values['sense'] == MIXED and values['count'] % 2:
        issues.append(Issue('warning', path, f"{values['count']} vortices of mixed sense do not cancel: one turns "
                                             'counter-clockwise without a partner; use an even count for no net rotation'))
    # disks of the smallest distance fill at most ~55 % of a disk when dropped at random
    if values['count'] > 1 and values['count'] * (0.5 * values['smallest_distance']) ** 2 > 0.5 * values['radius'] ** 2:
        issues.append(Issue('error', path, 'the vortices do not fit: lower smallest_distance or count, or enlarge the '
                                           'radius'))
    return issues


def _validate_spread(vctx, physics_spec, feature_spec, values):
    issues = _validate_quantum_number(vctx, physics_spec, feature_spec, values)
    inner, outer = _spread_radii(values)
    if outer < inner:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec), 'outer_radius is smaller than inner_radius'))
    return issues


def _validate_splitting(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type not in EIGEN_STUDIES:
        return [Issue('warning', path, f"filled only by {' and '.join(EIGEN_STUDIES)} studies (this model runs "
                                       f'{vctx.study_type}): its result will be missing')]
    return []


def _validate_motion(vctx, physics_spec, feature_spec, values):
    path, live = feature_path(physics_spec, feature_spec), vctx.study_type == TIME_DEPENDENT_STUDY
    issues, capture = [], values['capture_distance']
    if capture is not None and capture < values['core_radius']:
        issues.append(Issue('error', path, 'capture_distance is smaller than the vortex core'))
    if live and values['duration'] is not None:
        issues.append(Issue('info', path, 'duration is not used in a time-dependent study: the vortices move as long as the '
                                          'film does'))
    if not live and values['duration'] is None:
        issues.append(Issue('warning', path, f'the vortices stay where they are in a {vctx.study_type} study: give a duration '
                                             'to follow them over the film at rest, or run a time-dependent study'))
    return issues


def validate(vctx, physics_spec, values) -> list:
    """What the vortex features need from each other and from the settings."""
    if physics_spec.type == SURFACE_TYPE_NAME:
        return []
    issues, moving = [], enabled(physics_spec, MOTION_FEATURE)
    for feature in moving[1:]:
        issues.append(Issue('error', feature_path(physics_spec, feature),
                            f'a film has one {MOTION_FEATURE} feature: remove or disable the others'))
    if moving and not enabled(physics_spec, VORTEX_FEATURE, CLUSTER_FEATURE):
        issues.append(Issue('error', feature_path(physics_spec, moving[0]),
                            f"there is no vortex to move: add a '{VORTEX_FEATURE}' or '{CLUSTER_FEATURE}' feature"))
    for feature in enabled(physics_spec, SPLITTING_FEATURE):
        if physics_spec.type == AXISYMMETRIC_TYPE_NAME and not int(values['azimuthal_order']):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                'waves of azimuthal order 0 run neither with nor against the flow: set azimuthal_order to 1 '
                                'or more'))
    if not enabled(physics_spec, *FLOW_FEATURES):
        issues += [Issue('info', feature_path(physics_spec, feature), 'the film has no vortex and no persistent current: '
                                                                      'every value will be 0')
                   for feature in enabled(physics_spec, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE)]
    return issues


# ---- features ----
_QUANTUM_NUMBER = Param(
    'quantum_number', 'int', 1, label='Circulation quanta', min=-10000, max=10000,
    help='Circulation in units of h / m_4 = 9.97e-8 m^2/s; > 0 turns counter-clockwise in the drawing (outline: seen from '
         'above, +z towards you). Not 0.',
    tip='How many quanta the flow turns with. Positive: counter-clockwise, negative: clockwise.')
_CORE_RADIUS = Param(
    'core_radius', 'float', CORE_RADIUS, label='Vortex core radius', unit='m', min=0.0, min_exclusive=True, max=1e-7,
    help='Radius a0 of the hollow core at which the energy of the flow stops; it enters as ln(1 / a0). Default 1 Angstrom: '
         'vortex rings in superfluid helium-4 have a core of approximately that (Rayfield and Reif, Phys. Rev. 136, A1194 '
         '(1964)). In a film of a few atomic layers it may be larger.',
    tip='Size of the hole in the middle of a vortex. About an atom wide in liquid helium; it matters little.')
_PART = Param('part', 'int', 1, label='Film part', min=1,
              help='Number of the connected film part, as in the film_table.',
              tip='Which piece of film, when the drawing holds several separate ones.')

_CURRENT_TEXT = 'A flow that never stops around a hole of the film: '
FLAT_FEATURES = (
    FeatureType(
        VORTEX_FEATURE, 'Vortex', 'domain_condition', 'point', object_kinds=('point',), min_entities=0,
        params=(_QUANTUM_NUMBER,
                Param('positions', 'table', None, label='Positions', optional=True, columns=(('x', 'm'), ('y', 'm')),
                      help='One vortex per row, besides the selected point objects.',
                      tip='Places of the vortices, if you do not draw them as points.')),
        summary='Whirls in the film: the helium circles around each of them with a fixed, quantised strength.',
        description='One quantised vortex at every selected point and typed position. The flow at rest is incompressible, '
                    'rho_s h v0 = z x grad psi with div(grad psi / (rho_s h)) = kappa n delta, no flow across film edges '
                    'and the circulations of persistent_current features around holes; the logarithm at each vortex and its '
                    'mirror image are added in closed form, so a vortex needs no fine mesh. The waves feel it as -div(rho_s '
                    'eta v0) and -v0 . grad phi, the film at rest as the pressure of the flow (it is thinner near a '
                    'vortex). Within 0.2 element sizes of a vortex the liquid turns like a solid body. The vortices do '
                    'not move with the waves; vortex_motion lets them move in their own flow. A held_edge is a wall for '
                    'the steady flow.',
        apply=_apply_vortex, validate=_validate_vortex, grids=_GRIDS),
    FeatureType(
        CLUSTER_FEATURE, 'Random vortices', 'domain_condition', 'point', object_kinds=('point',), max_entities=1,
        params=(Param('count', 'int', 10, label='Number of vortices', min=1, max=2000,
                      help='Vortices of one quantum each.', tip='How many vortices to place.'),
                Param('sense', 'choice', COUNTER_CLOCKWISE, label='Sense', choices=(COUNTER_CLOCKWISE, CLOCKWISE, MIXED),
                      choice_labels=((COUNTER_CLOCKWISE, 'Counter-clockwise'), (CLOCKWISE, 'Clockwise'),
                                     (MIXED, 'Half of each')),
                      help='mixed: alternately +1 and -1.', tip='Which way they turn.'),
                Param('radius', 'float', 5e-6, label='Radius of the cluster', unit='m', min=0.0, min_exclusive=True,
                      help='Of the disk around the selected point in which they are placed evenly at random, where it lies '
                           'on the film.', tip='Size of the region around the point that holds the vortices.'),
                Param('smallest_distance', 'float', 1e-7, label='Smallest distance', unit='m', min=0.0,
                      help='Between two vortices of the cluster, to vortices placed before and to the edge of the film.',
                      tip='Vortices are kept at least this far apart and from the edge.'),
                Param('seed', 'int', 1, min=0, max=2 ** 31 - 1, label='Random seed',
                      help='The same seed gives the same places.',
                      tip='Change it for another random arrangement of the same kind.')),
        summary='Scatters single-quantum vortices at random around a point, reproducibly.',
        description='As vortex features at positions drawn from a uniform distribution over a disk (centre: the selected '
                    'point); sweep the seed for an average over arrangements.',
        apply=_apply_cluster, validate=_validate_cluster, grids=_GRIDS),
    FeatureType(
        CURRENT_FEATURE, 'Persistent current', 'domain_condition', 'domain', max_entities=1, params=(_QUANTUM_NUMBER,),
        summary=_CURRENT_TEXT + 'select an object that lies in the hole.',
        description='The circulation around the hole that holds the selected object (an object without film, fully enclosed '
                    'by film) is quantum_number x h / m_4; holes without this feature have none. The object only marks the '
                    'hole and need not fill it. A shape subtracted by a difference is used up and cannot be selected: draw '
                    'a copy of it, or any smaller object, in the hole. A vortex pinned in a hole or on a pedestal is such a '
                    'current. One feature per hole.',
        apply=_apply_hole_current, validate=_validate_quantum_number, grids=_GRIDS),
    FeatureType(
        MOTION_FEATURE, 'Motion of the vortices', 'domain_condition', None, result_kind='xy',
        params=(Param('friction', 'float', 0.0, label='Mutual friction', unit='1', min=0.0,
                      help='Coefficient alpha of x_dot = (1 - alpha_t) v - alpha s z x v (s: sense of the vortex, v: superfluid '
                           'velocity there) with the normal fluid at rest. 0: none. No value is built in: in a film it '
                           'depends on temperature and thickness.',
                      tip='Drag by the resting normal liquid. It lets vortices spiral to the edge or into each other. 0: '
                          'they circle for ever.'),
                Param('transverse_friction', 'float', 0.0, label='Transverse friction', unit='1', min=-1.0, max=1.0,
                      help='Coefficient alpha_t above; it changes the speed along the flow, no energy.',
                      tip='Slows the drift along the flow by this share. Usually 0.'),
                Param('capture_distance', 'float', None, label='Capture distance', unit='m', min=0.0, min_exclusive=True,
                      optional=True,
                      help='Two vortices of opposite sense closer than this destroy each other; a vortex this close to an '
                           'edge leaves the film (at a hole its quanta join the current around the hole). Empty: 2 core '
                           'radii. At a round edge at least twice the distance between the mesh edges and the drawn curve. '
                           'Larger values shorten runs in which vortices circle closely.',
                      tip='How close a vortex must come to another of opposite sense, or to an edge, to vanish.\n\nEmpty: '
                          'two core radii.'),
                _CORE_RADIUS,
                Param('duration', 'float', None, label='Duration', unit='s', min=0.0, min_exclusive=True, optional=True,
                      help='Studies other than time_dependent: the vortices are followed this long over the film at rest, '
                           'from their drawn places; the waves of the study still see them there. A vortex halfway out on '
                           'a disk of 20 um radius takes about 0.12 s for a turn.',
                      tip='How long to follow the vortices when the study itself has no time.'),
                Param('samples', 'int', 200, label='Recorded times', min=1, max=4000,
                      help='Equal steps of the duration.', tip='Number of recorded times.')),
        summary='Lets the vortices drift in the flow of the others and records their paths.',
        description='Point vortices without mass: each moves with the superfluid velocity at its place without its own '
                    'circular flow, along lines of constant film thickness (Kirchhoff-Routh), slowed by mutual friction. In a '
                    'time-dependent study they move with the film and also ride on its waves (the thickness that sets '
                    'their flow is that at rest). Result against time: number of vortices, kinetic_energy (constant without '
                    f'friction until one is lost), angular_momentum, and x_k, y_k of the first {MAX_TRACKS} vortices; '
                    'lost: when and where each vanished. Not included: pinning, new vortices, the sound a moving vortex '
                    'sends out.',
        apply=_apply_motion, result=_motion_result, validate=_validate_motion, grids=_GRIDS),
)
AXISYMMETRIC_FEATURES = (
    FeatureType(
        CURRENT_FEATURE, 'Persistent current', 'domain_condition', None, params=(_QUANTUM_NUMBER, _PART),
        summary='A flow around the axis that never stops, along the whole film.',
        description='Azimuthal velocity n h / (2 pi m_4 r) on one connected film part. It needs a reason to stay: a '
                    'pedestal or hole that the film surrounds; on a film that reaches the axis it is the flow of a vortex '
                    'on the axis (both poles of a closed body).',
        apply=_apply_ring_current, validate=_validate_quantum_number, grids=_GRIDS),
    FeatureType(
        SPREAD_FEATURE, 'Vortices spread over a ring', 'domain_condition', None,
        params=(Param('net_quanta', 'int', 1, label='Circulation quanta', min=-1000000, max=1000000,
                      help='Of all vortices together, > 0 counter-clockwise seen from above: +1 per counter-clockwise, -1 per '
                           'clockwise one.',
                      tip='Number of vortices turning counter-clockwise minus those turning clockwise.'),
                Param('inner_radius', 'float', 5e-6, label='Inner radius', unit='m', min=0.0, min_exclusive=True,
                      help='Distance of the vortices from the axis, or the inner limit of the ring that holds them.',
                      tip='How far from the axis the vortices sit.'),
                Param('outer_radius', 'float', None, label='Outer radius', unit='m', min=0.0, min_exclusive=True,
                      optional=True, help='The vortices are spread evenly over the area up to it. Empty: all at '
                                          'inner_radius.',
                      tip='Outer limit when they are spread over a ring.\n\nEmpty: all at the inner radius.'), _PART),
        summary='Vortices on the top face of a round object, averaged around the axis.',
        description='The mean flow around the axis of vortices on the top face: the circulation at radius r is that of the '
                    'vortices inside r; it goes on over the rim and the underside to where the film ends (their flow must '
                    'close around a pedestal). The rest of the flow of single vortices, which varies around the axis, is '
                    'left out: it does not shift a wave of one azimuthal order in first order, but it mixes orders and '
                    'moves the vortices. Use the planar film type for those.',
        apply=_apply_spread, validate=_validate_spread, grids=_GRIDS),
)
FEATURES = (
    FeatureType(
        SPLITTING_FEATURE, 'Splitting of the waves', 'monitor', None, result_kind='table',
        summary='How far vortices and currents pull apart the frequencies of two waves that run around in opposite senses, '
                'in total and by vortex.',
        description="Eigenfrequency study. Rows per pair of waves with crests around the film: source 'total', then every "
                    'vortex and current alone (first-order parts add up). frequency_at_rest without flow; '
                    'first_order_splitting [Hz] from the waves at rest, > 0 where the counter-clockwise wave is faster; '
                    'solved_splitting [Hz] from the solve with flow (needs both waves in the study: ask for enough '
                    'resonances); splitting_at_rest [Hz] of an imperfectly round film or mesh, part of both totals. On '
                    'an outline the partner '
                    'wave comes from a second solve with the flow reversed. One vortex in the middle of a uniform disk: '
                    '(m h / (2 pi^2 m_4)) (rho_s / rho) int J_m^2 dr / r / int J_m^2 r dr. Costs one more resonance '
                    'solve (an outline: two).',
        apply=_apply_splitting, result=_splitting_result, validate=_validate_splitting, grids=_GRIDS),
    FeatureType(
        VORTEX_TABLE_FEATURE, 'Vortex table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Lists the vortices and persistent currents: place, strength and how fast each vortex drifts.',
        description='Rows: every vortex (number, x, y, quantum_number, velocity with which the flow of all others, the edges '
                    'and the slope of the film carry it, without friction and waves; distance to the nearest edge) and the '
                    'current around every hole. On an outline: one row per feature, x the (mean) radius. After a '
                    'time-dependent study: where they are at the end.',
        apply=_apply_table, result=_vortex_table_result, grids=_GRIDS),
    FeatureType(
        FLOW_TABLE_FEATURE, 'Flow table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Energy, angular momentum and strength of the steady flow of all vortices and currents.',
        description='One row: kinetic_energy [J] outside cores of core_radius (hollow, no energy of their own; on an outline '
                    'only the mean flow around the axis), angular_momentum [kg m^2/s], circulation along the outer edges in '
                    'm^2/s and in quanta (outline: at the largest radius), largest speed at the mesh points and its ratio '
                    'to the speed of third sound (a run warns above 0.5 and refuses 1). A half drawing: of the drawn '
                    'part.',
        apply=_apply_table, result=_flow_table_result, grids=_GRIDS),
)
NOT_ON_SURFACES = tuple(feature.name for feature in FEATURES)


def flow_sources(physics_spec) -> int:
    """Vortices and currents the enabled features make (0: a film at rest), for the estimates."""
    total = 0
    for feature in enabled(physics_spec, *FLOW_FEATURES):
        params = feature.params if isinstance(feature.params, dict) else {}
        if feature.type == CLUSTER_FEATURE:
            count = params.get('count', 10)
            total += int(count) if isinstance(count, (int, float)) and math.isfinite(count) else 10
        elif feature.type == VORTEX_FEATURE:
            positions = params.get('positions')
            total += max(1, len(feature.selection or ()) + (len(positions) if isinstance(positions, (list, tuple)) else 0))
        else:
            total += 1
    return total
