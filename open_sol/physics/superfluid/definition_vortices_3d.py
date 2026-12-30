"""The vortex features of the 3D superfluid film type: vortices and persistent currents on the surface of a solid, their
motion and pinning, their tables and the splitting of the waves that run with and against the flow."""
# Runtime: vortices_surface.SurfaceVortices. The features have the names of their planar relatives (definition_vortices), whose
# refusals by other topics (filled volumes, corner helium, mode_nonlinearity) therefore hold here too. In a run in time
# with a vortex_motion the film is at rest (still_film.StillFilm, installed by definition_nonlinear.set_up).
from functools import partial

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import element_order
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICS_STUDY, STATIONARY_STUDY,
                             TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path, resolve_values)
from . import definition_vortices
from .definition_common import SURFACE_TYPE_NAME, enabled, on_vibrating_solid, study_values
from .definition_vortices import (_CORE_RADIUS, _ON_A_SOLID, _PIN_COLUMNS, AT_RADIUS, CURRENT_FEATURE, DENT_TEXT, FLOW_TABLE_FEATURE,
                                  LIGHT_SHIFT_TEXT, MAX_TRACKS, MESH_SERIES, MESH_TEXT, MOTION_FEATURE, PIN_FEATURE,
                                  PIN_TABLE_FEATURE, SOLVED_TEXT, SPLITTING_FEATURE, START_FEATURE, SURFACE_PIN_FEATURE, VORTEX_FEATURE,
                                  VORTEX_TABLE_FEATURE, _LEDGER_SERIES, _Motion, _START_FROM, _START_TIME,
                                  _apply_hole_current, _apply_splitting, _apply_start, _apply_surface_pinning, _apply_table,
                                  _hole_marks_text, _param, _pin_strength, _require_solved, _table,
                                  _validate_quantum_number, _validate_splitting, _validate_start, _vortices,
                                  add_light, body_start_result, moves_vortices, pin_issues)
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
_AT_REST = ('in a run in time with vortices that move on a 3D solid the film itself is at rest, without waves and without light '
            'or heat that change in time (steady light is a light_pattern): ')
# what would move it, what would warm it or light it, what follows its temperature, and what records waves
_NOT_AT_REST = 'pressure_signal', 'initial_thickness', 'initial_mode'
_LIGHT_AND_HEAT = 'heat_signal', 'light_drive', 'light_heating', 'optical_deformation'
_TEMPERATURE = (
    'film_temperature', 'evaporation', 'substrate_conductance', 'heat_drive', 'loss_table', 'temperature_probe')
_WAVE_RECORDS = 'thickness_history', 'energy_history'
_STEADY_INSTEAD = ('vortices do move over a film under steady light and heat when the study is not a time_dependent '
                   f'one: give the {MOTION_FEATURE} a duration. Solved light: an optomechanics study with '
                   'optical_deformation, its heat by light_heating with steady_photons. Heat of a heat physics: a '
                   'stationary study with the coupling heat_superfluid_temperature')


# ---- apply ----
def _apply_vortex(ctx, solver, feature_spec, values, selection):
    if not values['positions']:
        raise ValueError(f"{VORTEX_FEATURE} '{feature_spec.name}': type positions")
    _vortices(solver).add_vortices(feature_spec.name, values['positions'],
                                   [int(values['quantum_number'])] * len(values['positions']))
    return None


def _apply_pins(ctx, solver, feature_spec, values, selection):
    if not values['positions']:
        raise ValueError(f"{PIN_FEATURE} '{feature_spec.name}': type positions")
    _vortices(solver).add_pins(feature_spec.name, values['positions'], **_pin_strength(feature_spec, values))
    return None


def _apply_motion(ctx, solver, feature_spec, values, selection):
    from .vortex_motion import VortexMotion
    vortices = _vortices(solver)
    vortices.set_motion(VortexMotion(values['friction'], values['transverse_friction'], values['core_radius'],
                                     values['capture_distance'], name=solver.label,
                                     release_velocity=values['release_velocity'],
                                     edge_nucleation=values['edge_nucleation'], pair_velocity=values['pair_velocity'],
                                     most_pairs=values['most_pairs']),
                        capture=values['capture'] == AT_RADIUS, seed=values['seed'])
    if solver.time_stepper is not None:
        solver.add_time_participant(feature_spec.name, vortices)
    vortices.path = _Motion(values['duration'], values['samples'])
    return vortices.path


# ---- results ----
def _motion_result(session, solver, motion, feature_spec, options):
    from .vortex_crease import crease_notes
    from .vortex_motion_surface import RIM_HELD
    from .vortex_pinning import FREE
    history, vortices = motion.history(solver), solver.vortices
    if history is None:
        raise ResultNotSolved(f"{MOTION_FEATURE} '{feature_spec.name}': nothing solved yet (a {TIME_DEPENDENT_STUDY} study "
                              'moves the vortices; any other one needs a duration)')
    places, held = np.array(history.positions), np.array(history.held)                       # (t, n, 3), (t, n)
    momenta = np.array(history.momenta)
    series = {'vortices': np.array(history.numbers, dtype=np.float64), 'kinetic_energy': np.array(history.energies),
              **{f'angular_momentum_{axis}': momenta[:, index] for index, axis in enumerate('xyz')},
              'pinned': (held != FREE).sum(axis=1).astype(np.float64)}
    units = {'vortices': '1', 'kinetic_energy': 'J', 'pinned': '1',
             **dict.fromkeys((f'angular_momentum_{axis}' for axis in 'xyz'), 'kg m^2/s')}
    energies = {name: history.booked(booked) for name, booked in _LEDGER_SERIES if booked in history.losses[0]}
    if not vortices.motion.makes_vortices:
        del energies['release_work']
    if vortices.has_pins:
        energies.update(pin_energy=np.array(history.pin_energies),
                        total_energy=np.array(history.energies) + np.array(history.pin_energies))
        series['pinned_by_sites'] = ((held != FREE) & (held != RIM_HELD)).sum(axis=1).astype(np.float64)
        units['pinned_by_sites'] = '1'
    else:
        del energies['capture_loss']
    energies['energy_balance'] = history.balance()
    series.update(energies)
    units.update(dict.fromkeys(energies, 'J'))
    quanta, lines = vortices.drawn_quanta(history).astype(np.float64), []
    for line in np.flatnonzero(quanta.any(axis=0))[:MAX_TRACKS]:
        series[f'hole_quanta_{line + 1}'], units[f'hole_quanta_{line + 1}'] = quanta[:, line], '1'
        lines.append(int(line) + 1)
    present = np.isfinite(places[:, :, 0])
    names = [index for index in range(history.count) if present[:, index].any()]
    for index in names[:MAX_TRACKS]:
        for axis, name in enumerate('xyz'):
            series[f'{name}_{index + 1}'], units[f'{name}_{index + 1}'] = places[:, index, axis], 'm'
    series.update({name: history.booked(name) for name in MESH_SERIES})
    units.update(dict.fromkeys(MESH_SERIES, 'J'))
    result = {'kind': 'xy', 'x': np.array(history.times), 'x_label': 'Time', 'x_unit': 's', 'y_label': 'vortex motion',
              'y_labels': {'1': 'number', 'J': 'energy', 'm': 'place'},
              'series': series, 'series_units': units, 'paths_left_out': max(len(names) - MAX_TRACKS, 0),
              'notes': vortices.motion_notes() + crease_notes(history), 'warnings': vortices.motion_warnings(history),
              'lost': [{'time': time, 'where': where, 'vortices': list(numbers)} for time, where, numbers in history.lost],
              'events': [dict(event) for event in history.events],
              'held_at_the_end': [int(index) + 1 for index in np.flatnonzero(held[-1] != FREE)]}
    return add_light(session, solver, motion, history, result)


def _pin_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    return _table((*_PIN_COLUMNS, ('z', 'm')), solver.vortices.pin_rows(core_radius))


def _splitting_result(session, solver, record, feature_spec, options):
    return _planar_splitting_result(session, solver, record, feature_spec, options, _SPLITTING_COLUMNS)


def _vortex_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    vortices, columns = solver.vortices, _VORTEX_COLUMNS
    rows = vortices.rows(core_radius)
    if vortices.has_pins:
        rows, columns = [(*row, state) for row, state in zip(rows, vortices.states())], (*columns, ('state', '1'))
    return _table(columns, rows, warnings=vortices.unsure_speeds(core_radius))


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


def _validate_sites(vctx, physics_spec, feature_spec, values):
    issues = pin_issues(physics_spec, feature_spec, values)
    if not values['positions']:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'has no place: type positions on the surface of the coated object'))
    return issues


def _validate_motion(vctx, physics_spec, feature_spec, values):
    path, live = feature_path(physics_spec, feature_spec), vctx.study_type == TIME_DEPENDENT_STUDY
    issues = []
    if values['capture_distance'] is not None and values['capture_distance'] < values['core_radius']:
        issues.append(Issue('error', path, 'capture_distance is smaller than the vortex core'))
    if values['edge_nucleation'] and values['release_velocity'] is None:
        issues.append(Issue('error', path, 'edge_nucleation needs release_velocity, the speed along an edge at which vortices '
                                           'appear: no value of a real edge is built in'))
    if live and values['duration'] is not None:
        issues.append(Issue('info', path, 'duration is not used in a time-dependent study: the vortices move as long as the '
                                          'study says'))
    if not live and values['duration'] is None:
        issues.append(Issue('warning', path, f'the vortices stay where they are in a {vctx.study_type} study: give a duration '
                                             'to follow them over the film at rest, or run a time-dependent study'))
    return issues


def still_step(spec, registry, parameters, physics_spec, values) -> float:
    """[s] the longest step of a run in time in which vortices move over a film at rest, at whose ends they are recorded."""
    if values['time_step'] is not None:
        return float(values['time_step'])
    declared = next(entry for entry in SURFACE_FEATURES if entry.name == MOTION_FEATURE)
    motion = resolve_values(declared.params, enabled(physics_spec, MOTION_FEATURE)[0].params, parameters)
    return study_values(spec, registry, parameters)['duration'] / motion['samples']


def _still_film_issues(vctx, physics_spec, values) -> list:
    """What a run in time over a film at rest leaves out."""
    issues = [Issue('error', feature_path(physics_spec, feature), _AT_REST + 'disable this feature, or the '
                    f'{MOTION_FEATURE}. A flat film has both (superfluid_film)')
              for feature in enabled(physics_spec, *_NOT_AT_REST, *_LIGHT_AND_HEAT)]
    issues += [Issue('error', feature_path(physics_spec, feature), _AT_REST + 'nothing warms it. Disable this feature')
               for feature in enabled(physics_spec, *_TEMPERATURE)]
    if enabled(physics_spec, *_LIGHT_AND_HEAT, *_TEMPERATURE):
        issues.append(Issue('info', ('physics', physics_spec.name), _STEADY_INSTEAD))
    issues += [Issue('error', feature_path(physics_spec, feature), _AT_REST + 'there is nothing to record. Disable this '
                     f'feature; {MOTION_FEATURE} has the paths and energies')
               for feature in enabled(physics_spec, *_WAVE_RECORDS)]
    if on_vibrating_solid(vctx, physics_spec):
        issues.append(Issue('error', ('physics', physics_spec.name), _AT_REST + 'the solid cannot vibrate under it. Disable '
                            'the coupling. How vortices split its vibrations: an eigenfrequency study, with them where a run '
                            'like this one leaves them'))
    if values.get('time_tolerance') is not None:
        issues.append(Issue('info', ('physics', physics_spec.name), 'time_tolerance is for waves: the steps of the vortices '
                                                                    'have an error control of their own'))
    return issues


def validate(vctx, physics_spec, values) -> list:
    """What the flow on a 3D film does not go with (filled volumes, corner helium, mode_nonlinearity: refused there)."""
    if physics_spec.type != SURFACE_TYPE_NAME:
        return []
    flows = enabled(physics_spec, VORTEX_FEATURE, CURRENT_FEATURE, START_FEATURE)
    flows += [feature for feature in enabled(physics_spec, PIN_FEATURE) if _param(feature, 'occupied_quanta')]
    moving = moves_vortices(physics_spec)
    if moving:
        flows += enabled(physics_spec, MOTION_FEATURE)
    if not flows:
        return [Issue('info', feature_path(physics_spec, feature), 'the film has no vortex and no persistent current: every '
                                                                   'value will be 0, a splitting has no rows')
                for feature in enabled(physics_spec, SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE)]
    problems, mirrors = [], mirror_faces(vctx.spec)
    if mirrors:
        problems.append(f"the model is cut by a mirror plane ({', '.join(mirrors)}): a flow is not even about it. Draw the "
                        'whole object')
    in_time = vctx.study_type == TIME_DEPENDENT_STUDY
    if vctx.study_type not in STUDIES_WITH_FLOW and not (in_time and moving):
        problems.append((f'waves of any height run over a 3D film without a flow only. Add a {MOTION_FEATURE}: the vortices then '
                         'move over the film at rest; or disable the feature') if in_time else
                        f"a flow on a 3D film works in {', '.join(STUDIES_WITH_FLOW)} studies and, with a {MOTION_FEATURE}, in "
                        f'{TIME_DEPENDENT_STUDY} ones (this study: {vctx.study_type}): change the study or disable the feature')
    issues = [Issue('error', feature_path(physics_spec, feature), text) for feature in flows for text in problems]
    if moving and element_order(values) != 2:
        issues.append(Issue('error', feature_path(physics_spec, enabled(physics_spec, MOTION_FEATURE)[0]),
                            "vortices that move on a 3D solid need the setting discretization 'quadratic'"))
    return issues + (_still_film_issues(vctx, physics_spec, values) if in_time and moving else [])


# ---- features ----
_QUANTUM_NUMBER = Param(
    'quantum_number', 'int', 1, label='Circulation quanta', min=-10000, max=10000,
    help='Circulation in units of h / m_4 = 9.97e-8 m^2/s. Not 0. A vortex > 0: counter-clockwise seen from outside the solid. '
         'A current > 0: counter-clockwise seen from the + side of the axis (x, y or z) nearest to the axis of the hole.',
    tip='How many quanta the flow turns with. Positive: counter-clockwise, negative: clockwise.')
_FLAT = {entry.name: entry for entry in definition_vortices.FLAT_FEATURES}
_FLAT_PARAMS = {name: {param.name: param for param in _FLAT[name].params}
                for name in (PIN_FEATURE, SURFACE_PIN_FEATURE, MOTION_FEATURE)}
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
                    'For the waves the liquid within 0.2 element sizes of a vortex turns like a solid body. '
                    f'{DENT_TEXT}'
                    'The vortices stay where they '
                    f'are, unless a {MOTION_FEATURE} moves them. Refused: mirror planes, filled_volume, corner_helium, '
                    f'runs in time without a {MOTION_FEATURE}. '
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
                    'flat film did not have). The vortices stay where they are unless a '
                    f'{MOTION_FEATURE} moves them on, all free at first (a {PIN_FEATURE} under one holds it again at once): '
                    'without one the result holds for one instant if they are free. An error: a face of another shape '
                    '(5 %), another temperature (1 %) or mean thickness on the face (5 %), '
                    'a vortex beside the face or too close to its edge, holes that do not fit, '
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
        PIN_FEATURE, 'Pinning site', 'domain_condition', None,
        params=(Param('positions', 'table', None, label='Positions', optional=True, columns=_PLACE,
                      help='One site per row, on the surface of a coated object (up to a quarter of a mesh face off it: the '
                           'nearest point of the film is taken).',
                      tip='Where the sites sit, as x, y, z on the surface.'),
                *(param for name, param in _FLAT_PARAMS[PIN_FEATURE].items() if name != 'positions')),
        summary='A spot on the surface of the solid that holds a vortex until the flow past it is too fast.',
        description='As on a flat film (superfluid_film): energy -n^2 U (1 - d^2 / b^2)^2 for a vortex of n quanta at the '
                    'distance d < b (a model shape), largest force 8 n^2 U / (3 sqrt(3) b); the vortex is torn off when the '
                    'superflow past it is faster than the critical velocity. Give exactly one of depth, thickness_change and '
                    'critical_velocity. The site does not change the film or its flow. d is the straight distance: that on '
                    'the film on a flat face, short of it by the share d^2 / (24 R^2) on a bent one of radius R. Refused: a '
                    'site that reaches over a sharp edge of the solid, over the end of the film, into another site, or to '
                    'the far side of a thin plate. Vortices are caught and torn off with a '
                    f'{MOTION_FEATURE} only; {PIN_TABLE_FEATURE} lists the sites.',
        apply=_apply_pins, validate=_validate_sites, grids=_GRIDS),
    FeatureType(
        SURFACE_PIN_FEATURE, 'Rough surface', 'domain_condition', None,
        params=tuple(_FLAT_PARAMS[SURFACE_PIN_FEATURE].values()),
        summary=_FLAT[SURFACE_PIN_FEATURE].summary,
        description='As on a flat film (superfluid_film), one threshold for all faces of the solid: a vortex stops where it is '
                    'once the superflow past it is slower than 0.95 times critical_velocity (n quanta: n times it) and is '
                    'free above it; no pinning energy is counted (rules of Sachkou et al., Science 366, 1480 (2019), '
                    'supplement S3). On a sharp edge, which holds the vortex across, it holds against the push along the '
                    f'edge. Acts through a {MOTION_FEATURE}. One per film.',
        apply=_apply_surface_pinning, grids=_GRIDS),
    FeatureType(
        MOTION_FEATURE, 'Motion of the vortices', 'domain_condition', None, result_kind='xy',
        params=(Param('friction', 'float', 0.0, label='Mutual friction', unit='1', min=0.0,
                      help='Coefficient alpha of x_dot = (1 - alpha_t) v - alpha s N x v (s: sense of the vortex, N: '
                           'outward normal, v: superfluid velocity there) with the normal fluid at rest. 0: none. No '
                           'value is built in: in a film it depends on temperature and thickness.',
                      tip='Drag by the resting normal liquid. It lets vortices spiral to an edge or into each other. 0: '
                          'they circle for ever.'),
                _FLAT_PARAMS[MOTION_FEATURE]['transverse_friction'],
                Param('capture_distance', 'float', None, label='Capture distance', unit='m', min=0.0, min_exclusive=True,
                      optional=True,
                      help='Two vortices of opposite sense closer than this destroy each other; a vortex this close to an '
                           'edge at which the film ends (a hole in it, a post without film) leaves it, and the flow around '
                           'that edge changes. Empty: 2 core radii. At most half the smallest film element. Larger values '
                           'shorten runs in which vortices circle closely.',
                      tip='How close a vortex must come to another of opposite sense, or to the end of the film, to '
                          'vanish.\n\nEmpty: two core radii.'),
                _CORE_RADIUS,
                *(_FLAT_PARAMS[MOTION_FEATURE][name] for name in ('capture', 'seed')),
                Param('release_velocity', 'float', None, label='Release velocity', unit='m/s', min=0.0, min_exclusive=True,
                      optional=True,
                      help='When the superflow along an edge at which the film ends around a hole or a post is faster than '
                           'this, a vortex of one quantum leaves it and the flow around it falls by one. It appears where '
                           'the flow carries it away, not at the edge, beside the middle of a mesh edge. The last quantum '
                           'stays: its own flow cannot carry it off. The next vortex waits until the first one no longer '
                           'adds to the flow along the edge. Coated walls of holes release none: they are no end of the '
                           'film. Empty: edges keep their quanta. No value is built in: a smooth wall would release none '
                           'below the speed of third sound, what a rough one does has to be measured.',
                      tip='Flow speed at which a post or hole starts to lose the flow around it, vortex by '
                          'vortex.\n\nEmpty: never.'),
                Param('edge_nucleation', 'bool', False, label='New vortices at outer edges',
                      help='The same at an outer edge of the film (a coated top alone): vortices enter there above '
                           'release_velocity.',
                      tip='Also lets fast flow along the outer edge of the film create vortices.'),
                Param('pair_velocity', 'float', None, label='Speed that makes pairs', unit='m/s', min=0.0,
                      min_exclusive=True, optional=True,
                      help='Where the superflow inside the film is faster than this, two vortices of quanta +1 and -1 appear, '
                           'in the middle of the fastest mesh element first: across the flow, in the sense that slows it '
                           'between them, 1.5 h / (2 pi m_4 v) apart (48 nm at 0.5 m/s), or up to 5.6 times it where the '
                           'flow at one of them is weaker. The flow that counts leaves out what the nearest vortex adds. A '
                           'pair keeps two of its widths away from sharp edges, ends of the film and vortices, from these '
                           'also two mesh elements; nearer to an end of the film release_velocity acts. Pairs come until no '
                           'place is left: far above pair_velocity their number follows from this rule of distances, not '
                           'from a law. Empty: no pairs. No value is built in: it has to be measured.',
                      tip='Flow speed at which two opposite vortices appear in the middle of the film.\n\nEmpty: never.'),
                _FLAT_PARAMS[MOTION_FEATURE]['most_pairs'],
                Param('duration', 'float', None, label='Duration', unit='s', min=0.0, min_exclusive=True, optional=True,
                      help='Studies other than time_dependent: the vortices are followed this long over the film at rest, '
                           'from their drawn places; the waves of the study still see them there. In a run in time the study '
                           'says how long.',
                      tip='How long to follow the vortices when the study itself has no time.'),
                Param('samples', 'int', 200, label='Recorded times', min=1, max=4000,
                      help='Equal steps of the duration, in a run in time of that of the study (or time_step, where the '
                           'film has one). The picture of the film draws the ways between them too.',
                      tip='Number of recorded times.')),
        summary='Lets the vortices drift over all faces of the solid, around its edges and through its holes, and records '
                'their paths.',
        description='Point vortices without mass on the film at rest, each moved by the flow of the others, by the uneven film '
                    'and by the shape of the solid, slowed by mutual friction. In a time_dependent study too the film itself '
                    'is at rest: waves, light and heat that change in time and a vibrating solid are refused there. Steady light '
                    '(light_pattern), and outside of such a study solved light (optical_deformation in an '
                    'optomechanics study) and the heat of a heat physics or of light_heating with steady_photons, '
                    'shape that film: they '
                    'hold or drive vortices. With friction a vortex drifts to thin film. A sharp edge of the drawing (30 '
                    'degrees or more) can hold it: it stays part of the result, not lost, and moves along the edge only (with '
                    'friction from 0.02 on; with less the mesh holds it at its place there, and a warning says so); on a '
                    'rounded edge it comes to rest where the film is thinnest, which is not counted as held. How '
                    'firmly a sharp edge holds is right only where the '
                    'elements beside it are no longer than some film thicknesses; several vortices near one need this most. '
                    'Where three sharp '
                    'edges meet a run stops with an error. The waves of another study feel the vortices where they are '
                    'drawn. Series against x = time [s]: vortices, kinetic_energy [J], '
                    'angular_momentum_x, _y, _z [kg m^2/s], pinned (number held), friction_loss, removal_loss [J], '
                    'energy_balance (their sum, constant up to numerical errors; summary.json has these as '
                    'vortex_energy_balance), hole_quanta_<k> around line k of the vortex_table where it is not 0 all the time '
                    '(an edge of the film, or a line around a hole or an arm of the solid: it changes by one when a vortex '
                    f'passes over that line), of the first {MAX_TRACKS} vortices x_<k>, y_<k>, z_<k>, '
                    f'and {MESH_TEXT}{LIGHT_SHIFT_TEXT}Key events: time, kind '
                    '(capture, release: by an edge or pin; pair: two that destroy each other; edge: lost over that edge '
                    'line), vortex, quantum_number and x, y, z just before the change, for the other one of a pair partner, '
                    'partner_quantum_number, partner_x, ..; held_by of capture and release: rim (a sharp edge), site (then '
                    'its number in site) or rough_surface. With release_velocity also the kinds hole_release and nucleation '
                    '(off an outer edge, both with edge = k), with pair_velocity pair_nucleation (two new ones inside the '
                    'film), and the series release_work [J], what the flow gained by new vortices (in energy_balance). '
                    f'With {PIN_FEATURE} or {SURFACE_PIN_FEATURE} also the series pin_energy, '
                    'total_energy, capture_loss [J] (all in energy_balance) and pinned_by_sites, how many of the pinned ones '
                    'a site or the rough surface holds. Key held_at_the_end: numbers of the held ones. '
                    'On flat mesh faces of a round solid speeds are off by some per cent (a warning): geometry_order 2 '
                    'or film_only. '
                    'Not included: creep by heat, the sound of a moving vortex.',
        apply=_apply_motion, result=_motion_result, validate=_validate_motion, grids=_GRIDS),
    FeatureType(
        SPLITTING_FEATURE, 'Splitting of the waves', 'monitor', None, result_kind='table',
        summary='How far vortices and currents pull apart the frequencies of two waves that run around in opposite senses, in '
                'total and by vortex.',
        description="Eigenfrequency study. The flow makes two running waves of two standing ones of (nearly) the same frequency; "
                    "rows per such pair: source 'total', then every vortex and current alone. The parts of the single sources "
                    'add up to the splitting of the pair without all other waves; total also holds what other waves close by '
                    'do to it and, with the root of the squares, splitting_at_rest (a warning where waves of other pairs '
                    'change it by more than 2 %). '
                    'frequency_at_rest: without flow; first_order_splitting [Hz] from the waves at rest; solved_splitting [Hz] '
                    'from the solve with flow, the one to trust (the study looks for the partner of its resonances also '
                    'among the next few waves behind those asked for; a warning where the first order is more than 10 % off); '
                    'splitting_at_rest [Hz] of a body or mesh that is not round, part of both totals. axis_x, _y, _z: axis about which the two '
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
                    '(geometry_order 1) meet in tips that drive a vortex the faster the closer it is. Take order 2 '
                    'or film_only. '
                    f'With a {PIN_FEATURE} or {SURFACE_PIN_FEATURE} a last column state: free or pinned. '
                    "Sources 'edge' (every edge of the film) and 'handle' (lines around holes through coated objects and around "
                    'their arms): x, y, z the centre of the line, quantum_number around it, counter-clockwise '
                    'seen from the + side of axis.',
        apply=_apply_table, result=_vortex_table_result, grids=_GRIDS),
    FeatureType(
        PIN_TABLE_FEATURE, 'Pin table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Lists the pinning sites: how strongly they hold vortices and how hard the flow pulls.',
        description="One row per site (place 'site'), columns as on a flat film: x, y, radius, depth U and U over k_B T, "
                    'critical_velocity and orbit_frequency (small circles around the centre) of the vortex held there, or of '
                    'a single quantum; vortex: its number, speed of the steady flow past it, load = speed / '
                    'critical_velocity (released above 1), displacement of its place of rest from the centre, barrier: '
                    'energy left to lift it over the rim of the site under that load, also over k_B T: whether heat could '
                    'lift it out (only reported, the motion has no such creep); last column z.',
        apply=_apply_table, result=_pin_table_result, grids=_GRIDS),
    FeatureType(
        FLOW_TABLE_FEATURE, 'Flow table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Energy and angular momentum of the steady flow of all vortices and currents, and how fast it is.',
        description='One row: kinetic_energy [J] outside cores of core_radius (hollow, no energy of their own), '
                    'angular_momentum_x, _y, _z [kg m^2/s] about any point (the flow is closed), largest_speed [m/s] at '
                    'the mesh points and largest_speed_over_third_sound (a run warns above 0.5 and refuses 1).',
        apply=_apply_table, result=_flow_table_result, grids=_GRIDS),
)
