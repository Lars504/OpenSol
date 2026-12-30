"""The features for single vortices on the film of a round body (axisymmetric film type): vortex, pin_site,
surface_pinning, vortex_motion, trap_table, pin_table, vortex_energy_curve; and earlier_vortices, those that a run on a
flat film left."""
# Runtime: vortices_outline.OutlineVortices, OutlineTraps (physics: vortex_outline, vortex_outline_motion). The features
# have the names, columns and series of their planar relatives (definition_vortices, definition_light) wherever the
# meaning is the same.
from dataclasses import replace
from functools import partial

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import enabled_feature_entities, plain_number, selected_material_data
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from . import definition_vortices
from .definition_common import AXISYMMETRIC_TYPE_NAME, FILM_FEATURE, FILM_TYPE_NAME, enabled
from .definition_corners import CORNER_FEATURE
from .definition_filling import FILLED_FEATURE
from .definition_light import HEAT_HELP, PATTERN_FEATURE, TRAP_FEATURE
from .definition_vortices import (_CORE_RADIUS, _ON_A_SOLID, _PART, _PIN_COLUMNS, _QUANTUM_NUMBER, AT_RADIUS,
                                  CLOCKWISE, CLUSTER_FEATURE, COUNTER_CLOCKWISE, CURRENT_FEATURE, DENT_TEXT,
                                  FLOW_TABLE_FEATURE, LIGHT_SHIFT_TEXT, MAX_TRACKS,
                                  MOTION_FEATURE, PIN_FEATURE, PIN_TABLE_FEATURE, SPREAD_FEATURE,
                                  START_FEATURE, SURFACE_PIN_FEATURE, VORTEX_FEATURE, VORTEX_TABLE_FEATURE,
                                  _START_COLUMNS, _START_FROM,
                                  _START_TIME, _apply_start, _apply_surface_pinning, _apply_table, _param, _pin_strength,
                                  _places, _require_solved, _table, _validate_pins, _validate_start, _validate_vortex,
                                  _vortices, add_light, body_start_result)
from .solver import ALPHA_ARRAY
from .solver_flat import OUT_OF_PLANE
from .vortex_light_path import LightPath

CURVE_FEATURE = 'vortex_energy_curve'
# what a planar model may hold for _round_hint: the axisymmetric type gives the same for these (checked: paths, energies
# and times at which vortices reach an edge agree to 1e-3 or better on a disk and a ring)
_ALIKE_ON_ROUND = (FILM_FEATURE, VORTEX_FEATURE, CURRENT_FEATURE, MOTION_FEATURE, VORTEX_TABLE_FEATURE,
                   FLOW_TABLE_FEATURE, 'film_table')
OWN_COLUMNS = (('film_part', '1'), ('distance', 'm'), ('edge_radius', 'm'))        # behind vortex_traps.COLUMNS
_GRIDS = (TRIANGLE_MESH,)
_NOT_ROUND = {
    PATTERN_FEATURE: 'a spot of light or heat beside the axis is not round: it changes the thickness of the film there, '
                     'and with it the flow of every vortex, which is known here for round films only (unlike a '
                     f'{PIN_FEATURE}, which leaves the film as it is). Use superfluid_film_3d; light that is '
                     'even around the axis: em_fdfd_bor with an optical_deformation coupling',
    CLUSTER_FEATURE: f'scatters vortices over a flat film: give a {VORTEX_FEATURE} feature positions and angles'}
PIN_COLUMNS = (('angle', 'deg'), ('distance', 'm'), ('film_part', '1'))            # behind those of the flat pin_table
START_COLUMNS = (*_START_COLUMNS, ('earlier_x', 'm'), ('earlier_y', 'm'))
AXISYMMETRIC_SCALARS = {'trap_depth': 'energy a vortex needs to leave the deepest trap [J], 0 without one (with a '
                                      'trap_table)'}


# ---- apply ----
def _angles(count, values) -> list:
    """[deg] of count vortices; ValueError where the numbers do not match."""
    angles = values['angles']
    if angles is None:
        return [0.0] * count
    if len(angles) != count:
        raise ValueError(f'angles has {len(angles)} entries for {count} place(s): give one per place, selected points '
                         'first, or leave it empty (all at 0)')
    return [float(own) for own in angles]


def _apply_vortex(ctx, solver, feature_spec, values, selection):
    places = _places(ctx, feature_spec, values, selection)
    _vortices(solver).add_singles(feature_spec.name, places, np.radians(_angles(len(places), values)),
                                  values['quantum_number'])
    return None


def _apply_pins(ctx, solver, feature_spec, values, selection):
    places = _places(ctx, feature_spec, values, selection)
    _vortices(solver).add_sites(feature_spec.name, places, np.radians(_angles(len(places), values)),
                                **_pin_strength(feature_spec, values))
    return None


class _Motion:
    """Settings of one vortex_motion feature and the path it solved."""

    def __init__(self, duration, samples):
        self.duration, self.samples = duration, samples
        self.solved, self.path = None, None                                        # (static solve, RoundHistory)
        self.light = LightPath()

    def history(self, solver):
        if self.duration is None or solver._profile is None:
            return None
        if self.solved is not solver._profile:
            self.path, self.solved = solver.vortices.trajectories(self.duration, self.samples), solver._profile
        return self.path


def _apply_motion(ctx, solver, feature_spec, values, selection):
    from .vortex_motion import VortexMotion
    _vortices(solver).set_motion(VortexMotion(values['friction'], values['transverse_friction'], values['core_radius'],
                                              values['capture_distance'], name=solver.label,
                                              release_velocity=values['release_velocity'],
                                              edge_nucleation=values['edge_nucleation']),
                                 capture=values['capture'] == AT_RADIUS, seed=values['seed'])
    return _Motion(values['duration'], values['samples'])


def _apply_traps(ctx, solver, feature_spec, values, selection):
    from .vortices_outline import OutlineTraps
    return OutlineTraps(solver, feature_spec.name, _vortices(solver), core_radius=values['core_radius'],
                        friction=values['friction'], transverse_friction=values['transverse_friction'])


def _apply_curve(ctx, solver, feature_spec, values, selection):
    _vortices(solver)
    return dict(values)


# ---- results ----
def _motion_result(session, solver, motion, feature_spec, options):
    from .vortex_pinning import FREE
    history = motion.history(solver)
    if history is None:
        raise ResultNotSolved(f"{MOTION_FEATURE} '{feature_spec.name}': nothing solved yet (it needs a duration)")
    present = np.isfinite(history.places[:, :, 0])
    loss, pins = history.friction_loss + history.removal_loss, solver.vortices.has_pins
    sheds = solver.vortices.motion.release_velocity is not None
    if sheds:
        loss = loss - history.release_work
    if pins:
        loss = loss + history.pin_energies + history.capture_loss
    series = {'vortices': present.sum(axis=1).astype(np.float64), 'kinetic_energy': history.energies,
              'angular_momentum': history.momenta, 'pinned': history.held.sum(axis=1).astype(np.float64),
              'friction_loss': history.friction_loss, 'removal_loss': history.removal_loss,
              'energy_balance': history.energies + loss}
    units = {'vortices': '1', 'kinetic_energy': 'J', 'angular_momentum': 'kg m^2/s', 'pinned': '1',
             'friction_loss': 'J', 'removal_loss': 'J', 'energy_balance': 'J'}
    quanta = history.edge_quanta.astype(np.float64)
    for edge in np.flatnonzero(quanta.any(axis=0))[:MAX_TRACKS]:
        series[f'hole_quanta_{edge + 1}'], units[f'hole_quanta_{edge + 1}'] = quanta[:, edge], '1'
    names, own = [index for index in range(history.count) if present[:, index].any()], {}
    for index in names[:MAX_TRACKS]:
        for name, column, unit in (('x', 0, 'm'), ('y', 1, 'm'), ('angle', 2, 'deg'), ('distance', 3, 'm')):
            series[f'{name}_{index + 1}'], units[f'{name}_{index + 1}'] = history.places[:, index, column], unit
    if pins:
        own = {'pin_energy': history.pin_energies, 'total_energy': history.energies + history.pin_energies,
               'capture_loss': history.capture_loss,
               'pinned_by_sites': (history.sites != FREE).sum(axis=1).astype(np.float64)}
        series.update(own)
        units.update(dict.fromkeys(own, 'J'), pinned_by_sites='1')
    if sheds:
        series['release_work'], units['release_work'] = history.release_work, 'J'
    ends = np.array([int(np.flatnonzero(present[:, index])[-1]) for index in names], dtype=np.int64)
    held = [index + 1 for index, end in zip(names, ends) if end == len(history.times) - 1 and history.held[end, index]]
    result = {'kind': 'xy', 'x': np.array(history.times), 'x_label': 'Time', 'x_unit': 's', 'y_label': 'vortex motion',
              'y_labels': {'1': 'number', 'J': 'energy', 'm': 'place'},
              'series': series, 'series_units': units, 'paths_left_out': max(len(names) - MAX_TRACKS, 0),
              'notes': solver.vortices.motion_notes(), 'warnings': solver.vortices.motion_warnings(),
              'lost': [{'time': time, 'where': where, 'vortices': list(numbers)}
                       for time, where, numbers in history.lost],
              'events': [dict(event) for event in history.events], 'held_at_the_end': held}
    return add_light(session, solver, motion, history, result)


def _traps_result(session, solver, traps, feature_spec, options):
    from .vortex_traps import COLUMNS
    _require_solved(solver, feature_spec)
    rows, notes, warnings = traps.table()
    friction, transverse = traps.friction()
    return _table((*COLUMNS, *OWN_COLUMNS, *traps.extra_columns), rows, notes=notes, warnings=warnings,
                  friction=friction, transverse_friction=transverse)


def _pin_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    return _table((*_PIN_COLUMNS, *PIN_COLUMNS), solver.vortices.pin_rows(core_radius))


def _curve_result(session, solver, values, feature_spec, options):
    _require_solved(solver, feature_spec)
    part, vortices = values['part'] - 1, solver.vortices
    line = vortices.profile(part, values['core_radius'], 1 if values['sense'] == COUNTER_CLOCKWISE else -1)
    units = {'energy': 'J', 'velocity_around': 'm/s', 'circling_frequency': 'Hz', 'thickness': 'm', 'x': 'm', 'y': 'm',
             'energy_by_pull': 'J', 'energy_by_heat': 'J'}
    units = {name: unit for name, unit in units.items() if name in line}
    return {'kind': 'xy', 'x': line['distance'], 'x_label': 'Distance along the film', 'x_unit': 'm',
            'y_label': 'energy of one vortex', 'series': {name: line[name] for name in units}, 'series_units': units,
            'series_apart': ['thickness'], 'part': values['part'],
            'notes': vortices.thin_notes(part) + vortices.heat_notes(),
            'warnings': vortices.mesh_warnings(part)}


# ---- validation ----
def _validate_single(vctx, physics_spec, feature_spec, values):
    issues = _validate_vortex(vctx, physics_spec, feature_spec, values)
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', feature_path(physics_spec, feature_spec), (
            'stays where it is in a time_dependent run of a round film, which is even around the axis. All it does '
            'there is to thin the film at rest by the pressure of its flow averaged around the axis: waves even '
            'around the axis run across that flow')))
    return issues + _validate_angles(vctx, physics_spec, feature_spec, values)


def _validate_angles(vctx, physics_spec, feature_spec, values) -> list:
    if values['angles'] is not None and all(isinstance(name, str) for name in feature_spec.selection or ()):
        count = len(vctx.objects(feature_spec.selection)) + len(values['positions'] or ())
        try:
            _angles(count, values)
        except ValueError as error:
            return [Issue('error', feature_path(physics_spec, feature_spec), str(error))]
    return []


def _validate_sites(vctx, physics_spec, feature_spec, values):
    return (_validate_pins(vctx, physics_spec, feature_spec, values)
            + _validate_angles(vctx, physics_spec, feature_spec, values))


def _validate_motion(vctx, physics_spec, feature_spec, values):
    path, issues = feature_path(physics_spec, feature_spec), []
    if values['capture_distance'] is not None and values['capture_distance'] < values['core_radius']:
        issues.append(Issue('error', path, 'capture_distance is smaller than the vortex core'))
    if values['edge_nucleation'] and values['release_velocity'] is None:
        issues.append(Issue('error', path, 'edge_nucleation needs release_velocity, the speed along an edge at which '
                                           'vortices appear: no value of a real edge is built in'))
    if vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.append(Issue('error', path, 'a time_dependent run of a round film is even around the axis and cannot '
                                           'carry single vortices along: use another study with a duration here '
                                           '(motion over the film at rest), or superfluid_film'))
    elif values['duration'] is None:
        issues.append(Issue('warning', path, 'the vortices stay where they are: give a duration to follow them over '
                                             'the film at rest'))
    return issues


def _round_film(vctx, physics_spec) -> str:
    """'disk' or 'ring' where the film of a planar model is one whole round piece with one coating, else ''."""
    films = list(enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,)))
    if len(films) != 1 or len(films[0][1]) != 1:
        return ''
    (feature, (name,)), = films
    shape, holes = vctx.shapes.get(name), []
    if shape is not None and shape.kind == 'difference':
        holes = [vctx.shapes.get(own) for own in shape.values['subtract']]
        shape = vctx.shapes.get(shape.values['base'])
    if shape is None or len(holes) > 1 or any(own is None or own.kind != 'circle' for own in (shape, *holes)):
        return ''
    x, y, radius = (shape.values[key] for key in ('cx', 'cy', 'r'))
    if any(max(abs(own.values['cx'] - x), abs(own.values['cy'] - y)) > 1e-9 * radius or own.values['r'] >= radius
           for own in holes) or not all(vctx.domain_map.contains(x + a * radius, y + b * radius)
                                        for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1))):
        return ''
    alpha = _param(feature, 'alpha_vdw')
    typed = [alpha] if alpha is not None else [
        properties.get(ALPHA_ARRAY) for _, properties, _ in selected_material_data(vctx.spec)]
    numbers = {plain_number(value, vctx.parameters) for value in typed if value is not None}
    return '' if len(numbers) != 1 or None in numbers else 'ring' if holes else 'disk'


def _round_hint(vctx, physics_spec, values) -> list:
    """An info where the axisymmetric type follows the vortices of a planar film alike, and much faster."""
    moving = enabled(physics_spec, MOTION_FEATURE)
    if (len(moving) != 1 or vctx.study_type != STATIONARY_STUDY or vctx.domain_map is None or vctx.spec.dimensions != 2
            or not enabled(physics_spec, VORTEX_FEATURE) or values['up_direction'] != OUT_OF_PLANE
            or _param(moving[0], 'duration') is None or _param(moving[0], 'pair_velocity') is not None
            or _param(moving[0], 'areas')                                              # planar films only
            or any(feature.enabled and feature.type not in _ALIKE_ON_ROUND for feature in physics_spec.features)
            or any(coupling.enabled and physics_spec.name in (coupling.source, coupling.target)
                   for coupling in vctx.spec.couplings)):
        return []
    shape = _round_film(vctx, physics_spec)
    return [] if not shape else [Issue('info', feature_path(physics_spec, moving[0]), (
        f'the film is a round {shape} with one even coating: the type {AXISYMMETRIC_TYPE_NAME} moves these vortices along '
        'the same paths far faster (about 1 s instead of 8 to 25 s for one to five vortices on a disk with 24 elements '
        'along its radius). Draw half of the cross-section there, a flat slab with only coat_top on, give each vortex '
        'its distance from the axis and its angles; the series x_<k> is then the distance from the axis, angle_<k> the '
        'angle around it, <k> the number in the vortex_table'))]


def validate(vctx, physics_spec, values) -> list:
    """What single vortices on a round body do not go with; on a plane `_round_hint`."""
    if physics_spec.type == FILM_TYPE_NAME:
        return _round_hint(vctx, physics_spec, values)
    if physics_spec.type != AXISYMMETRIC_TYPE_NAME:
        return []
    own = enabled(physics_spec, VORTEX_FEATURE, PIN_FEATURE, MOTION_FEATURE, TRAP_FEATURE, CURVE_FEATURE)
    wrong = [Issue('error', feature_path(physics_spec, feature), _NOT_ROUND[feature.type])
             for feature in enabled(physics_spec, *_NOT_ROUND)]
    wrong += [Issue('error', feature_path(physics_spec, feature),
                    'pair_velocity: pairs do not appear in the film of a round body, only on a flat one '
                    '(superfluid_film); a post can let vortices go (release_velocity)')
              for feature in enabled(physics_spec, MOTION_FEATURE) if _param(feature, 'pair_velocity')]
    if starts := enabled(physics_spec, START_FEATURE):
        from .vortices_outline import ONLY_RADII
        wrong += [Issue('error', feature_path(physics_spec, feature),
                        f"does not go with '{starts[0].name}': {ONLY_RADII}")
                  for feature in enabled(physics_spec, MOTION_FEATURE)]
    if not own:
        return wrong
    from .vortices_outline import NOT_IN_CORNERS, NOT_IN_VOLUMES, NOT_WITH_SPREAD
    issues = wrong + [Issue('error', feature_path(physics_spec, feature), f'a film has one {TRAP_FEATURE}: remove or '
                                                                          'disable the others')
              for feature in enabled(physics_spec, TRAP_FEATURE)[1:]]
    for other, text in ((CORNER_FEATURE, NOT_IN_CORNERS), (FILLED_FEATURE, NOT_IN_VOLUMES)):
        found = enabled(physics_spec, other)
        issues += [Issue('error', feature_path(physics_spec, feature), f"does not go with '{found[0].name}': {text}")
                   for feature in own if found and (other == CORNER_FEATURE or feature.type != VORTEX_FEATURE)]
    spread = enabled(physics_spec, SPREAD_FEATURE)
    issues += [Issue('error', feature_path(physics_spec, feature), f"does not go with '{spread[0].name}': "
                                                                   f"{NOT_WITH_SPREAD}")
               for feature in enabled(physics_spec, VORTEX_FEATURE, PIN_FEATURE)
               if spread and (feature.type == VORTEX_FEATURE or _param(feature, 'occupied_quanta'))]
    return issues


# ---- features ----
_RIMS = ('A sharp rim, above all, holds a vortex: the film is thin there, and the energy of a vortex goes as the '
         'thickness. ')
_ESTIMATE = ('At a sharp rim this rests on about 2 nm of helium (some 6 atomic layers) taken as a thin film with the '
             'core and the superfluid fraction of the whole film: an estimate. Draw the rounding of your rim, none is '
             'assumed: a radius of 20 nm (3 nm of film) takes about 5 % off the depth and half off the escape_speed, a '
             'wider one more of both')
AXIS_POSITION = Param(
    'axis_position', 'float_list', None, label='Axis in the flat drawing', unit='m', optional=True,
    help='x, y of the point of the flat drawing that lies on the axis of this model. It has to be the middle of that '
         'round film (to 1 % of its radius). Empty: that middle is taken, the notes give it.',
    tip='Where the axis of the round body lies in the drawing of the earlier run.\n\nEmpty: in the middle of its film.')
_FLAT = {entry.name: entry for entry in definition_vortices.FLAT_FEATURES}
_FLAT_PARAMS = {name: {param.name: param for param in _FLAT[name].params}
                for name in (PIN_FEATURE, SURFACE_PIN_FEATURE, MOTION_FEATURE)}
_OUTLINE_PLACES = ('places on the drawn outline of a coated object, x the distance from the axis, y the height (off it '
                   'by 0.1 % of its length at most).')
AXISYMMETRIC_FEATURES = (
    FeatureType(
        START_FEATURE, 'Vortices of an earlier run', 'domain_condition', None, result_kind='table',
        params=(_START_FROM, _START_TIME, AXIS_POSITION,
                Param('face_height', 'float', None, label='Height of the face', unit='m', optional=True,
                      help='y of the level face of this body that was drawn flat. It has to look up. Empty: the '
                           'highest one, the notes give it.',
                      tip='Which flat face of the body the earlier film lies on.\n\nEmpty: the highest one.')),
        summary='Lays the vortices that a run on a flat film left behind onto the top of a round body.',
        description='For vortices made or moved in time on superfluid_film and then detected by the waves or '
                    f'vibrations of the whole body, whose film goes on around the rim. Each vortex becomes '
                    f'{SPREAD_FEATURE} at its distance from the axis, a current around a hole in the middle a '
                    'persistent_current. A wave of one '
                    'azimuthal order is split by both alike in first order; the angle of a vortex is not used '
                    '(superfluid_film_3d keeps it). The vortices stay where they are: for free ones the result holds '
                    'for one instant. An error: a flat film that is not round, a face of another size (5 %), another '
                    'temperature (1 %) or mean thickness on the face (5 %), a vortex beside the face, a current with '
                    'nothing to run around here. No vortex left is a result: a note says so. Columns as on a flat '
                    'film, x the distance from the axis, y the height, then earlier_x and earlier_y in the flat '
                    'drawing; number '
                    f'as in vortex_table. Not together with other vortices or currents, or {MOTION_FEATURE}. Notes: '
                    'axis and face, what is lost, which current goes on over the rim. The run keeps a copy, '
                    f'<feature>.start.json. {_ON_A_SOLID}',
        apply=_apply_start, result=partial(body_start_result, START_COLUMNS), validate=_validate_start, grids=_GRIDS),
    FeatureType(
        VORTEX_FEATURE, 'Vortex', 'domain_condition', 'point', object_kinds=('point',), min_entities=0,
        params=(_QUANTUM_NUMBER,
                Param('positions', 'table', None, label='Positions', optional=True, columns=(('x', 'm'), ('y', 'm')),
                      help=f'One vortex per row, besides the selected point objects: {_OUTLINE_PLACES}',
                      tip='Places of the vortices on the outline, if you do not draw them as points.'),
                Param('angles', 'float_list', None, label='Angles around the axis', unit='deg', optional=True,
                      help='One per vortex, selected points first, counter-clockwise seen from above. Empty: 0 for '
                           'all.',
                      tip='Where around the axis each vortex sits.\n\nEmpty: all at the same angle.')),
        summary='Whirls in the film at single places of the round body: on top, on a rim, on the side or below.',
        description='One quantised vortex at every place, on any coated face. quantum_number > 0 turns '
                    'counter-clockwise seen against the outward normal: on the underside, seen from above, clockwise. '
                    'For the waves it counts as its flow averaged around the axis, which is all of it in the first '
                    'order of a splitting (waves of one azimuthal_order; as spread_vortices at one radius). '
                    f'{DENT_TEXT}'
                    'The film shown is the mean around the axis, too shallow at a vortex beside it on any mesh; its light '
                    'shift is right to 1 % there for one quantum and 4 % for ten (11 % at two healing lengths from the axis). '
                    'Of two to four quanta on the axis it is up to 8 % too small with elements of four healing lengths, '
                    'right with elements of one. In a '
                    'time_dependent run it stays where it is. '
                    'vortex_table, flow_table, vortex_motion and trap_table take the whole flow, over rims and side to '
                    'the post or poles. On a body coated all round the quanta must add up to 0. Not with '
                    f'spread_vortices or corner_helium. {_ON_A_SOLID}',
        apply=_apply_vortex, validate=_validate_single, grids=_GRIDS),
    FeatureType(
        PIN_FEATURE, 'Pinning site', 'domain_condition', 'point', object_kinds=('point',), min_entities=0,
        params=(replace(_FLAT_PARAMS[PIN_FEATURE]['positions'],
                        help=f'One site per row, besides the selected point objects: {_OUTLINE_PLACES}',
                        tip='Places of the sites on the outline, if you do not draw them as points.'),
                Param('angles', 'float_list', None, label='Angles around the axis', unit='deg', optional=True,
                      help='One per site, selected points first, counter-clockwise seen from above. Empty: 0 for all.',
                      tip='Where around the axis each site lies.\n\nEmpty: all at the same angle.'),
                *(param for name, param in _FLAT_PARAMS[PIN_FEATURE].items() if name != 'positions')),
        summary='A spot on any face of the round body that holds a vortex until the flow past it is too fast.',
        description='As on a flat film (superfluid_film): energy -n^2 U (1 - d^2 / b^2)^2 for a vortex of n quanta at '
                    'the distance d < b (a model shape), largest force 8 n^2 U / (3 sqrt(3) b); the vortex is torn off '
                    'when the superflow past it is faster than the critical velocity. Give exactly one of depth, '
                    'thickness_change and critical_velocity. The site is one spot at one angle; it does not change the '
                    'film or its flow, so everything else stays round. d is the shortest way on the film: exact on '
                    'level faces, walls along the axis and cones; on a round face or rounded rim off by about d^2 / (6 '
                    'R1 R2), R1 and R2 the bending radii (a warning above 5 %). Refused: a site that reaches over a '
                    'sharp bend of the outline (30 deg or more), where that way is not well defined (a sharp rim holds '
                    f'vortices by itself: {TRAP_FEATURE}), over the end of the film at a post, or into another site. '
                    f'Held and released with a {MOTION_FEATURE} only; {PIN_TABLE_FEATURE} lists the sites. A site '
                    'smaller than the rounding of a rim adds to what the rim does.',
        apply=_apply_pins, validate=_validate_sites, grids=_GRIDS),
    FeatureType(
        SURFACE_PIN_FEATURE, 'Rough surface', 'domain_condition', None,
        params=tuple(_FLAT_PARAMS[SURFACE_PIN_FEATURE].values()),
        summary=_FLAT[SURFACE_PIN_FEATURE].summary,
        description='As on a flat film (superfluid_film), one threshold for all faces of the body: a vortex stops where '
                    'it is once the superflow past it is slower than 0.95 times critical_velocity (n quanta: n times '
                    'it) and is free above it; no pinning energy is counted (rules of Sachkou et al., Science 366, 1480 '
                    '(2019), supplement S3). On a sharp rim, which holds the vortex across, it holds against the push '
                    f'along the rim. Acts through a {MOTION_FEATURE}. One per film.',
        apply=_apply_surface_pinning, grids=_GRIDS),
    FeatureType(
        MOTION_FEATURE, 'Motion of the vortices', 'domain_condition', None, result_kind='xy',
        params=(Param('friction', 'float', 0.0, label='Mutual friction', unit='1', min=0.0,
                      help='Coefficient alpha of x_dot = (1 - alpha_t) v - alpha s N x v (s: sense of the vortex, N: '
                           'outward normal, v: superfluid velocity there) with the normal fluid at rest. 0: none. No '
                           'value is built in: in a film it depends on temperature and thickness.',
                      tip='Drag by the resting normal liquid. It lets vortices spiral to a rim or into each other. 0: '
                          'they circle for ever.'),
                Param('transverse_friction', 'float', 0.0, label='Transverse friction', unit='1', min=-1.0, max=1.0,
                      help='Coefficient alpha_t above; it changes the speed along the flow, no energy.',
                      tip='Slows the drift along the flow by this share. Usually 0.'),
                Param('capture_distance', 'float', None, label='Capture distance', unit='m', min=0.0,
                      min_exclusive=True, optional=True,
                      help='Two vortices of opposite sense closer than this destroy each other; a vortex this close to '
                           'an end of the film (a post) leaves it, and the flow around the post changes. Empty: 2 core '
                           'radii.',
                      tip='How close a vortex must come to another of opposite sense, or to a post, to '
                          'vanish.\n\nEmpty: two core radii.'),
                _CORE_RADIUS,
                Param('duration', 'float', None, label='Duration', unit='s', min=0.0, min_exclusive=True, optional=True,
                      help='The vortices are followed this long over the film at rest, from their drawn places; the '
                           'waves of the study still see them there. From near the middle of a disk to its rim takes '
                           'about 3e-3 s / alpha at 2 um radius and 10 nm of film, in proportion to the area.',
                      tip='How long to follow the vortices.'),
                Param('samples', 'int', 200, label='Recorded times', min=1, max=4000,
                      help='Equal steps of the duration. A vortex near a rim circles the axis up to some 1e5 times a '
                           'second: the recorded angles count whole turns, the film picture then draws the slow drift.',
                      tip='Number of recorded times.'),
                *(_FLAT_PARAMS[MOTION_FEATURE][name] for name in ('capture', 'seed')),
                Param('release_velocity', 'float', None, label='Release velocity', unit='m/s', min=0.0,
                      min_exclusive=True, optional=True,
                      help='When the superflow along the end of the film at a post is faster than this, a vortex of one '
                           'quantum leaves the post and the flow around it falls by one. It appears where the flow '
                           'carries it away, not at the post. The last quantum stays: its own flow cannot carry it '
                           'off. The next vortex waits until the first one no longer adds to the flow along the post. '
                           'Empty: posts keep their quanta. No value is built in: a smooth wall would release none '
                           'below the speed of third sound, what a rough one does has to be measured.',
                      tip='Flow speed at which a post starts to lose the flow around it, vortex by vortex.\n\nEmpty: '
                          'never.'),
                Param('edge_nucleation', 'bool', False, label='New vortices at outer edges',
                      help='The same at an end of the film that is no post but its outer edge (a coated top alone): '
                           'vortices enter there above release_velocity.',
                      tip='Also lets fast flow along the outer edge of the film create vortices.')),
        summary='Lets the vortices drift over the whole round body, over its rims too, and tells which rim catches '
                'them.',
        description='Point vortices without mass on the film at rest, each moved by the flow of the others, by the '
                    'uneven film and by its distance to poles and posts, slowed by mutual friction. With friction a '
                    'vortex drifts to thin film: a rim catches it and it stays part of the result, not lost. Alone it '
                    'comes to rest there (the pull across the rim turns it around the axis only while it drifts: '
                    'vortex_energy_curve); several of one sense spread around the rim. A vortex counts as held on the '
                    'edge of a sharp rim, on a rounded one within one film thickness of the lowest energy. Series '
                    'against x = time [s]: vortices, kinetic_energy [J], angular_momentum [kg m^2/s], pinned (number '
                    'held), friction_loss, removal_loss [J], energy_balance (their sum, constant up to numerical '
                    'errors), hole_quanta_<k> around the post at the first (1) and last (2) end of the outline, '
                    f'further film parts 3, 4, ..; of the first {MAX_TRACKS} vortices, numbers as in the vortex_table: '
                    'x_<k>, y_<k> on the drawing, angle_<k> [deg] around the axis, distance_<k> along the film. Key '
                    'events: time, kind (capture, release by a rim; pair, edge: lost), vortex, quantum_number and x, '
                    'y, angle, distance just before the change, for the other one of a pair partner, '
                    'partner_quantum_number, ..; held_by of capture and release: rim, site (then its number in site) '
                    'or rough_surface. With release_velocity also the kinds hole_release (off a post) and nucleation '
                    '(off an outer edge, both with edge = k of hole_quanta_<k>) and the series release_work [J], what '
                    'the flow gained by them (in energy_balance). With '
                    f'{PIN_FEATURE} or {SURFACE_PIN_FEATURE} also the series pin_energy, total_energy, capture_loss '
                    '[J] (all in energy_balance) and pinned_by_sites, how many of the pinned ones a site or the rough '
                    'surface holds. Key held_at_the_end: numbers of the held ones. '
                    f'{LIGHT_SHIFT_TEXT}'
                    'One vortex alone costs next to '
                    'nothing however often it circles, several a few seconds per turn while they drift. Refused: '
                    'time-dependent studies. Not included: creep out of a rim or site by heat (time_held of the trap_table, barrier '
                    'of the pin_table), new pairs in the film, the sound of a moving vortex.',
        apply=_apply_motion, result=_motion_result, validate=_validate_motion, grids=_GRIDS),
    FeatureType(
        TRAP_FEATURE, 'Vortex traps', 'monitor', None, result_kind='table',
        params=(
            Param('friction', 'float', None, label='Mutual friction', unit='1', min=0.0, optional=True,
                  help='alpha of vortex_motion, for settling_time and time_held. Empty: that of the vortex_motion '
                       'feature; without one these columns stay empty. No value is built in: 2e-6 fits vortices on '
                       'smooth silica at 0.5 K (7.5 nm, arXiv:1902.04409), older films gave 1e-2 to 1 (review: '
                       'arXiv:2011.12968). Both times go as 1 / alpha.',
                  tip='Drag of the resting normal liquid on a vortex. It decides how long heat takes to shake a vortex '
                      'out.\n\nEmpty: as in the motion of the vortices. Measured values run from 0.000002 to 1.'),
            Param('transverse_friction', 'float', None, label='Transverse friction', unit='1', min=-1.0, max=1.0,
                  optional=True,
                  help='alpha_t of vortex_motion, for the orbit_frequency of a trap on the axis. Empty: as there, else '
                       '0.',
                  tip='Usually 0 or empty.'),
            _CORE_RADIUS),
        summary='Finds the rims and other places of a round body that hold a vortex, how firmly, and how long heat '
                'leaves it there.',
        description='Energy W of one quantum along the outline on the film at rest, without the other vortices. '
                    + _RIMS + 'Columns as in the planar trap_table; one row per minimum, deepest first: place x, y on '
                              'the drawing, '
                    'thickness and temperature there, depth = W at the lowest pass that leads to a deeper trap or an '
                    "end of the film - W at the minimum, over k_B T, way_out ('trap k', 'edge k' as hole_quanta_k of "
                    'vortex_motion) and place of that pass. escape_speed: superflow past the rim that carries the '
                    'vortex over the pass; settling_time: from halfway to the pass down to a sharp rim, or of a smooth '
                    'valley onto its bottom; time_held: mean time until heat lifts it over the passes (settled in the '
                    "valley, so held_at_least is the same). shape: 'ring', the whole circle of ring_radius; a vortex "
                    "on it feels no pull around the axis and orbit_frequency is empty; 'point': on the axis. escape: "
                    'ring, or why no time is given (too_shallow: below 3 k_B T, no_friction, no_friction_given, '
                    'no_temperature, practically_for_ever, no_way_out). Last columns: film_part, distance along the '
                    'film, edge_radius of the drawn rounding (0 a sharp edge, empty elsewhere). '
                    f'{_ESTIMATE}. Elements at a sharp rim up to ten film thicknesses long, else a warning. '
                    f'{HEAT_HELP}.',
        apply=_apply_traps, result=_traps_result, grids=_GRIDS),
    FeatureType(
        PIN_TABLE_FEATURE, 'Pin table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Lists the pinning sites: how strongly they hold vortices and how hard the flow pulls.',
        description="One row per site (place 'site'), columns as on a flat film: x, y on the drawing, radius, depth U "
                    'and U over k_B T, critical_velocity and orbit_frequency (small circles around the centre) of the '
                    'vortex held there, or of a single quantum; vortex: its number, speed of the steady flow past it, '
                    'load = speed / critical_velocity (released above 1), displacement of its place of rest from the '
                    'centre, barrier: energy left to lift it over the rim of the site under that load, also over k_B '
                    'T: whether heat could lift it out (only reported, the motion has no such creep). Last columns: '
                    'angle [deg] around the axis, distance along the film, film_part. The rims that hold vortices are '
                    f'in the {TRAP_FEATURE}, whose energies are without the sites.',
        apply=_apply_table, result=_pin_table_result, grids=_GRIDS),
    FeatureType(
        CURVE_FEATURE, 'Energy of a vortex along the film', 'monitor', None, result_kind='xy',
        params=(_PART,
                Param('sense', 'choice', COUNTER_CLOCKWISE, label='Sense of the vortex',
                      choices=(COUNTER_CLOCKWISE, CLOCKWISE),
                      choice_labels=((COUNTER_CLOCKWISE, 'Counter-clockwise'), (CLOCKWISE, 'Clockwise')),
                      help='Seen against the outward normal. Both alike without a persistent_current.',
                      tip='It matters only next to a flow around a post.'),
                _CORE_RADIUS),
        summary='Plots the energy of one vortex against its place on the outline, and how fast it circles there.',
        description='Against the distance along the film, from its first end over underside, side and top: energy [J] '
                    'of one quantum there (with a persistent_current: less that of the current alone), velocity_around '
                    '[m/s] and circling_frequency [Hz], > 0 counter-clockwise seen from above, with which it circles '
                    'the axis while it is there (0 on a sharp rim, which holds it), thickness, x, y. Without the other '
                    f'vortices. {_RIMS}{_ESTIMATE}. On a film that heat warms also energy_by_pull and energy_by_heat: '
                    'the energy less that on the film without the pull of the light, or without the heat.',
        apply=_apply_curve, result=_curve_result, grids=_GRIDS),
)
