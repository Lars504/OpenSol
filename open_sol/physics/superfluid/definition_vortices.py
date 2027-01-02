"""The vortex features of the superfluid film types: vortices, random clusters, persistent currents, pins that hold
vortices, their tables, the splitting of waves that run with and against the flow, and the motion of vortices."""
# Runtime: vortices.FilmVortices (one per film solver, made by the first of these features), vortex_flow, vortex_motion,
# vortex_pinning.
# The 3D type has its own features of the same names (definition_vortices_3d): none of this module (NOT_ON_SURFACES). None
# for 1D models (grids: triangles only).
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.definition_helpers import EXPORT_CLASH_NOTE, count_value, validate_points_inside
from ...model.expressions import ExpressionError
from ...model.geometry import GEOMETRY_KINDS, bounding_box, cad_file_path
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ...model.varied_values import stays_idle
from .definition_common import (AXISYMMETRIC_TYPE_NAME, CREST_COLUMNS, CREST_TEXT, EIGEN_STUDIES, FILM_TYPE_NAME,
                                SOLID_COLUMNS, LIGHT_DRIVE_FEATURE, SURFACE_TYPE_NAME, enabled)
from .laws import CIRCULATION_QUANTUM
from .modes import EXTRA_PAIRS
from .vortex_energy import friction_doubts
from .vortex_light_path import LightPath

VORTEX_FEATURE, CLUSTER_FEATURE, CURRENT_FEATURE = 'vortex', 'vortex_cluster', 'persistent_current'
SPREAD_FEATURE, MOTION_FEATURE, START_FEATURE = 'spread_vortices', 'vortex_motion', 'earlier_vortices'
SPLITTING_FEATURE, VORTEX_TABLE_FEATURE, FLOW_TABLE_FEATURE = 'vortex_splitting', 'vortex_table', 'flow_table'
COUNT_FEATURE = 'vortex_count'                     # definition_vortex_count
SWING_FEATURE = 'swing'                            # definition_swing
SPLITTING_FEATURES = (SPLITTING_FEATURE, COUNT_FEATURE,
                      SWING_FEATURE)   # those that need the waves at rest, their pairs
PIN_FEATURE, SURFACE_PIN_FEATURE, PIN_TABLE_FEATURE = 'pin_site', 'surface_pinning', 'pin_table'
# those that make a flow (a pin with a vortex on it; an empty one still makes the film's FilmVortices, estimated alike)
FLOW_FEATURES = (VORTEX_FEATURE, CLUSTER_FEATURE, CURRENT_FEATURE, SPREAD_FEATURE, PIN_FEATURE, START_FEATURE)
UNREAD_START = 10              # vortices of an earlier run that cannot be read yet, for the estimates
CORE_RADIUS = 1e-10            # = vortices.CORE_RADIUS (source there); the runtime modules load with the solver only
COUNTER_CLOCKWISE, CLOCKWISE, MIXED = 'counter_clockwise', 'clockwise', 'mixed'
_SIGNS = {COUNTER_CLOCKWISE: 1, CLOCKWISE: -1, MIXED: 0}
AT_RADIUS, NEVER = 'at_radius', 'never'                        # vortex_motion.capture
MAKING_SPEEDS = ('release_velocity', 'pair_velocity')          # of vortex_motion: they make vortices
_HEAT_SIGNAL = 'heat_signal'             # = definition_nonlinear.WARMING_FEATURE, which reads this
STRENGTHS = ('depth', 'thickness_change', 'critical_velocity')  # pin_site: exactly one is given
_NOTICED_SPREAD = 1e-3         # of the superfluid fraction along a warm film, from which vortex_splitting tells it
MAX_TRACKS = 50                # vortices whose paths, and holes whose quanta, the motion result lists
_GRIDS = (TRIANGLE_MESH,)


def _vortices(solver):
    from .vortices import film_vortices
    return film_vortices(solver)


# ---- apply ----
def _places(ctx, feature_spec, values, selection) -> list:
    """(x, y) [m] of the selected points, then of the typed rows."""
    places = [ctx.point(name) for name in selection.objects] + [tuple(row) for row in values['positions'] or ()]
    if not places:
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}': select point objects or type positions")
    return places


def _apply_vortex(ctx, solver, feature_spec, values, selection):
    places = _places(ctx, feature_spec, values, selection)
    _vortices(solver).add_vortices(feature_spec.name, places, [int(values['quantum_number'])] * len(places))
    return None


def _pin_strength(feature_spec, values) -> dict:
    """Arguments of FilmVortices.add_pins but for the places."""
    given = [name for name in STRENGTHS if values[name] is not None]
    if len(given) != 1:
        raise ValueError(f"{PIN_FEATURE} '{feature_spec.name}': {_strength_text(given)}")
    return {'radius': values['radius'], 'strength': (given[0], float(values[given[0]])),
            'capture_radius': values['capture_radius'], 'quanta': int(values['occupied_quanta'])}


def _apply_pins(ctx, solver, feature_spec, values, selection):
    _vortices(solver).add_pins(feature_spec.name, _places(ctx, feature_spec, values, selection),
                               **_pin_strength(feature_spec, values))
    return None


def _apply_start(ctx, solver, feature_spec, values, selection):
    from .vortex_start import read_start
    try:
        start = read_start(cad_file_path(values['start_from'], ctx.spec.source_folder), values['time'])
        where = {name: values[name] for name in ('axis_position', 'face_height', 'edge_distance') if name in values}
        if where and (problem := _axis_problem(values)):
            raise ValueError(problem)
    except ValueError as error:
        raise ValueError(f"{START_FEATURE} '{feature_spec.name}': {error}") from error
    _vortices(solver).set_start(feature_spec.name, start, **where)
    return start


def _axis_problem(values) -> str:
    place = values.get('axis_position')
    return '' if place is None or len(place) == 2 else f'axis_position needs two numbers, x and y, not {len(place)}'


def _strength_text(given) -> str:
    return (f"needs exactly one of {', '.join(STRENGTHS)}, which say in different ways how strongly it holds a vortex; "
            f"given: {', '.join(given) or 'none'}")


def _apply_surface_pinning(ctx, solver, feature_spec, values, selection):
    _vortices(solver).set_surface_pinning(feature_spec.name, values['critical_velocity'], values['mean_free_path'])
    return None


def _apply_cluster(ctx, solver, feature_spec, values, selection):
    _vortices(solver).add_cluster(feature_spec.name, count=values['count'], sign=_SIGNS[values['sense']],
                                  centre=ctx.point(selection.objects[0]), radius=values['radius'],
                                  spacing=values['smallest_distance'], seed=values['seed'])
    return None


def _apply_hole_current(ctx, solver, feature_spec, values, selection):
    name, vortices = feature_spec.name, _vortices(solver)
    problem = _hole_marks_text(bool(selection.entities), values)
    if problem:
        raise ValueError(f"{CURRENT_FEATURE} '{name}': {problem}")
    if values['positions']:
        vortices.add_hole_currents_at(name, values['positions'], _quanta_per_hole(values))
    else:
        vortices.add_hole_current(name, ctx.domain_mask(selection.entities), values['quantum_number'])
    return None


def _quanta_per_hole(values) -> list:
    """Quantum number of every row of positions."""
    listed = values['quantum_numbers']
    return [int(values['quantum_number'])] * len(values['positions']) if listed is None else [int(own) for own in listed]


def _hole_marks_text(selected, values) -> str:
    """What is wrong with the marks and quantum numbers of a persistent_current of a planar film; '' for nothing."""
    positions, listed = values['positions'] or (), values['quantum_numbers']
    if selected and positions:
        return ('is marked twice, by an object and by positions: use one of them (a second feature for further holes)')
    if not selected and not positions:
        return ('marks no hole: select an object that lies in the hole, or type positions, one point in each hole')
    if listed is None:
        return ('quantum_number is 0, which is no flow: use 1, -1, .. or disable the feature'
                if values['quantum_number'] == 0 else '')
    if not positions:
        return 'quantum_numbers belongs to typed positions: use quantum_number for the hole of the selected object'
    if len(listed) != len(positions):
        return (f'quantum_numbers has {len(listed)} entries for {len(positions)} positions: give one per row, or leave it '
                'empty for quantum_number in every hole')
    if any(own != round(own) for own in listed):
        return 'quantum_numbers must be whole numbers: a circulation is a multiple of h / m_4'
    return '' if any(listed) else 'every entry of quantum_numbers is 0, which is no flow: disable the feature'


def _apply_ring_current(ctx, solver, feature_spec, values, selection):
    _vortices(solver).add_ring(feature_spec.name, values['quantum_number'], values['part'])
    return None


def _apply_spread(ctx, solver, feature_spec, values, selection):
    if values['net_quanta'] == 0:              # validation says so
        return None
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
        self.pairs = {}         # number of a resonance -> (resonance_at_rest, +-1: counter-clockwise or not, splitting)

    def observe(self, solver, eigen_solve) -> None:
        vortices = _vortices(solver)
        rows, self.notes = vortices.splitting(eigen_solve)
        self.rows = [(*row, *vortices.solved_pairs.get(row[0], (None, None)), *vortices.pair_crests[row[0]])
                     for row in rows]
        self.solve, self.pairs, place = eigen_solve, {}, 7 + len(vortices.no_place)      # of solved_splitting
        for row in rows:
            if row[2] == 'total':
                for sense, number in zip((1, -1), vortices.solved_pairs.get(row[0], ())):
                    if number is not None:
                        self.pairs[number] = (row[0], sense, math.nan if row[place] is None else row[place])


def _apply_splitting(ctx, solver, feature_spec, values, selection):
    """The _Splitting of the film: one for all SPLITTING_FEATURES, made by the first."""
    if solver.splitting_record is None:
        _vortices(solver)
        if solver.name == AXISYMMETRIC_TYPE_NAME:
            solver.wave_searches += 2                          # at rest, against the flow
        else:
            solver.wave_searches += 1
            solver.partner_modes = EXTRA_PAIRS
        solver.splitting_record = _Splitting()
        solver.add_mode_observer(feature_spec.name, solver.splitting_record.observe)
    return solver.splitting_record


class _Motion:
    """Settings of one vortex_motion feature and the path it solved over a resting film."""

    def __init__(self, duration, samples):
        self.duration, self.samples = duration, samples
        self.solved, self.path = None, None    # (static solve, VortexHistory)
        self._told = None                      # (SplittingResponse, VortexHistory, what it gave)
        self.light = LightPath()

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

    def splittings(self, solver, history) -> tuple:
        """vortex_signal.SplittingResponse.along for the pairs of a vortex_splitting feature in the last resonance
        solve; ({}, []) without one, or in a run in time."""
        response = solver.vortices.response
        if solver.eigen_solve is None or solver.splitting_record is None or response is None or (
                solver.splitting_record.solve is not solver.eigen_solve):
            return {}, []
        if self._told is None or self._told[0] is not response or self._told[1] is not history:
            self._told = response, history, response.along(history)
        return self._told[2]


def _apply_motion(ctx, solver, feature_spec, values, selection):
    from .vortex_motion import VortexMotion
    vortices = _vortices(solver)
    motion = VortexMotion(values['friction'], values['transverse_friction'], values['core_radius'],
                          values['capture_distance'], name=solver.label, release_velocity=values['release_velocity'],
                          edge_nucleation=values['edge_nucleation'], pair_velocity=values['pair_velocity'],
                          most_pairs=values['most_pairs'])
    if values['areas']:
        from ...model.geometry import rasterize
        from .vortex_areas import AreaClock
        shapes = ctx.resolved_geometry
        motion.watch = AreaClock([(name, lambda x, y, name=name: np.asarray(rasterize(name, shapes, x, y, np), dtype=bool),
                                   bounding_box(name, shapes)) for name in dict.fromkeys(values['areas'])])
    law = values['friction_law']
    if law is not None:
        motion.friction_law = lambda temperature: law.evaluate({**ctx.parameters, 'T': temperature})
    vortices.set_motion(motion, capture=values['capture'] == AT_RADIUS, seed=values['seed'])
    solver.add_time_participant(feature_spec.name, vortices)
    vortices.path = _Motion(values['duration'], values['samples'])
    return vortices.path


# ---- results ----
_SPLITTING_COLUMNS = (('resonance_at_rest', '1'), ('frequency_at_rest', 'Hz'), ('source', '1'), ('number', '1'),
                      ('x', 'm'), ('y', 'm'), ('quantum_number', '1'), ('splitting_at_rest', 'Hz'),
                      ('first_order_splitting', 'Hz'), ('solved_splitting', 'Hz'))
# behind all others: the numbers of the two waves in the solve with flow, their crests around
_SOLVED_COLUMNS = (('counter_clockwise_resonance', '1'), ('clockwise_resonance', '1'), *CREST_COLUMNS[:2])
_LEDGER_SERIES = (('friction_loss', 'friction_loss'), ('capture_loss', 'capture_loss'), ('removal_loss', 'removal_loss'),
                  ('release_work', 'release_work'), ('wave_work', 'work'), ('shaking_loss', 'shaking_loss'))
MESH_SERIES = ('mesh_work', 'mesh_work_sum')
MESH_TEXT = ('mesh_work [J]: errors of the film mesh push vortices across the flow a little, as friction does; from time '
             'to time they are put back to where the energy of the flow and the losses say. mesh_work is what that '
             'changed in the energy, mesh_work_sum the sum of the absolute values. A warning says where this is not small '
             'against what friction took. ')
LIGHT_SHIFT_TEXT = (
    'With a duration and an optomechanical_coupling of the film the series light_shift_<its name> [Hz]: how much the dents '
    'of all vortices and currents shift that light, against the film without any, at each time (> 0: up). Its start is what '
    'they add to film_optical_shift; vortex_shift of a light_drive counts from its start instead. No mesh as fine as a core '
    'is needed. On 10 nm of helium it is right to 1 % for up to four quanta '
    'in one core and to 3 % for ten, but not for vortices within the healing length of each other or of an edge; '
    'a note compares it with the film solved at the start. A solved light must be solved '
    'in the same study. ')
_VORTEX_COLUMNS = (('source', '1'), ('number', '1'), ('x', 'm'), ('y', 'm'), ('quantum_number', '1'),
                   ('velocity_x', 'm/s'), ('velocity_y', 'm/s'), ('edge_distance', 'm'))
_START_COLUMNS = (('source', '1'), ('number', '1'), ('earlier_number', '1'), ('x', 'm'), ('y', 'm'),
                  ('quantum_number', '1'), ('held', '1'))
_FLOW_COLUMNS = (('kinetic_energy', 'J'), ('angular_momentum', 'kg m^2/s'), ('circulation', 'm^2/s'),
                 ('circulation_quanta', '1'), ('largest_speed', 'm/s'), ('largest_speed_over_third_sound', '1'))
_PIN_COLUMNS = (('place', '1'), ('number', '1'), ('feature', '1'), ('x', 'm'), ('y', 'm'), ('radius', 'm'), ('depth', 'J'),
                ('depth_over_kt', '1'), ('critical_velocity', 'm/s'), ('orbit_frequency', 'Hz'), ('vortex', '1'),
                ('quanta', '1'), ('speed', 'm/s'), ('load', '1'), ('displacement', 'm'), ('barrier', 'J'),
                ('barrier_over_kt', '1'))


def _table(columns, rows, **extra) -> dict:
    return {'kind': 'table', 'columns': [name for name, _ in columns], 'units': [unit for _, unit in columns],
            'rows': [list(row) for row in rows], **extra}


def _splitting_result(session, solver, record, feature_spec, options, columns=_SPLITTING_COLUMNS):
    if record.solve is None or record.solve is not solver.eigen_solve:
        raise ResultNotSolved(f"{SPLITTING_FEATURE} '{feature_spec.name}': not solved yet (run one of the studies "
                              f"{', '.join(EIGEN_STUDIES)})")
    columns = columns + ((SOLID_COLUMNS[0],) if solver.solid_name is not None else ()) + _SOLVED_COLUMNS
    extra = _splitting_heat_notes(solver)
    if solver.wall_notes():
        extra = {'notes': [*extra.get('notes', ()), *solver.wall_notes()]}
    return _table(columns, record.rows, warnings=list(record.notes), **extra)


def _splitting_heat_notes(solver) -> dict:
    """{} or {'notes': [text]} about waves whose temperature changes, and about a film that is warm at rest."""
    heat = solver.film_heat
    if heat is None or heat.name is None:
        return {}
    from .vortex_light import is_warmed, local_helium
    if not is_warmed(solver):
        return {'notes': [f"first_order_splitting is that of the waves at rest without the heat of '{heat.name}'; "
                          'solved_splitting has it']}
    texts = [f'both splittings are those of the film as warm as it rests, {solver.helium.temperature:.6g} K in the '
             f"mean; first_order_splitting leaves out how the waves change that temperature ('{heat.name}'), "
             'solved_splitting has it']
    thickness = solver.profile.thickness
    spread = float(np.max(np.abs(np.asarray(local_helium(solver).superfluid_fraction(thickness))
                                 / np.asarray(solver.helium.superfluid_fraction(thickness)) - 1.0)))
    if spread > _NOTICED_SPREAD:
        texts.append('the flow has the superfluid fraction of each place, the waves that of the mean temperature, up '
                     f'to {spread:.2g} of it apart: the splittings are off by a share of no more than about this')
    return {'notes': texts}


def _require_solved(solver, feature_spec) -> None:
    if solver._profile is None:
        raise ResultNotSolved(f"{feature_spec.type} '{feature_spec.name}': needs a solve first")


def rim_notes(solver, edges, places) -> list:
    """`FilmEdges.rim_note` for vortices at places on a planar film, unless the user says that the film ends there."""
    return [] if edges is None or solver.film_ends_at_edge else edges.rim_note(places)


def _vortex_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    vortices = solver.vortices
    rows, outline = vortices.rows(core_radius), vortices.edges is None
    columns = (*_VORTEX_COLUMNS, *(vortices.extra_columns if outline else ()))
    if vortices.has_pins:
        rows, columns = [(*row, state) for row, state in zip(rows, vortices.states())], (*columns, ('state', '1'))
    if outline:
        return _table(columns, rows)
    return _table(columns, rows, notes=rim_notes(solver, vortices.edges, vortices.present.positions))


def _start_table(vortices, start, feature_spec, columns, rows, net_quanta, hole_quanta):
    """Result of earlier_vortices with these rows, on any film."""
    from .vortex_start import COPY_SUFFIX
    more = {'warnings': list(vortices.start_warnings)} if vortices.start_warnings else {}
    return _table(columns, rows, notes=[
        f'Starts from {start.text()}. Time begins at 0 again; the waves, the energies booked and the state of random '
        'numbers of that run are not continued.', *vortices.start_texts], **more,
        taken_from=start.source, start_time=start.state['time'], start_title=start.state['title'],
        net_quanta=net_quanta, hole_quanta=hole_quanta,
        export_file=f'{feature_spec.name}{COPY_SUFFIX}', export_text=start.copy_text(), export_param='start_from')


def body_start_result(columns, session, solver, start, feature_spec, options):
    """As _start_result on a round or 3D body."""
    _require_solved(solver, feature_spec)
    vortices = solver.vortices
    vortices._require_flow()
    return _start_table(vortices, start, feature_spec, columns, vortices.start_rows, int(start.quanta.sum()),
                        sum(int(line['quanta']) for line in start.state['edges'] if line['kind'] == 'hole'))


def _start_result(session, solver, start, feature_spec, options):
    _require_solved(solver, feature_spec)
    vortices = solver.vortices
    begun, state = vortices.initial, start.state
    rows = [('vortex', index + 1, start.numbers[index], *begun.positions[index].tolist(), int(begun.quanta[index]),
             row['held']) for index, row in enumerate(state['vortices'])]
    middles = vortices.edges.loop_middles()[vortices.edges.holes]
    was = vortices.start_holes                                       # number there of every hole here
    rows += [('current', hole + 1, was[hole], *middles[hole].tolist(), int(begun.hole_quanta[hole]), '')
             for hole in np.flatnonzero(begun.hole_quanta).tolist()]
    return _start_table(vortices, start, feature_spec, _START_COLUMNS, rows, int(begun.quanta.sum()),
                        int(begun.hole_quanta.sum()))


def _pin_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    vortices = solver.vortices
    return _table(_PIN_COLUMNS, vortices.pin_rows(core_radius),
                  release_velocity=None if vortices.motion is None else vortices.motion.release_velocity)


def _flow_table_result(session, solver, core_radius, feature_spec, options):
    _require_solved(solver, feature_spec)
    totals, (speed, mach) = solver.vortices.totals(core_radius), solver.vortices.fastest()
    circulation = totals['circulation']
    return _table(_FLOW_COLUMNS, [[totals['kinetic_energy'], totals['angular_momentum'], circulation,
                                   circulation / CIRCULATION_QUANTUM, speed, mach]])


def add_light(session, solver, motion, history, result) -> dict:
    """The result of a vortex_motion with the shift of every light along the path (vortex_light_path), but in time."""
    if solver.time_stepper is None:
        series, notes, warnings = motion.light.series(solver, session.physics, history)
        result['series'].update(series)
        result['series_units'].update(dict.fromkeys(series, 'Hz'))
        result['notes'], result['warnings'] = [*result['notes'], *notes], [*result['warnings'], *warnings]
    return result


def _motion_result(session, solver, motion, feature_spec, options):
    history = motion.history(solver)
    if history is None or not history.times:
        raise ResultNotSolved(f"{MOTION_FEATURE} '{feature_spec.name}': nothing solved yet (a {TIME_DEPENDENT_STUDY} study "
                              'moves the vortices with the film; any other one needs a duration)')
    places = np.array(history.positions)                                                        # (t, n, 2)
    series = {'vortices': np.array(history.numbers, dtype=np.float64), 'kinetic_energy': np.array(history.energies),
              'angular_momentum': np.array(history.momenta)}
    units = {'vortices': '1', 'kinetic_energy': 'J', 'angular_momentum': 'kg m^2/s'}
    vortices, extra = solver.vortices, {}
    extra['events'] = [dict(event) for event in history.events]
    from .vortex_start import LEFT_SUFFIX
    study, last = session.spec.study.type, vortices.present if history.left is None else history.left
    extra.update(export_file=f'{feature_spec.name}{LEFT_SUFFIX}', export_text=vortices.left_text(
        last, history.times[-1], history=history, title=session.spec.title, physics=solver.label,
        feature=feature_spec.name, study=study))
    if vortices.has_pins or vortices.motion.makes_vortices:
        from .vortex_pinning import FREE
        series['net_quanta'], units['net_quanta'] = np.array(
            [history.quanta_at(time)[there].sum() for time, there in zip(history.times, np.isfinite(places[:, :, 0]))],
            dtype=np.float64), '1'
        series['pinned'], units['pinned'] = (np.array(history.held) != FREE).sum(axis=1).astype(np.float64), '1'
        energies = {'pin_energy': np.array(history.pin_energies),
                    'total_energy': np.array(history.energies) + np.array(history.pin_energies),
                    **{name: history.booked(booked) for name, booked in _LEDGER_SERIES}, 'energy_balance': history.balance()}
        series.update(energies)
        units.update(dict.fromkeys(energies, 'J'))
    quanta = np.array(history.hole_quanta, dtype=np.float64)                                    # (t, holes)
    for hole in np.flatnonzero(quanta.any(axis=0))[:MAX_TRACKS]:
        series[f'hole_quanta_{hole + 1}'], units[f'hole_quanta_{hole + 1}'] = quanta[:, hole], '1'
    shown = min(history.count, MAX_TRACKS)
    for number in range(shown):
        for axis, name in enumerate(('x', 'y')):
            series[f'{name}_{number + 1}'], units[f'{name}_{number + 1}'] = places[:, number, axis], 'm'
    warnings, watch = [], vortices.motion.watch
    if watch is not None:
        from .vortex_areas import COLUMNS
        rows = history.areas if solver.time_stepper is None else watch.rows(vortices.present.numbers, history.times[-1])
        extra['areas'] = [dict(zip(COLUMNS, row)) for row in rows]
    if solver.time_stepper is None:
        series.update({name: history.booked(name) for name in MESH_SERIES})
        units.update(dict.fromkeys(MESH_SERIES, 'J'))
        warnings = friction_doubts(history, history.ledgers[-1], vortices.motion.friction)
    notes = rim_notes(solver, vortices.edges, places[0])
    if vortices.motion.pairs is not None:
        notes += vortices.motion.pairs.doubts.values()
    splittings, mixed = motion.splittings(solver, history)
    for pair, values in splittings.items():
        series[f'splitting_{pair}'], units[f'splitting_{pair}'] = values, 'Hz'
    if mixed:
        notes.append(f"other waves mix into the pairs {', '.join(map(str, mixed))} at some places of the path: there "
                     'splitting_<n> is that of the pair alone')
    if solver.time_stepper is None:
        from .vortex_orbits import held_rows, orbit_notes
        held = held_rows(history, solver.vortex_traps)
        for number in sorted({hold.number for hold in history.holds})[:MAX_TRACKS]:
            turns = [hold.along(history.times) for hold in history.holds if hold.number == number]
            for name, unit, values in zip(('orbit_frequency', 'orbit_radius'), ('Hz', 'm'), np.sum(turns, axis=0)):
                series[f'{name}_{number}'], units[f'{name}_{number}'] = values, unit
        notes += orbit_notes(history, held, motion.duration, motion.samples)
        extra['held'] = held
    result = {'kind': 'xy', 'x': np.array(history.times), 'x_label': 'Time', 'x_unit': 's', 'y_label': 'vortex motion',
              'y_labels': {'1': 'number', 'J': 'energy', 'm': 'place'},
              'series': series, 'series_units': units, 'paths_left_out': history.count - shown,
              'notes': notes, 'warnings': warnings,
              'lost': [{'time': time, 'where': where, 'vortices': list(numbers)} for time, where, numbers in history.lost],
              **extra}
    return add_light(session, solver, motion, history, result)


# ---- validation ----
def _validate_quantum_number(vctx, physics_spec, feature_spec, values):
    if feature_spec.type == SPREAD_FEATURE:
        return [] if values['net_quanta'] or not stays_idle(vctx, feature_spec.params, ('net_quanta',)) else [
            Issue('info', feature_path(physics_spec, feature_spec), 'net_quanta is 0: there is no vortex')]
    if values['quantum_number'] == 0:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      'quantum_number is 0, which is no flow: use 1, -1, .. or disable the feature')]
    return []


def _validate_positions(vctx, physics_spec, feature_spec, values):
    """Typed positions inside the drawing."""
    if vctx.domain_map is None:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'the typed position ({x:.6g}, {y:.6g}) m lies outside the drawing')
            for x, y in values['positions'] or () if not vctx.domain_map.contains(x, y)]


def _validate_places(vctx, physics_spec, feature_spec, values):
    """At least one place, selected or typed, and all of them inside the drawing."""
    issues = validate_points_inside(vctx, physics_spec, feature_spec, values)
    if not values['positions'] and not feature_spec.selection:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'has no place: select point objects on the film, or type positions'))
    return issues + _validate_positions(vctx, physics_spec, feature_spec, values)


def _validate_vortex(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = (_validate_quantum_number(vctx, physics_spec, feature_spec, values)
              + _validate_places(vctx, physics_spec, feature_spec, values))
    if abs(values['quantum_number']) > 1:
        issues.append(Issue('info', path, 'a vortex of several quanta costs more energy than as many single ones and falls '
                                          'apart in a real film; only around a hole do several stay together '
                                          '(persistent_current)'))
    return issues


def _validate_hole_current(vctx, physics_spec, feature_spec, values):
    problem = _hole_marks_text(bool(feature_spec.selection), values)
    issues = [Issue('error', feature_path(physics_spec, feature_spec), problem)] if problem else []
    return issues + _validate_positions(vctx, physics_spec, feature_spec, values)


def _validate_pins(vctx, physics_spec, feature_spec, values):
    return _validate_places(vctx, physics_spec, feature_spec, values) + pin_issues(physics_spec, feature_spec, values)


def pin_issues(physics_spec, feature_spec, values) -> list:
    """What a pin_site says of itself, on any film."""
    path, issues = feature_path(physics_spec, feature_spec), []
    given = [name for name in STRENGTHS if values[name] is not None]
    if len(given) != 1:
        issues.append(Issue('error', path, _strength_text(given)))
    elif values[given[0]] == 0.0:
        issues.append(Issue('error', path, f'{given[0]} is 0: such a place holds nothing; remove or disable the feature'))
    if values['radius'] <= CORE_RADIUS:
        issues.append(Issue('error', path, f"radius {values['radius']:.3g} m is not larger than the vortex core "
                                           f'({CORE_RADIUS:.3g} m): give the radius of the place, not that of the vortex'))
    if values['capture_radius'] is not None and values['capture_radius'] > values['radius']:
        issues.append(Issue('error', path, 'capture_radius is larger than radius: outside the radius the site has no force; '
                                           'lower it or leave it empty'))
    if _repels(values) and values['occupied_quanta']:
        issues.append(Issue('error', path, 'pushes vortices away and cannot hold one: set occupied_quanta to 0, or make the '
                                           'site attract (depth > 0, thickness_change < 0)'))
    return issues


def _repels(values) -> bool:
    return (values['depth'] or 0.0) < 0.0 or (values['thickness_change'] or 0.0) > 0.0


def _validate_start(vctx, physics_spec, feature_spec, values):
    from .vortex_start import read_start
    path = feature_path(physics_spec, feature_spec)
    placing = (VORTEX_FEATURE, CLUSTER_FEATURE, SPREAD_FEATURE, PIN_FEATURE,
               *(() if physics_spec.type == SURFACE_TYPE_NAME else (CURRENT_FEATURE,)))      # there: around other edges
    others = [feature for feature in enabled(physics_spec, *placing)
              if feature.type != PIN_FEATURE or _param(feature, 'occupied_quanta')]
    if problem := _axis_problem(values):
        return [Issue('error', path, problem)]
    issues = [Issue('error', feature_path(physics_spec, feature), (
        f"places vortices or currents beside those that '{feature_spec.name}' brings from an earlier run, maybe the "
        'same ones twice: ' + ('set occupied_quanta to 0' if feature.type == PIN_FEATURE else
                               'disable one of the two')))
        for feature in others]
    if len(own := enabled(physics_spec, START_FEATURE)) > 1 and own[0] is not feature_spec:
        issues.append(Issue('error', path, f'a film has one {START_FEATURE} feature: remove or disable the others'))
    if not values['start_from'].strip():
        return [*issues, Issue('error', path, 'start_from is empty: give the folder of an earlier run')]
    try:
        start = read_start(cad_file_path(values['start_from'], vctx.spec.source_folder), values['time'])
        if physics_spec.type == AXISYMMETRIC_TYPE_NAME:
            from .vortex_start import round_start
            round_start(start, values['axis_position'], START_FEATURE)
    except ValueError as error:
        return [*issues, Issue('error', path, str(error))]
    return [*issues, Issue('info', path, f'starts from {start.text()}')]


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


def _friction_law_issues(vctx, physics_spec, values, path, live) -> list:
    if not values['friction']:
        return [Issue('error', path, 'friction_law gives only how friction changes with temperature: set friction, its '
                                     'value at the setting temperature')]
    if not live or not enabled(physics_spec, LIGHT_DRIVE_FEATURE, _HEAT_SIGNAL):
        return [Issue('info', path, f'friction_law does nothing here: only a run in time with a {LIGHT_DRIVE_FEATURE} '
                                    f'or a {_HEAT_SIGNAL} warms the film under its vortices')]
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if settings is None:
        return []
    start = float(settings['temperature'])
    try:
        found = float(values['friction_law'].evaluate({**vctx.parameters, 'T': start}))
    except (ExpressionError, ArithmeticError, TypeError, ValueError) as error:
        return [Issue('error', path, f'friction_law at {start:g} K: {error}')]
    return [] if 0.0 < found < math.inf else [
        Issue('error', path, f'friction_law gives {found:.3g} at the setting temperature {start:g} K: it must be > 0 '
                             'there')]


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
    for name in values['areas']:
        shape = vctx.shapes.get(name)
        if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            issues.append(Issue('error', path, f"areas: '{name}' " + (
                'is no object of the drawing' if shape is None else f'is a {shape.kind}: draw an object with an area')))
        elif min(high - low for low, high in zip(bounding_box(name, vctx.shapes)[:2],
                                                 bounding_box(name, vctx.shapes)[2:])) <= 0.0:
            issues.append(Issue('error', path, f"areas: '{name}' is empty"))
    if values['friction_law'] is not None:
        issues += _friction_law_issues(vctx, physics_spec, values, path, live)
    if values['edge_nucleation'] and values['release_velocity'] is None:
        issues.append(Issue('error', path, 'edge_nucleation needs release_velocity, the speed along an edge at which vortices '
                                           'appear: no value of a real edge is built in'))
    if values['pair_velocity'] is not None:
        narrowest = CIRCULATION_QUANTUM / (2.0 * math.pi * values['pair_velocity'])          # the width at the barrier
        if capture is not None and 2.0 * capture > 1.5 * narrowest:                          # vortex_pairs.py
            issues.append(Issue('error', path, (
                f'a pair appears {1.5 * narrowest:.3g} m wide at pair_velocity {values["pair_velocity"]:.3g} m/s, '
                f'narrower where the flow is faster: capture_distance {capture:.3g} m would destroy it at once. Lower '
                f'it to {0.5 * narrowest:.2g} m or less')))
        if not values['friction']:
            issues.append(Issue('info', path, 'without friction a new pair hardly opens: its two drift on side by '
                                              'side. Set friction to see them part or destroy each other'))
    return issues


def _param(feature, name):
    """Raw value of a parameter, None where it is not given."""
    return feature.params.get(name) if isinstance(feature.params, dict) else None


def _drawn_places(vctx, feature):
    """(values, (n, 2) places [m]) of a feature with places; None when they do not resolve (reported there)."""
    declared = next(entry for entry in FLAT_FEATURES if entry.name == feature.type)
    try:
        values = resolve_values(declared.params, feature.params, vctx.parameters)
    except (ValueError, TypeError, AttributeError):
        return None
    shapes = [vctx.shapes.get(name) for name in vctx.objects(feature.selection)]
    places = [(shape.values['x'], shape.values['y']) for shape in shapes if shape is not None and shape.kind == 'point']
    return values, np.array(places + [tuple(row) for row in values['positions'] or ()], dtype=np.float64).reshape(-1, 2)


def _validate_pinning(vctx, physics_spec, moving) -> list:
    """Pins against the motion and the drawn vortices."""
    issues, surfaces = [], enabled(physics_spec, SURFACE_PIN_FEATURE)
    for feature in surfaces[1:]:
        issues.append(Issue('error', feature_path(physics_spec, feature),
                            f'a film has one {SURFACE_PIN_FEATURE} feature: remove or disable the others'))
    pins, round_body = enabled(physics_spec, PIN_FEATURE), physics_spec.type == AXISYMMETRIC_TYPE_NAME
    if round_body and vctx.study_type == TIME_DEPENDENT_STUDY:
        issues += [Issue('info', feature_path(physics_spec, feature), (
            'does nothing in a time_dependent run of a round film, which moves no single vortices: use another study '
            f'and a {MOTION_FEATURE} with a duration')) for feature in (*pins, *surfaces)]
        return issues
    if (pins or surfaces) and not moving:
        text = ('' if not surfaces and any(_param(feature, 'occupied_quanta') for feature in pins)
                and vctx.study_type != TIME_DEPENDENT_STUDY else
                f"without a '{MOTION_FEATURE}' feature no vortex moves, so none is caught or torn off: add one")
        if text:
            level = 'warning' if vctx.study_type == TIME_DEPENDENT_STUDY else 'info'
            issues += [Issue(level, feature_path(physics_spec, feature), text) for feature in (*pins, *surfaces)]
    if physics_spec.type != FILM_TYPE_NAME or not moving or (_param(moving[0], 'capture') or AT_RADIUS) == NEVER:
        return issues
    vortices = [(feature, found[1]) for feature in enabled(physics_spec, VORTEX_FEATURE)
                if (found := _drawn_places(vctx, feature)) is not None and len(found[1])]
    for feature in pins:
        found = _drawn_places(vctx, feature)
        if found is None or not len(found[1]) or _repels(found[0]):
            continue
        reach = found[0]['radius'] if found[0]['capture_radius'] is None else found[0]['capture_radius']
        for vortex, places in vortices:
            apart = np.linalg.norm(places[:, None] - found[1], axis=-1).min(axis=1)
            near = int((apart < reach).sum())
            if near:
                issues.append(Issue('info', feature_path(physics_spec, vortex),
                                    f"{near} of {len(places)} within the capture radius of '{feature.name}': held there "
                                    'from the start, unless the flow is too fast'))
    return issues


def validate(vctx, physics_spec, values) -> list:
    """What the vortex features need from each other and from the settings."""
    issues, moving = [], enabled(physics_spec, MOTION_FEATURE)
    for feature in moving[1:]:
        issues.append(Issue('error', feature_path(physics_spec, feature),
                            f'a film has one {MOTION_FEATURE} feature: remove or disable the others'))
    if moving and not moves_vortices(physics_spec):
        issues.append(Issue('error', feature_path(physics_spec, moving[0]),
                            f"there is no vortex to move: add a '{VORTEX_FEATURE}' "
                            + (f"or '{CLUSTER_FEATURE}' feature" if physics_spec.type == FILM_TYPE_NAME else
                               f"feature or a '{PIN_FEATURE}' with occupied_quanta, or give a release_velocity")))
    issues += _validate_pinning(vctx, physics_spec, moving)
    if physics_spec.type == SURFACE_TYPE_NAME:             # the others: definition_vortices_3d
        return issues
    for feature in enabled(physics_spec, SPLITTING_FEATURE):
        if physics_spec.type == AXISYMMETRIC_TYPE_NAME and not int(values['azimuthal_order']):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                'waves of azimuthal order 0 run neither with nor against the flow: set azimuthal_order to 1 '
                                'or more'))
    if not enabled(physics_spec, *FLOW_FEATURES) and not (vctx.study_type == TIME_DEPENDENT_STUDY
                                                          and moves_vortices(physics_spec)):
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

_POSITIONS = Param('positions', 'table', None, label='Positions', optional=True, columns=(('x', 'm'), ('y', 'm')),
                   help='One site per row, besides the selected point objects.',
                   tip='Places of the sites, if you do not draw them as points.')
_ON_A_SOLID = ('On a vibrating solid (coupling solid_superfluid_motion) the flow is tied to the moving wall, and the '
               'vortices do not feel its vibration in an eigenfrequency study; not with light_heating, filled holes or '
               'corner_helium.')
_START_FROM = Param(
    'start_from', 'str', None, label='Run folder',
    help='Folder of an earlier run of a model with the same film and a vortex_motion feature, or the '
         'file <feature>.vortices.json in it (needed when that run moved the vortices of several '
         'films). Relative to the model file (absolute allowed). The run must have come to its end; '
         'a sweep is refused.',
    tip='Where the earlier run is saved.\n\nIts last vortices are where this one begins.')
_START_TIME = Param(
    'time', 'float', None, label='Time of that run', unit='s', min=0.0, optional=True,
    help='Take the vortices and currents of the recorded instant nearest to this time of the earlier run (which one: '
         'in the notes of the table). Empty: its end. Very long records are thinned to about 20,000 places.',
    tip='At which moment of the earlier run to take over its vortices.\n\nEmpty: at its end.')
DENT_TEXT = (
    'The film at rest feels the pressure of the flow down to core_radius, on any mesh: volume, thickness beside the '
    'vortex, light shift (film_optical_shift, helium_optical_shift, helium_wavelength_shift) and detuning of a light '
    'have the whole dent. Only its middle is shown too shallow, within the larger of two elements and the healing length '
    'sqrt(surface tension / (density x restoring force)), 55 nm on 10 nm of helium: a dent some 1 nm deep there; '
    'elements of half that length show it as it is. The light shift by 1 to 10 quanta is right '
    'to 2 % with elements up to four times that length and 4 % with eight times (10 nm of helium). Vortices nearer '
    'to each other than that length share one dent, which this does not count. ')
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
                    'eta v0) and -v0 . grad phi, as if the liquid within 0.2 element sizes of a vortex (or wherever it '
                    'is faster than half the third sound) turned like a solid body. '
                    f'{DENT_TEXT}'
                    'The vortices do not move with the waves; vortex_motion lets them move in their own flow. A held_edge is a wall for '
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
        CURRENT_FEATURE, 'Persistent current', 'domain_condition', 'domain', min_entities=0, max_entities=1,
        params=(_QUANTUM_NUMBER,
                Param('positions', 'table', None, label='Positions', optional=True, columns=(('x', 'm'), ('y', 'm')),
                      help='Instead of an object: one point in each hole that has a current, for the holes of an array, whose '
                           'copies cannot be selected one by one. A point on the film, in no hole, or two in the same hole '
                           'are refused.',
                      tip='Points that mark the holes, one in each, if you do not select an object.'),
                Param('quantum_numbers', 'float_list', None, label='Quanta per hole', optional=True, min=-10000, max=10000,
                      help='One whole number per row of positions (0: no current around that hole). Empty: quantum_number '
                           'around every one.',
                      tip='Different numbers of quanta for the holes in the list of positions.\n\nEmpty: the same for all.')),
        summary=_CURRENT_TEXT + 'select an object that lies in the hole, or type a point in it.',
        description='The circulation around the hole that holds the selected object (an object without film, fully enclosed '
                    'by film) is quantum_number x h / m_4; holes without this feature have none. The object only marks the '
                    'hole and need not fill it: the shape a difference takes away, selected as <object>.<shape>, or any '
                    'object drawn in the hole. The holes of an array need positions, one point in each. A '
                    'vortex pinned in a hole or on a pedestal is such a current. A hole filled with helium is thick film, '
                    'not a hole of the film: no current can be held around it. A hole keeps its quanta unless '
                    'vortex_motion has a release_velocity or a vortex reaches it. One mark per hole.',
        apply=_apply_hole_current, validate=_validate_hole_current, grids=_GRIDS),
    FeatureType(
        PIN_FEATURE, 'Pinning site', 'domain_condition', 'point', object_kinds=('point',), min_entities=0,
        params=(_POSITIONS,
                Param('radius', 'float', None, label='Radius', unit='m', min=0.0, min_exclusive=True,
                      help='Distance b at which the force of the site ends. It may be far smaller than a mesh element; a '
                           'thinner region that the mesh resolves needs no site, the flow follows its thickness anyway.',
                      tip='Size of the pit or bump that holds the vortex. Set it to that of your surface.'),
                Param('depth', 'float', None, label='Depth', unit='J', optional=True,
                      help='Energy U that a vortex of one quantum gains at the centre; n quanta: n^2 U. < 0: the site pushes '
                           'vortices away.', tip='How much energy it takes to pull a vortex out, in joules.'),
                Param('thickness_change', 'float', None, label='Thickness change', unit='m', optional=True,
                      help='Of the film at the site, < 0: thinner, which attracts: U = -rho_s (h / m_4)^2 dh ln(b / a0) / '
                           '(4 pi), what a vortex saves in the middle of a disk of radius b with that much less helium.',
                      tip='How much thinner the film is there. Negative: thinner, holds a vortex. Positive: pushes it away.'),
                Param('critical_velocity', 'float', None, label='Critical velocity', unit='m/s', min=0.0,
                      min_exclusive=True, optional=True,
                      help='Speed of the superflow that tears a vortex of one quantum off (n quanta: n times it).',
                      tip='The flow speed at which the site lets go of a vortex.'),
                Param('capture_radius', 'float', None, label='Capture radius', unit='m', min=0.0, min_exclusive=True,
                      optional=True,
                      help='A free vortex that comes this close to an empty site is held (vortex_motion.capture). At most '
                           'the radius. Empty: the radius.',
                      tip='How close a vortex must come to be caught.\n\nEmpty: the radius of the site.'),
                Param('occupied_quanta', 'int', 0, label='Vortex on the site', min=-10000, max=10000,
                      help='Quantum number of a vortex that every site of this feature holds at the start; 0: empty.',
                      tip='Put a vortex on the site from the start: 1 or -1. 0 leaves it empty.')),
        summary='A spot of the surface that holds a vortex until the flow past it is too fast.',
        description='A place smaller than the mesh with the energy -n^2 U (1 - r^2 / b^2)^2 for a vortex of n quanta at the '
                    'distance r < b (a model shape). Largest force 8 n^2 U / (3 sqrt(3) b); the vortex is torn off when the '
                    'Magnus force rho_s d (h / m_4) |n v| of the superflow v there (d: thickness), waves of a '
                    'time-dependent run included, exceeds it. A held vortex sits at the centre and acts on the film like any other. A site '
                    'holds one vortex. Give exactly one of depth, thickness_change and critical_velocity. The site itself '
                    'must lie on the film, farther than its radius from every edge and apart from other sites. Vortices '
                    'are caught and torn off with a vortex_motion feature only.',
        apply=_apply_pins, validate=_validate_pins, grids=_GRIDS),
    FeatureType(
        SURFACE_PIN_FEATURE, 'Rough surface', 'domain_condition', None,
        params=(Param('critical_velocity', 'float', None, label='Critical velocity', unit='m/s', min=0.0,
                      min_exclusive=True,
                      help='A free vortex (one quantum; n quanta: n times it) in a slower superflow stops, a held one in a '
                           'faster one comes free. Known: below 0.002 m/s on a reflowed silica resonator '
                           '(Sachkou et al., Science 366, 1480 (2019)); on rough gold a flow of 1.5 m/s still '
                           'left most vortices pinned (Ellis and Li, Phys. Rev. Lett. 71, 1577 (1993), as cited there).',
                      tip='Flow speed below which a vortex sticks to the surface. Smooth glass: under 2 mm/s. Rough metal: '
                          'metres per second.'),
                Param('mean_free_path', 'float', None, label='Mean free path', unit='m', min=0.0, min_exclusive=True,
                      optional=True,
                      help='A vortex in slow flow is held after a random way with this mean (seed: vortex_motion). Empty: at '
                           'once.',
                      tip='How far a vortex drifts on average before it sticks.\n\nEmpty: it sticks at once.')),
        summary='Vortices stick anywhere on the film while the flow past them is slow, like dry friction.',
        description='One threshold for the whole film instead of single sites (the rules of Sachkou et al., Science 366, 1480 '
                    '(2019), supplement S3). A vortex stops where it is and no pinning energy is counted. In an '
                    'oscillating flow it sticks and slips. Acts through a vortex_motion feature. One per film.',
        apply=_apply_surface_pinning, grids=_GRIDS),
    FeatureType(
        START_FEATURE, 'Vortices of an earlier run', 'domain_condition', None, result_kind='table',
        params=(_START_FROM, _START_TIME),
        summary='Begins with the vortices and hole currents that an earlier run left behind.',
        description='Takes the places, quanta and holders (pinning site, rough surface) of all vortices and the quanta '
                    'around the holes from the end (or a time) of a run with a vortex_motion feature, instead of drawn '
                    'ones. The same feature lays them onto a round or a 3D body, to detect them by its vibrations. '
                    f'Works in every study: with a {MOTION_FEATURE} the motion goes on, without one the waves of a '
                    f'resonance study feel what was left behind ({SPLITTING_FEATURE}, {VORTEX_TABLE_FEATURE}). The '
                    'mesh may differ, the drawing must not: holes are found by their middle and area, sites by their '
                    'place; a hole or a vortex that finds no place on this film is an error, a missing pinning site '
                    f'too once vortices move. Not together with {VORTEX_FEATURE}, {CLUSTER_FEATURE}, '
                    f'{CURRENT_FEATURE} or occupied sites. Time starts at 0 again. Not continued: waves, booked '
                    'energies, random numbers. '
                    'Vortices are numbered anew from 1; rows: source (vortex or current), number, earlier_number, x, '
                    'y, quantum_number, held (at that time of the earlier run). A film of another temperature or '
                    'thickness: a note says so. Further keys: taken_from (file and its '
                    'sha256), start_time [s], start_title, net_quanta, hole_quanta. The run keeps a copy, '
                    f'<feature>.start.json ({EXPORT_CLASH_NOTE}), and its own model.json names that copy: it repeats '
                    'the run also after the earlier folder has changed.',
        apply=_apply_start, result=_start_result, validate=_validate_start, grids=_GRIDS),
    FeatureType(
        MOTION_FEATURE, 'Motion of the vortices', 'domain_condition', None, result_kind='xy',
        params=(Param('friction', 'float', 0.0, label='Mutual friction', unit='1', min=0.0,
                      help='Coefficient alpha of x_dot = (1 - alpha_t) v - alpha s z x v (s: sense of the vortex, v: '
                           'superfluid velocity there) with the normal fluid at rest. 0: none. No value is built in: '
                           'in a film it depends on temperature and thickness. On an even film the time of a single '
                           'vortex from one distance from the middle to another goes exactly as 1 / alpha: on a round '
                           'one of radius R 2 pi m_4 / (alpha h) x (R^2 ln(r1 / r0) - (r1^2 - r0^2) / 2); so does that '
                           'in which a small orbit in a round trap shrinks. On an uneven film, and among several '
                           'vortices, only for alpha << 1, where the loss per turn is small.',
                      tip='Drag by the resting normal liquid. It lets vortices spiral to the edge or into each other. '
                          '0: they circle for ever.'),
                Param('friction_law', 'expression', None, label='Friction with temperature', optional=True,
                      variables=('T',),
                      help='An expression of the film temperature T [K] to which the friction is proportional: it is '
                           'friction x law(T) / law(T0) at each vortex, so friction stays the number at the setting '
                           'temperature T0. For runs in time whose film gets warmer (light_drive, heat_signal). Two '
                           'measured points (T1, a1), (T2, a2) as a power law: T**(log(a2/a1)/log(T2/T1)). No law is '
                           'built in, a film differs from bulk helium. transverse_friction, release_velocity and '
                           'pair_velocity stay as typed. Empty: so does friction.',
                      tip='How the friction grows in a warmer film, for example T**5. Only its shape counts.\n\nEmpty: '
                          'it stays the same.'),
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
                Param('capture', 'choice', AT_RADIUS, label='Capture by pinning sites', choices=(AT_RADIUS, NEVER),
                      choice_labels=((AT_RADIUS, 'Held at the capture radius'), (NEVER, 'Never held')),
                      help='at_radius: a vortex that comes within the capture radius of a pin_site sits still at its centre '
                           'until the flow tears it off; the energy it loses is counted as capture_loss (it stands for the '
                           'sound a trapped vortex sends out, which the model does not contain). never: it moves in the '
                           'force of the site and circles its centre, without friction for ever; the steps then follow every '
                           'turn: for wide sites and short times (occupied_quanta still starts held).',
                      tip='Whether a pinning site grips a vortex that comes close, or only pulls at it.'),
                Param('release_velocity', 'float', None, label='Release velocity', unit='m/s', min=0.0, min_exclusive=True,
                      optional=True,
                      help='When the superflow along the wall of a hole is faster than this (waves of a time-dependent run '
                           'included), a vortex of one quantum leaves the hole and its current falls by one. It appears '
                           'where the flow carries it away, not at the wall. The last quantum of a hole stays: its own '
                           'flow cannot carry it off. The next vortex waits until the first one no longer adds to the '
                           'flow along the wall. Empty: holes keep their quanta. No value is built in: a smooth wall '
                           'would release none below the speed of third sound, what a rough one does has to be measured.',
                      tip='Flow speed at which a hole starts to lose the flow around it, vortex by vortex.\n\nEmpty: never.'),
                Param('edge_nucleation', 'bool', False, label='New vortices at outer edges',
                      help='The same at the outer edges of the film: vortices enter there above release_velocity.',
                      tip='Also lets fast flow along the outer edge create vortices.'),
                Param('pair_velocity', 'float', None, label='Speed that makes pairs', unit='m/s', min=0.0,
                      min_exclusive=True, optional=True,
                      help='Where the superflow inside the film is faster than this against the wall at rest (steady '
                           'flow and, in a time-dependent run, waves), two vortices of quanta +1 and -1 appear, at the '
                           'fastest mesh point first. They sit across the flow, in the sense that slows it between '
                           'them, 1.5 h / (2 pi m_4 v) apart (48 nm at 0.5 m/s; at 1.0 times that, 32 nm, they would '
                           'neither part nor meet), or up to 5.6 times it where the flow at one of them is weaker. The '
                           'flow that counts leaves out what the nearest vortex adds: no vortex makes pairs by its own '
                           'flow. A pair keeps two of its widths away from edges and vortices; nearer to an edge '
                           'release_velocity and edge_nucleation act. Pairs come at one instant until no place is '
                           'left: far above pair_velocity in a wide region their number follows from this rule of '
                           'distances, a real film has a rate that nobody knows. A run in time looks at the end of '
                           'each of its steps: a shorter time_step shows whether it misses the peak of a wave. Empty: '
                           'no pairs. No value is built in: it has to be measured.',
                      tip='Flow speed at which two opposite vortices appear in the middle of the film.\n\nEmpty: '
                          'never.'),
                Param('most_pairs', 'int', 200, label='Most new pairs', min=1, max=100000,
                      help='The run stops with an error when pair_velocity would make more pairs than this: every '
                           'vortex makes the steps slower and shorter.',
                      tip='A safety stop: the run ends with a message when more pairs than this appear.'),
                Param('seed', 'int', 1, min=0, max=2 ** 31 - 1, label='Random seed',
                      help='Of the random ways of surface_pinning.mean_free_path; the same seed gives the same run.',
                      tip='Change it for another random run of the same kind.'),
                Param('duration', 'float', None, label='Duration', unit='s', min=0.0, min_exclusive=True, optional=True,
                      help='Studies other than time_dependent: the vortices are followed this long over the film at rest, '
                           'from their drawn places. The waves of the study are solved with them at these places; how '
                           'their splitting changes along the path is told with a vortex_splitting feature (series '
                           'splitting_<n>). A vortex halfway out on a disk of 20 um radius takes about 0.12 s for a '
                           'turn, one in a trap far less: every turn is followed.',
                      tip='How long to follow the vortices when the study itself has no time.'),
                Param('samples', 'int', 200, label='Recorded times', min=1, max=4000,
                      help='Equal steps of the duration.', tip='Number of recorded times.'),
                Param('areas', 'names', (), label='Areas to time', ref_kind='geometry',
                      help='Drawn objects with an area (circle, polygon, union, array, ...): the result key areas tells for '
                           'each of them and each vortex how long it was inside, how often it went in and out and when it '
                           'first was there. Read along the whole way, not at the recorded times. An object drawn for '
                           'this alone needs no feature or material; it changes only the mesh.',
                      tip='Drawn regions, for example a spot of light: how long does each vortex stay in them?\n\n'
                          'Empty: not asked.')),
        summary='Lets the vortices drift in the flow of the others and records their paths.',
        description='Point vortices without mass: each moves with the superfluid velocity at its place without its own '
                    'circular flow, along lines of constant film thickness (Kirchhoff-Routh), slowed by mutual friction. In a '
                    'time-dependent study they move with the film and also ride on its waves (their flow is '
                    'that on the film at rest; what the thickness of the moment changes in it is added, read over some '
                    'three to five elements around each vortex), and friction warms a film whose temperature the run '
                    'solves. Series against x = time [s]: vortices (their number), '
                    'kinetic_energy [J] (constant without friction until one is lost), angular_momentum [kg m^2/s], '
                    f'x_<k>, y_<k> [m] of the first {MAX_TRACKS} vortices (x_1, y_1, ...), hole_quanta_<k> around the '
                    f'hole k (as in the vortex_table) where it is not 0 all the time, {MAX_TRACKS} at most. Further '
                    'key lost: when and where each vanished. Key events, one entry per change in the order of time: '
                    'time, kind (capture, release: by a pin; hole_release, nucleation: a new one from a hole, an outer '
                    'edge; pair_nucleation: two new ones inside the film; pair: two that destroy each other; edge, '
                    'hole: lost there), vortex (its number), quantum_number, x, y [m] just before the change (new '
                    'ones: where they appear), for the second one of a pair partner, partner_quantum_number, '
                    'partner_x, partner_y, further site or hole. With pin_site or surface_pinning features, a '
                    'release_velocity or a pair_velocity also the series net_quanta (sum of the quantum numbers of the '
                    'vortices in the film, what a vortex_count tells), pinned (number held) and [J] pin_energy, '
                    'total_energy (flow and pins: constant without friction, waves and events), the energies booked so '
                    'far: friction_loss, capture_loss (to a pin), removal_loss (vortices that vanish), release_work '
                    '(energy of the flow of vortices that appear; the waves of a run in time do not lose it), '
                    'wave_work (done by the waves on free vortices); energy_balance, '
                    'total_energy + losses - works, stays constant up to '
                    'numerical errors. shaking_loss, what friction takes while waves shake held vortices, is only '
                    'reported: the waves are not damped by it. '
                    'With a duration, for a vortex that circles in a trap of the film (a minimum of its energy, '
                    'against its own sense, once around at least): orbit_frequency_<k> [Hz] and orbit_radius_<k> [m] '
                    '(rms distance from its middle) of the turn at each time, 0 while it is not held, and key held, '
                    'one entry per stay: vortex, start, end, at_the_end (still there when the run ended), x, y (middle '
                    'of the last turn), turns, orbit_frequency, first_radius, last_radius, settling_time, shape and, '
                    'with a trap_table, trap: its number there. These are the turns at the radius the orbit has then: '
                    'a wide orbit is slower than the small ones of the trap_table, which it nears as it shrinks. A note '
                    'asks for more samples where the turns are too quick to be drawn. A '
                    'single vortex, without pins, release_velocity and pair_velocity, is followed through its turns on '
                    'a smooth fit of its energy from 150 solves of the flow, a note tells their scatter. '
                    f'With a {SPLITTING_FEATURE} feature in a study of resonances: splitting_<n> [Hz], the '
                    'first_order_splitting of the pair resonance_at_rest = n with the vortices and currents as they '
                    'are at each time, for how the signal of a vortex moves. It holds for vortices slow against the '
                    'waves; a wave that rings longer than a turn takes sees the mean over the turn, with sidebands at '
                    'orbit_frequency. '
                    f'{LIGHT_SHIFT_TEXT}'
                    'With areas the key areas, one entry per area and vortex: area, vortex, time_inside [s], entries, '
                    'exits (one that vanishes inside does not leave), first_inside [s] (0: it began there; null: never '
                    'there), inside_at_the_end. A way that cuts a corner of the area by less than about 1/40 of its '
                    'narrow side may be missed. '
                    f'With a duration also the series {MESH_TEXT}'
                    'The outer edge is a wall: vortex_table says what a film that goes on around the rim changes. '
                    f'The file <feature>.vortices.json in the run folder ({EXPORT_CLASH_NOTE}) holds what is left at '
                    f'the end, and the recorded instants before: the feature {START_FEATURE} of another model, flat, '
                    'round or 3D, starts from it. '
                    'Not included: creep of held vortices by heat, pairs made by heat below pair_velocity, the sound a '
                    'moving vortex sends out.',
        apply=_apply_motion, result=_motion_result, validate=_validate_motion, grids=_GRIDS),
    FeatureType(
        PIN_TABLE_FEATURE, 'Pin table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Lists the pinning sites and the edges: how strongly they hold vortices and how hard the flow pulls.',
        description="Rows of place 'site': x, y, radius, depth U and U over k_B T, critical_velocity and orbit_frequency "
                    '(small circles around the centre) of the vortex held there, or of a single quantum; vortex: its number, '
                    'speed of the steady flow past it, load = speed / critical_velocity (released above 1), displacement '
                    'of its place of rest from the centre, barrier: energy left to lift it over the rim under that load. '
                    "Rows 'hole' and 'outer_edge': quanta around the line, largest speed of the steady flow along it and "
                    'where, and the barrier against one more vortex leaving a smooth wall at that speed, (h / m_4)^2 rho_s '
                    'd / (4 pi) x (ln(h / (2 pi m_4 a0 v)) - 1), d the thickness there. Barriers over k_B T tell whether '
                    'heat could lift a vortex out: only reported, the motion has no such creep. After a time-dependent study: at the end, '
                    'without the waves.',
        apply=_apply_table, result=_pin_table_result, grids=_GRIDS),
)
AXISYMMETRIC_FEATURES = (
    FeatureType(
        CURRENT_FEATURE, 'Persistent current', 'domain_condition', None, params=(_QUANTUM_NUMBER, _PART),
        summary='A flow around the axis that never stops, along the whole film.',
        description='Azimuthal velocity n h / (2 pi m_4 r) on one connected film part. It needs a reason to stay: a '
                    'pedestal or hole that the film surrounds; on a film that reaches the axis it is the flow of a vortex '
                    f'on the axis (both poles of a closed body). {_ON_A_SOLID}',
        apply=_apply_ring_current, validate=_validate_quantum_number, grids=_GRIDS),
    FeatureType(
        SPREAD_FEATURE, 'Vortices spread over a ring', 'domain_condition', None,
        params=(Param('net_quanta', 'int', 1, label='Circulation quanta', min=-1000000, max=1000000,
                      help='Of all vortices together, > 0 counter-clockwise seen from above: +1 per counter-clockwise, -1 per '
                           'clockwise one. 0: no vortex (a sweep may pass it).',
                      tip='Number of vortices turning counter-clockwise minus those turning clockwise.'),
                Param('inner_radius', 'float', 5e-6, label='Inner radius', unit='m', min=0.0, min_exclusive=True,
                      help='Distance of the vortices from the axis, or the inner limit of the ring that holds them.',
                      tip='How far from the axis the vortices sit.'),
                Param('outer_radius', 'float', None, label='Outer radius', unit='m', min=0.0, min_exclusive=True,
                      optional=True, help='The vortices are spread evenly over the area up to it. Empty: all at '
                                          'inner_radius.',
                      tip='Outer limit when they are spread over a ring.\n\nEmpty: all at the inner radius.'), _PART),
        summary='Vortices on the top face of a round object, averaged around the axis.',
        description='The mean flow around the axis of vortices on the top face. Film that ends at a post below: the '
                    'circulation at radius r is that of the vortices inside r, it goes on over the rim and the '
                    'underside to the post. Film that covers the axis below and ends at a post on top: none outside '
                    'the vortices, between them and the post the opposite of theirs. Ends at posts on both sides: as '
                    'with one below; a persistent_current adds the same flow around both. A body coated all round: the '
                    'net_quanta of all features must add up to 0. The rest of the flow of single vortices, which '
                    'varies around the axis, is '
                    'left out but for its pressure on the film at rest (that of single vortices evenly spaced, so '
                    'that the light shift is right): it does not shift a wave of one azimuthal order in first order, but it mixes orders and '
                    f'moves the vortices. The feature {VORTEX_FEATURE} places single ones, which vortex_motion moves. {_ON_A_SOLID}',
        apply=_apply_spread, validate=_validate_spread, grids=_GRIDS),
)
SOLVED_TEXT = ('counter_clockwise_resonance and clockwise_resonance: the numbers of the two waves in the study, as '
               'resonance_number of resonance_table and mechanical_mode of optomechanical_coupling; empty: that wave is '
               'not among the resonances asked for (with a solved_splitting it was found right behind them), or not found. '
               'resonance_at_rest counts the waves without flow, nearest target_frequency first like the study: a flow '
               'can change the order, so join tables by those two columns (resonance_table names resonance_at_rest too). '
               f'{CREST_TEXT}')
FEATURES = (
    FeatureType(
        SPLITTING_FEATURE, 'Splitting of the waves', 'monitor', None, result_kind='table',
        summary='How far vortices and currents pull apart the frequencies of two waves that run around in opposite senses, '
                'in total and by vortex.',
        description=f"In {', '.join(EIGEN_STUDIES)} studies. Rows per pair of waves with crests around the film: "
                    "source 'total', then every vortex and current alone. The parts of the single sources add up to the "
                    'splitting of the pair without all other waves; total also holds what other waves close by do to '
                    'it and, with the root of the squares, splitting_at_rest: where waves of other pairs change it by '
                    'more than 2 % a warning names them. '
                    'frequency_at_rest: without flow, and without the shift by film_temperature, evaporation and '
                    'linear_damping, which only the modes themselves and solved_splitting have; '
                    'first_order_splitting [Hz] from the waves at rest, > 0 where the counter-clockwise wave is faster '
                    '(with film_temperature the two differ as far as heat changes the wave, a note says so); '
                    'solved_splitting [Hz] from the solve with flow, the one to trust (the study looks for the partner '
                    'of its resonances also among the next few waves behind those asked for; a warning where '
                    'the first order is more than 10 % off); splitting_at_rest [Hz] of an '
                    'imperfectly round film or mesh, part of both totals. '
                    f'{SOLVED_TEXT}On an outline the partner wave comes from a second solve with the flow reversed and '
                    'has no number; on a vibrating solid the rows are the joint modes, with solid_share (energy of the '
                    'solid / total) of the mode without flow. Where the flow mixes waves of nearly one frequency (top '
                    'and underside of a disk) the rows are the mixed waves, and a warning names them. On a plane the '
                    'two waves of a pair are found by how a rigid turn couples them, also where many resonances crowd; '
                    'the first order takes all of them together; two waves that the shape of the film holds more than '
                    '2 % apart have no row, a warning names them. One vortex in the middle of a uniform disk: '
                    '(m h / (2 pi^2 m_4)) (rho_s / rho) int J_m^2 dr / r / int J_m^2 r dr. How many vortices a measured '
                    'splitting means: vortex_count (planar films). The field vortex_signal '
                    '[Hz] shows for the shown resonance the first-order splitting that one counter-clockwise quantum '
                    'would give at each place: put a trap where it is large to measure a vortex there, where it is '
                    'steep to see it move (of the pair alone, like the rows of single sources); '
                    'for joint modes with a solid under a planar film it counts the flow at the '
                    f'moving wall and the spin of the solid too. Along a path: series splitting_<n> of '
                    f'{MOTION_FEATURE}; how the solid then turns the direction of its swing: {SWING_FEATURE}. '
                    'Costs one more resonance solve (an outline: two).',
        apply=_apply_splitting, result=_splitting_result, validate=_validate_splitting, grids=_GRIDS),
    FeatureType(
        VORTEX_TABLE_FEATURE, 'Vortex table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Lists the vortices and persistent currents: place, strength and how fast each vortex drifts.',
        description="One row per vortex and per hole. source: vortex or current (around a hole), number of the vortex or "
                    'hole as in vortex_motion, x, y [m], quantum_number (> 0 counter-clockwise), '
                    'velocity_x, velocity_y [m/s] with which the flow of all others, the edges and the slope of the film carry '
                    'it, without friction and waves, edge_distance [m] to the nearest edge. The outer edge is a wall: on a '
                    'coated disk whose film goes on around the rim to a post (radius a) an edge carries a vortex far more '
                    'slowly, by (R^4 / a^2 - r^2) / (R^2 - r^2) at the distance r from the middle of a thin disk of radius '
                    'R: superfluid_film_3d solves that, a note says so (setting film_ends_at_edge). On an outline: x, y on '
                    'the drawing, one row per single vortex (velocity_x, velocity_y along the outline, empty on a sharp rim; '
                    'last columns angle [deg] and velocity_around the axis, > 0 counter-clockwise seen from above) and one per '
                    'feature of spread vortices (source vortices, x their mean radius). '
                    'After a time-dependent study: where they are at the end. '
                    'With pins a column state: pinned or free.',
        apply=_apply_table, result=_vortex_table_result, grids=_GRIDS),
    FeatureType(
        FLOW_TABLE_FEATURE, 'Flow table', 'monitor', None, params=(_CORE_RADIUS,), result_kind='table',
        summary='Energy, angular momentum and strength of the steady flow of all vortices and currents.',
        description='One row: kinetic_energy [J] outside cores of core_radius (hollow, no energy of their own; '
                    'spread_vortices: only the mean flow around the axis), angular_momentum [kg m^2/s], circulation along the outer edges in '
                    'm^2/s and in quanta (outline: at the largest radius), largest_speed [m/s] at the mesh points and '
                    'largest_speed_over_third_sound (a run warns above 0.5 and refuses 1; on bent walls a ratio above '
                    '0.5 counts the surface tension, which carries the film over short stretches). A half drawing: of the '
                    'drawn part.',
        apply=_apply_table, result=_flow_table_result, grids=_GRIDS),
)
NOT_ON_SURFACES = tuple(feature.name for feature in FEATURES)


def moves_vortices(physics_spec) -> bool:
    """There is a vortex_motion and something for it to move: a vortex, also on a pin, or a speed at which holes, edges
    or the film itself make some."""
    moving = enabled(physics_spec, MOTION_FEATURE)
    return bool(moving) and (bool(enabled(physics_spec, VORTEX_FEATURE, CLUSTER_FEATURE))
                             or any(_param(feature, 'occupied_quanta') for feature in enabled(physics_spec, PIN_FEATURE))
                             or bool(enabled(physics_spec, START_FEATURE))
                             or any(_param(moving[0], name) is not None for name in MAKING_SPEEDS))


def ring_flow_features(vctx, physics_spec) -> list:
    """Enabled currents and vortices of an axisymmetric film that leave a flow in it: not currents and spread vortices at one
    place whose quanta add up to 0."""
    placed = {feature.name: [(feature, 1)] for feature in enabled(physics_spec, PIN_FEATURE)
              if _param(feature, 'occupied_quanta')}
    for feature in enabled(physics_spec, VORTEX_FEATURE, CURRENT_FEATURE, SPREAD_FEATURE, START_FEATURE):
        if feature.type in (VORTEX_FEATURE, START_FEATURE):
            placed[feature.name] = [(feature, 1 if feature.type == VORTEX_FEATURE else
                                     _started_sources(feature, vctx.spec.source_folder))]
            continue
        declared = next(entry for entry in AXISYMMETRIC_FEATURES if entry.name == feature.type)
        values = vctx.values(declared.params, feature.params)
        if values is None:                     # reported there
            continue
        ring = feature.type == SPREAD_FEATURE
        place = (values['part'], *(_spread_radii(values) if ring else ()))
        placed.setdefault(place, []).append((feature, values['net_quanta' if ring else 'quantum_number']))
    return [feature for found in placed.values() if sum(quanta for _, quanta in found) for feature, _ in found]


def _started_sources(feature, folder) -> int:
    from .vortex_start import read_start
    try:
        start = read_start(cad_file_path(_param(feature, 'start_from'), folder), _param(feature, 'time'))
    except (ValueError, TypeError, AttributeError):                         # validation says so
        return UNREAD_START
    return len(start.quanta) + sum(bool(edge['quanta']) for edge in start.state['edges'])


def flow_sources(physics_spec, parameters, folder='') -> int:
    """Vortices and currents the enabled features make (0: a film at rest), for the estimates; folder: that of the
    model file (ModelSpec.source_folder), where an earlier run is looked for."""
    total = 0
    for feature in enabled(physics_spec, *FLOW_FEATURES):
        params = feature.params if isinstance(feature.params, dict) else {}
        if feature.type == CLUSTER_FEATURE:
            total += count_value(params.get('count'), parameters, 10)
        elif feature.type in (VORTEX_FEATURE, PIN_FEATURE, CURRENT_FEATURE):
            if feature.type == PIN_FEATURE and not params.get('occupied_quanta'):
                continue
            positions = params.get('positions')
            total += max(1, len(feature.selection or ()) + (len(positions) if isinstance(positions, (list, tuple)) else 0))
        elif feature.type == START_FEATURE:
            total += _started_sources(feature, folder)
        else:
            total += 1
    return total
