"""The feature vortex_count of planar superfluid films: the number of vortices from measured splittings, and which waves
tell it best."""
# Runtime: vortex_count.VortexCount (the statistics: its header).
import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_common import (CREST_COLUMNS, EIGEN_STUDIES, FILM_TYPE_NAME, at_points, enabled, study_values,
                                wanted_resonances)
from .definition_vortices import (COUNT_FEATURE, _apply_splitting, _table, _validate_positions, _validate_splitting,
                                  flow_sources)

_EXTRA_MODES = 2               # = vortices.EXTRA_MODES
COLUMNS = (('resonance_at_rest', '1'), ('frequency_at_rest', 'Hz'), ('hole', '1'), ('signal', 'Hz'),
           ('signal_spread', 'Hz'), ('signal_min', 'Hz'), ('signal_max', 'Hz'), ('splitting_at_rest', 'Hz'),
           ('measured_splitting', 'Hz'), ('measured_error', 'Hz'), ('vortex_splitting', 'Hz'),
           ('vortex_splitting_error', 'Hz'), ('weight', '1/Hz'), ('number_alone', '1'), ('error_alone', '1'),
           ('mixing', '1'), *CREST_COLUMNS[:2])
FLAT_SCALARS = {
    'net_number': 'vortices one way less those the other way (with a vortex_count that has measured_splittings)',
    'net_number_error': 'standard error of net_number (with a vortex_count, without measured_splittings the one to '
                        'expect)'}
_SPLITTING_ROWS = (('resonance', '1'), ('splitting', 'Hz'), ('error', 'Hz'))


def _problems(values) -> list:
    """What is wrong with the typed values, as texts."""
    found, measured = [], values['measured_splittings'] or ()
    for name in ('measured_splittings', 'measured_at_rest'):
        rows = values[name] or ()
        if any(row[0] != round(row[0]) or row[0] < 1 for row in rows):
            found.append(f'{name}: resonance must be a whole number from 1 on, the resonance_at_rest of the wave')
        if len({row[0] for row in rows}) < len(rows):
            found.append(f'{name} names a wave twice: give one row per pair of waves, the mean of several')
        if any(row[2] < 0.0 for row in rows):
            found.append(f'{name}: an error is < 0; give the standard error of the splitting')
        if (name == 'measured_at_rest' or not values['signed']) and any(row[1] < 0.0 for row in rows):
            found.append(f'{name}: a splitting is < 0; type its size' +
                         (', or switch signed on if you know which of the two waves runs counter-clockwise'
                          if name == 'measured_splittings' else ''))
    stray = {row[0] for row in values['measured_at_rest'] or ()} - {row[0] for row in measured}
    if measured and stray:
        found.append(f"measured_at_rest names wave {', '.join(f'{own:g}' for own in sorted(stray))}, which has no row "
                     'in measured_splittings: remove that row or add the splitting with vortices')
    if any(own != round(own) or own < 1 for own in values['resonances'] or ()):
        found.append('resonances must be whole numbers from 1 on, the resonance_at_rest of the waves')
    holes = values['hole_quanta'] or ()
    if any(row != tuple(map(round, row)) or row[0] < 1 for row in holes):
        found.append('hole_quanta: number of the hole (from 1 on) and its quanta must be whole numbers')
    if len({row[0] for row in holes}) < len(holes):
        found.append('hole_quanta names a hole twice')
    if any(row[1] for row in holes) and measured and not values['signed']:
        found.append('hole_quanta can be taken off signed splittings only: without sign nobody knows whether vortices '
                     'and holes turn the same way. Switch signed on, or leave hole_quanta empty')
    if values['positions'] and values['place_density'] is not None:
        found.append('positions and place_density both say where the vortices may be: keep one of them')
    return found


def _apply_count(ctx, solver, feature_spec, values, selection):
    from .vortex_count import VortexCount
    problems = _problems(values)
    if values['positions'] and selection.entities:
        problems.append(_TWICE)
    if problems:
        raise ValueError(f"{COUNT_FEATURE} '{feature_spec.name}': {'; '.join(problems)}")
    record, name = _apply_splitting(ctx, solver, feature_spec, values, selection), feature_spec.name
    mask = solver._window_values(ctx.domain_mask(selection.entities)).astype(bool) if selection.entities else None

    def places(solver):
        """(field -> (places,) its values where vortices may be, (places,) how likely each is)."""
        flow = solver.vortices.flow
        space = flow.space
        if values['positions']:
            points = np.array(values['positions'], dtype=np.float64)
            elements, reference = flow.locate(points)
            if (elements < 0).any():
                x, y = points[np.argmin(elements)]
                raise ValueError(f"{solver.label}: position ({x:.6g}, {y:.6g}) m of {COUNT_FEATURE} '{name}' is not on "
                                 'the film')
            return lambda field: flow.interpolate(field, elements, reference), np.ones(len(points))
        own = np.ones(space.n_elements, dtype=bool) if mask is None else mask[space.element_entities]
        if not own.any():
            raise ValueError(f"{solver.label}: the objects of {COUNT_FEATURE} '{name}' carry no film: select objects "
                             'on the film, or none for all of it')
        density = np.ones(space.weights[own].shape)
        if values['place_density'] is not None:
            density = at_points(ctx, values['place_density'], space.points[own])
            if not (np.isfinite(density).all() and density.min() >= 0.0 and density.max() > 0.0):
                raise ValueError(f"{solver.label}: place_density of {COUNT_FEATURE} '{name}' must be finite and >= 0, "
                                 'and > 0 somewhere on the film')
        return (lambda field: space.values_at_quadrature(field)[own].ravel()), (density * space.weights[own]).ravel()

    def rows(name):
        return {int(number): tuple(rest) for number, *rest in values[name] or ()}
    solver.vortex_count = VortexCount(
        solver, name, record, places, measured=rows('measured_splittings'), at_rest=rows('measured_at_rest'),
        hole_quanta={int(hole): int(quanta) for hole, quanta in values['hole_quanta'] or ()},
        chosen=None if not values['resonances'] else [int(own) for own in values['resonances']],
        total=values['total_number'], signed=values['signed'], measurement_error=values['measurement_error'],
        signal_error=values['signal_error'])
    return solver.vortex_count


def _count_result(session, solver, count, feature_spec, options):
    if not count.solved:
        raise ResultNotSolved(f"{COUNT_FEATURE} '{feature_spec.name}': not solved yet (run one of the studies "
                              f"{', '.join(EIGEN_STUDIES)})")
    rows, extra = count.table()
    return _table(COLUMNS, rows, **extra)


_TWICE = 'positions and the selected objects both say where the vortices may be: keep one of them'


def _validate_count(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _validate_splitting(vctx, physics_spec, feature_spec, values) + _validate_positions(
        vctx, physics_spec, feature_spec, values)
    issues += [Issue('error', path, text) for text in _problems(values)]
    if values['positions'] and feature_spec.selection:
        issues.append(Issue('error', path, _TWICE))
    if vctx.study_type in EIGEN_STUDIES:
        most = wanted_resonances(study_values(vctx.spec, vctx.registry, vctx.parameters)) + _EXTRA_MODES
        largest = max([0, *(row[0] for row in values['measured_splittings'] or ()), *(values['resonances'] or ())])
        if largest > most:
            issues.append(Issue('error', path, f'wave {largest:g} is not among the {most} the study finds: raise its '
                                               'number of resonances'))
    if values['hole_quanta'] and not values['measured_splittings']:
        issues.append(Issue('info', path, 'hole_quanta is only taken off measured_splittings: not used without them'))
    if values['measured_splittings'] and flow_sources(physics_spec, vctx.parameters, vctx.spec.source_folder):
        issues.append(Issue('info', path, 'the vortices and currents of the model are not taken off the measured '
                                          'splittings: type hole_quanta if the film had known currents around holes '
                                          'when they were measured. Counting needs no vortex in the model: disable '
                                          'them, their dips in the film shift the number a little'))
    return issues


def validate(vctx, physics_spec, values) -> list:
    """One vortex_count per film: its scalars have no other name."""
    if physics_spec.type != FILM_TYPE_NAME:
        return []
    return [Issue('error', feature_path(physics_spec, feature),
                  f'a film has one {COUNT_FEATURE}: remove or disable the others')
            for feature in enabled(physics_spec, COUNT_FEATURE)[1:]]


FLAT_FEATURES = (
    FeatureType(
        COUNT_FEATURE, 'Number of vortices', 'monitor', 'domain', min_entities=0, result_kind='table',
        params=(
            Param('measured_splittings', 'table', None, label='Measured splittings', optional=True,
                  columns=_SPLITTING_ROWS,
                  help='One row per pair of waves: resonance = resonance_at_rest of the pair (this table or '
                       'vortex_splitting; compare frequency_at_rest and crests_around), distance of its two lines, '
                       'standard error of that. Empty: a plan, which waves to measure and how well they would count.',
                  tip='The distance between the two lines of each wave, and how well you know it.\n\nEmpty: the table '
                      'tells which waves count vortices best.'),
            Param('signed', 'bool', False, label='Splittings have a sign',
                  help='Off: sizes >= 0, as two lines give them; the result is the size of the net number. On: > 0 '
                       'where the counter-clockwise wave is the faster one; the net number then has a sign too.',
                  tip='Switch it on only if you know which of the two lines is the wave that runs counter-clockwise.'),
            Param('measured_at_rest', 'table', None, label='Splittings without vortices', optional=True,
                  columns=_SPLITTING_ROWS,
                  help='The same three numbers, measured on the film before there were vortices. A pair split by r at '
                       'rest and by v through vortices shows sqrt(r^2 + v^2); this is undone. Waves without a row here '
                       'take splitting_at_rest of the model.',
                  tip='An imperfect disk splits the waves even without vortices. Type what you measured '
                      'then.\n\nEmpty: as computed for the drawn shape.'),
            Param('total_number', 'float', None, label='Vortices of both senses', unit='1', min=1.0, optional=True,
                  help='All vortices, both senses added, or the most there can be. Their unknown places make the '
                       'splittings scatter with its root. Empty: the size of the net number (all of one sense), the '
                       'smallest error there can be. Without measured_splittings: the number to plan for, empty 1.',
                  tip='How many vortices there may be, counting both senses. The more there are, the less the '
                      'splittings tell the difference.\n\nEmpty: all turn the same way.'),
            Param('place_density', 'float', None, label='Where vortices are likely', unit='1', optional=True,
                  field_dependent=True,
                  help='Relative density of the places of vortices, an expression of x, y [m] and the parameters, >= '
                       '0; only its shape counts. Empty: even over the selected objects, or over the film.',
                  tip='A formula in x and y, large where vortices are likely. Empty: equally likely everywhere.'),
            Param('positions', 'table', None, label='Possible places', optional=True, columns=(('x', 'm'), ('y', 'm')),
                  help='Instead of a region: every vortex sits at one of these places, each alike, as in traps. One '
                       'place: known, no scatter.',
                  tip='If vortices sit in known places, such as traps, type them here.'),
            Param('resonances', 'float_list', None, label='Waves to use', optional=True,
                  help='resonance_at_rest of the pairs to take. Empty: all pairs found, or all measured ones.',
                  tip='Numbers of the waves to use. Empty: all.'),
            Param('measurement_error', 'float', 0.0, label='Error to plan for', unit='Hz', min=0.0,
                  help='Standard error of a splitting that has no row in measured_splittings.',
                  tip='How well you could measure a splitting. Only for waves without a measured one.'),
            Param('signal_error', 'float', 0.01, label='Error of the computed signals', unit='1', min=0.0, max=1.0,
                  help='Relative standard error of a computed splitting, each wave on its own: first order in the '
                       'flow, mesh, drawn shape. It keeps waves with the same signal from counting as independent.',
                  tip='How well the computed effect of a vortex is known. 0.01 means one percent.'),
            Param('hole_quanta', 'table', None, label='Known currents around holes', optional=True,
                  columns=(('hole', '1'), ('quanta', '1')),
                  help='Number of the hole as in the rows of this table, quanta around it (> 0 counter-clockwise). '
                       'Taken off measured_splittings, which must be signed.',
                  tip='Currents around holes split the waves too. Type those you know, so that only vortices in the '
                      'film are counted.')),
        summary='Counts vortices from measured splittings: type them, read the net number and its error. Without '
                'measurements it tells which waves count best.',
        description=f"In {', '.join(EIGEN_STUDIES)} studies of a planar film; needs no vortex in the model. Select the "
                    'objects where vortices may be (none: the whole film). One row per pair of waves: signal [Hz], '
                    'mean splitting by one counter-clockwise quantum over its possible places (field vortex_signal), '
                    'signal_spread its standard deviation, signal_min, signal_max; vortex_splitting [Hz] the measured '
                    'one without splitting_at_rest and hole_quanta; weight [1/Hz]: net number = sum weight x '
                    'vortex_splitting; number_alone and error_alone: by this wave only; mixing: share of other '
                    'waves nearby that the vortices mix into it. The signal is that of the pair alone; a warning says how far '
                    'it may be off where that is more than 5 % and signal_error, most for a weakly split pair beside a '
                    'strongly split one; crests_around. Then rows with hole: '
                    'signal of one quantum around it (no vortex in the film). Further keys, first in the notes: '
                    'net_number (vortices one way less those the other), net_number_error (standard error) and its '
                    'parts error_by_places, error_by_measurement, error_by_signals; error_at_known_places, if every '
                    'place were known (traps); total_number that was taken; whole_number and whole_number_chance '
                    '(normal errors, every whole number alike before); chi_squared, degrees_of_freedom, '
                    'chi_squared_chance: whether the splittings fit together; signal_covariance [Hz^2]. Scalar outputs '
                    'net_number, net_number_error for derived values and sweeps. The places are unknown but the same '
                    'for all waves, so further waves help only as far as they see other places: the weights know that. '
                    'On an even round disk many vortices split a pair with m crests by m x 9.97e-8 m^2/s / (2 pi^2 '
                    'R^2) each, whatever its frequency. WHAT IT DOES NOT KNOW: the sense, from unsigned splittings; '
                    'vortices that cancel, only their difference is seen; their total (total_number is yours); pairs '
                    'born together stay close, their parts cancel better than at independent places, so the error is '
                    'then too large; two quanta at one place. For an outline or a 3D film take the '
                    'first_order_splitting of vortex_splitting with one quantum at typical places. Costs as '
                    'vortex_splitting (one more resonance solve, shared if both are there).',
        apply=_apply_count, result=_count_result, validate=_validate_count, grids=(TRIANGLE_MESH,)),
)
