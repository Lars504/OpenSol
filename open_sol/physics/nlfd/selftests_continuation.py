"""Self-tests of the NLFD-chi power sweep (cpu): a Kerr Fabry-Perot strip against the exact S-curve of its 3-point
lattice, followed by arclength (folds, middle branch) and swept up and down (hysteresis)."""
import math

import numpy as np

from ...model.schema import NONLINEAR_STUDY, SelfTestCase
from ...model.selftest_helpers import (PERIODIC_Y, probe_phasor, relative_error, tolerance_units_result,
                                       vertical_line)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests import _PHYSICS, _PUMP_WAVELENGTH, _STRIP_CELL, _STRIP_ROWS

# Strip along x: line source in cell 20, two quarter-wave slabs (11 cells of eps 12.25) around a Kerr gap of 64 vacuum
# cells (its linear resonance near 78 cells: the Kerr index pulls it onto resonance), probe 20 cells behind.
_SOURCE_CELL, _MIRROR_START, _MIRROR_CELLS, _GAP_CELLS = 20, 40, 11, 64
_GAP_START = _MIRROR_START + _MIRROR_CELLS
_GAP_STOP = _GAP_START + _GAP_CELLS
_MIRROR_STOP = _GAP_STOP + _MIRROR_CELLS
_THROUGH_CELL = _MIRROR_STOP + 20
_CELLS = _THROUGH_CELL + 20
_MIRROR_EPS = 12.25
_CHI3 = 1e-18                                         # [m^2/V^2], fictitious: only chi3 |E|^2 matters
_KERR = 0.75 * _CHI3                                  # delta eps = _KERR |E|^2 of the SPM term
_AMPLITUDE = math.sqrt(0.1 / _KERR)                   # drawn pump: power factor p = _KERR |a|^2 / 0.1
_LISTED = (0.5, 0.65, 0.8, 0.9, 1.0)                  # the folds lie at 0.633 and 0.941
_CURVE_TOLERANCE = 1e-3      # the CPML's reflection shifts the cavity (observed 7e-5)
_BRANCH_TOLERANCE = 2e-3     # field on one branch at a given power: steeper than the power at a given field
_SAME_ROOT_TOLERANCE = 1e-6  # two Newton roots (tolerance 1e-8) of one problem


def _exact_curve(through):
    """Power factors at which the strip transmits the field moduli `through` [V/m] behind the cavity: the lattice
    equation E_(i-1) = 2 E_i - E_(i+1) - (k h)^2 (eps_i + _KERR |E_i|^2) E_i run back from the outgoing wave to the
    vacuum in front, where E_i = a e^(-j K i) + b e^(j K i), sin(K / 2) = k h / 2 (single valued: power of field)."""
    spacing = 2.0 * math.pi / _PUMP_WAVELENGTH * _STRIP_CELL
    phase = 2.0 * math.asin(0.5 * spacing)
    current = np.asarray(through, dtype=np.complex128)
    behind = current * np.exp(-1j * phase)
    for cell in range(_MIRROR_STOP - 1, _MIRROR_START - 1, -1):
        in_gap = _GAP_START <= cell < _GAP_STOP
        eps = 1.0 + _KERR * np.abs(current) ** 2 if in_gap else _MIRROR_EPS
        current, behind = 2.0 * current - behind - spacing ** 2 * eps * current, current
    # current = E in the cell before the first slab, behind = in its first cell (both obey the vacuum relation outside)
    incident = (current - behind * np.exp(-1j * phase)) / (2j * math.sin(phase))
    return np.abs(incident) ** 2 / _AMPLITUDE ** 2


def _exact_folds():
    """((field, power) of the upper-power fold, (field, power) of the lower-power fold, fields, powers) of the scan."""
    fields = np.linspace(0.02, 0.45, 20001) / math.sqrt(_KERR)
    powers = _exact_curve(fields)
    slopes = np.diff(powers)
    turns = np.flatnonzero(slopes[1:] * slopes[:-1] < 0.0) + 1
    if turns.size != 2:
        raise ValueError(f'the reference S-curve has {turns.size} folds, expected 2')
    return [(float(fields[index]), float(powers[index])) for index in turns], fields, powers


def _strip(title, amplitude, sweep=None):
    size_y = _STRIP_ROWS * _STRIP_CELL

    def slab(name, start, stop):
        return GeometrySpec(name, 'rectangle', {'x0': start * _STRIP_CELL, 'y0': 0.0, 'x1': stop * _STRIP_CELL,
                                                'y1': size_y})
    features = [
        FeatureSpec('p', 'harmonic_channel', [], {'polarization': 'ez', 'definition': 'wavelength',
                                                  'wavelength': _PUMP_WAVELENGTH}),
        FeatureSpec('kerr', 'chi3_medium', ['gap'], {'tensor': 'isotropic', 'strength': 'chi3', 'chi3_real': _CHI3}),
        FeatureSpec('pump', 'line_source', ['source_line'], {'channel': 'p', 'amplitude': amplitude, 'phase': 0.0}),
        FeatureSpec('through', 'field_probe', ['behind'], {'channel': 'p', 'component': 'ez'})]
    if sweep is not None:
        features.append(FeatureSpec('sweep', 'power_sweep', [], sweep))
    spec = ModelSpec(
        title=f'Self-test: em_fdfd_nonlinear bistable Kerr cavity ({title})',
        domain=DomainSpec(size_x=_CELLS * _STRIP_CELL, size_y=size_y),
        geometry=[vertical_line('source_line', (_SOURCE_CELL + 0.5) * _STRIP_CELL, 0.0, size_y),
                  slab('front', _MIRROR_START, _GAP_START), slab('gap', _GAP_START, _GAP_STOP),
                  slab('back', _GAP_STOP, _MIRROR_STOP),
                  GeometrySpec('behind', 'point', {'x': (_THROUGH_CELL + 0.5) * _STRIP_CELL, 'y': 1.5 * _STRIP_CELL})],
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0}, selection=['all']),
                   MaterialSpec('mirror', properties={'eps_r': _MIRROR_EPS}, selection=['front', 'back'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear',
                             settings={**PERIODIC_Y, 'coupling_mode': 'pump_depleted', 'iteration_method': 'newton'},
                             features=features)],
        mesh=MeshSpec(mode='uniform', dx=_STRIP_CELL), study=StudySpec(type=NONLINEAR_STUDY))
    spec.solver_defaults.backend = 'cpu'
    return spec


def _arclength_specs():
    return {'curve': _strip('arclength', _AMPLITUDE, {'method': 'arclength', 'start': 0.2, 'stop': 1.5})}


def _check_arclength(results_by_name):
    folds, _, _ = _exact_folds()
    results = results_by_name['curve']
    result = results.result(_PHYSICS, 'sweep')
    power = np.asarray(result['x'], dtype=np.float64)
    through = np.asarray(result['series']['through_field_abs'], dtype=np.float64)
    behind = np.asarray(result['series']['behind_fold'], dtype=np.float64)
    fold_powers = np.asarray(result['fold_powers'], dtype=np.float64)
    (upper_field, upper_power), (lower_field, lower_power) = folds
    errors = {'curve': float(np.max(np.abs(power / _exact_curve(through) - 1.0))),
              'stop power': relative_error(power[-1], 1.5),
              'number of folds': abs(fold_powers.size - 2)}
    if fold_powers.size == 2:
        errors['upper fold'] = relative_error(fold_powers[0], upper_power)
        errors['lower fold'] = relative_error(fold_powers[1], lower_power)
    # points clear of a fold by the curve tolerance in the field: between the folds 1, outside 0
    middle = (through > 1.03 * upper_field) & (through < 0.97 * lower_field)
    outside = (through < 0.97 * upper_field) | (through > 1.03 * lower_field)
    errors['wrong behind_fold flags'] = float(np.sum(behind[middle] != 1.0) + np.sum(behind[outside] != 0.0))
    errors['missing middle branch'] = float(max(2 - int(middle.sum()), 0))
    tolerances = {name: _CURVE_TOLERANCE for name in ('curve', 'upper fold', 'lower fold')}
    tolerances.update({'stop power': 1e-12, 'number of folds': 0.5, 'wrong behind_fold flags': 0.5,
                       'missing middle branch': 0.5})
    record = results.summary().get('nonlinear_solve', {}).get(_PHYSICS, {})
    return tolerance_units_result(errors, tolerances, {
        'points': int(power.size), 'fold_powers': fold_powers.tolist(), 'exact_folds': [upper_power, lower_power],
        'channel_solves': record.get('channel_solves'), 'end': record.get('power_sweep', {}).get('end')})


def _hysteresis_specs():
    return {'sweep': _strip('up and down', _AMPLITUDE, {'method': 'listed', 'power_sweep': list(_LISTED),
                                                        'up_and_down': True}),
            'plain': _strip('plain solve', _AMPLITUDE * math.sqrt(_LISTED[0]))}


def _check_hysteresis(results_by_name):
    folds, fields, powers = _exact_folds()
    results = results_by_name['sweep']
    result = results.result(_PHYSICS, 'sweep')
    power = np.asarray(result['x'], dtype=np.float64)
    through = np.asarray(result['series']['through_field_abs'], dtype=np.float64)
    jumped = np.asarray(result['series']['jumped'], dtype=np.float64)
    low, high = fields <= folds[0][0], fields >= folds[1][0]   # the two branches a sweep can follow (power rises)
    turn = len(_LISTED) - 1
    # up: the lower branch until it ends below 1.0; down: the upper branch until it ends above 0.5
    on_high = [index >= turn and value > folds[1][1] for index, value in enumerate(power)]
    expected = np.array([np.interp(value, powers[branch], fields[branch])
                         for value, branch in zip(power, (high if flag else low for flag in on_high))])
    errors = {'branch fields': float(np.max(np.abs(through / expected - 1.0))),
              'powers': float(np.max(np.abs(power - np.array(_LISTED + _LISTED[-2::-1])))),
              'jumps': float(np.sum(jumped != np.isin(np.arange(power.size), (turn, power.size - 1))))}
    plain = abs(probe_phasor(results_by_name['plain'], _PHYSICS, 'through'))
    errors['first point vs plain solve'] = relative_error(through[0], plain)
    errors['last point vs plain solve'] = relative_error(through[-1], plain)
    tolerances = {'branch fields': _BRANCH_TOLERANCE, 'powers': 1e-12, 'jumps': 0.5,
                  'first point vs plain solve': _SAME_ROOT_TOLERANCE,
                  'last point vs plain solve': _SAME_ROOT_TOLERANCE}
    record = results.summary().get('nonlinear_solve', {}).get(_PHYSICS, {})
    return tolerance_units_result(errors, tolerances, {
        'power': power.tolist(), 'transmission': (through ** 2 / (_AMPLITUDE ** 2 * power)).tolist(),
        'fold_powers': [float(value) for value in result['fold_powers']],
        'channel_solves': record.get('channel_solves')})


CONTINUATION_SELFTESTS = (
    SelfTestCase(
        name='nlfd_power_sweep_arclength',
        label='Nonlinear FDFD: S-curve of a Kerr cavity by arclength',
        description='y-periodic strip (4 rows, CPML along x, 10 nm mesh, cpu backend): a vacuum gap with an isotropic '
                    'chi3 (fictitious 1e-18 m^2/V^2) between two quarter-wave slabs, E_z pump at 1.55 um, power_sweep '
                    'method arclength from power factor 0.2 to 1.5. Every point against the exact incident power of '
                    'the nonlinear 3-point lattice for the probed transmitted field (backward recursion, single '
                    f'valued), the two fold powers (0.941, 0.633), each within {_CURVE_TOLERANCE:g} relative (the CPML '
                    'reflection); the stop power is hit, points lie on the middle branch and behind_fold '
                    'is 1 exactly there. measured = error = the worst error / its tolerance, tolerance 1.',
        specs=_arclength_specs,
        check=_check_arclength),
    SelfTestCase(
        name='nlfd_power_sweep_hysteresis',
        label='Nonlinear FDFD: hysteresis of a Kerr cavity',
        description='The strip of nlfd_power_sweep_arclength with method listed, power factors 0.5 .. 1.0 up and back '
                    'down: the transmitted field on the lower branch while rising and the upper one while falling, '
                    f'against the exact lattice curve ({_BRANCH_TOLERANCE:g} relative), jumped set at '
                    '1.0 and at the last 0.5 only (Newton stalls beyond the fold, the curve is followed), and the '
                    'first and last point equal to a plain Newton solve at that power '
                    f'({_SAME_ROOT_TOLERANCE:g}). measured = error = the worst error / its tolerance, tolerance 1.',
        specs=_hysteresis_specs,
        check=_check_hysteresis),
)
