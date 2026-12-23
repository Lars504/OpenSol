"""Self-tests of the fatigue laws and features (fatigue_laws.py, fatigue.py; definition_nonlinear_solid registers them):
rainflow counting against the published example of ASTM E1049 and a second counting rule written independently here, the
inversion of every life law, and a cycled J2 bar and a loaded elastic plate of a few P1 elements in closed form."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import (SubChecks, cpu_defaults, float32_value, max_relative_error, no_runs,
                                       relative_error, scaled_worst_result)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

# ---- fatigue_cycle_counting ----
_ASTM_HISTORY = (-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0)
_ASTM_COUNTS = {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}   # range -> cycles
_HISTORIES, _SAMPLES = 40, 120   # small integers: equal neighbours, plateaus and equal ranges occur


def _add(totals, key, count):
    totals[key] = totals.get(key, 0.0) + count


def _three_point_count(values) -> dict:
    """{(range, mean): cycles} by the three-point rule of ASTM E1049 (a range that holds the start of the history counts
    as a half cycle and drops its first point)."""
    points, totals = [], {}
    values = list(values)
    reversals = [value for index, value in enumerate(values)
                 if index == 0 or value != values[index - 1]]
    reversals = [value for index, value in enumerate(reversals)
                 if index in (0, len(reversals) - 1)
                 or (value - reversals[index - 1]) * (reversals[index + 1] - value) < 0.0]
    for value in reversals:
        points.append(value)
        while len(points) >= 3:
            first, second, third = points[-3:]
            if abs(third - second) < abs(second - first):
                break
            key = (abs(second - first), 0.5 * (first + second))
            if len(points) == 3:
                _add(totals, key, 0.5)
                del points[0]
            else:
                _add(totals, key, 1.0)
                del points[-3:-1]
    for first, second in zip(points[:-1], points[1:]):
        _add(totals, (abs(second - first), 0.5 * (first + second)), 0.5)
    return totals


def _check_counting(_):
    from .fatigue_laws import RainflowCounter, rainflow_cycles
    checks = SubChecks()

    def totals_of(cycles) -> dict:
        totals = {}
        for amplitude, mean, count in zip(cycles.amplitude, cycles.mean, cycles.count):
            _add(totals, (2.0 * float(amplitude), float(mean)), float(count))
        return totals

    cycles = rainflow_cycles(_ASTM_HISTORY)
    ranges = {}
    for amplitude, count in zip(cycles.amplitude, cycles.count):
        _add(ranges, 2.0 * float(amplitude), float(count))
    checks.add('ASTM E1049 example', ranges == _ASTM_COUNTS, {str(key): value for key, value in ranges.items()})

    histories = np.random.default_rng(5).integers(-6, 7, size=(_HISTORIES, _SAMPLES)).astype(np.float64)
    histories[0] = np.linspace(1.0, 0.05, _SAMPLES) * (-1.0) ** np.arange(_SAMPLES)   # nothing closes: a deep stack
    histories[1] = 2.0                                                                # nothing moves
    reference = [_three_point_count(history) for history in histories]
    checks.add('single histories', all(totals_of(rainflow_cycles(history)) == expected
                                       for history, expected in zip(histories[1:], reference[1:])))

    class Collector(RainflowCounter):
        def __init__(self, n, depth):
            super().__init__(n, depth)
            self.totals = [{} for _ in range(n)]

        def closed(self, rows, amplitude, mean, count):
            for row, size, middle in zip(rows, amplitude, mean):
                _add(self.totals[row], (2.0 * float(size), float(middle)), count)

    counter = Collector(_HISTORIES, 4)
    for sample in histories.T:
        counter.push(sample)
    counter.residue()
    checks.add('histories counted together', counter.totals[1:] == reference[1:])
    fading = sorted(counter.totals[0].items()), sorted(reference[0].items())   # round-off: compared as numbers
    checks.add('unclosed history', len(fading[0]) == len(fading[1])
               and all(np.allclose((*key, count), (*other, number), rtol=0.0, atol=1e-12)
                       for (key, count), (other, number) in zip(*fading)))
    checks.add_raises('sample that is not finite', lambda: counter.push(np.full(_HISTORIES, math.nan)))
    return checks.result()


# ---- fatigue_life_laws: arbitrary constants of the usual size ----
_LIVES = np.array([1.0, 30.0, 1e3, 1e5, 1e8])
_STRESS_CURVE = (900e6, -0.09)
_STRAIN_CURVE = (900e6, -0.09, 0.4, -0.6, 200e9)
_ULTIMATE, _MEAN = 600e6, 120e6
_LAW_TOLERANCE = 1e-9   # round-off / the smallest exponent


def _check_laws(_):
    from .fatigue_laws import (INCH, PSI, CoffinManson, MorrowEnergy, RainflowDamage, StrainLife, StressLife,
                               darveaux_imperial, miner_sum, norris_landzberg)
    checks = SubChecks()

    def lives(name, value, expected=_LIVES):
        checks.add_error(name, max_relative_error(np.asarray(value) / expected, np.ones(np.size(value)), 1.0),
                         _LAW_TOLERANCE)

    strength, exponent = _STRESS_CURVE
    reversed_amplitude = strength * (2.0 * _LIVES) ** exponent
    amplitudes = {'none': reversed_amplitude, 'goodman': reversed_amplitude * (1.0 - _MEAN / _ULTIMATE),
                  'gerber': reversed_amplitude * (1.0 - (_MEAN / _ULTIMATE) ** 2),
                  'morrow': reversed_amplitude * (1.0 - _MEAN / strength),
                  # s_a^2 + s_m s_a = s_ar^2
                  'swt': np.sqrt(0.25 * _MEAN ** 2 + reversed_amplitude ** 2) - 0.5 * _MEAN}
    for rule, amplitude in amplitudes.items():
        lives(f'stress life {rule}', StressLife(*_STRESS_CURVE, rule, _ULTIMATE).cycles(amplitude, _MEAN))
    lives('stress life, compressive mean', StressLife(*_STRESS_CURVE, 'goodman', _ULTIMATE).cycles(
        reversed_amplitude, -_MEAN))
    limited = StressLife(*_STRESS_CURVE, 'goodman', _ULTIMATE, endurance_limit=1e8)
    checks.add('endurance limit and static failure',
               math.isinf(limited.cycles(0.99e8)) and math.isfinite(limited.cycles(1.01e8))
               and limited.cycles(1e6, 1.01 * _ULTIMATE) == 0.0)

    strength, b, ductility, c, modulus = _STRAIN_CURVE
    reversals = 2.0 * _LIVES
    elastic, plastic = reversals ** b / modulus, ductility * reversals ** c
    lives('strain life', StrainLife(*_STRAIN_CURVE).cycles(strength * elastic + plastic))
    lives('strain life, elastic part alone',
          StrainLife(strength, b, 0.0, c, modulus).cycles(strength * elastic))
    lives('strain life morrow',
          StrainLife(*_STRAIN_CURVE, 'morrow').cycles((strength - _MEAN) * elastic + plastic, _MEAN))
    largest = 3e8
    lives('strain life swt', StrainLife(*_STRAIN_CURVE, 'swt').cycles(
        (strength ** 2 / modulus * reversals ** (2.0 * b) + strength * ductility * reversals ** (b + c)) / largest,
        largest=largest))
    checks.add('swt without tension', math.isinf(StrainLife(*_STRAIN_CURVE, 'swt').cycles(1e-3, largest=-1e6)))

    lives('coffin-manson', CoffinManson(ductility, c).life(2.0 * plastic)['life'])
    lives('morrow energy', MorrowEnergy(5e7, -0.7).life(5e7 * _LIVES ** -0.7)['life'])
    constants, crack, work = (2e4, -1.5, 3e-7, 1.1), 0.5e-3, 25.0   # psi and inch, m, psi
    crack_life = darveaux_imperial(*constants, crack).life(work * PSI)
    initiation = constants[0] * work ** constants[1]
    growth = crack / INCH / (constants[2] * work ** constants[3])
    lives('darveaux in psi and inch', [crack_life['initiation_life'], crack_life['growth_life'], crack_life['life']],
          np.array([initiation, growth, initiation + growth]))
    checks.add_relative('miner sum', miner_sum([1.0, 0.5, 3.0], [10.0, 5.0, math.inf]), 0.2, 1e-15)
    checks.add_relative('norris-landzberg swing and frequency',
                        norris_landzberg(100.0, 50.0, 1.0, 8.0, 350.0, 350.0, 2.0, 1.0 / 3.0, 1000.0), 8.0, 1e-12)
    checks.add_relative('norris-landzberg peak temperature',
                        norris_landzberg(50.0, 50.0, 1.0, 1.0, 400.0, 320.0, 2.0, 0.3, 1600.0), math.e, 1e-12)

    damage = RainflowDamage(1, StressLife(*_STRESS_CURVE))
    for value in _ASTM_HISTORY[:-1]:
        damage.push(np.array([value * 1e8]))
    finished = damage.finished(np.array([_ASTM_HISTORY[-1] * 1e8]))
    law = StressLife(*_STRESS_CURVE)
    checks.add_relative('damage of the ASTM example', finished.damage[0],
                        miner_sum(list(_ASTM_COUNTS.values()), law.cycles(0.5e8 * np.array(list(_ASTM_COUNTS)))), 1e-12)
    checks.add_relative('its worst cycle', finished.peak_amplitude[0], 4.5e8, 1e-15)
    checks.add_raises('positive exponent', lambda: CoffinManson(0.3, 0.5))
    checks.add_raises('goodman without a strength', lambda: StressLife(*_STRESS_CURVE, 'goodman'))
    checks.add_raises('swt without the stress', lambda: StrainLife(*_STRAIN_CURVE, 'swt').cycles(1e-3))
    return checks.result()


# ---- solid_fatigue_bar ----
# 'cycle': axisymmetric P1 bar, purely kinematic hardening H, strain a triangle wave of amplitude e and period T = 4 s:
# 0, e (1 s), -e (3 s), e (5 s) ... to 9 s. The first quarter reaches eps_p = (E e - s_y) / (E + H) = D / 2 and every
# half cycle adds D = 2 (E e - s_y) / (E + H): a cycle from peak to peak accumulates 2 D and dissipates 2 D s_y (the
# work of the back stress cancels). Cycles counted from t = 0: the first one D / 2 + D + d, d = (E e - 2 s_y) / (E +
# H) the plastic part of -e -> 0, the second one 2 D: not settled. Peak stress S = s_y + H D / 2.
# Rainflow of the stress from the rest state: 0 -> S half a cycle, then two full cycles +-S. The probes start at t =
# 0.5 s (strain e / 2): e / 2 -> e half a cycle, then the same two.
# 'static': plate under uniaxial tension S_0, cycled between S_0 and R S_0.
_PHYSICS = 'structure'
_POINT = 'p'
_STEEL = (200e9, 0.3)
_YIELD, _HARDENING = 250e6, 2e9
_STRAIN, _PERIOD, _DURATION, _STEP = 5e-3, 4.0, 9.0, 0.5
_BAR = (1e-3, 2e-3)
_CELL = 0.5e-3
_COFFIN = {'fatigue_ductility_coefficient': 0.3, 'fatigue_ductility_exponent': -0.6}
_ENERGY = {'energy_coefficient': 5e7, 'energy_exponent': -0.7}
_CRACK = {'k1': 5e3, 'k2': -1.5, 'k3': 1e-7, 'k4': 1.1, 'reference_energy': 1e6, 'crack_length': 1e-3}
_CURVE = {'fatigue_strength_coefficient': 900e6, 'fatigue_strength_exponent': -0.1}
_TENSION, _RATIO, _GOODMAN = 1e8, -0.5, 500e6
# the changes per cycle are exact to the Newton tolerance; probes are float32; a stress error counts 1 / |b| = 10 times
_CHANGE_TOLERANCE, _LIFE_TOLERANCE = 1e-6, 2e-5


def _triangle_wave(amplitude) -> str:
    turns = ''.join(f' {sign} 2*max(t - {float(time)!r}, 0)' for sign, time in (('-', 1), ('+', 3), ('-', 5), ('+', 7)))
    return f'{amplitude!r}*(t{turns})'


def _model(title, type_name, size, settings, features, study) -> ModelSpec:
    youngs, poisson = _STEEL
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec(_POINT, 'point', {'x': 0.6 * size[0], 'y': 0.75 * size[1]})],
        materials=[MaterialSpec('solid', properties={'youngs_modulus': youngs, 'poisson_ratio': poisson},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, type_name, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study)


def _bar_specs():
    period = {'cycle_period': _PERIOD, 'cycle_start': 0.25 * _PERIOD}
    cycle = _model(
        'fatigue of a cycled J2 bar', 'nonlinear_solid', _BAR,
        {'geometry': 'axisymmetric', 'discretization': 'linear', 'tolerance': 1e-11, 'max_iterations': 30,
         'material_model': 'j2_plasticity', 'yield_stress': _YIELD, 'isotropic_hardening': 0.0,
         'kinematic_hardening': _HARDENING, 'time_step': _STEP},
        [FeatureSpec('base', 'roller', ['y_lo']),
         FeatureSpec('pull', 'displacement', ['y_hi'], {'u_x': None, 'u_y': _triangle_wave(_STRAIN * _BAR[1])}),
         FeatureSpec('strain_p', 'solid_probe', [_POINT], {'component': 'strain_yy'}),
         FeatureSpec('stress_p', 'solid_probe', [_POINT], {'component': 'stress_yy'}),
         FeatureSpec('strain_range', 'cycle_fatigue', ['all'], {**_COFFIN, **period, 'evaluation': 'local'}),
         FeatureSpec('unsettled', 'cycle_fatigue', ['all'], {**_COFFIN, 'cycle_period': _PERIOD}),
         FeatureSpec('energy', 'cycle_fatigue', ['all'], {'life_model': 'morrow_energy', **_ENERGY, **period}),
         FeatureSpec('crack', 'cycle_fatigue', ['all'], {'life_model': 'darveaux', **_CRACK, **period}),
         FeatureSpec('counted', 'stress_fatigue', ['all'], dict(_CURVE)),
         FeatureSpec('history', 'history_fatigue', [],
                     {'source': 'strain_p', 'law': 'strain_life', 'strain_mean_stress': 'swt',
                      'stress_source': 'stress_p', 'youngs_modulus': _STEEL[0], **_CURVE, **_COFFIN})],
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DURATION},
                  stored_fields=[f'{_PHYSICS}.fatigue_damage']))
    static = _model(
        'fatigue of a plate under a repeated load', 'solid_mechanics', (2.0 * _CELL, 2.0 * _CELL),
        {'discretization': 'linear'},
        [FeatureSpec('left', 'roller', ['x_lo']), FeatureSpec('bottom', 'roller', ['y_lo']),
         FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _TENSION, 't_y': 0.0}),
         FeatureSpec('repeated', 'stress_fatigue', ['all'],
                     {**_CURVE, 'stress_measure': 'signed_max_principal', 'mean_stress': 'goodman',
                      'ultimate_strength': _GOODMAN, 'load_ratio': _RATIO})],
        StudySpec(type=STATIONARY_STUDY))
    return {'cycle': cycle, 'static': static}


def _check_bar(results_by_name):
    from .fatigue_laws import StrainLife
    results = results_by_name['cycle']
    youngs = float32_value(_STEEL[0])
    increment = 2.0 * (youngs * _STRAIN - _YIELD) / (youngs + _HARDENING)
    peak = _YIELD + 0.5 * _HARDENING * increment
    strength, b = _CURVE.values()
    ductility, c = _COFFIN.values()
    errors, tolerances = {}, {}

    def compare(name, value, expected, tolerance=_LIFE_TOLERANCE):
        errors[name], tolerances[name] = relative_error(float(value), expected), tolerance

    def warned(name, table, expected):
        found = any('not stabilised' in text for text in table['warnings'])
        errors[f'{name} warning'] = float(found != expected)
        tolerances[f'{name} warning'] = 0.5

    tables = {name: results.result(_PHYSICS, name)
              for name in ('strain_range', 'unsettled', 'energy', 'crack', 'counted', 'history')}
    strain, work = 2.0 * increment, 2.0 * increment * _YIELD
    range_life = 0.5 * (0.5 * increment / ductility) ** (1.0 / c)
    for name, change in (('strain_range', strain), ('unsettled', strain), ('energy', work), ('crack', work)):
        compare(f'{name} change', tables[name]['change_per_cycle'], change, _CHANGE_TOLERANCE)
        warned(name, tables[name], name == 'unsettled')
    first = 1.5 * increment + (youngs * _STRAIN - 2.0 * _YIELD) / (youngs + _HARDENING)
    compare('first cycle', tables['unsettled']['previous_change'], first, _CHANGE_TOLERANCE)
    compare('averaged volume', tables['energy']['averaged_volume'], math.pi * _BAR[0] ** 2 * _BAR[1],
            _CHANGE_TOLERANCE)
    compare('range life', tables['strain_range']['life'], range_life)
    compare('energy life', tables['energy']['life'],
            (work / _ENERGY['energy_coefficient']) ** (1.0 / _ENERGY['energy_exponent']))
    ratio = work / _CRACK['reference_energy']
    initiation = _CRACK['k1'] * ratio ** _CRACK['k2']
    growth = _CRACK['crack_length'] / (_CRACK['k3'] * ratio ** _CRACK['k4'])
    compare('crack start', tables['crack']['initiation_life'], initiation)
    compare('crack life', tables['crack']['life'], initiation + growth)

    def stress_cycles(amplitude):
        return 0.5 * (amplitude / strength) ** (1.0 / b)

    damage = 2.0 / stress_cycles(peak) + 0.5 / stress_cycles(0.5 * peak)
    counted = tables['counted']
    compare('counted cycles', counted['cycles_counted'], 2.5, 1e-12)
    compare('counted amplitude', counted['stress_amplitude'], peak, _CHANGE_TOLERANCE)
    compare('counted damage', counted['damage'], damage)
    compare('time to failure', counted['time_to_failure'], _DURATION / damage)
    law = StrainLife(strength, b, ductility, c, _STEEL[0], 'swt')
    history = (2.0 / float(law.cycles(_STRAIN, largest=peak))
               + 0.5 / float(law.cycles(0.25 * _STRAIN, largest=peak)))
    compare('history cycles', tables['history']['cycles_counted'], 2.5, 1e-12)
    compare('history damage', tables['history']['damage'], history)
    field = np.asarray(results.field(f'{_PHYSICS}.fatigue_damage').values, dtype=np.float64)
    compare('damage field', np.nanmax(field), max(damage, 1.0 / range_life))

    repeated = results_by_name['static'].result(_PHYSICS, 'repeated')
    amplitude, mean = 0.5 * _TENSION * (1.0 - _RATIO), 0.5 * _TENSION * (1.0 + _RATIO)
    compare('static amplitude', repeated['stress_amplitude'], amplitude, 1e-5)
    compare('static mean', repeated['mean_stress'], mean, 1e-5)
    compare('static life', repeated['life'], stress_cycles(amplitude / (1.0 - mean / _GOODMAN)), 1e-4)
    return scaled_worst_result(errors, tolerances, rows={name: table['rows'] for name, table in tables.items()},
                               static=repeated['rows'])


FATIGUE_CASES = (
    SelfTestCase(
        name='fatigue_cycle_counting', label='Fatigue: rainflow counting against ASTM E1049 and a second rule',
        description=(f'The published example of ASTM E1049 and {_HISTORIES} histories of {_SAMPLES} samples (random '
                     'small integers with plateaus and equal ranges, a fading oscillation that closes no cycle, a '
                     'constant), each counted alone and all together sample by sample, against the three-point rule of '
                     'the standard written here. measured = number of failed sub-checks, tolerance 0.'),
        specs=no_runs, check=_check_counting),
    SelfTestCase(
        name='fatigue_life_laws', label='Fatigue: life laws give back the life their load was made from',
        description=('Loads computed from given lives (1 to 1e8 cycles) by the closed form of each law and mean-stress '
                     'rule are turned back into lives; Darveaux constants in psi and inch against the SI form; the '
                     'Miner sum, the acceleration factor, the damage of the ASTM E1049 example and the refusals of '
                     f'missing constants. Relative errors up to {_LAW_TOLERANCE:g} (round-off). measured = number of '
                     'failed sub-checks, tolerance 0.'),
        specs=no_runs, check=_check_laws),
    SelfTestCase(
        name='solid_fatigue_bar', label='Fatigue: life of a cycled J2 bar and of a plate under a repeated load',
        description=('An axisymmetric P1 bar with kinematic hardening through 2.25 triangular strain cycles of 0.5 %: '
                     'plastic strain and work per cycle, the lives of the three cycle laws, the warning for unsettled '
                     'cycles, rainflow damage of the stress at every point and of the recorded strain, the damage '
                     'field; and an elastic plate in uniaxial tension with load ratio -0.5 and the Goodman rule, all '
                     f'against closed forms within {_LIFE_TOLERANCE:g} (reasoned from the Newton tolerance and '
                     'float32 probes, not calibrated). measured = error in tolerance units, tolerance 1.'),
        specs=_bar_specs, check=_check_bar),
)
