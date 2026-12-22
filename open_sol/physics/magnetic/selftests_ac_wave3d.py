"""Self-tests of magnetic_fields_ac_3d with displacement_region 'everywhere' (the displacement current in insulators
too: the wave equation of the closed window): a short-circuited parallel-plate line near and beyond its quarter-wave
resonance, of one lossless dielectric and with a lossy layer (energies and loss against the 1D line), and the same line
fed by one solid conductor between the plates (terminal impedance, complex power) or two, one element apart (complex
power). Registered by definition_ac3d."""
import cmath
import math

from ...core.constants import C0, EPS0, MU0
from ...model.schema import GLOBAL_DERIVED_OPERATION, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import DerivedValueSpec, FeatureSpec, MaterialSpec
from .selftests_3d import _box
from .selftests_ac_fem3d import _MAGNETIC, _ac_spec, _derived, complex_result, result_impedance

# ---- magnetic_ac_3d_displacement_line ----
# Plates y_lo / y_hi (n x A = 0), open sides x_lo / x_hi (n x H = 0), short z_hi (n x A = 0): E_y(z), H_x(z) with
# dE/dz = j omega mu0 H, dH/dz = Y E, Y = sigma + j omega eps0 eps_r.
_LINE_CELL = 2.5e-4                    # m, Kuhn cubes
_LINE_SIZE = (5e-4, 5e-4, 8e-3)        # m: 2 x 2 x 32 cubes
_LINE_FIELD = 1e3                      # A/m, applied H_x on z_lo
_LINE_EPS = 100.0                      # eps_dc of the insulator
_WAVE_FREQUENCY = 1.5e9                # Hz: 2 pi / k = 20 mm in the insulator (k h = 0.079), quarter wave 5 mm
# run: (frequency [Hz], order, ((thickness [m], sigma_dc, eps_dc), ...) from z_lo to the short)
_LINE_RUNS = {
    # k l = 1.4, below the quarter-wave resonance pi / 2: tan(k l) = 5.8, both energies ~ 35 x the k l -> 0 magnetic one
    'near_resonance': (1.4 * C0 / (2.0 * math.pi * math.sqrt(_LINE_EPS) * _LINE_SIZE[2]), 'linear',
                       ((_LINE_SIZE[2], 0.0, _LINE_EPS),)),
    # a phase of about 3 along the line, a lossy dielectric (omega eps / sigma = 3.3) between two insulators
    'lossy_beyond': (_WAVE_FREQUENCY, 'quadratic',
                     ((2e-3, 0.0, _LINE_EPS), (4e-3, 5.0, 2.0 * _LINE_EPS), (2e-3, 0.0, _LINE_EPS)))}
# phase error (k h)^2 / 24 per radian (degree 1; factor 2 on these cubes assumed), x 2 k l tan(k l) = 16 on the
# energies: 1.3e-3 x 2; degree 2 fourth order
_LINE_TOLERANCES = {'near_resonance': 1e-2, 'lossy_beyond': 1e-3}
# the feed: a conductor filling the first 2 mm between the plates; its gap is the first element layer of the plate
# beside the plus terminal, the source of the line there: V = I (Z_conductor + Z_line) with the source at mid-gap, and
# across it the stray capacitance of the gap's local field (_GAP_CAPACITANCE)
_FEED_THICKNESS, _FEED_SIGMA, _FEED_CURRENT = 2e-3, 100.0, 1.0   # m, S/m (skin depth 1.3 mm), A
# / (eps x line width) on this mesh, static, the conductor's potential linear between its terminals: nodal potentials of
# linear elements on Kuhn cubes obey the 7-point difference star; two cells between the plates leave one row of free
# nodes, a_n = r^n / 2 at n cells from the conductor, r = 2 - sqrt(3). Sum of the squared differences over the grid's
# edges without the conductor's own face (the line's capacitance over half a cell):
# 1 / 2 + (1 - r)^2 / (4 (1 - r^2)) + r^2 / (2 (1 - r^2)) = (1 + sqrt(3)) / 4
_GAP_CAPACITANCE = (1.0 + math.sqrt(3.0)) / 4.0
# degree 1: (k h)^2 / 24 x 1.9 rad x 1 / cos^2(1.85) ~ 1e-3; the gap current's spreading in the conductor left out:
# (omega eps / sigma) x the gap's share of the current ~ 0.08 x 0.26 x its shape (< 1)
_FEED_TOLERANCE = 2e-2
_FEED_POWER_TOLERANCE = 1e-9   # V I* / 2 = loss + 2 j omega (W_m - W_e): one quadrature for operator and results
_PAIR = ('bar_1', 'bar_2')     # the two conductors of the run 'pair'
_VALUES = {'P': 'eddy_loss', 'W_m': 'energy', 'W_e': 'electric_energy'}


def _wave_spec(title, frequency, order, layers, features):
    """The line of the layers ((thickness, sigma, eps_dc), ...) from z_lo, displacement current everywhere."""
    geometry, materials, low = [], [], 0.0
    for index, (thickness, sigma, eps) in enumerate(layers):
        name = f'layer_{index}'
        high = round(low + thickness, 9)   # on the cell planes, the last one at the window side
        geometry.append(_box(name, (0.0, 0.0, low), (_LINE_SIZE[0], _LINE_SIZE[1], high)))
        properties = {'eps_dc': eps, **({'sigma_dc': sigma} if sigma else {})}
        materials.append(MaterialSpec(f'material_{index}', properties=properties, selection=[name]))
        low = high
    spec = _ac_spec(title, _LINE_SIZE, features, _LINE_CELL, materials=materials, geometry=geometry,
                    settings={'frequency': frequency, 'discretization': order, 'displacement_current': True,
                              'displacement_region': 'everywhere'})
    spec.derived_values = [DerivedValueSpec(name, f'{_MAGNETIC}_{scalar}', [], GLOBAL_DERIVED_OPERATION)
                           for name, scalar in _VALUES.items()]
    return spec


def _wave_runs():
    runs = {}
    for run, (frequency, order, layers) in _LINE_RUNS.items():
        runs[run] = _wave_spec(f'3D displacement current everywhere: short-circuited line ({run})', frequency, order,
                               layers, [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                                        FeatureSpec('applied', 'magnetic_field', ['z_lo'], {'H_x': _LINE_FIELD})])
    runs['feed'] = _wave_spec(
        '3D displacement current everywhere: line fed by a solid conductor', _WAVE_FREQUENCY, 'linear',
        ((_FEED_THICKNESS, _FEED_SIGMA, 1.0), (_LINE_SIZE[2] - _FEED_THICKNESS, 0.0, _LINE_EPS)),
        [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi', 'z_lo']),
         FeatureSpec('bar', 'solid_conductor', ['layer_0'], {'plus_face': 'y_lo', 'minus_face': 'y_hi',
                                                             'drive': 'current', 'current': _FEED_CURRENT})])
    drives = ({'drive': 'voltage', 'voltage': 100.0}, {'drive': 'current', 'current': _FEED_CURRENT, 'phase': 60.0})
    runs['pair'] = _wave_spec(   # the bars share the element layer between them: their mutual admittance
        '3D displacement current everywhere: line fed by two solid conductors', _WAVE_FREQUENCY, 'linear',
        ((1e-3, _FEED_SIGMA, 1.0), (_LINE_CELL, 0.0, _LINE_EPS), (1e-3, _FEED_SIGMA, 1.0),
         (_LINE_SIZE[2] - 2e-3 - _LINE_CELL, 0.0, _LINE_EPS)),
        [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi', 'z_lo'])]
        + [FeatureSpec(name, 'solid_conductor', [layer], {'plus_face': 'y_lo', 'minus_face': 'y_hi', **drive})
           for name, layer, drive in zip(_PAIR, ('layer_0', 'layer_2'), drives)])
    return runs


def _complex_power(result):
    """V I* / 2 [VA] of a conductor result."""
    return 0.5 * complex_result(result, 'voltage') * complex_result(result, 'current').conjugate()


def _field_power(results, frequency):
    """eddy_loss + 2 j omega (energy - electric_energy) of a run."""
    return _derived(results, 'P') + 4j * math.pi * frequency * (_derived(results, 'W_m') - _derived(results, 'W_e'))


def _line_constants(omega, sigma, eps):
    """(admittivity Y [S/m], gamma [1/m]) of a layer."""
    admittivity = sigma + 1j * omega * EPS0 * eps
    return admittivity, cmath.sqrt(1j * omega * MU0 * admittivity)


def _line_expected(frequency, layers, samples=200):
    """(loss [W], magnetic, electric energy [J]) of the line's 1D solution for H_x = _LINE_FIELD at z_lo: the fields
    marched from the short (E = 0) through the layers in closed form, their squares integrated by Simpson's rule."""
    omega = 2.0 * math.pi * frequency
    electric, magnetic = 0j, 1.0 + 0j
    loss = energy = stored = 0.0
    for thickness, sigma, eps in reversed(layers):
        admittivity, gamma = _line_constants(omega, sigma, eps)

        def fields(s, E=electric, H=magnetic, Y=admittivity, g=gamma):   # at the distance s before the layer's far end
            return (E * cmath.cosh(g * s) - H * g / Y * cmath.sinh(g * s),
                    H * cmath.cosh(g * s) - E * Y / g * cmath.sinh(g * s))

        squares = [0.0, 0.0]
        for index in range(samples + 1):
            weight = (1.0 if index in (0, samples) else 4.0 if index % 2 else 2.0) * thickness / (3.0 * samples)
            for which, value in enumerate(fields(thickness * index / samples)):
                squares[which] += weight * abs(value) ** 2
        loss += 0.5 * sigma * squares[0]
        stored += 0.25 * EPS0 * eps * squares[0]
        energy += 0.25 * MU0 * squares[1]
        electric, magnetic = fields(thickness)
    scale = (_LINE_FIELD / abs(magnetic)) ** 2 * _LINE_SIZE[0] * _LINE_SIZE[1]
    return scale * loss, scale * energy, scale * stored


def _feed_expected():
    """Z = V / I of the fed line (plate distance / width x): the conductor backed by the open face z_lo, seen through
    the insulator up to mid-gap, in series with the short-circuited rest of the line; the gap's capacitance across both.
    """
    omega = 2.0 * math.pi * _WAVE_FREQUENCY
    admittivity, gamma = _line_constants(omega, _FEED_SIGMA, 1.0)
    behind = gamma / admittivity / cmath.tanh(gamma * _FEED_THICKNESS)
    admittivity, gamma = _line_constants(omega, 0.0, _LINE_EPS)
    characteristic = gamma / admittivity
    step = cmath.tanh(gamma * 0.5 * _LINE_CELL)
    behind = characteristic * (behind + characteristic * step) / (characteristic + behind * step)
    ahead = characteristic * cmath.tanh(gamma * (_LINE_SIZE[2] - _FEED_THICKNESS - 0.5 * _LINE_CELL))
    line = (behind + ahead) * _LINE_SIZE[1] / _LINE_SIZE[0]
    return 1.0 / (1.0 / line + admittivity * _GAP_CAPACITANCE * _LINE_SIZE[0])


def _check_wave(results_by_name):
    checks = SubChecks()
    for run, (frequency, _, layers) in _LINE_RUNS.items():
        results, tolerance = results_by_name[run], _LINE_TOLERANCES[run]
        loss, magnetic, electric = _line_expected(frequency, layers)
        checks.add_relative(f'{run}_energy', _derived(results, 'W_m'), magnetic, tolerance)
        checks.add_relative(f'{run}_electric_energy', _derived(results, 'W_e'), electric, tolerance)
        if loss:
            checks.add_relative(f'{run}_eddy_loss', _derived(results, 'P'), loss, tolerance)
    results = results_by_name['feed']
    bar = results.result(_MAGNETIC, 'bar')
    measured, expected = result_impedance(bar), _feed_expected()
    checks.add_error('feed_impedance', abs(measured - expected) / abs(expected), _FEED_TOLERANCE,
                     measured=[measured.real, measured.imag], expected=[expected.real, expected.imag])
    pair = results_by_name['pair']
    powers = {'feed': (results, [_complex_power(bar)]),
              'pair': (pair, [_complex_power(pair.result(_MAGNETIC, name)) for name in _PAIR])}
    for run, (run_results, parts) in powers.items():
        checks.add_error(f'{run}_complex_power', abs(sum(parts) - _field_power(run_results, _WAVE_FREQUENCY))
                         / max(abs(part) for part in parts), _FEED_POWER_TOLERANCE)
    return checks.result(frequencies={run: entry[0] for run, entry in _LINE_RUNS.items()})


AC_WAVE_3D_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_displacement_line',
        label='Magnetic fields AC 3D: displacement current everywhere, a line at its resonance',
        description=(f"magnetic_fields_ac_3d with displacement_region 'everywhere' on a {_LINE_SIZE[0] * 1e3:g} x "
                     f'{_LINE_SIZE[1] * 1e3:g} x {_LINE_SIZE[2] * 1e3:g} mm parallel-plate line (plates y_lo / y_hi '
                     f'and a short z_hi: insulation; open sides x) of {_LINE_CELL * 1e3:g} mm Kuhn cubes. H_x = '
                     f'{_LINE_FIELD:g} A/m on z_lo: an insulator (eps_dc {_LINE_EPS:g}) at k l = 1.4, just below the '
                     'quarter-wave resonance (linear elements), and beyond it at '
                     f'{_WAVE_FREQUENCY:g} Hz with a lossy dielectric between two insulators (quadratic): energy, '
                     'electric_energy and eddy_loss against the 1D solution marched from the short, relative '
                     f"tolerances {_LINE_TOLERANCES['near_resonance']:g} and {_LINE_TOLERANCES['lossy_beyond']:g}. "
                     f'The insulator line fed by a solid conductor ({_FEED_SIGMA:g} S/m, the first '
                     f'{_FEED_THICKNESS * 1e3:g} mm, {_FEED_CURRENT:g} A): Z = conductor (gamma / sigma coth(gamma d)) '
                     '+ Z_c tanh(k l) of the rest of the line with the source at the middle of the one element wide '
                     "gap beside the terminal and the gap's stray capacitance across them "
                     f'({_FEED_TOLERANCE:g}), and V I* / 2 = eddy_loss + 2 j omega (energy - electric_energy) '
                     f'({_FEED_POWER_TOLERANCE:g}: one quadrature), also with two conductors one element apart, driven '
                     'by voltage and by current.'),
        specs=_wave_runs, check=_check_wave),
)
