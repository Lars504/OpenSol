"""Self-tests of the solids in an accelerated or turning frame and of the superposition of modes (rotating_frame.py,
random_vibration.py, shock_spectrum.py, modal_superposition.py; definition / definition3d register them): closed forms
of the pure functions, a bar on a moving base (static, quasi-steady rotation, harmonic, stepped, random, shock) and the
two degenerate bending modes of a square cantilever (Coriolis coupling, close modes in a shock)."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import SubChecks, cpu_defaults
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'solid'
_TYPE_2D = 'solid_mechanics'        # = definition.SOLID_TYPE_NAME (selftests import no definition)
_TYPE_3D = 'solid_mechanics_3d'     # = definition3d.SOLID_3D_TYPE_NAME
_YOUNGS, _DENSITY = 200e9, 8000.0   # Pa (float32: 200e9 to 1e-8), kg/m^3; nu = 0: the bar speed is 5000 m/s
_SPEED = math.sqrt(_YOUNGS / _DENSITY)


def _spec(title, dimensions, size, features, cell, study, study_settings, settings=None, points=()):
    """One solid (P2, plane strain in 2D) of the whole window on a uniform mesh, cpu backend."""
    axes = 'xyz'[:dimensions]
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(**{f'size_{axis}': size[i] for i, axis in enumerate(axes)}),
        geometry=[GeometrySpec(name, 'point', dict(zip(axes, point))) for name, point in points],
        materials=[MaterialSpec('elastic', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0,
                                                       'rho': _DENSITY}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE_2D if dimensions == 2 else _TYPE_3D,
                             settings={'discretization': 'quadratic', **(settings or {})}, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell) if dimensions == 2 else
                MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=study, settings=study_settings))


def _entry(table, value, **where) -> float:
    """The `value` column of the row whose columns equal `where`."""
    columns = table['columns']
    for row in table['rows']:
        if all(row[columns.index(name)] == wanted for name, wanted in where.items()):
            return float(row[columns.index(value)])
    raise ValueError(f'no table row with {where}')


# ---- 1. solid_modal_response_functions (no model run) ----
_FUNCTION_TOLERANCE = 1e-6
_PULSE_TOLERANCE = 2e-5   # a half-sine of 512 chords: 5e-6


def _check_functions(results_by_name):
    """Undamped half-sine spectra at f D = 1 (primary sqrt(3), residual 4 / 3) and 1.5 (residual 0); int |h|^2 S df =
    S / (8 zeta omega^3); the covariances of two close modes against a fine sum; the CQC correlation; a mass on two
    equal springs in a frame turning at W: f0 +- W / (2 pi)."""
    from .random_vibration import band_integrals
    from .rotating_frame import rotating_frequencies
    from .shock_spectrum import cqc_correlation, half_sine_pulse, shock_spectrum
    checks = SubChecks()
    peaks = shock_spectrum(*half_sine_pulse(2.0, 1e-3), [1000.0, 1500.0], 0.0)
    checks.add_relative('half-sine primary, f D = 1', peaks['primary'][0], 2.0 * math.sqrt(3.0), _PULSE_TOLERANCE)
    checks.add_relative('half-sine residual, f D = 1', peaks['residual'][0], 8.0 / 3.0, _PULSE_TOLERANCE)
    checks.add_error('half-sine residual, f D = 1.5', peaks['residual'][1] / 2.0, _PULSE_TOLERANCE)

    omega, zeta = 2.0 * math.pi * 100.0, 0.01
    single = band_integrals([omega], zeta, np.array([1e-4, 1e5]), np.array([3.0, 3.0]))
    checks.add_relative('white noise on one mode', single.displacement[0, 0], 3.0 / (8.0 * zeta * omega ** 3),
                        _FUNCTION_TOLERANCE)

    omega, zeta = 2.0 * math.pi * np.array([100.0, 110.0]), 0.02
    table_f, table_s = np.array([10.0, 100.0, 1000.0]), np.array([1.0, 2.0, 0.5])
    pair = band_integrals(omega, zeta, table_f, table_s)
    f = np.linspace(10.0, 1000.0, 400001)
    w = 2.0 * math.pi * f
    weight = np.exp(np.interp(np.log(f), np.log(table_f), np.log(table_s))) * (f[1] - f[0])
    weight[[0, -1]] *= 0.5
    h = 1.0 / (omega[:, None] ** 2 - w ** 2 + 2j * zeta * omega[:, None] * w)
    for name, found, factor in (('displacement', pair.displacement, 1.0), ('velocity', pair.velocity, w ** 2)):
        expected = np.real((h * weight * factor) @ h.conj().T)
        checks.add_error(f'two modes, {name}', np.abs(found - expected).max() / np.abs(expected).max(),
                         _FUNCTION_TOLERANCE)

    correlation = cqc_correlation(omega, zeta)
    checks.add_error('CQC of one mode with itself', np.abs(np.diag(correlation) - 1.0).max(), 1e-12)
    checks.add_error('CQC symmetry', abs(correlation[0, 1] - correlation[1, 0]), 1e-12)

    natural, rate = 2.0 * math.pi * 50.0, 30.0
    frequencies, unstable = rotating_frequencies([natural, natural], np.array([[0.0, -2.0 * rate], [2.0 * rate, 0.0]]),
                                                 rate ** 2 * np.eye(2))
    expected = 50.0 + np.array([-1.0, 1.0]) * rate / (2.0 * math.pi)
    checks.add_error('turning mass on springs', np.abs(frequencies / expected - 1.0).max(), 1e-9)
    checks.add('turning mass is stable', not unstable)
    return checks.result()


# ---- the bar: L = 10 mm along y, two cells wide, rollers on all faces but y_hi: u_y(y) only, exact 1D rod ----
_BAR = (1e-3, 10e-3)
_BAR_LENGTH = _BAR[1]
_BAR_MASS = _DENSITY * _BAR[0] * _BAR[1]        # kg per m of depth
_BAR_TIP = (0.5 * _BAR[0], _BAR[1])
_BAR_F1 = _SPEED / (4.0 * _BAR_LENGTH)          # 125 kHz


def _bar_spec(title, features, study, study_settings, settings=None, points=()):
    holds = [FeatureSpec('base', 'roller', ['y_lo']), FeatureSpec('sides', 'roller', ['x_lo', 'x_hi'])]
    return _spec(title, 2, _BAR, holds + features, 0.5 * _BAR[0], study, study_settings, settings, points)


# ---- 2. solid_moving_frame_bar ----
# 'weight': u(L) = -rho a L^2 / (2 E) (quadratic: exact in P2), total force -m a, reaction of the base +m a.
# 'spin': centrifugal force rho W^2 y: u(L) = rho W^2 L^3 / (3 E), force m W^2 L / 2, softening ratio 17/42 rho W^2 L^2
# / E; with it the Euler force of a small alpha about z (sideways only at the axis): forces (alpha m L / 2, 0).
# 'shaken': absolute over base acceleration at the tip = 1 / cos(k L). 'stepped' (newmark): a constant acceleration
# from t = 0 on, given as a function of t, bends the tip to twice its static value at 2 L / c.
_ACCELERATION = 1e5
_SPIN, _SPIN_UP = 1e4, 1e5
_SHAKEN = (0.5, 0.9)      # x f1
_STATIC_TOLERANCE = 1e-5  # exact in P2; float32 outputs, iterative solve
_CUBIC_TOLERANCE = 1e-3   # cubic field on 20 P2 elements
_SHAKEN_TOLERANCE = 2e-4
_STEPPED_TOLERANCE = 1e-2


def _moving_specs():
    tip = [('tip', _BAR_TIP)]
    probe = FeatureSpec('u_tip', 'solid_probe', ['tip'], {'component': 'u_y'})
    transit = _BAR_LENGTH / _SPEED

    def accelerated(a_y):
        return FeatureSpec('ground', 'acceleration_load', [], {'a_x': 0.0, 'a_y': a_y})
    return {
        'weight': _bar_spec('bar under its weight', [accelerated(_ACCELERATION), probe], STATIONARY_STUDY, {},
                            points=tip),
        'spin': _bar_spec('spinning bar', [
            FeatureSpec('spin', 'centrifugal_load', [], {'omega_z': _SPIN, 'center_x': _BAR_TIP[0]}),
            FeatureSpec('spin_up', 'acceleration_load', [], {'a_x': 0.0, 'a_y': 0.0, 'alpha_z': _SPIN_UP,
                                                            'center_x': _BAR_TIP[0]}), probe],
                          STATIONARY_STUDY, {}, points=tip),
        'shaken': _bar_spec('bar on a shaking base', [
            accelerated(_ACCELERATION), FeatureSpec('at_tip', 'frequency_probe', ['tip'])],
                            FREQUENCY_RESPONSE_STUDY, {'frequencies': [share * _BAR_F1 for share in _SHAKEN]},
                            points=tip),
        'stepped': _bar_spec('bar on a base that starts suddenly', [
            accelerated(f'{_ACCELERATION!r}*min(1, t/1e-12)'), probe], TIME_DEPENDENT_STUDY,
                             {'duration': 2.2 * transit}, {'time_integration': 'newmark', 'time_step': transit / 50.0},
                             points=tip)}


def _check_moving(results_by_name):
    checks = SubChecks()
    static = -_DENSITY * _ACCELERATION * _BAR_LENGTH ** 2 / (2.0 * _YOUNGS)

    def series(run):
        return np.asarray(results_by_name[run].result(_PHYSICS, 'u_tip')['values'], dtype=np.float64)

    weight = results_by_name['weight']
    checks.add_relative('weight: tip', series('weight')[-1], static, _STATIC_TOLERANCE)
    table = weight.result(_PHYSICS, 'ground')
    checks.add_relative('weight: mass', table['mass'], _BAR_MASS, _STATIC_TOLERANCE)
    checks.add_relative('weight: force', table['F_y'], -_BAR_MASS * _ACCELERATION, _STATIC_TOLERANCE)
    checks.add_relative('weight: reaction', weight.result(_PHYSICS, 'base')['F_y'], _BAR_MASS * _ACCELERATION,
                        _STATIC_TOLERANCE)

    slenderness = _DENSITY * (_SPIN * _BAR_LENGTH) ** 2 / _YOUNGS
    spin = results_by_name['spin'].result(_PHYSICS, 'spin')
    checks.add_relative('spin: tip', series('spin')[-1], slenderness * _BAR_LENGTH / 3.0, _CUBIC_TOLERANCE)
    checks.add_relative('spin: force', spin['F_y'], _BAR_MASS * _SPIN ** 2 * 0.5 * _BAR_LENGTH, _STATIC_TOLERANCE)
    checks.add_relative('spin: softening', spin['softening_ratio'], 17.0 / 42.0 * slenderness, 10.0 * _CUBIC_TOLERANCE)
    turned = results_by_name['spin'].result(_PHYSICS, 'spin_up')
    sideways = _BAR_MASS * _SPIN_UP * 0.5 * _BAR_LENGTH
    checks.add_relative('spin-up: force', turned['F_x'], sideways, _STATIC_TOLERANCE)
    checks.add_error('spin-up: no force along y', abs(float(turned['F_y'])) / sideways, _STATIC_TOLERANCE)

    shaken = results_by_name['shaken'].result(_PHYSICS, 'ground')
    for share, row in zip(_SHAKEN, shaken['rows']):
        checks.add_relative(f'transmissibility at {share} f1', row[shaken['columns'].index('transmissibility')],
                            1.0 / math.cos(0.5 * math.pi * share), _SHAKEN_TOLERANCE)
        checks.add_error(f'phase at {share} f1', abs(float(row[shaken['columns'].index('phase')])), _SHAKEN_TOLERANCE)

    checks.add_relative('step: largest tip displacement', series('stepped').min(), 2.0 * static, _STEPPED_TOLERANCE)
    return checks.result()


# ---- 3. solid_modal_response_bar ----
# Modes n = 1 .. 3 of the rod: phi_n = sin(b_n y), b_n = (2 n - 1) pi / (2 L), omega_n = c b_n, Gamma_n = 4 / ((2 n -
# 1) pi) along y, mass shares 8 / ((2 n - 1) pi)^2 (sum 0.933). Reference: the same three modes in closed form, their
# transfer functions summed over a fine frequency grid. The stress at the base is E du/dy (nu = 0: also the von Mises
# stress). Runs: 'base' (random base motion, half-sine shock, SRSS), 'force' (a random traction on the free end; the
# mode table of the same shock).
_ZETA = 0.05
_BAND = (1e3, 1e6)
_BASE_DENSITY = 4.0          # (m/s^2)^2 / Hz
_LOAD_DENSITY = 1e-6         # 1 / Hz
_TRACTION = 1e6
_DURATION = 10.0
_SHOCK = (1000.0, 1.0 / _BAR_F1)       # m/s^2, s
_FREQUENCY_TOLERANCE = 1e-3
_RESPONSE_TOLERANCE = 3e-3
_STRESS_TOLERANCE = 1e-2     # node stress at the end of a P2 element: (b h)^2 / 12 of a mode, weighted


def _modal_specs():
    direction = {'direction_x': 0.0, 'direction_y': 2.0}   # normalised by the feature
    points = [list(_BAR_TIP)]
    shock = {'shock': 'half_sine', 'amplitude': _SHOCK[0], 'pulse_duration': _SHOCK[1], 'acceleration_unit': 'm_s2',
             'damping_ratio': _ZETA, 'combination': 'srss', 'points': points, **direction}
    study = {'n_resonances': 3}

    def random(density, **values):
        return FeatureSpec('noise', 'random_vibration', [], {
            'density_table': [[frequency, density] for frequency in _BAND], 'damping_ratio': _ZETA,
            'duration': _DURATION, 'points': points, **values})
    return {
        'base': _bar_spec('random and shock response of a bar', [
            FeatureSpec('table', 'resonance_table'), random(_BASE_DENSITY, density_unit='m_s2', **direction),
            FeatureSpec('drop', 'shock_response', [], shock)], EIGENFREQUENCY_STUDY, study),
        'force': _bar_spec('bar under a random traction', [
            FeatureSpec('push', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': _TRACTION}),
            random(_LOAD_DENSITY, excitation='loads'),
            FeatureSpec('drop', 'shock_response', [], {**shock, 'report': 'modes'})], EIGENFREQUENCY_STUDY, study)}


def _rod_modes():
    """(omega, wave numbers, tip values, participation factors) of the first three modes."""
    odd = np.array([1.0, 3.0, 5.0])
    wave = odd * math.pi / (2.0 * _BAR_LENGTH)
    return _SPEED * wave, wave, np.array([1.0, -1.0, 1.0]), 4.0 / (odd * math.pi)


def _summed(transfer, density, weight) -> float:
    return math.sqrt(density * float(np.sum(np.abs(transfer) ** 2 * weight)))


def _check_modal(results_by_name):
    from .shock_spectrum import half_sine_pulse, shock_spectrum
    checks = SubChecks()
    omega, wave, tip, participation = _rod_modes()
    f = np.linspace(*_BAND, 200001)
    w = 2.0 * math.pi * f
    weight = np.full(f.size, f[1] - f[0])
    weight[[0, -1]] *= 0.5
    h = 1.0 / (omega[:, None] ** 2 - w ** 2 + 2j * _ZETA * omega[:, None] * w)
    base, force = results_by_name['base'], results_by_name['force']

    frequencies = [row[1] for row in base.result(_PHYSICS, 'table')['rows']]
    for number, (found, expected) in enumerate(zip(frequencies, omega / (2.0 * math.pi)), start=1):
        checks.add_relative(f'frequency {number}', found, expected, _FREQUENCY_TOLERANCE)

    noise = base.result(_PHYSICS, 'noise')
    carried = tip * participation
    displacement = -carried @ h
    rms = _summed(displacement, _BASE_DENSITY, weight)
    rate = _summed(w * displacement, _BASE_DENSITY, weight) / rms / (2.0 * math.pi)
    transmitted = 1.0 - carried.sum() + carried @ ((omega[:, None] ** 2 + 2j * _ZETA * omega[:, None] * w) * h)
    at_tip = {'location': 'point 1', 'quantity': 'u_y'}
    checks.add_relative('random: tip rms', _entry(noise, 'rms', **at_tip), rms, _RESPONSE_TOLERANCE)
    checks.add_relative('random: tip rate', _entry(noise, 'zero_crossing_rate', **at_tip), rate, _RESPONSE_TOLERANCE)
    level = math.sqrt(2.0 * math.log(rate * _DURATION))
    checks.add_relative('random: tip peak', _entry(noise, 'expected_peak', **at_tip), rms * (level + 0.5772157 / level),
                        _RESPONSE_TOLERANCE)
    checks.add_relative('random: tip acceleration',
                        _entry(noise, 'rms', location='point 1', quantity='absolute_acceleration_y'),
                        _summed(transmitted, _BASE_DENSITY, weight), _RESPONSE_TOLERANCE)
    stress = _summed(_YOUNGS * (-(wave * participation) @ h), _BASE_DENSITY, weight)
    checks.add_relative('random: base stress', noise['max_rms_von_mises'], stress, _STRESS_TOLERANCE)
    checks.add_relative('random: input', noise['input_rms'], math.sqrt(_BASE_DENSITY * (_BAND[1] - _BAND[0])), 1e-9)
    share = 8.0 / math.pi ** 2 * (1.0 + 1.0 / 9.0 + 1.0 / 25.0)
    checks.add_relative('random: mass fraction', noise['mass_fraction'], share, _RESPONSE_TOLERANCE)
    shown = np.asarray(base.field(f'{_PHYSICS}.random_u_abs').values, dtype=np.float64)
    checks.add_relative('random: largest value of the field', np.nanmax(shown), rms, _STRESS_TOLERANCE)

    pushed = 2.0 * _TRACTION * tip / (_DENSITY * _BAR_LENGTH)
    checks.add_relative('random traction: tip rms', _entry(force.result(_PHYSICS, 'noise'), 'rms', **at_tip),
                        _summed((tip * pushed) @ h, _LOAD_DENSITY, weight), _RESPONSE_TOLERANCE)

    spectral = shock_spectrum(*half_sine_pulse(*_SHOCK), omega / (2.0 * math.pi), _ZETA)['maximax']
    peaks = participation * spectral / omega ** 2
    drop = base.result(_PHYSICS, 'drop')
    checks.add_relative('shock: tip', _entry(drop, 'peak', **at_tip), math.sqrt(np.sum((tip * peaks) ** 2)),
                        _RESPONSE_TOLERANCE)
    checks.add_relative('shock: base stress', drop['max_von_mises'], _YOUNGS * math.sqrt(np.sum((wave * peaks) ** 2)),
                        _STRESS_TOLERANCE)
    modes = force.result(_PHYSICS, 'drop')
    for number, expected in enumerate(participation, start=1):   # the sign of a mode is arbitrary
        found = abs(_entry(modes, 'participation_factor', resonance_number=number))
        checks.add_relative(f'participation {number}', found, expected, _RESPONSE_TOLERANCE)
        checks.add_relative(f'mass share {number}', _entry(modes, 'mass_share', resonance_number=number),
                            0.5 * expected ** 2, 2.0 * _RESPONSE_TOLERANCE)
    checks.add_relative('total mass', modes['total_mass'], _BAR_MASS, 1e-6)
    return checks.result()


# ---- 4. solid_fem3d_gyroscope_beam: square cantilever a x a x 5 a along z, fixed at z_lo, nu = 0 ----
# Its first two modes bend in two perpendicular directions at one frequency. phi = (w(z) e, -(x . e) w'(z)) for a
# slender beam: the Coriolis coupling about z is the share of the sideways motion in the modal mass, angular gain
# +-1 / (1 + r) with r = a^2 / 12 int w'^2 / int w^2; none about x and y. Turning at W with that gain k:
# omega^2 -+ 2 W k omega - (omega0^2 - k W^2) = 0, so the frequencies differ by 2 k W / (2 pi).
# Shock along x with a flat spectrum A: both degenerate modes answer together, |u_x| = Gamma w(L) A / omega0^2,
# Gamma w(L) = 1.566, and nothing along y: true only with the cross terms of the CQC rule, whatever the directions the
# eigensolver picked.
_SIDE, _BEAM_LENGTH = 1e-3, 5e-3
_BETA_L, _SIGMA = 1.8751041, 0.7340955
_FLAT = 1000.0            # m/s^2
_GAIN_TOLERANCE = 5e-3    # shear changes the rotary part r = 0.0155 by some 10 %
_ISOTROPY = 1e-2          # the mesh is not symmetric under a quarter turn
_SHOCK_TOLERANCE = 3e-2   # slender-beam mode shape at L / a = 5
_CROSS_TOLERANCE = 5e-2   # u_y / u_x: about the frequency split over 2 zeta omega
_BEAM_RATE = 0.1 * _BETA_L ** 2 * _SPEED * _SIDE / (math.sqrt(12.0) * _BEAM_LENGTH ** 2)   # rad/s, 0.1 omega0


def _beam_specs():
    features = [FeatureSpec('root', 'fixed', ['z_lo']),
                FeatureSpec('gyro', 'gyroscope_coupling', [], {'drive_mode': 1, 'sense_mode': 2, 'rate_z': _BEAM_RATE}),
                FeatureSpec('drop', 'shock_response', [], {
                    'shock': 'spectrum', 'spectrum_table': [[1.0, _FLAT], [1e7, _FLAT]], 'acceleration_unit': 'm_s2',
                    'damping_ratio': 0.1, 'combination': 'cqc', 'direction_x': 1.0, 'direction_y': 0.0,
                    'direction_z': 0.0, 'points': [[0.5 * _SIDE, 0.5 * _SIDE, _BEAM_LENGTH]]})]
    return {'run': _spec('square cantilever as a gyroscope', 3, (_SIDE, _SIDE, _BEAM_LENGTH), features, 0.5 * _SIDE,
                         EIGENFREQUENCY_STUDY, {'n_resonances': 2})}


def _beam_shape():
    """(rotary share r, Gamma w(L)) of the first bending mode of a slender cantilever."""
    s = np.linspace(0.0, 1.0, 20001) * _BETA_L
    shape = np.cosh(s) - np.cos(s) - _SIGMA * (np.sinh(s) - np.sin(s))
    slope = np.sinh(s) + np.sin(s) - _SIGMA * (np.cosh(s) - np.cos(s))
    square = np.mean(shape ** 2)
    rotary = (_SIDE * _BETA_L / _BEAM_LENGTH) ** 2 / 12.0 * np.mean(slope ** 2) / square
    return float(rotary), float(np.mean(shape) * shape[-1] / square)


def _check_beam(results_by_name):
    checks = SubChecks()
    results = results_by_name['run']
    rotary, tip = _beam_shape()
    gyro, drop = results.result(_PHYSICS, 'gyro'), results.result(_PHYSICS, 'drop')
    gain = abs(_entry(gyro, 'angular_gain', axis='z'))
    checks.add_relative('angular gain about z', gain, 1.0 / (1.0 + rotary), _GAIN_TOLERANCE)
    for axis in 'xy':
        checks.add_error(f'no gain about {axis}', abs(_entry(gyro, 'angular_gain', axis=axis)), _ISOTROPY)
    first, second = (float(value) for value in gyro['frequencies'][:2])
    checks.add_error('degenerate pair', second / first - 1.0, _ISOTROPY)
    low, high = (float(value) for value in gyro['rotating_frequencies'])
    checks.add_relative('splitting at a rate', high - low, 2.0 * gain * _BEAM_RATE / (2.0 * math.pi), _ISOTROPY)
    omega = math.pi * (first + second)
    middle = math.sqrt(omega ** 2 - gain * _BEAM_RATE ** 2 + (gain * _BEAM_RATE) ** 2) / (2.0 * math.pi)
    checks.add_relative('mean frequency at a rate', 0.5 * (low + high), middle, 1e-3)

    sideways = _entry(drop, 'peak', location='point 1', quantity='u_x')
    checks.add_relative('shock along x', sideways, tip * _FLAT / omega ** 2, _SHOCK_TOLERANCE)
    checks.add_error('nothing along y', _entry(drop, 'peak', location='point 1', quantity='u_y') / sideways,
                     _CROSS_TOLERANCE)
    checks.add('missing mass is reported', bool(drop['warnings']), value=drop['mass_fraction'])
    return checks.result()


_FUNCTIONS_CASE = SelfTestCase(
    'solid_modal_response_functions', 'Random vibration, shock and rotation: closed forms',
    'Pure functions, no model run: response spectrum of an undamped half-sine (sqrt(3) and 4 / 3 of the amplitude at '
    'f D = 1, no residual at 1.5; 2e-5: the pulse is made of 512 chords), white noise on one mode S / (8 zeta '
    'omega^3), covariances of two close modes with a sloped density against a sum over 400001 frequencies (1e-6), '
    'the CQC correlation, and a mass on two equal springs in a turning frame f0 +- W / (2 pi). Tolerances reasoned.',
    specs=dict, check=_check_functions)
FRAME_MODAL_CASES_2D = (
    _FUNCTIONS_CASE,
    SelfTestCase(
        'solid_moving_frame_bar', 'Bar in an accelerated and in a spinning frame',
        'A bar held as a 1D rod (20 x 2 P2 cells): under a steady base acceleration u(L) = -rho a L^2 / (2 E) with the '
        'total force and the reaction m a (1e-5: exact elements); spinning, u(L) = rho W^2 L^3 / (3 E), its force and '
        'softening ratio (1e-3), and the Euler force of a spin-up; on a harmonic base the tip transmissibility '
        '1 / cos(k L) (2e-4); on a base that starts suddenly (newmark, an acceleration of t) twice the static '
        'displacement at 2 L / c (1 %). Tolerances reasoned, not calibrated.',
        specs=_moving_specs, check=_check_moving),
    SelfTestCase(
        'solid_modal_response_bar', 'Random and shock response of a bar from its modes',
        'The first three modes of the 1D rod: random base acceleration and a random end traction against the closed '
        'form modes summed over 200001 frequencies (tip displacement, mean frequency, expected peak, absolute '
        'acceleration 0.3 %; base stress 1 %: node stress of 20 P2 cells), half-sine shock with SRSS, participation '
        'factors 4 / ((2 n - 1) pi) and mass shares. Tolerances reasoned, not calibrated.',
        specs=_modal_specs, check=_check_modal))
FRAME_MODAL_CASES_3D = (
    SelfTestCase(
        'solid_fem3d_gyroscope_beam', 'Square cantilever: Coriolis coupling and close modes',
        'Square cantilever a x a x 5 a (2 x 2 x 10 P2 cells): the angular gain of its two equal bending modes about '
        'the beam axis is 1 / (1 + rotary share) = 0.985 (0.5 %), 0 about the others; frequencies at a tenth of '
        'the natural frequency split by 2 k W; a shock along x moves the tip by 1.566 A / omega^2 (3 %: slender-beam '
        'shape) and not along y, which only the CQC cross terms give. Tolerances reasoned, not calibrated.',
        specs=_beam_specs, check=_check_beam),)
