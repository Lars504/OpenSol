"""Self-tests of the vibrations of beams and frames (definition_beam registers them): the natural frequencies of a
pinned member under an axial force, omega_n = omega_0n sqrt(1 + N / (n^2 N_cr)), from a pulled beam over a heated frame
member to a string, with the refusals past the buckling load and on an undamped resonance; and the frequency response of
damped members against the beam functions of a complex wave number."""
import cmath
import copy
import math

import numpy as np

from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_YOUNGS, _POISSON, _RHO, _ALPHA = (float32_value(value) for value in (200e9, 0.3, 7850.0, 1.2e-5))
_LENGTH, _CELLS = 1.0, 64                       # 1/64 m cells: exact in float32
_LOSS = float32_value(0.05)
_AREA, _INERTIA = 1e-3, 0.02 * 0.05 ** 3 / 12.0
_CRITICAL = math.pi ** 2 * _YOUNGS * _INERTIA / _LENGTH ** 2   # Euler load of the pinned member [N]


def _spec(title, domain, dx, physics, study, geometry=(), loss=None):
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                     'rho': _RHO, 'alpha': _ALPHA, **(
                                                         {} if loss is None else {'mechanical_loss_factor': loss})},
                                selection=['all'])],
        physics=[physics], meshes=[MeshSpec(mode='uniform', dx=dx)], solver_defaults=cpu_defaults(), study=study)


# ---- line_prestressed_modes: a pinned-roller member, Hermite elements (the mode shapes sin(n pi x / L) under any N;
# frequencies are high by the consistent-mass error (n pi h / L)^4 / 1440 x omega_0n^2 / omega_n^2: 3.5e-7 at n = 3).
# 'pulled' (beam): N = 3 N_cr. 'heated' (plane frame member between two pins): N = -E A alpha dT = -N_cr / 2. 'string'
# (beam): I = 1e-13 m^4, N = 1000 N, so omega_n ~ n pi sqrt(N / (rho A)) / L. In the check: a beam pushed by 1.2 N_cr
# is refused; so is the undamped response of 'pulled' (its pull now a constant load) and of 'heated' to an end moment at
# the first frequency found, which lies there only with the static axial force in the stiffness.
_N_MODES = 3
_MODE_TOLERANCE = 2e-6
_PULL = 3.0
_PUSH = -0.5
_STRING_AREA, _STRING_INERTIA, _STRING_FORCE = 1e-6, 1e-13, 1000.0


def _modal_study():
    return StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _N_MODES})


def _pinned_beam(title, force, area=_AREA, inertia=_INERTIA):
    return _spec(title, DomainSpec(size_x=_LENGTH, size_y=None), _LENGTH / _CELLS, PhysicsSpec(
        'beam', 'beam', settings={'area': area, 'second_moment': inertia, 'prestressed_modes': True}, features=[
            FeatureSpec('left', 'pinned', ['x_lo']), FeatureSpec('right', 'roller', ['x_hi']),
            FeatureSpec('pull', 'end_load', ['x_hi'], {'F_x': force, 'F_y': 0.0, 'M_z': 0.0}),
            FeatureSpec('modes', 'resonance_table')]), _modal_study())


def _prestressed_specs():
    dT = -_PUSH * _CRITICAL / (_YOUNGS * _AREA * _ALPHA)
    member = {'area': _AREA, 'second_moment_z': _INERTIA, 'n_elements': _CELLS}
    heated = _spec('frequencies of a heated frame member', DomainSpec(size_x=1.5, size_y=0.5), 0.25, PhysicsSpec(
        'frame', 'frame', settings={'prestressed_modes': True, 'rotary_inertia': False}, features=[
            FeatureSpec('member', 'member', ['line'], member), FeatureSpec('ends', 'pinned', ['a', 'b']),
            FeatureSpec('hot', 'thermal_load', [], {'temperature_change': dT}),
            FeatureSpec('modes', 'resonance_table')]), _modal_study(), [
        GeometrySpec('a', 'point', {'x': 0.25, 'y': 0.25}), GeometrySpec('b', 'point', {'x': 1.25, 'y': 0.25}),
        GeometrySpec('line', 'line', {'x0': 0.25, 'y0': 0.25, 'x1': 1.25, 'y1': 0.25})])
    return {'pulled': _pinned_beam('frequencies of a pulled beam', _PULL * _CRITICAL), 'heated': heated,
            'string': _pinned_beam('frequencies of a string', _STRING_FORCE, _STRING_AREA, _STRING_INERTIA)}


def _loaded_frequencies(force, area, inertia) -> list:
    """f_n [Hz] of the pinned Euler-Bernoulli member under the axial force."""
    frequencies = []
    for number in range(1, _N_MODES + 1):
        wave = number * math.pi / _LENGTH
        frequencies.append(math.sqrt((_YOUNGS * inertia * wave ** 4 + force * wave ** 2) / (_RHO * area))
                           / (2.0 * math.pi))
    return frequencies


def _refusal(spec) -> str:
    """The message of the eigen solve of a built model ('' when it goes through)."""
    from ...model.builder import build
    session = build(spec, log=lambda level, message: None)
    try:
        session.runner.physics['beam'].solve_eigenfrequencies(_N_MODES)
    except ValueError as exc:
        return str(exc)
    finally:
        session.close()
    return ''


def _resonance_refusal(solver, frequency) -> str:
    """The message of a response at `frequency` [Hz] ('' when it goes through), after one 1 % off that does."""
    solver.reset_frequency_response()
    solver.solve_frequency_response(1.01 * frequency)
    try:
        solver.solve_frequency_response(frequency)
    except ValueError as exc:
        return str(exc)
    return ''


def _check_prestressed(results_by_name):
    errors, details = {}, {}
    for run, physics, force, area, inertia in (
            ('pulled', 'beam', _PULL * _CRITICAL, _AREA, _INERTIA),
            ('heated', 'frame', _PUSH * _CRITICAL, _AREA, _INERTIA),
            ('string', 'beam', _STRING_FORCE, _STRING_AREA, _STRING_INERTIA)):
        rows = results_by_name[run].result(physics, 'modes')['rows']
        measured = sorted(row[1] for row in rows)
        for number, (value, expected) in enumerate(zip(measured, _loaded_frequencies(force, area, inertia)), start=1):
            errors[f'{run} f_{number}'] = abs(value / expected - 1.0)
            details[f'{run} f_{number}'] = (value, expected)
    message = _refusal(_pinned_beam('modes past the buckling load', -1.2 * _CRITICAL))
    errors['refused past buckling'] = 0.0 if 'exceed the buckling load (1 motion' in message else math.inf
    details['refused past buckling'] = message
    beam, frame = (results_by_name[run].session.physics[name] for run, name in (('pulled', 'beam'),
                                                                                ('heated', 'frame')))
    beam._end_loads = [(unit, value, True) for unit, value, _ in beam._end_loads]
    beam.add_end_load('turn', 'x_hi', 0.0, 0.0, 1.0)
    frame.add_nodal_load('turn', [('a', (0.25, 0.25))], (0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    for name, solver in (('beam', beam), ('frame', frame)):
        message = _resonance_refusal(solver, solver.eigen_solve.resonances[0].frequency)
        errors[f'{name} on resonance'] = 0.0 if 'an undamped resonance lies there' in message else math.inf
        details[f'{name} on resonance'] = message
    return scaled_worst_result(errors, {name: _MODE_TOLERANCE for name in errors}, values=details)


# ---- line_frequency_response: exp(+j omega t), E* = E (1 + j (eta + omega beta)), rho* = rho (1 - j alpha / omega).
# 'cantilever' (beam) and 'mast' (plane frame, drawn along y): transverse tip force F, k^4 = rho* A omega^2 / (E* I),
#   z = k L, D = 1 + cosh z cos z: tip F (cosh z sin z - sinh z cos z) / (E* I k^3 D), clamp force F (cosh z + cos z) / D
#   and moment F L (sinh z + sin z) / (z D), at frequencies from below the first to past the second resonance.
# 'heated' (plane frame member between pins, thermal N = -N_cr / 2 with prestressed_modes, a force at mid-span, eta
#   only): E* I w'''' - N w'' - rho A omega^2 w = F delta gives w(L/2) = F (tan(b L / 2) / b - tanh(a L / 2) / a) / (2
#   E* I (a^2 + b^2)), a^2, -b^2 the roots of E* I s^2 - N s - rho A omega^2; N stays real (it stores without loss).
# 'pushed beam', 'pushed frame': the same N from an end force ticked constant_load on a member free to slide.
# 'slow' (beam of two cells, uniform load at 1 mHz): the static cantilever over 1 + j eta between the nodes too (the
#   bubble), clamp moment and shown bending moment those of the load, without a loss part.
# 64 Hermite elements: relative error of omega_n^2 (n pi / 64)^4 / 720 ~ 1e-7 for n = 2, times 1 / eta at a resonance.
_ALPHA_R, _BETA_R = 8.0, 2e-6          # 1/s, s: Rayleigh damping of 'cantilever'
_FORCE, _LOAD = 100.0, 500.0           # N, N/m
_DAMPED_FREQUENCIES = [10.0, 40.8, 150.0, 256.0, 300.0]   # Hz: f_1 = 40.8, f_2 = 255.5
_HEATED_FREQUENCIES = [5.0, 81.0, 200.0]                    # Hz: f_1 = 80.9 under N
_SLOW = 1e-3
_RESPONSE_TOLERANCE = 5e-6


def _sweep(frequencies):
    return StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(frequencies)})


def _point(name, x, y=0.0):
    return GeometrySpec(name, 'point', {'x': x, 'y': y})


def _response_specs():
    line, section = DomainSpec(size_x=_LENGTH, size_y=None), {'area': _AREA, 'second_moment': _INERTIA}
    root, probe = FeatureSpec('root', 'fixed', ['x_lo']), FeatureSpec('probe', 'frequency_probe', ['tip'])
    cantilever = _spec('damped cantilever beam, harmonic tip force', line, _LENGTH / _CELLS, PhysicsSpec(
        'beam', 'beam', settings={**section, 'rayleigh_alpha': _ALPHA_R, 'rayleigh_beta': _BETA_R}, features=[
            root, probe, FeatureSpec('drive', 'end_load', ['x_hi'], {'F_x': 0.0, 'F_y': _FORCE, 'M_z': 0.0})]),
        _sweep(_DAMPED_FREQUENCIES), [_point('tip', _LENGTH)], _LOSS)
    slow = _spec('lossy cantilever beam, slow uniform load', line, 0.5 * _LENGTH, PhysicsSpec(
        'beam', 'beam', settings=section, features=[
            root, probe, FeatureSpec('push', 'distributed_load', ['all'], {'q_x': 0.0, 'q_y': _LOAD})]),
        _sweep([_SLOW]), [_point('tip', _LENGTH / 3.0)], _LOSS)
    member = {'area': _AREA, 'second_moment_z': _INERTIA}
    mast = _spec('damped mast, harmonic tip force (plane frame)', DomainSpec(size_x=0.5, size_y=1.5), 0.25, PhysicsSpec(
        'frame', 'frame', settings={'rotary_inertia': False}, features=[
            FeatureSpec('mast', 'member', ['line'], {**member, 'n_elements': _CELLS}), probe,
            FeatureSpec('root', 'fixed', ['base']), FeatureSpec('drive', 'nodal_load', ['tip'], {'F_x': _FORCE})]),
        _sweep(_DAMPED_FREQUENCIES), [_point('base', 0.25, 0.25), _point('tip', 0.25, 1.25), GeometrySpec(
            'line', 'line', {'x0': 0.25, 'y0': 0.25, 'x1': 0.25, 'y1': 1.25})], _LOSS)
    dT = -_PUSH * _CRITICAL / (_YOUNGS * _AREA * _ALPHA)
    heated = _spec('heated member, harmonic force at mid-span', DomainSpec(size_x=1.5, size_y=0.5), 0.25, PhysicsSpec(
        'frame', 'frame', settings={'rotary_inertia': False, 'prestressed_modes': True}, features=[
            FeatureSpec('member', 'member', ['line'], {**member, 'n_elements': _CELLS // 2}), probe,
            FeatureSpec('ends', 'pinned', ['a', 'b']), FeatureSpec('drive', 'nodal_load', ['tip'], {'F_y': _FORCE}),
            FeatureSpec('hot', 'thermal_load', [], {'temperature_change': dT})]),
        _sweep(_HEATED_FREQUENCIES), [_point('a', 0.25, 0.25), _point('b', 1.25, 0.25), _point('tip', 0.75, 0.25),
                                      GeometrySpec('line', 'line', {'x0': 0.25, 'y0': 0.25, 'x1': 1.25, 'y1': 0.25})],
        _LOSS)
    push = {'F_x': _PUSH * _CRITICAL, 'constant_load': True}
    pushed_beam = _spec('beam under a constant thrust, harmonic force at mid-span', line, 2.0 * _LENGTH / _CELLS,
                        PhysicsSpec('beam', 'beam', settings={**section, 'prestressed_modes': True}, features=[
                            FeatureSpec('left', 'pinned', ['x_lo']), FeatureSpec('right', 'roller', ['x_hi']), probe,
                            FeatureSpec('thrust', 'end_load', ['x_hi'], {**push, 'F_y': 0.0, 'M_z': 0.0}),
                            FeatureSpec('drive', 'point_load', ['tip'], {'F_x': 0.0, 'F_y': _FORCE, 'M_z': 0.0})]),
                        _sweep(_HEATED_FREQUENCIES), [_point('tip', 0.5 * _LENGTH)], _LOSS)
    pushed_frame = copy.deepcopy(heated)
    pushed_frame.physics[0].features[2:] = [
        FeatureSpec('left', 'pinned', ['a']), FeatureSpec('right', 'roller', ['b']),
        FeatureSpec('thrust', 'nodal_load', ['b'], push), FeatureSpec('drive', 'nodal_load', ['tip'], {'F_y': _FORCE})]
    return {'cantilever': cantilever, 'mast': mast, 'heated': heated, 'slow': slow, 'pushed beam': pushed_beam,
            'pushed frame': pushed_frame}


def _phasors(record, component) -> list:
    if record['kind'] == 'xy':
        return list(np.asarray(record['series'][f'{component}_re'])
                    + 1j * np.asarray(record['series'][f'{component}_im']))
    real, imaginary = (record['columns'].index(f'{component}_{part}') for part in ('re', 'im'))
    return [complex(row[real], row[imaginary]) for row in record['rows']]


def _cantilever_response(frequency, alpha, beta) -> tuple:
    """(tip deflection, clamp force, clamp moment) amplitudes of the tip force _FORCE."""
    omega = 2.0 * math.pi * frequency
    rigidity = _YOUNGS * _INERTIA * (1.0 + 1j * (_LOSS + omega * beta))
    k = (_RHO * _AREA * (omega * omega - 1j * omega * alpha) / rigidity) ** 0.25
    z = k * _LENGTH
    determinant = 1.0 + cmath.cosh(z) * cmath.cos(z)
    tip = _FORCE * (cmath.cosh(z) * cmath.sin(z) - cmath.sinh(z) * cmath.cos(z)) / (rigidity * k ** 3 * determinant)
    return (tip, _FORCE * (cmath.cosh(z) + cmath.cos(z)) / determinant,
            _FORCE * _LENGTH * (cmath.sinh(z) + cmath.sin(z)) / (z * determinant))


def _heated_response(frequency) -> complex:
    omega, axial = 2.0 * math.pi * frequency, _PUSH * _CRITICAL
    rigidity = _YOUNGS * _INERTIA * (1.0 + 1j * _LOSS)
    root = cmath.sqrt(axial * axial + 4.0 * rigidity * _RHO * _AREA * omega * omega)
    a, b = cmath.sqrt((axial + root) / (2.0 * rigidity)), cmath.sqrt((root - axial) / (2.0 * rigidity))
    half = 0.5 * _LENGTH
    return _FORCE * (cmath.tan(b * half) / b - cmath.tanh(a * half) / a) / (2.0 * rigidity * (a * a + b * b))


def _check_constant_alone(errors, details, run, spec):
    """The constant thrust without prestressed_modes: an error, as it would change nothing."""
    from ...model.validate import validate
    spec = copy.deepcopy(spec)
    spec.physics[0].settings['prestressed_modes'] = False
    messages = [issue.message for issue in validate(spec) if issue.level == 'error']
    name = f'{run} without prestressed_modes'
    errors[name] = 0.0 if len(messages) == 1 and "'thrust' changes nothing here" in messages[0] else math.inf
    details[name] = messages


def _check_response(results_by_name):
    errors, details = {}, {}

    def compare(name, measured, expected):
        errors[name] = abs(measured - expected) / abs(expected)
        details[name] = (str(complex(measured)), str(complex(expected)))

    # the deflection component, the sign of the clamp moment (mast: a push along +x turns it clockwise)
    for run, physics, along, rayleigh, turn in (('cantilever', 'beam', 'y', (_ALPHA_R, _BETA_R), -1.0),
                                                ('mast', 'frame', 'x', (0.0, 0.0), 1.0)):
        results = results_by_name[run]
        root = results.result(physics, 'root')
        rows = zip(_DAMPED_FREQUENCIES, _phasors(results.result(physics, 'probe'), f'u_{along}'),
                   _phasors(root, f'F_{along}'), _phasors(root, 'M_z'))
        for frequency, tip, force, moment in rows:
            expected = _cantilever_response(frequency, *rayleigh)
            compare(f'{run} tip {frequency:g} Hz', tip, expected[0])
            compare(f'{run} clamp force {frequency:g} Hz', force, -expected[1])
            compare(f'{run} clamp moment {frequency:g} Hz', moment, turn * expected[2])
    for run, physics in (('heated', 'frame'), ('pushed beam', 'beam'), ('pushed frame', 'frame')):
        record = results_by_name[run].result(physics, 'probe')
        for frequency, value in zip(_HEATED_FREQUENCIES, _phasors(record, 'u_y')):
            compare(f'{run} mid-span {frequency:g} Hz', value, _heated_response(frequency))
        if run != 'heated':
            _check_constant_alone(errors, details, run, results_by_name[run].spec)
    slow = results_by_name['slow']
    x = _LENGTH / 3.0
    static = _LOAD * x * x * (6.0 * _LENGTH ** 2 - 4.0 * _LENGTH * x + x * x) / (24.0 * _YOUNGS * _INERTIA)
    compare('slow u_y(L/3)', _phasors(slow.result('beam', 'probe'), 'u_y')[0], static / (1.0 + 1j * _LOSS))
    compare('slow clamp moment', _phasors(slow.result('beam', 'root'), 'M_z')[0], -0.5 * _LOAD * _LENGTH ** 2)
    shown = np.asarray(slow.field('beam.bending_moment').values, dtype=np.float64).reshape(-1)
    compare('slow shown M(L/4)', shown[0], 0.5 * _LOAD * (0.75 * _LENGTH) ** 2)
    shown = np.asarray(slow.field('beam.u_y_im').values, dtype=np.float64).reshape(-1)
    x = 0.25 * _LENGTH
    static = _LOAD * x * x * (6.0 * _LENGTH ** 2 - 4.0 * _LENGTH * x + x * x) / (24.0 * _YOUNGS * _INERTIA)
    compare('slow shown Im u_y(L/4)', shown[0], (static / (1.0 + 1j * _LOSS)).imag)
    return scaled_worst_result(errors, {name: _RESPONSE_TOLERANCE for name in errors}, values=details)


LINE_DYNAMICS_CASES = (
    SelfTestCase(
        name='line_frequency_response',
        label='Beam and frame: harmonic response of damped members',
        description=('frequency_response of a cantilever beam (structural loss and Rayleigh damping) and a frame mast '
                     'under a tip force against the beam functions of the complex wave number (tip amplitude, clamp '
                     'force and moment, on and off resonance), of a heated frame member under a mid-span force '
                     '(lossless geometric stiffness of the thermal force), the same from a constant thrust on a beam '
                     'and a frame (an error without prestressed_modes), and of a slow uniform load between the '
                     f'nodes, within {_RESPONSE_TOLERANCE:g}. measured = error in tolerance units, tolerance 1.'),
        specs=_response_specs, check=_check_response),
    SelfTestCase(
        name='line_prestressed_modes',
        label='Beam and frame: natural frequencies under an axial force',
        description=('prestressed_modes: the three lowest frequencies of a pinned beam pulled by 3 N_cr, a frame '
                     'member heated between pins (N = -N_cr / 2) and a string against omega_0n sqrt(1 + N / (n^2 '
                     f'N_cr)), within {_MODE_TOLERANCE:g}, the refusal at 1.2 N_cr of compression and that of an '
                     'undamped response on the first of these frequencies. measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_prestressed_specs, check=_check_prestressed),
)
