"""Self-tests of the vibrations of loaded beams and frames (definition_beam registers them): the natural frequencies of
a pinned member under an axial force, omega_n = omega_0n sqrt(1 + N / (n^2 N_cr)), from a pulled beam over a heated
frame member to a string, and the refusal past the buckling load."""
import math

from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_YOUNGS, _POISSON, _RHO, _ALPHA = (float32_value(value) for value in (200e9, 0.3, 7850.0, 1.2e-5))
_LENGTH, _CELLS = 1.0, 64                       # 1/64 m cells: exact in float32
_AREA, _INERTIA = 1e-3, 0.02 * 0.05 ** 3 / 12.0
_CRITICAL = math.pi ** 2 * _YOUNGS * _INERTIA / _LENGTH ** 2   # Euler load of the pinned member [N]


def _spec(title, domain, dx, physics, study, geometry=()):
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                     'rho': _RHO, 'alpha': _ALPHA}, selection=['all'])],
        physics=[physics], meshes=[MeshSpec(mode='uniform', dx=dx)], solver_defaults=cpu_defaults(), study=study)


# ---- line_prestressed_modes: a pinned-roller member, Hermite elements (the mode shapes sin(n pi x / L) under any N;
# frequencies are high by the consistent-mass error (n pi h / L)^4 / 1440 x omega_0n^2 / omega_n^2: 3.5e-7 at n = 3).
# 'pulled' (beam): N = 3 N_cr. 'heated' (plane frame member between two pins): N = -E A alpha dT = -N_cr / 2. 'string'
# (beam): I = 1e-13 m^4, N = 1000 N, so omega_n ~ n pi sqrt(N / (rho A)) / L. In the check: a beam pushed by 1.2 N_cr
# is refused.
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
    return scaled_worst_result(errors, {name: _MODE_TOLERANCE for name in errors}, values=details)


LINE_DYNAMICS_CASES = (
    SelfTestCase(
        name='line_prestressed_modes',
        label='Beam and frame: natural frequencies under an axial force',
        description=('prestressed_modes: the three lowest frequencies of a pinned beam pulled by 3 N_cr, a frame '
                     'member heated between pins (N = -N_cr / 2) and a string against omega_0n sqrt(1 + N / (n^2 N_cr)), '
                     f'within {_MODE_TOLERANCE:g}, and the refusal at 1.2 N_cr of compression. measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_prestressed_specs, check=_check_prestressed),
)
