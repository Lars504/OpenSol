"""Self-test of prescribed support displacements of beams and frames (definition_beam registers it): support forces of a
clamped beam and a three-support beam, and the frequency and buckling factor of members strained by their supports."""
import math

from ...model.schema import EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

# 'clamped' (beam, right clamp moved by (a, d, r)): N = E A a / L; the right clamp gives F_y = 12 E I d / L^3 - 6 E I r
#   / L^2, M_z = -6 E I d / L^2 + 4 E I r / L, the left one -F_y and M_z = -6 E I d / L^2 + 2 E I r / L.
# 'three' (plane frame, a member on supports at 0, L / 2, L, the middle one moved by d): its force is 48 E I d / L^3.
# 'pulled' (pinned beam stretched by a, prestressed_modes): omega_1 = omega_01 sqrt(1 + E A a / (L N_cr)).
# 'pushed' (pinned plane frame member shortened by a, linear_buckling): load factor N_cr / (E A a / L).
# 32 Hermite elements: relative error (pi / 32)^4 / 1440 < 1e-7 of omega_1^2 and 720 for N_cr.
_YOUNGS, _RHO = float32_value(200e9), float32_value(7850.0)
_LENGTH, _AREA, _INERTIA, _CELLS = 1.0, 1e-3, 1e-7, 32
_RIGIDITY = _YOUNGS * _INERTIA
_CRITICAL = math.pi ** 2 * _RIGIDITY / _LENGTH ** 2
_AXIAL, _ACROSS, _TURN = 2e-4, -3e-3, 4e-3
_TOLERANCE = 2e-6


def _spec(title, domain, dx, physics, study, geometry=()):
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.3, 'rho': _RHO},
                                selection=['all'])],
        physics=[physics], meshes=[MeshSpec(mode='uniform', dx=dx)], solver_defaults=cpu_defaults(), study=study)


def _beam(title, features, study, settings=None):
    return _spec(title, DomainSpec(size_x=_LENGTH, size_y=None), _LENGTH / _CELLS, PhysicsSpec(
        'beam', 'beam', settings={'area': _AREA, 'second_moment': _INERTIA, **(settings or {})}, features=features),
        study)


def _member(title, features, study, n_elements):
    places = {'a': 0.25, 'b': 0.75, 'c': 1.25}
    return _spec(title, DomainSpec(size_x=1.5, size_y=0.5), 0.25, PhysicsSpec('frame', 'frame', features=[
        FeatureSpec('member', 'member', ['line'], {'area': _AREA, 'second_moment_z': _INERTIA,
                                                   'n_elements': n_elements}), *features]), study,
        [*(GeometrySpec(name, 'point', {'x': x, 'y': 0.25}) for name, x in places.items()),
         GeometrySpec('line', 'line', {'x0': 0.25, 'y0': 0.25, 'x1': 1.25, 'y1': 0.25})])


def _specs():
    static = StudySpec(type=STATIONARY_STUDY)
    return {
        'clamped': _beam('beam with a settled clamp', [
            FeatureSpec('left', 'fixed', ['x_lo']),
            FeatureSpec('right', 'fixed', ['x_hi'], {'u_x': _AXIAL, 'u_y': _ACROSS, 'rotation': _TURN})], static),
        'three': _member('member on three supports, the middle one lowered', [
            FeatureSpec('left', 'pinned', ['a']), FeatureSpec('right', 'roller', ['c']),
            FeatureSpec('middle', 'roller', ['b'], {'displacement': _ACROSS})], static, 1),
        'pulled': _beam('beam stretched between pins', [
            FeatureSpec('left', 'pinned', ['x_lo']), FeatureSpec('right', 'pinned', ['x_hi'], {'u_x': _AXIAL}),
            FeatureSpec('modes', 'resonance_table')],
            StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}), {'prestressed_modes': True}),
        'pushed': _member('member shortened between pins', [
            FeatureSpec('left', 'pinned', ['a']), FeatureSpec('right', 'pinned', ['c'], {'u_x': -_AXIAL}),
            FeatureSpec('factors', 'buckling_table')],
            StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 1}), _CELLS)}


def _check(results_by_name):
    errors, details = {}, {}

    def compare(name, measured, expected):
        errors[name] = abs(measured - expected) / abs(expected)
        details[name] = (float(measured), float(expected))
    shear = 12.0 * _RIGIDITY * _ACROSS / _LENGTH ** 3 - 6.0 * _RIGIDITY * _TURN / _LENGTH ** 2
    axial = _YOUNGS * _AREA * _AXIAL / _LENGTH
    clamped = results_by_name['clamped']
    for name, sign, turn in (('left', -1.0, 2.0), ('right', 1.0, 4.0)):
        record = clamped.result('beam', name)
        compare(f'clamped {name} F_x', record['F_x'], sign * axial)
        compare(f'clamped {name} F_y', record['F_y'], sign * shear)
        compare(f'clamped {name} M_z', record['M_z'],
                -6.0 * _RIGIDITY * _ACROSS / _LENGTH ** 2 + turn * _RIGIDITY * _TURN / _LENGTH)
    middle = results_by_name['three'].result('frame', 'middle')
    compare('three middle F_y', middle['F_y'], 48.0 * _RIGIDITY * _ACROSS / _LENGTH ** 3)
    modes = results_by_name['pulled'].result('beam', 'modes')
    compare('pulled f_1', modes['rows'][0][modes['columns'].index('frequency')],
            0.5 * math.pi / _LENGTH ** 2 * math.sqrt(_RIGIDITY / (_RHO * _AREA) * (1.0 + axial / _CRITICAL)))
    factors = results_by_name['pushed'].result('frame', 'factors')
    compare('pushed load factor', factors['rows'][0][factors['columns'].index('load_factor')], _CRITICAL / axial)
    return scaled_worst_result(errors, {name: _TOLERANCE for name in errors}, values=details)


LINE_SETTLEMENT_CASES = (
    SelfTestCase(
        name='line_settlement',
        label='Beam and frame: prescribed support displacements',
        description=('Support forces of a clamped beam whose right clamp moves and turns and of a member on three '
                     'supports with the middle one lowered, the first frequency of a beam stretched between pins and '
                     f'the buckling factor of a member shortened between pins, within {_TOLERANCE:g}. measured = error '
                     'in tolerance units, tolerance 1.'),
        specs=_specs, check=_check),
)
