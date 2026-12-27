"""Self-test of the pressure_acoustics structure_coupling (two-way acoustic-structure interaction): a fluid-loaded
elastic layer driven by a piston (prescribed displacement U0 on its outer face) radiating into water closed by a rho c
impedance, planar (along x) and axisymmetric (along z, whole rings: the 2 pi of the solid's ring weights), against the
1D closed form with the radiation load fed back into the layer (a one-way coupling misses it); no physics imports."""
import cmath
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import max_relative_error
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_harmonic import PHYSICS, TYPE_NAME, _graded, _probe_values

_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics'   # = mechanics.definition.SOLID_TYPE_NAME
_YOUNGS_MODULUS, _POISSON_RATIO, _SOLID_DENSITY = 4.0e9, 0.3, 1200.0   # a stiff polymer: Z_s ~ 2.5 MPa s/m
_FLUID_DENSITY, _FLUID_SPEED = 1000.0, 1500.0                          # water: Z_f = 1.5 MPa s/m (strong loading)
_LAYER = 0.03            # m, solid thickness along the propagation axis
_FLUID = 0.12            # m, water beyond it
_WIDTH = 0.01            # m, strip width (planar) / radius (axisymmetric)
_ELEMENT = 0.0025        # m, P2 (30 per fluid wavelength at the top frequency)
_FREQUENCIES = (12.0e3, 20.0e3)   # Hz
_U0 = 1e-9               # m, piston amplitude
_PROBE_OFFSETS = (0.01, 0.04, 0.07, 0.10)   # m past the interface
_TOLERANCE = 3e-3        # of max |p| of the closed form, per frequency
# the same runs on the gpu: the 'linear' role's back_end auto is cudss_mixed there (with nvmath), so every frequency
# after the first refactorises the coupled pencil on the device; the cpu runs factor the stacked host matrix
GPU_VARIANTS = (SelfTestVariant('gpu', tolerance=1.0, backend='gpu'),)


def _constrained_modulus():
    """M = lambda + 2 G of the laterally held layer (plane strain / u_r = 0: the 1D P-wave modulus)."""
    nu = _POISSON_RATIO
    return _YOUNGS_MODULUS * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))


def _expected(frequency, offsets):
    """p at the offsets past the interface (exp(+j omega t)): u = U0 cos(k_s x) + B sin(k_s x) in the layer with M u'(L)
    = -j omega Z u(L) (the traction of the outgoing wave p = j omega Z u(L) exp(-j k (x - L)))."""
    omega = 2.0 * math.pi * frequency
    modulus = _constrained_modulus()
    k_s = omega / math.sqrt(modulus / _SOLID_DENSITY)
    k_f = omega / _FLUID_SPEED
    impedance = _FLUID_DENSITY * _FLUID_SPEED
    sine, cosine = math.sin(k_s * _LAYER), math.cos(k_s * _LAYER)
    b = _U0 * (modulus * k_s * sine - 1j * omega * impedance * cosine) / (modulus * k_s * cosine
                                                                          + 1j * omega * impedance * sine)
    surface = 1j * omega * impedance * (_U0 * cosine + b * sine)
    return np.array([surface * cmath.exp(-1j * k_f * offset) for offset in offsets])


def _spec(run):
    axisymmetric = run == 'axisymmetric'
    total = _LAYER + _FLUID
    if axisymmetric:   # x = r in [0, R], z = y: the layer at the bottom, the piston on y_lo, water above
        domain = DomainSpec(size_x=_WIDTH, size_y=total)
        plate = GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _LAYER})
        water = GeometrySpec('water', 'rectangle', {'x0': 0.0, 'y0': _LAYER, 'x1': _WIDTH, 'y1': total})
        points = [(0.5 * _WIDTH, _LAYER + offset) for offset in _PROBE_OFFSETS]
        piston = FeatureSpec('piston', 'displacement', ['y_lo'], {'u_y': _U0})
        sides = FeatureSpec('sides', 'roller', ['x_hi'])
        outlet = ['y_hi']
        settings = {'geometry': 'axisymmetric', 'discretization': 'quadratic'}
    else:
        domain = DomainSpec(size_x=total, size_y=_WIDTH)
        plate = GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LAYER, 'y1': _WIDTH})
        water = GeometrySpec('water', 'rectangle', {'x0': _LAYER, 'y0': 0.0, 'x1': total, 'y1': _WIDTH})
        points = [(_LAYER + offset, 0.5 * _WIDTH) for offset in _PROBE_OFFSETS]
        piston = FeatureSpec('piston', 'displacement', ['x_lo'], {'u_x': _U0})
        sides = FeatureSpec('sides', 'roller', ['y_lo', 'y_hi'])
        outlet = ['x_hi']
        settings = {'discretization': 'quadratic'}
    geometry, probes = [plate, water], []
    for index, (x, y) in enumerate(points):
        geometry.append(GeometrySpec(f'p{index}', 'point', {'x': x, 'y': y}))
        probes.append(FeatureSpec(f'probe{index}', 'frequency_probe', [f'p{index}']))
    acoustics = [FeatureSpec('coupling', 'structure_coupling', ['plate'], {'solid_physics': _SOLID}),
                 FeatureSpec('absorbing', 'impedance', outlet)] + probes
    return ModelSpec(
        title=f'Self-test: piston-driven fluid-loaded layer ({run})', domain=domain, geometry=geometry,
        materials=[MaterialSpec('polymer', properties={'youngs_modulus': _YOUNGS_MODULUS,
                                                       'poisson_ratio': _POISSON_RATIO, 'rho': _SOLID_DENSITY},
                                selection=['plate']),
                   MaterialSpec('water', properties={'rho': _FLUID_DENSITY, 'sound_speed': _FLUID_SPEED},
                                selection=['water'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=dict(settings), features=acoustics),
                 PhysicsSpec(_SOLID, _SOLID_TYPE, settings=dict(settings), features=[piston, sides])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(_FREQUENCIES)},
                        stored_fields=[f'{PHYSICS}.p_abs', f'{_SOLID}.u_abs']))


def _specs():
    return {run: _spec(run) for run in ('planar', 'axisymmetric')}


def _check(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        for index, frequency in enumerate(_FREQUENCIES):
            expected = _expected(frequency, _PROBE_OFFSETS)
            measured = _probe_values(results, len(_PROBE_OFFSETS), frequency_index=index)
            item = f'{run} {frequency:g} Hz'
            errors[item] = max_relative_error(measured, expected)
            tolerances[item] = _TOLERANCE
            details[item] = {'measured_abs': np.abs(measured).tolist(), 'expected_abs': np.abs(expected).tolist()}
    return _graded(errors, tolerances, details)


_DESCRIPTION = (
    f'frequency_response at {", ".join(f"{f:g}" for f in _FREQUENCIES)} Hz of a solid_mechanics layer (E '
    f'{_YOUNGS_MODULUS:g} Pa, nu {_POISSON_RATIO:g}, rho {_SOLID_DENSITY:g}; {_LAYER:g} m thick, laterally held by '
    f'rollers) driven by a prescribed displacement {_U0:g} m on its outer face and coupled by structure_coupling to '
    f'pressure_acoustics water (rho {_FLUID_DENSITY:g}, c {_FLUID_SPEED:g}; {_FLUID:g} m, rho c impedance at the far '
    f'end, sound-hard sides), P2 at {_ELEMENT:g} m, planar (along x, strip {_WIDTH:g} m) and axisymmetric (along z, '
    f'radius {_WIDTH:g} m). Reference: u = U0 cos(k_s x) + B sin(k_s x) with the constrained modulus M = E (1 - nu) / '
    '((1 + nu) (1 - 2 nu)) and the radiation traction M u\'(L) = -j omega rho c u(L), p = j omega rho c u(L) exp(-j '
    f"k (x - L)) at {', '.join(f'{d:g}' for d in _PROBE_OFFSETS)} m past the interface within {_TOLERANCE:g} of max "
    '|p|; the gpu variant repeats both on the coupled pencil. measured = error = the worst item in tolerance units, '
    'tolerance 1.')

COUPLING_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_structure_coupling',
        label='Pressure acoustics: piston-driven fluid-loaded elastic layer (two-way structure coupling)',
        description=_DESCRIPTION, specs=_specs, check=_check, variants=GPU_VARIANTS),
)
