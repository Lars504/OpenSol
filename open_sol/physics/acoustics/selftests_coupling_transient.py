"""Self-test of the pressure_acoustics_transient structure_coupling (two-way acoustic-structure interaction in time): an
initial Gaussian pressure pulse in water whose left-going half is reflected by an elastic layer fixed at its back,
planar (along x) and axisymmetric (along z, whole rings), against the 1D impulse response of the fluid-loaded layer
(the reflection R(omega) of the layer's impedance, numpy FFT); no physics imports."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_transient import PHYSICS, TYPE_NAME, _probe_geometry, _series

_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics'   # = mechanics.definition.SOLID_TYPE_NAME
_YOUNGS_MODULUS, _POISSON_RATIO, _SOLID_DENSITY = 4.0e9, 0.3, 1200.0   # a stiff polymer: Z_s ~ 2.5 MPa s/m
_FLUID_DENSITY, _FLUID_SPEED = 1000.0, 1500.0                          # water: Z = 1.5 MPa s/m (strong loading)
_LAYER = 0.02            # m, solid thickness along the propagation axis (fixed at its back face)
_FLUID = 0.15            # m, water beyond it, rho c impedance at the far end
_WIDTH = 0.003           # m, strip width (planar) / radius (axisymmetric)
_PULSE_OFFSET = 0.075    # m, initial pulse centre past the interface (5 sigma)
_PULSE_SIGMA = 0.015     # m: exp(-(x / sigma)^2), band to ~84 kHz (spectrum 1e-3)
_ELEMENT = 0.001         # m, P2 (~18 per fluid wavelength at the band edge)
_STEP = 1e-7             # s: omega dt <= 0.053 over the band
_DURATION = 1.4e-4       # s: the reflected pulse has passed every probe, not yet reached the far end
_PROBE_OFFSETS = (0.01, 0.03, 0.05)   # m past the interface
_TOLERANCE = 2e-2        # of the incident half's peak (0.5)
_REFERENCE_STEP = 2.5e-8   # s, FFT grid of the reference
_REFERENCE_SPAN = 2e-3     # s, its zero-padded length (the layer's ringing has died out long before)


def _constrained_modulus():
    """M = lambda + 2 G of the laterally held layer (plane strain / u_r = 0: the 1D P-wave modulus)."""
    nu = _POISSON_RATIO
    return _YOUNGS_MODULUS * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))


def _reflection(omega):
    """R = B / A of p = A exp(j(omega t + k (x - a))) + B exp(j(omega t - k (x - a))) at the layer face x = a (u =
    U sin(k_s x), fixed at x = 0; M u'(a) = -p(a), j omega u(a) = v(a)): (Z_s cos - j Z sin) / (Z_s cos + j Z sin) of
    k_s a, Z_s = sqrt(M rho_s), Z = rho c (|R| = 1: lossless)."""
    modulus = _constrained_modulus()
    phase = omega * _LAYER / math.sqrt(modulus / _SOLID_DENSITY)
    solid = math.sqrt(modulus * _SOLID_DENSITY) * np.cos(phase)
    fluid = 1j * _FLUID_DENSITY * _FLUID_SPEED * np.sin(phase)
    return (solid - fluid) / (solid + fluid)


def _gaussian(argument):
    return np.exp(-argument * argument)


def _reflected_signal():
    """(t, r(t)) of the reflected pressure at the interface: irfft(R rfft(p_inc)) of the incident half p_inc(t) = 0.5
    g(c t - offset) arriving there (numpy's forward transform is the exp(+j omega t) synthesis)."""
    count = int(round(_REFERENCE_SPAN / _REFERENCE_STEP))
    times = np.arange(count) * _REFERENCE_STEP
    incident = 0.5 * _gaussian((_FLUID_SPEED * times - _PULSE_OFFSET) / _PULSE_SIGMA)
    omega = 2.0 * math.pi * np.fft.rfftfreq(count, _REFERENCE_STEP)
    return times, np.fft.irfft(_reflection(omega) * np.fft.rfft(incident), count)


def _expected(offset, times, reference):
    """p at `offset` past the interface: both d'Alembert halves of the initial pulse (the right one leaves through the
    absorbing end) and the reflected wave r(t - offset / c)."""
    reference_times, reflected = reference
    incoming = 0.5 * (_gaussian((offset + _FLUID_SPEED * times - _PULSE_OFFSET) / _PULSE_SIGMA)
                      + _gaussian((offset - _FLUID_SPEED * times - _PULSE_OFFSET) / _PULSE_SIGMA))
    return incoming + np.interp(times - offset / _FLUID_SPEED, reference_times, reflected, left=0.0, right=0.0)


def _spec(run):
    axisymmetric = run == 'axisymmetric'
    total = _LAYER + _FLUID
    axis = 'y' if axisymmetric else 'x'
    if axisymmetric:   # x = r in [0, R], z = y: the layer at the bottom, fixed on y_lo, water above
        domain = DomainSpec(size_x=_WIDTH, size_y=total)
        plate = GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _LAYER})
        water = GeometrySpec('water', 'rectangle', {'x0': 0.0, 'y0': _LAYER, 'x1': _WIDTH, 'y1': total})
        points = [(0.5 * _WIDTH, _LAYER + offset) for offset in _PROBE_OFFSETS]
        back, sides, outlet = ['y_lo'], ['x_hi'], ['y_hi']
        settings = {'geometry': 'axisymmetric', 'discretization': 'quadratic'}
    else:
        domain = DomainSpec(size_x=total, size_y=_WIDTH)
        plate = GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LAYER, 'y1': _WIDTH})
        water = GeometrySpec('water', 'rectangle', {'x0': _LAYER, 'y0': 0.0, 'x1': total, 'y1': _WIDTH})
        points = [(_LAYER + offset, 0.5 * _WIDTH) for offset in _PROBE_OFFSETS]
        back, sides, outlet = ['x_lo'], ['y_lo', 'y_hi'], ['x_hi']
        settings = {'discretization': 'quadratic'}
    probe_geometry, probes = _probe_geometry(points)
    centre = _LAYER + _PULSE_OFFSET
    acoustics = [FeatureSpec('coupling', 'structure_coupling', ['plate'], {'solid_physics': _SOLID}),
                 FeatureSpec('pulse', 'initial_pressure', ['water'], {
                     'pressure': f'exp(-(({axis} - {centre!r}) / {_PULSE_SIGMA!r})**2)'}),
                 FeatureSpec('absorbing', 'impedance', outlet)] + probes
    solid = [FeatureSpec('back', 'fixed', back), FeatureSpec('sides', 'roller', sides)]
    return ModelSpec(
        title=f'Self-test: pulse reflected by a fluid-loaded elastic layer in time ({run})', domain=domain,
        geometry=[plate, water] + probe_geometry,
        materials=[MaterialSpec('polymer', properties={'youngs_modulus': _YOUNGS_MODULUS,
                                                       'poisson_ratio': _POISSON_RATIO, 'rho': _SOLID_DENSITY},
                                selection=['plate']),
                   MaterialSpec('water', properties={'rho': _FLUID_DENSITY, 'sound_speed': _FLUID_SPEED},
                                selection=['water'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=dict(settings, scheme='newmark', time_step=_STEP),
                             features=acoustics),
                 PhysicsSpec(_SOLID, _SOLID_TYPE, settings=dict(settings), features=solid)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DURATION},
                        stored_fields=[f'{PHYSICS}.p']))


def _specs():
    return {run: _spec(run) for run in ('planar', 'axisymmetric')}


def _check(results_by_name):
    reference = _reflected_signal()
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        for index, offset in enumerate(_PROBE_OFFSETS):
            times, measured = _series(results, index)
            expected = _expected(offset, times, reference)
            item = f'{run} {offset:g} m'
            errors[item] = (float(np.max(np.abs(measured - expected))) / 0.5
                            if times.size > 1 and measured.shape == expected.shape else float('nan'))
            tolerances[item] = _TOLERANCE
            details[item] = {'samples': int(times.size),
                             'peak_measured': float(np.max(np.abs(measured))) if measured.size else None,
                             'peak_expected': float(np.max(np.abs(expected))) if expected.size else None}
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


_DESCRIPTION = (
    f'time_dependent pressure_acoustics_transient water (rho {_FLUID_DENSITY:g}, c {_FLUID_SPEED:g}; {_FLUID:g} m, rho '
    f'c impedance at the far end, sound-hard sides) coupled by structure_coupling to a solid_mechanics layer (E '
    f'{_YOUNGS_MODULUS:g} Pa, nu {_POISSON_RATIO:g}, rho {_SOLID_DENSITY:g}; {_LAYER:g} m thick, fixed at its back, '
    f'rollers on its sides), P2 at {_ELEMENT:g} m, Newmark dt {_STEP:g} s over {_DURATION:g} s, planar (along x, strip '
    f'{_WIDTH:g} m) and axisymmetric (along z, radius {_WIDTH:g} m). initial_pressure exp(-((x - x0) / '
    f'{_PULSE_SIGMA:g})^2), x0 {_PULSE_OFFSET:g} m past the interface, at rest. Reference: the two d\'Alembert halves '
    'and the reflected wave r(t - d / c), r = irfft(R rfft(p_inc)) with R = (Z_s cos(k_s a) - j Z sin(k_s a)) / (Z_s '
    'cos(k_s a) + j Z sin(k_s a)), Z_s = sqrt(M rho_s), M = E (1 - nu) / ((1 + nu) (1 - 2 nu)) (the layer rings at its '
    'quarter-wave resonances, damped by radiation; a one-way or rigid model reflects the pulse unchanged), at '
    f"{', '.join(f'{d:g}' for d in _PROBE_OFFSETS)} m past the interface: max |p - p_exact| over every sample within "
    f'{_TOLERANCE:g} of the incident half\'s peak 0.5. measured = error = the worst item in tolerance units, tolerance '
    '1.')

COUPLING_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_transient_structure_coupling',
        label='Pressure acoustics transient: pulse reflected by a fluid-loaded elastic layer (two-way coupling in time)',
        description=_DESCRIPTION, specs=_specs, check=_check,
        heavy=True),   # 2 x 1400 coupled Newmark steps with per-step solid publishing (estimated >= 5 s; not timed)
)
