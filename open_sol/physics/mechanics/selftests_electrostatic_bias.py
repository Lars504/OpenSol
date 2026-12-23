"""Self-tests of the electrostatic_transducer feature on a laterally uniform column (an elastic slab hanging over a gap,
sides on rollers, nu = 0), where the field and the static deflection are exact on any mesh: pull-in and release
voltage, softened frequencies and motional branch at constant voltage and constant charge (triangles, tetrahedra), the
electrical response, and the energy balance of a voltage step in time (definition / definition3d register them)."""
import math

import numpy as np

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, ELECTROSTATIC_PULL_IN_STUDY, FREQUENCY_RESPONSE_STUDY,
                             GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase)
from ...model.selftest_helpers import cpu_defaults, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_SOLID = 'solid'
_BIAS = 'bias'
_GAP = 2e-6              # m
_HEIGHT = 10e-6          # m, slab
_WIDTH = 2e-6            # m, 2D (per metre of depth)
_WIDTH_3D = 1e-6         # m, square column
_CELL = 1e-6             # m
_YOUNGS = 1e5            # Pa (float32-exact): spring K = E / h = 1e10 Pa / m
_DENSITY = 2048.0        # kg / m^3 (float32-exact)
_SPRING = _YOUNGS / _HEIGHT
_STOP = 1.2e-6           # m; the flat open state there is stable against a ripple cos(pi x / width) of the face only
#                          while K_e = 2 K s / (g - s) stays below its stiffness E pi / (2 width)
_VOLTAGE = 40.0          # V, 0.77 of the pull-in voltage
_STEP_VOLTAGE = 30.0     # V, 0.58 of it (a step from rest pulls in at about 0.9)
_TIME_STEP, _DURATION = 1e-7, 2.4e-6   # s; the period is about 6 us


def _spec(title, study, voltage, params=None, settings=None, three_d=False, derived=()):
    side, thick = (_WIDTH_3D, 'z') if three_d else (_WIDTH, 'y')
    top = _GAP + _HEIGHT
    if three_d:
        domain = DomainSpec(size_x=side, size_y=side, size_z=top)
        slab = GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': _GAP, 'x1': side, 'y1': side, 'z1': top})
        lateral = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
    else:
        domain = DomainSpec(size_x=side, size_y=top)
        slab = GeometrySpec('slab', 'rectangle', {'x0': 0.0, 'y0': _GAP, 'x1': side, 'y1': top})
        lateral = ['x_lo', 'x_hi']
    solid = PhysicsSpec(_SOLID, 'solid_mechanics_3d' if three_d else 'solid_mechanics', settings=dict(settings or {}),
                        features=[
        FeatureSpec('anchor', 'fixed', [f'{thick}_hi']), FeatureSpec('sides', 'roller', lateral),
        FeatureSpec(_BIAS, 'electrostatic_transducer', [], {'electrostatics': 'es', 'electrode': 'electrode',
                                                            **(params or {})})])
    electrostatics = PhysicsSpec('es', 'electrostatics', features=[
        FeatureSpec('electrode', 'voltage', [f'{thick}_lo'], {'voltage': voltage}),
        FeatureSpec('ground', 'terminal', ['slab'], {'voltage': 0.0})])
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=[slab],
        materials=[MaterialSpec('air', properties={'youngs_modulus': 0.0}, selection=['all']),
                   MaterialSpec('slab_material', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0,
                                                             'rho': _DENSITY}, selection=['slab'])],
        physics=[electrostatics, solid],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=_CELL)],
        solver_defaults=cpu_defaults(), study=study, derived_values=list(derived))


# ---- closed forms per unit area ----
def _deflection(voltage) -> float:
    """Stable root q of K q = eps0 V^2 / (2 (g - q)^2) (0 <= q <= g / 3)."""
    low, high = 0.0, _GAP / 3.0
    for _ in range(100):
        middle = 0.5 * (low + high)
        if 2.0 * _SPRING * middle * (_GAP - middle) ** 2 < EPS0 * voltage ** 2:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _mode_wavenumber(stiffness) -> float:
    """Lowest kappa of the slab fixed at the top, its free face on a spring of -stiffness: E kappa cot(kappa h) =
    stiffness (0: pi / (2 h))."""
    low, high = 1e-9 / _HEIGHT, 0.5 * math.pi / _HEIGHT
    for _ in range(100):
        middle = 0.5 * (low + high)
        if _YOUNGS * middle / math.tan(middle * _HEIGHT) > stiffness:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _branch(voltage) -> tuple:
    """(eta = eps0 V / (g - q)^2, K_e = eps0 V^2 / (g - q)^3, C_0 = eps0 / (g - q)) at the bias."""
    gap = _GAP - _deflection(voltage)
    return EPS0 * voltage / gap ** 2, EPS0 * voltage ** 2 / gap ** 3, EPS0 / gap


def _relative(value, expected) -> float:
    return abs(value / expected - 1.0)


# ---- 1. pull-in, the whole curve and the release voltage ----
# V_pi = sqrt(8 K g^3 / (27 eps0)) at g / 3; V(q) = (g - q) sqrt(2 K q / eps0); release from a stop after the travel s:
# V_r = (g - s) sqrt(2 K s / eps0). The curve is exact to the equilibrium tolerance; the maximum is flat, so its
# deflection is found less sharply than its voltage. Tolerances reasoned, not calibrated.
_PULL_IN_TOLERANCES = {'pull_in_voltage': 1e-4, 'pull_in_deflection': 1e-2, 'curve': 1e-4, 'capacitance': 1e-4,
                       'release_voltage': 1e-3}


def _pull_in_specs():
    study = StudySpec(type=ELECTROSTATIC_PULL_IN_STUDY, settings={'n_points': 6, 'deflection_range': 0.55})
    return {'curve': _spec('pull-in and release of a slab over a gap', study, 10.0, {'stop_distance': _STOP})}


def _check_pull_in(results_by_name):
    result = results_by_name['curve'].result(_SOLID, _BIAS)
    travel = np.asarray(result['x'], dtype=np.float64)[1:]
    series = {name: np.asarray(values, dtype=np.float64)[1:] for name, values in result['series'].items()}
    expected = {'pull_in_voltage': math.sqrt(8.0 * _SPRING * _GAP ** 3 / (27.0 * EPS0)),
                'pull_in_deflection': _GAP / 3.0,
                'release_voltage': (_GAP - _STOP) * math.sqrt(2.0 * _SPRING * _STOP / EPS0)}
    errors = {name: _relative(result[name], value) for name, value in expected.items()}
    curve = (_GAP - travel) * np.sqrt(2.0 * _SPRING * travel / EPS0)
    errors['curve'] = float(np.abs(series['voltage'] / curve - 1.0).max())
    errors['capacitance'] = float(np.abs(series['capacitance'] / (EPS0 * _WIDTH / (_GAP - travel)) - 1.0).max())
    return scaled_worst_result(errors, _PULL_IN_TOLERANCES, expected=expected,
                               measured={name: float(result[name]) for name in expected})


# ---- 2. softened frequencies ----
# Modes sin(kappa y') of the slab: constant voltage E kappa cot(kappa h) = K_e, constant charge kappa h = pi / 2 (the
# electrostatic force of parallel plates at constant charge does not depend on the gap). C_m = eta^2 sin^2(kappa h) /
# (omega^2 m), m = rho (h / 2 - sin(2 kappa h) / (4 kappa)) per area. P2 elements, ten per slab height: discretisation
# error of order 1e-6.
_FREQUENCY_TOLERANCE = 1e-4
_MOTIONAL_TOLERANCE = 1e-3


def _eigen_spec(title, small_signal, three_d=False):
    settings = {'target_frequency': 0.8 * math.sqrt(_YOUNGS / _DENSITY) / (4.0 * _HEIGHT)}
    study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})
    return _spec(title, study, _VOLTAGE, {'small_signal': small_signal}, settings, three_d)


def _eigen_specs():
    return {'constant_voltage': _eigen_spec('bias softening at constant voltage', 'constant_voltage'),
            'constant_charge': _eigen_spec('bias at constant charge', 'constant_charge')}


def _eigen_specs_3d():
    return {'constant_voltage': _eigen_spec('bias softening at constant voltage (3D)', 'constant_voltage', True)}


def _check_eigen(results_by_name, area):
    eta, softening, _ = _branch(_VOLTAGE)
    errors, tolerances, frequencies = {}, {}, {}
    for run, results in results_by_name.items():
        result = results.result(_SOLID, _BIAS)
        kappa = _mode_wavenumber(softening if run == 'constant_voltage' else 0.0)
        expected = kappa * math.sqrt(_YOUNGS / _DENSITY) / (2.0 * math.pi)
        frequencies[run] = (float(result['x'][0]), expected)
        errors[f'{run} frequency'] = _relative(frequencies[run][0], expected)
        tolerances[f'{run} frequency'] = _FREQUENCY_TOLERANCE
        errors[f'{run} deflection'] = _relative(float(result['deflection']), _deflection(_VOLTAGE))
        tolerances[f'{run} deflection'] = _FREQUENCY_TOLERANCE
        if run == 'constant_voltage':
            angle = kappa * _HEIGHT
            mass = _DENSITY * (0.5 * _HEIGHT - math.sin(2.0 * angle) / (4.0 * kappa))
            motional = area * (eta * math.sin(angle) / (2.0 * math.pi * expected)) ** 2 / mass
            errors['motional_capacitance'] = _relative(float(result['series']['motional_capacitance'][0]), motional)
            tolerances['motional_capacitance'] = _MOTIONAL_TOLERANCE
    return scaled_worst_result(errors, tolerances, frequencies=frequencies)


# ---- 3. electrical response at the bias ----
# Y = j omega (C_0 + eta^2 / (E kappa cot(kappa h) - K_e)) per area, kappa = omega sqrt(rho / E): one frequency below
# and one above the softened resonance.
_RESPONSE_FREQUENCIES = [5e4, 2.5e5]   # Hz, around the resonance near 1.5e5


def _response_specs():
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(_RESPONSE_FREQUENCIES)})
    return {'response': _spec('admittance of a biased slab', study, _VOLTAGE, {'ac_voltage': 0.5})}


def _check_response(results_by_name):
    result = results_by_name['response'].result(_SOLID, _BIAS)
    eta, softening, capacitance = _branch(_VOLTAGE)
    errors, measured = {}, {}
    for index, frequency in enumerate(_RESPONSE_FREQUENCIES):
        omega = 2.0 * math.pi * frequency
        kappa = omega * math.sqrt(_DENSITY / _YOUNGS)
        dynamic = _YOUNGS * kappa / math.tan(kappa * _HEIGHT) - softening
        expected = 1j * omega * _WIDTH * (capacitance + eta ** 2 / dynamic)
        value = complex(result['series']['admittance_re'][index], result['series']['admittance_im'][index])
        measured[f'{frequency:g} Hz'] = (value.imag, expected.imag)
        errors[f'{frequency:g} Hz'] = abs(value - expected) / abs(expected)
    return scaled_worst_result(errors, {name: _MOTIONAL_TOLERANCE for name in errors}, admittance_im=measured)


# ---- 4. voltage step in time ----
# From rest at a constant voltage: source and field together give the solid 1/2 V^2 (C(t) - C(0)), so mechanical_energy
# equals it at every step. newmark puts the mean of the two end forces times the step's motion into the solid: the
# error is of third order in the motion per step.
_ENERGY_TOLERANCE = 2e-3


def _step_specs():
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DURATION})
    return {'step': _spec('energy of a voltage step on a slab', study, _STEP_VOLTAGE,
                          settings={'time_integration': 'newmark', 'time_step': _TIME_STEP},
                          derived=[DerivedValueSpec('energy', f'{_SOLID}_mechanical_energy', [], GLOBAL_DERIVED_OPERATION)])}


def _check_step(results_by_name):
    results = results_by_name['step']
    capacitance = np.asarray(results.result(_SOLID, _BIAS)['series']['capacitance'], dtype=np.float64)
    supplied = 0.5 * _STEP_VOLTAGE ** 2 * (capacitance - capacitance[0])
    energy = float(results.summary()['derived']['energy'])
    errors = {'energy balance': abs(energy - supplied[-1]) / float(np.abs(supplied).max()),
              'static capacitance': _relative(float(capacitance[0]), EPS0 * _WIDTH / _GAP)}
    return scaled_worst_result(errors, {'energy balance': _ENERGY_TOLERANCE, 'static capacitance': 1e-6},
                               energy=energy, supplied=float(supplied[-1]), steps=capacitance.size - 1)


ELECTROSTATIC_BIAS_CASES = (
    SelfTestCase(
        name='electrostatic_bias_pull_in', label='Electrostatic bias: pull-in and release voltage of a slab',
        description='electrostatic_pull_in study of an elastic slab over a gap: V_pi = sqrt(8 K g^3 / (27 eps0)) at a '
                    'third of the gap, the curve V(q) = (g - q) sqrt(2 K q / eps0) with its capacitance, and the '
                    'release voltage from a stop.',
        specs=_pull_in_specs, check=_check_pull_in),
    SelfTestCase(
        name='electrostatic_bias_softening', label='Electrostatic bias: softened frequency of a slab',
        description='Longitudinal mode of the biased slab at constant voltage (E kappa cot(kappa h) = eps0 V^2 / '
                    'gap^3) and constant charge (unsoftened), the bias deflection and the motional capacitance.',
        specs=_eigen_specs, check=lambda results: _check_eigen(results, _WIDTH)),
    SelfTestCase(
        name='electrostatic_bias_admittance', label='Electrostatic bias: admittance of a slab',
        description='frequency_response of the biased slab to a small voltage below and above its resonance: '
                    'j omega (C_0 + eta^2 / dynamic stiffness).',
        specs=_response_specs, check=_check_response),
    SelfTestCase(
        name='electrostatic_bias_voltage_step', label='Electrostatic bias: energy of a voltage step',
        description='newmark run of the slab after a voltage step: mechanical energy = 1/2 V^2 (C(t) - C(0)).',
        specs=_step_specs, check=_check_step),
)
ELECTROSTATIC_BIAS_3D_CASES = (
    SelfTestCase(
        name='electrostatic_bias_softening_3d', label='Electrostatic bias: softened frequency of a slab (3D)',
        description='electrostatic_bias_softening at constant voltage on tetrahedra.',
        specs=_eigen_specs_3d, check=lambda results: _check_eigen(results, _WIDTH_3D ** 2)),
)
