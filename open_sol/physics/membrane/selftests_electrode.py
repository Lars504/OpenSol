"""Self-test of the membrane over an electrode: small vibrations and their Duffing coefficient about the deflected film
against independent solutions, the drives at which the strip switches, and the energy balance of a time run with the work
of the voltage source."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, NONLINEAR_VIBRATION_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'membrane'
_MEMBRANE_TYPE = 'membrane'   # = definition.MEMBRANE_TYPE_NAME (selftests never import the definition)
_TABLE, _GATE = 'modes', 'gate'
_GAP = 1e-6            # m
_LENGTH = 1e-4         # m: of the strip, and diameter of the drum
_CELLS = 40            # of the strip
_FILM = {'tension': 2.0, 'areal_density': 1.55e-4, 'sheet_youngs_modulus': 12500.0, 'plate_poisson_ratio': 0.23}
# References of mode 1: 12 sine modes (strip) / 7 Bessel modes with the radial motion relaxed (drum), the static shape by
# Newton, the backbone by harmonic balance (static part and 3 harmonics) at amplitudes of 0.004 and 0.008 gap
# extrapolated to 0. {bias [V]: (frequency [Hz], amplitude_frequency_coefficient [1/m^2])}: at 8.5 V (0.93 of pull-in) the
# quadratic terms outweigh the stretching
_STRIP = {6.0: (523417.12, 4.77325e11), 8.5: (453688.54, -7.67382e11)}
_DRUM_BIAS, _DRUM = 10.0, (807948.00, 3.35929e11)
_FREQUENCY_TOLERANCE, _COEFFICIENT_TOLERANCE = 2e-5, 3e-4
_DRUM_COEFFICIENT_TOLERANCE = 1e-3
# strip driven by its electrode at one frequency, stiffening and softening: the alternating voltages [V] at which it switches
# on and off, from the same sine modes with a harmonic balance (static part, 3 harmonics, the drive eps0 V v / g^2 of the film at
# rest). The study stops at the third order in the deflection: hence the tolerance near pull-in.
# {bias [V]: (frequency [Hz], Q of the flat film, largest voltage [V], (on, off), tolerance)}
_SWITCH = {6.0: (530e3, 400.0, 0.06, (0.0323579, 0.00898803), 2e-3),
           8.5: (451.4e3, 1500.0, 0.005, (0.00220045, 0.000461322), 3e-2)}
_FLAT_RATE = 2.0 * math.pi * math.sqrt(_FILM['tension'] / _FILM['areal_density']) / (2.0 * _LENGTH)     # rad/s
# time run: bias + ac sin at the frequency of 6 V, from the equilibrium
_TIME_AC, _TIME_PERIODS, _TIME_STEPS = 0.6, 4, 80
_BALANCE_TOLERANCE = 1e-3      # int V dQ by the trapezoid rule: O(dt^2)
_DAMPING = 1e5                 # 1/s


def _features(holds, covered, gate, *others):
    return [FeatureSpec('ends', 'clamped', holds), FeatureSpec(_GATE, 'electrode', [covered], {'gap': _GAP, **gate}), *others]


def _strip(title, study, gate, *features, settings=None, **material):
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_LENGTH, size_y=None),
        materials=[MaterialSpec('film', properties={**_FILM, **material}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings=settings or {},
                             features=_features(['x_lo', 'x_hi'], 'all', gate, *features))],
        meshes=[MeshSpec(mode='uniform', dx=_LENGTH / _CELLS)], solver_defaults=cpu_defaults(), study=study)


def _strip_name(bias) -> str:
    return f'strip at {bias:g} V'


def _specs():
    table = FeatureSpec(_TABLE, 'resonance_table')
    modes = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})
    specs = {_strip_name(bias): _strip(f'strip over an electrode at {bias:g} V', modes, {'bias_voltage': bias}, table,
                                       settings={'target_frequency': reference[0]}) for bias, reference in _STRIP.items()}
    radius = 0.5 * _LENGTH
    specs['drum'] = ModelSpec(
        title='Self-test: drum over an electrode', domain=DomainSpec(size_x=2.1 * radius, size_y=2.1 * radius),
        geometry=[GeometrySpec('film', 'circle', {'cx': 1.05 * radius, 'cy': 1.05 * radius, 'r': radius})],
        materials=[MaterialSpec('film', properties=_FILM, selection=['film'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings={'target_frequency': _DRUM[0]},
                             features=_features(['film'], 'film', {'bias_voltage': _DRUM_BIAS}, table))],
        meshes=[MeshSpec(kind=TRIANGLE_MESH, mode='uniform', dx=radius / 4)], solver_defaults=cpu_defaults(), study=modes)
    for bias, (frequency, q_factor, largest, _, _) in _SWITCH.items():
        study = StudySpec(type=NONLINEAR_VIBRATION_STUDY, settings={
            'sweep': 'drive', 'frequency': frequency, 'drive_max': largest, 'n_points': 2, 'third_harmonic': False})
        specs[f'switch at {bias:g} V'] = _strip(
            f'strip switched by its electrode at {bias:g} V', study, {'bias_voltage': bias, 'ac_voltage': 1.0},
            FeatureSpec(_TABLE, 'steady_states'), rayleigh_alpha=_FLAT_RATE / q_factor)
    frequency = _STRIP[6.0][0]
    specs['shaken'] = _strip(
        'strip shaken by its electrode', StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _TIME_PERIODS / frequency}),
        {'bias_voltage': 6.0, 'ac_voltage': _TIME_AC, 'time_function': f'sin({2.0 * math.pi * frequency!r}*t)'},
        FeatureSpec('energy', 'energy_monitor'), rayleigh_alpha=_DAMPING,
        settings={'time_integration': 'newmark', 'time_step': 1.0 / (frequency * _TIME_STEPS),
                  'initial_state': 'static_equilibrium'})
    # lighter film in front of a matched port: its one mode radiates
    length, width = 20e-6, 40e-6
    specs['radiating'] = ModelSpec(
        title='Self-test: biased film in front of a port', domain=DomainSpec(size_x=2.0 * length, size_y=width),
        geometry=[GeometrySpec(name, 'rectangle', {'x0': start, 'y0': 0.0, 'x1': start + length, 'y1': width})
                  for name, start in (('film', 0.0), ('guide', length))],
        materials=[MaterialSpec(name, selection=[name], properties={'tension': 2.0, 'areal_density': density})
                   for name, density in (('film', 1e-3), ('guide', 2.5e-4))],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings={'target_frequency': 4.2e5}, features=_features(
            ['x_lo', 'y_lo'], 'film', {'bias_voltage': 3.0}, FeatureSpec('half', 'symmetry', ['y_hi']),
            FeatureSpec('port', 'port', ['x_hi'], {'mode_count': 1}), table))],
        meshes=[MeshSpec(kind=TRIANGLE_MESH, mode='uniform', dx=0.5 * width)], solver_defaults=cpu_defaults(), study=modes)
    return specs


def _check(results):
    errors, tolerances = {}, {}
    references = [*((_strip_name(bias), *reference, _COEFFICIENT_TOLERANCE) for bias, reference in _STRIP.items()),
                  ('drum', *_DRUM, _DRUM_COEFFICIENT_TOLERANCE)]
    for name, frequency, coefficient, tolerance in references:
        table = results[name].result(_PHYSICS, _TABLE)
        row = dict(zip(table['columns'], table['rows'][0]))
        errors[f'{name}: frequency'] = abs(row['frequency'] / frequency - 1.0)
        tolerances[f'{name}: frequency'] = _FREQUENCY_TOLERANCE
        errors[f'{name}: coefficient'] = abs(row['amplitude_frequency_coefficient'] / coefficient - 1.0)
        tolerances[f'{name}: coefficient'] = tolerance
    for bias, (*_, references, tolerance) in _SWITCH.items():
        name = f'switch at {bias:g} V'
        table = results[name].result(_PHYSICS, _TABLE)
        errors[name] = max(abs(table[f'switch_{kind}_level'] / reference - 1.0)
                           for kind, reference in zip(('on', 'off'), references))
        tolerances[name] = tolerance
    gate = results['shaken'].result(_PHYSICS, _GATE)['series']
    energy = results['shaken'].result(_PHYSICS, 'energy')['series']
    field = 0.5 * np.asarray(gate['charge']) * np.asarray(gate['voltage'])
    stored = field + np.asarray(energy['total_energy']) + np.asarray(energy['dissipated_energy'])
    source = np.asarray(gate['source_work'])
    errors['source work'] = float(np.abs(stored - stored[0] - source).max() / np.abs(source).max())
    tolerances['source work'] = _BALANCE_TOLERANCE
    # the mirror image of a mode, -conj(omega): a row without duffing_k3, and no stop
    solver = results['radiating'].session.physics[_PHYSICS]
    (mass, stiffness, *_), = solver.duffing_rows()
    mode, = solver.eigen_solve.resonances
    solver.eigen_solve = replace(solver.eigen_solve, resonances=[
        replace(mode, omega=-np.conj(mode.omega), field=np.conj(mode.field))])
    (mirrored_mass, *rest), = solver.duffing_rows()
    right = math.isfinite(stiffness) and all(math.isnan(value) for value in rest)
    errors['mirror mode'] = abs(mirrored_mass / mass - 1.0) if right else math.inf
    tolerances['mirror mode'] = 1e-9
    return scaled_worst_result(errors, tolerances)


MEMBRANE_ELECTRODE_CASES = (
    SelfTestCase(
        'membrane_electrode_bias', 'Membrane: small and large vibrations under a bias, work of the voltage source',
        'A clamped strip (100 um, 2 N/m, E h = 12.5 kN/m) 1 um over an electrode at 6 and 8.5 V (pull-in 9.14 V) and a '
        f'round drum at {_DRUM_BIAS:g} V: frequency and amplitude_frequency_coefficient about the deflected film against '
        f'sine / Bessel series with harmonic balance to {_FREQUENCY_TOLERANCE:g} and {_COEFFICIENT_TOLERANCE:g} (drum '
        f'{_DRUM_COEFFICIENT_TOLERANCE:g}). nonlinear_vibration of the strip driven by an alternating voltage: the voltages that '
        'switch it on and off against the harmonic balance to 0.2 % at 6 V (stiffening) and 3 % at 8.5 V (softening). Time run of the strip from its equilibrium with an alternating voltage and '
        f'damping: int V dQ against the change of 1/2 C V^2, of the energy of the film and the loss to '
        f'{_BALANCE_TOLERANCE:g}. A mode of negative frequency in front of a port: a row without duffing_k3.',
        _specs, _check),
)
