"""Self-test heat_phase_change: the latent heat feature phase_change in transient heat. Run 'box': an insulated box
heated uniformly (no conduction), whose final temperature inverts the enthalpy exactly, H(T_end) = H(T0) + Q t / rho,
whatever the steps; run 'slab': a slab melting from a held face against the implicit-Euler enthalpy finite-volume
solution computed here by damped Newton (an independent algorithm for the same discrete equations)."""
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

HEAT_TYPE_NAME = 'heat'        # = definition.PHYSICS_TYPE_NAME (definition imports this module)
PHYSICS_NAME = 'heat'
START_T = 290.0                # K, T0: solid
MELT_T = 300.0                 # K, T_pc
INTERVAL = 2.0                 # K, dT
LATENT = 1e5                   # J/kg
DENSITY = 1000.0               # kg/m^3
CAPACITY = 1000.0              # J/(kg K)
CONDUCTIVITY = 2.0             # W/(m K)
# run 'box': 2 x 2 cells, Q such that H(T_end) - H(T0) = cp 10.5 K + L alpha(300.5 K) after BOX_STEPS steps
BOX = 1e-4                     # m
BOX_STEP = 0.05                # s
BOX_STEPS = 20
BOX_ENERGY = CAPACITY * 10.5 + LATENT * 0.84375   # J/kg: alpha(300.5) = 0.84375 (s = 0.75)
# run 'slab': SLAB_CELLS along x (2 across), x_lo held at HOT_T, the rest insulated
SLAB_CELL = 1e-4               # m
SLAB_CELLS = 14
HOT_T = 320.0                  # K: Stefan number cp (T_hot - T_pc) / L = 0.2
SLAB_STEP = 0.02               # s
SLAB_STEPS = 20                # 0.4 s: the front ~0.5 mm in
PROBE_CELLS = (2, 5, 8)        # probe cell indices along x: liquid, near the front, solid
TOLERANCE = 2e-5               # of the rise: float32 T (~3e-5 K near 300 K) over rises of 10-30 K; Newton to 1e-6 dT


def _fraction(temperature):
    """Liquid fraction (= solver.phase_fraction) of float64 numpy T."""
    s = np.clip((temperature - MELT_T) / INTERVAL + 0.5, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / INTERVAL


def _enthalpy(temperature):
    """H(T) - H(T0) per kg."""
    return CAPACITY * (temperature - START_T) + LATENT * (_fraction(temperature)[0] - _fraction(START_T)[0])


def _invert(energy):
    """T with _enthalpy(T) = energy (bisection: H is increasing)."""
    low, high = START_T + (energy - LATENT) / CAPACITY, START_T + energy / CAPACITY + 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _enthalpy(middle) < energy:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _transient(time_step):
    return {'T0': START_T, 'time_mode': 'transient', 'time_step': time_step}


def _phase_feature():
    return FeatureSpec('melting', 'phase_change', ['all'], {'T_pc': MELT_T, 'dT': INTERVAL, 'L': LATENT})


def _material():
    return MaterialSpec('wax', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': CAPACITY}, selection=['all'])


def _runs():
    power_density = DENSITY * BOX_ENERGY / (BOX_STEPS * BOX_STEP)
    box = with_exact_cg(ModelSpec(
        title='Self-test: uniformly heated box melting (enthalpy balance)',
        domain=DomainSpec(size_x=BOX, size_y=BOX), materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_transient(BOX_STEP), features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': power_density}), _phase_feature()])],
        mesh=MeshSpec(mode='uniform', dx=0.5 * BOX),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': BOX_STEPS * BOX_STEP}),
        derived_values=[DerivedValueSpec('T_mean', 'T', [], 'mean'),
                        DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')]))
    length = SLAB_CELLS * SLAB_CELL
    geometry = [GeometrySpec(f'probe_{cell}', 'point', {'x': (cell + 0.5) * SLAB_CELL, 'y': 0.5 * SLAB_CELL})
                for cell in PROBE_CELLS]
    features = [FeatureSpec('hot_wall', 'temperature', ['x_lo'], {'temperature': HOT_T}), _phase_feature()]
    features += [FeatureSpec(f'probe_{cell}', 'temperature_probe', [f'probe_{cell}']) for cell in PROBE_CELLS]
    slab = with_exact_cg(ModelSpec(
        title='Self-test: slab melting from a held face (enthalpy finite volumes)',
        domain=DomainSpec(size_x=length, size_y=2.0 * SLAB_CELL), geometry=geometry, materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings=_transient(SLAB_STEP), features=features)],
        mesh=MeshSpec(mode='uniform', dx=SLAB_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': SLAB_STEPS * SLAB_STEP}),
        derived_values=[DerivedValueSpec('fraction_mean', 'phase_indicator', [], 'mean')]))
    return {'box': box, 'slab': slab}


def _slab_reference():
    """Cell T [K] after SLAB_STEPS implicit-Euler steps of rho dx (H(T) - H(T^n)) / dt + conduction = 0 per unit
    cross-section (x_lo face 2 k / dx to HOT_T), each step by Newton with backtracking on |F| to 1e-12 rho dx L / dt."""
    count = SLAB_CELLS
    conductance = CONDUCTIVITY / SLAB_CELL
    laplacian = np.zeros((count, count))
    lower = np.arange(count - 1)
    laplacian[lower, lower] += conductance
    laplacian[lower + 1, lower + 1] += conductance
    laplacian[lower, lower + 1] -= conductance
    laplacian[lower + 1, lower] -= conductance
    laplacian[0, 0] += 2.0 * conductance
    drive = np.zeros(count)
    drive[0] = 2.0 * conductance * HOT_T
    storage = DENSITY * SLAB_CELL / SLAB_STEP
    temperature = np.full(count, START_T)
    for _ in range(SLAB_STEPS):
        start_energy = _enthalpy(temperature)

        def residual(values, start_energy=start_energy):
            return storage * (_enthalpy(values) - start_energy) + laplacian @ values - drive

        current = temperature.copy()
        value = residual(current)
        for _ in range(200):
            if float(np.max(np.abs(value))) <= 1e-12 * storage * LATENT:
                break
            jacobian = laplacian + np.diag(storage * (CAPACITY + LATENT * _fraction(current)[1]))
            step = np.linalg.solve(jacobian, -value)
            scale, norm = 1.0, float(np.linalg.norm(value))
            while True:
                trial = current + scale * step
                trial_value = residual(trial)
                if float(np.linalg.norm(trial_value)) < norm or scale < 1e-6:
                    break
                scale *= 0.5
            current, value = trial, trial_value
        else:
            raise RuntimeError('heat_phase_change reference: Newton did not converge')
        temperature = current
    return temperature


def _check(results_by_name):
    """Box: T_end and the mean phase indicator against the exact enthalpy inversion; slab: the probes and the mean
    phase indicator against _slab_reference. error = the largest deviation / its scale (K over the rise, fraction
    over 1)."""
    errors, details = {}, {}
    box = results_by_name['box'].summary()['derived']
    expected_box = _invert(BOX_ENERGY)
    errors['box_T'] = abs(float(box['T_mean']) - expected_box) / (expected_box - START_T)
    errors['box_fraction'] = abs(float(box['fraction_mean']) - float(_fraction(expected_box)[0]))
    details['box'] = {'T_end_K': float(box['T_mean']), 'expected_K': expected_box,
                      'fraction': float(box['fraction_mean']), 'expected_fraction': float(_fraction(expected_box)[0])}
    slab_results = results_by_name['slab']
    reference = _slab_reference()
    for cell in PROBE_CELLS:
        values = np.asarray(slab_results.result(PHYSICS_NAME, f'probe_{cell}')['values'], dtype=np.float64)
        measured = float(values[-1]) if values.size else math.nan
        errors[f'slab_probe_{cell}'] = abs(measured - float(reference[cell])) / (HOT_T - START_T)
        details[f'slab_probe_{cell}'] = {'measured_K': measured, 'expected_K': float(reference[cell])}
    fraction = float(slab_results.summary()['derived']['fraction_mean'])
    expected_fraction = float(np.mean(_fraction(reference)[0]))
    errors['slab_fraction'] = abs(fraction - expected_fraction)
    details['slab_fraction'] = {'measured': fraction, 'expected': expected_fraction}
    finite = all(math.isfinite(value) for value in errors.values())
    error = max(errors.values()) if finite else math.inf
    return {'measured': float(box['T_mean']), 'expected': expected_box, 'error': error, 'tolerance': TOLERANCE,
            'details': {'errors': errors, **details}}


PHASE_CHANGE_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_phase_change', label='Heat: latent heat of melting (enthalpy method)',
        description=('Transient heat with phase_change (T_pc = '
                     f'{MELT_T:g} K, dT = {INTERVAL:g} K, L = {LATENT:g} J/kg, rho = {DENSITY:g}, cp = {CAPACITY:g}, '
                     f'T0 = {START_T:g} K). Run box: an insulated {BOX * 1e6:g} um box, uniform Q for {BOX_STEPS} '
                     f'steps of {BOX_STEP:g} s: no conduction, so every enthalpy-conserving step gives '
                     'T_end = H^-1(H(T0) + '
                     'Q t / rho) exactly (300.5 K, liquid fraction 0.84375). Run slab: '
                     f'{SLAB_CELLS} cells of {SLAB_CELL * 1e6:g} um, x_lo held at {HOT_T:g} K, '
                     f'{SLAB_STEPS} steps of {SLAB_STEP:g} s, against the same implicit-Euler enthalpy finite volumes '
                     'solved by damped Newton in the check (probes at cells '
                     f'{", ".join(str(cell) for cell in PROBE_CELLS)} and the mean phase_indicator). error = the '
                     f'largest deviation over the rise (fractions absolute); tolerance {TOLERANCE:g}.'),
        specs=_runs, check=_check),
)
