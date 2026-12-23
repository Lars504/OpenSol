"""Self-tests of electromigration against closed forms: a closed line under a uniform current (transient series and
steady state on triangles, axisymmetric triangles and tetrahedra), the relaxation of a stressed line towards a void at
one end and a void that opens at a critical stress. The material constants are made up for the tests, no data. The
couplings are tested in coupling/selftests_migration.py."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_MIGRATION = 'migration'
_TYPE = 'electromigration'   # = definition.TYPE_NAME (not imported)
_METAL = {'atom_diffusivity': 1e-8, 'atom_diffusion_energy': 0.9, 'atomic_volume': 1.2e-29, 'migration_modulus': 2.8e10,
          'effective_charge_number': 1.0}
_T, _RESISTIVITY, _DENSITY = 573.15, 4e-8, 1e10        # K, Ohm m, A/m^2
_LENGTH = 4e-5                                          # m
_START = 5e7                                            # Pa
_ODD = 2.0 * np.arange(200) + 1.0


def _constants() -> tuple:
    """(kappa [m^2/s], F [Pa/m]) of the float32 constants: kappa = D B Omega / (k T), F = e Z* rho j / Omega."""
    values = {name: float32_value(value) for name, value in _METAL.items()}
    thermal = K_B * _T
    diffusivity = values['atom_diffusivity'] * math.exp(-values['atom_diffusion_energy'] * ELEMENTARY_CHARGE / thermal)
    kappa = diffusivity * values['migration_modulus'] * values['atomic_volume'] / thermal
    return kappa, (ELEMENTARY_CHARGE * values['effective_charge_number'] * _RESISTIVITY * _DENSITY
                   / values['atomic_volume'])


def _spec(run, size, cell, settings, features, study, geometry=(), derived=()):
    mesh = MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if len(size) == 3 else TRIANGLE_MESH, mode='uniform', dx=cell,
                    mesher='builtin')
    return with_exact_cg(ModelSpec(
        title=f'Self-test: electromigration ({run})',
        domain=DomainSpec(**{f'size_{axis}': size[axis] for axis in size}),
        geometry=list(geometry), materials=[MaterialSpec('metal', selection=['all'], properties=dict(_METAL))],
        physics=[PhysicsSpec(_MIGRATION, _TYPE, settings={'temperature': _T, **settings}, features=list(features))],
        meshes=[mesh], derived_values=[DerivedValueSpec(name, f'{_MIGRATION}_{name}', [], 'expression')
                                       for name in derived],
        solver_defaults=cpu_defaults(), study=study), (_MIGRATION,))


def _wind(axis):
    return {'current_source': 'uniform', f'current_density_{axis}': _DENSITY, 'resistivity': _RESISTIVITY}


def _steps(count, step):
    return {'time_step': step}, StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': count * step})


def _column(results, feature, name) -> np.ndarray:
    return np.asarray(results.result(_MIGRATION, feature)[name], dtype=np.float64)


def _blocked(position, fourier):
    """sigma / (F L) at x = position L of a closed line, F along x, started without stress; fourier = kappa t / L^2."""
    decay = np.exp(-np.outer(np.atleast_1d(fourier), (_ODD * math.pi) ** 2))
    return position - 0.5 + decay @ (4.0 / (_ODD * math.pi) ** 2 * np.cos(_ODD * math.pi * position))


# ---- migration_blocked_line: a closed line, uniform current along the line ----
_LINE_CELL = _LENGTH / 40.0
_LINE_STEPS, _LINE_FOURIER = 100, 0.2                   # kappa t / L^2 at the end
_LINE_FIRST = 20                                        # first compared step
_PROBE = 0.75                                           # x / L of the probe
_LINE_TOLERANCE = 3e-3                                  # of F L / 2; estimated 5e-4 (space), not calibrated
_STEADY_CELL = _LENGTH / 8.0
_STEADY_RUNS = {'triangles': 'x', 'axisymmetric': 'y', 'tetrahedra': 'z'}   # run -> axis of the line
_EXACT_TOLERANCE = 1e-6                                 # linear in space: float32 constants, solver tolerance
_CONSERVED_TOLERANCE = 1e-9                             # round-off and the residual of the exact_cg node


def _line_spec():
    kappa, _ = _constants()
    settings, study = _steps(_LINE_STEPS, _LINE_FOURIER / _LINE_STEPS * _LENGTH ** 2 / kappa)
    return _spec('closed line', {'x': _LENGTH, 'y': 2.0 * _LINE_CELL}, _LINE_CELL, {**_wind('x'), **settings},
                 [FeatureSpec('metal', 'metal_stress', ['all']), FeatureSpec('inside', 'stress_probe', ['p'])], study,
                 geometry=[GeometrySpec('p', 'point', {'x': _PROBE * _LENGTH, 'y': _LINE_CELL})])


def _steady_spec(run):
    axis = _STEADY_RUNS[run]
    size = {other: _LENGTH if other == axis else _STEADY_CELL for other in ('xyz' if axis == 'z' else 'xy')}
    settings = {**_wind(axis), 'initial_stress': _START,
                **({'geometry': 'axisymmetric'} if run == 'axisymmetric' else {})}
    return _spec(f'steady line, {run}', size, _STEADY_CELL, settings, [FeatureSpec('metal', 'metal_stress', ['all'])],
                 StudySpec(type=STATIONARY_STUDY))


def _check_line(results_by_name):
    """Transient: _blocked at both ends and the probe, mean 0. Steady: sigma_0 -+ e Z* rho j L / (2 Omega) at the ends,
    tension where the current flows to, mean sigma_0."""
    checks = SubChecks()
    kappa, drive = _constants()
    half = 0.5 * drive * _LENGTH
    results = results_by_name['transient']
    times = _column(results, 'metal', 't')
    checks.add('samples', len(times) == _LINE_STEPS + 1, value=len(times))
    fourier = kappa * times[_LINE_FIRST:] / _LENGTH ** 2
    for feature, column, position in (('metal', 'values', 1.0), ('metal', 'smallest', 0.0),
                                      ('inside', 'values', _PROBE)):
        values = _column(results, feature, column)[_LINE_FIRST:]
        checks.add_error(f'transient_at_{position:g}',
                         float(np.max(np.abs(values / half - 2.0 * _blocked(position, fourier)))), _LINE_TOLERANCE,
                         final=float(values[-1]))
    checks.add_error('transient_mean', float(np.max(np.abs(_column(results, 'metal', 'mean')))) / half,
                     _CONSERVED_TOLERANCE)
    for run, axis in _STEADY_RUNS.items():
        results = results_by_name[run]
        checks.add_relative(f'{run}_cathode_end', _column(results, 'metal', 'values')[-1], _START + half,
                            _EXACT_TOLERANCE)
        checks.add_relative(f'{run}_anode_end', _column(results, 'metal', 'smallest')[-1], _START - half,
                            _EXACT_TOLERANCE)
        checks.add_relative(f'{run}_mean', _column(results, 'metal', 'mean')[-1], _START, _CONSERVED_TOLERANCE)
        checks.add_relative(f'{run}_place', _column(results, 'metal', axis)[-1], _LENGTH, _EXACT_TOLERANCE)
    return checks.result(half_difference=half)


# ---- migration_void: a void at the end x_hi ----
_RELAX_STEPS, _RELAX_FOURIER = 100, 0.5
_RELAX_FIRST = 20
_RELAX_TOLERANCE = 3e-3                                 # of the start stress / the final volume; not calibrated
_VOID_CELL = _LENGTH / 20.0
_VOID_STEPS, _VOID_FOURIER = 400, 4.0                   # the rest of the relaxation at the end: about 5e-5
_VOID_OPENS = 0.103                                     # kappa t / L^2 at which the critical stress is reached
_OPENS_TOLERANCE = 1e-2                                 # of that time: ten steps, linear in the step; not calibrated
_VOID_TOLERANCE = 3e-4
_LINER = 1e6                                            # Ohm/m


def _relax_spec():
    kappa, _ = _constants()
    settings, study = _steps(_RELAX_STEPS, _RELAX_FOURIER / _RELAX_STEPS * _LENGTH ** 2 / kappa)
    return _spec('stressed line with a void', {'x': _LENGTH, 'y': _LINE_CELL}, _LINE_CELL,
                 {'initial_stress': _START, **settings},
                 [FeatureSpec('void', 'void_surface', ['x_hi']), FeatureSpec('metal', 'metal_stress', ['all'])], study,
                 derived=('total_void_volume',))


def _critical() -> float:
    return _constants()[1] * _LENGTH * float(_blocked(1.0, _VOID_OPENS)[0])


def _void_spec():
    kappa, _ = _constants()
    settings, study = _steps(_VOID_STEPS, _VOID_FOURIER / _VOID_STEPS * _LENGTH ** 2 / kappa)
    return _spec('void at a critical stress', {'x': _LENGTH, 'y': _VOID_CELL}, _VOID_CELL, {**_wind('x'), **settings},
                 [FeatureSpec('void', 'void_surface', ['x_hi'], {
                     'critical_stress': _critical(), 'void_cross_section': _VOID_CELL, 'void_resistance': _LINER}),
                  FeatureSpec('metal', 'metal_stress', ['all'], {'critical_stress': _critical()})], study,
                 derived=('total_void_volume',))


def _check_void(results_by_name):
    """Relaxation: with e_n = exp(-(2n+1)^2 pi^2 kappa t / (4 L^2)) the closed end has sigma_0 sum 4 (-1)^n /
    ((2n+1) pi) e_n and the void sigma_0 L H / B (1 - sum 8 / ((2n+1)^2 pi^2) e_n). Critical stress: opening time of the
    closed line's series, then sigma = F (x - L) and the volume F L^2 H / (2 B)."""
    checks = SubChecks()
    kappa, drive = _constants()
    modulus = float32_value(_METAL['migration_modulus'])
    results = results_by_name['relaxation']
    fourier = kappa * _column(results, 'metal', 't')[_RELAX_FIRST:] / _LENGTH ** 2
    decay = np.exp(-np.outer(fourier, (0.5 * _ODD * math.pi) ** 2))
    full = _START * _LENGTH * _LINE_CELL / modulus
    signs = (-1.0) ** np.arange(_ODD.size)
    for name, feature, scale, expected in (
            ('closed_end', 'metal', _START, decay @ (4.0 * signs / (_ODD * math.pi))),
            ('void_volume', 'void', full, 1.0 - decay @ (8.0 / (_ODD * math.pi) ** 2))):
        values = _column(results, feature, 'values')[_RELAX_FIRST:] / scale
        checks.add_error(f'relaxation_{name}', float(np.max(np.abs(values - expected))), _RELAX_TOLERANCE,
                         final=float(values[-1]))
    results_critical = results_by_name['critical']
    for run, found in (('relaxation', results), ('critical', results_critical)):   # reactions against the stress lost
        checks.add_relative(f'{run}_atoms_conserved', _column(found, 'void', 'values')[-1],
                            float(found.summary()['derived']['total_void_volume']), _CONSERVED_TOLERANCE)
    opens = _VOID_OPENS * _LENGTH ** 2 / kappa
    void, metal = (results_critical.result(_MIGRATION, name) for name in ('void', 'metal'))
    checks.add_relative('opening_time', float(void['nucleation_time']), opens, _OPENS_TOLERANCE)
    checks.add_relative('critical_time', float(metal['reached_time']), float(void['nucleation_time']),
                        _CONSERVED_TOLERANCE)
    checks.add_relative('critical_place', float(metal['reached_x']), _LENGTH, _EXACT_TOLERANCE)
    volume = 0.5 * drive * _LENGTH ** 2 * _VOID_CELL / modulus
    checks.add_relative('final_volume', _column(results_critical, 'void', 'values')[-1], volume, _VOID_TOLERANCE)
    checks.add_relative('final_anode_end', _column(results_critical, 'metal', 'smallest')[-1], -drive * _LENGTH,
                        _VOID_TOLERANCE)
    checks.add_relative('resistance_rise', _column(results_critical, 'void', 'resistance_rise')[-1],
                        volume / _VOID_CELL * _LINER, _VOID_TOLERANCE)
    return checks.result(critical_stress=_critical())


MIGRATION_CASES = (
    SelfTestCase(
        name='migration_blocked_line', label='Electromigration: closed line under current',
        description=('electromigration of a line closed at both ends with a uniform current density: stress at both '
                     'ends and inside over time against the Fourier series (triangles, tolerance '
                     f'{_LINE_TOLERANCE:g}, not calibrated); steady state on triangles, axisymmetric triangles and '
                     'tetrahedra: +-e Z* rho j L / (2 Omega) about the start stress, tension at the end the current '
                     'flows to, mean stress kept.'),
        specs=lambda: {'transient': _line_spec(), **{run: _steady_spec(run) for run in _STEADY_RUNS}},
        check=_check_line),
    SelfTestCase(
        name='migration_void', label='Electromigration: relaxation and growth of a void',
        description=('electromigration (triangles): a stressed line without current relaxes towards a void at one end '
                     '(stress of the closed end and void volume against the Fourier series); under current the end '
                     'opens at a critical stress (time of the closed line, then final volume and stress). The volume '
                     'from the reactions equals that from the stress. Tolerances reasoned, not calibrated.'),
        specs=lambda: {'relaxation': _relax_spec(), 'critical': _void_spec()}, check=_check_void),
)
