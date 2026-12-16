"""Self-tests of saturating materials in the time-harmonic magnetic types (ac_nonlinear, setting ac_nonlinearity): the
curve functions on their own against brute-force quadrature (no run); the 'effective_curve' fixed point in the
current-driven 1D layout of selftests (H imposed in the iron by Ampere's law, so the iron must carry the fundamental
B1(H0) of its curve) on the tensor grid and on triangles, J_s and B-H table; and 'small_signal' about a uniform static
bias (magnetostatics on triangles, magnetostatics_3d on tetrahedra) under a uniform applied alternating field, whose
energy is (1/4) b . nu_d b x volume with the differential tensor of the bias. Specs built fresh; registered by
definition_ac (AC_NONLINEAR_CASES) and definition_ac3d (AC_NONLINEAR_3D_CASES)."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

_AC_TYPE = 'magnetic_fields_ac'           # = definition_ac.MAGNETIC_AC_TYPE_NAME (not imported)
_AC_3D_TYPE = 'magnetic_fields_ac_3d'     # = definition_ac3d.MAGNETIC_AC_3D_TYPE_NAME (not imported)
_STATIC_TYPE = 'magnetostatics'
_STATIC_3D_TYPE = 'magnetostatics_3d'
_AC = 'ac'
_STATIC = 'static'
_FREQUENCY = 50.0                         # Hz (no conductor: any frequency)

# the test iron of selftests (Frohlich-Kennelly, a = mu0 (mu - 1) / J_s = 1.255e-3 m/A)
_PERMEABILITY = 1000.0
_POLARIZATION = 1.0                       # T
_SLOPE = MU0 * (_PERMEABILITY - 1.0) / _POLARIZATION
_TABLE = ((100.0, 0.5), (300.0, 1.0), (1000.0, 1.4), (5000.0, 1.7))   # A/m, T: bh_curve rows (origin prepended)
_QUADRATURE_POINTS = 200000               # midpoint rule over a quarter period: error ~1e-11 (kinks: ~1e-10)


# ---- independent references ----
def _quadrature_fundamental(flux_of_field, amplitude) -> float:
    """B1 = (4 / pi) int_0^(pi/2) B(H0 sin t) sin t dt by the midpoint rule (the curve's own B(H))."""
    angles = (np.arange(_QUADRATURE_POINTS) + 0.5) * (0.5 * math.pi / _QUADRATURE_POINTS)
    sines = np.sin(angles)
    step = 0.5 * math.pi / _QUADRATURE_POINTS
    return float((4.0 / math.pi) * step * np.sum(flux_of_field(amplitude * sines) * sines))


def _frohlich(field):
    field = np.asarray(field, dtype=np.float64)
    return MU0 * field + _POLARIZATION * _SLOPE * field / (1.0 + _SLOPE * field)


def _table(field):
    """Piecewise-linear table from the origin, B_n + mu0 (H - H_n) beyond the last row."""
    field = np.asarray(field, dtype=np.float64)
    nodes_h = np.array([0.0, *(row[0] for row in _TABLE)])
    nodes_b = np.array([0.0, *(row[1] for row in _TABLE)])
    return np.where(field <= nodes_h[-1], np.interp(field, nodes_h, nodes_b),
                    nodes_b[-1] + MU0 * (field - nodes_h[-1]))


def _frohlich_field(flux) -> float:
    """H of B on the Frohlich-Kennelly curve: the root of mu0 a H^2 + (mu0 + J_s a - a B) H - B = 0."""
    linear = MU0 + _POLARIZATION * _SLOPE - _SLOPE * flux
    return (-linear + math.sqrt(linear * linear + 4.0 * MU0 * _SLOPE * flux)) / (2.0 * MU0 * _SLOPE)


def _tensor_terms(field):
    """(nu_perp = H / B, nu_par = dH / dB) [m/H] of the Frohlich-Kennelly curve at H."""
    flux = float(_frohlich(field))
    return field / flux, 1.0 / (MU0 + _POLARIZATION * _SLOPE / (1.0 + _SLOPE * field) ** 2)


def _small_signal_energy_density(perpendicular, parallel, direction, field):
    """(1/4) b . nu_d b, nu_d = nu_perp I + (nu_par - nu_perp) e e^T (b real)."""
    direction = np.asarray(direction, dtype=np.float64)
    field = np.asarray(field, dtype=np.float64)
    return 0.25 * (perpendicular * float(field @ field) + (parallel - perpendicular) * float(direction @ field) ** 2)


# ---- ac_nonlinear_curves (no model run) ----
_FUNDAMENTAL_ARGUMENTS = (1e-4, 5e-3, 0.0099, 0.0101, 0.5, 0.999, 1.0, 1.001, 3.0, 100.0, 1e5)   # x = a H0
_PEAKS = (1e-6, 0.3, 0.9, 1.5, 3.0)       # T
_TABLE_AMPLITUDES = (50.0, 100.0, 250.0, 2000.0, 5000.0, 2e4)   # A/m: below, on, between and beyond the rows
_TABLE_PEAKS = (0.1, 0.6, 1.2, 1.6, 1.9)  # T
_CURVE_TOLERANCE = 1e-8                   # closed forms and per-segment integrals against the quadrature
_INVERSE_TOLERANCE = 1e-10                # bisection to ~1e-14 in ln H0
_TABLE_INVERSE_TOLERANCE = 1e-5           # log-log interpolation on TABLE_POINTS H0 values
_DIRECTIONS = ((0.6, 0.8), (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0))


def _check_curves(results_by_name):
    """frohlich_fundamental and table_flux against the midpoint quadrature of the curve, the 4 / pi limit,
    frohlich_effective_reluctivity and EffectiveTable as inverses of the fundamental, reluctivity_pairs along and
    across the bias direction (2D and 3D)."""
    from .ac_nonlinear import (EffectiveTable, frohlich_effective_reluctivity, frohlich_flux, frohlich_fundamental,
                               reluctivity_pairs, table_flux)
    from .saturation import bh_curve
    checks = SubChecks()
    for x in _FUNDAMENTAL_ARGUMENTS:
        field = x / _SLOPE
        expected = (_quadrature_fundamental(_frohlich, field) - MU0 * field) / _POLARIZATION
        checks.add_relative(f'fundamental_{x:g}', float(frohlich_fundamental(np.array([x]))[0]), expected,
                            _CURVE_TOLERANCE)
    checks.add_relative('fundamental_limit', float(frohlich_fundamental(np.array([1e9]))[0]), 4.0 / math.pi, 1e-8)
    peaks = np.array(_PEAKS)
    reluctivity = frohlich_effective_reluctivity(peaks, np.full(peaks.size, _PERMEABILITY),
                                                 np.full(peaks.size, _POLARIZATION))
    flux = frohlich_flux(reluctivity * peaks, np.full(peaks.size, _PERMEABILITY), np.full(peaks.size, _POLARIZATION))
    for peak, value in zip(_PEAKS, flux):
        checks.add_relative(f'effective_inverse_{peak:g}', float(value), peak, _INVERSE_TOLERANCE)
    checks.add_relative('effective_initial', float(frohlich_effective_reluctivity(
        np.array([0.0]), np.array([_PERMEABILITY]), np.array([_POLARIZATION]))[0]), 1.0 / (MU0 * _PERMEABILITY), 1e-12)
    curve = bh_curve(_TABLE, np)
    for amplitude in _TABLE_AMPLITUDES:
        checks.add_relative(f'table_fundamental_{amplitude:g}', float(table_flux(np.array([amplitude]), curve)[0]),
                            _quadrature_fundamental(_table, amplitude), _CURVE_TOLERANCE)
    table = EffectiveTable(curve)
    targets = np.array(_TABLE_PEAKS)
    recovered = table_flux(table.reluctivity(targets) * targets, curve)
    for peak, value in zip(_TABLE_PEAKS, recovered):
        checks.add_relative(f'table_inverse_{peak:g}', float(value), peak, _TABLE_INVERSE_TOLERANCE)
    secant, differential = 2.0, 5.0
    for direction in _DIRECTIONS:
        e = np.array(direction)
        pairs = reluctivity_pairs(e[None, :] * 0.7, np.array([secant]), np.array([differential]))[0]
        dimension = e.size
        tensor = np.diag(pairs[:dimension])
        for index, (a, b) in enumerate(((0, 1),) if dimension == 2 else ((0, 1), (0, 2), (1, 2))):
            tensor[a, b] = tensor[b, a] = pairs[dimension + index]
        across = np.cross(e, [0.0, 0.0, 1.0]) if dimension == 3 else np.array([-e[1], e[0]])
        across = across / np.linalg.norm(across)
        checks.add_relative(f'pairs_{dimension}d_along', float(e @ tensor @ e), differential, 1e-12)
        checks.add_relative(f'pairs_{dimension}d_across', float(across @ tensor @ across), secant, 1e-12)
        checks.add_error(f'pairs_{dimension}d_mixed', abs(float(across @ tensor @ e)), 1e-12)
    return checks.result()


# ---- magnetic_ac_effective_curve: current-driven 1D layout (tensor grid, triangles; J_s and table) ----
_LENGTH, _WIDTH = 1e-3, 1e-4              # m (the selftests 1D layout)
_CORE = (0.0, 0.4e-3)                     # m: iron left of the band
_BAND = (0.4e-3, 0.6e-3)                  # m: current sheet (air)
_CELL = 1e-5                              # m, tensor cells
_ELEMENT = 2.5e-5                         # m, triangles (P2: the 1D field is in the space)
_DENSITY = 1e7                            # A/m^2: H0 = J x 0.2 mm = 2000 A/m in the iron (a H0 = 2.5: saturated)
_IMPOSED_FIELD = _DENSITY * (_BAND[1] - _BAND[0])
_PROBE = (0.205e-3, 0.045e-3)             # m: inside the iron, off the cell and element edges
_EFFECTIVE_SETTINGS = {'ac_nonlinearity': 'effective_curve', 'nonlinear_tolerance': 1e-10,
                       'nonlinear_max_iterations': 200, 'nonlinear_relaxation': 0.3}
_EFFECTIVE_TOLERANCE = 1e-5               # float32 fields and the 1e-10 loop stop; the 1D discrete flux is exact


def _rectangle(name, x0, x1, height=_WIDTH):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': height})


def _effective_spec(grid, tabulated):
    """J in the band (air), iron in the core, insulation x_lo, symmetry x_hi and y faces: H = -J x band width left of
    the band whatever nu (Ampere), so the iron's peak B is the fundamental B1(H0)."""
    properties = ({'bh_curve': [list(row) for row in _TABLE]} if tabulated
                  else {'mu_dc': _PERMEABILITY, 'saturation_polarization': _POLARIZATION})
    mesh = {'mesh': MeshSpec(mode='uniform', dx=_CELL)} if grid == 'tensor' else {
        'meshes': [MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        'solver_defaults': SolverDefaultsSpec(backend='cpu')}
    settings = dict(_EFFECTIVE_SETTINGS, frequency=_FREQUENCY)
    if grid != 'tensor':
        settings['discretization'] = 'quadratic'
    return ModelSpec(
        title=('Self-test: effective permeability of a current-driven core '
               f"({grid}{', B-H table' if tabulated else ''})"),
        domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH),
        geometry=[_rectangle('core', *_CORE), _rectangle('band', *_BAND),
                  GeometrySpec('probe_point', 'point', {'x': _PROBE[0], 'y': _PROBE[1]})],
        materials=[MaterialSpec('iron', properties=properties, selection=['core'])],
        physics=[PhysicsSpec(_AC, _AC_TYPE, settings=settings, features=[
            FeatureSpec('wall', 'magnetic_insulation', ['x_lo']),
            FeatureSpec('mirror', 'symmetry', ['x_hi', 'y_lo', 'y_hi']),
            FeatureSpec('sheet', 'current_source', ['band'], {'density': _DENSITY})])],
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('B_core', 'B_abs', [], 'at', point='probe_point')], **mesh)


def _effective_specs():
    return {'tensor': _effective_spec('tensor', False), 'triangles': _effective_spec('triangles', False),
            'table': _effective_spec('triangles', True)}


def _check_effective(results_by_name):
    """|B| at the iron centre against B1(H0) of the J_s curve (tensor, triangles) and of the table: the midpoint
    quadrature of the fundamental at H0 = J x band width."""
    checks = SubChecks()
    expected = {'tensor': _quadrature_fundamental(_frohlich, _IMPOSED_FIELD),
                'triangles': _quadrature_fundamental(_frohlich, _IMPOSED_FIELD),
                'table': _quadrature_fundamental(_table, _IMPOSED_FIELD)}
    for run, results in results_by_name.items():
        measured = float(results.summary()['derived']['B_core'])
        checks.add_relative(run, measured, expected[run], _EFFECTIVE_TOLERANCE)
    return checks.result(expected=expected, imposed_field=_IMPOSED_FIELD)


# ---- magnetic_ac_small_signal: uniform bias, uniform applied alternating field ----
_SIZE_2D = (1e-3, 0.5e-3)                 # m
_BIAS_2D = 0.8                            # T, along _BIAS_ANGLE (flux imposed: B0 exactly)
_BIAS_ANGLE = math.radians(30.0)
_SIGNAL_2D = (1e-3, 1e-3)                 # T, applied alternating b (both tensor axes and the cross term)
_SMALL_TOLERANCE = 1e-6                   # uniform fields in the P2 space, float64 energy
_STATIC_SETTINGS = {'nonlinear_tolerance': 1e-10, 'nonlinear_max_iterations': 50}


def _small_signal_2d_spec():
    """magnetostatics 'static' (iron everywhere, applied B0) and magnetic_fields_ac 'ac' (small_signal about it,
    applied b) on one triangle mesh; derived W = ac_energy."""
    iron = MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY, 'saturation_polarization': _POLARIZATION},
                        selection=['all'])
    bias = (_BIAS_2D * math.cos(_BIAS_ANGLE), _BIAS_2D * math.sin(_BIAS_ANGLE))
    return ModelSpec(
        title='Self-test: small-signal AC field about a saturated static bias (triangles)',
        domain=DomainSpec(size_x=_SIZE_2D[0], size_y=_SIZE_2D[1]), materials=[iron],
        physics=[PhysicsSpec(_STATIC, _STATIC_TYPE, settings=dict(_STATIC_SETTINGS, discretization='quadratic'),
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': bias[0], 'B_y': bias[1]})]),
                 PhysicsSpec(_AC, _AC_TYPE, settings={'frequency': _FREQUENCY, 'discretization': 'quadratic',
                                                      'ac_nonlinearity': 'small_signal', 'bias_physics': _STATIC},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': _SIGNAL_2D[0], 'B_y': _SIGNAL_2D[1]})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=1e-4)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('W', f'{_AC}_energy', [], GLOBAL_DERIVED_OPERATION)])


def _check_small_signal_2d(results_by_name):
    """W [J/m] = (1/4) b . nu_d(B0) b x area, nu_d from H(B0) of the curve (closed-form root) and its slope."""
    field = _frohlich_field(_BIAS_2D)
    perpendicular, parallel = _tensor_terms(field)
    direction = (math.cos(_BIAS_ANGLE), math.sin(_BIAS_ANGLE))
    expected = _small_signal_energy_density(perpendicular, parallel, direction, _SIGNAL_2D) * math.prod(_SIZE_2D)
    checks = SubChecks()
    checks.add_relative('energy', float(results_by_name['run'].summary()['derived']['W']), expected, _SMALL_TOLERANCE)
    return checks.result(expected=expected, nu_perp=perpendicular, nu_par=parallel)


_SIZE_3D = 2e-3                           # m, cube of 1 mm Kuhn cubes
_BIAS_3D = (1e-3 / 3.0, 2e-3 / 3.0, 2e-3 / 3.0)   # T applied: H0 = |B| / mu0 = 796 A/m held by u = mu0 phi_m
_SIGNAL_3D = (1e-3, 0.0, 1e-3)            # T, applied alternating b
_GAUGE = 1e-9                             # gauge_regularization: x mu_r ~ 500 in the iron, still ~5e-7 relative
_SMALL_3D_TOLERANCE = 1e-4                # the gauge regularisation of the edge solve and float32 fields


def _small_signal_3d_spec():
    """magnetostatics_3d 'static' (iron everywhere, applied field: H0 held) and magnetic_fields_ac_3d 'ac'
    (small_signal, applied b) on one tetrahedron mesh; derived W = ac_energy and the bias |B| at the centre."""
    iron = MaterialSpec('iron', properties={'mu_dc': _PERMEABILITY, 'saturation_polarization': _POLARIZATION},
                        selection=['all'])
    centre = 0.5 * _SIZE_3D
    return ModelSpec(
        title='Self-test: small-signal AC field about a saturated static bias (tetrahedra)',
        domain=DomainSpec(size_x=_SIZE_3D, size_y=_SIZE_3D, size_z=_SIZE_3D), materials=[iron],
        geometry=[GeometrySpec('centre_point', 'point', {'x': centre, 'y': centre, 'z': centre})],
        physics=[PhysicsSpec(_STATIC, _STATIC_3D_TYPE, settings=dict(_STATIC_SETTINGS, discretization='linear'),
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   dict(zip(('B_x', 'B_y', 'B_z'), _BIAS_3D)))]),
                 PhysicsSpec(_AC, _AC_3D_TYPE, settings={'frequency': _FREQUENCY, 'discretization': 'linear',
                                                         'gauge_regularization': _GAUGE,
                                                         'ac_nonlinearity': 'small_signal', 'bias_physics': _STATIC},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   dict(zip(('B_x', 'B_y', 'B_z'), _SIGNAL_3D)))])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=1e-3, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('W', f'{_AC}_energy', [], GLOBAL_DERIVED_OPERATION),
                        DerivedValueSpec('B_bias', f'{_STATIC}_B_abs', [], 'at', point='centre_point')])


def _check_small_signal_3d(results_by_name):
    """The bias |B0| = B(H0) of the curve, H0 = |B_applied| / mu0; W [J] = (1/4) b . nu_d(H0) b x volume."""
    field = math.sqrt(sum(value * value for value in _BIAS_3D)) / MU0
    perpendicular, parallel = _tensor_terms(field)
    magnitude = math.sqrt(sum(value * value for value in _BIAS_3D))
    direction = tuple(value / magnitude for value in _BIAS_3D)
    expected = _small_signal_energy_density(perpendicular, parallel, direction, _SIGNAL_3D) * _SIZE_3D ** 3
    derived = results_by_name['run'].summary()['derived']
    checks = SubChecks()
    checks.add_relative('bias', float(derived['B_bias']), float(_frohlich(field)), 1e-5)
    checks.add_relative('energy', float(derived['W']), expected, _SMALL_3D_TOLERANCE)
    return checks.result(expected=expected, nu_perp=perpendicular, nu_par=parallel)


_IRON_TEXT = f'iron mu_dc {_PERMEABILITY:g}, J_s {_POLARIZATION:g} T (Frohlich-Kennelly)'

AC_NONLINEAR_CASES = (
    SelfTestCase(
        name='ac_nonlinear_curves',
        label='AC saturation: effective and differential curve functions',
        description=('ac_nonlinear module, no model run: the Frohlich-Kennelly fundamental g(x) (closed form and '
                     'series) '
                     f'at x = a H0 in {_FUNDAMENTAL_ARGUMENTS} and the exact per-segment fundamental of the B-H table '
                     f'{_TABLE} (below, on, between and beyond its rows) against a {_QUADRATURE_POINTS}-point midpoint '
                     f'quadrature of (4 / pi) int B(H0 sin t) sin t dt (tolerance {_CURVE_TOLERANCE:g}), the 4 / pi '
                     'limit; the effective reluctivity as the inverse of the fundamental ('
                     f'{_INVERSE_TOLERANCE:g} for J_s, {_TABLE_INVERSE_TOLERANCE:g} for the interpolated table); the '
                     'small-signal tensor pairs: nu_d along the bias, the secant across it, no mixing (2D, 3D).'),
        specs=no_runs, check=_check_curves),
    SelfTestCase(
        name='magnetic_ac_effective_curve',
        label='Magnetic fields AC: effective permeability of a current-driven core',
        description=('magnetic_fields_ac, ac_nonlinearity effective_curve, the 1 x 0.1 mm 1D layout: J = '
                     f'{_DENSITY:g} A/m^2 in the band x in [0.4, 0.6] mm (air), iron left of it, insulation x_lo, '
                     'symmetry x_hi and y faces, so Ampere imposes H0 = J x 0.2 mm = 2000 A/m on the iron whatever '
                     'its permeability and the fixed point must give it |B| = B1(H0), the fundamental of its curve '
                     'under H0 sin(wt). '
                     f'Tensor grid ({_CELL * 1e6:g} um) and P2 triangles ({_ELEMENT * 1e6:g} um) with {_IRON_TEXT}, '
                     'and P2 triangles with the B-H table ' + str(_TABLE) + '; |B| at the iron centre against the '
                     f'midpoint quadrature of the curve, tolerance {_EFFECTIVE_TOLERANCE:g} (float32 fields, loop '
                     'stop 1e-10; the discrete 1D flux is exact).'),
        specs=_effective_specs, check=_check_effective),
    SelfTestCase(
        name='magnetic_ac_small_signal',
        label='Magnetic fields AC: small signal about a saturated static bias',
        description=(f'magnetostatics and magnetic_fields_ac (small_signal, bias_physics) on one P2 triangle mesh, '
                     f'{_SIZE_2D[0] * 1e3:g} x {_SIZE_2D[1] * 1e3:g} mm all {_IRON_TEXT}: the static applied field '
                     f'B0 = {_BIAS_2D:g} T at 30 deg (held potential: B0 exact), then the applied alternating b = '
                     f'{_SIGNAL_2D} T: energy [J/m] = (1/4) b . nu_d b x area, nu_d = nu_perp I + (nu_par - nu_perp) '
                     'e e^T with nu_perp = H / B and nu_par = dH / dB of the curve at B0 (closed-form H(B0)), '
                     f'tolerance {_SMALL_TOLERANCE:g} (uniform fields are in the space).'),
        specs=lambda: {'run': _small_signal_2d_spec()}, check=_check_small_signal_2d),
)

AC_NONLINEAR_3D_CASES = (
    SelfTestCase(
        name='magnetic_ac_3d_small_signal',
        label='Magnetic fields AC 3D: small signal about a saturated static bias',
        description=('magnetostatics_3d and magnetic_fields_ac_3d (small_signal, bias_physics) on one '
                     f'{_SIZE_3D * 1e3:g} mm cube of 1 mm Kuhn tetrahedra (linear), all {_IRON_TEXT}: the static '
                     f'applied field {_BIAS_3D} T holds H0 = |B| / mu0 = 796 A/m (scalar potential), so |B0| = '
                     'B(H0) (sub-check, 1e-5); then the applied alternating b = ' + str(_SIGNAL_3D) + ' T: energy '
                     '[J] = (1/4) b . nu_d b x volume with the full 3D tensor nu_d(H0) (xx, yy, zz and the xz cross '
                     f'term), tolerance {_SMALL_3D_TOLERANCE:g} (gauge_regularization {_GAUGE:g} of the edge solve, '
                     'float32 fields).'),
        specs=lambda: {'run': _small_signal_3d_spec()}, check=_check_small_signal_3d),
)
