"""Self-tests of the mechanical_bath feature (solid_mechanics on tensor and triangle meshes, solid_mechanics_3d on
tetrahedra): the mode-weighted bath temperature of a uniform heat field (exact for every weighting), of a heated bar
against the closed-form energy-weighted means of its longitudinal mode, the damped-pencil Q, the quality-factor
priority order and the thermal-occupation closed form (check-only stubs); no physics imports at module level."""
import math

import numpy as np

from ...core.constants import HBAR, K_B, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ...model.spec import DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

_SOLID = 'solid'
_HEAT = 'heat'
_HEAT_TYPE = 'heat'            # = physics.heat.selftests.HEAT_TYPE_NAME
_BATH = 'mechanical_bath'      # = model.definition_quantum.MECHANICAL_BATH_FEATURE
_WEIGHTINGS = ('dissipation', 'strain', 'kinetic')   # = model.definition_quantum.BATH_WEIGHTINGS
_COLUMNS = ('mechanical_mode', 'frequency', 'quality_factor', 'damping_rate', 'bath_temperature',
            'thermal_occupation', 'thermal_decoherence_rate', 'qf_product')   # = definition_quantum.BATH_COLUMNS
# a bar along x (rollers on every face: mode 1 is u_x = sin(pi x / L), u_y = 0; the next modes are far above)
_LENGTH = 4e-6                 # m
_HEIGHT = 1e-6                 # m (y; and z in 3D)
_YOUNGS_MODULUS = 170e9        # Pa
_POISSON_RATIO = 0.28
_DENSITY = 2330.0              # kg/m^3
_CONDUCTIVITY = 100.0          # W/(m K)
_LOSS_FACTOR = float32_value(1e-4)   # mechanical_loss_factor (the MaterialGrid stores float32)
_T_HELD = 300.0                # K: T0 of the heat physics and its held x_lo face
_COLD_BATH = 4.2               # K: the fixed bath_temperature runs
_OVERRIDE_Q = 1234.0
# heated bar: T = T_held + (Q / k) (L x - x^2 / 2) (x_lo held, the other faces insulated), rise Q L^2 / (2 k) = 100 K
_SOURCE = float32_value(200.0 * _CONDUCTIVITY / _LENGTH ** 2)   # W/m^3
_BAR_CELLS = 128               # tensor cells along L
_UNIFORM_TOLERANCE = 1e-9      # relative: T = T0 exactly (zero rise), the weights only normalise
_LOSS_TOLERANCE = 1e-6         # Q = 1 / eta: exact perturbatively (tensor), to O(eta^2) for the damped pencil
_PROFILE_TOLERANCE = 2e-3      # relative on the mean rise: Q1 modes / FV offset (h / L)^2 ~ 1e-4, bilinear clamp at x_lo
_IDENTITY_TOLERANCE = 1e-12    # table identities (rates, n_th closed form, priority stubs)


def _material():
    return [MaterialSpec('bar', properties={'youngs_modulus': _YOUNGS_MODULUS, 'poisson_ratio': _POISSON_RATIO,
                                            'rho': _DENSITY, 'mechanical_loss_factor': _LOSS_FACTOR,
                                            'k': _CONDUCTIVITY}, selection=['all'])]


def _weighted_baths():
    return [FeatureSpec(f'bath_{weighting}', _BATH, params={'temperature_physics': _HEAT, 'weighting': weighting})
            for weighting in _WEIGHTINGS]


def _value_baths():
    return [FeatureSpec('bath_value', _BATH, params={'bath_temperature': _COLD_BATH}),
            FeatureSpec('bath_override', _BATH, params={'bath_temperature': _COLD_BATH, 'quality_factor': _OVERRIDE_Q})]


def _heat(source=False):
    features = [FeatureSpec('held', 'temperature', ['x_lo'], {'temperature': _T_HELD})]
    if source:
        features.append(FeatureSpec('source', 'heat_source', ['all'], {'Q': _SOURCE}))
    return PhysicsSpec(_HEAT, _HEAT_TYPE, settings={'T0': _T_HELD}, features=features)


def _spec(kind, cells_per_height, source=False):
    """Heat (held x_lo, optional uniform source) and the solid bar (rollers on every face) on one mesh of `kind`."""
    three_d = kind == TETRAHEDRON_MESH
    size = _HEIGHT / cells_per_height
    faces = ['x_lo', 'x_hi', 'y_lo', 'y_hi'] + (['z_lo', 'z_hi'] if three_d else [])
    features = [FeatureSpec('rollers', 'roller', faces)] + _weighted_baths() + ([] if source else _value_baths())
    if kind == TENSOR_MESH:
        mesh = MeshSpec(mode='uniform', dx=size)
    else:
        mesh = MeshSpec(kind=kind, mode='uniform', dx=size, **({'mesher': 'builtin'} if three_d else {}))
    return ModelSpec(
        title='Self-test: mechanical bath of a bar' + (' heated along x' if source else ' at uniform temperature'),
        domain=DomainSpec(size_x=_LENGTH, size_y=_HEIGHT, **({'size_z': _HEIGHT} if three_d else {})),
        materials=_material(),
        physics=[_heat(source), PhysicsSpec(_SOLID, 'solid_mechanics_3d' if three_d else 'solid_mechanics',
                                            settings={'discretization': 'quadratic'} if three_d else {},
                                            features=features)],
        mesh=mesh,
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
        solver_defaults=cpu_defaults())


def _row(results, feature):
    """({column: value} of the first row, the table) of a mechanical_bath result."""
    table = results.result(_SOLID, feature)
    if not table['rows']:
        raise ValueError(f"mechanical_bath '{feature}' has no rows")
    return dict(zip(table['columns'], table['rows'][0])), table


def _add_identities(checks, run, name, row):
    """damping_rate = f / Q, thermal_occupation = 1 / expm1(h f / (k_B T)), decoherence = rate n_th, qf = Q f."""
    frequency, quality = float(row['frequency']), float(row['quality_factor'])
    temperature = float(row['bath_temperature'])
    occupation = 0.0 if temperature == 0.0 else 1.0 / math.expm1(HBAR * 2.0 * math.pi * frequency / (K_B * temperature))
    checks.add_relative(f'{run} {name} damping_rate', row['damping_rate'], frequency / quality, _IDENTITY_TOLERANCE)
    checks.add_relative(f'{run} {name} n_th', row['thermal_occupation'], occupation, _IDENTITY_TOLERANCE)
    checks.add_relative(f'{run} {name} decoherence', row['thermal_decoherence_rate'],
                        frequency / quality * occupation, _IDENTITY_TOLERANCE)
    checks.add_relative(f'{run} {name} qf', row['qf_product'], quality * frequency, _IDENTITY_TOLERANCE)


def _add_uniform(checks, run, results):
    """Every weighting reads T0; Q = 1 / eta from the pencil ('damped'), the override wins ('override'), a fixed
    bath_temperature is passed through ('value')."""
    for weighting in _WEIGHTINGS:
        row, table = _row(results, f'bath_{weighting}')
        checks.add_relative(f'{run} {weighting} T', row['bath_temperature'], _T_HELD, _UNIFORM_TOLERANCE)
        checks.add(f'{run} {weighting} T source', table['temperature_sources'][0] == _HEAT,
                   table['temperature_sources'][0])
        checks.add_relative(f'{run} {weighting} Q', row['quality_factor'], 1.0 / _LOSS_FACTOR, _LOSS_TOLERANCE)
        checks.add(f'{run} {weighting} Q source', table['quality_sources'][0] == 'damped', table['quality_sources'][0])
    row, table = _row(results, 'bath_value')
    checks.add_relative(f'{run} value T', row['bath_temperature'], _COLD_BATH, _IDENTITY_TOLERANCE)
    checks.add(f'{run} value T source', table['temperature_sources'][0] == 'value', table['temperature_sources'][0])
    _add_identities(checks, run, 'value', row)
    row, table = _row(results, 'bath_override')
    checks.add_relative(f'{run} override Q', row['quality_factor'], _OVERRIDE_Q, _IDENTITY_TOLERANCE)
    checks.add(f'{run} override Q source', table['quality_sources'][0] == 'override', table['quality_sources'][0])
    _add_identities(checks, run, 'override', row)


def _uniform_specs():
    return {'tensor': _spec(TENSOR_MESH, 8), 'triangles': _spec(TRIANGLE_MESH, 4)}


def _check_uniform(results_by_name):
    checks = SubChecks()
    for run, results in results_by_name.items():
        _add_uniform(checks, run, results)
    return checks.result()


def _profile_means():
    """{weighting: mean rise [K]} over u_x = sin(pi s), s = x / L, of T - T_held = (Q L^2 / k)(s - s^2 / 2): kinetic
    (sin^2) 1/3 + 1/(4 pi^2), strain (cos^2) 1/3 - 1/(4 pi^2); dissipation = strain (uniform eta)."""
    scale = _SOURCE * _LENGTH ** 2 / _CONDUCTIVITY
    strain = scale * (1.0 / 3.0 - 1.0 / (4.0 * math.pi ** 2))
    return {'kinetic': scale * (1.0 / 3.0 + 1.0 / (4.0 * math.pi ** 2)), 'strain': strain, 'dissipation': strain}


def _profile_specs():
    return {'heated': _spec(TENSOR_MESH, _BAR_CELLS * _HEIGHT / _LENGTH, source=True)}


def _check_profile(results_by_name):
    checks = SubChecks()
    results = results_by_name['heated']
    for weighting, expected in _profile_means().items():
        row, _ = _row(results, f'bath_{weighting}')
        checks.add_relative(f'heated {weighting} rise', float(row['bath_temperature']) - _T_HELD, expected,
                            _PROFILE_TOLERANCE)
    dissipation, strain = (float(_row(results, f'bath_{name}')[0]['bath_temperature'])
                           for name in ('dissipation', 'strain'))
    checks.add_relative('heated dissipation = strain', dissipation, strain, _IDENTITY_TOLERANCE)
    return checks.result()


# ---- check-only: quality-factor priority, temperature mean and n_th of model.definition_quantum on stubs ----
class _Damping:
    def __init__(self, q_total):
        self.q_total = q_total

    def rows(self, solver):
        return [[1, 1e6, self.q_total, 0.0, math.inf, self.q_total]]


class _Coupling:
    def __init__(self, quality_from=None, quality_factor=None):
        self.name = 'coupling'
        self.quality_from = quality_from
        self.quality_factor = quality_factor


class _Solid:
    """A MechanicalBathSolver stub: two mode points with weights 1 and 3 (any weighting), a fixed pencil Q."""
    def __init__(self, pencil_q=math.inf, couplings=(), dampings=None):
        self.pencil_q = pencil_q
        self.optomechanical_couplings = list(couplings)
        self.thermoelastic_dampings = dict(dampings or {})

    def mode_weights(self, number, weighting):
        return np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([1.0, 3.0])

    def resonance_quality(self, number):
        return self.pencil_q


class _Session:
    def __init__(self, values):
        self.values = values

    def values_at(self, physics, field_name, points):
        return np.asarray(self.values, dtype=np.float64)


def _check_priority(results_by_name):
    from ...model.definition_quantum import mode_bath_temperature, mode_quality, thermal_occupation
    checks = SubChecks()
    base = {'quality_factor': 0.0}
    ted = {'ted': _Damping(800.0)}
    cases = (
        ('override', _Solid(2000.0, [_Coupling('ted', 300.0)], ted), {'quality_factor': 500.0}, (500.0, 'override')),
        ('thermoelastic', _Solid(2000.0, [_Coupling('ted', 300.0)], ted), base, (800.0, 'thermoelastic')),
        ('damped', _Solid(2000.0, [_Coupling('ted', 300.0)], {'ted': _Damping(math.inf)}), base, (2000.0, 'damped')),
        ('coupling', _Solid(math.inf, [_Coupling(None, 300.0)]), base, (300.0, 'coupling')))
    for name, solid, values, expected in cases:
        quality, source = mode_quality(solid, _SOLID, 1, values)
        checks.add(f'priority {name}', quality == expected[0] and source == expected[1], [quality, source],
                   expected=list(expected))
    checks.add_raises('priority none raises', lambda: mode_quality(_Solid(), _SOLID, 1, base))
    weighted = {'temperature_physics': _HEAT, 'weighting': 'kinetic', 'bath_temperature': 300.0}
    temperature, source = mode_bath_temperature(_Session([100.0, 300.0]), _Solid(), _SOLID, 1, weighted)
    checks.add_relative('weighted mean', temperature, (1.0 * 100.0 + 3.0 * 300.0) / 4.0, _IDENTITY_TOLERANCE)
    checks.add('weighted mean source', source == _HEAT, source)
    checks.add_raises('unread point raises',
                      lambda: mode_bath_temperature(_Session([math.nan, 300.0]), _Solid(), _SOLID, 1, weighted))
    omega = 2.0 * math.pi * 1e6
    for temperature in (0.0, 1e-3, 4.2, 300.0):
        expected = 0.0 if temperature == 0.0 else 1.0 / math.expm1(HBAR * omega / (K_B * temperature))
        checks.add_relative(f'n_th at {temperature:g} K', thermal_occupation(omega, temperature), expected,
                            _IDENTITY_TOLERANCE)
    return checks.result()


_BAR_TEXT = (f'a bar L = {_LENGTH * 1e6:g} um x {_HEIGHT * 1e6:g} um (rollers on every face: mode 1 u_x = sin(pi x / '
             f'L)), E {_YOUNGS_MODULUS:g} Pa, nu {_POISSON_RATIO:g}, rho {_DENSITY:g}, mechanical_loss_factor '
             f'{_LOSS_FACTOR:.6g}, k {_CONDUCTIVITY:g}; a heat physics on the same mesh held at {_T_HELD:g} K on x_lo '
             f'(T0 {_T_HELD:g} K)')
QUANTUM_BATH_CASES = (
    SelfTestCase(
        name='solid_mechanical_bath_uniform',
        label='Solid mechanics: mechanical bath at uniform temperature (tensor and triangle meshes)',
        description=(f'mechanical_bath on {_BAR_TEXT}, runs tensor (8 cells over the height) and triangles (P2, 4 '
                     'elements over the height): the bath temperature of every weighting (dissipation / strain / '
                     f'kinetic) must equal {_T_HELD:g} K within {_UNIFORM_TOLERANCE:g} (the rise is exactly 0), Q = '
                     f'1 / eta (damped; tensor perturbative, triangles the damped pencil) within {_LOSS_TOLERANCE:g}; '
                     f'a fixed bath_temperature {_COLD_BATH:g} K and a quality_factor override {_OVERRIDE_Q:g} are '
                     'passed through with their sources, and damping_rate = f / Q, thermal_occupation = 1 / '
                     'expm1(h f / (k_B T)), thermal_decoherence_rate = rate n_th, qf_product = Q f within '
                     f'{_IDENTITY_TOLERANCE:g}. measured = error = failed sub-checks.'),
        specs=_uniform_specs, check=_check_uniform),
    SelfTestCase(
        name='solid_mechanical_bath_heated_bar',
        label='Solid mechanics: mode-weighted bath temperature of a heated bar',
        description=(f'mechanical_bath on {_BAR_TEXT} plus a uniform heat source Q = {_SOURCE:.6g} W/m^3 (insulated '
                     'elsewhere): T - T_held = (Q / k)(L x - x^2 / 2), rise 100 K at x_hi; tensor mesh, '
                     f'{_BAR_CELLS} cells along L. Mean rise over the mode (s = x / L): kinetic (sin^2) Q L^2 / k '
                     '(1/3 + 1/(4 pi^2)), strain (cos^2) Q L^2 / k (1/3 - 1/(4 pi^2)), dissipation = strain (uniform '
                     f'eta); within {_PROFILE_TOLERANCE:g} relative (expected ~1e-4: Q1 mode shape and the FV offset '
                     'Q h^2 / (8 k), the bilinear read clamped in the half cell at x_lo). measured = error = failed '
                     'sub-checks.'),
        specs=_profile_specs, check=_check_profile),
    SelfTestCase(
        name='mechanical_bath_priority',
        label='Mechanical bath: quality-factor priority and occupation (check only)',
        description=('model.definition_quantum on stub solids (no runs): mode_quality takes the override, then the '
                     "thermoelastic q_total of a coupling's quality_from, then the damped pencil, then the coupling's "
                     'mechanical_quality_factor, and raises naming the mode without any; mode_bath_temperature gives '
                     'the weighted mean (weights 1 and 3) and raises for a weighted point outside the heat mesh (NaN); '
                     'thermal_occupation against 1 / expm1(hbar omega / (k_B T)) (0 at 0 K); within '
                     f'{_IDENTITY_TOLERANCE:g}. measured = error = failed sub-checks.'),
        specs=lambda: {}, check=_check_priority),
)


def _specs_3d():
    return {'tetrahedra': _spec(TETRAHEDRON_MESH, 2)}


QUANTUM_BATH_3D_CASES = (
    SelfTestCase(
        name='solid_3d_mechanical_bath_uniform',
        label='Solid mechanics 3D, tetrahedra: mechanical bath at uniform temperature',
        description=(f'mechanical_bath on {_BAR_TEXT} (square cross-section, builtin P2 tetrahedra, h / 2): every '
                     f'weighting reads {_T_HELD:g} K within {_UNIFORM_TOLERANCE:g}, Q = 1 / eta of the damped pencil '
                     f'within {_LOSS_TOLERANCE:g}, the value / override runs and the table identities as the 2D '
                     'case. measured = error = failed sub-checks.'),
        specs=_specs_3d, check=_check_uniform),
)
