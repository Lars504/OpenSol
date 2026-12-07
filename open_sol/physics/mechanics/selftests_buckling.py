"""Self-tests of the linear_buckling study on the FEM solids against Euler / Engesser column loads: a plane-strain
cantilever column on P2 triangles and a square cantilever column on P2 tetrahedra (definition / definition3d register
them)."""
import math

from ...core.constants import TRIANGLE_MESH
from ...model.schema import LINEAR_BUCKLING_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests_fem3d import _solid_spec

_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics'
_TABLE = 'loads'
_YOUNGS = 200e9          # Pa (float32-exact)
_NU = 0.25               # float32-exact
_SHEAR_CORRECTION = 5.0 / 6.0   # rectangle (Timoshenko kappa)

# ---- solid_fem_column_buckling: a cantilever column along x, L = 100 mm, h = 5 mm (L / h = 20), clamped (fixed) on
# x_lo, a compressive traction t_x = -P / h on x_hi, plane strain (per metre depth: E' = E / (1 - nu^2), I = h^3 / 12),
# P2 triangles h / 4. Euler cantilever modes P_n = (2n - 1)^2 pi^2 E' I / (4 L^2); with the Engesser shear correction
# P = P_E / (1 + P_E / (kappa G h)) (~0.2 % on mode 1, ~1.5 % on mode 2). The load factor is P_n / P; the continuum
# also differs from the beam by end effects O((h / L)^2): tolerance 1 % on modes 1 and 2.
_COLUMN = (0.1, 0.005)
_COLUMN_H = 0.00125
_COLUMN_LOAD = 1e5        # N/m applied compressive force (traction 2e7 Pa)
_COLUMN_TOLERANCE = 1e-2
_N_MODES = 2


def _engesser(mode, youngs, shear, area, inertia, length):
    """Shear-corrected (Engesser) critical load of cantilever mode `mode` (1-based) of a column."""
    euler = (2 * mode - 1) ** 2 * math.pi ** 2 * youngs * inertia / (4.0 * length ** 2)
    return euler / (1.0 + euler / (_SHEAR_CORRECTION * shear * area))


def _column_specs():
    length, height = _COLUMN
    features = [FeatureSpec('clamp', 'fixed', ['x_lo']),
                FeatureSpec('push', 'boundary_load', ['x_hi'], {'t_x': -_COLUMN_LOAD / height, 't_y': 0.0}),
                FeatureSpec(_TABLE, 'buckling_table')]
    return {'column': ModelSpec(
        title='Self-test: cantilever column buckling on triangles', domain=DomainSpec(size_x=length, size_y=height),
        materials=[MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _NU},
                                selection=['all'])],
        physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings={'discretization': 'quadratic'}, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_COLUMN_H)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': _N_MODES}))}


def _column_expected():
    length, height = _COLUMN
    youngs, nu = float32_value(_YOUNGS), float32_value(_NU)
    plane_strain = youngs / (1.0 - nu * nu)
    shear = youngs / (2.0 * (1.0 + nu))
    return [_engesser(mode, plane_strain, shear, height, height ** 3 / 12.0, length) / _COLUMN_LOAD
            for mode in range(1, _N_MODES + 1)]


def _load_factors(results):
    table = results.result(_SOLID, _TABLE)
    return [float(row[table['columns'].index('load_factor')]) for row in table['rows']]


def _check_factors(measured, expected, tolerance, label):
    errors, tolerances = {}, {}
    if len(measured) < len(expected):
        errors[f'{label} found'], tolerances[f'{label} found'] = math.inf, 1.0
    else:
        for number, (value, reference) in enumerate(zip(measured, expected), start=1):
            errors[f'{label} mode {number}'] = abs(value / reference - 1.0)
            tolerances[f'{label} mode {number}'] = tolerance
    return scaled_worst_result(errors, tolerances, measured=measured, expected=expected)


def _check_column(results_by_name):
    """Load factors of modes 1, 2 against the Engesser cantilever loads."""
    return _check_factors(_load_factors(results_by_name['column']), _column_expected(), _COLUMN_TOLERANCE, 'column')


# ---- solid_fem3d_column_buckling: a square cantilever column on P2 tetrahedra, 40 x 2 x 2 mm, fixed x_lo,
# compressive traction on x_hi; modes 1 and 2 are the degenerate pair bending about y and z, P = Engesser with E and I
# = a^4 / 12 (the 3D column takes no plane-strain stiffening), tolerance 2 % (coarse P2, 4 cells across).
_COLUMN_3D = (0.04, 0.002, 0.002)
_COLUMN_3D_CELL = 0.0005
_COLUMN_3D_STRESS = 1e7   # Pa
_COLUMN_3D_TOLERANCE = 2e-2


def _column_3d_specs():
    return {'column': _solid_spec(
        'Self-test: square cantilever column buckling on tetrahedra (quadratic)', _COLUMN_3D,
        [MaterialSpec('steel', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _NU}, selection=['all'])],
        [FeatureSpec('clamp', 'fixed', ['x_lo']),
         FeatureSpec('push', 'boundary_load', ['x_hi'], {'t_x': -_COLUMN_3D_STRESS, 't_y': 0.0, 't_z': 0.0}),
         FeatureSpec(_TABLE, 'buckling_table')], cell=_COLUMN_3D_CELL,
        study=StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 2}))}


def _check_column_3d(results_by_name):
    length, side, _ = _COLUMN_3D
    youngs, nu = float32_value(_YOUNGS), float32_value(_NU)
    area = side * side
    load = _engesser(1, youngs, youngs / (2.0 * (1.0 + nu)), area, side ** 4 / 12.0, length)
    expected = [load / (_COLUMN_3D_STRESS * area)] * 2
    return _check_factors(_load_factors(results_by_name['column']), expected, _COLUMN_3D_TOLERANCE, 'column 3D')


BUCKLING_CASES = (
    SelfTestCase(
        name='solid_fem_column_buckling',
        label='Solid mechanics on triangles: linear buckling of a cantilever column',
        description=(f'A {_COLUMN[0] * 1e3:g} x {_COLUMN[1] * 1e3:g} mm plane-strain column (P2, h '
                     f'{_COLUMN_H * 1e3:g} mm) clamped at x_lo under a compressive end load of {_COLUMN_LOAD:g} N/m: '
                     'the linear_buckling load factors of modes 1 and 2 against the Engesser (shear-corrected '
                     f'Euler) cantilever loads (2n - 1)^2 pi^2 E\' I / (4 L^2), within {_COLUMN_TOLERANCE:g} '
                     'relative. measured = error in tolerance units, tolerance 1.'),
        specs=_column_specs, check=_check_column),
)
BUCKLING_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_column_buckling',
        label='Solid mechanics 3D on tetrahedra: linear buckling of a square cantilever column',
        description=(f'A {_COLUMN_3D[0] * 1e3:g} x {_COLUMN_3D[1] * 1e3:g} x {_COLUMN_3D[2] * 1e3:g} mm column (P2 '
                     f'tetrahedra, {_COLUMN_3D_CELL * 1e3:g} mm) clamped at x_lo under an end compression of '
                     f'{_COLUMN_3D_STRESS:g} Pa: the degenerate first pair of load factors against the Engesser '
                     f'cantilever load pi^2 E I / (4 L^2), I = a^4 / 12, within {_COLUMN_3D_TOLERANCE:g} relative. '
                     'measured = error in tolerance units, tolerance 1.'),
        specs=_column_3d_specs, check=_check_column_3d, heavy=True),
)
