"""Moving-mesh self-tests (coupling/definitions_ale.py registers them): a coefficient_form_pde on a stretched mesh
(moving-boundary Poisson, Laplace and pseudo-elastic smoothing) and the parallel-plate MEMS pull-in curve of the
two-way coupled electrostatics (coefficient_form_pde) + solid_mechanics + moving_mesh loop."""
import math

from ..core.constants import EPS0, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import cpu_defaults, last_value, scaled_worst_result
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          ParameterSpec, PhysicsSpec, StudySpec)

PDE_TYPE = 'coefficient_form_pde'
MESH_TYPE = 'moving_mesh'
SOLID_TYPE = 'solid_mechanics'


# ---- moving-boundary Poisson ----
LID_LIFT = 0.25          # y displacement of the lid of the unit square
STRETCH_TOLERANCE = 2e-5   # P2 exact for the quadratic, P1 smoothing exact for the linear stretch (float32 probes)
STRETCH_SMOOTHINGS = ('laplace', 'pseudo_elastic')


def _stretch_spec(smoothing):
    """Unit square whose lid (y_hi) the moving mesh lifts by LID_LIFT (sides slip, bottom fixed); on it -lap u = 2
    with u = 0 on bottom and lid: on the deformed square of height H = 1 + LID_LIFT, u = y (H - y)."""
    mesh = PhysicsSpec('mesh', MESH_TYPE, settings={'smoothing': smoothing, 'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', ['x_lo', 'x_hi']),
        FeatureSpec('lid', 'prescribed_mesh_displacement', ['y_hi'], {'dx': '0', 'dy': 'lift'}),
        FeatureSpec('centre_dy', 'mesh_probe', ['centre'], {'field': 'mesh_displacement_y'})])
    pde = PhysicsSpec('pde', PDE_TYPE, settings={'n_variables': 1}, features=[
        FeatureSpec('equation', 'coefficients', ['all'], {'equation': 1, 'c': '1', 'f': '2'}),
        FeatureSpec('walls', 'dirichlet', ['y_lo', 'y_hi'], {'equation': 1, 'value': '0'}),
        FeatureSpec('centre_u', 'pde_probe', ['centre'], {'variable': 'u'})])
    return ModelSpec(
        title=f'Self-test: Poisson on a stretched moving mesh ({smoothing})',
        parameters=[ParameterSpec('lift', LID_LIFT, 'lid displacement [m]')],
        domain=DomainSpec(size_x=1.0, size_y=1.0),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5, 'y': 0.5})],
        physics=[mesh, pde],
        couplings=[CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', 'pde')],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=0.125)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _stretch_runs():
    return {smoothing: _stretch_spec(smoothing) for smoothing in STRETCH_SMOOTHINGS}


def _check_stretch(results):
    height = 1.0 + LID_LIFT
    y = 0.5 * height   # the reference centre node after the linear stretch
    errors = {}
    for smoothing in STRETCH_SMOOTHINGS:
        errors[f'{smoothing}.u'] = abs(last_value(results[smoothing], 'pde', 'centre_u') - y * (height - y))
        errors[f'{smoothing}.dy'] = abs(last_value(results[smoothing], 'mesh', 'centre_dy') - 0.5 * LID_LIFT)
    return scaled_worst_result(errors, {name: STRETCH_TOLERANCE for name in errors},
                               static_mesh_value=0.25, expected_u=y * (height - y))


# ---- parallel-plate pull-in ----
PLATE_WIDTH = 10e-6
GAP = 2e-6
PLATE_HEIGHT = 10e-6
YOUNGS_MODULUS = 1e5     # soft plate: V_pi ~ 52 V
PULL_IN_FRACTIONS = (0.5, 0.8, 0.95)
PULL_IN_TOLERANCE = 1e-3   # relative on the displacement; uniform fields: exact up to the fixed point and float32


def pull_in_voltage(stiffness_per_area, gap, permittivity=EPS0) -> float:
    """V_pi = sqrt(8 k g^3 / (27 eps A)) with k / A the spring constant per area."""
    return math.sqrt(8.0 * stiffness_per_area * gap ** 3 / (27.0 * permittivity))


def stable_deflection(fraction) -> float:
    """xi = x / g of the stable equilibrium xi (1 - xi)^2 = (4 / 27) (V / V_pi)^2, fraction = V / V_pi <= 1:
    (2 / 3) (1 - cos(acos(1 - 2 fraction^2) / 3)) (the cubic's trigonometric root on [0, 1/3])."""
    return (2.0 / 3.0) * (1.0 - math.cos(math.acos(1.0 - 2.0 * fraction * fraction) / 3.0))


def _pull_in_voltage() -> float:
    return pull_in_voltage(YOUNGS_MODULUS / PLATE_HEIGHT, GAP)


def pull_in_spec(fraction, title=None) -> ModelSpec:
    """Plate (E, nu = 0) clamped on top over a gap to a bottom electrode at fraction * V_pi; the gap electrostatics
    (coefficient_form_pde on the gap), the solid and the moving mesh coupled both ways."""
    solid = PhysicsSpec('solid', SOLID_TYPE, features=[
        FeatureSpec('anchor', 'fixed', ['y_hi']),
        FeatureSpec('tip_uy', 'solid_probe', ['tip'], {'component': 'u_y'})])
    mesh = PhysicsSpec('mesh', MESH_TYPE, settings={'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', ['x_lo', 'x_hi']),
        FeatureSpec('follow_plate', 'prescribed_deformation', ['plate'])])
    pde = PhysicsSpec('pde', PDE_TYPE, settings={'n_variables': 1}, features=[
        FeatureSpec('gap_equation', 'coefficients', ['gap'], {'equation': 1, 'c': '1', 'f': '0'}),
        FeatureSpec('electrode', 'dirichlet', ['y_lo'], {'equation': 1, 'value': 'V_bias'}),
        FeatureSpec('ground', 'dirichlet', ['plate'], {'equation': 1, 'value': '0'})])
    return ModelSpec(
        title=title or f'Self-test: parallel-plate pull-in, V = {fraction:g} V_pi',
        parameters=[ParameterSpec('V_bias', fraction * _pull_in_voltage(), 'electrode voltage [V]')],
        domain=DomainSpec(size_x=PLATE_WIDTH, size_y=GAP + PLATE_HEIGHT),
        geometry=[GeometrySpec('gap', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': PLATE_WIDTH, 'y1': GAP}),
                  GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': GAP, 'x1': PLATE_WIDTH,
                                                      'y1': GAP + PLATE_HEIGHT}),
                  GeometrySpec('tip', 'point', {'x': 0.5 * PLATE_WIDTH, 'y': GAP})],
        materials=[MaterialSpec('air', properties={'youngs_modulus': 0.0}, selection=['all']),
                   MaterialSpec('plate_material', properties={'youngs_modulus': YOUNGS_MODULUS, 'poisson_ratio': 0.0},
                                selection=['plate'])],
        physics=[solid, mesh, pde],
        couplings=[CouplingSpec('force', 'pde_solid_electrostatic_force', 'pde', 'solid'),
                   CouplingSpec('drive_mesh', 'solid_moving_mesh', 'solid', 'mesh'),
                   CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', 'pde')],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=0.5e-6)],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY, settings={'max_iterations': 200, 'tolerance': 1e-6}))


def _pull_in_runs():
    return {f'r_{fraction:g}': pull_in_spec(fraction) for fraction in PULL_IN_FRACTIONS}


def _check_pull_in(results):
    errors, measured, expected = {}, {}, {}
    for fraction in PULL_IN_FRACTIONS:
        run = f'r_{fraction:g}'
        measured[run] = -last_value(results[run], 'solid', 'tip_uy') / GAP
        expected[run] = stable_deflection(fraction)
        errors[run] = abs(measured[run] / expected[run] - 1.0)
    return scaled_worst_result(errors, {name: PULL_IN_TOLERANCE for name in errors}, measured_xi=measured,
                               expected_xi=expected, pull_in_voltage=_pull_in_voltage())


ALE_CASES = (
    SelfTestCase(
        name='ale_moving_boundary_poisson', label='Moving mesh: Poisson on a stretched square',
        description=(f'moving_mesh lifts the lid of the unit square by {LID_LIFT:g} (sides mesh_slip, bottom fixed, '
                     'no stiffening): Laplace and pseudo-elastic smoothing both give the exact linear stretch d_y = '
                     f'{LID_LIFT:g} y (P1). A coefficient_form_pde -lap u = 2, u = 0 on bottom and lid, solved on the '
                     'deformed mesh (moving_mesh_deformation) gives u = y (H - y), H = 1 + lift, so at the centre node '
                     f'(deformed y = H / 2) u = H^2 / 4 = {(1.0 + LID_LIFT) ** 2 / 4.0:g} (0.25 on the static mesh); '
                     f'P2 exact. Absolute tolerance {STRETCH_TOLERANCE:g} (float32 probes).'),
        specs=_stretch_runs, check=_check_stretch),
    SelfTestCase(
        name='ale_parallel_plate_pull_in', label='Moving mesh: MEMS parallel-plate pull-in curve',
        description=('Plate of height H = 10 um (E = 1e5 Pa, nu = 0, clamped on top: k / A = E / H) over a g = 2 um '
                     'gap to an electrode at V; the gap potential (coefficient_form_pde, c = 1, u = V at the '
                     'electrode, 0 on the plate) pulls the plate by its Maxwell stress (pde_solid_electrostatic_force), '
                     'the plate drives the mesh (solid_moving_mesh, sides slip) and the gap electrostatics is solved on '
                     'the deformed mesh (moving_mesh_deformation): the stationary fixed point at V = '
                     f"{', '.join(f'{f:g}' for f in PULL_IN_FRACTIONS)} V_pi, V_pi = sqrt(8 k g^3 / (27 eps0 A)), "
                     'against the stable root of xi (1 - xi)^2 = (4 / 27) (V / V_pi)^2, xi = deflection / g (xi -> '
                     f'1/3 at pull-in). Relative tolerance {PULL_IN_TOLERANCE:g} (uniform fields are exact on the '
                     'mesh; float32 probe, fixed-point tolerance 1e-6). Above V_pi there is no fixed point: the gap '
                     'closes and the moving mesh stops the run with an inverted-element error (not run here).'),
        specs=_pull_in_runs, check=_check_pull_in),
)
