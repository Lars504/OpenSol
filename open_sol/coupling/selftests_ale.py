"""Moving-mesh self-tests (coupling/definitions_ale.py registers them): a coefficient_form_pde on a stretched mesh
(moving-boundary Poisson, Laplace and pseudo-elastic smoothing; triangles and tetrahedra), the parallel-plate MEMS
pull-in curve of the two-way coupled electrostatics (coefficient_form_pde or the electrostatics physics) +
solid_mechanics + moving_mesh loop and its 3D twin (electrostatics + solid_mechanics_3d on tetrahedra), the
capacitance of a stretched capacitor (electrostatics on the deformed mesh) and the ALE mesh-velocity term of a
transient coefficient_form_pde."""
import math

from ..core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import cpu_defaults, last_value, scaled_worst_result
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          ParameterSpec, PhysicsSpec, StudySpec)

PDE_TYPE = 'coefficient_form_pde'
WEAK_PDE_TYPE = 'weak_form_pde'
MESH_TYPE = 'moving_mesh'
SOLID_TYPE = 'solid_mechanics'
SOLID_3D_TYPE = 'solid_mechanics_3d'
ELECTROSTATICS_TYPE = 'electrostatics'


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
PULL_IN_ELEMENT = 1e-6   # 2D: two elements across the gap (uniform fields are exact on any mesh)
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
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=PULL_IN_ELEMENT)],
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



# ---- parallel-plate pull-in with the electrostatics physics (2D and 3D) ----
ES_PULL_IN_FRACTIONS = (0.5, 0.9)
NONLINEAR_FRACTION = 0.9   # one run with nonlinear_solid (linear_elastic) in place of solid_mechanics
ACTUATOR_FRACTION = 0.8
ACTUATOR_WIDTH = 4e-6    # 3D: square plate of side ACTUATOR_WIDTH (uniform fields: the width does not matter)


def electrostatic_pull_in_spec(fraction, three_d=False, title=None, solid_type=None) -> ModelSpec:
    """pull_in_spec with the electrostatics physics (eps_dc = 1 default: vacuum gap; the plate a 0 V terminal, the
    electrode face at fraction * V_pi) and electrostatic_solid_force; three_d: the same on a square plate of side
    ACTUATOR_WIDTH (tetrahedra, solid_mechanics_3d, sides slip in x and y)."""
    voltage = fraction * _pull_in_voltage()
    lateral = ('x_lo', 'x_hi', 'y_lo', 'y_hi') if three_d else ('x_lo', 'x_hi')
    bottom, anchor_face = ('z_lo', 'z_hi') if three_d else ('y_lo', 'y_hi')
    component = 'u_z' if three_d else 'u_y'
    solid = PhysicsSpec('solid', solid_type or (SOLID_3D_TYPE if three_d else SOLID_TYPE), features=[
        FeatureSpec('anchor', 'fixed', [anchor_face]),
        FeatureSpec('tip_u', 'solid_probe', ['tip'], {'component': component})])
    mesh = PhysicsSpec('mesh', MESH_TYPE, settings={'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', list(lateral)),
        FeatureSpec('follow_plate', 'prescribed_deformation', ['plate'])])
    electrostatics = PhysicsSpec('es', ELECTROSTATICS_TYPE, features=[
        FeatureSpec('electrode', 'voltage', [bottom], {'voltage': voltage}),
        FeatureSpec('ground', 'terminal', ['plate'], {'voltage': 0.0})])
    if three_d:
        domain = DomainSpec(size_x=ACTUATOR_WIDTH, size_y=ACTUATOR_WIDTH, size_z=GAP + PLATE_HEIGHT)
        geometry = [GeometrySpec('plate', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': GAP, 'x1': ACTUATOR_WIDTH,
                                                  'y1': ACTUATOR_WIDTH, 'z1': GAP + PLATE_HEIGHT}),
                    GeometrySpec('tip', 'point', {'x': 0.5 * ACTUATOR_WIDTH, 'y': 0.5 * ACTUATOR_WIDTH, 'z': GAP})]
        meshes = [MeshSpec(name='mesh', kind=TETRAHEDRON_MESH, mode='uniform', dx=1e-6)]
    else:
        domain = DomainSpec(size_x=PLATE_WIDTH, size_y=GAP + PLATE_HEIGHT)
        geometry = [GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': GAP, 'x1': PLATE_WIDTH,
                                                        'y1': GAP + PLATE_HEIGHT}),
                    GeometrySpec('tip', 'point', {'x': 0.5 * PLATE_WIDTH, 'y': GAP})]
        meshes = [MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=PULL_IN_ELEMENT)]
    return ModelSpec(
        title=title or (f"Self-test: {'3D ' if three_d else ''}parallel-plate pull-in (electrostatics), "
                        f'V = {fraction:g} V_pi'),
        domain=domain, geometry=geometry,
        materials=[MaterialSpec('air', properties={'youngs_modulus': 0.0}, selection=['all']),
                   MaterialSpec('plate_material', properties={'youngs_modulus': YOUNGS_MODULUS, 'poisson_ratio': 0.0},
                                selection=['plate'])],
        physics=[solid, mesh, electrostatics],   # the solid first: the force reads its element set
        couplings=[CouplingSpec('force', 'electrostatic_solid_force', 'es', 'solid'),
                   CouplingSpec('drive_mesh', 'solid_moving_mesh', 'solid', 'mesh'),
                   CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', 'es')],
        meshes=meshes, solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY, settings={'max_iterations': 200, 'tolerance': 1e-6}))


def _deflection_result(results, runs):
    """scaled_worst_result of -u(tip) / g against stable_deflection per {run: fraction}."""
    errors, measured, expected = {}, {}, {}
    for run, fraction in runs.items():
        measured[run] = -last_value(results[run], 'solid', 'tip_u') / GAP
        expected[run] = stable_deflection(fraction)
        errors[run] = abs(measured[run] / expected[run] - 1.0)
    return scaled_worst_result(errors, {name: PULL_IN_TOLERANCE for name in errors}, measured_xi=measured,
                               expected_xi=expected, pull_in_voltage=_pull_in_voltage())


def _es_pull_in_runs():
    return {**{f'r_{fraction:g}': electrostatic_pull_in_spec(fraction) for fraction in ES_PULL_IN_FRACTIONS},
            'nonlinear': electrostatic_pull_in_spec(NONLINEAR_FRACTION, solid_type='nonlinear_solid')}


def _check_es_pull_in(results):
    return _deflection_result(results, {**{f'r_{fraction:g}': fraction for fraction in ES_PULL_IN_FRACTIONS},
                                        'nonlinear': NONLINEAR_FRACTION})


def _actuator_runs():
    return {'actuator': electrostatic_pull_in_spec(ACTUATOR_FRACTION, three_d=True)}


def _check_actuator(results):
    return _deflection_result(results, {'actuator': ACTUATOR_FRACTION})


# ---- capacitance of a stretched capacitor ----
CAPACITOR_VOLTAGE = 1.0
CAPACITOR_TOLERANCE = 1e-6   # relative: a uniform field is exact on P1 / P2 elements (float64 reaction)


def _capacitor_spec():
    """Unit square capacitor (electrode y_lo at 1 V, y_hi at 0 V, insulating sides) whose top plate the moving mesh
    lifts by LID_LIFT; electrostatics on the deformed mesh: charge per depth eps0 V / (1 + lift)."""
    mesh = PhysicsSpec('mesh', MESH_TYPE, settings={'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', ['x_lo', 'x_hi']),
        FeatureSpec('lid', 'prescribed_mesh_displacement', ['y_hi'], {'dx': '0', 'dy': 'lift'})])
    electrostatics = PhysicsSpec('es', ELECTROSTATICS_TYPE, features=[
        FeatureSpec('electrode', 'voltage', ['y_lo'], {'voltage': CAPACITOR_VOLTAGE}),
        FeatureSpec('counter', 'voltage', ['y_hi'], {'voltage': 0.0})])
    return ModelSpec(
        title='Self-test: capacitance of a stretched parallel-plate capacitor (electrostatics on a moving mesh)',
        parameters=[ParameterSpec('lift', LID_LIFT, 'top plate displacement [m]')],
        domain=DomainSpec(size_x=1.0, size_y=1.0),
        physics=[mesh, electrostatics],
        couplings=[CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', 'es')],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=0.125)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _capacitor_runs():
    return {'capacitor': _capacitor_spec()}


def _check_capacitor(results):
    expected = EPS0 * CAPACITOR_VOLTAGE / (1.0 + LID_LIFT)
    charges = {name: float(results['capacitor'].result('es', name)['charge']) for name in ('electrode', 'counter')}
    errors = {'electrode': abs(charges['electrode'] / expected - 1.0),
              'counter': abs(-charges['counter'] / expected - 1.0)}
    return scaled_worst_result(errors, {name: CAPACITOR_TOLERANCE for name in errors}, charges=charges,
                               expected_charge=expected, static_mesh_charge=EPS0 * CAPACITOR_VOLTAGE)


# ---- Poisson on a stretched tetrahedron mesh ----
def _stretch_3d_spec(smoothing):
    """Unit cube whose lid (z_hi) the moving mesh lifts by LID_LIFT (x / y faces slip, bottom fixed); -lap u = 2,
    u = 0 on bottom and lid: u = z (H - z) on the deformed cube."""
    mesh = PhysicsSpec('mesh', MESH_TYPE, settings={'smoothing': smoothing, 'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', ['x_lo', 'x_hi', 'y_lo', 'y_hi']),
        FeatureSpec('lid', 'prescribed_mesh_displacement', ['z_hi'], {'dx': '0', 'dy': '0', 'dz': 'lift'}),
        FeatureSpec('centre_dz', 'mesh_probe', ['centre'], {'field': 'mesh_displacement_z'})])
    pde = PhysicsSpec('pde', PDE_TYPE, settings={'n_variables': 1}, features=[
        FeatureSpec('equation', 'coefficients', ['all'], {'equation': 1, 'c': '1', 'f': '2'}),
        FeatureSpec('walls', 'dirichlet', ['z_lo', 'z_hi'], {'equation': 1, 'value': '0'}),
        FeatureSpec('centre_u', 'pde_probe', ['centre'], {'variable': 'u'})])
    return ModelSpec(
        title=f'Self-test: Poisson on a stretched tetrahedron moving mesh ({smoothing})',
        parameters=[ParameterSpec('lift', LID_LIFT, 'lid displacement [m]')],
        domain=DomainSpec(size_x=1.0, size_y=1.0, size_z=1.0),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5, 'y': 0.5, 'z': 0.5})],
        physics=[mesh, pde],
        couplings=[CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', 'pde')],
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.25)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))


def _stretch_3d_runs():
    return {smoothing: _stretch_3d_spec(smoothing) for smoothing in STRETCH_SMOOTHINGS}


def _check_stretch_3d(results):
    height = 1.0 + LID_LIFT
    z = 0.5 * height   # the reference centre point after the linear stretch
    errors = {}
    for smoothing in STRETCH_SMOOTHINGS:
        errors[f'{smoothing}.u'] = abs(last_value(results[smoothing], 'pde', 'centre_u') - z * (height - z))
        errors[f'{smoothing}.dz'] = abs(last_value(results[smoothing], 'mesh', 'centre_dz') - 0.5 * LID_LIFT)
    return scaled_worst_result(errors, {name: STRETCH_TOLERANCE for name in errors},
                               static_mesh_value=0.25, expected_u=z * (height - z))


# ---- transient PDE on a moving mesh (ALE mesh-velocity term) ----
ALE_LID_SPEED = 0.5        # m/s: the lid of the unit square moves up at this speed
ALE_DT, ALE_DURATION = 0.02, 0.4
ALE_TOLERANCE = 2e-5       # absolute (float32 probes); BDF1 and the backward-difference mesh velocity are exact here


def _transient_ale_spec():
    """u_t - lap u = 0 on the unit square whose lid moves up at ALE_LID_SPEED (sides slip), u = y on bottom and lid
    (deformed y), u(0) = y: the Eulerian solution stays u = y. At the nodes, which move, u changes at w_y; only the ALE
    term -w . grad u cancels it (without it the nodal values lag behind the lid and diffuse)."""
    transient = {'n_variables': 1, 'time_mode': 'transient', 'time_scheme': 'bdf1', 'time_step': ALE_DT}
    mesh = PhysicsSpec('mesh', MESH_TYPE, settings={'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', ['x_lo', 'x_hi']),
        FeatureSpec('lid', 'prescribed_mesh_displacement', ['y_hi'], {'dx': '0', 'dy': 'speed * t'}),
        FeatureSpec('centre_dy', 'mesh_probe', ['centre'], {'field': 'mesh_displacement_y'})])
    pde = PhysicsSpec('pde', PDE_TYPE, settings=transient, features=[
        FeatureSpec('equation', 'coefficients', ['all'], {'equation': 1, 'c': '1', 'd_a': '1', 'f': '0'}),
        FeatureSpec('walls', 'dirichlet', ['y_lo', 'y_hi'], {'equation': 1, 'value': 'y'}),
        FeatureSpec('start', 'initial_values', ['all'], {'equation': 1, 'value': 'y', 'rate': '0'}),
        FeatureSpec('centre_u', 'pde_probe', ['centre'], {'variable': 'u'})])
    return ModelSpec(
        title='Self-test: transient PDE on a moving mesh (ALE mesh velocity)',
        parameters=[ParameterSpec('speed', ALE_LID_SPEED, 'lid speed [m/s]')],
        domain=DomainSpec(size_x=1.0, size_y=1.0),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5, 'y': 0.5})],
        physics=[mesh, pde],
        couplings=[CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', 'pde')],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=0.125)],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': ALE_DURATION, 'n_snapshots': 1}))


def _transient_ale_runs():
    return {'ale': _transient_ale_spec()}


def _boundary_rate_refusal() -> str:
    """Message of the step in which the lid starts to move under a weak_form_pde with a rate on the lid and on the
    resting bottom (a few triangles, no run); '' when nothing raises."""
    from ..model.builder import build
    rate = {'weak': '-ut*test(u)'}
    spec = ModelSpec(
        title='Self-test: a boundary rate on a moving mesh', domain=DomainSpec(size_x=1.0, size_y=1.0),
        physics=[PhysicsSpec('pde', WEAK_PDE_TYPE, settings={'time_mode': 'transient', 'time_step': ALE_DT}, features=[
            FeatureSpec('equation', 'weak_contribution', ['all'],
                        {'weak': '-ut*test(u) - dot(grad(u), grad(test(u)))'}),
            FeatureSpec('bottom', 'weak_boundary', ['y_lo'], rate),
            FeatureSpec('lid', 'weak_boundary', ['y_hi'], rate)])],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=0.5)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': ALE_DT}))
    session = build(spec, log=lambda level, message: None)
    try:
        pde = session.sim.physics['pde']
        pde.step(0.0, ALE_DT)
        lift = pde.mesh.points * [0.0, 0.1]
        pde.set_mesh_displacement(lift)
        pde.step(ALE_DT, ALE_DT)
    except ValueError as error:
        return str(error)
    finally:
        session.close()
    return ''


def _check_transient_ale(results):
    """The last PDE step (t_last - dt -> t_last) assembled on the mesh solved at t_last - 2 dt: the quasi-static
    mesh solves at the start of its tick and the runner applies couplings after every solver of the tick has
    stepped, so the mesh of tick [t_last - 2 dt, t_last - dt] reaches the PDE for the next tick (the end-of-run
    flush re-solves the mesh at t_last, after it): compare u with the mesh sample at t_last - 2 dt."""
    pde = results['ale'].result('pde', 'centre_u')
    mesh = results['ale'].result('mesh', 'centre_dy')
    if not len(pde['values']) or not len(mesh['values']):
        return scaled_worst_result({'samples': 1.0}, {'samples': 0.5})
    u = float(pde['values'][-1])
    geometry_time = float(pde['t'][-1]) - 2.0 * ALE_DT
    index = min(range(len(mesh['t'])), key=lambda position: abs(float(mesh['t'][position]) - geometry_time))
    lift = float(mesh['values'][index])
    minimum_lift = 0.25 * ALE_LID_SPEED * ALE_DURATION   # half the final centre lift: the mesh did move
    errors = {'u': abs(u - (0.5 + lift)), 'moved': 0.0 if lift >= minimum_lift else 1.0,
              'geometry_time': abs(float(mesh['t'][index]) - geometry_time) / ALE_DT,
              'boundary_rate': 0.0 if "'lid' reads ut" in _boundary_rate_refusal() else 1.0}
    return scaled_worst_result(errors, {'u': ALE_TOLERANCE, 'moved': 0.5, 'geometry_time': 1e-6, 'boundary_rate': 0.5},
                               centre_lift=lift, centre_u=u, fixed_point_value=0.5 + lift, geometry_time=geometry_time)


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
    SelfTestCase(
        name='ale_electrostatics_pull_in', label='Moving mesh: pull-in with the electrostatics physics',
        description=('The ale_parallel_plate_pull_in plate with the electrostatics physics in place of the '
                     'coefficient_form_pde (vacuum gap, eps_dc = 1; the plate a 0 V terminal, the electrode face at V) '
                     'and electrostatic_solid_force (Maxwell stress E (D . n) - (E . D) n / 2 from the field-side '
                     'elements on the deformed mesh): the stationary fixed point at V = '
                     f"{', '.join(f'{f:g}' for f in ES_PULL_IN_FRACTIONS)} V_pi against the stable root of "
                     f'xi (1 - xi)^2 = (4 / 27) (V / V_pi)^2, at {NONLINEAR_FRACTION:g} V_pi also with a '
                     f'nonlinear_solid as the plate. Relative tolerance {PULL_IN_TOLERANCE:g}.'),
        specs=_es_pull_in_runs, check=_check_es_pull_in),
    SelfTestCase(
        name='ale_parallel_plate_actuator_3d', label='Moving mesh: 3D parallel-plate actuator (tetrahedra)',
        description=(f'Square plate (side {ACTUATOR_WIDTH * 1e6:g} um, H = 10 um, E = 1e5 Pa, nu = 0, clamped on '
                     'top) over a 2 um vacuum gap on tetrahedra: electrostatics + solid_mechanics_3d + moving_mesh '
                     '(x / y faces slip) coupled by electrostatic_solid_force, solid_moving_mesh and '
                     f'moving_mesh_deformation; at V = {ACTUATOR_FRACTION:g} V_pi the deflection against the stable '
                     f'root of xi (1 - xi)^2 = (4 / 27) (V / V_pi)^2. Relative tolerance {PULL_IN_TOLERANCE:g} '
                     '(uniform fields: exact on the mesh).'),
        specs=_actuator_runs, check=_check_actuator),
    SelfTestCase(
        name='ale_stretched_capacitor', label='Moving mesh: capacitance of a stretched capacitor',
        description=(f'Unit square capacitor (1 V across, insulating sides) whose top plate the moving mesh lifts by '
                     f'{LID_LIFT:g} m (sides slip); electrostatics on the deformed mesh (moving_mesh_deformation): '
                     f'charge per depth on either plate eps0 V / (1 + {LID_LIFT:g}) (eps0 V on the static mesh). '
                     f'Relative tolerance {CAPACITOR_TOLERANCE:g} (uniform field: exact).'),
        specs=_capacitor_runs, check=_check_capacitor),
    SelfTestCase(
        name='ale_moving_boundary_poisson_3d', label='Moving mesh: Poisson on a stretched cube (tetrahedra)',
        description=(f'moving_mesh on tetrahedra lifts the lid of the unit cube by {LID_LIFT:g} (x / y faces '
                     'mesh_slip, bottom fixed, no stiffening): Laplace and pseudo-elastic smoothing both give the exact '
                     f'linear stretch d_z = {LID_LIFT:g} z (P1). A coefficient_form_pde -lap u = 2, u = 0 on bottom and '
                     'lid, on the deformed mesh gives u = z (H - z), H = 1 + lift: at the centre point (deformed z = '
                     f'H / 2) u = {(1.0 + LID_LIFT) ** 2 / 4.0:g} (0.25 on the static mesh); P2 exact. Absolute '
                     f'tolerance {STRETCH_TOLERANCE:g} (float32 probes).'),
        specs=_stretch_3d_runs, check=_check_stretch_3d),
    SelfTestCase(
        name='ale_transient_mesh_velocity', label='Moving mesh: transient PDE with the ALE mesh-velocity term',
        description=(f'u_t - lap u = 0 on the unit square whose lid rises at {ALE_LID_SPEED:g} m/s (sides slip; '
                     f'BDF1, dt = {ALE_DT:g} s, {ALE_DURATION:g} s), u = y on bottom and lid (deformed y), u(0) = y: '
                     'the exact solution stays u = y, so the centre node (which moves) must read 0.5 + its mesh '
                     'displacement on the geometry of the last step: the mesh solved two steps before the end (the '
                     'mesh solves at the start of its tick, the coupling hands it on after the tick). At fixed nodes '
                     'u_t = w_y; the ALE term -d_a w . grad u (w the backward-difference mesh velocity) cancels it '
                     'exactly, without it the values stay near 0.5 and lag the lid. Absolute tolerance '
                     f'{ALE_TOLERANCE:g} (float32 probes), plus a check that the mesh moved, and that a weak_form_pde '
                     'refuses a boundary term with ut on the lid once it moves (not on the resting bottom).'),
        specs=_transient_ale_runs, check=_check_transient_ale),
)
