"""Self-tests of the solid on curved (P2 isoparametric) tetrahedra (CPU, no gmsh): the patch test, rigid motions, mass
and pressure loads on a tapered elliptic column, the Newton tangent assembler, the breathing mode of an elastic sphere
and a model run of a pressurised tube on swept curved elements. definition3d registers them."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value, max_relative_error
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec
from .selftests import _elastic
from .selftests_fem3d import _solid_spec

_EXACT_RTOL = 1e-10          # exact linear fields through the P2 maps and host sums
_EQUAL_RTOL = 1e-12          # two assemblies of the same integrals
_LAME = (6e10, 4e10)         # lambda, mu [Pa]
_GRADIENT = np.array([[1.0, 0.4, -0.3], [0.2, -0.7, 0.5], [-0.6, 0.1, 0.9]]) * 1e-3   # u = G x + c


def _voigt_tensor(voigt):
    xx, yy, zz, yz, xz, xy = voigt
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _isotropic(mesh, lame=_LAME):
    from ...fem.elasticity3d import isotropic_matrix_3d
    return isotropic_matrix_3d(np.full(mesh.n_elements, lame[0]), np.full(mesh.n_elements, lame[1]))


def _check_patch(_):
    """A linear displacement on curved elements: uniform strain at every point, K u = the nodal forces of the uniform
    traction sigma n over the curved boundary; rigid motions, total mass, thermal and geometric stiffness terms."""
    from ...fem.assembly3d import assemble_face_normal_load_3d
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.elasticity3d import (assemble_elastic_mass_3d, assemble_elastic_stiffness_3d, assemble_face_pressure_3d,
                                     assemble_geometric_stiffness_3d, assemble_stress_load_3d, element_strains_3d)
    from ...fem.selftests_curved_surfaces3d import boundary_sides, frustum_mesh
    checks = SubChecks()
    add = checks.add_bound
    mesh = frustum_mesh()
    curved = mesh.curved_elements()
    add('straight_and_curved', float(min(curved.sum(), (~curved).sum())), 1.0, at_least=True)
    dofs = lagrange_dofs_3d(mesh, 2, geometry_order=2)
    points = dofs.dof_points()
    material = _isotropic(mesh)
    stiffness = assemble_elastic_stiffness_3d(dofs, material)
    scale = float(np.abs(stiffness.data).max())
    symmetric = _GRADIENT + _GRADIENT.T
    strain = np.array([*np.diag(_GRADIENT), symmetric[1, 2], symmetric[0, 2], symmetric[0, 1]])
    stress = material[0] @ strain
    displacement = points @ _GRADIENT.T + 1e-3
    reference = np.random.default_rng(4).dirichlet(np.ones(4), size=5)[:, 1:]
    found = element_strains_3d(dofs, displacement, reference)[1]
    add('uniform_strain', float(np.abs(found - strain).max()) / float(np.abs(strain).max()), _EXACT_RTOL)
    faces, outward = boundary_sides(mesh)
    normals = assemble_face_normal_load_3d(dofs, faces, outward)               # (n_dofs, 3): int n phi dA
    internal = stiffness @ displacement.ravel()
    add('tractions', max_relative_error((normals @ _voigt_tensor(stress)).ravel(), internal), _EXACT_RTOL)
    add('stress_load', max_relative_error(
        assemble_stress_load_3d(dofs, np.tile(stress, (mesh.n_elements, 1))), internal), _EXACT_RTOL)
    pressed = assemble_face_pressure_3d(dofs, faces, outward, 2e6)             # = K u of the uniform compression -p I
    squeezed = -2e6 / (3.0 * _LAME[0] + 2.0 * _LAME[1]) * points
    add('pressure', max_relative_error(pressed, stiffness @ squeezed.ravel()), _EXACT_RTOL)
    for axis in range(3):
        unit = np.eye(3)[axis]
        shift = np.tile(unit, (dofs.n_dofs, 1))
        rotation = np.cross(unit, points)
        add(f'rigid_shift_{axis}', float(np.abs(stiffness @ shift.ravel()).max()) / scale, _EXACT_RTOL)
        add(f'rigid_rotation_{axis}', float(np.abs(stiffness @ rotation.ravel()).max()) / scale, _EXACT_RTOL)
    volume = float((normals[:, 2] * points[:, 2]).sum())                       # int z n_z dA (z is linear: exact)
    mass = assemble_elastic_mass_3d(dofs, 3.0)
    shift = np.tile(np.eye(3)[0], (dofs.n_dofs, 1)).ravel()
    checks.add_relative('mass', shift @ (mass @ shift), 3.0 * volume, _EXACT_RTOL)
    geometric = assemble_geometric_stiffness_3d(dofs, np.tile(stress, (mesh.n_elements, 1)))
    work = float(displacement.ravel() @ (geometric @ displacement.ravel()))
    checks.add_relative('geometric_stiffness', work,
                        volume * float(np.trace(_GRADIENT @ _voigt_tensor(stress) @ _GRADIENT.T)), _EXACT_RTOL)
    straight = frustum_mesh(curved=False)
    plain, mapped = (assemble_elastic_stiffness_3d(lagrange_dofs_3d(straight, 2, geometry_order=order), material)
                     for order in (1, 2))
    checks.add('straight_mesh_unchanged', bool(np.array_equal(plain.data, mapped.data)))
    return checks.result(elements=mesh.n_elements, curved_elements=int(curved.sum()))


def _check_tangent(_):
    """TangentAssembler3D on a mesh of straight and curved elements against the one-off pass, its tangent against
    central differences of the force; refusals of curved elements."""
    from ...fem.assembly3d import face_stiffness_blocks_3d
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.elasticity3d import TangentAssembler3D, internal_force_and_tangent_3d
    from ...fem.selftests_curved_surfaces3d import boundary_sides, frustum_mesh
    checks = SubChecks()
    add = checks.add_bound
    mesh = frustum_mesh()
    dofs = lagrange_dofs_3d(mesh, 2, geometry_order=2)
    material = _isotropic(mesh)
    rng = np.random.default_rng(8)
    points = dofs.dof_points()
    displacement = 0.05 * np.sin(points @ rng.standard_normal((3, 3)))
    expected_force, expected = internal_force_and_tangent_3d(dofs, displacement, material)
    for kernel in (True, False):
        assembler = TangentAssembler3D(dofs, material, element_kernel=kernel)
        force, data = assembler.force_and_tangent(displacement)
        name = 'kernel' if kernel else 'batched'
        add(f'force_{name}', max_relative_error(force, expected_force), _EQUAL_RTOL)
        difference = assembler.full(data) - expected
        add(f'tangent_{name}', float(np.abs(difference.data).max(initial=0.0)) / float(np.abs(expected.data).max()),
            _EQUAL_RTOL)
    direction = np.cos(points @ rng.standard_normal((3, 3)))
    step = 1e-5
    slope = (assembler.force(displacement + step * direction)
             - assembler.force(displacement - step * direction)) / (2.0 * step)
    add('tangent_is_slope', max_relative_error(expected @ direction.ravel(), slope), 1e-6)
    checks.add_raises('device_refused', lambda: TangentAssembler3D(dofs, material, device=True))
    checks.add_raises('face_gradient_refused', lambda: face_stiffness_blocks_3d(dofs, boundary_sides(mesh)[0]))
    return checks.result()


# ---- breathing mode of a free elastic sphere: tan(x) / x = 1 - x^2 c_p^2 / (4 c_s^2) inverted, x = omega R / c_p ----
_SPHERE_CELLS = 6                  # Kuhn cells per side of the cube mapped to the ball (6 x 6^3 elements)
_SPHERE_MODES = 20                 # nearest modes searched for the radial one
_BREATHING_TOLERANCE = 0.01       # curved elements (uncalibrated)
_BREATHING_GAIN = 4.0              # straight / curved error (uncalibrated)


def _breathing_root(lame):
    """First root x > 0 of tan(x) (1 - x^2 c_p^2 / (4 c_s^2)) = x (a traction-free sphere, u_r ~ j_1(k_p r))."""
    from scipy.optimize import brentq
    ratio = (lame[0] + 2.0 * lame[1]) / (4.0 * lame[1])
    return brentq(lambda x: math.tan(x) * (1.0 - ratio * x * x) - x, 2.0, 3.0)


def _check_breathing(_):
    """Radial mode of a unit sphere (lambda = mu = rho = 1) on ball_mesh, straight and curved."""
    from scipy.sparse.linalg import eigsh

    from ...fem.curved3d import curved_mesh
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.elasticity3d import assemble_elastic_mass_3d, assemble_elastic_stiffness_3d
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    lame = (1.0, 1.0)
    exact = _breathing_root(lame) * math.sqrt(lame[0] + 2.0 * lame[1])
    straight = ball_mesh(_SPHERE_CELLS)
    found = {}
    for name, mesh in (('straight', straight), ('curved', curved_mesh(straight, [sphere_surface()]))):
        dofs = lagrange_dofs_3d(mesh, 2, geometry_order=2)
        stiffness = assemble_elastic_stiffness_3d(dofs, _isotropic(mesh, lame))
        mass = assemble_elastic_mass_3d(dofs, 1.0)
        values, vectors = eigsh(stiffness.tocsc(), k=_SPHERE_MODES, M=mass.tocsc(), sigma=0.98 * exact ** 2)
        radial = dofs.dof_points().ravel()                      # u = r: the breathing mode overlaps it, others do not
        share = np.abs(radial @ (mass @ vectors))
        found[name] = math.sqrt(float(values[int(np.argmax(share))]))
    errors = {name: abs(value / exact - 1.0) for name, value in found.items()}
    checks = SubChecks()
    checks.add_error('curved', errors['curved'], _BREATHING_TOLERANCE)
    checks.add_bound('gain', errors['straight'] / errors['curved'], _BREATHING_GAIN, at_least=True)
    return checks.result(omega=found, expected=exact, errors=errors)


# ---- solid_fem3d_curved_tube: a quarter tube a < r < b under internal pressure, plane strain (Lame) ----
_UM = 1e-6
_TUBE = (1.0 * _UM, 2.0 * _UM)               # inner and outer radius
_TUBE_SIDE = 2.4 * _UM
_TUBE_HEIGHT = 0.4 * _UM
_TUBE_CELL = 0.4 * _UM
_TUBE_PRESSURE = 1e6
_TUBE_ELASTIC = (100e9, 0.3)
_TUBE_PROBE = (1.5 * _UM, math.radians(40.0))
_TUBE_TOLERANCE = 0.008                      # curved elements at 0.4 a (uncalibrated)
_TUBE_GAIN = 3.0                             # straight / curved error (uncalibrated)


def _tube_spec(geometry_order):
    inner, outer = _TUBE
    radius, angle = _TUBE_PROBE
    spec = _solid_spec(
        f'Self-test: pressurised tube on swept tetrahedra (geometry order {geometry_order})',
        (_TUBE_SIDE, _TUBE_SIDE, _TUBE_HEIGHT),
        [MaterialSpec('wall', properties=_elastic(*_TUBE_ELASTIC), selection=['tube']),
         MaterialSpec('hole_void', properties={'youngs_modulus': 0.0}, selection=['hole'])],
        [FeatureSpec('rollers', 'roller', ['x_lo', 'y_lo', 'z_lo', 'z_hi']),
         FeatureSpec('fluid', 'boundary_load', ['hole'], {'t_z': 0.0, 'pressure': _TUBE_PRESSURE}),
         FeatureSpec('wall_probe', 'solid_probe', ['p'], {'component': 'u_abs'})],
        [GeometrySpec('tube', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': outer}),
         GeometrySpec('hole', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': inner}),
         GeometrySpec('p', 'point', {'x': radius * math.cos(angle), 'y': radius * math.sin(angle),
                                     'z': 0.5 * _TUBE_HEIGHT})])
    spec.meshes = [MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_TUBE_CELL,
                            mesher='builtin', sweep_axis='z', curvature_factor=0.4, geometry_order=geometry_order)]
    spec.derived_values = [DerivedValueSpec('moment', 'x', ['tube'], 'integral')]
    return spec


def _check_tube(results_by_name):
    """u_r(r) = (1 + nu) / E p a^2 / (b^2 - a^2) ((1 - 2 nu) r + b^2 / r); int x dV over the quarter disc r < b = b^3 h
    / 3 (the derived value follows the curved elements)."""
    inner, outer = _TUBE
    youngs, nu = _TUBE_ELASTIC
    radius = _TUBE_PROBE[0]
    exact = ((1.0 + nu) / youngs * _TUBE_PRESSURE * inner ** 2 / (outer ** 2 - inner ** 2)
             * ((1.0 - 2.0 * nu) * radius + outer ** 2 / radius))
    moment = outer ** 3 * _TUBE_HEIGHT / 3.0
    errors = {name: abs(last_value(results, 'solid', 'wall_probe') / exact - 1.0)
              for name, results in results_by_name.items()}
    checks = SubChecks()
    checks.add_error('curved', errors['curved'], _TUBE_TOLERANCE)
    checks.add_bound('gain', errors['straight'] / errors['curved'], _TUBE_GAIN, at_least=True)
    checks.add_relative('moment', results_by_name['curved'].summary()['derived']['moment'], moment, 1e-3)
    return checks.result(errors=errors, expected=exact)


CURVED_SOLID_3D_CASES = (
    SelfTestCase(
        name='solid_curved3d_patch',
        label='Solid mechanics 3D on curved tetrahedra: patch test, rigid motions, loads',
        description='CPU: a tapered elliptic column of straight and curved quadratic elements. A linear displacement '
                    'has its uniform strain at random points and K u equals the nodal forces of sigma n over the '
                    'curved boundary (true normals), the load of the uniform stress and, for a uniform compression, '
                    'the pressure load; six rigid motions give no force; total mass = rho V; the geometric stiffness '
                    'work of the linear field = V tr(G sigma G^T) (all 1e-10); on the straight mesh geometry order 2 '
                    'gives the identical matrix. error = number of failed sub-checks, tolerance 0.',
        specs=dict, check=_check_patch, max_wall_time=60.0),
    SelfTestCase(
        name='solid_curved3d_tangent',
        label='Solid mechanics 3D on curved tetrahedra: Newton force and tangent',
        description='CPU: on the same column at a finite displacement, TangentAssembler3D (element kernel and batched '
                    'form) equals the one-off assembly (1e-12) and the tangent the central difference of the force '
                    '(1e-6); a device assembler and face gradient terms on curved faces raise. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=dict, check=_check_tangent, max_wall_time=60.0),
    SelfTestCase(
        name='solid_curved3d_breathing_sphere',
        label='Solid mechanics 3D on curved tetrahedra: breathing mode of a sphere',
        description='CPU: the radial mode of a free elastic sphere (lambda = mu) on '
                    f'{6 * _SPHERE_CELLS ** 3} quadratic tetrahedra (Kuhn cube mapped to the ball) against the root of '
                    'tan x (1 - x^2 c_p^2 / (4 c_s^2)) = x, x = omega R / '
                    f'c_p: curved elements within {_BREATHING_TOLERANCE:g} and >= {_BREATHING_GAIN:g} x closer than '
                    'straight ones (uncalibrated). error = number of failed sub-checks, tolerance 0.',
        specs=dict, check=_check_breathing, max_wall_time=60.0),
    SelfTestCase(
        name='solid_fem3d_curved_tube',
        label='Solid mechanics 3D: pressurised tube on curved swept tetrahedra',
        description=f'Quarter tube (radii {_TUBE[0] / _UM:g} and {_TUBE[1] / _UM:g} um, rollers on both end faces: '
                    f'plane strain) under the pressure {_TUBE_PRESSURE:g} Pa on the hole surface (boundary_load '
                    f'pressure on the hole object), swept builtin mesh of {_TUBE_CELL / _UM:g} um, geometry_order 1 '
                    f'and 2, against the Lame solution at r = {_TUBE_PROBE[0] / _UM:g} um: curved within '
                    f'{_TUBE_TOLERANCE:g} and >= {_TUBE_GAIN:g} x closer than straight (uncalibrated); the derived '
                    'integral of x over the quarter disc follows the curved elements (1e-3).',
        specs=lambda: {'straight': _tube_spec(1), 'curved': _tube_spec(2)}, check=_check_tube),
)
