"""Self-tests of the scalar stiffness on an infinite-element layer (CPU, specs() empty, check({}) assembles directly):
fem.assembly.assemble_stiffness with a SplitCoefficient whose varying part is
fem.infinite_elements.InfiniteElementMap.stiffness_coefficient (and through FEMDiffusionSystem.set_infinite_elements),
on polar P2 meshes (an annulus a .. r0 modelled, a ring
/ half-shell r0 .. r0 + w as the layer): a planar line charge ln r' (finite pole), a planar line dipole cos(theta) / r'
and an axisymmetric (r, z) point charge 1 / R' (outer surface at infinity) against the closed forms in the mapped
radius; a complex coefficient keeps its dtype. error = number of failed sub-checks (tolerance 0), values in
details."""
import math

import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks

_INNER = 1e-3            # m, a: the held inner circle
_SURFACE = 2e-3          # m, r0: the layer's inner surface
_WIDTH = 1e-3            # m, w: the layer thickness
_INNER_RINGS = 6         # element rings a .. r0
_LAYER_RINGS = 6         # element rings in the layer
_PLANAR_SECTORS = 32     # element sectors around the planar annulus
_AXIAL_SECTORS = 16      # element sectors over the axisymmetric half annulus (theta -90 .. 90 deg from the r axis)
_FINITE_POLE = 2.0 * _WIDTH   # m, the monopole's pole: the outer surface at r0 + 2 w (ln r' stays finite)
_MONOPOLE_TOLERANCE = 2e-3    # max nodal |u_h - u| / max |u|: P2, smooth mapped ln r'
_DECAY_TOLERANCE = 1e-2       # the same for cos(theta) / r' and 1 / R' (outer surface at infinity: sharper bend)
_COMPLEX_TOLERANCE = 1e-13    # |K(c C) - c K(C)| / |K(C)|, c complex


def _polar_mesh(axisymmetric):
    """(TriangleMesh, layer bool per element) of rings a .. r0 .. r0 + w: the planar annulus (closed in theta)
    or the axisymmetric half annulus in r >= 0 (nodes at theta = +-90 deg exactly on the axis); quads split along one
    diagonal; edges on the circles a, r0 and r0 + w curved (P2 geometry), the other rings straight chords."""
    from .mesh import Curve, build_triangle_mesh
    radii = np.concatenate([np.linspace(_INNER, _SURFACE, _INNER_RINGS + 1),
                            np.linspace(_SURFACE, _SURFACE + _WIDTH, _LAYER_RINGS + 1)[1:]])
    if axisymmetric:
        count = _AXIAL_SECTORS + 1
        angles = -0.5 * math.pi + math.pi * np.arange(count) / _AXIAL_SECTORS
        quads = _AXIAL_SECTORS
    else:
        count = _PLANAR_SECTORS
        angles = 2.0 * math.pi * np.arange(count) / count
        quads = count
    cosines, sines = np.cos(angles), np.sin(angles)
    if axisymmetric:
        cosines[[0, -1]] = 0.0
        sines[[0, -1]] = -1.0, 1.0
    points = np.stack([np.outer(radii, cosines).ravel(), np.outer(radii, sines).ravel()], axis=1)
    sector = np.arange(quads)
    following = (sector + 1) % count
    triangles = []
    for ring in range(len(radii) - 1):
        low, high = ring * count, (ring + 1) * count
        triangles.append(np.stack([low + sector, high + sector, high + following], axis=1))
        triangles.append(np.stack([low + sector, high + following, low + following], axis=1))
    triangles = np.concatenate(triangles)   # ring band by band: band = element // (2 quads)
    curved_rings = (0, _INNER_RINGS, len(radii) - 1)
    curves = tuple(Curve(0.0, 0.0, float(radii[ring]), float(radii[ring])) for ring in curved_rings)
    pairs = np.concatenate([np.stack([ring * count + sector, ring * count + following], axis=1)
                            for ring in curved_rings])
    ids = np.repeat(np.arange(len(curved_rings)), quads)
    extent = float(radii[-1])
    mesh = build_triangle_mesh(points, triangles, curves=curves, curved_pairs=pairs, curved_ids=ids,
                               window=(0.0 if axisymmetric else -extent, -extent, extent, extent))
    layer = np.arange(mesh.n_elements) // (2 * quads) >= _INNER_RINGS
    return mesh, layer


def _mapped_radius(rho, pole):
    """r'(rho): rho inside r0, r0 + s P / (P - s) at depth s = rho - r0 beyond it (the module's map written out)."""
    depth = np.maximum(rho - _SURFACE, 0.0)
    return np.where(rho > _SURFACE, _SURFACE + depth * pole / (pole - depth), rho)


def _circle_dofs(mesh, dofs, radius):
    """Sorted dofs of the boundary edges whose both nodes lie on the circle of `radius` about the origin."""
    edges = mesh.boundary_edges()
    rho = np.hypot(mesh.points[:, 0], mesh.points[:, 1])[mesh.edges[edges]]
    return dofs.edge_dofs(edges[(np.abs(rho - radius) <= 1e-9 * radius).all(axis=1)])


def _solve_layer(mesh, layer, axisymmetric, pole, exact, outer_value, tensor=None):
    """(nodal error / max |u| over the non-outer dofs, stiffness) of the layer problem: u = exact on r = a, outer_value
    on the outer surface, the mapped stiffness of `tensor` (None: the identity) through a SplitCoefficient."""
    from scipy.sparse.linalg import spsolve

    from .assembly import SplitCoefficient, assemble_stiffness, eliminate_dirichlet, stiffness_degree
    from .dofs import lagrange_dofs
    from .infinite_elements import infinite_element_map
    dofs = lagrange_dofs(mesh, 2)
    mapping = infinite_element_map(mesh.points, mesh.triangles, np.ones(mesh.n_elements, dtype=bool), layer,
                                   'spherical' if axisymmetric else 'cylindrical', (0.0, 0.0), pole_distance=pole,
                                   axisymmetric=axisymmetric)
    if tensor is None:
        tensor = np.broadcast_to(np.eye(2), (mesh.n_elements, 2, 2))
    coefficient = SplitCoefficient(tensor, mapping.stiffness_coefficient(tensor, axisymmetric), mapping.layer,
                                   degree=mapping.quadrature_degree(stiffness_degree(dofs, axisymmetric)))
    stiffness = assemble_stiffness(dofs, coefficient, axisymmetric=axisymmetric)
    inner = _circle_dofs(mesh, dofs, _INNER)
    outer = _circle_dofs(mesh, dofs, _SURFACE + _WIDTH)
    points = dofs.dof_points()
    reachable = np.ones(dofs.n_dofs, dtype=bool)
    reachable[outer] = False
    expected = np.full(dofs.n_dofs, float(outer_value))
    rho = np.hypot(points[reachable, 0], points[reachable, 1])
    expected[reachable] = exact(_mapped_radius(rho, pole), np.arctan2(points[reachable, 1], points[reachable, 0]))
    fixed = np.concatenate([inner, outer])
    system = eliminate_dirichlet(stiffness, np.zeros(dofs.n_dofs), fixed, expected[fixed])
    values = system.expand(spsolve(system.matrix.tocsc(), system.rhs))
    error = float(np.abs(values - expected)[reachable].max() / np.abs(expected[reachable]).max())
    return error, stiffness


def _check_infinite_stiffness(_):
    from .assembly import SplitCoefficient, assemble_mass
    from .dofs import lagrange_dofs
    checks = SubChecks()
    planar, planar_layer = _polar_mesh(False)
    outer_monopole = _SURFACE + _WIDTH * _FINITE_POLE / (_FINITE_POLE - _WIDTH)
    scale = math.log(outer_monopole / _INNER)
    error, stiffness = _solve_layer(planar, planar_layer, False, _FINITE_POLE,
                                    lambda radius, theta: np.log(radius / _INNER) / scale, 1.0)
    checks.add_error('planar_line_charge_ln_r', error, _MONOPOLE_TOLERANCE)
    error, _ = _solve_layer(planar, planar_layer, False, _WIDTH,
                            lambda radius, theta: _INNER * np.cos(theta) / radius, 0.0)
    checks.add_error('planar_line_dipole_cos_over_r', error, _DECAY_TOLERANCE)
    axial, axial_layer = _polar_mesh(True)
    error, _ = _solve_layer(axial, axial_layer, True, _WIDTH, lambda radius, theta: _INNER / radius, 0.0)
    checks.add_error('axisymmetric_point_charge_1_over_r', error, _DECAY_TOLERANCE)
    factor = 1.0 - 0.5j
    tensor = factor * np.broadcast_to(np.eye(2), (planar.n_elements, 2, 2))
    _, complex_stiffness = _solve_layer(planar, planar_layer, False, _FINITE_POLE,
                                        lambda radius, theta: np.log(radius / _INNER) / scale, 1.0, tensor)
    checks.add('complex_dtype_kept', np.iscomplexobj(complex_stiffness.data), str(complex_stiffness.dtype))
    difference = abs(complex_stiffness - factor * stiffness).max() / abs(stiffness).max()
    checks.add_error('complex_scaling', difference, _COMPLEX_TOLERANCE)
    split = SplitCoefficient(1.0, lambda points, elements: np.ones(points.shape[:2]), planar_layer)
    checks.add_raises('mass_refuses_split', lambda: assemble_mass(lagrange_dofs(planar, 2), split))
    _check_system_layer(checks, planar, planar_layer)
    return checks.result()


def _check_system_layer(checks, mesh, layer):
    """The planar line dipole through FEMDiffusionSystem.set_infinite_elements (stretch hook of the 2D assembly): the
    held outer-surface dofs it finds are those of the r0 + w circle, u = a cos(theta) / r' with only the inner circle
    held by add_fixed_dofs; a loss on the layer is refused at assembly."""
    from .diffusion import FEMDiffusionSystem
    from .infinite_elements import infinite_element_map
    system = FEMDiffusionSystem(mesh, 2, None, backend='cpu')
    mapping = infinite_element_map(mesh.points, mesh.triangles, system.window_elements, layer, 'cylindrical',
                                   (0.0, 0.0), pole_distance=0.0)
    outer = system.set_infinite_elements(mapping)
    expected_outer = _circle_dofs(mesh, system.full, _SURFACE + _WIDTH)
    checks.add('system_outer_surface_held', np.array_equal(outer, expected_outer),
               {'held': int(outer.size), 'circle': int(expected_outer.size)})
    points = system.full.dof_points()
    reachable = np.ones(system.full.n_dofs, dtype=bool)
    reachable[expected_outer] = False
    rho, theta = np.hypot(points[:, 0], points[:, 1]), np.arctan2(points[:, 1], points[:, 0])
    expected = np.zeros(system.full.n_dofs)
    expected[reachable] = _INNER * np.cos(theta[reachable]) / _mapped_radius(rho[reachable], _WIDTH)
    inner = _circle_dofs(mesh, system.full, _INNER)
    system.add_fixed_dofs(inner, expected[inner])
    identity = np.broadcast_to(np.eye(2), (mesh.n_elements, 2, 2))
    system.assemble(identity)
    system.solve()
    error = float(np.abs(system.values - expected)[reachable].max() / np.abs(expected[reachable]).max())
    checks.add_error('system_line_dipole_cos_over_r', error, _DECAY_TOLERANCE)
    system.add_loss(layer, 1.0, 0.0)
    checks.add_raises('system_layer_loss_refused', lambda: system.assemble(identity), NotImplementedError)


INFINITE_ELEMENTS_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_infinite_scalar_stiffness',
        label='FEM infinite elements: mapped scalar stiffness (planar, axisymmetric)',
        description=(
            'CPU checks of the 2D scalar stiffness on an infinite-element layer (assemble_stiffness of a '
            'SplitCoefficient: plain elements by reference matrices, the layer by stiffness_coefficient at its '
            f'quadrature degree). P2 polar meshes: held circle a = {_INNER * 1e3:g} mm, layer from r0 = '
            f'{_SURFACE * 1e3:g} mm, thickness {_WIDTH * 1e3:g} mm, {_INNER_RINGS} + {_LAYER_RINGS} element rings, '
            f'{_PLANAR_SECTORS} sectors (planar) / {_AXIAL_SECTORS} over the half annulus (axisymmetric), the circles '
            'a, r0, r0 + w curved. Planar cylindrical layer: a line charge, u = ln(r\' / a) with the pole at 2 w '
            f'(outer surface at r0 + 2 w, held), max nodal error / max |u| <= {_MONOPOLE_TOLERANCE:g}; a line dipole, '
            'u = a cos(theta) / r\' with the outer surface at infinity (u = 0 there), and an axisymmetric (r, z) '
            f'spherical layer (r\' / r weight) with a point charge, u = a / R\', both <= {_DECAY_TOLERANCE:g}; r\' the '
            'mapped radius written out in the test. A complex coefficient (1 - 0.5j) keeps its dtype and scales the '
            'matrix '
            f'({_COMPLEX_TOLERANCE:g}); assemble_mass refuses a SplitCoefficient. The line dipole again through '
            'FEMDiffusionSystem.set_infinite_elements (the 2D assembly\'s stretch hook): the held outer-surface dofs '
            'it finds are those of the r0 + w circle, the solution within the same tolerance, a loss on the layer '
            'refused. error = number of failed '
            'sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_infinite_stiffness,
        max_wall_time=60.0),
)
