"""Self-test of fem.interface_layers (CPU; specs() empty, check({}) solves directly on structured meshes, no gmsh):
the dof split topology (film across, ending inside, a T junction), the jump term's pattern / row sums / complex
scaling, and series-resistance closed forms of a resistive film through FEMDiffusionSystem / FEMDiffusionSystem3D
add_interface_layer (planar strip P1 / P2, axisymmetric coax P2, 3D box P1 / P2). error = number of failed
sub-checks (tolerance 0), values in details."""
import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks

_EXACT_RTOL = 1e-10          # piecewise linear fields through a host SuperLU solve
_COAX_RTOL = 1e-3            # P2, 16 geometric radial cells (h / r ~ 0.09) against the logarithmic closed form
_LENGTH = 1e-3               # strip / box length along x [m]
_WIDTH = 0.5e-3              # strip width / box side [m]
_SIGMA = 2.0                 # bulk conductivity [S/m]
_FILM_SIGMA = 1e-3           # film conductivity [S/m]
_FILM_THICKNESS = 1e-6       # film thickness d [m]: h = sigma_f / d = 1e3 S/m^2 (1 / h ~ 2 L / sigma)
_VOLTAGE = 1.0               # x_lo held at V0, x_hi at 0
_COAX = (1e-3, 2e-3, 4e-3)   # inner radius a, film radius c, outer radius b [m]
_COAX_FILM_H = 4e3           # film conductance per area of the coax [S/m^2]: 1 / (c h) ~ ln 2 / sigma
_COAX_HEIGHT = 0.5e-3        # z extent [m]


def _graded(count, length):
    t = np.linspace(0.0, 1.0, count)
    return length * (t + 0.15 * np.sin(np.pi * t) * t)


def _side_errors(full, values, inner, exact, scale):
    """Max |u_h - u| / scale over every element's local dofs, u = exact(points, element in `inner`)."""
    points = full.dof_points()[full.element_dofs]                  # (m, n, d)
    expected = exact(points, np.broadcast_to(inner[:, None], full.element_dofs.shape))
    return float(np.abs(values[full.element_dofs] - expected).max() / scale)


def _check_split_topology(checks):
    from .interface_layers import interface_facets, split_interface
    from .selftests_harmonic import _rectangle_mesh
    x_edges, y_edges = _graded(7, _LENGTH), _graded(5, _WIDTH)
    mesh = _rectangle_mesh(x_edges, y_edges)
    centroids = mesh.centroids()
    film_x, film_y = x_edges[3], y_edges[2]
    vertical = interface_facets(mesh, centroids[:, 0] < film_x)
    middles = mesh.points[mesh.edges].mean(axis=1)
    lower_half = vertical[middles[vertical, 1] < film_y]
    horizontal = interface_facets(mesh, centroids[:, 1] < film_y)
    horizontal = horizontal[middles[horizontal, 0] > film_x]
    for name, facets, expected in (('across', vertical, (5, 9)), ('ends_inside', lower_half, (2, 4)),
                                   ('t_junction', np.concatenate([vertical, horizontal]), (9, 16))):
        counts = tuple(split_interface(mesh, order, facets).n_copies for order in (1, 2))
        checks.add(f'split_{name}', counts == expected, {'copies_p1_p2': counts, 'expected': expected})
    checks.add_raises('junction_refused', lambda: split_interface(mesh, 1, np.concatenate([vertical, horizontal]),
                                                                  junctions=False))
    checks.add_raises('one_sided_refused', lambda: split_interface(mesh, 1, vertical,
                                                                   centroids[:, 0] < film_x))


def _check_coupling_matrix(checks):
    from .dofs import lagrange_dofs
    from .interface_layers import interface_coupling_matrix, interface_facets, split_dof_map, split_interface
    from .selftests_harmonic import _rectangle_mesh
    x_edges, y_edges = _graded(7, _LENGTH), _graded(5, _WIDTH)
    mesh = _rectangle_mesh(x_edges, y_edges)
    facets = interface_facets(mesh, mesh.centroids()[:, 0] < x_edges[3])
    full = split_dof_map(lagrange_dofs(mesh, 2), split_interface(mesh, 2, facets))
    unit = interface_coupling_matrix(full, facets, 1.0)
    scale = float(np.abs(unit.data).max())
    zero = interface_coupling_matrix(full, facets, 0.0)
    complex_h = 1.0 + 2.0j
    lossy = interface_coupling_matrix(full, facets, complex_h)
    checks.add('pattern_whatever_h', zero.nnz == unit.nnz == lossy.nnz and np.array_equal(zero.indices, unit.indices),
               {'nnz': [zero.nnz, unit.nnz, lossy.nnz]})
    checks.add_error('zero_row_sums', np.abs(np.asarray(unit.sum(axis=1))).max() / scale, 1e-12)
    checks.add_error('complex_scaling', np.max(np.abs((lossy - complex_h * unit).data), initial=0.0) / scale,
                     1e-12)   # exact: the difference stores no entries
    checks.add_raises('unsplit_refused', lambda: interface_coupling_matrix(lagrange_dofs(mesh, 2), facets, 1.0))


def _check_strip(checks):
    """Planar strip x in [0, L], V0 at x_lo, 0 at x_hi, insulated y faces, a film at x_f: J = V0 / (L / sigma + d /
    sigma_f), the jump J d / sigma_f, reactions +-J W, the film current h int (u0 - u1) = J W."""
    from .diffusion import EdgeCondition, FEMDiffusionSystem, coefficient_tensor
    from .interface_layers import facet_trace_dofs, interface_coupling_matrix, interface_facets
    from .selftests_harmonic import _rectangle_mesh
    x_edges, y_edges = _graded(7, _LENGTH), _graded(5, _WIDTH)
    mesh = _rectangle_mesh(x_edges, y_edges)
    film_x = x_edges[3]
    inner = mesh.centroids()[:, 0] < film_x
    facets = interface_facets(mesh, inner)
    h = _FILM_SIGMA / _FILM_THICKNESS
    current = _VOLTAGE / (_LENGTH / _SIGMA + 1.0 / h)
    jump = current / h

    def exact(points, left):
        return _VOLTAGE - current * points[..., 0] / _SIGMA - np.where(left, 0.0, jump)

    tensor = coefficient_tensor(np.full(mesh.n_elements, _SIGMA), np.full(mesh.n_elements, _SIGMA))
    for order in (1, 2):
        system = FEMDiffusionSystem(mesh, order)
        system.add_interface_layer(facets, h)
        system.set_face_condition('x_lo', EdgeCondition('dirichlet', value=_VOLTAGE))
        system.set_face_condition('x_hi', EdgeCondition('dirichlet', value=0.0))
        system.assemble(tensor)
        system.solve()
        checks.add_error(f'strip_field_p{order}', _side_errors(system.full, system.values, inner, exact, _VOLTAGE),
                         _EXACT_RTOL)
        dofs = system.dofs
        u = system.values[dofs.global_ids]
        pairs = mesh.edge_elements[facets].astype(np.int64)
        left = np.where(inner[pairs[:, 0]], pairs[:, 0], pairs[:, 1])
        right = np.where(inner[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
        left_dofs = facet_trace_dofs(dofs, facets, left)
        jumps = u[left_dofs] - u[facet_trace_dofs(dofs, facets, right)]
        checks.add_error(f'strip_jump_p{order}', np.abs(jumps - jump).max() / jump, _EXACT_RTOL,
                         expected=jump, film_thickness=_FILM_THICKNESS, film_sigma=_FILM_SIGMA)
        flow = current * _WIDTH
        inflow = system.inward_flux(system.face_edges('x_lo'), system.face_conditions['x_lo'][0])
        outflow = system.inward_flux(system.face_edges('x_hi'), system.face_conditions['x_hi'][0])
        film = float((interface_coupling_matrix(dofs, facets, h) @ u)[np.unique(left_dofs)].sum())
        checks.add_error(f'strip_current_continuity_p{order}',
                         max(abs(inflow - flow), abs(outflow + flow), abs(film - flow)) / flow, _EXACT_RTOL,
                         inflow=inflow, outflow=outflow, film=film, expected=flow)


def _check_coax(checks):
    """Axisymmetric (r, z) coax, V0 at r = a, 0 at r = b, a film at r = c: per radian and height q = V0 / (ln(c / a) /
    sigma + 1 / (c h) + ln(b / c) / sigma), the jump q / (c h); P2."""
    from .diffusion import EdgeCondition, FEMDiffusionSystem, coefficient_tensor
    from .interface_layers import facet_trace_dofs, interface_facets
    from .selftests_harmonic import _rectangle_mesh
    inner_radius, film_radius, outer_radius = _COAX
    r_edges = inner_radius * (outer_radius / inner_radius) ** np.linspace(0.0, 1.0, 17)
    r_edges[8] = film_radius   # exactly (2 = 4^(8/16) up to round-off)
    mesh = _rectangle_mesh(r_edges, np.linspace(0.0, _COAX_HEIGHT, 3))
    inner = mesh.centroids()[:, 0] < film_radius
    facets = interface_facets(mesh, inner)
    h = _COAX_FILM_H
    q = _VOLTAGE / (np.log(film_radius / inner_radius) / _SIGMA + 1.0 / (film_radius * h)
                    + np.log(outer_radius / film_radius) / _SIGMA)
    jump = q / (film_radius * h)
    system = FEMDiffusionSystem(mesh, 2, axisymmetric=True)
    system.add_interface_layer(facets, h)
    system.set_face_condition('x_lo', EdgeCondition('dirichlet', value=_VOLTAGE))
    system.set_face_condition('x_hi', EdgeCondition('dirichlet', value=0.0))
    system.assemble(coefficient_tensor(np.full(mesh.n_elements, _SIGMA), np.full(mesh.n_elements, _SIGMA)))
    system.solve()
    dofs = system.dofs
    u = system.values[dofs.global_ids]
    pairs = mesh.edge_elements[facets].astype(np.int64)
    left = np.where(inner[pairs[:, 0]], pairs[:, 0], pairs[:, 1])
    right = np.where(inner[pairs[:, 0]], pairs[:, 1], pairs[:, 0])
    jumps = u[facet_trace_dofs(dofs, facets, left)] - u[facet_trace_dofs(dofs, facets, right)]
    checks.add_error('coax_jump', np.abs(jumps - jump).max() / jump, _COAX_RTOL, expected=jump)
    inflow = system.inward_flux(system.face_edges('x_lo'), system.face_conditions['x_lo'][0])
    checks.add_relative('coax_current_per_radian', inflow, q * _COAX_HEIGHT, _COAX_RTOL)


def _check_box(checks):
    """3D box, V0 at x_lo, 0 at x_hi, a film plane at x_f (FEMDiffusionSystem3D, P1 / P2): the strip's piecewise
    linear field and reactions +-J A."""
    from .diffusion import EdgeCondition
    from .diffusion3d import FEMDiffusionSystem3D
    from .interface_layers import interface_facets
    from .mesh3d import structured_box_mesh
    x_edges, cross = _graded(5, _LENGTH), _graded(3, _WIDTH)
    mesh = structured_box_mesh(x_edges, cross, cross)
    film_x = x_edges[2]
    inner = mesh.centroids()[:, 0] < film_x
    facets = interface_facets(mesh, inner)
    h = _FILM_SIGMA / _FILM_THICKNESS
    current = _VOLTAGE / (_LENGTH / _SIGMA + 1.0 / h)
    jump = current / h

    def exact(points, left):
        return _VOLTAGE - current * points[..., 0] / _SIGMA - np.where(left, 0.0, jump)

    tensor = np.broadcast_to(_SIGMA * np.eye(3), (mesh.n_elements, 3, 3))
    for order in (1, 2):
        system = FEMDiffusionSystem3D(mesh, order)
        system.add_interface_layer(facets, h)
        system.set_face_condition('x_lo', EdgeCondition('dirichlet', value=_VOLTAGE))
        system.set_face_condition('x_hi', EdgeCondition('dirichlet', value=0.0))
        system.assemble(tensor)
        system.solve()
        checks.add_error(f'box_field_p{order}', _side_errors(system.full, system.values, inner, exact, _VOLTAGE),
                         _EXACT_RTOL)
        flow = current * _WIDTH ** 2
        checks.add_error(f'box_reactions_p{order}', max(abs(system.face_flux('x_lo') - flow),
                                                        abs(system.face_flux('x_hi') + flow)) / flow, _EXACT_RTOL,
                         expected=flow)


def _check_interface_layers(_):
    checks = SubChecks()
    _check_split_topology(checks)
    _check_coupling_matrix(checks)
    _check_strip(checks)
    _check_coax(checks)
    _check_box(checks)
    return checks.result()


INTERFACE_LAYERS_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_interface_layers', label='FEM: interface layers (thin resistive films)',
        description=('fem.interface_layers on structured meshes (cpu SuperLU, no gmsh). Split topology on a 6 x 4 '
                     'graded triangle strip: a film across it doubles every film node (P1 5 copies, P2 9), a film '
                     'ending inside keeps its end node shared (2 / 4), a T junction gives its junction node two copies '
                     '(9 / 16) and is refused with junctions=False; a film beside a non-member side is refused. The '
                     'jump term keeps one pattern for h = 0, 1, 1 + 2j, has zero row sums and scales with complex h '
                     '(1e-12); an unsplit map is refused. Resistive film (sigma_f = 1e-3 S/m, d = 1 um, bulk sigma '
                     '= 2 S/m) through FEMDiffusionSystem.add_interface_layer: on the 1 x 0.5 mm strip (P1, P2) the '
                     'piecewise linear field of J = V0 / (L / sigma + d / sigma_f), the jump J d / sigma_f, the x-face '
                     'reactions +-J W and the film current h int (u0 - u1) = J W (1e-10); an axisymmetric coax (a, c, '
                     'b = 1, 2, 4 mm, 16 geometric radial cells, P2, h = 4e3 S/m^2) gives the jump q / (c h) and the '
                     'per-radian current q H, q = V0 / (ln(c / a) / sigma + 1 / (c h) + ln(b / c) / sigma) (1e-3); '
                     'FEMDiffusionSystem3D on a 4 x 2 x 2 Kuhn box (P1, P2) the strip field and reactions +-J A '
                     '(1e-10). error = number of failed sub-checks; tolerance 0.'),
        specs=lambda: {}, check=_check_interface_layers, max_wall_time=120.0),
)
