"""Self-tests of the Nedelec surface terms on tetrahedra (fem.nedelec_faces3d; CPU, specs() empty, check({}) on a
graded Kuhn box, no gmsh): face selections and normals, the tangential mass / load of a constant field, traces against
the volume basis from both neighbours, normal curls (thin-gap blocks) likewise, and the exact 2D port-face dof map
(fem_modes numbering) for degree 1 and 2. error = number of failed sub-checks (tolerance 0), values in details."""
import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks, max_relative_error
from .selftests_harmonic import _graded

_LENGTH = 1e-6                    # box side [m]
_SCALES = (1.0, 0.8, 1.2)         # x, y, z box sides / _LENGTH
_AREA_RTOL = 1e-12
_INTEGRAL_RTOL = 1e-12            # face mass / load / overlap of exactly represented fields
_TRACE_RTOL = 1e-12               # trace values from two routes / max |value|
_TRACE_DEGREE = 4                 # face rule of the trace comparisons
_COEFFICIENT = 2.0 - 0.5j         # complex face coefficient (surface impedance-like)
_CONSTANT_E = np.array([0.3, -1.1, 0.7])
_CONSTANT_G = np.array([-0.4, 0.9, 0.25])
_OUTWARD = {(0, 'lo'): -1.0, (0, 'hi'): 1.0, (1, 'lo'): -1.0, (1, 'hi'): 1.0, (2, 'lo'): -1.0, (2, 'hi'): 1.0}
_SEED = 11


def _box():
    """(graded Kuhn box mesh 3 x 3 x 3 cells, (x_edges, y_edges, z_edges))."""
    from .mesh3d import structured_box_mesh
    axes = tuple(_graded(4, _LENGTH) * scale for scale in _SCALES)
    return structured_box_mesh(*axes), axes


def _constant_coefficients(mesh, degree, vector):
    """Nedelec coefficients of the constant field `vector` (exactly in both spaces): Whitney dofs int E . t = E .
    (x_hi - x_lo); degree 2 from them by W_ab = (L_a + L_b + L_c + L_d) W_ab: both edge slots w_ab, face (p, q, r)
    slot 0 w_qr - w_pq, slot 1 -w_pr - w_pq (L_p W_qr = F0, L_q W_pr = -F1, L_r W_pq = -F0 - F1)."""
    from .dofs3d import _face_edges
    whitney = (mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]]) @ vector
    if degree == 1:
        return whitney
    edges = _face_edges(mesh, np.arange(mesh.n_faces))   # (n_faces, 3): pq, pr, qr
    face_coefficients = np.stack([whitney[edges[:, 2]] - whitney[edges[:, 0]],
                                  -whitney[edges[:, 1]] - whitney[edges[:, 0]]], axis=1)
    return np.concatenate([np.repeat(whitney, 2), face_coefficients.ravel()])


def _volume_traces(faces, dofs, coefficients, degree):
    """(k, q, 3) tangential part of a 3D Nedelec field evaluated in each face's owner element by the volume basis
    (fem.elements3d) at the face rule points: the route independent of nedelec_faces3d's face functions."""
    from .elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D, nedelec_basis_3d, tetrahedron_geometry
    from .quadrature3d import triangle_face_rule
    bary, _ = triangle_face_rule(degree)
    corners = REFERENCE_VERTICES_3D[np.array(LOCAL_FACES)[faces.local_faces]]   # (k, 3, 3): owner-local a, b, c
    reference = np.einsum('qi,kic->kqc', bary, corners)
    vectors, _ = nedelec_basis_3d(dofs.order, reference)                       # (k, q, n, 3)
    geometry = tetrahedron_geometry(faces.mesh, faces.elements)
    physical = np.einsum('kji,kqnj->kqni', geometry.inverse, vectors)
    field = np.einsum('kn,kqni->kqi', coefficients[dofs.element_dofs[faces.elements]], physical)
    normals = faces.normals[:, None, :]
    return field - np.einsum('kqi,kqi->kq', field, np.broadcast_to(normals, field.shape))[..., None] * normals


def _volume_normal_curls(faces, dofs, coefficients, degree):
    """(k, q) n . curl of a 3D Nedelec field from the owner element's volume curls (contravariant Piola) at the face
    rule points: the route independent of nedelec_faces3d's normal-curl table."""
    from .elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D, nedelec_basis_3d, tetrahedron_geometry
    from .quadrature3d import triangle_face_rule
    bary, _ = triangle_face_rule(degree)
    corners = REFERENCE_VERTICES_3D[np.array(LOCAL_FACES)[faces.local_faces]]   # (k, 3, 3): owner-local a, b, c
    _, curls = nedelec_basis_3d(dofs.order, np.einsum('qi,kic->kqc', bary, corners))   # (k, q, n, 3)
    geometry = tetrahedron_geometry(faces.mesh, faces.elements)
    physical = np.einsum('kij,kqnj->kqni', geometry.jacobian, curls) / geometry.determinant[:, None, None, None]
    field = np.einsum('kn,kqni->kqi', coefficients[dofs.element_dofs[faces.elements]], physical)
    return np.einsum('kqi,ki->kq', field, faces.normals)


def _plane_traces(port, nedelec2d, coefficients, degree):
    """((k, q, 3) global vectors of a 2D Nedelec field at the face rule points, (k, q, 3) global points of the 2D
    element map there): fem.elements on PortFace.mesh, reference points from the face barycentrics (a, b, c) through
    the stored triangle order ((a, b, c) -> (xi, eta) = (L_b, L_c); swapped (b, a, c) -> (L_a, L_c))."""
    from .elements import element_geometry, nedelec_basis, piola_vectors
    from .quadrature3d import triangle_face_rule
    bary, _ = triangle_face_rule(degree)
    mesh = port.mesh
    reference = np.where(port.swapped[:, None, None], bary[None, :, [0, 2]], bary[None, :, [1, 2]])
    elements = np.arange(mesh.n_elements)
    geometry = element_geometry(mesh, elements, reference, order=1)
    vectors, _ = nedelec_basis(nedelec2d.order, reference, mesh.edge_signs[elements][:, None, :])
    physical = piola_vectors(vectors, geometry.inverse)                        # (k, q, n, 2)
    field = np.einsum('kqnc,kn->kqc', physical, coefficients[nedelec2d.element_dofs])
    return port.vectors_3d(field), port.points_3d(geometry.points)


def _sparse_error(matrix, reference) -> float:
    """max |matrix - reference| / max |reference| of two sparse matrices."""
    return float(abs(matrix - reference).max()) / float(abs(reference).max())


def _check_selection(_):
    """Face selections: box sides, rectangles, interior planes, region surfaces; areas, owners and normals."""
    from .nedelec_faces3d import face_set, plane_faces, port_frame, region_faces

    checks = SubChecks()
    add = checks.add_bound
    mesh, axes = _box()
    sides = np.array([edges[-1] for edges in axes])
    for axis in range(3):
        u, v = port_frame(axis)
        side_area = sides[u] * sides[v]
        for end, position in (('lo', 0.0), ('hi', sides[axis])):
            faces = plane_faces(mesh, axis, position)
            add(f'side_area_{"xyz"[axis]}_{end}', abs(faces.areas.sum() / side_area - 1.0), _AREA_RTOL)
            expected = np.zeros(3)
            expected[axis] = _OUTWARD[(axis, end)]
            add(f'side_normal_{"xyz"[axis]}_{end}', float(np.abs(faces.normals - expected).max()), 0.0)
    u_edges, v_edges = axes[1], axes[2]   # x_lo rectangle on grid lines: (y0, z1) .. (y2, z3)
    rectangle = plane_faces(mesh, 0, 0.0, bounds=(u_edges[0], v_edges[1], u_edges[2], v_edges[3]))
    add('rectangle_area', abs(rectangle.areas.sum() / ((u_edges[2] - u_edges[0]) * (v_edges[3] - v_edges[1])) - 1.0),
        _AREA_RTOL)
    checks.add_raises('rectangle_cutting_faces_refused', lambda: plane_faces(
        mesh, 0, 0.0, bounds=(u_edges[0], v_edges[0], 0.5 * (u_edges[1] + u_edges[2]), v_edges[3])))
    inner = axes[1][2]
    checks.add_raises('interior_plane_needs_inside', lambda: plane_faces(mesh, 1, inner))
    for inside in (1, -1):
        faces = plane_faces(mesh, 1, inner, inside=inside)
        add(f'interior_area_inside_{inside:+d}', abs(faces.areas.sum() / (sides[0] * sides[2]) - 1.0), _AREA_RTOL)
        add(f'interior_normal_inside_{inside:+d}', float(np.abs(faces.normals[:, 1] + inside).max()), 0.0)
        owner_side = np.sign(mesh.centroids(faces.elements)[:, 1] - inner)
        add(f'interior_owner_side_{inside:+d}', float(np.count_nonzero(owner_side != inside)), 0.0)
    member = mesh.centroids()[:, 0] < axes[0][2]
    half = np.array([axes[0][2], sides[1], sides[2]])
    surface = region_faces(mesh, member)
    add('region_surface_area', abs(surface.areas.sum() / (2.0 * (half[0] * half[1] + half[1] * half[2]
                                                                 + half[2] * half[0])) - 1.0), _AREA_RTOL)
    add('region_owner_member', float(np.count_nonzero(~member[surface.elements])), 0.0)
    centre = 0.5 * half   # the half box is convex: outward normals point away from its centre
    face_centres = mesh.points[surface.nodes].mean(axis=1)
    add('region_normals_outward', float(np.count_nonzero(np.einsum('kc,kc->k', surface.normals,
                                                                   face_centres - centre) <= 0.0)), 0.0)
    whole = region_faces(mesh, np.ones(mesh.n_elements, dtype=bool))
    add('box_surface_area', abs(whole.areas.sum() / (2.0 * (sides[0] * sides[1] + sides[1] * sides[2]
                                                            + sides[2] * sides[0])) - 1.0), _AREA_RTOL)
    interior = np.flatnonzero(mesh.face_elements[:, 1] >= 0)[:3]
    stranger = np.array([next(element for element in range(mesh.n_elements) if element not in mesh.face_elements[face])
                         for face in interior])   # an element adjacent to none of the faces
    checks.add_raises('foreign_owner_refused', lambda: face_set(mesh, interior, stranger))
    return checks.result(elements=mesh.n_elements, faces=mesh.n_faces)


def _check_terms(_):
    """Tangential mass / load / overlap of a constant field (degree 1, 2) on the box surface and a side, every
    coefficient form; traces and normal curls against the volume basis from both owners of interior faces; the
    normal-curl blocks against the squared values."""
    from .dofs3d import nedelec_dofs_3d
    from .nedelec_faces3d import (assemble_tangential_load, assemble_tangential_mass, face_local_dofs, face_overlap,
                                  normal_curl_blocks, normal_curl_values, plane_faces, region_faces, trace_values)

    checks = SubChecks()
    add = checks.add_bound
    mesh, axes = _box()
    rng = np.random.default_rng(_SEED)
    surface = region_faces(mesh, np.ones(mesh.n_elements, dtype=bool))
    side = plane_faces(mesh, 2, axes[2][-1])
    inner = axes[1][1]
    for degree in (1, 2):
        dofs = nedelec_dofs_3d(mesh, degree)
        field = _constant_coefficients(mesh, degree, _CONSTANT_E)
        for name, faces in (('surface', surface), ('z_hi', side)):
            normals = faces.normals
            tangential = _CONSTANT_E[None, :] - (normals @ _CONSTANT_E)[:, None] * normals   # per face
            exact_mass = _COEFFICIENT * float(np.sum(faces.areas * np.einsum('kc,kc->k', tangential, tangential)))
            mass = assemble_tangential_mass(faces, dofs, _COEFFICIENT)
            add(f'mass_{name}_p{degree}', abs(complex(field @ (mass @ field)) / exact_mass - 1.0), _INTEGRAL_RTOL)
            rows = assemble_tangential_mass(faces, dofs, np.full(len(faces), _COEFFICIENT))
            points = assemble_tangential_mass(faces, dofs, lambda p, f: np.full(p.shape[:2], _COEFFICIENT))
            add(f'mass_forms_{name}_p{degree}', max(_sparse_error(rows, mass), _sparse_error(points, mass)),
                _INTEGRAL_RTOL)
            add(f'mass_symmetric_{name}_p{degree}', _sparse_error(mass.T.tocsr(), mass), _INTEGRAL_RTOL)
            exact_load = float(np.sum(faces.areas * (tangential @ _CONSTANT_G)))
            load = assemble_tangential_load(faces, dofs, lambda p, f: np.broadcast_to(_CONSTANT_G, p.shape))
            sampled = faces.rule_points(degree + 2)[0]
            given = assemble_tangential_load(faces, dofs, np.broadcast_to(_CONSTANT_G, sampled.shape).copy())
            add(f'load_{name}_p{degree}', max(abs(float(field @ load) / exact_load - 1.0),
                                              abs(float(field @ given) / exact_load - 1.0)), _INTEGRAL_RTOL)
            exact_cross = float(np.sum(faces.areas * (np.cross(normals, _CONSTANT_E) @ _CONSTANT_G)))
            # absolute error over sum A |E| |g|: on the closed surface sum A n = 0, so the cross integral is 0 there
            cross_scale = float(np.sum(faces.areas)) * float(np.linalg.norm(_CONSTANT_E) * np.linalg.norm(_CONSTANT_G))
            cross = assemble_tangential_load(faces, dofs, lambda p, f: np.broadcast_to(_CONSTANT_G, p.shape),
                                             kind='cross')
            add(f'cross_load_{name}_p{degree}', abs(float(field @ cross) - exact_cross) / cross_scale, _INTEGRAL_RTOL)
            overlap = face_overlap(faces, dofs, field, lambda p, f: np.broadcast_to(_CONSTANT_G, p.shape))
            cross_overlap = face_overlap(faces, dofs, field, lambda p, f: np.broadcast_to(_CONSTANT_G, p.shape),
                                         kind='cross')
            add(f'overlap_{name}_p{degree}', max(abs(overlap.real / exact_load - 1.0) + abs(overlap.imag),
                                                 abs(cross_overlap - exact_cross) / cross_scale), _INTEGRAL_RTOL)
            traces = trace_values(faces, dofs, field)
            add(f'constant_trace_{name}_p{degree}',
                max_relative_error(traces, np.broadcast_to(tangential[:, None, :], traces.shape)), _TRACE_RTOL)
        coefficients = rng.standard_normal(dofs.n_dofs)
        for inside in (1, -1):
            faces = plane_faces(mesh, 1, inner, inside=inside)
            add(f'volume_trace_inside_{inside:+d}_p{degree}',
                max_relative_error(trace_values(faces, dofs, coefficients, _TRACE_DEGREE),
                                   _volume_traces(faces, dofs, coefficients, _TRACE_DEGREE)), _TRACE_RTOL)
        add(f'volume_trace_surface_p{degree}',
            max_relative_error(trace_values(surface, dofs, coefficients, _TRACE_DEGREE),
                               _volume_traces(surface, dofs, coefficients, _TRACE_DEGREE)), _TRACE_RTOL)
        # normal curl (the thin-gap B_n): values against the owners' volume curls, blocks against the values squared
        for name, faces in (('inside_+1', plane_faces(mesh, 1, inner, inside=1)),
                            ('inside_-1', plane_faces(mesh, 1, inner, inside=-1)), ('surface', surface)):
            values, _ = normal_curl_values(faces, dofs, coefficients, _TRACE_DEGREE)
            add(f'normal_curl_{name}_p{degree}',
                max_relative_error(values, _volume_normal_curls(faces, dofs, coefficients, _TRACE_DEGREE)),
                _TRACE_RTOL)
        weights = 0.5 + rng.random(len(surface))
        local = coefficients[face_local_dofs(surface, dofs)]
        values, rule_weights = normal_curl_values(surface, dofs, coefficients)
        add(f'normal_curl_blocks_p{degree}',
            abs(float(np.einsum('ki,kij,kj->', local, normal_curl_blocks(surface, degree, weights), local))
                / float(np.einsum('k,kq,kq->', weights, rule_weights, values ** 2)) - 1.0), _INTEGRAL_RTOL)
    return checks.result(elements=mesh.n_elements, faces=len(surface))


def _check_port_map(_):
    """PortFace: 2D field -> 3D trace coefficients -> traces equal the 2D field; a random 3D field's trace equals the
    2D field of its mode_coefficients; both triangle orders present; boundary and interior planes, degree 1 and 2."""
    from .dofs import nedelec_dofs
    from .dofs3d import nedelec_dofs_3d
    from .nedelec_faces3d import port_face_mesh, trace_values

    checks = SubChecks()
    add = checks.add_bound
    mesh, axes = _box()
    rng = np.random.default_rng(_SEED)
    details = {}
    for name, axis, position, inside in (('x_lo', 0, 0.0, None), ('z_hi', 2, axes[2][-1], None),
                                         ('y_inner', 1, axes[1][2], -1)):
        port = port_face_mesh(mesh, axis, position, inside=inside)
        n_swapped = int(port.swapped.sum())
        details[name] = {'triangles': int(port.mesh.n_elements), 'swapped': n_swapped}
        add(f'both_orders_{name}', float(min(n_swapped, port.mesh.n_elements - n_swapped)), 1.0, at_least=True)
        add(f'triangles_kept_{name}', float(not np.array_equal(
            np.sort(port.nodes[port.mesh.triangles], axis=1), port.face_set.nodes)), 0.0)
        for degree in (1, 2):
            dofs3d = nedelec_dofs_3d(mesh, degree)
            nedelec2d = nedelec_dofs(port.mesh, degree)
            plane = rng.standard_normal(nedelec2d.n_dofs)
            lifted = port.trace_coefficients(dofs3d, nedelec2d, plane)
            expected, points = _plane_traces(port, nedelec2d, plane, _TRACE_DEGREE)
            add(f'points_agree_{name}_p{degree}',
                max_relative_error(points, port.face_set.rule_points(_TRACE_DEGREE)[0]), _TRACE_RTOL)
            add(f'plane_to_trace_{name}_p{degree}',
                max_relative_error(trace_values(port.face_set, dofs3d, lifted, _TRACE_DEGREE), expected), _TRACE_RTOL)
            add(f'round_trip_{name}_p{degree}',
                max_relative_error(port.mode_coefficients(dofs3d, nedelec2d, lifted), plane), 0.0)
            volume = rng.standard_normal(dofs3d.n_dofs)
            restricted = port.mode_coefficients(dofs3d, nedelec2d, volume)
            add(f'trace_to_plane_{name}_p{degree}',
                max_relative_error(_plane_traces(port, nedelec2d, restricted, _TRACE_DEGREE)[0],
                                   trace_values(port.face_set, dofs3d, volume, _TRACE_DEGREE)), _TRACE_RTOL)
    return checks.result(**details)


NEDELEC_FACES_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_nedelec_faces3d_selection',
        label='FEM tetrahedra: Nedelec face sets and normals',
        description='CPU checks of fem.nedelec_faces3d face selections on a graded 3 x 3 x 3 Kuhn box (no gmsh): the '
                    'faces of each box side sum to its area with exact outward normals, a node-aligned x_lo rectangle '
                    'to its area, an interior y plane (owner on the +y / -y side) to the cross-section with normals '
                    'out of the owner, a region surface (elements left of an inner x plane) to the half-box surface '
                    'with member owners and outward normals, the whole region to the box surface (1e-12); refused: a '
                    'rectangle cutting mesh faces, an interior plane without inside, a non-adjacent owner. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_selection,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_nedelec_faces3d_terms',
        label='FEM tetrahedra: Nedelec tangential face mass, load and traces',
        description='CPU checks of the Nedelec surface terms (degree 1 and 2) on the graded Kuhn box: a constant '
                    'field (Whitney dofs, degree 2 from them) gives int kappa |E_t|^2 dS with a complex kappa on the '
                    'box surface and the z_hi side, equal for a number, per-face values and a callable, a symmetric '
                    'matrix; its load int E_t . g, cross load int (n x E) . g (callable and sampled g) and overlaps '
                    'match the exact integrals (cross terms as absolute errors over sum A |E| |g|: zero on the '
                    'closed surface), its traces the tangential part (1e-12); traces of a random field '
                    'equal the volume basis evaluated in the owner element, for both owners of an interior plane and '
                    'on the box surface (1e-12: face functions and orientation), and so do their normal curls n . '
                    'curl A against the volume curls (the thin-gap B_n table), whose face blocks with per-face '
                    'weights give the weighted int B_n^2 dS of the same field (1e-12). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_terms,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_nedelec_faces3d_port_map',
        label='FEM tetrahedra: port face 2D mesh and Nedelec dof map',
        description='CPU checks of fem.nedelec_faces3d.PortFace on the graded Kuhn box (x_lo, z_hi and an interior y '
                    'plane; degree 1 and 2): both stored triangle orders occur, the 2D element map hits the face rule '
                    'points, a random 2D Nedelec field (fem.dofs / fem.elements, the fem_modes numbering) lifted to 3D '
                    'trace coefficients has that field as its 3D trace and restricts back exactly, and the trace of a '
                    'random 3D field equals the 2D field of its mode_coefficients (1e-12). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_port_map,
        max_wall_time=60.0),
)
