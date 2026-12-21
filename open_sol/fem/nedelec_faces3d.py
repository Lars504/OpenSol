"""Surface terms of the tetrahedral Nedelec spaces: face sets (planar port rectangles, region surfaces) with
owner elements and outward normals, tangential traces of the degree 1 / 2 basis, the tangential face mass and load on
the full 3D dof numbering, trace values and overlaps, the normal-curl (B_n) face blocks and values (flat faces), and
the port face as a 2D TriangleMesh with the exact map between its fem.dofs Nedelec dofs (the fem_modes numbering) and
the 3D trace dofs. Host numpy, scipy inside functions."""
# Traces (no owner element needed): on a face with ascending nodes (a, b, c) only the face's own functions have a
# tangential trace (every other one carries L_d of the opposite node, whose tangential gradient vanishes there), and
# grad L_i restricted tangentially is the surface gradient g_i of the face barycentric lambda_i. So every trace is
# sum_p phi_p(lambda) g_p with face-only data: g_a = N x (c - b) / |N|^2, g_b = N x (a - c) / |N|^2, g_c = N x (b - a) /
# |N|^2 (N = (b - a) x (c - a)), Gram g_p . g_r = s_p . s_r / |N|^2 (s = the opposite edge vectors). Face-local order:
#   degree 1: W_ab, W_ac, W_bc (mesh edges, stored lower node first, so they run a -> b, a -> c, b -> c);
#   degree 2: per edge (ab, ac, bc) L_lo W, L_hi W (3D dof 2 edge + slot), then L_a W_bc, L_b W_ca (3D dof 2 n_edges + 2
#   face + slot; L_c W_ab = -(L_a W_bc + L_b W_ca) is their dependent third).
# These are exactly the traces of fem.elements3d's functions (ascending element nodes: local order = global order), so
# every face-local sign is +1 (DofMap3D carries none); FaceSet refuses faces whose nodes are not ascending.
# Port face map (PortFace): 2D nodes = the face nodes renumbered in ascending 3D order (2D lower = 3D lower node, so 2D
# edge dofs, lower -> higher node, equal the 3D edge dofs, sign +1, slots alike). A triangle is stored (a, b, c) when
# that is counter-clockwise in (u, v) = port_frame(axis), else (b, a, c) (`swapped`): fem.elements' interior functions
# L_0 W_12, L_1 W_20 are then (L_a W_bc, L_b W_ca) = (+F0, +F1), resp. (L_b W_ac, L_a W_cb) = (-F1, -F0). The other CCW
# rotations would give the non-permutation (-F0, F0 + F1): never re-order PortFace.mesh triangles. Map rule: 2D entity
# id i (fem.dofs global_ids) -> 3D dof nedelec_map[0][i] with sign nedelec_map[1][i]; c3 = s c2 and c2 = s c3.
# Coefficients of the face terms: a number, one value per FaceSet row (k,), or f(points (m, q, 3), mesh faces (m,)) ->
# (m, q) at the face rule points (called per FACE_CHUNK rows). Unconjugated products throughout (complex symmetric).
# Curved faces (FaceSet.curved: a face edge off its chord, fem.curved3d): their rule points lie on the P2 face, the
# weights carry its area element, normals are per point (FaceSet.point_normals; FaceSet.normals stays the chord
# normal, the side reference) and the traces come from the owner element's P2 map (W = J^-T W_ref per point, the
# tangential part about the point normal; the face-local functions are the same ones: L_d still vanishes on the curved
# face). Every function here handles both; straight rows keep the face-only fast path. Port faces must be flat.
import functools
from dataclasses import dataclass, replace

import numpy as np

from .assembly3d import CURVED_EXTRA_DEGREE, element_blocks_csr
from .dofs3d import _FACE_EDGE_TABLE, _face_edges
from .elements3d import LOCAL_FACES, REFERENCE_VERTICES_3D, nedelec_basis_3d
from .fixed_pattern import scatter_add
from .mesh import FACE_BITS, build_triangle_mesh, side_members, signed_areas
from .mesh3d import plane_slack
from .quadrature3d import triangle_face_rule
from .quality import mesh_quality

FACE_CHUNK = 4096        # FaceSet rows per vectorised block of the per-point paths ((chunk, q <= 12, 9) values)
TRACE_COUNTS = {1: 3, 2: 8}           # face-local Nedelec functions with a tangential trace, per degree
TRACE_KINDS = ('tangential', 'cross')   # load / overlap integrands: W_t . g, or (n x W) . g = W . (g x n)
NORMAL_RTOL = 1e-9       # |n . e_axis| of a plane face must be 1 within this (the face lies in the plane)
_FACE_EDGE_NODES = ((0, 1), (0, 2), (1, 2))   # face-local edges ab, ac, bc (fem.dofs3d._FACE_EDGE_TABLE order)
_FACE_FUNCTIONS = ((0, 1, 2), (1, 2, 0))      # (weight node, i, j) of L_a W_bc and L_b W_ca
# element-local Nedelec indices (fem.elements3d order) of the face-local functions, per local face
_OWNER_LOCAL = {1: np.asarray(_FACE_EDGE_TABLE, dtype=np.int64),
                2: np.array([[2 * edge + slot for edge in edges for slot in (0, 1)] + [12 + 2 * face, 13 + 2 * face]
                             for face, edges in enumerate(_FACE_EDGE_TABLE)], dtype=np.int64)}


@dataclass(frozen=True, eq=False)
class FaceSet:
    """Triangular faces of a TetrahedronMesh with one owner element each (a port's inside element, a region's member
    element): row r is mesh face faces[r]. Build with face_set / plane_faces / region_faces."""
    mesh: object
    faces: np.ndarray        # int64 (k,) mesh faces
    nodes: np.ndarray        # int64 (k, 3) mesh.faces[faces], ascending (a, b, c)
    edges: np.ndarray        # int64 (k, 3) mesh edges ab, ac, bc
    elements: np.ndarray     # int64 (k,) owner element (materials, normal side)
    local_faces: np.ndarray  # int64 (k,) LOCAL_FACES index of the face in its owner
    normals: np.ndarray      # float64 (k, 3) unit normals pointing out of the owner element
    areas: np.ndarray        # float64 (k,) [m^2]
    gradients: np.ndarray    # float64 (k, 3, 3) surface gradients of lambda_a, lambda_b, lambda_c [1/m] (row = node)
    curved: np.ndarray | None = None   # bool (k,): a face edge is curved (module header); None: every row flat

    def __len__(self) -> int:
        return int(self.faces.shape[0])

    def gram(self) -> np.ndarray:
        """(k, 3, 3) g_p . g_r of the surface barycentric gradients [1/m^2]."""
        return np.einsum('kpc,krc->kpr', self.gradients, self.gradients)

    def rule_points(self, degree) -> tuple:
        """(points (k, q, 3) [m], weights (k, q) = rule weight x area [m^2]) of the face rule of `degree`
        (quadrature3d.triangle_face_rule, barycentrics in the ascending node order): the points where load / overlap
        field values are given."""
        return _points_weights(self, slice(None), degree)

    def curved_rows(self) -> np.ndarray:
        """Sorted int64 rows of curved faces (empty on flat sets)."""
        return np.zeros(0, dtype=np.int64) if self.curved is None else np.flatnonzero(self.curved)

    def point_normals(self, degree) -> np.ndarray:
        """(k, q, 3) unit normals at the rule points of `degree`, out of the owner (curved rows: of the P2 face)."""
        return _point_normals(self, slice(None), degree)


def _row_indices(faces, rows) -> np.ndarray:
    """int64 row indices of a slice or index array."""
    return np.arange(len(faces))[rows] if isinstance(rows, slice) else np.asarray(rows, dtype=np.int64)


def _curved_subset(faces, rows) -> tuple:
    """(positions within rows, FaceSet rows) of the curved rows among `rows` (empty without curved faces)."""
    if faces.curved is None:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    indices = _row_indices(faces, rows)
    positions = np.flatnonzero(faces.curved[indices])
    return positions, indices[positions]


def _points_weights(faces, rows, degree) -> tuple:
    """(points (m, q, 3), weights (m, q)) of FaceSet rows (slice or indices) at triangle_face_rule(degree): the chord
    triangle, the P2 face on curved rows (weights x the area element)."""
    bary, rule_weights = triangle_face_rule(degree)
    points = np.einsum('qi,kic->kqc', bary, faces.mesh.points[faces.nodes[rows]])
    weights = faces.areas[rows, None] * rule_weights[None, :]
    positions, curved = _curved_subset(faces, rows)
    if curved.size:
        from .curved3d import p2_face_geometry
        points[positions], length, _ = p2_face_geometry(faces.mesh, faces.nodes[curved], faces.edges[curved], bary)
        weights[positions] = 0.5 * length * rule_weights[None, :]
    return points, weights


def _point_normals(faces, rows, degree) -> np.ndarray:
    """(m, q, 3) unit normals of FaceSet rows at the rule points (chord normals; curved rows per point, oriented like
    the chord normal)."""
    bary, _ = triangle_face_rule(degree)
    normals = np.repeat(faces.normals[rows][:, None, :], len(bary), axis=1)
    positions, curved = _curved_subset(faces, rows)
    if curved.size:
        from .curved3d import p2_face_geometry
        _, _, point = p2_face_geometry(faces.mesh, faces.nodes[curved], faces.edges[curved], bary)
        side = np.sign(np.einsum('kqc,kc->kq', point, faces.normals[curved]))
        normals[positions] = point * side[..., None]
    return normals


def _owner_traces(faces, rows, degree, rule_degree) -> np.ndarray:
    """(m, q, n, 3) tangential traces of the face-local functions on curved FaceSet rows (indices) from the owner's P2
    map at the rule points (module header)."""
    from .curved3d import p2_geometry
    bary, _ = triangle_face_rule(rule_degree)
    local_faces = faces.local_faces[rows]
    reference = np.einsum('qi,kic->kqc', bary, REFERENCE_VERTICES_3D[np.array(LOCAL_FACES)[local_faces]])
    vectors, _ = nedelec_basis_3d(degree, reference)                          # (m, q, N, 3)
    _, _, _, inverse = p2_geometry(faces.mesh, faces.elements[rows], reference)
    physical = np.einsum('mqji,mqnj->mqni', inverse, vectors)                 # J^-T W_ref per point
    physical = np.take_along_axis(physical, _OWNER_LOCAL[degree][local_faces][:, None, :, None], axis=2)
    normals = _point_normals(faces, rows, rule_degree)
    return physical - np.einsum('mqnc,mqc->mqn', physical, normals)[..., None] * normals[:, :, None, :]


def face_set(mesh, faces, elements) -> FaceSet:
    """FaceSet of mesh faces (k,) owned by elements (k,) (each adjacent to its face); ValueError otherwise, on an
    empty list or on face nodes that are not ascending."""
    faces = np.ascontiguousarray(faces, dtype=np.int64).reshape(-1)
    elements = np.ascontiguousarray(elements, dtype=np.int64).reshape(-1)
    if faces.size == 0:
        raise ValueError('face_set: no faces')
    if elements.shape != faces.shape:
        raise ValueError(f'face_set: {elements.size} owner elements for {faces.size} faces')
    adjacent = mesh.face_elements[faces].astype(np.int64)
    if not ((adjacent[:, 0] == elements) | (adjacent[:, 1] == elements)).all():
        raise ValueError(f'face_set: {int(((adjacent[:, 0] != elements) & (adjacent[:, 1] != elements)).sum())} '
                         'owner elements are not adjacent to their face')
    nodes = mesh.faces[faces].astype(np.int64)
    if not (np.diff(nodes, axis=1) > 0).all():
        raise ValueError('face_set: face nodes are not ascending (the Nedelec traces assume fem.mesh3d ordering)')
    local_faces = np.argmax(mesh.element_faces[elements] == faces[:, None], axis=1).astype(np.int64)
    edges = _face_edges(mesh, faces)
    curved = mesh.curved_edges()[edges].any(axis=1) if mesh.edge_midpoints is not None else None
    corners = mesh.points[nodes]                                       # (k, 3 nodes, 3)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])   # N, |N| = 2 area
    squared = np.einsum('kc,kc->k', normal, normal)
    if not (squared > 0.0).all():
        raise ValueError(f'face_set: {int((squared <= 0.0).sum())} faces have zero area')
    opposite = mesh.points[mesh.tets[elements, local_faces]]           # face k is opposite local node k
    outward = np.sign(np.einsum('kc,kc->k', normal, corners.mean(axis=1) - opposite))
    length = np.sqrt(squared)
    opposite_edges = np.stack([corners[:, 2] - corners[:, 1], corners[:, 0] - corners[:, 2],
                               corners[:, 1] - corners[:, 0]], axis=1)   # s_a, s_b, s_c
    gradients = np.cross(normal[:, None, :], opposite_edges) / squared[:, None, None]
    return FaceSet(mesh=mesh, faces=faces, nodes=nodes, edges=edges, elements=elements, local_faces=local_faces,
                   normals=normal * (outward / length)[:, None], areas=0.5 * length, gradients=gradients,
                   curved=curved if curved is not None and curved.any() else None)


def port_frame(axis) -> tuple:
    """(u, v) transverse axes of a plane normal to axis: ((axis + 1) % 3, (axis + 2) % 3), right-handed with axis (the
    mode solver's local x, y, z; physics.em3d.mode_ports3d)."""
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f'port axis must be 0, 1 or 2, got {axis!r}')
    return (axis + 1) % 3, (axis + 2) % 3


def plane_faces(mesh, axis, position, bounds=None, inside=None, active=None) -> FaceSet:
    """FaceSet of the mesh faces in the plane x_axis = position [m] (all three nodes within mesh3d.plane_slack of the
    node bounds), inside the closed rectangle bounds = (u0, v0, u1, v1) [m] in port_frame(axis) (None: the whole plane).
    Owner: the adjacent element on the side inside = +1 (x_axis > position) / -1; None = the one adjacent element (an
    outer face). active: bool per element (None = all); inactive elements count as absent. Normals are exactly
    -inside x e_axis (out of the owner). ValueError when the rectangle's edge cuts a mesh face (mesh the outline), no
    face lies there, an interior face meets inside=None or a face has no (active) owner on the inside side."""
    u, v = port_frame(axis)
    points = mesh.points
    slack = plane_slack(mesh.bounds)
    position = float(position)
    on_plane = (np.abs(points[:, axis][mesh.faces] - position) <= slack).all(axis=1)
    candidates = np.flatnonzero(on_plane).astype(np.int64)
    if bounds is not None:
        u0, v0, u1, v1 = (float(value) for value in bounds)
        if not (u1 > u0 and v1 > v0):
            raise ValueError(f'plane_faces: bounds (u0, v0, u1, v1) need u1 > u0 and v1 > v0, got {tuple(bounds)}')
        transverse = points[mesh.faces[candidates]][:, :, [u, v]]       # (k, 3, 2)
        low, high = np.array([u0, v0]), np.array([u1, v1])
        node_in = ((transverse >= low - slack) & (transverse <= high + slack)).all(axis=2).all(axis=1)
        centroid = transverse.mean(axis=1)
        centroid_in = ((centroid > low + slack) & (centroid < high - slack)).all(axis=1)
        if (centroid_in & ~node_in).any():
            raise ValueError(f'plane_faces: the rectangle {tuple(bounds)} on {"xyz"[axis]} = {position:g} cuts '
                             f'{int((centroid_in & ~node_in).sum())} mesh faces; its outline must follow mesh edges '
                             '(mesh the port rectangle as a face of the geometry)')
        candidates = candidates[node_in]
    if candidates.size == 0:
        raise ValueError(f'plane_faces: no mesh faces on {"xyz"[axis]} = {position:g}'
                         + ('' if bounds is None else f' inside {tuple(bounds)}'))
    pairs = mesh.face_elements[candidates].astype(np.int64)
    alive = pairs >= 0
    if active is not None:
        active = np.asarray(active, dtype=bool)
        if active.shape != (mesh.n_elements,):
            raise ValueError(f'plane_faces: active mask shape {active.shape} != ({mesh.n_elements},)')
        alive &= active[np.maximum(pairs, 0)]
    if inside is None:
        wanted = alive
        hint = 'pass inside = +1 / -1 for a plane inside the mesh'
    else:
        if inside not in (1, -1):
            raise ValueError(f'plane_faces: inside must be +1, -1 or None, got {inside!r}')
        side = np.sign(mesh.centroids(np.maximum(pairs, 0).ravel())[:, axis] - position).reshape(pairs.shape)
        wanted = alive & (side == inside)
        hint = f'no {"active " if active is not None else ""}element on the {"+" if inside > 0 else "-"} side'
    counts = wanted.sum(axis=1)
    if (counts != 1).any():
        raise ValueError(f'plane_faces: {int((counts != 1).sum())} faces on {"xyz"[axis]} = {position:g} have '
                         f'{"two candidate owners" if (counts > 1).any() else "no owner"} ({hint})')
    owners = np.where(wanted[:, 0], pairs[:, 0], pairs[:, 1])
    result = face_set(mesh, candidates, owners)
    along = result.normals[:, axis]
    if not (np.abs(np.abs(along) - 1.0) <= NORMAL_RTOL).all():
        raise ValueError('plane_faces: a selected face is not normal to the axis (plane tolerance too loose)')
    normals = np.zeros_like(result.normals)
    normals[:, axis] = np.sign(along)
    return replace(result, normals=normals)


def region_faces(mesh, member, faces=None) -> FaceSet:
    """FaceSet of the surface of a region (member: bool per element): the faces with exactly one member element
    (outer mesh faces of member elements included; mesh3d.interface_faces), owned by the member element, normals
    pointing out of the region; faces (mesh faces) restricts the set and must all lie on that surface (ValueError
    otherwise or when empty)."""
    member = np.asarray(member, dtype=bool)
    if member.shape != (mesh.n_elements,):
        raise ValueError(f'region_faces: member mask shape {member.shape} != ({mesh.n_elements},)')
    first, second = side_members(mesh.face_elements, member)
    surface = first ^ second
    if faces is None:
        rows = np.flatnonzero(surface).astype(np.int64)
    else:
        rows = np.unique(np.asarray(faces, dtype=np.int64))
        if not surface[rows].all():
            raise ValueError(f'region_faces: {int((~surface[rows]).sum())} given faces do not separate the region '
                             'from the rest')
    if rows.size == 0:
        raise ValueError('region_faces: the region has no surface faces')
    pairs = mesh.face_elements[rows].astype(np.int64)
    return face_set(mesh, rows, np.where(first[rows], pairs[:, 0], pairs[:, 1]))


# ---- traces ----
def _require_nedelec(faces, dofs) -> None:
    if dofs.family != 'nedelec' or dofs.order not in TRACE_COUNTS:
        raise ValueError('Nedelec face terms need a fem.dofs3d Nedelec map of degree 1 or 2')
    if dofs.mesh is not faces.mesh:
        raise ValueError('Nedelec face terms: the dof map and the face set belong to different meshes')


def face_local_dofs(faces, dofs) -> np.ndarray:
    """(k, 3 | 8) int64 3D Nedelec dofs of the face-local functions (module header order; every sign +1); on a map
    with interface copies (fem.interface_layers.split_nedelec_interface) those of the owner element's own side."""
    _require_nedelec(faces, dofs)
    if dofs.copy_origin is not None:   # the owner's element-local slots (equal to the entity numbering without copies)
        return dofs.element_dofs[faces.elements[:, None], _OWNER_LOCAL[dofs.order][faces.local_faces]]
    if dofs.order == 1:
        return faces.edges.copy()
    edge_dofs = np.stack([2 * faces.edges, 2 * faces.edges + 1], axis=2).reshape(len(faces), 6)
    face_dofs = 2 * faces.mesh.n_edges + 2 * faces.faces[:, None] + np.arange(2)[None, :]
    return np.concatenate([edge_dofs, face_dofs], axis=1)


@functools.lru_cache(maxsize=None)
def _trace_coefficients(degree, rule_degree) -> np.ndarray:
    """Read-only (q, n, 3) phi with trace W_I = sum_p phi[q, I, p] g_p at triangle_face_rule(rule_degree)."""
    bary, _ = triangle_face_rule(rule_degree)
    phi = np.zeros((len(bary), TRACE_COUNTS[degree], 3))

    def whitney(row, weight, i, j):   # weight W_ij, W_ij = lambda_i g_j - lambda_j g_i
        phi[:, row, j] += weight * bary[:, i]
        phi[:, row, i] -= weight * bary[:, j]

    for edge, (i, j) in enumerate(_FACE_EDGE_NODES):
        if degree == 1:
            whitney(edge, 1.0, i, j)
        else:
            whitney(2 * edge, bary[:, i], i, j)
            whitney(2 * edge + 1, bary[:, j], i, j)
    if degree == 2:
        for slot, (weight_node, i, j) in enumerate(_FACE_FUNCTIONS):
            whitney(6 + slot, bary[:, weight_node], i, j)
    phi.flags.writeable = False
    return phi


@functools.lru_cache(maxsize=None)
def _pair_products(degree, rule_degree, summed) -> np.ndarray:
    """Read-only reference products of the traces, row 3 p + r of g_p . g_r: summed (9, n n) = sum_q w phi_Ip phi_Jr,
    else per point (q 9, n n) without weights."""
    phi = _trace_coefficients(degree, rule_degree)
    products = np.einsum('qip,qjr->qprij', phi, phi).reshape(len(phi), 9, -1)
    if summed:
        _, weights = triangle_face_rule(rule_degree)
        products = np.einsum('q,qkx->kx', weights, products)
    products = np.ascontiguousarray(products.reshape(-1, products.shape[-1]))
    products.flags.writeable = False
    return products


def tangential_traces(faces, degree, rule_degree) -> np.ndarray:
    """(k, q, n, 3) physical tangential traces W_t of the face-local functions at triangle_face_rule(rule_degree)
    (callers chunk large sets)."""
    traces = np.einsum('qnp,kpc->kqnc', _trace_coefficients(int(degree), int(rule_degree)), faces.gradients)
    rows = faces.curved_rows()
    if rows.size:
        traces[rows] = _owner_traces(faces, rows, int(degree), int(rule_degree))
    return traces


def trace_values(faces, dofs, coefficients, degree=None) -> np.ndarray:
    """(k, q, 3) tangential trace E_t of a 3D Nedelec field (coefficients (n_dofs,)) at faces.rule_points(degree)
    (default 2 x the Nedelec degree)."""
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    coefficients = np.asarray(coefficients)
    if coefficients.shape != (dofs.n_dofs,):
        raise ValueError(f'trace_values: {coefficients.shape} coefficients for {dofs.n_dofs} dofs')
    local = coefficients[face_local_dofs(faces, dofs)]                                   # (k, n)
    weights = np.einsum('qnp,kn->kqp', _trace_coefficients(dofs.order, rule_degree), local)
    values = np.einsum('kqp,kpc->kqc', weights, faces.gradients)
    rows = faces.curved_rows()
    if rows.size:
        values[rows] = np.einsum('kqnc,kn->kqc', _owner_traces(faces, rows, dofs.order, rule_degree), local[rows])
    return values


def _row_coefficient(coefficient, faces, rows, points) -> np.ndarray:
    """(m, q) values of a face coefficient (module header forms) on FaceSet rows (slice) at points (m, q, 3)."""
    count, n_points = points.shape[:2]
    if callable(coefficient):
        values = np.asarray(coefficient(points, faces.faces[rows]))
    else:
        values = np.asarray(coefficient)
        if values.ndim == 1 and values.shape[0] == len(faces):
            values = values[rows][:, None]
        elif values.ndim != 0:
            raise ValueError(f'face coefficient of shape {values.shape}: expected a number, ({len(faces)},) per face '
                             'row or a callable')
    return np.broadcast_to(values, (count, n_points))


def _times(matrix, products) -> np.ndarray:
    """matrix @ products with a real products table: two real GEMMs for a complex matrix."""
    if not np.iscomplexobj(matrix):
        return matrix @ products
    result = np.empty((matrix.shape[0], products.shape[1]), dtype=np.complex128)
    result.real = np.ascontiguousarray(matrix.real) @ products
    result.imag = np.ascontiguousarray(matrix.imag) @ products
    return result


def tangential_mass_blocks(faces, dofs, coefficient=1.0, degree=None) -> np.ndarray:
    """(k, n, n) blocks int_face coefficient W_t,i . W_t,j dS over face_local_dofs (assemble_tangential_mass before
    the sparse sum); rule degree default 2 x the Nedelec degree (+2 wanted for a varying callable)."""
    _require_nedelec(faces, dofs)
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    n_local = TRACE_COUNTS[dofs.order]
    gram = faces.gram().reshape(len(faces), 9)
    if not callable(coefficient):
        values = np.asarray(coefficient)
        if values.ndim == 0 or values.shape == (len(faces),):
            scale = values * faces.areas
        else:
            raise ValueError(f'face coefficient of shape {values.shape}: expected a number, ({len(faces)},) per face '
                             'row or a callable')
        blocks = _times(scale[:, None] * gram, _pair_products(dofs.order, rule_degree, True)).reshape(-1, n_local,
                                                                                                     n_local)
        return _curved_mass_rows(blocks, faces, dofs, coefficient, rule_degree)
    products = _pair_products(dofs.order, rule_degree, False)
    blocks = None
    for start in range(0, len(faces), FACE_CHUNK):
        rows = slice(start, start + FACE_CHUNK)
        points, weights = _rule_rows(faces, rows, rule_degree)
        scaled = (_row_coefficient(coefficient, faces, rows, points) * weights)[:, :, None] * gram[rows, None, :]
        chunk = _times(scaled.reshape(len(scaled), -1), products)
        if blocks is None:
            blocks = np.empty((len(faces), chunk.shape[1]), dtype=chunk.dtype)
        blocks[rows] = chunk
    return _curved_mass_rows(blocks.reshape(-1, n_local, n_local), faces, dofs, coefficient, rule_degree)


def _curved_mass_rows(blocks, faces, dofs, coefficient, rule_degree) -> np.ndarray:
    """The blocks with the curved rows replaced by their point-by-point integrals (owner traces, P2 weights) at the rule
    degree + CURVED_EXTRA_DEGREE (non-polynomial J^-1 of the P2 map, as the curved volume blocks)."""
    rows = faces.curved_rows()
    if rows.size == 0:
        return blocks
    rule_degree = rule_degree + CURVED_EXTRA_DEGREE   # triangle_face_rule clamps to its largest rule
    points, weights = _points_weights(faces, rows, rule_degree)
    traces = _owner_traces(faces, rows, dofs.order, rule_degree)
    scale = _row_coefficient(coefficient, faces, rows, points) * weights
    curved_blocks = np.einsum('kqia,kqja,kq->kij', traces, traces, scale)
    if np.iscomplexobj(curved_blocks) and not np.iscomplexobj(blocks):
        blocks = blocks.astype(np.complex128)
    blocks[rows] = curved_blocks
    return blocks


def _rule_rows(faces, rows, rule_degree) -> tuple:
    """(points (m, q, 3), weights (m, q)) of FaceSet rows (slice) at triangle_face_rule(rule_degree) (curved rows on
    the P2 face)."""
    return _points_weights(faces, rows, rule_degree)


def assemble_tangential_mass(faces, dofs, coefficient=1.0, degree=None):
    """Canonical CSR (n_dofs, n_dofs) on the full 3D Nedelec numbering of T_ij = int_S coefficient (n x W_i) . (n x W_j)
    dS = int_S coefficient W_t,i . W_t,j dS (impedance / ABC / port terms; coefficient forms of the module header,
    unconjugated). Explicit zeros kept; its pattern lies inside the volume pattern of the same map (a face's dofs all
    belong to its owner element), so a pattern_sum with K - k0^2 M keeps K's pattern."""
    blocks = tangential_mass_blocks(faces, dofs, coefficient, degree)
    return element_blocks_csr(dofs.n_dofs, face_local_dofs(faces, dofs), (blocks,))[0]


def _field_rows(field, faces, rows, points, n_points) -> np.ndarray:
    """(m, q, 3) values of a tangential field (callable f(points, mesh faces) or (k, q, 3) values) on FaceSet rows."""
    if callable(field):
        values = np.asarray(field(points, faces.faces[rows]))
    else:
        values = np.asarray(field)
        if values.shape != (len(faces), n_points, 3):
            raise ValueError(f'face field of shape {values.shape}: expected ({len(faces)}, {n_points}, 3) at '
                             'FaceSet.rule_points(degree) or a callable')
        values = values[rows]
    if values.shape != points.shape:
        raise ValueError(f'face field values of shape {values.shape}, expected {points.shape}')
    return values


def _integrand_field(values, faces, rows, kind, rule_degree) -> np.ndarray:
    """The field the trace W_t is dotted with: g ('tangential') or g x n ('cross': (n x W) . g = W . (g x n), n per
    point on curved rows)."""
    if kind == 'tangential':
        return values
    if kind == 'cross':
        return np.cross(values, _point_normals(faces, rows, rule_degree))
    raise ValueError(f'trace kind must be one of {TRACE_KINDS}, got {kind!r}')


def assemble_tangential_load(faces, dofs, field, degree=None, kind='tangential') -> np.ndarray:
    """(n_dofs,) on the full 3D Nedelec numbering of f_i = int_S W_t,i . g dS ('tangential') or int_S (n x W_i) . g dS
    ('cross', n = FaceSet.normals); g: f(points (m, q, 3), mesh faces (m,)) -> (m, q, 3) or values (k, q, 3) at
    faces.rule_points(degree); rule degree default Nedelec degree + 2 (exact for g in the trace space)."""
    _require_nedelec(faces, dofs)
    rule_degree = dofs.order + 2 if degree is None else int(degree)
    phi = _trace_coefficients(dofs.order, rule_degree)
    local = face_local_dofs(faces, dofs)
    result = None
    for start in range(0, len(faces), FACE_CHUNK):
        rows = slice(start, start + FACE_CHUNK)
        points, weights = _rule_rows(faces, rows, rule_degree)
        values = _integrand_field(_field_rows(field, faces, rows, points, len(phi)), faces, rows, kind, rule_degree)
        along = np.einsum('kpc,kqc->kqp', faces.gradients[rows], values)            # g_p . g
        chunk = np.einsum('qnp,kqp,kq->kn', phi, along, weights)
        positions, curved = _curved_subset(faces, rows)
        if curved.size:   # owner traces on the curved rows
            chunk = chunk.astype(np.result_type(chunk, values))
            chunk[positions] = np.einsum('kqnc,kqc,kq->kn', _owner_traces(faces, curved, dofs.order, rule_degree),
                                         values[positions], weights[positions])
        if result is None or (np.iscomplexobj(chunk) and not np.iscomplexobj(result)):
            result = (np.zeros(dofs.n_dofs, dtype=chunk.dtype) if result is None
                      else result.astype(np.complex128))
        scatter_add(result, local[rows], chunk)
    return result


def face_overlap(faces, dofs, coefficients, field, degree=None, kind='tangential') -> complex:
    """Unconjugated int_S E_t . g dS ('tangential') or int_S (n x E) . g dS ('cross') of a 3D Nedelec field
    (coefficients (n_dofs,)) and g (callable or (k, q, 3) values as assemble_tangential_load; for a second 3D field:
    trace_values(faces, dofs, other, degree)); rule degree default 2 x the Nedelec degree."""
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    traces = trace_values(faces, dofs, coefficients, rule_degree)
    points, weights = faces.rule_points(rule_degree)
    rows = slice(0, len(faces))
    values = _field_rows(field, faces, rows, points, points.shape[1])
    if kind == 'cross':
        traces = np.cross(faces.point_normals(rule_degree), traces)
    elif kind != 'tangential':
        raise ValueError(f'trace kind must be one of {TRACE_KINDS}, got {kind!r}')
    return complex(np.einsum('kqc,kqc,kq->', traces, values, weights))


# ---- normal curl (flat faces) ----
# n . curl W on a face is the surface curl of the trace, so only the face-local functions carry it (the others hold
# L_d of the opposite node, and grad L_d x anything is tangential there). With g_r x g_p . N / |N| = eps_rp / (2
# area) (eps +1 for (a, b), (b, c), (c, a), -1 reversed, 0 equal): curl(L_k W_ij) . n = (L_i eps_kj - L_j eps_ki + 2
# L_k eps_ij) / (2 area), curl W_ij . n = eps_ij / area; so n . curl W_I = c[q, I] / area with a face-only table c
# (degree 1: (+1, -1, +1) for W_ab, W_ac, W_bc). N = (b - a) x (c - a) of the ascending nodes; the values below turn
# it to FaceSet.normals. Exact rule degree 2 (p - 1) for the products (clamped to >= 1).
_NORMAL_SIGNS = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])   # eps_rp of the face nodes


@functools.lru_cache(maxsize=None)
def _normal_curl_coefficients(degree, rule_degree) -> np.ndarray:
    """Read-only (q, n) c with n . curl W_I = c[q, I] / area at triangle_face_rule(rule_degree) (n = N / |N|)."""
    bary, _ = triangle_face_rule(rule_degree)
    values = np.zeros((len(bary), TRACE_COUNTS[degree]))

    def whitney(row, weight_node, i, j):   # c of L_k W_ij (k = weight_node), or of W_ij (None)
        if weight_node is None:
            values[:, row] += _NORMAL_SIGNS[i, j]
        else:
            k = weight_node
            values[:, row] += (0.5 * (bary[:, i] * _NORMAL_SIGNS[k, j] - bary[:, j] * _NORMAL_SIGNS[k, i])
                               + bary[:, k] * _NORMAL_SIGNS[i, j])

    for edge, (i, j) in enumerate(_FACE_EDGE_NODES):
        if degree == 1:
            whitney(edge, None, i, j)
        else:
            whitney(2 * edge, i, i, j)
            whitney(2 * edge + 1, j, i, j)
    if degree == 2:
        for slot, (weight_node, i, j) in enumerate(_FACE_FUNCTIONS):
            whitney(6 + slot, weight_node, i, j)
    values.flags.writeable = False
    return values


@functools.lru_cache(maxsize=None)
def _normal_curl_products(degree) -> np.ndarray:
    """Read-only (n, n) sum_q w_q c_qi c_qj (rule weights summing to 1): area x int (n . curl W_i)(n . curl W_j) dS."""
    rule_degree = max(2 * (int(degree) - 1), 1)
    _, weights = triangle_face_rule(rule_degree)
    table = _normal_curl_coefficients(int(degree), rule_degree)
    products = np.einsum('q,qi,qj->ij', np.asarray(weights), table, table)
    products.flags.writeable = False
    return products


def _require_flat(faces, what) -> None:
    if faces.curved is not None and faces.curved.any():
        raise ValueError(f'{what}: {int(faces.curved.sum())} curved faces; the normal-curl terms take flat faces only')


def normal_curl_blocks(faces, degree, coefficient=1.0) -> np.ndarray:
    """(k, n, n) float64 blocks int_face coefficient (n . curl W_i)(n . curl W_j) dS of the Nedelec `degree` (1 / 2)
    over face_local_dofs of any dof map of that degree (face data only; exact; coefficient a number or (k,) per row,
    real); flat faces only (ValueError on curved rows). The thin-gap stiffness d nu int B_n(W_i) B_n(W_j) dS."""
    if int(degree) not in TRACE_COUNTS:
        raise ValueError(f'normal_curl_blocks: Nedelec degree 1 or 2, got {degree!r}')
    _require_flat(faces, 'normal_curl_blocks')
    scale = np.asarray(coefficient, dtype=np.float64)
    if not (scale.ndim == 0 or scale.shape == (len(faces),)):
        raise ValueError(f'face coefficient of shape {scale.shape}: expected a number or ({len(faces)},) per face row')
    return (np.broadcast_to(scale, (len(faces),)) / faces.areas)[:, None, None] * _normal_curl_products(int(degree))


def normal_curl_values(faces, dofs, coefficients, degree=None) -> tuple:
    """((k, q) n . curl A of a 3D Nedelec field (coefficients (n_dofs,)), n = FaceSet.normals, at the face rule points
    of `degree` (default 2 x the Nedelec degree), (k, q) weights [m^2]); flat faces only."""
    _require_nedelec(faces, dofs)
    _require_flat(faces, 'normal_curl_values')
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    coefficients = np.asarray(coefficients)
    if coefficients.shape != (dofs.n_dofs,):
        raise ValueError(f'normal_curl_values: {coefficients.shape} coefficients for {dofs.n_dofs} dofs')
    corners = faces.mesh.points[faces.nodes]
    turned = np.sign(np.einsum('kc,kc->k', np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                               faces.normals))   # +1 where FaceSet.normals = N / |N|
    local = coefficients[face_local_dofs(faces, dofs)]                                   # (k, n)
    values = np.einsum('qn,kn->kq', _normal_curl_coefficients(dofs.order, rule_degree), local)
    _, weights = faces.rule_points(rule_degree)
    return values * (turned / faces.areas)[:, None], weights


# ---- the port face as a 2D mesh ----
@dataclass(frozen=True, eq=False)
class PortFace:
    """A planar port face: its 3D FaceSet and the 2D TriangleMesh in (u, v) = port_frame(axis), row t of both the same
    face (module header: orientation and the dof map rule). 2D region / materials come from the owner (inside)
    element."""
    face_set: FaceSet
    mesh: object             # fem.mesh.TriangleMesh, counter-clockwise in (u, v); triangles never re-ordered
    axis: int                # normal axis d (local z of the mode solver)
    position: float          # plane coordinate [m]
    nodes: np.ndarray        # int64 (n_points_2d,) 3D node of each 2D node, ascending
    edges: np.ndarray        # int64 (n_edges_2d,) 3D mesh edge of each 2D edge (both run lower -> higher node)
    swapped: np.ndarray      # bool (n_triangles,): stored (b, a, c) of the ascending face nodes (a, b, c)

    @property
    def frame(self) -> tuple:
        """(u, v, d) global axes of the 2D x, y and the normal."""
        return (*port_frame(self.axis), self.axis)

    def nedelec_map(self, degree) -> tuple:
        """(3D dofs int64, signs float64), both (n_ids,), indexed by the 2D entity id of a degree 1 / 2 Nedelec map
        (fem.dofs global_ids: edge; or 2 edge + slot, then 2 n_edges + 2 triangle + slot) on PortFace.mesh."""
        if degree == 1:
            return self.edges.copy(), np.ones(self.edges.size)
        if degree != 2:
            raise ValueError(f'nedelec_map: degree must be 1 or 2, got {degree!r}')
        edge_dofs = (2 * self.edges[:, None] + np.arange(2)[None, :]).ravel()
        face_base = 2 * self.face_set.mesh.n_edges + 2 * self.face_set.faces
        slots = np.where(self.swapped[:, None], np.array([1, 0]), np.array([0, 1]))   # 2D slot -> 3D face slot
        face_dofs = (face_base[:, None] + slots).ravel()
        signs = np.concatenate([np.ones(edge_dofs.size), np.repeat(np.where(self.swapped, -1.0, 1.0), 2)])
        return np.concatenate([edge_dofs, face_dofs]), signs

    def _ids(self, dofs3d, nedelec2d) -> tuple:
        """(3D dofs, signs) of the dofs of a 2D Nedelec DofMap on PortFace.mesh."""
        if nedelec2d.mesh is not self.mesh or nedelec2d.family != 'nedelec':
            raise ValueError('PortFace: the 2D dof map must be a Nedelec map on PortFace.mesh')
        _require_nedelec(self.face_set, dofs3d)
        if nedelec2d.order != dofs3d.order:
            raise ValueError(f'PortFace: 2D degree {nedelec2d.order} != 3D degree {dofs3d.order}')
        targets, signs = self.nedelec_map(dofs3d.order)
        return targets[nedelec2d.global_ids], signs[nedelec2d.global_ids]

    def trace_coefficients(self, dofs3d, nedelec2d, coefficients) -> np.ndarray:
        """(dofs3d.n_dofs,) 3D coefficients whose tangential trace on the face is the 2D Nedelec field (coefficients
        (nedelec2d.n_dofs,), e.g. FEMMode.coefficients[:layout.nedelec.n_dofs]); 0 off the face."""
        targets, signs = self._ids(dofs3d, nedelec2d)
        coefficients = np.asarray(coefficients)
        if coefficients.shape != (nedelec2d.n_dofs,):
            raise ValueError(f'trace_coefficients: {coefficients.shape} coefficients for {nedelec2d.n_dofs} dofs')
        result = np.zeros(dofs3d.n_dofs, dtype=np.result_type(coefficients, np.float64))
        result[targets] = signs * coefficients
        return result

    def mode_coefficients(self, dofs3d, nedelec2d, vector) -> np.ndarray:
        """(nedelec2d.n_dofs,) 2D coefficients of the tangential trace of a 3D Nedelec field (vector (n_dofs,)): exact
        (the trace space is the 2D space)."""
        targets, signs = self._ids(dofs3d, nedelec2d)
        return signs * np.asarray(vector)[targets]

    def element_values(self, values) -> np.ndarray:
        """Per-triangle values of per-element (n_elements, ...) 3D values: those of the owner (inside) element."""
        values = np.asarray(values)
        if values.shape[:1] != (self.face_set.mesh.n_elements,):
            raise ValueError(f'element_values: shape {values.shape}, expected ({self.face_set.mesh.n_elements}, ...)')
        return values[self.face_set.elements]

    def frame_components(self, values) -> np.ndarray:
        """(n_triangles, 3) (u, v, d) components of per-element diagonal tensors (n_elements, 3) in (x, y, z) (eps_xx,
        eps_yy, eps_zz of the mode solver = the u, v, d values)."""
        values = np.asarray(values)
        if values.shape != (self.face_set.mesh.n_elements, 3):
            raise ValueError(f'frame_components: shape {values.shape}, expected ({self.face_set.mesh.n_elements}, 3)')
        return values[self.face_set.elements][:, list(self.frame)]

    def points_3d(self, points) -> np.ndarray:
        """(..., 3) global points [m] of (u, v) points (..., 2) on the plane."""
        points = np.asarray(points, dtype=np.float64)
        result = np.empty(points.shape[:-1] + (3,))
        u, v, d = self.frame
        result[..., u], result[..., v], result[..., d] = points[..., 0], points[..., 1], self.position
        return result

    def vectors_3d(self, vectors) -> np.ndarray:
        """(..., 3) global vectors of in-plane (u, v) vectors (..., 2) (d component 0)."""
        vectors = np.asarray(vectors)
        result = np.zeros(vectors.shape[:-1] + (3,), dtype=np.result_type(vectors, np.float64))
        u, v, _ = self.frame
        result[..., u], result[..., v] = vectors[..., 0], vectors[..., 1]
        return result


def port_face_mesh(mesh, axis, position, bounds=None, inside=None, active=None) -> PortFace:
    """PortFace of the plane_faces selection (same arguments): the 2D TriangleMesh (window = the 3D window's (u, v)
    span clipped to the face, pml_faces bits on triangles whose centroid lies outside it, region from the owner),
    the node / edge maps and the swapped flags."""
    faces = plane_faces(mesh, axis, position, bounds, inside, active)
    if faces.curved is not None:
        raise ValueError(f'port_face_mesh: {int(faces.curved.sum())} port faces are curved (an edge on a curved '
                         'surface); a port face must be flat')
    u, v = port_frame(axis)
    nodes = np.unique(faces.nodes)
    triangles = np.searchsorted(nodes, faces.nodes)                      # ascending local ids (a, b, c)
    points = mesh.points[nodes][:, [u, v]]
    swapped = signed_areas(points, triangles) < 0.0
    triangles[swapped] = triangles[swapped][:, [1, 0, 2]]
    low, high = points.min(axis=0), points.max(axis=0)
    window = (max(mesh.window[u], low[0]), max(mesh.window[v], low[1]),
              min(mesh.window[3 + u], high[0]), min(mesh.window[3 + v], high[1]))
    slack = plane_slack(mesh.bounds)
    centroids = points[triangles].mean(axis=1)
    pml_faces = np.zeros(len(triangles), dtype=np.uint8)
    for face, outside in (('x_lo', centroids[:, 0] < window[0] - slack), ('x_hi', centroids[:, 0] > window[2] + slack),
                          ('y_lo', centroids[:, 1] < window[1] - slack), ('y_hi', centroids[:, 1] > window[3] + slack)):
        pml_faces[outside] |= FACE_BITS[face]
    plane_mesh = build_triangle_mesh(points, triangles, region=mesh.region[faces.elements],
                                     region_names=mesh.region_names, pml_faces=pml_faces, window=window,
                                     quality=mesh_quality(points, triangles, pml_faces == 0,
                                                          mesher='tetrahedron_faces'))
    if not np.array_equal(plane_mesh.triangles, triangles):
        raise AssertionError('port_face_mesh: build_triangle_mesh re-ordered triangles (the dof map needs them as '
                             'given)')
    face_edge_ids = faces.edges.ravel()
    pairs = mesh.edges[face_edge_ids].astype(np.int64)
    keys = pairs[:, 0] * mesh.n_points + pairs[:, 1]
    order = np.argsort(keys, kind='stable')
    plane_edges = plane_mesh.edges.astype(np.int64)
    wanted = nodes[plane_edges[:, 0]] * mesh.n_points + nodes[plane_edges[:, 1]]
    found = order[np.minimum(np.searchsorted(keys, wanted, sorter=order), keys.size - 1)]
    if not np.array_equal(keys[found], wanted):
        raise AssertionError('port_face_mesh: a 2D edge has no 3D edge')
    return PortFace(face_set=faces, mesh=plane_mesh, axis=int(axis), position=float(position), nodes=nodes,
                    edges=face_edge_ids[found], swapped=swapped)
