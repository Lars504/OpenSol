"""Deformable-to-deformable contact of the 3D nonlinear solid (nonlinear_solid3d.py): MortarContactPair3D, single-pass
segment-to-segment mortar contact of slave faces against master faces of the same tetrahedron mesh (P1 / P2, straight
elements), frictionless or with Coulomb friction, on the contact protocol of contact.py. Contact pressure p = sum_A N_A
p_A with the linear hats N_A of the slave face vertices (P1 and P2 displacements alike); weighted gap G_A = int N_A g
dA over the slave faces (reference area), g = (x_s - xbar) . n_m - contact_offset by closest-point projection onto the
deformed master face; p_A = <lambda_A - eps_A G_A / c_A> (penalty: lambda 0), c_A = int N_A dA over the covered part of
the slave surface. contact_points() / nodal_state() give the pressures, gaps and face pairing of the last solve to
other physics. Host numpy, vectorised over the Gauss points."""
# Multipliers on the hats, not on the P2 slave nodes: a P2 corner function has int N dA = 0 on a face (no lumped weight,
# a weighted gap of either sign), the hats are >= 0, reproduce a constant pressure exactly, and P2 displacements with a
# continuous P1 pressure are a stable mortar pairing (Taylor-Hood like; linear multipliers on quadratic faces: Puso,
# Laursen, Solberg, CMAME 197 (2008) 555). G_A / c_A is the mean gap of the covered part: a vertex whose faces reach
# past the master's edge has the pressure of its covered part, and its force p_A c_A goes to 0 with the cover.
# Integration: per candidate (slave face, master face) pair the master triangle (its corners) projected along the slave
# corner plane's normal is clipped against the slave triangle and triangulated (contact_search3d.clipped_cells);
# Dunavant points of degree 2 (P1) / 4 (P2) per cell. On flat faces the products N_A N_slave, N_A N_master are
# polynomials of degree 2 (P1) / 3 (P2) per cell, so a constant pressure passes between non-matching meshes to round-off
# (patch test: P1 and P2, augmented Lagrangian; the penalty method leaves gaps p / eps_A that follow the local face
# size). On curved or bent surfaces the cells tile each slave plane exactly, the master part ends where the straight
# projection says and the kinks of the integrand are off the cell borders by O(h x angle): a consistency error of the
# order of the faceting itself.
# Conservation holds to round-off for any cells: the force is the gradient of p G + q . T at frozen cells, g and the
# slip are invariant under rigid motions of both bodies, so the forces on the two sides sum to zero force and moment.
# Normals: each master face's own (deformed) normal, no averaging. Straight tetrahedra facet a curved surface by the
# sagitta h^2 / (8 R): keep it well below the contact approach (Hertz a^2 / R), so h <= a / 3 or so (pressure ripples
# with the facets of the two meshes otherwise).
# Kinematics at a Gauss point on the pair's local dofs L = 3 (r_s + r_m) (slave, then master nodes, interleaved
# components): a = [N_s, -N_m(z)], T_a = [0, N_m,a], T_ab = [0, N_m,ab]; tau_a = xbar,a, kap_ab = xbar,ab, b_ab = n .
# kap_ab, m_ab = tau_a . tau_b, A = m - g b (g the true gap: no offset):
#   dz_a = A^-1_ab (tau_b^T a + g n^T T_b),  dg = n^T a,  dd = a - tau_a (x) dz_a,  dtau_a = T_a + kap_ab (x) dz_b,
#   Hg = g m^ab q_a^T q_b - sym2[(n^T T_a)^T dz_a] - b_ab dz_a^T dz_b,  q_a = n^T dtau_a,  sym2[M] = M + M^T,
#   c_a Hz_a = sym2[dd^T (e_a dtau_a)] + sym2[R_a^T dz_a],  e = A^-1 c,
#   R_a = -(e_b tau_b)^T T_a + g e_b n^T T_ab - 1/2 (e_c tau_c . kap_ab) dz_b.
# Friction: q = sum_A N_A q_A and slip dT_A = sum_gp w N_A J (z(u) - z(u_n)), both vectors in the master's REFERENCE
# tangent planes: z(u_n) the same Gauss point projected onto the same (extended) master face in the committed state, J
# (3, 2) = R_s^T [tau_1, tau_2] at u_n, F_s = R_s U_s the surface deformation gradient of the master
# there: the slip has its true length at the start of the increment (|f_t| = mu f_n in current forces up to the
# stretch of the master within one increment), is objective, and needs no coordinate running over the master mesh.
# Return map contact3d.coulomb_return_3d per slave vertex with the bound mu pbar frozen in a Newton solve; accept
# carries lambda_T into the tangent plane at the new position with its length kept (transport, exact on a flat master).
# Tangent: sum_A act (eps_A / c_A) v_A v_A^T - sum_gp w p Hg + sum_A (eps_T / c_A) V_A^T D_A V_A - sum_gp w (q . J)_a
# Hz_a, v_A = dG_A, V_A = dT_A (3 rows): symmetric, so LDL^T (curved). Exact but for the moving cells and c_A, frozen
# in the linearisation (`frozen_points` keeps them for a finite-difference check): their movement changes a force only
# where g or its normal jumps between master faces or at the end of the master, i.e. nothing on a flat master under
# full cover (quadratic Newton), a linear rate with a small factor on faceted or partly covered surfaces.
# Pattern (scalar dofs, block 3): the pair blocks (pairs, r_s + r_m) and one row per slave vertex holding the distinct
# dofs of its candidate pairs, in groups of similar width (_ROW_GROWTH), padded by the vertex's own dof with zeros.
# Dense rows W x W are the price of the condensed mortar constraint: a finely meshed slave keeps them short. Candidates
# (contact_search3d) are searched at bind and at refresh_candidates once a node moved more than margin / 4 relative to
# the rest since the last search (so most increments keep the pattern and the solver's analysis); evaluate raises
# contact.ContactSearchStale beyond margin / 2 and for an unprojectable point below the master's plane. Movement is
# counted against the mid-range of all contact nodes: a common translation of both bodies is free.
import math
from types import SimpleNamespace

import numpy as np

from ...fem.elasticity3d import COMPONENTS
from ...fem.elements import REFERENCE_GRADIENTS, barycentric, lagrange_basis
from ...fem.fixed_pattern import scatter_add
from ...fem.quadrature import triangle_rule
from .contact import CONTACT_METHODS, ContactCrowded, ContactSearchStale, RigidPlaneContact
from .contact3d import coulomb_return_3d
from .contact_search3d import candidate_faces, clipped_cells, face_normals, oriented_faces

MAX_ROW_DOFS = 400                 # scalar dofs coupled to one slave vertex (a tangent block of 1200^2 entries, 12 MB)
_SEARCH_SIZES = 0.5                # default margin: this many mean face sizes (side of the equal equilateral triangle)
_RESEARCH_SHARE = 0.25             # movement / margin from which an increment starts with a new search
_RULE_DEGREES = {1: 2, 2: 4}       # Dunavant degree per mortar cell
_PROJECTION_STEPS = 6              # Newton steps of the P2 closest-point projection (P1: exact at once)
_PROJECTION_TOLERANCE = 1e-9       # residual / |tau|^2 of a converged projection (parameter units)
_PARAMETER_REACH = 0.5             # projections with a barycentric coordinate below minus this belong to no cell
_COVER_TOLERANCE = 1e-9            # covered share of a slave vertex below which it carries nothing
_ROW_BASE, _ROW_GROWTH = 16, 1.4   # row width classes: _ROW_BASE x _ROW_GROWTH^k scalar dofs
_BATCH_BYTES = 32_000_000          # Gauss-point tangent blocks held at once
# face_local_dofs columns (a, b, c, ab, ac, bc) in the order of fem.elements (vertices 0, 1, 2, then the edges 12, 20,
# 01) of the outward-oriented face: (a, b, c), or (a, c, b) where the ascending order points into the solid
_KEPT_ORDER, _SWAPPED_ORDER = (0, 1, 2, 5, 4, 3), (0, 2, 1, 5, 3, 4)


def _second_derivatives(order) -> np.ndarray:
    """(r, 2, 2) constant second derivatives of the P1 (0) / P2 basis of fem.elements on the reference triangle."""
    if order == 1:
        return np.zeros((3, 2, 2))
    outer = np.einsum('ia,jb->ijab', REFERENCE_GRADIENTS, REFERENCE_GRADIENTS)
    corners = [4.0 * outer[k, k] for k in range(3)]
    edges = [4.0 * (outer[(k + 1) % 3, (k + 2) % 3] + outer[(k + 2) % 3, (k + 1) % 3]) for k in range(3)]
    return np.array(corners + edges)


def _inverse_2x2(matrix) -> tuple:
    """(inverse, determinant) of (..., 2, 2) matrices; a zero determinant gives a zero inverse."""
    determinant = matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] * matrix[..., 1, 0]
    scale = np.where(determinant != 0.0, 1.0 / np.where(determinant != 0.0, determinant, 1.0), 0.0)
    inverse = np.empty(matrix.shape)
    inverse[..., 0, 0], inverse[..., 1, 1] = matrix[..., 1, 1] * scale, matrix[..., 0, 0] * scale
    inverse[..., 0, 1], inverse[..., 1, 0] = -matrix[..., 0, 1] * scale, -matrix[..., 1, 0] * scale
    return inverse, determinant


def _vector_dofs(scalar) -> np.ndarray:
    """(..., 3 r) interleaved vector dofs of scalar dofs (..., r)."""
    return (COMPONENTS * scalar[..., None] + np.arange(COMPONENTS)).reshape(scalar.shape[:-1]
                                                                            + (COMPONENTS * scalar.shape[-1],))


def _on_axis(coefficients, vector) -> np.ndarray:
    """(n, 3 r) rows sum_j coefficients_j vector . du_j of nodal coefficients (n, r) and a vector (n, 3)."""
    return (coefficients[:, :, None] * vector[:, None, :]).reshape(len(vector), COMPONENTS * coefficients.shape[1])


def _on_components(coefficients) -> np.ndarray:
    """(n, 3, 3 r) operators sum_j coefficients_j du_j of nodal coefficients (n, r)."""
    n, r = coefficients.shape
    operator = np.zeros((n, COMPONENTS, COMPONENTS * r))
    for component in range(COMPONENTS):
        operator[:, component, component::COMPONENTS] = coefficients
    return operator


class MortarContactPair3D:
    """One 3D contact_pair feature: slave mesh faces (the selection), master mesh faces, penalty_factor, method
    (contact.CONTACT_METHODS), friction coefficient mu >= 0, tangential_factor (eps_T / eps), search_distance [m] (None:
    half the mean face size), contact_offset [m] >= 0 (the gap at which the surfaces touch). bind() places it on the
    full-mesh map; the contact protocol (contact.py header) does the rest. `state` is the record of the last converged
    solve."""

    curved = True   # geometric stiffness of the projection: the tangent is indefinite (LDL^T)
    # the multiplier rounds act per slave vertex exactly as per rigid contact point
    augmented, needs_rounds = RigidPlaneContact.augmented, RigidPlaneContact.needs_rounds
    round_update, save, restore = RigidPlaneContact.round_update, RigidPlaneContact.save, RigidPlaneContact.restore

    def __init__(self, name, slave_faces, master_faces, penalty_factor, method, friction=0.0, tangential_factor=1.0,
                 search_distance=None, contact_offset=0.0):
        what = f"contact pair '{name}'"
        if method not in CONTACT_METHODS:
            raise ValueError(f"{what}: method must be one of {', '.join(CONTACT_METHODS)}, got {method!r}")
        for label, value in (('penalty_factor', penalty_factor), ('tangential_factor', tangential_factor),
                             ('search_distance', 1.0 if search_distance is None else search_distance)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'{what}: {label} must be > 0, got {value!r}')
        for label, value in (('the friction coefficient', friction), ('contact_offset', contact_offset)):
            if not (math.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f'{what}: {label} must be >= 0, got {value!r}')
        self.name = name
        self.slave_faces = np.unique(np.asarray(slave_faces, dtype=np.int64))
        self.master_faces = np.unique(np.asarray(master_faces, dtype=np.int64))
        if not self.slave_faces.size:
            raise ValueError(f'{what}: its selection has no mesh face')
        if not self.master_faces.size:
            raise ValueError(f'{what}: its master has no mesh face')
        if np.intersect1d(self.slave_faces, self.master_faces).size:
            raise ValueError(f'{what}: slave and master share faces (self-contact is not supported)')
        self.penalty_factor = float(penalty_factor)
        self.method = method
        self.friction = float(friction)
        self.tangential_factor = float(tangential_factor)
        self.search_distance = None if search_distance is None else float(search_distance)
        self.contact_offset = float(contact_offset)
        self.frozen_points = None   # (pair, xi, weights) of the Gauss points: evaluate keeps these cells (checks)
        self.last_points = None
        self.state = None

    @property
    def groups(self) -> list:
        """Scalar dof groups of the tangent pattern (block 3): the pair blocks, then the row classes."""
        return [self.pair_dofs, *self.row_dofs]

    # ---- binding ----
    def bind(self, full, solid, youngs_max) -> None:
        """Oriented slave / master faces on the full-mesh Lagrange map `full` (solid: host bool per element), penalties,
        the masters' reference frames and the candidates of the reference configuration; resets multipliers, friction
        history and state. ValueError for faces inside the solid, shared nodes (welded bodies) or no face on it."""
        what = f"contact pair '{self.name}'"
        mesh = full.mesh
        points = np.asarray(full.dof_points(), dtype=np.float64)
        sides = []
        for faces, side in ((self.slave_faces, 'slave'), (self.master_faces, 'master')):
            kept, elements, swapped = oriented_faces(mesh, faces, solid, f'{what} ({side})')
            if not kept.size:
                raise ValueError(f'{what}: its {side} faces do not bound the solid (youngs_modulus > 0)')
            local = full.face_local_dofs(kept, elements=elements)
            columns = np.where(swapped[:, None], _SWAPPED_ORDER, _KEPT_ORDER)[:, :local.shape[1]]
            sides.append((kept, np.take_along_axis(local, columns, axis=1),
                          np.take_along_axis(mesh.faces[kept].astype(np.int64), columns[:, :3], axis=1), elements))
        (self.bound_slaves, self.slave_local, self.slave_corners, self.slave_elements) = sides[0]
        (self.bound_masters, self.master_local, self.master_corners, self.master_elements) = sides[1]
        if np.intersect1d(self.slave_corners, self.master_corners).size:
            raise ValueError(f'{what}: slave and master share mesh nodes (touching bodies are welded); draw them with '
                             'a void clearance (elements of youngs_modulus 0) between them; contact_offset closes it')
        self.order = full.order
        self.n_dofs = full.n_dofs
        self._second = _second_derivatives(self.order)
        self.slave_reference, self.master_reference = points[self.slave_local], points[self.master_local]
        _, self.slave_areas = face_normals(self.slave_reference[:, :3])
        self.master_normals, master_areas = face_normals(self.master_reference[:, :3])
        self.slave_sizes = np.sqrt(4.0 * self.slave_areas / math.sqrt(3.0))
        master_sizes = np.sqrt(4.0 * master_areas / math.sqrt(3.0))
        self.margin = (self.search_distance if self.search_distance is not None
                       else _SEARCH_SIZES * float(np.concatenate([self.slave_sizes, master_sizes]).mean()))
        # reference frame of every master face: orthonormal rows B (k, 2, 3), edges J_ref = B^T G, G (k, 2, 2)
        edges = self.master_reference[:, 1:3] - self.master_reference[:, :1]
        first = edges[:, 0] / np.linalg.norm(edges[:, 0], axis=1)[:, None]
        self.master_frames = np.stack([first, np.cross(self.master_normals, first)], axis=1)
        self.master_edges = np.einsum('kid,kad->kia', self.master_frames, edges)
        self.slave_vertices, inverse = np.unique(self.slave_local[:, :3], return_inverse=True)
        self.slave_vertex_of = inverse.reshape(-1, 3)
        self._youngs_max = float(youngs_max)
        n_vertices = self.slave_vertices.size
        self.multipliers = np.zeros(n_vertices)                 # lambda_N
        self.tangential = np.zeros((n_vertices, COMPONENTS))    # lambda_T (penalty: the committed traction)
        self.bound_pressure = np.zeros(n_vertices)              # pbar of the friction bound mu pbar
        self.committed = np.zeros((self.n_dofs, COMPONENTS))    # u_n of the slip
        self.state = None
        self._search(self.slave_reference, self.master_reference)

    # ---- search ----
    def _positions(self, displacement) -> tuple:
        nodal = np.asarray(displacement, dtype=np.float64).reshape(-1, COMPONENTS)
        return self.slave_reference + nodal[self.slave_local], self.master_reference + nodal[self.master_local]

    def _moved(self, slave_nodes, master_nodes) -> float:
        """Largest movement [m] of a contact node since the last search about the mid-range of all of them."""
        steps = np.concatenate([(slave_nodes - self._searched[0]).reshape(-1, COMPONENTS),
                                (master_nodes - self._searched[1]).reshape(-1, COMPONENTS)])
        middle = 0.5 * (steps.min(axis=0) + steps.max(axis=0))
        return float(np.linalg.norm(steps - middle, axis=1).max())

    def _search(self, slave_nodes, master_nodes) -> None:
        """Candidate pairs, node measures, pair dofs and the slave vertex rows (distinct scalar dofs, padded) at the
        given positions of the face nodes."""
        self.pair_slave, self.pair_master = candidate_faces(slave_nodes[:, :3], master_nodes[:, :3], self.margin,
                                                            self.contact_offset)
        self._node_measures()
        self.pair_dofs = np.concatenate([self.slave_local[self.pair_slave], self.master_local[self.pair_master]],
                                        axis=1)                                             # (n_p, R)
        pair_vertices = self.slave_vertex_of[self.pair_slave]                               # (n_p, 3)
        n_vertices = self.slave_vertices.size
        row_keys, entry = np.unique((pair_vertices[:, :, None] * self.n_dofs + self.pair_dofs[:, None, :]).ravel(),
                                    return_inverse=True)
        row_vertex, row_dof = np.divmod(row_keys, self.n_dofs)
        counts = np.bincount(row_vertex, minlength=n_vertices)
        most = int(counts.max(initial=0))
        if most > MAX_ROW_DOFS:
            self._stale = True
            raise ContactCrowded(
                f"contact pair '{self.name}': a slave vertex couples to {most} nodes of its candidate master faces (at "
                f'most {MAX_ROW_DOFS}); make the more finely meshed surface the slave, or set a smaller '
                f'search_distance (now {self.margin:.4g} m)')
        used = counts > 0
        widths = np.zeros(n_vertices, dtype=np.int64)
        steps = np.ceil(np.log(np.maximum(counts[used], _ROW_BASE) / _ROW_BASE) / math.log(_ROW_GROWTH) - 1e-9)
        widths[used] = np.maximum(np.ceil(_ROW_BASE * _ROW_GROWTH ** steps).astype(np.int64), counts[used])
        self.row_dofs, self._row_classes = [], []   # per class: (its vertices, first scalar position of their rows)
        starts = np.zeros(n_vertices, dtype=np.int64)
        total = 0
        classes = np.unique(widths[used])
        for width in classes:   # at most a dozen widths
            vertices = np.flatnonzero(widths == width)
            starts[vertices] = total + width * np.arange(vertices.size)
            self._row_classes.append((vertices, starts[vertices], int(width)))
            total += int(width) * vertices.size
        column = np.arange(row_keys.size) - np.repeat(np.cumsum(counts) - counts, counts)
        position = starts[row_vertex] + column
        flat = np.empty(total, dtype=np.int64)
        for vertices, first, width in self._row_classes:   # padding
            flat[first[0]:first[0] + width * vertices.size] = np.repeat(self.slave_vertices[vertices], width)
        flat[position] = row_dof
        self.row_dofs = [flat[first[0]:first[0] + width * vertices.size].reshape(vertices.size, width)
                         for vertices, first, width in self._row_classes]
        self._row_total = total
        self._row_slots = position[np.asarray(entry).reshape(-1)].reshape((len(self.pair_slave), 3)
                                                                          + self.pair_dofs.shape[1:])   # (n_p, 3, R)
        self._searched = (slave_nodes, master_nodes)
        self._stale = False
        self.frozen_points = self.last_points = None

    def _node_measures(self) -> None:
        """Reference weight int N_A dA and penalty eps_A of the slave vertices over the slave faces with a candidate
        pair (a side face meeting the contact face at an edge adds nothing); vertices without one carry nothing."""
        n_vertices = self.slave_vertices.size
        searched = np.unique(self.pair_slave)
        vertices = self.slave_vertex_of[searched].ravel()
        count = np.bincount(vertices, minlength=n_vertices)
        self.node_weight = np.bincount(vertices, weights=np.repeat(self.slave_areas[searched] / 3.0, 3),
                                       minlength=n_vertices)
        size = (np.bincount(vertices, weights=np.repeat(self.slave_sizes[searched], 3), minlength=n_vertices)
                / np.maximum(count, 1))
        self.contributing = count > 0
        self.penalty = np.where(self.contributing, self.penalty_factor * self._youngs_max
                                / np.where(self.contributing, size, 1.0), 0.0)
        self.tangential_penalty = self.tangential_factor * self.penalty

    def refresh_candidates(self, displacement) -> bool:
        """At the start of an increment: search again when the last search was left (ContactSearchStale) or a node moved
        more than _RESEARCH_SHARE x margin since; True when the groups changed."""
        positions = self._positions(displacement)
        if not self._stale and self._moved(*positions) <= _RESEARCH_SHARE * self.margin:
            return False
        before = self.groups
        self._search(*positions)
        after = self.groups
        return not (len(before) == len(after)
                    and all(np.array_equal(old, new) for old, new in zip(before, after)))

    # ---- kinematics ----
    def _gauss_points(self, slave_nodes, master_nodes) -> tuple:
        """(pair (n,) ascending, (xi, eta) on the slave face (n, 2), reference area weights (n,)) of the mortar
        cells."""
        slave = slave_nodes[self.pair_slave][:, :3]
        master = master_nodes[self.pair_master][:, :3]
        edges = slave[:, 1:] - slave[:, :1]                                                  # (n_p, 2, 3)
        inverse, _ = _inverse_2x2(edges @ np.swapaxes(edges, 1, 2))
        # least squares of the corner offsets on the two slave edges = projection along the slave plane's normal
        projected = (master - slave[:, :1]) @ np.swapaxes(inverse @ edges, 1, 2)              # (n_p, 3, 2)
        pair, cells, areas = clipped_cells(projected)
        rule = triangle_rule(_RULE_DEGREES[self.order])
        points = np.einsum('qc,kcd->kqd', barycentric(rule.points), cells).reshape(-1, 2)
        # a cell of area s in (xi, eta) (the whole face: 1/2) is 2 s of the face area; rule weights sum to 1/2
        areas = 2.0 * areas * self.slave_areas[self.pair_slave[pair]]
        weights = (areas[:, None] * (2.0 * rule.weights)[None, :]).ravel()
        return np.repeat(pair, rule.weights.size), points, weights

    def _project(self, points, master) -> tuple:
        """((z_1, z_2) (n, 2), converged (n,)) closest points of points (n, 3) on master faces (n, r, 3) extended beyond
        their edges (corner plane, then Newton for P2); unconverged entries hold the centroid."""
        edges = master[:, 1:3] - master[:, :1]
        inverse, _ = _inverse_2x2(edges @ np.swapaxes(edges, 1, 2))
        z = np.einsum('nab,nbd,nd->na', inverse, edges, points - master[:, 0], optimize=True)
        if self.order == 1:
            converged = np.isfinite(z).all(axis=1)
            return np.where(converged[:, None], z, 1.0 / 3.0), converged
        second = np.einsum('rab,nrd->nabd', self._second, master)
        with np.errstate(over='ignore', invalid='ignore'):
            for step in range(_PROJECTION_STEPS + 1):
                values, slopes = lagrange_basis(2, z)
                distance = points - np.einsum('nr,nrd->nd', values, master)
                tangents = np.einsum('nra,nrd->nad', slopes, master)
                residual = np.einsum('nad,nd->na', tangents, distance)
                metric = tangents @ np.swapaxes(tangents, 1, 2)
                inverse, determinant = _inverse_2x2(metric - np.einsum('nabd,nd->nab', second, distance))
                if step == _PROJECTION_STEPS:   # the last pass only tests convergence
                    size = metric[:, 0, 0] + metric[:, 1, 1]
                    converged = (np.isfinite(z).all(axis=1) & (determinant > 0.0)
                                 & (np.abs(residual).max(axis=1) <= _PROJECTION_TOLERANCE * size))
                    break
                z = z + np.einsum('nab,nb->na', inverse, residual)   # Newton on (x - xbar) . tau_a = 0
        return np.where(converged[:, None], z, 1.0 / 3.0), converged

    def _slip_tangents(self, faces, z, master) -> np.ndarray:
        """(n, 2, 3) rows J_a = R_s^T tau_a of master faces at parameters z in the configuration `master` (n, r, 3): the
        tangents turned back into the reference frame with their stretch (module header)."""
        slopes = lagrange_basis(self.order, z)[1]
        tangents = np.einsum('nra,nrd->nad', slopes, master)
        edges = self.master_edges[faces]                                                     # G: columns = edges
        inverse, _ = _inverse_2x2(edges)
        cauchy = np.swapaxes(inverse, 1, 2) @ (tangents @ np.swapaxes(tangents, 1, 2)) @ inverse   # U^2 in the frame
        root = np.sqrt(np.maximum(_inverse_2x2(cauchy)[1], 0.0))
        trace = cauchy[:, 0, 0] + cauchy[:, 1, 1]
        stretch = (cauchy + root[:, None, None] * np.eye(2)) / np.sqrt(trace + 2.0 * root)[:, None, None]
        return np.swapaxes(edges, 1, 2) @ stretch @ self.master_frames[faces]

    def _stop(self, text) -> ContactSearchStale:
        self._stale = True
        return ContactSearchStale(f"contact pair '{self.name}': {text}")

    def _vertex_sums(self, vertices, values) -> np.ndarray:
        """(n_vertices,) sums of per-point values (n, 3) at the vertices (n, 3) of the points' slave faces."""
        return np.bincount(vertices.ravel(), weights=values.ravel(), minlength=self.slave_vertices.size)

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        """(contact force on the solid (n_vector,), tangent() -> _tangent_blocks, record) with the current multipliers
        and friction bounds (contact protocol; t and motion_scale unused: both sides deform)."""
        slave_nodes, master_nodes = self._positions(displacement)
        moved = self._moved(slave_nodes, master_nodes)
        if not moved <= 0.5 * self.margin:
            raise self._stop(f'a contact node moved {moved:.3g} m since the candidate search (margin '
                             f'{self.margin:.3g} m)')
        pair, xi, weights = (self.frozen_points if self.frozen_points is not None
                             else self._gauss_points(slave_nodes, master_nodes))
        self.last_points = (pair, xi, weights)
        slave_face, master_face = self.pair_slave[pair], self.pair_master[pair]
        hats = barycentric(xi)
        slave_values = lagrange_basis(self.order, xi)[0]
        master = master_nodes[master_face]
        points = np.einsum('nr,nrd->nd', slave_values, slave_nodes[slave_face])
        z, converged = self._project(points, master)
        master_values, master_slopes = lagrange_basis(self.order, z)
        tangents = np.einsum('nra,nrd->nad', master_slopes, master)
        normal = np.cross(tangents[:, 0], tangents[:, 1])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
        gap = np.einsum('nd,nd->n', points - np.einsum('nr,nrd->nd', master_values, master), normal)
        curvature = np.einsum('rab,nrd->nabd', self._second, master)                         # kap (n, 2, 2, 3)
        normal_curvature = np.einsum('nabd,nd->nab', curvature, normal)
        metric = tangents @ np.swapaxes(tangents, 1, 2)
        matrix = metric - gap[:, None, None] * normal_curvature
        inverse, determinant = _inverse_2x2(matrix)
        if not converged.all():
            self._check_unprojected(points[~converged], master[~converged])
        keep = (converged & (determinant > 0.0) & (matrix[:, 0, 0] + matrix[:, 1, 1] > 0.0)
                & (barycentric(z).min(axis=1) >= -_PARAMETER_REACH))
        # surfaces still apart but closer than contact_offset by more than the margin: not the far side of a thin body
        if np.any(keep & (gap > 0.0) & (gap < self.contact_offset - self.margin)):
            raise self._stop(f'surfaces {gap[keep & (gap > 0.0)].min():.3g} m apart are pressed together by more than '
                             f'the search margin {self.margin:.3g} m: contact_offset ({self.contact_offset:.3g} m) is '
                             'larger than the drawn gap, or search_distance is too small')
        keep &= gap - self.contact_offset >= -self.margin
        weights = np.where(keep, weights, 0.0)
        opening = gap - self.contact_offset
        vertices = self.slave_vertex_of[slave_face]                                          # (n, 3)
        weighted_hats = weights[:, None] * hats
        covered = self._vertex_sums(vertices, weighted_hats)
        carrying = self.contributing & (covered > _COVER_TOLERANCE * self.node_weight)
        inverse_cover = np.where(carrying, 1.0 / np.where(carrying, covered, 1.0), 0.0)
        mean_gap = inverse_cover * self._vertex_sums(vertices, weighted_hats * opening[:, None])
        trial = (self.multipliers if self.augmented else 0.0) - self.penalty * mean_gap
        active = carrying & (trial > 0.0)
        pressure = np.where(active, trial, 0.0)
        point_pressure = np.einsum('na,na->n', hats, pressure[vertices])
        load = point_pressure[:, None] * normal   # traction on the slave at the point; the master gets minus it
        n_vertices = self.slave_vertices.size
        traction, stick = np.zeros((n_vertices, COMPONENTS)), np.zeros(n_vertices, dtype=bool)
        mean_slip = np.zeros((n_vertices, COMPONENTS))
        friction = stiffness = None
        shear = np.zeros_like(load)
        if self.friction > 0.0:
            slip_tangents, slip = self._point_slip(slave_values, slave_face, master_face, z, keep & (opening < 0.0))
            mean_slip = inverse_cover[:, None] * np.stack(
                [self._vertex_sums(vertices, weighted_hats * slip[:, d, None]) for d in range(COMPONENTS)], axis=1)
            traction, stick, stiffness = coulomb_return_3d(mean_slip, self.tangential, self.tangential_penalty,
                                                           self.friction * self.bound_pressure * carrying)
            point_traction = np.einsum('na,nad->nd', hats, traction[vertices])
            friction = np.einsum('nab,nbd,nd->na', inverse, slip_tangents, point_traction, optimize=True)   # e = A^-1 c
            shear = np.einsum('na,nad->nd', friction, tangents)
            load = load + shear
        force = np.zeros(n_vector)
        weighted_load = weights[:, None] * load
        scatter_add(force, _vector_dofs(self.slave_local[slave_face]), _on_axis(slave_values, weighted_load))
        on_master = _on_axis(-master_values, weighted_load)
        if friction is not None:   # g e_a n^T T_a: the turn of the master's tangents
            on_master += _on_axis(np.einsum('nra,na->nr', master_slopes, friction),
                                  (weights * gap)[:, None] * normal)
        scatter_add(force, _vector_dofs(self.master_local[master_face]), on_master)
        geometry = SimpleNamespace(
            pair=pair, weights=weights, hats=hats, vertices=vertices, slave_values=slave_values,
            master_values=master_values, master_slopes=master_slopes, tangents=tangents, normal=normal, gap=gap,
            curvature=curvature, normal_curvature=normal_curvature, metric=metric, inverse=inverse,
            pressure=point_pressure, friction=friction,
            slip_tangents=slip_tangents if friction is not None else None)
        record = {'pressure': pressure, 'traction': traction, 'stick': stick & carrying, 'slip': mean_slip,
                  'gap': np.where(carrying, mean_gap, np.inf), 'covered': np.where(carrying, covered, 0.0),
                  'total': weighted_load.sum(axis=0), 'normal_force': float(weights @ point_pressure),
                  'shear': (weights[:, None] * shear).sum(axis=0), 'u': np.asarray(displacement, dtype=np.float64),
                  'points': (slave_face, xi, master_face, z, weights, opening, point_pressure, points)}
        return force, lambda: self._tangent_blocks(geometry, active, inverse_cover, stiffness), record

    def _check_unprojected(self, points, master) -> None:
        """ContactSearchStale when a point without a closest point on its P2 master face lies below the corner plane
        (an open one is only left out)."""
        normals, _ = face_normals(master[:, :3])
        opening = np.einsum('nd,nd->n', points - master[:, 0], normals) - self.contact_offset
        if np.any((opening < 0.0) & (opening >= -self.margin)):
            raise self._stop('a penetrating point has no closest point on its distorted master face')

    def _point_slip(self, slave_values, slave_face, master_face, z, touching) -> tuple:
        """(J (n, 2, 3), slip vectors (n, 3)) of the Gauss points since the committed configuration (module header);
        ContactSearchStale when a touching point had no projection there (an open one: slip 0)."""
        slave_nodes, master_nodes = self._positions(self.committed)
        master = master_nodes[master_face]
        before, converged = self._project(np.einsum('nr,nrd->nd', slave_values, slave_nodes[slave_face]), master)
        if np.any(touching & ~converged):
            raise self._stop('a point in contact cannot be followed back to the start of the increment')
        tangents = self._slip_tangents(master_face, before, master)
        return tangents, np.einsum('na,nad->nd', np.where(converged[:, None], z - before, 0.0), tangents)

    # ---- tangent ----
    def _tangent_blocks(self, geometry, active, inverse_cover, stiffness) -> list:
        """[(loaded pairs, blocks (n, L, L)), then per row class (loaded vertices, row blocks (n, 3 W, 3 W))] of
        d(-force) / du; every block left out is zero."""
        width = COMPONENTS * self.pair_dofs.shape[1]
        held = active.copy()
        if stiffness is not None:
            held |= stiffness.any(axis=(1, 2))
        chosen = np.flatnonzero((geometry.weights > 0.0) & held[geometry.vertices].any(axis=1))
        members = np.unique(geometry.pair[chosen])
        pair_blocks = np.zeros((members.size, width, width))
        flat_size = COMPONENTS * self._row_total
        normal_rows = np.zeros(flat_size)
        slip_rows = None if stiffness is None else np.zeros((COMPONENTS, flat_size))
        batch = max(1, _BATCH_BYTES // (8 * width * width))
        for start in range(0, chosen.size, batch):
            rows = chosen[start:start + batch]
            pairs, first = np.unique(geometry.pair[rows], return_index=True)   # the points are sorted by pair
            products, gap_rows, z_rows = self._point_products(geometry, rows)
            pair_blocks[np.searchsorted(members, pairs)] += np.add.reduceat(products, first, axis=0)
            slots = _vector_dofs(self._row_slots[pairs]).ravel()                              # (pairs, 3, L)
            hats = geometry.weights[rows, None] * geometry.hats[rows]
            vectors = np.add.reduceat(hats[:, :, None] * gap_rows[:, None, :], first, axis=0)
            normal_rows += np.bincount(slots, weights=vectors.ravel(), minlength=flat_size)
            if slip_rows is not None:
                slips = np.einsum('nai,nal->nil', geometry.slip_tangents[rows], z_rows)
                for component in range(COMPONENTS):
                    vectors = np.add.reduceat(hats[:, :, None] * slips[:, None, component], first, axis=0)
                    slip_rows[component] += np.bincount(slots, weights=vectors.ravel(), minlength=flat_size)
        result = [(members, pair_blocks)]
        normal_scale = np.where(active, self.penalty * inverse_cover, 0.0)
        for vertices, starts, scalar_width in self._row_classes:
            loaded = np.flatnonzero(held[vertices])
            nodes = vertices[loaded]
            columns = COMPONENTS * starts[loaded][:, None] + np.arange(COMPONENTS * scalar_width)
            vectors = normal_rows[columns]
            blocks = (normal_scale[nodes, None] * vectors)[:, :, None] * vectors[:, None, :]
            if slip_rows is not None:
                slips = slip_rows[:, columns].transpose(1, 0, 2)                              # V_A (n, 3, 3 W)
                scale = (self.tangential_penalty * inverse_cover)[nodes, None, None]
                blocks += np.swapaxes(slips, 1, 2) @ ((scale * stiffness[nodes]) @ slips)
            result.append((loaded, blocks))
        return result

    def _point_products(self, geometry, rows) -> tuple:
        """(-w (p Hg + (q . J)_a Hz_a) (n, L, L), dg (n, L), dz (n, 2, L)) of the Gauss points `rows` (module
        header)."""
        g = SimpleNamespace(**{name: values[rows] for name, values in vars(geometry).items() if values is not None})
        n = len(rows)
        nothing = np.zeros_like(g.slave_values)
        both = np.concatenate([g.slave_values, -g.master_values], axis=1)                    # a (n, R)
        slopes = [np.concatenate([nothing, g.master_slopes[..., a]], axis=1) for a in range(2)]   # T_a
        gap_rows = _on_axis(both, g.normal)
        n_slopes = np.stack([_on_axis(slope, g.normal) for slope in slopes], axis=1)         # n^T T_a (n, 2, L)
        right = np.stack([_on_axis(both, g.tangents[:, a]) for a in range(2)], axis=1) + g.gap[:, None, None] * n_slopes
        z_rows = g.inverse @ right
        turn = n_slopes + g.normal_curvature @ z_rows                                        # q_a = n^T dtau_a
        weight = (g.weights * g.pressure)[:, None, None]
        left = [-weight * g.gap[:, None, None] * (_inverse_2x2(g.metric)[0] @ turn), weight * turn, weight * z_rows]
        other = [turn, z_rows, n_slopes]
        if geometry.friction is not None:
            weight = g.weights[:, None, None]
            along = np.einsum('na,nad->nd', g.friction, g.tangents)                          # e_a tau_a
            distance = _on_components(both) - np.einsum('nad,nal->ndl', g.tangents, z_rows)  # dd
            tangent = (_on_components(sum(g.friction[:, a, None] * slopes[a] for a in range(2)))
                       + np.einsum('na,nabd,nbl->ndl', g.friction, g.curvature, z_rows, optimize=True))   # e_a dtau_a
            bend = np.einsum('nabd,nd->nab', g.curvature, along)
            mixed = np.einsum('na,rab->nrb', g.friction, self._second)                       # e_a N_m,ab
            rest = np.stack([-_on_axis(slopes[a], along)
                             + g.gap[:, None] * _on_axis(np.concatenate([nothing, mixed[..., a]], axis=1), g.normal)
                             for a in range(2)], axis=1) - 0.5 * (bend @ z_rows)             # R_a
            left += [-weight * distance, -weight * tangent, -weight * rest, -weight * z_rows]
            other += [tangent, distance, z_rows, rest]
        products = np.swapaxes(np.concatenate(left, axis=1), 1, 2) @ np.concatenate(other, axis=1)
        return products.reshape(n, gap_rows.shape[1], gap_rows.shape[1]), gap_rows, z_rows

    # ---- history ----
    def accept(self, record) -> None:
        """Keep a converged state: u_n <- u, lambda_T <- q carried to the tangent plane of the new position, pbar <- p
        (penalty)."""
        if self.friction > 0.0:
            slave_face, xi, master_face, _, weights, _, _, _ = record['points']
            vertices = self.slave_vertex_of[slave_face]
            weighted = weights[:, None] * barycentric(xi)
            normals = np.stack([self._vertex_sums(vertices, weighted * self.master_normals[master_face, d, None])
                                for d in range(COMPONENTS)], axis=1)
            normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
            traction = record['traction']
            in_plane = traction - np.einsum('kd,kd->k', traction, normals)[:, None] * normals
            length = np.linalg.norm(in_plane, axis=1)
            stretch = np.linalg.norm(traction, axis=1) / np.where(length > 0.0, length, 1.0)
            self.tangential = in_plane * stretch[:, None]
            self.committed = np.array(record['u']).reshape(-1, COMPONENTS)
        if not self.augmented:
            self.bound_pressure = np.array(record['pressure'])
        self.state = {name: value for name, value in record.items() if name != 'u'}

    # ---- results ----
    def _require_state(self) -> dict:
        if self.state is None:
            raise RuntimeError(f"contact pair '{self.name}': no converged solve yet")
        return self.state

    def nodal_state(self) -> dict:
        """Per slave vertex of the last converged state: 'node' (mesh node), 'pressure' [Pa] (nominal: per undeformed
        slave area; between the nodes linear), 'gap' [m] (mean over the vertex's covered part, contact_offset taken off;
        inf without a master opposite), 'covered' int N_A dA [m^2] over the covered part, 'traction' (n, 3) [Pa] and
        'slip' (n, 3) [m] of the last increment: friction on the slave and the slip of the slave along the master, both
        in the master's undeformed tangent plane, 'stick' bool."""
        state = self._require_state()
        node = np.empty(self.slave_vertices.size, dtype=np.int64)
        node[self.slave_vertex_of.ravel()] = self.slave_corners.ravel()
        return {'node': node, **{name: state[name] for name in ('pressure', 'gap', 'covered', 'traction', 'slip',
                                                                'stick')}}

    def contact_points(self) -> dict:
        """The integration points of the last converged state that see a master face: 'slave_face', 'master_face' (mesh
        faces), 'slave_element', 'master_element' (the solid's element behind each), 'slave_nodes', 'master_nodes'
        (n, 3) (the faces' corner nodes) with the barycentric coordinates 'slave_coordinates', 'master_coordinates'
        (n, 3) of the point and of its partner (the master's may lie slightly off [0, 1] at a facet edge), 'weight'
        [m^2 of undeformed slave area], 'gap' [m] (contact_offset taken off), 'pressure' [Pa], 'position' (n, 3) [m]. A
        flux h(p) between the bodies integrates as sum weight h [u] over them, which conserves it exactly."""
        return self._point_table(self._require_state()['points'])

    def drawn_points(self) -> dict:
        """contact_points() of the drawn geometry before the first solve, every pressure 0 (what presses the bodies is
        not known yet): the start state other physics read. RuntimeError after a solve."""
        if self.state is not None:
            raise RuntimeError(f"contact pair '{self.name}': drawn_points is the state before the first solve")
        n_vector = COMPONENTS * self.n_dofs
        points = self._point_table(self.evaluate(np.zeros(n_vector), 0.0, n_vector)[2]['points'])
        points['pressure'] = np.zeros_like(points['pressure'])
        return points

    def _point_table(self, record_points) -> dict:
        slave_face, xi, master_face, z, weights, opening, pressure, points = record_points
        kept = np.flatnonzero(weights > 0.0)
        slave_face, master_face = slave_face[kept], master_face[kept]
        return {'slave_face': self.bound_slaves[slave_face], 'master_face': self.bound_masters[master_face],
                'slave_element': self.slave_elements[slave_face], 'master_element': self.master_elements[master_face],
                'slave_nodes': self.slave_corners[slave_face], 'master_nodes': self.master_corners[master_face],
                'slave_coordinates': barycentric(xi[kept]), 'master_coordinates': barycentric(z[kept]),
                'weight': weights[kept], 'gap': opening[kept], 'pressure': pressure[kept], 'position': points[kept]}

    def table_row(self) -> list:
        """contact3d.CONTACT_TABLE_COLUMNS_3D of the last converged state: the master's force on the slave body F_x,
        F_y, F_z, F_n = int p dA, gap_min the smallest mean gap of a slave vertex, pressure_max, contact_area /
        stick_area the covered area of the pressed / sticking vertices, F_t the size of the summed friction force."""
        state = self._require_state()
        touching = state['pressure'] > 0.0
        gaps = state['gap'][np.isfinite(state['gap'])]
        return [self.name, *(float(value) for value in state['total']), state['normal_force'],
                float(gaps.min()) if gaps.size else math.nan, float(state['pressure'].max(initial=0.0)),
                float(state['covered'][touching].sum()), float(np.linalg.norm(state['shear'])),
                float(state['covered'][touching & state['stick']].sum())]
