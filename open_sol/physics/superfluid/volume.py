"""BulkPotential: velocity potential of the superfluid helium that fills holes, slots and gaps (real finite elements on
the filled mesh elements: tetrahedra, or (r, z) triangles at azimuthal order m) and its join to the film on the free
surface. Host numpy, scipy inside functions."""
# Incompressible helium, normal fluid clamped, v_s = grad Phi. In the filled volume lap Phi = 0, on its walls dPhi/dn =
# 0 (natural), on a mouth (free surface, normal n out of the helium) rho eta_t = rho_b dPhi/dn, rho_b = rho_s of bulk
# helium. Tested with Psi* the volume adds one more positive stiffness to the film's equation 'eta' (header of
# linear.py):
#   rho M eta_t = L phi + V Phi,   V = int rho_b grad Phi . grad Psi* dV,
# where the trace of Phi on a mouth IS the film field phi there: shared dofs, matched by mesh entity (node k, or number
# of nodes + edge k: the numbering of FilmSpace.dof_entities and of the Lagrange maps of fem.dofs / fem.dofs3d; P2 has
# no face or cell dofs). At the rim the shared test function balances the mass flux of film and volume.
# Outline of order m: Phi(r, z) exp(-j m phi), dV = 2 pi r dr dz, |grad Phi|^2 = |grad_rz Phi|^2 + (m / r)^2 |Phi|^2
# (that of the travelling wave, as in space.py); for m >= 1 Phi = 0 on the axis: those dofs are held.
# Compressibility left out: relative error (omega l / c1)^2 of a filled part of extent l, c1 = 238 m/s.
#
# Assembly. With G^a = grad xi_a the block of an element is sum_ab sum_q w (G^a . G^b) dN_i/dxi_a dN_j/dxi_b: (m, q)
# weights times a (q, n^2) table of the reference cell. The blocks of rho_b = 1 are kept, a coefficient per element
# scales them.
from functools import cached_property

import numpy as np

from .space import checked_order, compressed_dofs, exposed_facets

AXIS_TOLERANCE = 1e-9          # x the largest radius: a dof this close to the axis lies on it (as space_curve)
AXIAL_DEGREE = 6               # triangle rule at order m >= 1: (m / r)^2 r is no polynomial away from the axis


class BulkPotential:
    """Lagrange space (P1 / P2, `order` as the film's) of the potential on filled `elements` (int indices, a bool mask
    or None: all) of a TetrahedronMesh, or of a TriangleMesh in the (r, z) plane with r = x - axis_x (axis_x needed: a
    plane drawing has no volume) at azimuthal_order m. Read-only data: elements (m,) ascending mesh indices,
    element_dofs (m, n), entities (n_dofs,) mesh entity of each dof, ascending; held (n_dofs,) bool: axis dofs at m >=
    1."""

    def __init__(self, mesh, elements, order, azimuthal_order=0, axis_x=None):
        from ...fem.dofs import _subset
        from ...fem.dofs3d import element_entities
        from ...fem.mesh3d import TetrahedronMesh
        self.mesh, self.order = mesh, checked_order(order)
        self.solid = isinstance(mesh, TetrahedronMesh)
        if self.solid and (axis_x is not None or azimuthal_order):
            raise ValueError('helium volume: an axis and an azimuthal order belong to an (r, z) model, not to '
                             'tetrahedra')
        if not self.solid and axis_x is None:
            raise ValueError('helium volume: triangles are a volume only around an axis (axis_x); a flat film model '
                             'has none, use the 3D type')
        if int(azimuthal_order) != azimuthal_order or azimuthal_order < 0:
            raise ValueError(f'helium volume: the azimuthal order must be an integer >= 0, got {azimuthal_order!r}')
        self.azimuthal_order, self.axis_x = int(azimuthal_order), None if self.solid else float(axis_x)
        self.elements = _subset(mesh, elements)
        if not self.elements.size:
            raise ValueError('helium volume: no mesh element is filled')
        if self.solid:
            local = element_entities(mesh, self.order, self.elements)
        else:
            local = mesh.triangles[self.elements].astype(np.int64)
            if self.order == 2:
                middle = mesh.n_points + mesh.element_edges[self.elements].astype(np.int64)
                local = np.concatenate([local, middle], axis=1)
        self.element_dofs, self.entities = compressed_dofs(local)
        self.held = np.zeros(self.n_dofs, dtype=bool)
        if not self.solid:
            radius = self.dof_points[:, 0] - self.axis_x
            tolerance = AXIS_TOLERANCE * float(np.abs(radius).max())
            if radius.min() < -tolerance:
                raise ValueError(f'helium volume: a filled element reaches the axis side r < 0 (axis at x = '
                                 f'{axis_x:.6g} m)')
            if self.azimuthal_order:
                self.held = radius <= tolerance

    @property
    def n_dofs(self) -> int:
        return len(self.entities)

    @cached_property
    def dof_points(self) -> np.ndarray:
        """(n_dofs, 3 | 2) [m] of the dofs: nodes, then edge midpoints (on the curve of a curved P2 edge)."""
        mesh, is_node = self.mesh, self.entities < self.mesh.n_points
        points = np.empty((self.n_dofs, mesh.points.shape[1]))
        points[is_node] = mesh.points[self.entities[is_node]]
        edges = self.entities[~is_node] - mesh.n_points
        if not self.solid:
            points[~is_node] = mesh.midside_points[edges]
        elif mesh.curved:
            points[~is_node] = mesh.edge_midpoints[edges]
        else:
            points[~is_node] = mesh.points[mesh.edges[edges]].mean(axis=1)
        return points

    # ---- integrals ----
    def _groups(self):
        """(positions in `elements`, (q,) rule weights, (q, n) values, (q, n, d) reference slopes, (m, q) measure per
        reference volume, (m, q | 1, d, d) dxi_a / dx_c, (m, q) radius or None) per chunk of straight or curved
        elements."""
        from ...fem.assembly import CHUNK_ELEMENTS
        mesh = self.mesh
        if self.solid:
            from ...fem.assembly3d import curved_rule_degree
            from ...fem.curved3d import curved_geometry
            from ...fem.elements3d import lagrange_basis_3d, tetrahedron_geometry
            from ...fem.quadrature3d import tetrahedron_rule
            straight = 2 * (self.order - 1)
            degrees = straight, curved_rule_degree(straight)
            curved = self.order == 2 and mesh.curved
            bent = mesh.curved_elements()[self.elements] if curved else np.zeros(len(self.elements), dtype=bool)
        else:
            from ...fem.elements import curved_elements, element_geometry, lagrange_basis
            from ...fem.quadrature import CURVED_DEGREE, triangle_rule
            degrees = (AXIAL_DEGREE if self.azimuthal_order else 2 * self.order - 1), max(AXIAL_DEGREE, CURVED_DEGREE)
            bent = curved_elements(mesh, self.elements) & (self.order == 2)
        for mask, degree, is_bent in ((~bent, degrees[0], False), (bent, degrees[1], True)):
            chosen = np.flatnonzero(mask)
            for start in range(0, len(chosen), CHUNK_ELEMENTS):
                positions = chosen[start:start + CHUNK_ELEMENTS]
                elements = self.elements[positions]
                if self.solid:
                    rule, radius = tetrahedron_rule(degree), None
                    values, slopes = lagrange_basis_3d(self.order, rule.points)
                    if is_bent:
                        geometry = curved_geometry(mesh, elements, rule.points)
                        measure, inverse = np.abs(geometry.determinant), geometry.inverse
                    else:
                        geometry = tetrahedron_geometry(mesh, elements)
                        measure = np.broadcast_to(np.abs(geometry.determinant)[:, None], (len(elements), len(values)))
                        inverse = geometry.inverse[:, None]
                else:
                    rule = triangle_rule(degree)
                    values, slopes = lagrange_basis(self.order, rule.points)
                    geometry = element_geometry(mesh, elements, rule.points, self.order)
                    radius, inverse = geometry.points[..., 0] - self.axis_x, geometry.inverse
                    measure = 2.0 * np.pi * radius * geometry.determinant
                yield positions, rule.weights, values, slopes, measure, inverse, radius

    @cached_property
    def _integrals(self) -> tuple:
        """((m, n^2) element blocks of int grad Phi . grad Psi* dV, (m,) element volumes [m^3])."""
        count = self.element_dofs.shape[1]
        blocks, volumes = np.empty((len(self.elements), count ** 2)), np.empty(len(self.elements))
        for positions, rule_weights, values, slopes, measure, inverse, radius in self._groups():
            weights = measure * rule_weights
            volumes[positions] = weights.sum(axis=1)
            part = 0.0
            for a in range(slopes.shape[2]):
                for b in range(a, slopes.shape[2]):
                    table = slopes[:, :, None, a] * slopes[:, None, :, b]
                    if a != b:
                        table = table + slopes[:, :, None, b] * slopes[:, None, :, a]
                    metric = np.einsum('mqc,mqc->mq', inverse[:, :, a], inverse[:, :, b])
                    part = part + (weights * metric) @ table.reshape(len(table), -1)
            if self.azimuthal_order:
                table = (values[:, :, None] * values[:, None, :]).reshape(len(values), -1)
                part = part + (weights * (self.azimuthal_order / radius) ** 2) @ table
            blocks[positions] = part
        return blocks, volumes

    @cached_property
    def pattern(self):
        from ...fem.fixed_pattern import FixedPatternCsr
        return FixedPatternCsr(self.n_dofs, [self.element_dofs])

    @property
    def element_volumes(self) -> np.ndarray:
        """(m,) [m^3] (the full ring of an (r, z) element)."""
        return self._integrals[1]

    @property
    def volume(self) -> float:
        """Volume of the filled elements [m^3]."""
        return float(self.element_volumes.sum())

    def stiffness(self, coef=1.0):
        """CSR (n_dofs, n_dofs) of int coef grad Phi . grad Psi* dV; coef: real number or (m,) per filled element."""
        coef = np.asarray(coef)
        if np.iscomplexobj(coef) or coef.shape not in ((), (len(self.elements),)) or not np.isfinite(coef).all():
            raise ValueError(f'helium volume: a coefficient must be a real finite number or {len(self.elements)} '
                             f'values per filled element, got shape {coef.shape}')
        count = self.element_dofs.shape[1]
        data = np.zeros(self.pattern.nnz)
        self.pattern.add(data, 0, (np.reshape(coef, (-1, 1)) * self._integrals[0]).reshape(-1, count, count))
        matrix = self.pattern.full(data)
        matrix.has_canonical_format = True
        return matrix

    def element_flow(self, potential) -> tuple:
        """Of a potential Phi (n_dofs,), means over each filled element: Phi (m,), grad Phi (m, d) in the coordinates of the
        mesh, |grad Phi|^2 (m,) with (order / r)^2 |Phi|^2; rho_b / 2 x the last x element_volumes is its kinetic energy."""
        potential = np.asarray(potential)[self.element_dofs]
        count, size = len(self.elements), self.mesh.points.shape[1]
        means, squares = np.empty(count, dtype=potential.dtype), np.empty(count)
        gradients = np.empty((count, size), dtype=potential.dtype)
        for positions, rule_weights, values, slopes, measure, inverse, radius in self._groups():
            weights = measure * rule_weights
            weights = weights / weights.sum(axis=1, keepdims=True)
            local = potential[positions]
            at = local @ values.T
            inverse = np.broadcast_to(inverse, (len(local), len(values)) + inverse.shape[2:])
            gradient = np.einsum('mn,qna,mqac->mqc', local, slopes, inverse, optimize=True)
            square = (np.abs(gradient) ** 2).sum(axis=-1)
            if self.azimuthal_order:
                square = square + (self.azimuthal_order / radius) ** 2 * np.abs(at) ** 2
            means[positions], squares[positions] = (weights * at).sum(axis=1), (weights * square).sum(axis=1)
            gradients[positions] = np.einsum('mq,mqc->mc', weights, gradient)
        return means, gradients, squares

    # ---- the join to the film ----
    @cached_property
    def _bodies(self) -> tuple:
        from scipy.sparse.csgraph import connected_components
        return connected_components(self.pattern.full(np.ones(self.pattern.nnz)), directed=False)

    @property
    def n_bodies(self) -> int:
        """Filled volumes that share no dof."""
        return int(self._bodies[0])

    @property
    def body_of_dof(self) -> np.ndarray:
        """(n_dofs,) filled volume of each dof."""
        return self._bodies[1]

    def split(self, space) -> tuple:
        """(film_dof (n_dofs,): the film dof each dof is shared with, -1: none; interior (n_dofs,) bool). ValueError
        when the film space does not fit: another mesh, element order or azimuthal order, free surface elements other
        than the faces between the volume and the outside, film on a wall inside, a volume without a mouth."""
        if space.kind != ('surface' if self.solid else 'outline') or space.mesh is not self.mesh:
            raise ValueError('helium volume: the film space must lie on the faces of the same mesh')
        if (space.order, space.azimuthal_order) != (self.order, self.azimuthal_order):
            raise ValueError(f'helium volume: element order {self.order} and azimuthal order {self.azimuthal_order} '
                             f'against {space.order} and {space.azimuthal_order} of the film')
        filled = np.zeros(self.mesh.n_elements + 1, dtype=bool)              # last entry: outer element -1, none
        filled[self.elements] = True
        mouths = filled[space.parent_elements]
        if filled[space.outer_elements].any():
            raise ValueError(f'helium volume: {int(filled[space.outer_elements].sum())} film elements lie on a wall '
                             'inside the filled volume: they carry no film')
        if not np.array_equal(mouths, space.free_surface):
            raise ValueError(f'helium volume: {int((mouths ^ space.free_surface).sum())} film elements are marked as '
                             'free surface without a filled element below, or lie on one without the mark')
        found = np.minimum(np.searchsorted(space.dof_entities, self.entities), space.n_dofs - 1)      # both ascending
        film = np.where(space.dof_entities[found] == self.entities, found, -1)
        shared = np.zeros(space.n_dofs, dtype=bool)
        shared[film[film >= 0]] = True
        if not shared[space.element_dofs[mouths]].all():
            raise ValueError('helium volume: the film space and the volume number the mesh entities differently')
        wet = np.zeros(self.n_bodies, dtype=bool)
        wet[self.body_of_dof[np.isin(film, space.element_dofs[mouths])]] = True
        if not wet.all():
            place = self.dof_points[self.body_of_dof == int(np.argmin(wet))].mean(axis=0)
            raise ValueError(f'helium volume: {int((~wet).sum())} filled volumes have no free surface (one around '
                             f"{', '.join(f'{value:.4g}' for value in place)} m): no mouth, nothing can flow in or out")
        return film, film < 0

    def boundary_space(self, space):
        """FilmSpace on the walls and mouths of the volume (normals out of the helium), whose loads are boundary integrals of
        the potential's own functions; space: the film space with the mouths. Other facets on the outside of the mesh
        (axis, mirror planes) are left out: nothing crosses them."""
        filled = np.zeros(self.mesh.n_elements, dtype=bool)
        filled[self.elements] = True
        facets = exposed_facets(self.mesh.face_elements if self.solid else self.mesh.edge_elements, filled)
        facets = np.union1d(facets, space.element_entities[space.free_surface])
        if self.solid:
            from .space_surface import surface_film_space
            return surface_film_space(self.mesh, facets, filled, order=self.order)
        from .space_curve import outline_film_space
        return outline_film_space(self.mesh, facets, filled, axis_x=self.axis_x, azimuthal_order=self.azimuthal_order,
                                  order=self.order)

    def grown_dofs(self, space) -> np.ndarray:
        """(n_dofs,) place of each dof in the potential extended by `coupling`: the film's dofs, then the interior ones."""
        film, interior = self.split(space)
        return np.where(interior, space.n_dofs + np.cumsum(interior) - 1, film)

    def coupling(self, space, superfluid_density) -> tuple:
        """The arguments of LinearFilm.extend_potential for a film on `space`: V of the module header split into film
        dofs s and interior dofs i, (V_ss (n_film, n_film), V_si (n_film, n_i), V_ii, film part of each interior dof,
        held (n_i,)); superfluid_density rho_b [kg/m^3] > 0: number or per filled element."""
        import scipy.sparse
        if not (np.asarray(superfluid_density) > 0.0).all():
            raise ValueError('helium volume: the superfluid density must be > 0 in every filled element')
        film, interior = self.split(space)
        labels = np.zeros(self.n_bodies, dtype=np.int64)
        labels[self.body_of_dof[~interior]] = space.component_of_dof[film[~interior]]
        if (labels[self.body_of_dof[~interior]] != space.component_of_dof[film[~interior]]).any():
            raise ValueError('helium volume: a filled volume joins films that the film space holds for separate parts: '
                             'build it with filled_elements')
        inner = np.cumsum(interior) - 1                                      # number of an interior dof
        matrix = self.stiffness(superfluid_density).tocoo()
        row_in, column_in = interior[matrix.row], interior[matrix.col]

        def block(chosen, rows, columns, shape):
            places = rows[matrix.row[chosen]], columns[matrix.col[chosen]]
            return scipy.sparse.csr_matrix((matrix.data[chosen], places), shape=shape)
        n_film, n_inner = space.n_dofs, int(interior.sum())
        return (block(~row_in & ~column_in, film, film, (n_film, n_film)),
                block(~row_in & column_in, film, inner, (n_film, n_inner)),
                block(row_in & column_in, inner, inner, (n_inner, n_inner)),
                labels[self.body_of_dof[interior]], self.held[interior])

    def dof_values(self, space, phi, bulk) -> np.ndarray:
        """(n_dofs,) potential on the volume's dofs from the film field 'phi' (n_film,) and the field 'bulk' (interior
        dofs) of FilmSystem.to_fields (a mode's phi_amplitude and extra['bulk'])."""
        film, interior = self.split(space)
        phi, bulk = np.asarray(phi), np.asarray(bulk)
        if phi.shape != (space.n_dofs,) or bulk.shape != (int(interior.sum()),):
            raise ValueError(f'helium volume: potentials of shape {phi.shape} and {bulk.shape} for {space.n_dofs} film '
                             f'and {int(interior.sum())} interior dofs')
        result = np.empty(self.n_dofs, dtype=np.result_type(phi, bulk))
        result[~interior], result[interior] = phi[film[~interior]], bulk
        return result
