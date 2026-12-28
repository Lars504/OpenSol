"""FilmSpace, the finite element space of a superfluid film (thickness and velocity potential on the same Lagrange dofs)
with its integrals, field reads and point evaluation, whatever surface carries the film; the planar film on triangles
(planar_film_space) and the selection of a solid's exposed facets. Host numpy, scipy inside functions."""
# One interface, three families: planar (elements of a TriangleMesh; here), curve (space_curve: cells of a 1D model, or
# the outline of a solid in the (r, z) plane at azimuthal order m), surface (space_surface: faces of a TetrahedronMesh).
# Everything below works on arrays (m elements, q quadrature points, n local dofs, c gradient components) that a family
# hands to the constructor; a topic module (optics, heat, vortices, time stepping) never asks which family it has.
#
# Integrals. An element is the image x(xi) of a reference cell; with the dual base vectors G^a = grad_s xi_a (tangent to
# the surface, G^a . dx/dxi_b = delta_ab) a field u = sum_i u_i N_i(xi) has the surface gradient sum_a (du/dxi_a) G^a, so
#   mass       int c u v dA           -> sum_q w c N_i N_j
#   stiffness  int c grad u . grad v* -> sum_ab sum_q w c (G^a . G^b) dN_i/dxi_a dN_j/dxi_b
# each a matrix product of (m, q) weights with a (q, n^2) table of the reference cell: no Python loop, no array per
# (element, point, dof pair). Every matrix sits on ONE canonical CSR pattern (explicit zeros kept), so `combine` adds
# their values and a factorisation can refresh in place.
# Order m of an outline: u(s, phi) = u(s) exp(-j m phi) (with exp(+j omega t), as the body-of-revolution optics: m > 0
# runs towards +phi). grad u gets the phi component -j k u, k = m / r, so a stiffness gains k^2 u v* and the gradient
# terms (advection, gradient_load) are complex; test functions are conjugated. dA = 2 pi r ds, so for m >= 1 quadratic
# forms are those of the TRAVELLING wave exp(-j m phi) (a standing cos(m phi) of the same peak has half of them).
# Edges of a film are natural: no flux, dh/dn = 0. Corners of an outline and edges of a solid share their dofs: thickness
# and potential are continuous and the flux that leaves one side enters the other.
# Coefficients (`coef`, `density`): a number, (m,) per element or (m, q) per quadrature point, real or complex.
# Filled volumes. Where a hole is full of helium its free surface (the mouth) belongs to the space as elements with
# free_surface True: the field there is the height of the surface above the plane of the coated face beside it, one
# continuous field with the thickness (shared rim dofs), of either sign. A filled volume joins the film parts it touches
# into one (`links`): one chemical potential, one conserved volume, one constant potential.
from functools import cached_property

import numpy as np

from ...fem.fixed_pattern import FixedPatternCsr, scatter_add
from ...fem.mesh import one_sided, side_members

ORDERS = (1, 2)               # Lagrange orders of a film field
STRAIGHT_RULE_DEGREE = 4      # triangle rule on straight elements (P2 mass exact)
CURVED_RULE_DEGREE = 6        # as soon as one film element is curved


class FilmSpace:
    """Lagrange space of film fields (module header). Read-only data:
    n_dofs, order, element_dofs (m, n) int64; dof_points (n_dofs, d) [m]; dof_entities (n_dofs,) mesh entity of a dof
    (node k, or number of nodes + edge / cell k for a P2 middle dof); held (n_dofs,) bool: dofs fixed at 0;
    points (m, q, d) [m], weights (m, q) (sum = area [m^2], full ring for an outline), normals (m, q, 2 | 3) out of the
    solid; reference_points: the rule in the coordinates `sampling_matrix` takes;
    element_entities (m,): mesh element / cell / edge / face of each film element; parent_elements (m,): mesh element
    whose material carries the film; outer_elements (m,): the one on the vacuum side (-1: the film lies on the element
    itself); azimuthal_order m; gradient_names: the components of gradients and of vectors given to the integrals;
    free_surface (m,) bool: free surfaces of filled volumes (header; their parent_elements hold the helium), no film;
    links (k, 2) int64: dof pairs whose parts a filled volume joins; curvatures (m, q, 2) [1/m]: principal curvatures of
    the wall, > 0 where it is concave towards the helium (0 on flat elements)."""

    kind = ''                 # 'planar' | 'line' | 'outline' | 'surface'
    gradient_names = ()

    def __init__(self, *, order, element_dofs, dof_entities, dof_points, basis, derivatives, weights, dual_vectors,
                 points, normals, reference_points, element_entities, parent_elements, outer_elements=None,
                 azimuthal_order=0, wavenumber=None, held=None, free_surface=None, links=None, curvatures=None):
        self.order = int(order)
        self.element_dofs = np.asarray(element_dofs, dtype=np.int64)
        self.n_dofs = len(dof_entities)
        self.dof_entities = dof_entities
        self.dof_points = dof_points
        self.weights, self.points, self.normals = weights, points, normals
        self.reference_points = reference_points
        self.element_entities = np.asarray(element_entities, dtype=np.int64)
        self.parent_elements = np.asarray(parent_elements, dtype=np.int64)
        self.outer_elements = (np.full(len(self.element_dofs), -1, dtype=np.int64) if outer_elements is None
                               else np.asarray(outer_elements, dtype=np.int64))
        self.free_surface = (np.zeros(len(self.element_dofs), dtype=bool) if free_surface is None
                             else np.asarray(free_surface, dtype=bool))
        self.links = (np.empty((0, 2), dtype=np.int64) if links is None else np.asarray(links, dtype=np.int64))
        self.curvatures = (np.broadcast_to(0.0, np.shape(weights) + (2,)) if curvatures is None
                           else np.asarray(curvatures, dtype=np.float64))
        if (self.free_surface.shape != (len(self.element_dofs),) or self.links.ndim != 2 or self.links.shape[1] != 2
                or self.curvatures.shape != np.shape(weights) + (2,)):
            raise ValueError(f'superfluid film ({self.kind}): free_surface must be (m,), links (k, 2) and curvatures '
                             f'(m, q, 2), got {self.free_surface.shape}, {self.links.shape}, {self.curvatures.shape}')
        if self.links.size and not (self.links.min() >= 0 and self.links.max() < self.n_dofs):
            raise ValueError(f'superfluid film ({self.kind}): links name dofs that do not exist')
        self.azimuthal_order = int(azimuthal_order)
        self.held = np.zeros(self.n_dofs, dtype=bool) if held is None else np.asarray(held, dtype=bool)
        self.pattern = FixedPatternCsr(self.n_dofs, [self.element_dofs])
        self._basis = np.asarray(basis, dtype=np.float64)                 # (q, n)
        self._derivatives = np.asarray(derivatives, dtype=np.float64)     # (q, n, a) d N / d xi_a
        self._dual = dual_vectors                                         # (m, q, a, c) G^a
        self._wavenumber = wavenumber                                     # (m, q) k = m / r, None without an azimuth
        if not (np.isfinite(weights).all() and (weights > 0.0).all()):
            raise ValueError(f'superfluid film ({self.kind}): a film element has no area (a degenerate or folded '
                             'element: refine the mesh there)')
        count = self._basis.shape[1]
        self._mass_table = (self._basis[:, :, None] * self._basis[:, None, :]).reshape(-1, count * count)
        axes = self._derivatives.shape[2]
        self._metric, self._stiffness_tables = [], []                     # G^a . G^b (m, q) and its (q, n^2) table
        for a in range(axes):
            for b in range(a, axes):
                first, second = self._derivatives[:, :, a], self._derivatives[:, :, b]
                table = first[:, :, None] * second[:, None, :]
                if a != b:
                    table = table + second[:, :, None] * first[:, None, :]
                self._metric.append(np.einsum('mqc,mqc->mq', self._dual[:, :, a], self._dual[:, :, b]))
                self._stiffness_tables.append(table.reshape(-1, count * count))

    # ---- sizes ----
    @property
    def n_elements(self) -> int:
        return self.element_dofs.shape[0]

    @property
    def n_points(self) -> int:
        """Quadrature points per element."""
        return self.weights.shape[1]

    @cached_property
    def area(self) -> float:
        """Film area [m^2] (a 1D model: length x depth), free surfaces of filled volumes included."""
        return float(self.weights.sum())

    @cached_property
    def element_areas(self) -> np.ndarray:
        """(m,) [m^2]."""
        return self.weights.sum(axis=1)

    def hold_dofs(self, dofs) -> None:
        """Fix further dofs (indices or a bool mask) at 0 in every linear solve, e.g. an antisymmetry line; before a
        LinearFilm is built on the space."""
        self.held[dofs] = True

    # ---- coefficients ----
    def at_quadrature(self, coef) -> np.ndarray:
        """A coefficient (module header) broadcast to (m, q); ValueError for another shape or a non-finite value."""
        values = np.asarray(coef)
        shape = (self.n_elements, self.n_points)
        if values.shape == (self.n_elements,):
            values = values[:, None]
        elif values.ndim != 0 and values.shape != shape:
            raise ValueError(f'superfluid film ({self.kind}): a coefficient of shape {values.shape}; expected a number, '
                             f'({shape[0]},) per film element or {shape} per quadrature point')
        if not np.isfinite(values).all():
            raise ValueError(f'superfluid film ({self.kind}): a coefficient is not finite')
        return np.broadcast_to(values, shape)

    def from_mesh_elements(self, values, side='solid') -> np.ndarray:
        """(m, ...) entries of per-mesh-element values beside each film element: of the solid that carries the film
        ('solid') or of the vacuum side ('outer')."""
        if side not in ('solid', 'outer'):
            raise ValueError(f"from_mesh_elements: side must be 'solid' or 'outer', got {side!r}")
        elements = self.parent_elements if side == 'solid' else self.outer_elements
        if side == 'outer' and (elements < 0).any():
            raise ValueError(f'superfluid film ({self.kind}): the film has no mesh element on its vacuum side')
        return np.asarray(values)[elements]

    def _vector(self, vector) -> np.ndarray:
        """A vector (c,) or (m, q, c) as (m, q, c)."""
        values = np.asarray(vector)
        shape = self._dual.shape[:2] + self._dual.shape[3:]
        if values.shape not in (shape, shape[2:]):
            raise ValueError(f'superfluid film ({self.kind}): a vector of shape {values.shape}; expected {shape[2:]} or '
                             f"{shape} with the components {', '.join(self.gradient_names)}")
        return np.broadcast_to(values, shape)

    # ---- matrices ----
    def _matrix(self, blocks):
        """CSR of the flat element blocks (m, n^2) on the shared pattern."""
        count = self._basis.shape[1]
        blocks = blocks.reshape(-1, count, count)
        data = np.zeros(self.pattern.nnz, dtype=np.complex128 if np.iscomplexobj(blocks) else np.float64)
        self.pattern.add(data, 0, blocks)
        return self.from_data(data)

    def from_data(self, data):
        """CSR (n_dofs, n_dofs) of values (nnz,) on the shared pattern: never sort or prune it in place."""
        matrix = self.pattern.full(data)
        matrix.has_canonical_format = True
        return matrix

    def mass_blocks(self, coef=1.0) -> np.ndarray:
        """(m, n^2) element blocks of mass(coef), row-major: test function, trial function."""
        return (self.weights * self.at_quadrature(coef)) @ self._mass_table

    def stiffness_blocks(self, coef=1.0) -> np.ndarray:
        """(m, n^2) element blocks of stiffness(coef)."""
        weights = self.weights * self.at_quadrature(coef)
        blocks = sum((weights * metric) @ table for metric, table in zip(self._metric, self._stiffness_tables))
        if self._wavenumber is not None:
            blocks = blocks + (weights * self._wavenumber ** 2) @ self._mass_table
        return blocks

    def advection_blocks(self, vector) -> np.ndarray:
        """(m, n^2) element blocks of advection(vector)."""
        weighted = self.weights[..., None] * self._vector(vector)                                   # (m, q, c)
        blocks = 0.0
        for a in range(self._derivatives.shape[2]):
            along = np.einsum('mqc,mqc->mq', weighted, self._dual[:, :, a])
            blocks = blocks + along @ self._advection_tables[a]
        if self._wavenumber is not None and np.any(weighted[..., 1]):
            blocks = blocks + (-1j * self._wavenumber * weighted[..., 1]) @ self._mass_table
        return blocks

    @cached_property
    def _advection_tables(self) -> tuple:
        """(q, n^2) tables N_i dN_j / dxi_a per reference axis a."""
        return tuple((self._basis[:, :, None] * self._derivatives[:, None, :, a]).reshape(len(self._basis), -1)
                     for a in range(self._derivatives.shape[2]))

    def mass(self, coef=1.0):
        """CSR of int coef u v* dA."""
        return self._matrix(self.mass_blocks(coef))

    def stiffness(self, coef=1.0):
        """CSR of int coef grad u . grad v* dA (surface gradient; + coef (m / r)^2 u v* at azimuthal order m)."""
        return self._matrix(self.stiffness_blocks(coef))

    def advection(self, vector):
        """CSR of int (vector . grad u) v* dA, row = the test function v (vector: components gradient_names); its
        conjugate transpose is int u (vector . grad v*) dA. Complex for an outline of order m != 0 when the vector has a
        phi component."""
        return self._matrix(self.advection_blocks(vector))

    def combine(self, *terms):
        """CSR sum of (number, matrix) pairs of this space's matrices, on the shared pattern."""
        for _, matrix in terms:
            if matrix.nnz != self.pattern.nnz:
                raise ValueError('superfluid film: combine takes matrices assembled by this space')
        return self.from_data(sum(number * matrix.data for number, matrix in terms))

    # ---- vectors ----
    def _scatter(self, local) -> np.ndarray:
        result = np.zeros(self.n_dofs, dtype=np.complex128 if np.iscomplexobj(local) else np.float64)
        scatter_add(result, self.element_dofs, local)
        return result

    def load(self, density) -> np.ndarray:
        """(n_dofs,) int density v* dA."""
        return self._scatter((self.weights * self.at_quadrature(density)) @ self._basis)

    def gradient_load(self, vector) -> np.ndarray:
        """(n_dofs,) int vector . grad v* dA: the weak form of -div vector with no flux across the film's edge."""
        weighted = self.weights[..., None] * self._vector(vector)
        local = 0.0
        for a in range(self._derivatives.shape[2]):
            local = local + np.einsum('mqc,mqc->mq', weighted, self._dual[:, :, a]) @ self._derivatives[:, :, a]
        if self._wavenumber is not None and np.any(weighted[..., 1]):
            local = local + (1j * self._wavenumber * weighted[..., 1]) @ self._basis
        return self._scatter(local)

    def interpolate(self, function) -> np.ndarray:
        """(n_dofs,) function(points (n_dofs, d)) at the dof points."""
        values = np.asarray(function(self.dof_points))
        if values.shape != (self.n_dofs,):
            raise ValueError(f'superfluid film: interpolate needs {self.n_dofs} values, got shape {values.shape}')
        return values

    def nodal_average(self, density, elements=None) -> np.ndarray:
        """(n_dofs,) averages of quadrature values around each dof, weights N_i^2 dA: between the smallest and the
        largest value nearby (no overshoot, unlike an L2 projection). elements: bool (m,), only these count (nan at a
        dof without one)."""
        squares, weights = self._basis ** 2, self.weights
        if elements is not None and not np.all(elements):
            weights = weights * np.asarray(elements)[:, None]
        with np.errstate(invalid='ignore'):
            return self._scatter((weights * self.at_quadrature(density)) @ squares) / self._scatter(weights @ squares)

    # ---- reads ----
    def _local(self, field) -> np.ndarray:
        field = np.asarray(field)
        if field.shape != (self.n_dofs,):
            raise ValueError(f'superfluid film: a film field has {self.n_dofs} dofs, got shape {field.shape}')
        return field[self.element_dofs]

    def values_at_quadrature(self, field) -> np.ndarray:
        """(m, q) values of a film field (n_dofs,)."""
        return self._local(field) @ self._basis.T

    def gradients_at_quadrature(self, field) -> np.ndarray:
        """(m, q, c) surface gradient of a film field, components gradient_names (complex phi part at order m)."""
        local = self._local(field)
        result = sum((local @ self._derivatives[:, :, a].T)[..., None] * self._dual[:, :, a]
                     for a in range(self._derivatives.shape[2]))
        if self._wavenumber is not None and self.azimuthal_order:
            result = result.astype(np.complex128)
            result[..., 1] += -1j * self._wavenumber * (local @ self._basis.T)
        return result

    def element_average(self, density) -> np.ndarray:
        """(m,) area averages of a coefficient."""
        return (self.weights * self.at_quadrature(density)).sum(axis=1) / self.element_areas

    def element_means(self, field) -> np.ndarray:
        """(m,) area means of a film field."""
        return self.element_average(self.values_at_quadrature(field))

    def integral(self, density):
        """int density dA of a coefficient (at order m: of one that does not depend on phi, e.g. |u|^2)."""
        return (self.weights * self.at_quadrature(density)).sum()[()]

    # ---- points given by mesh entity and reference coordinate ----
    def _basis_at(self, reference) -> np.ndarray:
        """(..., n) basis values at reference coordinates of this family (reference_points' last axes)."""
        raise NotImplementedError

    def positions(self, entities) -> np.ndarray:
        """(k,) film element of each mesh entity (element_entities); ValueError for one without film."""
        entities = np.asarray(entities, dtype=np.int64).reshape(-1)
        order = np.argsort(self.element_entities, kind='stable')
        found = order[np.minimum(np.searchsorted(self.element_entities, entities, sorter=order), len(order) - 1)]
        missing = int((self.element_entities[found] != entities).sum())
        if missing:
            raise ValueError(f'superfluid film ({self.kind}): {missing} of the given mesh entities carry no film')
        return found

    def sampling_matrix(self, entities, reference):
        """CSR (k p, n_dofs) S with S u = the field at p points on each of k mesh entities (order: entity, point).
        reference: shaped as reference_points for points shared by all entities (planar (p, 2) triangle coordinates;
        line / outline (p,) in [0, 1] from the lower to the higher mesh node; surface (p, 3) barycentrics of the
        ascending face nodes), or with a leading axis k for points per entity. S^T (weights x density) is the exact dual
        of the read: the load of a force known at these points."""
        import scipy.sparse
        dofs = self.element_dofs[self.positions(entities)]                                      # (k, n)
        reference = np.asarray(reference, dtype=np.float64)
        shared = self.reference_points.ndim
        if reference.ndim not in (shared, shared + 1) or (reference.ndim > shared and len(reference) != len(dofs)):
            raise ValueError(f'superfluid film ({self.kind}): reference points of shape {reference.shape} for '
                             f'{len(dofs)} entities')
        basis = self._basis_at(reference)
        if reference.ndim == shared:
            basis = np.broadcast_to(basis, (len(dofs),) + basis.shape)                          # (k, p, n)
        columns = np.broadcast_to(dofs[:, None, :], basis.shape)
        rows = basis.shape[0] * basis.shape[1]
        matrix = scipy.sparse.csr_matrix((np.array(basis).ravel(), np.array(columns).ravel(),
                                          np.arange(rows + 1, dtype=np.int64) * basis.shape[2]),
                                         shape=(rows, self.n_dofs))
        matrix.sort_indices()
        return matrix

    def evaluate(self, field, entities, reference) -> np.ndarray:
        """(k, p) values of a film field at points of mesh entities (sampling_matrix; build that once for many reads)."""
        field = np.asarray(field)
        count = np.asarray(entities).size
        return (self.sampling_matrix(entities, reference) @ field).reshape(count, -1)

    # ---- connected parts ----
    @cached_property
    def film_dofs(self) -> np.ndarray:
        """(n_dofs,) bool: dofs of film elements, the rims of free surfaces included (all without filled volumes)."""
        found = np.zeros(self.n_dofs, dtype=bool)
        found[self.element_dofs[~self.free_surface]] = True
        return found

    @cached_property
    def _pieces(self) -> tuple:
        """(number, (n_dofs,) labels) of the parts that share no dof."""
        from scipy.sparse.csgraph import connected_components
        return connected_components(self.from_data(np.ones(self.pattern.nnz)), directed=False)

    @cached_property
    def _components(self) -> tuple:
        if not len(self.links):
            return self._pieces
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        count, labels = self._pieces
        first, second = labels[self.links].T
        joined = connected_components(scipy.sparse.csr_matrix((np.ones(len(first)), (first, second)),
                                                              shape=(count, count)), directed=False)
        return joined[0], joined[1][labels]

    @property
    def n_components(self) -> int:
        """Film parts that share no dof and no filled volume."""
        return int(self._components[0])

    @property
    def component_of_dof(self) -> np.ndarray:
        """(n_dofs,) int part of each dof."""
        return self._components[1]

    @property
    def component_of_element(self) -> np.ndarray:
        """(m,) int part of each film element."""
        return self.component_of_dof[self.element_dofs[:, 0]]

    def component_sums(self, values) -> np.ndarray:
        """(n_components,) sums of dof values (n_dofs,) over each part (of a load: its integral over the part)."""
        values = np.asarray(values)
        labels, count = self.component_of_dof, self.n_components
        if np.iscomplexobj(values):
            return (np.bincount(labels, values.real, minlength=count)
                    + 1j * np.bincount(labels, values.imag, minlength=count))
        return np.bincount(labels, values, minlength=count)


# ---- numbering and selection shared by the families ----
def compressed_dofs(local_ids) -> tuple:
    """(element_dofs (m, n), entity of every dof ascending) of mesh entity ids per element."""
    entities, inverse = np.unique(local_ids, return_inverse=True)
    return np.asarray(inverse).reshape(local_ids.shape).astype(np.int64), entities.astype(np.int64)


def exposed_facets(pairs, solid_elements, covered_elements=None) -> np.ndarray:
    """Int64 mesh edges (pairs = TriangleMesh.edge_elements) or faces (TetrahedronMesh.face_elements) between the solid
    (bool per element: the objects that carry the film) and an element that is neither solid nor covered (bool per
    element: other solids the film does not wet). Facets on the outer boundary of the mesh (window sides, the axis,
    mirror planes) have no vacuum beside them and are left out."""
    solid = np.asarray(solid_elements, dtype=bool)
    pairs = np.asarray(pairs)
    chosen = one_sided(pairs, solid) & (pairs[:, 1] >= 0)
    if covered_elements is not None:
        first, second = side_members(pairs, np.asarray(covered_elements, dtype=bool) & ~solid)
        chosen &= ~(first | second)
    return np.flatnonzero(chosen).astype(np.int64)


def facet_sides(pairs, facets, solid_elements) -> tuple:
    """(solid element (k,), outer element (k,)) int64 of facets with the solid on exactly one side; ValueError else."""
    solid = np.asarray(solid_elements, dtype=bool)
    chosen = np.asarray(pairs)[facets].astype(np.int64)
    first, second = side_members(chosen, solid)
    wrong = int((first == second).sum())
    if wrong:
        raise ValueError(f'superfluid film: {wrong} of the selected facets have the solid on both sides or on neither')
    return np.where(first, chosen[:, 0], chosen[:, 1]), np.where(first, chosen[:, 1], chosen[:, 0])


def filled_facets(pairs, facets, solid_elements, filled_elements) -> tuple:
    """facet_sides of film facets on the solid or on filled volumes (bool per mesh element, None: none), plus (k,) bool:
    free surfaces (the filled element carries the facet)."""
    if filled_elements is None:
        solid, outer = facet_sides(pairs, facets, solid_elements)
        return solid, outer, None
    filled, solid = np.asarray(filled_elements, dtype=bool), np.asarray(solid_elements, dtype=bool)
    if filled.shape != solid.shape or (filled & solid).any():
        raise ValueError('superfluid film: a mesh element is both solid and filled with helium, or the masks differ in '
                         'length')
    inner, outer = facet_sides(pairs, facets, solid | filled)
    return inner, outer, filled[inner]


def volume_links(element_nodes, filled_elements, dof_entities, n_points) -> np.ndarray:
    """(k, 2) int64 dof pairs that join the film parts one connected filled volume touches. element_nodes (n, 3 | 4):
    TriangleMesh.triangles / TetrahedronMesh.tets; filled_elements bool per mesh element (None: no links). Elements that
    share a node are connected and a film dof on a node of the volume touches it, as the Lagrange potential of the
    volume (volume.BulkPotential) sees it."""
    if filled_elements is None or not np.any(filled_elements):
        return None
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    cells = np.asarray(element_nodes)[np.asarray(filled_elements, dtype=bool)]
    nodes, local = np.unique(cells, return_inverse=True)
    count = len(cells)
    graph = scipy.sparse.csr_matrix((np.ones(cells.size), (np.repeat(np.arange(count), cells.shape[1]),
                                                           count + local.reshape(-1))), shape=(count + len(nodes),) * 2)
    volume_of_node = connected_components(graph, directed=False)[1][count:]
    dofs = np.flatnonzero(np.isin(dof_entities, nodes) & (dof_entities < n_points))
    volumes = volume_of_node[np.searchsorted(nodes, dof_entities[dofs])]
    order = np.argsort(volumes, kind='stable')
    dofs, volumes = dofs[order], volumes[order]
    same = volumes[1:] == volumes[:-1]
    return np.stack([dofs[:-1][same], dofs[1:][same]], axis=1).astype(np.int64)


def checked_order(order) -> int:
    if order not in ORDERS:
        raise ValueError(f'superfluid film: the element order must be 1 (linear) or 2 (quadratic), got {order!r}')
    return int(order)


# ---- planar film ----
class PlanarFilmSpace(FilmSpace):
    """Film on elements of a TriangleMesh (the plane of the drawing); dofs = the mesh's own Lagrange DofMap (fem_field
    reads); reference points (p, 2) on the reference triangle of fem.elements; normals +z."""

    kind = 'planar'
    gradient_names = ('x', 'y')

    def __init__(self, dofs, **data):
        super().__init__(order=dofs.order, element_dofs=dofs.element_dofs, dof_entities=dofs.global_ids,
                         element_entities=dofs.elements, parent_elements=dofs.elements, **data)
        self.dofs = dofs
        self.mesh = dofs.mesh

    def _basis_at(self, reference) -> np.ndarray:
        from ...fem.elements import lagrange_values
        return lagrange_values(self.order, reference)


def planar_film_space(mesh, elements=None, order=2, degree=None) -> PlanarFilmSpace:
    """PlanarFilmSpace on mesh elements (None: all, int indices or a bool mask; holes and several parts allowed);
    degree None: the triangle rule 4, 6 with curved film elements."""
    from ...fem.dofs import lagrange_dofs
    from ...fem.elements import curved_elements, element_geometry, lagrange_basis
    from ...fem.quadrature import triangle_rule
    dofs = lagrange_dofs(mesh, checked_order(order), elements)
    if not len(dofs.elements):
        raise ValueError('superfluid film: no element of the triangle mesh carries the film')
    if degree is None:
        curved = dofs.geometry_order == 2 and bool(curved_elements(mesh, dofs.elements).any())
        degree = CURVED_RULE_DEGREE if curved else STRAIGHT_RULE_DEGREE
    rule = triangle_rule(degree)
    geometry = element_geometry(mesh, dofs.elements, rule.points, dofs.geometry_order)
    basis, derivatives = lagrange_basis(order, rule.points)
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), geometry.determinant.shape + (3,))
    return PlanarFilmSpace(dofs, dof_points=dofs.dof_points(), basis=basis, derivatives=derivatives,
                           weights=geometry.determinant * rule.weights, dual_vectors=geometry.inverse,
                           points=geometry.points, normals=normals, reference_points=rule.points)


class LiftedPlane:
    """A planar film space with vectors, normals and slopes in three components, as the formulas for faces in 3D take
    them (a wall that also moves across the plane); points are counted from the middle of the film."""
    kind = 'surface'

    def __init__(self, space):
        self._space = space
        middle = [space.integral(space.points[..., axis]) / space.area for axis in (0, 1)]
        self.points = lifted(space.points - middle)

    def __getattr__(self, name):
        return getattr(self._space, name)

    def gradients_at_quadrature(self, field) -> np.ndarray:
        return lifted(self._space.gradients_at_quadrature(field))

    def gradient_load(self, vector) -> np.ndarray:
        return self._space.gradient_load(vector[..., :2])


def lifted(vector) -> np.ndarray:
    """(.., 3) of vectors (.., 2) in the plane."""
    return np.concatenate([vector, np.zeros_like(vector[..., :1])], axis=-1)


def on_wall(space, *vectors) -> tuple:
    """(space, *vectors (m, q, c) on it) for the terms of a moving wall: a plane as a LiftedPlane."""
    return (LiftedPlane(space), *map(lifted, vectors)) if space.kind == 'planar' else (space, *vectors)
