"""Free charge of the electric physics on element meshes, rho = div D, as a volume density per element and a charge per
area on surfaces: SpaceChargeMap (the fixed sums of one dof map) and SpaceChargeHost, the shared part of
FEMPotentialPhysics[3D] (electrostatics, electric_currents) and PotentialTransientFEMPhysics. Features and texts:
definition_space_charge.py. Host numpy, scipy inside functions; imports no model layer and no solver.

Which charge: every charge that is not a polarisation written into D. D = eps0 eps E + P with P the pyroelectric (p dT),
the ferroelectric and the dielectric poles' polarisation, so rho holds the carriers piled up by conduction, trapped
and injected charge, applied rho_free and the ions of an electrolyte, and not the bound charge -div P. P counts from the
reference temperature / the start of the run: the charge that had compensated the polarisation by then is not shown."""
# Conventions:
# - Weak residual: with the linear hats lambda_i of the mesh corners Q_i = -int D . grad lambda_i [C], summed per
#   element from its mean D (grad lambda_i is constant on a straight element; curved ones: its integral, plus the part
#   of eps E that varies in the element against the varying gradient). sum_i Q_i = 0 exactly: electrodes carry minus
#   the charge of everything else. P2 solutions: lambda_i = N_i + 1/2 sum of the mid-edge N, so lambda_i is a test
#   function of the solve and Q_i holds its equation.
# - The sums are kept per (part, corner), part = a material's elements (or a held electrode body): a corner on an
#   interface has one value per side. Corners off every surface: rho_i = Q_i / int lambda_i. On a surface (facets
#   between parts, outer boundary, electrodes, films, shells, boundary currents) Q_i holds volume and surface charge:
#   rho there continues the density of the corners inside the same part (linear), and the rest is surface charge. A
#   part that is one element thick has no corner inside: all its charge counts as surface charge.
# - A surface corner's charge is split over its facets by the jump of the mean D . n they see, the remainder in
#   proportion to it (by area where all are 0): a wall without charge that meets an electrode gets none.
# - An outer facet counts D outside as 0: on a grounded / driven face the electrode charge, on an open boundary
#   (infinite elements, BEM) the flux to the outside, i.e. minus the charge out there. Faces on a mirror plane are no
#   surface, nor are periodic ones (their corners are joined; antiperiodic faces stay surfaces).
# - Sums are drawn ones (per depth / radian); the host scales them to the device with every mirror image.
from dataclasses import dataclass

import numpy as np

from ...fem.elements3d import LOCAL_EDGES, barycentric_3d
from ...fem.elements import barycentric
from ...fem.surface_stiffness import facet_sides

VOLUME_FIELD, SURFACE_FIELD = 'space_charge', 'surface_charge'
SPACE_CHARGE_FIELDS = (VOLUME_FIELD, SURFACE_FIELD)
SPACE_CHARGE_FEATURE, SURFACE_CHARGE_FEATURE = 'space_charge', 'surface_charge_profile'
_CHUNK = 20_000   # curved elements per block
_LOCAL_EDGES_2D = ((1, 2), (2, 0), (0, 1))   # local edge k opposite corner k
VOLUME_KIND, INTERFACE_KIND, FACE_KIND, ELECTRODE_KIND, OPEN_KIND = (
    'volume', 'interface', 'outer face', 'electrode', 'open boundary')


@dataclass(frozen=True, eq=False)
class SpaceChargeParts:
    """What the host tells SpaceChargeMap. dofs: its P1 / P2 map (curved elements integrate isoparametrically);
    elements: bool per mesh element, those with a D; parts: int per element with `names` {part: text}; surfaces:
    ((kind, name, mesh facets), ...), the first that holds a facet names it (an interior facet counts as a surface
    because it is listed); cuts: more mesh facets that count as surfaces, named by what they separate; outer: {text:
    mesh facets} names of outer facets; joined: mesh facets that are no surface (mirror planes, periodic faces); ties:
    (destination, source) mesh nodes that are one corner."""
    dofs: object
    elements: np.ndarray
    parts: np.ndarray
    names: dict
    surfaces: tuple = ()
    cuts: tuple = ()
    outer: dict | None = None
    joined: np.ndarray | None = None
    ties: tuple = ()
    axisymmetric: bool = False


@dataclass(frozen=True, eq=False)
class Displacement:
    """D of one state: its element means (n_elements, d) float64 [C/m^2], and for curved elements the potential on the
    dofs of SpaceChargeParts.dofs with the tensor of D = -tensor . grad V + P ((n_elements, d, d), or its diagonal
    (n_elements, d))."""
    means: np.ndarray
    potential: np.ndarray
    tensor: np.ndarray


@dataclass(frozen=True, eq=False)
class SpaceCharge:
    """Free charge of one state, drawn sums (module header): density (n_elements,) [C/m^3]; facet_charge (k,) [C] on
    map.facets, its density facet_charge / map.facet_area."""
    map: object
    density: np.ndarray
    facet_charge: np.ndarray

    @property
    def facet_density(self) -> np.ndarray:
        return self.facet_charge / self.map.facet_area

    def volume_charge(self, mask=None) -> float:
        """Sum over the elements in `mask` (bool per mesh element; None: all)."""
        charge = self.density[self.map.elements] * self.map.measure
        return float(charge.sum() if mask is None else charge[mask[self.map.elements]].sum())

    def surface_field(self) -> np.ndarray:
        """(n_elements,) [C/m^2]: the area mean of the surface charge on the surfaces of each element, 0 elsewhere (both
        elements beside an interface show it)."""
        sides, count = self.map.facet_elements, self.density.size
        area, charge = np.zeros(count), np.zeros(count)
        for side in (0, 1):
            held = sides[:, side] >= 0
            area += np.bincount(sides[held, side], self.map.facet_area[held], minlength=count)
            charge += np.bincount(sides[held, side], self.facet_charge[held], minlength=count)
        return np.divide(charge, area, out=np.zeros(count), where=area > 0.0)


class SpaceChargeMap:
    """The sums of module header for one geometry: evaluate(D) costs a few gathers per element, no solve."""

    def __init__(self, parts: SpaceChargeParts):
        mesh = self.mesh = parts.dofs.mesh
        d = self.dimensions = mesh.points.shape[1]
        corners = mesh.tets if d == 3 else mesh.triangles
        self.elements = np.flatnonzero(parts.elements)
        if not self.elements.size:
            raise ValueError('space charge: no element carries a displacement')
        self.names = parts.names
        self.part = np.asarray(parts.parts, dtype=np.int64)
        self.measure, self._hats, self._gradients = _corner_integrals(parts.dofs, self.elements, parts.axisymmetric)
        self._curved = _curved_kernels(parts.dofs, self.elements, self._gradients, parts.axisymmetric)
        nodes = _joined_nodes(mesh.n_points, parts.ties)
        element_nodes = nodes[corners[self.elements].astype(np.int64)]
        # (part, corner) numbering
        part = self.part[self.elements]
        key = (part - part.min())[:, None] * mesh.n_points + element_nodes
        unique, rows = np.unique(key, return_inverse=True)
        self._rows = rows.reshape(key.shape)
        self._row_node = unique % mesh.n_points
        self._row_volume = np.bincount(self._rows.ravel(), self._hats.ravel(), minlength=unique.size)
        self._find_facets(parts, nodes)
        on_surface = np.zeros(mesh.n_points, dtype=bool)
        on_surface[self._facet_nodes] = True
        surface = on_surface[self._row_node]
        self._inner, self._outer = np.flatnonzero(~surface), np.flatnonzero(surface)
        self._continue = self._continuation(surface, mesh.points[corners[self.elements]])

    # --- surfaces -------------------------------------------------------------
    def _find_facets(self, parts, nodes) -> None:
        mesh, d = self.mesh, self.dimensions
        everything = np.arange(len(mesh.faces if d == 3 else mesh.edges), dtype=np.int64)
        sides = facet_sides(mesh, everything)
        held = (sides >= 0) & parts.elements[np.maximum(sides, 0)]
        label = np.where(held, self.part[np.maximum(sides, 0)], -1)
        one, both = held.any(axis=1) & ~held.all(axis=1), held.all(axis=1)
        named = np.zeros(everything.size, dtype=bool)
        for facets in (*(facets for _, _, facets in parts.surfaces), *parts.cuts):
            named[facets] = True
        chosen = one | (both & (label[:, 0] != label[:, 1])) | (both & named)
        if parts.joined is not None:
            chosen[parts.joined[~named[parts.joined]]] = False
        facets = everything[chosen]
        weights, normals = _facet_weights(mesh, facets, parts.axisymmetric)
        kept = weights.sum(axis=1) > 0.0   # none on the axis r = 0
        facets, self._facet_weights, normals = facets[kept], weights[kept], normals[kept]
        self.facets = facets
        self.facet_area = self._facet_weights.sum(axis=1)
        self.facet_elements = np.where(held[facets], sides[facets], -1)
        raw = (mesh.faces if d == 3 else mesh.edges)[facets].astype(np.int64)
        self._facet_nodes = nodes[raw]
        # sign of the normal out of each side: from the element's centroid to the facet
        centroids, middle = mesh.centroids(), mesh.points[raw].mean(axis=1)
        self._facet_signs = np.zeros(self.facet_elements.shape)
        for side in (0, 1):
            on = self.facet_elements[:, side] >= 0
            away = middle[on] - centroids[self.facet_elements[on, side]]
            self._facet_signs[on, side] = np.where(np.einsum('kc,kc->k', away, normals[on]) >= 0.0, 1.0, -1.0)
        self._facet_normals = normals
        self._name_facets(parts, label[facets])

    def _name_facets(self, parts, label) -> None:
        """groups [(kind, name)] and group (k,) of the surface facets."""
        groups, index = [], np.full(self.facets.size, -1, dtype=np.int64)

        def assign(kind, name, member):
            member = member & (index < 0)
            if member.any():
                index[member] = len(groups)
                groups.append((kind, name))

        for kind, name, facets in parts.surfaces:
            assign(kind, name, np.isin(self.facets, facets))
        low, high = label.min(axis=1), label.max(axis=1)
        for text, facets in (parts.outer or {}).items():
            on = np.isin(self.facets, facets) & (low < 0)
            for part in np.unique(high[on]):
                assign(FACE_KIND, f'{text}, {self.names[int(part)]}', on & (high == part))
        for first, second in np.unique(np.stack([low, high], axis=1), axis=0):
            on = (low == first) & (high == second)
            if first < 0:
                assign(FACE_KIND, f'edge of the solved region, {self.names[int(second)]}', on)
            else:
                assign(INTERFACE_KIND, f'{self.names[int(first)]} | {self.names[int(second)]}', on)
        self.groups, self.group = groups, index

    # --- density on surface corners -------------------------------------------
    def _continuation(self, surface, points):
        """CSR (surface rows, inner rows): the density of a part's surface corner from its inner corners, the mean over
        the neighbours j of rho_j + grad rho_j . (x - x_j) with grad rho_j the volume mean over the elements of inner
        corners only (0 without one); corners without an inner neighbour take the mean of their neighbours that have
        a value, layer by layer; 0 in a part without inner corners."""
        from scipy import sparse
        rows, n_rows, n_local = self._rows, surface.size, self._rows.shape[1]
        position = np.full(n_rows, -1, dtype=np.int64)
        position[self._inner] = np.arange(self._inner.size)
        shape = (n_rows, self._inner.size)
        values = sparse.csr_matrix((np.ones(self._inner.size), (self._inner, np.arange(self._inner.size))), shape=shape)
        pairs = [(a, b) for a in range(n_local) for b in range(n_local) if a != b]
        to = np.concatenate([rows[:, a] for a, _ in pairs])
        source = np.concatenate([rows[:, b] for _, b in pairs])
        offset = np.concatenate([points[:, a] - points[:, b] for a, b in pairs])   # periodic ties: the element's own
        step = surface[to] & ~surface[source]
        known = ~surface
        if step.any():
            links = _mean_links(to[step], source[step], np.ones(int(step.sum())), n_rows)
            inside = ~surface[rows].any(axis=1)
            if inside.any():
                volume, local = self.measure[inside], rows[inside]
                total = np.bincount(local.ravel(), np.repeat(volume, n_local), minlength=n_rows)
                safe = np.where(total > 0.0, total, 1.0)
                for axis in range(self.dimensions):
                    entries = self._gradients[inside][:, :, axis]   # int grad lambda_b: V x the gradient's factors
                    gradient = sparse.csr_matrix(
                        ((entries[:, None, :] / safe[local][:, :, None]).ravel(),
                         (np.repeat(local, n_local, axis=1).ravel(), np.tile(local, (1, n_local)).ravel())),
                        shape=(n_rows, n_rows))
                    moved = _mean_links(to[step], source[step], offset[step][:, axis], n_rows)
                    links = links + moved @ gradient
            values = values + links @ values
            known[to[step]] = True
        while True:   # a corner all whose neighbours lie on surfaces
            step = ~known[to] & known[source]
            if not step.any():
                break
            values = values + _mean_links(to[step], source[step], np.ones(int(step.sum())), n_rows) @ values
            known[to[step]] = True
        return values[self._outer].tocsr()

    # --- one state ------------------------------------------------------------
    def evaluate(self, state: Displacement) -> SpaceCharge:
        displacement = state.means
        local = -np.einsum('mac,mc->ma', self._gradients, displacement[self.elements])
        for rows, local_dofs, kernels in self._curved:
            tensor = state.tensor[self.elements[rows]]
            product = 'kancd,kcd,kn->ka' if tensor.ndim == 3 else 'kancc,kc,kn->ka'
            local[rows] += np.einsum(product, kernels, tensor, state.potential[local_dofs], optimize=True)
        charge = np.bincount(self._rows.ravel(), local.ravel(), minlength=self._row_node.size)
        density = np.zeros(charge.size)
        density[self._inner] = charge[self._inner] / self._row_volume[self._inner]
        density[self._outer] = self._continue @ density[self._inner]
        rest = charge - density * self._row_volume
        corner = np.bincount(self._row_node[self._outer], rest[self._outer], minlength=self.mesh.n_points)
        estimate = np.zeros(self.facets.size)
        for side in (0, 1):
            on = self.facet_elements[:, side] >= 0
            flux = np.einsum('kc,kc->k', displacement[self.facet_elements[on, side]], self._facet_normals[on])
            estimate[on] -= self._facet_signs[on, side] * flux
        shares = estimate[:, None] * self._facet_weights
        nodes, count = self._facet_nodes.ravel(), self.mesh.n_points
        missing = corner - np.bincount(nodes, shares.ravel(), minlength=count)
        size = np.bincount(nodes, np.abs(shares).ravel(), minlength=count)
        weight = np.bincount(nodes, self._facet_weights.ravel(), minlength=count)
        plain = size[self._facet_nodes] == 0.0
        part = np.where(plain, self._facet_weights / weight[self._facet_nodes],
                        np.abs(shares) / np.where(plain, 1.0, size[self._facet_nodes]))
        result = np.zeros(self.mesh.n_elements)
        result[self.elements] = np.einsum('ma,ma->m', density[self._rows], self._hats) / self.measure
        return SpaceCharge(self, result, (shares + missing[self._facet_nodes] * part).sum(axis=1))


def facet_pairs(mesh) -> np.ndarray:
    """(n_facets, 2) elements beside every mesh facet (-1: none)."""
    return mesh.face_elements if mesh.points.shape[1] == 3 else mesh.edge_elements


def _mean_links(to, source, values, count):
    """CSR (count, count) whose row i holds values_ij / the number of distinct links (i, j); a repeated link (one per
    element that holds the edge) counts once."""
    from scipy import sparse
    _, first = np.unique(to * count + source, return_index=True)
    to, source, values = to[first], source[first], values[first]
    links = np.bincount(to, minlength=count)
    return sparse.csr_matrix((values / links[to], (to, source)), shape=(count, count))


def _joined_nodes(count, ties) -> np.ndarray:
    """Representative node of each of `count` mesh nodes after tying the (destination, source) pairs of `ties`."""
    if not ties:
        return np.arange(count, dtype=np.int64)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    first, second = (np.concatenate([np.asarray(pair[k], dtype=np.int64) for pair in ties]) for k in (0, 1))
    _, label = connected_components(coo_matrix((np.ones(first.size), (first, second)), shape=(count, count)), False)
    return np.unique(label, return_index=True)[1][label].astype(np.int64)


def basis_integrals(dofs, elements, axisymmetric) -> tuple:
    """(measure (m,), int N_n (m, n), int grad N_n (m, n, d), hats (d + 1, n): lambda_a = sum hats_an N_n the corner
    hats) of the map's basis, x r when axisymmetric."""
    d = dofs.mesh.points.shape[1]
    if d == 3:
        from ...fem.assembly3d import element_basis_integrals_3d
        measure, values, gradients = element_basis_integrals_3d(dofs, elements)
    else:
        from ...fem.assembly import element_basis_integrals, element_gradient_integrals
        degree, rows = 2 * dofs.order + int(axisymmetric), dofs.element_position[elements]
        measure, values = (array[rows] for array in element_basis_integrals(dofs, degree, axisymmetric))
        gradients = element_gradient_integrals(dofs, degree, axisymmetric)[rows]
    if dofs.order == 1:
        return measure, values, gradients, np.eye(d + 1)
    hats = np.zeros((d + 1, dofs.n_local))
    hats[:, :d + 1] = np.eye(d + 1)
    for index, edge in enumerate(LOCAL_EDGES if d == 3 else _LOCAL_EDGES_2D):
        hats[list(edge), d + 1 + index] = 0.5
    return measure, values, gradients, hats


def _corner_integrals(dofs, elements, axisymmetric) -> tuple:
    """(measure (m,), int lambda_a (m, d + 1), int grad lambda_a (m, d + 1, d)) of the corner hats, x r when
    axisymmetric."""
    measure, values, gradients, hats = basis_integrals(dofs, elements, axisymmetric)
    return measure, values @ hats.T, np.einsum('an,mnc->mac', hats, gradients)


def _curved_kernels(dofs, elements, hat_gradients, axisymmetric) -> list:
    """[(rows into elements (k,), dofs (k, n), int (d_c lambda_a - its mean) d_d N_n dV (k, d + 1, n, d, d))] of the
    curved elements of a quadratic map: what the element means of D leave out of int D . grad lambda_a."""
    if dofs.order == 1:
        return []
    from ...fem.assembly import CURVED_DEGREE
    from ...fem.assembly3d import _map_geometry, _volume_weights, curved_rule_degree
    from ...fem.elements import curved_elements, element_geometry, lagrange_basis, physical_gradients
    from ...fem.elements3d import lagrange_basis_3d, piola_vectors_3d
    from ...fem.quadrature import triangle_rule
    from ...fem.quadrature3d import tetrahedron_rule
    mesh, three_d = dofs.mesh, dofs.mesh.points.shape[1] == 3
    if three_d:
        if not dofs.isoparametric:
            return []
        curved, rule = mesh.curved_elements()[elements], tetrahedron_rule(curved_rule_degree(2))
    else:
        if dofs.geometry_order != 2:
            return []
        curved, rule = curved_elements(mesh, elements), triangle_rule(CURVED_DEGREE)
    corners = (barycentric_3d if three_d else barycentric)(rule.points)
    _, reference = (lagrange_basis_3d if three_d else lagrange_basis)(dofs.order, rule.points)
    parts, slopes = [], _hat_slopes(corners.shape[1] - 1)
    for start in range(0, int(curved.sum()), _CHUNK):
        rows = np.flatnonzero(curved)[start:start + _CHUNK]
        if three_d:
            geometry = _map_geometry(mesh, elements[rows], rule, True)
            weights = _volume_weights(geometry, rule)
            gradients = piola_vectors_3d(reference, geometry)
            hats = piola_vectors_3d(np.broadcast_to(slopes, (rule.weights.size, *slopes.shape)), geometry)
            local_dofs = dofs.element_dofs[elements[rows]]
        else:
            geometry = element_geometry(mesh, elements[rows], rule.points, dofs.geometry_order)
            weights = rule.weights[None, :] * geometry.determinant
            if axisymmetric:
                weights = weights * geometry.points[..., 0]
            gradients = physical_gradients(reference, geometry.inverse)
            hats = physical_gradients(np.broadcast_to(slopes, (rule.weights.size, *slopes.shape)), geometry.inverse)
            local_dofs = dofs.element_dofs[dofs.element_position[elements[rows]]]
        mean = np.einsum('kqac,kq->kac', hats, weights) / weights.sum(axis=1)[:, None, None]
        parts.append((rows, local_dofs, np.einsum('kqac,kqnd,kq->kancd', hats - mean[:, None], gradients, weights,
                                                  optimize=True)))
    return parts


def _hat_slopes(d) -> np.ndarray:
    """(d + 1, d) gradients of the corner hats on the reference element."""
    return np.vstack([-np.ones(d), np.eye(d)])


def _facet_weights(mesh, facets, axisymmetric) -> tuple:
    """(int lambda_a dS (k, d) over mesh facets, x r when axisymmetric; unit normals (k, d) of the flat facet)."""
    if mesh.points.shape[1] == 3:
        a, b, c = (mesh.points[mesh.faces[facets, k]] for k in range(3))
        cross = np.cross(b - a, c - a)
        size = np.linalg.norm(cross, axis=1)
        return np.repeat(size[:, None] / 6.0, 3, axis=1), cross / size[:, None]
    a, b = (mesh.points[mesh.edges[facets, k]] for k in range(2))
    middle = mesh.midside_points[facets]   # Simpson along the edge (curved: through its midside node)
    speeds = [np.linalg.norm(vector, axis=1)
              for vector in (4.0 * middle - 3.0 * a - b, b - a, a + 3.0 * b - 4.0 * middle)]
    if axisymmetric:
        speeds = [speed * point[:, 0] for speed, point in zip(speeds, (a, middle, b))]
    weights = np.stack([speeds[0] + 2.0 * speeds[1], 2.0 * speeds[1] + speeds[2]], axis=1) / 6.0
    along = b - a
    normals = np.stack([along[:, 1], -along[:, 0]], axis=1) / np.linalg.norm(along, axis=1)[:, None]
    return np.maximum(weights, 0.0), normals


class SpaceChargeHost:
    """space_charge() of a potential solver on an element mesh. The solver gives _space_charge_state() (the
    Displacement of the present state), _space_charge_parts(parts, names) (SpaceChargeParts;
    parts / names of set_material_parts) and _space_charge_scale() (drawn sum -> device, every mirror image), and calls
    _drop_space_charge() where it publishes a state."""

    _material_parts = None        # (int32 per element, {part: name}) of set_material_parts
    _space_charge = None          # SpaceCharge of the present state
    _space_charge_map = None      # (_space_charge_key() it was built for, SpaceChargeMap)
    space_charge_on = True        # electric_currents: only with the space_charge feature (it needs eps_dc)

    def set_material_parts(self, parts, names) -> None:
        """Number of the material of every element and the names, before the first read."""
        self._material_parts = (np.asarray(parts, dtype=np.int32), dict(names))
        self._space_charge = self._space_charge_map = None

    def _drop_space_charge(self) -> None:
        self._space_charge = None

    def space_charge(self) -> SpaceCharge:
        """The present state's free charge (kept until the next state). RuntimeError before the first state and without
        material numbers."""
        if self._space_charge is None:
            if self._material_parts is None:
                raise RuntimeError('space charge: the model has not handed the material numbers (set_material_parts)')
            displacement = self._space_charge_state()
            key = self._space_charge_key()   # the dof map (by identity: a moved mesh has a new one) and the solved set
            if self._space_charge_map is None or self._space_charge_map[0] != key:
                self._space_charge_map = None
                self._space_charge_map = (key, SpaceChargeMap(self._space_charge_parts(*self._material_parts)))
            self._space_charge = self._space_charge_map[1].evaluate(displacement)
        return self._space_charge

    def space_charge_units(self) -> tuple:
        """Units of (charge, volume, area) in space_charge_rows."""
        return ('C/m', 'm^2', 'm') if self._space_charge_per_depth() else ('C', 'm^3', 'm^2')

    def _joined_faces(self) -> tuple:
        """(mesh facets, node ties) of the mirror planes and the periodic faces (antiperiodic ones are left out)."""
        faces, ties, count = list(self.mirror_faces), [], self.domain.mesh.n_points
        ids = self._space_charge_dofs().entity_ids()
        for condition, destination, source in self._periodic:
            if condition.sign > 0.0:
                faces += condition.faces
                corner = ids[destination] < count
                ties.append((ids[destination[corner]], ids[source[corner]]))
        facets = [self._space_charge_face(face) for face in faces]
        return (np.unique(np.concatenate(facets)) if facets else None), tuple(ties)

    def _outer_names(self) -> dict:
        return {face: self._space_charge_face(face) for axis in 'xyz'[:self.domain.mesh.points.shape[1]]
                for face in (f'{axis}_lo', f'{axis}_hi')}

    def space_charge_field(self, name) -> np.ndarray:
        """Host float64 (n_elements,) of a SPACE_CHARGE_FIELDS name."""
        state = self.space_charge()
        return state.density if name == VOLUME_FIELD else state.surface_field()

    def space_charge_rows(self, mask=None) -> list:
        """[(part text, kind, charge [C], volume, density, area, density per area)] of the materials and the surfaces
        (None: does not apply), whole device with its mirror images; `mask` (bool per element): only the charge in
        these elements and on the surfaces beside them."""
        state, scale = self.space_charge(), self._space_charge_scale()
        charge_map = state.map
        rows, chosen = [], np.ones(state.density.size, dtype=bool) if mask is None else mask
        inside = chosen[charge_map.elements]
        part = charge_map.part[charge_map.elements]
        charge = state.density[charge_map.elements] * charge_map.measure
        for number in np.unique(part[inside]):
            on = inside & (part == number)
            total, volume = scale * float(charge[on].sum()), scale * float(charge_map.measure[on].sum())
            rows.append((charge_map.names[int(number)], VOLUME_KIND, total, volume, total / volume, None, None))
        sides = charge_map.facet_elements
        beside = ((sides >= 0) & chosen[np.maximum(sides, 0)]).any(axis=1)
        for index, (kind, name) in enumerate(charge_map.groups):
            on = beside & (charge_map.group == index)
            if on.any():
                total = scale * float(state.facet_charge[on].sum())
                area = scale * float(charge_map.facet_area[on].sum())
                rows.append((name, kind, total, None, None, area, total / area))
        return rows
