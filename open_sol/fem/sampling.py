"""Field sampling on triangle meshes: point location (bucket grid over element boxes, barycentric
test, Newton on the P2 map of curved elements), evaluation of Lagrange / Nedelec fields at points, the display
raster (pixel centres -> values, NaN outside; cached per mesh and raster), quadrature sample sets for derived values
and the display triangulation (P2 split 1 -> 4). Host numpy."""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .elements import (_inverse_2x2, curved_elements, element_geometry, lagrange_basis, lagrange_values, nedelec_basis,
                       physical_gradients, piola_vectors)
from .quadrature import triangle_rule

POINT_CHUNK = 65536           # points located per vectorised block
INSIDE_TOLERANCE = 1e-10      # reference-coordinate slack of the inside test (points on shared edges)
_NEWTON_STEPS = 12
_NEWTON_STEP_TOLERANCE = 1e-12   # reference-coordinate step below which a point's Newton stops (quadratic: done)
CURVED_BOX_SLACK = 0.25       # x the node box's longer side: a curved candidate outside its widened box skips Newton
_RASTER_CACHE_SIZE = 4
SAMPLER_ENTRIES = 4           # sampling operators (dof maps) kept per LocatedPoints


@dataclass(frozen=True, eq=False)
class Location:
    """Containing element (mesh index, -1 outside) and reference coordinates (xi, eta) of points."""
    element: np.ndarray       # int64 (n,)
    reference: np.ndarray     # float64 (n, 2)

    @property
    def found(self) -> np.ndarray:
        return self.element >= 0


class LocatedPoints:
    """A located point set (read-only Location) with its Lagrange basis values per order and its sampling operators
    per dof map, computed on first use and read-only, so reads of several fields on one point set share them
    (TriangleDomain.located keeps these)."""

    def __init__(self, location: Location, charge=None):
        location.element.flags.writeable = False
        location.reference.flags.writeable = False
        self.location = location
        self._values = {}      # order -> read-only (n, 1, k) basis values of every point
        self._gradients = {}   # order -> read-only (n, 1, k, 2) reference gradients of every point
        self._samplers = OrderedDict()   # id(dofs) -> (dofs, CSR (points x dofs), read-only outside mask)
        self._charge = charge  # callable(point equivalents) of the owning domain's store, or None

    def __len__(self) -> int:
        return len(self.location.element)

    def sampler(self, dofs) -> tuple:
        """(host CSR (points x dofs) of the Lagrange values, read-only bool outside mask) of a Lagrange dof map, kept per
        map (identity; the latest SAMPLER_ENTRIES): a read is then one CSR product."""
        held = self._samplers.get(id(dofs))
        if held is not None and held[0] is dofs:
            self._samplers.move_to_end(id(dofs))
            return held[1], held[2]
        from scipy.sparse import csr_matrix
        location = self.location
        position = np.where(location.found, dofs.element_position[np.maximum(location.element, 0)], -1)
        inside = position >= 0
        local = np.asarray(dofs.element_dofs[position[inside]], dtype=np.int32)   # (k, n)
        cached = self._values.get(int(dofs.order))
        basis = (cached[inside] if cached is not None
                 else lagrange_values(dofs.order, location.reference[inside][:, None, :]))[:, 0, :]
        indptr = np.zeros(len(position) + 1, dtype=np.int32)
        np.cumsum(inside.astype(np.int32) * np.int32(local.shape[1]), out=indptr[1:])
        rows = csr_matrix((np.ascontiguousarray(basis, dtype=np.float64).ravel(), local.ravel(), indptr),
                          shape=(len(position), int(dofs.n_dofs)))
        for array in (rows.data, rows.indices, rows.indptr):
            array.flags.writeable = False
        outside = ~inside
        outside.flags.writeable = False
        self._samplers[id(dofs)] = (dofs, rows, outside)
        while len(self._samplers) > SAMPLER_ENTRIES:
            self._samplers.popitem(last=False)
        if self._charge is not None:   # 12 B per stored value: a P2 sampler ~ the dense P2 basis it replaces
            self._charge(max(1, rows.nnz // 6))
        return rows, outside

    def lagrange(self, order, gradient=False) -> tuple:
        """(values (n, 1, k), reference gradients (n, 1, k, 2) or None) of the order-`order` Lagrange basis at every
        point (points outside: values at reference (0, 0)); read-only."""
        order = int(order)
        values = self._values.get(order)
        if values is None:
            values = lagrange_values(order, self.location.reference[:, None, :])
            values.flags.writeable = False
            self._values[order] = values
        gradients = self._gradients.get(order) if gradient else None
        if gradient and gradients is None:
            gradients = lagrange_basis(order, self.location.reference[:, None, :])[1]
            gradients.flags.writeable = False
            self._gradients[order] = gradients
        return values, gradients


class PointLocator:
    """Point location on a TriangleMesh: buckets of about one element each over the element bounding boxes (curved
    elements' boxes include their midside nodes when geometry_order is 2)."""

    def __init__(self, mesh, geometry_order=2):
        self.mesh = mesh
        self.geometry_order = int(geometry_order)
        corners = mesh.points[mesh.triangles]
        low, high = corners.min(axis=1), corners.max(axis=1)
        self.curved = (curved_elements(mesh) if self.geometry_order == 2
                       else np.zeros(mesh.n_elements, dtype=bool))
        if self.curved.any():
            middles = mesh.midside_points[mesh.element_edges[self.curved]]
            low[self.curved] = np.minimum(low[self.curved], middles.min(axis=1))
            high[self.curved] = np.maximum(high[self.curved], middles.max(axis=1))
        slack = CURVED_BOX_SLACK * (high - low).max(axis=1, keepdims=True)
        self._near_low, self._near_high = low - slack, high + slack   # widened node boxes (curved candidates)
        self.low = low.min(axis=0)
        span = np.maximum(high.max(axis=0) - self.low, 1e-300)
        cell = float(np.sqrt(span[0] * span[1] / max(mesh.n_elements, 1)))
        self.shape = np.maximum(np.ceil(span / cell).astype(np.int64), 1)
        self.cell = span / self.shape
        first = self._bucket_index(low)
        last = self._bucket_index(high)
        counts = (last[:, 0] - first[:, 0] + 1) * (last[:, 1] - first[:, 1] + 1)
        owner = np.repeat(np.arange(mesh.n_elements, dtype=np.int64), counts)
        offset = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
        width = (last[:, 0] - first[:, 0] + 1)[owner]
        bucket_x = first[owner, 0] + offset % width
        bucket_y = first[owner, 1] + offset // width
        bucket = bucket_x * self.shape[1] + bucket_y
        order = np.argsort(bucket * mesh.n_elements + owner)   # unique keys: the stable bucket order, by quicksort
        self.bucket_elements = owner[order]
        self.bucket_start = np.searchsorted(bucket[order], np.arange(self.shape[0] * self.shape[1] + 1))
        origin = corners[:, 0, :]
        axes = np.stack([corners[:, 1, :] - origin, corners[:, 2, :] - origin], axis=2)   # columns x1 - x0, x2 - x0
        determinant = (axes[:, 0, 0] * axes[:, 1, 1] - axes[:, 0, 1] * axes[:, 1, 0])[:, None, None]
        rows = (np.stack([axes[:, 1, 1], -axes[:, 0, 1]], axis=1), np.stack([-axes[:, 1, 0], axes[:, 0, 0]], axis=1))
        self.origin = origin
        self.inverse = np.stack(rows, axis=1) / determinant   # affine (x - x0) -> (xi, eta)

    def _bucket_index(self, points):
        index = np.floor((points - self.low) / self.cell).astype(np.int64)
        return np.clip(index, 0, self.shape - 1)

    def holding(self, point) -> Location:
        """Location of every element that holds one point (2,) [m]: several on an edge or a node, none outside."""
        point = np.asarray(point, dtype=np.float64).reshape(1, 2)
        index = np.floor((point - self.low) / self.cell).astype(np.int64)
        if ((index < 0) | (point > self.low + self.cell * self.shape)).any():
            return Location(np.zeros(0, dtype=np.int64), np.zeros((0, 2)))
        index = np.minimum(index, self.shape - 1)[0]
        bucket = index[0] * self.shape[1] + index[1]
        candidate = self.bucket_elements[self.bucket_start[bucket]:self.bucket_start[bucket + 1]]
        local, depth = self._references(candidate, np.repeat(point, len(candidate), axis=0))
        held = depth >= -INSIDE_TOLERANCE
        return Location(candidate[held], local[held])

    def locate(self, points) -> Location:
        """Location of (n, 2) points [m]; among several containing elements the one the point lies deepest in."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        element = np.full(len(points), -1, dtype=np.int64)
        reference = np.zeros((len(points), 2))
        for start in range(0, len(points), POINT_CHUNK):
            chunk = slice(start, start + POINT_CHUNK)
            element[chunk], reference[chunk] = self._locate_chunk(points[chunk])
        return Location(element, reference)

    def _locate_chunk(self, points):
        count = len(points)
        element = np.full(count, -1, dtype=np.int64)
        reference = np.zeros((count, 2))
        index = np.floor((points - self.low) / self.cell).astype(np.int64)
        valid = ((index >= 0) & (index <= self.shape - 1)).all(axis=1)
        # points on the far box edge belong to the last bucket
        on_far_edge = ~valid & (index >= 0).all(axis=1) & (points <= self.low + self.cell * self.shape).all(axis=1)
        valid |= on_far_edge
        index = np.clip(index, 0, self.shape - 1)
        bucket = index[:, 0] * self.shape[1] + index[:, 1]
        starts = np.where(valid, self.bucket_start[bucket], 0)
        counts = np.where(valid, self.bucket_start[bucket + 1] - starts, 0)
        point_of = np.repeat(np.arange(count), counts)
        if not len(point_of):
            return element, reference
        offsets = np.arange(len(point_of)) - np.repeat(np.cumsum(counts) - counts, counts)
        candidate = self.bucket_elements[np.repeat(starts, counts) + offsets]
        local, depth = self._references(candidate, points[point_of])
        # per point (candidates are grouped by point) the first candidate of largest depth: segmented argmax
        group_counts = counts[counts > 0]
        group_starts = np.cumsum(group_counts) - group_counts
        deepest = np.repeat(np.maximum.reduceat(depth, group_starts), group_counts)
        first = np.minimum.reduceat(np.where(depth == deepest, np.arange(len(depth)), len(depth)), group_starts)
        hit = depth[first] >= -INSIDE_TOLERANCE
        element[point_of[first[hit]]] = candidate[first[hit]]
        reference[point_of[first[hit]]] = local[first[hit]]
        return element, reference

    def _references(self, candidate, points) -> tuple:
        """(reference coordinates (k, 2), depth (k,): the least barycentric one, -inf unreachable) of points (k, 2) in
        the elements `candidate` (k,)."""
        local = np.einsum('kcd,kd->kc', self.inverse[candidate], points - self.origin[candidate])
        curved = np.flatnonzero(self.curved[candidate])
        if curved.size:   # Newton only where the point lies near the element (a bucket shares many far candidates)
            elements, located = candidate[curved], points[curved]
            near = ((located >= self._near_low[elements]) & (located <= self._near_high[elements])).all(axis=1)
            local[curved[~near]] = np.inf
            curved = curved[near]
            if curved.size:
                local[curved] = self._newton(candidate[curved], points[curved], local[curved])
        depth = np.minimum(np.minimum(local[:, 0], local[:, 1]), 1.0 - local[:, 0] - local[:, 1])
        return local, np.where(np.isfinite(depth), depth, -np.inf)

    def _newton(self, elements, points, start):
        """Reference coordinates of points under the P2 map of curved elements (Newton from the affine guess; a
        point the map cannot reach ends far outside the reference triangle)."""
        local = start.copy()
        running = np.arange(len(local))   # points whose last step exceeded _NEWTON_STEP_TOLERANCE
        mesh = self.mesh
        nodes = np.concatenate([mesh.points[mesh.triangles[elements]],
                                mesh.midside_points[mesh.element_edges[elements]]], axis=1)              # (k, 6, 2)
        with np.errstate(divide='ignore', invalid='ignore'):
            for _ in range(_NEWTON_STEPS):
                values, gradients = lagrange_basis(2, local[running, None, :])
                residual = points[running] - (values @ nodes[running])[:, 0, :]
                columns = nodes[running].swapaxes(1, 2) @ gradients[:, 0]                    # x_xi, x_eta (r, 2, 2)
                determinant = columns[:, 0, 0] * columns[:, 1, 1] - columns[:, 0, 1] * columns[:, 1, 0]
                step = np.einsum('kcd,kd->kc', _inverse_2x2(columns, determinant[:, None, None]), residual)
                local[running] = np.clip(local[running] + step, -1.0, 2.0)
                running = running[np.abs(step).max(axis=1) > _NEWTON_STEP_TOLERANCE]   # NaN steps stop (missed below)
                if not running.size:
                    break
            geometry = element_geometry(mesh, elements, local[:, None, :], 2, check=False)
            size = np.sqrt(np.abs(geometry.determinant[:, 0]))
            missed = ~(np.linalg.norm(points - geometry.points[:, 0, :], axis=1) <= 1e-9 * size)
        local[missed] = np.inf
        return local


def _cached(cache, key, build, valid=None):
    """cache[key] (made the newest) when present and valid(it), else build() stored under key (a new key as the
    newest; the oldest entries dropped beyond _RASTER_CACHE_SIZE)."""
    cached = cache.get(key)
    if cached is None or (valid is not None and not valid(cached)):
        cached = build()
        cache[key] = cached
        while len(cache) > _RASTER_CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return cached


def locator(mesh, geometry_order=2) -> PointLocator:
    """Cached PointLocator of a mesh (kept on the mesh object's identity for the mesh's lifetime)."""
    return _cached(_LOCATORS, (id(mesh), int(geometry_order)), lambda: PointLocator(mesh, geometry_order),
                   lambda cached: cached.mesh is mesh)


_LOCATORS = OrderedDict()


# ---- evaluation ----
def evaluate(dofs, coefficients, points=None, *, location=None, gradient=False):
    """Values of a field (coefficients per dof of `dofs`) at (n, 2) points, a Location or LocatedPoints (its Lagrange
    basis reused): Lagrange (n,) [+ gradients (n, 2) when gradient], Nedelec vectors (n, 2) [+ curls (n,)]; NaN outside
    the dof map's elements."""
    coefficients = np.asarray(coefficients)
    located = location if isinstance(location, LocatedPoints) else None
    dtype = np.result_type(coefficients.dtype, np.float64)
    if located is not None and dofs.family == 'lagrange' and not gradient:   # kept sampling operator: one CSR product
        rows, outside = located.sampler(dofs)
        values = np.asarray(rows @ coefficients).astype(dtype, copy=False)
        values[outside] = np.nan
        return values
    if located is not None:
        location = located.location
    elif location is None:
        location = locator(dofs.mesh, dofs.geometry_order).locate(points)
    position = np.where(location.found, dofs.element_position[np.maximum(location.element, 0)], -1)
    inside = position >= 0
    lagrange = dofs.family == 'lagrange'
    count = len(position)
    values = np.full((count,) if lagrange else (count, 2), np.nan, dtype=dtype)
    derivative = np.full((count, 2) if lagrange else (count,), np.nan, dtype=dtype)
    if inside.any():
        elements = dofs.elements[position[inside]]
        reference = location.reference[inside][:, None, :]   # (k, 1, 2)
        local = coefficients[dofs.element_dofs[position[inside]]]   # (k, n)
        need_geometry = gradient or not lagrange
        geometry = element_geometry(dofs.mesh, elements, reference, dofs.geometry_order) if need_geometry else None
        if lagrange:
            if located is None:
                if gradient:
                    basis, reference_gradients = lagrange_basis(dofs.order, reference)
                else:
                    basis, reference_gradients = lagrange_values(dofs.order, reference), None
            else:
                basis, reference_gradients = located.lagrange(dofs.order, gradient)
                if not inside.all():
                    basis = basis[inside]
                    reference_gradients = None if reference_gradients is None else reference_gradients[inside]
            values[inside] = np.einsum('kqn,kn->k', basis, local)
            if gradient:
                gradients = physical_gradients(reference_gradients, geometry.inverse)
                derivative[inside] = np.einsum('kqnc,kn->kc', gradients, local)
        else:
            signs = dofs.mesh.edge_signs[elements][:, None, :]
            vectors, curls = nedelec_basis(dofs.order, reference, signs)
            values[inside] = np.einsum('kqnc,kn->kc', piola_vectors(vectors, geometry.inverse), local)
            if gradient:
                derivative[inside] = np.einsum('kqn,kn->k', curls / geometry.determinant[..., None], local)
    return (values, derivative) if gradient else values


# ---- display raster ----
class RasterSampler:
    """Located pixel centres of a raster (x_centres (nx,), y_centres (ny,)) on a mesh: sample() fills (nx, ny)
    images with NaN outside the mesh or the field's elements."""

    def __init__(self, mesh, x_centres, y_centres, geometry_order=2):
        self.mesh = mesh
        self.shape = (len(x_centres), len(y_centres))
        grid_x, grid_y = np.meshgrid(np.asarray(x_centres, dtype=np.float64), np.asarray(y_centres, dtype=np.float64),
                                     indexing='ij')
        self.location = locator(mesh, geometry_order).locate(np.column_stack([grid_x.ravel(), grid_y.ravel()]))

    def sample(self, dofs, coefficients) -> np.ndarray:
        values = evaluate(dofs, coefficients, location=self.location)
        if values.ndim == 2:
            raise ValueError('RasterSampler.sample: scalar fields only (sample Nedelec components separately)')
        return values.reshape(self.shape)


def raster_sampler(mesh, x_centres, y_centres, geometry_order=2) -> RasterSampler:
    """Cached RasterSampler per (mesh digest, raster centres, geometry order)."""
    x_centres = np.ascontiguousarray(x_centres, dtype=np.float64)
    y_centres = np.ascontiguousarray(y_centres, dtype=np.float64)
    key = (mesh.digest, x_centres.tobytes(), y_centres.tobytes(), int(geometry_order))
    return _cached(_RASTERS, key, lambda: RasterSampler(mesh, x_centres, y_centres, geometry_order))


_RASTERS = OrderedDict()


# ---- quadrature samples and display triangulation ----
@dataclass(frozen=True, eq=False)
class QuadratureSamples:
    """Flattened quadrature points of elements: integrals = sum(values * weight)."""
    x: np.ndarray
    y: np.ndarray
    weight: np.ndarray        # w_q det J [m^2]
    element: np.ndarray       # int64 mesh element of each sample
    reference: np.ndarray     # (n, 2) reference coordinates (evaluate(location=...))

    def location(self) -> Location:
        return Location(self.element, self.reference)


def quadrature_samples(mesh, degree=4, elements=None, geometry_order=2) -> QuadratureSamples:
    """Degree-`degree` quadrature samples of mesh elements (None = all) in the given geometry order."""
    elements = np.arange(mesh.n_elements) if elements is None else np.asarray(elements)
    elements = np.flatnonzero(elements) if elements.dtype == bool else elements.astype(np.int64)
    rule = triangle_rule(degree)
    geometry = element_geometry(mesh, elements, rule.points, geometry_order)
    weight = rule.weights[None, :] * geometry.determinant
    count = len(rule.weights)
    return QuadratureSamples(x=geometry.points[..., 0].ravel(), y=geometry.points[..., 1].ravel(),
                             weight=weight.ravel(), element=np.repeat(elements, count),
                             reference=np.tile(rule.points, (len(elements), 1)))


def display_triangulation(mesh, order=2) -> tuple:
    """(nodes (n, 2), triangles (k, 3) int32) for plots: order 1 the mesh itself; order 2 the nodes plus midside nodes
    (index n_points + edge = the full-mesh P2 dof numbering), each element split into four."""
    if order == 1:
        return mesh.points, mesh.triangles
    nodes = np.concatenate([mesh.points, mesh.midside_points])
    corner = mesh.triangles.astype(np.int64)
    middle = mesh.n_points + mesh.element_edges.astype(np.int64)   # middle[:, k] = midside of edge k (opposite k)
    triangles = np.concatenate([
        np.column_stack([corner[:, 0], middle[:, 2], middle[:, 1]]),
        np.column_stack([middle[:, 2], corner[:, 1], middle[:, 0]]),
        np.column_stack([middle[:, 1], middle[:, 0], corner[:, 2]]),
        np.column_stack([middle[:, 0], middle[:, 1], middle[:, 2]])]).astype(np.int32)
    return nodes, triangles


def node_values(dofs, coefficients) -> np.ndarray:
    """Values of a P1 / P2 Lagrange field at the display_triangulation(mesh, dofs.order) nodes without point location
    (their numbering = the Lagrange global ids); NaN at nodes outside the dof map's elements. A node split by an
    interface layer (fem.interface_layers copies) shows its original side."""
    if dofs.family != 'lagrange' or dofs.order not in (1, 2):
        raise ValueError('node_values: P1 / P2 Lagrange maps only')
    mesh = dofs.mesh
    coefficients = np.asarray(coefficients)
    count = mesh.n_points + (mesh.n_edges if dofs.order == 2 else 0)
    values = np.full(count, np.nan, dtype=np.result_type(coefficients.dtype, np.float64))
    ids = dofs.global_ids
    if dofs.copy_origin is not None:   # copies sit after the entities
        kept = int(np.searchsorted(ids, count))
        ids, coefficients = ids[:kept], coefficients[:kept]
    values[ids] = coefficients
    return values
