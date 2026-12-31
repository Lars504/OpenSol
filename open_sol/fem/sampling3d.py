"""Point location and field evaluation on a TetrahedronMesh: the containing element of
physical points by a k-d tree over element centroids, Lagrange fields (values and gradients) and Nedelec fields (values
and curls) there, also on curved (P2) elements, Lagrange values at element centroids. Host numpy, scipy inside
functions."""
# Curved elements (fem.curved3d): PointLocator3D finds the element whose P2 image holds the point (a point between a
# chord and its arc belongs to the element bulging over it, also outside the straight mesh) but still returns AFFINE
# reference coordinates of that element (slightly outside [0, 1] in such a crescent), so every caller keeps one
# contract; evaluate_nedelec_3d, and evaluate_lagrange_3d of an isoparametric map (DofMap3D.geometry_order 2: the
# solid), turn them into P2 coordinates by Newton (curved3d.p2_located: the same physical point) before the per-point
# map. Every other Lagrange map stays affine (a crescent point extrapolates its element's polynomial).
import numpy as np

from .curved3d import p2_geometry, p2_located, p2_reference
from .elements3d import lagrange_basis_3d, nedelec_basis_3d, reference_coordinates, tetrahedron_geometry
from .outline_fields import WALL_TOLERANCE, holding_elements, with_own_values

FIRST_CANDIDATES = 8          # nearest centroids of the first k-d tree pass (most points of regular meshes)
LOCATE_CANDIDATES = 24        # nearest centroids tried per point (sliver-rich meshes may need more)
INSIDE_TOLERANCE = 1e-10      # barycentric slack: points on shared faces / the outer boundary count as inside
BUCKET_ELEMENTS = 4.0         # mean elements per bucket of the box grid that the k-d tree misses fall back to
BUCKET_ENTRY_CAP = 16         # bucket entries per element at most (a coarser grid beyond: huge graded elements)
PAIR_CHUNK = 1 << 21          # (point, candidate) pairs tested per vectorised chunk of the bucket pass
CURVED_CANDIDATES = 8         # nearest curved elements tried for a point that its straight element's P2 map misses
UPPER_DIRECTION = (1.0, 0.5698, 0.3247)   # upper_side: along no plane of a regular mesh
CURVED_BOX_PAD = 1.5          # x the largest edge sagitta: P2 image of a curved element within its padded corner box


def upper_side(mesh, points, elements, reference) -> tuple:
    """(elements, reference) of located points (PointLocator3D.locate of `points` (p, 3)) with one rule where several
    elements hold a point (a face, an edge or a node; WALL_TOLERANCE): the element a small step along UPPER_DIRECTION
    enters, so the upper side in x, then y, then z, as a sample on a cell edge of a tensor grid reads the upper cell
    (on the upper faces of the window: the step turned inwards). Where no element lies there (the surface of a body)
    the one the step leaves least; equal ones: the lowest number. The found element, first of the nearest centroids,
    would change with the rounding of the points. A point held by a curved element stays where it was found."""
    smallest = np.full(len(elements), np.inf)
    inside = np.flatnonzero(elements >= 0)
    smallest[inside] = np.minimum(reference[inside].min(axis=1), 1.0 - reference[inside].sum(axis=1))
    rows = np.flatnonzero(smallest <= WALL_TOLERANCE)
    if not rows.size:
        return elements, reference
    row, element, moved = holding_elements(mesh, elements[rows], reference[rows])
    low, high = np.array(mesh.window[:3]), np.array(mesh.window[3:])
    at_top = points[rows] >= high - WALL_TOLERANCE * (high - low)
    steps = np.where(at_top, -1.0, 1.0) * UPPER_DIRECTION
    slopes = tetrahedron_geometry(mesh, element).inverse   # d(reference) / d(x) (m, 3, 3)
    slopes = np.concatenate([-slopes.sum(axis=1, keepdims=True), slopes], axis=1)   # of the 4 barycentric coordinates
    rates = np.einsum('mfc,mc->mf', slopes, steps[row]) / np.linalg.norm(slopes, axis=2)   # across each face
    on_face = np.column_stack([1.0 - moved.sum(axis=1), moved]) <= WALL_TOLERANCE
    left = np.where(on_face, np.maximum(-rates, 0.0), 0.0).sum(axis=1)   # 0: the step stays inside
    order = np.lexsort((element, np.round(left, 9), row))
    row, first = np.unique(row[order], return_index=True)
    chosen = order[first]
    if mesh.curved:
        curved = np.zeros(len(rows), dtype=bool)
        curved[row] = np.add.reduceat(mesh.curved_elements()[element[order]], first, dtype=np.int64) > 0
        row, chosen = row[~curved[row]], chosen[~curved[row]]
    elements, reference = np.array(elements), np.array(reference)
    elements[rows[row]], reference[rows[row]] = element[chosen], moved[chosen]
    return elements, reference


class PointLocator3D:
    """Containing element of physical points: the first of the nearest centroids (passes of FIRST_CANDIDATES, then
    LOCATE_CANDIDATES over the misses, nearest first) whose barycentric coordinates are all >= -INSIDE_TOLERANCE, then
    (graded / sliver meshes: a large element's centroid lies far away) the lowest-numbered element of the point's
    bucket in a grid over the element bounding boxes; -1 when none holds it. Curved meshes: the curved element whose
    P2 image holds the point (module header)."""

    def __init__(self, mesh, candidates=LOCATE_CANDIDATES):
        from scipy.spatial import cKDTree
        self.mesh = mesh
        self.candidates = int(min(candidates, mesh.n_elements))
        self._tree = cKDTree(mesh.centroids())
        self._buckets = None  # box grid of the k-d tree misses (_bucket_setup), built on first use
        self._curved = None   # (curved ids, their centroid k-d tree, padded box lower / upper (m, 3)), built on first use

    def locate(self, points) -> tuple:
        """(elements (p,) int64, -1 outside; reference coordinates (p, 3), NaN outside) of points (p, 3) [m]."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        elements = np.full(len(points), -1, dtype=np.int64)
        reference = np.full((len(points), 3), np.nan)
        missed = np.arange(len(points))
        tried = 0   # nearest centroids already tried by every missed point
        for count in (min(FIRST_CANDIDATES, self.candidates), self.candidates):
            if missed.size == 0 or count <= tried:
                continue
            _, nearest = self._tree.query(points[missed], k=count)
            nearest = np.asarray(nearest).reshape(len(missed), -1)[:, tried:]
            self._try_candidates(points, missed, nearest, elements, reference)
            missed = np.flatnonzero(elements < 0)
            tried = count
        if missed.size:
            self._bucket_pass(points, missed, elements, reference)
        if self.mesh.curved:
            self._curved_pass(points, elements, reference)
        return elements, reference

    def _curved_setup(self) -> tuple:
        """(curved element ids (m,), k-d tree of their centroids, lower / upper (m, 3) corner boxes padded by
        CURVED_BOX_PAD x the largest edge sagitta: the P2 image lies inside)."""
        from scipy.spatial import cKDTree
        mesh = self.mesh
        ids = np.flatnonzero(mesh.curved_elements())
        corners = mesh.points[mesh.tets[ids]]                                            # (m, 4, 3)
        sagitta = np.linalg.norm(mesh.edge_midpoints - mesh.points[mesh.edges].mean(axis=1), axis=1)
        slack = INSIDE_TOLERANCE * float(np.ptp(mesh.points, axis=0).max())
        pad = (CURVED_BOX_PAD * sagitta[mesh.element_edges[ids]].max(axis=1) + slack)[:, None]
        self._curved = (ids, cKDTree(corners.mean(axis=1)), corners.min(axis=1) - pad, corners.max(axis=1) + pad)
        return self._curved

    def _curved_pass(self, points, elements, reference) -> None:
        """Points in a curved element its P2 image misses, and unlocated points inside the curved elements' padded
        boxes, go to the first of their CURVED_CANDIDATES nearest curved elements whose P2 image holds them (affine
        coordinates of that element, module header); the rest keep the straight result."""
        mesh = self.mesh
        ids, tree, lower, upper = self._curved if self._curved is not None else self._curved_setup()
        located = elements >= 0
        rows = np.flatnonzero(located & mesh.curved_elements()[np.maximum(elements, 0)])
        with np.errstate(all='ignore'):   # Newton from far candidates may meet det J = 0: those rows fail the test
            if rows.size:
                rows = rows[~self._p2_holds(points[rows], elements[rows], reference[rows])]
            unlocated = np.flatnonzero(~located)
            if unlocated.size:
                near = ((points[unlocated] >= lower.min(axis=0)) & (points[unlocated] <= upper.max(axis=0))).all(axis=1)
                rows = np.concatenate([rows, unlocated[near]])
            if rows.size == 0:
                return
            _, nearest = tree.query(points[rows], k=min(CURVED_CANDIDATES, len(ids)))
            nearest = np.asarray(nearest).reshape(len(rows), -1)
            found = np.zeros(len(rows), dtype=bool)
            for column in range(nearest.shape[1]):
                open_rows = np.flatnonzero(~found)
                if open_rows.size == 0:
                    return
                local = nearest[open_rows, column]
                open_points = points[rows[open_rows]]
                in_box = ((open_points >= lower[local]) & (open_points <= upper[local])).all(axis=1)
                open_rows, candidates, open_points = open_rows[in_box], ids[local[in_box]], open_points[in_box]
                if open_rows.size == 0:
                    continue
                affine = reference_coordinates(tetrahedron_geometry(mesh, candidates), open_points)
                held = self._p2_holds(open_points, candidates, affine)
                elements[rows[open_rows[held]]] = candidates[held]
                reference[rows[open_rows[held]]] = affine[held]
                found[open_rows[held]] = True

    def _p2_holds(self, points, elements, affine) -> np.ndarray:
        """Bool per point (p, 3): inside its element's P2 image (Newton from the affine coordinates (p, 3); barycentric
        slack INSIDE_TOLERANCE; unconverged rows False)."""
        p2 = p2_reference(self.mesh, elements, points, affine, strict=False)
        smallest = np.minimum(p2.min(axis=1), 1.0 - p2.sum(axis=1))
        return smallest >= -INSIDE_TOLERANCE

    def _try_candidates(self, points, rows, nearest, elements, reference) -> None:
        """Fill elements / reference of `rows` from their candidate columns nearest (len(rows), k), first hit wins."""
        for column in range(nearest.shape[1]):
            open_positions = np.flatnonzero(elements[rows] < 0)
            if open_positions.size == 0:
                return
            open_rows = rows[open_positions]
            candidates = nearest[open_positions, column].astype(np.int64)
            self._accept(points, open_rows, candidates, elements, reference)

    def _accept(self, points, rows, candidates, elements, reference) -> None:
        """Write the candidates (one per row) that hold their point."""
        local = reference_coordinates(tetrahedron_geometry(self.mesh, candidates), points[rows])
        smallest = np.minimum(local.min(axis=1), 1.0 - local.sum(axis=1))
        hit = smallest >= -INSIDE_TOLERANCE
        elements[rows[hit]] = candidates[hit]
        reference[rows[hit]] = local[hit]

    def _bucket_setup(self) -> tuple:
        """(origin (3,), bucket widths (3,), grid shape (3,), bucket starts (b + 1,), bucket elements (entries,),
        padded box lower / upper (n, 3)): every element listed in each bucket its slack-padded box touches."""
        mesh = self.mesh
        corners = mesh.points[mesh.tets]
        slack = INSIDE_TOLERANCE * float(np.ptp(mesh.points, axis=0).max())
        lower, upper = corners.min(axis=1) - slack, corners.max(axis=1) + slack
        del corners
        origin = lower.min(axis=0)
        extent = np.maximum(upper.max(axis=0) - origin, 1e-300)
        cell = float((np.prod(extent) * BUCKET_ELEMENTS / mesh.n_elements) ** (1.0 / 3.0))
        shape = np.maximum(np.ceil(extent / cell).astype(np.int64), 1)
        while True:   # coarsen until the entries fit BUCKET_ENTRY_CAP per element (huge elements of graded meshes)
            width = extent / shape
            first = np.clip(((lower - origin) / width).astype(np.int64), 0, shape - 1)
            span = np.clip(((upper - origin) / width).astype(np.int64), 0, shape - 1) - first + 1
            counts = span.prod(axis=1)
            if counts.sum() <= BUCKET_ENTRY_CAP * mesh.n_elements or shape.max() == 1:
                break
            shape = np.maximum(shape // 2, 1)
        owner = np.repeat(np.arange(mesh.n_elements, dtype=np.int64), counts)
        offset = np.arange(len(owner), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        span_yz = span[owner, 1:]
        bucket = first[owner, 2] + offset % span_yz[:, 1]
        offset //= span_yz[:, 1]
        bucket += (first[owner, 1] + offset % span_yz[:, 0]) * shape[2]
        bucket += (first[owner, 0] + offset // span_yz[:, 0]) * (shape[1] * shape[2])
        del offset, span_yz
        order = np.argsort(bucket * mesh.n_elements + owner)   # unique keys: elements ascending within a bucket
        bucket_elements = owner[order]
        starts = np.searchsorted(bucket[order], np.arange(int(shape.prod()) + 1))
        self._buckets = (origin, width, shape, starts, bucket_elements, lower, upper)
        return self._buckets

    def _bucket_pass(self, points, rows, elements, reference) -> None:
        """Test the elements of each row's bucket whose padded box holds the point, in vectorised chunks of PAIR_CHUNK
        pairs; the lowest-numbered holding element wins (rows outside the grid skipped: truly outside)."""
        origin, width, shape, starts, bucket_elements, lower, upper = (
            self._buckets if self._buckets is not None else self._bucket_setup())
        rows = rows[((points[rows] >= origin) & (points[rows] <= origin + width * shape)).all(axis=1)]
        if rows.size == 0:
            return
        index = np.clip(((points[rows] - origin) / width).astype(np.int64), 0, shape - 1)
        bucket = (index[:, 0] * shape[1] + index[:, 1]) * shape[2] + index[:, 2]
        first, counts = starts[bucket], starts[bucket + 1] - starts[bucket]
        cumulative = np.cumsum(counts)
        position = 0
        while position < len(rows):
            done = int(cumulative[position - 1]) if position else 0
            end = max(position + 1, int(np.searchsorted(cumulative, done + PAIR_CHUNK, side='right')))
            chunk_counts = counts[position:end]
            pair_row = np.repeat(np.arange(position, end), chunk_counts)
            offset = np.arange(len(pair_row)) - np.repeat(np.cumsum(chunk_counts) - chunk_counts, chunk_counts)
            candidates = bucket_elements[np.repeat(first[position:end], chunk_counts) + offset]
            pair_points = points[rows[pair_row]]
            boxed = ((lower[candidates] <= pair_points) & (upper[candidates] >= pair_points)).all(axis=1)
            pair_row, candidates, pair_points = pair_row[boxed], candidates[boxed], pair_points[boxed]
            position = end
            if candidates.size == 0:
                continue
            local = reference_coordinates(tetrahedron_geometry(self.mesh, candidates), pair_points)
            hit = np.flatnonzero(np.minimum(local.min(axis=1), 1.0 - local.sum(axis=1)) >= -INSIDE_TOLERANCE)
            hit_rows, first_hit = np.unique(pair_row[hit], return_index=True)   # pairs keep the bucket's element order
            hit = hit[first_hit]
            elements[rows[hit_rows]] = candidates[hit]
            reference[rows[hit_rows]] = local[hit]


def evaluate_lagrange_3d(dofs, coefficients, elements, reference, gradients=True, own=None) -> tuple:
    """(values (p,), gradients (p, 3) or None with gradients False) of the Lagrange P0 / P1 / P2 field with dof
    coefficients (n_dofs,) at located points (elements (p,), reference (p, 3) from PointLocator3D.locate); NaN where the
    element is -1. own: the own_values of outline_fields.OutlineFieldsMixin for elements that do not read the node
    values."""
    coefficients = np.asarray(coefficients)
    elements = np.asarray(elements, dtype=np.int64)
    dtype = np.result_type(coefficients.dtype, np.float64)
    values = np.full(len(elements), np.nan, dtype=dtype)
    point_gradients = np.full((len(elements), 3), np.nan, dtype=dtype) if gradients else None
    found = np.flatnonzero(elements >= 0)
    if found.size == 0:
        return values, point_gradients
    reference = np.asarray(reference, dtype=np.float64)
    if dofs.isoparametric:
        reference = p2_located(dofs.mesh, elements, reference)
    basis, reference_gradients = lagrange_basis_3d(dofs.order, reference[found], gradients)   # (p, n), (p, n, 3)
    local = with_own_values(coefficients[dofs.element_dofs[elements[found]]], elements[found], own)   # (p, n)
    values[found] = np.einsum('pn,pn->p', local, basis)
    if gradients:
        inverse = lagrange_inverses_3d(dofs, elements[found], reference[found])
        point_gradients[found] = np.einsum('pn,pji,pnj->pi', local, inverse, reference_gradients)
    return values, point_gradients


def lagrange_inverses_3d(dofs, elements, reference) -> np.ndarray:
    """(p, 3, 3) J^-1 of a Lagrange map at one point per element: affine, in the curved elements of an isoparametric
    map the P2 map's at reference (p, 3) (P2 coordinates, curved3d.p2_located)."""
    inverse = tetrahedron_geometry(dofs.mesh, elements).inverse
    if dofs.isoparametric:
        curved = np.flatnonzero(dofs.mesh.curved_elements()[elements])
        if curved.size:
            inverse[curved] = p2_geometry(dofs.mesh, elements[curved], reference[curved][:, None, :])[3][:, 0]
    return inverse


def centroid_values_3d(dofs, coefficients, elements=None, own=None) -> np.ndarray:
    """(m,) Lagrange field values at element reference centroids (all elements by default): the per-element state of
    D12, no point location needed; own as evaluate_lagrange_3d."""
    basis, _ = lagrange_basis_3d(dofs.order, np.full((1, 3), 0.25), gradients=False)
    local = dofs.element_dofs if elements is None else dofs.element_dofs[elements]
    values = np.asarray(coefficients)[local]
    return with_own_values(values, slice(None) if elements is None else elements, own) @ basis[0]


def evaluate_nedelec_3d(dofs, coefficients, elements, reference) -> tuple:
    """(values (p, 3), curls (p, 3)) of the Nedelec field with dof coefficients (n_dofs,) at located points (elements
    (p,), reference (p, 3) from PointLocator3D.locate: affine coordinates, turned into P2 coordinates in curved
    elements, module header); NaN where the element is -1."""
    mesh = dofs.mesh
    elements = np.asarray(elements, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.float64)
    return nedelec_at_reference(dofs, coefficients, elements, p2_located(mesh, elements, reference))


def nedelec_at_reference(dofs, coefficients, elements, reference) -> tuple:
    """(values (p, 3), curls (p, 3)) of a Nedelec field at reference coordinates (p, 3) of their elements (p,; -1:
    NaN): the affine map on straight elements, the per-point P2 map on curved ones (reference = P2 coordinates)."""
    coefficients = np.asarray(coefficients)
    elements = np.asarray(elements, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.float64)
    dtype = np.result_type(coefficients.dtype, np.float64)
    values = np.full((len(elements), 3), np.nan, dtype=dtype)
    curls = np.full((len(elements), 3), np.nan, dtype=dtype)
    found = np.flatnonzero(elements >= 0)
    if found.size == 0:
        return values, curls
    mesh = dofs.mesh
    if mesh.edge_midpoints is not None:
        curved = mesh.curved_elements()[elements[found]]
        if curved.any():
            rows = found[curved]
            reference_vectors, reference_curls = nedelec_basis_3d(dofs.order, reference[rows])   # (p, n, 3)
            _, jacobian, determinant, inverse = p2_geometry(mesh, elements[rows], reference[rows][:, None, :])
            vectors = np.einsum('pji,pnj->pni', inverse[:, 0], reference_vectors)
            curl_vectors = np.einsum('pij,pnj->pni', jacobian[:, 0], reference_curls) / determinant[:, 0, None, None]
            local = coefficients[dofs.element_dofs[elements[rows]]]
            values[rows] = np.einsum('pn,pni->pi', local, vectors)
            curls[rows] = np.einsum('pn,pni->pi', local, curl_vectors)
            found = found[~curved]
            if found.size == 0:
                return values, curls
    geometry = tetrahedron_geometry(dofs.mesh, elements[found])
    reference_vectors, reference_curls = nedelec_basis_3d(dofs.order, reference[found])   # (p, n, 3)
    vectors = np.einsum('pji,pnj->pni', geometry.inverse, reference_vectors)
    curl_vectors = (np.einsum('pij,pnj->pni', geometry.jacobian, reference_curls)
                    / geometry.determinant[:, None, None])
    local = coefficients[dofs.element_dofs[elements[found]]]   # (p, n)
    values[found] = np.einsum('pn,pni->pi', local, vectors)
    curls[found] = np.einsum('pn,pni->pi', local, curl_vectors)
    return values, curls
