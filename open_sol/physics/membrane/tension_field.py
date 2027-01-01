"""Tension of the film inside the elements: a second-order polynomial per element, taken from the solid that supplies it or
reconstructed from the one value per element that materials write, smooth inside a material and free to jump at its
border. Host numpy, scipy inside functions."""
# One constant tension per element is not in equilibrium when the tension varies: the film kinks at every element border and
# its curvature is wrong by O(1) however fine the mesh is (w'' misses T' w' / T), and by more next to a relaxed free edge,
# where T_nn -> 0. The frequencies converge all the same; the bending loss (D |w''|^2) does not. So per element
#     T(x) = T_e + G . d + d . Q . d,   d = x - (its sample point),
# with G and Q from least squares (weight |d|^-4) on the values of the elements that share a corner with it and lie in the
# same region (few neighbours: two rings). T_e is kept: what is shown and reported stays the written value. Neighbours
# differ by O(h^3) at their common edge, so w'' converges with O(h). A field averaged at the nodes was worse: its element
# means move (frequencies off by O(h^2)) and T_nn at a relaxed edge is off by O(h^2) of one sign.
# The stress of a solid with quadratic elements on the same mesh is taken as it is instead (`balanced`): the polynomial through
# its values at the element's own P2 nodes, with jumps of O(h^2) at the edges. It solves int sigma_cd d_d v dA = 0 for every P2
# test function v, so a uniformly tilted film (w = x, y) is in equilibrium on the mesh to round-off and does not bend. The
# reconstruction balances only to the order of the mesh, which fails where one element lies across a slanted free edge: there
# Q was up to 200 x too low (bending_check.py measures it). On an element with a curved edge the stress is no
# polynomial: what is left of the balance costs 2e-4 of the loss at 10 elements per cell, 1e-6 at 20.
# At the sides of a Bloch cell the patches stay one-sided: with the neighbours across the seam the loss of relaxed cells
# (cut through holes or not) changed by up to 2 % at a / 10, 1 % at a / 20 and 0.3 % at a / 40, without coming closer to that of the plate.
# Without that stress (linear solid elements) a coupled tension is reconstructed too. It comes from the centroid of the
# curved element (the reference point 1/3, 1/3), material expressions from that of the straight one: two sample points, two
# reconstructions, summed.
# Regions: one per material. A step of the tension inside one material shows as neighbours that disagree at their common
# edge by STEP_GAP of their difference; edges of this kind that cut the region apart make it several. Those left over are
# what the mesh does not resolve (a sharp corner of a relaxed film): `unresolved`.
from dataclasses import dataclass, replace

import numpy as np

UNIFORM_RTOL = 1e-5      # relative spread of a region below which its elements keep their constant value (round-off)
# a step: gap at the edge / difference of the two elements, and that difference / the largest tension. Measured gap ratios
# where the difference passes: smooth fields and relaxed round holes < 0.25, steps along the mesh > 1
STEP_GAP = 0.3
STEP_SIZE = 0.05
SMALLEST_PIECE = {1: 2, 2: 12}   # elements, per dimension: less that steps cut off is no region (coarse mesh at an edge)
RIDGE = 1e-8             # of the normal matrices: a patch whose points do not fix every term takes the smallest one
_MIN_PATCH = {1: 4, 2: 9}   # elements of a patch (with its own) below which the second ring joins, per dimension
_CHUNK_PATCHES = 32768


@dataclass(frozen=True, eq=False)
class TensionField:
    """Tension (xx, yy, xy) [N/m] at points of the elements (module header). varying: bool per element (else the
    constant value); regions: int per element, -1 off the film; stepped: elements beside a step that parts a material;
    unresolved: beside one the mesh does not resolve."""
    varying: np.ndarray
    regions: np.ndarray
    stepped: np.ndarray
    unresolved: np.ndarray
    values: np.ndarray       # (n, 3) at the element's straight centroid (1D: centre)
    origins: np.ndarray      # (n, d)
    slopes: np.ndarray       # (n, d, 3)
    curvatures: np.ndarray   # (n, d (d + 1) / 2, 3): of x^2 (1D), x^2, x y, y^2

    def at(self, points, elements) -> np.ndarray:
        """(m, q, 3) at the points (m, q, d) (1D: (m, q)) of the elements (m,)."""
        offsets = np.asarray(points, dtype=np.float64)
        if offsets.ndim == 2:
            offsets = offsets[..., None]
        offsets = offsets - self.origins[elements][:, None]
        return (self.values[elements][:, None] + np.einsum('mqa,mak->mqk', offsets, self.slopes[elements])
                + np.einsum('mqa,mak->mqk', _squares(offsets), self.curvatures[elements]))

    def tensor(self, points, elements) -> np.ndarray:
        """(m, q, 2, 2) tension tensor at the points."""
        xx, yy, xy = np.moveaxis(self.at(points, elements), -1, 0)
        return np.stack([np.stack([xx, xy], axis=-1), np.stack([xy, yy], axis=-1)], axis=-2)

    def scaled(self, weight) -> 'TensionField':
        """The field times one weight per element."""
        return replace(self, values=self.values * weight[:, None], slopes=self.slopes * weight[:, None, None],
                       curvatures=self.curvatures * weight[:, None, None])


def _squares(offsets) -> np.ndarray:
    dimension = offsets.shape[-1]
    return np.stack([offsets[..., i] * offsets[..., j] for i in range(dimension) for j in range(i, dimension)], axis=-1)


def _uniform(regions, values) -> np.ndarray:
    """Bool per element: its region holds one tension within UNIFORM_RTOL (elements off the film: True)."""
    uniform = np.ones(len(regions), dtype=bool)
    film = np.flatnonzero(regions >= 0)
    if not film.size:
        return uniform
    order = film[np.argsort(regions[film], kind='stable')]
    starts = np.flatnonzero(np.r_[True, np.diff(regions[order]) != 0])
    low, high = (extreme.reduceat(values[order], starts, axis=0) for extreme in (np.minimum, np.maximum))
    spread = (high - low).max(axis=1)
    flat = spread <= UNIFORM_RTOL * np.maximum(np.abs(low), np.abs(high)).max(axis=1)
    uniform[order] = np.repeat(flat, np.diff(np.r_[starts, order.size]))
    return uniform


def _patches(corners, regions, elements, smallest) -> tuple:
    """(rows into elements, neighbour elements) of the patches: elements of one region that share a corner, with a
    second ring where fewer than `smallest` do."""
    import scipy.sparse
    keys = regions[elements].astype(np.int64)[:, None] * (int(corners.max()) + 1) + corners[elements]
    _, columns = np.unique(keys, return_inverse=True)
    rows = np.repeat(np.arange(elements.size), corners.shape[1])
    incidence = scipy.sparse.csr_matrix((np.ones(rows.size), (rows, columns.ravel())))
    first = (incidence @ incidence.T).tocsr()
    small = np.diff(first.indptr) < smallest
    first, second = first.tocoo(), (first[small] @ first).tocoo()
    keep = ~small[first.row]
    rows = np.concatenate([first.row[keep], np.flatnonzero(small)[second.row]])
    others = np.concatenate([first.col[keep], second.col])
    keep = rows != others
    return rows[keep], elements[others[keep]]


def _fit(rows, others, elements, samples, values) -> tuple:
    """(slopes (k, d, 3), curvatures (k, s, 3)) of the elements (k,) about their sample points."""
    dimension = samples.shape[1]
    count = elements.size
    offsets = samples[others] - samples[elements[rows]]
    squared = np.einsum('ma,ma->m', offsets, offsets)
    size = np.sqrt(np.bincount(rows, squared, count) / np.maximum(np.bincount(rows, minlength=count), 1))
    size[size == 0.0] = 1.0                      # no neighbour: a constant
    offsets = offsets / size[rows, None]
    root = np.sqrt((size[rows] ** 2 / squared) ** 2)[:, None]          # |d|^-2, squared by the normal equations
    basis = np.concatenate([offsets, _squares(offsets)], axis=1) * root
    differences = (values[others] - values[elements[rows]]) * root
    terms = basis.shape[1]
    matrix = np.empty((count, terms, terms))
    right = np.empty((count, terms, 3))
    for i in range(terms):
        for j in range(i, terms):
            matrix[:, i, j] = matrix[:, j, i] = np.bincount(rows, basis[:, i] * basis[:, j], count)
        for k in range(3):
            right[:, i, k] = np.bincount(rows, basis[:, i] * differences[:, k], count)
    scale = np.einsum('mii->m', matrix)
    matrix[:, range(terms), range(terms)] += np.where(scale > 0.0, RIDGE * scale, 1.0)[:, None]
    fitted = np.empty_like(right)
    for start in range(0, count, _CHUNK_PATCHES):
        chunk = slice(start, start + _CHUNK_PATCHES)
        fitted[chunk] = np.linalg.solve(matrix[chunk], right[chunk])
    return (fitted[:, :dimension] / size[:, None, None], fitted[:, dimension:] / size[:, None, None] ** 2)


def _through_nodes(nodes, values, origins) -> tuple:
    """(values (n, 3) at the origins, slopes (n, 2, 3), curvatures (n, 3, 3)) of the polynomials through the values (n,
    6, 3) at the P2 nodes (n, 6, 2)."""
    offsets = nodes - origins[:, None]
    size = np.sqrt(np.einsum('mka,mka->m', offsets, offsets) / 6.0)
    offsets = offsets / size[:, None, None]
    basis = np.concatenate([np.ones((*offsets.shape[:2], 1)), offsets, _squares(offsets)], axis=-1)
    fitted = np.empty_like(values)
    for start in range(0, len(nodes), _CHUNK_PATCHES):
        chunk = slice(start, start + _CHUNK_PATCHES)
        fitted[chunk] = np.linalg.solve(basis[chunk], values[chunk])
    return fitted[:, 0], fitted[:, 1:3] / size[:, None, None], fitted[:, 3:] / size[:, None, None] ** 2


def _reconstructed(corners, regions, origins, parts) -> TensionField:
    count, dimension = origins.shape
    none = np.zeros(0, dtype=np.int64)
    total = np.zeros((count, 3))
    slopes = np.zeros((count, dimension, 3))
    curvatures = np.zeros((count, dimension * (dimension + 1) // 2, 3))
    varying = np.zeros(count, dtype=bool)
    for samples, values in parts:
        total += values
        elements = np.flatnonzero(~_uniform(regions, values))
        if not elements.size:
            continue
        varying[elements] = True
        rows, others = _patches(corners, regions, elements, _MIN_PATCH[dimension])
        slope, curvature = _fit(rows, others, elements, samples, values)
        shift = (origins - samples)[elements]    # the polynomial about the sample point, written about the origin
        total[elements] += (np.einsum('ma,mak->mk', shift, slope) + np.einsum('ma,mak->mk', _squares(shift), curvature))
        gradient = np.empty_like(slope)
        if dimension == 1:
            gradient[:, 0] = 2.0 * shift[:, :1] * curvature[:, 0]
        else:
            gradient[:, 0] = 2.0 * shift[:, :1] * curvature[:, 0] + shift[:, 1:] * curvature[:, 1]
            gradient[:, 1] = shift[:, :1] * curvature[:, 1] + 2.0 * shift[:, 1:] * curvature[:, 2]
        slopes[elements] += slope + gradient
        curvatures[elements] += curvature
    return TensionField(varying, regions, none, none, total, origins, slopes, curvatures)


def _steps(field, pairs, middles) -> np.ndarray:
    """Bool per element pair of one region: a step of the tension lies between them (module header)."""
    steps = np.zeros(len(pairs), dtype=bool)
    rows = np.flatnonzero((field.regions[pairs[:, 0]] == field.regions[pairs[:, 1]]) & field.varying[pairs[:, 0]])
    if not rows.size:
        return steps
    first, second = pairs[rows].T
    points = middles[rows][:, None]
    difference = np.abs(field.values[first] - field.values[second]).max(axis=1)
    gap = np.abs(field.at(points, first) - field.at(points, second)).max(axis=(1, 2))
    largest = float(np.abs(field.values[field.varying]).max())
    steps[rows] = (difference > STEP_SIZE * largest) & (gap > STEP_GAP * difference)
    return steps


def _split_at_steps(corners, regions, origins, parts, pairs, middles) -> TensionField:
    """The reconstruction of the parts in regions that end at the steps of the tension (module header)."""
    field = _reconstructed(corners, regions, origins, parts)
    steps = _steps(field, pairs, middles)
    stepped = field.stepped
    if steps.any():
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        within = regions[pairs[:, 0]] == regions[pairs[:, 1]]

        def connected(kept):
            graph = scipy.sparse.csr_matrix((np.ones(np.count_nonzero(kept)), pairs[kept].T), shape=(len(regions),) * 2)
            return connected_components(graph, directed=False)[1]
        pieces = connected(within & ~steps)
        crumbs = np.bincount(pieces)[pieces] < SMALLEST_PIECE[origins.shape[1]]
        pieces = connected(within & (~steps | crumbs[pairs].any(axis=1)))
        parted = pieces[pairs[:, 0]] != pieces[pairs[:, 1]]
        if (parted & steps).any():
            stepped = np.unique(pairs[parted & steps])
            field = _reconstructed(corners, np.where(regions >= 0, pieces, -1), origins, parts)
            steps = _steps(field, pairs, middles)
    return replace(field, stepped=stepped, unresolved=np.unique(pairs[steps]))


def _with_balanced(field, balanced, pairs, middles) -> TensionField:
    """The field plus the polynomials through a stress in equilibrium at the P2 nodes: (nodes (n, 6, 2), values (n, 6, 3),
    unit normals (k, 2) of the inner edges). Its steps are real (the traction goes on across them), but elements whose
    tractions at their common edge differ by STEP_GAP of their difference do not resolve it."""
    nodes, values, normals = balanced
    film = np.flatnonzero(field.regions >= 0)
    at_origins, slopes, curvatures = _through_nodes(nodes[film], values[film], field.origins[film])
    parts = [np.array(part) for part in (field.values, field.slopes, field.curvatures)]
    for part, added in zip(parts, (at_origins, slopes, curvatures)):
        part[film] += added
    field = replace(field, varying=field.regions >= 0, values=parts[0], slopes=parts[1], curvatures=parts[2])
    rows = np.flatnonzero((field.regions[pairs] >= 0).all(axis=1) & (pairs[:, 1] >= 0))
    first, second = pairs[rows].T
    xx, yy, xy = (field.at(middles[rows][:, None], first) - field.at(middles[rows][:, None], second))[:, 0].T
    x, y = normals[rows].T
    gap = np.hypot(xx * x + xy * y, xy * x + yy * y)
    difference = np.abs(field.values[first] - field.values[second]).max(axis=1)
    rough = (difference > STEP_SIZE * np.abs(field.values[film]).max()) & (gap > STEP_GAP * difference)
    return replace(field, unresolved=np.union1d(field.unresolved, pairs[rows[rough]]))


def tension_field(corners, regions, origins, parts, pairs, middles, balanced=None):
    """TensionField of the parts [(sample points (n, d), values (n, 3) [N/m])] whose sum is the tension, or None when
    every region holds one constant tension. corners (n, d + 1) node ids, regions int (n,) (-1: no film), origins (n, d)
    element centres, pairs (k, 2) the elements on both sides of the inner edges (1D: nodes), middles (k, d) there.
    balanced: a further part, taken as it is (_with_balanced)."""
    regions = np.asarray(regions, dtype=np.int64)
    if balanced is not None:
        values = balanced[1]
        if _uniform(np.repeat(regions, values.shape[1]), values.reshape(-1, 3)).all():
            parts, balanced = [*parts, (origins, values.mean(axis=1))], None
    if balanced is None and all(_uniform(regions, values).all() for _, values in parts):
        return None
    pairs = np.asarray(pairs, dtype=np.int64)
    field = _split_at_steps(corners, regions, origins, parts, pairs, middles)
    return field if balanced is None else _with_balanced(field, balanced, pairs, middles)
