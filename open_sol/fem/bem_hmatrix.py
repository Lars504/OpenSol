"""Hierarchical (H-) matrix of the Laplace single-layer Galerkin matrix of fem.bem_laplace panels: a cluster tree of the
panel centroids (bounding-box bisection), the block tree (admissible far blocks, near leaf blocks), the near blocks as
the exact dense entries, the far blocks by partially pivoted adaptive cross approximation (ACA) run in lockstep over
batches of blocks and recompressed (QR + truncated SVD), the symmetric product, a block-Jacobi preconditioner
(Cholesky-factored diagonal leaf blocks) and a simultaneous preconditioned CG of several right-hand sides; and the
potential / field sums of panel charges at many points through a cluster tree of the points (point_sums_hmatrix);
host numpy only (no scipy)."""
# Ordering: every array here is in the cluster order (`ClusterTree.order`: position p holds panel order[p]); a cluster
# is the contiguous range [start, stop) of it, so two disjoint clusters lie one wholly after the other.
# Lower convention (as bem_laplace.galerkin_lower): an entry (i, j), i > j in cluster order, takes panel i as the target
# (the outer rule of the near tiers); a block is stored once with its LATER cluster as the rows and mirrored by its
# transpose, the diagonal leaf blocks are symmetrised from their lower triangles. The operator is exactly symmetric
# (CG needs it) and its near blocks equal the dense matrix (in cluster order) to rounding.
# Admissibility: min(diam I, diam J) <= ETA dist(I, J) on the boxes of the panels' corners (not only the centroids);
# image panels (grounded / mirror planes, several on different axes) need no test of their own: |x - P y| >= |x - y| for
# x, y on one side of the plane, for boxes too (panels crossing a plane are the caller's to refuse).
# ACA (Bebendorf): residual row of the pivot row -> column pivot j* = argmax |r|, v = r / r_j*, residual column u at
# j*, next pivot row = argmax |u| over unused rows; stop when |u| |v| <= tolerance |S_k|_F (the running Frobenius norm
# of the approximation, updated by its cross terms), when the pivot is 0, or at rank min(|I|, |J|) (then exact). The
# rows and columns are bem_laplace.galerkin_entries (the dense tiers, images and 2D shift included: no cheaper point
# rule). Lockstep: every active block of a batch takes its k-th step in the same vectorised call (ragged segments),
# so the Python loop runs over the rank only, not over blocks or entries.
# Recompression (_recompressed): after a batch's ACA each block U V^T (rank k) is cut to the smallest rank r whose
# dropped singular values have a Frobenius norm <= tolerance x the block's: R_U, R_V of QR(U), QR(V) (numpy mode 'r'
# on zero-padded stacks of the batch's blocks of equal k), the SVD R_U R_V^T = W S Z^T, then U' = U R_V^T Z_r S_r^-1/2
# and V' = V R_U^T W_r S_r^-1/2 (= Q_U W_r S_r^1/2 and Q_V Z_r S_r^1/2 without forming Q; valid for rank-deficient
# factors too). It adds at most the tolerance to the ACA error; the rank model (aca_rank_model) does not count it.
# Storage: per cluster C one matrix W_C (|C|, K_C) of the factors of every far block it belongs to (U at its row
# cluster, V at its column cluster); the product is t_C = W_C^T x_C for every C, then y_C += W_C t[partner_C] (each
# factor column's partner is the same block's factor at the other cluster): both halves of A_IJ = U V^T and
# A_JI = V U^T from one stored pair.
# Point sums (point_sums_hmatrix): a ClusterTree of the points (point_cluster_tree: boxes of the points themselves,
# coincident points stay one leaf), the cross block tree against the panels' tree (cross_blocks: admissible pairs need
# a positive box distance, a point cluster may be a single point), near leaf pairs by the exact point entries
# (bem_laplace.point_entries: the tiers of point_sums, images included), far pairs by ONE lockstep ACA of the stacked
# rows (potential, field components) per point (d + 1 rows: the row space in y is shared, so the stacked rank is about
# the potential's; a pivot column evaluates each (point, panel) pair once for all its rows), the field rows weighted by
# the distance of the blocks' box centres (field x distance ~ potential, so one relative tolerance holds for both),
# applied to the density at once (no factors kept, no recompression). Planar 2D unless the image signs cancel (a
# grounded plane): the kernel is shifted to ln(r / R0) per set (R0 of bem_laplace.log_capacity_radius: O(1) around the
# conductors, where ln r alone can be a large constant that the relative ACA tolerance would measure against) and the
# shift's sum taken off again.
# Axisymmetric ring panels (bem_laplace module header): everything above on the meridional (r, z) coordinates (the ring
# kernel is smooth off coincident meridional points, the axis included), the entries from the same generators; no
# shift (the kernel decays like 1 / r); aca_rank_model / near_leaf_count take dimensions 2 (curves in the half-plane).
import math
from dataclasses import dataclass

import numpy as np

from .bem_laplace import (CHUNK_VALUES, LaplacePanels, galerkin_entries, log_capacity_radius, point_entries,
                          signed_images)

LEAF_SIZE = 48              # panels per leaf cluster at most
ETA = 1.5                   # admissibility min(diam) <= ETA x distance
ACA_BATCH_VALUES = 200_000  # rows + columns of the far blocks of one lockstep ACA batch (a larger block runs alone)
ACA_INITIAL_RANK = 16       # rank capacity of a batch's factor arrays (doubled when full)
CG_TOLERANCE_FACTOR = 0.1   # CG relative residual = this x the ACA tolerance
CG_MAX_ITERATIONS = 2000


@dataclass(frozen=True, eq=False)
class ClusterTree:
    """Clusters of panels or points (module comment): order (n,) item per cluster-order position, start / stop (c,)
    ranges, children (c, 2) (-1 for a leaf), low / high (c, d) boxes of the panels' corners (of the points), leaves
    (l,) leaf ids by start."""
    order: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    children: np.ndarray
    low: np.ndarray
    high: np.ndarray
    leaves: np.ndarray

    @property
    def count(self) -> int:
        return int(self.order.size)


@dataclass(frozen=True, eq=False)
class BlockTree:
    """Blocks of a ClusterTree: far_rows / far_columns (b,) admissible cluster pairs and near_rows / near_columns (m,)
    leaf pairs (incl. the diagonal ones), rows the later cluster (module comment)."""
    tree: ClusterTree
    eta: float
    far_rows: np.ndarray
    far_columns: np.ndarray
    near_rows: np.ndarray
    near_columns: np.ndarray

    def _sizes(self, clusters) -> np.ndarray:
        return self.tree.stop[clusters] - self.tree.start[clusters]

    @property
    def near_values(self) -> int:
        """float64 values of the stored near blocks (each off-diagonal leaf pair once, the diagonal ones whole)."""
        return int(np.sum(self._sizes(self.near_rows) * self._sizes(self.near_columns)))

    @property
    def far_extent(self) -> int:
        """sum of |I| + |J| over the far blocks: the stored far values per unit of rank."""
        return int(np.sum(self._sizes(self.far_rows) + self._sizes(self.far_columns)))

    @property
    def leaf_width(self) -> int:
        """panels of the largest leaf (the padded diagonal block size)."""
        return int(np.max(self._sizes(self.tree.leaves)))


def _bisection_tree(centroid, item_low, item_high, leaf_size, coincident) -> ClusterTree:
    """ClusterTree of items with centroids (n, d) and boxes item_low / item_high (n, d): a cluster of more than
    leaf_size items splits at the middle of its centroids' bounding box across its longest side (the median when that
    leaves a side empty); items sharing one centroid: ValueError (coincident None) or one leaf (coincident 'leaf')."""
    leaf_size = int(leaf_size)
    if leaf_size < 1:
        raise ValueError(f'leaf_size must be >= 1, got {leaf_size}')
    n = int(centroid.shape[0])
    if n < 1:
        raise ValueError('a cluster tree needs at least one item')
    order = np.arange(n, dtype=np.int64)
    start, stop, children = [0], [n], [[-1, -1]]
    index = 0
    while index < len(start):
        low, high = start[index], stop[index]
        if high - low > leaf_size:
            members = order[low:high]
            points = centroid[members]
            extent = points.max(axis=0) - points.min(axis=0)
            axis = int(np.argmax(extent))
            if extent[axis] > 0.0:
                coordinate = points[:, axis]
                left = coordinate <= 0.5 * (coordinate.min() + coordinate.max())
                count = int(left.sum())
                if count in (0, high - low):
                    left = np.zeros(high - low, dtype=bool)
                    left[np.argsort(coordinate, kind='stable')[:(high - low) // 2]] = True
                    count = int(left.sum())
                order[low:high] = np.concatenate([members[left], members[~left]])
                children[index] = [len(start), len(start) + 1]
                start += [low, low + count]
                stop += [low + count, high]
                children += [[-1, -1], [-1, -1]]
            elif coincident != 'leaf':
                raise ValueError(f'{high - low} panels share one centroid: coincident panels')
        index += 1
    start, stop = np.array(start, dtype=np.int64), np.array(stop, dtype=np.int64)
    children = np.array(children, dtype=np.int64)
    leaves = np.flatnonzero(children[:, 0] < 0)
    leaves = leaves[np.argsort(start[leaves], kind='stable')]
    if not (start[leaves[0]] == 0 and np.all(start[leaves[1:]] == stop[leaves[:-1]]) and stop[leaves[-1]] == n):
        raise RuntimeError('cluster tree: the leaves do not tile the items')
    item_low, item_high = item_low[order], item_high[order]
    dimensions = centroid.shape[1]
    low = np.empty((start.size, dimensions))
    high = np.empty((start.size, dimensions))
    low[leaves] = np.minimum.reduceat(item_low, start[leaves], axis=0)
    high[leaves] = np.maximum.reduceat(item_high, start[leaves], axis=0)
    for cluster in range(start.size - 1, -1, -1):   # children are numbered after their parent
        first, second = children[cluster]
        if first >= 0:
            low[cluster] = np.minimum(low[first], low[second])
            high[cluster] = np.maximum(high[first], high[second])
    return ClusterTree(order, start, stop, children, low, high, leaves)


def cluster_tree(panels, leaf_size=LEAF_SIZE) -> ClusterTree:
    """ClusterTree of the panel centroids (boxes of the panels' corners; _bisection_tree); ValueError when more than
    leaf_size panels share one centroid."""
    return _bisection_tree(panels.centroid, panels.corners.min(axis=1), panels.corners.max(axis=1), leaf_size, None)


def point_cluster_tree(points, leaf_size=LEAF_SIZE) -> ClusterTree:
    """ClusterTree of points (p, d) (their own boxes; coincident points stay one leaf, which may then hold more than
    leaf_size points)."""
    points = np.ascontiguousarray(points, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError(f'points must have shape (p, d), got {points.shape}')
    return _bisection_tree(points, points, points, leaf_size, 'leaf')


def block_tree(tree, eta=ETA) -> BlockTree:
    """BlockTree of a ClusterTree from (root, root), one frontier of cluster pairs at a time: an admissible pair is a
    far block, a pair of leaves a near block, else a diagonal pair (C, C) splits into (c1, c1), (c2, c2), (c1, c2)
    and an off-diagonal pair into the pairs of the children of its non-leaf clusters."""
    eta = float(eta)
    if not eta > 0.0:
        raise ValueError(f'eta must be > 0, got {eta}')
    first, second = tree.children[:, 0], tree.children[:, 1]
    diameter = np.sqrt(np.sum((tree.high - tree.low) ** 2, axis=1))
    a = np.zeros(1, dtype=np.int64)
    b = np.zeros(1, dtype=np.int64)
    far_a, far_b, near_a, near_b = [], [], [], []
    while a.size:
        same = a == b
        gap = np.maximum(0.0, np.maximum(tree.low[a] - tree.high[b], tree.low[b] - tree.high[a]))
        distance = np.sqrt(np.sum(gap * gap, axis=1))
        admissible = ~same & (np.minimum(diameter[a], diameter[b]) <= eta * distance)
        far_a.append(a[admissible])
        far_b.append(b[admissible])
        leaf_a, leaf_b = first[a] < 0, first[b] < 0
        near = ~admissible & leaf_a & leaf_b
        near_a.append(a[near])
        near_b.append(b[near])
        split = ~admissible & ~near
        diagonal = a[split & same]
        off = split & ~same
        oa, ob = a[off], b[off]
        a1 = np.where(leaf_a[off], oa, first[oa])
        a2 = np.where(leaf_a[off], -1, second[oa])
        b1 = np.where(leaf_b[off], ob, first[ob])
        b2 = np.where(leaf_b[off], -1, second[ob])
        pairs_a = [first[diagonal], second[diagonal], first[diagonal], a1]
        pairs_b = [first[diagonal], second[diagonal], second[diagonal], b1]
        for left, right in ((a1, b2), (a2, b1), (a2, b2)):
            keep = (left >= 0) & (right >= 0)
            pairs_a.append(left[keep])
            pairs_b.append(right[keep])
        a, b = np.concatenate(pairs_a), np.concatenate(pairs_b)

    def oriented(rows, columns):
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        later = tree.start[rows] >= tree.start[columns]
        return np.where(later, rows, columns), np.where(later, columns, rows)
    far_rows, far_columns = oriented(far_a, far_b)
    near_rows, near_columns = oriented(near_a, near_b)
    return BlockTree(tree, eta, far_rows, far_columns, near_rows, near_columns)


def cross_blocks(targets, sources, eta=ETA) -> tuple:
    """(far_rows, far_columns, near_rows, near_columns) of a target ClusterTree (rows) against a source ClusterTree
    (columns), one frontier of cluster pairs at a time from (root, root): a pair at a positive box distance with
    min(diameters) <= eta x distance is far, a pair of leaves near, else the pairs of the children of its non-leaf
    clusters."""
    eta = float(eta)
    if not eta > 0.0:
        raise ValueError(f'eta must be > 0, got {eta}')
    if targets.low.shape[1] != sources.low.shape[1]:
        raise ValueError(f'{targets.low.shape[1]}D targets against {sources.low.shape[1]}D sources')
    target_first, target_second = targets.children[:, 0], targets.children[:, 1]
    source_first, source_second = sources.children[:, 0], sources.children[:, 1]
    target_diameter = np.sqrt(np.sum((targets.high - targets.low) ** 2, axis=1))
    source_diameter = np.sqrt(np.sum((sources.high - sources.low) ** 2, axis=1))
    a = np.zeros(1, dtype=np.int64)
    b = np.zeros(1, dtype=np.int64)
    far_a, far_b, near_a, near_b = [], [], [], []
    while a.size:
        gap = np.maximum(0.0, np.maximum(targets.low[a] - sources.high[b], sources.low[b] - targets.high[a]))
        distance = np.sqrt(np.sum(gap * gap, axis=1))
        admissible = (distance > 0.0) & (np.minimum(target_diameter[a], source_diameter[b]) <= eta * distance)
        far_a.append(a[admissible])
        far_b.append(b[admissible])
        leaf_a, leaf_b = target_first[a] < 0, source_first[b] < 0
        near = ~admissible & leaf_a & leaf_b
        near_a.append(a[near])
        near_b.append(b[near])
        split = ~admissible & ~near
        sa, sb = a[split], b[split]
        keep_a, keep_b = leaf_a[split], leaf_b[split]
        a1 = np.where(keep_a, sa, target_first[sa])
        a2 = np.where(keep_a, -1, target_second[sa])
        b1 = np.where(keep_b, sb, source_first[sb])
        b2 = np.where(keep_b, -1, source_second[sb])
        pairs_a, pairs_b = [a1], [b1]
        for left, right in ((a1, b2), (a2, b1), (a2, b2)):
            keep = (left >= 0) & (right >= 0)
            pairs_a.append(left[keep])
            pairs_b.append(right[keep])
        a, b = np.concatenate(pairs_a), np.concatenate(pairs_b)
    return np.concatenate(far_a), np.concatenate(far_b), np.concatenate(near_a), np.concatenate(near_b)


def aca_rank_model(dimensions, tolerance, eta=ETA) -> int:
    """A priori ACA rank of an admissible block (estimators, host-memory check; uncalibrated): the expansion order p
    with (eta / (2 + eta))^p = tolerance (two clusters of diameter D at distance D / eta: radius ratio eta / (2 + eta)),
    p terms per direction of the panel manifold (2 in 3D, 1 in planar 2D). The ACA rank: the stored rank after
    recompression (HMatrix statistics 'max_rank' / 'aca_max_rank') is typically 30-50 % lower; not modelled (no
    principled factor), so the far-memory estimates stay upper estimates."""
    ratio = float(eta) / (2.0 + float(eta))
    order = math.ceil(math.log(1.0 / float(tolerance)) / math.log(1.0 / ratio))
    return (int(dimensions) - 1) * max(order, 1)


def near_leaf_count(dimensions, eta=ETA) -> float:
    """Leaves within D / eta of a leaf of diameter D, itself included (estimators; uncalibrated): 3D a disc of radius
    D (1 + 1 / eta) on the surface over the leaf's area D^2 / 2; planar 2D a curve stretch of 2 D (1 + 1 / eta) over
    the leaf's length D. Also the far partners of a cluster per tree level (the parent's near partners split in four,
    less its own near ones)."""
    reach = 1.0 + 1.0 / float(eta)
    return 2.0 * math.pi * reach * reach if int(dimensions) == 3 else 2.0 * reach


def values_per_panel(dimensions, panels, tolerance, eta=ETA, leaf_size=LEAF_SIZE) -> dict:
    """Stored float64 values per panel by part (estimators; uncalibrated): 'near' the off-diagonal near blocks (half
    of the near leaves, each pair stored once), 'diagonal' the padded diagonal leaf blocks and their block-Jacobi
    inverses (bisection leaves hold leaf_size / 2 on average, padded to leaf_size), 'far' the ACA factors (near_leaf_count
    partners per level x aca_rank_model x log2(panels / leaf_size) levels); each part at most the dense row."""
    panels = max(float(panels), 1.0)
    near_leaves = near_leaf_count(dimensions, eta)
    levels = max(math.log2(panels / leaf_size), 0.0)
    return {'near': min(0.5 * (near_leaves - 1.0) * leaf_size, panels),
            'diagonal': min(4.0 * leaf_size, 2.0 * panels),
            'far': min(near_leaves * aca_rank_model(dimensions, tolerance, eta) * levels, panels)}


# ---- lockstep ACA ----
def _segments(lengths) -> tuple:
    """(segment id per flat entry, position inside its segment, segment starts) of ragged segments (lengths > 0)."""
    starts = np.zeros(lengths.size, dtype=np.int64)
    np.cumsum(lengths[:-1], out=starts[1:])
    segment = np.repeat(np.arange(lengths.size), lengths)
    return segment, np.arange(segment.size) - starts[segment], starts


def _segment_argmax(values, starts, segment) -> np.ndarray:
    """Flat index of the first largest value of every segment (values finite)."""
    peaks = np.maximum.reduceat(values, starts)
    hits = np.flatnonzero(values == peaks[segment])
    owner = segment[hits]
    first = np.ones(hits.size, dtype=bool)
    first[1:] = owner[1:] != owner[:-1]
    return hits[first]


def _widened(array, columns):
    out = np.zeros((array.shape[0], columns))
    out[:, :array.shape[1]] = array
    return out


def _aca_lockstep(entries, row_start, height, column_start, width, tolerance, first_pivot=None) -> tuple:
    """(u (sum height, K), v (sum width, K), rank (b,), row_offset (b,), column_offset (b,)) of b far blocks (rows
    row_start + [0, height), columns column_start + [0, width) of the entries(rows, columns, block) matrix, block the
    index into these arrays): A ~ u[block rows, :rank] v[block columns, :rank]^T by partially pivoted ACA from the
    rows first_pivot (b,) within the blocks (None: the middle ones), every block's k-th step in one vectorised call
    (module comment). Columns from a block's rank on are 0 or pair with a zero column, so u v^T over all K columns is
    the approximation too."""
    row_offset = np.concatenate([[0], np.cumsum(height)[:-1]]).astype(np.int64)
    column_offset = np.concatenate([[0], np.cumsum(width)[:-1]]).astype(np.int64)
    full = np.minimum(height, width)
    capacity = int(min(ACA_INITIAL_RANK, full.max()))
    u = np.zeros((int(height.sum()), capacity))
    v = np.zeros((int(width.sum()), capacity))
    used = np.zeros(u.shape[0], dtype=bool)
    rank = np.zeros(height.size, dtype=np.int64)
    norm2 = np.zeros(height.size)
    pivot = height // 2 if first_pivot is None else np.array(first_pivot, dtype=np.int64)
    active = np.arange(height.size)
    tolerance2 = float(tolerance) ** 2
    step = 0
    while active.size:
        if step == capacity:
            capacity = int(min(2 * capacity, full[active].max()))
            u, v = _widened(u, capacity), _widened(v, capacity)
        heights, widths = height[active], width[active]
        row_segment, row_within, row_starts = _segments(heights)
        column_segment, column_within, column_starts = _segments(widths)
        pivot_rows = row_offset[active] + pivot[active]
        used[pivot_rows] = True
        column_flat = column_offset[active][column_segment] + column_within
        residual_row = entries(np.repeat(row_start[active] + pivot[active], widths),
                               column_start[active][column_segment] + column_within, active[column_segment])
        if step:
            residual_row -= np.einsum('ek,ek->e', u[pivot_rows, :step][column_segment], v[column_flat, :step])
        pivot_flat = _segment_argmax(np.abs(residual_row), column_starts, column_segment)
        pivot_value = residual_row[pivot_flat]
        live = pivot_value != 0.0
        pivot_column = column_within[pivot_flat]
        residual_row /= np.where(live, pivot_value, 1.0)[column_segment]
        row_flat = row_offset[active][row_segment] + row_within
        residual_column = entries(row_start[active][row_segment] + row_within,
                                  np.repeat(column_start[active] + pivot_column, heights), active[row_segment])
        if step:
            residual_column -= np.einsum('ek,ek->e', u[row_flat, :step],
                                         v[column_offset[active] + pivot_column, :step][row_segment])
        u[row_flat, step] = residual_column
        v[column_flat, step] = residual_row
        uu = np.add.reduceat(residual_column * residual_column, row_starts)
        vv = np.add.reduceat(residual_row * residual_row, column_starts)
        update = uu * vv
        if step:
            update += 2.0 * np.sum(np.add.reduceat(u[row_flat, :step] * residual_column[:, None], row_starts, axis=0)
                                   * np.add.reduceat(v[column_flat, :step] * residual_row[:, None], column_starts,
                                                     axis=0), axis=1)
        norm2[active] += update
        rank[active] = np.where(live, step + 1, step)
        done = ~live | (uu * vv <= tolerance2 * norm2[active]) | (rank[active] >= full[active])
        score = np.abs(residual_column)
        score[used[row_flat]] = -1.0
        pivot[active] = row_within[_segment_argmax(score, row_starts, row_segment)]
        active = active[~done]
        step += 1
    return u, v, rank, row_offset, column_offset


def _extent_batches(extent):
    """Index arrays of lockstep batches of blocks (sorted by extent, the rows + columns of a block): at most
    ACA_BATCH_VALUES rows + columns per batch, a larger block alone."""
    order = np.argsort(extent, kind='stable')
    cumulative = np.cumsum(extent[order])
    low = 0
    while low < order.size:
        before = int(cumulative[low - 1]) if low else 0
        high = max(low + 1, int(np.searchsorted(cumulative, before + ACA_BATCH_VALUES, side='right')))
        yield order[low:high]
        low = high


def _padded(flat, offset, size, rank) -> np.ndarray:
    """(g, max size, rank) stack of the blocks flat[offset[i]:offset[i] + size[i], :rank], zero-padded rows."""
    within = np.arange(int(size.max()))
    index = np.minimum(offset[:, None] + within[None, :], flat.shape[0] - 1)
    return np.where((within[None, :] < size[:, None])[:, :, None], flat[index, :rank], 0.0)


def _recompressed(u, v, rank, row_offset, height, column_offset, width, tolerance) -> list:
    """[(U (height, r), V (width, r))] of _aca_lockstep factors cut to the smallest rank r whose dropped singular values
    have a Frobenius norm <= tolerance x the block's (module comment), batched over the blocks of equal ACA rank and
    equal power-of-two size classes of rows and columns (padding below 2x)."""
    out = [None] * rank.size
    tolerance = float(tolerance)
    classes = (rank * 64 + np.ceil(np.log2(height)).astype(np.int64)) * 64 + np.ceil(np.log2(width)).astype(np.int64)
    for key in np.unique(classes):
        group = np.flatnonzero(classes == key)
        k = int(rank[group[0]])
        if k <= 1:
            for index in group:
                out[index] = (u[row_offset[index]:row_offset[index] + height[index], :k].copy(),
                              v[column_offset[index]:column_offset[index] + width[index], :k].copy())
            continue
        left = _padded(u, row_offset[group], height[group], k)            # (g, m, k)
        right = _padded(v, column_offset[group], width[group], k)         # (g, n, k)
        r_left = np.linalg.qr(left, mode='r')                              # (g, k, k): left = Q R
        r_right = np.linalg.qr(right, mode='r')
        w, singular, zt = np.linalg.svd(r_left @ np.swapaxes(r_right, 1, 2))
        tail = np.sqrt(np.cumsum(singular[:, ::-1] ** 2, axis=1))[:, ::-1]   # tail[:, i] = |singular[:, i:]|
        keep = np.sum(tail > tolerance * tail[:, :1], axis=1)
        kept = (np.arange(k)[None, :] < keep[:, None]) & (singular > 0.0)
        root = np.where(kept, 1.0 / np.sqrt(np.where(kept, singular, 1.0)), 0.0)[:, None, :]
        new_left = left @ (np.swapaxes(r_right, 1, 2) @ (np.swapaxes(zt, 1, 2) * root))
        new_right = right @ (np.swapaxes(r_left, 1, 2) @ (w * root))
        del left, right
        for slot, index in enumerate(group):
            r = int(keep[slot])
            out[index] = (new_left[slot, :height[index], :r].copy(), new_right[slot, :width[index], :r].copy())
    return out


# ---- the H-matrix ----
class HMatrix:
    """H-matrix of A = scale (I + images) + shift a a^T (bem_laplace.galerkin_entries) on a BlockTree (module comment):
    products and the solve take and return arrays in the PANEL order. tolerance: the ACA relative tolerance per far
    block. counts (dict, updated): listed pairs per tier of every generated entry. ValueError when a diagonal leaf
    block is not positive definite or an entry is not finite."""

    def __init__(self, panels, blocks, *, scale, image=None, shift=0.0, tolerance, counts=None):
        tolerance = float(tolerance)
        if not 0.0 < tolerance < 1.0:
            raise ValueError(f'ACA tolerance must lie in (0, 1), got {tolerance!r}')
        tree = blocks.tree
        if tree.count != panels.count:
            raise ValueError(f'block tree of {tree.count:,} panels for {panels.count:,} panels')
        self.tree, self.blocks, self.tolerance = tree, blocks, tolerance
        self.order = tree.order
        self.count = panels.count
        ordered = _reordered(panels, self.order)
        ordered_image = _reordered_images(signed_images(panels, image), self.order)
        counts = {} if counts is None else counts

        def entries(rows, columns, block=None):
            values = galerkin_entries(ordered, rows, columns, scale=scale, image=ordered_image, shift=shift,
                                      counts=counts)
            if not np.all(np.isfinite(values)):
                raise ValueError('the single-layer H-matrix has non-finite entries: coincident panels')
            return values
        self._near_blocks(entries)
        self._far_blocks(entries)
        self._preconditioner()

    # --- assembly -------------------------------------------------------------
    def _near_blocks(self, entries) -> None:
        """Diagonal leaf blocks (padded stack, symmetrised lower triangles) and per row leaf its off-diagonal near
        blocks side by side (columns: the earlier near leaves)."""
        tree, blocks = self.tree, self.blocks
        leaves = tree.leaves
        width = blocks.leaf_width
        position = np.full(tree.start.size, -1, dtype=np.int64)
        position[leaves] = np.arange(leaves.size)
        self.leaf_index = np.full((leaves.size, width), self.count, dtype=np.int64)
        self.diagonal = np.zeros((leaves.size, width, width))
        off = blocks.near_rows != blocks.near_columns
        order = np.lexsort((tree.start[blocks.near_columns[off]], position[blocks.near_rows[off]]))
        partner_rows, partner_columns = blocks.near_rows[off][order], blocks.near_columns[off][order]
        bounds = np.searchsorted(position[partner_rows], np.arange(leaves.size + 1))
        self.near = []
        for slot, leaf in enumerate(leaves):
            low, high = int(tree.start[leaf]), int(tree.stop[leaf])
            size = high - low
            partners = partner_columns[bounds[slot]:bounds[slot + 1]]
            gather = np.concatenate([np.arange(tree.start[c], tree.stop[c]) for c in partners]
                                    + [np.arange(low, high)])
            block = entries(np.repeat(np.arange(low, high), gather.size), np.tile(gather, size))
            block = block.reshape(size, gather.size)
            lower = np.tril(block[:, -size:])
            self.diagonal[slot, :size, :size] = lower + np.tril(lower, -1).T
            self.leaf_index[slot, :size] = np.arange(low, high)
            if partners.size:
                self.near.append((low, high, gather[:-size], np.ascontiguousarray(block[:, :-size])))
        self.valid = (self.leaf_index < self.count).reshape(-1)
        self.near_values = int(sum(item[3].size for item in self.near) + self.diagonal.size)

    def _far_blocks(self, entries) -> None:
        """ACA of every far block in lockstep batches of ACA_BATCH_VALUES rows + columns (blocks sorted by size), each
        batch recompressed, then one factor matrix per cluster and the partner positions (module comment)."""
        tree, blocks = self.tree, self.blocks
        rows, columns = blocks.far_rows, blocks.far_columns
        row_size = tree.stop[rows] - tree.start[rows]
        column_size = tree.stop[columns] - tree.start[columns]
        factors = [None] * rows.size
        aca_ranks = np.zeros(rows.size, dtype=np.int64)
        for batch in _extent_batches(row_size + column_size):
            u, v, rank, row_offset, column_offset = _aca_lockstep(
                entries, tree.start[rows[batch]], row_size[batch], tree.start[columns[batch]], column_size[batch],
                self.tolerance)
            aca_ranks[batch] = rank
            pairs = _recompressed(u, v, rank, row_offset, row_size[batch], column_offset, column_size[batch],
                                  self.tolerance)
            del u, v
            for index, pair in zip(batch, pairs):
                factors[index] = list(pair)
        ranks = np.array([pair[0].shape[1] for pair in factors], dtype=np.int64)
        self.far_blocks = int(rows.size)
        self.aca_max_rank = int(aca_ranks.max()) if aca_ranks.size else 0
        self.aca_far_values = int(np.sum(aca_ranks * (row_size + column_size)))
        self.max_rank = int(ranks.max()) if ranks.size else 0
        self.mean_rank = float(ranks.mean()) if ranks.size else 0.0
        # positions of each block's two factors in their clusters' matrices (side 0: U at the row cluster)
        members = {}
        for index in np.flatnonzero(ranks > 0):
            members.setdefault(int(rows[index]), []).append((int(index), 0))
            members.setdefault(int(columns[index]), []).append((int(index), 1))
        clusters = sorted(members, key=lambda cluster: int(tree.start[cluster]))
        place, width = {}, {}
        for cluster in clusters:
            filled = 0
            for index, side in members[cluster]:
                place[index, side] = filled
                filled += int(ranks[index])
            width[cluster] = filled
        offset, total = {}, 0
        for cluster in clusters:
            offset[cluster] = total
            total += width[cluster]
        self.total_rank = total
        self.far = []
        self.far_values = 0
        for cluster in clusters:
            parts, partner = [], []
            for index, side in members[cluster]:
                parts.append(factors[index][side])
                factors[index][side] = None   # copied into the cluster's matrix below
                other = int(columns[index]) if side == 0 else int(rows[index])
                start = offset[other] + place[index, 1 - side]
                partner.append(np.arange(start, start + int(ranks[index])))
            matrix = np.hstack(parts)
            del parts
            self.far.append((int(tree.start[cluster]), int(tree.stop[cluster]), offset[cluster],
                             matrix, np.concatenate(partner)))
            self.far_values += matrix.size
        del factors

    def _preconditioner(self) -> None:
        """Block-Jacobi: the inverses of the diagonal leaf blocks, Cholesky L L^T per block (batched; padding on an
        identity), inverse L^-T L^-1 stacked for one batched product per application."""
        idle = (self.leaf_index == self.count).astype(np.float64)
        padded = self.diagonal.copy()
        diagonal = np.arange(padded.shape[1])
        padded[:, diagonal, diagonal] += idle
        try:
            factor = np.linalg.cholesky(padded)
        except np.linalg.LinAlgError:
            raise ValueError('the single-layer matrix is not positive definite (a diagonal leaf block): overlapping or '
                             'touching panels of different conductors, or a conductor crossing the ground plane') from None
        del padded
        inverse = np.linalg.inv(factor)
        del factor
        self.inverse = np.matmul(np.swapaxes(inverse, 1, 2), inverse)

    # --- products ----------------------------------------------------------------
    @property
    def nbytes(self) -> int:
        """Bytes of the stored blocks, the preconditioner and the index arrays."""
        far = sum(item[3].nbytes + item[4].nbytes for item in self.far)
        near = sum(item[2].nbytes + item[3].nbytes for item in self.near)
        return int(far + near + self.diagonal.nbytes + self.inverse.nbytes + self.leaf_index.nbytes
                   + self.order.nbytes)

    def _leaf_product(self, stack, x) -> np.ndarray:
        """(n, k) of the padded leaf stack (l, m, m) times x (n, k) in cluster order."""
        extended = np.concatenate([x, np.zeros((1, x.shape[1]))])
        return np.matmul(stack, extended[self.leaf_index]).reshape(-1, x.shape[1])[self.valid]

    def _product(self, x) -> np.ndarray:
        """A x of x (n, k) in cluster order."""
        y = self._leaf_product(self.diagonal, x)
        for low, high, gather, block in self.near:
            y[low:high] += block @ x[gather]
            y[gather] += block.T @ x[low:high]
        if self.far:
            t = np.empty((self.total_rank, x.shape[1]))
            for low, high, offset, matrix, _ in self.far:
                t[offset:offset + matrix.shape[1]] = matrix.T @ x[low:high]
            for low, high, _, matrix, partner in self.far:
                y[low:high] += matrix @ t[partner]
        return y

    def matvec(self, x) -> np.ndarray:
        """A x of x (n,) or (n, k) in panel order."""
        x = np.asarray(x, dtype=np.float64)
        flat = x.ndim == 1
        x = x.reshape(self.count, -1)
        out = np.empty_like(x)
        out[self.order] = self._product(x[self.order])
        return out[:, 0] if flat else out

    def solve(self, rhs, *, tolerance=None, max_iterations=CG_MAX_ITERATIONS, record=None) -> tuple:
        """(A^-1 rhs (n, k) in panel order, iterations) by simultaneous preconditioned CG of the k columns (one block
        product and one block-Jacobi application for all columns per iteration, step sizes per column) to the
        relative residual `tolerance` (default CG_TOLERANCE_FACTOR x the ACA tolerance); record(iteration, largest
        relative residual) after each iteration. ValueError when the operator is not positive definite on a search
        direction or a column has not converged after max_iterations."""
        tolerance = CG_TOLERANCE_FACTOR * self.tolerance if tolerance is None else float(tolerance)
        b = np.asarray(rhs, dtype=np.float64).reshape(self.count, -1)[self.order]
        size = np.sqrt(np.sum(b * b, axis=0))
        x = np.zeros_like(b)
        residual = b.copy()
        active = size > 0.0
        scale = np.where(active, size, 1.0)
        z = self._leaf_product(self.inverse, residual)
        direction = z.copy()
        rz = np.sum(residual * z, axis=0)
        iteration = 0
        worst = 1.0
        while active.any():
            if iteration >= int(max_iterations):
                raise ValueError(f'the H-matrix CG did not converge in {iteration} iterations (relative residual '
                                 f'{worst:.3g} > {tolerance:.3g}): lower the ACA tolerance or use the dense method')
            iteration += 1
            product = self._product(direction)
            curvature = np.sum(direction * product, axis=0)
            if np.any(curvature[active] <= 0.0):
                raise ValueError('the single-layer H-matrix is not positive definite on a CG direction: touching '
                                 'panels of different conductors, a conductor crossing the ground plane, or a too '
                                 'loose ACA tolerance')
            alpha = np.where(active, rz / np.where(active, curvature, 1.0), 0.0)
            x += alpha * direction
            residual -= alpha * product
            relative = np.sqrt(np.sum(residual * residual, axis=0)) / scale
            worst = float(np.max(np.where(active, relative, 0.0)))
            if record is not None:
                record(iteration, worst)
            active &= relative > tolerance
            if not active.any():
                break
            z = self._leaf_product(self.inverse, residual)
            rz_next = np.sum(residual * z, axis=0)
            beta = np.where(active, rz_next / np.where(rz != 0.0, rz, 1.0), 0.0)
            direction = z + beta * direction
            rz = rz_next
        out = np.empty_like(x)
        out[self.order] = x
        return out, iteration

    def statistics(self) -> dict:
        """Counts of the assembled H-matrix (work counters): far_values / max_rank / mean_rank of the stored
        (recompressed) factors, aca_far_values / aca_max_rank of the ACA factors before recompression."""
        return {'leaves': int(self.tree.leaves.size), 'near_values': self.near_values, 'far_blocks': self.far_blocks,
                'far_values': int(self.far_values), 'max_rank': self.max_rank, 'mean_rank': self.mean_rank,
                'aca_far_values': self.aca_far_values, 'aca_max_rank': self.aca_max_rank, 'bytes': self.nbytes}


# ---- sums at points ----
def _near_point_sums(ordered, image, points, density, target, source, rows, columns, shift, out) -> int:
    """out (p, d + 1) += the exact point entries (potential, field) of the near leaf pairs (point clusters rows,
    panel clusters columns; everything in cluster order) times the density, in chunks of about CHUNK_VALUES pairs;
    returns the pair count."""
    order = np.argsort(target.start[rows], kind='stable')
    rows, columns = rows[order], columns[order]
    height = target.stop[rows] - target.start[rows]
    width = source.stop[columns] - source.start[columns]
    cumulative = np.cumsum(height * width)
    total = int(cumulative[-1]) if cumulative.size else 0
    low = 0
    while low < rows.size:
        before = int(cumulative[low - 1]) if low else 0
        high = max(low + 1, int(np.searchsorted(cumulative, before + CHUNK_VALUES, side='right')))
        sizes = height[low:high] * width[low:high]
        segment, within, _ = _segments(sizes)
        block_width = width[low:high][segment]
        point = target.start[rows[low:high]][segment] + within // block_width
        panel = source.start[columns[low:high]][segment] + within % block_width
        potential, field = point_entries(ordered, points, point, panel, image=image, shift=shift)
        weight = density[panel]
        first = int(point.min())
        local = point - first
        span = int(point.max()) - first + 1
        out[first:first + span, 0] += np.bincount(local, weights=potential * weight, minlength=span)
        for axis in range(field.shape[1]):
            out[first:first + span, 1 + axis] += np.bincount(local, weights=field[:, axis] * weight, minlength=span)
        low = high
    return total


def point_sums_hmatrix(panels, density, points, *, tolerance, image=None, panel_tree=None, eta=ETA,
                       leaf_size=LEAF_SIZE, statistics=None) -> tuple:
    """(potential sums (p,), field sums (p, d)) at points (p, d) off the panels, on their side of every image plane, as
    bem_laplace.point_sums (same tiers, images), through a cluster tree of the points against the panels' (module
    comment "Point sums"): near leaf pairs exact, far pairs by ACA of the stacked potential / field rows to the
    relative `tolerance` per block. panel_tree: the panels' ClusterTree (an HMatrix's; None: built here). statistics
    (dict, updated): point_leaves, near_pairs, far_blocks, far_values (ACA factor values), max_rank."""
    tolerance = float(tolerance)
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f'ACA tolerance must lie in (0, 1), got {tolerance!r}')
    dimensions = panels.dimensions
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, dimensions)
    density = np.asarray(density, dtype=np.float64).reshape(-1)
    if density.size != panels.count:
        raise ValueError(f'{density.size:,} densities for {panels.count:,} panels')
    images = signed_images(panels, image)
    statistics = {} if statistics is None else statistics
    count = points.shape[0]
    if count == 0:
        return np.zeros(0), np.zeros((0, dimensions))
    source = cluster_tree(panels, leaf_size) if panel_tree is None else panel_tree
    if source.count != panels.count:
        raise ValueError(f'panel cluster tree of {source.count:,} panels for {panels.count:,} panels')
    target = point_cluster_tree(points, leaf_size)
    far_rows, far_columns, near_rows, near_columns = cross_blocks(target, source, eta)
    ordered = _reordered(panels, source.order)
    ordered_image = _reordered_images(images, source.order)
    ordered_points = points[target.order]
    ordered_density = density[source.order]
    planar = dimensions == 2 and not panels.axisymmetric
    total_sign = 1.0 + sum(sign for _, sign in images)   # 0 with a grounded / odd plane: the logarithms cancel
    shift = -total_sign * math.log(log_capacity_radius(panels, images)) if planar and total_sign else 0.0
    stacked = dimensions + 1   # rows per point: potential, field components
    out = np.zeros((count, stacked))
    near_pairs = _near_point_sums(ordered, ordered_image, ordered_points, ordered_density, target, source, near_rows,
                                  near_columns, shift, out)
    height = stacked * (target.stop[far_rows] - target.start[far_rows])
    width = source.stop[far_columns] - source.start[far_columns]
    centre_gap = (0.5 * (target.low[far_rows] + target.high[far_rows])
                  - 0.5 * (source.low[far_columns] + source.high[far_columns]))
    length = np.sqrt(np.sum(centre_gap * centre_gap, axis=1))   # > 0: admissible pairs lie apart
    flat_out = out.reshape(-1)
    far_values, max_rank = 0, 0
    for batch in _extent_batches(height + width):
        weight = length[batch]

        def entries(rows, columns, block):
            point, component = np.divmod(rows, stacked)
            index = np.arange(rows.size)
            lead = index - component
            lead = np.where(lead >= 0, lead, index)
            # a (point, panel) pair already listed for its potential row: its field rows reuse that evaluation
            reuse = (component > 0) & (rows[lead] == rows - component) & (columns[lead] == columns)
            compute = np.flatnonzero(~reuse)
            slot = np.empty(rows.size, dtype=np.int64)
            slot[compute] = np.arange(compute.size)
            slot[reuse] = slot[lead[reuse]]
            potential, field = point_entries(ordered, ordered_points, point[compute], columns[compute],
                                             image=ordered_image, shift=shift)
            values = np.column_stack([potential, field])[slot, component]
            if not np.all(np.isfinite(values)):
                raise ValueError('non-finite point entries: a field point on a panel')
            return values * np.where(component > 0, weight[block], 1.0)
        row_start = stacked * target.start[far_rows[batch]]
        column_start = source.start[far_columns[batch]]
        # first pivot: the middle point's potential row (a field row may vanish: points in a plate's plane)
        u, v, rank, _, _ = _aca_lockstep(entries, row_start, height[batch], column_start, width[batch], tolerance,
                                         stacked * (height[batch] // stacked // 2))
        column_segment, column_within, column_starts = _segments(width[batch])
        charge = ordered_density[column_start[column_segment] + column_within]
        reduced = np.add.reduceat(v * charge[:, None], column_starts, axis=0)        # (b, K): V^T density
        del v
        row_segment, row_within, _ = _segments(height[batch])
        values = np.einsum('ek,ek->e', u, reduced[row_segment])
        del u
        position = row_start[row_segment] + row_within                               # point x stacked + row
        values /= np.where(position % stacked > 0, weight[row_segment], 1.0)
        np.add.at(flat_out, position, values)
        far_values += int(np.sum(rank * (height[batch] + width[batch])))
        max_rank = max(max_rank, int(rank.max()))
    statistics.update(point_leaves=int(target.leaves.size), near_pairs=near_pairs, far_blocks=int(far_rows.size),
                      far_values=far_values, max_rank=max_rank)
    if shift:
        out[:, 0] -= shift * float(panels.measure @ density)
    potential = np.empty(count)
    field = np.empty((count, dimensions))
    potential[target.order] = out[:, 0]
    field[target.order] = out[:, 1:]
    return potential, field


def _reordered_images(images, order) -> tuple:
    return tuple((_reordered(mirrored, order), sign) for mirrored, sign in images)


def _reordered(panels, order) -> LaplacePanels:
    return LaplacePanels(panels.corners[order], panels.centroid[order], panels.measure[order], panels.diameter[order],
                         panels.axisymmetric)
