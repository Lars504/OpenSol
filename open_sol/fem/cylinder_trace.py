"""Non-matching tie of degree-1 Nedelec edges across a cylinder: CylinderTrace, the triangulated cylinder surface
unrolled to (angle, height), gives for a copy of itself turned by any angle the line integrals of the fixed side's
tangential trace along the turned edges (a sparse matrix C, its angle derivative); interpolated_reduction puts such rows
x_copy = C x_edge on top of periodic classes (fem.periodic_constraints) as a master-slave reduction. No structure of the
mesh is needed but its nodes on the cylinder. Host numpy, scipy inside functions."""
# Method: the dof of a Whitney edge function is a line integral, which does not see the map from a facet to the unrolled
# cylinder: both sides are taken as the Whitney 1-forms of straight triangles in the (angle, height) plane, where the
# turned copy tiles the same strip as the fixed one (in space the two facet surfaces differ by a sagitta, the error the
# faceted cylinder has anyway). A turned edge is cut at the sides of the fixed triangles; on a piece p -> q in one
# triangle int W_ij = l_i(p) l_j(q) - l_j(p) l_i(q) exactly (barycentrics l, linear along the piece). Exact integrals
# make C commute with the exterior derivative, which is what a gauge-free curl-curl system needs:
# - gradients go to gradients: C G phi = G (phi interpolated at the turned nodes), so the null space of the tied curl
#   matrix is that of a single-valued potential, loads int T . curl W stay consistent and no spurious field appears;
# - the flux through every turned triangle is the fixed side's flux through it (div B = 0 across the surface).
# Where the turned nodes fall on nodes and edges on edges, C is the signed permutation of the matching tie.
# The fixed side is the master: the tie is a constrained (conforming per side) space, no multipliers, a symmetric
# positive system. The price: tangential H is continuous only in the mean over a triangle (consistency error up to
# O(h^1/2) in the energy norm, confined to the elements at the surface; O(h) elsewhere), so do not read local fields
# in the two element layers at the surface. Degree 2 is not built: its face dofs need exact triangle-triangle overlays.
# Duplicate cover: an edge along a triangle side lies in both triangles. The pieces of an edge are sorted and every one
# starts where the reached cover ends, so each stretch counts once and the pieces telescope.
import itertools

import numpy as np

from .periodic_constraints import MasterSlaveReduction

CLIP_SLACK = 1e-12      # barycentric slack of a cut triangle (round-off of an edge along a side)
PIECE_LENGTH = 1e-11    # x the edge: a shorter piece is dropped (its neighbour takes it over)
COVER_TOLERANCE = 1e-9  # x the edge: a larger hole in the cover raises
DROP_WEIGHT = 1e-10     # an integral below this is round-off (the others are O(1))
AREA_TOLERANCE = 1e-6   # x the strip: misfit of the triangles' area (overlaps, holes, folded faces)
DERIVATIVE_STEP = 1e-4  # x the mean angular extent of an edge: central difference of the angle derivative
_FACE_EDGES = ((0, 1), (0, 2), (1, 2))   # of ascending face nodes


class CylinderTrace:
    """The unrolled surface: node angles [rad] from the start of the strip, heights [m], edges (m, 2) as ascending node
    pairs in lexicographic order, faces (k, 3) ascending, period [rad] of the strip (2 pi, or a sector angle) and the
    sign +-1 of the field one period further. snap = (angle [rad], height [m]) within which nodes are put exactly onto
    the strip's ends. ValueError unless the triangles tile the strip 0 .. period x lowest .. highest node once."""

    def __init__(self, angles, heights, edges, faces, period, sign, snap, label):
        from scipy.spatial import cKDTree   # scipy only inside functions
        self.period, self.sign, self.label = float(period), float(sign), label
        self.n_edges = len(edges)
        full = 2.0 * np.pi
        angles = np.mod(np.asarray(angles, dtype=np.float64) + snap[0], full) - snap[0]
        for end in (0.0, self.period):   # (full circle: the node at 2 pi is the one at 0 already)
            angles[np.abs(angles - end) <= snap[0]] = end
        heights = np.array(heights, dtype=np.float64)
        lowest, highest = float(heights.min()), float(heights.max())
        for end in (lowest, highest):
            heights[np.abs(heights - end) <= snap[1]] = end

        def unrolled(nodes):   # (k, m) angles without a jump inside an entity
            values = angles[nodes]
            return values + full * np.round((values[:, :1] - values) / full)

        edges, faces = np.asarray(edges, dtype=np.int64), np.asarray(faces, dtype=np.int64)
        self._edge_angles, self._edge_heights = unrolled(edges), heights[edges]
        corners = np.stack([unrolled(faces), heights[faces]], axis=2)   # (k, 3, 2)
        corners[:, :, 0] -= (self.period * np.floor(corners[:, :, 0].min(axis=1) / self.period))[:, None]
        spans = corners[:, 1:] - corners[:, :1]
        area = 0.5 * np.abs(spans[:, 0, 0] * spans[:, 1, 1] - spans[:, 0, 1] * spans[:, 1, 0])
        strip = self.period * (highest - lowest)
        if not (area > 1e-9 * area.mean()).all() or abs(float(area.sum()) - strip) > AREA_TOLERANCE * strip:
            raise ValueError(f'{label}: the surface faces do not cover the cylinder between its two ends once ('
                             f'{float(area.sum()):.9g} of {strip:.9g} rad m, {int((area <= 1e-9 * area.mean()).sum())} '
                             'faces of no area): it must be one smooth mantle from end plane to end plane, without '
                             'end caps, steps or folded faces')
        # both axes in mean edge extents: round search balls fit the triangles of a stretched surface
        extents = np.abs(np.column_stack([np.diff(self._edge_angles, axis=1), np.diff(self._edge_heights, axis=1)]))
        self._scale = np.array([float(column[column > 0.0].mean()) for column in extents.T])
        self._derivative_step = DERIVATIVE_STEP * float(self._scale[0])
        reach = float(extents[:, 0].max())
        # the triangles of the strip and of its neighbours that an edge starting inside it can meet
        cells, shifts = [], []
        for shift in (-1, 0, 1):
            moved = corners[:, :, 0] + shift * self.period
            near = np.flatnonzero((moved.max(axis=1) >= -self._derivative_step)
                                  & (moved.min(axis=1) <= self.period + reach + self._derivative_step))
            cells.append(near)
            shifts.append(np.full(near.size, shift))
        self._cells, shifts = np.concatenate(cells), np.concatenate(shifts)
        self._cell_sign = np.where(shifts == 0, 1.0, self.sign)
        corners = corners[self._cells]
        corners[:, :, 0] += (shifts * self.period)[:, None]
        corners /= self._scale
        self._centres = corners.mean(axis=1)
        self._radii = np.linalg.norm(corners - self._centres[:, None, :], axis=2).max(axis=1)
        opposite = np.roll(corners, -1, axis=1) - np.roll(corners, -2, axis=1)   # corner i + 1 - i + 2
        twice = (corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1]) - (
            corners[:, 1, 1] - corners[:, 0, 1]) * (corners[:, 2, 0] - corners[:, 0, 0])
        self._gradients = np.stack([opposite[:, :, 1], -opposite[:, :, 0]], axis=2) / twice[:, None, None]
        self._tree = cKDTree(self._centres)
        n_nodes = np.int64(angles.size)
        keys = edges[:, 0] * n_nodes + edges[:, 1]
        self._face_edges = np.stack([np.searchsorted(keys, faces[:, a] * n_nodes + faces[:, b])
                                     for a, b in _FACE_EDGES], axis=1)

    def interpolation(self, angle):
        """Host CSR C (m, m): row e the integrals of the fixed side's edge functions along edge e turned by `angle`
        [rad] (from its lower to its higher node); an edge beyond the strip reads it one period back x sign."""
        from scipy.sparse import coo_matrix
        ends = self._edge_angles + float(angle)
        turns = np.floor(ends.min(axis=1) / self.period)
        ends = ends - (turns * self.period)[:, None]
        row_sign = np.where(turns % 2.0 == 0.0, 1.0, self.sign)
        start = np.column_stack([ends[:, 0], self._edge_heights[:, 0]]) / self._scale
        step = np.column_stack([ends[:, 1], self._edge_heights[:, 1]]) / self._scale - start
        middle, half = start + 0.5 * step, 0.5 * np.linalg.norm(step, axis=1)
        found = self._tree.query_ball_point(middle, half + float(self._radii.max()))
        counts = np.fromiter((len(item) for item in found), dtype=np.int64, count=len(found))
        rows = np.repeat(np.arange(self.n_edges), counts)
        cells = np.fromiter(itertools.chain.from_iterable(found), dtype=np.int64, count=int(counts.sum()))
        near = (np.linalg.norm(middle[rows] - self._centres[cells], axis=1)
                <= (half[rows] + self._radii[cells]) * (1.0 + 1e-9))
        rows, cells = rows[near], cells[near]
        # barycentrics first + t change along the edge; the triangle holds t in low .. high
        gradients = self._gradients[cells]
        first = 1.0 / 3.0 + np.einsum('pic,pc->pi', gradients, start[rows] - self._centres[cells])
        change = np.einsum('pic,pc->pi', gradients, step[rows])
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            crossing = (-CLIP_SLACK - first) / change
        low = np.maximum(np.where(change > 0.0, crossing, -np.inf).max(axis=1), 0.0)
        high = np.minimum(np.where(change < 0.0, crossing, np.inf).min(axis=1), 1.0)
        inside = np.flatnonzero((high - low > PIECE_LENGTH)
                                & ~((change == 0.0) & (first < -CLIP_SLACK)).any(axis=1))
        inside = inside[np.lexsort((-high[inside], low[inside], rows[inside]))]
        rows, cells, low, high = rows[inside], cells[inside], low[inside], high[inside]
        first, change = first[inside], change[inside]
        counts = np.bincount(rows, minlength=self.n_edges)
        place = np.arange(rows.size) - np.repeat(np.cumsum(counts) - counts, counts)
        reached = np.zeros((self.n_edges, int(counts.max(initial=0)) + 1))   # cover before piece `place` of each edge
        reached[rows, place + 1] = high
        np.maximum.accumulate(reached, axis=1, out=reached)
        begin = reached[rows, place]
        keep = high > begin + PIECE_LENGTH
        if (reached[:, -1] < 1.0 - COVER_TOLERANCE).any() or (low[keep] > begin[keep] + COVER_TOLERANCE).any():
            raise ValueError(f'{self.label}: turned by {np.degrees(float(angle)):.9g} deg, a surface edge leaves the '
                             "surface's own faces (the surface is no mantle that slides on itself)")
        rows, cells = rows[keep], cells[keep]
        begins = first[keep] + begin[keep, None] * change[keep]
        ends = first[keep] + high[keep, None] * change[keep]
        weights = np.stack([begins[:, a] * ends[:, b] - begins[:, b] * ends[:, a] for a, b in _FACE_EDGES], axis=1)
        weights *= (row_sign[rows] * self._cell_sign[cells])[:, None]
        matrix = coo_matrix((weights.ravel(), (np.repeat(rows, 3), self._face_edges[self._cells[cells]].ravel())),
                            shape=(self.n_edges, self.n_edges)).tocsr()
        matrix.data[np.abs(matrix.data) < DROP_WEIGHT] = 0.0
        matrix.eliminate_zeros()
        return matrix

    def derivative(self, angle):
        """Host CSR dC/d(angle) [1/rad] at `angle`: the central difference over a small share of an edge (at an angle
        where nodes meet sides, where C has a kink: the mean of both sides' derivatives)."""
        step = self._derivative_step
        return (self.interpolation(float(angle) + step) - self.interpolation(float(angle) - step)) / (2.0 * step)


class InterpolatedReduction(MasterSlaveReduction):
    """MasterSlaveReduction whose rows hold any number of entries: the first of a row in column / sign (any weight),
    all others in `second`, sorted by row, a row as often as it needs."""

    def __init__(self, free, column, sign, master, label, second):
        super().__init__(free, column, sign, master, label, second)
        self._count = np.bincount(second[0], minlength=self.n_free)
        self._start = np.cumsum(self._count) - self._count

    def _terms(self, members, picked) -> tuple:
        """(positions in `picked`, second terms): every second term of the free rows members[picked]."""
        counts = self._count[members[picked]]
        position = np.repeat(np.arange(picked.size), counts)
        offset = np.arange(position.size) - np.repeat(np.cumsum(counts) - counts, counts)
        return position, self._start[members[picked[position]]] + offset

    def _second_entries(self, rows, columns) -> tuple:
        _, second_columns, second_weights = self.second
        n_reduced = np.int64(self.n_reduced)
        entries = np.flatnonzero(self._count[rows] > 0)
        position, left = self._terms(rows, entries)
        on_row = entries[position]
        entries = np.flatnonzero(self._count[columns] > 0)
        position, right = self._terms(columns, entries)
        on_column = entries[position]
        position, opposite = self._terms(columns, on_row)   # both sides: every pair of further terms
        both, beside = on_row[position], left[position]
        keys = np.concatenate([second_columns[left] * n_reduced + self.column[columns[on_row]],
                               self.column[rows[on_column]] * n_reduced + second_columns[right],
                               second_columns[beside] * n_reduced + second_columns[opposite]])
        weights = np.concatenate([second_weights[left] * self.sign[columns[on_row]],
                                  self.sign[rows[on_column]] * second_weights[right],
                                  second_weights[beside] * second_weights[opposite]])
        return keys, np.concatenate([on_row, on_column, both]), weights

    def restrict_absolute(self, vector) -> np.ndarray:
        rows, columns, weights = self.second
        magnitude = np.abs(vector)
        return (np.bincount(self.column, np.abs(self.sign) * magnitude, minlength=self.n_reduced)
                + np.bincount(columns, np.abs(weights) * magnitude[rows], minlength=self.n_reduced))

    def prolong(self, reduced) -> np.ndarray:
        reduced = np.asarray(reduced)
        values = self.sign * reduced[self.column]
        rows, columns, weights = self.second
        np.add.at(values, rows, weights * reduced[columns])
        return values


def interpolated_reduction(base, held, copies, origins, matrix, label) -> tuple:
    """(free dofs, InterpolatedReduction) of the rows x[copies] = matrix x[origins] (CSR) on top of the classes `base`
    (PeriodicConstraints without second terms, the copies untied there). held: the dofs held at 0; a copy whose sources
    are all held is held, a held copy with a free source raises ValueError (`label`)."""
    values = np.full(base.n_dofs, np.nan)
    values[held] = 0.0
    fixed = ~np.isnan(base.propagate(values))
    if np.isin(copies, base.tied).any():
        raise ValueError(f'{label}: an interpolated copy is tied by a periodic condition already')
    entry_rows = np.repeat(np.arange(copies.size), np.diff(matrix.indptr))
    sources = origins[matrix.indices]
    used = ~fixed[sources]
    entry_rows, sources, weights = entry_rows[used], sources[used], matrix.data[used]
    open_rows = np.bincount(entry_rows, minlength=copies.size) > 0
    if (fixed[copies] & open_rows).any():
        raise ValueError(f'{label}: {int((fixed[copies] & open_rows).sum())} held edges of the turned side of the '
                         'surface meet free ones: give the window faces the surface reaches one face condition')
    fixed[copies] = ~open_rows
    free = np.flatnonzero(~fixed)
    root, sign = np.arange(base.n_dofs, dtype=np.int64), np.ones(base.n_dofs)
    root[base.tied], sign[base.tied] = base.root_of, base.sign_of
    is_copy = np.zeros(base.n_dofs, dtype=bool)
    is_copy[copies] = True
    masters = np.unique(root[free[~is_copy[free]]])
    column = np.searchsorted(masters, root[free])
    free_sign = sign[free]
    weights = weights * sign[sources]
    entry_rows = np.searchsorted(free, copies[entry_rows])
    entry_columns = np.searchsorted(masters, root[sources])
    order = np.lexsort((-np.abs(weights), entry_rows))   # the largest entry of a row first
    entry_rows, entry_columns, weights = entry_rows[order], entry_columns[order], weights[order]
    leading = np.ones(entry_rows.size, dtype=bool)
    leading[1:] = entry_rows[1:] != entry_rows[:-1]
    column[entry_rows[leading]], free_sign[entry_rows[leading]] = entry_columns[leading], weights[leading]
    return free, InterpolatedReduction(free, column.astype(np.int64), free_sign, np.searchsorted(free, masters),
                                       lambda: label,
                                       (entry_rows[~leading], entry_columns[~leading], weights[~leading]))
