"""Non-matching tie of Nedelec dofs across a cylinder: CylinderTrace (degree 1), the triangulated cylinder surface
unrolled to (angle, height), gives for a copy of itself turned by any angle the line integrals of the fixed side's
tangential trace along the turned edges (a sparse matrix C, its angle derivative); QuadraticCylinderTrace (degree 2) the
edge and face moments, as rows of the degree-2 dofs; interpolated_reduction puts such rows x_copy = C x_surface on top
of periodic classes (fem.periodic_constraints) as a master-slave reduction. No structure of the mesh is needed but its
nodes on the cylinder. The same strip serves a surface that slides along its generators (`closed`: a tube, the period
along its axis; an open profile: a plane or a part of a tube). Host numpy, scipy inside functions."""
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
# in the two element layers at the surface.
# Duplicate cover: an edge along a triangle side lies in both triangles. The pieces of an edge are sorted and every one
# starts where the reached cover ends, so each stretch counts once and the pieces telescope.
#
# Degree 2 (QuadraticCylinderTrace). The traces of fem.elements3d on a face (0, 1, 2), nodes ascending, barycentrics
# m_i, W_ij = m_i dm_j - m_j dm_i: per edge (a, b) m_a W_ab, m_b W_ab (no trace on the other edges), per face
# F_0 = m_0 W_12, F_1 = m_1 W_20 (no trace on any edge); together the 8 functions of the first-kind space R_2 of a
# triangle. Its dofs are the coefficients of these functions, written here as functionals of any 1-form E:
#   edge, t = 0 .. 1 from a to b:  x_0 = int E (4 - 6 t),  x_1 = int E (6 t - 2)
#       (W_ab = dt along the edge: the inverse of the moment matrix [[1/3, 1/6], [1/6, 1/3]] against 1 - t, t);
#   face, q_0 = m_0 - m_2, q_1 = m_1 - m_2:  x_s = 8 int E ^ dq_s - sum_n K_sn x_n,  K_sn = 8 int N_n ^ dq_s,
#       N_n the face's 6 edge functions (8 int F_r ^ dq_s = 1 for r = s, else 0).
# They span the edge moments against P1 and the face moments against constant 1-forms: the canonical unisolvent dofs of
# R_2, whose interpolation commutes with d. Rows C: these functionals, for every turned edge and face, of the fixed
# side's trace. The trace is a polynomial per triangle with continuous tangential part, so Stokes holds over a turned
# face with the fixed side's edges inside it, and with exact integrals
#   int_f q dE' = int_boundary q E' + int_f E' ^ dq = int_f q dE   for every linear q on the turned face f, E' = C E:
# - the flux through every turned face and its first moments are the fixed side's (dE' is the L2 projection of dE onto
#   P1(f), the curls of R_2);
# - dE = 0 gives dE' = 0: C G phi = G (P phi), P phi the P2 function with phi's node values and edge integrals, so
#   gradients of the P2 potentials (single-valued ones, d(angle) likewise) stay gradients;
# - a trace that lies in R_2 of the turned faces too is reproduced (every 1-form linear in (angle, height)); at a
#   matching position C is the matching tie, its 2 x 2 face blocks and reversed edges included (one trace, one set of
#   dofs).
# Exact integrals: along a piece of an edge W_ij is constant, l_c and 4 - 6 t linear (the mean of their product closed);
# on a triangle-triangle overlay (a convex polygon: the turned face clipped at the fixed triangle's three sides in its
# barycentrics) E ^ dq is a combination of the second moments int l_i l_j, exact per triangle of its fan. A clip is
# continuous in the corners: coincident sides or nodes give overlays of area ~0 and no double cover. Signs: ends beyond
# the strip and the sector sign as for edges, each entity by itself (all read the one field continued with its sign).
# The accuracy, as above: the mismatch E - E' has no mean against constants on a turned face (dq constant), which gains
# one power of h, O(h^3/2) in the energy norm at the surface against O(h^2) elsewhere for smooth H; the two facetted
# surfaces are a sagitta ~ h^2 / (8 r) apart. Rows hold ~20 .. 40 entries, so P^T K P is a sparse product on a kept
# pattern (ProductReduction): the pairwise scatter of InterpolatedReduction would hold ~1e4 .. 1e5 terms per face.
# The angle derivative (both degrees): C is a polynomial of the angle between the kinks (nodes crossing sides), of
# degree 2 / 4; the central difference has a relative error ~DERIVATIVE_STEP^2 plus DROP_WEIGHT / DERIVATIVE_STEP ~
# 1e-6.
import itertools

import numpy as np

from .periodic_constraints import MasterSlaveReduction, _same_array

CLIP_SLACK = 1e-12      # barycentric slack of a cut triangle (round-off of an edge along a side)
PIECE_LENGTH = 1e-11    # x the edge: a shorter piece is dropped (its neighbour takes it over)
COVER_TOLERANCE = 1e-9  # x the edge: a larger hole in the cover raises
DROP_WEIGHT = 1e-10     # an integral below this is round-off (the others are O(1))
OVERLAY_TOLERANCE = 1e-8  # x a face's area: a larger misfit of its overlays with the fixed triangles raises
AREA_TOLERANCE = 1e-6   # x the strip: misfit of the triangles' area (overlaps, holes, folded faces)
DERIVATIVE_STEP = 1e-4  # x the mean angular extent of an edge: central difference of the angle derivative
_FACE_EDGES = ((0, 1), (0, 2), (1, 2))   # of ascending face nodes
# the 8 degree-2 traces l_c W_ab as (c, a, b), in dof order: two per _FACE_EDGES edge, two of the face
_QUADRATIC_TRACES = ((0, 0, 1), (1, 0, 1), (0, 0, 2), (2, 0, 2), (1, 1, 2), (2, 1, 2), (0, 1, 2), (1, 2, 0))
_EDGE_TESTS = ((4.0, -6.0), (-2.0, 6.0))   # (constant, slope) in t of the two edge functionals


def _barycentric_gradients(corners) -> tuple:
    """(gradients (k, 3, 2) of the barycentrics, twice the signed areas (k,)) of plane triangles (k, 3, 2)."""
    opposite = np.roll(corners, -1, axis=1) - np.roll(corners, -2, axis=1)   # corner i + 1 - i + 2
    twice = (corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1]) - (
        corners[:, 1, 1] - corners[:, 0, 1]) * (corners[:, 2, 0] - corners[:, 0, 0])
    return np.stack([opposite[:, :, 1], -opposite[:, :, 0]], axis=2) / twice[:, None, None], twice


def _without_round_off(matrix):
    matrix.data[np.abs(matrix.data) < DROP_WEIGHT] = 0.0
    matrix.eliminate_zeros()
    return matrix


class CylinderTrace:
    """The unrolled surface: node angles [rad] from the start of the strip, heights [m], edges (m, 2) as ascending node
    pairs in lexicographic order, faces (k, 3) ascending, period [rad] of the strip (2 pi, or a sector angle) and the
    sign +-1 of the field one period further. snap = (angle [rad], height [m]) within which nodes are put exactly onto
    the strip's ends. closed (None: a strip with two ends): the girth [m] of a surface that closes on itself across
    the motion (a tube moved along its axis: the "angle" its axial coordinate scaled to radians, the "height" the arc
    length around it), the heights then wrap with sign +1. ValueError unless the triangles tile the strip 0 .. period x
    lowest .. highest node (closed: x the girth) once."""

    def __init__(self, angles, heights, edges, faces, period, sign, snap, label, closed=None):
        from scipy.spatial import cKDTree   # scipy only inside functions
        self.period, self.sign, self.label = float(period), float(sign), label
        self.n_edges = len(edges)
        full = 2.0 * np.pi
        angles = np.mod(np.asarray(angles, dtype=np.float64) + snap[0], full) - snap[0]
        for end in (0.0, self.period):   # (full circle: the node at 2 pi is the one at 0 already)
            angles[np.abs(angles - end) <= snap[0]] = end
        heights = np.array(heights, dtype=np.float64)
        if closed is None:
            lowest, highest = float(heights.min()), float(heights.max())
            for end in (lowest, highest):
                heights[np.abs(heights - end) <= snap[1]] = end
            width = highest - lowest
        else:
            width = float(closed)
            heights = np.mod(heights + snap[1], width) - snap[1]
            heights[np.abs(heights) <= snap[1]] = 0.0

        def unrolled(nodes):   # (k, m) angles without a jump inside an entity
            values = angles[nodes]
            return values + full * np.round((values[:, :1] - values) / full)

        def raised(nodes):   # (k, m) heights; closed: without a jump inside an entity, its lowest in the girth
            values = heights[nodes]
            if closed is None:
                return values
            values = values + width * np.round((values[:, :1] - values) / width)
            return values - (width * np.floor(values.min(axis=1) / width))[:, None]

        edges, faces = np.asarray(edges, dtype=np.int64), np.asarray(faces, dtype=np.int64)
        self._edge_angles, self._edge_heights = unrolled(edges), raised(edges)
        corners = np.stack([unrolled(faces), raised(faces)], axis=2)   # (k, 3, 2)
        corners[:, :, 0] -= (self.period * np.floor(corners[:, :, 0].min(axis=1) / self.period))[:, None]
        spans = corners[:, 1:] - corners[:, :1]
        area = 0.5 * np.abs(spans[:, 0, 0] * spans[:, 1, 1] - spans[:, 0, 1] * spans[:, 1, 0])
        strip = self.period * width
        if not (area > 1e-9 * area.mean()).all() or abs(float(area.sum()) - strip) > AREA_TOLERANCE * strip:
            raise ValueError(f'{label}: the surface faces do not cover the cylinder between its two ends once ('
                             f'{float(area.sum()):.9g} of {strip:.9g} rad m, {int((area <= 1e-9 * area.mean()).sum())} '
                             'faces of no area): it must be one smooth mantle from end plane to end plane, without '
                             'end caps, steps or folded faces')
        self._corners = corners   # (k, 3, 2) [rad, m], the lowest angle of each in the strip
        # both axes in mean edge extents: round search balls fit the triangles of a stretched surface
        extents = np.abs(np.column_stack([np.diff(self._edge_angles, axis=1), np.diff(self._edge_heights, axis=1)]))
        self._scale = np.array([float(column[column > 0.0].mean()) for column in extents.T])
        self._derivative_step = DERIVATIVE_STEP * float(self._scale[0])
        reach = float(extents[:, 0].max())
        # the triangles of the strip and of its neighbours that an edge starting inside it can meet
        rise = float(extents[:, 1].max())
        cells, shifts, lifts = [], [], []
        for lift in (0,) if closed is None else (-1, 0, 1):
            lifted = corners[:, :, 1] + lift * width
            within = (np.ones(len(corners), dtype=bool) if closed is None
                      else (lifted.max(axis=1) >= 0.0) & (lifted.min(axis=1) <= width + rise))
            for shift in (-1, 0, 1):
                moved = corners[:, :, 0] + shift * self.period
                near = np.flatnonzero(within & (moved.max(axis=1) >= -self._derivative_step)
                                      & (moved.min(axis=1) <= self.period + reach + self._derivative_step))
                cells.append(near)
                shifts.append(np.full(near.size, shift))
                lifts.append(np.full(near.size, lift))
        self._cells, shifts, lifts = np.concatenate(cells), np.concatenate(shifts), np.concatenate(lifts)
        self._cell_sign = np.where(shifts == 0, 1.0, self.sign)
        corners = corners[self._cells]
        corners[:, :, 0] += (shifts * self.period)[:, None]
        if closed is not None:
            corners[:, :, 1] += (lifts * width)[:, None]
        corners /= self._scale
        self._centres = corners.mean(axis=1)
        self._radii = np.linalg.norm(corners - self._centres[:, None, :], axis=2).max(axis=1)
        self._gradients, self._twice = _barycentric_gradients(corners)
        self._tree = cKDTree(self._centres)
        n_nodes = np.int64(angles.size)
        keys = edges[:, 0] * n_nodes + edges[:, 1]
        self._face_edges = np.stack([np.searchsorted(keys, faces[:, a] * n_nodes + faces[:, b])
                                     for a, b in _FACE_EDGES], axis=1)

    def _near(self, middle, reach) -> tuple:
        """(rows, cells) of the triangles a ball about middle (m, 2) of radius reach (m,) can meet (their balls)."""
        found = self._tree.query_ball_point(middle, reach + float(self._radii.max()))
        counts = np.fromiter((len(item) for item in found), dtype=np.int64, count=len(found))
        rows = np.repeat(np.arange(len(found)), counts)
        cells = np.fromiter(itertools.chain.from_iterable(found), dtype=np.int64, count=int(counts.sum()))
        near = (np.linalg.norm(middle[rows] - self._centres[cells], axis=1)
                <= (reach[rows] + self._radii[cells]) * (1.0 + 1e-9))
        return rows[near], cells[near]

    def _pieces(self, angle) -> tuple:
        """The turned edges cut at the fixed triangles, every stretch once: (edge, cell, barycentrics (p, 3) at the
        piece's start and end, its start and end on the edge (0 .. 1 from the lower node), sign of the field there)."""
        ends = self._edge_angles + float(angle)
        turns = np.floor(ends.min(axis=1) / self.period)
        ends = ends - (turns * self.period)[:, None]
        row_sign = np.where(turns % 2.0 == 0.0, 1.0, self.sign)
        start = np.column_stack([ends[:, 0], self._edge_heights[:, 0]]) / self._scale
        step = np.column_stack([ends[:, 1], self._edge_heights[:, 1]]) / self._scale - start
        middle, half = start + 0.5 * step, 0.5 * np.linalg.norm(step, axis=1)
        rows, cells = self._near(middle, half)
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
        return rows, cells, begins, ends, begin[keep], high[keep], row_sign[rows] * self._cell_sign[cells]

    def interpolation(self, angle):
        """Host CSR C (m, m): row e the integrals of the fixed side's edge functions along edge e turned by `angle`
        [rad] (from its lower to its higher node); an edge beyond the strip reads it one period back x sign."""
        from scipy.sparse import coo_matrix
        rows, cells, begins, ends, _, _, signs = self._pieces(angle)
        weights = np.stack([begins[:, a] * ends[:, b] - begins[:, b] * ends[:, a] for a, b in _FACE_EDGES], axis=1)
        weights *= signs[:, None]
        matrix = coo_matrix((weights.ravel(), (np.repeat(rows, 3), self._face_edges[self._cells[cells]].ravel())),
                            shape=(self.n_edges, self.n_edges)).tocsr()
        return _without_round_off(matrix)

    def derivative(self, angle):
        """Host CSR dC/d(angle) [1/rad] at `angle`: the central difference over a small share of an edge (at an angle
        where nodes meet sides, where C has a kink: the mean of both sides' derivatives)."""
        step = self._derivative_step
        return (self.interpolation(float(angle) + step) - self.interpolation(float(angle) - step)) / (2.0 * step)


class QuadraticCylinderTrace(CylinderTrace):
    """CylinderTrace of the degree-2 Nedelec dofs, numbered two per edge (2 e + s), then two per face (2 m + 2 f + s) as
    fem.dofs3d does: interpolation is the square CSR C (module header), derivative its angle derivative."""

    def __init__(self, *surface, closed=None):
        from scipy.sparse import coo_matrix
        super().__init__(*surface, closed=closed)
        self._corners = self._corners / self._scale
        gradients, self._twice_faces = _barycentric_gradients(self._corners)
        self._tests = gradients[:, :2] - gradients[:, 2:]   # (k, 2, 2): the gradients of q_0, q_1
        n_faces, pair = len(self._corners), np.arange(2, dtype=np.int64)
        edge_dofs = (2 * self._face_edges[:, :, None] + pair).reshape(n_faces, 6)
        self._face_dofs = np.hstack([edge_dofs, 2 * self.n_edges + 2 * np.arange(n_faces)[:, None] + pair])
        # K: the reference moments int m_i m_j = (1 + d_ij) / 24 of dm_1 ^ dm_2, and dm_i ^ dq_s in units of that
        wedge = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
        shares = 8.0 * _against((np.ones((3, 3)) + np.eye(3)) / 24.0, wedge[:, :2] - wedge[:, 2:])[:, :6]
        self._edge_shares = coo_matrix(
            (np.tile(shares, (n_faces, 1)).ravel(),
             (np.repeat(np.arange(2 * n_faces), 6), np.repeat(edge_dofs, 2, axis=0).ravel())),
            shape=(2 * n_faces, 2 * self.n_edges)).tocsr()

    def interpolation(self, angle):
        """Host CSR C (2 m + 2 k, 2 m + 2 k): the degree-2 dofs of the fixed side's trace on the edges and faces turned
        by `angle` [rad]; an entity beyond the strip reads it one period back x sign."""
        from scipy.sparse import vstack
        rows, cells, begins, ends, low, high, signs = self._pieces(angle)
        along = np.stack([begins[:, a] * ends[:, b] - begins[:, b] * ends[:, a] for _, a, b in _QUADRATIC_TRACES],
                         axis=1) * signs[:, None]
        factors = [c for c, _, _ in _QUADRATIC_TRACES]
        begins, ends = begins[:, factors], ends[:, factors]
        weights = []
        for constant, slope in _EDGE_TESTS:   # the mean over a piece of the product of two linear functions
            first, last = constant + slope * low, constant + slope * high
            weights.append(along * (begins * (2.0 * first + last)[:, None]
                                    + ends * (first + 2.0 * last)[:, None]) / 6.0)
        on_edges = self._assembled(rows, cells, np.stack(weights, axis=1), self.n_edges)
        rows, cells, moments, signs = self._overlays(angle)
        gradients, tests = self._gradients[cells], self._tests[rows]
        wedge = (gradients[:, :, None, 0] * tests[:, None, :, 1]
                 - gradients[:, :, None, 1] * tests[:, None, :, 0])
        on_faces = self._assembled(rows, cells, 8.0 * signs[:, None, None] * _against(moments, wedge),
                                   len(self._corners))
        return _without_round_off(vstack([on_edges, on_faces - self._edge_shares @ on_edges], format='csr'))

    def _assembled(self, rows, cells, weights, count):
        """CSR (2 count, all dofs) of weights (p, 2, 8): the two dofs of edge / face rows[p] against the traces of
        cells[p]."""
        from scipy.sparse import coo_matrix
        places = np.repeat((2 * rows[:, None] + np.arange(2)).ravel(), 8)
        columns = np.repeat(self._face_dofs[self._cells[cells]], 2, axis=0).ravel()
        shape = (2 * count, 2 * (self.n_edges + len(self._corners)))
        return coo_matrix((weights.ravel(), (places, columns)), shape=shape).tocsr()

    def _overlays(self, angle) -> tuple:
        """The turned faces cut at the fixed triangles: (face, cell, second moments int l_i l_j (p, 3, 3) of the cell's
        barycentrics, signed by the turned face's node order in the plane, sign of the field there). ValueError unless
        the overlays of every face add up to it."""
        corners = self._corners.copy()
        period = self.period / self._scale[0]
        corners[:, :, 0] += float(angle) / self._scale[0]
        turns = np.floor(corners[:, :, 0].min(axis=1) / period)
        corners[:, :, 0] -= (turns * period)[:, None]
        row_sign = np.where(turns % 2.0 == 0.0, 1.0, self.sign)
        centres = corners.mean(axis=1)
        rows, cells = self._near(centres, np.linalg.norm(corners - centres[:, None, :], axis=2).max(axis=1))
        points = 1.0 / 3.0 + np.einsum('pic,pvc->pvi', self._gradients[cells],
                                       corners[rows] - self._centres[cells][:, None, :])
        for side in range(3):
            kept, points = _clip(points, side)
            rows, cells = rows[kept], cells[kept]
        second, third = points[:, 1:-1], points[:, 2:]   # the fan about corner 0
        apex = np.broadcast_to(points[:, :1], second.shape)
        to_second, to_third = second - apex, third - apex
        areas = (to_second[..., 1] * to_third[..., 2] - to_second[..., 2] * to_third[..., 1]) * (
            0.5 * self._twice[cells])[:, None]
        cover = np.bincount(rows, areas.sum(axis=1), minlength=len(corners)) / (0.5 * self._twice_faces)
        if (np.abs(cover - 1.0) > OVERLAY_TOLERANCE).any():
            raise ValueError(f'{self.label}: turned by {np.degrees(float(angle)):.9g} deg, a surface face is covered '
                             f"to {float(cover[np.argmax(np.abs(cover - 1.0))]):.9g} of its area by the surface's own "
                             'faces (the surface is no mantle that slides on itself, or holds needle-shaped faces)')
        triangles = np.stack([apex, second, third], axis=2)
        total = triangles.sum(axis=2)
        moments = (np.einsum('pnvi,pnvj->pij', areas[:, :, None, None] * triangles, triangles)
                   + np.einsum('pni,pnj->pij', areas[:, :, None] * total, total)) / 12.0
        return rows, cells, moments, row_sign[rows] * self._cell_sign[cells]


def _against(moments, wedge) -> np.ndarray:
    """(..., 2, 8) integrals of the traces l_c W_ab ^ dq_s from the moments int l_i l_j (..., 3, 3) and dl_i ^ dq_s
    (..., 3, 2)."""
    return np.stack([moments[..., c, a, None] * wedge[..., b, :] - moments[..., c, b, None] * wedge[..., a, :]
                     for c, a, b in _QUADRATIC_TRACES], axis=-1)


def _clip(points, side) -> tuple:
    """(kept polygons, their corners (k, w, 3)) of convex polygons given by barycentrics (p, v, 3), cut at coordinate
    `side` >= 0; polygons with fewer than w corners repeat their last one, those without an area left may go."""
    depth = points[..., side]
    depth = np.where(np.abs(depth) <= CLIP_SLACK, 0.0, depth)
    ahead = np.roll(depth, -1, axis=1)
    inside, crossing = depth >= 0.0, depth * ahead < 0.0
    share = np.divide(depth, depth - ahead, out=np.zeros_like(depth), where=crossing)
    cut = points + share[..., None] * (np.roll(points, -1, axis=1) - points)
    count, width = len(points), 2 * points.shape[1]
    taken = np.stack([inside, crossing], axis=2).reshape(count, width)   # each corner, then the cut after it
    candidates = np.stack([points, cut], axis=2).reshape(count, width, 3)
    corners = taken.sum(axis=1)
    kept = np.flatnonzero(corners >= 3)
    corners = corners[kept, None]
    order = np.argsort(~taken[kept], axis=1, kind='stable')
    place = np.minimum(np.arange(int(corners.max(initial=3))), corners - 1)
    order = np.take_along_axis(order, place, axis=1)
    return kept, np.take_along_axis(candidates[kept], order[..., None], axis=1)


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


class ProductReduction(InterpolatedReduction):
    """InterpolatedReduction for rows of tens of entries: P^T K P by sparse products instead of a kept scatter of every
    pair of terms, on one kept pattern (that of |P|^T |K| |P|: entries that cancel stay as explicit zeros)."""

    def reduce(self, matrix):
        from scipy.sparse import csr_matrix
        matrix = matrix.tocsr()
        if matrix.shape != (self.n_free, self.n_free):
            raise ValueError(f'{self.label()}: reduce needs a ({self.n_free}, {self.n_free}) matrix, got '
                             f'{matrix.shape}')
        shape = (self.n_reduced, self.n_reduced)
        kept = self._pattern
        if kept is None or not (_same_array(kept[0], matrix.indptr) and _same_array(kept[1], matrix.indices)):
            prolongation = self.prolongation
            restriction = prolongation.T.tocsr()
            ones = [csr_matrix((np.ones(part.indices.size), part.indices, part.indptr), shape=part.shape)
                    for part in (restriction, matrix, prolongation)]
            pattern = (ones[0] @ (ones[1] @ ones[2])).tocsr()
            pattern.sort_indices()
            kept = self._pattern = (matrix.indptr, matrix.indices, restriction, prolongation, pattern.indptr,
                                    pattern.indices)
        _, _, restriction, prolongation, indptr, indices = kept
        product = (restriction @ (matrix @ prolongation)).tocsr()
        product.sort_indices()
        values = product.data
        if product.nnz != indices.size:   # (a product may drop entries that cancel)
            n_reduced = np.int64(self.n_reduced)
            keys, found = (np.repeat(np.arange(n_reduced), np.diff(starts)) * n_reduced + columns
                           for starts, columns in ((indptr, indices), (product.indptr, product.indices)))
            values = np.zeros(indices.size, dtype=product.data.dtype)
            values[np.searchsorted(keys, found)] = product.data
        return csr_matrix((values, indices.copy(), indptr.copy()), shape=shape)


def interpolated_reduction(base, held, copies, origins, matrix, label, reduction=InterpolatedReduction) -> tuple:
    """(free dofs, reduction (a class of this module)) of the rows x[copies] = matrix x[origins] (CSR) on top of the
    classes `base` (PeriodicConstraints, the copies untied there; its rows with second terms, the degree-2 faces of a
    sector cut, are kept beside them: an origin among those raises). held: the dofs held at 0; a copy whose sources are
    all held is held, a held copy with a free source raises ValueError (`label`)."""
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
    second = (entry_rows[~leading], entry_columns[~leading], weights[~leading])
    if base._second is not None:   # the cut faces' second terms: rows of their own, no copy and no source of one
        rows, others, factors = base._second
        if np.isin(rows, origins).any() or np.isin(others, copies).any():
            raise ValueError(f'{label}: an interpolated copy chains through a dof that is tied to two others')
        if (fixed[rows] != fixed[others]).any():
            raise ValueError(f'{label}: a dof tied to two others (a degree-2 Nedelec face dof) is free but one of '
                             'those is not (fixed or inactive), or the reverse')
        still = ~fixed[rows]
        rows, others, factors = rows[still], others[still], factors[still]
        second = tuple(np.concatenate(parts) for parts in zip(
            second, (np.searchsorted(free, rows), np.searchsorted(masters, root[others]), factors * sign[others])))
        order = np.argsort(second[0], kind='stable')
        second = tuple(part[order] for part in second)
    return free, reduction(free, column.astype(np.int64), free_sign, np.searchsorted(free, masters), lambda: label,
                           second)
