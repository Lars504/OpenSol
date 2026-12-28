"""Charts of a film over bent faces: patches of the film mesh laid flat by a conformal map (angles kept, lengths scaled), in
which the flow of a vortex has a closed form. Host numpy, scipy inside functions."""
# Map of a patch: s = ln|dw/dx| obeys lap s = K, the Gauss curvature. Its load on a mesh of bent triangles: K of the
# faces + the bend of both sides of every element edge + 2 pi - (sum of angles) at every corner (pi on edge lines), 2
# pi x the Euler number in all, to every digit. With s = 0 on the border the patch's border can be drawn flat with its
# own lengths; one coordinate of w is the harmonic function with those values, the other its partner. On an edge line
# s has no slope across but its bend, so that it becomes the line y = 0.
#
# Flat facets on a round body put the whole curvature into their corners. A vortex near such a tip would circle around it:
# its speed has the slope of s. So s as the vortices read it (`scale`, not the one that lays the border flat) has the
# load of every tip spread over the elements around it, each by how much it bends against its neighbours (the flat top
# beside a rounded rim takes nothing), that of one on a crease or an edge line along these. Real corners of the solid
# (`FilmFaces._tips`) stay tips.
import math
from functools import cached_property, lru_cache

import numpy as np

from .space_surface import _SECOND_DERIVATIVES

ORDER = 4                      # of the maps on a patch
OFF_LINES = 12                 # rounds in which a patch is made to keep off an edge line, or to lie along it
REAL_TIP = 0.5                 # [rad] missing at a corner of the mesh from which on it is one of the solid (as for creases:
                               # surface_loops.CREASE)


def _lattice(order) -> np.ndarray:
    """(n, 3) integers i + j + k = order: corners, then the inside of the edges ab, ac, bc from their first end, then the rest."""
    nodes = [(order, 0, 0), (0, order, 0), (0, 0, order)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for step in range(1, order):
            node = [0, 0, 0]
            node[a], node[b] = order - step, step
            nodes.append(tuple(node))
    nodes += [(order - j - k, j, k) for j in range(1, order) for k in range(1, order - j)]
    return np.array(nodes)


class Triangle:
    """Lagrange functions of an order on the reference triangle (nodes: `_lattice`), read at any barycentrics."""

    def __init__(self, order):
        self.order, self.lattice = order, _lattice(order)
        self.shares = self.lattice / order
        self.powers = np.array([(i, j) for i in range(order + 1) for j in range(order + 1 - i)])
        self._inverse = np.linalg.inv(self._monomials(self.shares[:, 1], self.shares[:, 2])[0].T)
        self.count = len(self.shares)
        self._row_of = {own: row for row, own in enumerate(map(tuple, self.powers.tolist()))}
        self._edge_inverse = np.linalg.inv((np.arange(order + 1)[:, None] / order) ** np.arange(order + 1))
        # nodes of the edges ab, ac, bc: first end, inside, second end
        inner = np.arange(3 * (order - 1)).reshape(3, order - 1) + 3
        self.edge_nodes = np.array([[a, *inner[number], b] for number, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)))])

    def _monomials(self, b, c) -> np.ndarray:
        """(3, n, k) b^i c^j and its slopes by b and by c at b, c (k,)."""
        by_b, by_c, result = [np.ones_like(b)], [np.ones_like(c)], np.zeros((3, len(self.powers), len(b)))
        for _ in range(self.order):
            by_b.append(by_b[-1] * b)
            by_c.append(by_c[-1] * c)
        for row, (i, j) in enumerate(self.powers.tolist()):
            np.multiply(by_b[i], by_c[j], out=result[0, row])
            if i:
                np.multiply(i * by_b[i - 1], by_c[j], out=result[1, row])
            if j:
                np.multiply(by_b[i], j * by_c[j - 1], out=result[2, row])
        return result

    def read(self, shares) -> tuple:
        """(values (.., n), slopes (.., n, 2) by the second and third barycentric) at shares (.., 3)."""
        shares = np.asarray(shares, dtype=np.float64)
        found = (self._inverse.T @ self._monomials(shares[..., 1].ravel(), shares[..., 2].ravel())).transpose(2, 1, 0)
        found = found.reshape(*shares.shape[:-1], self.count, 3)
        return found[..., 0], found[..., 1:]

    def along(self, t) -> tuple:
        """(values (.., order + 1), slopes by t) of the functions of the nodes of an edge, in the order of `edge_nodes`, at the
        share t of it; those of all other nodes are 0 there."""
        powers = np.asarray(t)[..., None] ** np.arange(self.order + 1)
        return powers @ self._edge_inverse, (powers[..., :-1] * np.arange(1, self.order + 1)) @ self._edge_inverse[1:]

    def polynomials(self, values) -> np.ndarray:
        """(m, n) coefficients of the functions with these values (n, count) at the nodes of n elements, for `at`."""
        return self._inverse @ values.T

    def at(self, polynomials, shares) -> tuple:
        """((n, p) values, slopes by the second and third barycentric) at shares (n, p, 3); quicker than `read` for a few
        functions at many places."""
        b, c, order = shares[..., 1], shares[..., 2], self.order
        value, by_b, by_c = 0.0, 0.0, 0.0
        for i in range(order, -1, -1):
            inner, slope = polynomials[self._row_of[i, order - i]][:, None], 0.0
            for j in range(order - i - 1, -1, -1):
                slope = slope * c + inner
                inner = inner * c + polynomials[self._row_of[i, j]][:, None]
            by_b, by_c, value = by_b * b + value, by_c * b + slope, value * b + inner
        return value, by_b, by_c


@lru_cache
def gauss_line(count) -> tuple:
    points, weights = np.polynomial.legendre.leggauss(count)
    return 0.5 * (points + 1.0), 0.5 * weights


@lru_cache
def gauss_triangle(count) -> tuple:
    """(barycentrics (q, 3), weights (q,) of sum 1 / 2), exact to the degree 2 count - 2."""
    t, w = gauss_line(count)
    b, s = np.meshgrid(t, t, indexing='ij')
    return (np.stack([1.0 - b - (1.0 - b) * s, b, (1.0 - b) * s], axis=-1).reshape(-1, 3),
            (np.outer(w, w) * (1.0 - b)).ravel())


QUADRATIC = Triangle(2)
_TURNS = np.array([1, -1, 1])  # edges ab, ac, bc walked with a triangle a, b, c on the left that turns to the left


class ElementSpace:
    """Lagrange functions of an order on some film elements: dofs (m, n), count, matrices."""

    def __init__(self, faces, elements, order):
        self.faces, self.elements, self.shape = faces, elements, Triangle(order)
        self.points_per_direction = order + 1                                   # of `rule`; set before its first use
        inner = order - 1
        corners, own = np.unique(faces.corners[elements], return_inverse=True)
        edges, sides = np.unique(faces.loops.element_edges[elements], return_inverse=True)
        self.corners, self.edges = corners, edges
        own, sides = np.asarray(own).reshape(-1, 3), np.asarray(sides).reshape(-1, 3)
        start, middle = len(corners), len(corners) + inner * len(edges)
        within = self.shape.count - 3 - 3 * inner
        self.dofs = np.concatenate([
            own, (start + inner * sides[..., None] + np.arange(inner)).reshape(len(elements), -1),
            middle + within * np.arange(len(elements))[:, None] + np.arange(within)], axis=1)
        self.count = middle + within * len(elements)

    def add(self, blocks) -> np.ndarray:
        """(count,) sum of element vectors (m, n)."""
        return np.bincount(self.dofs.ravel(), blocks.ravel(), minlength=self.count)

    def matrix(self, blocks):
        import scipy.sparse
        rows = np.broadcast_to(self.dofs[:, :, None], blocks.shape)
        return scipy.sparse.csc_matrix((blocks.ravel(), (rows.ravel(), np.swapaxes(rows, 1, 2).ravel())),
                                       shape=(self.count, self.count))

    @cached_property
    def rule(self) -> tuple:
        """(shares (q, 3), weights (q,), metric (m, q, 2, 2), area element (m, q)) for integrals over the elements."""
        shares, weights = gauss_triangle(self.points_per_direction)
        metric, area = self.faces.metric(self.elements, shares)
        return shares, weights, metric, area

    def stiffness_blocks(self, coefficient=None) -> np.ndarray:
        """int c grad N_i . grad N_j, c (m, q) at the points of `rule`."""
        shares, weights, metric, area = self.rule
        slopes = self.shape.read(shares)[1]
        # inverse metric x area element
        flat = np.stack([np.stack([metric[..., 1, 1], -metric[..., 0, 1]], axis=-1),
                         np.stack([-metric[..., 0, 1], metric[..., 0, 0]], axis=-1)], axis=-2) / area[..., None, None]
        scale = weights if coefficient is None else weights * coefficient
        table = np.einsum('qia,qjb->abqij', slopes, slopes).reshape(4, len(weights), -1)
        parts = (flat * np.broadcast_to(scale, area.shape)[..., None, None]).reshape(len(area), len(weights), 4)
        size = self.shape.count
        return np.einsum('mqa,aqk->mk', parts, table, optimize=True).reshape(len(area), size, size)

    @cached_property
    def turning(self) -> np.ndarray:
        """(n, n) T: sum T_ij x_j = int n . (grad x x grad N_i) on every element, x side."""
        shares, weights = gauss_triangle(self.shape.order + 1)
        slopes = self.shape.read(shares)[1]
        return np.einsum('q,qi,qj->ij', weights, slopes[..., 1], slopes[..., 0]) - np.einsum(
            'q,qi,qj->ij', weights, slopes[..., 0], slopes[..., 1])

    def bending(self) -> np.ndarray:
        """(m, n) int K N_i, K the Gauss curvature: of the bent faces, and along their edges the bend of the edge within
        the element (> 0 towards it), whose sum over both sides is the curvature of a crease."""
        shares, weights, _, area = self.rule
        faces, own = self.faces, self.elements
        result = np.einsum('mq,q,qi->mi', faces.gauss(own, shares) * area, weights, self.shape.read(shares)[0])
        t, w = gauss_line(self.shape.order + 2)
        for number in range(3):
            along = faces.edge_shares(number, t)
            bend = faces.edge_bend(own, number, t)
            result += np.einsum('mq,q,qi->mi', bend, w, self.shape.read(along)[0])
        return result


class FilmFaces:
    """The bent triangles of a film (SurfaceLoops) and what maps of patches need of them. nodes (m, 6, 3) [m]; corners
    (m, 3) film dofs; sides (m,) +1: turning to the left seen from outside."""

    def __init__(self, loops):
        import scipy.sparse
        self.loops, self.space, self.name = loops, loops.space, loops.name
        self.nodes, self.corners, self.sides = loops.nodes, loops.corner_dofs, loops.sides
        dofs, count = self.space.element_dofs, self.space.n_dofs
        first, second = np.triu_indices(6, 1)
        lengths = np.linalg.norm(self.nodes[:, first] - self.nodes[:, second], axis=-1).ravel()
        # the shortest of the ways listed twice: identical but for rounding
        rows, columns = dofs[:, first].ravel(), dofs[:, second].ravel()
        codes, kept = np.unique(np.minimum(rows, columns) * count + np.maximum(rows, columns), return_index=True)
        self.ways = scipy.sparse.csr_matrix((lengths[kept], (codes // count, codes % count)), shape=(count, count))
        chords = self.nodes[:, [1, 2, 2]] - self.nodes[:, [0, 0, 1]]
        self.sizes = np.linalg.norm(chords, axis=-1).max(axis=1)
        # the same ways, long as the elements at their ends are: how many elements of the mesh there it is
        among = np.maximum(np.bincount(dofs.ravel(), minlength=count), 1)
        own = np.bincount(dofs.ravel(), np.repeat(self.sizes, dofs.shape[1]), minlength=count) / among
        self.steps = scipy.sparse.csr_matrix(
            (0.5 * lengths[kept] * (1.0 / own[codes // count] + 1.0 / own[codes % count]), (codes // count, codes % count)),
            shape=(count, count))
        self.angles = self._corner_angles()
        self.tips, self.tip_loads, self.tip_line, self.tip_edges = self._tips()
        self.face_numbers = self._smooth_faces()

    def _tips(self) -> tuple:
        """Corners of the mesh that a smooth body does not have: (missing angle [rad] of the film dofs (n,), 0 at others and at
        real corners; what of it lies on every element, as the factors (m, 3) of the hat functions of its corners [1/m^2],
        and, for those on a crease or edge line, along it (n,) [1/m]; the mesh edges (e,) bool of these)."""
        loops, count, areas = self.loops, self.space.n_dofs, self.space.element_areas
        nodes = self.corners.ravel()
        missing = np.where(np.isin(np.arange(count), nodes), 2.0 * math.pi, 0.0)
        missing -= np.bincount(nodes, self.angles.ravel(), minlength=count)
        on_line = loops.line_of_node >= 0
        missing[on_line] -= math.pi
        number = np.bincount(loops.edges[loops.creases].ravel(), minlength=count)
        missing[np.abs(missing) > REAL_TIP] = 0.0
        missing[np.where(on_line, number > 0, (number != 0) & (number != 2))] = 0.0
        along = loops.rims | loops.creases
        ends = loops.edges[along]
        lengths = np.linalg.norm(self.space.dof_points[ends[:, 0]] - self.space.dof_points[ends[:, 1]], axis=1)
        size = np.bincount(ends.ravel(), np.repeat(0.5 * lengths, 2), minlength=count)
        line = np.divide(missing, size, out=np.zeros(count), where=size > 0.0)
        # how much an element bends: Gauss curvature of the normals in the middles of its edges
        first, second = self.nodes[:, 1] - self.nodes[:, 0], self.nodes[:, 2] - self.nodes[:, 0]
        own = np.cross(first, second) * self.sides[:, None]
        own /= np.linalg.norm(own, axis=1)[:, None]
        beside = loops.edge_elements.copy()
        beside[along, 1] = beside[along, 0]
        mean = own[beside[:, 0]] + own[beside[:, 1]]
        mean = (mean / np.linalg.norm(mean, axis=1)[:, None])[loops.element_edges]                       # ab, ac, bc
        kept = along[loops.element_edges]
        mean[kept] = np.broadcast_to(own[:, None], mean.shape)[kept]
        turns = 2.0 * np.stack([mean[:, 2] - mean[:, 1], mean[:, 2] - mean[:, 0]], axis=1)
        form = np.einsum('mac,mbc->mab', turns, np.stack([first, second], axis=1))
        off = 0.5 * (form[:, 0, 1] + form[:, 1, 0])
        bent = np.abs(form[:, 0, 0] * form[:, 1, 1] - off ** 2) / areas + 1e-9 * areas / areas.sum()          # K x area
        total = np.bincount(nodes, np.repeat(bent, 3), minlength=count)
        tips = np.where(size > 0.0, 0.0, np.divide(missing, total, out=np.zeros(count), where=total > 0.0))
        return missing, 3.0 * tips[self.corners] * (bent / areas)[:, None], line, along

    def _smooth_faces(self) -> np.ndarray:
        """(m,) number of the face each element lies on, faces ending at the sharp edges of the solid."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        pairs = self.loops.edge_elements[~self.loops.creases & (self.loops.edge_elements[:, 1] >= 0)]
        joined = scipy.sparse.coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(self.nodes), len(self.nodes)))
        return connected_components(joined, directed=False)[1]

    def metric(self, elements, shares) -> tuple:
        """(metric (m, q, 2, 2), area element (m, q)) by the second and third barycentric."""
        tangents = np.einsum('qna,mnc->mqac', QUADRATIC.read(shares)[1], self.nodes[elements])
        metric = np.einsum('mqac,mqbc->mqab', tangents, tangents)
        return metric, np.sqrt(metric[..., 0, 0] * metric[..., 1, 1] - metric[..., 0, 1] ** 2)

    def gauss(self, elements, shares) -> np.ndarray:
        """(m, q) Gauss curvature [1/m^2] of the bent triangles."""
        nodes = self.nodes[elements]
        tangents = np.einsum('qna,mnc->mqac', QUADRATIC.read(shares)[1], nodes)
        cross = np.cross(tangents[:, :, 0], tangents[:, :, 1])
        form = np.einsum('mqc,msc->mqs', cross, np.einsum('sn,mnc->msc', _SECOND_DERIVATIVES, nodes))
        return (form[..., 0] * form[..., 2] - form[..., 1] ** 2) / (cross ** 2).sum(axis=-1) ** 2

    @staticmethod
    def edge_shares(number, t) -> np.ndarray:
        a, b = ((0, 1), (0, 2), (1, 2))[number]
        return (1.0 - t)[:, None] * np.eye(3)[a] + t[:, None] * np.eye(3)[b]

    def edge_bend(self, elements, number, t) -> np.ndarray:
        """(m, q) curvature of the edge within its element x |d x / d t|."""
        a, b = ((0, 1), (0, 2), (1, 2))[number]
        nodes, step = self.nodes[elements], (np.eye(3)[b] - np.eye(3)[a])[1:]
        tangents = np.einsum('qna,mnc->mqac', QUADRATIC.read(self.edge_shares(number, t))[1], nodes)
        along = np.einsum('a,mqac->mqc', step, tangents)
        second = np.einsum('n,mnc->mc', _SECOND_DERIVATIVES[0] * step[0] ** 2 + 2.0 * _SECOND_DERIVATIVES[1] * step[0] * step[1]
                           + _SECOND_DERIVATIVES[2] * step[1] ** 2, nodes)
        cross = np.cross(tangents[:, :, 0], tangents[:, :, 1])
        cross /= np.linalg.norm(cross, axis=-1, keepdims=True)
        # a, b, c turns to the left about `cross`: so does the way along ab and bc, not along ac
        return _TURNS[number] * np.einsum('mqc,mqc->mq', np.cross(along, second[:, None]), cross) / (along ** 2).sum(axis=-1)

    def edge_speed(self, elements, number, t) -> np.ndarray:
        """(m, q) |d x / d t| along an edge."""
        a, b = ((0, 1), (0, 2), (1, 2))[number]
        tangents = np.einsum('qna,mnc->mqac', QUADRATIC.read(self.edge_shares(number, t))[1], self.nodes[elements])
        return np.linalg.norm(np.einsum('a,mqac->mqc', (np.eye(3)[b] - np.eye(3)[a])[1:], tangents), axis=-1)

    def line_corners(self, elements) -> np.ndarray:
        """Corners of these elements on an edge line of which they have no mesh edge there: the stream function is constant
        along the line, which a chart that only touches it does not know."""
        loops = self.loops
        edges = np.unique(loops.element_edges[elements])
        corners = np.unique(self.corners[elements])
        along = loops.edges[edges[loops.edge_elements[edges, 1] < 0]]
        return np.setdiff1d(corners[loops.line_of_node[corners] >= 0], along)

    def off_lines(self, elements, kept) -> np.ndarray:
        """These elements without those that only touch an edge line. Once `kept` is one of them: with their neighbours there,
        and nothing is taken away any more. NoChart where that has no end soon, as in a film one element wide."""
        larger = False
        for _ in range(OFF_LINES):
            touched = self.line_corners(elements)
            if not len(touched):
                return elements
            around = np.flatnonzero(np.isin(self.corners, touched).any(axis=1))
            larger = larger or kept in around
            elements = np.union1d(elements, around) if larger else np.setdiff1d(elements, around)
        raise NoChart('edge lines all around')

    def _corner_angles(self) -> np.ndarray:
        """(m, 3) angle of every element at its corners."""
        angles = np.empty((len(self.nodes), 3))
        for corner in range(3):
            tangents = np.einsum('na,mnc->mac', QUADRATIC.read(np.eye(3)[corner])[1], self.nodes)
            others = [other for other in range(3) if other != corner]
            one, two = (np.einsum('a,mac->mc', (np.eye(3)[other] - np.eye(3)[corner])[1:], tangents) for other in others)
            angles[:, corner] = np.arctan2(np.linalg.norm(np.cross(one, two), axis=1), (one * two).sum(axis=1))
        return angles


class NoChart(ValueError):
    """These elements cannot be laid flat as one piece."""


class Patch:
    """Film elements that form one piece without holes: elements (m,), border: its mesh edges in the order of a walk with the
    patch on the left: rows (e,) element, local edge, forward (from the lower to the higher node), wall (an edge line of
    the film)."""

    def __init__(self, faces, elements):
        self.faces, self.elements = faces, elements
        loops = faces.loops
        ends = loops.element_edges[elements]
        edges, first, counts = np.unique(ends, return_index=True, return_counts=True)
        corners = len(np.unique(faces.corners[elements]))
        if corners - len(edges) + len(elements) != 1:
            raise NoChart('holes')
        alone = counts == 1
        rows, sides = np.divmod(first[alone], 3)
        forward = faces.sides[elements[rows]] * _TURNS[sides] > 0
        nodes = loops.edges[edges[alone]]
        starts, stops = np.where(forward, nodes.T, nodes.T[::-1])
        if len(faces.line_corners(elements)):
            raise NoChart('touches an edge line in a point')
        order = np.argsort(starts)
        if (np.diff(starts[order]) == 0).any():
            raise NoChart('touches itself')
        after = order[np.searchsorted(starts[order], stops)]
        way = np.empty(len(starts), dtype=np.int64)
        at = 0
        for index in range(len(way)):
            way[index] = at
            at = after[at]
        if at != 0 or len(np.unique(way)) != len(way):
            raise NoChart('several borders')
        wall = loops.edge_elements[edges[alone], 1] < 0
        if wall.any():
            if wall.all():
                raise NoChart('only edge lines')
            turned = wall[way]
            begins = np.flatnonzero(turned & ~np.roll(turned, 1))
            if len(begins) != 1:
                raise NoChart('several edge lines')
            way = np.roll(way, -begins[0])                                      # the wall comes first
        self.rows, self.edge, self.forward, self.wall = rows[way], sides[way], forward[way], wall[way]
        self.starts = starts[way]


class Chart:
    """A patch laid flat: w = x + i y (count,) at the dofs of `space`, scale (count,) = ln |d w / d x| there. The map keeps
    angles (`scale` smoothed over the tips of flat facets), and lengths at the border as far as it can; a piece of an edge
    line (one at most) lies on y = 0, the film above."""

    def __init__(self, faces, elements, order=ORDER):
        self.faces, self.elements, self.patch = faces, elements, Patch(faces, elements)
        self.space = space = ElementSpace(faces, elements, order)
        patch, shape = self.patch, space.shape
        self.stiffness = space.matrix(space.stiffness_blocks())
        # border nodes (e, order + 1) in the order of the walk
        nodes = space.dofs[patch.rows[:, None], shape.edge_nodes[patch.edge]]
        self.border = np.where(patch.forward[:, None], nodes, nodes[:, ::-1])
        self.wall_nodes = np.unique(self.border[patch.wall]) if patch.wall.any() else np.zeros(0, dtype=np.int64)
        self.rim = np.unique(self.border[~patch.wall])
        self._factor = None                                                     # of the last dofs solved for
        self.load, self.missing = self._curvature()
        flat = self._develop()
        self.scale = self._solved(self.rim, 0.0, -self._spread_load())           # before _map: the same factor
        self._map(flat)
        self._factor = None

    def _solved(self, given, values, load):
        """Solution with these values at the dofs `given`."""
        import scipy.sparse.linalg
        free = np.setdiff1d(np.arange(self.space.count), given)
        result = np.zeros(self.space.count)
        result[given] = values
        if self._factor is None or not np.array_equal(self._factor[0], free):
            self._factor = free, scipy.sparse.linalg.splu(self.stiffness[free][:, free], permc_spec='MMD_AT_PLUS_A',
                                                          diag_pivot_thresh=0.0, options={'SymmetricMode': True})
        result[free] = self._factor[1].solve((load - self.stiffness @ result)[free])
        return result

    def _curvature(self) -> tuple:
        space, faces = self.space, self.faces
        load = space.add(space.bending())
        angles = np.bincount(space.dofs[:, :3].ravel(), faces.angles[self.elements].ravel(), minlength=space.count)
        missing = np.zeros(space.count)
        missing[:len(space.corners)] = 2.0 * math.pi - angles[:len(space.corners)]
        missing[self.border[:, 0]] -= math.pi
        return load, missing

    def _spread_load(self) -> np.ndarray:
        """The load of lap s with the tips spread (module header)."""
        space, faces = self.space, self.faces
        own = faces.corners[self.elements]
        load = self.load + self.missing
        load[:len(space.corners)] -= faces.tips[space.corners]
        shares, weights, _, area = space.rule
        functions = space.shape.read(shares)[0]
        inside = faces.tip_loads[self.elements] @ shares.T
        load += space.add(np.einsum('mq,q,qi->mi', inside * area, weights, functions))
        t, w = gauss_line(space.shape.order + 1)
        chosen = faces.tip_edges[faces.loops.element_edges[self.elements]]
        for side in range(3):
            rows = np.flatnonzero(chosen[:, side])
            if not len(rows):
                continue
            here = faces.edge_shares(side, t)
            # an edge inside the patch belongs to both its elements
            elements = self.elements[rows]
            beside = faces.loops.edge_elements[faces.loops.element_edges[elements, side]]
            twice = np.isin(beside, self.elements).all(axis=1) & (beside >= 0).all(axis=1)
            line = faces.tip_line[own[rows]]
            values = (line @ here.T) * faces.edge_speed(elements, side, t) * np.where(twice, 0.5, 1.0)[:, None]
            local = np.zeros((len(self.elements), space.shape.count))
            local[rows] = np.einsum('eq,q,qi->ei', values, w, space.shape.read(here)[0])
            load += space.add(local)
        return load

    def _develop(self) -> np.ndarray:
        """(e, order + 1) complex: the border laid flat, its lengths kept but for the wall, which becomes straight."""
        space, faces, patch, order = self.space, self.faces, self.patch, self.space.shape.order
        load = self.load + self.missing
        scale = self._solved(self.rim, 0.0, -load)
        turned = self.stiffness @ scale + load                                   # int (turning of the border) N_i
        t, w = gauss_line(order + 3)
        # edge functions at Gauss points in the direction of the walk
        shares = np.stack([1.0 - t, t, np.zeros_like(t)], axis=1)
        line = space.shape.read(shares)[0][:, space.shape.edge_nodes[0]]
        speed, bend = np.empty((len(patch.rows), len(t))), np.empty((len(patch.rows), len(t)))
        for number in range(3):
            own = np.flatnonzero(patch.edge == number)
            elements = self.elements[patch.rows[own]]
            for forward in (True, False):
                part = patch.forward[own] == forward
                at = t if forward else 1.0 - t
                bend[own[part]] = faces.edge_bend(elements[part], number, at)
                speed[own[part]] = faces.edge_speed(elements[part], number, at)
        free = np.flatnonzero(~patch.wall)
        count = len(free) * order + 1 if patch.wall.any() else len(free) * order
        own = (np.arange(len(free))[:, None] * order + np.arange(order + 1)) % count
        dofs = self.border[free]
        right = np.zeros(count)
        right[own] = turned[dofs]
        right[own[:, 0]] -= self.missing[dofs[:, 0]]
        if patch.wall.any():
            right[own[-1, -1]] -= self.missing[dofs[-1, -1]]
        np.add.at(right, own, -np.einsum('eq,q,qi->ei', bend[free], w, line))
        mass = np.zeros((count, count))
        np.add.at(mass, (own[:, :, None], own[:, None, :]), np.einsum('eq,q,qi,qj->eij', speed[free], w, line, line))
        density = np.linalg.solve(mass, right)[own]                              # normal slope of ln scale
        rate = np.zeros_like(bend)
        rate[free] = bend[free] + (density @ line.T) * speed[free]
        length = speed.copy()
        if patch.wall.any():
            wall = np.flatnonzero(patch.wall)
            length[wall] *= np.exp(scale[self.border[wall]] @ line.T)
        corner = self.missing[self.border[:, 0]]
        if patch.wall.any():
            corner = np.where(patch.wall & np.roll(patch.wall, 1), 0.0, corner)
        # integrals from the start of an edge to its Gauss points and nodes
        powers = np.arange(len(t))
        to = np.linalg.inv(t[:, None] ** powers)
        upto = lambda at: (at[:, None] ** (powers + 1) / (powers + 1)) @ to
        whole = rate @ w
        angle = np.cumsum(np.concatenate([[0.0], whole[:-1]]) + np.concatenate([[0.0], corner[1:]]))
        heading = angle[:, None] + rate @ upto(t).T
        steps = (length * np.exp(1j * heading)) @ upto(np.arange(order + 1) / order).T
        places = np.concatenate([[0.0], np.cumsum(steps[:, -1])])
        flat = places[:-1, None] + steps
        lengths = np.where(patch.wall, 0.0, length @ w)
        # what is left open is spread along the border
        passed = np.concatenate([[0.0], np.cumsum(lengths)]) / lengths.sum()
        return flat - places[-1] * (passed[:-1, None] + np.diff(passed)[:, None] * np.arange(order + 1) / order)

    def _map(self, flat) -> None:
        space, sides = self.space, self.faces.sides[self.elements][:, None]
        border = np.zeros(space.count, dtype=complex)
        border[self.border] = flat
        walled = len(self.wall_nodes) > 0
        given = np.unique(self.border)
        first = border.imag if walled else border.real
        if walled:
            first[self.wall_nodes] = 0.0
        first = self._solved(given, first[given], np.zeros(space.count))
        turned = space.add(sides * (first[space.dofs] @ space.turning.T))
        other = self._solved(np.array([self.border[0, 0]]), 0.0, -turned if walled else turned)
        partner = border.real if walled else border.imag
        other += (partner[self.rim] - other[self.rim]).mean()
        self.w = other + 1j * first if walled else first + 1j * other

    def shares_kept(self) -> np.ndarray:
        """(m, n) area ratio of the map over the square of its mean stretch, at the nodes of every
        element: 1 where it keeps angles, <= 0 where it folds."""
        shape = self.space.shape
        metric, area = self.faces.metric(self.elements, shape.shares)
        slopes = np.einsum('qia,mi->mqa', shape.read(shape.shares)[1], self.w[self.space.dofs])
        square = (metric[..., 1, 1] * np.abs(slopes[..., 0]) ** 2 + metric[..., 0, 0] * np.abs(slopes[..., 1]) ** 2
                  - 2.0 * metric[..., 0, 1] * (slopes[..., 0] * slopes[..., 1].conj()).real) / area ** 2
        turn = (slopes[..., 0].conj() * slopes[..., 1]).imag * self.faces.sides[self.elements][:, None] / area
        return turn / (0.5 * square)
