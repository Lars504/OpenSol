"""ChartFlow: the flow of point vortices and currents on a film over bent faces, for vortices that move: one factor for all
places, closed forms in charts (film_charts) near every vortex. Host numpy, scipy inside functions."""
# Vortices that move on 3D films use it (vortex_motion_surface). Vortices that stay: vortex_flow_surface, whose signs,
# edge lines, handle loops and quanta are the ones here.
#
# div(grad psi / D) = kappa sum n_i delta_i, v = n x grad psi / D, D = rho_s d, psi constant on every edge line. In a chart w
# of a patch P around vortex i, q = sqrt(D), S_i = ln|w - w_i| (less the image ln|w - conj(w_i)| where the patch ends on an
# edge line, y = 0, and less a constant elsewhere):
#     psi = sum L_i + rest,   L_i = c_i q S_i in P, its nodal values in the elements around P,   c_i = kappa n_i q_i / (2 pi),
#     int grad rest . grad N / D = -kappa n_i N(w_i) - int grad L_i . grad N / D
#         = -(c_i / q_i) closed integral over the border of P of N d arg(w - w_i)
#         - c_i int_P [(1 / q - 1 / q_i) grad S + S grad q / q^2] . grad N - the same matrix on the nodal values around P.
# So every place has the same matrix, and all vortices together take one solution. With a0 the core radius
#     E = (sum psi_line C_line + sum over handles - kappa sum n_i psi(a0 from w_i)) / 2.
#
# Even D (`_Even`): near vortex i  psi - (all logarithms in its chart) - wall value is harmonic: a polynomial through many
# nodes gives it and its slope at w_i, far better than the elements.
#
# Uneven D (`_Around`): the energy of the mesh itself, and its slope. With b the right sides above and x the unknowns,
#     E = (all pairs of L) + b . x / 2 is stationary in x: d E / d w_i is what E changes by with L_i and b_i at fixed x,
# in closed form and without another solution. So friction and energy belong together by construction, however coarse the
# mesh; kappa n_i D v_i = that slope turned by 90 degrees. This takes that
#   - D is one function everywhere: the square of the quadratic that has sqrt(D) at the nodes (`roots`); then q S is
#     continuous and a constant times q is known exactly. c_i and its slope come from it at w_i;
#   - the matrix and the integrals here use the same rule in an element (`rules`): else a constant times q costs energy;
#   - what is singular at w_i is integrated on triangles cut finer towards it, and around it along rays (`graded`, `around`).
#     Their part of the slope is the one difference: of these integrals alone, for w_i a little to all sides.
# Vortices of other charts lie in the elements around P or beyond: their L is between the nodes not what its nodal values say
# (`between_nodes`), and that of i jumps at the border of P (`_border`).
# The slope of D jumps by [D'] at a sharp edge of the solid, a little at every mesh edge: the slope of E then goes as
# [D'] ln(distance / a0), up to a core radius from the edge (`_off_edges`).
# A place with 0 quanta reads the flow there.
#
# Sharp bends of the solid. psi, D and ln|dw/dx| go on over them, their slopes jump, so a vortex on one has two speeds. A
# mover may keep a place on its own smooth face: beyond the bend it is read there as if that face went on (shares < 0),
# up to EXTENDED elements. `on_bend` gives the nearest place of a bend, `beyond_bend` the same place read on the other
# face, ChartSolution.behind the solution read there.
import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .film_charts import Chart, ElementSpace, FilmFaces, NoChart, QUADRATIC, gauss_line, gauss_triangle
from .laws import CIRCULATION_QUANTUM
from .surface_loops import place_of
from .vortex_flow import UNIFORM_TOLERANCE

_TWO_PI = 2.0 * math.pi
SIZE = 5.0                     # radius of a chart x the largest side of the element in its middle, to begin with
SHRINK, TRIALS = 0.8, 8        # a patch with a hole in it is made smaller by this, one too shallow larger, this often
SMALL = 4.0, 3.0               # radii tried last: beside elements much larger than the own one a small patch can be deeper
FOLDED = 0.5                   # least share of an element's area in a chart that keeps angles
DEEP = 2.0                     # elements to the border of its chart below which a vortex is never read
ROOM = 0.1                     # what the middle of a chart needs above that, for a step to have a place
SETTLED = 3.0                  # and from which on it keeps its chart (less where the middle has not much more)
AIMED = 3.3                    # what the middle of a new chart should have
READ_REACH = 0.65              # reach of a chart: x the distance from its middle to the border
FIT_ORDER = 8                  # harmonic polynomials there
INNER, OUTER = 0.6, 0.9        # shares of that reach within which a vortex keeps its chart, and may be read at all
RULES, STEEP = (3, 4, 6), (1.4, 2.0)   # points per direction of integrals over elements with an uneven D, and the ratios of
#                                its largest to its least sqrt(D) from which on an element gets the next of them
BESIDE = 0.15                  # heights of a triangle: a vortex this far beside it counts as within
CUT_RULE = 4                   # and in the triangles of elements that are cut
GRADED, LEVELS = 1.2, 10       # triangles nearer to a vortex than this x their size are cut in four there, this often at most
RAYS, OUTWARDS = 6, 6          # Gauss points on half an edge seen from the vortex, and along a ray to it
BETWEEN = 2.5                  # sizes of elements around a vortex in which its logarithm is more than its values at the nodes
WITHIN = 1e-5                  # of the way to the centre of its element: a vortex on the border of a patch
ACROSS = 24                    # Gauss points on an edge of the border of a patch beside a vortex of another
BUNCHED = 2                    # rays: r = t^this at Gauss points t
STEP = 3e-3                    # x the distance of a vortex to the next mesh edge, of the differences around it
NEAREST = 1e-14                # [m], far below any core
EXTENDED = 1.0                 # element: how far beyond its face a place is still read on it


@dataclass(frozen=True, eq=False)
class Places:
    """Points of the film, each (n,): chart number, w complex place in it, element film element, shares (n, 3)
    barycentrics there."""
    chart: np.ndarray
    w: np.ndarray
    element: np.ndarray
    shares: np.ndarray

    def __len__(self) -> int:
        return len(self.w)

    def take(self, rows) -> 'Places':
        return Places(self.chart[rows], self.w[rows], self.element[rows], self.shares[rows])


class TooCoarse(ValueError):
    """The mesh around a place leaves no chart in which a vortex there can be followed."""


class _FlowChart:
    """A Chart with what ChartFlow reads in it; nodes (k,) of the flow's space in it."""

    def __init__(self, flow, elements, element, shares):
        self.chart = chart = Chart(flow.faces, elements)
        space, shape = flow.space, flow.space.shape
        self.position = np.full(space.dofs.shape[0], -1, dtype=np.int64)
        self.position[elements] = np.arange(len(elements))
        self.walled = len(chart.wall_nodes) > 0
        dofs = space.dofs[elements]
        self.nodes, first = np.unique(dofs, return_index=True)
        values = chart.w[chart.space.dofs] @ chart.space.shape.read(shape.shares)[0].T
        self.w = values.ravel()[first]
        patch = chart.patch
        border = dofs[patch.rows[:, None], shape.edge_nodes[patch.edge]]
        border = np.where(patch.forward[:, None], border, border[:, ::-1])
        self.border = border[~patch.wall]
        self.rim = np.unique(self.border)
        rim_w = np.empty(space.count, dtype=complex)
        rim_w[self.nodes] = self.w
        self.rim_w = rim_w[self.rim]
        self.rim_at, self.border_at = np.searchsorted(self.nodes, self.rim), np.searchsorted(self.nodes, self.border)
        self.wall_at = int(np.searchsorted(self.nodes, border[0, 0])) if self.walled else -1
        # the border at Gauss points: w, d w, functions of the flow's space
        t, weights = gauss_line(6)
        along = np.stack([1.0 - t, t, np.zeros_like(t)], axis=1)
        fine = chart.space.shape
        edge, slope = (part[:, fine.edge_nodes[0]] for part in fine.read(along))
        own = chart.w[chart.border[~patch.wall]]
        self.way, self.way_step = own @ edge.T, own @ slope[..., 0].T * weights
        self.way_functions = shape.read(along)[0][:, shape.edge_nodes[0]]
        self.way_ends = own
        self.face_of = flow.faces.face_numbers[elements]                          # between sharp bends
        self._bends(flow)
        self._outside(flow)
        self._uneven(flow, dofs)
        # size of the elements at the border, in the chart
        sides = chart.w[chart.space.dofs[:, :3]]
        sides = np.abs(sides - np.roll(sides, 1, axis=1)).max(axis=1)
        largest = np.zeros(space.count)
        np.maximum.at(largest, dofs, np.broadcast_to(sides[:, None], dofs.shape))
        self.rim_sizes = largest[self.rim]
        self._turns(flow)
        self.uniform = flow.uniform
        self.middle = self.read_map(element, shares)[0]
        edge = np.concatenate([self.rim_w, self.rim_w.conj()]) if self.walled else self.rim_w
        self.reach = READ_REACH * float(np.abs(edge - self.middle).min())
        # logarithms are taken against this size, so that they are small where the patch ends
        self.base = 0.0 if self.walled else float(np.log(np.abs(self.rim_w - self.middle)).mean())
        if self.uniform:
            self._fit()
        middle = float(self.depth(self.middle)[0])
        self.deep = min(SETTLED, max(0.5 * (DEEP + middle), 0.9 * middle))

    def _bends(self, flow) -> None:
        """The mesh edges on sharp bends between two elements of the chart: bends (b,), their nodes in the chart in the order
        from the lower to the higher film dof (b, order + 1), and the faces beside them (b, 2)."""
        loops, elements, shape = flow.faces.loops, self.chart.elements, self.chart.space.shape
        edges = np.unique(loops.element_edges[elements])
        edges = edges[loops.creases[edges]]
        inside = self.position[loops.edge_elements[edges]] >= 0
        self.bends = edges = edges[inside.all(axis=1)]
        rows = self.position[loops.edge_elements[edges, 0]]
        self.bend_w = self.chart.w[self.chart.space.dofs[rows[:, None], shape.edge_nodes[loops._local[edges, 0]]]]
        self.bend_faces = flow.faces.face_numbers[loops.edge_elements[edges]]
        t = np.arange(shape.order + 1) / shape.order
        self.bend_powers = np.linalg.inv(t[:, None] ** np.arange(len(t))).T                # nodal values @ this: powers of t

    def on_bend(self, place, face, near=-1) -> tuple:
        """(place in `bends` or -1, share t of its length, w there, dw / dt) of the point of the sharp bends around the
        smooth face `face` nearest to `place`; near >= 0: only along the bend that this mesh edge lies on."""
        own = np.flatnonzero((self.bend_faces == face).any(axis=1))
        if near >= 0:
            pair = np.sort(self.bend_faces[self.bends == near][0])
            own = own[(np.sort(self.bend_faces[own], axis=1) == pair).all(axis=1)]
        if not len(own):
            return -1, 0.0, 0j, 0j
        first, last = self.bend_w[own, 0], self.bend_w[own, -1]
        way = last - first
        share = np.clip(((place - first) * way.conj()).real / np.abs(way) ** 2, 0.0, 1.0)
        away = np.abs(first + share * way - place)
        best, result = math.inf, None
        for index in np.argsort(away, kind='stable')[:3]:
            powers, t = self.bend_w[own[index]] @ self.bend_powers, float(share[index])
            orders = np.arange(len(powers))
            for _ in range(20):
                value = t ** orders @ powers
                slope = (orders[1:] * t ** orders[:-1]) @ powers[1:]
                step = ((place - value) * np.conj(slope)).real / abs(slope) ** 2
                after = min(max(t + step, 0.0), 1.0)
                done, t = abs(after - t) < 1e-14, after
                if done:
                    break
            value, slope = t ** orders @ powers, (orders[1:] * t ** orders[:-1]) @ powers[1:]
            if abs(value - place) < best:
                best, result = abs(value - place), (int(own[index]), t, complex(value), complex(slope))
        return result

    def _uneven(self, flow, dofs) -> None:
        """Where the superfluid mass is uneven: root = sqrt(D) at the nodes, and the points of the integrals over the patch."""
        self.root = flow.roots[self.nodes]
        self.where, self.shape = np.searchsorted(self.nodes, dofs), flow.space.shape
        self.rules = flow.rules[self.chart.elements]
        self.sizes = np.abs(self.chart.w[self.chart.space.dofs[:, [1, 2, 2]]] - self.chart.w[self.chart.space.dofs[:, [0, 0, 1]]])
        self.sizes, self.centres = self.sizes.max(axis=1), self.chart.w[self.chart.space.dofs[:, :3]].mean(axis=1)
        if flow.uniform:
            return
        self.points = self.sample(*_gauss_points(self.rules, np.arange(len(dofs))))

    def sample(self, rows, shares, weights) -> '_Sample':
        """Points at shares (k, 3) of the elements `rows` (k,) of the chart, their weights of sum 1 / 2 per element."""
        fine, own = self.chart.space.shape.read(shares), self.chart.w[self.chart.space.dofs[rows]]
        by = np.einsum('kia,ki->ka', fine[1], own)
        size = (by[:, 0].conj() * by[:, 1]).imag
        functions, slopes = self.shape.read(shares)
        slopes = 1j * (by[:, :1] * slopes[..., 1] - by[:, 1:] * slopes[..., 0]) / size[:, None]
        nodes = self.where[rows]
        roots = self.root[nodes]
        over = 1.0 / (functions * roots).sum(axis=1)
        return _Sample((fine[0] * own).sum(axis=1), np.abs(size) * weights, over, (slopes * roots).sum(axis=1) * over, rows,
                       nodes, slopes)

    def graded(self, w) -> tuple:
        """(points for integrals over the patch, finer towards the places w (n,), but without the triangles in or beside which
        these lie; of those (t,): the element, corners (t, 3, 3) in its barycentrics, the place)."""
        near = (np.abs(self.centres[:, None] - w) < GRADED * self.sizes[:, None]).any(axis=1)
        at = np.flatnonzero(near)
        corners, share = np.broadcast_to(np.eye(3), (len(at), 3, 3)), np.ones(len(at))
        own_w = self.chart.w[self.chart.space.dofs]
        # all places in the barycentrics of all these elements, where they are not far
        spots = np.full((len(at), len(w), 3), -1.0)
        t, i = np.nonzero(np.abs(self.centres[at][:, None] - w) < GRADED * self.sizes[at][:, None])
        with np.errstate(all='ignore'):
            found = self._place_in(np.full((len(t), 3), 1.0 / 3.0), own_w[at[t]], w[i])
        good = np.isfinite(found).all(axis=1)
        spots[t[good], i[good]] = found[good]
        kept, whose = [], [(np.zeros(0, dtype=np.int64), np.zeros((0, 3, 3)), np.zeros(0, dtype=np.int64))]
        for level in range(LEVELS + 1):
            places = np.einsum('kci,ki->kc', self.chart.space.shape.read(corners)[0], own_w[at])
            size = np.abs(places - np.roll(places, 1, axis=1)).max(axis=1)
            close = np.abs(places.mean(axis=1)[:, None] - w) < GRADED * size[:, None]
            depth = np.einsum('kni,kic->knc', spots, np.linalg.inv(corners)).min(axis=2)
            inside = close & (depth > -BESIDE)
            # integrated along rays from a vortex: once no other is near
            rays = inside.any(axis=1) & ((close.sum(axis=1) == 1) | (level == LEVELS))
            split = close.any(axis=1) & ~rays & (level < LEVELS)
            leaf = ~split & ~rays
            whose.append((at[rays], corners[rays], np.argmax(np.where(inside, depth, -np.inf), axis=1)[rays]))
            counts = self.rules[at[leaf]] if not level else np.full(int(leaf.sum()), CUT_RULE)
            kept.append(_gauss_points(counts, at[leaf], corners[leaf], share[leaf]))
            if not split.any():
                break
            a, b, c = np.moveaxis(corners[split], 1, 0)
            ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
            corners = np.concatenate([np.stack(own, axis=1) for own in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
            at, share, spots = np.tile(at[split], 4), np.tile(0.25 * share[split], 4), np.tile(spots[split], (4, 1, 1))
        kept = [np.concatenate(part) for part in zip(*kept)]
        fine, own = self.sample(*kept), tuple(np.concatenate(part) for part in zip(*whose))
        return _Sample.joined([self.points.take(~near[self.points.rows]), fine]), *own

    def around(self, rows, corners, w) -> tuple:
        """(points, (n, p) numbers of them, z - w at them) for integrals over triangles (corners (n, 3, 3) in the elements
        `rows`) of what is singular as 1 / r or ln r / r at a place w (n,) in or close to each: rays from it, denser where
        an edge is close. All is reckoned from w, so that differences between places close together are not lost in rounding."""
        own = self.chart.w[self.chart.space.dofs[rows]] - w[:, None]
        shares = self._place_in(corners.mean(axis=1), own, 0.0)
        by = np.einsum('nia,ni->na', self.chart.space.shape.read(shares)[1], own)
        ways = corners - shares[:, None]                                                    # to the corners
        flat = ways[..., 1] * by[:, None, 0] + ways[..., 2] * by[:, None, 1]
        begin, step = flat, np.roll(flat, -1, axis=1) - flat                                 # edges in w, seen from there
        length = np.abs(step)
        foot = -(step.conj() * begin).real / length ** 2
        away = np.maximum(np.abs((step.conj() * begin).imag) / length ** 2, 1e-12)
        low, high = np.arcsinh(-foot / away), np.arcsinh((1.0 - foot) / away)
        middle = np.where((low < 0.0) & (high > 0.0), 0.0, 0.5 * (low + high))
        t, weights = gauss_line(RAYS)
        turns = np.concatenate([low[..., None] + (middle - low)[..., None] * t,
                                middle[..., None] + (high - middle)[..., None] * t], axis=-1)
        spread = np.concatenate([(middle - low)[..., None] * weights, (high - middle)[..., None] * weights], axis=-1)
        along, spread = foot[..., None] + away[..., None] * np.sinh(turns), away[..., None] * np.cosh(turns) * spread
        t, weights = gauss_line(OUTWARDS)
        t, weights = t ** BUNCHED, BUNCHED * t ** (2 * BUNCHED - 1) * weights                         # r dr
        ends = ways[:, :, None] + along[..., None] * (np.roll(ways, -1, axis=1) - ways)[:, :, None]                 # (n, 3, a, 3)
        # twice the area of the triangle (place, edge) in shares of the element
        after = np.roll(ways, -1, axis=1)
        area = ways[..., 1] * after[..., 2] - ways[..., 2] * after[..., 1]
        places = shares[:, None, None, None] + t[:, None] * ends[..., None, :]
        weight = area[..., None, None] * spread[..., None] * weights
        weight = weight * np.sign(weight.sum(axis=(1, 2, 3)))[:, None, None, None]
        count = weight[0].size
        rows, places = np.repeat(rows, count), places.reshape(-1, 3)
        apart = (self.chart.space.shape.read(places)[0] * np.repeat(own, count, axis=0)).sum(axis=1)
        return self.sample(rows, places, weight.ravel()), np.arange(weight.size).reshape(-1, count), apart

    def _outside(self, flow) -> None:
        """Rows (nodes) and values of int (1/D) grad N_i . grad (function that is N_r outside the patch, r on the rim)."""
        import scipy.sparse
        space = flow.space
        number = np.full(space.count, -1, dtype=np.int64)
        number[self.rim] = np.arange(len(self.rim))
        beside = np.flatnonzero((number[space.dofs] >= 0).any(axis=1) & (self.position < 0))
        dofs, blocks = space.dofs[beside], flow.blocks[beside]
        columns = np.broadcast_to(number[dofs][:, None], blocks.shape)
        rows, here = np.broadcast_to(dofs[:, :, None], blocks.shape), columns >= 0
        used, at = np.unique(rows[here], return_inverse=True)
        self.outside_rows = used
        self.outside = scipy.sparse.csr_matrix((blocks[here], (at, columns[here])), shape=(len(used), len(self.rim))).toarray()
        # the same with the fields around handles
        self.outside_loops = np.zeros((len(flow.strips), len(self.rim)))
        for loop, (rows, values) in enumerate(flow.strips):
            away = self.position[rows] < 0
            rows, values = rows[away], values[away]
            local = np.einsum('kij,kj->ki', flow.blocks[rows], values)
            columns = number[space.dofs[rows]]
            here = columns >= 0
            np.add.at(self.outside_loops[loop], columns[here], local[here])

    def _turns(self, flow) -> None:
        """(loops, m) whole numbers that make the function w_l of every handle loop one without jumps on the patch, and
        that function at its nodes (loops, k)."""
        elements, position = self.chart.elements, self.position
        count = len(flow.strips)
        self.offsets, self.steps = np.zeros((count, len(elements))), np.zeros((count, len(self.nodes)))
        if not count:
            return
        values = np.zeros((count, len(elements), flow.space.shape.count))
        for loop, (rows, local) in enumerate(flow.strips):
            here = position[rows] >= 0
            values[loop, position[rows[here]]] = local[here]
        corners = flow.faces.corners[elements]
        beside = flow.faces.loops.edge_elements[flow.faces.loops.element_edges[elements]]
        done, waiting = np.zeros(len(elements), dtype=bool), [0]
        done[0] = True
        while waiting:
            at = waiting.pop()
            for other in position[beside[at][beside[at] >= 0]]:
                if other < 0 or done[other]:
                    continue
                mine, its = np.nonzero(corners[at][:, None] == corners[other])
                jump = (self.offsets[:, at, None] + values[:, at, mine]) - values[:, other, its]
                self.offsets[:, other] = np.rint(jump[:, 0])
                done[other] = True
                waiting.append(other)
        dofs = flow.space.dofs[elements]
        where = np.searchsorted(self.nodes, dofs)
        self.steps[:, where] = values + self.offsets[..., None]

    def between_nodes(self, w, scale, points, kernels) -> tuple:
        """What L = sqrt(D) S of a vortex at w is beside its values at the nodes: film elements (t,) around it and
        int (1 / D) grad N . grad (L - its quadratic there) for their functions N (t, i); points: finer towards w, kernels:
        S and its slopes there."""
        only = np.flatnonzero(np.abs(self.centres - w) < BETWEEN * self.sizes)
        own = np.full(len(self.centres), -1, dtype=np.int64)
        own[only] = np.arange(len(only))
        own = own[points.rows]
        kept = np.flatnonzero(own >= 0)
        points, own, (value, field) = points.take(kept), own[kept], (part[kept] for part in kernels)
        nodal = (self.root * self.logarithms(np.array([w]), scale)[:, 0])[self.where[only]]
        between = points.over * (field.conj() + value * points.lean) - points.over ** 2 * (points.slopes * nodal[own]).sum(axis=1)
        whole = np.zeros((len(only), self.shape.count))
        np.add.at(whole, own, ((points.area * between.conj())[:, None] * points.slopes).real)
        return self.chart.elements[only], whole

    def _place_in(self, shares, nodes, w) -> np.ndarray:
        """(n, 3) barycentrics of the places w (n,) in elements with nodes (n, i) in the chart, from a guess close by."""
        for _ in range(8):
            values, slopes = self.chart.space.shape.read(shares)
            by, away = np.einsum('nia,ni->na', slopes, nodes), w - (values * nodes).sum(axis=1)
            size = (by[:, 0].conj() * by[:, 1]).imag
            step = np.stack([(away.conj() * by[:, 1]).imag, (by[:, 0].conj() * away).imag], axis=1) / size[:, None]
            shares = shares + np.stack([-step.sum(axis=1), step[:, 0], step[:, 1]], axis=1)
            if not np.abs(step).max(initial=0.0) > 1e-8:                         # the next is about the square
                break
        return shares

    def kernels(self, z, w, apart=None) -> tuple:
        """((k, n) S = ln |z - w| less that of the image behind a wall or `base`, the same of d S / d x - i d S / d y); (k,)
        with `apart`: of pairs z, w (k,) that lie so far apart."""
        if apart is None:
            z = z[:, None]
            apart = z - w
        apart = np.where(apart == 0.0, NEAREST, apart)                    # rays to an edge through the vortex, of no weight
        value, field = np.log(np.abs(apart)) - self.base, 1.0 / apart
        if self.walled:
            behind = 1.0 / (z - w.conj())
            value, field = value + np.log(np.abs(behind)), field - behind
        return value, field

    def read_map(self, elements, shares) -> tuple:
        """(w, d w by the second and third barycentric (n, 2), ln scale, its slopes (n, 2)) at places."""
        chart = self.chart
        rows = self.position[np.atleast_1d(elements)]
        values, slopes = chart.space.shape.read(np.atleast_2d(shares))
        dofs = chart.space.dofs[rows]
        return ((values * chart.w[dofs]).sum(axis=1), np.einsum('nia,ni->na', slopes, chart.w[dofs]),
                (values * chart.scale[dofs]).sum(axis=1), np.einsum('nia,ni->na', slopes, chart.scale[dofs]))

    def logarithms(self, w, scale) -> np.ndarray:
        """(k, n) S of `kernels` at the nodes w'. A node in the vortex counts as NEAREST
        away on the film, the same in every chart (scale: ln |d w / d x| at w)."""
        values = np.log(np.maximum(np.abs(self.w[:, None] - w), NEAREST * np.exp(scale)))
        if self.walled:
            values -= np.log(np.maximum(np.abs(self.w[:, None] - w.conj()), NEAREST * np.exp(scale)))
        return values - self.base

    def _fit(self) -> None:
        """What turns values at the nodes near the middle into a harmonic polynomial there; behind a wall the values are
        mirrored."""
        here = np.flatnonzero(np.abs(self.w - self.middle) < self.reach)
        behind = np.zeros(0, dtype=np.int64)
        if self.walled:
            behind = np.flatnonzero((np.abs(self.w.conj() - self.middle) < self.reach) & (self.w.imag > 1e-9 * self.reach))
        z = (np.concatenate([self.w[here], self.w[behind].conj()]) - self.middle) / self.reach
        weights = np.sqrt(1.0 - 0.9 * np.abs(z) ** 2)
        table = _harmonics(z)[0]
        if len(z) < table.shape[1]:
            raise NoChart('too few points')
        self.fit_here, self.fit_behind = here, behind
        self.fit = np.linalg.pinv(table * weights[:, None], rcond=1e-10) * weights

    def beside_border(self, w) -> tuple:
        """(points of `way` on the edges of the border that lie close to a vortex at w, and what its S and d arg have to be there
        so that sums over them with smooth functions are the integrals)."""
        ends = self.way_ends[:, [0, -1]]
        size = np.abs(ends[:, 1] - ends[:, 0])
        edges = np.flatnonzero(np.abs(ends - w).min(axis=1) < BETWEEN * size)
        t, weights = _towards(ends[edges, 0], ends[edges, 1], w)
        along, fine = np.stack([1.0 - t, t, np.zeros_like(t)], axis=-1).reshape(-1, 3), self.chart.space.shape
        edge, slope = (part[:, fine.edge_nodes[0]].reshape(*t.shape, len(fine.edge_nodes[0])) for part in (
            fine.read(along)[0], fine.read(along)[1][..., 0]))
        own = self.way_ends[edges][:, None]
        value, field = self.kernels((own * edge).sum(axis=-1).ravel(), np.array([w]))
        angle = ((own * slope).sum(axis=-1) * field.reshape(t.shape)).imag * weights
        # onto the points of `way`: the polynomials that are 1 at one of them
        points, sums = gauss_line(self.way.shape[1])
        apart = points[:, None] - points + np.eye(len(points))
        between = np.stack([np.delete((t[..., None] - points) / apart[p], p, axis=-1).prod(axis=-1)
                            for p in range(len(points))], axis=-1)
        at = edges[:, None] * len(points) + np.arange(len(points))
        return (at.ravel(), (((value.reshape(t.shape) * weights)[..., None] * between).sum(axis=1) / sums).ravel(),
                (angle[..., None] * between).sum(axis=1).ravel())

    def depth(self, w) -> np.ndarray:
        """(n,) elements between w (n,) and the border of the chart."""
        return (np.abs(np.asarray(w)[:, None] - self.rim_w) / self.rim_sizes).min(axis=1)

    def readable(self, w, slack=0.0) -> np.ndarray:
        """(n,) bool; slack: for places that were in the chart before rounding."""
        return (self.depth(w) >= DEEP - slack) & (np.abs(w - self.middle) <= (OUTER + slack) * self.reach)

    def find(self, w, faces=None) -> tuple:
        """(film element or -1, shares) of places w (n,) in the chart; faces (n,): the smooth face on which each is read, also
        a little beyond its bends."""
        corners = self.chart.w[self.chart.space.dofs[:, :3]]
        found, result = np.full(len(w), -1, dtype=np.int64), np.zeros((len(w), 3))
        for index, place in enumerate(w):
            if not np.isfinite(place):
                continue
            a, b, c = corners.T
            area = ((b - a).conj() * (c - a)).imag
            share = np.stack([((c - b).conj() * (place - b)).imag, ((a - c).conj() * (place - c)).imag,
                              ((b - a).conj() * (place - a)).imag], axis=1) / area[:, None]
            depth = share.min(axis=1)
            for row in np.argsort(-depth, kind='stable')[:6]:
                own = self._shares_in(row, share[row], place)
                if own.min() > -1e-10:
                    found[index], result[index] = self.chart.elements[row], own
                    break
            if faces is None or found[index] < 0 or self.face_of[row] == faces[index]:
                continue
            found[index], best = -1, -EXTENDED
            mine = np.flatnonzero(self.face_of == faces[index])
            for row in mine[np.argsort(-depth[mine], kind='stable')[:4]]:
                own = self._shares_in(row, share[row], place)
                if np.isfinite(own).all() and own.min() > best:
                    found[index], result[index], best = self.chart.elements[row], own, own.min()
        return found, result

    def _shares_in(self, row, share, place) -> np.ndarray:
        """(3,) barycentrics of a place in the bent element `row` of the chart, also outside of it."""
        shape, nodes, own = self.chart.space.shape, self.chart.w[self.chart.space.dofs[row]], share.copy()
        for _ in range(8):
            values, slopes = shape.read(own)
            away, by = place - values @ nodes, slopes.T @ nodes
            size = (by[0].conj() * by[1]).imag
            step = np.array([(away.conjugate() * by[1]).imag, (by[0].conjugate() * away).imag]) / size
            own += [-step.sum(), *step]
            if not np.abs(step).max() < 10.0:
                return np.full(3, np.nan)
            if np.abs(step).max() < 1e-14:
                break
        return own if np.abs(step).max() < 1e-9 else np.full(3, np.nan)


class ChartFlow:
    """Module header. loops: SurfaceLoops; mass_thickness: D [kg/m^2] at the film dofs; handles, free_lines: as
    SurfaceFlow takes them. Places keep the number of their chart; charts are made where vortices come and
    stay for the life of the flow."""

    def __init__(self, loops, mass_thickness, handles=(), free_lines=(-1,), order=2):
        self.loops, self.film, self.name, self.free_lines = loops, loops.space, loops.name, list(free_lines)
        self.faces = FilmFaces(loops)
        thickness = np.asarray(mass_thickness, dtype=np.float64)
        if thickness.shape != (self.film.n_dofs,) or not (np.isfinite(thickness).all() and (thickness > 0.0).all()):
            raise ValueError(f'{self.name}: the superfluid mass per area must be > 0 at all '
                             f'{self.film.n_dofs} points of the film')
        self.uniform = bool(np.ptp(thickness) <= UNIFORM_TOLERANCE * thickness.max())
        if self.uniform:
            thickness = np.full(self.film.n_dofs, float(thickness.mean()))
        self.mass_field = thickness
        self.space = space = ElementSpace(self.faces, np.arange(self.film.n_elements), order)
        local = thickness[self.film.element_dofs]
        self.roots = np.empty(space.count)
        self.roots[space.dofs] = np.sqrt(local @ QUADRATIC.read(space.shape.shares)[0].T)
        self.rules = np.full(self.film.n_elements, order + 1)
        if not self.uniform:
            # the rules of the charts: then a constant x sqrt(D) in the logarithms changes nothing
            local = self.roots[space.dofs]
            self.rules = np.array(RULES)[np.searchsorted(STEEP, local.max(axis=1) / local.min(axis=1))]
        self.blocks = np.empty((self.film.n_elements, space.shape.count, space.shape.count))
        for count in np.unique(self.rules):
            rows = np.flatnonzero(self.rules == count)
            some = ElementSpace(self.faces, rows, order)
            some.points_per_direction = count
            self.blocks[rows] = some.stiffness_blocks((self.roots[space.dofs[rows]] @ space.shape.read(some.rule[0])[0].T) ** -2)
        self.line_of_node = np.full(space.count, -1, dtype=np.int64)
        edge_line = np.full(len(loops.edges), -1, dtype=np.int64)
        for number, line in enumerate(loops.lines):
            edge_line[line['edges']] = number
        for side in range(3):
            own = edge_line[loops.element_edges[:, side]]
            rows = np.flatnonzero(own >= 0)
            self.line_of_node[space.dofs[rows][:, space.shape.edge_nodes[side]]] = own[rows, None]
        self._strips(handles)
        self._factorize()
        self.charts, self._beside, self._moments = [], None, None

    # ---- the system ----
    def _strips(self, handles) -> None:
        """Per loop around a handle: its elements and the values of w_l at their nodes (vortex_flow_surface)."""
        loops, self.strips = self.loops, []
        for elements, edges in handles:
            values = []
            for element, entered, left in zip(elements.tolist(), np.roll(edges, 1).tolist(), edges.tolist()):
                ends = [set(loops.edges[edge].tolist()) for edge in (entered, left)]
                corner = int(np.flatnonzero(loops.corner_dofs[element] == (ends[0] & ends[1]).pop())[0])
                side = loops._left[left, 0 if loops.edge_elements[left, 0] == element else 1]
                on_left = (loops.edges[left, 1] == loops.corner_dofs[element, corner]) == (side > 0)
                share = self.space.shape.shares[:, corner]
                values.append(share if on_left else 1.0 - share)
            self.strips.append((np.asarray(elements), np.array(values)))

    def _factorize(self) -> None:
        import scipy.sparse
        from ...solvers.sparse_direct import SparseDirectSolver
        space, loops, count = self.space, self.loops, self.space.count
        stiffness = space.matrix(self.blocks)
        unknown, free = np.full(count, -1, dtype=np.int64), self.line_of_node < 0
        for part in np.flatnonzero(np.array(self.free_lines) < 0):
            free[space.dofs[np.flatnonzero(loops.part_of_element == part)[0], 0]] = False
        unknown[free] = np.arange(int(free.sum()))
        held = np.array([number not in self.free_lines for number in range(len(loops.lines))], dtype=bool)
        self._line_unknowns = np.full(len(loops.lines), -1, dtype=np.int64)
        self._line_unknowns[held] = int(free.sum()) + np.arange(int(held.sum()))
        on_line = self.line_of_node >= 0
        unknown[on_line] = self._line_unknowns[self.line_of_node[on_line]]
        used, size = np.flatnonzero(unknown >= 0), int(free.sum()) + int(held.sum())
        self._spread = scipy.sparse.csr_matrix((np.ones(len(used)), (used, unknown[used])), shape=(count, size))
        self._gather = self._spread.T.tocsr()
        reduced = (self._gather @ stiffness @ self._spread).tocsr()
        reduced.sort_indices()
        self._factor = SparseDirectSolver(backend='cpu').factorize_host(reduced, real=True, symmetric=True,
                                                                       positive_definite=True)
        self.n_solves = 0
        number = len(self.strips)
        if number:
            columns, gram = np.zeros((count, number)), np.zeros((number, number))
            for index, (rows, values) in enumerate(self.strips):
                local = np.einsum('kij,kj->ki', self.blocks[rows], values)
                np.add.at(columns[:, index], space.dofs[rows], local)
                image = np.zeros(space.dofs.shape)
                np.add.at(image, rows, local)
                gram[:, index] = [float((image[own] * other).sum()) for own, other in self.strips]
            self._loop_columns = self._gather @ columns
            self._loop_answers = np.stack([self._factor.solve_host(column) for column in self._loop_columns.T], axis=1)
            self._loop_inverse = np.linalg.inv(gram - self._loop_columns.T @ self._loop_answers)

    # ---- places ----
    def locate(self, points) -> Places:
        """Places of the film points nearest to points (n, 3) [m]."""
        found = [self.loops.locate(point)[1:3] for point in np.asarray(points, dtype=np.float64).reshape(-1, 3)]
        return self._places(np.array([one[0] for one in found], dtype=np.int64),
                            np.array([one[1] for one in found]).reshape(-1, 3))

    def _places(self, elements, shares) -> Places:
        """In the chart where each lies deepest, a new one where none is deep enough."""
        numbers, w = np.empty(len(elements), dtype=np.int64), np.empty(len(elements), dtype=complex)
        for index, (element, share) in enumerate(zip(elements.tolist(), shares)):
            numbers[index], w[index] = self._chart_for(element, share)
        return Places(numbers, w, elements, shares)

    def _chart_for(self, element, share) -> tuple:
        best, deepest, at = -1, 0.0, None
        for number, chart in enumerate(self.charts):
            if chart.position[element] >= 0:
                w = chart.read_map(element, share)[0]
                depth = chart.depth(w)[0] if abs(w[0] - chart.middle[0]) < INNER * chart.reach else 0.0
                if depth > max(deepest, chart.deep):
                    best, deepest, at = number, depth, w[0]
        if best >= 0:
            return best, at
        chart = self._new_chart(element, share)
        self.charts.append(chart)
        return len(self.charts) - 1, chart.middle[0]

    def step(self, places, steps, faces=None, bends=None) -> tuple:
        """(places after the steps d w (n,), crossed (loops, n)); faces (n,): the smooth face each is read on
        (_FlowChart.find), bends (n,): mesh edge of the sharp bend that each stays on, -1: none.
        Whoever moves vortices with quanta n adds crossed @ n to the quanta of the handle loops: the flow then goes on
        without a jump. An element of -1: left over an edge line. The charts stay; settle() changes them, between whole
        steps."""
        w = places.w + steps
        elements, shares = places.element.copy(), places.shares.copy()
        crossed = np.zeros((len(self.strips), len(w)))
        for number in np.unique(places.chart):
            chart, rows = self.charts[number], np.flatnonzero(places.chart == number)
            elements[rows], shares[rows] = chart.find(w[rows], None if faces is None else faces[rows])
            for row in rows[bends[rows] >= 0] if bends is not None else ():
                elements[row], shares[row], w[row] = self.bend_place(chart, w[row], faces[row], bends[row])[:3]
            gone = (elements[rows] < 0) & (w[rows].imag <= 0.0) if chart.walled else np.zeros(len(rows), dtype=bool)
            if (~gone & ((elements[rows] < 0) | ~chart.readable(w[rows]))).any():
                raise ValueError(f'{self.name}: a step of a vortex leads out of its chart: take shorter steps')
            stay = rows[elements[rows] >= 0]
            if len(self.strips) and len(stay):
                after = Places(places.chart[stay], w[stay], elements[stay], shares[stay])
                crossed[:, stay] = self._turns_at(chart, after) - self._turns_at(chart, places.take(stay))
        return Places(places.chart, w, elements, shares), crossed

    def bend_place(self, chart, place, face, near=-1) -> tuple:
        """(element on the smooth face `face`, shares, w, unit d w along the bend, mesh edge) of the nearest place on a sharp
        bend of the face (near: _FlowChart.on_bend); element -1: none in the chart."""
        index, t, w, slope = chart.on_bend(place, face, near)
        if index < 0:
            return -1, np.zeros(3), place, 0j, -1
        edge = int(chart.bends[index])
        side = int(np.argmax(chart.bend_faces[index] == face))
        return (*self._edge_place(edge, side, t), w, slope / abs(slope), edge)

    def _edge_place(self, edge, side, t) -> tuple:
        """(element, shares) of the place t along a mesh edge in the element on one side of it."""
        return int(self.loops.edge_elements[edge, side]), self.faces.edge_shares(int(self.loops._local[edge, side]),
                                                                                 np.array([t]))[0]

    def beyond_bend(self, places, rows, edges) -> tuple:
        """(places that lie (rows (k,)) on the mesh edges (k,) of a sharp bend read on the element behind it, (k,) unit d w
        across the bend, from their own element to that one)."""
        elements, shares, across = places.element.copy(), places.shares.copy(), np.empty(len(rows), dtype=complex)
        for index, (row, edge) in enumerate(zip(rows, edges)):
            side = int(self.loops.edge_elements[edge, 0] != places.element[row])
            local = int(self.loops._local[edge, side])
            own = places.shares[row][[1, 2, 2][local]]
            elements[row], shares[row] = self._edge_place(edge, 1 - side, own)
            by = self.charts[places.chart[row]].read_map(places.element[row], places.shares[row])[1][0]
            along = (by[0], by[1], by[1] - by[0])[local]
            across[index] = -1j * float(self.loops._left[edge, side]) * along / abs(along)
        return Places(places.chart, places.w, elements, shares), across

    def settle(self, places) -> Places:
        """The same places, each in a chart in which it lies deep."""
        numbers, w = places.chart.copy(), places.w.copy()
        for index, number in enumerate(places.chart):
            chart = self.charts[number]
            if chart.depth(w[index:index + 1])[0] < chart.deep or abs(w[index] - chart.middle[0]) > INNER * chart.reach:
                numbers[index], w[index] = self._chart_for(places.element[index], places.shares[index])
        return Places(numbers, w, places.element, places.shares)

    def points(self, places) -> np.ndarray:
        """(n, 3) [m]."""
        return np.einsum('ni,nic->nc', QUADRATIC.read(places.shares)[0], self.faces.nodes[places.element])

    def distances(self, places) -> tuple:
        """((n, n) [m] between places that share a chart, (n,) to the edge line of the chart); inf where there is none."""
        count = len(places)
        apart, edge = np.full((count, count), np.inf), np.full(count, np.inf)
        for index in range(count):
            chart = self.charts[places.chart[index]]
            rows = np.flatnonzero(chart.position[places.element] >= 0)
            w, _, scale, _ = chart.read_map(places.element[rows], places.shares[rows])
            own = int(np.flatnonzero(rows == index)[0])
            apart[index, rows] = np.abs(w - w[own]) * np.exp(-0.5 * (scale + scale[own]))
            if chart.walled:
                edge[index] = w[own].imag * math.exp(-scale[own])
        np.fill_diagonal(apart, np.inf)
        return np.minimum(apart, apart.T), edge

    def _new_chart(self, element, share) -> _FlowChart:
        """The largest of a few patches around the place that has no hole: wide enough where elements grow outwards."""
        from scipy.sparse.csgraph import dijkstra
        dofs, own = self.film.element_dofs, float(self.faces.sizes[element])
        away = dijkstra(self.faces.ways, directed=False, indices=dofs[element], min_only=True,
                        limit=SIZE * own / SHRINK ** 4)[dofs].max(axis=1)
        best, deepest, tried = None, 0.0, set()

        def attempt(size) -> bool:
            """Whether the patch of this radius is a chart; `best` is the deepest so far."""
            nonlocal best, deepest
            try:
                elements = self.faces.off_lines(np.flatnonzero(away <= size), element)
                if len(elements) not in tried:
                    chart = _FlowChart(self, elements, element, share)
                    tried.add(len(elements))
                    depth = chart.depth(chart.middle)[0] if chart.chart.shares_kept().min() > FOLDED else 0.0
                    if depth > deepest:
                        best, deepest = chart, depth
            except NoChart:
                return False
            return True
        size, too_large = SIZE * own, math.inf
        for _ in range(TRIALS):
            if not attempt(size):
                too_large = size
            larger = size / SHRINK
            if deepest >= AIMED:
                break
            if too_large > larger and best is not None:
                size = larger
            elif best is None:
                size *= SHRINK
            else:
                break
        for share_of in SMALL:
            if deepest < DEEP + ROOM:
                attempt(share_of * own)
        if deepest >= DEEP + ROOM:
            return best
        place = QUADRATIC.read(share)[0] @ self.faces.nodes[element]
        raise TooCoarse(f'{self.name}: the mesh around the vortex at {place_of(place)} is too coarse to follow it: the film '
                         f'there needs {2 * int(DEEP)} or more elements across every hole, neck and bridge, and small '
                         'elements beside edges and corners have to grow slowly away from them (by a fifth from row to row '
                         'is fine, by 1.4 times is too fast). Give the object there a smaller dx (a refinement of the '
                         f'mesh); the element here is {own:.2g} m long')

    def read(self, places) -> list:
        """[(chart number, rows of places in it, w, d w, ln scale, its slopes)]."""
        result = []
        for number in np.unique(places.chart):
            rows, chart = np.flatnonzero(places.chart == number), self.charts[number]
            w, by, scale, slope = chart.read_map(places.element[rows], places.shares[rows])
            if not chart.readable(w, 1e-9).all():
                raise RuntimeError(f'{self.name}: a vortex is read too close to the border of its chart: settle() was left '
                                   'out')
            result.append((int(number), rows, w, by, scale, slope))
        return result

    def edges_beside(self) -> tuple:
        """Of all mesh edges on edge lines (e,): element, shares (e, 3) of the middle, line, unit tangent (e, 3) with the film
        on the left, and what turns values at the nodes of the element into the slope into the film (e, nodes) [1/m]."""
        if self._beside is None:
            loops, edges = self.loops, np.flatnonzero(self.loops.rims)
            elements, local = loops.edge_elements[edges, 0], loops._local[edges, 0]
            shares = np.array([self.faces.edge_shares(int(number), np.array([0.5]))[0] for number in local]).reshape(-1, 3)
            tangents = np.einsum('ena,enc->eac', QUADRATIC.read(shares)[1], self.faces.nodes[elements])
            along = np.stack([tangents[:, 0], tangents[:, 1], tangents[:, 1] - tangents[:, 0]], axis=1)[
                np.arange(len(edges)), local] * loops._left[edges, 0, None]
            along /= np.linalg.norm(along, axis=1)[:, None]
            normals = np.cross(tangents[:, 0], tangents[:, 1]) * self.faces.sides[elements][:, None]
            inwards = np.cross(normals / np.linalg.norm(normals, axis=1)[:, None], along)
            metric = np.einsum('eac,ebc->eab', tangents, tangents)
            shift = np.einsum('eab,eb->ea', np.linalg.inv(metric), np.einsum('eac,ec->ea', tangents, inwards))
            line = np.full(len(loops.edges), -1, dtype=np.int64)
            for number, own in enumerate(loops.lines):
                line[own['edges']] = number
            self._beside = (elements, shares, line[edges], along,
                            np.einsum('eia,ea->ei', self.space.shape.read(shares)[1], shift))
        return self._beside

    # ---- flow ----
    def solve(self, places, quanta, circulations=(), loop_quanta=()) -> 'ChartSolution':
        """Flow of vortices with quanta (n,) at places, circulations [m^2/s] around the edge lines (that of a free line follows
        from the rest) and whole quanta around the handle loops."""
        quanta = np.asarray(quanta, dtype=np.float64)
        circulations, loop_quanta = np.array(circulations, dtype=np.float64), np.asarray(loop_quanta, dtype=np.float64)
        kappa, space, loops = CIRCULATION_QUANTUM, self.space, self.loops
        reads = self.read(places)
        part = loops.part_of_element[places.element]
        load = np.zeros(space.count)
        for number, line in enumerate(self.free_lines):
            rest = kappa * quanta[part == number].sum()
            if line >= 0:
                own = [index for index, entry in enumerate(loops.lines) if entry['part'] == number and index != line]
                circulations[line] = rest - circulations[own].sum()
            elif abs(rest) > 1e-9 * kappa:
                raise ValueError(f'{self.name}: the quanta of the vortices on film part {number + 1}, which has no edge, add '
                                 f'up to {rest / kappa:+.6g}, not to 0')
        lines, turns = circulations.copy(), np.zeros((len(self.strips), len(quanta)))
        periods = -kappa * loop_quanta if len(self.strips) else np.zeros(0)
        roots, arounds = self._roots_at(places)[0], []
        for number, rows, w, _, scale, _ in reads:
            chart = self.charts[number]
            strength = kappa * quanta[rows] / _TWO_PI
            by = 1.0 / (chart.way[..., None] - w)
            if chart.walled:
                by -= 1.0 / (chart.way[..., None] - w.conj())
            turning = ((chart.way_step[..., None] * by).imag @ strength) @ chart.way_functions       # (e, order + 1)
            pull = np.bincount(chart.border_at.ravel(), turning.ravel(), minlength=len(chart.nodes))
            if chart.walled:
                pull[chart.wall_at] += kappa * quanta[rows].sum() - turning.sum()
            strength = strength * roots[rows]
            if not self.uniform:
                arounds.append(_Around(self, places, quanta, roots, number, rows))
                pull += arounds[-1].load()
            lift = (chart.logarithms(w, scale)[chart.rim_at] @ strength) * chart.root[chart.rim_at]
            load[chart.nodes] -= pull
            load[chart.outside_rows] -= chart.outside @ lift
            if len(self.strips):
                periods -= chart.steps @ pull + chart.outside_loops @ lift
                turns[:, rows] = self._turns_at(chart, places.take(rows))
        if len(self.strips):
            periods += kappa * turns @ quanta
        right = self._gather @ load
        held = self._line_unknowns >= 0
        right[self._line_unknowns[held]] += lines[held]
        found = self._factor.solve_host(right)
        if not np.isfinite(found).all():
            raise ArithmeticError(f'{self.name}: the flow could not be solved')
        self.n_solves += 1
        fluxes = np.zeros(0)
        if len(self.strips):
            fluxes = self._loop_inverse @ (periods - self._loop_columns.T @ found)
            found = found - self._loop_answers @ fluxes
        constants = np.zeros(len(loops.lines))
        constants[held] = found[self._line_unknowns[held]]
        counts = -kappa * loop_quanta + kappa * turns @ quanta if len(self.strips) else np.zeros(0)
        return ChartSolution(self, places, quanta, circulations, loop_quanta, self._spread @ found, constants, fluxes, counts,
                             roots, reads, arounds)

    def vectors(self, places, steps) -> np.ndarray:
        """(n, 3) tangent vectors that are the steps (n,) d w in the charts."""
        result = np.empty((len(places), 3))
        for _, rows, _, by, *_ in self.read(places):
            size = (by[:, 0].conj() * by[:, 1]).imag
            along = np.stack([(steps[rows].conj() * by[:, 1]).imag, (by[:, 0].conj() * steps[rows]).imag], axis=1) / size[:, None]
            tangents = np.einsum('nka,nkc->nac', QUADRATIC.read(places.shares[rows])[1], self.faces.nodes[places.element[rows]])
            result[rows] = np.einsum('na,nac->nc', along, tangents)
        return result

    def _roots_at(self, places) -> tuple:
        """sqrt(D) (n,) at places and its slopes (n, 2) by the second and third barycentric, on the element of each."""
        functions, slopes = self.space.shape.read(places.shares)
        local = self.roots[self.space.dofs[places.element]]
        return (functions * local).sum(axis=1), np.einsum('nia,ni->na', slopes, local)

    def _turns_at(self, chart, places) -> np.ndarray:
        """(loops, n) whole numbers: on which side of every handle loop each place lies, as the chart counts."""
        result = np.zeros((len(self.strips), len(places)))
        for loop, (rows, values) in enumerate(self.strips):
            result[loop] = chart.offsets[loop, chart.position[places.element]]
            for index, element in enumerate(places.element):
                own = np.flatnonzero(rows == element)
                for row in own:
                    result[loop, index] += float(self.space.shape.read(places.shares[index])[0] @ values[row] > 0.5)
        return result


def _gauss_points(counts, rows, corners=None, shares=None) -> tuple:
    """(elements (k,), barycentrics (k, 3), weights (k,)) of Gauss points, counts (n,) per direction, in triangles of the elements
    `rows` (n,): corners (n, 3, 3) in barycentrics, shares (n,) of the element's area (None: the whole elements)."""
    found = [(np.zeros(0, dtype=np.int64), np.zeros((0, 3)), np.zeros(0))]
    for count in np.unique(counts):
        own, (points, weights) = np.flatnonzero(counts == count), gauss_triangle(int(count))
        places = np.tile(points, (len(own), 1))
        if corners is not None:
            places = np.einsum('qc,kci->kqi', points, corners[own]).reshape(-1, 3)
        size = np.ones(len(own)) if shares is None else shares[own]
        found.append((np.repeat(rows[own], len(weights)), places, np.outer(size, weights).ravel()))
    return tuple(np.concatenate(part) for part in zip(*found))


def _towards(first, last, w) -> tuple:
    """(t (e, p) from 0 to 1, weights) for integrals along edges from `first` to `last` (e,), dense where a place w is close."""
    step = last - first
    away = step.conj() * (w - first) / np.abs(step) ** 2
    foot, away = away.real, np.maximum(np.abs(away.imag), 1e-6)
    low, high = np.arcsinh(-foot / away), np.arcsinh((1.0 - foot) / away)
    middle = np.where((low < 0.0) & (high > 0.0), 0.0, 0.5 * (low + high))
    t, weights = gauss_line(ACROSS)
    turns = np.concatenate([low[:, None] + (middle - low)[:, None] * t, middle[:, None] + (high - middle)[:, None] * t], axis=1)
    spread = np.concatenate([(middle - low)[:, None] * weights, (high - middle)[:, None] * weights], axis=1)
    return foot[:, None] + away[:, None] * np.sinh(turns), away[:, None] * np.cosh(turns) * spread


@dataclass(frozen=True, eq=False)
class _Sample:
    """Points (k,) of integrals over elements of a chart: z places, area weights, over = 1 / sqrt(D), lean = grad ln sqrt(D)
    as x + i y; rows of their elements in the chart; nodes (k, i) of the flow's space there, slopes (k, i) x + i y of their
    functions."""
    z: np.ndarray
    area: np.ndarray
    over: np.ndarray
    lean: np.ndarray
    rows: np.ndarray
    nodes: np.ndarray
    slopes: np.ndarray

    def take(self, kept) -> '_Sample':
        return _Sample(*(own[kept] for own in self._parts()))

    def _parts(self) -> tuple:
        return self.z, self.area, self.over, self.lean, self.rows, self.nodes, self.slopes

    @staticmethod
    def joined(samples) -> '_Sample':
        return _Sample(*(np.concatenate(own) for own in zip(*(one._parts() for one in samples))))

    def load(self, flux, count) -> np.ndarray:
        """(count,) int flux . grad N of a vector field flux (k,), x + i y, at the nodes of the chart."""
        return np.bincount(self.nodes.ravel(), ((self.area * flux.conj())[:, None] * self.slopes).real.ravel(), minlength=count)

    def slope(self, values) -> np.ndarray:
        """(k,) gradient x + i y of the function with nodal values (nodes of the chart,)."""
        return (self.slopes * values[self.nodes]).sum(axis=1)


def _harmonics(z) -> tuple:
    """((n, t) harmonic polynomials of x + i y = z up to FIT_ORDER, (n, t) d / d x - i d / d y of them)."""
    powers = z[:, None] ** np.arange(FIT_ORDER + 1)
    slopes = np.arange(1, FIT_ORDER + 1) * powers[:, :-1]
    return (np.concatenate([powers.real, -powers[:, 1:].imag], axis=1),
            np.concatenate([np.zeros((len(z), 1)), slopes, 1j * slopes], axis=1))


class _Even:
    """What the vortices of one chart (rows (m,) of the places) feel on a film of one superfluid mass: the stream function less
    the logarithms of all vortices that lie in the chart is harmonic there, a polynomial through its values at the nodes."""

    def __init__(self, flow, places, quanta, roots, number, rows):
        self.flow, self.chart, self.rows, self.own = flow, flow.charts[number], rows, len(rows)
        chart = self.chart
        beside = chart.position[places.element] >= 0
        beside[rows] = False
        self.all = np.concatenate([rows, np.flatnonzero(beside)])
        self.places, self.root = places.take(self.all), roots[self.all]
        self.w, _, self.scale, _ = chart.read_map(self.places.element, self.places.shares)
        self.w[:self.own] = places.w[rows]
        self.turns = CIRCULATION_QUANTUM * quanta[self.all] / _TWO_PI
        self.strength = self.turns * self.root

    def take(self, solution) -> None:
        """The stream function in this chart: that at the wall, and what it is beyond."""
        chart, nodal = self.chart, solution.nodal
        y = nodal[chart.nodes] + (solution.fluxes @ chart.steps if len(solution.fluxes) else 0.0)
        y -= chart.root * (chart.logarithms(self.w, self.scale) @ self.strength)
        self.wall = y[chart.wall_at] if chart.walled else 0.0
        y -= self.wall
        found = chart.fit @ np.concatenate([y[chart.fit_here], -y[chart.fit_behind]])
        functions, slopes = _harmonics((self.w[:self.own] - chart.middle) / chart.reach)
        self.rest, self.rest_slope = functions @ found, slopes @ found / chart.reach

    def _apart(self) -> tuple:
        """(w_i - w_j with 1 for i = j, 1 / of it with 0)."""
        own = np.arange(self.own)
        apart = self.w[:self.own][:, None] - self.w
        apart[own, own] = 1.0
        if not apart.all():
            raise ValueError(f'{self.flow.name}: two vortices lie at the same place')
        part = 1.0 / apart
        part[own, own] = 0.0
        return apart, part

    def _logarithms(self, core_radius) -> np.ndarray:
        """(m,) sum of c_j S_j at the vortices, their own against the core."""
        own = np.arange(self.own)
        value = np.log(np.abs(self._apart()[0])) - self.chart.base
        value[own, own] += math.log(core_radius) + self.scale[:self.own]
        if self.chart.walled:
            value -= np.log(np.abs(self.w[:self.own][:, None] - self.w.conj()))
        return value @ self.strength

    def energies(self, core_radius) -> np.ndarray:
        """(m,) -kappa n_i x the stream function at the vortices, a core radius away from them."""
        own = slice(0, self.own)
        return -_TWO_PI * self.turns[own] * (self.wall + self.rest + self.root[own] * self._logarithms(core_radius))

    def slopes(self, by, tilt, core_radius) -> np.ndarray:
        """(m,) gradient x + i y of the energy with the place of every vortex / k_i; by, tilt (m, 2): slopes of w and of ln
        scale there."""
        m = self.own
        part = self._apart()[1]
        if self.chart.walled:
            part -= 1.0 / (self.w[:m][:, None] - self.w.conj())
        return -_TWO_PI * (self.rest_slope.conj() + self.root[:m] * (
            (part @ self.strength).conj() + 0.5 * self.strength[:m] * _gradient(by, tilt)))


def _gradient(by, local) -> np.ndarray:
    """(m,) gradient x + i y in a chart from slopes (m, 2) by the barycentrics; by (m, 2): those of w."""
    return 1j * (by[:, 0] * local[:, 1] - by[:, 1] * local[:, 0]) / (by[:, 0].conj() * by[:, 1]).imag


class _Around(_Even):
    """The same where the superfluid mass is uneven: the logarithms of all vortices in the chart (its own first) and integrals
    with them over its patch. For vortex i with k_i = kappa n_i / (2 pi), c_i = k_i q_i, L_i = c_i q S_i and any function y
    of the elements
        read_i(y) = -kappa n_i y(w_i) - a(L_i, y) = -k_i closed integral y d arg(w - w_i) - volume_i(y) - outside,
        volume_i(y) = int [(c_i / q - k_i) grad S_i + c_i S_i grad q / q^2] . grad y,          a(f, g) = int grad f . grad g / D,
    and a(L_i, L_j) = closed integral (S_i d arg_j + S_j d arg_i) c_i c_j / 2 - pi c_i c_j (S_i(w_j) + S_j(w_i))
        + c_i c_j int [grad (S_i S_j) . grad ln q + S_i S_j |grad ln q|^2] + outside."""

    def __init__(self, flow, places, quanta, roots, number, rows):
        super().__init__(flow, places, quanta, roots, number, rows)
        chart = self.chart
        self.value, self.field = chart.kernels(chart.way.ravel(), self.w)                              # on the border
        self.angle = (chart.way_step.ravel()[:, None] * self.field).imag
        for number in range(self.own, len(self.all)):
            at, self.value[at, number], self.angle[at, number] = chart.beside_border(self._off_border(chart, self.places, number))
        points, self.triangles, self.corners, self.owner = chart.graded(self.w)
        inner, self.numbers, _ = chart.around(self.triangles, self.corners, self.w[self.owner])
        self.whole = _Sample.joined([points, inner])
        self.numbers = self.numbers + len(points.z)
        self.kernels = chart.kernels(self.whole.z, self.w)

    @staticmethod
    def _off_border(chart, places, row) -> complex:
        """Place of a vortex in `chart` a little within its element: on the border itself it would be neither in nor out."""
        shares = places.shares[row]
        return chart.read_map(places.element[row], shares + WITHIN * (1.0 / 3.0 - shares))[0][0]

    def load(self) -> np.ndarray:
        """int over the patch of volume_i(N) for every function N at its nodes, summed over its own vortices."""
        points, (value, field) = self.whole, self.kernels
        c, k = self.strength[:self.own], self.turns[:self.own]
        value, first, second = value[:, :self.own] @ c, field[:, :self.own] @ c, field[:, :self.own] @ k
        return points.load(points.over * (first.conj() + value * points.lean) - second.conj(), len(self.chart.nodes))

    def take(self, solution) -> None:
        """The rest of the flow in this chart: y at its nodes less the value at the wall, `push` (rim,) what it does to the
        logarithms outside of the patch."""
        flow, chart = self.flow, self.chart
        rest, logarithms = solution.rest, chart.logarithms(self.w, self.scale)
        if len(solution.reads) > 1:
            rest = solution.nodal.copy()
            rest[chart.nodes] -= chart.root * (logarithms @ self.strength)
        y = rest[chart.nodes] + (solution.fluxes @ chart.steps if len(solution.fluxes) else 0.0)
        self.wall = y[chart.wall_at] if chart.walled else 0.0
        self.y = y - self.wall
        self.along = (self.y[chart.border_at] @ chart.way_functions.T).ravel()
        self.pushed, self.push = chart.rim_at, rest[chart.outside_rows] @ chart.outside
        if len(solution.fluxes):
            self.push += solution.fluxes @ chart.outside_loops
        lifted = np.zeros(flow.space.count)
        lifted[chart.outside_rows] = chart.outside @ (logarithms[chart.rim_at] @ self.strength * chart.root[chart.rim_at])
        self.push += lifted[chart.rim]
        self.spots, self.more = np.zeros(0, dtype=complex), np.zeros(0)
        if len(solution.reads) > 1:
            self._others(solution)
        self.push = np.concatenate([self.push * chart.root[self.pushed], self.more])
        self.lift = np.concatenate([logarithms[self.pushed], chart.kernels(self.spots, self.w)[0]])
        self.slope = self.whole.slope(self.y)

    def _others(self, solution) -> None:
        """What vortices of other charts at the border of the patch add to `push`: the elements outside of it, and those inside
        where the vortex is not in this chart too, know them by their values at the nodes only; and across the border L_i
        jumps by what it is between the nodes, times the flow of the vortex through it."""
        flow, chart, places = self.flow, self.chart, solution.places
        more, spots, pushes = np.zeros(flow.space.count), [], []
        for row in np.setdiff1d(np.arange(len(places)), self.rows):
            within = chart.position[places.element[row]] >= 0
            if not within:                                                                # the logarithms at its place
                more[flow.space.dofs[places.element[row]]] += (CIRCULATION_QUANTUM * solution.quanta[row]
                                                               * flow.space.shape.read(places.shares[row])[0])
            elements, loads = solution.between_nodes(row, chart)
            if len(elements):
                own = (chart.position[elements] < 0) | (not within)
                np.add.at(more, flow.space.dofs[elements[own]], loads[own])
                nodes, load, z, turning = self._border(solution, row, elements)
                np.add.at(more, nodes, load)
                spots.append(z)
                pushes.append(-turning)
        here = more[chart.nodes]
        here[chart.rim_at] += self.push
        self.pushed = np.flatnonzero(here)
        self.push = here[self.pushed]
        if spots:
            self.spots, self.more = np.concatenate(spots), np.concatenate(pushes)

    def _border(self, solution, row, elements) -> tuple:
        """Along the border of the patch beside these elements around vortex j = row of another chart: (nodes (e, i),
        int N d(arg_j) c_j / sqrt(D) (e, i), places w (p,) here, c_j d arg_j (p,))."""
        flow, chart, patch = self.flow, self.chart, self.chart.chart.patch
        other = flow.charts[solution.places.chart[row]]
        w = self._off_border(other, solution.places, row)
        edges = np.flatnonzero(np.isin(chart.chart.elements[patch.rows], elements) & ~patch.wall)
        shape, corners = flow.space.shape, np.array([[0, 1], [0, 2], [1, 2]])[patch.edge[edges]]
        corners = np.where(patch.forward[edges][:, None], corners, corners[:, ::-1])
        first, last = np.eye(3)[corners[:, 0]], np.eye(3)[corners[:, 1]]
        own = chart.chart.elements[patch.rows[edges]]
        t, weights = _towards(other.read_map(own, first)[0], other.read_map(own, last)[0], w)
        shares = ((1.0 - t[..., None]) * first[:, None] + t[..., None] * last[:, None]).reshape(-1, 3)
        way, own = np.repeat(last - first, t.shape[1], axis=0)[:, 1:], np.repeat(own, t.shape[1])
        z, by = other.read_map(own, shares)[:2]
        field = other.kernels(z, np.array([w]))[1][:, 0]
        c = CIRCULATION_QUANTUM * solution.quanta[row] * solution.roots[row] / _TWO_PI
        turning = c * weights.ravel() * ((by * way).sum(axis=1) * field).imag
        functions, dofs = shape.read(shares)[0], flow.space.dofs[own]
        return (dofs, functions * (turning / (functions * flow.roots[dofs]).sum(axis=1))[:, None],
                chart.read_map(own, shares)[0], turning)

    def reading(self, core_radius) -> tuple:
        """((m,) d read / d c_i / 2 of the whole energy with k_i fixed, (m,) -kappa n_i x the stream function at the vortices)."""
        own, c, k = slice(0, self.own), self.strength, self.turns
        total, turning = self.value @ c, self.angle @ c
        result = -_TWO_PI * self._logarithms(core_radius) - 0.5 * (turning @ self.value[:, own] + total @ self.angle[:, own])
        result -= self.push @ self.lift[:, own]
        round_it = self.along @ self.angle[:, own]
        psi = -k[own] * (round_it + _TWO_PI * self.wall)
        points, (value, field) = self.whole, self.kernels
        area, flux, lean = points.area, points.over * self.slope, points.lean
        both, slope = value @ c, field @ c
        to_field = area * (both * lean + flux)
        to_value = area * ((slope * lean).real + both * np.abs(lean) ** 2 + (flux.conj() * lean).real)
        result -= (to_field @ field[:, own]).real + to_value @ value[:, own]
        psi += k[own] * ((area * self.slope) @ field[:, own]).real
        return result, c[own] * result + psi

    def energies(self, core_radius) -> np.ndarray:
        return self.reading(core_radius)[1]

    def slopes(self, by, tilt, core_radius) -> np.ndarray:
        chart, m = self.chart, self.own
        c, q, w = self.strength, self.root[:m], self.w[:m]
        part = self._apart()[1]
        if chart.walled:
            part -= 1.0 / (w[:, None] - self.w.conj())
        result = -_TWO_PI * q * ((part @ c).conj() + 0.5 * c[:m] * _gradient(by, tilt))
        # border: d arg_i and S_i with the place
        z, step = chart.way.ravel(), chart.way_step.ravel()
        near = 1.0 / (z[:, None] - w)
        weight = self.along + 0.5 * q[:, None] * (self.value @ c)                                   # (m, p)
        turning = 0.5 * q[:, None] * (self.angle @ c)
        result -= 1j * ((weight * step) * (near ** 2).T).sum(axis=1).conj()
        result += (turning * near.T).sum(axis=1).conj()
        rim, push = np.concatenate([chart.w[self.pushed], self.spots])[:, None], self.push
        result += q * (push @ (1.0 / (rim - w))).conj()
        if chart.walled:
            behind = 1.0 / (z[:, None] - w.conj())
            result -= 1j * ((weight * step) * (behind ** 2).T).sum(axis=1) + (turning * behind.T).sum(axis=1)
            result -= q * (push @ (1.0 / (rim - w.conj())))
        result -= self._volume_slopes(q, core_radius)
        return result + self.reading(core_radius)[0] * _gradient(by, self.flow._roots_at(self.places)[1][:m])

    def _volume_slopes(self, q, core_radius) -> np.ndarray:
        """(m,) gradient with w_i of volume_i(y) / k_i + the part of a(L_i, L) / k_i over the patch."""
        places, room, moved = self._off_edges(core_radius)
        points, (value, field) = self.whole, self.kernels
        if len(moved):
            value, field = value.copy(), field.copy()
            value[:, moved], field[:, moved] = self.chart.kernels(points.z, places[moved])
        both, slope = value @ self.strength, field @ self.strength
        first, second = self._factors(points, both, slope, self.slope, q[:, None])
        result = np.empty(self.own, dtype=complex)
        for index, w in enumerate(places):
            mine = self.numbers[self.owner == index].ravel()
            a, b = first[index].copy(), second[index].copy()
            a[mine] = b[mine] = 0.0
            near = 1.0 / (points.z - w)
            result[index] = (a @ near ** 2).conj() - (b @ near).conj()
            if self.chart.walled:
                behind = 1.0 / (points.z - w.conj())
                result[index] += b @ behind - a @ behind ** 2
        # the triangles around them: by differences
        own = np.flatnonzero(self.owner < self.own)
        numbers, step = self.owner[own], STEP * room
        ways = np.repeat([1.0, -1.0, 1j, -1j], len(own))
        found = self._nearest(np.tile(own, 4), np.tile(places[numbers], 4) + ways * np.tile(step[numbers], 4), q)
        np.add.at(result, np.tile(numbers, 4), found * ways / (2.0 * np.tile(step[numbers], 4)))
        return result

    @staticmethod
    def _factors(points, both, slope, rest, q) -> tuple:
        """What grad S_i (A, as Re (A x field_i)) and S_i (B) are multiplied with in these integrals."""
        flux, lean = points.over * rest, points.lean
        return (points.area * (q * (both * lean + flux) - rest),
                points.area * q * ((slope * lean).real + both * np.abs(lean) ** 2 + (flux.conj() * lean).real))

    def _off_edges(self, core_radius) -> tuple:
        """(places (m,) at which slopes are read, (m,) distances to the next edge of the element around each, numbers of those
        moved). Where the slope of D jumps, that of the energy goes with the logarithm of this distance: a core radius away it
        ends, as a hollow core would have it."""
        chart, m = self.chart, self.own
        nodes, shares = chart.chart.w[chart.chart.space.dofs[chart.position[self.places.element[:m]]]], self.places.shares[:m]
        side = np.abs(nodes[:, [2, 0, 1]] - nodes[:, [1, 2, 0]])                               # opposite to each corner
        area = np.abs(((nodes[:, 1] - nodes[:, 0]).conj() * (nodes[:, 2] - nodes[:, 0])).imag)
        heights = area[:, None] / side
        least = np.minimum(core_radius * np.exp(self.scale[:m])[:, None] / heights, 0.1)
        short = np.maximum(least - np.abs(shares), 0.0) / (1.0 / 3.0 + least)
        beyond = np.where(shares.min(axis=1) < 0.0, -1.0, 1.0)
        moved, share = np.flatnonzero(short.any(axis=1)), (beyond * short.max(axis=1))[:, None]
        shares = shares + share * (1.0 / 3.0 - shares)
        w = self.w[:m].copy()
        w[moved] = (chart.chart.space.shape.read(shares[moved])[0] * nodes[moved]).sum(axis=1)
        return w, (np.maximum(np.abs(shares), 0.5 * least) * heights).min(axis=1), moved

    def _nearest(self, triangles, w, q) -> np.ndarray:
        """(k,) integrals over these triangles with the vortex of each at w[k]."""
        rows, corners, owner = self.triangles[triangles], self.corners[triangles], self.owner[triangles]
        points, at, apart = self.chart.around(rows, corners, w)
        here = np.repeat(np.arange(len(w)), at.shape[1])
        whose = owner[here]
        own, own_field = self.chart.kernels(points.z, w[here], apart)
        half = 0.5 * self.strength[whose]
        both, slope = half * own, half * own_field
        if len(self.w) > 1:
            value, field = self.chart.kernels(points.z, self.w)
            c = np.broadcast_to(self.strength, value.shape).copy()
            c[np.arange(len(here)), whose] = 0.0
            both, slope = both + (value * c).sum(axis=1), slope + (field * c).sum(axis=1)
        a, b = self._factors(points, both, slope, points.slope(self.y), q[whose])
        return np.bincount(here, (a * own_field).real + b * own, minlength=len(w))


@dataclass(frozen=True, eq=False)
class ChartSolution:
    """One flow of a ChartFlow. rest: nodal stream function but for the logarithms; constants: its values on the edge
    lines; fluxes, counts: of the handle loops, the energy of a loop is flux x count / 2; roots: sqrt(D) at the vortices;
    arounds: the _Around of every chart with vortices, in the order of `reads`."""
    flow: ChartFlow
    places: Places
    quanta: np.ndarray
    circulations: np.ndarray
    loop_quanta: np.ndarray
    rest: np.ndarray
    constants: np.ndarray
    fluxes: np.ndarray
    counts: np.ndarray
    roots: np.ndarray
    reads: list
    arounds: list

    def __post_init__(self):
        object.__setattr__(self, '_between', {})
        if len(self.arounds) < len(self.reads):
            known = _Even if self.flow.uniform else _Around
            object.__setattr__(self, 'arounds', [known(self.flow, self.places, self.quanta, self.roots, read[0], read[1])
                                                 for read in self.reads])
        for around in self.arounds:
            around.take(self)

    def between_nodes(self, row, chart) -> tuple:
        """c_i x _FlowChart.between_nodes of vortex i = row, nothing where `chart` ends far from it."""
        own = self.flow.charts[self.places.chart[row]]
        element = self.places.element[row]
        beside = own.chart.elements[np.abs(own.centres - self.places.w[row]) < BETWEEN * own.sizes]
        outside = chart.position[beside] < 0
        touched = np.isin(self.flow.space.dofs[beside[outside]], chart.nodes).any()
        if not touched and (outside.all() or chart.position[element] >= 0) or self.quanta[row] == 0:
            return beside[:0], np.zeros((0, own.shape.count))
        if row not in self._between:
            around = next(one for one, read in zip(self.arounds, self.reads) if read[0] == self.places.chart[row])
            number = int(np.flatnonzero(around.rows == row)[0])
            elements, loads = own.between_nodes(self.places.w[row], around.scale[number], around.whole,
                                                [part[:, number] for part in around.kernels])
            self._between[row] = elements, CIRCULATION_QUANTUM * self.quanta[row] * self.roots[row] / _TWO_PI * loads
        return self._between[row]

    def energy(self, core_radius) -> float:
        """Kinetic energy [J] outside hollow cores of radius a0 [m]."""
        return float(0.5 * (self.constants @ self.circulations + self.fluxes @ self.counts
                            + sum(around.energies(core_radius).sum() for around in self.arounds)))

    def rates(self, core_radius) -> np.ndarray:
        """(n,) complex d w / d t with which the flow carries every vortex, in its chart."""
        result = np.empty(len(self.quanta), dtype=complex)
        for around, (_, rows, _, by, scale, tilt) in zip(self.arounds, self.reads):
            result[rows] = -1j * around.slopes(by, tilt, core_radius) * np.exp(2.0 * scale) / (_TWO_PI * self.roots[rows] ** 2)
        return result

    @property
    def scales(self) -> np.ndarray:
        """(n,) |d w / d x| [1/m] at the vortices."""
        result = np.empty(len(self.quanta))
        for _, rows, _, _, scale, _ in self.reads:
            result[rows] = np.exp(scale)
        return result

    def behind(self, places) -> 'ChartSolution':
        """This flow with the vortices read at the same places on other elements (ChartFlow.beyond_bend)."""
        return replace(self, places=places, reads=self.flow.read(places), arounds=[])

    @cached_property
    def nodal(self) -> np.ndarray:
        """Stream function at the nodes, with the logarithms and without the jumps of the handle loops."""
        total, strength = self.rest.copy(), CIRCULATION_QUANTUM * self.quanta * self.roots / _TWO_PI
        for number, rows, w, _, scale, _ in self.reads:
            chart = self.flow.charts[number]
            total[chart.nodes] += chart.root * (chart.logarithms(w, scale) @ strength[rows])
        return total

    def edge_speeds(self) -> np.ndarray:
        """(e,) speed [m/s] along the edge lines, with the film on the left, in the middles of ChartFlow.edges_beside."""
        flow = self.flow
        elements, shares, _, _, slopes = flow.edges_beside()
        local, more = self.nodal[flow.space.dofs[elements]], np.zeros(len(elements))
        for loop, (rows, values) in enumerate(flow.strips):
            for row, own in zip(rows, values):
                local[elements == row] += self.fluxes[loop] * own
        strength = CIRCULATION_QUANTUM * self.quanta * self.roots / _TWO_PI
        roots = np.sqrt((QUADRATIC.read(shares)[0] * flow.mass_field[flow.film.element_dofs[elements]]).sum(axis=1))
        for number, rows, w, _, scale, _ in self.reads:                         # logarithms close to the edge
            chart = flow.charts[number]
            here = np.flatnonzero(chart.position[elements] >= 0)
            if not (chart.walled and len(here)):
                continue
            nodal = np.zeros(flow.space.count)
            nodal[chart.nodes] = chart.root * (chart.logarithms(w, scale) @ strength[rows])
            local[here] -= nodal[flow.space.dofs[elements[here]]]
            places, _, sizes, _ = chart.read_map(elements[here], shares[here])
            more[here] += roots[here] * np.exp(sizes) * (
                (-2.0 * w.imag / np.abs(places.real[:, None] - w) ** 2) @ strength[rows])
        return -((slopes * local).sum(axis=1) + more) / roots ** 2

    def angular_momentum(self) -> np.ndarray:
        """(3,) [kg m^2/s], the same about every point: of the stream function at the nodes, the logarithms as such at half an
        element from the vortices and constant within."""
        flow = self.flow
        if flow._moments is None:
            shares, weights, _, _ = flow.space.rule
            functions, slopes = flow.space.shape.read(shares)
            values, by = QUADRATIC.read(shares)
            nodes = flow.faces.nodes
            places, tangents = np.einsum('qn,mnc->mqc', values, nodes), np.einsum('qna,mnc->mqac', by, nodes)
            # n x grad f dA = (f_2 t_1 - f_1 t_2) d xi of every bent triangle, whose sides say which way n points
            first = np.einsum('q,mqc,qi->mic', weights, np.cross(places, tangents[:, :, 0]), slopes[..., 1])
            second = np.einsum('q,mqc,qi->mic', weights, np.cross(places, tangents[:, :, 1]), slopes[..., 0])
            flow._moments = (second - first) * flow.faces.sides[:, None, None]
        total, strength = self.rest.copy(), CIRCULATION_QUANTUM * self.quanta * self.roots / _TWO_PI
        for number, rows, w, _, _, _ in self.reads:
            chart = flow.charts[number]
            least = 0.25 * chart.rim_sizes.min()
            values = np.log(np.maximum(np.abs(chart.w[:, None] - w), least)) - chart.base
            if chart.walled:
                values -= np.log(np.maximum(np.abs(chart.w[:, None] - w.conj()), least))
            total[chart.nodes] += chart.root * (values @ strength[rows])
        result = np.einsum('mic,mi->c', flow._moments, total[flow.space.dofs])
        for flux, (rows, values) in zip(self.fluxes, flow.strips):
            result += flux * np.einsum('mic,mi->c', flow._moments[rows], values)
        return result

    def vortex_velocities(self, core_radius) -> np.ndarray:
        """(n, 3) [m/s] velocity with which the flow carries every vortex, were it free."""
        return self.flow.vectors(self.places, self.rates(core_radius))
