"""ChartFlow: the flow of point vortices and currents on a film over bent faces, for vortices that move: one factor for all
places, closed forms in charts (film_charts) near every vortex. Host numpy, scipy inside functions."""
# So far only its self-tests reach this module: vortices that move on 3D films are to use it. Vortices that stay:
# vortex_flow_surface, whose signs, edge lines, handle loops and quanta are the ones here.
#
# div(grad psi / D) = kappa sum n_i delta_i, v = n x grad psi / D, D = rho_s d, psi constant on every edge line. In a chart w
# of a patch P around vortex i, q = sqrt(D), S = ln|w - w_i| (less the image ln|w - conj(w_i)| where the patch
# ends on an edge line, y = 0):
#     psi = c_i q S in P + rest,   c_i = kappa n_i q_i / (2 pi),
#     int grad rest . grad N / D = -(c_i / q_i) closed integral over the border of P of N d arg(w - w_i)
#         - c_i int_P [(1 / q - 1 / q_i) grad S + S grad q / q^2] . grad N - the same matrix on q S of the border of P, taken
#         as nodal values outside P.
# So every place has the same matrix, and all vortices together take one solution. Near vortex i  psi - (all
# logarithms in its chart) = wall value + q f with f harmonic for even D: a polynomial through many nodes gives f and
# grad f at w_i, far better than the elements. With s = ln|dw/dx| and a0 the core radius
#     psi_i = wall value + q_i (f + c_i (ln a0 + s)),   E = (sum psi_line C_line + sum over handles - kappa sum n_i psi_i) / 2,
#     D v_i = n x [q_i (grad f + c_i grad s / 2) + (f + c_i (ln a0 + s)) grad q].
# Uneven D: lap f = V f, V = q lap(1 / q): what the logarithms leave in f by V is known and taken out before the fit.
# A place with 0 quanta reads the flow there.
import math
from dataclasses import dataclass

import numpy as np

from .film_charts import Chart, ElementSpace, FilmFaces, NoChart, QUADRATIC, gauss_line, gauss_triangle
from .laws import CIRCULATION_QUANTUM
from .surface_loops import place_of
from .vortex_flow import UNIFORM_TOLERANCE

_TWO_PI = 2.0 * math.pi
SIZE = 5.0                     # radius of a chart x the largest side of the element in its middle, to begin with
SHRINK, TRIALS = 0.8, 8        # a patch with a hole in it is made smaller by this, one too shallow larger, this often
FOLDED = 0.5                   # least share of an element's area in a chart that keeps angles
DEEP = 2.0                     # elements to the border of its chart below which a vortex is never read
SETTLED = 3.0                  # and from which on it keeps its chart (0.9 of what the middle has where that is less)
AIMED = 3.3                    # what the middle of a new chart should have
FIT_ORDER, FIT_REACH = 8, 0.65   # harmonic polynomials, and how far they reach in distances to the border
INNER, OUTER = 0.6, 0.9        # shares of that reach within which a vortex keeps its chart, and may be read at all
MASS_REACH, UNEVEN_REACH = 1.5, 2.0            # elements that the cubics for D and for f reach where D is uneven
UNEVEN_RULE = 4                # points per direction of the integrals of grad q
NEAREST = 1e-14                # [m], far below any core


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
        own = float(sides[self.position[element]])
        self.mass_reach, self.uneven_reach = MASS_REACH * own, UNEVEN_REACH * own
        self._fit()
        self.deep = min(SETTLED, max(DEEP, 0.9 * float(self.depth(self.middle)[0])))

    def _uneven(self, flow, dofs) -> None:
        """Where the superfluid mass is uneven: root = sqrt(D) at the nodes, and at the points of the integrals (all in one
        axis (p,)) w, 1 / root, d root / root^2 and the functions' slopes in w x weight (p, functions)."""
        shape, elements = flow.space.shape, self.chart.elements
        self.root = flow.roots[self.nodes]
        if flow.uniform:
            return
        shares, weights = gauss_triangle(UNEVEN_RULE)
        fine, slopes = self.chart.space.shape.read(shares), shape.read(shares)[1]
        own = self.chart.w[self.chart.space.dofs]
        by = np.einsum('qia,mi->mqa', fine[1], own)
        size = (by[..., 0].conj() * by[..., 1]).imag
        slopes = 1j * (np.einsum('mq,qi->mqi', by[..., 0], slopes[..., 1]) - np.einsum('mq,qi->mqi', by[..., 1], slopes[..., 0]))
        functions, tilt = QUADRATIC.read(shares)
        mass = flow.mass_field[flow.film.element_dofs[elements]]
        root = np.sqrt(mass @ functions.T)
        change = np.einsum('qia,mi->mqa', tilt, mass) / (2.0 * root[..., None] ** 3)
        change = 1j * (by[..., 0] * change[..., 1] - by[..., 1] * change[..., 0]) / size
        faces, self.face = np.unique(flow.faces.face_numbers[elements], return_inverse=True)              # between sharp edges
        self.on_face = [np.searchsorted(self.nodes, np.unique(dofs[self.face == number])) for number in range(len(faces))]
        count = root.size
        self.inside_w, self.inside_over, self.inside_change = (own @ fine[0].T).ravel(), (1.0 / root).ravel(), change.ravel()
        import scipy.sparse
        where = np.searchsorted(self.nodes, dofs)
        columns = np.broadcast_to(where[:, None], slopes.shape).ravel()
        weighted = (slopes * (np.sign(size) * weights)[..., None]).ravel()
        rows = np.repeat(np.arange(count), shape.count)
        self.inside_slopes = scipy.sparse.csr_matrix((weighted, (rows, columns)), shape=(count, len(self.nodes))).conj().T.tocsr()

    def uneven_load(self, w, strength, roots) -> np.ndarray:
        """(k,) int [(1 / root - 1 / root_i) grad S + S grad root / root^2] . grad N of vortices at w (n,)."""
        apart = self.inside_w[:, None] - w
        apart[apart == 0.0] = 1e-9 * self.reach
        field, value = 1.0 / apart, np.log(np.abs(apart))
        if self.walled:
            behind = self.inside_w[:, None] - w.conj()
            field, value = field - 1.0 / behind, value - np.log(np.abs(behind))
        flux = self.inside_over * (field @ strength).conj() - (field @ (strength / roots)).conj()
        return (self.inside_slopes @ (flux + self.inside_change * (value @ strength))).real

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

    def _fit(self) -> None:
        """What turns values at the nodes near the middle into a harmonic polynomial there; behind a wall the values are
        mirrored."""
        middle, edge = self.middle, self.rim_w
        if self.walled:
            edge = np.concatenate([edge, edge.conj()])
        self.reach = FIT_REACH * float(np.abs(edge - middle).min())
        here = np.flatnonzero(np.abs(self.w - middle) < self.reach)
        behind = np.zeros(0, dtype=np.int64)
        if self.walled:
            behind = np.flatnonzero((np.abs(self.w.conj() - middle) < self.reach) & (self.w.imag > 1e-9 * self.reach))
        z = (np.concatenate([self.w[here], self.w[behind].conj()]) - middle) / self.reach
        weights = np.sqrt(1.0 - 0.9 * np.abs(z) ** 2)
        table = _harmonics(z)[0]
        if len(z) < table.shape[1]:
            raise NoChart('too few points')
        self.fit_here, self.fit_behind = here, behind
        self.fit = np.linalg.pinv(table * weights[:, None], rcond=1e-10) * weights

    def smooth(self, values, w, elements, sources, source_elements, powers) -> tuple:
        """(value at the wall, f, its slope d f / d x - i d f / d y) at w (n,), where values (k,) at the nodes are
        wall value + root x f, f = 0 at the wall, f smooth but for what the logarithms at `sources` (vortices of these
        powers) leave in it where the superfluid mass is uneven. Across a sharp edge of the solid the slopes of an uneven film
        jump, so that there only the nodes on the vortex's own face count."""
        wall = values[self.wall_at] if self.walled else 0.0
        field = (values - wall) / self.root
        if not self.uniform:
            near = np.abs(sources - self.middle) < self.reach
            sources, bends = sources[near], powers[near] * self.mass_at(sources[near], source_elements[near])[2]
            field -= self._bent(self.w, sources, bends)[0]
            values, slopes = self._bent(w, sources, bends)
            for index, (place, element) in enumerate(zip(w, elements)):
                face = self.on_face[self.face[self.position[element]]]
                nodes, known = self.w[face], field[face]
                if self.walled:
                    above = nodes.imag > 1e-9 * self.reach
                    nodes, known = np.concatenate([nodes, nodes[above].conj()]), np.concatenate([known, -known[above]])
                c, reach = _cubic_through(nodes - place, known, self.uneven_reach)
                values[index] += c[0]
                slopes[index] += complex(c[1], -c[2]) / reach
            return wall, values, slopes
        found = self.fit @ np.concatenate([field[self.fit_here], -field[self.fit_behind]])
        functions, slopes = _harmonics((w - self.middle) / self.reach)
        return wall, functions @ found, slopes @ found / self.reach

    def mass_at(self, w, elements) -> tuple:
        """Of sqrt(D) = 1 / p at w (n,): (its value, its gradient d / d x + i d / d y, (2, n) V = lap p / p and grad V); with
        root f = psi, lap f = V f. From a cubic through the nodes within MASS_REACH elements: the gradient of the elements
        jumps from one to the next, and the drift has it times ln(core)."""
        result = np.empty((4, len(w)), dtype=complex)
        for index, (place, element) in enumerate(zip(w, elements)):
            face = self.on_face[self.face[self.position[element]]]
            c, reach = _cubic_through(self.w[face] - place, 1.0 / self.root[face], self.mass_reach)
            over, tilt = c[0], complex(c[1], c[2]) / reach
            twice = 2.0 * (c[3] + c[5]) / reach ** 2
            change = complex(6.0 * c[6] + 2.0 * c[8], 6.0 * c[9] + 2.0 * c[7]) / reach ** 3
            result[:, index] = 1.0 / over, -tilt / over ** 2, twice / over, change / over - twice * tilt / over ** 2
        return result[0].real, result[1], result[2:]

    def _bent(self, w, sources, bends) -> tuple:
        """(values, d / d x - i d / d y) at w (p,) of functions g with lap g = (V + r . grad V) ln r about every source, less
        those of the images."""
        parts = [(sources, bends, 1.0)] + ([(sources.conj(), bends.conj(), -1.0)] if self.walled else [])
        values, slopes = 0.0, 0.0
        for places, (even, tilt), sign in parts:
            z = w[:, None] - places
            size = np.abs(z)
            square, logarithm = size ** 2, np.log(np.where(size > 0.0, size, 1.0))
            along = (tilt.conj() * z).real
            values = values + sign * (square * (0.25 * (logarithm - 1.0) * even.real
                                                + 0.125 * along * (logarithm - 0.75))).sum(axis=1)
            slopes = slopes + sign * (z.conj() * ((0.5 * logarithm - 0.25) * even.real + along * (0.25 * logarithm - 0.0625))
                                      + 0.125 * square * (logarithm - 0.75) * tilt.conj()).sum(axis=1)
        return values, slopes

    def read_map(self, elements, shares) -> tuple:
        """(w, d w by the second and third barycentric (n, 2), ln scale, its slopes (n, 2)) at places."""
        chart = self.chart
        rows = self.position[np.atleast_1d(elements)]
        values, slopes = chart.space.shape.read(np.atleast_2d(shares))
        dofs = chart.space.dofs[rows]
        return ((values * chart.w[dofs]).sum(axis=1), np.einsum('nia,ni->na', slopes, chart.w[dofs]),
                (values * chart.scale[dofs]).sum(axis=1), np.einsum('nia,ni->na', slopes, chart.scale[dofs]))

    def logarithms(self, w, scale) -> np.ndarray:
        """(k, n) ln |w' - w| at the nodes w', less that of the image behind a wall. A node in the vortex counts as NEAREST
        away on the film, the same in every chart (scale: ln |d w / d x| at w)."""
        values = np.log(np.maximum(np.abs(self.w[:, None] - w), NEAREST * np.exp(scale)))
        if self.walled:
            values -= np.log(np.maximum(np.abs(self.w[:, None] - w.conj()), NEAREST * np.exp(scale)))
        return values

    def depth(self, w) -> np.ndarray:
        """(n,) elements between w (n,) and the border of the chart."""
        return (np.abs(np.asarray(w)[:, None] - self.rim_w) / self.rim_sizes).min(axis=1)

    def readable(self, w) -> np.ndarray:
        return (self.depth(w) >= DEEP) & (np.abs(w - self.middle) <= OUTER * self.reach)

    def find(self, w) -> tuple:
        """(film element or -1, shares) of places w (n,) in the chart."""
        chart, shape = self.chart, self.chart.space.shape
        corners = chart.w[chart.space.dofs[:, :3]]
        found, result = np.full(len(w), -1, dtype=np.int64), np.zeros((len(w), 3))
        for index, place in enumerate(w):
            a, b, c = corners.T
            area = ((b - a).conj() * (c - a)).imag
            share = np.stack([((c - b).conj() * (place - b)).imag, ((a - c).conj() * (place - c)).imag,
                              ((b - a).conj() * (place - a)).imag], axis=1) / area[:, None]
            for row in np.argsort(-share.min(axis=1), kind='stable')[:6]:
                own = share[row].copy()
                for _ in range(8):
                    values, slopes = shape.read(own)
                    away, by = place - values @ chart.w[chart.space.dofs[row]], slopes.T @ chart.w[chart.space.dofs[row]]
                    size = (by[0].conj() * by[1]).imag
                    step = np.array([(away.conjugate() * by[1]).imag, (by[0].conjugate() * away).imag]) / size
                    own += [-step.sum(), *step]
                    if np.abs(step).max() < 1e-14:
                        break
                if own.min() > -1e-10:
                    found[index], result[index] = chart.elements[row], own
                    break
        return found, result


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
        self.blocks = space.stiffness_blocks(1.0 / (local @ QUADRATIC.read(space.rule[0])[0].T))
        self.roots = np.empty(space.count)
        self.roots[space.dofs] = np.sqrt(local @ QUADRATIC.read(space.shape.shares)[0].T)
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
        self.charts = []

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

    def step(self, places, steps) -> tuple:
        """(places after the steps d w (n,), crossed (loops, n)). Whoever moves vortices with quanta n adds crossed @ n to
        the quanta of the handle loops: the flow then goes on without a jump. An element of -1: left over an edge line.
        The charts stay; settle() changes them, between whole steps."""
        w = places.w + steps
        elements, shares = places.element.copy(), places.shares.copy()
        crossed = np.zeros((len(self.strips), len(w)))
        for number in np.unique(places.chart):
            chart, rows = self.charts[number], np.flatnonzero(places.chart == number)
            elements[rows], shares[rows] = chart.find(w[rows])
            gone = (elements[rows] < 0) & (w[rows].imag <= 0.0) if chart.walled else np.zeros(len(rows), dtype=bool)
            if (~gone & ((elements[rows] < 0) | ~chart.readable(w[rows]))).any():
                raise ValueError(f'{self.name}: a step of a vortex leads out of its chart: take shorter steps')
            stay = rows[elements[rows] >= 0]
            if len(self.strips) and len(stay):
                after = Places(places.chart[stay], w[stay], elements[stay], shares[stay])
                crossed[:, stay] = self._turns_at(chart, after) - self._turns_at(chart, places.take(stay))
        return Places(places.chart, w, elements, shares), crossed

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
        dofs, best, deepest, too_large, last = self.film.element_dofs, None, 0.0, math.inf, None
        size = SIZE * float(self.faces.sizes[element])
        away = dijkstra(self.faces.ways, directed=False, indices=dofs[element], min_only=True,
                        limit=size / SHRINK ** 4)[dofs].max(axis=1)
        for _ in range(TRIALS):
            elements = np.flatnonzero(away <= size)
            if last is None or len(elements) != last:
                last = len(elements)
                try:
                    chart = _FlowChart(self, elements, element, share)
                    depth = chart.depth(chart.middle)[0] if chart.chart.shares_kept().min() > FOLDED else 0.0
                    if depth > deepest:
                        best, deepest = chart, depth
                    if depth >= AIMED:
                        break
                except NoChart:
                    too_large = size
            larger = size / SHRINK
            if too_large > larger and best is not None:
                size = larger
            elif best is None:
                size *= SHRINK
            else:
                break
        if deepest >= DEEP:
            return best
        place = QUADRATIC.read(share)[0] @ self.faces.nodes[element]
        raise ValueError(f'{self.name}: the elements around the vortex at {place_of(place)} are too large to follow it: the film '
                         f'there needs {2 * int(DEEP)} or more elements across every hole, neck and bridge')

    def read(self, places) -> list:
        """[(chart number, rows of places in it, w, d w, ln scale, its slopes)]."""
        result = []
        for number in np.unique(places.chart):
            rows, chart = np.flatnonzero(places.chart == number), self.charts[number]
            w, by, scale, slope = chart.read_map(places.element[rows], places.shares[rows])
            if not chart.readable(w).all():
                raise RuntimeError(f'{self.name}: a vortex is read too close to the border of its chart: settle() was left out')
            result.append((int(number), rows, w, by, scale, slope))
        return result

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
        roots, root_slopes = self._roots_at(reads, places)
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
                pull += chart.uneven_load(w, strength, roots[rows])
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
                             roots, root_slopes, reads)

    def vectors(self, places, steps) -> np.ndarray:
        """(n, 3) tangent vectors that are the steps (n,) d w in the charts."""
        result = np.empty((len(places), 3))
        for _, rows, _, by, *_ in self.read(places):
            size = (by[:, 0].conj() * by[:, 1]).imag
            along = np.stack([(steps[rows].conj() * by[:, 1]).imag, (by[:, 0].conj() * steps[rows]).imag], axis=1) / size[:, None]
            tangents = np.einsum('nka,nkc->nac', QUADRATIC.read(places.shares[rows])[1], self.faces.nodes[places.element[rows]])
            result[rows] = np.einsum('na,nac->nc', along, tangents)
        return result

    def _roots_at(self, reads, places) -> tuple:
        """sqrt(D) (n,) at places and its gradient d / d x + i d / d y in the chart, from a smooth fit: that of the elements
        jumps from one to the next, and the drift has it times ln(core)."""
        roots, slopes = np.full(len(places), math.sqrt(self.mass_field[0])), np.zeros(len(places), dtype=complex)
        for number, rows, w, *_ in ([] if self.uniform else reads):
            roots[rows], slopes[rows] = self.charts[number].mass_at(w, places.element[rows])[:2]
        return roots, slopes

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


def _harmonics(z) -> tuple:
    """((n, t) harmonic polynomials of x + i y = z up to FIT_ORDER, (n, t) d / d x - i d / d y of them)."""
    powers = z[:, None] ** np.arange(FIT_ORDER + 1)
    slopes = np.arange(1, FIT_ORDER + 1) * powers[:, :-1]
    return (np.concatenate([powers.real, -powers[:, 1:].imag], axis=1),
            np.concatenate([np.zeros((len(z), 1)), slopes, 1j * slopes], axis=1))


def _cubic_through(z, values, reach) -> tuple:
    """((10,) coefficients of 1, x, y, x^2, x y, y^2, x^3, x^2 y, x y^2, y^3 in x + i y = z / reach closest to values (n,) at the
    places |z| < reach, the reach, larger than asked for where it holds too few); nodes near the middle count most. Lower powers
    alone where the nodes do not tell the higher ones, as on a face one element wide."""
    size = np.abs(z)
    while True:
        near = np.flatnonzero(size < reach)
        if len(near) >= 16 or len(near) == len(z):
            break
        reach *= 1.2
    x, y, weights = z[near].real / reach, z[near].imag / reach, (1.0 - (size[near] / reach) ** 2) ** 2
    table = np.stack([np.ones(len(x)), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], axis=1)
    weighted = table * weights[:, None]
    normal, right, result = weighted.T @ table, weighted.T @ values[near], np.zeros(10)
    for terms in (10, 6, 3):
        own = np.linalg.eigvalsh(normal[:terms, :terms])
        if own[0] > 1e-7 * own[-1]:
            result[:terms] = np.linalg.solve(normal[:terms, :terms], right[:terms])
            return result, reach
    raise ArithmeticError('a vortex on a face of the film with too few points around it')


@dataclass(frozen=True, eq=False)
class ChartSolution:
    """One flow of a ChartFlow. rest: nodal stream function but for the logarithms; constants: its values on the edge
    lines; fluxes, counts: of the handle loops, the energy of a loop is flux x count / 2; roots: sqrt(D) at the vortices."""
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
    root_slopes: np.ndarray
    reads: list

    def __post_init__(self):
        object.__setattr__(self, '_known', self._read())

    def _read(self) -> tuple:
        """(wall value, f, d f / d x - i d f / d y) at every vortex, where wall value + sqrt(D) f is the stream function but
        for its own logarithm."""
        flow, count = self.flow, len(self.quanta)
        walls, values, slopes = np.zeros(count), np.empty(count), np.empty(count, dtype=complex)
        strength = CIRCULATION_QUANTUM * self.quanta * self.roots / _TWO_PI
        total = self.rest.copy()
        for number, rows, w, _, scale, _ in self.reads:
            chart = flow.charts[number]
            total[chart.nodes] += chart.root * (chart.logarithms(w, scale) @ strength[rows])
        for number, rows, w, _, scale, _ in self.reads:
            chart = flow.charts[number]
            field = total[chart.nodes] + (self.fluxes @ chart.steps if len(self.fluxes) else 0.0)
            # vortices of other charts that lie in this one too are known there as well
            more = np.flatnonzero((chart.position[self.places.element] >= 0) & (self.places.chart != number))
            sources, sizes, powers = w, scale, strength[rows]
            if len(more):
                seen = chart.read_map(self.places.element[more], self.places.shares[more])
                sources, sizes = np.concatenate([w, seen[0]]), np.concatenate([scale, seen[2]])
                powers = np.concatenate([powers, strength[more]])
            field -= chart.root * (chart.logarithms(sources, sizes) @ powers)
            elements = self.places.element
            walls[rows], local, slope = chart.smooth(field, w, elements[rows], sources,
                                                     elements[np.concatenate([rows, more])], powers)
            apart, own = w[:, None] - sources, np.arange(len(rows))
            apart[own, own] = 1.0
            if not apart.all():
                raise ValueError(f'{flow.name}: two vortices lie at the same place')
            part = 1.0 / apart
            part[own, own] = 0.0
            local, slope = local + np.log(np.abs(apart)) @ powers, slope + part @ powers
            if chart.walled:
                apart = w[:, None] - sources.conj()
                local, slope = local - np.log(np.abs(apart)) @ powers, slope - (1.0 / apart) @ powers
            values[rows], slopes[rows] = local, slope
        return walls, values, slopes

    def energy(self, core_radius) -> float:
        """Kinetic energy [J] outside hollow cores of radius a0 [m]."""
        own = np.empty(len(self.quanta))
        for _, rows, _, _, scale, _ in self.reads:
            own[rows] = math.log(core_radius) + scale
        kappa = CIRCULATION_QUANTUM
        walls, values, _ = self._known
        whole = walls + self.roots * (values + kappa * self.quanta * self.roots / _TWO_PI * own)
        return float(0.5 * (self.constants @ self.circulations + self.fluxes @ self.counts - kappa * self.quanta @ whole))

    def rates(self, core_radius) -> np.ndarray:
        """(n,) complex d w / d t with which the flow carries every vortex, in its chart."""
        result = np.empty(len(self.quanta), dtype=complex)
        _, values, slopes = self._known
        for _, rows, _, by, scale, tilt in self.reads:
            size = (by[:, 0].conj() * by[:, 1]).imag

            def gradient(local):
                return 1j * (by[:, 0] * local[:, 1] - by[:, 1] * local[:, 0]) / size
            own, root = CIRCULATION_QUANTUM * self.quanta[rows] * self.roots[rows] / _TWO_PI, self.roots[rows]
            total = (root * (slopes[rows].conj() + 0.5 * own * gradient(tilt))
                     + (values[rows] + own * (math.log(core_radius) + scale)) * self.root_slopes[rows])
            result[rows] = 1j * np.exp(2.0 * scale) * total / root ** 2
        return result

    def vortex_velocities(self, core_radius) -> np.ndarray:
        """(n, 3) [m/s] velocity with which the flow carries every vortex, were it free."""
        return self.flow.vectors(self.places, self.rates(core_radius))
