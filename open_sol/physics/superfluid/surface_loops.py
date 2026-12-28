"""SurfaceLoops: the closed lines that a steady flow can run around on a film over faces of a 3D solid: its edge lines and
the loops of its handles (holes through the coated body). Host numpy, scipy inside functions."""
# Corners a < b < c of a film element are its first three dofs, its edges ab, ac, bc in this order; side = +1 where a, b, c runs
# counter-clockwise seen from outside the solid. "Film on the left" is meant from outside too.
#
# Edge lines: chains of mesh edges with one film element. Handles: with every edge line contracted to a point a connected part
# is a closed surface, V - E + F = 2 - 2 g; it has 2 g independent loops that bound no piece of film. A loop is a closed
# path through elements, given by the edges it crosses. Its crossing numbers y (one per mesh edge walked from the lower to the
# higher node: +1 from the right of the loop to its left, -1 back) add to 0 around every element: the "gradient" of a
# function that jumps by 1 across the loop, 0 along edge lines (vortex_flow_surface header).
# Loops of a part: from a root element the shortest ways to all others (a tree through elements), then a tree of nodes along
# mesh edges those ways do not cross, taking the edges that would close the longest loops first; each of the 2 g edges
# left over closes one loop with the ways to its two sides (J. Erickson, K. Whittlesey, Proc. SODA 2005: over all roots the
# shortest basis). Roots: the elements of the first basis, which every such loop crosses. Loops are independent when their
# numbers of crossings with the closed node paths of the first basis are.
import math
from functools import cached_property

import numpy as np

CREASE = math.cos(math.radians(20.0))      # n . n' of the faces beside a mesh edge below which the solid is bent there
MAX_ROOTS = 200                            # elements from which short loops around handles are looked for
_LOCAL_EDGES = np.array([[0, 1], [0, 2], [1, 2]])
_MIDDLES = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])


def place_of(point) -> str:
    return f'({point[0]:.6g}, {point[1]:.6g}, {point[2]:.6g}) m'


def film_nodes(space) -> np.ndarray:
    """(m, 6, 3) corners and edge middles (ab, ac, bc) of the film elements, as the geometry of the space has them."""
    if space.order == 2:
        return space.dof_points[space.element_dofs]
    corners = space.dof_points[space.element_dofs]
    return np.concatenate([corners, corners[:, _LOCAL_EDGES].mean(axis=2)], axis=1)


class SurfaceLoops:
    """Module header. sides (m,); edges (e, 2) node pairs; element_edges (m, 3); edge_elements (e, 2), -1: none;
    lines: per edge line its edges, nodes, part (0-based), area vector (1/2) closed int x x dl with the film on the left
    and centre; creases (e,) bool; genus (parts,)."""

    def __init__(self, space, name='superfluid film'):
        self.space, self.name = space, name
        self.nodes = film_nodes(space)
        corners, self.corner_dofs = self.nodes[:, :3], space.element_dofs[:, :3]
        turn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.sides = np.where(np.einsum('mc,mc->m', turn, space.normals.mean(axis=1)) > 0.0, 1, -1)
        pairs = self.corner_dofs[:, _LOCAL_EDGES]
        self._codes, inverse, counts = np.unique(pairs[..., 0] * space.n_dofs + pairs[..., 1], return_inverse=True,
                                                 return_counts=True)
        self.element_edges = np.asarray(inverse).reshape(-1, 3)
        self.edges = np.stack([self._codes // space.n_dofs, self._codes % space.n_dofs], axis=1)
        if (counts > 2).any():
            place = space.dof_points[self.edges[int(np.argmax(counts > 2))]].mean(axis=0)
            raise ValueError(f'{name}: {int(counts.max())} coated faces meet in one edge near {place_of(place)}, so a flow '
                             'has several ways to go there. Two solids touch along that edge: join them, or move them apart')
        order = np.argsort(self.element_edges.ravel(), kind='stable')
        starts = np.concatenate([[0], np.cumsum(counts)])
        self.edge_elements = np.full((len(self.edges), 2), -1, dtype=np.int64)
        self.edge_elements[:, 0] = order[starts[:-1]] // 3
        two = counts == 2
        self.edge_elements[two, 1] = order[starts[:-1][two] + 1] // 3
        self._local = np.zeros((len(self.edges), 2), dtype=np.int64)
        self._local[:, 0], self._local[two, 1] = order[starts[:-1]] % 3, order[starts[:-1][two] + 1] % 3
        # +1 where the element lies on the left of the edge walked from its lower to its higher node
        self._left = self.sides[self.edge_elements] * np.array([1, -1, 1])[self._local]
        if (self._left[two].sum(axis=1) != 0).any():
            raise ValueError(f'{name}: the outer sides of neighbouring film elements do not fit together')
        self.part_of_element = space.component_of_element
        self._check_fans()
        self.lines = self._edge_lines()
        self.creases = self._find_creases(two)
        self._count_handles()

    # ---- edge lines ----
    def _check_fans(self) -> None:
        """The elements around every node form one fan: the film nowhere touches itself in a point."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        count, rows, columns = self.corner_dofs.size, [], []
        both = self.edge_elements[:, 1] >= 0
        for end in range(2):
            local = _LOCAL_EDGES[self._local[both], end]                                        # (k, 2) corner in each element
            rows.append(3 * self.edge_elements[both, 0] + local[:, 0])
            columns.append(3 * self.edge_elements[both, 1] + local[:, 1])
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        graph = scipy.sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(count, count))
        fans = connected_components(graph, directed=False)[1]
        found = np.unique(np.stack([self.corner_dofs.ravel(), fans], axis=1), axis=0)[:, 0]
        nodes, counts = np.unique(found, return_counts=True)
        if (counts > 1).any():
            place = self.space.dof_points[nodes[int(np.argmax(counts > 1))]]
            raise ValueError(f'{self.name}: the film touches itself in the single point {place_of(place)}, where no flow can '
                             'pass and no edge line is clear: change the drawing or the coated faces there, or refine the mesh')
        self.n_nodes = len(nodes)

    def _edge_lines(self) -> list:
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        rim = np.flatnonzero(self.edge_elements[:, 1] < 0)
        self.line_of_node = np.full(self.space.n_dofs, -1, dtype=np.int64)
        if not len(rim):
            return []
        ends = self.edges[rim]
        graph = scipy.sparse.coo_matrix((np.ones(len(rim)), (ends[:, 0], ends[:, 1])), shape=(self.space.n_dofs,) * 2)
        labels = connected_components(graph, directed=False)[1][ends[:, 0]]
        # the way with the film on the left, over the bent edge
        way = np.where(self._left[rim, 0, None] > 0, ends, ends[:, ::-1])
        first, last = (self.space.dof_points[way[:, k]] for k in (0, 1))
        middle = self.nodes[self.edge_elements[rim, 0], 3 + self._local[rim, 0]]
        lines = []
        for label in np.unique(labels):
            own = np.flatnonzero(labels == label)
            lengths = np.linalg.norm(last[own] - first[own], axis=1)
            origin = lengths @ middle[own] / lengths.sum()
            a, b, m = first[own] - origin, last[own] - origin, middle[own] - origin
            bend = m - 0.5 * (a + b)                                     # (1/2) int x x dl of a parabola through a, m, b
            area = (0.5 * np.cross(a, b) + (2.0 / 3.0) * np.cross(bend, b - a)).sum(axis=0)
            nodes = np.unique(ends[own])
            self.line_of_node[nodes] = len(lines)
            lines.append({'edges': rim[own], 'nodes': nodes, 'part': int(self.part_of_element[self.edge_elements[rim[own[0]], 0]]),
                          'area': area, 'centre': origin, 'length': float(lengths.sum()),
                          'points': np.stack([first[own], middle[own], last[own]], axis=1)})
        return lines

    def _find_creases(self, inner) -> np.ndarray:
        from ...fem.assembly3d import _face_basis_derivatives
        tangents = np.einsum('qna,mnc->mqac', _face_basis_derivatives(2, _MIDDLES), self.nodes)
        normals = np.cross(tangents[:, :, 0], tangents[:, :, 1]) * self.sides[:, None, None]
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        beside = normals[self.edge_elements, self._local]                                       # (e, 2, 3)
        return inner & (np.einsum('ec,ec->e', beside[:, 0], beside[:, 1]) < CREASE)

    def corner_tips(self) -> tuple:
        """Per node of the film: (2 pi - the angles of its elements around it, 0 on edge lines and where a real corner of
        the solid is: other than none or two creases; its share of the film area; (n, 3) mean vector along the crease from
        node to node, 0 without). A smooth body has the angle 2 pi everywhere, also on a sharp rim; flat facets
        have not."""
        from ...fem.assembly3d import _face_basis_derivatives
        count, space = self.space.n_dofs, self.space
        one, two = np.moveaxis(np.einsum('qna,mnc->mqac', _face_basis_derivatives(2, np.eye(3)), self.nodes), 2, 0)
        first = np.stack([one[:, 0], -one[:, 1], -two[:, 2]], axis=1)
        second = np.stack([two[:, 0], two[:, 1] - one[:, 1], one[:, 2] - two[:, 2]], axis=1)
        angles = np.arctan2(np.linalg.norm(np.cross(first, second), axis=-1), (first * second).sum(axis=-1))
        nodes = self.corner_dofs.ravel()
        missing = np.where(np.isin(np.arange(count), nodes),
                           2.0 * math.pi - np.bincount(nodes, angles.ravel(), minlength=count), 0.0)
        ends = self.edges[self.creases]
        missing[~np.isin(np.bincount(ends.ravel(), minlength=count), (0, 2)) | (self.line_of_node >= 0)] = 0.0
        along, start = np.zeros((count, 3)), np.full(count, -1)
        for node, other in np.concatenate([ends, ends[:, ::-1]]).tolist():
            away = space.dof_points[other] - space.dof_points[node]
            along[node] += 0.5 * away if start[node] < 0 else -0.5 * away
            start[node] = other
        return missing, np.bincount(nodes, np.repeat(space.element_areas / 3.0, 3), minlength=count), along

    # ---- handles ----
    def _count_handles(self) -> None:
        space, count = self.space, self.space.n_components
        inner = self.edge_elements[:, 1] >= 0
        # nodes with every edge line as one
        self._merged = np.where(self.line_of_node >= 0, space.n_dofs + self.line_of_node, np.arange(space.n_dofs))
        vertices = np.unique(self._merged[self.corner_dofs])
        part = np.concatenate([space.component_of_dof, [line['part'] for line in self.lines]]).astype(np.int64)
        euler = (np.bincount(part[vertices], minlength=count)
                 - np.bincount(self.part_of_element[self.edge_elements[inner, 0]], minlength=count)
                 + np.bincount(self.part_of_element, minlength=count))
        if (euler % 2).any() or (euler > 2).any():
            raise RuntimeError(f'{self.name}: the film is no surface with an outside (Euler numbers {euler.tolist()})')
        self.genus, self._bases = (2 - euler) // 2, {}

    def _basis_from(self, root, part) -> list:
        """The 2 g loops of a part from one root element (module header), as (length, closing edge, elements, crossed
        edges)."""
        import scipy.sparse
        from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
        graph, inner, steps = self._ways(part)
        distance, before = dijkstra(graph, directed=False, indices=root, return_predecessors=True)
        first, second = self.edge_elements[inner].T
        crossed = (before[first] == second) | (before[second] == first)
        pairs = np.minimum(first, second) * self.space.n_elements + np.maximum(first, second)
        once = np.zeros(len(inner), dtype=bool)                                 # elements that share two edges: one is crossed
        once[np.unique(pairs, return_index=True)[1]] = True
        crossed &= once
        lengths = (distance[first] + distance[second] + steps)[~crossed]
        edges = inner[~crossed]
        low, high = np.sort(self._merged[self.edges[edges]], axis=1).T
        nodes, numbered = np.unique(np.stack([low, high]), return_inverse=True)
        low, high = np.asarray(numbered).reshape(2, -1)
        order = np.lexsort((-lengths, high, low))                               # of parallel edges the longest first
        leading = np.ones(len(order), dtype=bool)
        leading[1:] = (np.diff(low[order]) != 0) | (np.diff(high[order]) != 0)
        chosen = order[leading]
        chosen = chosen[low[chosen] != high[chosen]]
        weights = 2.0 * lengths.max() - lengths[chosen]                         # > 0
        tree = minimum_spanning_tree(scipy.sparse.csr_matrix((weights, (low[chosen], high[chosen])),
                                                             shape=(len(nodes),) * 2)).tocoo()
        codes = low[chosen] * len(nodes) + high[chosen]
        at = np.argsort(codes)
        small, large = np.minimum(tree.row, tree.col).astype(np.int64), np.maximum(tree.row, tree.col)
        kept = chosen[at[np.searchsorted(codes[at], small * len(nodes) + large)]]
        left = np.ones(len(edges), dtype=bool)
        left[kept] = False
        self._node_tree = edges[kept]
        return [(float(lengths[k]), int(edges[k]), *self._closed_way(before, int(edges[k]))) for k in np.flatnonzero(left)]

    def _ways(self, part) -> tuple:
        """(graph between neighbouring elements, inner edges of the part, step lengths across them)."""
        import scipy.sparse
        inner = np.flatnonzero((self.edge_elements[:, 1] >= 0)
                               & (self.part_of_element[self.edge_elements[:, 0]] == part))
        centres = self.nodes[:, :3].mean(axis=1)
        first, second = self.edge_elements[inner].T
        steps = np.linalg.norm(centres[first] - centres[second], axis=1)
        count = self.space.n_elements
        return scipy.sparse.csr_matrix((steps, (first, second)), shape=(count, count)), inner, steps

    def _closed_way(self, before, edge) -> tuple:
        """(elements, edges): the loop across `edge` closed by the ways to the root; edges[k] leads from elements[k] to the
        next."""
        ways = []
        for element in self.edge_elements[edge]:
            way = [int(element)]
            while before[way[-1]] >= 0:
                way.append(int(before[way[-1]]))
            ways.append(way)
        there, back = ways                                                     # each from its side of the edge to the root
        while len(there) > 1 and len(back) > 1 and there[-2] == back[-2]:
            there.pop()
            back.pop()
        elements = there[::-1] + back[:-1]
        return self.closed_path(elements, edge, there[0], back[0])

    def closed_path(self, elements, edge=-1, before=-1, after=-1) -> tuple:
        """(elements (k,), edges (k,)) of a closed way through neighbouring elements; the step before -> after uses
        `edge` (elements may share two)."""
        elements = np.asarray(elements, dtype=np.int64)
        following = np.roll(elements, -1)
        shared = (self.element_edges[elements][:, :, None] == self.element_edges[following][:, None, :]).any(axis=2)
        if not shared.any(axis=1).all():
            raise RuntimeError(f'{self.name}: the elements of a loop are no neighbours')
        edges = self.element_edges[elements, np.argmax(shared, axis=1)]
        edges[(elements == before) & (following == after)] = edge
        return elements, edges

    def crossings(self, loop):
        """(e,) crossing numbers y of a loop (elements, edges)."""
        elements, edges = loop
        left = np.where(self.edge_elements[edges, 0] == elements, self._left[edges, 0], self._left[edges, 1])
        return np.bincount(edges, left, minlength=len(self.edges)).astype(np.int64)

    def _node_paths(self, crossing_edges) -> np.ndarray:
        """(e, k) signed closed node paths: each of the k edges closed along the tree of nodes of the first basis."""
        import scipy.sparse
        from scipy.sparse.csgraph import breadth_first_order
        ends = self._merged[self.edges]
        tree = self._node_tree
        count = self.space.n_dofs + len(self.lines)
        graph = scipy.sparse.csr_matrix((np.arange(1, len(tree) + 1), (ends[tree, 0], ends[tree, 1])), shape=(count, count))
        root = int(ends[crossing_edges[0], 0])
        _, before = breadth_first_order(graph, root, directed=False, return_predecessors=True)
        step = dict(zip(zip(*ends[tree].T.tolist()), tree.tolist()))
        paths = np.zeros((len(self.edges), len(crossing_edges)), dtype=np.int64)
        for column, edge in enumerate(crossing_edges):
            paths[edge, column] += 1                                            # low -> high, back along the tree
            for node, sense in ((int(ends[edge, 1]), 1), (int(ends[edge, 0]), -1)):
                while before[node] >= 0:
                    parent = int(before[node])
                    forward = (node, parent) in step
                    paths[step[(node, parent) if forward else (parent, node)], column] += sense * (1 if forward else -1)
                    node = parent
        return paths

    def goes_around_handle(self, loop, part) -> bool:
        """Whether a loop bounds no piece of the film, even with its edge lines filled in."""
        if not self.genus[part]:
            return False
        return bool((self.crossings(loop) @ self._first_basis(part)[1]).any())

    def _first_basis(self, part) -> tuple:
        """(loops of the first basis of a part, their node paths), kept."""
        if part not in self._bases:
            root, wanted = int(np.flatnonzero(self.part_of_element == part)[0]), 2 * int(self.genus[part])
            first = self._basis_from(root, part)
            if len(first) != wanted:
                raise RuntimeError(f'{self.name}: {len(first)} loops around handles found, expected {wanted}')
            self._bases[part] = first, self._node_paths([entry[1] for entry in first])
        return self._bases[part]

    def handle_loops(self, part, marked=()) -> tuple:
        """(2 g independent loops of a part, the marked ones first; number of the first marked loop that depends on those
        before it, None for none)."""
        wanted = 2 * int(self.genus[part])
        if not wanted:
            return list(marked), (0 if marked else None)
        first, paths = self._first_basis(part)
        found, numbers = [], np.empty((0, wanted))

        def add(loop) -> bool:
            nonlocal numbers
            more = np.vstack([numbers, self.crossings(loop) @ paths])
            if np.linalg.matrix_rank(more) <= len(numbers):
                return False
            found.append(loop)
            numbers = more
            return True
        for index, loop in enumerate(marked):
            if not add(loop):
                return found, index
        if len(found) == wanted:
            return found, None
        roots = np.unique(np.concatenate([entry[2] for entry in first]))
        roots = roots[np.linspace(0, len(roots) - 1, min(len(roots), MAX_ROOTS)).astype(np.int64)]
        candidates = first + [entry for start in roots for entry in self._basis_from(int(start), part)]
        for _, _, elements, edges in sorted(candidates, key=lambda entry: entry[0]):
            if add((elements, edges)) and len(found) == wanted:
                break
        return found, None

    # ---- places ----
    def sections(self, point) -> list:
        """Loops that a plane through a point, across x, y or z, cuts out of the film and that enclose the point there:
        dicts loop (elements, edges), counter-clockwise seen from the + side of `axis`, area [m^2], centre."""
        point, result = np.asarray(point, dtype=np.float64), []
        places = self.space.dof_points
        for axis in range(3):
            across = [(axis + 1) % 3, (axis + 2) % 3]
            above = places[:, axis] > point[axis]
            cut = above[self.edges[:, 0]] != above[self.edges[:, 1]]
            inner = np.flatnonzero(cut & (self.edge_elements[:, 1] >= 0))
            ends = places[self.edges]
            following = {}
            for edge, pair in zip(inner.tolist(), self.edge_elements[inner].tolist()):
                for element in pair:
                    following.setdefault(element, []).append(edge)
            seen = set()
            for start in following:
                if start in seen:
                    continue
                elements, edges, element, last = [], [], start, -1
                while element not in seen:
                    seen.add(element)
                    ways = [edge for edge in following[element] if edge != last]
                    if len(following[element]) < 2:                             # it ends at an edge line
                        elements = []
                        break
                    last = ways[0]
                    elements.append(element)
                    edges.append(last)
                    pair = self.edge_elements[last]
                    element = int(pair[1] if pair[0] == element else pair[0])
                if not elements or element != start:
                    continue
                first, second = ends[edges, 0], ends[edges, 1]
                share = (point[axis] - first[:, axis]) / (second[:, axis] - first[:, axis])
                corners = first + share[:, None] * (second - first)
                area = _enclosed(corners[:, across] - point[across])
                if area == 0.0:
                    continue
                path = np.array(elements), np.array(edges)
                if area < 0.0:                                                  # walked clockwise: the other way round
                    path = path[0][::-1], np.roll(path[1][::-1], -1)
                result.append({'loop': path, 'area': abs(area), 'centre': corners.mean(axis=0), 'axis': axis,
                               'part': int(self.part_of_element[elements[0]])})
        return result

    def lines_around(self, point) -> list:
        """(size [m^2], number, axis, sense) of the edge lines that enclose a point, seen along the axis nearest to the
        normal of the line; size grows with the height of the point over it; sense +1: with the film on the left the line runs
        counter-clockwise seen from the + side of the axis."""
        result = []
        for number, line in enumerate(self.lines):
            axis, sense = self.axis_of_line(number)
            across = [(axis + 1) % 3, (axis + 2) % 3]
            area = _enclosed(self._walk(line['points'])[:, across] - np.asarray(point)[across])
            if area:
                result.append((abs(area) + math.pi * (point[axis] - line['centre'][axis]) ** 2, number, axis, sense))
        return sorted(result)

    def axis_of_line(self, number) -> tuple:
        area = self.lines[number]['area']
        axis = int(np.argmax(np.abs(area)))
        return axis, (1 if area[axis] > 0.0 else -1)

    @cached_property
    def rims(self) -> np.ndarray:
        """(e,) bool: edges of the film."""
        return self.edge_elements[:, 1] < 0

    def distance_to(self, point, chosen) -> float:
        """Distance [m] from a point to the nearest of the chosen mesh edges (bool per edge), inf for none."""
        lines, nearest = np.flatnonzero(chosen), math.inf
        middles = self.nodes[self.edge_elements[lines, 0], 3 + self._local[lines, 0]]
        ends = self.space.dof_points[self.edges[lines]]
        for first, second in ((ends[:, 0], middles), (middles, ends[:, 1])):
            way = second - first
            along = np.clip(((point - first) * way).sum(axis=1) / (way ** 2).sum(axis=1), 0.0, 1.0)
            nearest = min(nearest, float(np.linalg.norm(point - first - along[:, None] * way, axis=1).min(initial=math.inf)))
        return nearest

    @staticmethod
    def _walk(points) -> np.ndarray:
        """Corners and middles of the edges (k, 3, 3) of a closed line in their order."""
        begins = {tuple(place): index for index, place in enumerate(points[:, 0].tolist())}
        index, ordered = 0, []
        for _ in range(len(points)):
            ordered += [points[index, 0], points[index, 1]]
            index = begins[tuple(points[index, 2].tolist())]
        return np.array(ordered)

    def locate(self, point, elements=8) -> tuple:
        """(distance [m], film element, barycentrics (3,), place (3,)) of the film point nearest to a point (3,)."""
        from ...fem.assembly3d import _face_basis, _face_basis_derivatives
        from .solver_surface import _nearest_on_triangles
        point = np.asarray(point, dtype=np.float64)
        distance, share = _nearest_on_triangles(point, self.nodes[:, :3])
        near = np.argsort(distance, kind='stable')[:elements]
        bary, nodes = share[near], self.nodes[near]
        for _ in range(8):                                                      # Gauss-Newton on the bent faces
            place = np.einsum('kn,knc->kc', _face_basis(2, bary), nodes)
            first, second = np.moveaxis(np.einsum('kna,knc->kac', _face_basis_derivatives(2, bary), nodes), 1, 0)
            g11, g12, g22 = ((a * b).sum(axis=1) for a, b in ((first, first), (first, second), (second, second)))
            away = point - place
            p, q = (first * away).sum(axis=1), (second * away).sum(axis=1)
            size = g11 * g22 - g12 ** 2
            s, t = (g22 * p - g12 * q) / size, (g11 * q - g12 * p) / size
            bary = np.maximum(bary + np.stack([-s - t, s, t], axis=1), 0.0)
            bary /= bary.sum(axis=1, keepdims=True)
        place = np.einsum('kn,knc->kc', _face_basis(2, bary), nodes)
        away = np.linalg.norm(place - point, axis=1)
        best = int(np.argmin(away))
        return float(away[best]), int(near[best]), bary[best], place[best]


def _enclosed(polygon) -> float:
    """Signed area [m^2] of a closed polygon (k, 2) that has the origin inside, else 0."""
    following = np.roll(polygon, -1, axis=0)
    turn = polygon[:, 0] * following[:, 1] - polygon[:, 1] * following[:, 0]
    angles = np.arctan2(turn, (polygon * following).sum(axis=1))
    return 0.5 * float(turn.sum()) if abs(angles.sum()) > math.pi else 0.0
