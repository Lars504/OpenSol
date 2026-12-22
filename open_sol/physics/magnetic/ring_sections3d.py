"""Cross-section of a closed conductor ring on a tetrahedron mesh, found from the topology of its elements alone
(h_formulation3d: the drive of a conductor that closes on itself inside the window). Host numpy / scipy, no cupy.

A section is an integer chain c_f of the ring's interior faces (+-1 on a surface across the ring, 0 elsewhere) whose rim
C = sum_f c_f (circulation a -> b -> c -> a of face f, oriented along the crossing direction) lies on the ring's
surface: C . h is then the net current through the ring for every edge field h (Stokes; J = curl H is divergence free,
so every such surface gives the same current up to what leaks into the air). The rim leaves an interior edge (one on no
surface face of the ring) alone when the c_f around it cancel: one integer relation per interior edge. Modulo the
chains that enclose elements only (fixed by c_f = 0 on a spanning tree of the element graph) the solutions are the first
cohomology of the region: their number is its count of independent closed loops (first Betti number), 0 for a block, 1
for a ring, 2 for a figure of eight. Contacts along an edge or a point only do not join elements (no current crosses
them)."""
import heapq
from collections import namedtuple

import numpy as np

from ...fem.dofs3d import _face_edges

# loops: number of independent closed loops of the region; edges, signs: the rim C (mesh edges, nonzero integers) of one
# section and path the element centroids (p, 3) [m] of a closed path that crosses it once along +C (both None unless
# loops == 1)
RingSection = namedtuple('RingSection', 'loops edges signs path')
_RIM_SIGNS = np.array([1, -1, 1], dtype=np.int64)   # edges ab, ac, bc in the circulation a -> b -> c -> a


def element_graph(mesh, elements) -> tuple:
    """(interior faces, (k, 2) positions in `elements` of their two owners, CSR adjacency) of the elements joined by
    shared faces."""
    from scipy.sparse import coo_matrix
    flat = mesh.element_faces[elements].astype(np.int64).ravel()
    order = np.argsort(flat, kind='stable')
    ordered = flat[order]
    pairs = np.flatnonzero(ordered[1:] == ordered[:-1])
    owners = np.stack([order[pairs], order[pairs + 1]], axis=1) // 4
    size = len(elements)
    graph = coo_matrix((np.ones(pairs.size), (owners[:, 0], owners[:, 1])), shape=(size, size)).tocsr()
    return ordered[pairs], owners, graph


def tree_path(predecessors, start, end) -> np.ndarray:
    """Nodes start ... end along a spanning tree given by its predecessors (negative at the root)."""
    def to_root(node):
        nodes = [int(node)]
        while predecessors[nodes[-1]] >= 0:
            nodes.append(int(predecessors[nodes[-1]]))
        return nodes
    first, second = to_root(start), to_root(end)
    while len(first) > 1 and len(second) > 1 and first[-2] == second[-2]:   # down to the last common node
        first.pop()
        second.pop()
    return np.array(first + second[-2::-1], dtype=np.int64)


def element_path(mesh, elements, start, end):
    """Centroids (p, 3) [m] of a shortest face-connected path between two of the `elements` (positions start, end), None
    when they are not joined."""
    from scipy.sparse.csgraph import breadth_first_order
    _, _, graph = element_graph(mesh, elements)
    _, predecessors = breadth_first_order(graph, int(start), directed=False, return_predecessors=True)
    if start != end and predecessors[end] < 0:
        return None
    return mesh.centroids(np.asarray(elements)[tree_path(predecessors, start, end)])


def ring_section(mesh, elements, label) -> RingSection:
    """The RingSection of the region of mesh `elements`; ValueError (label first) when they form more than one body."""
    from scipy.sparse.csgraph import breadth_first_order
    elements = np.asarray(elements, dtype=np.int64)
    faces, owners, graph = element_graph(mesh, elements)
    order, predecessors = breadth_first_order(graph, 0, directed=False, return_predecessors=True)
    if order.size != elements.size:
        raise ValueError(f'{label} consists of separate bodies ({order.size} of its {elements.size} conducting '
                         'elements hang together by shared faces): use one conductor feature per ring')
    tree = (predecessors[owners[:, 0]] == owners[:, 1]) | (predecessors[owners[:, 1]] == owners[:, 0])
    corners = mesh.points[mesh.faces[faces]].astype(np.float64)
    centroids = mesh.centroids(elements)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    along = np.einsum('kc,kc->k', normal, centroids[owners[:, 1]] - centroids[owners[:, 0]])
    rims = np.where(along > 0.0, 1, -1)[:, None] * _RIM_SIGNS       # crossing from the first owner to the second
    edges = _face_edges(mesh, faces)
    surface = np.setdiff1d(mesh.element_faces[elements].ravel(), faces)
    interior = np.ones(mesh.n_edges, dtype=bool)
    interior[_face_edges(mesh, surface).ravel()] = False
    # incidences (relation = interior edge, unknown = face off the tree, coefficient)
    keep = interior[edges] & ~tree[:, None]
    relation = edges[keep]
    unknown = np.broadcast_to(np.arange(faces.size)[:, None], edges.shape)[keep]
    coefficient = rims[keep]
    open_faces = ~tree
    while relation.size:   # a relation with one unknown left makes it 0: peels everything but the section off
        single = np.bincount(relation, minlength=mesh.n_edges) == 1
        zero = unknown[single[relation]]
        if zero.size == 0:
            break
        open_faces[zero] = False
        keep = open_faces[unknown]
        relation, unknown, coefficient = relation[keep], unknown[keep], coefficient[keep]
    chain, loops, crossing = _integer_solution(relation, unknown, coefficient, np.flatnonzero(open_faces), label)
    if loops != 1:
        return RingSection(loops, None, None, None)
    values = np.zeros(faces.size, dtype=np.int64)
    values[list(chain)] = list(chain.values())
    used = np.flatnonzero(values)
    rim_edges, inverse = np.unique(edges[used].ravel(), return_inverse=True)
    sums = np.zeros(rim_edges.size, dtype=np.int64)
    np.add.at(sums, np.asarray(inverse).reshape(-1), (values[used, None] * rims[used]).ravel())
    rim = sums != 0
    if not rim.any() or interior[rim_edges[rim]].any():
        raise RuntimeError(f'{label}: the section across its ring does not end on its surface')
    first, second = owners[crossing]
    path = np.concatenate([[first], tree_path(predecessors, second, first)])   # through the face, back along the tree
    return RingSection(1, rim_edges[rim], sums[rim].astype(np.float64), centroids[path])


def _integer_solution(relation, unknown, coefficient, faces, label) -> tuple:
    """({face: integer}, number of free unknowns, the free face) of the homogeneous relations sum coefficient x
    c[unknown] = 0 per relation over the unknown `faces`: exact elimination, the shortest relation first, on a +-1
    pivot; with exactly one free unknown its solution of value 1 there (else {} and None)."""
    rows = {}
    for row, column, value in zip(relation.tolist(), unknown.tolist(), coefficient.tolist()):
        entries = rows.setdefault(row, {})
        entries[column] = entries.get(column, 0) + value
    columns = {}
    for row, entries in rows.items():
        for column in entries:
            columns.setdefault(column, set()).add(row)
    queue = [(len(entries), row) for row, entries in rows.items()]
    heapq.heapify(queue)
    solved = []   # (face, {other face: factor}): c[face] = sum factor x c[other], later entries first
    blocked = set()   # relations left without a +-1 coefficient
    while queue:
        length, row = heapq.heappop(queue)
        entries = rows.get(row)
        if not entries or len(entries) != length:
            continue   # used up, or queued again at its new length
        units = [column for column, value in entries.items() if abs(value) == 1 or length == 1]   # (k c = 0: c = 0)
        if not units:
            blocked.add(row)
            continue
        pivot = min(units, key=lambda column: len(columns[column]))
        sign = entries[pivot]
        expression = {column: -sign * value for column, value in entries.items() if column != pivot}
        solved.append((pivot, expression))
        for column in entries:
            columns[column].discard(row)
        del rows[row]
        for other in columns.pop(pivot):
            target = rows[other]
            factor = target.pop(pivot)
            for column, value in expression.items():
                total = target.get(column, 0) + factor * value
                if total:
                    target[column] = total
                    columns[column].add(other)
                elif column in target:
                    del target[column]
                    columns[column].discard(other)
            blocked.discard(other)
            heapq.heappush(queue, (len(target), other))
    if any(rows.get(row) for row in blocked):
        raise ValueError(f'{label}: the closed loops of its elements could not be separated (a region that is no '
                         'simple ring); split it into one conductor feature per loop')
    pivots = {pivot for pivot, _ in solved}
    free = [face for face in faces.tolist() if face not in pivots]
    if len(free) != 1:
        return {}, len(free), None
    solution = {free[0]: 1}
    for pivot, expression in reversed(solved):
        solution[pivot] = sum(factor * solution[column] for column, factor in expression.items())
    return solution, 1, free[0]


def loop_area(path, origin, closed=True) -> np.ndarray:
    """Vector area 1/2 sum (r_i - o) x (r_i+1 - o) [m^2] of a path (p, 3) about `origin`; closed: back to its start."""
    arms = np.asarray(path, dtype=np.float64) - origin
    following = np.roll(arms, -1, axis=0)
    area = 0.5 * np.cross(arms, following)
    return area.sum(axis=0) if closed else area[:-1].sum(axis=0)
