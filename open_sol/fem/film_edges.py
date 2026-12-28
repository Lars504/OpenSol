"""Small elements beside the sharp convex edges of a film mesh (film_skin): its triangles near them are cut, without
gmsh. Host numpy, scipy inside functions."""
# Surface tension thins a film within one healing length of a sharp edge. Two layouts, both of parts of the triangles
# there were, so that places, bends and edge lines of the mesh stay the same:
#   rows    lines parallel to the edge in the triangles that touch it, the first `size` from it, each further one
#           GROWTH x the step before: long elements, enough for a thickness and waves that change across the edge.
#           Every element on an edge gets the same few rows, however long the edge is;
#   even    triangles are halved at their longest sides until none is longer than LONG x (size + SLOPE x its distance
#           to the edge): what vortices need, whose own flow changes both ways. About COUNT x length / size triangles.
#           Where that is more than MOST, the size is larger along the edge and rows follow.
# Checked with a disk of 3 um, film of 10 nm, healing length 61 nm: lowest ten waves within 0.4 % of the axisymmetric
# film with rows (5 % off without, elements of 0.2 to 1 um); GROWTH up to 3.5 makes no difference. With SLOPE 0.5
# moving vortices find no map (vortex_flow_charts) here and there.
import math

import numpy as np

SHARP = math.radians(30.0)     # least angle between the normals of two faces at a sharp edge (superfluid.convex_edges)
GROWTH = 2.5
LAST = 0.6                     # a row is left out where less than this x its width would be left behind it
SLOPE, LONG = 0.35, 1.25
COUNT, MOST = 38.0, 60000
ROUNDS = 60
_SIDES = ((0, 1), (1, 2), (2, 0))


def refine_edges(points, triangles, sides, solid, size, even, window) -> tuple:
    """(points, triangles (m, 6), sides (m, 2)) as in film_skin.skin_mesh with small elements beside the sharp convex
    edges between two film faces. solid {volume tag: bool}: a film lies between one that is and one that is not;
    size [m], even: see module header; places on the sides of the window stay exactly there."""
    mesh = points, triangles, sides
    ends = _sharp_edges(*mesh, solid)
    if not len(ends):
        return mesh
    if even:
        lengths = np.linalg.norm(points[ends[:, :2]] - points[ends[:, 2]][:, None], axis=2).sum()
        many = COUNT * lengths / size > MOST
        coarse = 1.5 * COUNT * lengths / MOST if many else size                            # rows add half as many
        lines = _line_places(points, ends, 0.5 * coarse)
        for _ in range(ROUNDS):
            marks = _too_long(mesh, lines, coarse)
            if not marks.any():
                break
            mesh = _halved(mesh, marks)
        else:
            raise RuntimeError('the film mesh: the elements beside the sharp edges did not become small enough')
        ends = _sharp_edges(*mesh, solid) if many else ends[:0]
    if len(ends):
        mesh = _halved(mesh, _between_edges(mesh, ends))         # else rows of both edges would meet in one triangle
        mesh = _rows(mesh, ends, size)
    points, slack = mesh[0], 1e-9 * max(window[3 + axis] - window[axis] for axis in range(3))
    for axis in range(3):
        for value in (window[axis], window[3 + axis]):
            points[np.abs(points[:, axis] - value) <= slack, axis] = value
    return mesh


# ---- edges ----
def _edge_numbers(triangles) -> tuple:
    """(edges (e, 2) of corner nodes, (m, 3) edge of the sides ab, bc, ca)."""
    pairs = np.sort(np.stack([triangles[:, side] for side in _SIDES], axis=1), axis=2).reshape(-1, 2)
    edges, number = np.unique(pairs, axis=0, return_inverse=True)
    return edges, number.reshape(-1, 3)


def _sharp_edges(points, triangles, sides, solid) -> np.ndarray:
    """(e, 3) corner nodes and middle node of the sides that two film faces share at SHARP or more, the solid within."""
    inside = np.array([[tag >= 0 and bool(solid[tag]) for tag in pair] for pair in sides.tolist()]).reshape(-1, 2)
    film = np.flatnonzero((inside[:, 0] != inside[:, 1]) & (sides >= 0).all(axis=1))
    edges, number = _edge_numbers(triangles[film])
    flat = number.ravel()
    order, counts = np.argsort(flat, kind='stable'), np.bincount(flat, minlength=len(edges))
    paired = np.flatnonzero(counts == 2)
    start = (np.cumsum(counts) - counts)[paired]
    normals, away = [], []
    for places in (order[start], order[start + 1]):
        rows, side = film[places // 3], places % 3
        own, corners = np.arange(len(rows)), triangles[rows]
        a, b, c, middle, *others = (points[corners[own, column]] for column in (
            side, (side + 1) % 3, (side + 2) % 3, 3 + side, 3 + (side + 1) % 3, 3 + (side + 2) % 3))
        across = 2.0 * (others[0] + others[1] - middle) - c - 0.5 * (a + b)             # slope of the bent face there
        normal = np.cross(b - a, across) * np.where(inside[rows, 0], -1.0, 1.0)[:, None]          # out of the solid
        normals.append(normal / np.linalg.norm(normal, axis=1)[:, None])
        away.append(across)
        middles = corners[own, 3 + side]
    turn = np.arccos(np.clip((normals[0] * normals[1]).sum(axis=1), -1.0, 1.0))
    sharp = (turn >= SHARP * (1.0 - 1e-9)) & ((normals[0] * away[1]).sum(axis=1) < 0.0)
    return np.column_stack([edges[paired[sharp]], middles[sharp]])


# ---- cutting triangles ----
def _cut(mesh, extra, parent, corners, shares) -> tuple:
    """The mesh of triangles with these corner nodes (k, 3) and their shares (k, 3, 3) in the bent triangles `parent`;
    extra: places of the new corner nodes, which follow the points there are."""
    points, triangles, sides = mesh
    edges, number = _edge_numbers(corners)
    first = np.unique(number, return_index=True)[1]
    row, side = first // 3, first % 3
    where = 0.5 * (shares[row, side] + shares[row, (side + 1) % 3])
    middles = _places(points, triangles[parent[row]], where)
    count = len(points) + len(extra)
    return (np.concatenate([points, extra, middles]), np.column_stack([corners, count + number]), sides[parent])


def _places(points, triangles, shares) -> np.ndarray:
    """(k, 3) places with these shares (k, 3) in bent triangles (k, 6)."""
    a, b, c = shares.T
    values = np.stack([a * (2.0 * a - 1.0), b * (2.0 * b - 1.0), c * (2.0 * c - 1.0), 4.0 * a * b, 4.0 * b * c,
                       4.0 * c * a], axis=1)
    return np.einsum('ki,kic->kc', values, points[triangles])


def _halved(mesh, marks) -> tuple:
    """Every triangle cut at the middles of its marked sides (m, 3), the longest first; neighbours mark alike."""
    points, triangles, _ = mesh
    if not marks.any():
        return mesh
    nodes = points[triangles[:, :3]]
    lengths = np.linalg.norm(nodes[:, [1, 2, 0]] - nodes, axis=2)                          # ab, bc, ca
    start = np.argmax(np.where(marks, lengths, -1.0), axis=1)
    turn = (start[:, None] + np.arange(3)) % 3                                       # the longest marked one is ab
    rows = np.arange(len(triangles))[:, None]
    corners, middles, marks = triangles[rows, turn], triangles[rows, 3 + turn], marks[rows, turn]
    unit = np.eye(3)
    a, b, c = unit
    ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
    parts = []
    for bc_cut in (False, True):
        for ca_cut in (False, True):
            own = np.flatnonzero(marks[:, 0] & (marks[:, 1] == bc_cut) & (marks[:, 2] == ca_cut))
            one = ((0, 3, 5), (5, 3, 2)) if ca_cut else ((0, 3, 2),)
            two = ((3, 1, 4), (3, 4, 2)) if bc_cut else ((3, 1, 2),)
            names, table = np.concatenate([corners[own], middles[own]], axis=1), np.stack([a, b, c, ab, bc, ca])
            parts += [(own, names[:, list(child)], table[list(child)]) for child in one + two]
    whole = np.flatnonzero(~marks[:, 0])
    parts.append((whole, corners[whole], unit))
    parent = np.concatenate([own for own, _, _ in parts])
    found = np.concatenate([names for _, names, _ in parts])
    shares = np.concatenate([np.broadcast_to(table, (len(own), 3, 3)) for own, _, table in parts])
    back = np.empty_like(shares)
    np.put_along_axis(back, np.broadcast_to(turn[parent][:, None], shares.shape), shares, axis=2)
    return _cut(mesh, np.zeros((0, 3)), parent, found, back)                       # the old middles are the new corners


def _between_edges(mesh, ends) -> np.ndarray:
    """(m, 3) marks of the sides that join two nodes on sharp edges without lying on one."""
    points, triangles, _ = mesh
    on = np.zeros(len(points), dtype=bool)
    on[ends[:, :2]] = True
    edges, number = _edge_numbers(triangles)
    return (on[edges].all(axis=1) & ~_among(edges, ends, len(points)))[number]


def _among(edges, ends, count) -> np.ndarray:
    low = np.sort(ends[:, :2], axis=1)
    return np.isin(edges[:, 0].astype(np.int64) * count + edges[:, 1], low[:, 0].astype(np.int64) * count + low[:, 1])


# ---- even elements ----
def _line_places(points, ends, step) -> np.ndarray:
    """Places along the edges, `step` or less apart."""
    a, b, middle = (points[ends[:, column]] for column in range(3))
    counts = np.ceil(np.linalg.norm(b - a, axis=1) * 1.1 / step).astype(np.int64) + 1
    row = np.repeat(np.arange(len(ends)), counts)
    t = ((np.arange(len(row)) - np.repeat(np.cumsum(counts) - counts, counts)) / (counts[row] - 1))[:, None]
    return (1.0 - t) * (1.0 - 2.0 * t) * a[row] + t * (2.0 * t - 1.0) * b[row] + 4.0 * t * (1.0 - t) * middle[row]


def _too_long(mesh, lines, size) -> np.ndarray:
    """(m, 3) marks of the sides that are too long, and of the longest side of every triangle that has one."""
    from scipy.spatial import cKDTree
    points, triangles, _ = mesh
    edges, number = _edge_numbers(triangles)
    ends = points[edges]
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    marked, long = np.zeros(len(edges), dtype=bool), np.flatnonzero(lengths > size)
    if len(long):
        near = cKDTree(lines).query(np.concatenate([ends[long].reshape(-1, 3), ends[long].mean(axis=1)]))[0]
        near = np.minimum(near[:2 * len(long)].reshape(-1, 2).min(axis=1), near[2 * len(long):])
        marked[long] = lengths[long] > LONG * (size + SLOPE * near)
    longest = number[np.arange(len(number)), np.argmax(lengths[number], axis=1)]
    while True:
        more = np.unique(longest[marked[number].any(axis=1)])
        if marked[more].all():
            return marked[number]
        marked[more] = True


# ---- rows ----
def _rows(mesh, ends, size) -> tuple:
    points, triangles, _ = mesh
    on = np.zeros(len(points), dtype=bool)
    on[ends[:, :2]] = True
    edges, number = _edge_numbers(triangles)
    cut = np.flatnonzero(on[edges[:, 0]] != on[edges[:, 1]])                       # from a sharp edge into its face
    node = np.where(on[edges[cut, 0]], edges[cut, 0], edges[cut, 1])
    far = edges[cut].sum(axis=1) - node
    distance = _distances(points, ends, node, points[far])
    # the same distances from the edge on all of them, as many as there is room for
    widths = size * GROWTH ** np.arange(max(math.ceil(math.log(max(distance.max(initial=0.0) / size, 1.0) + 1.0)
                                                      / math.log(GROWTH)), 1) + 1)
    lines = np.cumsum(widths)
    counts = (distance[:, None] - lines >= LAST * widths).sum(axis=1)
    halved = (counts == 0) & (distance > size * (1.0 + 1e-6))
    counts[halved] = 1
    first = len(points) + np.cumsum(counts) - counts                                       # nodes of an edge: in a row
    parts = np.minimum(lines / distance[:, None], 1.0)
    parts[halved, 0] = 0.5
    count_of, first_of = np.zeros(len(edges), dtype=np.int64), np.zeros(len(edges), dtype=np.int64)
    parts_of = np.zeros((len(edges), len(lines)))
    count_of[cut], first_of[cut], parts_of[cut] = counts, first, parts
    sharp = on[triangles[:, :3]]
    touching = sharp.sum(axis=1)
    whole = np.flatnonzero((touching == 0) | (touching == 3))
    found = [(whole, triangles[whole, :3], np.broadcast_to(np.eye(3), (len(whole), 3, 3)))]
    extra = np.zeros((int(counts.sum()), 3))
    for two in (True, False):
        own = np.flatnonzero(touching == (2 if two else 1))
        # two: ab on the edge, rails ac and bc; one: a on it, rails ab and ac
        start = (np.argmin(sharp[own], axis=1) + 1) % 3 if two else np.argmax(sharp[own], axis=1)
        turn = (start[:, None] + np.arange(3)) % 3
        rails = np.stack([number[own, turn[:, 2]], number[own, turn[:, 1 if two else 0]]], axis=1)
        if not two:
            rails = rails[:, ::-1]
        ways = ((0, 2), (1, 2)) if two else ((0, 1), (0, 2))
        kinds, kind = np.unique(count_of[rails], axis=0, return_inverse=True)
        for index, (left, right) in enumerate(kinds.tolist()):
            some = np.flatnonzero(kind.ravel() == index)
            rows, turned = own[some], turn[some]
            nodes, shares = [], []                                              # along both rails: (k, n), (k, n, 3)
            for (tail, head), rail, count in zip(ways, rails[some].T, (left, right)):
                share = np.pad(parts_of[rail, :count], ((0, 0), (1, 1)), constant_values=((0.0, 0.0), (0.0, 1.0)))
                place = np.zeros((len(some), count + 2, 3))
                each = np.arange(len(some))[:, None]
                place[each, np.arange(count + 2), turned[:, tail][:, None]] = 1.0 - share
                place[each, np.arange(count + 2), turned[:, head][:, None]] += share
                new = first_of[rail][:, None] + np.arange(count)
                nodes.append(np.concatenate([triangles[rows, turned[:, tail]][:, None], new,
                                             triangles[rows, turned[:, head]][:, None]], axis=1))
                shares.append(place)
                extra[new.ravel() - len(points)] = _places(points, np.repeat(triangles[rows], count, axis=0),
                                                           place[:, 1:-1].reshape(-1, 3))
            for child in _between_rails(left, right, two):
                found.append((rows, np.stack([nodes[rail][:, step] for rail, step in child], axis=1),
                              np.stack([shares[rail][:, step] for rail, step in child], axis=1)))
    return _cut(mesh, extra, *(np.concatenate([entry[column] for entry in found]) for column in range(3)))


def _between_rails(left, right, two) -> list:
    """Triangles ((rail, step), ..) between two sides with `left` and `right` new nodes; two: they start at the ends of
    the edge and meet, else they start at one node of it."""
    triangles, i, j = [], 0, 0
    if not two:
        triangles, i, j = [((0, 0), (0, 1), (1, 1))], 1, 1
    last = (left, right) if two else (left + 1, right + 1)
    while (i, j) != last:
        if j == last[1] or i < last[0] and i <= j:
            triangles.append(((0, i), (1, j), (0, i + 1)) if two else ((0, i), (0, i + 1), (1, j)))
            i += 1
        else:
            triangles.append(((0, i), (1, j), (1, j + 1)) if two else ((0, i), (1, j + 1), (1, j)))
            j += 1
    if two:
        triangles.append(((0, left), (1, right), (0, left + 1)))
    return triangles


def _distances(points, ends, node, places) -> np.ndarray:
    """(k,) distance of places (k, 3) from the sharp edges that end at node (k,)."""
    import scipy.sparse
    count, rows = len(points), np.arange(len(ends))
    beside = scipy.sparse.csr_matrix((np.ones(2 * len(ends)), (ends[:, :2].T.ravel(), np.tile(rows, 2))),
                                     shape=(count, len(ends)))[node].tocoo()
    result = np.full(len(node), np.inf)
    for tail, head in ((0, 2), (2, 1)):                                                    # both halves of a bent edge
        a, b = points[ends[beside.col, tail]], points[ends[beside.col, head]]
        t = ((places[beside.row] - a) * (b - a)).sum(axis=1) / ((b - a) ** 2).sum(axis=1)
        away = places[beside.row] - a - np.clip(t, 0.0, 1.0)[:, None] * (b - a)
        np.minimum.at(result, beside.row, np.linalg.norm(away, axis=1))
    return result
