"""Graded boundary layers of the built-in triangle mesher: stretched element rows along chosen PSLG segments (object
sides, window sides), built before the Delaunay refinement as fixed nodes offset from the side by the layer heights
d_k = first (growth^k - 1) / (growth - 1); the refinement then leaves the layer zone alone (mesher.mesh_pslg layers=).
Host numpy, scipy inside functions.

Rules (help: MeshBoundaryLayerSpec in model/describe.py):
- A chain is a run of selected segments joined end to start with the layer side on the left (segments oriented so).
  Interior vertices offset along the bisector of the two side normals with the miter 1 / cos(turn / 2), so the rows
  stay parallel to both sides at a corner; a turn above MAX_TURN_DEG raises.
- An open chain end whose vertex has another PSLG segment going into the layer side within MAX_END_SKEW_DEG of the
  end normal offsets along that segment, and the layer heights split that side (and the next segments of its piece)
  into vertices of the PSLG, so the end column lies ON the neighbouring side (a conductor's long sides layered, its
  short sides split at the layer heights). Without such a segment the end column runs along the normal.
- Fail loudly: folded rows (a non-positive quad), two zones overlapping, a PSLG vertex inside a zone, a segment
  crossing a zone, a side too short for the layers split onto it, two chains meeting at one vertex with different
  heights: ValueError naming the layer and the place."""
import math
from dataclasses import dataclass, replace

import numpy as np

MAX_TURN_DEG = 120.0       # largest turn of the side normal at a chain vertex (a corner of 60 deg on the layer side)
MAX_END_SKEW_DEG = 60.0    # largest angle between an open end's normal and the side its column follows
MAX_LAYERS = 60
_INSIDE_TOLERANCE = 1e-9   # relative to the quad size: points on a quad edge are not inside it


@dataclass(frozen=True, eq=False)
class LayerChainRequest:
    """Layers on the PSLG segments `segments` (int indices) with the layer side given per segment by `left` (True: on
    the left of vertices a -> b of pslg.segments, False: on the right), heights from first [m], growth (>= 1) and
    count; label names them in errors."""
    segments: np.ndarray
    left: np.ndarray
    first: float
    growth: float
    count: int
    label: str


@dataclass(frozen=True, eq=False)
class LayerSet:
    """The layer zones of a PSLG after add_boundary_layers: per node (the new PSLG's vertices) its chain (-1: none),
    row (0 on the side, k the k-th layer) and column along the chain; per chain its column count and whether it is
    closed; exempt (n_segments,) bool: the layered side segments (never encroached; split only when the layer nodes
    keep one from being a Delaunay edge); quads (n, 4, 2) [m]
    of every layer cell (the zone, for rejecting refinement points); labels per chain."""
    node_chain: np.ndarray
    node_row: np.ndarray
    node_column: np.ndarray
    chain_columns: np.ndarray
    chain_closed: np.ndarray
    exempt: np.ndarray
    quads: np.ndarray
    labels: tuple

    def zone_triangles(self, triangles, points=None, quads=None) -> np.ndarray:
        """bool per triangle (node indices into the PSLG vertices followed by any later nodes, which are never zone
        nodes): the triangles of one layer cell, i.e. all three nodes zone nodes of one chain within two adjacent rows
        and two adjacent columns (a closed chain wraps); with points, also every triangle whose centroid lies inside a
        layer cell (a cell whose side the mesher had to split: see mesher._RefineState._encroached_segments). quads:
        the cells in the frame of points (default self.quads, physical)."""
        triangles = np.asarray(triangles, dtype=np.int64)
        if points is not None:
            structural = self.zone_triangles(triangles)
            rest = np.flatnonzero(~structural)
            if len(rest):
                centroids = np.asarray(points, dtype=np.float64)[triangles[rest]].mean(axis=1)
                structural[rest] = _points_in_quads(centroids, self.quads if quads is None else quads)
            return structural
        n_nodes = len(self.node_chain)
        known = (triangles < n_nodes).all(axis=1)
        result = np.zeros(len(triangles), dtype=bool)
        if not known.any():
            return result
        rows = triangles[known]
        chain = self.node_chain[rows]
        same = (chain >= 0).all(axis=1) & (chain == chain[:, :1]).all(axis=1)
        row = self.node_row[rows]
        row_span = row.max(axis=1) - row.min(axis=1)
        column = self.node_column[rows].astype(np.int64)
        columns = self.chain_columns[np.maximum(chain[:, 0], 0)]
        closed = self.chain_closed[np.maximum(chain[:, 0], 0)]
        low, high = column.min(axis=1), column.max(axis=1)
        column_span = high - low
        wrapped = closed & (low == 0) & (high == columns - 1)   # columns 0 and n-1 of a closed chain are neighbours
        result[np.flatnonzero(known)] = same & (row_span <= 1) & ((column_span <= 1) | wrapped)
        return result

    def in_zone(self, points) -> np.ndarray:
        """bool per point [m] strictly inside a layer cell (quads)."""
        return _points_in_quads(np.asarray(points, dtype=np.float64), self.quads)


def layer_heights(first, growth, count) -> np.ndarray:
    """Float64 (count,) cumulative heights [m] of the layer rows: first, first (1 + growth), ..."""
    first, growth, count = float(first), float(growth), int(count)
    if not (math.isfinite(first) and first > 0.0):
        raise ValueError(f'boundary layer: first thickness must be finite and > 0 m, got {first}')
    if not (math.isfinite(growth) and growth >= 1.0):
        raise ValueError(f'boundary layer: growth must be finite and >= 1, got {growth}')
    if not 1 <= count <= MAX_LAYERS:
        raise ValueError(f'boundary layer: layers must be 1 .. {MAX_LAYERS}, got {count}')
    return first * np.cumsum(growth ** np.arange(count))


def _left_normal(start, end):
    direction = end - start
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    return np.stack([-direction[..., 1], direction[..., 0]], axis=-1) / length


def _chains(oriented, label_of, vertices):
    """[(vertex list, segment list (rows of oriented), closed)] of oriented segments (k, 2) joined end -> start."""
    outgoing, incoming = {}, {}
    for index, (a, b) in enumerate(oriented):
        for table, key in ((outgoing, int(a)), (incoming, int(b))):
            if key in table:
                xy = vertices[key]
                raise ValueError(f'boundary layers {label_of[table[key]]} and {label_of[index]} meet at '
                                 f'({xy[0]:.6g}, {xy[1]:.6g}) m from the same side: select each side once')
            table[key] = index
    seen = np.zeros(len(oriented), dtype=bool)
    chains = []
    starts = [index for index, (a, _) in enumerate(oriented) if int(a) not in incoming]
    for start in starts + list(range(len(oriented))):
        if seen[start]:
            continue
        segment_list, vertex_list = [], [int(oriented[start][0])]
        index = start
        closed = False
        while True:
            seen[index] = True
            segment_list.append(index)
            end = int(oriented[index][1])
            vertex_list.append(end)
            following = outgoing.get(end)
            if following is None:
                break
            if following == start:
                closed = True
                vertex_list.pop()
                break
            if seen[following]:
                break
            index = following
        chains.append((vertex_list, segment_list, closed))
    return chains


def _vertex_segments(segments, n_vertices):
    """{vertex: [segment indices]} of a PSLG segment array."""
    table = [[] for _ in range(n_vertices)]
    for index, (a, b) in enumerate(segments):
        table[int(a)].append(index)
        table[int(b)].append(index)
    return table


class _Splits:
    """Split points requested on PSLG segments: per segment [(t in (0, 1) from vertex a, point, owner)]."""

    def __init__(self):
        self.by_segment = {}

    def add(self, segment, t, point, owner):
        self.by_segment.setdefault(int(segment), []).append((float(t), np.asarray(point, dtype=np.float64), owner))


def _walk_side(pslg, vertex_segments, start_vertex, first_segment, distances, owner, splits, label, chain_vertices):
    """Points along the PSLG polyline leaving start_vertex through first_segment at arc lengths `distances` (the end
    column of a chain): split requests on the segments they fall in; the walk follows the piece through vertices of
    degree 2. Returns the (count, 2) points; ValueError when the polyline ends (a junction, a piece end or a layered
    vertex) before the last distance."""
    points = np.empty((len(distances), 2))
    vertex, segment = int(start_vertex), int(first_segment)
    travelled = 0.0
    k = 0
    while k < len(distances):
        a, b = (int(value) for value in pslg.segments[segment])
        forward = a == vertex
        other = b if forward else a
        p, q = pslg.vertices[vertex], pslg.vertices[other]
        length = float(np.linalg.norm(q - p))
        while k < len(distances) and distances[k] < travelled + length * (1.0 - 1e-9):
            fraction = (distances[k] - travelled) / length
            point = p + fraction * (q - p)
            curve = int(pslg.segment_curve[segment])
            if curve >= 0:
                point = pslg.curves[curve].project(point[None])[0]
            points[k] = point
            splits.add(segment, fraction if forward else 1.0 - fraction, point, owner)
            k += 1
        if k == len(distances):
            break
        travelled += length
        if abs(distances[k] - travelled) <= 1e-9 * max(length, distances[k]):
            raise ValueError(f'boundary layer {label}: a layer row ends exactly on the vertex ({q[0]:.6g}, '
                             f'{q[1]:.6g}) m of the side it splits; change first / growth slightly')
        following = [index for index in vertex_segments[other] if index != segment]
        if len(following) != 1 or other in chain_vertices:
            raise ValueError(f'boundary layer {label}: its {len(distances)} layers ({distances[-1]:.4g} m) are '
                             f'thicker than the side they split from ({pslg.vertices[start_vertex][0]:.6g}, '
                             f'{pslg.vertices[start_vertex][1]:.6g}) m, which ends after {travelled:.4g} m')
        vertex, segment = other, following[0]
    return points


def _points_in_quads(points, quads, exclude=None) -> np.ndarray:
    """bool per point strictly inside one of the quads (n, 4, 2): inside either triangle of either diagonal split
    (a convex quad: its interior), vectorised over the k-d tree candidate pairs within the largest quad radius;
    exclude(points index array, quads index array) -> bool per pair never counted (a quad's own corners)."""
    if not len(points) or not len(quads):
        return np.zeros(len(points), dtype=bool)
    from scipy.spatial import cKDTree
    centres = quads.mean(axis=1)
    radius = float(np.linalg.norm(quads - centres[:, None, :], axis=2).max())
    lists = cKDTree(points).query_ball_point(centres, radius * (1.0 + 1e-9))
    counts = np.array([len(entry) for entry in lists], dtype=np.int64)
    hits = np.zeros(len(points), dtype=bool)
    if not counts.sum():
        return hits
    quad_index = np.repeat(np.arange(len(quads)), counts)
    point_index = np.concatenate([np.asarray(entry, dtype=np.int64) for entry in lists if entry])
    cells = quads[quad_index]
    candidates = points[point_index]
    scale = np.linalg.norm(cells[:, 2] - cells[:, 0], axis=1) + np.linalg.norm(cells[:, 3] - cells[:, 1], axis=1)
    inside = np.zeros(len(point_index), dtype=bool)
    for corners in ((0, 1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 3)):
        inside |= _in_triangles(candidates, cells[:, list(corners)], _INSIDE_TOLERANCE * scale)
    if exclude is not None:
        inside &= ~exclude(point_index, quad_index)
    hits[point_index[inside]] = True
    return hits


def _in_triangles(points, triangles, tolerance) -> np.ndarray:
    """bool per row: points (n, 2) strictly inside triangles (n, 3, 2) (either orientation; degenerate: never), the
    edge distance above tolerance (n,)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    sign = np.where(area > 0.0, 1.0, -1.0)
    result = np.abs(area) > tolerance * tolerance
    for p, q in ((a, b), (b, c), (c, a)):
        edge = q - p
        length = np.hypot(edge[:, 0], edge[:, 1])
        cross = (edge[:, 0] * (points[:, 1] - p[:, 1]) - edge[:, 1] * (points[:, 0] - p[:, 0])) * sign
        result &= cross > tolerance * length
    return result


def _segments_cross(p, q, a, b, tolerance) -> np.ndarray:
    """bool per pair: segment p-q properly crosses segment a-b (arrays (n, 2) each; touching ends do not count)."""
    def orient(u, v, w):
        return (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0])
    d1, d2 = orient(a, b, p), orient(a, b, q)
    d3, d4 = orient(p, q, a), orient(p, q, b)
    return (((d1 > tolerance) & (d2 < -tolerance)) | ((d1 < -tolerance) & (d2 > tolerance))) & \
        (((d3 > tolerance) & (d4 < -tolerance)) | ((d3 < -tolerance) & (d4 > tolerance)))


def add_boundary_layers(pslg, requests) -> tuple:
    """(PSLG with the layer nodes as vertices and the sides split at the end columns, LayerSet) of LayerChainRequests
    on pslg (see the module rules); (pslg, None) without requests. ValueError naming the layer on folded, overlapping
    or crossing zones."""
    requests = [request for request in requests if len(request.segments)]
    if not requests:
        return pslg, None
    vertices = np.asarray(pslg.vertices, dtype=np.float64)
    scale = float(np.ptp(vertices, axis=0).max())
    oriented, label_of, owner_of = [], [], []
    for owner, request in enumerate(requests):
        for segment, left in zip(np.asarray(request.segments, dtype=np.int64), np.asarray(request.left, dtype=bool)):
            a, b = (int(value) for value in pslg.segments[segment])
            oriented.append((a, b) if left else (b, a))
            label_of.append(request.label)
            owner_of.append(owner)
    oriented = np.asarray(oriented, dtype=np.int64)
    selected = np.concatenate([np.asarray(request.segments, dtype=np.int64) for request in requests])
    if len(np.unique(selected)) != len(selected):
        raise ValueError('boundary layers: a side is selected twice (two layer entries on one side of an object or '
                         'face)')
    selected_set = set(int(value) for value in selected)
    vertex_segments = _vertex_segments(pslg.segments, len(vertices))
    chains = _chains(oriented, label_of, vertices)
    chain_vertex_set = {vertex for vertex_list, _, _ in chains for vertex in vertex_list}
    splits = _Splits()
    columns_per_chain, quads = [], []
    node_records = []   # (chain, row, column, point or vertex index)
    for chain_index, (vertex_list, segment_rows, closed) in enumerate(chains):
        owners = {owner_of[row] for row in segment_rows}
        if len(owners) != 1:
            heights_set = {tuple(layer_heights(requests[owner].first, requests[owner].growth,
                                               requests[owner].count)) for owner in owners}
            if len(heights_set) != 1:
                xy = vertices[vertex_list[0]]
                raise ValueError(f"boundary layers {', '.join(sorted({requests[owner].label for owner in owners}))} "
                                 f'join at a corner (chain from ({xy[0]:.6g}, {xy[1]:.6g}) m) with different first / '
                                 'growth / layers: give them equal heights')
        request = requests[next(iter(owners))]
        label = request.label
        heights = layer_heights(request.first, request.growth, request.count)
        path = vertices[vertex_list]
        n_columns = len(vertex_list)
        segment_ends = path if not closed else np.vstack([path, path[:1]])
        normals = _left_normal(segment_ends[:-1], segment_ends[1:])   # one per chain segment
        directions = np.empty((n_columns, 2))
        miters = np.ones(n_columns)
        for column in range(n_columns):
            before = column - 1 if (column > 0 or closed) else None
            after = column if (column < len(normals)) else None
            if before is not None and after is not None:
                bisector = normals[before % len(normals)] + normals[after]
                norm = float(np.linalg.norm(bisector))
                cosine = norm / 2.0
                if norm == 0.0 or cosine < math.cos(math.radians(0.5 * MAX_TURN_DEG)):
                    xy = path[column]
                    raise ValueError(f'boundary layer {label}: the side turns too sharply at ({xy[0]:.6g}, '
                                     f'{xy[1]:.6g}) m (corners below {180.0 - MAX_TURN_DEG:g} deg on the layer side '
                                     'cannot hold layers)')
                directions[column] = bisector / norm
                miters[column] = 1.0 / cosine
            else:
                directions[column] = normals[after if after is not None else before]
        column_points = np.empty((n_columns, len(heights), 2))
        for column in range(n_columns):
            end = not closed and column in (0, n_columns - 1)
            vertex = vertex_list[column]
            normal = directions[column]
            follow = None
            if end:   # follow the side leaving the end vertex closest to the normal (a crossing one: _check_zones)
                best = math.cos(math.radians(MAX_END_SKEW_DEG))
                for segment in vertex_segments[vertex]:
                    if segment in selected_set:
                        continue
                    a, b = (int(value) for value in pslg.segments[segment])
                    other = b if a == vertex else a
                    direction = vertices[other] - vertices[vertex]
                    direction = direction / np.linalg.norm(direction)
                    cosine = float(direction @ normal)
                    if cosine > best + 1e-12:
                        best, follow = cosine, (segment, cosine)
            if follow is not None:
                segment, cosine = follow
                column_points[column] = _walk_side(pslg, vertex_segments, vertex, segment, heights / cosine,
                                                   (chain_index, column), splits, label, chain_vertex_set)
            else:
                column_points[column] = vertices[vertex] + (heights * miters[column])[:, None] * normal
        columns_per_chain.append((n_columns, closed))
        rows_all = np.concatenate([path[:, None, :], column_points], axis=1)   # (columns, rows + 1, 2)
        pairs = [(column, column + 1) for column in range(n_columns - 1)] + ([(n_columns - 1, 0)] if closed else [])
        for left_column, right_column in pairs:
            for row in range(len(heights)):
                quad = np.array([rows_all[left_column, row], rows_all[right_column, row],
                                 rows_all[right_column, row + 1], rows_all[left_column, row + 1]])
                twice_area = ((quad[1, 0] - quad[0, 0]) * (quad[2, 1] - quad[0, 1])
                              - (quad[1, 1] - quad[0, 1]) * (quad[2, 0] - quad[0, 0])
                              + (quad[2, 0] - quad[0, 0]) * (quad[3, 1] - quad[0, 1])
                              - (quad[2, 1] - quad[0, 1]) * (quad[3, 0] - quad[0, 0]))
                corner_areas = [((quad[(i + 1) % 4] - quad[i])[0] * (quad[(i - 1) % 4] - quad[i])[1]
                                 - (quad[(i + 1) % 4] - quad[i])[1] * (quad[(i - 1) % 4] - quad[i])[0])
                                for i in range(4)]
                if twice_area <= 0.0 or min(corner_areas) <= 0.0:
                    xy = quad.mean(axis=0)
                    raise ValueError(f'boundary layer {label}: the layer rows fold over near ({xy[0]:.6g}, '
                                     f'{xy[1]:.6g}) m (a concave side tighter than the layer thickness, or a side '
                                     'element shorter than the layers): fewer / thinner layers or a larger element '
                                     'size along the side')
                quads.append(quad)
        for column in range(n_columns):
            node_records.append((chain_index, 0, column, ('vertex', vertex_list[column])))
            for row in range(len(heights)):
                node_records.append((chain_index, row + 1, column, ('point', column_points[column, row],
                                                                    column in (0, n_columns - 1) and not closed)))
    quads = np.asarray(quads, dtype=np.float64).reshape(-1, 4, 2)

    # the split points: new PSLG vertices on the sides the end columns follow
    new_vertices = [vertices]
    count = len(vertices)
    segments = [np.array(pslg.segments, dtype=np.int64, copy=True)]
    segment_curve = [np.asarray(pslg.segment_curve)]
    segment_tags = list(pslg.segment_tags)
    segment_piece = [np.asarray(pslg.segment_piece)]
    split_vertex = {}   # (chain, column, row) of an end column -> its new vertex
    base_segments = segments[0].copy()
    extra_segments, extra_curve, extra_piece = [], [], []
    for segment, entries in splits.by_segment.items():
        entries.sort(key=lambda entry: entry[0])
        owners = [entry[2] for entry in entries]
        if len({owner for owner in owners}) > 1:
            first_owner = owners[0]
            switched = [index for index in range(1, len(owners)) if owners[index] != owners[index - 1]]
            if len(switched) > 1 or owners.count(first_owner) != switched[0]:
                xy = entries[0][1]
                raise ValueError(f'boundary layers from both ends of the side near ({xy[0]:.6g}, {xy[1]:.6g}) m '
                                 'overlap: the side is shorter than the two layer stacks')
        a, b = (int(value) for value in base_segments[segment])
        chain_nodes = [a]
        for t, point, owner in entries:
            new_vertices.append(point[None])
            chain_nodes.append(count)
            split_vertex.setdefault(owner, []).append((t, count))
            count += 1
        chain_nodes.append(b)
        segments[0][segment] = (chain_nodes[0], chain_nodes[1])
        for start, end in zip(chain_nodes[1:-1], chain_nodes[2:]):
            extra_segments.append((start, end))
            extra_curve.append(int(pslg.segment_curve[segment]))
            extra_piece.append(int(pslg.segment_piece[segment]))
            segment_tags.append(pslg.segment_tags[segment])
    all_vertices = np.vstack(new_vertices)
    owner_vertices = {owner: [vertex for _, vertex in entries] for owner, entries in split_vertex.items()}
    for owner, listed in owner_vertices.items():   # by height: the split order is per segment, not per walk
        listed.sort(key=lambda vertex, owner=owner: _distance_from_end(owner, vertex, chains, all_vertices))
    node_chain = [np.full(len(all_vertices), -1, dtype=np.int32)]
    node_row = [np.zeros(len(all_vertices), dtype=np.int32)]
    node_column = [np.zeros(len(all_vertices), dtype=np.int32)]
    free_points = []
    for chain_index, row, column, item in node_records:
        if item[0] == 'vertex':
            node_chain[0][item[1]] = chain_index
            node_row[0][item[1]] = 0
            node_column[0][item[1]] = column
            continue
        owner = (chain_index, column)
        if owner in owner_vertices:
            vertex = owner_vertices[owner][row - 1]
            node_chain[0][vertex] = chain_index
            node_row[0][vertex] = row
            node_column[0][vertex] = column
            continue
        free_points.append((item[1], chain_index, row, column))
    layer_xy = np.array([point for point, _, _, _ in free_points], dtype=np.float64).reshape(-1, 2)
    vertices_out = np.vstack([all_vertices, layer_xy])
    node_chain = np.concatenate([node_chain[0], np.array([entry[1] for entry in free_points], dtype=np.int32)])
    node_row = np.concatenate([node_row[0], np.array([entry[2] for entry in free_points], dtype=np.int32)])
    node_column = np.concatenate([node_column[0], np.array([entry[3] for entry in free_points], dtype=np.int32)])
    segments_out = np.vstack([segments[0], np.array(extra_segments, dtype=np.int64).reshape(-1, 2)]).astype(np.int32)
    exempt = np.zeros(len(segments_out), dtype=bool)
    exempt[selected] = True
    new_pslg = replace(pslg, vertices=vertices_out, segments=segments_out,
                       segment_curve=np.concatenate([segment_curve[0],
                                                     np.array(extra_curve, dtype=np.int32)]).astype(np.int32),
                       segment_tags=tuple(segment_tags),
                       segment_piece=np.concatenate([segment_piece[0],
                                                     np.array(extra_piece, dtype=np.int32)]).astype(np.int32))
    layers = LayerSet(node_chain=node_chain, node_row=node_row, node_column=node_column,
                      chain_columns=np.array([columns for columns, _ in columns_per_chain], dtype=np.int64),
                      chain_closed=np.array([closed for _, closed in columns_per_chain], dtype=bool),
                      exempt=exempt, quads=quads,
                      labels=tuple(requests[owner_of[segment_rows[0]]].label for _, segment_rows, _ in chains))
    _check_zones(new_pslg, layers, scale)
    return new_pslg, layers


def _distance_from_end(owner, vertex, chains, vertices) -> float:
    """Distance of a split vertex from the chain end vertex that owns it (orders an end column by height)."""
    chain_index, column = owner
    vertex_list = chains[chain_index][0]
    return float(np.linalg.norm(vertices[vertex] - vertices[vertex_list[column]]))


def _check_zones(pslg, layers, scale):
    """ValueError when a node lies inside a layer cell it is no corner of (overlapping zones, a vertex of other
    geometry inside a zone) or a segment that is not a layered side crosses a cell edge."""
    vertices = np.asarray(pslg.vertices, dtype=np.float64)
    quads = layers.quads
    from scipy.spatial import cKDTree
    corners = cKDTree(vertices).query(quads.reshape(-1, 2))[1].reshape(-1, 4)

    def exclude(point_index, quad_index):
        return (corners[quad_index] == point_index[:, None]).any(axis=1)

    inside = _points_in_quads(vertices, quads, exclude)
    if inside.any():
        xy = vertices[np.flatnonzero(inside)[0]]
        chain = layers.node_chain[np.flatnonzero(inside)[0]]
        owner = f' (a node of the layers {layers.labels[chain]})' if chain >= 0 else ' (a vertex of other geometry)'
        raise ValueError(f'boundary layers overlap or cover geometry at ({xy[0]:.6g}, {xy[1]:.6g}) m{owner}: '
                         'thinner layers, or keep layer zones apart from each other and from other objects')
    free = np.flatnonzero(~layers.exempt)
    if not len(free) or not len(quads):
        return
    starts = vertices[pslg.segments[free, 0]]
    ends = vertices[pslg.segments[free, 1]]
    middles = 0.5 * (starts + ends)
    halves = 0.5 * np.linalg.norm(ends - starts, axis=1)
    centres = quads.mean(axis=1)
    quad_radius = float(np.linalg.norm(quads - centres[:, None, :], axis=2).max())
    quad_tree = cKDTree(centres)
    tolerance = 1e-12 * scale * scale
    for index in range(len(free)):
        candidates = quad_tree.query_ball_point(middles[index], halves[index] + quad_radius)
        if not candidates:
            continue
        cells = quads[np.asarray(candidates, dtype=np.int64)]
        p = np.repeat(starts[index][None], 4 * len(cells), axis=0)
        q = np.repeat(ends[index][None], 4 * len(cells), axis=0)
        a = cells.reshape(-1, 2)
        b = np.roll(cells, -1, axis=1).reshape(-1, 2)
        if _segments_cross(p, q, a, b, tolerance).any():
            xy = middles[index]
            raise ValueError(f'a side of the geometry crosses boundary layers near ({xy[0]:.6g}, {xy[1]:.6g}) m: '
                             'keep other objects outside the layer thickness, or end the layers before them')
