"""Surface-to-surface radiation between diffuse grey surfaces (heat feature surface_to_surface_radiation): patches
(2D segments, 3D polygons) carrying the normal into the radiating medium, view factors (2D: Hottel's crossed strings,
3D: the contour integral from Gauss points of the emitting patch) with obstruction by vectorised ray tests against the
patches themselves, and the radiosity method reduced to a net loss per patch that is linear in sigma T^4:
q = K sigma T^4 - b (open enclosures see the ambient at T_amb through 1 - sum_j F_ij). The heat solvers linearise q
(nonlinear.ExchangeTerm): the slope K_ii 4 sigma T_i^3 of a patch's own temperature is in the operator, that of the
others in the Krylov part of the Newton step. Host numpy throughout: the dense matrices are n_patches^2."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import STEFAN_BOLTZMANN
from .nonlinear import radiated_point

MAX_PATCHES = 4000          # dense view factor / radiosity matrices: two 4000^2 float64 (256 MB) at the reduction
# sizes of the vectorised blocks: they bound the temporary arrays of a build, whatever the number of patches
_BLOCK_PAIRS = {2: 2 ** 16, 3: 2 ** 14}   # patch pairs per view-factor block, by the dimensions (at least one row)
_RAY_CHUNK = 2048           # rays per obstruction test, fewer where they meet many leaf boxes:
_LEAF_TESTS = 2 ** 18       # ray x leaf box tests at a time
_LEAF_HITS = 4096           # ... and of those that hit, per test of the _LEAF_SIZE blockers in each
_LEAF_SIZE = 16             # blockers per leaf box (a one-level bounding-volume grouping along a Morton order)
_SUBDIVISIONS = 4           # 2D: sub-segments per patch of a partly obstructed pair (16 sub-pairs)
_RELATIVE_EPS = 1e-9        # ray parameters and facing tests, relative to the enclosure size
_SINKHORN_ITERATIONS = 1000
_SINKHORN_TOLERANCE = 1e-12
_GAUSS = 0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)


@dataclass(frozen=True, eq=False)
class Patches:
    """Radiating patches (host float64): vertices 2D (n, 2, 2) segment ends, 3D (n, 4, 3) polygon corners in order
    around the polygon (a triangle repeats its last corner); normals (n, d) unit, into the radiating medium; areas
    (n,) [m per m of depth in 2D, m^2 in 3D]; emissivity (n,) in [0, 1]; ambient (n,) T_amb [K] seen through the
    ambient view factor."""
    vertices: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    emissivity: np.ndarray
    ambient: np.ndarray

    @property
    def count(self) -> int:
        return int(self.areas.size)

    @property
    def dimensions(self) -> int:
        return int(self.vertices.shape[-1])

    def centroids(self) -> np.ndarray:
        if self.dimensions == 2:
            return self.vertices.mean(axis=1)
        points, weights = _quadrature_3d(self.vertices)
        return np.einsum('nq,nqd->nd', weights, points)


# ---- patches of a tensor window / a mesh ----
def tensor_patches(unions, side, edges, emissivity, ambient) -> tuple:
    """(Patches, owner flat window cells int64) of the faces between owner and medium cells of a tensor window:
    unions = per feature a host bool window mask of its object union (2D or 3D), side 'outside' (medium = cells outside
    every union, owner = the feature's union cells) or 'inside' (medium = the feature's union, owner = cells outside
    every union); edges = per axis the window cell edges [m]; emissivity / ambient per feature. Window-edge faces are
    no patches (radiation leaving the window goes to the ambient). ValueError when two features claim one face."""
    union_all = np.zeros(unions[0].shape, dtype=bool)
    for union in unions:
        union_all |= union
    shape = union_all.shape
    dimensions = len(shape)
    vertices, normals, areas, owners, eps_values, ambients, keys = [], [], [], [], [], [], []
    for union, eps, t_amb in zip(unions, emissivity, ambient):
        owner_mask = union if side == 'outside' else ~union_all
        medium_mask = ~union_all if side == 'outside' else union
        for axis in range(dimensions):
            lower = tuple(slice(0, -1) if other == axis else slice(None) for other in range(dimensions))
            upper = tuple(slice(1, None) if other == axis else slice(None) for other in range(dimensions))
            for sign, owned, facing in ((1.0, owner_mask[lower], medium_mask[upper]),
                                        (-1.0, owner_mask[upper], medium_mask[lower])):
                index = np.nonzero(owned & facing)   # lower-cell indices of the faces
                if not index[0].size:
                    continue
                owner_index = list(index)
                if sign < 0.0:
                    owner_index[axis] = owner_index[axis] + 1
                owner = np.ravel_multi_index(tuple(owner_index), shape)
                face_vertices, area = _tensor_faces(index, axis, edges)
                normal = np.zeros((owner.size, dimensions))
                normal[:, axis] = sign
                vertices.append(face_vertices)
                normals.append(normal)
                areas.append(area)
                owners.append(owner)
                eps_values.append(np.full(owner.size, float(eps)))
                ambients.append(np.full(owner.size, float(t_amb)))
                keys.append(owner * (2 * dimensions) + 2 * axis + (sign > 0.0))
    if not vertices:
        raise ValueError('surface_to_surface_radiation: the selected objects have no face toward the radiating medium '
                         f'(side {side!r}) inside the window')
    key = np.concatenate(keys)
    if np.unique(key).size != key.size:
        raise ValueError('surface_to_surface_radiation: two features claim the same radiating faces (overlapping '
                         'object selections): make them disjoint')
    patches = Patches(np.concatenate(vertices), np.concatenate(normals), np.concatenate(areas),
                      np.concatenate(eps_values), np.concatenate(ambients))
    return patches, np.concatenate(owners).astype(np.int64)


def _tensor_faces(index, axis, edges) -> tuple:
    """(vertices, areas) of the faces at the upper edge of the lower cells `index` normal to `axis`."""
    dimensions = len(edges)
    position = edges[axis][index[axis] + 1]
    others = [other for other in range(dimensions) if other != axis]
    if dimensions == 2:
        other = others[0]
        low, high = edges[other][index[other]], edges[other][index[other] + 1]
        start = np.zeros((position.size, 2))
        end = np.zeros((position.size, 2))
        start[:, axis] = end[:, axis] = position
        start[:, other], end[:, other] = low, high
        return np.stack((start, end), axis=1), high - low
    first, second = others
    low_1, high_1 = edges[first][index[first]], edges[first][index[first] + 1]
    low_2, high_2 = edges[second][index[second]], edges[second][index[second] + 1]
    corners = np.zeros((position.size, 4, 3))
    corners[:, :, axis] = position[:, None]
    corners[:, :, first] = np.stack((low_1, high_1, high_1, low_1), axis=1)
    corners[:, :, second] = np.stack((low_2, low_2, high_2, high_2), axis=1)
    return corners, (high_1 - low_1) * (high_2 - low_2)


def mesh_patches(mesh, unions, conducting, side, emissivity, ambient) -> tuple:
    """(Patches, mesh entities int64: edges on triangles, faces on tetrahedra) of the entities between owner and medium
    elements (as tensor_patches; unions / conducting: host bool per element). The outer mesh boundary carries no
    patches. ValueError for a non-conducting owner, a conducting medium element (the entity condition would act on
    both sides) or two features on one entity."""
    tetrahedra = hasattr(mesh, 'tets')
    points = mesh.points
    entities_nodes = mesh.faces if tetrahedra else mesh.edges
    sides = mesh.face_elements if tetrahedra else mesh.edge_elements
    elements = mesh.tets if tetrahedra else mesh.triangles
    centroids = points[elements].mean(axis=1)
    union_all = np.zeros(len(elements), dtype=bool)
    for union in unions:
        union_all |= union
    inside = sides[:, 1] >= 0
    second = np.maximum(sides[:, 1], 0)
    selected, owner_of = [], []
    eps_values, ambients = [], []
    for union, eps, t_amb in zip(unions, emissivity, ambient):
        owner_mask = union if side == 'outside' else ~union_all
        medium_mask = ~union_all if side == 'outside' else union
        first_owns = owner_mask[sides[:, 0]] & inside & medium_mask[second]
        second_owns = inside & owner_mask[second] & medium_mask[sides[:, 0]]
        entity = np.flatnonzero(first_owns | second_owns)
        if not entity.size:
            continue
        owner = np.where(first_owns[entity], sides[entity, 0], sides[entity, 1])
        medium = np.where(first_owns[entity], sides[entity, 1], sides[entity, 0])
        if not np.all(conducting[owner]):
            raise ValueError('surface_to_surface_radiation: a radiating surface borders a non-conducting element on '
                             'its solid side: set k > 0 there')
        if np.any(conducting[medium]):
            raise ValueError('surface_to_surface_radiation on a triangle / tetrahedron mesh needs a non-conducting '
                             '(k = 0) radiating medium: the entity condition acts on every conducting side')
        selected.append(entity)
        owner_of.append(owner)
        eps_values.append(np.full(entity.size, float(eps)))
        ambients.append(np.full(entity.size, float(t_amb)))
    if not selected:
        raise ValueError('surface_to_surface_radiation: the selected objects have no mesh entity toward the radiating '
                         f'medium (side {side!r}) inside the window')
    entities = np.concatenate(selected).astype(np.int64)
    if np.unique(entities).size != entities.size:
        raise ValueError('surface_to_surface_radiation: two features claim the same radiating entities (overlapping '
                         'object selections): make them disjoint')
    owners = np.concatenate(owner_of)
    nodes = points[entities_nodes[entities]]
    if tetrahedra:
        normal = np.cross(nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0])
        areas = 0.5 * np.linalg.norm(normal, axis=1)
        vertices = np.concatenate((nodes, nodes[:, 2:3]), axis=1)
    else:
        tangent = nodes[:, 1] - nodes[:, 0]
        normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=1)
        areas = np.linalg.norm(tangent, axis=1)
        vertices = nodes
    normal = normal / np.linalg.norm(normal, axis=1)[:, None]
    outward = np.einsum('nd,nd->n', nodes.mean(axis=1) - centroids[owners], normal)
    normal = np.where(outward[:, None] < 0.0, -normal, normal)
    patches = Patches(np.ascontiguousarray(vertices, dtype=np.float64), normal, areas, np.concatenate(eps_values),
                      np.concatenate(ambients))
    return patches, entities


# ---- obstruction ----
def _morton(points) -> np.ndarray:
    """Morton (Z-order) keys of points on a 2^10 lattice of their bounding box."""
    low, high = points.min(axis=0), points.max(axis=0)
    cells = np.clip(((points - low) / np.maximum(high - low, 1e-300) * 1023.0).astype(np.int64), 0, 1023)
    key = np.zeros(len(points), dtype=np.int64)
    dimensions = points.shape[1]
    for bit in range(10):
        for axis in range(dimensions):
            key |= ((cells[:, axis] >> bit) & 1) << (bit * dimensions + axis)
    return key


class Blockers:
    """Opaque primitives (2D segments (n, 2, 2), 3D triangles (n, 3, 3)) in leaf boxes of _LEAF_SIZE along a Morton
    order; blocked(origins, ends) tests segments strictly between their ends (touching a primitive's edge or a ray
    end does not block)."""

    def __init__(self, primitives, scale):
        order = np.argsort(_morton(primitives.mean(axis=1)), kind='stable')
        self.primitives = np.ascontiguousarray(primitives[order])
        count = len(order)
        self.starts = np.arange(0, count, _LEAF_SIZE)
        self.sizes = np.diff(np.append(self.starts, count))
        self.leaf_low = np.minimum.reduceat(self.primitives.min(axis=1), self.starts, axis=0)
        self.leaf_high = np.maximum.reduceat(self.primitives.max(axis=1), self.starts, axis=0)
        self.eps = _RELATIVE_EPS
        self.tiny = (_RELATIVE_EPS * scale) ** 2
        self.rays_tested = 0

    def blocked(self, origins, ends) -> np.ndarray:
        result = np.zeros(len(origins), dtype=bool)
        self.rays_tested += len(origins)
        chunk = max(min(_RAY_CHUNK, _LEAF_TESTS // len(self.starts)), 1)
        for start in range(0, len(origins), chunk):
            stop = min(start + chunk, len(origins))
            result[start:stop] = self._blocked_chunk(origins[start:stop], ends[start:stop])
        return result

    def _blocked_chunk(self, origins, ends) -> np.ndarray:
        direction = ends - origins
        safe = np.where(np.abs(direction) > 1e-300, direction, 1e-300)
        inverse = 1.0 / safe
        first = (self.leaf_low[None] - origins[:, None]) * inverse[:, None]
        second = (self.leaf_high[None] - origins[:, None]) * inverse[:, None]
        entry = np.minimum(first, second).max(axis=2)
        leave = np.maximum(first, second).min(axis=2)
        ray, leaf = np.nonzero((leave >= np.maximum(entry, 0.0)) & (entry <= 1.0))
        del first, second, entry, leave
        result = np.zeros(len(origins), dtype=bool)
        for low in range(0, ray.size, _LEAF_HITS):
            part = slice(low, low + _LEAF_HITS)
            self._test_leaves(origins, direction, ray[part], leaf[part], result)
        return result

    def _test_leaves(self, origins, direction, ray, leaf, result) -> None:
        """Set `result` of the rays that a blocker of their leaf box stops (ray i against leaf i)."""
        sizes = self.sizes[leaf]
        ray = np.repeat(ray, sizes)
        offsets = np.arange(ray.size) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        primitive = np.repeat(self.starts[leaf], sizes) + offsets
        if self.primitives.shape[-1] == 2:
            hit = self._segment_hits(origins[ray], direction[ray], self.primitives[primitive])
        else:
            hit = self._triangle_hits(origins[ray], direction[ray], self.primitives[primitive])
        result[ray[hit]] = True

    def _segment_hits(self, origin, direction, segments) -> np.ndarray:
        start = segments[:, 0]
        span = segments[:, 1] - start
        offset = start - origin
        denominator = direction[:, 0] * span[:, 1] - direction[:, 1] * span[:, 0]
        valid = np.abs(denominator) > self.tiny
        denominator = np.where(valid, denominator, 1.0)
        along = (offset[:, 0] * span[:, 1] - offset[:, 1] * span[:, 0]) / denominator
        across = (offset[:, 0] * direction[:, 1] - offset[:, 1] * direction[:, 0]) / denominator
        eps = self.eps
        return valid & (along > eps) & (along < 1.0 - eps) & (across > eps) & (across < 1.0 - eps)

    def _triangle_hits(self, origin, direction, triangles) -> np.ndarray:
        corner = triangles[:, 0]
        edge_1 = triangles[:, 1] - corner
        edge_2 = triangles[:, 2] - corner
        p = np.cross(direction, edge_2)
        determinant = np.einsum('nd,nd->n', edge_1, p)
        valid = np.abs(determinant) > self.tiny * np.linalg.norm(direction, axis=1)
        inverse = 1.0 / np.where(valid, determinant, 1.0)
        offset = origin - corner
        u = np.einsum('nd,nd->n', offset, p) * inverse
        q = np.cross(offset, edge_1)
        v = np.einsum('nd,nd->n', direction, q) * inverse
        t = np.einsum('nd,nd->n', edge_2, q) * inverse
        eps = self.eps
        return valid & (u > eps) & (v > eps) & (u + v < 1.0 - eps) & (t > eps) & (t < 1.0 - eps)


def _blockers(patches, scale) -> Blockers:
    """Every patch as an opaque primitive (3D: two triangles per quadrilateral, one per triangle)."""
    if patches.dimensions == 2:
        return Blockers(patches.vertices, scale)
    corners = patches.vertices
    quad = np.linalg.norm(corners[:, 3] - corners[:, 2], axis=1) > _RELATIVE_EPS * scale
    triangles = [corners[:, [0, 1, 2]], corners[quad][:, [0, 2, 3]]]
    return Blockers(np.concatenate(triangles), scale)


# ---- view factors ----
def _clip_front(start, end, start_distance, end_distance):
    """The part of segments start -> end on the non-negative side (signed distances of the ends)."""
    start_cut = start_distance < 0.0
    end_cut = end_distance < 0.0
    fraction = np.where(start_cut, start_distance / np.where(start_cut, start_distance - end_distance, 1.0), 0.0)
    new_start = start + (end - start) * fraction[:, None]
    fraction = np.where(end_cut, end_distance / np.where(end_cut, end_distance - start_distance, 1.0), 0.0)
    new_end = end + (start - end) * fraction[:, None]
    return new_start, new_end


def _crossed_strings(start_i, end_i, start_j, end_j) -> np.ndarray:
    """Hottel: A_i F_ij = |(crossed) - (uncrossed)| / 2 of two unobstructed segments (per unit depth)."""
    length = np.linalg.norm
    crossed = length(start_i - end_j, axis=1) + length(end_i - start_j, axis=1)
    uncrossed = length(start_i - start_j, axis=1) + length(end_i - end_j, axis=1)
    return 0.5 * np.abs(crossed - uncrossed)


def _view_factors_2d(patches, blockers, scale) -> np.ndarray:
    """Symmetric (n, n) A_i F_ij: crossed strings of the mutually facing parts; with blockers, pairs whose four strings
    and centre ray are not all clear split into _SUBDIVISIONS^2 sub-pairs, each counted when its centre ray is clear."""
    start, end = patches.vertices[:, 0], patches.vertices[:, 1]
    normals = patches.normals
    count = patches.count
    eps = _RELATIVE_EPS * scale
    exchange = np.zeros((count, count))
    block = max(_BLOCK_PAIRS[2] // count, 1)
    for row in range(0, count, block):
        rows = np.arange(row, min(row + block, count))
        i, j = np.nonzero(np.arange(count)[None, :] > rows[:, None])
        i = rows[i]
        to_j = (np.einsum('nd,nd->n', start[j] - start[i], normals[i]),
                np.einsum('nd,nd->n', end[j] - start[i], normals[i]))
        to_i = (np.einsum('nd,nd->n', start[i] - start[j], normals[j]),
                np.einsum('nd,nd->n', end[i] - start[j], normals[j]))
        facing = (np.maximum(*to_j) > eps) & (np.maximum(*to_i) > eps)
        i, j = i[facing], j[facing]
        if not i.size:
            continue
        start_j, end_j = _clip_front(start[j], end[j], to_j[0][facing], to_j[1][facing])
        start_i, end_i = _clip_front(start[i], end[i], to_i[0][facing], to_i[1][facing])
        value = _crossed_strings(start_i, end_i, start_j, end_j)
        if blockers is not None:
            middle_i, middle_j = 0.5 * (start_i + end_i), 0.5 * (start_j + end_j)
            origins = np.concatenate((start_i, end_i, start_i, end_i, middle_i))
            targets = np.concatenate((end_j, start_j, start_j, end_j, middle_j))
            blocked = blockers.blocked(origins, targets).reshape(5, -1).any(axis=0)
            if np.any(blocked):
                value[blocked] = _subdivided_2d(start_i[blocked], end_i[blocked], start_j[blocked], end_j[blocked],
                                                blockers)
        exchange[i, j] = value
    exchange += exchange.T   # numpy copies the overlapping operand
    return exchange


def _subdivided_2d(start_i, end_i, start_j, end_j, blockers) -> np.ndarray:
    """Sum of crossed strings over the _SUBDIVISIONS^2 sub-segment pairs whose centre ray is clear."""
    fractions = np.arange(_SUBDIVISIONS + 1) / _SUBDIVISIONS
    pieces_i = start_i[None] + (end_i - start_i)[None] * fractions[:, None, None]   # (S + 1, m, 2)
    pieces_j = start_j[None] + (end_j - start_j)[None] * fractions[:, None, None]
    total = np.zeros(len(start_i))
    for k in range(_SUBDIVISIONS):
        for m in range(_SUBDIVISIONS):
            a_i, b_i, a_j, b_j = pieces_i[k], pieces_i[k + 1], pieces_j[m], pieces_j[m + 1]
            clear = ~blockers.blocked(0.5 * (a_i + b_i), 0.5 * (a_j + b_j))
            total += np.where(clear, _crossed_strings(a_i, b_i, a_j, b_j), 0.0)
    return total


def _quadrature_3d(corners) -> tuple:
    """(points (n, 4, 3), weights (n, 4)): 2 x 2 Gauss points of quadrilaterals (bilinear map), the three interior
    points of a triangle (its 4th weight 0)."""
    xi = np.array([_GAUSS[0], _GAUSS[1], _GAUSS[1], _GAUSS[0]])
    eta = np.array([_GAUSS[0], _GAUSS[0], _GAUSS[1], _GAUSS[1]])
    shape = np.stack(((1 - xi) * (1 - eta), xi * (1 - eta), xi * eta, (1 - xi) * eta), axis=1)   # (q, corner)
    quad_points = np.einsum('qc,ncd->nqd', shape, corners)
    barycentric = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3], [1 / 3, 1 / 3, 1 / 3]])
    triangle_points = np.einsum('qc,ncd->nqd', barycentric, corners[:, :3])
    span = np.linalg.norm(corners[:, 0] - corners[:, 2], axis=1)
    triangle = np.linalg.norm(corners[:, 3] - corners[:, 2], axis=1) <= _RELATIVE_EPS * np.maximum(span, 1e-300)
    points = np.where(triangle[:, None, None], triangle_points, quad_points)
    weights = np.where(triangle[:, None], np.array([1 / 3, 1 / 3, 1 / 3, 0.0])[None], 0.25)
    return points, weights


def _point_to_polygon(points, normals, corners) -> np.ndarray:
    """F from differential areas at points (m, q, 3) with normals (m, 3) to polygons (m, 4, 3) wholly in front:
    |sum_k gamma_k n . (R_k x R_k+1) / |R_k x R_k+1|| / (2 pi) (degenerate edges add nothing)."""
    rays = corners[:, None, :, :] - points[:, :, None, :]           # (m, q, 4, 3)
    following = np.roll(rays, -1, axis=2)
    normal_part = np.cross(rays, following)
    size = np.linalg.norm(normal_part, axis=3)
    angle = np.arctan2(size, np.einsum('mqkd,mqkd->mqk', rays, following))
    projected = np.einsum('mqkd,md->mqk', normal_part, normals)
    term = np.where(size > 0.0, projected / np.where(size > 0.0, size, 1.0) * angle, 0.0)
    return np.abs(term.sum(axis=2)) / (2.0 * math.pi)


def _view_factors_3d(patches, blockers, scale) -> np.ndarray:
    """Symmetric (n, n) A_i F_ij: the contour integral from the Gauss points of i to polygon j when each lies wholly
    in front of the other's plane, else the centroid point kernel A_i A_j cos cos / (pi r^2); with blockers, times the
    Gauss-weighted fraction of clear rays from i's Gauss points to j's centroid."""
    corners, normals, areas = patches.vertices, patches.normals, patches.areas
    points, weights = _quadrature_3d(corners)
    centroids = np.einsum('nq,nqd->nd', weights, points)
    count = patches.count
    eps = _RELATIVE_EPS * scale
    exchange = np.zeros((count, count))
    block = max(_BLOCK_PAIRS[3] // count, 1)
    for row in range(0, count, block):
        rows = np.arange(row, min(row + block, count))
        i, j = np.nonzero(np.arange(count)[None, :] > rows[:, None])
        i = rows[i]
        separation = centroids[j] - centroids[i]
        facing = ((np.einsum('nd,nd->n', separation, normals[i]) > eps)
                  & (np.einsum('nd,nd->n', separation, normals[j]) < -eps))
        i, j, separation = i[facing], j[facing], separation[facing]
        if not i.size:
            continue
        behind_j = np.einsum('nkd,nd->nk', corners[j] - centroids[i][:, None], normals[i]).min(axis=1) < -eps
        behind_i = np.einsum('nkd,nd->nk', corners[i] - centroids[j][:, None], normals[j]).min(axis=1) < -eps
        straddling = behind_i | behind_j
        value = np.zeros(i.size)
        exact = ~straddling
        if np.any(exact):
            e_i, e_j = i[exact], j[exact]
            factors = _point_to_polygon(points[e_i], normals[e_i], corners[e_j])
            value[exact] = areas[e_i] * np.einsum('mq,mq->m', weights[e_i], factors)
        if np.any(straddling):
            s_i, s_j, r = i[straddling], j[straddling], separation[straddling]
            distance2 = np.einsum('nd,nd->n', r, r)
            distance = np.sqrt(distance2)
            cos_i = np.maximum(np.einsum('nd,nd->n', r, normals[s_i]) / distance, 0.0)
            cos_j = np.maximum(-np.einsum('nd,nd->n', r, normals[s_j]) / distance, 0.0)
            value[straddling] = areas[s_i] * areas[s_j] * cos_i * cos_j / (math.pi * distance2)
        if blockers is not None:
            origins = points[i].reshape(-1, 3)
            targets = np.repeat(centroids[j], 4, axis=0)
            clear = ~blockers.blocked(origins, targets).reshape(-1, 4)
            value *= np.einsum('mq,mq->m', weights[i], clear)
        exchange[i, j] = value
    exchange += exchange.T   # numpy copies the overlapping operand
    return exchange


# ---- the enclosure ----
class Enclosure:
    """View factors and the radiosity reduction of a patch set: net loss per area q = K sigma T^4 - b [W/m^2]
    (K = diag(eps) (I - R diag(eps)), R = F (I - diag(1 - eps) F)^-1, b = eps (R ((1 - eps) a) + a), a = f_amb sigma
    T_amb^4). closed: rows scaled to sum 1 (symmetric Sinkhorn, f_amb = 0); open: rows capped at 1, f_amb = 1 - sum F.
    shadowing False: every mutually facing pair sees all of each other (convex or empty enclosures, faster)."""

    def __init__(self, patches, closed, shadowing, label):
        count = patches.count
        if count > MAX_PATCHES:
            raise ValueError(f'{label}: {count} radiating patches exceed {MAX_PATCHES} (dense view factors and '
                             'radiosity): coarsen the mesh near the radiating surfaces or select fewer of them')
        if not np.all((patches.emissivity >= 0.0) & (patches.emissivity <= 1.0)):
            raise ValueError(f'{label}: emissivity must lie in [0, 1]')
        _check_memory(patches, shadowing, label)
        self.patches = patches
        vertices = patches.vertices.reshape(-1, patches.dimensions)
        scale = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
        blockers = _blockers(patches, scale) if shadowing else None
        builder = _view_factors_2d if patches.dimensions == 2 else _view_factors_3d
        exchange = builder(patches, blockers, scale)   # A_i F_ij, symmetric
        self.rays_tested = 0 if blockers is None else blockers.rays_tested
        areas = patches.areas
        if closed:
            exchange = _sinkhorn(exchange, areas, label)
            ambient_fraction = np.zeros(count)
        else:
            excess = np.maximum(exchange.sum(axis=1) / areas, 1.0)
            exchange /= np.maximum(excess[:, None], excess[None, :])
            ambient_fraction = np.clip(1.0 - exchange.sum(axis=1) / areas, 0.0, 1.0)
        self.ambient_fraction = ambient_fraction
        exchange /= areas[:, None]   # F_ij in place
        view = exchange
        emissivity = patches.emissivity
        reflectivity = 1.0 - emissivity
        if np.any(reflectivity > 0.0):
            from scipy.linalg.lapack import dgesv
            system = -reflectivity[:, None] * view
            system[np.diag_indices(count)] += 1.0
            # R = F (I - diag(rho) F)^-1, in the memory of the two matrices (the transposes are in LAPACK's order)
            _, _, response, info = dgesv(system.T, view.T, overwrite_a=True, overwrite_b=True)
            if info:
                raise ValueError(f'{label}: the radiosity of the enclosure is undetermined: give a surface an '
                                 "emissivity > 0 or use enclosure 'open'")
            response = response.T
            del system, view, exchange
        else:
            response = view
        ambient_irradiation = ambient_fraction * STEFAN_BOLTZMANN * patches.ambient ** 4
        reflected = response @ (reflectivity * ambient_irradiation) + ambient_irradiation
        self.offset = emissivity * reflected
        response *= -emissivity[None, :]
        response[np.diag_indices(count)] += 1.0
        response *= emissivity[:, None]
        self.operator = response   # K
        self.self_coefficient = np.diag(response).copy()

    # --- the law of nonlinear.ExchangeTerm ---
    @property
    def reference(self) -> float:
        return float(np.max(self.patches.ambient))

    advance = staticmethod(radiated_point)

    def linearise(self, temperature) -> tuple:
        """(slope dq_i / dT_i [W/(m^2 K)], q_i [W/m^2]) per patch at patch temperatures T [K]: the slope of the patch's
        own T only, K_ii 4 sigma T_i^3; that of the others is `exchange`."""
        loss = self.operator @ (STEFAN_BOLTZMANN * temperature ** 4) - self.offset
        return 4.0 * np.maximum(self.self_coefficient, 0.0) * STEFAN_BOLTZMANN * temperature ** 3, loss

    def exchange(self, temperature, change) -> np.ndarray:
        """Heat [W/m^2] each patch gains when the others are `change` [K] warmer than `temperature`, linearised."""
        emitted = 4.0 * STEFAN_BOLTZMANN * temperature ** 3 * change
        return np.maximum(self.self_coefficient, 0.0) * emitted - self.operator @ emitted


# ---- memory and time of a build ----
# temporary host bytes per patch pair of a block at its largest moment. 2D: i, j, the signed distances of the ends of
# every pair (48), clipped ends, middles, value (104), the 5 strings of a pair from end to end (160 + 5) and, for a
# partly obstructed pair, its ends again and 5 points on either side (224), one sub-pair (88). 3D, the contour integral:
# i, j, separation, flags (43), Gauss points, normal and corners (216), rays, the next ones and their cross products
# (3 x 384 + 128 inside np.cross), size, angle, projection and a term (4 x 128)
_PAIR_BYTES = {2: 629, 3: 2051}
_RAYED_PAIR_BYTES = {2: 629, 3: 251}   # the same while the rays are tested (3D: value, 4 rays from end to end)
_LEAF_TEST_MEMORY = {2: 56, 3: 80}     # per ray and leaf box: two entry / exit arrays and a third of d float64, entry
# per ray and blocker: indices (24), ray and blocker (2D 64, 3D 120), the arrays of _segment_hits / _triangle_hits
_BLOCKER_TEST_MEMORY = {2: 180, 3: 330}


def enclosure_memory(n_patches, dimensions, shadowing, primitives_per_patch=1) -> tuple:
    """(host bytes an Enclosure of n_patches keeps, the most it holds while it is built): one dense float64 matrix;
    two at the symmetrisation and in the radiosity solve, or one and the block temporaries of the view factors."""
    count = int(n_patches)
    matrix = 8 * count * count
    pairs = min(max(_BLOCK_PAIRS[dimensions], count), count * count // 2)
    temporaries = pairs * _PAIR_BYTES[dimensions]
    if shadowing:
        leaves = max(math.ceil(primitives_per_patch * count / _LEAF_SIZE), 1)
        rays = min(max(min(_RAY_CHUNK, _LEAF_TESTS // leaves), 1), pairs * _RAYS_PER_PAIR[dimensions])
        tests = rays * leaves
        temporaries = max(temporaries, pairs * _RAYED_PAIR_BYTES[dimensions] + max(
            tests * _LEAF_TEST_MEMORY[dimensions],
            min(tests, _LEAF_HITS) * _LEAF_SIZE * _BLOCKER_TEST_MEMORY[dimensions] + 16 * tests))
    return matrix, matrix + max(matrix, temporaries)


def _check_memory(patches, shadowing, label) -> None:
    """MemoryRefusedError, before the first matrix, when the build of the enclosure does not fit the free host
    memory."""
    from ...core.host_memory import available_bytes
    from ...core.memory_shortage import MemoryRefusedError, host_shortage
    _, needed = enclosure_memory(patches.count, patches.dimensions, shadowing, patches.dimensions - 1)
    room = available_bytes()
    if room is not None and needed > room:
        raise MemoryRefusedError(f'{label}: the view factors of {patches.count:,} radiating patches need '
                                 f'~{needed / 1e9:.3g} GB of host memory, {room / 1e9:.3g} GB are available: coarsen '
                                 'the mesh near the radiating surfaces or select fewer of them',
                                 host_shortage(needed, room))


# host bytes of one Enclosure build, counted from _view_factors_2d / _3d and Blockers (reads + writes, float64), by the
# dimensions: the facing test of every pair; the exact exchange of a facing pair (2D the clipped crossed strings, 3D
# the contour integral at 4 Gauss points x 4 edges); a ray's slab test per leaf box and its test per primitive
_PAIR_TEST_BYTES = {2: 740.0, 3: 440.0}
_FACING_PAIR_BYTES = {2: 1500.0, 3: 6000.0}
_LEAF_TEST_BYTES = {2: 296.0, 3: 424.0}
_PRIMITIVE_TEST_BYTES = {2: 620.0, 3: 1200.0}
_RAYS_PER_PAIR = {2: 5, 3: 4}
_LEAVES_HIT_GUESS = 4.0     # leaf boxes a ray enters: those of its two ends and the ones it crosses
# facing share of all pairs: inside a box the five other faces; outside, pairs of different objects (half) whose ends
# each face the other about one time in three
_FACING_SHARE_GUESS = {'inside': 5.0 / 6.0, 'outside': 1.0 / 18.0}


def enclosure_build_ops(n_patches, dimensions, side, shadowing, primitives_per_patch=1) -> tuple:
    """Time ops of one Enclosure build on n_patches: pair tests, facing pairs, their rays (shadowing; the sub-pairs of
    partly obstructed 2D pairs are not counted) and the dense radiosity solve with n right-hand sides."""
    from ...core.time_estimate import DenseFlops, HostStream   # lazy: only the estimates price this
    pairs = 0.5 * float(n_patches) ** 2
    facing_pairs = _FACING_SHARE_GUESS[side] * pairs
    stream = pairs * _PAIR_TEST_BYTES[dimensions] + facing_pairs * _FACING_PAIR_BYTES[dimensions]
    if shadowing:
        leaves = math.ceil(primitives_per_patch * n_patches / _LEAF_SIZE)
        tested_leaves = min(_LEAVES_HIT_GUESS, leaves)
        stream += facing_pairs * _RAYS_PER_PAIR[dimensions] * (
            leaves * _LEAF_TEST_BYTES[dimensions]
            + tested_leaves * _LEAF_SIZE * _PRIMITIVE_TEST_BYTES[dimensions])
    return HostStream(stream), DenseFlops(8.0 / 3.0 * float(n_patches) ** 3, host=True)


def _sinkhorn(exchange, areas, label) -> np.ndarray:
    """d_i A_i F_ij d_j with every row summing to A_i (a closed enclosure: sum_j F_ij = 1), symmetric scaling, in
    place."""
    rows = exchange.sum(axis=1)
    if np.any(rows <= 0.0):
        raise ValueError(f'{label}: enclosure closed, but {int(np.sum(rows <= 0.0))} patch(es) see no other patch: '
                         "use enclosure 'open' or select the surfaces around them")
    scale = np.ones(areas.size)
    for _ in range(_SINKHORN_ITERATIONS):
        sums = exchange @ scale
        scale = np.sqrt(scale * areas / sums)
        if float(np.max(np.abs(scale * (exchange @ scale) / areas - 1.0))) <= _SINKHORN_TOLERANCE:
            break
    exchange *= scale[:, None]
    exchange *= scale[None, :]
    return exchange
