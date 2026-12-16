"""3D geometrical (ray) acoustics of ray_acoustics_3d: wall triangles from a tetrahedron mesh, a uniform-grid
acceleration structure, and a vectorised energy ray trace (numpy or cupy) with specular and diffuse (Lambert)
reflection, wall absorption, air attenuation, spherical receivers accumulating the time-binned energy-density impulse
response, the room energy decay, an optional exposure map, and an exact energy ledger."""
# The 2D ray_trace in 3D (its header: ledger, receivers, cutoffs), in J and J/m^3. A source emits n rays along a
# Fibonacci sphere (z_i = 1 - 2 (i + 1/2) / n, azimuth i x the golden angle: equal solid angles 4 pi / n), E0 / n each,
# at t = 0. A diffuse reflection draws a Lambert (cosine) direction on the incoming side (sin^2 theta = xi_1, phi = 2 pi
# xi_2). Receivers (spheres of radius R) add, per crossing chord of length l, E l / (c 4/3 pi R^3) at the chord
# midpoint's time: for a point source of energy E0 at distance d the time integral of the energy density is
# E0 / (4 pi c) x the ball mean of 1 / r^2 ~ E0 / (4 pi c d^2), with images of the source for the specular reflections.
# Room energy decay: the energy of all rays in flight at each bin centre (air attenuation included), so its sum over
# time x c / volume is the room-mean energy density.
# Intersection: per (ray, candidate) pair from 12 numbers per wall packed once (wall_planes: normal n, n . p0 and the
# dual-basis rows U, V of the edges, u = U . (x - p0) along e1, v = V . (x - p0) along e2: Moller-Trumbore's
# barycentrics without its two cross products per pair); candidates are the walls registered in the ray's current
# cell of a uniform grid over the walls' bounding box (a wall is registered in every cell its bounding box touches:
# compressed lists, the walls of cell c at walls[start[c]:start[c + 1]]); a ray steps cell by cell (Amanatides-Woo),
# a cell's hit counts only up to the distance where the ray leaves that cell (a nearer wall cannot lie in a later cell),
# the first listed of equal distances wins. A ray skips the wall it just left and hits with t > T_EPS x the grid
# diagonal (a coplanar neighbour at t = 0 is no hit); a ray leaving the grid without a hit is booked as leaked (a gap,
# or an edge / corner it slipped through). traverse_kernel walks one ray per thread (CUDA, numba) without temporaries;
# its numpy twin (no numba) walks chunks of rays in lock-step over flat (ray, candidate) pair lists.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import cp, to_host
from ...core.kernels import raw_twin
from .surface3d import surface_triangles

CHUNK_VALUES = 1_000_000   # ray x receiver (or map sample; numpy traversal: ray x candidate) values per chunk
GRID_MAX_CELLS = 2_000_000  # upper bound of the acceleration grid's cells
GRID_TARGET_PER_WALL = 4.0  # cells per wall triangle aimed at (size from the walls' bounding box), at least one
#                             median wall diameter wide
LAUNCH_TESTS = 1_000_000_000  # worst-case ray x wall tests of one traversal launch (well below the 2 s display timeout)
_HIT_SLACK = 1e-9           # barycentric slack: a ray through a shared edge hits one of the two walls
_EXIT_SLACK = 1e-12         # relative slack of the distance where a ray leaves a cell
_PARALLEL = 1e-300          # |n . d| at or below this: the ray runs along the wall's plane
_STUCK = -2                 # wall index of a ray still in the grid after the step limit (a traversal bug)
_BLOCK = 256                # threads per block
T_EPS = 1e-12               # x the grid diagonal: smallest hit distance
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
_MAX_DECAY_EXPONENT = 600.0  # attenuation x c x duration above which the decay curve's exp(m c t) would overflow


@dataclass(frozen=True, eq=False)
class Walls3D:
    """Wall triangles (host float64): corners (k, 3, 3), unit normals (k, 3; either side), absorption, scattering
    (k,), open (k,) bool (an absorbing exit: escaped energy) and the mesh face of each (k,) int64."""
    corners: np.ndarray
    normal: np.ndarray
    absorption: np.ndarray
    scattering: np.ndarray
    open: np.ndarray
    face: np.ndarray

    @property
    def count(self) -> int:
        return int(self.absorption.size)


def mesh_walls_3d(mesh, fluid, absorption, scattering, open_faces, wall_faces, level) -> Walls3D:
    """Walls of a tetrahedron mesh: every face between a fluid element and a non-fluid element or the outer boundary,
    plus the `wall_faces` (bool per face) between two fluid elements (thin two-sided walls); absorption, scattering,
    open_faces per mesh face; faces split into 4^level flat triangles on the (curved) face (surface3d). ValueError
    without a wall."""
    pairs = mesh.face_elements.astype(np.int64)
    first, second = pairs[:, 0], pairs[:, 1]
    fluid = np.asarray(fluid, dtype=bool)
    first_fluid = fluid[first]
    second_fluid = (second >= 0) & fluid[np.maximum(second, 0)]
    faces = np.flatnonzero((first_fluid != second_fluid) | (first_fluid & second_fluid & np.asarray(wall_faces)))
    if not faces.size:
        raise ValueError('no wall: the fluid elements have no boundary')
    surface = surface_triangles(mesh, faces, np.full(faces.size, -1, dtype=np.int64), level)
    face = faces[surface.face_row]
    return Walls3D(corners=surface.corners, normal=surface.normal,
                   absorption=np.asarray(absorption, dtype=np.float64)[face].copy(),
                   scattering=np.asarray(scattering, dtype=np.float64)[face].copy(),
                   open=np.asarray(open_faces, dtype=bool)[face].copy(), face=face)


@dataclass(frozen=True, eq=False)
class WallGrid:
    """Uniform grid over the walls: low corner (3,) [m], cubic cell size [m], shape (3,) ints, the cell lists on the xp
    (int32 start (cells + 1,), walls (entries,)), the most walls in one cell and the grid diagonal [m]."""
    low: np.ndarray
    cell: float
    shape: tuple
    start: object
    walls: object
    width: int
    diagonal: float


def build_grid(xp, walls) -> WallGrid:
    """The WallGrid of the walls (module header; host build, cell lists moved to xp)."""
    corners = walls.corners
    low = corners.reshape(-1, 3).min(axis=0)
    high = corners.reshape(-1, 3).max(axis=0)
    span = high - low
    pad = 1e-6 * float(span.max()) + 1e-300
    low, high = low - pad, high + pad
    span = high - low
    volume = float(np.prod(span))
    edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    target = min(GRID_MAX_CELLS, max(1.0, GRID_TARGET_PER_WALL * walls.count))
    cell = max(float(np.median(edges)), (volume / target) ** (1.0 / 3.0), float(span.max()) / 4096.0)
    shape = tuple(int(max(1, math.ceil(value / cell))) for value in span)
    while shape[0] * shape[1] * shape[2] > GRID_MAX_CELLS:
        cell *= 1.25
        shape = tuple(int(max(1, math.ceil(value / cell))) for value in span)
    limit = np.array(shape) - 1
    box_low = np.clip(np.floor((corners.min(axis=1) - low) / cell).astype(np.int64), 0, limit)
    box_high = np.clip(np.floor((corners.max(axis=1) - low) / cell).astype(np.int64), 0, limit)
    sizes = box_high - box_low + 1                                       # (k, 3)
    counts = sizes.prod(axis=1)
    wall = np.repeat(np.arange(walls.count, dtype=np.int64), counts)
    local = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    size_y, size_z = sizes[wall, 1], sizes[wall, 2]
    i = box_low[wall, 0] + local // (size_y * size_z)
    j = box_low[wall, 1] + (local // size_z) % size_y
    k = box_low[wall, 2] + local % size_z
    flat = (i * shape[1] + j) * shape[2] + k
    if flat.size > np.iinfo(np.int32).max:
        raise ValueError(f'ray trace: {flat.size:,} wall entries in the acceleration grid exceed its int32 lists')
    order = np.argsort(flat, kind='stable')
    per_cell = np.bincount(flat, minlength=shape[0] * shape[1] * shape[2])
    start = np.concatenate([[0], np.cumsum(per_cell)]).astype(np.int32)
    return WallGrid(low=low, cell=float(cell), shape=shape, start=xp.asarray(start),
                    walls=xp.asarray(wall[order].astype(np.int32)), width=int(per_cell.max()),
                    diagonal=float(np.linalg.norm(span)))


@dataclass
class TraceResult3D:
    """Host results of trace_3d(): histogram (receivers, bins) of the time-integrated energy density per bin [J s/m^3],
    room energy (bins,) [J] of the rays in flight at the bin centres, exposure grid (nx, ny, nz) [J s/m^3] or None,
    ledger {term: J}, counters."""
    histogram: np.ndarray
    room_energy: np.ndarray
    exposure: np.ndarray | None
    ledger: dict
    counters: dict


def fibonacci_directions(n) -> np.ndarray:
    """(n, 3) unit directions of the Fibonacci sphere (module header)."""
    index = np.arange(int(n), dtype=np.float64)
    z = 1.0 - 2.0 * (index + 0.5) / n
    radius = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    azimuth = _GOLDEN_ANGLE * index
    return np.column_stack([radius * np.cos(azimuth), radius * np.sin(azimuth), z])


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _cross(xp, a, b):
    return xp.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def wall_planes(walls) -> np.ndarray:
    """(k, 12) host float64, one C row per wall: normal n = e1 x e2 (3), n . p0, U = (e2 x n) / |n|^2 (3), -U . p0, V =
    (n x e1) / |n|^2 (3), -V . p0 (module header "Intersection"; x - p0 = u e1 + v e2 on the plane)."""
    start = walls.corners[:, 0]
    edge_1, edge_2 = walls.corners[:, 1] - start, walls.corners[:, 2] - start
    normal = np.cross(edge_1, edge_2)
    square = np.einsum('kc,kc->k', normal, normal)[:, None]
    first = np.cross(edge_2, normal) / square
    second = np.cross(normal, edge_1) / square
    return np.ascontiguousarray(np.column_stack([normal, np.einsum('kc,kc->k', normal, start), first,
                                                 -np.einsum('kc,kc->k', first, start), second,
                                                 -np.einsum('kc,kc->k', second, start)]))


# ---- traversal kernel: origin, direction (n, 3), last (n,) int64, planes (k, 12), the grid's cell lists -> distance
# (n,) (inf none), index (n,) int64 (-1 none, _STUCK: still inside after nx + ny + nz + 3 cells). The three twins change
# together: same tests, same slacks, same order of the candidates ----
_TRAVERSE_SOURCE = f"""
#define HIT_SLACK {_HIT_SLACK!r}
#define EXIT_SLACK {_EXIT_SLACK!r}
#define PARALLEL {_PARALLEL!r}
#define STUCK ({_STUCK})
""" + r"""
extern "C" __global__
void ray_traverse_3d(
    const double* __restrict__ origin, const double* __restrict__ direction, const long long* __restrict__ last,
    const double* __restrict__ planes, const int* __restrict__ cell_start, const int* __restrict__ cell_walls,
    double* __restrict__ distance, long long* __restrict__ index,
    double low_x, double low_y, double low_z, double cell, double t_min, int nx, int ny, int nz, int n_rays)
{
    const int ray = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray >= n_rays) return;
    const double infinite = __longlong_as_double(0x7ff0000000000000LL);
    const double low[3] = {low_x, low_y, low_z};
    const int shape[3] = {nx, ny, nz};
    double o[3], d[3], t_max[3], t_delta[3];
    int c[3], step[3];
    for (int a = 0; a < 3; ++a) {
        o[a] = origin[3 * (long long)ray + a];
        d[a] = direction[3 * (long long)ray + a];
        c[a] = min(max((int)floor((o[a] - low[a]) / cell), 0), shape[a] - 1);
        if (d[a] == 0.0) {
            step[a] = 0;
            t_max[a] = infinite;
            t_delta[a] = infinite;
        } else {
            step[a] = d[a] > 0.0 ? 1 : -1;
            t_max[a] = (low[a] + (c[a] + (d[a] > 0.0 ? 1 : 0)) * cell - o[a]) / d[a];
            t_delta[a] = cell / fabs(d[a]);
        }
    }
    const long long skipped = last[ray];
    double nearest = infinite;
    long long found = STUCK;
    const int max_steps = nx + ny + nz + 3;
    for (int s = 0; s < max_steps; ++s) {
        int axis = 0;
        if (t_max[1] < t_max[axis]) axis = 1;
        if (t_max[2] < t_max[axis]) axis = 2;
        const double limit = t_max[axis] * (1.0 + EXIT_SLACK) + t_min;
        const int flat = (c[0] * ny + c[1]) * nz + c[2];
        const int end = cell_start[flat + 1];
        for (int entry = cell_start[flat]; entry < end; ++entry) {
            const int wall = cell_walls[entry];
            if (wall == skipped) continue;
            const double* p = planes + 12 * (long long)wall;
            const double along = p[0] * d[0] + p[1] * d[1] + p[2] * d[2];
            if (!(fabs(along) > PARALLEL)) continue;
            const double t = (p[3] - p[0] * o[0] - p[1] * o[1] - p[2] * o[2]) / along;
            if (!(t > t_min && t <= limit && t < nearest)) continue;
            const double x = o[0] + t * d[0], y = o[1] + t * d[1], z = o[2] + t * d[2];
            const double u = p[4] * x + p[5] * y + p[6] * z + p[7];
            if (!(u >= -HIT_SLACK)) continue;
            const double v = p[8] * x + p[9] * y + p[10] * z + p[11];
            if (!(v >= -HIT_SLACK && u + v <= 1.0 + HIT_SLACK)) continue;
            nearest = t;
            found = wall;
        }
        if (found >= 0) break;
        c[axis] += step[axis];
        t_max[axis] += t_delta[axis];
        if (c[axis] < 0 || c[axis] >= shape[axis]) {
            found = -1;
            break;
        }
    }
    distance[ray] = nearest;
    index[ray] = found;
}
"""


def _pair_distances(planes, origin, direction, allowed, t_min, limit):
    """Distance per (ray, wall) pair (all (pairs, ...) host rows), inf where the pair is not allowed or no hit."""
    along = _dot(planes[:, 0:3], direction)
    usable = allowed & (np.abs(along) > _PARALLEL)
    t = (planes[:, 3] - _dot(planes[:, 0:3], origin)) / np.where(usable, along, 1.0)
    point = origin + t[:, None] * direction
    u = _dot(planes[:, 4:7], point) + planes[:, 7]
    v = _dot(planes[:, 8:11], point) + planes[:, 11]
    hit = (usable & (t > t_min) & (t <= limit) & (u >= -_HIT_SLACK) & (v >= -_HIT_SLACK)
           & (u + v <= 1.0 + _HIT_SLACK))
    return np.where(hit, t, np.inf)


def _traverse_chunk(origin, direction, last, planes, cell_start, cell_walls, distance, index, low, cell, t_min, shape):
    """The numpy traversal of one ray chunk: lock-step over the cells, one flat list of (ray, candidate) pairs each."""
    position = np.clip(np.floor((origin - low) / cell).astype(np.int64), 0, shape - 1)
    positive = direction > 0.0
    still = direction == 0.0
    safe = np.where(still, 1.0, direction)
    step = np.where(positive, 1, -1)
    t_max = np.where(still, np.inf, (low + (position + positive) * cell - origin) / safe)
    t_delta = np.where(still, np.inf, cell / np.abs(safe))
    distance[...] = np.inf
    index[...] = _STUCK
    active = np.arange(origin.shape[0])
    for _ in range(int(shape.sum()) + 3):
        if not active.size:
            break
        flat = (position[active, 0] * shape[1] + position[active, 1]) * shape[2] + position[active, 2]
        begin = cell_start[flat].astype(np.int64)
        size = cell_start[flat + 1] - begin
        axis = np.argmin(t_max[active], axis=1)
        limit = t_max[active, axis] * (1.0 + _EXIT_SLACK) + t_min
        found = np.zeros(active.size, dtype=bool)
        total = int(size.sum())
        if total:
            pair = np.repeat(np.arange(active.size), size)
            wall = cell_walls[np.arange(total) - np.repeat(np.cumsum(size) - size, size) + begin[pair]]
            ray = active[pair]
            t = _pair_distances(planes[wall], origin[ray], direction[ray], wall != last[ray], t_min, limit[pair])
            hits = np.flatnonzero(np.isfinite(t))
            if hits.size:
                hits = hits[np.lexsort((t[hits], pair[hits]))]   # per ray by distance (stable: the first of equals)
                owner = pair[hits]
                nearest = hits[np.concatenate([[True], owner[1:] != owner[:-1]])]
                distance[ray[nearest]] = t[nearest]
                index[ray[nearest]] = wall[nearest]
                found[pair[nearest]] = True
        moving, axis = active[~found], axis[~found]
        position[moving, axis] += step[moving, axis]
        t_max[moving, axis] += t_delta[moving, axis]
        inside = np.all((position[moving] >= 0) & (position[moving] < shape), axis=1)
        index[moving[~inside]] = -1
        active = moving[inside]


def _traverse_host(origin, direction, last, planes, cell_start, cell_walls, distance, index, low_x, low_y, low_z, cell,
                   t_min, nx, ny, nz, n_rays):
    low = np.array([low_x, low_y, low_z], dtype=np.float64)
    shape = np.array([nx, ny, nz], dtype=np.int64)
    n_rays = int(n_rays)
    rows = max(1, CHUNK_VALUES // max(int(np.diff(cell_start).max()), 1))
    for first in range(0, n_rays, rows):
        part = slice(first, min(n_rays, first + rows))
        _traverse_chunk(origin[part], direction[part], last[part], planes, cell_start, cell_walls, distance[part],
                        index[part], low, float(cell), float(t_min), shape)


def _traverse_numba(numba):
    """numba twin of the traversal: the CUDA walk written out per axis, parallel over the rays."""
    @numba.njit(parallel=True, cache=True, error_model='numpy')
    def ray_traverse_3d(origin, direction, last, planes, cell_start, cell_walls, distance, index, low_x, low_y, low_z,
                        cell, t_min, nx, ny, nz, n_rays):
        max_steps = nx + ny + nz + 3
        for prange_ray in numba.prange(n_rays):
            ray = np.int64(prange_ray)   # uint64 in the parfor: mixed with int64 -> float64
            ox, oy, oz = origin[ray, 0], origin[ray, 1], origin[ray, 2]
            dx, dy, dz = direction[ray, 0], direction[ray, 1], direction[ray, 2]
            i = min(max(np.int64(math.floor((ox - low_x) / cell)), 0), nx - 1)
            j = min(max(np.int64(math.floor((oy - low_y) / cell)), 0), ny - 1)
            k = min(max(np.int64(math.floor((oz - low_z) / cell)), 0), nz - 1)
            step_x, next_x, delta_x = 0, np.inf, np.inf
            step_y, next_y, delta_y = 0, np.inf, np.inf
            step_z, next_z, delta_z = 0, np.inf, np.inf
            if dx > 0.0:
                step_x, next_x, delta_x = 1, (low_x + (i + 1) * cell - ox) / dx, cell / dx
            elif dx < 0.0:
                step_x, next_x, delta_x = -1, (low_x + i * cell - ox) / dx, -cell / dx
            if dy > 0.0:
                step_y, next_y, delta_y = 1, (low_y + (j + 1) * cell - oy) / dy, cell / dy
            elif dy < 0.0:
                step_y, next_y, delta_y = -1, (low_y + j * cell - oy) / dy, -cell / dy
            if dz > 0.0:
                step_z, next_z, delta_z = 1, (low_z + (k + 1) * cell - oz) / dz, cell / dz
            elif dz < 0.0:
                step_z, next_z, delta_z = -1, (low_z + k * cell - oz) / dz, -cell / dz
            skipped = last[ray]
            nearest = np.inf
            found = np.int64(_STUCK)
            for _ in range(max_steps):
                limit = min(next_x, min(next_y, next_z)) * (1.0 + _EXIT_SLACK) + t_min
                flat = (i * ny + j) * nz + k
                for entry in range(cell_start[flat], cell_start[flat + 1]):
                    wall = np.int64(cell_walls[entry])
                    if wall == skipped:
                        continue
                    n0, n1, n2 = planes[wall, 0], planes[wall, 1], planes[wall, 2]
                    along = n0 * dx + n1 * dy + n2 * dz
                    if not abs(along) > _PARALLEL:
                        continue
                    t = (planes[wall, 3] - n0 * ox - n1 * oy - n2 * oz) / along
                    if not (t > t_min and t <= limit and t < nearest):
                        continue
                    x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
                    u = planes[wall, 4] * x + planes[wall, 5] * y + planes[wall, 6] * z + planes[wall, 7]
                    if not u >= -_HIT_SLACK:
                        continue
                    v = planes[wall, 8] * x + planes[wall, 9] * y + planes[wall, 10] * z + planes[wall, 11]
                    if not (v >= -_HIT_SLACK and u + v <= 1.0 + _HIT_SLACK):
                        continue
                    nearest = t
                    found = wall
                if found >= 0:
                    break
                if next_x <= next_y and next_x <= next_z:
                    i = i + step_x
                    next_x = next_x + delta_x
                    outside = i < 0 or i >= nx
                elif next_y <= next_z:
                    j = j + step_y
                    next_y = next_y + delta_y
                    outside = j < 0 or j >= ny
                else:
                    k = k + step_z
                    next_z = next_z + delta_z
                    outside = k < 0 or k >= nz
                if outside:
                    found = np.int64(-1)
                    break
            distance[ray] = nearest
            index[ray] = found
    return ray_traverse_3d


traverse_kernel = raw_twin('acoustics.ray_traverse_3d', cp.RawKernel(_TRAVERSE_SOURCE, 'ray_traverse_3d'),
                           _traverse_host, numba=_traverse_numba)


def traverse_arguments(xp, planes, grid, origin, direction, last, distance, index) -> tuple:
    """The traverse_kernel argument tuple of a ray slice (C-contiguous arrays)."""
    return (origin, direction, last, planes, grid.start, grid.walls, distance, index,
            *(np.float64(value) for value in grid.low), np.float64(grid.cell), np.float64(T_EPS * grid.diagonal),
            *(np.int32(size) for size in grid.shape), np.int32(origin.shape[0]))


def _nearest_wall(xp, planes, grid, origin, direction, last):
    """(distance (n,) inf none, wall index (n,) -1 none) of rays through the grid, at most LAUNCH_TESTS worst-case wall
    tests per launch."""
    n = origin.shape[0]
    origin, direction = xp.ascontiguousarray(origin), xp.ascontiguousarray(direction)
    distance = xp.empty(n, dtype=xp.float64)
    index = xp.empty(n, dtype=xp.int64)
    rows = max(_BLOCK, LAUNCH_TESTS // (max(grid.width, 1) * (sum(grid.shape) + 3)))
    for low in range(0, n, rows):
        part = slice(low, min(n, low + rows))
        blocks = (part.stop - low + _BLOCK - 1) // _BLOCK
        traverse_kernel((blocks,), (_BLOCK,), traverse_arguments(xp, planes, grid, origin[part], direction[part],
                                                                 last[part], distance[part], index[part]))
    n_stuck = int(xp.count_nonzero(index == _STUCK))
    if n_stuck:
        raise RuntimeError(f'ray trace: {n_stuck} rays did not leave the acceleration grid')
    return distance, index


def _receive(xp, histogram, centres, radii, origin, direction, energy, time, travel, sound_speed, attenuation,
             time_bin):
    """Add E l / (c 4/3 pi R^3) of every chord of the ray paths [0, travel] through the receiver spheres to the flat
    histogram (receivers x bins) at the chord midpoint's time bin (bins past the end dropped), chunked."""
    n, count = origin.shape[0], centres.shape[0]
    n_bins = histogram.size // count
    rows = max(1, CHUNK_VALUES // max(count, 1))
    volume = 4.0 / 3.0 * math.pi * radii ** 3
    receiver = xp.arange(count)
    for low in range(0, n, rows):
        high = min(n, low + rows)
        offset = centres[None, :, :] - origin[low:high, None, :]
        along = _dot(offset, direction[low:high, None, :])
        across = _dot(offset, offset) - along * along
        half = xp.sqrt(xp.maximum(radii[None, :] ** 2 - across, 0.0))
        entry = xp.maximum(along - half, 0.0)
        leave = xp.minimum(along + half, travel[low:high, None])
        crossing = (across < radii[None, :] ** 2) & (leave > entry)
        row, column = xp.nonzero(crossing)
        if not row.size:
            continue
        middle = 0.5 * (entry[row, column] + leave[row, column])
        arrival = time[low:high][row] + middle / sound_speed
        bins = xp.floor(arrival / time_bin).astype(xp.int64)
        kept = bins < n_bins
        weight = (energy[low:high][row] * xp.exp(-attenuation * middle) * (leave[row, column] - entry[row, column])
                  / (sound_speed * volume[column]))
        flat = receiver[column] * n_bins + bins
        histogram += xp.bincount(flat[kept], weights=weight[kept], minlength=histogram.size)


def _decay(xp, difference, energy, time, travel, sound_speed, attenuation, time_bin):
    """Add E exp(m c t0) of every segment [t0, t0 + travel / c) at the first bin centre it holds and subtract it after
    its last one (the difference array of the room energy; module header)."""
    n_bins = difference.size - 1
    first = xp.clip(xp.ceil(time / time_bin - 0.5), 0, n_bins).astype(xp.int64)
    last = xp.clip(xp.ceil((time + travel / sound_speed) / time_bin - 0.5), 0, n_bins).astype(xp.int64)
    weight = energy * xp.exp(attenuation * sound_speed * time)
    difference += (xp.bincount(first, weights=weight, minlength=difference.size)
                   - xp.bincount(last, weights=weight, minlength=difference.size))


def _expose(xp, grid, grid_origin, cell, origin, direction, energy, travel, ray_weight, sound_speed, attenuation):
    """Add E ds / (c cell^3) x ray_weight of samples every <= cell / 2 along the field rays' paths [0, travel] to the
    flat exposure grid (nx x ny x nz, C order), chunked by sample count."""
    x0, y0, z0, nx, ny, nz = grid_origin
    spacing = 0.5 * cell
    counts = xp.maximum(xp.ceil(travel / spacing), 1.0).astype(xp.int64)
    counts_host = to_host(counts)
    totals = np.cumsum(counts_host)
    low = 0
    while low < counts_host.size:
        base = totals[low - 1] if low else 0
        high = int(np.searchsorted(totals, base + CHUNK_VALUES, side='right'))
        high = max(high, low + 1)
        ends = xp.cumsum(counts[low:high])
        total = int(totals[high - 1] - base)
        sample = xp.arange(total)
        ray = xp.searchsorted(ends, sample, side='right')
        local = sample - (ends[ray] - counts[low:high][ray])
        step = travel[low:high][ray] / counts[low:high][ray]
        distance = (local + 0.5) * step
        ray_index = ray + low
        point = origin[ray_index] + distance[:, None] * direction[ray_index]
        i = xp.floor((point[:, 0] - x0) / cell).astype(xp.int64)
        j = xp.floor((point[:, 1] - y0) / cell).astype(xp.int64)
        k = xp.floor((point[:, 2] - z0) / cell).astype(xp.int64)
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (k >= 0) & (k < nz)
        weight = (energy[ray_index] * ray_weight[ray_index] * xp.exp(-attenuation * distance) * step
                  / (sound_speed * cell ** 3))
        grid += xp.bincount(((i * ny + j) * nz + k)[inside], weights=weight[inside], minlength=grid.size)
        low = high


def _sum(xp, values):
    return xp.sum(values) if values.size else xp.zeros((), dtype=xp.float64)


def trace_3d(xp, walls, grid, sources, centres, radii, *, sound_speed, attenuation, duration, time_bin,
             max_reflections, energy_cutoff, seed, field=None) -> TraceResult3D:
    """Ray trace (module header) on xp. sources: [(point (3,), energy [J], n_rays)]; centres (r, 3), radii (r,) host
    receivers; grid: build_grid(xp, walls); field: None or (x0, y0, z0, nx, ny, nz, cell, rays per source) of the
    exposure grid (every n_rays // rays-th ray samples it, weighted by the inverse fraction)."""
    if not (sound_speed > 0.0 and duration > 0.0 and time_bin > 0.0):
        raise ValueError('ray trace: sound_speed, duration and time_bin must be > 0')
    if attenuation * sound_speed * duration > _MAX_DECAY_EXPONENT:
        raise ValueError(f'ray trace: air attenuation x sound speed x duration = '
                         f'{attenuation * sound_speed * duration:.4g} exceeds {_MAX_DECAY_EXPONENT:g} (the energy is '
                         'gone long before the end: shorten the duration)')
    n_bins = int(math.ceil(duration / time_bin - 1e-9))
    planes = xp.asarray(wall_planes(walls))
    wall_normal = xp.asarray(walls.normal)
    wall_absorption = xp.asarray(walls.absorption)
    wall_scattering = xp.asarray(walls.scattering)
    wall_open = xp.asarray(walls.open)
    diffuse = bool(np.any(walls.scattering > 0.0))
    count = int(np.asarray(centres).shape[0])
    centres_xp = xp.asarray(np.asarray(centres, dtype=np.float64).reshape(-1, 3))
    radii_xp = xp.asarray(np.asarray(radii, dtype=np.float64).reshape(-1))
    histogram = xp.zeros(max(count, 1) * n_bins, dtype=xp.float64)
    difference = xp.zeros(n_bins + 1, dtype=xp.float64)
    origins, directions, energies, field_weights = [], [], [], []
    emitted = 0.0
    for point, energy, n_rays in sources:
        n_rays = int(n_rays)
        if n_rays < 1 or not energy > 0.0:
            raise ValueError(f'ray trace: a source needs n_rays >= 1 and energy > 0, got {n_rays}, {energy!r}')
        origins.append(np.broadcast_to(np.asarray(point, dtype=np.float64).reshape(1, 3), (n_rays, 3)))
        directions.append(fibonacci_directions(n_rays))
        energies.append(np.full(n_rays, float(energy) / n_rays))
        weight = np.zeros(n_rays)
        if field is not None and field[7] > 0:
            stride = max(1, n_rays // int(field[7]))
            sampled = np.arange(n_rays) % stride == 0
            weight[sampled] = n_rays / float(np.count_nonzero(sampled))
        field_weights.append(weight)
        emitted += float(energy)
    origin = xp.asarray(np.ascontiguousarray(np.concatenate(origins)))
    direction = xp.asarray(np.ascontiguousarray(np.concatenate(directions)))
    energy = xp.asarray(np.concatenate(energies))
    field_weight = xp.asarray(np.concatenate(field_weights))
    threshold = energy * float(energy_cutoff)
    time = xp.zeros(energy.size, dtype=xp.float64)
    last = xp.full(energy.size, -1, dtype=xp.int64)
    exposure = None
    if field is not None:
        exposure = xp.zeros(int(field[3]) * int(field[4]) * int(field[5]), dtype=xp.float64)
    rng = xp.random.RandomState(int(seed)) if diffuse else None
    ledger = {name: xp.zeros((), dtype=xp.float64) for name in
              ('wall_absorbed', 'air_absorbed', 'escaped', 'leaked', 'remaining', 'dropped')}
    n_hits = n_leaked = n_diffuse = 0
    iterations = 0
    for bounce in range(int(max_reflections) + 1):
        if energy.size == 0:
            break
        iterations += 1
        hit_distance, wall = _nearest_wall(xp, planes, grid, origin, direction, last)
        left = (duration - time) * sound_speed
        travel = xp.minimum(hit_distance, left)
        if count:
            _receive(xp, histogram, centres_xp, radii_xp, origin, direction, energy, time, travel, sound_speed,
                     attenuation, time_bin)
        _decay(xp, difference, energy, time, travel, sound_speed, attenuation, time_bin)
        if exposure is not None:
            sampled = xp.nonzero(field_weight > 0.0)[0]
            if sampled.size:
                _expose(xp, exposure, field[:6], field[6], origin[sampled], direction[sampled], energy[sampled],
                        travel[sampled], field_weight[sampled], sound_speed, attenuation)
        kept_fraction = xp.exp(-attenuation * travel)
        ledger['air_absorbed'] += _sum(xp, energy * (1.0 - kept_fraction))
        energy = energy * kept_fraction
        leaked = wall < 0
        timed_out = ~leaked & (left <= hit_distance)
        ledger['leaked'] += _sum(xp, energy[leaked])
        ledger['remaining'] += _sum(xp, energy[timed_out])
        n_leaked += int(xp.count_nonzero(leaked))
        hit = xp.nonzero(~leaked & ~timed_out)[0]
        origin, direction, energy, time = origin[hit], direction[hit], energy[hit], time[hit]
        threshold, field_weight, wall = threshold[hit], field_weight[hit], wall[hit]
        distance = hit_distance[hit]
        origin = origin + distance[:, None] * direction
        time = time + distance / sound_speed
        n_hits += int(hit.size)
        exits = wall_open[wall]
        ledger['escaped'] += _sum(xp, energy[exits])
        absorbed = xp.where(exits, 0.0, energy * wall_absorption[wall])
        ledger['wall_absorbed'] += _sum(xp, absorbed)
        energy = xp.where(exits, 0.0, energy - absorbed)
        normal = wall_normal[wall]
        along = _dot(direction, normal)
        direction = direction - 2.0 * along[:, None] * normal
        if diffuse:
            scatter = rng.random_sample(energy.size) < wall_scattering[wall]
            n_diffuse += int(xp.count_nonzero(scatter))
            back = -xp.where(along >= 0.0, 1.0, -1.0)[:, None] * normal       # the incoming side
            helper = xp.where((xp.abs(back[:, 0]) < 0.9)[:, None], xp.asarray([1.0, 0.0, 0.0]),
                              xp.asarray([0.0, 1.0, 0.0]))
            first = _cross(xp, back, helper)
            first = first / xp.sqrt(_dot(first, first))[:, None]
            second = _cross(xp, back, first)
            sine2 = rng.random_sample(energy.size)
            azimuth = 2.0 * math.pi * rng.random_sample(energy.size)
            sine = xp.sqrt(sine2)
            cosine = xp.sqrt(1.0 - sine2)
            lambert = (cosine[:, None] * back + (sine * xp.cos(azimuth))[:, None] * first
                       + (sine * xp.sin(azimuth))[:, None] * second)
            direction = xp.where(scatter[:, None], lambert, direction)
        faint = ~exits & (energy <= threshold)   # <=: a ray absorbed completely (alpha 1) stops at cutoff 0 too
        ledger['dropped'] += _sum(xp, energy[faint])
        alive = ~exits & ~faint
        if bounce == int(max_reflections):
            ledger['dropped'] += _sum(xp, energy[alive])
            alive = xp.zeros_like(alive)
        keep = xp.nonzero(alive)[0]
        origin, direction, energy, time = origin[keep], direction[keep], energy[keep], time[keep]
        threshold, field_weight, last = threshold[keep], field_weight[keep], wall[keep]
    ledger = {name: float(value) for name, value in ledger.items()}
    ledger['emitted'] = emitted
    centres_time = (np.arange(n_bins) + 0.5) * time_bin
    room_energy = (np.cumsum(to_host(difference))[:n_bins]
                   * np.exp(-attenuation * sound_speed * centres_time))
    exposure_host = None if exposure is None else to_host(exposure).reshape(int(field[3]), int(field[4]),
                                                                            int(field[5]))
    counters = {'rays': int(sum(int(source[2]) for source in sources)), 'wall_hits': n_hits,
                'diffuse_reflections': n_diffuse, 'leaked_rays': n_leaked, 'iterations': iterations,
                'grid_cells': int(np.prod(grid.shape)), 'grid_width': grid.width}
    return TraceResult3D(histogram=to_host(histogram).reshape(max(count, 1), n_bins)[:count],
                         room_energy=room_energy, exposure=exposure_host, ledger=ledger, counters=counters)
