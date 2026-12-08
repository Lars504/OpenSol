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
# cell of a uniform grid over the walls' bounding box (a wall is registered in every cell its bounding box touches: a
# padded (cells, max per cell) table on the xp); the rays step from cell to cell (Amanatides-Woo) in lock-step, a cell's
# hit counts only up to the distance where the ray leaves that cell (a nearer wall cannot lie in a later cell). A ray
# skips the wall it just left and hits with t > T_EPS x the grid diagonal (a coplanar neighbour at t = 0 is no hit); a
# ray leaving the grid without a hit is booked as leaked (a gap, or an edge / corner it slipped through).
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from .surface3d import surface_triangles

CHUNK_VALUES = 1_000_000   # ray x candidate (or ray x receiver, map sample) values per chunk
GRID_MAX_CELLS = 2_000_000  # upper bound of the acceleration grid's cells
GRID_TARGET_PER_WALL = 4.0  # cells per wall triangle aimed at (size from the walls' bounding box), at least one
#                             median wall diameter wide
_HIT_SLACK = 1e-9           # barycentric slack: a ray through a shared edge hits one of the two walls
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
    """Uniform grid over the walls: low corner (3,) [m], cubic cell size [m], shape (3,) ints, the padded int32 table
    (cells, width) of wall indices (-1 empty) on the xp, and the grid diagonal [m]."""
    low: np.ndarray
    cell: float
    shape: tuple
    table: object
    diagonal: float

    @property
    def width(self) -> int:
        return int(self.table.shape[1])


def build_grid(xp, walls) -> WallGrid:
    """The WallGrid of the walls (module header; host build, table moved to xp)."""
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
    order = np.argsort(flat, kind='stable')
    flat, wall = flat[order], wall[order]
    n_cells = shape[0] * shape[1] * shape[2]
    per_cell = np.bincount(flat, minlength=n_cells)
    width = int(per_cell.max())
    rank = np.arange(flat.size) - np.repeat(np.cumsum(per_cell) - per_cell, per_cell)
    table = np.full((n_cells, width), -1, dtype=np.int32)
    table[flat, rank] = wall.astype(np.int32)
    return WallGrid(low=low, cell=float(cell), shape=shape, table=xp.asarray(table),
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
    """(12, k) host float64 rows per wall: normal n = e1 x e2 (3), n . p0, U = (e2 x n) / |n|^2 (3), -U . p0, V = (n x
    e1) / |n|^2 (3), -V . p0 (module header "Intersection"; x - p0 = u e1 + v e2 on the plane). Rows first, so a gather
    of candidates gives 12 contiguous (a, w) arrays."""
    start = walls.corners[:, 0]
    edge_1, edge_2 = walls.corners[:, 1] - start, walls.corners[:, 2] - start
    normal = np.cross(edge_1, edge_2)
    square = np.einsum('kc,kc->k', normal, normal)[:, None]
    first = np.cross(edge_2, normal) / square
    second = np.cross(normal, edge_1) / square
    return np.ascontiguousarray(np.column_stack([normal, np.einsum('kc,kc->k', normal, start), first,
                                                 -np.einsum('kc,kc->k', first, start), second,
                                                 -np.einsum('kc,kc->k', second, start)]).T)


def _hit_distances(xp, planes, origin, direction, candidates, last, t_min):
    """(a, w) distances of rays (a, 3) to candidate walls (a, w) (-1 none) of the wall_planes table, inf where no
    hit."""
    valid = (candidates >= 0) & (candidates != last[:, None])
    nx, ny, nz, offset, ux, uy, uz, u0, vx, vy, vz, v0 = planes[:, xp.where(candidates >= 0, candidates, 0)]
    ox, oy, oz = (origin[:, None, axis] for axis in range(3))
    dx, dy, dz = (direction[:, None, axis] for axis in range(3))
    along = nx * dx + ny * dy + nz * dz                                  # n . d
    usable = valid & (xp.abs(along) > 1e-300)
    t = (offset - nx * ox - ny * oy - nz * oz) / xp.where(usable, along, 1.0)
    x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
    u = ux * x + uy * y + uz * z + u0
    v = vx * x + vy * y + vz * z + v0
    hit = (usable & (u >= -_HIT_SLACK) & (v >= -_HIT_SLACK) & (u + v <= 1.0 + _HIT_SLACK) & (t > t_min))
    return xp.where(hit, t, xp.inf)


def _traverse(xp, planes, grid, origin, direction, last):
    """(distance (n,) inf none, wall index (n,) -1 none) of rays through the grid (module header)."""
    count = origin.shape[0]
    shape = xp.asarray(np.array(grid.shape, dtype=np.int64))
    low = xp.asarray(grid.low)
    cell = xp.minimum(xp.maximum(xp.floor((origin - low) / grid.cell).astype(xp.int64), 0), shape - 1)
    positive = direction > 0.0
    still = direction == 0.0
    safe = xp.where(still, 1.0, direction)
    step = xp.where(positive, 1, -1).astype(xp.int64)
    boundary = low + (cell + positive.astype(xp.int64)) * grid.cell
    t_max = xp.where(still, xp.inf, (boundary - origin) / safe)
    t_delta = xp.where(still, xp.inf, grid.cell / xp.abs(safe))
    distance = xp.full(count, xp.inf)
    index = xp.full(count, -1, dtype=xp.int64)
    active = xp.arange(count)
    t_min = T_EPS * grid.diagonal
    ny, nz = grid.shape[1], grid.shape[2]
    for _ in range(sum(grid.shape) + 3):
        if active.size == 0:
            break
        current = cell[active]
        candidates = grid.table[(current[:, 0] * ny + current[:, 1]) * nz + current[:, 2]]
        leave = t_max[active].min(axis=1)
        t = _hit_distances(xp, planes, origin[active], direction[active], candidates, last[active], t_min)
        t = xp.where(t <= leave[:, None] * (1.0 + 1e-12) + t_min, t, xp.inf)
        best = xp.argmin(t, axis=1)
        value = xp.take_along_axis(t, best[:, None], axis=1)[:, 0]
        found = xp.isfinite(value)
        rows = active[found]
        distance[rows] = value[found]
        index[rows] = xp.take_along_axis(candidates, best[:, None], axis=1)[:, 0][found]
        axis = xp.argmin(t_max[active], axis=1)
        cell[active, axis] += step[active, axis]
        t_max[active, axis] += t_delta[active, axis]
        inside = xp.all((cell[active] >= 0) & (cell[active] < shape), axis=1)
        active = active[~found & inside]
    if active.size:
        raise RuntimeError(f'ray trace: {int(active.size)} rays did not leave the acceleration grid')
    return distance, index


def _nearest_wall(xp, planes, grid, origin, direction, last):
    """_traverse over ray chunks of CHUNK_VALUES / grid width rays."""
    n = origin.shape[0]
    distance = xp.full(n, xp.inf)
    index = xp.full(n, -1, dtype=xp.int64)
    rows = max(1, CHUNK_VALUES // max(grid.width, 1))
    for low in range(0, n, rows):
        high = min(n, low + rows)
        distance[low:high], index[low:high] = _traverse(xp, planes, grid, origin[low:high],
                                                        direction[low:high], last[low:high])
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
    origin = xp.asarray(np.concatenate(origins))
    direction = xp.asarray(np.concatenate(directions))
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
