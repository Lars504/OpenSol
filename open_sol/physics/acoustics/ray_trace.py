"""2D geometrical (ray) acoustics of ray_acoustics: wall segments from a triangle mesh, and a vectorised energy ray
trace (numpy or cupy) with specular and diffuse (Lambert) reflection, wall absorption, air attenuation, circular
receivers accumulating the time-binned energy-density impulse response, an optional exposure map, and an exact
energy ledger."""
# Everything is per metre of depth (planar 2D): source energies E0 [J/m], energy densities [J/m^3]. A source emits
# n rays at evenly spaced angles (2 pi (i + 1/2) / n), E0 / n each, at t = 0. A ray loses exp(-m s) of its energy along
# a path s (m: the intensity attenuation coefficient [1/m] of the air), a fraction absorption at each wall hit (all of
# it at an open wall: escaped), and reflects specularly, or with probability `scattering` into a Lambert (cosine)
# direction on the incoming side (sin theta = 2 xi - 1). Receivers (circles of radius R) add, per crossing chord of
# length l, the time integral of the energy density E l / (c pi R^2) at the chord midpoint's time and energy: for a
# point source of energy E0 at distance d this is E0 / (2 pi c) x the disc mean of 1 / r ~ E0 / (2 pi d c), with
# images of the source (order k) for the specular reflections. Energy ledger (exact up to round-off): emitted =
# wall_absorbed + air_absorbed + escaped + leaked + remaining (still travelling at the duration) + dropped (below
# energy_cutoff x its start energy, or past max_reflections).
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...fem.elements import edge_geometry

CHUNK_VALUES = 4_000_000   # ray x wall (or ray x receiver, field sample) values per chunk
_HIT_SLACK = 1e-9          # segment parameter slack: a ray through a shared corner hits one of the two walls
_MERGE_DECIMALS = 9        # line key rounding of collinear wall merging (angle [rad], offset [m] / window)


@dataclass(frozen=True, eq=False)
class Walls:
    """Straight wall segments (host float64): start, end (k, 2), unit normal (k, 2; either side), absorption,
    scattering (k,) and open (k,) bool (an absorbing exit: escaped energy)."""
    start: np.ndarray
    end: np.ndarray
    normal: np.ndarray
    absorption: np.ndarray
    scattering: np.ndarray
    open: np.ndarray

    @property
    def count(self) -> int:
        return int(self.absorption.size)


def mesh_walls(mesh, fluid, absorption, scattering, open_edges, wall_edges, curve_segments) -> Walls:
    """Walls of a triangle mesh: every edge between a fluid element and a non-fluid element or the outer boundary,
    plus the `wall_edges` (bool per edge) between two fluid elements (thin two-sided walls); absorption, scattering,
    open_edges per mesh edge. Curved edges are cut into curve_segments chords (P2 geometry); collinear touching
    straight segments with equal properties merge into one. ValueError without a wall."""
    pairs = mesh.edge_elements
    first, second = pairs[:, 0], pairs[:, 1]
    fluid = np.asarray(fluid, dtype=bool)
    first_fluid = fluid[first]
    second_fluid = (second >= 0) & fluid[np.maximum(second, 0)]
    edges = np.flatnonzero((first_fluid != second_fluid) | (first_fluid & second_fluid & np.asarray(wall_edges)))
    if not edges.size:
        raise ValueError('no wall: the fluid elements have no boundary')
    absorption = np.asarray(absorption, dtype=np.float64)
    scattering = np.asarray(scattering, dtype=np.float64)
    open_edges = np.asarray(open_edges, dtype=bool)
    curved = mesh.edge_curve[edges] >= 0
    parts = []
    for selected, count in ((edges[~curved], 1), (edges[curved], max(1, int(curve_segments)))):
        if not selected.size:
            continue
        points, _, _ = edge_geometry(mesh, selected, np.linspace(0.0, 1.0, count + 1), 2)
        parts.append((points[:, :-1].reshape(-1, 2), points[:, 1:].reshape(-1, 2), np.repeat(selected, count),
                      count == 1))
    start = np.concatenate([part[0] for part in parts])
    end = np.concatenate([part[1] for part in parts])
    edge = np.concatenate([part[2] for part in parts])
    straight = np.concatenate([np.full(part[2].size, part[3]) for part in parts])
    keys = np.column_stack([absorption[edge], scattering[edge], open_edges[edge].astype(np.float64)])
    unique_keys, property_id = np.unique(keys, axis=0, return_inverse=True)
    start, end, property_id = _merge_collinear(start, end, property_id.reshape(-1), straight, mesh.window)
    tangent = end - start
    length = np.linalg.norm(tangent, axis=1)
    if not np.all(length > 0.0):
        raise ValueError('a wall segment has zero length')
    chosen = unique_keys[property_id]
    return Walls(start=start, end=end, normal=np.column_stack([-tangent[:, 1], tangent[:, 0]]) / length[:, None],
                 absorption=chosen[:, 0].copy(), scattering=chosen[:, 1].copy(), open=chosen[:, 2] > 0.5)


def _merge_collinear(start, end, property_id, straight, window):
    """(start, end, property_id) with touching collinear straight segments of one property merged (sorted by line key
    and position; curved chords kept as they are)."""
    x0, y0, x1, y1 = window
    scale = max(x1 - x0, y1 - y0, 1e-300)
    tangent = end - start
    tangent = tangent / np.linalg.norm(tangent, axis=1)[:, None]
    flip = (tangent[:, 0] < 0.0) | ((tangent[:, 0] == 0.0) & (tangent[:, 1] < 0.0))
    tangent[flip] = -tangent[flip]
    angle = np.round(np.arctan2(tangent[:, 1], tangent[:, 0]), _MERGE_DECIMALS)
    offset = np.round((tangent[:, 0] * start[:, 1] - tangent[:, 1] * start[:, 0]) / scale, _MERGE_DECIMALS)
    low = np.minimum(np.sum(start * tangent, axis=1), np.sum(end * tangent, axis=1))
    high = np.maximum(np.sum(start * tangent, axis=1), np.sum(end * tangent, axis=1))
    # curved chords get unique keys (never merged)
    unique_tag = np.where(straight, -1, np.arange(start.shape[0]))
    order = np.lexsort((low, offset, angle, property_id, unique_tag))
    key = np.column_stack([unique_tag, property_id, angle, offset])[order]
    low, high, tangent, start_sorted = low[order], high[order], tangent[order], start[order]
    new_key = np.ones(order.size, dtype=bool)
    new_key[1:] = np.any(key[1:] != key[:-1], axis=1)
    group = np.cumsum(new_key) - 1
    span = scale + 2.0 * (np.max(np.abs(high)) + np.max(np.abs(low)))   # > the spread of high: groups never mix
    reach = np.maximum.accumulate(high + group * span) - group * span   # running max of high within a key group
    starts = new_key.copy()
    starts[1:] |= low[1:] > reach[:-1] + 1e-9 * scale
    first = np.flatnonzero(starts)
    merged_high = np.maximum.reduceat(high, first)
    base_point = start_sorted[first] - np.sum(start_sorted[first] * tangent[first], axis=1)[:, None] * tangent[first]
    merged_start = base_point + low[first][:, None] * tangent[first]
    merged_end = base_point + merged_high[:, None] * tangent[first]
    return merged_start, merged_end, property_id[order][first]


@dataclass
class TraceResult:
    """Host results of trace(): histogram (receivers, bins) of the time-integrated energy density per bin [J s/m^3],
    exposure grid (nx, ny) [J s/m^3] or None, ledger {term: J/m}, counters."""
    histogram: np.ndarray
    exposure: np.ndarray | None
    ledger: dict
    counters: dict


def _cross(a_x, a_y, b_x, b_y):
    return a_x * b_y - a_y * b_x


def _nearest_wall(xp, wall_start, wall_edge, origin, direction, last):
    """(s (n,) distance to the nearest wall ahead, inf none; index (n,) of that wall, -1 none) skipping each ray's
    `last` wall, chunked."""
    n, count = origin.shape[0], wall_start.shape[0]
    distance = xp.full(n, xp.inf)
    index = xp.full(n, -1, dtype=xp.int64)
    rows = max(1, CHUNK_VALUES // max(count, 1))
    columns = xp.arange(count)
    for low in range(0, n, rows):
        high = min(n, low + rows)
        d_x, d_y = direction[low:high, 0:1], direction[low:high, 1:2]
        w_x = wall_start[None, :, 0] - origin[low:high, 0:1]
        w_y = wall_start[None, :, 1] - origin[low:high, 1:2]
        e_x, e_y = wall_edge[None, :, 0], wall_edge[None, :, 1]
        denominator = _cross(d_x, d_y, e_x, e_y)
        parallel = denominator == 0.0
        safe = xp.where(parallel, 1.0, denominator)
        s = _cross(w_x, w_y, e_x, e_y) / safe
        u = _cross(w_x, w_y, d_x, d_y) / safe
        valid = (~parallel & (s > 0.0) & (u >= -_HIT_SLACK) & (u <= 1.0 + _HIT_SLACK)
                 & (columns[None, :] != last[low:high, None]))
        s = xp.where(valid, s, xp.inf)
        nearest = xp.argmin(s, axis=1)
        value = xp.take_along_axis(s, nearest[:, None], axis=1)[:, 0]
        distance[low:high] = value
        index[low:high] = xp.where(xp.isfinite(value), nearest, -1)
    return distance, index


def _receive(xp, histogram, centres, radii, origin, direction, energy, time, travel, sound_speed, attenuation,
             time_bin):
    """Add E l / (c pi R^2) of every chord of the ray paths [0, travel] through the receivers to the flat histogram
    (receivers x bins) at the chord midpoint's time bin (bins past the end dropped), chunked."""
    n, count = origin.shape[0], centres.shape[0]
    n_bins = histogram.size // count
    rows = max(1, CHUNK_VALUES // max(count, 1))
    area = math.pi * radii * radii
    receiver = xp.arange(count)
    for low in range(0, n, rows):
        high = min(n, low + rows)
        offset_x = centres[None, :, 0] - origin[low:high, 0:1]
        offset_y = centres[None, :, 1] - origin[low:high, 1:2]
        along = offset_x * direction[low:high, 0:1] + offset_y * direction[low:high, 1:2]
        across = offset_x * offset_x + offset_y * offset_y - along * along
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
                  / (sound_speed * area[column]))
        flat = receiver[column] * n_bins + bins
        histogram += xp.bincount(flat[kept], weights=weight[kept], minlength=histogram.size)


def _expose(xp, grid, grid_origin, cell, origin, direction, energy, travel, ray_weight, sound_speed, attenuation):
    """Add E ds / (c cell^2) x ray_weight of samples every <= cell / 2 along the field rays' paths [0, travel] to the
    flat exposure grid (nx x ny, row-major in x), chunked by sample count."""
    x0, y0, nx, ny = grid_origin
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
        x = origin[ray_index, 0] + distance * direction[ray_index, 0]
        y = origin[ray_index, 1] + distance * direction[ray_index, 1]
        column = xp.floor((x - x0) / cell).astype(xp.int64)
        row = xp.floor((y - y0) / cell).astype(xp.int64)
        inside = (column >= 0) & (column < nx) & (row >= 0) & (row < ny)
        weight = (energy[ray_index] * ray_weight[ray_index] * xp.exp(-attenuation * distance) * step
                  / (sound_speed * cell * cell))
        grid += xp.bincount((column * ny + row)[inside], weights=weight[inside], minlength=grid.size)
        low = high


def _sum(xp, values):
    return xp.sum(values) if values.size else xp.zeros((), dtype=xp.float64)


def trace(xp, walls, sources, centres, radii, *, sound_speed, attenuation, duration, time_bin, max_reflections,
          energy_cutoff, seed, field=None) -> TraceResult:
    """Ray trace (module header) on xp. sources: [(point (2,), energy [J/m], n_rays)]; centres (r, 2), radii (r,)
    host receivers; field: None or (x0, y0, nx, ny, cell, rays per source) of the exposure grid (every
    n_rays // rays-th ray samples it, weighted by the inverse fraction)."""
    if not (sound_speed > 0.0 and duration > 0.0 and time_bin > 0.0):
        raise ValueError('ray trace: sound_speed, duration and time_bin must be > 0')
    n_bins = int(math.ceil(duration / time_bin - 1e-9))
    wall_start = xp.asarray(walls.start)
    wall_edge = xp.asarray(walls.end - walls.start)
    wall_normal = xp.asarray(walls.normal)
    wall_absorption = xp.asarray(walls.absorption)
    wall_scattering = xp.asarray(walls.scattering)
    wall_open = xp.asarray(walls.open)
    diffuse = bool(np.any(walls.scattering > 0.0))
    count = int(np.asarray(centres).shape[0])
    centres_xp = xp.asarray(np.asarray(centres, dtype=np.float64).reshape(-1, 2))
    radii_xp = xp.asarray(np.asarray(radii, dtype=np.float64).reshape(-1))
    histogram = xp.zeros(max(count, 1) * n_bins, dtype=xp.float64)
    origins, directions, energies, field_weights = [], [], [], []
    emitted = 0.0
    for point, energy, n_rays in sources:
        n_rays = int(n_rays)
        if n_rays < 1 or not energy > 0.0:
            raise ValueError(f'ray trace: a source needs n_rays >= 1 and energy > 0, got {n_rays}, {energy!r}')
        angle = 2.0 * math.pi * (np.arange(n_rays) + 0.5) / n_rays
        origins.append(np.broadcast_to(np.asarray(point, dtype=np.float64).reshape(1, 2), (n_rays, 2)))
        directions.append(np.column_stack([np.cos(angle), np.sin(angle)]))
        energies.append(np.full(n_rays, float(energy) / n_rays))
        weight = np.zeros(n_rays)
        if field is not None and field[5] > 0:
            stride = max(1, n_rays // int(field[5]))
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
    grid = None
    if field is not None:
        grid = xp.zeros(int(field[2]) * int(field[3]), dtype=xp.float64)
    rng = xp.random.RandomState(int(seed)) if diffuse else None
    ledger = {name: xp.zeros((), dtype=xp.float64) for name in
              ('wall_absorbed', 'air_absorbed', 'escaped', 'leaked', 'remaining', 'dropped')}
    n_hits = n_leaked = n_diffuse = 0
    iterations = 0
    for bounce in range(int(max_reflections) + 1):
        if energy.size == 0:
            break
        iterations += 1
        hit_distance, wall = _nearest_wall(xp, wall_start, wall_edge, origin, direction, last)
        left = (duration - time) * sound_speed
        travel = xp.minimum(hit_distance, left)
        if count:
            _receive(xp, histogram, centres_xp, radii_xp, origin, direction, energy, time, travel, sound_speed,
                     attenuation, time_bin)
        if grid is not None:
            sampled = xp.nonzero(field_weight > 0.0)[0]
            if sampled.size:
                _expose(xp, grid, field[:4], field[4], origin[sampled], direction[sampled], energy[sampled],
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
        along = xp.sum(direction * normal, axis=1)
        direction = direction - 2.0 * along[:, None] * normal
        if diffuse:
            scatter = rng.random_sample(energy.size) < wall_scattering[wall]
            n_diffuse += int(xp.count_nonzero(scatter))
            back = -xp.sign(along)[:, None] * normal          # the incoming side
            sine = 2.0 * rng.random_sample(energy.size) - 1.0
            cosine = xp.sqrt(1.0 - sine * sine)
            tangent = xp.stack([-back[:, 1], back[:, 0]], axis=1)
            lambert = cosine[:, None] * back + sine[:, None] * tangent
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
    histogram_host = to_host(histogram)
    exposure = None if grid is None else to_host(grid).reshape(int(field[2]), int(field[3]))
    counters = {'rays': int(sum(int(source[2]) for source in sources)), 'wall_hits': n_hits,
                'diffuse_reflections': n_diffuse, 'leaked_rays': n_leaked, 'iterations': iterations}
    return TraceResult(histogram=histogram_host.reshape(max(count, 1), n_bins)[:count], exposure=exposure,
                       ledger=ledger, counters=counters)
