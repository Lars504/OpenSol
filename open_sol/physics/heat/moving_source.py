"""A beam that moves over a body and heats it (feature moving_heat_source): its path in time (BeamPath), its spot
averaged over a straight piece of the path in closed form (spot_density), where it lands on a tensor mesh (CellBody) or
an element mesh (ElementBody), and MovingSource, which puts the mean heat of every step into a heat solver
(MovingSourceMixin). Host numpy; only the box of cells or the elements near the spot reach the run backend.

The heat of a step is the mean over the step, not that of one moment: a long step spreads it along the track and the
sum over the steps is right. Where the whole spot lies on the body, the shares of the cells are scaled to the exact
power; over an edge the shares count as sampled, and the rest is missed."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FREE_MESH_KINDS

GAUSSIAN, UNIFORM = 'gaussian', 'uniform'
PROFILES = (GAUSSIAN, UNIFORM)
THROUGH = 'through'   # 2D: the beam runs along z, its spot lies in the drawn plane
BEAMS = {'-x': (0, -1), '+x': (0, 1), '-y': (1, -1), '+y': (1, 1), '-z': (2, -1), '+z': (2, 1), THROUGH: None}

REACH = {GAUSSIAN: 3.0, UNIFORM: 1.0}            # of the spot radius: the Gaussian leaves 1.5e-8 of its power outside
_SAMPLES_PER_RADIUS = {GAUSSIAN: 4, UNIFORM: 16}   # inside the cells of a tensor mesh, along each axis
_POWER_SLICES = 8                                # of a step, each with the power at its middle (a power of time)
_DEEPEST = 36.0                                  # absorption depths: exp(-36) is below the rounding of the sum
_SHORT = 1e-6                                    # of the spot radius: a shorter piece is a standing spot
MIRROR_TOLERANCE = 1e-6                          # of the model size: a path this close to a mirror plane is on it
_POINT_CHUNK = 256                               # points that share one search for the surfaces above them
COARSE_SPOT = 2.0                                # elements per spot radius below which a run warns


# ---- the path ----
@dataclass(frozen=True)
class _Piece:
    start: float
    stop: float              # inf: without an end
    origin: np.ndarray       # the place at `start` [m]
    velocity: np.ndarray     # [m/s]

    def at(self, time) -> np.ndarray:
        return self.origin + (time - self.start) * self.velocity


class BeamPath:
    """Where the spot is at a time: straight pieces, and intervals in which the beam is off. Outside the pieces it is
    off as well."""

    def __init__(self, pieces, off=()):
        self.pieces = tuple(pieces)
        self.off = tuple(sorted((float(start), float(stop)) for start, stop in off if stop > start))

    @classmethod
    def line(cls, origin, velocity, start=0.0, stop=math.inf, off=()):
        return cls((_Piece(float(start), float(stop), np.asarray(origin, dtype=np.float64),
                           np.asarray(velocity, dtype=np.float64)),), off)

    @classmethod
    def table(cls, rows, off=()):
        """rows (t, x, y[, z]), t increasing; straight and at constant speed between two of them."""
        rows = np.asarray(rows, dtype=np.float64)
        return cls([_Piece(first[0], second[0], first[1:], (second[1:] - first[1:]) / (second[0] - first[0]))
                    for first, second in zip(rows[:-1], rows[1:])], off)

    @property
    def moves(self) -> bool:
        return any(np.any(piece.velocity != 0.0) for piece in self.pieces)

    def largest_speed(self) -> float:
        return max(float(np.linalg.norm(piece.velocity)) for piece in self.pieces)

    def points(self) -> np.ndarray:
        """Ends of the pieces; of a piece without an end its start."""
        return np.array([piece.at(time) for piece in self.pieces for time in (piece.start, piece.stop)
                         if math.isfinite(time)])

    def segments(self, start, stop) -> list:
        """[(time from, time to, place from, place to)] of the lit path in the step [start, stop]."""
        found = []
        for piece in self.pieces:
            low, high = max(start, piece.start), min(stop, piece.stop)
            for off_start, off_stop in self.off:
                if low < high and off_start < high and off_stop > low:
                    if off_start > low:
                        found.append((low, off_start, piece.at(low), piece.at(off_start)))
                    low = max(low, off_stop)
            if low < high:
                found.append((low, high, piece.at(low), piece.at(high)))
        return found

    def place(self, time):
        """The place at one moment, None while the beam is off."""
        if any(start <= time < stop for start, stop in self.off):
            return None
        return next((piece.at(time) for piece in self.pieces if piece.start <= time < piece.stop), None)


# ---- the spot ----
def spot_density(points, start, stop, radius, profile) -> np.ndarray:
    """Share of the power per area [1/m^2] (1D points: per length [1/m]) at lateral `points` (..., 1 or 2), averaged
    over the way of the centre from `start` to `stop` at constant speed. Gaussian: radius where the intensity is 1/e^2
    of the peak; uniform: the radius of the disc (1D: half the width of the strip)."""
    from scipy.special import erf
    planar = points.shape[-1] == 1
    way = stop - start
    length = float(np.linalg.norm(way))
    if length <= _SHORT * radius:
        square = np.sum((points - 0.5 * (start + stop)) ** 2, axis=-1)
        if profile == GAUSSIAN:
            peak = math.sqrt(2.0 / math.pi) / radius if planar else 2.0 / (math.pi * radius ** 2)
            return peak * np.exp(-2.0 * square / radius ** 2)
        return (square <= radius ** 2) / (2.0 * radius if planar else math.pi * radius ** 2)
    offset = points - start
    along = offset @ (way / length)
    aside = np.zeros(along.shape) if planar else (offset[..., 0] * way[1] - offset[..., 1] * way[0]) / length
    if profile == GAUSSIAN:
        scale = math.sqrt(2.0) / radius
        share = 0.5 * (erf(scale * along) - erf(scale * (along - length))) / length
        return share if planar else share * (scale / math.sqrt(math.pi)) * np.exp(-(scale * aside) ** 2)
    half = np.sqrt(np.maximum(radius ** 2 - aside ** 2, 0.0))
    chord = np.maximum(np.minimum(along + half, length) - np.maximum(along - half, 0.0), 0.0)
    return chord / (length * (2.0 * radius if planar else math.pi * radius ** 2))


def _distance_to_segment(points, start, stop) -> np.ndarray:
    way = stop - start
    square = float(way @ way)
    offset = points - start
    if square == 0.0:
        return np.sqrt(np.sum(offset ** 2, axis=-1))
    position = np.clip(offset @ way / square, 0.0, 1.0)
    return np.sqrt(np.sum((offset - position[..., None] * way) ** 2, axis=-1))


def _distance_between(starts, stops, start, stop) -> np.ndarray:
    """Distances of the segments starts -> stops (n, 2) from the segment start -> stop (2,), 0 where they cross."""
    def side(a, b, point):
        return (b[..., 0] - a[..., 0]) * (point[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (point[..., 0] - a[..., 0])
    crossing = ((side(start, stop, starts) * side(start, stop, stops) < 0.0)
                & (side(starts, stops, start) * side(starts, stops, stop) < 0.0))
    nearest = np.minimum(_distance_to_segment(starts, start, stop), _distance_to_segment(stops, start, stop))
    way, square = stops - starts, np.sum((stops - starts) ** 2, axis=1)
    for point in (start, stop):
        position = np.clip(np.sum((point - starts) * way, axis=1) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
        nearest = np.minimum(nearest, np.sqrt(np.sum((point - starts - position[:, None] * way) ** 2, axis=1)))
    return np.where(crossing, 0.0, nearest)


@dataclass(frozen=True)
class Spot:
    """One straight piece of a step: `power` [W], its way start -> stop across the beam and the mirror images of it."""
    power: float
    start: np.ndarray
    stop: np.ndarray
    images: tuple            # ((start, stop), ...)
    share: float             # of the beam in the drawn part where the spot lies on the body: 1/2 per plane it runs in
    radius: float
    profile: str

    @property
    def reach(self) -> float:
        return REACH[self.profile] * self.radius

    def box(self) -> tuple:
        return (np.minimum(self.start, self.stop) - self.reach, np.maximum(self.start, self.stop) + self.reach)

    def density(self, points) -> np.ndarray:
        return sum(spot_density(points, start, stop, self.radius, self.profile)
                   for start, stop in ((self.start, self.stop), *self.images))


def _union_box(spots) -> tuple:
    low, high = zip(*(spot.box() for spot in spots))
    return np.min(low, axis=0), np.max(high, axis=0)


# ---- where it lands ----
class _Body:
    """What both meshes share. lateral: the axes across the beam; planes: [(position in lateral, coordinate)] of the
    mirror planes beside it, axis: whether the lateral coordinate is a radius from 0."""

    def __init__(self, solver, beam, lateral, mirror_faces, axisymmetric):
        self.solver, self.beam, self.lateral = solver, beam, list(lateral)
        self.axisymmetric = axisymmetric
        self.mirror_faces = tuple(mirror_faces)
        self.low, self.high = self._extent()
        self.planes = [(self.lateral.index('xyz'.index(face[0])),
                        (self.high if face.endswith('hi') else self.low)['xyz'.index(face[0])])
                       for face in self.mirror_faces if 'xyz'.index(face[0]) in self.lateral]

    def _open_sides(self) -> list:
        """Per lateral axis (low, high): whether the body ends there; not at a mirror plane or the axis r = 0."""
        sides = [[True, True] for _ in self.lateral]
        for position, coordinate in self.planes:
            sides[position][int(coordinate != self.low[self.lateral[position]])] = False
        if self.axisymmetric and abs(self.low[0]) <= MIRROR_TOLERANCE * (self.high[0] - self.low[0]):
            sides[0][0] = False
        return sides


class CellBody(_Body):
    """The body on a tensor mesh: bool cells of the solve window; the heat goes into Q_ext of the cells the beam
    reaches, the first of every column without an absorption depth."""

    def __init__(self, solver, mask, beam, lateral, mirror_faces, axisymmetric):
        self.edges = [np.asarray(edges, dtype=np.float64)[window.start:window.stop + 1]
                      for edges, window in zip(solver.domain.cell_edges(), solver.system.window)]
        super().__init__(solver, beam, lateral, mirror_faces, axisymmetric)
        materials, window = solver.domain.materials, solver.system.window
        self.cells = np.asarray(to_host(mask), dtype=bool) & np.asarray(to_host(materials.k_xx[window] > 0.0))

    def _extent(self) -> tuple:
        return tuple(np.array([edges[end] for edges in self.edges]) for end in (0, -1))

    def any(self) -> bool:
        return bool(self.cells.any())

    def reaches(self, face) -> bool:
        return bool(np.take(self.cells, -1 if face.endswith('hi') else 0, axis='xyz'.index(face[0])).any())

    def deposit(self, spots, depth, notes) -> float:
        """Heat of the spots [W] into the cells; returns what was put in."""
        low, high = _union_box(spots)
        slices = [slice(None)] * len(self.edges)
        for axis, lower, upper in zip(self.lateral, low, high):
            first, last = self._cells_between(axis, lower, upper)
            if first == last:
                return 0.0
            slices[axis] = slice(first, last)
        body = self.cells[tuple(slices)]
        if self.beam is None:
            columns, shares = body, None
        else:
            body = np.moveaxis(body, self.beam[0], -1)
            if self.beam[1] < 0:
                body = body[..., ::-1]
            columns = body.any(axis=-1)
            shares = self._depth_shares(body, depth, notes)
        if not columns.any():
            return 0.0
        heat = np.zeros(columns.shape)
        for spot in spots:
            self._add_columns(spot, slices, columns, heat, notes)
        if shares is not None:
            heat = heat[..., None] * shares
            used = np.flatnonzero(heat.any(axis=tuple(range(heat.ndim - 1))))
            if not used.size:
                return 0.0
            first, last = used[0], used[-1] + 1
            heat, count = heat[..., first:last], shares.shape[-1]
            if self.beam[1] < 0:
                heat, (first, last) = heat[..., ::-1], (count - last, count - first)
            slices[self.beam[0]] = slice(first, last)
            heat = np.moveaxis(heat, -1, self.beam[0])
        index = tuple(slices)
        volume = self.solver.system.cell_area[index]
        self.solver._add_spot_heat(index, self.solver.xp.asarray(heat, dtype=np.float64) / volume)
        return float(heat.sum())

    def _cells_between(self, axis, low, high) -> tuple:
        edges = self.edges[axis]
        return (int(np.clip(np.searchsorted(edges, low, 'right') - 1, 0, edges.size - 1)),
                int(np.clip(np.searchsorted(edges, high, 'left'), 0, edges.size - 1)))

    def _depth_shares(self, body, depth, notes) -> np.ndarray:
        """Share of the beam that every cell of the columns `body` (..., along the beam) takes."""
        if depth == 0.0:
            first = np.argmax(body, axis=-1)
            return body & (np.arange(body.shape[-1]) == first[..., None])
        widths = np.diff(self.edges[self.beam[0]])[::self.beam[1]]
        inside = body * widths
        before = np.cumsum(inside, axis=-1) - inside   # way through the body to the cell
        surface = np.broadcast_to(widths, body.shape)[body & (before == 0.0)]
        if surface.size and surface.max() > depth:
            notes.coarse_depth(float(surface.max()))
        return np.exp(-before / depth) * -np.expm1(-inside / depth)

    def _add_columns(self, spot, slices, columns, heat, notes) -> None:
        """Heat [W] of one spot per column of the box `slices`, scaled to its power where it lies on the body."""
        step = spot.radius / _SAMPLES_PER_RADIUS[spot.profile]
        part, samples, areas, places = [], [], [], []
        low, high = spot.box()
        for position, axis in enumerate(self.lateral):
            first, last = self._cells_between(axis, low[position], high[position])
            if first == last:
                return
            edges = self.edges[axis][first:last + 1]
            widths = np.diff(edges)
            count = max(int(math.ceil(widths.max() / step)), 1)
            places.append(edges[:-1, None] + widths[:, None] * (np.arange(count) + 0.5) / count)   # (cells, samples)
            samples.append(count)
            areas.append(widths if not self.axisymmetric else math.pi * (edges[1:] ** 2 - edges[:-1] ** 2))
            part.append(slice(first - slices[axis].start, last - slices[axis].start))
        part = tuple(part)
        lit = columns[part]
        if self.axisymmetric:
            radius = places[0]
            points = np.stack([radius, np.zeros(radius.shape)], axis=-1)
            share = np.average(spot.density(points), axis=1, weights=radius) * areas[0]
        elif len(places) == 1:
            share = spot.density(places[0][..., None]).mean(axis=1) * areas[0]
        else:
            points = np.stack(np.meshgrid(places[0].ravel(), places[1].ravel(), indexing='ij'), axis=-1)
            density = spot.density(points).reshape(areas[0].size, samples[0], areas[1].size, samples[1])
            share = density.mean(axis=(1, 3)) * np.multiply.outer(areas[0], areas[1])
        share = np.where(lit, share, 0.0)
        centres = np.stack(np.meshgrid(*(place.mean(axis=1) for place in places), indexing='ij'), axis=-1)
        if self.axisymmetric:
            centres = np.concatenate([centres, np.zeros(centres.shape)], axis=-1)
        distance = _distance_to_segment(centres, spot.start, spot.stop)
        half = 0.5 * math.hypot(*(np.diff(self.edges[axis][slices[axis].start:slices[axis].stop + 1]).max()
                                  for axis in self.lateral))
        under = lit & (distance < spot.radius + half)
        if under.any():
            index = np.nonzero(under)
            notes.coarse_spot(max(float(np.diff(self.edges[axis])[slices[axis].start + part[position].start
                                                                 + index[position]].max())
                                  for position, axis in enumerate(self.lateral)))
        total = float(share.sum())
        inside = all((not opened[0] or low[position] >= self.low[axis]) and
                     (not opened[1] or high[position] <= self.high[axis])
                     for position, (axis, opened) in enumerate(zip(self.lateral, self._open_sides())))
        if inside and total > 0.0 and not (~lit & (distance < spot.reach + half)).any():
            share *= spot.share / total
        heat[part] += spot.power * share


class ElementBody(_Body):
    """The body on triangles / tetrahedra: bool per element. Without an absorption depth the heat is a flux through the
    first surface the beam meets, as a nodal load; with one (or a beam along z in 2D) an element mean in Q_ext. The way
    through the body is measured between its straight facets, once per element and facet, when the spot first comes
    near."""

    def __init__(self, solver, mask, beam, lateral, mirror_faces, axisymmetric):
        self.mesh = solver.domain.mesh
        super().__init__(solver, beam, lateral, mirror_faces, axisymmetric)
        tensor = solver._coefficient_tensor(solver.domain.materials)
        conducts = (np.einsum('mii->mi', tensor) > 0.0).any(axis=1)
        self.elements = solver.element_mask(mask) & solver.system.window_elements & conducts
        self._tetrahedra = self.mesh.points.shape[1] == 3
        self._corners = self.mesh.tets if self._tetrahedra else self.mesh.triangles
        self._facets = self.mesh.faces if self._tetrahedra else self.mesh.edges
        self._tolerance = MIRROR_TOLERANCE * float(np.max(self.high - self.low))
        self._find_outline()
        self._near = None        # of the body elements: index, lateral box, corners, measure, depth of the samples
        self._surface = None     # per lit facet and point of its rule: way through the body below it (0: shadowed)

    def _extent(self) -> tuple:
        window = np.asarray(self.mesh.window, dtype=np.float64)
        half = window.size // 2
        return window[:half], window[half:]

    def any(self) -> bool:
        return bool(self.elements.any())

    def reaches(self, face) -> bool:
        sides = self.solver._facet_elements()[self.solver._face_entities(face)]
        return bool(((sides >= 0) & self.elements[np.maximum(sides, 0)]).any())

    # ---- the surface ----
    def _find_outline(self) -> None:
        """Facets of the body's surface; those the beam enters or leaves by (the sides along it do neither); the rim of
        the lit surface across the beam."""
        sides = self.solver._facet_elements().astype(np.int64)
        member = (sides >= 0) & self.elements[np.maximum(sides, 0)]
        outline = np.flatnonzero(member[:, 0] != member[:, 1])
        corners = self.mesh.points[self._facets[outline]]                       # (f, d, d)
        if self.beam is None:
            self._set_rim(corners[:, :, self.lateral])
            return
        owner = np.where(member[outline, 0], sides[outline, 0], sides[outline, 1])
        if self._tetrahedra:
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        else:
            along = corners[:, 1] - corners[:, 0]
            normals = np.stack([along[:, 1], -along[:, 0]], axis=1)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        inner = self.mesh.points[self._corners[owner]].mean(axis=1)
        normals *= np.where(np.einsum('fd,fd->f', normals, inner - corners[:, 0]) > 0.0, -1.0, 1.0)[:, None]
        slope = -self.beam[1] * normals[:, self.beam[0]]                        # > 0: the beam enters
        crossed = np.abs(slope) > 1e-9
        self._crossed_corners = corners[crossed][:, :, self.lateral]
        self._crossed_ways = self.beam[1] * corners[crossed][:, :, self.beam[0]]
        self._enters = np.where(slope[crossed] > 0.0, 1.0, -1.0)
        self._facet_size = float(np.median(np.ptp(self._crossed_corners, axis=1).max(axis=1))) if crossed.any() else 0.0
        lit = slope > 1e-9
        self.lit, self._lit_slope = outline[lit], slope[lit]                    # outline is sorted
        lit_corners = corners[lit][:, :, self.lateral]
        self._lit_low, self._lit_high = lit_corners.min(axis=1), lit_corners.max(axis=1)
        if self._tetrahedra:
            self._set_rim(np.concatenate([lit_corners[:, pair] for pair in ([0, 1], [0, 2], [1, 2])]))
        else:
            self._set_rim(lit_corners.reshape(-1, 1, 1))

    def _set_rim(self, pieces) -> None:
        """The pieces (n, 1 or 2 points, lateral) that bound the lit surface seen along the beam: those that occur once
        and do not lie on a mirror plane or the axis."""
        keys = np.round(pieces / self._tolerance).astype(np.int64)
        if keys.shape[1] == 2:
            swap = (keys[:, 0, 0] > keys[:, 1, 0]) | ((keys[:, 0, 0] == keys[:, 1, 0])
                                                      & (keys[:, 0, 1] > keys[:, 1, 1]))
            keys[swap] = keys[swap][:, ::-1]
        _, first, counts = np.unique(keys.reshape(len(keys), -1), axis=0, return_index=True, return_counts=True)
        rim = pieces[first[counts == 1]]
        planes = list(self.planes)
        if not self._open_sides()[0][0] and self.axisymmetric:
            planes.append((0, self.low[0]))
        for position, coordinate in planes:
            rim = rim[~(np.abs(rim[:, :, position] - coordinate) <= self._tolerance).all(axis=1)]
        self._rim = rim

    def _lies_on_body(self, spot, total) -> bool:
        """Whether the whole spot falls on the lit surface: no rim within its reach, and it is there at all."""
        if not total > 0.5 * spot.share * self._unit:
            return False
        if not len(self._rim):
            return True
        if self._rim.shape[1] == 2:
            distance = _distance_between(self._rim[:, 0], self._rim[:, 1], spot.start, spot.stop)
        else:
            points = self._rim[:, 0]
            if self.axisymmetric:
                points = np.concatenate([points, np.zeros(points.shape)], axis=1)
            distance = _distance_to_segment(points, spot.start, spot.stop)
        return bool(distance.min() >= spot.reach)

    @property
    def _unit(self) -> float:
        """The system's loads of a ring are per radian."""
        return 0.5 / math.pi if self.axisymmetric else 1.0

    def _across(self, points) -> np.ndarray:
        """Lateral coordinates of points (..., d); of a ring its radius as a point of the plane across the axis."""
        points = points[..., self.lateral]
        return np.concatenate([points, np.zeros(points.shape)], axis=-1) if self.axisymmetric else points

    def _through_body(self, points, tolerance) -> tuple:
        """(way through the body from its surface to each point (n, d), surfaces the beam enters before it, way through
        the whole body on its line)."""
        count, lateral = len(points), points[:, self.lateral]
        shift = 1e-7 * self._facet_size * np.array([0.7548776662, 0.5698402910])[:lateral.shape[1]]
        lateral = lateral + shift                                # off the edges that two facets share
        ways = self.beam[1] * points[:, self.beam[0]]
        before, entered, whole = np.zeros(count), np.zeros(count, dtype=np.int64), np.zeros(count)
        cell = 4.0 * max(self._facet_size, self._tolerance)
        order = np.lexsort(np.floor(lateral / cell).T)
        facet_low, facet_high = self._crossed_corners.min(axis=1), self._crossed_corners.max(axis=1)
        for start in range(0, count, _POINT_CHUNK):
            chosen = order[start:start + _POINT_CHUNK]
            places = lateral[chosen]
            near = np.flatnonzero((facet_low <= places.max(axis=0)).all(axis=1)
                                  & (facet_high >= places.min(axis=0)).all(axis=1))
            corners, heights = self._crossed_corners[near], self._crossed_ways[near]
            first = corners[:, 0]
            if lateral.shape[1] == 1:
                second = (places[:, None, 0] - first[None, :, 0]) / (corners[:, 1, 0] - first[:, 0])[None]
                hit = (second >= 0.0) & (second <= 1.0)
                height = heights[:, 0] + second * (heights[:, 1] - heights[:, 0])
            else:
                a, b = corners[:, 1] - first, corners[:, 2] - first
                area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                x, y = (places[:, None, axis] - first[None, :, axis] for axis in (0, 1))
                second = (x * b[:, 1] - y * b[:, 0]) / area
                third = (a[:, 0] * y - a[:, 1] * x) / area
                hit = (second >= 0.0) & (third >= 0.0) & (second + third <= 1.0)
                height = (heights[:, 0] + second * (heights[:, 1] - heights[:, 0])
                          + third * (heights[:, 2] - heights[:, 0]))
            sign, way = self._enters[near], ways[chosen][:, None]
            above = hit & (height < way - tolerance)
            before[chosen] = np.sum(np.where(above, sign * (way - height), 0.0), axis=1)
            entered[chosen] = np.sum(above & (sign > 0.0), axis=1)
            whole[chosen] = -np.sum(np.where(hit, sign * height, 0.0), axis=1)
        return before, entered, whole

    def _depth_below(self, points, facets) -> np.ndarray:
        """Way through the whole body below the points (k, q, d) of lit facets, 0 where another part shadows them."""
        if self._surface is None:
            self._surface = np.full((self.lit.size, points.shape[1]), np.nan)
        rows = np.searchsorted(self.lit, facets)
        new = np.isnan(self._surface[rows, 0])
        if new.any():
            _, entered, whole = self._through_body(points[new].reshape(-1, points.shape[2]), 1e-3 * self._facet_size)
            self._surface[rows[new]] = np.where(entered == 0, whole, 0.0).reshape(-1, points.shape[1])
        return self._surface[rows]

    # ---- the heat ----
    def deposit(self, spots, depth, notes) -> float:
        """Heat of the spots [W] as a nodal load or in Q_ext; returns what was put in."""
        nodal = None
        low, high = _union_box(spots)
        if self.beam is None or depth > 0.0:
            index, points, rule, measure, before = self._elements_near(low, high, depth)
            if not index.size:
                return 0.0
            places = self._across(points)
            decay = 1.0 if self.beam is None else np.exp(-before / depth) / depth
            heat = np.zeros(index.size)                                        # [W] per element (ring: per radian)
        for spot in spots:
            if self.beam is None:
                shares = (spot.density(places) @ rule) * measure
                total = reached = float(shares.sum())
            else:
                facets = self._lit_near(spot)
                if not facets.size:
                    continue
                weights = self._facet_shares(spot, facets, 0.0)
                total = float(weights[1].sum())
                reached = total if depth == 0.0 else float(self._facet_shares(spot, facets, depth)[1].sum())
                notes.coarse_spot(self._largest_near(spot))
            if not reached > 0.0:
                continue
            factor = spot.share * self._unit / total if self._lies_on_body(spot, total) else 1.0
            if self.beam is not None and depth == 0.0:
                ids, values = weights
                size = self.solver.system.values.size
                added = np.bincount(ids.ravel(), (spot.power * factor * values).ravel(), minlength=size)
                nodal = added if nodal is None else nodal + added
                continue
            if self.beam is not None:
                shares = ((spot.density(places) * decay) @ rule) * measure
                if not shares.any():
                    raise RuntimeError(f"heat '{self.solver.name}': the elements below the spot are too coarse to hold "
                                       f'its heat over the absorption depth {depth:g} m: refine the surface or set the '
                                       'absorption depth to 0')
                factor *= reached / float(shares.sum())
            heat += spot.power * factor * shares
        if nodal is not None:
            self.solver._add_spot_load(nodal)
            return float(nodal.sum()) / self._unit
        if self.beam is not None and depth == 0.0:
            return 0.0
        used = np.flatnonzero(heat)
        if not used.size:
            return 0.0
        dense = heat / measure
        corners = points[dense > 0.1 * dense.max()]
        size = 1.5 * float(np.ptp(corners, axis=1).max())   # the samples span about 2/3 of an element
        if self.beam is None:
            notes.coarse_spot(size)
        elif size > depth:
            notes.coarse_depth(size)
        self.solver._add_spot_heat(self.solver.xp.asarray(index[used]),
                                   self.solver.xp.asarray(heat[used] / measure[used]))
        return float(heat.sum()) / self._unit

    def _lit_near(self, spot) -> np.ndarray:
        low, high = spot.box()
        count = len(self.lateral)
        return self.lit[((self._lit_low <= high[:count]) & (self._lit_high >= low[:count])).all(axis=1)]

    def _largest_near(self, spot) -> float:
        """Largest lit facet under the spot itself."""
        places = self._across_lateral(0.5 * (self._lit_low + self._lit_high))
        size = (self._lit_high - self._lit_low).max(axis=1)
        under = _distance_to_segment(places, spot.start, spot.stop) < spot.radius + 0.5 * size
        return float(size[under].max(initial=0.0))

    def _across_lateral(self, places) -> np.ndarray:
        return np.concatenate([places, np.zeros(places.shape)], axis=-1) if self.axisymmetric else places

    def _facet_shares(self, spot, facets, depth) -> tuple:
        """(dofs, loads) of the spot's share of the power on lit facets (k, n); depth > 0: what the body keeps of it."""
        def flux(points, chosen):
            below = self._depth_below(points, chosen)
            kept = below > 0.0 if depth == 0.0 else -np.expm1(-np.maximum(below, 0.0) / depth)
            slope = self._lit_slope[np.searchsorted(self.lit, chosen)]
            return spot.density(self._across(points)) * slope[:, None] * kept
        return self.solver._entity_weights(facets, flux)

    def _elements_near(self, low, high, depth) -> tuple:
        """(elements, samples (k, q, d), rule weights of a mean (q,), measure as the system integrates it, way through
        the body to each sample) of the body elements under the box that the beam reaches."""
        from ...fem.elements import barycentric
        from ...fem.elements3d import barycentric_3d
        from ...fem.quadrature import triangle_rule
        from ...fem.quadrature3d import tetrahedron_rule
        rule = tetrahedron_rule(4) if self._tetrahedra else triangle_rule(6)
        bary = (barycentric_3d if self._tetrahedra else barycentric)(rule.points)
        if self._near is None:
            index = np.flatnonzero(self.elements)
            corners = self.mesh.points[self._corners[index]]
            places = corners[:, :, self.lateral]
            self._near = {'index': index, 'low': places.min(axis=1), 'high': places.max(axis=1),
                          'measure': self._measures()[index],
                          'depth': None if self.beam is None else np.full((index.size, len(bary)), np.nan)}
        near, count = self._near, len(self.lateral)
        found = ((near['low'] <= high[:count]) & (near['high'] >= low[:count])).all(axis=1)
        if depth > 0.0 and near['depth'] is not None:
            found &= ~(near['depth'][:, 0] > _DEEPEST * depth + self._facet_size)
        rows = np.flatnonzero(found)
        index = near['index'][rows]
        points = np.einsum('qn,knd->kqd', bary, self.mesh.points[self._corners[index]])
        weights = rule.weights / rule.weights.sum()
        before = None
        if near['depth'] is not None and rows.size:
            new = np.isnan(near['depth'][rows, 0])
            if new.any():
                near['depth'][rows[new]] = self._through_body(points[new].reshape(-1, points.shape[2]),
                                                              0.0)[0].reshape(-1, len(bary))
            before = near['depth'][rows]
        return index, points, weights, near['measure'][rows], before

    def _measures(self) -> np.ndarray:
        """Area or volume per element [m^2, m^3]; a ring: int r dA."""
        if self._tetrahedra:
            return self.mesh.volumes()
        from ...fem.assembly import element_areas
        from ...fem.dofs import lagrange_dofs
        return element_areas(lagrange_dofs(self.mesh, 0), self.axisymmetric)


# ---- the source ----
class MovingSource:
    """Runtime object of a moving_heat_source: `settings` (see set), a body mask of the solver's mesh, the record of
    the heat of every step. power_at(t) -> W of a power of time, else None."""

    def __init__(self, solver, name, mask, beam, mirror_faces, settings, power_at=None):
        self.solver, self.name, self.mask, self.beam = solver, name, mask, BEAMS[beam]
        self.mirror_faces, self.power_at = tuple(mirror_faces), power_at
        self.label = f"heat '{solver.name}', moving_heat_source '{name}'"
        self.body = None
        self.records = []     # per step (its end, mean power in the whole model, heat so far, missed so far)
        self._told = set()
        self.set(**settings)

    def set(self, path, power, absorptivity, radius, profile, depth) -> None:
        """New values for the next step; power [W; planar 2D W/m] of a power of time: that at the step start."""
        self.path, self.power, self.absorptivity = path, power, absorptivity
        self.radius, self.profile, self.depth = radius, profile, depth

    def clear(self) -> None:
        self.records, self._told = [], set()

    # ---- notes of a run, each once ----
    def coarse_spot(self, size) -> None:
        if size * COARSE_SPOT > 1.25 * self.radius:   # triangles of a mesh of size h reach 1.2 h
            self._tell('spot', f'the spot radius {self.radius:.3g} m has only {self.radius / size:.2g} elements (largest '
                               f'below the spot: {size:.3g} m). The heat put in is right, the temperature under the '
                               f'spot is too low: refine the track to {self.radius / COARSE_SPOT:.3g} m or finer')

    def coarse_depth(self, size) -> None:
        self._tell('depth', f'the absorption depth {self.depth:.3g} m is smaller than the elements at the surface '
                            f'({size:.3g} m): most of the heat goes into the first layer of elements. Refine the '
                            'surface, or set the absorption depth to 0 (heat at the surface)')

    def _tell(self, key, text) -> None:
        if key not in self._told:
            self._told.add(key)
            self.solver.runtime_warnings.append(f'{self.label}: {text}')

    # ---- a step ----
    def _build_body(self) -> None:
        solver = self.solver
        axisymmetric = bool(getattr(solver.system, 'axisymmetric', False))
        dimensions = 3 if getattr(solver.system, 'dimensions', 2) == 3 or (
            solver.domain.grid_kind in FREE_MESH_KINDS and solver.domain.mesh.points.shape[1] == 3) else 2
        lateral = [axis for axis in range(dimensions) if self.beam is None or axis != self.beam[0]]
        kind = ElementBody if solver.domain.grid_kind in FREE_MESH_KINDS else CellBody
        self.body = kind(solver, self.mask, self.beam, lateral, self.mirror_faces, axisymmetric)
        self.mask = None
        if not self.body.any():
            raise ValueError(f'{self.label}: no selected element conducts heat: select the body the beam hits')
        self._unfolded = 2.0 ** sum(self.body.reaches(face) for face in self.mirror_faces)

    def _spot(self, power, start, stop) -> Spot:
        """The piece across the beam with its mirror images."""
        body = self.body
        start, stop = (np.array([place[axis] for axis in body.lateral], dtype=np.float64) for place in (start, stop))
        if body.axisymmetric:   # a standing spot on the axis
            start = stop = np.zeros(2)
        ways, share = [(start, stop)], 1.0
        size = MIRROR_TOLERANCE * float(np.max(body.high - body.low))
        for position, coordinate in body.planes:
            outward = 1.0 if coordinate == body.high[body.lateral[position]] else -1.0
            beyond = [outward * (place[position] - coordinate) for place in (start, stop)]
            if max(beyond) > size:
                raise ValueError(f'{self.label}: the beam leaves the drawn part through a mirror plane, where its image '
                                 'comes the other way: keep the path inside the drawn part or on the plane')
            if min(beyond) >= -size:
                share *= 0.5
                continue
            mirrored = []
            for way in ways:
                image = [place.copy() for place in way]
                for place in image:
                    place[position] = 2.0 * coordinate - place[position]
                mirrored.append(tuple(image))
            ways += mirrored
        return Spot(power, start, stop, tuple(ways[1:]), share, self.radius, self.profile)

    def heat(self, time, time_step) -> None:
        """The mean heat over [time, time + time_step], or with an endless step that of the moment, into the solver."""
        if self.body is None:
            self._build_body()
        spots, aimed = [], 0.0
        if math.isfinite(time_step):
            for start, stop, place, end in self.path.segments(time, time + time_step):
                count = 1 if self.power_at is None else max(
                    math.ceil(_POWER_SLICES * (stop - start) / time_step - 1e-9), 1)
                for part in range(count):
                    low, high = part / count, (part + 1) / count
                    power = self._power(start + 0.5 * (low + high) * (stop - start))
                    share = (stop - start) / count / time_step
                    spots.append(self._spot(power * share, place + low * (end - place), place + high * (end - place)))
                    travel = (stop - start) * self.path.largest_speed()
                if time_step > 1.01 * self.solver.time_step and travel > self.radius:
                    self._tell('step', f'a step of {time_step:.3g} s moves the spot by {travel / self.radius:.3g} spot '
                                       'radii: the heat put in is right but smeared along the track, and the '
                                       'temperature under the spot too low')
        else:
            place = self.path.place(time)
            if place is not None:
                spots.append(self._spot(self._power(time), place, place))
        spots = [spot for spot in spots if spot.power > 0.0]
        absorbed = 0.0
        if spots:
            absorbed = self.body.deposit(spots, self.depth, self) * self._unfolded
            # beams of the whole model: an image is one of its own unless the path runs in the plane
            aimed = sum(spot.power * spot.share for spot in spots) * self._unfolded
        if math.isfinite(time_step):
            _, _, energy, missed = self.records[-1] if self.records else (0.0, 0.0, 0.0, 0.0)
            self.records.append((time + time_step, absorbed, energy + absorbed * time_step,
                                 missed + (aimed - absorbed) * time_step))
        else:
            self.records = [(time, absorbed, 0.0, 0.0)]

    def _power(self, time) -> float:
        power = self.power if self.power_at is None else self.power_at(time)
        if not power >= 0.0:
            raise ValueError(f'{self.label}: the power is {power:g} at t = {time:.6g} s; it must be >= 0')
        return self.absorptivity * power


class MovingSourceMixin:
    """The moving sources of a heat solver. Their heat is part of Q_ext (_add_spot_heat) until the next step takes it
    away again, exactly where nothing else wrote there; on element meshes a flux at the surface is a nodal load."""

    def _init_moving_sources(self) -> None:
        self.moving_sources = []
        self._spot_heat = []      # (index into the applied source, values before, values written, heat added)
        self._spot_load = None    # nodal load [W; planar 2D per m; ring: per radian], full numbering

    def add_moving_source(self, source) -> None:
        self.moving_sources.append(source)

    def _source_array(self):
        """The applied heat source [W/m^3] that the solve reads."""
        raise NotImplementedError

    def _take_spot_heat(self) -> None:
        applied, xp = self._source_array(), self.xp
        for index, before, written, added in reversed(self._spot_heat):
            present = applied[index]
            applied[index] = xp.where(present == written, before, present - added)
        self._spot_heat, self._spot_load = [], None

    def _add_spot_heat(self, index, density) -> None:
        applied = self._source_array()
        before, added = applied[index].copy(), density.astype(DTYPE)
        written = before + added
        applied[index] = written
        self._spot_heat.append((index, before, written, added))

    def _add_spot_load(self, nodal) -> None:
        self._spot_load = nodal if self._spot_load is None else self._spot_load + nodal

    def _move_sources(self, time, time_step) -> None:
        """The heat of every beam for the step; none in the steady state that a run in time starts from."""
        if not self.moving_sources:
            return
        self._take_spot_heat()
        if self.starts_steady and not math.isfinite(time_step):
            return
        for source in self.moving_sources:
            source.heat(time, time_step)

    def _clear_moving_sources(self) -> None:
        self._take_spot_heat()
        for source in self.moving_sources:
            source.clear()

    def _moving_source_counts(self) -> list:
        return [(len(source.records), set(source._told)) for source in self.moving_sources]

    def _rewind_moving_sources(self, counts) -> None:
        for source, (count, told) in zip(self.moving_sources, counts):
            del source.records[count:]
            source._told = set(told)   # a step that is taken again says its notes again
