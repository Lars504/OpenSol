"""TetrahedronDomain: the Domain of a 'tetrahedra' mesh: TetrahedronMesh + per-element MaterialGrid
(shape (n_elements,)) on the run backend, plus the uniform sample lattice over the window that the Session's 3D reads
(cut planes, volumes, cut positions) sample fields on, finer points of single cut planes for pictures (cut_points) and
the points of lines (line_points). Tensor-only accessors (cell_widths, physical_window, ...) do not
exist here: physics using them are refused by PhysicsType.grids."""
import hashlib
import math

import numpy as np

from ..core import host_memory
from ..core.constants import DTYPE, TETRAHEDRON_MESH
from ..core.material_grid import MaterialGrid
from ..core.metric import CARTESIAN
from .sampling3d import PointLocator3D, upper_side

SAMPLES_PER_LONGEST_SIDE = 96   # sample lattice of the Session's 3D reads: points along the longest window side
_MIN_SAMPLES = 8                # ... at least this many along every axis
LOCATE_CACHE_POINTS = SAMPLES_PER_LONGEST_SIDE ** 3   # located points kept per domain (one full lattice, ~28 MB)
# finer cut planes (cut_points): points located and sampled at a time, bytes kept per point (coordinates, element,
# reference coordinates), bytes per point of a chunk while it is located and sampled (measured, quadratic edge elements)
CUT_CHUNK_POINTS = 1 << 16
CUT_KEPT_BYTES = 56
CUT_WORK_BYTES = 2800
LINE_SAMPLES = 4000             # line_points: largest number along one line (as profiles of tensor grids)
_LINES_KEPT = 64                # ... lines kept per domain, each at most LINE_SAMPLES x CUT_KEPT_BYTES
_CUT_MEMORY_SHARE = 0.25        # of the available host memory: the kept planes together


class CutTooFine(ValueError):
    """More picture points on a cut plane than the host memory takes."""


def cut_sample_counts(sizes, samples=SAMPLES_PER_LONGEST_SIDE) -> tuple:
    """Uniform sample points per axis of a window of `sizes` [m] with `samples` along its longest side."""
    longest = max(sizes)
    return tuple(max(_MIN_SAMPLES, int(round(samples * side / longest))) for side in sizes)


def cut_plane_bytes(points) -> int:
    """Host bytes at the peak of cut planes of `points` picture points together: what stays, one field's values and
    double-precision work, one chunk's location and sampling."""
    return (CUT_KEPT_BYTES + 12) * points + CUT_WORK_BYTES * min(points, CUT_CHUNK_POINTS)


def line_curve_bytes(lines) -> int:
    """Host bytes of `lines` line curves at LINE_SAMPLES points: the kept points of line_points and one stored profile
    (distance, value and three coordinates per point, float64)."""
    return lines * LINE_SAMPLES * (CUT_KEPT_BYTES + 5 * 8)


class TetrahedronDomain:
    """Tetrahedron mesh + MaterialGrid of one value per element (decision D12 as triangles); coordinates in m from the
    window corner, the PML shell outside the window."""

    grid_kind = TETRAHEDRON_MESH   # core Domain / Domain3D: 'tensor'
    mesh_name = ''             # the model mesh it was built from (model.builder sets it)
    dimensions = 3

    def __init__(self, mesh, materials: MaterialGrid = None, *, backend: str = None):
        self.mesh = mesh
        self.materials = MaterialGrid(mesh.n_elements, backend=backend) if materials is None else materials
        if self.materials.shape != (mesh.n_elements,):
            raise ValueError(f'TetrahedronDomain: MaterialGrid shape {self.materials.shape} != ({mesh.n_elements},)')
        if backend is not None:
            self.materials.use_backend(backend)
        self.backend = self.materials.backend
        self.coordinates = CARTESIAN
        self.boundary_config = None
        x0, y0, z0, x1, y1, z1 = mesh.window
        self.size_x, self.size_y, self.size_z = float(x1 - x0), float(y1 - y0), float(z1 - z0)
        lengths = np.linalg.norm(mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]], axis=1)
        self.dx = float(lengths.min())   # smallest element edge [m]
        self.edge_range = (float(lengths.min()), float(lengths.max()))
        # float64 uniform sample centres per axis over the window [m]: field summaries, saved cuts and run comparisons
        # read fields there, so no display setting changes them (lines: line_points)
        self.sample_centres = self._centres(SAMPLES_PER_LONGEST_SIDE)
        self._coordinate_cache = {}
        self._locator = None
        self._located = {}         # points digest -> read-only (elements, reference) of locate()
        self._located_points = 0   # points held in _located
        self._identity = {}        # id(read-only points) -> (points, _located key)
        self._planes = {}          # (axis, index) -> read-only flat (p, 3) lattice plane points (sample_plane)
        self._plane_points = 0     # points held in _planes
        self._cut_planes = {}      # (axis, index, samples) -> (chunks of points, shape) of cut_points, last used last
        self._cut_located = {}     # id(chunk or points of a line) -> (that array, its elements and reference)
        self._lines = {}           # (start, end) -> (distance, points) of line_points, last used last

    def _centres(self, samples) -> tuple:
        sizes = self.size_x, self.size_y, self.size_z
        return tuple(low + (np.arange(count) + 0.5) * (side / count)
                     for low, side, count in zip(self.mesh.window[:3], sizes, cut_sample_counts(sizes, samples)))

    @property
    def xp(self):
        """Array module of the run backend (numpy or cupy)."""
        return self.backend.xp

    @property
    def n_elements(self) -> int:
        return self.mesh.n_elements

    def use_backend(self, name: str) -> None:
        """Move an array-free domain to backend name ('gpu' / 'cpu'); ValueError once material arrays exist."""
        self.materials.use_backend(name)
        self.backend = self.materials.backend
        self._coordinate_cache.clear()

    def physical_extent(self):
        """(x_min, x_max, y_min, y_max, z_min, z_max) of the window (the PML shell excluded)."""
        x0, y0, z0, x1, y1, z1 = self.mesh.window
        return float(x0), float(x1), float(y0), float(y1), float(z0), float(z1)

    def window_elements(self) -> np.ndarray:
        """Bool per element: True when its centroid lies in the window (not in the PML shell)."""
        return self.mesh.window_elements()

    def host_centroids(self, clamp_to_physical: bool = True) -> np.ndarray:
        """Float64 (n_elements, 3) element centroids; clamped: shell centroids moved just inside the window (the tensor
        PML rule: materials, masks and x / y / z expressions extruded into the shell; TetrahedronMesh.inset_centroids)."""
        return self.mesh.inset_centroids() if clamp_to_physical else self.mesh.centroids()

    def coordinate_grids(self, clamp_to_physical: bool = True):
        """Cached float32 backend (x, y, z) arrays (n_elements,) of the element centroids: the per-element analogue of
        Domain3D.coordinate_grids (field expressions of x, y, z; never write into them)."""
        key = bool(clamp_to_physical)
        grids = self._coordinate_cache.get(key)
        if grids is None:
            centroids = self.host_centroids(key)
            grids = tuple(self.xp.asarray(centroids[:, axis], dtype=DTYPE) for axis in range(3))
            self._coordinate_cache[key] = grids
        return grids

    def release_coordinate_grids(self):
        self._coordinate_cache.clear()

    def point_locator(self) -> PointLocator3D:
        """The kept PointLocator3D (the one locate() uses, built on first use) for callers locating ever-new points
        (field-line tracing): no point-set store, where locate() would hash and keep every set."""
        if self._locator is None:
            self._locator = PointLocator3D(self.mesh)
        return self._locator

    def locate(self, points) -> tuple:
        """(elements (p,) int64, -1 outside; reference coordinates (p, 3)) of points (p, 3) [m], read-only arrays
        remembered per point set (lattice planes come again for every component) up to LOCATE_CACHE_POINTS; a read-only
        array seen before (sample_plane, cut_points, line_points) is matched by identity (no hash)."""
        chunk = self._cut_located.get(id(points))
        if chunk is not None and chunk[0] is points:
            return chunk[1]
        held = self._identity.get(id(points))
        if held is not None and held[0] is points and held[1] in self._located:
            return self._located[held[1]]
        host = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        key = hashlib.blake2b(host.tobytes(), digest_size=16).digest()
        located = self._located.get(key)
        if located is None:
            located = self.point_locator().locate(host)
            for array in located:
                array.flags.writeable = False
            if len(host) <= LOCATE_CACHE_POINTS:
                if self._located_points + len(host) > LOCATE_CACHE_POINTS:
                    self._located.clear()
                    self._identity.clear()
                    self._located_points = 0
                self._located[key] = located
                self._located_points += len(host)
        if isinstance(points, np.ndarray) and not points.flags.writeable and key in self._located:
            self._identity[id(points)] = (points, key)   # the entry holds the array: its id stays unique
        return located

    def sample_points(self, axis, index) -> tuple:
        """((n_u, n_v, 3) float64 points [m] of the sample lattice plane normal to axis (0 / 1 / 2) at sample `index`,
        (u axis, v axis)) with u, v the other axes in order."""
        others = tuple(other for other in range(3) if other != axis)
        u_centres, v_centres = (self.sample_centres[other] for other in others)
        points = np.empty((len(u_centres), len(v_centres), 3))
        points[..., axis] = self.sample_centres[axis][int(index)]
        points[..., others[0]] = u_centres[:, None]
        points[..., others[1]] = v_centres[None, :]
        return points, others

    def sample_plane(self, axis, index) -> tuple:
        """(read-only flat (n_u n_v, 3) points, (n_u, n_v)) of sample_points(axis, index), kept per plane (up to one
        lattice): the same array object every read, so locate matches it without hashing."""
        key = (int(axis), int(index))
        held = self._planes.get(key)
        if held is None:
            points, _ = self.sample_points(axis, index)
            flat = points.reshape(-1, 3)
            flat.flags.writeable = False
            held = (flat, points.shape[:2])
            if self._plane_points + len(flat) > LOCATE_CACHE_POINTS:
                self._planes.clear()
                self._plane_points = 0
            self._planes[key] = held
            self._plane_points += len(flat)
        return held

    def cut_points(self, axis, index, samples) -> tuple:
        """(chunks of read-only (p, 3) points, (n_u, n_v)): the plane of sample_points(axis, index) at `samples` points
        along the longest window side, row by row (values of the chunks one after the other: reshape). For pictures
        only. The chunks are located once and kept, the least recently read planes dropped above _CUT_MEMORY_SHARE of
        the available host memory; CutTooFine when one plane alone does not fit."""
        key = (int(axis), int(index), int(samples))
        held = self._cut_planes.pop(key, None)
        if held is None:
            u_centres, v_centres = (centres for other, centres in enumerate(self._centres(samples)) if other != axis)
            shape = len(u_centres), len(v_centres)
            self._make_room(shape, samples)
            others = [other for other in range(3) if other != axis]
            rows, chunks = max(CUT_CHUNK_POINTS // shape[1], 1), []
            for start in range(0, shape[0], rows):
                part = u_centres[start:start + rows]
                chunk = np.empty((len(part) * shape[1], 3))
                chunk[:, axis] = self.sample_centres[axis][int(index)]
                chunk[:, others[0]] = np.repeat(part, shape[1])
                chunk[:, others[1]] = np.tile(v_centres, len(part))
                located = self.point_locator().locate(chunk)
                for array in (chunk, *located):
                    array.flags.writeable = False
                chunks.append((chunk, located))
            self._cut_located.update({id(chunk): (chunk, located) for chunk, located in chunks})
            held = tuple(chunk for chunk, _ in chunks), shape
        self._cut_planes[key] = held
        return held

    def line_points(self, start, end) -> tuple:
        """(distance from start [m] (n,), points (n, 3) [m]), read-only, uniform along the line start -> end: half a
        step of the sample lattice apart, closer where the window elements it meets are smaller (at least
        two points over the smallest extent of one along the line), at most LINE_SAMPLES. Located
        once and kept per line, as locate() then gives them; a point that several elements
        hold: the upper side (sampling3d.upper_side)."""
        key = tuple(float(value) for point in (start, end) for value in point)
        held = self._lines.pop(key, None)
        if held is None:
            start, end = np.array(key[:3]), np.array(key[3:])
            length = math.dist(start, end)
            spacing, samples = min(float(centres[1] - centres[0]) for centres in self.sample_centres) / 2.0, 0
            along = (end - start) / length
            while True:
                wanted = min(LINE_SAMPLES, max(2, math.ceil(length / spacing - 1e-9) + 1))
                if wanted <= samples:
                    break
                samples = wanted
                distance = np.linspace(0.0, length, samples)
                points = start + (distance / length)[:, None] * (end - start)
                elements, reference = self.point_locator().locate(points)
                met = np.unique(elements[self.mesh.in_window(points) & (elements >= 0)])
                if samples == LINE_SAMPLES or not met.size:
                    break
                extents = np.ptp(self.mesh.points[self.mesh.tets[met]] @ along, axis=1)
                spacing = min(spacing, float(extents.min()) / 2.0)
            located = upper_side(self.mesh, points, elements, reference)
            for array in (distance, points, *located):
                array.flags.writeable = False
            while len(self._lines) >= _LINES_KEPT:
                del self._cut_located[id(self._lines.pop(next(iter(self._lines)))[1])]
            self._cut_located[id(points)] = (points, located)
            held = distance, points
        self._lines[key] = held
        return held

    def _make_room(self, shape, samples):
        """Drop the least recently read planes until one of `shape` fits; CutTooFine when it does not fit alone."""
        def held_bytes():
            return CUT_KEPT_BYTES * sum(count_u * count_v for _, (count_u, count_v) in self._cut_planes.values())
        available = host_memory.available_bytes()
        if available is None:   # not known: one plane at a time
            room = 0
        else:
            room = _CUT_MEMORY_SHARE * (available + held_bytes())
            needed = cut_plane_bytes(shape[0] * shape[1])
            if needed > room:
                fits = samples
                while fits and cut_plane_bytes(shape[0] * shape[1] * (fits / samples) ** 2) > room:
                    fits = fits * 19 // 20
                raise CutTooFine(f'a cut plane of {shape[0]} x {shape[1]} points ({samples} along the longest side) '
                                 f'needs {needed / 2 ** 20:.0f} MiB, more than a quarter of the free host memory '
                                 f'({available / 2 ** 20:.0f} MiB); about {fits} points fit')
        while self._cut_planes and held_bytes() + CUT_KEPT_BYTES * shape[0] * shape[1] > room:
            chunks, _ = self._cut_planes.pop(next(iter(self._cut_planes)))
            for chunk in chunks:
                del self._cut_located[id(chunk)]
