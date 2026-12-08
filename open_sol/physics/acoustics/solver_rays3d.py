"""ray_acoustics_3d on a tetrahedron mesh (RayAcousticsPhysics3D): 3D geometrical room acoustics by energy ray tracing
(ray_trace3d.py) in the fluid elements, walls on their boundary faces (obstacle surfaces, the window faces, thin walls);
impulse sources, spherical receivers (time-binned energy-density impulse responses), the room energy decay with its
Sabine / Eyring references, an exposure map; one trace per stationary solve on the Domain's xp."""
import math
import time

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, TETRAHEDRON_MESH
from ...core.solver_base import PhysicsSolver
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.renderer3d import LagrangeSampleRenderer
from .ray_trace3d import build_grid, mesh_walls_3d, trace_3d
from .solver_rays import FIELD_INFOS, STATE_NAMES, RayReceiver, _check_fraction

_LEVEL_FLOOR_DB = -100.0
_SIXTY_DB = 6.0 * math.log(10.0)   # energy decay exponent of 60 dB


class RayReceiver3D(RayReceiver):
    """One spherical receiver (solver_rays.RayReceiver with a 3D centre)."""

    def __init__(self, point, radius, label):
        super().__init__(np.zeros(2), radius, label)
        self.point = np.asarray(point, dtype=np.float64).reshape(3)


class EnergyDecayRecord:
    """The room energy of the last trace (ray_trace3d header) and the room's Sabine / Eyring references."""

    def __init__(self, label):
        self.label = label
        self.room_energy = None    # host float64 (bins,) [J]
        self.time_bin = None
        self.room = None           # {volume, surface_area, mean_absorption, air_attenuation, sound_speed}

    def result(self) -> dict:
        """'xy' result vs bin centre time [s]: room_energy [J], energy_density [J/m^3] (room mean), level_db (re the
        first bin); extras volume [m^3], surface_area [m^2] (thin walls twice), mean_absorption (area-weighted, open
        boundaries 1), sabine_t60 / eyring_t60 [s] (air attenuation m included: rate = c S a / (4 V) + m c, a = alpha
        resp. -ln(1 - alpha)), time_bin [s]."""
        if self.room_energy is None:
            raise ValueError(f'{self.label}: no trace yet (run a stationary study first)')
        bins = self.room_energy.size
        times = (np.arange(bins) + 0.5) * self.time_bin
        start = self.room_energy[0] if bins else 0.0
        with np.errstate(divide='ignore', invalid='ignore'):
            level = (np.maximum(10.0 * np.log10(self.room_energy / start), _LEVEL_FLOOR_DB) if start > 0.0
                     else np.full(bins, _LEVEL_FLOOR_DB))
        room = self.room
        speed, volume, surface = room['sound_speed'], room['volume'], room['surface_area']
        alpha = room['mean_absorption']
        air = room['air_attenuation'] * speed
        sabine = speed * surface * alpha / (4.0 * volume) + air
        eyring = (math.inf if alpha >= 1.0 else speed * surface * (-math.log1p(-alpha)) / (4.0 * volume)) + air
        series = {'room_energy': self.room_energy.copy(), 'energy_density': self.room_energy / volume,
                  'level_db': level}
        units = {'room_energy': 'J', 'energy_density': 'J/m^3', 'level_db': 'dB'}
        return {'kind': 'xy', 'x': times, 'x_label': 'Time', 'x_unit': 's', 'y_label': self.label, 'series': series,
                'series_units': units, 'time_bin': self.time_bin, **room,
                'sabine_t60': _SIXTY_DB / sabine if sabine > 0.0 else math.inf,
                'eyring_t60': _SIXTY_DB / eyring if eyring > 0.0 else math.inf}


class RayAcousticsPhysics3D(PhysicsSolver):
    """Energy ray tracing (ray_trace3d module header) in the fluid elements of a tetrahedron mesh: obstacles
    (non-fluid elements) and wall / open boundary features set the wall properties per mesh face, the walls and the
    acceleration grid are built at finalize; step() traces once (a stationary solve)."""

    name = 'ray_acoustics_3d'
    type_label = 'ray_acoustics_3d'
    material_schema = {}
    coordinate_grids = ('cartesian',)
    grid_kind = TETRAHEDRON_MESH

    def __init__(self, domain, *, sound_speed, air_attenuation, wall_absorption, wall_scattering, duration, time_bin,
                 rays_per_source, max_reflections, energy_cutoff, seed, surface_refinement, field_rays, field_cells):
        checks = {'sound_speed': sound_speed > 0.0, 'air_attenuation': air_attenuation >= 0.0,
                  'wall_absorption': 0.0 <= wall_absorption <= 1.0, 'wall_scattering': 0.0 <= wall_scattering <= 1.0,
                  'duration': duration > 0.0, 'time_bin': 0.0 < time_bin <= duration,
                  'rays_per_source': int(rays_per_source) >= 1, 'max_reflections': int(max_reflections) >= 0,
                  'energy_cutoff': 0.0 <= energy_cutoff < 1.0, 'surface_refinement': 0 <= int(surface_refinement) <= 3,
                  'field_rays': int(field_rays) >= 0, 'field_cells': int(field_cells) >= 1}
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"{self.type_label}: invalid setting(s) {', '.join(bad)}")
        self.sound_speed = float(sound_speed)
        self.air_attenuation = float(air_attenuation)
        self.wall_absorption = float(wall_absorption)
        self.wall_scattering = float(wall_scattering)
        self.duration = float(duration)
        self.time_bin = float(time_bin)
        self.rays_per_source = int(rays_per_source)
        self.max_reflections = int(max_reflections)
        self.energy_cutoff = float(energy_cutoff)
        self.seed = int(seed)
        self.surface_refinement = int(surface_refinement)
        self.field_rays = int(field_rays)
        self.field_cells = int(field_cells)
        self.finalize_notes = []
        self.prepare(domain)

    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        if domain.grid_kind != self.grid_kind:
            raise ValueError(f'{self._label()}: needs a {self.grid_kind} mesh, got {domain.grid_kind}')
        self.domain = domain
        self.xp = domain.xp
        self.mesh = domain.mesh
        n_elements = self.mesh.n_elements
        self.element_map = lagrange_dofs_3d(self.mesh, 0)
        self.fields = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in STATE_NAMES}
        self.solid = ~np.asarray(self.mesh.window_elements(), dtype=bool)   # non-fluid elements (obstacles; a shell)
        self.element_absorption = np.full(n_elements, self.wall_absorption)
        self.element_scattering = np.full(n_elements, self.wall_scattering)
        self.face_overrides = []     # (faces, absorption, scattering, open) in feature order
        self.sources = []            # (point (3,), energy [J])
        self.receivers = []          # RayReceiver3D
        self.decay_records = []      # EnergyDecayRecord
        self.walls = None
        self.grid = None
        self.room = None
        self.ledger = None
        self.trace_counters = {}
        self.n_traces = 0
        self.trace_seconds = 0.0

    def finalize(self) -> None:
        """The walls (ray_trace3d.mesh_walls_3d): obstacle surfaces take the obstacle's properties, the window faces
        the settings', then the wall / open_boundary features in order; thin walls where a feature selects faces
        inside the fluid; the acceleration grid and the room's volume / surface / mean absorption."""
        mesh = self.mesh
        n_faces = mesh.n_faces
        first, second = mesh.face_elements[:, 0].astype(np.int64), mesh.face_elements[:, 1].astype(np.int64)
        fluid = ~self.solid
        solid_side = np.where(fluid[first], second, first)
        has_solid = solid_side >= 0
        absorption = np.full(n_faces, self.wall_absorption)
        scattering = np.full(n_faces, self.wall_scattering)
        absorption[has_solid] = self.element_absorption[solid_side[has_solid]]
        scattering[has_solid] = self.element_scattering[solid_side[has_solid]]
        open_faces = np.zeros(n_faces, dtype=bool)
        thin = np.zeros(n_faces, dtype=bool)
        for faces, face_absorption, face_scattering, is_open in self.face_overrides:
            absorption[faces] = face_absorption
            scattering[faces] = face_scattering
            open_faces[faces] = is_open
            thin[faces] = True
        try:
            self.walls = mesh_walls_3d(mesh, fluid, absorption, scattering, open_faces, thin, self.surface_refinement)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.grid = build_grid(self.xp, self.walls)
        corners = self.walls.corners
        areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        both_fluid = fluid[first] & (second >= 0) & fluid[np.maximum(second, 0)]
        sides = np.where(both_fluid, 2.0, 1.0)
        weights = areas * sides[self.walls.face]
        alpha = np.where(self.walls.open, 1.0, self.walls.absorption)
        self.room = {'volume': float(mesh.volumes(np.flatnonzero(fluid)).sum()), 'surface_area': float(weights.sum()),
                     'mean_absorption': float(np.sum(weights * alpha) / weights.sum()),
                     'air_attenuation': self.air_attenuation, 'sound_speed': self.sound_speed}
        self.finalize_notes = [f'{self.walls.count:,} wall triangles ({int(np.count_nonzero(self.walls.open)):,} '
                               f'open), acceleration grid {" x ".join(str(size) for size in self.grid.shape)} cells '
                               f'(up to {self.grid.width} walls each), {len(self.sources)} source(s) x '
                               f'{self.rays_per_source:,} rays, {len(self.receivers)} receiver(s); room '
                               f"{self.room['volume']:.4g} m^3, {self.room['surface_area']:.4g} m^2"]

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """One ray trace from t = 0 to the duration (a stationary solve; a repeated call re-traces the same rays)."""
        if self.walls is None:
            self.finalize()
        if not self.sources:
            raise ValueError(f'{self._label()}: no source')
        self._check_inside([point for point, _ in self.sources] + [receiver.point for receiver in self.receivers])
        window = self.mesh.window
        field = None
        if self.field_rays:
            sizes = [window[3 + axis] - window[axis] for axis in range(3)]
            cell = max(sizes) / self.field_cells
            counts = [max(1, int(math.ceil(size / cell))) for size in sizes]
            field = (window[0], window[1], window[2], *counts, cell, self.field_rays)
        started = time.perf_counter()
        result = trace_3d(self.xp, self.walls, self.grid,
                          [(point, energy, self.rays_per_source) for point, energy in self.sources],
                          np.array([receiver.point for receiver in self.receivers]).reshape(-1, 3),
                          np.array([receiver.radius for receiver in self.receivers]),
                          sound_speed=self.sound_speed, attenuation=self.air_attenuation, duration=self.duration,
                          time_bin=self.time_bin, max_reflections=self.max_reflections,
                          energy_cutoff=self.energy_cutoff, seed=self.seed, field=field)
        self.trace_seconds += time.perf_counter() - started
        self.n_traces += 1
        self.ledger = result.ledger
        self.trace_counters = result.counters
        for receiver, histogram in zip(self.receivers, result.histogram):
            receiver.histogram = np.array(histogram)
            receiver.time_bin = self.time_bin
        for record in self.decay_records:
            record.room_energy = np.array(result.room_energy)
            record.time_bin = self.time_bin
            record.room = dict(self.room)
        if field is not None:
            self._show(result.exposure, field)

    def _show(self, exposure, field) -> None:
        """Exposure of the voxel holding each fluid element centroid (0 in obstacles) -> state fields."""
        x0, y0, z0, nx, ny, nz, cell, _ = field
        centroids = self.mesh.centroids()
        index = [np.clip(np.floor((centroids[:, axis] - origin) / cell).astype(np.int64), 0, count - 1)
                 for axis, (origin, count) in enumerate(((x0, nx), (y0, ny), (z0, nz)))]
        values = np.where(self.solid, 0.0, exposure[index[0], index[1], index[2]])
        peak = float(values.max()) if values.size else 0.0
        with np.errstate(divide='ignore'):
            level = (np.maximum(10.0 * np.log10(values / peak), _LEVEL_FLOOR_DB) if peak > 0.0
                     else np.full(values.size, _LEVEL_FLOOR_DB))
        for name, array in (('exposure', values), ('exposure_level', level)):
            self.xp.copyto(self.fields[name], self.xp.asarray(array, dtype=DTYPE))

    def _check_inside(self, points) -> None:
        """ValueError for a source / receiver centre outside the mesh or in a non-fluid element."""
        if not points:
            return
        element, _ = self.domain.locate(np.asarray(points, dtype=np.float64).reshape(-1, 3))
        element = np.asarray(element)
        bad = (element < 0) | self.solid[np.maximum(element, 0)]
        if np.any(bad):
            listed = ', '.join(f'({x:.4g}, {y:.4g}, {z:.4g})' for x, y, z in np.asarray(points)[bad])
            raise ValueError(f'{self._label()}: source / receiver point(s) {listed} lie outside the fluid')

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def work_counters(self) -> dict:
        counters = {'traces': self.n_traces, 'trace_seconds': self.trace_seconds,
                    'wall_triangles': 0 if self.walls is None else self.walls.count}
        counters.update(self.trace_counters)
        return counters

    def conservation_records(self):
        """ConservationSolver: ray_energy_balance of the last trace (ray_trace header): emitted = wall + air
        absorption + escaped + leaked + remaining + dropped."""
        check = 'ray_energy_balance'
        if self.ledger is None:
            return [{'check': check, 'skipped': 'not traced'}]
        ledger = dict(self.ledger)
        accounted = sum(value for name, value in ledger.items() if name != 'emitted')
        imbalance = ledger['emitted'] - accounted
        ledger['imbalance'] = imbalance
        return [{'check': check, 'residual': abs(imbalance) / ledger['emitted'], 'label': 'last trace',
                 'terms': ledger,
                 'note': 'J; exact up to round-off; leaked = rays that left the walls through a gap, edge or corner '
                         f"({self.trace_counters.get('leaked_rays', 0):,} rays); residual = |imbalance| / emitted"}]

    # --- definition API -----------------------------------------------------
    def add_obstacle(self, mask, absorption, scattering) -> None:
        """Non-fluid elements (bool per element) whose surface walls take absorption / scattering (later call wins)."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.mesh.n_elements:
            raise ValueError(f'{self._label()}: obstacle mask has {mask.size} values, expected {self.mesh.n_elements}')
        _check_fraction(self._label(), absorption, scattering)
        self.solid |= mask
        self.element_absorption[mask] = float(absorption)
        self.element_scattering[mask] = float(scattering)
        self.walls = None

    def add_wall(self, faces, absorption, scattering, open_boundary=False) -> None:
        """Wall properties on mesh faces (later call wins); faces between two fluid elements become thin two-sided
        walls; open_boundary: rays leave there (escaped)."""
        faces = np.unique(np.asarray(faces, dtype=np.int64).reshape(-1))
        if faces.size and (faces[0] < 0 or faces[-1] >= self.mesh.n_faces):
            raise ValueError(f'{self._label()}: wall face index out of range')
        _check_fraction(self._label(), absorption, scattering)
        self.face_overrides.append((faces, float(absorption), float(scattering), bool(open_boundary)))
        self.walls = None

    def add_source(self, point, energy) -> None:
        """Impulse point source emitting energy [J] at t = 0, rays_per_source rays."""
        if not energy > 0.0:
            raise ValueError(f'{self._label()}: a source needs energy > 0, got {energy!r}')
        self.sources.append((np.asarray(point, dtype=np.float64).reshape(3), float(energy)))

    def add_receiver(self, point, radius, label='') -> RayReceiver3D:
        if not radius > 0.0:
            raise ValueError(f'{self._label()}: a receiver needs a radius > 0, got {radius!r}')
        receiver = RayReceiver3D(point, radius, label or f'receiver {len(self.receivers) + 1}')
        self.receivers.append(receiver)
        return receiver

    def add_energy_decay(self, label='') -> EnergyDecayRecord:
        record = EnergyDecayRecord(label or 'Room energy')
        self.decay_records.append(record)
        return record

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---------------
    def solution_state(self, materials=False) -> dict:
        return {'fields': {name: host_copy(self.fields[name]) for name in STATE_NAMES}}

    def restore_solution(self, state) -> None:
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)

    # --- display ---------------------------------------------------------------
    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host values per element) of a display component (the Session's tetrahedron reads)."""
        if component in STATE_NAMES:
            return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self) -> str:
        return f'0 - {self.duration:.4g} s'

    def field_dofs(self, name):
        if name not in self.state():
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map
