"""ray_acoustics on a triangle mesh (RayAcousticsPhysics): 2D geometrical room acoustics by energy ray tracing
(ray_trace.py) in the fluid elements, walls on their outlines and the window edge; impulse sources, circular receivers
(time-binned energy-density impulse responses), an exposure map; one trace per stationary solve on the Domain's xp."""
import math
import time

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, TRIANGLE_MESH
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver
from ...fem.dofs import lagrange_dofs
from ...fem.renderer import FEMFieldRenderer
from .ray_trace import mesh_walls, trace

STATE_NAMES = ('exposure', 'exposure_level')
FIELD_INFOS = {
    'exposure': FieldInfo('exposure', 'Sound exposure (time-integrated energy density)', unit='J s/m^3',
                          signed=False, cmap='magma', primary=True),
    'exposure_level': FieldInfo('exposure_level', 'Exposure level re the maximum', unit='dB', signed=False,
                                cmap='magma'),
}
_LEVEL_FLOOR_DB = -100.0


class RayReceiver:
    """One circular receiver: centre, radius and the time-integrated energy density per time bin of the last trace."""

    def __init__(self, point, radius, label):
        self.point = np.asarray(point, dtype=np.float64).reshape(2)
        self.radius = float(radius)
        self.label = str(label)
        self.histogram = None    # host float64 (bins,) [J s/m^3]
        self.time_bin = None

    def result(self) -> dict:
        """'xy' result vs bin centre time [s]: energy_density [J/m^3] (bin mean), exposure [J s/m^3] (cumulative)
        and schroeder_db (backward-integrated decay, dB re its start)."""
        if self.histogram is None:
            raise ValueError(f'receiver {self.label!r} has no impulse response yet (run a stationary study first)')
        bins = self.histogram.size
        times = (np.arange(bins) + 0.5) * self.time_bin
        cumulative = np.cumsum(self.histogram)
        backward = np.cumsum(self.histogram[::-1])[::-1]
        total = backward[0] if bins else 0.0
        with np.errstate(divide='ignore'):
            decay = (np.maximum(10.0 * np.log10(backward / total), _LEVEL_FLOOR_DB) if total > 0.0
                     else np.full(bins, _LEVEL_FLOOR_DB))
        series = {'energy_density': self.histogram / self.time_bin, 'exposure': cumulative, 'schroeder_db': decay}
        units = {'energy_density': 'J/m^3', 'exposure': 'J s/m^3', 'schroeder_db': 'dB'}
        return {'kind': 'xy', 'x': times, 'x_label': 'Time', 'x_unit': 's', 'y_label': self.label,
                'series': series, 'series_units': units, 'time_bin': self.time_bin, 'radius': self.radius,
                'histogram': self.histogram.copy()}


class RayAcousticsPhysics(PhysicsSolver):
    """Energy ray tracing (ray_trace module header) in the fluid elements of a triangle mesh: obstacles (non-fluid
    elements) and wall / open boundary features set the wall properties per mesh edge, the walls are built at
    finalize; step() traces once (a stationary solve)."""

    name = 'ray_acoustics'
    type_label = 'ray_acoustics'
    material_schema = {}
    coordinate_grids = ('cartesian',)
    grid_kind = TRIANGLE_MESH

    def __init__(self, domain, *, sound_speed, air_attenuation, wall_absorption, wall_scattering, duration, time_bin,
                 rays_per_source, max_reflections, energy_cutoff, seed, curve_segments, field_rays, field_cells):
        checks = {'sound_speed': sound_speed > 0.0, 'air_attenuation': air_attenuation >= 0.0,
                  'wall_absorption': 0.0 <= wall_absorption <= 1.0, 'wall_scattering': 0.0 <= wall_scattering <= 1.0,
                  'duration': duration > 0.0, 'time_bin': 0.0 < time_bin <= duration,
                  'rays_per_source': int(rays_per_source) >= 1, 'max_reflections': int(max_reflections) >= 0,
                  'energy_cutoff': 0.0 <= energy_cutoff < 1.0, 'curve_segments': int(curve_segments) >= 1,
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
        self.curve_segments = int(curve_segments)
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
        self.element_map = lagrange_dofs(self.mesh, 0)
        self.fields = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in STATE_NAMES}
        self.solid = np.asarray(self.mesh.pml_faces != 0)   # non-fluid elements (obstacles; a PML ring)
        self.element_absorption = np.full(n_elements, self.wall_absorption)
        self.element_scattering = np.full(n_elements, self.wall_scattering)
        self.edge_overrides = []     # (edges, absorption, scattering, open) in feature order
        self.sources = []            # (point (2,), energy [J/m])
        self.receivers = []          # RayReceiver
        self.walls = None
        self.ledger = None
        self.trace_counters = {}
        self.n_traces = 0
        self.trace_seconds = 0.0

    def finalize(self) -> None:
        """The walls (ray_trace.mesh_walls): obstacle outlines take the obstacle's properties, the window edge the
        settings', then the wall / open_boundary features in order; thin walls where a feature selects edges inside
        the fluid."""
        mesh = self.mesh
        n_edges = mesh.n_edges
        first, second = mesh.edge_elements[:, 0], mesh.edge_elements[:, 1]
        fluid = ~self.solid
        # an edge's default properties: those of its non-fluid side (the settings' on the outer boundary)
        solid_side = np.where(fluid[first], second, first)
        has_solid = solid_side >= 0
        absorption = np.full(n_edges, self.wall_absorption)
        scattering = np.full(n_edges, self.wall_scattering)
        absorption[has_solid] = self.element_absorption[solid_side[has_solid]]
        scattering[has_solid] = self.element_scattering[solid_side[has_solid]]
        open_edges = np.zeros(n_edges, dtype=bool)
        thin = np.zeros(n_edges, dtype=bool)
        for edges, edge_absorption, edge_scattering, is_open in self.edge_overrides:
            absorption[edges] = edge_absorption
            scattering[edges] = edge_scattering
            open_edges[edges] = is_open
            thin[edges] = True
        try:
            self.walls = mesh_walls(mesh, fluid, absorption, scattering, open_edges, thin, self.curve_segments)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.finalize_notes = [f'{self.walls.count:,} wall segments ({int(np.count_nonzero(self.walls.open)):,} '
                               f'open), {len(self.sources)} source(s) x {self.rays_per_source:,} rays, '
                               f'{len(self.receivers)} receiver(s)']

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
            cell = max(window[2] - window[0], window[3] - window[1]) / self.field_cells
            nx = max(1, int(math.ceil((window[2] - window[0]) / cell)))
            ny = max(1, int(math.ceil((window[3] - window[1]) / cell)))
            field = (window[0], window[1], nx, ny, cell, self.field_rays)
        started = time.perf_counter()
        result = trace(self.xp, self.walls, [(point, energy, self.rays_per_source) for point, energy in self.sources],
                       np.array([receiver.point for receiver in self.receivers]).reshape(-1, 2),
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
        if field is not None:
            self._show(result.exposure, field)

    def _show(self, exposure, field) -> None:
        """Exposure of the grid cell holding each fluid element centroid (0 in obstacles) -> state fields."""
        x0, y0, nx, ny, cell, _ = field
        centroids = self.mesh.centroids()
        column = np.clip(np.floor((centroids[:, 0] - x0) / cell).astype(np.int64), 0, nx - 1)
        row = np.clip(np.floor((centroids[:, 1] - y0) / cell).astype(np.int64), 0, ny - 1)
        values = np.where(self.solid, 0.0, exposure[column, row])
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
        from ...fem.sampling import locator
        location = locator(self.mesh, 2).locate(np.asarray(points, dtype=np.float64).reshape(-1, 2))
        element = np.asarray(location.element)
        bad = (element < 0) | self.solid[np.maximum(element, 0)]
        if np.any(bad):
            listed = ', '.join(f'({x:.4g}, {y:.4g})' for x, y in np.asarray(points)[bad])
            raise ValueError(f'{self._label()}: source / receiver point(s) {listed} lie outside the fluid')

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def work_counters(self) -> dict:
        counters = {'traces': self.n_traces, 'trace_seconds': self.trace_seconds,
                    'wall_segments': 0 if self.walls is None else self.walls.count}
        counters.update(self.trace_counters)
        return counters

    def conservation_records(self):
        """ConservationSolver: ray_energy_balance of the last trace (ray_trace module header): emitted = wall + air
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
                 'note': 'J per metre of depth; exact up to round-off; leaked = rays through a gap between walls '
                         f"({self.trace_counters.get('leaked_rays', 0):,} rays); residual = |imbalance| / emitted"}]

    # --- definition API -----------------------------------------------------
    def add_obstacle(self, mask, absorption, scattering) -> None:
        """Non-fluid elements (bool per element) whose outline walls take absorption / scattering (later call wins)."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.mesh.n_elements:
            raise ValueError(f'{self._label()}: obstacle mask has {mask.size} values, expected {self.mesh.n_elements}')
        _check_fraction(self._label(), absorption, scattering)
        self.solid |= mask
        self.element_absorption[mask] = float(absorption)
        self.element_scattering[mask] = float(scattering)
        self.walls = None

    def add_wall(self, edges, absorption, scattering, open_boundary=False) -> None:
        """Wall properties on mesh edges (later call wins); edges between two fluid elements become thin two-sided
        walls; open_boundary: rays leave there (escaped)."""
        edges = np.unique(np.asarray(edges, dtype=np.int64).reshape(-1))
        if edges.size and (edges[0] < 0 or edges[-1] >= self.mesh.n_edges):
            raise ValueError(f'{self._label()}: wall edge index out of range')
        _check_fraction(self._label(), absorption, scattering)
        self.edge_overrides.append((edges, float(absorption), float(scattering), bool(open_boundary)))
        self.walls = None

    def add_source(self, point, energy) -> None:
        """Impulse point (line) source emitting energy [J per metre of depth] at t = 0, rays_per_source rays."""
        if not energy > 0.0:
            raise ValueError(f'{self._label()}: a source needs energy > 0, got {energy!r}')
        self.sources.append((np.asarray(point, dtype=np.float64).reshape(2), float(energy)))

    def add_receiver(self, point, radius, label='') -> RayReceiver:
        if not radius > 0.0:
            raise ValueError(f'{self._label()}: a receiver needs a radius > 0, got {radius!r}')
        receiver = RayReceiver(point, radius, label or f'receiver {len(self.receivers) + 1}')
        self.receivers.append(receiver)
        return receiver

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---------------
    def solution_state(self, materials=False) -> dict:
        return {'fields': {name: host_copy(self.fields[name]) for name in STATE_NAMES}}

    def restore_solution(self, state) -> None:
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)

    # --- display ---------------------------------------------------------------
    def fem_field(self, component) -> tuple:
        """(P0 DofMap, host values per element) of a display component."""
        if component in STATE_NAMES:
            return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self) -> str:
        return f'0 - {self.duration:.4g} s'

    def field_dofs(self, name):
        if name not in self.state():
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map


def _check_fraction(label, absorption, scattering) -> None:
    if not (0.0 <= absorption <= 1.0 and 0.0 <= scattering <= 1.0):
        raise ValueError(f'{label}: absorption and scattering must lie in [0, 1], got {absorption!r}, {scattering!r}')
