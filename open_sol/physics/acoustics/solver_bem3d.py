"""pressure_acoustics_bem_3d on a tetrahedron mesh (PressureAcousticsBEMPhysics3D): exterior radiation and scattering in
an unbounded homogeneous fluid by boundary elements on the surfaces of the selected bodies (bem3d.py), one dense
complex solve per frequency_response frequency; incident plane waves and point sources, the field at probe points,
the far-field directivity and the field on the mesh elements outside the bodies (display). The mesh only carries the
body surfaces and the display: its window is no boundary. Array module of the Domain (numpy, or cupy: assembly, solve
and field on the device)."""
import math
import time
import warnings

import numpy as np

from ...core.backend import backend_of, host_copy, synchronize, to_host, write_host_into
from ...core.constants import DTYPE, TETRAHEDRON_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.solver_base import PhysicsSolver
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.mesh import one_sided
from ...fem.reduced_outputs import field_policy, wants_fields
from ...fem.renderer3d import LagrangeSampleRenderer
from ...solvers.dense_lu import DenseLUSolver
from .bem3d import KINDS, boundary_solution, boundary_system, far_field, field_values, panels_from_surface
from .bem3d_field import element_field
from .solver_bem import FIELD_INFOS, STATE_NAMES
from .surface3d import surface_triangles

PLANES = ('xy', 'xz', 'yz')   # far_field planes: angle from +x toward +y, from +z toward +x, from +z toward +y
_FIELD_SAMPLES = 32       # element centroids at which a float32 element field is held against float64
_FIELD_TOLERANCE = 1e-5   # largest difference there, of the field's peak (bem3d_field header: ~1e-6 expected)


def plane_directions(plane, n_angles) -> tuple:
    """(angles [deg] (m,), unit directions (m, 3)) of n_angles evenly spaced angles in [0, 360) in a PLANES plane."""
    if plane not in PLANES:
        raise ValueError(f"far-field plane must be one of {', '.join(PLANES)}, got {plane!r}")
    if int(n_angles) < 1:
        raise ValueError(f'far-field n_angles must be >= 1, got {n_angles!r}')
    degrees = 360.0 * np.arange(int(n_angles)) / int(n_angles)
    angle = np.radians(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    zero = np.zeros_like(angle)
    directions = {'xy': (cosine, sine, zero), 'xz': (sine, zero, cosine), 'yz': (zero, sine, cosine)}[plane]
    return degrees, np.column_stack(directions)


class FarFieldRecord:
    """Far-field amplitudes F(d) [Pa m] (bem3d header) of one plane per solved frequency."""

    def __init__(self, plane, n_angles, label):
        self.angles, self.directions = plane_directions(plane, n_angles)
        self.plane = plane
        self.label = label
        self.frequencies = []
        self.patterns = []          # host complex (m,) per solved frequency
        self.reference_point = None

    def clear(self) -> None:
        self.frequencies, self.patterns = [], []

    def result(self, options) -> dict:
        """'xy' result vs angle [deg] of the solved frequency `frequency_index` (option, default -1: the last):
        p_far_abs / _re / _im [Pa m] and level_db (20 log10 |F| / max |F|); extras frequency [Hz], frequencies,
        plane, reference_point [m]."""
        if not self.patterns:
            raise ValueError(f'{self.label}: no solved frequency yet (run a frequency_response study first)')
        index = int((options or {}).get('frequency_index', -1))
        pattern = self.patterns[index]
        magnitude = np.abs(pattern)
        peak = float(magnitude.max())
        with np.errstate(divide='ignore'):
            level = (np.maximum(20.0 * np.log10(magnitude / peak), -200.0) if peak > 0.0
                     else np.full(magnitude.size, -200.0))
        series = {'p_far_abs': magnitude, 'p_far_re': pattern.real.copy(), 'p_far_im': pattern.imag.copy(),
                  'level_db': level}
        units = {'p_far_abs': 'Pa m', 'p_far_re': 'Pa m', 'p_far_im': 'Pa m', 'level_db': 'dB'}
        return {'kind': 'xy', 'x': self.angles.copy(), 'x_label': f'Angle in the {self.plane} plane', 'x_unit': 'deg',
                'y_label': self.label, 'series': series, 'series_units': units,
                'frequency': self.frequencies[index], 'frequencies': list(self.frequencies), 'plane': self.plane,
                'reference_point': None if self.reference_point is None else self.reference_point.tolist()}


class PressureAcousticsBEMPhysics3D(PhysicsSolver):
    """Exterior Helmholtz BEM (bem3d module header) of the bodies' surfaces on a tetrahedron mesh: bodies by add_body
    (kind and value per element; the later call wins an element), incident fields, probes, far fields; the panels are
    made at finalize."""

    name = 'pressure_acoustics_bem_3d'
    type_label = 'pressure_acoustics_bem_3d'
    material_schema = {}
    coordinate_grids = ('cartesian',)
    grid_kind = TETRAHEDRON_MESH
    _double_field = False   # True: the element field in float64 on the gpu too (the profiler's comparison)

    def __init__(self, domain, *, density, sound_speed, panel_refinement=1, burton_miller=True, field_output=True,
                 linear_solver=None):
        """linear_solver: the 'linear' role's solvers.dense_lu.DenseLUSolver (None: a private double-precision one)."""
        if not (density > 0.0 and sound_speed > 0.0):
            raise ValueError(f'{self.type_label}: density and sound_speed must be > 0, got {density!r}, '
                             f'{sound_speed!r}')
        if not 0 <= int(panel_refinement) <= 3:
            raise ValueError(f'{self.type_label}: panel_refinement must lie in [0, 3], got {panel_refinement!r}')
        self.density = float(density)
        self.sound_speed = float(sound_speed)
        self.panel_refinement = int(panel_refinement)
        self.burton_miller = bool(burton_miller)
        self.field_output = bool(field_output)
        self.linear_solver = linear_solver if linear_solver is not None else DenseLUSolver(
            'double', backend='cpu' if domain.xp is np else 'gpu', label=self._label)
        self._private_solver = linear_solver is None   # its counters are this physics' own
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
        self.body_kind = np.full(n_elements, -1, dtype=np.int64)   # KINDS index per element, -1 fluid
        self.body_value = np.zeros(n_elements, dtype=np.complex128)
        self.plane_waves = []        # (complex amplitude, unit direction (3,))
        self.point_sources = []      # (point (3,), complex volume flow rate [m^3/s])
        self.frequency_probes = []   # (point (3,), HarmonicProbeRecord)
        self.far_fields = []         # FarFieldRecord
        self.panels = None
        self._total = self._scattered = None   # host complex per element of the shown frequency
        self._omega = None
        self.last_frequency = None
        self._field_policy = None
        self._unpublished = None     # (frequency, omega, boundary p, q) of a fields-free solve
        self.n_frequency_solves = 0
        self.n_field_evaluations = 0   # element fields shown (_show)
        self.n_field_double_fallbacks = 0   # element fields whose float32 values failed the float64 sample
        self.field_sample_error = 0.0       # largest accepted sample difference, of the peak
        self.min_panels_per_wavelength = math.inf
        self.assembly_seconds = 0.0  # boundary matrices, wall time (the dense solves: linear_solver.work_counters)
        self.field_seconds = 0.0     # field evaluation wall time (probes, far fields and elements)

    def finalize(self) -> None:
        """The panels of the body surfaces: every face between a body element and a fluid element, split into
        4^panel_refinement flat panels on the (curved) face (surface3d); ValueError when a body face lies on the
        mesh's outer boundary (an open surface) or no body exists."""
        mesh = self.mesh
        body = self.body_kind >= 0
        pairs = mesh.face_elements.astype(np.int64)
        open_faces = (pairs[:, 1] < 0) & body[pairs[:, 0]]
        if open_faces.any():
            raise ValueError(f'{self._label()}: {int(open_faces.sum()):,} body faces lie on the outer boundary of the '
                             'mesh: a body must be closed inside the window (the fluid around it is unbounded, the '
                             'window only shows it)')
        faces = np.flatnonzero(one_sided(pairs, body) & (pairs[:, 1] >= 0))
        if not faces.size:
            raise ValueError(f'{self._label()}: no body surface: select the bodies (sound_hard_body, sound_soft_body, '
                             'vibrating_body, impedance_body)')
        element = np.where(body[pairs[faces, 0]], pairs[faces, 0], pairs[faces, 1])
        try:
            surface = surface_triangles(mesh, faces, element, self.panel_refinement)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self.panels = panels_from_surface(surface, element, self.body_kind, self.body_value)
        counts = ', '.join(f'{int(np.sum(self.panels.kind == index)):,} {kind}' for index, kind in enumerate(KINDS)
                           if np.any(self.panels.kind == index))
        self.finalize_notes = [f'{self.panels.count:,} panels ({counts}) from {faces.size:,} body faces, longest '
                               f'panel edge {float(self.panels.diameter.max()):.3g} m; Burton-Miller '
                               f"{'on' if self.burton_miller else 'off'}"]

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Nothing: the frequency_response study drives the solves."""

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def work_counters(self) -> dict:
        counters = {'frequency_solves': self.n_frequency_solves, 'field_evaluations': self.n_field_evaluations,
                    'panels': 0 if self.panels is None else self.panels.count,
                    'min_panels_per_wavelength': self.min_panels_per_wavelength,
                    'assembly_seconds': self.assembly_seconds, 'field_seconds': self.field_seconds}
        if self.xp is not np:
            counters.update({'field_double_fallbacks': self.n_field_double_fallbacks,
                             'field_sample_error': self.field_sample_error})
        if self._private_solver:
            counters.update(self.linear_solver.work_counters())
        return counters

    # --- definition API -----------------------------------------------------
    def add_body(self, mask, kind, value=0.0) -> None:
        """Body elements (bool per element) with boundary kind (bem2d.KINDS) and value (soft p0 [Pa], velocity v_n
        [m/s] out of the body, impedance Z [Pa s/m]); the later call wins an element."""
        if kind not in KINDS:
            raise ValueError(f"{self._label()}: body kind must be one of {', '.join(KINDS)}, got {kind!r}")
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.mesh.n_elements:
            raise ValueError(f'{self._label()}: body mask has {mask.size} values, expected {self.mesh.n_elements}')
        self.body_kind[mask] = KINDS.index(kind)
        self.body_value[mask] = complex(value)
        self.panels = None

    def add_plane_wave(self, amplitude, direction) -> None:
        """Incident plane wave amplitude exp(-j k d . x) (d normalised)."""
        direction = np.asarray(direction, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(direction))
        if not norm > 0.0:
            raise ValueError(f'{self._label()}: a plane wave needs a direction, got {direction.tolist()}')
        self.plane_waves.append((complex(amplitude), direction / norm))

    def add_point_source(self, point, flow_rate) -> None:
        """Incident monopole of volume flow rate Q [m^3/s]: p = j omega rho Q exp(-j k r) / (4 pi r)."""
        self.point_sources.append((np.asarray(point, dtype=np.float64).reshape(3), complex(flow_rate)))

    def add_frequency_probe(self, point, label='') -> HarmonicProbeRecord:
        """Record the complex total p and scattered p_s [Pa] at a point [m] at every solved frequency (0 inside a
        body: the point is checked at the solve)."""
        record = HarmonicProbeRecord(('p', 'p_s'), unit='Pa', label=label or 'Pressure')
        self.frequency_probes.append((np.asarray(point, dtype=np.float64).reshape(3), record))
        return record

    def add_far_field(self, plane, n_angles, label='') -> FarFieldRecord:
        """Record the far-field amplitude F(d) [Pa m] at n_angles directions of a PLANES plane per solved frequency."""
        record = FarFieldRecord(plane, n_angles, label or f'Far field, {plane} plane')
        self.far_fields.append(record)
        return record

    # --- incident field -------------------------------------------------------
    def _incident(self, points, normals, omega):
        """(p_inc, dp_inc/dn or None) at host points (m, 3) (normals (m, 3) or None) on the xp."""
        xp = self.xp
        k = omega / self.sound_speed
        points = xp.asarray(points, dtype=xp.float64)
        values = xp.zeros(points.shape[0], dtype=xp.complex128)
        flux = None if normals is None else xp.zeros(points.shape[0], dtype=xp.complex128)
        normals = None if normals is None else xp.asarray(normals, dtype=xp.float64)
        for amplitude, direction in self.plane_waves:
            d = xp.asarray(direction)
            wave = amplitude * xp.exp(-1j * k * (points @ d))
            values += wave
            if flux is not None:
                flux += -1j * k * (normals @ d) * wave
        for point, flow_rate in self.point_sources:
            delta = points - xp.asarray(point)
            r = xp.sqrt(xp.sum(delta * delta, axis=1))
            if bool(xp.any(r <= 0.0)):
                raise ValueError(f'{self._label()}: a point source lies on a probe, panel centroid or element centroid')
            wave = (1j * omega * self.density * flow_rate) * xp.exp(-1j * k * r) / (4.0 * math.pi * r)
            values += wave
            if flux is not None:
                flux += -wave * (1.0 + 1j * k * r) * xp.sum(delta * normals, axis=1) / (r * r)
        return values, flux

    # --- frequency_response study hooks ----------------------------------------
    def reset_frequency_response(self):
        for _, record in self.frequency_probes:
            record.clear()
        for record in self.far_fields:
            record.clear()
        self._field_policy = self._unpublished = None
        if self.panels is None:
            self.finalize()

    def plan_frequency_response(self, frequencies, options):
        """ReducedSweepSolver hook: only 'direct' (each frequency is one dense solve) -> None, the field policy kept."""
        method = options.get('method', 'direct')
        if method != 'direct':
            raise ValueError(f"{self._label()}: sweep_method '{method}' is not available for boundary elements (the "
                             "dense operator is not a polynomial pencil in omega): use sweep_method 'direct'")
        self._field_policy = field_policy(options, frequencies)
        return None

    def solve_frequency_response(self, frequency):
        """The boundary solution at frequency [Hz] > 0 (one dense Burton-Miller solve by linear_solver), probe and
        far-field records, and the element field where the field policy asks (field_output)."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        if self.panels is None:
            self.finalize()
        if not (self.plane_waves or self.point_sources or np.any(self.panels.kind == KINDS.index('velocity'))
                or np.any((self.panels.kind == KINDS.index('soft')) & (self.panels.value != 0.0))):
            raise ValueError(f'{self._label()}: nothing drives the field (no incident wave, point source, vibrating '
                             'body or soft body pressure)')
        omega = 2.0 * math.pi * frequency
        k = omega / self.sound_speed
        alpha = -1j / k if self.burton_miller else 0.0
        panels = self.panels
        self.min_panels_per_wavelength = min(self.min_panels_per_wavelength,
                                             2.0 * math.pi / (k * float(panels.diameter.max())))
        started = time.perf_counter()
        incident, incident_flux = self._incident(panels.centroid, panels.normal, omega)
        matrix, rhs, coefficients = boundary_system(self.xp, panels, k, omega, self.density, incident, incident_flux,
                                                    alpha)
        synchronize(backend_of(matrix))   # the LU below waits for the assembly anyway: its seconds stay apart
        self.assembly_seconds += time.perf_counter() - started
        pressure, flux = boundary_solution(coefficients, self.linear_solver.solve(matrix, rhs))
        del matrix, rhs
        self.n_frequency_solves += 1
        self._record(frequency, omega, pressure, flux)
        if self.field_output and wants_fields(self._field_policy, frequency):
            self._show(frequency, omega, pressure, flux)
            self._unpublished = None
        else:
            self._unpublished = (frequency, omega, pressure, flux)

    def publish_frequency_response(self):
        """Show the last solved frequency when the field policy skipped it."""
        unpublished, self._unpublished = self._unpublished, None
        if unpublished is not None and self.field_output:
            self._show(*unpublished)

    def _inside_bodies(self, points) -> np.ndarray:
        """Bool per host point: inside a body element (outside the mesh: False, the fluid is unbounded)."""
        element, _ = self.domain.locate(np.asarray(points, dtype=np.float64).reshape(-1, 3))
        element = np.asarray(element)
        inside = element >= 0
        result = np.zeros(element.size, dtype=bool)
        result[inside] = self.body_kind[element[inside]] >= 0
        return result

    def _record(self, frequency, omega, pressure, flux) -> None:
        if not (self.frequency_probes or self.far_fields):
            return
        started = time.perf_counter()
        k = omega / self.sound_speed
        if self.frequency_probes:
            points = np.array([point for point, _ in self.frequency_probes])
            inside = self._inside_bodies(points)
            scattered = to_host(field_values(self.xp, self.panels, k, points, pressure, flux))
            incident = to_host(self._incident(points, None, omega)[0])
            for index, (_, record) in enumerate(self.frequency_probes):
                if inside[index]:
                    record.record(frequency, {'p': 0j, 'p_s': 0j})
                else:
                    record.record(frequency, {'p': complex(scattered[index] + incident[index]),
                                              'p_s': complex(scattered[index])})
        for record in self.far_fields:
            record.frequencies.append(frequency)
            record.patterns.append(np.asarray(to_host(far_field(self.xp, self.panels, k, record.directions, pressure,
                                                                flux)), dtype=np.complex128))
            record.reference_point = self.panels.reference_point
        self.field_seconds += time.perf_counter() - started

    def _element_values(self, k, points, pressure, flux) -> np.ndarray:
        """Host complex (m,) scattered pressure at the element centroids `points`. On the gpu in float32
        (bem3d_field.element_field), held against float64 at _FIELD_SAMPLES of them; beyond _FIELD_TOLERANCE of the
        peak: RuntimeWarning, counter field_double_fallbacks and field_values, as on the cpu backend."""
        if self.xp is np or self._double_field or not len(points):
            return to_host(field_values(self.xp, self.panels, k, points, pressure, flux))
        values = to_host(element_field(self.xp, self.panels, k, points, pressure, flux))
        sample = np.unique(np.linspace(0, len(points) - 1, _FIELD_SAMPLES).astype(np.int64))
        exact = to_host(field_values(self.xp, self.panels, k, points[sample], pressure, flux))
        peak = float(np.abs(values).max())
        difference = float(np.abs(values[sample] - exact).max())
        if math.isfinite(peak) and difference <= _FIELD_TOLERANCE * peak:
            self.field_sample_error = max(self.field_sample_error, difference / peak if peak > 0.0 else 0.0)
            return values
        self.n_field_double_fallbacks += 1
        warnings.warn(f'{self._label()}: the float32 element field differs from float64 by {difference:.3g} Pa at '
                      f'{sample.size} sampled centroids (peak {peak:.3g} Pa, tolerance {_FIELD_TOLERANCE:g} of it): '
                      'evaluated in float64', RuntimeWarning, stacklevel=2)
        return to_host(field_values(self.xp, self.panels, k, points, pressure, flux))

    def _show(self, frequency, omega, pressure, flux) -> None:
        """Total and scattered pressure at the centroids of the fluid elements (0 inside the bodies) -> state fields."""
        started = time.perf_counter()
        fluid = self.body_kind < 0
        centroids = self.mesh.centroids()[fluid]
        k = omega / self.sound_speed
        scattered = np.zeros(self.mesh.n_elements, dtype=np.complex128)
        incident = np.zeros(self.mesh.n_elements, dtype=np.complex128)
        scattered[fluid] = self._element_values(k, centroids, pressure, flux)
        incident[fluid] = to_host(self._incident(centroids, None, omega)[0])
        self._scattered, self._total = scattered, scattered + incident
        self._omega, self.last_frequency = omega, frequency
        xp = self.xp
        for name, values in (('p_abs', np.abs(self._total)), ('p_re', self._total.real), ('p_im', self._total.imag)):
            xp.copyto(self.fields[name], xp.asarray(values, dtype=DTYPE))
        self.field_seconds += time.perf_counter() - started
        self.n_field_evaluations += 1

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---------------
    def solution_state(self, materials=False) -> dict:
        if self._unpublished is not None:
            raise RuntimeError(f'{self._label()}: the shown fields are not those of the last solved frequency '
                               f'({self._unpublished[0]:.6g} Hz, skipped by the field policy)')
        return {'total': None if self._total is None else self._total.copy(),
                'scattered': None if self._scattered is None else self._scattered.copy(),
                'omega': self._omega, 'last_frequency': self.last_frequency,
                'fields': {name: host_copy(self.fields[name]) for name in STATE_NAMES}}

    def restore_solution(self, state) -> None:
        self._total = None if state['total'] is None else state['total'].copy()
        self._scattered = None if state['scattered'] is None else state['scattered'].copy()
        self._omega, self.last_frequency = state['omega'], state['last_frequency']
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)

    # --- display ---------------------------------------------------------------
    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host values per element) of a display component (the Session's tetrahedron reads)."""
        if component in STATE_NAMES:
            return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)
        if component == 'p_s_abs':
            values = np.zeros(self.mesh.n_elements) if self._scattered is None else np.abs(self._scattered)
            return self.element_map, values
        raise KeyError(f"{self._label()} has no field '{component}'")

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self) -> str:
        return '' if self.last_frequency is None else f'f = {self.last_frequency:.6g} Hz'

    def field_dofs(self, name):
        if name not in self.state():
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map
