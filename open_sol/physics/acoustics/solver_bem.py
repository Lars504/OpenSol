"""pressure_acoustics_bem on a triangle mesh (PressureAcousticsBEMPhysics): 2D exterior radiation and scattering in an
unbounded homogeneous fluid by boundary elements on the outlines of the selected bodies (bem2d.py), one dense complex
solve per frequency_response frequency; incident plane waves and line sources, the field at probe points and on the
mesh elements outside the bodies (display). The mesh only carries the body outlines and the display: its window is no
boundary. Array module of the Domain (numpy, or cupy: assembly, solve and field on the device)."""
import math
import time

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver
from ...fem.dofs import lagrange_dofs
from ...fem.reduced_outputs import field_policy, wants_fields
from ...fem.renderer import FEMFieldRenderer
from .bem2d import KINDS, hankel01, outline_panels, solve_boundary, field_values

STATE_NAMES = ('p_abs', 'p_re', 'p_im')   # per-element total pressure at the centroids (0 inside the bodies)


def _pressure_info(name, label, signed=False, primary=False):
    return FieldInfo(name, label, unit='Pa', signed=signed, cmap='RdBu_r' if signed else 'viridis', primary=primary)


FIELD_INFOS = {
    'p_abs': _pressure_info('p_abs', 'Pressure amplitude', primary=True),
    'p_re': _pressure_info('p_re', 'Pressure, real part', signed=True),
    'p_im': _pressure_info('p_im', 'Pressure, imaginary part', signed=True),
    'p_s_abs': _pressure_info('p_s_abs', 'Scattered pressure amplitude'),
}


class PressureAcousticsBEMPhysics(PhysicsSolver):
    """Exterior Helmholtz BEM (bem2d module header) of the bodies' outlines on the mesh: bodies by add_body (kind and
    value per element; the later call wins an element), incident fields, probes; the panels are made at finalize."""

    name = 'pressure_acoustics_bem'
    type_label = 'pressure_acoustics_bem'
    material_schema = {}
    coordinate_grids = ('cartesian',)
    grid_kind = TRIANGLE_MESH

    def __init__(self, domain, *, density, sound_speed, panels_per_edge=2, burton_miller=True, field_output=True):
        if not (density > 0.0 and sound_speed > 0.0):
            raise ValueError(f'{self.type_label}: density and sound_speed must be > 0, got {density!r}, '
                             f'{sound_speed!r}')
        if int(panels_per_edge) < 1:
            raise ValueError(f'{self.type_label}: panels_per_edge must be >= 1, got {panels_per_edge!r}')
        self.density = float(density)
        self.sound_speed = float(sound_speed)
        self.panels_per_edge = int(panels_per_edge)
        self.burton_miller = bool(burton_miller)
        self.field_output = bool(field_output)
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
        self.body_kind = np.full(n_elements, -1, dtype=np.int64)   # KINDS index per element, -1 fluid
        self.body_value = np.zeros(n_elements, dtype=np.complex128)
        self.plane_waves = []        # (complex amplitude, unit direction (2,))
        self.line_sources = []       # (point (2,), complex flow rate [m^2/s])
        self.frequency_probes = []   # (point (2,), HarmonicProbeRecord)
        self.panels = None
        self._total = self._scattered = None   # host complex per element of the shown frequency
        self._omega = None
        self.last_frequency = None
        self._field_policy = None
        self._unpublished = None     # (frequency, omega, boundary p, q) of a fields-free solve
        self.n_frequency_solves = 0
        self.n_field_evaluations = 0   # element fields shown (_show)
        self.solve_seconds = 0.0     # assembly + dense solve wall time
        self.field_seconds = 0.0     # field evaluation wall time (probes and elements)

    def finalize(self) -> None:
        """The panels of the body outlines (bem2d.outline_panels: closed outlines inside the window)."""
        try:
            self.panels = outline_panels(self.mesh, self.body_kind, self.body_value, self.panels_per_edge,
                                         geometry_order=2)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        counts = ', '.join(f'{int(np.sum(self.panels.kind == index)):,} {kind}' for index, kind in enumerate(KINDS)
                           if np.any(self.panels.kind == index))
        self.finalize_notes = [f'{self.panels.count:,} panels ({counts}); Burton-Miller '
                               f"{'on' if self.burton_miller else 'off'}"]

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Nothing: the frequency_response study drives the solves."""

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def work_counters(self) -> dict:
        return {'frequency_solves': self.n_frequency_solves, 'field_evaluations': self.n_field_evaluations,
                'panels': 0 if self.panels is None else self.panels.count,
                'solve_seconds': self.solve_seconds, 'field_seconds': self.field_seconds}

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
        direction = np.asarray(direction, dtype=np.float64).reshape(2)
        norm = float(np.linalg.norm(direction))
        if not norm > 0.0:
            raise ValueError(f'{self._label()}: a plane wave needs a direction, got {direction.tolist()}')
        self.plane_waves.append((complex(amplitude), direction / norm))

    def add_line_source(self, point, flow_rate) -> None:
        """Incident line source of flow rate Q [m^2/s per metre]: p = (omega rho Q / 4) H0^(2)(k r)."""
        self.line_sources.append((np.asarray(point, dtype=np.float64).reshape(2), complex(flow_rate)))

    def add_frequency_probe(self, point, label='') -> HarmonicProbeRecord:
        """Record the complex total p and scattered p_s [Pa] at a point [m] at every solved frequency (0 inside a
        body: the point is checked at the solve)."""
        record = HarmonicProbeRecord(('p', 'p_s'), unit='Pa', label=label or 'Pressure')
        self.frequency_probes.append((np.asarray(point, dtype=np.float64).reshape(2), record))
        return record

    # --- incident field -------------------------------------------------------
    def _incident(self, points, normals, omega):
        """(p_inc, dp_inc/dn or None) at host points (m, 2) (normals (m, 2) or None) on the xp."""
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
        for point, flow_rate in self.line_sources:
            delta = points - xp.asarray(point)
            r = xp.sqrt(xp.sum(delta * delta, axis=1))
            if bool(xp.any(r <= 0.0)):
                raise ValueError(f'{self._label()}: a line source lies on a probe, panel midpoint or element centroid')
            h0, h1 = hankel01(xp, k * r)
            scale = 0.25 * omega * self.density * flow_rate
            values += scale * h0
            if flux is not None:
                flux += -scale * k * h1 * xp.sum(delta * normals, axis=1) / r
        return values, flux

    # --- frequency_response study hooks ----------------------------------------
    def reset_frequency_response(self):
        for _, record in self.frequency_probes:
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
        """The boundary solution at frequency [Hz] > 0 (one dense Burton-Miller solve), probe records, and the element
        field where the field policy asks (field_output)."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        if self.panels is None:
            self.finalize()
        if not (self.plane_waves or self.line_sources or np.any(self.panels.kind == KINDS.index('velocity'))
                or np.any((self.panels.kind == KINDS.index('soft')) & (self.panels.value != 0.0))):
            raise ValueError(f'{self._label()}: nothing drives the field (no incident wave, line source, vibrating '
                             'body or soft body pressure)')
        omega = 2.0 * math.pi * frequency
        k = omega / self.sound_speed
        alpha = -1j / k if self.burton_miller else 0.0
        panels = self.panels
        started = time.perf_counter()
        incident, incident_flux = self._incident(panels.midpoint, panels.normal, omega)
        pressure, flux = solve_boundary(self.xp, panels, k, omega, self.density, incident, incident_flux, alpha)
        self.solve_seconds += time.perf_counter() - started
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
        """Bool per host point: inside a body element (or outside the mesh: False, the fluid is unbounded)."""
        from ...fem.sampling import locator
        location = locator(self.mesh, 2).locate(np.asarray(points, dtype=np.float64).reshape(-1, 2))
        element = np.asarray(location.element)
        inside = element >= 0
        result = np.zeros(element.size, dtype=bool)
        result[inside] = self.body_kind[element[inside]] >= 0
        return result

    def _record(self, frequency, omega, pressure, flux) -> None:
        if not self.frequency_probes:
            return
        started = time.perf_counter()
        points = np.array([point for point, _ in self.frequency_probes])
        inside = self._inside_bodies(points)
        k = omega / self.sound_speed
        scattered = to_host(field_values(self.xp, self.panels, k, points, pressure, flux))
        incident = to_host(self._incident(points, None, omega)[0])
        for index, (_, record) in enumerate(self.frequency_probes):
            if inside[index]:
                record.record(frequency, {'p': 0j, 'p_s': 0j})
            else:
                record.record(frequency, {'p': complex(scattered[index] + incident[index]),
                                          'p_s': complex(scattered[index])})
        self.field_seconds += time.perf_counter() - started

    def _show(self, frequency, omega, pressure, flux) -> None:
        """Total and scattered pressure at the centroids of the fluid elements (0 inside the bodies) -> state fields."""
        started = time.perf_counter()
        fluid = self.body_kind < 0
        centroids = self.mesh.centroids()[fluid]
        k = omega / self.sound_speed
        scattered = np.zeros(self.mesh.n_elements, dtype=np.complex128)
        incident = np.zeros(self.mesh.n_elements, dtype=np.complex128)
        scattered[fluid] = to_host(field_values(self.xp, self.panels, k, centroids, pressure, flux))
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
    def fem_field(self, component) -> tuple:
        """(P0 DofMap, host values per element) of a display component."""
        if component in STATE_NAMES:
            return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)
        if component == 'p_s_abs':
            values = np.zeros(self.mesh.n_elements) if self._scattered is None else np.abs(self._scattered)
            return self.element_map, values
        raise KeyError(f"{self._label()} has no field '{component}'")

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self) -> str:
        return '' if self.last_frequency is None else f'f = {self.last_frequency:.6g} Hz'

    def field_dofs(self, name):
        if name not in self.state():
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map
