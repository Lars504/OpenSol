"""thermoviscous_acoustics on triangle meshes (ThermoviscousAcousticsPhysics): the linearised Navier-Stokes,
continuity and energy equations of a fluid at rest in the frequency domain, velocity v, pressure p and temperature T
solved together (fem.thermoviscous: Taylor-Hood P2 v / P1 p / P2 T, planar or axisymmetric (r, z)), one complex
symmetric factorisation of S0 + j omega S1 per frequency_response frequency (physics.mechanics.frequency_response
HarmonicSystem on the 'linear' sparse_direct runtime); walls (no slip, slip; isothermal, adiabatic), velocity drives,
pressure ports, symmetry planes and complex point probes of p, v and T."""
# Boundary conditions (exp(+j omega t), peak amplitudes; on outer faces: their window edges, on object outlines: the
# edges between them; every edge must touch a fluid element):
#   wall      no slip v = 0 (velocity feature: v = (v_x, v_y) given), thermal isothermal T = 0 or adiabatic dT/dn = 0
#   slip      the normal velocity held 0, tangential traction free (symmetry: slip + adiabatic)
#   port      the natural traction sigma n = -p0 n (sigma = -p I + tau: a normal stress, the pressure where the viscous
#             normal stress is small) plus the tangential velocity held 0; adiabatic. Never a held p (P1 p is a
#             multiplier, its trace is no boundary value of the weak form).
#   none      an edge without a feature: traction free (sigma n = 0) and adiabatic.
# Held components accumulate over the features (union of the holds), the later feature's value wins a component held
# twice; ports apply first, so a wall or a velocity drive wins the corner nodes it shares with a port. Slip, symmetry
# and port edges must be straight and axis-aligned (their normal is a coordinate axis: a held component; oblique or
# curved edges raise). Axisymmetric: v_r = 0 is held on the axis nodes (x_lo at r = 0); a feature on x_lo is refused.
# Without thermal coupling (heat_capacity_ratio 1 or thermal_conductivity 0) T is dropped (two-field v-p with the
# adiabatic compressibility 1 / (rho c^2)) and isothermal walls are refused.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.power_balance import DrivenPowerBalance, DrivenPowerRecords
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver
from ...fem.diffusion import window_face_edges
from ...fem.dofs import lagrange_dofs
from ...fem.elasticity import assemble_edge_traction
from ...fem.elements import lagrange_values
from ...fem.harmonic import FACES_2D
from ...fem.mesher import window_inset
from ...fem.reduced_outputs import field_policy, wants_fields
from ...fem.renderer import FEMFieldRenderer
from ...fem.sampling import locator
from ...fem.thermoviscous import assemble_pencil, thermoviscous_space

THERMOVISCOUS_SCHEMA = {'rho': 0.0, 'sound_speed': 0.0}   # = solver_harmonic_fem.ACOUSTIC_HARMONIC_SCHEMA
STATE_NAMES = ('p_abs', 'p_re', 'p_im')   # per-element centroid values of the pressure (float32 on the Domain's xp)
MECHANICAL_KINDS = ('no_slip', 'slip', 'port')
THERMAL_KINDS = ('isothermal', 'adiabatic')
PROBE_COMPONENTS = ('p', 'v_x', 'v_y', 'T')
PROBE_UNITS = {'p': 'Pa', 'v_x': 'm/s', 'v_y': 'm/s', 'T': 'K'}
ALIGNMENT_RTOL = 1e-9   # an edge is axis-aligned when its extent across the axis is <= this x its length
DEFAULT_TEMPERATURE = 293.15   # K: the equilibrium temperature T0 (20 C)


def _signed_info(name, label, unit, parity):
    return FieldInfo(name, label, unit=unit, signed=True, cmap='RdBu_r', parity=parity)


FIELD_INFOS = {
    'p_abs': FieldInfo('p_abs', 'Pressure amplitude', unit='Pa', cmap='viridis', primary=True, parity=''),
    'p_re': _signed_info('p_re', 'Pressure, real part', 'Pa', 'scalar'),
    'p_im': _signed_info('p_im', 'Pressure, imaginary part', 'Pa', 'scalar'),
    'v_abs': FieldInfo('v_abs', 'Velocity amplitude', unit='m/s', cmap='viridis', parity=''),
    'v_x_re': _signed_info('v_x_re', 'Velocity x (axisymmetric: r), real part', 'm/s', 'polar_x'),
    'v_x_im': _signed_info('v_x_im', 'Velocity x (axisymmetric: r), imaginary part', 'm/s', 'polar_x'),
    'v_y_re': _signed_info('v_y_re', 'Velocity y (axisymmetric: z), real part', 'm/s', 'polar_y'),
    'v_y_im': _signed_info('v_y_im', 'Velocity y (axisymmetric: z), imaginary part', 'm/s', 'polar_y'),
    'T_abs': FieldInfo('T_abs', 'Temperature amplitude', unit='K', cmap='inferno', parity=''),
    'T_re': _signed_info('T_re', 'Temperature, real part', 'K', 'scalar'),
    'T_im': _signed_info('T_im', 'Temperature, imaginary part', 'K', 'scalar'),
    'rho': FieldInfo('rho', 'Density', unit='kg/m^3', cmap='cividis'),
    'sound_speed': FieldInfo('sound_speed', 'Sound speed', unit='m/s', cmap='cividis'),
}
_PRESSURE_FIELDS = ('p_abs', 'p_re', 'p_im')
_VELOCITY_FIELDS = ('v_abs', 'v_x_re', 'v_x_im', 'v_y_re', 'v_y_im')
_TEMPERATURE_FIELDS = ('T_abs', 'T_re', 'T_im')


@dataclass(frozen=True, eq=False)
class ThermoviscousBoundary:
    """One boundary feature: `target` an outer face name or int64 mesh edges, `mechanical` of MECHANICAL_KINDS,
    `thermal` of THERMAL_KINDS, `velocity` the complex (v_x, v_y) of a no-slip edge [m/s], `pressure` the complex p0 of
    a port [Pa]."""
    target: object
    mechanical: str
    thermal: str
    velocity: tuple = (0j, 0j)
    pressure: complex = 0j


@dataclass(frozen=True, eq=False)
class ThermoviscousProbe:
    point: np.ndarray
    element: int
    reference: np.ndarray
    record: HarmonicProbeRecord


def _host(array) -> np.ndarray:
    return np.asarray(to_host(array), dtype=np.float64)


def _number(value, what) -> complex:
    """A complex number of a boundary value (field-dependent values are refused: one value per feature)."""
    if callable(value):
        raise ValueError(f'thermoviscous_acoustics: {what} must be a number (no field expression)')
    value = complex(value)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError(f'thermoviscous_acoustics: {what} must be finite, got {value!r}')
    return value


class ThermoviscousAcousticsPhysics(DrivenPowerRecords, PhysicsSolver):
    """Frequency-domain thermoviscous acoustics on a fem.domain.TriangleDomain (module header): boundaries and probes
    are recorded by the definition callbacks, the pencil and its held values are built at finalize (and after a material
    change) and factorised once per frequency_response frequency."""

    name = 'thermoviscous_acoustics'
    type_label = 'thermoviscous_acoustics'
    material_schema = dict(THERMOVISCOUS_SCHEMA)
    coordinate_grids = ('cartesian',)
    conformal_locator = None
    grid_kind = TRIANGLE_MESH
    dimensions = 2
    faces = FACES_2D
    harmonic_coupling = None   # no monolithic coupling partner (the solid's structure_coupling reads this)

    def __init__(self, domain, linear_solver=None, *, viscosity, bulk_viscosity, conductivity, heat_capacity, gamma,
                 temperature=DEFAULT_TEMPERATURE, axisymmetric=False):
        if not (viscosity > 0.0 and bulk_viscosity >= 0.0 and conductivity >= 0.0 and heat_capacity > 0.0
                and gamma >= 1.0 and temperature > 0.0):
            raise ValueError(f'{self.type_label}: needs dynamic_viscosity > 0, bulk_viscosity >= 0, '
                             'thermal_conductivity >= 0, heat_capacity > 0, heat_capacity_ratio >= 1 and '
                             f'equilibrium_temperature > 0; got {viscosity!r}, {bulk_viscosity!r}, {conductivity!r}, '
                             f'{heat_capacity!r}, {gamma!r}, {temperature!r}')
        self.linear_solver = linear_solver
        self.viscosity, self.bulk_viscosity = float(viscosity), float(bulk_viscosity)
        self.conductivity, self.heat_capacity = float(conductivity), float(heat_capacity)
        self.gamma, self.temperature = float(gamma), float(temperature)
        self.thermal = self.gamma > 1.0 and self.conductivity > 0.0   # else T is dropped (module header)
        self._axisymmetric = bool(axisymmetric)
        self.finalize_notes = []
        self.prepare(domain)

    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register rho / sound_speed, the display maps and the per-element state (clears boundaries and probes); the
        system is built at finalize."""
        if domain.grid_kind != self.grid_kind:
            raise ValueError(f'{self._label()}: needs a {self.grid_kind} mesh, got {domain.grid_kind}')
        self._release_factor()
        self.domain = domain
        self.xp = domain.xp
        self.mesh = domain.mesh
        domain.materials.add_properties(self.material_schema)
        # display maps, kept (the sampler is cached by map identity): P2 v / T, P1 p (geometry order 2), P0 state
        self.full = lagrange_dofs(self.mesh, 2, geometry_order=2)
        self.full_p1 = lagrange_dofs(self.mesh, 1, geometry_order=2)
        self.element_map = lagrange_dofs(self.mesh, 0, geometry_order=2)
        self.fields = {name: self.xp.zeros(self.mesh.n_elements, dtype=DTYPE) for name in STATE_NAMES}
        self.boundaries = []
        self.frequency_probes = []
        self.space = None
        self.harmonic = None
        self._fixed = self._load = None
        self._active = None
        self._velocity_index = self._pressure_index = None   # positions of the space's dofs in the display maps
        self._dirty = True
        self._shown = None            # host (v (n_full, 2), p (n_full_p1,), T (n_full,) or None) display values
        self._omega = None
        self.last_frequency = None
        self._field_policy = None
        self._unpublished = None      # (frequency, solution) solved without showing its fields (field policy)
        self.n_frequency_solves = 0
        self.n_assemblies = 0
        self.assembly_seconds = 0.0   # host wall time of _build (space, pencil, held values, loads)

    def _release_factor(self) -> None:
        """Release the kept HarmonicSystem's factor (cuDSS / MUMPS / PARDISO memory outside the pools: release(), never
        left to the gc) before a rebuild, a prepare and at the end of a sweep."""
        from ...solvers.cudss_factor import release_factor
        harmonic = getattr(self, 'harmonic', None)
        if harmonic is not None and harmonic.factor is not None:
            release_factor(harmonic.factor)
            harmonic.factor = None

    def finalize(self) -> None:
        """Build the space, the pencil, the held values and the port loads (errors before the study)."""
        self._build()
        space = self.space
        fields = 'v, p, T' if space.thermal else 'v, p (no thermal coupling: T dropped)'
        self.finalize_notes = [f'Taylor-Hood P2-P1-P2 ({fields}), {int(self.harmonic.free_dofs.size):,} free of '
                               f'{space.n_dofs:,} unknowns, {int(self._active.sum()):,} fluid elements']

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Nothing: the frequency_response study drives the solves (solve_frequency_response)."""

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        state = dict(self.fields)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def set_conformal_boundaries(self, locator) -> None:
        """solver_defaults.conformal_boundaries: nothing to do (the elements follow the drawn outlines)."""

    @property
    def axisymmetric(self) -> bool:
        return self._axisymmetric

    @property
    def ring_angle(self) -> float:
        return 2.0 * math.pi

    def work_counters(self) -> dict:
        """Frequency solves, assemblies, assembly_seconds (factorisations are the 'linear' role's record; the private
        SuperLU without a runtime counts them here)."""
        return {'frequency_solves': self.n_frequency_solves, 'assemblies': self.n_assemblies,
                'assembly_seconds': self.assembly_seconds,
                'factorizations': 0 if self.harmonic is None else self.harmonic.factorizations}

    # --- definition API -----------------------------------------------------
    def add_wall(self, target, mechanical='no_slip', thermal='isothermal', velocity=None) -> None:
        """A wall on an outer face name or int64 mesh edges: mechanical 'no_slip' (v = velocity, default 0) or 'slip'
        (normal v = 0), thermal 'isothermal' (T = 0) or 'adiabatic'."""
        if mechanical not in ('no_slip', 'slip'):
            raise ValueError(f"{self._label()}: a wall is 'no_slip' or 'slip', got {mechanical!r}")
        if velocity is not None and mechanical != 'no_slip':
            raise ValueError(f'{self._label()}: a wall velocity needs a no_slip wall')
        velocity = (0j, 0j) if velocity is None else tuple(_number(value, 'wall velocity') for value in velocity)
        if len(velocity) != 2:
            raise ValueError(f'{self._label()}: a wall velocity has two components (v_x, v_y), got {len(velocity)}')
        self._add(ThermoviscousBoundary(self._target(target), mechanical, self._thermal_kind(thermal), velocity))

    def add_port(self, target, pressure) -> None:
        """A pressure port: traction -p0 n and the tangential velocity held 0, adiabatic (module header)."""
        self._add(ThermoviscousBoundary(self._target(target), 'port', 'adiabatic',
                                        pressure=_number(pressure, 'port pressure')))

    def add_frequency_probe(self, point, label='') -> HarmonicProbeRecord:
        """Record the complex p [Pa], v_x, v_y [m/s] and T [K] at a point [m] at every solved frequency."""
        point = np.asarray(point, dtype=np.float64).reshape(2)
        location = locator(self.mesh, 2).locate(point.reshape(1, 2))
        element = int(location.element[0])
        if element < 0:
            raise ValueError(f'{self._label()}: probe point {tuple(point.tolist())} m lies outside the mesh')
        record = HarmonicProbeRecord(PROBE_COMPONENTS, unit='SI', label=label or 'Probe')
        self.frequency_probes.append(ThermoviscousProbe(point, element, np.asarray(location.reference[0],
                                                                                   dtype=np.float64), record))
        return record

    def _target(self, target):
        if isinstance(target, str):
            if target not in self.faces:
                raise ValueError(f"{self._label()}: face must be one of {', '.join(self.faces)}, got {target!r}")
            if self._axisymmetric and target == 'x_lo':
                raise ValueError(f'{self._label()}: x_lo is the rotation axis (r = 0) in axisymmetric geometry: v_r '
                                 '= 0 holds there by construction, no boundary feature may select it')
            return target
        edges = np.unique(np.asarray(to_host(target), dtype=np.int64).ravel())
        if edges.size and (edges[0] < 0 or edges[-1] >= self.mesh.n_edges):
            raise ValueError(f'{self._label()}: boundary edges out of range [0, {self.mesh.n_edges})')
        return edges

    def _thermal_kind(self, thermal) -> str:
        if thermal not in THERMAL_KINDS:
            raise ValueError(f"{self._label()}: thermal must be one of {', '.join(THERMAL_KINDS)}, got {thermal!r}")
        if thermal == 'isothermal' and not self.thermal:
            raise ValueError(f'{self._label()}: an isothermal wall needs the temperature field, which is dropped '
                             '(heat_capacity_ratio 1 or thermal_conductivity 0): make the wall adiabatic')
        return thermal

    def _add(self, boundary) -> None:
        self.boundaries.append(boundary)
        self._dirty = True

    # --- build -------------------------------------------------------------------
    def _build(self) -> None:
        """Materials -> fluid elements, space, pencil (fem.thermoviscous), held values, port loads and the
        HarmonicSystem (one numeric factorisation per frequency); timed into assembly_seconds."""
        from ...fem.assembly import _to_csr
        from ..mechanics.frequency_response import FrequencyTerm, HarmonicSystem, SchurScaleTerm
        started = time.perf_counter()
        self._release_factor()   # the replaced factor goes before this pencil is assembled
        self.harmonic = None
        mesh = self.mesh
        materials = self.domain.materials
        rho, speed = _host(materials.rho), _host(materials.sound_speed)
        window = mesh.pml_faces == 0
        fluid = np.isfinite(rho) & np.isfinite(speed) & (rho > 0.0) & (speed > 0.0)
        missing = window & ~fluid
        if missing.any():
            raise ValueError(f'{self._label()}: {int(missing.sum()):,} of the {int(window.sum()):,} window elements '
                             'have no density rho > 0 or sound_speed > 0: every element is fluid here (air 1.2 '
                             'kg/m^3, 343 m/s); draw solid walls as the outline of the fluid, not as domains')
        active = window
        space = thermoviscous_space(mesh, active, thermal=self.thermal)
        s0, s1, coupling_rows = assemble_pencil(space, rho, speed, self.viscosity, self.bulk_viscosity,
                                                self.conductivity, self.heat_capacity, self.gamma, self.temperature,
                                                axisymmetric=self._axisymmetric)
        self.space, self._active = space, active
        held, fixed, load = self._held_and_load(space, active)
        free = ~held
        n = space.n_dofs
        runtime = self.linear_solver
        if runtime is not None:
            runtime.hint_unknowns(int(free.sum()))   # a cpu 'auto' decides SuperLU / PARDISO / MUMPS before the factor
        empty = _to_csr([], [], [], (n, n))
        self.harmonic = HarmonicSystem(s0, None, empty, free, runtime=runtime,
                                       terms=(FrequencyTerm(s1, lambda omega: 1j * omega, 'j omega S1'),),
                                       scale_terms=(SchurScaleTerm(coupling_rows),))
        self._fixed, self._load = fixed, load
        # display positions of the space's dofs (DofMap.global_ids sorted: one searchsorted each)
        self._velocity_index = np.searchsorted(self.full.global_ids, space.velocity.global_ids)
        self._pressure_index = np.searchsorted(self.full_p1.global_ids, space.pressure.maps[0].global_ids)
        for probe in self.frequency_probes:
            if not active[probe.element]:
                raise ValueError(f'{self._label()}: probe point {tuple(probe.point.tolist())} m lies outside the '
                                 'fluid')
        self.n_assemblies += 1
        self._dirty = False
        self.assembly_seconds += time.perf_counter() - started

    def _edges_of(self, boundary, active) -> np.ndarray:
        """Int64 mesh edges of a boundary (an outer face: its window edges), each touching a fluid element."""
        mesh = self.mesh
        edges = window_face_edges(mesh, boundary.target) if isinstance(boundary.target, str) else boundary.target
        if not edges.size:
            what = boundary.target if isinstance(boundary.target, str) else 'the selected outlines'
            raise ValueError(f'{self._label()}: a {boundary.mechanical} boundary on {what} has no mesh edge')
        pairs = mesh.edge_elements[edges]
        touching = ((pairs >= 0) & active[np.maximum(pairs, 0)]).any(axis=1)
        if not touching.all():
            raise ValueError(f'{self._label()}: {int((~touching).sum())} edge(s) of a {boundary.mechanical} boundary '
                             'touch no fluid element')
        return edges

    def _normal_axes(self, edges, what) -> tuple:
        """(axis (k,) int64 of each edge's normal, outward sign (k,) +-1 from its fluid element) of straight
        axis-aligned edges; ValueError for a curved or oblique edge."""
        mesh = self.mesh
        if np.any(mesh.edge_curve[edges] >= 0):
            raise ValueError(f'{self._label()}: a {what} edge lies on a curved boundary: slip, symmetry and port edges '
                             'must be straight and axis-aligned')
        ends = mesh.points[mesh.edges[edges]]                   # (k, 2, 2)
        extent = np.abs(ends[:, 1] - ends[:, 0])                # (k, 2)
        length = np.hypot(extent[:, 0], extent[:, 1])
        vertical = extent[:, 0] <= ALIGNMENT_RTOL * length      # normal along x
        horizontal = extent[:, 1] <= ALIGNMENT_RTOL * length    # normal along y
        if not np.all(vertical | horizontal):
            raise ValueError(f'{self._label()}: {int((~(vertical | horizontal)).sum())} {what} edge(s) are oblique: '
                             'slip, symmetry and port edges must be axis-aligned (their normal a coordinate axis)')
        axis = np.where(vertical, 0, 1).astype(np.int64)
        pairs = mesh.edge_elements[edges]
        owner = np.where((pairs[:, 0] >= 0) & self._active[np.maximum(pairs[:, 0], 0)], pairs[:, 0], pairs[:, 1])
        centroids = mesh.points[mesh.triangles[owner]].mean(axis=1)
        midpoints = ends.mean(axis=1)
        offset = midpoints[np.arange(len(edges)), axis] - centroids[np.arange(len(edges)), axis]
        return axis, np.where(offset >= 0.0, 1.0, -1.0)

    def _held_and_load(self, space, active) -> tuple:
        """(held bool (n,), fixed complex (n,), load complex (n,)) of the boundaries (module header: ports first, the
        holds' union, the later value wins) and the axis v_r = 0."""
        n = space.n_dofs
        held = np.zeros(n, dtype=bool)
        fixed = np.zeros(n, dtype=np.complex128)
        load = np.zeros(n, dtype=np.complex128)
        dofs = space.velocity

        def hold(unknowns, value=0j):
            held[unknowns] = True
            fixed[unknowns] = value

        ports = [boundary for boundary in self.boundaries if boundary.mechanical == 'port']
        others = [boundary for boundary in self.boundaries if boundary.mechanical != 'port']
        for boundary in ports + others:
            edges = self._edges_of(boundary, active)
            if boundary.mechanical == 'no_slip':
                scalar = dofs.edge_dofs(edges)
                for component in (0, 1):
                    hold(space.velocity_unknowns(scalar, component), boundary.velocity[component])
            else:
                axis, sign = self._normal_axes(edges, boundary.mechanical)
                for normal in (0, 1):
                    chosen = edges[axis == normal]
                    if not chosen.size:
                        continue
                    scalar = dofs.edge_dofs(chosen)
                    # slip: the normal component held; port: the tangential one
                    hold(space.velocity_unknowns(scalar, normal if boundary.mechanical == 'slip' else 1 - normal))
                if boundary.mechanical == 'port':
                    traction = np.zeros((2, self.mesh.n_edges))   # per mesh edge: -p0 n_x, -p0 n_y (unit p0)
                    traction[axis, edges] = -sign
                    unit = assemble_edge_traction(dofs, edges, traction[0], traction[1],
                                                  axisymmetric=self._axisymmetric)   # real: x p0 (complex) after
                    load[:space.pressure_offset] += boundary.pressure * unit
            if boundary.thermal == 'isothermal':
                hold(space.temperature_unknowns(dofs.edge_dofs(edges)))
        if self._axisymmetric:
            window = self.mesh.window
            if abs(window[0]) <= window_inset(window):   # the window reaches the axis r = 0: v_r = 0 there
                axis_edges = window_face_edges(self.mesh, 'x_lo')
                pairs = self.mesh.edge_elements[axis_edges]
                axis_edges = axis_edges[((pairs >= 0) & active[np.maximum(pairs, 0)]).any(axis=1)]
                hold(space.velocity_unknowns(dofs.edge_dofs(axis_edges), 0))
        return held, fixed, load

    # --- frequency_response study hooks ----------------------------------------
    def reset_frequency_response(self):
        """Forget the probe records of an earlier frequency_response run (the study calls it first)."""
        for probe in self.frequency_probes:
            probe.record.clear()
        self._field_policy = self._unpublished = None
        self._power_balance = DrivenPowerBalance()

    def plan_frequency_response(self, frequencies, options):
        """ReducedSweepSolver hook: 'direct' only (one numeric factorisation per frequency) -> None, the field policy
        kept."""
        method = options.get('method', 'direct')
        if method != 'direct':
            raise ValueError(f"{self._label()}: sweep_method '{method}' is not available: the reduced sweeps refuse "
                             "the frequency term j omega S1 of the pencil; use sweep_method 'direct'")
        self._field_policy = field_policy(options, frequencies)
        return None

    def solve_frequency_response(self, frequency):
        """v, p, T at frequency [Hz] > 0 (one complex symmetric factorisation of S0 + j omega S1 on the free unknowns),
        the probe records, and the fields where the field policy asks."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        if self._dirty or self.harmonic is None:
            self._build()
        omega = 2.0 * math.pi * frequency
        solution, product = self.harmonic.solve(omega, self._fixed, self._load)
        self._add_power_balance(frequency, solution, product - self._load)
        self.n_frequency_solves += 1
        self._record(frequency, solution)
        if wants_fields(self._field_policy, frequency):
            self._show(frequency, omega, solution)
            self._unpublished = None
        else:
            self._unpublished = (frequency, solution)

    def _add_power_balance(self, frequency, solution, residual) -> None:
        """Work of the ports' tractions and of the driven walls = viscous + thermal loss: (1/2) Re of the momentum rows
        times conj(v) and of the energy rows times -conj(T), in which the pressure terms and the inertia cancel by
        symmetry (fem.thermoviscous header: the rows of S0); time averages of velocity phasors, no factor omega."""
        space = self.space
        velocity, heat = slice(0, space.pressure_offset), slice(space.temperature_offset, None)
        flow = np.conj(solution[velocity])
        ports = 0.5 * flow * self._load[velocity]
        walls = 0.5 * np.conj(self._fixed[velocity]) * residual[velocity]
        dissipating = solution.copy()
        dissipating[space.pressure_offset:space.temperature_offset] = 0.0
        applied = self.harmonic.operator @ dissipating
        self._power_balance.add(
            frequency, {'ports': ports.real.sum(), 'walls': walls.real.sum()},
            {'viscous': 0.5 * float(np.sum(flow * applied[velocity]).real),
             'thermal': -0.5 * float(np.sum(np.conj(solution[heat]) * applied[heat]).real)},
            apparent=np.abs(ports).sum() + np.abs(walls).sum())

    def publish_frequency_response(self):
        """Show the last solved frequency when the field policy skipped it; release the factor (end of the sweep)."""
        unpublished, self._unpublished = self._unpublished, None
        if unpublished is not None:
            frequency, solution = unpublished
            self._show(frequency, 2.0 * math.pi * frequency, solution)
        self._release_factor()

    def _record(self, frequency, solution) -> None:
        """Probe values of a solution (P1 p, P2 v / T at the probe's reference point)."""
        if not self.frequency_probes:
            return
        space = self.space
        velocity, pressure, temperature = space.split(solution)
        dofs = space.velocity
        for probe in self.frequency_probes:
            position = int(dofs.element_position[probe.element])
            local = dofs.element_dofs[position]
            quadratic = lagrange_values(2, probe.reference[None, None, :])[0, 0]
            linear = lagrange_values(1, probe.reference[None, None, :])[0, 0]
            corners = space.pressure.element_table[probe.element]
            values = {'p': complex(pressure[corners] @ linear), 'v_x': complex(velocity[local, 0] @ quadratic),
                      'v_y': complex(velocity[local, 1] @ quadratic),
                      'T': 0j if temperature is None else complex(temperature[local] @ quadratic)}
            probe.record.record(frequency, values)

    def _show(self, frequency, omega, solution) -> None:
        """The display values of a solution on the full maps (0 off the fluid) and the per-element pressure state."""
        space = self.space
        velocity, pressure, temperature = space.split(solution)
        shown_velocity = np.zeros((self.full.n_dofs, 2), dtype=np.complex128)
        shown_velocity[self._velocity_index] = velocity
        shown_pressure = np.zeros(self.full_p1.n_dofs, dtype=np.complex128)
        shown_pressure[self._pressure_index] = pressure
        shown_temperature = None
        if temperature is not None:
            shown_temperature = np.zeros(self.full.n_dofs, dtype=np.complex128)
            shown_temperature[self._velocity_index] = temperature
        self._shown = (shown_velocity, shown_pressure, shown_temperature)
        self._omega, self.last_frequency = omega, frequency
        table = space.pressure.element_table   # (n_elements, 3), -1 off the fluid
        centroid = np.where(table >= 0, pressure[np.maximum(table, 0)], 0.0).mean(axis=1)
        xp = self.xp
        for name, values in (('p_abs', np.abs(centroid)), ('p_re', centroid.real), ('p_im', centroid.imag)):
            xp.copyto(self.fields[name], xp.asarray(values, dtype=DTYPE))

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) -----------------
    def solution_state(self, materials=False) -> dict:
        """Host copies of the shown solution (display values, omega, frequency, state fields; materials: rho /
        sound_speed too). RuntimeError while the last solved frequency is unpublished."""
        if self._unpublished is not None:
            raise RuntimeError(f'{self._label()}: the shown fields are not those of the last solved frequency '
                               f'({self._unpublished[0]:.6g} Hz, skipped by the field policy)')
        shown = None if self._shown is None else tuple(None if part is None else part.copy() for part in self._shown)
        state = {'shown': shown, 'omega': self._omega, 'last_frequency': self.last_frequency,
                 'fields': {name: host_copy(self.fields[name]) for name in STATE_NAMES}}
        if materials:
            state['materials'] = {name: host_copy(getattr(self.domain.materials, name))
                                  for name in self.material_schema}
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back (state fields and materials in place)."""
        shown = state['shown']
        self._shown = None if shown is None else tuple(None if part is None else part.copy() for part in shown)
        self._omega, self.last_frequency = state['omega'], state['last_frequency']
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)
        for name, values in state.get('materials', {}).items():
            write_host_into(getattr(self.domain.materials, name), values)
            self._dirty = True

    # --- display ---------------------------------------------------------------
    def field_elements(self, component):
        """Bool per element: the fluid elements (FieldData.active_triangles; None before the space is built)."""
        return self._active

    def fem_field(self, component) -> tuple:
        """(Lagrange DofMap, host float64 coefficients) of a display component: p on the full P1 map, v and T on the
        full P2 map (zeros before a solve; T zeros without thermal coupling), materials per element."""
        if component in self.material_schema:
            return self.element_map, _host(getattr(self.domain.materials, component))
        shown = self._shown
        if component in _PRESSURE_FIELDS:
            if shown is None:
                return self.full_p1, np.zeros(self.full_p1.n_dofs)
            return self.full_p1, _part(shown[1], component)
        if component in _VELOCITY_FIELDS:
            if shown is None:
                return self.full, np.zeros(self.full.n_dofs)
            velocity = shown[0]
            if component == 'v_abs':
                return self.full, np.sqrt(np.sum(np.abs(velocity) ** 2, axis=1))
            return self.full, _part(velocity[:, 'xy'.index(component[2])], component)
        if component in _TEMPERATURE_FIELDS:
            if shown is None or shown[2] is None:
                return self.full, np.zeros(self.full.n_dofs)
            return self.full, _part(shown[2], component)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self) -> str:
        if self.last_frequency is None:
            return 'not solved'
        return f'f = {self.last_frequency:.6g} Hz, solve {self.n_frequency_solves}'

    def field_dofs(self, name):
        """fem DofMap of state field `name` (the transfer contract): every one is per element (P0)."""
        if name not in self.state():
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map


def _part(values, component) -> np.ndarray:
    """Real part, imaginary part or modulus of complex values by the component's suffix."""
    part = component.rsplit('_', 1)[1]
    return {'re': values.real, 'im': values.imag, 'abs': np.abs(values)}[part]
