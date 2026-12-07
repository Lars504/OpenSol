"""magnetic_fields_transient on a planar triangle mesh (MagneticTransientFEMPhysics): curl(H(B)) + sigma dA/dt = J_z for
A_z by P1 Lagrange elements on the window, backward Euler in time, H(B) linear (mu_dc per axis) or Jiles-Atherton
hysteresis (hysteresis.JilesAtherton, component-wise) where a material sets ja_ms. Each step is a Newton loop on the
tangent dH/dB (one host factor per iteration through the 'linear' sparse_direct role; a linear model solves once and
keeps its factor while dt holds). Stranded coils (current waveform or an external circuit: core.circuit transient
ports, committed when the step converges), applied tangential H(t) on outer faces, insulation (A = 0, the default)
or perfect magnetic conductor (natural) faces. Eddy currents J = -sigma dA/dt (conductors joined at infinity: no
electric potential), except in solid conductors (SolidConductor: J = sigma (-dA/dt + u), u uniform per conductor,
from a voltage drive or a bordered row holding its net current). Permanent magnets: H = nu (B - B_r). Outputs per
element (P1: B constant per element): B, H, J_z, the eddy loss density and the
cumulative int H . dB (hysteresis plus stored energy; over a closed cycle the hysteresis loss); A_z nodal.
Rotating machines: one moving band (moving_band.MovingBand), an air annulus left out of the FEM and coupled
analytically between the rotor (meshed in its own frame, turning at the prescribed speed) and the stator; torque from
the band solution. Rotor fields, probes and loops are in the rotor frame (the displayed rotor does not turn)."""
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, MU0, TRIANGLE_MESH
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...fem.assembly import (assemble_edge_load, assemble_mass, assemble_stiffness, element_basis_integrals,
                             element_gradient_integrals, scatter_local)
from ...fem.dofs import lagrange_dofs
from ...fem.indicators import lagrange_at
from ...fem.renderer import FEMFieldRenderer
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import RecycledFactor, stranded_resistance
from .hysteresis import JA_PARAMETERS, JilesAtherton
from .materials import MAGNETIC_TRANSIENT_SCHEMA, REMANENCE_ARRAYS, TRANSIENT_OPERATOR_ARRAYS
from .moving_band import MovingBand
from .renderer import MAGNETIC_TRANSIENT_FIELD_INFOS

TRANSIENT_FIELD_NAMES = ('B_x', 'B_y', 'B_abs', 'H_x', 'H_y', 'J_z', 'q_eddy', 'w_hyst')
TRANSIENT_PROBE_COMPONENTS = ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z')
WAVEFORMS = ('constant', 'sine')
MIN_TANGENT_FRACTION = 1e-6     # dH/dB floor of the Newton tangent / nu0 (a vanishing slope would make K singular)
_SIDE_NORMALS = {'x_lo': (-1.0, 0.0), 'x_hi': (1.0, 0.0), 'y_lo': (0.0, -1.0), 'y_hi': (0.0, 1.0)}


def waveform_value(waveform, amplitude, frequency, phase, time) -> float:
    """amplitude ('constant', from t = 0+) or amplitude sin(2 pi f t + phase_deg) ('sine')."""
    if waveform == 'constant':
        return float(amplitude)
    if waveform == 'sine':
        return float(amplitude) * math.sin(2.0 * math.pi * float(frequency) * time + math.radians(float(phase)))
    raise ValueError(f'waveform must be one of {WAVEFORMS}, got {waveform!r}')


@dataclass(eq=False)
class TransientCoil:
    """Stranded coil: winding elements (host bool), turns, direction (+1: current along +z), waveform of the current
    (drive 'current') or an external circuit (drive 'circuit': circuit_current), its load per ampere (turns direction /
    S int phi, (n_dofs,)), area S [m^2], R_dc [Ohm]; current / voltage / flux_linkage of the last step."""
    name: str
    winding: np.ndarray
    turns: int
    direction: float
    waveform: str
    amplitude: float
    frequency: float
    phase: float
    fill_factor: float
    drive: str
    load: np.ndarray = None
    area: float = math.nan
    resistance: float = math.nan
    circuit_current: complex = 0j
    current: float = 0.0
    voltage: float = 0.0
    flux_linkage: float = 0.0

    def prescribed(self, time) -> float:
        return waveform_value(self.waveform, self.amplitude, self.frequency, self.phase, time)


@dataclass(eq=False)
class FieldBoundary:
    """Applied tangential H(t) = (H_x, H_y) x waveform on outer edges: its load per unit waveform (n_dofs,)."""
    name: str
    edges: np.ndarray
    load: np.ndarray
    waveform: str
    frequency: float
    phase: float

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, self.frequency, self.phase, time)


@dataclass(eq=False)
class SolidConductor:
    """Solid (massive) conductor with its own electric potential: J_z = sigma (-dA/dt + u) on its elements, u = V /
    thickness uniform over it; drive 'current' (net current I(t), u an unknown: one bordered row) or 'voltage' (V(t)
    across the thickness, u known). coupling = int sigma phi_i over it (n_dofs), conductance G = int sigma dA."""
    name: str
    mask: np.ndarray
    drive: str
    amplitude: float
    waveform: str
    frequency: float
    phase: float
    coupling: np.ndarray = None
    conductance: float = math.nan
    current: float = 0.0
    voltage: float = 0.0
    gradient: float = 0.0   # u [V/m] of the latest step

    def prescribed(self, time) -> float:
        return waveform_value(self.waveform, self.amplitude, self.frequency, self.phase, time)


@dataclass(eq=False)
class BHRecorder:
    """B-H loop at one window element and component: (H, B) per accepted step."""
    element: int
    axis: int
    H: list = field(default_factory=list)
    B: list = field(default_factory=list)
    times: list = field(default_factory=list)

    def loop_energy_density(self) -> float:
        """sum (H_k + H_k-1) / 2 (B_k - B_k-1) [J/m^3] from the demagnetised start."""
        H = np.concatenate(([0.0], self.H))
        B = np.concatenate(([0.0], self.B))
        return float(np.sum(0.5 * (H[1:] + H[:-1]) * np.diff(B)))

    def clear(self):
        self.H.clear()
        self.B.clear()
        self.times.clear()


class MagneticTransientFEMPhysics(PhysicsSolver):
    """Transient planar A_z on a fem.domain.TriangleDomain (P1, window elements; dofs no window element touches and
    the insulation edges held at 0): backward Euler with a Newton loop per step on the hysteretic elements."""

    name = 'magnetic'
    type_label = 'magnetic_fields_transient'
    material_schema = dict(MAGNETIC_TRANSIENT_SCHEMA)

    def __init__(self, domain, time_step: float, thickness: float = 1.0, nonlinear_tolerance: float = 1e-8,
                 nonlinear_max_iterations: int = 30, host_solver=None):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'{self.type_label}: thickness must be finite and > 0 m, got {thickness}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        self.time_step = float(time_step)
        self.thickness = float(thickness)
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self.circuit = None
        self.finalize_warnings = []
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Dof maps, element integrals and outer edges; clears coils, boundaries and probes; the state is at rest."""
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self.type_label} runs on triangle meshes, got {domain.grid_kind!r}')
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        self.window = np.asarray(mesh.pml_faces == 0, dtype=bool)
        if not self.window.any():
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.dofs = lagrange_dofs(mesh, 1)
        self.element_map = lagrange_dofs(mesh, 0)
        self.band = None
        self._band_elements = np.zeros(self.window.size, dtype=bool)
        self._set_active(self.window.copy())
        self._outer_edges = lagrange_dofs(mesh, 1, elements=self.window).boundary_edges()
        self._natural = np.zeros(mesh.n_edges, dtype=bool)   # PMC / applied-field edges (else insulation)
        self.coils, self.boundaries, self.probes, self.bh_loops = [], [], [], []
        self.conductors = []
        self._bordered = []          # the current-driven conductors (one border row each, in this order)
        self._element_gradient = np.zeros(0)   # (w,) u of each FEM element's solid conductor (0 elsewhere)
        self.values = np.zeros(self.dofs.n_dofs)
        self.time = 0.0
        self.n_steps = 0
        self._newton_iterations = 0
        self._linear_dirty = True
        self._operator_key = None    # (dt,) of the kept linear operator
        self._operator_revision = 0
        self._matrix_free = None
        self._ja = None
        self._hysteretic = np.zeros(0, dtype=np.int64)   # window positions of the hysteretic elements
        self._remanent = None        # (w, 2) nu B_r of the FEM elements, None without a remanence
        self._step_context = None    # (dt, A at the step start) during a step (circuit ports)
        self._energies = {'hysteresis_energy': 0.0, 'eddy_energy': 0.0, 'eddy_loss': 0.0}
        self._element_values = {name: np.zeros(mesh.n_elements) for name in TRANSIENT_FIELD_NAMES}
        self._state = {name: self.xp.zeros(mesh.n_elements, dtype=DTYPE) for name in TRANSIENT_FIELD_NAMES}
        self._loss_energy = np.zeros(mesh.n_elements)   # J/m^3 per element since the last take_loss_power
        self._loss_time = 0.0

    def _set_active(self, active) -> None:
        """The FEM elements (window minus a moving band) and their integrals; the last-step B / H reset (before the
        first step only)."""
        self.active = active
        self.elements = np.flatnonzero(active)
        measure, basis = element_basis_integrals(self.dofs, 2)
        self._area = measure[self.elements]                                       # (w,)
        self._basis = basis[self.elements]                                        # (w, 3) int phi
        self._gradient = element_gradient_integrals(self.dofs, 2)[self.elements]  # (w, 3, 2) int grad phi
        self._local_dofs = self.dofs.element_dofs[self.elements]                  # (w, 3)
        self._last_H = np.zeros((self.elements.size, 2))
        self._last_B = np.zeros((self.elements.size, 2))

    def finalize(self) -> None:
        """Materials, held dofs and coil data now (bad inputs fail before the first step); a circuit coil no
        external circuit names is an error."""
        unbound = [coil.name for coil in self.coils
                   if coil.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(coil))]
        if unbound:
            raise ValueError(f"{self._label()}: coil(s) {', '.join(unbound)} have drive 'circuit' but no "
                             'external_circuit feature names them')
        self._build_linear()

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & set(JA_PARAMETERS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: Jiles-Atherton parameters cannot change during a run (the '
                                 'hysteresis state would lose its meaning)')
            self._ja = None   # rebuilt from the new arrays (demagnetised) at the next build
            self._hysteretic = np.zeros(0, dtype=np.int64)
            self._linear_dirty = True
        if names & (TRANSIENT_OPERATOR_ARRAYS | set(REMANENCE_ARRAYS)):
            self._linear_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0 (A, hysteresis state, energies, circuit) and clear
        the probe series."""
        for probe, _element, _reference in self.probes:
            probe.clear()
        for loop in self.bh_loops:
            loop.clear()
        self.values = np.zeros(self.dofs.n_dofs)
        self.time = 0.0
        self.n_steps = 0
        self._energies = {'hysteresis_energy': 0.0, 'eddy_energy': 0.0, 'eddy_loss': 0.0}
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        self._last_H[...] = 0.0
        self._last_B[...] = 0.0
        self._element_values = {name: np.zeros(self.window.size) for name in TRANSIENT_FIELD_NAMES}
        for name in TRANSIENT_FIELD_NAMES:
            self._state[name][...] = 0.0
        for coil in self.coils:
            coil.current = coil.voltage = coil.flux_linkage = 0.0
            coil.circuit_current = 0j
        for conductor in self.conductors:
            conductor.current = conductor.voltage = conductor.gradient = 0.0
        self._element_gradient[...] = 0.0
        if self._ja is not None:
            self._ja.reset()
        if self.band is not None:
            self.band.clear()
        self._linear_dirty = True
        if self.circuit is not None:
            self.circuit.reset()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """One backward-Euler step over [t, t + dt] (fields, probes and coil values belong to t + dt); dt None / inf:
        only a probe sample at t (end-of-run flush)."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt):
            self._record_probes(t)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a step needs dt > 0, got {dt}')
        self._advance(t + float(dt), float(dt))
        self._record_probes(t + float(dt))

    def dt_limit(self) -> float:
        return self.time_step

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx'):
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def take_loss_power(self, out) -> bool:
        """Heat-coupling port (magnetic_transient_heat_loss): write the mean loss density [W/m^3] per element since
        the last call into out ((n_elements,) on the backend), then restart the window; False (out untouched) when no
        step ran since. Loss = sigma (dA/dt)^2 of every active element plus the step work int H . dB of the hysteretic
        elements: over whole periods of a periodic drive the hysteresis loss, over other windows it also holds that
        window's change of stored energy (either sign). Each call restarts the window: one reader per physics."""
        if not self._loss_time > 0.0:
            return False
        out[...] = self.xp.asarray(self._loss_energy / self._loss_time, dtype=DTYPE)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def renderer(self):
        def label():
            return f't = {self.time:.4g} s, step {self.n_steps}'
        return FEMFieldRenderer(self, 'magnetic', MAGNETIC_TRANSIENT_FIELD_INFOS, label)

    @property
    def n_solves(self) -> int:
        return self.n_steps

    @property
    def host_factor_bytes(self):
        return self._factor.factor_bytes

    def scalars(self) -> dict:
        """hysteresis_energy [J] (cumulative int H . dB over the hysteretic elements, x thickness), eddy_energy [J]
        (cumulative), eddy_loss [W] (last step), per coil <coil>_current / _voltage / _flux_linkage, per solid
        conductor <conductor>_current / _voltage, a moving band's <band>_torque [N m] and <band>_angle [deg]; {} before
        a step."""
        if self.n_steps == 0:
            return {}
        values = dict(self._energies)
        for coil in self.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.voltage,
                           f'{coil.name}_flux_linkage': coil.flux_linkage})
        for conductor in self.conductors:
            values.update({f'{conductor.name}_current': conductor.current,
                           f'{conductor.name}_voltage': conductor.voltage})
        if self.band is not None:
            values.update({f'{self.band.name}_torque': self.band.torque,
                           f'{self.band.name}_angle': self.band.angles[-1]})
        return values

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations}
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        if self._matrix_free is None:
            return None
        solver = self.host_solver
        return (f'{solver.back_end} P1 triangles, {self._free.size:,} unknowns, {self.n_steps} steps, '
                f'{self._newton_iterations} Newton iterations, {solver.n_factorizations} factorisations, '
                f'{solver.n_recycled_solves} recycled')

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_natural(self, edges) -> None:
        """Perfect magnetic conductor (n x H = 0, natural) on outer edges (unselected outer edges stay insulation)."""
        edges = self._outer(edges, 'perfect_magnetic_conductor')
        self._natural[edges] = True
        self._linear_dirty = True

    def set_insulation(self, edges) -> None:
        """Magnetic insulation (A_z = 0) on outer edges, the default: undoes an earlier natural feature there (an
        applied-field load on them then lands on held dofs only)."""
        edges = self._outer(edges, 'magnetic_insulation')
        self._natural[edges] = False
        self._linear_dirty = True

    def add_field_boundary(self, name, edges_by_side, H_x, H_y, waveform='sine', frequency=50.0, phase=0.0):
        """Applied tangential H (amplitudes H_x, H_y [A/m] x the waveform) on outer edges {side: edges}: the natural
        load -int (n x H)_z phi ds; the edges become natural."""
        load = np.zeros(self.dofs.n_dofs)
        selected = []
        for side, edges in edges_by_side.items():
            edges = self._outer(edges, f"magnetic_field '{name}'")
            normal_x, normal_y = _SIDE_NORMALS[side]
            coefficient = normal_y * float(H_x) - normal_x * float(H_y)
            if coefficient:
                load += assemble_edge_load(self.dofs, edges, coefficient)
            selected.append(edges)
        edges = np.unique(np.concatenate(selected)) if selected else np.zeros(0, dtype=np.int64)
        waveform_value(waveform, 1.0, frequency, phase, 0.0)   # validates the waveform
        self._natural[edges] = True
        boundary = FieldBoundary(name, edges, load, waveform, float(frequency), float(phase))
        self.boundaries.append(boundary)
        self._linear_dirty = True
        return boundary

    def add_coil(self, name, mask, turns=1, direction='+z', current=1.0, waveform='sine', frequency=50.0, phase=0.0,
                 fill_factor=1.0, drive='current') -> TransientCoil:
        """Stranded coil side on the masked window elements: J_z = direction turns I / S (no eddy current there)."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if direction not in ('+z', '-z') or drive not in ('current', 'circuit'):
            raise ValueError(f"coil '{name}': direction must be '+z' / '-z' and drive 'current' / 'circuit'")
        waveform_value(waveform, 1.0, frequency, phase, 0.0)
        winding = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not winding.any():
            raise ValueError(f"coil '{name}' selects no window element")
        coil = TransientCoil(name, winding, int(turns), 1.0 if direction == '+z' else -1.0, waveform, float(current),
                             float(frequency), float(phase), float(fill_factor), drive)
        self.coils.append(coil)
        self._linear_dirty = True
        return coil

    def add_solid_conductor(self, name, mask, drive='current', current=0.0, voltage=0.0, waveform='constant',
                            frequency=50.0, phase=0.0) -> SolidConductor:
        """Solid conductor on the masked window elements with its own potential gradient u: drive 'current' holds
        its net current at the waveform x current (0: an isolated conductor, eddy currents only), 'voltage' applies
        the waveform x voltage across the thickness. Every element needs sigma_dc > 0 (checked at the build)."""
        if drive not in ('current', 'voltage'):
            raise ValueError(f"solid conductor '{name}': drive must be 'current' or 'voltage', got {drive!r}")
        if any(conductor.name == name for conductor in self.conductors):
            raise ValueError(f"{self._label()}: two solid conductors named '{name}'")
        waveform_value(waveform, 1.0, frequency, phase, 0.0)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            raise ValueError(f"solid conductor '{name}' selects no window element")
        conductor = SolidConductor(name, elements, drive, float(current if drive == 'current' else voltage),
                                   waveform, float(frequency), float(phase))
        self.conductors.append(conductor)
        self._linear_dirty = True
        return conductor

    def add_probe_at(self, point, component='B_abs') -> FieldProbe:
        """Record a TRANSIENT_PROBE_COMPONENTS value at (x, y) [m] after every step."""
        if component not in TRANSIENT_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {TRANSIENT_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        element, reference = self._locate(point)
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, reference))
        return probe

    def add_bh_loop(self, point, axis='x') -> BHRecorder:
        """B-H loop (component axis 'x' / 'y') of the element at (x, y) [m], one point per step."""
        if axis not in ('x', 'y'):
            raise ValueError(f"bh_loop axis must be 'x' or 'y', got {axis!r}")
        element, _ = self._locate(point)
        recorder = BHRecorder(element, 'xy'.index(axis))
        self.bh_loops.append(recorder)
        return recorder

    def add_moving_band(self, name, centre, r_inner, r_outer, speed_rpm=0.0, initial_angle=0.0,
                        harmonics=0) -> MovingBand:
        """The rotating machine's air gap: window elements whose centroid lies between r_inner and r_outer about
        centre (an air annulus whose two circles are mesh lines: draw circle objects of those radii) leave the FEM and
        couple rotor (inside) and stator (outside) analytically; the rotor turns at speed_rpm from initial_angle
        [deg]. One band per physics, before the first step."""
        if self.band is not None:
            raise ValueError(f"{self._label()}: one moving band per physics ('{self.band.name}' exists)")
        if self.n_steps:
            raise ValueError(f'{self._label()}: a moving band must exist before the first step')
        band = MovingBand(name, centre, r_inner, r_outer, speed_rpm, initial_angle, harmonics)
        radius, _ = band.polar(self.domain.host_centroids(clamp_to_physical=False))
        inside = self.window & (radius > band.r_inner) & (radius < band.r_outer)
        if not inside.any():
            raise ValueError(f"moving band '{name}': no window element has its centroid between the radii")
        self.band = band
        self._band_elements = inside
        self._set_active(self.window & ~inside)
        self._linear_dirty = True
        return band

    def fem_field(self, component) -> tuple:
        """(DofMap, host values): A_z nodal, the rest per element."""
        if component == 'A_z':
            return self.dofs, self.values
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps,
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'energies': dict(self._energies), 'last_H': self._last_H.copy(), 'last_B': self._last_B.copy(),
                 'ja_state': None if self._ja is None else self._ja.state,
                 'coils': [(coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current)
                           for coil in self.coils],
                 'band': None if self.band is None else self.band.torque,
                 'loss_window': (self._loss_energy.copy(), self._loss_time),
                 'conductors': [(conductor.current, conductor.voltage, conductor.gradient)
                                for conductor in self.conductors],
                 'element_gradient': self._element_gradient.copy()}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        self.values = state['values'].copy()
        self.time, self.n_steps = state['time'], state['n_steps']
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._energies = dict(state['energies'])
        loss_energy, self._loss_time = state['loss_window']
        self._loss_energy = loss_energy.copy()
        self._last_H, self._last_B = state['last_H'].copy(), state['last_B'].copy()
        if (state['ja_state'] is None) != (self._ja is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their hysteretic elements')
        if self._ja is not None:
            self._ja.accept(state['ja_state'])
        for coil, values in zip(self.coils, state['coils']):
            coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current = values
        for conductor, values in zip(self.conductors, state['conductors']):
            conductor.current, conductor.voltage, conductor.gradient = values
        self._element_gradient = state['element_gradient'].copy()
        if self.band is not None:
            self.band.torque = state['band']
        for name in TRANSIENT_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(coil, column, voltage_scale, series, offset)] of the circuit coils in the current step: V = R I +
        thickness (load . A - load . A_start) / dt."""
        dt, start = self._step_context
        scale = self.thickness / dt
        border = np.zeros(len(self._bordered))   # the conductor rows: no coil term
        return [(coil, np.concatenate((coil.load[self._free], border)), scale, coil.resistance,
                 -scale * float(coil.load @ start)) for coil in self.coils if coil.drive == 'circuit']

    def circuit_solve(self, rhs) -> np.ndarray:
        return self._factor.solve(self._matrix_free, rhs, self._operator_revision)

    # --- internals ----------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _outer(self, edges, what) -> np.ndarray:
        edges = np.unique(np.asarray(edges, dtype=np.int64))
        if edges.size == 0 or not np.isin(edges, self._outer_edges).all():
            raise ValueError(f'{self._label()}: {what} needs outer window edges')
        return edges

    def _locate(self, point) -> tuple:
        location = self.domain.located(np.asarray(point, dtype=np.float64).reshape(-1)[:2].reshape(1, 2)).location
        element = int(location.element[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f'{self._label()}: point {tuple(point)} lies outside the window elements')
        return element, np.array(location.reference[0], dtype=np.float64)

    def _material_arrays(self) -> dict:
        names = ['mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx']
        present = self.domain.materials.property_names()
        names += [name for name in (*JA_PARAMETERS, *REMANENCE_ARRAYS) if name in present]
        return {name: getattr(self.domain.materials, name) for name in names}

    def _host_material(self, name):
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[self.elements]

    def _build_linear(self):
        """Linear reluctivities, conductivities, the hysteresis model (first build only), held dofs, coil loads and
        resistances; the operator follows at the next step."""
        mu = np.stack([self._host_material('mu_dc_xx'), self._host_material('mu_dc_yy')], axis=1)
        sigma = self._host_material('sigma_dc_xx')
        if not (np.isfinite(mu).all() and (mu > 0.0).all()):
            raise ValueError(f'{self._label()}: mu_dc must be finite and > 0 in every window element')
        if not (np.isfinite(sigma).all() and (sigma >= 0.0).all()):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0 in every window element')
        self._nu = 1.0 / (MU0 * mu)
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            if (winding & coil.winding).any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' overlaps another coil")
            winding |= coil.winding
        self._sigma_eddy = np.where(winding[self.elements], 0.0, sigma)
        names = self.domain.materials.property_names()
        if 'ja_ms' in names and self._ja is None:
            ms = self._host_material('ja_ms')
            hysteretic = np.flatnonzero(ms > 0.0)
            if hysteretic.size:
                parameters = [self._host_material(name)[hysteretic] if name in names
                              else np.full(hysteretic.size, math.nan) for name in JA_PARAMETERS]
                self._ja = JilesAtherton(*parameters, label=f"{self._label()} Jiles-Atherton")
                self._hysteretic = hysteretic
        self._remanent = None
        if any(name in names for name in REMANENCE_ARRAYS):
            remanence = np.stack([self._host_material(name) if name in names else np.zeros(self.elements.size)
                                  for name in REMANENCE_ARRAYS], axis=1)
            if not np.isfinite(remanence).all():
                raise ValueError(f'{self._label()}: remanence must be finite in every window element')
            if (remanence[self._hysteretic] != 0.0).any():
                raise ValueError(f'{self._label()}: an element has both ja_ms and a remanence (a hysteretic permanent '
                                 'magnet is not modelled)')
            if remanence.any():
                self._remanent = self._nu * remanence
        if self.band is not None:
            self._bind_band(winding, names)
        coefficient = np.zeros(self.window.size)
        coefficient[self.elements] = self._sigma_eddy
        self._mass = assemble_mass(self.dofs, coefficient, elements=self.active).tocsr()
        self._bind_conductors(winding)
        held = np.ones(self.dofs.n_dofs, dtype=bool)
        held[self._local_dofs.ravel()] = False
        insulation = self._outer_edges[~self._natural[self._outer_edges]]
        held[self.dofs.edge_dofs(insulation)] = True
        free = np.flatnonzero(~held)
        if insulation.size == 0 and not (self._sigma_eddy > 0.0).any() and free.size:
            free = free[1:]   # all-natural and no conductor: A is fixed up to a constant (B unaffected)
        self.host_solver.hint_unknowns(free.size)
        if self.host_solver.back_end not in CUDSS_BACK_ENDS and free.size > SPLU_LIMIT_UNKNOWNS:
            raise ValueError(f'{self._label()}: {free.size:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the '
                             'host direct solver')
        self._free = free
        for coil in self.coils:
            positions = coil.winding[self.elements]
            area = float(self._area[positions].sum())
            coil.area = area
            coil.load = scatter_local(self.dofs.n_dofs, self._local_dofs[positions],
                                      coil.direction * coil.turns / area * self._basis[positions])
            coil.resistance = stranded_resistance(coil.turns, coil.fill_factor, area,
                                                  self._area[positions] * self.thickness, sigma[positions])
        self._operator_key = None
        self._linear_dirty = False

    def _bind_conductors(self, winding) -> None:
        """Coupling vectors int sigma phi and conductances of the solid conductors (sigma constant per element, so
        sigma_e int phi); each must lie on FEM elements with sigma_dc > 0, off the windings, the band and the other
        conductors. The current-driven ones get the border rows."""
        claimed = winding.copy()
        self._element_gradient = np.zeros(self.elements.size)
        for conductor in self.conductors:
            label = f"solid conductor '{conductor.name}'"
            if (conductor.mask & claimed).any():
                raise ValueError(f'{self._label()}: {label} overlaps a coil or another solid conductor')
            if (conductor.mask & self._band_elements).any():
                raise ValueError(f'{self._label()}: {label} lies in the moving band annulus')
            claimed |= conductor.mask
            positions = conductor.mask[self.elements]
            sigma = self._sigma_eddy[positions]
            if not (sigma > 0.0).all():
                raise ValueError(f'{self._label()}: {label} has {int((sigma <= 0.0).sum())} elements without '
                                 'sigma_dc > 0 (its conductance would vanish there)')
            conductor.coupling = scatter_local(self.dofs.n_dofs, self._local_dofs[positions],
                                               sigma[:, None] * self._basis[positions])
            conductor.conductance = float(np.sum(sigma * self._area[positions]))
        self._bordered = [conductor for conductor in self.conductors if conductor.drive == 'current']

    def _bind_band(self, winding, names) -> None:
        """Check the band (air: mu_dc 1, no sigma_dc, no hysteresis, coil, loop or A_z probe in it; its two circles
        mesh lines; every FEM element inside the inner circle (rotor) or outside the outer one (stator)) and bind its
        circle dofs."""
        band = self.band
        label = f"moving band '{band.name}'"
        inside = np.flatnonzero(self._band_elements)

        def full(name):
            return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[inside]
        air = ((np.abs(full('mu_dc_xx') - 1.0) <= 1e-6) & (np.abs(full('mu_dc_yy') - 1.0) <= 1e-6)
               & (full('sigma_dc_xx') == 0.0))
        if 'ja_ms' in names:
            air &= full('ja_ms') <= 0.0
        for name in REMANENCE_ARRAYS:
            if name in names:
                air &= full(name) == 0.0
        if not air.all():
            raise ValueError(f'{label}: the band annulus must be air (mu_dc 1, no sigma_dc, no Jiles-Atherton, no '
                             'remanence); '
                             f'{int((~air).sum())} of its elements are not')
        if (winding & self._band_elements).any():
            raise ValueError(f'{label}: a coil lies in the band annulus')
        if any(not self.active[loop.element] for loop in self.bh_loops) or any(
                probe.field_component == 'A_z' and not self.active[element] for probe, element, _ in self.probes):
            raise ValueError(f'{label}: bh_loop and A_z probes need a point outside the band annulus')
        points = self.dofs.dof_points()
        radius, _ = band.polar(points)
        tolerance = 1e-3 * (band.r_outer - band.r_inner)
        shared = np.intersect1d(np.unique(self.dofs.element_dofs[inside]), np.unique(self._local_dofs))
        on_inner = np.abs(radius[shared] - band.r_inner) <= tolerance
        on_outer = np.abs(radius[shared] - band.r_outer) <= tolerance
        if not (on_inner | on_outer).all():
            raise ValueError(f'{label}: the band meets the other elements off its circles r = {band.r_inner:g} and '
                             f'{band.r_outer:g} m: draw circle objects of exactly these radii about the centre so both '
                             'are mesh lines')
        element_radius = radius[self._local_dofs]
        rotor = (element_radius <= band.r_inner + tolerance).all(axis=1)
        stator = (element_radius >= band.r_outer - tolerance).all(axis=1)
        if not (rotor | stator).all():
            raise ValueError(f'{label}: {int((~(rotor | stator)).sum())} elements straddle the band circles')
        inner, outer = shared[on_inner], shared[on_outer]
        band.bind(inner, points[inner], outer, points[outer])

    def _flux(self, values) -> np.ndarray:
        """(w, 2) element B = (dA/dy, -dA/dx) of nodal A."""
        local = values[self._local_dofs]
        gradient = np.einsum('wnc,wn->wc', self._gradient, local) / self._area[:, None]
        return np.stack([gradient[:, 1], -gradient[:, 0]], axis=1)

    def _constitutive(self, values) -> tuple:
        """(B, H, tangent dH/dB per component, trial hysteresis state or None) at nodal A."""
        B = self._flux(values)
        H = self._nu * B
        if self._remanent is not None:   # permanent magnets: H = nu (B - B_r), the same tangent
            H -= self._remanent
        tangent = self._nu.copy()
        trial = None
        if self._ja is not None:
            positions = self._hysteretic
            H_h, slope, trial = self._ja.evaluate(B[positions])
            H[positions] = H_h
            tangent[positions] = np.maximum(slope, MIN_TANGENT_FRACTION / MU0)
        return B, H, tangent, trial

    def _operator(self, tangent, dt, theta):
        """Assemble K(tangent) + M_sigma / dt on the FEM elements plus the band block at rotor angle theta, its free
        block for the factor; new revision."""
        coefficient = np.zeros((self.window.size, 2))
        coefficient[self.elements] = tangent[:, ::-1]   # int nu_y dA/dx dphi/dx + nu_x dA/dy dphi/dy
        operator = assemble_stiffness(self.dofs, coefficient, elements=self.active) + self._mass / dt
        if self.band is not None:
            self._band_full = self.band.matrix(theta, self.dofs.n_dofs)
            operator = operator + self._band_full
        operator = operator.tocsr()
        self._operator_full = operator
        self._matrix_free = operator[self._free][:, self._free].tocsr()
        if self._bordered:
            self._matrix_free = self._with_border(self._matrix_free, dt)
        self._operator_revision += 1
        if self.circuit is not None:
            self.circuit.operator_changed()

    def _with_border(self, matrix, dt):
        """The free block bordered by one row / column per current-driven conductor (unknown w = u dt, symmetric):
        column -coupling / dt, diagonal G / dt; the row reads -coupling . A / dt + G w / dt = I - coupling . A0 / dt."""
        import scipy.sparse   # lazy, as circuit.bordered_system
        columns = scipy.sparse.csr_matrix(np.stack([-conductor.coupling[self._free] / dt
                                                    for conductor in self._bordered], axis=1))
        diagonal = scipy.sparse.diags([conductor.conductance / dt for conductor in self._bordered])
        return scipy.sparse.bmat([[matrix, columns], [columns.T, diagonal]], format='csr')

    def _prescribed_load(self, time) -> np.ndarray:
        """Coil, applied-field and voltage-driven conductor loads (coupling x V(t) / thickness) at `time`."""
        load = np.zeros(self.dofs.n_dofs)
        for coil in self.coils:
            if coil.drive == 'current':
                load += coil.prescribed(time) * coil.load
        for boundary in self.boundaries:
            load += boundary.factor(time) * boundary.load
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                load += conductor.prescribed(time) / self.thickness * conductor.coupling
        return load

    def _border_rhs(self, time, start, dt) -> np.ndarray:
        """Border rows of the current-driven conductors: I(t) - coupling . A_start / dt."""
        return np.array([conductor.prescribed(time) - float(conductor.coupling @ start) / dt
                         for conductor in self._bordered])

    def _set_conductors(self, values, start, time, dt, border) -> None:
        """Gradient u, voltage u thickness and net current -coupling . (A - A_start) / dt + G u of every conductor
        after the step (border: the w = u dt of the current-driven ones); the per-element gradient."""
        bordered = {id(conductor): k for k, conductor in enumerate(self._bordered)}
        self._element_gradient[...] = 0.0
        for conductor in self.conductors:
            if conductor.drive == 'current':
                gradient = float(border[bordered[id(conductor)]]) / dt
            else:
                gradient = conductor.prescribed(time) / self.thickness
            conductor.gradient = gradient
            conductor.voltage = gradient * self.thickness
            conductor.current = (-float(conductor.coupling @ (values - start)) / dt
                                 + conductor.conductance * gradient)
            self._element_gradient[conductor.mask[self.elements]] = gradient

    def _advance(self, time, dt):
        """Newton loop of one backward-Euler step; commit hysteresis and circuit states, publish."""
        if self._linear_dirty:
            self._build_linear()
        start = self.values.copy()
        values = start.copy()
        load = self._prescribed_load(time)
        self._step_context = (dt, start)
        hysteretic = self._ja is not None
        theta = None if self.band is None else self.band.angle(time)
        converged = False
        for iteration in range(1, self.max_iterations + 1):
            self._newton_iterations += 1
            _, H, tangent, _ = self._constitutive(values)
            if hysteretic or self._operator_key != (dt, theta):
                self._operator(tangent, dt, theta)
                self._operator_key = (dt, theta)
            internal = scatter_local(self.dofs.n_dofs, self._local_dofs,
                                     H[:, 0, None] * self._gradient[:, :, 1] - H[:, 1, None] * self._gradient[:, :, 0])
            residual = internal + self._mass @ (values - start) / dt - load
            if self.band is not None:
                residual = residual + self._band_full @ values
            rhs = (self._operator_full @ values - residual)[self._free]
            if self._bordered:   # the conductor terms cancel from the A rows of J z - R(z) (affine in w)
                rhs = np.concatenate((rhs, self._border_rhs(time, start, dt)))
            if self.circuit is None:
                solution = self._factor.solve(self._matrix_free, rhs, self._operator_revision)
            else:
                solution = self.circuit.solve_transient(self, None, rhs, time, dt)
            updated = np.zeros(self.dofs.n_dofs)
            updated[self._free] = np.real(solution[:self._free.size])
            border = np.real(solution[self._free.size:self._free.size + len(self._bordered)])
            change = float(np.linalg.norm(updated - values)) / max(float(np.linalg.norm(updated)),
                                                                   float(np.linalg.norm(start)), 1e-300)
            values = updated
            if not hysteretic or change <= self.tolerance:
                converged = True
                break
        if not converged:
            raise RuntimeError(f'{self._label()}: the Newton loop of the step to t = {time:.6g} s did not converge in '
                               f'{self.max_iterations} iterations (last relative change {change:.3g}); use a smaller '
                               'time_step or raise nonlinear_max_iterations')
        B, H, _, trial = self._constitutive(values)
        if trial is not None:
            self._ja.accept(trial)
        if self.circuit is not None:
            self.circuit.commit()
        self._set_conductors(values, start, time, dt, border)
        self._finish_step(values, start, B, H, time, dt)

    def _finish_step(self, values, start, B, H, time, dt):
        """Energies, coil values, element fields, B-H loops of an accepted step."""
        rate = (values - start) / dt
        eddy = float(rate @ (self._mass @ rate))   # int sigma (-dA/dt + u)^2 dA per metre
        for conductor in self.conductors:
            eddy += conductor.gradient * (conductor.conductance * conductor.gradient
                                          - 2.0 * float(conductor.coupling @ rate))
        work =0.5 * np.einsum('wc,wc->w', H + self._last_H, B - self._last_B) * self._area
        positions = self._hysteretic
        self._energies['hysteresis_energy'] += self.thickness * float(work[positions].sum())
        self._energies['eddy_energy'] += self.thickness * eddy * dt
        self._energies['eddy_loss'] = self.thickness * eddy
        for coil in self.coils:
            current = coil.prescribed(time) if coil.drive == 'current' else float(np.real(coil.circuit_current))
            linkage = self.thickness * float(coil.load @ values)
            coil.voltage = coil.resistance * current + (linkage - self.thickness * float(coil.load @ start)) / dt
            coil.current, coil.flux_linkage = current, linkage
        fields = self._element_values
        count = self.window.size
        elements = self.elements
        density = np.zeros(count)
        for coil in self.coils:
            density[coil.winding] += coil.direction * coil.turns * coil.current / coil.area
        gradient = self._element_gradient   # u of the solid conductors (0 elsewhere)
        eddy_density = self._sigma_eddy * (gradient - rate[self._local_dofs] @ np.full(3, 1.0 / 3.0))
        density[elements] += eddy_density
        previous_w = fields['w_hyst'][elements]
        for name, value in (('B_x', B[:, 0]), ('B_y', B[:, 1]), ('B_abs', np.hypot(B[:, 0], B[:, 1])),
                            ('H_x', H[:, 0]), ('H_y', H[:, 1])):
            fields[name] = np.zeros(count)
            fields[name][elements] = value
        fields['J_z'] = density
        local_rate = rate[self._local_dofs]
        # exact P1 element mean of sigma (u - sum r_i phi_i)^2: int (sum r_i phi_i)^2 = area (sum r_i^2 + (sum r_i)^2)
        # / 12, int phi_i = area / 3
        rate_sum = local_rate.sum(axis=1)
        q_eddy = np.zeros(count)
        q_eddy[elements] = self._sigma_eddy * ((np.einsum('wi,wi->w', local_rate, local_rate) + rate_sum ** 2) / 12.0
                                               - 2.0 * gradient * rate_sum / 3.0 + gradient ** 2)
        fields['q_eddy'] = q_eddy
        w_hyst = np.zeros(count)
        w_hyst[elements] = previous_w + work / self._area
        fields['w_hyst'] = w_hyst
        self._loss_energy[elements] += dt * q_eddy[elements]
        hysteretic = elements[positions]
        self._loss_energy[hysteretic] += work[positions] / self._area[positions]
        self._loss_time += dt
        if self.band is not None:
            theta = self.band.angle(time)
            self.band.record(time, theta, self.band.torque_of(values, theta, self.thickness))
            inside = self._band_elements
            flux_x, flux_y = self.band.flux_at(self.domain.host_centroids(clamp_to_physical=False)[inside], values,
                                               theta)
            for name, value in (('B_x', flux_x), ('B_y', flux_y), ('B_abs', np.hypot(flux_x, flux_y)),
                                ('H_x', flux_x / MU0), ('H_y', flux_y / MU0)):
                fields[name][inside] = value
        self._last_H, self._last_B = H, B
        self.values = values
        self.time = time
        self.n_steps += 1
        for loop in self.bh_loops:
            position = int(np.searchsorted(elements, loop.element))
            loop.H.append(float(H[position, loop.axis]))
            loop.B.append(float(B[position, loop.axis]))
            loop.times.append(time)
        xp = self.xp
        for name in TRANSIENT_FIELD_NAMES:
            self._state[name][...] = xp.asarray(fields[name], dtype=DTYPE)

    def _record_probes(self, time) -> None:
        for probe, element, reference in self.probes:
            component = probe.field_component
            if component == 'A_z':
                value, _ = lagrange_at(self.dofs, self.values, np.array([element]), reference[None, None, :])
                value = float(value[0, 0])
            else:
                value = float(self._element_values[component][element])
            probe.record_value(np.float32(value), time, True)
