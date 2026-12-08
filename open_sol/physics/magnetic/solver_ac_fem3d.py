"""magnetic_fields_ac_3d on a tetrahedron mesh (MagneticACFEMPhysics3D): the time-harmonic A formulation curl(nu curl
A) + j omega sigma A + alpha A = J_s by Nedelec (first kind) degree 1 / 2 edge elements on the window elements, alpha
= a small real gauge regularisation; stranded coils as T (coils3d, J_s = curl T) with the gauge-consistent load int T .
curl W; outer faces magnetic insulation (n x A = 0, or the applied field's n x A0), perfect magnetic conductor or an
applied tangential H; one complex symmetric host factor per operator through the 'linear' sparse_direct role
(circuit.RecycledFactor). Fields per element (D12), display by lagrange_field."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES_3D, MU0
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.assembly import pattern_sum
from ...fem.assembly3d import assemble_nedelec_3d, rule_values_3d
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_degree_prolongation, nedelec_dofs_3d
from ...fem.elements3d import nedelec_basis_3d, piola_curls_3d, tetrahedron_geometry
from ...fem.fixed_pattern import scatter_add
from ...fem.mesh3d import sliver_warnings, window_faces
from ...fem.nedelec_faces3d import assemble_tangential_load, region_faces
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import COIL_RESULT_KEYS, RecycledFactor, coil_result_values
from .coils3d import coil_edge_drive_per_ampere
from .core_loss import CORE_LOSS_COMPONENTS, CoreLossRegion, CoreLossSet, peak_flux_density
from .fields import AC_3D_FIELD_NAMES, AC_3D_PROBE_COMPONENTS
from .materials import CONDUCTIVITY_3D_ARRAYS, MAGNETIC_AC_3D_SCHEMA, PERMEABILITY_3D_ARRAYS
from .renderer import MAGNETIC_AC_3D_FIELD_INFOS

ORDERS = {'quadratic': 2, 'linear': 1}   # setting discretization -> Nedelec degree
POST_CHUNK = 20_000        # elements per post-processing / load block (bounds the (m, q, n, 3) rule temporaries)
DEFAULT_GAUGE = 1e-6       # alpha = gauge_regularization x nu0 / L^2 (L the window diagonal)
FACE_KINDS = ('insulation', 'perfect_magnetic_conductor', 'magnetic_field')
_AXES = 'xyz'
_PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
_CONDUCTIVITY_NAMES = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')


@dataclass(eq=False)
class ACCoil3D:
    """Stranded coil on tetrahedra: axis index, turns, complex current [A] (> 0 counter-clockwise seen from +axis),
    fill factor, host bool winding elements, the Nedelec-1 dofs of T per ampere (n_edges,), its load int T . curl W_i
    per ampere on the solve's Nedelec map (n_dofs,), the DC resistance [Ohm] and drive 'current' (prescribed) or
    'circuit' (an external circuit sets the current: circuit_current holds the last solved value)."""
    name: str
    axis_index: int
    turns: int
    current: complex
    fill_factor: float
    winding: np.ndarray
    per_ampere: np.ndarray
    load: np.ndarray
    resistance: float
    drive: str = 'current'
    circuit_current: complex = 0j

    @property
    def solved_current(self) -> complex:
        return self.circuit_current if self.drive == 'circuit' else self.current


@dataclass(frozen=True, eq=False)
class _HostSystem3D:
    """Host arrays of one assembly: free / fixed dofs, fixed values, the eliminated complex matrix and its lifting of
    the fixed values, the applied-H face load (n_dofs,), per-element complex reluctivities (n, 3), conductivities (n,
    3; eddy: 0 in coil windings)."""
    free: np.ndarray
    fixed: np.ndarray
    fixed_values: np.ndarray
    matrix_free: object
    lift: np.ndarray
    face_load: np.ndarray
    nu: np.ndarray
    sigma: np.ndarray
    sigma_eddy: np.ndarray


class MagneticACFEMPhysics3D(PhysicsSolver):
    """curl(nu curl A) + j omega sigma A = curl T at one frequency on a fem.domain3d.TetrahedronDomain (window
    elements only; dofs no window element touches are held at 0): host complex factor of the eliminated system (plus
    external-circuit rows), GMRES on the old factor after an operator change; frequency changes rebuild."""

    name = 'magnetic'
    type_label = 'magnetic_fields_ac_3d'
    material_schema = dict(MAGNETIC_AC_3D_SCHEMA)

    def __init__(self, domain, frequency: float, discretization: str = 'quadratic',
                 gauge_regularization: float = DEFAULT_GAUGE, host_solver=None):
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if discretization not in ORDERS:
            raise ValueError(f"discretization must be one of {', '.join(ORDERS)}, got {discretization!r}")
        if not (math.isfinite(gauge_regularization) and gauge_regularization > 0.0):
            raise ValueError(f'{self.type_label}: gauge_regularization must be finite and > 0, got '
                             f'{gauge_regularization}')
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        self.order = ORDERS[discretization]
        self.gauge_regularization = float(gauge_regularization)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self.circuit = None          # external circuit coupling (circuit_coupling.FieldCircuit), None without one
        self.finalize_warnings = []
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the permeability / conductivity arrays, build the dof maps and outer faces, allocate the element
        fields (clears faces, coils and probes); assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        if mesh.edge_midpoints is not None and mesh.curved_elements().any():
            raise NotImplementedError(f'{self.type_label}: curved (second-order geometry) tetrahedra are not supported '
                                      '(the coil load and post-processing use the affine map): mesh with straight '
                                      'elements')
        self.window = mesh.window_elements()
        self.elements = np.flatnonzero(self.window)
        if self.elements.size == 0:
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.dofs = nedelec_dofs_3d(mesh, self.order)
        self.edge_map = self.dofs if self.order == 1 else nedelec_dofs_3d(mesh, 1)
        self._prolongation = None if self.order == 1 else nedelec_degree_prolongation(self.dofs)
        self.element_map = lagrange_dofs_3d(mesh, 0)
        self.outer_faces = np.unique(np.concatenate([window_faces(mesh, face) for face in FACES_3D]))
        self._face_kind = np.zeros(self.outer_faces.size, dtype=np.int8)   # FACE_KINDS index, 0 insulation
        self._face_field = np.zeros((self.outer_faces.size, 3), dtype=np.complex128)
        self._external = None        # applied uniform B [T] (3,) on the insulation faces
        x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
        self._centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        self._diagonal = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
        self.coils = []
        self.probes = []             # (FieldProbe, element, reference)
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)   # A of the last solve (full numbering)
        self._host = None
        self._host_dirty = True
        self._source_dirty = True
        self._operator_revision = 0
        self._n_harmonic_solves = 0
        self._totals = {}
        self._core_losses = CoreLossSet(mesh.n_elements, self._label())
        self._element_values = {name: np.zeros(mesh.n_elements) for name in AC_3D_FIELD_NAMES}
        self._state = {name: self.xp.zeros(mesh.n_elements, dtype=DTYPE) for name in AC_3D_FIELD_NAMES}

    def finalize(self) -> None:
        """Build the host system early: a non-positive permeability or an oversized system fails before the first
        solve; warns on slivers. A coil with drive 'circuit' that no external circuit names is an error."""
        unbound = [coil.name for coil in self.coils
                   if coil.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(coil))]
        if unbound:
            raise ValueError(f"{self._label()}: coil(s) {', '.join(unbound)} have drive 'circuit' but no "
                             'external_circuit feature names them')
        self._build_host()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def materials_changed(self, names) -> None:
        if set(names) & (PERMEABILITY_3D_ARRAYS | CONDUCTIVITY_3D_ARRAYS | {'mu_dc_loss'}):
            self._host_dirty = True

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the operator is rebuilt; RecycledFactor solves by GMRES on the
        old factor or refactorises."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if frequency != self.frequency:
            self.frequency = frequency
            self.omega = 2.0 * math.pi * frequency
            self._host_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next step re-solves when an input changed."""
        for probe, _element, _reference in self.probes:
            probe.clear()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when materials, faces or a source changed (always at the first call); probes sample after a
        re-solve and at every dt = inf call."""
        quasi_static_step(t, dt, self._host_dirty or self._source_dirty or self._n_harmonic_solves == 0,
                          self._re_solve, self._record_probes)

    def _re_solve(self):
        if self._host_dirty:
            self._build_host()
        self._solve()
        self._publish()
        self._source_dirty = False

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def renderer(self):
        return LagrangeSampleRenderer(self, 'magnetic', MAGNETIC_AC_3D_FIELD_INFOS,
                                      lambda: f'f = {self.frequency:.4g} Hz, solve {self.n_solves}')

    # --- properties and records ------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self._n_harmonic_solves

    @property
    def host_factor_bytes(self):
        """Host factor bytes of the last factorisation (Simulation.memory_report), None before one."""
        return self._factor.factor_bytes

    def scalars(self) -> dict:
        """energy [J] (time average (1/4) Re int B* . nu B), eddy_loss [W] (int sigma |E|^2 / 2 over the conducting,
        non-winding elements), magnetic_loss [W] ((omega / 2) Im int B* . nu B), per coil COIL_RESULT_KEYS; {} before a
        solve."""
        if self._n_harmonic_solves == 0:
            return {}
        values = {key: self._totals[key] for key in ('energy', 'eddy_loss', 'magnetic_loss')}
        for coil in self.coils:
            result = self.coil_results(coil)
            values.update({f'{coil.name}_{key}': result[key] for key in COIL_RESULT_KEYS})
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})
        return values

    def work_counters(self) -> dict:
        """Solves; factorisations / recycled GMRES are the 'linear' role's record, or added here for a private
        (script) solver."""
        counters = {'solves': self._n_harmonic_solves}
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        """One log line: back end, unknowns, circuit rows, solves, factorisations and recycled solves."""
        if self._host is None:
            return None
        solver = self.host_solver
        rows = 0 if self.circuit is None else self.circuit.n_rows
        return (f'{solver.back_end} Nedelec degree {self.order} tetrahedra at {self.frequency:.4g} Hz, '
                f'{self._host.free.size:,} unknowns + {rows} circuit rows, {self._n_harmonic_solves} solves, '
                f'{solver.n_factorizations} factorisations, {solver.n_recycled_solves} recycled '
                f'({solver.total_recycled_iterations} GMRES iterations)')

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_boundary(self, faces, kind, field=(0.0, 0.0, 0.0)) -> None:
        """Condition on outer window faces (mesh face indices; a later call wins shared faces): 'insulation' (n x A =
        0, or n x A0 of the applied field), 'perfect_magnetic_conductor' (n x H = 0, natural) or 'magnetic_field' (n x H
        = n x field, field the complex H amplitude [A/m] (3,))."""
        if kind not in FACE_KINDS:
            raise ValueError(f'{self.type_label}: face kind must be one of {FACE_KINDS}, got {kind!r}')
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if faces.size == 0:
            raise ValueError(f"{self.type_label} '{self.name}': a {kind} condition selects no mesh face")
        positions = np.minimum(np.searchsorted(self.outer_faces, faces), self.outer_faces.size - 1)
        if not np.array_equal(self.outer_faces[positions], faces):
            raise ValueError(f"{self.type_label} '{self.name}': {kind} conditions apply to outer window faces only "
                             f'({int((self.outer_faces[positions] != faces).sum())} selected faces are not)')
        field = np.asarray(field, dtype=np.complex128).reshape(3)
        if not np.isfinite(field).all():
            raise ValueError(f"{self.type_label} '{self.name}': the applied H must be finite, got {field}")
        self._face_kind[positions] = FACE_KINDS.index(kind)
        self._face_field[positions] = field if kind == 'magnetic_field' else 0.0
        self._host_dirty = True

    def set_external_field(self, B_x: float, B_y: float, B_z: float) -> None:
        """Uniform applied flux density amplitude [T] at phase 0: n x A = n x A0, A0 = B x (r - centre) / 2, on every
        insulation face (the default of the outer faces)."""
        field = np.array([B_x, B_y, B_z], dtype=np.float64)
        if not np.isfinite(field).all():
            raise ValueError(f'{self.type_label}: the external field must be finite, got {field}')
        self._external = field
        self._host_dirty = True

    def add_coil(self, name: str, mask, axis: str, turns: int, current: float = 1.0, phase: float = 0.0,
                 fill_factor: float = 1.0, drive: str = 'current') -> ACCoil3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding elements (closed around a hole in every
        section normal to the axis, coils3d): J = turns I curl(T per ampere), no eddy current in the winding; I =
        current e^(j phase deg) (drive 'current') or set by an external circuit (drive 'circuit')."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if axis not in _AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        if drive not in ('current', 'circuit'):
            raise ValueError(f"coil '{name}': drive must be 'current' or 'circuit', got {drive!r}")
        if any(coil.name == name for coil in self.coils):
            raise ValueError(f"{self.type_label} '{self.name}': duplicate coil name '{name}'")
        winding = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        per_ampere, _length = coil_edge_drive_per_ampere(self.domain.mesh, winding, axis, int(turns),
                                                         f"coil '{name}'", self.domain.locate)
        value = complex(float(current) * np.exp(1j * math.radians(float(phase))))
        coil = ACCoil3D(name, _AXES.index(axis), int(turns), value, float(fill_factor), winding, per_ampere,
                        self._curl_load(per_ampere), math.nan, drive)
        self.coils.append(coil)
        self._host_dirty = True   # the winding loses its eddy currents
        self._source_dirty = True
        return coil

    def add_core_loss(self, name, mask, parameters) -> CoreLossRegion:
        """core_loss feature (core_loss.CoreLossParameters) on the masked window elements: its density, integrated on
        the post-processing rule from the point B phasors, joins q_core and its totals [W] the scalars per solve."""
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        region = self._core_losses.add(name, elements, parameters)
        self._source_dirty = True   # a solve publishes q_core
        return region

    def set_coil_current(self, coil: ACCoil3D, current: complex) -> None:
        """New prescribed complex current [A] of a 'current' coil (time-dependent / swept feature values)."""
        if coil.drive != 'current':
            raise ValueError(f"coil '{coil.name}' is driven by an external circuit; its current is solved")
        coil.current = complex(current)
        self._source_dirty = True

    def coil_results(self, coil: ACCoil3D) -> dict:
        """Complex current and terminal voltage V = R_dc I + j omega flux linkage (flux linkage = int T / I . B dV over
        the hole and winding, all sources included), Z = V / I -> resistance, inductance, power (COIL_RESULT_KEYS) and
        flux_linkage_re / _im [Wb]."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self.type_label} '{self.name}': coil '{coil.name}' needs a solve first")
        current = coil.solved_current
        linkage = complex(coil.load @ self.values)
        voltage = coil.resistance * current + 1j * self.omega * linkage
        return {**coil_result_values(current, voltage, self.omega, 'stranded', coil.drive),
                'flux_linkage_re': linkage.real, 'flux_linkage_im': linkage.imag}

    def field_energy(self) -> float:
        """Time-averaged magnetic energy (1/4) Re int B* . nu B dV [J]."""
        return self.scalars().get('energy', math.nan)

    def add_probe_at(self, point, component: str = 'B_abs') -> FieldProbe:
        """Record |B| [T] or |J| [A/m^2] (amplitudes of the complex vectors) at (x, y, z) [m] whenever step records."""
        if component not in AC_3D_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {AC_3D_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0 or not self.window[elements[0]]:
            raise ValueError(f'magnetic probe at {tuple(float(value) for value in point)} m lies outside the window '
                             'elements')
        probe = FieldProbe(int(elements[0]), 0, component)
        self.probes.append((probe, int(elements[0]), np.array(reference[0])))
        return probe

    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host per-element values) of a renderer component."""
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)), dtype=np.float64)
        raise KeyError(f"{self.type_label} '{self.name}' has no field '{component}'")

    def solution_state(self, materials=False) -> dict:
        """Host copies of what lagrange_field and the scalars read: A, the element fields and totals, the solved
        circuit currents; materials: the permeability and conductivity arrays."""
        state = {'values': self.values.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'totals': dict(self._totals),
                 'core_totals': [dict(region.totals) for region in self._core_losses.regions],
                 'circuit_currents': [coil.circuit_current for coil in self.coils]}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in (*_PERMEABILITY_NAMES, *_CONDUCTIVITY_NAMES)}

    def restore_solution(self, state) -> None:
        self.values = state['values'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._totals = dict(state['totals'])
        for region, totals in zip(self._core_losses.regions, state['core_totals']):
            region.totals = dict(totals)
        for coil, current in zip(self.coils, state['circuit_currents']):
            coil.circuit_current = current
        xp = self.xp
        for name in AC_3D_FIELD_NAMES:
            self._state[name][...] = xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(coil, column, voltage_scale, series, offset)] of the circuit-driven coils: the free rhs gains load[free]
        x I; V = R_dc I + j omega load . A (the held dofs' part, e.g. an applied field, is the offset)."""
        ports = []
        for coil in self.coils:
            if coil.drive == 'circuit':
                held = complex(coil.load[host.fixed] @ host.fixed_values)
                ports.append((coil, coil.load[host.free].astype(np.complex128), 1j * self.omega, coil.resistance,
                              1j * self.omega * held))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the eliminated system for a free-dof rhs on the current factor."""
        return self._factor.solve(self._host.matrix_free, rhs, self._operator_revision)

    # --- internals ----------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _host_material(self, name):
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64)

    def _reluctivities(self):
        """(n_elements, 3) complex nu = 1 / (mu0 (mu_dc - j mu_dc_loss)) per axis on the window (1 / mu0 off it)."""
        window = self.window
        mu = np.stack([self._host_material(name) for name in _PERMEABILITY_NAMES], axis=1)
        if not (np.isfinite(mu[window]).all() and (mu[window] > 0.0).all()):
            raise ValueError(f'{self._label()}: mu_dc_xx / _yy / _zz must be finite and > 0 in every window element')
        loss = np.zeros(mu.shape[0])
        if 'mu_dc_loss' in self.domain.materials.property_names():
            loss = self._host_material('mu_dc_loss')
            if not (np.isfinite(loss[window]).all() and (loss[window] >= 0.0).all()):
                raise ValueError(f'{self._label()}: mu_dc_loss must be finite and >= 0 in every window element')
        mu = np.where(window[:, None], mu, 1.0)
        loss = np.where(window, loss, 0.0)
        return 1.0 / (MU0 * (mu - 1j * loss[:, None]))

    def _conductivities(self):
        """(n_elements, 3) sigma_dc per axis, checked finite and >= 0 on the window, 0 off it."""
        sigma = np.stack([self._host_material(name) for name in _CONDUCTIVITY_NAMES], axis=1)
        if not (np.isfinite(sigma[self.window]).all() and (sigma[self.window] >= 0.0).all()):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0 in every window element')
        return np.where(self.window[:, None], sigma, 0.0)

    def _to_solve_map(self, edge_values):
        """Nedelec-1 coefficients (n_edges,) on the solve's map (exact prolongation for degree 2)."""
        return edge_values if self._prolongation is None else self._prolongation @ edge_values

    def _curl_load(self, edge_values):
        """(n_dofs,) int T . curl W_i dV over the window elements (T: Nedelec-1 coefficients), the gauge-consistent
        coil load (orthogonal to every gradient); exact for affine elements (rule degree 2 x degree)."""
        mesh = self.domain.mesh
        dofs = self.dofs
        touched = np.zeros(mesh.n_edges, dtype=bool)
        touched[np.flatnonzero(edge_values)] = True
        support = self.elements[touched[mesh.element_edges[self.elements]].any(axis=1)]
        load = np.zeros(dofs.n_dofs)
        degree = 2 * self.order
        _, reference_curls = nedelec_basis_3d(self.order, tetrahedron_rule(degree).points)
        for start in range(0, support.size, POST_CHUNK):
            chunk = support[start:start + POST_CHUNK]
            field, _, weights = rule_values_3d(self.edge_map, edge_values, chunk, degree)
            curls = piola_curls_3d(reference_curls, tetrahedron_geometry(mesh, chunk))
            scatter_add(load, dofs.element_dofs[chunk], np.einsum('mqnc,mqc,mq->mn', curls, field, weights))
        return load

    def _coil_resistance(self, coil, sigma):
        """R_dc [Ohm] = int sum_c J_c^2 / (fill sigma_c) per ampere^2 over the winding elements conducting on every
        axis (0 elsewhere: an ideal winding)."""
        elements = np.flatnonzero(coil.winding)
        total = 0.0
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, curls, weights = rule_values_3d(self.edge_map, coil.per_ampere, chunk, 1)
            conducting = (sigma[chunk] > 0.0).all(axis=1)
            safe = np.where(sigma[chunk] > 0.0, sigma[chunk], 1.0)
            density = np.einsum('mc,mc->m', curls[:, 0, :] ** 2, 1.0 / safe) * weights[:, 0]
            total += float(density[conducting].sum())
        return total / coil.fill_factor

    def _external_dofs(self):
        """Full-map dofs of A0 = B x (r - centre) / 2 (exactly in Nedelec degree 1: edge line integrals at the edge
        midpoints, prolongated for degree 2)."""
        mesh = self.domain.mesh
        start, end = mesh.points[mesh.edges[:, 0]], mesh.points[mesh.edges[:, 1]]
        potential = 0.5 * np.cross(self._external, 0.5 * (start + end) - self._centre)
        return self._to_solve_map(np.einsum('ec,ec->e', potential, end - start))

    def _constraints(self):
        """(fixed dofs, fixed values): the insulation faces' tangential dofs (0, or the applied field's A0) and every
        dof no window element touches (0)."""
        dofs = self.dofs
        insulation = self.outer_faces[self._face_kind == 0]
        held = dofs.face_dofs(insulation)
        used = np.zeros(dofs.n_dofs, dtype=bool)
        used[dofs.element_dofs[self.elements].ravel()] = True
        values = np.zeros(dofs.n_dofs, dtype=np.complex128)
        if self._external is not None and held.size:
            values[held] = self._external_dofs()[held]
        fixed_mask = ~used
        fixed_mask[held] = True
        fixed = np.flatnonzero(fixed_mask)
        return fixed, values[fixed]

    def _face_load(self):
        """(n_dofs,) -int W . (n x H) dS over the magnetic_field faces (one assembly per distinct H)."""
        load = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        rows = np.flatnonzero(self._face_kind == FACE_KINDS.index('magnetic_field'))
        if rows.size == 0:
            return load
        given = self._face_field[rows]
        parts, groups = np.unique(np.concatenate([given.real, given.imag], axis=1), axis=0, return_inverse=True)
        groups = np.asarray(groups).ravel()
        mesh = self.domain.mesh
        for index, part in enumerate(parts):
            field = part[:3] + 1j * part[3:]
            if not np.any(field):
                continue
            faces = region_faces(mesh, self.window, self.outer_faces[rows[groups == index]])
            load += assemble_tangential_load(faces, self.dofs, lambda points, _faces, value=field: np.broadcast_to(
                value, points.shape).astype(np.complex128), kind='cross')
        return load

    def _build_host(self):
        """Complex operator K(nu) + M(alpha + j omega sigma_eddy) on the window elements, its elimination and the
        coil resistances."""
        nu = self._reluctivities()
        sigma = self._conductivities()
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            winding |= coil.winding
        sigma_eddy = np.where(winding[:, None], 0.0, sigma)
        fixed, fixed_values = self._constraints()
        free_mask = np.ones(self.dofs.n_dofs, dtype=bool)
        free_mask[fixed] = False
        free = np.flatnonzero(free_mask)
        n_rows = 0 if self.circuit is None else self.circuit.n_rows
        self.host_solver.hint_unknowns(free.size + n_rows)
        if (self.host_solver.back_end not in CUDSS_BACK_ENDS
                and free.size + n_rows > SPLU_VECTOR_3D_LIMIT_UNKNOWNS):
            raise ValueError(f'{self._label()}: {free.size + n_rows:,} complex unknowns exceed the '
                             f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct solver: coarsen the mesh '
                             'away from the conductors, use linear elements or shrink the domain')
        alpha = self.gauge_regularization / (MU0 * self._diagonal ** 2)
        mass = alpha + 1j * self.omega * sigma_eddy
        curl, mass_matrix = assemble_nedelec_3d(self.dofs, nu, mass, elements=self.elements)
        operator = pattern_sum([curl, mass_matrix])
        rows = operator[free]
        for coil in self.coils:
            coil.resistance = self._coil_resistance(coil, sigma)
        self._host = _HostSystem3D(free, fixed, fixed_values, rows[:, free].tocsr(), rows[:, fixed] @ fixed_values,
                                   self._face_load(), nu, sigma, sigma_eddy)
        self._operator_revision += 1
        self._host_dirty = False
        self._source_dirty = True
        if self.circuit is not None:
            self.circuit.operator_changed()

    def _source_load(self):
        """(n_dofs,) complex coil and face load of the prescribed sources (circuit-driven coils excluded)."""
        load = self._host.face_load.copy()
        for coil in self.coils:
            if coil.drive == 'current' and coil.current != 0:
                load += coil.current * coil.load
        return load

    def _solve(self):
        """Solve the eliminated system (bordered by the circuit rows when a circuit drives coils)."""
        host = self._host
        rhs = self._source_load()[host.free] - host.lift
        if self.circuit is None:
            solution = self._factor.solve(host.matrix_free, rhs, self._operator_revision)
        else:
            solution = self.circuit.solve_harmonic(self, host, rhs)
        values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        values[host.free] = solution[:host.free.size]
        values[host.fixed] = host.fixed_values
        self.values = values
        self._n_harmonic_solves += 1

    def _coil_density(self):
        """(n_elements, 3) complex coil current density (constant per element: curl of the Nedelec-1 T)."""
        density = np.zeros((self.window.size, 3), dtype=np.complex128)
        for coil in self.coils:
            current = coil.solved_current
            if current == 0:
                continue
            elements = np.flatnonzero(coil.winding)
            for start in range(0, elements.size, POST_CHUNK):
                chunk = elements[start:start + POST_CHUNK]
                _, curls, _ = rule_values_3d(self.edge_map, coil.per_ampere, chunk, 1)
                density[chunk] += current * curls[:, 0, :]
        return density

    def _publish(self):
        """Element means of B, J (coil + sigma E, E = -j omega A), q_eddy, q_magnetic, w_mag and their totals;
        float32 state copies."""
        host = self._host
        count = self.window.size
        values = {name: np.zeros(count) for name in AC_3D_FIELD_NAMES}
        coil_density = self._coil_density()
        degree = 2 * self.order
        energy = eddy = magnetic = 0.0
        core = self._core_losses
        core_integrals = np.zeros((len(CORE_LOSS_COMPONENTS), count)) if core else None
        for start in range(0, self.elements.size, POST_CHUNK):
            chunk = self.elements[start:start + POST_CHUNK]
            potential, flux, weights = rule_values_3d(self.dofs, self.values, chunk, degree)
            volume = weights.sum(axis=1)
            nu = host.nu[chunk]
            mean_flux = np.einsum('mqc,mq->mc', flux, weights) / volume[:, None]
            field = -1j * self.omega * potential
            eddy_density = host.sigma_eddy[chunk][:, None, :] * field
            mean_current = coil_density[chunk] + np.einsum('mqc,mq->mc', eddy_density, weights) / volume[:, None]
            squared = np.abs(flux) ** 2
            energy_density = 0.25 * np.einsum('mqc,mc,mq->m', squared, nu.real, weights)
            magnetic_density = 0.5 * self.omega * np.einsum('mqc,mc,mq->m', squared, nu.imag, weights)
            eddy_loss = 0.5 * np.einsum('mqc,mc,mq->m', np.abs(field) ** 2, host.sigma_eddy[chunk], weights)
            for axis, name in enumerate(_AXES):
                values[f'B_{name}_re'][chunk] = mean_flux[:, axis].real
                values[f'B_{name}_im'][chunk] = mean_flux[:, axis].imag
                values[f'J_{name}_re'][chunk] = mean_current[:, axis].real
                values[f'J_{name}_im'][chunk] = mean_current[:, axis].imag
            values['B_abs'][chunk] = np.sqrt(np.sum(np.abs(mean_flux) ** 2, axis=1))
            values['J_abs'][chunk] = np.sqrt(np.sum(np.abs(mean_current) ** 2, axis=1))
            values['w_mag'][chunk] = energy_density / volume
            values['q_magnetic'][chunk] = magnetic_density / volume
            values['q_eddy'][chunk] = eddy_loss / volume
            if core:   # densities nonlinear in |B|: per rule point, never from the element mean
                peak = peak_flux_density((flux[..., 0], flux[..., 1], flux[..., 2]))
                densities = core.harmonic_densities(core.parameter_arrays(chunk, padded=True), peak, self.frequency)
                for row, density in enumerate(densities):
                    core_integrals[row, chunk] = np.einsum('mq,mq->m', density, weights)
                values['q_core'][chunk] = core_integrals[:, chunk].sum(axis=0) / volume
            energy += float(energy_density.sum())
            magnetic += float(magnetic_density.sum())
            eddy += float(eddy_loss.sum())
        self._element_values = values
        self._totals = {'energy': energy, 'eddy_loss': eddy, 'magnetic_loss': magnetic}
        if core:
            items = core.items
            core.set_totals(items, core_integrals[:, items])
        xp = self.xp
        for name in AC_3D_FIELD_NAMES:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)

    def _record_probes(self, time, replace_same_time) -> None:
        """|B| or |J| (coil density + sigma_eddy E) at the probe points."""
        if not self.probes:
            return
        host = self._host
        coil_density = self._coil_density() if any(probe.field_component == 'J_abs' for probe, _, _ in self.probes) \
            else None
        for probe, element, reference in self.probes:
            potential, flux = evaluate_nedelec_3d(self.dofs, self.values, np.array([element]), reference[None, :])
            if probe.field_component == 'B_abs':
                value = float(np.sqrt(np.sum(np.abs(flux[0]) ** 2)))
            else:
                current = coil_density[element] + host.sigma_eddy[element] * (-1j * self.omega * potential[0])
                value = float(np.sqrt(np.sum(np.abs(current) ** 2)))
            probe.record_value(np.float32(value), time, replace_same_time)
