"""magnetic_fields_ac_3d on a tetrahedron mesh (MagneticACFEMPhysics3D, on nedelec_common3d.NedelecMagnetics3D): the
time-harmonic A formulation curl(nu curl A) + j omega sigma A + alpha A = J_s by Nedelec (first kind) degree 1 / 2 edge
elements on the window elements, alpha = a small real gauge regularisation; stranded coils as T (coils3d, J_s = curl
T) with the gauge-consistent load int T . curl W; solid conductors between two terminal faces (E = -j omega A - V grad
phi0, phi0 the DC terminal potential; driven by a voltage, a current or an external circuit: one border row per
current / circuit conductor); outer faces magnetic insulation (n x A = 0, or the applied field's n x A0), perfect
magnetic conductor or an applied tangential H; model mirror planes (symmetry / antisymmetry features or another
physics' planes: MirrorTotals factors on every total). One complex symmetric host factor per operator through the
'linear' sparse_direct role (circuit.RecycledFactor). Fields per element (D12), display by lagrange_field. Saturating
materials (ac_nonlinear): 'effective_curve' (fixed point on ln nu_eff of the J_s / bh_curve elements) or
'small_signal' (the full differential reluctivity tensor of a magnetostatics_3d bias on the same tetrahedra, assembled
by fem.assembly3d.nedelec_curl_tangent_blocks_3d). Infinite elements (NedelecMagnetics3D.set_infinite_elements):
the layer's curl and gauge terms on the mapped exterior; with an external field A is the total potential in the
modelled region and the reduced one (total - A0, A0 about the layer centre) in the layer, coupled by the load
int_inner curl W . H0 + (K + M)_layer g (+ the natural window faces' n x H0 correction; _background_load). Robin face
terms (impedance boundaries, thin layers on outer faces: the tangential face mass times the admittance) and interior
thin sheets (the first host build doubles the Nedelec dofs on their faces, _split_sheets, and adds the exact two-port
times the face mass on the two side traces, _interior_sheet)."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES_3D, MU0
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.solver_base import quasi_static_step
from ...fem.assembly import pattern_sum
from ...fem.assembly3d import (assemble_nedelec_parts_3d, element_blocks_csr, nedelec_blocks_3d,
                               nedelec_curl_tangent_blocks_3d, rule_values_3d)
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_gradient_matrix
from ...fem.interface_layers import split_dof_map_3d, split_nedelec_interface
from ...fem.mesh import side_members
from ...fem.mesh3d import sliver_warnings
from ...fem.nedelec_faces3d import (assemble_tangential_mass, face_local_dofs, face_set, region_faces,
                                    tangential_mass_blocks)
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .ac_nonlinear import (EFFECTIVE_CURVE, SMALL_SIGNAL, bias_text, bind_bias_source, check_settings,
                           effective_curves, effective_iteration, loss_factor, run_effective_loop)
from .circuit import COIL_RESULT_KEYS, RecycledFactor, coil_result_values
from .coils_general3d import coil_per_ampere, open_terminal
from .core_loss import CORE_LOSS_COMPONENTS, CoreLossRegion, CoreLossSet, peak_flux_density
from .fields import AC_3D_FIELD_NAMES, AC_3D_PROBE_COMPONENTS
from .homogenization import LAMINATION_NORMALS_3D, LaminationRegion, laminated_reluctivities_3d
from .materials import CONDUCTIVITY_3D_ARRAYS, MAGNETIC_AC_3D_SCHEMA, PERMEABILITY_3D_ARRAYS, SATURATION_ARRAY
from .saturation import bh_curve
from .nedelec_common3d import (AXES, CONDUCTIVITY_NAMES, FACE_KINDS, ORDERS, PERMEABILITY_NAMES, POST_CHUNK,
                               NedelecMagnetics3D)
from .renderer import MAGNETIC_AC_3D_FIELD_INFOS
from .thin_layers import (LAYER_BACKINGS, backed_admittance, layer_admittances, surface_admittance,
                          surface_loss_and_energy)

DEFAULT_GAUGE = 1e-6       # alpha = gauge_regularization x nu0 / L^2 (L the window diagonal)
CONDUCTOR_DRIVES = ('voltage', 'current', 'circuit')
# Extra keys of conductor_results beside COIL_RESULT_KEYS (scalars <conductor>_loss)
CONDUCTOR_EXTRA_KEYS = ('loss',)
_CROSS_PAIRS = ((0, 1), (0, 2), (1, 2))   # the off-diagonal (xy, xz, yz) entries of a small-signal tensor


@dataclass(frozen=True, eq=False)
class SurfaceTerm3D:
    """Runtime object of a Robin face term n x H = Y n x (n x E) / (-j omega) on the solved region's surface:
    'impedance' (Leontovich, Y = nu_c gamma; excluded: host bool conductor elements left out of the solve, None) or
    'thin_layer' (a sheet of thickness d: on outer faces one-sided with backing behind, Y = nu gamma coth / tanh(gamma
    d); on `interior` mesh faces between two window elements the two-port [[Y11, -Y12], [-Y12, Y11]] = nu gamma [[coth,
    -csch], [-csch, coth]](gamma d) on the doubled tangential traces), faces: whole outer window faces (mesh faces,
    perfect_magnetic_conductor numerics underneath)."""
    name: str
    kind: str
    faces: np.ndarray
    excluded: np.ndarray | None
    sigma: float
    mu_r: float
    thickness: float = 0.0
    backing: str = ''
    interior: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class _SurfaceHeat:
    """Loss bookkeeping of one Robin term's faces: sides (one FaceSet, or the two of an interior sheet with the owners
    face_elements[:, 0] / [:, 1]), own / mutual admittance [1/H] (mutual 0 one-sided) and per face the two elements
    taking half of its loss each (k, 2)."""
    sides: tuple
    own: complex
    mutual: complex
    heated: np.ndarray


@dataclass(eq=False)
class ACCoil3D:
    """Stranded coil on tetrahedra: axis index, turns, complex current [A] (> 0 counter-clockwise seen from +axis),
    fill factor, host bool winding elements, the Nedelec-1 dofs of T per ampere (n_edges,), its load int T . curl W_i
    per ampere on the solve's Nedelec map (n_dofs,), the DC resistance [Ohm] of the drawn winding, drive 'current'
    (prescribed) or 'circuit' (an external circuit sets the current: circuit_current holds the last solved value) and
    mirror_factor (2 per model mirror plane its winding reaches: its image joins it in series); terminal: a
    'window_face' computed path's (side, faces where n x T is free; coils_general3d.open_terminal), else None."""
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
    mirror_factor: float = 1.0
    terminal: tuple | None = None

    @property
    def solved_current(self) -> complex:
        return self.circuit_current if self.drive == 'circuit' else self.current


@dataclass(eq=False)
class ACSolidConductor3D:
    """Solid conductor between two terminals (its faces on the window sides plus_face / minus_face; current enters at
    plus, V = phi plus - phi minus): E = -j omega A - V grad phi0 on its elements. drive 'voltage' / 'current': value
    is the complex terminal voltage [V] / current [A] of the UNFOLDED conductor (all its mirror images); 'circuit': an
    external circuit sets the unfolded current (circuit_current). current_factor / voltage_factor: 2 per even mirror
    plane it reaches (images in parallel) / per odd plane holding a terminal (images in series)
    (NedelecMagnetics3D._conductor_mirror_factors). Build data (NedelecMagnetics3D._bind_conductor): elements, phi0,
    g = G phi0, coupling c = M_sigma g, conductance G_c = g . c [S] of the drawn part. current / voltage: the DRAWN
    part's complex values of the last solve (terminal_current / terminal_voltage unfold them)."""
    name: str
    mask: np.ndarray
    plus_face: str
    minus_face: str
    drive: str
    value: complex
    current_factor: float = 1.0
    voltage_factor: float = 1.0
    elements: np.ndarray = None
    potential: np.ndarray = None
    gradient: np.ndarray = None
    coupling: np.ndarray = None
    conductance: float = math.nan
    circuit_current: complex = 0j
    current: complex = 0j
    voltage: complex = 0j

    @property
    def terminal_current(self) -> complex:
        return self.current_factor * self.current

    @property
    def terminal_voltage(self) -> complex:
        return self.voltage_factor * self.voltage

    @property
    def dc_resistance(self) -> float:
        """DC resistance [Ohm] of the unfolded conductor: voltage_factor / (current_factor G_c)."""
        return self.voltage_factor / (self.current_factor * self.conductance)


@dataclass(frozen=True, eq=False)
class _HostSystem3D:
    """Host arrays of one assembly: free / fixed dofs, fixed values, the eliminated complex matrix bordered by one
    row / column per current- or circuit-driven solid conductor (unknown q = V / (j omega): column j omega c[free],
    diagonal j omega G_c; complex symmetric), its lifting of the fixed values (bordered size), the applied-H face load
    (n_dofs,), per-element complex reluctivities (n, 3; nu_cross: the (xy, xz, yz) entries (n, 3) of a small-signal
    tensor, None without one), conductivities (n, 3; eddy: 0 in coil windings) and the bordered conductors in row
    order."""
    free: np.ndarray
    fixed: np.ndarray
    fixed_values: np.ndarray
    matrix: object
    lift: np.ndarray
    face_load: np.ndarray
    nu: np.ndarray
    nu_cross: object
    sigma: np.ndarray
    sigma_eddy: np.ndarray
    bordered: tuple


class MagneticACFEMPhysics3D(NedelecMagnetics3D):
    """curl(nu curl A) + j omega sigma A = curl T (+ solid-conductor terminal drives) at one frequency on a
    fem.domain3d.TetrahedronDomain (window elements only; dofs no window element touches are held at 0): host complex
    factor of the eliminated bordered system (plus external-circuit rows through the Schur complement), GMRES on the
    old factor after an operator change; frequency changes rebuild."""

    type_label = 'magnetic_fields_ac_3d'
    material_schema = dict(MAGNETIC_AC_3D_SCHEMA)
    value_dtype = np.complex128
    probe_components = AC_3D_PROBE_COMPONENTS

    def __init__(self, domain, frequency: float, discretization: str = 'quadratic',
                 gauge_regularization: float = DEFAULT_GAUGE, host_solver=None, nonlinearity: str = 'none',
                 bias_physics=None, nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 50,
                 nonlinear_relaxation: float = 0.5):
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if discretization not in ORDERS:
            raise ValueError(f"discretization must be one of {', '.join(ORDERS)}, got {discretization!r}")
        if not (math.isfinite(gauge_regularization) and gauge_regularization > 0.0):
            raise ValueError(f'{self.type_label}: gauge_regularization must be finite and > 0, got '
                             f'{gauge_regularization}')
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        self._order_setting = ORDERS[discretization]
        self.gauge_regularization = float(gauge_regularization)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self.circuit = None          # external circuit coupling (circuit_coupling.FieldCircuit), None without one
        self.finalize_warnings = []
        self.nonlinearity = check_settings(self.type_label, nonlinearity, bias_physics)
        # BiasedSolver: the bias physics name while small_signal (the stationary study binds it), else None
        self.bias_physics = bias_physics if self.nonlinearity == SMALL_SIGNAL else None
        self.picard = (effective_iteration(lambda: f'{self._label()} effective permeability', lambda: self.name,
                                           nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation)
                       if self.nonlinearity == EFFECTIVE_CURVE else None)
        self.runtime_warnings = []   # append-only (unconverged effective-curve loops); the studies log new ones
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the permeability / conductivity arrays, build the dof maps and outer faces, allocate the element
        fields (clears faces, coils, conductors and probes); assembly is deferred."""
        self._prepare_space(domain, self._order_setting)
        mesh = domain.mesh
        self._face_field = np.zeros((self.outer_faces.size, 3), dtype=np.complex128)
        self._external = None        # applied uniform B [T] (3,) on the insulation faces
        self._reduction = None       # periodic ties: MasterSlaveReduction of the last host build's free dofs
        self.conductors = []
        self._conductor_of = np.full(self.window.size, -1, dtype=np.int64)   # conductor index per element, -1 none
        self._binding = None         # (coil / conductor ids, sigma_eddy, face kinds) of the bound conductor potentials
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
        self._bh_curves = []         # (host bool element mask, saturation.BHCurve) of effective_curve, later wins
        self._effective = None       # ac_nonlinear.EffectiveCurves of the saturating elements, None: none
        self._effective_state = None   # ln nu_eff (k,) of those elements (the loop state, warm start)
        self._nonlinear_stale = True
        self._bias = None            # small_signal: (bias solver, its revision, elements, (k, 6) pairs) once bound
        self._surface_terms = []     # SurfaceTerm3D of impedance_boundary / thin_layer features, in apply order
        self._surface_matrices = {}  # term name -> CSR (full dof map) of the last host build
        self._surface_values = {}    # term name -> (loss [W], energy [J]) of the last solve (drawn part)
        self._surface_faces = []     # _SurfaceHeat of the terms of that build (surface_loss_density)
        self._sheet_split = None     # fem InterfaceSplit of the interior sheets (self.dofs is its split map), None
        self._split_done = False     # the first host build fixed the dof map (_split_sheets)
        self._surface_density = None   # per-element float32 [W/m^3] of their loss (surface_loss_density), lazy
        self._surface_density_solve = -1   # _n_harmonic_solves the density was computed for
        self.laminations = []        # homogenization.LaminationRegion (laminated_core features)
        self._laminated = np.zeros(mesh.n_elements, dtype=bool)   # of the last _reluctivities
        self._layer_curl = None      # infinite-element layer: its mapped curl matrix (CSR) of the last host build
        self._infinite_lift = None   # its applied-field lift g (n_dofs,) complex of that build, None without a field

    def finalize(self) -> None:
        """Build the host system early: a non-positive permeability, a bad terminal, a wrong face kind on a mirror
        plane or an oversized system fails before the first solve; warns on slivers. A coil / conductor with drive
        'circuit' that no external circuit names is an error; so is an external field that misfits a mirror plane
        (mirror_fields)."""
        unbound = [item.name for item in (*self.coils, *self.conductors)
                   if item.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(item))]
        if unbound:
            raise ValueError(f"{self._label()}: {', '.join(unbound)} have drive 'circuit' but no external_circuit "
                             'feature names them')
        if self._external is not None:
            from .mirror_fields import check_external_field
            check_external_field(self.mirror_faces, self._external, 'vector_3d', self._label())
        self._check_mirror_face_kinds()
        self._refresh_nonlinear()
        self._build_host()   # small_signal: still without the bias (bound later by the stationary study)
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & (PERMEABILITY_3D_ARRAYS | CONDUCTIVITY_3D_ARRAYS | {'mu_dc_loss', SATURATION_ARRAY}):
            self._host_dirty = True
        if names & (PERMEABILITY_3D_ARRAYS | {SATURATION_ARRAY}):
            self._nonlinear_stale = True

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated B-H curve [(H [A/m], B [T]), ...] (saturation.bh_curve rules) on the masked window elements of an
        'effective_curve' solve (mu_dc ignored there but for the loss tangent); a later curve wins shared elements.
        False (nothing added) when the mask covers no window element; ValueError for another nonlinearity."""
        if self.nonlinearity != EFFECTIVE_CURVE:
            raise ValueError(f"{self._label()}: a B-H curve needs ac_nonlinearity 'effective_curve' (got "
                             f"'{self.nonlinearity}')")
        curve = bh_curve(rows, np)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            return False
        self._bh_curves.append((elements, curve))
        self._nonlinear_stale = True
        self._host_dirty = True
        return True

    def bind_bias(self, physics_by_name) -> list:
        """BiasedSolver (small_signal): the differential reluctivity tensors of the bias physics' saturating elements
        at its latest solve (ac_nonlinear.bind_bias_source: same tetrahedra); the next step rebuilds the operator."""
        bias, elements, flux, pairs = bind_bias_source(self, physics_by_name, 3)
        if not self.window[elements].all():
            raise ValueError(f"{self._label()}: bias_physics '{self.bias_physics}' saturates elements outside this "
                             "physics' window")
        mesh = self.domain.mesh
        if elements.size and mesh.edge_midpoints is not None and mesh.curved_elements()[elements].any():
            raise ValueError(f"{self._label()}: small_signal needs straight (affine) tetrahedra where bias_physics "
                             f"'{self.bias_physics}' saturates (the full-tensor curl blocks have no curved form)")
        self._bias = (bias, bias.bias_revision(), elements, pairs)
        self._host_dirty = True
        return [('info', bias_text(f"'{self.bias_physics}'", elements.size, flux))]

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the operator is rebuilt (the conductor potentials are kept);
        RecycledFactor solves by GMRES on the old factor or refactorises."""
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
        """Host system when dirty, the harmonic solve (the effective_curve loop when elements saturate) and the
        published fields; small_signal raises unless the current bias is bound."""
        if self.nonlinearity == SMALL_SIGNAL:
            self._check_bias()
        self._refresh_nonlinear()
        if self._effective is not None:
            self._solve_effective()
        else:
            if self._host_dirty:
                self._build_host()
            self._solve()
        self._publish()
        self._source_dirty = False

    def _check_bias(self) -> None:
        """RuntimeError unless bind_bias ran after the bias physics' latest solve."""
        if self._bias is None:
            raise RuntimeError(f"{self._label()}: ac_nonlinearity 'small_signal' needs the stationary study, which "
                               f"solves bias_physics '{self.bias_physics}' first and binds its field")
        if self._bias[0].bias_revision() != self._bias[1]:
            raise RuntimeError(f"{self._label()}: bias_physics '{self.bias_physics}' was solved again after the bind: "
                               'the small-signal operator would use a stale bias')

    def _refresh_nonlinear(self) -> None:
        """effective_curve: the saturating window elements (ac_nonlinear.effective_curves: J_s > 0 with mu_dc > 1, or a
        B-H table); the loop state restarts at B = 0 when that set changes."""
        if self.nonlinearity != EFFECTIVE_CURVE or not self._nonlinear_stale:
            return
        self._nonlinear_stale = False
        polarization = (self._host_material(SATURATION_ARRAY)
                        if SATURATION_ARRAY in self.domain.materials.property_names() else None)
        curves = effective_curves(self.window, self._permeabilities(), polarization,
                                  [mask for mask, _ in self._bh_curves], [curve for _, curve in self._bh_curves],
                                  self._label(), 'element')
        if curves is None or not curves.same_items(self._effective):
            self._effective_state = None if curves is None else curves.initial_log_reluctivity()
        self._effective = curves
        self._host_dirty = True

    def _solve_effective(self) -> None:
        """Fixed point on ln nu_eff (ac_nonlinear.run_effective_loop): each iteration builds the operator with the
        state (read by _reluctivities), solves and proposes ln nu_eff at the elements' peak B. The fields are the last
        iterate's solve."""
        curves = self._effective

        def propose(state):   # the state itself, read through self._effective_state
            self._build_host()
            self._solve()
            return np.log(curves.reluctivity(self._peak_flux(curves.items)))

        run_effective_loop(self, self._effective_state, propose)

    def _peak_flux(self, elements) -> np.ndarray:
        """(k,) sqrt(mean over the post-processing rule of max_t |B(t)|^2) [T] of elements (ascending) at the last
        solve."""
        peak = np.empty(elements.size)
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, flux, weights = rule_values_3d(self.dofs, self.values, chunk, 2 * self.order)
            squares = peak_flux_density((flux[..., 0], flux[..., 1], flux[..., 2])) ** 2
            peak[start:start + chunk.size] = np.sqrt(np.einsum('mq,mq->m', squares, weights) / weights.sum(axis=1))
        return peak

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
        non-winding elements, solid conductors included), magnetic_loss [W] ((omega / 2) Im int B* . nu B), each x
        window_mirror_factor (its images on the model mirror planes); per coil and solid conductor COIL_RESULT_KEYS
        (unfolded), per conductor <name>_loss; per core_loss region and per impedance_boundary / thin_layer <name>_loss
        (the surface energies join energy); {} before a solve."""
        if self._n_harmonic_solves == 0:
            return {}
        factor = self.window_mirror_factor
        values = {key: factor * self._totals[key] for key in ('energy', 'eddy_loss', 'magnetic_loss')}
        values['energy'] += factor * sum(energy for _, energy in self._surface_values.values())
        values.update({f'{name}_loss': factor * loss for name, (loss, _) in self._surface_values.items()})
        for coil in self.coils:
            result = self.coil_results(coil)
            values.update({f'{coil.name}_{key}': result[key] for key in COIL_RESULT_KEYS})
        for conductor in self.conductors:
            result = self.conductor_results(conductor)
            values.update({f'{conductor.name}_{key}': result[key] for key in (*COIL_RESULT_KEYS,
                                                                              *CONDUCTOR_EXTRA_KEYS)})
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})
        return values

    def work_counters(self) -> dict:
        """Solves; factorisations / recycled GMRES are the 'linear' role's record, or added here for a private
        (script) solver."""
        counters = {'solves': self._n_harmonic_solves}
        if self.picard is not None and self.picard.n_runs:
            counters.update(self.picard.work_counters())
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        """One log line: back end, unknowns, conductor border rows, circuit rows, solves, factorisations and recycled
        solves."""
        if self._host is None:
            return None
        solver = self.host_solver
        rows = 0 if self.circuit is None else self.circuit.n_rows
        copies = '' if self._sheet_split is None else f' ({self._sheet_split.n_copies:,} doubled sheet dofs)'
        return (f'{solver.back_end} Nedelec degree {self.order} tetrahedra at {self.frequency:.4g} Hz, '
                f'{self._host.free.size:,} unknowns{copies} + {len(self._host.bordered)} conductor rows + {rows} '
                'circuit rows, '
                f'{self._n_harmonic_solves} solves, {solver.n_factorizations} factorisations, '
                f'{solver.n_recycled_solves} recycled ({solver.total_recycled_iterations} GMRES iterations)')

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_boundary(self, faces, kind, field=(0.0, 0.0, 0.0)) -> None:
        """Condition on outer window faces (mesh face indices; a later call wins shared faces): 'insulation' (n x A =
        0, or n x A0 of the applied field), 'perfect_magnetic_conductor' (n x H = 0, natural) or 'magnetic_field' (n x H
        = n x field, field the complex H amplitude [A/m] (3,))."""
        positions = self._face_positions(faces, kind)
        self._refuse_periodic_positions(positions)
        field = np.asarray(field, dtype=np.complex128).reshape(3)
        if not np.isfinite(field).all():
            raise ValueError(f"{self._label()}: the applied H must be finite, got {field}")
        self._face_kind[positions] = FACE_KINDS.index(kind)
        self._face_field[positions] = field if kind == 'magnetic_field' else 0.0
        self._host_dirty = True

    def set_external_field(self, B_x: float, B_y: float, B_z: float) -> None:
        """Uniform applied flux density amplitude [T] at phase 0: n x A = n x A0, A0 = B x (r - c) / 2, on every
        insulation face (the default of the outer faces; an odd mirror plane is one, where n x A0 = 0); c on every odd
        mirror plane, else the window centre (mirror_fields.reference_point). Beside mirror planes B must fit each
        (finalize raises otherwise)."""
        field = np.array([B_x, B_y, B_z], dtype=np.float64)
        if not np.isfinite(field).all():
            raise ValueError(f'{self.type_label}: the external field must be finite, got {field}')
        if self._periodic is not None:
            raise ValueError(f'{self._label()}: an external field holds the cut faces of the periodic / sector '
                             'condition (a uniform field is no periodic image of itself)')
        self._external = field
        self._host_dirty = True

    def add_coil(self, name: str, mask, axis: str, turns: int, current: float = 1.0, phase: float = 0.0,
                 fill_factor: float = 1.0, drive: str = 'current', path=None) -> ACCoil3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding elements (closed around a hole in every
        section normal to the axis, coils3d): J = turns I curl(T per ampere), no eddy current in the winding; I =
        current e^(j phase deg) (drive 'current') or set by an external circuit (drive 'circuit'). A winding reaching
        model mirror planes joins its images in series (mirror_factor; set_mirror_faces first)."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if axis not in AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        if drive not in ('current', 'circuit'):
            raise ValueError(f"coil '{name}': drive must be 'current' or 'circuit', got {drive!r}")
        self._refuse_duplicate(name)
        winding = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        per_ampere, _length = coil_per_ampere(self.domain.mesh, winding, axis, int(turns), f"coil '{name}'",
                                              self.domain.locate, path)   # path: coils_general3d.CoilPath or None
        value = complex(float(current) * np.exp(1j * math.radians(float(phase))))
        coil = ACCoil3D(name, AXES.index(axis), int(turns), value, float(fill_factor), winding, per_ampere,
                        self._curl_load(per_ampere), math.nan, drive,
                        mirror_factor=self._coil_mirror_factor(name, self._coil_touched_faces(winding, per_ampere),
                                                               closed_winding=True),
                        terminal=open_terminal(self.domain.mesh, per_ampere, path))
        self.coils.append(coil)
        self._host_dirty = True   # the winding loses its eddy currents
        self._source_dirty = True
        return coil

    def add_lamination(self, name: str, mask, normal: str, stacking_factor: float,
                       thickness: float) -> LaminationRegion:
        """Laminated core on the masked window elements (homogenization.py): sheets of the elements' isotropic mu_dc
        and sigma_dc, `thickness` [m] each, normal along 'x' / 'y' / 'z', stacking factor = sheet share: complex
        in-plane / series normal permeability per axis, no eddy current of its own (no coil winding or conductor)."""
        if normal not in LAMINATION_NORMALS_3D:
            raise ValueError(f"laminated core '{name}': normal must be one of {LAMINATION_NORMALS_3D}, got {normal!r}")
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            raise ValueError(f"laminated core '{name}' selects no window element")
        region = LaminationRegion(name, elements, normal, float(stacking_factor), float(thickness))
        self.laminations.append(region)
        self._host_dirty = True
        return region

    def add_solid_conductor(self, name: str, mask, plus_face: str = 'x_lo', minus_face: str = 'x_hi',
                            drive: str = 'voltage', voltage: float = 1.0, current: float = 1.0,
                            phase: float = 0.0) -> ACSolidConductor3D:
        """Solid conductor on the masked elements (sigma_dc > 0 on every axis, no coil winding or other conductor)
        between its faces on the window sides plus_face and minus_face (insulation faces: electrodes): drive 'voltage'
        (V = voltage e^(j phase deg)), 'current' (I = current e^(j phase deg), entering at plus) or 'circuit'. The
        values belong to the unfolded conductor (every mirror image; set_mirror_faces first)."""
        if plus_face not in FACES_3D or minus_face not in FACES_3D or plus_face == minus_face:
            raise ValueError(f"solid conductor '{name}': plus_face and minus_face must be two different window sides "
                             f'of {FACES_3D}, got {plus_face!r}, {minus_face!r}')
        if drive not in CONDUCTOR_DRIVES:
            raise ValueError(f"solid conductor '{name}': drive must be one of {CONDUCTOR_DRIVES}, got {drive!r}")
        self._refuse_duplicate(name)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            raise ValueError(f"{self._label()}: solid conductor '{name}' selects no window element")
        amplitude = {'voltage': float(voltage), 'current': float(current)}.get(drive, 0.0)
        value = complex(amplitude * np.exp(1j * math.radians(float(phase))))
        current_factor, voltage_factor = self._conductor_mirror_factors(name, elements, plus_face, minus_face)
        conductor = ACSolidConductor3D(name, elements, plus_face, minus_face, drive, value, current_factor,
                                       voltage_factor)
        self.conductors.append(conductor)
        self._host_dirty = True
        self._source_dirty = True
        return conductor

    def add_core_loss(self, name, mask, parameters) -> CoreLossRegion:
        """core_loss feature (core_loss.CoreLossParameters) on the masked window elements: its density, integrated on
        the post-processing rule from the point B phasors, joins q_core and its totals [W] (x window_mirror_factor) the
        scalars per solve."""
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        region = self._core_losses.add(name, elements, parameters)
        self._source_dirty = True   # a solve publishes q_core
        return region

    def add_impedance_boundary(self, name: str, conductor_mask=None, faces=(), sigma: float = 5.8e7,
                               mu_r: float = 1.0) -> SurfaceTerm3D:
        """Leontovich surface impedance Z_s = (1 + j) / (sigma delta) of a good conductor: on outer window faces (mesh
        faces: the conductor beyond the window; they become perfect_magnetic_conductor numerics) and on the surface of
        the masked conductor elements, which leave the solve (no field inside; dofs only they touch held at 0)."""
        if not (float(sigma) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"impedance boundary '{name}': sigma > 0 and mu_r > 0 needed")
        excluded = None
        if conductor_mask is not None:
            excluded = np.asarray(to_host(conductor_mask), dtype=bool).reshape(-1) & self.window
            if not excluded.any():
                raise ValueError(f"{self._label()}: impedance boundary '{name}': the conductor selects no window "
                                 'element')
        faces = self._claim_surface_faces(name, faces)
        if excluded is None and not faces.size:
            raise ValueError(f"{self._label()}: impedance boundary '{name}' selects no conductor and no outer face")
        return self._add_surface_term(SurfaceTerm3D(name, 'impedance', faces, excluded, float(sigma), float(mu_r)))

    def add_thin_layer(self, name: str, faces, thickness: float, sigma: float, mu_r: float = 1.0,
                       backing: str = 'insulation', interior_faces=()) -> SurfaceTerm3D:
        """Conducting / magnetic sheet of `thickness` [m], sigma [S/m], mu_r, exact for any d / delta through the
        thickness: on outer window faces (mesh faces; they become perfect_magnetic_conductor numerics) one-sided with
        `backing` behind it ('insulation' n x A = 0, 'symmetry' n x H = 0); on `interior_faces` (mesh faces, e.g.
        object interfaces: those without a window element on both sides are dropped) the two-port on doubled
        tangential traces (the first host build splits the Nedelec dofs there: _split_sheets; add every sheet before
        it). The build refuses interior sheets beside coils (winding or drive field T), solid conductors, impedance
        conductors, an infinite-element layer, on periodic cuts and where three sides meet."""
        if backing not in LAYER_BACKINGS:
            raise ValueError(f"thin layer '{name}': backing must be one of {', '.join(LAYER_BACKINGS)}, got "
                             f'{backing!r}')
        if not (float(thickness) > 0.0 and float(sigma) >= 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"thin layer '{name}': thickness > 0, sigma >= 0 and mu_r > 0 needed")
        interior = np.unique(np.asarray(interior_faces, dtype=np.int64))
        if interior.size:
            if self._split_done:
                raise RuntimeError(f"{self._label()}: thin layer '{name}': interior sheets must be added before the "
                                   'first build (the dof split is fixed there)')
            first, second = side_members(self.domain.mesh.face_elements[interior], self.window)
            interior = interior[first & second]
        faces = self._claim_surface_faces(name, faces)
        if not (faces.size or interior.size):
            raise ValueError(f"{self._label()}: thin layer '{name}' selects no outer window face and no interior "
                             'face between two window elements')
        return self._add_surface_term(SurfaceTerm3D(name, 'thin_layer', faces, None, float(sigma), float(mu_r),
                                                    float(thickness), backing, interior if interior.size else None))

    def layer_results(self, term: SurfaceTerm3D) -> dict:
        """loss [W] and energy [J] (time averages, unfolded: x window_mirror_factor) of an impedance boundary or thin
        layer in the last solve."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: '{term.name}' needs a solve first")
        loss, energy = self._surface_values[term.name]
        factor = self.window_mirror_factor
        return {'loss': factor * loss, 'energy': factor * energy}

    def surface_loss_density(self):
        """Per-element float32 [W/m^3] on the backend (time average of the last solve, 0 before one): the loss of the
        impedance boundaries and thin layers as a volume density in the element beside each face (an impedance
        conductor's own excluded element across its surface, else the solved element beside the outer face; an
        interior sheet face half into each of its two elements), so its integral over the drawn window (x
        window_mirror_factor) is the sum of their <feature>_loss scalars (straight-sided element volumes); None without
        such a term. Computed on the first call after each solve; a persistent buffer: copy before keeping it."""
        if not self._surface_faces:
            return None
        if self._surface_density is None:
            self._surface_density = self.xp.zeros(self.window.size, dtype=DTYPE)
        if self._surface_density_solve != self._n_harmonic_solves:
            power = np.zeros(self.window.size)
            for term in self._surface_faces:
                # per face (omega / 2) Im(a^H K_f a), K_f = [[own, -mutual], [-mutual, own]] x M (one-sided: own M);
                # M is real symmetric, so a_s^H M a_s is real and a0^H M a1 + a1^H M a0 = 2 Re(a0^H M a1)
                mass = tangential_mass_blocks(term.sides[0], self.dofs)   # face data only: alike from both sides
                sides = [self.values[face_local_dofs(side, self.dofs)] for side in term.sides]
                squares = sum(np.einsum('ki,kij,kj->k', values.conj(), mass, values).real for values in sides)
                loss = 0.5 * self.omega * complex(term.own).imag * squares
                if len(sides) == 2:
                    cross = np.einsum('ki,kij,kj->k', sides[0].conj(), mass, sides[1]).real
                    loss = loss - self.omega * complex(term.mutual).imag * cross
                power += np.bincount(term.heated.ravel(), weights=np.repeat(0.5 * loss, 2), minlength=power.size)
            heated = np.flatnonzero(power)
            density = np.zeros(power.size)
            density[heated] = power[heated] / self.domain.mesh.volumes(heated)
            self.xp.copyto(self._surface_density, self.xp.asarray(density, dtype=DTYPE))
            self._surface_density_solve = self._n_harmonic_solves
        return self._surface_density

    def _claim_surface_faces(self, name, faces) -> np.ndarray:
        """Sorted outer mesh faces of a Robin term, made natural (perfect_magnetic_conductor numerics; the build
        checks that no later condition took them)."""
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if faces.size:
            self.set_boundary(faces, 'perfect_magnetic_conductor')
        return faces

    def _add_surface_term(self, term):
        if any(item.name == term.name for item in self._surface_terms):
            raise ValueError(f"{self._label()}: duplicate impedance / thin layer name '{term.name}'")
        self._surface_terms.append(term)
        self._host_dirty = True
        self._source_dirty = True
        return term

    def _surface_layout(self):
        """(solved elements, {name: CSR}, [_SurfaceHeat]) of the Robin terms and interior sheets: the window minus the
        impedance conductors (the first call splits the dofs along the interior sheets on it: _split_sheets), each
        term's tangential face mass times its admittance at this frequency (an interior sheet: _interior_sheet), and
        per face the elements taking its loss as heat (the conductor's own element across an impedance conductor's
        surface, else the solved element beside the outer face; both elements of an interior sheet face); refuses
        faces another condition or a mirror plane took and conductors overlapping coils or solid conductors."""
        mesh = self.domain.mesh
        excluded = np.zeros(self.window.size, dtype=bool)
        for term in self._surface_terms:
            if term.excluded is not None:
                excluded |= term.excluded
        for item in (*self.coils, *self.conductors):
            if ((item.winding if isinstance(item, ACCoil3D) else item.mask) & excluded).any():
                raise ValueError(f"{self._label()}: '{item.name}' overlaps an impedance-boundary conductor, which is "
                                 'not solved')
        if excluded.any():
            excluded_edges = np.unique(mesh.element_edges[excluded])
            for coil in self.coils:   # its load int T . curl W would need the conductor surface term
                if np.any(coil.per_ampere[excluded_edges] != 0.0):
                    raise NotImplementedError(f"{self._label()}: coil '{coil.name}' has its drive field T inside an "
                                              'impedance-boundary conductor (in its opening): keep the conductor out '
                                              'of the coil opening')
        solved = self._solvable_mask() & ~excluded
        if not solved.any():
            raise ValueError(f'{self._label()}: the impedance-boundary conductors fill the window')
        self._split_sheets(solved)
        pmc = FACE_KINDS.index('perfect_magnetic_conductor')
        mirror = np.concatenate([self._side_faces[face] for face in self.mirror_faces] or [np.zeros(0, np.int64)])
        matrices, heat_faces = {}, []
        for term in self._surface_terms:
            parts = []
            if term.interior is not None:
                matrix, heat = self._interior_sheet(term, solved, excluded)
                parts.append(matrix)
                heat_faces.append(heat)
            if term.faces.size:
                positions = self._face_positions(term.faces, 'perfect_magnetic_conductor')
                if (self._face_kind[positions] != pmc).any() or np.isin(term.faces, mirror).any():
                    raise ValueError(f"{self._label()}: '{term.name}' needs its outer faces free, but another face "
                                     'condition or a mirror plane holds them')
            faces = [term.faces]
            if term.excluded is not None:
                first, second = side_members(mesh.face_elements, solved)
                inner_first, inner_second = side_members(mesh.face_elements, term.excluded)
                faces.append(np.flatnonzero((first & inner_second) | (second & inner_first)))
            faces = np.unique(np.concatenate(faces))
            if faces.size:
                if term.kind == 'impedance':
                    admittance = surface_admittance(self.omega, term.sigma, term.mu_r)
                else:
                    admittance = backed_admittance(self.omega, term.sigma, term.mu_r, term.thickness, term.backing)
                face_set = region_faces(mesh, solved, faces)
                parts.append(assemble_tangential_mass(face_set, self.dofs, complex(admittance)))
                heated = face_set.elements
                if term.excluded is not None:
                    pairs = mesh.face_elements[face_set.faces].astype(np.int64)
                    other = np.where(pairs[:, 0] == heated, pairs[:, 1], pairs[:, 0])
                    heated = np.where((other >= 0) & term.excluded[np.maximum(other, 0)], other, heated)
                heat_faces.append(_SurfaceHeat((face_set,), complex(admittance), 0j, np.stack([heated, heated],
                                                                                               axis=1)))
            if not parts:
                raise ValueError(f"{self._label()}: '{term.name}' has no face against the solved region")
            matrices[term.name] = parts[0] if len(parts) == 1 else pattern_sum(parts)
        return np.flatnonzero(solved), matrices, heat_faces

    def _split_sheets(self, solved) -> None:
        """Once, at the first host build: the Nedelec dofs of every thin layer's interior faces doubled
        (fem.interface_layers.split_nedelec_interface grouped on the solved elements: an edge in a sheet keeps its dof
        on the side of its lowest element and gets a copy on the other, degree 2 each face's own dofs too; rim edges
        where a sheet ends inside the window stay shared, so the tangential A is continuous across the rim; three
        sides at an edge raise; a sheet reaching the window sides is split up to them), self.dofs replaced by the
        split map (originals
        keep their numbers, copies after them: held / tied ids taken before stay valid) and every dof-sized array of
        the features re-derived on it (A, the coil loads, the periodic constraints, the infinite layer's held dofs,
        the conductor binding). The single-valued maps (edge_map of T, the degree prolongation, the Lagrange maps of
        the terminal potentials) stay unsplit: their fields are continuous (_to_solve_map copies the values)."""
        if self._split_done:
            return
        self._split_done = True
        faces = [term.interior for term in self._surface_terms if term.interior is not None]
        if not faces:
            return
        split = split_nedelec_interface(self.domain.mesh, self.order, np.concatenate(faces), solved, junctions=False,
                                        label=f'{self._label()} thin layer')
        tied = [np.concatenate([destination, source]) for _, destination, source in self._periodic_conditions]
        if tied and np.isin(split.origin, np.concatenate(tied)).any():
            raise ValueError(f'{self._label()}: an interior thin layer reaches a periodic / sector cut (its doubled '
                             'edges would need ties side by side): keep the sheet off the cut faces')
        self.dofs = split_dof_map_3d(self.dofs, split)
        self._sheet_split = split
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        for coil in self.coils:
            coil.load = self._curl_load(coil.per_ampere)
        if self._periodic is not None:
            from ...fem.periodic_constraints import PeriodicConstraints
            self._periodic = PeriodicConstraints(self.dofs.n_dofs,
                                                 *(np.concatenate(parts) for parts in zip(*self._periodic_pairs)),
                                                 label=self._label)
        if self._infinite is not None:
            self._infinite_dofs = self.dofs.face_dofs(self._infinite_faces)
        self._binding = None

    def _interior_sheet(self, term, solved, excluded) -> tuple:
        """(CSR (n_dofs, n_dofs) complex, _SurfaceHeat) of an interior sheet: per face the two-port [[Y11, -Y12],
        [-Y12, Y11]] (layer_admittances: nu gamma coth / csch of gamma d) times the real tangential face mass on the
        traces of its two elements (face_elements[:, 0] / [:, 1], each its own side of the split map). Refuses a face
        beside an unsolved element (impedance conductor, beyond an infinite layer), a coil winding or its drive field
        T (int T . curl W would carry a sheet term), a solid conductor (E has a terminal part there), the
        infinite-element layer, and a face whose traces were not split (a sheet face whose edges all end inside)."""
        label, mesh = self._label(), self.domain.mesh
        faces = term.interior
        pairs = mesh.face_elements[faces].astype(np.int64)
        if (pairs < 0).any() or not solved[np.maximum(pairs, 0)].all():
            reason = ('an impedance-boundary conductor' if excluded[np.maximum(pairs, 0)].any()
                      else 'an element outside the solve (beyond an infinite-element layer)')
            raise ValueError(f"{label}: interior thin layer '{term.name}' lies beside {reason}: a sheet needs solved "
                             'elements on both sides')
        sides = (face_set(mesh, faces, pairs[:, 0]), face_set(mesh, faces, pairs[:, 1]))
        edges = np.unique(sides[0].edges)
        for coil in self.coils:
            if coil.winding[pairs].any() or np.any(coil.per_ampere[edges] != 0.0):
                raise ValueError(f"{label}: interior thin layer '{term.name}' touches coil '{coil.name}' (its winding "
                                 'or its drive field T, which fills the winding and its opening): keep the sheet out '
                                 'of both')
        for conductor in self.conductors:
            if conductor.mask[pairs].any():
                raise ValueError(f"{label}: interior thin layer '{term.name}' touches solid conductor "
                                 f"'{conductor.name}' (its E carries the terminal term): keep the sheet off it")
        if self._infinite is not None and (self._infinite.layer | self._infinite.outside)[pairs].any():
            raise ValueError(f"{label}: interior thin layer '{term.name}' lies in the infinite-element layer "
                             '(stretched coordinates): keep it inside')
        local = [face_local_dofs(side, self.dofs) for side in sides]
        if (local[0] == local[1]).all(axis=1).any():
            raise ValueError(f"{label}: interior thin layer '{term.name}': a face kept one trace on both sides (its "
                             'dofs were not split: a sheet face whose edges all end inside the window)')
        own, mutual = layer_admittances(self.omega, term.sigma, term.mu_r, term.thickness)
        mass = tangential_mass_blocks(sides[0], self.dofs)   # real (k, n, n): face data only, alike from both sides
        blocks = np.block([[own * mass, -mutual * mass], [-mutual * mass, own * mass]])
        matrix = element_blocks_csr(self.dofs.n_dofs, np.concatenate(local, axis=1), (blocks,))[0]
        return matrix, _SurfaceHeat(sides, complex(own), complex(mutual), pairs)

    def set_coil_current(self, coil: ACCoil3D, current: complex) -> None:
        """New prescribed complex current [A] of a 'current' coil (time-dependent / swept feature values)."""
        if coil.drive != 'current':
            raise ValueError(f"coil '{coil.name}' is driven by an external circuit; its current is solved")
        coil.current = complex(current)
        self._source_dirty = True

    def set_conductor_value(self, conductor: ACSolidConductor3D, value: complex) -> None:
        """New prescribed complex terminal voltage / current of a 'voltage' / 'current' solid conductor (unfolded)."""
        if conductor.drive == 'circuit':
            raise ValueError(f"solid conductor '{conductor.name}' is driven by an external circuit; its current is "
                             'solved')
        conductor.value = complex(value)
        self._source_dirty = True

    def coil_results(self, coil: ACCoil3D) -> dict:
        """Complex current and terminal voltage V = m (R_dc I + j omega flux linkage) (flux linkage = int T / I . B dV
        over the hole and winding, all sources included; m the mirror_factor: the unfolded coil), Z = V / I ->
        resistance, inductance, power (COIL_RESULT_KEYS), flux_linkage_re / _im [Wb] (unfolded) and mirror_factor."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: coil '{coil.name}' needs a solve first")
        current = coil.solved_current
        linkage = coil.mirror_factor * complex(coil.load @ self.values)
        voltage = coil.mirror_factor * coil.resistance * current + 1j * self.omega * linkage
        return {**coil_result_values(current, voltage, self.omega, 'stranded', coil.drive),
                'flux_linkage_re': linkage.real, 'flux_linkage_im': linkage.imag,
                'mirror_factor': coil.mirror_factor}

    def impedance_matrix(self) -> tuple:
        """(device names, complex Z [n, n] in Ohm) of the coils, then the current- / circuit-driven solid conductors,
        by superposition on the kept factor: device j alone at unit current of the UNFOLDED device (held dofs, faces,
        the external field and every other source off), Z_ij = V_i (unfolded terminal voltage: coils m (R_dc delta_ij
        + j omega load . A), conductors voltage_factor j omega q). One direct re-solve per device; voltage-driven
        conductors refused (drive them by current)."""
        if self._periodic is not None:
            raise NotImplementedError(f"{self.type_label} '{self.name}': the impedance matrix is not available beside a "
                                      'periodic / sector condition (the superposition solve does not reduce the tied '
                                      'edges)')
        if self._n_harmonic_solves == 0 or self._host_dirty:
            raise RuntimeError(f'{self._label()}: the impedance matrix needs a solve of the current model first')
        host = self._host
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                raise ValueError(f"{self._label()}: the impedance matrix drives every device by its current; solid "
                                 f"conductor '{conductor.name}' is voltage-driven: set its drive to current")
        devices = [*self.coils, *host.bordered]
        if not devices:
            raise ValueError(f'{self._label()}: the impedance matrix needs at least one coil or solid conductor')
        n_free = host.free.size
        rows = {id(conductor): n_free + position for position, conductor in enumerate(host.bordered)}
        coil_ids = {id(coil) for coil in self.coils}
        impedance = np.empty((len(devices), len(devices)), dtype=np.complex128)
        for j, driven in enumerate(devices):
            rhs = np.zeros(n_free + len(host.bordered), dtype=np.complex128)
            if id(driven) in coil_ids:
                rhs[:n_free] = driven.load[host.free]
            else:
                rhs[rows[id(driven)]] = 1.0 / driven.current_factor
            solution = self._factor.solve(host.matrix, rhs, self._operator_revision)
            values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
            values[host.free] = solution[:n_free]
            for i, device in enumerate(devices):
                if id(device) in coil_ids:
                    resistance = device.resistance if i == j else 0.0
                    impedance[i, j] = device.mirror_factor * (resistance + 1j * self.omega
                                                              * complex(device.load @ values))
                else:
                    impedance[i, j] = device.voltage_factor * 1j * self.omega * complex(solution[rows[id(device)]])
        return tuple(device.name for device in devices), impedance

    def conductor_results(self, conductor: ACSolidConductor3D) -> dict:
        """Complex terminal current I and voltage V of the unfolded conductor, Z = V / I -> resistance, inductance,
        power Re(V I*) / 2 (COIL_RESULT_KEYS), loss [W] = int sigma |E|^2 / 2 over the conductor (unfolded; power =
        loss + the magnetic loss its field drives, exactly), dc_resistance [Ohm], current_factor and voltage_factor."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: solid conductor '{conductor.name}' needs a solve first")
        index = next(position for position, item in enumerate(self.conductors) if item is conductor)
        images = conductor.current_factor * conductor.voltage_factor
        return {**coil_result_values(conductor.terminal_current, conductor.terminal_voltage, self.omega, 'solid',
                                     conductor.drive),
                'loss': images * self._totals['conductor_loss'][index], 'dc_resistance': conductor.dc_resistance,
                'current_factor': conductor.current_factor, 'voltage_factor': conductor.voltage_factor}

    def field_energy(self) -> float:
        """Time-averaged magnetic energy (1/4) Re int B* . nu B dV [J] (unfolded)."""
        return self.scalars().get('energy', math.nan)

    def magnetic_stress_fields(self) -> tuple:
        """((B_x, B_y, B_z), (H_x, H_y, H_z)) complex64 peak phasors (exp(+j omega t)) on the backend: element means of
        the last solve (n_elements,), H = nu B with the solve's complex reluctivity (constant per element)."""
        if self._n_harmonic_solves == 0 or self._host is None:
            raise RuntimeError(f'{self._label()}: the magnetic stress fields need a solve first')
        xp = self.xp
        flux = [self._element_values[f'B_{axis}_re'] + 1j * self._element_values[f'B_{axis}_im'] for axis in AXES]
        nu = self._host.nu
        field = [nu[:, index] * values for index, values in enumerate(flux)]
        if self._host.nu_cross is not None:   # the symmetric small-signal tensor's off-diagonal entries
            for column, (a, b) in enumerate(_CROSS_PAIRS):
                field[a] = field[a] + self._host.nu_cross[:, column] * flux[b]
                field[b] = field[b] + self._host.nu_cross[:, column] * flux[a]
        return (tuple(xp.asarray(values, dtype=np.complex64) for values in flux),
                tuple(xp.asarray(values, dtype=np.complex64) for values in field))

    def lorentz_force_density(self) -> tuple:
        """(f_x, f_y, f_z) host (n_elements,) [N/m^3]: element means of the time-averaged force density Re(J x B*) / 2
        of the last solve, J = coil + eddy + solid-conductor current density; the element integral is exact on the
        post-processing rule (degree 2 x Nedelec degree), divided by the volume; 0 off the conductors and windings.
        Reads only what solution_state keeps (A, the conductor voltages, the circuit currents)."""
        if self._n_harmonic_solves == 0 or self._host is None:
            raise RuntimeError(f'{self._label()}: the Lorentz force needs a solve first')
        host = self._host
        force = np.zeros((self.window.size, 3))
        coil_density = self._coil_density()
        carrying = self.elements[(host.sigma_eddy[self.elements] > 0.0).any(axis=1)
                                 | (coil_density[self.elements] != 0).any(axis=1)]
        degree = 2 * self.order
        voltages = [conductor.voltage for conductor in self.conductors]
        for start in range(0, carrying.size, POST_CHUNK):
            chunk = carrying[start:start + POST_CHUNK]
            potential, flux, weights = rule_values_3d(self.dofs, self.values, chunk, degree)
            field = self._electric_field(potential, chunk, degree, voltages)
            current = coil_density[chunk][:, None, :] + host.sigma_eddy[chunk][:, None, :] * field
            density = 0.5 * np.real(np.cross(current, np.conj(flux)))
            force[chunk] = np.einsum('mqc,mq->mc', density, weights) / weights.sum(axis=1)[:, None]
        return force[:, 0], force[:, 1], force[:, 2]

    def solution_state(self, materials=False) -> dict:
        """Host copies of what lagrange_field, the scalars and lorentz_force_density read: A, the element fields and
        totals, the solved circuit currents, the conductors' drawn voltages and currents; materials: the permeability
        and conductivity arrays."""
        state = {'values': self.values.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'totals': dict(self._totals),
                 'core_totals': [dict(region.totals) for region in self._core_losses.regions],
                 'circuit_currents': [coil.circuit_current for coil in self.coils],
                 'conductors': [(conductor.voltage, conductor.current, conductor.circuit_current)
                                for conductor in self.conductors]}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in (*PERMEABILITY_NAMES, *CONDUCTIVITY_NAMES)}

    def restore_solution(self, state) -> None:
        if len(state['conductors']) != len(self.conductors):
            raise ValueError(f"{self._label()}: the saved solid conductors differ from this physics' conductors")
        self.values = state['values'].copy()
        self._surface_density_solve = -1   # surface_loss_density: recomputed from the restored A
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._totals = dict(state['totals'])
        for region, totals in zip(self._core_losses.regions, state['core_totals']):
            region.totals = dict(totals)
        for coil, current in zip(self.coils, state['circuit_currents']):
            coil.circuit_current = current
        for conductor, (voltage, current, circuit_current) in zip(self.conductors, state['conductors']):
            conductor.voltage, conductor.current, conductor.circuit_current = voltage, current, circuit_current
        xp = self.xp
        for name in AC_3D_FIELD_NAMES:
            self._state[name][...] = xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(device, column, voltage_scale, series, offset)] of the circuit-driven coils and conductors on the bordered
        system (free dofs, then the conductor rows). Coil: column load[free], V = m (R_dc I + j omega load . A) with
        the held dofs' part as offset (m its mirror_factor: images in series). Conductor: the border row's rhs gains
        I / current_factor (the drawn share of the unfolded current), V = voltage_factor j omega q."""
        n_free = host.matrix.shape[0] - len(host.bordered)   # the free dofs, or their periodic class roots
        size = n_free + len(host.bordered)
        ports = []
        for coil in self.coils:
            if coil.drive == 'circuit':
                column = np.zeros(size, dtype=np.complex128)
                column[:n_free] = self._restrict(coil.load[host.free])
                factor = coil.mirror_factor
                scale = 1j * self.omega * factor
                held = complex(coil.load[host.fixed] @ host.fixed_values)
                ports.append((coil, column, scale, factor * coil.resistance, scale * held))
        for position, conductor in enumerate(host.bordered):
            if conductor.drive == 'circuit':
                column = np.zeros(size, dtype=np.complex128)
                column[n_free + position] = 1.0 / conductor.current_factor
                ports.append((conductor, column,
                              1j * self.omega * conductor.voltage_factor * conductor.current_factor, 0.0, 0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the eliminated bordered system for an rhs of its size on the current factor."""
        return self._factor.solve(self._host.matrix, rhs, self._operator_revision)

    # --- internals ----------------------------------------------------------------
    def _refuse_duplicate(self, name) -> None:
        if any(item.name == name for item in (*self.coils, *self.conductors)):
            raise ValueError(f"{self._label()}: duplicate coil / conductor name '{name}'")

    def _reluctivities(self):
        """((n_elements, 3) complex diagonal nu = 1 / (mu0 (mu_dc - j mu_dc_loss)) per axis on the window (1 / mu0 off
        it), (k,) complex loss factors 1 / (1 - j mu_dc_loss / mu_dc) of the bound small-signal elements, None without
        a bias). effective_curve elements take exp(state) times their loss factor; the biased elements' tensor goes
        in by _curl_matrix, their diagonal here (for the post-processing)."""
        window = self.window
        mu = self._permeabilities()
        loss = np.zeros(mu.shape[0])
        if 'mu_dc_loss' in self.domain.materials.property_names():
            loss = self._host_material('mu_dc_loss')
            if not (np.isfinite(loss[window]).all() and (loss[window] >= 0.0).all()):
                raise ValueError(f'{self._label()}: mu_dc_loss must be finite and >= 0 in every window element')
        loss = np.where(window, loss, 0.0)
        nu = 1.0 / (MU0 * (mu - 1j * loss[:, None]))
        if self.laminations:
            nu, self._laminated = laminated_reluctivities_3d(nu, self._conductivities(), self.omega,
                                                             self.laminations, self._label())
            special = [self._effective.items] if self._effective is not None else []
            special += [self._bias[2]] if self._bias is not None else []
            if any(self._laminated[np.asarray(items)].any() for items in special):
                raise NotImplementedError(f'{self._label()}: a laminated core takes the linear sheet permeability; '
                                          'effective_curve / small_signal elements inside it are not supported')
        if self._effective is not None:
            items = self._effective.items
            nu[items] = (np.exp(self._effective_state) * loss_factor(mu[items, 0], loss[items]))[:, None]
        factors = None
        if self._bias is not None:
            _, _, elements, pairs = self._bias
            factors = loss_factor(mu[elements, 0], loss[elements])
            nu[elements] = pairs[:, :3] * factors[:, None]
        return nu, factors

    def _curl_matrix(self, nu, factors, mass):
        """(K, M) of the window elements streamed into the dof map's kept pattern (assemble_nedelec_parts_3d: no block
        stacks, the slot map kept across frequencies); a bound small-signal bias replaces its elements' K blocks per
        chunk by the full tensor ones (nedelec_curl_tangent_blocks_3d of the real pairs, times the loss factors).
        Returns (K, M, nu_cross (n, 3) complex or None)."""
        dofs = self.dofs
        nu_mapped, mass_mapped = self._mapped(nu, mass)   # infinite-element layer: SplitCoefficients
        if self._bias is None:
            def blocks(chunk):
                return nedelec_blocks_3d(dofs, nu_mapped, mass_mapped, chunk)[1:]
            curl, mass_matrix = assemble_nedelec_parts_3d(dofs, [(self.elements, blocks)])
            return curl, mass_matrix, None
        _, _, biased, pairs = self._bias   # sorted window elements (bind_bias_source)
        n_points = tetrahedron_rule(2 * self.order).weights.size

        def biased_blocks(chunk):
            _, curl_blocks, mass_blocks = nedelec_blocks_3d(dofs, nu_mapped, mass_mapped, chunk)
            if not len(chunk):
                return curl_blocks, mass_blocks
            low, high = (int(value) for value in np.searchsorted(biased, (chunk[0], chunk[-1] + 1)))
            positions = np.searchsorted(chunk, biased[low:high])
            if high > low and not np.array_equal(chunk[np.minimum(positions, len(chunk) - 1)], biased[low:high]):
                raise ValueError(f'{self._label()}: a small-signal bias element is not a window element')
            for start in range(low, high, POST_CHUNK):
                stop = min(start + POST_CHUNK, high)
                tensor = np.broadcast_to(pairs[start:stop, None, :], (stop - start, n_points, 6))
                blocks = nedelec_curl_tangent_blocks_3d(dofs, tensor, biased[start:stop])
                curl_blocks[positions[start - low:stop - low]] = blocks * factors[start:stop, None, None]
            return curl_blocks, mass_blocks
        curl, mass_matrix = assemble_nedelec_parts_3d(dofs, [(self.elements, biased_blocks)])
        cross = np.zeros((self.window.size, 3), dtype=np.complex128)
        cross[biased] = pairs[:, 3:] * factors[:, None]
        return curl, mass_matrix, cross

    def _external_dofs(self):
        """Full-map dofs of A0 = B x (r - c) / 2 (NedelecMagnetics3D._applied_potential_dofs: exact in degree 1,
        prolongated for degree 2; c on every odd mirror plane)."""
        return self._applied_potential_dofs(self._external)

    def _constraints(self):
        """(fixed dofs, fixed values): the insulation faces' tangential dofs (0, or the applied field's A0; beside
        infinite elements the lift g: A0 about the layer centre on the inner region's dofs, 0 on the layer's), the
        layer's outer surface (0) and every dof no solved element touches (0)."""
        fixed = self._held_dofs()
        if self._external is None:
            return fixed, np.zeros(fixed.size, dtype=np.complex128)
        values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        held = self.dofs.face_dofs(self.outer_faces[self._face_kind == 0])
        if held.size:
            source = self._external_dofs() if self._infinite is None else self._infinite_lift
            values[held] = source[held]
        values[self._infinite_dofs] = 0.0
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
        for index, part in enumerate(parts):
            field = part[:3] + 1j * part[3:]
            if np.any(field):
                load += self._field_face_load(rows[groups == index], field)
        return load

    def _bind_conductors(self, sigma_eddy, winding) -> None:
        """Terminal potentials of every solid conductor (NedelecMagnetics3D._bind_conductor), kept while the coils,
        conductors, eddy conductivities and face kinds are those of the last binding (a frequency change keeps
        them)."""
        key = tuple(id(item) for item in (*self.coils, *self.conductors))
        cached = self._binding
        if (cached is not None and cached[0] == key and np.array_equal(cached[1], sigma_eddy)
                and np.array_equal(cached[2], self._face_kind)):
            return
        self._binding = None
        self._conductor_of = np.full(self.window.size, -1, dtype=np.int64)
        if not self.conductors:
            return
        gradient_matrix = nedelec_gradient_matrix(self.dofs)
        lagrange = lagrange_dofs_3d(self.domain.mesh, self.order)
        for index, conductor in enumerate(self.conductors):
            self._bind_conductor(index, conductor, sigma_eddy, winding, gradient_matrix, lagrange)
        self._binding = (key, sigma_eddy.copy(), self._face_kind.copy())

    def _build_host(self):
        """Complex operator K(nu) + M(alpha + j omega sigma_eddy) on the window elements, its elimination bordered by
        the current / circuit conductor rows, the conductor potentials and the coil resistances."""
        self._check_coil_terminals()
        if self._surface_terms:   # impedance conductors leave the solve: no element blocks, their own dofs held
            self.elements, self._surface_matrices, self._surface_faces = self._surface_layout()
            self._surface_density_solve = -1
        nu, factors = self._reluctivities()
        sigma = self._conductivities()
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            winding |= coil.winding
        laminated = np.zeros(self.window.size, dtype=bool)
        for region in self.laminations:
            laminated |= region.mask
        sigma_eddy = np.where((winding | laminated)[:, None], 0.0, sigma)
        self._infinite_lift = None
        if self._infinite is not None:
            self._check_infinite_ac(nu, sigma)
            if self._external is not None:
                self._infinite_lift = self._background_lift()
        fixed, fixed_values = self._constraints()
        if self._periodic is not None:   # every held value is 0 (no external field beside the ties)
            fixed, free, self._reduction = self._periodic_split(fixed)
            fixed_values = np.zeros(fixed.size, dtype=np.complex128)
        else:
            free_mask = np.ones(self.dofs.n_dofs, dtype=bool)
            free_mask[fixed] = False
            free = np.flatnonzero(free_mask)
            self._reduction = None
        bordered = tuple(conductor for conductor in self.conductors if conductor.drive in ('current', 'circuit'))
        n_rows = 0 if self.circuit is None else self.circuit.n_rows
        n_unknowns = free.size + len(bordered) + n_rows
        self.host_solver.hint_unknowns(n_unknowns)
        if self.host_solver.back_end not in CUDSS_BACK_ENDS and n_unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
            raise ValueError(f'{self._label()}: {n_unknowns:,} complex unknowns exceed the '
                             f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct solver: coarsen the mesh '
                             'away from the conductors, use linear elements or shrink the domain')
        self._bind_conductors(sigma_eddy, winding)
        alpha = self.gauge_regularization / (MU0 * self._diagonal ** 2)
        mass = alpha + 1j * self.omega * sigma_eddy
        curl, mass_matrix, nu_cross = self._curl_matrix(nu, factors, mass)
        operator = pattern_sum([curl, mass_matrix, *self._surface_matrices.values()])
        face_load = self._face_load()
        self._layer_curl = None
        if self._infinite is not None:
            self._layer_curl, layer_mass = self._layer_matrices(nu, mass)
            if self._infinite_lift is not None:
                face_load = face_load + self._background_load(self._layer_curl, layer_mass)
        rows = operator[free]
        matrix = rows[:, free].tocsr()
        lift = rows[:, fixed] @ fixed_values
        if self._reduction is not None:   # periodic ties: P^T K P on the class roots
            matrix, lift = self._reduction.reduce(matrix), self._reduction.restrict(lift)
        if bordered:
            import scipy.sparse   # lazy (module rule)
            scale = 1j * self.omega
            columns = scipy.sparse.csr_matrix(np.stack([scale * self._restrict(conductor.coupling[free])
                                                        for conductor in bordered], axis=1))
            diagonal = scipy.sparse.diags([scale * conductor.conductance for conductor in bordered])
            matrix = scipy.sparse.bmat([[matrix, columns], [columns.T, diagonal]], format='csr')
            lift = np.concatenate((lift, [scale * complex(conductor.coupling[fixed] @ fixed_values)
                                          for conductor in bordered]))
        for coil in self.coils:
            coil.resistance = self._coil_resistance(coil, sigma)
        self._host = _HostSystem3D(free, fixed, fixed_values, matrix, lift, face_load, nu, nu_cross, sigma,
                                   sigma_eddy, bordered)
        self._operator_revision += 1
        self._host_dirty = False
        self._source_dirty = True
        if self.circuit is not None:
            self.circuit.operator_changed()

    # --- infinite elements -----------------------------------------------------------------------------------------
    def _check_infinite_ac(self, nu, sigma) -> None:
        """NedelecMagnetics3D._check_infinite_layer, then: nu = 1 / mu0 in the layer (no mu_dc_loss, laminated core,
        effective curve or small-signal bias there), no core_loss region and no impedance boundary / thin layer on or
        beyond it; beside an external field every natural window face of the layer is crossed normally by it (n x H0
        = 0: the layer's natural condition holds the reduced field)."""
        mapping = self._infinite
        label = self._label()
        self._check_infinite_layer(self._permeabilities(), sigma)
        layer = mapping.layer & self.window
        beyond = (mapping.layer | mapping.outside) & self.window
        if not np.allclose(nu[layer], 1.0 / MU0, rtol=1e-9, atol=0.0):
            raise ValueError(f'{label}: the infinite-element layer must be lossless air: no mu_dc_loss, laminated core, '
                             'effective_curve or small_signal (saturating) material there')
        if (self._core_losses.region_of[beyond] >= 0).any():
            raise ValueError(f'{label}: a core_loss region reaches the infinite-element layer or beyond it: keep it '
                             'inside')
        owners = self._outer_face_owners()
        for term in self._surface_terms:
            if term.excluded is not None and (term.excluded & beyond).any():
                raise ValueError(f"{label}: impedance boundary '{term.name}' has its conductor in the infinite-element "
                                 'layer: keep it inside')
            if term.faces.size and layer[owners[np.searchsorted(self.outer_faces, term.faces)]].any():
                raise ValueError(f"{label}: '{term.name}' lies on faces of the infinite-element layer (stretched "
                                 'coordinates): keep impedance boundaries and thin layers off it')
        if self._external is not None:
            natural = (self._face_kind != 0) & layer[owners]
            for face in FACES_3D:
                tangential = np.delete(self._external, AXES.index(face[0]))
                positions = np.searchsorted(self.outer_faces, self._side_faces[face])
                if np.any(tangential != 0.0) and natural[positions].any():
                    raise ValueError(f'{label}: the external field runs along the natural (perfect magnetic '
                                     f'conductor) face {face} of the infinite-element layer, whose natural condition '
                                     'holds the reduced field there: make the field normal to that face or make it '
                                     'magnetic insulation')

    def _background_lift(self) -> np.ndarray:
        """(n_dofs,) complex g: A0 = B x (r - c) / 2 about the layer centre c on the dofs of the inner region, 0
        elsewhere: A is the total potential inside, the reduced one (total - A0) on the layer's own dofs."""
        mapping = self._infinite
        lift = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        ids = self.dofs.element_dofs_of(mapping.inner & self.window)
        lift[ids] = self._applied_potential_dofs(self._external, centre=mapping.center)[ids]
        return lift

    def _background_load(self, layer_curl, layer_mass) -> np.ndarray:
        """(n_dofs,) complex load of the applied field beside infinite elements: int_inner curl W . H0 dV (H0 = B /
        mu0; with the natural window faces of the inner region corrected by +int W . (n x H0) dS, so their condition
        holds the total field) + (K + M)_layer g. Equals -int_layer' curl'W' . H0 dV' of the reduced layer field
        without its divergent outer-surface term; orthogonal to gradients but for the gauge part M_layer g (consistent
        with the operator)."""
        mapping = self._infinite
        mesh = self.domain.mesh
        field = np.asarray(self._external, dtype=np.float64) / MU0
        edge_values = (mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]]) @ field
        inner = np.flatnonzero(mapping.inner & self.window)
        load = self._curl_load(edge_values, inner).astype(np.complex128)
        rows = np.flatnonzero((self._face_kind != 0) & mapping.inner[self._outer_face_owners()])
        if rows.size:
            load -= self._field_face_load(rows, field)
        lift = self._infinite_lift
        load += layer_curl @ lift
        if layer_mass is not None:
            load += layer_mass @ lift
        return load

    def _source_load(self):
        """(n_dofs,) complex coil, face and voltage-conductor (-V c, V the drawn share) load of the prescribed sources
        (circuit-driven coils excluded)."""
        load = self._host.face_load.copy()
        for coil in self.coils:
            if coil.drive == 'current' and coil.current != 0:
                load += coil.current * coil.load
        for conductor in self.conductors:
            if conductor.drive == 'voltage' and conductor.value != 0:
                load -= (conductor.value / conductor.voltage_factor) * conductor.coupling
        return load

    def _solve(self):
        """Solve the eliminated bordered system (closed through the circuit rows when a circuit drives devices); the
        conductors' drawn voltages and currents I = j omega c . A + V G_c."""
        host = self._host
        n_free = host.matrix.shape[0] - len(host.bordered)   # the free dofs, or their periodic class roots
        border = np.array([conductor.value / conductor.current_factor if conductor.drive == 'current' else 0j
                           for conductor in host.bordered], dtype=np.complex128)
        rhs = np.concatenate((self._restrict(self._source_load()[host.free]), border)) - host.lift
        if self.circuit is None:
            solution = self._factor.solve(host.matrix, rhs, self._operator_revision)
        else:
            solution = self.circuit.solve_harmonic(self, host, rhs)
        values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        values[host.free] = self._prolong(solution[:n_free])
        values[host.fixed] = host.fixed_values
        self.values = values
        scale = 1j * self.omega
        rows = {id(conductor): n_free + position for position, conductor in enumerate(host.bordered)}
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                conductor.voltage = conductor.value / conductor.voltage_factor
            else:
                conductor.voltage = complex(scale * solution[rows[id(conductor)]])
            conductor.current = complex(scale * (conductor.coupling @ values)
                                        + conductor.voltage * conductor.conductance)
        self._n_harmonic_solves += 1

    def _electric_field(self, potential, chunk, degree, voltages):
        """E (m, q, 3) = -j omega A - V_k grad phi0_k at the tetrahedron_rule(degree) points of chunk (potential: A
        there)."""
        return self._subtract_conductor_fields(-1j * self.omega * potential, chunk, degree, voltages)

    def _publish(self):
        """Element means of B, J (coil + sigma E, E = -j omega A - V grad phi0), q_eddy (solid conductors included),
        q_magnetic, w_mag and their drawn totals, the per-conductor losses; float32 state copies. An infinite-element
        layer shows the pulled-back B = curl A (of the reduced A beside an external field) and w_mag 0; its energy
        joins the total from its mapped curl matrix."""
        host = self._host
        count = self.window.size
        values = {name: np.zeros(count) for name in AC_3D_FIELD_NAMES}
        coil_density = self._coil_density()
        voltages = [conductor.voltage for conductor in self.conductors]
        conductor_loss = np.zeros(len(self.conductors))
        degree = 2 * self.order
        energy = eddy = magnetic = 0.0
        core = self._core_losses
        core_integrals = np.zeros((len(CORE_LOSS_COMPONENTS), count)) if core else None
        layer = None if self._infinite is None else self._infinite.layer
        reduced = self._layer_values()
        for start in range(0, self.elements.size, POST_CHUNK):
            chunk = self.elements[start:start + POST_CHUNK]
            potential, flux, weights = rule_values_3d(self.dofs, self.values, chunk, degree)
            in_layer = None if layer is None else layer[chunk]
            if reduced is not self.values and in_layer.any():   # the reduced field in the layer
                flux[in_layer] = rule_values_3d(self.dofs, reduced, chunk[in_layer], degree)[1]
            volume = weights.sum(axis=1)
            nu = host.nu[chunk]
            mean_flux = np.einsum('mqc,mq->mc', flux, weights) / volume[:, None]
            field = self._electric_field(potential, chunk, degree, voltages)
            eddy_density = host.sigma_eddy[chunk][:, None, :] * field
            mean_current = coil_density[chunk] + np.einsum('mqc,mq->mc', eddy_density, weights) / volume[:, None]
            squared = np.abs(flux) ** 2
            energy_density = 0.25 * np.einsum('mqc,mc,mq->m', squared, nu.real, weights)
            magnetic_density = 0.5 * self.omega * np.einsum('mqc,mc,mq->m', squared, nu.imag, weights)
            if host.nu_cross is not None:   # B* . nu B of a small-signal tensor: + 2 nu_ab Re(B_a* B_b), a < b
                cross = host.nu_cross[chunk]
                products = np.stack([2.0 * np.real(np.conj(flux[..., a]) * flux[..., b]) for a, b in _CROSS_PAIRS],
                                    axis=-1)
                energy_density += 0.25 * np.einsum('mqc,mc,mq->m', products, cross.real, weights)
                magnetic_density += 0.5 * self.omega * np.einsum('mqc,mc,mq->m', products, cross.imag, weights)
            if in_layer is not None:   # stretched coordinates: the layer's energy comes from its mapped matrix below
                energy_density[in_layer] = 0.0
            eddy_loss = 0.5 * np.einsum('mqc,mc,mq->m', np.abs(field) ** 2, host.sigma_eddy[chunk], weights)
            owners = self._conductor_of[chunk]
            if self.conductors:
                inside = owners >= 0
                conductor_loss += np.bincount(owners[inside], weights=eddy_loss[inside],
                                              minlength=len(self.conductors))
            for axis, name in enumerate(AXES):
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
        if self._layer_curl is not None:   # (1/4) Re(a^H K_layer a), a the (reduced) potential; lossless air
            energy += 0.25 * float(np.real(np.vdot(reduced, self._layer_curl @ reduced)))
        self._element_values = values
        self._surface_values = {name: surface_loss_and_energy(matrix, self.values, self.omega)
                                for name, matrix in self._surface_matrices.items()}
        self._totals = {'energy': energy, 'eddy_loss': eddy, 'magnetic_loss': magnetic,
                        'conductor_loss': tuple(float(value) for value in conductor_loss)}
        if core:
            items = core.items
            core.set_totals(items, core_integrals[:, items], self.window_mirror_factor)
        xp = self.xp
        for name in AC_3D_FIELD_NAMES:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)

    def _layer_values(self) -> np.ndarray:
        """A as the infinite-element layer's elements read it: self.values, minus the applied field's lift beside an
        external field (the reduced potential; the very array self.values without one)."""
        return self.values if self._infinite_lift is None else self.values - self._infinite_lift

    def _record_probes(self, time, replace_same_time) -> None:
        """|B| or |J| (coil density + sigma_eddy E, E with the conductor term) at the probe points (in an
        infinite-element layer the pulled-back B of the reduced field)."""
        if not self.probes:
            return
        host = self._host
        reduced = self._layer_values()
        layer = None if self._infinite is None else self._infinite.layer
        coil_density = self._coil_density() if any(probe.field_component == 'J_abs' for probe, _, _ in self.probes) \
            else None
        for probe, element, reference in self.probes:
            points = reference[None, :]
            source = reduced if layer is not None and layer[element] else self.values
            potential, flux = evaluate_nedelec_3d(self.dofs, source, np.array([element]), points)
            if probe.field_component == 'B_abs':
                value = float(np.sqrt(np.sum(np.abs(flux[0]) ** 2)))
            else:
                field = -1j * self.omega * potential[0]
                owner = self._conductor_of[element]
                if owner >= 0:
                    conductor = self.conductors[owner]
                    gradient, _ = evaluate_nedelec_3d(self.dofs, conductor.gradient, np.array([element]), points)
                    field = field - conductor.voltage * gradient[0]
                current = coil_density[element] + host.sigma_eddy[element] * field
                value = float(np.sqrt(np.sum(np.abs(current) ** 2)))
            probe.record_value(np.float32(value), time, replace_same_time)
