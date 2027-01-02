"""magnetic_fields_ac_3d on a tetrahedron mesh (MagneticACFEMPhysics3D, on nedelec_common3d.NedelecMagnetics3D): the
time-harmonic A formulation curl(nu curl A) + j omega sigma A + alpha A = J_s by Nedelec (first kind) degree 1 / 2 edge
elements on the window elements, alpha = a small real gauge regularisation; stranded coils as T (coils3d, J_s = curl
T) with the gauge-consistent load int T . curl W; solid conductors between two terminal faces (E = -j omega A - V grad
phi0, phi0 the DC terminal potential; driven by a voltage, a current or an external circuit: one border row per
current / circuit conductor); outer faces magnetic insulation (n x A = 0, or the applied field's n x A0), perfect
magnetic conductor or an applied tangential H; model mirror planes (symmetry / antisymmetry features or another
physics' planes: MirrorTotals factors on every total); thin gaps on interior faces (add_thin_gap: a real face stiffness
in the operator, its energy in the energy total). One complex symmetric host factor per operator through the
'linear' sparse_direct role (circuit.RecycledFactor). Fields per element (D12), display by lagrange_field. Saturating
materials (ac_nonlinear): 'effective_curve' (fixed point on ln nu_eff of the J_s / bh_curve elements) or
'small_signal' (the full differential reluctivity tensor of a magnetostatics_3d bias on the same tetrahedra, assembled
by fem.assembly3d.nedelec_curl_tangent_blocks_3d). Infinite elements (NedelecMagnetics3D.set_infinite_elements):
the layer's curl and gauge terms on the mapped exterior; with an external field A is the total potential in the
modelled region and the reduced one (total - A0, A0 about the layer centre) in the layer, coupled by the load
int_inner curl W . H0 + (K + M)_layer g (+ the natural window faces' n x H0 correction; _background_load). Robin face
terms (impedance boundaries, thin layers on outer faces: the tangential face mass times the admittance) and interior
thin sheets (the first host build doubles the Nedelec dofs on their faces, _split_sheets, and adds the exact two-port
times the face mass on the two side traces, NedelecMagnetics3D._surface_parts). displacement_current: sigma -> sigma
+ j omega eps0 eps_dc on the element axes with sigma_dc > 0 only (insulators stay quasi-static: eps_dc != 1 there
raises); a solid conductor keeps its DC terminal potential phi0 and takes the complex coupling and conductance.
superconductivity (london.py): the real, frequency-independent mass M(S), S = 1 / (mu0 lambda^2), of the elements with
london_depth beside the eddy masses; E, J and the conductor couplings read the admittivity sigma - j S / omega.
displacement_region 'everywhere': the wave equation curl(nu curl A) + j omega (sigma + j omega eps0 eps_dc) A = J_s in
every element of the closed window, E = -j omega A - sum_k V_k grad phi_k. No gauge term: the divergence of the
equation, div((sigma + j omega eps) E) = 0, fixes the gradient part of A (alpha - omega^2 eps would vanish at one
frequency, or change its sign between materials: spurious resonances). phi_k is phi0 on conductor
k and 0 on every node off it, a continuous function, so E_t is continuous and its trace on the n x A = 0 walls is a gap
one element wide around one terminal (_place_feed); g, c and G_c then reach into the elements beside the conductor,
where two conductors closer than two elements meet: mutual admittances g_j . M g_k (_mutual) join the border. V I* / 2 =
losses + 2 j omega (energy - electric_energy) holds exactly. omega^2 eps in double precision: _check_low_frequency. Litz
windings (homogenization.py): the strand tensor reluctivity per winding element (proximity loss in magnetic_loss /
q_magnetic) and the skin factor on the coil's R_dc (skin loss in the coil's complex resistance). Moving conductors
(add_moving_conductor, motion3d; prescribed velocity, Eulerian): J = sigma (E + v x B) there, the real term
-C + streamline of motion3d joins the operator as one more frequency-independent part (_OperatorParts.motion); the
operator is then not symmetric and its factor an LU. Winding capacitances (add_winding_capacitance,
winding_capacitance.py): a capacitor across a coil's terminals from an electrostatic solve on the same tetrahedra, or
the capacitance matrix of several coils' terminals (add_winding_capacitance_matrix); they change the terminal
quantities only (or join the external circuit as elements), never the field operator. Periodic / sector conditions
(NedelecMagnetics3D.add_periodic_condition, _tie_classes): the solve's unknowns are the tie classes' roots, x_free = P y
with a real P (degree 2: up to two entries per row): every operator part, lift, load, border and circuit column goes
through P^T .. P (_eliminate, _restrict), the solution through _prolong, so A always holds every dof; host.free stays
the full free set (sizes of the solve: host.matrix). Beside one: no external field, infinite elements, winding
capacitance or impedance matrix; solid conductors stay off the cuts. BEM exterior (set_bem_exterior;
edge_exterior3d.EdgeExterior3D holds the derivation): empty space beyond window faces as the last border rows of the
system, the scalar potential on them with a dense real block (complex symmetric, the same at every frequency); A is the
total potential, an external field is applied at infinity (loads, no held values)."""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, EPS0, FACES_3D, MU0
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.model_check import model_check_of
from ...core.solver_base import quasi_static_step
from ...fem.assembly import pattern_sum
from ...fem.assembly3d import (assemble_nedelec_3d, assemble_nedelec_parts_3d, element_blocks_csr, nedelec_blocks_3d,
                               nedelec_curl_tangent_blocks_3d, rule_values_3d)
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_gradient_matrix
from ...fem.mesh3d import sliver_warnings
from ...fem.nedelec_faces3d import face_local_dofs, tangential_mass_blocks
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import SparseDirectSolver
from .ac_nonlinear import (EFFECTIVE_CURVE, SMALL_SIGNAL, bias_text, bind_bias_source, check_settings,
                           effective_curves, effective_iteration, loss_factor, run_effective_loop)
from .circuit import COIL_RESULT_KEYS, RecycledFactor, add_to_cells, coil_result_values, tune_circuit
from .coils_general3d import coil_per_ampere, open_terminal
from .core_loss import CORE_LOSS_COMPONENTS, CoreLossRegion, CoreLossSet, peak_flux_density
from .displacement import (BREAKDOWN_LIMIT, BREAKDOWN_WARNING, CONDUCTORS_ONLY, DISPLACEMENT_REGIONS, EVERYWHERE,
                           absolute_permittivity, breakdown_error, permittivity_columns)
from .fields import AC_3D_FIELD_NAMES, AC_3D_PROBE_COMPONENTS
from .h_common import check_conducting
from .homogenization import (LAMINATION_NORMALS_3D, LaminationRegion, laminated_reluctivities_3d,
                             litz_axial_permeability, litz_conductivity, litz_proximity_permeability,
                             litz_strand_resistivity, litz_winding)
from .london import (BINDING_TIME, LONDON_ARRAY, kinetic_scalars, london_stiffnesses, refuse_stranded_superconductor,
                     refuse_superconductors)
from .lorentz3d import rule_positions
from .materials import (CONDUCTIVITY_3D_ARRAYS, MAGNETIC_AC_3D_SCHEMA, MAGNETIZATION_SCALE_ARRAY,
                        PERMEABILITY_3D_ARRAYS, PERMITTIVITY_3D_ARRAYS, SATURATION_ARRAY, check_magnetic_loss,
                        check_vacuum_winding)
from .motion3d import (HarmonicTotals, check_peclet, harmonic_scalars, motional_field, moving_conductor,
                       refuse_mirror_misfit, refuse_unrepeated_motion, refuse_variant_region, streamline_blocks,
                       touched_sides, velocity_blocks)
from .saturation import bh_curve
from .nedelec_common3d import (AXES, CONDUCTIVITY_NAMES, CONDUCTOR_CHUNK, FACE_KINDS, ORDERS, PERMEABILITY_NAMES,
                               POST_CHUNK, NedelecMagnetics3D, SurfaceTerm3D)
from .renderer import MAGNETIC_AC_3D_FIELD_INFOS
from .thin_layers import backed_admittance, layer_admittances, surface_admittance, surface_loss_and_energy
from .winding_capacitance import (CAPACITANCE_RESULT_KEYS, EQUIPOTENTIAL_RATIO, WindingCapacitance,
                                  WindingCapacitanceMatrix, WindingLayout, checked_matrix, inside_capacitance,
                                  medium_permittivity, outside_capacitance, outside_matrix, place_capacitor,
                                  place_network, terminal_values, winding_geometry)
from .windings import DrivenFields, WindingList, add_products, add_resistance, anti_hermitian_loss

DEFAULT_GAUGE = 1e-6       # alpha = gauge_regularization x nu0 / L^2 (L the window diagonal)
CONDUCTOR_DRIVES = ('voltage', 'current', 'circuit')
# Extra keys of conductor_results beside COIL_RESULT_KEYS (scalars <conductor>_loss)
CONDUCTOR_EXTRA_KEYS = ('loss',)
# displacement_region 'everywhere': the correction of one refinement step above this share of the solution means an
# operator too close to singular (a lossless resonance, the low-frequency breakdown) for a trustworthy solution
ILL_POSED_CHANGE = 1e-4
_CHARGE_RTOL = 1e-8   # net current of the applied-H sheet at a node over its parts: above, it ends there (a charge)
_CROSS_PAIRS = ((0, 1), (0, 2), (1, 2))   # the off-diagonal (xy, xz, yz) entries of a small-signal tensor


@dataclass(frozen=True, eq=False)
class _SurfaceHeat:
    """Loss bookkeeping of one Robin term's faces: sides (one FaceSet, or the two of an interior sheet with the owners
    face_elements[:, 0] / [:, 1]), own / mutual admittance [1/H] (mutual 0 one-sided) and per face the two elements
    taking half of its loss each (k, 2)."""
    sides: tuple
    own: complex
    mutual: complex
    heated: np.ndarray


@dataclass(frozen=True, eq=False)
class _TensorElements:
    """Window elements (k,) int64 ascending whose curl blocks take a full symmetric reluctivity tensor (small-signal
    bias, litz windings): real pairs (k, 6) [m/H] in (xx, yy, zz, xy, xz, yz) order times factors (k,) complex, plus j
    imaginary (k, 6) (None: 0)."""
    elements: np.ndarray
    real: np.ndarray
    factors: np.ndarray
    imaginary: np.ndarray | None


def _same_tensors(first, second) -> bool:
    """Equal _TensorElements (None for both counts)."""
    if first is None or second is None:
        return first is second
    return all(np.array_equal(a, b) for a, b in ((first.elements, second.elements), (first.real, second.real),
                                                (first.factors, second.factors))) and (
        (first.imaginary is None) == (second.imaginary is None)
        and (first.imaginary is None or np.array_equal(first.imaginary, second.imaginary)))


@dataclass(frozen=True, eq=False)
class _MotionBinding:
    """The checked moving conductors of a host build (_bind_motion), kept while its inputs hold: key (ids of the
    features it was checked against), sigma_eddy and the mu_dc (n, 3), initial (n,) the initial relative permeability
    of the streamline term and the Peclet number. Its identity marks the operator's motion part (_OperatorParts)."""
    key: tuple
    sigma_eddy: np.ndarray
    permeability: np.ndarray
    initial: np.ndarray

    def holds(self, key, sigma_eddy, permeability, initial) -> bool:
        return (self.key == key and np.array_equal(self.sigma_eddy, sigma_eddy)
                and np.array_equal(self.permeability, permeability) and np.array_equal(self.initial, initial))


@dataclass(eq=False)
class _OperatorParts:
    """The frequency-independent parts of the eliminated operator (_build_host) on one layout (the dof map, solved
    elements, free / fixed dofs and held values, infinite-element mapping, periodic ties): the free blocks (free rows
    / columns, reduced by the ties; all on one pattern: the dof map's kept pattern sliced alike) and lifts of the held
    values of S = K(nu) + alpha M_1 (kept while nu and the tensors are those of `nu` / `tensors`; nu_cross its
    off-diagonal reluctivities) and of the eddy masses (kept while sigma_eddy and the permittivity hold): masses =
    ((kind, block, lift), ...) with kind 'sigma' (M(sigma_eddy), x j omega; absent without a conducting element) and
    'eps' (M(eps0 eps_dc), x -omega^2; displacement_current) and 'london' (M(S), x 1; superconductors); motion: () or the
    one real nonsymmetric ('motion', block, lift) of the moving conductors (x 1; kept while motion_source is the build's
    _MotionBinding, None without a motion term). The operator at omega is their data sum (_combined) plus the surface
    terms."""
    dofs: object
    infinite: object
    periodic: object
    elements: np.ndarray
    free: np.ndarray
    fixed: np.ndarray
    fixed_values: np.ndarray
    nu: np.ndarray = None
    tensors: object = None
    stiffness: object = None
    stiffness_lift: np.ndarray = None
    nu_cross: object = None
    sigma_eddy: np.ndarray = None
    permittivity: object = None
    london: object = None
    masses: tuple = ()
    motion: tuple = ()
    motion_source: object = None

    def same_layout(self, dofs, infinite, periodic, elements, free, fixed, fixed_values) -> bool:
        return (self.dofs is dofs and self.infinite is infinite and self.periodic is periodic
                and np.array_equal(self.elements, elements)
                and np.array_equal(self.free, free) and np.array_equal(self.fixed, fixed)
                and np.array_equal(self.fixed_values, fixed_values))

    def same_stiffness(self, nu, tensors) -> bool:
        return self.stiffness is not None and np.array_equal(self.nu, nu) and _same_tensors(self.tensors, tensors)

    def same_masses(self, sigma_eddy, permittivity, london) -> bool:
        return (self.sigma_eddy is not None and np.array_equal(self.sigma_eddy, sigma_eddy)
                and all((kept is None) == (new is None) and (new is None or np.array_equal(kept, new))
                        for kept, new in ((self.permittivity, permittivity), (self.london, london))))


@dataclass(eq=False)
class ACCoil3D:
    """Stranded coil on tetrahedra: axis index, turns, complex current [A] (> 0 counter-clockwise seen from +axis),
    fill factor, host bool winding elements, the Nedelec-1 dofs of T per ampere (n_edges,), its load int T . curl W_i
    per ampere on the solve's Nedelec map (n_dofs,), the DC resistance [Ohm] of the drawn winding, drive 'current'
    (prescribed) or 'circuit' (an external circuit sets the current: circuit_current holds the last solved value) and
    mirror_factor (2 per model mirror plane its winding reaches: its image joins it in series); terminal: a
    'window_face' computed path's (side, faces where n x T is free; coils_general3d.open_terminal), else None.
    winding_model 'uniform' / 'litz' (homogenization.py; litz: fill_factor computed from the strands), strand_radius
    [m], directions (k, 3) the unit strand direction (curl T) per winding element in flatnonzero order (zero rows where
    curl T = 0), impedance_factor the litz skin factor sigma rho_litz(omega) on R_dc of the last host build (1
    uniform), loss_density (k,) R_dc's integrand per winding element (_bind_coil_resistance)."""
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
    winding_model: str = 'uniform'
    strand_radius: float = 0.0
    directions: np.ndarray | None = None
    impedance_factor: complex = 1.0
    loss_density: np.ndarray | None = None

    @property
    def solved_current(self) -> complex:
        return self.circuit_current if self.drive == 'circuit' else self.current

    @property
    def series_resistance(self) -> complex:
        """R_dc times the litz skin factor [Ohm] (complex for a litz winding, R_dc otherwise): the drawn winding."""
        return self.resistance * self.impedance_factor


@dataclass(eq=False)
class ACSolidConductor3D:
    """Solid conductor between two terminals (its faces on the window sides plus_face / minus_face; current enters at
    plus, V = phi plus - phi minus): E = -j omega A - V grad phi0 on its elements. drive 'voltage' / 'current': value
    is the complex terminal voltage [V] / current [A] of the UNFOLDED conductor (all its mirror images); 'circuit': an
    external circuit sets the unfolded current (circuit_current). current_factor / voltage_factor: 2 per even mirror
    plane it reaches (images in parallel) / per odd plane holding a terminal (images in series)
    (NedelecMagnetics3D._conductor_mirror_factors). Build data (NedelecMagnetics3D._bind_conductor): elements, phi0,
    g = G phi0, coupling c = M_sigma g, conductance G_c = g . c [S] of the drawn part (displacement_current: complex,
    M of sigma + j omega eps0 eps_dc on the same phi0; superconductivity: of sigma - j S / omega) and dc_conductance,
    the binding's real g . M_sigma g (inf: superconducting throughout; nan: in part). reached
    (displacement_region 'everywhere'): host bool (n_elements,) solved elements where grad phi_k != 0 (the conductor
    and those beside it), None otherwise. current / voltage:
    the DRAWN part's complex values of the last solve (terminal_current / terminal_voltage unfold them)."""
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
    conductance: complex = math.nan
    dc_conductance: float = math.nan
    reached: np.ndarray | None = None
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
        """DC resistance [Ohm] of the unfolded conductor: voltage_factor / (current_factor G_c), G_c the real DC
        conductance of the binding."""
        return self.voltage_factor / (self.current_factor * self.dc_conductance)


@dataclass(frozen=True, eq=False)
class _HostSystem3D:
    """Host arrays of one assembly: free / fixed dofs, fixed values, the eliminated complex matrix bordered by one
    row / column per current- or circuit-driven solid conductor (unknown q = V / (j omega): column j omega c[free],
    diagonal j omega G_c; complex symmetric without a motion term), its lifting of the fixed values (bordered size),
    the applied-H face load (n_dofs,), per-element complex reluctivities (n, 3; nu_cross: the (xy, xz, yz) entries
    (n, 3) of a small-signal or litz strand tensor, None without one), conductivities (n, 3; eddy: 0 in coil
    windings), the bordered conductors in row order and the absolute permittivity eps0 eps_dc (n, 3) on the eddy axes
    (sigma_eddy > 0; displacement_region 'everywhere': on every axis; None with displacement_current
    off). A BEM exterior appends its rows after the conductors':
    exterior_load their right-hand side (empty without one). london: the London stiffness 1 / (mu0 lambda^2) (n, 3) of
    the superconducting elements (0 elsewhere; None without any)."""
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
    permittivity: np.ndarray | None = None
    london: np.ndarray | None = None
    exterior_load: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))

    @property
    def n_field(self) -> int:
        """Field unknowns of the solve: the free dofs, or their periodic class roots."""
        return int(self.matrix.shape[0]) - len(self.bordered) - self.exterior_load.size

    def admittivity(self, omega) -> np.ndarray:
        """sigma_eddy + j omega eps0 eps_dc - j S / omega (n, 3) (sigma_eddy itself without the last two)."""
        return _admittivity(omega, self.conduction(omega), self.permittivity)

    def conduction(self, omega) -> np.ndarray:
        """The part of it that moves charge carriers: sigma_eddy - j S / omega."""
        return self.sigma_eddy if self.london is None else self.sigma_eddy - 1j / omega * self.london


def _admittivity(omega, conduction, permittivity):
    return conduction if permittivity is None else conduction + 1j * omega * permittivity


class MagneticACFEMPhysics3D(WindingList, NedelecMagnetics3D):
    """curl(nu curl A) + j omega sigma A = curl T (+ solid-conductor terminal drives) at one frequency on a
    fem.domain3d.TetrahedronDomain (window elements only; dofs no window element touches are held at 0): host complex
    factor of the eliminated bordered system (plus external-circuit rows through the Schur complement), GMRES on the
    old factor after an operator change; a frequency change recombines the kept frequency-independent parts
    (_OperatorParts: S = K + alpha M, M(sigma), M(eps), the motion term) and refactorises (or recycles)."""

    type_label = 'magnetic_fields_ac_3d'
    material_schema = dict(MAGNETIC_AC_3D_SCHEMA)
    value_dtype = np.complex128
    probe_components = AC_3D_PROBE_COMPONENTS

    def __init__(self, domain, frequency: float, discretization: str = 'quadratic',
                 gauge_regularization: float = DEFAULT_GAUGE, host_solver=None, nonlinearity: str = 'none',
                 bias_physics=None, nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 50,
                 nonlinear_relaxation: float = 0.5, displacement: bool = False,
                 displacement_region: str = CONDUCTORS_ONLY, superconductivity: bool = False):
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if displacement_region not in DISPLACEMENT_REGIONS:
            raise ValueError(f"displacement_region must be one of {', '.join(DISPLACEMENT_REGIONS)}, got "
                             f'{displacement_region!r}')
        self.superconductivity = bool(superconductivity)   # the London mass of the elements with london_depth
        self.kinetic_inductance = None   # (n, n) [H] of the last impedance_matrix, superconductivity only
        self.displacement = bool(displacement)   # sigma + j omega eps0 eps_dc where sigma_dc > 0 ...
        self.displaced_everywhere = self.displacement and displacement_region == EVERYWHERE   # ... or in every element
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
        self._mutual = None   # 'everywhere': (n, n) admittances [S] g_j . M g_k between conductors in reach, diagonal 0
        self._charge_inputs = None   # 'everywhere': what _check_applied_charges last passed on
        self._ill_posed_warned = False
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)   # A of the last solve (full numbering)
        self._host = None
        self._parts = None           # _OperatorParts: the frequency-independent operator parts of the last host build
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
        self._surface_matrices = {}  # surface term name -> CSR (full dof map) of the last host build
        self._surface_values = {}    # term name -> (loss [W], energy [J]) of the last solve (drawn part)
        self._surface_faces = []     # _SurfaceHeat of the terms of that build (surface_loss_density)
        self._surface_density = None   # per-element float32 [W/m^3] of their loss (surface_loss_density), lazy
        self._surface_density_solve = -1   # _n_harmonic_solves the density was computed for
        self.moving = []             # motion3d.MovingConductor3D regions (add_moving_conductor)
        self._moving_of = np.full(self.window.size, -1, dtype=np.int64)   # moving region per conducting element, -1
        self._motion = None          # _MotionBinding of the last host build, None without a moving conductor
        self.laminations = []        # homogenization.LaminationRegion (laminated_core features)
        self._laminated = np.zeros(mesh.n_elements, dtype=bool)   # of the last _reluctivities
        self._layer_curl = None      # infinite-element layer: its mapped curl matrix (CSR) of the last host build
        self._gap_matrix = None      # thin gaps: their face stiffness (real CSR, full map) of the last host build
        self._infinite_lift = None   # its applied-field lift g (n_dofs,) complex of that build, None without a field
        self.winding_capacitances = []   # winding_capacitance.WindingCapacitance (add_winding_capacitance)
        self.winding_capacitance_matrices = []   # winding_capacitance.WindingCapacitanceMatrix
        self._capacitance_inputs = None  # (bool conducting elements, their largest sigma_dc, eps_dc) of them
        self._capacitance_stale = True
        self._equipotential_warned = False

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
        self._update_winding_capacitances()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & (PERMEABILITY_3D_ARRAYS | CONDUCTIVITY_3D_ARRAYS
                    | {'mu_dc_loss', SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}) or (
                        self.displacement and not names.isdisjoint(PERMITTIVITY_3D_ARRAYS)) or (
                            self.superconductivity and LONDON_ARRAY in names):
            self._host_dirty = True
            if self.circuit is not None:
                self.circuit.forget_tuning()
        if names & (PERMEABILITY_3D_ARRAYS | {SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}):
            self._nonlinear_stale = True
        if self.winding_capacitances and names & (frozenset(PERMITTIVITY_3D_ARRAYS) | CONDUCTIVITY_3D_ARRAYS):
            self._capacitance_stale = True
            self._source_dirty = True   # no new operator, but the terminal quantities / the circuit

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
        if self.circuit is not None:
            self.circuit.forget_tuning()
        return [('info', bias_text(f"'{self.bias_physics}'", elements.size, flux))]

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the operator is recombined from the kept frequency-independent
        parts (_operator_parts; S reassembled only where nu follows omega: laminated cores, litz windings; the
        conductor potentials are kept); RecycledFactor solves by GMRES on the old factor or refactorises."""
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
        self._update_winding_capacitances()   # before the solve: a circuit holds them
        self._refresh_nonlinear()
        if self._effective is not None:
            self._solve_effective()
        else:
            tune_circuit(self, self._present_host)
            self._present_host()
            self._solve()
        self._publish()
        self._source_dirty = False
        if self.winding_capacitances:
            self._warn_capacitance_limits()

    def _present_host(self):
        """The host system of the present materials and frequency (built when anything changed)."""
        if self._host_dirty:
            self._build_host()
        return self._host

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
        scale = (self._host_material(MAGNETIZATION_SCALE_ARRAY)
                 if self._bh_curves and MAGNETIZATION_SCALE_ARRAY in self.domain.materials.property_names() else None)
        curves = effective_curves(self.window, self._permeabilities(), polarization,
                                  [mask for mask, _ in self._bh_curves], [curve for _, curve in self._bh_curves],
                                  self._label(), 'element', scale)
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
        """energy [J] (time average (1/4) Re int B* . nu B, with the open space of a BEM exterior: beside an external
        field only what the model scatters there), eddy_loss [W] (int sigma |E|^2 / 2 over the conducting,
        non-winding elements, solid conductors included), magnetic_loss [W] ((omega / 2) Im int B* . nu B),
        displacement_current: electric_energy [J] ((1/4) int eps0 eps_dc |E|^2 over the conducting axes, or the whole
        window with displacement_region 'everywhere'), superconductivity: london.KINETIC_SCALARS (the kinetic energy
        not in energy), each x window_mirror_factor (its images on the model mirror planes); with moving conductors
        mechanical_power [W] (the field's work rate on all of them, x window_mirror_factor; < 0 for a drag: Re(V I*) / 2
        of the drives = eddy_loss + magnetic_loss + mechanical_power without surface terms) and per region
        motion3d.harmonic_scalars; per coil and solid conductor COIL_RESULT_KEYS (unfolded), per conductor <name>_loss;
        per winding_capacitance CAPACITANCE_RESULT_KEYS and per winding_capacitance_matrix its matrix_value_names; per
        core_loss region and per impedance_boundary / thin_layer <name>_loss (the surface energies and the thin gaps'
        (1/4) Re a^H K a join energy); with coils winding_loss [W] (their Re R |I|^2 / 2, x window_mirror_factor; a litz
        winding's proximity loss is in magnetic_loss); per TUNED_AT
        capacitor of the circuit its value and inductance; {} before a solve."""
        if self._n_harmonic_solves == 0:
            return {}
        factor = self.window_mirror_factor
        values = {key: factor * self._totals[key] for key in ('energy', 'eddy_loss', 'magnetic_loss')}
        if self.displacement:
            values['electric_energy'] = factor * self._totals['electric_energy']
        values['energy'] += factor * sum(energy for _, energy in self._surface_values.values())
        if self.superconductivity:
            values.update(kinetic_scalars(factor * self._totals['kinetic_energy'], values['energy']))
        values.update({f'{name}_loss': factor * loss for name, (loss, _) in self._surface_values.items()})
        if self.moving:
            values['mechanical_power'] = factor * sum(region.power for region in self.moving)
            values.update(harmonic_scalars(self.moving, self.mirror_faces, self.domain.mesh.window))
        for coil in self.coils:
            result = self.coil_results(coil)
            values.update({f'{coil.name}_{key}': result[key] for key in COIL_RESULT_KEYS})
        for conductor in self.conductors:
            result = self.conductor_results(conductor)
            values.update({f'{conductor.name}_{key}': result[key] for key in (*COIL_RESULT_KEYS,
                                                                              *CONDUCTOR_EXTRA_KEYS)})
        for item in self.winding_capacitances:
            result = self.winding_capacitance_results(item)
            values.update({f'{item.name}_{key}': result[key] for key in CAPACITANCE_RESULT_KEYS})
        for item in self.winding_capacitance_matrices:
            values.update({f'{item.name}_{key}': value for key, value in item.values().items()})
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})
        if self.coils:
            values['winding_loss'] = factor * sum(0.5 * abs(coil.solved_current) ** 2 * coil.series_resistance.real
                                                  for coil in self.coils)
        if self.circuit is not None:
            values.update(self.circuit.tuned_scalars())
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
        exterior = '' if self._exterior is None else f' + {self._exterior.n_rows:,} exterior rows (dense)'
        copies = '' if self._sheet_split is None else f' ({self._sheet_split.n_copies:,} doubled sheet dofs)'
        return (f'{solver.back_end} Nedelec degree {self.order} tetrahedra at {self.frequency:.4g} Hz, '
                f'{self._host.free.size:,} unknowns{copies} + {len(self._host.bordered)} conductor rows + {rows} '
                f"circuit rows{exterior}{'' if self._factor.symmetric else ', unsymmetric (moving conductors)'}, "
                f'{self._n_harmonic_solves} solves, {solver.n_factorizations} factorisations, '
                f'{solver.n_recycled_solves} recycled ({solver.total_recycled_iterations} GMRES iterations)')

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_boundary(self, faces, kind, field=(0.0, 0.0, 0.0)) -> None:
        """Condition on outer window faces (mesh face indices; a later call wins shared faces): 'insulation' (n x A =
        0, or n x A0 of the applied field), 'perfect_magnetic_conductor' (n x H = 0, natural) or 'magnetic_field' (n x H
        = n x field, field the complex H amplitude [A/m] (3,))."""
        positions = self._face_positions(faces, kind)
        self._refuse_periodic_positions(positions)
        self._refuse_exterior_positions(positions, kind)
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

    def set_bem_exterior(self, faces, max_boundary_dofs=None) -> None:
        """NedelecMagnetics3D.set_bem_exterior; not beside a winding capacitance either."""
        super().set_bem_exterior(faces, max_boundary_dofs)
        self._motion = None   # _check_motion reads the exterior

    def refuse_exterior_bodies(self) -> None:
        """ValueError when anything but air lies on a BEM exterior face: the force DENSITY of the Maxwell force
        couplings takes an element's own stress there, not the outside one."""
        if self._exterior is None:
            return
        if self._host is None or self._host_dirty:
            self._refresh_nonlinear()
            self._build_host()
        host, owners = self._host, np.unique(self._exterior.owners)
        matter = (np.abs(MU0 * host.nu[owners] - 1.0) > 1e-12).any(axis=1)
        if host.nu_cross is not None:
            matter |= (host.nu_cross[owners] != 0.0).any(axis=1)
        if matter.any():
            raise ValueError(f'{self._label()}: a magnetic body lies on a BEM exterior face, where the Maxwell force '
                             'coupling cannot read the stress outside it: keep one element layer of air there')

    def add_coil(self, name: str, mask, axis: str, turns: int, current: float = 1.0, phase: float = 0.0,
                 fill_factor: float = 1.0, drive: str = 'current', path=None, winding: str = 'uniform',
                 strands: int = 1, strand_diameter: float = 0.0) -> ACCoil3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding elements (closed around a hole in every
        section normal to the axis, coils3d): J = turns I curl(T per ampere), no eddy current in the winding; I =
        current e^(j phase deg) (drive 'current') or set by an external circuit (drive 'circuit'). A winding reaching
        model mirror planes joins its images in series (mirror_factor; set_mirror_faces first). winding 'litz':
        turns x strands round strands of strand_diameter [m] (fill_factor left at 1; the fill from the mean winding
        cross-section turns V / int |curl T| dV), homogenized at build (_litz_tensors)."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if axis not in AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        if drive not in ('current', 'circuit'):
            raise ValueError(f"coil '{name}': drive must be 'current' or 'circuit', got {drive!r}")
        self._refuse_duplicate(name)
        winding_model = str(winding)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        per_ampere, _length = coil_per_ampere(self.domain.mesh, elements, axis, int(turns), f"coil '{name}'",
                                              self.domain.locate, path)   # path: coils_general3d.CoilPath or None
        directions, area = (self._strand_directions(name, elements, per_ampere, int(turns))
                            if winding_model == 'litz' else (None, math.nan))
        fill, radius = litz_winding(name, 'stranded', winding_model, int(turns), strands, strand_diameter,
                                    fill_factor, area, model_check_of(self.domain))
        value = complex(float(current) * np.exp(1j * math.radians(float(phase))))
        coil = ACCoil3D(name, AXES.index(axis), int(turns), value, fill, elements, per_ampere,
                        self._curl_load(per_ampere), math.nan, drive,
                        mirror_factor=self._coil_mirror_factor(name, self._coil_touched_faces(elements, per_ampere),
                                                               closed_winding=True),
                        terminal=open_terminal(self.domain.mesh, per_ampere, path), winding_model=winding_model,
                        strand_radius=radius, directions=directions)
        self.coils.append(coil)
        self._host_dirty = True   # the winding loses its eddy currents
        self._source_dirty = True
        return coil

    def add_winding_capacitance(self, name: str, coil_name: str, layout: WindingLayout) -> WindingCapacitance:
        """Winding capacitance across the terminals of the coil of that name (winding_capacitance.py), one per coil; the
        coil may be added later (finalize resolves it and solves the electrostatics)."""
        layout.check(f"winding capacitance '{name}'")
        if any(item.coil_name == coil_name for item in self.winding_capacitances):
            raise ValueError(f"winding capacitance '{name}': coil '{coil_name}' already has one")
        item = WindingCapacitance(name, coil_name, layout)
        self.winding_capacitances.append(item)
        self._forget_capacitances()
        return item

    def add_winding_capacitance_matrix(self, name: str, coil_names=(), surroundings: str = 'floating',
                                       in_circuit: bool = True) -> WindingCapacitanceMatrix:
        """Capacitance matrix between the terminals of the coils of those names (() = every coil with a winding
        capacitance, which each needs: its layout), the other conductors floating or grounded. in_circuit: when an
        external circuit drives them (all of them, else an error), the network of the matrix joins it in place of
        their capacitors C_<coil>; one matrix per physics may. The features may be added in any order."""
        item = WindingCapacitanceMatrix(name, tuple(coil_names), surroundings, bool(in_circuit))
        item.check(f"winding capacitance matrix '{name}'")
        self.winding_capacitance_matrices.append(item)
        self._forget_capacitances()
        return item

    def _forget_capacitances(self) -> None:
        """The next step solves every winding capacitance and matrix again."""
        self._capacitance_inputs = None
        self._capacitance_stale = True
        self._source_dirty = True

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

    def add_moving_conductor(self, name, mask, motion='translation', velocity=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0),
                             centre=(0.0, 0.0, 0.0), speed=0.0, max_peclet=1.0, check_invariance=True,
                             stabilization='none'):
        """Prescribed rigid motion of the conductor on the masked window elements (motion3d, Eulerian: J = sigma (E +
        v x B) there, the steady state of a body moving at constant speed through the time-harmonic field):
        'translation' at velocity (3,) [m/s] or 'rotation' about the unit axis through centre [m] at speed [rpm]
        (right-handed about +axis). stabilization 'streamline': the artificial streamline reluctivity
        (motion3d.streamline_blocks; max_peclet then warns instead of refusing). Refused at the build (_bind_motion): a
        coil winding, laminated core, solid conductor, core_loss region or another moving region in it, elements out of
        the solve or in the infinite-element layer, a thin layer or impedance boundary touching it, a thin gap inside
        it, no element with sigma_dc, an element Peclet number above max_peclet without stabilization, a mirror plane
        or periodic cut its motion does not fit, a region visibly not invariant under its motion (unless
        check_invariance False). The operator turns nonsymmetric (complex LU) unless the region stands still (speed 0 /
        v = 0: no motion term, its loss, force and torque still reported)."""
        self._refuse_duplicate(name)
        label = self._label()
        region = moving_conductor(name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, motion,
                                  velocity, axis, centre, speed, max_peclet, label, check_invariance, stabilization)
        if not region.mask.any():
            raise ValueError(f"{label}: moving conductor '{name}' selects no window element")
        self.moving.append(region)
        self._host_dirty = True
        return region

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
        return self._impedance_term(name, conductor_mask, faces, sigma, mu_r)

    def gap_results(self, gap) -> dict:
        """energy [J] (time average (1/4) Re a^H K a of the gap term, unfolded: x window_mirror_factor; part of the
        energy scalar) and mean_B_n [T] (area mean of the peak |B_n| over the gap faces) of a thin gap in the last
        solve."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: thin gap '{gap.name}' needs a solve first")
        local = self._gap_local[next(index for index, item in enumerate(self.gaps) if item is gap)]
        return {'energy': self.window_mirror_factor * 0.25 * gap.quadratic(local, self.values),
                'mean_B_n': gap.mean_normal_flux(self.dofs, self.values)}

    def layer_results(self, term: SurfaceTerm3D) -> dict:
        """loss [W] and energy [J] (time averages, unfolded: x window_mirror_factor) of an impedance boundary or thin
        layer in the last solve."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: '{term.name}' needs a solve first")
        loss, energy = self._surface_values[term.name]
        factor = self.window_mirror_factor
        return {'loss': factor * loss, 'energy': factor * energy}

    def add_winding_loss(self, out) -> None:
        """Add the coils' resistive loss density Re R |I|^2 / 2 [W/m^3] (time average, spread over the winding elements
        as J^2 / sigma_dc) to out ((n_elements,) on the backend)."""
        for coil in self.coils:
            scale = 0.5 * abs(coil.solved_current) ** 2 * complex(coil.impedance_factor).real
            add_to_cells(out, np.flatnonzero(coil.winding), scale * coil.loss_density)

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

    def _add_surface_term(self, term):
        term = super()._add_surface_term(term)
        self._source_dirty = True
        return term

    def _surface_layout(self):
        """(solved elements, {name: CSR}, [_SurfaceHeat]) of the surface terms (NedelecMagnetics3D._surface_parts:
        geometry, refusals, the one-time dof split): per face set its real tangential face mass times the admittance
        at this frequency (outer / conductor faces: surface_admittance or backed_admittance; an interior sheet: the
        two-port [[Y11, -Y12], [-Y12, Y11]] of layer_admittances on its two side traces)."""
        solved, parts = self._surface_parts()
        n_dofs = self.dofs.n_dofs
        matrices, heat_faces = {}, []
        for term_parts in parts:
            term = term_parts[0].term
            matrices_of_term = []
            for part in term_parts:
                if part.interior:
                    own, mutual = layer_admittances(self.omega, term.sigma, term.mu_r, term.thickness)
                    mass = part.mass
                    blocks = np.block([[own * mass, -mutual * mass], [-mutual * mass, own * mass]])
                    local = np.concatenate(part.local, axis=1)
                else:
                    own = (surface_admittance(self.omega, term.sigma, term.mu_r) if term.kind == 'impedance' else
                           backed_admittance(self.omega, term.sigma, term.mu_r, term.thickness, term.backing))
                    mutual = 0j
                    blocks, local = complex(own) * part.mass, part.local[0]
                matrices_of_term.append(element_blocks_csr(n_dofs, local, (blocks,))[0])
                heat_faces.append(_SurfaceHeat(part.sides, complex(own), complex(mutual), part.heated))
            matrices[term.name] = (matrices_of_term[0] if len(matrices_of_term) == 1
                                   else pattern_sum(matrices_of_term))
        return np.flatnonzero(solved), matrices, heat_faces

    def _dofs_split(self) -> None:
        """NedelecMagnetics3D._split_sheets hook: A (complex) at rest on the split map, the conductor binding
        re-derived."""
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        self._binding = None
        self._parts = None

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
        """Complex current and terminal voltage V = m (R I + j omega flux linkage) (R = series_resistance: R_dc, a
        litz winding's times its skin factor; flux linkage = int T / I . B dV over the hole and winding, all sources
        included; m the mirror_factor: the unfolded coil), Z = V / I ->
        resistance, inductance, power (COIL_RESULT_KEYS), flux_linkage_re / _im [Wb] (unfolded) and mirror_factor."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: coil '{coil.name}' needs a solve first")
        current = coil.solved_current
        linkage = coil.mirror_factor * complex(coil.load @ self.values)
        voltage = coil.mirror_factor * coil.series_resistance * current + 1j * self.omega * linkage
        return {**coil_result_values(current, voltage, self.omega, 'stranded', coil.drive),
                'flux_linkage_re': linkage.real, 'flux_linkage_im': linkage.imag,
                'mirror_factor': coil.mirror_factor}

    def winding_capacitance_results(self, item: WindingCapacitance) -> dict:
        """CAPACITANCE_RESULT_KEYS of a winding capacitance at the last solve (terminal_values on the coil's
        coil_results: its current is the winding's), plus inside_capacitance / outside_capacitance [F]."""
        coil = self.coil_results(item.coil)
        values = terminal_values(item.capacitance, complex(coil['current_re'], coil['current_im']),
                                 complex(coil['voltage_re'], coil['voltage_im']), coil['inductance'], self.omega)
        return {**values, 'inside_capacitance': item.inside, 'outside_capacitance': item.outside}

    def winding_capacitance_matrix_results(self, item: WindingCapacitanceMatrix) -> dict:
        """terminals (row / column names), capacitance_matrix [F] (host float64), asymmetry, in_circuit (its network
        is part of the external circuit) and the matrix_value_names scalars [F] of a capacitance matrix."""
        if item.matrix is None:
            raise RuntimeError(f"{self._label()}: winding capacitance matrix '{item.name}' needs the build first")
        return {'terminals': item.terminals, 'capacitance_matrix': item.matrix, 'asymmetry': item.asymmetry,
                'in_circuit': item.networked, **item.values()}

    def _bind_capacitance_matrices(self) -> frozenset:
        """Resolve the windings of the capacitance matrices; the names of the coils whose capacitances the external
        circuit takes from one of them (no C_<coil> of their own)."""
        known = {item.coil_name: item for item in self.winding_capacitances}
        drives = {coil.name: coil.drive for coil in self.coils}
        placed = None
        for item in self.winding_capacitance_matrices:
            label = f"{self._label()}: winding capacitance matrix '{item.name}'"
            names = item.coil_names or tuple(known)
            missing = [name for name in names if name not in known]
            if missing or not names:
                raise ValueError(f"{label}: {', '.join(missing) or 'no coil'} without a winding_capacitance feature, "
                                 'which describes the layers and the wire of a coil (add one per coil)')
            item.windings = tuple(known[name] for name in names)
            on_circuit = [name for name in names if drives.get(name) == 'circuit']
            item.networked = item.in_circuit and bool(on_circuit)
            if not item.networked:
                continue
            if len(on_circuit) < len(names):
                raise ValueError(f"{label}: an external circuit drives {', '.join(on_circuit)} but not "
                                 f"{', '.join(name for name in names if name not in on_circuit)}, whose terminals are "
                                 'then no nodes of it: drive every coil of the matrix by the circuit, or set '
                                 'in_circuit off (the matrix is only reported, each circuit-driven coil keeps the '
                                 'capacitor of its winding_capacitance)')
            if placed is not None:
                raise ValueError(f"{label}: the external circuit already holds the network of '{placed.name}': set "
                                 'in_circuit off in all but one')
            placed = item
        return frozenset() if placed is None else frozenset(winding.coil_name for winding in placed.windings)

    def _update_winding_capacitances(self) -> None:
        """Solve the winding capacitances' and matrices' electrostatics (winding_capacitance.py) when the conducting
        elements or eps_dc changed (never for a new frequency), and put them into the external circuit of a
        circuit-driven coil."""
        if not (self.winding_capacitances or self.winding_capacitance_matrices) or not self._capacitance_stale:
            return
        self._capacitance_stale = False
        if self._exterior is not None:
            raise NotImplementedError(f'{self._label()}: a winding capacitance is not available beside a BEM exterior '
                                      '(its electric field would end on the window faces): close the window, or give '
                                      'the capacitance to the external circuit')
        if self.periodic_faces:
            raise NotImplementedError(f'{self._label()}: a winding capacitance is not available beside a periodic / '
                                      'sector condition (the voltages of the repeated windings are not known)')
        sigma = self._conductivities().max(axis=1)
        conducting = sigma > 0.0
        if self.superconductivity and (london := self._london_stiffness()) is not None:
            conducting |= london > 0.0
        for coil in self.coils:
            conducting |= coil.winding
        for term in self._surface_terms:
            if term.excluded is None:
                raise NotImplementedError(f"{self._label()}: a winding capacitance is not available beside "
                                          f"'{term.name}' (a thin layer, or an impedance boundary on outer faces: a "
                                          'conductor without mesh elements); draw that conductor as an object')
            conducting |= term.excluded
        permittivity = permittivity_columns(
            self.domain.materials, PERMITTIVITY_3D_ARRAYS,
            lambda name: np.where(self.window, self._host_material(name), 1.0), self._label())
        kept = self._capacitance_inputs
        if (kept is not None and np.array_equal(kept[0], conducting) and (kept[2] is None) == (permittivity is None)
                and (permittivity is None or np.array_equal(kept[2], permittivity))):
            self._capacitance_inputs = (conducting, sigma, permittivity)
            return
        self._capacitance_inputs = (conducting, sigma, permittivity)
        mesh = self.domain.mesh
        region = self.window if self._infinite is None else self.window & self._infinite.inner
        networked = self._bind_capacitance_matrices()
        for item in self.winding_capacitances:
            label = f"{self._label()}: winding capacitance '{item.name}'"
            coil = next((coil for coil in self.coils if coil.name == item.coil_name), None)
            if coil is None:
                raise ValueError(f"{label}: no coil named '{item.coil_name}' "
                                 f"(coils: {', '.join(coil.name for coil in self.coils) or 'none'})")
            if item.geometry is None:
                item.coil = coil
                item.geometry = winding_geometry(mesh, coil.winding, coil.axis_index, coil.turns, self.mirror_faces,
                                                 label)
            item.inside = inside_capacitance(item.layout, item.geometry,
                                             medium_permittivity(permittivity, coil.winding, label), label,
                                             model_check_of(self.domain))
            item.outside = outside_capacitance(mesh, self.order, region, coil.winding, conducting & ~coil.winding,
                                               permittivity, item.layout, item.geometry, self.host_solver, label)
            if not (math.isfinite(item.capacitance) and item.capacitance > 0.0):
                raise ValueError(f'{label}: the electrostatic energy gives no positive capacitance (inside the winding '
                                 f'{item.inside:.6g} F, outside {item.outside:.6g} F)')
            if coil.drive == 'circuit' and coil.name not in networked:
                place_capacitor(self.circuit, item)
        for item in self.winding_capacitance_matrices:
            label = f"{self._label()}: winding capacitance matrix '{item.name}'"
            others = conducting.copy()
            for winding in item.windings:
                others &= ~winding.coil.winding
            outside = outside_matrix(mesh, self.order, region, item.windings, others, permittivity, item.grounded,
                                     self.host_solver, label)
            item.matrix, item.asymmetry = checked_matrix(outside, item.windings, item.grounded, label)
            if item.networked:
                place_network(self.circuit, item)

    def _warn_capacitance_limits(self) -> None:
        """Runtime warnings, once each: a solve above a coil's self-resonance (the voltage no longer falls uniformly
        along the winding), and a conductor whose conduction current hardly beats its displacement current (treated as
        an equipotential)."""
        for item in self.winding_capacitances:
            resonance = self.winding_capacitance_results(item)['self_resonance']
            if not item.warned and self.frequency > resonance:
                item.warned = True
                self.runtime_warnings.append(
                    f"{self._label()}: winding capacitance '{item.name}': {self.frequency:.4g} Hz is above the "
                    f"self-resonance of coil '{item.coil_name}' ({resonance:.4g} Hz), where the voltage no longer "
                    'falls uniformly along the winding: the terminal impedance is a rough estimate there')
        conducting, sigma, _ = self._capacitance_inputs
        if self._equipotential_warned:
            return
        weakest = sigma[conducting & (sigma > 0.0)]
        if weakest.size and weakest.min() < EQUIPOTENTIAL_RATIO * self.omega * EPS0:
            self._equipotential_warned = True
            self.runtime_warnings.append(
                f'{self._label()}: winding capacitance: sigma_dc = {weakest.min():.4g} S/m is treated as a perfect '
                f'equipotential, but at {self.frequency:.4g} Hz it conducts hardly better than an insulator: leave '
                'sigma_dc unset there and give its eps_dc instead')

    def winding_devices(self) -> list:
        """[(name, bool mask of the device's elements, images of the drawn part)]: the coils, then the current- /
        circuit-driven solid conductors, in the order of the matrices."""
        return ([(coil.name, coil.winding, coil.mirror_factor) for coil in self.coils]
                + [(conductor.name, conductor.mask, conductor.current_factor * conductor.voltage_factor)
                   for conductor in self._host.bordered])

    def unit_fields(self) -> DrivenFields:
        """DrivenFields of each coil and solid conductor alone at 1 A (unfolded), held dofs, faces, the external field
        and every other source off: one back-substitution each on the kept factor; drives: the drawn voltages of the
        solid conductors."""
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
        coils = len(self.coils)
        count = coils + len(host.bordered)
        if not count:
            raise ValueError(f'{self._label()}: the impedance matrix needs at least one coil or solid conductor')
        n_free = host.free.size
        potential = np.zeros((count, self.dofs.n_dofs), dtype=np.complex128)
        drives = np.zeros((count, count), dtype=np.complex128)
        for index in range(count):
            rhs = np.zeros(host.matrix.shape[0], dtype=np.complex128)
            if index < coils:
                rhs[:n_free] = self.coils[index].load[host.free]
            else:
                rhs[n_free + index - coils] = 1.0 / host.bordered[index - coils].current_factor
            solution = self._solve_system(rhs)
            potential[index, host.free] = solution[:n_free]
            drives[index, coils:] = 1j * self.omega * solution[n_free:n_free + len(host.bordered)]
        return DrivenFields(np.eye(count, dtype=np.complex128), potential, drives)

    def impedance_matrix(self, fields=None) -> tuple:
        """(device names, complex Z [n, n] in Ohm) of the coils, then the current- / circuit-driven solid conductors,
        by superposition on the kept factor: device j alone at unit current of the UNFOLDED device (fields:
        unit_fields(), solved here when None), Z_ij = V_i (unfolded terminal voltage: coils m (R delta_ij
        + j omega load . A), conductors voltage_factor j omega q). Voltage-driven
        conductors refused (drive them by current). Moving conductors take part (Re Z holds the power they take; Z need
        not be symmetric beside them). superconductivity: also sets kinetic_inductance, the part of Im Z / omega the
        carriers' kinetic energy holds (london.py)."""
        fields = self.unit_fields() if fields is None else fields
        host, coils = self._host, len(self.coils)
        voltages = fields.drives.copy()   # (pattern, device)
        for index, conductor in enumerate(host.bordered):
            voltages[:, coils + index] *= conductor.voltage_factor
        for index, coil in enumerate(self.coils):
            voltages[:, index] = coil.mirror_factor * (coil.series_resistance * fields.currents[:, index]
                                                       + 1j * self.omega * (fields.potential @ coil.load))
        devices = self.winding_devices()
        if self.superconductivity:
            images = np.array([[factor] for _, _, factor in devices])
            solutions = []
            if host.london is not None:
                solutions = [(potential, drives[coils:]) for potential, drives in zip(fields.potential, fields.drives)]
            self.kinetic_inductance = images * self._kinetic_matrix(solutions, len(devices))
        return tuple(name for name, _, _ in devices), voltages.T

    @property
    def n_loss_items(self) -> int:
        return self.window.size

    def loss_item_mask(self, mask) -> np.ndarray:
        """Host bool per element of a model mask (a material region)."""
        return np.asarray(to_host(mask), dtype=bool).reshape(-1)

    def loss_forms(self, fields, labels, count) -> tuple:
        """(ohmic, magnetic) Hermitian forms (count, m, m) [Ohm] of the drawn elements' loss, summed per label
        (n_elements,) (-1: left out), (1/2) I^H R I; a stranded coil with its whole resistance (at its first
        element's label: the matrices need no distribution)."""
        host, coils = self._host, len(self.coils)
        patterns = fields.currents.shape[0]
        ohmic = np.zeros((count, patterns, patterns), dtype=np.complex128)
        magnetic = np.zeros_like(ohmic)
        for index, coil in enumerate(self.coils):
            first = np.flatnonzero(coil.winding)[:1]
            add_resistance(ohmic, labels[first], np.array([np.real(coil.series_resistance)]), fields.currents[:, index])
        loss = np.zeros((labels.size, 3, 3))
        for axis in range(3):
            loss[:, axis, axis] = host.nu[:, axis].imag
        if host.nu_cross is not None:
            for column, (a, b) in enumerate(_CROSS_PAIRS):
                loss[:, a, b] = loss[:, b, a] = host.nu_cross[:, column].imag
        chosen = labels[self.elements] >= 0
        conducting = (host.sigma_eddy != 0.0).any(axis=1)
        magnetised = (loss != 0.0).any(axis=(1, 2))
        elements = self.elements[chosen & (conducting | magnetised)[self.elements]]
        degree = 2 * self.order
        size = max(POST_CHUNK // patterns, 1)
        for start in range(0, elements.size, size):
            chunk = elements[start:start + size]
            currents, flux = [], []
            for potential, drives in zip(fields.potential, fields.drives):
                values, curl, weights = rule_values_3d(self.dofs, potential, chunk, degree)
                currents.append(self._electric_field(values, chunk, degree, drives[coils:]))
                flux.append(curl)
            field, flux = np.stack(currents, axis=-1), np.stack(flux, axis=-1)   # (e, q, 3, m)
            shape = (chunk.size, -1, patterns)
            product = host.sigma_eddy[chunk][:, None, :, None] * weights[..., None, None] * field
            add_products(ohmic, labels[chunk], field.reshape(shape), product.reshape(shape))
            if magnetised[chunk].any():
                product = self.omega * np.einsum('ecd,eqdm,eq->eqcm', loss[chunk], flux, weights, optimize=True)
                add_products(magnetic, labels[chunk], flux.reshape(shape), product.reshape(shape))
        return ohmic, magnetic

    def surface_loss_forms(self, fields) -> dict:
        """{name: (m, m) loss form} of the thin layers and impedance boundaries (drawn; not in loss_forms)."""
        return {name: self.omega * anti_hermitian_loss(fields.potential.conj() @ (matrix @ fields.potential.T))
                for name, matrix in self._surface_matrices.items()}

    def _kinetic_matrix(self, solutions, count) -> np.ndarray:
        """(count, count) Re int S E_i . E_j* dV / omega^2 [H] over the drawn superconductors of the unit-current
        solutions [(A, conductor voltages)] ([]: zeros)."""
        result = np.zeros((count, count))
        if not solutions:
            return result
        london = self._host.london
        elements = self.elements[london[self.elements, 0] > 0.0]
        degree = 2 * self.order
        size = max(POST_CHUNK // count, 1)   # every device's field at once
        for start in range(0, elements.size, size):
            chunk = elements[start:start + size]
            fields = []
            for values, voltages in solutions:
                potential, _, weights = rule_values_3d(self.dofs, values, chunk, degree)
                field = self._electric_field(potential, chunk, degree, voltages)
                fields.append((np.sqrt(london[chunk, :1] * weights)[..., None] / self.omega * field).ravel())
            fields = np.array(fields)
            result += np.real(fields @ fields.conj().T)
        return result

    def conductor_results(self, conductor: ACSolidConductor3D) -> dict:
        """Complex terminal current I and voltage V of the unfolded conductor, Z = V / I -> resistance, inductance,
        power Re(V I*) / 2 (COIL_RESULT_KEYS), loss [W] = int sigma |E|^2 / 2 over the conductor (unfolded; power =
        loss + the magnetic loss its field drives, exactly; + the loss and mechanical power of moving conductors),
        dc_resistance [Ohm], current_factor and voltage_factor."""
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
        of the last solve, J = coil + eddy + solid-conductor conduction current density (sigma (E + v x B) in
        moving conductors; the supercurrent included; no displacement current); the element integral is exact on the
        post-processing rule (degree 2 x Nedelec degree), divided by the volume; 0 off the conductors and windings.
        Reads only what solution_state keeps (A, the conductor voltages, the circuit currents)."""
        if self._n_harmonic_solves == 0 or self._host is None:
            raise RuntimeError(f'{self._label()}: the Lorentz force needs a solve first')
        host = self._host
        force = np.zeros((self.window.size, 3))
        coil_density = self._coil_density()
        conduction = host.conduction(self.omega)
        carrying = self.elements[(conduction[self.elements] != 0.0).any(axis=1)
                                 | (coil_density[self.elements] != 0).any(axis=1)]
        degree = 2 * self.order
        voltages = [conductor.voltage for conductor in self.conductors]
        for start in range(0, carrying.size, POST_CHUNK):
            chunk = carrying[start:start + POST_CHUNK]
            potential, flux, weights = rule_values_3d(self.dofs, self.values, chunk, degree)
            field, _, _ = self._driving_field(self._electric_field(potential, chunk, degree, voltages), flux, chunk,
                                              degree)
            current = coil_density[chunk][:, None, :] + conduction[chunk][:, None, :] * field
            density = 0.5 * np.real(np.cross(current, np.conj(flux)))
            force[chunk] = np.einsum('mqc,mq->mc', density, weights) / weights.sum(axis=1)[:, None]
        return force[:, 0], force[:, 1], force[:, 2]

    def solution_state(self, materials=False) -> dict:
        """Host copies of what lagrange_field, the scalars and lorentz_force_density read: A, the element fields and
        totals, the solved circuit currents, the conductors' drawn voltages and currents, the moving regions' totals,
        the BEM exterior's potential;
        materials: the permeability and conductivity arrays."""
        state = {'values': self.values.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'totals': dict(self._totals),
                 'core_totals': [dict(region.totals) for region in self._core_losses.regions],
                 'circuit_currents': [coil.circuit_current for coil in self.coils],
                 'tuned': {} if self.circuit is None else self.circuit.tuned_values,
                 'conductors': [(conductor.voltage, conductor.current, conductor.circuit_current)
                                for conductor in self.conductors],
                 'moving': [(region.power, region.loss, region.force.copy(), region.moment.copy())
                            for region in self.moving]}
        if self._exterior is not None and self._exterior.potential is not None:
            state['exterior_potential'] = self._exterior.potential.copy()
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in (*PERMEABILITY_NAMES, *CONDUCTIVITY_NAMES)}

    def restore_solution(self, state) -> None:
        if len(state['conductors']) != len(self.conductors):
            raise ValueError(f"{self._label()}: the saved solid conductors differ from this physics' conductors")
        moving = state.get('moving', [])
        if len(moving) != len(self.moving):
            raise ValueError(f"{self._label()}: the saved moving conductors differ from this physics' ones")
        for region, (power, loss, force, moment) in zip(self.moving, moving):
            region.power, region.loss, region.force, region.moment = power, loss, force.copy(), moment.copy()
        self.values = state['values'].copy()
        if self._exterior is not None and 'exterior_potential' in state:
            self._exterior.potential = state['exterior_potential'].copy()
        self._surface_density_solve = -1   # surface_loss_density: recomputed from the restored A
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._totals = dict(state['totals'])
        for region, totals in zip(self._core_losses.regions, state['core_totals']):
            region.totals = dict(totals)
        for coil, current in zip(self.coils, state['circuit_currents']):
            coil.circuit_current = current
        if self.circuit is not None:
            self.circuit.set_tuned(state['tuned'])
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
        system (free dofs, then the conductor and exterior rows). Coil: column load[free], V = m (R I + j omega
        load . A) with the held dofs' part as offset (m its mirror_factor: images in series). Conductor: the border
        row's rhs gains I / current_factor (the drawn share of the unfolded current), V = voltage_factor j omega q."""
        n_free, size = host.n_field, host.matrix.shape[0]
        ports = []
        for coil in self.coils:
            if coil.drive == 'circuit':
                column = np.zeros(size, dtype=np.complex128)
                column[:n_free] = self._restrict(coil.load[host.free])
                factor = coil.mirror_factor
                scale = 1j * self.omega * factor
                held = complex(coil.load[host.fixed] @ host.fixed_values)
                ports.append((coil, column, scale, factor * coil.series_resistance, scale * held))
        for position, conductor in enumerate(host.bordered):
            if conductor.drive == 'circuit':
                column = np.zeros(size, dtype=np.complex128)
                column[n_free + position] = 1.0 / conductor.current_factor
                ports.append((conductor, column,
                              1j * self.omega * conductor.voltage_factor * conductor.current_factor, 0.0, 0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the eliminated bordered system for an rhs of its size on the current factor."""
        return self._solve_system(rhs)

    # --- internals ----------------------------------------------------------------
    def _refuse_duplicate(self, name) -> None:
        if any(item.name == name for item in (*self.coils, *self.conductors, *self.moving)):
            raise ValueError(f"{self._label()}: duplicate coil / conductor name '{name}'")

    def _reluctivities(self):
        """((n_elements, 3) complex diagonal nu = 1 / (mu0 (mu_dc - j mu_dc_loss)) per axis on the window (1 / mu0 off
        it), the full-tensor elements (_TensorElements, None without a small-signal bias or a litz coil)).
        effective_curve elements take exp(state) times their loss factor; a bound small-signal bias its real pairs
        times the loss factors 1 / (1 - j mu_dc_loss / mu_dc); a litz winding the strand tensor (_litz_tensors). The
        tensors go in by _volume_matrices, their diagonal here (for the post-processing)."""
        window = self.window
        mu = self._permeabilities()
        loss = np.zeros(mu.shape[0])
        if 'mu_dc_loss' in self.domain.materials.property_names():
            loss = self._host_material('mu_dc_loss')
            check_magnetic_loss(loss[window], self._label(), model_check_of(self.domain))
        loss = np.where(window, loss, 0.0)
        nu = 1.0 / (MU0 * (mu - 1j * loss[:, None]))
        special = [self._effective.items] if self._effective is not None else []
        special += [self._bias[2]] if self._bias is not None else []
        self._check_periodic_homogenization()
        if self.laminations:
            nu, self._laminated = laminated_reluctivities_3d(nu, self._conductivities(), self.omega,
                                                             self.laminations, self._label())
            if any(self._laminated[np.asarray(items)].any() for items in special):
                raise NotImplementedError(f'{self._label()}: a laminated core takes the linear sheet permeability; '
                                          'effective_curve / small_signal elements inside it are not supported')
        else:
            self._laminated = np.zeros(nu.shape[0], dtype=bool)
        litz = self._litz_tensors(nu, special)
        if self._effective is not None:
            items = self._effective.items
            nu[items] = (np.exp(self._effective_state) * loss_factor(mu[items, 0], loss[items]))[:, None]
        parts = [] if litz is None else [litz]
        if self._bias is not None:
            _, _, elements, pairs = self._bias
            factors = loss_factor(mu[elements, 0], loss[elements])
            nu[elements] = pairs[:, :3] * factors[:, None]
            parts.append(_TensorElements(elements, pairs, factors, None))
        if not parts:
            return nu, None
        if len(parts) == 1:
            return nu, parts[0]
        elements = np.concatenate([part.elements for part in parts])
        order = np.argsort(elements, kind='stable')
        imaginary = np.concatenate([np.zeros((part.elements.size, 6)) if part.imaginary is None else part.imaginary
                                    for part in parts])
        return nu, _TensorElements(elements[order], np.concatenate([part.real for part in parts])[order],
                                   np.concatenate([part.factors for part in parts])[order], imaginary[order])

    def _litz_tensors(self, nu, special):
        """_TensorElements of the litz windings (None without one), their diagonal written into nu (in place), each
        litz coil's impedance_factor set: per winding element nu_t (I - d d^T) + nu_a d d^T, d the strand direction
        (coil.directions; d = 0: isotropic nu_t), nu_t = 1 / (mu0 litz_proximity_permeability) across the strands (2D
        Maxwell Garnett), nu_a = 1 / (mu0 litz_axial_permeability) along them. The winding must be non-magnetic and
        lossless (check_vacuum_winding: computed as vacuum), of one sigma_dc (litz_conductivity: its mean), outside
        every laminated core, effective_curve / small_signal element and other litz winding."""
        coils = [coil for coil in self.coils if coil.winding_model == 'litz']
        if not coils:
            return None
        taken = self._laminated.copy()
        for items in special:
            taken[np.asarray(items)] = True
        sigma = self._conductivities()
        chunks = []
        for coil in coils:
            label = f"{self._label()}: litz coil '{coil.name}'"
            elements = np.flatnonzero(coil.winding)
            if taken[elements].any():
                raise NotImplementedError(f'{label}: the winding overlaps a laminated core, an effective_curve / '
                                          'small_signal element or another litz winding')
            check_vacuum_winding(1.0 / (MU0 * nu[elements]), label, model_check_of(self.domain))
            taken[elements] = True
            conductivity = litz_conductivity(sigma[elements], label, model_check_of(self.domain))
            arguments = (self.omega, conductivity, coil.strand_radius, coil.fill_factor)
            transverse = 1.0 / (MU0 * litz_proximity_permeability(*arguments))
            axial = 1.0 / (MU0 * litz_axial_permeability(*arguments))
            directions = coil.directions
            tensor = np.empty((elements.size, 6), dtype=np.complex128)
            tensor[:, :3] = transverse + (axial - transverse) * directions ** 2
            for column, (a, b) in enumerate(_CROSS_PAIRS):
                tensor[:, 3 + column] = (axial - transverse) * directions[:, a] * directions[:, b]
            nu[elements] = tensor[:, :3]
            coil.impedance_factor = conductivity * litz_strand_resistivity(*arguments)
            chunks.append((elements, tensor))
        elements = np.concatenate([item[0] for item in chunks])
        order = np.argsort(elements, kind='stable')
        tensor = np.concatenate([item[1] for item in chunks])[order]
        return _TensorElements(elements[order], np.ascontiguousarray(tensor.real), np.ones(elements.size),
                               np.ascontiguousarray(tensor.imag))

    def _volume_matrices(self, nu, tensors, alpha, eddy, motion=None) -> tuple:
        """Full-numbering CSRs over the solved window elements, streamed in one pass into the dof map's kept pattern
        (assemble_nedelec_parts_3d: every matrix on that pattern, the slot map kept across builds): S = K(nu) + alpha
        M_1 (nu None: not assembled; the infinite-element layer mapped, _mapped) and M(c) of each eddy coefficient c
        (n, 3) of `eddy` (sigma_eddy, eps0 eps_dc: zero in the layer), its blocks computed only on the elements where
        c is nonzero (zero blocks elsewhere keep the shared pattern). The full-tensor elements (a bound small-signal
        bias, litz windings: _TensorElements) replace their K blocks per chunk by nedelec_curl_tangent_blocks_3d of
        the real pairs times the factors, + j those of the imaginary pairs. motion (_MotionBinding or None): the motion
        term -C + streamline of the moving regions (motion3d) on the same pattern, after the M(c). Returns (S or None,
        [M(c) .. (, motion)], nu_cross (n, 3) complex or None)."""
        dofs = self.dofs
        n_local = dofs.n_local
        stiff = nu is not None
        gauge = np.full((self.window.size, 3), alpha) if stiff and alpha else None   # alpha 0: no gauge term
        nu_mapped, gauge_mapped = self._mapped(nu, gauge)   # infinite-element layer: SplitCoefficients
        supports = [np.any(coefficient != 0.0, axis=1) for coefficient in eddy]
        elements = None if tensors is None else tensors.elements   # sorted window elements
        n_points = tetrahedron_rule(2 * self.order).weights.size

        def point_blocks(pairs, start, stop):
            tensor = np.broadcast_to(pairs[start:stop, None, :], (stop - start, n_points, 6))
            return nedelec_curl_tangent_blocks_3d(dofs, tensor, elements[start:stop])

        def stiffness_blocks(chunk):
            _, curl_blocks, mass_blocks = nedelec_blocks_3d(dofs, nu_mapped, gauge_mapped, chunk)
            if tensors is not None and len(chunk):
                low, high = (int(value) for value in np.searchsorted(elements, (chunk[0], chunk[-1] + 1)))
                positions = np.searchsorted(chunk, elements[low:high])
                if high > low and not np.array_equal(chunk[np.minimum(positions, len(chunk) - 1)],
                                                     elements[low:high]):
                    raise ValueError(f'{self._label()}: a small-signal bias or litz winding element is not a solved '
                                     'window element')
                for start in range(low, high, POST_CHUNK):
                    stop = min(start + POST_CHUNK, high)
                    blocks = point_blocks(tensors.real, start, stop) * tensors.factors[start:stop, None, None]
                    if tensors.imaginary is not None and tensors.imaginary[start:stop].any():
                        blocks = blocks + 1j * point_blocks(tensors.imaginary, start, stop)
                    curl_blocks[positions[start - low:stop - low]] = blocks
            return curl_blocks if mass_blocks is None else curl_blocks + mass_blocks

        def blocks(chunk):
            out = [stiffness_blocks(chunk)] if stiff else []
            for coefficient, support in zip(eddy, supports):
                part = np.zeros((len(chunk), n_local, n_local))
                rows = np.flatnonzero(support[chunk])
                if rows.size:
                    part[rows] = nedelec_blocks_3d(dofs, None, coefficient, chunk[rows])[2]
                out.append(part)
            if motion is not None:
                part = np.zeros((len(chunk), n_local, n_local))
                owners = self._moving_of[chunk]
                for index in np.unique(owners[owners >= 0]):
                    region, rows = self.moving[index], np.flatnonzero(owners == index)
                    if region.still:
                        continue
                    part[rows] = -velocity_blocks(dofs, motion.sigma_eddy, chunk[rows], region, 2 * self.order)
                    if region.stabilization == 'streamline':
                        part[rows] += streamline_blocks(dofs, motion.sigma_eddy, motion.initial, chunk[rows], region,
                                                        2 * self.order)
                out.append(part)
            return tuple(out)

        matrices = list(assemble_nedelec_parts_3d(dofs, [(self.elements, blocks)]))
        stiffness = matrices.pop(0) if stiff else None
        if tensors is None or not stiff:
            return stiffness, matrices, None
        cross = np.zeros((self.window.size, 3), dtype=np.complex128)
        cross[elements] = tensors.real[:, 3:] * tensors.factors[:, None]
        if tensors.imaginary is not None:
            cross[elements] += 1j * tensors.imaginary[:, 3:]
        return stiffness, matrices, cross

    def _eliminate(self, matrix, free, fixed, fixed_values) -> tuple:
        """(canonical free block, reduced by the periodic ties; lift of the held values) of a full-numbering CSR (the
        slices keep explicit zeros: matrices on one pattern give blocks on one pattern)."""
        rows = matrix[free]
        block = rows[:, free].tocsr()
        lift = rows[:, fixed] @ fixed_values
        if self._reduction is not None:   # periodic ties: P^T K P on the class roots
            block, lift = self._reduction.reduce(block), self._reduction.restrict(lift)
        block.sum_duplicates()   # canonical (a no-op when already); never drops entries
        return block, lift

    def _operator_parts(self, nu, tensors, alpha, sigma_eddy, permittivity, london, motion, free, fixed,
                        fixed_values):
        """The _OperatorParts of this build: those of the last build where their layout and inputs hold (a frequency
        change keeps S unless nu follows omega: laminated cores, litz windings; the effective_curve loop keeps the
        eddy masses and the motion term), the stale ones assembled in one pass (_volume_matrices) and eliminated one
        matrix at a time. motion: the _MotionBinding of a build with a motion term, else None."""
        parts = self._parts
        if parts is None or not parts.same_layout(self.dofs, self._infinite, self._periodic, self.elements, free, fixed,
                                                  fixed_values):
            parts = _OperatorParts(self.dofs, self._infinite, self._periodic, self.elements.copy(), free.copy(),
                                   fixed.copy(), fixed_values.copy())
        self._parts = None   # stale until complete (an exception leaves nothing half-built)
        stiff = not parts.same_stiffness(nu, tensors)
        masses = not parts.same_masses(sigma_eddy, permittivity, london)
        moved = parts.motion_source is not motion
        eddy, kinds = [], []
        if masses:
            if (sigma_eddy[self.elements] != 0.0).any():
                eddy.append(sigma_eddy)
                kinds.append('sigma')
            if permittivity is not None:
                eddy.append(permittivity)
                kinds.append('eps')
            if london is not None:
                eddy.append(london)
                kinds.append('london')
        if stiff:
            parts.stiffness = None   # the old blocks go before the new ones are sliced
        if masses:
            parts.masses = ()
        if moved:
            parts.motion = ()
        reassembled = motion if moved else None
        if reassembled is not None:
            kinds.append('motion')
        if stiff or kinds:
            stiffness, matrices, nu_cross = self._volume_matrices(nu if stiff else None, tensors, alpha, eddy,
                                                                  reassembled)
            if stiff:
                parts.stiffness, parts.stiffness_lift = self._eliminate(stiffness, free, fixed, fixed_values)
                parts.nu, parts.tensors, parts.nu_cross = nu.copy(), tensors, nu_cross
                del stiffness
            kept = []
            while matrices:   # one full matrix released per elimination
                kept.append((kinds[len(kept)], *self._eliminate(matrices.pop(0), free, fixed, fixed_values)))
            if masses:
                parts.masses = tuple(entry for entry in kept if entry[0] != 'motion')
            if moved:
                parts.motion = tuple(entry for entry in kept if entry[0] == 'motion')
        parts.motion_source = motion
        if masses:
            parts.sigma_eddy = sigma_eddy.copy()
            parts.permittivity = None if permittivity is None else permittivity.copy()
            parts.london = london
        pattern = parts.stiffness
        for _, block, _ in (*parts.masses, *parts.motion):
            if not (np.array_equal(block.indptr, pattern.indptr) and np.array_equal(block.indices, pattern.indices)):
                raise RuntimeError(f'{self._label()}: an eddy mass or the motion term and the curl operator left '
                                   'different patterns (the frequency sum needs one)')
        self._parts = parts
        return parts

    def _combined(self, parts):
        """(eliminated operator S + j omega M(sigma_eddy) - omega^2 M(eps0 eps_dc) + M(London stiffness) + the motion
        term + the surface terms at this frequency + the thin gaps, its lift): a data sum on the parts' shared pattern
        (the index arrays of S shared, never modified in place), the surface terms and gaps (their own pattern) by
        pattern_sum."""
        import scipy.sparse   # lazy (module rule)
        pattern = parts.stiffness
        data = pattern.data.astype(np.complex128)
        lift = parts.stiffness_lift.astype(np.complex128)
        coefficients = self._mass_coefficients()
        for kind, block, block_lift in (*parts.masses, *parts.motion):
            coefficient = coefficients[kind]
            data += coefficient * block.data
            lift += coefficient * block_lift
        matrix = scipy.sparse.csr_matrix((data, pattern.indices, pattern.indptr), shape=pattern.shape)
        matrix.has_canonical_format = True
        surfaces = list(self._surface_matrices.values())
        if self._gap_matrix is not None:
            surfaces.append(self._gap_matrix)
        if surfaces:
            surface, surface_lift = self._eliminate(surfaces[0] if len(surfaces) == 1 else pattern_sum(surfaces),
                                                    parts.free, parts.fixed, parts.fixed_values)
            matrix = pattern_sum([matrix, surface])
            lift = lift + surface_lift
        return matrix, lift

    def _mass_coefficients(self) -> dict:
        """Factor of each _OperatorParts mass kind in the operator at this frequency."""
        return {'sigma': 1j * self.omega, 'eps': -self.omega * self.omega, 'london': 1.0, 'motion': 1.0}

    def _external_dofs(self):
        """Full-map dofs of A0 = B x (r - c) / 2 (NedelecMagnetics3D._applied_potential_dofs: exact in degree 1,
        prolongated for degree 2; c on every odd mirror plane)."""
        return self._applied_potential_dofs(self._external)

    def _constraints(self):
        """(fixed dofs, fixed values): the insulation faces' tangential dofs (0, or the applied field's A0; beside
        infinite elements the lift g: A0 about the layer centre on the inner region's dofs, 0 on the layer's), the
        layer's outer surface (0) and every dof no solved element touches (0). Beside a BEM exterior the field is
        applied at infinity: the insulating planes hold 0 (the field runs along them)."""
        fixed = self._held_dofs()
        if self._external is None or self._exterior is not None:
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

    def _bind_conductors(self, sigma_eddy, winding, superconducting=None) -> None:
        """Terminal potentials of every solid conductor (NedelecMagnetics3D._bind_conductor), kept while the coils,
        conductors, eddy conductivities and face kinds are those of the last binding (a frequency change keeps
        them). Beside superconductors (host bool elements) sigma_eddy holds S x BINDING_TIME there: any phi0 with the
        terminal values gives the same solution."""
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
            conductor.dc_conductance = conductor.conductance
            if superconducting is not None:
                share = superconducting[conductor.elements]
                if share.any():   # no resistance; a part of normal metal in it: not known from one number
                    conductor.dc_conductance = math.inf if share.all() else math.nan
            if self.displaced_everywhere:
                self._place_feed(conductor, gradient_matrix, lagrange)
        self._binding = (key, sigma_eddy.copy(), self._face_kind.copy())

    def _bind_motion(self, sigma_eddy, winding, laminated):
        """The _MotionBinding of the moving conductors when one of them moves (None: no motion term; a still region
        only reports its loss, force and torque), the factor's kind switched with it (symmetric: LDL^T, else LU). The
        checks of add_moving_conductor and the regions' elements / Peclet numbers are kept while the features they read,
        sigma_eddy and mu_dc hold (a frequency change and the effective_curve loop keep them)."""
        binding = None
        if self.moving:
            permeability = self._permeabilities()
            initial = permeability.max(axis=1)
            saturating = np.zeros(self.window.size, dtype=bool)   # scalar laws or a bias field fixed in space
            if self._effective is not None:
                items = self._effective.items
                initial[items] = np.exp(-self._effective.initial_log_reluctivity()) / MU0
                saturating[items] = True
            if self._bias is not None:   # the largest permeability of each differential tensor
                _, _, elements, pairs = self._bias
                tensors = pairs[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
                initial[elements] = 1.0 / (MU0 * np.linalg.eigvalsh(tensors)[:, 0])
                saturating[elements] = True
            key = tuple(id(item) for item in (*self.moving, *self.coils, *self.conductors, *self.laminations,
                                              *self._surface_terms, *self.gaps, *self._core_losses.regions,
                                              self._infinite))
            binding = self._motion
            if binding is None or not binding.holds(key, sigma_eddy, permeability, initial):
                self._motion = None   # stale until every check passed
                self._check_motion(sigma_eddy, winding, laminated, permeability, initial, saturating)
                binding = _MotionBinding(key, sigma_eddy.copy(), permeability.copy(), initial)
        self._motion = binding
        symmetric = all(region.still for region in self.moving)
        if self._factor.symmetric != symmetric:   # a kept factor of the other kind goes: the next solve factorises
            self._factor.drop()
            self._factor.symmetric = symmetric
        return None if symmetric else binding

    def _check_motion(self, sigma_eddy, winding, laminated, permeability, initial, saturating) -> None:
        """The refusals of add_moving_conductor (ValueError) and each region's elements (those with sigma_dc > 0 on some
        axis; the others stand still, a warning), sigma, touched sides and Peclet number; _moving_of. initial (n,): the
        initial relative permeability; saturating: elements whose mu_dc axes are not the law (no isotropy check)."""
        label, mesh = self._label(), self.domain.mesh
        model_check = model_check_of(self.domain)
        solved = np.zeros(self.window.size, dtype=bool)
        solved[self.elements] = True
        if self._infinite is not None:
            solved &= ~self._infinite.layer
        surfaces = np.zeros(self.window.size, dtype=bool)   # elements beside a thin layer / impedance boundary
        for term in self._surface_faces if self._surface_terms else ():
            surfaces[term.heated.ravel()] = True
            for side in term.sides:
                surfaces[side.elements] = True
        conductors = np.zeros(self.window.size, dtype=bool)
        for conductor in self.conductors:
            conductors |= conductor.mask
        lossy = np.zeros(self.window.size, dtype=bool)
        if 'mu_dc_loss' in self.domain.materials.property_names():
            lossy = self._host_material('mu_dc_loss') > 0.0
        claims = (('a coil winding (no eddy current flows in it)', winding),
                  ('a laminated core (its homogenized sheets carry no eddy current of their own)', laminated),
                  ('a solid conductor (its terminal potential would have to move with it)', conductors),
                  ('a core_loss region (its elements see the lab-frame B, not the waveform of the moving iron)',
                   self._core_losses.region_of >= 0),
                  ('elements out of the solve (an impedance-boundary conductor, the infinite-element layer or beyond '
                   'it)', ~solved),
                  ('elements beside a thin layer or impedance boundary (keep them off moving conductors)', surfaces))
        moving_of = np.full(self.window.size, -1, dtype=np.int64)
        for index, region in enumerate(self.moving):
            prefix = f"{label}: moving conductor '{region.name}'"
            for what, other in (*claims, ('another moving conductor', moving_of >= 0)):
                if (region.mask & other).any():
                    raise ValueError(f'{prefix} overlaps {what}')
            elements = np.flatnonzero(region.mask)
            conducting = sigma_eddy[elements].any(axis=1)
            check_conducting(self, prefix, conducting, 'sigma_dc > 0', 'they stand still and carry no motional '
                             'current; the shape that must repeat under the motion is that of the conducting elements')
            elements = elements[conducting]
            moving = np.zeros(self.window.size, dtype=bool)
            moving[elements] = True
            region.elements, region.sigma = elements, sigma_eddy[elements]
            warning = check_peclet(region, mesh, initial[elements], label)
            if warning is not None:
                model_check.warn(warning, key=(prefix, 'peclet'))
            if not region.still and lossy[elements].any():
                model_check.warn(f'{prefix}: mu_dc_loss there is applied at the lab frequency',
                                 'the moving material sees its field at other frequencies, so its magnetic loss is '
                                 'approximate', key=(prefix, 'mu_dc_loss'))
            region.touched = frozenset(touched_sides(mesh, self._side_faces, region.mask))
            refuse_mirror_misfit(region, region.touched & set(self.mirror_faces), label)
            refuse_unrepeated_motion(region, mesh.points[np.unique(mesh.tets[elements])], self._periodic_conditions,
                                     region.touched, label)
            if region.check_invariance:
                refuse_variant_region(self.domain, replace(region, mask=moving), elements, self.outer_faces,
                                      touched_sides(mesh, self._side_faces, moving), sigma_eddy[elements],
                                      permeability[elements[~saturating[elements]]], label)
            moving_of[elements] = index
        if self._exterior is not None:
            self._exterior.check_motion(self.moving)
        if self.gaps:
            self._refuse_gap_faces(moving_of >= 0, 'a moving conductor (the Eulerian motion term moves the material, '
                                   'not the gap; a gap on its surface is allowed)')
        self._moving_of = moving_of

    def _conductor_admittances(self, admittivity) -> None:
        """displacement_current / superconductivity: each solid conductor's coupling c = M g and conductance G_c = g . c
        (complex) of the admittivity sigma + j omega eps0 eps_dc - j S / omega on its DC terminal potential (any phi0
        with the terminal values gives the same current: A takes up the difference); the binding's real values otherwise
        stay. displacement_region 'everywhere': over every solved element grad phi_k reaches (conductor.reached)."""
        for conductor in self.conductors:
            elements = conductor.elements
            if self.displaced_everywhere:
                touched = (conductor.gradient[self.dofs.element_dofs[self.elements]] != 0.0).any(axis=1)
                elements = self.elements[touched]
                conductor.reached = np.zeros(self.window.size, dtype=bool)
                conductor.reached[elements] = True
            mass = pattern_sum([assemble_nedelec_3d(self.dofs, None, admittivity,
                                                    elements[start:start + CONDUCTOR_CHUNK])[1]
                                for start in range(0, elements.size, CONDUCTOR_CHUNK)])
            conductor.coupling = mass @ conductor.gradient
            conductor.conductance = complex(conductor.gradient @ conductor.coupling)
        self._mutual = None
        if self.displaced_everywhere and len(self.conductors) > 1:
            mutual = np.array([[complex(one.gradient @ other.coupling) for other in self.conductors]
                               for one in self.conductors])
            np.fill_diagonal(mutual, 0.0)
            if mutual.any():
                self._mutual = mutual

    def _place_feed(self, conductor, gradient_matrix, lagrange) -> None:
        """displacement_region 'everywhere': the feed of a solid conductor. Its phi_k (phi0 on its nodes, 0 on every
        other node) is continuous, and on the n x A = 0 walls E_t = -V grad_t phi_k: only that trace matters (A takes up
        any other gradient). It must vanish but for a gap one element wide around ONE terminal: the plus one, or the
        minus one when the plus terminal lies on a model mirror plane (phi_k = phi0 - 1 there: the plane is the
        equipotential middle of the unfolded conductor, no source sits on it). Overridable refusal: the conductor lies
        on an insulation wall elsewhere; NotImplementedError: it touches an impedance boundary or thin layer (whose
        face term knows -j omega A only)."""
        label = f"{self._label()}: solid conductor '{conductor.name}'"
        gap = conductor.plus_face
        if gap in self.mirror_faces:
            gap = conductor.minus_face
            nodes = np.unique(lagrange.element_dofs[conductor.elements])
            conductor.potential = conductor.potential.copy()
            conductor.potential[nodes] -= 1.0
            conductor.gradient = gradient_matrix @ conductor.potential
        raised = np.flatnonzero(conductor.potential)
        layers = [side.faces for term in self._surface_faces for side in term.sides] if self._surface_terms else []
        if layers and np.intersect1d(raised, lagrange.face_dofs(np.concatenate(layers))).size:
            raise NotImplementedError(f"{label} touches an impedance boundary or thin layer: with displacement_region "
                                      "'everywhere' its terminal voltage would drop along that surface too, which the "
                                      'surface condition does not hold; keep one element layer between them')
        conductor_faces = np.unique(self.domain.mesh.element_faces[conductor.elements])
        terminal = lagrange.face_dofs(self._terminal_faces(conductor, gap, conductor_faces))
        walls = lagrange.face_dofs(self.outer_faces[self._face_kind == 0])
        if np.setdiff1d(np.intersect1d(raised, walls), terminal).size:
            model_check_of(self.domain).refuse(
                f"{label} lies on a magnetic insulation face (n x A = 0) beside its terminals. With "
                "displacement_region 'everywhere' that face is a perfectly conducting wall, which would short it: keep "
                'air (or an insulator) between them, or give the side a perfect magnetic conductor / symmetry face',
                'its voltage drops along the wall it lies on, as if a perfect, infinitely thin insulation were between '
                'them: the electric field and the capacitance to that wall are meaningless')

    def _check_everywhere(self) -> None:
        """What displacement_region 'everywhere' cannot take. NotImplementedError: an infinite-element layer (the
        stretched space is quasi-static: a real mass there would make it a large resonator, the gauge term one of the
        other sign), a moving conductor (the motion term holds no convected charge). Overridable: a laminated core (no
        conductor electrically). A BEM exterior is refused by set_bem_exterior."""
        label = f"{self._label()}: displacement_region 'everywhere'"
        if self._infinite is not None:
            raise NotImplementedError(f'{label} needs a closed window: infinite elements stretch quasi-static space, '
                                      'in which no displacement current can be mapped. Remove the layer and keep the '
                                      'outer faces a few structure sizes away')
        if self.moving:
            raise NotImplementedError(f'{label} beside a moving conductor is not supported (the charge a moving body '
                                      "carries along is not in the motion term): use displacement_region 'conductors'")
        if self.laminations:
            model_check_of(self.domain).refuse(
                f"{label}: laminated core '{self.laminations[0].name}' has no conductivity of its own (homogenized "
                'sheets), so the electric field would pass through the core as through an insulator',
                'the laminated cores are insulators of eps_dc for the electric field: capacitances to them are too '
                'small', key=(label, 'laminations'))

    def _check_applied_charges(self, load, conduction) -> None:
        """displacement_region 'everywhere' with applied-H faces: their load is the current sheet n x H, and where it
        ends on an insulator it piles up charge, whose field grows as 1 / omega. Overridable refusal when G^T load (the
        net sheet current into each node; G: gradients of the nodal functions) is not 0 on a node that no n x A = 0
        wall, conductor, surface condition or periodic cut lets it leave by. Judged again only when the faces, their
        field or the conducting elements change."""
        if not load.any():
            return
        conducting = (conduction[self.elements] != 0.0).any(axis=1)
        inputs = (self._face_kind.copy(), self._face_field.copy(), conducting)
        if self._charge_inputs is not None and all(np.array_equal(a, b) for a, b in zip(self._charge_inputs, inputs)):
            return
        gradient_matrix = nedelec_gradient_matrix(self.dofs)
        lagrange = lagrange_dofs_3d(self.domain.mesh, self.order)
        closed = [self.outer_faces[self._face_kind == 0], self.outer_faces[self._periodic_positions]]
        if self._surface_terms:
            closed += [side.faces for term in self._surface_faces for side in term.sides]
        isolated = np.ones(lagrange.n_dofs, dtype=bool)
        isolated[lagrange.face_dofs(np.concatenate(closed))] = False
        isolated[lagrange.element_dofs[self.elements[conducting]].ravel()] = False
        net = np.abs(gradient_matrix.T @ load)
        scale = float((abs(gradient_matrix).T @ np.abs(load)).max())
        ending = isolated & (net > _CHARGE_RTOL * scale)
        if ending.any():
            place = lagrange.dof_points()[np.flatnonzero(ending)[0]]
            model_check_of(self.domain).refuse(
                f"{self._label()}: the applied H drives a surface current n x H that ends on an insulator (first at "
                f"({', '.join(f'{value:.4g}' for value in place)}) m). With displacement_region 'everywhere' charge "
                'collects there: let it run into a magnetic insulation face (a conducting wall) or a conductor, or '
                'around the window over neighbouring magnetic_field faces',
                'line charges at the edges of the applied field, whose electric field (~ 1 / frequency) is part of the '
                'solution', key=(self._label(), 'applied charges'))
        self._charge_inputs = inputs

    def _check_low_frequency(self, parts) -> None:
        """displacement_region 'everywhere': breakdown_error of the eliminated operator at this frequency (the surface
        terms and thin gaps left out); a warning above BREAKDOWN_WARNING, an overridable refusal above
        BREAKDOWN_LIMIT. The error falls as 1 / f^2 in insulators."""
        mass = np.zeros(parts.stiffness.shape[0], dtype=np.complex128)
        coefficients = self._mass_coefficients()
        for kind, block, _ in parts.masses:
            mass += coefficients[kind] * block.diagonal()
        error = breakdown_error(parts.stiffness.diagonal(), mass)
        if error <= BREAKDOWN_WARNING:
            return
        label = self._label()
        text = (f"{label}: displacement_region 'everywhere' at {self.frequency:.4g} Hz: the wavelength is so long "
                'against the smallest elements that double precision keeps the electric field of the charges only to '
                f'about {error:.1g} (~ 1 / (k h)^2)')
        advice = "coarsen the smallest elements, raise the frequency or use displacement_region 'conductors'"
        check = model_check_of(self.domain)
        if error <= BREAKDOWN_LIMIT:
            check.warn(text, advice, key=(label, 'low frequency'))
            return
        lowest = self.frequency * math.sqrt(error / BREAKDOWN_LIMIT)
        check.refuse(f'{text}; accepted from about {lowest:.3g} Hz on this mesh: {advice}',
                     'E, the charges and the currents they feed may be round-off; B of closed currents suffers less',
                     key=(label, 'low frequency'))

    def _solve_system(self, rhs) -> np.ndarray:
        """Solution of the bordered system on the factor of the current operator (RecycledFactor). displacement_region
        'everywhere': always on a factor of this very operator (a GMRES re-solve on the old one stops at a residual that
        hides the gradient part of A, small in the operator by (k h)^2), with one step of iterative refinement; its
        correction measures the error of the solve (runtime warning above ILL_POSED_CHANGE)."""
        matrix, revision = self._host.matrix, self._operator_revision
        if not self.displaced_everywhere:
            return self._factor.solve(matrix, rhs, revision)
        if self._factor.factorization is None or self._factor.revision != revision:
            self._factor.factorize(matrix, revision)
        solution = self._factor.solve(matrix, rhs, revision)
        correction = self._factor.solve(matrix, rhs - matrix @ solution, revision)
        change, size = float(np.linalg.norm(correction)), float(np.linalg.norm(solution))
        if not change <= ILL_POSED_CHANGE * size and not self._ill_posed_warned:   # also NaN
            self._ill_posed_warned = True
            self.runtime_warnings.append(
                f"{self._label()}: displacement_region 'everywhere' at {self.frequency:.4g} Hz: one refinement step "
                f'changed the solution by {change / max(size, 1e-300):.2g} of its size: the operator is nearly '
                'singular (a resonance of the closed window without loss, or too low a frequency), so the solution is '
                'doubtful')
        return solution + correction

    def _build_host(self):
        """Complex operator K(nu) + M(alpha + j omega sigma_eddy) (+ the moving conductors' term) on the window elements
        (from the kept frequency-independent parts: _operator_parts, _combined), its elimination bordered by the
        current / circuit conductor rows and, last, the BEM exterior's rows, the conductor potentials and the coil
        resistances."""
        exterior = self._exterior
        planes = () if exterior is None else self._exterior_planes()
        if self.displaced_everywhere:
            self._check_everywhere()
        self._check_coil_terminals()
        if self._surface_terms:   # impedance conductors leave the solve: no element blocks, their own dofs held
            self.elements, self._surface_matrices, self._surface_faces = self._surface_layout()
            self._surface_density_solve = -1
        if exterior is not None:   # before any other cost: its size and memory refusals
            solved = np.zeros(self.window.size, dtype=bool)
            solved[self.elements] = True
            exterior.bind(planes, self.dofs, solved)
            if self._external is not None:
                exterior.check_applied(self._external)
        self._gap_matrix = None   # thin gaps: one real CSR of their face stiffness (frequency independent, lossless)
        if self.gaps:
            local = self._gap_dofs()
            self._gap_matrix = element_blocks_csr(self.dofs.n_dofs, np.concatenate(local),
                                                  (np.concatenate([gap.blocks for gap in self.gaps]),))[0]
        nu, tensors = self._reluctivities()
        sigma = self._conductivities()
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            winding |= coil.winding
        laminated = np.zeros(self.window.size, dtype=bool)
        for region in self.laminations:
            laminated |= region.mask
        sigma_eddy = np.where((winding | laminated)[:, None], 0.0, sigma)
        london = self._london_stiffness()
        if london is not None:
            london = self._checked_superconductors(london, winding, laminated)[:, None] * np.ones(3)
        permittivity = None
        if self.displaced_everywhere:   # eps0 eps_dc in the whole window: insulators, windings, laminations too
            eps = self._permittivity(sigma, insulators=True)
            permittivity = absolute_permittivity(np.where(self.window[:, None], 1.0 if eps is None else eps, 0.0)
                                                 * np.ones(3))
        elif self.displacement:   # eps0 eps_dc on the eddy axes (sigma_eddy > 0), vacuum (unset eps_dc = 1) included
            eps = self._permittivity(sigma)
            permittivity = absolute_permittivity(np.where(sigma_eddy > 0.0, 1.0 if eps is None else eps, 0.0))
        conduction = sigma_eddy if london is None else sigma_eddy - 1j / self.omega * london
        admittivity = _admittivity(self.omega, conduction, permittivity)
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
        n_unknowns = free.size + len(bordered) + n_rows + (0 if exterior is None else exterior.n_rows)
        self.host_solver.hint_unknowns(n_unknowns)
        if n_unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS and runtime_superlu_sized(self.host_solver, n_unknowns):
            raise ValueError(f'{self._label()}: {n_unknowns:,} complex unknowns exceed the '
                             f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct solver: coarsen the mesh '
                             'away from the conductors, use linear elements, shrink the domain or take '
                             f'{host_library_remedy()}')
        if london is None:
            self._bind_conductors(sigma_eddy, winding)
        else:
            self._bind_conductors(sigma_eddy + BINDING_TIME * london, winding, london[:, 0] > 0.0)
        if permittivity is not None or london is not None:
            self._conductor_admittances(admittivity)
        motion = self._bind_motion(sigma_eddy, winding, laminated)
        self._expect_order(free, n_unknowns - free.size)
        # 'everywhere': -omega^2 eps fixes the gradients of A, with the opposite sign: no gauge term beside it
        alpha = 0.0 if self.displaced_everywhere else self.gauge_regularization / (MU0 * self._diagonal ** 2)
        parts = self._operator_parts(nu, tensors, alpha, sigma_eddy, permittivity, london, motion, free, fixed,
                                     fixed_values)
        nu_cross = parts.nu_cross
        matrix, lift = self._combined(parts)
        face_load = self._face_load()
        if self.displaced_everywhere:
            self._check_low_frequency(parts)
            self._check_applied_charges(face_load, conduction)
        self._layer_curl = None
        if self._infinite is not None:
            self._layer_curl, layer_mass = self._layer_matrices(nu, alpha + 1j * self.omega * admittivity)
            if self._infinite_lift is not None:
                face_load = face_load + self._background_load(self._layer_curl, layer_mass)
        if bordered:
            import scipy.sparse   # lazy (module rule)
            scale = 1j * self.omega
            columns = scipy.sparse.csr_matrix(np.stack([scale * self._restrict(conductor.coupling[free])
                                                        for conductor in bordered], axis=1))
            diagonal = scipy.sparse.diags([scale * conductor.conductance for conductor in bordered])
            if self._mutual is not None:
                rows = [index for index, conductor in enumerate(self.conductors) if conductor in bordered]
                diagonal = scipy.sparse.csr_matrix(diagonal + scale * self._mutual[np.ix_(rows, rows)])
            matrix = scipy.sparse.bmat([[matrix, columns], [columns.T, diagonal]], format='csr')
            lift = np.concatenate((lift, [scale * complex(conductor.coupling[fixed] @ fixed_values)
                                          for conductor in bordered]))
        loads = {}
        if exterior is not None:
            matrix = exterior.extend(matrix, free)
            lift = np.concatenate((lift, np.zeros(exterior.n_rows)))   # every held value is 0 beside it
            incident = None
            if self._external is not None:   # -(1 / mu0) int (n x B0) . W, and C A0 for any A0 with curl A0 = B0
                positions = np.searchsorted(self.outer_faces, exterior.mesh_faces)
                face_load = face_load + self._field_face_load(positions, self._external / MU0)
                incident = self._external_dofs()
            loads['exterior_load'] = exterior.load(incident)
        for coil in self.coils:
            self._bind_coil_resistance(coil, sigma)
        self._host = _HostSystem3D(free, fixed, fixed_values, matrix, lift, face_load, nu, nu_cross, sigma,
                                   sigma_eddy, bordered, permittivity, london, **loads)
        self._operator_revision += 1
        self._host_dirty = False
        self._source_dirty = True
        if self.circuit is not None:
            self.circuit.operator_changed()

    def _london_stiffness(self):
        """(n_elements,) S = 1 / (mu0 lambda^2) of the window (london.london_stiffnesses), None without a superconductor
        or with superconductivity off."""
        if not self.superconductivity:
            return None
        london = london_stiffnesses(self.domain.materials, self._host_material, self.window, self._label())
        return None if london is None or not london.any() else london

    def _checked_superconductors(self, london, winding, laminated) -> np.ndarray:
        """The stiffness of the elements that carry a supercurrent: 0 in windings (an overridable refusal). Refused: a
        superconductor in a laminated core, a moving conductor, an impedance-boundary conductor or the
        infinite-element layer."""
        label = self._label()
        carrying = london > 0.0
        solved = np.zeros(carrying.size, dtype=bool)
        solved[self.elements] = True
        refuse_superconductors(carrying & laminated, 'a laminated core', label)
        for region in self.moving:
            refuse_superconductors(carrying & region.mask, f"moving conductor '{region.name}'", label)
        if self._infinite is not None:
            refuse_superconductors(carrying & (self._infinite.layer | self._infinite.outside),
                                   'the infinite-element layer or beyond it, which is empty space', label)
        refuse_superconductors(carrying & ~solved, 'elements left out of the solve (an impedance_boundary conductor)',
                               label)
        if (carrying & winding).any():
            refuse_stranded_superconductor(model_check_of(self.domain), label)
        return np.where(winding, 0.0, london)

    # --- infinite elements -----------------------------------------------------------------------------------------
    def _check_infinite_ac(self, nu, sigma) -> None:
        """NedelecMagnetics3D._check_infinite_layer, then (never overridable: the layer's losses are not mapped)
        nu = 1 / (mu0 mu_dc) in the layer (no mu_dc_loss, laminated core, effective curve or small-signal bias
        there), no core_loss region and no impedance boundary / thin
        layer on or beyond it; beside an external field every natural window face of the layer is crossed normally by it
        (n x H0 = 0: the layer's natural condition holds the reduced field)."""
        mapping = self._infinite
        label = self._label()
        permeability = self._permeabilities()
        self._check_infinite_layer(permeability, sigma)
        layer = mapping.layer & self.window
        beyond = (mapping.layer | mapping.outside) & self.window
        if not np.allclose(nu[layer], 1.0 / (MU0 * permeability[layer]), rtol=1e-9, atol=0.0):
            raise ValueError(f'{label}: the infinite-element layer must be lossless air: no mu_dc_loss, laminated core, '
                             'effective_curve or small_signal (saturating) material there')
        if (self._core_losses.region_of[beyond] >= 0).any():
            raise ValueError(f'{label}: a core_loss region reaches the infinite-element layer or beyond it: keep it '
                             'inside')
        self._check_infinite_surfaces()
        owners = self._outer_face_owners()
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
        n_free = host.n_field
        border = np.array([conductor.value / conductor.current_factor if conductor.drive == 'current' else 0j
                           for conductor in host.bordered], dtype=np.complex128)
        if self._mutual is not None:   # currents the voltage-driven conductors send through the elements they share
            given = np.array([conductor.value / conductor.voltage_factor if conductor.drive == 'voltage' else 0j
                              for conductor in self.conductors], dtype=np.complex128)
            border -= (self._mutual @ given)[[conductor.drive != 'voltage' for conductor in self.conductors]]
        rhs = np.concatenate((self._restrict(self._source_load()[host.free]), border, host.exterior_load)) - host.lift
        if self.circuit is None:
            solution = self._solve_system(rhs)
        else:
            solution = self.circuit.solve_harmonic(self, host, rhs)
        values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        values[host.free] = self._prolong(solution[:n_free])
        values[host.fixed] = host.fixed_values
        self.values = values
        if self._exterior is not None:
            self._exterior.store(solution[n_free + len(host.bordered):])
        scale = 1j * self.omega
        rows = {id(conductor): n_free + position for position, conductor in enumerate(host.bordered)}
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                conductor.voltage = conductor.value / conductor.voltage_factor
            else:
                conductor.voltage = complex(scale * solution[rows[id(conductor)]])
            conductor.current = complex(scale * (conductor.coupling @ values)
                                        + conductor.voltage * conductor.conductance)
        if self._mutual is not None:
            for conductor, extra in zip(self.conductors, self._mutual @ [item.voltage for item in self.conductors]):
                conductor.current += complex(extra)
        self._n_harmonic_solves += 1

    def _electric_field(self, potential, chunk, degree, voltages):
        """E (m, q, 3) = -j omega A - V_k grad phi0_k at the tetrahedron_rule(degree) points of chunk (potential: A
        there); displacement_region 'everywhere': of every conductor whose grad phi_k reaches the element."""
        field = -1j * self.omega * potential
        if not self.displaced_everywhere:
            return self._subtract_conductor_fields(field, chunk, degree, voltages)
        for conductor, voltage in zip(self.conductors, voltages):
            rows = np.flatnonzero(conductor.reached[chunk])
            if rows.size:
                field[rows] -= voltage * rule_values_3d(self.dofs, conductor.gradient, chunk[rows], degree)[0]
        return field

    def _driving_field(self, field, flux, chunk, degree):
        """(E + v x B (m, q, 3), what the conduction current follows (the lab-frame E `field` itself without a moving
        element), the rows of chunk in moving conductors, their rule points (k, q, 3) [m] or None): flux the B there."""
        rows = np.flatnonzero(self._moving_of[chunk] >= 0) if self.moving else np.zeros(0, dtype=np.int64)
        if not rows.size:
            return field, rows, None
        positions = rule_positions(self.domain.mesh, chunk[rows], tetrahedron_rule(degree).points)
        driving = field.copy()
        driving[rows] += motional_field(self.moving, self._moving_of[chunk[rows]], positions, flux[rows])
        return driving, rows, positions

    def _publish(self):
        """Element means of B, J (coil + sigma (E + v x B), E = -j omega A - V grad phi0, v x B in moving conductors;
        displacement_current: + j omega eps0 eps_dc E of the lab-frame E), q_eddy (solid conductors included),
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
        energy = eddy = magnetic = electric = kinetic = 0.0
        admittivity = host.admittivity(self.omega)
        motion = HarmonicTotals(self.moving) if self.moving else None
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
            driving, moved, positions = self._driving_field(field, flux, chunk, degree)   # E (+ v x B)
            eddy_density = admittivity[chunk][:, None, :] * field   # conduction (+ displacement) current
            if moved.size:   # the motion EMF drives the conduction current only
                eddy_density[moved] += host.sigma_eddy[chunk[moved]][:, None, :] * (driving[moved] - field[moved])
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
            eddy_loss = 0.5 * np.einsum('mqc,mc,mq->m', np.abs(driving) ** 2, host.sigma_eddy[chunk], weights)
            if moved.size:
                motion.add(self._moving_of[chunk[moved]], host.sigma_eddy[chunk[moved]][:, None, :] * driving[moved],
                           flux[moved], eddy_loss[moved], positions, weights[moved])
            if host.permittivity is not None:
                electric += 0.25 * float(np.einsum('mqc,mc,mq->', np.abs(field) ** 2, host.permittivity[chunk],
                                                   weights))
            if host.london is not None:   # S |E|^2 / (4 omega^2) = mu0 lambda^2 |J_s|^2 / 4
                kinetic += 0.25 / self.omega ** 2 * float(np.einsum('mqc,mc,mq->', np.abs(field) ** 2,
                                                                    host.london[chunk], weights))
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
            if core:   # densities nonlinear in B: per rule point, never from the element mean
                densities = core.harmonic_densities(core.parameter_arrays(chunk, padded=True),
                                                    (flux[..., 0], flux[..., 1], flux[..., 2]), self.frequency)
                for row, density in enumerate(densities):
                    core_integrals[row, chunk] = np.einsum('mq,mq->m', density, weights)
                values['q_core'][chunk] = core_integrals[:, chunk].sum(axis=0) / volume
            energy += float(energy_density.sum())
            magnetic += float(magnetic_density.sum())
            eddy += float(eddy_loss.sum())
        if self._layer_curl is not None:   # (1/4) Re(a^H K_layer a), a the (reduced) potential; lossless air
            energy += 0.25 * float(np.real(np.vdot(reduced, self._layer_curl @ reduced)))
        for gap, local in zip(self.gaps, self._gap_local):   # thin gaps (1/4) Re a^H K a: in energy, not in w_mag
            energy += 0.25 * gap.quadratic(local, self.values)
        if self._exterior is not None:   # the open space beyond the window
            energy += self._exterior.energy()
        if motion is not None:
            motion.store()
        self._element_values = values
        self._surface_values = {name: surface_loss_and_energy(matrix, self.values, self.omega)
                                for name, matrix in self._surface_matrices.items()}
        self._totals = {'energy': energy, 'eddy_loss': eddy, 'magnetic_loss': magnetic, 'electric_energy': electric,
                        'kinetic_energy': kinetic,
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
        """|B| or |J| (coil density + sigma_eddy E, E with the conductor term, + sigma_eddy v x B in a moving conductor)
        at the probe points (in an infinite-element layer the pulled-back B of the reduced field)."""
        if not self.probes:
            return
        host = self._host
        reduced = self._layer_values()
        layer = None if self._infinite is None else self._infinite.layer
        coil_density = self._coil_density() if any(probe.field_component == 'J_abs' for probe, _, _ in self.probes) \
            else None
        admittivity = None if coil_density is None else host.admittivity(self.omega)
        for probe, element, reference in self.probes:
            points = reference[None, :]
            source = reduced if layer is not None and layer[element] else self.values
            potential, flux = evaluate_nedelec_3d(self.dofs, source, np.array([element]), points)
            if probe.field_component == 'B_abs':
                value = float(np.sqrt(np.sum(np.abs(flux[0]) ** 2)))
            else:
                field = -1j * self.omega * potential[0]
                owner = self._conductor_of[element]
                if self.displaced_everywhere:
                    fed = [conductor for conductor in self.conductors if conductor.reached[element]]
                else:
                    fed = [self.conductors[owner]] if owner >= 0 else []
                for conductor in fed:
                    gradient, _ = evaluate_nedelec_3d(self.dofs, conductor.gradient, np.array([element]), points)
                    field = field - conductor.voltage * gradient[0]
                current = coil_density[element] + admittivity[element] * field
                owner = self._moving_of[element]
                if owner >= 0:
                    velocity = self.moving[owner].velocity_at(rule_positions(self.domain.mesh, [element], points))
                    current = current + host.sigma_eddy[element] * np.cross(velocity[0, 0], flux[0])
                value = float(np.sqrt(np.sum(np.abs(current) ** 2)))
            probe.record_value(np.float32(value), time, replace_same_time)
