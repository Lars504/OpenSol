"""magnetic_fields_transient_3d on a tetrahedron mesh (MagneticTransientFEMPhysics3D): 3D time-domain magnetics with
eddy currents, curl(H(B)) + sigma (dA/dt + V grad phi0) + alpha A = curl T, for the modified vector potential A (E =
-dA/dt in plain conductors: no nodal electric potential) on Nedelec (first kind) degree 1 / 2 edge elements on the
window elements (real float64). alpha_e = gauge x nu0 / (mu_e L^2) per element (mu_e the build's largest initial
relative permeability, L the window diagonal): a small gauge mass; every load stays orthogonal to gradients (coils int
T . curl W, the natural face loads, solid-conductor terms M_sigma grad phi0), so A is the discretely divergence-free
one. Time: variable-step BDF2 (backward Euler on the first step) or backward Euler; each step minimises Phi(x) = int
w(B) + x^T Q x / 2 - b . x, Q = (c0 / dt) M_sigma (+ conductor border) + M_alpha (+ the linear curl part), by Newton on
the saturating elements (single-valued curves: J_s or bh_curve, isotropic; tangent nu I + (nu_d - nu) e e^T per rule
point, nedelec_curl_tangent_blocks_3d) with an Armijo line search on Phi; a linear model factorises once per c0 / dt.
One real symmetric LDL^T per operator through the 'linear' sparse_direct role (circuit.RecycledFactor(real=True)); a
saturating model's Newton tangents are first re-solved on the kept factor (newton_reuse_tolerance: CG, GMRES beside a
motion term) and refactorised only when that fails.
Stranded coils driven by a current waveform, a voltage waveform (internal Schur complement on the cached port
responses, nested inside the circuit's: circuit_solve) or an external circuit (core.circuit transient ports on the
same BDF2 / backward-Euler stage as the field; with a circuit step() sub-steps through
core.time_stepping.StepController, landing on the circuit's breakpoints and switch events, optionally
error-controlled; beside a turning sliding rotor whole time_steps only); solid conductors with two
terminal faces (E = -dA/dt - V grad phi0, phi0 the DC potential: 1 on the plus face, 0 on the minus face) driven by a
voltage, a net current (bordered unknown V dt / c0) or an external circuit. Outer faces: insulation (n x A = 0, the
default), perfect magnetic conductor or an applied tangential H(t) (natural load); model mirror planes (MirrorTotals:
energies, coils and conductors unfolded, the drives belong to the unfolded devices); thin gaps on interior faces
(add_thin_gap: a constant face stiffness in the linear curl data, its stored energy and right-point work in the
bookkeeping). Element fields at the latest step;
heat-coupling port take_loss_power (ohmic loss + hysteretic work). Constitutive seam: constitutive_points (single-valued
B -> H, the tangent, w) and hysteresis3d.HysteresisPoints3D (Jiles-Atherton where ja_ms > 0, component-wise, state per
element at degree 1 / per Newton rule point at degree 2; Newton then globalises by a residual-norm line search, the
trapezoid JA energy being only sub-increment consistent). Energy bookkeeping (_bookkeeping): input = stored + hysteresis
+ eddy + numerical dissipation, closed to the Newton residual for either time scheme. Lorentz force density: element
means of J x B (lorentz_force_density, the 3D Lorentz coupling). Moving conductors (motion3d, Eulerian): J = sigma (E +
v x B) with a rigid translation / rotation, prescribed or by its equation of motion (one region: _spin_step, which
"spins" a translation alike), the operator term -C (nonsymmetric: RecycledFactor then factors
LU, and Newton globalises by the residual-norm search), drag force / torque and the mechanical power in the
bookkeeping. Drives are waveforms.Waveform objects (sine, step, sum of sines, expression; offset, ramp). External
fields (add_external_field, superposed): A_held(t) = sum_k f_k(t) A0_k on the insulation-face dofs, A0_k = B_k x (r -
c) / 2 (NedelecMagnetics3D._applied_potential_dofs, mirror-checked); the free rows carry its coupling as a load and the
bookkeeping adds the boundary work dA_held . R_held. Permanent magnets: remanence_x / _y / _z on linear elements, H =
nu (B - B_r) (the constant load int nu B_r . curl W; w = nu |B|^2 / 2 - nu B_r . B). Jiles-Atherton component-wise or
vector (hysteresis_model; vector_hysteresis.py). bh_loop recorders (element means of B and H), the harmonic analysis
(RunningHarmonics of one element field, the probes and the device series; PeriodicSteadyState and the study's
steady_state_stop) and magnetic_stress_fields (element means of B and H for the Maxwell-stress coupling). Nonlinear
magnets (magnet_law.MagnetLaw where magnet_coercivity > 0, curve index MAGNET; one cap per Newton rule point, committed
after Newton: the stored-energy jump at the accepted B joins hysteresis_energy with its sign flipped). The initial
Jiles-Atherton magnetisation ja_initial_m_x / _y / _z starts the JA rows at H = 0, B = mu0 M0. Infinite elements
(NedelecMagnetics3D.set_infinite_elements): the layer's linear curl and gauge terms on the mapped exterior, its energy
and right-point work from its mapped curl matrix (_layer_curl); source-free linear air. An external field beside the
layer is lifted as in AC 3D: the held potential A0 (about the layer centre) on the inner-region dofs, the layer reading
x - g (_layer_values, g = _layer_lift at the committed time), the load int_inner curl W . H0 - the natural-face part +
(K + M)_layer g (_infinite_background) and the boundary work of the lift in the bookkeeping. Periodic / sector
conditions (NedelecMagnetics3D.add_periodic_condition, _tie_classes): the solve's unknowns are the tie
classes' roots (MasterSlaveReduction P: operators P^T K P through _reduced, free-set vectors P^T through _solve_vector,
states P y through _prolong; _n_unknowns the reduced count), cached operators included; a layer must stretch alike
across the cut (InfiniteElementMap.check_symmetry), a moving region on a cut must move alike on both sides
(motion3d.refuse_unrepeated_motion), no external field. Energies, losses and coils count every copy
(MirrorTotals.sector_factor); the Lorentz force / torque and a prescribed moving region's power / axis torque stay those
of the drawn window (mirror planes only unfold them); a dynamic region's are, with its mechanics, those of the whole
machine (its joined copies, motion3d.joined_copies). Thin layers (outer faces and interior sheets) and fitted impedance
boundaries (NedelecMagnetics3D surface terms: geometry, refusals and the one-time Nedelec dof split along interior
sheets at the first build; their time stepping is transient_surfaces over the tangential trace face mass, as in
magnetic_fields_transient): the low-order sheet (tangential reluctance (nu / d) and the sheet eddy current sigma d
dA/dt on the two traces), the Leontovich admittance kappa sqrt(s) as a Foster RL ladder with branch states per trace
dof, eliminated per step into the operator (it depends on c0 / dt only, so the scale-keyed operator cache covers it)
plus a history load; their stored energy joins energy, their loss surface_loss_energy, <feature>_loss and the heat
port (an interior sheet face half into each side). Refused beside external fields and on moving conductors.
Laminated cores (add_lamination) and litz windings (add_coil winding 'litz'), transient_homogenization header 4: their
elements take curve index DISPERSIVE (B-linear, no Newton rows): per region rule point (_region_degree) a tensor
affine law H = R^T diag(nu(c)) R B - offset (frames R: the lamination's in-plane axes / normal; litz (t1, t2, d), d =
curl T / |curl T|), the blocks a function of c = c0 / dt alone (added in _constant_operator, so the keyed cache
holds), the offset from the branch-state history a load (_begin_dispersive), branch states committed on accept
(TensorDispersiveRegion), their loss in homogenized_loss_energy, q_eddy and the heat port; a litz coil's skin RL ladder
(SkinLadder) in its voltage, its voltage drive and its circuit port. No eddy current of their own (sigma_eddy 0).
Displacement current (displacement_current, displacement module header): eps0 eps_dc d2A/dt2 beside sigma dA/dt on
the eddy axes (sigma_eddy > 0; eps_dc != 1 on an insulator axis refused, as in AC 3D), stepped as A' = R, eps R' +
sigma R + ... = J with the field's scheme on both A and R (R eliminated: the constant operator gains (c0 / dt)^2 M_eps
and stays symmetric; R_n-1 rides with A_n-1 through retakes, restarts and snapshots). The balance gains
electric_energy (1/2) R . M_eps R, the scheme's damping of it is numerical_dissipation; the J means include -eps
d2A/dt2 (q_eddy, the Lorentz density and the J probes stay conduction). Never beside solid or moving conductors or a
sliding interface (_bind_permittivity). BEM exterior (NedelecMagnetics3D.set_bem_exterior; edge_exterior3d holds the
derivation): empty space beyond window faces as the last border rows of the step operator (unknowns x = u / s, u = mu0
phi [T m] outside), constant in time, real, symmetric and indefinite (LDL^T, never CG); u is algebraic. The dense block
is kept once: self._matrix and the cached constant parts leave its rows out, _factor_solve appends them where the
factor needs the matrix and _operator_product multiplies through EdgeExterior3D.product. A Newton search on Phi stays
valid (a saddle in x, but its rows hold from the start on: _exterior_start). An external field is applied at infinity:
no lift, the loads of f_k(t) B_k on the faces and rows (_bind_external), A the total potential everywhere (so dA0/dt is
in dA/dt). energy includes the field outside; _exterior_step books its work. Refused beside a sliding interface.
Core loss (add_core_loss; core_loss.TimeDomainCoreLoss with 3
components): Steinmetz / iGSE / Bertotti over windows of the element-mean B(t) of the accepted steps, q_core and
<feature>_loss (x the window mirror factor); a post-process the field does not see.
The periodic_steady_state study (solve_periodic_steady_state) steps nothing: periodic_fem3d solves the harmonics of A on
this build's operators."""
import math
import sys
from collections import namedtuple
from dataclasses import dataclass, replace

import numpy as np

from ...core.backend import to_host
from ...core.circuit_mna import ABSTOL as CIRCUIT_CURRENT_ATOL
from ...core.body_totals import reached_planes, totals_scalars, unfold_totals
from ...core.constants import DTYPE, FACES_3D, MU0
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.iteration_log import IterationStream, active_log
from ...core.model_check import model_check_of
from ...core.sub_steps import (FieldNotConverged, SubStepLoop, check_step_control, change_time_step,
                               check_time_tolerance, controller_at, start_controller)
from ...core.time_stepping import BDF_SCHEMES, LAND_FRACTION, StepController, bdf_coefficients, bdf_history
from ...fem.assembly3d import nedelec_blocks_3d, nedelec_curl_tangent_blocks_3d, rule_values_3d
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_gradient_matrix
from ...fem.elements3d import nedelec_basis_3d, piola_curls_3d, tetrahedron_geometry
from ...fem.fixed_pattern import FixedPatternCsr, scatter_add
from ...fem.mesh3d import sliver_warnings
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import RecycledFactor, add_to_cells, newton_reuse_tolerance
from .coils_general3d import coil_per_ampere, open_terminal
from .core_loss import CoreLossRegion, CoreLossSet, TimeDomainCoreLoss
from .displacement import absolute_permittivity, acceleration, displacement_load, electric_energy, rate_history
from .fields import TRANSIENT_3D_FIELD_NAMES, TRANSIENT_3D_PROBE_COMPONENTS
from .hysteresis import JA_PARAMETERS
from .h_common import check_conducting
from .harmonic_analysis import PeriodicSteadyState, RunningHarmonics
from .foster_series import FIT_TOLERANCE, check_band
from .homogenization import WINDINGS, litz_conductivity, litz_winding
from .hysteresis3d import _PAIR_COLUMNS, _PAIR_ROWS, HYSTERESIS_MODELS, HysteresisPoints3D
from .magnet_law import (MAGNET_ARRAYS, MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION, magnet_law_from_arrays,
                         magnetize_ja)
from .lorentz3d import rule_positions
from .materials import (CONDUCTIVITY_3D_ARRAYS, JA_INITIAL_3D_ARRAYS, MAGNETIC_TRANSIENT_3D_SCHEMA,
                        MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_3D_ARRAYS, PERMITTIVITY_3D_ARRAYS, REMANENCE_3D_ARRAYS,
                        SATURATION_ARRAY, check_vacuum_winding)
from .motion3d import (RPM, check_peclet, joined_copies, lorentz_motion_load, moving_conductor, refuse_mirror_misfit,
                       refuse_unrepeated_motion, refuse_variant_region, streamline_blocks, touched_sides,
                       translation_start, velocity_blocks)
from .operator_cache import OPERATOR_CACHE_SIZE, OperatorCache, scale_key
from .nedelec_common3d import (AXES, CONDUCTIVITY_NAMES, ORDERS, PERMEABILITY_NAMES, POST_CHUNK, NedelecMagnetics3D,
                               SurfaceTerm3D)
from .renderer import MAGNETIC_TRANSIENT_3D_FIELD_INFOS
from .saturation import bh_curve, refuse_curve_conflicts, saturation_curve_terms, tabulated_curve_terms
from .linear_sliding3d import LinearSlidingInterface3D
from .moving_band import RigidMover, RigidRotor
from .sliding3d import AIR_TOLERANCE, OFF_LOCK_CONSEQUENCE, SlidingInterface3D, drive_off_side
from .solver_transient_fem import DEFAULT_TIME_TOLERANCE, FIXED_REMANENCE, BHRecorder
from .surface_impedance_fit import DEFAULT_POLES, admittance_scale, fit_sqrt_admittance
from .system_fem import ARMIJO_FRACTION, ENERGY_ROUNDING, MIN_STEP
from .transient_homogenization import (DEFAULT_LAMINATION_MODES, DEFAULT_LITZ_F_MAX, DEFAULT_LITZ_F_MIN,
                                       DEFAULT_PROXIMITY_POLES, MAX_LAMINATION_MODES, LaminatedCore, SeriesPart,
                                       TensorDispersiveRegion, adopted_skin_ladder, lamination_frame,
                                       lamination_series, litz_axial_series, proximity_series, strand_frames)
from .transient_surfaces import TransientSurfaces, backed_term, sheet_term, trace_impedance_term
from .waveforms import Waveform, as_waveform, common_period
from .transient_points3d import (CURRENT, ENERGY, FIELD_MAGNITUDE, FLUX, FORCE, LOSS, MOMENT, N_INTEGRALS, RIGHT_WORK,
                                 VOLUME, rule_basis, step_kernels)

DEFAULT_GAUGE = 1e-6        # alpha_e = gauge_regularization x nu0 / (mu_e L^2)
COIL_DRIVES = ('current', 'voltage', 'circuit')
CONDUCTOR_DRIVES = ('voltage', 'current', 'circuit')
ASSEMBLY_CHUNK = 50_000     # elements per block stack of the linear assembly (bounds the (m, n, n) temporaries)
NONLINEAR_CHUNK = 20_000    # saturating elements per tangent group (one FixedPatternCsr slot map each)
HYSTERETIC = -3             # curve index of a Jiles-Atherton element (-2 linear, -1 J_s curve, k >= 0 bh_curve k)
MAGNET = -4                 # curve index of a nonlinear magnet (magnet_law.MagnetLaw)
DISPERSIVE = -5             # curve index of a laminated core / litz winding element (transient_homogenization)
ENERGY_NAMES = ('energy', 'eddy_loss', 'eddy_energy', 'hysteresis_energy', 'mechanical_power', 'mechanical_energy',
                'input_energy', 'numerical_dissipation', 'surface_loss_energy',   # surface terms
                'homogenized_loss_energy',   # laminated cores (sheet eddy currents) and litz proximity loss
                'winding_loss', 'winding_energy',   # stranded coils (R_dc I^2, litz skin effect; not in the balance)
                'electric_energy')   # displacement_current: (1/2) int eps |dA/dt|^2 dV (stored, a term of the balance)
RESIDUAL_DECREASE = 1e-4    # sufficient decrease of the residual-norm line search (hysteretic models)
FIELD_ROUNDING = 1e-12      # round-off of a JA field H = B / mu0 - M relative to B / mu0 (the Newton residual floor)
HARMONIC_FIELDS = ('B_x', 'B_y', 'B_z', 'H_x', 'H_y', 'H_z', 'J_x', 'J_y', 'J_z')   # harmonic_analysis field choices
HARMONIC_FIELD_NAMES = ('harmonic_dc', 'harmonic_amplitude', 'harmonic_phase')       # its renderer fields
_SIGNAL_UNITS = {'current': 'A', 'voltage': 'V', 'flux_linkage': 'Wb', 'power': 'W', 'axis_torque': 'N m'}
EPSILON = float(np.finfo(np.float64).eps)
# eps x the gauge condition estimate (_gauge_condition): a nonlinear model warns above WARNING (the JA slab self-test
# stalled at ~2 on quadratic elements and passed at ~0.5 on linear ones), the warning suggests the gauge of TARGET, a
# Newton failure names the gauge above HINT
GAUGE_ROUNDING_WARNING, GAUGE_ROUNDING_TARGET, GAUGE_ROUNDING_HINT = 1.0, 1e-2, 1e-2
# One solved step of _attempt for _accept / _discard: the unknowns (free dofs, conductor rows), Newton iterations,
# history w_n A_n + w_previous A_n-1, c0 / dt, the step's end time and dt, the committed port currents before it and
# the surface terms' impedance branch histories (TransientSurfaces.step_load; None without surface terms), the rate
# history w_n R_n + w_previous R_n-1 of the displacement current (displacement.rate_history; None without)
_Attempt3D = namedtuple('_Attempt3D', 'state iterations history scale time dt currents surface rates')
_CachedOperator = namedtuple('_CachedOperator', 'constant factor revision')   # (data, bordered matrix), its factor


def constitutive_points(flux, curve_index, permeability, polarization, curves, scale=None) -> tuple:
    """(H (m, q, 3) [A/m], tangent D (m, q, 6) [m/H] in fem.assembly3d pair order (xx, yy, zz, xy, xz, yz), energy
    density w (m, q) [J/m^3]) of rule-point flux densities B (m, q, 3) on saturating elements: curve_index (m,) -1 the
    J_s curve of permeability (m,) mu_dc and polarization (m,) J_s (saturation.saturation_curve_terms), k >= 0 the
    BHCurve curves[k] (tabulated_curve_terms, its magnetisation times scale (m,), the Curie law; None = 1); H = nu B,
    D = nu I + (nu_d - nu) e e^T (e = B / |B|). The single-valued half of the Newton loop's constitutive seam (_points;
    the Jiles-Atherton elements go to HysteresisPoints3D)."""
    magnitude = np.sqrt(np.einsum('mqc,mqc->mq', flux, flux))
    secant = np.empty_like(magnitude)
    differential = np.empty_like(magnitude)
    energy = np.empty_like(magnitude)
    saturating = curve_index < 0
    if saturating.any():
        terms = saturation_curve_terms(magnitude[saturating], permeability[saturating, None],
                                       polarization[saturating, None], np)
        secant[saturating], differential[saturating], energy[saturating] = terms
    for index, curve in enumerate(curves):
        rows = curve_index == index
        if rows.any():
            secant[rows], differential[rows], energy[rows] = tabulated_curve_terms(
                magnitude[rows], curve, np, None if scale is None else scale[rows, None])
    if (curve_index >= len(curves)).any():
        raise ValueError(f'constitutive_points: curve index beyond the {len(curves)} curves')
    safe = np.where(magnitude > 0.0, magnitude, 1.0)
    direction = flux / safe[..., None]
    extra = differential - secant
    tangent = np.empty(magnitude.shape + (6,))
    tangent[..., :3] = secant[..., None] + extra[..., None] * direction * direction
    tangent[..., 3] = extra * direction[..., 0] * direction[..., 1]
    tangent[..., 4] = extra * direction[..., 0] * direction[..., 2]
    tangent[..., 5] = extra * direction[..., 1] * direction[..., 2]
    return secant[..., None] * flux, tangent, energy


@dataclass(eq=False)
class TransientCoil3D:
    """Stranded coil on tetrahedra (coils3d edge drive T): axis index, turns, fill factor, host bool winding, T per
    ampere (Nedelec-1 edge dofs), its load int T . curl W per ampere (n_dofs,), drive 'current' (amplitude [A] x
    waveform), 'voltage' (amplitude [V] x waveform at the terminals) or 'circuit' (an external circuit); R_dc [Ohm];
    current / voltage / flux_linkage of the latest step (circuit_current: the last solved port current), all of the
    DRAWN winding; mirror_factor: 2 per model mirror plane the winding reaches (its images in series: a voltage drive
    belongs to the unfolded coil, terminal_voltage / _flux_linkage / _resistance unfold the drawn values); terminal:
    a 'window_face' computed path's (side, faces where n x T is free; coils_general3d.open_terminal), else None. A
    litz winding (winding_model 'litz', transient_homogenization): strands per turn, strand diameter [m], the band
    (f_min, f_max) [Hz] of its proximity fit and skin series, proximity_poles (0: the low-order model), the strand
    radius [m] and fill factor (from the mean cross-section at add_coil), the strand directions (k, 3) (unit curl T per
    winding element in flatnonzero order); per build the strand conductivity [S/m], the proximity
    TensorDispersiveRegion (proximity_error: max relative error of nu_r over the band) and the SkinLadder."""
    name: str
    axis_index: int
    turns: int
    fill_factor: float
    winding: np.ndarray
    per_ampere: np.ndarray
    load: np.ndarray
    drive: str
    amplitude: float
    waveform: Waveform
    resistance: float = math.nan
    circuit_current: complex = 0j
    current: float = 0.0
    voltage: float = 0.0
    flux_linkage: float = 0.0
    mirror_factor: float = 1.0
    terminal: tuple | None = None
    winding_model: str = 'uniform'
    strands: int = 1
    strand_diameter: float = 0.0
    litz_band: tuple = (DEFAULT_LITZ_F_MIN, DEFAULT_LITZ_F_MAX)
    proximity_poles: int = DEFAULT_PROXIMITY_POLES
    strand_radius: float = 0.0
    directions: np.ndarray = None
    strand_conductivity: float = math.nan
    proximity: object = None
    proximity_error: float = math.nan
    skin: object = None
    heat: float = 0.0   # its resistive loss [J] in the heat port's window
    loss_density: np.ndarray = None   # R_dc's integrand per winding element (_bind_coil_resistance)

    def prescribed(self, time) -> float:
        """The drive at `time` on the drawn winding (a voltage drive: the unfolded value / mirror_factor)."""
        value = self.amplitude * self.waveform(time)
        return value / self.mirror_factor if self.drive == 'voltage' else value

    @property
    def solved_current(self) -> float:
        return self.current

    @property
    def terminal_voltage(self) -> float:
        return self.mirror_factor * self.voltage

    @property
    def terminal_flux_linkage(self) -> float:
        return self.mirror_factor * self.flux_linkage

    @property
    def terminal_resistance(self) -> float:
        return self.mirror_factor * self.resistance

    @property
    def loss(self) -> float:
        """Resistive loss rate [W] of the drawn winding at the latest step (a litz winding: its strand ladder's)."""
        return self.resistance * self.current ** 2 if self.skin is None else self.skin.loss


@dataclass(eq=False)
class FieldFaces3D:
    """Applied tangential H(t) = field x waveform on outer faces (the faces of solver._face_group == its index that
    are still magnetic_field faces at the build): its load per unit waveform (n_dofs,), None before a build."""
    name: str
    field: np.ndarray
    waveform: Waveform
    load: np.ndarray = None

    def factor(self, time) -> float:
        return self.waveform(time)


@dataclass(eq=False)
class ExternalField3D:
    """Uniform applied flux density B(t) = field x waveform [T]: the build's lift A0 = field x (r - c) / 2 on the
    insulation-face dofs (n_dofs,), its coupling (K_linear + M_alpha - C) A0 (stiffness), M_sigma A0 (mass) and with
    the displacement current M_eps A0 (permittivity) per unit waveform; None before a build (and without). Beside an
    infinite-element layer (A0 about the layer centre): inner = A0 on the inner region's dofs (the layer reads A -
    inner: the reduced field), background = the load int_inner curl W . H0 (+ the inner natural faces' n x H0) + (K +
    M_alpha)_layer inner, applied = background - K_layer inner (its work enters
    input_energy); None without a layer. Beside a BEM exterior (no lift) background = applied = the load -int W . (n x
    H0) dS on its faces, exterior = the right-hand side C A0 of its rows and exterior_shift = the change of its unknowns
    that follows it at a fixed A (nonlinear models: the Newton start), per unit waveform."""
    name: str
    field: np.ndarray
    waveform: Waveform
    lift: np.ndarray = None
    stiffness: np.ndarray = None
    mass: np.ndarray = None
    permittivity: np.ndarray = None
    inner: np.ndarray = None
    background: np.ndarray = None
    applied: np.ndarray = None
    exterior: np.ndarray = None
    exterior_shift: np.ndarray = None


@dataclass(eq=False)
class HarmonicAnalysis3D:
    """The harmonic_analysis feature: period [s] (0 = the drives' common period, resolved at finalize into
    resolved_period), n_harmonics, n_periods per window, the element field (HARMONIC_FIELDS) and the order its
    harmonic_amplitude / _phase show, the steady-state tolerance and stop rule. Bound at finalize: field_sums
    (RunningHarmonics over the window elements), signals {name: RunningHarmonics} of the probes and device series,
    sources {name: ('probe', index) or ('scalar', key)}, units {name: unit}, steady (PeriodicSteadyState)."""
    name: str
    period: float
    n_harmonics: int
    n_periods: int
    field: str
    field_order: int
    tolerance: float
    stop_enabled: bool
    resolved_period: float = math.nan
    field_sums: RunningHarmonics = None
    signals: dict = None
    sources: dict = None
    units: dict = None
    steady: PeriodicSteadyState = None
    published: int = 0

    def change(self) -> float:
        """Largest window change over the field and the signals (NaN before two windows closed)."""
        changes = [self.field_sums.change, *(signal.change for signal in self.signals.values())]
        largest = max(changes)
        return largest if math.isfinite(largest) else math.nan

    def scalars(self) -> dict:
        """<name>_steady (1 / 0), <name>_steady_time [s] (NaN before) and <name>_change (NaN before two windows)."""
        return {f'{self.name}_steady': float(self.steady.reached), f'{self.name}_steady_time': self.steady.time,
                f'{self.name}_change': self.change()}

    def set_periodic(self, field_coefficients, signal_coefficients, closed_at, change) -> None:
        """The periodic_steady_state study's harmonics as the one closed window: field (n_harmonics + 1, solved
        elements) and {signal: (n_harmonics + 1,)} complex C_k of this recorder's orders (C_0 the mean, C_k the peak
        phasor), the window end closed_at [s] and `change` (the solve's relative residual) as every signal's window
        change; steady when it is <= the tolerance."""
        missing = set(self.signals) - set(signal_coefficients)
        if missing:
            raise ValueError(f"harmonic analysis '{self.name}': periodic harmonics miss the signals {sorted(missing)}")
        for accumulator, coefficients in ((self.field_sums, field_coefficients),
                                          *((signal, signal_coefficients[name])
                                            for name, signal in self.signals.items())):
            coefficients = np.asarray(coefficients, dtype=np.complex128)
            if coefficients.shape != (self.n_harmonics + 1,) + accumulator.shape:
                raise ValueError(f"harmonic analysis '{self.name}': periodic harmonics of shape {coefficients.shape}, "
                                 f'expected {(self.n_harmonics + 1,) + accumulator.shape}')
            accumulator.reset()
            accumulator.coefficients = coefficients.copy()
            accumulator.change = float(change)
            accumulator.closed_windows = 1
            accumulator.closed_at = float(closed_at)
        self.steady.reset()
        self.steady._seen = 1
        self.steady.reached = float(change) <= self.tolerance
        self.steady.time = float(closed_at) if self.steady.reached else math.nan

    def result(self) -> dict:
        """'xy' of the last closed window: x = orders 0..n_harmonics, series <signal>_amplitude (order 0: |dc|) and
        <signal>_phase [deg] (sine convention, absolute time), dc per signal, frequency [Hz] per order, period,
        t_start, t_end and the steady-state report; ValueError before the first window closed."""
        if self.field_sums.coefficients is None:
            raise ValueError(f"harmonic analysis '{self.name}': no whole window of {self.n_periods} period(s) of "
                             f'{self.resolved_period:.6g} s has closed yet (it starts at t = 0): run longer')
        series, units, dc = {}, {}, {}
        for name, signal in self.signals.items():
            constant, amplitudes, phases = signal.table()
            dc[name] = float(constant)
            series[f'{name}_amplitude'] = [abs(float(constant))] + [float(value) for value in amplitudes]
            series[f'{name}_phase'] = [0.0] + [float(value) for value in phases]
            units[f'{name}_amplitude'], units[f'{name}_phase'] = self.units[name], 'deg'
        orders = list(range(self.n_harmonics + 1))
        end = self.field_sums.closed_at
        return {'kind': 'xy', 'x': [float(order) for order in orders], 'x_label': 'harmonic order', 'x_unit': '1',
                'y_label': 'amplitude / phase', 'series': series, 'series_units': units, 'dc': dc,
                'frequency': [order / self.resolved_period for order in orders], 'period': self.resolved_period,
                't_start': end - self.resolved_period * self.n_periods, 't_end': end,
                'steady': self.steady.report()}


@dataclass(eq=False)
class SolidConductor3D:
    """Solid conductor with two terminal faces (window sides plus_face / minus_face; current I enters at plus, V = phi
    plus - phi minus): E = -dA/dt - V grad phi0 on its elements. Drive 'voltage' (amplitude [V] x waveform), 'current'
    (amplitude [A] x waveform: V a bordered unknown) or 'circuit'. Build data: elements, phi0 (Lagrange of the Nedelec
    degree), g = G phi0 (n_dofs), coupling c = M_sigma,k g, conductance G_c = g . c [S] of the drawn part. current /
    voltage: the DRAWN part's values of the latest step; current_factor / voltage_factor: 2 per even mirror plane it
    reaches (images in parallel) / per odd plane holding a terminal (in series): the drive values belong to the
    unfolded conductor, terminal_current / _voltage and resistance (DC) unfold."""
    name: str
    mask: np.ndarray
    plus_face: str
    minus_face: str
    drive: str
    amplitude: float
    waveform: Waveform
    elements: np.ndarray = None
    potential: np.ndarray = None
    gradient: np.ndarray = None
    coupling: np.ndarray = None
    conductance: float = math.nan
    circuit_current: complex = 0j
    current: float = 0.0
    voltage: float = 0.0
    current_factor: float = 1.0
    voltage_factor: float = 1.0

    def prescribed(self, time) -> float:
        """The drive at `time` on the drawn part: the unfolded voltage / voltage_factor or current / current_factor."""
        value = self.amplitude * self.waveform(time)
        return value / (self.voltage_factor if self.drive == 'voltage' else self.current_factor)

    @property
    def terminal_current(self) -> float:
        return self.current_factor * self.current

    @property
    def terminal_voltage(self) -> float:
        return self.voltage_factor * self.voltage

    @property
    def resistance(self) -> float:
        """DC resistance [Ohm] of the unfolded conductor."""
        return self.voltage_factor / (self.current_factor * self.conductance)


class MagneticTransientFEMPhysics3D(SubStepLoop, NedelecMagnetics3D):
    """Transient A on a fem.domain3d.TetrahedronDomain (window elements; insulation-face dofs held at 0 or the external
    fields' lift, untouched dofs at 0):
    BDF2 / backward Euler with a Newton loop per step on the saturating elements; the free unknowns (+ one border row
    per current- or circuit-driven solid conductor) factorised as one real symmetric system."""

    type_label = 'magnetic_fields_transient_3d'
    material_schema = dict(MAGNETIC_TRANSIENT_3D_SCHEMA)
    value_dtype = np.float64
    probe_components = TRANSIENT_3D_PROBE_COMPONENTS
    periodic_layers = True   # periodic ties beside an infinite-element layer (its stretch repeating across the cut)

    def __init__(self, domain, time_step: float, discretization: str = 'quadratic', time_scheme: str = 'bdf2',
                 gauge_regularization: float = DEFAULT_GAUGE, nonlinear_tolerance: float = 1e-8,
                 nonlinear_max_iterations: int = 30, host_solver=None, hysteresis_model: str = 'component',
                 adaptive_time_step: bool = False, time_tolerance: float = DEFAULT_TIME_TOLERANCE,
                 displacement: bool = False):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        # displacement_current: eps d2A/dt2 beside sigma dA/dt on the eddy axes (_bind_permittivity)
        self.displacement = bool(displacement)
        if hysteresis_model not in HYSTERESIS_MODELS:
            raise ValueError(f"hysteresis_model must be one of {', '.join(HYSTERESIS_MODELS)}, got "
                             f'{hysteresis_model!r}')
        self.hysteresis_model = hysteresis_model
        if discretization not in ORDERS:
            raise ValueError(f"discretization must be one of {', '.join(ORDERS)}, got {discretization!r}")
        if time_scheme not in BDF_SCHEMES:
            raise ValueError(f"time_scheme must be one of {', '.join(BDF_SCHEMES)}, got {time_scheme!r}")
        if not (math.isfinite(gauge_regularization) and gauge_regularization > 0.0):
            raise ValueError(f'{self.type_label}: gauge_regularization must be finite and > 0, got '
                             f'{gauge_regularization}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        self.time_step = float(time_step)
        self.time_scheme = time_scheme
        self.adaptive_time_step = bool(adaptive_time_step)   # error-controlled sub-steps (with a circuit only)
        self.time_tolerance = check_time_tolerance(self.type_label, time_tolerance)
        self.gauge_regularization = float(gauge_regularization)
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self._order_setting = ORDERS[discretization]
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver, real=True)
        self._operator_cache = OperatorCache(OPERATOR_CACHE_SIZE)   # c0 / dt -> _CachedOperator (linear model beside a
                                                                   # circuit, host)
        self._revision_count = 0   # operator revisions ever issued (never reset: a kept factor's revision stays unique)
        self.circuit = None
        self.finalize_warnings = []
        self.runtime_warnings = []   # (a dynamic moving conductor past max_peclet with stabilization: _check_peclet)
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Dof maps, outer faces (all insulation) and the rest state; clears faces, coils, conductors, curves and
        probes; assembly is deferred to finalize."""
        self._prepare_space(domain, self._order_setting)
        n_elements = self.window.size
        self._face_group = np.full(self.outer_faces.size, -1, dtype=np.int64)   # FieldFaces3D index per outer face
        self.boundaries = []
        self.conductors = []
        self.moving = []             # MovingConductor3D regions (motion3d)
        self._bh_curves = []         # (host element mask, BHCurve)
        self.external_fields = []    # ExternalField3D (superposed)
        self.bh_loops = []           # BHRecorder (element means of B and H per accepted step)
        self._probe_names = []       # feature name per probe (harmonic analysis signals), None when unnamed
        self._harmonics = None       # HarmonicAnalysis3D, None without
        self._harmonic_values = {}   # HARMONIC_FIELD_NAMES -> (n_elements,) host values once a window closed
        self._remanent = None        # (n, 3) nu B_r of the linear magnet elements, None without
        self._remanence_load = None  # (n_dofs,) int nu B_r . curl W, None without
        self._lift_rows = None       # insulation-face dofs holding the external fields' lift, None without
        self._lift_moves = False     # the dynamic moving conductor holds lift rows: its motion term acts on the lift
        self._step_lift = None       # (n_dofs,) lift of the step being solved, None without external fields
        self._last_force = None      # converged nonlinear internal force of the latest step (boundary work)
        self._mean_field = np.zeros((n_elements, 3))   # element mean of H [A/m] at the latest step
        self.values = np.zeros(self.dofs.n_dofs)   # A at self.time (full numbering)
        self._previous = None        # A one step earlier (BDF2 history), None before the second step
        self._dt_previous = None
        self._rate = np.zeros(self.dofs.n_dofs)    # dA/dt of the latest step
        # displacement current (_bind_permittivity; None without): R one step back (BDF2 history; None before the
        # first step), eps0 eps_dc (n, 3) on the eddy axes (0 elsewhere), its pattern data and CSR M_eps, M_eps rows of
        # the external fields' held lift (the boundary work)
        self._previous_rate = None
        self._permittivity_values = self._permittivity_data = self._permittivity_matrix = None
        self._lift_permittivity = None
        self.time = 0.0
        self.n_steps = 0
        self._steady_state = None    # periodic_fem3d.PeriodicSteadyState3D of a periodic_steady_state study, else None
        self._newton_iterations = 0
        self._energies = dict.fromkeys(ENERGY_NAMES, 0.0)
        self._loss_energy = np.zeros(n_elements)
        self._loss_time = 0.0
        self._coil_current_density = np.zeros((n_elements, 3))
        self._element_values = {name: np.zeros(n_elements) for name in TRANSIENT_3D_FIELD_NAMES}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in TRANSIENT_3D_FIELD_NAMES}
        self._lorentz = np.zeros((n_elements, 3))   # element mean of J x B [N/m^3] at the latest step
        self._lorentz_totals = {}    # body name -> (int J x B dV, int r x (J x B) dV) of the latest step (drawn bodies)
        self._hysteresis = None      # HysteresisPoints3D of the ja_ms > 0 elements (kept over rebuilds), None without
        self._ja_initial = None      # (rows, 3) initial JA magnetisation M0 [A/m] of its rows, None without
        self._magnet = None          # magnet_law.MagnetLaw of the nonlinear magnets (rows: element x rule point)
        self._magnet_elements = np.zeros(0, dtype=np.int64)
        self._magnet_index = np.full(n_elements, -1, dtype=np.int64)   # position in _magnet_elements, else -1
        self._magnet_points = 1      # law rows per magnet element (the Newton rule's points)
        self._velocity_data = None   # pattern data of the motion term C (motion3d), None without moving conductors
        self._upwind_data = self._upwind_matrix = None   # the streamline term (motion3d.streamline_blocks), else None
        self._motion_parts = []      # per moving region [C data (dynamic: at 1 rad/s), streamline data or None]
        self._peclet_warned = set()  # streamline regions already warned past max_peclet
        self._host_dirty = True
        self._built = False
        self._matrix = None          # the reduced (bordered) operator of the factor, without a BEM exterior's rows
        self._extended = None        # it with them (_factor_solve), while a solve of its revision needs the matrix
        self._operator_key = None    # c0 / dt of the constant part
        self._operator_revision = 0
        self._drop_operator_cache()
        self._voltage_responses = None   # (revision, responses, impedance) of the voltage-driven coils
        self._step_context = None    # (c0 / dt, dt, history) of the step being solved
        self._stage = None           # the circuit's StageCoefficients of the step being solved (None without circuit)
        self._voltage_drive = None   # (voltage coils,) V(t) + load . history / dt - s load . lift of that step
        self._voltage_coils = []     # coils with drive 'voltage' (the build's order: circuit_solve's extra rows)
        self._controller = None      # StepController of the sub-steps beside a circuit (None: made at the next step)
        self._numpy_points = 0       # rule points the numpy post-processing did (transient_points3d.step_kernels)
        self._layer_curl = None      # infinite-element layer: its mapped curl matrix (CSR) of the last build
        self._layer_gauge = None     # its mapped gauge mass (CSR) beside external fields (their background load)
        self._layer_lift = None      # external fields beside the layer: sum_k f_k(t) inner_k at the committed time
                                     # (n_dofs,; the layer shows A - it), None without
        self._surfaces = None        # TransientSurfaces of the surface terms (kept over rebuilds: branch states), None
        self._surface_group = 0      # pattern group of the first surface term (after the nonlinear chunks)
        self._surface_heated = None  # (unique heated elements, their volumes [m^3]) of the surface heat, None without
        self._surface_excluded = None   # host bool impedance-conductor elements (left out of the solve), None without
        self._sliding = None         # SlidingInterface3D (sliding3d; linear_sliding3d's movers too), None without
        self._slide_slot = None      # its tie pattern position of the current reduction
        self._slide_reductions = {}  # slot -> MasterSlaveReduction (all kept with cache_factors, else the current one)
        # int64 surface dofs (originals, then their copies) and their rows of K_linear + M_alpha (CSR)
        self._slide_rows = None
        self._slide_matrix = None
        self._slide_bodies = ()      # Lorentz body indices inside the rotor (their totals turned to the lab)
        self._slide_reaction = None  # tie reaction on the surface dofs at the committed step (the trapezoid work)
        self._slide_pending = None   # (mesh position, angle [rad], speed [rad/s]; dynamic: + TravelStep or None) of
                                     # the step being solved
        self._slide_per_step = 0     # segments per step of a prescribed rotor
        self._slide_distinct = 0     # rotor positions a run visits (_bind_sliding)
        self._slide_scale = None     # scale_key(c0 / dt) of the steps between restarts (_recurring_operator)
        self._spin_pending = None    # step-end speed [rad/s; a translation m/s] of the dynamic moving conductor of the
                                     # step being solved
        self._motion_iterations = 0  # field solves of the dynamic rotors' motion loops (work counter)
        self.step_recorders = []     # objects with record(solver) / clear(): machine_outputs.MachineOutputs
        # laminated cores (add_lamination) and litz windings (add_coil winding 'litz'), transient_homogenization: the
        # lamination features, the TensorDispersiveRegions of the build (curve index DISPERSIVE, kept over rebuilds:
        # branch states), the laminated window elements (no eddy current: the sheets' own is in the series), the
        # step's load int curl W . offset dV (None outside a step) and the regions' rule degree (exact for the curl
        # products: 1 point on degree 1, 4 on degree 2)
        self.laminations = []
        self._dispersive = []
        self._laminated = np.zeros(n_elements, dtype=bool)
        self._dispersive_mask = np.zeros(n_elements, dtype=bool)
        self._dispersive_load = None
        self._region_degree = max(1, 2 * (self.order - 1))
        # core_loss features (add_core_loss): the regions (empty without), the window accumulator of their elements
        # (TimeDomainCoreLoss, built at the build and kept across rebuilds; None without) and the elements' volumes x
        # window_mirror_factor (its weights)
        self._core_losses = CoreLossSet(n_elements, self._label())
        self._core_time = None
        self._core_weights = None

    def finalize(self) -> None:
        """Validate the drives against the circuit, build the operator data (bad inputs fail before the first step);
        warns on slivers, on litz proximity models whose error over their band exceeds FIT_TOLERANCE and on adaptive
        steps without an external circuit (fixed steps then, check_step_control)."""
        unbound = [item.name for item in (*self.coils, *self.conductors)
                   if item.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(item))]
        if unbound:
            raise ValueError(f"{self._label()}: {', '.join(unbound)} have drive 'circuit' but no external_circuit "
                             'feature names them')
        check_step_control(self, needs_circuit=True)
        self._check_mirror_face_kinds()
        if (self._sliding is not None and self.circuit is not None and self.adaptive_time_step
                and self._sliding.turning):
            raise ValueError(f"{self._label()}: sliding interface '{self._sliding.name}': adaptive_time_step beside an "
                             f'external circuit is refused: {self._sliding.whole_steps_reason}; switch it off and '
                             'choose time_step for the circuit')
        self.runtime_warnings = []
        self._build()
        self._bind_harmonics()
        self.finalize_warnings = list(sliver_warnings(self.domain.mesh)) + self.runtime_warnings
        self.runtime_warnings = []
        self.finalize_warnings += [
            f"{self._label()}: litz coil '{coil.name}': the {'low-order' if not coil.proximity_poles else 'fitted'} "
            f'proximity model deviates by up to {100.0 * coil.proximity_error:.2g} % from the exact bundle reluctivity '
            f'over {coil.litz_band[0]:g} .. {coil.litz_band[1]:g} Hz (on its dispersive part; above '
            f'{100.0 * FIT_TOLERANCE:g} %): ' + ('the strands are not thin against the skin depth there: set '
                                                 'proximity_poles' if not coil.proximity_poles else
                                                 'raise proximity_poles or narrow the band')
            for coil in self.coils if coil.winding_model == 'litz' and not coil.proximity_error <= FIT_TOLERANCE]
        condition, shortest = self._gauge_conditioning
        rounding = EPSILON * condition
        if self._nonlinear.size and rounding > GAUGE_ROUNDING_WARNING:
            self.finalize_warnings.append(
                f'{self._label()}: gauge_regularization {self.gauge_regularization:g} leaves the step operator a '
                f'condition of ~{condition:.2g} (largest initial mu_r x (order x window diagonal / shortest edge '
                f'{shortest:.3g} m)^2 / gauge), so each solve has a relative round-off of ~{rounding:.2g} and Newton '
                f'can stall above its tolerance; raise gauge_regularization to about '
                f'{self.gauge_regularization * rounding / GAUGE_ROUNDING_TARGET:.1g}')

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & set(JA_PARAMETERS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: Jiles-Atherton parameters cannot change during a run (the '
                                 'hysteresis state would lose its meaning)')
            self._hysteresis = None   # rebuilt from the new arrays (demagnetised) at the next build
            self._host_dirty = True
        if names & set(JA_INITIAL_3D_ARRAYS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: the initial Jiles-Atherton magnetisation cannot change during a '
                                 'run')
            self._hysteresis = None   # rebuilt and magnetised from the new arrays at the next build
            self._host_dirty = True
        if names & (PERMEABILITY_3D_ARRAYS | CONDUCTIVITY_3D_ARRAYS
                    | {SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY, *REMANENCE_3D_ARRAYS} | set(MAGNET_ARRAYS)):
            self._host_dirty = True   # a magnet parameter change (temperature) keeps the caps
        if self.displacement and names & set(PERMITTIVITY_3D_ARRAYS):
            self._host_dirty = True   # M_eps (the rate state keeps its meaning)

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0 (A, history, energies, loss window, circuit) and
        clear the probe series, the B-H loops and the harmonic analysis (seeded again at rest)."""
        for probe, _element, _reference in self.probes:
            probe.clear()
        for loop in self.bh_loops:
            loop.clear()
        for recorder in self.step_recorders:
            recorder.clear()
        self._mean_field[...] = 0.0
        self._last_force = None
        self.values = np.zeros(self.dofs.n_dofs)
        self._previous = None
        self._dt_previous = None
        self._rate = np.zeros(self.dofs.n_dofs)
        self._previous_rate = None
        if self._exterior is not None and self._exterior.block is not None:
            self._exterior.reset()
        self.time = 0.0
        self.n_steps = 0
        self._energies = dict.fromkeys(ENERGY_NAMES, 0.0)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        self._coil_current_density[...] = 0.0
        self._element_values = {name: np.zeros(self.window.size) for name in TRANSIENT_3D_FIELD_NAMES}
        for name in TRANSIENT_3D_FIELD_NAMES:
            self._state[name][...] = 0.0
        self._lorentz[...] = 0.0
        self._lorentz_totals = {}
        if self._layer_lift is not None:
            self._layer_lift = np.zeros(self.dofs.n_dofs)
        if self._hysteresis is not None:
            self._hysteresis.reset()
            self._magnetize_hysteresis()
        if self._magnet is not None:
            self._magnet.reset()
        if self._surfaces is not None:
            self._surfaces.reset()
        for region in self._dispersive:
            region.reset()
        self._dispersive_load = None
        if self._core_time is not None:   # windows from B at rest (A = 0), densities and totals 0
            self._core_time.reset(np.zeros((self._core_time.items.size, 3)))
        for coil in self.coils:
            coil.current = coil.voltage = coil.flux_linkage = coil.heat = 0.0
            coil.circuit_current = 0j
            if coil.skin is not None:
                coil.skin.reset()
        for conductor in self.conductors:
            conductor.current = conductor.voltage = 0.0
            conductor.circuit_current = 0j
        for region in self.moving:
            region.power = region.work = 0.0
            if region.mechanics is not None:
                region.mechanics.clear()
                self._sync_spin(region)
        if self._sliding is not None:
            self._sliding.reset()
            self._slide_reaction = None
        if self.circuit is not None:
            self.circuit.reset()
        self._controller = None
        self._steady_state = None
        if self._harmonics is not None and self._harmonics.sources is not None:
            self._seed_harmonics()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Advance over [t, t + dt] (fields, probes and terminal values belong to t + dt): one BDF2 / backward-Euler
        step, or with an external circuit the sub-steps of _sub_steps; dt None / inf: only a probe sample at t
        (end-of-run flush). Probes and the harmonic analysis sample once per call, the B-H loops, energies, loss
        window and the circuit's history once per (sub-)step."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt):
            self._record_probes(t)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a step needs dt > 0, got {dt}')
        if self._steady_state is not None:
            raise ValueError(f'{self._label()}: a time step after a periodic steady-state solve (its state is no '
                             'time-step history): reset the solver first')
        end = t + float(dt)
        if self.circuit is None:
            dt_previous = None if self._previous is None else bdf_history(float(dt), self._dt_previous)
            self._accept(self._attempt(end, float(dt), dt_previous))   # (a dynamic rotor's loop: inside _attempt)
        else:
            self._sub_steps(t, end)
        probe_values = self._record_probes(end)
        if self._harmonics is not None:
            self._feed_harmonics(end, probe_values)

    def _circuit_items(self) -> list:
        """The circuit-driven coils and conductors in the circuit's port order (netlist X order)."""
        items = {item.name: item for item in (*self.coils, *self.conductors) if item.drive == 'circuit'}
        return [items[name] for name in self.circuit.system.port_names]

    def _step_controller(self, t) -> StepController:
        """The kept StepController when it stands at t, else a new one (sub_steps.start_controller: backward Euler
        first, adaptive on the dt ladder time_step / 2^k so _constant_operator's kept factors recur, from the
        committed circuit time), the port projections of the reset state handed to the circuit before its first step
        (coils: load . A on the free dofs; conductors 0, their flux scale is 0)."""
        if controller_at(self._controller, t):
            return self._controller
        circuit = self.circuit
        controller = start_controller(t, circuit, self.time_scheme, self.time_step, self.adaptive_time_step,
                                      self._label())
        if self._sliding is not None and self._sliding.turning and circuit.system.step_limit < self.time_step * (
                1.0 - 1e-9):
            raise ValueError(f"{self._label()}: sliding interface '{self._sliding.name}': the transmission lines of "
                             f'the external circuit need steps of at most {circuit.system.step_limit:.4g} s, but '
                             f'beside the {self._sliding.moving_body} it takes whole time_steps only: '
                             f'{self._sliding.whole_steps_reason}')
        if not circuit.history and not circuit.system.pending:
            if self._host_dirty:
                self._build()   # the projections need the free dofs
            free = self._free
            circuit.set_port_start([0.0 if isinstance(item, SolidConductor3D)
                                    else float(item.load[free] @ self.values[free]) for item in self._circuit_items()])
        self._controller = controller
        return controller

    def _sub_steps(self, t, t_end) -> None:
        """Sub-steps from t to t_end with the external circuit (core.sub_steps.SubStepLoop, as
        magnetic_fields_transient's _circuit_steps): adaptive steps judged on FieldCircuit.step_error (rtol =
        time_tolerance; the port flux linkages of the coils, m load . A, the conductors' ports weighed 0: their
        projection V dt / c0 is no state); the first step from the initial state is accepted unjudged and, adaptive,
        followed by a restart."""
        self._run_sub_steps(self._step_controller(t), t_end)

    def _sub_step_breakpoints(self, start, t_end):
        """The circuit's corners in (start, t_end]. Beside a turning sliding rotor (prescribed or dynamic) only whole
        time_steps from `start` are taken (sliding3d header): a corner inside one is refused (core.model_check),
        overridden it moves to that step's end (backward Euler after it; the sources are read at the step end)."""
        corners = super()._sub_step_breakpoints(start, t_end)
        sliding = self._sliding
        if sliding is None or not sliding.turning or not corners.size:
            return corners
        tolerance = LAND_FRACTION * max(abs(start), abs(t_end))   # the loop's landing tolerance (t_end includes it)
        steps = (corners - start) / self.time_step
        inside = ((corners < t_end - 2.0 * tolerance)
                  & (np.abs(steps - np.round(steps)) * self.time_step > tolerance))
        if not inside.any():
            return corners
        sliding.between_positions('the external circuit has a source or switch corner', float(corners[inside][0]),
                                  self._label(), model_check_of(self.domain))
        return np.where(inside, np.minimum(start + np.ceil(steps) * self.time_step, t_end), corners)

    def _sub_step_event(self):
        """The circuit's switching event; beside a turning sliding rotor one inside the step is refused, overridden
        None (a voltage-controlled switch flips at the step end)."""
        event = super()._sub_step_event()
        sliding = self._sliding
        if event is None or event.at != 'inside' or sliding is None or not sliding.turning:
            return event
        sliding.between_positions(f"the external circuit's switch {', '.join(event.switches)} crosses its threshold",
                                  event.time, self._label(), model_check_of(self.domain))
        return None

    def _sub_step_unjudged(self) -> bool:
        return not self.circuit.history

    def _sub_step_error(self, attempt, previous, order) -> float:
        flux_scales = [0.0 if isinstance(item, SolidConductor3D) else item.mirror_factor
                       for item in self._circuit_items()]
        return self.circuit.step_error(rtol=self.time_tolerance, flux_scales=flux_scales)

    def _sub_step_begin(self):
        return self._committed_currents

    def _sub_step_failed(self, token) -> None:
        """Port currents back to the committed ones; beside a turning sliding rotor the failure is final (no shorter
        steps: SlidingInterface3D.whole_steps_reason)."""
        self._release_step(token)
        if self._sliding is not None and self._sliding.turning:
            failure = sys.exc_info()[1]
            self.circuit.discard()
            raise RuntimeError(f"{self._label()}: sliding interface '{self._sliding.name}': a time step beside the "
                               f'external circuit failed and is not retaken shorter '
                               f'({self._sliding.whole_steps_reason}): {failure}')

    variable_time_step = True

    def time_step_refusal(self) -> str:
        if self._sliding is None:
            return ''
        return (f"sliding interface '{self._sliding.name}' moves by whole mesh positions per time_step, and the kept "
                'operators belong to it')

    def set_time_step(self, time_step) -> None:
        change_time_step(self, time_step)

    def dt_limit(self) -> float:
        return self.time_step

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def take_loss_power(self, out, windings=False) -> bool:
        """Heat-coupling port (magnetic_transient_3d_heat_loss): write the mean ohmic loss density plus the hysteretic
        work rate (trapezoid int H . dB per step on the ja_ms elements: the loop loss over whole cycles) plus the
        surface terms' loss (per face into the elements beside it: an impedance conductor's own element, the solved
        element beside an outer face, half into each side of an interior sheet; over the element volume) plus the
        laminated cores' sheet eddy-current and the litz windings' proximity loss, with windings also the resistive
        loss of the stranded coils (R_dc I^2, a litz winding with its skin effect; spread as J^2 / sigma_dc) [W/m^3] per
        element since the last call into out ((n_elements,) on the backend), then restart the window; False (out
        untouched) when no step ran since. Each call restarts the window: one reader per physics."""
        if not self._loss_time > 0.0:
            return False
        out[...] = self.xp.asarray(self._loss_energy / self._loss_time, dtype=DTYPE)
        for coil in self.coils:
            if windings and coil.heat > 0.0:   # so R_dc > 0
                add_to_cells(out, np.flatnonzero(coil.winding),
                             coil.heat / (self._loss_time * coil.resistance) * coil.loss_density)
            coil.heat = 0.0
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def renderer(self):
        """LagrangeSampleRenderer with this instance's harmonic field units and parities (those of the analysed field:
        B / H axial, J polar; the phase in rad as 'phase_<kind>'; unset without a harmonic analysis)."""
        infos = dict(MAGNETIC_TRANSIENT_3D_FIELD_INFOS)
        if self._harmonics is not None:
            field = self._harmonics.field
            kind = f"{'polar' if field[0] == 'J' else 'axial'}_{field[-1]}"
            unit = 'A/m' if field[0] == 'H' else infos[field].unit
            infos['harmonic_dc'] = replace(infos['harmonic_dc'], parity=kind, unit=unit)
            infos['harmonic_amplitude'] = replace(infos['harmonic_amplitude'], unit=unit)
            infos['harmonic_phase'] = replace(infos['harmonic_phase'], parity=f'phase_{kind}')
        return LagrangeSampleRenderer(self, 'magnetic', infos, lambda: f't = {self.time:.4g} s, step {self.n_steps}')

    def lagrange_field(self, component) -> tuple:
        """NedelecMagnetics3D.lagrange_field plus the harmonic fields (NaN without a harmonic_analysis feature and
        before its first whole window)."""
        if component in HARMONIC_FIELD_NAMES:
            values = self._harmonic_values.get(component)
            return self.element_map, (np.full(self.window.size, math.nan) if values is None else values)
        return super().lagrange_field(component)

    def steady_state_stop(self):
        """SteadyStateStopSolver: None without a harmonic analysis or with its stop rule off, else whether its periodic
        steady state is reached."""
        if self._harmonics is None or not self._harmonics.stop_enabled:
            return None
        return bool(self._harmonics.steady.stop)

    def magnetic_stress_fields(self) -> tuple:
        """((B_x, B_y, B_z) [T], (H_x, H_y, H_z) [A/m]) float32 element means (n_elements,) of the latest step."""
        xp = self.xp
        flux = tuple(xp.asarray(self._element_values[f'B_{axis}'], dtype=DTYPE) for axis in AXES)
        return flux, tuple(xp.asarray(self._mean_field[:, axis], dtype=DTYPE) for axis in range(3))

    def host_stress_fields(self) -> tuple:
        """magnetic_stress_fields as host float64 views (n_elements,) of the latest step, read only (the force totals
        gather a body's surface elements: no device copy of the whole field)."""
        return (tuple(self._element_values[f'B_{axis}'] for axis in AXES),
                tuple(self._mean_field[:, axis] for axis in range(3)))

    def rotor_frame(self):
        """None without a sliding interface, else (host bool per element: the rotor (its fields in the rotor frame),
        to_lab(force, moment) at the committed position, the interface name) for force totals."""
        if self._sliding is None:
            return None
        return (np.asarray(self._sliding.mask, dtype=bool) & self.window, self._sliding.to_lab, self._sliding.name)

    # --- properties and records ------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self.n_steps

    @property
    def host_factor_bytes(self):
        return self._factor.factor_bytes

    @property
    def core_losses(self) -> CoreLossSet:
        """The core_loss regions (core_loss.CoreLossSet; empty, no regions, without a core_loss feature): each
        region's totals [W] of its latest closed window, unfolded over the mirror planes (0 before the first)."""
        return self._core_losses

    def scalars(self) -> dict:
        """energy [J] (int w dV of the single-valued materials plus the thin gaps' (1/2) a^T K a at the latest step),
        eddy_loss [W] (ohmic loss int sigma |E|^2 dV of eddy currents and solid conductors at the latest step),
        eddy_energy [J] (cumulative, eddy_loss x dt per step), hysteresis_energy [J] (cumulative trapezoid int H . dB
        over the hysteretic elements), the mechanical_power [W] (int v . (J x B) dV over the moving conductors at the
        latest step: the field's work rate on them) and mechanical_energy [J] (its cumulative dt sum), the bookkeeping
        input_energy, numerical_dissipation and energy_balance_error = input - energy - hysteresis - eddy - mechanical -
        numerical [J] (_bookkeeping), the _energies entries x the window mirror factor (2 per model mirror plane; 1
        without), per coil <coil>_current / _voltage / _flux_linkage, per solid conductor <conductor>_current / _voltage
        (the unfolded terminal values), per moving conductor <region>_power [W] (with its joined mirror images) and, for
        a rotation, <region>_axis_torque [N m] (about its axis); with a harmonic analysis <feature>_steady (1 / 0),
        <feature>_steady_time [s] (NaN before) and <feature>_change (NaN before two windows); per thin layer / impedance
        boundary <feature>_loss [W] (its loss rate at the latest step, unfolded) and with them surface_loss_energy [J]
        (their cumulative loss, a term of the balance; their stored energy joins energy); per laminated core
        <feature>_loss [W] (sheet eddy currents) and per litz coil <coil>_proximity_loss and <coil>_ohmic_loss [W] (R_dc
        and skin effect: its strand ladder, the unfolded winding) of the latest step, with homogenized_loss_energy [J]
        (the cores' and proximity losses summed over time, a term of the balance); with displacement_current
        electric_energy [J] (the stored (1/2) int eps |dA/dt|^2 dV, a term of the balance); per core_loss <feature>_loss
        [W] (its latest closed window, unfolded; 0 before the first); {} before a step. After a periodic steady-state
        solve the period means and per-period energies of PeriodicSteadyState3D.scalars."""
        if self._steady_state is not None:
            return self._steady_state.scalars()
        if self.n_steps == 0:
            return {}
        factor = self.window_mirror_factor
        values = {key: factor * value for key, value in self._energies.items()}
        if self._surfaces is None:
            values.pop('surface_loss_energy')
        else:
            for term in self._surface_terms:
                values[f'{term.name}_loss'] = factor * self._surfaces.feature_values(term)[0]
        if not self._dispersive:
            values.pop('homogenized_loss_energy')
        if not self.coils:
            values.pop('winding_loss')
            values.pop('winding_energy')
        if not self.displacement:
            values.pop('electric_energy')
        values['energy_balance_error'] = (values['input_energy'] - values['energy'] - values['hysteresis_energy']
                                          - values['eddy_energy'] - values['mechanical_energy']
                                          - values['numerical_dissipation'] - values.get('surface_loss_energy', 0.0)
                                          - values.get('homogenized_loss_energy', 0.0)
                                          - values.get('electric_energy', 0.0))
        for core in self.laminations:
            values[f'{core.name}_loss'] = factor * core.region.loss
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})   # unfolded
        for coil in self.coils:
            if coil.winding_model == 'litz':
                values[f'{coil.name}_proximity_loss'] = factor * coil.proximity.loss
                values[f'{coil.name}_ohmic_loss'] = coil.mirror_factor * coil.skin.loss
        values.update(self.lorentz_scalars())
        values.update(self._motion_scalars())
        sliding = self._sliding
        if sliding is not None:
            values.update({f'{sliding.name}_{key}': value for key, value in sliding.scalars(factor).items()})
        for coil in self.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in self.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.terminal_voltage})
        if self._harmonics is not None:
            values.update(self._harmonics.scalars())
        return values

    def field_energy(self) -> float:
        return self.window_mirror_factor * self._energies['energy']

    def gap_results(self, gap) -> dict:
        """energy [J] ((1/2) a^T K a of the gap term at the latest step, unfolded: x window_mirror_factor; part of the
        energy scalar) and mean_B_n [T] (area mean of |B_n| over the gap faces) of a thin gap."""
        if self.n_steps == 0:
            raise RuntimeError(f"{self._label()}: thin gap '{gap.name}' needs a time step first")
        local = self._gap_local[next(index for index, item in enumerate(self.gaps) if item is gap)]
        return {'energy': self.window_mirror_factor * 0.5 * gap.quadratic(local, self.values),
                'mean_B_n': gap.mean_normal_flux(self.dofs, self.values)}

    def lorentz_force_density(self) -> tuple:
        """(f_x, f_y, f_z) [N/m^3] (n_elements,) float32 on the backend: element means of J x B at the latest step (J
        = coil + sigma E, rule-point products; 0 outside the window and before a step): the LorentzForceSolver
        hook."""
        xp = self.xp
        return tuple(xp.asarray(self._lorentz[:, axis], dtype=DTYPE) for axis in range(3))

    def lorentz_scalars(self) -> dict:
        """<body>_force_x / _y / _z [N] and _torque_x / _y / _z [N m] (about the model origin) of each coil, solid
        conductor and of the whole window ('lorentz') at the latest step: int J x B dV and int r x (J x B) dV, unfolded
        over the model mirror planes the body reaches (core.body_totals; none without mirror planes)."""
        mirror = getattr(self, 'mirror_faces', {}) or {}
        window = self.domain.mesh.window
        values = {}
        for name, (force, moment) in self._lorentz_totals.items():
            planes = reached_planes(mirror, self._body_touched(name), window) if mirror else []
            values.update(totals_scalars(name, *unfold_totals(force, moment, planes)))
        return values

    def _motion_scalars(self) -> dict:
        """<region>_power (x 2 per model mirror plane the region reaches: its joined images move with it) and, for a
        rotation, <region>_axis_torque of the unfolded Lorentz totals about the axis; a dynamic region also its
        _speed [rpm], _angle [deg] (from 0 at rest) (a translation: _force [N] along its direction, unfolded, _speed
        [m/s], _position [m]) and the mechanical side of the field's work on it (whole region): _kinetic_energy,
        _friction_energy, _load_energy, _motion_dissipation (RigidRotor.rest). Beside periodic / sector conditions a
        dynamic region's power, torque / force and rest count its joined copies too (region.copies: the load its
        equation of motion takes), a prescribed one's stay those of the drawn window (copies 1)."""
        mirror = getattr(self, 'mirror_faces', {}) or {}
        window = self.domain.mesh.window
        values = {}
        for region in self.moving:
            planes = reached_planes(mirror, self._body_touched(region.name), window) if mirror else []
            factor = 2.0 ** len(planes) * region.copies
            values[f'{region.name}_power'] = factor * region.power
            mechanics = region.mechanics
            if region.name in self._lorentz_totals and (region.motion == 'rotation' or mechanics is not None):
                force, moment = unfold_totals(*self._lorentz_totals[region.name], planes)
                if region.motion == 'rotation':
                    values[f'{region.name}_axis_torque'] = region.copies * region.axis_torque(force, moment)
                else:
                    values[f'{region.name}_force'] = region.copies * float(region.direction @ force)
            if mechanics is not None:
                place = (('angle', math.degrees(mechanics.theta)) if region.motion == 'rotation'
                         else ('position', mechanics.theta))
                values.update({f'{region.name}_speed': mechanics.omega / region.speed_unit,
                               f'{region.name}_{place[0]}': place[1],
                               f'{region.name}_kinetic_energy': mechanics.kinetic_energy,
                               f'{region.name}_friction_energy': mechanics.friction_energy,
                               f'{region.name}_load_energy': mechanics.load_energy,
                               f'{region.name}_motion_dissipation': mechanics.rest(factor * region.work)})
        return values

    def _body_touched(self, name) -> set:
        """Window sides an element of body `name` (a coil, a conductor, a moving region, 'lorentz' = the window) has a
        face on."""
        if name == 'lorentz':
            return self._touched_sides(self.window)
        item = next(item for item in (*self.coils, *self.conductors, *self.moving) if item.name == name)
        return self._touched_sides(item.winding if isinstance(item, TransientCoil3D) else item.mask)

    def _touched_sides(self, mask) -> set:
        """Window sides an element of a bool window mask has a face on."""
        return touched_sides(self.domain.mesh, self._side_faces, mask)

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations}
        if self._motion_iterations:   # field solves of the dynamic rotors' motion loops
            counters['motion_iterations'] = self._motion_iterations
        if self._controller is not None:   # circuit sub-steps since the controller started (a restore restarts it)
            counters.update({f'sub_step_{name}': value for name, value in self._controller.counters().items()})
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        if self._steady_state is not None:
            counters.update(self._steady_state.work_counters())
        return counters

    def solve_periodic_steady_state(self, options):
        """PeriodicSteadyStateSolver (the periodic_steady_state study): the periodic steady state of the drives by
        harmonic balance (periodic_fem3d.PeriodicSteadyState3D; options: its keyword arguments,
        periodic_fem.PERIODIC_OPTIONS) from rest, but nonlinear magnets keep the demagnetisation of earlier solves and
        steps (reset_records makes them virgin) and leave with that of the solved cycle; -> its PeriodicOutcome (one
        label per stored sample of the period). ValueError for what it does not solve (periodic_scope3d)."""
        from .periodic_fem3d import PeriodicSteadyState3D   # lazy: only the periodic study needs it
        magnet = self._magnet
        caps = None if magnet is None else magnet.cap
        self.reset_records()
        if self._host_dirty:
            self._build()
        if magnet is not None and self._magnet is magnet:   # (a changed magnet element set starts virgin)
            magnet.cap = caps
        self._steady_state = PeriodicSteadyState3D(self, **options)
        try:
            return self._steady_state.solve()
        except Exception:
            self._steady_state = None
            raise

    def select_periodic_sample(self, number) -> None:
        """Show sample `number` (1..n_samples) of the solved period: fields, coil values, a probe sample."""
        if self._steady_state is None:
            raise ValueError(f'{self._label()}: select_periodic_sample before solve_periodic_steady_state')
        self._steady_state.select_sample(number)

    def solve_summary(self):
        if self._steady_state is not None and self._steady_state.results is not None:
            return (f'{self.host_solver.back_end} Nedelec degree {self.order} tetrahedra: '
                    f'{self._steady_state.summary()}')
        if self._matrix is None:
            return None
        solver = self.host_solver
        exterior = '' if self._exterior is None else f' (+ {self._exterior.n_rows:,} exterior rows, dense)'
        return (f'{solver.back_end} Nedelec degree {self.order} tetrahedra ({self.time_scheme}), '
                f'{self._matrix.shape[0]:,} unknowns{exterior}, {self.n_steps} steps, {self._newton_iterations} Newton '
                f'iterations, {solver.n_factorizations} factorisations')

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_boundary(self, faces, kind, field=(0.0, 0.0, 0.0), waveform='constant', frequency=0.0, phase=0.0,
                     name='magnetic_field') -> None:
        """Condition on outer window faces (mesh face indices; a later call wins shared faces): 'insulation',
        'perfect_magnetic_conductor' or 'magnetic_field' (n x H = n x field f(t), field the H amplitude [A/m] (3,), f
        the waveform: a waveforms.Waveform, or 'sine' / 'constant' with frequency [Hz] and phase [deg])."""
        positions = self._face_positions(faces, kind)
        self._refuse_periodic_positions(positions)
        self._refuse_exterior_positions(positions, kind)
        self._face_kind[positions] = ('insulation', 'perfect_magnetic_conductor', 'magnetic_field').index(kind)
        self._face_group[positions] = -1
        if kind == 'magnetic_field':
            field = np.asarray(field, dtype=np.float64).reshape(3)
            if not np.isfinite(field).all():
                raise ValueError(f'{self._label()}: the applied H must be finite, got {field}')
            self._face_group[positions] = len(self.boundaries)
            self.boundaries.append(FieldFaces3D(name, field, as_waveform(waveform, frequency, phase)))
        self._host_dirty = True

    def add_periodic_condition(self, condition) -> None:
        """NedelecMagnetics3D.add_periodic_condition (before coils and conductors; beside an infinite-element layer its
        stretch must repeat across the cut): the step operator, loads, ports and Newton state run on the class roots
        (x_free = P y). Refused beside external fields (a uniform field is no periodic image of itself); a moving
        conductor reaching a cut is checked at the build (motion3d)."""
        if self.external_fields:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} cannot join the external fields "
                             f"{', '.join(item.name for item in self.external_fields)} (they hold the cut faces; a "
                             'uniform field is no periodic image of itself)')
        super().add_periodic_condition(condition)

    def add_coil(self, name, mask, axis, turns, amplitude=1.0, waveform='constant', frequency=0.0, phase=0.0,
                 fill_factor=1.0, drive='current', path=None, winding='uniform', strands=1, strand_diameter=0.0,
                 litz_f_min=DEFAULT_LITZ_F_MIN, litz_f_max=DEFAULT_LITZ_F_MAX,
                 proximity_poles=DEFAULT_PROXIMITY_POLES) -> TransientCoil3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding elements (closed around a hole in every
        section normal to the axis, coils3d): J = turns I curl(T per ampere), no eddy current in the winding; drive
        'current' (I = amplitude f(t)), 'voltage' (terminal V = amplitude f(t), V = R_dc I + d(flux linkage)/dt) or
        'circuit'; waveform as set_boundary. winding 'litz' (fill_factor left at 1: the fill from turns x strands of
        strand_diameter [m] in the mean cross-section turns V / int |curl T| dV), transient_homogenization: the
        proximity effect as the bundle's dispersive reluctivity across the strands (proximity_poles 0: the low-order
        model, else a passive fit over [litz_f_min, litz_f_max] Hz) and the axial series along them (d = curl T /
        |curl T| per element), the skin effect as an RL ladder in the coil voltage (strand modes up to
        SKIN_POLE_REACH x litz_f_max). Before the first step."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if axis not in AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        if drive not in COIL_DRIVES:
            raise ValueError(f"coil '{name}': drive must be one of {COIL_DRIVES}, got {drive!r}")
        if winding not in WINDINGS:
            raise ValueError(f"coil '{name}': winding must be one of {WINDINGS}, got {winding!r}")
        litz_band = (float(litz_f_min), float(litz_f_max))
        if winding == 'litz':
            if self.n_steps:
                raise ValueError(f"{self._label()}: litz coil '{name}' is added before the first step")
            check_band(*litz_band, proximity_poles, f"coil '{name}' litz band", min_poles=0)
        waveform = as_waveform(waveform, frequency, phase)
        self._refuse_duplicate(name)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        per_ampere, _length = coil_per_ampere(self.domain.mesh, elements, axis, int(turns), f"coil '{name}'",
                                              self.domain.locate, path)   # path: coils_general3d.CoilPath or None
        directions, area = (self._strand_directions(name, elements, per_ampere, int(turns))
                            if winding == 'litz' else (None, math.nan))
        fill, radius = litz_winding(name, 'stranded', winding, int(turns), strands, strand_diameter, fill_factor,
                                    area, model_check_of(self.domain))
        coil = TransientCoil3D(name, AXES.index(axis), int(turns), fill, elements, per_ampere,
                               self._curl_load(per_ampere), drive, float(amplitude), waveform,
                               mirror_factor=self._coil_mirror_factor(
                                   name, self._coil_touched_faces(elements, per_ampere), closed_winding=True),
                               terminal=open_terminal(self.domain.mesh, per_ampere, path), winding_model=winding,
                               strands=int(strands), strand_diameter=float(strand_diameter), litz_band=litz_band,
                               proximity_poles=int(proximity_poles), strand_radius=radius, directions=directions)
        self.coils.append(coil)
        self._host_dirty = True   # the winding loses its eddy currents
        return coil

    def add_core_loss(self, name, mask, parameters) -> CoreLossRegion:
        """core_loss feature (core_loss.CoreLossParameters with a period) on the masked window elements: windows of
        the element-mean B(t) give q_core and the region totals [W] (x window_mirror_factor); before the first step;
        refused at the build outside the solved elements, in or beyond an infinite-element layer and on moving
        conductors (_bind_core_losses)."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: core_loss features must exist before the first step')
        if parameters.period is None:
            raise ValueError(f"{self._label()}: core_loss '{name}' needs a period > 0 s in the time domain")
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        region = self._core_losses.add(name, elements, parameters)
        self._core_time = None
        self._host_dirty = True
        return region

    def add_lamination(self, name, mask, normal, stacking_factor, thickness,
                       n_modes=DEFAULT_LAMINATION_MODES) -> LaminatedCore:
        """Laminated core on the masked window elements (transient_homogenization headers 1 and 4): sheets of the
        elements' linear isotropic mu_dc and sigma_dc > 0, sheet `thickness` [m], stacking factor, the lamination
        normal 'x' / 'y' / 'z' (as magnetic_fields_ac_3d's laminated_core): the in-plane reluctivity the sheet series
        (n_modes exact sheet modes plus one lumped tail branch per in-plane axis and rule point), the normal one the
        static series mu_n. No eddy current of its own. Before the first step."""
        if self.n_steps:
            raise ValueError(f"{self._label()}: laminated core '{name}' is added before the first step")
        if any(core.name == name for core in self.laminations):
            raise ValueError(f"{self._label()}: two laminated cores named '{name}'")
        lamination_frame(normal)   # ValueError on an unknown normal
        stacking, thickness = float(stacking_factor), float(thickness)
        if not (0.0 < stacking <= 1.0 and math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f"laminated core '{name}': need 0 < stacking_factor <= 1 and a finite thickness > 0 m, "
                             f'got {stacking_factor}, {thickness}')
        if not 0 <= int(n_modes) <= MAX_LAMINATION_MODES:
            raise ValueError(f"laminated core '{name}': n_modes must be 0 .. {MAX_LAMINATION_MODES}, got {n_modes}")
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            raise ValueError(f"laminated core '{name}' selects no window element")
        core = LaminatedCore(name, elements, normal, stacking, thickness, int(n_modes))
        self.laminations.append(core)
        self._host_dirty = True
        return core

    def add_solid_conductor(self, name, mask, plus_face='x_lo', minus_face='x_hi', drive='voltage', amplitude=1.0,
                            waveform='constant', frequency=0.0, phase=0.0) -> SolidConductor3D:
        """Solid conductor on the masked elements (sigma_dc > 0 on every axis, no coil winding or other conductor)
        between its faces on the window sides plus_face and minus_face (insulation faces): drive 'voltage' (V =
        amplitude f(t)), 'current' (I = amplitude f(t), entering at plus) or 'circuit'; waveform as set_boundary."""
        if plus_face not in FACES_3D or minus_face not in FACES_3D or plus_face == minus_face:
            raise ValueError(f"solid conductor '{name}': plus_face and minus_face must be two different window sides "
                             f'of {FACES_3D}, got {plus_face!r}, {minus_face!r}')
        if drive not in CONDUCTOR_DRIVES:
            raise ValueError(f"solid conductor '{name}': drive must be one of {CONDUCTOR_DRIVES}, got {drive!r}")
        waveform = as_waveform(waveform, frequency, phase)
        self._refuse_duplicate(name)
        conductor = SolidConductor3D(name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, plus_face,
                                     minus_face, drive, float(amplitude), waveform)
        if not conductor.mask.any():
            raise ValueError(f"{self._label()}: solid conductor '{name}' selects no window element")
        conductor.current_factor, conductor.voltage_factor = self._conductor_mirror_factors(
            name, conductor.mask, plus_face, minus_face)
        self.conductors.append(conductor)
        self._host_dirty = True
        return conductor

    def add_moving_conductor(self, name, mask, motion='translation', velocity=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0),
                             centre=(0.0, 0.0, 0.0), speed=0.0, max_peclet=1.0, check_invariance=True,
                             stabilization='none', dynamics='prescribed', inertia=None, damping=0.0, load=None,
                             max_iterations=20, angle_tolerance=1e-10, mass=None, direction=(0.0, 0.0, 0.0),
                             position_tolerance=1e-12):
        """Rigid motion of the conductor on the masked window elements (motion3d, Eulerian: the mesh stays, J = sigma
        (E + v x B) there): 'translation' at velocity (3,) [m/s] or 'rotation' about the unit axis through centre [m]
        at speed [rpm] (right-handed about +axis). stabilization 'streamline': the artificial streamline reluctivity
        (motion3d.streamline_blocks; max_peclet then warns instead of refusing). dynamics 'dynamic', a rotation:
        speed is the initial speed, J d omega/dt = T_em - load(t, omega, theta) - damping omega (inertia [kg m^2],
        damping [N m s], load -> [N m]; moving_band.RigidRotor; T_em the Lorentz torque about the axis, unfolded over
        the mirror planes the region reaches); a translation: m dv/dt = F_em - load(t, v, x) - damping v along
        direction (3,) (normalised; zeros: along velocity, the initial one, else parallel to it), mass [kg], damping
        [N s/m], load -> [N], moving_band.RigidMover, F_em the Lorentz force along it, unfolded alike. A secant on the
        speed per step (_spin_step: at most max_iterations trial speeds, converged when dt x the speed change <=
        angle_tolerance [rad] / position_tolerance [m]); one per physics, not beside a dynamic sliding interface.
        Beside a periodic / sector condition mass / inertia, damping and load are those of the whole machine: T_em
        counts every copy joined with the region (motion3d.joined_copies). Refused at the build:
        a coil winding, solid conductor, Jiles-Atherton element or another moving region in it, a remanence there
        (overridable: FIXED_REMANENCE), an element without sigma_dc, an element Peclet number above max_peclet without
        stabilization, a region reaching a mirror plane or periodic cut that does not repeat its motion, a region
        visibly not invariant under its motion (motion3d.refuse_variant_region; skipped with
        check_invariance False: a low-Rm snapshot of a non-invariant body)."""
        self._refuse_duplicate(name)
        label = self._label()
        mechanics = line = None
        tolerance = angle_tolerance
        if dynamics == 'dynamic':
            if any(region.mechanics is not None for region in self.moving):
                raise ValueError(f"{label}: moving conductor '{name}': one dynamic moving conductor per physics")
            owner = f"{label}: moving conductor '{name}'"
            if motion == 'translation':
                try:
                    line, speed = translation_start(velocity, direction)
                except ValueError as exc:
                    raise ValueError(f'{owner}: {exc}') from None
                mechanics = RigidMover(owner, mass, damping, load, 0.0, speed)
                tolerance = position_tolerance
            else:   # (moving_conductor refuses an unknown motion)
                mechanics = RigidRotor(owner, inertia, damping, load, 0.0, float(speed) * RPM)
        elif dynamics != 'prescribed':
            raise ValueError(f"{label}: moving conductor '{name}': dynamics must be 'prescribed' or 'dynamic', got "
                             f'{dynamics!r}')
        region = moving_conductor(name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, motion,
                                  velocity, axis, centre, speed, max_peclet, label, check_invariance, stabilization,
                                  mechanics, max_iterations, tolerance, line)
        if not region.mask.any():
            raise ValueError(f"{label}: moving conductor '{name}' selects no window element")
        self.moving.append(region)
        self._host_dirty = True
        return region

    def add_sliding_interface(self, name, mask, axis='z', centre=(0.0, 0.0, 0.0), segments=24, speed=0.0,
                              initial_angle=0.0, cache_factors=True, motion='prescribed', inertia=None, damping=0.0,
                              load=None, max_iterations=20, travel=None,
                              coupling='matching') -> SlidingInterface3D:
        """Rotor on the masked window elements turning rigidly about axis 'x' / 'y' / 'z' through centre [m] from
        initial_angle [deg] (sliding3d: the rotor-side copies of the sliding-surface dofs tied per rotor position,
        rotor eddy currents in the rotor frame). The surface (the faces between the rotor and the other solved
        elements) must be meshed with `segments` equal angular segments, initial_angle a multiple of 360 / segments
        deg; coupling 'interpolated': it is any mesh of a cylinder about the axis, `segments` the
        rotor positions per turn, chosen freely. motion 'prescribed': at speed [rpm] (right-handed about +axis),
        step-locked: speed x time_step a multiple of 60 / segments rpm s (and every step a whole time_step); off it
        refused, overridden (core.model_check) the nearest mesh position (SlidingInterface3D.locked). motion 'dynamic':
        speed is the initial speed, J d omega/dt = T_em - load(t, omega, theta) - damping omega (inertia [kg m^2] > 0,
        damping [N m s] >= 0, load -> [N m], whole machine; moving_band.RigidRotor), the field's rotor on the mesh
        position nearest the integrated angle (sliding3d header; at most max_iterations trial positions per step).
        travel (dynamic only): the settings of end stops and a return spring (band_travel.mover_travel: lower_stop /
        upper_stop [deg], restitution, spring_stiffness [N m/rad], spring_preload [N m]; angles from the drawn
        position), None: neither.
        cache_factors: a linear model keeps one factor per distinct rotor position (prescribed: period / gcd(segments
        per step, period), + 1 for the backward-Euler first step; dynamic: the period, at most the positions between
        its stops, + 1; host back ends), else refactorises each step. An external circuit beside a turning rotor (either
        motion) steps with it over whole time_steps (sliding3d header; refused with adaptive_time_step). One per
        physics, before the first step; refused at the build:
        external fields, thin layers / impedance boundaries, a moving conductor in the rotor, mirror planes not normal
        to the axis, infinite elements touching the rotor, a non-air element at the surface, a coil winding on both
        sides."""
        label = self._label()
        if axis not in AXES:
            raise ValueError(f"{label}: sliding interface '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        segments = self._sliding_segments(name, segments)
        centre = np.asarray(centre, dtype=np.float64).reshape(3)
        if not (np.isfinite(centre).all() and math.isfinite(speed) and math.isfinite(initial_angle)):
            raise ValueError(f"{label}: sliding interface '{name}' needs a finite centre, speed and initial angle")
        mechanics = None
        if motion == 'dynamic':
            mechanics = RigidRotor(f"{label}: sliding interface '{name}'", inertia, damping, load,
                                   math.radians(float(initial_angle)), float(speed) * 2.0 * math.pi / 60.0)
            if travel is not None:
                mechanics.set_travel(initial_angle, **travel)
        elif travel is not None:
            raise ValueError(f"{label}: sliding interface '{name}': end stops and a return spring act on motion "
                             "'dynamic' only")
        return self._install_sliding(SlidingInterface3D(
            name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, AXES.index(axis), centre, segments,
            float(speed), float(initial_angle), bool(cache_factors), motion, mechanics, int(max_iterations), coupling))

    def add_linear_sliding_interface(self, name, mask, direction='x', segments=24, speed=0.0, initial_position=0.0,
                                     cache_factors=True, motion='prescribed', mass=None, damping=0.0, load=None,
                                     max_iterations=20, travel=None, coupling='matching') -> LinearSlidingInterface3D:
        """Mover on the masked window elements sliding rigidly along the axis `direction` 'x' / 'y' / 'z' from
        initial_position [m] (linear_sliding3d: add_sliding_interface's ties, positions, factors, circuit rules and
        refusals on a travel coordinate). Needs one translational periodic / antiperiodic condition along the direction
        (the window's extent L there is one period of mover and stator) and a mover that runs through the window from
        one of its faces to the other; the surface between them may be any prism along the direction (a plane, two
        planes, a tube, a box channel) meshed alike in `segments` equal lengths L / segments; coupling 'interpolated':
        any mesh of one plane or of one circular cylinder about the direction (or a part of it), `segments` the mover
        positions per period. motion 'prescribed': at speed [m/s] (> 0 along +direction), step-locked: speed x
        time_step a multiple of L / segments; 'dynamic': m dv/dt = F_em - load(t, v, x) - damping v (mass [kg] > 0,
        damping [N s/m] >= 0, load -> [N], whole machine; moving_band.RigidMover) from initial_position and speed, the
        field's mover on the mesh position nearest the integrated one. travel: add_sliding_interface's, positions [m],
        [N/m], [N]. One sliding interface of either kind per physics, before the first step."""
        label = self._label()
        if direction not in AXES:
            raise ValueError(f"{label}: sliding interface '{name}': direction must be 'x', 'y' or 'z', got "
                             f'{direction!r}')
        segments = self._sliding_segments(name, segments)
        if not (math.isfinite(speed) and math.isfinite(initial_position)):
            raise ValueError(f"{label}: sliding interface '{name}' needs a finite speed and initial position")
        mechanics = None
        if motion == 'dynamic':
            mechanics = RigidMover(f"{label}: sliding interface '{name}'", mass, damping, load,
                                   float(initial_position), float(speed))
            if travel is not None:
                mechanics.set_travel(initial_position, **travel)
        elif travel is not None:
            raise ValueError(f"{label}: sliding interface '{name}': end stops and a return spring act on motion "
                             "'dynamic' only")
        axis = AXES.index(direction)
        window = self.domain.mesh.window
        return self._install_sliding(LinearSlidingInterface3D(
            name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, axis, np.zeros(3), segments,
            float(speed), float(initial_position), bool(cache_factors), motion, mechanics, int(max_iterations),
            coupling, start=float(window[axis]), length=float(window[3 + axis] - window[axis])))

    def _sliding_segments(self, name, segments) -> int:
        """`segments` as an int >= 3 of a new sliding interface `name`: the only one, before the first build."""
        label = self._label()
        if self._sliding is not None:
            raise ValueError(f"{label}: one sliding interface per physics ('{self._sliding.name}' exists)")
        if self.n_steps or self._split_done:
            raise RuntimeError(f"{label}: sliding interface '{name}' must be added before the first build / step")
        self._refuse_duplicate(name)
        if int(segments) < 3:
            raise ValueError(f"{label}: sliding interface '{name}' needs segments >= 3, got {segments}")
        return int(segments)

    def _install_sliding(self, sliding):
        """Take a new sliding interface (either kind): it selects elements and, prescribed, is step-locked."""
        label, name = self._label(), sliding.name
        if not sliding.mask.any():
            raise ValueError(f"{label}: sliding interface '{name}' selects no window element")
        check = model_check_of(self.domain)
        sliding.locked(0.0, label, check)   # the initial angle / position on a mesh position
        self._slide_per_step = 0
        if not sliding.dynamic:
            per_step = sliding.position(self.time_step) - sliding.position(0.0)
            if abs(per_step - round(per_step)) > 1e-6:
                check.refuse(f"{label}: sliding interface '{name}' {sliding.step_text(per_step)}",
                             OFF_LOCK_CONSEQUENCE, key=sliding.lock_key(label))
                per_step = 1.0   # the steps may visit every position (the operator cache's size)
            self._slide_per_step = abs(int(round(per_step)))
        self._sliding = sliding
        self._host_dirty = True
        return sliding

    def add_external_field(self, name, field, waveform='constant', frequency=0.0, phase=0.0) -> ExternalField3D:
        """Uniform applied flux density B(t) = field f(t) [T] (field (3,), waveform as set_boundary): every insulation
        face holds n x A = n x A0(t), A0 = B(t) x (r - c) / 2 (c on every odd model mirror plane, else the window
        centre; the field must fit the mirror planes: the build raises otherwise). Several superpose (e.g. a rotating
        field from two of them in quadrature). Beside a BEM exterior the field is applied at infinity (_bind_external)
        and must fit its image planes."""
        field = np.asarray(field, dtype=np.float64).reshape(3)
        if not np.isfinite(field).all():
            raise ValueError(f'{self._label()}: the external field must be finite, got {field}')
        if self._periodic is not None:
            raise ValueError(f"{self._label()}: external field '{name}' beside a periodic / sector condition (it holds "
                             'the cut faces; a uniform field is no periodic image of itself)')
        if any(item.name == name for item in self.external_fields):
            raise ValueError(f"{self._label()}: duplicate external field name '{name}'")
        external = ExternalField3D(name, field, as_waveform(waveform, frequency, phase))
        self.external_fields.append(external)
        self._host_dirty = True
        return external

    def add_impedance_boundary(self, name, conductor_mask=None, faces=(), sigma=5.8e7, mu_r=1.0, f_min=10.0,
                               f_max=1e5, n_poles=DEFAULT_POLES) -> SurfaceTerm3D:
        """Leontovich surface of a good conductor in the time domain (as magnetic_fields_transient): its admittance
        kappa sqrt(s) (kappa = sqrt(sigma / (mu0 mu_r))) fitted over [f_min, f_max] Hz by n_poles Foster branches
        (surface_impedance_fit), auxiliary states per trace dof; on whole outer window faces (mesh faces: the conductor
        beyond the window; they become perfect_magnetic_conductor numerics) and on the surface of the masked
        conductor elements (left out of the solve: no field inside, dofs only they touch held at 0). Before the first
        step; refused at the build beside external fields, on moving conductors and with a saturating, Jiles-Atherton,
        magnet or remanence material, a bh_loop point or a moving conductor inside the conductor."""
        if not (float(f_max) > float(f_min) > 0.0 and int(n_poles) >= 1):
            raise ValueError(f"impedance boundary '{name}': needs 0 < f_min < f_max and n_poles >= 1")
        fit = fit_sqrt_admittance(float(f_min), float(f_max), int(n_poles))
        return self._impedance_term(name, conductor_mask, faces, sigma, mu_r, fit=fit,
                                    kappa=admittance_scale(float(sigma), float(mu_r)) if float(sigma) > 0.0
                                    else math.nan)

    def layer_results(self, term: SurfaceTerm3D) -> dict:
        """Of a thin layer or impedance boundary at the latest step, x the window mirror factor: loss [W] (its loss
        rate), energy [J] (stored now), dissipated [J] (cumulative loss); an impedance boundary also fit_error (the max
        relative error of its admittance fit over its band)."""
        if self._surfaces is None or self.n_steps == 0:
            raise RuntimeError(f"{self._label()}: '{term.name}' needs a time step first")
        loss, energy, dissipated = self._surfaces.feature_values(term)
        factor = self.window_mirror_factor
        result = {'loss': factor * loss, 'energy': factor * energy, 'dissipated': factor * dissipated}
        if term.kind == 'impedance':
            result['fit_error'] = term.fit.max_relative_error
        return result

    def _add_surface_term(self, term):
        if self.n_steps:
            raise RuntimeError(f"{self._label()}: '{term.name}': thin layers and impedance boundaries must be added "
                               'before the first step (their states and the dof split start there)')
        return super()._add_surface_term(term)

    def set_bem_exterior(self, faces, max_boundary_dofs=None) -> None:
        """NedelecMagnetics3D.set_bem_exterior before the first step; not beside a sliding interface either
        (_refuse_sliding_exterior, at the build)."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: a BEM exterior is set before the first step')
        super().set_bem_exterior(faces, max_boundary_dofs)

    def refuse_exterior_bodies(self) -> None:
        """ValueError when anything but air lies on a BEM exterior face: the force DENSITY of the Maxwell force
        couplings takes an element's own stress there, not the outside one."""
        if self._exterior is None:
            return
        if self._host_dirty:
            self._build()
        owners = np.unique(self._exterior.owners)
        matter = ((np.abs(MU0 * self._reluctivity[owners] - 1.0) > 1e-12).any(axis=1)
                  | ~self._linear_elements[owners] | self._dispersive_mask[owners])
        if self._remanent is not None:
            matter |= self._remanent[owners].any(axis=1)
        if matter.any():
            raise ValueError(f'{self._label()}: a magnetic body lies on a BEM exterior face, where the Maxwell force '
                             'coupling cannot read the stress outside it: keep one element layer of air there')

    def _refuse_sliding_exterior(self) -> None:
        """ValueError for a sliding interface beside the BEM exterior: the surface may hold no node on the rotation
        axis, so it closes over no end of a rotor that contains the axis and runs to both window faces normal to it,
        which would have to be exterior faces (the turned rotor would no longer meet the fixed trace mesh there) or two
        opposite image planes (infinitely many images). A ring rotor closed inside the window is not built either."""
        if self._sliding is not None and self._exterior is not None:
            raise ValueError(f"{self._label()}: sliding interface '{self._sliding.name}' beside a BEM exterior is not "
                             'supported: the rotor reaches the window faces at both ends of its axis, which can be '
                             'neither exterior faces nor two opposite image planes. Use infinite_elements or more air')

    def _bind_exterior(self, planes) -> None:
        """The BEM exterior's dense block and coupling on the solved elements and the current dof map (kept while they
        repeat); its image planes cannot change after the first step (the potential's state belongs to them)."""
        exterior = self._exterior
        if self.n_steps and exterior.block is not None and exterior.block.planes != planes:
            raise ValueError(f'{self._label()}: the face conditions beside the BEM exterior (its image planes) changed '
                             'during a run')
        solved = np.zeros(self.window.size, dtype=bool)
        solved[self.elements] = True
        exterior.bind(planes, self.dofs, solved)
        for external in self.external_fields:
            exterior.check_applied(external.field)

    def _dofs_split(self) -> None:
        """NedelecMagnetics3D._split_sheets hook (first build, before any step): A, its history and rate at rest on
        the split map."""
        if self.n_steps:
            raise RuntimeError(f'{self._label()}: the interior thin layers split the dof map after the first step')
        n_dofs = self.dofs.n_dofs
        self.values = np.zeros(n_dofs)
        self._previous = self._dt_previous = None
        self._rate = np.zeros(n_dofs)
        self._previous_rate = None
        if self._layer_lift is not None:
            self._layer_lift = np.zeros(n_dofs)

    def _bind_surfaces(self, solved, parts) -> list:
        """The TransientSurfaces of the surface terms on the (split) map from NedelecMagnetics3D._surface_parts
        (transient_surfaces.sheet_term / backed_term / trace_impedance_term over the tangential trace face masses;
        the branch states and feature totals of the previous build kept: the layout cannot change after the first
        step), their heated elements' volumes; refuses them beside external fields and on moving conductors.
        Returns the interior sheets' trace dofs (extra pattern groups: their two sides couple across the face)."""
        label = self._label()
        if self.external_fields:
            raise ValueError(f"{label}: thin layers / impedance boundaries beside external field "
                             f"'{self.external_fields[0].name}' are not supported (its lift on the held faces would "
                             'need their coupling and reaction): drop one of them')
        excluded = self._solvable_mask() & ~solved
        self._surface_excluded = excluded
        terms, sheets = [], []
        for term_parts in parts:
            for part in term_parts:
                term = part.term
                touched = np.concatenate([part.heated.ravel()] + [side.elements for side in part.sides])
                for region in self.moving:
                    if region.mask[touched].any() or (term.excluded is not None
                                                      and (region.mask & term.excluded).any()):
                        raise ValueError(f"{label}: '{term.name}' touches moving conductor '{region.name}': keep thin "
                                         'layers and impedance boundaries off moving conductors')
                if term.kind == 'impedance':
                    terms.append(trace_impedance_term(term, part.local[0], part.heated[:, 0], part.mass))
                elif part.interior:
                    terms.append(sheet_term(term, part.local[0], part.local[1], part.heated, part.mass))
                    sheets.append(terms[-1].local)
                else:
                    terms.append(backed_term(term, part.local[0], part.heated[:, 0], part.mass))
        if excluded.any() and any(excluded[loop.element] for loop in self.bh_loops):
            raise ValueError(f'{label}: a bh_loop point lies in an impedance-boundary conductor (no field there)')
        surfaces = TransientSurfaces(terms, self.dofs.n_dofs)
        if self._surfaces is not None and self.n_steps:   # a rebuild in a run (materials): same layout, states go on
            surfaces.restore(self._surfaces.state())
        self._surfaces = surfaces
        heated = np.unique(np.concatenate([term.heated.ravel() for term in terms]))
        self._surface_heated = (heated, self.domain.mesh.volumes(heated))
        return sheets

    def _check_surface_materials(self, curve_index) -> None:
        """ValueError when an impedance-boundary conductor (left out of the solve) holds a saturating, Jiles-Atherton
        or nonlinear magnet law or a remanence (their Newton rows / loads would reach the free dofs on its surface)."""
        excluded = self._surface_excluded
        if excluded is None or not excluded.any():
            return
        if (curve_index[excluded] != -2).any():
            raise ValueError(f'{self._label()}: an impedance-boundary conductor holds a saturating, Jiles-Atherton or '
                             'nonlinear magnet material: it is left out of the solve, give it mu_dc only (the '
                             "boundary's mu_r sets its permeability)")
        names = self.domain.materials.property_names()
        for name in REMANENCE_3D_ARRAYS:
            if name in names and np.any(self._host_material(name)[excluded] != 0.0):
                raise ValueError(f'{self._label()}: an impedance-boundary conductor holds a remanence ({name}): it is '
                                 'left out of the solve')

    # --- laminated cores and litz windings (transient_homogenization) --------------------------------------
    def _bind_dispersive(self, permeability, sigma, curve_index, winding) -> None:
        """The laminated cores and litz windings (transient_homogenization header 4; curve index DISPERSIVE): their
        series from the elements' linear isotropic mu_dc and sigma_dc (laminations: sigma_dc > 0, the normal axis
        static mu_n; litz: taken as mu_dc 1 (materials.check_vacuum_winding), uniform sigma_dc > 0, the
        proximity series across the strands and the axial series along them), the TensorDispersiveRegions (a rebuild
        keeps their branch states: adopt) and the litz skin ladders. Refuses (ValueError) elements with another law
        (saturation, bh_curve, ja_ms, magnet_coercivity), anisotropic mu_dc / sigma_dc, elements outside the solve (an
        impedance conductor), in or beyond an infinite-element layer, on a moving conductor or a solid conductor,
        laminations on a coil winding or another lamination; overridable: _check_periodic_homogenization. A
        sliding surface refuses them through its air check."""
        previous = {(region.label, region.name): region for region in self._dispersive}
        self._dispersive = []
        self._laminated = np.zeros(self.window.size, dtype=bool)
        self._dispersive_mask = np.zeros(self.window.size, dtype=bool)   # every region's elements
        litz = [coil for coil in self.coils if coil.winding_model == 'litz']
        if not (self.laminations or litz):
            return
        self._check_periodic_homogenization()
        label = self._label()
        solved = np.zeros(self.window.size, dtype=bool)
        solved[self.elements] = True
        claims = [(f"solid conductor '{conductor.name}'", conductor.mask) for conductor in self.conductors]
        claims += [(f"moving conductor '{region.name}'", region.mask) for region in self.moving]
        if self._infinite is not None:
            claims.append(('the infinite-element layer', self._infinite.layer | self._infinite.outside))

        def checked(mask, what):
            if (mask & ~solved).any():
                raise ValueError(f'{label}: {what} has elements outside the solved FEM elements (an impedance-boundary '
                                 'conductor)')
            for other, claim in claims:
                if (mask & claim).any():
                    raise ValueError(f'{label}: {what} overlaps {other}')
            elements = np.flatnonzero(mask)
            if (curve_index[elements] != -2).any():
                raise ValueError(f'{label}: {what} needs a linear material (its homogenized law is B-linear): no '
                                 'saturation_polarization, bh_curve, ja_ms or magnet_coercivity in its elements')
            for name, values in (('mu_dc', permeability[elements]), ('sigma_dc', sigma[elements])):
                if (np.abs(values - values[:, :1]) > 1e-12 * np.abs(values[:, :1])).any():
                    raise ValueError(f'{label}: {what} needs an isotropic {name} (equal axes): the stack or bundle '
                                     'anisotropy comes from the feature')
            curve_index[elements] = DISPERSIVE
            self._dispersive_mask[elements] = True
            return elements

        for core in self.laminations:
            what = f"laminated_core '{core.name}'"
            if (core.mask & winding).any():
                raise ValueError(f'{label}: {what} overlaps a coil winding')
            if (core.mask & self._laminated).any():
                raise ValueError(f'{label}: {what} overlaps another laminated core')
            elements = checked(core.mask, what)
            sheet = permeability[elements, 0]
            series = lamination_series(sheet, sigma[elements, 0], core.thickness, core.stacking, core.n_modes)
            static = np.zeros((elements.size, 3))
            static[:, 2] = (core.stacking / sheet + 1.0 - core.stacking) / MU0   # 1 / (mu0 mu_n)
            frames = np.broadcast_to(lamination_frame(core.normal), (elements.size, 3, 3))
            core.region = self._dispersive_region(core.name, 'laminated_core', elements, frames,
                                                  (SeriesPart(series, (0, 1)),), static, previous)
            self._laminated |= core.mask
        for coil in litz:
            what = f"litz coil '{coil.name}'"
            if (coil.winding & self._laminated).any():
                raise ValueError(f'{label}: {what} overlaps a laminated core')
            elements = checked(coil.winding, what)
            check_vacuum_winding(permeability[elements], f'{label}: {what}', model_check_of(self.domain))
            conductivity = litz_conductivity(sigma[elements], f'{label}: {what}', model_check_of(self.domain))
            coil.strand_conductivity = conductivity
            radius, fill = coil.strand_radius, coil.fill_factor
            transverse, coil.proximity_error = proximity_series(conductivity, radius, fill, *coil.litz_band,
                                                                coil.proximity_poles)
            axial = litz_axial_series(conductivity, radius, fill, coil.litz_band[1], model_check_of(self.domain))
            # an element without current (curl T = 0: no strand direction) takes the coil axis as its strand axis
            frames = strand_frames(coil.directions, np.eye(3)[coil.axis_index])
            coil.proximity = self._dispersive_region(
                coil.name, 'litz coil', elements, frames, (SeriesPart(transverse, (0, 1)), SeriesPart(axial, (2,))),
                np.zeros((elements.size, 3)), previous)
            # a rebuild during a run keeps the ladder's states
            coil.skin = adopted_skin_ladder(coil.skin, conductivity, radius, fill, coil.litz_band[1],
                                            f"{label} litz coil '{coil.name}' skin ladder", bool(self.n_steps),
                                            model_check_of(self.domain))

    def _dispersive_region(self, name, kind, elements, frames, parts, static, previous) -> TensorDispersiveRegion:
        """A TensorDispersiveRegion over the window elements with its rule weights at the region rule
        (_region_degree); the previous build's region of the same name takes over its states (a region new during a
        run raises)."""
        zeros = np.zeros(self.dofs.n_dofs)
        weights = np.concatenate([rule_values_3d(self.dofs, zeros, elements[start:start + POST_CHUNK],
                                                 self._region_degree)[2]
                                  for start in range(0, elements.size, POST_CHUNK)])
        region = TensorDispersiveRegion(name, elements, frames, parts, static, weights, f'{self._label()} {kind}')
        old = previous.get((region.label, name))
        if old is not None:
            region.adopt(old)
        elif self.n_steps:
            raise ValueError(f"{self._label()}: {kind} '{name}' appeared during a run")
        self._dispersive.append(region)
        return region

    def _region_flux(self, region, values) -> np.ndarray:
        """(e, q, 3) B = curl `values` at the region rule points of a dispersive region."""
        return np.concatenate([rule_values_3d(self.dofs, values, region.elements[start:start + POST_CHUNK],
                                              self._region_degree)[1]
                               for start in range(0, region.elements.size, POST_CHUNK)])

    def _region_blocks(self, data, scale) -> None:
        """Add the dispersive regions' curl blocks int curl W_i . nu(c) curl W_j dV (c = scale, the step tensor
        R^T diag(nu(c)) R per element) to the pattern data: a function of c alone (the keyed operator cache holds)."""
        points = tetrahedron_rule(self._region_degree).weights.size
        for region in self._dispersive:
            pairs = region.pairs(scale)
            for start in range(0, region.elements.size, ASSEMBLY_CHUNK):
                chunk = region.elements[start:start + ASSEMBLY_CHUNK]
                tensor = np.broadcast_to(pairs[start:start + chunk.size, None, :], (chunk.size, points, 6))
                self._pattern.add_elements(data, self.dofs.element_dofs[chunk], nedelec_curl_tangent_blocks_3d(
                    self.dofs, tensor, chunk, self._region_degree))

    def _begin_dispersive(self, scale, dt, weight, weight_previous, history) -> None:
        """The step context of the laminated cores and litz windings: per region the scheme history of B at its points
        (curl h_A, a RATE part only) and of its branch states, the step tensor and field offset
        (TensorDispersiveRegion.begin_step), their load int curl W . offset dV (_dispersive_load, on the step's
        right-hand side); each litz coil's skin ladder."""
        self._dispersive_load = None
        if not self._dispersive:
            return
        mesh, dofs = self.domain.mesh, self.dofs
        _, _, reference_curls = rule_basis(self.order, self._region_degree)
        flat_curls = np.ascontiguousarray(reference_curls.transpose(0, 2, 1)).reshape(-1, dofs.n_local)   # (3 q, n)
        load = np.zeros(dofs.n_dofs)
        for region in self._dispersive:
            region.begin_step(scale, dt, weight, weight_previous,
                              self._region_flux(region, history) if region.needs_history else None)
            offset = region.field_offset * region.weights[..., None]
            for start in range(0, region.elements.size, POST_CHUNK):
                chunk = region.elements[start:start + POST_CHUNK]
                geometry = tetrahedron_geometry(mesh, chunk)   # offset pulled back (J^T u / det J), reference curls
                pulled = np.einsum('mqc,mcd->mqd', offset[start:start + chunk.size],
                                   geometry.jacobian / geometry.determinant[:, None, None])
                scatter_add(load, dofs.element_dofs[chunk],
                            np.einsum('mk,kn->mn', pulled.reshape(chunk.size, -1), flat_curls))
        self._dispersive_load = load
        for coil in self.coils:
            if coil.skin is not None:
                coil.skin.begin_step(scale, dt, weight, weight_previous)

    def _end_dispersive(self) -> None:
        """Leave the step context of the dispersive regions and skin ladders (accepted or dropped)."""
        self._dispersive_load = None
        for region in self._dispersive:
            region.end_step()
        for coil in self.coils:
            if coil.skin is not None:
                coil.skin.end_step()

    def _publish_dispersive(self, values, mean_field, dt) -> tuple:
        """The accepted step on the dispersive regions (inside its step context): per region B at its points (now and
        at the step's start: self._previous), H of the step's affine law, the trial branch states, stored energy and
        loss rate, then accept; their element means into `values` (w_mag, H_abs, q_eddy += the loss density) and
        mean_field (n, 3). Returns (stored energy [J], right-point work int H_n+1 . dB dV [J], loss rate [W]) of the
        drawn window."""
        stored = right_work = loss = 0.0
        for region in self._dispersive:
            flux = self._region_flux(region, self.values)
            start_flux = self._region_flux(region, self._previous)
            field = region.field(flux)
            states, energy, region_loss = region.trial(flux, field)
            region.accept(states, float(region_loss.sum()), dt)
            weights = region.weights
            volume = weights.sum(axis=1)
            elements = region.elements
            stored += float(energy.sum())
            right_work += float(np.einsum('eq,eqc,eqc->', weights, field, flux - start_flux))
            loss += float(region_loss.sum())
            values['w_mag'][elements] = energy / volume
            values['H_abs'][elements] = np.einsum('eq,eq->e', weights,
                                                  np.sqrt(np.einsum('eqc,eqc->eq', field, field))) / volume
            values['q_eddy'][elements] += region_loss / volume
            mean_field[elements] = np.einsum('eqc,eq->ec', field, weights) / volume[:, None]
        return stored, right_work, loss

    def add_step_recorder(self, recorder):
        """Call recorder.record(self) after every accepted (sub-)step (fields, terminals, the sliding interface and
        energies of its end committed) and recorder.clear() on reset_records (machine_outputs.MachineOutputs)."""
        self.step_recorders.append(recorder)
        return recorder

    def add_probe_at(self, point, component='B_abs', name=None):
        """NedelecMagnetics3D.add_probe_at; name: the feature name its harmonic-analysis series carries."""
        probe = super().add_probe_at(point, component)
        self._probe_names.append(name)
        return probe

    def add_bh_loop(self, point, axis='x') -> BHRecorder:
        """B-H loop recorder at the window element holding point (x, y, z) [m], component axis 'x' / 'y' / 'z': the
        element means of B and H per accepted step."""
        if axis not in AXES:
            raise ValueError(f"bh_loop axis must be 'x', 'y' or 'z', got {axis!r}")
        elements, _ = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0 or not self.window[elements[0]]:
            raise ValueError(f'bh_loop point {tuple(float(value) for value in point)} m lies outside the window '
                             'elements')
        recorder = BHRecorder(int(elements[0]), AXES.index(axis))
        self.bh_loops.append(recorder)
        return recorder

    def set_harmonic_analysis(self, name, period=0.0, n_harmonics=5, n_periods=1, field='B_x', field_order=1,
                              steady_tolerance=1e-3, stop_at_steady_state=False) -> HarmonicAnalysis3D:
        """Harmonic analysis over windows of n_periods whole periods from t = 0 (period [s]; 0: the common period of
        the drives' waveforms, resolved at finalize): the element field `field` (HARMONIC_FIELDS; renderer fields
        harmonic_dc / _amplitude / _phase at order field_order), every probe and the coil / conductor / moving-region
        series; the periodic steady state when every window change is <= steady_tolerance (stop_at_steady_state: the
        study may end there). One per physics."""
        if self._harmonics is not None:
            raise ValueError(f'{self._label()}: one harmonic analysis per physics')
        if field not in HARMONIC_FIELDS:
            raise ValueError(f"harmonic analysis field must be one of {', '.join(HARMONIC_FIELDS)}, got {field!r}")
        if not (math.isfinite(period) and period >= 0.0):
            raise ValueError(f'harmonic analysis period must be finite and >= 0 s, got {period}')
        if int(n_harmonics) < 1 or int(n_periods) < 1 or not 1 <= int(field_order) <= int(n_harmonics):
            raise ValueError(f'harmonic analysis needs n_harmonics >= 1, n_periods >= 1 and 1 <= field_order <= '
                             f'n_harmonics, got {n_harmonics}, {n_periods}, {field_order}')
        if not (math.isfinite(steady_tolerance) and steady_tolerance > 0.0):
            raise ValueError(f'harmonic analysis steady_tolerance must be finite and > 0, got {steady_tolerance}')
        self._harmonics = HarmonicAnalysis3D(name, float(period), int(n_harmonics), int(n_periods), field,
                                             int(field_order), float(steady_tolerance), bool(stop_at_steady_state))
        return self._harmonics

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated B-H curve [(H [A/m], B [T]), ...] on the masked window elements (isotropic, mu_dc ignored there;
        a later curve wins shared elements). False when the mask covers no window element."""
        curve = bh_curve(rows, np)
        element_mask = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not element_mask.any():
            return False
        self._bh_curves.append((element_mask, curve))
        self._host_dirty = True
        return True

    def solution_state(self, materials=False) -> dict:
        """Host copies of what lagrange_field, the scalars and the next step read (A, its history, the element fields,
        energies, loss window, terminal values, the external circuit's snapshot); materials: the permeability and
        conductivity arrays."""
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps,
                 'previous': None if self._previous is None else self._previous.copy(),
                 'dt_previous': self._dt_previous, 'rate': self._rate.copy(),
                 'displacement': self.displacement,
                 'previous_rate': None if self._previous_rate is None else self._previous_rate.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'energies': dict(self._energies), 'loss_window': (self._loss_energy.copy(), self._loss_time),
                 'coil_density': self._coil_current_density.copy(),
                 'coils': [(coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current, coil.heat)
                           for coil in self.coils],
                 'conductors': [(conductor.current, conductor.voltage, conductor.circuit_current)
                                for conductor in self.conductors],
                 'lorentz': (self._lorentz.copy(), dict(self._lorentz_totals)),
                 'moving': [(region.power, region.work, None if region.mechanics is None else region.mechanics.state())
                            for region in self.moving],
                 'sliding': None if self._sliding is None else (
                     self._sliding.state(), None if self._slide_reaction is None else self._slide_reaction.copy()),
                 'hysteresis': None if self._hysteresis is None else self._hysteresis.state,
                 'magnet_caps': None if self._magnet is None else self._magnet.cap.copy(),
                 'mean_field': self._mean_field.copy(), 'harmonics': self._harmonic_state(),
                 'layer_lift': None if self._layer_lift is None else self._layer_lift.copy(),
                 'exterior_potential': (None if self._exterior is None or self._exterior.potential is None
                                        else self._exterior.potential.copy()),
                 'surfaces': None if self._surfaces is None else self._surfaces.state(),
                 'dispersive': [region.state() for region in self._dispersive],
                 'skins': [None if coil.skin is None else coil.skin.state() for coil in self.coils],
                 'core_time': None if self._core_time is None else self._core_time.state(),
                 'core_totals': [dict(region.totals) for region in self._core_losses.regions],
                 'circuit': None if self.circuit is None else self.circuit.snapshot()}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        if (self._surface_terms or self._sliding is not None) and (self._host_dirty or not self._split_done):
            self._build()   # the interior sheets / sliding surface split the dof map there
        if state['values'].size != self.dofs.n_dofs:
            raise ValueError(f"{self._label()}: a saved state of {state['values'].size} dofs on a map of "
                             f'{self.dofs.n_dofs} (another mesh, order or thin-layer layout)')
        surfaces = state.get('surfaces')
        if (surfaces is None) != (self._surfaces is None):
            raise ValueError(f'{self._label()}: the saved state and this build differ in their thin layers / '
                             'impedance boundaries')
        potential = state.get('exterior_potential')
        if (self._exterior is not None) != (potential is not None) and (self._exterior is None or state['n_steps']):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their BEM exterior')
        if self._exterior is not None:
            if self._host_dirty or self._exterior.block is None:
                self._build()   # the trace dofs exist from the build on
            if potential is None:   # saved at rest, before a build
                self._exterior.reset()
            elif potential.size != self._exterior.block.n_dofs:
                raise ValueError(f'{self._label()}: a saved BEM exterior of {potential.size} trace dofs on one of '
                                 f'{self._exterior.block.n_dofs} (other exterior faces or another mesh)')
            else:
                self._exterior.potential = potential.copy()
        if surfaces is not None:
            self._surfaces.restore(surfaces)
        dispersive, skins = state.get('dispersive', []), state.get('skins', [None] * len(self.coils))
        if dispersive and self._host_dirty:
            self._build()   # the regions exist from the build on
        if len(dispersive) != len(self._dispersive) or [skin is None for skin in skins] != [
                coil.skin is None for coil in self.coils]:
            raise ValueError(f'{self._label()}: the saved state and this run differ in their laminated cores / litz '
                             'windings')
        for region, saved in zip(self._dispersive, dispersive):
            region.restore(saved)
        for coil, saved in zip(self.coils, skins):
            if saved is not None:
                coil.skin.restore(saved)
        self.values = state['values'].copy()
        self.time, self.n_steps = state['time'], state['n_steps']
        self._previous = None if state['previous'] is None else state['previous'].copy()
        self._dt_previous = state['dt_previous']
        self._rate = state['rate'].copy()
        if state.get('displacement', False) != self.displacement:
            raise ValueError(f'{self._label()}: the saved state and this run differ in displacement_current')
        self._previous_rate = None if state.get('previous_rate') is None else state['previous_rate'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._energies = dict(state['energies'])
        loss_energy, self._loss_time = state['loss_window']
        self._loss_energy = loss_energy.copy()
        self._coil_current_density = state['coil_density'].copy()
        for coil, values in zip(self.coils, state['coils']):
            coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current, coil.heat = values
        for conductor, values in zip(self.conductors, state['conductors']):
            conductor.current, conductor.voltage, conductor.circuit_current = values
        lorentz, totals = state['lorentz']
        self._lorentz, self._lorentz_totals = lorentz.copy(), dict(totals)
        for region, (power, work, mechanics) in zip(self.moving, state['moving']):
            region.power, region.work = power, work
            if (mechanics is None) != (region.mechanics is None):
                raise ValueError(f"{self._label()}: the saved state and this run differ in moving conductor "
                                 f"'{region.name}''s dynamics")
            if mechanics is not None:
                region.mechanics.restore(mechanics)
                self._sync_spin(region)
        sliding = state.get('sliding')
        if (sliding is None) != (self._sliding is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their sliding interface')
        if sliding is not None:
            self._sliding.restore(sliding[0])
            self._slide_reaction = None if sliding[1] is None else sliding[1].copy()
            self._slide_pending = None
        self._mean_field = state['mean_field'].copy()
        self._last_force = None
        layer_lift = state.get('layer_lift')
        self._layer_lift = None if layer_lift is None else layer_lift.copy()
        self._restore_harmonics(state['harmonics'])
        circuit = state.get('circuit')
        if (circuit is None) != (self.circuit is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their external circuit')
        if circuit is not None:   # its committed state at this time (FieldCircuit enforces time continuity)
            self.circuit.restore(circuit)
        self._controller = None   # the sub-steps restart (backward Euler) from the restored state
        if state['hysteresis'] is not None and self._hysteresis is None and self._host_dirty:
            self._build()   # the JA rows exist from the build on
        if (state['hysteresis'] is None) != (self._hysteresis is None):
            raise ValueError(f'{self._label()}: a saved state and this build disagree on hysteresis (a saved state '
                             'of another material set)')
        if self._hysteresis is not None:
            self._hysteresis.restore(state['hysteresis'])
        caps = state.get('magnet_caps')
        if caps is not None and self._magnet is None and self._host_dirty:
            self._build()
        if (caps is None) != (self._magnet is None) or (caps is not None and caps.shape != self._magnet.cap.shape):
            raise ValueError(f'{self._label()}: a saved state and this build disagree on the nonlinear magnets')
        if caps is not None:
            self._magnet.cap = caps.copy()
        core_time = state.get('core_time')
        if core_time is not None and self._core_time is None and self._host_dirty:
            self._build()   # the windows exist from the build on
        if (core_time is None) != (self._core_time is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their core-loss windows')
        if core_time is not None:
            self._core_time.restore(core_time)
        for region, totals in zip(self._core_losses.regions, state.get('core_totals', [])):
            region.totals = dict(totals)
        for name in TRANSIENT_3D_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(target, column, voltage_scale, series, offset)] of the circuit-driven coils and conductors in the current
        step (s = c0 / dt), unfolded over the model mirror planes: coil V = m (R I + s load . A - load . history / dt)
        (column load[free], border rows 0, the external fields' held part of load . A in the offset; m its
        mirror_factor); conductor V = voltage_factor s q (column
        1 / current_factor on its border row: the drawn share of the unfolded current). s and history are the step's
        stage (BDF2 too: history = w_n A_n + w_previous A_n-1). Columns are 0 on circuit_solve's voltage-coil rows;
        with periodic ties the free part is on the class roots (P^T load[free]). A litz coil's R I is its skin ladder's
        R (gain I - u) of the step (series m R gain, offset - m R u)."""
        scale, dt, history = self._step_context
        n_free = self._n_unknowns
        size = n_free + self._n_border + len(self._voltage_coils)
        ports = []
        for coil in self.coils:
            if coil.drive == 'circuit':
                column = np.zeros(size)
                column[:n_free] = self._solve_vector(coil.load)
                factor = coil.mirror_factor
                offset = -factor * float(coil.load @ history) / dt
                if self._step_lift is not None:   # the held part of s load . A
                    offset += factor * scale * float(coil.load @ self._step_lift)
                series = coil.resistance
                if coil.skin is not None:
                    series = coil.resistance * coil.skin.gain
                    offset -= factor * coil.resistance * coil.skin.offset
                ports.append((coil, column, factor * scale, factor * series, offset))
        for position, conductor in enumerate(self._bordered):
            if conductor.drive == 'circuit':
                column = np.zeros(size)
                column[n_free + position] = 1.0 / conductor.current_factor
                ports.append((conductor, column, scale * conductor.voltage_factor * conductor.current_factor, 0.0,
                              0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the current (bordered) step operator for a rhs over the free dofs and border rows (the
        conductors', then a BEM exterior's). With voltage-driven coils rhs and solution carry one more row per such coil
        (self._voltage_coils order): the rhs row their drive u = V(t) + load . history / dt - s load . lift, the
        solution row their current I = Z^-1 (u - s C^T x0) (x0 = K^-1 rhs, then x = x0 + X I): the coils' Schur
        complement, linear in the extended rhs, so the external circuit's Schur complement closes around it (its port
        columns carry 0 there)."""
        n_voltage = len(self._voltage_coils)
        if not n_voltage:
            return self._factor_solve(rhs)
        rhs = np.asarray(to_host(rhs))
        size = rhs.size - n_voltage
        raw = self._factor_solve(rhs[:size])
        responses, impedance = self._voltage_system()
        scale = self._step_context[0]
        n_free = self._n_unknowns
        projection = np.array([float(self._solve_vector(coil.load) @ raw[:n_free]) for coil in self._voltage_coils])
        currents = np.linalg.solve(impedance, rhs[size:] - scale * projection)
        return np.concatenate((raw + responses @ currents, currents))

    # --- build ----------------------------------------------------------------------
    def _refuse_duplicate(self, name) -> None:
        sliding = () if self._sliding is None else (self._sliding,)
        if any(item.name == name for item in (*self.coils, *self.conductors, *self.moving, *sliding)):
            raise ValueError(f"{self._label()}: duplicate coil / conductor / moving conductor name '{name}'")

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        names = [*PERMEABILITY_NAMES, *CONDUCTIVITY_NAMES]
        if self.displacement:
            present = materials.property_names()
            names += [name for name in PERMITTIVITY_3D_ARRAYS if name in present]
        return {name: getattr(materials, name) for name in names}

    def _saturation(self, permeability):
        """(curve index per element (n,) int64: -2 linear, -1 the J_s curve, k the k-th bh_curve, HYSTERETIC a
        Jiles-Atherton element; J_s (n,) float64) with the refusals: J_s beside a bh_curve, J_s with differing mu_dc
        axes, ja_ms beside J_s or a bh_curve."""
        n_elements = self.window.size
        polarization = np.zeros(n_elements)
        if SATURATION_ARRAY in self.domain.materials.property_names():
            polarization = np.where(self.window, self._host_material(SATURATION_ARRAY), 0.0)
            if not (np.isfinite(polarization).all() and (polarization >= 0.0).all()):
                raise ValueError(f'{self._label()}: {SATURATION_ARRAY} must be finite and >= 0 in every window '
                                 'element')
        curve_index = np.full(n_elements, -2, dtype=np.int64)
        saturating = (polarization > 0.0) & (permeability.max(axis=1) > 1.0)
        if (saturating & ((permeability[:, 1] != permeability[:, 0])
                          | (permeability[:, 2] != permeability[:, 0]))).any():
            raise ValueError(f'{self._label()}: an element sets {SATURATION_ARRAY} with different mu_dc_xx / mu_dc_yy '
                             '/ mu_dc_zz: the saturating curve is isotropic')
        curve_index[saturating] = -1
        for index, (mask, _curve) in enumerate(self._bh_curves):
            if (mask & (polarization > 0.0)).any():
                refuse_curve_conflicts(self._label(), 'element', curve_and_polarization=True)
            curve_index[mask] = index
        hysteretic = self._hysteretic_mask()
        if (hysteretic & ((polarization > 0.0) | (curve_index >= 0))).any():
            raise ValueError(f'{self._label()}: an element sets ja_ms beside {SATURATION_ARRAY} or a bh_curve: give '
                             'one magnetisation law per material')
        curve_index[hysteretic] = HYSTERETIC
        return curve_index, polarization

    def _hysteretic_mask(self) -> np.ndarray:
        """(n,) bool: window elements with ja_ms > 0 (all False without the optional array)."""
        if 'ja_ms' not in self.domain.materials.property_names():
            return np.zeros(self.window.size, dtype=bool)
        ms = self._host_material('ja_ms')
        if not np.isfinite(ms[self.window]).all():
            raise ValueError(f'{self._label()}: ja_ms must be finite in every window element')
        return self.window & (ms > 0.0)

    def _bind_hysteresis(self, curve_index) -> None:
        """Keep the HysteresisPoints3D of the same hysteretic elements, else build it demagnetised (refused after the
        first step: the state would be lost); ja_c / ja_alpha default to 0 without their arrays, ja_a / ja_k are NaN
        then (JilesAtherton refuses them)."""
        elements = np.flatnonzero(curve_index == HYSTERETIC)
        if (self._hysteresis is not None and np.array_equal(self._hysteresis.elements, elements)
                and self._hysteresis.kind == self.hysteresis_model):
            return
        if self._hysteresis is None and elements.size == 0:
            return
        if self.n_steps:
            raise ValueError(f'{self._label()}: the set of Jiles-Atherton elements changed during a run')
        if elements.size == 0:
            self._hysteresis = None
            return
        names = self.domain.materials.property_names()
        defaults = {'ja_c': 0.0, 'ja_alpha': 0.0}
        parameters = [self._host_material(name)[elements] if name in names
                      else np.full(elements.size, defaults.get(name, math.nan)) for name in JA_PARAMETERS]
        # degree 1: the curl is constant per element (one JA row); degree 2: one row per Newton rule point
        points = 1 if self.order == 1 else tetrahedron_rule(2 * self.order).points.shape[0]
        self._hysteresis = HysteresisPoints3D(elements, parameters, points, f'{self._label()} Jiles-Atherton',
                                              self.hysteresis_model, check=model_check_of(self.domain))
        self._ja_initial = None
        if any(name in names for name in JA_INITIAL_3D_ARRAYS):
            initial = np.stack([self._host_material(name)[elements] if name in names else np.zeros(elements.size)
                                for name in JA_INITIAL_3D_ARRAYS], axis=1)
            if initial.any():
                self._ja_initial = np.repeat(initial, points, axis=0)   # element-major rows (HysteresisPoints3D.rows)
        self._magnetize_hysteresis()

    def _magnetize_hysteresis(self) -> None:
        """Start the JA rows from the initial magnetisation (ja_initial_m_*) where one is set."""
        if self._hysteresis is not None and self._ja_initial is not None:
            magnetize_ja(self._hysteresis.model, self._ja_initial)

    def _bind_magnets(self, curve_index, permeability) -> None:
        """The nonlinear magnets (magnet_coercivity > 0 in the window; curve index MAGNET): isotropic mu_dc (the
        recoil permeability) and a remanence required, not beside J_s, a bh_curve or ja_ms; one law row per Newton rule
        point. The MagnetLaw keeps its caps while the element set stays (new parameters, same caps); a changed set
        after the first step raises."""
        names = self.domain.materials.property_names()
        elements = np.zeros(0, dtype=np.int64)
        if MAGNET_COERCIVITY in names:
            coercivity = np.where(self.window, self._host_material(MAGNET_COERCIVITY), 0.0)
            if not np.isfinite(coercivity).all():
                raise ValueError(f'{self._label()}: magnet_coercivity must be finite in every window element')
            elements = np.flatnonzero(coercivity > 0.0)
        if not np.array_equal(elements, self._magnet_elements):
            if self.n_steps and (self._magnet is not None or elements.size):
                raise ValueError(f'{self._label()}: the nonlinear magnet elements (magnet_coercivity > 0) cannot '
                                 'change during a run (their demagnetisation state would lose its meaning)')
            self._magnet = None
        self._magnet_elements = elements
        self._magnet_index = np.full(self.window.size, -1, dtype=np.int64)
        if not elements.size:
            self._magnet = None
            return
        if (curve_index[elements] != -2).any():
            raise ValueError(f'{self._label()}: magnet_coercivity beside {SATURATION_ARRAY}, a bh_curve or ja_ms in '
                             'one element: give the magnet one law (magnet_saturation saturates it)')
        axes = permeability[elements]
        if ((axes[:, 1] != axes[:, 0]) | (axes[:, 2] != axes[:, 0])).any():
            raise ValueError(f'{self._label()}: a nonlinear magnet needs an isotropic mu_dc (its recoil permeability)')
        if not any(name in names for name in REMANENCE_3D_ARRAYS):
            raise ValueError(f'{self._label()}: magnet_coercivity needs a remanence (it sets the easy axis)')
        remanence = np.stack([self._host_material(name)[elements] if name in names else np.zeros(elements.size)
                              for name in REMANENCE_3D_ARRAYS], axis=1)
        optional = [self._host_material(name)[elements] if name in names else np.zeros(elements.size)
                    for name in (MAGNET_KNEE_WIDTH, MAGNET_SATURATION)]
        points = tetrahedron_rule(2 * self.order).points.shape[0]
        self._magnet_points = points
        self._magnet = magnet_law_from_arrays(*(np.repeat(value, points, axis=0) for value in (
            remanence, axes[:, 0], coercivity[elements], *optional)), previous=self._magnet,
            label=f'{self._label()} magnet')
        self._magnet_index[elements] = np.arange(elements.size)
        curve_index[elements] = MAGNET

    def _magnet_rows(self, elements) -> np.ndarray:
        """(m, q) law rows of the rule points of magnet elements (window indices)."""
        return self._magnet_index[elements][:, None] * self._magnet_points + np.arange(self._magnet_points)

    def _magnet_terms(self, elements, flux, tangent=True) -> tuple:
        """(H (m, q, 3), tangent (m, q, 6) in pair order or None, w (m, q), H along the easy axis (m, q)) of magnet
        elements at their rule-point flux."""
        field, stiffness, density, along = self._magnet.evaluate(self._magnet_rows(elements), flux, tangent=tangent)
        pairs = None if stiffness is None else stiffness[..., _PAIR_ROWS, _PAIR_COLUMNS]
        return field, pairs, density, along

    def _commit_magnets(self, values) -> float:
        """Lower the magnet caps to the accepted A's H along the easy axis per rule point; returns the jump of the
        stored energy int w dV at that A [J] (0 without a lowered cap): no work, the bookkeeping books it as
        irreversible loss."""
        law = self._magnet
        if law is None:
            return 0.0
        degree = 2 * self.order
        elements = self._magnet_elements
        caps = law.cap.copy()
        before = 0.0
        for start in range(0, elements.size, NONLINEAR_CHUNK):
            chunk = elements[start:start + NONLINEAR_CHUNK]
            _, flux, weights = rule_values_3d(self.dofs, values, chunk, degree)
            _, _, density, along = self._magnet_terms(chunk, flux, tangent=False)
            before += float(np.einsum('mq,mq->', density, weights))
            caps = np.minimum(caps, law.caps_after(self._magnet_rows(chunk), along))
        if not (caps < law.cap).any():
            return 0.0
        law.commit(caps)
        after = 0.0
        for start in range(0, elements.size, NONLINEAR_CHUNK):
            chunk = elements[start:start + NONLINEAR_CHUNK]
            _, flux, weights = rule_values_3d(self.dofs, values, chunk, degree)
            after += float(np.einsum('mq,mq->', self._magnet_terms(chunk, flux, tangent=False)[2], weights))
        return after - before

    def _gauge_condition(self, mesh, largest_permeability) -> tuple:
        """(condition estimate mu_r,max (order L / h_min)^2 / gauge of the step operator, h_min): the stiffest curl rows
        (nu0 / h^2) against the weakest gauge (gauge nu0 / (mu_r L^2)); its product with eps is the relative round-off of
        each solve, mostly in the gradient part of A, which the Newton residual and B then carry."""
        shortest = math.inf
        pairs = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            corners = mesh.points[mesh.tets[self.elements[start:start + ASSEMBLY_CHUNK]]]   # (m, 4, 3)
            edges = corners[:, pairs[:, 1], :] - corners[:, pairs[:, 0], :]
            shortest = min(shortest, float(np.sqrt(np.einsum('mec,mec->me', edges, edges).min(initial=math.inf))))
        ratio = self.order * self._diagonal / shortest
        return largest_permeability * ratio * ratio / self.gauge_regularization, shortest

    def _build(self):
        """Operator data on the window elements: linear curl (non-saturating elements), gauge and eddy masses summed
        once into a FixedPatternCsr (one slot-map group per NONLINEAR_CHUNK saturating elements), the face loads per
        unit waveform, coil resistances and the solid conductors' potentials; first the surface terms
        (NedelecMagnetics3D._surface_parts: the impedance conductors leave self.elements, the first build splits the
        dofs along interior sheets; _bind_surfaces), their blocks a pattern group each after the nonlinear chunks."""
        self._refuse_sliding_exterior()
        if self._sliding is not None:   # first: the dof split and the coils' moved drive fields
            self._bind_sliding()
        planes = () if self._exterior is None else self._exterior_planes()
        self._check_coil_terminals()
        sheet_groups = []   # interior sheet trace dofs: the pattern couples their two sides
        if self._surface_terms:
            solved, parts = self._surface_parts()
            self.elements = np.flatnonzero(solved)
            sheet_groups = self._bind_surfaces(solved, parts)
        if self._exterior is not None:   # before any other cost: its size and memory refusals
            self._bind_exterior(planes)
        mesh = self.domain.mesh
        dofs = self.dofs
        permeability = self._permeabilities()
        sigma = self._conductivities()
        curve_index, polarization = self._saturation(permeability)
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            if (winding & coil.winding).any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' overlaps another coil's winding")
            winding |= coil.winding
        curves = [curve for _, curve in self._bh_curves]
        self._bind_hysteresis(curve_index)
        self._bind_magnets(curve_index, permeability)
        self._check_surface_materials(curve_index)
        self._bind_dispersive(permeability, sigma, curve_index, winding)   # their elements: curve index DISPERSIVE
        sigma_eddy = np.where((winding | self._laminated)[:, None], 0.0, sigma)
        nonlinear = np.flatnonzero((curve_index >= -1) | (curve_index == HYSTERETIC) | (curve_index == MAGNET))
        initial = permeability.max(axis=1)
        for index, curve in enumerate(curves):
            initial[curve_index == index] = 1.0 / (MU0 * curve.initial_reluctivity)
        if self._hysteresis is not None:   # the initial JA permeability 1 + chi_an(0) / (1 - alpha chi_an(0))
            model = self._hysteresis.model
            ms, a, feedback = (value[::self._hysteresis.points, 0] for value in (model.ms, model.a, model.alpha))
            susceptibility = ms / (3.0 * a)
            # a folded anhysteretic curve (overridden refusal) has no positive initial slope: without the feedback
            initial[self._hysteresis.elements] = 1.0 + susceptibility / np.where(
                feedback * ms / 3.0 >= a, 1.0, np.maximum(1.0 - feedback * susceptibility, 1e-12))
        alpha = self.gauge_regularization / (MU0 * initial * self._diagonal ** 2)
        self._gauge_conditioning = self._gauge_condition(mesh, float(initial.max(initial=1.0)))
        reluctivity = 1.0 / (MU0 * permeability)
        linear_reluctivity = np.where((curve_index != -2)[:, None], 0.0, reluctivity)
        if self._infinite is not None:
            self._check_infinite_transient(permeability, sigma, curve_index)
        # every held value is 0 but the external fields' lift (refused beside periodic ties): a class holding a held
        # member is held whole, the free dofs solve on their class roots (x_free = P y)
        if self._sliding is None:
            _, free, self._reduction = self._periodic_split(self._held_dofs())
        else:   # the ties of the rotor position at self.time (per step: _slide_to)
            free = self._slide_reset()
        free_mask = np.zeros(dofs.n_dofs, dtype=bool)
        free_mask[free] = True
        self._free = free
        bordered = [conductor for conductor in self.conductors if conductor.drive in ('current', 'circuit')]
        n_rows = 0 if self.circuit is None else self.circuit.n_rows
        n_unknowns = (self._n_unknowns + len(bordered) + n_rows
                      + (0 if self._exterior is None else self._exterior.n_rows))
        self.host_solver.hint_unknowns(n_unknowns)
        if n_unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS and runtime_superlu_sized(self.host_solver, n_unknowns):
            raise ValueError(f'{self._label()}: {n_unknowns:,} unknowns exceed the '
                             f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct solver: coarsen the mesh '
                             'away from the conductors, use linear elements, shrink the domain or take '
                             f'{host_library_remedy()}')
        groups = [dofs.element_dofs[nonlinear[start:start + NONLINEAR_CHUNK]]
                  for start in range(0, nonlinear.size, NONLINEAR_CHUNK)]
        self._surface_group = len(groups)
        surface_groups = [] if self._surfaces is None else self._surfaces.groups()
        pattern = FixedPatternCsr(dofs.n_dofs, [dofs.element_dofs[self.elements]] + sheet_groups,
                                  slots=False).with_groups(groups + surface_groups, free=free_mask)
        curl_data, gauge_data, sigma_data = pattern.zeros(), pattern.zeros(), pattern.zeros()
        curl_coefficient, gauge_coefficient = self._mapped(linear_reluctivity, alpha)   # infinite elements: mapped
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            chunk = self.elements[start:start + ASSEMBLY_CHUNK]
            _, curl_blocks, gauge_blocks = nedelec_blocks_3d(dofs, curl_coefficient, gauge_coefficient, chunk)
            pattern.add_elements(curl_data, dofs.element_dofs[chunk], curl_blocks)
            pattern.add_elements(gauge_data, dofs.element_dofs[chunk], gauge_blocks)
        # thin gaps: a constant face stiffness inside the element pattern, so every operator path through curl_data
        # (the constant operator, the Newton tangent, the external-field lift rows, the sliding rows) carries it
        for gap, local in zip(self.gaps, self._gap_dofs() if self.gaps else ()):
            pattern.add_elements(curl_data, local, gap.blocks)
        conducting = self.elements[sigma_eddy[self.elements].any(axis=1)]
        for start in range(0, conducting.size, ASSEMBLY_CHUNK):
            chunk = conducting[start:start + ASSEMBLY_CHUNK]
            _, _, sigma_blocks = nedelec_blocks_3d(dofs, None, sigma_eddy, chunk)
            pattern.add_elements(sigma_data, dofs.element_dofs[chunk], sigma_blocks)
        self._pattern = pattern
        self._border_rows = n_unknowns - self._n_unknowns
        self._expect_order(free, self._border_rows)
        self._curl_data, self._gauge_data, self._sigma_data = curl_data, gauge_data, sigma_data
        self._layer_curl = self._layer_gauge = None
        if self._infinite is not None:   # the gauge mass too beside external fields (their background load)
            self._layer_curl, self._layer_gauge = self._layer_matrices(
                linear_reluctivity, alpha if self.external_fields else None)
        self._sigma_matrix = pattern.full(sigma_data)
        self._gauge_matrix = pattern.full(gauge_data)   # the bookkeeping's gauge work dA . M_alpha A
        self._bind_permittivity(sigma, sigma_eddy, conducting)
        self._free_mask = free_mask
        self._nonlinear = nonlinear
        self._nonlinear_curve = curve_index[nonlinear]
        # (n,) bool: H = nu B (w_mag and the stored energy exact; the dispersive elements' own pass replaces them)
        self._linear_elements = (curve_index == -2) | (curve_index == DISPERSIVE)
        self._hysteretic_position = np.full(self.window.size, -1, dtype=np.int64)   # index in the JA element list
        remanent = self._magnet_elements   # B stays while H passes 0: the Newton round-off floors (_newton)
        if self._hysteresis is not None:
            self._hysteretic_position[self._hysteresis.elements] = np.arange(self._hysteresis.size)
            remanent = np.union1d(remanent, self._hysteresis.elements)
        self._remanent_curl_mass = self._curl_mass(remanent, free) if remanent.size else (0.0, 0.0)
        self._magnet_volume = (float(np.sum(mesh.volumes(self._magnet_elements))) if self._magnet_elements.size
                               else 0.0)   # m^3
        self._nonlinear_mu = permeability[nonlinear, 0]
        self._nonlinear_polarization = polarization[nonlinear]
        scale = (self._host_material(MAGNETIZATION_SCALE_ARRAY)
                 if curves and MAGNETIZATION_SCALE_ARRAY in self.domain.materials.property_names() else None)
        self._nonlinear_scale = None if scale is None else scale[nonlinear]   # the Curie law (curie.py)
        self._curves = curves
        self._reluctivity = reluctivity
        self._sigma_eddy = sigma_eddy
        self._bordered = bordered
        self._voltage_coils = [coil for coil in self.coils if coil.drive == 'voltage']
        for group, boundary in enumerate(self.boundaries):
            rows = np.flatnonzero((self._face_group == group) & (self._face_kind == 2))
            boundary.load = self._field_face_load(rows, boundary.field) if rows.size else None
        for coil in self.coils:
            self._bind_coil_resistance(coil, sigma)
            if coil.skin is not None:   # a litz coil's ladder: R_dc of the drawn winding
                coil.skin.resistance = coil.resistance
        self._conductor_of = np.full(self.window.size, -1, dtype=np.int64)
        self._body_of = np.full(self.window.size, -1, dtype=np.int64)   # Lorentz totals: coil k, conductor n + k
        for index, coil in enumerate(self.coils):
            self._body_of[coil.winding] = index
        for index, conductor in enumerate(self.conductors):
            self._body_of[conductor.mask] = len(self.coils) + index
        if self.conductors:
            gradient_matrix = nedelec_gradient_matrix(dofs)
            lagrange = lagrange_dofs_3d(mesh, self.order)
            for index, conductor in enumerate(self.conductors):
                self._bind_conductor(index, conductor, sigma_eddy, winding, gradient_matrix, lagrange)
        self._conductor_gradients = np.array([conductor.gradient for conductor in self.conductors],
                                             dtype=np.float64).reshape(len(self.conductors), dofs.n_dofs)
        self._bind_motion(sigma_eddy, winding, curve_index, initial, permeability)
        if self.gaps and self.moving:
            self._refuse_gap_faces(self._moving_of >= 0, 'a moving conductor (the Eulerian motion term moves the '
                                   'material, not the gap; a gap on its surface is allowed)')
        self._bind_remanence(curve_index)
        self._bind_external()
        if self._dispersive and self._lift_rows is not None:
            held = np.zeros(dofs.n_dofs, dtype=bool)
            held[self._lift_rows] = True
            for region in self._dispersive:
                if held[dofs.element_dofs[region.elements]].any():
                    raise ValueError(f"{region.label} '{region.name}' touches the insulation faces "
                                     "holding an external field's lift (their reaction and lift coupling know the "
                                     'linear curl part only): keep an air layer between them')
        if self._sliding is not None:
            self._check_sliding(permeability, sigma, curve_index, winding)
        self._bind_core_losses()
        self._operator_key = None
        self._drop_operator_cache()
        if self.circuit is not None:
            self.circuit.operator_changed()   # keyed port responses of the old operators are stale too
            if self._sliding is not None:   # responses per position, of the scheme's step and the restart step
                self.circuit.response_cache_size = max(
                    self._slide_distinct * (2 if self.time_scheme == 'bdf2' else 1), OPERATOR_CACHE_SIZE)
        self._voltage_responses = None
        self._host_dirty = False
        self._built = True

    def _bind_core_losses(self) -> None:
        """The window accumulator of the core-loss elements (TimeDomainCoreLoss on 3 components, kept across rebuilds:
        a material change keeps the windows; add_core_loss refuses new regions after the first step) and their weights
        (volume x window_mirror_factor). Refuses (ValueError) core_loss elements outside the solve (impedance-boundary
        conductors: no field), in or beyond an infinite-element layer (stretched coordinates: no physical B there) and
        in moving conductors (Eulerian: their elements see the lab-frame B, not the waveform of the moving iron)."""
        core = self._core_losses
        if not core:
            self._core_time = self._core_weights = None
            return
        label = self._label()
        solved = np.zeros(self.window.size, dtype=bool)
        solved[self.elements] = True
        beyond = (None if self._infinite is None
                  else (self._infinite.layer | self._infinite.outside) & self.window)
        for region in core.regions:
            if not solved[region.items].all():
                raise ValueError(f"{label}: core_loss '{region.name}' reaches an impedance-boundary conductor (left "
                                 'out of the solve: no field there)')
            if beyond is not None and beyond[region.items].any():
                raise ValueError(f"{label}: core_loss '{region.name}' reaches the infinite-element layer or beyond it: "
                                 'keep it inside')
            for moving in self.moving:
                if moving.mask[region.items].any():
                    raise ValueError(f"{label}: core_loss '{region.name}' overlaps moving conductor '{moving.name}': "
                                     'its elements see the lab-frame B, not the waveform of the moving iron')
        items = core.items
        if self._core_time is None:   # from B at rest (A = 0); a restored run overwrites the windows next
            self._core_time = TimeDomainCoreLoss(core, items, components=3)
        self._core_weights = self.domain.mesh.volumes(items) * self.window_mirror_factor

    def _bind_permittivity(self, sigma, sigma_eddy, conducting) -> None:
        """displacement_current: eps0 eps_dc on the eddy axes (sigma_eddy > 0; an unset eps_dc reads 1, vacuum),
        its pattern data and CSR M_eps (displacement module header: the step matrix gains (c0 / dt)^2 M_eps, so the
        constant operator, the Newton residual and the circuit's port responses carry it). Refuses (ValueError) solid
        conductors (the rate state has no V grad phi0 part), moving conductors and a sliding interface (the motion
        term and the rotor's ties carry no rate state) and eps_dc != 1 on an insulator axis
        (NedelecMagnetics3D._permittivity, as magnetic_fields_ac_3d)."""
        self._permittivity_values = self._permittivity_data = self._permittivity_matrix = None
        if not self.displacement:
            return
        refused = [(bool(self.conductors), 'solid conductors (their V grad phi0 drive has no rate state)'),
                   (bool(self.moving), 'moving conductors (the motional term has no rate state)'),
                   (self._sliding is not None, 'a sliding interface (its rotor ties carry no rate state)')]
        for present, what in refused:
            if present:
                raise ValueError(f'{self._label()}: displacement_current beside {what}: not built')
        eps = self._permittivity(sigma)
        permittivity = absolute_permittivity(np.where(sigma_eddy > 0.0, 1.0 if eps is None else eps, 0.0))
        pattern, dofs = self._pattern, self.dofs
        data = pattern.zeros()
        for start in range(0, conducting.size, ASSEMBLY_CHUNK):
            chunk = conducting[start:start + ASSEMBLY_CHUNK]
            _, _, blocks = nedelec_blocks_3d(dofs, None, permittivity, chunk)
            pattern.add_elements(data, dofs.element_dofs[chunk], blocks)
        self._permittivity_values = permittivity
        self._permittivity_data = data
        self._permittivity_matrix = pattern.full(data)

    # --- sliding interface (sliding3d) -------------------------------------------------
    def _bind_sliding(self) -> None:
        """Every build: the refusals that need no materials; once (the first build): the sliding surface and the
        rotor-side copies of its dofs (self.dofs split: originals keep their numbers), the base periodic classes on
        the split map, the position pattern and an operator cache of one entry per distinct position (+ one for the
        backward-Euler steps after a start or circuit corner, _recurring_operator); each coil once: its drive field
        moved off the other side (drive_off_side) and its load on the split map."""
        from ...fem.interface_layers import split_dof_map_3d
        from ...fem.periodic_constraints import MATCH_TOLERANCE
        sliding, label, mesh = self._sliding, self._label(), self.domain.mesh
        own = f"{label}: sliding interface '{sliding.name}'"
        if self._surface_terms:
            raise ValueError(f'{own} beside thin layers / impedance boundaries (one dof split each; not combined)')
        if self.external_fields:
            raise ValueError(f'{own} beside external fields (their lift holds the outer faces in the lab frame)')
        misfit = sliding.mirror_misfit(getattr(self, 'mirror_faces', {}) or {})
        if misfit:
            raise ValueError(f'{own}: {misfit}')
        for region in self.moving:
            if (region.mask & sliding.mask).any():
                raise ValueError(f"{own}: moving conductor '{region.name}' lies in the {sliding.body} (whose own "
                                 'motion already moves it: drop the moving conductor)')
        solved = np.zeros(self.window.size, dtype=bool)
        solved[self.elements] = True
        if self._infinite is not None:
            beyond = np.zeros(mesh.n_points, dtype=bool)
            beyond[mesh.tets[self._infinite.layer | self._infinite.outside]] = True
            if beyond[mesh.tets[sliding.mask & self.window]].any():
                raise ValueError(f'{own}: the {sliding.body} touches the infinite-element layer (keep the layer in the '
                                 f'stator region, away from the {sliding.body})')
        if sliding.copies is None:
            window = np.asarray(mesh.window, dtype=np.float64)
            tolerance = MATCH_TOLERANCE * float((window[3:] - window[:3]).max())
            sector = sliding.sector(self._periodic_conditions, tolerance, label)
            split = sliding.bind(mesh, solved, self.order, self.dofs.n_dofs, sector, tolerance, label)
            self.dofs = split_dof_map_3d(self.dofs, split)
            self._split_done = True   # the map holds copies now (no second split)
            self._slide_base = self._tie_classes()
            if self._periodic is not None:
                self._periodic = self._slide_base
            if self._infinite is not None:
                self._infinite_dofs = self.dofs.face_dofs(self._infinite_faces)
            self._slide_coils = set()
            self._dofs_split()
            sliding.bind_torque(self.dofs)
            if sliding.dynamic:   # end stops: only the positions between them
                first, last = sliding.reachable()
                distinct = int(min(sliding.period, last - first + 1))
            else:
                distinct = sliding.period // math.gcd(self._slide_per_step % sliding.period, sliding.period)
            self._operator_cache.clear(keep=self._factor)
            self._operator_cache = OperatorCache(max(distinct + 1, OPERATOR_CACHE_SIZE))
            self._slide_distinct = distinct
            self._slide_scale = scale_key(bdf_coefficients(self.time_step, self.time_step, self.time_scheme)[0]
                                          / self.time_step)
        natural = None
        for coil in self.coils:
            if id(coil) in self._slide_coils:
                continue
            on_rotor = coil.winding & sliding.rotor
            if on_rotor.any() and (coil.winding & ~sliding.rotor).any():
                raise ValueError(f"{own}: coil '{coil.name}' has its winding on both sides of the sliding surface")
            if natural is None:   # nodes on outer faces with a free tangential A (all but the insulation faces)
                from ...fem.mesh3d import interface_faces
                faces = np.setdiff1d(interface_faces(mesh, solved), self.outer_faces[self._face_kind == 0])
                natural = np.zeros(mesh.n_points, dtype=bool)
                natural[mesh.faces[faces]] = True
            other = (solved & ~sliding.rotor) if on_rotor.any() else sliding.rotor
            moved = drive_off_side(mesh, coil.per_ampere, other, natural, f"{label}: coil '{coil.name}'", sliding.cut)
            if moved is not coil.per_ampere:
                reached = self._coil_touched_faces(coil.winding, moved) ^ self._coil_touched_faces(coil.winding,
                                                                                                    coil.per_ampere)
                if reached - sliding.cut_faces:
                    raise ValueError(f"{own}: coil '{coil.name}': its drive field moved off the "
                                     f"{'stator' if on_rotor.any() else sliding.body} reaches other mirror / periodic "
                                     'faces: keep the coil hole off the other side of the sliding surface')
                coil.per_ampere = moved
            coil.load = self._curl_load(coil.per_ampere)   # on the split map
            self._slide_coils.add(id(coil))

    def _slide_reset(self) -> np.ndarray:
        """Build: the held dofs, a fresh reduction cache and the reduction of the rotor position at self.time; returns
        the free dofs (one set for every position)."""
        self._slide_held = self._held_dofs()
        self._slide_reductions = {}
        self._free = None
        slot = self._sliding.slot_of(self._sliding.whole)   # the committed position (rest: the initial one)
        free, self._reduction = self._slide_reduction(slot)
        self._slide_slot = slot
        return free

    def _slide_reduction(self, slot) -> tuple:
        """(free dofs, MasterSlaveReduction) of the ties at position `slot`: the copies attached to the base classes
        (PeriodicConstraints.attached; coupling 'interpolated': SlidingInterface3D.tie_reduction, several entries per
        copy), the held dofs propagated; kept per position with cache_factors. ValueError
        when the free set or the unknown count differs from the build's (a held face whose image is free)."""
        kept = self._slide_reductions.get(slot)
        if kept is not None:
            return self._free, kept
        if self._sliding.interpolated:
            free, reduction = self._sliding.tie_reduction(slot, self._slide_base, self._slide_held)
        else:
            constraints = self._slide_base.attached(*self._sliding.pairs(slot, self._label()))
            values = np.full(self.dofs.n_dofs, np.nan)
            values[self._slide_held] = 0.0
            free, reduction = np.flatnonzero(np.isnan(constraints.propagate(values))), None
        if self._free is not None:
            if not np.array_equal(free, self._free):
                raise ValueError(f"{self._label()}: sliding interface '{self._sliding.name}': at position {slot} other "
                                 'dofs are held than at the build (a held face on the sliding surface meets a free '
                                 'one when turned): give the window faces the surface reaches one face condition')
            free = self._free
        if reduction is None:
            reduction = constraints.reduction(free)
        if self._reduction is not None and self._free is not None and reduction.n_reduced != self._reduction.n_reduced:
            raise RuntimeError(f'{self._label()}: the sliding ties changed the unknown count ({reduction.n_reduced} '
                               f'vs {self._reduction.n_reduced})')
        if not self._sliding.cache_factors:
            self._slide_reductions.clear()
        self._slide_reductions[slot] = reduction
        return free, reduction

    def _slide_to(self, whole) -> None:
        """The ties (reduction) of the rotor at mesh position `whole` (pitches from the drawn one)."""
        slot = self._sliding.slot_of(whole)
        if slot == self._slide_slot:
            return
        _, self._reduction = self._slide_reduction(slot)
        self._expect_order(self._free, self._border_rows)
        self._slide_slot = slot
        self._operator_key = None
        self._voltage_responses = None

    def _turning_step(self, time, dt, dt_previous, coefficients=None) -> _Attempt3D:
        """The solved step of a dynamic sliding rotor for _accept / _discard (called by _attempt; sliding3d header): the
        field's mesh position m at `time` with the backward-Euler motion (RigidRotor.speed_after on the whole-machine
        torque window_mirror_factor x _slide_torque of the field solved at m); the motion waits in _slide_pending.
        coefficients: the external circuit's stage of the step (or None), closed anew at every m from the committed
        circuit state. Each trial m is one _attempt (discarded unless it is the last: the circuit's pending stage and
        the port currents with it): r(m) = (theta_n + dt omega(T_em(m))) / pitch - m, accepted when |r| <= 1/2 (the
        field stands within half a pitch of the integrated angle); proposals start from theta_n + dt omega_n, then the
        secant on r, clamped inside the bracket of the tried positions with r > 0 (below) and r < 0 (above). A bracket
        of neighbours without an accepted position (a torque too stiff for the pitch) interpolates the torque linearly
        between them for the motion and puts the field on the neighbour nearest the resulting angle. RuntimeError after
        max_iterations trial positions or when r is not decreasing across the tried positions (a step too long for the
        torque's angle stiffness: reduce time_step). End stops or a return spring (mechanics.travel): theta(T_em) is the
        motion flown between impacts (band_travel), the proposals start from it under the committed torque, stay on the
        positions the stops leave (reachable: r > -1/2 at the first, < 1/2 at the last) and bisect where the secant
        leaves the bracket (r is kinked at impacts); motion_between interpolates between neighbours."""
        sliding, label = self._sliding, self._label()
        mechanics, pitch = sliding.mechanics, sliding.pitch
        first, last = sliding.reachable()
        factor = self.window_mirror_factor
        tried = {}   # position -> (whole-machine torque, motion (theta, omega, TravelStep or None), r)
        attempt, solved = None, None

        def evaluate(whole):
            nonlocal attempt, solved
            if attempt is not None:
                self._discard(attempt)
                attempt = None
            attempt, solved = self._attempt(time, dt, dt_previous, coefficients, position=whole), whole
            self._motion_iterations += 1
            torque = factor * self._slide_torque(self._full(attempt.state), time)
            motion = mechanics.motion_after(time, dt, torque)
            tried[whole] = (torque, motion, motion[0] / pitch - whole)
            return tried[whole][2]

        if mechanics.travel is None:
            whole = int(round((mechanics.theta + dt * mechanics.omega) / pitch))
        else:
            whole = int(min(max(round(mechanics.motion_after(time, dt, factor * sliding.torque)[0] / pitch), first),
                            last))
        lower = upper = previous = chosen = None
        for _ in range(sliding.max_iterations):
            residual = evaluate(whole)
            if abs(residual) <= 0.5:
                chosen = whole
                break
            if residual > 0.0:
                lower = whole if lower is None else max(lower, whole)
            else:
                upper = whole if upper is None else min(upper, whole)
            if lower is not None and upper is not None and upper - lower <= 1:
                if upper < lower:
                    self._discard(attempt)
                    raise RuntimeError(f"{label}: sliding interface '{sliding.name}' at t = {time:.9g} s: the "
                                       f'{sliding.body} {sliding.place_name} residual is not decreasing across the '
                                       f'tried mesh positions {sorted(tried)} '
                                       f"(a step too long for the {sliding.load_name}'s {sliding.place_name} "
                                       'stiffness): reduce time_step')
                break
            if previous is not None and residual != previous[1]:
                proposal = whole - residual * (whole - previous[0]) / (residual - previous[1])
            else:
                proposal = whole + residual
            previous = (whole, residual)
            proposal = int(round(proposal))
            if proposal == whole:
                proposal += 1 if residual > 0.0 else -1
            if mechanics.travel is not None:
                if lower is not None and upper is not None and not lower < proposal < upper:
                    proposal = (lower + upper) // 2
                proposal = int(min(max(proposal, first), last))
            if lower is not None:
                proposal = max(proposal, lower + 1)
            if upper is not None:
                proposal = min(proposal, upper - 1)
            whole = proposal
        else:
            self._discard(attempt)
            raise RuntimeError(f"{label}: sliding interface '{sliding.name}' found no {sliding.body} mesh position at "
                               f't = {time:.9g} s within {sliding.max_iterations} trial positions ({sorted(tried)}): '
                               'raise motion_max_iterations or reduce time_step')
        if chosen is not None:
            motion = tried[chosen][1]
        else:   # neighbours lower, lower + 1 bracket the root: the torque between them, linear in the angle
            torque_low, _, residual_low = tried[lower]
            torque_up, _, residual_up = tried[upper]
            if mechanics.travel is None:
                share = residual_low / (residual_low - residual_up)
                motion = mechanics.motion_after(time, dt, torque_low + share * (torque_up - torque_low))
            else:
                motion = sliding.motion_between(time, dt, lower, (torque_low, residual_low), (torque_up, residual_up))
            chosen = min(max(int(round(motion[0] / pitch)), lower), upper)
        if chosen != solved:
            evaluate(chosen)
        self._slide_pending = (chosen, *motion)
        return attempt

    @property
    def _spinning(self):
        """The dynamic moving conductor (at most one), else None."""
        return next((region for region in self.moving if region.mechanics is not None), None)

    def _set_spin(self, region, omega) -> None:
        """The dynamic region at omega [rad/s; a translation m/s]: its speed, the Peclet check (_check_peclet) and the
        motion / streamline terms (_assemble_motion; the operator and its factor are rebuilt at the next attempt), and
        their action on the external fields' lift where the region reaches held faces (_bind_lift_stiffness)."""
        speed = omega / region.speed_unit
        if region.speed == speed:
            return
        region.speed = speed
        self._check_peclet(region)
        self._assemble_motion()
        if self._lift_moves:
            self._bind_lift_stiffness()

    def _sync_spin(self, region) -> None:
        """The dynamic region's motion terms at its committed speed (a reset or restored state); unbuilt: the build's
        _bind_motion takes it."""
        if self._host_dirty or region.elements is None:
            region.speed = region.mechanics.omega / region.speed_unit
        else:
            self._set_spin(region, region.mechanics.omega)

    def _spin_step(self, time, dt, dt_previous, coefficients=None) -> _Attempt3D:
        """The solved step of a dynamic moving conductor for _accept / _discard (called by _attempt; motion3d header),
        its step-end speed waiting in _spin_pending: backward Euler on J d omega/dt = T_em - T_load - b omega with the
        field solved at the step-end speed (a translation alike: m dv/dt = F_em - F_load - b v, omega the speed v [m/s],
        T_em the force along the direction). g(omega) = speed_after(T_em(omega)) - omega, T_em the region's Lorentz
        torque about its axis at the field solved with the motion term at omega (motion3d.lorentz_motion_load, x 2 per
        mirror plane the region reaches and x its joined periodic copies: motion3d header); the first trial is the
        committed speed, the second omega + g, then the secant; converged when dt |g| <= motion_tolerance [rad / m] (the
        angle or way the field's speed and the motion's differ by over the step), the field's speed is the committed one
        (its mechanical power is the one booked). Each trial reassembles C (linear in omega) and refactors the operator
        (beside periodic ties P^T K P of the new sum: _constant_operator, and _full gives A on every member of the
        classes); an external field's v x B0 is in both, A being the total potential in the region (held faces: the
        lift's motion term moves along, _set_spin).
        coefficients: the external circuit's stage of the step (or None), closed anew at every trial speed from the
        committed circuit state; every trial but the last is discarded (its pending stage and port currents).
        The motion takes any step length (Eulerian: no mesh position), so the circuit's sub-steps, corners, retakes and
        adaptive steps carry it along (the step error does not judge the speed). FieldNotConverged after max_iterations
        trial speeds (a step too long for the torque's speed stiffness, T_em ~ -k omega with dt k / J >> 1 makes the
        secant slow: reduce time_step; beside a circuit retaken shorter)."""
        region = self._spinning
        mechanics = region.mechanics
        mirror = getattr(self, 'mirror_faces', {}) or {}
        planes = reached_planes(mirror, self._body_touched(region.name), self.domain.mesh.window) if mirror else []
        factor = 2.0 ** len(planes) * region.copies
        degree = 2 * self.order
        previous, tried = None, []
        omega = mechanics.omega
        for _ in range(region.max_iterations):
            attempt = self._attempt(time, dt, dt_previous, coefficients, spin=omega)
            self._motion_iterations += 1
            values = self._full(attempt.state)
            rate = attempt.scale * values - attempt.history / dt
            torque = factor * lorentz_motion_load(self.dofs, values, rate, region, degree)
            residual = mechanics.speed_after(time, dt, torque) - omega
            tried.append((omega, residual))
            if dt * abs(residual) <= region.motion_tolerance:
                self._spin_pending = omega
                return attempt
            self._discard(attempt)
            if previous is not None and residual != previous[1]:
                proposal = omega - residual * (omega - previous[0]) / (residual - previous[1])
            else:
                proposal = omega + residual
            previous = (omega, residual)
            omega = proposal
        quantity, tolerance = (('omega [rad/s]', 'angle_tolerance') if region.motion == 'rotation'
                               else ('v [m/s]', 'position_tolerance'))
        raise FieldNotConverged(f"{self._label()}: dynamic moving conductor '{region.name}' found no step-end speed at "
                                f't = {time:.9g} s within {region.max_iterations} trial speeds ({quantity}, '
                                f'residual: {tried}): raise motion_max_iterations, {tolerance} or reduce '
                                'time_step')

    def _check_sliding(self, permeability, sigma, curve_index, winding) -> None:
        """Build: every element touching the sliding surface is air (sigma 0, linear mu_r 1, no remanence, winding,
        conductor or moving region: the gauge change between the frames lives there, the stress is the vacuum one);
        the Lorentz bodies inside the rotor (their totals turned to the lab; a conductor on both sides raises); the
        surface dofs' rows of K_linear + M_alpha (the tie reaction, _slide_work)."""
        sliding = self._sliding
        own = f"{self._label()}: sliding interface '{sliding.name}'"
        touching = np.flatnonzero(sliding.touching)
        remanent = (np.zeros(touching.size, dtype=bool) if self._remanent is None
                    else self._remanent[touching].any(axis=1))
        not_air = (sigma[touching].any(axis=1) | (curve_index[touching] != -2) | remanent | winding[touching]
                   | (np.abs(permeability[touching] - 1.0) > AIR_TOLERANCE).any(axis=1)
                   | (self._conductor_of[touching] >= 0) | (self._moving_of[touching] >= 0))
        if not_air.any():
            raise ValueError(f'{own}: {int(not_air.sum())} element(s) touching the sliding surface are not air (sigma '
                             '0, linear mu_r 1, no magnet, winding or conductor): mesh an air layer on both sides of '
                             'the surface (the frames\' gauge change and the vacuum stress live there)')
        bodies = [index for index, coil in enumerate(self.coils) if (coil.winding & sliding.rotor).any()]
        for index, conductor in enumerate(self.conductors):
            if (conductor.mask & sliding.rotor).any():
                if (conductor.mask & ~sliding.rotor).any():
                    raise ValueError(f"{own}: solid conductor '{conductor.name}' lies on both sides of the sliding "
                                     'surface')
                bodies.append(len(self.coils) + index)
        self._slide_bodies = tuple(bodies)
        self._slide_rows = np.concatenate([sliding.origins, sliding.copies])
        self._slide_matrix = self._pattern.full(self._curl_data + self._gauge_data)[self._slide_rows]

    def _slide_torque(self, values, time) -> float:
        """Torque [N m] of the drawn window on the rotor of the solution `values` at `time` on the current ties: the
        Maxwell stress (torque_at); coupling 'interpolated': SlidingInterface3D.tie_torque with the reaction on the
        rotor-side copies, whose loads take the port currents of the last coupled solve (a trial's or the accepted
        one's alike; no conductor touches the surface)."""
        sliding = self._sliding
        if not sliding.interpolated:
            return sliding.torque_at(values)
        rows = sliding.copies
        load = self._prescribed_load(time)[rows]
        for coil in self.coils:
            if coil.drive != 'current':
                load += float(np.real(coil.circuit_current)) * coil.load[rows]
        reaction = (self._slide_matrix @ values)[sliding.origins.size:] - load   # (_slide_rows: origins, then copies)
        return sliding.tie_torque(self._slide_slot, values, reaction)

    def _slide_work(self, values, time) -> tuple:
        """(right-point, trapezoid) work of the field on the rotor over the step to `values` (committed terminal values
        of `time`) from the tie reaction R = (K_linear + M_alpha) A - the loads on the surface dofs (P^T R = 0; the
        surface elements are linear air without sigma): W = -(A_n+1 - A_n) . R_n+1 is the dA . R the changed ties
        leave in the step equation (with it the balance closes); the trapezoid -(A_n+1 - A_n) . (R_n + R_n+1) / 2 is
        the energy change of a lossless static step exactly (W lacks the right-point rule's (1/2) dA . K dA): the
        mechanical work booked (the difference joins numerical_dissipation). The first step (no R_n) books W."""
        rows = self._slide_rows
        reaction = self._slide_matrix @ values
        if self._remanence_load is not None:
            reaction -= self._remanence_load[rows]
        for coil in self.coils:
            reaction -= coil.current * coil.load[rows]
        for boundary in self.boundaries:
            if boundary.load is not None:
                reaction -= boundary.factor(time) * boundary.load[rows]
        for conductor in self.conductors:
            reaction += conductor.voltage * conductor.coupling[rows]
        change = values[rows] - self.values[rows]
        right = -float(change @ reaction)
        previous, self._slide_reaction = self._slide_reaction, reaction
        return right, (right if previous is None else -0.5 * float(change @ (previous + reaction)))

    def _check_infinite_transient(self, permeability, sigma, curve_index) -> None:
        """NedelecMagnetics3D._check_infinite_layer, then: no saturating, hysteretic or magnet law (the Newton tangent
        blocks are not mapped), remanence or moving conductor in the layer or beyond it; beside external fields the
        layer centre (the origin of their A0) on every odd mirror plane and every field crossing the layer's natural
        window faces normally (n x H0 = 0: the layer's natural condition holds the reduced field), as
        magnetic_fields_ac_3d."""
        mapping = self._infinite
        label = self._label()
        self._check_infinite_layer(permeability, sigma)
        self._check_infinite_surfaces()
        beyond = (mapping.layer | mapping.outside) & self.window
        if (curve_index[beyond] != -2).any():
            raise ValueError(f'{label}: a saturating, Jiles-Atherton or nonlinear magnet material reaches the '
                             'infinite-element layer: the layer is linear air, keep those materials inside it')
        names = self.domain.materials.property_names()
        for name in REMANENCE_3D_ARRAYS:
            if name in names and np.any(self._host_material(name)[beyond] != 0.0):
                raise ValueError(f'{label}: a remanence ({name}) reaches the infinite-element layer: keep magnets '
                                 'inside it')
        for region in self.moving:
            if (region.mask & beyond).any():
                raise ValueError(f"{label}: moving conductor '{region.name}' reaches the infinite-element layer: keep "
                                 'it inside')
        if not self.external_fields:
            return
        x0, y0, z0, x1, y1, z1 = (float(value) for value in self.domain.mesh.window)
        bounds = ((x0, x1), (y0, y1), (z0, z1))
        tolerance = 1e-9 * self._diagonal
        for face, sign in sorted(self.mirror_faces.items()):
            axis = AXES.index(face[0])
            plane = bounds[axis][0 if face.endswith('lo') else 1]
            if sign < 0 and abs(float(mapping.center[axis]) - plane) > tolerance:
                raise ValueError(f'{label}: the external fields beside infinite elements take A0 = B x (r - c) / 2 '
                                 f'about the layer centre c, which must lie on the antisymmetry plane {face} (n x A0 = '
                                 f'0 there): put the layer centre on it')
        natural = (self._face_kind != 0) & (mapping.layer & self.window)[self._outer_face_owners()]
        for external in self.external_fields:
            for face in FACES_3D:
                tangential = np.delete(external.field, AXES.index(face[0]))
                positions = np.searchsorted(self.outer_faces, self._side_faces[face])
                if np.any(tangential != 0.0) and natural[positions].any():
                    raise ValueError(f"{label}: external field '{external.name}' runs along the natural (perfect "
                                     f'magnetic conductor) face {face} of the infinite-element layer, whose natural '
                                     'condition holds the reduced field there: make the field normal to that face or '
                                     'make it magnetic insulation')

    def _bind_remanence(self, curve_index) -> None:
        """self._remanent = nu B_r (n, 3) and the load int nu B_r . curl W of the elements with a remanence (None
        without); refused on saturating / hysteretic elements (no saturating magnet law) and, overridable, moving
        conductors (B_r would have to move)."""
        self._remanent = self._remanence_load = None
        names = self.domain.materials.property_names()
        if not any(name in names for name in REMANENCE_3D_ARRAYS):
            return
        remanence = np.stack([self._host_material(name) if name in names else np.zeros(self.window.size)
                              for name in REMANENCE_3D_ARRAYS], axis=1)
        remanence = np.where((self.window & (curve_index != MAGNET))[:, None], remanence, 0.0)   # magnets: their law
        if not np.isfinite(remanence).all():
            raise ValueError(f'{self._label()}: remanence must be finite in every window element')
        magnets = remanence.any(axis=1)
        if not magnets.any():
            return
        if (magnets & (curve_index == DISPERSIVE)).any():
            raise ValueError(f'{self._label()}: a remanence in a laminated core or litz winding (their homogenized '
                             'laws have none): no permanent magnet there')
        if (magnets & (curve_index != -2)).any():
            raise ValueError(f'{self._label()}: an element has a remanence beside {SATURATION_ARRAY}, a bh_curve or '
                             'ja_ms: a permanent magnet is linear here (H = nu (B - B_r)); give it mu_dc only')
        if (magnets & (self._moving_of >= 0)).any():
            model_check_of(self.domain).refuse(
                f'{self._label()}: a moving conductor holds a remanence (B_r would have to move with it)',
                FIXED_REMANENCE)
        self._remanent = self._reluctivity * remanence
        elements = np.flatnonzero(magnets)
        degree = 2 * self.order
        _, reference_curls = nedelec_basis_3d(self.order, tetrahedron_rule(degree).points)
        zeros = np.zeros(self.dofs.n_dofs)
        load = np.zeros(self.dofs.n_dofs)
        for start in range(0, elements.size, NONLINEAR_CHUNK):
            chunk = elements[start:start + NONLINEAR_CHUNK]
            _, _, weights = rule_values_3d(self.dofs, zeros, chunk, degree)
            curls = piola_curls_3d(reference_curls, tetrahedron_geometry(self.domain.mesh, chunk))
            scatter_add(load, self.dofs.element_dofs[chunk],
                        np.einsum('mqnc,mc,mq->mn', curls, self._remanent[chunk], weights))
        self._remanence_load = load

    def _bind_external(self) -> None:
        """Lift and couplings of the external fields (ExternalField3D), the held insulation-face rows and their rows
        of K_linear + M_alpha - C and M_sigma (the boundary work); none without external fields. ValueError without an
        insulation face (nothing would hold the field). Beside an infinite-element layer (as magnetic_fields_ac_3d):
        A0 about the layer centre, A the total potential in the inner region and the reduced one (total - A0) on the
        layer's own dofs, the held rows (insulation faces but the layer's outer surface) at inner = A0 on the inner
        region's dofs, and the background load of _infinite_background. Beside a BEM exterior no face is held at A0
        (_bind_exterior_fields). Of all this only the held rows' motion term depends on a moving region's speed (no
        region in the layer; the exterior's loads hold B0 alone): _bind_lift_stiffness, again at each trial speed of a
        dynamic one that reaches them."""
        self._lift_rows = self._lift_stiffness = self._lift_sigma = self._lift_permittivity = None
        self._lift_moves = False
        if not self.external_fields or self._exterior is not None:
            self._layer_lift = None
            self._bind_exterior_fields()
            return
        rows = np.unique(self.dofs.face_dofs(self.outer_faces[self._face_kind == 0]))
        mapping = self._infinite
        if mapping is not None:   # the outer surface stays at the far field (the reduced field 0)
            rows = np.setdiff1d(rows, self._infinite_dofs)
        if rows.size == 0 and mapping is None:
            raise ValueError(f'{self._label()}: an external field needs magnetic_insulation faces (they hold A0); '
                             'every outer face is a perfect magnetic conductor or an applied-field face')
        inner_dofs = None if mapping is None else self.dofs.element_dofs_of(mapping.inner & self.window)
        for external in self.external_fields:
            potential = self._applied_potential_dofs(external.field, centre=None if mapping is None else mapping.center)
            lift = np.zeros(self.dofs.n_dofs)
            if mapping is not None:
                inner = np.zeros(self.dofs.n_dofs)
                inner[inner_dofs] = potential[inner_dofs]
                external.inner = inner
                external.applied, external.background = self._infinite_background(external.field, inner)
                potential = inner   # the held rows: the total A0 inside, the reduced 0 on the layer's own dofs
            else:
                external.inner = external.applied = external.background = None
            lift[rows] = potential[rows]
            external.lift, external.mass = lift, self._sigma_matrix @ lift
            external.permittivity = None if self._permittivity_matrix is None else self._permittivity_matrix @ lift
        self._lift_rows = rows
        spinning = self._spinning
        self._lift_moves = (spinning is not None
                            and bool(np.isin(self.dofs.element_dofs[spinning.elements], rows).any()))
        self._bind_lift_stiffness()
        self._lift_sigma = self._sigma_matrix[rows]
        if self._permittivity_matrix is not None:
            self._lift_permittivity = self._permittivity_matrix[rows]
        if mapping is None:
            self._layer_lift = None
        elif self._layer_lift is None or self._layer_lift.size != self.dofs.n_dofs:
            self._layer_lift = self._inner_lift(self.time) if self.n_steps else np.zeros(self.dofs.n_dofs)

    def _bind_lift_stiffness(self) -> None:
        """K_linear + M_alpha - C (+ the streamline term) at the moving regions' present speeds on the external fields'
        held lift: its product with each lift (the free rows' load, _lift_coupling) and its held rows (the boundary
        work's reaction, _bookkeeping)."""
        data = self._curl_data + self._gauge_data
        if self._velocity_data is not None:
            data = data - self._velocity_data
        if self._upwind_data is not None:
            data = data + self._upwind_data
        stiffness = self._pattern.full(data)
        for external in self.external_fields:
            external.stiffness = stiffness @ external.lift
        self._lift_stiffness = stiffness[self._lift_rows]

    def _bind_exterior_fields(self) -> None:
        """External fields beside a BEM exterior, per unit waveform (edge_exterior3d): the load -(1 / mu0) int (n x B0)
        . W on its faces (background, whose work is all input: applied) and the right-hand side (s / mu0) C A0 of its
        rows for any A0 with curl A0 = B0; nonlinear models: the unknowns' answer to it at a fixed A
        (_exterior_start)."""
        exterior = self._exterior
        for external in self.external_fields:
            positions = np.searchsorted(self.outer_faces, exterior.mesh_faces)
            external.lift = external.stiffness = external.mass = external.permittivity = external.inner = None
            external.background = external.applied = self._field_face_load(positions, external.field / MU0)
            external.exterior = exterior.load(self._applied_potential_dofs(external.field))
            external.exterior_shift = exterior.applied_shift(external.exterior) if self._nonlinear.size else None

    def _exterior_load(self, time) -> np.ndarray:
        """Right-hand side of the BEM exterior's rows at `time` (empty without one)."""
        if self._exterior is None:
            return np.zeros(0)
        load = np.zeros(self._exterior.n_rows)
        for external in self.external_fields:
            load += external.waveform(time) * external.exterior
        return load

    def _committed_factor(self, external) -> float:
        """The waveform factor of an external field at the committed state (0 at rest, before the first step)."""
        return external.waveform(self.time) if self.n_steps else 0.0

    def _exterior_start(self, time) -> np.ndarray:
        """The start value of the BEM exterior's unknowns for the step to `time` (empty without one): the committed
        ones moved with the external fields, so that their rows hold at the committed A and the Newton search runs on
        the reduced step energy (module docstring)."""
        if self._exterior is None:
            return np.zeros(0)
        start = self._exterior.coupled_potential()
        for external in self.external_fields if self._nonlinear.size else ():
            change = external.waveform(time) - self._committed_factor(external)
            if change:
                start += change * external.exterior_shift
        return start

    def _exterior_step(self, solution, time, committed) -> tuple:
        """Commit the BEM exterior's unknowns of an accepted step (EdgeExterior3D.step_work); returns (energy [J]
        outside, the right-point work there, the external fields' part of the input that the rows carry: -sum_k (f_k(t)
        - the committed factor) x . load_k)."""
        applied = -sum((external.waveform(time) - factor) * float(solution @ external.exterior)
                       for external, factor in zip(self.external_fields, committed))
        return (*self._exterior.step_work(solution), applied)

    def _infinite_background(self, field, inner) -> tuple:
        """(applied, background) (n_dofs,) per unit waveform of an external field B0 = field [T] beside the
        infinite-element layer (magnetic_fields_ac_3d._background_load): applied = int_inner curl W . H0 dV (H0 = B0 /
        mu0; the natural window faces of the inner region corrected by +int W . (n x H0) dS, so their condition holds
        the total field) + M_alpha,layer inner, background = applied + K_layer inner (the load: the reduced layer field
        couples to the total one through the layer's matrices; the K part is booked by the layer's right-point work,
        so only `applied` enters input_energy)."""
        mapping = self._infinite
        mesh = self.domain.mesh
        applied_field = np.asarray(field, dtype=np.float64) / MU0
        edge_values = (mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]]) @ applied_field
        load = self._curl_load(edge_values, np.flatnonzero(mapping.inner & self.window))   # Nedelec-1 H0 . dl
        rows = np.flatnonzero((self._face_kind != 0) & mapping.inner[self._outer_face_owners()])
        if rows.size:
            load -= self._field_face_load(rows, applied_field)
        if self._layer_gauge is not None:
            load += self._layer_gauge @ inner
        return load, load + self._layer_curl @ inner

    def _inner_lift(self, time):
        """(n_dofs,) sum_k f_k(t) inner_k of the external fields beside the infinite-element layer, None without."""
        if self._infinite is None or not self.external_fields:
            return None
        lift = np.zeros(self.dofs.n_dofs)
        for external in self.external_fields:
            if external.inner is not None:
                lift += external.waveform(time) * external.inner
        return lift

    def _layer_values(self, values=None, lift=None) -> np.ndarray:
        """A as the infinite-element layer's elements read it (values: default self.values; lift: default the
        committed _layer_lift): values - lift, the reduced potential beside external fields; values itself without."""
        values = self.values if values is None else values
        lift = self._layer_lift if lift is None else lift
        return values if lift is None else values - lift

    def _lift(self, time):
        """(n_dofs,) sum_k f_k(t) A0_k of the external fields at `time`, None without."""
        if self._lift_rows is None:
            return None
        lift = np.zeros(self.dofs.n_dofs)
        for external in self.external_fields:
            lift += external.waveform(time) * external.lift
        return lift

    def _lift_coupling(self, time, scale) -> np.ndarray:
        """(n_dofs,) sum_k f_k(t) (K_linear + M_alpha - C + s M_sigma (+ s^2 M_eps)) A0_k: the free rows' load of
        the held lift."""
        coupling = np.zeros(self.dofs.n_dofs)
        for external in self.external_fields:
            factor = external.waveform(time)
            if factor:
                coupling += factor * (external.stiffness + scale * external.mass)
                if external.permittivity is not None:
                    coupling += (factor * scale * scale) * external.permittivity
        return coupling

    # --- harmonic analysis ----------------------------------------------------------
    def _drive_waveforms(self) -> list:
        """Waveforms of every drive (current / voltage coils and conductors, applied-field faces, external fields);
        ValueError when a circuit drives a device (its sources are not known here)."""
        if any(item.drive == 'circuit' for item in (*self.coils, *self.conductors)):
            raise ValueError(f"{self._label()}: harmonic analysis with period 0 (the drives' period) beside an "
                             'external circuit: give the period')
        return ([item.waveform for item in (*self.coils, *self.conductors)]
                + [boundary.waveform for boundary in self.boundaries]
                + [item.waveform for item in self.external_fields])

    def _bind_harmonics(self) -> None:
        """Resolve the period, name the signals (probes: their feature name or probe_<k>; device series) and build
        the RunningHarmonics and the steady-state rule, seeded at rest (t = 0)."""
        analysis = self._harmonics
        if analysis is None:
            return
        period = analysis.period
        if period == 0.0:
            period = common_period(self._drive_waveforms())
            if period is None:
                raise ValueError(f"{self._label()}: harmonic analysis '{analysis.name}' with period 0 needs drives "
                                 'with one common period (sine or sum-of-sines waveforms of whole orders whose periods '
                                 'divide the longest): give the period')
        analysis.resolved_period = float(period)
        sources, units = {}, {}
        for index, (probe, _element, _reference) in enumerate(self.probes):
            name = self._probe_names[index] or f'probe_{index}'
            sources[name] = ('probe', index)
            units[name] = MAGNETIC_TRANSIENT_3D_FIELD_INFOS[probe.field_component].unit
        series = [(coil.name, ('current', 'voltage', 'flux_linkage')) for coil in self.coils]
        series += [(conductor.name, ('current', 'voltage')) for conductor in self.conductors]
        series += [(region.name, ('power', 'axis_torque') if region.motion == 'rotation' else ('power',))
                   for region in self.moving]
        for owner, keys in series:
            for key in keys:
                sources[f'{owner}_{key}'] = ('scalar', f'{owner}_{key}')
                units[f'{owner}_{key}'] = _SIGNAL_UNITS[key]
        if len(sources) != len(self.probes) + sum(len(keys) for _, keys in series):
            raise ValueError(f"{self._label()}: harmonic analysis '{analysis.name}': two probes / series share a name")
        analysis.sources, analysis.units = sources, units
        self._seed_harmonics()

    def _seed_harmonics(self) -> None:
        """Fresh sums (and NaN fields) with the rest state at t = 0 as the first sample; refused after a step."""
        analysis = self._harmonics
        if self.n_steps:
            raise ValueError(f"{self._label()}: harmonic analysis '{analysis.name}' must start at rest (t = 0)")
        arguments = (analysis.resolved_period, analysis.n_harmonics, analysis.n_periods)
        analysis.field_sums = RunningHarmonics(*arguments, shape=(self.elements.size,))
        analysis.signals = {name: RunningHarmonics(*arguments) for name in analysis.sources}
        analysis.field_sums.add(0.0, np.zeros(self.elements.size))
        for signal in analysis.signals.values():
            signal.add(0.0, 0.0)
        analysis.steady = PeriodicSteadyState({analysis.field: analysis.field_sums, **analysis.signals},
                                              analysis.tolerance, stop_enabled=analysis.stop_enabled)
        analysis.published = 0
        self._harmonic_values = {}

    def _feed_harmonics(self, time, probe_values) -> None:
        """Add the accepted step's samples; publish the harmonic fields when a window closed."""
        analysis = self._harmonics
        field = analysis.field
        if field[0] == 'H':
            values = self._mean_field[self.elements, AXES.index(field[-1])]
        else:
            values = self._element_values[field][self.elements]
        analysis.field_sums.add(time, values)
        scalars = self.scalars()
        for name, signal in analysis.signals.items():
            kind, key = analysis.sources[name]
            signal.add(time, probe_values[key] if kind == 'probe' else scalars[key])
        analysis.steady.update()
        if analysis.field_sums.closed_windows != analysis.published:
            self._publish_harmonic_fields()

    def _publish_harmonic_fields(self) -> None:
        """The field maps of the harmonic analysis's latest closed window (NaN outside the solved elements)."""
        analysis = self._harmonics
        dc, amplitudes, phases = analysis.field_sums.table()
        harmonic = {}
        for name, part in zip(HARMONIC_FIELD_NAMES, (dc, amplitudes[analysis.field_order - 1],
                                                     np.radians(phases[analysis.field_order - 1]))):
            harmonic[name] = np.full(self.window.size, math.nan)
            harmonic[name][self.elements] = part
        self._harmonic_values = harmonic
        analysis.published = analysis.field_sums.closed_windows

    def _harmonic_state(self):
        analysis = self._harmonics
        if analysis is None or analysis.field_sums is None:
            return None
        steady = analysis.steady
        return (analysis.field_sums.state(), {name: signal.state() for name, signal in analysis.signals.items()},
                (steady._seen, steady._held, steady.reached, steady.time), analysis.published,
                {name: values.copy() for name, values in self._harmonic_values.items()})

    def _restore_harmonics(self, state) -> None:
        analysis = self._harmonics
        if (state is None) != (analysis is None or analysis.field_sums is None):
            raise ValueError(f'{self._label()}: a saved state and this build disagree on the harmonic analysis')
        if state is None:
            return
        field_state, signal_states, steady_state, analysis.published, values = state
        analysis.field_sums.restore(field_state)
        for name, signal in analysis.signals.items():
            signal.restore(signal_states[name])
        steady = analysis.steady
        steady._seen, steady._held, steady.reached, steady.time = steady_state
        self._harmonic_values = {name: array.copy() for name, array in values.items()}

    def _bind_motion(self, sigma_eddy, winding, curve_index, initial, permeability) -> None:
        """Elements (those with sigma_dc > 0 on some axis: a warning when the region holds others, which are left
        standing still), refusals (overlaps, no conducting element, the Peclet limit without stabilization, a
        mirror-plane or periodic-cut misfit, a region not invariant under its motion; a dynamic region beside a
        dynamic sliding interface), a dynamic region's joined periodic copies and the motion term C
        (motion3d.velocity_blocks, on the post-processing rule) of the moving regions: per region its C data (a dynamic
        region's at 1 rad/s or 1 m/s, scaled by its trial speed in _assemble_motion) and its conductivity / permeability
        for the streamline term; the sums through _assemble_motion. None without; the factor turns LU with motion (C is
        nonsymmetric). initial: (n,) the initial relative permeability (the Peclet number's); permeability: (n, 3) the
        per-axis mu_dc."""
        self._moving_of = np.full(self.window.size, -1, dtype=np.int64)
        self._velocity_data = self._velocity_matrix = None
        self._upwind_data = self._upwind_matrix = None
        self._motion_parts = []
        self._peclet_warned = set()
        self._factor.symmetric = not self.moving   # (cached factors are dropped by the build: _new_factor)
        if not self.moving:
            return
        mirror = getattr(self, 'mirror_faces', {}) or {}   # MirrorTotals (the mirror-plane base), else none
        self._motion_initial, self._motion_sigma = initial, sigma_eddy
        for index, region in enumerate(self.moving):
            elements = np.flatnonzero(region.mask)
            clash = (winding[elements] | (self._conductor_of[elements] >= 0) | (curve_index[elements] == HYSTERETIC)
                     | (curve_index[elements] == MAGNET) | (self._moving_of[elements] >= 0))
            if clash.any():
                raise ValueError(f"{self._label()}: moving conductor '{region.name}' overlaps a coil winding, a solid "
                                 'conductor, a Jiles-Atherton material or nonlinear magnet (its state would have to '
                                 'move with it) or another moving conductor')
            conducting = sigma_eddy[elements].any(axis=1)
            check_conducting(self, f"{self._label()}: moving conductor '{region.name}'", conducting,
                             'sigma_dc > 0', 'they stand still and carry no motional current; the shape that must '
                             'repeat under the motion is that of the conducting elements')
            elements = elements[conducting]
            moving = np.zeros(self.window.size, dtype=bool)
            moving[elements] = True
            region.elements, region.sigma = elements, sigma_eddy[elements]
            # dynamic: at 1 rad/s or 1 m/s (also for the checks of its motion: it may start from rest)
            sweep = region if region.mechanics is None else replace(region, speed=1.0 / region.speed_unit)
            if self._exterior is not None:
                self._exterior.check_motion((sweep,))
            if region.mechanics is not None:
                if self._sliding is not None and self._sliding.dynamic:
                    raise ValueError(f"{self._label()}: dynamic moving conductor '{region.name}' beside the dynamic "
                                     f"sliding interface '{self._sliding.name}': one equation of motion per physics")
                region.speed = region.mechanics.omega / region.speed_unit   # the committed one (rest: the initial one)
            self._check_peclet(region)
            touched = self._body_touched(region.name)
            if mirror:
                refuse_mirror_misfit(sweep, touched & set(mirror), self._label())
            if self._periodic_conditions:
                points = self.domain.mesh.points[np.unique(self.domain.mesh.tets[elements])]
                refuse_unrepeated_motion(sweep, points, self._periodic_conditions, touched, self._label())
                if region.mechanics is not None:
                    region.copies = joined_copies(sweep, points, self._periodic_conditions, touched)
            if region.check_invariance:
                refuse_variant_region(self.domain, replace(sweep, mask=moving), elements, self.outer_faces,
                                      self._touched_sides(moving), sigma_eddy[elements],
                                      permeability[elements[curve_index[elements] < 0]], self._label())
            self._moving_of[elements] = index
            self._body_of[elements] = len(self.coils) + len(self.conductors) + index
            data = self._pattern.zeros()
            for start in range(0, elements.size, ASSEMBLY_CHUNK):
                chunk = elements[start:start + ASSEMBLY_CHUNK]
                self._pattern.add_elements(data, self.dofs.element_dofs[chunk],
                                           velocity_blocks(self.dofs, sigma_eddy, chunk, sweep, 2 * self.order))
            self._motion_parts.append([data, None])
        self._assemble_motion()

    def _check_peclet(self, region) -> None:
        """The region's largest element Peclet number at its current speed: above max_peclet a ValueError without
        stabilization; with it a warning once per region (finalize_warnings at the build, runtime_warnings when a
        dynamic region speeds up past it)."""
        warning = check_peclet(region, self.domain.mesh, self._motion_initial[region.elements], self._label())
        if warning is not None and region.name not in self._peclet_warned:
            self._peclet_warned.add(region.name)
            self.runtime_warnings.append(warning)

    def _assemble_motion(self) -> None:
        """Sum the moving regions' motion terms into _velocity_data / _velocity_matrix (a dynamic region's unit-speed C
        x its speed in rad/s or m/s) and their streamline terms into _upwind_data / _upwind_matrix (None without one;
        recomputed for a dynamic region at its speed); the operator is rebuilt at the next attempt. One prescribed region
        shares its arrays with the sums (nothing mutates them in place)."""
        data = upwind = None
        for region, part in zip(self.moving, self._motion_parts):
            term = part[0] if region.mechanics is None else (region.speed * region.speed_unit) * part[0]
            data = term if data is None else data + term
            if region.stabilization != 'streamline':
                continue
            if part[1] is None or region.mechanics is not None:
                part[1] = self._pattern.zeros()
                for start in range(0, region.elements.size, ASSEMBLY_CHUNK):
                    chunk = region.elements[start:start + ASSEMBLY_CHUNK]
                    self._pattern.add_elements(part[1], self.dofs.element_dofs[chunk], streamline_blocks(
                        self.dofs, self._motion_sigma, self._motion_initial, chunk, region, 2 * self.order))
            upwind = part[1] if upwind is None else upwind + part[1]
        self._velocity_data = data
        self._velocity_matrix = self._pattern.full(data)
        self._upwind_data = upwind
        self._upwind_matrix = None if upwind is None else self._pattern.full(upwind)
        self._operator_key = None
        self._voltage_responses = None
        self._drop_operator_cache()   # (kept per-position operators beside a sliding interface hold the old C)

    # --- operator -------------------------------------------------------------------
    def _bordered_matrix(self, reduced, scale):
        """The reduced operator bordered by one row / column per current- or circuit-driven conductor (unknown q = V /
        s, s = c0 / dt): column s c[free] (P^T with periodic ties), diagonal s G_c (symmetric)."""
        if not self._bordered:
            return reduced
        import scipy.sparse   # lazy (module rule)
        columns = scipy.sparse.csr_matrix(np.stack([scale * self._solve_vector(conductor.coupling)
                                                    for conductor in self._bordered], axis=1))
        diagonal = scipy.sparse.diags([scale * conductor.conductance for conductor in self._bordered])
        return scipy.sparse.bmat([[reduced, columns], [columns.T, diagonal]], format='csr')

    @property
    def _n_border(self) -> int:
        """Rows after the field unknowns: the bordered conductors', then a BEM exterior's."""
        return len(self._bordered) + (0 if self._exterior is None else self._exterior.n_rows)

    def _factor_solve(self, rhs) -> np.ndarray:
        """Real host solution of the current step operator (self._matrix, bordered by a BEM exterior) through its
        factor. The extended matrix, which holds the dense block, is formed only where the factor reads it: the first
        solve of a revision, and later ones while they re-solve it on an older factor (Newton tangents)."""
        factor, revision, matrix = self._factor, self._operator_revision, self._matrix
        if self._exterior is not None and factor.revision != revision:
            if self._extended is None:
                self._extended = self._exterior.extend(matrix, self._free)
            matrix = self._extended
        solution = np.real(to_host(factor.solve(matrix, rhs, revision)))
        if factor.revision == revision:
            self._extended = None
        return solution

    def _operator_product(self, matrix, vector) -> np.ndarray:
        """matrix (an operator of _bordered_matrix) @ vector, with a BEM exterior's rows and columns."""
        return matrix @ vector if self._exterior is None else self._exterior.product(matrix, vector, self._free)

    def _constant_operator(self, scale):
        """(data, bordered reduced matrix) of the constant part K_linear + M_alpha + s M_sigma - C (the motion term;
        + border), rebuilt when s = c0 / dt changes. A linear model beside a circuit on a host back end
        (_caches_operators) keeps the last OPERATOR_CACHE_SIZE operators with their factors (LRU keyed by s, the
        circuit's port responses keyed alike; the surface terms' blocks K + s D + Y(s) T depend on s alone and are
        fixed between builds, so the key covers them): a recurring dt (the adaptive ladder time_step / 2^k, the fixed
        step after a landing) reuses its factorisation. The key is s rounded (operator_cache.scale_key): ulp jitter of a
        landing dt reuses the operator built at the first s of the key. The matrix is on the solve's unknowns (P^T K P
        beside periodic ties: _reduced), so a kept operator carries its reduction (a build drops the cache). The
        laminated cores' / litz windings' tensors nu(s) are a function of s alone too (_region_blocks)."""
        key = scale_key(scale) if self._sliding is None else (scale_key(scale), self._slide_slot)   # per position
        if self._operator_key == key:
            return self._constant
        caching = self._caches_operators()
        entry = self._operator_cache.get(key) if caching else None
        if entry is not None:
            self._constant, self._factor, self._operator_key = entry.constant, entry.factor, key
            self._matrix, self._operator_revision, self._voltage_responses = entry.constant[1], entry.revision, None
            self._extended = None
            if self.circuit is not None:
                self.circuit.operator_changed(key)
            return self._constant
        data = self._curl_data + self._gauge_data + scale * self._sigma_data
        if self._permittivity_data is not None:   # displacement current: (c0 / dt)^2 M_eps
            data += (scale * scale) * self._permittivity_data
        if self._velocity_data is not None:
            data -= self._velocity_data
        if self._upwind_data is not None:   # the streamline term (motion3d.streamline_blocks)
            data += self._upwind_data
        if self._surfaces is not None:   # K + s D + Y(s) T: fixed between builds, a function of s alone (the key)
            self._surfaces.add_blocks(self._pattern, data, self._surface_group, scale)
        if self._dispersive:   # the laminated cores' / litz windings' step tensors nu(c): a function of s alone
            self._region_blocks(data, scale)
        self._constant = (data, self._bordered_matrix(self._reduced(data), scale))
        self._operator_key = key
        if self._nonlinear.size == 0:
            if caching:
                self._operator_cache.make_room(None if self._sliding is None else self._recurring_operator)
                self._factor = self._new_factor()
                self._set_matrix(self._constant[1], key=key)
                self._operator_cache.put(key, _CachedOperator(self._constant, self._factor, self._operator_revision))
            else:
                self._set_matrix(self._constant[1])
        return self._constant

    def _caches_operators(self) -> bool:
        """Whether _constant_operator keeps several operators: a linear model (the matrix is the constant part)
        beside an external circuit (sub-steps of several dt) on a host back end (cuDSS keeps one factor on its plan:
        device memory). A sliding interface with cache_factors: one operator per distinct rotor position (its
        _bind_sliding sizes the cache), keyed (s, position) as the circuit's port responses: at every position the
        ports are those of its own ties. None beside a dynamic moving conductor: its speed is in the operator but not in
        the key, and no speed recurs (without a key the circuit forgets its responses with every new operator)."""
        if self._spinning is not None:
            return False
        driver = self.circuit is not None if self._sliding is None else self._sliding.cache_factors
        return driver and self._nonlinear.size == 0 and self.host_solver.back_end not in CUDSS_BACK_ENDS

    def _recurring_operator(self, key) -> bool:
        """A cached operator beside a sliding interface that comes back every turn: the c0 / dt of a time_step after a
        time_step. The restarts (backward Euler at a start or circuit corner) give way first: one key outside the full
        cycle of positions would else evict each position just before its turn."""
        return key[0] == self._slide_scale

    def _new_factor(self) -> RecycledFactor:
        return RecycledFactor(self.host_solver, real=True, symmetric=not self.moving)

    def _drop_operator_cache(self) -> None:
        """Forget the cached operators (a build: materials, mesh, motion) and release their factors but the
        current one (it refactorises at its next solve: a new revision)."""
        self._operator_cache.clear(keep=self._factor)

    def _set_matrix(self, matrix, key=None) -> None:
        """The factor's matrix: a new operator revision; the circuit's port responses follow (key: the cache key of
        a kept operator, None: every cached response is stale). A Newton tangent is first re-solved on the kept factor
        (newton_reuse_tolerance; CG on the symmetric Hessian of Phi, the conductors' border included; GMRES with the
        motion term's LU and with a BEM exterior, whose rows make the operator indefinite; a tangent CG cannot take
        fails its checks and refactorises), a linear model's new operator is
        factorised."""
        factor = self._factor
        factor.reuse_tolerance = newton_reuse_tolerance(self.tolerance) if self._nonlinear.size else None
        factor.positive_definite = factor.symmetric and self._exterior is None
        self._matrix, self._extended = matrix, None
        self._revision_count += 1
        self._operator_revision = self._revision_count
        self._voltage_responses = None
        if self.circuit is not None:
            self.circuit.operator_changed(key)

    def _scale_of(self, part, rows=None):
        """The Curie-law table scale of the nonlinear elements `part` (indices into self._nonlinear; then rows of
        them), None without the coupling."""
        if self._nonlinear_scale is None:
            return None
        scale = self._nonlinear_scale[part]
        return scale if rows is None else scale[rows]

    def _points(self, chunk, part, flux) -> tuple:
        """(H (m, q, 3), tangent D (m, q, 6), energy density w (m, q); 0 on hysteretic elements) at the rule-point flux
        of the nonlinear elements chunk = self._nonlinear[part]: constitutive_points on the single-valued curves, the
        Jiles-Atherton rows (a trial of the current pass) on the hysteretic ones."""
        curve = self._nonlinear_curve[part]
        hysteretic = curve == HYSTERETIC
        magnet = curve == MAGNET
        if not (hysteretic.any() or magnet.any()):
            return constitutive_points(flux, curve, self._nonlinear_mu[part], self._nonlinear_polarization[part],
                                       self._curves, self._scale_of(part))
        field = np.empty_like(flux)
        tangent = np.empty(flux.shape[:2] + (6,))
        density = np.zeros(flux.shape[:2])
        if magnet.any():
            field[magnet], tangent[magnet], density[magnet], _ = self._magnet_terms(chunk[magnet], flux[magnet])
            if not hysteretic.any() and magnet.all():
                return field, tangent, density
        single = ~(hysteretic | magnet)
        if single.any():
            field[single], tangent[single], density[single] = constitutive_points(
                flux[single], curve[single], self._nonlinear_mu[part][single],
                self._nonlinear_polarization[part][single], self._curves, self._scale_of(part, single))
        if hysteretic.any():
            field[hysteretic], tangent[hysteretic] = self._hysteresis.evaluate(
                self._hysteretic_position[chunk[hysteretic]], flux[hysteretic])
        return field, tangent, density

    def _nonlinear_terms(self, values, tangents=False, forces=True, first_pass=False) -> tuple:
        """(internal force int H . curl W_i (n_dofs,) or None, energy int w dV of the single-valued elements, per-group
        tangents D (m, q, 6) or None, largest |B| at the rule points) of the nonlinear elements at A = values; one
        hysteresis pass (its trial is the state the step commits when this is the converged A); first_pass: values is
        the accepted A of the step's start (reversible JA tangents: the direction of B is not known yet)."""
        mesh = self.domain.mesh
        dofs = self.dofs
        degree = 2 * self.order
        force = np.zeros(dofs.n_dofs) if forces else None
        energy = peak = 0.0
        stored = [] if tangents else None
        _, _, reference_curls = rule_basis(self.order, degree)
        flat_curls = np.ascontiguousarray(reference_curls.transpose(0, 2, 1)).reshape(-1, dofs.n_local)   # (3 q, n)
        if self._hysteresis is not None:
            self._hysteresis.begin(first_pass, tangents=tangents)
        for start in range(0, self._nonlinear.size, NONLINEAR_CHUNK):
            chunk = self._nonlinear[start:start + NONLINEAR_CHUNK]
            part = slice(start, start + chunk.size)
            _, flux, weights = rule_values_3d(dofs, values, chunk, degree)
            field, tangent, density = self._points(chunk, part, flux)
            energy += float(np.einsum('mq,mq->', density, weights))
            peak = max(peak, float(np.sqrt(np.einsum('mqc,mqc->mq', flux, flux).max(initial=0.0))))
            if forces:   # H pulled back to the reference frame (J^T H / det J), then the shared reference curls
                geometry = tetrahedron_geometry(mesh, chunk)
                pulled = np.einsum('mqc,mcd->mqd', field * weights[..., None],
                                   geometry.jacobian / geometry.determinant[:, None, None])
                scatter_add(force, dofs.element_dofs[chunk],
                            np.einsum('mk,kn->mn', pulled.reshape(chunk.size, -1), flat_curls))
            if tangents:
                stored.append(tangent)
        return force, energy, stored, peak

    def _flux_peak(self, values) -> float:
        """Largest |curl values| at the rule points of the saturating elements (the Newton step measure)."""
        degree = 2 * self.order
        peak = 0.0
        for start in range(0, self._nonlinear.size, NONLINEAR_CHUNK):
            _, flux, _ = rule_values_3d(self.dofs, values, self._nonlinear[start:start + NONLINEAR_CHUNK], degree)
            peak = max(peak, float(np.sqrt(np.einsum('mqc,mqc->mq', flux, flux).max(initial=0.0))))
        return peak

    def _curl_mass(self, elements, free) -> tuple:
        """(max, 2-norm) over the solve's rows (the free dofs, or their periodic class roots: the members' sum) of
        sum_elements int |curl W_i| dV: x |B| / mu0 the size of the force terms int (B / mu0) . curl W_i and int M .
        curl W_i whose cancellation gives a JA or magnet element's internal force."""
        degree = 2 * self.order
        _, _, reference_curls = rule_basis(self.order, degree)
        zeros = np.zeros(self.dofs.n_dofs)
        mass = np.zeros(self.dofs.n_dofs)
        for start in range(0, elements.size, NONLINEAR_CHUNK):
            chunk = elements[start:start + NONLINEAR_CHUNK]
            _, _, weights = rule_values_3d(self.dofs, zeros, chunk, degree)
            curls = piola_curls_3d(reference_curls, tetrahedron_geometry(self.domain.mesh, chunk))
            scatter_add(mass, self.dofs.element_dofs[chunk],
                        np.einsum('mqn,mq->mn', np.sqrt(np.einsum('mqnc,mqnc->mqn', curls, curls)), weights))
        mass = self._restrict(mass[free], absolute=True)
        return float(mass.max(initial=0.0)), float(np.linalg.norm(mass))

    def _tangent_operator(self, constant_data, tangents, scale):
        """Bordered reduced matrix of the constant data plus the saturating elements' tangent blocks."""
        data = constant_data.copy()
        degree = 2 * self.order
        for group, start in enumerate(range(0, self._nonlinear.size, NONLINEAR_CHUNK)):
            chunk = self._nonlinear[start:start + NONLINEAR_CHUNK]
            self._pattern.add(data, group, nedelec_curl_tangent_blocks_3d(self.dofs, tangents[group], chunk, degree))
        return self._bordered_matrix(self._reduced(data), scale)

    @property
    def _n_unknowns(self) -> int:
        """Field unknowns of the solve: the free dofs, or their periodic class roots."""
        return self._free.size if self._reduction is None else self._reduction.n_reduced

    def _solve_vector(self, vector) -> np.ndarray:
        """A full-numbering (n_dofs,) vector (a load, a port column) on the solve's field unknowns: its free rows,
        summed onto the class roots with the tie signs (P^T) beside periodic ties."""
        return self._restrict(vector[self._free])

    def _reduced(self, data):
        """Host CSR of the solve's field unknowns of pattern data: the free block (FixedPatternCsr.reduced), P^T K P
        on the class roots beside periodic ties (the reduction keeps its slot map on the fixed pattern)."""
        matrix = self._pattern.reduced(data)
        return matrix if self._reduction is None else self._reduction.reduce(matrix)

    # --- time step ------------------------------------------------------------------
    def _prescribed_load(self, time) -> np.ndarray:
        """(n_dofs,) current-driven coil, applied-field, voltage-driven conductor (-V c), remanence loads and the
        external fields' background load beside an infinite-element layer or a BEM exterior at `time` (the remanence
        load is constitutive: the bookkeeping books it with H = nu (B - B_r), not as input)."""
        load = np.zeros(self.dofs.n_dofs) if self._remanence_load is None else self._remanence_load.copy()
        for coil in self.coils:
            if coil.drive == 'current':
                load += coil.prescribed(time) * coil.load
        for boundary in self.boundaries:
            if boundary.load is not None:
                load += boundary.factor(time) * boundary.load
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                load -= conductor.prescribed(time) * conductor.coupling
        for external in self.external_fields:
            if external.background is not None:
                load += external.waveform(time) * external.background
        return load

    def _port_load(self) -> np.ndarray:
        """The unknown-space load of the last solve's port currents (voltage / circuit coils, circuit conductors):
        frozen in the line search."""
        n_free = self._n_unknowns
        load = np.zeros(n_free + self._n_border)
        for coil in self.coils:
            if coil.drive != 'current':
                load[:n_free] += float(np.real(coil.circuit_current)) * self._solve_vector(coil.load)
        for position, conductor in enumerate(self._bordered):
            if conductor.drive == 'circuit':
                load[n_free + position] += float(np.real(conductor.circuit_current)) / conductor.current_factor
        return load

    def _port_currents(self) -> np.ndarray:
        """Real port currents of the last coupled solve: voltage / circuit coils, then circuit conductors (empty
        without)."""
        return np.array([float(np.real(coil.circuit_current)) for coil in self.coils if coil.drive != 'current']
                        + [float(np.real(conductor.circuit_current)) for conductor in self.conductors
                           if conductor.drive == 'circuit'])

    def _currents_settled(self, before, after) -> bool:
        """The port currents changed by <= the Newton tolerance relative to their size (+ the circuit's current
        tolerance) over one coupled solve (as magnetic_fields_transient)."""
        if not after.size:
            return True
        size = max(float(np.abs(after).max()), float(np.abs(before).max()))
        return float(np.abs(after - before).max()) <= self.tolerance * size + CIRCUIT_CURRENT_ATOL

    def _solve_system(self, rhs) -> np.ndarray:
        """Real solution of the current operator for rhs (free dofs, conductor rows) with the voltage-driven coils
        closed (circuit_solve's extra rows carry their drive _voltage_drive) and the external circuit closed around
        that (core.circuit, the step's stage _stage); writes the voltage coils' circuit_current."""
        driven = self._voltage_coils
        if driven:
            rhs = np.concatenate((rhs, self._voltage_drive))
        if self.circuit is not None:
            stage = self._stage
            solution = np.real(self.circuit.solve_transient(self, None, rhs, stage.time, stage.dt,
                                                            coefficients=stage))
        else:
            solution = self.circuit_solve(rhs)
        if not driven:
            return solution
        size = solution.size - len(driven)
        for coil, current in zip(driven, solution[size:]):
            coil.circuit_current = complex(current)
        return solution[:size]

    def _voltage_system(self) -> tuple:
        """(responses X = K^-1 C (free + border rows, per voltage coil), the impedance Z = s C^T X + R_dc (a litz coil:
        R_dc x its skin ladder's gain, a function of s too)) of the voltage-driven coils on the current operator
        (cached per operator revision; s fixed per revision)."""
        if self._voltage_responses is None or self._voltage_responses[0] != self._operator_revision:
            scale = self._step_context[0]
            n_free = self._n_unknowns
            columns = np.zeros((n_free + self._n_border, len(self._voltage_coils)))
            for position, coil in enumerate(self._voltage_coils):
                columns[:n_free, position] = self._solve_vector(coil.load)
            responses = np.stack([self._factor_solve(columns[:, position]) for position in range(columns.shape[1])],
                                 axis=1)
            impedance = scale * (columns[:n_free].T @ responses[:n_free]) + np.diag(
                [coil.resistance * (1.0 if coil.skin is None else coil.skin.gain) for coil in self._voltage_coils])
            self._voltage_responses = (self._operator_revision, responses, impedance)
        return self._voltage_responses[1:]

    def _attempt(self, time, dt, dt_previous, coefficients=None, position=None, spin=None) -> _Attempt3D:
        """Solve one step to `time` over dt from the committed state (dt_previous None: backward Euler, else the
        scheme's variable step; coefficients: the circuit's StageCoefficients of the step, required with a circuit;
        position: a dynamic sliding rotor's trial mesh position, None beside one: _turning_step finds it by attempts at
        trial positions and returns the last; spin: a dynamic moving conductor's trial speed [rad/s; m/s], alike by
        _spin_step): the linear solve or the Newton loop. Touches only the step's scratch (step context, lift, motion
        term, operator and factor, the port currents, the hysteresis trial, the circuit's pending stage),
        never the committed state: _accept commits it, _discard drops it. FieldNotConverged / CircuitNotConverged when
        Newton fails."""
        if self._host_dirty:
            self._build()   # (puts a dynamic moving conductor at its committed speed)
        spinning = self._spinning
        if spinning is not None:
            if spin is None:
                return self._spin_step(time, dt, dt_previous, coefficients)
            self._spin_pending = None   # _spin_step sets the accepted one
            self._set_spin(spinning, spin)
        if self._sliding is not None:   # the ties of the rotor position at the step end
            sliding = self._sliding
            if sliding.dynamic:
                if position is None:
                    return self._turning_step(time, dt, dt_previous, coefficients)
                self._slide_pending = None   # _turning_step sets the accepted one
            else:
                position = sliding.locked(time, self._label(), model_check_of(self.domain))
                self._slide_pending = (position, *sliding.prescribed(time))
            self._slide_to(position)
        currents = self._committed_currents
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, self.time_scheme)
        scale = c0 / dt
        if weight_previous and (self._previous is None
                                or abs(self._dt_previous - dt_previous) > 1e-9 * dt_previous):
            raise RuntimeError(f'{self._label()}: a BDF2 step with dt_previous {dt_previous:.9g} s but the field '
                               f'history step is {self._dt_previous} s')
        history = weight * self.values
        if weight_previous:
            history = history + weight_previous * self._previous
        self._step_context = (scale, dt, history)
        if self.circuit is not None:
            if coefficients is None:
                raise RuntimeError(f'{self._label()}: a step beside the external circuit needs its stage coefficients')
            if abs(coefficients.c - scale) > 1e-12 * scale:   # the same core.time_stepping formula on both sides
                raise RuntimeError(f'{self._label()}: circuit stage coefficient {coefficients.c:.17g} 1/s against '
                                   f'the field c0 / dt {scale:.17g} 1/s')
        self._stage = coefficients
        lift = self._step_lift = self._lift(time)
        self._begin_dispersive(scale, dt, weight, weight_previous, history)
        if self._voltage_coils:   # the voltage coils' extra rows of circuit_solve (a litz coil: + R_dc u of its skin)
            self._voltage_drive = np.array([coil.prescribed(time) + float(coil.load @ history) / dt
                                            - (0.0 if lift is None else scale * float(coil.load @ lift))
                                            + (0.0 if coil.skin is None else coil.resistance * coil.skin.offset)
                                            for coil in self._voltage_coils])
        self._last_force = None
        load = self._prescribed_load(time) + (self._sigma_matrix @ history) / dt
        rates = None
        if self._permittivity_matrix is not None:   # the rate's history and the step's displacement load
            rates = rate_history(weight, weight_previous, self._rate, self._previous_rate, self._label())
            load += displacement_load(self._permittivity_matrix, scale, dt, history, rates)
        surface = None
        if self._surfaces is not None:   # D h_A / dt and the impedance branch histories: part of the step's load
            surface_load, surface = self._surfaces.step_load(scale, dt, history, weight, weight_previous)
            load += surface_load
        if lift is not None:   # the held external-field lift moves to the right-hand side
            load -= self._lift_coupling(time, scale)
        if self._dispersive_load is not None:   # the dispersive laws' history part int curl W . offset dV
            load += self._dispersive_load
        border = np.array([(conductor.prescribed(time) if conductor.drive == 'current' else 0.0)
                           + float(conductor.coupling @ history) / dt
                           - (0.0 if lift is None else scale * float(conductor.coupling @ lift))
                           for conductor in self._bordered])
        rhs = np.concatenate((self._solve_vector(load), border, self._exterior_load(time)))
        constant_data, constant = self._constant_operator(scale)
        free_values = self.values[self._free]   # the start value: on the class roots with periodic ties
        state = np.concatenate((free_values if self._reduction is None else self._reduction.masters(free_values),
                                [conductor.voltage / scale for conductor in self._bordered],
                                self._exterior_start(time)))
        if self._nonlinear.size == 0:
            state = self._solve_system(rhs)
            iterations = 1
        else:
            state, iterations = self._newton(state, rhs, constant_data, constant, scale, time)
        return _Attempt3D(state, iterations, history, scale, time, dt, currents, surface, rates)

    def _accept(self, attempt) -> tuple:
        """Commit an _attempt (nothing solved in between): the circuit (returns its flipped switches), a dynamic moving
        conductor's motion, the hysteresis trial of the last Newton pass (the converged A), the magnet caps, then
        _finish_step (terminal values, fields, energies, the moving regions' power, the BDF history)."""
        flipped = () if self.circuit is None else self.circuit.commit()
        spinning = self._spinning
        if spinning is not None:   # the motion (before the step recorders read it)
            if self._spin_pending is None:
                raise RuntimeError(f'{self._label()}: a dynamic moving conductor step accepted without its motion')
            omega, self._spin_pending = self._spin_pending, None
            mechanics = spinning.mechanics
            mechanics.commit(attempt.time, attempt.dt, mechanics.theta + attempt.dt * omega, omega)
        old_hysteresis = None
        if self._hysteresis is not None:   # the last Newton pass was at the converged A
            old_hysteresis = self._hysteresis.state
            self._hysteresis.commit()
        self._newton_iterations += attempt.iterations
        values = self._full(attempt.state)
        magnet_jump = self._commit_magnets(values)   # before _publish: w_mag and energy take the new caps
        self._finish_step(values, attempt.state[self._n_unknowns:], attempt.history, attempt.scale, attempt.time,
                          attempt.dt, old_hysteresis, magnet_jump, attempt.surface, attempt.rates)
        self._end_dispersive()
        for recorder in self.step_recorders:
            recorder.record(self)
        return flipped

    def _discard(self, attempt) -> None:
        """Drop an _attempt (rejected or retaken): the circuit's pending step, a dynamic moving conductor's pending
        speed (the next attempt starts from the committed one), the port currents back to the committed ones (the
        hysteresis trial is redone by the next attempt's first pass)."""
        if self.circuit is not None:
            self.circuit.discard()
        self._spin_pending = None
        self._release_step(attempt.currents)

    @property
    def _committed_currents(self) -> tuple:
        """The port currents (circuit_current) of the coils, then the conductors, as committed."""
        return tuple(item.circuit_current for item in (*self.coils, *self.conductors))

    def _release_step(self, currents) -> None:
        """Port currents back to `currents` (_committed_currents before an attempt that is not accepted); the step
        context of the laminated cores / litz windings ends."""
        self._end_dispersive()
        for item, current in zip((*self.coils, *self.conductors), currents):
            item.circuit_current = current

    def _full(self, state, lift=True) -> np.ndarray:
        """Full dof vector of the solve's unknowns (prolongated through the periodic ties), with the step's
        external-field lift on the held rows (lift)."""
        values = np.zeros(self.dofs.n_dofs)
        values[self._free] = self._prolong(state[:self._n_unknowns])
        if lift and self._step_lift is not None:
            values[self._lift_rows] = self._step_lift[self._lift_rows]
        return values

    def _newton(self, state, rhs, constant_data, constant, scale, time) -> tuple:
        """Newton on Phi(x) = W(A) + x^T C x / 2 - (rhs + port loads) . x (C the constant operator, with a BEM
        exterior's rows: module docstring): exact tangent,
        Armijo backtracking (halving down to MIN_STEP; with Jiles-Atherton elements the residual-norm search
        _residual_step and the JA sub-increment tangent instead, the reversible one in the first pass; with moving
        conductors also that search: the motion term is nonsymmetric, so Phi does not exist), stop when the relative
        residual max |R| / max(|loads|, |internal force|) (plus the round-off floor FIELD_ROUNDING max |B| / mu0 int
        |curl W_i| over the JA and magnet elements) and the relative flux change max |curl s d| / max |B| (rule points
        of the saturating elements) are both <= tolerance, and the port currents (voltage / circuit coils, circuit
        conductors) of the coupled solve changed by <= tolerance x their size + the circuit's ABSTOL
        (_currents_settled; the line search keeps them frozen); FieldNotConverged otherwise. Never a change of A
        itself: its gradient part is fixed only by the
        tiny gauge mass, so every solve moves it by ~ cond x eps |A| (1e-3 at gauge 1e-9) without changing B; the
        nonlinearity sees only B on the saturating elements, the rest is linear (the residual)."""
        n_border = self._n_border
        log = active_log()
        stream = IterationStream(f'{self.name}/newton', self.name, 'solving one time step of the nonlinear B-H '
                                 'laws', 'Newton with a line search on the step energy (hysteresis: on the residual)',
                                 'largest residual / largest load', tolerance=self.tolerance, solve_label='time step')
        port_load = np.zeros_like(rhs)
        change = step_flux = math.inf
        settled = True
        iterations = 0
        while True:
            force, energy, tangents, flux_peak = self._nonlinear_terms(self._full(state), tangents=True,
                                                                       first_pass=iterations == 0)
            if iterations:
                change = step_flux / max(flux_peak, 1e-300)
            internal = np.concatenate((self._solve_vector(force), np.zeros(n_border)))
            loads = rhs + port_load
            constant_state = self._operator_product(constant, state)
            residual = internal + constant_state - loads
            norm_scale = max(float(np.abs(loads).max(initial=0.0)), float(np.abs(internal).max(initial=0.0)), 1e-300)
            largest = float(np.abs(residual).max(initial=0.0))
            relative = largest / norm_scale
            # round-off of JA and magnet fields: where the applied H passes 0 the loads vanish while B stays remanent
            rounding = FIELD_ROUNDING * flux_peak / MU0
            if log is not None:
                log.add(stream, iterations, relative)
            if (iterations and largest <= self.tolerance * norm_scale + rounding * self._remanent_curl_mass[0]
                    and change <= self.tolerance and settled):
                self._last_force = force   # the boundary work's nonlinear rows
                return state, iterations
            if iterations >= self.max_iterations:
                rounding = EPSILON * self._gauge_conditioning[0]
                hint = ('' if rounding < GAUGE_ROUNDING_HINT else
                        f'; or raise gauge_regularization: each solve has a relative round-off of ~{rounding:.2g} '
                        f'(eps x the condition ~{self._gauge_conditioning[0]:.2g} the gauge leaves)')
                raise FieldNotConverged(f'{self._label()}: the Newton loop of the step to t = {time:.6g} s did not '
                                        f'converge in {self.max_iterations} iterations (relative residual '
                                        f'{relative:.3g}, flux change {change:.3g}, port currents settled {settled}); '
                                        f'use a smaller time_step or raise nonlinear_max_iterations{hint}')
            self._set_matrix(self._tangent_operator(constant_data, tangents, scale))
            currents = self._port_currents()
            solution = self._solve_system(self._operator_product(self._matrix, state) - residual - port_load)
            settled = self._currents_settled(currents, self._port_currents())
            port_load = self._port_load()
            loads = rhs + port_load
            direction = solution - state
            constant_direction = self._operator_product(constant, direction)
            slope = float((internal + constant_state - loads) @ direction)
            start = energy + 0.5 * float(state @ constant_state) - float(loads @ state)
            # the magnet energy density is a difference of terms ~ |B|^2 / mu0 that do not vanish at H = 0
            slack = ENERGY_ROUNDING * (abs(start) + abs(float(loads @ state)) + abs(slope)
                                       + flux_peak * flux_peak / MU0 * self._magnet_volume)
            step = 1.0
            if self._hysteresis is not None or self._velocity_data is not None:   # no step energy Phi
                step = self._residual_step(state, direction, constant, loads, internal + constant_state - loads,
                                           ENERGY_ROUNDING * (float(np.linalg.norm(loads))
                                                              + float(np.linalg.norm(internal)))
                                           + rounding * self._remanent_curl_mass[1], iterations, time)
            elif slope < 0.0:
                while True:
                    trial = state + step * direction
                    _, trial_energy, _, _ = self._nonlinear_terms(self._full(trial), forces=False)
                    trial_phi = (trial_energy + 0.5 * float(state @ constant_state)
                                 + step * float(direction @ constant_state)
                                 + 0.5 * step * step * float(direction @ constant_direction) - float(loads @ trial))
                    if trial_phi <= start + ARMIJO_FRACTION * step * slope + slack or step <= MIN_STEP:
                        break
                    step *= 0.5
                if trial_phi > start + slack:
                    raise FieldNotConverged(f'{self._label()}: the line search of Newton step {iterations + 1} (t = '
                                            f'{time:.6g} s) found no energy decrease down to step {MIN_STEP:g}')
            state = state + step * direction
            step_flux = step * self._flux_peak(self._full(direction, lift=False))
            iterations += 1

    def _residual_step(self, state, direction, constant, loads, residual, floor, iteration, time) -> float:
        """Step length of a hysteretic Newton update: halve from 1 until ||R(x + t d)|| <= (1 - RESIDUAL_DECREASE t)
        ||R(x)|| + floor (R the step residual at the frozen loads, floor the rounding level), down to MIN_STEP;
        RuntimeError when even that does not decrease the residual. The trapezoid JA energy is consistent with H(B)
        only to the sub-increment size, so the Armijo search on Phi would stall: the residual norm is the merit."""
        border = np.zeros(self._n_border)
        start = float(np.linalg.norm(residual))
        step = 1.0
        while True:
            trial_state = state + step * direction
            force, _, _, _ = self._nonlinear_terms(self._full(trial_state))
            trial = float(np.linalg.norm(np.concatenate((self._solve_vector(force), border))
                                         + self._operator_product(constant, trial_state) - loads))
            if trial <= (1.0 - RESIDUAL_DECREASE * step) * start + floor or step <= MIN_STEP:
                break
            step *= 0.5
        if trial > start + floor:
            raise FieldNotConverged(f'{self._label()}: the residual line search of Newton step {iteration + 1} (t = '
                                    f'{time:.6g} s) found no residual decrease down to step {MIN_STEP:g} (residual '
                                    f'norm {start:.3g} -> {trial:.3g}, loads {float(np.linalg.norm(loads)):.3g}, '
                                    f'round-off floor {floor:.3g}); use a smaller time_step')
        return step

    def _finish_step(self, values, border, history, scale, time, dt, old_hysteresis=None, magnet_jump=0.0,
                     surface=None, rates=None):
        """Terminal values, element fields, energies, the bookkeeping and the loss window of an accepted step
        (old_hysteresis: the JA state before it; magnet_jump: the stored-energy jump of the committed magnet caps,
        booked as hysteresis loss; surface: the step's impedance branch histories, TransientSurfaces.accept books
        the surface terms: their stored energy joins energy, their work dA . force and loss the bookkeeping, their
        heat the loss window); the BDF history moves on. Displacement current (rates: the step's rate history): its
        work dA . M_eps d2A/dt2 splits into the change of the electric energy (1/2) R . M_eps R (electric_energy, R =
        dA/dt) and the rest (numerical dissipation); the J means gain -eps d2A/dt2 (_publish). border: the solution's
        rows after the field unknowns (the bordered conductors', then a BEM exterior's: _exterior_step, whose stored
        energy joins energy and whose right-point work the bookkeeping)."""
        committed = [self._committed_factor(external) for external in self.external_fields]
        rate = scale * values - history / dt
        change = values - self.values
        step_acceleration = None
        if self._permittivity_matrix is not None:
            step_acceleration = acceleration(rate, scale, dt, rates)
            electric_change = (electric_energy(self._permittivity_matrix, rate)
                               - electric_energy(self._permittivity_matrix, self._rate))
            displacement_work = float(change @ (self._permittivity_matrix @ step_acceleration))
            self._previous_rate = self._rate
        surface_terms = None
        if self._surfaces is not None:   # (work, stored change, loss rate, heat per element) from the committed A
            surface_terms = self._surfaces.accept(values, self.values, history, scale, dt, surface, self.window.size)
        bordered = {id(conductor): position for position, conductor in enumerate(self._bordered)}
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                conductor.voltage = conductor.prescribed(time)
            else:
                conductor.voltage = scale * float(border[bordered[id(conductor)]])
            conductor.current = float(conductor.coupling @ rate) + conductor.voltage * conductor.conductance
        for coil in self.coils:   # a litz coil's R I: its skin ladder's R (gain I - u), whose states commit here
            coil.current = coil.prescribed(time) if coil.drive == 'current' else float(np.real(coil.circuit_current))
            coil.flux_linkage = float(coil.load @ values)
            if coil.skin is None:
                resistive = coil.resistance * coil.current
            else:
                resistive = coil.skin.voltage(coil.current)
                coil.skin.accept(coil.current)
            coil.voltage = resistive + float(coil.load @ rate)
            coil.heat += dt * coil.loss
        losses = sum(coil.loss for coil in self.coils)   # drawn windings [W]
        self._energies['winding_loss'] = losses
        self._energies['winding_energy'] += dt * losses
        slide_work = (0.0, 0.0) if self._sliding is None else self._slide_work(values, time)
        if self._sliding is not None:   # the rotor's position, angle and speed (its frame for the lab totals)
            if self._slide_pending is None:
                raise RuntimeError(f'{self._label()}: a dynamic sliding step accepted without its motion')
            self._sliding.commit(time, dt, *self._slide_pending)
            self._slide_pending = None
        self._previous, self._dt_previous = self.values, dt
        self.values, self._rate = values, rate
        self.time = time
        self.n_steps += 1
        previous_lift = self._layer_lift   # external fields beside the layer: the reduced field moves with the lift
        if previous_lift is not None:
            self._layer_lift = self._inner_lift(time)
        right_work, hysteresis_work = self._publish(dt, old_hysteresis, previous_lift, step_acceleration)
        if step_acceleration is not None:   # the scheme's share of the displacement work: numerical dissipation
            self._energies['electric_energy'] += electric_change
            right_work += displacement_work - electric_change
        if self._sliding is not None:   # the tie reaction's work: mechanical (the rotor's); the balance closes
            right, work = slide_work
            self._sliding.record(time, work, dt, self._slide_torque(self.values, time))
            self._energies['mechanical_power'] += work / dt
            self._energies['mechanical_energy'] += work
            self._energies['numerical_dissipation'] += right - work
        if surface_terms is not None:
            surface_work, _, surface_power, surface_heat = surface_terms
            self._energies['energy'] += sum(term.energy for term in self._surfaces.terms)
            heated, volumes = self._surface_heated
            self._loss_energy[heated] += dt * surface_heat[heated] / volumes
            right_work += surface_work - dt * surface_power   # dA . force_s - its loss: stored change + scheme rest
            self._energies['surface_loss_energy'] += dt * surface_power
        supplied = 0.0
        if self._exterior is not None:   # the open space beyond the window
            stored, exterior_work, supplied = self._exterior_step(border[len(self._bordered):], time, committed)
            self._energies['energy'] += stored
            right_work += exterior_work
        self._bookkeeping(change, rate, time, dt, right_work, hysteresis_work - magnet_jump, previous_lift,
                          step_acceleration, supplied)

    def _bookkeeping(self, change, rate, time, dt, right_work, hysteresis_work, previous_lift=None,
                     step_acceleration=None, supplied=0.0) -> None:
        """Energy bookkeeping of the step just published. Dotting the step equation with dA = A_n+1 - A_n: input =
        sum_coils I dlambda + sum_faces f(t) load . dA + sum_conductors V I dt equals the right-point work int H_n+1 .
        dB dV (right_work) + dA . M_alpha A_n+1 + eddy_loss dt + (dA - dt rate) . (M_sigma rate + sum V c) (the BDF2
        remainder; 0 for backward Euler). Split: the stored energy change (energy, exact on the single-valued
        elements), hysteresis_energy (the trapezoid int (H_n + H_n+1) / 2 . dB on the hysteretic elements), eddy_energy
        and numerical_dissipation (the rest: (1/2) dH . dB of the right-point rule, the gauge and BDF2 terms), so
        energy_balance_error closes to the Newton residual. Moving conductors add -C A_n+1 to the dissipative row
        (dt rate . (M_sigma rate - C A_n+1) = dt (ohmic loss + int v . (J x B) dV) on the rule points: their eddy and
        mechanical_energy shares) and C's share of the BDF2 remainder. External fields move the held dofs: their
        boundary work dA_held . R_held (R the residual rows of the step equation there: the reaction) joins the
        input. Beside an infinite-element layer they also load the free rows (background = applied + K_layer g, g the
        inner lift): the reaction takes the background off, the input gains applied . dA - dg . K_layer (A - g)_n+1
        (previous_lift: g of the step's start), which with the layer's right-point work d(A - g) . K_layer (A - g)_n+1
        (_publish) is the step equation's K_layer (A - g) . dA, so the balance still closes to the Newton
        residual. The displacement current (step_acceleration: d2A/dt2) adds M_eps d2A/dt2 to the reaction. Beside a
        BEM exterior they load its faces (f applied . dA) and its rows (supplied, from _exterior_step)."""
        if self._lift_rows is not None:
            rows = self._lift_rows
            reaction = self._lift_stiffness @ self.values + self._lift_sigma @ rate
            if step_acceleration is not None:
                reaction += self._lift_permittivity @ step_acceleration
            if self._last_force is not None:
                reaction += self._last_force[rows]
            if self._remanence_load is not None:
                reaction -= self._remanence_load[rows]
            for coil in self.coils:
                reaction -= coil.current * coil.load[rows]
            for boundary in self.boundaries:
                if boundary.load is not None:
                    reaction -= boundary.factor(time) * boundary.load[rows]
            for conductor in self.conductors:
                reaction += conductor.voltage * conductor.coupling[rows]
            for external in self.external_fields:
                if external.background is not None:
                    reaction -= external.waveform(time) * external.background[rows]
            supplied += float(change[rows] @ reaction)
        if previous_lift is not None:   # the background's own work (applied) and the moving reduction of the layer
            for external in self.external_fields:
                supplied += external.waveform(time) * float(external.applied @ change)
            supplied -= float((self._layer_lift - previous_lift) @ (self._layer_curl @ self._layer_values()))
        if self._exterior is not None:
            for external in self.external_fields:
                supplied += external.waveform(time) * float(external.applied @ change)
        for coil in self.coils:
            supplied += coil.current * float(coil.load @ change)
        for boundary in self.boundaries:
            if boundary.load is not None:
                supplied += boundary.factor(time) * float(boundary.load @ change)
        coupled = self._sigma_matrix @ rate
        if self._velocity_matrix is not None:
            coupled = coupled - self._velocity_matrix @ self.values
        for conductor in self.conductors:
            supplied += dt * conductor.voltage * conductor.current
            coupled = coupled + conductor.voltage * conductor.coupling
        remainder = float((change - dt * rate) @ coupled) + float(change @ (self._gauge_matrix @ self.values))
        if self._upwind_matrix is not None:   # the streamline term's work: numerical (no physical counterpart)
            remainder += float(change @ (self._upwind_matrix @ self.values))
        energies = self._energies
        stored_change = energies['energy'] - self._stored_before
        energies['input_energy'] += supplied
        energies['hysteresis_energy'] += hysteresis_work
        energies['numerical_dissipation'] += right_work - stored_change - hysteresis_work + remainder

    def _publish(self, dt, old_hysteresis=None, previous_lift=None, step_acceleration=None) -> tuple:
        """Element means of B, H, J (coils + sigma E), q_eddy, w_mag (single-valued materials), w_hyst (cumulative,
        hysteretic elements) and the Lorentz density J x B (rule-point products); energy (single-valued materials),
        eddy_loss and eddy_energy; the moving regions' mechanical power int v . (J x B) dV (and mechanical_power /
        _energy); the loss window (ohmic + hysteretic work); float32 state copies. An infinite-element layer shows the
        pulled-back B = curl A (of the reduced A - g beside external fields, _layer_values; previous_lift: g at the
        step's start), H and w_mag 0 there; its stored energy and right-point work come from its mapped curl matrix
        (_layer_curl). Laminated cores and litz windings: their B, H, w_mag, energy, right-point work and loss at their
        own rule points (_publish_dispersive: branch states committed; their loss in q_eddy, the loss window and
        homogenized_loss_energy, taken off the returned work). Returns the step's (right-point work int H_n+1 . (B_n+1 -
        B_n) dV plus the thin gaps' (a - a_old)^T K a, hysteretic trapezoid work) for _bookkeeping (old_hysteresis:
        the JA state before the step). step_acceleration (displacement current): the J means gain -eps d2A/dt2 (q_eddy
        and the Lorentz density stay on the conduction current)."""
        count = self.window.size
        values = {name: np.zeros(count) for name in TRANSIENT_3D_FIELD_NAMES}
        values['w_hyst'] = self._element_values['w_hyst'].copy()
        lorentz = np.zeros((count, 3))
        bodies = [item.name for item in (*self.coils, *self.conductors, *self.moving)]
        powers = np.zeros(len(self.moving))   # int v . (J x B) dV per moving region
        body_force, body_moment = np.zeros((len(bodies), 3)), np.zeros((len(bodies), 3))
        window_force, window_moment = np.zeros(3), np.zeros(3)
        rotor_force, rotor_moment = np.zeros(3), np.zeros(3)   # rotor-frame totals (sliding interface)
        mesh = self.domain.mesh
        rule, reference_vectors, reference_curls = rule_basis(self.order, 2 * self.order)
        step_fields, step_integrals = step_kernels(self._numpy_points)
        self._numpy_points += self.elements.size * rule.weights.size
        coil_density = self._coil_density()
        self._coil_current_density = coil_density
        voltages = np.array([conductor.voltage for conductor in self.conductors], dtype=np.float64)
        energy = eddy = right_work = hysteresis_work = 0.0
        self._stored_before = self._energies['energy']
        hysteresis = self._hysteresis
        work_density = np.zeros(count)   # hysteretic trapezoid work density [J/m^3] of this step
        mean_field = np.zeros((count, 3))
        reduced = self._layer_values()   # the layer's A: self.values itself without external fields
        for start in range(0, self.elements.size, POST_CHUNK):
            chunk = self.elements[start:start + POST_CHUNK]
            point_shape = (chunk.size, rule.weights.size)
            # B, its change over the step, H = nu B (the nonlinear rows replaced below), E, the rule points
            flux, change, field, electric, positions = (np.empty(point_shape + (3,)) for _ in range(5))
            density, weights = np.empty(point_shape), np.empty(point_shape)
            step_fields(mesh.points, mesh.tets[chunk], self.dofs.element_dofs[chunk], rule.points, rule.weights,
                        reference_vectors, reference_curls, self.values, self._previous, self._rate,
                        self._conductor_of[chunk], voltages, self._conductor_gradients, self._reluctivity[chunk], flux,
                        change, field, density, electric, positions, weights)
            if reduced is not self.values:   # the reduced field in the layer (its terms come from _layer_curl below)
                in_layer = np.flatnonzero(self._infinite.layer[chunk])
                if in_layer.size:
                    flux[in_layer] = rule_values_3d(self.dofs, reduced, chunk[in_layer], 2 * self.order)[1]
            if self._remanent is not None:   # H = nu (B - B_r), w = nu |B|^2 / 2 - nu B_r . B
                density -= np.einsum('mqc,mc->mq', flux, self._remanent[chunk])
                field -= self._remanent[chunk][:, None, :]
            nonlinear = np.flatnonzero(~self._linear_elements[chunk])
            hysteretic_rows = self._hysteretic_position[chunk[nonlinear]] >= 0
            single = nonlinear[~hysteretic_rows]
            magnets = single[self._magnet_index[chunk[single]] >= 0]
            if magnets.size:
                field[magnets], _, density[magnets], _ = self._magnet_terms(chunk[magnets], flux[magnets],
                                                                           tangent=False)
                single = single[self._magnet_index[chunk[single]] < 0]
            if single.size:
                part = np.searchsorted(self._nonlinear, chunk[single])
                field[single], _, density[single] = constitutive_points(
                    flux[single], self._nonlinear_curve[part], self._nonlinear_mu[part],
                    self._nonlinear_polarization[part], self._curves, self._scale_of(part))
            rows = nonlinear[hysteretic_rows]
            if rows.size:
                slots = self._hysteretic_position[chunk[rows]]
                new_B, new_H = hysteresis.accepted(hysteresis.state, slots)
                old_B, old_H = hysteresis.accepted(old_hysteresis, slots)
                shape = (rows.size, flux.shape[1])
                field[rows] = np.broadcast_to(new_H, shape + (3,))
                density[rows] = 0.0
                trapezoid = np.broadcast_to(0.5 * np.einsum('mpc,mpc->mp', new_H + old_H, new_B - old_B), shape)
                element_work = np.einsum('mq,mq->m', trapezoid, weights[rows])
                work_density[chunk[rows]] = element_work / weights[rows].sum(axis=1)
                hysteresis_work += float(element_work.sum())
            sigma = self._sigma_eddy[chunk]
            if self.moving:   # v x B drives J there too, and v . (J x B) is the mechanical power (no coil in a region)
                moving = self._moving_of[chunk]
                for index in np.unique(moving[moving >= 0]):
                    rows = moving == index
                    velocity = self.moving[index].velocity_at(positions[rows])
                    electric[rows] += np.cross(velocity, flux[rows])
                    powers[index] += float(np.einsum('mqc,mqc,mq->', velocity, np.cross(
                        sigma[rows][:, None, :] * electric[rows], flux[rows]), weights[rows]))
            integrals = np.empty((chunk.size, N_INTEGRALS))
            step_integrals(flux, change, field, density, electric, positions, weights, sigma, coil_density[chunk],
                           integrals)
            volume = integrals[:, VOLUME]
            mean_flux, mean_current = integrals[:, FLUX] / volume[:, None], integrals[:, CURRENT] / volume[:, None]
            if step_acceleration is not None:   # the displacement current density -eps d2A/dt2 (element means)
                permittivity = self._permittivity_values[chunk]
                displaced = np.flatnonzero(permittivity.any(axis=1))
                if displaced.size:
                    vectors, _, rule_weights = rule_values_3d(self.dofs, step_acceleration, chunk[displaced],
                                                              2 * self.order)
                    mean_current[displaced] -= permittivity[displaced] * (
                        np.einsum('mqc,mq->mc', vectors, rule_weights) / volume[displaced, None])
            element_force, element_moment = integrals[:, FORCE], integrals[:, MOMENT]
            if self._layer_curl is not None:   # stretched coordinates: the layer's terms from its matrix below
                in_layer = self._infinite.layer[chunk]
                integrals[in_layer, ENERGY] = integrals[in_layer, RIGHT_WORK] = 0.0
                integrals[in_layer, FIELD_MAGNITUDE] = 0.0
                field[in_layer] = 0.0
            if self._dispersive:   # laminated cores / litz windings: their own pass below (_publish_dispersive)
                own = self._dispersive_mask[chunk]
                integrals[own, ENERGY] = integrals[own, RIGHT_WORK] = integrals[own, FIELD_MAGNITUDE] = 0.0
                field[own] = 0.0
            right_work += float(integrals[:, RIGHT_WORK].sum())
            lorentz[chunk] = element_force / volume[:, None]
            owners = self._body_of[chunk]
            kept = owners >= 0
            if kept.any():
                np.add.at(body_force, owners[kept], element_force[kept])
                np.add.at(body_moment, owners[kept], element_moment[kept])
            window_force += element_force.sum(axis=0)
            window_moment += element_moment.sum(axis=0)
            if self._sliding is not None:
                in_rotor = self._sliding.rotor[chunk]
                rotor_force += element_force[in_rotor].sum(axis=0)
                rotor_moment += element_moment[in_rotor].sum(axis=0)
            for axis, name in enumerate(AXES):
                values[f'B_{name}'][chunk] = mean_flux[:, axis]
                values[f'J_{name}'][chunk] = mean_current[:, axis]
            values['B_abs'][chunk] = np.sqrt(np.einsum('mc,mc->m', mean_flux, mean_flux))
            values['J_abs'][chunk] = np.sqrt(np.einsum('mc,mc->m', mean_current, mean_current))
            values['H_abs'][chunk] = integrals[:, FIELD_MAGNITUDE] / volume
            mean_field[chunk] = np.einsum('mqc,mq->mc', field, weights) / volume[:, None]
            element_energy, element_loss = integrals[:, ENERGY], integrals[:, LOSS]
            values['w_mag'][chunk] = element_energy / volume
            values['q_eddy'][chunk] = element_loss / volume
            energy += float(element_energy.sum())
            eddy += float(element_loss.sum())
        if self._layer_curl is not None:   # 1/2 A K_layer A and int H . dB = (A_n+1 - A_n) . K_layer A_n+1 (linear air;
            layer_force = self._layer_curl @ reduced   # A the reduced potential beside external fields)
            energy += 0.5 * float(reduced @ layer_force)
            right_work += float((reduced - self._layer_values(self._previous, previous_lift)) @ layer_force)
        for gap, local in zip(self.gaps, self._gap_local):   # (1/2) a^T K a (not in w_mag), (a - a_old)^T K a
            energy += 0.5 * gap.quadratic(local, self.values)
            right_work += gap.change_work(local, self.values, self._previous)
        if self._dispersive:   # their stored energy joins energy, dt x their loss rate homogenized_loss_energy
            stored, region_work, region_loss = self._publish_dispersive(values, mean_field, dt)
            energy += stored
            right_work += region_work - dt * region_loss   # the rest (the scheme's dissipation) stays numerical
            self._energies['homogenized_loss_energy'] += dt * region_loss
        values['w_hyst'] += work_density
        if self._core_time is not None:   # the core-loss windows: element-mean B at the step's end and start
            items = self._core_time.items
            flux = np.stack([values[f'B_{axis}'][items] for axis in AXES], axis=1)
            previous = np.stack([self._element_values[f'B_{axis}'][items] for axis in AXES], axis=1)
            if dt > 0.0:   # (a sample of a periodic_steady_state study is no step: the windows of its period hold)
                self._core_time.accept(flux, previous, dt, self._core_weights)
            values['q_core'][items] = self._core_time.total_density
        self._element_values = values
        self._mean_field = mean_field
        for loop in self.bh_loops:
            loop.H.append(float(mean_field[loop.element, loop.axis]))
            loop.B.append(float(values[f'B_{AXES[loop.axis]}'][loop.element]))
            loop.times.append(self.time)
        self._lorentz = lorentz
        if self._sliding is not None:   # rotor-frame totals turned to the lab (the density stays in rotor axes)
            lab_force, lab_moment = self._sliding.to_lab(rotor_force, rotor_moment)
            window_force += lab_force - rotor_force
            window_moment += lab_moment - rotor_moment
            for index in self._slide_bodies:
                body_force[index], body_moment[index] = self._sliding.to_lab(body_force[index], body_moment[index])
        self._lorentz_totals = {name: (body_force[index], body_moment[index]) for index, name in enumerate(bodies)}
        self._lorentz_totals['lorentz'] = (window_force, window_moment)
        self._energies['energy'] = energy
        self._energies['eddy_loss'] = eddy
        self._energies['eddy_energy'] += eddy * dt
        for region, power in zip(self.moving, powers):
            region.power = float(power)
            region.work += float(power) * dt
        self._energies['mechanical_power'] = float(powers.sum())
        self._energies['mechanical_energy'] += float(powers.sum()) * dt
        self._loss_energy += dt * values['q_eddy'] + work_density
        self._loss_time += dt
        xp = self.xp
        for name in TRANSIENT_3D_FIELD_NAMES:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)
        return right_work, hysteresis_work

    def _record_probes(self, time) -> list:
        """B components / |B| or |J| (coil density + sigma E, E with v x B on a moving conductor) at the probe points
        (in an infinite-element layer the pulled-back B of the layer's A, _layer_values), one sample per call; returns
        the float64 values (the harmonic analysis)."""
        values = []
        for probe, element, reference in self.probes:
            value = self._probe_value(probe.field_component, element, reference)
            probe.record_value(np.float32(value), time, True)
            values.append(value)
        return values

    def _probe_value(self, component, element, reference) -> float:
        """One probe quantity at the reference point of a window element (the latest step)."""
        if component == 'J_abs':
            rate, _ = evaluate_nedelec_3d(self.dofs, self._rate, np.array([element]), reference[None, :])
            electric = -rate[0]
            owner = self._conductor_of[element] if self._built else -1
            if owner >= 0:
                conductor = self.conductors[owner]
                gradient, _ = evaluate_nedelec_3d(self.dofs, conductor.gradient, np.array([element]),
                                                  reference[None, :])
                electric = electric - conductor.voltage * gradient[0]
            moving = self._moving_of[element] if self._built else -1
            if moving >= 0:
                _, flux = evaluate_nedelec_3d(self.dofs, self.values, np.array([element]), reference[None, :])
                point = rule_positions(self.domain.mesh, [element], reference[None, :])[0, 0]
                electric = electric + np.cross(self.moving[moving].velocity_at(point), flux[0])
            current = self._coil_current_density[element] + self._sigma_eddy[element] * electric \
                if self._built else self._coil_current_density[element]
            value = float(np.sqrt(np.sum(current ** 2)))
        else:   # in an infinite-element layer the pulled-back B of the reduced field beside external fields
            source = (self._layer_values() if self._infinite is not None and self._infinite.layer[element]
                      else self.values)
            _, flux = evaluate_nedelec_3d(self.dofs, source, np.array([element]), reference[None, :])
            value = (float(np.sqrt(np.sum(flux[0] ** 2))) if component == 'B_abs'
                     else float(flux[0][AXES.index(component[-1])]))
        return value
