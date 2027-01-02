"""magnetic_fields_transient on a triangle mesh (MagneticTransientFEMPhysics): curl(H(B)) + sigma dA/dt = J for the
out-of-plane potential (planar A_z, axisymmetric A_phi with ring weights r per radian and the axis held at 0) by P1
Lagrange elements on the window, backward Euler or variable-step BDF2 in time (time_scheme, core.time_stepping; BDF2
starts with one backward-Euler step), a Newton loop per step on the tangent dH/dB (a real float64 host factor
through the 'linear' sparse_direct role, kept across iterations by GMRES re-solves at newton_reuse_tolerance while
they converge: circuit.RecycledFactor; a residual-norm line search on the nonlinear models; a linear model solves once
per step and keeps its factor while the scheme's c0 / dt holds, a turning rotor's included: moving_band.CondensedBand).

Materials per element: linear H = diag(nu) (B - B_r) (permanent magnets: remanence), the single-valued saturating
curves (saturation_polarization or a bh_curve table; isotropic, H = nu(|B|) B with the full symmetric 2x2 tangent nu I +
(nu_d - nu) e e^T and the exact energy int H dB) or Jiles-Atherton hysteresis where ja_ms > 0 (hysteresis_model
'component': hysteresis.JilesAtherton per in-plane component, diagonal slope; 'vector':
vector_hysteresis.VectorJilesAtherton, full slope (symmetrised, eigenvalues floored)). A hysteretic element is driven
by its element-mean B (P1 planar: B is constant there; axisymmetric: the r-weighted mean), H constant over it; beside
a remanence H = H_JA(B - B_r). The curl is integrated at points: planar one point per element (exact for P1),
axisymmetric the degree-4 rule (6 points; B varies as A / r).

Sources: stranded coils (current waveform or an external circuit: core.circuit transient ports of the time scheme,
committed when the step is accepted), applied tangential H(t) on outer faces, a uniform applied field B0 f(t) held on
the window edge (A0 = B_x (y - c_y) - B_y (x - c_x), axisymmetric A0 = B_y r / 2; mirror_fields: c on every odd mirror
plane, the field must fit each plane), solid conductors (J = sigma (-dA/dt + g v), g = 1 planar / 1 / r axisymmetric, v
= V / depth; a voltage drive or a bordered row holding the net current). Faces: insulation (A = 0, the default), perfect
magnetic conductor (natural), symmetry (natural; a model mirror plane). Model mirror planes (MirrorTotals): totals x 2
per plane, a coil reaching one in series with its image, a solid conductor in parallel (an odd plane refuses it). Eddy
currents J = -sigma dA/dt elsewhere (conductors joined at infinity: no electric potential; in a planar external field
every passive piece has open ends instead, net current 0: _bind_pieces).

Rotating machines: one moving band (moving_band.MovingBand, planar without mirror planes), an air annulus left out of
the FEM and coupled analytically between the rotor and the stator; torque from the band solution. Beside a rotational
sector condition the band is one sector of it (MovingBand.set_sector: the symmetry's harmonic orders, the arc traces,
whole-machine torque, inertia and load). Linear machines: the same band as a straight strip along the translation of a
periodic condition (moving_band.LinearMovingBand, add_linear_moving_band; axisymmetric a cylindrical gap along z,
CylindricalMovingBand), force and displacement in place of torque and angle. Energy bookkeeping per accepted step
(_finish_step): input = stored magnetic + rotor work + hysteresis + eddy + algorithmic dissipation, exact for either
scheme (the BDF2 remainder and the work of the time-dependent held potential included). Harmonic analysis
(transient_harmonics.HarmonicRecorder): running Fourier windows of one element field and the scalar series, the periodic
steady state (steady_state_stop). Core losses (core_loss.TimeDomainCoreLoss): Steinmetz / iGSE / Bertotti over windows
of the element B(t).

Moving conductors (add_moving_conductor, motion2d; prescribed speed, Eulerian): J = sigma (e - dA/dt) with the
motional EMF e of v x B; the nonsymmetric C (and a streamline term) join the element blocks on their own rule
(_motion_block), the factor turns LU. The balance gains mechanical_energy (the time sum of int v . (J x B) dV); the
eddy loss is the full int J^2 / sigma dV, the streamline term's work numerical dissipation. Never beside a moving band,
periodic ties or the periodic steady state.

Displacement current (displacement_current, displacement module header): eps0 eps_dc d2A/dt2 beside sigma dA/dt in
every FEM element but windings and laminated cores, stepped as A' = R, eps R' + sigma R + K A = J with the field's
scheme on both A and R (R eliminated: the step matrix gains (c0 / dt)^2 M_eps and stays symmetric; the rate state R_n,
R_n-1 rides with A_n, A_n-1 through retakes, restarts and snapshots). The balance gains electric_energy (1/2) R .
M_eps R, the scheme's damping of it is numerical_dissipation; J_z includes -eps d2A/dt2. Never beside solid or moving
conductors, a moving band or the periodic steady state (_bind_permittivity).

Nonlinear permanent magnets (magnet_law.MagnetLaw, curve index MAGNET where magnet_coercivity > 0): H(B) along the
easy axis with the knee, the recoil permeability across, tangent and energy per rule point; the irreversible caps are
committed after each accepted step (_commit_magnets: the jump of the stored energy at the accepted B is booked as
hysteresis_energy, so the balance stays exact). The initial Jiles-Atherton magnetisation (ja_initial_m_x / _y) starts
the model at H = 0, B = mu0 M0. Superconductors (superconductor.py, feature 'superconductor'): J = J(E) of the power
law replaces sigma E in their elements (a degree-4 rule), its loss joins eddy_energy.

Thin layers, thin gaps and impedance boundaries (transient_surfaces.py): the low-order sheet (tangential reluctance
on doubled trace dofs, the sheet eddy current sigma d dA/dt; the AC two-port's low-frequency limit), the gap's
normal-flux stiffness and the Leontovich boundary with kappa sqrt(s) fitted by a Foster RL ladder
(surface_impedance_fit, branch states per boundary dof, eliminated per step: the operator depends on c0 / dt, so the
keyed operator cache holds); laid out at the first build (_bind_surfaces: impedance conductors leave the FEM, the
sheet edges split self.dofs), their loss in surface_loss_energy and the heat port, never beside periodic ties or
infinite elements. The periodic steady state (periodic_fem.py) takes the same layout but their exact per-harmonic
frequency-domain blocks (thin_layers admittances), not the low-order / fitted time-domain terms.

Infinite elements (set_infinite_elements, fem.infinite_elements): the layer and the elements beyond it leave the FEM
elements; the layer is source-free linear air with sigma 0, so it adds only its constant mapped curl-curl blocks to
the stiffness (one block-row list with the FEM elements: _blocks_matrix; the keyed operator cache holds) and K_layer r
to the force (_constitutive), r = A or, beside an external field applied at infinity, the reduced A - g (g = f(t) x the
lift on the modelled region's dofs: _layer_values); element fields read 0 there, the energies include it.

BEM exterior (set_bem_exterior): open space beyond window faces, planar as the closed exterior of system_fem's header, c
D' (c = 1 / mu0, A = 0 at the return distance, where the net current, always an outcome here, returns), axisymmetric the
anchored block D' = D of A_phi on rings (per radian like every integral here: no net current, no return distance, the
energy of all space; `depth` = 2 pi turns it into whole rings with the other totals). It carries no
eddy current, so its real, constant, dense block joins the stiffness at every time order: K A + M dA/dt + c D' (A - f(t)
g) = J + f(t) c <dg/dn, v>, g the potential of an external field applied at infinity (no face is held). It takes the
places of the infinite-element layer: _layer_matrix the block on the trace dofs, the lift g and the applied load of
_layer_values / _prescribed_load, hence force, energy (outside, of the scattered field A - f g, out to the return
distance), exact bookkeeping, retakes and snapshots; its matrix entries come from an own pattern (_blocks_matrix).

Laminated cores (add_lamination) and litz windings (add_coil winding 'litz'), transient_homogenization.py: their
elements take curve index DISPERSIVE (B-linear, the model stays linear): per rule point an affine law H = nu(c) B -
offset of the step (c = c0 / dt: the operator blocks depend on c alone, the keyed cache holds; the offset from the
branch-state history is a load), branch states committed on accept (DispersiveRegion), their loss in
homogenized_loss_energy, q_eddy and the heat port; a litz coil's skin RL ladder (SkinLadder) in its voltage and its
external-circuit port. No sheet / bundle eddy current of their own (sigma_eddy 0 in laminated elements); the periodic
steady state takes their exact frequency-domain laws per harmonic instead (DispersiveRegion.exact:
transient_homogenization.exact_reluctivity, the strand skin impedance of homogenization.litz_strand_resistivity).

Steps: without an external circuit each step(t, dt) is one step of the scheme (a Newton failure raises). With one,
step(t, dt) runs sub-steps (_circuit_steps: core.sub_steps.SubStepLoop, StepController with max_step = time_step):
each is an _attempt (field Newton with the circuit closed by its stage coefficients; no committed state changes) that is
discarded and retaken shorter after a field / circuit Newton failure, retaken to land on a switching event, judged on
FieldCircuit.step_error with adaptive_time_step, else _accept-ed (hysteresis, magnet caps, circuit commit,
conductors, energies, fields); sub-steps land on the circuit's breakpoints and restart by backward Euler after them
and after switch flips. adaptive_time_step rounds the sub-steps onto the ladder time_step / 2^k, and a linear model
without a moving band on a host back end keeps the last OPERATOR_CACHE_SIZE c0 / dt operators with their factors and
the circuit's port responses (operator_cache.OperatorCache, keyed by scale_key(c0 / dt): _set_linear_operator)."""
import math
from collections import namedtuple
from dataclasses import dataclass, field, replace

import numpy as np

from ...core.backend import to_host
from ...core.circuit_mna import ABSTOL as CIRCUIT_CURRENT_ATOL
from ...core.constants import DTYPE, MU0, TRIANGLE_MESH
from ...core.damped_iteration import DampingSettings
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...core.sub_steps import (FieldNotConverged, SubStepLoop, check_step_control, change_time_step,
                               check_time_tolerance, controller_at, start_controller)
from ...core.time_stepping import BDF_SCHEMES, StepController, bdf_coefficients, bdf_history
from ...fem.assembly import assemble_edge_load, blocks_csr, element_basis_integrals, pattern_sum, scatter_local
from ...fem.diffusion import window_face_edges
from ...fem.dissection import expect_order, solved_rows
from ...fem.dofs import lagrange_dofs
from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.indicators import lagrange_at
from ...fem.interface_layers import edge_local_dofs, edge_trace_mass, split_dof_map, split_interface
from ...fem.magnetostatics import CurlBlock, curl_operator, curl_tangent_blocks
from ...fem.quadrature import TRIANGLE_DEGREES, triangle_rule
from ...fem.renderer import FEMFieldRenderer
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, RECYCLE_RTOL, SparseDirectSolver
from .band_travel import PositionBracket
from .circuit import RecycledFactor, add_to_cells, newton_reuse_tolerance, stranded_resistance
from .core_loss import CoreLossRegion, CoreLossSet, TimeDomainCoreLoss
from .displacement import (absolute_permittivity, acceleration, displacement_load, electric_energy,
                           out_of_plane_permittivity, permittivity_columns, rate_history)
from .foster_series import FIT_TOLERANCE, FosterSeries, check_band
from .homogenization import WINDINGS, litz_conductivity, litz_winding
from .h_common import check_conducting, row_labels
from .hysteresis import JA_PARAMETERS, JilesAtherton
from .magnet_law import (MAGNET_ARRAYS, MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION, magnet_law_from_arrays,
                         magnetize_ja)
from .materials import (JA_INITIAL_ARRAYS, MAGNETIC_TRANSIENT_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMITTIVITY_ARRAYS,
                        REMANENCE_ARRAYS, SATURATION_ARRAY, TRANSIENT_OPERATOR_ARRAYS, check_vacuum_layer,
                        check_vacuum_winding)
from .mirror_totals import MirrorTotals, element_touched_faces
from .motion2d import (bind_region, motion_terms, moving_conductor_2d, part_forces, record_outputs,
                       region_scalars, still_parts)
from .moving_band import DIRECTIONS, CondensedBand, CylindricalMovingBand, LinearMovingBand, MovingBand
from .operator_cache import OPERATOR_CACHE_SIZE, OperatorCache, scale_key
from .passive_pieces import TRANSIENT_CURE, LoosePieces, isolated_numbers
from .renderer import MAGNETIC_TRANSIENT_FIELD_INFOS
from .saturation import bh_curve, refuse_curve_conflicts, saturation_curve_terms, tabulated_curve_terms
from .superconductor import SUPERCONDUCTOR_RULE_DEGREE, SuperconductorRegion, SuperconductorTerms
from .surface_impedance_fit import DEFAULT_POLES, admittance_scale, fit_sqrt_admittance
from .system_fem import (check_ring_exterior, closed_exterior, closed_net_current, exterior_incident,
                         exterior_return_distance)
from .thin_layers import LAYER_BACKINGS, ThinGap, ThinLayer, interface_edges, window_edge_sides
from .transient_harmonics import HARMONIC_FIELDS, HarmonicRecorder
from .transient_homogenization import (DEFAULT_LAMINATION_MODES, DEFAULT_LITZ_F_MAX, DEFAULT_LITZ_F_MIN,
                                       DEFAULT_PROXIMITY_POLES, MAX_LAMINATION_MODES, DispersiveRegion, LaminatedCore,
                                       adopted_skin_ladder, lamination_components, lamination_series,
                                       proximity_series)
from .transient_surfaces import FittedImpedanceBoundary, TransientSurfaces, gap_term, impedance_term, sheet_terms
from .waveforms import WAVEFORM_KINDS, as_waveform, common_period, waveform_value

TRANSIENT_FIELD_NAMES = ('B_x', 'B_y', 'B_abs', 'H_x', 'H_y', 'J_z', 'q_eddy', 'w_hyst', 'q_core')
TRANSIENT_PROBE_COMPONENTS = ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z')
HARMONIC_FIELD_CHOICES = ('B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z')   # signed fields of the harmonic_analysis maps
WAVEFORMS = WAVEFORM_KINDS   # the drive waveform kinds (solver_transient_fem3d imports this name)
TIME_SCHEMES = BDF_SCHEMES   # ('backward_euler', 'bdf2'): core.time_stepping.bdf_coefficients
HYSTERESIS_MODELS = ('component', 'vector')
MIN_TANGENT_FRACTION = 1e-6     # dH/dB floor of the Newton tangent / nu0 (a vanishing slope would make K singular)
RESIDUAL_DECREASE = 1e-4        # sufficient decrease of the residual-norm line search (nonlinear models)
MIN_STEP = DampingSettings.min_relaxation   # smallest line-search step before the step fails
FIELD_ROUNDING = 1e-12          # round-off level of the residual norm relative to its terms (line-search slack)
AXISYMMETRIC_DEGREE = 4         # Dunavant rule of the axisymmetric curl (B ~ A / r; 6 positive weights)
# back-substitutions one more rotor angle of a linear model costs on the turned operator (kept-factor GMRES at
# RECYCLE_RTOL or a new factor); the condensed band costs amplitude_count of them once, so it takes over when the
# angles have cost as much
TURNED_ANGLE_SOLVES = 20
LINEAR, SATURATION_CURVE, HYSTERETIC = -2, -1, -3   # curve index of an element (k >= 0: bh_curve table k)
MAGNET = -4                     # curve index of a nonlinear magnet (magnet_law.MagnetLaw)
DISPERSIVE = -5                 # curve index of a laminated core / litz winding element (transient_homogenization)
DEFAULT_TIME_TOLERANCE = 1e-3   # = physics.circuit_feature.DEFAULT_TIME_TOLERANCE (adaptive steps)
FIXED_REMANENCE = (   # consequence of an overridden remanence on a moving conductor (2D and 3D)
    'B_r stays fixed in space while the conductor moves through it: right only where the motion leaves the B_r pattern '
    'unchanged (an axially magnetised disc turning about its axis, a long bar sliding along itself)')
NET_CURRENT_TOLERANCE = 1e-6    # BEM exterior: |net current| / largest int |J| dA so far above round-off (a warning)
_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
_SIDE_NORMALS = {'x_lo': (-1.0, 0.0), 'x_hi': (1.0, 0.0), 'y_lo': (0.0, -1.0), 'y_hi': (0.0, 1.0)}
# cumulative energies [J] of the bookkeeping (scalars x the window mirror factor; energy_balance_error from them)
ENERGY_NAMES = ('hysteresis_energy', 'eddy_energy', 'eddy_loss', 'input_energy', 'magnetic_energy',
                'numerical_dissipation', 'surface_loss_energy',   # thin layers and impedance boundaries
                'homogenized_loss_energy',   # laminated cores (sheet eddy currents) and litz proximity loss
                'winding_loss', 'winding_energy',   # stranded coils (R_dc I^2, litz skin effect; not in the balance)
                'mechanical_power', 'mechanical_energy',   # moving conductors: int v . (J x B) dV, its dt sum
                'electric_energy')   # displacement_current: (1/2) int eps |dA/dt|^2 dV (stored, a term of the balance)


def _rest_energies() -> dict:
    return {name: 0.0 for name in ENERGY_NAMES}


# A solved, not yet accepted step (_attempt -> _accept / _discard): its end time, dt, A at the start, the scheme history
# (w_n A_n + w_previous A_n-1) and c0 / dt, the converged A, conductor border w, _Evaluation, rotor angle and speed,
# prescribed load (with the surface terms' history load), the committed circuit currents of the coils (restored by
# _discard), the impedance branch histories of the surface terms (TransientSurfaces.step_load; None without) and the
# rate history w_n R_n + w_previous R_n-1 of the displacement current (displacement.rate_history; None without)
_Step = namedtuple('_Step', 'time dt start history scale values border evaluation theta speed load currents surface '
                   'rates travel', defaults=(None,))   # travel: the band's TravelStep (stops or a return spring)
_CachedOperator = namedtuple('_CachedOperator', 'fem_operator matrix_free factor revision')   # a kept c0 / dt operator




def clamped_tangent(slope) -> np.ndarray:
    """(n, 2, 2) symmetric positive Newton tangent of hysteresis slopes dH/dB: diagonal (n, 2) slopes floored per
    component, full (n, 2, 2) ones symmetrised with their eigenvalues floored (closed form), the floor
    MIN_TANGENT_FRACTION / mu0."""
    floor = MIN_TANGENT_FRACTION / MU0
    slope = np.asarray(slope, dtype=np.float64)
    out = np.zeros((slope.shape[0], 2, 2))
    if slope.ndim == 2:
        out[:, 0, 0] = np.maximum(slope[:, 0], floor)
        out[:, 1, 1] = np.maximum(slope[:, 1], floor)
        return out
    a, d = slope[:, 0, 0], slope[:, 1, 1]
    b = 0.5 * (slope[:, 0, 1] + slope[:, 1, 0])
    mean, half = 0.5 * (a + d), 0.5 * (a - d)
    radius = np.hypot(half, b)
    safe = np.where(radius > 0.0, radius, 1.0)
    cos2, sin2 = np.where(radius > 0.0, half / safe, 1.0), np.where(radius > 0.0, b / safe, 0.0)
    low, high = np.maximum(mean - radius, floor), np.maximum(mean + radius, floor)
    mean, radius = 0.5 * (low + high), 0.5 * (high - low)
    out[:, 0, 0] = mean + radius * cos2
    out[:, 1, 1] = mean - radius * cos2
    out[:, 0, 1] = out[:, 1, 0] = radius * sin2
    return out


@dataclass(eq=False)
class TransientCoil:
    """Stranded coil: winding elements (host bool), turns, direction (+1: current along +z, axisymmetric +phi),
    waveform (waveforms.Waveform) x amplitude of the current (drive 'current') or an external circuit (drive 'circuit':
    circuit_current), its load per ampere (direction turns / S int phi dV per depth, (n_dofs,)), cross-section S
    [m^2] (the r-z area axisymmetric), R_dc [Ohm]; current / voltage / flux_linkage of the latest step, of the DRAWN
    winding; mirror_factor 2 per model mirror plane it reaches (its images in series: terminal_* unfold). heat: its
    resistive loss [J] in the heat port's window; loss_density (k,) float32 [1/m^3]: 1 W of it per winding element
    (flatnonzero order, as 1 / sigma_dc)."""
    name: str
    winding: np.ndarray
    turns: int
    direction: float
    waveform: object
    amplitude: float
    fill_factor: float
    drive: str
    load: np.ndarray = None
    area: float = math.nan
    resistance: float = math.nan
    circuit_current: complex = 0j
    current: float = 0.0
    voltage: float = 0.0
    flux_linkage: float = 0.0
    mirror_factor: float = 1.0
    # litz winding (winding_model 'litz', transient_homogenization): strands per turn, strand diameter [m], the band
    # (f_min, f_max) [Hz] of the proximity fit and skin series, proximity_poles (0: the low-order model); per build its
    # fill factor, strand radius and strand conductivity [S/m], the proximity DispersiveRegion (proximity_error: max
    # relative error of nu_r over the band) and the SkinLadder
    winding_model: str = 'uniform'
    strands: int = 1
    strand_diameter: float = 0.0
    litz_band: tuple = (DEFAULT_LITZ_F_MIN, DEFAULT_LITZ_F_MAX)
    proximity_poles: int = DEFAULT_PROXIMITY_POLES
    litz_fill: float = math.nan
    strand_radius: float = 0.0
    strand_conductivity: float = math.nan
    proximity: object = None
    proximity_error: float = math.nan
    skin: object = None
    heat: float = 0.0
    loss_density: np.ndarray = None

    def prescribed(self, time) -> float:
        return waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time)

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
class FieldBoundary:
    """Applied tangential H(t) = (H_x, H_y) x waveform on outer edges: its load per unit waveform (n_dofs,), and the
    (edges, coefficient) per side it is assembled from (again on a thin-layer dof split)."""
    name: str
    edges: np.ndarray
    load: np.ndarray
    waveform: object
    sides: list = field(default_factory=list)

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


@dataclass(eq=False)
class ExternalField:
    """Uniform applied flux density (B_x, B_y) [T] x waveform held on the window edge (the faces that are no model
    mirror plane, axisymmetric not the axis): profile = A0 per unit waveform at its held dofs (set at the build)."""
    name: str
    flux: tuple
    waveform: object
    dofs: np.ndarray = None
    profile: np.ndarray = None

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


@dataclass(eq=False)
class SolidConductor:
    """Solid (massive) conductor with its own electric potential: J = sigma (-dA/dt + g v) on its elements (g = 1
    planar, 1 / r axisymmetric), v = V / depth uniform over it; drive 'current' (net current I(t) of the unfolded
    conductor, v an unknown: one bordered row) or 'voltage' (V(t) along the depth, v known). coupling = int sigma g
    phi_i dV per depth (n_dofs), conductance G = int sigma g^2 dV per depth; current / voltage of the latest step
    belong to the DRAWN part; current_factor 2 per even mirror plane it reaches (its images in parallel)."""
    name: str
    mask: np.ndarray
    drive: str
    amplitude: float
    waveform: object
    coupling: np.ndarray = None
    conductance: float = math.nan
    resistance: float = math.nan   # DC resistance [Ohm] of the unfolded conductor
    current: float = 0.0
    voltage: float = 0.0
    drive_value: float = 0.0   # v [V/m planar, V/rad axisymmetric] of the latest step
    current_factor: float = 1.0

    def prescribed(self, time) -> float:
        """The drive of the drawn part at `time`: the unfolded current / current_factor, or the voltage."""
        value = waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time)
        return value / self.current_factor if self.drive == 'current' else value

    @property
    def terminal_current(self) -> float:
        return self.current_factor * self.current


@dataclass(eq=False)
class BHRecorder:
    """B-H loop at one window element and component (element means): (H, B) per accepted step."""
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


@dataclass(eq=False)
class _Evaluation:
    """Constitutive state at one nodal A: point B / H (w, q, 2), element means (w, 2), the single-valued element
    energies int w(B) dV per depth (w,) (0 on hysteretic elements), the saturating points' tangents (c, q, 2, 2), the
    hysteretic elements' tangents (h, 2, 2), the Jiles-Atherton trial state and the internal force int Q^T H dV
    (n_dofs,)."""
    flux: np.ndarray
    field: np.ndarray
    mean_flux: np.ndarray
    mean_field: np.ndarray
    energy: np.ndarray
    curve_tangent: np.ndarray
    hysteresis_tangent: np.ndarray
    trial: object
    force: np.ndarray
    magnet_tangent: np.ndarray = None    # (m, q, 2, 2) dH/dB at the magnet points
    magnet_along: np.ndarray = None      # (m, q) H along the easy axis there (the commit reads it)
    current_force: np.ndarray = None     # (n_dofs,) -int phi J(E) dV of the superconductors (None: none / no step)
    superconductor: tuple = None         # (E (s, q), J (s, q), dJ/dE (s, q)) of the superconducting elements
    dispersive: list = None              # per DispersiveRegion (trial branch states or None, loss rate (e,) per depth)
    layer_energy: float = 0.0            # 1/2 r . K_layer r of an infinite-element layer (r: _layer_values) per depth


class MagneticTransientFEMPhysics(SubStepLoop, MirrorTotals, PhysicsSolver):
    """Transient A_z / A_phi on a fem.domain.TriangleDomain (P1, window elements; dofs no window element touches, the
    insulation edges, the axis and the external-field edges held): backward Euler or BDF2 with a Newton loop per step on
    the nonlinear elements."""

    name = 'magnetic'
    type_label = 'magnetic_fields_transient'
    material_schema = dict(MAGNETIC_TRANSIENT_SCHEMA)

    def __init__(self, domain, time_step: float, thickness: float = 1.0, nonlinear_tolerance: float = 1e-8,
                 nonlinear_max_iterations: int = 30, host_solver=None, axisymmetric=False,
                 time_scheme='backward_euler', hysteresis_model='component', adaptive_time_step=False,
                 time_tolerance=DEFAULT_TIME_TOLERANCE, periodic_study=False, displacement=False):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'{self.type_label}: thickness must be finite and > 0 m, got {thickness}')
        # displacement_current: eps d2A/dt2 beside sigma dA/dt in the eddy elements (_bind_permittivity)
        self.displacement = bool(displacement)
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        if time_scheme not in TIME_SCHEMES:
            raise ValueError(f'{self.type_label}: time_scheme must be one of {TIME_SCHEMES}, got {time_scheme!r}')
        if hysteresis_model not in HYSTERESIS_MODELS:
            raise ValueError(f'{self.type_label}: hysteresis_model must be one of {HYSTERESIS_MODELS}, got '
                             f'{hysteresis_model!r}')
        self.time_step = float(time_step)
        # built for the periodic_steady_state study only: the harmonic balance takes the exact per-harmonic laws, so
        # no time-domain series is built (litz proximity fit and skin ladder, impedance-boundary fit: their build
        # errors and fit warnings would be spurious) and step raises
        self.periodic_study = bool(periodic_study)
        self.adaptive_time_step = bool(adaptive_time_step)
        self.time_tolerance = check_time_tolerance(self.type_label, time_tolerance)
        self.thickness = float(thickness)
        self.axisymmetric = bool(axisymmetric)
        self.depth = 2.0 * math.pi if self.axisymmetric else self.thickness   # totals per depth unit x depth
        self.time_scheme = time_scheme
        self.hysteresis_model = hysteresis_model
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        # the system is real (float64 factor); its kept-factor re-solves (GMRES: the conductor border makes it
        # indefinite) run at RECYCLE_RTOL for a linear model, newton_reuse_tolerance in a Newton (_system_operator)
        self._factor = RecycledFactor(self.host_solver, real=True, reuse_tolerance=RECYCLE_RTOL)
        self._fixed_factor = RecycledFactor(self.host_solver, real=True)   # K0 of the condensed band
        self._operator_cache = OperatorCache(OPERATOR_CACHE_SIZE)   # c0 / dt -> _CachedOperator (_caches_operators)
        self._revision_count = 0   # operator revisions ever issued (never reset: a kept factor's revision stays unique)
        self.circuit = None
        self._controller = None      # StepController of the circuit sub-steps (None: a new one at the next step)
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
        self._base_dofs = self.dofs   # the unsplit full map (thin layers split self.dofs at the build: _bind_surfaces)
        self.element_map = lagrange_dofs(mesh, 0)
        self.band = None
        self._band_elements = np.zeros(self.window.size, dtype=bool)
        # infinite-element layer (set_infinite_elements): its InfiniteElementMap, its elements, their constant mapped
        # curl-curl blocks (l, 3, 3), the FEM elements then the layer's (the operator's block rows) and its CSR; beside
        # an external field the unit lift g on the modelled region's dofs, the unit applied load int_inner nu0 Q^T B0,
        # the committed lift f(t_n) g (0 at rest) and the trial one of the step being solved (_layer_values)
        self._infinite = None
        self._layer_elements = np.zeros(0, dtype=np.int64)
        self._layer_blocks = self._block_rows = self._layer_matrix = None
        self._lift_unit = self._applied_load = self._layer_lift = self._trial_lift = None
        self._last_layer_energy = 0.0
        # BEM exterior (set_bem_exterior): its window faces, dof limit and return distance (planar); of the build the
        # closed (axisymmetric: anchored)
        # ExteriorBlock (kept while the image planes repeat), the dof of each of its trace nodes and (_local_dofs,
        # FixedPatternCsr of the FEM elements and the block, its constant data); the outer edges with a face condition
        self.bem_faces = frozenset()
        self.return_distance = None
        self._exterior_limit = None
        self._exterior = None
        self._exterior_positions = np.zeros(0, dtype=np.int64)
        self._exterior_pattern = None
        self._conditioned = np.zeros(mesh.n_edges, dtype=bool)
        self.runtime_warnings = []   # logged by the study (the net current of a BEM exterior, once)
        self._current_scale = 0.0    # largest int |J| dA of a step so far [A]: that warning's reference
        self._net_current_warned = False
        # thin layers, thin gaps and impedance boundaries (transient_surfaces): the features, the outer faces they
        # claim, their TransientSurfaces of the build (None without), the impedance conductors left out of the FEM, the
        # per-element measure (x r axisymmetric) their heat is spread over
        self._layers = []
        self._layer_faces = {}
        self._surfaces = None
        self._surface_dirty = False
        self._excluded = np.zeros(self.window.size, dtype=bool)
        self._mesh_measure = None
        self._set_active(self.window.copy())
        self._outer_edges = lagrange_dofs(mesh, 1, elements=self.window).boundary_edges()
        self._face_edges = {face: window_face_edges(mesh, face) for face in _FACES}
        self._natural = np.zeros(mesh.n_edges, dtype=bool)   # PMC / symmetry / applied-field edges (else insulation)
        # periodic / sector conditions (add_periodic_condition): their (destination, source, sign) dof pairs, the
        # PeriodicConstraints, its MasterSlaveReduction of the free dofs (None: the free dofs solve directly), the edges
        self._periodic_pairs = []
        self._periodic_ties = None
        self._reduction = None
        self._periodic_edges = np.zeros(0, dtype=np.int64)
        self.periodic_faces, self.antiperiodic_faces = frozenset(), frozenset()   # MirrorTotals' copy factor
        self.sector_factor, self.sector_rotation = 1, False
        self._periodic_conditions = []   # the PeriodicConditions (a moving band takes its sector or period from it)
        self.coils, self.boundaries, self.probes, self.bh_loops = [], [], [], []
        self.conductors = []
        self.external = None
        self.harmonics = None
        self._harmonic_request = None   # add_harmonic_analysis arguments until the build resolves the period
        self._bh_curves = []            # (host bool element mask, saturation.BHCurve), later wins
        self._bordered = []          # the current-driven conductors (one border row each, in this order)
        self._element_drive = np.zeros(0)   # (w,) v of each FEM element's solid conductor (0 elsewhere)
        self.values = np.zeros(self.dofs.n_dofs)
        self._previous = None        # A one step back (BDF2 history) and that step's dt
        self._dt_previous = None
        # displacement current (_bind_permittivity; None without): eps0 eps_dc per FEM element (0 in windings and
        # laminated cores), its P1 mass blocks and CSR M_eps, the committed rate R_n = dA/dt (None: at rest, 0) and
        # R_n-1 (BDF2 history; None before the first step), the step's load M_eps (c0 / dt history + rates) / dt
        self._permittivity = self._permittivity_blocks = self._permittivity_mass = None
        self._rate = self._previous_rate = None
        self._displacement_load = None
        self.time = 0.0
        self.n_steps = 0
        self._newton_iterations = 0
        self._line_search_steps = 0
        self._linear_dirty = True
        self._operator_key = None    # (scale_key(c0 / dt), theta) of the kept operator
        self._fem_operator = None    # (scale_key(c0 / dt), K + c0 / dt M of the FEM elements) of the last assembly
        self._operator_cache.clear(keep=self._factor)
        self._turning_operator = None   # (factor matrix without its rotor-stator values, their slots, sources in the
        # band's cross block) of a linear model with a moving band
        self._condensed = None       # CondensedBand of such a model once its angles have paid for it, else None
        self._turned_angles = 0      # rotor angles solved on the turned operator since the last assembly
        self._condensed_angles = 0   # rotor angles solved on the condensed band (work counter)
        self._condense_bands = True  # False: every angle on the turned operator (the self-test's reference run)
        self._remanent_load = 0.0    # int nu B_r . curl phi dV of a linear model's magnets (n_dofs)
        self._operator_revision = 0
        self._matrix_free = None
        self._ja = None
        self._ja_initial = None      # (h, 2) initial JA magnetisation M0 [A/m] of the hysteretic elements, else None
        self._magnet = None          # magnet_law.MagnetLaw of the nonlinear magnets (its caps persist), else None
        self._magnet_positions = np.zeros(0, dtype=np.int64)
        self._magnet_rows = np.zeros((0, 1), dtype=np.int64)   # (m, q) law rows of the magnet points
        self._magnet_block = None
        self.superconductors = []    # superconductor.SuperconductorRegion per feature
        self._applied_centre = None  # reference point of a planar external field held on the window edge
        self._sc = None              # superconductor.SuperconductorTerms of the build, else None
        # pieces whose net current is held at 0 (_bind_pieces): number per FEM element (-1 none), count, int sigma phi
        # dA / int sigma dA of their metal, 1 . (C + K_upwind) of the moving ones, the power-law tangent's and v of the
        # latest step; the periodic study holds them as SolidConductors of current 0 (_passive, in _bordered)
        self._pieces, self._piece_count, self._passive = None, 0, []
        self._piece_coupling = self._piece_conductance = self._piece_tangent = self._piece_drive = None
        self._piece_motion = None
        # passive_pieces.LoosePieces of the metal beside coils (_bind_loose; None without any), the metal it was made
        # for, the positions among the FEM elements and the surface terms of its rows
        self._loose = self._loose_key = None
        self._loose_elements, self._loose_terms = np.zeros(0, dtype=np.int64), []
        # laminated cores (add_lamination) and litz windings (add_coil winding 'litz'), transient_homogenization: the
        # lamination features, the DispersiveRegions of the build (their elements take curve index DISPERSIVE), the
        # laminated window elements (no eddy current there: the sheets' own is in the series), the step's load int Q^T
        # offset dV of the regions' affine laws (n_dofs; None outside a step)
        self.laminations = []
        self._dispersive = []
        self._laminated = np.zeros(self.window.size, dtype=bool)
        self._dispersive_load = None
        self._nonlinear = False
        self._hysteretic = np.zeros(0, dtype=np.int64)   # positions (among the FEM elements) of the hysteretic ones
        self._hysteretic_curl_norm = 0.0   # 2-norm over the free dofs of int |curl phi_i| dV over the hysteretic ones
        # (dt, c0, history w_n A_n + w_previous A_n-1, held values at the step end, circuit StageCoefficients or None)
        # of the step being solved (circuit_ports)
        self._step_context = None
        self._energies = _rest_energies()
        self._band_energy = 0.0      # E_band(A, theta) [J] of the last accepted step (0 at rest)
        self._core_losses = CoreLossSet(mesh.n_elements, self._label())
        self._core_time = None       # TimeDomainCoreLoss over the core-loss elements (built with the linear data)
        self._core_positions = np.zeros(0, dtype=np.int64)   # their positions among the FEM elements
        self._element_values = {name: np.zeros(mesh.n_elements) for name in TRANSIENT_FIELD_NAMES}
        self._state = {name: self.xp.zeros(mesh.n_elements, dtype=DTYPE) for name in TRANSIENT_FIELD_NAMES}
        self._loss_energy = np.zeros(mesh.n_elements)   # J/m^3 per element since the last take_loss_power
        self._loss_time = 0.0
        self._periodic = None        # periodic_fem.PeriodicSteadyState of a periodic_steady_state study (else None)
        self.step_recorders = []     # objects with record(solver) / clear(): machine_outputs.MachineOutputs
        self.moving = []             # motion2d.MovingConductor2D regions (add_moving_conductor)
        self._motion_parts = []      # motion2d.MotionPart of the build (_bind_motion; [] without a moving region)
        self._still_parts = []       # motion2d.still_parts of the still moving regions (outputs only, _bind_motion)
        self._motion_rows = []       # per part its positions among the FEM elements
        self._motion_warnings = []   # Peclet warnings of streamline regions (finalize_warnings)

    def _set_active(self, active) -> None:
        """The FEM elements (window minus a moving band) and their point rule: planar one point per element (B of P1
        is constant), axisymmetric the degree-AXISYMMETRIC_DEGREE rule with weights x r (per radian); the curl
        operator, the element measures and basis integrals, the element-mean operator, the conductor weights g (1 /
        r axisymmetric); the last-step B / H reset (before the first step only)."""
        self.active = active
        self.elements = np.flatnonzero(active)
        self._local_dofs = self.dofs.element_dofs[self.elements]                  # (w, 3)
        mesh = self.dofs.mesh
        if self.axisymmetric:
            rule = triangle_rule(AXISYMMETRIC_DEGREE)
            reference = rule.points
        else:
            reference = np.full((1, 2), 1.0 / 3.0)
        geometry = element_geometry(mesh, self.elements, reference, self.dofs.geometry_order)
        values, reference_gradients = lagrange_basis(1, reference)
        gradients = physical_gradients(reference_gradients, geometry.inverse)
        operator = curl_operator(values, gradients, geometry.points, self.axisymmetric)
        if self.axisymmetric:
            radius = geometry.points[..., 0]
            if not (radius > 0.0).all():
                raise ValueError(f'{self._label()}: axisymmetric elements must lie at r = x > 0 (the axis is x = 0)')
            weights = rule.weights[None, :] * geometry.determinant * radius
            drive = 1.0 / radius                                      # g = 1 / r of the solid-conductor drive
        else:
            measure, _ = element_basis_integrals(self.dofs, 2)
            weights = measure[self.elements][:, None]
            drive = np.ones_like(weights)
        self._weights = weights                                       # (w, q) per depth
        self._operator = operator                                     # (w, q, 2, 3)
        self._block = CurlBlock(self.elements, self._local_dofs, weights, geometry.points, values, operator)
        self._basis_values = values                                   # (q, 3)
        self._measure = weights.sum(axis=1)                           # (w,) int dV per depth
        self._basis = weights @ values                                # (w, 3) int phi dV per depth
        self._mean_operator = np.einsum('wqcn,wq->wcn', operator, weights) / self._measure[:, None, None]
        self._drive_points = drive                                    # (w, q) g at the points
        self._section = (weights * drive).sum(axis=1)                 # (w,) cross-section (r-z) area
        self._conductor_weights = weights * drive * drive             # (w, q) w g^2
        self._conductor_basis = (weights * drive) @ values            # (w, 3) int g phi dV per depth
        self._mean_drive = self._section / self._measure              # (w,) element mean of g
        self._last_B = np.zeros((self.elements.size, values.shape[0], 2))
        self._last_H = np.zeros_like(self._last_B)
        self._last_mean_B = np.zeros((self.elements.size, 2))
        self._last_energy = np.zeros(self.elements.size)

    def _sub_block(self, positions) -> CurlBlock:
        block = self._block
        return CurlBlock(block.elements[positions], block.element_dofs[positions], block.weights[positions],
                         block.points[positions], block.basis, block.operator[positions])

    def finalize(self) -> None:
        """Materials, held dofs and coil data now (bad inputs fail before the first step); a circuit coil no
        external circuit names is an error; adaptive steps without an external circuit (their error is the circuit's
        and its coil flux linkages') warn and are fixed steps (check_step_control). finalize_warnings: litz proximity
        models whose error over their band exceeds FIT_TOLERANCE."""
        unbound = [coil.name for coil in self.coils
                   if coil.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(coil))]
        if unbound:
            raise ValueError(f"{self._label()}: coil(s) {', '.join(unbound)} have drive 'circuit' but no "
                             'external_circuit feature names them')
        if not self.periodic_study:   # (no time steps there)
            check_step_control(self, needs_circuit=True)
        self._build_linear()
        self.finalize_warnings = [
            f"{self._label()}: litz coil '{coil.name}': the {'low-order' if not coil.proximity_poles else 'fitted'} "
            f'proximity model deviates by up to {100.0 * coil.proximity_error:.2g} % from the exact bundle reluctivity '
            f'over {coil.litz_band[0]:g} .. {coil.litz_band[1]:g} Hz (on its dispersive part; above '
            f'{100.0 * FIT_TOLERANCE:g} %): ' + ('the strands are not thin against the skin depth there: set '
                                                 'proximity_poles' if not coil.proximity_poles else
                                                 'raise proximity_poles or narrow the band')
            for coil in self.coils if coil.winding_model == 'litz' and not self.periodic_study
            and not coil.proximity_error <= FIT_TOLERANCE] + list(self._motion_warnings)

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & set(JA_PARAMETERS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: Jiles-Atherton parameters cannot change during a run (the '
                                 'hysteresis state would lose its meaning)')
            self._ja = None   # rebuilt from the new arrays (demagnetised) at the next build
            self._hysteretic = np.zeros(0, dtype=np.int64)
            self._linear_dirty = True
        if names & set(JA_INITIAL_ARRAYS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: the initial Jiles-Atherton magnetisation cannot change during a '
                                 'run')
            self._ja = None   # rebuilt and magnetised from the new arrays at the next build
            self._hysteretic = np.zeros(0, dtype=np.int64)
            self._linear_dirty = True
        if names & (TRANSIENT_OPERATOR_ARRAYS | set(REMANENCE_ARRAYS) | {SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}
                    | set(MAGNET_ARRAYS)):
            self._linear_dirty = True   # a magnet parameter change (temperature) keeps the caps
        if self.displacement and names & set(PERMITTIVITY_ARRAYS):
            self._linear_dirty = True   # M_eps (the rate state keeps its meaning)

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0 (A, BDF history, hysteresis state, energies,
        circuit, harmonic windows) and clear the probe series."""
        for probe, *_ in self.probes:
            probe.clear()
        for loop in self.bh_loops:
            loop.clear()
        for recorder in self.step_recorders:
            recorder.clear()
        self.values = np.zeros(self.dofs.n_dofs)
        self._previous = self._dt_previous = None
        self._rate = self._previous_rate = None
        self.time = 0.0
        self.n_steps = 0
        self._energies = _rest_energies()
        self._band_energy = 0.0
        if self._core_time is not None:
            self._core_time.reset(np.zeros((self._core_positions.size, 2)))
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        if self._surfaces is not None:
            self._surfaces.reset()
        for array in (self._last_H, self._last_B, self._last_mean_B, self._last_energy):
            array[...] = 0.0
        self._last_layer_energy = 0.0
        self._trial_lift = None
        if self._layer_lift is not None:   # back at rest: no lift
            self._layer_lift = np.zeros_like(self._layer_lift)
        self._element_values = {name: np.zeros(self.window.size) for name in TRANSIENT_FIELD_NAMES}
        for name in TRANSIENT_FIELD_NAMES:
            self._state[name][...] = 0.0
        for coil in self.coils:
            coil.current = coil.voltage = coil.flux_linkage = coil.heat = 0.0
            coil.circuit_current = 0j
            if coil.skin is not None:
                coil.skin.reset()
        for region in self._dispersive:
            region.reset()
        self._dispersive_load = None
        for conductor in self.conductors:
            conductor.current = conductor.voltage = conductor.drive_value = 0.0
        for region in self.moving:
            region.clear()
        self._element_drive[...] = 0.0
        self._piece_drive = None
        if self._loose is not None:
            self._loose.clear()
        self._periodic = None
        if self._ja is not None:
            self._ja.reset()
            self._magnetize_ja()
        if self._magnet is not None:
            self._magnet.reset()
        for region in self.superconductors:
            region.clear()
        if self._sc is not None:
            self._sc.clear_step()
        if self.band is not None:
            self.band.clear()
        if self.harmonics is not None:
            self.harmonics.reset()
        self._linear_dirty = True
        self._controller = None
        if self.circuit is not None:
            self.circuit.reset()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """One step over [t, t + dt] (fields, probes and coil values belong to t + dt; with an external circuit
        sub-steps: _circuit_steps); dt None / inf: only a probe sample at t (end-of-run flush)."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt):
            self._record_probes(t)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a step needs dt > 0, got {dt}')
        if self.periodic_study:
            raise ValueError(f'{self._label()}: built for the periodic steady-state study (no time-domain series of '
                             'the litz windings or impedance boundaries): no time step')
        if self._periodic is not None:
            raise ValueError(f'{self._label()}: a time step after a periodic steady-state solve (its state is no '
                             'time-step history): reset the solver first')
        dt = float(dt)
        if self.circuit is None:
            self._accept(self._attempt(t + dt, dt, None if self._previous is None
                                       else bdf_history(dt, self._dt_previous)))
        else:
            self._circuit_steps(t, t + dt)
        self._record_probes(t + dt)

    def _step_controller(self, t) -> StepController:
        """The sub-step controller at time t: the running one when it is there, else a new one (sub_steps.
        start_controller: restart, from the circuit's committed time), the port projections of the reset state handed
        to the circuit before its first step."""
        if controller_at(self._controller, t):
            return self._controller
        circuit = self.circuit
        controller = start_controller(t, circuit, self.time_scheme, self.time_step, self.adaptive_time_step,
                                      self._label())
        if not circuit.history and not circuit.system.pending:
            coils = {coil.name: coil for coil in self.coils if coil.drive == 'circuit'}
            free = self._free
            circuit.set_port_start([float(coils[name].load[free] @ self.values[free])
                                    for name in circuit.system.port_names])
        self._controller = controller
        return controller

    def _circuit_steps(self, t, t_end) -> None:
        """Sub-steps from t to t_end with the external circuit (core.sub_steps.SubStepLoop: landing on the circuit's
        breakpoints, adaptive steps judged on FieldCircuit.step_error with rtol = time_tolerance; the first step from
        the initial state is accepted unjudged and followed by a restart: its history point is the rest state, which
        the sources need not hold)."""
        self._run_sub_steps(self._step_controller(t), t_end)

    def _sub_step_unjudged(self) -> bool:
        return not self.circuit.history

    def _sub_step_error(self, attempt, previous, order) -> float:
        return self.circuit.step_error(rtol=self.time_tolerance)

    variable_time_step = True

    def set_time_step(self, time_step) -> None:
        change_time_step(self, time_step)

    def dt_limit(self) -> float:
        return self.time_step

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx'):
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def take_loss_power(self, out, windings=False) -> bool:
        """Heat-coupling port (magnetic_transient_heat_loss): write the mean loss density [W/m^3] per element since
        the last call into out ((n_elements,) on the backend), then restart the window; False (out untouched) when no
        step ran since. Loss = sigma (g v - dA/dt)^2 of every active element plus the step work int H . dB of the
        hysteretic elements: over whole periods of a periodic drive the hysteresis loss, over other windows it also
        holds that window's change of stored energy (either sign); plus the loss of the thin layers and impedance
        boundaries in the elements beside their edges (transient_surfaces: an interior sheet edge half into each side,
        an outer-face edge into the element beside it, an impedance outline into the conductor's own excluded
        element); plus the laminated cores' sheet eddy-current loss and the litz windings' proximity loss in their
        elements (the auxiliary-state dissipation, also in q_eddy); with windings the resistive loss of the stranded
        coils (R_dc I^2 with a litz winding's skin effect), spread over their elements as 1 / sigma_dc. Each call
        restarts the window: one reader per physics."""
        if not self._loss_time > 0.0:
            return False
        out[...] = self.xp.asarray(self._loss_energy / self._loss_time, dtype=DTYPE)
        for coil in self.coils:
            if windings and coil.heat != 0.0:
                add_to_cells(out, np.flatnonzero(coil.winding), coil.heat / self._loss_time * coil.loss_density)
            coil.heat = 0.0
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def renderer(self):
        """FEMFieldRenderer of this instance: the harmonic_* infos take the unit and mirror parity of the analysed
        field (dc: its parity, amplitude even, phase [rad] its phase parity)."""
        def label():
            return f't = {self.time:.4g} s, step {self.n_steps}'
        infos = dict(MAGNETIC_TRANSIENT_FIELD_INFOS)
        if self.harmonics is not None:
            base = infos[self.harmonics.field]
            infos['harmonic_dc'] = replace(infos['harmonic_dc'], unit=base.unit, parity=base.parity,
                                           label=f'Harmonic analysis: mean of {base.label}')
            infos['harmonic_amplitude'] = replace(infos['harmonic_amplitude'], unit=base.unit,
                                                  label=f'Harmonic analysis: amplitude of {base.label}')
            infos['harmonic_phase'] = replace(infos['harmonic_phase'], parity=f'phase_{base.parity}',
                                              label=f'Harmonic analysis: phase of {base.label}')
        return FEMFieldRenderer(self, 'magnetic', infos, label)

    def magnetic_stress_fields(self) -> tuple:
        """model.solver_hooks.MagneticStressSolver: ((B_x, B_y), (H_x, H_y)) float32 (n_elements,) on the backend,
        planar (x, y) or axisymmetric (r, z) element means of the latest step (the published state arrays, read only):
        H the constitutive one (linear and remanent nu (B - B_r), the saturation curve per point, the Jiles-Atherton H
        of the element-mean B; moving-band elements B / mu0), axisymmetric means r-weighted; zeros before the first
        step and off the window."""
        return (self._state['B_x'], self._state['B_y']), (self._state['H_x'], self._state['H_y'])

    def rotor_frame(self):
        """None without a moving band, else (host bool per element: the rotor, window elements whose centroid lies
        inside the band's inner radius (a linear band: on its mover's side; their fields in the rotor frame, the band's
        own are the lab's), to_lab(force, moment) taking a rotor-frame total (about the origin) to the lab at the
        committed angle or displacement (MovingBand.to_lab), the band name) for force totals."""
        band = self.band
        if band is None:
            return None
        radius, _ = band.polar(self.domain.host_centroids(clamp_to_physical=False))
        return self.window & (radius < band.r_inner), band.to_lab, band.name

    @property
    def n_solves(self) -> int:
        return self.n_steps

    @property
    def host_factor_bytes(self):
        return (self._factor if self._condensed is None else self._fixed_factor).factor_bytes

    def steady_state_stop(self):
        """SteadyStateStopSolver: None without a harmonic_analysis that may stop the study, else whether its periodic
        steady state is reached."""
        if self.harmonics is None or not self.harmonics.stop_enabled:
            return None
        return bool(self.harmonics.stop)

    def scalars(self) -> dict:
        """The cumulative energies of _energies [J] x window_mirror_factor (hysteresis_energy: int H . dB over the
        hysteretic elements; eddy_energy, eddy_loss [W] of the latest step; the bookkeeping input_energy,
        magnetic_energy, numerical_dissipation) and energy_balance_error [J] (_finish_step), per coil <coil>_current /
        _voltage / _flux_linkage (the unfolded terminal values), per solid conductor <conductor>_current / _voltage
        (terminal), a moving band's <band>_torque [N m], _angle [deg], _speed [rpm], _mechanical_work [J],
        _mechanical_power [W] (torque x speed of the latest step) (dynamic
        also _kinetic_energy, _friction_energy, _load_energy [J], with stops or a return spring _spring_energy,
        _impact_loss, _motion_dissipation [J], _impacts and _contact_torque [N m] / _contact_force [N]), a linear
        band's _force [N], _position [m] and _speed [m/s] in place of the first three; with moving conductors
        mechanical_power [W] (int v . (J x B) dV over them at the latest step: the field's work rate on them, a term
        of the balance through its time sum mechanical_energy [J]) and per region motion2d.region_scalars (_power,
        _loss, force / torque, _axis_torque, _work); per core_loss <feature>_loss [W], a
        harmonic_analysis's <feature>_steady / _steady_time / _change, per thin layer / impedance boundary
        <feature>_loss [W] of the latest step and with them surface_loss_energy [J] (their cumulative loss, a term of
        the balance), with displacement_current electric_energy [J] (the stored (1/2) int eps |dA/dt|^2 dV, a term of
        the balance), per laminated core <feature>_loss [W] (sheet eddy currents) and per litz coil
        <coil>_proximity_loss and <coil>_ohmic_loss [W] (R_dc and skin effect: the strand ladder) of the latest step,
        whole model, with homogenized_loss_energy [J] (the cores' and proximity losses summed over time, a term of the
        balance); with a planar BEM exterior exterior_current [A] (the net current of the latest step with every image,
        which returns at the return distance); {} before a step. After a periodic steady-state solve: its period-mean
        values (periodic_fem.PeriodicSteadyState.scalars)."""
        if self._periodic is not None:
            return self._periodic.scalars()
        if self.n_steps == 0:
            return {}
        factor = self.window_mirror_factor
        values = {name: factor * value for name, value in self._energies.items()}
        lossy = [item for item in self._layers if not isinstance(item, ThinGap)]
        if not lossy:
            values.pop('surface_loss_energy')
        if not self._dispersive:
            values.pop('homogenized_loss_energy')
        if not self.coils:
            values.pop('winding_loss')
            values.pop('winding_energy')
        if not self.moving:
            values.pop('mechanical_power', None)
            values.pop('mechanical_energy', None)
        if not self.displacement:
            values.pop('electric_energy')
        rotor_work = 0.0 if self.band is None else self.band.mechanical_work
        values['energy_balance_error'] = (values['input_energy'] - values['magnetic_energy'] - rotor_work
                                          - values['hysteresis_energy'] - values['eddy_energy']
                                          - values['numerical_dissipation'] - values.get('surface_loss_energy', 0.0)
                                          - values.get('homogenized_loss_energy', 0.0)
                                          - values.get('mechanical_energy', 0.0)
                                          - values.get('electric_energy', 0.0))
        values.update(region_scalars(self.moving, self.mirror_faces, self.domain.mesh.window, self.axisymmetric,
                                     work=True))
        scale = factor * self.depth
        for core in self.laminations:
            values[f'{core.name}_loss'] = scale * core.region.loss
        for coil in self.coils:
            if coil.winding_model == 'litz':
                values[f'{coil.name}_proximity_loss'] = scale * coil.proximity.loss
                values[f'{coil.name}_ohmic_loss'] = factor * coil.skin.loss
        values.update({f'{item.name}_loss': self.layer_results(item)['loss'] for item in lossy})
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})
        if self.superconductors:
            period = common_period(self._drive_waveforms())
            for region in self.superconductors:
                values.update({f'{region.name}_loss': factor * region.loss, f'{region.name}_energy': factor
                               * region.energy, f'{region.name}_cycle_loss': factor * region.cycle_loss(period)})
        for coil in self.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in self.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.voltage})
        if self.bem_faces and not self.axisymmetric:
            values['exterior_current'] = self.exterior_current
        if self.band is not None:
            values.update({f'{self.band.name}_{quantity}': value for quantity, value in self.band.scalars().items()})
        if self.harmonics is not None:
            values.update(self.harmonics.scalars())
        return values

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations,
                    'line_search_steps': self._line_search_steps}
        if self.band is not None and self.band.dynamic:
            counters['motion_iterations'] = self.band.motion_iterations
        if self.band is not None:
            counters['condensed_angles'] = self._condensed_angles
        if self._controller is not None:   # circuit sub-steps since the controller started (a restore restarts it)
            counters.update({f'sub_step_{name}': value for name, value in self._controller.counters().items()})
        if self._periodic is not None:
            counters.update(self._periodic.work_counters())
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_periodic_steady_state(self, options):
        """PeriodicSteadyStateSolver (the periodic_steady_state study): the periodic steady state of the drives by
        harmonic balance (periodic_fem.PeriodicSteadyState; options: its keyword arguments, PERIODIC_OPTIONS) from
        rest, but nonlinear magnets keep the demagnetisation of earlier solves and steps (reset_records makes them
        virgin) and leave with that of the solved cycle; -> its PeriodicOutcome (one label per stored sample of the
        period)."""
        from .periodic_fem import PeriodicSteadyState   # lazy: only the periodic study needs it
        if self.displacement:
            raise ValueError(f'{self._label()}: displacement_current beside the periodic_steady_state study: the '
                             'harmonic balance takes no displacement term (use magnetic_fields_ac, or step in time)')
        if self.moving:
            raise ValueError(f"{self._label()}: moving conductor(s) {', '.join(r.name for r in self.moving)} beside "
                             'the periodic_steady_state study: the harmonic balance does not take the motion term '
                             '(step in time, or use magnetic_fields_ac for a sinusoidal steady state)')
        magnet = self._magnet
        caps = None if magnet is None else magnet.cap
        self.reset_records()
        self._build_linear()
        if magnet is not None and self._magnet is magnet:   # (a changed magnet element set starts virgin)
            magnet.cap = caps
        self._periodic = PeriodicSteadyState(self, **options)
        try:
            return self._periodic.solve()
        except Exception:
            self._periodic = None
            raise

    def select_periodic_sample(self, number) -> None:
        """Show sample `number` (1..n_samples) of the solved period: fields, coil / conductor values, a probe sample."""
        if self._periodic is None:
            raise ValueError(f'{self._label()}: select_periodic_sample before solve_periodic_steady_state')
        self._periodic.select_sample(number)

    def solve_summary(self):
        if self._periodic is not None and self._periodic.results is not None:
            return f'{self.host_solver.back_end} P1 triangles: {self._periodic.summary()}'
        if self._matrix_free is None and self._condensed is None:
            return None
        solver = self.host_solver
        geometry = 'axisymmetric' if self.axisymmetric else 'planar'
        return (f'{solver.back_end} P1 triangles ({geometry}, {self.time_scheme}), {self._free.size:,} unknowns, '
                f'{self.n_steps} steps, {self._newton_iterations} Newton iterations, {solver.n_factorizations} '
                f'factorisations, {solver.n_recycled_solves} recycled'
                + (f', {self._condensed_angles} rotor angles on the condensed band' if self._condensed_angles else ''))

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_mirror_faces(self, faces) -> None:
        """MirrorTotals.set_mirror_faces ({face: sign of A}: +1 a symmetry plane, -1 an insulation plane); refused
        beside a moving band (the rotating band has no mirror image)."""
        if self.band is not None and faces:
            raise ValueError(f'{self._label()}: model mirror planes beside the moving band '
                             f"'{self.band.name}' (a moving part has no mirror image): model the full machine")
        super().set_mirror_faces(faces)

    def set_natural(self, edges, what='perfect_magnetic_conductor') -> None:
        """Perfect magnetic conductor (n x H = 0, natural) on outer edges (unselected outer edges stay insulation)."""
        edges = self._outer(edges, what)
        self._natural[edges] = True
        self._linear_dirty = True

    def set_symmetry(self, edges) -> None:
        """Symmetry (dA/dn = 0, natural) on outer edges: a model mirror plane where A is even (the definition passes
        the plane to set_mirror_faces; the build checks the faces agree)."""
        self.set_natural(edges, 'symmetry')

    def set_insulation(self, edges) -> None:
        """Magnetic insulation (A = 0) on outer edges, the default: undoes an earlier natural feature there (an
        applied-field load on them then lands on held dofs only)."""
        edges = self._outer(edges, 'magnetic_insulation')
        self._natural[edges] = False
        self._linear_dirty = True

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (periodic.PeriodicCondition): every A dof on the source face's window edge ties
        to the dof at its image on the destination face, A_dst = sign A_src (fem.periodic_constraints; matched within
        MATCH_TOLERANCE x the longest window side, unmatched points raise); the faces are natural and take no other
        face condition, held values propagate through the classes, the free dofs solve on their class roots (P^T K P
        with the border and circuit columns restricted). Totals count condition.copies (MirrorTotals). Before the
        coils and conductors and before a moving band (which becomes one sector of a rotation: add_moving_band, or one
        period of a translation: add_linear_moving_band), refused
        beside an external field or infinite elements and, axisymmetric, anything but a translation along z."""
        from ...fem.mesh import FACE_BITS
        from ...fem.periodic_constraints import MATCH_TOLERANCE, PeriodicConstraints, lagrange_pairs
        if self._infinite is not None:
            raise ValueError(f'{self._label()}: periodic condition {condition.name!r} beside infinite elements is not '
                             'supported')
        faces = tuple(condition.faces)
        bad = [face for face in faces if face not in _FACES]
        if bad:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} needs faces of {_FACES}, got "
                             f"{', '.join(bad)}")
        if self.band is not None:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} after the moving band "
                             f"'{self.band.name}': add the condition first (the band takes its harmonic orders and "
                             'its arc or period from it)')
        if self.external is not None:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} cannot join external_field "
                             f"'{self.external.name}' (it holds the cut faces; a uniform field is no periodic image)")
        if self.axisymmetric and (condition.symmetry.kind == 'rotation' or 'x_lo' in faces or 'x_hi' in faces):
            raise ValueError(f'{self._label()}: an axisymmetric model takes a periodic condition only as a translation '
                             f'along z (y_lo -> y_hi); {condition.name!r} is a {condition.symmetry.kind} on '
                             f"{', '.join(faces)}")
        mesh = self.domain.mesh
        ring = [face for face in faces if (mesh.pml_faces & FACE_BITS[face]).any()]
        if ring:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} sits on {', '.join(ring)}, which "
                             'carries a PML layer: a periodic cut has no layer outside it')
        if self._layers:
            raise ValueError(f"{self._label()}: periodic condition {condition.name!r} beside the thin layers / "
                             f"impedance boundaries {', '.join(item.name for item in self._layers)}: not supported "
                             '(the dof split and the periodic ties share no numbering)')
        self._register_periodic(condition)
        self._periodic_conditions.append(condition)
        x0, y0, x1, y1 = (float(value) for value in mesh.window[:4])
        source = self.dofs.edge_dofs(self._face_edges[condition.source_face])
        destination = np.unique(np.concatenate([self.dofs.edge_dofs(self._face_edges[face])
                                                for face in condition.destination_faces]))
        destination_ids, source_ids = lagrange_pairs(self.dofs.dof_points(), source, destination, condition.symmetry,
                                                     MATCH_TOLERANCE * max(x1 - x0, y1 - y0),
                                                     f'{self._label()} periodic condition {condition.name!r}')
        self._periodic_pairs.append((destination_ids, source_ids,
                                     np.full(destination_ids.size, float(condition.sign))))
        self._periodic_ties = PeriodicConstraints(self.dofs.n_dofs,
                                             *(np.concatenate(parts) for parts in zip(*self._periodic_pairs)),
                                             label=self._label)
        edges = np.unique(np.concatenate([self._face_edges[face] for face in faces]))
        self._periodic_edges = np.union1d(self._periodic_edges, edges)
        self._natural[edges] = True
        self._linear_dirty = True

    def add_field_boundary(self, name, edges_by_side, H_x, H_y, waveform='sine', frequency=50.0, phase=0.0):
        """Applied tangential H (amplitudes H_x, H_y [A/m] x the waveform: a waveforms.Waveform, or 'sine' /
        'constant' with frequency [Hz] and phase [deg]) on outer edges {side: edges}: the natural load -int (n x H) .
        e phi ds (x r per radian axisymmetric); the edges become natural."""
        waveform = as_waveform(waveform, frequency, phase)
        sides = []
        selected = []
        orientation = -1.0 if self.axisymmetric else 1.0   # e_phi = -(e_r x e_z) with x = r, y = z
        for side, edges in edges_by_side.items():
            edges = self._outer(edges, f"magnetic_field '{name}'")
            normal_x, normal_y = _SIDE_NORMALS[side]
            coefficient = orientation * (normal_y * float(H_x) - normal_x * float(H_y))
            if coefficient:
                sides.append((edges, coefficient))
            selected.append(edges)
        edges = np.unique(np.concatenate(selected)) if selected else np.zeros(0, dtype=np.int64)
        self._natural[edges] = True
        boundary = FieldBoundary(name, edges, self._boundary_load(sides), waveform, sides)
        self.boundaries.append(boundary)
        self._linear_dirty = True
        return boundary

    def _boundary_load(self, sides) -> np.ndarray:
        """Load per unit waveform of an applied field's (edges, coefficient) sides: int c phi ds (x r axisymmetric).
        On a thin-layer split map from the window element's trace of each edge (its own copy of a split end node;
        assemble_edge_load would take the first map element, a PML ring element keeps the original)."""
        load = np.zeros(self.dofs.n_dofs)
        for edges, coefficient in sides:
            if self.dofs is self._base_dofs:
                load += assemble_edge_load(self.dofs, edges, coefficient, axisymmetric=self.axisymmetric)
                continue
            pairs = self.dofs.mesh.edge_elements[edges].astype(np.int64)
            element = np.where((pairs[:, 0] >= 0) & self.window[np.maximum(pairs[:, 0], 0)], pairs[:, 0],
                               pairs[:, 1])
            local = edge_local_dofs(self.dofs, self.dofs.element_dofs, edges, self.dofs.element_position[element])
            load += scatter_local(self.dofs.n_dofs, local,
                                  coefficient * edge_trace_mass(self.dofs, edges, self.axisymmetric).sum(axis=2))
        return load

    def add_thin_layer(self, name, edges, outer_faces=(), thickness=1e-4, sigma=0.0, mu_r=1.0,
                       backing='insulation') -> ThinLayer:
        """Thin conducting / magnetic sheet (transient_surfaces: tangential reluctance (nu / d) and the sheet eddy
        current sigma d dA/dt) of `thickness` [m], sigma [S/m], mu_r on mesh edges (object outlines: interior window
        edges get doubled dofs, edges on the window boundary are dropped) and on whole outer faces (one-sided,
        `backing` behind: 'insulation' A = 0, 'symmetry' H_t = 0; the face becomes natural). Before the first step."""
        if backing not in LAYER_BACKINGS:
            raise ValueError(f"thin layer '{name}': backing must be one of {', '.join(LAYER_BACKINGS)}, got "
                             f'{backing!r}')
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0 and float(sigma) >= 0.0
                and all(math.isfinite(float(value)) for value in (thickness, sigma, mu_r))):
            raise ValueError(f"thin layer '{name}': finite thickness > 0, mu_r > 0 and sigma >= 0 needed")
        interior, _ = window_edge_sides(self.domain.mesh, edges, self.window)
        outer = self._claim_faces(name, outer_faces)
        if not (interior.size or outer.size):
            raise ValueError(f"thin layer '{name}' selects no interior or outer-face edge of the window")
        return self._add_layer(ThinLayer(name, interior, outer, float(thickness), float(sigma), float(mu_r), backing))

    def add_thin_gap(self, name, edges, thickness, mu_r=1.0) -> ThinGap:
        """Thin low-permeability gap (thickness [m], mu_r) on interior mesh edges (line objects): B_n continuous, the
        reluctance d / (mu0 mu_r) per area crossed (a constant stiffness). Before the first step."""
        interior, _ = window_edge_sides(self.domain.mesh, edges, self.window)
        if not interior.size:
            raise ValueError(f"thin gap '{name}' selects no interior edge of the window")
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"thin gap '{name}': thickness > 0 and mu_r > 0 needed")
        return self._add_layer(ThinGap(name, interior, float(thickness), float(mu_r)))

    def add_impedance_boundary(self, name, conductor_mask=None, outer_faces=(), sigma=5.8e7, mu_r=1.0, f_min=10.0,
                               f_max=1e5, n_poles=DEFAULT_POLES) -> FittedImpedanceBoundary:
        """Leontovich surface of a good conductor in the time domain: its admittance kappa sqrt(s) (kappa = sqrt(sigma
        / (mu0 mu_r))) fitted over [f_min, f_max] Hz by n_poles Foster branches (surface_impedance_fit), auxiliary
        states per boundary dof; on whole outer faces (the conductor beyond the window; the face becomes natural) and
        on the outline of the masked conductor elements (left out of the FEM: no field inside, their interior dofs
        held at 0). Before the first step."""
        excluded = None
        edges = [self._claim_faces(name, outer_faces)]
        if conductor_mask is not None:
            excluded = np.asarray(to_host(conductor_mask), dtype=bool).reshape(-1) & self.window
            if not excluded.any():
                raise ValueError(f"impedance boundary '{name}': the conductor selects no window element")
            edges.append(interface_edges(self.domain.mesh, self.window, excluded))
        edges = np.unique(np.concatenate(edges))
        if not edges.size:
            raise ValueError(f"impedance boundary '{name}' selects no edge between a conductor and the solved region")
        fit = None if self.periodic_study else fit_sqrt_admittance(float(f_min), float(f_max), int(n_poles))
        return self._add_layer(FittedImpedanceBoundary(name, edges, excluded, float(sigma), float(mu_r), fit=fit,
                                                       kappa=admittance_scale(sigma, mu_r)))

    def layer_results(self, layer) -> dict:
        """Of a thin layer, gap or impedance boundary at the latest step, x depth and the window mirror factor: loss
        [W] (the loss rate of the step; None for a gap), energy [J] (stored now), dissipated [J] (cumulative loss;
        None for a gap); an impedance boundary also fit_error (the max relative error of its admittance fit over its
        band). After a periodic steady-state solve: its period means (PeriodicSteadyState.layer_results)."""
        if self._periodic is not None and self._periodic.results is not None:
            return self._periodic.layer_results(layer)
        if self._surfaces is None or self.n_steps == 0:
            raise RuntimeError(f"{self._label()}: '{layer.name}' needs a time step first")
        loss, energy, dissipated = self._surfaces.feature_values(layer)
        scale = self.depth * self.window_mirror_factor
        gap = isinstance(layer, ThinGap)
        result = {'loss': None if gap else scale * loss, 'energy': scale * energy,
                  'dissipated': None if gap else scale * dissipated}
        if isinstance(layer, FittedImpedanceBoundary) and layer.fit is not None:
            result['fit_error'] = layer.fit.max_relative_error
        return result

    def _claim_faces(self, name, faces) -> np.ndarray:
        """Edges of whole outer faces taken by a one-sided surface term: natural there (checked again at the
        build)."""
        edges = []
        for face in faces:
            if face not in _FACES:
                raise ValueError(f"{self._label()}: '{name}' needs outer faces of {_FACES}, got {face!r}")
            if self.axisymmetric and face == 'x_lo':
                raise ValueError(f"{self._label()}: '{name}' cannot act on x_lo, the symmetry axis (A_phi = 0)")
            if face in self._layer_faces:
                raise ValueError(f"{self._label()}: outer face {face} already carries '{self._layer_faces[face]}'")
            face_edges = self._face_edges[face]
            if not face_edges.size:
                raise ValueError(f"{self._label()}: '{name}': outer face {face} has no window edge")
            self._layer_faces[face] = name
            self._natural[face_edges] = True
            edges.append(face_edges)
        return np.unique(np.concatenate(edges)).astype(np.int64) if edges else np.zeros(0, dtype=np.int64)

    def _add_layer(self, layer):
        if self.n_steps:
            raise ValueError(f"{self._label()}: '{layer.name}': thin layers, gaps and impedance boundaries are added "
                             'before the first step')
        if any(item.name == layer.name for item in self._layers):
            raise ValueError(f"{self._label()}: a thin layer, gap or impedance boundary named '{layer.name}' exists")
        if self._periodic_ties is not None:
            raise ValueError(f"{self._label()}: '{layer.name}' beside a periodic / sector condition: thin layers, "
                             'gaps and impedance boundaries are not supported there (the dof split and the periodic '
                             'ties share no numbering)')
        if self._infinite is not None:
            raise ValueError(f"{self._label()}: '{layer.name}' beside infinite elements: thin layers, gaps and "
                             'impedance boundaries are not supported there (the dof split and the layer share no '
                             'numbering)')
        self._layers.append(layer)
        self._surface_dirty = True
        self._linear_dirty = True
        return layer

    def add_external_field(self, name, B_x, B_y, waveform='sine', frequency=50.0, phase=0.0) -> ExternalField:
        """Uniform applied flux density (B_x, B_y) [T] x the waveform, held on every window-edge dof of the faces that
        are no model mirror plane (axisymmetric: not the axis; B_x = B_r must be 0); wins over the face conditions
        there (a natural face condition on a held face raises at the build); beside infinite elements or a BEM exterior
        applied at infinity instead. One per physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux = (float(B_x), float(B_y))
        if not all(math.isfinite(value) for value in flux):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y, got {flux}")
        if self.axisymmetric and flux[0] != 0.0:
            raise ValueError(f"{self._label()}: an axisymmetric external field is axial only (B_x = B_r must be 0, "
                             f"got {flux[0]})")
        self.external = ExternalField(name, flux, as_waveform(waveform, frequency, phase))
        self._linear_dirty = True
        return self.external

    def set_bem_exterior(self, faces, max_boundary_dofs=None, return_distance=None) -> None:
        """Unbounded air beyond the window faces `faces` (module header): the dense block of fem.bem_coupling on
        their nodes (refused above max_boundary_dofs of them, None: bem_coupling.MAX_BOUNDARY_DOFS, or the free host
        memory), planar closed at return_distance [m] (system_fem.closed_exterior; None:
        system_fem.DEFAULT_RETURN_DISTANCE): a net current of the model returns there, A counts from 0 there.
        Axisymmetric: x_hi and any y faces (never the axis x_lo), no return distance (a value raises), A from 0 at
        infinity. The other window faces are infinite planes by images, one per axis at most: insulation odd, symmetry
        / perfect magnetic conductor even. An external field applies at infinity. Before the first step,
        one per physics; not with displacement_current; everything else it refuses beside it: _bind_exterior (the
        build, whatever the order of the calls)."""
        from ...fem.bem_coupling import MAX_BOUNDARY_DOFS
        label = self._label()
        if self.n_steps:
            raise ValueError(f'{label}: a BEM exterior must exist before the first step')
        if self.bem_faces:
            raise ValueError(f'{label}: one BEM exterior per physics (select all of its faces in one feature)')
        if self.displacement:
            raise ValueError(f'{label}: a BEM exterior is quasi-static empty space (no displacement current, no '
                             'radiation) and needs displacement_current off')
        requested = set(faces)
        unknown = sorted(requested - set(_FACES))
        faces = [face for face in _FACES if face in requested]
        if unknown or not faces:
            raise ValueError(f"{label}: the BEM exterior needs window faces of {_FACES}, got "
                             f"{', '.join(unknown) or 'none'}")
        if self.axisymmetric:
            check_ring_exterior(faces, self.domain.mesh.window, label)
        edges = np.concatenate([self._face_edges[face] for face in faces])
        if self._conditioned[edges].any():
            raise ValueError(f"{label}: a face condition sits on the BEM exterior faces {', '.join(faces)}: open space "
                             'lies beyond them')
        limit = MAX_BOUNDARY_DOFS if max_boundary_dofs is None else int(max_boundary_dofs)
        if limit < 1:
            raise ValueError(f'{label}: max_boundary_dofs must be >= 1, got {max_boundary_dofs!r}')
        distance = exterior_return_distance(return_distance, self.axisymmetric, label)
        self.bem_faces, self._exterior_limit, self.return_distance = frozenset(faces), limit, distance
        self._natural[edges] = True   # no held node: the block couples them
        self._linear_dirty = True

    @property
    def exterior_current(self) -> float:
        """Net current [A] of the model with every image at the committed step, which returns at the return distance of
        the BEM exterior (0 beside an insulation plane, whose image returns it, and in axisymmetric geometry)."""
        block = self._exterior
        if block is None:
            return 0.0
        trace = self._layer_values(self.values)[self._exterior_positions]
        return 2 ** len(block.planes) * float(closed_net_current(block, trace))

    def warn_net_current(self, density) -> None:
        """One runtime warning when the model carries a net current through its BEM exterior: voltages, flux linkages
        and energies then depend on the return distance. density: J_z per mesh element [A/m^2]; the level it must
        exceed is relative to the largest int |J| dA of the run and to the solve's error of A on the faces."""
        block = self._exterior
        if self._net_current_warned or block is None or block.equilibrium is None:   # (anchored: none leaves)
            return
        self._current_scale = max(self._current_scale, float(np.abs(density[self.elements]) @ self._measure))
        trace = self._layer_values(self.values)[self._exterior_positions]
        solve_error = 10.0 * max(self.tolerance, RECYCLE_RTOL) * float(
            closed_net_current(replace(block, equilibrium=np.abs(block.equilibrium)), np.abs(trace)))
        net = float(closed_net_current(block, trace))
        if abs(net) <= NET_CURRENT_TOLERANCE * self._current_scale + solve_error:
            return
        self._net_current_warned = True
        self.runtime_warnings.append(
            f'{self._label()}: the drawn currents, induced ones included, add up to {net:.4g} A at t = {self.time:.4g} '
            f's and the model is open to infinity: this net current returns at return_distance = '
            f'{self.return_distance:.4g} m. Voltages, flux linkages and the energy depend on that distance through its '
            'logarithm (0.2 uH/m x ln of the ratio). Draw the return conductor for values without it, or set '
            'return_distance to where the real return runs; a passive bar with open ends is a solid_conductor of '
            'current 0')

    def _exterior_owners(self) -> np.ndarray:
        """Int64 positions (among the FEM elements) of the elements with an edge on a BEM exterior face."""
        edges = np.concatenate([self._face_edges[face] for face in sorted(self.bem_faces)])
        pairs = self.domain.mesh.edge_elements[edges].astype(np.int64)
        first = (pairs[:, 0] >= 0) & self.window[np.maximum(pairs[:, 0], 0)]
        return np.searchsorted(self.elements, np.unique(np.where(first, pairs[:, 0], pairs[:, 1])))

    def exterior_stress_faces(self) -> tuple | None:
        """(mesh edges, mu0) of the BEM exterior for the Maxwell-stress totals (body_force.magnetic_stress_gaps): a
        body on an exterior face takes the stress of the air outside, B_n and H_t continuous; None without one."""
        if not self.bem_faces:
            return None
        edges = np.concatenate([self._face_edges[face] for face in sorted(self.bem_faces)])
        return edges, np.full(edges.size, MU0)

    def refuse_exterior_bodies(self) -> None:
        """ValueError when anything but air lies on a BEM exterior face: the force DENSITY of the Maxwell force
        couplings takes an element's own stress there, not the outside one."""
        if not self.bem_faces:
            return
        if self._linear_dirty:
            self._build_linear()
        owners = self._exterior_owners()
        matter = (self._curve_index[owners] != LINEAR) | (np.abs(MU0 * self._nu[owners] - 1.0) > 1e-12).any(axis=1)
        if self._linear_remanence is not None:
            matter |= (self._linear_remanence[owners] != 0.0).any(axis=1)
        if matter.any():
            raise ValueError(f'{self._label()}: a magnetic body lies on a BEM exterior face, where the Maxwell force '
                             'coupling cannot read the stress outside it: keep one element layer of air there')

    def set_infinite_elements(self, mask, kind: str, center, pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' / 'spherical' (axisymmetric), centre (x, y) [m], pole_distance [m], 0 = the outer
        surface at infinity): the layer and the elements beyond its outer surface leave the FEM elements; the layer
        adds its constant mapped curl-curl matrix (air, sigma 0: no mass term) to every step's stiffness, the elements
        beyond it are held at 0 (the far field). Beside an external field the field is applied at infinity (the total
        A in the modelled region, the reduced A - g in the layer: _bind_held). The layer must be source-free linear
        air (checked at the build: _bind_infinite). Before the first step, one per physics; refused beside periodic /
        sector conditions and thin layers, gaps and impedance boundaries (both orders). Returns the map."""
        from ...fem.infinite_elements import infinite_element_map
        label = self._label()
        if self.n_steps:
            raise ValueError(f'{label}: infinite elements must exist before the first step')
        if self._infinite is not None:
            raise ValueError(f'{label}: one infinite-element layer per physics (select every part of it in one '
                             'feature)')
        if self._periodic_pairs:
            raise ValueError(f'{label}: infinite elements beside a periodic / sector condition are not supported')
        if self._layers:
            raise ValueError(f"{label}: infinite elements beside '{self._layers[0].name}': thin layers, gaps and "
                             'impedance boundaries are not supported there (the dof split and the layer share no '
                             'numbering)')
        mesh = self.domain.mesh
        layer = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if layer.size != mesh.n_elements:
            raise ValueError(f'{label} infinite elements: mask has {layer.size} values, expected one per element '
                             f'({mesh.n_elements})')
        self._infinite = infinite_element_map(mesh.points, mesh.triangles, self.window, layer & self.window, kind,
                                              center, pole_distance=float(pole_distance),
                                              axisymmetric=self.axisymmetric, label=f'{label} infinite elements',
                                              model_check=model_check_of(self.domain))
        self._set_active(self._solved_elements())
        self._linear_dirty = True
        return self._infinite

    def _layer_mask(self) -> np.ndarray:
        """Bool (n_elements,) window elements of the infinite-element layer and beyond its outer surface (none
        without a layer)."""
        if self._infinite is None:
            return np.zeros(self.window.size, dtype=bool)
        return (self._infinite.layer | self._infinite.outside) & self.window

    def _solved_elements(self) -> np.ndarray:
        """The FEM elements: the window minus the moving band, the impedance conductors, an infinite-element layer
        and the elements beyond it."""
        return self.window & ~self._band_elements & ~self._excluded & ~self._layer_mask()

    def add_coil(self, name, mask, turns=1, direction='+z', current=1.0, waveform='sine', frequency=50.0, phase=0.0,
                 fill_factor=1.0, drive='current', winding='uniform', strands=1, strand_diameter=0.0,
                 litz_f_min=DEFAULT_LITZ_F_MIN, litz_f_max=DEFAULT_LITZ_F_MAX,
                 proximity_poles=DEFAULT_PROXIMITY_POLES) -> TransientCoil:
        """Stranded coil side on the masked window elements: J = direction turns I / S (no eddy current there); the
        waveform as add_field_boundary's. After set_mirror_faces (the image factor is fixed here). winding 'litz'
        (fill_factor left at 1: the fill follows from turns x strands of strand_diameter [m] in the drawn area at the
        build): the proximity effect as the bundle's dispersive reluctivity (proximity_poles 0: the low-order model,
        else a passive fit over [litz_f_min, litz_f_max] Hz) and the skin effect as an RL ladder in the coil voltage
        (strand modes up to SKIN_POLE_REACH x litz_f_max), transient_homogenization."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if direction not in ('+z', '-z') or drive not in ('current', 'circuit'):
            raise ValueError(f"coil '{name}': direction must be '+z' / '-z' and drive 'current' / 'circuit'")
        if winding not in WINDINGS:
            raise ValueError(f"coil '{name}': winding must be one of {WINDINGS}, got {winding!r}")
        litz_band = (float(litz_f_min), float(litz_f_max))
        if winding == 'litz':
            if self.n_steps:
                raise ValueError(f"{self._label()}: litz coil '{name}' is added before the first step")
            if float(fill_factor) != 1.0 or int(strands) < 1 or not float(strand_diameter) > 0.0:
                raise ValueError(f"coil '{name}': a litz winding needs fill_factor 1 (its fill follows from the "
                                 f'strands), strands >= 1 and strand_diameter > 0, got {fill_factor}, {strands}, '
                                 f'{strand_diameter}')
            if not self.periodic_study:   # (the harmonic balance takes the exact laws: no band)
                check_band(*litz_band, proximity_poles, f"coil '{name}' litz band", min_poles=0)
        waveform = as_waveform(waveform, frequency, phase)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            raise ValueError(f"coil '{name}' selects no window element")
        coil = TransientCoil(name, elements, int(turns), 1.0 if direction == '+z' else -1.0, waveform, float(current),
                             float(fill_factor), drive,
                             mirror_factor=self._coil_mirror_factor(name, self._touched_faces(elements)),
                             winding_model=winding, strands=int(strands), strand_diameter=float(strand_diameter),
                             litz_band=litz_band, proximity_poles=int(proximity_poles))
        self.coils.append(coil)
        self._linear_dirty = True
        return coil

    def add_solid_conductor(self, name, mask, drive='current', current=0.0, voltage=0.0, waveform='constant',
                            frequency=50.0, phase=0.0) -> SolidConductor:
        """Solid conductor on the masked window elements with its own drive v: drive 'current' holds its net current
        (of the unfolded conductor) at the waveform x current (0: an isolated conductor, eddy currents only),
        'voltage' applies the waveform x voltage along the depth (thickness, 2 pi r axisymmetric). Every element
        needs sigma_dc > 0 (checked at the build); an odd mirror plane it reaches raises."""
        if drive not in ('current', 'voltage'):
            raise ValueError(f"solid conductor '{name}': drive must be 'current' or 'voltage', got {drive!r}")
        if any(conductor.name == name for conductor in self.conductors):
            raise ValueError(f"{self._label()}: two solid conductors named '{name}'")
        waveform = as_waveform(waveform, frequency, phase)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            raise ValueError(f"solid conductor '{name}' selects no window element")
        conductor = SolidConductor(name, elements, drive, float(current if drive == 'current' else voltage), waveform,
                                   current_factor=self._coil_mirror_factor(name, self._touched_faces(elements),
                                                                           solid=True))
        self.conductors.append(conductor)
        self._linear_dirty = True
        return conductor

    def add_moving_conductor(self, name, mask, motion='translation', velocity=(0.0, 0.0), centre=(0.0, 0.0),
                             speed=0.0, max_peclet=1.0, check_invariance=True, stabilization='none',
                             dynamics='prescribed'):
        """Prescribed rigid motion of the conductor on the masked window elements (motion2d, Eulerian: the mesh stays,
        J = sigma (E + (v x B) . e_out) there): planar 'translation' at velocity (v_x, v_y) [m/s] or 'rotation' about
        the z axis through centre (2,) [m] at speed [rpm] (counter-clockwise for speed > 0); axisymmetric only an axial
        translation (0, v_z). stabilization 'streamline': motion3d's artificial streamline reluctivity (max_peclet
        then warns instead of refusing). Refused at the build (_bind_motion): beside a moving band, a periodic / sector
        condition or the periodic_steady_state study; on a coil winding, solid conductor, superconductor, laminated
        core, Jiles-Atherton / nonlinear-magnet / remanent element or another moving region, an element without
        sigma_dc, outside the solved elements, under a thin layer / gap / impedance boundary; an element Peclet number
        above max_peclet without stabilization, a mirror-plane misfit, a region visibly not invariant under its motion
        (skipped with check_invariance False: a low-Rm snapshot of a non-invariant body). The operator turns
        nonsymmetric (LU) unless the region stands still (speed 0 / v = 0: no motion term, its loss, force and torque
        still reported)."""
        label = self._label()
        if any(item.name == name for item in (*self.coils, *self.conductors, *self.moving)):
            raise ValueError(f"{label}: duplicate coil / conductor / moving conductor name '{name}'")
        region = moving_conductor_2d(name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, motion,
                                     velocity, centre, speed, max_peclet, label, self.axisymmetric, check_invariance,
                                     stabilization, dynamics)
        if not region.mask.any():
            raise ValueError(f"{label}: moving conductor '{name}' selects no window element")
        self.moving.append(region)
        self._linear_dirty = True
        return region

    def add_lamination(self, name, mask, normal, stacking_factor, thickness,
                       n_modes=DEFAULT_LAMINATION_MODES) -> LaminatedCore:
        """Laminated core on the masked window elements (transient_homogenization header 1): sheets of the elements'
        linear isotropic mu_dc and sigma_dc > 0, sheet `thickness` [m], stacking factor, the lamination normal ('x',
        'y', 'out_of_plane': as magnetic_fields_ac's laminated_core), n_modes exact sheet modes plus one lumped tail
        branch per in-plane dispersive component and rule point. Before the first step."""
        if self.n_steps:
            raise ValueError(f"{self._label()}: laminated core '{name}' is added before the first step")
        if any(core.name == name for core in self.laminations):
            raise ValueError(f"{self._label()}: two laminated cores named '{name}'")
        lamination_components(normal)   # ValueError on an unknown normal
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
        self._linear_dirty = True
        return core

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated anhysteretic B-H curve (saturation.bh_curve rules) on the masked window elements, isotropic, mu_dc
        ignored there; a later curve wins shared elements. False when the mask covers no window element."""
        curve = bh_curve(rows)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            return False
        self._bh_curves.append((elements, curve))
        self._linear_dirty = True
        return True

    def add_superconductor(self, name, mask, critical_current, power_index=25.0, critical_field=1e-4,
                           kim_field=0.0, **law) -> SuperconductorRegion:
        """An E-J power-law superconductor over the masked elements (superconductor.py): J_c0 [A/m^2], n, E_c [V/m],
        Kim field B_0 [T] (0: J_c independent of B), law: more SuperconductorRegion fields; its elements need sigma_dc
        = 0, no coil, solid conductor, other superconductor or moving band."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: superconductors are added before the first step')
        region = SuperconductorRegion(name, np.asarray(to_host(mask), dtype=bool).reshape(-1), critical_current,
                                      power_index, critical_field, kim_field, **law)
        if region.mask.shape != self.window.shape or not (region.mask & self.window).any():
            raise ValueError(f"{self._label()}: superconductor '{name}' selects no window element")
        self.superconductors.append(region)
        self._linear_dirty = True
        return region

    def field_law_inputs_changed(self) -> None:
        """State fields of other physics a superconductor's law reads were re-set: each step reads them anew."""

    def add_probe_at(self, point, component='B_abs', name=None) -> FieldProbe:
        """Record a TRANSIENT_PROBE_COMPONENTS value at (x, y) [m] after every step (name: its harmonic-analysis
        signal, default probe_<index>)."""
        if component not in TRANSIENT_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {TRANSIENT_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        element, reference = self._locate(point)
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, reference, name or f'probe_{len(self.probes)}'))
        return probe

    def add_step_recorder(self, recorder):
        """Call recorder.record(self) after every accepted (sub-)step (fields, coils, band and energies of its end
        committed) and recorder.clear() on reset_records (machine_outputs.MachineOutputs)."""
        self.step_recorders.append(recorder)
        return recorder

    def add_bh_loop(self, point, axis='x') -> BHRecorder:
        """B-H loop (component axis 'x' / 'y') of the element at (x, y) [m] (element means), one point per step."""
        if axis not in ('x', 'y'):
            raise ValueError(f"bh_loop axis must be 'x' or 'y', got {axis!r}")
        element, _ = self._locate(point)
        recorder = BHRecorder(element, 'xy'.index(axis))
        self.bh_loops.append(recorder)
        return recorder

    def add_moving_band(self, name, centre, r_inner, r_outer, speed_rpm=0.0, initial_angle=0.0,
                        harmonics=0, **motion) -> MovingBand:
        """The rotating machine's air gap: window elements whose centroid lies between r_inner and r_outer about
        centre (an air annulus whose two circles are mesh lines: draw circle objects of those radii) leave the FEM and
        couple rotor (inside) and stator (outside) analytically; the rotor turns at speed_rpm from initial_angle
        [deg], or (motion='dynamic', inertia, damping, load, angle_tolerance, max_iterations, travel: MovingBand) by its
        equation of motion from that speed and angle (travel: end stops and a return spring). One band per physics
        (several bands: refused), before the first step; planar only, never beside a model mirror plane. After a
        rotational periodic condition the band is one sector of it (centre = the rotation centre, the annulus cut by the
        two periodic faces only; harmonics per sector; torque, inertia, damping and load of the whole machine); a
        translation condition is refused (add_linear_moving_band)."""
        self._check_new_band()
        if self.axisymmetric:
            raise ValueError(f"{self._label()}: moving band '{name}' needs planar geometry (a rotor turning about z "
                             'is no body of revolution about the axis; a mover sliding along the axis: '
                             'linear_moving_band)')
        if self.mirror_faces:
            raise ValueError(f"{self._label()}: moving band '{name}' beside the model mirror planes "
                             f"{', '.join(sorted(self.mirror_faces))} (a turning rotor has no mirror image): model the "
                             'full machine')
        band = MovingBand(name, centre, r_inner, r_outer, speed_rpm, initial_angle, harmonics, **motion)
        if self._periodic_conditions:
            self._set_band_sector(band)
        return self._install_band(band, 'between the radii')

    def add_linear_moving_band(self, name, direction, lower, height, mover_side='below', speed=0.0,
                               initial_position=0.0, harmonics=0, **motion) -> LinearMovingBand:
        """The straight air gap of a linear machine: the strip of `height` [m] from coordinate `lower` [m] across the
        motion `direction` ('x' / 'y'), air whose two edges are mesh lines over the whole window, leaves the FEM and
        couples the mover (mover_side 'below': at the lower coordinates, 'above') and the stator analytically. The mover
        slides at `speed` [m/s] from initial_position [m] off its meshed place, or (motion='dynamic', mass, damping,
        load, position_tolerance, max_iterations, travel (end stops, return spring): moving_band.LinearMovingBand) by
        its equation of motion. Needs the translation of one periodic / antiperiodic condition along
        the direction, added before (its cells: the copies that force, mass, damping, load and work count); one band per
        physics, before the first step, never beside a model mirror plane nor in the periodic steady state.
        Axisymmetric: the cylindrical gap lower < r < lower + height, direction 'y' (the axis) only, mover_side 'below'
        = inside, totals of whole rings (moving_band.CylindricalMovingBand)."""
        label = f"{self._label()}: linear moving band '{name}'"
        self._check_new_band()
        if self.axisymmetric and direction != 'y':
            raise ValueError(f'{label}: an axisymmetric mover slides along the axis only (direction y), got '
                             f'{direction!r}')
        if self.mirror_faces:
            raise ValueError(f"{label} beside the model mirror planes {', '.join(sorted(self.mirror_faces))} is not "
                             'supported: a perfect_magnetic_conductor on the outer face gives the same field (totals '
                             'of the drawn side only)')
        if self.periodic_study:
            raise ValueError(f'{label} in a periodic steady-state study is not supported: run the time-dependent study')
        if direction not in DIRECTIONS:
            raise ValueError(f'{label}: direction must be one of {DIRECTIONS}, got {direction!r}')
        axis = DIRECTIONS.index(direction)
        conditions = self._periodic_conditions
        if (len(conditions) != 1 or conditions[0].symmetry.kind != 'translation'
                or conditions[0].symmetry.shift[axis] == 0.0):
            raise ValueError(f'{label} needs exactly one periodic condition, a translation along {direction} (one '
                             'period or pole pitch of mover and stator), added before it: the strip is one period of '
                             'an endless gap')
        window = [float(value) for value in self.domain.mesh.window[:4]]
        low, high = window[1 - axis], window[3 - axis]
        lower, height = float(lower), float(height)
        if not low < lower < lower + height < high:
            raise ValueError(f'{label}: the strip {lower:g} .. {lower + height:g} m must lie inside the window '
                             f'{low:g} .. {high:g} m with the mover on one side and the stator on the other')
        band = (CylindricalMovingBand if self.axisymmetric else LinearMovingBand)(
            name, direction, lower, height, mover_side, window[axis], window[axis + 2] - window[axis],
            conditions[0].sign, conditions[0].copies, speed, initial_position, harmonics, **motion)
        return self._install_band(band, 'in the strip')

    def _check_new_band(self) -> None:
        if self.band is not None:
            raise ValueError(f"{self._label()}: one moving band per physics ('{self.band.name}' exists)")
        if self.n_steps:
            raise ValueError(f'{self._label()}: a moving band must exist before the first step')

    def _install_band(self, band, place):
        """Take the window elements of the band (centroids `place`) out of the FEM; -> band."""
        distance, _ = band.polar(self.domain.host_centroids(clamp_to_physical=False))
        inside = self.window & (distance > band.r_inner) & (distance < band.r_outer)
        if not inside.any():
            raise ValueError(f"moving band '{band.name}': no window element has its centroid {place}")
        self.band = band
        self._band_elements = inside
        self._set_active(self._solved_elements())
        self._surface_dirty = bool(self._layers)   # laid out again around the band (from the unsplit map)
        self._linear_dirty = True
        return band

    def _set_band_sector(self, band) -> None:
        """Make the band one sector of the rotational periodic condition: its centre must be the rotation centre and
        the annulus may leave the window only across the two periodic faces (ValueError otherwise, also beside a
        translation condition); the sector starts half its angle before the direction of the window centre."""
        condition = self._periodic_conditions[0]
        label = f"{self._label()}: moving band '{band.name}'"
        if condition.symmetry.kind != 'rotation' or len(self._periodic_conditions) != 1:
            raise ValueError(f'{label} beside a translational periodic condition: a turning rotor needs a rotational '
                             'sector condition (transform rotation) as the only periodic condition, or the full '
                             'machine (a linear machine: linear_moving_band)')
        x0, y0, x1, y1 = (float(value) for value in self.domain.mesh.window[:4])
        size = max(x1 - x0, y1 - y0)
        cx, cy = condition.symmetry.centre[:2]
        if math.hypot(band.centre[0] - cx, band.centre[1] - cy) > 1e-9 * size:
            raise ValueError(f'{label}: its centre ({band.centre[0]:g}, {band.centre[1]:g}) m must be the rotation '
                             f"centre ({cx:g}, {cy:g}) m of the sector condition '{condition.name}'")
        distances = {'x_lo': cx - x0, 'x_hi': x1 - cx, 'y_lo': cy - y0, 'y_hi': y1 - cy}
        reached = [face for face, distance in distances.items()
                   if face not in condition.faces and distance <= band.r_outer]
        if reached:
            raise ValueError(f"{label}: the annulus (outer radius {band.r_outer:g} m) reaches {', '.join(reached)}, "
                             'which is no periodic face: only the two radial cuts of the sector may cut the band, with '
                             'stator elements beyond its outer circle elsewhere')
        width = condition.symmetry.angle
        middle = math.atan2(0.5 * (y0 + y1) - cy, 0.5 * (x0 + x1) - cx)
        band.set_sector(condition.copies, condition.sign, middle - 0.5 * width, width)

    @property
    def core_losses(self) -> CoreLossSet:
        """The core_loss regions (core_loss.CoreLossSet; empty, no regions, without a core_loss feature): each
        region's totals [W] of its latest closed window, x depth and the window mirror factor (0 before the first)."""
        return self._core_losses

    def add_core_loss(self, name, mask, parameters) -> CoreLossRegion:
        """core_loss feature (core_loss.CoreLossParameters with a period) on the masked window elements: windows of
        the element-mean B(t) give q_core and the region totals [W] (x depth and the window mirror factor); before the
        first step, not in a moving band (checked at the build)."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: core_loss features must exist before the first step')
        if parameters.period is None:
            raise ValueError(f"{self._label()}: core_loss '{name}' needs a period > 0 s in the time domain")
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        region = self._core_losses.add(name, elements, parameters)
        self._core_time = None
        self._linear_dirty = True
        return region

    def add_harmonic_analysis(self, name, period=0.0, n_harmonics=5, n_periods=1, field='B_x', field_order=1,
                              steady_tolerance=1e-3, stop_at_steady_state=False):
        """Running harmonic analysis (transient_harmonics.HarmonicRecorder) of the element field `field`
        (HARMONIC_FIELD_CHOICES) and of every coil, conductor, band and probe series over windows of n_periods
        periods; period 0: the common period of every drive waveform (waveforms.common_period, resolved at the
        build; none raises). One per physics, before the first step."""
        if self._harmonic_request is not None:
            raise ValueError(f"{self._label()}: one harmonic_analysis per physics "
                             f"('{self._harmonic_request[0]}' exists)")
        if self.n_steps:
            raise ValueError(f'{self._label()}: a harmonic_analysis must exist before the first step')
        if field not in HARMONIC_FIELD_CHOICES:
            raise ValueError(f"harmonic_analysis '{name}': field must be one of {HARMONIC_FIELD_CHOICES}, got "
                             f'{field!r}')
        if not (math.isfinite(period) and period >= 0.0):
            raise ValueError(f"harmonic_analysis '{name}': period must be finite and >= 0 s, got {period}")
        self._harmonic_request = (name, float(period), int(n_harmonics), int(n_periods), field, int(field_order),
                                  float(steady_tolerance), bool(stop_at_steady_state))
        self._linear_dirty = True
        return self._harmonic_request

    def fem_field(self, component) -> tuple:
        """(DofMap, host values): A_z nodal (a thin-layer split: the unsplit map, the first side of the doubled nodes),
        the rest per element."""
        if component == 'A_z':
            return self._base_dofs, self.values[:self._base_dofs.n_dofs]
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in HARMONIC_FIELDS:
            if self.harmonics is None:
                return self.element_map, np.zeros(self.window.size)
            return self.element_map, self.harmonics.field_maps()[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps,
                 'previous': None if self._previous is None else self._previous.copy(),
                 'dt_previous': self._dt_previous,
                 'displacement': self.displacement,
                 'rate': None if self._rate is None else self._rate.copy(),
                 'previous_rate': None if self._previous_rate is None else self._previous_rate.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'energies': dict(self._energies), 'last_H': self._last_H.copy(), 'last_B': self._last_B.copy(),
                 'last_mean_B': self._last_mean_B.copy(), 'last_energy': self._last_energy.copy(),
                 'last_layer_energy': self._last_layer_energy,
                 'layer_lift': None if self._layer_lift is None else self._layer_lift.copy(),
                 'ja_state': None if self._ja is None else self._ja.state,
                 'magnet_caps': None if self._magnet is None else self._magnet.cap.copy(),
                 'superconductors': [(region.loss, region.energy, list(region.times), list(region.energies))
                                     for region in self.superconductors],
                 'coils': [(coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current, coil.heat)
                           for coil in self.coils],
                 'band': None if self.band is None else self.band.state(),
                 'band_energy': self._band_energy,
                 'core_time': None if self._core_time is None else self._core_time.state(),
                 'core_totals': [dict(region.totals) for region in self._core_losses.regions],
                 'loss_window': (self._loss_energy.copy(), self._loss_time),
                 'conductors': [(conductor.current, conductor.voltage, conductor.drive_value)
                                for conductor in self.conductors],
                 'element_drive': self._element_drive.copy(),
                 'piece_drive': None if self._piece_drive is None else self._piece_drive.copy(),
                 'moving': [(region.power, region.loss, region.force.copy(), region.torque, region.work)
                            for region in self.moving],
                 'harmonics': None if self.harmonics is None else self.harmonics.state(),
                 'surfaces': None if self._surfaces is None else self._surfaces.state(),
                 'dispersive': [region.state() for region in self._dispersive],
                 'skins': [None if coil.skin is None else coil.skin.state() for coil in self.coils],
                 'circuit': None if self.circuit is None else self.circuit.snapshot()}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        self.values = state['values'].copy()
        self.time, self.n_steps = state['time'], state['n_steps']
        self._previous = None if state['previous'] is None else state['previous'].copy()
        self._dt_previous = state['dt_previous']
        if state.get('displacement', False) != self.displacement:
            raise ValueError(f'{self._label()}: the saved state and this run differ in displacement_current')
        self._rate = None if state.get('rate') is None else state['rate'].copy()
        self._previous_rate = None if state.get('previous_rate') is None else state['previous_rate'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._energies = dict(state['energies'])
        loss_energy, self._loss_time = state['loss_window']
        self._loss_energy = loss_energy.copy()
        self._last_H, self._last_B = state['last_H'].copy(), state['last_B'].copy()
        self._last_mean_B, self._last_energy = state['last_mean_B'].copy(), state['last_energy'].copy()
        self._last_layer_energy = state.get('last_layer_energy', 0.0)
        layer_lift = state.get('layer_lift')   # (before the first build: kept by _keep_lift)
        if not self._linear_dirty and (layer_lift is None) != (self._lift_unit is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their external field beside '
                             'infinite elements or a BEM exterior')
        self._layer_lift = None if layer_lift is None else layer_lift.copy()
        self._trial_lift = None
        if (state['ja_state'] is None) != (self._ja is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their hysteretic elements')
        if self._ja is not None:
            self._ja.accept(state['ja_state'])
        caps = state.get('magnet_caps')
        if (caps is None) != (self._magnet is None) or (caps is not None and caps.shape != self._magnet.cap.shape):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their nonlinear magnets')
        if caps is not None:
            self._magnet.cap = caps.copy()
        for region, (loss, energy, times, energies) in zip(self.superconductors,
                                                           state.get('superconductors', [])):
            region.loss, region.energy, region.times, region.energies = loss, energy, list(times), list(energies)
        for coil, values in zip(self.coils, state['coils']):
            coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current, coil.heat = values
        for conductor, values in zip(self.conductors, state['conductors']):
            conductor.current, conductor.voltage, conductor.drive_value = values
        self._element_drive = state['element_drive'].copy()
        drive = state.get('piece_drive')
        self._piece_drive = None if drive is None else drive.copy()
        moving = state.get('moving', [])
        if len(moving) != len(self.moving):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their moving conductors')
        for region, (power, loss, force, torque, work) in zip(self.moving, moving):
            region.power, region.loss, region.force, region.torque, region.work = power, loss, force.copy(), torque, work
        if self.band is not None:
            self.band.restore(state['band'])
        self._band_energy = state['band_energy']
        if (state['core_time'] is None) != (self._core_time is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their core-loss windows')
        if self._core_time is not None:
            self._core_time.restore(state['core_time'])
        for region, totals in zip(self._core_losses.regions, state['core_totals']):
            region.totals = dict(totals)
        if (state['harmonics'] is None) != (self.harmonics is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their harmonic analysis')
        if self.harmonics is not None:
            self.harmonics.restore(state['harmonics'])
        surfaces = state.get('surfaces')
        if (surfaces is None) != (self._surfaces is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their thin layers / impedance '
                             'boundaries')
        if surfaces is not None:
            self._surfaces.restore(surfaces)
        dispersive, skins = state.get('dispersive', []), state.get('skins', [None] * len(self.coils))
        if len(dispersive) != len(self._dispersive) or [skin is None for skin in skins] != [
                coil.skin is None for coil in self.coils]:
            raise ValueError(f'{self._label()}: the saved state and this run differ in their laminated cores / litz '
                             'windings')
        for region, saved in zip(self._dispersive, dispersive):
            region.restore(saved)
        for coil, saved in zip(self.coils, skins):
            if saved is not None:
                coil.skin.restore(saved)
        circuit = state.get('circuit')
        if (circuit is None) != (self.circuit is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their external circuit')
        if circuit is not None:   # its committed state at this time (FieldCircuit enforces time continuity)
            self.circuit.restore(circuit)
        self._controller = None   # the sub-steps restart (backward Euler) from the restored state
        for name in TRANSIENT_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(coil, column, voltage_scale, series, offset)] of the circuit coils in the current step, unfolded over the
        mirror planes the coil reaches (m its mirror_factor): V = m (R I + depth d(load . A)/dt) with the scheme's
        dA/dt = (c0 A - history) / dt (history = w_n A_n + w_previous A_n-1; backward Euler c0 = 1, history = A_n),
        so voltage_scale = m depth c0 / dt on column . x (the free part) and offset = m depth (c0 load . A_held -
        load . history) / dt (the held part of A, an external field, at the step end). A litz coil's R I is its skin
        ladder's R (gain(c) I - u) (SkinLadder: series m R gain, offset - m R u)."""
        dt, c0, history, held, _ = self._step_context
        scale = c0 * self.depth / dt
        border = np.zeros(self._border_size)   # the conductor rows: no coil term
        ports = []
        for coil in self.coils:
            if coil.drive != 'circuit':
                continue
            factor = coil.mirror_factor
            offset = self.depth * (c0 * float(coil.load @ held) - float(coil.load @ history)) / dt
            series = coil.resistance
            if coil.skin is not None:
                series = coil.resistance * coil.skin.gain
                offset -= coil.resistance * coil.skin.offset
            ports.append((coil, np.concatenate((self._restrict(coil.load[self._free]), border)), factor * scale,
                          factor * series, factor * offset))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the current operator (the condensed band at its set angle, else the factor matrix)."""
        if self._condensed is not None:
            return self._condensed.solve(rhs)
        return self._factor.solve(self._matrix_free, rhs, self._operator_revision)

    # --- internals ----------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _outer(self, edges, what) -> np.ndarray:
        edges = np.unique(np.asarray(edges, dtype=np.int64))
        if edges.size == 0 or not np.isin(edges, self._outer_edges).all():
            raise ValueError(f'{self._label()}: {what} needs outer window edges')
        opened = [face for face in sorted(self.bem_faces) if np.isin(edges, self._face_edges[face]).any()]
        if opened:
            raise ValueError(f"{self._label()}: {what} on {', '.join(opened)}, a face of the BEM exterior: open space "
                             'lies beyond it, no other face condition applies there')
        self._conditioned[edges] = True
        return edges

    def _touched_faces(self, elements) -> set:
        """Model mirror and periodic faces with a window-edge mesh edge of one of the (host bool) elements."""
        owners = self.domain.mesh.edge_elements
        return element_touched_faces(elements, {face: owners[self._face_edges[face]]
                                                for face in (*self.mirror_faces, *self.periodic_faces)})

    def _locate(self, point) -> tuple:
        location = self.domain.located(np.asarray(point, dtype=np.float64).reshape(-1)[:2].reshape(1, 2)).location
        element = int(location.element[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f'{self._label()}: point {tuple(point)} lies outside the window elements')
        return element, np.array(location.reference[0], dtype=np.float64)

    def _material_arrays(self) -> dict:
        names = ['mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx']
        present = self.domain.materials.property_names()
        names += [name for name in (*JA_PARAMETERS, *REMANENCE_ARRAYS, SATURATION_ARRAY, *MAGNET_ARRAYS,
                                    *JA_INITIAL_ARRAYS) if name in present]
        if self.displacement:
            names += [name for name in PERMITTIVITY_ARRAYS if name in present]
        return {name: getattr(self.domain.materials, name) for name in names}

    def _host_material(self, name):
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[self.elements]

    def _hysteresis_model(self, parameters):
        """The Jiles-Atherton model of the hysteretic elements: per component (hysteresis.JilesAtherton) or vector
        (vector_hysteresis.VectorJilesAtherton: the same interface, slopes (n, 2, 2))."""
        label = f'{self._label()} Jiles-Atherton'
        if self.hysteresis_model == 'vector':
            from .vector_hysteresis import VectorJilesAtherton   # lazy: only the vector model needs it
            return VectorJilesAtherton(*parameters, label=label, components=2, check=model_check_of(self.domain))
        return JilesAtherton(*parameters, label=label, check=model_check_of(self.domain))

    def _set_materials(self, names) -> np.ndarray:
        """Reluctivities, remanence, curve index (LINEAR, SATURATION_CURVE, a bh_curve index, HYSTERETIC) and the
        Jiles-Atherton model (first build only: its state persists); returns sigma_dc of the FEM elements. Refuses
        J_s beside differing mu_dc axes, a curve with J_s, a curve or J_s beside ja_ms, a saturating remanence."""
        mu = np.stack([self._host_material('mu_dc_xx'), self._host_material('mu_dc_yy')], axis=1)
        sigma = self._host_material('sigma_dc_xx')
        if not (np.isfinite(mu).all() and (mu > 0.0).all()):
            raise ValueError(f'{self._label()}: mu_dc must be finite and > 0 in every window element')
        if not (np.isfinite(sigma).all() and (sigma >= 0.0).all()):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0 in every window element')
        self._nu = 1.0 / (MU0 * mu)
        count = self.elements.size
        curve_index = np.full(count, LINEAR, dtype=np.int64)
        self._polarization = None
        if SATURATION_ARRAY in names:
            polarization = self._host_material(SATURATION_ARRAY)
            saturating = polarization > 0.0
            if saturating.any():
                if (np.abs(mu[saturating, 0] - mu[saturating, 1]) > 1e-12 * mu[saturating, 0]).any():
                    raise ValueError(f'{self._label()}: saturation_polarization needs an isotropic mu_dc (the curve '
                                     'H = nu(|B|) B has no per-axis energy): mu_dc_xx = mu_dc_yy')
                curve_index[saturating] = SATURATION_CURVE
                self._polarization = polarization
        self._curves = []
        # the Curie law's table magnetisation scale per FEM element (curie.py; None without the coupling)
        self._magnetization_scale = (self._host_material(MAGNETIZATION_SCALE_ARRAY)
                                     if MAGNETIZATION_SCALE_ARRAY in names and self._bh_curves else None)
        for mask, curve in self._bh_curves:
            positions = mask[self.elements]
            refuse_curve_conflicts(self._label(), 'element',
                                   curve_and_polarization=bool((curve_index[positions] == SATURATION_CURVE).any()))
            curve_index[positions] = len(self._curves)
            self._curves.append(curve)
        if 'ja_ms' in names and self._ja is None:
            ms = self._host_material('ja_ms')
            hysteretic = np.flatnonzero(ms > 0.0)
            if hysteretic.size:
                parameters = [self._host_material(name)[hysteretic] if name in names
                              else np.full(hysteretic.size, math.nan) for name in JA_PARAMETERS]
                self._ja = self._hysteresis_model(parameters)
                self._hysteretic = hysteretic
                self._ja_initial = None
                if any(name in names for name in JA_INITIAL_ARRAYS):
                    initial = np.stack([self._host_material(name)[hysteretic] if name in names
                                        else np.zeros(hysteretic.size) for name in JA_INITIAL_ARRAYS], axis=1)
                    self._ja_initial = initial if initial.any() else None
                self._magnetize_ja()
        if self._hysteretic.size:
            if (curve_index[self._hysteretic] != LINEAR).any():
                raise ValueError(f'{self._label()}: an element has both ja_ms and a saturation '
                                 '(saturation_polarization or bh_curve): the hysteresis model saturates itself, '
                                 'remove the curve')
            curve_index[self._hysteretic] = HYSTERETIC
        self._bind_magnets(names, mu, curve_index)
        self._bind_dispersive(mu, sigma, curve_index)
        self._linear_remanence = None   # (w, 2) B_r of the linear elements (0 elsewhere), None without one there
        self._hysteretic_remanence = None   # (h, 2) B_r of the hysteretic elements (H = H_JA(B - B_r))
        if any(name in names for name in REMANENCE_ARRAYS):
            remanence = np.stack([self._host_material(name) if name in names else np.zeros(count)
                                  for name in REMANENCE_ARRAYS], axis=1)
            if not np.isfinite(remanence).all():
                raise ValueError(f'{self._label()}: remanence must be finite in every window element')
            refuse_curve_conflicts(self._label(), 'element', saturating_remanence=bool(
                ((curve_index >= SATURATION_CURVE) & (remanence != 0.0).any(axis=1)).any()))
            if (remanence[curve_index == DISPERSIVE] != 0.0).any():
                raise ValueError(f'{self._label()}: a remanence in a laminated core or litz winding (their linear '
                                 'homogenized laws have none): no permanent magnet there')
            linear = curve_index == LINEAR
            if (remanence[linear] != 0.0).any():
                self._linear_remanence = np.where(linear[:, None], remanence, 0.0)
            if self._hysteretic.size and (remanence[self._hysteretic] != 0.0).any():
                self._hysteretic_remanence = remanence[self._hysteretic]
        self._curve_index = curve_index
        self._linear_positions = np.flatnonzero(curve_index == LINEAR)
        self._curve_positions = np.flatnonzero((curve_index >= SATURATION_CURVE))
        self._curve_block = self._sub_block(self._curve_positions) if self._curve_positions.size else None
        self._nonlinear = (self._ja is not None or self._curve_positions.size > 0 or self._magnet_positions.size > 0
                           or bool(self.superconductors))
        # the constant tangent blocks of the linear elements, int Q^T diag(nu) Q dV (others 0)
        self._linear_blocks = np.zeros((count, 3, 3))
        positions = self._linear_positions
        if positions.size:
            tangent = np.zeros((positions.size, self._weights.shape[1], 2, 2))
            tangent[..., 0, 0] = self._nu[positions, None, 0]
            tangent[..., 1, 1] = self._nu[positions, None, 1]
            self._linear_blocks[positions] = curl_tangent_blocks([self._sub_block(positions)], [tangent])[0]
        return sigma

    def _magnetize_ja(self) -> None:
        """Start the Jiles-Atherton model from the initial magnetisation (ja_initial_m_*) where one is set."""
        if self._ja is not None and self._ja_initial is not None:
            magnetize_ja(self._ja, self._ja_initial)

    def _bind_magnets(self, names, mu, curve_index) -> None:
        """The nonlinear magnets (magnet_coercivity > 0; curve index MAGNET): isotropic mu_dc (the recoil
        permeability) and a remanence required, not beside a saturating curve or ja_ms; the MagnetLaw keeps its caps
        while the element set stays (a parameter change: new law parameters, same caps); a changed set after the first
        step raises."""
        positions = np.zeros(0, dtype=np.int64)
        if MAGNET_COERCIVITY in names:
            coercivity = self._host_material(MAGNET_COERCIVITY)
            if not np.isfinite(coercivity).all():
                raise ValueError(f'{self._label()}: magnet_coercivity must be finite in every window element')
            positions = np.flatnonzero(coercivity > 0.0)
        if positions.size != self._magnet_positions.size or (positions != self._magnet_positions).any():
            if self.n_steps and (self._magnet is not None or positions.size):
                raise ValueError(f'{self._label()}: the nonlinear magnet elements (magnet_coercivity > 0) cannot '
                                 'change during a run (their demagnetisation state would lose its meaning)')
            self._magnet = None
        self._magnet_positions = positions
        if not positions.size:
            self._magnet = self._magnet_block = None
            return
        if (curve_index[positions] != LINEAR).any():
            raise ValueError(f'{self._label()}: magnet_coercivity beside saturation_polarization, a bh_curve or ja_ms '
                             'in one element: give the magnet one law (magnet_saturation saturates it)')
        if (np.abs(mu[positions, 0] - mu[positions, 1]) > 1e-12 * mu[positions, 0]).any():
            raise ValueError(f'{self._label()}: a nonlinear magnet needs an isotropic mu_dc (its recoil permeability)')
        if not any(name in names for name in REMANENCE_ARRAYS):
            raise ValueError(f'{self._label()}: magnet_coercivity needs a remanence (it sets the easy axis)')
        remanence = np.stack([self._host_material(name)[positions] if name in names else np.zeros(positions.size)
                              for name in REMANENCE_ARRAYS], axis=1)
        optional = [self._host_material(name)[positions] if name in names else np.zeros(positions.size)
                    for name in (MAGNET_KNEE_WIDTH, MAGNET_SATURATION)]
        points = self._weights.shape[1]   # one law row (cap) per rule point: the commit leaves H at the accepted B
        self._magnet = magnet_law_from_arrays(*(np.repeat(value, points, axis=0) for value in (
            remanence, mu[positions, 0], coercivity[positions], *optional)), previous=self._magnet,
            label=f'{self._label()} magnet')
        self._magnet_rows = np.arange(positions.size * points).reshape(positions.size, points)
        curve_index[positions] = MAGNET
        self._magnet_block = self._sub_block(positions)

    def _commit_magnets(self, evaluation) -> None:
        """Lower the magnet caps to the accepted step's lowest H along the easy axis; the stored energy w(B) of the
        accepted B changes with them (no work): magnetic_energy takes the jump, hysteresis_energy its negative (the
        irreversible loss), so the balance stays exact. One cap per rule point: H at the accepted B stays."""
        law = self._magnet
        if law is None:
            return
        rows = self._magnet_rows
        caps = law.caps_after(rows, evaluation.magnet_along)
        if not (caps < law.cap).any():
            return
        positions = self._magnet_positions
        before = float(self._last_energy[positions].sum())
        law.commit(caps)
        density = law.evaluate(rows, evaluation.flux[positions], tangent=False)[2]
        after = np.einsum('wq,wq->w', self._weights[positions], density)
        self._last_energy = self._last_energy.copy()
        self._last_energy[positions] = after
        jump = self.depth * (float(after.sum()) - before)
        self._energies['magnetic_energy'] += jump
        self._energies['hysteresis_energy'] -= jump

    def _bind_dispersive(self, mu, sigma, curve_index) -> None:
        """The laminated cores and litz windings (transient_homogenization; curve index DISPERSIVE): their series from
        the elements' linear isotropic mu_dc and sigma_dc (laminations: sigma_dc > 0, mu_normal static on the normal
        component; litz: taken as mu_dc 1 (materials.check_vacuum_winding), uniform sigma_dc > 0, the
        fill from turns x strands in the drawn area), the DispersiveRegions (a rebuild keeps their branch states:
        DispersiveRegion.adopt) and the litz skin ladders.
        Refuses (ValueError) elements with another law (saturation, bh_curve, ja_ms, magnet_coercivity), laminations
        in the moving band, an impedance conductor, a coil, a solid conductor, a superconductor or another
        lamination, litz windings beside a lamination."""
        previous = {(region.label, region.name): region for region in self._dispersive}
        self._dispersive = []
        self._laminated = np.zeros(self.window.size, dtype=bool)
        litz = [coil for coil in self.coils if coil.winding_model == 'litz']
        if not (self.laminations or litz):
            return
        label = self._label()
        claims = [('the air gap of the moving band', self._band_elements),
                  ('an impedance-boundary conductor', self._excluded)]
        claims += [(f"coil '{coil.name}'", coil.winding) for coil in self.coils]
        claims += [(f"solid conductor '{conductor.name}'", conductor.mask) for conductor in self.conductors]
        claims += [(f"superconductor '{region.name}'", region.mask) for region in self.superconductors]

        def positions_of(mask, what):
            positions = np.searchsorted(self.elements, np.flatnonzero(mask))
            if (positions >= self.elements.size).any() or (self.elements[np.minimum(
                    positions, self.elements.size - 1)] != np.flatnonzero(mask)).any():
                raise ValueError(f'{label}: {what} has elements outside the solved FEM elements')
            if (curve_index[positions] != LINEAR).any():
                raise ValueError(f'{label}: {what} needs a linear material (its homogenized law is B-linear): no '
                                 'saturation_polarization, bh_curve, ja_ms or magnet_coercivity in its elements')
            if (np.abs(mu[positions, 0] - mu[positions, 1]) > 1e-12 * mu[positions, 0]).any():
                raise ValueError(f'{label}: {what} needs an isotropic mu_dc (mu_dc_xx = mu_dc_yy): the stack or '
                                 'bundle anisotropy comes from the feature')
            curve_index[positions] = DISPERSIVE
            return positions

        for core in self.laminations:
            what = f"laminated_core '{core.name}'"
            for other, mask in claims:
                if (core.mask & mask).any():
                    raise ValueError(f'{label}: {what} overlaps {other}')
            if (core.mask & self._laminated).any():
                raise ValueError(f'{label}: {what} overlaps another laminated core')
            positions = positions_of(core.mask, what)
            sheet = mu[positions, 0]
            series = lamination_series(sheet, sigma[positions], core.thickness, core.stacking, core.n_modes)
            dispersive, normal = lamination_components(core.normal)
            static = np.zeros((positions.size, 2))
            if normal:
                static[:, list(normal)] = (core.stacking / sheet + 1.0 - core.stacking)[:, None] / MU0   # 1 / mu_n
            core.region = self._dispersive_region(core.name, 'laminated_core', positions, series, dispersive, static,
                                                  previous)
            core.region.exact = ('lamination', sheet, sigma[positions], core.thickness, core.stacking)
            self._laminated |= core.mask
        for coil in litz:
            what = f"litz coil '{coil.name}'"
            if (coil.winding & self._laminated).any():
                raise ValueError(f'{label}: {what} overlaps a laminated core')
            positions = positions_of(coil.winding, what)
            check_vacuum_winding(mu[positions], f'{label}: {what}', model_check_of(self.domain))
            conductivity = litz_conductivity(sigma[positions], f'{label}: {what}', model_check_of(self.domain))
            fill, radius = litz_winding(coil.name, 'stranded', 'litz', coil.turns, coil.strands, coil.strand_diameter,
                                        coil.fill_factor, float(self._section[positions].sum()),
                                        model_check_of(self.domain))
            coil.litz_fill, coil.strand_radius, coil.strand_conductivity = fill, radius, conductivity
            if self.periodic_study:   # the exact per-harmonic laws only: the series' dc value 1, no branch, no ladder
                series = FosterSeries(1.0, 0.0, np.zeros(0), np.zeros(0))
            else:
                series, coil.proximity_error = proximity_series(conductivity, radius, fill, *coil.litz_band,
                                                                coil.proximity_poles)
            coil.proximity = self._dispersive_region(coil.name, 'litz coil', positions, series, (0, 1),
                                                     np.zeros((positions.size, 2)), previous)
            coil.proximity.exact = ('litz', conductivity, radius, fill)
            if self.periodic_study:
                coil.skin = None
                continue
            # a rebuild during a run keeps the ladder's states
            coil.skin = adopted_skin_ladder(coil.skin, conductivity, radius, fill, coil.litz_band[1],
                                            f"{label} litz coil '{coil.name}' skin ladder", bool(self.n_steps),
                                            model_check_of(self.domain))

    def _dispersive_region(self, name, kind, positions, series, components, static, previous) -> DispersiveRegion:
        """A DispersiveRegion over the FEM elements at `positions` with its curl Gram blocks int Q_c^T Q_c dV; the
        previous build's region of the same name takes over its states (a region new during a run raises)."""
        weights, operator = self._weights[positions], self._operator[positions]
        gram = np.einsum('wq,wqci,wqcj->wcij', weights, operator, operator)
        region = DispersiveRegion(name, positions, series, components, static, weights, gram,
                                  f'{self._label()} {kind}')
        old = previous.get((region.label, name))
        if old is not None:
            region.adopt(old)
        elif self.n_steps:
            raise ValueError(f"{self._label()}: {kind} '{name}' appeared during a run")
        self._dispersive.append(region)
        return region

    def _begin_dispersive(self, scale, dt, weight, weight_previous, history) -> None:
        """The step context of the laminated cores and litz windings: per region the scheme history of B at its
        points (Q h_A) and of its branch states, the step reluctivity and field offset (DispersiveRegion.begin_step),
        their load int Q^T offset dV (_dispersive_load: a linear model's right-hand side; a nonlinear model's
        residual holds it through the force); each litz coil's skin ladder."""
        self._dispersive_load = None
        if not self._dispersive:
            return
        load = np.zeros(self.dofs.n_dofs)
        for region in self._dispersive:
            positions = region.positions
            operator, local = self._operator[positions], self._local_dofs[positions]
            region.begin_step(scale, dt, weight, weight_previous,
                              np.einsum('wqcn,wn->wqc', operator, history[local]))
            load += scatter_local(self.dofs.n_dofs, local, np.einsum('wqcn,wqc->wn', operator, region.field_offset
                                                                     * region.weights[..., None]))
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

    def _bind_pieces(self) -> None:
        """Planar: the electrically connected pieces that hold a superconductor (plain sigma_dc metal touching it
        belongs to it) or, in an external field, any conductor (thin layers and impedance walls included) get E = -dA/dt
        + v with an unknown v each, one bordered row holding their net current at 0 (passive_pieces header);
        the pieces of a `joined` feature share one. Without it E follows the level of A, which the reference point of
        an external field or a far wall sets. Left as they are: pieces reaching a held node (an A = 0 wall or odd plane:
        the image carries the return current) or an antiperiodic cut, moving superconductors, and, where nothing else
        fixes the level of A, the largest: the outer faces set the total current there (Ampere), so its row would repeat
        them; plain metal beside a BEM exterior (a net current returns at its return distance), with the displacement
        current (v has no rate state) and, in the periodic study, with sheets or walls.
        Warns where a changing external field drives a net current through a conductor left so."""
        self._pieces, self._piece_count, self._passive = None, 0, []
        self._piece_motion = self._piece_tangent = None
        applied = self.external is not None and self._applied_centre is not None
        surfaces = self._surfaces if applied else None
        if self.axisymmetric or (self._sc is None and not applied):
            return
        count = self.elements.size
        superconducting = np.zeros(count, dtype=bool)
        if self._sc is not None:
            superconducting[self._sc.positions] = True
        carrying = superconducting | (self._sigma_eddy > 0.0)
        bordered = np.zeros(count, dtype=bool)
        for conductor in self.conductors:   # a conductor of its own, insulated from what it touches
            own = conductor.mask[self.elements]
            carrying[own] = False
            if conductor.drive == 'current':
                bordered |= own
        listed = np.flatnonzero(carrying)
        sheets = [] if surfaces is None else [index for index, term in enumerate(surfaces.terms)
                                              if term.damping is not None or term.trace is not None]
        if not listed.size and not sheets:
            return
        nodes = np.arange(self.dofs.n_dofs)
        stopped = self._held.copy()   # dofs at which a piece ends at its image
        if applied:
            profile = np.abs(self.external.profile)   # an edge at A0 = 0 is an odd plane too
            stopped[self.external.dofs] = profile <= 1e-9 * profile.max(initial=0.0)
        ties = self._periodic_ties
        if ties is not None:
            nodes[ties.tied] = ties.root_of
            stopped[ties.tied[ties.sign_of < 0.0]] = True
        # one row of dofs per conducting element, then per edge of the sheets and walls (padded to one width)
        rows = [self._local_dofs[listed]] + [surfaces.terms[index].local for index in sheets]
        width = max(row.shape[1] for row in rows)
        dofs = np.concatenate([np.pad(row, ((0, 0), (0, width - row.shape[1])), mode='edge') for row in rows])
        on_sheet = np.arange(dofs.shape[0]) >= listed.size
        labels, n_labels = row_labels(nodes[dofs])
        for region in self.superconductors:
            if region.joined:
                found = np.unique(labels[np.searchsorted(listed, region.positions)])
                labels[np.isin(labels, found)] = found[0]

        def holding(marked):
            return np.bincount(labels, marked, minlength=n_labels) > 0
        imaged = holding(stopped[dofs].any(axis=1))
        moving = np.zeros(self.window.size, dtype=bool)
        for region in self.moving:
            moving |= region.mask
        padding = np.zeros(int(on_sheet.sum()), dtype=bool)   # the sheets' rows hold no element
        super_piece = holding(np.concatenate((superconducting[listed], padding)))
        plain = np.zeros(n_labels, dtype=bool)
        if applied and self._exterior is None and self._permittivity_mass is None:
            plain = ~holding(on_sheet) if self.periodic_study else np.ones(n_labels, dtype=bool)
        isolated = ~imaged & ~holding(self._held[dofs].any(axis=1)) & np.where(
            super_piece, ~holding(np.concatenate((moving[self.elements[listed]], padding))), plain)
        points = self.dofs.dof_points()[dofs]
        centres, section = points[:, :3].mean(axis=1), np.zeros(dofs.shape[0])
        section[:listed.size] = self._section[listed]
        if sheets:   # only weights of one piece's mean A0: length x thickness (walls: length^2)
            length = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)[on_sheet]
            centres[on_sheet] = points[on_sheet, :2].mean(axis=1)
            section[on_sheet] = length * np.concatenate([
                length[:0]] + [np.full(surfaces.terms[index].local.shape[0], getattr(
                    surfaces.terms[index].feature, 'thickness', math.nan)) for index in sheets])
            section[on_sheet] = np.where(np.isnan(section[on_sheet]), length * length, section[on_sheet])
        area = np.bincount(labels, section, minlength=n_labels)
        member = np.zeros(count, dtype=bool)
        member[listed] = isolated[labels[:listed.size]]
        level = (self._holds_level(self._held) or self._exterior is not None
                 or (self._surfaces is not None and self._surfaces.anchors)
                 or (ties is not None and ties.antiperiodic)
                 or (carrying & ~member).any() or ((self._sigma_eddy > 0.0) & ~bordered & ~member).any())
        if not level and isolated.any():
            isolated[np.argmax(np.where(isolated, area, -1.0))] = False
        if isolated.any():
            self._isolate(listed, sheets, np.where(isolated, np.cumsum(isolated) - 1, -1)[labels], int(isolated.sum()))
        if applied:
            self._warn_net_current(labels, centres, section, area, super_piece,
                                   holding(on_sheet), ~isolated & ~imaged & (area > 0.0))

    def _bind_loose(self) -> None:
        """LoosePieces of the plain metal, conducting sheets and impedance walls beside coils (passive_pieces header):
        planar with an A = 0 edge, without an external field or a BEM exterior (their own rules), without the pieces of
        _bind_pieces. A rebind in mid-run with the same metal keeps what the steps added."""
        metal = self._sigma_eddy > 0.0
        for conductor in self.conductors:
            metal &= ~conductor.mask[self.elements]
        if self._pieces is not None:
            metal &= self._pieces < 0
        terms = [] if self._surfaces is None else [
            index for index, term in enumerate(self._surfaces.terms) if term.damping is not None
            or term.trace is not None]
        if (self.axisymmetric or self.external is not None or self._exterior is not None or not self._held.any()
                or not (metal.any() or terms)):
            self._loose = self._loose_key = None
            return
        kept = self._loose_key
        if kept is not None and kept[0] is self.dofs and np.array_equal(kept[1], metal):
            return
        listed = np.flatnonzero(metal)
        rows = [self._surfaces.terms[index].local for index in terms]
        width = max([1, *(row.shape[1] for row in rows)])
        edge_dofs = np.concatenate([np.zeros((0, width), dtype=np.int64)] + [
            np.pad(row, ((0, 0), (0, width - row.shape[1])), mode='edge') for row in rows])
        stopped = self._held.copy()
        stopped[self.dofs.edge_dofs(self._outer_edges).ravel()] = True
        element_dofs = self._local_dofs[listed][:, :3]
        numbers, count = isolated_numbers(element_dofs, edge_dofs, np.concatenate(
            [stopped[element_dofs].any(axis=1), stopped[edge_dofs].any(axis=1)]))
        points = self.dofs.dof_points()[:, :2]
        self._loose_key = self.dofs, metal
        self._loose = None if not count else LoosePieces(
            numbers, count, np.concatenate([points[element_dofs].mean(axis=1), points[edge_dofs[:, :2]].mean(axis=1)]),
            np.arange(numbers.size) >= listed.size)
        self._loose_elements, self._loose_terms = listed, terms

    def _add_loose(self, density, sheet_currents, coil_currents) -> None:
        """One state into the loose pieces' net currents: J_z per mesh element, the current per edge of every surface
        term, current x turns of the coils and solid conductors."""
        if self._loose is not None:
            rows = self._loose_elements
            self._loose.add(np.concatenate([density[self.elements[rows]] * self._measure[rows],
                                            *(sheet_currents[index] for index in self._loose_terms)]), coil_currents)

    def finished_run_warnings(self) -> list:
        """The loose metal beside coils that carried a net current in the run: the largest of its steps, or of the
        harmonics of a periodic steady state (passive_pieces header)."""
        if self._loose is None:
            return []
        if self._periodic is not None:
            self._loose.clear()
            self._periodic.add_loose_currents()
        text = self._loose.warning(self._label(), TRANSIENT_CURE)
        return [] if text is None else [text]

    def _isolate(self, listed, sheets, numbers, count) -> None:
        """The bordered rows of `count` pieces (number per listed FEM element, then per edge of the surface terms
        `sheets`; -1 none): the metal part's int sigma phi dA (CSR (n_dofs, count)) and int sigma dA; the power-law part
        changes with the state (_piece_tangent), the sheets' and walls' with c0 / dt (TransientSurfaces.isolate)."""
        from scipy.sparse import csr_matrix
        self._pieces = np.full(self.elements.size, -1)
        self._pieces[listed] = numbers[:listed.size]
        if self.periodic_study:   # plain metal alone: one SolidConductor of current 0 per piece
            for piece in range(count):
                mask = np.zeros(self.window.size, dtype=bool)
                positions = np.flatnonzero(self._pieces == piece)
                mask[self.elements[positions]] = True
                sigma = self._sigma_eddy[positions]
                self._passive.append(SolidConductor(
                    f'(passive piece {piece + 1})', mask, 'current', 0.0, None,
                    coupling=scatter_local(self.dofs.n_dofs, self._local_dofs[positions],
                                           sigma[:, None] * self._conductor_basis[positions]),
                    conductance=float(np.sum(sigma * self._conductor_weights[positions].sum(axis=1)))))
            self._bordered = self._bordered + self._passive
            return
        self._piece_count = count
        rows = np.flatnonzero((self._pieces >= 0) & (self._sigma_eddy > 0.0))
        sigma = self._sigma_eddy[rows]
        self._piece_coupling = csr_matrix(
            ((sigma[:, None] * self._conductor_basis[rows]).ravel(),
             (self._local_dofs[rows].ravel(), np.repeat(self._pieces[rows], 3))), shape=(self.dofs.n_dofs, count))
        self._piece_conductance = np.bincount(self._pieces[rows], sigma * self._conductor_weights[rows].sum(axis=1),
                                              minlength=count)
        if self._sc is not None:
            self._sc.isolate(self._pieces[self._sc.positions], count)
        if self._surfaces is not None:
            by_term, first = [None] * len(self._surfaces.terms), listed.size
            for index in sheets:
                last = first + self._surfaces.terms[index].local.shape[0]
                by_term[index], first = numbers[first:last], last
            self._surfaces.isolate(by_term, count)
        if self._motion_parts:   # the v x B current of the moving pieces
            entries = [(part.blocks.sum(axis=1), part.block.element_dofs, self._pieces[where])
                       for part, where in zip(self._motion_parts, self._motion_rows)]
            values, columns, pieces = (np.concatenate([entry[k][entry[2] >= 0] for entry in entries]) for k in range(3))
            self._piece_motion = csr_matrix((values.ravel(), (np.repeat(pieces, 3), columns.ravel())),
                                            shape=(count, self.dofs.n_dofs))

    def _piece_operator(self, scale) -> tuple:
        """(coupling (n_dofs, pieces), conductance (pieces,)) of the pieces' linear parts at c0 / dt = scale: their
        metal, sheets and walls."""
        if self._surfaces is None or not self._surfaces.n_pieces:
            return self._piece_coupling, self._piece_conductance
        coupling, conductance = self._surfaces.piece_columns(scale)
        return self._piece_coupling + coupling, self._piece_conductance + conductance

    def _piece_source(self, values, scale) -> np.ndarray:
        """(pieces,) the part of their net current's rows that nodal A carries: scale coupling . A + 1 . (C + K) A."""
        source = scale * (self._piece_operator(scale)[0].T @ values)
        return source if self._piece_motion is None else source + self._piece_motion @ values

    def _warn_net_current(self, labels, centres, section, area, super_piece, sheet_piece, suspect) -> None:
        """Conductors without a net-current row (suspect pieces) over which the applied A0 does not average to 0: the
        part of E = -dA/dt the reference point sets drives a net current through them: a warning, refused for sheets and
        walls. centres, section: of every
        conducting element and sheet edge, labels their piece."""
        size = np.where(area > 0.0, area, 1.0)
        middle = np.stack([np.bincount(labels, section * centres[:, axis], minlength=area.size) / size
                           for axis in range(2)], axis=1)
        (B_x, B_y), (x, y) = self.external.flux, self._applied_centre
        potential = B_x * (centres[:, 1] - y) - B_y * (centres[:, 0] - x)
        mean = np.bincount(labels, section * potential, minlength=area.size) / size
        spread = np.zeros(area.size)
        np.maximum.at(spread, labels, np.abs(potential - mean[labels]))
        suspect = suspect & (np.abs(mean) > 0.02 * spread)
        check = model_check_of(self.domain)
        for kind, what, remedy in (
                (super_piece, 'superconductor', 'keep it inside the window (off the faces the field is held on) and at '
                 'rest: its net current is held at 0 there'),
                (~super_piece & sheet_piece, 'thin layer or impedance boundary', 'its net current is held at 0 only in '
                 'the time_dependent study without bem_exterior and displacement_current and off the faces the field '
                 'is held on, and in magnetic_fields_ac'),
                (~super_piece & ~sheet_piece, 'conductor of plain sigma_dc material', 'keep it off the faces the field '
                 'is held on (its net current is held at 0 there, without bem_exterior and displacement_current), or '
                 'add a solid_conductor feature of current 0 over it (one feature each)')):
            found = np.flatnonzero(suspect & kind)
            if found.size:
                largest = found[np.argmax(area[found])]
                more = f' (the largest of {found.size})' if found.size > 1 else ''
                # no result to keep: no feature sets a sheet's net current (beside a BEM exterior it returns at R)
                report = check.refuse if 'layer' in what and self._exterior is None else check.warn
                report(f'{self._label()}: the {what} around ({middle[largest, 0]:.4g}, {middle[largest, 1]:.4g}) m'
                       f"{more} is not centred on the reference point ({x:.4g}, {y:.4g}) m of external_field "
                       f"'{self.external.name}'",
                       'the changing field drives a net current through it, as through a circuit closed far away, '
                       f'which can raise its loss many times; {remedy}', key=(self._label(), 'net current', what))

    def _bind_superconductors(self, winding) -> None:
        """The superconducting FEM elements and their degree-4 rule (weights x r axisymmetric, per depth); each
        feature off the windings, the solid conductors, the band and the other superconductors, with sigma_dc = 0
        (J(E) replaces sigma E there; overridden, sigma E adds to it)."""
        self._sc = None
        if not self.superconductors:
            return
        claimed = winding.copy()
        for conductor in self.conductors:
            claimed |= conductor.mask
        taken = np.zeros(self.window.size, dtype=bool)
        for region in self.superconductors:
            label = f"superconductor '{region.name}'"
            mask = region.mask & self.window
            if (mask & self._band_elements).any():
                raise ValueError(f'{self._label()}: {label} lies in the air gap of the moving band')
            if (mask & claimed).any():
                raise ValueError(f'{self._label()}: {label} overlaps a coil or a solid conductor')
            if (mask & taken).any():
                raise ValueError(f'{self._label()}: {label} overlaps another superconductor')
            taken |= mask
            region.bind(np.searchsorted(self.elements, np.flatnonzero(mask)), self.elements)
            if (self._sigma_eddy[region.positions] > 0.0).any():
                model_check_of(self.domain).refuse(
                    f'{self._label()}: {label} has elements with sigma_dc > 0: the power law J(E) replaces sigma E '
                    'there (set sigma_dc 0 in its material)',
                    'sigma_dc conducts in parallel with the power law, J = J(E) + sigma E, as a stabiliser mixed '
                    f'evenly into the superconductor; {region.name}_loss and its energy count the power-law part only, '
                    'the eddy loss both')
        positions = np.flatnonzero(taken[self.elements])
        rule = triangle_rule(SUPERCONDUCTOR_RULE_DEGREE)
        geometry = element_geometry(self.dofs.mesh, self.elements[positions], rule.points, self.dofs.geometry_order)
        basis_values, _ = lagrange_basis(1, rule.points)
        weights = rule.weights[None, :] * geometry.determinant
        if self.axisymmetric:
            weights = weights * geometry.points[..., 0]
        self._sc = SuperconductorTerms(self.superconductors, positions, self._local_dofs[positions], weights,
                                       basis_values)

    def _bind_motion(self, winding) -> None:
        """The moving conductors' refusals (add_moving_conductor; motion2d.bind_region) and terms (motion2d.MotionPart
        on the motion rule, _motion_block): C and the streamline blocks join the element blocks (_tangent_matrix) and
        the residual (_motion_force); the factor turns LU with them (C is nonsymmetric). A still region (speed 0)
        adds no term: its parts (_still_parts) only feed record_outputs."""
        self._motion_parts, self._motion_rows, self._motion_warnings = [], [], []
        self._still_parts = []
        symmetric = all(region.still for region in self.moving)   # a still region adds no (nonsymmetric) C
        if self._factor.symmetric != symmetric:
            self._factor.drop()
            self._factor.symmetric = symmetric
        if not self.moving:
            return
        label = self._label()
        names = ', '.join(region.name for region in self.moving)
        if self.band is not None:
            raise ValueError(f"{label}: moving conductor(s) {names} beside moving band '{self.band.name}': not built "
                             '(model a rotor in the band, or the moving conductor without a band)')
        if self._periodic_pairs or self._periodic_ties is not None:
            raise ValueError(f'{label}: moving conductor(s) {names} beside a periodic / sector condition: not built '
                             '(the image across the cut would have to move alike)')
        if self.periodic_study:
            raise ValueError(f'{label}: moving conductor(s) {names} in the periodic_steady_state study: not built')
        mesh = self.domain.mesh
        count = self.window.size
        solved = np.zeros(count, dtype=bool)
        solved[self.elements] = True
        sigma = np.zeros(count)
        sigma[self.elements] = self._sigma_eddy
        mu = 1.0 / (MU0 * self._nu)                              # (w, 2) mu_dc
        initial = mu.max(axis=1)
        for index, curve in enumerate(self._curves):
            initial[self._curve_index == index] = 1.0 / (MU0 * curve.initial_reluctivity)
        permeability = np.ones(count)
        permeability[self.elements] = initial
        tensor = np.full((count, 2), math.nan)                   # the linear / J_s elements' axes (rotation isotropy)
        isotropic_law = (self._curve_index == LINEAR) | (self._curve_index == SATURATION_CURVE)
        tensor[self.elements[isotropic_law]] = mu[isotropic_law]

        def element_mask(selected):
            mask = np.zeros(count, dtype=bool)
            mask[self.elements[selected]] = True
            return mask

        stateful = element_mask((self._curve_index == HYSTERETIC) | (self._curve_index == MAGNET))
        remanent = (np.zeros(count, dtype=bool) if self._linear_remanence is None
                    else element_mask(self._linear_remanence.any(axis=1)))
        sheets = [np.concatenate([item.edges, getattr(item, 'outer_edges', np.zeros(0, dtype=np.int64))])
                  for item in self._layers]
        beside_layers = np.zeros(count, dtype=bool)
        if sheets:
            owners = mesh.edge_elements[np.concatenate(sheets).astype(np.int64)].astype(np.int64)
            beside_layers[owners[owners >= 0]] = True
        claims = [('a coil winding', winding), ('a laminated core', self._laminated),
                  ('a Jiles-Atherton or nonlinear-magnet element (its state would have to move with it)', stateful),
                  ('a thin layer, thin gap or impedance boundary (keep them off moving conductors)', beside_layers)]
        claims += [(f"solid conductor '{conductor.name}' (drive it as a moving region instead: not built)",
                    conductor.mask) for conductor in self.conductors]
        claims += [(f"superconductor '{region.name}'", region.mask) for region in self.superconductors]
        taken = np.zeros(count, dtype=bool)
        for region in self.moving:
            if (region.mask & remanent).any():
                model_check_of(self.domain).refuse(
                    f"{label}: moving conductor '{region.name}' overlaps a remanent element (its B_r would have to "
                    'move with it)', FIXED_REMANENCE)
            bind_region(region, self.domain, solved, sigma, permeability, tensor,
                        claims + [('another moving conductor', taken)], self.mirror_faces, label,
                        self._motion_warnings)
            crossed = sorted(region.touched & self.bem_faces)
            if crossed and not region.still:
                raise ValueError(f"{label}: moving conductor '{region.name}' reaches the BEM exterior face(s) "
                                 f"{', '.join(crossed)}: it would have to run on through the empty space outside. End "
                                 'the window faces it crosses in magnetic insulation / symmetry planes (left out of '
                                 'the exterior), or keep the conductor inside')
            taken |= region.mask
        positions = np.flatnonzero(taken[self.elements])
        block = self._motion_block(positions)
        self._motion_parts = motion_terms(self.moving, [block], mesh, sigma, permeability, self.axisymmetric)
        self._motion_rows = [positions[part.rows] for part in self._motion_parts]
        self._still_parts = still_parts(self.moving, [block], sigma)   # outputs only (a locked rotor's eddy currents)

    def _lab_field(self, part, rate) -> np.ndarray:
        """(m, q) v - dA/dt at a MotionPart's rule points, v that of its isolated piece (planar; else 0)."""
        drive = self._element_drive[np.searchsorted(self.elements, part.block.elements)]
        return drive[:, None] - rate[part.block.element_dofs] @ part.block.basis.T

    def _motion_block(self, positions) -> CurlBlock:
        """CurlBlock of the FEM elements at `positions` on the motion rule: planar the degree-2 Dunavant rule (the
        rotation's linear v times the constant P1 B: C, J and the loss integrate exactly; the solver's one-point rule
        would not), axisymmetric the solver's own degree-AXISYMMETRIC_DEGREE rule (_sub_block)."""
        if self.axisymmetric:
            return self._sub_block(positions)
        rule = triangle_rule(2)
        elements = self.elements[positions]
        geometry = element_geometry(self.dofs.mesh, elements, rule.points, self.dofs.geometry_order)
        values, reference_gradients = lagrange_basis(1, rule.points)
        gradients = physical_gradients(reference_gradients, geometry.inverse)
        operator = curl_operator(values, gradients, geometry.points, False)
        return CurlBlock(elements, self._local_dofs[positions], rule.weights[None, :] * geometry.determinant,
                         geometry.points, values, operator)

    def _motion_force(self, values) -> tuple:
        """((n_dofs,) C A, (n_dofs,) K_upwind A) of the moving conductors (zeros without)."""
        return part_forces(self._motion_parts, values, self.dofs.n_dofs)

    def _build_linear(self):
        """Materials, conductivities, the infinite-element layer, held dofs (insulation, axis, external field), the
        mirror-plane checks, coil loads and resistances, the harmonic analysis; the operator follows at the next step.
        First the thin-layer layout (_bind_surfaces: the dof split and the impedance conductors change the FEM
        elements)."""
        self._bind_surfaces()
        names = self.domain.materials.property_names()
        sigma = self._set_materials(names)
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            if (winding & coil.winding).any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' overlaps another coil")
            winding |= coil.winding
        self._sigma_eddy = np.where((winding | self._laminated)[self.elements], 0.0, sigma)
        self._bind_infinite(winding, names)
        if self.band is not None:
            self._bind_band(winding, names)
        self._bind_core_losses()
        self._mass_blocks = self._scalar_mass_blocks(self._sigma_eddy)
        self._mass = blocks_csr(self.dofs, self.elements, self._mass_blocks)
        self._bind_permittivity(winding)
        self._bind_conductors(winding)
        self._bind_superconductors(winding)
        self._bind_motion(winding)
        self._bind_held()
        self._bind_pieces()
        self._bind_loose()
        if self._surfaces is not None and not self._piece_count:
            self._surfaces.isolate([None] * len(self._surfaces.terms), 0)
        self._expect_order()
        self._hysteretic_curl_norm = self._curl_mass_norm(self._hysteretic)
        for coil in self.coils:
            positions = coil.winding[self.elements]
            area = float(self._section[positions].sum())
            coil.area = area
            coil.load = scatter_local(self.dofs.n_dofs, self._local_dofs[positions],
                                      coil.direction * coil.turns / area * self._basis[positions])
            fill = coil.litz_fill if coil.winding_model == 'litz' else coil.fill_factor
            coil.resistance = stranded_resistance(coil.turns, fill, area, self.depth * self._measure[positions],
                                                  sigma[positions])
            own = sigma[positions]
            resistivity = np.where(own != 0.0, 1.0 / np.where(own != 0.0, own, 1.0), 0.0)
            integral = self.depth * float(resistivity @ self._measure[positions])
            coil.loss_density = (resistivity / (integral if integral != 0.0 else 1.0)).astype(DTYPE)
            if coil.skin is not None:
                coil.skin.resistance = coil.resistance
        self._bind_harmonics()
        self._operator_key = None
        self._fem_operator = None
        self._operator_cache.clear(keep=self._factor)
        if self.circuit is not None:
            self.circuit.operator_changed()   # keyed port responses of the old operators are stale too
        self._forget_turning()
        zero = np.zeros(self.dofs.n_dofs)
        self._remanent_load = (0.0 if self._nonlinear or self._linear_remanence is None
                               else -self._constitutive(zero, lift=zero).force)
        self._linear_dirty = False

    def _scalar_mass_blocks(self, coefficient) -> np.ndarray:
        """(w, 3, 3) int c phi_i phi_j dV per depth of a per-element coefficient c (w,) on the FEM elements: planar the
        exact P1 c area / 12 (1 + delta_ij), axisymmetric the curl rule (weights x r)."""
        if self.axisymmetric:
            return np.einsum('wq,qi,qj->wij', self._weights * coefficient[:, None], self._basis_values,
                             self._basis_values)
        return (coefficient * self._measure / 12.0)[:, None, None] * (np.ones((3, 3)) + np.eye(3))

    def _bind_permittivity(self, winding) -> None:
        """displacement_current: eps0 eps_dc of the FEM elements (an unset eps_dc reads 1: vacuum takes it too; 0 in
        the coil windings and laminated cores, like sigma_eddy), its mass blocks and CSR M_eps (displacement module
        header: the step matrix gains (c0 / dt)^2 M_eps). Refuses (ValueError) solid conductors (the rate state has no
        g v part), moving conductors and a moving band (the motion terms and the band gap carry no rate state),
        the periodic_steady_state study (the harmonic balance takes no displacement term) and, overridable, eps_dc !=
        1 in an infinite-element layer or beyond it (quasi-static empty space: no displacement current there);
        NotImplementedError for eps_dc_xx != eps_dc_yy. Thin layers' sheets carry none."""
        self._permittivity = self._permittivity_blocks = self._permittivity_mass = None
        if not self.displacement:
            return
        label = self._label()
        refused = [(self.periodic_study, 'the periodic_steady_state study (the harmonic balance takes no displacement '
                                         'term; use magnetic_fields_ac)'),
                   (bool(self.conductors), 'solid conductors (their g v drive has no rate state)'),
                   (bool(self.moving), 'moving conductors (the motional term has no rate state)'),
                   (self.band is not None, 'a moving band (its annulus is left out of the FEM)')]
        for present, what in refused:
            if present:
                raise ValueError(f'{label}: displacement_current beside {what}: not built')
        materials = self.domain.materials
        window = self.window
        values = permittivity_columns(
            materials, PERMITTIVITY_ARRAYS,
            lambda name: np.where(window, np.asarray(to_host(getattr(materials, name)),
                                                     dtype=np.float64).reshape(-1), 1.0), label)
        eps = np.ones(window.size) if values is None else out_of_plane_permittivity(values, label)
        if (eps[self._layer_mask()] != 1.0).any():
            model_check_of(self.domain).refuse(
                f'{label}: eps_dc is not 1 in the infinite-element layer or beyond it: the layer represents '
                'quasi-static empty space; keep dielectrics inside it',
                'eps_dc is ignored there: the exterior carries no displacement current at all, and its electric energy '
                'is missing')
        self._permittivity = absolute_permittivity(np.where((winding | self._laminated)[self.elements], 0.0,
                                                            eps[self.elements]))
        self._permittivity_blocks = self._scalar_mass_blocks(self._permittivity)
        self._permittivity_mass = blocks_csr(self.dofs, self.elements, self._permittivity_blocks)

    def _committed_rate(self) -> np.ndarray:
        """R_n = dA/dt of the last accepted step (0 at rest)."""
        return np.zeros(self.dofs.n_dofs) if self._rate is None else self._rate

    def _mass_term(self, values, scale) -> np.ndarray:
        """scale M_sigma A (+ scale^2 M_eps A with the displacement current) of the step residual."""
        term = scale * (self._mass @ values)
        if self._permittivity_mass is not None:
            term += (scale * scale) * (self._permittivity_mass @ values)
        return term

    def _mass_history(self, history, dt) -> np.ndarray:
        """M_sigma history / dt (+ the step's displacement load, _attempt) of the step's right-hand side."""
        rows = self._mass @ history / dt
        if self._displacement_load is not None:
            rows += self._displacement_load
        return rows

    def _bind_surfaces(self) -> None:
        """Lay out the thin layers, gaps and impedance boundaries once after they were added (before the first step):
        the impedance conductors leave the FEM elements, the sheet edges split the unsplit map (split_interface on the
        FEM elements, no junctions: a sheet reaching the window edge, the band or a conductor is split up to there, one
        ending inside keeps its end node), A and the applied-field loads move to the split numbering, the
        TransientSurfaces terms. Refuses (ValueError) periodic ties, impedance conductors in the band or under a coil,
        solid conductor, superconductor, core_loss or bh_loop, sheets and gaps beside an unsolved element or meeting
        the band's nodes, gaps on sheets, and one-sided terms on a face another condition holds (insulation, an
        applied field, the external field, a model mirror plane)."""
        if not self._surface_dirty:
            return
        if self.n_steps:
            raise RuntimeError(f'{self._label()}: the thin-layer layout changed after the first step')
        label = self._label()
        mesh = self.domain.mesh
        if self._layers and self._periodic_ties is not None:
            raise ValueError(f'{label}: thin layers, gaps and impedance boundaries beside a periodic / sector '
                             'condition are not supported (the dof split and the periodic ties share no numbering)')
        excluded = np.zeros(self.window.size, dtype=bool)
        for item in self._layers:
            if isinstance(item, FittedImpedanceBoundary) and item.excluded is not None:
                excluded |= item.excluded
        if excluded.any():
            claims = [('the air gap of the moving band', self._band_elements)]
            claims += [(f"coil '{coil.name}'", coil.winding) for coil in self.coils]
            claims += [(f"solid conductor '{conductor.name}'", conductor.mask) for conductor in self.conductors]
            claims += [(f"superconductor '{region.name}'", region.mask) for region in self.superconductors]
            claims += [(f"core_loss '{region.name}'", np.isin(np.arange(excluded.size), region.items))
                       for region in self._core_losses.regions]
            for what, mask in claims:
                if (mask & excluded).any():
                    raise ValueError(f'{label}: an impedance-boundary conductor overlaps {what} (its elements leave '
                                     'the solve)')
            if any(excluded[loop.element] for loop in self.bh_loops):
                raise ValueError(f'{label}: a bh_loop point lies in an impedance-boundary conductor (no field there)')
        active = self.window & ~self._band_elements & ~excluded & ~self._layer_mask()
        sheets = [item.edges for item in self._layers if isinstance(item, ThinLayer)]
        sheet_edges = np.unique(np.concatenate(sheets)) if sheets else np.zeros(0, dtype=np.int64)
        if sheet_edges.size and self.band is not None and np.isin(mesh.edges[sheet_edges],
                                                                  mesh.triangles[self._band_elements]).any():
            raise ValueError(f'{label}: a thin layer meets the air gap of the moving band (its doubled nodes would not '
                             'couple to the band): keep the sheets off the band edges')
        for item in self._layers:
            if isinstance(item, ThinGap) and np.intersect1d(item.edges, sheet_edges).size:
                raise ValueError(f"{label}: thin gap '{item.name}' lies on a thin layer")
        for face, name in self._layer_faces.items():
            edges = self._face_edges[face]
            if not self._natural[edges].all():
                raise ValueError(f"{label}: '{name}' needs outer face {face} free, but magnetic insulation holds it "
                                 '(drop that condition there)')
            if face in self.mirror_faces:
                raise ValueError(f"{label}: '{name}' lies on the model mirror plane {face}: a one-sided surface term "
                                 'has no image there')
            if self.external is not None:
                raise ValueError(f"{label}: '{name}' on outer face {face} beside external_field "
                                 f"'{self.external.name}' (it holds the window edge): drop one of them")
            for boundary in self.boundaries:
                if np.isin(edges, boundary.edges).any():
                    raise ValueError(f"{label}: '{name}' and magnetic_field '{boundary.name}' share outer face "
                                     f'{face}')
        split = (split_interface(mesh, 1, sheet_edges, active, junctions=False, label=f'{label} thin layer')
                 if sheet_edges.size else None)
        self.dofs = split_dof_map(self._base_dofs, split)
        self._excluded = excluded
        self._set_active(active)
        self.values = np.zeros(self.dofs.n_dofs)
        self._previous = self._dt_previous = None
        self._rate = self._previous_rate = None
        for boundary in self.boundaries:
            boundary.load = self._boundary_load(boundary.sides)
        points = self.dofs.dof_points()
        axis_tolerance = 1e-9 * float(np.ptp(points[:, 0]) or 1.0)
        terms = []
        for item in self._layers:
            what = f"{label} {type(item).__name__} '{item.name}'"
            if isinstance(item, ThinLayer):
                terms += sheet_terms(self.dofs, item, active, self.axisymmetric, what)
            elif isinstance(item, ThinGap):
                terms.append(gap_term(self.dofs, item, active, self.axisymmetric, axis_tolerance, what))
            else:
                terms.append(impedance_term(self.dofs, item, active, self.axisymmetric, what))
        self._surfaces = TransientSurfaces(terms, self.dofs.n_dofs, self._local_dofs) if terms else None
        self._mesh_measure = element_basis_integrals(self.dofs, 2, axisymmetric=self.axisymmetric)[0]
        self._operator_cache.clear(keep=self._factor)
        self._surface_dirty = False

    def _forget_turning(self) -> None:
        """Drop what a linear model keeps per assembled operator to turn its rotor."""
        self._turning_operator = None
        self._turned_angles = 0
        if self._condensed is not None:
            self._condensed = None
            self._fixed_factor.drop()

    def _curl_mass_norm(self, positions) -> float:
        """2-norm over the free dofs of sum int |curl phi_i| dV per depth over the FEM elements at `positions`: x |B| /
        mu0 the size of the terms int (B / mu0) . curl phi_i and int M . curl phi_i whose difference is a JA force."""
        if not positions.size:
            return 0.0
        operator = self._operator[positions]
        magnitude = np.sqrt(np.einsum('wqcn,wqcn->wqn', operator, operator))
        mass = scatter_local(self.dofs.n_dofs, self._local_dofs[positions],
                             np.einsum('wqn,wq->wn', magnitude, self._weights[positions]))
        return float(np.linalg.norm(mass[self._free]))

    def _bind_held(self) -> None:
        """Held dofs: those no FEM or infinite-element layer element touches, the insulation edges (outer edges not
        natural), the dofs of the elements beyond an infinite-element layer (0: the far field), the axis
        (axisymmetric x_lo, A_phi = 0), the external field's faces (A0 profile; the faces no mirror plane holds;
        beside infinite elements: _bind_infinite_external, a BEM exterior: _bind_exterior, no held face), one pinned
        dof of an otherwise floating model (_holds_level; the BEM exterior fixes the level); the mirror-plane face
        checks; the free list."""
        held = np.ones(self.dofs.n_dofs, dtype=bool)
        held[self._local_dofs.ravel()] = False
        if self._infinite is not None:
            held[self.dofs.element_dofs[self._layer_elements].ravel()] = False
        insulation = self._outer_edges[~self._natural[self._outer_edges]]
        held[self.dofs.edge_dofs(insulation)] = True
        if self._infinite is not None:
            held[self.dofs.element_dofs[self._infinite.outside & self.window].ravel()] = True
        for face, sign in sorted(self.mirror_faces.items()):
            edges = self._face_edges.get(face)
            if edges is None or not edges.size:
                raise ValueError(f'{self._label()}: mirror plane {face} has no window edge on this mesh')
            natural = self._natural[edges]
            if sign > 0 and not natural.all():
                raise ValueError(f'{self._label()}: {face} is an even model mirror plane (dA/dn = 0), but '
                                 f'{int((~natural).sum())} of its edges hold A = 0 (insulation): set a symmetry or '
                                 'perfect_magnetic_conductor feature on the whole face')
            if sign < 0 and natural.any():
                raise ValueError(f'{self._label()}: {face} is an odd model mirror plane (A = 0), but '
                                 f'{int(natural.sum())} of its edges are natural (symmetry, perfect magnetic '
                                 'conductor or applied field): keep magnetic insulation there')
            for boundary in self.boundaries:
                if np.isin(edges, boundary.edges).any():
                    raise ValueError(f"{self._label()}: magnetic_field '{boundary.name}' lies on the model mirror "
                                     f'plane {face} (an applied field has no image of either parity)')
        if self.axisymmetric:
            axis = self._face_edges['x_lo']
            if self._natural[axis].any():
                raise ValueError(f'{self._label()}: x_lo is the axis (A_phi = 0): no natural face condition there')
            held[self.dofs.edge_dofs(axis)] = True
        external = self.external
        if self.bem_faces:
            self._bind_exterior()
        elif external is not None and self._infinite is not None:
            self._bind_infinite_external(held)
        elif external is not None:
            from .mirror_fields import check_external_field, reference_point
            check_external_field(self.mirror_faces, external.flux, 'vector_2d', self._label())
            faces = [face for face in _FACES if face not in self.mirror_faces
                     and not (self.axisymmetric and face == 'x_lo')]
            edges = np.unique(np.concatenate([self._face_edges[face] for face in faces])) if faces else np.zeros(
                0, dtype=np.int64)
            if not edges.size:
                raise ValueError(f"{self._label()}: external_field '{external.name}' holds no window edge (every face "
                                 'is a mirror plane or the axis)')
            if self._natural[edges].any():
                raise ValueError(f"{self._label()}: external_field '{external.name}' holds the faces "
                                 f"{', '.join(faces)}, but a symmetry, perfect_magnetic_conductor or magnetic_field "
                                 'feature sets one of them: remove that feature (the held potential wins there)')
            ids = np.unique(self.dofs.edge_dofs(edges))
            points = self.dofs.dof_points()[ids]
            B_x, B_y = external.flux
            if self.axisymmetric:
                profile = 0.5 * B_y * points[:, 0]
            else:
                x0, y0, x1, y1 = (float(value) for value in self.dofs.mesh.window[:4])
                centre = reference_point(self.mirror_faces, ((x0, x1), (y0, y1)), (x0, y0))
                self._applied_centre = centre
                profile = B_x * (points[:, 1] - centre[1]) - B_y * (points[:, 0] - centre[0])
            if self.axisymmetric:   # the axis stays at A_phi = 0 (r = 0 there anyway)
                keep = ~np.isin(ids, self.dofs.edge_dofs(self._face_edges['x_lo']))
                ids, profile = ids[keep], profile[keep]
            held[ids] = True
            external.dofs, external.profile = ids, profile
        pin = (not self._holds_level(held) and not (self._sigma_eddy > 0.0).any() and self._sc is None
               and self._permittivity_mass is None and self._exterior is None
               and (self._surfaces is None or not self._surfaces.anchors))
        if self._periodic_ties is not None:
            self._check_periodic_edges()
            fixed = np.where(held, 0.0, np.nan)   # every held value is 0 here (no external field beside the ties)
            if pin and not self._periodic_ties.antiperiodic:   # A + const solves a periodic model: pin a whole class
                pinnable = ~held   # off the band circles (their dofs must stay free)
                pinnable[self.dofs.element_dofs[self._band_elements].ravel()] = False
                fixed[np.flatnonzero(pinnable)[:1]] = 0.0
            pin = False   # antiperiodic ties fix the constant themselves
            held = ~np.isnan(self._periodic_ties.propagate(fixed))
        free = np.flatnonzero(~held)
        if pin and free.size:
            free = free[1:]   # all-natural and no conductor: A is fixed up to a constant (B unaffected)
        if not free.size:
            raise ValueError(f'{self._label()}: every vector-potential dof is held, nothing is solved')
        self.host_solver.hint_unknowns(free.size)
        if free.size > SPLU_LIMIT_UNKNOWNS and runtime_superlu_sized(self.host_solver, free.size):
            raise ValueError(f'{self._label()}: {free.size:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the '
                             'host direct solver')
        self._free = free
        self._held = held
        self._reduction = None if self._periodic_ties is None else self._periodic_ties.reduction(free)
        if self.band is not None and (held[self.band.inner_dofs].any() or held[self.band.outer_dofs].any()):
            raise ValueError(f"{self._label()}: moving band '{self.band.name}' has held dofs on its edges (an "
                             'insulation face or the external field reaches the band): keep the band inside the window')

    def _holds_level(self, held) -> bool:
        """A held dof fixes the constant of A: on an FEM element or on the infinite-element layer (its outer surface is
        held at 0 and is no FEM element's: a pin beside it would be a second, wrong condition)."""
        layer = self.dofs.element_dofs[self._layer_elements]
        return bool(held[self._local_dofs].any() or held[layer].any())

    def _bind_infinite_external(self, held) -> None:
        """The external field beside an infinite-element layer (as magnetostatics' MagneticFEMSystem.background_terms):
        applied at infinity, so the unknown is the total A in the modelled region (the map's `inner` elements) and the
        reduced A - g in the layer, g = f(t) x the unit lift (planar B_x (y - c_y) - B_y (x - c_x) about the layer
        centre c, axisymmetric B_y r / 2) on the modelled region's dofs. The held dofs of the modelled region
        (insulation faces, odd mirror planes) hold the total f(t) g (external.dofs / profile); the step load gains f(t)
        int_inner nu0 Q^T B0 dV (_applied_load), the layer force reads K_layer (A - g) (_layer_values). ValueError when
        a natural face of the modelled region (symmetry, perfect magnetic conductor, applied field) is not crossed at
        right angles by the field. The committed lift starts at 0 (rest) or, on a rebuild during a run, is kept."""
        from .mirror_fields import check_external_field
        external, mapping = self.external, self._infinite
        label = self._label()
        check_external_field(self.mirror_faces, external.flux, 'vector_2d', label)
        B_x, B_y = external.flux
        n_dofs = self.dofs.n_dofs
        inner = np.unique(self.dofs.element_dofs[mapping.inner & self.window])
        for face in _FACES:
            if self.axisymmetric and face == 'x_lo':
                continue
            edges = self._face_edges[face]
            natural = edges[self._natural[edges]]
            tangential = B_y if face[0] == 'x' else B_x
            if tangential != 0.0 and natural.size and np.intersect1d(self.dofs.edge_dofs(natural), inner).size:
                raise ValueError(f"{label}: external_field '{external.name}' has a component along the natural face "
                                 f'{face} of the modelled region: with infinite elements the applied field must cross '
                                 'every symmetry / perfect magnetic conductor / applied-field face at right angles')
        points = self.dofs.dof_points()[inner]
        lift = np.zeros(n_dofs)
        center_x, center_y = self._applied_centre = mapping.center
        lift[inner] = (0.5 * B_y * points[:, 0] if self.axisymmetric
                       else B_x * (points[:, 1] - center_y) - B_y * (points[:, 0] - center_x))
        ids = inner[held[inner]]
        external.dofs, external.profile = ids, lift[ids]
        positions = np.flatnonzero(mapping.inner[self.elements])
        field = np.array([0.0, B_y] if self.axisymmetric else [B_x, B_y]) / MU0
        self._applied_load = scatter_local(n_dofs, self._local_dofs[positions],
                                           np.einsum('wqcn,wq,c->wn', self._operator[positions],
                                                     self._weights[positions], field))
        self._keep_lift(lift)

    def _keep_lift(self, lift) -> None:
        """Set the unit lift g (n_dofs,) of the external field at infinity; the committed one starts at 0 (rest) or, on
        a rebuild during a run, is kept."""
        self._lift_unit = lift
        if self._layer_lift is None or self._layer_lift.size != lift.size:
            self._layer_lift = (self.external.factor(self.time) * lift if self.n_steps else np.zeros(lift.size))

    def _bind_exterior(self) -> None:
        """The BEM exterior of the build (module header): the closed (axisymmetric: anchored A_phi) block on the faces'
        nodes, kept while the image planes (the other window faces but the axis: natural +1, insulation -1) repeat, as
        _layer_matrix; beside an external field its lift on them and the load of its edge flux (no node is held at it).
        ValueError beside infinite elements, periodic / sector conditions, a mirror plane among its faces, a window
        face with two kinds of condition, an applied-field face, a one-sided layer / impedance boundary on any outer
        face, and where a thin layer, an impedance conductor or the moving band's gap reaches an exterior face."""
        from ...fem.bem_coupling import exterior_block, exterior_surface   # lazy: only this feature needs it
        label = f'{self._label()} BEM exterior'
        if self._infinite is not None:
            raise ValueError(f'{label}: infinite elements are a second open boundary; keep one')
        if self._periodic_ties is not None:
            raise ValueError(f'{label}: a periodic / sector condition beside it is not supported (it images the other '
                             'window faces as infinite planes, which a periodic cell has not)')
        mirrors = sorted(self.bem_faces & set(self.mirror_faces))
        if mirrors:
            raise ValueError(f"{label}: {', '.join(mirrors)} are model mirror planes (open space must lie beyond the "
                             'exterior faces)')
        if self._layer_faces:
            raise ValueError(f"{label}: '{next(iter(self._layer_faces.values()))}' lies on an outer face: beside the "
                             'exterior every outer face is open space or an infinite image plane of it, neither takes '
                             'a one-sided thin layer / impedance boundary (draw the sheet or conductor inside)')
        if self.boundaries:
            raise ValueError(f"{label}: magnetic_field '{self.boundaries[0].name}' beside it: every outer face is open "
                             'space or an infinite image plane of it, which no applied field can hold (use an '
                             'external_field, applied at infinity)')
        planes = []
        for face in _FACES:
            if face in self.bem_faces or (self.axisymmetric and face == 'x_lo'):   # the axis: no surface, no plane
                continue
            natural = self._natural[self._face_edges[face]]
            if natural.any() != natural.all():
                raise ValueError(f'{label}: {face} carries magnetic insulation on a part of its edges and a natural '
                                 'condition on the rest: a face outside the exterior is one infinite plane')
            planes.append((face, 1.0 if natural.all() else -1.0))
        planes = tuple(planes)
        if self._exterior is None or self._exterior.planes != planes:
            mesh = self.domain.mesh
            sides = {face: self._face_edges[face] for face in _FACES if face in self.bem_faces}
            surface = exterior_surface(mesh, 1, sides, planes, label=label, axisymmetric=self.axisymmetric,
                                       vector_potential=self.axisymmetric)
            block = exterior_block(surface, 1.0 / MU0, max_boundary_dofs=self._exterior_limit, label=label)
            self._exterior = closed_exterior(block, mesh.window, self.return_distance, label)
            self._exterior_pattern = None
        block = self._exterior
        entity = self.dofs.entity_ids()
        copies = np.bincount(entity, minlength=self.dofs.entity_count)[block.full_ids]
        if (copies > 1).any():
            raise ValueError(f'{label}: a thin layer reaches an exterior face, where its two sides would take '
                             'different potentials against one outside value: end it one element before the face, or '
                             'move the face out')
        if (copies == 0).any():
            raise RuntimeError(f'{label}: a node of an exterior face lies outside the window dof map')
        order = np.argsort(entity, kind='stable')
        positions = order[np.searchsorted(entity, block.full_ids, sorter=order)]
        for mask, what in ((self._excluded, 'an impedance-boundary conductor (its inside is not solved, so the open '
                                            'space has no field to join there)'),
                           (self._band_elements, 'the air gap of the moving band (its circles would miss elements)')):
            if np.isin(positions, self.dofs.element_dofs[mask]).any():
                raise ValueError(f'{label}: {what} touches an exterior face: keep one element layer between them')
        self._exterior_positions = positions
        self._layer_matrix = block.csr(positions, self.dofs.n_dofs)
        external = self.external
        if external is None:
            self._layer_lift = None
            return
        _, incident, load = exterior_incident(block.faces, dict(planes), external.flux, self.dofs, positions,
                                              self._face_edges.__getitem__, True, label, self.axisymmetric)
        external.dofs, external.profile = np.zeros(0, dtype=np.int64), np.zeros(0)   # nothing is held at it
        self._applied_load = block.coefficient * load
        lift = np.zeros(self.dofs.n_dofs)
        lift[positions] = incident
        if not self.axisymmetric:   # the point nearest the window centre where the incident A0 is 0
            points, (B_x, B_y) = self.dofs.dof_points()[positions], external.flux
            x0, y0, x1, y1 = (float(value) for value in self.dofs.mesh.window[:4])
            x, y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            level = float(np.mean(incident - B_x * (points[:, 1] - y) + B_y * (points[:, 0] - x)))
            share = level / (B_x * B_x + B_y * B_y)
            self._applied_centre = (x + share * B_y, y - share * B_x)
        self._keep_lift(lift)

    def _check_periodic_edges(self) -> None:
        """The periodic faces stay natural, carry no applied field and meet no external field (build raise)."""
        edges = self._periodic_edges
        if (~self._natural[edges]).any():
            raise ValueError(f'{self._label()}: a magnetic_insulation feature sets edges of a periodic / sector face; '
                             'a periodic face takes no other face condition')
        for boundary in self.boundaries:
            if np.isin(boundary.edges, edges).any():
                raise ValueError(f"{self._label()}: magnetic_field '{boundary.name}' lies on a periodic / sector face")
        if self.external is not None:
            raise ValueError(f"{self._label()}: external_field '{self.external.name}' beside a periodic / sector "
                             'condition (it holds the cut faces)')

    def _restrict(self, vector) -> np.ndarray:
        """A free-set vector in the solve's unknowns (P^T r with periodic ties)."""
        return vector if self._reduction is None else self._reduction.restrict(vector)

    def _prolong(self, reduced) -> np.ndarray:
        """Free-set values of the solve's unknowns (P y with periodic ties)."""
        return reduced if self._reduction is None else self._reduction.prolong(reduced)

    @property
    def _n_unknowns(self) -> int:
        """Field unknowns of the solve (before the conductor border): the free dofs or their class roots."""
        return self._free.size if self._reduction is None else self._reduction.n_reduced

    def _held_values(self, time) -> np.ndarray:
        """Full vector of the held values at `time` (the external field's profile x f(t), 0 elsewhere)."""
        held = np.zeros(self.dofs.n_dofs)
        if self.external is not None:
            held[self.external.dofs] = self.external.factor(time) * self.external.profile
        return held

    def _bind_core_losses(self) -> None:
        """The window accumulator of the core-loss elements (kept across rebuilds: a material change keeps the
        windows); every region must lie on FEM elements (not in the moving band)."""
        core = self._core_losses
        if not core or self._core_time is not None:
            return
        items = core.items
        outside = ~self.active[items]
        if outside.any():
            raise ValueError(f'{self._label()}: {int(outside.sum())} core_loss elements lie in the air gap of the '
                             'moving band (air, left out of the FEM)')
        self._core_positions = np.searchsorted(self.elements, items)
        self._core_time = TimeDomainCoreLoss(core, items)

    def _bind_infinite(self, winding, names) -> None:
        """The infinite-element layer of the build: refuses anything but source-free linear air in it (mu_dc:
        materials.check_vacuum_layer, taken as 1; no remanence, saturation, Jiles-Atherton, magnet law or bh_curve)
        and in it or beyond it (sigma_dc: overridable, ignored then; a coil, solid conductor, superconductor, laminated
        core, core_loss region or bh_loop point; a moving band
        touching it, and one beside an external field: the applied load of the modelled region would miss the band
        annulus); then its element blocks, the operator's block rows and the layer CSR. The lift and the applied load
        of an external field follow in _bind_held."""
        import scipy.sparse   # lazy, as _with_border
        self._lift_unit = self._applied_load = None
        if self._infinite is None:
            self._layer_elements = np.zeros(0, dtype=np.int64)
            self._layer_blocks = self._block_rows = self._layer_matrix = None
            if not self.bem_faces:   # (a BEM exterior takes these places in _bind_exterior, its lift persists)
                self._layer_lift = None
            return
        label = f'{self._label()}: the infinite-element layer'
        beyond = self._layer_mask()
        layer = self._infinite.layer & self.window

        def material(name, where):
            return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[where]
        if (material('sigma_dc_xx', beyond) != 0.0).any():
            model_check_of(self.domain).refuse(
                f'{label} or the elements beyond it have sigma_dc != 0: it represents empty space (no eddy current '
                'there); keep conductors inside it',
                'sigma_dc is ignored there: the eddy currents of the layer and beyond it, their losses and their '
                'shielding of the field are missing')
        mu = np.stack([material('mu_dc_xx', layer), material('mu_dc_yy', layer)])
        check_vacuum_layer(mu, self._label(), model_check_of(self.domain))
        for name in ('ja_ms', SATURATION_ARRAY, MAGNET_COERCIVITY, *REMANENCE_ARRAYS):
            if name in names and (material(name, layer) != 0.0).any():
                raise ValueError(f'{label} has {name} != 0: the layer is linear air; keep magnets, hysteretic and '
                                 'saturating materials inside it')
        claims = [(f"coil '{coil.name}'", coil.winding) for coil in self.coils]
        claims += [(f"solid conductor '{conductor.name}'", conductor.mask) for conductor in self.conductors]
        claims += [(f"superconductor '{region.name}'", region.mask) for region in self.superconductors]
        claims += [(f"laminated core '{core.name}'", core.mask) for core in self.laminations]
        claims += [(f"core_loss '{region.name}'", np.isin(np.arange(beyond.size), region.items))
                   for region in self._core_losses.regions]
        claims += [('a bh_curve material', mask) for mask, _ in self._bh_curves]
        for what, mask in claims:
            if (mask & beyond).any():
                raise ValueError(f'{label} or the elements beyond it overlap {what}: the layer is source-free air; '
                                 'keep it inside')
        if any(beyond[loop.element] for loop in self.bh_loops):
            raise ValueError(f'{label}: a bh_loop point lies in it or beyond it (no element B / H there)')
        if self.band is not None:
            mesh = self.dofs.mesh
            if np.intersect1d(mesh.triangles[self._band_elements], mesh.triangles[beyond]).size:
                raise ValueError(f"{label} touches moving band '{self.band.name}': keep the band inside the modelled "
                                 'region, stator elements between them')
            if self.external is not None:
                raise ValueError(f"{label} beside moving band '{self.band.name}' and external_field "
                                 f"'{self.external.name}': the applied field's load of the modelled region would miss "
                                 'the band gap (not supported)')
        if self._layers:
            raise ValueError(f'{label} beside thin layers, gaps or impedance boundaries is not supported')
        self._layer_elements = np.flatnonzero(layer)
        self._layer_blocks = self._layer_stiffness(self._layer_elements)
        self._block_rows = np.concatenate((self.elements, self._layer_elements))
        local = self.dofs.element_dofs[self._layer_elements]
        shape = self._layer_blocks.shape
        self._layer_matrix = scipy.sparse.coo_matrix(
            (self._layer_blocks.ravel(), (np.broadcast_to(local[:, :, None], shape).ravel(),
                                          np.broadcast_to(local[:, None, :], shape).ravel())),
            shape=(self.dofs.n_dofs, self.dofs.n_dofs)).tocsr()
        if self.external is None:
            self._layer_lift = None

    def _layer_stiffness(self, elements) -> np.ndarray:
        """Element blocks (l, 3, 3) of int Q'^T nu0 Q' dV' (per depth) of the infinite-element layer's elements: the
        curl of P1 A at the mapped points (InfiniteElementMap.curl_transform_2d: B' = F B / det F, axisymmetric the A /
        r term at the mapped radius) with the mapped weights, at the static P1 rule degree (2, + 1 axisymmetric)
        raised by the map's quadrature_degree."""
        mapping = self._infinite
        rule = triangle_rule(min(mapping.quadrature_degree(2 + int(self.axisymmetric)), TRIANGLE_DEGREES[-1]))
        geometry = element_geometry(self.dofs.mesh, elements, rule.points, self.dofs.geometry_order)
        values, reference_gradients = lagrange_basis(1, rule.points)
        gradients = physical_gradients(reference_gradients, geometry.inverse)
        weights = rule.weights[None, :] * geometry.determinant
        if self.axisymmetric:
            weights = weights * geometry.points[..., 0]
        operator, factor, points = mapping.curl_transform_2d(values, gradients, geometry.points, self.axisymmetric)
        tangent = np.zeros(weights.shape + (2, 2))
        tangent[..., 0, 0] = tangent[..., 1, 1] = 1.0 / MU0
        block = CurlBlock(elements, self.dofs.element_dofs[elements], weights * factor, points, values, operator)
        return curl_tangent_blocks([block], [tangent])[0]

    def _layer_values(self, values, lift=None) -> np.ndarray:
        """A as the infinite-element layer or BEM exterior reads it: values - g beside an external field (the reduced
        field there; g = lift, default the trial lift of the step being solved, else the committed one), values itself
        without."""
        if self._layer_lift is None:
            return values
        if lift is None:
            lift = self._layer_lift if self._trial_lift is None else self._trial_lift
        return values - lift

    def _bind_conductors(self, winding) -> None:
        """Coupling vectors int sigma g phi dV and conductances int sigma g^2 dV (per depth; g = 1 planar, 1 / r
        axisymmetric) of the solid conductors; each must lie on FEM elements (sigma_dc > 0 in some; a warning when not
        in all: the others carry no current), off the windings, the band, the other conductors and (axisymmetric) the
        axis. The current-driven ones get the border rows."""
        claimed = winding.copy()
        self._element_drive = np.zeros(self.elements.size)
        points = self.dofs.dof_points()
        tolerance = 1e-9 * float(np.ptp(points[:, 0]) or 1.0)
        for conductor in self.conductors:
            label = f"solid conductor '{conductor.name}'"
            if (conductor.mask & claimed).any():
                raise ValueError(f'{self._label()}: {label} overlaps a coil or another solid conductor')
            if (conductor.mask & self._band_elements).any():
                raise ValueError(f'{self._label()}: {label} lies in the air gap of the moving band')
            claimed |= conductor.mask
            positions = conductor.mask[self.elements]
            sigma = self._sigma_eddy[positions]
            check_conducting(self, f'{self._label()}: {label}', sigma > 0.0, 'sigma_dc > 0',
                             'they carry no current; the conductance, current and loss are those of the others')
            if self.axisymmetric and (points[self._local_dofs[positions], 0] <= tolerance).any():
                raise ValueError(f'{self._label()}: {label} touches the axis r = 0, where its drive V / (2 pi r) '
                                 'diverges: keep it off the axis')
            conductor.coupling = scatter_local(self.dofs.n_dofs, self._local_dofs[positions],
                                               sigma[:, None] * self._conductor_basis[positions])
            conductor.conductance = float(np.sum(sigma * self._conductor_weights[positions].sum(axis=1)))
            conductor.resistance = self.depth / (conductor.current_factor * conductor.conductance)
        self._bordered = [conductor for conductor in self.conductors if conductor.drive == 'current']

    @property
    def _border_size(self) -> int:
        """Bordered rows: the current-driven conductors, then the pieces of net current 0."""
        return len(self._bordered) + self._piece_count

    def _expect_order(self) -> None:
        """The counted elimination order (fem.dissection) of the free block, alone and with the conductor border, for
        the host solver's SuperLU (a moving band ties dofs across the gap: minimum degree)."""
        if self.band is not None:
            return
        rows = solved_rows(self.dofs.n_dofs, self._free, self._reduction)
        for n_rows in {self._n_unknowns, self._n_unknowns + self._border_size}:
            expect_order(self.host_solver, self.dofs, rows, n_rows=n_rows)

    def _bind_band(self, winding, names) -> None:
        """Check the band (air: mu_dc 1 and no sigma_dc, overridable; no hysteresis, saturation or remanence, no coil,
        loop or A_z probe in it; its two circles (linear: lines) mesh lines; every FEM element inside the inner circle
        (rotor) or outside the outer one (stator)) and bind its circle dofs."""
        band = self.band   # (linear: polar() gives the distance from the mover's edge, r_inner 0, r_outer the height)
        label = f"moving band '{band.name}'"
        inside = np.flatnonzero(self._band_elements)

        def full(name):
            return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[inside]
        air = np.ones(inside.size, dtype=bool)
        for name in ('ja_ms', SATURATION_ARRAY, *REMANENCE_ARRAYS):
            if name in names:
                air &= full(name) == 0.0
        for mask, _ in self._bh_curves:
            air &= ~mask[inside]
        if not air.all():
            raise ValueError(f'{label}: the band gap must be air (no Jiles-Atherton, no saturation, no remanence); '
                             f'{int((~air).sum())} of its elements are not')
        medium = ~((np.abs(full('mu_dc_xx') - 1.0) <= 1e-6) & (np.abs(full('mu_dc_yy') - 1.0) <= 1e-6)
                   & (full('sigma_dc_xx') == 0.0))
        if medium.any():
            model_check_of(self.domain).refuse(
                f'{label}: the band gap must be air (mu_dc 1, no sigma_dc); {int(medium.sum())} of its elements '
                'are not', 'mu_dc and sigma_dc of the gap are ignored: its field and the torque or force are those of '
                'an air gap, without eddy currents or losses there')
        if (winding & self._band_elements).any():
            raise ValueError(f'{label}: a coil lies in the band gap')
        if any(not self.active[loop.element] for loop in self.bh_loops) or any(
                probe.field_component == 'A_z' and not self.active[element] for probe, element, *_ in self.probes):
            raise ValueError(f'{label}: bh_loop and A_z probes need a point outside the band gap')
        points = self.dofs.dof_points()
        radius, _ = band.polar(points)
        tolerance = 1e-3 * (band.r_outer - band.r_inner)
        shared = np.intersect1d(np.unique(self.dofs.element_dofs[inside]), np.unique(self._local_dofs))
        on_inner = np.abs(radius[shared] - band.r_inner) <= tolerance
        on_outer = np.abs(radius[shared] - band.r_outer) <= tolerance
        if not (on_inner | on_outer).all():
            raise ValueError(f'{label}: the band meets the other elements off {band.edges_text}')
        element_radius = radius[self._local_dofs]
        rotor = (element_radius <= band.r_inner + tolerance).all(axis=1)
        stator = (element_radius >= band.r_outer - tolerance).all(axis=1)
        if not (rotor | stator).all():
            raise ValueError(f'{label}: {int((~(rotor | stator)).sum())} elements straddle the band {band.edges_name}s')
        inner, outer = shared[on_inner], shared[on_outer]
        band.bind(inner, points[inner], outer, points[outer], self.dofs.n_dofs,
                  self.domain.host_centroids(clamp_to_physical=False)[inside],
                  check=model_check_of(self.domain))
        ties = self._periodic_ties
        for start, end in band.sector_ends:   # each arc's end node is the tied image of its start node
            position = np.searchsorted(ties.tied, [start, end])
            found = (position < ties.tied.size) & (ties.tied[np.minimum(position, ties.tied.size - 1)] == [start, end])
            if not (found.all() and ties.root_of[position[0]] == ties.root_of[position[1]]
                    and ties.sign_of[position[0]] * ties.sign_of[position[1]] == band.sign):
                raise ValueError(f'{label}: the {band.edges_name} nodes on the two periodic cuts (dofs {start}, {end}) '
                                 f'are not tied by the periodic condition with its sign: {band.tie_help}')

    def _drive_waveforms(self) -> list:
        """The waveforms of every prescribed drive (current coils, conductors, applied faces, the external field)."""
        waveforms = [coil.waveform for coil in self.coils if coil.drive == 'current']
        waveforms += [conductor.waveform for conductor in self.conductors]
        waveforms += [boundary.waveform for boundary in self.boundaries]
        if self.external is not None:
            waveforms.append(self.external.waveform)
        return waveforms

    def _signal_names(self) -> list:
        """Scalar series of the harmonic analysis, in feed order (_signals)."""
        names = []
        for coil in self.coils:
            names += [f'{coil.name}_current', f'{coil.name}_voltage', f'{coil.name}_flux_linkage']
        for conductor in self.conductors:
            names += [f'{conductor.name}_current', f'{conductor.name}_voltage']
        if self.band is not None:
            names.append(f'{self.band.name}_{self.band.series_names[0]}')
        names += [name for *_, name in self.probes]
        return names

    def _signals(self, zero=False) -> dict:
        """{signal: value} of the latest step (zero: the rest values, all 0)."""
        names = self._signal_names()
        if zero:
            return dict.fromkeys(names, 0.0)
        values = []
        for coil in self.coils:
            values += [coil.current, coil.terminal_voltage, coil.terminal_flux_linkage]
        for conductor in self.conductors:
            values += [conductor.terminal_current, conductor.voltage]
        if self.band is not None:
            values.append(self.band.reported_torque)
        values += [self._probe_value(probe.field_component, element, reference)
                   for probe, element, reference, _ in self.probes]
        return dict(zip(names, values))

    def _bind_harmonics(self) -> None:
        """The harmonic recorder at the first build (period 0: the common drive period; none raises), its signals."""
        request = self._harmonic_request
        if request is None:
            return
        if self.harmonics is None:
            name, period, n_harmonics, n_periods, field_name, field_order, tolerance, stop = request
            if period == 0.0:
                period = common_period(self._drive_waveforms())
                if period is None:
                    raise ValueError(f"{self._label()}: harmonic_analysis '{name}' has period 0 (automatic), but the "
                                     'drives share no period (no periodic waveform, or periods that are no whole '
                                     'multiples of each other; external-circuit sources are not read): set the period')
            self.harmonics = HarmonicRecorder(name, period, n_harmonics, n_periods, field_name, field_order,
                                              tolerance, stop, self.window.size)
        self.harmonics.bind(self._signal_names())

    def _harmonic_field(self) -> np.ndarray:
        """(n_elements,) values of the analysed field at the latest step (A_z: the element mean of the nodes)."""
        name = self.harmonics.field
        if name == 'A_z':
            return self.values[self.dofs.element_dofs].mean(axis=1)
        return self._element_values[name]

    def _constitutive(self, values, lift=None, magnet_caps=None, border=None) -> _Evaluation:
        """B, H, energies, tangents and the internal force at nodal A (_Evaluation). Linear elements H = diag(nu) (B -
        B_r); saturating points H = nu(|B|) B, D = nu I + (nu_d - nu) e e^T; hysteretic elements H = H_JA(mean B - B_r)
        from the accepted state (trial, not accepted), constant over the element. An infinite-element layer adds K_layer
        r to the force and 1/2 r . K_layer r as layer_energy, r = _layer_values(values, lift) (the reduced field beside
        an external field; lift None: the step's trial lift, else the committed one). magnet_caps: the nonlinear
        magnets' caps instead of the committed ones (None; the harmonic balance's iterate). border: the bordered
        unknowns (v / scale of the superconducting pieces; None: 0)."""
        local = values[self._local_dofs]
        flux = np.einsum('wqcn,wn->wqc', self._operator, local)
        mean_flux = np.einsum('wcn,wn->wc', self._mean_operator, local)
        H = np.empty_like(flux)
        energy = np.zeros(self.elements.size)
        positions = self._linear_positions
        if positions.size:
            shifted = flux[positions]
            if self._linear_remanence is not None:
                shifted = shifted - self._linear_remanence[positions, None, :]
            H[positions] = self._nu[positions, None, :] * shifted
            energy[positions] = 0.5 * np.einsum('wq,wqc,wqc->w', self._weights[positions], shifted, H[positions])
        curve_tangent = None
        positions = self._curve_positions
        if positions.size:
            points = flux[positions]
            magnitude = np.sqrt(np.einsum('wqc,wqc->wq', points, points))
            secant, differential, density = (np.empty_like(magnitude) for _ in range(3))
            index = self._curve_index[positions]
            rows = index == SATURATION_CURVE
            if rows.any():   # J_s curve of the initial mu_dc (isotropic: _set_materials)
                permeability = 1.0 / (MU0 * self._nu[positions[rows], 0, None])
                terms = saturation_curve_terms(magnitude[rows], permeability,
                                               self._polarization[positions[rows], None], np)
                secant[rows], differential[rows], density[rows] = terms
            scale = self._magnetization_scale
            for curve_number, curve in enumerate(self._curves):
                rows = index == curve_number
                if rows.any():
                    secant[rows], differential[rows], density[rows] = tabulated_curve_terms(
                        magnitude[rows], curve, np, None if scale is None else scale[positions[rows], None])
            H[positions] = secant[..., None] * points
            direction = points / np.where(magnitude > 0.0, magnitude, 1.0)[..., None]
            extra = differential - secant
            curve_tangent = extra[..., None, None] * direction[..., :, None] * direction[..., None, :]
            curve_tangent[..., 0, 0] += secant
            curve_tangent[..., 1, 1] += secant
            energy[positions] = np.einsum('wq,wq->w', self._weights[positions], density)
        magnet_tangent = magnet_along = None
        positions = self._magnet_positions
        if positions.size:
            H[positions], magnet_tangent, density, magnet_along = self._magnet.evaluate(
                self._magnet_rows, flux[positions], cap=magnet_caps)
            energy[positions] = np.einsum('wq,wq->w', self._weights[positions], density)
        dispersive = None
        if self._dispersive:   # the affine law of the step (outside one: the dc reluctivity), in-step states
            dispersive = []
            for region in self._dispersive:
                positions = region.positions
                H[positions] = region.field(flux[positions])
                states, energy[positions], region_loss = region.trial(flux[positions], H[positions])
                dispersive.append((states, region_loss))
        hysteresis_tangent = trial = None
        if self._ja is not None:
            positions = self._hysteretic
            argument = mean_flux[positions]
            if self._hysteretic_remanence is not None:
                argument = argument - self._hysteretic_remanence
            field_h, slope, trial = self._ja.evaluate(argument)
            H[positions] = field_h[:, None, :]
            hysteresis_tangent = clamped_tangent(slope)
        mean_field = np.einsum('wq,wqc->wc', self._weights, H) / self._measure[:, None]
        force = scatter_local(self.dofs.n_dofs, self._local_dofs,
                              np.einsum('wqcn,wqc->wn', self._operator, H * self._weights[..., None]))
        current_force = superconductor = None
        terms = self._sc
        if terms is not None and terms.scale is not None:   # inside a step (_advance set its context)
            drive = None if border is None else terms.scale * border[len(self._bordered):]
            strength, current, local, slope = terms.evaluate(values, drive)
            current_force = scatter_local(self.dofs.n_dofs, terms.local_dofs, local)
            superconductor = (strength, current, slope)
        layer_energy = 0.0
        if self._layer_matrix is not None:   # linear air on the mapped exterior (no element of the FEM)
            reduced = self._layer_values(values, lift)
            layer_force = self._layer_matrix @ reduced
            force += layer_force
            layer_energy = 0.5 * float(reduced @ layer_force)
        return _Evaluation(flux, H, mean_flux, mean_field, energy, curve_tangent, hysteresis_tangent, trial, force,
                           magnet_tangent, magnet_along, current_force, superconductor, dispersive, layer_energy)

    def _tangent_matrix(self, evaluation, scale):
        """CSR of int Q^T D Q dV + scale M_sigma of the FEM elements (full numbering; the element blocks summed on
        the kept pattern): the linear blocks, the saturating points' tangents, the hysteretic elements' G^T S G / V
        (G = int Q dV: H is constant there), the laminated cores' and litz windings' step reluctivities at c0 / dt =
        scale (DispersiveRegion.blocks), the moving conductors' C and streamline blocks (_bind_motion; nonsymmetric).
        evaluation: None for a linear model."""
        blocks = self._linear_blocks + scale * self._mass_blocks
        if self._permittivity_blocks is not None:   # displacement current: (c0 / dt)^2 M_eps
            blocks += (scale * scale) * self._permittivity_blocks
        for region in self._dispersive:
            blocks[region.positions] += region.blocks(scale)
        for part, rows in zip(self._motion_parts, self._motion_rows):
            blocks[rows] += part.blocks
        if not self._nonlinear:
            return self._element_matrix(blocks, scale)
        if evaluation.curve_tangent is not None:
            blocks[self._curve_positions] += curl_tangent_blocks([self._curve_block], [evaluation.curve_tangent])[0]
        if evaluation.magnet_tangent is not None:
            blocks[self._magnet_positions] += curl_tangent_blocks([self._magnet_block],
                                                                  [evaluation.magnet_tangent])[0]
        if evaluation.superconductor is not None:
            blocks[self._sc.positions] += self._sc.tangent_blocks(evaluation.superconductor[2])
        if evaluation.hysteresis_tangent is not None:
            positions = self._hysteretic
            mean = self._mean_operator[positions]
            blocks[positions] += self._measure[positions, None, None] * np.einsum(
                'hci,hcd,hdj->hij', mean, evaluation.hysteresis_tangent, mean)
        return self._element_matrix(blocks, scale)

    def _element_matrix(self, blocks, scale):
        """CSR of the FEM element blocks (with an infinite-element layer's: _blocks_matrix), plus the thin layers',
        gaps' and impedance boundaries' blocks at c0 / dt = scale on their shared fixed pattern
        (TransientSurfaces.matrix) when there are any (never beside a layer: _bind_infinite)."""
        if self._surfaces is None:
            return self._blocks_matrix(blocks)
        matrix = self._surfaces.matrix(blocks, scale)
        return matrix if self._exterior is None else pattern_sum([matrix, self._layer_matrix])

    def _blocks_matrix(self, blocks):
        """CSR of FEM element blocks (w, 3, 3) and the infinite-element layer's constant blocks on one block-row list
        (_block_rows: one kept pattern; periodic_fem assembles its stiffness here too), or with a BEM exterior its
        dense block: one more group of an own pattern, summed into its slots once, so each assembly starts from it."""
        if self._exterior is not None:
            if self._exterior_pattern is None or self._exterior_pattern[0] is not self._local_dofs:
                pattern = FixedPatternCsr(self.dofs.n_dofs, [self._local_dofs, self._exterior_positions[None, :]])
                constant = pattern.zeros()
                pattern.add(constant, 1, self._exterior.coefficient * self._exterior.unit[None])
                self._exterior_pattern = (self._local_dofs, pattern, constant)
            _, pattern, constant = self._exterior_pattern
            data = constant.copy()
            pattern.add(data, 0, blocks)
            return pattern.full(data, copy_pattern=True)
        if self._layer_blocks is None:
            return blocks_csr(self.dofs, self.elements, blocks)
        return blocks_csr(self.dofs, self._block_rows, np.concatenate((blocks, self._layer_blocks)))

    def _assembled_operator(self, evaluation, scale):
        """CSR K_t + scale M_sigma of the FEM elements (full numbering), kept by a linear model while scale holds (its
        rounded key, operator_cache.scale_key: the operator of the first scale of a key serves its ulp neighbours)."""
        key = scale_key(scale)
        if self._nonlinear or self._fem_operator is None or self._fem_operator[0] != key:
            self._fem_operator = (key, self._tangent_matrix(evaluation, scale))
            self._forget_turning()
        return self._fem_operator[1]

    def _system_operator(self, evaluation, scale, theta, key=None):
        """The operator of the next solves: the free block of _assembled_operator with the band block at rotor angle
        theta (and the conductor border) as the factor's matrix, or the condensed band turned there; new revision
        (unique: _revision_count). key: the operator-cache key the circuit's port responses are kept under (None:
        every cached response is stale)."""
        operator = self._assembled_operator(evaluation, scale)
        if self._piece_count and self._sc is not None:
            self._piece_tangent = self._sc.piece_tangent(evaluation.superconductor[2], self.dofs.n_dofs)
        self._revision_count += 1
        self._operator_revision = self._revision_count
        self._factor.reuse_tolerance = (RECYCLE_RTOL if not self._nonlinear else newton_reuse_tolerance(self.tolerance)
                                        if self._sc is None else None)   # E-J: an inexact update is no descent
        if self.band is None:
            self._matrix_free = self._free_block(operator, scale)
        elif self._nonlinear:
            self._matrix_free = self._free_block(operator + self.band.matrix(theta), scale)
        else:
            self._turn_linear(operator, scale, theta)
        if self.circuit is not None:
            self.circuit.operator_changed(key)

    def _turn_linear(self, operator, scale, theta) -> None:
        """Turn a linear model's rotor to theta: on the turned factor matrix for the first angles, on the condensed
        band once they have cost as much as its set-up (TURNED_ANGLE_SOLVES; a short run never pays that)."""
        band = self.band
        if (self._condensed is None and self._condense_bands
                and self._turned_angles * TURNED_ANGLE_SOLVES >= band.amplitude_count):
            uncoupled = np.zeros((band.inner_dofs.size, band.outer_dofs.size))
            fixed = self._free_block(operator + band.block_matrix(uncoupled), scale)
            self._factor.drop()
            self._fixed_factor.factorize(fixed, self._operator_revision)
            columns, signs = self._band_unknowns()
            self._condensed = CondensedBand(band, self._fixed_factor, columns, signs, fixed.shape[0])
            self._turning_operator = self._matrix_free = None
        if self._condensed is None:
            self._matrix_free = self._turned_operator(operator, scale, theta)
            self._turned_angles += 1
        else:
            self._condensed.turn(theta)
            self._condensed_angles += 1

    def _band_unknowns(self) -> tuple:
        """(column, sign) of the band's circle dofs (inner then outer) in the solve's unknowns: the free position, or
        with periodic ties the class root's reduced column and the dof's sign (dof = sign x root); -1 for a dof pinned
        at A = 0. RuntimeError when two circle dofs share an unknown (a sector arc's end node is folded into its start
        node by the band, so each tie class holds one)."""
        band = self.band
        dofs = np.concatenate((band.inner_dofs, band.outer_dofs))
        position = np.full(self.dofs.n_dofs, -1, dtype=np.int64)
        position[self._free] = np.arange(self._free.size)
        position = position[dofs]
        free = position >= 0
        column = np.full(dofs.size, -1, dtype=np.int64)
        sign = np.ones(dofs.size)
        if self._reduction is None:
            column[free] = position[free]
        else:
            column[free] = self._reduction.column[position[free]]
            sign[free] = self._reduction.sign[position[free]]
        if np.unique(column[free]).size != int(free.sum()):
            raise RuntimeError(f"{self._label()}: two circle dofs of moving band '{band.name}' share one unknown of "
                               'the periodic ties')
        return column, sign

    def _free_block(self, operator, scale):
        """CSR of the free dofs of a full-numbering operator, bordered by the current-driven conductors and the
        superconducting pieces."""
        free_block = operator.tocsr()[self._free][:, self._free].tocsr()
        if self._reduction is not None:   # periodic ties: P^T K P on the class roots (pattern kept)
            free_block = self._reduction.reduce(free_block)
        return self._with_border(free_block, scale) if self._border_size else free_block

    def _turned_operator(self, operator, scale, theta):
        """Factor matrix of a linear model at rotor angle theta: the kept matrix with only its rotor-stator entries
        (which no FEM element shares) overwritten; NaN marks them in the kept values (any other NaN raises). With
        periodic ties an entry sits on the class roots' unknowns, x the two tie signs (one circle dof per class)."""
        from scipy.sparse import csr_matrix   # lazy, as _with_border
        band = self.band
        if self._turning_operator is None:
            unset = np.full((band.inner_dofs.size, band.outer_dofs.size), math.nan)
            kept = self._free_block(operator + band.block_matrix(unset), scale)
            kept.sort_indices()
            slots = np.flatnonzero(np.isnan(kept.data))
            rows = np.repeat(np.arange(kept.shape[0]), np.diff(kept.indptr))[slots]
            columns = kept.indices[slots]
            dofs = np.concatenate((band.inner_dofs, band.outer_dofs))
            unknown, sign = self._band_unknowns()   # the circle dof (and its tie sign) behind each unknown
            dof_of = np.full(kept.shape[0], -1, dtype=np.int64)
            sign_of = np.zeros(kept.shape[0])
            dof_of[unknown[unknown >= 0]], sign_of[unknown[unknown >= 0]] = dofs[unknown >= 0], sign[unknown >= 0]
            if (dof_of[rows] < 0).any() or (dof_of[columns] < 0).any():
                raise RuntimeError(f"{self._label()}: a rotor-stator entry of moving band '{band.name}' sits on an "
                                   'unknown without a circle dof')
            entries = band.cross_entries(dof_of[rows], dof_of[columns])
            self._turning_operator = (kept, slots, entries, sign_of[rows] * sign_of[columns])
        kept, slots, entries, weights = self._turning_operator
        values = kept.data.copy()
        values[slots] = weights * band.cross_block(theta).ravel()[entries]
        matrix = csr_matrix((values, kept.indices, kept.indptr), shape=kept.shape, copy=False)
        matrix.has_canonical_format = True
        return matrix

    def _with_border(self, matrix, scale):
        """The free block bordered by one row / column per current-driven conductor (unknown w = v / scale,
        symmetric): column -scale coupling, diagonal scale G; the row reads -scale coupling . A + scale G w = I -
        coupling . history / dt. The pieces' rows alike, with their metal, sheets and walls (_piece_operator) and the
        power law's tangent (_piece_tangent); a moving piece's row alone takes its v x B current too."""
        import scipy.sparse   # lazy, as circuit.bordered_system
        columns = []
        diagonal = [scale * conductor.conductance for conductor in self._bordered]
        if self._bordered:
            columns.append(scipy.sparse.csr_matrix(np.stack([-scale * self._restrict(conductor.coupling[self._free])
                                                             for conductor in self._bordered], axis=1)))
        if self._piece_count:
            coupling, conductance = self._piece_operator(scale)
            if self._sc is not None:
                coupling, conductance = coupling + self._piece_tangent[0], conductance + self._piece_tangent[1]
            block = -scale * coupling[self._free]
            columns.append(block if self._reduction is None else self._reduction.prolongation.T @ block)
            diagonal += list(scale * conductance)
        columns = scipy.sparse.hstack(columns, format='csr')
        rows = columns.T
        if self._piece_motion is not None:   # (moving conductors: no solid conductor and no periodic ties beside them)
            rows = rows - self._piece_motion[:, self._free]
        diagonal = scipy.sparse.diags(diagonal)
        return scipy.sparse.bmat([[matrix, columns], [rows, diagonal]], format='csr')

    def _prescribed_load(self, time) -> np.ndarray:
        """Coil, applied-field, voltage-driven conductor (coupling x V(t) / depth) and, applied at infinity, the
        external field's (f(t) int_inner nu0 Q^T B0 dV beside infinite elements, f(t) c int dg/dn v ds beside a BEM
        exterior) loads at `time`."""
        load = np.zeros(self.dofs.n_dofs)
        if self._applied_load is not None:
            load += self.external.factor(time) * self._applied_load
        for coil in self.coils:
            if coil.drive == 'current':
                load += coil.prescribed(time) * coil.load
        for boundary in self.boundaries:
            load += boundary.factor(time) * boundary.load
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                load += conductor.prescribed(time) / self.depth * conductor.coupling
        return load

    def _set_conductors(self, values, history, time, dt, scale, border) -> None:
        """Drive v, voltage v depth and net current G v - coupling . dA/dt (drawn part) of every conductor after the
        step (border: the w = v / scale of the current-driven ones); the per-element drive."""
        rate = scale * values - history / dt
        bordered = {id(conductor): k for k, conductor in enumerate(self._bordered)}
        self._element_drive[...] = 0.0
        for conductor in self.conductors:
            if conductor.drive == 'current':
                drive = scale * float(border[bordered[id(conductor)]])
            else:
                drive = conductor.prescribed(time) / self.depth
            conductor.drive_value = drive
            conductor.voltage = drive * self.depth
            conductor.current = conductor.conductance * drive - float(conductor.coupling @ rate)
            self._element_drive[conductor.mask[self.elements]] = drive
        if self._piece_count:
            self._piece_drive = scale * border[len(self._bordered):]
            inside = np.flatnonzero(self._pieces >= 0)
            self._element_drive[inside] = self._piece_drive[self._pieces[inside]]

    def _seed_rest(self) -> None:
        """Before the first step: B and H at rest (H = -nu B_r in linear magnets; the step energies start from them),
        the pre-magnetised JA state, the core-loss windows from B at rest and the harmonic analysis' rest sample.
        Repeatable (a retaken first step seeds the same values)."""
        start = self.values
        rest = self._constitutive(start)   # hysteretic magnets: H_JA(-B_r) from the remanent state (not accepted)
        self._last_B, self._last_H, self._last_mean_B = rest.flux, rest.field, rest.mean_flux
        self._last_energy = rest.energy
        self._last_layer_energy = rest.layer_energy
        if self._ja_initial is not None:   # pre-magnetised JA elements start from their state (B = mu0 M0, H = 0)
            positions, state = self._hysteretic, self._ja.state
            shift = 0.0 if self._hysteretic_remanence is None else self._hysteretic_remanence
            self._last_B[positions] = (state.B + shift)[:, None, :]
            self._last_H[positions] = state.H[:, None, :]
            self._last_mean_B[positions] = state.B + shift
        if self._core_time is not None:   # the first windows start from B at rest (magnets: not 0)
            self._core_time.reset(self._last_mean_B[self._core_positions])
        if self.harmonics is not None and not self.harmonics.started:
            self.harmonics.add(self.time, np.zeros(self.window.size), self._signals(zero=True))

    def _attempt(self, time, dt, dt_previous, coefficients=None) -> _Step:
        """One step to `time` over dt, solved but not accepted (no committed state changes: hysteresis, magnet caps,
        circuit, conductors, rotor, energies and fields stay): the scheme's coefficients (dt_previous None: backward
        Euler), the held values at `time`, the field's Newton loop at the prescribed rotor angle or inside the angle
        loop of a dynamic rotor (_solve_motion). coefficients: the circuit's StageCoefficients of this step (their c
        must be the field's c0 / dt). Then _accept or _discard; on an exception the coils' circuit currents are back
        at their committed values (FieldNotConverged / CircuitNotConverged: retake shorter)."""
        if self._linear_dirty:
            self._build_linear()
        if self.n_steps == 0:
            self._seed_rest()
        start = self.values.copy()
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, self.time_scheme)
        scale = c0 / dt
        if coefficients is not None and abs(coefficients.c - scale) > 1e-12 * scale:
            raise RuntimeError(f'{self._label()}: the circuit stage (c = {coefficients.c:.9g} 1/s) and the field step '
                               f'(c0 / dt = {scale:.9g} 1/s) use different time schemes')
        history = weight * start
        if weight_previous:
            if self._previous is None or self._dt_previous is None or \
                    abs(self._dt_previous - dt_previous) > 1e-9 * dt_previous:
                raise RuntimeError(f'{self._label()}: a BDF2 step after a previous step of {dt_previous:.9g} s, but '
                                   f'the field history holds {self._dt_previous} s')
            history = history + weight_previous * self._previous
        held = self._held_values(time)
        guess = start.copy()
        if self._sc is not None and self._piece_count and self._previous is not None:   # E of the last step, v with it
            guess += dt / self._dt_previous * (start - self._previous)
        if self.external is not None:
            guess[self.external.dofs] = held[self.external.dofs]
        load = self._prescribed_load(time)
        surface = None
        if self._surfaces is not None:   # D h_A / dt and the impedance branch histories: part of the step's load
            surface_load, surface = self._surfaces.step_load(scale, dt, history, weight, weight_previous)
            load = load + surface_load
        self._step_context = (dt, c0, history, held, coefficients)
        rates = None
        if self._permittivity_mass is not None:   # the rate's history and the step's displacement load
            rates = rate_history(weight, weight_previous, self._committed_rate(), self._previous_rate,
                                 self._label())
            self._displacement_load = displacement_load(self._permittivity_mass, scale, dt, history, rates)
        self._begin_dispersive(scale, dt, weight, weight_previous, history)
        currents = [coil.circuit_current for coil in self.coils]
        if self._sc is not None:   # J_c, n at the step-start B: a one-step lag
            self._sc.set_step(scale, history / dt, self._last_mean_B, time)
        band = self.band
        if self._lift_unit is not None:   # external field at infinity: the layer or BEM exterior reads A - g(time)
            self._trial_lift = self.external.factor(time) * self._lift_unit
        try:
            if band is not None and band.dynamic:
                values, border, evaluation, theta, travel = self._solve_motion(time, dt, scale, history, load, guess)
                speed = (theta - band.theta) / dt if travel is None else travel.speed
            else:
                travel = None
                theta = None if band is None else band.angle(time)
                speed = None if band is None else band.omega
                values, border, evaluation = self._solve_field(time, dt, scale, history, load, theta, guess)
        except Exception:
            self._release_step(currents)
            raise
        return _Step(time, dt, start, history, scale, values, border, evaluation, theta, speed, load, currents,
                     surface, rates, travel)

    def _accept(self, step) -> tuple:
        """Accept an _attempt: commit the hysteresis trial, the circuit (returns its switches flipped at the step end,
        () without a circuit), the conductors, energies, fields and rotor (_finish_step), the magnet caps."""
        if step.evaluation.trial is not None:
            self._ja.accept(step.evaluation.trial)
        flipped = () if self.circuit is None else self.circuit.commit()
        self._set_conductors(step.values, step.history, step.time, step.dt, step.scale, step.border)
        self._finish_step(step.values, step.start, step.history, step.evaluation, step.time, step.dt, step.scale,
                          step.theta, step.speed, step.load, step.surface, step.rates, step.travel)
        self._trial_lift = None   # committed by _finish_step
        self._displacement_load = None
        self._commit_magnets(step.evaluation)
        if self._sc is not None:
            self._sc.clear_step()
        self._end_dispersive()
        for recorder in self.step_recorders:
            recorder.record(self)
        return flipped

    def _discard(self, step) -> None:
        """Drop an _attempt (rejected or retaken): the circuit's pending step, the coils' circuit currents back to the
        committed ones."""
        if self.circuit is not None:
            self.circuit.discard()
        self._release_step(step.currents)

    def _release_step(self, currents) -> None:
        """End an attempt that is not accepted: the step context of the superconductors, the coils' circuit
        currents."""
        self._trial_lift = None
        self._displacement_load = None
        if self._sc is not None:
            self._sc.clear_step()
        self._end_dispersive()
        for coil, current in zip(self.coils, currents):
            coil.circuit_current = current

    def _base_residual(self, evaluation, values, scale, mass_history, load) -> np.ndarray:
        """R0 = F(A) + scale M A - M history / dt - prescribed loads (n_dofs): the residual without the bordered
        conductors, the circuit currents and the band (affine terms the Newton update solves exactly). The surface
        terms' force at A joins it (their history load is in `load`), and the moving conductors' (C + K_upwind) A. With
        the displacement current M A gains scale M_eps A and mass_history the step's displacement load
        (_mass_term, _mass_history)."""
        residual = evaluation.force + self._mass_term(values, scale) - mass_history - load
        if evaluation.current_force is not None:
            residual += evaluation.current_force
        if self._surfaces is not None:
            residual += self._surfaces.apply(values, scale)
        if self._motion_parts:
            residual += sum(self._motion_force(values))
        return residual

    def _residual_norm(self, evaluation, values, border, scale, mass_history, load, border_rhs, band_matrix):
        """(norm, rounding floor) of the step residual over the free rows and the conductor rows: R0 minus the
        bordered conductors' scale w coupling and the circuit coils' frozen current x load, plus the band block. The
        floor is FIELD_ROUNDING x the sizes of the terms that cancel: force, eddy mass terms, loads, conductor rows, and
        on Jiles-Atherton elements B / mu0 and M (largest |B| now or accepted, x int |curl phi|): where the drive passes
        0, B and M stay large while loads and forces vanish."""
        mass_term = self._mass_term(values, scale)
        residual = evaluation.force + mass_term - mass_history - load   # R0 (_base_residual)
        current_size = 0.0
        if evaluation.current_force is not None:
            residual += evaluation.current_force
            current_size = float(np.linalg.norm(evaluation.current_force[self._free]))
        if self._surfaces is not None:   # the surface terms (their size joins the floor)
            surface_force = self._surfaces.apply(values, scale)
            residual += surface_force
            current_size += float(np.linalg.norm(surface_force[self._free]))
        if self._motion_parts:   # the moving conductors' (C + K_upwind) A (its size joins the floor)
            motion_force = sum(self._motion_force(values))
            residual += motion_force
            current_size += float(np.linalg.norm(motion_force[self._free]))
        for k, conductor in enumerate(self._bordered):
            residual -= scale * border[k] * conductor.coupling
        if self._piece_count:
            pieces = border[len(self._bordered):]
            coupling, conductance = self._piece_operator(scale)
            residual -= scale * (coupling @ pieces)
        for coil in self.coils:
            if coil.drive == 'circuit':
                residual -= float(np.real(coil.circuit_current)) * coil.load
        if band_matrix is not None:
            residual += band_matrix @ values
        free = self._free
        rows = self._restrict(residual[free])
        conductor_rows = np.array([scale * (conductor.conductance * border[k] - float(conductor.coupling @ values))
                                   - border_rhs[k] for k, conductor in enumerate(self._bordered)])
        if self._piece_count:
            piece_rows = (scale * conductance * pieces - self._piece_source(values, scale)
                          - border_rhs[len(self._bordered):])
            if self._sc is not None:
                piece_rows += self._sc.piece_currents(evaluation.superconductor[1])
            conductor_rows = np.concatenate((conductor_rows, piece_rows))
        norm = math.sqrt(float(rows @ rows) + float(conductor_rows @ conductor_rows))
        ja_field = 0.0
        if self._hysteretic.size:
            positions = self._hysteretic
            ja_field = math.sqrt(max(float(np.einsum('hc,hc->h', flux, flux).max())
                                     for flux in (evaluation.mean_flux[positions], self._last_mean_B[positions]))) / MU0
        floor = FIELD_ROUNDING * (float(np.linalg.norm(evaluation.force[free])) + float(np.linalg.norm(mass_term[free]))
                                  + float(np.linalg.norm(mass_history[free])) + float(np.linalg.norm(load[free]))
                                  + float(np.linalg.norm(border_rhs)) + ja_field * self._hysteretic_curl_norm
                                  + current_size)
        return norm, floor

    def _border_load(self, time, dt, history) -> np.ndarray:
        """Right-hand side I - coupling . history / dt of the current-driven conductors' rows and the pieces' (I = 0,
        their metal; their sheets and walls: TransientSurfaces.step_load)."""
        rows = np.array([conductor.prescribed(time) - float(conductor.coupling @ history) / dt
                         for conductor in self._bordered])
        if not self._piece_count:
            return rows
        pieces = -(self._piece_coupling.T @ history) / dt
        if self._surfaces is not None and self._surfaces.n_pieces:
            pieces -= self._surfaces.piece_load
        return np.concatenate((rows, pieces))

    def _settled(self, values, border, scale, border_rhs) -> tuple:
        """(border, _Evaluation) at nodal A with the pieces' v moved to where their net current is 0 (with a power law
        SuperconductorTerms.settle): Newton and its line search then run on A alone, as steady as without them."""
        if self._piece_count:
            first = len(self._bordered)
            conductance = self._piece_operator(scale)[1]
            source = self._piece_source(values, scale) + border_rhs[first:]
            drive = source / conductance if self._sc is None else self._sc.settle(
                values, scale * border[first:], conductance, source)
            border = np.concatenate((border[:first], drive / scale))
        return border, self._constitutive(values, border=border)

    def _piece_load(self, evaluation, free_values, border, scale) -> tuple:
        """(free rows, piece rows) the Newton right-hand side gains from the power law in the pieces' columns and rows:
        tangent x iterate - what the residual holds of them (the metal's part is affine and cancels)."""
        coupling, conductance = self._piece_tangent
        pieces = border[len(self._bordered):]
        return (-scale * self._restrict((coupling @ pieces)[self._free]),
                scale * (conductance * pieces - coupling.T @ free_values)
                - self._sc.piece_currents(evaluation.superconductor[1]))

    def _operator_solution(self, rhs, time, dt) -> np.ndarray:
        """Solution of the current operator, the external circuit's coil currents included (the step's circuit
        stage coefficients; CircuitNotConverged when the circuit's Newton fails)."""
        if self.circuit is None:
            return self.circuit_solve(rhs)
        return self.circuit.solve_transient(self, None, rhs, time, dt, coefficients=self._step_context[4])

    def _circuit_currents(self) -> np.ndarray:
        """Real circuit currents of the circuit-driven coils (empty without)."""
        return np.array([float(np.real(coil.circuit_current)) for coil in self.coils if coil.drive == 'circuit'])

    def _currents_settled(self, before, after) -> bool:
        """The circuit currents changed by <= the Newton tolerance relative to their size (+ the circuit's current
        tolerance) over one coupled solve."""
        if not after.size:
            return True
        size = max(float(np.abs(after).max()), float(np.abs(before).max()))
        return float(np.abs(after - before).max()) <= self.tolerance * size + CIRCUIT_CURRENT_ATOL

    def _linear_load(self, time, dt, scale, history, load, guess) -> np.ndarray:
        """Right-hand side of a linear model's step (the free rows, then the conductor rows), the held values of `guess`
        moved to it; it does not depend on the rotor angle (no band circle dof is held but at A = 0: _bind_held)."""
        rows = self._mass_history(history, dt) + load + self._remanent_load
        if self._trial_lift is not None:   # the layer force K_layer (A - g): its lift part moves to the right side
            rows = rows + self._layer_matrix @ self._trial_lift
        if self._dispersive_load is not None:   # the history part of the dispersive laws (nonlinear: in the force)
            rows = rows + self._dispersive_load
        held_values = guess.copy()
        held_values[self._free] = 0.0
        if held_values.any():
            rows -= self._assembled_operator(None, scale) @ held_values
        return np.concatenate((self._restrict(rows[self._free]), self._border_load(time, dt, history)))

    def _set_linear_operator(self, scale, theta) -> None:
        """A linear model's operator at c0 / dt = scale and rotor angle theta, rebuilt only when either changed (scale
        by its rounded key, operator_cache.scale_key). Without a moving band beside a circuit on a host back end
        (_caches_operators) the last OPERATOR_CACHE_SIZE operators are kept with their factors (LRU keyed by the
        scale, the circuit's port responses keyed alike): a recurring dt (the adaptive ladder time_step / 2^k, the
        fixed step after a landing) reuses its factorisation."""
        self._newton_iterations += 1
        key = (scale_key(scale), theta)
        if self._operator_key == key:
            return
        caching = self._caches_operators()
        if caching:
            entry = self._operator_cache.get(key[0])
            if entry is not None:
                self._fem_operator, self._matrix_free, self._factor, self._operator_revision = entry
                self.circuit.operator_changed(key[0])
                self._operator_key = key
                return
            self._operator_cache.make_room()
            self._factor = RecycledFactor(self.host_solver, real=True, symmetric=not self._motion_parts,
                                          reuse_tolerance=RECYCLE_RTOL)
        self._system_operator(None, scale, theta, key=key[0] if caching else None)
        if caching:
            self._operator_cache.put(key[0], _CachedOperator(self._fem_operator, self._matrix_free, self._factor,
                                                             self._operator_revision))
        self._operator_key = key

    def _caches_operators(self) -> bool:
        """Whether _set_linear_operator keeps several operators: a linear model (one factor per c0 / dt) without a
        moving band (its operator turns with theta; the condensed band keeps its own factor) beside an external
        circuit (sub-steps of several dt) on a host back end (cuDSS keeps one factor on its plan: device memory)."""
        return (self.circuit is not None and not self._nonlinear and self.band is None
                and self.host_solver.back_end not in CUDSS_BACK_ENDS)

    def _nodal_values(self, solution, guess) -> np.ndarray:
        """Nodal A of a solution vector, the held values from `guess`."""
        values = guess.copy()
        values[self._free] = self._prolong(np.real(solution[:self._n_unknowns]))
        return values

    def _linear_state(self, solution, guess) -> tuple:
        """(nodal A, border w, _Evaluation at A) of a linear model's solution vector."""
        values = self._nodal_values(solution, guess)
        return values, np.real(solution[self._n_unknowns:]), self._constitutive(values)

    def _solve_field(self, time, dt, scale, history, load, theta, guess) -> tuple:
        """(nodal A, border w of the current-driven conductors, _Evaluation at A) of the step to `time` with the band
        at rotor angle theta: Newton from `guess` (held values set) on the tangent of the nonlinear elements, a full
        step when it lowers the residual norm enough, else halved (RESIDUAL_DECREASE, down to MIN_STEP: then
        RuntimeError); converged when a full step changes A by <= the tolerance relative to |A|, or when the iterate's
        residual is at its rounding floor (_residual_norm), and with an external circuit the coil currents of the
        coupled solve changed by <= the tolerance too (_currents_settled). A linear model: one solve.
        FieldNotConverged when the line search or the loop fails."""
        if not self._nonlinear:
            self._set_linear_operator(scale, theta)   # first: a kept operator brings its assembled K + s M
            rhs = self._linear_load(time, dt, scale, history, load, guess)
            return self._linear_state(self._operator_solution(rhs, time, dt), guess)
        values = guess.copy()
        border = np.zeros(self._border_size)
        if self._piece_drive is not None and self._piece_drive.size == self._piece_count:
            border[len(self._bordered):] = self._piece_drive / scale
        free = self._free
        mass_history = self._mass_history(history, dt)
        border_rhs = self._border_load(time, dt, history)
        border, evaluation = self._settled(values, border, scale, border_rhs)
        band_matrix = None
        change = math.inf
        for _ in range(self.max_iterations):
            self._newton_iterations += 1
            self._system_operator(evaluation, scale, theta)
            free_values = np.zeros_like(values)
            free_values[free] = values[free]
            # J A_free - R0 on the free rows: the held values' coupling moves to the right-hand side; the conductor,
            # circuit and band terms are affine and cancel (no band circle dof is held: _bind_held)
            rhs = self._restrict((self._fem_operator[1] @ free_values
                                  - self._base_residual(evaluation, values, scale, mass_history, load))[free])
            if self._border_size:
                rhs = np.concatenate((rhs, border_rhs))
            if self._piece_count and self._sc is not None:
                field_rows, piece_rows = self._piece_load(evaluation, free_values, border, scale)
                rhs[:field_rows.size] += field_rows
                rhs[-self._piece_count:] += piece_rows
            currents = self._circuit_currents()
            solution = self._operator_solution(rhs, time, dt)
            settled = self._currents_settled(currents, self._circuit_currents())
            proposal = self._nodal_values(solution, values)
            proposal_border = np.real(solution[self._n_unknowns:])
            proposal_border, candidate = self._settled(proposal, proposal_border, scale, border_rhs)
            change = float(np.linalg.norm(proposal - values)) / max(float(np.linalg.norm(proposal)),
                                                                    float(np.linalg.norm(values)), 1e-300)
            if change <= self.tolerance and settled:
                return proposal, proposal_border, candidate
            if band_matrix is None and self.band is not None:
                band_matrix = self.band.matrix(theta)
            # at the circuit currents of this solve: they stay frozen through the search
            current_norm, current_floor = self._residual_norm(evaluation, values, border, scale, mass_history, load,
                                                              border_rhs, band_matrix)
            if current_norm <= current_floor and settled:   # solved to round-off: the full step is round-off too
                return proposal, proposal_border, candidate   # (|A| ~ 0 at a drive zero keeps the A change near 1)
            step = 1.0
            trial_values, trial_border = proposal, proposal_border
            while True:
                trial_norm, floor = self._residual_norm(candidate, trial_values, trial_border, scale, mass_history,
                                                        load, border_rhs, band_matrix)
                if trial_norm <= (1.0 - RESIDUAL_DECREASE * step) * current_norm + floor or step <= MIN_STEP:
                    break
                step *= 0.5
                self._line_search_steps += 1
                trial_values = values + step * (proposal - values)
                trial_border = border + step * (proposal_border - border)
                trial_border, candidate = self._settled(trial_values, trial_border, scale, border_rhs)
            if trial_norm > current_norm + floor:
                raise FieldNotConverged(f'{self._label()}: the residual line search of the step to t = {time:.6g} s '
                                        f'found no decrease down to step {MIN_STEP:g} (residual norm '
                                        f'{current_norm:.3g} -> {trial_norm:.3g}); use a smaller time_step')
            values, border, evaluation = trial_values, trial_border, candidate
        raise FieldNotConverged(f'{self._label()}: the Newton loop of the step to t = {time:.6g} s did not converge in '
                                f'{self.max_iterations} iterations (last relative change {change:.3g}); use a smaller '
                                'time_step or raise nonlinear_max_iterations')

    def _solve_motion(self, time, dt, scale, history, load, guess) -> tuple:
        """(A, border, _Evaluation, theta_n+1, None) of a dynamic rotor's step: the field (implicit in A, every
        electrical time constant included) and backward-Euler mechanics J (omega - omega_n) / dt = T_em(A,
        theta) - T_load - b omega, theta = theta_n + dt omega, coupled by a secant iteration on the scalar angle
        residual r(theta) = theta_n + dt omega(T_em(theta)) - theta (first a fixed-point step from the predictor theta_n
        + dt omega_n). Each iterate solves the field at its angle, so the accepted state is consistent (field at
        theta_n+1, speed = (theta_n+1 - theta_n) / dt) to the angle tolerance. Why the secant: the plain fixed point
        contracts only while
        dt^2 |dT/dtheta| < J_eff (a stiff magnetic spring, or eddy-current damping c with dt c / J > 1, diverges); the
        secant converges superlinearly on the smooth scalar r without the field Jacobian's extra solves. A linear
        model takes its torque from the condensed band when it has one (no circuit: the right-hand side holds for every
        angle) and forms the field of the accepted angle only. Non-convergence raises FieldNotConverged. With stops or a
        return spring theta(T_em) is band_travel's motion of the step (its TravelStep the last entry): the predictor is
        cut to the stops and the secant kept in the bracket they give (PositionBracket); a mover held by a stop, or
        landing on it without bounce, takes one solve."""
        band = self.band
        theta_n = band.theta
        theta = theta_n + dt * band.speed
        travel = None
        if band.travel is not None:
            theta = band.travel.clip(theta)
            bracket = PositionBracket(band.travel)
        values = guess
        previous = None
        linear_load = None if self._nonlinear else self._linear_load(time, dt, scale, history, load, guess)
        for _ in range(band.max_iterations):
            band.motion_iterations += 1
            solution = None
            if linear_load is None:
                values, border, evaluation = self._solve_field(time, dt, scale, history, load, theta, values)
                torque = band.torque_of(values, theta, self.depth)
            else:
                self._set_linear_operator(scale, theta)
                if self._condensed is not None and self.circuit is None:
                    torque = self._condensed.torque(linear_load, self.depth)
                else:
                    solution = self._operator_solution(linear_load, time, dt)
                    torque = band.torque_of(self._nodal_values(solution, guess), theta, self.depth)
            if band.travel is None:
                residual = theta_n + dt * band.speed_after(time, dt, torque) - theta
            else:
                travel = band.travel_after(time, dt, torque)
                residual = travel.theta - theta
            if abs(residual) <= band.angle_tolerance:
                if linear_load is not None:
                    if solution is None:
                        solution = self._operator_solution(linear_load, time, dt)
                    values, border, evaluation = self._linear_state(solution, guess)
                return values, border, evaluation, theta, travel
            slope = 0.0
            if previous is not None and theta != previous[0]:
                slope = (residual - previous[1]) / (theta - previous[0])
            proposal = theta - residual / slope if slope else theta + residual   # secant, else a fixed-point step
            previous = (theta, residual)
            theta = proposal if travel is None else bracket.next(theta, residual, proposal)
        raise FieldNotConverged(f"{self._label()}: the {band.motion_name} of moving band '{band.name}' at t = "
                                f'{time:.6g} s did not converge in {band.max_iterations} field solves (last residual '
                                f'{band.residual_text(residual)}); use a smaller time_step or a larger tolerance')

    def _finish_step(self, values, start, history, evaluation, time, dt, scale, theta, speed, load, surface=None,
                     rates=None, travel=None):
        """Energies, coil values, element fields, B-H loops, rotor, core-loss and harmonic windows of an accepted
        step. Bookkeeping per depth (x depth into _energies; scalars x the window mirror factor), exact for either
        scheme up to the solve residual: dA . R(A_n+1) vanishes on the free rows, so input = sum I dA . load (coils) +
        applied-field load . dA + dt sum v I (solid conductors) + dA_held . R_held (the work of the time-dependent held
        potential of an external field) equals the right-point field work sum H_n+1 . dB dV + dA . K_band A_n+1 + dt x
        the ohmic loss + the scheme remainder (dA - dt dA/dt) . (M dA/dt - sum v coupling) (0 for backward Euler),
        split into the stored energy change (exact int H dB of the single-valued elements, the band energy at the new
        angle), hysteresis_energy (trapezoid int H . dB of the hysteretic elements), the rotor work at frozen flux
        E_band(A_n, theta_n) - E_band(A_n, theta_n+1), eddy_energy and the algorithmic dissipation (the rest: (1/2) dH
        . dB dV of the backward-Euler step, (1/2) dA . K_band dA, the scheme remainder). Thin layers, gaps and
        impedance boundaries (TransientSurfaces.accept; `surface` their step's branch histories): their work dA .
        force splits into the stored change (magnetic_energy), dt x their loss rate (surface_loss_energy) and the rest
        (numerical_dissipation); their loss joins the heat-port window beside their edges. Laminated cores and litz
        windings (DispersiveRegion.accept: their branch states): their stored energy is in the element energies, dt x
        their loss rate moves from the dissipation to homogenized_loss_energy (the rest, the backward-Euler (1/2)
        sum dz^2 / r, stays numerical) and into q_eddy / the heat window; a litz coil's voltage takes its skin ladder's
        R (gain I - u) (SkinLadder.accept). An infinite-element layer (its force K_layer r in evaluation.force, r = A -
        g, g the lift of an external field beside it, else A): its energy 1/2 r . K_layer r joins the stored change,
        (1/2) dr . K_layer dr stays numerical; beside an external field the input gains f(t) applied . dA (the load of
        the modelled region) - dg . K_layer r_n+1, which the right-point work loses (dA . K_layer r = dr . K_layer r +
        dg . K_layer r), and the committed lift moves to g(t_n+1); a BEM exterior enters all of it alike (c D' for
        K_layer, the edge flux of g as the applied load). Moving conductors: dA . C A = dt (their motional
        loss + mechanical power) + (dA - dt dA/dt) . C A (the BDF2 remainder), the streamline work dA . K_upwind A is
        dissipation. Displacement current (`rates`: the step's rate history): its work dA . M_eps d2A/dt2 splits into
        the change of the electric energy (1/2) R . M_eps R (electric_energy, R = dA/dt) and the rest (numerical
        dissipation); J_z gains -eps d2A/dt2 (q_eddy stays ohmic); R_n+1 and R_n are committed."""
        depth = self.depth
        rate = scale * values - history / dt
        change = values - start
        B, H = evaluation.flux, evaluation.field
        supplied = dt * sum(conductor.drive_value * conductor.current for conductor in self.conductors)
        for boundary in self.boundaries:
            supplied += boundary.factor(time) * float(boundary.load @ change)
        mass_rate = self._mass @ rate
        loss = float(rate @ mass_rate)   # int sigma (g v - dA/dt)^2 dV per depth
        displacement = None   # M_eps d2A/dt2 (n_dofs) with the displacement current
        if self._permittivity_mass is not None:
            step_acceleration = acceleration(rate, scale, dt, rates)
            displacement = self._permittivity_mass @ step_acceleration
            electric_change = (electric_energy(self._permittivity_mass, rate)
                               - electric_energy(self._permittivity_mass, self._committed_rate()))
            self._energies['electric_energy'] += depth * electric_change
        drive_load = np.zeros(self.dofs.n_dofs)
        for conductor in self.conductors:
            loss += conductor.drive_value * (conductor.conductance * conductor.drive_value
                                             - 2.0 * float(conductor.coupling @ rate))
            drive_load += conductor.drive_value * conductor.coupling
        if self._piece_count:   # their metal (the power law's E holds v); they supply nothing: net current 0
            drive = self._piece_drive
            loss += float(drive @ (self._piece_conductance * drive - 2.0 * (self._piece_coupling.T @ rate)))
            drive_load += self._piece_coupling @ drive
        remainder = float((change - dt * rate) @ (mass_rate - drive_load)) if self.time_scheme != 'backward_euler' \
            else 0.0
        motion = None
        if self._motion_parts:   # J = sigma (e - dA/dt + v) there (v of an isolated piece); motion2d header
            coupling_force, upwind_force = self._motion_force(values)
            lab_fields = [self._lab_field(part, rate) for part in self._motion_parts]
            motion = record_outputs(self._motion_parts, values, lab_fields, self.axisymmetric, depth)
            for part, field_E, (current, _) in zip(self._motion_parts, lab_fields, motion):
                # the motional part of the loss: int J^2 / sigma - sigma (dA/dt)^2 dV on C's rule (exact: dt rate . C A
                # = dt (this + the power), so eddy + mechanical energy close the balance)
                loss += float(np.einsum('mq,mq->', part.block.weights, current * current / part.sigma[:, None]
                                        - part.sigma[:, None] * field_E * field_E))
            power = sum(region.power for region in self.moving) / depth   # int v . (J x B) dV per depth
            for region in self.moving:
                region.work += dt * region.power
            self._energies['mechanical_power'] = depth * power
            self._energies['mechanical_energy'] += depth * dt * power
            if self.time_scheme != 'backward_euler':
                remainder += float((change - dt * rate) @ coupling_force)
            remainder += float(change @ upwind_force)   # the streamline term's work: numerical dissipation
        if self._still_parts:   # still moving regions: loss, force, torque of J = -sigma dA/dt (power 0; in loss above)
            record_outputs(self._still_parts, values, [self._lab_field(part, rate) for part in self._still_parts],
                           self.axisymmetric, depth)
        superconductor = evaluation.superconductor
        if superconductor is not None:   # int J . E dV (per depth) into the eddy loss; the scheme remainder exact
            sc_current, sc_density, sc_totals = self._sc.element_values(superconductor[0], superconductor[1])
            loss += sum(sc_totals)
            remainder += float(change @ evaluation.current_force) - dt * sum(sc_totals)
            for region, total in zip(self.superconductors, sc_totals):
                region.record(time, depth * total, depth * dt * total)
        if self.external is not None:   # dA_held . R_held of the full residual (held rows only)
            ids = self.external.dofs
            residual = evaluation.force[ids] + mass_rate[ids] - load[ids]
            if displacement is not None:
                residual += displacement[ids]
            if evaluation.current_force is not None:
                residual += evaluation.current_force[ids]
            if self._surfaces is not None:
                residual += self._surfaces.apply(values, scale)[ids]
            if motion is not None:
                residual += (coupling_force + upwind_force)[ids]
            for conductor in self._bordered:
                residual -= conductor.drive_value * conductor.coupling[ids]
            for coil in self.coils:
                if coil.drive == 'circuit':
                    residual -= float(np.real(coil.circuit_current)) * coil.load[ids]
            supplied += float(change[ids] @ residual)
        step_flux = B - self._last_B
        point_work = 0.5 * np.einsum('wq,wqc,wqc->w', self._weights, H + self._last_H, step_flux)   # trapezoid
        right_work = float(change @ evaluation.force)   # sum H_n+1 . dB dV
        positions = self._hysteretic
        hysteresis_work = float(point_work[positions].sum())
        stored_change = float(evaluation.energy.sum() - self._last_energy.sum())
        lift = self._trial_lift
        if self._layer_matrix is not None:   # linear air: its energy 1/2 r . K_layer r (r = A - g beside a field)
            stored_change += evaluation.layer_energy - self._last_layer_energy
            if lift is not None:   # dA . K_layer r = dr . K_layer r (right-point work) + dg . K_layer r (input)
                lift_work = float((lift - self._layer_lift) @ (self._layer_matrix @ self._layer_values(values, lift)))
                right_work -= lift_work
                supplied += self.external.factor(time) * float(self._applied_load @ change) - lift_work
        dissipation = right_work - stored_change - hysteresis_work + remainder
        if displacement is not None:   # dA . M_eps d2A/dt2 = the electric energy change + the scheme's dissipation
            dissipation += float(change @ displacement) - electric_change
        if self.band is not None:
            band_energy = depth * self.band.energy_of(values, theta)
            frozen = depth * self.band.energy_of(start, theta)
            self.band.mechanical_work += self.window_mirror_factor * (self._band_energy - frozen)   # whole machine
            stored_change += (band_energy - self._band_energy) / depth
            dissipation += self.band.energy_of(change, theta)
            self._band_energy = band_energy
        surface_heat = None
        if self._surfaces is not None:
            surface_work, surface_stored, surface_power, surface_heat = self._surfaces.accept(
                values, start, history, scale, dt, surface, self.window.size, self._piece_drive)
            stored_change += surface_stored
            dissipation += surface_work - surface_stored - dt * surface_power
            self._energies['surface_loss_energy'] += depth * dt * surface_power
        homogenized_density = None
        if self._dispersive:
            homogenized_density = np.zeros(self.elements.size)   # W/m^3 of the step per FEM element
            homogenized = 0.0
            for region, (states, region_loss) in zip(self._dispersive, evaluation.dispersive):
                total = float(region_loss.sum())
                region.accept(states, total, dt)
                homogenized += total
                homogenized_density[region.positions] += region_loss / self._measure[region.positions]
            dissipation -= dt * homogenized
            self._energies['homogenized_loss_energy'] += depth * dt * homogenized
        self._energies['hysteresis_energy'] += depth * hysteresis_work
        self._energies['magnetic_energy'] += depth * stored_change
        self._energies['numerical_dissipation'] += depth * dissipation
        self._energies['eddy_energy'] += depth * loss * dt
        self._energies['eddy_loss'] = depth * loss
        for coil in self.coils:
            current = coil.prescribed(time) if coil.drive == 'current' else float(np.real(coil.circuit_current))
            if coil.skin is None:
                resistive = coil.resistance * current
            else:
                resistive = coil.skin.voltage(current)
                coil.skin.accept(current)
            coil.voltage = resistive + depth * float(coil.load @ rate)
            coil.current, coil.flux_linkage = current, depth * float(coil.load @ values)
            coil.heat += dt * coil.loss
            supplied += current * float(coil.load @ change)
        losses = sum(coil.loss for coil in self.coils)   # drawn windings [W]
        self._energies['winding_loss'] = losses
        self._energies['winding_energy'] += dt * losses
        self._energies['input_energy'] += depth * supplied
        fields = self._element_values
        count = self.window.size
        elements = self.elements
        density = np.zeros(count)
        for coil in self.coils:
            density[coil.winding] += coil.direction * coil.turns * coil.current / coil.area
        drive = self._element_drive   # v of the solid conductors (0 elsewhere)
        local_rate = rate[self._local_dofs]
        mean_rate = np.einsum('wn,wn->w', self._basis, local_rate) / self._measure
        density[elements] += self._sigma_eddy * (self._mean_drive * drive - mean_rate)
        if displacement is not None:   # the displacement current density -eps d2A/dt2 (element mean)
            density[elements] -= self._permittivity * np.einsum('wn,wn->w', self._basis,
                                                                step_acceleration[self._local_dofs]) / self._measure
        q_eddy = np.zeros(count)
        if self.axisymmetric:   # the rule of the mass and coupling: sum q_eddy V = the loss above
            gap = drive[:, None] * self._drive_points - local_rate @ self._basis_values.T
            q_eddy[elements] = self._sigma_eddy * np.einsum('wq,wq->w', self._weights, gap * gap) / self._measure
        else:   # exact P1 mean of sigma (v - sum r_i phi_i)^2: int (sum r_i phi_i)^2 = A (sum r_i^2 + (sum r_i)^2) / 12
            rate_sum = local_rate.sum(axis=1)
            q_eddy[elements] = self._sigma_eddy * ((np.einsum('wi,wi->w', local_rate, local_rate) + rate_sum ** 2)
                                                   / 12.0 - 2.0 * drive * rate_sum / 3.0 + drive ** 2)
        if motion is not None:   # moving conductors: J^2 / sigma of the full J and its motional part sigma e (C's rule)
            for part, rows, (current, emf) in zip(self._motion_parts, self._motion_rows, motion):
                weights, measure = part.block.weights, self._measure[rows]
                q_eddy[elements[rows]] = np.einsum('mq,mq->m', weights, current * current) / (part.sigma * measure)
                density[elements[rows]] += np.einsum('mq,mq->m', weights, emf) * part.sigma / measure
        mean_B, mean_H = evaluation.mean_flux, evaluation.mean_field
        previous_w = fields['w_hyst'][elements]
        for name, value in (('B_x', mean_B[:, 0]), ('B_y', mean_B[:, 1]), ('B_abs', np.hypot(mean_B[:, 0],
                                                                                              mean_B[:, 1])),
                            ('H_x', mean_H[:, 0]), ('H_y', mean_H[:, 1])):
            fields[name] = np.zeros(count)
            fields[name][elements] = value
        if superconductor is not None:
            sc_elements = elements[self._sc.positions]
            density[sc_elements] += sc_current
            q_eddy[sc_elements] += sc_density
        if homogenized_density is not None:
            q_eddy[elements] += homogenized_density
        fields['J_z'] = density
        fields['q_eddy'] = q_eddy
        self._add_loose(density, [] if self._surfaces is None else [term.current for term in self._surfaces.terms],
                        [coil.turns * coil.current for coil in self.coils]
                        + [conductor.current for conductor in self.conductors])
        w_hyst = np.zeros(count)
        w_hyst[elements] = previous_w + point_work / self._measure
        fields['w_hyst'] = w_hyst
        self._loss_energy[elements] += dt * q_eddy[elements]
        hysteretic = elements[positions]
        self._loss_energy[hysteretic] += point_work[positions] / self._measure[positions]
        if surface_heat is not None:   # the surface loss per element (per depth) over the element's measure
            heated = np.flatnonzero(surface_heat)
            self._loss_energy[heated] += dt * surface_heat[heated] / self._mesh_measure[heated]
        self._loss_time += dt
        if self._core_time is not None:
            core_positions = self._core_positions
            self._core_time.accept(mean_B[core_positions], self._last_mean_B[core_positions], dt,
                                   self._measure[core_positions] * depth * self.window_mirror_factor)
            q_core = np.zeros(count)
            q_core[elements[core_positions]] = self._core_time.total_density
            fields['q_core'] = q_core
        if self.band is not None:
            self.band.commit(time, dt, theta, speed, self.band.torque_of(values, theta, self.depth), travel)
            inside = self._band_elements
            flux_x, flux_y = self.band.flux(values, theta)   # at the band centroids (_bind_band)
            for name, value in (('B_x', flux_x), ('B_y', flux_y), ('B_abs', np.hypot(flux_x, flux_y)),
                                ('H_x', flux_x / MU0), ('H_y', flux_y / MU0)):
                fields[name][inside] = value
        self._last_B, self._last_H, self._last_mean_B = B, H, mean_B
        self._last_energy = evaluation.energy
        self._last_layer_energy = evaluation.layer_energy
        if lift is not None:
            self._layer_lift = lift
        self._previous, self._dt_previous = start, dt
        if displacement is not None:
            self._previous_rate, self._rate = self._committed_rate(), rate
        self.values = values
        self.time = time
        self.n_steps += 1
        self.warn_net_current(density)
        for loop in self.bh_loops:
            position = int(np.searchsorted(elements, loop.element))
            loop.H.append(float(mean_H[position, loop.axis]))
            loop.B.append(float(mean_B[position, loop.axis]))
            loop.times.append(time)
        if self.harmonics is not None:
            self.harmonics.add(time, self._harmonic_field(), self._signals())
        xp = self.xp
        for name in TRANSIENT_FIELD_NAMES:
            self._state[name][...] = xp.asarray(fields[name], dtype=DTYPE)

    def _probe_value(self, component, element, reference) -> float:
        if component == 'A_z':
            value, _ = lagrange_at(self.dofs, self.values, np.array([element]), reference[None, None, :])
            return float(value[0, 0])
        return float(self._element_values[component][element])

    def _record_probes(self, time) -> None:
        for probe, element, reference, _ in self.probes:
            probe.record_value(np.float32(self._probe_value(probe.field_component, element, reference)), time, True)
