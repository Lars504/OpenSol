"""magnetic_fields_h_transient (MagneticHTransientFEMPhysics): the 2D H formulation of time-domain magnetics on a
triangle mesh, planar or axisymmetric (r, z), for superconductors (E-J power law) and conductors carrying prescribed
transport currents.

Unknowns: the in-plane H = (H_x, H_y) (axisymmetric (H_r, H_z), x = r, y = z) on lowest-order Nedelec (Whitney) edges of
the window triangles, one circulation h_e per edge (fem.dofs.nedelec_dofs degree 1, along the lower -> higher node);
the out-of-plane current is constant per element, J_K = sum_k c_k h_k with c_k = sigma s_k / |K| (s_k the mesh
edge_signs, ccw; sigma = +1 planar: J_z = curl_z H, sigma = -1 axisymmetric: J_phi = dH_r/dz - dH_z/dr, since e_phi =
-(e_r x e_z) with x = r, y = z). Equation: mu dH/dt + curl(E(J)) = 0 with E = rho(J) J per element: superconductors
E = E_c (|J| / J_c)^n sign(J) (Kim J_c(B) = J_c0 / (1 + |B| / B_0) at the element-mean B of the step start: one step
lag), normal conductors E = J / sigma_dc (the sigma_dc_xx array is the out-of-plane conductivity), every other
element (air, iron, insulators) E = rho_air J with the air_resistivity setting (default 1 Ohm m: the usual floor; its
eddy time mu0 L^2 / rho_air is far below any step, and it keeps the curl-curl term definite, so the factor is SPD).
mu = mu0 mu_dc_xx / mu_dc_yy (linear, diagonal) in the Whitney mass; saturating elements (saturation_polarization > 0
with mu_dc > 1, isotropic, or a bh_curve: add_bh_curve) follow B = mu(|H|) H (h_saturation.SaturableMass: the
co-energy term (1 / dt) sum_q w_q [c0 W(H_q) - B_hist . H_q] at the points of a rule exact for their Whitney mass,
planar degree 2, axisymmetric degree 3 with r in the weights), out of M. The BDF history is that of B, not H: the
committed flux functional b (h_common), so a permeability changed between steps (heat_T, t) conserves B and its H
dmu/dt induces E.
Linear permanent magnets (remanence_x / _y: B = mu0 mu_dc H + B_r) act through the flux functional b and the state the
run starts from: h_common (static start, ramp, energies). Elements with ja_ms > 0 follow the Jiles-Atherton law driven
by H (h_hysteresis.HystereticMass, at the same points, in place of mu_dc; joined with the saturating ones in
_saturable): every evaluation of a step integrates from the accepted state, which only _accept moves on; the h of the
step solves the same residual equation, whose line search and energies that module states. Its loss is the scalar
hysteresis_energy (loss_energy and q_loss stay E . J), part of the heat port. Anisotropic saturation and the nonlinear
magnet law are not modelled (J_s with differing mu_dc axes raises; the type has no magnet_* properties). The external
field is held as H_t whatever the material on the face, so a saturable element there is well defined (its B is B(H), not
the B0 of the feature). Element weights w_K: planar |K| (per depth: x thickness in the scalars), axisymmetric int r dA =
r_c |K| per radian (x 2 pi): the r-weighted Whitney mass (exact cubic moments of the barycentrics), the curl term w_K E
c and tangent w_K dE/dJ c c^T, so the r weights live in the element blocks and a step costs the same as planar. The axis
x_lo (r = 0) is natural: its edges (H_z) stay free, the boundary term vanishes with r, and H_r on the axis needs no
condition (its r-weighted energy vanishes there).

Per step (backward Euler, or variable BDF2 dH/dt ~ (c0 h - hist) / dt, core.time_stepping) the field minimises the
convex Phi(h) = (c0 / 2 dt) h^T M h - h^T b_hist / dt + Phi_mag(h) + sum_K w_K U(J_K) (U' = E) over the free edges
(Phi_mag: the saturable elements' co-energy term, 0 without them; of hysteretic elements: h_hysteresis) subject to the
transport constraints C_c^T h = I_c(t) (C_c: sigma x the element curl signs summed over conductor c, +-1 on its
boundary edges: the circulation of H around it, axisymmetric the ring current through its (r, z) section). Newton with
one Lagrange multiplier per conductor (Schur complement on the SPD tangent: Z = K^-1 C, S = C^T Z, lambda = S^-1 (C^T
u - g), dh = u - Z lambda; one real LDL^T through the 'linear' sparse_direct role, held rows replaced by the identity; a
changed tangent is first re-solved by CG on the kept factor (circuit.RecycledFactor reuse_tolerance =
newton_reuse_tolerance: estimated error <= 1 % of nonlinear_tolerance x max |h|), refactorised when that fails or
stalls), the dE/dJ tangent scalar per element, the saturable elements' (c0 / dt) sum_q w_q W_i . dB/dH W_j. A nonlinear
step starts from the linear extrapolation of the last two committed states (the last one after a restart); its first
iteration lifts the field onto the new currents (h += Z S^-1 (I - C^T h)). Line search: the exact minimum of
the convex Phi along dh (safeguarded 1D Newton on dPhi/dalpha, steps up to ALPHA_MAX: the slow side of a steep power law
is accelerated; bisection where a Newton step does not halve the one before last: the steep side overshot by a power
law). Converged when the full Newton step is <= nonlinear_tolerance x max |h|, or when the update no longer descends
and |dPhi/dalpha(0)| = ||dh||_K^2 is <= nonlinear_tolerance^2 x its first-iteration value (the energy-norm error at
the tolerance; the max-norm step then sits on its round-off floor, which a stiff power law can hold above the
tolerance). A failure (iteration limit, no descent above that floor, a non-finite law) raises FieldNotConverged and
the step is retaken shorter (StepController.newton_failed). A linear model (no superconductor, no saturable element)
solves once per step and keeps its factor while c0 / dt holds.
adaptive_time_step: bdf_local_error of h (rtol time_tolerance, atol rtol x the peak |h|).

Boundary (outer window edges): faces without a feature hold H_t = the applied field: B0 / mu0 f(t) of an
external_field (exact edge circulation (B0 / mu0) . (p_hi - p_lo); axisymmetric axial only) plus per transport
conductor the field of its current I_c(t) and its mirror images (planar: a line current at its area centroid, exact
circulation I_c d_theta / 2 pi, so with every face held every outer loop circles exactly sum I_c and the air carries
no net current; axisymmetric: a coaxial current loop through the centroid, circulations by Gauss quadrature of the
elliptic-integral loop field). perfect_magnetic_conductor faces hold H_t = 0, magnetic_insulation faces are natural
(E = 0: B_n stays 0). A nonzero transport current needs every outer face that is no model mirror plane (and not the
axis) at the default (refused at the build; core.model_check overrides it for magnetic_insulation: a wall that carries
the return current, exact when every face is one, else INSULATED_RETURN); with every face held the applied profile must
close (its circulation 0; overridden, that net current flows through the window).

Periodic / sector conditions (add_periodic_condition, physics/magnetic/periodic.py): the cut faces are not held; every
destination edge circulation = sign x the orientation of its image edge x the source circulation (H(T x) = sign R
H(x); fem.periodic_constraints.nedelec_edge_pairs on matching cut meshes), eliminated as x = P y over all dofs (the
held rows stay their own roots): the factor holds P^T K P, right-hand sides are restricted (P^T) and solutions
prolonged (_solve), so every Newton, Schur and saddle solve stays on the full dof vectors. Totals count the copies
(window_mirror_factor; a region reaching a cut x the copies, one off the cuts is one copy, its magnetisation that of
the drawn part). Refused at the build: a conductor with a transport current (the held line field would need the
row / ring of its copies), an external field that is no image of itself (sign R B0 != B0), a face condition or mirror
plane on a cut, a rotation beside a mirror plane or another condition, an edge tied to minus itself, infinite elements.
An applied component along the cut that no held face carries (planar: B_y with x periodic) enters by the jump of E_z
across a translation cut, p f' a x B0, as a load on the cut edges (h_common._bind_cut_drive; mean B over the cell = B0
f); its work is part of the input. Refused there: a conducting region across that cut (it would join every copy: no
periodic solution), more than one conducting body without a conductor feature (current 0) in the cell (they are joined
at z = +- infinity, their copies are not: the currents would depend on where the cell is cut), insulation on the faces
the field crosses, perfect magnetic conductors along it (also beside a face that holds it: a net current); each runs
with a warning when core.model_check is overridden.

Infinite elements (set_infinite_elements, fem.infinite_elements): in the layer H is the covariant pullback F^T H' of the
physical field at the mapped point (H . dx = H' . dx': the edge circulations are unchanged), so its Whitney mass takes
mu0 det F F^-1 F^-T (axisymmetric x r' / r, the weights holding r) and, the 2D curl being a density (curl' H' = curl H /
det F), its curl weight is int dA / det F (axisymmetric int r' / det F dA) in place of w_K: the layer joins the linear
element blocks (one operator, the kept factor and its reuse unchanged). The tangential edges of its outer surface and
every edge of the elements beyond it (corners of a ring inscribed in the window) are held at 0. The layer is air
(rho_air, mu0); no conductor, superconductor, saturable material or probe in it or beyond it, no periodic condition
(sigma_dc or a saturable material there: air too when core.model_check is overridden).
Transport currents beside it hold no line-field profile (the layer carries their field): planar ones must sum to zero
at every step unless an odd mirror plane images each with the opposite current (a 2D net current has a log-divergent
inductance; ValueError per step, _check_net_current); axisymmetric ring currents (a dipole far field) are free. Their
voltage is then -lambda_c x depth.
External field beside it: applied at infinity. The unknowns are the total H in the modelled region (the map's `inner`
elements) and the reduced H - f(t) H0 in the layer, joined by the lift g = f(t) H0 . (p_hi - p_lo) on the interface
edges (the layer reads h - g: its J offset f J(g) per layer element, and the mass term's -D_t f M_layer g); the applied
part of the layer, which solves mu0 d(f H0)/dt + curl E0 = 0 with the Faraday field E0 = mu0 f' (H0_y (x - c_x) - H0_x
(y - c_y)) about the layer centre c (axisymmetric E0_phi = -mu0 f' H0_z r / 2), adds only its boundary term on the
interface, D_t f x curl sign x s_K int_e E0 W_e . t (r) dl per interface edge of a layer element K (_interface_load):
B_n stays continuous and E_t too, without any integral over the unbounded exterior (the air there carries no E0 /
rho_air current). D_t f is the BDF rate of f with the committed lift factor 0 at rest. Held faces of the modelled region
keep the applied field; natural faces (magnetic insulation, odd mirror planes) need E0 = 0 on them (the field along the
face, the centre on its line), perfect magnetic conductor / even faces of the modelled region a field crossing them at
right angles (build errors). Energies count the reduced field in the layer (W = 1/2 h M h - f h . M_L g + 1/2 f^2 g .
M_L g), the input the applied field's work through the interface (_newton: the balance stays exact). Element fields
read 0 in the layer and beyond.

Model mirror planes (set_mirror_faces {face: sign of J}): +1 (J even: symmetry, or a perfect magnetic conductor on
another physics' plane) holds H_t = 0 on the plane, -1 (J odd: magnetic insulation) is natural. Totals count the
images: the window energies and losses x 2 per plane, a region's loss x 2 per plane it reaches (touch_factor), its
magnetisation that of the joined region. A conductor reaching an even plane joins its image in parallel (the feature
current is that of the joined conductor, the drawn part carries current / 2 per plane, one voltage); one reaching an
odd plane raises; a driven conductor between two planes on one axis (an infinite row of images) raises.

Energy per accepted step (per depth, x depth and the window mirror factor in the scalars): input = dt (-sum lambda_c I_c
+ h_held^T R_held), loss = dt sum w_K E J, magnetic W = (1/2) h^T M h + the saturable points' int H dB = H . B - W(H)
(not mu H^2 / 2), numerical dissipation h^T (c0 b - b_hist) - dW (backward Euler, linear, constant mu: (1/2) dh^T M
dh; it also holds the energy int (1/2) H^2 dmu a changing permeability exchanges with its cause); a changing remanence
adds the work that magnetises the magnet to the input (h_common); energy_balance_error = input - W - loss - dissipation
(the Newton residual outside span C).
The transport voltage V_c = depth (-lambda_c + p_c . R_held) (lambda_c the least-squares multiplier of the converged
residual, p_c the conductor's held line-field profile per unit drawn current, R_held the held rows' residual): the
terminal voltage with the window edge as the return path, so sum_c V_c I_c + the applied field's h_ext . R_held f is
the input power (at DC and for an isolated conductor V_c = -lambda_c depth).

Heat port (take_loss_power, coupling magnetic_h_transient_heat_loss): every accepted sub-step adds dt x its element
density E . J (the q_loss of the step, the same elements as loss_energy: air_resistivity elements included) to a window
that take_loss_power hands out as its mean and restarts; the infinite-element layer and beyond read 0 (the exterior).
Its integral over the window elements (x depth, x window_mirror_factor) is the gain of loss_energy over the window / its
length, less the layer's share, plus that of hysteresis_energy.

External circuit (solver.circuit = core.circuit.FieldCircuit; conductors of drive 'circuit' are its X elements, the
current of the joined conductor the circuit unknown): steps follow the circuit's step control (_advance: landing on its
breakpoints with a restart, switching events retaken to end there, flips at a commit restart, adaptive steps judged on
max(the h error, circuit.error_norm)). Each Newton iteration solves the linearised field with the circuit closed: the
saddle system K dh + C mu + B nu = -r, C^T dh = I - C^T h, dh_held = sum_c p_c dI_c (B selects the held edges, nu their
reaction) is circuit_solve, linear in its right-hand side; port c's column is [0; e_c; p_c] / joined and its voltage
-depth joined (mu_c + p_c . nu) = V_c, so FieldCircuit's Schur complement V = Z I + V0 holds the conductors' resistance
and inductance of the step (Z = depth S^-1 plus the held-profile terms). Converged when that coupled step is within
nonlinear_tolerance and the circuit currents settled (a linear field: one coupled solve per step); otherwise the field
is lifted onto the new currents and takes the constrained Newton step with its line search. The held profile moves
with the circuit current within a step, so the tangent's unmasked held columns K[:, held] are kept beside it
(_held_coupling).

Force and torque (force_calculation, physics/magnetic/body_force.py): host_stress_fields hands the accepted step's
element-mean B and H (host float64 per mesh element) to the Maxwell-stress surface totals; step recorders
(add_step_recorder: the per-step ForceSeries) record after every accepted sub-step. A body whose stress surface reads
an infinite-element layer or the elements beyond it (element fields 0 there) raises (refuse_hidden_surfaces)."""
import math
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.circuit_mna import ABSTOL as CIRCUIT_CURRENT_ATOL
from ...core.constants import DTYPE, MU0, TRIANGLE_MESH
from ...core.mirror import touch_factor
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.sub_steps import FieldNotConverged, check_time_tolerance
from ...core.time_stepping import BDF_SCHEMES, bdf_coefficients
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.diffusion import window_face_edges
from ...fem.dofs import lagrange_dofs, nedelec_dofs
from ...fem.mesher import window_inset
from ...fem.quadrature import TRIANGLE_DEGREES, triangle_rule
from ...fem.renderer import FEMFieldRenderer
from ...solvers.sparse_direct import SparseDirectSolver
from .circuit import RecycledFactor, kept_factor_pays, newton_reuse_tolerance
from .h_common import (CONVERGED, DEFAULT_MAGNET_RAMP_TIME, HYSTERESIS_ENERGY, MAGNET_STARTS, RETRY, HTransientBase,
                       NewtonExits, check_conducting, row_labels)
from .h_hysteresis import HYSTERESIS_MODELS
from .h_saturation import SaturableMass, saturating_elements
from .h_winding import StepRecord, TurnWinding, check_resolved
from .materials import MAGNETIC_AC_SCHEMA, REMANENCE_ARRAYS, SATURATION_ARRAY, check_vacuum_layer
from .mirror_fields import check_external_field
from .operator_cache import scale_key
from .renderer import MAGNETIC_H_FIELD_INFOS
from .superconductor import SuperconductorRegion, current_ratio, parallel_law
from .waveforms import as_waveform, waveform_value

H_FIELD_NAMES = ('B_x', 'B_y', 'B_abs', 'H_x', 'H_y', 'J_z', 'E_z', 'q_loss', 'J_ratio')
H_PROBE_COMPONENTS = ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z', 'q_loss', 'J_ratio')
H_TIME_SCHEMES = BDF_SCHEMES                 # ('backward_euler', 'bdf2')
DEFAULT_AIR_RESISTIVITY = 1.0                # Ohm m (= definition_h)
DEFAULT_TIME_TOLERANCE = 1e-3                # = physics.circuit_feature.DEFAULT_TIME_TOLERANCE
ALPHA_MAX = 64.0                             # longest line-search step / Newton step
LINE_SEARCH_TOLERANCE = 1e-2                 # |dPhi/dalpha| / |dPhi/dalpha(0)| that ends the line search
LINE_SEARCH_ITERATIONS = 60
CONDUCTOR_DRIVES = ('current', 'circuit')
INSULATED_RETURN = (   # consequence of an overridden transport current beside insulated outer faces (2D and 3D)
    'the insulated faces act as perfect conductors that carry return current (their B . n stays 0), while the other '
    'outer faces still hold the free-space field of the currents, without the effect of the insulated ones: the net '
    'currents are right, the field near the faces, the inductance and the voltage are approximate')
CLOSURE_TOLERANCE = 1e-9                     # circulation of a closed held profile / its sum of |values|
FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
RING_GAUSS_POINTS = 6                        # Gauss-Legendre points per held edge of the axisymmetric loop field
ENERGY_NAMES = ('input_energy', 'magnetic_energy', 'loss_energy', 'loss_power', 'numerical_dissipation')
# local Whitney edge k runs from node A[k] to node B[k] (fem.mesh: local edge k = nodes (k + 1, k + 2))
_A, _B = np.array([1, 2, 0]), np.array([2, 0, 1])

# An attempted step (_attempt -> _accept): end time, dt, the converged h, flux_history (w_n b_n + w_prev b_n-1), c0 /
# dt, element J and E, the J_c per superconducting element the step was solved with (Kim: the lagged B; J_ratio divides
# by it), the conductor currents (drawn parts) and multipliers, their voltages [V], the held reaction power
# h_held^T R_held, Newton iterations, the saturable elements' (stored energy, b (n_dofs), element-mean B (p, 2)) or
# None without them, the conductors' circuit currents before the attempt (restored when it is dropped), the factor f(t)
# of an external field that enters as a load (beside infinite elements, along periodic cuts; 0 without), its (input,
# work) corrections of the energy bookkeeping or None, the permanent magnets' (s L, its history combination, s) or None
# (h_common._magnet_terms), the hysteretic elements' (end state, loss per element [J per depth unit]) or None
_HStep = namedtuple('_HStep', 'time dt values flux_history scale current field critical currents multipliers voltages '
                              'held_power iterations saturable saved lift layer magnet hysteresis')


def refuse_hidden_surfaces(recorders, hidden, label) -> None:
    """ValueError when a step recorder's stress surface (its `surface.items`: a force_calculation body,
    model.definition_force) reads an element of the host bool (n_elements,) `hidden` mask (an infinite-element layer
    and the elements beyond it, whose element fields read 0): the body lies beyond the layer. Shared with
    h_formulation3d."""
    for recorder in recorders:
        surface = getattr(recorder, 'surface', None)
        if surface is not None and hidden[np.asarray(surface.items, dtype=np.int64)].any():
            raise ValueError(f"{label}: force_calculation '{recorder.name}' reads the stress of elements in it or "
                             'beyond it, where the element fields read 0 (the layer holds the mapped field): select a '
                             'body inside the modelled region')


@dataclass(eq=False)
class HExternalField:
    """Uniform applied flux density (B_x, B_y) [T] x waveform, held as H_t = B / mu0 on the default outer faces."""
    name: str
    flux: tuple
    waveform: object

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


@dataclass(eq=False)
class TransportConductor:
    """One 'conductor' feature: a net current through its (parallel) domains, held by a Lagrange multiplier on the
    circulation of H around them; drive 'current' (amplitude x waveform) or 'circuit' (the current of its X element in
    the physics' external circuit: circuit_current, written by core.circuit.FieldCircuit); its records (per depth: x
    depth at the scalars). amplitude / circuit_current are the current of the joined conductor when it reaches even
    mirror planes (the drawn part carries it / joined)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,)
    amplitude: float                 # A (0: isolated, no net current; unused with drive 'circuit')
    waveform: object
    drive: str = 'current'           # CONDUCTOR_DRIVES
    positions: np.ndarray = None     # positions among the window elements (build)
    column: np.ndarray = None        # C_c (n_dofs,)
    centre: tuple = None             # area centroid [m]
    joined: float = 1.0              # 2 per even mirror plane it reaches (build): its images in parallel
    circuit_current: complex = 0j    # drive 'circuit': the circuit's current of the joined conductor [A]
    current: float = 0.0             # I of the drawn part at the latest step [A]
    multiplier: float = 0.0          # lambda [V/m] of the latest step
    voltage: float = 0.0             # V = depth (-lambda + p_c . R_held) [V] of the latest step
    loss: float = 0.0                # int E . J dA of the latest step [W/m]
    energy: float = 0.0
    history: StepRecord = field(default_factory=StepRecord)   # every accepted step (a turn of a winding keeps none)
    winding: object = None           # h_winding.TurnWinding of a turn, None: a 'conductor' feature
    elements: np.ndarray = None      # a turn: its mesh elements (sorted, mask unused) and the share of each inside it
    share: np.ndarray = None
    joins: tuple = ('x', 'y')        # axes of the mirror planes that join it with its image (a turn: where its block
                                     # holds one turn along the normal of the plane)

    @property
    def driven(self) -> bool:
        """It may carry a net current (a nonzero amplitude, or drive 'circuit')."""
        return self.drive == 'circuit' or self.amplitude != 0.0

    def prescribed(self, time) -> float:
        """Current of the drawn part [A] at `time` (the joined conductor's / joined; drive 'circuit': the latest circuit
        current)."""
        if self.drive == 'circuit':
            return float(np.real(self.circuit_current)) / self.joined
        return waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time) / self.joined

    def clear(self) -> None:
        self.current = self.multiplier = self.voltage = self.loss = self.energy = 0.0
        self.circuit_current = 0j
        self.history = StepRecord()

    def record(self, time, loss, energy_step) -> None:
        """An accepted step, its current and voltage set before."""
        self.loss = loss
        self.energy += energy_step
        if self.winding is None:
            self.history.append(time, self.current, self.voltage, loss, self.energy)

    def saved(self) -> tuple:
        return (self.current, self.multiplier, self.voltage, self.circuit_current, self.loss, self.energy,
                self.history.copy())

    def restore(self, state) -> None:
        (self.current, self.multiplier, self.voltage, self.circuit_current, self.loss, self.energy, history) = state
        self.history = history.copy()

    def cycle_loss(self, period) -> float:
        return self.history.cycle_loss(period)


class MagneticHTransientFEMPhysics(HTransientBase):
    """Transient H formulation, planar or axisymmetric (r, z), on a fem.domain.TriangleDomain (Whitney edges of the
    window elements; held outer edges: the applied field, perfect magnetic conductor faces and even mirror planes 0;
    magnetic insulation faces, odd mirror planes and the axisymmetric axis natural; periodic cut faces tied)."""

    name = 'magnetic'
    type_label = 'magnetic_fields_h_transient'
    material_schema = dict(MAGNETIC_AC_SCHEMA)
    remanence_arrays = REMANENCE_ARRAYS
    probe_components = H_PROBE_COMPONENTS

    THROUGH_BODIES_REMEDY = ('Give each of them its own conductor feature with current 0 (one body may go without; '
                             'off the window edge; the domains of one feature are in parallel), or draw one body per '
                             'cell')   # _bind_cut_drive

    def __init__(self, domain, time_step: float, thickness: float = 1.0,
                 air_resistivity: float = DEFAULT_AIR_RESISTIVITY, nonlinear_tolerance: float = 1e-6,
                 nonlinear_max_iterations: int = 50, host_solver=None, time_scheme='backward_euler',
                 adaptive_time_step=False, time_tolerance=DEFAULT_TIME_TOLERANCE, axisymmetric=False,
                 magnet_start=MAGNET_STARTS[0], magnet_ramp_time=DEFAULT_MAGNET_RAMP_TIME,
                 hysteresis_model=HYSTERESIS_MODELS[0]):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'{self.type_label}: thickness must be finite and > 0 m, got {thickness}')
        if not (math.isfinite(air_resistivity) and air_resistivity > 0.0):
            raise ValueError(f'{self.type_label}: air_resistivity must be finite and > 0 Ohm m, got {air_resistivity}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        if time_scheme not in H_TIME_SCHEMES:
            raise ValueError(f'{self.type_label}: time_scheme must be one of {H_TIME_SCHEMES}, got {time_scheme!r}')
        self._set_hysteresis_model(hysteresis_model)
        self.time_step = float(time_step)
        self.thickness = float(thickness)
        self.air_resistivity = float(air_resistivity)
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self.time_scheme = time_scheme
        self.adaptive_time_step = bool(adaptive_time_step)
        self.time_tolerance = check_time_tolerance(self.type_label, time_tolerance)
        self.axisymmetric = bool(axisymmetric)   # Session ring-weights the derived values reading its fields
        self.depth = 2.0 * math.pi if self.axisymmetric else self.thickness   # totals per depth unit x depth
        self._curl_sign = -1.0 if self.axisymmetric else 1.0   # J_phi = -curl_z H in (x, y) = (r, z)
        self._set_magnet_start(magnet_start, magnet_ramp_time)
        self.mirror_faces = {}   # {face: sign of J} (set_mirror_faces)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        # SPD tangents: a changed one is re-solved by CG on the kept factor when that converges
        self._factor = RecycledFactor(self.host_solver, real=True, positive_definite=True,
                                      reuse_tolerance=newton_reuse_tolerance(self.tolerance))
        self._revision = 0
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Dof map, element geometry and Whitney blocks, outer edges; clears the features and probes; rest state."""
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self.type_label} runs on triangle meshes, got {domain.grid_kind!r}')
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        self.window = np.asarray(mesh.pml_faces == 0, dtype=bool)
        if not self.window.any():
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.elements = np.flatnonzero(self.window)
        self.dofs = nedelec_dofs(mesh, 1, elements=self.window)
        self.element_map = lagrange_dofs(mesh, 0)
        if self.axisymmetric and abs(float(mesh.window[0])) > window_inset(mesh.window):
            raise ValueError(f'{self._label()}: axisymmetric x_lo is the axis r = x = 0, but the window starts at x = '
                             f'{float(mesh.window[0]):.6g} m')
        self._geometry()
        self._outer_dofs = self.dofs.edge_dofs(self.dofs.boundary_edges())
        self._face_dofs = {face: self.dofs.edge_dofs(window_face_edges(mesh, face)) for face in FACES}
        on_faces = np.unique(np.concatenate(list(self._face_dofs.values())))
        stray = np.setdiff1d(self._outer_dofs, on_faces)
        if stray.size:
            raise ValueError(f'{self._label()}: {stray.size} outer window edges lie on no outer face (a hole in the '
                             'window): the H formulation needs one outer boundary')
        n_dofs = self.dofs.n_dofs
        self._insulated = np.zeros(n_dofs, dtype=bool)   # natural outer edges (magnetic insulation)
        self._pmc = np.zeros(n_dofs, dtype=bool)         # held at 0 (perfect magnetic conductor)
        self._symmetry = np.zeros(n_dofs, dtype=bool)    # symmetry feature edges (held at 0; on even mirror faces)
        self._axis = np.zeros(n_dofs, dtype=bool)        # axisymmetric x_lo: natural (the r weight vanishes)
        if self.axisymmetric:
            self._axis[self._face_dofs['x_lo']] = True
        self._bind_mirror_masks()
        # periodic / sector conditions (add_periodic_condition): (condition, destination dofs, source dofs, signs), the
        # tie classes, the cut-edge mask and the copy factor; the reduction over all dofs is bound at the build
        self._periodic_conditions = []
        self._ties = None
        self._reduction = None
        self._cut = np.zeros(n_dofs, dtype=bool)
        self.periodic_faces, self.antiperiodic_faces = frozenset(), frozenset()
        self.sector_factor, self.sector_rotation = 1, False
        # infinite-element layer (set_infinite_elements): its InfiniteElementMap, the positions (among the window
        # elements) of the layer, of the elements beyond it and of the modelled region inside it, the layer's unit-mu0
        # mapped Whitney masses; beside an external field (_bind_infinite_external) the unit lift g on the interface
        # edges, its J per layer element, M_layer g, the interface load, their difference and g . M_layer g
        self._infinite = None
        self._layer_positions = self._beyond_positions = self._inner_positions = np.zeros(0, dtype=np.int64)
        self._hidden_positions = np.zeros(0, dtype=np.int64)   # layer and beyond: element fields read 0
        self._layer_mass_unit = None
        self._lift_unit = self._lift_current = self._lift_mass = self._interface_load = self._lift_load = None
        self._lift_energy = 0.0
        self._cut_load = None    # load per unit rate of an external field along periodic cuts (_bind_cut_drive)
        self._net_zero = False   # planar transport currents beside the layer must sum to zero (_bind_infinite)
        self.superconductors, self.conductors, self.probes = [], [], []
        self.windings = []   # h_winding.TurnWinding; their turns are among the conductors
        self.step_recorders = []      # record(solver) / clear(): model.definition_force.ForceSeries (add_step_recorder)
        self.external = None
        self.circuit = None           # core.circuit.FieldCircuit of an external_circuit feature (its X elements: the
        #                               conductors with drive 'circuit')
        self._step_operator = None    # (tangent, revision) of the Newton iteration (circuit_solve reads it)
        self._held_coupling = None    # CSC K[:, held] of that tangent unmasked (circuit-driven conductors only)
        self._noticed_revision = None   # operator revision last announced to the circuit (its response cache key)
        self._solve_reference = 0.0   # max |h| of the iterate: the kept-factor reuse scale of a coupled solve
        self._bh_curves = []          # (host bool mesh-element mask, saturation.BHCurve), later wins
        # h_saturation.SaturableMass of the saturating elements (build), None: linear mu; with hysteretic elements the
        # h_hysteresis.JoinedMass of both, whose last part is _hysteresis (it holds the accepted Jiles-Atherton state)
        self._saturable = None
        self._hysteresis = None
        self._built = False
        self._linear_key = None       # (scale_key(c0 / dt), operator, revision) of the kept factor of a linear model
        self._response_cache = None   # (revision, Z rows, S) of the conductor responses
        self._controller = None
        self._history = []            # [(t, h, lift factor, b, s L)] newest first since the last restart (up to 4)
        self._remanence = self._remanence_load = None   # permanent magnets (build: h_common._bind_remanence)
        self._rest()

    def _rest(self) -> None:
        n_elements = self.window.size
        self.values = np.zeros(self.dofs.n_dofs)
        self.time = 0.0
        self.n_steps = 0
        self._newton_iterations = 0
        self._line_search_evaluations = 0
        self._peak = 0.0              # largest |h| of the accepted steps (adaptive atol)
        self._lift_factor = 0.0       # f of the committed step where the external field is a load (0 at rest)
        self._flux = np.zeros(self.dofs.n_dofs)   # b of the committed step (h_common.HTransientBase)
        self._energies = {name: 0.0 for name in (*ENERGY_NAMES, HYSTERESIS_ENERGY)}
        self._rest_hysteresis()
        # heat port (take_loss_power): loss density [J/m^3] per window element since the last call, its time
        self._loss_energy = np.zeros(self.elements.size)
        self._loss_time = 0.0
        self._mean_flux = np.zeros((self.elements.size, 2))   # element-mean B of the latest step (Kim J_c)
        self._element_current = np.zeros(self.elements.size)
        self._element_values = {name: np.zeros(n_elements) for name in H_FIELD_NAMES}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in H_FIELD_NAMES}
        self._controller = None
        self._history = []
        self._rest_magnets()
        for region in (*self.superconductors, *self.conductors, *self.windings):
            region.clear()
        if self.circuit is not None:
            self.circuit.reset()

    def materials_changed(self, names) -> None:
        self._ja_changed(names)
        if set(names) & {*self.material_schema, SATURATION_ARRAY, *self.remanence_arrays}:
            self._built = False
            self._linear_key = None

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0, the probe series and step recorders cleared."""
        for probe, *_ in self.probes:
            probe.clear()
        for recorder in self.step_recorders:
            recorder.clear()
        self._rest()
        self._linear_key = None

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx'):
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def take_loss_power(self, out) -> bool:
        """Heat-coupling port (magnetic_h_transient_heat_loss): write the mean loss density [W/m^3] per element
        since the last call (E . J of every accepted sub-step, dt-weighted: rho |J|^2 of the normal
        conductors, the E-J power-law loss of the superconductors, the air_resistivity loss of every other window
        element, as loss_energy counts them, plus the hysteresis loss of hysteretic elements; 0 off the window
        and in an infinite-element layer and beyond it, the
        exterior) into out ((n_elements,) on the backend), then restart the window; False (out untouched) when no step
        was accepted since. Each call restarts the window: one reader per physics."""
        if not self._loss_time > 0.0:
            return False
        mean = np.zeros(self.window.size)
        mean[self.elements] = self._loss_energy / self._loss_time
        mean[self.elements[self._hidden_positions]] = 0.0
        out[...] = self.xp.asarray(mean, dtype=DTYPE)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def renderer(self):
        def label():
            return f't = {self.time:.4g} s, step {self.n_steps}'
        return FEMFieldRenderer(self, 'magnetic', MAGNETIC_H_FIELD_INFOS, label)

    def scalars(self) -> dict:
        """Energies [J] (input_energy, magnetic_energy, loss_energy, hysteresis_energy: the loss of the Jiles-Atherton
        elements beside the ohmic loss_energy, numerical_dissipation, energy_balance_error),
        loss_power [W] of the latest step; per superconductor / conductor <name>_loss [W], _energy [J], _cycle_loss [J]
        (the last whole common drive period), _magnetization_x / _y [A/m] (planar the area mean of (y - y_c) J,
        -(x - x_c) J about its centroid; axisymmetric 0 and the axial moment pi int r^2 J dA over the ring volume);
        per conductor _current [A] (of the joined conductor) and _voltage [V] (depth (-lambda + p_c . R_held): the
        multiplier and the reaction of its held line-field profile, the terminal voltage against the window edge as
        the return path; -lambda x depth at DC and for an isolated conductor). All for the depth
        (planar the thickness, axisymmetric the whole ring) with the mirror images (window totals x 2 per plane,
        region totals x 2 per plane the region reaches) and the periodic copies (window totals x sector_factor, a
        region reaching a cut x sector_factor, its magnetisation that of the drawn part); {} before a step."""
        if self.n_steps == 0:
            return {}
        if not self._built:   # a restored solution: the region faces and factors of the current features
            self._build()
        depth = self.depth
        window = depth * self.window_mirror_factor
        values = {name: window * value for name, value in self._energies.items()}
        values['energy_balance_error'] = (values['input_energy'] - values['magnetic_energy'] - values['loss_energy']
                                          - values[HYSTERESIS_ENERGY] - values['numerical_dissipation'])
        period = self.drive_period()
        transport = self.transport_regions()
        for region, touched in zip((*self.superconductors, *transport), self._region_faces):
            scale = self.region_scale(region)
            magnetisation = self._magnetisation(region.positions, touched)
            values.update({f'{region.name}_loss': scale * region.loss, f'{region.name}_energy': scale * region.energy,
                           f'{region.name}_cycle_loss': scale * region.cycle_loss(period),
                           f'{region.name}_magnetization_x': magnetisation[0],
                           f'{region.name}_magnetization_y': magnetisation[1]})
        for conductor in transport:
            values[f'{conductor.name}_current'] = conductor.current * conductor.joined
            values[f'{conductor.name}_voltage'] = conductor.voltage
        return values

    def transport_regions(self) -> list:
        """The conductors of features of their own and the windings (whose turns are conductors too)."""
        return [conductor for conductor in self.conductors if conductor.winding is None] + self.windings

    def region_scale(self, region) -> float:
        """Loss [W] and energy [J] per value a superconductor, conductor or winding holds (per depth of the drawn part):
        the depth x 2 per mirror plane it reaches x the copies of a periodic cut it reaches."""
        number = [*self.superconductors, *self.transport_regions()].index(region)
        return (self.depth * touch_factor(self.mirror_faces, self._region_faces[number])
                * self._region_copies[number])

    def host_stress_fields(self) -> tuple:
        """((B_x, B_y), (H_x, H_y)) host float64 views (n_elements,) of the latest accepted step, read only: the
        element means of the Whitney H and its B (body_force.magnetic_force_fields; axisymmetric the (r, z) parts; 0
        outside the window and in an infinite-element layer and beyond it, which _bind_infinite keeps out of every
        recorder's stress surface)."""
        values = self._element_values
        return (values['B_x'], values['B_y']), (values['H_x'], values['H_y'])

    def add_step_recorder(self, recorder):
        """Call recorder.record(self) after every accepted (sub-)step (fields, energies and conductor values of its end
        committed) and recorder.clear() on reset_records (model.definition_force.ForceSeries); a recorder with a
        `surface` (core.maxwell_stress.SurfaceFaces) must not read an infinite-element layer or the elements beyond it
        (checked here and in _bind_infinite: either may come first)."""
        if self._infinite is not None:
            hidden = np.zeros(self.window.size, dtype=bool)
            hidden[self.elements[self._hidden_positions]] = True
            refuse_hidden_surfaces([recorder], hidden, f'{self._label()}: the infinite-element layer')
        self.step_recorders.append(recorder)
        return recorder

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, host values per mesh element)."""
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps, 'peak': self._peak,
                 'lift_factor': self._lift_factor, 'flux': self._flux.copy(),
                 'remanent': None if self._remanent is None else self._remanent.copy(),
                 'energies': dict(self._energies),
                 'hysteresis': self._hysteresis_state(),
                 'loss_window': (self._loss_energy.copy(), self._loss_time),
                 'mean_flux': self._mean_flux.copy(),
                 'element_current': self._element_current.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'regions': [region.saved() for region in (*self.superconductors, *self.conductors, *self.windings)],
                 'circuit': None if self.circuit is None else self.circuit.snapshot()}
        if materials:
            state['materials'] = {name: np.asarray(to_host(getattr(self.domain.materials, name))).copy()
                                  for name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx', *self._remanence_present())}
        return state

    def restore_solution(self, state) -> None:
        """The saved step; the time scheme restarts by backward Euler from it."""
        regions = (*self.superconductors, *self.conductors, *self.windings)
        if len(state['regions']) != len(regions) or state['values'].shape != self.values.shape:
            raise ValueError(f'{self._label()}: the saved state and this run differ in their dofs or regions')
        self._restore_hysteresis(state)
        self.values = state['values'].copy()
        self.time, self.n_steps, self._peak = state['time'], state['n_steps'], state['peak']
        self._lift_factor = state.get('lift_factor', 0.0)
        self._flux = state['flux'].copy()
        self._remanent = state.get('remanent')
        self._start_pending = self._start_pending and self.n_steps == 0
        self._energies = dict(state['energies'])
        loss_energy, self._loss_time = state['loss_window']
        self._loss_energy = loss_energy.copy()
        self._mean_flux = state['mean_flux'].copy()
        self._element_current = state['element_current'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        for region, saved in zip(regions, state['regions']):
            region.restore(saved)
        circuit = state.get('circuit')
        if (circuit is None) != (self.circuit is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their external circuit')
        if circuit is not None:   # its committed state at this time (FieldCircuit enforces time continuity)
            self.circuit.restore(circuit)
        if 'materials' in state:
            for name, values in state['materials'].items():
                getattr(self.domain.materials, name)[...] = self.xp.asarray(values)
            self._built = False
        self._controller = None
        self._history = []
        for name in H_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)

    # --- features -----------------------------------------------------------
    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes on the window edge, {face: sign of J} (core.mirror.mirror_faces(spec, physics)): +1
        (J even, B normal to the plane) holds H_t = 0 there, -1 (J odd, B along it) is natural; totals count the
        images. Axisymmetric: never x_lo (the axis) nor x_hi (the r_max cylinder)."""
        faces = {str(face): int(sign) for face, sign in dict(faces).items()}
        bad = [face for face, sign in faces.items() if face not in FACES or sign not in (1, -1)]
        if bad:
            raise ValueError(f'{self._label()}: mirror faces need a face of {FACES} and a sign +1 / -1, got '
                             f"{', '.join(f'{face}: {faces[face]}' for face in bad)}")
        if self.axisymmetric and ('x_lo' in faces or 'x_hi' in faces):
            raise ValueError(f'{self._label()}: x_lo (the rotation axis) and x_hi (the r_max cylinder) of an '
                             f"axisymmetric model are no mirror planes, got mirror faces {', '.join(sorted(faces))}")
        self.mirror_faces = faces
        self._bind_mirror_masks()
        self._built = False

    def set_symmetry(self, edges) -> None:
        """Symmetry (H_t = 0 held: B crosses at right angles, J even) on outer edges: they must lie on the +1 faces
        given to set_mirror_faces (checked at the build; the model path passes the plane there)."""
        self._symmetry[self._outer(edges, 'a symmetry plane')] = True
        self._built = False

    def set_insulation(self, edges) -> None:
        """Magnetic insulation (natural: E = 0, B_n stays 0) on outer edges."""
        self._insulated[self._outer(edges, 'magnetic insulation')] = True
        self._built = False

    def set_perfect_magnetic_conductor(self, edges) -> None:
        """H_t = 0 held on outer edges (wins over the applied field there)."""
        self._pmc[self._outer(edges, 'a perfect magnetic conductor')] = True
        self._built = False

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (periodic.PeriodicCondition): every Whitney edge of the source face ties to the
        edge between the images of its nodes on the destination face, h_dst = sign x orientation x h_src (H(T x) = sign
        R H(x); fem.periodic_constraints.nedelec_edge_pairs within MATCH_TOLERANCE x the longest window side: a
        differently meshed face raises); the faces are no longer held. Totals count condition.copies. Raises: faces off
        FACES, a face of an earlier condition, a rotation beside another condition, a PML ring on a face, axisymmetric
        anything but a translation along z (y_lo / y_hi), an edge tied to minus itself (an edge across the centre of a
        periodic half turn: mesh with a node there). The build checks the rest (mirror planes and face conditions on
        the faces, the external field's image, transport currents)."""
        from ...fem.mesh import FACE_BITS
        from ...fem.periodic_constraints import MATCH_TOLERANCE, PeriodicConstraints, nedelec_edge_pairs
        label = f'{self._label()} periodic condition {condition.name!r}'
        if self.n_steps:
            raise ValueError(f'{label}: periodic conditions are added before the first step')
        if self._infinite is not None:
            raise ValueError(f'{label}: periodic / sector conditions beside infinite elements are not supported')
        faces = tuple(condition.faces)
        bad = [face for face in faces if face not in FACES]
        if bad:
            raise ValueError(f"{label} needs faces of {FACES}, got {', '.join(bad)}")
        rotation = condition.symmetry.kind == 'rotation'
        if self.axisymmetric and (rotation or 'x_lo' in faces or 'x_hi' in faces):
            raise ValueError(f'{label}: an axisymmetric model takes a periodic condition only as a translation along z '
                             f"(y_lo -> y_hi), got a {condition.symmetry.kind} on {', '.join(faces)}")
        clash = sorted(set(faces) & self.periodic_faces)
        if clash:
            raise ValueError(f"{label} sits on {', '.join(clash)}, already a face of another periodic condition")
        if (rotation or self.sector_rotation) and self.periodic_faces:
            raise ValueError(f'{label}: a rotational sector condition combines with no other periodic condition (the '
                             'images would not tile the full model)')
        mesh = self.domain.mesh
        ring = [face for face in faces if (mesh.pml_faces & FACE_BITS[face]).any()]
        if ring:
            raise ValueError(f"{label} sits on {', '.join(ring)}, which carries a PML layer: a periodic cut has no "
                             'layer outside it')
        x0, y0, x1, y1 = (float(value) for value in mesh.window[:4])
        destination = np.unique(np.concatenate([window_face_edges(mesh, face) for face in condition.destination_faces]))
        destination_edges, source_edges, orientation = nedelec_edge_pairs(
            mesh, window_face_edges(mesh, condition.source_face), destination, condition.symmetry,
            MATCH_TOLERANCE * max(x1 - x0, y1 - y0), label)
        pairs = [(entry[1], entry[2], entry[3]) for entry in self._periodic_conditions]
        pairs.append((self._edge_dof_order(destination_edges), self._edge_dof_order(source_edges),
                      float(condition.sign) * orientation))
        ties = PeriodicConstraints(self.dofs.n_dofs, *(np.concatenate(parts) for parts in zip(*pairs)),
                                   label=self._label)
        if ties.zero_of.any():
            raise ValueError(f'{label}: {int(ties.zero_of.sum())} edges are tied to minus themselves (an edge across '
                             'the centre of a periodic half turn): mesh with a node at the rotation centre (mesh '
                             'mirror_x / mirror_y)')
        self._periodic_conditions.append((condition, *pairs[-1]))
        self._ties = ties
        self._cut[self.dofs.edge_dofs(np.concatenate([window_face_edges(mesh, face) for face in faces]))] = True
        self.periodic_faces = frozenset(self.periodic_faces | set(faces))
        if condition.sign < 0.0:
            self.antiperiodic_faces = frozenset(self.antiperiodic_faces | set(faces))
        self.sector_rotation = self.sector_rotation or rotation
        self.sector_factor = self.sector_factor * int(condition.copies)
        self._built = False

    def add_external_field(self, name, B_x, B_y, waveform='sine', frequency=50.0, phase=0.0) -> HExternalField:
        """Uniform applied (B_x, B_y) [T] x waveform on the default outer faces (H_t = B / mu0); one per physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux = (float(B_x), float(B_y))
        if not all(math.isfinite(value) for value in flux):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y, got {flux}")
        self.external = HExternalField(name, flux, as_waveform(waveform, frequency, phase))
        self._built = False
        return self.external

    def set_infinite_elements(self, mask, kind: str, center, pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' / 'spherical' (axisymmetric), centre (x, y) [m], pole_distance [m], 0 = the outer
        surface at infinity): the layer's Whitney masses and curl weights become the mapped ones (module header), the
        elements beyond its outer surface leave the operator, and their edges and the tangential edges of the outer
        surface are held at 0 (_bind_held). Beside an external field the field is applied at infinity
        (_bind_infinite_external). The layer must be air and see no transport current (checked at the build:
        _bind_infinite). Before the first step, one per physics, not beside periodic / sector conditions (both
        orders). Returns the map."""
        from ...fem.infinite_elements import infinite_element_map
        label = self._label()
        if self.n_steps:
            raise ValueError(f'{label}: infinite elements must exist before the first step')
        if self._infinite is not None:
            raise ValueError(f'{label}: one infinite-element layer per physics (select every part of it in one '
                             'feature)')
        if self._periodic_conditions:
            raise ValueError(f'{label}: infinite elements beside a periodic / sector condition are not supported')
        mesh = self.domain.mesh
        layer = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if layer.size != mesh.n_elements:
            raise ValueError(f'{label} infinite elements: mask has {layer.size} values, expected one per element '
                             f'({mesh.n_elements})')
        mapping = infinite_element_map(mesh.points, mesh.triangles, self.window, layer & self.window, kind, center,
                                       pole_distance=float(pole_distance), axisymmetric=self.axisymmetric,
                                       label=f'{label} infinite elements',
                                       model_check=model_check_of(self.domain))
        self._infinite = mapping
        self._layer_positions = np.flatnonzero(mapping.layer[self.elements])
        self._beyond_positions = np.flatnonzero(mapping.outside[self.elements])
        self._inner_positions = np.flatnonzero(mapping.inner[self.elements])
        self._hidden_positions = np.concatenate((self._layer_positions, self._beyond_positions))
        self._layer_mass_unit, weight = self._layer_geometry()
        # the mapped curl term w' E c (E = rho J of the reference curl J) and tangent w' rho c c^T; nothing beyond
        positions = self._layer_positions
        self._weight[positions] = weight
        self._curl_outer[positions] = ((weight / self._area[positions] ** 2)[:, None, None]
                                       * self._signs[positions, :, None] * self._signs[positions, None, :])
        self._weight[self._beyond_positions] = 0.0
        self._curl_outer[self._beyond_positions] = 0.0
        self._built = False
        return mapping

    def _layer_geometry(self) -> tuple:
        """(unit-mu0 mapped Whitney masses (l, 3, 3) int W_i . (det F F^-1 F^-T) W_j dA, axisymmetric x r' / r with
        the r weight; mapped curl weights (l,) int dA / det F, axisymmetric int r' / det F dA) of the layer's elements,
        at the rule of the (r-weighted) Whitney mass (planar degree 2, axisymmetric 3) raised by the map's
        quadrature_degree."""
        mapping = self._infinite
        positions = self._layer_positions
        rule = triangle_rule(min(mapping.quadrature_degree(3 if self.axisymmetric else 2), TRIANGLE_DEGREES[-1]))
        xi, eta = rule.points[:, 0], rule.points[:, 1]
        lam = np.stack([1.0 - xi - eta, xi, eta], axis=1)                  # (q, 3) barycentric
        mesh = self.domain.mesh
        corners = mesh.points[mesh.triangles[self.elements[positions]]].astype(np.float64)   # (l, 3, 2)
        points = np.einsum('qn,lnc->lqc', lam, corners)
        grads = self._grads[positions]
        basis = self._signs[positions][:, None, :, None] * (lam[None, :, _A, None] * grads[:, None, _B, :]
                                                            - lam[None, :, _B, None] * grads[:, None, _A, :])
        weights = 2.0 * self._area[positions, None] * rule.weights[None, :]   # (l, q): sum = |K|
        mapped, _, _, determinant = mapping.jacobian(points)
        tensor = mapping.tensor_factor(points, None, self.axisymmetric)      # det F F^-1 F^-T (x r' / r)
        if self.axisymmetric:
            curl = np.sum(weights * mapped[..., 0] / determinant, axis=1)
            weights = weights * points[..., 0]
        else:
            curl = np.sum(weights / determinant, axis=1)
        mass = np.einsum('lq,lqia,lqab,lqjb->lij', weights, basis, tensor, basis, optimize=True)
        return mass, curl

    def add_superconductor(self, name, mask, critical_current, power_index=25.0, critical_field=1e-4,
                           kim_field=0.0, **law) -> SuperconductorRegion:
        """E = E_c (|J| / J_c)^n sign(J) over the masked window elements (J_c0 [A/m^2], n, E_c [V/m], Kim B_0 [T], 0:
        J_c independent of B; law: more SuperconductorRegion fields); their materials need sigma_dc = 0, no other
        superconductor there."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: superconductors are added before the first step')
        region = SuperconductorRegion(name, self._mask(mask, f"superconductor '{name}'"), critical_current,
                                      power_index, critical_field, kim_field, **law)
        self.superconductors.append(region)
        self._built = False
        return region

    def add_conductor(self, name, mask, current=0.0, waveform='sine', frequency=50.0, phase=0.0,
                      drive='current') -> TransportConductor:
        """Net transport current current x waveform [A] along +z (axisymmetric +phi: the ring current through the
        (r, z) section) through the masked elements (superconducting or sigma_dc > 0, in parallel: one voltage), away
        from the window edge (the axis and even mirror planes allowed: a conductor reaching one joins its image, and
        current is the joined conductor's) and from other conductors; 0: an isolated conductor (no net current).
        drive 'circuit': the current is that of the X element naming `name` in the external circuit (self.circuit,
        set before finalize; current and the waveform unused)."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: conductors are added before the first step')
        if drive not in CONDUCTOR_DRIVES:
            raise ValueError(f"{self._label()}: conductor '{name}' drive must be one of {CONDUCTOR_DRIVES}, got "
                             f'{drive!r}')
        if not math.isfinite(float(current)):
            raise ValueError(f"{self._label()}: conductor '{name}' needs a finite current, got {current}")
        conductor = TransportConductor(name, self._mask(mask, f"conductor '{name}'"),
                                       0.0 if drive == 'circuit' else float(current),
                                       as_waveform(waveform, frequency, phase), drive=drive)
        self.conductors.append(conductor)
        self._built = False
        return conductor

    def add_winding(self, name, cells, current=0.0, waveform='sine', frequency=50.0, phase=0.0, drive='current',
                    section=None, factors=None, joins=None) -> TurnWinding:
        """A winding of turns in series (h_winding): cells [((block name, i, j, x, y), (mesh elements, shares))] per
        turn, each carrying current x waveform [A] along +z (+phi) or, drive 'circuit', the current of the X element
        naming the winding; section: conductor cross-section [m^2] of a turn (None: its cell); factors: of each turn's
        J_c (None: 1); joins: per turn the axes of the even mirror planes that cut it (TransportConductor.joins)."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: windings are added before the first step')
        label = f"{self._label()}: winding '{name}'"
        if drive not in CONDUCTOR_DRIVES:
            raise ValueError(f'{label} drive must be one of {CONDUCTOR_DRIVES}, got {drive!r}')
        if not math.isfinite(float(current)):
            raise ValueError(f'{label} needs a finite current, got {current}')
        if section is not None and not section > 0.0:
            raise ValueError(f'{label} needs a conductor cross-section > 0, got {section}')
        factors = np.ones(len(cells)) if factors is None else np.asarray(factors, dtype=np.float64)
        joins = [TransportConductor.joins] * len(cells) if joins is None else joins
        if factors.shape != (len(cells),) or not np.all((factors > 0.0) & np.isfinite(factors)):
            raise ValueError(f'{label} needs a critical current factor > 0 per turn')
        mask = np.zeros(self.window.size, dtype=bool)
        turns, drive_current = [], 0.0 if drive == 'circuit' else float(current)
        source = as_waveform(waveform, frequency, phase)
        for number, (((block, *_), (elements, share)), axes) in enumerate(zip(cells, joins, strict=True), start=1):
            kept = self.window[elements]
            if not kept.any():
                raise ValueError(f'{label}: turn {number} (in {block}) covers no element of the window')
            mask[elements[kept]] = True
            turns.append(TransportConductor(f'{name}[{number}]', None, drive_current, source, drive=drive,
                                            elements=elements[kept], share=share[kept], joins=axes))
        winding = TurnWinding(name, mask, turns, [cell for cell, _ in cells], section, factors)
        for turn in turns:
            turn.winding = winding
        self.conductors.extend(turns)
        self.windings.append(winding)
        self._built = False
        return winding

    def add_probe_at(self, point, component='B_abs', name=None) -> FieldProbe:
        """Record a probe_components element value at (x, y) [m] after every step."""
        if component not in self.probe_components:
            raise ValueError(f'{self.type_label} probe component must be one of {self.probe_components}, got '
                             f'{component!r}')
        location = self.domain.located(np.asarray(point, dtype=np.float64).reshape(-1)[:2].reshape(1, 2)).location
        element = int(location.element[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f'{self._label()}: point {tuple(point)} lies outside the window elements')
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, name or f'probe_{len(self.probes)}'))
        return probe

    # --- build ----------------------------------------------------------------
    def _geometry(self) -> None:
        """Per window element: area, barycentric gradients, edge signs, the weight w_K (planar |K|, axisymmetric
        int r dA per radian), the unit-mu Whitney masses along x and y (global orientation; axisymmetric x r: the
        exact cubic moments int r lambda_a lambda_b dA), the curl weights c = sigma s / |K| and the w-weighted
        curl outer products, the (r-weighted) element-mean operator of H; axisymmetric also int r^2 dA."""
        mesh = self.domain.mesh
        corners = mesh.points[mesh.triangles[self.elements]].astype(np.float64)   # (m, 3, 2), ccw
        edge_a, edge_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        area = 0.5 * (edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])
        if not np.all(area > 0.0):
            raise ValueError(f'{self._label()}: {int((area <= 0.0).sum())} window triangles are not counter-clockwise '
                             'or degenerate')
        following, last = np.roll(corners, -1, axis=1), np.roll(corners, -2, axis=1)   # nodes i + 1, i + 2
        grads = np.empty_like(corners)
        grads[..., 0] = (following[..., 1] - last[..., 1]) / (2.0 * area[:, None])
        grads[..., 1] = (last[..., 0] - following[..., 0]) / (2.0 * area[:, None])
        signs = mesh.edge_signs[self.elements].astype(np.float64)
        identity = np.eye(3)
        if self.axisymmetric:
            # r = sum_n r_n lambda_n; int lambda_a lambda_b lambda_n dA = |K| (1 + d_ab + d_an + d_bn + 2 d_ab d_an) / 60
            radius = np.maximum(corners[..., 0], 0.0)                     # window x >= 0 (the axis at 0)
            total = radius.sum(axis=1)                                    # sum_n r_n = 3 r_c > 0
            moments = (area[:, None, None] / 60.0
                       * (total[:, None, None] * (1.0 + identity)[None] + radius[:, :, None] + radius[:, None, :]
                          + 2.0 * identity[None] * radius[:, :, None]))   # int r lambda_a lambda_b dA
            weight = area * total / 3.0                                   # int r dA
            mean_lambda = (total[:, None] + radius) / (4.0 * total[:, None])   # int r lambda_a dA / int r dA
            self._r2_integral = area * (total ** 2 + np.einsum('mn,mn->m', radius, radius)) / 12.0   # int r^2 dA
        else:
            moments = area[:, None, None] * (1.0 + identity)[None] / 12.0      # int lambda_a lambda_b dA
            weight = area.copy()   # its own array: infinite elements overwrite the layer's weights, never |K|
            mean_lambda = np.full(area.shape + (3,), 1.0 / 3.0)
            self._r2_integral = None
        outer = signs[:, :, None] * signs[:, None, :]
        A, B = _A, _B

        def whitney_mass(component):   # int W_i . W_j along one axis, W_k = l_a grad l_b - l_b grad l_a
            g = grads[..., component]
            pair = g[:, :, None] * g[:, None, :]
            return outer * (pair[:, B[:, None], B[None, :]] * moments[:, A[:, None], A[None, :]]
                            - pair[:, B[:, None], A[None, :]] * moments[:, A[:, None], B[None, :]]
                            - pair[:, A[:, None], B[None, :]] * moments[:, B[:, None], A[None, :]]
                            + pair[:, A[:, None], A[None, :]] * moments[:, B[:, None], B[None, :]])

        self._area = area
        self._weight = weight                                               # w_K (per depth unit)
        self._signs = signs
        self._grads = grads                                                 # (m, 3, 2) grad lambda (saturable points)
        self._corner_radius = radius if self.axisymmetric else None         # (m, 3) r of the corners
        self._mass_x, self._mass_y = whitney_mass(0), whitney_mass(1)
        self._curl_weights = self._curl_sign * signs / area[:, None]        # J_K = sum_k c_k h_k
        self._curl_outer = (weight / area ** 2)[:, None, None] * outer      # w_K c c^T
        # (m, 3, 2): the (r-weighted) element mean of H per h_k, s_k (<l_A> grad l_B - <l_B> grad l_A)
        self._mean_operator = signs[:, :, None] * (mean_lambda[:, A, None] * grads[:, B]
                                                   - mean_lambda[:, B, None] * grads[:, A])
        self._centroids = corners.mean(axis=1)
        self._rows = np.arange(self.elements.size)
        self._element_dofs = self.dofs.element_dofs

    def _build(self) -> None:
        """Materials (mu, the linear resistivity), the superconductor law arrays, the conductor constraints and the
        held edges with their applied profiles; ValueError on inconsistent inputs."""
        mu_xx, mu_yy, sigma = (self._host_material(name) for name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx'))
        if not (np.all(np.isfinite(mu_xx)) and np.all(np.isfinite(mu_yy)) and np.all(mu_xx > 0.0)
                and np.all(mu_yy > 0.0)):
            raise ValueError(f'{self._label()}: mu_dc_xx and mu_dc_yy must be finite and > 0 on every window element')
        if not (np.all(np.isfinite(sigma)) and np.all(sigma >= 0.0)):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0')
        self._bind_infinite(mu_xx, mu_yy, sigma)
        sigma[self._hidden_positions] = 0.0   # the layer and beyond are air (_bind_infinite)
        self._mu = MU0 * np.stack([mu_xx, mu_yy], axis=1)                 # (m, 2)
        self._mass_blocks = MU0 * (mu_xx[:, None, None] * self._mass_x + mu_yy[:, None, None] * self._mass_y)
        if self._infinite is not None:   # the mapped air of the layer; nothing beyond it (held at the far field)
            self._mass_blocks[self._layer_positions] = MU0 * self._layer_mass_unit
            self._mass_blocks[self._beyond_positions] = 0.0
        self._saturable = self._bind_saturable(mu_xx, mu_yy)
        self._bind_hysteresis(self._hidden_positions)
        if self._saturable is not None:   # their magnetic term is the quadrature one: M holds the linear elements only
            self._mass_blocks[self._saturable.positions] = 0.0
        self._mass = blocks_csr(self.dofs, self._rows, self._mass_blocks).tocsr()
        superconducting = np.zeros(self.elements.size, dtype=bool)
        for region in self.superconductors:
            region.bind(np.flatnonzero(region.mask[self.elements]), self.elements)
            if superconducting[region.positions].any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' overlaps another superconductor")
            if (sigma[region.positions] > 0.0).any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' lies on material with sigma_dc > 0: "
                                 'model a stabiliser as its own domain (a normal conductor beside it)')
            superconducting[region.positions] = True
        sigma = self._wound(sigma)
        self._rho = np.where(sigma > 0.0, 1.0 / np.where(sigma > 0.0, sigma, 1.0), self.air_resistivity)
        self._rho[superconducting] = 0.0
        positions = [region.positions for region in self.superconductors]
        self._sc_positions = np.concatenate(positions) if positions else np.zeros(0, dtype=np.int64)
        self._superconducting = bool(self._sc_positions.size)   # (as the 3D solver: h_common.NewtonExits reads it)
        self._nonlinear = self._superconducting or self._saturable is not None
        self._sc_owner = np.repeat(np.arange(len(positions)), [p.size for p in positions])   # the region of each
        self._sc_index, self._sc_normal = np.zeros(0), None   # n and rho_n of the step (_critical)
        self._sc_field = np.concatenate([np.full(p.size, r.critical_field) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._bind_held()
        self._bind_cut_drive(superconducting | (sigma > 0.0))
        self._bind_conductors(superconducting, sigma)
        self._bind_remanence(self._weight, self._hidden_positions)
        regions = (*self.superconductors, *self.transport_regions())
        self._region_faces = [self._touched(region.positions) for region in regions]
        self._region_copies = [self.sector_factor if self._cut[self._element_dofs[region.positions].ravel()].any()
                               else 1 for region in regions]
        self._built = True
        self._linear_key = None
        self._response_cache = None
        if self.circuit is not None:   # every cached port response belongs to the old operators and columns
            self.circuit.operator_changed()
            self._noticed_revision = None

    def _wound(self, sigma) -> np.ndarray:
        """sigma_dc per window element with the conductor share of the windings, which their superconductors get too
        (SuperconductorRegion.shares)."""
        for region in self.superconductors:
            region.shares = None
        if not self.windings:
            return sigma
        share, scaled = (np.sum(parts, axis=0) for parts in
                         zip(*(winding.conductor_share(self.elements.size) for winding in self._place_windings())))
        wound = share > 0.0
        for region in self.superconductors:
            inside = wound[region.positions]
            if inside.any():
                region.shares = tuple(np.where(inside, values[region.positions], 1.0) for values in (share, scaled))
        return np.where(wound, sigma * share, sigma)

    def _place_windings(self) -> list:
        """The windings with their turns' elements as positions among the window elements and their fill (the section of
        a turn cut by a mirror plane is that of both halves); ValueError where two overlap or a conductor does not fit
        its cell."""
        taken = np.zeros(self.elements.size, dtype=bool)
        for winding in self.windings:
            cells = np.empty(len(winding.turns))
            for number, turn in enumerate(winding.turns):
                turn.positions = np.searchsorted(self.elements, turn.elements)
                planes = [face for face in self._touched(turn.positions)
                          if self.mirror_faces[face] > 0 and face[0] in turn.joins]
                cells[number] = touch_factor(self.mirror_faces, planes) * (self._area[turn.positions] @ turn.share)
            winding.set_fill(self._label(), cells)
            positions = np.flatnonzero(winding.mask[self.elements])
            if taken[positions].any():
                raise ValueError(f"{self._label()}: winding '{winding.name}' overlaps another winding")
            taken[positions] = True
        return self.windings

    def _bind_infinite(self, mu_xx, mu_yy, sigma) -> None:
        """Refuses anything but air in the infinite-element layer (materials.check_vacuum_layer: taken as mu_dc 1;
        saturating elements: _bind_saturable) and in it or beyond it (sigma_dc, taken as 0 when core.model_check is
        overridden; ValueError for a superconductor, a conductor, a probe: no element field there); _net_zero: planar
        transport currents beside the layer must sum to zero (a 2D net current's field decays as 1 / r, its inductance
        diverges logarithmically; checked per accepted step in _accept) unless an odd mirror plane gives each its
        opposite image; axisymmetric ring currents have a dipole far field (no condition)."""
        self._net_zero = False
        if self._infinite is None:
            return
        label = f'{self._label()}: the infinite-element layer'
        layer = self._layer_positions
        check_vacuum_layer((mu_xx[layer], mu_yy[layer]), self._label(), model_check_of(self.domain))
        hidden = self._hidden_positions
        if (sigma[hidden] != 0.0).any():
            model_check_of(self.domain).refuse(
                f'{label} or the elements beyond it have sigma_dc != 0: it represents empty space (only the air '
                'resistivity there); keep conductors inside it',
                'the layer and what lies beyond it are taken as air: their eddy currents, the losses of these and '
                'their shielding of the field are missing')
        beyond = np.zeros(self.window.size, dtype=bool)
        beyond[self.elements[hidden]] = True
        claims = [(f"superconductor '{region.name}'", region.mask) for region in self.superconductors]
        claims += [(f"conductor '{conductor.name}'", conductor.mask) for conductor in self.transport_regions()]
        for what, mask in claims:
            if (mask & beyond).any():
                raise ValueError(f'{label} or the elements beyond it overlap {what}: the layer is air; keep it inside')
        probes = [name for _, element, name in self.probes if beyond[element]]
        if probes:
            raise ValueError(f"{label}: probe '{probes[0]}' lies in it or beyond it, where the element fields read 0 "
                             '(the layer holds the mapped field): place it inside the modelled region')
        refuse_hidden_surfaces(self.step_recorders, beyond, label)
        self._net_zero = (not self.axisymmetric and any(conductor.driven for conductor in self.conductors)
                          and not any(sign < 0 for sign in self.mirror_faces.values()))

    def _check_net_current(self, currents, time) -> None:
        """ValueError when the drawn transport currents (A) of a step beside the layer do not sum to zero (_net_zero:
        planar, no odd mirror plane): their field would reach infinity with a divergent inductance."""
        if not self._net_zero:
            return
        circuit = bool(self._circuit_rows.size)
        scale = float(np.abs(currents).sum())
        net = float(currents.sum())
        if abs(net) > (self.tolerance if circuit else 1e-12) * scale + (CIRCUIT_CURRENT_ATOL if circuit else 0.0):
            raise ValueError(f'{self._label()}: the transport currents beside the infinite-element layer sum to '
                             f'{net:.6g} A in the window at t = {time:.9g} s: a net current in planar 2D has a '
                             'field decaying as 1 / r and a logarithmically divergent inductance (no open-space '
                             'limit). Give the conductors currents summing to zero at every time (a go and a return '
                             'conductor), or truncate the window without the layer')

    def _bind_saturable(self, mu_xx, mu_yy):
        """SaturableMass of the saturating window elements (J_s > 0 with mu_dc > 1, isotropic; bh_curve masks), None
        without one: the Whitney functions at the points of the rule exact for the (r-weighted) Whitney mass (planar
        degree 2, axisymmetric degree 3: r is linear), weights 2 |K| w_q (x r_q axisymmetric). Those in the
        infinite-element layer (a bh_curve: or beyond it) are refused, overridden they stay the layer's linear air."""
        polarization = (self._host_material(SATURATION_ARRAY)
                        if SATURATION_ARRAY in self.domain.materials.property_names() else None)
        tables = [(mask[self.elements], curve) for mask, curve in self._bh_curves]
        positions, curve_index = saturating_elements(self._label(), np.stack([mu_xx, mu_yy], axis=1), polarization,
                                                     tables)
        hidden = np.isin(positions, self._hidden_positions)
        if hidden.any():
            if np.isin(positions, self._layer_positions).any() or (curve_index[hidden] >= 0).any():
                model_check_of(self.domain).refuse(
                    f'{self._label()}: a saturating material or bh_curve reaches the infinite-element layer or the '
                    'elements beyond it: the layer is linear air; keep it inside', 'the part in the layer or beyond it '
                    'is taken as air: the field it would draw outside the modelled region is missing')
            positions, curve_index = positions[~hidden], curve_index[~hidden]
        if positions.size == 0:
            return None
        return SaturableMass(positions, self._element_dofs[positions], *self._mass_points(positions), mu_xx[positions],
                             np.zeros(positions.size) if polarization is None else polarization[positions],
                             curve_index, [curve for _, curve in tables], self._label())

    def _mass_points(self, positions) -> tuple:
        """(Whitney functions (p, q, 3, 2), weights (p, q)) at the points of the rule exact for the (r-weighted) Whitney
        mass of the elements at `positions` (_bind_saturable)."""
        rule = triangle_rule(3 if self.axisymmetric else 2)
        xi, eta = rule.points[:, 0], rule.points[:, 1]
        lam = np.stack([1.0 - xi - eta, xi, eta], axis=1)                  # (q, 3) barycentric (symmetric rule)
        grads = self._grads[positions]
        basis = self._signs[positions][:, None, :, None] * (lam[None, :, _A, None] * grads[:, None, _B, :]
                                                            - lam[None, :, _B, None] * grads[:, None, _A, :])
        weights = 2.0 * self._area[positions, None] * rule.weights[None, :]
        if self.axisymmetric:
            weights = weights * (self._corner_radius[positions] @ lam.T)   # x r at the points
        return basis, weights

    def _bind_mirror_masks(self) -> None:
        """Dof masks of the even (+1: H_t = 0 held) and odd (-1: natural) model mirror planes."""
        self._mirror_even = np.zeros(self.dofs.n_dofs, dtype=bool)
        self._mirror_odd = np.zeros(self.dofs.n_dofs, dtype=bool)
        for face, sign in self.mirror_faces.items():
            (self._mirror_even if sign > 0 else self._mirror_odd)[self._face_dofs[face]] = True

    def _touched(self, positions) -> set:
        """Model mirror faces with an edge of the window elements at `positions`."""
        if not self.mirror_faces:
            return set()
        reached = np.zeros(self.dofs.n_dofs, dtype=bool)
        reached[self._element_dofs[positions].ravel()] = True
        return {face for face in self.mirror_faces if reached[self._face_dofs[face]].any()}

    def _bind_held(self) -> None:
        """Held dofs (outer edges that are not natural: magnetic insulation, odd mirror planes, the axisymmetric axis;
        nor tied: the periodic cuts; beside infinite elements also the far-field edges, _far_field_dofs), the
        identity-row mask of the tangent, the applied profile of the external field per unit waveform (0 on
        perfect-magnetic-conductor, symmetry and even mirror edges and off the modelled region beside infinite
        elements: there the field is applied at infinity, _bind_infinite_external), the periodic reduction over all
        dofs; ValueError on contradicting face conditions or an external field that is no image of itself."""
        self._bind_periodic()
        stray = self._symmetry & ~self._mirror_even
        if stray.any():
            raise ValueError(f'{self._label()}: {int(stray.sum())} symmetry edges lie on no even mirror face (scripts: '
                             'set_mirror_faces({face: 1}) for each symmetry face)')
        for clash, text in ((self._mirror_even & self._insulated, 'magnetic insulation on an even mirror plane'),
                            (self._mirror_odd & self._pmc, 'a perfect magnetic conductor on an odd mirror plane'),
                            (self._axis & (self._insulated | self._pmc | self._symmetry),
                             'a face condition on the axisymmetric axis x_lo (natural by the r weight)')):
            if clash.any():
                raise ValueError(f'{self._label()}: {text} ({int(clash.sum())} edges)')
        natural = self._insulated | self._mirror_odd | self._axis
        zero = self._pmc | self._mirror_even
        held = np.zeros(self.dofs.n_dofs, dtype=bool)
        held[self._outer_dofs] = True
        held &= ~(natural | self._cut)
        far = self._far_field_dofs(natural)
        held[far] = True
        self._held = np.flatnonzero(held)
        self._free = ~held
        # every outer edge held: loops must close (beside infinite elements the outer surface holds the reduced field)
        self._closed = self._infinite is None and not (natural | self._cut)[self._outer_dofs].any()
        local_free = self._free[self._element_dofs].astype(np.float64)
        self._block_mask = local_free[:, :, None] * local_free[:, None, :]
        mesh = self.domain.mesh
        edges = mesh.edges[self.dofs.global_ids[self._held]].astype(np.int64)
        self._held_low = mesh.points[edges[:, 0]].astype(np.float64)
        self._held_high = mesh.points[edges[:, 1]].astype(np.float64)
        self._applied = ~zero[self._held]   # held at the applied field (else 0)
        if self._infinite is not None:   # only the modelled region's faces hold the total field (the layer: reduced)
            inner = np.zeros(self.dofs.n_dofs, dtype=bool)
            inner[self._element_dofs[self._inner_positions].ravel()] = True
            self._applied &= inner[self._held]
        self._external_profile = np.zeros(self._held.size)
        if self.external is not None:
            field_strength = np.array(self.external.flux) / MU0
            if self.axisymmetric and field_strength[0] != 0.0:
                raise ValueError(f"{self._label()}: an axisymmetric external field is axial only (B_x = B_r must be 0, "
                                 f"external_field '{self.external.name}' has {self.external.flux[0]:g} T)")
            # J and E_z parity as the 2D A_z (even: B normal to the plane, odd: along it)
            check_external_field(self.mirror_faces, self.external.flux, 'vector_2d', self._label())
            from ...fem.periodic_constraints import IMAGE_RTOL, uniform_image_misfit
            for condition, *_ in self._periodic_conditions:
                misfit = uniform_image_misfit(condition.symmetry, condition.sign, self.external.flux)
                if misfit > IMAGE_RTOL:
                    raise ValueError(f"{self._label()}: external_field '{self.external.name}' {self.external.flux} T "
                                     f'is no image of itself under periodic condition {condition.name!r} (sign x the '
                                     f'rotated field differs by {misfit:.3g} relative): the cut faces are tied, the '
                                     'held faces would contradict them. A periodic translation takes any uniform '
                                     'field, a half-turn antiperiodic sector too; otherwise the field must be 0')
            self._external_profile = np.where(self._applied, (self._held_high - self._held_low) @ field_strength, 0.0)
        # ccw orientation of each outer edge (its one window element's sign): circulations of held profiles
        self._orientation = scatter_local(self.dofs.n_dofs, self._element_dofs, self._signs)[self._held]
        if self._closed and self.external is not None:
            closure = float(self._orientation @ self._external_profile)
            if abs(closure) > CLOSURE_TOLERANCE * max(float(np.abs(self._external_profile).sum()), 1e-300):
                model_check_of(self.domain).refuse(
                    f"{self._label()}: external_field '{self.external.name}' with the perfect magnetic conductor / "
                    f'symmetry faces leaves a circulation of {closure * MU0:.6g} T m around the window (a net current '
                    'through it): use magnetic_insulation on a face, or a field the held faces close',
                    f'a net current of {abs(closure):.6g} A x the waveform flows through the window: '
                    'in the conducting parts without a conductor feature, else in the air at air_resistivity; its '
                    'field and loss are part of the result')
        self._bind_infinite_external(natural, zero)

    def _far_field_dofs(self, natural) -> np.ndarray:
        """Int64 dofs held at the far field 0 beside infinite elements (empty without): every edge of the elements
        beyond the layer's outer surface and the layer's outer window edges on that surface (a cartesian layer's outer
        faces); ValueError when magnetic insulation or an odd mirror plane lies on that surface."""
        if self._infinite is None:
            return np.zeros(0, dtype=np.int64)
        beyond = np.unique(self._element_dofs[self._beyond_positions])
        candidates = np.intersect1d(np.unique(self._element_dofs[self._layer_positions]), self._outer_dofs)
        mesh = self.domain.mesh
        ends = mesh.edges[self.dofs.global_ids[candidates]].astype(np.int64)
        middle = 0.5 * (mesh.points[ends[:, 0]] + mesh.points[ends[:, 1]]).astype(np.float64)
        surface = candidates[self._infinite.on_outer_surface(middle)]
        bad = surface[natural[surface] & ~self._axis[surface]]
        if bad.size:
            raise ValueError(f'{self._label()}: {bad.size} edges of the outer surface of the infinite-element layer '
                             'carry magnetic insulation or an odd mirror plane: the far field (H_t = 0) is held there; '
                             'remove the face condition from the stretched faces')
        return np.union1d(beyond, surface).astype(np.int64)

    def _bind_infinite_external(self, natural, zero) -> None:
        """The external field applied at infinity beside the infinite-element layer (module header): the unit lift g =
        H0 . (p_hi - p_lo) on the interface edges (the modelled region's edges shared with the layer), its J per layer
        element, M_layer g, g . M_layer g and the interface load (curl sign x s_K int_e E0 W_e . t (r) dl per unit
        rate of f: planar E0 / f' = B_y (x - c_x) - B_x (y - c_y) at the edge midpoint, axisymmetric -B_z (r_a^2 + r_a
        r_b + r_b^2) / 6); None without both. ValueError when E0 does not vanish on a natural face (magnetic
        insulation, odd mirror plane; not the axis) or the field runs along a held-at-zero face of the modelled region
        (perfect magnetic conductor, even mirror plane)."""
        self._lift_unit = self._lift_current = self._lift_mass = self._interface_load = self._lift_load = None
        self._lift_energy = 0.0
        if self._infinite is None or self.external is None:
            return
        label = f"{self._label()}: external_field '{self.external.name}' beside infinite elements"
        flux = np.array(self.external.flux, dtype=np.float64)
        field_strength = flux / MU0
        mesh = self.domain.mesh
        n_dofs = self.dofs.n_dofs
        ends = mesh.edges[self.dofs.global_ids].astype(np.int64)
        low, high = mesh.points[ends[:, 0]].astype(np.float64), mesh.points[ends[:, 1]].astype(np.float64)
        extent = float(np.max(np.ptp(mesh.points, axis=0)))
        strength = float(np.hypot(*flux))
        if self.axisymmetric:   # int_e E0 W_e . t r dl per unit f', E0 = -B_z r / 2 (W_e . t = 1 / |e|)
            electric = -flux[1] * (low[:, 0] ** 2 + low[:, 0] * high[:, 0] + high[:, 0] ** 2) / 6.0
            tolerance = 1e-9 * strength * extent ** 2
        else:                   # E0 / f' at the midpoint (linear along the edge)
            center_x, center_y = self._infinite.center
            middle = 0.5 * (low + high)
            electric = flux[1] * (middle[:, 0] - center_x) - flux[0] * (middle[:, 1] - center_y)
            tolerance = 1e-9 * strength * extent
        open_faces = self._outer_dofs[(natural & ~self._axis)[self._outer_dofs]]
        stray = open_faces[np.abs(electric[open_faces]) > tolerance]
        if stray.size:
            raise ValueError(f'{label}: the applied field induces E0 = mu0 df/dt (H0_y (x - c_x) - H0_x (y - c_y)) '
                             f'(axisymmetric -mu0 df/dt H0_z r / 2) on {stray.size} magnetic insulation / odd mirror '
                             'edges, which hold E = 0: a natural face needs the field along it and the layer centre on '
                             'its line (axisymmetric: no natural face but the axis)')
        inner = np.unique(self._element_dofs[self._inner_positions])
        crossing = inner[zero[inner]]
        along = np.abs((high[crossing] - low[crossing]) @ field_strength)
        lengths = np.linalg.norm(high[crossing] - low[crossing], axis=1)
        if (along > 1e-9 * float(np.hypot(*field_strength)) * lengths).any():
            raise ValueError(f'{label}: the applied field runs along a perfect magnetic conductor / symmetry face of '
                             'the modelled region (held H_t = 0): with infinite elements the field must cross every '
                             'such face at right angles')
        layer_local = self._element_dofs[self._layer_positions]                # (l, 3)
        interface = np.intersect1d(inner, np.unique(layer_local))
        lift = np.zeros(n_dofs)
        lift[interface] = (high[interface] - low[interface]) @ field_strength
        on_interface = np.isin(layer_local, interface)
        load = scatter_local(n_dofs, layer_local, np.where(on_interface, self._curl_sign * self._signs[
            self._layer_positions] * electric[layer_local], 0.0))
        current = np.zeros(self.elements.size)
        current[self._layer_positions] = np.einsum('lk,lk->l', lift[layer_local],
                                                   self._curl_weights[self._layer_positions])
        mass = scatter_local(n_dofs, layer_local, np.einsum('lij,lj->li', MU0 * self._layer_mass_unit,
                                                            lift[layer_local]))
        self._lift_unit, self._lift_current, self._lift_mass, self._interface_load = lift, current, mass, load
        self._lift_load = load - mass
        self._lift_energy = float(lift @ mass)

    def _bind_periodic(self) -> None:
        """The cut faces against the other face conditions and the mirror planes (ValueError), and the reduction x = P
        y over all dofs (None without a condition): held dofs are never tied, so they stay their own roots."""
        self._reduction = None
        if self._ties is None:
            return
        planes = sorted(self.periodic_faces & set(self.mirror_faces))
        if planes:
            raise ValueError(f"{self._label()}: the periodic cut(s) {', '.join(planes)} are model mirror planes")
        if self.sector_rotation and self.mirror_faces:
            raise ValueError(f'{self._label()}: a rotational sector condition combines with no mirror plane '
                             f"({', '.join(sorted(self.mirror_faces))}: the images would not tile the full model)")
        clash = self._cut & (self._insulated | self._pmc | self._symmetry | self._axis)
        if clash.any():
            raise ValueError(f'{self._label()}: {int(clash.sum())} periodic cut edges also carry a face condition '
                             '(magnetic insulation, perfect magnetic conductor, symmetry) or lie on the axis')
        self._reduction = self._ties.reduction(np.arange(self.dofs.n_dofs, dtype=np.int64))

    def _translations(self) -> list:
        """[(condition, destination dofs, source dofs)] of the periodic translations (paired edges)."""
        return [(condition, destination, source) for condition, destination, source, _ in self._periodic_conditions
                if condition.symmetry.kind == 'translation']

    def _tied_edges(self) -> list:
        """[(condition, destination dofs, source dofs, sign x orientation)] of every periodic condition."""
        return self._periodic_conditions

    def _edge_ends(self) -> tuple:
        """(dofs (k,), their mesh nodes (k, 2) lower, higher) of the window edges."""
        return np.arange(self.dofs.n_dofs), self.domain.mesh.edges[self.dofs.global_ids].astype(np.int64)

    def _through_bodies(self, conducting, axis, across) -> int:
        """Number of separate conducting bodies (elements joined by shared edges, also through the cut across `axis`)
        outside every conductor feature: all run along z without end, a conductor feature holds the net current of its
        body (0 beside periodic conditions); _bind_cut_drive."""
        free = conducting.copy()
        for conductor in self.transport_regions():
            free &= ~conductor.mask[self.elements]
        return row_labels(self._cut_images(axis)[self._element_dofs[free]])[1]

    def _natural_on(self, face) -> bool:
        """True when edges of a window face are natural (E = 0): magnetic insulation, an odd mirror plane, the axis."""
        return bool((self._insulated | self._mirror_odd | self._axis)[self._face_dofs[face]].any())

    def _cut_integral(self, face, axis) -> np.ndarray:
        """int W_e . e_axis dl over a window face (n_dofs): W_e . t = 1 / |e| on its own edge, the direction cosine."""
        dofs = self._face_dofs[face]
        ends = self.domain.mesh.edges[self.dofs.global_ids[dofs]].astype(np.int64)
        along = (self.domain.mesh.points[ends[:, 1]] - self.domain.mesh.points[ends[:, 0]]).astype(np.float64)
        out = np.zeros(self.dofs.n_dofs)
        out[dofs] = along[:, axis] / np.linalg.norm(along, axis=1)
        return out

    def _edge_dof_order(self, edges) -> np.ndarray:
        """Int64 dofs of mesh edges in their given order (Whitney degree 1: the dof's global id is its edge);
        ValueError for an edge off the window elements."""
        edges = np.asarray(edges, dtype=np.int64)
        ids = self.dofs.global_ids
        found = np.minimum(np.searchsorted(ids, edges), max(ids.size - 1, 0))
        if edges.size and not np.array_equal(ids[found], edges):
            raise ValueError(f'{self._label()}: a periodic face edge is not an edge of the window elements')
        return found.astype(np.int64)

    def _solve(self, matrix, rhs, revision, reference=0.0) -> np.ndarray:
        """Full-length solution of the tangent of `revision` (held rows identity) for a full-length right-hand side
        (zero on the held rows); with periodic ties the factor holds P^T K P: the right-hand side is restricted (P^T)
        and the solution prolonged (P: every tied edge = sign x its class root)."""
        reduction = self._reduction
        if reduction is None:
            return self._factor_solve(matrix, rhs, revision, reference)
        return reduction.prolong(self._factor_solve(matrix, reduction.restrict(rhs), revision, reference))

    def _bind_conductors(self, superconducting, sigma) -> None:
        """Per conductor: its positions, the constraint column C_c (support off the held edges and the other
        conductors; its edges on even mirror planes are held at 0 and leave it), the joined factor, centroid and
        the held-edge profile of its current and mirror images per unit drawn current (0 beside infinite elements: the
        layer carries the field, the outer surface holds 0); the external circuit's port columns of the conductors
        with drive 'circuit' (circuit_ports)."""
        from scipy.sparse import csr_array, vstack   # lazy
        taken = np.zeros(self.elements.size, dtype=np.int64)     # 1 + the number of the feature that holds it
        support = np.zeros(self.dofs.n_dofs, dtype=np.int64)
        features = {id(region): number for number, region in enumerate(self.transport_regions(), start=1)}
        driven = [conductor.name for conductor in self.conductors if conductor.driven]
        mirrored = self._mirror_even | self._mirror_odd
        layer = self._infinite is not None   # the layer carries the conductors' field to infinity: no held profile
        if driven and not layer:
            text = (f"{self._label()}: conductor '{driven[0]}' carries a transport current: every outer face that is "
                    'no mirror plane must hold the applied field (no magnetic_insulation or '
                    'perfect_magnetic_conductor), so the window edge circles the net current')
            if (self._pmc & ~mirrored)[self._outer_dofs].any():
                raise ValueError(text)
            if (self._insulated & ~mirrored)[self._outer_dofs].any():
                model_check_of(self.domain).refuse(text, INSULATED_RETURN)
        if driven and self.periodic_faces:
            raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current beside the "
                             f"periodic cut(s) {', '.join(sorted(self.periodic_faces))}: the window edge holds the "
                             'line field of its current, which would need the infinite row (or ring) of its periodic '
                             'copies; keep its current 0 (an isolated conductor) or model the whole device')
        images = self._image_maps()
        if driven and images is None:
            raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current between two mirror "
                             f"planes on one axis ({', '.join(sorted(self.mirror_faces))}): its images would form an "
                             'infinite row; model the window up to one plane per axis')
        columns, profiles = [], []
        for conductor in self.conductors:
            winding = conductor.winding
            owner = features[id(conductor if winding is None else winding)]   # the turns of a winding share elements
            positions = (np.flatnonzero(conductor.mask[self.elements]) if winding is None else conductor.positions)
            if not np.isin(taken[positions], (0, owner)).all():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' overlaps another conductor")
            conducting = superconducting[positions] | (sigma[positions] > 0.0)
            check_conducting(self, f"{self._label()}: conductor '{conductor.name}'", conducting,
                             'a superconductor or sigma_dc > 0', 'they keep the air_resistivity and carry almost no '
                             'current; the current flows in the others')
            taken[positions] = owner
            share = np.ones(positions.size) if winding is None else conductor.share
            column = self._curl_sign * scatter_local(self.dofs.n_dofs, self._element_dofs[positions],
                                                     self._signs[positions] * share[:, None])
            column[np.abs(column) < 1e-9] = 0.0   # interior edges cancel (exactly with whole elements)
            edges = np.flatnonzero(column)
            odd = [face for face, sign in self.mirror_faces.items()
                   if sign < 0 and np.isin(self._face_dofs[face], edges).any()]
            if odd:
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' reaches the mirror plane(s) "
                                 f"{', '.join(sorted(odd))}, where the current is odd (magnetic insulation): its image "
                                 'would carry the opposite current, which one conductor cannot. Keep it off the plane '
                                 '(its image is then a separate conductor), or use a symmetry face there')
            even = [face for face, sign in self.mirror_faces.items()
                    if sign > 0 and np.isin(self._face_dofs[face], edges).any()]
            on_plane = self._mirror_even[edges]
            column[edges[on_plane]] = 0.0     # held at 0: the plane closes the drawn half's circulation
            edges = edges[~on_plane]
            if edges.size == 0:
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' has no boundary inside the window")
            outside = ~self._free[edges] | (np.isin(edges, self._outer_dofs) & ~self._axis[edges])
            if outside.any():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' touches the window edge: keep it "
                                 'inside, with air around it (only the axis and even mirror planes may bound it)')
            if not np.isin(support[edges], (0, owner)).all():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' shares an edge with another conductor "
                                 '(join them in one feature: its domains are in parallel)')
            support[edges] = owner
            area = self._area[positions] * conducting * share   # the held field circles their centroid
            centre = (area @ self._centroids[positions]) / area.sum()
            conductor.positions, conductor.column, conductor.centre = positions, column, (float(centre[0]),
                                                                                         float(centre[1]))
            conductor.joined = touch_factor(self.mirror_faces, [face for face in even if face[0] in conductor.joins])
            profile = np.zeros(self._held.size)
            if conductor.driven and not layer:
                for reflect, sign in images:
                    profile += sign * self._loop_profile(reflect(centre))
                profile = np.where(self._applied, profile, 0.0)
                if self._closed and not self.axisymmetric:
                    circles = float(self._orientation @ profile)
                    if abs(circles - 1.0) > 1e-6:
                        raise ValueError(f"{self._label()}: the window edge circles conductor '{conductor.name}' "
                                         f'{circles:.6g} times (expected once): its centroid lies outside the window?')
            columns.append(csr_array(column[None, :]))
            profiles.append(profile)
        self._columns = vstack(columns, format='csr') if columns else csr_array((0, self.dofs.n_dofs))
        gram = (self._columns @ self._columns.T).toarray()   # diagonal without windings (disjoint supports)
        for winding in self.windings:
            winding.bind(self._label())
            rows = [self.conductors.index(turn) for turn in winding.turns]
            check_resolved(self._label(), winding, gram[np.ix_(rows, rows)])
        self._gram_inverse = np.linalg.inv(gram)   # C^T r = -mu-weighted least squares of the free residual
        self._conductor_profiles = np.array(profiles).reshape(len(profiles), self._held.size)
        self._circuit_rows = np.array([k for k, conductor in enumerate(self.conductors)
                                       if conductor.drive == 'circuit'], dtype=np.int64)
        self._circuit_mask = np.zeros(len(self.conductors), dtype=bool)
        self._circuit_mask[self._circuit_rows] = True
        # port k: rhs column [0 (n_dofs); e_c / joined (conductor rows); p_c / joined (held edges)] of circuit_solve's
        # layout, the device voltage -depth joined (column . x) = depth (-mu_c - p_c . nu) (circuit_ports)
        n_dofs, n_conductors = self.dofs.n_dofs, len(self.conductors)
        self._port_columns = {}
        for k in self._circuit_rows:
            conductor = self.conductors[k]
            column = np.zeros(n_dofs + n_conductors + self._held.size)
            column[n_dofs + k] = 1.0 / conductor.joined
            column[n_dofs + n_conductors:] = self._conductor_profiles[k] / conductor.joined
            if conductor.winding is None:
                self._port_columns[conductor.name] = column
            else:   # one current through every turn: the port voltage is the sum of theirs
                self._port_columns[conductor.winding.name] = (
                    self._port_columns.get(conductor.winding.name, 0.0) + column)

    def _image_maps(self):
        """[(reflect(point) -> point, sign)] of the identity and the mirror images across the model mirror planes
        (sign: the product of the plane signs); None with two planes on one axis (an infinite row of images)."""
        x0, y0, x1, y1 = (float(value) for value in self.domain.mesh.window)
        lines = {'x_lo': (0, x0), 'x_hi': (0, x1), 'y_lo': (1, y0), 'y_hi': (1, y1)}
        planes = {}
        for face, sign in self.mirror_faces.items():
            axis, coordinate = lines[face]
            if axis in planes:
                return None
            planes[axis] = (coordinate, sign)
        maps = [((), 1)]
        for axis, (coordinate, sign) in planes.items():
            maps += [(reflections + ((axis, coordinate),), image_sign * sign) for reflections, image_sign in maps]

        def reflector(reflections):
            def reflect(point):
                point = np.array(point, dtype=np.float64)
                for axis, coordinate in reflections:
                    point[axis] = 2.0 * coordinate - point[axis]
                return point
            return reflect
        return [(reflector(reflections), sign) for reflections, sign in maps]

    def _loop_profile(self, centre) -> np.ndarray:
        """Circulation along each held edge of the field of a unit current at `centre`: planar a line current along +z
        (exact, d_theta / 2 pi), axisymmetric a coaxial loop of radius r_c at z_c along +phi (Gauss-Legendre over the
        edge of the elliptic-integral field H = (1 / 2 pi alpha^2 beta) ([z (a^2 + rho^2 + z^2) E - alpha^2 K] / rho,
        (a^2 - rho^2 - z^2) E + alpha^2 K), z from the loop plane)."""
        if not self.axisymmetric:
            start, end = self._held_low - centre, self._held_high - centre
            angle = np.arctan2(start[:, 0] * end[:, 1] - start[:, 1] * end[:, 0], np.einsum('ec,ec->e', start, end))
            return angle / (2.0 * math.pi)
        from scipy.special import ellipe, ellipk
        radius = float(centre[0])
        nodes, weights = np.polynomial.legendre.leggauss(RING_GAUSS_POINTS)
        fractions = 0.5 * (nodes + 1.0)
        span = self._held_high - self._held_low                                  # (e, 2)
        points = self._held_low[:, None, :] + fractions[None, :, None] * span[:, None, :]
        rho, height = points[..., 0], points[..., 1] - float(centre[1])
        squares = radius ** 2 + rho ** 2 + height ** 2
        alpha2 = squares - 2.0 * radius * rho
        beta2 = squares + 2.0 * radius * rho
        if not (alpha2 > 0.0).all():
            raise ValueError(f'{self._label()}: a held edge passes through the ring of a transport conductor')
        parameter = 1.0 - alpha2 / beta2
        first, second = ellipk(parameter), ellipe(parameter)
        scale = 1.0 / (2.0 * math.pi * alpha2 * np.sqrt(beta2))
        axial = scale * ((radius ** 2 - rho ** 2 - height ** 2) * second + alpha2 * first)
        with np.errstate(divide='ignore', invalid='ignore'):
            radial = np.where(rho > 0.0, scale * height * (squares * second - alpha2 * first) / rho, 0.0)
        along = radial * span[:, None, 0] + axial * span[:, None, 1]            # H . (p_hi - p_lo) per point
        return along @ (0.5 * weights)

    # --- time stepping --------------------------------------------------------
    def _law(self, current, critical) -> tuple:
        """(E, dE/dJ) per window element at J: rho J on the linear elements, superconductor.parallel_law on the
        superconductors (overflow gives inf: the caller rejects it)."""
        electric = self._rho * current
        slope = self._rho.copy()
        positions = self._sc_positions
        if positions.size:
            resistivity, slope[positions] = parallel_law(np.abs(current[positions]), critical, self._sc_index,
                                                         self._sc_field, self._sc_normal)
            with np.errstate(over='ignore', invalid='ignore'):
                electric[positions] = resistivity * current[positions]
        return electric, slope

    def _current(self, values, offset=None) -> np.ndarray:
        """J per window element of h (minus offset: the lift's J f J(g) of an infinite-element layer, which reads
        the reduced field)."""
        current = np.einsum('mk,mk->m', values[self._element_dofs], self._curl_weights)
        return current if offset is None else current - offset

    def _tangent(self, scale, slope, magnetic=None) -> tuple:
        """(tangent, coupling): the SPD tangent (c0 / dt) (M + the saturable elements' sum_q w_q W_i . dB/dH W_j) + sum
        w_K dE/dJ c c^T with the held rows and columns replaced by the identity (x the mean free diagonal); coupling =
        its unmasked columns K[:, held] (CSC) when a conductor has drive 'circuit' (the held profile moves with the
        circuit current: circuit_solve), else None."""
        blocks = scale * self._mass_blocks + slope[:, None, None] * self._curl_outer
        if magnetic is not None:
            blocks[self._saturable.positions] += scale * self._saturable.tangent(magnetic[1])
        coupling = None
        if self._circuit_rows.size and self._held.size:   # one assembly: the coupling, then the held rows / columns out
            matrix = blocks_csr(self.dofs, self._rows, blocks)
            coupling = matrix.tocsc()[:, self._held]
            held = ~self._free
            entry_rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
            matrix.data[held[entry_rows] | held[matrix.indices]] = 0.0   # = the _block_mask sum, explicit zeros kept
        else:
            blocks *= self._block_mask
            matrix = blocks_csr(self.dofs, self._rows, blocks)
        diagonal = matrix.diagonal()
        if self._held.size:
            diagonal[self._held] = float(np.mean(diagonal[self._free])) if self._free.any() else 1.0
        matrix.setdiag(diagonal)
        if self._reduction is not None:   # the factor's operator: P^T K P on the tie classes' roots (_solve)
            matrix = self._reduction.reduce(matrix)
        return matrix, coupling

    def _attempt(self, time, dt, dt_previous, coefficients=None) -> _HStep:
        """One step of the scheme to `time` (no committed state changes; the conductors' circuit currents are back at
        their committed values on an exception, else in the step's `saved` for _discard): Newton with the transport
        multipliers and the exact convex line search; FieldNotConverged on failure. coefficients: the external
        circuit's StageCoefficients of this step (their c must be the field's c0 / dt); with conductors of drive
        'circuit' every Newton iteration first solves the linearised field with the circuit closed (FieldCircuit:
        the Schur complement of the saddle system gives the conductors' impedance), converging when that step is
        within the tolerance and the circuit currents settled (a linear field: one coupled solve), else lifts the
        field onto the new circuit currents and takes the constrained Newton step with its line search;
        CircuitNotConverged when the circuit's Newton fails."""
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, self.time_scheme)
        scale = c0 / dt
        if coefficients is not None and abs(coefficients.c - scale) > 1e-12 * scale:
            raise RuntimeError(f'{self._label()}: the circuit stage (c = {coefficients.c:.9g} 1/s) and the field step '
                               f'(c0 / dt = {scale:.9g} 1/s) use different time schemes')
        history = weight * self.values
        lift_history = weight * self._lift_factor   # the committed f of an applied field that enters as a load
        flux_history = weight * self._flux          # b, not M h: B is conserved when the permeability changed
        if weight_previous:
            if len(self._history) < 2:
                raise RuntimeError(f'{self._label()}: a BDF2 step without the previous step in the history')
            history = history + weight_previous * self._history[1][1]
            lift_history += weight_previous * self._history[1][2]
            flux_history = flux_history + weight_previous * self._history[1][3]
        magnet = self._magnet_terms(time, weight, weight_previous)
        saved = [conductor.circuit_current for conductor in self.conductors]
        try:
            return self._newton(time, dt, scale, history, flux_history, coefficients, saved, lift_history, magnet)
        except Exception:
            for conductor, current in zip(self.conductors, saved):
                conductor.circuit_current = current
            raise

    def _newton(self, time, dt, scale, history, flux_history, coefficients, saved, lift_history,
                magnet) -> _HStep:
        """The Newton loop of _attempt (history, flux_history, lift_history: w_n and w_prev combinations of the
        committed h, b and external-field factors f; magnet: h_common._magnet_terms or None)."""
        mass_history = flux_history / dt
        if magnet is not None:   # b of the step holds s L too: (c0 / dt) s L on the right-hand side
            mass_history = mass_history - scale * magnet[0]
        lift, rate = self._drive_rate(time, scale, lift_history / dt)
        offset = None
        if self._lift_unit is not None:   # external field beside infinite elements: the layer reads h - f g
            offset = lift * self._lift_current
            mass_history = mass_history - rate * self._lift_load   # + rate (interface load - M_layer g)
        if self._cut_load is not None:   # external field along periodic cuts: the E jump's load
            mass_history = mass_history + rate * self._cut_load
        critical = self._critical(time)
        values = self.values.copy()
        if len(self._history) >= 2 and self._nonlinear:   # linear predictor from the last two committed states
            (t_now, h_now, *_), (t_before, h_before, *_) = self._history[:2]
            if t_now > t_before:
                values = values + (time - t_now) / (t_now - t_before) * (h_now - h_before)
        values[self._held] = self._held_values(time)
        currents = self._drawn_currents(time)
        columns = self._columns
        coupled = self.circuit is not None   # (also without circuit-driven conductors: the circuit steps along)
        if coupled and coefficients is None:
            raise RuntimeError(f'{self._label()}: a step with an external circuit needs its stage coefficients')
        lifted = not columns.shape[0]
        exits = NewtonExits(self, coupled)
        iterations = 0
        converged = False
        while iterations < self.max_iterations:
            iterations += 1
            current = self._current(values, offset)
            electric, slope = self._law(current, critical)
            magnetic = self._magnetic(values)
            residual = self._residual(values, scale, mass_history, electric, magnetic)
            matrix, revision = self._operator(scale, slope, magnetic)
            if coupled:   # the linearised field with the circuit closed: the step and the new circuit currents
                before = currents[self._circuit_rows].copy()
                step = self._coupled_step(values, residual, currents, time, dt, coefficients, matrix, revision)
                currents = self._drawn_currents(time)
                after = currents[self._circuit_rows]
                size = float(np.abs(step).max(initial=0.0))
                if not math.isfinite(size):
                    raise FieldNotConverged(f'{self._label()}: non-finite coupled Newton step at t = {time:.9g} s')
                peak = max(float(np.abs(after).max(initial=0.0)), float(np.abs(before).max(initial=0.0)))
                settled = (float(np.abs(after - before).max(initial=0.0))
                           <= self.tolerance * peak + CIRCUIT_CURRENT_ATOL)
                if exits.coupled_step(iterations, size, values, settled):
                    values = values + step   # (a linear field: Phi quadratic, the coupled step is exact)
                    converged = True
                    break
                lifted = False
            if not lifted:   # onto the transport currents along the inductive (K-orthogonal) correction
                self._step_operator = (matrix, revision)
                target = self._held_values(time) - values[self._held]
                correction, _ = self._saddle(np.zeros(values.size), currents - columns @ values, target)
                values = values + correction
                lifted = True
                current = self._current(values, offset)
                before = slope[self._sc_positions]
                electric, slope = self._law(current, critical)
                magnetic = self._magnetic(values)
                residual = self._residual(values, scale, mass_history, electric, magnetic)
                if self._stiffened(before, slope[self._sc_positions]):   # a start above J_c: the tangent at the new J
                    matrix, revision = self._operator(scale, slope, magnetic)
            free_residual = np.where(self._free, residual, 0.0)
            # a kept-factor re-solve is judged against the state (max |h|: the convergence test's scale)
            update = self._solve(matrix, -free_residual, revision, reference=float(np.abs(values).max(initial=0.0)))
            if columns.shape[0]:
                responses, schur = self._responses(matrix, revision)
                multipliers = self._solve_multipliers(schur, columns @ update - (currents - columns @ values))
                update = update - responses.T @ multipliers
            update[~self._free] = 0.0
            size = float(np.abs(update).max(initial=0.0))
            if not math.isfinite(size):
                raise FieldNotConverged(f'{self._label()}: non-finite Newton update at t = {time:.9g} s')
            action = exits.full_step(iterations, size, values)
            if action is not None:   # (coupled: only the settled circuit test ends the step, RETRY)
                values = values + update
                if action == CONVERGED:
                    converged = True
                    break
                continue
            action = exits.energy_floor(float(update @ free_residual))
            if action == CONVERGED:
                converged = True
                break
            if action == RETRY:   # a round-off update: dropped, the next coupled step decides
                continue
            alpha = self._line_search(values, update, current, electric, free_residual, scale, critical, time,
                                      magnetic)
            values = values + alpha * update
        self._newton_iterations += iterations
        if not converged:
            raise FieldNotConverged(f'{self._label()}: Newton did not converge in {self.max_iterations} iterations at '
                                    f't = {time:.9g} s (dt {dt:.3g} s)')
        current = self._current(values, offset)
        electric, _ = self._law(current, critical)
        magnetic = self._magnetic(values)
        residual = self._residual(values, scale, mass_history, electric, magnetic)
        free_residual = np.where(self._free, residual, 0.0)
        multipliers = (-self._gram_inverse @ (columns @ free_residual) if columns.shape[0] else np.zeros(0))
        reactions = residual[self._held]
        voltages = self.depth * (self._conductor_profiles @ reactions - multipliers)
        held_power = float(values[self._held] @ reactions)
        saturable = self._saturable_step(magnetic)
        hysteresis = self._pending_hysteresis(magnetic)
        self._check_net_current(currents, time)
        layer = None
        if self._cut_load is not None:   # the applied field's input through the periodic cuts
            layer = (dt * rate * float(self._cut_load @ values), 0.0)
        if offset is not None:   # the layer holds r = h - f g: its stored energy, work and the applied field's input
            change = scale * dt * values - history                          # c0 h - hist
            weighted = float(self._lift_mass @ change)                      # g . M_layer (c0 h - hist)
            reduced = float((values - lift * self._lift_unit) @ self._lift_mass)   # r . M_layer g
            curl = float((self._weight * electric) @ self._lift_current)    # g . K_layer r per unit f
            boundary = float(self._interface_load @ values)
            # input: - dt [f g . M_layer (c0 r - hist_r) / dt + f g . K_layer r + rate L . h]; work: r in the layer
            supplied = lift * weighted - dt * rate * lift * self._lift_energy + dt * (lift * curl + rate * boundary)
            layer = (-supplied, -(dt * rate * reduced + lift * weighted))
        return _HStep(time, dt, values, flux_history, scale, current, electric, critical, currents, multipliers,
                      voltages, held_power, iterations, saturable, saved, lift, layer, magnet, hysteresis)

    def _coupled_step(self, values, residual, currents, time, dt, coefficients, matrix, revision) -> np.ndarray:
        """Newton step (n_dofs: the held edges' moves included) of the linearised field with the external circuit
        closed (FieldCircuit.solve_transient over circuit_solve's saddle system; the conductors' circuit_current
        updated): right-hand side [-r; I_c - C_c . h (circuit rows: -C_c . h, the current enters by the port); the
        held targets without the circuit conductors - h_held]."""
        self._step_operator = (matrix, revision)
        if self._noticed_revision != revision:   # the circuit's cached port responses are keyed by the operator
            self.circuit.operator_changed(('h', revision))
            self._noticed_revision = revision
        self._solve_reference = float(np.abs(values).max(initial=0.0))
        rows = np.where(self._circuit_mask, 0.0, currents) - self._columns @ values
        held = self._held_values(time, circuit=False) - values[self._held]
        solution = self.circuit.solve_transient(self, None, np.concatenate((-residual, rows, held)), time, dt,
                                                coefficients=coefficients)
        return np.real(np.asarray(solution[:values.size], dtype=np.float64))

    def _saddle(self, rows, constraint, held, reference=0.0) -> tuple:
        """(dh (n_dofs), mu (k)) of the saddle system of the current tangent (_step_operator): K dh + C mu + B nu =
        rows (free rows; B the held-edge selector), C^T dh = constraint, dh_held = held: dh_free = u - Z mu with u =
        K_ff^-1 (rows - K_fh held), mu = S^-1 (C^T u - constraint) (Z = K^-1 C, S = C^T Z: _responses). A nonzero
        `held` needs the unmasked coupling (_held_coupling)."""
        matrix, revision = self._step_operator
        free_rows = np.where(self._free, rows, 0.0)
        if held.size and np.any(held):
            if self._held_coupling is None:
                raise RuntimeError(f'{self._label()}: a held-edge move without the tangent coupling (only conductors '
                                   "of drive 'circuit' move the held profile within a step)")
            free_rows = free_rows - np.where(self._free, self._held_coupling @ held, 0.0)
        step = (self._solve(matrix, free_rows, revision, reference=reference) if np.any(free_rows)
                else np.zeros(free_rows.size))
        multipliers = np.zeros(self._columns.shape[0])
        if multipliers.size:
            responses, schur = self._responses(matrix, revision)
            multipliers = self._solve_multipliers(schur, self._columns @ step - constraint)
            step = step - responses.T @ multipliers
        step[~self._free] = 0.0
        step[self._held] = held
        return step, multipliers

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(conductor, column, voltage_scale, series, offset)] of the conductors with drive 'circuit' in the layout of
        circuit_solve (column: e_c / joined on the conductor row, p_c / joined on the held edges: the circuit current
        of the joined conductor sets the drawn part's constraint and its held line-field profile), voltage_scale =
        -depth x joined: V = depth (-mu_c - p_c . nu) = depth (-lambda_c + p_c . R_held), the multiplier and the
        profile's reaction (the device's terminal voltage, the window edge its return path; images in parallel share
        it); no series term, no offset (the field's history is in the right-hand side)."""
        return [(conductor, self._port_columns[conductor.name], -self.depth * conductor.joined, 0.0, 0.0)
                for conductor in self.transport_regions() if conductor.drive == 'circuit']

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution x = [dh (n_dofs); mu (conductors); nu (held edges)] of the saddle system of the current Newton
        tangent for rhs = [a (n_dofs); b (conductors); d (held edges)]: K dh + C mu + B nu = a (B the held-edge
        selector, K unmasked), C^T dh = b, dh_held = d (_saddle; nu = a_held - K[held, :] dh: minus the held rows'
        residual, the held reaction). Linear in rhs; symmetric, so port responses are reciprocal."""
        n_dofs, n_conductors = self.dofs.n_dofs, len(self.conductors)
        rhs = np.real(np.asarray(to_host(rhs), dtype=np.complex128)).astype(np.float64)
        rows, constraint, held = rhs[:n_dofs], rhs[n_dofs:n_dofs + n_conductors], rhs[n_dofs + n_conductors:]
        reference = self._solve_reference if np.any(rows) else 0.0   # a port column: judged on its own norm
        step, multipliers = self._saddle(rows, constraint, held, reference)
        reaction = rows[self._held] - (self._held_coupling.T @ step if self._held_coupling is not None
                                       else np.zeros(self._held.size))
        return np.concatenate((step, multipliers, reaction))

    def _residual(self, values, scale, mass_history, electric, magnetic=None) -> np.ndarray:
        residual = scale * (self._mass @ values) - mass_history
        residual += scatter_local(self.dofs.n_dofs, self._element_dofs,
                                  (self._weight * electric)[:, None] * self._curl_weights)
        if magnetic is not None:
            residual += scatter_local(self.dofs.n_dofs, self._saturable.dofs, scale * magnetic[2])
        if not np.all(np.isfinite(residual)):
            raise FieldNotConverged(f'{self._label()}: non-finite residual (the power law overflowed: |J| >> J_c; '
                                    'a shorter step)')
        return residual

    def _operator(self, scale, slope, magnetic=None) -> tuple:
        """(tangent, revision), its held coupling in _held_coupling: a linear model keeps its operator while c0 / dt
        holds (operator_cache.scale_key: to round-off)."""
        if not np.all(np.isfinite(slope)):
            raise FieldNotConverged(f'{self._label()}: non-finite dE/dJ (the power law overflowed): a shorter step')
        if not self._nonlinear:
            if self._linear_key is not None and self._linear_key[0] == scale_key(scale):
                self._held_coupling = self._linear_key[3]
                return self._linear_key[1], self._linear_key[2]
            self._revision += 1
            matrix, self._held_coupling = self._tangent(scale, slope)
            self._linear_key = (scale_key(scale), matrix, self._revision, self._held_coupling)
            return matrix, self._revision
        self._revision += 1
        matrix, self._held_coupling = self._tangent(scale, slope, magnetic)
        return matrix, self._revision

    def _responses(self, matrix, revision) -> tuple:
        """(Z = K^-1 C as rows (k, n), S = C^T Z (k, k)) of the operator of `revision` (cached per revision)."""
        cached = self._response_cache
        if cached is not None and cached[0] == revision:
            return cached[1], cached[2]
        block = self._columns.toarray()
        if self._reduction is None and not kept_factor_pays(1 + len(block)):   # many turns: one block solve
            responses = self._factor_solve(matrix, block.T, revision, block=True).T
        else:
            responses = np.array([self._solve(matrix, column, revision) for column in block])
        responses[:, ~self._free] = 0.0
        schur = responses @ self._columns.T
        schur = 0.5 * (schur + schur.T)
        self._response_cache = (revision, responses, schur)
        return responses, schur

    def _line_search(self, values, update, current, electric, free_residual, scale, critical, time,
                     magnetic=None) -> float:
        """Exact minimum of the convex Phi along the update (with the vector Jiles-Atherton law, which has no potential,
        the point where the residual along the update vanishes: h_hysteresis): safeguarded 1D Newton on
        dPhi/dalpha = slope0 + alpha
        dh^T (c0/dt) M dh + sum w_K dJ (E(J + alpha dJ) - E(J)) + (c0/dt) sum_q w_q dH . (B(H + alpha dH) - B(H)) (the
        saturable and hysteretic points: the co-energy W along the direction), bracket grown to ALPHA_MAX;
        bisection when a Newton
        step leaves the bracket or does not halve the step before the last (rtsafe: a steep power law overshot by the
        Newton update would otherwise shrink alpha by only 1 / n per evaluation)."""
        slope0 = float(update @ free_residual)
        if not slope0 < 0.0:
            raise FieldNotConverged(f'{self._label()}: the Newton update is no descent direction at t = {time:.9g} s '
                                    f'(dPhi = {slope0:.3g})')
        curvature = scale * float(update @ (self._mass @ update))
        change = self._current(update)
        weighted = self._weight * change
        if magnetic is not None:
            mass, point_field, point_flux = self._saturable, magnetic[0], magnetic[1].flux
            point_change = mass.field(update)

        def derivatives(alpha):
            self._line_search_evaluations += 1
            trial_field, trial_slope = self._law(current + alpha * change, critical)
            with np.errstate(over='ignore', invalid='ignore'):
                first = slope0 + alpha * curvature + float(weighted @ (trial_field - electric))
                second = curvature + float((weighted * change) @ trial_slope)
            if magnetic is not None:
                along, bend = mass.line_terms(point_field, point_change, point_flux, alpha)
                first, second = first + scale * along, second + scale * bend
            return (first if math.isfinite(first) else math.inf), second

        low, high = 0.0, 1.0
        first, second = derivatives(high)
        while first < 0.0 and high < ALPHA_MAX:
            low, high = high, 2.0 * high
            first, second = derivatives(high)
        if first < 0.0:
            return high
        alpha = high
        moved = high - low   # the step before the last (rtsafe): Newton must at least halve it, else bisect
        for _ in range(LINE_SEARCH_ITERATIONS):
            if abs(first) <= LINE_SEARCH_TOLERANCE * abs(slope0):
                break
            if first < 0.0:
                low = alpha
            else:
                high = alpha
            if high - low <= 1e-12 * high:
                break
            proposal = alpha - first / second if math.isfinite(first) and second > 0.0 else -1.0
            # a power law far above its knee (dPhi ~ alpha^n) moves Newton by alpha / n only: bisect then
            previous, moved = moved, abs(proposal - alpha)
            if not (low < proposal < high) or 2.0 * moved > previous:
                proposal, moved = 0.5 * (low + high), 0.5 * (high - low)
            alpha = proposal
            first, second = derivatives(alpha)
        if not alpha > 0.0 or (first > 0.0 and alpha <= 1e-12):
            raise FieldNotConverged(f'{self._label()}: the line search found no decrease at t = {time:.9g} s')
        return alpha

    def _static_search(self, values, update, residual, magnetic) -> float:
        """_line_search of a static curl-free update (no current; scale 1: h_common._static_field)."""
        idle = np.zeros(self.elements.size)
        return self._line_search(values, update, idle, idle, residual, 1.0, self._critical(self.time), self.time,
                                 magnetic)

    def _accept(self, step) -> tuple:
        """Commit the step: the external circuit (returns its switches flipped at the step end, () without one), h,
        history, energies, region records, element fields."""
        flipped = () if self.circuit is None else self.circuit.commit()
        flux = self._mass @ step.values              # b of the step (with the saturable part below)
        energy_old = self._energies['magnetic_energy']   # as committed, with the permeability of its step
        energy_new = 0.5 * float(step.values @ flux) + self._lift_stored(step.values, step.lift)
        if step.saturable is not None:   # int H dB = H . B - W and b of the saturable points
            energy_new += step.saturable[0]
            flux = flux + step.saturable[1]
        if step.magnet is not None:   # s L of the magnets
            flux = flux + step.magnet[0]
        work = float(step.values @ (step.scale * flux - step.flux_history / step.dt)) * step.dt   # H . (c0 B - B_hist)
        supplied = 0.0
        if step.magnet is not None:   # what magnetises the magnets is input, not stored in H
            supplied = self._magnetising_work(step)
            work += supplied
        if step.layer is not None:   # the reduced field in the layer (_newton)
            layer_input, layer_work = step.layer
            supplied += layer_input
            work += layer_work
        density = step.field * step.current                     # W/m^3 per window element
        power = float(self._weight @ density)
        transport = float(-(step.multipliers @ step.currents)) if step.multipliers.size else 0.0
        energies = self._energies
        energies['input_energy'] += step.dt * (transport + step.held_power) + supplied
        energies['loss_energy'] += step.dt * power
        energies['loss_power'] = power
        self._loss_energy += step.dt * density   # the heat port's window (the infinite-element layer zeroed on take)
        work -= self._accept_hysteresis(step.hysteresis, self._weight)
        energies['numerical_dissipation'] += work - (energy_new - energy_old)
        energies['magnetic_energy'] = energy_new
        self._loss_time += step.dt
        for region in self.superconductors:
            loss = float(self._weight[region.positions] @ density[region.positions])
            region.record(step.time, loss, step.dt * loss)
        for conductor, current, multiplier, voltage in zip(self.conductors, step.currents, step.multipliers,
                                                           step.voltages):
            weight = self._weight[conductor.positions]
            loss = float((weight if conductor.winding is None else weight * conductor.share)
                         @ density[conductor.positions])
            conductor.current, conductor.multiplier = float(current), float(multiplier)
            conductor.voltage = float(voltage)
            conductor.record(step.time, loss, step.dt * loss)
        self.values = step.values
        self.time = step.time
        self._lift_factor = step.lift
        self.n_steps += 1
        self._peak = max(self._peak, float(np.abs(step.values).max(initial=0.0)))
        self._flux = flux
        self._remanent = None if step.magnet is None else step.magnet[0]
        self._history = [(step.time, step.values, step.lift, flux, self._remanent)] + self._history[:3]
        self._element_current = step.current
        self._set_fields(step, density)
        for recorder in self.step_recorders:
            recorder.record(self)
        return flipped

    def _lift_stored(self, values, factor) -> float:
        """The layer's stored-energy correction -f h . M_layer g + f^2 g . M_layer g / 2 (its energy of the reduced
        field h - f g); 0 without an external field beside infinite elements."""
        if self._lift_unit is None:
            return 0.0
        return -factor * float(values @ self._lift_mass) + 0.5 * factor * factor * self._lift_energy

    def _set_fields(self, step, density) -> None:
        """The element fields of the accepted step (0 in an infinite-element layer and beyond it)."""
        mean_field = np.einsum('mk,mkc->mc', step.values[self._element_dofs], self._mean_operator)
        current, electric = step.current, step.field
        hidden = self._hidden_positions
        if hidden.size:   # the mapped (reduced) field is no physical element value
            mean_field[hidden] = 0.0
            current, electric, density = current.copy(), electric.copy(), density.copy()
            current[hidden] = electric[hidden] = density[hidden] = 0.0
        flux = self._mu * mean_field
        self._add_remanence(flux, step)
        if step.saturable is not None:   # the (r-weighted) point mean of B(H)
            flux[self._saturable.positions] = step.saturable[2]
        self._mean_flux = flux
        ratio = np.zeros(self.elements.size)
        if self._sc_positions.size:
            ratio[self._sc_positions] = current_ratio(np.abs(step.current[self._sc_positions]), step.critical)
        for winding in self.windings:   # after the records of its turns (_accept)
            winding.record(step.time, ratio)
        columns = {'B_x': flux[:, 0], 'B_y': flux[:, 1], 'B_abs': np.hypot(flux[:, 0], flux[:, 1]),
                   'H_x': mean_field[:, 0], 'H_y': mean_field[:, 1], 'J_z': current, 'E_z': electric,
                   'q_loss': density, 'J_ratio': ratio}
        for name, values in columns.items():
            full = self._element_values[name]
            full[self.elements] = values
            self._state[name][...] = self.xp.asarray(full, dtype=DTYPE)

    def _magnetisation(self, positions, touched) -> tuple:
        """Magnetisation [A/m] of the region at `positions` joined with its images across the mirror planes it reaches
        (`touched`). Planar: the area mean (int (y - y_c) J dA, -int (x - x_c) J dA) / area about the centroid (on each
        reached plane), an image across a plane normal to x of sign s adding (1 + s) to the first and (1 - s) to the
        second part (normal to y the reverse). Axisymmetric: (0, pi int r^2 J dA / (2 pi int r dA)), the axial moment
        over the ring volume, x (1 + s) / 2 per reached z plane."""
        if self.axisymmetric:
            factor = 1.0
            for face in touched:
                factor *= 0.5 * (1.0 + self.mirror_faces[face])
            moment = float(self._r2_integral[positions] @ self._element_current[positions])
            return 0.0, factor * moment / (2.0 * float(self._weight[positions].sum()))
        area = self._area[positions]
        total = float(area.sum())
        centre = (area @ self._centroids[positions]) / total
        x0, y0, x1, y1 = (float(value) for value in self.domain.mesh.window)
        lines = {'x_lo': (0, x0), 'x_hi': (0, x1), 'y_lo': (1, y0), 'y_hi': (1, y1)}
        factors = [1.0, 1.0]   # of the parts with the lever arm along y (m_x) and along x (m_y)
        for face in touched:
            axis, coordinate = lines[face]
            sign = self.mirror_faces[face]
            centre[axis] = coordinate
            factors[0] *= 0.5 * (1.0 + sign) if axis == 0 else 0.5 * (1.0 - sign)
            factors[1] *= 0.5 * (1.0 - sign) if axis == 0 else 0.5 * (1.0 + sign)
        moment = area * self._element_current[positions]
        offset = self._centroids[positions] - centre
        return factors[0] * float(moment @ offset[:, 1]) / total, -factors[1] * float(moment @ offset[:, 0]) / total

    # --- helpers -------------------------------------------------------------
    def _mask(self, mask, what) -> np.ndarray:
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f'{self._label()}: {what} selects no window element')
        return mask

    def _outer(self, edges, what) -> np.ndarray:
        dofs = self.dofs.edge_dofs(np.unique(np.asarray(edges, dtype=np.int64)))
        if dofs.size == 0 or not np.isin(dofs, self._outer_dofs).all():
            raise ValueError(f'{self._label()}: {what} needs outer window edges')
        return dofs
