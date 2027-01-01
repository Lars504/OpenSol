"""magnetic_fields_h_transient_3d (MagneticHTransientFEMPhysics3D): the 3D H formulation of time-domain magnetics on a
tetrahedron mesh, for superconductors (isotropic E-J power law) and normal conductors in an applied uniform field, with
transport currents through conductors that cross the window or close on themselves (rings), model mirror planes,
periodic / sector conditions and an infinite-element layer.

Unknowns: H on lowest-order Nedelec (Whitney) edges of the window tetrahedra, one circulation h_e per edge
(fem.dofs3d.nedelec_dofs_3d degree 1, along the lower -> higher node: elements keep ascending nodes, so no signs).
J = curl H is constant per element: J_K = sum_k h_k curl W_k, curl W_ab = 2 grad L_a x grad L_b. Equation: mu dH/dt +
curl E(J) = 0 with E per element: superconductors E = rho(|J|) J, rho = (E_c / J_c) (|J| / J_c)^(n - 1) (isotropic power
law on |J|; Kim J_c(B) = J_c0 / (1 + |B| / B_0) at the element-mean B of the step start: one step lag), normal
conductors E_c = J_c / sigma_dc_cc per axis (diagonal; an element conducting along some axes only is refused, with
core.model_check overridden its other axes take rho_air), every other element E = rho_air J (air_resistivity).
mu = mu0 diag(mu_dc_xx, _yy, _zz) in the Whitney mass; saturating elements
(saturation_polarization > 0 with mu_dc > 1, isotropic, or a bh_curve: add_bh_curve) follow B = mu(|H|) H
(h_saturation.SaturableMass, as h_formulation: the co-energy term (1 / dt) sum_q w_q [c0 W(H_q) - B_hist . H_q] at the 4
points of the degree-2 rule, exact for their Whitney mass), out of M. The BDF history is that of B, not H: the committed
flux functional b (h_common), so a permeability changed between steps conserves B. No gauge: with
E = rho J in the air the step operator (c0 / dt) M + curl^T rho curl is SPD (the Whitney mass is definite on the whole
edge space), and every step keeps the discrete div B of the free nodes (the residual dotted with a node gradient is G^T
(c0 b - b_hist)), so it stays 0 from rest.

Per step (backward Euler, or variable BDF2 dH/dt ~ (c0 h - hist) / dt, core.time_stepping) h minimises the convex Phi(h)
= (c0 / 2 dt) h^T M h - h^T b_hist / dt + Phi_mag(h) + sum_K |K| U(J_K) (U' = E: U convex, rho nondecreasing in |J|)
over the free edges (Phi_mag the saturable elements' co-energy term; the discrete div B(H) of the free nodes is
conserved likewise). Newton tangent (c0 / dt) M + sum_K |K| C_K D_K C_K^T, C_K (6, 3) the element curls, D_K = dE/dJ:
rho I + (n - 1) rho J J^T / |J|^2 on superconductors (SPD for n >= 1), diag(1 / sigma_dc) or rho_air I elsewhere. One
real LDL^T through the 'linear' sparse_direct role on the free-free block of one FixedPatternCsr (group 0: the window
elements, their mass and linear curl data summed once per build, the constant part once per c0 / dt; group 1: the
superconductors' tangent blocks per iteration; the last group: the saturable elements' blocks); a changed tangent is
first re-solved by CG on the kept factor (as h_formulation: circuit.RecycledFactor reuse_tolerance), refactorised when
that fails or stalls. A nonlinear step starts from the linear extrapolation of the last two committed states. Line
search: the exact minimum of the convex Phi along the update (safeguarded 1D Newton with rtsafe bisection, as
h_formulation). Converged when the full Newton step is <= nonlinear_tolerance x max |h|, or on the energy-norm
round-off floor (as h_formulation). A failure raises
FieldNotConverged and the step is retaken shorter (StepController.newton_failed). A linear model (no superconductor, no
saturable element) solves once per step and keeps its factor while c0 / dt holds (operator_cache.scale_key).
adaptive_time_step: bdf_local_error of h (rtol time_tolerance, atol rtol x the peak |h|).

Boundary (outer window faces; every boundary face of the window must lie on one): faces without a feature hold n x H =
the applied field: B0 / mu0 f(t) of an external_field (exact edge circulations (B0 / mu0) . (p_hi - p_lo)) plus the
field of every transport conductor; perfect_magnetic_conductor and symmetry faces hold n x H = 0 (they win over the
applied field on shared edges); magnetic_insulation faces are natural (n x E = 0: B . n keeps its value, 0 from rest).
An edge shared by a held and a natural face is held. Every outer face whose three edges are held (conductor patches
excepted) must close under each held profile (circulation 0: no current through the boundary), else ValueError (that of
an external field is overridable: the current then flows through the window).

Transport currents (add_conductor) of a conductor crossing the window (rings: below). Its boundary triangles on the
outer faces, minus those on even mirror planes it lies against, form exactly two patches (connected through shared
edges) on two different window sides at the default; I(t) > 0 flows from the patch on the side first in FACES_3D (x_lo,
x_hi, y_lo, y_hi, z_lo, z_hi) to the other (drive 'current': amplitude x waveform; 'circuit': the current of its X
element in the external circuit, below). The patch interiors are natural (n x E = 0: the current enters normal to
the face, an equipotential end), their rims are held, and the default faces hold the field of an infinite straight line
current through the two (area-weighted) patch centroids and of its mirror images: edge circulation I d_phi / 2 pi about
the line, exact for any straight edge. That profile circles each patch rim exactly once (checked), so the held
boundary carries the net current itself: no Lagrange multiplier (every loop linking the conductor on the boundary is
held: the 2D type's constraint row would have no free edge). Exact boundary field for a straight round wire normal to
two opposite sides; other cross-sections differ by their multipole fields, a bent conductor by the bend (keep the faces
away from what is measured). The transport voltage is the conductor's share of the boundary work, V = p_c . R_held (p_c
its profile per unit drawn current on the held edges, R the step residual there): V I is the power its drive feeds in
(resistive and inductive). Refused at the build (ValueError): one or more than two patches, both on one side, a patch
on a set face, drive 'voltage', no element that is superconducting or of sigma_dc > 0 (a warning when only some are:
the others carry almost no current), overlapping conductors or shared rim edges; with a nonzero current also any
perfect_magnetic_conductor face off the mirror planes and two mirror planes on one axis (an infinite row of images).
Refused through core.model_check, so overridable: with a nonzero current no connected conducting path between the
patches (it crosses elements of air_resistivity) and a magnetic_insulation face off the mirror planes
(h_formulation.INSULATED_RETURN).

Rings: every edge circulation inside the window is an unknown, also in the air (rho_air), so a conductor that closes on
itself carries its free induced net current without any feature, cut or multiplier. A conductor feature over it (one
that meets no outer face at the default) prescribes that current or the EMF around the loop. Its section is a surface
S of element faces across the ring, found from the topology of its conducting elements (ring_sections3d: they must form
one body with exactly one independent closed loop), as signed rim edges C: I = C . h is the net current through S
(Ampere's law, exact). An EMF V acting in a thin gap at S adds int E_s . curl W dV = V C to the weak form, residual r =
r_0 - V C, and feeds in the power V I exactly (h . V C). Drive 'voltage': V(t) prescribed, a load only (0 = closed, left
to itself: with a superconductor the persistent current). Drive 'current' (0 = an open turn, V its induced EMF) and
'circuit': the constraint C h = I with V its multiplier (the dual of the load, so V I is again the power fed in): per
tangent one more solve Z = K_ff^-1 C_f, S = C Z (_ring_responses; kept with a linear model's factor), and the Newton
updates keep C dh = 0, along which the convex Phi is minimised as without (_saddle). S may lie anywhere along the ring:
two choices differ by the current that leaks into the air. I > 0 turns right-handed about ring_axis ('auto': the
coordinate axis closest to the loop normal). The default outer faces hold the applied field only, not that of the
ring's current (n x H = 0 without an external field): keep them away or use infinite elements (a ring in the modelled
region may be driven beside them, and off the cuts beside periodic conditions). Half a ring ending with two patches on
an odd mirror plane or an insulation face, or a quarter between two perpendicular ones, is driven alike with an end
patch as S (series: V is the full loop's, x 2 per mirror plane; a plain insulation face adds no image); a ring that an
even plane cuts lengthwise all round joins its image in parallel (joined: the drawn part carries I / 2). Refused at the
build: no closed loop (a block, a ring with an insulating gap), several loops in one feature, separate bodies, a ring
that ends or lies on the planes in another way. Conducting elements outside the feature that touch it: a warning.

Model mirror planes (set_mirror_faces {face: sign of J}, core.mirror FACE_FEATURE_SIGNS / MIRROR_FEATURES): +1 (J even:
symmetry, or a perfect magnetic conductor on another physics' plane) holds n x H = 0 on the plane, -1 (J odd: magnetic
insulation, or an unset face on another physics' plane) is natural; the applied field must fit every plane
(mirror_fields, potential 'vector_3d'). Totals count the images: the window energies and losses x 2 per plane, its
magnetic moment that of the unfolded window, a region's totals x 2 per plane it reaches (touch_factor), its
magnetisation that of the joined region. A conductor lying against an even plane joins its image in parallel (the
feature current is the joined conductor's, the drawn part carries current / 2 per plane, one voltage); one reaching an
odd plane raises unless it is a ring cut by it (Rings, above). Not here: anisotropic saturation (J_s with differing
mu_dc axes raises), the nonlinear magnet law (no magnet_* properties), curved elements (raise).
Elements with ja_ms > 0 follow the Jiles-Atherton law driven by H (h_hysteresis.HystereticMass, at the points of the
degree-2 rule in place of mu_dc; hysteresis_model 'component' along x, y, z or 'vector'), joined with the saturating
ones in _saturable: one pattern group, one point term in the residual, tangent, line search and b. Every evaluation of a
step integrates from the accepted state, which only _accept moves on. The per-step functional and its exact minimum
exist with the component model alone (h_hysteresis: Newton step of the solver). The loss is the scalar hysteresis_energy
(loss_energy, cycle_loss and q_loss stay E . J), part of the heat port. The state and its bookkeeping: h_common.
The external field is held as n x H whatever the material on the face: a saturable element there is well defined (its B
is B(H), not the B0 of the feature).

Periodic / sector conditions (add_periodic_condition, physics/magnetic/periodic.py): every destination edge circulation
= sign x the orientation of its image edge x the source circulation (H(T x) = sign R H(x);
fem.periodic_constraints.nedelec_edge_pairs on matching cut meshes, the classes of PeriodicConstraints). The cut faces
are natural (not held); their rim edges on held faces stay held, and a tie class holding a held edge is held whole at
the value its held members imply (propagate: the held faces must be images of each other, else ValueError), a class
tied to minus itself (an antiperiodic edge along the rotation axis) at 0. The free edges solve on their class roots, x
= P y: the factor holds P^T K_ff P, right-hand sides are restricted (P^T) and solutions prolonged (P) in _solve, so the
Newton, line-search and saddle steps stay on the free-set vectors. No scalar potential, cut or multiplier exists here,
so the ties keep the step operator SPD whatever the topology: a loop along a periodic direction is fixed by the held
edges on it or left to the dynamics. Totals count the copies (window_mirror_factor; a region reaching a cut x the
copies, one off the cuts is one copy); the magnetic moment and the magnetisations are those of the drawn copy (with its
mirror images). Refused at the build: a conductor crossing the window with a transport current (its held line field
would need the row / ring of its copies), a conductor reaching a cut, an external field that is no image of itself
(sign R B0 != B0), a face condition or mirror plane on a cut, a rotation beside a mirror plane or another condition,
infinite elements. An applied component whose every face along it is a cut (B_z with x and y periodic; with x periodic
alone the y faces hold it) enters by the jump of E across a translation cut, p f' a x B0, as a load on the cut faces
(h_common._bind_cut_drive; mean B over the cell = B0 f) on a pair that no conducting region crosses; its work is part
of the input. Refused there: no such pair, more than one conducting body that runs on through the third axis (its
periodic cut or natural faces: their currents would depend on where the cell is cut), insulation on the faces the field
crosses, perfect magnetic conductor / symmetry faces along it (also beside a face that holds it: a net current); each
runs with a warning when core.model_check is overridden.

Infinite elements (set_infinite_elements, fem.infinite_elements: the shared map of the 3D A types): in the layer H is
the covariant pullback F^T H' of the physical field at the mapped point (H . dx = H' . dx': the edge circulations are
unchanged) and J = curl H the contravariant F^-1 J' det F, so the Whitney mass takes mu0 det F F^-1 F^-T and the curl
term rho_air F^T F / det F (InfiniteElementMap.tensor_factor / curl_tensor_factor at a rule 2 degrees above the Whitney
mass): per layer element the mapped (6, 6) mass and, J being constant per element, the (3, 3) tensor T = int F^T F / det
F dV, E = rho_air T J / |K| (the E per reference volume: |K| C E and |K| E . J are the mapped curl term and loss). Both
join the constant (linear) part of the operator. Every edge of the elements beyond the layer (corners of a shell
inscribed in the window) and the layer's outer surface on the stretched window sides are held at 0 (the far field: a
natural face there raises). The layer is air (mu_dc 1, sigma_dc 0: rho_air; no superconductor, saturating material or
probe in it or beyond it; sigma_dc and saturation there are air too when core.model_check is overridden); no conductor
crossing the window (which the layer closes; rings inside are fine) and no periodic / sector condition beside it (both
orders). External field beside it: applied at infinity. The unknowns are the total H in the modelled region (the map's
`inner` elements) and the reduced H - f(t) H0 in the layer, joined by the lift g = H0 . (p_hi - p_lo) on the interface
edges (edges of both): the layer reads h - f g (its J offset f J(g), the mass term's -D_t f M_layer g); the applied
part of the layer solves mu0 d(f H0)/dt + curl E0 = 0 with the Faraday field E0 = -f' B0 x (x - c) / 2 about the layer
centre c, which leaves only its boundary term on the interface faces, D_t f x Lo with Lo_i = -int (n_L x E0 / f') . W_i
dS (n_L out of the layer element; _interface_load), so normal B and tangential E stay continuous without an integral
over the unbounded exterior. D_t f is the BDF rate of f with the committed lift factor 0 at rest. Held faces of the
modelled region keep the applied field, held faces of the layer off its outer surface hold the reduced field 0; natural
faces need n x E0 = 0 (the field along the face, the centre on its plane), perfect magnetic conductor / symmetry / even
faces n x B0 = 0 (build errors). The DC limit is the P1 total / reduced scalar potential of magnetostatics_3d with the
same layer (the Whitney mass of gradients is the P1 stiffness, the layer at the same rule). Energies count the reduced
field in the layer (W = 1/2 h M h - f h . M_L g + 1/2 f^2 g . M_L g), the input the applied field's work through the
interface (the balance stays exact). Element fields read 0 in the layer and beyond; the magnetic moment leaves them
out.

Linear permanent magnets (remanence_x / _y / _z: B = mu0 mu_dc H + B_r) act through the flux functional b and the state
the run starts from: h_common (static start, ramp, energies). Refused in saturating elements and in the infinite-element
layer; a magnet on a default outer face warns. The magnetic moment stays that of the currents: a magnet's own moment B_r
V / mu0 is not in it.

Energy per accepted step: input = dt h_held^T R_held (the work of the held boundary field, the transport drives
included) + dt V I of every ring with a conductor feature (an external field that enters as a load, beside an
infinite-element layer or along periodic cuts: + its input, _newton's `layer`), loss = dt sum |K| E . J, magnetic W =
(1/2) h^T M h + the saturable points' int H dB = H . B - W(H) (not mu H^2 / 2; hysteretic ones: the state function of
h_hysteresis, the rest of H . dB being hysteresis_energy; beside the lift + _lift_stored),
numerical dissipation h^T (c0 b - b_hist) - dW (backward Euler, linear, constant mu: (1/2) dh^T M dh; it also holds the
energy int (1/2) H^2 dmu a changing permeability exchanges with its cause; beside the lift + the layer's work of the
reduced field); a changing remanence adds the work that magnetises the magnet to the input (h_common);
energy_balance_error = input - W - loss - hysteresis - dissipation = -dt h_free^T r_free (the Newton residual).

Heat port (take_loss_power, coupling magnetic_h_transient_3d_heat_loss): every accepted sub-step adds dt x its element
density E . J (the q_loss of the step, the same elements as loss_energy: air_resistivity elements included) to a window
that take_loss_power hands out as its mean and restarts; the infinite-element layer and beyond read 0 (the exterior).
Its integral over the window elements (x window_mirror_factor) is the gain of loss_energy over the window / its length,
less the layer's share, plus that of hysteresis_energy.

External circuit (solver.circuit = core.circuit.FieldCircuit; conductors of drive 'circuit' are its X elements, the
current of the joined conductor the circuit unknown): steps follow the circuit's step control (_advance: landing on its
breakpoints with a restart, switching events retaken to end there, flips at a commit restart, adaptive steps judged on
max(the h error, circuit.error_norm)), as h_formulation. A conductor has no multiplier here: its current I enters only
through the held boundary values, h_held = (I / joined) p_c + the rest, so each Newton iteration solves the linearised
field with the circuit closed through K dh + B nu = -r, dh_held = d + sum_c p_c dI_c / joined (B selects the held edges,
nu their reaction = minus the linearised held residual; dh_free = K_ff^-1 (-r_f - K_fh dh_held)): circuit_solve,
linear in its right-hand side [a; b; d] (b the ring currents). Port c's column is [0; p_c / joined] and its voltage
-joined (p_c / joined) . nu = p_c . R_held, the transport voltage above, so FieldCircuit's Schur complement V = Z I +
V0 holds the conductor's resistance and inductance of the step (Z = p_c^T (K_hh - K_hf K_ff^-1 K_fh) p_c / joined). The
held edges move with the circuit current within a step, so the tangent's held rows K[held, :] are kept beside it
(_held_coupling; symmetric: K_fh = K[held, free]^T). Converged when that coupled step is within nonlinear_tolerance and
the circuit currents settled (a linear field: one coupled solve per step); otherwise the held edges are moved onto the
new currents (the free part along -K_ff^-1 K_fh: the inductive correction) and the free-edge Newton step with its line
search follows.

Force and torque (force_calculation, physics/magnetic/body_force.py), as h_formulation: host_stress_fields gives the
accepted step's element-mean B and H, step recorders (add_step_recorder) record after every accepted sub-step, a body
whose stress surface reads an infinite-element layer or the elements beyond it raises
(h_formulation.refuse_hidden_surfaces)."""
import math
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.circuit_mna import ABSTOL as CIRCUIT_CURRENT_ATOL
from ...core.constants import DTYPE, FACES_3D, MU0, TETRAHEDRON_MESH
from ...core.mirror import touch_factor
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.sub_steps import FieldNotConverged, check_time_tolerance
from ...core.time_stepping import BDF_SCHEMES, bdf_coefficients
from ...fem.assembly import scatter_local
from ...fem.dissection import expect_order, solved_rows
from ...fem.dofs3d import _face_edges, lagrange_dofs_3d, nedelec_dofs_3d
from ...fem.elements3d import (LOCAL_EDGES, LOCAL_FACES, REFERENCE_GRADIENTS_3D, piola_vectors_3d,
                               tetrahedron_geometry)
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.infinite_elements import infinite_element_map
from ...fem.mesh3d import interface_faces, window_faces
from ...fem.periodic_constraints import (IMAGE_RTOL, MATCH_TOLERANCE, PeriodicConstraints, nedelec_edge_pairs,
                                         uniform_image_misfit)
from ...fem.quadrature import triangle_rule
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.renderer3d import LagrangeSampleRenderer
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.host_direct import host_library_remedy
from ...solvers.sparse_direct import SparseDirectSolver
from .circuit import RecycledFactor, newton_reuse_tolerance
from .coils_general3d import patch_labels
from .h_common import (CONVERGED, DEFAULT_MAGNET_RAMP_TIME, HYSTERESIS_ENERGY, MAGNET_STARTS, RETRY, HTransientBase,
                       NewtonExits, check_conducting, row_labels)
from .h_formulation import (ALPHA_MAX, CLOSURE_TOLERANCE, CONDUCTOR_DRIVES, DEFAULT_AIR_RESISTIVITY,
                            DEFAULT_TIME_TOLERANCE, ENERGY_NAMES, INSULATED_RETURN, LINE_SEARCH_ITERATIONS,
                            LINE_SEARCH_TOLERANCE, refuse_hidden_surfaces)
from .h_hysteresis import HYSTERESIS_MODELS
from .h_saturation import SaturableMass, saturating_elements
from .h_winding import StepRecord
from .materials import MAGNETIC_AC_3D_SCHEMA, REMANENCE_3D_ARRAYS, SATURATION_ARRAY, check_vacuum_layer
from .mirror_fields import check_external_field
from .operator_cache import scale_key
from .renderer import MAGNETIC_H_3D_FIELD_INFOS
from .ring_sections3d import element_path, loop_area, ring_section
from .superconductor import SuperconductorRegion, current_ratio, cycle_energy, parallel_law
from .waveforms import as_waveform, waveform_value

H3_FIELD_NAMES = ('B_abs', 'B_x', 'B_y', 'B_z', 'H_abs', 'H_x', 'H_y', 'H_z', 'J_abs', 'J_x', 'J_y', 'J_z', 'E_x',
                  'E_y', 'E_z', 'q_loss', 'J_ratio')
H3_PROBE_COMPONENTS = H3_FIELD_NAMES
H3_TIME_SCHEMES = BDF_SCHEMES                # ('backward_euler', 'bdf2')
H3_CONDUCTOR_DRIVES = (*CONDUCTOR_DRIVES, 'voltage')   # 'voltage': rings only (the EMF around the loop)
RING_AXES = ('auto', 'x', 'y', 'z')          # add_conductor ring_axis: a ring's positive current turns about it
AXIS_MARGIN = 0.9                            # 'auto' raises above this second largest / largest part of a loop's area
AXIS_PART = 1e-3                             # a given ring_axis along which the loop's area is a smaller share raises
RING_NOISE = 1e-12                           # x sum |h| over a ring's section rim: its current's round-off
PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
CONDUCTIVITY_NAMES = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')
ASSEMBLY_CHUNK = 50_000                      # window elements per mass / linear-curl block stack of the build
LAYER_CHUNK = 10_000                         # infinite-element layer elements per rule-point stack of its mapped blocks
# outer face kinds (set_insulation / set_perfect_magnetic_conductor / set_symmetry; the last call on a face wins)
APPLIED, INSULATION, PMC, SYMMETRY = 0, 1, 2, 3
_KIND_NAMES = {APPLIED: 'the default (applied field)', INSULATION: 'magnetic_insulation',
               PMC: 'perfect_magnetic_conductor', SYMMETRY: 'symmetry'}
LOOP_TOLERANCE = 1e-6                        # |circulation of a conductor's profile around its patch rim -+ 1|
LINE_CLEARANCE = 1e-9                        # x the window extent: a held node this close to a profile line raises
_A = np.array([a for a, _ in LOCAL_EDGES])   # local edge k runs from node _A[k] to node _B[k] (lower -> higher)
_B = np.array([b for _, b in LOCAL_EDGES])
_FACE_EDGES = np.array([[k for k, edge in enumerate(LOCAL_EDGES) if set(edge) <= set(face)] for face in LOCAL_FACES])
_MOMENTS = (1.0 + np.eye(4)) / 20.0          # int L_p L_q dV / |K|
_P_AA, _P_AB = _MOMENTS[np.ix_(_A, _A)], _MOMENTS[np.ix_(_A, _B)]
_P_BA, _P_BB = _MOMENTS[np.ix_(_B, _A)], _MOMENTS[np.ix_(_B, _B)]

# An attempted step (_attempt -> _accept): end time, dt, the converged h, flux_history (w_n b_n + w_prev b_n-1), c0 /
# dt, element J and E (m, 3), the superconductors' J_c, the drive power h_held^T R_held + sum V I of the rings (drawn),
# the conductors' drawn currents and voltages, Newton iterations, the saturable elements' (stored energy, b (n_dofs),
# element-mean B (p, 3)) or None without them, the conductors' circuit currents before the attempt (restored when it is
# dropped: _discard), the factor f(t) of an external field that enters as a load (beside infinite elements, along
# periodic cuts; 0 without), its (input, work) corrections of the energy bookkeeping or None, the permanent magnets'
# (s L, its history combination, s) or None (h_common._magnet_terms), the hysteretic elements' (end state, loss per
# element [J]) or None
_HStep3 = namedtuple('_HStep3', 'time dt values flux_history scale current field critical held_power currents voltages '
                                'iterations saturable saved lift layer magnet hysteresis')


@dataclass(eq=False)
class HExternalField3D:
    """Uniform applied flux density (B_x, B_y, B_z) [T] x waveform, held as n x H = n x B / mu0 on the default outer
    faces."""
    name: str
    flux: tuple
    waveform: object

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


@dataclass(eq=False)
class TransportConductor3D:
    """One 'conductor' feature (module header): crossing the window, a net current through its (parallel) domains from
    the entry patch to the exit patch, held by the boundary profile; or a ring closing on itself inside the window (or
    across odd mirror planes / insulation faces), its current that through its section. drive 'current' (amplitude x
    waveform), 'circuit' (the current of its X element in the physics' external circuit: circuit_current, written by
    core.circuit.FieldCircuit) or, rings only, 'voltage' (amplitude x waveform = the EMF around the full loop); its
    records. amplitude / circuit_current are the current of the joined conductor when it lies against even mirror planes
    (the drawn part carries it / joined)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,)
    amplitude: float                 # A (0: no net current), V with drive 'voltage' (0: closed); unused with 'circuit'
    waveform: object
    drive: str = 'current'           # H3_CONDUCTOR_DRIVES
    axis: str = 'auto'               # RING_AXES: a ring's positive current is right-handed about it
    circuit_current: complex = 0j    # drive 'circuit': the circuit's current of the joined conductor [A]
    positions: np.ndarray = None     # positions among the window elements (build)
    ends: tuple = None               # area centroids [m] of the entry and exit patches (build)
    loops: tuple = None              # per patch (rim edges, outward circulation signs) (build)
    reached: frozenset = frozenset()   # mirror faces it lies against (even) or a ring runs across (odd) (build)
    joined: float = 1.0              # 2 per even plane reached: its images in parallel
    ring: bool = False               # meets no outer face at the default: closes on itself (build)
    section: tuple = None            # ring: (rim edges, integer signs) of its section, I = signs . h (build)
    series: float = 1.0              # ring: 2 per odd plane it runs across (its images in series: V of the full loop)
    found: tuple = None              # ring: (conducting positions, RingSection) of the last topology search
    current: float = 0.0             # I of the drawn part at the latest step [A]
    voltage: float = 0.0             # V [V] of the latest step
    loss: float = 0.0                # int E . J dV of the latest step [W]
    energy: float = 0.0
    history: StepRecord = field(default_factory=StepRecord)   # every accepted step

    @property
    def driven(self) -> bool:
        """It may carry a net current (a nonzero amplitude, or drive 'circuit'; an undriven ring of drive 'voltage' also
        carries its induced current)."""
        return self.drive == 'circuit' or self.amplitude != 0.0

    def prescribed(self, time) -> float:
        """Current of the drawn part [A] at `time` (the joined conductor's / joined; drive 'circuit': the latest circuit
        current; 0 with drive 'voltage': the current is a result)."""
        if self.drive == 'circuit':
            return float(np.real(self.circuit_current)) / self.joined
        if self.drive == 'voltage':
            return 0.0
        return waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time) / self.joined

    def emf(self, time) -> float:
        """Drive 'voltage': the EMF of the drawn part of the loop [V] at `time`."""
        return waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time) / self.series

    def clear(self) -> None:
        self.current = self.voltage = self.loss = self.energy = 0.0
        self.circuit_current = 0j
        self.history = StepRecord()

    def record(self, time, loss, energy_step) -> None:
        """An accepted step, its current and voltage set before."""
        self.loss = loss
        self.energy += energy_step
        self.history.append(time, self.current, self.voltage, loss, self.energy)

    def saved(self) -> tuple:
        return self.current, self.voltage, self.circuit_current, self.loss, self.energy, self.history.copy()

    def restore(self, state) -> None:
        self.current, self.voltage, self.circuit_current, self.loss, self.energy, history = state
        self.history = history.copy()

    def cycle_loss(self, period) -> float:
        return self.history.cycle_loss(period)


class MagneticHTransientFEMPhysics3D(HTransientBase):
    """Transient H formulation on a fem.domain3d.TetrahedronDomain (Whitney edges of the window elements; held outer
    edges: the applied field and the transport conductors' fields, perfect magnetic conductor, symmetry faces and even
    mirror planes 0; magnetic insulation faces, odd mirror planes and the conductors' patch interiors natural)."""

    name = 'magnetic'
    type_label = 'magnetic_fields_h_transient_3d'
    material_schema = dict(MAGNETIC_AC_3D_SCHEMA)
    remanence_arrays = REMANENCE_3D_ARRAYS
    probe_components = H3_PROBE_COMPONENTS

    THROUGH_BODIES_REMEDY = 'Draw one such body per cell'   # _bind_cut_drive

    def __init__(self, domain, time_step: float, air_resistivity: float = DEFAULT_AIR_RESISTIVITY,
                 nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 50, host_solver=None,
                 time_scheme='backward_euler', adaptive_time_step=False, time_tolerance=DEFAULT_TIME_TOLERANCE,
                 magnet_start=MAGNET_STARTS[0], magnet_ramp_time=DEFAULT_MAGNET_RAMP_TIME,
                 hysteresis_model=HYSTERESIS_MODELS[0]):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if not (math.isfinite(air_resistivity) and air_resistivity > 0.0):
            raise ValueError(f'{self.type_label}: air_resistivity must be finite and > 0 Ohm m, got {air_resistivity}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        if time_scheme not in H3_TIME_SCHEMES:
            raise ValueError(f'{self.type_label}: time_scheme must be one of {H3_TIME_SCHEMES}, got {time_scheme!r}')
        self._set_hysteresis_model(hysteresis_model)
        self.time_step = float(time_step)
        self.air_resistivity = float(air_resistivity)
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self.time_scheme = time_scheme
        self.adaptive_time_step = bool(adaptive_time_step)
        self.time_tolerance = check_time_tolerance(self.type_label, time_tolerance)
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
        """Dof map, element geometry, outer faces (all applied: their side, owner, outward orientation); clears the
        features and probes; rest state."""
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError(f'{self.type_label} runs on tetrahedron meshes, got {domain.grid_kind!r}')
        mesh = domain.mesh
        if mesh.edge_midpoints is not None and mesh.curved_elements().any():
            raise NotImplementedError(f'{self.type_label}: curved (second-order geometry) tetrahedra are not supported '
                                      '(the Whitney blocks use the affine map): mesh with straight elements')
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        self.window = mesh.window_elements()
        self.elements = np.flatnonzero(self.window)
        if self.elements.size == 0:
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.dofs = nedelec_dofs_3d(mesh, 1)
        self.element_map = lagrange_dofs_3d(mesh, 0)
        self._element_dofs = self.dofs.element_dofs[self.elements]
        self._used = np.zeros(self.dofs.n_dofs, dtype=bool)   # edges of a window element (others stay 0, not solved)
        self._used[self._element_dofs.ravel()] = True
        sides = [window_faces(mesh, face) for face in FACES_3D]
        self.outer_faces, first = np.unique(np.concatenate(sides), return_index=True)
        self._side = np.repeat(np.arange(len(FACES_3D)), [faces.size for faces in sides])[first]   # FACES_3D index
        stray = np.setdiff1d(interface_faces(mesh, self.window), self.outer_faces)
        if stray.size:
            raise ValueError(f'{self._label()}: {stray.size} boundary faces of the window lie on no outer face (a '
                             'hole in the window): the H formulation needs one outer boundary')
        self._outer_face_edges = _face_edges(mesh, self.outer_faces)   # (k, 3): edges ab, ac, bc of each face
        self._face_kind = np.full(self.outer_faces.size, APPLIED, dtype=np.int8)
        bounds = np.array([float(value) for value in mesh.window], dtype=np.float64)
        self._planes = {face: bounds['xyz'.index(face[0]) + (3 if face.endswith('hi') else 0)] for face in FACES_3D}
        self._window_centre = 0.5 * (bounds[:3] + bounds[3:])
        self._extent = float(np.max(bounds[3:] - bounds[:3]))
        # periodic / sector conditions (add_periodic_condition): the PeriodicConditions, their (destination, source,
        # sign x orientation) edge pairs and tie classes, the cut-face mask (positions in outer_faces; build), the copy
        # factor; the reduction x_free = P y of the build's free set (None without a condition)
        self._periodic_conditions = []
        self._periodic_pairs = []
        self._ties = None
        self._reduction = None
        self._cut_face = np.zeros(self.outer_faces.size, dtype=bool)
        self.periodic_faces, self.antiperiodic_faces = frozenset(), frozenset()
        self.sector_factor, self.sector_rotation = 1, False
        # infinite-element layer (set_infinite_elements): its InfiniteElementMap, the positions (among the window
        # elements) of the layer (the rows of its blocks), of the elements beyond it and of the modelled region inside
        # it, the hidden (layer or beyond) and beyond masks per position, the edges of the inner region, the outer
        # faces on the layer's outer surface (held at the far field); per layer element the unit-mu0 mapped Whitney
        # mass (l, 6, 6) and the mapped resistivity rho_air T / |K| (l, 3, 3); beside an external field
        # (_bind_infinite_external) the unit lift g on the interface edges, its J per element (m, 3), M_layer g, the
        # interface load, their difference and g . M_layer g
        self._infinite = None
        empty = np.zeros(0, dtype=np.int64)
        self._layer_positions = self._beyond_positions = self._inner_positions = empty
        self._hidden = np.zeros(self.elements.size, dtype=bool)
        self._beyond = np.zeros(self.elements.size, dtype=bool)
        self._inner_edge = None
        self._surface_face = np.zeros(self.outer_faces.size, dtype=bool)
        self._layer_mass_unit = self._layer_resistive = None
        self._lift_unit = self._lift_current = self._lift_mass = self._interface_load = self._lift_load = None
        self._lift_energy = 0.0
        self._cut_load = None    # load per unit rate of an external field along periodic cuts (_bind_cut_drive)
        self._geometry()
        self._outer_geometry()
        self.superconductors, self.conductors, self.probes = [], [], []
        self.step_recorders = []      # record(solver) / clear(): model.definition_force.ForceSeries (add_step_recorder)
        self.external = None
        self.circuit = None           # core.circuit.FieldCircuit of an external_circuit feature (its X elements: the
        #                               conductors with drive 'circuit')
        self._step_operator = None    # (reduced tangent, revision) of the Newton iteration (circuit_solve reads it)
        self._held_coupling = None    # CSR K[held, :] of that tangent (conductors of drive 'circuit' only)
        self._port_columns = {}       # conductor name -> its circuit_solve rhs column (build: _bind_held)
        # rings with a prescribed current (drive 'current' / 'circuit') and their section rims C as rows (k, n_dofs)
        # (build); (revision, Z = K_ff^-1 C_f (k, n_free), S = C_f Z^T) of the latest tangent (_ring_responses)
        self._constrained = []
        self._sections = np.zeros((0, self.dofs.n_dofs))
        self._response_cache = None
        self._circuit_moves_held = False   # a conductor crossing the window has drive 'circuit' (build)
        self._noticed_revision = None   # operator revision last announced to the circuit (its response cache key)
        self._solve_reference = 0.0   # max |h| of the iterate: the kept-factor reuse scale of a coupled solve
        self._bh_curves = []          # (host bool mesh-element mask, saturation.BHCurve), later wins
        # h_saturation.SaturableMass of the saturating elements (build), None: linear mu; with hysteretic elements the
        # h_hysteresis.JoinedMass of both, whose last part is _hysteresis (it holds the accepted Jiles-Atherton state)
        self._saturable = None
        self._hysteresis = None
        self._built = False
        self._pattern = None
        self._constant = None         # (scale key, data) of (c0 / dt) M + the linear curl term
        # (scale key, reduced matrix, revision, held coupling) of a linear model's kept operator
        self._linear_key = None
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
        self._energies = {name: 0.0 for name in (*ENERGY_NAMES, HYSTERESIS_ENERGY)}
        self._rest_hysteresis()
        self._loss_times, self._loss_totals = [], []   # accepted step times and the cumulative window loss then
        # heat port (take_loss_power): loss density [J/m^3] per window element since the last call, its time
        self._loss_energy = np.zeros(self.elements.size)
        self._loss_time = 0.0
        self._lift_factor = 0.0       # f of the committed step where the external field is a load (0 at rest)
        self._flux = np.zeros(self.dofs.n_dofs)   # b of the committed step (h_common.HTransientBase)
        self._mean_flux = np.zeros((self.elements.size, 3))   # element-mean B of the latest step (Kim J_c)
        self._element_current = np.zeros((self.elements.size, 3))
        self._element_values = {name: np.zeros(n_elements) for name in H3_FIELD_NAMES}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in H3_FIELD_NAMES}
        self._controller = None
        self._history = []
        self._rest_magnets()
        for region in (*self.superconductors, *self.conductors):
            region.clear()
        if self.circuit is not None:
            self.circuit.reset()

    def materials_changed(self, names) -> None:
        self._ja_changed(names)
        if set(names) & {*self.material_schema, SATURATION_ARRAY, *self.remanence_arrays}:
            self._built = False

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0, the probe series and step recorders cleared."""
        for probe, *_ in self.probes:
            probe.clear()
        for recorder in self.step_recorders:
            recorder.clear()
        self._rest()

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def take_loss_power(self, out) -> bool:
        """Heat-coupling port (magnetic_h_transient_3d_heat_loss): write the mean loss density [W/m^3] per element
        since the last call (E . J of every accepted sub-step, dt-weighted: rho |J|^2 of the normal conductors, the E-J
        power-law loss of the superconductors, the air_resistivity loss of every other window element, as loss_energy
        counts them, plus the hysteresis loss of hysteretic elements; 0 off the window and in an infinite-element layer
        and beyond it, the exterior) into out ((n_elements,) on the backend), then restart the window; False (out
        untouched) when no step was accepted since. Each call restarts the window: one reader per physics."""
        if not self._loss_time > 0.0:
            return False
        mean = np.zeros(self.window.size)
        mean[self.elements] = self._loss_energy / self._loss_time
        mean[self.elements[self._hidden]] = 0.0
        out[...] = self.xp.asarray(mean, dtype=DTYPE)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def renderer(self):
        return LagrangeSampleRenderer(self, 'magnetic', MAGNETIC_H_3D_FIELD_INFOS,
                                      lambda: f't = {self.time:.4g} s, step {self.n_steps}')

    def host_stress_fields(self) -> tuple:
        """((B_x, B_y, B_z), (H_x, H_y, H_z)) host float64 views (n_elements,) of the latest accepted step, read only:
        the element means of the Whitney H and its B (body_force.magnetic_force_fields; 0 outside the window and in an
        infinite-element layer and beyond it, which _bind_infinite / add_step_recorder keep out of every recorder's
        stress surface)."""
        values = self._element_values
        return tuple(values[f'B_{axis}'] for axis in 'xyz'), tuple(values[f'H_{axis}'] for axis in 'xyz')

    def add_step_recorder(self, recorder):
        """Call recorder.record(self) after every accepted (sub-)step (fields, energies and conductor values of its end
        committed) and recorder.clear() on reset_records (model.definition_force.ForceSeries); a recorder with a
        `surface` must not read an infinite-element layer or the elements beyond it (checked here and in
        _bind_infinite: either may come first)."""
        if self._infinite is not None:
            refuse_hidden_surfaces([recorder], self._hidden_elements(), f'{self._label()}: the infinite-element layer')
        self.step_recorders.append(recorder)
        return recorder

    def _hidden_elements(self) -> np.ndarray:
        """Host bool (n_elements,) mesh elements in the infinite-element layer or beyond it."""
        hidden = np.zeros(self.window.size, dtype=bool)
        hidden[self.elements[self._hidden]] = True
        return hidden

    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host per-element values) of a renderer component."""
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def scalars(self) -> dict:
        """Energies [J] (input_energy, magnetic_energy, loss_energy, hysteresis_energy: the loss of the Jiles-Atherton
        elements beside the ohmic loss_energy, numerical_dissipation, energy_balance_error), loss_power [W] of the
        latest step, cycle_loss [J] of the window over the last whole common drive period (of loss_energy; 0 before
        one), magnetic_moment_x / _y / _z [A m^2] of the window (1/2 int (r - c) x J dV about the window centre,
        air currents included; beside an infinite-element layer the modelled region's only, the energies include the
        layer); per superconductor / conductor <name>_loss [W], _energy [J], _cycle_loss [J],
        _magnetization_x / _y / _z [A/m] (1/2 int (r - r_c) x J dV / V about its centroid); per conductor _current [A]
        (of the joined conductor; a ring's through its section) and _voltage [V] (a ring's: the EMF of its drive around
        the full loop). With the mirror images: window totals x 2 per plane and the moment
        of the unfolded window, region totals x 2 per plane the region reaches and the magnetisation of the joined
        region (nan with two reached planes on one axis: an infinite row). With periodic copies: window totals x
        sector_factor, region totals x sector_factor when the region reaches a cut (one copy off the cuts); the moment
        and the magnetisations stay those of the drawn copy; {} before a step."""
        if self.n_steps == 0:
            return {}
        if not self._built:   # a restored solution: the region positions of the current features
            self._build()
        window = self.window_mirror_factor
        values = {name: window * value for name, value in self._energies.items()}
        values['energy_balance_error'] = (values['input_energy'] - values['magnetic_energy'] - values['loss_energy']
                                          - values[HYSTERESIS_ENERGY] - values['numerical_dissipation'])
        period = self.drive_period()
        values['cycle_loss'] = window * cycle_energy(self._loss_times, self._loss_totals, period)
        moment = self._unfolded_moment(np.arange(self.elements.size), self._window_centre, self.mirror_faces)
        values.update({f'magnetic_moment_{axis}': float(moment[index]) for index, axis in enumerate('xyz')})
        for region, touched, copies in zip((*self.superconductors, *self.conductors), self._region_faces,
                                           self._region_copies):
            scale = touch_factor(self.mirror_faces, touched)
            volume = self._volume[region.positions]
            centre = (volume @ self._centroids[region.positions]) / float(volume.sum())
            magnetisation = self._unfolded_moment(region.positions, centre, touched) / (scale * float(volume.sum()))
            scale *= copies
            values.update({f'{region.name}_loss': scale * region.loss, f'{region.name}_energy': scale * region.energy,
                           f'{region.name}_cycle_loss': scale * region.cycle_loss(period)})
            values.update({f'{region.name}_magnetization_{axis}': float(magnetisation[index])
                           for index, axis in enumerate('xyz')})
        for conductor in self.conductors:
            values[f'{conductor.name}_current'] = conductor.current * conductor.joined
            values[f'{conductor.name}_voltage'] = conductor.voltage
        return values

    def region_scale(self, region) -> float:
        """Loss [W] and energy [J] per value a superconductor or conductor holds (its drawn part): x 2 per mirror plane
        it reaches x the copies of a periodic cut it reaches."""
        number = [*self.superconductors, *self.conductors].index(region)
        return touch_factor(self.mirror_faces, self._region_faces[number]) * self._region_copies[number]

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps, 'peak': self._peak,
                 'lift_factor': self._lift_factor, 'flux': self._flux.copy(),
                 'remanent': None if self._remanent is None else self._remanent.copy(),
                 'energies': dict(self._energies),
                 'hysteresis': self._hysteresis_state(),
                 'loss_record': (list(self._loss_times), list(self._loss_totals)),
                 'loss_window': (self._loss_energy.copy(), self._loss_time),
                 'mean_flux': self._mean_flux.copy(), 'element_current': self._element_current.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'regions': [region.saved() for region in (*self.superconductors, *self.conductors)],
                 'circuit': None if self.circuit is None else self.circuit.snapshot()}
        if materials:
            state['materials'] = {name: np.asarray(to_host(getattr(self.domain.materials, name))).copy()
                                  for name in (*self.material_schema, *self._remanence_present())}
        return state

    def restore_solution(self, state) -> None:
        """The saved step; the time scheme restarts by backward Euler from it."""
        regions = (*self.superconductors, *self.conductors)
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
        self._loss_times, self._loss_totals = (list(record) for record in state['loss_record'])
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
        for name in H3_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)

    # --- features -----------------------------------------------------------
    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes on the window edge, {face: sign of J} (core.mirror.mirror_faces(spec, physics)): +1
        (J even, B normal to the plane) holds n x H = 0 there, -1 (J odd, B along it) is natural; totals count the
        images."""
        faces = {str(face): int(sign) for face, sign in dict(faces).items()}
        bad = [face for face, sign in faces.items() if face not in FACES_3D or sign not in (1, -1)]
        if bad:
            raise ValueError(f'{self._label()}: mirror faces need a face of {FACES_3D} and a sign +1 / -1, got '
                             f"{', '.join(f'{face}: {faces[face]}' for face in bad)}")
        self.mirror_faces = faces
        self._built = False

    def set_symmetry(self, faces) -> None:
        """Symmetry (n x H = 0 held: B crosses at right angles, J even) on outer window faces (mesh faces): they must
        lie on the +1 faces given to set_mirror_faces (checked at the build; the model path passes the plane there)."""
        self._face_kind[self._outer(faces, 'a symmetry plane')] = SYMMETRY
        self._built = False

    def set_insulation(self, faces) -> None:
        """Magnetic insulation (natural: n x E = 0, B . n keeps its value) on outer window faces (mesh faces)."""
        self._face_kind[self._outer(faces, 'magnetic insulation')] = INSULATION
        self._built = False

    def set_perfect_magnetic_conductor(self, faces) -> None:
        """n x H = 0 held on outer window faces (mesh faces; wins over the applied field on their edges)."""
        self._face_kind[self._outer(faces, 'a perfect magnetic conductor')] = PMC
        self._built = False

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (periodic.PeriodicCondition): every Whitney edge of the source side ties to the
        edge between the images of its nodes on the destination side, h_dst = sign x orientation x h_src (H(T x) = sign
        R H(x); fem.periodic_constraints.nedelec_edge_pairs within MATCH_TOLERANCE x the longest window side: a
        differently triangulated side raises); the cut faces are no longer held (module header: their rim edges and the
        tie classes of held edges stay held). Totals count condition.copies. Raises: after the first step, faces off
        FACES_3D, a face of an earlier condition, a rotation beside another condition. The build checks the rest (face
        conditions and mirror planes on the cuts, a rotation beside a mirror plane, the held faces and the external
        field as images of themselves, transport currents, conductors reaching a cut)."""
        label = f'{self._label()} periodic condition {condition.name!r}'
        if self.n_steps:
            raise ValueError(f'{label}: periodic conditions are added before the first step')
        if self._infinite is not None:
            raise ValueError(f'{label}: a periodic / sector condition beside infinite elements is not supported')
        faces = tuple(condition.faces)
        bad = [face for face in faces if face not in FACES_3D]
        if bad:
            raise ValueError(f"{label} needs faces of {FACES_3D}, got {', '.join(bad)}")
        clash = sorted(set(faces) & self.periodic_faces)
        if clash:
            raise ValueError(f"{label} sits on {', '.join(clash)}, already a face of another periodic condition")
        rotation = condition.symmetry.kind == 'rotation'
        if (rotation or self.sector_rotation) and self.periodic_faces:
            raise ValueError(f'{label}: a rotational sector condition combines with no other periodic condition (the '
                             'images would not tile the full model)')

        def side_edges(face):   # Whitney degree 1: dof = mesh edge
            return self.dofs.face_dofs(self.outer_faces[self._side == FACES_3D.index(face)])

        destination = np.unique(np.concatenate([side_edges(face) for face in condition.destination_faces]))
        destination_edges, source_edges, orientation = nedelec_edge_pairs(
            self.domain.mesh, side_edges(condition.source_face), destination, condition.symmetry,
            MATCH_TOLERANCE * self._extent, label)
        pairs = self._periodic_pairs + [(destination_edges, source_edges, float(condition.sign) * orientation)]
        self._ties = PeriodicConstraints(self.dofs.n_dofs, *(np.concatenate(parts) for parts in zip(*pairs)),
                                         label=self._label)
        self._periodic_pairs = pairs
        self._periodic_conditions.append(condition)
        self.periodic_faces = frozenset(self.periodic_faces | set(faces))
        if condition.sign < 0.0:
            self.antiperiodic_faces = frozenset(self.antiperiodic_faces | set(faces))
        self.sector_rotation = self.sector_rotation or rotation
        self.sector_factor = self.sector_factor * int(condition.copies)
        self._built = False

    def set_infinite_elements(self, mask, kind, center, axis='z', pole_distance=0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' (about `axis`) / 'spherical', centre (x, y, z) [m], pole_distance [m], 0 = the
        outer surface at infinity; module header): the layer's Whitney mass and curl term become the mapped ones, every
        edge beyond it and its outer surface on the window sides are held at the far field 0, an external field is
        applied at infinity (_bind_infinite_external). Air only, no conductor feature, no probe in it or beyond it
        (ValueError at the build: _bind_infinite). Raises after the first step, for a second layer and beside a
        periodic / sector condition. Returns the map."""
        label = f'{self._label()} infinite elements'
        if self.n_steps:
            raise ValueError(f'{label}: the layer is set before the first step')
        if self._infinite is not None:
            raise ValueError(f'{label}: one infinite-element layer per physics (select every part of it in one '
                             'feature)')
        if self._periodic_conditions:
            raise ValueError(f'{label}: infinite elements beside a periodic / sector condition are not supported')
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape:
            raise ValueError(f'{label}: mask has {mask.size} values, expected one per mesh element '
                             f'({self.window.size})')
        mesh = self.domain.mesh
        mapping = infinite_element_map(mesh.points, mesh.tets, self.window, mask & self.window, kind, center,
                                       axis=axis, pole_distance=float(pole_distance), label=label,
                                       model_check=model_check_of(self.domain))
        layer, beyond = mapping.layer[self.elements], mapping.outside[self.elements]
        self._layer_positions = np.flatnonzero(layer)
        self._beyond_positions = np.flatnonzero(beyond)
        self._inner_positions = np.flatnonzero(mapping.inner[self.elements])
        self._hidden = layer | beyond
        self._beyond = beyond
        self._inner_edge = np.zeros(self.dofs.n_dofs, dtype=bool)
        self._inner_edge[self._element_dofs[self._inner_positions].ravel()] = True
        self._infinite = mapping
        self._layer_mass_unit, tensor = self._layer_geometry()
        self._layer_resistive = (self.air_resistivity / self._volume[self._layer_positions])[:, None, None] * tensor
        corners = mesh.points[mesh.faces[self.outer_faces]].astype(np.float64)   # (k, 3, 3)
        stretched = np.isin(self._side, [FACES_3D.index(face) for face in mapping.layer_faces])
        self._surface_face = (layer[self._outer_owner] & stretched
                              & mapping.on_outer_surface(corners).all(axis=1))
        if not (self._surface_face.any() or beyond.any()):
            raise ValueError(f'{label}: the layer has no outer surface on the window sides and nothing beyond it: '
                             'its far field would be held nowhere')
        self._built = False
        return mapping

    def _layer_geometry(self) -> tuple:
        """Per infinite-element layer element (rows of _layer_positions): the unit-mu0 mapped Whitney mass int W_i .
        det F F^-1 F^-T W_j dV (l, 6, 6) and the curl tensor T = int F^T F / det F dV (l, 3, 3), at the rule of degree
        quadrature_degree(2) (the Whitney mass's degree 2 elsewhere), LAYER_CHUNK elements per rule-point stack."""
        mapping, mesh = self._infinite, self.domain.mesh
        rule = tetrahedron_rule(mapping.quadrature_degree(2))
        lam = np.column_stack([1.0 - rule.points.sum(axis=1), rule.points])   # (q, 4) barycentric
        positions = self._layer_positions
        mass = np.empty((positions.size, 6, 6))
        tensor = np.empty((positions.size, 3, 3))
        for start in range(0, positions.size, LAYER_CHUNK):
            chunk = positions[start:start + LAYER_CHUNK]
            rows = slice(start, start + chunk.size)
            corners = mesh.points[mesh.tets[self.elements[chunk]]].astype(np.float64)   # (k, 4, 3)
            points = np.einsum('qa,kac->kqc', lam, corners)
            weights = 6.0 * self._volume[chunk, None] * rule.weights[None, :]          # (k, q)
            grads = self._grads[chunk]
            basis = (lam[None, :, _A, None] * grads[:, None, _B, :]
                     - lam[None, :, _B, None] * grads[:, None, _A, :])                  # (k, q, 6, 3)
            mass[rows] = np.einsum('kq,kqia,kqab,kqjb->kij', weights, basis, mapping.tensor_factor(points), basis,
                                   optimize=True)
            tensor[rows] = np.einsum('kq,kqab->kab', weights, mapping.curl_tensor_factor(points))
        return mass, tensor

    def add_external_field(self, name, B_x, B_y, B_z, waveform='sine', frequency=50.0, phase=0.0) -> HExternalField3D:
        """Uniform applied (B_x, B_y, B_z) [T] x waveform on the default outer faces (n x H = n x B / mu0); one per
        physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux = (float(B_x), float(B_y), float(B_z))
        if not all(math.isfinite(value) for value in flux):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y, B_z, got {flux}")
        self.external = HExternalField3D(name, flux, as_waveform(waveform, frequency, phase))
        self._built = False
        return self.external

    def add_superconductor(self, name, mask, critical_current, power_index=25.0, critical_field=1e-4,
                           kim_field=0.0, **law) -> SuperconductorRegion:
        """E = E_c (|J| / J_c)^n J / |J| over the masked window elements (J_c0 [A/m^2], n, E_c [V/m], Kim B_0 [T], 0:
        J_c independent of B; law: more SuperconductorRegion fields); their materials need sigma_dc = 0, no other
        superconductor there."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: superconductors are added before the first step')
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f"{self._label()}: superconductor '{name}' selects no window element")
        region = SuperconductorRegion(name, mask, critical_current, power_index, critical_field, kim_field, **law)
        self.superconductors.append(region)
        self._built = False
        return region

    def add_conductor(self, name, mask, current=0.0, waveform='sine', frequency=50.0, phase=0.0,
                      drive='current', voltage=0.0, ring_axis='auto') -> TransportConductor3D:
        """Net transport current current x waveform [A] through the masked elements (superconducting or sigma_dc > 0,
        in parallel: one voltage), which must cross the window (two patches on two window sides at the default, the
        current flowing from the patch on the side first in FACES_3D to the other) or close on itself (a ring inside the
        window or cut by odd mirror planes / insulation faces; positive current right-handed about ring_axis, one of
        RING_AXES) (module header); lying against even mirror planes it joins its images (current is the joined
        conductor's); 0: no net current. drive 'circuit': the current is that of the X element naming `name` in the
        external circuit (self.circuit, set before finalize; current and the waveform unused). drive 'voltage' (rings):
        the EMF voltage x waveform [V] around the full loop, 0 = a closed ring left to itself."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: conductors are added before the first step')
        if drive not in H3_CONDUCTOR_DRIVES:
            raise ValueError(f"{self._label()}: conductor '{name}' drive must be one of {H3_CONDUCTOR_DRIVES}, got "
                             f'{drive!r}')
        if ring_axis not in RING_AXES:
            raise ValueError(f"{self._label()}: conductor '{name}' ring_axis must be one of {RING_AXES}, got "
                             f'{ring_axis!r}')
        if not (math.isfinite(float(current)) and math.isfinite(float(voltage))):
            raise ValueError(f"{self._label()}: conductor '{name}' needs a finite current and voltage, got {current}, "
                             f'{voltage}')
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f"{self._label()}: conductor '{name}' selects no window element")
        amplitude = {'current': float(current), 'voltage': float(voltage)}.get(drive, 0.0)
        conductor = TransportConductor3D(name, mask, amplitude, as_waveform(waveform, frequency, phase), drive=drive,
                                         axis=ring_axis)
        self.conductors.append(conductor)
        self._built = False
        return conductor

    def add_probe_at(self, point, component='B_abs', name=None) -> FieldProbe:
        """Record a probe_components element value at (x, y, z) [m] after every step."""
        if component not in self.probe_components:
            raise ValueError(f'{self.type_label} probe component must be one of {self.probe_components}, got '
                             f'{component!r}')
        elements, _ = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        element = int(elements[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f'{self._label()}: point {tuple(float(value) for value in point)} lies outside the window '
                             'elements')
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, name or f'probe_{len(self.probes)}'))
        return probe

    # --- build ----------------------------------------------------------------
    def _geometry(self) -> None:
        """Per window element: volume |K|, barycentric gradients (m, 4, 3), Whitney curls (m, 6, 3), the element-mean
        operator of H (mean W_ab = (grad L_b - grad L_a) / 4) and the centroids."""
        mesh = self.domain.mesh
        geometry = tetrahedron_geometry(mesh, self.elements)
        grads = piola_vectors_3d(REFERENCE_GRADIENTS_3D[None], geometry)[:, 0]   # (m, 4, 3) physical grad L_k
        self._volume = np.abs(geometry.determinant) / 6.0
        self._grads = grads
        self._curls = 2.0 * np.cross(grads[:, _A], grads[:, _B])   # curl W_ab = 2 grad L_a x grad L_b
        self._mean_operator = 0.25 * (grads[:, _B] - grads[:, _A])
        self._centroids = mesh.points[mesh.tets[self.elements]].mean(axis=1)

    def _outer_geometry(self) -> None:
        """Per outer face: the position of its window element, the sign of its a -> b -> c circulation against the
        outward normal (ascending nodes a < b < c), its area and centroid."""
        mesh = self.domain.mesh
        position = np.full(self.window.size, -1, dtype=np.int64)
        position[self.elements] = np.arange(self.elements.size)
        sides = mesh.face_elements[self.outer_faces].astype(np.int64)            # (k, 2), -1 none
        members = np.where(sides >= 0, position[np.maximum(sides, 0)], -1)
        owner = np.where(members[:, 0] >= 0, members[:, 0], members[:, 1])
        if (owner < 0).any() or ((members >= 0).sum(axis=1) != 1).any():
            raise ValueError(f'{self._label()}: an outer window face does not border exactly one window element')
        corners = mesh.points[mesh.faces[self.outer_faces]].astype(np.float64)   # (k, 3, 3)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self._outer_owner = owner
        self._outer_centres = corners.mean(axis=1)
        self._outer_sign = np.where(np.einsum('kc,kc->k', normal, self._outer_centres - self._centroids[owner]) > 0.0,
                                    1.0, -1.0)
        self._outer_area = 0.5 * np.sqrt(np.einsum('kc,kc->k', normal, normal))

    def _mass_blocks(self, positions, mu) -> np.ndarray:
        """(k, 6, 6) int W_i . mu W_j dV of the window elements at `positions`, mu (k, 3) the absolute diagonal
        permeability: W_ab = L_a grad L_b - L_b grad L_a with int L_p L_q dV = |K| (1 + d_pq) / 20."""
        grads = self._grads[positions]
        low, high = grads[:, _A], grads[:, _B]

        def pair(left, right):
            return np.einsum('kic,kc,kjc->kij', left, mu, right)

        blocks = (pair(high, high) * _P_AA - pair(high, low) * _P_AB - pair(low, high) * _P_BA
                  + pair(low, low) * _P_BB)
        return blocks * self._volume[positions, None, None]

    def _build(self) -> None:
        """Materials (mu, the linear resistivities), the superconductor law arrays, the face conditions with the mirror
        planes, the conductors' patches, the held edges with their applied and conductor profiles, the operator pattern
        with the mass and linear curl data; ValueError on inconsistent inputs."""
        mu = np.stack([self._host_material(name) for name in PERMEABILITY_NAMES], axis=1)
        if not (np.isfinite(mu).all() and (mu > 0.0).all()):
            raise ValueError(f'{self._label()}: mu_dc_xx / _yy / _zz must be finite and > 0 on every window element')
        sigma = np.stack([self._host_material(name) for name in CONDUCTIVITY_NAMES], axis=1)
        if not (np.isfinite(sigma).all() and (sigma >= 0.0).all()):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0')
        conducting = sigma > 0.0
        partial = conducting.any(axis=1) & ~conducting.all(axis=1)
        if partial.any():
            model_check_of(self.domain).refuse(
                f'{self._label()}: {int(partial.sum())} window elements conduct along some axes only (sigma_dc_xx / '
                '_yy / _zz: all > 0 or all 0); E along an axis without conductivity is not defined',
                'the other axes take the air_resistivity: the current across them is small instead of 0, and the loss '
                'and field it adds depend on that setting (vary it to see how much)')
        superconducting = np.zeros(self.elements.size, dtype=bool)
        for region in self.superconductors:
            region.bind(np.flatnonzero(region.mask[self.elements]), self.elements)
            if superconducting[region.positions].any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' overlaps another superconductor")
            if conducting[region.positions].any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' lies on material with sigma_dc > 0: "
                                 'model a stabiliser as its own domain (a normal conductor beside it)')
            superconducting[region.positions] = True
        self._mu = MU0 * mu
        self._saturable = self._bind_saturable(mu)
        self._bind_hysteresis(self._hidden)
        self._bind_infinite(mu, conducting.any(axis=1))
        conducting[self._hidden] = False   # the layer and beyond are air (_bind_infinite)
        self._rho = np.where(conducting, 1.0 / np.where(conducting, sigma, 1.0), self.air_resistivity)
        self._rho[superconducting] = 0.0
        self._rho[self._hidden] = 0.0   # the layer's mapped law (_linear_field); nothing beyond it (held)
        positions = [region.positions for region in self.superconductors]
        self._sc_positions = np.concatenate(positions) if positions else np.zeros(0, dtype=np.int64)
        self._superconducting = bool(self._sc_positions.size)
        self._nonlinear = self._superconducting or self._saturable is not None
        self._sc_owner = np.repeat(np.arange(len(positions)), [p.size for p in positions])   # the region of each
        self._sc_index, self._sc_normal = np.zeros(0), None   # n and rho_n of the step (_critical)
        self._sc_field = np.concatenate([np.full(p.size, r.critical_field) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._sc_curls = self._curls[self._sc_positions]
        self._sc_volume = self._volume[self._sc_positions]
        self._sc_curl_outer = (self._sc_volume[:, None, None]
                               * np.einsum('sic,sjc->sij', self._sc_curls, self._sc_curls))   # |K| C C^T
        self._face_conditions()
        self._bind_conductors(superconducting | conducting.any(axis=1))
        self._bind_held()
        self._bind_remanence(self._volume, np.flatnonzero(self._hidden))
        self._bind_cut_drive(superconducting | conducting.any(axis=1))
        self._region_faces = ([self._reached(region.positions) for region in self.superconductors]
                              + [conductor.reached for conductor in self.conductors])
        self._region_copies = [self.sector_factor if self._reaches_cut(region.positions) else 1
                               for region in (*self.superconductors, *self.conductors)]
        free = self._used.copy()
        free[self._held] = False
        # the free edges solve on their tie-class roots (_bind_held held every class with a held member whole)
        self._reduction = None if self._ties is None else self._ties.reduction(np.flatnonzero(free))
        n_free = int(free.sum()) if self._reduction is None else self._reduction.n_reduced
        if n_free == 0:
            raise ValueError(f'{self._label()}: every edge is held: nothing to solve')
        if n_free > SPLU_VECTOR_3D_LIMIT_UNKNOWNS and runtime_superlu_sized(self.host_solver, n_free):
            raise ValueError(f'{self._label()}: {n_free:,} unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit '
                             'of the host direct solver: coarsen the mesh or run on the gpu with cuDSS, or take '
                             f'{host_library_remedy()}')
        groups = [self._element_dofs] + ([self._element_dofs[self._sc_positions]] if self._superconducting else [])
        if self._saturable is not None:   # their tangent blocks per Newton iteration
            groups.append(self._saturable.dofs)
        self._saturable_group = len(groups) - 1
        pattern = FixedPatternCsr(self.dofs.n_dofs, groups, free=free)
        mass_data, curl_data = pattern.zeros(), pattern.zeros()
        linear_mu = self._mu
        if self._saturable is not None or self._infinite is not None:
            linear_mu = self._mu.copy()
            if self._saturable is not None:   # their magnetic term is the quadrature one: M holds the linear elements
                linear_mu[self._saturable.positions] = 0.0
            linear_mu[self._hidden] = 0.0     # the layer's mapped mass below; nothing beyond it (held)
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            chunk = np.arange(start, min(start + ASSEMBLY_CHUNK, self.elements.size))
            pattern.add(mass_data, 0, self._mass_blocks(chunk, linear_mu[chunk]), elements=chunk)
            curls = self._curls[chunk]
            weighted = self._volume[chunk, None] * self._rho[chunk]   # |K| diag(rho), 0 on superconductors
            pattern.add(curl_data, 0, np.einsum('kic,kc,kjc->kij', curls, weighted, curls), elements=chunk)
        layer = self._layer_positions   # the mapped air: mu0 M_unit and C (rho_air T) C^T (|K| x rho_air T / |K|)
        for start in range(0, layer.size, ASSEMBLY_CHUNK):
            chunk = layer[start:start + ASSEMBLY_CHUNK]
            rows = slice(start, start + chunk.size)
            pattern.add(mass_data, 0, MU0 * self._layer_mass_unit[rows], elements=chunk)
            curls = self._curls[chunk]
            weighted = self._volume[chunk, None, None] * self._layer_resistive[rows]
            pattern.add(curl_data, 0, np.einsum('kic,kcd,kjd->kij', curls, weighted, curls), elements=chunk)
        self._pattern = pattern
        self._mass_data, self._curl_data = mass_data, curl_data
        self._mass = pattern.full(mass_data)
        self._free = free
        self._free_index = np.flatnonzero(free)
        expect_order(self.host_solver, self.dofs, solved_rows(self.dofs.n_dofs, self._free_index, self._reduction),
                     elements=self.window)
        self._constant = None
        self._linear_key = None
        self._response_cache = None
        self._built = True
        if self.circuit is not None:   # every cached port response belongs to the old operators and columns
            self.circuit.operator_changed()
            self._noticed_revision = None

    def _bind_infinite(self, mu, conducting) -> None:
        """Refuses anything but air in the infinite-element layer and beyond it (materials.check_vacuum_layer: taken as
        mu_dc 1; sigma_dc, taken as 0 when core.model_check is overridden; saturating elements: _bind_saturable), with
        a ValueError a superconductor or conductor feature there and a probe there (its element fields read 0); mu (m,
        3) relative, conducting (m,) bool."""
        if self._infinite is None:
            return
        label = f'{self._label()}: the infinite-element layer'
        hidden = self._hidden
        check_vacuum_layer(mu[hidden], self._label(), model_check_of(self.domain))
        if conducting[hidden].any():
            model_check_of(self.domain).refuse(
                f'{label} or the elements beyond it overlap material with sigma_dc > 0: the layer is air; keep it '
                'inside', 'the layer and what lies beyond it are taken as air: their eddy currents, the losses of '
                'these and their shielding of the field are missing')
        if any(hidden[region.positions].any() for region in self.superconductors):
            raise ValueError(f'{label} or the elements beyond it overlap a superconductor: the layer is air; keep it '
                             'inside')
        if any((conductor.mask[self.elements] & hidden).any() for conductor in self.conductors):
            raise ValueError(f'{label} or the elements beyond it overlap a conductor feature: the layer is air; keep '
                             'it inside')
        positions = np.searchsorted(self.elements, [element for _, element, _ in self.probes])
        bad = [name for (_, _, name), position in zip(self.probes, positions) if hidden[position]]
        if bad:
            raise ValueError(f"{label}: probe(s) {', '.join(bad)} lie in the layer or beyond it, whose element fields "
                             'read 0: place them in the modelled region')
        refuse_hidden_surfaces(self.step_recorders, self._hidden_elements(), label)

    def _bind_saturable(self, mu):
        """SaturableMass of the saturating window elements (J_s > 0 with mu_dc > 1, isotropic; bh_curve masks), None
        without one, at the points of _mass_points. Those in the infinite-element layer or beyond it are refused,
        overridden they stay the layer's linear air."""
        polarization = (self._host_material(SATURATION_ARRAY)
                        if SATURATION_ARRAY in self.domain.materials.property_names() else None)
        tables = [(mask[self.elements], curve) for mask, curve in self._bh_curves]
        positions, curve_index = saturating_elements(self._label(), mu, polarization, tables)
        hidden = self._hidden[positions]
        if hidden.any():
            model_check_of(self.domain).refuse(
                f'{self._label()}: a saturating material or bh_curve reaches the infinite-element layer or the '
                'elements beyond it: the layer is linear air; keep it inside', 'the part in the layer or beyond it is '
                'taken as air: the field it would draw outside the modelled region is missing')
            positions, curve_index = positions[~hidden], curve_index[~hidden]
        if positions.size == 0:
            return None
        return SaturableMass(positions, self._element_dofs[positions], *self._mass_points(positions), mu[positions, 0],
                             np.zeros(positions.size) if polarization is None else polarization[positions],
                             curve_index, [curve for _, curve in tables], self._label())

    def _mass_points(self, positions) -> tuple:
        """(Whitney functions W_ab = L_a grad L_b - L_b grad L_a (p, 4, 6, 3), weights 6 |K| w_q (p, 4)) at the points
        of the degree-2 rule, exact for the Whitney mass, of the elements at `positions`."""
        rule = tetrahedron_rule(2)
        lam = np.column_stack([1.0 - rule.points.sum(axis=1), rule.points])   # (q, 4) barycentric (symmetric rule)
        grads = self._grads[positions]
        basis = (lam[None, :, _A, None] * grads[:, None, _B, :] - lam[None, :, _B, None] * grads[:, None, _A, :])
        return basis, 6.0 * self._volume[positions, None] * rule.weights[None, :]

    def _face_conditions(self) -> None:
        """Per outer face: its mirror-plane sign (0 off the planes), whether it lies on a periodic cut, natural
        (magnetic insulation, odd planes, the cuts) and held at 0 (perfect magnetic conductor, symmetry, even planes);
        ValueError on contradicting conditions, a face condition or mirror plane on a cut, a rotational sector beside a
        mirror plane."""
        plane = np.zeros(self.outer_faces.size, dtype=np.int8)
        for face, sign in self.mirror_faces.items():
            plane[self._side == FACES_3D.index(face)] = sign
        kind = self._face_kind
        cut = np.isin(self._side, [FACES_3D.index(face) for face in self.periodic_faces])
        if self.periodic_faces:
            planes = sorted(self.periodic_faces & set(self.mirror_faces))
            if planes:
                raise ValueError(f"{self._label()}: the periodic cut(s) {', '.join(planes)} are model mirror planes")
            if self.sector_rotation and self.mirror_faces:
                raise ValueError(f'{self._label()}: a rotational sector condition combines with no mirror plane '
                                 f"({', '.join(sorted(self.mirror_faces))}: the images would not tile the full model)")
            set_kind = cut & (kind != APPLIED)
            if set_kind.any():
                kinds = sorted({_KIND_NAMES[value] for value in kind[set_kind]})
                raise ValueError(f'{self._label()}: {int(set_kind.sum())} faces of a periodic cut also carry '
                                 f"{', '.join(kinds)}: a periodic face takes no other face condition")
        self._cut_face = cut
        for clash, text in (((kind == SYMMETRY) & (plane <= 0), 'symmetry faces lie on no even mirror face (scripts: '
                                                                'set_mirror_faces({face: 1}) for each symmetry face)'),
                            ((kind == INSULATION) & (plane > 0), 'magnetic insulation on an even mirror plane'),
                            ((kind == PMC) & (plane < 0), 'a perfect magnetic conductor on an odd mirror plane')):
            if clash.any():
                raise ValueError(f'{self._label()}: {text} ({int(clash.sum())} faces)')
        self._plane = plane
        self._natural_face = (kind == INSULATION) | (plane < 0) | cut
        self._zero_face = (kind == PMC) | (kind == SYMMETRY) | (plane > 0)

    def _reaches_cut(self, positions) -> bool:
        """Whether a window element at `positions` has an outer face on a periodic cut (a line or point contact does
        not join the copies)."""
        if not self.periodic_faces:
            return False
        member = np.zeros(self.elements.size, dtype=bool)
        member[positions] = True
        return bool(self._cut_face[member[self._outer_owner]].any())

    def _translations(self) -> list:
        """[(condition, destination edges, source edges)] of the periodic translations (paired edges)."""
        return [(condition, destination, source) for condition, (destination, source, _) in
                zip(self._periodic_conditions, self._periodic_pairs) if condition.symmetry.kind == 'translation']

    def _tied_edges(self) -> list:
        """[(condition, destination edges, source edges, sign x orientation)] of every periodic condition."""
        return [(condition, *pairs) for condition, pairs in zip(self._periodic_conditions, self._periodic_pairs)]

    def _edge_ends(self) -> tuple:
        """(dofs (k,), their mesh nodes (k, 2) lower, higher) of the window edges (degree 1: dof = mesh edge)."""
        dofs = np.flatnonzero(self._used)
        return dofs, self.domain.mesh.edges[dofs].astype(np.int64)

    def _through_bodies(self, conducting, axis, across) -> int:
        """Number of separate conducting bodies (elements joined by shared faces, also through the cut across `axis`)
        that run on without end along the third axis: they wind through its periodic cut, or join its two natural faces
        (E normal to them: mirror images). Their net current along it is free (_bind_cut_drive); a body that ends
        inside the cell, cut by the seam or not, carries none."""
        members = np.flatnonzero(conducting)
        if members.size == 0:
            return 0
        third = 3 - axis - across
        faces = np.sort(self._cut_images(axis)[self._element_dofs[members][:, _FACE_EDGES]], axis=2).reshape(-1, 3)
        images = self._cut_images(third)[faces]
        tied = np.flatnonzero((images != faces).all(axis=1))            # faces on the destination side of its cut
        _, keys = np.unique(np.concatenate([faces, np.sort(images[tied], axis=1)]), axis=0, return_inverse=True)
        keys = np.asarray(keys).reshape(-1)
        labels, _ = row_labels(keys[:faces.shape[0]].reshape(-1, 4))
        if tied.size:   # links body -> body one period on; a set of bodies winds when no offsets fit all its links
            owner = np.full(int(keys.max()) + 1, -1, dtype=np.int64)
            owner[keys[:faces.shape[0]]] = np.repeat(labels, 4)
            links = np.column_stack([labels[tied // 4], owner[keys[faces.shape[0]:]]])
            links = np.unique(links[links[:, 1] >= 0], axis=0)
            if links.shape[0] == 0:
                return 0
            bodies, links = np.unique(links, return_inverse=True)
            links = np.asarray(links).reshape(-1, 2)
            steps = np.zeros((links.shape[0], bodies.size))
            np.add.at(steps, (np.arange(links.shape[0]), links[:, 0]), 1.0)
            np.add.at(steps, (np.arange(links.shape[0]), links[:, 1]), -1.0)
            offsets = np.linalg.lstsq(steps, np.ones(links.shape[0]), rcond=None)[0]
            winding = np.abs(steps @ offsets - 1.0) > 1e-6
            groups, _ = row_labels(links)
            return int(np.unique(groups[winding]).size)
        body = np.full(self.elements.size, -1, dtype=np.int64)
        body[members] = labels
        natural = self._natural_face & ~self._cut_face
        ends = [np.unique(body[self._outer_owner[natural & (self._side == FACES_3D.index(f"{'xyz'[third]}_{end}"))]])
                for end in ('lo', 'hi')]
        return int(np.setdiff1d(np.intersect1d(*ends), [-1]).size)

    def _natural_on(self, face) -> bool:
        """True when triangles of a window face are natural (n x E = 0): magnetic insulation, an odd mirror plane."""
        return bool((self._natural_face & ~self._cut_face)[self._side == FACES_3D.index(face)].any())

    def _cut_integral(self, face, axis) -> np.ndarray:
        """int W_e . e_axis dS over a window face (n_dofs): per triangle int W_ab dS = |f| (grad L_b - grad L_a) / 3
        with the surface gradients (e_axis lies in the face)."""
        members = self._side == FACES_3D.index(face)
        mesh = self.domain.mesh
        a, b, c = (mesh.points[nodes].astype(np.float64) for nodes in mesh.faces[self.outer_faces[members]].T)
        normal = np.cross(b - a, c - a)                                    # 2 |f| n
        doubled = np.linalg.norm(normal, axis=1)[:, None]
        gradients = [np.cross(normal, side) / doubled for side in (c - b, a - c, b - a)]   # 2 |f| grad L_a, _b, _c
        local = np.stack([gradients[1] - gradients[0], gradients[2] - gradients[0], gradients[2] - gradients[1]],
                         axis=1)                                            # (k, 3, 3): edges ab, ac, bc
        return scatter_local(self.dofs.n_dofs, self._outer_face_edges[members], local[:, :, axis] / 6.0)

    def _reached(self, positions) -> frozenset:
        """Model mirror faces on which a window element at `positions` has an outer face."""
        if not self.mirror_faces:
            return frozenset()
        member = np.zeros(self.elements.size, dtype=bool)
        member[positions] = True
        sides = np.unique(self._side[member[self._outer_owner]])
        return frozenset(FACES_3D[side] for side in sides if FACES_3D[side] in self.mirror_faces)

    def _bind_conductors(self, conductive) -> None:
        """Per conductor (conductive: bool per window position, superconducting or sigma_dc > 0): its positions; a ring
        (no outer face at the default) its section (_bind_ring); one crossing the window the mirror faces it reaches
        (even: joined; odd: ValueError), its two patches (entry first: the side first in FACES_3D) with their rim loops
        (edges, outward circulation signs) and area centroids; the patch-interior edges (natural) and the patch faces of
        all conductors; ValueError for the refusals of the module header."""
        n_dofs = self.dofs.n_dofs
        taken = np.zeros(self.elements.size, dtype=bool)
        rims = np.zeros(n_dofs, dtype=bool)
        self._patch_interior = np.zeros(n_dofs, dtype=bool)
        self._patch_face = np.zeros(self.outer_faces.size, dtype=bool)
        default = ~self._cut_face & (self._plane == 0) & (self._face_kind != INSULATION)
        for conductor in self.conductors:   # (a perfect magnetic conductor face counts as crossed: refused below)
            conductor.ring = not default[conductor.mask[self.elements[self._outer_owner]]].any()
        through = [conductor for conductor in self.conductors if not conductor.ring]
        if through and self._infinite is not None:
            raise ValueError(f"{self._label()}: conductor(s) {', '.join(c.name for c in through)} beside infinite "
                             'elements cross the window, which the layer closes (not supported: truncate the window '
                             'without the layer; only a ring that closes inside the window can be driven there)')
        for conductor in through:
            if conductor.drive == 'voltage':
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' crosses the window: drive 'voltage' "
                                 'sets the EMF around a closed ring. Drive it by a current, or by an external circuit '
                                 'with a voltage source')
        driven = [conductor.name for conductor in through if conductor.driven]
        if driven:
            for kind in (PMC, INSULATION):
                set_faces = (self._face_kind == kind) & (self._plane == 0)
                if not set_faces.any():
                    continue
                sides = ', '.join(FACES_3D[side] for side in np.unique(self._side[set_faces]))
                text = (f"{self._label()}: conductor '{driven[0]}' carries a transport current: every outer face that "
                        "is no mirror plane must hold the applied field and the conductors' fields, but "
                        f'{sides} {"is" if "," not in sides else "are"} set by {_KIND_NAMES[kind]}')
                if kind == PMC:
                    raise ValueError(text)
                model_check_of(self.domain).refuse(text, INSULATED_RETURN)
            if self._image_maps() is None:
                raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current between two "
                                 f"mirror planes on one axis ({', '.join(sorted(self.mirror_faces))}): its images "
                                 'would form an infinite row; model the window up to one plane per axis')
            if self.periodic_faces:
                raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current beside the "
                                 f"periodic cut(s) {', '.join(sorted(self.periodic_faces))}: the outer faces hold the "
                                 'line field of its current, which would need the infinite row (or ring) of its '
                                 'periodic copies; keep its current 0 (an isolated conductor) or model the whole '
                                 'device')
        for conductor in self.conductors:
            label = f"{self._label()}: conductor '{conductor.name}'"
            positions = np.flatnonzero(conductor.mask[self.elements])
            if taken[positions].any():
                raise ValueError(f'{label} overlaps another conductor')
            check_conducting(self, label, conductive[positions], 'a superconductor or sigma_dc > 0',
                             'they keep the air_resistivity and carry almost no current; the current flows in the '
                             'others')
            taken[positions] = True
            member = np.zeros(self.elements.size, dtype=bool)
            member[positions] = True
            owned = np.flatnonzero(member[self._outer_owner])           # its outer faces (positions in outer_faces)
            if self._cut_face[owned].any():
                cuts = sorted({FACES_3D[side] for side in self._side[owned[self._cut_face[owned]]]})
                raise ValueError(f"{label} reaches the periodic cut(s) {', '.join(cuts)}: its patches and rims would "
                                 'be tied to those of its copies (one strand through all copies, not supported); '
                                 'keep it off the cuts')
            if conductor.ring:
                conductor.positions = positions
                self._bind_ring(conductor, label, owned, conductive)
                continue
            plane = self._plane[owned]
            odd = sorted({FACES_3D[side] for side in self._side[owned[plane < 0]]})
            if odd:
                raise ValueError(f"{label} reaches the mirror plane(s) {', '.join(odd)}, where the current is odd "
                                 '(magnetic insulation): its image would carry the opposite current, which one '
                                 'conductor cannot. Keep it off the plane (its image is then a separate conductor), or '
                                 'use a symmetry face there')
            reached = frozenset(FACES_3D[side] for side in self._side[owned[plane > 0]])
            crossing = owned[plane == 0]
            set_kind = self._face_kind[crossing] != APPLIED
            if set_kind.any():
                kinds = sorted({_KIND_NAMES[kind] for kind in self._face_kind[crossing[set_kind]]})
                sides = sorted({FACES_3D[side] for side in self._side[crossing[set_kind]]})
                raise ValueError(f"{label} meets the window side(s) {', '.join(sides)} set by {', '.join(kinds)}: the "
                                 'sides it crosses must hold the default (the applied field and its current)')
            labels, count = patch_labels(self._outer_face_edges[crossing])
            if count != 2:   # (0: a ring, bound above)
                raise ValueError(f'{label} meets the window sides in {count} connected patch(es): it must enter '
                                 'through one side and leave through another, off the other sides (air around it) and '
                                 'off the window edges (one feature per strand), or close on itself inside '
                                 'the window (a ring)')
            patches = sorted((crossing[labels == index] for index in range(2)), key=lambda patch: self._side[patch].min())
            sides = [np.unique(self._side[patch]) for patch in patches]
            if any(side.size != 1 for side in sides) or sides[0][0] == sides[1][0]:
                names = ' and '.join('/'.join(FACES_3D[index] for index in side) for side in sides)
                raise ValueError(f'{label} crosses the window sides {names}: each patch must lie on one side and the '
                                 'two on different sides (it enters through one, leaves through another)')
            live = positions[conductive[positions]]
            if conductor.driven and live.size < positions.size and not self._joins_patches(live, patches):
                model_check_of(self.domain).refuse(
                    f'{label}: no connected path of conducting elements joins its two patches: its current would have '
                    'to cross elements of air_resistivity',
                    'the current crosses the gap through elements of air_resistivity: the net current is right, but '
                    'the voltage and the loss are those of that resistivity in the gap (often far above the '
                    "conductor's own) and the path of the current there is arbitrary")
            loops, ends = [], []
            for patch in patches:
                edges, signs, inner = self._patch_loop(patch)
                if rims[edges].any():
                    raise ValueError(f'{label} shares a patch edge with another conductor (join them in one feature: '
                                     'its domains are in parallel)')
                rims[edges] = True
                self._patch_interior[inner] = True
                self._patch_face[patch] = True
                feeding = conductive[self._outer_owner[patch]]   # the end: the centroid of its conducting faces
                area = self._outer_area[patch] * (feeding if feeding.any() else 1.0)
                loops.append((edges, signs))
                ends.append((area @ self._outer_centres[patch]) / float(area.sum()))
            conductor.positions, conductor.loops, conductor.ends = positions, tuple(loops), tuple(ends)
            conductor.reached = reached
            conductor.joined = touch_factor(self.mirror_faces, reached)
            conductor.section, conductor.series = None, 1.0

    def _bind_ring(self, conductor, label, owned, conductive) -> None:
        """Section, sense and mirror factors of a conductor that meets no outer face at the default (owned: its outer
        faces, positions in outer_faces). Off the odd planes and insulation faces: its conducting elements must form
        one body with exactly one closed loop (ring_sections3d.ring_section, kept while they stay the same). Else an
        arc whose two ends lie on one such side or on two perpendicular ones, the section its end patch there; its
        images across the odd planes continue the loop (series). ValueError for anything else."""
        positions = conductor.positions
        live = positions[conductive[positions]]
        elements = self.elements[live]
        mesh = self.domain.mesh
        even = frozenset(FACES_3D[side] for side in self._side[owned[self._plane[owned] > 0]])
        ends = owned[self._natural_face[owned]]
        odd = frozenset()
        origin = self._window_centre.copy()
        parts = np.ones(3)   # which parts of the loop's vector area add up with its images
        if ends.size == 0:
            if conductor.found is None or not np.array_equal(conductor.found[0], live):
                conductor.found = (live, ring_section(mesh, elements, label))
            found = conductor.found[1]
            if found.loops != 1:
                raise ValueError(
                    f'{label} lies inside the window, but its conducting elements close on '
                    + ('no loop: a block (or a ring with a gap) carries no net current. Remove the feature (its eddy '
                       'currents need none), or let the conductor cross the window' if found.loops == 0 else
                       f'{found.loops} independent loops (branches or holes): a driven ring has exactly one; use one '
                       'conductor feature per loop, off each other'))
            edges, signs, path = found.edges, found.signs, found.path
            arms_closed = True
        else:
            sides = sorted({FACES_3D[side] for side in self._side[ends]})
            labels, count = patch_labels(self._outer_face_edges[ends])
            patches = [ends[labels == index] for index in range(count)]
            on = [sorted({FACES_3D[side] for side in self._side[patch]}) for patch in patches]
            if count != 2 or any(len(names) != 1 for names in on) or (on[0] != on[1] and on[0][0][0] == on[1][0][0]):
                raise ValueError(f"{label} meets the odd mirror plane / magnetic insulation side(s) {', '.join(sides)} "
                                 f'in {count} connected patch(es): a ring cut there must end in exactly two patches, '
                                 'on one side (half a ring) or on two perpendicular sides (a quarter), not run along '
                                 'the plane (its image would carry the opposite current) nor between opposite sides')
            member = np.full(self.elements.size, -1, dtype=np.int64)
            member[live] = np.arange(live.size)
            feet = [member[self._outer_owner[patch]] for patch in patches]
            if any((foot < 0).all() for foot in feet):
                raise ValueError(f'{label}: an end of its arc on {on[0][0]} / {on[1][0]} touches no conducting element')
            path = element_path(mesh, elements, *(foot[foot >= 0][0] for foot in feet))
            if path is None:
                raise ValueError(f'{label}: no connected path of conducting elements joins its two ends on '
                                 f'{on[0][0]} / {on[1][0]}: its current would have to cross elements of '
                                 'air_resistivity')
            edges, signs, _ = self._patch_loop(patches[1])   # outward: the current along the path, first end -> second
            for face in {on[0][0], on[1][0]}:   # the full loop's area: of the arc about the planes, its normal part off
                axis = 'xyz'.index(face[0])
                origin[axis] = self._planes[face]
                parts[axis] = 0.0
            odd = frozenset(face for names in on for face in names if face in self.mirror_faces)
            arms_closed = False
        for face in even:   # the image runs alongside: only the part normal to the plane adds up
            parts *= np.array([float(name == face[0]) for name in 'xyz'])
            contact = owned[self._side[owned] == FACES_3D.index(face)]
            rows = self._outer_face_edges[contact]
            if ends.size == 0:   # all round: one patch with one hole (Euler characteristic 0)
                along = (np.unique(mesh.faces[self.outer_faces[contact]]).size - np.unique(rows).size
                         + contact.size == 0)
            else:                # from end to end
                along = all(np.isin(self._outer_face_edges[patch], rows).any() for patch in patches)
            if not along or patch_labels(rows)[1] != 1 or len({name[0] for name in even}) != len(even):
                raise ValueError(f'{label} lies against the even mirror plane(s) {", ".join(sorted(even))} with only a '
                                 'part of its loop, or against two on one axis: with its images it is no single ring. '
                                 'Let the plane cut it lengthwise all round, or keep it off the plane')
        turns = self._ring_sense(conductor, label, parts * loop_area(path, origin, closed=arms_closed))
        conductor.section = (edges, turns * signs)
        conductor.reached = even | odd
        conductor.joined = touch_factor(self.mirror_faces, even)
        conductor.series = touch_factor(self.mirror_faces, odd)
        conductor.loops, conductor.ends = (), None
        inside = np.zeros(self.window.size, dtype=bool)
        inside[elements] = True
        others = np.zeros(self.window.size, dtype=bool)
        others[self.elements[conductive]] = True
        others &= ~inside
        first, second = mesh.face_elements.astype(np.int64).T
        touching = (second >= 0) & ((inside[first] & others[second]) | (others[first] & inside[second]))
        if touching.any():
            model_check_of(self.domain).warn(
                f'{label} touches conducting elements outside the feature ({int(touching.sum())} faces)',
                'its current is that through its own section only; current may leave it into them (join them in the '
                'feature when they are part of the ring)', key=(label, 'touching'))

    def _ring_sense(self, conductor, label, area) -> float:
        """+-1: whether a loop of vector area `area` turns right-handed about the conductor's ring axis ('auto': the
        coordinate axis closest to the loop normal; ValueError when that is ambiguous)."""
        sizes = np.abs(area)
        order = np.argsort(sizes)
        if conductor.axis == 'auto':
            axis = int(order[-1])
            if not sizes[axis] > 0.0 or sizes[order[-2]] > AXIS_MARGIN * sizes[axis]:
                raise ValueError(f'{label}: its loop is tilted (vector area {area[0]:.3g}, {area[1]:.3g}, '
                                 f'{area[2]:.3g} m^2): set ring_axis, the axis about which its positive current turns')
        else:
            axis = 'xyz'.index(conductor.axis)
            if not sizes[axis] > AXIS_PART * sizes.max():
                raise ValueError(f'{label}: its loop does not turn about ring_axis {conductor.axis} (vector area '
                                 f'{area[0]:.3g}, {area[1]:.3g}, {area[2]:.3g} m^2)')
        return 1.0 if area[axis] > 0.0 else -1.0

    def _joins_patches(self, conducting, patches) -> bool:
        """Whether one body of the elements at positions `conducting` (joined by shared faces) has an outer face in
        each of the two patches."""
        faces = np.sort(self._element_dofs[conducting][:, _FACE_EDGES], axis=2).reshape(-1, 3)
        _, keys = np.unique(faces, axis=0, return_inverse=True)
        body = np.full(self.elements.size, -1, dtype=np.int64)
        body[conducting] = row_labels(np.asarray(keys).reshape(-1, 4))[0]
        ends = [body[self._outer_owner[patch]] for patch in patches]
        return bool(np.setdiff1d(np.intersect1d(*ends), [-1]).size)

    def _patch_loop(self, patch) -> tuple:
        """(rim edges, their signs, interior edges) of a patch of outer faces: the sum of the faces' circulations
        a -> b -> c -> a oriented by the outward normal (the outward flux of J through the patch per edge value); the
        interior edges cancel."""
        edges = self._outer_face_edges[patch]                                   # (p, 3): ab, ac, bc
        signs = np.repeat(self._outer_sign[patch][:, None], 3, axis=1) * np.array([1.0, -1.0, 1.0])
        unique, inverse = np.unique(edges.ravel(), return_inverse=True)
        sums = np.bincount(inverse, weights=signs.ravel(), minlength=unique.size)
        rim = np.abs(sums) > 0.5   # +-1 on the rim, 0 inside (exact sums of +-1)
        return unique[rim], np.sign(sums[rim]), unique[~rim]

    def _bind_held(self) -> None:
        """Held edges (outer edges of a face that is not natural, the conductors' patch interiors excepted), their
        applied profile per unit waveform and each conductor's profile per unit drawn current (0 on perfect magnetic
        conductor, symmetry and even-plane edges, 0 for a ring), the section rows of the rings with a prescribed
        current, the external circuit's port columns of the conductors with drive 'circuit' (circuit_ports); ValueError
        when a face with three held edges (patches excepted) does not close under a profile, or a conductor profile does
        not circle its patch rims once. With periodic ties every class holding a held edge is held whole and the
        applied profile takes the values its face-held members imply (propagated: the held faces must be images of each
        other, else ValueError), an antiperiodic zero class is held at 0; ValueError for an external field that is no
        image of itself (the conductor profiles are 0 there: a transport current beside the ties is refused in
        _bind_conductors). Beside an infinite-element layer the layer's outer surface and every edge beyond it are held
        at the far field 0 (ValueError for a natural face there), the applied profile holds only the modelled region's
        edges (the layer's held edges: reduced 0), the layer's faces skip the closure check, and
        _bind_infinite_external binds the applied field at infinity."""
        n_dofs = self.dofs.n_dofs
        face_edges = self._outer_face_edges
        held = np.zeros(n_dofs, dtype=bool)
        held[face_edges[~self._natural_face].ravel()] = True
        held &= ~self._patch_interior
        if self._infinite is not None:   # the far field 0: the layer's outer surface and every edge beyond it
            bad = self._surface_face & self._natural_face
            if bad.any():
                raise ValueError(f'{self._label()}: {int(bad.sum())} faces of the outer surface of the '
                                 'infinite-element layer carry magnetic insulation or an odd mirror plane: the far '
                                 'field (H_t = 0) is held there; remove the face condition from the stretched faces')
            held[face_edges[self._surface_face].ravel()] = True
            held[self._element_dofs[self._beyond_positions].ravel()] = True
        zero = np.zeros(n_dofs, dtype=bool)
        zero[face_edges[self._zero_face].ravel()] = True
        faced = held.copy()   # held by a face of their own: the profiles' geometric values
        if self._ties is not None:   # whole classes of held members, zero classes (propagate: NaN = free)
            seed = np.full(n_dofs, np.nan)
            seed[held] = 0.0
            held = ~np.isnan(self._ties.propagate(seed))
        self._held = np.flatnonzero(held)
        applied = ~zero[self._held]
        if self._inner_edge is not None:   # only the modelled region's edges hold the total field (the layer: reduced)
            applied &= self._inner_edge[self._held]
        self._applied = applied
        faced = faced[self._held]
        mesh = self.domain.mesh
        edges = mesh.edges[self._held].astype(np.int64)   # degree 1: dof = mesh edge, lower node first
        self._held_low = mesh.points[edges[:, 0]].astype(np.float64)
        self._held_high = mesh.points[edges[:, 1]].astype(np.float64)
        closed = held[face_edges].all(axis=1) & ~self._patch_face & ~self._hidden[self._outer_owner]

        def full(profile):
            values = np.zeros(n_dofs)
            values[self._held] = profile
            return values

        def check_closed(profile, what, refuse=None):
            values = full(profile)[face_edges[closed]]                     # (k, 3): ab, ac, bc
            circulation = values[:, 0] + values[:, 2] - values[:, 1]       # a -> b -> c -> a
            bad = np.abs(circulation) > CLOSURE_TOLERANCE * np.abs(values).sum(axis=1)
            if bad.any():
                text = (f'{self._label()}: {what} leaves {int(bad.sum())} held outer faces unclosed (largest '
                        f'circulation {float(np.abs(circulation).max()):.6g} A: a current through the boundary)')
                if refuse is None:
                    raise ValueError(text)
                refuse(text, 'that current enters and leaves the window through those faces and flows in the '
                             'conductors, else in the air at air_resistivity; its field and loss are part of the '
                             'result')

        def tied(profile, what):   # the face-held values propagated through the tie classes
            if self._ties is None:
                return profile
            values = np.full(n_dofs, np.nan)
            values[self._held[faced]] = profile[faced]
            try:
                return self._ties.propagate(values)[self._held]
            except ValueError as exc:
                raise ValueError(f'{self._label()}: {what} on the held faces is no (anti)periodic image of itself: '
                                 f'{exc}') from None

        self._external_profile = np.zeros(self._held.size)
        if self.external is not None:
            refuse = model_check_of(self.domain).refuse
            check_external_field(self.mirror_faces, self.external.flux, 'vector_3d', self._label())
            for condition in self._periodic_conditions:
                misfit = uniform_image_misfit(condition.symmetry, condition.sign, self.external.flux)
                if misfit > IMAGE_RTOL:
                    raise ValueError(f"{self._label()}: external_field '{self.external.name}' {self.external.flux} T "
                                     f'is no image of itself under periodic condition {condition.name!r} (sign x the '
                                     f'rotated field differs by {misfit:.3g} relative): the cut faces are tied, the '
                                     'held faces would contradict them. A periodic translation takes any uniform '
                                     'field, a 180 deg antiperiodic rotation one normal to its axis; otherwise the '
                                     'field must be 0')
            strength = np.array(self.external.flux) / MU0
            self._external_profile = tied(np.where(applied, (self._held_high - self._held_low) @ strength, 0.0),
                                          f"external_field '{self.external.name}' (with the face conditions)")
            check_closed(self._external_profile,
                         f"external_field '{self.external.name}' with the perfect magnetic conductor / symmetry faces "
                         '(a perfect_magnetic_conductor face needs the applied field normal to it, or use '
                         'magnetic_insulation there)', refuse)
            for conductor in self.conductors:
                for edges_loop, signs in conductor.loops:
                    values = full(self._external_profile)[edges_loop]
                    if abs(float(signs @ values)) > CLOSURE_TOLERANCE * max(float(np.abs(values).sum()), 1e-300):
                        refuse(f"{self._label()}: external_field '{self.external.name}' drives a net current through "
                               f"conductor '{conductor.name}' (its held faces do not close around the patch)",
                               'the conductor carries that current besides its own; its reported current does not '
                               'include it, its voltage and loss do')
        images = self._image_maps()
        profiles = []
        for conductor in self.conductors:
            profile = np.zeros(self._held.size)
            if conductor.driven and not conductor.ring:
                start, end = conductor.ends
                for reflect, sign in images:
                    profile += sign * self._line_profile(reflect(start), reflect(end))
                profile = np.where(applied, profile, 0.0)
                check_closed(profile, f"the field of conductor '{conductor.name}' (its line through the patch "
                                      'centroids, or an image line, passes through a held face)')
                for (edges_loop, signs), expected in zip(conductor.loops, (-1.0, 1.0)):   # outward flux: in, then out
                    circles = float(signs @ full(profile)[edges_loop])
                    if abs(circles - expected) > LOOP_TOLERANCE:
                        raise ValueError(f"{self._label()}: the field of conductor '{conductor.name}' circles a patch "
                                         f'{circles:.6g} times (expected {expected:+g}): a patch centroid lies outside '
                                         'its patch (a curved or ring-shaped cross-section)?')
            profiles.append(profile)
        self._conductor_profiles = np.array(profiles).reshape(len(profiles), self._held.size)
        for conductor in self.conductors:
            if conductor.ring and held[conductor.section[0]].all():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}': every edge around its section is "
                                 'held: its current has no freedom; keep the ring off the held faces')
        self._constrained = [conductor for conductor in self.conductors
                             if conductor.ring and conductor.drive != 'voltage']
        self._sections = np.zeros((len(self._constrained), n_dofs))
        for row, conductor in zip(self._sections, self._constrained):
            row[conductor.section[0]] = conductor.section[1]
        # port of a conductor with drive 'circuit': rhs column [0 (n_dofs); e_c / joined (constrained rings); p_c /
        # joined (held edges)] of circuit_solve's layout, the device voltage -joined series (column . x) (circuit_ports)
        self._port_columns = {}
        self._circuit_moves_held = any(conductor.drive == 'circuit' and not conductor.ring
                                       for conductor in self.conductors)
        n_rings = len(self._constrained)
        for conductor, profile in zip(self.conductors, self._conductor_profiles):
            if conductor.drive == 'circuit':
                column = np.zeros(n_dofs + n_rings + self._held.size)
                column[n_dofs + n_rings:] = profile / conductor.joined
                if conductor.ring:
                    column[n_dofs + self._constrained.index(conductor)] = 1.0 / conductor.joined
                self._port_columns[conductor.name] = column
        self._bind_infinite_external()

    def _bind_infinite_external(self) -> None:
        """The external field applied at infinity beside the infinite-element layer (module header): the unit lift g =
        H0 . (p_hi - p_lo) on the interface edges (the modelled region's edges shared with the layer), its J per layer
        element (m, 3), M_layer g, g . M_layer g and the interface load Lo_i = -int (n_L x E0 / f') . W_i dS over the
        faces between a layer and an inner element (E0 / f' = -B0 x (x - c) / 2, c the layer centre; n_L out of the
        layer element; triangle rule of degree 2: exact, the integrand is quadratic), None without both. ValueError
        when E0 does not vanish along a natural face (magnetic insulation, odd mirror plane: the field must run along it
        and the centre lie on its plane) or the field has a part along a held-at-zero face (perfect magnetic conductor,
        symmetry, even mirror plane); faces of the elements beyond the layer (the far field) are exempt."""
        self._lift_unit = self._lift_current = self._lift_mass = self._interface_load = self._lift_load = None
        self._lift_energy = 0.0
        if self._infinite is None or self.external is None:
            return
        flux = np.array(self.external.flux, dtype=np.float64)
        strength = float(np.linalg.norm(flux))
        if strength == 0.0:
            return
        label = f"{self._label()}: external_field '{self.external.name}' beside infinite elements"
        mesh = self.domain.mesh
        center = np.asarray(self._infinite.center, dtype=np.float64)
        corners = mesh.points[mesh.faces[self.outer_faces]].astype(np.float64)        # (k, 3, 3)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        reached = ~self._beyond[self._outer_owner]
        natural = np.flatnonzero(self._natural_face & reached)
        if natural.size:
            electric = -0.5 * np.cross(flux, corners[natural] - center)                # (k, 3, 3): E0 / f' per corner
            along = np.linalg.norm(np.cross(normal[natural, None, :], electric), axis=2)
            if (along > 1e-9 * strength * self._extent).any():
                raise ValueError(f'{label}: the applied field induces E0 = -df/dt B0 x (x - c) / 2 along '
                                 f'{int((along > 1e-9 * strength * self._extent).any(axis=1).sum())} magnetic '
                                 'insulation / odd mirror faces, which hold n x E = 0: a natural face needs the field '
                                 'along it and the layer centre on its plane')
        zero = np.flatnonzero(self._zero_face & reached)
        if zero.size and (np.linalg.norm(np.cross(normal[zero], flux), axis=1) > 1e-9 * strength).any():
            raise ValueError(f'{label}: the applied field runs along a perfect magnetic conductor / symmetry / even '
                             'mirror face (held H_t = 0): with infinite elements the field must cross every such face '
                             'at right angles')
        n_dofs = self.dofs.n_dofs
        layer = self._layer_positions
        layer_local = self._element_dofs[layer]                                       # (l, 6)
        interface = np.zeros(n_dofs, dtype=bool)
        interface[layer_local.ravel()] = True
        interface &= self._inner_edge
        ids = np.flatnonzero(interface)
        ends = mesh.edges[ids].astype(np.int64)   # degree 1: dof = mesh edge, lower node first
        lift = np.zeros(n_dofs)
        lift[ids] = (mesh.points[ends[:, 1]] - mesh.points[ends[:, 0]]).astype(np.float64) @ (flux / MU0)
        current = np.zeros((self.elements.size, 3))
        current[layer] = np.einsum('lk,lkc->lc', lift[layer_local], self._curls[layer])
        mass = scatter_local(n_dofs, layer_local, np.einsum('lij,lj->li', MU0 * self._layer_mass_unit,
                                                            lift[layer_local]))
        # interface faces: one side an inner element, the other a layer element (its window position: `owner`)
        sides = mesh.face_elements.astype(np.int64)
        both = (sides >= 0).all(axis=1)
        first, second = np.maximum(sides[:, 0], 0), np.maximum(sides[:, 1], 0)
        inner, layer_mask = self._infinite.inner, self._infinite.layer
        first_layer = both & layer_mask[first] & inner[second]
        faces = np.flatnonzero(first_layer | (both & inner[first] & layer_mask[second]))
        position = np.full(self.window.size, -1, dtype=np.int64)
        position[self.elements] = np.arange(self.elements.size)
        owner = position[np.where(first_layer[faces], first[faces], second[faces])]
        face_nodes = mesh.faces[faces].astype(np.int64)                                # (f, 3)
        match = (mesh.tets[self.elements[owner]].astype(np.int64)[:, :, None]
                 == face_nodes[:, None, :]).astype(np.float64)                          # (f, 4, 3) local node = corner
        rule = triangle_rule(2)
        mu = np.column_stack([1.0 - rule.points.sum(axis=1), rule.points])           # (q, 3) of the face corners
        lam = np.einsum('kaj,qj->kqa', match, mu)                                      # (f, q, 4) of the layer element
        face_corners = mesh.points[face_nodes].astype(np.float64)                     # (f, 3, 3)
        points = np.einsum('qj,kjc->kqc', mu, face_corners)
        areas = np.cross(face_corners[:, 1] - face_corners[:, 0], face_corners[:, 2] - face_corners[:, 0])
        outward = np.einsum('kc,kc->k', areas, face_corners.mean(axis=1) - self._centroids[owner]) > 0.0
        areas *= np.where(outward, 1.0, -1.0)[:, None]                                 # n_L 2 |f|, out of the layer
        electric = -0.5 * np.cross(flux, points - center)                              # (f, q, 3) E0 / f'
        grads = self._grads[owner]
        basis = (lam[:, :, _A, None] * grads[:, None, _B, :] - lam[:, :, _B, None] * grads[:, None, _A, :])
        present = match.any(axis=2)
        on_face = present[:, _A] & present[:, _B]                                      # (f, 6) the face's edges
        local = -np.einsum('q,kqc,kqec->ke', rule.weights, np.cross(areas[:, None, :], electric), basis)
        load = scatter_local(n_dofs, self._element_dofs[owner], np.where(on_face, local, 0.0))
        self._lift_unit, self._lift_current, self._lift_mass, self._interface_load = lift, current, mass, load
        self._lift_load = load - mass
        self._lift_energy = float(lift @ mass)

    def _image_maps(self):
        """[(reflect(point) -> point, sign)] of the identity and the mirror images across the model mirror planes
        (sign: the product of the plane signs); None with two planes on one axis (an infinite row of images)."""
        planes = {}
        for face, sign in self.mirror_faces.items():
            axis = 'xyz'.index(face[0])
            if axis in planes:
                return None
            planes[axis] = (self._planes[face], sign)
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

    def _line_profile(self, start, end) -> np.ndarray:
        """Circulation along each held edge of the field of a unit current on the infinite line through start -> end
        (along start -> end): d_phi / 2 pi of the edge about the line (exact for a straight edge: the field lies in the
        planes normal to the line, the 2D line-current field there); ValueError when a held node lies on the line."""
        direction = np.asarray(end, dtype=np.float64) - start
        length = float(np.linalg.norm(direction))
        if not length > LINE_CLEARANCE * self._extent:
            raise ValueError(f'{self._label()}: a conductor line has coincident ends')
        direction /= length

        def across(points):
            offset = points - start
            return offset - np.outer(offset @ direction, direction)

        low, high = across(self._held_low), across(self._held_high)
        clearance = min(float(np.sqrt(np.einsum('ec,ec->e', low, low)).min(initial=np.inf)),
                        float(np.sqrt(np.einsum('ec,ec->e', high, high)).min(initial=np.inf)))
        if not clearance > LINE_CLEARANCE * self._extent:
            raise ValueError(f'{self._label()}: a held outer node lies on the line of a transport conductor (or of '
                             'its mirror image)')
        angle = np.arctan2(np.cross(low, high) @ direction, np.einsum('ec,ec->e', low, high))
        return angle / (2.0 * math.pi)

    # --- time stepping --------------------------------------------------------
    def _sc_law(self, current, critical) -> tuple:
        """(E (s, 3), rho (s,), spread (s,)) of the superconducting elements at their J (s, 3): E = rho J with rho and
        the slope dE/d|J| of superconductor.parallel_law, dE/dJ = rho I + spread J J^T with spread = (slope - rho) /
        |J|^2 (0 at J = 0); overflow gives inf (the caller rejects it)."""
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            squared = np.einsum('sc,sc->s', current, current)
            resistivity, slope = parallel_law(np.sqrt(squared), critical, self._sc_index, self._sc_field,
                                              self._sc_normal)
            spread = np.where(squared > 0.0, (slope - resistivity) / np.maximum(squared, np.finfo(np.float64).tiny),
                              0.0)
        return resistivity[:, None] * current, resistivity, spread

    def _law(self, current, critical) -> tuple:
        """(E (m, 3), superconductors' rho (s,), spread (s,)) at the element J (m, 3): diag(rho) J on the linear
        elements (_linear_field: the infinite-element layer mapped), the power law on the superconductors."""
        electric = self._linear_field(current)
        if not self._superconducting:
            return electric, None, None
        sc_field, resistivity, spread = self._sc_law(current[self._sc_positions], critical)
        electric[self._sc_positions] = sc_field
        return electric, resistivity, spread

    def _current(self, values, offset=None) -> np.ndarray:
        """J (m, 3) per window element of h (minus offset: the lift's f J(g) of an infinite-element layer, which reads
        the reduced field h - f g)."""
        current = np.einsum('mk,mkc->mc', values[self._element_dofs], self._curls)
        return current if offset is None else current - offset

    def _linear_field(self, current) -> np.ndarray:
        """E (m, 3) of the linear law at J (m, 3): diag(rho) J, the infinite-element layer's mapped rho_air T J / |K|
        (0 on superconductors and beyond the layer)."""
        electric = self._rho * current
        if self._layer_resistive is not None:
            layer = self._layer_positions
            electric[layer] = np.einsum('lcd,ld->lc', self._layer_resistive, current[layer])
        return electric

    def _operator(self, scale, current, resistivity, spread, magnetic=None) -> tuple:
        """(reduced free-free tangent, revision), its held rows in _held_coupling: the constant part (c0 / dt) M + sum
        |K| C diag(rho) C^T per c0 / dt (a linear model keeps the matrix, its held rows and its factor while it holds),
        plus the superconductors' |K| C D C^T and the saturable elements' (c0 / dt) sum_q w_q W_i . dB/dH W_j."""
        key = scale_key(scale)
        if self._constant is None or self._constant[0] != key:
            self._constant = (key, scale * self._mass_data + self._curl_data)
            self._linear_key = None
        if not self._nonlinear:
            if self._linear_key is None:
                self._revision += 1
                data = self._constant[1]
                self._linear_key = (key, self._reduced(data), self._revision, self._coupling(data))
            self._held_coupling = self._linear_key[3]
            return self._linear_key[1], self._linear_key[2]
        data = self._constant[1].copy()
        if self._superconducting:
            if not (np.all(np.isfinite(resistivity)) and np.all(np.isfinite(spread))):
                raise FieldNotConverged(f'{self._label()}: non-finite dE/dJ (the power law overflowed): a shorter '
                                        'step')
            sc_current = current[self._sc_positions]
            response = np.einsum('sic,sc->si', self._sc_curls, sc_current)   # C J
            blocks = (resistivity[:, None, None] * self._sc_curl_outer
                      + (self._sc_volume * spread)[:, None, None] * response[:, :, None] * response[:, None, :])
            self._pattern.add(data, 1, blocks)
        if magnetic is not None:
            self._pattern.add(data, self._saturable_group, scale * self._saturable.tangent(magnetic[1]))
        self._revision += 1
        self._held_coupling = self._coupling(data)
        return self._reduced(data), self._revision

    def _coupling(self, data):
        """CSR K[held, :] (n_held, n_dofs) of the tangent data when a conductor crossing the window has drive 'circuit'
        (the held edges move with the circuit current within a step: circuit_solve), else None."""
        if not (self._circuit_moves_held and self._held.size):
            return None
        return self._pattern.full(data)[self._held]

    def _reduced(self, data):
        """The factor's operator of the tangent data: the free-free block, with periodic ties P^T K_ff P on the class
        roots (the slot map kept per pattern: one reduced pattern for every tangent)."""
        matrix = self._pattern.reduced(data)
        return matrix if self._reduction is None else self._reduction.reduce(matrix)

    def _solve(self, matrix, rows, revision, reference=0.0) -> np.ndarray:
        """Free-set solution (host float64) of the factor's operator `matrix` of `revision` for free-set rows: with
        periodic ties the rows are restricted (P^T) and the class-root solution prolonged (P: every tied edge = sign x
        its root); every factor solve goes through here."""
        reduction = self._reduction
        if reduction is not None:
            rows = reduction.restrict(rows)
        solution = np.real(to_host(self._factor_solve(matrix, rows, revision, reference)))
        return solution if reduction is None else reduction.prolong(solution)

    def _attempt(self, time, dt, dt_previous, coefficients=None) -> _HStep3:
        """One step of the scheme to `time` (no committed state changes; the conductors' circuit currents are back at
        their committed values on an exception, else in the step's `saved` for _discard): Newton with the exact convex
        line search; FieldNotConverged on failure. coefficients: the external circuit's StageCoefficients of this step
        (their c must be the field's c0 / dt); with an external circuit every Newton iteration first solves the
        linearised field with the circuit closed (_coupled_step), converging when that step is within the tolerance
        and the circuit currents settled (a linear field: one coupled solve), else moves the held edges onto the new
        circuit currents and takes the free-edge Newton step with its line search; CircuitNotConverged when the
        circuit's Newton fails."""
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
                magnet) -> _HStep3:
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
        for conductor in self.conductors:   # the EMF around a ring: the load V C on its section's rim
            if conductor.ring and conductor.drive == 'voltage':
                edges, signs = conductor.section
                mass_history[edges] += conductor.emf(time) * signs
        critical = self._critical(time)
        values = self.values.copy()
        if len(self._history) >= 2 and self._nonlinear:   # linear predictor from the last two committed states
            (t_now, h_now, *_), (t_before, h_before, *_) = self._history[:2]
            if t_now > t_before:
                values = values + (time - t_now) / (t_now - t_before) * (h_now - h_before)
        values[self._held] = self._held_values(time)
        coupled = self.circuit is not None   # (also without circuit-driven conductors: the circuit steps along)
        if coupled and coefficients is None:
            raise RuntimeError(f'{self._label()}: a step with an external circuit needs its stage coefficients')
        circuit_rows = [k for k, conductor in enumerate(self.conductors) if conductor.drive == 'circuit']
        constrained = bool(self._constrained)   # rings with a prescribed current: C h = I, their V the multipliers
        exits = NewtonExits(self, coupled)
        iterations = 0
        converged = False
        while iterations < self.max_iterations:
            iterations += 1
            current = self._current(values, offset)
            electric, resistivity, spread = self._law(current, critical)
            magnetic = self._magnetic(values)
            residual = self._residual(values, scale, mass_history, electric, magnetic)
            matrix, revision = self._operator(scale, current, resistivity, spread, magnetic)
            if constrained:
                self._step_operator = (matrix, revision)
            if coupled:   # the linearised field with the circuit closed: the step and the new circuit currents
                before = self._drawn_currents(time)[circuit_rows]
                step = self._coupled_step(values, residual, time, dt, coefficients, matrix, revision)
                after = self._drawn_currents(time)[circuit_rows]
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
            if coupled or (constrained and self._nonlinear):   # (a linear field: the constrained full step does it)
                target = self._held_values(time) - values[self._held]
                defect = self._ring_defect(values, time)
                noise = RING_NOISE * np.abs(self._sections * values).sum(axis=1)
                if np.any(target) or np.any(np.abs(defect) > noise):
                    # onto the new currents along the inductive (K-orthogonal) correction
                    values = values + self._saddle(np.zeros(values.size), defect, target)[0]
                    current = self._current(values, offset)
                    before = resistivity
                    electric, resistivity, spread = self._law(current, critical)
                    magnetic = self._magnetic(values)
                    residual = self._residual(values, scale, mass_history, electric, magnetic)
                    if self._stiffened(before, resistivity):   # a start above J_c: the tangent at the new J
                        matrix, revision = self._operator(scale, current, resistivity, spread, magnetic)
                        self._step_operator = (matrix, revision)
            free_residual = residual[self._free_index]
            # a kept-factor re-solve is judged against the state (max |h|: the convergence test's scale)
            reference = float(np.abs(values).max(initial=0.0))
            if constrained:   # the step that keeps the rings' currents; the descent of Phi along it: r - V C, V = -mu
                update, multipliers = self._saddle(-residual, self._ring_defect(values, time),
                                                   np.zeros(self._held.size), reference)
                solution = update[self._free_index]
                free_residual = free_residual + (multipliers @ self._sections)[self._free_index]
            else:
                solution = self._solve(matrix, -free_residual, revision, reference=reference)
                update = np.zeros(self.values.size)
                update[self._free_index] = solution
            size = float(np.abs(solution).max(initial=0.0))
            if not math.isfinite(size):
                raise FieldNotConverged(f'{self._label()}: non-finite Newton update at t = {time:.9g} s')
            action = exits.full_step(iterations, size, values)
            if action is not None:   # (coupled: only the settled circuit test ends the step, RETRY)
                values = values + update
                if action == CONVERGED:
                    converged = True
                    break
                continue
            action = exits.energy_floor(float(solution @ free_residual))
            if action == CONVERGED:
                converged = True
                break
            if action == RETRY:   # a round-off update: dropped, the next coupled step decides
                continue
            alpha = self._line_search(update, solution, free_residual, current, electric, scale, critical, time,
                                      magnetic)
            values = values + alpha * update
        self._newton_iterations += iterations
        if not converged:
            raise FieldNotConverged(f'{self._label()}: Newton did not converge in {self.max_iterations} iterations at '
                                    f't = {time:.9g} s (dt {dt:.3g} s)')
        current = self._current(values, offset)
        electric, _, _ = self._law(current, critical)
        magnetic = self._magnetic(values)
        residual = self._residual(values, scale, mass_history, electric, magnetic)
        multipliers = np.zeros(0)
        if constrained:   # the rings with a prescribed current: their EMF completes the residual
            multipliers = self._ring_voltages(residual)
            residual = residual - multipliers @ self._sections
        held_power = float(values[self._held] @ residual[self._held])
        currents = self._drawn_currents(time)
        voltages = self._conductor_profiles @ residual[self._held]   # each drive's boundary work per drawn ampere
        solved = iter(multipliers.tolist())   # (_constrained: in the order of the conductors)
        for index, conductor in enumerate(self.conductors):
            if conductor.ring:
                edges, signs = conductor.section
                emf = conductor.emf(time) if conductor.drive == 'voltage' else next(solved)
                currents[index] = signs @ values[edges]
                voltages[index] = emf * conductor.series
                held_power += emf * float(currents[index])
        saturable = self._saturable_step(magnetic)
        hysteresis = self._pending_hysteresis(magnetic)
        layer = None
        if self._cut_load is not None:   # the applied field's input through the periodic cuts
            layer = (dt * rate * float(self._cut_load @ values), 0.0)
        if offset is not None:   # the layer holds r = h - f g: its stored energy, work and the applied field's input
            change = scale * dt * values - history                          # c0 h - hist
            weighted = float(self._lift_mass @ change)                      # g . M_layer (c0 h - hist)
            reduced = float((values - lift * self._lift_unit) @ self._lift_mass)   # r . M_layer g
            curl = float(np.einsum('m,mc,mc->', self._volume, electric, self._lift_current))   # g . K_layer r per f
            boundary = float(self._interface_load @ values)
            # input: - dt [f g . M_layer (c0 r - hist_r) / dt + f g . K_layer r + rate L . h]; work: r in the layer
            supplied = lift * weighted - dt * rate * lift * self._lift_energy + dt * (lift * curl + rate * boundary)
            layer = (-supplied, -(dt * rate * reduced + lift * weighted))
        return _HStep3(time, dt, values, flux_history, scale, current, electric, critical, held_power, currents,
                       voltages, iterations, saturable, saved, lift, layer, magnet, hysteresis)

    def _coupled_step(self, values, residual, time, dt, coefficients, matrix, revision) -> np.ndarray:
        """Newton step (n_dofs: the held edges' moves included) of the linearised field with the external circuit
        closed (FieldCircuit.solve_transient over circuit_solve; the conductors' circuit_current updated): right-hand
        side [-r; the ring currents without the circuit conductors - C h; the held targets without them - h_held] (their
        currents enter by the ports)."""
        self._step_operator = (matrix, revision)
        if self._noticed_revision != revision:   # the circuit's cached port responses are keyed by the operator
            self.circuit.operator_changed(('h', revision))
            self._noticed_revision = revision
        self._solve_reference = float(np.abs(values).max(initial=0.0))
        held = self._held_values(time, circuit=False) - values[self._held]
        rhs = np.concatenate((-residual, self._ring_defect(values, time, circuit=False), held))
        solution = self.circuit.solve_transient(self, None, rhs, time, dt, coefficients=coefficients)
        return np.real(np.asarray(solution[:values.size], dtype=np.float64))

    def _ring_defect(self, values, time, circuit=True) -> np.ndarray:
        """Drawn currents the constrained rings lack at h (k,) [A]: prescribed - C h (circuit False: 0 prescribed for
        those of drive 'circuit')."""
        wanted = np.array([conductor.prescribed(time) if circuit or conductor.drive != 'circuit' else 0.0
                           for conductor in self._constrained])
        return wanted - self._sections @ values

    def _ring_responses(self) -> tuple:
        """(Z = K_ff^-1 C_f as rows (k, n_free), S = C_f Z^T (k, k)) of the current tangent (_step_operator), kept per
        operator revision (a linear model: no extra solve per step)."""
        matrix, revision = self._step_operator
        if self._response_cache is None or self._response_cache[0] != revision:
            columns = self._sections[:, self._free_index]
            responses = np.array([self._solve(matrix, column, revision) for column in columns])
            self._response_cache = (revision, responses, columns @ responses.T)
        return self._response_cache[1], self._response_cache[2]

    def _ring_voltages(self, residual) -> np.ndarray:
        """Drawn EMF of the constrained rings (k,) [V] at a step residual r (without them): the V of r_f = V C_f as the
        next Newton step's multipliers, S^T V = Z r_f (insensitive to what the Newton tolerance leaves in r_f)."""
        responses, schur = self._ring_responses()
        return np.linalg.solve(schur.T, responses @ residual[self._free_index])

    def _saddle(self, rows, constraint, held, reference=0.0) -> tuple:
        """(dh (n_dofs), mu (k)) of the current tangent (_step_operator) with the held edges moved and the ring currents
        set: K dh + C^T mu + B nu = rows on the free rows (B the held-edge selector, C the section rows), C dh =
        constraint, dh_held = held, so dh_free = u - Z mu, u = K_ff^-1 (rows_f - K_fh held) (K_fh = K[held, free]^T:
        _held_coupling, symmetric), mu = S^-1 (C (u, held) - constraint). A nonzero `held` needs the coupling
        (conductors crossing the window with drive 'circuit')."""
        matrix, revision = self._step_operator
        free_rows = rows[self._free_index]
        if held.size and np.any(held):
            if self._held_coupling is None:
                raise RuntimeError(f'{self._label()}: a held-edge move without the tangent coupling (only conductors '
                                   "of drive 'circuit' move the held edges within a step)")
            free_rows = free_rows - (self._held_coupling.T @ held)[self._free_index]
        step = np.zeros(self.values.size)
        if np.any(free_rows):
            step[self._free_index] = self._solve(matrix, free_rows, revision, reference)
        step[self._held] = held
        multipliers = np.zeros(len(self._constrained))
        if multipliers.size:
            responses, schur = self._ring_responses()
            multipliers = self._solve_multipliers(schur, self._sections @ step - constraint)
            step[self._free_index] -= multipliers @ responses
        return step, multipliers

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(conductor, column, voltage_scale, series, offset)] of the conductors with drive 'circuit' in the layout of
        circuit_solve (column: p_c / joined on the held edges, a ring's 1 / joined on its current row: the circuit
        current of the joined conductor sets its held line-field profile / its section current), voltage_scale =
        -joined: V = -p_c . nu = p_c . R_held, the profile's reaction (the conductor's _voltage: its share of the
        boundary work per ampere; images in parallel share it), a ring's -joined series: V = -series mu, the EMF around
        the full loop; no series term, no offset (the field's history is in the right-hand side)."""
        return [(conductor, self._port_columns[conductor.name], -conductor.joined * conductor.series, 0.0, 0.0)
                for conductor in self.conductors if conductor.drive == 'circuit']

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution x = [dh (n_dofs); mu (constrained rings); nu (held edges)] of the current Newton tangent for rhs =
        [a (n_dofs); b (rings); d (held edges)]: K dh + C^T mu + B nu = a (B the held-edge selector), C dh = b, dh_held
        = d (_saddle; nu = a_held - K[held, :] dh - C_held^T mu: minus the held rows' linearised residual, the held
        reaction). Linear in rhs; symmetric, so port responses are reciprocal."""
        n_dofs, n_rings = self.dofs.n_dofs, len(self._constrained)
        rhs = np.real(np.asarray(to_host(rhs), dtype=np.complex128)).astype(np.float64)
        rows, constraint, held = rhs[:n_dofs], rhs[n_dofs:n_dofs + n_rings], rhs[n_dofs + n_rings:]
        reference = self._solve_reference if np.any(rows) else 0.0   # a port column: judged on its own norm
        step, multipliers = self._saddle(rows, constraint, held, reference)
        reaction = rows[self._held] - (self._held_coupling @ step if self._held_coupling is not None
                                       else np.zeros(self._held.size))
        if n_rings:
            reaction = reaction - multipliers @ self._sections[:, self._held]
        return np.concatenate((step, multipliers, reaction))

    def _residual(self, values, scale, mass_history, electric, magnetic=None) -> np.ndarray:
        residual = scale * (self._mass @ values) - mass_history
        local = np.einsum('mkc,mc->mk', self._curls, electric) * self._volume[:, None]   # |K| C E
        residual += scatter_local(self.dofs.n_dofs, self._element_dofs, local)
        if magnetic is not None:
            residual += scatter_local(self.dofs.n_dofs, self._saturable.dofs, scale * magnetic[2])
        if not np.all(np.isfinite(residual)):
            raise FieldNotConverged(f'{self._label()}: non-finite residual (the power law overflowed: |J| >> J_c; '
                                    'a shorter step)')
        return residual

    def _line_search(self, update, solution, free_residual, current, electric, scale, critical, time,
                     magnetic=None) -> float:
        """Exact minimum of the convex Phi along the update (with the vector Jiles-Atherton law, which has no potential,
        the point where the residual along the update vanishes: h_hysteresis): safeguarded 1D Newton on dPhi/dalpha =
        slope0 + alpha (dh^T (c0/dt) M dh + sum |K| dJ . diag(rho) dJ) + sum_sc |K| dJ . (E(J + alpha dJ) - E(J))
        + (c0/dt) sum_q w_q dH . (B(H + alpha dH) - B(H)) (the saturable and hysteretic points: the co-energy W along
        the direction), the bracket grown to ALPHA_MAX; bisection as h_formulation._line_search (rtsafe)."""
        slope0 = float(solution @ free_residual)
        if not slope0 < 0.0:
            raise FieldNotConverged(f'{self._label()}: the Newton update is no descent direction at t = {time:.9g} s '
                                    f'(dPhi = {slope0:.3g})')
        change = self._current(update)
        curvature = (scale * float(update @ (self._mass @ update))
                     + float(np.einsum('m,mc,mc->', self._volume, self._linear_field(change), change)))
        positions = self._sc_positions
        sc_current, sc_change, sc_field = current[positions], change[positions], electric[positions]
        weighted = self._sc_volume[:, None] * sc_change
        if magnetic is not None:
            mass, point_field, point_flux = self._saturable, magnetic[0], magnetic[1].flux
            point_change = mass.field(update)

        def derivatives(alpha):
            self._line_search_evaluations += 1
            trial = sc_current + alpha * sc_change
            trial_field, resistivity, spread = self._sc_law(trial, critical)
            with np.errstate(over='ignore', invalid='ignore'):
                first = slope0 + alpha * curvature + float(np.einsum('sc,sc->', weighted, trial_field - sc_field))
                along = np.einsum('sc,sc->s', trial, sc_change)
                second = curvature + float(self._sc_volume
                                           @ (resistivity * np.einsum('sc,sc->s', sc_change, sc_change)
                                              + spread * along * along))
            if magnetic is not None:
                along_field, bend = mass.line_terms(point_field, point_change, point_flux, alpha)
                first, second = first + scale * along_field, second + scale * bend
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
        idle = np.zeros((self.elements.size, 3))
        return self._line_search(update, update, residual, idle, idle, 1.0, self._critical(self.time), self.time,
                                 magnetic)

    def _accept(self, step) -> tuple:
        """Commit the step: the external circuit (returns its switches flipped at the step end, () without one), h,
        history, energies, loss records, element fields."""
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
        if step.layer is not None:   # the reduced field in the infinite-element layer (_newton)
            layer_input, layer_work = step.layer
            supplied += layer_input
            work += layer_work
        density = np.einsum('mc,mc->m', step.field, step.current)   # W/m^3 per window element (reference volume)
        power = float(self._volume @ density)
        energies = self._energies
        energies['input_energy'] += step.dt * step.held_power + supplied
        energies['loss_energy'] += step.dt * power
        energies['loss_power'] = power
        self._loss_energy += step.dt * density   # the heat port's window (the infinite-element layer zeroed on take)
        work -= self._accept_hysteresis(step.hysteresis, self._volume)
        energies['numerical_dissipation'] += work - (energy_new - energy_old)
        energies['magnetic_energy'] = energy_new
        self._loss_times.append(step.time)
        self._loss_totals.append(energies['loss_energy'])
        self._loss_time += step.dt
        for region in self.superconductors:
            loss = float(self._volume[region.positions] @ density[region.positions])
            region.record(step.time, loss, step.dt * loss)
        for conductor, current, voltage in zip(self.conductors, step.currents, step.voltages):
            loss = float(self._volume[conductor.positions] @ density[conductor.positions])
            conductor.current, conductor.voltage = float(current), float(voltage)
            conductor.record(step.time, loss, step.dt * loss)
        self.values = step.values
        self.time = step.time
        self.n_steps += 1
        self._peak = max(self._peak, float(np.abs(step.values).max(initial=0.0)))
        self._flux = flux
        self._remanent = None if step.magnet is None else step.magnet[0]
        self._history = [(step.time, step.values, step.lift, flux, self._remanent)] + self._history[:3]
        self._lift_factor = step.lift
        self._element_current = (step.current if self._infinite is None   # the moment: the modelled region only
                                 else np.where(self._hidden[:, None], 0.0, step.current))
        self._set_fields(step, density)
        for recorder in self.step_recorders:
            recorder.record(self)
        return flipped

    def _lift_stored(self, values, factor) -> float:
        """The infinite-element layer's stored-energy correction -f h . M_layer g + f^2 g . M_layer g / 2 (its energy
        of the reduced field; 0 without the lift)."""
        if self._lift_unit is None:
            return 0.0
        return -factor * float(values @ self._lift_mass) + 0.5 * factor * factor * self._lift_energy

    def _set_fields(self, step, density) -> None:
        """The element fields of the accepted step (0 in an infinite-element layer and beyond it)."""
        mean_field = np.einsum('mk,mkc->mc', step.values[self._element_dofs], self._mean_operator)
        current, electric = self._element_current, step.field
        if self._infinite is not None:
            hidden = self._hidden
            mean_field[hidden] = 0.0
            electric = np.where(hidden[:, None], 0.0, electric)
            density = np.where(hidden, 0.0, density)
        flux = self._mu * mean_field
        self._add_remanence(flux, step)
        if step.saturable is not None:   # the point mean of B(H)
            flux[self._saturable.positions] = step.saturable[2]
        self._mean_flux = flux
        ratio = np.zeros(self.elements.size)
        if self._superconducting:
            sc_current = step.current[self._sc_positions]
            ratio[self._sc_positions] = current_ratio(np.sqrt(np.einsum('sc,sc->s', sc_current, sc_current)),
                                                      step.critical)
        columns = {'B_abs': np.sqrt(np.einsum('mc,mc->m', flux, flux)),
                   'H_abs': np.sqrt(np.einsum('mc,mc->m', mean_field, mean_field)),
                   'J_abs': np.sqrt(np.einsum('mc,mc->m', current, current)),
                   'q_loss': density, 'J_ratio': ratio}
        for index, axis in enumerate('xyz'):
            columns.update({f'B_{axis}': flux[:, index], f'H_{axis}': mean_field[:, index],
                            f'J_{axis}': current[:, index], f'E_{axis}': electric[:, index]})
        for name, values in columns.items():
            full = self._element_values[name]
            full[self.elements] = values
            self._state[name][...] = self.xp.asarray(full, dtype=DTYPE)

    def _unfolded_moment(self, positions, centre, touched) -> np.ndarray:
        """1/2 int (r - c) x J dV [A m^2] of the window elements at `positions` joined with their images across the
        mirror planes `touched`: c = centre with each plane's coordinate, a plane normal to axis a of sign s multiplies
        the a part by (1 + s) and the others by (1 - s) (J polar: m' = -s R m about a point on the plane); nan with two
        planes on one axis (an infinite row of images)."""
        axes = [face[0] for face in touched]
        if len(set(axes)) != len(axes):
            return np.full(3, np.nan)
        centre = np.array(centre, dtype=np.float64)
        factors = np.ones(3)
        for face in touched:
            axis, sign = 'xyz'.index(face[0]), self.mirror_faces[face]
            centre[axis] = self._planes[face]
            part = np.full(3, 1.0 - sign)
            part[axis] = 1.0 + sign
            factors *= part
        return factors * self._moment(positions, centre)

    def _moment(self, positions, centre) -> np.ndarray:
        """1/2 int (r - centre) x J dV [A m^2] over the window elements at `positions` (J constant per element:
        exact with the element centroids)."""
        arms = self._centroids[positions] - centre
        return 0.5 * (self._volume[positions] @ np.cross(arms, self._element_current[positions]))

    # --- helpers -------------------------------------------------------------
    def _outer(self, faces, what) -> np.ndarray:
        """Positions in outer_faces of mesh faces (ValueError unless all are outer window faces)."""
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        positions = np.minimum(np.searchsorted(self.outer_faces, faces), self.outer_faces.size - 1)
        if faces.size == 0 or not np.array_equal(self.outer_faces[positions], faces):
            raise ValueError(f'{self._label()}: {what} needs outer window faces')
        return positions
