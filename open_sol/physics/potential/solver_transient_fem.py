"""Electric currents in the time domain (conduction plus displacement) on triangle (planar / axisymmetric) or
tetrahedron meshes (PotentialTransientFEMPhysics): -div(sigma grad phi) - d/dt div(eps0 eps grad phi) = q by real
Lagrange P1 / P2 on the window elements, sigma = sigma_dc and eps = eps_dc per axis (diagonal; electric_currents_ac's
material arrays; sigma becomes the full tensor sigma_dc (I + Delta)^-1 where the resistivity_change slot of
solid_currents_piezoresistive sets Delta: piezoresistive.strained_conductivity, re-assembled and refactorised per
transfer). In time: backward Euler or variable-step BDF2 (core.time_stepping.bdf_coefficients), each step
(G + c0 / dt C) phi_n+1 = (w_n Q_n + w_previous Q_n-1) / dt + loads with G the conduction and C the capacitance
(eps0 eps) stiffness, Q = C phi the charge; held values at the step end.

Changing permittivity (eps_dc or relaxation_delta_eps an expression of t or a state field): the charges Q_k, not the
potentials, are the history. A host rebuild with another C (or other polarisation strengths) keeps for each history
point its charge defect Q_k - C_new phi_k (_carry_charge; none while the permittivity is constant); the defects join
the step's right-hand side, the displacement reactions and J_disp, so an isolated electrode keeps its charge and a held
one draws V dC/dt. The permittivity is constant over a study step and jumps between two: phi jumps with it, so adaptive
steps restart after a relative change above time_tolerance, or any one step after a restart (_sub_steps). The energy
balance then holds in numerical_dissipation also the work of the permittivity change (1/2 int E^2 d eps per volume).

Moving mesh (set_mesh_displacement: moving_geometry.MovingMeshHost; the nodes move with the material): d/dt (C(x) phi)
+ G(x) phi = loads, C and G on the geometry handed over last, which holds for the whole step; a host rebuild on another
geometry is another C and goes through the same charge defects, so an electrode of an open circuit keeps Q = C phi (its
voltage follows the gap) and a held one draws V dC/dt, exactly Q_n+1 - Q_n per step. The element mean of D of a history
point is carried along (ElementStretch.carried), so J_disp is the current of the moving charges. The mechanical work is
in numerical_dissipation. The charge moves with the nodes: right for solids and for insulating gas, not for a conducting
fluid that flows through its mesh. Elements whose polarisation or source is no nodal charge (_check_deformed_materials)
may move but not deform.

Terminals and grounds are electric_currents_ac's (solver_ac_fem module functions: claim_boundary, terminal_ties,
terminal_partition, propagated_held): ground V = 0, a voltage terminal held at its level(t), a current / floating /
circuit terminal ties its dofs to one floating unknown (fem.periodic_constraints class, shared with periodic pairs)
whose row carries the injected current. Levels: value, or value x a core.circuit_sources.SourceSpec waveform (DC, SIN,
PWL, PULSE, PWM; SPICE source text accepted), left-continuous at ideal edges. Volume current sources q [A/m^3]
(add_current_source) and prescribed normal current densities J_n [A/m^2] on boundaries (add_current_density: the
total current, conduction + displacement) likewise, on the right-hand side only (boundary_currents.CurrentSourceHost).
Terminal currents are the reactions of the full operator: conduction G phi plus displacement C dphi/dt (the scheme's
rate (c0 phi_n+1 - history) / dt), minus a source's share on the terminal's dofs, x scale (2D planar: thickness,
axisymmetric: 2 pi, 3D: 1), so terminals + grounds + sources sum to zero (conservation_records).

Steps (_sub_steps): every step(t, dt) runs sub-steps of the shared core.sub_steps.SubStepLoop (StepController with
max_step = time_step, adaptive on the dt ladder time_step / 2^k so the kept c0 / dt factors recur; adaptive_time_step
on the local error of phi at the free dofs, the pole states and P, and with an external circuit also
FieldCircuit.step_error with the ports' terminal voltages as their 'flux linkages'), landing on the drive waveforms'
and the circuit's breakpoints and switching events. Each sub-step is an _attempt (no committed state changes), then
_accept-ed or _discard-ed (a circuit Newton failure retakes it shorter, a switching event retakes it to its time).
Restarts: the initial state and every landing / switch flip is a restart point (an ideal edge makes phi jump right after
it): the two steps after it are backward Euler (BDF2 history only from points after the restart), the first of them is
not error-judged (from the jump no smooth stencil exists). Fields (element means) are published lazily, on the first
read after an accepted sub-step (state, fem_field, displacement_fields, element probes, solution_state: a run that
reads them every N steps pays the post-processing every N steps; the element geometry and rule weights are kept in an
ElementRuleCache per dof map), terminal values, totals and series per accepted sub-step.

Initial state (initial): 'rest' phi = 0 at t0 (the drives switch on with the first step: an ideal step from 0; an
external circuit from its IC= state); 'stationary' the DC conduction solution G phi = q at the drives' t0 values
(sigma_dc > 0 needed in every window element: an insulator leaves its potential undetermined), with an external
circuit closed through its terminals at its operating point at the sources' t0 values (FieldCircuit.
start_operating_point on the G operator: inductors shorted, capacitors open, nonlinear devices by Newton), which
becomes the circuit's committed transient state (charges, fluxes, switch states, port projections), so a DC-biased
network stays at rest from the first step; IC= of the netlist is refused there.

Contact layers (add_contact_layer, contact_layers.ContactLayerHost): a film's conductance G per area joins the
conduction operator and its capacitance C per area the capacitance operator on dofs doubled along it (at create), so
reactions, totals and energies include them; per film its current G dphi + C d(dphi)/dt, loss and stored energy are
series and scalars, its loss G dphi^2 also in q_joule and the heat port's loss window (half to each element beside a
film facet, whole under an electrode: ContactLayerHost._film_heat). Current shells (add_current_shell,
shells.ShellHost): a shell's sheet conductance G_s joins the conduction and its C_s the capacitance operator as
tangential terms; per shell its loss and stored energy are series and scalars, its loss also in q_joule and the heat
port's loss window (the elements beside it).

Open boundaries (solver_ac_fem.OpenBoundaryHost, shared with electric_currents_ac): periodic conditions tie dofs in
the same classes as the tied terminals (add_periodic_condition: both operators see the ties through the one
reduction); an infinite-element layer (set_infinite_elements) stretches sigma and eps0 eps alike (two real stretched
stiffnesses: G and C of the layer), holds its outer surface and the elements beyond at 0 (ground at infinity), so the
totals (phi.G phi, phi.C phi / 2) include the exterior, the element fields read 0 there, and the current to infinity
(conduction + displacement reactions on the held outer surface) joins the current balance.

Dielectric dispersion (dispersion_transient.py; the materials' arrays and pole tables of electric_currents_ac through
solver_ac_fem.DispersionHost): eps_dc is the static permittivity, C is assembled from eps_inf = eps_dc - the strengths,
and every Debye relaxation / pole, Lorentz pole and Drude conductor (drude_tau: its conduction leaves G) is a pole term
whose auxiliary state steps with the field's scheme and history points and is eliminated per step: the operator per
scale c0 / dt is the stiffness of sigma + scale eps0 eps_inf + the poles' coefficient(scale) (one more assembly per new
operator), their history a load. Their currents join the terminal reactions (polarisation: displacement, Drude:
conduction), the totals add dielectric_loss, the polarisation energy (in electric_energy) and the carriers'
kinetic_energy, the element fields their current, loss and energy densities. eps_dc_loss and Cole-Cole /
Havriliak-Negami relaxations have no finite pole form: refused, or with dispersion_fit (dispersion_fit.DispersionFit)
fitted over its frequency band by positive Debye relaxations, which are pole terms like the others (a constant loss then
has eps_dc at the fit's reference frequency); poles inside the infinite-element layer are refused;
a host rebuild during the run that changes the pole grouping raises (the committed states would not map).

Ferroelectric hysteresis (ferroelectric.py: electric Jiles-Atherton, component-wise, or with ferroelectric_model
'vector' the isotropic vector model of ferroelectric_vector.py (full symmetric dP/dE), on the elements with ferro_ps >
0; eps_dc there is the background permittivity): the charge vector becomes C phi - b(P(phi)), so a step is nonlinear and
solved by Newton (_ferro_solve) on the reduced residual with the tangent G + s C (+ poles: refused beside them) + s
K_chi (the differential permittivity dP/dE of the last sub-increment; the first iteration the upper slope at the
committed state), on one kept RecycledFactor (the operator LRU keeps only G + s C, whose matrix is reused): each new
tangent is first re-solved by CG on the factor of an earlier one (reuse_tolerance = magnetic.circuit
newton_reuse_tolerance: estimated error <= 1 % of nonlinear_tolerance x |phi|), refactorised when that fails or stalls;
a residual-norm line search (RESIDUAL_DECREASE, MIN_STEP, FIELD_ROUNDING: the magnetic transient's
rules), converged on the relative change of phi (nonlinear_tolerance) with the circuit port currents settled. A failed
Newton (or a model evaluation needing too many sub-increments) raises FieldNotConverged, which retakes the sub-step
shorter (StepController.newton_failed), with or without a circuit. The polarisation state rides in _past beside phi
(BDF2 history of P on the same points), in solution_state and the restore; P's rate joins the displacement reactions
and J_disp; the trapezoid work int E . dP is the total hysteresis_energy (taken out of numerical_dissipation) and joins
the heat loss window. Refused: hysteretic elements in the infinite-element layer or with dispersion poles, and a
material change of the ferro arrays (or of the hysteretic element set) during the run.

Heat port (currents_transient_heat_joule): enable_loss_window() makes every accepted sub-step add dt x the element means
of the loss density (J_cond . E = sigma |grad phi|^2 (minus the Seebeck part, below) plus the poles' dielectric and Drude
losses; 0 in the infinite-element layer) plus the losses of contact-layer films and current shells in the elements
beside them; take_loss_power(out) writes the mean since the previous call and restarts the window.

Thermoelectric ports (coupling.definitions_thermoelectric; weak forms there): the 'temperature_gradient' slot
(heat_currents_seebeck: heat's grad T, element means or, from quadratic heat, the values at the element corners; kept on
the host) times the seebeck array gives the Seebeck load -int sigma S grad T . grad v, added to every sub-step's
right-hand side until the next transfer (computed once per transfer, S change or host rebuild: _seebeck_drive); J_cond =
sigma (E - S grad T) in the reactions (conduction = G phi - the load), joule_loss (phi . (G phi - load) = int J_cond .
E), J_cond / q_joule and the loss window. Refused in Drude elements (their conduction is the carriers' pole term) and in
the infinite-element layer. currents_heat_peltier: enable_seebeck_flux_window() makes every accepted sub-step add dt x S
J_cond (element means, on quadratic elements the values at the element corners; conduction only: the displacement
current carries no heat) to a window that take_seebeck_heat_flux(out) hands out as its mean and restarts, like the loss
window. Cadence (the Joule coupling's): each physics' step reads the other's of the previous transfer, explicit
staggering (the currents' steps keep the grad T of heat's last step, heat's step the S J mean of the currents' last
window). heat_currents_seebeck also transfers once before the run's first step (runner initial transfer: heat's initial
condition or its steady solve at t0), so _start (a 'stationary' initial state too) and the first sub-step already carry
the Seebeck load.

Pyroelectricity (pyroelectric.py): P = p dT, dT from the 'temperature_rise' slot (heat_electric_pyroelectric) and the
temperature_change features (add_temperature_change, with waveforms), joins D: the charge vector is C phi - b, b = int P
. grad v. Its rate by the step's scheme (scale b_n+1 - (w_n b_n + w_previous b_n-1) / dt) joins the right-hand side and
leaves the displacement reactions, dP/dt joins J_disp; the history points keep their own b and P (_past), so the charge
through a shorted electrode is exactly the change of P. Only changes count: the initial state is screened. The work the
heating does on the field (int -E . dP) joins input_energy. The field P stays the ferroelectric polarisation. Refused in
the infinite-element layer.

Impressed currents and light (photovoltaic.ImpressedCurrents: impressed_current and light_intensity features, the
'light_intensity' slot of em_modes_currents_light): J_i = J_0 + b I joins the conduction current (load +int J_i . grad v
at the step end, out of the conduction reactions, J_cond and the Peltier window; its work on the field -int J_i . E
joins input_energy, joule_loss and q_joule stay sigma E^2). The photoconductivity s I at the step end joins G: the
assembled host is the dark one, a lit host (_lit_host) is it with s I added to G, sigma and the strained tensor, a
revision of its own for its operators. The last LIT_HOSTS levels are kept, so a chopped light reuses its factors; a
light that changes continuously costs a factorisation per step. The steps land on the waveforms' corners; a new
transferred intensity restarts adaptive ones.

Field-dependent materials (field_law_transient.TransientFieldLaws, add_field_law): a sigma_dc or eps_dc that is a
function of the own |E| is solved in every attempt (Newton, one factorisation of its own per iteration, the external
circuit inside each solve) at the end of the step; its share is left out of G and C and joins reactions, totals and
fields through the solved _Step.law. Every other material value of a state field is the one of the state before the
study step: _judge_lag compares it with the value the state after the step asks for and warns above LAG_LIMIT.

Factors: one real symmetric host LDL^T per operator scale c0 / dt (magnetic.circuit RecycledFactor(real=True)) in an
LRU of factor_cache entries in which the time_step operators (backward Euler and BDF2 at ratio 1) are evicted last;
scales within SCALE_MATCH of a kept one reuse it (t + dt rounding). External circuits: the port protocol
circuit_ports / circuit_solve (voltage_scale = scale: the port voltage is the terminal potential, independent of the
scheme); the circuit's response cache is keyed per (operator revision, scale)."""
import math
from collections import OrderedDict, namedtuple
from dataclasses import dataclass, replace

import numpy as np

from ...core.backend import to_host
from ...core.circuit import RESPONSE_CACHE_SIZE, TIME_MATCH, ic_elements, response_cache_bytes
from ...core.circuit_mna import ABSTOL as CIRCUIT_CURRENT_ATOL
from ...core.circuit_mna import ERROR_VOLTAGE_ATOL
from ...core.circuit_sources import SourceSpec, parse_source
from ...core.constants import DTYPE, EPS0
from ...core.damped_iteration import DampingSettings
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.iteration_log import IterationStream, active_log
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES
from ...core.model_check import STRICT, model_check_of, reported_elsewhere
from ...core.monitors import FieldProbe
from ...core.solver_base import SUB_STEPS, PhysicsSolver
from ...core.sub_steps import (FieldNotConverged, SubStepLoop, change_time_step, check_step_control, controller_at,
                               start_controller)
from ...core.time_stepping import (BDF_SCHEMES, StepController, bdf_coefficients, bdf_local_error,
                                   error_norm)
from ...fem.assembly import element_gradient_integrals, pattern_sum, scatter_local
from ...fem.assembly3d import assemble_lagrange_gradient_load_3d
from ...fem.corner_fields import flux_load
from ...fem.diffusion import ReducedSplit
from ...fem.indicators import lagrange_at
from ...fem.mesh import one_sided
from ...fem.renderer import FEMFieldRenderer
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d
from ...solvers.sparse_direct import SparseDirectSolver
from ..circuit_feature import MAX_TIME_TOLERANCE
from ..magnetic.circuit import RecycledFactor, newton_reuse_tolerance
from .boundary_currents import CurrentSourceHost, SourceRegion
from .contact_layers import (TRANSIENT_FILM_SCALAR_KEYS, ContactLayerHost, film_flux, film_jump, film_quadratic,
                             is_zero)
from .shells import ShellHost
from .moving_geometry import RIGID, ElementStretch, MovingMeshHost
from .dispersion_fit import fit_dispersion
from .dispersion_transient import PoleState, pole_memory_items, transient_poles
from .ferroelectric import (QUADRATIC_ROWS, FerroelectricTerm, FerroSubstepError, ferro_memory_items,
                            ferro_term_params)
from .charge_traps import TRAP_ARRAYS, TRAP_CARRIERS, TRAP_FIELDS, ChargeTraps
from .photovoltaic import LIGHT_ARRAYS, LIGHT_INTENSITY_SLOT, CurrentDrive, ImpressedCurrents
from .piezoresistive import RESISTIVITY_CHANGE_SLOT, strained_conductivity
from .pyroelectric import (PYROELECTRIC_ARRAYS, TEMPERATURE_RISE_SLOT, PyroelectricDrive, TemperatureChange,
                           checked_polarisation, checked_rise, copied_point, polarisation_rate, pyroelectric_vector)
from .renderer import SPACE_CHARGE_FIELD_INFOS
from .solver import SEEBECK_ARRAY, SEEBECK_SLOT
from .space_charge import (ELECTRODE_KIND, INTERFACE_KIND, OPEN_KIND, SPACE_CHARGE_FIELDS, Displacement,
                           SpaceChargeHost, SpaceChargeParts, facet_pairs)
from .field_law_transient import TransientFieldLaws
from .fields_ac import AC_OPERATOR_ARRAYS, CURRENTS_AC_SCHEMA, DISPERSION_ARRAYS
from .fields_transient import (CURRENTS_TRANSIENT_3D_FIELD_INFOS, CURRENTS_TRANSIENT_FIELD_INFOS, FERRO_MODELS,
                               FERRO_PARAMETERS,
                               EXTERIOR_CURRENT_SCALAR, INITIAL_STATES, TRANSIENT_NODAL_FIELDS,
                               TRANSIENT_LEAK_KEYS, TRANSIENT_PROBE_COMPONENTS, TRANSIENT_SOURCE_KEYS,
                               TRANSIENT_TERMINAL_DRIVES, TRAP_FIELD_INFOS, TRAP_SCALARS,
                               TRANSIENT_TERMINAL_KEYS, TRANSIENT_TOTALS, transient_field_names)
from .solver_ac_fem import (ORDERS, POST_CHUNK, DispersionHost, ElementRuleCache, MirrorHost, OpenBoundaryHost,
                            add_periodic_pairs, boundary_dofs, claim_boundary, finalize_checks, held_reduction,
                            host_material, locate_window_point, prepare_window, propagated_held, rule_cache_bytes,
                            tie_constraints, validated_check, window_materials)

TIME_SCHEMES = BDF_SCHEMES       # ('backward_euler', 'bdf2')
RENDERER_NAME = 'currents_transient'
DEFAULT_TIME_TOLERANCE = 1e-3    # = physics.circuit_feature.DEFAULT_TIME_TOLERANCE (adaptive steps)
FACTOR_CACHE_SIZE = 4            # kept operator factors (time_step BE + BDF2 + the landing / ladder / stationary ones)
SCALE_MATCH = 1e-9               # relative: operator scales c0 / dt this close share one factor (t + dt rounding)
SERIES_VALUE_BYTES = 32          # one Python float in a series list (object + list slot), for the memory estimate
TRAP_JUMP = 0.5                  # change of phi (relative) in a step's first trap iteration: restart with rho kept
TRAP_ERROR_FRACTION = 1e-3      # x the largest trapped charge density: its absolute tolerance, x time_tolerance
FERRO_ERROR_FRACTION = 1e-6      # x ferro_ps: absolute tolerance of P in the adaptive local-error norm
# ferroelectric Newton (_ferro_solve): the magnetic transient's line-search rules
DEFAULT_NONLINEAR_TOLERANCE = 1e-6   # relative change of phi of a full Newton step that ends a step
DEFAULT_NONLINEAR_MAX_ITERATIONS = 50
RESIDUAL_DECREASE = 1e-4        # sufficient decrease of the residual-norm line search
MIN_STEP = DampingSettings.min_relaxation   # smallest line-search step before the step fails
FIELD_ROUNDING = 1e-12          # round-off level of the residual norm relative to its terms (line-search slack)
NEWTON_ITERATIONS_GUESS = 4     # Newton iterations per step of the estimates (each one factorisation and solve)
LIT_HOSTS = 2    # kept assemblies with a photoconductivity (light levels), each with its own operators
LAG_LIMIT = 0.1   # change of a state-dependent sigma (/ (sigma + eps / dt)) or eps over a study step that is reported
_NAN = math.nan

# A solved, not yet accepted step (_attempt -> _accept / _discard): end time, dt, operator scale c0 / dt, the scheme
# history (w_n phi_n + w_previous phi_n-1), the solved phi (n_dofs), the sources' load at the end time (None
# without sources), the terminals' committed circuit currents (restored by _discard), the poles' state at the end
# time (dispersion_transient.PoleState, None without dispersion) and the ferroelectric trial state with its rate s P -
# H_P / dt (rows x d) ((FerroState, rate), None without hysteresis) and the thermoelectric terms of the step
# (_Seebeck, None without a seebeck array) and the history's charge defects as currents (_charge_drift, None while the
# permittivity is constant) and the pyroelectric (PolarisationPoint at the end time, its rate: polarisation_rate; each
# None while 0) and the solved field laws (field_law_transient.LawStep, None without) and the impressed currents at the
# end time (photovoltaic.ImpressedPoint, None while 0) and the charge traps (charge_traps.TrapStep, None without)
_Step = namedtuple('_Step', 'time dt scale history values load currents poles ferro seebeck drift pyro law impressed '
                            'traps')
# The thermoelectric terms of one transfer (_seebeck_drive): S (n_elements,) host float64 (0 off the window), the
# Seebeck current density sigma S grad T (n_elements, d) or per corner (n_elements, d + 1, d) and its full-numbering
# load -int sigma S grad T . grad v
# (both None without a temperature gradient or where S grad T is 0 everywhere)
_Seebeck = namedtuple('_Seebeck', 'seebeck flux load')




def as_source(waveform, label, model_check=STRICT) -> SourceSpec | None:
    """None, a core.circuit_sources.SourceSpec, or SPICE source text ('PULSE(0 1 0 1u 1u 1m 2m)', 'SIN(0 1 50)', a
    bare number = DC) parsed by parse_source (model_check: its undersampled PWM)."""
    if waveform is None or isinstance(waveform, SourceSpec):
        return waveform
    if isinstance(waveform, str):
        return parse_source(waveform.split(), label, model_check)
    raise TypeError(f'{label}: a waveform is a SourceSpec or SPICE source text, got {type(waveform).__name__}')


@dataclass(eq=False)
class TransientTerminal:
    """A terminal on boundary dofs (sorted int64, full numbering), drive one of TRANSIENT_TERMINAL_DRIVES: 'voltage'
    (held at level(t) [V]), 'current' (level(t) [A] injected into the domain, a floating equipotential), 'floating' (an
    equipotential with net current 0) or 'circuit' (an external circuit sets circuit_current). level(t) = value x
    waveform.at(t) (value alone without a waveform). The last accepted sub-step's potential [V] and currents into the
    domain [A] (whole device) are kept: current = conduction + displacement (minus a source's share). Whole
    device includes mirror_factor (2 per model mirror plane it reaches: its image in parallel, MirrorHost); a current
    drive's level and a circuit's current are of that unfolded terminal too."""
    name: str
    dofs: np.ndarray
    drive: str
    value: float
    waveform: SourceSpec | None = None
    circuit_current: complex = 0j
    voltage: float = _NAN
    current: float = _NAN
    conduction_current: float = _NAN
    displacement_current: float = _NAN
    mirror_factor: float = 1.0

    def level(self, time) -> float:
        if self.waveform is None:
            return self.value
        return self.value * self.waveform.at(time)

    def breakpoints(self, t0, t1) -> np.ndarray:
        if self.waveform is None or self.drive not in ('voltage', 'current'):
            return np.zeros(0)
        return self.waveform.breakpoints(t0, t1)


@dataclass(eq=False)
class SurfaceLeak:
    """Runtime of a surface_compensation feature: the surface dofs (`active`: those of no electrode), the time constant
    [s], the current it brings into the domain [A] (`drawn`: of the drawn window) and its time integral [C]."""
    name: str
    dofs: np.ndarray
    time_constant: float
    active: np.ndarray = None
    drawn: float = 0.0
    current: float = _NAN
    charge: float = 0.0


@dataclass(eq=False)
class TransientGround:
    """V = 0 on boundary dofs; the last accepted sub-step's currents into the domain there [A] (x mirror_factor, as
    TransientTerminal)."""
    name: str
    dofs: np.ndarray
    current: float = _NAN
    conduction_current: float = _NAN
    displacement_current: float = _NAN
    mirror_factor: float = 1.0


@dataclass(eq=False)
class TransientSource:
    """A prescribed current: density level(t) = value x waveform.at(t) [A/m^2] on the facets or [A/m^3] in the elements
    of `region` (boundary_currents.SourceRegion), total (conduction + displacement), > 0 into the domain. A current
    density keeps the last accepted sub-step's area mean of phi [V], injected current [A] (whole device) and power [W]
    = int phi J_n dS (> 0: fed into the domain)."""
    region: SourceRegion
    value: float
    waveform: SourceSpec | None
    voltage: float = _NAN
    current: float = _NAN
    power: float = _NAN

    @property
    def name(self) -> str:
        return self.region.name

    @property
    def total(self) -> float:
        """The whole-device current per unit density [m^2] / [m^3] (the images over the model mirror planes)."""
        return self.region.total

    def level(self, time) -> float:
        if self.waveform is None:
            return self.value
        return self.value * self.waveform.at(time)


@dataclass(frozen=True, eq=False)
class _TransientHost:
    """Host arrays of one assembly: the full conduction (G, sigma) and capacitance (C, eps0 eps_inf) stiffness over the
    window elements (reactions, rhs), the tie classes and the MasterSlaveReduction of the free dofs, the reduced
    P^T G_ff P and P^T C_ff P, the sorted free / fixed dofs, the held mask, seed (terminal_partition), the tied
    terminals with their reduced columns, the per-element sigma of G (0 on Drude elements), eps0 eps_inf and the static
    sigma_dc (n_elements, d), the assembly revision, the pole terms (dispersion_transient.TransientPoles, None
    without dispersion), the ferroelectric term, the full conductivity tensor of G (n_elements, d, d) with a
    piezoresistive change (None: G is the diagonal sigma), the Drude elements ((n_elements,) bool, None without) and
    the dof map it was assembled on (its mesh: the geometry).
    Field-law elements: G and C hold 0 for the law's coefficient, sigma / permittivity the last solved values."""
    conduction: object
    capacitance: object
    constraints: object
    reduction: object
    conduction_reduced: object
    capacitance_reduced: object
    free: np.ndarray
    fixed: np.ndarray
    held: np.ndarray
    seed: object
    tied: tuple
    columns: np.ndarray
    sigma: np.ndarray
    permittivity: np.ndarray
    dc_sigma: np.ndarray
    revision: int
    poles: object = None
    ferro: object = None   # ferroelectric.FerroelectricTerm, None without hysteresis
    tensor: object = None  # strained conductivity (n_elements, d, d) host float64, None: the diagonal sigma
    drude: object = None   # Drude conductors (n_elements,) bool, None without
    dofs: object = None
    leak: object = None    # the surface compensation's rows, part of `conduction` (full CSR), None without

    def conduction_current(self, elements, field) -> np.ndarray:
        """sigma E of G's conductivity on `elements` for fields `field` (m, d) per element or (m, d + 1, d) per
        corner."""
        if self.tensor is None:
            sigma = self.sigma[elements]
            return (sigma if field.ndim == 2 else sigma[:, None]) * field
        return np.einsum('mcd,m...d->m...c', self.tensor[elements], field)

    def conduction_density(self, elements, gradient, weights) -> np.ndarray:
        """int grad phi . sigma grad phi (m,) at the rule points (gradient (m, q, d), weights (m, q)) of `elements`."""
        if self.tensor is None:
            return np.einsum('mqc,mc,mq->m', gradient * gradient, self.sigma[elements], weights)
        return np.einsum('mqc,mcd,mqd,mq->m', gradient, self.tensor[elements], gradient, weights)

    @property
    def n_unknowns(self) -> int:
        return self.reduction.n_reduced


@dataclass(eq=False)
class _Operator:
    """One kept operator G + scale C (reduced) of a host revision and its factor."""
    scale: float
    matrix: object
    factor: object
    revision: int


class PotentialTransientFEMPhysics(SubStepLoop, MirrorHost, CurrentSourceHost, OpenBoundaryHost, ContactLayerHost,
                                   ShellHost, DispersionHost, MovingMeshHost, SpaceChargeHost, PhysicsSolver):
    """Time-domain electric currents (conduction + displacement) on a fem.domain.TriangleDomain (planar per
    `thickness` of depth, or axisymmetric) or fem.domain3d.TetrahedronDomain (straight tetrahedra): module header.
    Model mirror planes: solver_ac_fem.MirrorHost."""

    name = 'currents_transient'
    type_label = 'electric_currents_transient'
    material_schema = dict(CURRENTS_AC_SCHEMA)
    long_step = SUB_STEPS   # step() always runs the sub-step loop, with and without a circuit

    def __init__(self, domain, time_step: float, discretization: str = 'quadratic', axisymmetric: bool = False,
                 thickness: float = 1.0, time_scheme: str = 'backward_euler', adaptive_time_step: bool = False,
                 time_tolerance: float = DEFAULT_TIME_TOLERANCE, initial: str = 'rest', host_solver=None,
                 factor_cache: int = FACTOR_CACHE_SIZE, nonlinear_tolerance: float = DEFAULT_NONLINEAR_TOLERANCE,
                 nonlinear_max_iterations: int = DEFAULT_NONLINEAR_MAX_ITERATIONS,
                 ferroelectric_model: str = FERRO_MODELS[0], dispersion_fit=None,
                 trap_carrier: str = TRAP_CARRIERS[0]):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if discretization not in ORDERS:
            raise ValueError(f"discretization must be one of {', '.join(ORDERS)}, got {discretization!r}")
        if not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'{self.type_label}: thickness must be finite and > 0 m, got {thickness}')
        if time_scheme not in TIME_SCHEMES:
            raise ValueError(f'{self.type_label}: time_scheme must be one of {TIME_SCHEMES}, got {time_scheme!r}')
        if not 0.0 < time_tolerance <= MAX_TIME_TOLERANCE:
            raise ValueError(f'{self.type_label}: time_tolerance must be in (0, {MAX_TIME_TOLERANCE:g}], got '
                             f'{time_tolerance}')
        if initial not in INITIAL_STATES:
            raise ValueError(f'{self.type_label}: initial must be one of {INITIAL_STATES}, got {initial!r}')
        if int(factor_cache) < 1:
            raise ValueError(f'{self.type_label}: factor_cache must be >= 1, got {factor_cache}')
        if not 0.0 < nonlinear_tolerance <= 1e-2:
            raise ValueError(f'{self.type_label}: nonlinear_tolerance must be in (0, 0.01], got {nonlinear_tolerance}')
        if int(nonlinear_max_iterations) < 1:
            raise ValueError(f'{self.type_label}: nonlinear_max_iterations must be >= 1, got '
                             f'{nonlinear_max_iterations}')
        if ferroelectric_model not in FERRO_MODELS:
            raise ValueError(f"{self.type_label}: ferroelectric_model must be one of {', '.join(FERRO_MODELS)}, got "
                             f'{ferroelectric_model!r}')
        self.time_step = float(time_step)
        self.order = ORDERS[discretization]
        self.axisymmetric = bool(axisymmetric)
        self.thickness = float(thickness)
        self.time_scheme = time_scheme
        self.adaptive_time_step = bool(adaptive_time_step)
        self.time_tolerance = float(time_tolerance)
        self.initial = initial
        self.factor_cache = int(factor_cache)
        self.tolerance = float(nonlinear_tolerance)   # ferroelectric Newton (_ferro_solve)
        self.max_iterations = int(nonlinear_max_iterations)
        if trap_carrier not in TRAP_CARRIERS:
            raise ValueError(f'{self.type_label}: trap_carrier must be one of {TRAP_CARRIERS}, got {trap_carrier!r}')
        self.trap_carrier = trap_carrier
        self.ferroelectric_model = ferroelectric_model   # FerroelectricTerm's model kind (FERRO_MODELS)
        # dispersion_fit.DispersionFit: constant losses and fractional relaxations fitted over its band (None: refused)
        self.dispersion_fit = dispersion_fit
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._pin_time_step()
        self.circuit = None          # external circuit coupling (core.circuit FieldCircuit), None without one
        self.finalize_warnings = []
        self.finalize_notes = []     # the dispersion fits (finalize)
        self._loss_enabled = False   # heat port (enable_loss_window): the loss window is accumulated
        self._peltier_enabled = False   # Peltier port (enable_seebeck_flux_window): the S J window is accumulated
        self.step_recorders = []     # objects with record(solver) / clear(): model.definition_force.ForceSeries
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the conductivity / permittivity arrays, build the dof maps (clears grounds, terminals, sources and
        probes; the state is at rest); assembly is deferred."""
        prepare_window(self, domain)
        mesh = domain.mesh
        self._field_names = transient_field_names(self.dimensions)
        self._init_contact_layers()  # films split self.dofs at create (contact_layers.ContactLayerHost)
        self._init_shells()          # current shells (shells.ShellHost): tangential terms, no renumbering
        self._init_moving_mesh()     # moving mesh (moving_geometry.MovingMeshHost): self.dofs on the deformed view
        self._init_sources()         # prescribed currents (boundary_currents.CurrentSourceHost): TransientSource
        self.probes = []             # (FieldProbe, element, reference)
        self._periodic_pairs = []    # (destination, source, sign) full-numbering ties (add_periodic_pairs)
        self._constraints = None     # PeriodicConstraints of the electrode ties + periodic pairs, None: rebuild
        self._init_open_boundaries()   # periodic conditions, the infinite-element layer (OpenBoundaryHost)
        self._init_dispersion()      # pole tables of the material regions (DispersionHost)
        self._split_conduction = ReducedSplit()   # free x free slot maps kept across re-assemblies
        self._split_capacitance = ReducedSplit()
        self._split_poles = ReducedSplit()   # the poles' operator part (one per new operator scale)
        self._split_ferro = ReducedSplit()   # the ferroelectric tangent (one per Newton iteration)
        self._split_light = ReducedSplit()   # the photoconductivity's stiffness (one per light and host build)
        # the Newton tangent's (SPD): re-solved by CG on the kept factor of an earlier tangent when that converges
        self._tangent_factor = RecycledFactor(self.host_solver, real=True, positive_definite=True,
                                              reuse_tolerance=newton_reuse_tolerance(self.tolerance))
        self._field_laws = None      # field_law_transient.TransientFieldLaws of add_field_law, None without
        self._law_factor = RecycledFactor(self.host_solver, real=True)   # their operator, new at every iteration
        self._tangent_revision = 0   # Newton operators factorised so far (the tangent factor's revision)
        self._newton_iterations = 0
        self._line_search_steps = 0
        self._host = None            # the host of the step being solved or last accepted: the dark or a lit one
        self._dark_host = None       # the assembled host without light (_build_host)
        self._lit_hosts = OrderedDict()   # photo_levels -> lit _TransientHost (LRU, at most LIT_HOSTS)
        self._light_operators = {}   # light index -> (G of s I at level 1, its reduced free block)
        self._host_dirty = True
        self._fit_notes = ()         # one text per dispersion fit of the last host build
        self._start_time = None      # t0 of the initial state (the fits' band is judged against the time since)
        self._fit_band_warned = False
        self._revision = 0
        self._operators = OrderedDict()   # scale -> _Operator (LRU, at most factor_cache)
        self._active = None          # the _Operator of the step being solved (circuit_solve)
        self._n_solves = 0
        self._n_operator_builds = 0
        self._controller = None      # StepController of the sub-steps (None: a new one at the next step)
        n_elements = mesh.n_elements
        self._element_values = {name: np.zeros(n_elements) for name in self._field_names}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in self._field_names}
        # heat port: loss energy density [J/m^3] per element since the last take_loss_power (None: not enabled) and
        # the conducting modelled elements it (and the Peltier window) sums over (None: from the next host)
        self._loss_energy = np.zeros(n_elements) if self._loss_enabled else None
        self._loss_elements = None
        self._loss_rows = None       # their positions in self.elements (rows of the rule cache)
        self._rule_cache = None      # ElementRuleCache of the window elements (_rules: rebuilt for another dof map)
        # thermoelectric ports: the transferred grad T (host float64, (n_elements, d) or per corner (n_elements, d + 1,
        # d), None before a heat_currents_seebeck transfer), the _Seebeck terms derived from it (_seebeck_drive;
        # recomputed when stale) and those of the last accepted sub-step (published J_cond / q_joule); the Peltier
        # window: time integral of S J_cond [W s/(m^2 K)] (_peltier_shape) since the last take_seebeck_heat_flux (None:
        # not enabled)
        self._temperature_gradient = None
        self._seebeck = None
        self._seebeck_stale = True
        self._seebeck_state = None
        self._peltier_flux = np.zeros(self._peltier_shape()) if self._peltier_enabled else None
        # piezoresistivity: Delta rho / rho0 of the resistivity_change slot (float32 (6, n_elements) on the run
        # backend), None before a solid_currents_piezoresistive transfer; folded into G at each host build
        self._resistivity_change = None
        # pyroelectricity: P(t) of the temperature_rise slot and the temperature_change features (pyroelectric.py)
        self._pyroelectric = PyroelectricDrive(
            lambda: pyroelectric_vector(self.domain.materials, self.dimensions, self._label(), self.window),
            self._gradient_load,
            lambda vector, rise: checked_polarisation(vector, rise, self._label(), self._layer_elements()))
        # impressed currents and light (photovoltaic.py): the features and the light_intensity slot
        # charge traps (charge_traps.py): the light's currents and conductivity of their elements are theirs
        self._traps = ChargeTraps(self, self.trap_carrier)
        self._split_traps = ReducedSplit()
        # no kept-factor re-solves: their error is relative to phi, and the trapped charge is its second difference
        self._trap_factor = RecycledFactor(self.host_solver, real=True, symmetric=False)
        self._trap_iterations = 0
        self._overfull_warned = False
        self._leaks = []             # surface_compensation features (add_surface_leak)
        self._impressed = ImpressedCurrents(n_elements, self.dimensions, self._label, self._light_material,
                                            self._layer_elements, self.window, load=self._gradient_load)
        self._rest()

    def _rest(self) -> None:
        """Before the first step (prepare, reset_records): no state yet (_start sets the initial state at the first
        step's t), series and energies cleared, terminal values unknown."""
        self._started = False
        self.time = 0.0
        self.n_steps = 0
        self.values = np.zeros(self.dofs.n_dofs)
        self._rate = np.zeros(self.dofs.n_dofs)   # dphi/dt of the last accepted step (J_disp), 0 at the start
        self._pole_state = None      # PoleState of the last accepted step (None: no dispersion or not started)
        self._ferro_state = None     # FerroState of the last accepted step (None: no hysteresis or not started)
        self._trap_state = None      # TrapStep of the last accepted step (None: no traps, or its start)
        for leak in self._leaks:
            leak.current, leak.charge = _NAN, 0.0
        self._ferro_rate = None      # dP/dt of the last accepted step (rows x d; J_disp), None without hysteresis
        # committed (time, phi, PoleState or None, FerroState or None, charge defect or None: _carry_charge,
        # pyroelectric PolarisationPoint or None, field_law_transient.LawPoint or None) newest first: phi_n, phi_n-1,
        # ... back to a restart point
        self._past = []
        if self._field_laws is not None:
            self._field_laws.reset()
        self._lag_mask = None        # elements a state-dependent update wrote since the last host build (_judge_lag)
        self._lag_names = {}         # update name -> its elements, of those
        self._lagged_steps = 0       # study steps whose material values lagged by more than LAG_LIMIT
        self._largest_lag = 0.0
        # largest relative change of permittivity or element shape since the last sub-steps (_carry_charge)
        self._charge_jump = 0.0
        self._displacement_drift = None   # the last accepted step's element part of _charge_drift (J_disp)
        self._pyroelectric.reset()
        self._pyroelectric_rate = None    # the last accepted step's pyroelectric dP/dt (n_elements, d) (J_disp)
        self._impressed.restore(None)     # no transferred light (a rerun transfers it again)
        self._impressed_state = None      # ImpressedPoint of the last accepted step (J_cond)
        self._light_changed = False       # a new transferred intensity since the last sub-steps
        self._since_restart = 0      # accepted steps since the restart point (_past[-1] when it is still kept)
        self._fields_dirty = False
        self._totals = {}
        self._initial_energy = 0.0
        self._source_currents = []   # the sources' currents into the drawn window [A], in add order
        self._infinity_current = 0.0   # into the domain through the infinite-element layer's outer surface [A]
        self._peak_gross_current = 0.0   # max over the accepted steps of sum |I| of _balance_currents or of dP/dt
        self._series = {}
        self._loss_time = 0.0
        if self._loss_energy is not None:
            self._loss_energy[...] = 0.0
        self._peltier_time = 0.0
        if self._peltier_flux is not None:
            self._peltier_flux[...] = 0.0
        self._seebeck_state = None
        for element_values in self._element_values.values():
            element_values[...] = 0.0
        for state in self._state.values():
            state[...] = 0.0
        for terminal in self.terminals:
            terminal.voltage = terminal.current = terminal.conduction_current = _NAN
            terminal.displacement_current = _NAN
            terminal.circuit_current = 0j
        for ground in self.grounds:
            ground.current = ground.conduction_current = ground.displacement_current = _NAN
        for source in self.sources:
            source.voltage = source.current = source.power = _NAN
        self._controller = None

    def finalize(self) -> None:
        """Build the host system early (bad materials, oversized systems fail before the first step). Errors: no
        ground, voltage terminal, infinite-element layer or antiperiodic condition (no reference potential), a circuit
        terminal no external circuit names (finalize_checks), initial 'stationary' beside an external circuit whose
        netlist sets IC=. A loose time_tolerance of adaptive steps warns (check_step_control). finalize_notes: the
        dispersion fits (band, relaxations, error)."""
        finalize_checks(self)
        check_step_control(self, needs_circuit=False)
        self._check_initial()
        self._build_host()
        self.finalize_notes = list(self._fit_notes)

    def materials_changed(self, names) -> None:
        # sigma_dc / eps_dc, the dispersion arrays and the ferroelectric ones (a change during the run raises at the
        # rebuild: _ferro_term); S(T): new thermoelectric terms (the Seebeck load from the next sub-step)
        if set(names) & (AC_OPERATOR_ARRAYS | set(FERRO_PARAMETERS)):
            self._host_dirty = True
        if SEEBECK_ARRAY in names:
            self._seebeck_stale = True
        if set(PYROELECTRIC_ARRAYS) & set(names):   # P follows from the next step on, over that step
            self._pyroelectric.materials_changed()
        if set(TRAP_ARRAYS) & set(names):
            self._traps.changed()
        if set(LIGHT_ARRAYS) & set(names):
            self._traps.changed()
            self._impressed.changed()
            self._drop_light()
            self._light_changed = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to the initial state at the next step (phi, history, energies,
        series, circuit: its IC= state, which _start replaces by the coupled operating point again for initial
        'stationary') and clear the probe series."""
        for probe, _element, _reference in self.probes:
            probe.clear()
        for recorder in self.step_recorders:
            recorder.clear()
        self._rest()
        if self.circuit is not None:
            self.circuit.reset()

    def solve_start(self, t) -> None:
        if not self._started:
            self._start(float(t))

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Sub-steps over [t, t + dt] (_sub_steps; fields, probes and terminal values belong to t + dt); dt None / inf:
        only a probe sample at t (end-of-run flush; the initial state when no step ran)."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt):
            if not self._started:
                self._start(t)
            self._record_probes(t)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a step needs dt > 0, got {dt}')
        self._sub_steps(t, t + float(dt))
        self._check_fit_band()
        self._record_probes(t + dt)
        for recorder in self.step_recorders:   # once per step() call (their reads publish the fields)
            recorder.record(self)

    def _check_fit_band(self) -> None:
        """A run longer than 1 / omega_low of its dispersion fits warns once (a continued run or a reused sweep build
        may outlast the band the fit was made for)."""
        if self._fit_notes and self._start_time is not None and not self._fit_band_warned:
            elapsed = self.time - self._start_time
            if elapsed * self.dispersion_fit.low > 1.0 + 1e-9:
                self._fit_band_warned = True
                model_check_of(self.domain).warn(
                    f'{self._label()}: the run lasts longer than 1 / (2 pi fit_frequency_low) = '
                    f'{1.0 / self.dispersion_fit.low:.3g} s of the dispersion fit',
                    'the slow part of the fitted dielectric response is missing from then on: set fit_frequency_low '
                    'below 1 / (2 pi x the whole run)', key='dispersion fit band')

    variable_time_step = True

    def set_time_step(self, time_step) -> None:
        change_time_step(self, time_step)
        self._pin_time_step()

    def _pin_time_step(self) -> None:
        """The operators of time_step (evicted last): backward Euler and BDF2 at step ratio 1."""
        self._pinned = tuple(bdf_coefficients(self.time_step, previous, self.time_scheme)[0] / self.time_step
                             for previous in (None, self.time_step))

    def dt_limit(self) -> float:
        return self.time_step

    def add_step_recorder(self, recorder):
        """Call recorder.record(self) at the end of every step() that stepped (one call per step, not per sub-step;
        its field reads publish) and recorder.clear() on reset_records (model.definition_force.ForceSeries). A recorder
        whose records belong to the solution state adds recorder_state() and restore_recorder(state or None)
        (breakdown_time.TransientBreakdown)."""
        self.step_recorders.append(recorder)
        return recorder

    def displacement_fields(self) -> tuple:
        """((D_x, D_y[, D_z]), (E_x, ...)) host float64 element means (n_elements,) of the latest published state: E
        and D = eps0 eps_inf E + P, P the ferroelectric, the pyroelectric (p dT) and the Debye / Lorentz pole
        polarisations (dispersion_transient.TransientPoles.polarisation_terms): the displacement whose divergence the
        charge balance holds (eps_inf = eps_dc without dispersion; Drude carriers conduct, no P); 0 off the window and
        in an infinite-element layer. Per unit depth (planar 2D: the caller scales). ValueError before the first
        state."""
        host = self._host
        if host is None or not self._started:
            raise ValueError(f'{self._label()}: no published state yet (displacement_fields)')
        self._publish()
        values = self._element_values
        axes = 'xyz'[:self.dimensions]
        E = np.stack([values[f'E_{axis}'] for axis in axes], axis=1)
        D = host.permittivity * E
        if host.ferro is not None:
            D += np.stack([values[f'P_{axis}'] for axis in axes], axis=1)
        if host.poles is not None and self._pole_state is not None:
            for chunk, polarisation in host.poles.polarisation_terms(self._pole_state, self._post_degree):
                D[chunk] += polarisation
        pyroelectric = self._past[0][5]
        if pyroelectric is not None:
            D += pyroelectric.polarisation
        return tuple(D[:, index] for index in range(len(axes))), tuple(E[:, index] for index in range(len(axes)))

    # --- free charge (space_charge.py) ------------------------------------------
    def _space_charge_state(self) -> Displacement:
        """D of the latest state, 0 before the first step."""
        if self._host is None or not self._started:
            zero = np.zeros((self.window.size, self.dimensions))
            return Displacement(zero, self.values, zero)
        return Displacement(np.stack(self.displacement_fields()[0], axis=1), self.values, self._host.permittivity)

    def _space_charge_dofs(self):
        return self.dofs

    def _space_charge_face(self, face) -> np.ndarray:
        return self._window_side(face)

    def _space_charge_key(self) -> tuple:
        return (self.dofs,)

    def _space_charge_scale(self) -> float:
        return self.scale * self.window_mirror_factor

    def _space_charge_per_depth(self) -> bool:
        return False   # planar 2D: x thickness

    def _space_charge_parts(self, parts, names) -> SpaceChargeParts:
        """Grounds, terminals, films, shells and boundary currents are surfaces."""
        elements, off = self.window.copy(), self._layer_elements()
        surfaces = [(ELECTRODE_KIND, name, facets) for name, facets in self._electrode_facets]
        if off is not None:
            surfaces.append((OPEN_KIND, 'infinite elements',
                             np.flatnonzero(one_sided(facet_pairs(self.domain.mesh), off))))
            elements &= ~off
        surfaces += [(INTERFACE_KIND, f"contact layer '{layer.name}'", layer.facets) for layer in self.contact_layers]
        surfaces += [(INTERFACE_KIND, f"shell '{shell.name}'", shell.facets) for shell in self.current_shells]
        cuts = tuple(source.region.facets for source in self.sources if source.region.facets is not None)
        joined, ties = self._joined_faces()
        return SpaceChargeParts(self.dofs, elements, parts, names, tuple(surfaces), cuts, self._outer_names(), joined,
                                ties, self.axisymmetric)

    def state(self) -> dict:
        """The per-element fields (published on this read) plus the conductivity / permittivity arrays of the run's
        axes."""
        self._publish()
        state = dict(self._state)
        for array_name in self._material_names:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        """SEEBECK_SLOT: grad T [K/m] on this mesh (heat_currents_seebeck), element means (d, n_elements) or its values
        at the element corners (d + 1, d, n_elements), kept as a host float64 copy, the Seebeck load from the next
        sub-step on; RESISTIVITY_CHANGE_SLOT: Delta rho / rho0 per
        element, (6, n_elements) Voigt xx, yy, zz, yz, xz, xy (solid_currents_piezoresistive), copied into a float32
        buffer, the operators rebuilt and refactorised at the next sub-step; TEMPERATURE_RISE_SLOT: dT = T - T_ref [K]
        per element (heat_electric_pyroelectric), the first one the initial state, a later one the target the
        pyroelectric polarisation runs to from the next step on (PyroelectricDrive); LIGHT_INTENSITY_SLOT: the light's
        intensity [W/m^2] per element (em_modes_currents_light; x the waveform of set_light_waveform), from the next
        sub-step on (ImpressedCurrents)."""
        if name == SEEBECK_SLOT:
            shape = (self.dimensions, self.domain.mesh.n_elements)
            if tuple(array.shape) not in (shape, (shape[0] + 1, *shape)):
                raise ValueError(f"{self._label()}: source '{SEEBECK_SLOT}' of shape {tuple(array.shape)}, expected "
                                 f'{shape} (grad T per axis and element, same mesh) or {(shape[0] + 1, *shape)} (per '
                                 'element corner)')
            gradient = np.moveaxis(np.asarray(to_host(array), dtype=np.float64), -1, 0)
            if self._temperature_gradient is None or self._temperature_gradient.shape != gradient.shape:
                self._temperature_gradient = np.empty(gradient.shape)
            self._temperature_gradient[...] = gradient
            self._seebeck_stale = True
            return
        if name == RESISTIVITY_CHANGE_SLOT:
            xp = self.xp
            shape = (6, self.domain.mesh.n_elements)
            if tuple(array.shape) != shape:
                raise ValueError(f"{self._label()}: source '{RESISTIVITY_CHANGE_SLOT}' of shape {tuple(array.shape)}, "
                                 f'expected {shape} (Voigt Delta per element, same mesh)')
            if self._resistivity_change is None:
                self._resistivity_change = xp.zeros(shape, dtype=DTYPE)
            xp.copyto(self._resistivity_change, xp.asarray(array, dtype=DTYPE), casting='same_kind')
            self._host_dirty = True
            return
        if name == TEMPERATURE_RISE_SLOT:
            self._pyroelectric.inject(checked_rise(array, self.domain.mesh.n_elements, self._label()))
            return
        if name == LIGHT_INTENSITY_SLOT:
            if self._impressed.inject(array):
                self._drop_light()
                self._light_changed = True
            return
        raise ValueError(f"{self._label()} accepts the sources '{SEEBECK_SLOT}', '{RESISTIVITY_CHANGE_SLOT}', "
                         f"'{TEMPERATURE_RISE_SLOT}', '{LIGHT_INTENSITY_SLOT}'; got '{name}'")

    def renderer(self):
        def label():
            return f't = {self.time:.4g} s, step {self.n_steps}'
        if self.dimensions == 3:
            return LagrangeSampleRenderer(self, RENDERER_NAME,
                                          {**CURRENTS_TRANSIENT_3D_FIELD_INFOS, **self._output_infos()}, label)
        return FEMFieldRenderer(self, RENDERER_NAME,
                                {**CURRENTS_TRANSIENT_FIELD_INFOS, **self._output_infos()}, label)

    def _output_infos(self) -> dict:
        """The fields computed when read."""
        return {**SPACE_CHARGE_FIELD_INFOS, **(TRAP_FIELD_INFOS if self._traps.on else {})}

    # --- properties and records ------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self._n_solves

    @property
    def host_factor_bytes(self):
        """Host factor bytes of the kept factors (Simulation.memory_report), None before one."""
        factors = [entry.factor for entry in self._operators.values()] + [self._tangent_factor, self._law_factor,
                                                                               self._trap_factor]
        sizes = [factor.factor_bytes for factor in factors
                 if factor.factorization is not None and factor.factor_bytes is not None]
        return sum(sizes) if sizes else None

    def scalars(self) -> dict:
        """TRANSIENT_TOTALS (joule_loss, dielectric_loss [W], electric_energy, kinetic_energy [J] at the latest
        accepted time; dissipated_energy, input_energy, numerical_dissipation, hysteresis_energy [J] since the start),
        per terminal
        <terminal>_<TRANSIENT_TERMINAL_KEYS>,
        per ground <ground>_current, with infinite elements exterior_current [A] (the current to infinity, > 0 out);
        whole device (2D planar x thickness, axisymmetric whole ring, the images over the model mirror planes:
        MirrorHost); {} before the initial state."""
        if not self._started:
            return {}
        values = dict(self._totals)
        for terminal in self.terminals:
            values.update({f'{terminal.name}_{key}': getattr(terminal, key) for key in TRANSIENT_TERMINAL_KEYS})
        for ground in self.grounds:
            values[f'{ground.name}_current'] = ground.current
        for source in self._boundary_sources():
            values.update({f'{source.name}_{key}': getattr(source, key) for key in TRANSIENT_SOURCE_KEYS})
        for layer in self.contact_layers:
            values.update({f'{layer.name}_{key}': value for key, value in
                           zip(TRANSIENT_FILM_SCALAR_KEYS, self.contact_layer_values(layer, self.values, self._rate))})
        values.update(self._shell_scalars(self.values))   # <shell>_loss [W], _energy [J]
        for leak in self._leaks:
            values.update({f'{leak.name}_{key}': getattr(leak, key) for key in TRANSIENT_LEAK_KEYS})
        if self._traps:
            values.update(self._trap_scalars())
        if self._infinite is not None:   # the current to infinity, > 0 out (_infinity_current: drawn, flows in)
            values[EXTERIOR_CURRENT_SCALAR] = -self.window_mirror_factor * self._infinity_current
        return values

    def contact_layer_values(self, layer, values, rate) -> tuple:
        """(current [A] through the film from its inner to its outer side, int G dphi + C d(dphi)/dt dS; loss [W], int
        G dphi^2 dS; stored energy [J], int C dphi^2 / 2 dS) of a film at the potential `values` and its rate `rate`
        (dphi = phi_in - phi_out); whole device (2D planar x thickness, axisymmetric the whole ring, x the mirror factor
        of its nodes: the unfolded film). Part of the totals (the film terms are in G and C)."""
        first, second, (conductance, capacitance) = self._film_terms(layer)
        jump = film_jump(values, first, second)
        current = film_flux(jump, conductance) + film_flux(film_jump(rate, first, second), capacitance)
        scale = self.scale * self._facet_mirror_factor(layer.facets)
        return (scale * float(current), scale * film_quadratic(jump, conductance),
                0.5 * scale * film_quadratic(jump, capacitance))

    def terminal_series(self) -> dict:
        """Series of every accepted sub-step (and the initial state): 'times' [s], per terminal
        <terminal>_<TRANSIENT_TERMINAL_KEYS>, per ground <ground>_current, per boundary current density
        <source>_<TRANSIENT_SOURCE_KEYS>, per contact layer <layer>_<TRANSIENT_FILM_SCALAR_KEYS>, per current shell
        <shell>_<shells.SHELL_SCALAR_KEYS>, 'joule_loss' [W], 'electric_energy' [J] (lists of floats, whole device)."""
        return {name: list(values) for name, values in self._series.items()}

    def enable_loss_window(self) -> None:
        """Heat port (currents_transient_heat_joule, at its create): from now on every accepted sub-step adds dt x its
        element loss density (Joule, dielectric, Drude) to the window that take_loss_power reads (one post-processing
        pass of grad phi per sub-step over the conducting modelled elements, one per pole term over its elements)."""
        if not self._loss_enabled:
            self._loss_enabled = True
            self._loss_energy = np.zeros(self.domain.mesh.n_elements)
            self._loss_time = 0.0

    def take_loss_power(self, out) -> bool:
        """Heat port: write the mean loss density [W/m^3] per element since the last call (J_cond . E = grad phi . sigma
        grad phi, with a Seebeck current + sigma S grad T . grad phi, plus the poles' dielectric and Drude loss densities and the ferroelectric polarisation work per step, element means,
        dt-weighted over the accepted sub-steps; 0 off the
        window, in lossless insulators and in the infinite-element layer; the film losses of contact layers and those
        of current shells are included, in the elements beside them) into out ((n_elements,) on the
        backend), then restart the window; False (out untouched) when no sub-step was accepted since. Each call
        restarts the window: one reader per physics. RuntimeError before enable_loss_window."""
        if self._loss_energy is None:
            raise RuntimeError(f'{self._label()}: take_loss_power before enable_loss_window (the heat coupling enables '
                               'the loss window at its create)')
        if not self._loss_time > 0.0:
            return False
        out[...] = self.xp.asarray(self._loss_energy / self._loss_time, dtype=DTYPE)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def _peltier_shape(self) -> tuple:
        """S J_cond per element, of a quadratic potential (J linear in an element) per element corner."""
        d = self.dimensions
        return (self.domain.mesh.n_elements, *((d + 1, d) if self.order > 1 else (d,)))

    def enable_seebeck_flux_window(self) -> None:
        """Peltier port (currents_heat_peltier, at its create): from now on every accepted sub-step adds dt x S J_cond
        (_peltier_shape) to the window that take_seebeck_heat_flux reads (one grad phi pass per sub-step over the
        conducting modelled elements, shared with the loss window)."""
        if not self._peltier_enabled:
            self._peltier_enabled = True
            self._peltier_flux = np.zeros(self._peltier_shape())
            self._peltier_time = 0.0

    def take_seebeck_heat_flux(self, out) -> bool:
        """Peltier port: write the mean S J_cond [W/(m^2 K)] since the last call (J_cond = sigma (E - S grad T), the
        conduction current: the displacement and polarisation currents carry no heat; dt-weighted over the accepted
        sub-steps; 0 where S = 0, off the window and in the infinite-element layer) into out (on the backend: element
        means (d, n_elements), quadratic: element corners (d + 1, d, n_elements)), then restart the window; False (out
        untouched) when no sub-step was accepted since. One reader per physics. RuntimeError before
        enable_seebeck_flux_window."""
        if self._peltier_flux is None:
            raise RuntimeError(f'{self._label()}: take_seebeck_heat_flux before enable_seebeck_flux_window (the '
                               'Peltier coupling enables the window at its create)')
        if not self._peltier_time > 0.0:
            return False
        out[...] = self.xp.asarray(np.moveaxis(self._peltier_flux / self._peltier_time, 0, -1), dtype=DTYPE)
        self._peltier_flux[...] = 0.0
        self._peltier_time = 0.0
        return True

    def work_counters(self) -> dict:
        """Field solves, operator builds (reduced G + scale C), the ferroelectric Newton iterations and line-search
        halvings, sub-step counters since the controller started (a restore restarts it); factorisations are the 'linear' role's record, or added here for a private solver."""
        counters = {'solves': self._n_solves, 'steps': self.n_steps, 'operator_builds': self._n_operator_builds}
        if self._newton_iterations:   # ferroelectric hysteresis: one factorisation per Newton iteration
            counters.update(newton_iterations=self._newton_iterations, line_search_steps=self._line_search_steps)
        laws = self._field_laws
        if laws is not None:   # one factorisation per iteration
            counters.update(field_law_solves=laws.n_steps, field_law_iterations=laws.n_iterations,
                            field_law_last_iterations=laws.last_iterations)
        if self._lagged_steps:
            counters.update(material_lag_steps=self._lagged_steps, material_largest_lag=self._largest_lag)
        if self._controller is not None:
            counters.update({f'sub_step_{name}': value for name, value in self._controller.counters().items()})
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        """One log line: back end, unknowns, circuit rows, steps, solves, operators and factorisations."""
        if self._host is None:
            return None
        solver = self.host_solver
        rows = 0 if self.circuit is None else self.circuit.n_rows
        mesh = 'tetrahedra' if self.dimensions == 3 else 'triangles'
        return (f'{solver.back_end} P{self.order} {mesh} ({self.time_scheme}), {self._host.n_unknowns:,} unknowns + '
                f'{rows} circuit rows, {self.n_steps} steps, {self._n_solves} solves, {self._n_operator_builds} '
                f'operators, {solver.n_factorizations} factorisations'
                + (f', {self._trap_iterations} charge trap Newton iterations' if self._trap_iterations else '')
                + (f', {self._newton_iterations} ferroelectric Newton iterations' if self._newton_iterations else '')
                + (f', {self._field_laws.n_iterations} field-dependent material Newton iterations'
                   if self._field_laws is not None else ''))

    def conservation_records(self):
        """ConservationSolver: terminal_current_sum of the last accepted step, |sum of the terminal, ground, prescribed
        source currents and the current to infinity (infinite-element layer)| / the largest of their gross and of the
        pyroelectric drive (half the sum of |d/dt int P . grad v|) over the accepted steps (every other boundary is
        insulating: the solve's residual), on the drawn window (_balance_currents); [] before a step."""
        if not self._started or self.n_steps == 0:
            return []
        currents = self._balance_currents()
        check = 'terminal_current_sum'
        if len(currents) < 2:
            return [{'check': check, 'skipped': 'fewer than two terminals / grounds / sources'}]
        gross = float(sum(abs(current) for current in currents))
        scale = max(gross, self._peak_gross_current)
        if not scale > 0.0:
            return [{'check': check, 'skipped': 'no current has flowed'}]
        total = float(sum(currents))
        return [{'check': check, 'residual': abs(total) / scale, 'label': f't = {self.time:.6g} s',
                 'terms': {'sum': total, 'gross': gross, 'peak_gross': self._peak_gross_current},
                 'note': 'currents into the domain (conduction + displacement) [A] (whole depth / ring of the drawn '
                         'window) at the latest '
                         'accepted step; residual = |sum| / the largest sum |I| (or pyroelectric short-circuit '
                         'current) of the accepted steps (a quiet last '
                         'step, e.g. after a pulse, holds round-off currents only)'}]

    def _balance_currents(self) -> list:
        """The terminal, ground and prescribed source currents and the current to infinity (infinite-element layer) of
        the last _finish on the drawn window (a boundary's current / its mirror factor; the source and infinity currents
        are drawn; one entry per source, so sources that balance each other keep the gross): they sum to 0."""
        return ([boundary.current / boundary.mirror_factor for boundary in (*self.terminals, *self.grounds)]
                + self._source_currents + [leak.drawn for leak in self._leaks]
                + ([self._infinity_current] if self._infinite is not None else []))

    # --- field-dependent materials (field_law_transient.py) --------------------------------
    def add_field_law(self, law) -> None:
        """Solve sigma_dc / eps_dc (law.property_name) of law.elements from the law c(|E|) (field_law.FieldLaw) inside
        every step; before the first step, laws of one property on disjoint elements. What it does not go with raises
        at the host build (TransientFieldLaws.split, _seebeck_drive)."""
        if self._field_laws is None:
            self._field_laws = TransientFieldLaws(self)
        self._field_laws.add(law)
        self._host_dirty = True

    def field_law_arrays(self, property_name) -> tuple:
        """The material arrays a field law of property_name must set (one per axis of the run)."""
        return tuple(name for name in self._material_names if name.startswith(property_name))

    @property
    def field_law_window(self) -> np.ndarray:
        """(n_elements,) bool host: where a field law may sit."""
        return self.window

    def field_law_inputs_changed(self) -> None:
        """The other quantities a field law reads were re-set (FieldLaw.set_inputs): the next step uses them."""
        self._field_laws.inputs_changed = True

    def _law_inputs_step(self) -> None:
        """New other inputs of the field laws at the start of a study step (or the end of the run): their eps at the
        committed field jumps, and phi with it (_charge_jump); state fields among the inputs lag (_judge_lag)."""
        laws = self._field_laws
        if laws is None or not laws.inputs_changed:
            return
        laws.inputs_changed = False
        if self.n_steps == 0 or laws.sigma is None and laws.permittivity is None:
            return
        before = (laws.sigma, laws.permittivity)
        now = laws.present_values(self.values)
        if now[0] is None and now[1] is None:
            return
        if now[1] is not None:
            self._charge_jump = max(self._charge_jump, float((np.abs(now[1] - before[1]) / before[1]).max()))
        names = laws.state_input_masks(self.window.size)
        if not names:
            return
        sigma, permittivity = np.zeros((2, self.window.size)), np.zeros((2, self.window.size))
        for row, (own_sigma, own_permittivity) in enumerate((before, now)):
            if own_sigma is not None:
                sigma[row, laws.conduction_elements()] = own_sigma
            if own_permittivity is not None:
                permittivity[row, laws.permittivity_elements()] = own_permittivity
        linear = self._host.permittivity.min(axis=1)
        linear[laws.permittivity_elements()] = 0.0
        permittivity += linear
        kept = np.logical_or.reduce(list(names.values()))
        self._report_lag(names, np.where(kept, sigma, sigma[0]), np.where(kept, permittivity, permittivity[0]))

    # --- the lag of state-dependent material values ------------------------------------------
    def note_state_material(self, name, arrays, mask) -> None:
        """A material value of state fields was rewritten in `arrays` under `mask` (coupling.material_update.
        DynamicMaterialUpdate: after the step that solved those fields): the next host build judges how far the step's
        value was off."""
        if not self._started or self.n_steps == 0 or set(arrays).isdisjoint(self._material_names):
            return
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        self._lag_names[name] = mask
        self._lag_mask = mask if self._lag_mask is None else self._lag_mask | mask

    def judge_final_material(self) -> None:
        """End of the run: the lag of the last step's values (no further host build would look at them)."""
        if self._host is None or not self._started:
            return
        if self._lag_mask is not None and self._host_dirty:
            _, permittivity, sigma = self._coefficients()[:3]
            self._judge_lag(self._dark_host, sigma, permittivity)
        self._law_inputs_step()

    def _judge_lag(self, old, sigma, permittivity) -> None:
        """Compares the sigma_dc and eps0 eps the last steps used (host `old`) with the new ones (n_elements, d) where
        state-dependent updates wrote them (field-law elements hold solved values: left out)."""
        names, mask = self._lag_names, self._lag_mask
        self._lag_names, self._lag_mask = {}, None
        if mask is None:
            return
        laws = self._field_laws
        kept = [(np.where(mask[:, None], old.dc_sigma, 0.0), np.where(mask[:, None], sigma, 0.0)),
                (np.where(self.window[:, None], old.permittivity, 0.0),
                 np.where(mask[:, None], permittivity, np.where(self.window[:, None], old.permittivity, 0.0)))]
        if laws is not None:
            kept[0][0][laws.conduction_elements()] = kept[0][1][laws.conduction_elements()] = 0.0
            kept[1][1][laws.permittivity_elements()] = kept[1][0][laws.permittivity_elements()]
        pairs = []
        for before, after in kept:   # the axis that changed most
            axis = np.argmax(np.abs(after - before), axis=1)[:, None]
            pairs.append(np.stack([np.take_along_axis(values, axis, axis=1)[:, 0] for values in (before, after)]))
        self._report_lag(names, *pairs)

    def _report_lag(self, names, sigma, permittivity) -> None:
        """sigma, permittivity: (2, n_elements) (used in the last study step, asked for by the state after it). The
        lag: the change of sigma relative to all the current an element takes up in a step, sigma + eps0 eps /
        time_step, and of eps relative to eps; one warning per run (the first above LAG_LIMIT), counted per study
        step."""
        with np.errstate(all='ignore'):
            current = np.max(sigma + permittivity / self.time_step, axis=0)
            lags = (np.abs(sigma[1] - sigma[0]) / current, np.abs(permittivity[1] - permittivity[0])
                    / np.max(permittivity, axis=0))
        lags = [np.where(np.isfinite(lag), lag, 0.0) for lag in lags]
        kind = int(lags[1].max() > lags[0].max())
        lag = float(lags[kind].max())
        self._largest_lag = max(self._largest_lag, lag)
        if lag <= LAG_LIMIT:
            return
        self._lagged_steps += 1
        element = int(np.argmax(lags[kind]))
        used, asked = (sigma, permittivity / EPS0)[kind][:, element]
        if self._lagged_steps > 1:
            return
        label, unit = (('conductivity', ' S/m'), ('relative permittivity', ''))[kind]
        where = ', '.join(f"'{name}'" for name, mask in names.items() if mask[element])
        model_check_of(self.domain).warn(
            f'{self._label()}: material value {where} depends on a solved field and is taken from the start of each '
            f'time step; in the step to t = {self.time:.6g} s a {label} of {used:.4g}{unit} was used where the new '
            f'state asks for {asked:.4g}{unit}',
            'the potentials and currents can be far off: use a smaller time_step until the result no longer changes '
            '(shorter sub-steps inside a time step do not help)', key='state-dependent material')

    # --- potential API (the definition callbacks) ---------------------------------
    def boundary_dofs(self, entities) -> np.ndarray:
        """Sorted int64 dofs on mesh boundary entities: triangle mesh edges or tetrahedron mesh faces."""
        return boundary_dofs(self.dofs, self.dimensions, entities)

    def add_ground(self, name: str, entities) -> TransientGround:
        """V = 0 on boundary entities (triangle edges / tetrahedron faces); none on a contact layer between two regions
        (on a film under the ground the dofs are the film's electrode side: boundary_dofs of the split map)."""
        self._refuse_film_entities(name, entities)
        dofs = claim_boundary(self._owner, self._boundaries, self.boundary_dofs(entities), name, self._label())
        self._note_electrode(name, entities)
        ground = TransientGround(name, dofs, mirror_factor=self._boundary_mirror_factor(dofs))
        self.grounds.append(ground)
        self._host_dirty = True
        return ground

    def add_terminal(self, name: str, entities, drive: str = 'voltage', value: float = 1.0,
                     waveform=None) -> TransientTerminal:
        """Terminal on boundary entities: drive 'voltage' (V(t) = value x waveform), 'current' (I(t) = value x waveform
        into the domain, whole device; a floating equipotential), 'floating' (net current 0, its potential solved;
        value / waveform ignored) or 'circuit' (set by an external circuit). waveform: None (constant value), a
        core.circuit_sources.SourceSpec or SPICE source text ('PULSE(0 1 0 1u 1u 1m 2m)'): its transient value
        (DC without a waveform) scales value; the steps land on its breakpoints. Reaching model mirror planes, the
        current (given and solved) is the unfolded terminal's (TransientTerminal)."""
        if drive not in TRANSIENT_TERMINAL_DRIVES:
            raise ValueError(f"terminal '{name}': drive must be one of {TRANSIENT_TERMINAL_DRIVES}, got {drive!r}")
        if not math.isfinite(value):
            raise ValueError(f"terminal '{name}': value must be finite, got {value}")
        source = (as_source(waveform, f"{self._label()} terminal '{name}'", validated_check(self.domain))
                  if drive in ('voltage', 'current') else None)
        self._refuse_film_entities(name, entities)
        dofs = claim_boundary(self._owner, self._boundaries, self.boundary_dofs(entities), name, self._label())
        self._note_electrode(name, entities)
        terminal = TransientTerminal(name, dofs, drive, float(value) if drive in ('voltage', 'current') else 0.0,
                                     source, mirror_factor=self._boundary_mirror_factor(dofs))
        self.terminals.append(terminal)
        if drive != 'voltage':
            self._constraints = None   # a new electrode class
        self._host_dirty = True
        return terminal

    def add_periodic_pairs(self, destination, source, sign) -> None:
        """Tie full-numbering dofs V_destination = sign V_source (+1 periodic, -1 antiperiodic) in the same classes as
        the tied terminals (electric_currents_ac's rule); none on dofs a contact layer doubles."""
        add_periodic_pairs(self, destination, source, sign)

    def set_terminal_value(self, terminal: TransientTerminal, value: float) -> None:
        """New value (voltage [V] / current [A], or the waveform's scale) of a voltage / current terminal (swept
        feature values; takes effect at the next step)."""
        if terminal.drive not in ('voltage', 'current'):
            raise ValueError(f"terminal '{terminal.name}' has drive {terminal.drive!r}: it has no value to set")
        if not math.isfinite(value):
            raise ValueError(f"terminal '{terminal.name}': value must be finite, got {value}")
        terminal.value = float(value)

    def add_current_source(self, name: str, mask, value: float, waveform=None) -> TransientSource:
        """Volume current source q(t) = value x waveform [A/m^3] (the divergence of J: -div J = q) on the window
        elements where mask ((n_elements,) bool) is set; waveform as add_terminal."""
        return self._add_source(self._volume_region(name, mask), value, waveform)

    def add_current_density(self, name: str, facets, value: float, waveform=None, outlines=()) -> TransientSource:
        """Prescribed normal current density J_n(t) = value x waveform [A/m^2] (total: conduction + displacement), > 0
        into the domain: on mesh boundary entities `facets` (outer faces; triangle edges / tetrahedron faces) and as a
        sheet source on object `outlines` (their parts on mirror planes and periodic faces left out); waveform as
        add_terminal. Refusals: boundary_currents. The current leaves through a ground, a terminal or infinity
        (finalize needs one)."""
        return self._add_source(self._boundary_region(name, facets, outlines), value, waveform)

    def _add_source(self, region, value, waveform) -> TransientSource:
        label = f"{self._label()} {region.kind} '{region.name}'"
        source = TransientSource(region, 0.0, as_source(waveform, label, validated_check(self.domain)))
        self.set_source_value(source, value)
        self.sources.append(source)
        self._host_dirty = True   # _check_sources runs per host build
        return source

    def set_source_value(self, source: TransientSource, value: float) -> None:
        """New density (or the waveform's scale) of a prescribed current (swept feature values; takes effect at the
        next step)."""
        if not math.isfinite(value):
            raise ValueError(f"{self._label()}: {source.region.kind} '{source.name}': value must be finite, got "
                             f'{value}')
        source.value = float(value)

    def _boundary_sources(self) -> list:
        """The boundary current densities (they report voltage, current and power per sub-step)."""
        return [source for source in self.sources if source.region.facets is not None]

    def add_temperature_change(self, name: str, mask, delta_T, waveform=None) -> TemperatureChange:
        """Prescribed dT(t) = delta_T x waveform.at(t) [K] (number or per-element array) on the masked elements: the
        pyroelectric polarisation P = p dT, beside a transferred temperature_rise; waveform as add_terminal."""
        label = f"{self._label()} temperature change '{name}'"
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        values = np.asarray(to_host(delta_T), dtype=np.float64)
        rise = np.zeros(mask.size)
        rise[mask] = values if values.ndim == 0 else values.reshape(-1)[mask]
        rise = checked_rise(rise, mask.size, label)
        return self._pyroelectric.add(TemperatureChange(name, rise, as_source(waveform, label,
                                                                              validated_check(self.domain))))

    def add_impressed_current(self, name: str, mask, components, waveform=None) -> CurrentDrive:
        """Impressed current density J_0(t) = components x waveform.at(t) [A/m^2] (a number or per-element array per
        model axis) in the masked elements, part of the conduction current (module header); waveform as add_terminal."""
        label = f"{self._label()} impressed current '{name}'"
        return self._impressed.add_current(name, np.asarray(to_host(mask), dtype=bool).reshape(-1), components,
                                           as_source(waveform, label, validated_check(self.domain)))

    def add_light(self, name: str, mask, intensity, waveform=None) -> CurrentDrive:
        """Light of intensity I(t) = intensity x waveform.at(t) [W/m^2] (number or per-element array) in the masked
        elements, beside a transferred light_intensity: the photovoltaic current b I and the conductivity s I."""
        label = f"{self._label()} light '{name}'"
        return self._impressed.add_light(name, np.asarray(to_host(mask), dtype=bool).reshape(-1), intensity,
                                         as_source(waveform, label, validated_check(self.domain)))

    def set_light_waveform(self, waveform) -> None:
        """The waveform of the transferred light_intensity (None: constant): the steps land on its corners."""
        self._impressed.light.waveform = as_source(waveform, f"{self._label()} source '{LIGHT_INTENSITY_SLOT}'",
                                                   validated_check(self.domain))

    def add_probe_at(self, point, component: str = 'V') -> FieldProbe:
        """Record V [V] (point value), |E|, E_x, E_y (E_z in 3D) [V/m], |J|, |J_cond| or |J_disp| [A/m^2], |P|, P_x,
        P_y (P_z in 3D) [C/m^2] (element means; P the ferroelectric polarisation, 0 elsewhere) at a point [m] ((x, y) or
        (x, y, z)) at the end of every step() call."""
        if component not in TRANSIENT_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {TRANSIENT_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        if component != 'V' and component not in self._field_names:
            raise ValueError(f'{self._label()}: probe component {component!r} needs a 3D run (the 2D fields are x and '
                             'y; axisymmetric: r and z)')
        element, reference = locate_window_point(self.domain, self.window, self.dimensions, point, self._label())
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, reference))
        return probe

    def fem_field(self, component) -> tuple:
        """(DofMap, host values) of a renderer component: V nodal, the rest per element (P0 map)."""
        if component in TRANSIENT_NODAL_FIELDS:
            return self.reference_dofs, self.values
        if component in self._element_values:
            self._publish()
            return self.element_map, self._element_values[component]
        if component in TRAP_FIELDS:
            return self.element_map, self.trap_field(component)
        if component in SPACE_CHARGE_FIELDS:
            return self.element_map, self.space_charge_field(component)
        if component in self.material_schema:
            self._publish()   # a field law stores its solved values with the fields
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    lagrange_field = fem_field   # the tetrahedron renderer's name of the same read

    def solution_state(self, materials=False) -> dict:
        """Host copies of the committed state: phi, its rate, the poles' state, the ferroelectric state, its rate and
        model kind, the field laws' solved values and charge, time, steps, element fields, totals,
        terminal / ground / source / infinity currents, the loss and Peltier windows, the series length, the circuit
        snapshot and the records of the step recorders that keep one (recorder_state / restore_recorder);
        materials: the conductivity / permittivity (and allocated dispersion) arrays and the committed charge
        (_charge_state: they may change during the run; the charge on a moving mesh always, with its displacement). A
        restore restarts the steps (backward Euler from the restored phi, pole state and charge)."""
        self._publish()
        poles = self._pole_state
        ferro = self._ferro_state
        host_poles = None if self._host is None else self._host.poles
        state = {'started': self._started, 'values': self.values.copy(), 'rate': self._rate.copy(),
                 'poles': None if poles is None else (poles.q.copy(), poles.current.copy()),
                 'fitted_times': None if host_poles is None else host_poles.fitted_times(),
                 'ferro': None if ferro is None else (ferro.copy(), self._ferro_rate.copy()),
                 'ferro_model': self.ferroelectric_model,
                 'field_laws': (None if self._field_laws is None else
                                self._field_laws.state(self._past[0][6] if self._started else None)),
                 'time': self.time, 'n_steps': self.n_steps,
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'totals': dict(self._totals), 'initial_energy': self._initial_energy,
                 'source_currents': list(self._source_currents),
                 'sources': [(source.voltage, source.current, source.power) for source in self.sources],
                 'infinity_current': self._infinity_current,
                 'peak_gross_current': self._peak_gross_current,
                 'loss_window': (None if self._loss_energy is None else self._loss_energy.copy(), self._loss_time),
                 'peltier_window': (None if self._peltier_flux is None else self._peltier_flux.copy(),
                                    self._peltier_time),
                 'pyroelectric': {'drive': self._pyroelectric.state(),
                                  'point': copied_point(self._past[0][5]) if self._started else None},
                 'light': self._impressed.state(),
                 'traps': self._past[0][7].copy() if self._started and self._traps else None,
                 'leaks': [(leak.drawn, leak.current, leak.charge) for leak in self._leaks],
                 'terminals': [(terminal.voltage, terminal.current, terminal.conduction_current,
                                terminal.displacement_current, terminal.circuit_current) for terminal in self.terminals],
                 'grounds': [(ground.current, ground.conduction_current, ground.displacement_current)
                             for ground in self.grounds],
                 'series_length': len(self._series.get('times', ())),
                 'circuit': None if self.circuit is None else self.circuit.snapshot(),
                 'geometry': self._geometry_state(),
                 'recorders': {recorder.name: recorder.recorder_state() for recorder in self.step_recorders
                               if hasattr(recorder, 'recorder_state')}}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        if (materials or self._moving_mesh) and self._started:
            charge, density = self._charge_state(self._host, *self._past[0][1:3], self._past[0][4])
            if self._host.dofs is not self.dofs:   # restored and not stepped since
                density = self._carried_density(density, self._stretch(self._host.dofs, self.dofs))
            state['charge'] = (charge, density)
        return state

    def restore_solution(self, state) -> None:
        if self._host is None and state.get('geometry') is not None:
            self._ensure_host()   # the saved charge is taken over as a defect against a host
        self._restore_geometry(state.get('geometry'))
        self._drop_space_charge()
        self._started = state['started']
        self.values = state['values'].copy()
        self._rate = state['rate'].copy()
        poles = state['poles']
        host_poles = None if self._host is None else self._host.poles
        if poles is not None and host_poles is not None and poles[0].size != host_poles.size:
            raise ValueError(f'{self._label()}: the saved pole state has {poles[0].size} values, this run '
                             f'{host_poles.size} (another dispersion layout)')
        times = state.get('fitted_times')
        if (poles is not None and host_poles is not None and times is not None
                and not np.array_equal(times, host_poles.fitted_times())):
            raise ValueError(f'{self._label()}: the saved pole state belongs to another dispersion fit (its relaxation '
                             'times differ: another band or accuracy, by default from the time step and the study '
                             'duration): set fit_frequency_low, fit_frequency_high and fit_accuracy alike in both runs')
        self._pole_state = None if poles is None else PoleState(poles[0].copy(), poles[1].copy())
        ferro = state.get('ferro')
        host_ferro = None if self._host is None else self._host.ferro
        if ferro is not None and host_ferro is not None and ferro[0].P.shape != (host_ferro.n_rows, self.dimensions):
            raise ValueError(f'{self._label()}: the saved ferroelectric state has {ferro[0].P.shape[0]} material points, '
                             f'this run {host_ferro.n_rows} (other hysteretic elements)')
        if ferro is not None and state.get('ferro_model', FERRO_MODELS[0]) != self.ferroelectric_model:
            raise ValueError(f"{self._label()}: the saved ferroelectric state is of ferroelectric_model "
                             f"{state.get('ferro_model', FERRO_MODELS[0])!r}, this run {self.ferroelectric_model!r} "
                             '(their last directions differ in meaning)')
        self._ferro_state, self._ferro_rate = (None, None) if ferro is None else (ferro[0].copy(), ferro[1].copy())
        saved_laws = state.get('field_laws')
        if (saved_laws is None) != (self._field_laws is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their field-dependent materials')
        law_point = None if saved_laws is None else self._field_laws.restore(saved_laws, self._host)
        self.time, self.n_steps = state['time'], state['n_steps']
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._totals = dict(state['totals'])
        self._initial_energy = state['initial_energy']
        self._source_currents = list(state['source_currents'])
        for source, values in zip(self.sources, state['sources']):
            source.voltage, source.current, source.power = values
        self._infinity_current = state['infinity_current']
        self._peak_gross_current = state['peak_gross_current']
        loss_energy, loss_time = state['loss_window']
        if (loss_energy is None) != (self._loss_energy is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their heat coupling (loss '
                             'window)')
        if loss_energy is not None:
            self._loss_energy[...] = loss_energy
            self._loss_time = loss_time
        peltier_flux, peltier_time = state['peltier_window']
        if (peltier_flux is None) != (self._peltier_flux is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their Peltier coupling (S J '
                             'window)')
        if peltier_flux is not None:
            self._peltier_flux[...] = peltier_flux
            self._peltier_time = peltier_time
        self._seebeck_stale = True   # the restored materials / host
        for terminal, values in zip(self.terminals, state['terminals']):
            (terminal.voltage, terminal.current, terminal.conduction_current, terminal.displacement_current,
             terminal.circuit_current) = values
        for ground, values in zip(self.grounds, state['grounds']):
            ground.current, ground.conduction_current, ground.displacement_current = values
        length = state['series_length']
        for values in self._series.values():
            del values[length:]
        defect, charge = None, state.get('charge')
        if charge is not None and self._host is not None:   # relative to the present host, as every defect
            present = self._charge_state(self._host, self.values, self._pole_state)
            density = charge[1]
            if self._host.dofs is not self.dofs:   # the host is still on another geometry than the saved state
                density = self._carried_density(density, self._stretch(self.dofs, self._host.dofs))
            defect = (charge[0] - present[0], density - present[1])
        elif charge is None and self._started and self._moving_mesh:
            raise ValueError(f'{self._label()}: the saved state holds no charge, which a run on a moving mesh needs '
                             '(it was saved before a mesh displacement was handed over)')
        self._pyroelectric.restore(state['pyroelectric']['drive'])
        self._pyroelectric_rate = None
        self._impressed.restore(state['light'])
        self._impressed_state = None
        self._drop_light()
        point = copied_point(state['pyroelectric']['point'])
        trapped = state.get('traps')
        if self._started and (trapped is None) == bool(self._traps):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their charge traps')
        self._trap_state = None
        for leak, saved in zip(self._leaks, state.get('leaks', ())):
            leak.drawn, leak.current, leak.charge = saved
        self._past = [(self.time, self.values, self._pole_state, self._ferro_state, defect, point, law_point,
                       None if trapped is None else trapped.copy())] \
            if self._started else []
        self._since_restart = 0
        self._charge_jump = 0.0
        self._lag_mask, self._lag_names = None, {}
        self._displacement_drift = None
        self._fields_dirty = False
        circuit = state.get('circuit')
        if (circuit is None) != (self.circuit is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their external circuit')
        if circuit is not None:   # its committed state at this time (FieldCircuit enforces time continuity)
            self.circuit.restore(circuit)
        records = state.get('recorders', {})
        for recorder in self.step_recorders:
            if hasattr(recorder, 'restore_recorder'):
                recorder.restore_recorder(records.get(recorder.name))
        self._controller = None   # the sub-steps restart (backward Euler) from the restored state
        xp = self.xp
        for name in self._field_names:
            self._state[name][...] = xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])
            self._host_dirty = True   # the next step's operators from the restored arrays

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(terminal, column (n_unknowns,), voltage_scale, series, offset)] of the circuit terminals: the field rhs
        gains column x I (I / u on the terminal's class row, u = scale x mirror_factor: I is the unfolded terminal's
        current), the port voltage is u (column . x) = the terminal potential (no scheme factor: voltage_scale = u,
        series 0, offset 0)."""
        ports = []
        for terminal, index in zip(host.tied, host.columns.tolist()):
            if terminal.drive == 'circuit':
                column = np.zeros(host.n_unknowns)
                scale = self._unfolded_scale(terminal)
                column[index] = 1.0 / scale
                ports.append((terminal, column, scale, 0.0, 0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the reduced system of the step being solved (its operator G + scale C) for a host rhs."""
        active = self._active
        if active is None:
            raise RuntimeError(f'{self._label()}: circuit_solve outside a step (no operator selected)')
        return active.factor.solve(active.matrix, np.asarray(rhs, dtype=np.float64), active.revision)

    # --- internals: assembly and operators -----------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _dofs_resized(self) -> None:
        """ContactLayerHost: the dofs were split (back at rest on the new numbering)."""
        self._rest()

    def _material_arrays(self) -> dict:
        """The conductivity / permittivity arrays of the run's axes and the allocated dispersion and ferroelectric
        arrays."""
        materials = self.domain.materials
        allocated = set(materials.property_names())
        names = (*self._material_names, *(name for name in (*DISPERSION_ARRAYS, *FERRO_PARAMETERS)
                                          if name in allocated))
        return {name: getattr(materials, name) for name in names}

    def _host_material(self, name):
        return host_material(self.domain, name)

    def _allocated_material(self, name):
        return host_material(self.domain, name) if name in self.domain.materials.property_names() else None

    def _light_material(self, name):
        """A light coefficient for ImpressedCurrents: 0 in the elements with charge traps, which take it themselves."""
        values = self._allocated_material(name)
        traps = self._traps.mask
        return values if values is None or traps is None else np.where(traps, 0.0, values)

    def _dispersion_check(self):
        """No override of an active medium in the time domain: transient_poles refuses it itself."""
        return reported_elsewhere()

    def _coefficients(self) -> tuple:
        """(sigma of G, eps0 eps_inf, static sigma_dc) (n_elements, d) per axis, checked on the window (0 off it), the
        pole terms (dispersion_transient.transient_poles, None without dispersion), the strained conductivity tensor
        of G (piezoresistive.strained_conductivity of the resistivity_change slot; None without a change) and the
        Drude elements (None without): eps_inf = eps_dc - the relaxation / pole strengths (> 0), the Drude elements'
        conduction moved into their pole term (sigma of G 0; a piezoresistive change there raises). With dispersion_fit
        the constant losses and fractional relaxations are fitted first (dispersion_fit.fit_dispersion)."""
        sigma, eps = window_materials(self)
        window = self.window
        sigma = np.where(window[:, None], sigma, 0.0)
        conduction, poles, drude = sigma, None, None
        dispersion = self._dispersion()
        self._fit_notes = ()
        if dispersion is not None:
            fitted = ()
            if self.dispersion_fit is not None:
                dispersion, fitted, drop, self._fit_notes = fit_dispersion(dispersion, self.dispersion_fit,
                                                                           self._label())
                if fitted:
                    eps = eps - drop[:, None]
            eps = eps - dispersion.strength()[:, None]
            if not (eps[window] > 0.0).all():
                if fitted:
                    raise ValueError(f'{self._label()}: the instantaneous permittivity is {float(eps[window].min()):g} '
                                     '<= 0 in some window element with the dispersion fit: narrow its band, lower the '
                                     'strengths, or (a constant loss) raise fit_reference_frequency. '
                                     + '; '.join(self._fit_notes))
                raise ValueError(f'{self._label()}: eps_dc is the static (low-frequency) permittivity eps_s = eps_inf '
                                 '+ the relaxation / pole strengths delta_eps, but eps_inf = eps_dc - sum delta_eps is '
                                 f'{float(eps[window].min()):g} <= 0 in some window element: set eps_dc to the static '
                                 'value (not eps_inf) or lower the strengths')
            poles, drude = transient_poles(dispersion, sigma, self.dofs, self.dimensions, self.axisymmetric,
                                           self._label(), fitted)
            if drude.any():
                conduction = np.where(drude[:, None], 0.0, sigma)
            else:
                drude = None
        tensor = strained_conductivity(conduction, None if self._resistivity_change is None
                                       else to_host(self._resistivity_change), self._label(), frozen=drude)
        return conduction, np.where(window[:, None], EPS0 * eps, 0.0), sigma, poles, tensor, drude

    def _check_initial(self) -> None:
        """initial 'stationary' starts an external circuit from its coupled operating point, which IC= values would
        contradict (core.circuit_transient's rule for 'operating_point')."""
        if self.initial == 'stationary' and self.circuit is not None:
            ic = ic_elements(self.circuit.netlist)
            if ic:
                raise ValueError(f"{self._label()}: initial 'stationary' starts the external circuit from its DC "
                                 f"operating point, but {', '.join(ic)} set IC=, which it would ignore: drop IC= "
                                 "or use initial 'rest' (the circuit then starts from its IC= values)")

    def _build_host(self) -> None:
        """G (diagonal sigma, or the strained tensor) and C (eps_inf) over the window (stretched alike in an
        infinite-element layer, whose outer surface is held at 0; plus the contact layers' jump terms) and the pole
        terms (_coefficients; refused in the layer, and a
        changed pole layout after the start raises), the held / free partition (terminal_partition), their reduced free
        blocks
        (ReducedSplit slot maps kept while the pattern and the partition repeat); the kept operators are dropped (a new
        revision), the circuit's port responses forgotten; once started the history keeps its charge (_carry_charge)."""
        self._apply_mesh_displacement()   # first: everything below reads self.dofs
        self._check_sources()
        sigma, permittivity, dc_sigma, poles, tensor, drude = self._coefficients()
        if self._infinite is not None:
            self._check_layer_boundaries()
            if poles is not None and (poles.elements_mask & self._layer_elements()).any():
                raise ValueError(f'{self._label()}: dielectric dispersion (relaxation / poles / Drude carriers) in the '
                                 'infinite-element layer (its exterior is a stretched, dispersion-free medium): keep '
                                 'dispersive materials inside the modelled region')
        if self._started and self._host is not None:
            old = self._host.poles
            if (old is None) != (poles is None) or (poles is not None and not poles.same_layout(old)):
                raise RuntimeError(f'{self._label()}: a material change during the run changed the dielectric '
                                   'dispersion pole structure (a pole appeared / vanished, relaxation_tau / '
                                   'drude_tau regrouped the elements, or the tau / alpha / beta of a fitted relaxation '
                                   'changed): the committed polarisation states do not carry over; keep the time '
                                   'constants constant during the run')
        ferro = self._ferro_term(poles)
        self._check_deformed_materials(poles, ferro)
        if self._traps:
            self._traps.check(poles, ferro, tensor, self._field_laws)
        if self._started and self._dark_host is not None:
            self._judge_lag(self._dark_host, dc_sigma, permittivity)
        linear_sigma, linear_permittivity = sigma, permittivity
        if self._field_laws is not None:   # G and C without the laws' share, the host arrays with their solved values
            linear_sigma, linear_permittivity, sigma, permittivity = self._field_laws.split(
                sigma, permittivity, poles, tensor, drude, ferro)
        # stretched alike in an infinite-element layer (OpenBoundaryHost._stiffness): C = tau G stays exact there
        conduction = self._stiffness(linear_sigma if tensor is None else tensor, self.window).tocsr()
        capacitance = self._stiffness(linear_permittivity, self.window).tocsr()
        films = self._film_matrices()
        if films is not None:   # contact layers: G in the conduction, C in the capacitance operator
            conduction = pattern_sum([conduction, films[0]])
            capacitance = pattern_sum([capacitance, films[1]])
        shells = self._shell_matrices()
        if shells is not None:   # current shells: G_s in the conduction, C_s in the capacitance operator
            conduction = pattern_sum([conduction, shells[0]])
            capacitance = pattern_sum([capacitance, shells[1]])
        leak = self._leak_matrix(capacitance, poles, ferro)
        if leak is not None:   # rows of C over the compensation time: no current of the crystal (_finish)
            conduction = pattern_sum([conduction, leak])
        constraints = tie_constraints(self)
        tied = tuple(terminal for terminal in self.terminals if terminal.drive != 'voltage')
        held, seed, free, fixed, roots, reduction = held_reduction(self, constraints, tied)
        conduction_free, _ = self._split_conduction.split(conduction, free, fixed)
        capacitance_free, _ = self._split_capacitance.split(capacitance, free, fixed)
        self._revision += 1
        old = self._host if self._started else None
        self._host = _TransientHost(conduction, capacitance, constraints, reduction, reduction.reduce(conduction_free),
                                    reduction.reduce(capacitance_free), free, fixed, held, seed, tied,
                                    reduction.column_of(roots), sigma, permittivity, dc_sigma, self._revision, poles,
                                    ferro, tensor, drude, self.dofs, leak)
        self._dark_host = self._host
        self._impressed.changed()   # the loads and s I on the new dof map and partition
        self._drop_light()
        if old is not None:
            self._carry_charge(old, self._host)
        self._drop_operators()
        self._host_dirty = False
        self._loss_elements = None
        self._seebeck_stale = True   # sigma S grad T follows the new conductivity
        if self.circuit is not None:
            self.circuit.operator_changed()

    # --- internals: light (photovoltaic.py) ----------------------------------------------------------
    def _drop_light(self) -> None:
        """Forget the lit hosts with their operators and the lights' stiffness (another intensity, material or host)."""
        for host in self._lit_hosts.values():
            self._drop_operators(host.revision)
        self._lit_hosts.clear()
        self._light_operators.clear()

    def _use_host(self, host) -> _TransientHost:
        old = self._host
        if host is not old:
            laws = self._field_laws
            if laws is not None:   # their last solved values, which the steps write into the current host
                elements = laws.conduction_elements()
                host.sigma[elements] = old.sigma[elements]
            self._host = host
            self._loss_elements = None
            self._seebeck_stale = True   # sigma S grad T follows the conductivity
        return host

    def _lit_host(self, time) -> _TransientHost:
        """The host at the light levels of `time` (the dark one without a photoconductivity then), made current."""
        dark = self._dark_host
        levels = self._impressed.photo_levels(time)
        if not levels:
            return self._use_host(dark)
        host = self._lit_hosts.get(levels)
        if host is not None:
            self._lit_hosts.move_to_end(levels)
            return self._use_host(host)
        photo = self._impressed.photoconductivity(levels)
        if self._field_laws is not None and photo[self._field_laws.conduction_elements()].any():
            raise NotImplementedError(f'{self._label()}: light raises the conductivity of a material whose '
                                      f'conductivity depends on the field ({self._field_laws.names}), which is not '
                                      'solved for')
        if dark.drude is not None and photo[dark.drude].any():
            raise ValueError(f'{self._label()}: light raises the conductivity of a Drude conductor (drude_tau): its '
                             "conduction is the carriers' relaxation term; drop drude_tau or photoconductivity there")
        photo = np.repeat(photo[:, None], self.dimensions, axis=1)
        terms = [(level, *self._light_operator(index)) for index, level in levels]
        self._revision += 1
        host = self._lit_hosts[levels] = replace(
            dark, conduction=pattern_sum([dark.conduction, *(full * level for level, full, _ in terms)]),
            conduction_reduced=pattern_sum([dark.conduction_reduced, *(part * level for level, _, part in terms)]),
            sigma=dark.sigma + photo, dc_sigma=dark.dc_sigma + photo,
            tensor=None if dark.tensor is None else dark.tensor + self._strained(photo), revision=self._revision)
        if len(self._lit_hosts) > LIT_HOSTS:
            self._drop_operators(self._lit_hosts.popitem(last=False)[1].revision)
        return self._use_host(host)

    def _strained(self, sigma) -> np.ndarray:
        """The full tensor (n_elements, d, d) of a per-axis conductivity with the present piezoresistive change."""
        return strained_conductivity(sigma, to_host(self._resistivity_change), self._label())

    def _light_operator(self, index) -> tuple:
        """(G of s I at level 1 of a light, its reduced free block), kept until another host or light."""
        kept = self._light_operators.get(index)
        if kept is None:
            dark = self._dark_host
            photo = np.repeat(self._impressed.drives()[index].photo[:, None], self.dimensions, axis=1)
            full = self._stiffness(photo if dark.tensor is None else self._strained(photo), self.window).tocsr()
            free, _ = self._split_light.split(full, dark.free, dark.fixed)
            kept = self._light_operators[index] = (full, dark.reduction.reduce(free))
        return kept

    # --- internals: the charge of the history points under a changing permittivity or geometry -----------------------
    def _charge_state(self, host, values, poles, defect=None) -> tuple:
        """(charge vector C phi + S^T K q of the Debye / Lorentz terms (n_dofs,), element means of D = eps0 eps_inf E +
        their P (n_elements, d; 0 off the window and in an infinite-element layer)) of a potential and PoleState (or
        None) on `host`, plus a history point's charge defect. The ferroelectric and pyroelectric P are states of their
        own and are left out."""
        charge = host.capacitance @ values
        means = np.zeros((self.window.size, self.dimensions))
        rules = self._rules(host.dofs)
        for start in range(0, self.elements.size, POST_CHUNK):
            rows = slice(start, start + POST_CHUNK)
            ((_, gradient),), weights = rules.values((values,), rows)
            chunk = self.elements[rows]
            means[chunk] = (-host.permittivity[chunk] * np.einsum('mqc,mq->mc', gradient, weights)
                            / weights.sum(axis=1)[:, None])
        off = self._layer_elements()
        if off is not None:
            means[off] = 0.0
        if host.poles is not None and poles is not None:
            charge = charge + host.poles.charge(poles)
            for chunk, polarisation in host.poles.polarisation_terms(poles, self._post_degree):
                means[chunk] += polarisation
        if defect is not None:
            charge, means = charge + defect[0], means + defect[1]
        return charge, means

    def _carry_charge(self, old, new) -> None:
        """The history points on a rebuilt host: each keeps the charge it was committed with, as its defect against
        the new host (charge and element-mean D: old - new _charge_state; the defects of earlier changes add up).
        Nothing while the capacitance and the polarisation strengths are the same (a conductivity change). Notes the
        largest relative change of permittivity or element shape in the window (_charge_jump). An eps_dc law is
        left out of C and keeps its charge itself (LawPoint). On a new geometry, however small the change (the errors
        of skipped ones would add up), the element means of D are carried along with the material."""
        change = np.abs(new.permittivity - old.permittivity)
        if new.poles is not None:   # the same terms and elements (_build_host)
            for term, before in zip(new.poles.terms, old.poles.terms):
                if term.kind != 'drude':
                    change[term.elements] += np.abs(term.weight - before.weight)
        window = self.window
        jump = float((change[window] / old.permittivity[window]).max())
        stretch = None if old.dofs is new.dofs else self._stretch(old.dofs, new.dofs)
        if stretch is None and jump == 0.0:
            return
        if stretch is not None and stretch.change > RIGID:
            jump = max(jump, stretch.change)
        self._charge_jump = max(self._charge_jump, jump)
        # every state on the old host first: one element rule cache per geometry
        charges = [self._charge_state(old, point[1], point[2], point[4]) for point in self._past]
        if stretch is not None:
            charges = [(charge, self._carried_density(density, stretch)) for charge, density in charges]
        past = []
        for (time, values, poles, ferro, _, pyroelectric, law, traps), before in zip(self._past, charges):
            after = self._charge_state(new, values, poles)
            past.append((time, values, poles, ferro, tuple(a - b for a, b in zip(before, after)), pyroelectric,
                         law, traps))
        self._past = past

    def _stretch(self, old, new) -> ElementStretch:
        """The window elements' ElementStretch between the geometries of two dof maps."""
        return ElementStretch(old.mesh, new.mesh, self.elements, self.axisymmetric)

    def _carried_density(self, density, stretch) -> np.ndarray:
        """Element means (n_elements, d) of D, 0 off the window, carried to the new geometry."""
        carried = np.zeros_like(density)
        carried[self.elements] = stretch.carried(density[self.elements])
        return carried

    def _check_deformed_materials(self, poles, ferro) -> None:
        """Refuse (overridable) a moving mesh that deforms elements whose polarisation or drive is kept in another form
        than a nodal charge: how it follows the strain is not modelled. Films with a capacitance likewise (their
        reported current)."""
        if self._displacement is None:
            return
        mesh = self.domain.mesh
        cells = mesh.tets if self.dimensions == 3 else mesh.triangles
        masks = []
        if poles is not None:
            masks.append(('a material with dielectric dispersion or Drude carriers', poles.elements_mask))
        if ferro is not None:
            masks.append(('a ferroelectric material', np.isin(np.arange(self.window.size), ferro.elements)))
        if self._field_laws is not None and self._field_laws.permittivity_elements().size:
            masks.append(('a material whose eps_dc depends on the field',
                          np.isin(np.arange(self.window.size), self._field_laws.permittivity_elements())))
        vector = pyroelectric_vector(self.domain.materials, self.dimensions, self._label(), self.window)
        if vector is not None:
            masks.append(('a pyroelectric material', vector.any(axis=1)))
        if SEEBECK_ARRAY in self.domain.materials.property_names():
            masks.append(('a material with a seebeck coefficient', self._host_material(SEEBECK_ARRAY) != 0.0))
        if self._traps:
            masks.append(('a material with charge traps', self._traps.mask))
        driven = self._impressed.driven_elements()
        if driven is not None:
            masks.append(('an impressed or photovoltaic current', driven))
        for what, mask in masks:
            self._refuse_strain(cells[mask & self.window], what,
                                'its polarisation or impressed current is carried over as if it had not deformed: '
                                'wrong by about the strain')
        facets = mesh.faces if self.dimensions == 3 else mesh.edges
        for layer in self.contact_layers:
            if not is_zero(layer.capacitance):
                self._refuse_strain(facets[layer.facets], f"contact layer '{layer.name}'",
                                    'its reported current lacks the part of the changing film area (the terminal '
                                    'currents hold it)')

    def _charge_drift(self, weight, weight_previous, dt):
        """The scheme history of the charge defects as currents, (w_n d_n + w_previous d_n-1) / dt: (load (n_dofs,),
        element-mean current density (n_elements, d)), None without defects. The load joins the right-hand side and
        leaves the displacement reactions; the densities leave J_disp."""
        terms = [(factor, point[4]) for factor, point in zip((weight, weight_previous), self._past)
                 if factor and point[4] is not None]
        if not terms:
            return None
        return tuple(sum(factor * defect[part] for factor, defect in terms) / dt for part in (0, 1))

    def _ferro_term(self, poles):
        """FerroelectricTerm of the window elements with ferro_ps != 0 (None when the ferro arrays are not allocated or
        no element is hysteretic); refused in an element with dispersion poles and in the infinite-element layer; once
        started, a change of its elements or parameters raises (the committed polarisation would not map)."""
        materials = self.domain.materials
        term = None
        if FERRO_PARAMETERS[0] in set(materials.property_names()):
            ps = self._host_material(FERRO_PARAMETERS[0])
            window = self.window
            if not (np.isfinite(ps[window]).all() and (ps[window] >= 0.0).all()):
                raise ValueError(f'{self._label()}: ferro_ps must be finite and >= 0 in every window element')
            mask = window & (ps > 0.0)
            if mask.any():
                if poles is not None and (poles.elements_mask & mask).any():
                    raise ValueError(f'{self._label()}: ferroelectric hysteresis (ferro_ps > 0) and dielectric '
                                     'dispersion (relaxation / poles / Drude carriers) in the same element: one '
                                     'polarisation model per material')
                off = self._layer_elements() if self._infinite is not None else None
                if off is not None and (off & mask).any():
                    raise ValueError(f'{self._label()}: ferroelectric hysteresis in the infinite-element layer (its '
                                     'exterior is a stretched linear medium): keep ferroelectrics inside the modelled '
                                     'region')
                elements = np.flatnonzero(mask)
                term = FerroelectricTerm(self.dofs, self.dimensions, self.axisymmetric, elements,
                                         ferro_term_params(materials, elements), f'{self._label()} ferroelectric',
                                         model=self.ferroelectric_model, model_check=model_check_of(self.domain))
        if self._started and self._host is not None:
            old = self._host.ferro
            if (old is None) != (term is None) or (term is not None and not term.same_layout(old)):
                raise RuntimeError(f'{self._label()}: a material change during the run changed the ferroelectric '
                                   'hysteresis (its elements or ferro_* parameters): the committed polarisation does '
                                   'not carry over; keep them constant during the run')
        return term

    def _ensure_host(self) -> _TransientHost:
        if self._host_dirty or self._host is None:
            self._build_host()
        return self._host

    def _drop_operators(self, revision=None) -> None:
        """Forget the kept operators and factors, or only those of one host revision."""
        if revision is not None:
            for key in [key for key in self._operators if key[0] == revision]:
                self._operators.pop(key).factor.drop()
            return
        for entry in self._operators.values():
            entry.factor.drop()
        self._operators.clear()
        self._tangent_factor.drop()
        self._law_factor.drop()
        self._active = None

    def _select_operator(self, scale) -> _Operator:
        """The kept operator G + scale C of the current host (a kept scale within SCALE_MATCH reused), else a new one
        (its factor at its first solve); the LRU evicts non-time_step operators first. Sets the circuit's response
        key."""
        host = self._host
        entry = None
        for key, kept in self._operators.items():
            if key[0] == host.revision and abs(key[1] - scale) <= SCALE_MATCH * scale:
                entry = kept
                self._operators.move_to_end(key)
                break
        if entry is None:
            entry = _Operator(scale, self._operator_matrix(host, scale), RecycledFactor(self.host_solver, real=True,
                                                                                       symmetric=host.leak is None),
                              host.revision)
            own = (host.revision, scale)
            self._operators[own] = entry
            self._n_operator_builds += 1
            while len(self._operators) > self.factor_cache:
                victims = [key for key in self._operators if key != own and not self._is_pinned(key[1])]
                victim = victims[0] if victims else next(key for key in self._operators if key != own)
                self._operators.pop(victim).factor.drop()
        self._active = entry
        if self.circuit is not None:
            self.circuit.operator_changed((host.revision, entry.scale))
        return entry

    def _operator_matrix(self, host, scale):
        """Reduced G + scale C, plus with dispersion the poles' part: the stiffness of TransientPoles.coefficient(scale)
        assembled over the window (G's element set), split and reduced (one assembly per new operator)."""
        parts = [host.conduction_reduced]
        if scale != 0.0:
            parts.append(host.capacitance_reduced * scale)
        if host.poles is not None:
            full = self._stiffness(host.poles.coefficient(scale), self.window).tocsr()
            reduced, _ = self._split_poles.split(full, host.free, host.fixed)
            parts.append(host.reduction.reduce(reduced))
        return parts[0] if len(parts) == 1 else pattern_sum(parts)

    def _is_pinned(self, scale) -> bool:
        return any(abs(scale - pinned) <= SCALE_MATCH * pinned for pinned in self._pinned)

    def _held_values(self, host, time) -> np.ndarray:
        """(n_dofs,) the voltage terminals' levels at `time` on their dofs (propagated through the tie classes when a
        tied dof is held), 0 elsewhere."""
        values = np.zeros(self.dofs.n_dofs)
        for terminal in self.terminals:
            if terminal.drive == 'voltage':
                values[terminal.dofs] = terminal.level(time)
        return propagated_held(values, host.constraints, host.seed, host.held)

    def _source_load(self, time):
        """(n_dofs,) load of the prescribed currents at `time` (int q phi_i dV, int J_n phi_i dS; per depth / radian),
        None without sources."""
        if not self.sources:
            return None
        load = np.zeros(self.dofs.n_dofs)
        for source in self.sources:
            level = source.level(time)
            if level:
                source.region.add_load(load, level)
        return load

    def _reduced_rhs(self, host, full, time) -> np.ndarray:
        """P^T full[free] plus the current terminals' injected level(time) / (scale x mirror_factor: the drawn share of
        the unfolded terminal's current) on their class rows."""
        rhs = host.reduction.restrict(full[host.free])
        for terminal, column in zip(host.tied, host.columns.tolist()):
            if terminal.drive == 'current':
                rhs[column] += terminal.level(time) / self._unfolded_scale(terminal)
        return rhs

    def _breakpoints(self, t0, t1) -> np.ndarray:
        """Times in (t0, t1] the sub-steps land on: the drive waveforms' corners (temperature changes, impressed
        currents and light too) and the circuit's breakpoints."""
        parts = [terminal.breakpoints(t0, t1) for terminal in self.terminals]
        parts += [source.waveform.breakpoints(t0, t1) for source in self.sources if source.waveform is not None]
        parts.append(self._pyroelectric.breakpoints(t0, t1))
        parts.append(self._impressed.breakpoints(t0, t1))
        if self.circuit is not None:
            parts.append(self.circuit.breakpoints(t0, t1))
        return np.concatenate(parts) if parts else np.zeros(0)

    # --- internals: time stepping ------------------------------------------------------
    def _start(self, t0) -> None:
        """The initial state at t0 (module header: rest or stationary; the poles at rest or in equilibrium with the DC
        potential), its terminal values, totals and series point; a restart point."""
        self._ensure_host()
        # 'rest' is the state before the drives act: they (and the light) set in with the first step
        stationary = self.initial == 'stationary'
        host = self._lit_host(t0) if stationary else self._dark_host
        impressed = self._impressed.point(t0) if stationary else None
        self._check_initial()
        values = np.zeros(self.dofs.n_dofs)
        load = law = None
        poles = host.poles
        seebeck = self._seebeck_drive(host)
        if self.initial == 'stationary':
            if not (host.dc_sigma[self.window] > 0.0).all():
                raise ValueError(f"{self._label()}: initial 'stationary' (DC conduction) needs sigma_dc > 0 in every "
                                 'window element on every axis (an insulator leaves its potential undetermined): '
                                 "start from 'rest' or give the insulators a small conductivity")
            self._refuse_insulating_films("initial 'stationary' (DC conduction):")
            held = self._held_values(host, t0)
            load = self._source_load(t0)
            full = -(host.conduction @ held)
            if poles is not None:   # the Drude conduction (beta 1 at DC)
                beta, _ = poles.step_terms(0.0)
                full -= poles.load(beta * held[poles.gather])
            if load is not None:
                full += load
            if seebeck is not None and seebeck.load is not None:
                full += seebeck.load
            if impressed is not None:
                full += impressed.load
            operator = self._select_operator(0.0)
            rhs = self._reduced_rhs(host, full, t0)

            def solve(right):
                self._n_solves += 1
                if self.circuit is None:
                    solution = self.circuit_solve(right)
                else:   # the coupled operating point: the circuit's committed state at t0 (sets circuit_current)
                    solution = self.circuit.start_operating_point(self, host, right, t0)
                return np.real(np.asarray(solution)[:host.n_unknowns])
            if self._field_laws is not None and self._field_laws.conduction_elements().size:
                values, law = self._field_laws.start(host, operator.matrix, rhs, held,
                                                     self._law_solve(host, 0.0, solve))
            else:
                values = held
                values[host.free] = host.reduction.prolong(solve(rhs))
        if poles is not None:
            self._pole_state = (poles.stationary_state(values) if self.initial == 'stationary'
                                else poles.zero_state())
        if self._traps and stationary:
            raise NotImplementedError(f"{self._label()}: initial 'stationary' does not solve for the charge in traps: "
                                      "start from 'rest' (neutral traps) and let the run settle")
        ferro = host.ferro
        if ferro is not None:   # unpoled; a stationary start polarises along the DC field from there
            self._ferro_state = ferro.model.virgin()
            if self.initial == 'stationary':
                try:
                    _, _, self._ferro_state = ferro.model.evaluate(self._ferro_state, ferro.field(values))
                except FerroSubstepError as exc:
                    raise RuntimeError(f"{self._label()}: initial 'stationary': {exc} (the DC field polarises the "
                                       "ferroelectric in one evaluation: start from 'rest' and ramp the drives)") \
                        from None
            self._ferro_rate = np.zeros_like(self._ferro_state.P)
        if self._field_laws is not None:
            if law is None:   # at rest, or no sigma_dc law in the DC solution
                law = self._field_laws.point_at(values)
            self._field_laws.check(law)
            self._field_laws.commit(host, law)
        self._started = True
        self.time = float(t0)
        self._start_time = self.time
        self.values = values
        self._rate = np.zeros(self.dofs.n_dofs)
        self._pyroelectric.begin(self.time)   # screened: only changes of P from here on drive currents
        self._past = [(self.time, values, self._pole_state, self._ferro_state, None,
                       self._pyroelectric.evaluate(self.time), None if law is None else law.point,
                       self._traps.neutral(host) if self._traps else None)]
        self._since_restart = 0
        self._charge_jump, self._displacement_drift = 0.0, None
        self._totals = {name: 0.0 for name in TRANSIENT_TOTALS}
        self._series = {}
        self._seebeck_state = seebeck
        self._impressed_state = impressed
        self._finish(self.time, values, self._rate, load, None, self._pole_state, seebeck=seebeck, law=law,
                     impressed=impressed)
        self._initial_energy = self._totals['electric_energy'] + self._totals['kinetic_energy']
        self._totals['numerical_dissipation'] = 0.0

    def _step_controller(self, t) -> StepController:
        """The sub-step controller at time t: the running one when it is there, else a new one (sub_steps.
        start_controller: restart, from the circuit's committed time); the circuit gets the port projections of the
        start state before its first step."""
        if not self._started:
            self._start(t)
        if controller_at(self._controller, t):
            return self._controller
        if abs(self.time - t) > TIME_MATCH * max(abs(t), self.time_step):
            raise RuntimeError(f'{self._label()}: the step starts at t = {t:.12g} s but the field is at t = '
                               f'{self.time:.12g} s')
        circuit = self.circuit
        controller = start_controller(self.time, circuit, self.time_scheme,
                                      self.time_step, self.adaptive_time_step, self._label())
        if circuit is not None and not circuit.history and not circuit.system.pending:
            terminals = {terminal.name: terminal for terminal in self.terminals if terminal.drive == 'circuit'}
            circuit.set_port_start([float(self.values[terminals[name].dofs[0]]) / self._unfolded_scale(terminals[name])
                                    for name in circuit.system.port_names])
        self._controller = controller
        return controller

    def _sub_steps(self, t, t_end) -> None:
        """Sub-steps from t to t_end (core.sub_steps.SubStepLoop) landing on _breakpoints (restart after each); BDF2
        only from two points after a restart point, the first step after one unjudged (no restart follows it). Adaptive
        steps restart when the permittivity changed by more than time_tolerance since the last call: phi jumps with it
        (constant charge) whatever the step length. A smaller change restarts only one step after a restart point:
        the error is then the raw difference of two points, which no shorter step brings below the jump; with more
        points the jump's share falls with dt. A new transferred light restarts them too (dphi/dt jumps)."""
        controller = self._step_controller(t)
        self._ensure_host()
        self._law_inputs_step()
        self._pyroelectric.advance(t, t_end - t)
        if self.adaptive_time_step and (self._light_changed or self._charge_jump > self.time_tolerance
                                        or (self._charge_jump > 0.0 and self._since_restart == 1)):
            self._mark_restart()
            if not controller.restart:
                controller.mark_restart()
        self._charge_jump = 0.0
        self._light_changed = False
        self._run_sub_steps(controller, t_end)

    # --- SubStepLoop hooks ------------------------------------------------------------------------------------------
    RESTART_AFTER_FIRST = False   # every restart point starts unjudged (_sub_step_unjudged): no extra restart

    def _sub_step_breakpoints(self, start, t_end):
        return self._breakpoints(start, t_end)

    def _sub_step_previous(self, controller):
        # BDF2 only from two points after the restart point (an ideal edge jumps phi right after it)
        return controller.previous_step if self._since_restart >= 2 else None

    def _sub_step_unjudged(self) -> bool:
        return self._since_restart == 0

    def _sub_step_error(self, attempt, previous, order) -> float:
        return self._step_error(attempt, previous)

    def _sub_step_restarted(self) -> None:
        self._mark_restart()

    def _sub_step_accepted(self, attempt, restart) -> None:
        self._push_point(attempt.time, attempt.values, attempt.poles,
                         None if attempt.ferro is None else attempt.ferro[0], attempt.pyro[0],
                         None if attempt.law is None else attempt.law.point,
                         None if attempt.traps is None else attempt.traps.charge, restart)

    def _mark_restart(self) -> None:
        """The committed point becomes a restart point (switches flipped at the start of a step)."""
        self._past = self._past[:1]
        self._since_restart = 0

    def _push_point(self, time, values, poles, ferro, pyroelectric, law, traps, restart) -> None:
        """Commit (time, phi, pole state, ferroelectric state, pyroelectric point, law point) to the history: a restart
        point (landing, switch flip) keeps only itself; else the points the scheme and its error estimate need (BDF2:
        phi_n-1; adaptive one more)."""
        if restart:
            self._past = [(time, values, poles, ferro, None, pyroelectric, law, traps)]
            self._since_restart = 0
            return
        keep = (2 if self.time_scheme == 'bdf2' else 1) + int(self.adaptive_time_step)
        self._past = [(time, values, poles, ferro, None, pyroelectric, law, traps)] + self._past[:keep - 1]
        self._since_restart += 1

    def _attempt(self, time, dt, previous, coefficients=None) -> _Step:
        """One step to `time` over dt, solved but not accepted (no committed state changes): the scheme's coefficients
        (previous None: backward Euler), held values and loads at `time`, the poles' history on the same points
        (their load S^T K (beta held + alpha)), the Seebeck load of the last transfer (_seebeck_drive), the impressed
        currents and the light (_lit_host) at `time`, one solve on the kept operator of c0 / dt (through the external
        circuit when there is one: coefficients = its StageCoefficients, c must be c0 / dt), the poles' state at `time`;
        with ferroelectric hysteresis the Newton of _ferro_solve instead of the one solve, with field-dependent
        materials TransientFieldLaws.solve. On an exception the circuit terminals' currents are back at their committed
        values."""
        self._ensure_host()
        host = self._lit_host(time)
        c0, weight, weight_previous = bdf_coefficients(dt, previous, self.time_scheme)
        scale = c0 / dt
        if coefficients is not None and abs(coefficients.c - scale) > 1e-12 * scale:
            raise RuntimeError(f'{self._label()}: the circuit stage (c = {coefficients.c:.9g} 1/s) and the field step '
                               f'(c0 / dt = {scale:.9g} 1/s) use different time schemes')
        history = weight * self._past[0][1]
        if weight_previous:
            if self._since_restart < 2 or len(self._past) < 2:
                raise RuntimeError(f'{self._label()}: a BDF2 step without two points after the restart point')
            spacing = self._past[0][0] - self._past[1][0]
            if abs(spacing - previous) > 1e-9 * previous:
                raise RuntimeError(f'{self._label()}: a BDF2 step after a previous step of {previous:.9g} s, but the '
                                   f'history points are {spacing:.9g} s apart')
            history = history + weight_previous * self._past[1][1]
        held = self._held_values(host, time)
        load = self._source_load(time)
        full = host.capacitance @ (history / dt - scale * held) - host.conduction @ held
        poles = host.poles
        if poles is not None:
            committed = self._past[0][2]
            if committed is None or committed.q.size != poles.size:
                raise RuntimeError(f'{self._label()}: the committed state has no pole state of this dispersion layout '
                                   '(restored from a run without / with other dielectric dispersion)')
            pole_history = poles.history(weight, self._past[0][2], weight_previous,
                                         self._past[1][2] if weight_previous else None)
            beta, alpha = poles.step_terms(scale, dt, pole_history)
            full -= poles.load(beta * held[poles.gather] + alpha)
        drift = self._charge_drift(weight, weight_previous, dt)
        if drift is not None:   # the history points hold their charge, not C phi_k of the present permittivity
            full += drift[0]
        if load is not None:
            full += load
        polarisation = self._pyroelectric.evaluate(time)
        pyro_rate = polarisation_rate(polarisation, self._past[0][5], self._past[1][5] if weight_previous else None,
                                      scale, weight, weight_previous, dt)
        if pyro_rate is not None:   # d/dt int P . grad v
            full += pyro_rate.load
        seebeck = self._seebeck_drive(host)
        if seebeck is not None and seebeck.load is not None:
            full += seebeck.load
        impressed = self._impressed.point(time)
        if impressed is not None:
            full += impressed.load
        rhs = self._reduced_rhs(host, full, time)
        operator = self._select_operator(scale)
        currents = [terminal.circuit_current for terminal in self.terminals]
        ferro = law = traps = None
        try:
            if self._field_laws is not None:
                points = [(weight / dt, self._past[0][1], self._past[0][6])]
                if weight_previous:
                    points.append((weight_previous / dt, self._past[1][1], self._past[1][6]))
                values, law = self._field_laws.solve(host, operator.matrix, rhs, held, scale, points, self._law_solve(
                    host, scale, lambda right: self._coupled_solve(host, right, time, dt, coefficients)))
            elif self._traps:
                history_charge = weight * self._past[0][7]
                if weight_previous:
                    history_charge = history_charge + weight_previous * self._past[1][7]
                values, traps = self._trap_solve(host, operator, rhs, held, time, dt, scale, history_charge / dt,
                                                 coefficients)
            elif host.ferro is not None:
                values, ferro = self._ferro_solve(host, operator, rhs, held, time, dt, scale, weight, weight_previous,
                                                  coefficients)
            else:
                values = held
                values[host.free] = host.reduction.prolong(self._coupled_solve(host, rhs, time, dt, coefficients))
        except Exception:
            self._release_step(currents)
            raise
        state = None if poles is None else poles.advance(values, scale, dt, beta, alpha, pole_history)
        return _Step(time, dt, scale, history, values, load, currents, state, ferro, seebeck, drift,
                     (polarisation, pyro_rate), law, impressed, traps)

    def _coupled_solve(self, host, rhs, time, dt, coefficients) -> np.ndarray:
        """Real reduced solution (n_unknowns,) of the active operator for `rhs`, through the external circuit when there
        is one (its port currents set on the terminals)."""
        if self.circuit is None:
            solution = self.circuit_solve(rhs)
        else:
            solution = self.circuit.solve_transient(self, host, rhs, time, dt, coefficients=coefficients)
        self._n_solves += 1
        return np.real(np.asarray(solution)[:host.n_unknowns])

    def _law_solve(self, host, scale, solve):
        """The linear solve of the field laws' iterations, (matrix, rhs) -> (reduced solution, the circuit port currents
        settled): solve(rhs) on an operator of its own (a new factorisation each: the coefficients move by decades)."""
        def solved(matrix, rhs):
            self._tangent_revision += 1
            revision = ('field law', host.revision, self._tangent_revision)
            self._active = _Operator(scale, matrix, self._law_factor, revision)
            if self.circuit is not None:
                self.circuit.operator_changed(revision)
            before = self._circuit_currents()
            solution = solve(rhs)
            return solution, self._currents_settled(before, self._circuit_currents())
        return solved

    def _circuit_currents(self) -> np.ndarray:
        """Real port currents of the circuit-driven terminals (empty without)."""
        return np.array([float(np.real(terminal.circuit_current)) for terminal in self.terminals
                         if terminal.drive == 'circuit'])

    def _currents_settled(self, before, after) -> bool:
        """The circuit port currents changed by <= the Newton tolerance relative to their size (+ the circuit's current
        tolerance) over one coupled solve."""
        if not after.size:
            return True
        size = max(float(np.abs(after).max()), float(np.abs(before).max()))
        return float(np.abs(after - before).max()) <= self.tolerance * size + CIRCUIT_CURRENT_ATOL

    def _trap_solve(self, host, operator, rhs, held, time, dt, scale, history, coefficients) -> tuple:
        """(phi, TrapStep) of a step with charge traps: Newton on r(x) = A x + f(x, rho(x)) - rhs - the ports' load with
        the exact tangent (charge_traps.py), from the committed phi, on its own general factor. When its first step
        does not hold or changes phi by more than TRAP_JUMP (a voltage or temperature jump) the iteration starts from
        the phi that goes with the old rho instead. Line search and convergence as in _ferro_solve, the change also
        measured on rho. `history`: the scheme's w rho / dt. FieldNotConverged when it fails, RuntimeError when it ends
        where the traps cannot hold the charge."""
        traps = self._traps
        layout = traps.prepare(host)
        if history.size != layout.count:
            raise RuntimeError(f'{self._label()}: the trapped charge belongs to another mesh or other electrodes')
        free, reduction, matrix = host.free, host.reduction, operator.matrix
        material = traps.coefficients(time)
        offset, slopes = traps.relation(host, matrix, rhs, scale, history)

        def state(x, charge=None):
            values = held.copy()
            values[free] = reduction.prolong(x)
            charge = offset + slopes @ x if charge is None else charge
            evaluation = traps.evaluate(values, charge, material)
            return values, charge, evaluation, traps.residual(host, evaluation)

        def residual(x, rows, port_load):
            product = matrix @ x
            remainder = product + rows - rhs
            size = sum(float(np.linalg.norm(part)) for part in (product, rows, rhs))
            if port_load is not None:
                remainder = remainder - port_load
                size += float(np.linalg.norm(port_load))
            return float(np.linalg.norm(remainder)), FIELD_ROUNDING * size

        def relative(new, old, size):
            return float(np.linalg.norm(new - old)) / max(float(np.linalg.norm(new)), float(np.linalg.norm(old)), size,
                                                          1e-300)

        x = reduction.masters(self.values[free])
        values, charge, evaluation, rows = state(x)
        committed = (float(np.linalg.norm(self.values)), float(np.linalg.norm(self._past[0][7])))
        log = active_log()
        stream = IterationStream(f'{self.name}/newton', self.name, 'solving one time step of the charge traps',
                                 'Newton with a residual line search',
                                 'relative change of the potential and the trapped charge', tolerance=self.tolerance,
                                 solve_label='time step')
        change, kept = math.inf, None   # kept: whether this iteration keeps rho (None: not yet decided)
        for iteration in range(self.max_iterations):
            self._trap_iterations += 1
            jacobian = pattern_sum([matrix, traps.tangent(host, evaluation, None if kept else slopes,
                                                          self._split_traps).tocsr()])
            right = jacobian @ x - matrix @ x - rows + rhs
            self._tangent_revision += 1
            revision = ('traps', host.revision, self._tangent_revision)
            self._active = _Operator(scale, jacobian, self._trap_factor, revision)
            if self.circuit is not None:
                self.circuit.operator_changed(revision)
            before = self._circuit_currents()
            solution = self._coupled_solve(host, right, time, dt, coefficients)
            if kept:
                kept, x = False, solution
                values, charge, evaluation, rows = state(x)
                continue
            settled = self._currents_settled(before, self._circuit_currents())
            port_load = None if self.circuit is None else jacobian @ solution - right
            current_norm, floor = residual(x, rows, port_load)
            trial = state(solution)
            jump = relative(trial[0], values, committed[0])
            change = max(jump, relative(trial[1], charge, committed[1]))
            if log is not None:
                log.add(stream, iteration + 1, change)
            if settled and (change <= self.tolerance or current_norm <= floor):
                outside = traps.outside(trial[1])
                if outside:   # no shorter step helps
                    raise RuntimeError(f'{self._label()}: step to t = {time:.6g} s: {outside}')
                return trial[0], traps.step(trial[1], trial[2])
            step, trial_x = 1.0, solution
            trial_norm, _ = residual(trial_x, trial[3], port_load)
            if kept is None:
                kept = jump > TRAP_JUMP or trial_norm > current_norm + floor
                if kept:
                    values, charge, evaluation, rows = state(x, self._past[0][7])
                    continue
            while trial_norm > (1.0 - RESIDUAL_DECREASE * step) * current_norm + floor and step > MIN_STEP:
                step *= 0.5
                self._line_search_steps += 1
                trial_x = x + step * (solution - x)
                trial = state(trial_x)
                trial_norm, _ = residual(trial_x, trial[3], port_load)
            if trial_norm > current_norm + floor:
                raise FieldNotConverged(f'{self._label()}: the residual line search of the charge traps found no '
                                        f'decrease in the step to t = {time:.6g} s (residual norm {current_norm:.3g} '
                                        f'-> {trial_norm:.3g})')
            x, (values, charge, evaluation, rows) = trial_x, trial
        raise FieldNotConverged(f'{self._label()}: the Newton solve of the charge traps did not converge in '
                                f'{self.max_iterations} iterations in the step to t = {time:.6g} s (last relative '
                                f'change {change:.3g})')

    def trap_field(self, name) -> np.ndarray:
        """Element values of a TRAP_FIELDS name at the latest state (0 without traps and before the start)."""
        if not self._started or not self._traps:
            return np.zeros(self.window.size)
        return self._traps.element_fields(self._trap_charge_now(), self._trap_state)[name]

    def _trap_scalars(self) -> dict:
        """Trapped charge of the whole device [C] and the largest share of filled or empty traps it uses."""
        charge = self._trap_charge_now()
        return dict(zip(TRAP_SCALARS, (self.total_scale * self._traps.total(charge), self._traps.used_share(charge))))

    def _trap_charge_now(self) -> np.ndarray:
        if self._trap_state is not None:
            return self._trap_state.charge
        return self._past[0][7] if self._past else self._traps.neutral(self._host)

    # --- surface compensation ----------------------------------------------------------------------------------
    def add_surface_leak(self, name, entities, time_constant) -> SurfaceLeak:
        """Charge from the surroundings cancels the unscreened (free + polarisation) charge on boundary entities with
        `time_constant` [s]: d sigma / dt = -(jump of eps0 eps E . n) / time_constant; not on electrodes."""
        if not (math.isfinite(time_constant) and time_constant > 0.0):
            raise ValueError(f"{self._label()} surface compensation '{name}': the time constant must be finite and > 0")
        if self._started:
            raise RuntimeError(f"{self._label()}: surface compensation '{name}' after the start of the run")
        leak = SurfaceLeak(name, self.boundary_dofs(entities), float(time_constant))
        self._leaks.append(leak)
        self._host_dirty = True
        return leak

    def _leak_matrix(self, capacitance, poles, ferro):
        """Rows C / time_constant at the free surface dofs of the surface compensations: (C phi)_i is the unscreened
        charge of dof i. None without."""
        if not self._leaks:
            return None
        from scipy import sparse
        for present, text in ((poles is not None, 'dielectric dispersion'), (ferro is not None, 'ferroelectric '
                              'hysteresis'), (self._field_laws is not None, 'field-dependent materials')):
            if present:
                raise NotImplementedError(f'{self._label()}: a surface compensation takes no {text} in the same '
                                          'physics')
        electrode = np.zeros(self.dofs.n_dofs, dtype=bool)
        for boundary in (*self.terminals, *self.grounds):
            electrode[boundary.dofs] = True
        rate = np.zeros(self.dofs.n_dofs)
        for leak in self._leaks:
            leak.active = leak.dofs[~electrode[leak.dofs]]
            if (rate[leak.active] > 0.0).any():
                raise ValueError(f"{self._label()}: surface compensation '{leak.name}' shares points of its surface "
                                 'with another one: give touching faces to one feature')
            rate[leak.active] = 1.0 / leak.time_constant
        return (sparse.diags(rate) @ capacitance).tocsr()

    def _ferro_evaluate(self, ferro, committed, values) -> tuple:
        """(P, dP / dE, trial FerroState) of the rows at a potential from the committed state; FieldNotConverged when
        the model needs too many sub-increments (the step is retaken shorter)."""
        try:
            return ferro.model.evaluate(committed, ferro.field(values))
        except FerroSubstepError as exc:
            raise FieldNotConverged(str(exc)) from None

    def _ferro_solve(self, host, operator, rhs, held, time, dt, scale, weight, weight_previous, coefficients) -> tuple:
        """(phi, (trial FerroState, P rate s P - H_P / dt)) of a step with ferroelectric hysteresis (module header):
        Newton on the reduced residual r(x) = A x - rhs - P^T (s b(P(phi)) - b(H_P) / dt)_free - the circuit ports'
        load, A = G + s C (the selected operator's matrix), from the committed phi (held values at `time`). Each
        iteration solves J x' = rhs + P^T (s b(P_k) - b(H_P) / dt)_free + s P^T K_chi P x_k (+ ports, through the
        circuit), J = A + s P^T K_chi P (K_chi of the rows' slopes: the committed state's upper slope first, then the
        last sub-increment's), on the kept tangent factor (CG on an earlier tangent's factor, else a new
        factorisation); converged when phi changes by <= tolerance relative to the larger of |phi| and the committed
        |phi_n| with the port currents settled, or when the iterate's residual is at its rounding floor; else a full
        step when it lowers the residual norm enough, halved down to MIN_STEP (the port load J x' - right-hand side of
        the solve frozen). FieldNotConverged when the line search or the loop fails."""
        ferro = host.ferro
        committed = self._past[0][3]
        if committed is None or committed.P.shape != (ferro.n_rows, self.dimensions):
            raise RuntimeError(f'{self._label()}: the committed state has no ferroelectric state of this layout '
                               '(restored from a run without / with other hysteretic elements)')
        history_P = weight * committed.P
        if weight_previous:
            history_P = history_P + weight_previous * self._past[1][3].P
        history_load = ferro.load(history_P) / dt
        free, reduction, matrix = host.free, host.reduction, operator.matrix

        def nonlinear(P):   # P^T (s b(P) - b(H_P) / dt)_free: the hysteretic charge moved to the right-hand side
            return reduction.restrict((scale * ferro.load(P) - history_load)[free])

        def residual(x, terms, port_load):   # (|r|, its rounding floor) at an iterate
            product = matrix @ x
            remainder = product - rhs - terms
            size = float(np.linalg.norm(product)) + float(np.linalg.norm(rhs)) + float(np.linalg.norm(terms))
            if port_load is not None:
                remainder -= port_load
                size += float(np.linalg.norm(port_load))
            return float(np.linalg.norm(remainder)), FIELD_ROUNDING * size

        def potential(x):
            full = held.copy()
            full[free] = reduction.prolong(x)
            return full

        x = reduction.masters(self.values[free])
        values = potential(x)
        # the change's scale: the iterate, or the committed phi_n where the step ends at phi ~ 0 (a drive zero: |d phi|
        # / |phi| stays ~1 at round-off there)
        committed_size = float(np.linalg.norm(self.values))
        P, _, _ = self._ferro_evaluate(ferro, committed, values)
        slope = ferro.model.upper_slope(committed)
        terms = nonlinear(P)
        log = active_log()
        stream = IterationStream(f'{self.name}/newton', self.name, 'solving one time step of the ferroelectric '
                                 'hysteresis', 'Newton with a residual line search',
                                 'relative change of the potential |d phi| / max(|phi|, |phi_n|)',
                                 tolerance=self.tolerance,
                                 solve_label='time step')
        change = math.inf
        for iteration in range(self.max_iterations):
            self._newton_iterations += 1
            tangent_free, _ = self._split_ferro.split(ferro.tangent(self.dofs, slope), free, host.fixed)
            tangent = reduction.reduce(tangent_free) * scale
            jacobian = pattern_sum([matrix, tangent])
            right = rhs + terms + tangent @ x
            self._tangent_revision += 1
            revision = ('ferro', host.revision, self._tangent_revision)
            self._active = _Operator(scale, jacobian, self._tangent_factor, revision)
            if self.circuit is not None:
                self.circuit.operator_changed(revision)
            before = self._circuit_currents()
            solution = self._coupled_solve(host, right, time, dt, coefficients)
            settled = self._currents_settled(before, self._circuit_currents())
            port_load = None if self.circuit is None else jacobian @ solution - right
            proposal = potential(solution)
            change = float(np.linalg.norm(proposal - values)) / max(float(np.linalg.norm(proposal)),
                                                                    float(np.linalg.norm(values)), committed_size,
                                                                    1e-300)
            if log is not None:
                log.add(stream, iteration + 1, change)
            candidate = self._ferro_evaluate(ferro, committed, proposal)
            if change <= self.tolerance and settled:
                return proposal, (candidate[2], scale * candidate[0] - history_P / dt)
            current_norm, floor = residual(x, terms, port_load)
            if current_norm <= floor and settled:   # solved to round-off (|phi| ~ 0 at a drive zero)
                return proposal, (candidate[2], scale * candidate[0] - history_P / dt)
            step = 1.0
            trial_x, trial_values = solution, proposal
            while True:
                trial_terms = nonlinear(candidate[0])
                trial_norm, _ = residual(trial_x, trial_terms, port_load)
                if trial_norm <= (1.0 - RESIDUAL_DECREASE * step) * current_norm + floor or step <= MIN_STEP:
                    break
                step *= 0.5
                self._line_search_steps += 1
                trial_x = x + step * (solution - x)
                trial_values = potential(trial_x)
                candidate = self._ferro_evaluate(ferro, committed, trial_values)
            if trial_norm > current_norm + floor:
                raise FieldNotConverged(f'{self._label()}: the residual line search of the step to t = {time:.6g} s '
                                        f'found no decrease down to step {MIN_STEP:g} (residual norm '
                                        f'{current_norm:.3g} -> {trial_norm:.3g})')
            x, values, terms = trial_x, trial_values, trial_terms
            slope = candidate[1]
        raise FieldNotConverged(f'{self._label()}: the ferroelectric Newton loop of the step to t = {time:.6g} s did '
                                f'not converge in {self.max_iterations} iterations (last relative change '
                                f'{change:.3g})')

    def _step_error(self, step, previous) -> float:
        """Local-error norm of an attempt (1 = on tolerance): the largest of phi at the free dofs, the dielectric
        dispersion's pole states (TransientPoles.error_states: potential-like, same weights) and the ferroelectric P
        (weights time_tolerance |P| + FERRO_ERROR_FRACTION ferro_ps per material point), each from the points after
        the restart point (bdf_local_error of the step's order; phi weights time_tolerance |phi| +
        ERROR_VOLTAGE_ATOL), with an external circuit also FieldCircuit.step_error (rtol = time_tolerance; the ports'
        'flux linkages' are the terminal potentials: flux_scales = the ports' voltage_scale, flux_atol =
        ERROR_VOLTAGE_ATOL)."""
        host = self._host
        free = host.free
        kept = self._past[:self._since_restart]
        times = [step.time] + [point[0] for point in kept]
        order = 1 if previous is None else 2
        values = [step.values[free]] + [point[1][free] for point in kept]
        error = bdf_local_error(order, times, values)
        norm = error_norm(error, values[0], values[1], rtol=self.time_tolerance, atol=ERROR_VOLTAGE_ATOL)
        if host.poles is not None:
            states = [step.poles] + [point[2] for point in kept]
            if any(state is None for state in states):
                raise RuntimeError(f'{self._label()}: a history point without pole states (dispersion added mid-run)')
            states = [host.poles.error_states(state) for state in states]
            error = bdf_local_error(order, times, states)
            norm = max(norm, error_norm(error, states[0], states[1], rtol=self.time_tolerance,
                                        atol=ERROR_VOLTAGE_ATOL))
        if host.ferro is not None:
            states = [None if step.ferro is None else step.ferro[0]] + [point[3] for point in kept]
            if any(state is None for state in states):
                raise RuntimeError(f'{self._label()}: a history point without ferroelectric state')
            polarisations = [state.P for state in states]
            error = bdf_local_error(order, times, polarisations)
            norm = max(norm, error_norm(error, polarisations[0], polarisations[1], rtol=self.time_tolerance,
                                        atol=FERRO_ERROR_FRACTION * host.ferro.model.ps))
        if step.traps is not None:   # ions may hide it from phi: a charge of its own
            states = [step.traps.charge] + [point[7] for point in kept]
            largest = max(float(np.abs(state).max(initial=0.0)) for state in states)
            if largest > 0.0:
                norm = max(norm, error_norm(bdf_local_error(order, times, states), states[0], states[1],
                                            rtol=self.time_tolerance, atol=TRAP_ERROR_FRACTION * largest))
        if self.circuit is not None:
            terminals = {terminal.name: terminal for terminal in self.terminals if terminal.drive == 'circuit'}
            flux_scales = np.array([self._unfolded_scale(terminals[name]) for name in self.circuit.system.port_names])
            norm = max(norm, self.circuit.step_error(rtol=self.time_tolerance, flux_scales=flux_scales,
                                                     flux_atol=ERROR_VOLTAGE_ATOL))
        return norm

    def _accept(self, step) -> tuple:
        """Accept an _attempt: commit the circuit (returns its switches flipped at the step end, () without a
        circuit), then terminal values, totals, energies and series at the step end (_finish)."""
        if step.law is not None:   # raises before anything is committed
            self._field_laws.check(step.law)
            self._field_laws.commit(self._host, step.law)
        flipped = () if self.circuit is None else self.circuit.commit()
        rate = step.scale * step.values - step.history / step.dt
        self.time = step.time
        self.n_steps += 1
        self.values = step.values
        self._rate = rate
        self._pole_state = step.poles
        work = None
        if step.ferro is not None:   # the trapezoid polarisation work of the step, from the committed state
            trial, self._ferro_rate = step.ferro
            work = self._host.ferro.work(self._ferro_state, trial)
            self._ferro_state = trial
            self._totals['hysteresis_energy'] += self.total_scale * work[0]
        self._seebeck_state = step.seebeck
        self._impressed_state = step.impressed
        self._trap_state = step.traps
        if step.traps is not None and not self._overfull_warned and self._traps.overfull(step.traps.charge):
            self._overfull_warned = True
            model_check_of(self.domain).warn(
                f'{self._label()}: at t = {self.time:.4g} s a place holds more charge than its traps can',
                'the rest counts as free carriers there: the field outside that layer is right, the voltage across it '
                '(of the order of a volt) is not. A higher trap_density takes the charge up', key='full traps')
        self._displacement_drift = None if step.drift is None else step.drift[1]
        pyro_rate = step.pyro[1]
        self._pyroelectric_rate = None if pyro_rate is None else pyro_rate.polarisation
        self._finish(step.time, step.values, rate, step.load, step.dt, step.poles, self._ferro_rate, step.seebeck,
                     None if step.drift is None else step.drift[0], None if pyro_rate is None else pyro_rate.load,
                     step.law, step.impressed, step.traps)
        if self._loss_energy is not None or self._peltier_flux is not None:
            self._accumulate_windows(step.values, step.dt, step.poles, step.seebeck)
        if self._loss_energy is not None and step.traps is not None:
            self._loss_energy[self._traps.elements] += step.dt * step.traps.joule
        if self._loss_energy is not None and work is not None:
            self._loss_energy[self._host.ferro.elements] += work[1]
        return flipped

    def _discard(self, step) -> None:
        """Drop an _attempt (rejected or retaken): the circuit's pending step, the terminals' circuit currents."""
        if self.circuit is not None:
            self.circuit.discard()
        self._release_step(step.currents)

    def _release_step(self, currents) -> None:
        self._lit_host(self.time)   # the fields of the committed state read its conductivity
        for terminal, current in zip(self.terminals, currents):
            terminal.circuit_current = current

    def _finish(self, time, values, rate, load, dt, poles=None, ferro_rate=None, seebeck=None, drift=None,
                pyro_load=None, law=None, impressed=None, traps=None) -> None:
        """Terminal / ground potentials and currents (reactions G phi - the Seebeck load + C rate + the poles' currents
        (polarisation: displacement, Drude: conduction) - b(dP/dt) of the ferroelectric minus the source share, x
        scale), the totals (joule_loss = scale (phi.(G phi - the Seebeck load) = int J_cond . E, + the Drude
        dissipation), dielectric_loss, electric_energy = scale (phi.C phi / 2 + the polarisation energy of the poles),
        kinetic_energy of the Drude carriers; hysteresis_energy is added by _accept) and the energies (dt None: the
        initial state, no step), one series point; fields marked for _publish. poles: the PoleState at `time` (None
        without dispersion); ferro_rate: the rows' dP/dt (None without hysteresis); seebeck: the step's _Seebeck (None
        without); drift: the load part of the step's _charge_drift (None without); pyro_load: d/dt int P . grad v of the
        pyroelectric polarisation (None without), its work phi . pyro_load part of the input power; law: the
        step's LawStep (None without field laws: their currents and stored energy, not in G and C); impressed: the
        step's ImpressedPoint (None without): its load leaves the conduction reactions, its work phi . load (-int J_i .
        E) is input power, joule_loss stays sigma E^2; traps: the step's TrapStep (None without): like a conduction and
        an impressed current. Model
        mirror planes (MirrorHost): a boundary's currents x its mirror_factor, the totals and the input power x
        window_mirror_factor (the input power from the drawn currents, so the energy balance is that of the drawn window
        times its images); the source and infinity currents stay drawn (scalars scale the latter)."""
        host = self._host
        scale = self.scale
        static = host.conduction @ values
        if seebeck is not None and seebeck.load is not None:   # J_cond = sigma (E - S grad T)
            static = static - seebeck.load
        if law is not None:
            static = static + law.conduction
        leaking = None
        if host.leak is not None:   # to the surroundings, no current of the crystal
            leaking = host.leak @ values
            static = static - leaking
        if traps is not None:
            static = static + traps.conduction
        conduction = static if impressed is None else static - impressed.load   # J_cond = sigma E + J_i
        if traps is not None:
            conduction = conduction - traps.load
        displacement = host.capacitance @ rate
        if law is not None and law.displacement is not None:
            displacement = displacement + law.displacement
        if ferro_rate is not None:
            displacement = displacement - host.ferro.load(ferro_rate)
        if drift is not None:   # d(C phi)/dt of the history's charges
            displacement = displacement - drift
        if pyro_load is not None:
            displacement = displacement - pyro_load
        pole_totals = (0.0, 0.0, 0.0, 0.0)
        if poles is not None:
            pole_displacement, pole_conduction, pole_totals = host.poles.reactions(poles)
            conduction = conduction + pole_conduction
            displacement = displacement + pole_displacement
        input_power = 0.0   # drawn window
        for boundary in (*self.terminals, *self.grounds):
            dofs = boundary.dofs
            unfolded = scale * boundary.mirror_factor
            boundary.conduction_current = unfolded * float(conduction[dofs].sum())
            boundary.displacement_current = unfolded * float(displacement[dofs].sum())
            share = 0.0 if load is None else unfolded * float(load[dofs].sum())
            boundary.current = boundary.conduction_current + boundary.displacement_current - share
        for terminal in self.terminals:
            terminal.voltage = float(values[terminal.dofs[0]])
            input_power += terminal.voltage * terminal.current / terminal.mirror_factor
        self._source_currents = []
        for source in self.sources:   # load None: a start at rest, nothing flows yet
            level = 0.0 if load is None else source.level(time)
            self._source_currents.append(level * source.region.drawn)
            if source.region.facets is not None:
                source.voltage = float(source.region.mean_potential(values))
                source.current = level * source.total
                source.power = source.voltage * source.current
        if self._infinite is not None:   # through the layer's held outer surface
            infinity = self._infinite_dofs
            share = 0.0 if load is None else float(load[infinity].sum())
            self._infinity_current = scale * float(conduction[infinity].sum() + displacement[infinity].sum() - share)
        self._peak_gross_current = max(self._peak_gross_current,
                                       float(sum(abs(current) for current in self._balance_currents())),
                                       # what dP/dt or J_i would drive through shorted electrodes: open ones carry
                                       # round-off
                                       *(0.5 * scale * float(np.abs(drive).sum()) for drive in (
                                           pyro_load, None if impressed is None else impressed.load,
                                           None if traps is None else traps.load)
                                         if drive is not None))
        if load is not None:
            input_power += scale * float(values @ load)
        if pyro_load is not None:   # - int E . dP/dt: the heating's work on the field
            input_power += scale * float(values @ pyro_load)
        if impressed is not None:   # - int E . J_i: the light's or the source's work on the field
            input_power += scale * float(values @ impressed.load)
        if traps is not None:
            input_power += scale * float(values @ traps.load)
        window = self.window_mirror_factor
        for leak in self._leaks:   # into the domain, whole device
            drawn = 0.0 if leaking is None else -scale * float(leaking[leak.active].sum())
            leak.drawn, leak.current = drawn, drawn * window
            leak.charge += 0.0 if dt is None else dt * leak.current
        if leaking is not None:
            input_power -= scale * float(values @ leaking)
        input_power *= window
        totals = self._totals
        pole_joule, dielectric, polarisation, kinetic = pole_totals
        whole = scale * window
        totals['joule_loss'] = whole * (float(values @ static) + pole_joule)
        totals['dielectric_loss'] = whole * dielectric
        stored = 0.0 if law is None else self._field_laws.energy()
        totals['electric_energy'] = whole * (0.5 * float(values @ (host.capacitance @ values)) + polarisation + stored)
        totals['kinetic_energy'] = whole * kinetic
        if dt is not None:
            totals['dissipated_energy'] += dt * (totals['joule_loss'] + totals['dielectric_loss'])
            totals['input_energy'] += dt * input_power
            totals['numerical_dissipation'] = (totals['input_energy'] - totals['dissipated_energy']
                                               - totals['hysteresis_energy']
                                               - (totals['electric_energy'] + totals['kinetic_energy']
                                                  - self._initial_energy))
        series = self._series
        point = {'times': time, 'joule_loss': totals['joule_loss'], 'electric_energy': totals['electric_energy']}
        if host.poles is not None:
            point['dielectric_loss'] = totals['dielectric_loss']
            point['kinetic_energy'] = totals['kinetic_energy']
        if host.ferro is not None:
            point['hysteresis_energy'] = totals['hysteresis_energy']
        for terminal in self.terminals:
            point.update({f'{terminal.name}_{key}': getattr(terminal, key) for key in TRANSIENT_TERMINAL_KEYS})
        for ground in self.grounds:
            point[f'{ground.name}_current'] = ground.current
        for source in self._boundary_sources():
            point.update({f'{source.name}_{key}': getattr(source, key) for key in TRANSIENT_SOURCE_KEYS})
        for leak in self._leaks:
            point.update({f'{leak.name}_{key}': getattr(leak, key) for key in TRANSIENT_LEAK_KEYS})
        if self._traps:
            point.update(self._trap_scalars())
        for layer in self.contact_layers:
            point.update({f'{layer.name}_{key}': value for key, value in
                          zip(TRANSIENT_FILM_SCALAR_KEYS, self.contact_layer_values(layer, values, rate))})
        point.update(self._shell_scalars(values))
        for name, value in point.items():
            series.setdefault(name, []).append(float(value))
        self._fields_dirty = True
        self._drop_space_charge()

    # --- internals: post-processing ------------------------------------------------------
    def _rules(self, dofs=None) -> ElementRuleCache:
        """The window elements' ElementRuleCache at the post-processing degree on the dof map `dofs` (None: the present
        one); the last one is kept (geometry once per dof map: contact layers replace the map at create, a moving mesh
        per displacement)."""
        dofs = self.dofs if dofs is None else dofs
        cache = self._rule_cache
        if cache is None or cache.dofs is not dofs or cache.elements is not self.elements:
            self._rule_cache = None   # freed before the new one
            cache = self._rule_cache = ElementRuleCache(dofs, self.elements, self._post_degree, self.dimensions,
                                                        self.axisymmetric)
        return cache

    def _publish(self) -> None:
        """Element means of V, E, J_cond = sigma E (- the Seebeck current sigma S grad T, + the Drude current -sigma
        grad u; sigma the strained tensor with a piezoresistive change), J_disp = d(eps0 eps_inf E)/dt (the step's
        rate; + the polarisation current dP/dt of the poles and of the ferroelectric), J, P (ferroelectric) and the
        densities q_joule = E . sigma E (+ the poles' dielectric and Drude losses; with a Seebeck current J_cond . E: -
        sigma S grad T . E; + the current shells' and contact layers' loss in the elements beside them), w_e = eps0
        eps_inf |E|^2 / 2 (+ the polarisation energy) at the latest accepted state (all but V 0 in an infinite-element
        layer and beyond it); float32 state copies. Only when a sub-step was accepted since the last call: on the first
        field read after it (state, fem_field, displacement_fields, element probes, solution_state), not per step."""
        if not self._fields_dirty:
            return
        host = self._host
        off = self._layer_elements()
        n_elements, d = self.window.size, self.dimensions
        seebeck = self._seebeck_state
        seebeck_flux = None if seebeck is None else seebeck.flux
        values = {name: np.zeros(n_elements) for name in ('V', 'q_joule', 'w_e')}
        means = {name: np.zeros((n_elements, d)) for name in ('E', 'J_cond', 'J_disp', 'P')}
        rules = self._rules()
        for start in range(0, self.elements.size, POST_CHUNK):
            chunk = self.elements[start:start + POST_CHUNK]
            ((potential, gradient), (_, rate_gradient)), weights = rules.values((self.values, self._rate),
                                                                                slice(start, start + POST_CHUNK))
            volume = weights.sum(axis=1)
            permittivity = host.permittivity[chunk]
            if off is not None:   # stretched coordinates: no physical field there (the totals G, C include it)
                outside = off[chunk][:, None, None]
                gradient = np.where(outside, 0.0, gradient)
                rate_gradient = np.where(outside, 0.0, rate_gradient)
            field = -np.einsum('mqc,mq->mc', gradient, weights) / volume[:, None]
            means['E'][chunk] = field
            current = host.conduction_current(chunk, field)
            joule = host.conduction_density(chunk, gradient, weights) / volume
            if seebeck_flux is not None:   # J_cond = sigma (E - S grad T); J_cond . E (0 in the layer: refused there)
                flux, power = self._seebeck_means(seebeck_flux[chunk], rules, gradient, -field, weights, volume)
                current = current - flux
                joule = joule + power
            means['J_cond'][chunk] = current
            means['J_disp'][chunk] = -permittivity * np.einsum('mqc,mq->mc', rate_gradient, weights) / volume[:, None]
            values['V'][chunk] = np.einsum('mq,mq->m', potential, weights) / volume
            values['q_joule'][chunk] = joule
            values['w_e'][chunk] = 0.5 * np.einsum('mqc,mc,mq->m', gradient * gradient, permittivity, weights) / volume
        laws = self._field_laws
        if laws is not None and laws.energy_density is not None:   # eps_dc(|E|): its rate and energy, not eps E^2 / 2
            means['J_disp'][laws.permittivity_elements()] = laws.displacement_density()
            values['w_e'][laws.permittivity_elements()] = laws.energy_density
        if host.poles is not None and self._pole_state is not None:   # (never in the infinite-element layer)
            for kind, chunk, current, loss, stored in host.poles.element_terms(self._pole_state, self._post_degree):
                means['J_cond' if kind == 'drude' else 'J_disp'][chunk] += current
                values['q_joule'][chunk] += loss
                if stored is not None:
                    values['w_e'][chunk] += stored
        if host.ferro is not None and self._ferro_state is not None:   # P and its current dP/dt (element means)
            ferro = host.ferro
            means['P'][ferro.elements] = ferro.element_means(self._ferro_state.P)
            means['J_disp'][ferro.elements] += ferro.element_means(self._ferro_rate)
        if self._displacement_drift is not None:   # a permittivity or geometry change since the history points
            means['J_disp'] -= self._displacement_drift
        if self._pyroelectric_rate is not None:   # p d(dT)/dt
            means['J_disp'] += self._pyroelectric_rate
        if self._impressed_state is not None:   # J_0 + b I
            means['J_cond'] += self._impressed_state.current
        traps = self._trap_state
        if traps is not None:
            means['J_cond'][self._traps.elements] += traps.current
            values['q_joule'][self._traps.elements] += traps.joule
        shell_heat = self._shell_heat(self.values)   # current shells: their loss in the elements beside them
        if shell_heat is not None:
            values['q_joule'] += shell_heat
        film_heat = self._film_heat(self.values)   # contact layers: half of each facet's loss to either side
        if film_heat is not None:
            values['q_joule'] += film_heat
        means['J'] = means['J_cond'] + means['J_disp']
        for name, mean in means.items():
            for axis, label in enumerate('xyz'[:d]):
                values[f'{name}_{label}'] = np.ascontiguousarray(mean[:, axis])
            values[f'{name}_abs'] = np.sqrt(np.sum(mean * mean, axis=1))
        self._element_values = values
        xp = self.xp
        for name in self._field_names:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)
        if laws is not None:
            laws.store()
        self._fields_dirty = False

    @staticmethod
    def _seebeck_means(flux, rules, gradient, mean_gradient, weights, volume) -> tuple:
        """Element means (sigma S grad T (m, d), sigma S grad T . grad phi (m,)) of a chunk's Seebeck current density:
        per element, or per corner on the rule points of grad phi (m, q, d)."""
        if flux.ndim == 2:
            return flux, np.einsum('mc,mc->m', flux, mean_gradient)
        points = np.einsum('qk,mkc->mqc', rules.corners, flux)
        return (np.einsum('mqc,mq->mc', points, weights) / volume[:, None],
                np.einsum('mqc,mqc,mq->m', points, gradient, weights) / volume)

    def _accumulate_windows(self, values, dt, poles=None, seebeck=None) -> None:
        """The heat ports' windows at an accepted potential over dt, one grad phi pass (the post-processing rule: exact
        for affine elements) over the window elements with sigma > 0 outside the infinite-element layer (kept per host
        revision): the loss window (when enabled) adds dt x the element means of J_cond . E = grad phi . sigma grad phi
        (+ sigma S grad T . grad phi with a Seebeck current), the poles' dielectric and Drude loss densities of the
        accepted state `poles`, the current shells' loss beside them (shells.ShellHost._shell_heat) and the contact
        layers' film loss (half to each element beside a film facet: ContactLayerHost._film_heat); the Peltier
        window (when enabled) adds dt x S J_cond of the element-mean gradient, or on quadratic elements of grad phi at
        the element corners, J_cond = -sigma grad phi - sigma S grad T (seebeck: the step's _Seebeck; S 0 without
        one)."""
        host = self._host
        if self._loss_elements is None:
            keep = self.window & (host.sigma > 0.0).any(axis=1)
            if self._field_laws is not None:   # a law can conduct nothing at the time this list is made
                keep[self._field_laws.conduction_elements()] = True
            off = self._layer_elements()
            if off is not None:
                keep &= ~off
            self._loss_elements = np.flatnonzero(keep)
            self._loss_rows = np.searchsorted(self.elements, self._loss_elements)   # a subset of the window
        elements = self._loss_elements
        rules = self._rules()
        energy = self._loss_energy
        peltier = self._peltier_flux if seebeck is not None else None   # S 0 everywhere: nothing to add
        flux = None if seebeck is None else seebeck.flux
        impressed = self._impressed_state
        # grad phi of a quadratic phi at the corners from its values at the rule points: linear in an element
        to_corners = (np.linalg.pinv(rules.corners) if peltier is not None and peltier.ndim == 3 else None)
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            ((_, gradient),), weights = rules.values((values,), self._loss_rows[start:start + POST_CHUNK])
            volume = weights.sum(axis=1)
            mean_gradient = None
            if flux is not None or peltier is not None:
                mean_gradient = np.einsum('mqc,mq->mc', gradient, weights) / volume[:, None]
            if energy is not None:
                density = host.conduction_density(chunk, gradient, weights) / volume
                if flux is not None:
                    density += self._seebeck_means(flux[chunk], rules, gradient, mean_gradient, weights, volume)[1]
                energy[chunk] += dt * density
            if peltier is not None:
                corners = to_corners is not None
                current = -host.conduction_current(
                    chunk, np.einsum('kq,mqc->mkc', to_corners, gradient) if corners else mean_gradient)
                if flux is not None:
                    drive = flux[chunk]
                    if corners:   # a drive per element: the same at every corner
                        current -= drive if drive.ndim == 3 else drive[:, None]
                    else:
                        current -= self._seebeck_means(drive, rules, gradient, mean_gradient, weights, volume)[0]
                if impressed is not None:   # the carriers of J_i hold their Peltier heat too
                    drive = impressed.current[chunk]
                    current += drive[:, None] if corners else drive
                coefficient = seebeck.seebeck[chunk].reshape(-1, *(1,) * (current.ndim - 1))
                peltier[chunk] += dt * coefficient * current
        if energy is not None:
            if poles is not None:
                for _, chunk, _, loss, _ in host.poles.element_terms(poles, self._post_degree, fields=False):
                    energy[chunk] += dt * loss
            shell_heat = self._shell_heat(values)
            if shell_heat is not None:
                energy += dt * shell_heat
            film_heat = self._film_heat(values)
            if film_heat is not None:
                energy += dt * film_heat
            self._loss_time += dt
        if self._peltier_flux is not None:
            self._peltier_time += dt

    def _gradient_load(self, vector, elements=None) -> np.ndarray:
        """int grad phi_i . g (n_dofs,) of g (n_elements, d) constant per element, or (n_elements, d + 1, d) linear in
        each, its values at the corners (x r axisymmetric, per radian), over `elements` (indices; None: those where g
        is not 0; needed for the latter)."""
        if vector.ndim == 3:
            return flux_load(self.dofs, vector, elements, self._post_degree, self.axisymmetric)
        if elements is None:
            elements = np.flatnonzero(vector.any(axis=1))
        if self.dimensions == 3:
            return assemble_lagrange_gradient_load_3d(self.dofs, vector, elements=elements)
        integrals = element_gradient_integrals(self.dofs, self._post_degree, self.axisymmetric)   # cached per map
        return scatter_local(self.dofs.n_dofs, self.dofs.element_dofs[elements],
                             np.einsum('mnc,mc->mn', integrals[elements], vector[elements]))

    def _seebeck_drive(self, host):
        """The _Seebeck terms of the transferred grad T and the seebeck array on this host (kept until a transfer, an S
        change or a host rebuild marks them stale); None without a seebeck array or where S is 0 everywhere. Raises
        on non-finite values, on S != 0 in a Drude conductor (its conduction is the carriers' pole term) and on a
        Seebeck current inside the infinite-element layer (not mapped)."""
        if not self._seebeck_stale:
            return self._seebeck
        self._seebeck = None
        self._seebeck_stale = False
        materials = self.domain.materials
        if SEEBECK_ARRAY not in materials.property_names():
            return None
        seebeck = self._host_material(SEEBECK_ARRAY)
        window = self.window
        if not np.isfinite(seebeck[window]).all():
            raise ValueError(f'{self._label()}: the seebeck coefficient is not finite in some window element')
        seebeck = np.where(window, seebeck, 0.0)
        if not seebeck.any():
            return None
        if host.drude is not None and (host.drude & (seebeck != 0.0)).any():
            raise ValueError(f"{self._label()}: seebeck is set in a Drude conductor (drude_tau): its conduction is the "
                             "carriers' relaxation term, which has no Seebeck form; drop drude_tau or seebeck there")
        flux = load = None
        gradient = self._temperature_gradient
        if gradient is not None:
            drive = seebeck.reshape(-1, *(1,) * (gradient.ndim - 1)) * gradient
            if not np.isfinite(drive).all():
                raise ValueError(f'{self._label()}: the Seebeck drive S grad T is not finite (a non-finite '
                                 'temperature gradient or seebeck)')
            flux = host.conduction_current(slice(None), drive)
            elements = np.flatnonzero(flux.any(axis=tuple(range(1, flux.ndim))))
            if elements.size:
                off = self._layer_elements()
                laws = self._field_laws
                if laws is not None and flux[laws.conduction_elements()].any():
                    raise NotImplementedError(f'{self._label()}: a Seebeck current in a material whose conductivity '
                                              f'depends on the field ({laws.names}) is not solved for')
                if off is not None and off[elements].any():
                    raise NotImplementedError(f'{self._label()}: a Seebeck current inside the infinite-element layer '
                                              'is not mapped (keep thermoelectric materials in the modelled region)')
                load = -self._gradient_load(flux, elements)
            else:
                flux = None
        self._seebeck = _Seebeck(seebeck, flux, load)
        return self._seebeck

    def _point_potential(self, element, reference) -> float:
        if self.dimensions == 3:
            potential, _ = evaluate_lagrange_3d(self.dofs, self.values, np.array([element]), reference[None, :])
            return float(potential[0])
        potential, _ = lagrange_at(self.dofs, self.values, np.array([element]), reference[None, None, :])
        return float(potential[0, 0])

    def _record_probes(self, time) -> None:
        if any(probe.field_component != 'V' for probe, _, _ in self.probes):   # element means: published here
            self._publish()
        for probe, element, reference in self.probes:
            component = probe.field_component
            value = (self._point_potential(element, reference) if component == 'V'
                     else self._element_values[component][element])
            probe.record_value(np.float32(value), time, True)


# --- estimates for the definition (counted from the allocations above) ------------------------------------------------
def kept_factor_count(time_scheme='backward_euler', adaptive=False, breakpoints=False, initial='rest',
                      factor_cache=FACTOR_CACHE_SIZE, hysteresis=False) -> int:
    """Host LDL^T factors (real float64) alive at once: the time_step operators (1 backward Euler, 2 BDF2: the restart
    steps are backward Euler) plus, with drive / circuit breakpoints or adaptive steps, the landing / adapted ones
    (up to the cache) and the stationary start's; at most factor_cache. With ferroelectric hysteresis only the Newton
    tangent's factor (the kept operators lend their matrices, never factorised) and the stationary start's."""
    if hysteresis:
        return 1 + int(initial == 'stationary')
    needed = (1 if time_scheme == 'backward_euler' else 2) + int(initial == 'stationary')
    if breakpoints or adaptive:
        needed = factor_cache
    return max(1, min(int(factor_cache), needed))


def transient_memory_items(n_dofs, n_elements, entries, local, dimensions, *, time_scheme='backward_euler',
                           adaptive=False, factors=1, circuit_ports=0, n_records=0, n_terminals=0,
                           n_grounds=0, n_boundary_currents=0, n_films=0, n_shells=0, periodic=False,
                           loss_window=False, pole_dofs=0, pole_entries=0, pole_term_rows=0, ferro_elements=0,
                           ferro_vector=False, seebeck=False, peltier_window=False, strained=False, axisymmetric=False,
                           changing_permittivity=False, pyroelectric_points=0) -> dict:
    """{'host_items': ((label, bytes), ...), 'device_items': (...)} of PotentialTransientFEMPhysics besides its factors
    (the definition books `factors` = kept_factor_count host LDL^T factors of the n_dofs-ish reduced system, value
    bytes 8): G and C (full, free blocks, reduced) and one summed operator per factor (float64 CSR, `entries` stored
    entries of the full stiffness), the assembly's element blocks (local x local per element), dof maps and the dof
    vectors (phi history points, held values, rhs, rate, reactions, loads), element results and materials, the
    post-processing's ElementRuleCache (rule_cache_bytes; axisymmetric: one rule degree more), one post-processing
    chunk, the circuit's port responses (RESPONSE_CACHE_SIZE operators x ports, float64), the series
    (n_records accepted sub-steps x (times, 2 totals (4 with dispersion), 4 per terminal, 1 per ground, 3 per boundary
    current density, 3 per contact layer, 2 per current shell) Python floats), the periodic ties (PeriodicConstraints
    pair ids and root maps, int64; the tied terminals' share is small), the heat coupling's loss window (float64 per
    element and the conducting element ids), the dielectric dispersion's pole dofs (pole_dofs; pole_entries stored
    entries of their block-diagonal stiffness, pole_term_rows = sum over the terms of element rows x local:
    dispersion_transient.pole_memory_items), the ferroelectric term over ferro_elements hysteretic elements (one
    material point per linear element, QUADRATIC_ROWS per quadratic one: ferroelectric.ferro_memory_items, ferro_vector
    for ferroelectric_model 'vector'; its tangent factor is one of `factors`), the
    Seebeck terms of a heat_currents_seebeck target (seebeck: the host grad T copy, S and its masked copy, sigma S grad
    T per element, the load per dof, 2D the cached int grad phi rows (local x 2) of element_gradient_integrals), the
    Peltier window of a currents_heat_peltier source (d float64 per element) and the strained conductivity tensor of a
    solid_currents_piezoresistive target (d x d float64 per element, kept with the host; the resistivity_change slot,
    transform and assembly temporaries: definition.piezoresistive_memory) and the history points' charge defects of a
    permittivity changing during the run (changing_permittivity: per point one value per dof, d per element) and the
    pyroelectric polarisations (pyroelectric_points kept points of that size: definition_pyroelectric.
    pyroelectric_point_count, and the coefficient and temperature change per element); device:
    the float32 element state (the coupling buffers and the seebeck / pi arrays are the model's transfer and material
    arrays)."""
    n_fields = len(transient_field_names(dimensions))
    past = (2 if time_scheme == 'bdf2' else 1) + int(adaptive)
    host = [('host matrices (float64 CSR: G and C, their free blocks and reductions, one operator per factor)',
             (6 + int(factors)) * FLOAT64_CSR_ENTRY_BYTES * float(entries)),
            ('element blocks of the assembly (float64)', FLOAT64_BYTES * float(local * local) * float(n_elements)),
            ('dof maps and dof vectors (potential history, held values, rhs, rate, reactions, loads)',
             INT64_BYTES * float(local) * float(n_elements) + (8 + past) * FLOAT64_BYTES * float(n_dofs)),
            ('element results and materials (host float64)',
             (n_fields + 4 * dimensions) * FLOAT64_BYTES * float(n_elements)),
            ('element geometry and rule weights of the post-processing (ElementRuleCache, float64)',
             float(rule_cache_bytes(n_elements, dimensions, 2 if local in (6, 10) else 1, axisymmetric))),
            ('rule-point values of one post-processing chunk (float64)',
             2 * (2 + dimensions) * 15 * FLOAT64_BYTES * float(min(n_elements, POST_CHUNK)))]
    if circuit_ports:
        host.append(('external circuit port responses (float64)',
                     response_cache_bytes(n_dofs, circuit_ports, value_bytes=8, entries=RESPONSE_CACHE_SIZE)))
    if periodic:
        host.append(('periodic ties (pair ids, root maps; host int64)', 4 * INT64_BYTES * float(n_dofs)))
    if loss_window:
        host.append(('Joule loss window of the heat coupling (float64, element ids and cache rows per element)',
                     (FLOAT64_BYTES + 2 * INT64_BYTES) * float(n_elements)))
    host.extend(pole_memory_items(pole_dofs, pole_entries, pole_term_rows, past + 1, entries))
    rows = float(ferro_elements) * (QUADRATIC_ROWS[dimensions] if local in (6, 10) else 1)
    if ferro_elements:
        host.extend(ferro_memory_items(rows, ferro_elements, local, dimensions, entries, past, vector=ferro_vector))
    corners = dimensions + 1 if local in (6, 10) else 1   # quadratic: grad T and S J at the element corners
    if seebeck:
        host.append(('Seebeck terms (grad T, S, sigma S grad T; host float64 per element, the load per dof)',
                     FLOAT64_BYTES * ((2 * corners * dimensions + 2 + (2 * local if dimensions == 2 else 0))
                                      * float(n_elements) + float(n_dofs))))
    if peltier_window:
        host.append(('Peltier S J window of the heat coupling (float64 per axis and element)',
                     corners * dimensions * FLOAT64_BYTES * float(n_elements)))
    if strained:
        host.append(('piezoresistive conductivity tensor of the operator (host float64, d x d per element)',
                     dimensions * dimensions * FLOAT64_BYTES * float(n_elements)))
    if changing_permittivity:
        host.append(("history points' charge defects (changing permittivity; float64)",
                     (past + 1) * FLOAT64_BYTES * (float(n_dofs) + dimensions * float(n_elements))))
    if pyroelectric_points:
        host.append(('pyroelectric polarisations and their loads (ramp ends, features, history; float64)',
                     FLOAT64_BYTES * (pyroelectric_points * (float(n_dofs) + dimensions * float(n_elements))
                                      + (dimensions + 2) * float(n_elements))))
    if adaptive and (pole_dofs or ferro_elements):   # _step_error: the judged states of past + 1 points + 3 work
        host.append(('adaptive local error of the pole states (q, Lorentz r: up to 2 per pole dof) and P (float64)',
                     (past + 4) * FLOAT64_BYTES * (2.0 * float(pole_dofs) + dimensions * rows)))
    if n_records:
        host.append(('terminal and total series (Python floats)',
                     SERIES_VALUE_BYTES * float(n_records)
                     * (3 + 2 * int(pole_dofs > 0) + int(ferro_elements > 0) + 4 * n_terminals + n_grounds
                        + 3 * n_boundary_currents + 3 * n_films + 2 * n_shells)))
    device = ((f'element fields ({n_fields} x float32)', n_fields * FLOAT32_BYTES * float(n_elements)),)
    return {'host_items': tuple(host), 'device_items': device}


def transient_solve_counts(n_steps, *, time_scheme='backward_euler', breakpoints=0, initial='rest',
                           circuit_ports=0) -> dict:
    """Machine-independent work of a non-adaptive run of n_steps time_step steps with `breakpoints` drive / circuit
    breakpoints inside it: 'solves' (one per step, + 1 per breakpoint for the even split before it, + 1 for a
    stationary start, + circuit_ports port-column solves per operator, the stationary start's G included: its coupled
    operating point), 'factorizations' (one per distinct operator:
    the time_step ones (backward Euler; BDF2 adds its ratio-1 operator), 2 per breakpoint (the split and landing steps'
    unequal dt), 1 for a stationary start). Adaptive runs take as many steps as the error allows: n_steps is then a
    guess (time_step steps)."""
    operators = (1 if time_scheme == 'backward_euler' else 2) + 2 * int(breakpoints) + int(initial == 'stationary')
    solves = int(n_steps) + int(breakpoints) + int(initial == 'stationary') + int(circuit_ports) * operators
    return {'solves': solves, 'factorizations': operators}
