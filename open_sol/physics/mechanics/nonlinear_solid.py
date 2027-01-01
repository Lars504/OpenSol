"""Nonlinear 2D solid on triangle meshes (type nonlinear_solid, definition_nonlinear_solid.py): vector Lagrange P1 / P2,
planar plane strain or axisymmetric (r, z), a material law per element group (constitutive.py: linear elastic,
compressible neo-Hookean, Mooney-Rivlin, J2 plasticity with isotropic + kinematic hardening, Norton / Garofalo creep,
Anand viscoplasticity, Chaboche plasticity, viscoelasticity with temperature shift and cure; material_points.py: the
groups, thermal strain, temperature-dependent constants), total-Lagrangian Newton on one fixed
tangent pattern (fem.finite_strain) with recursive step halving, contact with rigid planes and circles (contact.py) and
between deformable boundaries (contact_pair.py, mortar; self_contact.py), with Coulomb friction, and time integration:
quasi-static (history and creep advance with t) or implicit dynamics with the consistent mass and Rayleigh damping by Newmark
(average acceleration) or generalised-alpha (Chung-Hulbert, rho_infinity). Host numpy assembly; tangents factorised by
the 'linear' sparse_direct runtime through system_fem.ElasticFEMSystem (holds, free set, rigid-motion check,
reactions)."""
# Stationary: the loads, prescribed displacements and plane motions at t are ramped over load_steps increments (load
# factor s = k / load_steps; creep inactive: dt = 0; viscoelastic: relaxed, LawStep.relaxed). time_dependent: one step
# per runner step [t, t + dt] (t + dt values of every time function: an implicit step needs its end loads; features hand
# callables of t, not follow_time setters).
# Dynamics (generalised-alpha, Newmark: alpha_m = alpha_f = 0, gamma 1/2, beta 1/4): unknown u1, a1 and v1 by the
# Newmark relations, R = M a_(1-am) + C v_(1-af) + (1 - af)(f_int - f_c)(u1) + af (f_int - f_c)_0 - [(1 - af) f_ext1
# + af f_ext0], J = (1 - am) / (beta dt^2) M + (1 - af) gamma / (beta dt) C + (1 - af)(K_T + K_c); C = alpha_M M +
# beta_K K0 with K0 the model's tangent at the reference state; a0 from M_ff a0 = (f_ext - f_int + f_c)_f at the first
# step (held dofs start at rest). Convergence: |R_f| <= tolerance x max(|f_int|, |f_ext|, |f_c|, |f_th|, |inertia|, |R_f
# of the solve's first iteration|), the forces over all dofs (reactions give the scale of displacement-driven loads);
# the first residual keeps the scale when every force vanishes at the solution (a body moved rigidly by its holds before
# it touches anything: f_int is round-off, and so would the target be). Or the last update moved no dof by more than
# ROUND_OFF_STEP x the largest node coordinate: the residual sits at its round-off floor (stiff contact: penalty x
# coordinate x machine epsilon per node; a contact round starting at a converged state with one node just touching), so
# no iteration can lower it; an update that small is round-off of the coordinates, not a loose criterion. Line
# search: R is the gradient of a potential (symmetric tangents: frozen friction bounds, multipliers fixed within a
# solve), phi'(alpha) = R(u + alpha du) . du along an update du; when du descends (phi'(0) < 0) and the full update
# overshoots the minimum (phi'(1) > LINE_SEARCH_CURVATURE |phi'(0)|), the step is bisected on the sign of phi' until
# |phi'| <= LINE_SEARCH_CURVATURE |phi'(0)| (at most LINE_SEARCH_BISECTIONS times); the next Newton step starts there.
# The potential then falls at every step, so Newton cannot cycle: without it a frozen-bound friction solve cycled
# between two states forever (a node slipping one way gets no tangential stiffness, the full step carries it past the
# narrow stick band, eps_T x band = mu pbar, to slip the other way; |R| alone falls on one of the two steps). A
# pressure that follows the surface (pressure_load.py, run as a contact) has no potential where the rim of its surface
# is free: the search then only bounds R . du along the step.
# Start of a step with inertia: the predicted displacement u0 + dt v0 + dt^2 / 2 a0, one iteration ahead where the
# motion is resolved. After a shock the smallest elements ring in modes with omega dt >> 1, whose a0 = -omega^2 u is
# not resolved: dt^2 / 2 a0 is then many times their size and turns them inside out, at every halving until dt < 1 /
# omega. Newton from u0 finds the same step without trouble, so the prediction is dropped where its residual is above
# that at u0 (or has none, or the contact search at it finds surfaces thrown across each other).
# beta_K K0 is a damping of the undeformed shape: it brakes bodies that turn far, measured by turning_loss.py.
# Reactions: the end-of-step residual at the held dofs (inertia and damping included).
# Contacts follow the protocol of contact.py: rounds of Newton solves (Uzawa updates, frozen friction bounds) run while
# any contact needs_rounds; every increment starts by refresh_candidates at its predicted displacement (a changed
# candidate set rebuilds the pattern, and the elastic stiffness and dynamic mass / damping data with it, never
# mid-Newton); a stale search inside Newton (contact.ContactSearchStale) cuts the increment like a Newton failure.
# linear_elastic everywhere, constant C: K is assembled once per pattern (_elastic), f_int = K u - f_th, tangent K +
# contact blocks, so an iteration does no element work; the point strains and stresses are evaluated by _commit. f_th =
# int G^T C alpha dT dV (MaterialStep.thermal_force) is assembled once per increment and leaves the Jacobian alone, so
# the kept K and the 3D factor reuse hold with thermal strain. Any other law: evaluated at every point per iteration.
# Temperature: dT per element above the stress-free state (material_points.TemperatureInput: temperature_change features
# + the coupled slot temperature_rise). Stationary: ramped with the load factor; the slot changed after a solve (a
# coupling iteration) -> the next solve starts again from the reference state, so the result depends on the last
# temperature alone. time_dependent: features at the time of each increment, the slot linearly from its last step's
# value; the slot swelling_strain (an isotropic free strain added to alpha dT) likewise. A coupled solid steps before
# the transfer of the same tick, so its temperature is that of the heat physics one step earlier (first order in dt).
# The start temperature is there before the first step: dynamics start from a state that holds it (a0 has its thermal
# force), quasi_static goes from the stress-free state to it over the first step.
# End of a quasi_static run (_solve_last_step, called by coupling.StrainTerm): the last step [t0, t1] is taken again
# from the state at its start (displacement, history, contacts, interfaces), so nothing of it counts twice, up to the
# final temperature T2. Its first half goes to the temperature T1 where the step first ended, its second half from T1
# to T2, by the ordinary increments:
#   - one increment straight to T2 would skip a turn of the temperature at T1; plasticity, friction and the damage of an
#     interface depend on the path (yield at the peak of a cycle, slip there), so T1 must be passed;
#   - a further increment of zero duration after the lagged step would leave its stress unrelaxed: no creep, no
#     relaxation of viscoelastic branches, no cure, and a cohesive interface without its viscosity. The halves add up to
#     dt, so rate-dependent laws see the time of the step once; a law without rate sees T1 and T2 either way.
# Loads, prescribed displacements and obstacles are those of the ends of the halves. The total work and the time of the
# solid stay cumulative, so the heat of inelastic work of the step is not handed over again (coupling
# solid_heat_inelastic_work: a window of zero length transfers nothing). Holds for every law, contact and interface; the
# other steps of the run keep their lag, and so do all steps with inertia: a repeat would change the momentum the
# earlier samples show.
import math
from bisect import bisect_left, bisect_right
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver, quasi_static_step
from ...fem.dofs import lagrange_dofs
from ...fem.elasticity import COMPONENTS, assemble_edge_traction
from ...fem.finite_strain import FiniteStrainAssembler
from ...fem.renderer import FEMFieldRenderer
from . import constitutive
from .anisotropic_elasticity import plane_elasticity
from .axial_strain import AxialStrain
from .material_points import ROTATION_LIMIT, MaterialGroup, MaterialPoints, TemperatureInput
from .fatigue import FATIGUE_FIELDS, fatigue_field, record_fatigue
from .final_temperature import FinalTemperature
from .materials import EXPANSION_ARRAYS, STIFFNESS_TENSOR_ARRAYS
from .contact import CONTACT_TOLERANCE, ContactCrowded, ContactSearchStale, RigidPlaneContact
from .contact_pair import MortarContactPair
from .continued_solid import ContinuedSolid, SnapAhead
from .nonlinear_state import INITIAL_STATES, INITIAL_VALUES, STATIC_EQUILIBRIUM, NonlinearState
from .reaction_history import record_reactions
from .self_contact import SelfContact
from .snap_through import NotConverged as _NotConverged
from .snap_through import SnapThrough
from .interface_solids import NonlinearSurfaceTerms
from .plate_shell_dynamics import checked_rayleigh, validated_check
from .pressure_load import NonlinearPressureLoads
from .safety import (SAFETY_FIELDS, UTILISATION, checked_fields, element_utilisation, point_stress_samples,
                     require_solution, shown_field)
from .load_path import checked_scales
from .solid_load_path import SolidLoadPath
from .solid_outlines import NonlinearSolidOutlines
from .stress_measures import (PRINCIPAL_DIRECTIONS, STRESS_COMPONENTS_2D, STRESS_MEASURES_2D, measure_field,
                              measure_field_infos, plane_measure)
from .solver import GENERALIZED_PLANE_STRAIN, PLANE_STRAIN
from .system_fem import ElasticFEMSystem
from .turning_loss import REPORTED_SHARE, TurningLoss

DISCRETIZATIONS = {'quadratic': 2, 'linear': 1}
GEOMETRIES = ('planar', 'axisymmetric')
TIME_INTEGRATIONS = ('quasi_static', 'newmark', 'generalized_alpha')
DYNAMIC_INTEGRATIONS = ('newmark', 'generalized_alpha')
OUT_OF_PLANE_CONDITIONS = (PLANE_STRAIN, GENERALIZED_PLANE_STRAIN)
_AXIS_TOLERANCE = 1e-9   # x_lo within this fraction of the window size of r = 0: the axis (u_r held)
CORNER_MARGIN = 1e-6     # share of a step: a corner in time this close to its end is taken as the end
ROUND_OFF_STEP = 1e-14   # Newton update / largest node coordinate below which the residual is at round-off (header)
LINE_SEARCH_BISECTIONS = 8     # bisections of a Newton update that overshoots the potential's minimum (header)
KNOWN_SNAP_ITERATIONS = 10     # Newton iterations at most in a step taken back whose snap is known (continued_solid.py)
LINE_SEARCH_CURVATURE = 0.5    # |phi'(alpha)| / |phi'(0)| at which a line-search point is kept (header)
SOURCE_SLOTS = ('temperature_rise', 'swelling_strain')

# parities: the even mirror of the displacement on a model mirror plane and across the axis (core.mirror), shear xy as
# axial_z
FIELD_INFOS = {info.name: info for info in (
    FieldInfo('u_abs', 'Displacement magnitude', unit='m', primary=True),
    FieldInfo('u_x', 'Displacement x', unit='m', signed=True, cmap='RdBu_r', parity='polar_x'),
    FieldInfo('u_y', 'Displacement y', unit='m', signed=True, cmap='RdBu_r', parity='polar_y'),
    FieldInfo('v_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_x'),
    FieldInfo('v_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_y'),
    FieldInfo('stress_xx', 'Cauchy stress xx', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('stress_yy', 'Cauchy stress yy', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('stress_xy', 'Cauchy stress xy', unit='Pa', signed=True, cmap='RdBu_r', parity='axial_z'),
    FieldInfo('stress_zz', 'Cauchy stress zz', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('von_mises', 'von Mises stress', unit='Pa', cmap='inferno'),
    FieldInfo('pressure', 'Pressure', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
    *measure_field_infos(2, pressure=False).values(),   # derived from the stress_* outputs at every read
    FieldInfo('strain_xx', 'Strain xx', unit='1', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('strain_yy', 'Strain yy', unit='1', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('strain_xy', 'Strain xy', unit='1', signed=True, cmap='RdBu_r', parity='axial_z'),
    FieldInfo('strain_zz', 'Strain zz', unit='1', signed=True, cmap='RdBu_r', parity='even'),
    FieldInfo('equivalent_plastic_strain', 'Equivalent plastic strain', unit='1', cmap='inferno'),
    FieldInfo('equivalent_creep_strain', 'Equivalent creep strain', unit='1', cmap='inferno'),
    FieldInfo('equivalent_inelastic_strain', 'Equivalent inelastic strain', unit='1', cmap='inferno'),
    FieldInfo('inelastic_work_density', 'Inelastic work density', unit='J/m^3', cmap='inferno'),
    FieldInfo('degree_of_cure', 'Degree of cure', unit='1'),
    FieldInfo('temperature_rise', 'Temperature change', unit='K', signed=True, cmap='RdBu_r', parity='even'),
)}
NODAL_OUTPUTS = ('u_abs', 'u_x', 'u_y', 'v_x', 'v_y')
ELEMENT_OUTPUTS = tuple(name for name in FIELD_INFOS   # an axis (principal direction) has no mean
                        if name not in NODAL_OUTPUTS + PRINCIPAL_DIRECTIONS)
_STRESS_PAIRS = {'stress_xx': (0, 0), 'stress_yy': (1, 1), 'stress_xy': (0, 1), 'stress_zz': (2, 2)}
_STRAIN_PAIRS = {'strain_xx': (0, 0), 'strain_yy': (1, 1), 'strain_xy': (0, 1), 'strain_zz': (2, 2)}
HISTORY_OUTPUTS = {'equivalent_plastic_strain': 'equivalent_plastic_strain',   # output -> MaterialPoints.history_values
                   'equivalent_creep_strain': 'equivalent_creep_strain',
                   'equivalent_inelastic_strain': 'equivalent_inelastic_strain',
                   'inelastic_work_density': 'inelastic_work', 'degree_of_cure': 'degree_of_cure'}


def time_parameters(time_integration, rho_infinity) -> tuple:
    """(alpha_m, alpha_f, gamma, beta) of the implicit scheme (Chung-Hulbert generalised-alpha; Newmark: (0, 0, 1/2,
    1/4)); quasi_static: zeros."""
    if time_integration == 'newmark':
        return 0.0, 0.0, 0.5, 0.25
    if time_integration == 'generalized_alpha':
        rho = float(rho_infinity)
        alpha_m, alpha_f = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
        return alpha_m, alpha_f, 0.5 - alpha_m + alpha_f, 0.25 * (1.0 - alpha_m + alpha_f) ** 2
    return 0.0, 0.0, 0.0, 0.0


def _constant(value):
    value = float(value)
    return lambda t: value


def _copied(history) -> tuple:
    """Copy of a MaterialPoints history (one dict of arrays per group)."""
    return tuple({name: value.copy() for name, value in arrays.items()} for arrays in history)


def _held(attributes) -> dict:
    """Copy of the attributes (vars) of a contact or interface: arrays, lists and dicts copied (some are changed in
    place: the rows of an interface, the origins of a self-contact), what they hold and the rest shared."""
    return {name: value.copy() if isinstance(value, (np.ndarray, list, dict)) else value
            for name, value in attributes.items()}


class _PoorStart(_NotConverged):
    """The predicted displacement of a dynamic step is a worse start than the present one."""


class NonlinearSolidPhysics(SolidLoadPath, ContinuedSolid, SnapThrough, NonlinearState, NonlinearSolidOutlines,
                            NonlinearPressureLoads, NonlinearSurfaceTerms, FinalTemperature, PhysicsSolver):
    """See the module docstring. Features: hold_edges (prescribed u_x / u_y as callables of t, None = free),
    add_traction (nominal: per reference area, fixed direction), add_pressure_load (normal to the deformed surface),
    add_body_force (per reference volume), add_contact (RigidPlaneContact), add_contact_pair (MortarContactPair),
    add_self_contact (SelfContact),
    add_material_model (another law on some elements), add_temperature_change, add_node_probe, add_average;
    reaction(region) of a SupportRegion. material_parameters: the constants of the default law
    (constitutive.Parameters names, plain numbers); temperature_factors {factor name: function of T [K]} multiply them
    (Law.factors), T = reference_temperature [K] + the temperature rise."""

    material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0,
                       'alpha_xx': 0.0, 'alpha_yy': 0.0, 'alpha_zz': 0.0}
    tensor_arrays = STIFFNESS_TENSOR_ARRAYS   # optional: linear_elastic domains read them (anisotropic_elasticity)
    element_outputs = ELEMENT_OUTPUTS   # outputs add_average takes
    nodal_outputs = NODAL_OUTPUTS
    field_infos = FIELD_INFOS
    source_slot_names = SOURCE_SLOTS
    long_step = ONE_LONG_STEP
    variable_time_step = True

    def __init__(self, domain, material_model='linear_elastic', material_parameters=None, geometry='planar',
                 discretization='quadratic', stepping=False, time_integration='quasi_static', time_step=1e-3,
                 rho_infinity=0.8, rayleigh_alpha=0.0, rayleigh_beta=0.0, load_steps=1, tolerance=1e-8,
                 max_iterations=25, max_cuts=6, contact_iterations=20, contact_tolerance=CONTACT_TOLERANCE,
                 linear_solver=None, reference_temperature=293.15, temperature_factors=None,
                 load_path_scales='loads', initial_state=INITIAL_VALUES, out_of_plane=PLANE_STRAIN, axial_force=0.0,
                 bending='xy', bending_moment_x=0.0, bending_moment_y=0.0):
        if not (math.isfinite(float(reference_temperature)) and float(reference_temperature) > 0.0):
            raise ValueError(f'reference_temperature must be finite and > 0 [K], got {reference_temperature!r}')
        if geometry not in GEOMETRIES or discretization not in DISCRETIZATIONS:
            raise ValueError(f'geometry must be one of {GEOMETRIES} and discretization one of '
                             f'{tuple(DISCRETIZATIONS)}, got {geometry!r}, {discretization!r}')
        if time_integration not in TIME_INTEGRATIONS:
            raise ValueError(f"time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got {time_integration!r}")
        if stepping and not (math.isfinite(float(time_step)) and float(time_step) > 0.0):
            raise ValueError(f'time_step must be finite and > 0 [s], got {time_step!r}')
        if not 0.0 <= float(rho_infinity) <= 1.0:
            raise ValueError(f'rho_infinity must lie in [0, 1], got {rho_infinity!r}')
        if int(load_steps) < 1 or int(max_iterations) < 1 or int(max_cuts) < 0 or int(contact_iterations) < 1:
            raise ValueError('load_steps, max_iterations and contact_iterations must be >= 1, max_cuts >= 0')
        if not (float(tolerance) > 0.0 and float(contact_tolerance) > 0.0):
            raise ValueError('tolerance and contact_tolerance must be > 0')
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}, got {initial_state!r}")
        if out_of_plane not in OUT_OF_PLANE_CONDITIONS:
            raise ValueError(f"out_of_plane must be one of {', '.join(OUT_OF_PLANE_CONDITIONS)}, got {out_of_plane!r}")
        self._axial = self._axial_settings = None   # AxialStrain and its arguments (generalized plane strain)
        if out_of_plane == GENERALIZED_PLANE_STRAIN and geometry == 'planar':
            if stepping and time_integration in DYNAMIC_INTEGRATIONS:
                raise ValueError('generalized plane strain has no inertia along the depth: use time_integration '
                                 'quasi_static, or out_of_plane plane_strain')
            self._axial_settings = dict(bending=bending, axial_force=axial_force,
                                        moments=(bending_moment_x, bending_moment_y))
        self.initial_state = initial_state   # read with inertia only
        self.load_path_scales = checked_scales(load_path_scales)
        # the law of the elements no add_material_model names
        self._default_material = (material_model, self._checked_constants(domain, material_model, material_parameters),
                                  dict(temperature_factors or {}))
        self.reference_temperature = float(reference_temperature)
        self.axisymmetric = geometry == 'axisymmetric'
        self.order = DISCRETIZATIONS[discretization]
        self.stepping = bool(stepping)
        self.time_integration = time_integration
        self.dynamic = self.stepping and time_integration in DYNAMIC_INTEGRATIONS
        self.time_step = float(time_step)
        self._alpha_m, self._alpha_f, self._gamma, self._beta = time_parameters(time_integration, rho_infinity)
        self.rayleigh = checked_rayleigh(domain, 'nonlinear solid', rayleigh_alpha, rayleigh_beta)
        self.load_steps = int(load_steps)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.max_cuts = int(max_cuts)
        self.contact_iterations = int(contact_iterations)
        self.contact_tolerance = float(contact_tolerance)
        self.linear_solver = linear_solver   # 'linear' SparseDirectSolver runtime (None: system_fem makes a private one)
        self.n_newton_iterations = 0
        self.n_increments = 0
        self.n_step_cuts = 0
        self.n_contact_rounds = 0
        self.n_line_search_steps = 0
        self.prepare(domain)

    @staticmethod
    def _checked_constants(domain, model, values) -> dict:
        """constitutive.checked_constants with the softening / negative-constant refusals overridable."""
        return constitutive.checked_constants(model, dict(values or {}), validated_check(domain).refuse)

    def _maybe_indefinite(self) -> bool:
        """A negative (overridden) hardening modulus, Mooney-Rivlin constant or Rayleigh coefficient, or an indefinite
        c_ij set: the tangent may be indefinite, so it is factorised as LDL^T."""
        return min(self.rayleigh) < 0.0 or self._elasticity.indefinite or any(
            min((value for value in group.constants.values() if isinstance(value, float)), default=0.0) < 0.0
            for group in self._points.groups)

    def _label(self):
        return f"nonlinear solid '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays and allocate the system (clears holds, loads, contacts and probes; axisymmetric
        with x_lo on r = 0: u_r = 0 held there); assembly is deferred to finalize."""
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self._label()}: needs a triangle mesh, got {domain.grid_kind}')
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        self.system = ElasticFEMSystem(domain.mesh, self.order, self.axisymmetric, self._label, self.linear_solver,
                                       backend=domain.backend.name)
        self._window = np.asarray(to_host(domain.window_elements()), dtype=bool)
        settings = self._axial_settings
        self._axial = None if settings is None else AxialStrain(domain.mesh, **settings)
        self._holds = []          # (dof mask (n_global, 2), (u_x(t) or None, u_y(t) or None))
        self._tractions = []      # (mesh edges, t_x(t), t_y(t)) [Pa]
        self._body_forces = []    # (host bool element mask, f_x(t), f_y(t)) [N/m^3]
        self.contacts = []
        self.probes = []
        self._node_places = {}
        self._prepare_materials(domain.n_elements)
        self._assembler = None
        self._dirty = True
        self._solved = False
        self.time = 0.0
        self._outputs = None      # name -> host values of the shown state (lazy)
        self._element_map = None  # P0 DofMap (fem_field of element outputs)
        x0, _, x1, _ = domain.mesh.window
        if self.axisymmetric and abs(x0) <= _AXIS_TOLERANCE * max(abs(x1 - x0), 1e-300):
            system = self.system
            system.hold(system.global_ids_of_edges(system.face_edges('x_lo')), u_x=0.0)

    def _prepare_materials(self, n_elements) -> None:
        """No law assignments, temperature input, averages or load path (prepare)."""
        self._prepare_load_path()
        self._materials = []        # (label, host bool element mask, model, constants, factors); later ones win
        self._averages = []         # (FieldProbe, host bool element mask)
        self._average_weights = {}  # index in _averages -> share per element (lazy)
        self._temperature = TemperatureInput(n_elements)
        self._swelling = TemperatureInput(n_elements, slot='swelling_strain')   # isotropic free strain of a coupling
        self._coupled_traction = self._coupled_load = None   # nonlinear_state.py
        self._initial_values = ()   # (element mask, displacement, velocity) of add_initial_values
        self._swollen = None        # the swelling per element of the committed state (None: none)
        self._expansion = None      # (n_elements, 3) alpha_xx, _yy, _zz (lazy: _expansion_coefficients)
        self._last_step = None      # start of the last quasi_static step of a coupled solid (_step_start)
        self._loads_dirty = False   # the temperature changed after a stationary solve
        self.n_solves = 0           # converged stationary solves / time steps

    def finalize(self) -> None:
        """Assemble once (fails early on a solid region that can move as a rigid body)."""
        self._assemble()

    def materials_changed(self, names) -> None:
        """A changed expansion coefficient (secant: thermal strain alpha dT) counts from the next increment on; the
        other arrays re-assemble, ValueError after a solve."""
        changed = set(names) & (set(self.material_schema) | set(self.tensor_arrays))
        if changed & EXPANSION_ARRAYS and self._expansion is not None:
            before, self._expansion = self._expansion, None
            if not np.array_equal(before, self._expansion_coefficients()):
                self._loads_dirty = True
        if changed - EXPANSION_ARRAYS:
            if self._solved:
                raise ValueError(f'{self._label()}: its materials changed after a solve; the deformation history '
                                 'cannot follow a re-assembly (no state- or time-dependent youngs_modulus, '
                                 'poisson_ratio, c_ij or rho). A stiffness that follows the temperature: keep the '
                                 'material constant and set youngs_modulus_factor (poisson_ratio_factor) of the '
                                 'material model')
            self._dirty = True

    def inject_source(self, name: str, array) -> None:
        """temperature_rise: dT [K] above the stress-free temperature; swelling_strain: the isotropic free strain added
        to the thermal one; one value per element (module header)."""
        if name not in SOURCE_SLOTS:
            raise ValueError(f"{self._label()} accepts sources {', '.join(SOURCE_SLOTS)}; got '{name}'")
        try:
            slot = self._swelling if name == 'swelling_strain' else self._temperature
            changed = slot.set_coupled(np.array(to_host(array), dtype=np.float64))
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        self._loads_dirty = self._loads_dirty or changed

    def check_stress_free_temperature(self, temperature, source) -> None:
        """ValueError when a law reads the temperature (its factors, Law.reads_temperature) and the source of
        temperature_rise counts dT from another temperature [K] than reference_temperature: the laws would see a
        shifted T."""
        laws = [self._default_material] + [entry[2:] for entry in self._materials]   # (model, constants, factors)
        if not any(constitutive.reads_temperature(model, constants)
                   or any(function is not None for function in factors.values()) for model, constants, factors in laws):
            return
        if not math.isclose(float(temperature), self.reference_temperature, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"{self._label()}: its temperature-dependent laws take T = reference_temperature + dT "
                             f'with reference_temperature = {self.reference_temperature:g} K, but {source} gives dT '
                             f'above {float(temperature):g} K; set both to the stress-free temperature')

    def dt_limit(self) -> float:
        return self.time_step if self.stepping else math.inf

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary (dt None / inf): the load-stepped solve at t once (probes sampled); time_dependent (finite dt, the
        stepping mode): one quasi-static or dynamic step to t + dt, probes sampled at t + dt."""
        t = 0.0 if t is None else float(t)
        finite = dt is not None and math.isfinite(dt)
        if not finite or not self.stepping:
            quasi_static_step(t, dt, not self.stepping and (self._loads_dirty or not self._solved),
                              lambda: self._stationary_solve(t), self._record_probes)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a time step needs dt > 0, got {dt}')
        if self._dirty:
            self._assemble()
        end = t + float(dt)
        inputs = self._slots
        if not self.dynamic:
            self._last_step = self._step_start(t, end)
        elif self._a is None:   # the initial state holds the start temperature
            self._start_dynamics(t, end)
        for slot in inputs:
            slot.open_step(t, end)
        for piece in self._pieces(t, end):
            if self.dynamic:
                self._march(*piece, 0, self._dynamic_increment)
            else:
                self._step_march(*piece)
        for slot in inputs:
            slot.close_step()
        if self._last_step is not None:
            self._last_step.reached = [slot.committed for slot in inputs]
        self.time = end
        self._solved = True
        self.n_solves += 1
        self._record_probes(end, False)

    corner_times = ()   # sorted [s]: where the course in time of a load, a held value or a temperature has a corner

    def _pieces(self, start, end) -> list:
        """[(start, end)] of the step [start, end] divided at the corner_times inside it."""
        margin = CORNER_MARGIN * (end - start)
        inside = self.corner_times[bisect_left(self.corner_times, start + margin):
                                   bisect_right(self.corner_times, end - margin)]
        return list(pairwise((start, *inside, end)))

    def _step_start(self, start, end):
        """What _solve_last_step needs to take the quasi_static step [start, end] again; None without a coupled
        temperature or swelling. The displacement and the history are never changed in place: kept by reference."""
        inputs = self._slots
        if not any(slot.coupled for slot in inputs):
            return None
        return SimpleNamespace(start=start, end=end, displacement=self._u, history=self._history,
                               axial=self._axial_values, contacts=[_held(vars(contact)) for contact in self.contacts],
                               committed=[slot.committed for slot in inputs], reached=None)

    def _temperature_changed(self) -> bool:
        """FinalTemperature: a temperature or a swelling arrived that the last step does not hold."""
        return any(slot.behind for slot in self._slots)

    def _solve_last_step(self) -> None:
        """FinalTemperature: the last step again from the state at its start, over the temperature it ended at to the
        present one (module header). May run again when another input arrives (swelling after temperature)."""
        last = self._last_step
        if last is None:
            raise RuntimeError(f'{self._label()}: a temperature, swelling or surface traction arrived for the first '
                               'time after the last step, so no step of the run has seen it. In a script inject it '
                               'before the first step; a coupling of the model does so by itself')
        self._u, self._history, self._axial_values = last.displacement, last.history, last.axial
        for contact, attributes in zip(self.contacts, last.contacts):
            vars(contact).clear()
            vars(contact).update(_held(attributes))
        if self.contacts:
            self._contacts_rebound()   # the candidates of the step's start
        inputs = self._slots
        middle = 0.5 * (last.start + last.end)
        for slot, committed, reached in zip(inputs, last.committed, last.reached):
            slot.start_from(committed)
            slot.open_step_to(last.start, middle, reached)
        for piece in self._pieces(last.start, middle):
            self._step_march(*piece)
        for slot in inputs:
            slot.close_step()
            slot.open_step(middle, last.end)
        for piece in self._pieces(middle, last.end):
            self._step_march(*piece)
        for slot in inputs:
            slot.close_step()
        self.n_solves += 1   # another state for whoever reads it (state)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, {**FIELD_INFOS, **checked_fields(self)}, self._time_label)

    def stress_samples(self):
        """safety.StressSamples of the committed state: the Cauchy stresses at the integration points."""
        require_solution(self._solved, self._label())
        pairs = [_STRESS_PAIRS[name] for name in STRESS_COMPONENTS_2D]
        return point_stress_samples(self.domain, self._cauchy, self._assembler.point_elements(), pairs)

    def _derived_output(self, component, dimensions):
        """A stress measure of the element stresses or a safety field, kept with the outputs of the shown state."""
        outputs = self._ensure_outputs()
        if component in SAFETY_FIELDS:
            if UTILISATION not in outputs:
                outputs[UTILISATION] = element_utilisation(self.safety_checks, self.stress_samples())
            return shown_field(component, outputs[UTILISATION])
        if component not in outputs:
            outputs[component] = measure_field(component, dimensions, outputs.__getitem__)
        return outputs[component]

    def _time_label(self):
        return f't = {self.time:.6g} s' if self.stepping else None

    def work_counters(self) -> dict:
        """Newton iterations (residual evaluations), accepted increments (load steps, time steps and their halves),
        step cuts, augmented-Lagrangian contact rounds and Newton line-search points; the tangent factorisations
        count on the 'linear' runtime (scripts without one: its fem_ counters here)."""
        counters = {'newton_iterations': self.n_newton_iterations, 'increments': self.n_increments,
                    'step_cuts': self.n_step_cuts, 'contact_rounds': self.n_contact_rounds,
                    'line_search_steps': self.n_line_search_steps}
        if self.n_snap_checks:   # increments of the bisections of a suspected jump (snap_through.py)
            counters['snap_check_increments'] = self.n_snap_checks
        if self.n_flow_steps:   # damped steps of the snaps of a continued sweep (continued_solid.py)
            counters['snap_flow_steps'] = self.n_flow_steps
        if self.n_path_factorizations:   # host SuperLU of a load path (solid_load_path.py)
            counters['path_factorizations'] = self.n_path_factorizations
        if self.n_load_stiffness_solves:   # a pressure load with a free rim (pressure_load.py)
            counters['load_stiffness_solves'] = self.n_load_stiffness_solves
        if self.linear_solver is None and self.system.runtime.n_factorizations:
            counters.update({f'fem_{name}': value for name, value in self.system.linear_solver.work_counters().items()
                             if name != 'back_end'})
        return counters

    def solution_state(self, materials=False) -> dict:
        """SolutionStateSolver: host copies of the shown state (displacement, velocity, point stresses, strains and
        history, time)."""
        if self._assembler is None or not self._solved:
            return {}
        return {'u': self._u.copy(), 'v': self._v.copy(), 'cauchy': self._cauchy.copy(),
                'deformation': self._deformation.copy(), 'time': self.time,
                'temperature_rise': None if self._rise is None else self._rise.copy(), 'swelling': self._swollen,
                'history': _copied(self._history), 'axial': self._axial_values}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self._u, self._v = state['u'].copy(), state['v'].copy()
        self._cauchy, self._deformation = state['cauchy'].copy(), state['deformation'].copy()
        self._shown_history = _copied(state['history'])
        self._rise = None if state['temperature_rise'] is None else state['temperature_rise'].copy()
        self._swollen = state['swelling']   # never written in place
        self._axial_values = state['axial']
        self.time = state['time']
        self._outputs = None

    @property
    def _axial_values(self):
        """The committed terms of generalized plane strain (never written in place), None without."""
        return None if self._axial is None else self._axial.values

    @_axial_values.setter
    def _axial_values(self, values):
        if self._axial is not None:
            self._axial.values = values

    @property
    def axial_strain_terms(self) -> tuple:
        """(e0, e1, e2) of eps_zz = e0 + e1 x + e2 y [1, 1/m, 1/m] (x, y of the drawing) of the last solve; zeros in
        plane strain."""
        return (0.0, 0.0, 0.0) if self._axial is None else self._axial.strain_terms()

    # --- features --------------------------------------------------------------

    def hold_edges(self, edges, u_x=None, u_y=None) -> np.ndarray:
        """Hold u_x / u_y [m] (callables of t or numbers; None = free) on every dof of mesh edges (later holds win);
        returns the held dof mask (n_global, 2)."""
        return self.hold_nodes(self.system.global_ids_of_edges(edges), u_x, u_y)

    def hold_nodes(self, dofs, *displacement) -> np.ndarray:
        """The same on scalar dofs of the whole mesh (a mesh node: its index)."""
        values = tuple(None if value is None else (value if callable(value) else _constant(value))
                       for value in displacement)
        mask = self.system.hold(dofs, *(None if value is None else 0.0 for value in values))
        self._holds.append((mask, values))
        self._dirty = True
        return mask

    def add_traction(self, edges, t_x, t_y) -> None:
        """Nominal traction (t_x, t_y) [Pa] (callables of t or numbers) on mesh edges (per reference length / ring
        area, fixed direction: a dead load)."""
        self._tractions.append((np.asarray(edges, dtype=np.int64),
                                *(value if callable(value) else _constant(value) for value in (t_x, t_y))))
        self._dirty = True

    def add_body_force(self, mask, f_x, f_y) -> None:
        """Body force (f_x, f_y) [N/m^3 of reference volume] (callables of t or numbers) on the masked elements."""
        self._body_forces.append((np.asarray(to_host(mask), dtype=bool).reshape(-1),
                                  *(value if callable(value) else _constant(value) for value in (f_x, f_y))))
        self._dirty = True

    def add_material_model(self, label, mask, model, constants=None, temperature_factors=None) -> None:
        """Another material law (constitutive.LAWS) with its own constants and temperature factors on the masked
        elements; the last one naming an element wins, elements no one names keep the physics' law."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        self._materials.append((str(label), mask, model, self._checked_constants(self.domain, model, constants),
                                dict(temperature_factors or {})))
        self._dirty = True

    def add_temperature_change(self, mask, delta_T, factor=None) -> None:
        """Temperature delta_T [K] (a number or one value per element) x factor(t) above the stress-free state on the
        masked elements; several add, also to the coupled temperature_rise."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        values = np.where(mask, np.asarray(to_host(delta_T), dtype=np.float64).reshape(-1), 0.0)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{self._label()}: a temperature change is not finite')
        self._temperature.add(values, factor)
        self._loads_dirty = True

    def add_average(self, mask, component) -> FieldProbe:
        """Record the volume mean of an element output over the solid elements of `mask` at every probe sample (volume
        of the undeformed body; axisymmetric: whole rings)."""
        if component not in self.element_outputs:
            raise ValueError(f"average component {component!r} is not one of {', '.join(self.element_outputs)}")
        probe = FieldProbe(0, 0, component)
        self._averages.append((probe, np.asarray(to_host(mask), dtype=bool).reshape(-1)))
        return probe

    def add_contact(self, name, edges, point, normal, motion, penalty_factor, method, friction=0.0,
                    tangential_factor=1.0, shape='plane', radius=None) -> RigidPlaneContact:
        """A rigid plane through `point` with outward normal `normal` (towards the solid), or a disc / bore of
        `radius` centred at `point`, moved by motion(t) -> (dx, dy) [m], against the solid's mesh edges, Coulomb
        friction coefficient `friction` (contact.RigidPlaneContact)."""
        contact = RigidPlaneContact(name, edges, point, normal, motion, penalty_factor, method, friction=friction,
                                    tangential_factor=tangential_factor, shape=shape, radius=radius)
        self.contacts.append(contact)
        self._dirty = True
        return contact

    def add_contact_pair(self, name, slave_edges, master_edges, penalty_factor, method, friction=0.0,
                         tangential_factor=1.0, search_distance=None) -> MortarContactPair:
        """Mortar contact of the solid's slave mesh edges against its master mesh edges (two bodies of this physics,
        apart by a void clearance; contact_pair.MortarContactPair)."""
        contact = MortarContactPair(name, slave_edges, master_edges, penalty_factor, method, friction=friction,
                                    tangential_factor=tangential_factor, search_distance=search_distance)
        self.contacts.append(contact)
        self._dirty = True
        return contact

    def add_self_contact(self, name, edges, penalty_factor, method, friction=0.0, tangential_factor=1.0,
                         search_distance=None) -> SelfContact:
        """Mortar contact of the solid's mesh edges (whole outlines) against themselves (self_contact.SelfContact)."""
        contact = SelfContact(name, edges, penalty_factor, method, friction=friction,
                              tangential_factor=tangential_factor, search_distance=search_distance)
        self.contacts.append(contact)
        self._dirty = True
        return contact

    def add_node_probe(self, node, component='u_abs') -> FieldProbe:
        """Record an output at mesh node `node` (element fields: the mean over its solid elements) at every probe
        sample."""
        if component not in FIELD_INFOS:
            raise ValueError(f"probe component {component!r} is not one of {', '.join(FIELD_INFOS)}")
        if not 0 <= int(node) < self.domain.mesh.n_points:
            raise ValueError(f'probe node {node} is not a mesh node')
        probe = FieldProbe(int(node), 0, component)
        self.probes.append(probe)
        return probe

    @property
    def force_unit(self) -> str:
        return 'N' if self.axisymmetric else 'N/m'

    def reaction(self, region) -> tuple:
        """(F_x, F_y) the support of region exerts on the solid at the end of the last solve (N/m planar, N
        axisymmetric; dynamic: inertia and damping included)."""
        return self.system.reaction(region.dof_mask)

    def contact_table(self, contact) -> dict:
        """Result table of a rigid_contact / contact_pair / self_contact feature (contact.CONTACT_TABLE_COLUMNS)."""
        from .contact import CONTACT_TABLE_COLUMNS
        row = contact.table_row()
        unit = self.force_unit
        return {'kind': 'table', 'columns': list(CONTACT_TABLE_COLUMNS),
                'units': ['', unit, unit, unit, 'm', 'Pa', 'm', unit, 'm'], 'rows': [row],
                **dict(zip(CONTACT_TABLE_COLUMNS[1:], row[1:]))}

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """Solid elements (E or c11 > 0 in the window), the system's linear K (free set, rigid-motion check),
        the contact points, the finite-strain assembler with the contacts' blocks on its pattern, per-point material
        constants, the reference state, load vectors and (dynamics) mass, damping and the starting state."""
        if self._solved:
            raise ValueError(f'{self._label()}: a re-assembly after a solve would drop the deformation history')
        materials = self.domain.materials
        self._elasticity, coefficients = plane_elasticity(materials, self._window, self.axisymmetric, self._label,
                                                          validated_check(self.domain))
        solid = self._elasticity.solid
        system = self.system
        system.assemble(coefficients, solid)
        dofs = system.dofs
        self._solid, self._youngs_max = solid, self._elasticity.largest_modulus()
        self._bind_contacts()
        assembler = FiniteStrainAssembler(dofs, self.axisymmetric, free=system.free,
                                          extra_groups=self._contact_groups())
        self._assembler = assembler
        if self._axial is not None:
            self._axial.bind(assembler)
        self._assign_materials()
        self._check_pressure_loads()
        # curved obstacles and mortar pairs add geometric stiffness (p H_g, q H_s): an indefinite tangent, LDL^T
        system.linear_solver.positive_definite = not (self._maybe_indefinite()
                                                      or any(contact.curved for contact in self.contacts))
        self._bind_coupled_traction(assembler.n_vector)
        self._reference_state()
        self._place_initial_values()
        self._elastic_stiffness()
        self._loads = []   # (unit load vector, its factor t -> float): _external
        for edges, t_x, t_y in self._tractions:
            self._loads += [(assemble_edge_traction(dofs, edges, 1.0, 0.0, axisymmetric=self.axisymmetric), t_x),
                            (assemble_edge_traction(dofs, edges, 0.0, 1.0, axisymmetric=self.axisymmetric), t_y)]
        zero = np.zeros(self.domain.n_elements)
        for mask, f_x, f_y in self._body_forces:
            unit = mask.astype(np.float64)
            self._loads += [(assembler.body_force(unit, zero), f_x), (assembler.body_force(zero, unit), f_y)]
        self._mass = self._damping = self._density = None
        if self.dynamic:
            rho = np.asarray(to_host(materials.rho), dtype=np.float64)
            if np.any(rho[solid] <= 0.0):
                raise ValueError(f'{self._label()}: dynamics ({self.time_integration}) needs rho > 0 on every solid '
                                 'element')
            self._density = np.where(solid, rho, 0.0)   # kept: a contact pattern rebuild recomputes mass and damping
            self._dynamic_matrices()
        self._turning_loss = self._new_turning_loss()
        self._internal0 = self._contact0 = self._external0 = None
        self._dirty = False

    def _bind_contacts(self) -> None:
        """Contact points on the solid; resets multipliers, friction history, interface damage and candidates."""
        system = self.system
        for contact in self.contacts:
            contact.bind(system.dofs, system.full_dofs, system.n_global, self.axisymmetric, self._youngs_max)
        self._refuse_split_contacts()

    def _assign_materials(self) -> None:
        """MaterialPoints of the assembler's points: one group per law assignment that owns a point (the physics' own
        first), the points of c_ij elements in a second one; ValueError for an assignment beside every solid element
        and for a law other than linear_elastic on c_ij elements."""
        elements = self._assembler.point_elements()
        owner = np.zeros(self.domain.n_elements, dtype=np.int64)
        entries = [(self._label(), *self._default_material)]
        for label, mask, *material in self._materials:
            if not np.any(mask & self._solid):
                raise ValueError(f"{self._label()}: material model '{label}' covers no solid element (youngs_modulus "
                                 'or c11 > 0)')
            owner[mask] = len(entries)
            entries.append((f"{self._label()}, material model '{label}'", *material))
        self._law_of = owner   # which law assignment an element follows
        owner = owner[elements]
        elasticity, groups = self._elasticity, []
        crystal = elasticity.tensor_points(elements)
        for index, (label, model, constants, factors) in enumerate(entries):
            for anisotropic in (False, True):
                rows = np.flatnonzero((owner == index) & (crystal == anisotropic))
                if not rows.size:
                    continue
                local = elements[rows]
                group = MaterialGroup(model, None if rows.size == elements.size else rows, local,
                                      elasticity.youngs[local], elasticity.poisson[local], constants, factors, label,
                                      elasticity.point_stiffness(local) if anisotropic else None)
                group.check_softening()
                groups.append(group)
        self._points = MaterialPoints(groups, elements.size, self.reference_temperature)

    def _reference_state(self) -> None:
        """The undeformed, stress-free state (u = v = 0, no history, dT = 0)."""
        assembler = self._assembler
        self._history = self._shown_history = self._points.initial_history()
        self._u, self._v, self._a = np.zeros(assembler.n_vector), np.zeros(assembler.n_vector), None
        if self._axial is not None:
            self._axial_values = np.zeros(len(self._axial.terms))
        self._deformation = assembler.deformation(self._u)
        self._cauchy = np.zeros((assembler.n_points, 3, 3))
        self._rise = None   # dT per element of the committed state (None: no temperature input)
        self._swollen = None
        for slot in self._slots:
            slot.reset()
        self._last_step = None
        self._outputs = None
        self._turning_loss = None   # dynamics with rayleigh_beta > 0: _new_turning_loss
        self._forget_snaps()

    def _contact_groups(self) -> list:
        """Extra pattern groups of every contact, in contact order (_newton adds their blocks in the same order)."""
        return [group for contact in self.contacts for group in contact.groups]

    def _elastic_stiffness(self) -> None:
        """_elastic = (pattern data, host CSR) of the constant stiffness on the assembler's current pattern (f_int =
        K u - f_th in _newton) when linear_elastic with constant moduli is the only law, else None (generalized plane
        strain too: its border needs the stresses)."""
        self._elastic = None
        if self._points.linear_elastic and self._axial is None:
            data = self._assembler.tangent_data(self._reference_moduli())
            self._elastic = (data, self._assembler.pattern.full(data))

    def _dynamic_matrices(self) -> None:
        """Mass and Rayleigh damping (pattern data, host CSR) on the assembler's current pattern (after
        _elastic_stiffness)."""
        assembler = self._assembler
        mass_data = assembler.mass_data(self._density)
        damping_data = None
        alpha, beta = self.rayleigh
        if alpha != 0.0 or beta != 0.0:
            damping_data = alpha * mass_data
            if beta != 0.0 and self._elastic is not None:
                damping_data = damping_data + beta * self._elastic[0]
            elif beta != 0.0:
                damping_data = assembler.tangent_data(self._reference_moduli(), scale=beta, data=damping_data)
        damping_data = self._add_spring_damping(mass_data, damping_data)
        self._mass = (mass_data, assembler.pattern.full(mass_data))
        self._damping = None if damping_data is None else (damping_data, assembler.pattern.full(damping_data))

    def _new_turning_loss(self):
        """TurningLoss of dynamics with rayleigh_beta > 0 over the points of hyperelastic laws, None without either."""
        if self._density is None or not self.rayleigh[1] > 0.0:
            return None
        groups = [group for group in self._points.groups if group.law.finite]
        if not groups:
            return None
        rows = None if groups[0].rows is None else np.concatenate([group.rows for group in groups])
        return TurningLoss(self.rayleigh[1], rows, self._reference_moduli(), self._assembler.point_weights())

    @property
    def runtime_warnings(self) -> list:
        """Points that carry a force (point_hold.py), and the turning loss of rayleigh_beta so far once it counts
        (turning_loss.py): the study logs a text when it appears and, with its final size, at the end."""
        loss, points = self._turning_loss, self.point_hold_warnings()
        if loss is None or loss.share < REPORTED_SHARE:
            return points
        unit = 'J' if self.force_unit == 'N' else 'J/m'
        return points + [f'rayleigh_beta has taken {loss.energy:.3g} {unit} out of the turning of the solid up to t = '
                f'{self.time:.4g} s, {100.0 * loss.share:.3g} % of its largest kinetic + strain energy. This damping '
                'belongs to the undeformed shape and wrongly brakes parts that turn far. Lower rayleigh_beta, or set '
                'it to 0 and damp the vibrations with time_integration generalized_alpha (rho_infinity below 1); '
                'rayleigh_alpha is no remedy, it brakes every motion']

    def _refresh_contacts(self, predicted, failure=_NotConverged) -> None:
        """Contact candidate search at the start of an increment (predicted displacement); a changed candidate set
        rebuilds the tangent pattern and the constant matrices on it (elastic stiffness; dynamics: mass, damping). Too
        many candidates at the predicted state alone: the increment fails (`failure`)."""
        changed = False
        try:
            for contact in self.contacts:
                changed = contact.refresh_candidates(predicted) or changed
        except ContactCrowded:
            for contact in self.contacts:   # the last converged state; raises where that is crowded too
                contact.refresh_candidates(self._u)
            self._contacts_rebound()
            raise failure('the predicted displacement throws contact surfaces across each other') from None
        if changed:
            self._assembler.set_extra_groups(self._contact_groups())
            self._elastic_stiffness()
            if self._density is not None:
                self._dynamic_matrices()

    def _reference_moduli(self) -> np.ndarray:
        """(n_points, k, k) tangents of the material laws at the reference state (F = I in the layout of the
        assembler's deformation rows, initial history, reference temperature)."""
        points = self._points
        identity = constitutive.identity(self._deformation.shape[1], points.n_points)
        return points.evaluate(identity, points.initial_history(), points.step(0.0))[1]

    def _expansion_coefficients(self):
        """(n_elements, 3) alpha_xx, alpha_yy, alpha_zz [1/K] of the solid elements (0 elsewhere); ValueError for a
        non-finite one."""
        if self._expansion is None:
            materials = self.domain.materials
            values = np.stack([np.asarray(to_host(getattr(materials, name)), dtype=np.float64).reshape(-1)
                               for name in ('alpha_xx', 'alpha_yy', 'alpha_zz')], axis=1)
            values[~self._solid] = 0.0
            if not np.all(np.isfinite(values)):
                raise ValueError(f'{self._label()}: a thermal expansion coefficient is not finite')
            self._expansion = values
        return self._expansion

    def _material_step(self, time_step, rise_start, rise_end, swelling, relaxed=False):
        """MaterialStep of an increment (time_step [s] advances creep; relaxed: stationary) between two temperature
        rises per element, swelling the coupled free strain per element at its end (None: none), with the thermal
        load of the elastic constants when a free strain acts."""
        points = self._points
        expansion = None if rise_end is None else self._expansion_coefficients()
        material = points.step(time_step, rise_start, rise_end, expansion, relaxed, swelling)
        if material.expands:
            first = points.thermal_stress(self._deformation.shape[1], material)
            material.thermal_force = self._assembler.force(first)
            material.thermal_first = first if self._axial is not None else None
        return material

    def _external(self, t, scale=1.0) -> np.ndarray:
        """Flat external load vector [N/m or N] of every traction and body force at time t (x scale): _loads holds (unit
        load vector, factor t -> float) per load component."""
        load = np.zeros(self._assembler.n_vector)
        for unit, value in self._loads:
            load += (scale * value(t)) * unit
        coupled = None if self._coupled_load is None else self._coupled_load.rise(t)
        return load if coupled is None else load + scale * coupled

    def _traction_vector(self, edges, values) -> np.ndarray:
        """Flat load vector of tractions per mesh edge (n_edges,) [Pa of the undeformed length] on `edges`."""
        return assemble_edge_traction(self.system.dofs, edges, *values, axisymmetric=self.axisymmetric)

    def _solid_dofs(self):
        """Dof map of the unknown vector."""
        return self.system.dofs

    def _display_dofs(self):
        """Dof map of the nodal outputs."""
        return self.system.full_dofs

    def _set_held(self, t, scale=1.0) -> None:
        """Held values of every feature hold at time t (x scale; later holds win)."""
        held_values = self.system.held_values
        for mask, values in self._holds:
            for component, value in enumerate(values):
                if value is not None:
                    held_values[mask[:, component], component] = scale * float(value(t))

    def _with_held(self, displacement) -> np.ndarray:
        """Copy of a flat displacement with the current held values on the held dofs."""
        result = np.array(displacement, dtype=np.float64)
        held = ~self.system.free
        result[held] = self.system.fixed_values()[held]
        return result

    # --- solves --------------------------------------------------------------------

    def _stationary_solve(self, t):
        """Ramp every load, held value, plane motion and temperature change at t over load_steps increments from the
        reference state (a continued sweep: from the previous value's, continued_solid.py)."""
        if self._dirty:
            self._assemble()
        elif self._solved and self._branch is None:   # the temperature changed (a coupling iteration): start again
            self._reference_state()
            if self.contacts:
                self._bind_contacts()
                self._contacts_rebound()
        self._load_time = t   # error_indicator: the loads and obstacles of the shown state
        if self._branch is not None:
            self._continued_solve(t)
        else:
            for index in range(self.load_steps):
                self._march(index / self.load_steps, (index + 1) / self.load_steps, 0,
                            lambda start, end: self._load_increment(t, start, end))
        self._solved = True
        self._loads_dirty = False
        self.n_solves += 1

    def _contacts_rebound(self) -> None:
        """The pattern and the constant matrices on it after contacts were bound or set back (their candidates are those
        of the state they now have)."""
        self._assembler.set_extra_groups(self._contact_groups())
        self._elastic_stiffness()
        if self._density is not None:
            self._dynamic_matrices()

    def _march(self, start, end, depth, increment) -> None:
        """increment(start, end), halved recursively (at most max_cuts halvings deep) on a Newton failure and where it
        left an equilibrium that still exists (Jump.left)."""
        before = self._static_state() if self._may_snap else None
        try:
            jump = self._watched(start, end, increment)
        except _NotConverged as exc:
            steps_on = self._may_snap and not self._ramps and self._branch_times is None
            if steps_on and (depth >= self.max_cuts or self._known_snap) and self._limit_text(start):
                raise SnapAhead(start, end, before, reason=str(exc)) from None
            if depth >= self.max_cuts:
                limit = self._limit_text(start)
                if limit:
                    raise RuntimeError(f'{self._label()}: {limit}. Newton did not converge on [{start:.6g}, '
                                       f'{end:.6g}] after {depth} step halvings ({exc})') from None
                raise RuntimeError(f'{self._label()}: Newton did not converge on [{start:.6g}, {end:.6g}] after '
                                   f'{depth} step halvings ({exc}); {self._failure_advice(start)}') from None
        else:
            if jump is not None and not jump.left and not self._ramps:
                raise SnapAhead(start, end, before, jump)
            if jump is None or not jump.left or depth >= self.max_cuts:
                self._tell_unstable(end)
                if jump is not None:
                    self._tell_jump(jump, start, end)
                return
            self._put_state(before)
        self.n_step_cuts += 1
        middle = 0.5 * (start + end)
        self._march(start, middle, depth + 1, increment)
        self._march(middle, end, depth + 1, increment)

    def _failure_advice(self, start) -> str:
        """What helps when the increment that starts at `start` (a load factor or a time) fails at the smallest step."""
        if self._ramps:
            return 'raise max_cuts or max_iterations, use more load_steps, or refine the mesh'
        advice = 'raise max_cuts or max_iterations, use a smaller time_step, or refine the mesh'
        if not self._shock:
            return advice
        return ('what acts at the start of the run hit the undeformed body as a shock: set initial_state to '
                f'{STATIC_EQUILIBRIUM} to start in equilibrium, or let it grow from zero. Else {advice}')

    @property
    def _ramps(self) -> bool:
        """The running solve goes over a load factor, not over time."""
        return not self.stepping or self._static_phase

    def _load_increment(self, t, start, scale):
        """Stationary increment from load factor `start` to `scale` (creep inactive, viscoelastic branches relaxed)."""
        self._set_held(t, scale)
        predicted = self._with_held(self._u)
        self._refresh_contacts(predicted)
        rise, swelling = self._temperature.rise(t), self._swelling.rise(t)
        material = self._material_step(0.0, *(None if rise is None else factor * rise for factor in (start, scale)),
                                       None if swelling is None else scale * swelling, relaxed=True)
        self._increment(predicted, t, self._external(t, scale), material, None, scale)

    def _quasi_static_increment(self, start, end):
        """Quasi-static increment [start, end]: loads and holds at end, history (creep) over end - start."""
        self._set_held(end)
        predicted = self._with_held(self._u)
        self._refresh_contacts(predicted)
        material = self._material_step(end - start, self._temperature.rise(start), self._temperature.rise(end),
                                       self._swelling.rise(end))
        self._increment(predicted, end, self._external(end), material, None, 1.0)

    def _dynamic_increment(self, start, end):
        """Generalised-alpha / Newmark step [start, end] (module header): Newton from the predicted displacement, from
        the present one where the prediction is the worse start."""
        if self._a is None:
            self._set_held(start)
            self._refresh_contacts(self._with_held(self._u))
            self._initial_state(start)
            self._tell_sudden_start(start, end)
            self._tell_velocity_jump()
        self._set_held(end)
        dt = end - start
        try:
            self._dynamic_solve(start, end, self._with_held(self._u + dt * self._v + 0.5 * dt * dt * self._a), True)
        except _PoorStart:
            self._dynamic_solve(start, end, self._with_held(self._u), False)

    def _dynamic_solve(self, start, end, guess, predicted):
        """The step from the displacement `guess`; predicted: _PoorStart where it is a worse start than the present
        displacement."""
        dt = end - start
        alpha_m, alpha_f, gamma, beta = self._alpha_m, self._alpha_f, self._gamma, self._beta
        u0, v0, a0 = self._u, self._v, self._a
        self._refresh_contacts(guess, _PoorStart if predicted else _NotConverged)   # before the pattern data below
        mass_data, mass = self._mass
        damping_data, damping = self._damping if self._damping is not None else (None, None)
        committed = alpha_f * (self._internal0 - self._contact0 - self._external0)
        mass_scale = (1.0 - alpha_m) / (beta * dt * dt)
        damping_scale = (1.0 - alpha_f) * gamma / (beta * dt)
        base = mass_scale * mass_data
        if damping_data is not None:
            base = base + damping_scale * damping_data

        def terms(displacement):
            acceleration = (displacement - u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
            velocity = v0 + dt * ((1.0 - gamma) * a0 + gamma * acceleration)
            inertia = mass @ ((1.0 - alpha_m) * acceleration + alpha_m * a0)
            end_forces = mass @ acceleration
            if damping is not None:
                inertia = inertia + damping @ ((1.0 - alpha_f) * velocity + alpha_f * v0)
                end_forces = end_forces + damping @ velocity
            return inertia + committed, acceleration, velocity, end_forces

        external = self._external(end)
        dynamic = SimpleNamespace(terms=terms, base_data=base, dt=dt, weight=1.0 - alpha_f, inertial=True,
                                  largest_error=None)
        if predicted:   # the residual at the present displacement, with the forces it had
            balance = (1.0 - alpha_f) * (self._internal0 - self._contact0 - external) + terms(u0)[0]
            dynamic.largest_error = float(np.linalg.norm(balance[self.system.free]))
        material = self._material_step(dt, self._temperature.rise(start), self._temperature.rise(end),
                                       self._swelling.rise(end))
        self._increment(guess, end, external, material, dynamic, 1.0)

    def _initial_state(self, t0):
        """Held values, internal / contact / external forces and the acceleration M_ff a0 = (f_ext - f_int + f_c - C
        v0)_f at the start of the first dynamic step (held dofs at rest)."""
        self._set_held(t0)
        self._u = self._with_held(self._u)
        assembler = self._assembler
        self._deformation = assembler.deformation(self._u)
        rise = self._temperature.rise(t0)
        material = self._material_step(0.0, rise, rise, self._swelling.rise(t0))
        if self._elastic is not None:
            self._internal0 = self._elastic[1] @ self._u
            if material.expands:
                self._internal0 = self._internal0 - material.thermal_force
        else:
            try:
                first = self._points.evaluate(self._deformation, self._history, material)[0]
            except FloatingPointError as exc:
                raise _NotConverged(str(exc)) from None
            self._internal0 = assembler.force(first)
        self._contact0 = np.zeros(assembler.n_vector)
        for contact in self.contacts:
            try:
                self._contact0 += contact.evaluate(self._u, t0, assembler.n_vector)[0]
            except ContactSearchStale as exc:   # held values at t0 far from the last search: cut the first step
                raise _NotConverged(str(exc)) from None
        self._external0 = self._external(t0)
        rhs = self._external0 - self._internal0 + self._contact0
        if self._damping is not None:
            rhs = rhs - self._damping[1] @ self._v
        free = self.system.free
        acceleration = np.zeros(assembler.n_vector)
        acceleration[free] = self.system.solve_tangent_reduced(assembler.pattern.reduced(self._mass[0]), rhs[free])
        self._a = acceleration

    def _increment(self, displacement, t, external, material, dynamic, motion_scale):
        """One increment (material: its MaterialStep): Newton (contacts that need rounds: augmented-Lagrangian Uzawa
        updates and frozen friction bounds, one Newton solve per round) and the commit; the contacts' multipliers and
        bounds are restored when it fails (_NotConverged). Rounds that do not settle are refused (override: the last
        round is committed)."""
        rounds = any(contact.needs_rounds for contact in self.contacts)
        saved = [contact.save() for contact in self.contacts]
        try:
            for _ in range(self.contact_iterations if rounds else 1):
                solution = self._newton(displacement, t, external, material, dynamic, motion_scale)
                if not rounds:
                    break
                self.n_contact_rounds += 1
                change = 0.0
                for contact, record in zip(self.contacts, solution.contacts):
                    if contact.needs_rounds:
                        change = max(change, contact.round_update(record))
                if change <= self.contact_tolerance:
                    break
                displacement = solution.u
            else:
                model_check_of(self.domain).refuse(
                    f'{self._label()}: at t = {t:.6g} s the contact pressures / friction tractions still change by '
                    f'{change:.3g} (relative; contact_tolerance {self.contact_tolerance:g}) after '
                    f'{self.contact_iterations} rounds; raise contact_iterations or the penalty_factor',
                    'the state of the last round is kept (balanced for its own contact tractions): penetration, '
                    'pressure and friction are off by about that change, and later steps start from them; reported '
                    'once', key=(self.name, 'contact rounds'))
        except _NotConverged:
            for contact, state in zip(self.contacts, saved):
                contact.restore(state)
            raise
        self._commit(solution, external, material, dynamic if dynamic is not None and dynamic.inertial else None)

    def _newton(self, displacement, t, external, material, dynamic, motion_scale):
        """Newton on the free dofs from `displacement` (held values set) at time t; SimpleNamespace of the converged
        state (linear_elastic: deformation and cauchy None, filled by _commit). _NotConverged on max_iterations, a
        non-finite residual / update or a material failure (inverted element, creep return)."""
        assembler, elastic = self._assembler, self._elastic
        deformation = moduli = cauchy = None
        trial = self._history
        thermal_scale = float(np.linalg.norm(material.thermal_force)) if material.expands else 0.0
        free = self.system.free
        weight = 1.0 if dynamic is None else dynamic.weight
        damped = dynamic is not None and not dynamic.inertial   # continued_solid.DampedStep
        limit = self.max_iterations
        if self._known_snap and dynamic is None:   # a repeated step: the damped motion takes over soon
            limit = min(limit, KNOWN_SNAP_ITERATIONS)
        u = displacement
        first_error = 0.0
        largest_error = None if dynamic is None else dynamic.largest_error
        round_off_step = ROUND_OFF_STEP * float(np.abs(self.domain.mesh.points).max())
        last_step = math.inf
        base, step, descent = u, None, 0.0   # the last Newton update `step` from `base`, phi'(0) (line search)
        bisections, alpha, low, high = 0, 1.0, 0.0, 1.0
        iteration = 0   # Newton updates so far (line-search points do not count)
        border, axial = self._axial, self._axial_values   # generalized plane strain: its terms are unknowns too
        axial_base, axial_step, first_axial = axial, 0.0, None
        while True:
            self.n_newton_iterations += 1
            if elastic is not None:
                internal = elastic[1] @ u
                if material.expands:
                    internal -= material.thermal_force
            else:
                deformation = assembler.deformation(u)
                if border is not None:
                    border.add_to(deformation, axial)
                try:
                    first, moduli, trial, cauchy = self._points.evaluate(deformation, self._history, material)
                except FloatingPointError as exc:
                    raise (_NotConverged if largest_error is None else _PoorStart)(str(exc)) from None
                internal = assembler.force(first)
            contact_force = np.zeros(assembler.n_vector)
            contacts, contact_tangents = [], []
            for contact in self.contacts:
                try:
                    force, contact_tangent, record = contact.evaluate(u, t, assembler.n_vector, motion_scale)
                except ContactSearchStale as exc:
                    raise (_NotConverged if largest_error is None else _PoorStart)(str(exc)) from None
                contact_force += force
                contacts.append(record)
                contact_tangents.append(contact_tangent)   # built below, only where a tangent is factorised
            balance = internal - contact_force - external
            residual = weight * balance
            scale = max(np.linalg.norm(internal), np.linalg.norm(external), np.linalg.norm(contact_force),
                        thermal_scale)
            acceleration = velocity = None
            reactions = balance
            if dynamic is not None:
                inertia, acceleration, velocity, end_forces = dynamic.terms(u)
                residual = residual + inertia
                reactions = balance + end_forces
                scale = max(scale, np.linalg.norm(inertia))
            error = float(np.linalg.norm(residual[free]))
            if largest_error is not None:
                if not error <= largest_error:
                    raise _PoorStart('the predicted displacement is a poor start')
                dynamic.largest_error = largest_error = None   # judged once per step
            if not math.isfinite(error):
                raise _NotConverged('non-finite residual')
            if step is None:
                first_error = error
            scale = max(scale, first_error)
            plane = True   # generalized plane strain: the force and moments balance too
            if border is not None:
                scale = max(scale, border.force_scale(cauchy))
                axial_balance, axial_size = border.balance(first, motion_scale,
                                                           material.thermal_first if material.expands else None)
                first_axial = np.abs(axial_balance) if first_axial is None else first_axial
                plane = bool(np.all(np.abs(axial_balance)
                                    <= self.tolerance * np.maximum(axial_size, first_axial)))
            if (error <= self.tolerance * scale and plane) or last_step <= round_off_step:
                return SimpleNamespace(u=u, internal=internal, contact_force=contact_force, contacts=contacts,
                                       trial=trial, cauchy=cauchy, deformation=deformation, acceleration=acceleration,
                                       velocity=velocity, reactions=reactions, scale=scale, axial=axial)
            if iteration == limit:
                raise _NotConverged(f'residual {error:.3g} above the target {self.tolerance * scale:.3g} (tolerance x '
                                    f'force scale {scale:.3g}) after {iteration} iterations'
                                    f"{'' if plane else '; the axial force or moment is not balanced'}")
            if descent < 0.0 and bisections < LINE_SEARCH_BISECTIONS:
                slope = float(residual[free] @ step)
                if border is not None:
                    slope += weight * float(axial_balance @ axial_step)
                kept = LINE_SEARCH_CURVATURE * -descent   # |phi'| at which a point is kept (alpha 1: any phi' below)
                if slope > kept or (alpha < 1.0 and slope < -kept):
                    low, high = (alpha, high) if slope <= 0.0 else (low, alpha)
                    alpha = 0.5 * (low + high)
                    bisections += 1
                    self.n_line_search_steps += 1
                    u = base.copy()
                    u[free] += alpha * step
                    if border is not None:
                        axial = axial_base + alpha * axial_step
                    continue
            base, axial_base = u, axial
            bisections, alpha, low, high = 0, 1.0, 0.0, 1.0
            if elastic is not None:
                data = weight * elastic[0]   # a new array: the contact blocks are added to it
                if dynamic is not None:
                    data += dynamic.base_data
            else:
                data = None if dynamic is None else dynamic.base_data.copy()
                data = assembler.tangent_data(moduli, scale=weight, data=data)
            # one (members, blocks) entry per extra group, in _contact_groups order
            group_blocks = [entry for contact_tangent in contact_tangents for entry in contact_tangent()]
            for index, (members, contact_blocks) in enumerate(group_blocks):
                assembler.add_blocks(data, index, weight * contact_blocks, members)
            reduced = assembler.pattern.reduced(data)
            update = self.system.solve_tangent_reduced(reduced, -residual[free])
            if not np.all(np.isfinite(update)):
                raise _NotConverged('non-finite Newton update')
            update = self._with_load_stiffness(update, reduced, -residual[free], weight, contacts)
            if border is not None:
                coupling, corner = border.border(moduli)
                update, axial_step = self._bordered_update(
                    update, reduced, weight * coupling[free], weight * corner, weight * axial_balance, weight, contacts)
            last_step = float(np.abs(update).max(initial=0.0))
            step = update
            descent = float(residual[free] @ update)   # phi'(0) = -du^T K du: < 0 for a positive definite tangent
            if border is not None:
                descent += weight * float(axial_balance @ axial_step)
                axial = axial + axial_step
            if damped and descent > 0.0:
                raise _NotConverged('the damped tangent is not positive definite')
            if self._trace is not None:
                self._trace.note(u - self._u, free, update, descent)
            iteration += 1
            u = u.copy()
            u[free] += update

    def _bordered_update(self, update, reduced, coupling, corner, balance, weight, contacts) -> tuple:
        """(du, de) of a Newton step with the terms of generalized plane strain (axial_strain.py)."""
        def solve(rhs):
            return self._with_load_stiffness(self.system.solve_last_tangent(rhs), reduced, rhs, weight, contacts)
        try:
            update, step = self._axial.bordered_update(update, solve, coupling, corner, balance)
        except np.linalg.LinAlgError:
            raise _NotConverged('singular tangent of the out-of-plane strain') from None
        if not (np.all(np.isfinite(update)) and np.all(np.isfinite(step))):
            raise _NotConverged('non-finite Newton update')
        return update, step

    def _commit(self, solution, external, material, dynamic):
        """Accept a converged increment: displacement, history, temperature, point stresses, contact states, dynamic
        state and the system's solution (reactions)."""
        u_before, deformation_before = self._u, self._deformation
        self._u, self._axial_values = solution.u, solution.axial
        self._history = self._shown_history = solution.trial
        self._rise, self._swollen = material.rise_end, material.swelling
        if self._elastic is not None:   # _newton ran on K u: the point values of the committed state only
            self._deformation = self._assembler.deformation(solution.u)
            self._cauchy = self._points.elastic_stress(self._deformation, material)
        else:
            self._cauchy = solution.cauchy
            self._deformation = solution.deformation
        if self._points.mixed_kinematics:
            rotation = self._points.small_strain_rotation(self._deformation)
            if rotation > ROTATION_LIMIT:
                model_check_of(self.domain).warn(
                    f'{self._label()}: a small-strain material turns by {rotation:.3g} rad beside a hyperelastic one',
                    f'its strain is linear in the displacement, so the rotation alone adds a spurious strain of about '
                    f'{0.5 * rotation * rotation:.2g}; give that body a hyperelastic law too (reported once)',
                    key=(self.name, 'mixed kinematics'))
        for contact, record in zip(self.contacts, solution.contacts):
            contact.accept(record)
        if dynamic is not None:
            self._v, self._a = solution.velocity, solution.acceleration
            if self._turning_loss is not None:
                work = 0.5 * float((self._internal0 + solution.internal) @ (solution.u - u_before))
                self._turning_loss.add_step(deformation_before, self._deformation, dynamic.dt, work,
                                            0.5 * float(self._v @ (self._mass[1] @ self._v)))
            self._internal0, self._contact0, self._external0 = solution.internal, solution.contact_force, external
        self.system.accept_solution(solution.u.reshape(-1, self.system.components), external,
                                    residual=solution.reactions)
        if self.point_holds:
            pushes = np.linalg.norm(solution.contact_force.reshape(-1, self.system.components), axis=1)
            self._contact_size, self._force_scale = float(pushes.sum()), float(solution.scale)
        self.n_increments += 1
        self._at_reference = False
        self._outputs = None

    # --- outputs -------------------------------------------------------------------

    def error_indicator(self):
        """eta^2 per mesh element of the committed state for mesh refinement (solid_indicators: jumps of the nominal
        traction over edges, 3D: faces); ValueError before a solve."""
        from .solid_indicators import nonlinear_solid_indicator
        return nonlinear_solid_indicator(self)

    def _ensure_outputs(self) -> dict:
        """{output name: host values}: nodal ones on the full-mesh dof map, element ones per mesh element (0 off the
        solid)."""
        if self._outputs is not None:
            return self._outputs
        system, assembler = self.system, self._assembler
        outputs = {}
        rows = system.dofs.global_ids
        for prefix, vector in (('u', self._u), ('v', self._v)):
            full = np.zeros((system.n_global, COMPONENTS))
            full[rows] = vector.reshape(-1, COMPONENTS)
            outputs[f'{prefix}_x'], outputs[f'{prefix}_y'] = full[:, 0], full[:, 1]
        outputs['u_abs'] = np.hypot(outputs['u_x'], outputs['u_y'])
        stress = assembler.element_means(self._cauchy)
        for name, (i, j) in _STRESS_PAIRS.items():
            outputs[name] = stress[:, i, j]
        outputs['von_mises'] = assembler.element_means(constitutive.von_mises(self._cauchy))
        outputs['pressure'] = -np.trace(stress, axis1=1, axis2=2) / 3.0
        strain = assembler.element_means(self._points.strains(self._deformation))
        for name, (i, j) in _STRAIN_PAIRS.items():
            outputs[name] = strain[:, i, j]
        self._add_material_outputs(outputs)
        self._outputs = outputs
        return outputs

    def _add_material_outputs(self, outputs) -> None:
        """The history outputs (0 where a law keeps no such history) and the temperature change, per element."""
        for output in HISTORY_OUTPUTS:
            outputs[output] = self.element_history(output)
        outputs['temperature_rise'] = (np.zeros(self.domain.n_elements) if self._rise is None
                                       else np.where(self._solid, self._rise, 0.0))

    def fem_field(self, component) -> tuple:
        """(Lagrange DofMap, host values): nodal outputs on the full-mesh P1 / P2 map, element outputs on the P0 map."""
        if component not in FIELD_INFOS and component not in checked_fields(self):
            raise ValueError(f"{self._label()} has no field '{component}'")
        if self._assembler is None:
            raise RuntimeError(f'{self._label()}: not assembled yet')
        if component in FATIGUE_FIELDS:   # of the whole run, never kept with the shown state
            values = fatigue_field(self, component)
        else:
            values = (self._derived_output(component, 2) if component in STRESS_MEASURES_2D + SAFETY_FIELDS
                      else self._ensure_outputs()[component])
        if component in NODAL_OUTPUTS:
            return self.system.full_dofs, values
        return self._p0_dofs(), values

    def _p0_dofs(self):
        if self._element_map is None:
            self._element_map = lagrange_dofs(self.domain.mesh, 0)
        return self._element_map

    def _record_averages(self, t, replace_same_time) -> None:
        """Sample every add_average at time t."""
        for index, (probe, mask) in enumerate(self._averages):
            weights = self._average_weights.get(index)
            if weights is None:
                volumes = np.where(mask, self._assembler.element_volumes(), 0.0)
                total = float(volumes.sum())
                if not total > 0.0:
                    raise ValueError(f'{self._label()}: an average of {probe.field_component} covers no solid element')
                weights = self._average_weights[index] = volumes / total
            values = self.fem_field(probe.field_component)[1]
            probe.record_value(np.float32(weights @ values), t, replace_same_time)

    def element_history(self, output) -> np.ndarray:
        """(n_elements,) element means of a HISTORY_OUTPUTS field, 0 off the solid and where a law keeps no such
        history."""
        values = self._points.history_values(self._shown_history, HISTORY_OUTPUTS[output])
        return np.zeros(self.domain.n_elements) if values is None else self._assembler.element_means(values)

    def element_volumes(self) -> np.ndarray:
        """(n_elements,) volume of the undeformed solid elements (planar: per m of depth), 0 elsewhere."""
        return self._assembler.element_volumes()

    def _record_probes(self, t, replace_same_time):
        if self._solved:
            record_fatigue(self, t)
            record_reactions(self, t)
        if self._averages and self._assembler is not None:
            self._record_averages(t, replace_same_time)
        for probe, value in self._sampled_probes():
            probe.record_value(np.float32(value), t, replace_same_time)

    def _sampled_probes(self) -> list:
        """[(probe, its value in the shown state)] of the point probes."""
        if not self.probes or self._assembler is None:
            return []
        outputs, sampled = self._ensure_outputs(), []
        node_means = {}

        def side_mean(name, elements):
            if name in STRESS_MEASURES_2D:
                return plane_measure(name, *(outputs[component][elements].mean() for component in STRESS_COMPONENTS_2D))
            return outputs[name][elements].mean()
        for probe in self.probes:
            name = probe.field_component
            sided = (None if name in NODAL_OUTPUTS
                     else self.node_side_value(name, probe.ix, lambda elements: side_mean(name, elements)))
            if sided is not None:   # on an outline between bodies
                value = sided
            elif name in NODAL_OUTPUTS:
                value = outputs[name][probe.ix]   # nodes come first in the full-mesh numbering
            elif name in STRESS_MEASURES_2D:   # of the node means of the stress components
                for component in STRESS_COMPONENTS_2D:
                    if component not in node_means:
                        node_means[component] = self._node_mean(outputs[component])
                value = plane_measure(name, *(node_means[component][probe.ix] for component in STRESS_COMPONENTS_2D))
            else:
                if name not in node_means:
                    node_means[name] = self._node_mean(outputs[name])
                value = node_means[name][probe.ix]
            sampled.append((probe, value))
        return sampled

    def _node_mean(self, element_values) -> np.ndarray:
        """(n_points,) mean of per-element values over the solid elements at each mesh node."""
        mesh = self.domain.mesh
        corners = mesh.triangles[self.system.dofs.elements][:, :3].ravel()
        values = np.repeat(np.asarray(element_values)[self.system.dofs.elements], 3)
        counts = np.bincount(corners, minlength=mesh.n_points)
        return np.bincount(corners, weights=values, minlength=mesh.n_points) / np.maximum(counts, 1)
