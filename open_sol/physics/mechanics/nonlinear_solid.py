"""Nonlinear 2D solid on triangle meshes (type nonlinear_solid, definition_nonlinear_solid.py): vector Lagrange P1 / P2,
planar plane strain or axisymmetric (r, z), one material model per physics (constitutive.py: linear elastic,
compressible neo-Hookean, Mooney-Rivlin, J2 plasticity with isotropic + kinematic hardening, Norton / Garofalo creep),
total-Lagrangian Newton on one fixed tangent pattern (fem.finite_strain) with recursive step halving, contact with rigid
planes and circles (contact.py) and between deformable boundaries (contact_pair.py, mortar), with Coulomb friction, and
time integration: quasi-static (history and creep advance with t) or
implicit dynamics with the consistent mass and Rayleigh damping by Newmark (average acceleration) or generalised-alpha
(Chung-Hulbert, rho_infinity). Host numpy assembly, or the device element kernels of finite_strain_kernels.py on the gpu
backend with a cuDSS solver (`_uses_device_kernels`); tangents factorised by the 'linear' sparse_direct runtime through
system_fem.ElasticFEMSystem (holds, free set, rigid-motion check, reactions)."""
# Stationary: the loads, prescribed displacements and plane motions at t are ramped over load_steps increments (load
# factor s = k / load_steps; creep inactive: dt = 0). time_dependent: one step per runner step [t, t + dt] (t + dt values
# of every time function: an implicit step needs its end loads; features hand callables of t, not follow_time setters).
# Dynamics (generalised-alpha, Newmark: alpha_m = alpha_f = 0, gamma 1/2, beta 1/4): unknown u1, a1 and v1 by the
# Newmark relations, R = M a_(1-am) + C v_(1-af) + (1 - af)(f_int - f_c)(u1) + af (f_int - f_c)_0 - [(1 - af) f_ext1
# + af f_ext0], J = (1 - am) / (beta dt^2) M + (1 - af) gamma / (beta dt) C + (1 - af)(K_T + K_c); C = alpha_M M +
# beta_K K0 with K0 the model's tangent at the reference state; a0 from M_ff a0 = (f_ext - f_int + f_c)_f at the first
# step (held dofs start at rest). Convergence: |R_f| <= tolerance x max(|f_int|, |f_ext|, |f_c|, |inertia|, |R_f of
# the solve's first iteration|), the forces over all dofs (reactions give the scale of displacement-driven loads); the
# first residual keeps the scale when every force vanishes at the solution (a body moved rigidly by its holds before it
# touches anything: f_int is round-off, and so would the target be). Or the last update moved no dof by more than
# ROUND_OFF_STEP x the largest node coordinate: the residual sits at its round-off floor (stiff contact: penalty x
# coordinate x machine epsilon per node; a contact round starting at a converged state with one node just touching), so
# no iteration can lower it; an update that small is round-off of the coordinates, not a loose criterion. Line
# search: R is the gradient of a potential (symmetric tangents: frozen friction bounds, multipliers fixed within a
# solve), phi'(alpha) = R(u + alpha du) . du along an update du; when du descends (phi'(0) < 0) and the full update
# overshoots the minimum (phi'(1) > LINE_SEARCH_CURVATURE |phi'(0)|), the step is bisected on the sign of phi' until
# |phi'| <= LINE_SEARCH_CURVATURE |phi'(0)| (at most LINE_SEARCH_BISECTIONS times); the next Newton step starts there.
# The potential then falls at every step, so Newton cannot cycle: without it a frozen-bound friction solve cycled
# between two states forever (a node slipping one way gets no tangential stiffness, the full step carries it past the
# narrow stick band, eps_T x band = mu pbar, to slip the other way; |R| alone falls on one of the two steps).
# Reactions: the end-of-step residual at the held dofs (inertia and damping included).
# Contacts follow the protocol of contact.py: rounds of Newton solves (Uzawa updates, frozen friction bounds) run while
# any contact needs_rounds; every increment starts by refresh_candidates at its predicted displacement (a changed
# candidate set rebuilds the pattern, and the elastic stiffness and dynamic mass / damping data with it, never
# mid-Newton); a stale search inside Newton (contact.ContactSearchStale) cuts the increment like a Newton failure.
# linear_elastic: K is assembled once per pattern (_elastic), f_int = K u and the tangent K + contact blocks, so an
# iteration does no element work; the point strains and stresses are evaluated by _commit.
# Device kernels (_uses_device_kernels): force(u) replaces deformation + evaluate + force, tangent_data() the tangent at
# that u (only where Newton factorises, its values handed to cuDSS on the device); history and Cauchy stress live there,
# the host copies (_shown_history, _cauchy, _deformation) are None after a commit until _point_state fills them. Loads,
# norms, line search, inertia terms and contacts stay on the host; contact blocks are uploaded and added to the tangent.
import math
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.dofs import lagrange_dofs
from ...fem.elasticity import COMPONENTS, assemble_edge_traction
from ...fem.finite_strain import FiniteStrainAssembler
from ...fem.renderer import FEMFieldRenderer
from . import constitutive
from .contact import ContactSearchStale, RigidPlaneContact
from .contact_pair import MortarContactPair
from .finite_strain_kernels import KERNEL_MODELS, FiniteStrainKernels
from .system_fem import ElasticFEMSystem

DISCRETIZATIONS = {'quadratic': 2, 'linear': 1}
GEOMETRIES = ('planar', 'axisymmetric')
TIME_INTEGRATIONS = ('quasi_static', 'newmark', 'generalized_alpha')
DYNAMIC_INTEGRATIONS = ('newmark', 'generalized_alpha')
_AXIS_TOLERANCE = 1e-9   # x_lo within this fraction of the window size of r = 0: the axis (u_r held)
ROUND_OFF_STEP = 1e-14   # Newton update / largest node coordinate below which the residual is at round-off (header)
LINE_SEARCH_BISECTIONS = 8     # bisections of a Newton update that overshoots the potential's minimum (header)
LINE_SEARCH_CURVATURE = 0.5    # |phi'(alpha)| / |phi'(0)| at which a line-search point is kept (header)
_MODEL_PARAMETERS = {
    'j2_plasticity': ('yield_stress', 'isotropic_hardening', 'kinematic_hardening'),
    'mooney_rivlin': ('c10', 'c01', 'bulk_modulus'),
    'norton_creep': ('creep_coefficient', 'creep_exponent'),
    'garofalo_creep': ('creep_coefficient', 'creep_exponent', 'creep_reference_stress'),
}

FIELD_INFOS = {info.name: info for info in (
    FieldInfo('u_abs', 'Displacement magnitude', unit='m', primary=True),
    FieldInfo('u_x', 'Displacement x', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_y', 'Displacement y', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('v_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r'),
    FieldInfo('v_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r'),
    FieldInfo('stress_xx', 'Cauchy stress xx', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('stress_yy', 'Cauchy stress yy', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('stress_xy', 'Cauchy stress xy', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('stress_zz', 'Cauchy stress zz', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('von_mises', 'von Mises stress', unit='Pa', cmap='inferno'),
    FieldInfo('pressure', 'Pressure', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('strain_xx', 'Strain xx', unit='1', signed=True, cmap='RdBu_r'),
    FieldInfo('strain_yy', 'Strain yy', unit='1', signed=True, cmap='RdBu_r'),
    FieldInfo('strain_xy', 'Strain xy', unit='1', signed=True, cmap='RdBu_r'),
    FieldInfo('strain_zz', 'Strain zz', unit='1', signed=True, cmap='RdBu_r'),
    FieldInfo('equivalent_plastic_strain', 'Equivalent plastic strain', unit='1', cmap='inferno'),
    FieldInfo('equivalent_creep_strain', 'Equivalent creep strain', unit='1', cmap='inferno'),
)}
NODAL_OUTPUTS = ('u_abs', 'u_x', 'u_y', 'v_x', 'v_y')
ELEMENT_OUTPUTS = tuple(name for name in FIELD_INFOS if name not in NODAL_OUTPUTS)
_STRESS_PAIRS = {'stress_xx': (0, 0), 'stress_yy': (1, 1), 'stress_xy': (0, 1), 'stress_zz': (2, 2)}
_STRAIN_PAIRS = {'strain_xx': (0, 0), 'strain_yy': (1, 1), 'strain_xy': (0, 1), 'strain_zz': (2, 2)}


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


class _NotConverged(Exception):
    """A Newton loop of one increment failed (the caller halves the increment)."""


class NonlinearSolidPhysics(PhysicsSolver):
    """See the module docstring. Features: hold_edges (prescribed u_x / u_y as callables of t, None = free),
    add_traction (nominal: per reference area, fixed direction), add_body_force (per reference volume), add_contact
    (RigidPlaneContact), add_contact_pair (MortarContactPair), add_node_probe; reaction(region) of a SupportRegion. material_parameters: the model's own
    constants (constitutive.Parameters names, plain numbers)."""

    material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}

    def __init__(self, domain, material_model='linear_elastic', material_parameters=None, geometry='planar',
                 discretization='quadratic', stepping=False, time_integration='quasi_static', time_step=1e-3,
                 rho_infinity=0.8, rayleigh_alpha=0.0, rayleigh_beta=0.0, load_steps=1, tolerance=1e-8,
                 max_iterations=25, max_cuts=6, contact_iterations=20, contact_tolerance=1e-4, linear_solver=None):
        if material_model not in constitutive.MODELS:
            raise ValueError(f"material_model must be one of {', '.join(constitutive.MODELS)}, got {material_model!r}")
        if geometry not in GEOMETRIES or discretization not in DISCRETIZATIONS:
            raise ValueError(f'geometry must be one of {GEOMETRIES} and discretization one of '
                             f'{tuple(DISCRETIZATIONS)}, got {geometry!r}, {discretization!r}')
        if time_integration not in TIME_INTEGRATIONS:
            raise ValueError(f"time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got {time_integration!r}")
        if stepping and not (math.isfinite(float(time_step)) and float(time_step) > 0.0):
            raise ValueError(f'time_step must be finite and > 0 [s], got {time_step!r}')
        if not 0.0 <= float(rho_infinity) <= 1.0:
            raise ValueError(f'rho_infinity must lie in [0, 1], got {rho_infinity!r}')
        if float(rayleigh_alpha) < 0.0 or float(rayleigh_beta) < 0.0:
            raise ValueError(f'Rayleigh coefficients must be >= 0, got {rayleigh_alpha!r}, {rayleigh_beta!r}')
        if int(load_steps) < 1 or int(max_iterations) < 1 or int(max_cuts) < 0 or int(contact_iterations) < 1:
            raise ValueError('load_steps, max_iterations and contact_iterations must be >= 1, max_cuts >= 0')
        if not (float(tolerance) > 0.0 and float(contact_tolerance) > 0.0):
            raise ValueError('tolerance and contact_tolerance must be > 0')
        self.material_model = material_model
        self._model_constants = self._checked_constants(material_model, dict(material_parameters or {}))
        self.axisymmetric = geometry == 'axisymmetric'
        self.order = DISCRETIZATIONS[discretization]
        self.stepping = bool(stepping)
        self.time_integration = time_integration
        self.dynamic = self.stepping and time_integration in DYNAMIC_INTEGRATIONS
        self.time_step = float(time_step)
        self._alpha_m, self._alpha_f, self._gamma, self._beta = time_parameters(time_integration, rho_infinity)
        self.rayleigh = (float(rayleigh_alpha), float(rayleigh_beta))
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
        self.n_kernel_tangents = 0   # element tangents by the device kernels (_uses_device_kernels)
        self.prepare(domain)

    @staticmethod
    def _checked_constants(model, values) -> dict:
        """The model's constants as floats; ValueError for a missing or out-of-range one."""
        names = _MODEL_PARAMETERS.get(model, ())
        missing = [name for name in names if values.get(name) is None]
        if missing:
            raise ValueError(f"material_model {model} needs {', '.join(missing)}")
        constants = {name: float(values[name]) for name in names}
        if model == 'j2_plasticity' and not (constants['yield_stress'] > 0.0 and constants['isotropic_hardening'] >= 0.0
                                             and constants['kinematic_hardening'] >= 0.0):
            raise ValueError('j2_plasticity needs yield_stress > 0 and hardening moduli >= 0')
        if model == 'mooney_rivlin' and not (constants['c10'] + constants['c01'] > 0.0 and constants['c10'] >= 0.0
                                             and constants['c01'] >= 0.0 and constants['bulk_modulus'] > 0.0):
            raise ValueError('mooney_rivlin needs c10, c01 >= 0 with c10 + c01 > 0 and bulk_modulus > 0')
        if model in constitutive.CREEP and not (constants['creep_coefficient'] >= 0.0
                                                and constants['creep_exponent'] >= 1.0):
            raise ValueError('creep needs creep_coefficient >= 0 and creep_exponent >= 1')
        if model == 'garofalo_creep' and not constants['creep_reference_stress'] > 0.0:
            raise ValueError('garofalo_creep needs creep_reference_stress > 0')
        return constants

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
        self._holds = []          # (dof mask (n_global, 2), (u_x(t) or None, u_y(t) or None))
        self._tractions = []      # (mesh edges, t_x(t), t_y(t)) [Pa]
        self._body_forces = []    # (host bool element mask, f_x(t), f_y(t)) [N/m^3]
        self.contacts = []
        self.probes = []
        self._assembler = None
        self._kernels = None      # finite_strain_kernels.FiniteStrainKernels (_uses_device_kernels), else None: host
        self._dirty = True
        self._solved = False
        self.time = 0.0
        self._outputs = None      # name -> host values of the shown state (lazy)
        self._element_map = None  # P0 DofMap (fem_field of element outputs)
        x0, _, x1, _ = domain.mesh.window
        if self.axisymmetric and abs(x0) <= _AXIS_TOLERANCE * max(abs(x1 - x0), 1e-300):
            system = self.system
            system.hold(system.global_ids_of_edges(system.face_edges('x_lo')), u_x=0.0)

    def finalize(self) -> None:
        """Assemble once (fails early on a solid region that can move as a rigid body)."""
        self._assemble()

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            if self._solved:
                raise ValueError(f'{self._label()}: its materials changed after a solve; the deformation history '
                                 'cannot follow a re-assembly (no state- or time-dependent youngs_modulus, '
                                 'poisson_ratio or rho)')
            self._dirty = True

    def dt_limit(self) -> float:
        return self.time_step if self.stepping else math.inf

    def state(self) -> dict:
        return {}

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary (dt None / inf): the load-stepped solve at t once (probes sampled); time_dependent (finite dt, the
        stepping mode): one quasi-static or dynamic step to t + dt, probes sampled at t + dt."""
        t = 0.0 if t is None else float(t)
        finite = dt is not None and math.isfinite(dt)
        if not finite or not self.stepping:
            quasi_static_step(t, dt, not self._solved and not self.stepping, lambda: self._stationary_solve(t),
                              self._record_probes)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a time step needs dt > 0, got {dt}')
        if self._dirty:
            self._assemble()
        end = t + float(dt)
        increment = self._dynamic_increment if self.dynamic else self._quasi_static_increment
        self._march(t, end, 0, increment)
        self.time = end
        self._solved = True
        self._record_probes(end, False)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self):
        return f't = {self.time:.6g} s' if self.stepping else None

    def work_counters(self) -> dict:
        """Newton iterations (residual evaluations), accepted increments (load steps, time steps and their halves),
        step cuts, augmented-Lagrangian contact rounds, Newton line-search points and tangents built by the device
        element kernels (0: the host route); the tangent factorisations count on the
        'linear' runtime (scripts without one: its fem_ counters here)."""
        counters = {'newton_iterations': self.n_newton_iterations, 'increments': self.n_increments,
                    'step_cuts': self.n_step_cuts, 'contact_rounds': self.n_contact_rounds,
                    'line_search_steps': self.n_line_search_steps, 'kernel_tangents': self.n_kernel_tangents}
        if self.linear_solver is None and self.system.runtime.n_factorizations:
            counters.update({f'fem_{name}': value for name, value in self.system.linear_solver.work_counters().items()
                             if name != 'back_end'})
        return counters

    def solution_state(self, materials=False) -> dict:
        """SolutionStateSolver: host copies of the shown state (displacement, velocity, point stresses, strains and
        history, time)."""
        if self._assembler is None or not self._solved:
            return {}
        self._point_state()
        history = self._history if self._kernels is None else self._shown_history
        return {'u': self._u.copy(), 'v': self._v.copy(), 'cauchy': self._cauchy.copy(),
                'deformation': self._deformation.copy(), 'time': self.time,
                'history': {name: value.copy() for name, value in history.items()}}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self._u, self._v = state['u'].copy(), state['v'].copy()
        self._cauchy, self._deformation = state['cauchy'].copy(), state['deformation'].copy()
        self._shown_history = {name: value.copy() for name, value in state['history'].items()}
        self.time = state['time']
        self._outputs = None

    # --- features --------------------------------------------------------------

    def hold_edges(self, edges, u_x=None, u_y=None) -> np.ndarray:
        """Hold u_x / u_y [m] (callables of t or numbers; None = free) on every dof of mesh edges (later holds win);
        returns the held dof mask (n_global, 2)."""
        values = tuple(None if value is None else (value if callable(value) else _constant(value))
                       for value in (u_x, u_y))
        system = self.system
        mask = system.hold(system.global_ids_of_edges(edges), *(None if value is None else 0.0 for value in values))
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
        """Result table of a rigid_contact / contact_pair feature (contact.CONTACT_TABLE_COLUMNS)."""
        from .contact import CONTACT_TABLE_COLUMNS
        row = contact.table_row()
        unit = self.force_unit
        return {'kind': 'table', 'columns': list(CONTACT_TABLE_COLUMNS),
                'units': ['', unit, unit, unit, 'm', 'Pa', 'm', unit, 'm'], 'rows': [row],
                **dict(zip(CONTACT_TABLE_COLUMNS[1:], row[1:]))}

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """Solid elements (youngs_modulus > 0 in the window), the system's linear K (free set, rigid-motion check),
        the contact points, the finite-strain assembler with the contacts' blocks on its pattern, per-point material
        constants, the reference state, load vectors and (dynamics) mass, damping and the starting state."""
        if self._solved:
            raise ValueError(f'{self._label()}: a re-assembly after a solve would drop the deformation history')
        materials = self.domain.materials
        youngs = np.asarray(to_host(materials.youngs_modulus), dtype=np.float64)
        poisson = np.asarray(to_host(materials.poisson_ratio), dtype=np.float64)
        solid = self._window & (youngs > 0.0)
        if not solid.any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0')
        if np.any((poisson[solid] <= -1.0) | (poisson[solid] >= 0.5)):
            raise ValueError(f'{self._label()}: poisson_ratio must lie in (-1, 0.5) on every solid element')
        shear = youngs / (2.0 * (1.0 + poisson))
        lame = np.where(solid, youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * np.where(solid, poisson, 0.0))), 0.0)
        coefficients = {'c11': lame + 2.0 * shear, 'c12': lame, 'c22': lame + 2.0 * shear, 'c66': shear}
        if self.axisymmetric:
            coefficients.update(c13=lame, c23=lame, c33=lame + 2.0 * shear)
        system = self.system
        system.assemble(coefficients, solid)
        dofs = system.dofs
        for contact in self.contacts:
            contact.bind(dofs, system.full_dofs, system.n_global, self.axisymmetric, float(youngs[solid].max()))
        # curved obstacles and mortar pairs add geometric stiffness (p H_g, q H_s): an indefinite tangent, LDL^T
        system.linear_solver.positive_definite = not any(contact.curved for contact in self.contacts)
        assembler = FiniteStrainAssembler(dofs, self.axisymmetric, free=system.free, extra_groups=self._contact_groups())
        self._assembler = assembler
        elements = assembler.point_elements()
        self._parameters = constitutive.Parameters(youngs_modulus=youngs[elements], poisson_ratio=poisson[elements],
                                                   **self._model_constants)
        self._history = constitutive.initial_history(self.material_model, assembler.n_points)
        self._shown_history = self._history
        n_vector = assembler.n_vector
        self._u = np.zeros(n_vector)
        self._v = np.zeros(n_vector)
        self._a = None
        self._deformation = assembler.deformation(self._u)
        self._cauchy = np.zeros((assembler.n_points, 3, 3))
        self._elastic_stiffness()
        self._kernels = self._device_kernels()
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
        self._internal0 = self._contact0 = self._external0 = None
        self._outputs = None
        self._dirty = False

    def _contact_groups(self) -> list:
        """Extra pattern groups of every contact, in contact order (_newton adds their blocks in the same order)."""
        return [group for contact in self.contacts for group in contact.groups]

    def _uses_device_kernels(self) -> bool:
        """The one switch between the device element kernels and the host evaluation: the gpu backend with a cuDSS
        'linear' solver, a material model with a kernel (every one but linear_elastic, which keeps K), and no mortar
        contact pair (it rebuilds the pattern per increment and its blocks are member subsets: host)."""
        return (self.system.device_tangent and self.material_model in KERNEL_MODELS
                and not any(isinstance(contact, MortarContactPair) for contact in self.contacts))

    def _device_kernels(self):
        """FiniteStrainKernels of the assembled model at rest, None on the host route."""
        if not self._uses_device_kernels():
            return None
        return FiniteStrainKernels(self._assembler, self.material_model, self._parameters)

    def _elastic_stiffness(self) -> None:
        """_elastic = (pattern data, host CSR) of the constant stiffness of linear_elastic on the assembler's current
        pattern (f_int = K u in _newton), None for every other model."""
        self._elastic = None
        if self.material_model == 'linear_elastic':
            data = self._assembler.tangent_data(self._reference_moduli())
            self._elastic = (data, self._assembler.pattern.full(data))

    def _dynamic_matrices(self) -> None:
        """Mass and Rayleigh damping (pattern data, host CSR) on the assembler's current pattern (after
        _elastic_stiffness)."""
        assembler = self._assembler
        mass_data = assembler.mass_data(self._density)
        damping_data = None
        alpha, beta = self.rayleigh
        if alpha > 0.0 or beta > 0.0:
            damping_data = alpha * mass_data
            if beta > 0.0 and self._elastic is not None:
                damping_data = damping_data + beta * self._elastic[0]
            elif beta > 0.0:
                damping_data = assembler.tangent_data(self._reference_moduli(), scale=beta, data=damping_data)
        self._mass = (mass_data, assembler.pattern.full(mass_data))
        self._damping = None if damping_data is None else (damping_data, assembler.pattern.full(damping_data))
        if self._kernels is not None:
            self._kernels.set_dynamic_matrices(mass_data, damping_data)

    def _refresh_contacts(self, predicted) -> None:
        """Contact candidate search at the start of an increment (predicted displacement); a changed candidate set
        rebuilds the tangent pattern and the constant matrices on it (elastic stiffness; dynamics: mass, damping)."""
        changed = False
        for contact in self.contacts:
            changed = contact.refresh_candidates(predicted) or changed
        if changed:
            if self._kernels is not None:
                raise RuntimeError(f'{self._label()}: a contact changed the tangent pattern of the device kernels '
                                   '(_uses_device_kernels must exclude it)')
            self._assembler.set_extra_groups(self._contact_groups())
            self._elastic_stiffness()
            if self._density is not None:
                self._dynamic_matrices()

    def _reference_moduli(self) -> np.ndarray:
        """(n_points, k, k) tangent of the material model at the reference state (F = I in the layout of the assembler's
        deformation rows, initial history)."""
        identity = constitutive.identity(self._deformation.shape[1], self._assembler.n_points)
        return constitutive.evaluate(self.material_model, identity, self._parameters, self._history, 0.0)[1]

    def _external(self, t, scale=1.0) -> np.ndarray:
        """Flat external load vector [N/m or N] of every traction and body force at time t (x scale): _loads holds (unit
        load vector, factor t -> float) per load component."""
        load = np.zeros(self._assembler.n_vector)
        for unit, value in self._loads:
            load += (scale * value(t)) * unit
        return load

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
        """Ramp every load, held value and plane motion at t over load_steps increments from the reference state."""
        if self._dirty:
            self._assemble()
        for index in range(self.load_steps):
            self._march(index / self.load_steps, (index + 1) / self.load_steps, 0,
                        lambda start, end: self._load_increment(t, end))
        self._solved = True

    def _march(self, start, end, depth, increment) -> None:
        """increment(start, end), halved recursively on a Newton failure (at most max_cuts halvings deep)."""
        try:
            increment(start, end)
        except _NotConverged as exc:
            if depth >= self.max_cuts:
                raise RuntimeError(f'{self._label()}: Newton did not converge on [{start:.6g}, {end:.6g}] after '
                                   f'{depth} step halvings ({exc}); raise max_cuts or max_iterations, use more '
                                   'load_steps / a smaller time_step, or refine the mesh') from None
            self.n_step_cuts += 1
            middle = 0.5 * (start + end)
            self._march(start, middle, depth + 1, increment)
            self._march(middle, end, depth + 1, increment)

    def _load_increment(self, t, scale):
        """Stationary increment to load factor `scale` (creep inactive)."""
        self._set_held(t, scale)
        predicted = self._with_held(self._u)
        self._refresh_contacts(predicted)
        self._increment(predicted, t, self._external(t, scale), 0.0, None, scale)

    def _quasi_static_increment(self, start, end):
        """Quasi-static increment [start, end]: loads and holds at end, history (creep) over end - start."""
        self._set_held(end)
        predicted = self._with_held(self._u)
        self._refresh_contacts(predicted)
        self._increment(predicted, end, self._external(end), end - start, None, 1.0)

    def _dynamic_increment(self, start, end):
        """Generalised-alpha / Newmark step [start, end] (module header)."""
        dt = end - start
        if self._a is None:
            self._set_held(start)
            self._refresh_contacts(self._with_held(self._u))
            self._initial_state(start)
        alpha_m, alpha_f, gamma, beta = self._alpha_m, self._alpha_f, self._gamma, self._beta
        u0, v0, a0 = self._u, self._v, self._a
        self._set_held(end)
        predicted = self._with_held(u0 + dt * v0 + 0.5 * dt * dt * a0)
        self._refresh_contacts(predicted)   # before the pattern data below
        mass_data, mass = self._mass
        damping_data, damping = self._damping if self._damping is not None else (None, None)
        committed = alpha_f * (self._internal0 - self._contact0 - self._external0)
        mass_scale = (1.0 - alpha_m) / (beta * dt * dt)
        damping_scale = (1.0 - alpha_f) * gamma / (beta * dt)
        if self._kernels is not None:
            base = self._kernels.dynamic_data(mass_scale, damping_scale)   # device data
        else:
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
        dynamic = SimpleNamespace(terms=terms, base_data=base)
        self._increment(predicted, end, external, dt, dynamic, 1.0)

    def _initial_state(self, t0):
        """Held values, internal / contact / external forces and the acceleration M_ff a0 = (f_ext - f_int + f_c - C
        v0)_f at the start of the first dynamic step (held dofs at rest)."""
        self._set_held(t0)
        self._u = self._with_held(self._u)
        assembler = self._assembler
        if self._elastic is not None:
            self._internal0 = self._elastic[1] @ self._u
        elif self._kernels is not None:
            self._internal0 = self._kernels.force(self._u, 0.0)
        else:
            first = constitutive.evaluate(self.material_model, assembler.deformation(self._u), self._parameters,
                                          self._history, 0.0, want_tangent=False)[0]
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
        mass_data = self._mass[0] if self._kernels is None else self._kernels.dynamic_data(1.0, 0.0)
        acceleration[free] = self._solve_tangent(mass_data, rhs[free])
        self._a = acceleration

    def _solve_tangent(self, data, rhs) -> np.ndarray:
        """Host free-dof solution on the matrix of pattern data (host, or the device kernels' device data: its free
        values refactorised by cuDSS without a round trip)."""
        pattern = self._assembler.pattern
        if self._kernels is None:
            return self.system.solve_tangent_reduced(pattern.reduced(data), rhs)
        return self.system.solve_tangent_device(self._kernels.reduced_values(data), pattern.reduced_indptr,
                                                pattern.reduced_indices, rhs)

    def _increment(self, displacement, t, external, history_dt, dynamic, motion_scale):
        """One increment: Newton (contacts that need rounds: augmented-Lagrangian Uzawa updates and frozen friction
        bounds, one Newton solve per round) and the commit; the contacts' multipliers and bounds are restored when it
        fails (_NotConverged)."""
        rounds = any(contact.needs_rounds for contact in self.contacts)
        saved = [contact.save() for contact in self.contacts]
        try:
            for _ in range(self.contact_iterations if rounds else 1):
                solution = self._newton(displacement, t, external, history_dt, dynamic, motion_scale)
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
                raise RuntimeError(f'{self._label()}: the contact pressures / friction tractions still change by '
                                   f'{change:.3g} (relative) after {self.contact_iterations} rounds; raise '
                                   'contact_iterations or the penalty_factor')
        except _NotConverged:
            for contact, state in zip(self.contacts, saved):
                contact.restore(state)
            raise
        self._commit(solution, external, dynamic)

    def _newton(self, displacement, t, external, history_dt, dynamic, motion_scale):
        """Newton on the free dofs from `displacement` (held values set) at time t; SimpleNamespace of the converged
        state (linear_elastic, device kernels: no point values, _commit takes them). _NotConverged on max_iterations, a
        non-finite residual / update or a material failure (inverted element, creep return)."""
        assembler, elastic, kernels = self._assembler, self._elastic, self._kernels
        deformation = moduli = cauchy = None
        trial = {}
        free = self.system.free
        weight = 1.0 if dynamic is None else 1.0 - self._alpha_f
        u = displacement
        first_error = 0.0
        round_off_step = ROUND_OFF_STEP * float(np.abs(self.domain.mesh.points).max())
        last_step = math.inf
        base, step, descent = u, None, 0.0   # the last Newton update `step` from `base`, phi'(0) (line search)
        bisections, alpha, low, high = 0, 1.0, 0.0, 1.0
        iteration = 0   # Newton updates so far (line-search points do not count)
        while True:
            self.n_newton_iterations += 1
            if elastic is not None:
                internal = elastic[1] @ u
            elif kernels is not None:
                try:
                    internal = kernels.force(u, history_dt)
                except FloatingPointError as exc:
                    raise _NotConverged(str(exc)) from None
            else:
                deformation = assembler.deformation(u)
                try:   # moduli: a function, called below only where a tangent is factorised
                    first, moduli, trial, cauchy = constitutive.evaluate(
                        self.material_model, deformation, self._parameters, self._history, history_dt,
                        want_tangent=False)
                except FloatingPointError as exc:
                    raise _NotConverged(str(exc)) from None
                internal = assembler.force(first)
            contact_force = np.zeros(assembler.n_vector)
            contacts, contact_tangents = [], []
            for contact in self.contacts:
                try:
                    force, contact_tangent, record = contact.evaluate(u, t, assembler.n_vector, motion_scale)
                except ContactSearchStale as exc:
                    raise _NotConverged(str(exc)) from None
                contact_force += force
                contacts.append(record)
                contact_tangents.append(contact_tangent)   # built below, only where a tangent is factorised
            balance = internal - contact_force - external
            residual = weight * balance
            scale = max(np.linalg.norm(internal), np.linalg.norm(external), np.linalg.norm(contact_force))
            acceleration = velocity = None
            reactions = balance
            if dynamic is not None:
                inertia, acceleration, velocity, end_forces = dynamic.terms(u)
                residual = residual + inertia
                reactions = balance + end_forces
                scale = max(scale, np.linalg.norm(inertia))
            error = float(np.linalg.norm(residual[free]))
            if not math.isfinite(error):
                raise _NotConverged('non-finite residual')
            if step is None:
                first_error = error
            scale = max(scale, first_error)
            if error <= self.tolerance * scale or last_step <= round_off_step:
                return SimpleNamespace(u=u, internal=internal, contact_force=contact_force, contacts=contacts,
                                       trial=trial, cauchy=cauchy, deformation=deformation, acceleration=acceleration,
                                       velocity=velocity, reactions=reactions)
            if iteration == self.max_iterations:
                raise _NotConverged(f'residual {error:.3g} above the target {self.tolerance * scale:.3g} (tolerance x '
                                    f'force scale {scale:.3g}) after {iteration} iterations')
            if descent < 0.0 and bisections < LINE_SEARCH_BISECTIONS:
                slope = float(residual[free] @ step)
                kept = LINE_SEARCH_CURVATURE * -descent   # |phi'| at which a point is kept (alpha 1: any phi' below)
                if slope > kept or (alpha < 1.0 and slope < -kept):
                    low, high = (alpha, high) if slope <= 0.0 else (low, alpha)
                    alpha = 0.5 * (low + high)
                    bisections += 1
                    self.n_line_search_steps += 1
                    u = base.copy()
                    u[free] += alpha * step
                    continue
            base = u
            bisections, alpha, low, high = 0, 1.0, 0.0, 1.0
            if elastic is not None:
                data = weight * elastic[0]   # a new array: the contact blocks are added to it
                if dynamic is not None:
                    data += dynamic.base_data
            elif kernels is not None:
                data = kernels.tangent_data(weight, None if dynamic is None else dynamic.base_data)
                self.n_kernel_tangents += 1
            else:
                data = None if dynamic is None else dynamic.base_data.copy()
                data = assembler.tangent_data(moduli(), scale=weight, data=data)
            # one (members, blocks) entry per extra group, in _contact_groups order
            add_blocks = assembler.add_blocks if kernels is None else kernels.add_blocks
            group_blocks = [entry for contact_tangent in contact_tangents for entry in contact_tangent()]
            for index, (members, contact_blocks) in enumerate(group_blocks):
                add_blocks(data, index, weight * contact_blocks, members)
            update = self._solve_tangent(data, -residual[free])
            if not np.all(np.isfinite(update)):
                raise _NotConverged('non-finite Newton update')
            last_step = float(np.abs(update).max(initial=0.0))
            step = update
            descent = float(residual[free] @ update)   # phi'(0) = -du^T K du: < 0 for a positive definite tangent
            iteration += 1
            u = u.copy()
            u[free] += update

    def _commit(self, solution, external, dynamic):
        """Accept a converged increment: displacement, history, point stresses, contact states, dynamic state and the
        system's solution (reactions)."""
        self._u = solution.u
        if self._kernels is not None:   # the last evaluated state is solution.u's; host copies on demand (_point_state)
            self._kernels.commit()
            self._shown_history = self._cauchy = self._deformation = None
        else:
            self._history = self._shown_history = solution.trial if solution.trial else self._history
            if self._elastic is not None:   # _newton ran on K u: the point values of the committed state only
                self._deformation = self._assembler.deformation(solution.u)
                self._cauchy = constitutive.linear_elastic_stress(self._deformation, self._parameters)
            else:
                self._cauchy = solution.cauchy
                self._deformation = solution.deformation
        for contact, record in zip(self.contacts, solution.contacts):
            contact.accept(record)
        if dynamic is not None:
            self._v, self._a = solution.velocity, solution.acceleration
            self._internal0, self._contact0, self._external0 = solution.internal, solution.contact_force, external
        self.system.accept_solution(solution.u.reshape(-1, self.system.components), external,
                                    residual=solution.reactions)
        self.n_increments += 1
        self._outputs = None

    # --- outputs -------------------------------------------------------------------

    def _point_state(self) -> None:
        """Fill the host point values of the shown state (_shown_history, _cauchy, _deformation) after a commit of the
        device kernels: one download per committed state that is read (outputs, solution_state)."""
        if self._cauchy is None:
            self._shown_history, self._cauchy = self._kernels.point_state()
            self._deformation = self._assembler.deformation(self._u)

    def _ensure_outputs(self) -> dict:
        """{output name: host values}: nodal ones on the full-mesh dof map, element ones per mesh element (0 off the
        solid)."""
        if self._outputs is not None:
            return self._outputs
        self._point_state()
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
        strain = assembler.element_means(self._strains(self._deformation))
        for name, (i, j) in _STRAIN_PAIRS.items():
            outputs[name] = strain[:, i, j]
        for name in ('equivalent_plastic_strain', 'equivalent_creep_strain'):
            history = self._shown_history.get(name)
            outputs[name] = (np.zeros(self.domain.n_elements) if history is None
                             else assembler.element_means(history))
        self._outputs = outputs
        return outputs

    def _strains(self, deformation) -> np.ndarray:
        """(N, 3, 3) strains of the points: Green-Lagrange (hyperelastic models), else sym(F - I)."""
        if self.material_model not in constitutive.HYPERELASTIC:
            return constitutive.small_strain(deformation)
        planar = deformation[:, :4].reshape(-1, 2, 2)
        strain = np.zeros((len(deformation), 3, 3))
        strain[:, :2, :2] = 0.5 * (np.swapaxes(planar, 1, 2) @ planar - np.eye(2))
        strain[:, 2, 2] = 0.5 * (deformation[:, 4] ** 2 - 1.0)
        return strain

    def fem_field(self, component) -> tuple:
        """(Lagrange DofMap, host values): nodal outputs on the full-mesh P1 / P2 map, element outputs on the P0 map."""
        if component not in FIELD_INFOS:
            raise ValueError(f"{self._label()} has no field '{component}'")
        if self._assembler is None:
            raise RuntimeError(f'{self._label()}: not assembled yet')
        values = self._ensure_outputs()[component]
        if component in NODAL_OUTPUTS:
            return self.system.full_dofs, values
        if self._element_map is None:
            self._element_map = lagrange_dofs(self.domain.mesh, 0)
        return self._element_map, values

    def _record_probes(self, t, replace_same_time):
        if not self.probes or self._assembler is None:
            return
        outputs = self._ensure_outputs()
        node_means = {}
        for probe in self.probes:
            name = probe.field_component
            if name in NODAL_OUTPUTS:
                value = outputs[name][probe.ix]   # nodes come first in the full-mesh numbering
            else:
                if name not in node_means:
                    node_means[name] = self._node_mean(outputs[name])
                value = node_means[name][probe.ix]
            probe.record_value(np.float32(value), t, replace_same_time)

    def _node_mean(self, element_values) -> np.ndarray:
        """(n_points,) mean of per-element values over the solid elements at each mesh node."""
        mesh = self.domain.mesh
        corners = mesh.triangles[self.system.dofs.elements][:, :3].ravel()
        values = np.repeat(np.asarray(element_values)[self.system.dofs.elements], 3)
        counts = np.bincount(corners, minlength=mesh.n_points)
        return np.bincount(corners, weights=values, minlength=mesh.n_points) / np.maximum(counts, 1)
