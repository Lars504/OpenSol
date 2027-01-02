"""Linear structural dynamics of the FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra) in a
time_dependent study: M a + C v + K u = f(t) with the consistent mass of rho (system.mass: the eigenfrequency /
frequency-response mass), C = rayleigh_alpha M + rayleigh_beta K + V (V: the Kelvin-Voigt dashpot of the viscoelastic
viscosity / bulk_viscosity, sum over the parameter groups of mu D_shear + mu_b D_bulk, the unit-modulus group
stiffness of the frequency response), stepped by Newmark (average acceleration) or Chung-Hulbert generalised-alpha with
the constants of nonlinear_solid.time_parameters (the integrators of nonlinear_solid and beam):

    a1 = (u1 - u0 - dt v0) / (beta dt^2) - (1 / (2 beta) - 1) a0,   v1 = v0 + dt ((1 - gamma) a0 + gamma a1)
    M [(1 - a_m) a1 + a_m a0] + C [(1 - a_f) v1 + a_f v0] + K [(1 - a_f) u1 + a_f u0] = (1 - a_f) f1 + a_f f0.

Linear: J_FF = (1 - a_m) / (beta dt^2) M + (1 - a_f) gamma / (beta dt) C + (1 - a_f) K factorised once per step size by
the 'linear' sparse_direct runtime (factorize_host, real symmetric), one back substitution and two (three with V)
host CSR products per step. Held dofs follow the Newmark kinematics of their prescribed values (at rest at the start);
the start acceleration solves M_FF a0 = (f0 - K u0 - C v0)_F (one transient factor of M_FF, skipped at rest).
Reactions: the end-of-step residual M a1 + C v1 + K u1 - f1 on the held rows. Energies: kinetic 1/2 v^T M v, strain
1/2 u^T K u (with held displacements: of the whole field), dissipated sum dt v_mid^T C v_mid (the midpoint rule:
newmark keeps mechanical + dissipated energy exactly when unloaded with supports at rest).

DynamicSolid: the mixin of both FEM solvers (first base, before FEMSolidCommon): settings, time followers of the
feature values (time functions evaluated at the END of each dynamic step, implicit; at t in a quasi-static step),
initial displacement / velocity, start, step, publish (outputs, rate fields v_* / a_*, probes), energies (scalars), the
snapshot rate fields; hooks per dimension: _dynamic_held_index, _dynamic_nodal, _refuse_dynamic_settings,
_dynamic_depth, _initial_dofs, _initial_vector, _dynamic_shown_flags. numpy at module level, scipy and the solver
modules inside functions."""
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from ...core.renderer import FieldInfo
from ...core.solver_base import ONE_LONG_STEP
from ...model.schema import TIME_DEPENDENT_STUDY
from .materials import DENSITY_SCHEMA, LOSS_ARRAYS, STIFFNESS_ARRAYS, VISCOELASTIC_ARRAYS
from .plate_shell_dynamics import STEP_RTOL, checked_rayleigh   # STEP_RTOL: also a step's start against the state's t
from .viscoelastic import DISPLACEMENT, group_indices, parameter_groups

QUASI_STATIC = 'quasi_static'
DYNAMIC_SCHEMES = ('newmark', 'generalized_alpha')   # = nonlinear_solid.DYNAMIC_INTEGRATIONS (not imported: light)
INITIAL_STATES = ('initial_values', 'static_equilibrium')
DYNAMIC_SCALARS = ('kinetic_energy', 'strain_energy', 'mechanical_energy', 'dissipated_energy')
_STUDY = 'a dynamic time integration'


def _rate_infos(axes):
    """{name: FieldInfo} of the velocity / acceleration display fields over `axes` (time_dependent only)."""
    infos = {}
    for prefix, quantity, unit in (('v', 'Velocity', 'm/s'), ('a', 'Acceleration', 'm/s^2')):
        infos[f'{prefix}_abs'] = FieldInfo(f'{prefix}_abs', f'{quantity} magnitude (dynamics)', unit=unit,
                                           cmap='viridis', requires_study=TIME_DEPENDENT_STUDY)
        for axis in axes:
            infos[f'{prefix}_{axis}'] = FieldInfo(f'{prefix}_{axis}', f'{quantity} {axis} (dynamics)', unit=unit,
                                                  signed=True, cmap='RdBu_r', parity=f'polar_{axis}',
                                                  requires_study=TIME_DEPENDENT_STUDY)
    return infos


# display fields of a dynamic run (nodal, not in state(); FEM solids only, listed by their renderers when dynamic)
DYNAMIC_FIELD_INFOS_2D = _rate_infos('xy')
DYNAMIC_FIELD_INFOS_3D = _rate_infos('xyz')
DYNAMIC_FIELDS_2D = tuple(DYNAMIC_FIELD_INFOS_2D)
DYNAMIC_FIELDS_3D = tuple(DYNAMIC_FIELD_INFOS_3D)


@dataclass(frozen=True)
class DynamicsSettings:
    """The dynamic scheme of a solid in a time_dependent study (create passes None for a quasi-static one):
    time_integration newmark / generalized_alpha, time_step [s] (the dt_limit), rho_infinity (generalized_alpha),
    Rayleigh alpha_M [1/s] / beta_K [s], initial_state ('initial_values': the initial_values features, else rest;
    'static_equilibrium': u0 the static solve of the loads at the start, velocities from the features)."""
    time_integration: str
    time_step: float
    rho_infinity: float = 0.8
    rayleigh_alpha: float = 0.0
    rayleigh_beta: float = 0.0
    initial_state: str = INITIAL_STATES[0]

    def __post_init__(self):
        if self.time_integration not in DYNAMIC_SCHEMES:
            raise ValueError(f"time_integration of a dynamic solid must be one of {', '.join(DYNAMIC_SCHEMES)}, got "
                             f'{self.time_integration!r}')
        if not (math.isfinite(float(self.time_step)) and float(self.time_step) > 0.0):
            raise ValueError(f'time_step must be finite and > 0 [s], got {self.time_step!r}')
        if not 0.0 <= float(self.rho_infinity) <= 1.0:
            raise ValueError(f'rho_infinity must lie in [0, 1], got {self.rho_infinity!r}')
        if not (math.isfinite(float(self.rayleigh_alpha)) and math.isfinite(float(self.rayleigh_beta))):
            raise ValueError(f'Rayleigh coefficients must be finite, got {self.rayleigh_alpha!r}, '
                             f'{self.rayleigh_beta!r}')   # negative ones: DynamicSolid._reset_dynamics (model_check)
        if self.initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}, got {self.initial_state!r}")

    @property
    def damped(self) -> bool:
        """Rayleigh damping set (alpha_M or beta_K nonzero)."""
        return self.rayleigh_alpha != 0.0 or self.rayleigh_beta != 0.0


@dataclass(frozen=True, eq=False)
class DynamicOperators:
    """Host float64 operators of one assembly over the solver's flat unknown vector (n,): consistent mass, stiffness K,
    Kelvin-Voigt dashpot V (None: none), int64 free / held indices (3D: inactive dofs in neither) and the held-row
    blocks of M, K, V (the reactions); `assembly`: the identity of the solver's element stiffness they came from."""
    mass: object
    stiffness: object
    viscous: object
    free: np.ndarray
    held: np.ndarray
    mass_held: object
    stiffness_held: object
    viscous_held: object
    assembly: object

    @property
    def n(self) -> int:
        return int(self.mass.shape[0])


def dynamic_operators(mass, stiffness, viscous, free, held, assembly) -> DynamicOperators:
    """DynamicOperators with the held-row blocks sliced once (CSR rows)."""
    mass, stiffness = mass.tocsr(), stiffness.tocsr()
    viscous = None if viscous is None else viscous.tocsr()
    free = np.asarray(free, dtype=np.int64)
    held = np.asarray(held, dtype=np.int64)
    n = mass.shape[0]
    if mass.shape != (n, n) or stiffness.shape != (n, n) or (viscous is not None and viscous.shape != (n, n)):
        raise ValueError(f'dynamic operators of different shapes: M {mass.shape}, K {stiffness.shape}, V '
                         f'{None if viscous is None else viscous.shape}')
    return DynamicOperators(mass, stiffness, viscous, free, held, mass[held], stiffness[held],
                            None if viscous is None else viscous[held], assembly)


class LinearDynamics:
    """The integrator state (time, u, v, a, load f; flat (n,) host float64) and the kept J_FF factor of one solid
    (module header). start() sets the initial state, step() advances one step; counters n_steps / n_factorizations /
    step_seconds."""

    def __init__(self, settings, label):
        from .nonlinear_solid import time_parameters   # lazy: nonlinear_solid imports the fem modules
        self.settings = settings
        self.label = label
        self.alpha_m, self.alpha_f, self.gamma, self.beta = time_parameters(settings.time_integration,
                                                                            settings.rho_infinity)
        self.operators = None
        self.runtime = None
        self.time = None
        self.u = self.v = self.a = self.load = None
        self.dissipated = 0.0
        self._factor = None   # (dt, factorisation of J_FF)
        self.n_steps = 0
        self.n_factorizations = 0
        self.step_seconds = 0.0

    @property
    def started(self) -> bool:
        return self.time is not None

    # ---- operators and factors ----
    def _damping_product(self, vector, mass_product=None, stiffness_product=None):
        """C vector = alpha_M M v + beta_K K v + V v (products passed in are reused)."""
        ops, settings = self.operators, self.settings
        result = np.zeros(ops.n)
        if settings.rayleigh_alpha:
            result += settings.rayleigh_alpha * (ops.mass @ vector if mass_product is None else mass_product)
        if settings.rayleigh_beta:
            result += settings.rayleigh_beta * (ops.stiffness @ vector if stiffness_product is None
                                                else stiffness_product)
        if ops.viscous is not None:
            result += ops.viscous @ vector
        return result

    @property
    def damped(self) -> bool:
        return self.settings.damped or self.operators.viscous is not None

    def set_operators(self, operators, runtime) -> None:
        """New operators of the same unknown layout (a re-assembly or a density / viscosity change mid-run; the state
        carries over); RuntimeError when the free / held sets changed (the element set of the solid moved)."""
        old = self.operators
        if old is not None and (old.n != operators.n or not np.array_equal(old.free, operators.free)
                                or not np.array_equal(old.held, operators.held)):
            raise RuntimeError(f'{self.label()}: the solid dofs changed during a dynamic run (an element gained or '
                               'lost stiffness): the state cannot carry over; keep youngs_modulus / c11 > 0 on the '
                               'same elements')
        self.release()
        self.operators = operators
        self.runtime = runtime

    def release(self) -> None:
        """Free the kept J_FF factor (cuDSS / MUMPS / PARDISO memory outside the pools)."""
        from ...solvers.sparse_direct import release_factor   # lazy: the solver stack
        if self._factor is not None:
            release_factor(self._factor[1])
        self._factor = None

    def _restricted(self, matrix):
        """Canonical host CSR of the free-free block of a full (n, n) matrix."""
        from ...fem.fixed_pattern import free_restriction   # lazy: scipy inside
        mask = np.zeros(self.operators.n, dtype=bool)
        mask[self.operators.free] = True
        return free_restriction(matrix, mask)

    def _jacobian_factor(self, dt):
        """The factor of J_FF for step dt (kept while dt matches within STEP_RTOL)."""
        kept = self._factor
        if kept is not None and abs(dt - kept[0]) <= STEP_RTOL * kept[0]:
            return kept[1]
        self.release()
        ops, settings = self.operators, self.settings
        alpha_m, alpha_f, gamma, beta = self.alpha_m, self.alpha_f, self.gamma, self.beta
        velocity_scale = (1.0 - alpha_f) * gamma / (beta * dt)
        mass_scale = (1.0 - alpha_m) / (beta * dt * dt) + velocity_scale * settings.rayleigh_alpha
        stiffness_scale = (1.0 - alpha_f) + velocity_scale * settings.rayleigh_beta
        jacobian = mass_scale * ops.mass + stiffness_scale * ops.stiffness
        if ops.viscous is not None:
            jacobian = jacobian + velocity_scale * ops.viscous
        reduced = self._restricted(jacobian)
        del jacobian
        started = time.perf_counter()
        factor = self.runtime.factorize_host(reduced, real=True, symmetric=True, symmetric_known=True)
        self.step_seconds += time.perf_counter() - started
        self.n_factorizations += 1
        self._factor = (float(dt), factor)
        return factor

    # ---- start and steps ----
    def start(self, t0, u0, v0, load) -> None:
        """Initial state at t0: u0, v0 (held entries set by the caller: prescribed values, velocity 0), the load f0 and
        the acceleration from M_FF a0 = (f0 - K u0 - C v0)_F (held: 0)."""
        ops = self.operators
        u0, v0, load = (np.array(vector, dtype=np.float64).reshape(-1) for vector in (u0, v0, load))
        if not (u0.size == v0.size == load.size == ops.n):
            raise ValueError(f'{self.label()}: initial state of {u0.size}, {v0.size}, {load.size} values, expected '
                             f'{ops.n}')
        acceleration = np.zeros(ops.n)
        residual = load - ops.stiffness @ u0 - self._damping_product(v0)
        free = ops.free
        if np.any(residual[free]):
            started = time.perf_counter()
            factor = self.runtime.factorize_host(self._restricted(ops.mass), real=True, symmetric=True,
                                                 symmetric_known=True)
            try:
                acceleration[free] = factor.solve_host(residual[free])
            finally:
                from ...solvers.sparse_direct import release_factor   # lazy: the solver stack
                release_factor(factor)
            self.step_seconds += time.perf_counter() - started
            self.n_factorizations += 1
        if not np.all(np.isfinite(acceleration)):
            raise ValueError(f'{self.label()}: the start acceleration is not finite (a singular mass: rho > 0 on every '
                             'solid element?)')
        self.time = float(t0)
        self.u, self.v, self.a, self.load = u0, v0, acceleration, load
        self.dissipated = 0.0

    def step(self, dt, load, held_values) -> None:
        """One step of dt to time + dt with the end load f1 (n,) and the held values at the end (len(held),)."""
        started = time.perf_counter()
        ops, settings = self.operators, self.settings
        alpha_m, alpha_f, gamma, beta = self.alpha_m, self.alpha_f, self.gamma, self.beta
        dt = float(dt)
        load = np.asarray(load, dtype=np.float64)
        u0, v0, a0, f0 = self.u, self.v, self.a, self.load
        c0, c1, c2 = 1.0 / (beta * dt * dt), 1.0 / (beta * dt), 0.5 / beta - 1.0
        u1 = u0.copy()   # the predictor: the old displacement, held dofs at their end values (one linear correction)
        u1[ops.held] = held_values
        a1 = c0 * (u1 - u0) - c1 * v0 - c2 * a0
        v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)
        weighted_a = (1.0 - alpha_m) * a1 + alpha_m * a0
        weighted_v = (1.0 - alpha_f) * v1 + alpha_f * v0
        weighted_u = (1.0 - alpha_f) * u1 + alpha_f * u0
        rhs = ((1.0 - alpha_f) * load + alpha_f * f0 - ops.mass @ (weighted_a + settings.rayleigh_alpha * weighted_v)
               - ops.stiffness @ (weighted_u + settings.rayleigh_beta * weighted_v))
        if ops.viscous is not None:
            rhs -= ops.viscous @ weighted_v
        factor = self._jacobian_factor(dt)
        correction = factor.solve_host(rhs[ops.free])
        if not np.all(np.isfinite(correction)):
            raise ValueError(f'{self.label()}: the dynamic step to t = {self.time + dt:.6g} s is not finite')
        u1[ops.free] += correction
        a1 = c0 * (u1 - u0) - c1 * v0 - c2 * a0
        v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)
        if self.damped:   # trapezoidal dissipation of the step
            middle = 0.5 * (v0 + v1)
            self.dissipated += dt * float(middle @ self._damping_product(middle))
        self.time += dt
        self.u, self.v, self.a, self.load = u1, v1, a1, load
        self.n_steps += 1
        self.step_seconds += time.perf_counter() - started

    def reaction_residual(self) -> np.ndarray:
        """(n,) end-of-step M a + C v + K u - f on the held rows, 0 elsewhere (the support reactions)."""
        ops, settings = self.operators, self.settings
        residual = np.zeros(ops.n)
        if not ops.held.size:
            return residual
        held = (ops.mass_held @ (self.a + settings.rayleigh_alpha * self.v)
                + ops.stiffness_held @ (self.u + settings.rayleigh_beta * self.v) - self.load[ops.held])
        if ops.viscous_held is not None:
            held += ops.viscous_held @ self.v
        residual[ops.held] = held
        return residual

    def energies(self, depth=1.0) -> dict:
        """{kinetic_energy, strain_energy, mechanical_energy, dissipated_energy} [J] of the current state (x depth:
        the planar thickness setting)."""
        ops = self.operators
        kinetic = 0.5 * float(self.v @ (ops.mass @ self.v)) * depth
        strain = 0.5 * float(self.u @ (ops.stiffness @ self.u)) * depth
        return {'kinetic_energy': kinetic, 'strain_energy': strain, 'mechanical_energy': kinetic + strain,
                'dissipated_energy': self.dissipated * depth}


STEPPED = ('u', 'v', 'a', 'load', 'time', 'dissipated')   # of LinearDynamics: what the next step starts from


class DynamicSolid:
    """Mixin of SolidMechanicsFEMPhysics / SolidMechanicsFEMPhysics3D (module header). The solver calls
    _init_dynamics(dynamics) before its prepare, _reset_dynamics() in prepare, _dynamic_step(t, dt) first in step
    (True: stepped), _dynamics_materials_changed(names) in materials_changed and _reset_dynamic_state() in
    reset_records."""

    long_step = ONE_LONG_STEP
    dynamics = None        # DynamicsSettings of a dynamic run, None = quasi-static
    _integrator = None     # LinearDynamics once started
    _dynamic_fields = DYNAMIC_FIELDS_2D
    _dynamic_shown_flags = ('_shows_mode', '_shows_harmonic')   # flags of a shown non-static solution, cleared

    # ---- set-up ----
    def _init_dynamics(self, dynamics) -> None:
        """Keep the settings (None or DynamicsSettings) and refuse the solver settings dynamics does not take."""
        if dynamics is not None and not isinstance(dynamics, DynamicsSettings):
            raise TypeError(f'dynamics must be None or DynamicsSettings, got {type(dynamics).__name__}')
        self.dynamics = dynamics
        if dynamics is not None:
            refused = [text for text, flag in (
                ('stress_stiffening', self.stress_stiffening),
                ('geometric_nonlinearity (nonlinear_solid steps large deformations in time)',
                 self.geometric_nonlinearity),
                ('formulation mixed', self.formulation != DISPLACEMENT)) if flag]
            refused.extend(self._refuse_dynamic_settings())
            if refused:
                raise ValueError(f"{self._label()}: time_integration {dynamics.time_integration} is not available with "
                                 f"{', '.join(refused)}")

    def _reset_dynamics(self) -> None:
        """prepare: drop the time followers, the initial values and the integrator (a new system); negative Rayleigh
        coefficients are refused here, where the domain's model_check is known."""
        if self.dynamics is not None:
            checked_rayleigh(self.domain, self._label(), self.dynamics.rayleigh_alpha, self.dynamics.rayleigh_beta)
        self._time_followers = []
        system = self.system
        n_full, components = system.held.shape
        self._initial_u = np.zeros((n_full, components))
        self._initial_v = np.zeros((n_full, components))
        self._initial_u_set = False
        self._reset_dynamic_state()

    def _reset_dynamic_state(self) -> None:
        """A fresh start at the next step (the factor released); the time followers and initial values stay."""
        if self._integrator is not None:
            self._integrator.release()
        self._integrator = None
        self._dynamics_dirty = False

    def _dynamics_materials_changed(self, names) -> None:
        """Density, stiffness, loss or viscosity changes rebuild the dynamic operators at the next step."""
        if set(names) & {*DENSITY_SCHEMA, *STIFFNESS_ARRAYS, *LOSS_ARRAYS, *VISCOELASTIC_ARRAYS}:
            self._dynamics_dirty = True
        if self.inertial_loads is not None and set(names) & {*DENSITY_SCHEMA}:
            self.inertial_loads.forget_mass()

    @property
    def dynamic(self) -> bool:
        """Inertia counts (a time_dependent study with time_integration newmark / generalized_alpha)."""
        return self.dynamics is not None

    variable_time_step = True

    def set_time_step(self, time_step) -> None:
        self.dynamics = replace(self.dynamics, time_step=float(time_step))

    def dt_limit(self) -> float:
        return self.dynamics.time_step if self.dynamics is not None else math.inf

    # ---- time followers and initial values (features) ----
    def add_time_follower(self, values_at, setter) -> None:
        """setter(*values_at(t)) at the step time: the end of a dynamic step, t of a quasi-static one (setters are
        incremental or absolute, the caller's choice; each one sets _loads_dirty through the solver's load methods)."""
        self._time_followers.append((values_at, setter))

    def _follow_time(self, t) -> None:
        for values_at, setter in self._time_followers:
            setter(*values_at(float(t)))

    def add_initial_values(self, mask, displacement, velocity) -> None:
        """Initial displacement / velocity components (per component a number, a callable of the (n, d) dof points or
        None = unset) on every dof of the window elements under mask; held dofs keep their prescribed values (at rest).
        A later feature overwrites the components it sets."""
        if self.dynamics is None:
            raise ValueError(f'{self._label()}: initial_values need time_integration newmark or generalized_alpha in a '
                             'time_dependent study')
        ids, points = self._initial_dofs(self._element_mask(mask, 'initial values'))
        for target, values in ((self._initial_u, displacement), (self._initial_v, velocity)):
            for component, value in enumerate(values):
                if value is None:
                    continue
                if target is self._initial_u:
                    self._initial_u_set = True
                numbers = np.broadcast_to(np.asarray(value(points) if callable(value) else float(value),
                                                     dtype=np.float64), ids.shape)
                if not np.all(np.isfinite(numbers)):
                    raise ValueError(f'{self._label()}: an initial value is not finite at some dof')
                target[ids, component] = numbers

    def _check_transient_coupling(self) -> None:
        """ValueError for what a transient_coupling's own monolithic Newmark step (average acceleration, M and K of
        harmonic_parts: the same consistent mass, no Rayleigh term) does not carry: generalized_alpha, Rayleigh
        damping, initial_state static_equilibrium, initial values and feature values of time t."""
        refused = []
        dynamics = self.dynamics
        if dynamics is not None:
            if dynamics.time_integration != DYNAMIC_SCHEMES[0]:
                refused.append(f'time_integration {dynamics.time_integration}')
            if dynamics.damped:
                refused.append('rayleigh_alpha / rayleigh_beta')
            if dynamics.initial_state != INITIAL_STATES[0]:
                refused.append(f'initial_state {dynamics.initial_state}')
        if self._initial_u.any() or self._initial_v.any():
            refused.append('initial_values features')
        if self._time_followers:
            refused.append('feature values of time t')
        if refused:
            raise ValueError(f"{self._label()}: the structure coupling steps this solid with its fluid (Newmark, "
                             f"undamped, from rest, its own drive signal) and does not take {', '.join(refused)}")

    # ---- stepping ----
    def _dynamic_step(self, t, dt) -> bool:
        """step's first call: quasi-static (no dynamics): the time followers at t, False; dynamic: start at the first
        call (initial state published, probes at t0), then one step of dt to t + dt (dt inf: the probes again at the
        current time), True."""
        t = 0.0 if t is None else float(t)
        if self.dynamics is None:
            self._follow_time(t)
            return False
        if self._integrator is None:
            self._start_dynamics(t)
        integrator = self._integrator
        if dt is None or not math.isfinite(dt):
            self._record_probes(integrator.time, True)
            return True
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a dynamic time step needs dt > 0, got {dt}')
        if abs(t - integrator.time) > STEP_RTOL * max(abs(t), dt):
            raise RuntimeError(f'{self._label()}: a dynamic step from t = {t:.9g} s, but the state is at '
                               f'{integrator.time:.9g} s')
        end = t + float(dt)
        self._follow_time(end)
        self._refresh_dynamic_operators()
        held_values = self.system.fixed_values()[integrator.operators.held]
        if self.electrostatic_bias is not None:   # iterates the step with the electrostatic load of its end
            self.electrostatic_bias.step(integrator, dt, self._total_load() if self._loads_dirty else None,
                                         held_values)
        else:
            load = self._total_load() if self._loads_dirty else integrator.load
            integrator.step(dt, load, held_values)
        integrator.time = end   # the runner's clock (no drift of the summed steps)
        self._publish_dynamic()
        return True

    def assemble_start(self) -> None:
        """The assembly of the first step, for a coupling that reads solid_elements before it."""
        if self.system.operator_dirty:
            self._assemble()

    def _start_dynamics(self, t0) -> None:
        """Assemble, refuse what dynamics does not take, the operators, the initial state at t0 (module header), its
        publication."""
        settings = self.dynamics
        system = self.system
        if system.operator_dirty:
            self._assemble()
        refused = self._dynamic_refusal()
        if refused:
            raise ValueError(f'{self._label()}: time_integration {settings.time_integration} is not available with '
                             f'{refused}')
        self._follow_time(t0)
        integrator = LinearDynamics(settings, self._label)
        integrator.set_operators(self._build_dynamic_operators(), system.runtime)
        self._dynamics_dirty = False
        load = self._total_load()
        held = integrator.operators.held
        fixed = system.fixed_values()
        if settings.initial_state == 'static_equilibrium':
            if self._initial_u_set:
                raise ValueError(f'{self._label()}: initial_state static_equilibrium takes no initial displacement '
                                 '(initial_values u_*); use initial_state initial_values')
            system.solve(load)
            displacement = system.unknown.reshape(-1).copy()
            system.release_factor()   # K_ff is not used again: the dynamic steps factor J_FF
        else:
            displacement = self._initial_vector(self._initial_u)
            displacement[held] = fixed[held]
        if self.electrostatic_bias is not None:
            displacement, load = self.electrostatic_bias.start_dynamics(
                t0, displacement, load, settings.initial_state == 'static_equilibrium')
        velocity = self._initial_vector(self._initial_v)
        velocity[held] = 0.0
        self._integrator = integrator
        try:
            integrator.start(t0, displacement, velocity, load)
        except Exception:
            self._reset_dynamic_state()
            raise
        self._publish_dynamic()

    def _dynamic_refusal(self) -> str:
        """Why the assembled solid has no dynamics ('' when it has): a loss factor, free rigid motions."""
        if self._loss_factors().any():
            return ('mechanical_loss_factor (a hysteretic loss has no causal time-domain form; use rayleigh_alpha / '
                    'rayleigh_beta or a viscosity)')
        if self.system.n_rigid_motions:
            return f'{self.system.n_rigid_motions} free rigid motion(s) (add supports)'
        return ''

    def _build_dynamic_operators(self) -> DynamicOperators:
        system = self.system
        mass = system.mass(self._solid_density(_STUDY))
        viscous = self._with_spring_damping(self._viscous_damping())
        return dynamic_operators(mass, system.operator, viscous, np.flatnonzero(system.free),
                                 self._dynamic_held_index(), self._stiffness)

    def _refresh_dynamic_operators(self) -> None:
        """Re-assemble a dirty stiffness and rebuild the operators after a material change (the state carries over)."""
        system = self.system
        if system.operator_dirty:
            self._assemble()
            self._dynamics_dirty = True
        integrator = self._integrator
        if self._dynamics_dirty or integrator.operators.assembly is not self._stiffness:
            refused = self._dynamic_refusal()
            if refused:
                raise ValueError(f'{self._label()}: time_integration {self.dynamics.time_integration} is not available '
                                 f'with {refused}')
            integrator.set_operators(self._build_dynamic_operators(), system.runtime)
            self._dynamics_dirty = False
            self._loads_dirty = True   # a stiffness change moves the thermal load

    def _viscous_damping(self):
        """Host CSR V = sum_g mu_g D_shear,g + mu_b,g D_bulk,g of the solid elements with a viscosity / bulk viscosity
        (the unit-modulus group stiffness of the frequency response), None without; ValueError for Maxwell relaxation
        branches (internal variables, not modelled here) and where _refuse_frequency_moduli refuses (plane stress)."""
        moduli = self._viscoelastic_moduli()
        if moduli is None:
            return None
        solid = self._solid
        branches = solid & ((moduli.shear_branches[..., 0] > 0.0).any(axis=1)
                            | (moduli.bulk_branches[..., 0] > 0.0).any(axis=1))
        if branches.any():
            raise ValueError(f'{self._label()}: {int(branches.sum())} solid element(s) have relaxation branches '
                             '(shear / bulk_relaxation_modulus_*): their time-domain form needs internal variables, '
                             'which the dynamic time integration does not carry; use the frequency_response study or a '
                             'viscosity (Kelvin-Voigt) only')
        viscous = solid & ((moduli.viscosity > 0.0) | (moduli.bulk_viscosity > 0.0))
        if not viscous.any():
            return None
        self._refuse_frequency_moduli()
        groups = parameter_groups(moduli, viscous, self._label)
        matrices = self._unit_group_stiffness(('shear', 'bulk'), group_indices(groups, self.domain.n_elements),
                                              len(groups))
        total = None
        for group, (shear, bulk) in zip(groups, matrices):
            first = int(np.flatnonzero(group.elements)[0])
            term = float(moduli.viscosity[first]) * shear + float(moduli.bulk_viscosity[first]) * bulk
            total = term if total is None else total + term
        return total.tocsr()

    def _publish_dynamic(self) -> None:
        """Show the integrator state, probes at its time."""
        self._show_dynamic()
        self._loads_dirty = False
        self._record_probes(self._integrator.time, False)

    def _show_dynamic(self) -> None:
        """The integrator state as the shown one: system unknown / load / held-row residual (reactions), outputs
        pending, the rate fields in _nodal."""
        integrator = self._integrator
        system = self.system
        system.accept_solution(integrator.u.reshape(-1, system.components), integrator.load,
                               residual=integrator.reaction_residual())
        for flag in self._dynamic_shown_flags:
            setattr(self, flag, False)
        self.selected_resonance = None
        self._write_outputs()
        self._nodal.update(self._rate_nodal())

    @property
    def follows_inputs(self) -> bool:
        """A step balances the loads of its end (coupling.threshold_switch lets the physics that feed it step first)."""
        return self.dynamics is not None

    def _rate_nodal(self) -> dict:
        """{v_* / a_*: host full-map nodal values} of the integrator state (_dynamic_nodal per dimension)."""
        integrator = self._integrator
        values = {}
        for prefix, vector in (('v', integrator.v), ('a', integrator.a)):
            nodal = self._dynamic_nodal(vector)
            for component, axis in enumerate('xyz'[:nodal.shape[1]]):
                values[f'{prefix}_{axis}'] = np.ascontiguousarray(nodal[:, component])
            values[f'{prefix}_abs'] = np.sqrt(np.sum(nodal ** 2, axis=1))
        return values

    def _check_rate_field(self, component) -> None:
        """ValueError for a rate field (v_* / a_*) of a solid without dynamics (it would read 0)."""
        if component in self._dynamic_fields and self.dynamics is None:
            raise ValueError(f"{self._label()}: field '{component}' exists only with time_integration newmark or "
                             'generalized_alpha in a time_dependent study')

    # ---- results ----
    def scalars(self) -> dict:
        """Energies of the shown dynamic state (DYNAMIC_SCALARS, J; planar 2D per m of depth unless thickness is set);
        {} without dynamics or before the start."""
        if self.dynamics is None or self._integrator is None:
            return {}
        return self._integrator.energies(self._dynamic_depth())

    def _dynamic_counters(self) -> dict:
        integrator = self._integrator
        if integrator is None:
            return {}
        return {'dynamic_steps': integrator.n_steps, 'dynamic_factorizations': integrator.n_factorizations,
                'dynamic_step_seconds': integrator.step_seconds}

    def solution_state(self, materials=False) -> dict:
        """FEMSolidCommon.solution_state plus the shown rate fields (restored into _nodal; the integrator state is not
        part of a snapshot)."""
        state = super().solution_state(materials)
        state['rates'] = {name: np.array(values) for name, values in self._nodal.items()
                          if name in self._dynamic_fields}
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        self._nodal.update({name: values.copy() for name, values in state.get('rates', {}).items()})

    # ---- dimension hooks ----
    def _refuse_dynamic_settings(self) -> list:
        """Texts of the constructor settings dynamics refuses (beside prestress and the mixed formulation)."""
        return []

    def _dynamic_held_index(self) -> np.ndarray:
        """Int64 held entries of the flat unknown vector."""
        raise NotImplementedError

    def _dynamic_nodal(self, vector) -> np.ndarray:
        """(n_full, components) full-map nodal values of a flat unknown vector."""
        raise NotImplementedError

    def _initial_dofs(self, elements) -> tuple:
        """(full-map dof ids, their (n, d) points) of the bool element mask."""
        raise NotImplementedError

    def _initial_vector(self, values) -> np.ndarray:
        """Flat unknown vector of (n_full, components) full-map values."""
        raise NotImplementedError

    def _dynamic_depth(self) -> float:
        """Depth factor of the energies (2D planar: the thickness setting)."""
        return 1.0
