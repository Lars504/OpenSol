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
These are the host steps (LinearDynamics); on the gpu backend with a cuDSS 'linear' factor the same steps run in device
memory (structural_dynamics_device.DeviceLinearDynamics; DynamicSolid._steps_on_device is the one predicate) and the
solution is published on demand: displacement, load and reactions through DirectElasticSystem.defer_solution, the rate
fields when read, the point probes as device rows evaluated in batches (_append_probe_row, _flush_probe_rows).

DynamicSolid: the mixin of both FEM solvers (first base, before FEMSolidCommon): settings, time followers of the
feature values (time functions evaluated at the END of each dynamic step, implicit; at t in a quasi-static step),
initial displacement / velocity, start, step, publish (outputs, rate fields v_* / a_*, probes), energies (scalars), the
snapshot rate fields; hooks per dimension: _dynamic_held_index, _dynamic_nodal, _refuse_dynamic_settings,
_dynamic_depth, _initial_dofs, _initial_vector, _dynamic_shown_flags. numpy at module level, scipy and the solver
modules inside functions."""
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.renderer import FieldInfo
from ...model.schema import TIME_DEPENDENT_STUDY
from .materials import DENSITY_SCHEMA, LOSS_ARRAYS, STIFFNESS_ARRAYS, VISCOELASTIC_ARRAYS
from .viscoelastic import DISPLACEMENT, group_indices, parameter_groups

QUASI_STATIC = 'quasi_static'
DYNAMIC_SCHEMES = ('newmark', 'generalized_alpha')   # = nonlinear_solid.DYNAMIC_INTEGRATIONS (not imported: light)
INITIAL_STATES = ('initial_values', 'static_equilibrium')
STEP_RTOL = 1e-9   # relative step-size match of the kept J_FF factor and of a step's start against the state's time
DYNAMIC_SCALARS = ('kinetic_energy', 'strain_energy', 'mechanical_energy', 'dissipated_energy')
_STUDY = 'a dynamic time integration'
_DISPLACEMENT_FIELDS = ('u_x', 'u_y', 'u_z', 'u_abs')   # probed from the displacement of the probe's own dofs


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
        if not (float(self.rayleigh_alpha) >= 0.0 and float(self.rayleigh_beta) >= 0.0):
            raise ValueError(f'Rayleigh coefficients must be >= 0, got {self.rayleigh_alpha!r}, {self.rayleigh_beta!r}')
        if self.initial_state not in INITIAL_STATES:
            raise ValueError(f"initial_state must be one of {', '.join(INITIAL_STATES)}, got {self.initial_state!r}")

    @property
    def damped(self) -> bool:
        """Rayleigh damping set (alpha_M or beta_K > 0)."""
        return self.rayleigh_alpha > 0.0 or self.rayleigh_beta > 0.0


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

    on_device = False   # DeviceLinearDynamics: True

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


@dataclass(frozen=True, eq=False)
class TimeFollower:
    """Feature values of t: setter(*values_at(t)); unit_loads as DynamicSolid.add_time_follower takes them."""
    values_at: object
    setter: object
    unit_loads: tuple | None


@dataclass(eq=False)
class _ProbeRows:
    """The buffered probes of a device run on one assembly: the device table (ProbeRowTable; None: not covered), per
    directly read probe {position: (quantity u / v / a, axis, rows in the table's dofs, basis)} and the host (n_dofs,
    c) displacement the element patches of the others read."""
    stiffness: object
    probes: list
    table: object
    direct: dict
    displacement: np.ndarray


class DynamicSolid:
    """Mixin of SolidMechanicsFEMPhysics / SolidMechanicsFEMPhysics3D (module header). The solver calls
    _init_dynamics(dynamics) before its prepare, _reset_dynamics() in prepare, _dynamic_step(t, dt) first in step
    (True: stepped), _dynamics_materials_changed(names) in materials_changed and _reset_dynamic_state() in
    reset_records."""

    dynamics = None        # DynamicsSettings of a dynamic run, None = quasi-static
    _integrator = None     # LinearDynamics (its device twin: _steps_on_device) once started
    _device_dynamics = True   # False: host steps also with a cuDSS factor (the profiler's comparison)
    _pending_rates = None  # the _nodal dict the rate fields of a device step are still missing in, None: none
    _probe_rows = None     # _ProbeRows of a device run
    _load_reference = None   # _follower_load_values the assembled load of a device run holds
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
        """prepare: drop the time followers, the initial values and the integrator (a new system)."""
        self._time_followers = []
        self._follower_values = []   # values of the time followers at the last _follow_time
        system = self.system
        n_full, components = system.held.shape
        self._initial_u = np.zeros((n_full, components))
        self._initial_v = np.zeros((n_full, components))
        self._initial_u_set = False
        self._reset_dynamic_state()

    def _reset_dynamic_state(self) -> None:
        """A fresh start at the next step (the factor released); the time followers and initial values stay. Buffered
        probe rows are dropped (their probes were cleared); the shown solution of a device run moves to the host."""
        self._probe_rows = None
        if self._integrator is not None:
            if self._integrator.on_device:
                self._integrator.forget_failure()
                self.system.settle_solution()
                self._ensure_outputs(self._dynamic_fields)
            self._integrator.release()
        self._integrator = None
        self._pending_rates = None
        self._dynamics_dirty = False

    def _dynamics_materials_changed(self, names) -> None:
        """Density, stiffness, loss or viscosity changes rebuild the dynamic operators at the next step."""
        if set(names) & {*DENSITY_SCHEMA, *STIFFNESS_ARRAYS, *LOSS_ARRAYS, *VISCOELASTIC_ARRAYS}:
            self._dynamics_dirty = True

    @property
    def dynamic(self) -> bool:
        """Inertia counts (a time_dependent study with time_integration newmark / generalized_alpha)."""
        return self.dynamics is not None

    def dt_limit(self) -> float:
        return self.dynamics.time_step if self.dynamics is not None else math.inf

    # ---- time followers and initial values (features) ----
    def add_time_follower(self, values_at, setter, unit_loads=None) -> None:
        """setter(*values_at(t)) at the step time: the end of a dynamic step, t of a quasi-static one (setters are
        incremental or absolute, the caller's choice; each one sets _loads_dirty through the solver's load methods).
        What the values move (the device steps): unit_loads per value a call adding the loads of its unit value (they
        become load columns), () held values only, None anything (assembled again whenever it sets a load)."""
        self._time_followers.append(TimeFollower(values_at, setter, None if unit_loads is None else tuple(unit_loads)))

    def _follow_time(self, t) -> None:
        self._follower_values = [tuple(follower.values_at(float(t))) for follower in self._time_followers]
        for follower, values in zip(self._time_followers, self._follower_values):
            follower.setter(*values)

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
        dirty = self._loads_dirty   # before the followers, which set it too
        self._follow_time(end)
        rebuilt = self._refresh_dynamic_operators()
        if integrator.on_device:
            integrator.step(dt, *self._device_step_inputs(dirty or rebuilt))
        else:
            load = self._total_load() if self._loads_dirty else integrator.load
            integrator.step(dt, load, self.system.fixed_values()[integrator.operators.held])
        integrator.time = end   # the runner's clock (no drift of the summed steps)
        self._publish_dynamic()
        return True

    def _steps_on_device(self) -> bool:
        """The one predicate of the device route (structural_dynamics_device.DeviceLinearDynamics): the gpu backend
        whose 'linear' runtime factors with cuDSS. Every other solver, and _device_dynamics False, steps on the host
        (LinearDynamics)."""
        return self._device_dynamics and self.system.device_tangent

    def _new_integrator(self):
        if not self._steps_on_device():
            return LinearDynamics(self.dynamics, self._label)
        from .structural_dynamics_device import DeviceLinearDynamics   # lazy: cupy
        return DeviceLinearDynamics(self.dynamics, self._label)

    def _follower_load_values(self) -> np.ndarray:
        """Present values of the time followers that move loads, flat in follower order."""
        return np.array([value for values, follower in zip(self._follower_values, self._time_followers)
                         if follower.unit_loads for value in values], dtype=np.float64)

    def _unit_load(self, add) -> np.ndarray:
        """Host load vector (n,) of the feature loads add() applies, alone (the loads set so far are put back)."""
        tractions, body_force, dirty = self._tractions, self._body_force, self._loads_dirty
        self._tractions, self._body_force = [], np.zeros_like(body_force)
        try:
            add()
            return self._external_load(with_coupled=False)
        finally:
            self._tractions, self._body_force, self._loads_dirty = tractions, body_force, dirty

    def _device_step_inputs(self, dirty) -> tuple:
        """(load, held values, load weights) of DeviceLinearDynamics.step, None where unchanged. dirty: something beside
        the time followers changed the loads (an injected input, a material, a feature) and they are assembled and
        uploaded again; otherwise time-dependent loads are their device columns (one assembly per component, once per
        stiffness) times the change since that assembly, or assembled on the host above MAX_LOAD_COLUMNS of them."""
        from .structural_dynamics_device import MAX_LOAD_COLUMNS   # lazy: cupy
        integrator = self._integrator
        followers = self._time_followers
        dirty = dirty or (self._loads_dirty and any(follower.unit_loads is None for follower in followers))
        unit_loads = [add for follower in followers for add in follower.unit_loads or ()]
        held = None
        if dirty or not all(follower.unit_loads for follower in followers):
            held = self.system.fixed_values()[integrator.operators.held]
        if not dirty and not unit_loads:
            return None, held, None
        values = self._follower_load_values()
        if dirty or len(unit_loads) > MAX_LOAD_COLUMNS:
            self._load_reference = values
            return self._total_load(), held, None
        if integrator.column_assembly is not self._stiffness:
            integrator.set_load_columns(np.stack([self._unit_load(add) for add in unit_loads]))
            integrator.column_assembly = self._stiffness
        return None, held, values - self._load_reference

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
        integrator = self._new_integrator()
        integrator.set_operators(self._build_dynamic_operators(), system.runtime)
        self._dynamics_dirty = False
        load = self._total_load()
        self._load_reference = self._follower_load_values()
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
        return dynamic_operators(mass, system.operator, self._viscous_damping(), np.flatnonzero(system.free),
                                 self._dynamic_held_index(), self._stiffness)

    def _refresh_dynamic_operators(self) -> bool:
        """Re-assemble a dirty stiffness and rebuild the operators after a material change (the state carries over);
        True when they were rebuilt."""
        system = self.system
        if system.operator_dirty:
            self._assemble()
            self._dynamics_dirty = True
        integrator = self._integrator
        if not self._dynamics_dirty and integrator.operators.assembly is self._stiffness:
            return False
        refused = self._dynamic_refusal()
        if refused:
            raise ValueError(f'{self._label()}: time_integration {self.dynamics.time_integration} is not available '
                             f'with {refused}')
        system.settle_solution()   # a deferred residual reads the operators of its step
        integrator.set_operators(self._build_dynamic_operators(), system.runtime)
        self._dynamics_dirty = False
        self._loads_dirty = True   # a stiffness change moves the thermal load
        return True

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
        """Show the integrator state: system unknown / load / held-row residual (reactions), outputs pending, the rate
        fields in _nodal, probes at its time. Device steps defer all of it: the system reads its parts on demand, the
        rate fields are pending (_ensure_outputs) and the probes get a device row."""
        integrator = self._integrator
        system = self.system
        if integrator.on_device:
            system.defer_solution(lambda: integrator.u, lambda: integrator.load, integrator.reaction_residual)
        else:
            system.accept_solution(integrator.u.reshape(-1, system.components), integrator.load,
                                   residual=integrator.reaction_residual())
        for flag in self._dynamic_shown_flags:
            setattr(self, flag, False)
        self.selected_resonance = None
        self._write_outputs()
        if integrator.on_device:
            self._pending_rates = self._nodal
        else:
            self._nodal.update(self._rate_nodal())
        self._loads_dirty = False
        if not (integrator.on_device and self._append_probe_row(integrator.time)):
            self._record_probes(integrator.time, False)

    def _ensure_outputs(self, names=None) -> None:
        """FEMSolidCommon._ensure_outputs, before it the probe rows of a device run (their patches need the groups
        pending and the inputs of their steps) and its pending rate fields."""
        names = None if names is None else set(names)
        self._flush_probe_rows()
        if (self._pending_rates is not None and self._pending_rates is self._nodal
                and (names is None or names.intersection(self._dynamic_fields))):
            self._pending_rates = None
            self._nodal.update(self._rate_nodal())
        super()._ensure_outputs(names)

    # ---- point probes of a device run ----
    def _record_probes(self, t, replace_same_time) -> None:
        self._flush_probe_rows()   # the samples stay in time order
        super()._record_probes(t, replace_same_time)

    def _keep_shown_inputs(self, name) -> None:
        self._flush_probe_rows()   # the thermal stress of a row is that of its step
        super()._keep_shown_inputs(name)

    def _new_probe(self, cell, component):
        """FieldProbe of a point probe; its read records the buffered rows of a device run first."""
        from .probe_patches import BufferedProbe   # lazy: core.monitors
        return BufferedProbe(self._flush_probe_rows, int(cell), 0, component)

    def _append_probe_row(self, t) -> bool:
        """The probed dof values of the present device state as a device row (no host read), evaluated by
        _flush_probe_rows; False: the probes are not covered. The one predicate of the buffered probes: every probe is
        a displacement, a rate field or a point output its element patch gives (_probe_patch_covers); any other one,
        and _probe_patches False, records each step from the downloaded displacement."""
        probes = self._field_probes()
        if not probes:
            return True
        kept = self._probe_rows
        if kept is None or kept.stiffness is not self._stiffness or len(kept.probes) != len(probes):
            self._flush_probe_rows()
            kept = self._probe_rows = self._plan_probe_rows(list(probes))
        if kept.table is None:
            return False
        first = not kept.table.times
        kept.table.append(self._integrator, t)
        if first:   # the cached host inputs of the patches (expansion, initial stress, dT) are those of these steps
            self._patched_probe_values(kept.probes, displacement=kept.displacement)
        if kept.table.full:
            self._flush_probe_rows()
        return True

    def _plan_probe_rows(self, probes):
        """_ProbeRows of the probe list on this assembly (table None: not covered)."""
        from .structural_dynamics_device import ProbeRowTable   # lazy: cupy
        shown, rates, direct, patched = [], [], {}, set()
        for group, members in self._output_groups.items():
            positions = tuple(index for index, probe in enumerate(probes) if probe.field_component in members)
            if positions and self._probe_patch_covers(group):
                shown.append(self._probe_patch(group, positions, probes).dofs)
                patched.update(positions)
        for position, probe in enumerate(probes):
            if position in patched:
                continue
            field = probe.field_component
            if field not in _DISPLACEMENT_FIELDS and field not in self._dynamic_fields:
                return _ProbeRows(self._stiffness, probes, None, {}, None)
            dofs, basis = self._probe_target(position)
            (shown if field in _DISPLACEMENT_FIELDS else rates).append(dofs)
            direct[position] = (field, dofs, basis)
        shown, rates = (np.unique(np.concatenate(parts)).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)
                        for parts in (shown, rates))
        components = self.system.components
        direct = {position: (*field.split('_'),
                             np.searchsorted(shown if field in _DISPLACEMENT_FIELDS else rates, dofs), basis)
                  for position, (field, dofs, basis) in direct.items()}
        # booked (estimate): the host displacement array the patches read, zero but for the probed rows
        return _ProbeRows(self._stiffness, probes, ProbeRowTable(shown, rates, components), direct,
                          np.zeros((self._integrator.operators.n // components, components)))

    def _flush_probe_rows(self) -> None:
        """Record the buffered probe rows of the device steps (one download; nothing without rows): every reader of the
        probes, and every change of the inputs or the assembly they belong to, comes through here first."""
        kept = self._probe_rows
        if kept is None or kept.table is None or not kept.table.times:
            return
        self._integrator.check_finite()
        self._integrator.n_host_reads += 1
        for t, displacement, velocity, acceleration in kept.table.take():
            kept.displacement[kept.table.shown] = displacement
            values = self._patched_probe_values(kept.probes, displacement=kept.displacement)
            sources = {'u': displacement, 'v': velocity, 'a': acceleration}
            for position, (quantity, axis, rows, basis) in kept.direct.items():
                nodal = sources[quantity][rows]   # (k, components) at the dofs of the probe
                if axis == 'abs':
                    values[position] = float(basis @ np.sqrt(np.sum(nodal ** 2, axis=1)))
                else:
                    column = 'xyz'.index(axis)    # u_z of a 2D solid: 0
                    values[position] = float(basis @ nodal[:, column]) if column < nodal.shape[1] else 0.0
            for position, probe in enumerate(kept.probes):
                probe.record_value(np.float32(values[position]), t)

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
        """work_counters of the integrator; device steps: their number, the load vectors uploaded and the host reads of
        the state (dynamic_step_seconds is then the time of the launches, not of the device)."""
        integrator = self._integrator
        if integrator is None:
            return {}
        counters = {'dynamic_steps': integrator.n_steps, 'dynamic_factorizations': integrator.n_factorizations,
                    'dynamic_step_seconds': integrator.step_seconds}
        if integrator.on_device:
            counters.update(dynamic_device_steps=integrator.n_steps, dynamic_load_uploads=integrator.n_load_uploads,
                            dynamic_host_reads=integrator.n_host_reads)
        return counters

    def solution_state(self, materials=False) -> dict:
        """FEMSolidCommon.solution_state plus the shown rate fields (restored into _nodal; the integrator state is not
        part of a snapshot)."""
        self._ensure_outputs(self._dynamic_fields)   # a device step leaves them pending
        state = super().solution_state(materials)
        state['rates'] = {name: np.array(values) for name, values in self._nodal.items()
                          if name in self._dynamic_fields}
        return state

    def restore_solution(self, state) -> None:
        self._flush_probe_rows()   # the rows belong to the inputs of their steps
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
