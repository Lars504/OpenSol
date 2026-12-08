"""Implicit linear structural dynamics of the host-assembled plate and shell types: generalised-alpha (Newmark average
acceleration: alpha_m = alpha_f = 0) steps of M a + C v + K u = f(t) on the free dofs with Rayleigh damping C = alpha
M + beta K, one host SuperLU factor of the effective matrix kept per step size, the rest-start acceleration, energies
and end-of-step reactions."""
# The scheme is the beam's (beam.BeamPhysics._dynamic_step) with nonlinear_solid.time_parameters: unknown u1, a1 =
# (u1 - u0 - dt v0) / (beta dt^2) - (1 / (2 beta) - 1) a0, v1 = v0 + dt ((1 - gamma) a0 + gamma a1), residual R(u1) =
# M ((1 - am) a1 + am a0) + C ((1 - af) v1 + af v0) + K ((1 - af) u1 + af u0) - ((1 - af) f1 + af f0), linear in u1,
# so u1 = -J^-1 R(0) with J = (1 - am) / (beta dt^2) M + (1 - af) gamma / (beta dt) C + (1 - af) K. Supports are
# homogeneous: every vector is 0 on the held dofs, so products restricted to the free block equal the free rows of the
# full ones. Undamped Newmark conserves 1/2 v.M v + 1/2 u.K u exactly when f = 0 (the trapezoidal rule); generalised-
# alpha damps the modes near the Nyquist step by rho_infinity. Reactions: M a1 + C v1 + K u1 - f1 at the held dofs.
import numpy as np

TIME_INTEGRATIONS = ('quasi_static', 'newmark', 'generalized_alpha')
DYNAMIC_INTEGRATIONS = ('newmark', 'generalized_alpha')
ENERGY_QUANTITIES = ('kinetic_energy', 'strain_energy', 'total_energy')
_KEPT_FACTORS = 2   # step sizes whose effective-matrix factor is kept (a runner's steps share one size)


def time_callable(value):
    """A callable of t: `value` itself when callable, else the constant float(value)."""
    if callable(value):
        return value
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f'a load value must be finite, got {value!r}')
    return lambda t: number


def host_superlu(matrix, label, what):
    """scipy SuperLU of a host sparse matrix, every BLAS pool held at sparse_direct.SUPERLU_BLAS_THREADS
    (structure_conventions: threaded BLAS slows SuperLU); ValueError naming `what` for an exactly singular one."""
    import scipy.sparse.linalg

    from ...solvers.host_direct import limited_blas_threads
    from ...solvers.sparse_direct import SUPERLU_BLAS_THREADS
    try:
        with limited_blas_threads(SUPERLU_BLAS_THREADS):   # after the scipy import: the pool lookup sees _superlu
            return scipy.sparse.linalg.splu(matrix.tocsc())
    except RuntimeError as exc:   # 'Factor is exactly singular'
        raise ValueError(f'{label}: singular {what} ({exc}): the supports leave a rigid motion or a '
                         'mechanism') from None


def host_solve(factor, rhs, label):
    """factor.solve(rhs) through sparse_direct.superlu_solve; ValueError on a non-finite solution."""
    from ...solvers.sparse_direct import superlu_solve
    solution = superlu_solve(factor, np.ascontiguousarray(rhs, dtype=np.float64))
    if not np.all(np.isfinite(solution)):
        raise ValueError(f'{label}: non-finite solution (a near-singular system: check the supports)')
    return solution


def restrict(matrix, free):
    """Free-free block of a host sparse matrix as CSR."""
    return matrix[free][:, free].tocsr()


def kinetic_energy(mass, velocity) -> float:
    """1/2 v . M v [J]."""
    return 0.5 * float(velocity @ (mass @ velocity))


def strain_energy(stiffness, displacement) -> float:
    """1/2 u . K u [J]."""
    return 0.5 * float(displacement @ (stiffness @ displacement))


def energies(stiffness, mass, displacement, velocity) -> dict:
    """{ENERGY_QUANTITIES: value [J]} of a state (u, v) over every dof."""
    kinetic, strain = kinetic_energy(mass, velocity), strain_energy(stiffness, displacement)
    return {'kinetic_energy': kinetic, 'strain_energy': strain, 'total_energy': kinetic + strain}


def energy_monitor(quantity):
    """FieldProbe recording one of ENERGY_QUANTITIES (its 'cell' unused); record_energy_monitors samples it."""
    from ...core.monitors import FieldProbe
    if quantity not in ENERGY_QUANTITIES:
        raise ValueError(f"energy monitor quantity must be one of {', '.join(ENERGY_QUANTITIES)}, got {quantity!r}")
    return FieldProbe(0, 0, quantity)


def record_energy_monitors(monitors, values, t, replace_same_time) -> None:
    """One sample per monitor of `values` (energies()) at t."""
    for monitor in monitors:
        monitor.record_value(np.float32(values[monitor.field_component]), t, replace_same_time)


class LinearDynamics:
    """Newmark / generalised-alpha stepping of one host-assembled linear structure (module header). bind() takes the
    operators of each assembly; step() advances (u, v, a) by dt with the kept factor of that step size."""

    def __init__(self, label, time_integration, rho_infinity, rayleigh_alpha=0.0, rayleigh_beta=0.0):
        from .nonlinear_solid import time_parameters
        if time_integration not in DYNAMIC_INTEGRATIONS:
            raise ValueError(f"{label}: dynamics needs time_integration {' or '.join(DYNAMIC_INTEGRATIONS)}, got "
                             f'{time_integration!r}')
        if not 0.0 <= float(rho_infinity) <= 1.0:
            raise ValueError(f'{label}: rho_infinity must lie in [0, 1], got {rho_infinity!r}')
        for name, value in (('rayleigh_alpha', rayleigh_alpha), ('rayleigh_beta', rayleigh_beta)):
            if not (np.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f'{label}: {name} must be finite and >= 0, got {value!r}')
        self.label = label
        self.alpha_m, self.alpha_f, self.gamma, self.beta = time_parameters(time_integration, rho_infinity)
        self.rayleigh = (float(rayleigh_alpha), float(rayleigh_beta))
        self.n_factorizations = 0
        self.free = None
        self.stiffness = self.mass = self.damping = None
        self._k = self._m = self._c = None
        self._factors = {}

    def bind(self, stiffness, mass, free) -> None:
        """Operators of a new assembly (host CSR over every dof) and the free dofs; drops the kept factors."""
        self.free = np.asarray(free, dtype=np.int64)
        self.stiffness, self.mass = stiffness, mass
        self._k, self._m = restrict(stiffness, self.free), restrict(mass, self.free)
        alpha, beta = self.rayleigh
        if alpha > 0.0 or beta > 0.0:
            self.damping = (alpha * mass + beta * stiffness).tocsr()
            self._c = restrict(self.damping, self.free)
        else:
            self.damping = self._c = None
        self._factors = {}

    def release(self) -> None:
        """Drop the kept factors (host memory)."""
        self._factors = {}

    def initial_acceleration(self, displacement, velocity, loads) -> np.ndarray:
        """a0 over every dof from M_ff a0 = (f0 - K u0 - C v0)_f (held dofs 0); the mass factor is dropped after."""
        free = self.free
        rhs = loads[free] - self._k @ displacement[free]
        if self._c is not None:
            rhs = rhs - self._c @ velocity[free]
        factor = host_superlu(self._m, self.label, 'mass matrix (every element needs rho > 0)')
        self.n_factorizations += 1
        acceleration = np.zeros_like(displacement)
        acceleration[free] = host_solve(factor, rhs, self.label)
        return acceleration

    def _effective_factor(self, dt):
        key = float(dt)
        factor = self._factors.get(key)
        if factor is None:
            matrix = ((1.0 - self.alpha_m) / (self.beta * dt * dt)) * self._m + (1.0 - self.alpha_f) * self._k
            if self._c is not None:
                matrix = matrix + ((1.0 - self.alpha_f) * self.gamma / (self.beta * dt)) * self._c
            if len(self._factors) >= _KEPT_FACTORS:
                self._factors.pop(next(iter(self._factors)))
            factor = host_superlu(matrix, self.label, 'effective dynamic matrix')
            self._factors[key] = factor
            self.n_factorizations += 1
        return factor

    def step(self, displacement, velocity, acceleration, loads0, loads1, dt) -> tuple:
        """(u1, v1, a1) over every dof after one step of dt from (u0, v0, a0) under the loads f0 at the start and f1
        at the end (module header)."""
        if not dt > 0.0:
            raise ValueError(f'{self.label}: a time step needs dt > 0, got {dt}')
        free = self.free
        alpha_m, alpha_f, gamma, beta = self.alpha_m, self.alpha_f, self.gamma, self.beta
        u0, v0, a0 = displacement[free], velocity[free], acceleration[free]
        # kinematics and residual at u1 = 0
        a_zero = (-u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
        v_zero = v0 + dt * ((1.0 - gamma) * a0 + gamma * a_zero)
        residual = (self._m @ ((1.0 - alpha_m) * a_zero + alpha_m * a0) + alpha_f * (self._k @ u0)
                    - ((1.0 - alpha_f) * loads1[free] + alpha_f * loads0[free]))
        if self._c is not None:
            residual += self._c @ ((1.0 - alpha_f) * v_zero + alpha_f * v0)
        u1 = -host_solve(self._effective_factor(dt), residual, self.label)
        a1 = (u1 - u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
        v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)
        out = []
        for values in (u1, v1, a1):
            full = np.zeros_like(displacement)
            full[free] = values
            out.append(full)
        return tuple(out)

    def reaction(self, displacement, velocity, acceleration, loads) -> np.ndarray:
        """M a + C v + K u - f over every dof (the support forces at the held dofs, inertia and damping included)."""
        value = self.mass @ acceleration + self.stiffness @ displacement - loads
        if self.damping is not None:
            value = value + self.damping @ velocity
        return value
