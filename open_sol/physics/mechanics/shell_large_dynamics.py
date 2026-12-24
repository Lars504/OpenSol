"""Dynamics of the shell at large deflection (shell.py, large_deflection with newmark / generalized_alpha): one implicit
step of M a + C v + f_int(u) = f_ext(t) by Newton iterations on the tangent of shell_large_deflection.LargeDeflection
with the scheme and the consistent mass of plate_shell_dynamics.LinearDynamics. Host numpy / scipy."""
# The step from (u0, v0, a0) to u1, scheme constants a_m, a_f, gamma, beta of nonlinear_solid.time_parameters:
#   a1 = (u1 - u0 - dt v0) / (beta dt^2) - (1 / (2 beta) - 1) a0,    v1 = v0 + dt ((1 - gamma) a0 + gamma a1),
#   R(u1) = M ((1 - a_m) a1 + a_m a0) + C ((1 - a_f) v1 + a_f v0) - (1 - a_f) g(u1, t1) - a_f g0 = 0,
# g(u, t) = f_ext(t) - f_int(u; s0(t)) the force left for the inertia (g0: of the start). The internal forces are
# averaged over the step's ends, not evaluated at an averaged state.
#   dR/du1 = B + (1 - a_f) K_T(u1),   B = (1 - a_m) / (beta dt^2) M + (1 - a_f) gamma / (beta dt) C.
# Damping: C = alpha M + beta K0 with the stiffness K0 of the undeformed shell without initial stress. It is constant,
# symmetric and never feeds energy in, which beta K_T would where K_T is indefinite (snap-through). Price: beta damps
# the linear strain rate, so it also brakes a large rigid rotation, by about the rotation squared; alpha M brakes every
# motion.
# Line search: R is the gradient of a potential of u1 (M, C and K_T symmetric), quartic along an update d, so its
# slope is the cubic of LargeDeflection._slope_terms x (1 - a_f) plus the linear term d . B d: the same exact search.
# Factor: kept over iterations and steps of one dt while an iteration leaves at most KEPT_CONTRACTION of the residual,
# else rebuilt at the present state. Its direction then only costs iterations, never accuracy: convergence is judged by
# the residual, against its value at u1 = u0, with the round-off backstops of LargeDeflection.
# Failure (no descent direction: a step too long for an indefinite K_T; no convergence): the step is halved, at most
# max_cuts times deep, the loads taken at the times in between; then RuntimeError.
# Energy: exact conservation is not guaranteed by either scheme for f_int cubic in u. Newmark (average acceleration)
# has no algorithmic damping and conserves the energy of the linear shell exactly; at large deflection the energy
# wavers by O(dt^2) and can grow with steps that do not resolve the motion. generalized_alpha damps the motions that dt
# does not resolve (rho_infinity: factor per step of the highest ones), and is the choice for snap-through. An
# energy-conserving rule (stress averaged over the step) is not built.
# An unstable equilibrium is no error here: the shell leaves it by itself, given a disturbance to start from.
import numpy as np

from .plate_shell_dynamics import equilibrated_superlu, host_solve, host_superlu, restrict
from .shell_large_deflection import ROUND_OFF, UPDATE_FLOOR, _NotConverged

KEPT_CONTRACTION = 0.1      # residual left by one iteration up to which the factor is kept
SAME_STEP = 1e-9            # relative difference of two step sizes that share B and the factor


class LargeDynamics:
    """Steps of one assembled shell; newton: its LargeDeflection, dynamics: its bound LinearDynamics (operators, scheme
    constants, counters). A state is (u, v, a, g), each (n_dofs,)."""

    def __init__(self, newton, dynamics):
        self.newton, self.dynamics = newton, dynamics
        self._factor = self._dt = self._inertia = None

    def _full(self, reduced):
        full = np.zeros(self.newton.n_dofs)
        full[self.newton.free] = reduced
        return full

    def _damped(self, velocity):
        damping = self.dynamics.damping
        return 0.0 if damping is None else damping @ velocity

    def initial_state(self, u, v, external, initial) -> tuple:
        """The state of (u, v) with a from M_ff a = (g - C v)_f, held dofs at rest."""
        left = external - self.newton.internal_forces(u, initial)
        free, dynamics = self.newton.free, self.dynamics
        factor = host_superlu(restrict(dynamics.mass, free), dynamics.label,
                              'mass matrix (every element needs rho > 0)', self.newton.model_check)
        dynamics.n_factorizations += 1
        return u, v, self._full(host_solve(factor, (left - self._damped(v))[free], dynamics.label)), left

    def reaction(self, state) -> np.ndarray:
        """M a + C v + f_int - f_ext over every dof."""
        _, v, a, left = state
        return self.dynamics.mass @ a + self._damped(v) - left

    def advance(self, state, loads_at, start, end) -> tuple:
        """The state at `end`, also shown by the LargeDeflection; loads_at(t) -> (external load (n_dofs,), initial
        resultants (m, 6)), last called at `end`. RuntimeError after max_cuts halvings; the given state is never
        written."""
        state, loads = self._march(state, loads_at, start, end, 0)
        self.newton._note_rotation(state[0])
        self.newton.show(state[0], *loads)
        return state

    def _march(self, state, loads_at, start, end, depth):
        try:
            loads = loads_at(end)
            return self._step(state, *loads, end - start), loads
        except _NotConverged as exc:
            self._factor = None
            if depth >= self.newton.max_cuts:
                raise RuntimeError(
                    f'{self.newton.label}: large deflection: the step [{start:.6g}, {end:.6g}] s did not converge '
                    f'after {depth} step halvings ({exc}): use a smaller time_step, raise max_cuts or max_iterations, '
                    'or damp the unresolved motions (generalized_alpha with a small rho_infinity)') from None
        self.newton.n_cuts += 1
        middle = 0.5 * (start + end)
        state, _ = self._march(state, loads_at, start, middle, depth + 1)
        return self._march(state, loads_at, middle, end, depth + 1)

    def _set_step(self, dt):
        """B over every dof; drops the factor of another step size (differences of times agree to round-off only)."""
        if self._dt is not None and abs(dt - self._dt) <= SAME_STEP * dt:
            return
        dynamics = self.dynamics
        inertia = ((1.0 - dynamics.alpha_m) / (dynamics.beta * dt * dt)) * dynamics.mass
        if dynamics.damping is not None:
            inertia = inertia + ((1.0 - dynamics.alpha_f) * dynamics.gamma / (dynamics.beta * dt)) * dynamics.damping
        self._inertia, self._reduced = inertia, restrict(inertia, self.newton.free)
        self._dt, self._factor = dt, None

    def _factorize(self, operator, resultants):
        newton = self.newton
        matrix = self._reduced + (1.0 - self.dynamics.alpha_f) * newton.pattern.reduced(
            newton.tangent_data(operator, resultants))
        try:
            self._factor = equilibrated_superlu(matrix)
        except RuntimeError as exc:   # 'Factor is exactly singular'
            raise _NotConverged(f'singular effective tangent ({exc})') from None
        newton.n_factorizations += 1

    def _step(self, state, external, initial, dt):
        newton, dynamics = self.newton, self.dynamics
        alpha_m, alpha_f, gamma, beta = dynamics.alpha_m, dynamics.alpha_f, dynamics.gamma, dynamics.beta
        u0, v0, a0, left0 = state
        self._set_step(dt)
        applied = max(newton._norm(external), newton._norm(newton._initial_forces(initial)))
        u, previous, settled = u0, None, False   # settled: only round-off is left to gain
        for iteration in range(newton.max_iterations + 1):
            a1 = (u - u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
            v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)
            operator, resultants = newton.tangent_operator(u), newton.resultants(u, initial)
            internal = newton._forces(u, operator, resultants)
            left = external - internal
            inertia = dynamics.mass @ ((1.0 - alpha_m) * a1 + alpha_m * a0)
            residual = inertia + self._damped((1.0 - alpha_f) * v1 + alpha_f * v0) - (1.0 - alpha_f) * left
            residual -= alpha_f * left0
            if not np.all(np.isfinite(residual)):
                raise _NotConverged('non-finite forces')
            residual[~newton.free_mask] = 0.0
            error = newton._norm(residual)
            if iteration == 0:
                begin = error
            if settled or error <= max(newton.tolerance * begin if iteration else 0.0,
                            ROUND_OFF * max(applied, newton._norm(internal), newton._norm(inertia))):
                return u, v1, a1, left
            if iteration == newton.max_iterations:
                raise _NotConverged(f'residual still {error / begin:.2g} of its start after {iteration} iterations')
            fresh = self._factor is None or (previous is not None and error > KEPT_CONTRACTION * previous)
            if fresh:
                self._factorize(operator, resultants)
            previous = error
            update = self._full(-self._factor.solve(residual[newton.free]))
            if not np.all(np.isfinite(update)):
                raise _NotConverged('non-finite update')
            slope = float(residual @ update)
            if not slope < 0.0:
                raise _NotConverged('the effective tangent stiffness is indefinite: the step is too long for the '
                                    'softening of the shell')
            cubic, square, first = newton._slope_terms(update, operator, resultants)
            share = 1.0 - alpha_f
            fraction = newton._first_root(share * cubic, share * square,
                                          share * first + float(update @ (self._inertia @ update)), slope)
            u = u + fraction * update
            newton.n_iterations += 1
            if fraction == 1.0 and newton._weight(update) <= UPDATE_FLOOR * max(newton._weight(u), newton._weight(u0)):
                if fresh:   # quadratic convergence: the error left is of the square of the update
                    settled = True
                else:
                    self._factor = None
        raise AssertionError('unreachable')
