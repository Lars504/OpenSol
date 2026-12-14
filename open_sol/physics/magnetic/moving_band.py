"""Rotating-machine air gap of the planar transient magnetics: the moving band as an analytical annulus element
(the Fourier 'macro element' of Abdel-Razek, Coulomb, Feliachi and Sabonnadiere, IEEE Trans. Magn. 18 (1982) 655).
The mesh holds a rotor (inside r_inner), the band annulus (r_inner < r < r_outer, air: its elements are left out of the
FEM) and a stator (outside r_outer); the rotor mesh stays in its own frame and turns by theta(t) = theta0 + omega t.
In the band A_z solves Laplace exactly: A = u0(r) + Re sum_n z_n(r) exp(i n phi), z_n(r) = alpha r^n + beta r^-n fixed
by the Fourier coefficients of the P1 traces on the two circles (z_n = (1 / pi) int g exp(-i n phi) dphi, exact for
the piecewise-linear trace in phi; the rotor's turned by exp(-i n theta)), harmonics 1..N. Its energy
    E = sum_n (D11 |z1|^2 + 2 D12 Re(z1 conj z2) + D22 |z2|^2) / 2 + (2 pi nu0 / ln rho) (u2 - u1)^2 / 2,
    D11 = D22 = pi nu0 n (1 + q^2) / (1 - q^2),  D12 = -2 pi nu0 n q / (1 - q^2),  q = rho^-n,  rho = r_outer / r_inner,
gives a dense symmetric block on the circle dofs (the rotor-rotor and stator-stator parts do not depend on theta), and
the torque on the rotor -dE/dtheta = -thickness sum_n n D12 Im(z1 exp(-i n theta) conj z2) [N m] (the Maxwell stress
integral, r-independent in the band; Arkkio's band average gives the same value). Motion 'prescribed' turns the rotor
at a fixed speed; 'dynamic' integrates J d omega/dt = T_em - T_load(t, omega, theta) - b omega, d theta/dt = omega by
backward Euler inside each field step (MagneticTransientFEMPhysics._solve_motion: speed_after per trial angle).
Only that rotor-stator part is recomputed per angle: pattern, blocks and the field basis at the fixed points are bound
once. Numpy only (scipy inside block_matrix)."""
import math

import numpy as np

from ...core.constants import MU0

_SERIES_LIMIT = 1e-2    # k L below which the ramp integral uses its series (cancellation of the closed form)
MOTIONS = ('prescribed', 'dynamic')
_SPEED_ITERATIONS = 50  # secant iterations of the scalar speed equation (one for a load torque affine in omega)
_SPEED_TOLERANCE = 1e-12   # |residual| of the speed equation relative to its largest term


def _ramp(k, length):
    """int_0^L s exp(-i k s) ds for harmonics k (N, 1) and lengths L (n,): (N, n) complex."""
    kl = k * length
    closed = 1j * length * np.exp(-1j * kl) / k + (np.exp(-1j * kl) - 1.0) / k ** 2
    series = length ** 2 * (0.5 - 1j * kl / 3.0 - kl ** 2 / 8.0 + 1j * kl ** 3 / 30.0)
    return np.where(kl < _SERIES_LIMIT, series, closed)


def trace_projection(angles, harmonics) -> tuple:
    """(Z (N, n) complex, mean (n,)) of nodal values at `angles` [rad] on a circle, the trace linear in phi between
    neighbouring nodes (periodic): z = Z @ values for harmonics 1..N, the mean (1 / 2 pi) int g = mean @ values."""
    angles = np.mod(np.asarray(angles, dtype=np.float64), 2.0 * math.pi)
    order = np.argsort(angles)
    phi = angles[order]
    if phi.size < 3 or np.any(np.diff(phi) <= 0.0):
        raise ValueError('moving band: a circle needs >= 3 nodes at distinct angles')
    previous = np.roll(phi, 1)
    previous[0] -= 2.0 * math.pi
    following = np.roll(phi, -1)
    following[-1] += 2.0 * math.pi
    left, right = phi - previous, following - phi
    k = np.arange(1, int(harmonics) + 1, dtype=np.float64)[:, None]
    rising = np.exp(-1j * k * previous) * _ramp(k, left) / left
    falling = np.exp(-1j * k * following) * np.conj(_ramp(k, right)) / right
    projection = np.empty((int(harmonics), phi.size), dtype=np.complex128)
    projection[:, order] = (rising + falling) / math.pi
    mean = np.empty(phi.size)
    mean[order] = (left + right) / (4.0 * math.pi)
    return projection, mean


class MovingBand:
    """The band of one rotating machine: geometry and motion (centre [m], radii [m], speed [rpm] (dynamic: the initial
    speed), initial angle [deg], harmonics: 0 = half the nodes of the coarser circle), bound to the circle dofs by
    bind(); the operator block per angle (cached for the last angle), torque and band fields from nodal A. Dynamic
    motion: rotor inertia [kg m^2] > 0, viscous damping [N m s/rad] >= 0, load(t, omega, theta) -> load torque [N m]
    (opposing positive rotation when > 0), the angle loop's tolerance [rad] and iteration limit. State: theta [rad]
    and speed [rad/s] of the last accepted step, the mechanical bookkeeping [J]."""

    def __init__(self, name, centre, r_inner, r_outer, speed_rpm=0.0, initial_angle=0.0, harmonics=0,
                 motion='prescribed', inertia=None, damping=0.0, load=None, angle_tolerance=1e-10,
                 max_iterations=20):
        centre = tuple(float(value) for value in centre)
        r_inner, r_outer = float(r_inner), float(r_outer)
        if not (len(centre) == 2 and all(math.isfinite(value) for value in centre)):
            raise ValueError(f"moving band '{name}': the centre must be two finite coordinates, got {centre}")
        if not (0.0 < r_inner < r_outer and math.isfinite(r_outer)):
            raise ValueError(f"moving band '{name}': needs 0 < inner_radius < outer_radius, got {r_inner}, {r_outer}")
        if not math.isfinite(float(speed_rpm)) or int(harmonics) < 0:
            raise ValueError(f"moving band '{name}': needs a finite speed and harmonics >= 0")
        self.name = name
        self.centre = centre
        self.r_inner, self.r_outer = r_inner, r_outer
        self.omega = 2.0 * math.pi * float(speed_rpm) / 60.0
        self.theta0 = math.radians(float(initial_angle))
        self.requested_harmonics = int(harmonics)
        if motion not in MOTIONS:
            raise ValueError(f"moving band '{name}': motion must be one of {', '.join(MOTIONS)}, got {motion!r}")
        self.motion = motion
        if self.dynamic:
            if inertia is None or not (math.isfinite(float(inertia)) and float(inertia) > 0.0):
                raise ValueError(f"moving band '{name}': dynamic motion needs a finite inertia > 0 kg m^2, got "
                                 f'{inertia}')
            if not (math.isfinite(float(damping)) and float(damping) >= 0.0):
                raise ValueError(f"moving band '{name}': damping must be finite and >= 0, got {damping}")
            if not (float(angle_tolerance) > 0.0 and int(max_iterations) >= 1):
                raise ValueError(f"moving band '{name}': needs angle_tolerance > 0 and max_iterations >= 1")
        self.inertia = None if inertia is None else float(inertia)
        self.damping = float(damping)
        self._load = load if load is not None else (lambda time, omega, theta: 0.0)
        self.angle_tolerance = float(angle_tolerance)
        self.max_iterations = int(max_iterations)
        self.motion_iterations = 0   # field solves of the angle loops (work counter)
        self._cached_cross = self._cached_matrix = None   # (theta, block) of the last angle
        self.times, self.torques, self.angles, self.speeds = [], [], [], []
        self.clear()

    @property
    def dynamic(self) -> bool:
        return self.motion == 'dynamic'

    def angle(self, time) -> float:
        """Prescribed rotor angle [rad] at `time` [s] (dynamic motion: ValueError, the angle is solved)."""
        if self.dynamic:
            raise ValueError(f"moving band '{self.name}': a dynamic rotor has no prescribed angle")
        return self.theta0 + self.omega * float(time)

    def load_torque(self, time, omega, theta) -> float:
        """T_load [N m] at (t [s], omega [rad/s], theta [rad]); a non-finite value raises."""
        value = float(self._load(float(time), float(omega), float(theta)))
        if not math.isfinite(value):
            raise ValueError(f"moving band '{self.name}': the load torque is {value} at t = {time:.6g} s, omega = "
                             f'{omega:.6g} rad/s')
        return value

    def speed_after(self, time, dt, torque) -> float:
        """Backward-Euler speed [rad/s] at the step end `time` from the accepted state for the electromagnetic torque
        [N m]: the root of J (omega - omega_n) / dt + b omega + T_load(t, omega, theta_n + dt omega) = torque (secant;
        exact in one step for a load affine in omega and theta); RuntimeError when it does not converge."""
        scale = self.inertia / dt

        def residual(omega):
            return (scale * (omega - self.speed) + self.damping * omega
                    + self.load_torque(time, omega, self.theta + dt * omega) - torque)
        omega_a = self.speed
        value_a = residual(omega_a)
        omega_b = omega_a - value_a / (scale + self.damping)
        for _ in range(_SPEED_ITERATIONS):
            value_b = residual(omega_b)
            size = max(abs(torque), scale * max(abs(omega_b), abs(self.speed)), self.damping * abs(omega_b), 1e-300)
            if abs(value_b) <= _SPEED_TOLERANCE * size:
                return omega_b
            if value_b == value_a:
                break
            omega_a, value_a, omega_b = omega_b, value_b, omega_b - value_b * (omega_b - omega_a) / (value_b - value_a)
        raise RuntimeError(f"moving band '{self.name}': the speed equation at t = {time:.6g} s did not converge (a "
                           'load torque not smooth in omega?): use a smaller time_step')

    def commit(self, time, dt, theta, speed, torque) -> None:
        """Accept a step ending at `time`: state, mechanical bookkeeping (dynamic: friction b omega^2 dt and load
        T_load omega dt, right-point as the backward-Euler step) and the series."""
        if self.dynamic:
            self.friction_energy += self.damping * speed * speed * dt
            self.load_energy += self.load_torque(time, speed, theta) * speed * dt
        self.theta, self.speed = float(theta), float(speed)
        self.record(time, theta, torque)

    @property
    def kinetic_energy(self) -> float:
        """(1/2) J omega^2 [J] (0 for prescribed motion: no inertia)."""
        return 0.0 if not self.dynamic else 0.5 * self.inertia * self.speed ** 2

    def state(self) -> dict:
        return {'torque': self.torque, 'theta': self.theta, 'speed': self.speed,
                'mechanical_work': self.mechanical_work, 'friction_energy': self.friction_energy,
                'load_energy': self.load_energy}

    def restore(self, state) -> None:
        for key, value in state.items():
            setattr(self, key, value)

    def polar(self, points) -> tuple:
        """(r, phi) of points (n, 2) about the centre."""
        dx, dy = points[:, 0] - self.centre[0], points[:, 1] - self.centre[1]
        return np.hypot(dx, dy), np.arctan2(dy, dx)

    def bind(self, inner_dofs, inner_points, outer_dofs, outer_points, n_dofs, field_points) -> None:
        """Circle dofs (rotor side inner, stator side outer) and their points (rotor points in the rotor frame at
        theta = 0, i.e. as meshed), the points (k, 2) inside the annulus `flux` evaluates (stator frame); the harmonics
        and everything theta does not change: projections, rotor and stator blocks, sparsity pattern, field basis."""
        smaller = min(len(inner_dofs), len(outer_dofs))
        harmonics = self.requested_harmonics or smaller // 2
        if not 1 <= harmonics <= smaller // 2:
            raise ValueError(f"moving band '{self.name}': harmonics {harmonics} must lie in 1 .. {smaller // 2} (half "
                             'the nodes of the coarser circle; more would alias the P1 traces)')
        self.harmonics = harmonics
        self.inner_dofs = np.asarray(inner_dofs, dtype=np.int64)
        self.outer_dofs = np.asarray(outer_dofs, dtype=np.int64)
        self._inner_projection, self._inner_mean = trace_projection(self.polar(inner_points)[1], harmonics)
        self._outer_projection, self._outer_mean = trace_projection(self.polar(outer_points)[1], harmonics)
        nu0 = 1.0 / MU0
        n = np.arange(1, harmonics + 1, dtype=np.float64)
        self._ratio = self.r_outer / self.r_inner
        q = self._ratio ** -n
        self._q = q
        self._n = n
        self._diagonal = math.pi * nu0 * n * (1.0 + q * q) / (1.0 - q * q)
        self._coupling = -2.0 * math.pi * nu0 * n * q / (1.0 - q * q)
        self._mean_weight = 2.0 * math.pi * nu0 / math.log(self._ratio)
        Zr, Zs = self._inner_projection, self._outer_projection
        mr, ms = self._inner_mean, self._outer_mean
        inner_block = (np.real(Zr.T @ (self._diagonal[:, None] * np.conj(Zr)))
                       + self._mean_weight * np.outer(mr, mr))
        outer_block = (np.real(Zs.T @ (self._diagonal[:, None] * np.conj(Zs)))
                       + self._mean_weight * np.outer(ms, ms))
        # Re(X^T conj(Zs)) of the rotor-stator block as one real product over the stacked parts
        self._outer_parts = np.concatenate((Zs.real, Zs.imag))
        self._cross_mean = self._mean_weight * np.outer(mr, ms)
        self._bind_pattern(int(n_dofs), inner_block, outer_block)
        self._bind_field_points(np.asarray(field_points, dtype=np.float64))
        self._cached_cross = self._cached_matrix = None

    def _bind_pattern(self, n_dofs, inner_block, outer_block) -> None:
        """Canonical CSR index arrays of the dense block on the circle dofs, its values without the rotor-stator part
        and the slots of that part and its transpose in them."""
        dofs = np.concatenate((self.inner_dofs, self.outer_dofs))
        size, n_inner = dofs.size, self.inner_dofs.size
        order = np.argsort(dofs)
        rank = np.empty(size, dtype=np.int64)   # position of each circle dof among the sorted ones
        rank[order] = np.arange(size)
        block = np.zeros((size, size))
        block[:n_inner, :n_inner] = inner_block
        block[n_inner:, n_inner:] = outer_block
        self._fixed_values = block[np.ix_(order, order)].ravel()
        inner_rank, outer_rank = rank[:n_inner, None], rank[None, n_inner:]
        self._cross_slots = inner_rank * size + outer_rank        # entries (rotor dof, stator dof)
        self._transposed_slots = outer_rank * size + inner_rank   # entries (stator dof, rotor dof)
        index_type = np.int32 if max(size * size, n_dofs) <= np.iinfo(np.int32).max else np.int64
        row_entries = np.zeros(n_dofs + 1, dtype=index_type)
        row_entries[dofs + 1] = size
        self._indptr = np.cumsum(row_entries, dtype=index_type)
        self._indices = np.tile(dofs[order].astype(index_type), size)
        self._n_dofs = n_dofs

    def _bind_field_points(self, points) -> None:
        """Field basis at the fixed points: n x^n and n x^-n waves over r, (k, N) complex each."""
        r, phi = self.polar(points)
        x = (r / self.r_inner)[:, None]
        n, q = self._n[None, :], self._q[None, :]
        wave = n * np.exp(1j * n * phi[:, None]) / (r[:, None] * (1.0 - q * q))
        self._rising_basis = (x / self._ratio) ** n * wave
        self._falling_basis = x ** -n * wave
        self._mean_basis = 1.0 / (r * math.log(self._ratio))
        self._field_cos, self._field_sin = np.cos(phi), np.sin(phi)

    def cross_block(self, theta) -> np.ndarray:
        """(inner, outer) rotor-stator part of the band energy Hessian, the only one that turns (cached for the last
        angle; never write into it)."""
        if self._cached_cross is None or self._cached_cross[0] != theta:
            turned = (self._coupling * np.exp(-1j * self._n * theta))[:, None] * self._inner_projection
            cross = np.concatenate((turned.real, turned.imag)).T @ self._outer_parts - self._cross_mean
            self._cached_cross = (theta, cross)
        return self._cached_cross[1]

    def block_matrix(self, cross):
        """scipy CSR (n_dofs, n_dofs) of the band block with the rotor-stator part `cross` (inner, outer)."""
        from scipy.sparse import csr_matrix   # lazy: scipy only inside functions
        values = self._fixed_values.copy()
        values[self._cross_slots] = cross
        values[self._transposed_slots] = cross
        matrix = csr_matrix((values, self._indices, self._indptr), shape=(self._n_dofs, self._n_dofs), copy=False)
        matrix.has_canonical_format = True
        return matrix

    def matrix(self, theta):
        """scipy CSR (n_dofs, n_dofs) of the band energy Hessian at rotor angle theta (cached for the last angle)."""
        if self._cached_matrix is None or self._cached_matrix[0] != theta:
            self._cached_matrix = (theta, self.block_matrix(self.cross_block(theta)))
        return self._cached_matrix[1]

    def cross_entries(self, rows, columns) -> np.ndarray:
        """Flat index into cross_block of the operator entries (rows, columns) (dofs, one on each circle)."""
        inner_position = np.full(self._n_dofs, -1, dtype=np.int64)
        outer_position = inner_position.copy()
        inner_position[self.inner_dofs] = np.arange(self.inner_dofs.size)
        outer_position[self.outer_dofs] = np.arange(self.outer_dofs.size)
        rotor_row = inner_position[rows] >= 0
        inner = np.where(rotor_row, inner_position[rows], inner_position[columns])
        outer = np.where(rotor_row, outer_position[columns], outer_position[rows])
        if (inner < 0).any() or (outer < 0).any():
            raise RuntimeError(f"moving band '{self.name}': an operator entry does not join its two circles")
        return inner * self.outer_dofs.size + outer

    def _coefficients(self, values, theta) -> tuple:
        """(z1 turned into the stator frame, z2, u1, u2) of nodal A."""
        inner, outer = values[self.inner_dofs], values[self.outer_dofs]
        z1 = (self._inner_projection @ inner) * np.exp(-1j * self._n * theta)
        z2 = self._outer_projection @ outer
        return z1, z2, float(self._inner_mean @ inner), float(self._outer_mean @ outer)

    def torque_of(self, values, theta, thickness) -> float:
        """Torque on the rotor about +z [N m] for the out-of-plane length `thickness`."""
        z1, z2, _, _ = self._coefficients(values, theta)
        return -float(thickness) * float(np.sum(self._n * self._coupling * np.imag(z1 * np.conj(z2))))

    def flux(self, values, theta) -> tuple:
        """(B_x, B_y) [T] of the band solution at the bound field points (stator frame)."""
        z1, z2, u1, u2 = self._coefficients(values, theta)
        rising = self._rising_basis @ (z2 - z1 * self._q)      # sum n alpha x^n exp(i n phi) / r
        falling = self._falling_basis @ (z1 - z2 * self._q)    # sum n beta x^-n exp(i n phi) / r
        b_r = -np.imag(rising + falling)                       # (1 / r) dA/dphi
        b_phi = -((u2 - u1) * self._mean_basis + np.real(rising - falling))   # -dA/dr
        return (b_r * self._field_cos - b_phi * self._field_sin,
                b_r * self._field_sin + b_phi * self._field_cos)

    def record(self, time, theta, torque) -> None:
        self.torque = torque
        self.times.append(float(time))
        self.angles.append(math.degrees(theta))
        self.torques.append(float(torque))
        self.speeds.append(self.speed * 60.0 / (2.0 * math.pi))

    def clear(self) -> None:
        """Back to rest at t = 0: the initial angle and speed, zero bookkeeping, empty series."""
        self.torque = 0.0
        self.theta, self.speed = self.theta0, self.omega
        self.mechanical_work = 0.0    # field work on the rotor at frozen flux: sum E_band(A_n, theta_n) - (.., theta_n+1)
        self.friction_energy = 0.0
        self.load_energy = 0.0
        self.times.clear()
        self.torques.clear()
        self.angles.clear()
        self.speeds.clear()
