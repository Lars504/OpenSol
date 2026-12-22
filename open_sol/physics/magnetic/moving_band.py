"""Rotating-machine air gap of the planar transient magnetics: the moving band as an analytical annulus element
(the Fourier 'macro element' of Abdel-Razek, Coulomb, Feliachi and Sabonnadiere, IEEE Trans. Magn. 18 (1982) 655).
The mesh holds a rotor (inside r_inner), the band annulus (r_inner < r < r_outer, air: its elements are left out of the
FEM) and a stator (outside r_outer); the rotor mesh stays in its own frame and turns by theta(t) = theta0 + omega t.
In the band A_z solves Laplace exactly: A = u0(r) + Re sum_n z_n(r) exp(i n phi), z_n(r) = alpha r^n + beta r^-n fixed
by the Fourier coefficients of the P1 traces on the two circles (z_n = (1 / pi) int g exp(-i n phi) dphi, exact for
the piecewise-linear trace in phi; the rotor's turned by exp(-i n theta)) of the harmonic orders n. Its energy
    E = sum_n (D11 |z1|^2 + 2 D12 Re(z1 conj z2) + D22 |z2|^2) / 2 + (2 pi nu0 / ln rho) (u2 - u1)^2 / 2,
    D11 = D22 = pi nu0 n (1 + q^2) / (1 - q^2),  D12 = -2 pi nu0 n q / (1 - q^2),  q = rho^-n,  rho = r_outer / r_inner,
gives a dense symmetric block on the circle dofs (the rotor-rotor and stator-stator parts do not depend on theta), and
the torque on the rotor -dE/dtheta = -thickness sum_n n D12 Im(z1 exp(-i n theta) conj z2) [N m] (the Maxwell stress
integral, r-independent in the band; Arkkio's band average gives the same value).
Full turn: orders n = 1..N and the mean term. Sector model (set_sector: one of p_s = copies sectors of angle alpha = 2
pi / p_s with periodic or antiperiodic ties on the radial cuts of rotor and stator): only the orders the symmetry
allows exist, A(phi + alpha) = s A(phi) gives exp(i n alpha) = s, i.e. n alpha = 2 pi k (periodic, n = k p_s) or
n alpha = (2 k + 1) pi (antiperiodic, n = (2 k + 1) p_s / 2, p_s even; no mean term: the trace has zero mean). The
full-turn coefficients are then p_s x the integrals over the sector arc (the trace of each other sector is the
image s^j of this one: the turned rotor's trace beyond the cut is that image, which the exp(-i n theta) turn of these
orders supplies with its sign), the arc's end node is folded into its start node with the tie sign (one column per
tie class), harmonics N counts the orders kept per sector. The block, energy_of and the bookkeeping are those of the
drawn sector (E / p_s); torque_of is the whole machine's (all p_s sectors).
Motion 'prescribed' turns the rotor at a fixed speed; 'dynamic' integrates J d omega/dt = T_em - T_load(t, omega,
theta) - b omega, d theta/dt = omega by backward Euler inside each field step
(MagneticTransientFEMPhysics._solve_motion: speed_after per trial angle; J, b and T_load of the whole machine, as the
torque). Only that rotor-stator part is
recomputed per angle: pattern, blocks and the field basis at the fixed points are bound once. It acts through the
2 N (+ 1 mean) Fourier amplitudes of each circle, so a linear model solves every angle on one factor and a small dense
system (CondensedBand). The periodic steady state (periodic_band.PeriodicBand) uses the angle-mean block (mean_matrix),
the per-order coupling coefficients (coupling) and the amplitude-level energy / flux (energy_of_amplitudes,
flux_of_amplitudes). The backward-Euler speed equation (implicit_speed) and the rigid-rotor state RigidRotor are
shared with the 3D rotors (sliding3d, motion3d dynamic motion). Numpy only (scipy inside block_matrix and
CondensedBand.turn)."""
import math

import numpy as np

from ...core.constants import MU0
from ...core.model_check import STRICT

_SERIES_LIMIT = 1e-2    # k L below which the ramp integral uses its series (cancellation of the closed form)
MOTIONS = ('prescribed', 'dynamic')
_SPEED_ITERATIONS = 50  # secant iterations of the scalar speed equation (one for a load torque affine in omega)
_SPEED_TOLERANCE = 1e-12   # |residual| of the speed equation relative to its largest term
_COMPLIANCE_COLUMNS = 64   # right-hand sides per block solve of CondensedBand (bounds its dense block's memory)
_END_TOLERANCE = 1e-6      # rad: a sector circle node this close to a radial cut lies on it (mesh points on a cut face)


def _ramp(k, length):
    """int_0^L s exp(-i k s) ds for harmonics k (N, 1) and lengths L (n,): (N, n) complex."""
    kl = k * length
    closed = 1j * length * np.exp(-1j * kl) / k + (np.exp(-1j * kl) - 1.0) / k ** 2
    series = length ** 2 * (0.5 - 1j * kl / 3.0 - kl ** 2 / 8.0 + 1j * kl ** 3 / 30.0)
    return np.where(kl < _SERIES_LIMIT, series, closed)


def _hat_integrals(k, previous, following, left, right) -> np.ndarray:
    """int hat_j exp(-i k phi) dphi (N, n) of the hats rising over `left` from `previous` and falling over `right` to
    `following` (a zero length: that side is absent, an end node of an arc)."""
    has_left, has_right = left > 0.0, right > 0.0
    safe_left, safe_right = np.where(has_left, left, 1.0), np.where(has_right, right, 1.0)
    rising = np.exp(-1j * k * previous) * _ramp(k, safe_left) / safe_left
    falling = np.exp(-1j * k * following) * np.conj(_ramp(k, safe_right)) / safe_right
    return np.where(has_left, rising, 0.0) + np.where(has_right, falling, 0.0)


def trace_projection(angles, orders, arc=None) -> tuple:
    """(Z (N, n) complex, mean (n,)) of nodal values at `angles` [rad] about the band centre, the trace linear in phi
    between neighbouring nodes: z = Z @ values the full-turn coefficients (1 / pi) int g exp(-i n phi) dphi of the
    integer harmonic `orders` n (N,), the mean (1 / 2 pi) int g = mean @ values. arc None: the nodes go round the
    full circle (periodic). arc (start [rad], width [rad], copies): the angles cover [start, start + width] with a node
    at each end (one sector of a trace repeated `copies` times round the circle as its periodic / antiperiodic image;
    exact for the orders of that symmetry, exp(i n width) = sign): the integrals over the arc x copies, one-sided hats
    at the two end nodes (the caller folds the end node into the start node with the tie sign)."""
    angles = np.asarray(angles, dtype=np.float64)
    if arc is None:
        angles = np.mod(angles, 2.0 * math.pi)
    order = np.argsort(angles)
    phi = angles[order]
    if phi.size < (3 if arc is None else 2) or np.any(np.diff(phi) <= 0.0):
        raise ValueError('moving band: a circle needs >= 3 nodes (an arc >= 2) at distinct angles')
    if arc is None:
        previous = np.roll(phi, 1)
        previous[0] -= 2.0 * math.pi
        following = np.roll(phi, -1)
        following[-1] += 2.0 * math.pi
        scale = 1.0
    else:
        start, width, scale = float(arc[0]), float(arc[1]), float(arc[2])
        if abs(phi[0] - start) > _END_TOLERANCE or abs(phi[-1] - start - width) > _END_TOLERANCE:
            raise ValueError(f'moving band: the arc nodes span {phi[0]:.9g} .. {phi[-1]:.9g} rad, not the sector '
                             f'{start:.9g} .. {start + width:.9g} rad')
        previous = np.concatenate((phi[:1], phi[:-1]))
        following = np.concatenate((phi[1:], phi[-1:]))
    left, right = phi - previous, following - phi
    k = np.asarray(orders, dtype=np.float64)[:, None]
    projection = np.empty((k.shape[0], phi.size), dtype=np.complex128)
    projection[:, order] = scale / math.pi * _hat_integrals(k, previous, following, left, right)
    mean = np.empty(phi.size)
    mean[order] = scale * (left + right) / (4.0 * math.pi)
    return projection, mean


def implicit_speed(inertia, damping, load, speed, angle, time, dt, torque, label) -> float:
    """Backward-Euler speed [rad/s] at the step end `time` [s] of a rigid rotor at (speed [rad/s], angle [rad]) for the
    electromagnetic torque [N m]: the root of J (omega - omega_n) / dt + b omega + T_load(t, omega, theta_n + dt omega)
    = torque (inertia J [kg m^2] > 0, damping b [N m s] >= 0, load(t, omega, theta) [N m]; secant, exact in one step
    for a load affine in omega and theta); RuntimeError naming `label` when it does not converge. Shared by the planar
    moving band and the 3D rotors (sliding3d, motion3d)."""
    scale = inertia / dt

    def residual(omega):
        return scale * (omega - speed) + damping * omega + load(time, omega, angle + dt * omega) - torque
    omega_a = speed
    value_a = residual(omega_a)
    omega_b = omega_a - value_a / (scale + damping)
    for _ in range(_SPEED_ITERATIONS):
        value_b = residual(omega_b)
        size = max(abs(torque), scale * max(abs(omega_b), abs(speed)), damping * abs(omega_b), 1e-300)
        if abs(value_b) <= _SPEED_TOLERANCE * size:
            return omega_b
        if value_b == value_a:
            break
        omega_a, value_a, omega_b = omega_b, value_b, omega_b - value_b * (omega_b - omega_a) / (value_b - value_a)
    raise RuntimeError(f'{label}: the speed equation at t = {time:.6g} s did not converge (a load torque not smooth '
                       'in omega?): use a smaller time_step')


class RigidRotor:
    """Equation of motion of a rigid rotor of the 3D transient magnetics (sliding3d dynamic motion, motion3d dynamic
    moving conductors), the planar band's conventions: J d omega/dt = T_em - T_load(t, omega, theta) - b omega,
    d theta/dt = omega, backward Euler (implicit_speed); inertia J [kg m^2] > 0, damping b [N m s] >= 0, load(t,
    omega, theta) -> T_load [N m] (> 0 opposes positive rotation), all of the whole machine. State: theta [rad],
    omega [rad/s] of the last accepted step; the cumulative friction b omega^2 dt and load T_load omega dt [J]
    (right-point, as the step) and the initial kinetic energy (the mechanical side of the energy balance)."""

    def __init__(self, label, inertia, damping=0.0, load=None, theta0=0.0, omega0=0.0):
        if inertia is None or not (math.isfinite(float(inertia)) and float(inertia) > 0.0):
            raise ValueError(f'{label}: dynamic motion needs a finite inertia > 0 kg m^2, got {inertia}')
        if not (math.isfinite(float(damping)) and float(damping) >= 0.0):
            raise ValueError(f'{label}: damping must be finite and >= 0, got {damping}')
        self.label = label
        self.inertia, self.damping = float(inertia), float(damping)
        self._load = load if load is not None else (lambda time, omega, theta: 0.0)
        self.theta0, self.omega0 = float(theta0), float(omega0)
        self.clear()

    def clear(self) -> None:
        """Back to rest at t = 0: the initial angle and speed, zero friction / load work."""
        self.theta, self.omega = self.theta0, self.omega0
        self.friction_energy = self.load_energy = 0.0

    def load_torque(self, time, omega, theta) -> float:
        """T_load [N m]; a non-finite value raises."""
        value = float(self._load(float(time), float(omega), float(theta)))
        if not math.isfinite(value):
            raise ValueError(f'{self.label}: the load torque is {value} at t = {time:.6g} s, omega = {omega:.6g} rad/s')
        return value

    def speed_after(self, time, dt, torque) -> float:
        """Backward-Euler omega [rad/s] at the step end for the whole-machine electromagnetic torque [N m]."""
        return implicit_speed(self.inertia, self.damping, self.load_torque, self.omega, self.theta, time, dt, torque,
                              self.label)

    def commit(self, time, dt, theta, omega) -> None:
        """Accept a step ending at `time`: the state and the right-point friction / load work."""
        self.friction_energy += self.damping * omega * omega * dt
        self.load_energy += self.load_torque(time, omega, theta) * omega * dt
        self.theta, self.omega = float(theta), float(omega)

    @property
    def kinetic_energy(self) -> float:
        """(1/2) J omega^2 [J]."""
        return 0.5 * self.inertia * self.omega ** 2

    def rest(self, work) -> float:
        """Mechanical rest [J] of the cumulative field work on the rotor `work` [J, whole machine]: work - (kinetic -
        initial kinetic) - friction - load (backward Euler's damping of the swing, plus each rotor's own mismatch
        between the torque its motion used and the work the field balance books)."""
        return (float(work) - (self.kinetic_energy - 0.5 * self.inertia * self.omega0 ** 2) - self.friction_energy
                - self.load_energy)

    def state(self) -> tuple:
        return self.theta, self.omega, self.friction_energy, self.load_energy

    def restore(self, state) -> None:
        self.theta, self.omega, self.friction_energy, self.load_energy = (float(value) for value in state)


class MovingBand:
    """The band of one rotating machine: geometry and motion (centre [m], radii [m], speed [rpm] (dynamic: the initial
    speed), initial angle [deg], harmonics: orders kept (per sector in a sector model), 0 = half the segments of the
    coarser circle (arc)), bound to the circle dofs by bind() (after set_sector in a sector model); the operator
    block per angle (cached for the last angle), torque and band fields from nodal A. Dynamic motion: rotor inertia
    [kg m^2] > 0, viscous damping [N m s/rad] >= 0, load(t, omega, theta) -> load torque [N m] (opposing positive
    rotation when > 0), the angle loop's tolerance [rad] and iteration limit, all of the whole machine. State: theta
    [rad] and speed [rad/s] of the last accepted step, the mechanical bookkeeping [J] (whole machine)."""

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
        # sector model (set_sector): copies p_s of the drawn sector, tie sign s, the sector's start angle and width
        # [rad] about the centre (None: the full turn); sector_ends ((start dof, end dof) of the rotor and the stator
        # arc, bind) for the solver's tie check
        self.copies, self.sign, self.sector = 1, 1.0, None
        self.sector_ends = ()
        self.times, self.torques, self.angles, self.speeds = [], [], [], []
        self.clear()

    @property
    def dynamic(self) -> bool:
        return self.motion == 'dynamic'

    def set_sector(self, copies, sign, start, width) -> None:
        """The model is one of `copies` sectors of `width` [rad] (= 2 pi / copies) starting at angle `start` [rad]
        about the centre, A(phi + width) = sign A(phi) on rotor and stator (sign +1 periodic, -1 antiperiodic: an even
        copies count); before bind."""
        copies, sign, width = int(copies), float(sign), float(width)
        if copies < 2 or sign not in (1.0, -1.0) or (sign < 0.0 and copies % 2):
            raise ValueError(f"moving band '{self.name}': a sector needs copies >= 2 (even when antiperiodic) and sign "
                             f'+-1, got {copies}, {sign}')
        if abs(width * copies - 2.0 * math.pi) > 1e-9:
            raise ValueError(f"moving band '{self.name}': the sector width {width:.9g} rad is not 2 pi / {copies}")
        self.copies, self.sign, self.sector = copies, sign, (float(start), width)

    @property
    def has_mean(self) -> bool:
        """The band carries the mean term (u2 - u1): not across antiperiodic ties (the trace has zero mean)."""
        return self.sign > 0.0

    def orders(self, count) -> np.ndarray:
        """The first `count` harmonic orders n the symmetry allows (float64): 1..N on the full turn, k p_s periodic,
        (2 k - 1) p_s / 2 antiperiodic (k = 1..N)."""
        index = np.arange(1, int(count) + 1, dtype=np.float64)
        if self.sign < 0.0:
            return (2.0 * index - 1.0) * (self.copies // 2)
        return index * self.copies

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
        [N m]: implicit_speed with this band's inertia, damping, load, speed and angle."""
        return implicit_speed(self.inertia, self.damping, self.load_torque, self.speed, self.theta, time, dt, torque,
                              f"moving band '{self.name}'")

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

    def bind(self, inner_dofs, inner_points, outer_dofs, outer_points, n_dofs, field_points,
             check=STRICT) -> None:
        """Circle dofs (rotor side inner, stator side outer) and their points (rotor points in the rotor frame at
        theta = 0, i.e. as meshed), the points (k, 2) inside the annulus `flux` evaluates (stator frame); the harmonics
        and everything theta does not change: projections, rotor and stator blocks, sparsity pattern, field basis. A
        sector model (set_sector) takes the arc nodes with one node on each cut and folds the end one into the start
        one (sector_ends). More harmonics than half the coarser circle's segments warn (check: the ModelCheck of the
        solver's domain): the projections integrate the P1 traces exactly for every order."""
        inner_dofs, inner_angles, inner_end = self._circle(inner_dofs, inner_points, 'rotor (inner)')
        outer_dofs, outer_angles, outer_end = self._circle(outer_dofs, outer_points, 'stator (outer)')
        smaller = min(inner_dofs.size, outer_dofs.size) - (self.sector is not None)   # segments of the coarser one
        harmonics = self.requested_harmonics or smaller // 2
        coarser = 'arc' if self.sector else 'circle'
        if harmonics < 1:
            raise ValueError(f"moving band '{self.name}': the coarser {coarser} has {smaller} segment(s), too few "
                             'for a harmonic: refine the band circles')
        if harmonics > smaller // 2:
            check.warn(f"moving band '{self.name}': harmonics {harmonics} exceeds {smaller // 2}, half the segments of "
                       f'the coarser {coarser}', "the orders above it carry the mesh's piecewise-linear trace (its "
                       'kinks turn with the rotor), not the field: more work and torque ripple of the mesh, no added '
                       'accuracy')
        self.harmonics = harmonics
        n = self.orders(harmonics)
        Zr, mr, self.inner_dofs = self._projection(inner_dofs, inner_angles, inner_end, n)
        Zs, ms, self.outer_dofs = self._projection(outer_dofs, outer_angles, outer_end, n)
        self.sector_ends = () if self.sector is None else (
            (int(inner_dofs[inner_end[0]]), int(inner_dofs[inner_end[1]])),
            (int(outer_dofs[outer_end[0]]), int(outer_dofs[outer_end[1]])))
        self._inner_projection = Zr
        nu0 = 1.0 / MU0
        window = 1.0 / self.copies   # the drawn sector's share of the band energy
        self._ratio = self.r_outer / self.r_inner
        q = self._ratio ** -n
        self._q = q
        self._n = n
        self._diagonal = window * math.pi * nu0 * n * (1.0 + q * q) / (1.0 - q * q)
        self._coupling = -window * 2.0 * math.pi * nu0 * n * q / (1.0 - q * q)
        self._mean_weight = window * 2.0 * math.pi * nu0 / math.log(self._ratio) if self.has_mean else 0.0
        inner_block = np.real(Zr.T @ (self._diagonal[:, None] * np.conj(Zr)))
        outer_block = np.real(Zs.T @ (self._diagonal[:, None] * np.conj(Zs)))
        self._energy_weight = window * 0.5 * math.pi * nu0 * n / (1.0 - q * q)
        # real amplitude rows of each circle (2 N (+ 1), nodes): Re z_n, Im z_n (, mean)
        self.inner_rows = np.concatenate((Zr.real, Zr.imag))
        self.outer_rows = np.concatenate((Zs.real, Zs.imag))
        self._cross_mean = 0.0
        if self.has_mean:
            inner_block += self._mean_weight * np.outer(mr, mr)
            outer_block += self._mean_weight * np.outer(ms, ms)
            self.inner_rows = np.concatenate((self.inner_rows, mr[None, :]))
            self.outer_rows = np.concatenate((self.outer_rows, ms[None, :]))
            self._cross_mean = self._mean_weight * np.outer(mr, ms)
        self.amplitude_count = 2 * self.inner_rows.shape[0]
        # Re(X^T conj(Zs)) of the rotor-stator block as one real product over the stacked parts
        self._outer_parts = self.outer_rows[:2 * harmonics]
        self._bind_pattern(int(n_dofs), inner_block, outer_block)
        self._bind_field_points(np.asarray(field_points, dtype=np.float64))
        self._cached_cross = self._cached_matrix = None

    def _circle(self, dofs, points, label) -> tuple:
        """(dofs, angles [rad], end) of one circle: full turn the polar angles and end None; a sector the angles in
        [start, start + width] and end = (index of the node on the start cut, index of the node on the end cut);
        ValueError when a node lies outside the sector or a cut holds no node / several nodes."""
        dofs = np.asarray(dofs, dtype=np.int64)
        angles = self.polar(np.asarray(points, dtype=np.float64))[1]
        if self.sector is None:
            return dofs, angles, None
        start, width = self.sector
        middle = start + 0.5 * width
        relative = np.mod(angles - middle + math.pi, 2.0 * math.pi) - math.pi + 0.5 * width   # 0 .. width inside
        outside = (relative < -_END_TOLERANCE) | (relative > width + _END_TOLERANCE)
        if outside.any():
            raise ValueError(f"moving band '{self.name}': {int(outside.sum())} {label} circle nodes lie outside the "
                             f'sector {math.degrees(start):.6g} .. {math.degrees(start + width):.6g} deg about the '
                             'band centre (the band centre must be the rotation centre of the sector condition)')
        first = np.flatnonzero(np.abs(relative) <= _END_TOLERANCE)
        last = np.flatnonzero(np.abs(relative - width) <= _END_TOLERANCE)
        if first.size != 1 or last.size != 1:
            raise ValueError(f"moving band '{self.name}': the {label} circle has {first.size} and {last.size} nodes on "
                             'the two radial cuts of the sector (one each: both periodic faces must cut the band '
                             'annulus through the centre)')
        relative[first], relative[last] = 0.0, width
        return dofs, start + relative, (int(first[0]), int(last[0]))

    def _projection(self, dofs, angles, end, orders) -> tuple:
        """(Z, mean, dofs) of one circle (trace_projection); a sector's end-cut node folded into its start-cut node
        with the tie sign (its column added x sign, the node dropped)."""
        if self.sector is None:
            projection, mean = trace_projection(angles, orders)
            return projection, mean, dofs
        projection, mean = trace_projection(angles, orders, (self.sector[0], self.sector[1], self.copies))
        first, last = end
        projection[:, first] += self.sign * projection[:, last]
        mean[first] += self.sign * mean[last]
        keep = np.arange(dofs.size) != last
        return projection[:, keep], mean[keep], dofs[keep]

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
        self.n_dofs = n_dofs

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
        matrix = csr_matrix((values, self._indices, self._indptr), shape=(self.n_dofs, self.n_dofs), copy=False)
        matrix.has_canonical_format = True
        return matrix

    def mean_matrix(self):
        """scipy CSR (n_dofs, n_dofs) of the band energy Hessian averaged over the rotor angle: the rotor-rotor and
        stator-stator parts and the mean term's coupling (every turning harmonic averages out; the harmonic-balance
        periodic steady state's fixed band block, periodic_band.py)."""
        return self.block_matrix(np.zeros((self.inner_dofs.size, self.outer_dofs.size)) - self._cross_mean)

    @property
    def coupling(self) -> np.ndarray:
        """(N,) rotor-stator coefficients c_n of the drawn window's band energy: its turning part is sum_n c_n Re(z1_n
        exp(-i n theta) conj z2_n) (rotor amplitudes z1 in the rotor frame); apply_turning is its Hessian."""
        return self._coupling

    def matrix(self, theta):
        """scipy CSR (n_dofs, n_dofs) of the band energy Hessian at rotor angle theta (cached for the last angle)."""
        if self._cached_matrix is None or self._cached_matrix[0] != theta:
            self._cached_matrix = (theta, self.block_matrix(self.cross_block(theta)))
        return self._cached_matrix[1]

    def cross_entries(self, rows, columns) -> np.ndarray:
        """Flat index into cross_block of the operator entries (rows, columns) (dofs, one on each circle)."""
        inner_position = np.full(self.n_dofs, -1, dtype=np.int64)
        outer_position = inner_position.copy()
        inner_position[self.inner_dofs] = np.arange(self.inner_dofs.size)
        outer_position[self.outer_dofs] = np.arange(self.outer_dofs.size)
        rotor_row = inner_position[rows] >= 0
        inner = np.where(rotor_row, inner_position[rows], inner_position[columns])
        outer = np.where(rotor_row, outer_position[columns], outer_position[rows])
        if (inner < 0).any() or (outer < 0).any():
            raise RuntimeError(f"moving band '{self.name}': an operator entry does not join its two circles")
        return inner * self.outer_dofs.size + outer

    def amplitudes(self, values) -> np.ndarray:
        """(amplitude_count,) Fourier amplitudes of nodal A (tied across a sector's cuts), each circle in its own
        frame: rotor Re z1, Im z1 (, mean: has_mean), then the stator's."""
        return np.concatenate((self.inner_rows @ values[self.inner_dofs], self.outer_rows @ values[self.outer_dofs]))

    def apply_turning(self, amplitudes, theta) -> np.ndarray:
        """X(theta) amplitudes ((amplitude_count,) or (amplitude_count, k)): the rotor-stator part of the band energy
        Hessian on the amplitudes, so that cross_block = inner_rows^T X_12 outer_rows."""
        count = self.harmonics
        weights_shape = (count,) + (1,) * (amplitudes.ndim - 1)
        cosine = (self._coupling * np.cos(self._n * theta)).reshape(weights_shape)
        sine = (self._coupling * np.sin(self._n * theta)).reshape(weights_shape)
        half = self.amplitude_count // 2
        rotor_re, rotor_im = amplitudes[:count], amplitudes[count:2 * count]
        stator_re, stator_im = amplitudes[half:half + count], amplitudes[half + count:half + 2 * count]
        out = np.empty(amplitudes.shape)
        out[:count] = cosine * stator_re - sine * stator_im
        out[count:2 * count] = sine * stator_re + cosine * stator_im
        out[half:half + count] = cosine * rotor_re + sine * rotor_im
        out[half + count:half + 2 * count] = cosine * rotor_im - sine * rotor_re
        if self.has_mean:
            out[2 * count] = -self._mean_weight * amplitudes[half + 2 * count]
            out[half + 2 * count] = -self._mean_weight * amplitudes[2 * count]
        return out

    def _coefficients(self, amplitudes, theta) -> tuple:
        """(z1 turned into the stator frame, z2, u1, u2) of the amplitudes (u 0 without the mean term)."""
        count = self.harmonics
        half = self.amplitude_count // 2
        rotor, stator = amplitudes[:half], amplitudes[half:]
        z1 = (rotor[:count] + 1j * rotor[count:2 * count]) * np.exp(-1j * self._n * theta)
        z2 = stator[:count] + 1j * stator[count:2 * count]
        if not self.has_mean:
            return z1, z2, 0.0, 0.0
        return z1, z2, float(rotor[2 * count]), float(stator[2 * count])

    def torque_of_amplitudes(self, amplitudes, theta, thickness) -> float:
        """Torque on the rotor about +z [N m] for the out-of-plane length `thickness`, of the whole machine (a sector
        model: copies x the drawn sector's)."""
        z1, z2, _, _ = self._coefficients(amplitudes, theta)
        return -float(thickness) * self.copies * float(np.sum(self._n * self._coupling * np.imag(z1 * np.conj(z2))))

    def torque_of(self, values, theta, thickness) -> float:
        """torque_of_amplitudes of nodal A."""
        return self.torque_of_amplitudes(self.amplitudes(values), theta, thickness)

    def energy_of(self, values, theta) -> float:
        """Band energy [J/m] of nodal A at rotor angle theta in the drawn window (a sector model: the whole band's /
        copies), = A . matrix(theta) A / 2 (sums of squares: no cancellation in a thin band)."""
        return self.energy_of_amplitudes(self.amplitudes(values), theta)

    def energy_of_amplitudes(self, amplitudes, theta) -> float:
        """energy_of of the Fourier amplitudes (amplitudes())."""
        z1, z2, u1, u2 = self._coefficients(amplitudes, theta)
        waves = np.abs(z1 - self._q * z2) ** 2 + np.abs(z2 - self._q * z1) ** 2
        return float(self._energy_weight @ waves) + 0.5 * self._mean_weight * (u2 - u1) ** 2

    def flux(self, values, theta) -> tuple:
        """(B_x, B_y) [T] of the band solution at the bound field points (stator frame)."""
        return self.flux_of_amplitudes(self.amplitudes(values), theta)

    def flux_of_amplitudes(self, amplitudes, theta) -> tuple:
        """flux of the Fourier amplitudes (amplitudes())."""
        z1, z2, u1, u2 = self._coefficients(amplitudes, theta)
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
        # of the whole machine (the solver adds copies x the drawn sector's)
        self.friction_energy = 0.0
        self.load_energy = 0.0
        self.times.clear()
        self.torques.clear()
        self.angles.clear()
        self.speeds.clear()


class CondensedBand:
    """A linear operator K(theta) = K0 + Q^T X(theta) Q condensed on the band's amplitudes a = Q A (K0: the operator
    without its rotor-stator part, X: MovingBand.apply_turning). Every angle reuses the factor of K0: with G = Q K0^-1
    Q^T and a0 = Q K0^-1 b the coupling forces solve (I + X G) f = X a0, then a = a0 - G f and K0 A = b - Q^T f.
    factor: the RecycledFactor holding K0 (size unknowns); columns, signs: the unknown of each circle dof of the band
    (inner then outer; -1: pinned at A = 0, adds nothing) and its sign (periodic ties: dof = sign x class root), so Q
    acts on the solve's unknowns (Q P). Every unknown holds at most one circle dof (the solver checks)."""

    def __init__(self, band, factor, columns, signs, size):
        self.band = band
        self._factor = factor
        columns = np.asarray(columns, dtype=np.int64)
        count, n_inner = band.amplitude_count, band.inner_dofs.size
        rows = np.zeros((count, columns.size))   # Q on the circle dofs, x their tie signs
        rows[:count // 2, :n_inner] = band.inner_rows
        rows[count // 2:, n_inner:] = band.outer_rows
        rows *= np.asarray(signs, dtype=np.float64)
        free = columns >= 0
        self._positions = columns[free]
        self._rows = rows[:, free]                 # Q on those unknowns
        self._compliance = np.empty((count, count))            # G
        for start in range(0, count, _COMPLIANCE_COLUMNS):
            block = self._rows[start:start + _COMPLIANCE_COLUMNS]
            loads = np.zeros((size, len(block)))
            loads[self._positions] = block.T
            responses = factor.factorization.solve_host_block(loads)
            self._compliance[:, start:start + len(block)] = self._rows @ responses[self._positions]
        self.theta = None
        self._small_factor = None
        self._base_load = self._base_amplitudes = None   # the last right-hand side (by identity) and its a0

    def turn(self, theta) -> None:
        """Factorise the dense system at rotor angle theta."""
        from scipy.linalg import lu_factor   # lazy: scipy only inside functions
        system = self.band.apply_turning(self._compliance, theta)
        system.flat[::system.shape[0] + 1] += 1.0
        self._small_factor = lu_factor(system, overwrite_a=True, check_finite=False)
        self.theta = theta

    def _solved(self, rhs) -> tuple:
        """(a0, f) of a right-hand side at the set angle; a0 is kept for the next angles of the same array (callers
        never write into a right-hand side they solved)."""
        from scipy.linalg import lu_solve
        if self._small_factor is None:
            raise RuntimeError(f"moving band '{self.band.name}': the condensed operator has no rotor angle yet (turn)")
        if self._base_load is not rhs:
            self._base_amplitudes = self._rows @ self._factor.factorization.solve_host(rhs)[self._positions]
            self._base_load = rhs
        forces = lu_solve(self._small_factor, self.band.apply_turning(self._base_amplitudes, self.theta),
                          check_finite=False)
        if not np.isfinite(forces).all():
            raise RuntimeError(f"moving band '{self.band.name}': the condensed system at rotor angle {self.theta:.6g} "
                               'rad gave non-finite coupling forces')
        return self._base_amplitudes, forces

    def torque(self, rhs, thickness) -> float:
        """Torque on the rotor [N m] of the solution at the set angle, without forming it."""
        base, forces = self._solved(rhs)
        return self.band.torque_of_amplitudes(base - self._compliance @ forces, self.theta, thickness)

    def solve(self, rhs) -> np.ndarray:
        """Solution of K(theta) x = rhs at the set angle."""
        _, forces = self._solved(rhs)
        loads = rhs.copy()
        loads[self._positions] -= self._rows.T @ forces
        return self._factor.factorization.solve_host(loads)
