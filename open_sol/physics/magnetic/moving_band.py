"""Air gap between the moving and standing parts of the 2D transient magnetics: the moving band as an analytical
element, the annulus of a rotating machine (MovingBand), the strip of a linear one (LinearMovingBand) or the
cylindrical gap of a tubular one (CylindricalMovingBand, axisymmetric), the last two below.
MovingBand is the Fourier 'macro element' of Abdel-Razek, Coulomb, Feliachi and Sabonnadiere, IEEE Trans. Magn. 18
(1982) 655.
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
torque); with travel stops or a return spring band_travel.BandTravel integrates the motion instead (impacts located
inside the step, _solve_motion: travel_after). Only that rotor-stator part is
recomputed per angle: pattern, blocks and the field basis at the fixed points are bound once. It acts through the
2 N (+ 1 mean) Fourier amplitudes of each circle, so a linear model solves every angle on one factor and a small dense
system (CondensedBand). The periodic steady state (periodic_band.PeriodicBand) uses the angle-mean block (mean_matrix),
the per-order coupling coefficients (coupling) and the amplitude-level energy / flux (energy_of_amplitudes,
flux_of_amplitudes). The backward-Euler speed equation (implicit_speed) and the rigid-rotor state RigidRotor are
shared with the 3D rotors (sliding3d, motion3d dynamic motion), its translational twin RigidMover (the linear band's
conventions) with the 3D movers (linear_sliding3d, motion3d's translating conductors).

Linear machines (LinearMovingBand): a straight strip of height h between mover and stator, both one period L of the
motion direction s (translation-periodic or antiperiodic side faces). Laplace's equation, the Dirichlet energy and a
trace piecewise linear in s are carried unchanged by the conformal map ln(r / r_inner) = k eta, phi = k s, k = 2 pi /
L_full (L_full = L periodic, 2 L antiperiodic; eta = 0 .. h the distance from the mover's edge into the strip), so the
strip IS the annulus with ln rho = k h, turned by theta = k X for a mover displacement X: projections, orders (one
sector of copies = 1 periodic, 2 antiperiodic), blocks, CondensedBand and the energies hold as they are, with q =
exp(-n k h) (never rho itself, which overflows for a high strip). The energy does not see the orientation (the map of a
mover above the strip mirrors eta: anticonformal, the same energy), hence neither do D12 nor the force on the mover
    F_s = -dE/dX = k (-dE/dtheta),
which is the Maxwell stress for either side: mover below, direction x, outward normal +y: F_x = int B_x B_y / mu0 dx =
-nu0 int (dA/deta) (dA/ds) ds with dA/dy = +dA/deta; mover above, outward normal -y, dA/dy = -dA/deta: the same. Only
the flux density needs the local axes: with sigma = +1 (mover below / left) or -1 (above / right) and B = (dA/dy,
-dA/dx): direction x: B = (sigma dA/deta, -dA/ds), direction y: B = (dA/ds, -sigma dA/deta). The mechanics run in the
phase theta with J = m / k^2, b / k^2, T = F / k (the same equation, energies, work and power); positions, speeds and
forces are converted where they are reported. 'Whole machine' = the drawn period x the `cells` of its periodic
condition (1: the drawn length), as every other total.

Tubular linear machines (CylindricalMovingBand, axisymmetric geometry): the gap r1 < r < r2 over one period L of z, the
mover inside ('below') or outside ('above') sliding along z. The motion, the phase theta = k Z, the orders and the
traces (P1 A_phi on an edge r = const is linear in z) are the strip's; the unknown is A_phi and every energy is per
radian (weights r dr dz, the solver's depth 2 pi makes whole rings; thickness unused). With kappa = n k, x = kappa r:
    A_n = a I1(x) + b K1(x),  h_n = (1 / r) d(r A_n)/dr = kappa (a I0(x) - b K0(x)),  B = (-dA/dz, (1 / r) d(r A)/dr),
    E_n = (nu0 / 2) int |B|^2 r dr dz = (nu0 L / 4) [r A_n h_n]_r1^r2   (complex: Re A_n conj h_n),
only the boundary term being left because dh_n/dr = kappa^2 A_n. In the inner / outer edge values A1, A2, with p_I =
I1(x1) / I1(x2) < 1, p_K = K1(x2) / K1(x1) < 1, g = 1 - p_I p_K, u = x I0 / I1, v = x K0 / K1 and I0 K1 + I1 K0 = 1 / x
(which leaves D12 without Bessel sums and makes the block symmetric):
    D11 = (nu0 L / 2) (v1 + p_I p_K u1) / g,  D22 = (nu0 L / 2) (u2 + p_I p_K v2) / g,
    D12 = -(nu0 L / 2) / (I1(x2) K1(x1) g).
Large r: u, v -> x and p_I, p_K -> q, the strip's coefficients x r. Every function enters exponentially scaled
(i0e .. k1e) and only in ratios, the exponentials gathered in exp(-kappa (r2 - r1)) <= 1: no order overflows, D12
underflows to 0. D11 and D22 are sums of positive terms; the one difference is g >= ~2 kappa h (thin gap), the strip's
1 - q^2, which costs round-off / (2 kappa h). The energy is not summed from D (a thin gap would square that loss) but,
as the strip's, from the amplitudes of the two waves, c_I = (A2 - p_K A1) / g (the I1 wave at r2) and c_K = (A1 - p_I
A2) / g (the K1 wave at r1):
    E_n = (nu0 L / 4) (|c_I|^2 (u2 - p_I^2 u1) + |c_K|^2 (v1 - p_K^2 v2) + 2 Re(c_I conj c_K) (p_I v1 - p_K v2)).
Mean term (periodic only): A = c r + d / r, B_z = 2 c = 2 (r2 A2 - r1 A1) / (r2^2 - r1^2); d / r is field-free, a
constant A is not. E_0 = nu0 L (r2 A2 - r1 A1)^2 / (r2^2 - r1^2) is a square in the flux per radian r A, so the full
2 x 2 block (three different entries) is the strip's (u2 - u1)^2 one once each edge's mean amplitude is u = A r /
sqrt(r1 r2) (_mean_rows): blocks, coupling, CondensedBand and energies take it unchanged. It does not depend on Z: no
force.

The across-gap solution sits in _bind_coefficients (D11, D12, D22, the mean term), _bind_field_points (field basis),
energy_of_amplitudes and flux_of_amplitudes, with _mean_rows and the maps polar / _sector_positions / to_lab: what a gap
with another solution overrides. Numpy only (scipy inside block_matrix, CondensedBand.turn and the Bessel functions of
CylindricalMovingBand)."""
import math

import numpy as np

from ...core.constants import MU0
from ...core.model_check import STRICT

_SERIES_LIMIT = 1e-2    # k L below which the ramp integral uses its series (cancellation of the closed form)
MOTIONS = ('prescribed', 'dynamic')
DIRECTIONS = ('x', 'y')              # motion of a LinearMovingBand
MOVER_SIDES = ('below', 'above')     # the mover's side of the strip: at the lower / higher coordinate across it
_SPEED_ITERATIONS = 50  # secant iterations of the scalar speed equation (one for a load torque affine in omega)
_SPEED_TOLERANCE = 1e-12   # |residual| of the speed equation relative to its largest term
_COMPLIANCE_COLUMNS = 64   # right-hand sides per block solve of CondensedBand (bounds its dense block's memory)
_TRAVEL_TOLERANCE = 1e-10  # rad: position tolerance of a RigidRotor's stops (smaller rebounds end in rest)
_MOVER_TRAVEL_TOLERANCE = 1e-12   # m: the same of a RigidMover's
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
    raise RuntimeError(f'{label}: the speed equation at t = {time:.6g} s did not converge (a load not smooth in '
                       'the speed?): use a smaller time_step')


class RigidRotor:
    """Equation of motion of a rigid rotor of the 3D transient magnetics (sliding3d dynamic motion, motion3d dynamic
    moving conductors), the planar band's conventions: J d omega/dt = T_em - T_load(t, omega, theta) - b omega,
    d theta/dt = omega, backward Euler (implicit_speed); inertia J [kg m^2] > 0, damping b [N m s] >= 0, load(t,
    omega, theta) -> T_load [N m] (> 0 opposes positive rotation), all of the whole machine; travel (set_travel): end
    stops and a return spring, None without. State: theta [rad], omega [rad/s] of the last accepted step; the
    cumulative friction b omega^2 dt and load T_load omega dt [J] (right-point, as the step; travel: the TravelStep's
    own sums, with its impact losses [J], impact count and the stop's reaction at the step end [N m]) and the initial
    kinetic energy (the mechanical side of the energy balance)."""

    inertia_text = 'inertia > 0 kg m^2'   # (messages; RigidMover has its own)
    load_text = 'the load torque is {value} at t = {time:.6g} s, omega = {omega:.6g} rad/s'
    contact_name = 'contact_torque'       # travel_scalars' name of the stop's reaction

    def __init__(self, label, inertia, damping=0.0, load=None, theta0=0.0, omega0=0.0):
        if inertia is None or not (math.isfinite(float(inertia)) and float(inertia) > 0.0):
            raise ValueError(f'{label}: dynamic motion needs a finite {self.inertia_text}, got {inertia}')
        if not (math.isfinite(float(damping)) and float(damping) >= 0.0):
            raise ValueError(f'{label}: damping must be finite and >= 0, got {damping}')
        self.label = label
        self.inertia, self.damping = float(inertia), float(damping)
        self._load = load if load is not None else (lambda time, omega, theta: 0.0)
        self.theta0, self.omega0 = float(theta0), float(omega0)
        self.travel = None   # band_travel.BandTravel (set_travel)
        self.clear()

    def set_travel(self, initial_angle, **settings) -> None:
        """End stops and return spring (band_travel.mover_travel's settings: angles [deg] and spring about the drawn
        position, whole machine) of the rotor starting at initial_angle [deg]; back to rest."""
        from .band_travel import mover_travel   # lazy: band_travel imports implicit_speed from here
        self.travel = mover_travel(self.label, self.inertia, self.damping, self.load_torque, _TRAVEL_TOLERANCE,
                                   float(initial_angle), 'deg', math.radians(1.0), 1.0, **settings)
        self.theta0 = self.travel.clip(self.theta0)   # a start on a stop: bitwise there
        self.clear()

    def clear(self) -> None:
        """Back to rest at t = 0: the initial angle and speed, zero friction / load work and impact losses."""
        self.theta, self.omega = self.theta0, self.omega0
        self.friction_energy = self.load_energy = self.impact_loss = 0.0
        self.impacts, self.contact_torque = 0, 0.0

    def load_torque(self, time, omega, theta) -> float:
        """T_load [N m]; a non-finite value raises."""
        value = float(self._load(float(time), float(omega), float(theta)))
        if not math.isfinite(value):
            raise ValueError(f'{self.label}: ' + self.load_text.format(value=value, time=time, omega=omega,
                                                                       theta=theta))
        return value

    def speed_after(self, time, dt, torque) -> float:
        """Backward-Euler omega [rad/s] at the step end for the whole-machine electromagnetic torque [N m]."""
        return implicit_speed(self.inertia, self.damping, self.load_torque, self.omega, self.theta, time, dt, torque,
                              self.label)

    def motion_after(self, time, dt, torque) -> tuple:
        """(theta [rad], omega [rad/s], TravelStep or None) at the step end for the whole-machine electromagnetic
        torque [N m], the arguments of commit: backward Euler, with stops or a spring BandTravel.advance."""
        if self.travel is None:
            omega = self.speed_after(time, dt, torque)
            return self.theta + dt * omega, omega, None
        step = self.travel.advance(time, dt, self.theta, self.omega, torque)
        return step.theta, step.speed, step

    def commit(self, time, dt, theta, omega, travel=None) -> None:
        """Accept a step ending at `time`: the state and the right-point friction / load work (travel: the accepted
        TravelStep, its own sums)."""
        if travel is not None:
            travel.book(self)
        else:
            self.friction_energy += self.damping * omega * omega * dt
            self.load_energy += self.load_torque(time, omega, theta) * omega * dt
        self.theta, self.omega = float(theta), float(omega)

    @property
    def kinetic_energy(self) -> float:
        """(1/2) J omega^2 [J]."""
        return 0.5 * self.inertia * self.omega ** 2

    def rest(self, work) -> float:
        """Mechanical rest [J] of the cumulative field work on the rotor `work` [J, whole machine]: work - (kinetic -
        initial kinetic) - friction - load, with stops or a spring also - (spring - initial spring) - impact losses
        (the integration error of the motion: backward Euler's damping of the swing, plus each rotor's own mismatch
        between the torque its motion used and the work the field balance books)."""
        rest = (float(work) - (self.kinetic_energy - 0.5 * self.inertia * self.omega0 ** 2) - self.friction_energy
                - self.load_energy)
        if self.travel is not None:
            rest -= (self.travel.spring_energy(self.theta) - self.travel.spring_energy(self.theta0)
                     + self.impact_loss)
        return rest

    def travel_scalars(self) -> dict:
        """{quantity: value} of the stops and the spring at the last accepted step ({} without them), whole machine."""
        if self.travel is None:
            return {}
        return {'spring_energy': self.travel.spring_energy(self.theta), 'impact_loss': self.impact_loss,
                'impacts': float(self.impacts), self.contact_name: self.contact_torque}

    def state(self) -> tuple:
        return (self.theta, self.omega, self.friction_energy, self.load_energy, self.impact_loss, self.impacts,
                self.contact_torque)

    def restore(self, state) -> None:
        (self.theta, self.omega, self.friction_energy, self.load_energy, self.impact_loss, self.impacts,
         self.contact_torque) = state


class RigidMover(RigidRotor):
    """RigidRotor along a line (motion3d's translating conductors, linear_sliding3d's movers), the linear band's
    conventions: m dv/dt = F_em - F_load(t, v, x) - b v, dx/dt = v. inertia is the mass m [kg], damping b [N s/m],
    load(t, v, x) -> F_load [N] (> 0 opposes motion along +direction), torque the force F_em [N]; the state theta is the
    position x [m], omega the speed v [m/s], contact_torque the stop's reaction [N]. Stops and a return spring (sliding
    movers only: motion3d's speed loop does not read them): positions [m], spring [N/m], preload [N]."""

    inertia_text = 'mass > 0 kg'
    load_text = 'the load force is {value} at t = {time:.6g} s, v = {omega:.6g} m/s, x = {theta:.6g} m'

    contact_name = 'contact_force'

    def set_travel(self, initial_position, **settings) -> None:
        """RigidRotor.set_travel of a mover starting at initial_position [m]."""
        from .band_travel import mover_travel   # lazy: band_travel imports implicit_speed from here
        self.travel = mover_travel(self.label, self.inertia, self.damping, self.load_torque, _MOVER_TRAVEL_TOLERANCE,
                                   float(initial_position), 'm', 1.0, 1.0, **settings)
        self.theta0 = self.travel.clip(self.theta0)   # a start on a stop: bitwise there
        self.clear()


class MovingBand:
    """The band of one rotating machine: geometry and motion (centre [m], radii [m], speed [rpm] (dynamic: the initial
    speed), initial angle [deg], harmonics: orders kept (per sector in a sector model), 0 = half the segments of the
    coarser circle (arc)), bound to the circle dofs by bind() (after set_sector in a sector model); the operator
    block per angle (cached for the last angle), torque and band fields from nodal A. Dynamic motion: rotor inertia
    [kg m^2] > 0, viscous damping [N m s/rad] >= 0, load(t, omega, theta) -> load torque [N m] (opposing positive
    rotation when > 0), the angle loop's tolerance [rad] and iteration limit, all of the whole machine; travel: None or
    the keyword arguments of _set_travel (stops and return spring, dynamic motion only). State: theta
    [rad] and speed [rad/s] of the last accepted step, the mechanical bookkeeping [J] (whole machine). The series
    (times, torques, angles, speeds; with travel contacts) and scalars() are in the reported units (N m, deg, rpm)."""

    linear = False                       # LinearMovingBand: a mover sliding along a strip
    series_names = ('torque', 'angle')   # names of the reported torque and angle (scalars, results, harmonic signals)
    contact_name = 'contact_torque'      # the reported reaction of a travel stop (scalars, result series)
    motion_name = 'rotor angle'
    edges_name = 'circle'                # what the band's two edges are (messages)
    cut_help = 'both periodic faces must cut the band annulus through the centre'
    tie_help = 'the band centre must be the rotation centre'

    def __init__(self, name, centre, r_inner, r_outer, speed_rpm=0.0, initial_angle=0.0, harmonics=0,
                 motion='prescribed', inertia=None, damping=0.0, load=None, angle_tolerance=1e-10,
                 max_iterations=20, travel=None):
        centre = tuple(float(value) for value in centre)
        r_inner, r_outer = float(r_inner), float(r_outer)
        if not (len(centre) == 2 and all(math.isfinite(value) for value in centre)):
            raise ValueError(f"moving band '{name}': the centre must be two finite coordinates, got {centre}")
        if not (0.0 < r_inner < r_outer and math.isfinite(r_outer)):
            raise ValueError(f"moving band '{name}': needs 0 < inner_radius < outer_radius, got {r_inner}, {r_outer}")
        if not math.isfinite(float(speed_rpm)) or int(harmonics) < 0:
            raise ValueError(f"moving band '{name}': needs a finite speed and harmonics >= 0")
        self.centre = centre
        self.r_inner, self.r_outer = r_inner, r_outer
        self._ratio = r_outer / r_inner
        self._set_motion(name, 2.0 * math.pi * float(speed_rpm) / 60.0, math.radians(float(initial_angle)), harmonics,
                         motion, inertia, damping, load, angle_tolerance, max_iterations)
        if travel is not None:
            self._set_travel(f"moving band '{name}'", math.radians(1.0), float(initial_angle), 'deg', 1.0, **travel)

    def _set_motion(self, name, omega, theta0, harmonics, motion, inertia, damping, load, angle_tolerance,
                    max_iterations) -> None:
        """The state every band shares: (initial) speed omega [rad/s], angle theta0 [rad], requested harmonics and the
        equation of motion (the class docstring), no sector, empty series."""
        self.name = name
        self.omega = omega
        self.theta0 = theta0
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
        self.travel = None           # band_travel.BandTravel: stops and return spring (_set_travel)
        self._cached_cross = self._cached_matrix = None   # (theta, block) of the last angle
        # sector model (set_sector): copies p_s of the drawn sector, tie sign s, the sector's start angle and width
        # [rad] about the centre (None: the full turn); sector_ends ((start dof, end dof) of the rotor and the stator
        # arc, bind) for the solver's tie check
        self.copies, self.sign, self.sector = 1, 1.0, None
        self.sector_ends = ()
        self.times, self.torques, self.angles, self.speeds, self.contacts = [], [], [], [], []
        self.clear()

    def _set_travel(self, label, scale, start, unit, force_scale, **settings) -> None:
        """settings (band_travel.mover_travel): stops at the angles lower_stop / upper_stop [deg] (a linear band:
        positions [m]; None: no stop) with the coefficient of restitution (0: no bounce .. 1), and a return spring of
        torque -(spring_preload [N m] + spring_stiffness [N m/rad] theta) ([N], [N/m]; theta from the meshed position,
        > 0 pushes towards negative angles), of the whole machine. scale: rad per position unit; force_scale: torque in
        the band's coordinates per reported one; start: the initial position [unit]."""
        from .band_travel import mover_travel   # lazy: band_travel imports implicit_speed from here
        if not self.dynamic:
            raise ValueError(f"{label}: stops and a return spring act on motion 'dynamic' only")
        self.travel = mover_travel(label, self.inertia, self.damping, self.load_torque, self.angle_tolerance, start,
                                   unit, scale, force_scale, **settings)
        self.theta0 = self.travel.clip(self.theta0)   # a start on a stop: bitwise there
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
    def whole_copies(self) -> int:
        """Drawn windows in the whole machine: the factor of torque_of and of the mechanical work."""
        return self.copies

    @property
    def edges_text(self) -> str:
        """The band's two edges and how to draw them (messages)."""
        return (f'its circles r = {self.r_inner:g} and {self.r_outer:g} m: draw circle objects of exactly these radii '
                'about the centre so both are mesh lines')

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

    def travel_after(self, time, dt, torque):
        """band_travel.TravelStep of the step to `time` from the accepted state under the electromagnetic torque [N m]
        (a band with stops or a return spring; no state changes)."""
        return self.travel.advance(time, dt, self.theta, self.speed, torque)

    def commit(self, time, dt, theta, speed, torque, travel=None) -> None:
        """Accept a step ending at `time`: state, mechanical bookkeeping (dynamic: friction b omega^2 dt and load
        T_load omega dt, right-point as the backward-Euler step; travel: the accepted TravelStep, its own end state and
        sums) and the series."""
        if travel is not None:
            theta, speed = travel.theta, travel.speed   # theta: the field's within the tolerance, on a stop exact
            travel.book(self)
        elif self.dynamic:
            self.friction_energy += self.damping * speed * speed * dt
            self.load_energy += self.load_torque(time, speed, theta) * speed * dt
        self.theta, self.speed = float(theta), float(speed)
        self.record(time, theta, torque)

    @property
    def kinetic_energy(self) -> float:
        """(1/2) J omega^2 [J] (0 for prescribed motion: no inertia)."""
        return 0.0 if not self.dynamic else 0.5 * self.inertia * self.speed ** 2

    @property
    def motion_dissipation(self) -> float:
        """Rest [J] of the mechanical balance of a band with stops or a spring: mechanical_work - (kinetic - initial
        kinetic) - (spring - initial spring) - friction - load - impact_loss. The field books its work at the flux of
        the step start, the motion uses the torque of the step end: their difference, first order in the time step,
        and the integration error of the motion (band_travel)."""
        spring = self.travel.spring_energy
        return (self.mechanical_work - self.kinetic_energy + 0.5 * self.inertia * self.omega ** 2
                - spring(self.theta) + spring(self.theta0) - self.friction_energy - self.load_energy
                - self.impact_loss)

    def state(self) -> dict:
        return {'torque': self.torque, 'theta': self.theta, 'speed': self.speed,
                'mechanical_work': self.mechanical_work, 'friction_energy': self.friction_energy,
                'load_energy': self.load_energy, 'impact_loss': self.impact_loss, 'impacts': self.impacts,
                'contact_torque': self.contact_torque}

    def restore(self, state) -> None:
        for key, value in state.items():
            setattr(self, key, value)

    def residual_text(self, residual) -> str:
        """The residual [rad] of the angle loop against its tolerance (the message of a step that did not converge)."""
        return f'{residual:.3g} rad above angle_tolerance {self.angle_tolerance:.3g}'

    @property
    def reported_torque(self) -> float:
        """Torque on the rotor [N m] of the last accepted step, whole machine."""
        return self.torque

    @property
    def reported_contact(self) -> float:
        """Torque [N m] of a travel stop on the rotor at the end of the last accepted step (0 off the stops)."""
        return self.contact_torque

    def scalars(self) -> dict:
        """{quantity: value} of the last accepted step, whole machine: torque [N m], angle [deg], speed [rpm],
        mechanical_work [J], mechanical_power [W] (torque x speed), dynamic also kinetic_energy, friction_energy,
        load_energy [J], with travel spring_energy, impact_loss, motion_dissipation [J], impacts and contact_name."""
        torque_name, angle_name = self.series_names
        values = {torque_name: self.reported_torque, angle_name: self.angles[-1], 'speed': self.speeds[-1],
                  'mechanical_work': self.mechanical_work, 'mechanical_power': self.torque * self.speed}
        if self.dynamic:
            values.update(kinetic_energy=self.kinetic_energy, friction_energy=self.friction_energy,
                          load_energy=self.load_energy)
        if self.travel is not None:
            values.update({'spring_energy': self.travel.spring_energy(self.theta), 'impact_loss': self.impact_loss,
                           'motion_dissipation': self.motion_dissipation, 'impacts': float(self.impacts),
                           self.contact_name: self.reported_contact})
        return values

    def to_lab(self, force, moment) -> tuple:
        """(force, moment about the origin) (3,) of a rotor-frame total in the lab frame at the last accepted angle:
        turned about the band centre."""
        centre = np.array([self.centre[0], self.centre[1], 0.0])
        cos, sin = math.cos(self.theta), math.sin(self.theta)
        rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        lab_force = rotation @ np.asarray(force, dtype=np.float64)
        return lab_force, np.cross(centre, lab_force) + rotation @ (np.asarray(moment, dtype=np.float64)
                                                                    - np.cross(centre, force))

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
        coarser = 'arc' if self.sector and not self.linear else self.edges_name
        if harmonics < 1:
            raise ValueError(f"moving band '{self.name}': the coarser {coarser} has {smaller} segment(s), too few "
                             'for a harmonic: refine the band edges')
        if harmonics > smaller // 2:
            check.warn(f"moving band '{self.name}': harmonics {harmonics} exceeds {smaller // 2}, half the segments of "
                       f'the coarser {coarser}', "the orders above it carry the mesh's piecewise-linear trace (its "
                       'kinks turn with the rotor), not the field: more work and torque ripple of the mesh, no added '
                       'accuracy')
        self.harmonics = harmonics
        n = self.orders(harmonics)
        Zr, mr, self.inner_dofs = self._projection(inner_dofs, inner_angles, inner_end, n)
        Zs, ms, self.outer_dofs = self._projection(outer_dofs, outer_angles, outer_end, n)
        mr, ms = self._mean_rows(mr, ms)
        self.sector_ends = () if self.sector is None else (
            (int(inner_dofs[inner_end[0]]), int(inner_dofs[inner_end[1]])),
            (int(outer_dofs[outer_end[0]]), int(outer_dofs[outer_end[1]])))
        self._inner_projection = Zr
        self._n = n
        diagonal_inner, diagonal_outer = self._bind_coefficients(n)
        inner_block = np.real(Zr.T @ (diagonal_inner[:, None] * np.conj(Zr)))
        outer_block = np.real(Zs.T @ (diagonal_outer[:, None] * np.conj(Zs)))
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

    def _mean_rows(self, inner, outer) -> tuple:
        """The rows giving the mean amplitudes u1, u2 of the two edges, of the mean energy _mean_weight (u2 - u1)^2 / 2,
        from those of the mean traces."""
        return inner, outer

    def _transfer(self, n) -> tuple:
        """(q_n = rho^-n, ln rho) of the band for the orders n."""
        return self._ratio ** -n, math.log(self._ratio)

    def _bind_coefficients(self, n) -> tuple:
        """The across-gap solution of the orders n in the drawn window's band energy (module header): -> (D11, D22)
        (N,) of the rotor and the stator edge, and sets D12 (_coupling), the mean term's weight and the weight and
        factor q of energy_of_amplitudes."""
        nu0 = 1.0 / MU0
        window = 1.0 / self.copies   # the drawn sector's share of the band energy
        q, log_ratio = self._transfer(n)
        self._q = q
        self._coupling = -window * 2.0 * math.pi * nu0 * n * q / (1.0 - q * q)
        self._mean_weight = window * 2.0 * math.pi * nu0 / log_ratio if self.has_mean else 0.0
        self._energy_weight = window * 0.5 * math.pi * nu0 * n / (1.0 - q * q)
        diagonal = window * math.pi * nu0 * n * (1.0 + q * q) / (1.0 - q * q)
        return diagonal, diagonal

    def _sector_positions(self, angles) -> np.ndarray:
        """Angles [rad] about the centre -> the angle from the sector's start cut (0 .. width inside the sector)."""
        start, width = self.sector
        middle = start + 0.5 * width
        return np.mod(angles - middle + math.pi, 2.0 * math.pi) - math.pi + 0.5 * width

    def _circle(self, dofs, points, label) -> tuple:
        """(dofs, angles [rad], end) of one circle: full turn the polar angles and end None; a sector the angles in
        [start, start + width] and end = (index of the node on the start cut, index of the node on the end cut);
        ValueError when a node lies outside the sector or a cut holds no node / several nodes."""
        dofs = np.asarray(dofs, dtype=np.int64)
        angles = self.polar(np.asarray(points, dtype=np.float64))[1]
        if self.sector is None:
            return dofs, angles, None
        start, width = self.sector
        relative = self._sector_positions(angles)   # 0 .. width inside
        outside = (relative < -_END_TOLERANCE) | (relative > width + _END_TOLERANCE)
        if outside.any():
            raise ValueError(f"moving band '{self.name}': {int(outside.sum())} {label} {self.edges_name} nodes "
                             f'lie outside the sector {math.degrees(start):.6g} .. {math.degrees(start + width):.6g} '
                             f'deg of the periodic condition ({self.tie_help})')
        first = np.flatnonzero(np.abs(relative) <= _END_TOLERANCE)
        last = np.flatnonzero(np.abs(relative - width) <= _END_TOLERANCE)
        if first.size != 1 or last.size != 1:
            raise ValueError(f"moving band '{self.name}': the {label} {self.edges_name} has {first.size} and "
                             f'{last.size} nodes on the two periodic cuts (one each: {self.cut_help})')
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
        """Torque on the rotor about +z [N m] for the out-of-plane length `thickness` (axisymmetric: 2 pi), of the
        whole machine (whole_copies x the drawn window's; a sector model: every sector)."""
        z1, z2, _, _ = self._coefficients(amplitudes, theta)
        slope = float(np.sum(self._n * self._coupling * np.imag(z1 * np.conj(z2))))   # dE/dtheta of the drawn window
        return -float(thickness) * self.whole_copies * slope

    def torque_of(self, values, theta, thickness) -> float:
        """torque_of_amplitudes of nodal A."""
        return self.torque_of_amplitudes(self.amplitudes(values), theta, thickness)

    def energy_of(self, values, theta) -> float:
        """Band energy [J/m] (axisymmetric: [J] per radian) of nodal A at rotor angle theta in the drawn window (a
        sector model: the whole band's / copies), = A . matrix(theta) A / 2 (sums of squares: no cancellation in a thin
        band)."""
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
        along = -np.imag(rising + falling)                     # (1 / r) dA/dphi
        across = (u2 - u1) * self._mean_basis + np.real(rising - falling)   # dA/dr
        return self._field_vector(along, across)

    def _field_vector(self, along, across) -> tuple:
        """(B_x, B_y) at the bound field points of dA/d(motion direction) and dA/d(rotor -> stator)."""
        b_phi = -across
        return (along * self._field_cos - b_phi * self._field_sin,
                along * self._field_sin + b_phi * self._field_cos)

    def record(self, time, theta, torque) -> None:
        self.torque = torque
        self.times.append(float(time))
        self.angles.append(math.degrees(theta))
        self.torques.append(float(torque))
        self.speeds.append(self.speed * 60.0 / (2.0 * math.pi))
        if self.travel is not None:
            self.contacts.append(self.reported_contact)

    def clear(self) -> None:
        """Back to rest at t = 0: the initial angle and speed, zero bookkeeping, empty series."""
        self.torque = 0.0
        self.theta, self.speed = self.theta0, self.omega
        self.mechanical_work = 0.0    # field work on the rotor at frozen flux: sum E_band(A_n, theta_n) - (.., theta_n+1)
        # of the whole machine (the solver adds whole_copies x the drawn window's)
        self.friction_energy = 0.0
        self.load_energy = 0.0
        self.impact_loss, self.impacts, self.contact_torque = 0.0, 0, 0.0   # of the travel stops
        self.times.clear()
        self.torques.clear()
        self.angles.clear()
        self.speeds.clear()
        self.contacts.clear()


class LinearMovingBand(MovingBand):
    """The straight air gap of one linear machine (module header): a strip of `height` [m] from coordinate `lower` [m]
    across the motion `direction` ('x' / 'y'), one period `length` [m] from `start` [m] along it, the mover on
    `mover_side` ('below' / 'above': at the lower / higher coordinate across the strip), A(s + length) = sign A(s) on
    mover and stator, `cells` drawn periods in the whole machine. The mover slides by X = initial_position [m] + speed
    [m/s] t, or (motion 'dynamic') m dv/dt = F_em - load(t, v, x) - damping v from that position and speed: mass [kg]
    > 0, damping [N s/m] >= 0, load [N] (> 0 opposes motion along +direction), position_tolerance [m] and iteration
    limit of the position loop, all of the whole machine; travel: _set_travel's stops [m], spring [N/m], preload [N].
    Everything inherited works in the phase theta = k X: r_inner = 0 and r_outer = height bound the first coordinate of
    polar() (the distance from the mover's edge), theta, speed and torque are k X, k v and F / k. The series and
    scalars() report N, m and m/s."""

    linear = True
    series_names = ('force', 'position')
    contact_name = 'contact_force'
    motion_name = 'mover position'
    edges_name = 'line'
    cut_help = 'both lines of the strip must be mesh lines from one side face to the other'
    tie_help = 'the strip runs along the translation of the condition'

    def __init__(self, name, direction, lower, height, mover_side, start, length, sign=1.0, cells=1, speed=0.0,
                 initial_position=0.0, harmonics=0, motion='prescribed', mass=None, damping=0.0, load=None,
                 position_tolerance=1e-12, max_iterations=20, travel=None):
        label = f"linear moving band '{name}'"
        lower, height, start, length = float(lower), float(height), float(start), float(length)
        if direction not in DIRECTIONS or mover_side not in MOVER_SIDES:
            raise ValueError(f"{label}: direction must be one of {', '.join(DIRECTIONS)} and mover_side one of "
                             f"{', '.join(MOVER_SIDES)}, got {direction!r}, {mover_side!r}")
        if not (math.isfinite(lower) and math.isfinite(start) and 0.0 < height < math.inf
                and 0.0 < length < math.inf):
            raise ValueError(f'{label}: needs a finite strip position, height > 0 and period > 0, got {lower}, '
                             f'{height}, {length}')
        if float(sign) not in (1.0, -1.0) or int(cells) < 1:
            raise ValueError(f'{label}: needs sign +-1 and cells >= 1, got {sign}, {cells}')
        if not (math.isfinite(float(speed)) and math.isfinite(float(initial_position))) or int(harmonics) < 0:
            raise ValueError(f'{label}: needs a finite speed, a finite initial position and harmonics >= 0')
        if motion == 'dynamic':
            if mass is None or not 0.0 < float(mass) < math.inf:
                raise ValueError(f'{label}: dynamic motion needs a finite mass > 0 kg, got {mass}')
            if not 0.0 <= float(damping) < math.inf:
                raise ValueError(f'{label}: damping must be finite and >= 0, got {damping}')
            if not (float(position_tolerance) > 0.0 and int(max_iterations) >= 1):
                raise ValueError(f'{label}: needs position_tolerance > 0 and max_iterations >= 1')
        copies = 1 if float(sign) > 0.0 else 2   # drawn windows in one Fourier period
        k = 2.0 * math.pi / (copies * length)
        self.wavenumber = k                      # rad/m: theta = k X
        self.direction, self.mover_side = direction, mover_side
        self.lower, self.height, self.start = lower, height, start
        self.cells = int(cells)
        self._axis = DIRECTIONS.index(direction)
        self._across = 1.0 if mover_side == 'below' else -1.0   # sigma: d(eta) / d(coordinate across the strip)
        self._mover_edge = lower if mover_side == 'below' else lower + height
        self.r_inner, self.r_outer = 0.0, height
        self._load_force = load if load is not None else (lambda time, v, x: 0.0)
        self._set_motion(name, k * float(speed), k * float(initial_position), harmonics, motion,
                         None if mass is None else float(mass) / k ** 2, float(damping) / k ** 2, None,
                         k * float(position_tolerance), max_iterations)
        self.copies, self.sign, self.sector = copies, float(sign), (0.0, 2.0 * math.pi / copies)
        if travel is not None:
            self._set_travel(label, k, float(initial_position), 'm', 1.0 / k, **travel)

    @property
    def whole_copies(self) -> int:
        return self.cells

    @property
    def edges_text(self) -> str:
        across = DIRECTIONS[1 - self._axis]
        return (f'its lines {across} = {self.lower:g} and {self.lower + self.height:g} m: draw a rectangle of exactly '
                'the strip from one side face to the other (or parts with edges on both lines all along) so both are '
                'mesh lines')

    @property
    def position(self) -> float:
        """Displacement [m] of the mover from its meshed position at the last accepted step."""
        return self.theta / self.wavenumber

    @property
    def reported_torque(self) -> float:
        """Force on the mover along +direction [N] of the last accepted step, whole machine."""
        return self.wavenumber * self.torque

    @property
    def reported_contact(self) -> float:
        """Force [N] of a travel stop on the mover along +direction at the end of the last accepted step."""
        return self.wavenumber * self.contact_torque

    def load_torque(self, time, omega, theta) -> float:
        """load(t, v, x) / k [N m] at the phase speed omega and phase theta; a non-finite load raises."""
        speed, position = float(omega) / self.wavenumber, float(theta) / self.wavenumber
        force = float(self._load_force(float(time), speed, position))
        if not math.isfinite(force):
            raise ValueError(f"linear moving band '{self.name}': the load force is {force} at t = {time:.6g} s, v = "
                             f'{speed:.6g} m/s, x = {position:.6g} m')
        return force / self.wavenumber

    def residual_text(self, residual) -> str:
        return (f'{residual / self.wavenumber:.3g} m above position_tolerance '
                f'{self.angle_tolerance / self.wavenumber:.3g}')

    def to_lab(self, force, moment) -> tuple:
        """(force, moment about the origin) of a mover-frame total in the lab frame: the mover is only displaced, so
        the force stays and its moment gains displacement x force."""
        displacement = np.zeros(3)
        displacement[self._axis] = self.position
        force = np.asarray(force, dtype=np.float64)
        return force, np.asarray(moment, dtype=np.float64) + np.cross(displacement, force)

    def polar(self, points) -> tuple:
        """(eta [m], phase [rad]) of points (n, 2): the distance from the mover's edge towards the stator (0 .. height
        in the strip, negative in the mover) and k x the distance from the start face."""
        across = points[:, 1 - self._axis] - self._mover_edge
        return self._across * across, self.wavenumber * (points[:, self._axis] - self.start)

    def _sector_positions(self, angles) -> np.ndarray:
        return angles.copy()   # the phases start at the start face and never wrap

    def _transfer(self, n) -> tuple:
        log_ratio = self.wavenumber * self.height
        return np.exp(-n * log_ratio), log_ratio

    def _bind_field_points(self, points) -> None:
        """Field basis at the fixed points: k n exp(-n k (height - eta)) and k n exp(-n k eta) waves, (k, N) complex
        each."""
        eta, phase = self.polar(points)
        n, q = self._n[None, :], self._q[None, :]
        decay = self.wavenumber * n
        wave = decay * np.exp(1j * n * phase[:, None]) / (1.0 - q * q)
        self._rising_basis = np.exp(-decay * (self.height - eta)[:, None]) * wave
        self._falling_basis = np.exp(-decay * eta[:, None]) * wave
        self._mean_basis = np.full(eta.size, 1.0 / self.height)

    def _field_vector(self, along, across) -> tuple:
        normal = self._across * across   # dA/d(coordinate across the strip)
        return (normal, -along) if self._axis == 0 else (along, -normal)

    def record(self, time, theta, torque) -> None:
        """The reported series: torques holds forces [N], angles positions [m], speeds [m/s]."""
        self.torque = torque
        self.times.append(float(time))
        self.angles.append(float(theta) / self.wavenumber)
        self.torques.append(self.wavenumber * float(torque))
        self.speeds.append(self.speed / self.wavenumber)
        if self.travel is not None:
            self.contacts.append(self.reported_contact)


class CylindricalMovingBand(LinearMovingBand):
    """The cylindrical air gap of one tubular linear machine in axisymmetric geometry (module header): lower < r <
    lower + height [m] about the axis r = x = 0, lower > 0, the mover inside ('below': a rod or plunger, solid
    down to the axis or not) or outside ('above') sliding along z = y, the only direction. Unknown A_phi, energies per
    radian, forces of whole rings; the other arguments, the motion and the reported series are LinearMovingBand's."""

    def __init__(self, name, direction, lower, *strip, **motion):
        if direction != 'y' or not float(lower) > 0.0:
            raise ValueError(f"linear moving band '{name}': an axisymmetric gap needs direction y (the axis) and an "
                             f'inner radius > 0, got {direction!r}, {lower}')
        super().__init__(name, direction, lower, *strip, **motion)

    def to_lab(self, force, moment) -> tuple:
        """Unchanged: a ring's total force lies along the displacement and has no moment (core.body_totals: (0, 0,
        F_z))."""
        return np.asarray(force, dtype=np.float64), np.asarray(moment, dtype=np.float64)

    def _mean_rows(self, inner, outer) -> tuple:
        """Mean amplitudes A r / sqrt(r1 r2): the mean energy is a square in r A."""
        ratio = math.sqrt(1.0 + self.height / self.lower)   # sqrt(r2 / r1)
        return (inner / ratio, outer * ratio) if self.mover_side == 'below' else (inner * ratio, outer / ratio)

    def _bind_coefficients(self, n) -> tuple:
        from scipy.special import i0e, i1e, k0e, k1e   # lazy: scipy only inside functions
        weight = math.pi / (MU0 * self.copies * self.wavenumber)   # nu0 L / 2 of the drawn period L
        kappa = self.wavenumber * n
        x1, x2 = kappa * self.lower, kappa * (self.lower + self.height)
        decay = np.exp(-kappa * self.height)
        ratio_i, ratio_k = decay * i1e(x1) / i1e(x2), decay * k1e(x2) / k1e(x1)   # p_I, p_K
        product = ratio_i * ratio_k
        gap = 1.0 - product
        u1, u2 = x1 * i0e(x1) / i1e(x1), x2 * i0e(x2) / i1e(x2)
        v1, v2 = x1 * k0e(x1) / k1e(x1), x2 * k0e(x2) / k1e(x2)
        self._gap_factor = gap
        self._coupling = -weight * decay / (i1e(x2) * k1e(x1) * gap)
        at_inner, at_outer = weight * (v1 + product * u1) / gap, weight * (u2 + product * v2) / gap
        scale = 0.5 * weight / gap ** 2
        i_wave = ratio_k, scale * (u2 - ratio_i ** 2 * u1)
        k_wave = ratio_i, scale * (v1 - ratio_k ** 2 * v2)
        self._mixed_weight = 2.0 * scale * (ratio_i * v1 - ratio_k * v2)
        self._mean_weight = (4.0 * weight * self.lower * (self.lower + self.height)
                             / (self.height * (2.0 * self.lower + self.height))) if self.has_mean else 0.0
        # (edge ratio, energy weight) of the wave growing towards the stator and of the one growing towards the mover
        if self.mover_side == 'below':
            self._rising_wave, self._falling_wave = i_wave, k_wave
            return at_inner, at_outer
        self._rising_wave, self._falling_wave = k_wave, i_wave
        return at_outer, at_inner

    def _waves(self, z1, z2) -> tuple:
        """g x the edge values of the waves growing towards the stator (z2) and towards the mover (z1)."""
        return z2 - self._rising_wave[0] * z1, z1 - self._falling_wave[0] * z2

    def _bind_field_points(self, points) -> None:
        """Field basis at the fixed points, (2 k, N) complex per wave: the rows of B_r, then those of B_z."""
        from scipy.special import i0e, i1e, k0e, k1e   # lazy: scipy only inside functions
        eta, phase = self.polar(points)
        kappa = self.wavenumber * self._n[None, :]
        radius = points[:, 0, None]
        x = kappa * radius
        wave = kappa * np.exp(1j * self._n[None, :] * phase[:, None]) / self._gap_factor
        outer = self.lower + self.height
        growing = np.exp(-kappa * (outer - radius)) / i1e(kappa * outer) * wave
        decaying = np.exp(-kappa * (radius - self.lower)) / k1e(kappa * self.lower) * wave
        i_basis = np.concatenate((-1j * i1e(x) * growing, i0e(x) * growing))
        k_basis = np.concatenate((-1j * k1e(x) * decaying, -k0e(x) * decaying))
        below = self.mover_side == 'below'
        self._rising_basis, self._falling_basis = (i_basis, k_basis) if below else (k_basis, i_basis)
        # uniform B_z per u2 - u1 (stator - mover)
        self._mean_basis = (self._across * 2.0 * math.sqrt(self.lower * outer)
                            / (self.height * (2.0 * self.lower + self.height)))

    def energy_of_amplitudes(self, amplitudes, theta) -> float:
        z1, z2, u1, u2 = self._coefficients(amplitudes, theta)
        rising, falling = self._waves(z1, z2)
        waves = (self._rising_wave[1] @ np.abs(rising) ** 2 + self._falling_wave[1] @ np.abs(falling) ** 2
                 + self._mixed_weight @ np.real(rising * np.conj(falling)))
        return float(waves) + 0.5 * self._mean_weight * (u2 - u1) ** 2

    def flux_of_amplitudes(self, amplitudes, theta) -> tuple:
        """(B_r, B_z) [T] at the bound field points (stator frame)."""
        z1, z2, u1, u2 = self._coefficients(amplitudes, theta)
        rising, falling = self._waves(z1, z2)
        flux = np.real(self._rising_basis @ rising + self._falling_basis @ falling)
        count = flux.size // 2
        return flux[:count], flux[count:] + self._mean_basis * (u2 - u1)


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
