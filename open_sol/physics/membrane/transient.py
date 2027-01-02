"""Time domain of the membrane (the time_dependent study): generalised-alpha / Newmark steps of M a + C v + K w = f(t)
on the free dofs of the harmonic system's real pencil (one factor of the effective matrix per step size, reused every
step; vectors on the device with a cuDSS factor, else on the host), the graded damping layer that turns the PML ring
into an absorbing boundary, loads sum_k g_k(t) U_k (one column per time function), the start state, probe / energy /
port series recorded without host syncs, and the time-domain port (a guide-mode line-force drive with an envelope and the
demodulated modal powers in and out). Host numpy; cupy only through the Domain's xp (solver_common passes it)."""
# Scheme (as mechanics.plate_shell_dynamics, Chung-Hulbert): unknown u1, a1 = c0 (u1 - u0 - dt v0) - c1 a0 (c0 = 1 /
# (beta dt^2), c1 = 1 / (2 beta) - 1), v1 = v0 + dt ((1 - gamma) a0 + gamma a1); the residual
# M ((1 - am) a1 + am a0) + C ((1 - af) v1 + af v0) + K ((1 - af) u1 + af u0) - ((1 - af) f1 + af f0) is linear in u1:
# with a_0 / v_0 its kinematics at u1 = 0, u1 = -J^-1 R(0), J = (1 - am) c0 M + (1 - af) gamma dt c0 C + (1 - af) K,
# then a1 = a_0 + c0 u1, v1 = v_0 + gamma dt c0 u1 (no extra product). Per step: one product each of M, K (and C), one
# back substitution, one (n, groups) GEMV of the loads and one output product (probes, ports). Undamped newmark
# conserves 1/2 v M v + 1/2 u K u when f = 0; generalized_alpha damps modes near the Nyquist step by rho_infinity.
# Absorbing layer: the PML ring keeps its elements with a mass-proportional damping rho_s sigma(d), sigma = sigma_max
# (d / w)^n (d the depth, w the ring thickness, n = ABSORBING_GRADING_ORDER), outer side held like a PML face's; an
# outgoing wave of speed c decays as exp(-int sigma / (2 c) dx) each way (sigma << omega), so the round trip at normal
# incidence is R = exp(-sigma_max w / ((n + 1) c)): sigma_max = (n + 1) c ln(1 / R) / w (absorbing_reflection). Waves
# with omega below ~sigma_max are absorbed less (the layer then reflects as a mass / impedance step): make the ring a
# fair part of the longest wavelength. Port drive (film guides): a line force F(s, t) = sum_m g_m(t) 2 T_nn beta_m c_m
# on the window edge of an absorbing face (c_m = int phi_m v ds) launches A phi_m cos(omega0 t + phi) both ways (the
# jump of T dw/dn is -2 j beta T A: g_m = -A env(t) sin(omega0 t + phi)); the outward half is absorbed by the layer.
# a_n(t) = (2 / W) int w phi_n ds on the drive line, outgoing b_n = a_n - incident; P_n = W omega0 Re(T_nn beta_n)
# |B_n|^2 / 4 x power_factor with B_n the complex envelope of b_n demodulated over one carrier period.
# Fitted step (a carrier omega_c: the driven time-domain ports, or the setting fitted_frequency): the scheme runs with an
# inner step h != dt while the clock (loads, records) advances by dt. On exp(j omega t) sampled at x = omega dt every
# scheme here turns M a + C v + K u into (K_eff(x) / h^2 ...) with S(x) = -(a / u) (E_m / E_f) at h = 1, E_i = (1 - a_i)
# exp(j x) + a_i: an undamped mode then moves at omega when its own frequency squared is S / h^2, so h = sqrt(Re S(x)) /
# omega_c puts it right (newmark: h = (2 / omega_c) tan(x / 2), with v = j omega u exact too, so a steady state at the
# carrier is that of the semi-discrete film, Rayleigh damping, absorbing rings and all; generalized_alpha: its velocity,
# so its damping, stays off by ~ 1e-5 relative at 40 steps and rho_infinity 0.9). Better than a shifted drive, tan(w' dt
# / 2) = omega dt / 2: the clock keeps the true carrier, and what varies about it (envelopes, detunings, decay times) is
# off by sin(x) / x - 1 (-0.4 % at 40 steps per period, -1.6 % at 20) instead of cos^2 (-0.6 %, -2.4 %). Not fitted: the
# third harmonic of a stretching film (its period is long by ~ (3 x)^2 / 12) and modes far from the carrier.
# Numerical damping of generalized_alpha at the carrier: Q = -Re S / Im S (~ dt^-3; 1.8e6 at 40, 2.2e5 at 20 steps).
# Work of the loads: force x displacement, 1/2 (f0 + f1) . (u1 - u0), no dt: the balance of an undamped linear newmark
# film closes to round-off at every h. Its rate in clock time follows the film's: sin(x) / x of the true power.
# Stretching (sheet_youngs_modulus, stretching.py): internal force K w + g(w), energy U_4. A step solves the
# generalised-alpha residual with (1 - af) g(u1) + af g(u0) by a fixed point on the kept effective factor, u1 <- -J^-1
# (R(0) + (1 - af) g(u1)): converges while (1 - af) |dg/du| << |J| ~ M / (beta dt^2) for resolved motion, and at the
# share of the added in the total tension for the short waves of the film. On triangles g costs several times the back
# substitution (an in-plane solve), so the first iterate takes g extrapolated through its last six values (uniform
# steps; before, and with a changed step: g at the Taylor step of u, v, a). With a fitted frequency omega the rule is
# exact for omega, 3 omega and 5 omega, all a film driven at omega has in g: its miss is 1e-5 to 1e-3 of g at 40 steps
# per period, a quintic's 2e-3 (20 steps: 1e-3 to 6e-3 and 0.1). Such rules amplify the noise of the short waves 50
# times, so a second one that is exact for less amplifies it 14 times, and each step takes the rule that missed less in
# the steps before (free vibration that starts with a jump: the second).
# A step ends when the estimated error of its iterate is below STRETCH_TOLERANCE of the film's displacement: (1) after
# one solve and the g there, if |g - extrapolated g| x the measured |change of u1| / |change of g| is; (2) after a
# further solve, if its change x r / (1 - r) is. r = the contraction, the ratio of two successive changes, follows the
# deflection through the period. Both factors are the largest of the last four measured, x STRETCH_RATIO_SAFETY, r
# scaled with the amplitude squared too, and are measured again when older than STRETCH_RATIO_STEPS steps (r only when
# (2) needs it: an old one still says that r < 1 / 2, so a change below the tolerance ends the step). g and U_4 of the
# last iterate the force was taken at are kept: they are g(u0) of the next step, no force is evaluated twice.
# Electrodes (electrode.TimeElectrodes): their pull at the deflection and V of the end of the step is taken with the
# stretching, g(u, t) = g(u) - pull(u, t): never a change of K. Near pull-in the pull is a spring of the film's own size,
# still small against M / (beta dt^2) at resolved steps. work_done holds the work of the pull on the film; what the
# voltage sources give, int V dQ (source_work of an electrode), is that and the change of 1/2 C V^2.
# The tolerance: errors of definite sign act like a damping. At 1e-9 they change the energy by at most 2e-10 per step
# (film at its resonance with Q 3e4, 20 to 40 steps per period; free vibration up to 2 % shift: 2e-11), where Q 3e4 loses
# 5e-6; the steady amplitude and phase at that Q are right to 2e-6. At 1e-8: 2e-9 and 4e-5.
import cmath
import math
from dataclasses import dataclass

import numpy as np

from ...core.model_check import STRICT

TIME_INTEGRATIONS = ('newmark', 'generalized_alpha')
INITIAL_STATES = ('rest', 'initial_values', 'static_equilibrium')
ENVELOPES = ('smooth_step', 'gaussian', 'expression')
ENERGY_QUANTITIES = ('kinetic_energy', 'strain_energy', 'total_energy', 'work_done', 'dissipated_energy')
# scalars() names of every membrane study (a value a study does not define is NaN)
MEMBRANE_SCALARS = ENERGY_QUANTITIES + ('effective_mass',)
DEFAULT_ABSORBING_REFLECTION = 1e-3
ABSORBING_GRADING_ORDER = 2
SERIES_INITIAL_ROWS = 4096
PORT_PROFILE_DEGREE = 10   # Gauss degree of int phi_n(s) v ds per drive edge (P2 v, analytic sine profile)
_KEPT_FACTORS = 2   # step sizes whose effective-matrix factor is kept (a runner's steps share one size)
STRETCH_TOLERANCE = 1e-9   # estimated relative error of u1 that ends the stretching fixed point of a step
STRETCH_ITERATIONS = 50
STRETCH_RATIO_SAFETY = 3.0   # on the contraction carried from earlier steps (module header)
STRETCH_RATIO_STEPS = 6      # steps between two measurements of it (an odd part of the usual 20-40 per period)
_RATIOS_KEPT = 4
_ROUNDING = 1e-14            # relative change that is round-off: converged at any contraction
EXTRAPOLATION_VALUES = 6     # of g, for its value at the next step
NUMERICAL_DAMPING_SHARE = 0.05   # numerical over physical (Rayleigh) damping at the carrier that is warned about
CARRIER_SPREAD = 1e-4        # relative frequency error left by one step fitted between several carriers, warned above
PLATE_PORT_CONSEQUENCE = (   # an overridden time-domain port on a plate (validation and build)
    'the port treats the plate as a film of the same tension: without bending in the guided wavenumbers beta, mode '
    'shapes and drive, the launched and read amplitudes are off by about 2 D beta^2 / T, and the drive line makes '
    'evanescent bending waves near it; usable only where the tension dominates')


def time_parameters(time_integration, rho_infinity) -> tuple:
    """(alpha_m, alpha_f, gamma, beta) of newmark (0, 0, 1/2, 1/4) or generalized_alpha (Chung-Hulbert, rho_infinity
    in [0, 1])."""
    if time_integration == 'newmark':
        return 0.0, 0.0, 0.5, 0.25
    if time_integration != 'generalized_alpha':
        raise ValueError(f"membrane time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got "
                         f'{time_integration!r}')
    rho = float(rho_infinity)
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f'membrane rho_infinity must lie in [0, 1], got {rho_infinity!r}')
    alpha_m, alpha_f = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
    return alpha_m, alpha_f, 0.5 - alpha_m + alpha_f, 0.25 * (1.0 - alpha_m + alpha_f) ** 2


def fitted_step(parameters, omega, dt) -> tuple:
    """(inner step h [s], numerical quality factor (inf without numerical damping)) of a scheme (time_parameters) whose
    clock step is dt and whose undamped mode of angular frequency omega moves exactly at omega (module header); ValueError
    at omega dt >= pi (fewer than two steps per period)."""
    alpha_m, alpha_f, gamma, beta = parameters
    phase = float(omega) * float(dt)
    if not 0.0 < phase < math.pi:
        raise ValueError(f'the time step {dt:.6g} s gives fewer than two steps per period of {omega / (2.0 * math.pi):.6g} '
                         'Hz: reduce time_step')
    turn = cmath.exp(1j * phase)
    velocity = ((1.0 - gamma) + gamma * turn) / (turn - 1.0)              # v / a at step 1
    displacement = (velocity + (0.5 - beta) + beta * turn) / (turn - 1.0)   # u / a
    square = -((1.0 - alpha_m) * turn + alpha_m) / ((1.0 - alpha_f) * turn + alpha_f) / displacement
    if not square.real > 0.0:
        raise ValueError(f'no step of this scheme fits {omega / (2.0 * math.pi):.6g} Hz with {dt:.6g} s steps: reduce '
                         'time_step')
    quality = math.inf if gamma == 0.5 else -square.real / square.imag
    return math.sqrt(square.real) / float(omega), quality


def extrapolation_weights(omega, dt) -> np.ndarray:
    """(2 rules, EXTRAPOLATION_VALUES) weights of the last values (newest first) of the stretching force for its next
    one: exact for motion at omega, 3 omega and 5 omega, and at the first two alone (less noise: the squares of the
    weights add up to less); without omega (None) a quintic and a cubic in time."""
    if omega is None:
        rules = [0.0] * 6, [0.0] * 4
    else:
        rules = [[sign * order * omega * dt for order in orders for sign in (1.0, -1.0)] for orders in ((1, 3, 5), (1, 3))]
    weights = np.zeros((2, EXTRAPOLATION_VALUES))
    for row, turns in zip(weights, rules):
        row[:len(turns)] = -np.poly(np.exp(1j * np.array(turns))).real[1:]
    return weights


@dataclass(frozen=True)
class MembraneDynamics:
    """Settings of a time_dependent membrane: time_step [s] (dt_limit), scheme, rho_infinity, initial_state (rest,
    initial_values, static_equilibrium), absorbing_reflection of the PML rings used as damping layers, absorbing
    reference frequency [Hz] (None: the film speed sqrt(T / rho_s) at omega 0), fitted_frequency [Hz] at which the scheme
    is made exact (None: the carrier of the driven time-domain ports, without one the plain step)."""
    time_step: float
    time_integration: str = 'generalized_alpha'
    rho_infinity: float = 0.9
    initial_state: str = 'rest'
    absorbing_reflection: float = DEFAULT_ABSORBING_REFLECTION
    absorbing_frequency: float | None = None
    fitted_frequency: float | None = None

    def __post_init__(self):
        if not (math.isfinite(float(self.time_step)) and float(self.time_step) > 0.0):
            raise ValueError(f'membrane time_step must be a finite value > 0 s, got {self.time_step!r}')
        time_parameters(self.time_integration, self.rho_infinity)   # checks both
        if self.initial_state not in INITIAL_STATES:
            raise ValueError(f"membrane initial_state must be one of {', '.join(INITIAL_STATES)}, got "
                             f'{self.initial_state!r}')
        if not 0.0 < float(self.absorbing_reflection) < 1.0:
            raise ValueError(f'membrane absorbing_reflection must lie in (0, 1), got {self.absorbing_reflection!r}')
        for what, frequency in (('absorbing reference frequency', self.absorbing_frequency),
                                ('fitted_frequency', self.fitted_frequency)):
            if frequency is not None and not (math.isfinite(float(frequency)) and float(frequency) > 0.0):
                raise ValueError(f'membrane {what} must be None or > 0 Hz, got {frequency!r}')


def absorbing_profile(window, widths, speed, reflection):
    """sigma(points (..., 2)) -> (...) [1/s] of the damping layers beyond window (x0, y0, x1, y1) with thickness
    widths {face: [m], 0 = none}, for waves of speed [m/s] and round-trip reflection (module header); corners add."""
    if not (math.isfinite(speed) and speed > 0.0):
        raise ValueError(f'absorbing layer: the wave speed must be > 0 m/s, got {speed!r}')
    order = ABSORBING_GRADING_ORDER
    layers = []
    for face, width in widths.items():
        if width > 0.0:
            axis = 0 if face[0] == 'x' else 1
            edge = float(window[axis] if face.endswith('lo') else window[2 + axis])
            sign = -1.0 if face.endswith('lo') else 1.0
            layers.append((axis, edge, sign, float(width),
                           (order + 1) * speed * math.log(1.0 / float(reflection)) / float(width)))
    if not layers:
        raise ValueError('absorbing layer: no face has a ring')

    def sigma(points):
        points = np.asarray(points, dtype=np.float64)
        total = np.zeros(points.shape[:-1])
        for axis, edge, sign, width, top in layers:
            fraction = np.clip(sign * (points[..., axis] - edge) / width, 0.0, 1.0)
            total += top * fraction ** order
        return total
    return sigma


def time_function_value(function, t) -> float:
    """g(t) of a load group (None = 1)."""
    if function is None:
        return 1.0
    value = float(function(float(t)))
    if not math.isfinite(value):
        raise ValueError(f'membrane: a load time_function is not finite at t = {t:.6g} s ({value!r})')
    return value


class Envelope:
    """Drive envelope env(t): smooth_step (0 before switch_time, 1/2 (1 - cos(pi (t - switch_time) / rise_time)) over
    rise_time, 1 after), gaussian (exp(-(t - center)^2 / (2 width^2))) or expression (a callable of t)."""

    def __init__(self, kind, switch_time=0.0, rise_time=0.0, center=0.0, width=0.0, function=None):
        if kind not in ENVELOPES:
            raise ValueError(f"envelope must be one of {', '.join(ENVELOPES)}, got {kind!r}")
        if kind == 'gaussian' and not float(width) > 0.0:
            raise ValueError(f'a gaussian envelope needs a width > 0 s, got {width!r}')
        if kind == 'expression' and not callable(function):
            raise ValueError('an expression envelope needs a callable of t')
        if float(rise_time) < 0.0:
            raise ValueError(f'envelope rise_time must be >= 0 s, got {rise_time!r}')
        self.kind = kind
        self.switch_time, self.rise_time = float(switch_time), float(rise_time)
        self.center, self.width = float(center), float(width)
        self.function = function

    def __call__(self, t) -> float:
        t = float(t)
        if self.kind == 'smooth_step':
            if t <= self.switch_time:
                return 0.0
            if t >= self.switch_time + self.rise_time:
                return 1.0
            return 0.5 * (1.0 - math.cos(math.pi * (t - self.switch_time) / self.rise_time))
        if self.kind == 'gaussian':
            return math.exp(-0.5 * ((t - self.center) / self.width) ** 2)
        return time_function_value(self.function, t)

    def values(self, times) -> np.ndarray:
        return np.array([self(t) for t in np.asarray(times, dtype=np.float64)], dtype=np.float64)


class SeriesBuffer:
    """Rows of `width` float64 values on xp (numpy / cupy: no host sync per row) with their host times; data() makes
    one transfer."""

    def __init__(self, xp, width):
        self.xp = xp
        self.width = int(width)
        self._times = np.empty(SERIES_INITIAL_ROWS, dtype=np.float64)
        self._values = None
        self.n = 0

    def append(self, t, row) -> None:
        if self._values is None:
            self._values = self.xp.empty((self._times.size, self.width), dtype=np.float64)
        if self.n == self._times.size:
            grown = self.xp.empty((2 * self._times.size, self.width), dtype=np.float64)
            grown[:self.n] = self._values[:self.n]
            self._values = grown
            self._times = np.concatenate((self._times, np.empty(self._times.size)))
        self._values[self.n] = row
        self._times[self.n] = float(t)
        self.n += 1

    def data(self) -> tuple:
        """(times (n,), values (n, width)) host float64 copies."""
        if self._values is None or not self.n:
            return np.zeros(0), np.zeros((0, self.width))
        values = self._values[:self.n]
        values = values.get() if hasattr(values, 'get') else np.array(values)
        return self._times[:self.n].copy(), values

    def clear(self) -> None:
        self.n = 0


class TimeDomainPort:
    """Guide-mode drive / monitor of one absorbing face (module header): mode_count strip profiles (free walls as
    ports.py), incident mode (0 = monitor only) of amplitude [m] at phase [deg] on the carrier carrier_frequency [Hz]
    with an Envelope; set up on the system by setup(), recorded through the stepper's output rows."""

    def __init__(self, name, face, mode_count, incident_mode, amplitude, phase, carrier_frequency, envelope,
                 tension_tolerance=1e-6):
        if int(mode_count) < 1:
            raise ValueError(f"time-domain port '{name}': mode_count must be >= 1, got {mode_count!r}")
        if not 0 <= int(incident_mode) <= int(mode_count):
            raise ValueError(f"time-domain port '{name}': incident_mode must lie in [0, mode_count = {mode_count}], got "
                             f'{incident_mode!r}')
        if not (math.isfinite(float(carrier_frequency)) and float(carrier_frequency) > 0.0):
            raise ValueError(f"time-domain port '{name}': carrier_frequency must be > 0 Hz, got {carrier_frequency!r}")
        self.name, self.face = str(name), face
        self.mode_count, self.incident_mode = int(mode_count), int(incident_mode)
        self.amplitude, self.phase = float(amplitude), math.radians(float(phase))
        self.omega = 2.0 * math.pi * float(carrier_frequency)
        self.envelope = envelope
        self.tension_tolerance = float(tension_tolerance)   # relative medium spread accepted along the drive line
        self.loads = None          # (mode_count, n_system) dense int phi_n v ds on the drive line
        self.width = self.beta = self.tension_normal = None
        self.power_factor = 1.0
        self.output_slice = None   # columns of the stepper's output rows
        self.scheme = {}           # result extras: what the time step does at the carrier (solver_common)

    def setup(self, dofs, edges, start, width, free_walls, mirror_walls, tension_normal, tension_transverse,
              density) -> None:
        """Profile loads on the drive edges (system numbering = dofs) and the propagation constants at the carrier;
        ValueError when the driven mode does not propagate there."""
        from ...fem.assembly import assemble_edge_load
        from .ports import strip_profiles, transverse_wavenumbers
        axis = 1 if self.face[0] == 'x' else 0
        loads = []
        for number in range(1, self.mode_count + 1):
            def profile(points, _edges, number=number):
                return strip_profiles(points[..., axis], start, width, [number], free_walls)[0]
            loads.append(assemble_edge_load(dofs, edges, profile, degree=PORT_PROFILE_DEGREE).real)
        self.loads = np.array(loads)
        self.width = float(width)
        self.tension_normal = float(tension_normal)
        if not (self.tension_normal > 0.0 and float(density) > 0.0):
            raise ValueError(f"time-domain port '{self.name}': needs tension > 0 and areal_density > 0 at its face")
        wavenumbers = transverse_wavenumbers(np.arange(1, self.mode_count + 1), width, free_walls)
        squared = (float(density) * self.omega ** 2 - float(tension_transverse) * wavenumbers ** 2) / self.tension_normal
        beta = np.sqrt(squared.astype(np.complex128))
        self.beta = np.where(beta.imag > 0.0, -beta, beta)
        self.power_factor = 2.0 ** sum(wall is not None for wall in mirror_walls)
        if self.incident_mode and not squared[self.incident_mode - 1] > 0.0:
            raise ValueError(f"time-domain port '{self.name}': incident mode {self.incident_mode} is evanescent at the "
                             f'carrier {self.omega / (2.0 * math.pi):.6g} Hz (below its cut-off)')

    def drive(self) -> tuple:
        """(system-numbering real load column, g(t)) of the incident mode, None without one."""
        if not self.incident_mode:
            return None
        index = self.incident_mode - 1
        column = 2.0 * float(self.beta[index].real) * self.tension_normal * self.loads[index]
        amplitude, omega, phase, envelope = self.amplitude, self.omega, self.phase, self.envelope

        def g(t):
            return -amplitude * envelope(t) * math.sin(omega * t + phase)
        return column, g

    def amplitude_rows(self) -> np.ndarray:
        """(mode_count, n_system) rows giving a_n = (2 / W) int w phi_n ds of a system-numbering state."""
        return (2.0 / self.width) * self.loads

    def incident(self, times) -> np.ndarray:
        """Incident a_m(t) (len(times),) of the driven mode (zeros without one)."""
        times = np.asarray(times, dtype=np.float64)
        if not self.incident_mode:
            return np.zeros(times.size)
        return self.amplitude * self.envelope.values(times) * np.cos(self.omega * times + self.phase)

    def _power(self, envelope_amplitude, number) -> np.ndarray:
        return (0.25 * self.power_factor * self.width * self.omega * (self.tension_normal * self.beta[number]).real
                * np.abs(envelope_amplitude) ** 2)

    def result(self, times, totals) -> dict:
        """'xy' result vs t [s]: mode_<n> (total a_n at the drive line), outgoing_<n> (b_n), power_<n> [W] (outgoing,
        demodulated over one carrier period: NaN before the first full period), energy_out_<n> [J] (cumulative),
        incident_power [W], incident_energy [J]."""
        times = np.asarray(times, dtype=np.float64)
        series, units = {}, {}
        incident = self.incident(times)
        demodulated = _demodulator(times, self.omega)
        for index in range(self.mode_count):
            number = index + 1
            total = totals[:, index]
            outgoing = total - (incident if number == self.incident_mode else 0.0)
            power = self._power(demodulated(outgoing), index)
            series[f'mode_{number}'], units[f'mode_{number}'] = total, 'm'
            series[f'outgoing_{number}'], units[f'outgoing_{number}'] = outgoing, 'm'
            series[f'power_{number}'], units[f'power_{number}'] = power, 'W'
            series[f'energy_out_{number}'], units[f'energy_out_{number}'] = _cumulative(times, power), 'J'
        incident_power = (self._power(self.amplitude * self.envelope.values(times), self.incident_mode - 1)
                          if self.incident_mode else np.zeros(times.size))
        series['incident_power'], units['incident_power'] = incident_power, 'W'
        series['incident_energy'], units['incident_energy'] = _cumulative(times, incident_power), 'J'
        return {'kind': 'xy', 'x': times, 'x_label': 't', 'x_unit': 's', 'series': series, 'series_units': units,
                'y_label': f'guide modes at {self.name}', 'carrier_frequency': self.omega / (2.0 * math.pi),
                'width': self.width, 'beta': [[float(value.real), float(value.imag)] for value in self.beta],
                'power_factor': self.power_factor, **self.scheme}


def _demodulator(times, omega):
    """f(samples) -> complex envelope B (NaN for the first period) with b ~ Re(B exp(j omega t)): (2 / N) x the sum of
    b exp(-j omega t) over the last N = round(period / dt) samples (uniform steps; exact when N dt is the period)."""
    times = np.asarray(times, dtype=np.float64)
    if times.size < 2:
        return lambda samples: np.full(times.size, np.nan, dtype=np.complex128)
    dt = float(np.median(np.diff(times)))
    count = max(int(round(2.0 * math.pi / (omega * dt))), 1)
    rotation = np.exp(-1j * omega * times)

    def demodulate(samples):
        weighted = np.concatenate(([0.0], np.cumsum(np.asarray(samples) * rotation)))
        envelope = np.full(times.size, np.nan, dtype=np.complex128)
        if times.size >= count:
            envelope[count - 1:] = (2.0 / count) * (weighted[count:] - weighted[:-count])
        return envelope
    return demodulate


def _cumulative(times, power) -> np.ndarray:
    """Trapezoidal int power dt from the first sample (NaN counts as 0)."""
    values = np.nan_to_num(np.asarray(power, dtype=np.float64))
    if values.size < 2:
        return np.zeros(values.size)
    return np.concatenate(([0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(times))))


class MembraneStepper:
    """The integrator of one built system (module header): free-dof real K, C (None), M (host CSR), load columns
    (n_free, groups) with their functions (None = 1), output rows (host CSR (n_out, n_free)), the start state; the
    effective factor through linear_solver.factorize_host (kept per step size); on the device when xp is cupy and the
    factor is a cuDSS one, else on the host."""

    def __init__(self, label, dynamics, stiffness, damping, mass, load_columns, load_functions, outputs,
                 linear_solver, xp, energy_every=0, stretching=None, fitted_omega=None, model_check=STRICT,
                 electrodes=None):
        self.label = label
        self.model_check = model_check   # overrides: an unconverged fixed point
        self.alpha_m, self.alpha_f, self.gamma, self.beta = time_parameters(dynamics.time_integration,
                                                                            dynamics.rho_infinity)
        self.fitted_omega = fitted_omega   # angular frequency the scheme is exact at (module header), None: h = dt
        self._inner = {}                   # clock step -> inner step
        self.linear_solver = linear_solver
        self._host = (stiffness.tocsr(), None if damping is None else damping.tocsr(), mass.tocsr())
        for name, matrix in zip(('stiffness', 'damping', 'mass'), self._host):
            if matrix is not None and np.iscomplexobj(matrix.data):
                raise ValueError(f'{label}: the time domain needs a real {name} matrix (a loss_factor or a PML stretch '
                                 'is frequency-domain only: use rayleigh_alpha / rayleigh_beta and absorbing rings)')
        self.n = int(stiffness.shape[0])
        self.stretching = stretching   # stretching.StretchingBase on the free dofs or None (linear)
        self.electrodes = electrodes   # electrode.TimeElectrodes or None
        self.nonlinear = stretching is not None or electrodes is not None
        self.stretch_iterations = 0    # fixed-point iterations of all steps
        # (x, g(x, t), U_4(x), its force): the last iterate the force was taken at; g = that force - the pull of electrodes
        self._force = None
        self._past = None              # (EXTRAPOLATION_VALUES, n) last values of g, one slot overwritten per step
        self._past_count = 0           # values since the start or the last change of dt
        self._past_dt = None
        self._sizes = []               # |u| of the last states, newest first
        self._scores = None            # decaying squared misses of the rules of extrapolation_weights
        self._ratios = []              # [(measured contraction, displacement it was measured at)], newest first
        self._ratio_age = 0            # steps since the newest
        self._answers = []             # [|change of u1| / |change of g|] measured, newest first
        self._answer_age = 0
        self._factors = {}             # step size -> effective-matrix factor (at most _KEPT_FACTORS)
        self.n_factorizations = 0
        self.n_steps = 0
        self.load_functions = list(load_functions)
        self._load_columns_host = np.asarray(load_columns, dtype=np.float64).reshape(self.n, -1)
        self._coupled = None           # load of a coupling (self.xp, n_free; None: no coupling)
        self._outputs_host = outputs
        self.xp = np
        self.device = False
        self.energy_every = int(energy_every)   # steps between energy series rows (0: no series)
        self._xp_candidate = xp
        self.t = None
        self.u = self.v = self.a = None
        self._f_time, self._f = None, None
        self._work = None
        self._energy0 = None
        self.outputs = None
        self.energies = None

    # ---- set-up ----
    def start(self, t0, displacement, velocity, initial_state='initial_values') -> None:
        """Start state at t0 [s] from host free-dof u0, v0 (static_equilibrium: u0 = K^-1 f(t0) of a linear film, else the
        given u0, the equilibrium of rest_shape); the mass factor of the
        start acceleration decides host or device (a cuDSS factor and a cupy Domain)."""
        stiffness, damping, mass = self._host
        loads0 = self._load_values_host(t0)
        u0 = np.asarray(displacement, dtype=np.float64).copy()
        v0 = np.asarray(velocity, dtype=np.float64).copy()
        if initial_state == 'static_equilibrium' and not self.nonlinear:
            u0 = self._host_solve(stiffness, loads0, 'stiffness (a free membrane has a rigid motion: hold it, or start '
                                                     'from rest)')
        rhs = loads0 - stiffness @ u0
        if self.stretching is not None:
            self.stretching.place(np)
        if self.electrodes is not None:
            self.electrodes.place(np)
        if self.nonlinear:
            rhs = rhs - self._film_force(u0, float(t0))[1]
        if damping is not None:
            rhs = rhs - damping @ v0
        # the mass factor of the start acceleration also tells whether the linear solver factors on the device
        a0, on_device = self._host_solve(mass, rhs, 'mass matrix (every element needs areal_density > 0)',
                                         with_backend=True)
        self.t = float(t0)
        self._place(u0, v0, a0, loads0, on_device)

    def _host_solve(self, matrix, rhs, what, with_backend=False):
        """Host solution of matrix x = rhs by a factor released after (with_backend: (x, the factor is a device
        one))."""
        factor = self._factorize(matrix, what)
        try:
            solution = np.asarray(factor.solve_host(np.ascontiguousarray(rhs, dtype=np.float64)))
            on_device = not getattr(factor, 'host_arrays', True)
        finally:
            getattr(factor, 'release', lambda: None)()
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self.label}: non-finite solution of the {what}')
        solution = solution.real if np.iscomplexobj(solution) else solution
        return (solution, on_device) if with_backend else solution

    def _factorize(self, matrix, what):
        try:
            factor = self.linear_solver.factorize_host(matrix.tocsr(), real=True, symmetric=True)
        except RuntimeError as exc:
            raise ValueError(f'{self.label}: singular {what} ({exc})') from None
        self.n_factorizations += 1
        return factor

    def _place(self, u0, v0, a0, loads0, on_device) -> None:
        """Move the state to the device when the Domain is on cupy and the linear solver factors there (a cuDSS back
        end), else keep it on the host; then record the start sample."""
        xp = self._xp_candidate
        self.device = bool(xp is not np and on_device)
        self.xp = xp if self.device else np
        stiffness, damping, mass = self._host
        if self.device:
            from ...solvers.device_matrices import device_matrix
            self._k = device_matrix(stiffness, symmetric=True, real=True)
            self._m = device_matrix(mass, symmetric=True, real=True)
            self._c = None if damping is None else device_matrix(damping, symmetric=True, real=True)
            import cupyx.scipy.sparse
            self._out = (None if self._outputs_host is None or not self._outputs_host.shape[0]
                         else cupyx.scipy.sparse.csr_matrix(self._outputs_host.tocsr()))
        else:
            self._k, self._c, self._m = stiffness, damping, mass
            self._out = (None if self._outputs_host is None or not self._outputs_host.shape[0]
                         else self._outputs_host.tocsr())
        xp = self.xp
        self._columns = xp.asarray(self._load_columns_host)
        self._coupled = None if self._coupled is None else xp.asarray(self._coupled)
        self.u, self.v, self.a = (xp.asarray(values) for values in (u0, v0, a0))
        self._f_time, self._f = self.t, xp.asarray(loads0)
        width = 0 if self._out is None else int(self._out.shape[0])
        self.outputs = SeriesBuffer(xp, width) if width else None
        self.energies = SeriesBuffer(xp, len(ENERGY_QUANTITIES)) if self.energy_every > 0 else None
        self._work = xp.zeros((), dtype=np.float64)
        self._energy0 = None
        self._past, self._past_dt, self._sizes, self._force = None, None, [], None
        self._ratios, self._answers = [], []
        if self.stretching is not None:
            self.stretching.place(xp)
        if self.electrodes is not None:
            self.electrodes.place(xp)
        if self.nonlinear:
            self._force = self._film_force(self.u, self.t)
        self.record()

    def _film_force(self, x, t) -> tuple:
        """_force at x and t [s]."""
        if self.electrodes is None:
            force, energy = self.stretching.force_energy(x)
            return x, force, energy, force
        force, energy = (0.0, self.xp.zeros(())) if self.stretching is None else self.stretching.force_energy(x)
        return x, force - self.electrodes.pull(x, t), energy, force

    def release(self) -> None:
        for factor in self._factors.values():
            getattr(factor, 'release', lambda: None)()
        self._factors = {}
        if self.stretching is not None:
            self.stretching.release()

    # ---- loads ----
    def set_coupled_load(self, values) -> None:
        """Host free-dof load of a coupling, held until the next call. f of the current state stays the one it was
        stepped with: the new load enters at the end of the next step."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.n,):
            raise ValueError(f'{self.label}: the coupled load has shape {values.shape}, expected ({self.n},)')
        self._coupled = self.xp.asarray(values)

    def _load_values_host(self, t) -> np.ndarray:
        weights = np.array([time_function_value(function, t) for function in self.load_functions])
        loads = self._load_columns_host @ weights if weights.size else np.zeros(self.n)
        return loads if self._coupled is None else loads + self._coupled

    def _loads(self, t):
        if self._f_time == t:
            return self._f
        weights = np.array([time_function_value(function, t) for function in self.load_functions])
        loads = self._columns @ self.xp.asarray(weights) if weights.size else self.xp.zeros(self.n)
        if self._coupled is not None:
            loads = loads + self._coupled
        self._f_time, self._f = t, loads
        return loads

    # ---- stepping ----
    def inner_step(self, dt) -> float:
        """The scheme's own step h of a clock step dt (fitted_step; dt without a fitted frequency)."""
        if self.fitted_omega is None:
            return dt
        inner = self._inner.get(dt)
        if inner is None:
            if len(self._inner) >= _KEPT_FACTORS:
                self._inner.clear()
            inner = self._inner[dt] = fitted_step((self.alpha_m, self.alpha_f, self.gamma, self.beta),
                                                  self.fitted_omega, dt)[0]
        return inner

    def _effective(self, dt):
        """Factor of J (module header) for an inner step dt."""
        key = float(dt)
        factor = self._factors.get(key)
        if factor is None:
            c0 = 1.0 / (self.beta * dt * dt)
            stiffness, damping, mass = self._host
            matrix = ((1.0 - self.alpha_m) * c0) * mass + (1.0 - self.alpha_f) * stiffness
            if damping is not None:
                matrix = matrix + ((1.0 - self.alpha_f) * self.gamma * dt * c0) * damping
            if len(self._factors) >= _KEPT_FACTORS:
                old = self._factors.pop(next(iter(self._factors)))
                getattr(old, 'release', lambda: None)()
            factor = self._factorize(matrix, 'effective dynamic matrix')
            self._factors[key] = factor
        return factor

    def step(self, dt) -> None:
        """Advance (u, v, a) and t by dt [s] (module header), then record the outputs."""
        dt = float(dt)
        if not dt > 0.0:
            raise ValueError(f'{self.label}: a time step needs dt > 0, got {dt}')
        alpha_m, alpha_f, gamma, beta = self.alpha_m, self.alpha_f, self.gamma, self.beta
        h = self.inner_step(dt)
        c0, c1 = 1.0 / (beta * h * h), 0.5 / beta - 1.0
        u0, v0, a0 = self.u, self.v, self.a
        f0 = self._loads(self.t)
        t1 = self.t + dt
        f1 = self._loads(t1)
        a_zero = -c0 * (u0 + h * v0) - c1 * a0
        v_zero = v0 + h * ((1.0 - gamma) * a0 + gamma * a_zero)
        residual = self._m @ ((1.0 - alpha_m) * a_zero + alpha_m * a0)
        if alpha_f:
            residual += alpha_f * (self._k @ u0)
        if self._c is not None:
            residual += self._c @ ((1.0 - alpha_f) * v_zero + alpha_f * v0)
        residual -= (1.0 - alpha_f) * f1 + alpha_f * f0 if alpha_f else f1
        factor = self._effective(h)
        before = self._force
        if not self.nonlinear:
            u1 = -self._solve(factor, residual)
        else:
            u1 = self._stretch_step(factor, residual, dt, h)
        self._work += 0.5 * ((f0 + f1) @ (u1 - u0))   # force x displacement (one dot, no sync)
        if self.electrodes is not None:               # the pull works too
            self._work += 0.5 * ((before[3] - before[1] + self._force[3] - self._force[1]) @ (u1 - u0))
        self.u = u1
        self.a = a_zero + c0 * u1
        self.v = v_zero + (gamma * h * c0) * u1
        self.t = t1
        self.n_steps += 1
        self.record()

    def _solve(self, factor, rhs):
        return factor.solve(rhs) if self.device else factor.solve_host(rhs)

    def _predicted_forces(self, dt, h):
        """(rules, n) values expected for g(u1) before the first solve of a step: extrapolated through its last values
        by each rule of extrapolation_weights, else (a shorter history: the start, a new step size) the one row g at the
        Taylor step."""
        if self._past_dt != dt:
            self._past_count, self._past_dt, self._scores = 0, dt, None
            self._weights = extrapolation_weights(self.fitted_omega, dt)
            if self._past is None:
                self._past = self.xp.empty((EXTRAPOLATION_VALUES, self.n))
        self._past[self._past_count % EXTRAPOLATION_VALUES] = self._force[1]
        self._past_count += 1
        if self._past_count < EXTRAPOLATION_VALUES:
            return self._film_force(self.u + h * self.v + (0.5 * h * h) * self.a, self.t + dt)[1][None]
        slots = (self._past_count - 1 - np.arange(EXTRAPOLATION_VALUES)) % EXTRAPOLATION_VALUES   # newest first
        weights = np.empty_like(self._weights)
        weights[:, slots] = self._weights
        return self.xp.asarray(weights) @ self._past

    def _stretch_step(self, factor, residual, dt, h):
        """u1 of the step with the stretching force (module header): fixed point on the kept factor; not converged in
        STRETCH_ITERATIONS: a finite iterate through model_check (one report per decade of its relative change;
        overridden: the last iterate), else ValueError."""
        xp, alpha_f = self.xp, self.alpha_f
        base = residual + alpha_f * self._force[1] if alpha_f else residual
        predictions = self._predicted_forces(dt, h)
        rules = len(predictions)
        rule = 0 if self._scores is None else int(np.argmin(self._scores))
        x = -self._solve(factor, base + (1.0 - alpha_f) * predictions[rule])
        largest = max(self._sizes, default=0.0)   # of the last steps: u1 may pass through 0
        self._ratio_age += 1
        self._answer_age += 1
        previous = measured = None
        for solves in range(1, STRETCH_ITERATIONS + 1):
            self._force = self._film_force(x, self.t + dt)
            force = self._force[1]
            if solves == 1:                            # (1) of the module header
                misses = predictions - force
                *misses, size = xp.concatenate(((misses * misses).sum(axis=1), (x @ x)[None])).tolist()
                miss, size = math.sqrt(misses[rule]), math.sqrt(size)
                if rules > 1:
                    self._scores = np.array(misses) + (0.0 if self._scores is None else 0.5 * self._scores)
                if (len(self._answers) == _RATIOS_KEPT and self._answer_age < STRETCH_RATIO_STEPS
                        and STRETCH_RATIO_SAFETY * max(self._answers) * miss <= STRETCH_TOLERANCE * max(size, largest)):
                    break
            new = -self._solve(factor, base + (1.0 - alpha_f) * force)
            step = new - x
            change, size = (math.sqrt(float(value)) for value in xp.stack((step @ step, new @ new)).tolist())
            x = new
            scale = max(size, largest)
            if solves == 1 and miss > 0.0:
                self._answers, self._answer_age = [change / miss, *self._answers[:_RATIOS_KEPT - 1]], 0
            if previous is not None:
                ratio = change / previous
                measured = (ratio, scale)
                left = ratio / (1.0 - ratio) if ratio < 1.0 else math.inf
            elif len(self._ratios) == _RATIOS_KEPT:
                ratio = STRETCH_RATIO_SAFETY * max(value * max(scale / at, 1.0) ** 2 for value, at in self._ratios)
                left = ratio / (1.0 - ratio) if ratio < 0.5 else math.inf
                if self._ratio_age >= STRETCH_RATIO_STEPS:   # old: only that it still contracts, by 1 / 2 or better
                    left = max(left, 1.0)
            else:
                left = math.inf
            if change <= _ROUNDING * scale or change * left <= STRETCH_TOLERANCE * scale:
                solves += 1
                break
            if solves + 1 >= STRETCH_ITERATIONS or not math.isfinite(change):
                self._report_unconverged(change / max(scale, 1e-300))
                solves += 1
                break
            previous = change
        self.stretch_iterations += solves
        if measured is not None and measured[1] > 0.0:
            self._ratios, self._ratio_age = [measured, *self._ratios[:_RATIOS_KEPT - 1]], 0
        self._sizes = [size, *self._sizes[:EXTRAPOLATION_VALUES - 2]]
        return x

    def _report_unconverged(self, relative) -> None:
        cause = ('the amplitude makes the stretching stiffer than the time step resolves' if self.electrodes is None else
                 'the stretching, or the pull of an electrode close to pull-in, is stiffer than the time step resolves')
        text = (f'{self.label}: the stretching fixed point did not converge in {STRETCH_ITERATIONS} iterations at t = '
                f'{self.t:.6g} s (last relative change {relative:.3g}): {cause}; reduce time_step')
        if not math.isfinite(relative):
            raise ValueError(text)
        self.model_check.refuse(text, 'this step takes the last iterate, so its displacement is off by at least that '
                                'relative change and the energy balance no longer holds',
                                key=('stretching', math.floor(math.log10(relative))))

    def _strain_energy(self):
        """1/2 u K u (+ U_4 with stretching: from the last iterate its force was taken at, to second order in the
        remaining change) as a 0-d array (no sync)."""
        strain = 0.5 * (self.u @ (self._k @ self.u))
        if self.stretching is not None:
            x, _, energy, force = self._force
            strain = strain + energy + force @ (self.u - x)
        return strain

    def record(self) -> None:
        """Output rows every step; energies (two products) only with an energy series, and at the start (the
        reference of dissipated_energy)."""
        if self.outputs is not None:
            self.outputs.append(self.t, self._out @ self.u)
        if self.electrodes is not None:
            self.electrodes.record(self.t)
        if self._energy0 is not None and (self.energies is None or self.n_steps % self.energy_every):
            return
        kinetic = 0.5 * (self.v @ (self._m @ self.v))
        strain = self._strain_energy()
        total = kinetic + strain
        if self._energy0 is None:
            self._energy0 = total
        if self.energies is not None:
            row = self.xp.stack((kinetic, strain, total, self._work, self._work - (total - self._energy0)))
            self.energies.append(self.t, row)

    def check_finite(self) -> None:
        """ValueError when the state holds a non-finite value (one host sync)."""
        if not bool(self.xp.all(self.xp.isfinite(self.u))):
            raise ValueError(f'{self.label}: the displacement became non-finite at t = {self.t:.6g} s')

    # ---- read access ----
    def host(self, values) -> np.ndarray:
        return values.get() if self.device else np.asarray(values)

    def energy_values(self) -> dict:
        """{ENERGY_QUANTITIES: float} of the current state (host sync)."""
        kinetic = 0.5 * float(self.host(self.v @ (self._m @ self.v)))
        strain = float(self.host(self._strain_energy()))
        work = float(self.host(self._work))
        total = kinetic + strain
        energy0 = float(self.host(self._energy0))
        return {'kinetic_energy': kinetic, 'strain_energy': strain, 'total_energy': total, 'work_done': work,
                'dissipated_energy': work - (total - energy0)}
