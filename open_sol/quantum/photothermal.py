"""Light whose absorbed part heats the body it vibrates in, from plain numbers (host numpy): PhotothermalSystem, one
driven optical mode with vibration modes pushed by radiation pressure and by the delayed force of the absorbed heat
(frequencies and damping with light, occupations with the shot noise of the absorption), the weak-coupling closed forms,
the onset of self-oscillation and its steady amplitude, and the gain of running waves in counter-propagating light."""
# One complex number per wave carries the heat (the film or solid model computes it):
#   zeta(omega) = (force of the absorbed light on the wave) / (radiation pressure force),   exp(+j omega t),
#   'heat_in_phase' = Re zeta, 'heat_delayed' = -Im zeta (> 0: the force lags behind the light).
# This package runs in exp(-i omega t): both numbers belong to a real filter in time, so nothing changes sign but the
# complex number itself, Z = conj(zeta) = heat_in_phase + i heat_delayed. Every zeta below is meant in exp(+j omega t).
# Units: factories take Hz, attributes and the module functions rad/s; Delta = omega_L - omega_c (red < 0).
#
# Force. x = sqrt(2) X = b + b^dag, light alpha = sqrt(n) > 0, g = g0 sqrt(n), H = omega_c(x) a^dag a, dP = -Omega X -
# Gamma P - 2 g [X_a + heat]. The heat follows the photons that the absorption channel swallows, i.e. its OUTPUT
# a_out = a_in + sqrt(kappa_abs) a: flux kappa_abs n + sqrt(2 n kappa_abs) X_out, so in units of X_a the heat is the
# filter zeta acting on
#   X_out / sqrt(kappa_abs) = X_a + X_in / sqrt(kappa_abs),
# X_in the vacuum of that channel, the same that enters X_a with -sqrt(kappa_abs). With coherent laser light the two
# parts of the absorbed flux beside the plain shot noise cancel exactly (any kappa, Delta, frequency): its noise is
# that of random single photons, kappa_abs n.
# Filter. zeta is known at the wave's frequency Omega alone. One pole at Omega and a direct share represent any pair:
#   zeta(omega) = a + beta / (1 + j omega / Omega),  beta = 2 heat_delayed,  a = heat_in_phase - heat_delayed,
# stable for every sign and size, because signs sit in beta and a, never in the pole. State w of variance O(1) (as in
# feedback): dw/dt = -Omega w + sqrt(Omega) X_out, zeta X_out / sqrt(kappa_abs) = (a X_out + beta sqrt(Omega) w) /
# sqrt(kappa_abs). Away from Omega (at rest above all: a + beta) the filter is an invention: it matters only for waves
# of low Q and for a wave that another one drives.
# The heat is fed by a field that has left the mode, so it commutes with what follows: all commutators of the modes
# hold (`commutator_residual`), w is a classical number, and the quantum covariance obeys the uncertainty relation.
#
# Weak coupling, E = g^2 chi(Omega) (1 + zeta), chi(omega) = 2 Delta / ((kappa / 2 + j omega)^2 + Delta^2):
#   optical damping 2 Im E, optical spring Re E   (zeta = 0: optical_damping_weak, optical_spring_weak),
# symmetrised force noise with u(W) = 1 / (kappa / 2 - i (Delta + W)), s = u(Omega) + conj(u(-Omega)), R = Re s = (A_- +
# A_+) / (2 g^2):
#   S = g^2 [R (1 + heat_in_phase) - heat_delayed Im s + |zeta|^2 / kappa_abs],
#   n_f = (Gamma (n_th + 1/2) + S) / (Gamma + Gamma_opt) - 1/2.
# zeta = 0 gives the rate equation. The last term is the noise of the absorption: kappa |zeta|^2 / (4 kappa_abs
# |heat_delayed|) quanta remain at Delta = -kappa / 2 however strong the light (kappa >> Omega, |zeta| >> 1).
# Onset: Gamma + Gamma_opt = 0. chi is odd in Delta: a wave that one side of the resonance damps, the other amplifies;
# which side is the sign of Im[chi (1 + zeta)].
#
# Steady oscillation of one wave: d omega_c = m + A cos(omega t). The light is linear in alpha, a tridiagonal system for
# its harmonics c_n exp(j n omega t), exact for every kappa / omega:
#   [kappa / 2 - i (Delta - m) + i n omega] c_n + (i A / 2) (c_{n-1} + c_{n+1}) = delta_n0 (drive),
# photons at omega: n_1 = 2 sum_n c_{n+1} conj(c_n) (phasor). Balance A = H(omega) n_1 with the linear response of the
# vibrations H (d omega_c per photon), first harmonic only. For omega << kappa this is the harmonic of a Lorentzian. The
# start is the growing eigenvalue; the amplitude is raised until the growth ends, which finds the first steady state
# that an oscillation from rest reaches (higher ones may exist, kappa < omega). Not seen: other waves that the modulated
# light would now amplify.
#
# Counter-propagating light (`counter_propagating`): pump alpha forwards, scattered light a_- backwards, both absorbed,
# heat pattern of the wave's own crests. The part that drives b is alpha (A_-^dag + A_3) / sqrt(kappa_abs), A_- the
# absorbed backward light and A_3 the vacuum of the light with three times the crests, without which the pattern would
# not be a real one:
#   db/dt = ... - i G [a_-^dag + Z (A_-^dag + A_3) / sqrt(kappa_abs)],  growth of <b^dag b> of the wave with the light
#   2 n g^2 Re[(1 + zeta) / (kappa / 2 - i (Delta - Omega))],
# of the one against it
#   -2 n g^2 Re[(1 + zeta) / (kappa / 2 + i (Delta + Omega))].
import math
from functools import cached_property
from typing import NamedTuple

import numpy as np

from ..core.model_check import STRICT
from .gaussian import (MARGINAL_FRACTION, GaussianSystem, LinearModel, NoiseInput, UnstableSystemError, nonnegative,
                       positive, thermal_input, total_kappa, unique_channels)
from .measures import symplectic_eigenvalues, symplectic_form
from .optomechanics import OPTICAL_MODE, MechanicalMode, sideband_rates

ABSORPTION_CHANNEL = 'absorption'
_TWO_PI = 2.0 * math.pi
_J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
_HARMONIC_TAIL = 1e-12        # last harmonic of the light / the largest: above it the series was cut too early
_AMPLITUDE_START = 1e-3       # first amplitude tried x max(kappa / 2, omega)
_AMPLITUDE_STOP = 1e5         # and the last
_AMPLITUDE_FACTOR = 1.5
_ROOT_STEPS = 60
_FOLLOW_STEPS = 400           # steps of the light amplitude at most, to tell waves apart


class Oscillation(NamedTuple):
    """Steady self-oscillation: amplitude (peak) and mean shift of the optical resonance [rad/s], angular frequency
    [rad/s], mean photon number. amplitude 0: the wave does not grow."""
    amplitude: float
    mean: float
    omega: float
    photons: float


def heat_number(heat_in_phase, heat_delayed) -> complex:
    """zeta in exp(+j omega t) (header) of the two real numbers; ValueError for one that is not finite."""
    value = complex(float(heat_in_phase), -float(heat_delayed))
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError(f'heat_in_phase {heat_in_phase!r} and heat_delayed {heat_delayed!r} must be finite')
    return value


def heat_filter(zeta) -> tuple:
    """(direct share a, share beta behind the pole at Omega) of zeta at Omega (header)."""
    return zeta.real + zeta.imag, -2.0 * zeta.imag


# ---- weak-coupling closed forms (rad/s) ----
def light_response(omega, kappa, detuning):
    """chi(omega) [s]: change of the photon number per photon and per rad/s that the resonance moves."""
    return 2.0 * detuning / ((0.5 * kappa + 1j * omega) ** 2 + detuning ** 2)


def heated_rates(g, kappa, detuning, omega_m, zeta=0.0) -> tuple:
    """(optical damping > 0 cools, optical spring) [rad/s] to first order in g^2, radiation pressure and heat."""
    shift = g * g * light_response(omega_m, kappa, detuning) * (1.0 + zeta)
    return 2.0 * shift.imag, shift.real


def heated_occupation(g, kappa, kappa_abs, detuning, omega_m, gamma_m, n_thermal, zeta=0.0) -> dict:
    """Weak-coupling occupation {'occupation', 'absorption' (its share from the randomness of the absorption), 'limit'
    (however strong the light; inf where it does not damp)}, inf without positive total damping."""
    damping, _ = heated_rates(g, kappa, detuning, omega_m, zeta)
    pair = 1.0 / complex(0.5 * kappa, -(detuning + omega_m)) + 1.0 / complex(0.5 * kappa, detuning - omega_m)
    absorption = g * g * abs(zeta) ** 2 / kappa_abs if zeta != 0.0 else 0.0
    noise = g * g * (pair.real * (1.0 + zeta.real) + zeta.imag * pair.imag) + absorption - 0.5 * damping
    total = gamma_m + damping
    return {'occupation': (gamma_m * n_thermal + noise) / total if total > 0.0 else math.inf,
            'absorption': absorption / total if total > 0.0 else math.inf,
            'limit': noise / damping if damping > 0.0 else math.inf}


def onset_photon_number(g0, kappa, detuning, omega_m, gamma_m, zeta=0.0) -> float:
    """Photons in the resonator at which the wave starts to oscillate by itself (first order; all rad/s); inf at a
    detuning that damps it."""
    growth = -heated_rates(g0, kappa, detuning, omega_m, zeta)[0]
    return gamma_m / growth if growth > 0.0 else math.inf


def signed_onset_photon_number(g0, kappa, omega_m, gamma_m, zeta=0.0) -> float:
    """onset_photon_number half a linewidth beside the resonance, where a slow wave needs the fewest photons: > 0 on
    the blue side (laser above the resonance), < 0 on the red side; inf without any effect of the light."""
    for sign in (1.0, -1.0):
        photons = onset_photon_number(g0, kappa, sign * 0.5 * kappa, omega_m, gamma_m, zeta)
        if math.isfinite(photons):
            return sign * photons
    return math.inf


def heat_gain(rate, photons, kappa, detuning, omega_m, zeta=0.0, with_light=True) -> float:
    """Growth rate [rad/s] of the quanta (first order, < 0: damped) of a wave that runs with the laser and turns its
    light around, or of one that runs against it: rate = vacuum scattering rate, `photons` of the laser."""
    strength = 2.0 * photons * rate * rate
    if with_light:
        return strength * ((1.0 + zeta) / complex(0.5 * kappa, -(detuning - omega_m))).real
    return -strength * ((1.0 + zeta) / complex(0.5 * kappa, detuning + omega_m)).real


# ---- steady oscillation ----
def light_harmonics(amplitude, mean, omega, kappa, detuning) -> tuple:
    """(n_1 / amplitude [s], n_0) of the light in a resonance that moves by mean + amplitude cos(omega t) [rad/s], per
    photon stored on resonance (header): n_1 the complex amplitude of the photon number at omega, n_0 its mean."""
    from scipy.linalg import solve_banded
    effective, half = detuning - mean, 0.5 * kappa
    if amplitude == 0.0:
        still = half * half / (half * half + effective * effective)
        return still * light_response(omega, kappa, effective), still
    # they fall off like those of a Lorentzian, or beyond the largest sideband amplitude / omega, whichever is first
    index = amplitude / omega
    count = 8 + math.ceil(min(40.0 / math.asinh(half / amplitude), index + 12.0 * index ** (1.0 / 3.0) + 24.0))
    orders = np.arange(-count, count + 1)
    bands = np.empty((3, orders.size), dtype=np.complex128)
    bands[0] = bands[2] = 0.5j * amplitude
    bands[1] = half - 1j * effective + 1j * omega * orders
    source = np.zeros(orders.size, dtype=np.complex128)
    source[count] = half
    fields = solve_banded((1, 1), bands, source, overwrite_ab=True, overwrite_b=True)
    size = np.abs(fields)
    if max(size[0], size[-1]) > _HARMONIC_TAIL * size.max():
        raise RuntimeError(f'the light in a resonance swinging by {amplitude:.4g} rad/s at {omega:.4g} rad/s needs '
                           f'more than {count} harmonics')
    return complex(2.0 * np.vdot(fields[:-1], fields[1:]) / amplitude), float(size @ size)


def _mean_shift(amplitude, omega, kappa, detuning, peak, static, photons) -> tuple:
    """(mean shift m [rad/s], first harmonic / amplitude, mean photons) with m = static (mean photons - photons)."""
    def light(mean):
        first, mean_photons = light_harmonics(amplitude, mean, omega, kappa, detuning)
        return peak * first, peak * mean_photons
    if static == 0.0:
        return 0.0, *light(0.0)
    mean, last, last_error = 0.0, None, None
    for _ in range(_ROOT_STEPS):
        first, mean_photons = light(mean)
        error = static * (mean_photons - photons) - mean
        if abs(error) <= 1e-12 * kappa:
            return mean, first, mean_photons
        slope = -1.0 if last is None or mean == last else (error - last_error) / (mean - last)
        last, last_error = mean, error
        mean -= error / (slope if slope < 0.0 else -1.0)
    raise RuntimeError(f'no steady mean shift of the resonance at an oscillation of {amplitude:.4g} rad/s')


def oscillation(response, kappa, detuning, photons, start, static=0.0) -> Oscillation:
    """Steady amplitude of the self-oscillation that grows from rest (header). response(omega): complex shift of the
    resonance [rad/s] per photon at omega in exp(+j omega t), radiation pressure and heat of all vibrations together,
    also at slightly complex omega; photons: in the resonator at rest, at `detuning` [rad/s] from the resonance at rest;
    start: the growing linear root omega (Im < 0) or an estimate of it; static: response to a lasting change of the
    photon number, 0 where it is unknown (the laser is then held at `detuning` from the mean resonance)."""
    peak = photons * (1.0 + (2.0 * detuning / kappa) ** 2)
    positive('photons', photons)

    def follow(amplitude, omega):
        """(root omega at this amplitude, mean shift, mean photons)."""
        def light(value):
            return _mean_shift(amplitude, value.real, kappa, detuning, peak, static, photons)

        mean, first, mean_photons = light(omega)
        last = omega * (1.0 + 1e-7)
        previous = 1.0 / response(last) - first
        for _ in range(_ROOT_STEPS):
            error = 1.0 / response(omega) - first
            if error == previous:
                break
            step = error * (omega - last) / (error - previous)
            last, previous, omega = omega, error, omega - step
            mean, first, mean_photons = light(omega)
            if abs(step) <= 1e-13 * abs(omega):
                break
        else:
            raise RuntimeError(f'the frequency of the self-oscillation did not settle at an amplitude of '
                               f'{amplitude:.4g} rad/s')
        if not abs(omega.real - start.real) < 0.5 * start.real:
            raise RuntimeError('the self-oscillation left its wave: light and vibration mix too strongly')
        return omega, mean, mean_photons

    def result(amplitude, found):
        return Oscillation(float(amplitude), float(found[1]), float(found[0].real), float(found[2]))

    start = complex(start)
    found = follow(0.0, start)
    if found[0].imag >= 0.0:
        return result(0.0, found)
    scale = max(0.5 * kappa, start.real)
    low, high, states = 0.0, _AMPLITUDE_START * scale, {0.0: found}
    while True:
        states[high] = follow(high, states[low][0])
        if states[high][0].imag >= 0.0:
            break
        low, high = high, _AMPLITUDE_FACTOR * high
        if high > _AMPLITUDE_STOP * scale:
            raise RuntimeError('no steady amplitude of the self-oscillation found: the light amplifies the wave at '
                               'every amplitude tried')
    from scipy.optimize import brentq
    near = states[low][0]
    amplitude = brentq(lambda value: follow(value, near)[0].imag, low, high, xtol=1e-9 * high, rtol=1e-9)
    return result(amplitude, follow(amplitude, near))


def vibration_response(modes, zetas):
    """H(omega) for `oscillation` of MechanicalModes, zetas per mode: the number at its own frequency (header: filter)
    or a function omega -> zeta, read at the real part of omega."""
    parts = []
    for mode, zeta in zip(modes, zetas, strict=True):
        if callable(zeta):
            law = (lambda omega, zeta=zeta: complex(zeta(omega.real)))
        else:
            direct, late = heat_filter(complex(zeta))
            law = (lambda omega, a=direct, beta=late, pole=mode.omega: a + beta / (1.0 + 1j * omega / pole))
        parts.append((mode.g0_angular, mode.omega, mode.gamma, law))

    def response(omega):
        omega = complex(omega)
        return sum(-2.0 * g0 * g0 * own * (1.0 + law(omega)) / (own * own - omega * omega + 1j * omega * gamma)
                   for g0, own, gamma, law in parts)
    return response


# ---- the linear system ----
class PhotothermalSystem:
    """Header. channels: DecayChannels (linewidths [Hz]) of the resonance, one of them named `absorption`; modes:
    MechanicalModes; heat {mode name: (heat_in_phase, heat_delayed)}, left-out modes feel radiation pressure alone;
    photons in the resonator, detuning [Hz] from the resonance as the light holds it. `growing` names what has no steady
    state; the covariance then raises UnstableSystemError."""

    def __init__(self, channels, modes, heat, photons, detuning, absorption=ABSORPTION_CHANNEL, model_check=STRICT):
        self.channels, self.modes = unique_channels(channels), tuple(modes)
        names = [mode.name for mode in self.modes]
        if not names or len(set(names)) != len(names) or not all(isinstance(m, MechanicalMode) for m in self.modes):
            raise ValueError(f'modes must be MechanicalModes with unique names, got {names}')
        if any(mode.linewidth_g0_angular for mode in self.modes):
            raise ValueError('heat of the absorbed light together with a linewidth that the motion changes '
                             '(linewidth_g0) is not modelled')
        self.kappa = total_kappa(self.channels)
        self.kappa_absorption = next((channel.kappa for channel in self.channels if channel.name == absorption), 0.0)
        self.absorption = absorption
        unknown = set(heat) - set(names)
        if unknown:
            raise ValueError(f'heat of unknown modes {sorted(unknown)}; modes: {names}')
        self.zeta = {name: heat_number(*heat.get(name, (0.0, 0.0))) for name in names}
        if any(self.zeta.values()) and not self.kappa_absorption > 0.0:
            raise ValueError(f"heat of the absorbed light needs a channel '{absorption}' with a linewidth > 0")
        self.photons, self.delta = nonnegative('photons', photons), _TWO_PI * float(detuning)
        if not math.isfinite(self.delta):
            raise ValueError(f'detuning must be finite, got {detuning!r}')
        self.couplings = {mode.name: mode.g0_angular * math.sqrt(self.photons) for mode in self.modes}
        self.system = self._light_and_motion()
        self.model = self._heated(self.system.model(), model_check)

    def _light_and_motion(self) -> GaussianSystem:
        system = GaussianSystem((OPTICAL_MODE, *(mode.name for mode in self.modes)))
        system.add_frequency(OPTICAL_MODE, -self.delta)
        for channel in self.channels:
            system.add_port(channel.name, OPTICAL_MODE, channel.kappa, channel.input_covariance)
        for mode in self.modes:
            system.add_frequency(mode.name, mode.omega)
            system.add_position_coupling(OPTICAL_MODE, mode.name, self.couplings[mode.name])
            if mode.bath == 'brownian':
                system.add_brownian_bath(mode.bath_name, mode.name, mode.gamma, mode.n_thermal, mode.omega)
            else:
                system.add_port(mode.bath_name, mode.name, mode.gamma, thermal_input(mode.n_thermal))
        return system

    def _heat_columns(self) -> tuple:
        """((N,) entry of X_out into the drift, (n, n_filters) of the filter states into the modes, their poles)."""
        heated = [mode for mode in self.modes if self.zeta[mode.name] != 0.0]
        size = self.system.dimension
        entry, back = np.zeros(size + len(heated)), np.zeros((size, len(heated)))
        for column, mode in enumerate(heated):
            direct, late = heat_filter(self.zeta[mode.name])
            force = -2.0 * self.couplings[mode.name] / math.sqrt(self.kappa_absorption)
            slot = 2 * self.system.index(mode.name) + 1
            entry[slot], entry[size + column] = force * direct, math.sqrt(mode.omega)
            back[slot, column] = force * late * math.sqrt(mode.omega)
        return entry, back, np.array([mode.omega for mode in heated])

    def _heated(self, bare, model_check) -> LinearModel:
        """`bare` with one filter state per heated mode, fed by the amplitude that leaves by the absorption channel."""
        bare.model_check = model_check
        entry, back, poles = self._heat_columns()
        if not poles.size:
            return bare
        n, filters = bare.dimension, poles.size
        rows, index = bare.outputs[self.absorption]
        drift = np.zeros((n + filters, n + filters))
        drift[:n, :n], drift[:n, n:], drift[n:, n:] = bare.drift, back, -np.diag(poles)
        drift[:, :n] += np.outer(entry, rows[0])
        inputs = []
        for position, item in enumerate(bare.inputs):
            columns = np.vstack([item.columns, np.zeros((filters, item.size))])
            if position == index:
                columns[:, 0] += entry
            inputs.append(NoiseInput(item.name, columns, item.covariance, item.commutator, item.ohmic_frequency))
        # the light that left by the absorption is used up: no output of it
        outputs = {name: (np.hstack([output, np.zeros((2, filters))]), position)
                   for name, (output, position) in bare.outputs.items() if name != self.absorption}
        return LinearModel(drift, inputs, outputs, bare.mode_names, bare.n_quantum, model_check)

    def _mode(self, name) -> MechanicalMode:
        mode = next((mode for mode in self.modes if mode.name == name), None)
        if mode is None:
            raise ValueError(f'unknown mechanical mode {name!r}; modes: {[mode.name for mode in self.modes]}')
        return mode

    # -- frequencies and damping --
    def _follow(self, model) -> tuple:
        """({mode: its eigenvalue}, the other eigenvalues of Im >= 0), each mode followed from its eigenvalue without
        light while the amplitude of the light rises to the one here. Which wave is which stays a convention where two
        of them have met."""
        from scipy.optimize import linear_sum_assignment
        own = np.array([mode.omega for mode in self.modes])
        shifts = [abs(complex(*heated_rates(self.couplings[mode.name], self.kappa, self.delta, mode.omega,
                                            zeta if model is self.model else 0.0)))
                  for mode, zeta in zip(self.modes, self.zeta.values())]
        gaps = [own.min(), float(np.hypot(own - abs(self.delta), 0.5 * self.kappa).min())]
        gaps += list(np.diff(np.sort(own))) if len(own) > 1 else []
        steps = min(_FOLLOW_STEPS, 1 + math.ceil(8.0 * max(shifts) / max(min(gaps), 1e-3 * own.min())))
        dark, n = np.array(model.drift), self.system.dimension     # everything between light, heat and motion is ~ g
        dark[2:n, :2] = dark[:2, 2:n] = dark[2:n, n:] = 0.0
        found = np.array([complex(-0.5 * mode.gamma, mode.bare_eigenfrequency) for mode in self.modes])
        for step in range(1, steps + 1):
            values = np.linalg.eigvals(model.drift if step == steps else dark + step / steps * (model.drift - dark))
            values = values[values.imag >= 0.0]
            _, chosen = linear_sum_assignment(np.abs(found[:, None] - values[None, :]))
            found = values[chosen]
        return {mode.name: complex(value) for mode, value in zip(self.modes, found)}, np.delete(values, chosen)

    @cached_property
    def eigenvalues(self) -> dict:
        """{mode: eigenvalue [rad/s]}: -2 Re = energy damping rate with the light (< 0: grows), Im = angular
        frequency."""
        return self._assigned[0]

    @cached_property
    def _assigned(self):
        return self._follow(self.model)

    @cached_property
    def _limit(self) -> float:
        """Real part from which on an eigenvalue counts as growing (LinearModel.check_stable)."""
        return -MARGINAL_FRACTION * float(np.max(np.abs(self.model.eigenvalues())))

    @cached_property
    def growing(self) -> tuple:
        """Names of the modes without a steady state of rest."""
        return tuple(name for name, value in self.eigenvalues.items() if value.real >= self._limit)

    @cached_property
    def lost(self) -> bool:
        """Something else than a vibration grows (the light or a heat state: a jump, no oscillation of a wave)."""
        return bool(np.any(self._assigned[1].real >= self._limit))

    # -- occupations --
    @cached_property
    def covariance(self):
        """Steady covariance of the modes, then of the heat states; UnstableSystemError when something grows."""
        return self.model.steady_covariance()

    @cached_property
    def _thermal(self):
        """The part of the baths' excess n_th in it."""
        return self.model.steady_covariance({mode.bath_name: mode.bath_parts()[0] for mode in self.modes})

    @cached_property
    def _random_heat(self):
        """The part of the shot noise of the absorbed flux, by itself."""
        entry = self._heat_columns()[0]
        if not entry.any():
            return np.zeros_like(self.covariance)
        noise = NoiseInput('heat', entry[:, None], np.array([[0.5]]), np.zeros((1, 1)))
        return LinearModel(self.model.drift, [noise], {}, self.model.mode_names, self.model.n_quantum,
                           self.model.model_check).steady_covariance()

    def uncertainty_margin(self) -> float:
        """Least symplectic eigenvalue - 1/2 of the modes (>= 0 for a physical state)."""
        n = self.model.n_quantum
        return float(symplectic_eigenvalues(self.covariance[:n, :n])[0]) - 0.5

    def commutator_residual(self) -> float:
        """GaussianSystem.commutator_residual with the heat: the modes keep their commutators, the heat states commute
        with everything. Brownian baths left out."""
        n, size = self.model.n_quantum, self.model.dimension
        form = np.zeros((size, size))
        form[:n, :n] = symplectic_form(n // 2)
        drift = self.model.drift.copy()
        for mode in self.modes:
            if mode.bath == 'brownian':
                slot = 2 * self.system.index(mode.name) + 1
                drift[slot, slot] += mode.gamma
        total, scale = drift @ form + form @ drift.T, float(np.max(np.abs(drift)))
        for item in self.model.inputs:
            if np.any(item.commutator):
                total += item.columns @ item.commutator @ item.columns.T
                scale = max(scale, float(np.max(np.abs(item.columns))) ** 2)
        return float(np.max(np.abs(total))) / scale

    def occupations(self, name) -> dict:
        """{'occupation', 'thermal', 'radiation', 'absorption'} of a mode, the first the sum of the others: 'thermal'
        the excess n_th of all baths, 'absorption' the randomness of the single absorption events (|zeta|^2 / kappa_abs
        of the header), 'radiation' the rest: noise of the light in the resonator, its interference with the absorbed
        one (so it may be < 0) and the zero-point share of the baths, minus 1/2."""
        slot = 2 * self.system.index(self._mode(name).name)

        def quanta(covariance):
            return 0.5 * float(covariance[slot, slot] + covariance[slot + 1, slot + 1])
        total = quanta(self.covariance) - 0.5
        thermal = quanta(self._thermal)
        absorption = quanta(self._random_heat)
        return {'occupation': total, 'thermal': thermal, 'radiation': total - thermal - absorption,
                'absorption': absorption}

    # -- results --
    @cached_property
    def _without_heat(self) -> dict:
        return self._follow(self.system.model())[0]

    def oscillation(self, static=0.0) -> Oscillation:
        """Steady oscillation of the one growing mode (static as in the function `oscillation`); UnstableSystemError
        when several grow or something else does."""
        if len(self.growing) != 1 or self.lost:
            raise UnstableSystemError(f'the balance of one oscillating wave does not hold: growing {self.growing}'
                                      + (' and the light or the heat by themselves' if self.lost else ''))
        value = self.eigenvalues[self.growing[0]]
        if not value.imag > 0.0:
            raise UnstableSystemError(f"'{self.growing[0]}' grows without oscillating (a jump)")
        response = vibration_response(self.modes, [self.zeta[mode.name] for mode in self.modes])
        return oscillation(response, self.kappa, self.delta, self.photons, complex(value.imag, -value.real), static)

    def mode_results(self, name) -> dict:
        """Numbers of one mode under the names of OptomechanicalSystem.mode_results, rates and shifts in Hz (angular /
        2 pi), for radiation pressure and heat together; 'heat_damping' and 'heat_spring': what the heat adds to
        'optical_damping_exact' and 'optical_spring_exact'; 'backaction_occupation_weak': however strong the light; the
        occupations with 'occupation_thermal', 'occupation_backaction' (all but thermal) and
        'absorption_noise_occupation' (a part of the last), nan while something grows; 'anti_stokes_rate', 'stokes_rate'
        of radiation pressure alone."""
        mode = self._mode(name)
        g, zeta, value = self.couplings[name], self.zeta[name], self.eigenvalues[name]
        bare = self._without_heat[name]
        damping, spring = heated_rates(g, self.kappa, self.delta, mode.omega, zeta)
        weak = heated_occupation(g, self.kappa, self.kappa_absorption, self.delta, mode.omega, mode.gamma,
                                 mode.n_thermal, zeta)
        cooling, heating = sideband_rates(g, self.kappa, self.delta, mode.omega)
        cooperativity = 4.0 * g * g / (self.kappa * mode.gamma)
        parts = (dict.fromkeys(('occupation', 'thermal', 'absorption'), math.nan) if self.growing or self.lost
                 else self.occupations(name))
        return {
            'g': g / _TWO_PI, 'optical_damping': damping / _TWO_PI,
            'optical_damping_exact': (-2.0 * value.real - mode.gamma) / _TWO_PI,
            'optical_spring': spring / _TWO_PI,
            'optical_spring_exact': (value.imag - mode.bare_eigenfrequency) / _TWO_PI, 'cooperativity': cooperativity,
            'quantum_cooperativity': cooperativity / mode.n_thermal if mode.n_thermal > 0.0 else math.inf,
            'occupation': parts['occupation'], 'occupation_weak': weak['occupation'],
            'backaction_occupation_weak': weak['limit'], 'occupation_thermal': parts['thermal'],
            'occupation_backaction': parts['occupation'] - parts['thermal'], 'anti_stokes_rate': cooling / _TWO_PI,
            'stokes_rate': heating / _TWO_PI, 'heat_damping': -2.0 * (value.real - bare.real) / _TWO_PI,
            'heat_spring': (value.imag - bare.imag) / _TWO_PI, 'absorption_noise_occupation': parts['absorption']}
