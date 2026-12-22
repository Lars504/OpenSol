"""Lumped single-mode rate equations of a LaserDiode: light-current curve, small-signal response, noise and the
transient under a current waveform (host numpy; the time loop is numba when it is installed).

With G = Gamma v_g g(N) / (1 + epsilon S), L = 1 / tau_p and the terms of the diode module:
    dN/dt   = eta_i I / (q V) - R(N) - G S / Gamma + F_N
    dS/dt   = (G - L) S + Gamma beta R_rad(N) + F_S
    dphi/dt = alpha_H / 2 (Gamma v_g g(N) - L) + F_phi        field sqrt(S) exp(j phi), exp(+j omega t)
    P       = h nu v_g alpha_m S V / Gamma, split over the facets by left_share.
The reference frequency (phi constant) is that of the mode at N_th; the uncompressed gain in dphi/dt makes gain
compression a static blue shift alpha_H epsilon S / (4 pi tau_p) (adiabatic chirp).

Steady state: S(N) is the positive root of L epsilon S^2 + (L - G_0 - epsilon s) S - s = 0 (G_0 uncompressed, s = Gamma
beta R_rad), and N the root of the increasing R - beta R_rad + S(N) L / Gamma - pump.

Small signal, x = (N, S): dx/dt = J x + (pump, 0) gives S(f) / S(0) = w_r^2 / (w_r^2 - w^2 + j w gamma) with w_r^2 =
det J, gamma = -tr J, and |S(f) / S(0)|^2 = 1/2 at w^2 = p + sqrt(p^2 + w_r^4), p = w_r^2 - gamma^2 / 2.

Noise: spontaneous emission adds complex Gaussian kicks with <|dE|^2> = Gamma beta R_rad dt to the field (E^2 = S),
which itself makes the mean s of the photon equation; the carriers pay for the photons gained or lost by interference,
and pump and recombination add shot noise (pump + R) dt / V to N. Hence D_SS = 2 S s, D_NS = -D_SS / Gamma,
D_NN = D_SS / Gamma^2 + (pump + R) / V, and s / (2 S) for the phase; without compression the linewidth is
s / (4 pi S) (1 + alpha_H^2) (Schawlow-Townes-Henry). The light is classical: a detector adds its own shot noise."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT
from .diode import LaserDiode, RateTable, bisect_increasing, positive
from .waveform import LightCurrent, OpticalWaveform

_STEP_RATE = 0.2                     # RK4 step x fastest rate (stable to 2.8: room for spikes of the photon density)
_NORMALS = 2 ** 20                   # random numbers drawn at once
_DENSITY_MARGIN = 1.2                # table end over the largest steady density


@dataclass(frozen=True)
class LumpedState:
    """State of the rate equations at time [s]: densities [1/m^3], phase [rad]."""
    density: float
    photon_density: float
    phase: float = 0.0
    time: float = 0.0


@dataclass(frozen=True, eq=False)
class LumpedTransient:
    """Transient at the times of the current samples; arrays (n,)."""
    times: np.ndarray
    currents: np.ndarray
    density: np.ndarray
    photon_density: np.ndarray
    left: OpticalWaveform            # out of the facet at z = 0
    right: OpticalWaveform           # out of the facet at z = length
    state: LumpedState               # at the last sample: `state` of a following transient


@dataclass(frozen=True, eq=False)
class SmallSignal:
    """Linearisation at one bias current. Frequencies [Hz], noise spectra one-sided."""
    current: float
    density: float
    photon_density: float
    matrix: np.ndarray               # J of (N, S) [1/s]
    diffusion: np.ndarray            # D of (N, S) [1/(m^6 s)]
    phase_diffusion: float           # of the kicks on the phase [rad^2/s]
    frequency_slope: float           # d(dphi/dt) / dN [m^3/s]
    linewidth_enhancement: float

    @property
    def damping(self):
        """gamma [1/s]."""
        return -float(np.trace(self.matrix))

    @property
    def relaxation_frequency(self):
        """w_r / (2 pi) [Hz]."""
        return math.sqrt(float(np.linalg.det(self.matrix))) / (2.0 * math.pi)

    @property
    def bandwidth(self):
        """Frequency [Hz] where the detected signal power has fallen by half (3 dB electrical)."""
        square = (2.0 * math.pi * self.relaxation_frequency) ** 2
        middle = square - 0.5 * self.damping ** 2
        return math.sqrt(middle + math.hypot(middle, square)) / (2.0 * math.pi)

    def response(self, frequencies):
        """Complex modulation response of the output power, 1 at zero frequency."""
        omega = 2.0 * math.pi * np.asarray(frequencies, dtype=np.float64)
        square = (2.0 * math.pi * self.relaxation_frequency) ** 2
        return square / (square - omega ** 2 + 1j * omega * self.damping)

    def _resolvent(self, frequencies):
        omega = 2.0 * math.pi * np.asarray(frequencies, dtype=np.float64)
        return np.linalg.inv(1j * omega[..., None, None] * np.eye(2) - self.matrix)

    def _spectrum(self, row):
        return np.einsum('...i,ij,...j->...', row, self.diffusion, row.conj()).real

    def rin(self, frequencies):
        """Relative intensity noise [1/Hz], without the shot noise 2 h nu / P of its detection."""
        return 2.0 * self._spectrum(self._resolvent(frequencies)[..., 1, :]) / self.photon_density ** 2

    def frequency_noise(self, frequencies):
        """Spectral density of the instantaneous frequency [Hz^2/Hz]."""
        carriers = self.frequency_slope * self._resolvent(frequencies)[..., 0, :]
        return 2.0 * (self._spectrum(carriers) + self.phase_diffusion) / (2.0 * math.pi) ** 2

    @property
    def linewidth(self):
        """Lorentzian linewidth [Hz]: pi x the frequency noise at zero frequency."""
        return math.pi * float(self.frequency_noise(0.0))

    @property
    def schawlow_townes_linewidth(self):
        """s / (4 pi S) (1 + alpha_H^2) [Hz]: the linewidth without compression."""
        return self.phase_diffusion / (2.0 * math.pi) * (1.0 + self.linewidth_enhancement ** 2)

    @property
    def intensity_variance(self):
        """<dS^2> / S^2: the integral of rin (J X + X J^T + D = 0)."""
        one = np.eye(2)
        covariance = np.linalg.solve(np.kron(self.matrix, one) + np.kron(one, self.matrix), -self.diffusion.ravel())
        return float(covariance[3]) / self.photon_density ** 2


# ---- time loop ----
def _integrate(table, spacing, pump, step, substeps, constants, normals, state, out):
    """RK4 steps from pump sample to pump sample (linear between them), `substeps` each; out[k] = (N, S, phi) at sample
    k + 1, state (3,) updated. constants: Gamma, v_g, L, epsilon, Gamma beta, alpha_H / 2, 1 / V. normals (intervals,
    substeps, 3), or empty: the mean of the spontaneous emission. Returns the interval where N left the table, or -1."""
    confinement, velocity, loss = constants[0], constants[1], constants[2]
    compression, spontaneous = constants[3], constants[4]
    half_alpha, inverse_volume = constants[5], constants[6]
    noisy = normals.shape[0] > 0
    steady = 0.0 if noisy else spontaneous
    cells = table.shape[0]
    density, photons, phase = state[0], state[1], state[2]
    for k in range(out.shape[0]):
        for m in range(substeps):
            slope_n, slope_s = 0.0, 0.0
            sum_n, sum_s, sum_phase = 0.0, 0.0, 0.0
            recombined, radiative, pumped = 0.0, 0.0, 0.0
            for stage in range(4):
                ahead = 0.0 if stage == 0 else (1.0 if stage == 3 else 0.5)
                weight = 1.0 / 6.0 if (stage == 0 or stage == 3) else 1.0 / 3.0
                n = density + ahead * step * slope_n
                s = photons + ahead * step * slope_s
                position = n / spacing
                if not position < cells:
                    return k
                i = max(int(position), 0)
                u = position - i
                gain = table[i, 0, 0] + u * (table[i, 0, 1] + u * (table[i, 0, 2] + u * table[i, 0, 3]))
                recombined = table[i, 1, 0] + u * (table[i, 1, 1] + u * (table[i, 1, 2] + u * table[i, 1, 3]))
                radiative = table[i, 2, 0] + u * (table[i, 2, 1] + u * (table[i, 2, 2] + u * table[i, 2, 3]))
                pumped = pump[k] + (pump[k + 1] - pump[k]) * (m + ahead) / substeps
                growth = velocity * gain / (1.0 + compression * s)
                slope_n = pumped - recombined - growth * s
                slope_s = (confinement * growth - loss) * s + steady * radiative
                sum_n += weight * slope_n
                sum_s += weight * slope_s
                sum_phase += weight * half_alpha * (confinement * velocity * gain - loss)
            density += step * sum_n
            photons = max(photons + step * sum_s, 0.0)
            phase += step * sum_phase
            if noisy:
                emitted = max(spontaneous * radiative * step, 0.0)
                amplitude = math.sqrt(0.5 * emitted)
                x = math.sqrt(photons) + amplitude * normals[k, m, 0]
                y = amplitude * normals[k, m, 1]
                added = x * x + y * y - photons
                photons += added
                phase += math.atan2(y, x)
                density += ((emitted - added) / confinement
                            + math.sqrt(max(pumped + recombined, 0.0) * step * inverse_volume) * normals[k, m, 2])
        out[k, 0], out[k, 1], out[k, 2] = density, photons, phase
    state[0], state[1], state[2] = density, photons, phase
    return -1


def _integrate_numba(numba):
    return numba.njit(cache=True)(_integrate)


# ---- model ----
class LumpedLaser:
    """Rate equations of a LaserDiode with two reflecting facets, or with resonator_loss (module header)."""

    def __init__(self, diode: LaserDiode, model_check=SCRIPT_STRICT):
        self.diode = diode
        self._model_check = model_check
        self._loss = 1.0 / diode.photon_lifetime                                              # 1 / tau_p [1/s]
        self._power = (diode.photon_energy * diode.group_velocity * diode.mirror_loss * diode.active_volume
                       / diode.confinement)                                                   # P / S [W m^3]
        self._spontaneous = diode.confinement * diode.spontaneous_factor                      # Gamma beta

    @property
    def threshold_current(self):
        """[A]"""
        return self.diode.threshold_current

    @property
    def slope_efficiency(self):
        """(left, right) dP / dI [W/A] above threshold without compression: eta_i (h nu / q) alpha_m / (alpha_m +
        alpha_i) times the facet's share."""
        diode = self.diode
        total = self._power * diode.confinement * diode.photon_lifetime / diode.current(1.0)
        return total * diode.left_share, total * (1.0 - diode.left_share)

    # ---- steady state ----
    def _photons(self, density):
        """Steady S(N) of the photon equation (inf where the gain exceeds the loss without compression)."""
        diode, loss = self.diode, self._loss
        source = self._spontaneous * diode.recombination.radiative_rate(density)
        square = loss * diode.compression
        linear = (loss - diode.confinement * diode.group_velocity * diode.gain.gain(density)
                  - diode.compression * source)
        root = np.sqrt(linear ** 2 + 4.0 * square * source)
        with np.errstate(divide='ignore', invalid='ignore'):
            falling = 2.0 * source / (linear + root)
            rising = (root - linear) / (2.0 * square) if square > 0.0 else np.inf
        return np.where(linear > 0.0, falling, np.where(source > 0.0, rising, 0.0))

    def light_current(self, currents) -> LightCurrent:
        """Steady states at currents >= 0 [A] (n,)."""
        currents = np.atleast_1d(np.asarray(currents, dtype=np.float64))
        diode, rates = self.diode, self.diode.recombination
        pump = diode.pump_density(currents)
        high = np.minimum(diode.largest_density(pump) * (1.0 + 1e-12), diode.max_density)     # past its round-off
        if diode.compression == 0.0:
            high = np.minimum(high, diode.threshold_density)

        def net(density):
            return rates.rate(density) - diode.spontaneous_factor * rates.radiative_rate(density) - pump

        density = bisect_increasing(
            lambda density: net(density) + self._photons(density) * self._loss / diode.confinement,
            np.zeros_like(high), high,
            f'no steady state at {np.max(currents):.4g} A below the largest density {diode.max_density:.4g} 1/m^3 of '
            'the gain and recombination tables: extend them')
        # well conditioned on both sides of threshold: the photon equation below it, the carrier balance above
        clamped = (diode.confinement * diode.group_velocity * diode.gain.gain(density) > 0.9 * self._loss)
        photons = np.where(clamped, -net(density) * diode.confinement / self._loss, 0.0)
        photons[~clamped] = self._photons(density)[~clamped]
        power = self._power * photons
        shift = self._half_alpha * (diode.confinement * diode.group_velocity * diode.gain.gain(density) - self._loss)
        return LightCurrent(currents=currents, left_power=diode.left_share * power,
                            right_power=(1.0 - diode.left_share) * power, density=density, photon_density=photons,
                            frequency_shift=shift / (2.0 * math.pi))

    @property
    def _half_alpha(self):
        return 0.5 * self.diode.linewidth_enhancement

    # ---- small signal ----
    def _matrix(self, density, photons):
        diode = self.diode
        velocity, confinement = diode.group_velocity, diode.confinement
        compressed = 1.0 / (1.0 + diode.compression * photons)
        by_density = velocity * float(diode.gain.differential(density)) * compressed * photons
        by_photons = velocity * float(diode.gain.gain(density)) * compressed ** 2
        return np.array([
            [-float(diode.recombination.slope(density)) - by_density, -by_photons],
            [confinement * by_density + self._spontaneous * float(diode.recombination.radiative_slope(density)),
             confinement * by_photons - self._loss]])

    def small_signal(self, current) -> SmallSignal:
        """Linearisation at a bias current [A] above threshold."""
        diode = self.diode
        current = positive('current', current, 'A')
        if current <= diode.threshold_current:
            self._model_check.refuse(
                f'small_signal: {current:.4g} A lies below the threshold current {diode.threshold_current:.4g} A',
                'the modulation response holds, but the light is mostly spontaneous emission, so noise and linewidth '
                'of a small fluctuation around a mean field are meaningless')
        point = self.light_current(current)
        density, photons = float(point.density[0]), float(point.photon_density[0])
        rates = diode.recombination
        source = self._spontaneous * float(rates.radiative_rate(density))
        beating = 2.0 * photons * source
        shot = (float(diode.pump_density(current)) + float(rates.rate(density))) / diode.active_volume
        confinement = diode.confinement
        return SmallSignal(
            current=current, density=density, photon_density=photons, matrix=self._matrix(density, photons),
            diffusion=np.array([[beating / confinement ** 2 + shot, -beating / confinement],
                                [-beating / confinement, beating]]),
            phase_diffusion=0.5 * source / photons,
            frequency_slope=self._half_alpha * confinement * diode.group_velocity
            * float(diode.gain.differential(density)),
            linewidth_enhancement=diode.linewidth_enhancement)

    # ---- transient ----
    def state(self, current, time=0.0) -> LumpedState:
        """The steady state at a current [A], as the start of a transient."""
        point = self.light_current(float(current))
        return LumpedState(float(point.density[0]), float(point.photon_density[0]), 0.0, float(time))

    def transient(self, currents, time_step, state=None, noise=False, seed=0) -> LumpedTransient:
        """Transient under currents (n,) [A] sampled every time_step [s], linear between the samples, from `state`
        (default: the steady state at currents[0]); the result holds the same n samples. noise: Langevin noise from
        numpy's default_rng(seed). The sub-steps resolve the photon lifetime; the caller resolves the drive and, for
        `frequency_shift` of the envelopes, the chirp."""
        from ..core.kernels import host_twin
        diode = self.diode
        currents = np.array(currents, dtype=np.float64)
        if currents.ndim != 1 or currents.size < 2:
            raise ValueError(f'transient needs a 1D array of at least 2 current samples, got shape {currents.shape}')
        time_step = positive('time_step', time_step, 's')
        pump = diode.pump_density(currents)
        if state is None:
            state = self.state(currents[0])
        values = np.array([state.density, state.photon_density, state.phase], dtype=np.float64)
        if not (np.all(np.isfinite(values)) and values[0] >= 0.0 and values[1] >= 0.0):
            raise ValueError(f'transient needs a finite state with densities >= 0, got {state!r}')
        table = RateTable(diode, _DENSITY_MARGIN * max(float(np.max(diode.largest_density(pump))), state.density,
                                                       diode.gain.transparency_density))
        peak = self.light_current(np.max(currents))
        matrix = self._matrix(float(peak.density[0]), max(float(peak.photon_density[0]), state.photon_density))
        substeps = int(math.ceil(time_step * (self._loss - matrix[0, 0]) / _STEP_RATE))
        step = time_step / substeps
        constants = np.array([diode.confinement, diode.group_velocity, self._loss, diode.compression,
                              self._spontaneous, self._half_alpha, 1.0 / diode.active_volume])
        integrate = host_twin('laser.rate_equations', _integrate, _integrate_numba)
        generator = np.random.default_rng(seed) if noise else None
        out = np.empty((currents.size, 3))
        out[0] = values
        intervals = currents.size - 1
        chunk = max(_NORMALS // (3 * substeps), 1) if noise else intervals
        for begin in range(0, intervals, chunk):
            count = min(chunk, intervals - begin)
            normals = generator.standard_normal((count, substeps, 3)) if noise else np.zeros((0, 0, 0))
            failed = integrate(table.coefficients, table.spacing, pump[begin:begin + count + 1], step, substeps,
                               constants, normals, values, out[begin + 1:begin + 1 + count])
            if failed >= 0:
                raise table.out_of_range(state.time + (begin + int(failed)) * time_step)
        if not np.all(np.isfinite(out)):
            raise RuntimeError('non-finite transient: the drive changes too fast for the time step')
        field = np.sqrt(self._power * out[:, 1]) * np.exp(1j * out[:, 2])
        left, right = (OpticalWaveform(math.sqrt(share) * field, time_step, diode.reference_frequency, state.time)
                       for share in (diode.left_share, 1.0 - diode.left_share))
        times = state.time + time_step * np.arange(currents.size)
        return LumpedTransient(times=times, currents=currents, density=out[:, 0], photon_density=out[:, 1], left=left,
                               right=right, state=LumpedState(float(values[0]), float(values[1]), float(values[2]),
                                                              float(times[-1])))
