"""Travelling-wave model of a LaserDiode along its length: forward and backward envelopes and the carrier density in
cells, for Fabry-Perot and distributed-feedback lasers, injected light and semiconductor optical amplifiers (host numpy;
the time loop is numba when it is installed).

Field Re{(F e^(-j b z) + B e^(+j b z)) e^(j 2 pi f_ref t)}, |F|^2 and |B|^2 in W, b the Bragg wavenumber of the grating
(without one: the guide's wavenumber at f_ref):
    (d/dt / v_g + d/dz) F = c F - j kappa B + noise,     (d/dt / v_g - d/dz) B = c B - j kappa F + noise,
    c = (Gamma g - alpha_i) / 2 + j alpha_H / 2 (Gamma g(N) - reference_gain) - j detuning,
    g = g(N) / (1 + epsilon S),  S = Gamma (|F|^2 + |B|^2) / (h nu v_g x active area),
    dN/dt = eta_i I w(z) / (q V) - R(N) - Gamma g (|F|^2 + |B|^2) / (h nu x active area).
Facets: r = sqrt(R) e^(j phase) inside, -conj(r) outside, sqrt(1 - R) through. A phase shift phi of the grating delays
both waves by phi where they cross it (quarter-wave shift: pi / 2).

Scheme: dz = L / cells = v_g dt, so the waves move by exactly one cell per step, without numerical dispersion. In a cell
gain, loss, phase and coupling act by their exact exponential (coupling: a rotation by kappa dz, which keeps |F|^2 +
|B|^2); second order in dz with coupling, exact for the threshold and mode spacing of a Fabry-Perot cavity. The gain
uses N extrapolated to the middle of the step, and the carriers lose exactly the photons the gain adds, so photons and
carriers balance to round-off (`photon_balance`).

Gain bandwidth (full width at half maximum of the gain, centred on f_ref): the medium answers with p_n = a p_(n-1) +
(1 - a) F_n, a = 1 / (1 + 2 sin(pi bandwidth dt / 2)), and F gains (e^(Gamma g dz / 2) - 1) p instead of (...) F. Its
response has |H| <= 1 and Re H > 0, so it never amplifies more than the centre and never turns absorption into gain;
the matching index change slightly raises the group delay. Without it every longitudinal mode up to 1 / (2 dt) sees the
same gain and nothing selects between the modes of a Fabry-Perot laser.

Spontaneous emission: complex Gaussian noise of <|dF|^2> = h nu beta R_rad(N) V per cell, step and direction, that is
beta R_rad V photons per second into each longitudinal mode, whatever the number of cells. It is white: total powers
below threshold include all modes up to 1 / (2 dt). Neither shot noise of the carriers (lumped model) nor the grating of
standing-wave hole burning is included; one carrier density and temperature per cell, no diffusion along z."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT
from .diode import LaserDiode, RateTable, bisect_increasing, in_range, positive
from .waveform import LightCurrent, OpticalWaveform

_NORMALS = 2 ** 20                   # random numbers drawn at once
_DENSITY_MARGIN = 1.2                # table end over the largest steady density
_LARGEST_ROTATION = 0.2              # kappa dz above which the grating is refused (error of kappa: (kappa dz)^2 / 6)
_POSITION = 1e-6                     # phase shifts must lie on a cell edge within this share of a cell
_DARK = 1e-100                       # [W] cell power taken as zero (no denormal numbers)
_DRIFT = 0.1                         # change of the power between the halves of an average that gives a warning


# ---- description ----
@dataclass(frozen=True)
class Grating:
    """Index grating: coupling kappa and detuning [1/m] (a number or one value per cell; detuning: wavenumber of the
    guide at the reference frequency minus the Bragg wavenumber), phase_shifts: (position [m], shift [rad]) pairs, on
    cell edges."""
    coupling: object
    detuning: object = 0.0
    phase_shifts: tuple = ()


@dataclass(frozen=True, eq=False)
class WaveState:
    """Everything the next step needs, per cell: density [1/m^3] and its last increment, the waves and the filtered
    waves of the gain [sqrt(W)]; time [s]."""
    density: np.ndarray
    forward: np.ndarray
    backward: np.ndarray
    forward_memory: np.ndarray
    backward_memory: np.ndarray
    increment: np.ndarray
    time: float = 0.0


@dataclass(frozen=True, eq=False)
class WaveTransient:
    """Output of a run, one sample per `every` steps: envelopes and powers are means over these steps (the envelope mean
    is a low-pass filter: |envelope|^2 < power where the light holds frequencies near 1 / time_step)."""
    left: OpticalWaveform            # leaving at z = 0 (with the reflection of injected light)
    right: OpticalWaveform           # leaving at z = length
    left_power: np.ndarray           # [W]
    right_power: np.ndarray          # [W]
    density: np.ndarray              # mean over the length [1/m^3]
    state: WaveState                 # at the end: `state` of a following run
    photon_balance: dict             # photon numbers of the run and their relative residual 'error'

    @property
    def times(self):
        return self.left.times


def quarter_wave_mirror_loss(coupling, length) -> float:
    """Threshold mirror loss [1/m] (power) of a grating of coupling kappa [1/m] over `length` with a quarter-wave shift
    in its centre and no facet reflections: 4 x / L with sqrt(k^2 + x^2) coth(sqrt(k^2 + x^2)) = k + x, k = kappa L / 2.
    For LaserDiode.resonator_loss, with resonator_left_share 0.5."""
    half = 0.5 * positive('coupling', coupling, '1/m') * positive('length', length, 'm')

    def excess(x):
        root = np.hypot(half, x)
        return half + x - root / np.tanh(root)

    high = 1.0
    while excess(high) <= 0.0:
        high *= 2.0
    return 4.0 * float(bisect_increasing(excess, 0.0, high, 'no threshold found')) / float(length)


# ---- time loop ----
# arguments of both forms: table, spacing (RateTable); pump (steps,) [1/(s m^3)]; profile (cells,); injection (steps,);
# constants (dt, Gamma, compression of g per W, e^(-alpha_i dz / 2), Gamma dz / 2, alpha_H / 2 dz, reference gain,
# filter a, noise power per step, carriers per W and step, left / right transmission); facets (2,) complex inner
# reflections; cosine, sine, detuning (cells,) x dz; links (cells + 1,) phase factors of the cell edges; normals (steps,
# cells, 4) or empty; the state arrays (updated); first: index of the first step in the run; every; fields, powers
# (samples, 2), densities (samples,): sums over `every` steps; tallies (6,): powers summed over the steps: stimulated,
# spontaneous, absorbed, injected (left, right: from `powers`). Returns the step where a density left the table, or -1.
def _march_host(table, spacing, pump, profile, injection, constants, facets, cosine, sine, detuning, links, normals,
                density, increment, forward, backward, forward_memory, backward_memory, first, every, fields,
                powers, densities, tallies):
    (dt, confinement, compression, loss, half_length, phase_scale, reference, memory, noise, per_watt, left_through,
     right_through) = constants
    cells = density.size
    noisy = normals.shape[0] > 0
    for k in range(pump.size):
        position = (density + 0.5 * increment) / spacing
        if not np.max(position) < table.shape[0]:
            return k
        i = np.maximum(position.astype(np.int64), 0)
        u = (position - i)[:, None]
        cubic = table[i]
        gain, recombined, radiative = (cubic[:, :, 0] + u * (cubic[:, :, 1] + u * (cubic[:, :, 2]
                                                                                 + u * cubic[:, :, 3]))).T
        before = _power(forward) + _power(backward)
        dark = before < _DARK
        if dark.any():
            for values in (forward, backward, forward_memory, backward_memory, before):
                values[dark] = 0.0
        growth = np.expm1(half_length * gain / (1.0 + compression * before))
        forward_memory *= memory
        forward_memory += (1.0 - memory) * forward
        backward_memory *= memory
        backward_memory += (1.0 - memory) * backward
        grown, returned = forward + growth * forward_memory, backward + growth * backward_memory
        after = _power(grown) + _power(returned)
        stimulated = loss * (after - before)
        factor = loss * np.exp(1j * (phase_scale * (confinement * gain - reference) - detuning))
        forward[:] = factor * (cosine * grown - 1j * sine * returned)
        backward[:] = factor * (cosine * returned - 1j * sine * grown)
        tallies[0] += stimulated.sum()
        tallies[2] += (before + stimulated - loss * loss * after).sum()
        if noisy:
            kept = _power(forward).sum() + _power(backward).sum()
            amplitude = np.sqrt(noise * np.maximum(radiative, 0.0))
            forward += amplitude * (normals[k, :, 0] + 1j * normals[k, :, 1])
            backward += amplitude * (normals[k, :, 2] + 1j * normals[k, :, 3])
            tallies[1] += _power(forward).sum() + _power(backward).sum() - kept
        increment[:] = dt * (pump[k] * profile - recombined) - per_watt * stimulated
        density += increment
        at_left, at_right = backward[0], forward[cells - 1]
        forward[1:] = links[1:cells] * forward[:-1]
        backward[:-1] = links[1:cells] * backward[1:]
        forward[0] = facets[0] * at_left + left_through * injection[k]
        backward[cells - 1] = facets[1] * at_right
        left = left_through * at_left - np.conj(facets[0]) * injection[k]
        right = right_through * at_right
        sample = (first + k) // every
        fields[sample, 0] += left
        fields[sample, 1] += right
        powers[sample, 0] += _power(left)
        powers[sample, 1] += _power(right)
        densities[sample] += density.mean()
        tallies[3] += _power(injection[k])
    return -1


def _power(field):
    return field.real * field.real + field.imag * field.imag


def _march_numba(numba):
    @numba.njit(cache=True)
    def march(table, spacing, pump, profile, injection, constants, facets, cosine, sine, detuning, links, normals,
              density, increment, forward, backward, forward_memory, backward_memory, first, every, fields,
              powers, densities, tallies):
        dt, confinement, compression, loss = constants[0], constants[1], constants[2], constants[3]
        half_length, phase_scale, reference, memory = constants[4], constants[5], constants[6], constants[7]
        noise, per_watt, left_through, right_through = constants[8], constants[9], constants[10], constants[11]
        cells = density.shape[0]
        noisy = normals.shape[0] > 0
        for k in range(pump.shape[0]):
            total = 0.0
            for j in range(cells):
                position = (density[j] + 0.5 * increment[j]) / spacing
                if not position < table.shape[0]:
                    return k
                i = max(int(position), 0)
                u = position - i
                gain = table[i, 0, 0] + u * (table[i, 0, 1] + u * (table[i, 0, 2] + u * table[i, 0, 3]))
                recombined = table[i, 1, 0] + u * (table[i, 1, 1] + u * (table[i, 1, 2] + u * table[i, 1, 3]))
                f, b = forward[j], backward[j]
                before = f.real * f.real + f.imag * f.imag + b.real * b.real + b.imag * b.imag
                if before < _DARK:
                    before = 0.0
                    f = b = 0j
                    forward_memory[j] = 0j
                    backward_memory[j] = 0j
                growth = math.expm1(half_length * gain / (1.0 + compression * before))
                forward_memory[j] = memory * forward_memory[j] + (1.0 - memory) * f
                backward_memory[j] = memory * backward_memory[j] + (1.0 - memory) * b
                f = f + growth * forward_memory[j]
                b = b + growth * backward_memory[j]
                after = f.real * f.real + f.imag * f.imag + b.real * b.real + b.imag * b.imag
                stimulated = loss * (after - before)
                angle = phase_scale * (confinement * gain - reference) - detuning[j]
                factor = loss * complex(math.cos(angle), math.sin(angle))
                grown = factor * (cosine[j] * f - 1j * sine[j] * b)
                returned = factor * (cosine[j] * b - 1j * sine[j] * f)
                tallies[0] += stimulated
                tallies[2] += before + stimulated - loss * loss * after
                if noisy:
                    radiative = table[i, 2, 0] + u * (table[i, 2, 1] + u * (table[i, 2, 2] + u * table[i, 2, 3]))
                    kept = (grown.real * grown.real + grown.imag * grown.imag
                            + returned.real * returned.real + returned.imag * returned.imag)
                    amplitude = math.sqrt(noise * max(radiative, 0.0))
                    grown += amplitude * complex(normals[k, j, 0], normals[k, j, 1])
                    returned += amplitude * complex(normals[k, j, 2], normals[k, j, 3])
                    tallies[1] += (grown.real * grown.real + grown.imag * grown.imag
                                   + returned.real * returned.real + returned.imag * returned.imag - kept)
                forward[j], backward[j] = grown, returned
                change = dt * (pump[k] * profile[j] - recombined) - per_watt * stimulated
                increment[j] = change
                density[j] += change
                total += density[j]
            at_left, at_right = backward[0], forward[cells - 1]
            for j in range(cells - 1, 0, -1):
                forward[j] = links[j] * forward[j - 1]
            for j in range(cells - 1):
                backward[j] = links[j + 1] * backward[j + 1]
            forward[0] = facets[0] * at_left + left_through * injection[k]
            backward[cells - 1] = facets[1] * at_right
            left = left_through * at_left - facets[0].conjugate() * injection[k]
            right = right_through * at_right
            sample = (first + k) // every
            fields[sample, 0] += left
            fields[sample, 1] += right
            powers[sample, 0] += left.real * left.real + left.imag * left.imag
            powers[sample, 1] += right.real * right.real + right.imag * right.imag
            densities[sample] += total / cells
            tallies[3] += injection[k].real * injection[k].real + injection[k].imag * injection[k].imag
        return -1
    return march


def _march():
    from ..core.kernels import host_twin
    return host_twin('laser.travelling_wave', _march_host, _march_numba)


# ---- model ----
class TravellingWaveLaser:
    """Travelling-wave model of a LaserDiode in `cells` equal cells (module header).

    grating: a Grating (None: a plain guide). gain_bandwidth [Hz]: full width at half maximum of the gain, None = flat.
    facet_phases [rad]: of the inner reflections at z = 0 and z = length (with a grating: the facet's place within the
    grating period). reference_gain [1/m]: the modal gain Gamma g(N) at which the guide has its cold wavenumber
    (default: the threshold gain of the diode's facets or resonator_loss, with a grating or an open facet the internal
    loss); it only sets the zero of the frequency axis. current_profile (cells,): relative current density along z
    (default uniform)."""

    def __init__(self, diode: LaserDiode, cells, grating=None, gain_bandwidth=None, facet_phases=(0.0, 0.0),
                 reference_gain=None, current_profile=None, model_check=SCRIPT_STRICT):
        if int(cells) != cells or cells < 2:
            raise ValueError(f'cells must be a whole number >= 2, got {cells!r}')
        self.diode, self.cells, self.grating = diode, int(cells), grating
        self.cell_length = diode.length / self.cells
        self.time_step = self.cell_length / diode.group_velocity
        self._model_check = model_check
        n = self.cells

        rotation, detuning = np.zeros((2, n))
        self._links = np.ones(n + 1, dtype=np.complex128)
        if grating is not None:
            rotation = self._per_cell('coupling', grating.coupling) * self.cell_length
            detuning = self._per_cell('detuning', grating.detuning) * self.cell_length
            largest = float(np.max(np.abs(rotation)))
            if largest > _LARGEST_ROTATION:
                model_check.refuse(
                    f'coupling x cell length = {largest:.3g} exceeds {_LARGEST_ROTATION:g}: use more cells',
                    f'the grating acts stronger than given by about {largest ** 2 / 6.0:.1%} and its phase shifts and '
                    'field profile are coarse')
            for place, phase in grating.phase_shifts:
                edge = float(place) / self.cell_length
                nearest = int(round(edge)) if math.isfinite(edge) else 0
                if not (0 < nearest < n and abs(edge - nearest) <= _POSITION and math.isfinite(phase)):
                    raise ValueError(f'the phase shift at {place!r} m must be finite and lie on an inner cell edge '
                                     f'(multiples of {self.cell_length:.6g} m): choose another number of cells')
                self._links[nearest] *= np.exp(-1j * float(phase))
        self._cosine, self._sine, self._detuning = np.cos(rotation), np.sin(rotation), detuning

        self._memory = 0.0
        if gain_bandwidth is not None:
            share = positive('gain_bandwidth', gain_bandwidth, 'Hz') * self.time_step
            if share >= 1.0:
                raise ValueError(f'gain_bandwidth {gain_bandwidth:.4g} Hz exceeds the bandwidth of the time step, '
                                 f'{1.0 / self.time_step:.4g} Hz: use more cells, or None for a flat gain')
            self._memory = 1.0 / (1.0 + 2.0 * math.sin(0.5 * math.pi * share))
        reflectivities = np.array([diode.left_reflectivity, diode.right_reflectivity])
        phases = np.array([float(phase) for phase in facet_phases])
        if phases.shape != (2,) or not np.all(np.isfinite(phases)):
            raise ValueError(f'facet_phases needs two finite angles, got {facet_phases!r}')
        self._facets = np.sqrt(reflectivities) * np.exp(1j * phases)
        self._through = np.sqrt(1.0 - reflectivities)
        self._cavity = grating is None and float(np.min(reflectivities)) > 0.0
        if reference_gain is None:
            reference_gain = diode.internal_loss
            if self._cavity or diode.resonator_loss is not None:
                reference_gain += diode.mirror_loss
        self.reference_gain = in_range('reference_gain', reference_gain, -1e300, 1e300)
        profile = np.ones(n) if current_profile is None else self._per_cell('current_profile', current_profile)
        if not (np.all(profile >= 0.0) and np.sum(profile) > 0.0):
            raise ValueError('current_profile must be >= 0 and not zero everywhere')
        self._profile = profile / np.mean(profile)

    def _per_cell(self, name, value):
        values = np.asarray(value, dtype=np.float64)
        if values.shape not in ((), (self.cells,)) or not np.all(np.isfinite(values)):
            raise ValueError(f'{name} must be a finite number or one finite value per cell ({self.cells})')
        return np.array(np.broadcast_to(values, (self.cells,)))

    @property
    def positions(self):
        """Cell centres [m]."""
        return (np.arange(self.cells) + 0.5) * self.cell_length

    def start(self, density=None, power=0.0) -> WaveState:
        """A state at time 0: density [1/m^3] (a number or per cell; default transparency) and `power` [W] in each
        direction, in phase at the reference frequency."""
        density = self._per_cell('density', self.diode.gain.transparency_density if density is None else density)
        if np.min(density) < 0.0:
            raise ValueError('the carrier density must be >= 0')
        wave = np.full(self.cells, math.sqrt(in_range('power', power, 0.0, 1e300)), dtype=np.complex128)
        return WaveState(density, wave, wave.copy(), wave.copy(), wave.copy(), np.zeros(self.cells))

    def steps(self, duration, every=1) -> int:
        """Time steps of a run of `duration` [s]: whole samples of `every` steps, at least one."""
        if int(every) != every or every < 1:
            raise ValueError(f'every must be a whole number >= 1, got {every!r}')
        return max(int(round(positive('duration', duration, 's') / (every * self.time_step))), 1) * int(every)

    @staticmethod
    def _waveform(name, value, times, dtype):
        values = np.asarray(value(times) if callable(value) else value)
        if values.shape not in ((), times.shape) or not np.all(np.isfinite(values)):
            raise ValueError(f'{name} must be a finite number, one value per time step ({times.size}) or a function of '
                             f'the times, got shape {values.shape}')
        return np.array(np.broadcast_to(values, times.shape), dtype=dtype)

    def run(self, current, duration, state=None, injection=None, noise=True, seed=0, every=1) -> WaveTransient:
        """March for `duration` [s] (rounded to whole samples: `steps`) from `state` (default start()).

        current [A] and injection (complex envelope [sqrt(W)] falling on the facet at z = 0, around the reference
        frequency): a number, one value per time step, or a function of the times [s] (from state.time on). noise:
        spontaneous emission from numpy's default_rng(seed) (a Generator goes on with its stream); without it light
        grows only from the state or the injection. every: steps per output sample."""
        diode, dt = self.diode, self.time_step
        state = self.start() if state is None else state
        steps, every = self.steps(duration, every), int(every)
        times = state.time + (np.arange(steps) + 0.5) * dt
        pump = diode.pump_density(self._waveform('current', current, times, np.float64))
        incoming = np.zeros(steps, dtype=np.complex128) if injection is None else self._waveform(
            'injection', injection, times, np.complex128)
        arrays = [np.array(values, dtype=dtype) for values, dtype in (
            (state.density, np.float64), (state.increment, np.float64), (state.forward, np.complex128),
            (state.backward, np.complex128), (state.forward_memory, np.complex128),
            (state.backward_memory, np.complex128))]
        if any(values.shape != (self.cells,) or not np.all(np.isfinite(values)) for values in arrays):
            raise ValueError(f'state must hold finite arrays of {self.cells} cells')
        stored = float(np.sum(_power(arrays[2]) + _power(arrays[3])))
        if not noise and stored == 0.0 and not np.any(incoming):
            raise ValueError('no light can appear without noise, injection or power in the state (start(power=...))')
        if noise and self._cavity and self._memory == 0.0:
            self._model_check.warn(
                'a Fabry-Perot laser with spontaneous emission and gain_bandwidth None',
                f'all {2 * self.cells} longitudinal modes of the time step share one gain, so the spectrum and the '
                'power noise are not those of a laser (the mean power is)')

        photons = dt / diode.photon_energy                                       # photons per W and step
        per_watt = photons / (diode.active_area * self.cell_length)
        largest = float(np.max(diode.largest_density(np.max(pump) * self._profile)))
        table = RateTable(diode, _DENSITY_MARGIN * max(largest, float(np.max(state.density)),
                                                       diode.gain.transparency_density))
        constants = np.array([
            dt, diode.confinement,
            diode.compression * diode.confinement / (diode.photon_energy * diode.group_velocity * diode.active_area),
            math.exp(-0.5 * diode.internal_loss * self.cell_length), 0.5 * diode.confinement * self.cell_length,
            0.5 * diode.linewidth_enhancement * self.cell_length, self.reference_gain, self._memory,
            0.5 * diode.photon_energy * diode.spontaneous_factor * diode.active_volume, per_watt, *self._through])
        samples = steps // every
        fields, powers = np.zeros((samples, 2), dtype=np.complex128), np.zeros((samples, 2))
        densities, tallies = np.zeros(samples), np.zeros(6)
        march = _march()
        generator = np.random.default_rng(seed) if noise else None
        chunk = max(_NORMALS // (4 * self.cells), 1) if noise else steps
        for begin in range(0, steps, chunk):
            part = slice(begin, begin + chunk)
            count = min(chunk, steps - begin)
            normals = generator.standard_normal((count, self.cells, 4)) if noise else np.zeros((0, 0, 0))
            failed = march(table.coefficients, table.spacing, pump[part], self._profile, incoming[part], constants,
                           self._facets, self._cosine, self._sine, self._detuning, self._links, normals, *arrays, begin,
                           every, fields, powers, densities, tallies)
            if failed >= 0:
                raise table.out_of_range(state.time + (begin + int(failed)) * dt)
        if not all(np.all(np.isfinite(values)) for values in (*arrays, fields)):
            raise RuntimeError('non-finite travelling-wave run')
        tallies[4:] = powers.sum(axis=0)
        fields /= every
        powers /= every
        final = WaveState(arrays[0], arrays[2], arrays[3], arrays[4], arrays[5], arrays[1], state.time + steps * dt)
        left, right = (OpticalWaveform(fields[:, side].copy(), every * dt, diode.reference_frequency,
                                       state.time + 0.5 * every * dt) for side in (0, 1))
        change = float(np.sum(_power(arrays[2]) + _power(arrays[3]))) - stored
        balance = dict(zip(('stimulated', 'spontaneous', 'absorbed', 'injected', 'left', 'right'),
                           (float(value) * photons for value in tallies)), stored_change=change * photons)
        gained = balance['stimulated'] + balance['spontaneous'] + balance['injected']
        lost = balance['absorbed'] + balance['left'] + balance['right'] + balance['stored_change']
        scale = max(abs(value) for value in (*balance.values(), stored * photons))
        balance['error'] = abs(gained - lost) / scale if scale > 0.0 else 0.0
        return WaveTransient(left=left, right=right, left_power=powers[:, 0], right_power=powers[:, 1],
                             density=densities / every, state=final, photon_balance=balance)

    def light_current(self, currents, settling_time=5e-9, averaging_time=2e-9, state=None, noise=True,
                      seed=0) -> LightCurrent:
        """Mean output over averaging_time after settling_time [s] at each current [A] in turn, from the end of the one
        before. `drift`: relative change of the power between the halves of the average; a warning names currents
        where it exceeds 10 % (still settling, or fluctuating near threshold: longer times)."""
        currents = np.atleast_1d(np.asarray(currents, dtype=np.float64))
        generator = np.random.default_rng(seed)
        half = self.steps(0.5 * positive('averaging_time', averaging_time, 's'))
        rows, drift = [], []
        for current in currents:
            state = self.run(current, settling_time, state, noise=noise, seed=generator,
                             every=self.steps(settling_time)).state
            result = self.run(current, 2 * half * self.time_step, state, noise=noise, seed=generator, every=half)
            state = result.state
            total = result.left_power + result.right_power
            drift.append(abs(total[1] - total[0]) / np.mean(total) if np.mean(total) > 0.0 else 0.0)
            rows.append((np.mean(result.left_power), np.mean(result.right_power), np.mean(result.density)))
        left, right, density = np.array(rows).T
        drift = np.array(drift)
        if np.any(drift > _DRIFT):
            self._model_check.warn(
                f'light_current: the power still changes by up to {np.max(drift):.0%} between the halves of the '
                f'average (first at {currents[drift > _DRIFT][0]:.4g} A)',
                'these points are not steady values: use a longer settling_time or averaging_time')
        return LightCurrent(currents=currents, left_power=left, right_power=right, density=density, drift=drift)
