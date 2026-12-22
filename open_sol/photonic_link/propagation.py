"""Passive linear parts of an optical link acting on an envelope (host numpy): the transmission of any solved
S-parameter block, an optical fibre with loss, dispersion, dispersion slope and Kerr effect, and a change of the time
grid.

An envelope A(t) around the reference frequency f_r holds the spectral lines A_k at f_r + k / (n time_step); a linear
part multiplies each by its transmission S(f), exp(+j omega t). That is the exact response to the light repeated with
the period of the record: delay and ringing that leave its end enter at its start. Reflections between parts, and light
that returns to the laser, are not in a chain of such products: parts that reflect into each other are solved as one
open_sol.circuit first and enter here as one block, or the whole link as an open_sol.photonic_circuit.

Tabulated transmission. Outside the table's frequencies the light is dropped, and more than `outside` of the power there
is refused (the message names the band needed). Inside, the mean delay, a weighted mean of the phase steps between
neighbouring points, is taken off, the rest is interpolated by a cubic spline (zeros and resonances are smooth in the
complex plane, not in phase) and the delay put back. The error of the spline is estimated from the same spline through
every second point, 1/16 of its misses. A table that delays by more than half the inverse of its frequency step, or one
of the exp(-i omega t) convention, shows a negative mean delay and is refused; a delay beyond the full inverse step
cannot be told from a shorter one. Causality is a property of the data, not enforced.

Fibre, time in the frame of the group velocity at f_r (its delay is left out):
    dA/dz = -alpha / 2 A - j (beta_2 Omega^2 / 2 + beta_3 Omega^3 / 6) A - j gamma |A|^2 A
    beta_2 = -D lambda^2 / (2 pi c),   beta_3 = (lambda^2 / (2 pi c))^2 (S + 2 D / lambda)
the equation of circuit.envelope with beta_3. Linear: one exact product. Kerr: symmetric split steps with the exact
power integral of the loss in each. One polarisation; no polarisation-mode dispersion, Raman or Brillouin scattering."""
import math

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT, reported_elsewhere
from .modulators import optical_waveform
from .signals import not_negative, positive

LEAST_POINTS = 8                         # of a table: the spline through every second one needs 4
_WEAK_ENTRY = 1e-2                       # of the largest transmission: below it a phase slope may be noise
_SPLINE_ERROR = 3e-3                     # estimated error of the transmission over its largest value
_NONLINEAR_STEP = 0.05                   # [rad] Kerr phase of a default step
_DISPERSIVE_STEP = 0.5                   # [rad] beta_2 Omega^2 h over the band of 99 % of the power
_GRID_POINTS = 16                        # of the finer grid that `resample` interpolates on, per new step


def _half_band(power, offsets, outside) -> float:
    """Half width [Hz] around the reference frequency that leaves out no more than `outside` of the power."""
    order = np.argsort(np.abs(offsets), kind='stable')
    held = np.cumsum(power[order])
    return float(np.abs(offsets)[order][min(np.searchsorted(held, (1.0 - outside) * held[-1]), order.size - 1)])


def apply_transmission(envelope, time_step, reference_frequency, transmission, frequencies=None, outside=1e-4,
                       model_check=SCRIPT_STRICT) -> np.ndarray:
    """Envelope behind a linear part. transmission: complex values (m,) at ascending optical `frequencies` (m,) [Hz],
    e.g. sp.s[:, sp.port_index('out'), sp.port_index('in')] with sp.frequency of an S-parameter result; or without
    frequencies a function f -> values, evaluated at every spectral line, e.g. lambda f: component.s(f)[:, 1, 0]."""
    envelope = optical_waveform(envelope)
    offsets = np.fft.fftfreq(envelope.size, positive('time_step', time_step, 's'))
    reference_frequency = positive('reference_frequency', reference_frequency, 'Hz')
    spectrum = np.fft.fft(envelope)
    if frequencies is None:
        values = np.asarray(transmission(reference_frequency + offsets), dtype=np.complex128)
        if values.shape != offsets.shape or not np.all(np.isfinite(values)):
            raise ValueError(f'transmission must return one finite value per frequency, got shape {values.shape} for '
                             f'{offsets.size} frequencies')
        return np.fft.ifft(spectrum * values)
    table = np.asarray(frequencies, dtype=np.float64) - reference_frequency
    values = np.asarray(transmission, dtype=np.complex128)
    if (table.ndim != 1 or values.shape != table.shape or table.size < LEAST_POINTS
            or not (np.all(np.isfinite(table)) and np.all(np.isfinite(values))) or np.any(np.diff(table) <= 0.0)):
        raise ValueError(f'apply_transmission: needs at least {LEAST_POINTS} ascending frequencies and one finite '
                         f'transmission for each, got shapes {table.shape}, {values.shape}')
    power = spectrum.real ** 2 + spectrum.imag ** 2
    total = np.sum(power)
    if total == 0.0 or not np.any(values):
        return np.zeros_like(envelope)
    band = _half_band(power, offsets, outside)
    margin = 1e-12 * reference_frequency                                  # round-off of the difference of frequencies
    inside = (offsets >= table[0] - margin) & (offsets <= table[-1] + margin)
    lost = 1.0 - np.sum(power[inside]) / total
    if lost > outside:
        model_check.refuse(
            f'apply_transmission: {lost:.3g} of the light power lies outside the table, which covers '
            f'{table[0] * 1e-9:.6g} .. {table[-1] * 1e-9:.6g} GHz around the reference frequency; this signal needs '
            f'about +- {band * 1e-9:.6g} GHz (slower edges need less)',
            'the light outside the table is dropped, which rounds and rings the edges of the signal')
    return np.fft.ifft(spectrum * tabulated_transmission(offsets, inside, table, values, band, np.max(np.abs(values)),
                                                         model_check))


def tabulated_transmission(offsets, inside, table, values, band, largest, model_check=SCRIPT_STRICT,
                           reflection=False) -> np.ndarray:
    """Transmission at frequency offsets (n,), 0 where not `inside` the table (module header): complex values (m,) at
    ascending offsets `table` (m >= 8,). band [Hz]: half width that the check of the frequency step covers; largest: the
    largest transmission of the part, which its error is measured against. A reflection, and an entry below
    1e-2 x largest, may have any phase slope: its delay is not checked."""
    result = np.zeros(offsets.shape, dtype=np.complex128)
    if not np.any(values):
        return result
    judged = not reflection and np.max(np.abs(values)) > _WEAK_ENTRY * largest
    slope, residual = _without_delay(table, values, model_check if judged else reported_elsewhere())
    spline = _checked_spline(table, residual, band, largest, model_check)
    result[inside] = (spline(np.clip(offsets[inside], table[0], table[-1])) * np.exp(1j * slope * offsets[inside]))
    return result


def _without_delay(table, values, model_check):
    """(phase slope [rad/Hz], values without it): the mean delay is -slope / (2 pi)."""
    products = values[1:] * values[:-1].conj()
    weights = np.abs(products)
    if not np.any(weights):
        raise ValueError('apply_transmission: no two neighbouring points of the table transmit light')
    slope = float(np.sum(weights * np.angle(products)) / np.sum(weights * np.diff(table)))
    if slope * (table[-1] - table[0]) > math.pi:
        model_check.refuse(
            f'apply_transmission: the phase of the transmission rises over the table, a mean delay of '
            f'{-slope / (2.0 * math.pi):.4g} s: either its frequency step is coarser than half the inverse delay, or '
            'it follows exp(-i omega t) (conjugate it: here exp(+j omega t))',
            'the part answers before the light arrives')
    return slope, values * np.exp(-1j * slope * table)


def _checked_spline(table, values, band, largest, model_check):
    """Cubic spline through (table, values); refuses a table too coarse for its structure within +- band [Hz], its error
    over `largest`."""
    from scipy.interpolate import CubicSpline
    tested = np.arange(1, 2 * ((table.size + 1) // 2) - 2, 2)            # between points of every second one
    near = tested[(table[tested + 1] >= -band) & (table[tested - 1] <= band)]
    tested = near if near.size else tested
    missed = np.abs(CubicSpline(table[::2], values[::2])(table[tested]) - values[tested])
    error = np.max(missed) / 16.0 / largest
    if error > _SPLINE_ERROR:
        worst = table[tested[np.argmax(missed)]]
        model_check.refuse(
            f'apply_transmission: the frequency step of the table is too coarse for the structure at '
            f'{worst * 1e-9:.6g} GHz from the reference frequency (estimated interpolation error {error:.2g} of the '
            f'largest transmission, limit {_SPLINE_ERROR:g})',
            'resonances between the points are deformed, and with them their ringing in time')
    return CubicSpline(table, values)


def _fibre_rate(offsets, reference_frequency, loss_db_per_m, dispersion, dispersion_slope):
    """(rate [1/m] of the field at frequency offsets [Hz] in the frame of the group velocity, power attenuation alpha
    [1/m], beta_2 [s^2/m]) of the fibre in the module header."""
    alpha = not_negative('loss_db_per_m', loss_db_per_m, 'dB/m') * math.log(10.0) / 10.0
    wavelength = C0 / positive('reference_frequency', reference_frequency, 'Hz')
    if not (math.isfinite(dispersion) and math.isfinite(dispersion_slope)):
        raise ValueError('fibre: dispersion and dispersion_slope must be finite')
    scale = wavelength ** 2 / (2.0 * math.pi * C0)
    beta2 = -dispersion * scale
    beta3 = scale ** 2 * (dispersion_slope + 2.0 * dispersion / wavelength)
    omega = 2.0 * math.pi * offsets
    return -0.5 * alpha - 1j * omega ** 2 * (0.5 * beta2 + omega * beta3 / 6.0), alpha, beta2


def fibre_transmission(frequency, reference_frequency, length, loss_db_per_m=0.0, dispersion=0.0, dispersion_slope=0.0,
                       group_index=None) -> np.ndarray:
    """Transmission of the linear fibre of `fibre` at optical frequencies (n,) [Hz]. group_index adds its delay
    group_index x length / c, with phase 0 at the reference frequency: the optical length of a real fibre is not known
    to a fraction of a wavelength."""
    offsets = np.asarray(frequency, dtype=np.float64) - reference_frequency
    length = positive('length', length, 'm')
    rate, _, _ = _fibre_rate(offsets, reference_frequency, loss_db_per_m, dispersion, dispersion_slope)
    delay = 0.0 if group_index is None else positive('group_index', group_index) * length / C0
    return np.exp(rate * length - 2j * math.pi * delay * offsets)


def fibre(envelope, time_step, reference_frequency, length, loss_db_per_m=0.0, dispersion=0.0, dispersion_slope=0.0,
          kerr=0.0, steps=None) -> np.ndarray:
    """Envelope behind a single-mode fibre of length [m] (module header). dispersion D [s/m^2] (17 ps/(nm km) =
    17e-6), dispersion_slope S [s/m^3] (0.06 ps/(nm^2 km) = 60), both at the reference frequency; kerr gamma [1/(W m)]
    (> 0: silica) in `steps` equal steps, default from the Kerr phase and the dispersion within a step."""
    envelope = optical_waveform(envelope)
    length = positive('length', length, 'm')
    if not math.isfinite(kerr):
        raise ValueError('fibre: kerr must be finite')
    offsets = np.fft.fftfreq(envelope.size, positive('time_step', time_step, 's'))
    rate, alpha, beta2 = _fibre_rate(offsets, reference_frequency, loss_db_per_m, dispersion, dispersion_slope)
    spectrum = np.fft.fft(envelope)
    if kerr == 0.0:
        return np.fft.ifft(spectrum * np.exp(rate * length))
    if steps is None:
        power = spectrum.real ** 2 + spectrum.imag ** 2
        band = 2.0 * math.pi * (_half_band(power, offsets, 1e-2) if np.any(power) else 0.0)
        steps = math.ceil(max(abs(kerr) * length * np.max(np.abs(envelope)) ** 2 / _NONLINEAR_STEP,
                              abs(beta2) * band ** 2 * length / _DISPERSIVE_STEP, 1.0))
    if int(steps) != steps or steps < 1:
        raise ValueError(f'fibre: steps must be an integer >= 1, got {steps!r}')
    step = length / steps
    # integral of the power over a step, relative to the power at its middle times the step
    half_loss = 0.5 * alpha * step
    turn = -1j * kerr * step * (math.sinh(half_loss) / half_loss if half_loss > 0.0 else 1.0)
    half = np.exp(0.5 * step * rate)
    full = half * half
    spectrum = spectrum * half
    for index in range(int(steps)):
        field = np.fft.ifft(spectrum)
        field *= np.exp(turn * (field.real ** 2 + field.imag ** 2))
        spectrum = np.fft.fft(field) * (half if index == steps - 1 else full)
    return np.fft.ifft(spectrum)


def resample(envelope, time_step, new_time_step, size) -> np.ndarray:
    """The first `size` samples of an envelope on a grid of new_time_step [s], e.g. light of a travelling-wave laser on
    the grid of a bit pattern. Its spectrum beyond 1 / (2 new_time_step) is cut (no aliasing), then linear
    interpolation on a grid at least 16 times finer than the new one: error (2 pi f new_time_step / 16)^2 / 8 for a
    line at f."""
    envelope = optical_waveform(envelope)
    time_step, new_time_step = positive('time_step', time_step, 's'), positive('new_time_step', new_time_step, 's')
    size, count = int(size), envelope.size
    if size < 2 or size * new_time_step > count * time_step * (1.0 + 1e-9):
        raise ValueError(f'resample: {size} samples of {new_time_step:.4g} s do not fit into the {count} of '
                         f'{time_step:.4g} s')
    offsets = np.fft.fftfreq(count, time_step)
    spectrum = np.where(np.abs(offsets) <= 0.5 / new_time_step, np.fft.fft(envelope), 0.0)
    factor = max(math.ceil(_GRID_POINTS * time_step / new_time_step), 1)
    padded = np.zeros(count * factor, dtype=np.complex128)
    padded[np.rint(offsets * count * time_step).astype(np.int64)] = spectrum          # negative lines from the end
    fine = np.fft.ifft(padded) * factor
    return np.interp(np.arange(size) * new_time_step, np.arange(fine.size) * (time_step / factor), fine,
                     period=count * time_step)
