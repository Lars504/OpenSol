"""Pulses along a guide beyond the nonlinear Schrodinger equation on plain numbers (host numpy): the generalised
equation with dispersion of any order or from a table, frequency-dependent loss, delayed Raman response,
self-steepening, two-photon absorption and the free carriers it leaves, shot noise, energy and photon-number balance;
dispersive waves shed by solitons; coupled pump and second-harmonic pulses with walk-off, both dispersions and
poling."""
# Convention exp(+j omega t), the frame of circuit.envelope: field Re{A(z, T) exp(j (omega0 t - k0 z))}, T = t - k1 z,
# |A|^2 = P [W]. The line exp(j Omega T) of A sits at the true frequency omega0 + Omega, for every term below:
#   dA_Omega/dz = [-j D(Omega) - alpha(Omega) / 2] A_Omega - j (1 + tau_s Omega) [A M]_Omega
#   D(Omega) = k(omega0 + Omega) - k0 - k1 Omega = beta2 Omega^2 / 2 + beta3 Omega^3 / 6 + beta4 Omega^4 / 24 + ...
#   M(T) = gamma [(1 - f_R) P + f_R (h_R * P)] - j r P / 2 + k_c N - j sigma N / 2
# In time (1 + tau_s Omega) is 1 - j tau_s d/dT. Where each sign comes from:
# - Dispersion: a line travels as exp(-j k z) and gains gamma P in k: delta k = +gamma P (as in circuit.envelope).
# - Shock: a polarisation radiates in proportion to its frequency, (omega0 + Omega) / omega0 = 1 + tau_s Omega with
#   tau_s = 1 / omega0 (a mode area that changes with frequency adds d ln gamma / d omega at omega0). Without
#   dispersion the power obeys dP/dz + 3 gamma tau_s P dP/dT = 0: P(z, T) = P(0, T - 3 gamma tau_s P(z, T) z), so for
#   gamma > 0 the peak is delayed and the trailing edge (T > 0) steepens.
# - Raman: (h_R * P)(T) = int_0^inf h_R(t) P(T - t) dt, lines H(Omega) P_Omega with H = int h_R exp(-j Omega t) dt
#   (lugiato_lefever.raman_spectrum: the two-time model of silica, Blow & Wood 1989). Im H < 0 at Omega > 0: light
#   moves to lower frequencies. A fundamental soliton of sech width T0 far above the response time shifts by
#   d Omega / dz = -8 |beta2| T_R / (15 T0^4) (Gordon 1986), T_R = f_R int t h_R(t) dt.
# - Two photons: r = beta_TPA / A_eff [1/(W m)], dP/dz = -r P^2: k gains -j r P / 2. It is electronic, so it takes the
#   prompt power, not the Raman-delayed one; gamma keeps its whole value, f_R of it delayed.
# - Carriers of the absorbed pairs over the area A_c [m^2]: dN/dT = r P^2 / (2 hbar omega0 A_c) - N / tau_c, N = 0 at
#   the start of the window (nothing left by an earlier pulse). They add k_c N to k, k_c = (omega0 / c) dn/dN (dn/dN <
#   0), and absorb the power sigma N; the absorption free carriers cause makes no new pairs.
# The optics form (Agrawal, exp(-i omega t)) is the complex conjugate, A' = conj(A), at the same beta_k, gamma, alpha,
# tau_s, f_R, h_R and true frequencies: dA'/dz = i sum beta_k (i d/dT)^k A' / k! - alpha A' / 2 + i gamma (1 + i tau_s
# d/dT) (A' int R |A'|^2) - r |A'|^2 A' / 2 (its shock factor left out). Power spectra agree at the same true
# frequency; phases are conjugated.
# Balance. The action Q = window x sum |A_Omega|^2 / (1 + tau_s Omega) [J] obeys, term by term and exactly on the grid,
#   dQ/dz = -window (sum alpha |A_Omega|^2 / (1 + tau_s Omega) + r mean P^2 + sigma mean (N P)):
# Kerr, Raman, shock, dispersion and the carriers' index cancel. With tau_s = 1 / omega0, Q = hbar omega0 x the number
# of photons (each absorbed pair takes two); with tau_s = 0 it is the pulse energy, which Raman scattering then wrongly
# keeps. The three losses are summed with the stages of the integrator, so the mismatch 'balance_error' is the error of
# the integration, not of the model. Model limits: one mode, one polarisation, one direction; no Raman noise, no
# Brillouin scattering; gamma, r and the carrier constants at omega0 but for the shock factor.
# Grid: a periodic window of n samples dt. Lines beyond +-pi / dt fold back onto other lines, light that leaves one end
# of the window enters at the other. After every step the share of the energy in the outer 1/16 of the band, in the
# outer 1/16 of the window and outside the table of the dispersion is compared with EDGE_SHARE and refused above it. A
# spectrum that falls towards the edges shows folding there first; a few strong separate lines may fold their mixing
# products into the band unseen (2 Omega_1 - Omega_2 beyond pi / dt): the band must hold them. The shock factor must
# stay > 0 on the grid (dt > pi tau_s).
# Integrator: interaction_picture.march; `tolerance` is the error per step relative to the rms field.
# Second harmonic. Field 1 = Re{A exp(j (omega0 t - k1 z))}, field 2 = Re{C exp(j (2 omega0 t - 2 k1 z))} (k1 the
# wavenumber k(omega0) here; C carries the phase of the harmonic against the square of the pump), T the time in the
# frame of the pump's group velocity:
#   dA_Omega/dz = [-j D_1(Omega) - alpha_1 / 2] A_Omega - j s(z) kappa (1 + Omega / omega0) [conj(A) C]_Omega
#   dC_Omega/dz = [-j (Delta k + delta Omega + D_2(Omega)) - alpha_2 / 2] C_Omega
#                 - j s(z) kappa (1 + Omega / (2 omega0)) [A^2]_Omega
# Delta k = k(2 omega0) - 2 k(omega0), delta = k'(2 omega0) - k'(omega0) [s/m] (> 0: the harmonic lags behind), kappa
# [1/(sqrt(W) m)] with kappa^2 the normalised conversion efficiency, s = +-1 the sign of the poled domain. Matched and
# long pulses: |C|^2 = P tanh^2(kappa sqrt(P) z). Weak conversion: |C_Omega(L)| = kappa |[A^2]_Omega| L |sinc(D L /
# 2)|, D = Delta k + delta Omega. Both frequency factors are optional; the energy and, with them, the photon numbers
# N_1 + 2 N_2 are kept (Manley-Rowe). No Kerr effect in this pair.
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0, EPS0, HBAR
from ..core.model_check import SCRIPT_STRICT
from .interaction_picture import march
from .lugiato_lefever import SILICA_RAMAN_TIMES, raman_spectrum

EDGE_SHARE = 1e-4            # share of the pulse energy accepted at the edges of the window and of the band
_EDGE_PARTS = 32             # each edge is 1 / this of the window or band
_FIRST_PHASE = 0.1           # [rad] nonlinear phase of the first step tried
_LOSS_PER_STEP = 0.25        # alpha x step of the default max_step: the loss sum is a Simpson rule
_LEAST_POINTS = 8            # of a wavenumber table
_FORWARD = 'forward'
_TINY = 1e-300


# ---- checks ----
def _finite(name, value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return value


def _positive(name, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be finite and > 0, got {value!r}')
    return value


def _nonnegative(name, value) -> float:
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f'{name} must be finite and >= 0, got {value!r}')
    return value


def _pulses(name, envelope):
    field = np.array(envelope, dtype=np.complex128)
    if field.ndim < 1 or field.shape[-1] < 8 or not np.all(np.isfinite(field)):
        raise ValueError(f'{name} must be finite with >= 8 samples along its last axis')
    return field


def _on_grid(name, function, omega):
    values = np.asarray(function(omega))
    if values.shape != omega.shape or np.iscomplexobj(values) or not np.all(np.isfinite(values)):
        raise ValueError(f'{name} must return one finite real value per frequency offset, got {values.dtype} values '
                         f'of shape {values.shape} for {omega.size} offsets')
    return values.astype(np.float64)


def _power(values):
    return values.real * values.real + values.imag * values.imag


# ---- numbers of a guide ----
def nonlinear_coefficient(omega0, n2, effective_area) -> float:
    """gamma = omega0 n2 / (c A_eff) [1/(W m)] of a nonlinear index n2 [m^2/W] over a mode of area A_eff [m^2]."""
    return _positive('omega0', omega0) * _finite('n2', n2) / (C0 * _positive('effective_area', effective_area))


def second_harmonic_coefficient(omega0, d_eff, pump_index, harmonic_index, effective_area) -> float:
    """kappa = sqrt(2 omega0^2 d_eff^2 / (n1^2 n2 eps0 c^3 A_eff)) [1/(sqrt(W) m)] of propagate_second_harmonic for
    the amplitudes P(2 omega) = eps0 d_eff E(omega)^2, d_eff = chi2 / 2 [m/V]; A_eff [m^2] the modes' overlap area.
    kappa^2 [1/(W m^2)] is the normalised efficiency P2 / (P1 L)^2. First-order poling without its domains: d_eff x 2 /
    pi and Delta k - 2 pi / period."""
    n1, n2 = _positive('pump_index', pump_index), _positive('harmonic_index', harmonic_index)
    return (_positive('omega0', omega0) * abs(_finite('d_eff', d_eff)) / n1
            * math.sqrt(2.0 / (n2 * EPS0 * C0 ** 3 * _positive('effective_area', effective_area))))


def dispersion_operator(dispersion, omega):
    """D(Omega) [1/m] at offsets Omega [rad/s]: a callable D(Omega), or the Taylor coefficients beta2 [s^2/m], beta3
    [s^3/m], ... (a sequence, or beta2 alone)."""
    omega = np.asarray(omega, dtype=np.float64)
    if callable(dispersion):
        return _on_grid('dispersion', dispersion, omega)
    result = np.zeros(omega.shape)
    for order, coefficient in enumerate(np.atleast_1d(np.asarray(dispersion, dtype=np.float64)), start=2):
        result += _finite(f'beta{order}', coefficient) / math.factorial(order) * omega ** order
    return result


def tabulated_wavenumber(angular_frequency, wavenumber, omega0) -> dict:
    """Dispersion of a table k [1/m] (m >= 8,) at ascending true angular frequencies [rad/s] around omega0, through a
    cubic spline: {'dispersion' a callable D(Omega) for NonlinearGuide / propagate_second_harmonic, 'k0' [1/m], 'k1' =
    dk/domega = 1 / v_g [s/m], 'beta2' [s^2/m], 'error' [1/m] the estimated error of D between the points: error x
    length is the phase it costs}. Outside the table D goes on along its end slope, only so that the grid may be wider
    than the table: the solvers refuse light there (attribute offset_band of the callable, which any callable may have:
    lowest and highest Omega it holds for)."""
    from scipy.interpolate import CubicSpline
    frequencies = np.asarray(angular_frequency, dtype=np.float64)
    values = np.asarray(wavenumber, dtype=np.float64)
    if (frequencies.ndim != 1 or frequencies.shape != values.shape or frequencies.size < _LEAST_POINTS
            or not (np.all(np.isfinite(frequencies)) and np.all(np.isfinite(values)))
            or np.any(np.diff(frequencies) <= 0.0)):
        raise ValueError(f'tabulated_wavenumber: needs at least {_LEAST_POINTS} ascending frequencies and one finite '
                         f'real wavenumber for each, got shapes {frequencies.shape}, {values.shape}')
    omega0 = _positive('omega0', omega0)
    low, high = float(frequencies[0]), float(frequencies[-1])
    if not low < omega0 < high:
        raise ValueError(f'tabulated_wavenumber: omega0 = {omega0:.6g} rad/s must lie inside the table, {low:.6g} .. '
                         f'{high:.6g} rad/s')
    offsets = frequencies - omega0
    # the straight line through the neighbours of omega0 comes off first: k is far larger than its curvature
    index = int(np.clip(np.searchsorted(offsets, 0.0), 1, offsets.size - 1))
    slope = float((values[index] - values[index - 1]) / (offsets[index] - offsets[index - 1]))
    base = float(values[index])
    residual = values - base - slope * offsets
    spline = CubicSpline(offsets, residual)
    at_carrier, tilt = float(spline(0.0)), float(spline(0.0, 1))
    tested = np.arange(1, 2 * ((offsets.size + 1) // 2) - 2, 2)              # points between those of the coarse spline
    missed = np.abs(CubicSpline(offsets[::2], residual[::2])(offsets[tested]) - residual[tested])

    def dispersion(omega):
        omega = np.asarray(omega, dtype=np.float64)
        held = np.clip(omega, offsets[0], offsets[-1])
        return spline(held) - at_carrier - tilt * held + (spline(held, 1) - tilt) * (omega - held)

    dispersion.offset_band = (float(offsets[0]), float(offsets[-1]))
    return {'dispersion': dispersion, 'k0': base + at_carrier, 'k1': slope + tilt,
            'beta2': float(spline(0.0, 2)), 'error': float(np.max(missed)) / 16.0}


def dispersive_wave_offsets(betas, soliton_wavenumber, delay_rate=0.0) -> np.ndarray:
    """Offsets Omega [rad/s] (ascending) where the linear wave keeps step with a soliton: real roots of sum beta_k
    Omega^k / k! - delay_rate Omega = soliton_wavenumber. betas (beta2, beta3, ...); soliton_wavenumber = gamma P0 / 2
    [1/m] (P0 its peak power); delay_rate [s/m]: extra inverse group velocity of the soliton against the frame (beta3
    alone gives a sech soliton of width T0 beta3 / (6 T0^2)). Roots far outside the band the betas were fitted to mean
    nothing."""
    betas = np.atleast_1d(np.asarray(betas, dtype=np.float64))
    coefficients = [-_finite('soliton_wavenumber', soliton_wavenumber), -_finite('delay_rate', delay_rate)]
    coefficients += [_finite(f'beta{k}', beta) / math.factorial(k) for k, beta in enumerate(betas, start=2)]
    while len(coefficients) > 1 and coefficients[-1] == 0.0:
        coefficients.pop()
    order = len(coefficients) - 1
    if order < 1:
        return np.empty(0)
    # Omega = scale x, so that the first and last nonzero coefficients weigh alike
    first = next(k for k, value in enumerate(coefficients) if value != 0.0)
    scale = 1.0 if first == order else abs(coefficients[first] / coefficients[order]) ** (1.0 / (order - first))
    roots = np.roots([value * scale ** (k - order) / coefficients[order]
                      for k, value in reversed(list(enumerate(coefficients)))])
    real = np.abs(roots.imag) <= 1e-7 * (1.0 + np.abs(roots))
    return np.sort(roots.real[real]) * scale


def shot_noise(n_points, dt, omega0, seed, photons=0.5, shape=()) -> np.ndarray:
    """Complex envelope noise (*shape, n) [sqrt(W)] to add to a pulse: every line of the window (spacing 2 pi / (n dt))
    an independent Gaussian amplitude with a mean of `photons` photons of its own frequency (0.5: the vacuum noise of
    the Wigner picture; 1: the common one photon per mode); lines at frequencies <= 0 stay empty. Same seed, same
    noise."""
    n, photons = int(n_points), _nonnegative('photons', photons)
    if n < 8:
        raise ValueError(f'shot_noise: needs >= 8 points, got {n_points!r}')
    dt, omega0 = _positive('dt', dt), _positive('omega0', omega0)
    frequencies = np.maximum(omega0 + 2.0 * math.pi * np.fft.fftfreq(n, dt), 0.0)
    generator = np.random.default_rng(seed)
    shape = tuple(shape) + (n,)
    lines = generator.standard_normal(shape) + 1j * generator.standard_normal(shape)
    lines *= np.sqrt(0.5 * photons * HBAR * frequencies / (n * dt))
    return np.fft.ifft(lines, axis=-1, norm=_FORWARD)


# ---- the window ----
class _Window:
    """Grid of a run and the check that the light stays inside it (module header): time_edge / band_edge are the
    accepted shares of the energy, None: not checked."""

    def __init__(self, name, n, dt, time_edge, band_edge, model_check, dispersions):
        self.name, self.model_check = name, model_check
        self.omega = 2.0 * math.pi * np.fft.fftfreq(n, dt)
        self.span = n * dt
        width = max(1, n // _EDGE_PARTS)
        self.edges = f'{2.0 * width / n:.3g}'
        samples = np.arange(n)
        self.time_mask = (samples < width) | (samples >= n - width)
        self.band_mask = np.abs(np.fft.fftfreq(n, 1.0 / n)) >= 0.5 * n - width
        outside = [self._outside(dispersion) for dispersion in dispersions]
        self.axes = -1 if len(outside) == 1 else (-2, -1)
        self.outside_mask = (outside[0] if len(outside) == 1 else np.stack(outside)) if np.any(outside) else None
        self.time_edge = None if time_edge is None else _positive('time_edge', time_edge)
        self.band_edge = None if band_edge is None else _positive('band_edge', band_edge)

    def _outside(self, dispersion):
        """Lines outside the offsets a tabulated dispersion holds for."""
        low, high = getattr(dispersion, 'offset_band', (-math.inf, math.inf))
        return (self.omega < low) | (self.omega > high)

    def _share(self, power, mask):
        return float(np.max(np.sum(power * mask, axis=self.axes)
                            / np.maximum(np.sum(power, axis=self.axes), _TINY)))

    def check(self, z, power, lines):
        """Refuse light at the edges; power over T, lines over Omega in FFT order, (..., n) or with several envelopes
        (..., their number, n)."""
        if self.time_edge is not None:
            share = self._share(power, self.time_mask)
            if share > self.time_edge:
                self.model_check.refuse(
                    f'{self.name}: {share:.3g} of the energy lies in the outer {self.edges} of the time window at '
                    f'z = {z:.6g} m (limit {self.time_edge:g}): widen the window of {self.span:.4g} s, or pass '
                    'time_edge=None for light that is periodic in it',
                    'light that leaves one end of the window comes back at the other and mixes with the pulse',
                    key=f'{self.name}: time edge')
        if self.band_edge is not None:
            share = self._share(lines, self.band_mask)
            if share > self.band_edge:
                self.model_check.refuse(
                    f'{self.name}: {share:.3g} of the energy lies in the outer {self.edges} of the band of the '
                    f'grid at z = {z:.6g} m (limit {self.band_edge:g}): the spectrum needs a smaller dt',
                    'light beyond the band is folded back to wrong frequencies', key=f'{self.name}: band edge')
            if self.outside_mask is not None:
                share = self._share(lines, self.outside_mask)
                if share > self.band_edge:
                    self.model_check.refuse(
                        f'{self.name}: {share:.3g} of the energy lies outside the band in which the dispersion is '
                        f'known at z = {z:.6g} m (limit {self.band_edge:g})',
                        'the dispersion there is a continuation of its last slope, not data',
                        key=f'{self.name}: dispersion band')


def _stops(length, n_records):
    """Record positions (n_records + 1,) with 0 and the length; at least the end."""
    if n_records < 0:
        raise ValueError(f'n_records must be >= 0, got {n_records!r}')
    return np.linspace(0.0, length, max(n_records, 1) + 1)


def _step_limits(tolerance, max_step, default):
    if tolerance is None and max_step is None:
        raise ValueError('tolerance None (fixed steps) needs max_step')
    return (None if tolerance is None else _positive('tolerance', tolerance),
            default if max_step is None else _positive('max_step', max_step))


# ---- one pulse ----
class _PulseDrive:
    """The nonlinear part of the pulse equation on one grid: called with a spectrum it returns the drive, keeps the
    power P(T) of that call and appends its three loss rates [J/m] (linear, two-photon, carriers) to `rates`."""

    def __init__(self, guide, dt, window, alpha):
        omega = window.omega
        n = omega.size
        self.span = window.span
        self.shock = 1.0 + guide.shock_time * omega
        self.factor = -1j * self.shock
        self.loss_weight = alpha / self.shock if np.any(alpha) else None
        self.fraction = guide.raman_fraction
        self.prompt = guide.gamma * (1.0 - self.fraction)
        self.delayed = None
        if self.fraction > 0.0:
            self.delayed = guide.gamma * self.fraction * guide.raman_response(2.0 * math.pi * np.fft.rfftfreq(n, dt))
        self.two_photon = guide.two_photon
        self.carriers = None
        if guide.carrier_area is not None:
            self.carriers = guide.carrier_filter(dt)
            self.carrier_wavenumber = guide.omega0 / C0 * guide.carrier_index
            self.carrier_absorption = guide.carrier_absorption
        self.power, self.rates = None, []

    def __call__(self, spectrum):
        field = np.fft.ifft(spectrum, axis=-1, norm=_FORWARD)
        power = _power(field)
        wavenumber = self.prompt * power
        if self.delayed is not None:
            lines = np.fft.rfft(power, axis=-1)
            lines *= self.delayed
            wavenumber += np.fft.irfft(lines, n=power.shape[-1], axis=-1)
        pairs = free = 0.0
        if self.two_photon > 0.0:
            loss = self.two_photon * power
            pairs = np.mean(loss * power, axis=-1)
            if self.carriers is not None:
                density = self.carriers(power)
                wavenumber += self.carrier_wavenumber * density
                absorbed = self.carrier_absorption * density
                free = np.mean(absorbed * power, axis=-1)
                loss += absorbed
            field *= wavenumber - 0.5j * loss
        else:
            field *= wavenumber
        linear = 0.0 if self.loss_weight is None else np.sum(self.loss_weight * _power(spectrum), axis=-1)
        self.power = power
        batch = power.shape[:-1]
        self.rates.append(np.stack([np.broadcast_to(self.span * rate, batch) for rate in (linear, pairs, free)]))
        result = np.fft.fft(field, axis=-1, norm=_FORWARD)
        result *= self.factor
        return result


@dataclass(frozen=True, eq=False)
class NonlinearGuide:
    """A guide for short pulses (equation, signs and limits: module header). omega0 [rad/s] the carrier; gamma [1/(W m)]
    (> 0: silica; nonlinear_coefficient); dispersion: beta2 [s^2/m] or (beta2, beta3, ...) or a callable D(Omega) [1/m]
    (tabulated_wavenumber); alpha [1/m] power attenuation or a callable alpha(Omega); raman_fraction f_R (silica: 0.18)
    with raman_times (tau1, tau2) [s] of the two-time response; shock_time tau_s [s] (None: 1 / omega0; 0: no
    self-steepening); two_photon r = beta_TPA / A_eff [1/(W m)]; carriers with carrier_area A_c [m^2] (None: none):
    carrier_lifetime [s], carrier_absorption sigma [m^2], carrier_index dn/dN [m^3] (< 0)."""
    omega0: float
    gamma: float = 0.0
    dispersion: object = 0.0
    alpha: object = 0.0
    raman_fraction: float = 0.0
    raman_times: tuple = SILICA_RAMAN_TIMES
    shock_time: object = None
    two_photon: float = 0.0
    carrier_area: object = None
    carrier_lifetime: float = math.inf
    carrier_absorption: float = 0.0
    carrier_index: float = 0.0

    def __post_init__(self):
        _positive('omega0', self.omega0)
        _finite('gamma', self.gamma)
        if _nonnegative('raman_fraction', self.raman_fraction) > 1.0:
            raise ValueError(f'raman_fraction must be in [0, 1], got {self.raman_fraction!r}')
        raman_spectrum(0.0, self.raman_times)
        object.__setattr__(self, 'shock_time', 1.0 / self.omega0 if self.shock_time is None
                           else _nonnegative('shock_time', self.shock_time))
        _nonnegative('two_photon', self.two_photon)
        _nonnegative('carrier_absorption', self.carrier_absorption)
        _finite('carrier_index', self.carrier_index)
        if not float(self.carrier_lifetime) > 0.0:
            raise ValueError(f'carrier_lifetime must be > 0 (inf allowed), got {self.carrier_lifetime!r}')
        if self.carrier_area is not None:
            _positive('carrier_area', self.carrier_area)
            if self.two_photon == 0.0:
                raise ValueError('carrier_area needs two_photon > 0: only two-photon absorption makes carriers here')
        elif self.carrier_absorption != 0.0 or self.carrier_index != 0.0 or math.isfinite(self.carrier_lifetime):
            raise ValueError('carrier_lifetime, carrier_absorption and carrier_index need carrier_area (their density '
                             'comes from the absorbed pairs over that area)')

    def raman_response(self, omega):
        """H(Omega) of the delayed response."""
        return raman_spectrum(omega, self.raman_times)

    def carrier_filter(self, dt):
        """Function P(T) [W] (..., n) -> N(T) [1/m^3]: the rate equation of the header, generation by the trapezoidal
        rule (error of second order in dt over the pulse width), decay exact."""
        from scipy.signal import lfilter
        if self.carrier_area is None:
            raise ValueError('carrier_filter: this guide has no carrier_area')
        rate = 0.5 * dt * self.two_photon / (2.0 * HBAR * self.omega0 * self.carrier_area)
        decay = math.exp(-dt / self.carrier_lifetime)
        return lambda power: lfilter([rate, rate * decay], [1.0, -decay], power * power, axis=-1)

    def carrier_density(self, envelope, dt):
        """N(T) [1/m^3] (..., n) that a pulse A(T) [sqrt(W)] leaves in the guide at its present shape."""
        return self.carrier_filter(_positive('dt', dt))(_power(_pulses('envelope', envelope)))

    def propagate(self, envelope, dt, length, tolerance=1e-6, max_step=None, n_records=0, time_edge=EDGE_SHARE,
                  band_edge=EDGE_SHARE, model_check=SCRIPT_STRICT) -> dict:
        """Pulses A(T) (..., n) [sqrt(W)] on a uniform T grid of spacing dt [s] over `length` [m]. Leading axes are
        independent runs that share the steps (the hardest pulse sets them). tolerance: error per step (module header;
        None: fixed steps of max_step). time_edge, band_edge: accepted shares of the energy at the edges (None: no
        check). {'envelope' (..., n) and 'spectrum' (..., n) (lines [sqrt(W)] in FFT order) at the end, 'omega' (n,)
        their offsets [rad/s], 'energy' [J] and 'action' [J] (Q of the module header; / (hbar omega0) = photons for the
        default shock_time) at (steps + 1, ...) positions 'trace_z', 'lost_linear' / 'lost_two_photon' / 'lost_carriers'
        [J of action], 'balance_error' (action lost but not accounted for, over the action at the start), 'steps',
        'rejected'; with n_records > 0 'z' (n_records + 1,) and 'records' (n_records + 1, ..., n)}. A gain (alpha < 0)
        and light at an edge go to model_check.refuse."""
        field = _pulses('envelope', envelope)
        dt, length, n_records = _positive('dt', dt), _positive('length', length), int(n_records)
        n = field.shape[-1]
        window = _Window('NonlinearGuide.propagate', n, dt, time_edge, band_edge, model_check, (self.dispersion,))
        if self.shock_time * math.pi / dt >= 1.0:
            raise ValueError(f'NonlinearGuide.propagate: dt = {dt:.4g} s must be > pi shock_time = '
                             f'{math.pi * self.shock_time:.4g} s: the grid reaches lines whose factor 1 + shock_time '
                             'Omega is <= 0 (frequencies below zero)')
        alpha = (_on_grid('alpha', self.alpha, window.omega) if callable(self.alpha)
                 else np.full(n, _finite('alpha', self.alpha)))
        if np.any(alpha < 0.0):
            model_check.refuse('NonlinearGuide.propagate: alpha must be >= 0 (a passive guide), got '
                               f'{np.min(alpha):.4g}', 'the guide amplifies: no saturation and no noise of the gain')
        linear = -1j * dispersion_operator(self.dispersion, window.omega) - 0.5 * alpha
        spectrum = np.fft.fft(field, axis=-1, norm=_FORWARD)
        lines = _power(spectrum)
        bright = lines >= 1e-3 * np.max(lines, axis=-1, keepdims=True)
        strongest = float(np.max(np.abs(alpha) * np.any(bright.reshape(-1, n), axis=0)))
        tolerance, max_step = _step_limits(tolerance, max_step,
                                           min(length, _LOSS_PER_STEP / strongest) if strongest > 0.0 else length)
        rate = (abs(self.gamma) + 0.5 * self.two_photon) * float(np.max(_power(field)))
        drive = _PulseDrive(self, dt, window, alpha)
        window.check(0.0, _power(field), lines)

        def totals(lines):
            return window.span * np.sum(lines, axis=-1), window.span * np.sum(lines / drive.shock, axis=-1)
        stops = _stops(length, n_records)
        records, recorded = [field], 1
        energy, action = ([value] for value in totals(lines))
        trace = [0.0]
        lost = np.zeros((3,) + field.shape[:-1])
        opening, rejected = None, 0
        for z, spectrum, h, rejected in march(
                drive, linear, spectrum, stops[1:].tolist(), tolerance, max_step,
                _FIRST_PHASE / rate if rate > 0.0 else None, name='NonlinearGuide.propagate'):
            if opening is None:
                opening = drive.rates[0]
            # the accepted step made the last four calls: stages 2, 3, 4 and the new solution
            second, third, fourth, closing = drive.rates[-4:]
            lost += (h / 6.0) * (opening + 2.0 * second + 2.0 * third + fourth)
            opening = closing
            drive.rates.clear()
            lines = _power(spectrum)
            window.check(z, drive.power, lines)
            now = totals(lines)
            trace.append(z)
            energy.append(now[0])
            action.append(now[1])
            if n_records and z == stops[recorded]:
                records.append(np.fft.ifft(spectrum, axis=-1, norm=_FORWARD))
                recorded += 1
        action = np.array(action)
        result = {'envelope': np.fft.ifft(spectrum, axis=-1, norm=_FORWARD), 'spectrum': spectrum,
                  'omega': window.omega, 'trace_z': np.array(trace), 'energy': np.array(energy), 'action': action,
                  'lost_linear': lost[0], 'lost_two_photon': lost[1], 'lost_carriers': lost[2],
                  'balance_error': (action[0] - action[-1] - np.sum(lost, axis=0)) / np.maximum(action[0], _TINY),
                  'steps': len(trace) - 1, 'rejected': rejected}
        if n_records:
            result['z'] = stops
            result['records'] = np.stack(records)
        return result


# ---- pump and second harmonic ----
def poling_walls(length, period, duty=0.5) -> np.ndarray:
    """Positions [m] inside (0, length) where the sign of a poled guide flips: domains +, - of duty x period and (1 -
    duty) x period from z = 0. First-order quasi-phase matching: period = 2 pi / |Delta k|."""
    length, period, duty = _positive('length', length), _positive('period', period), _positive('duty', duty)
    if duty >= 1.0:
        raise ValueError(f'poling_walls: duty must be in (0, 1), got {duty!r}')
    starts = period * np.arange(math.ceil(length / period) + 1)
    walls = np.sort(np.concatenate([starts[1:], starts + duty * period]))
    return walls[walls < length * (1.0 - 1e-9)]


def propagate_second_harmonic(pump, dt, length, coupling, phase_mismatch=0.0, walk_off=0.0, pump_dispersion=0.0,
                              harmonic_dispersion=0.0, pump_alpha=0.0, harmonic_alpha=0.0, harmonic=None, walls=(),
                              omega0=None, tolerance=1e-6, max_step=None, n_records=0, time_edge=EDGE_SHARE,
                              band_edge=EDGE_SHARE, model_check=SCRIPT_STRICT) -> dict:
    """Pump pulses A(T) (..., n) [sqrt(W)] and their second harmonic C(T) (module header) over `length` [m]. coupling
    kappa [1/(sqrt(W) m)] (second_harmonic_coefficient), phase_mismatch Delta k [1/m], walk_off delta [s/m],
    pump_dispersion / harmonic_dispersion: beta2, (beta2, beta3, ...) or a callable D(Omega) without the linear part;
    pump_alpha / harmonic_alpha [1/m]; harmonic: C at the start (None: dark); walls: ascending positions [m] where the
    crystal sign flips (poling_walls; every step ends on them); omega0 [rad/s]: adds the frequency factors 1 + Omega /
    omega0 and 1 + Omega / (2 omega0) (None: left out). tolerance: error per step relative to the rms of both fields
    together, so a harmonic far weaker than the pump needs a smaller one. {'pump', 'harmonic' (..., n) at the end,
    'omega', 'trace_z', 'pump_energy', 'harmonic_energy' [J] (steps + 1, ...), 'steps', 'rejected'; with n_records > 0
    'z', 'pump_records', 'harmonic_records' (n_records + 1, ..., n)}."""
    name = 'propagate_second_harmonic'
    pump = _pulses('pump', pump)
    second = np.zeros_like(pump) if harmonic is None else _pulses('harmonic', harmonic)
    if second.shape != pump.shape:
        raise ValueError(f'{name}: harmonic must have the shape of the pump {pump.shape}, got {second.shape}')
    dt, length, n_records = _positive('dt', dt), _positive('length', length), int(n_records)
    coupling, mismatch = _finite('coupling', coupling), _finite('phase_mismatch', phase_mismatch)
    losses = (_finite('pump_alpha', pump_alpha), _finite('harmonic_alpha', harmonic_alpha))
    if min(losses) < 0.0:
        model_check.refuse(f'{name}: pump_alpha and harmonic_alpha must be >= 0 (a passive guide), got {losses!r}',
                           'the guide amplifies: no saturation and no noise of the gain')
    walls = np.asarray(walls, dtype=np.float64).reshape(-1)
    if walls.size and not (np.all(np.diff(walls) > 0.0) and walls[0] > 0.0 and walls[-1] < length):
        raise ValueError(f'{name}: walls must be ascending positions inside (0, length)')
    n = pump.shape[-1]
    window = _Window(name, n, dt, time_edge, band_edge, model_check, (pump_dispersion, harmonic_dispersion))
    omega = window.omega
    factor = np.full((2, n), -1j * coupling)
    if omega0 is not None:
        carrier = _positive('omega0', omega0)
        if math.pi / dt >= carrier:
            raise ValueError(f'{name}: dt = {dt:.4g} s must be > pi / omega0 = {math.pi / carrier:.4g} s (the grid '
                             'reaches frequencies below zero)')
        factor[0] *= 1.0 + omega / carrier
        factor[1] *= 1.0 + omega / (2.0 * carrier)
    linear = np.stack([
        -1j * dispersion_operator(pump_dispersion, omega) - 0.5 * losses[0],
        -1j * (mismatch + _finite('walk_off', walk_off) * omega + dispersion_operator(harmonic_dispersion, omega))
        - 0.5 * losses[1]])
    state = {'sign': 1.0, 'power': None}

    def drive(spectra):
        fields = np.fft.ifft(spectra, axis=-1, norm=_FORWARD)
        state['power'] = _power(fields)
        first, other = fields[..., 0, :], fields[..., 1, :]
        products = np.stack([first.conj() * other, first * first], axis=-2)
        result = np.fft.fft(products, axis=-1, norm=_FORWARD)
        result *= state['sign'] * factor
        return result

    fields = np.stack([pump, second], axis=-2)
    spectra = np.fft.fft(fields, axis=-1, norm=_FORWARD)
    peak = float(np.max(np.sum(_power(fields), axis=-2)))
    tolerance, max_step = _step_limits(tolerance, max_step, min(length, 1.0 / abs(mismatch)) if mismatch != 0.0
                                       else length)
    rate = abs(coupling) * math.sqrt(peak)
    record_stops = _stops(length, n_records)
    flips = set(walls.tolist())
    stops = sorted(flips | set(record_stops[1:].tolist()))
    wanted = set(record_stops.tolist()) if n_records else ()
    trace, records, rejected = [0.0], [fields], 0
    energies = [window.span * np.sum(_power(spectra), axis=-1)]
    window.check(0.0, _power(fields), _power(spectra))
    for z, spectra, _, rejected in march(drive, linear, spectra, stops, tolerance, max_step,
                                         _FIRST_PHASE / rate if rate > 0.0 else None, breaks=flips, axis=(-2, -1),
                                         name=name):
        lines = _power(spectra)
        window.check(z, state['power'], lines)
        trace.append(z)
        energies.append(window.span * np.sum(lines, axis=-1))
        if z in flips:
            state['sign'] = -state['sign']
        if z in wanted:
            records.append(np.fft.ifft(spectra, axis=-1, norm=_FORWARD))
    fields = np.fft.ifft(spectra, axis=-1, norm=_FORWARD)
    energies = np.stack(energies)
    result = {'pump': fields[..., 0, :], 'harmonic': fields[..., 1, :], 'omega': omega, 'trace_z': np.array(trace),
              'pump_energy': energies[..., 0], 'harmonic_energy': energies[..., 1], 'steps': len(trace) - 1,
              'rejected': rejected}
    if n_records:
        records = np.stack(records)
        result.update({'z': record_stops, 'pump_records': records[..., 0, :], 'harmonic_records': records[..., 1, :]})
    return result
