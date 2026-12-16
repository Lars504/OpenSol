"""Lugiato-Lefever (mean-field) Kerr frequency combs of microrings on plain numbers (host numpy): the driven, damped
LLE with a tabulated integrated dispersion D_int(mu), optional Raman response, self-steepening and slow thermal
detuning; an adaptive split-step integrator (embedded RK4(3) in the interaction picture) with detuning sweeps; the
homogeneous steady state (cubic), modulational instability, the sech soliton approximation, Newton steady states of
solitons and Turing rolls with continuation in detuning (soliton existence range); comb line powers at the through and
drop ports."""
# Convention exp(+j omega t) (resonators header), rates and frequencies in rad/s, |b|^2 = energy [J], |s|^2 = power [W].
# Modes mu of one ring family (azimuthal order m0 + mu): cold frequencies omega_mu = omega0 + D1 mu + D_int(mu), D1 =
# 2 pi FSR [rad/s], D_int(0) = 0 (a shift of the pumped mode itself belongs in the detuning). The pump s_in exp(j omega_p
# t) (s_in = sqrt(P) real) enters mode 0 through the bus (kappa_e: the 'travelling' geometry of resonators, kappa_in =
# kappa_e); a drop port couples kappa_drop; kappa = kappa_i + kappa_e + kappa_drop. Delta = omega_p - omega0 (drive minus
# cold resonance, the resonators sign). In the frame rotating at omega_p and moving with D1 the intracavity field is
#   b(T, t) = sum_mu b_mu(t) exp(j mu D1 T),   T in [0, 2 pi / D1) the fast (retarded) time at the bus,
# so line mu sits at omega_p + mu D1 and sum |b_mu|^2 = mean_T |b|^2 = the stored energy E [J]; the mean circulating
# power is E D1 / (2 pi). With K [rad/s per J] the Kerr shift per stored energy (frequency sign as resonators: > 0
# hardening; n2 > 0 optics: K < 0, kerr_from_nonlinear_index):
#   db_mu/dt = [j (D_int(mu) - Delta + Delta_th) - kappa / 2] b_mu + j K (1 + tau_s mu D1) [b M]_mu
#              + sqrt(kappa_e) s_in delta_mu0,    M = (1 - f_R) |b|^2 + f_R h_R * |b|^2
# [g]_mu the line mu of g(T); tau_s the shock time (self-steepening: 1 / omega0; each line's Kerr rate scales with its
# frequency); h_R the causal Raman response (int h_R = 1), (h_R * I)(T) = int_0^inf h_R(T') I(T - T') dT' taken
# circularly over the round trip (Fourier multiplier H(mu D1), H(Omega) = int h_R(t) exp(-j Omega t) dt; silica two-time
# model H = (a^2 + b^2) / ((a + j Omega)^2 + b^2), a = 1 / tau2, b = 1 / tau1). Thermal: the cold resonances shift by
# Delta_th (all lines alike), d Delta_th / dt = (G E - Delta_th) / tau_th, G [rad/s per J] the equilibrium thermal shift
# per stored energy (frequency sign: dn/dT > 0 gives G < 0, like an optical K); the integrator steps it exactly with E
# held at the step start (tau_th >> the step).
# Outputs: through wave s_out,mu = s_in delta_mu0 - sqrt(kappa_e) b_mu, drop wave -sqrt(kappa_drop) b_mu (one mode
# reproduces KerrResonator 'travelling': S21 = 1 - kappa_e chi). A stationary state satisfies P = sum_mu |s_out,mu|^2 +
# kappa_drop E + kappa_i E exactly.
# Normalised (the scaled variables of resonators): tau = (kappa / 2) t, psi = b sqrt(|K| / (kappa / 2)) (|psi|^2 = u),
# f = sqrt(kappa_e P |K| / (kappa / 2)^3) (f^2 = p), zeta = sign(K) Delta / (kappa / 2) (= d; for optical Kerr K < 0
# zeta = 2 (omega0 - omega_p) / kappa, the literature's zeta_0 / alpha: solitons at zeta > 0), d_mu = D_int(mu) / (kappa
# / 2), s = sign(K), theta_th = Delta_th / (kappa / 2), r = G / |K|, ell = 1 (the loss; other values only for checks):
#   dpsi_mu/dtau = [j (d_mu - s zeta + theta_th) - ell] psi_mu + j s (1 + tau_s mu D1) [psi M]_mu + f delta_mu0
# with theta = D1 T in [0, 2 pi) and psi(theta) = sum psi_mu exp(j mu theta): spectra are stored in FFT order (numpy
# fft with norm='forward': psi_mu = fft(psi(theta)) / N; fft_mode_numbers gives mu per entry; fftshift for plots).
# Literature form (exp(-i omega t), Herr 2014, Chembo & Menyuk 2013, Coen 2013): for s = -1 our psi_mu is the complex
# conjugate of theirs at the same mu (line powers equal; their co-moving angle phi = -theta), so
#   d psi'/dtau = -(1 + j zeta) psi' + j (d2 / 2) d^2 psi'/dtheta^2 + j |psi'|^2 psi' + f   (d2 = D2 / (kappa / 2))
# carries over with phases conjugated. For s = +1 the conjugate field obeys the same form with D_int -> -D_int: the
# canonical even dispersion is e_mu = -s (d_mu + d_-mu) / 2, canonical d2 = -s D2 / (kappa / 2), and bright solitons
# need K D2 < 0 (optics: anomalous D2 > 0).
# Closed forms (canonical): homogeneous rho = |psi_0|^2 from rho [ell^2 + (c rho - zeta)^2] = f^2, c = 1 + s r (thermal
# at equilibrium; resonators.scaled_roots), psi_0 = f / (ell - j s (c rho - zeta)). Sidebands +-mu of it grow at
# -ell + Re sqrt(rho^2 - k_mu^2), k_mu = zeta_eff + e_mu - 2 rho, zeta_eff = zeta - s r rho (thermal frozen on the fast
# scale); mode mu is unstable for rho in ((2 c_mu -+ sqrt(c_mu^2 - 3 ell^2)) / 3), c_mu = zeta + e_mu > sqrt(3) ell: the
# threshold rho = 1 (f^2 = 1 at zeta = 1) where some c_mu = 2. Bright soliton (lossless, unpumped limit):
#   psi ~ psi_bg + sqrt(2 zeta) sech(theta / w) exp(j phi0),  w = sqrt(d2 / (2 zeta)),  cos phi0 = sqrt(8 zeta) / (pi f)
# (existence zeta <= pi^2 f^2 / 8); line powers ~ sech^2(pi w mu / 2) (3 dB width 2 SECH_FWHM / (pi w) lines, tail
# decay exp(-pi w |mu|)); both signs of phi0 solve the balance (the stable and the unstable soliton).
# Integrator: ERK4(3)-IP (Balac & Mahe 2013): the linear part L_mu = -ell + j (d_mu + scalar) exactly in the
# interaction picture, scalar = -s zeta(tau_mid) + theta_th (the sweep at the step midpoint, the thermal shift at the
# step start: second order in the sweep rate), RK4 on N = the rest, an embedded third-order solution from the FSAL stage
# N(A4) for the local error (rms over the lines relative to the rms field, the worst of a batch), h *= clip(0.9
# (tol / err)^(1/4), 0.2, 2). Four N evaluations (two FFTs each, four with Raman) per step. tolerance None: fixed steps.
# Newton (steady_state): unknowns Re / Im psi(theta) (the Kerr part of the Jacobian is diagonal there, the linear part
# a dense circulant from its Fourier multiplier), plus a frame velocity v (R + v dpsi/dtheta = 0: a stationary pattern
# moving at v in theta per tau, line spacing D1 - v kappa / 2) with the pin Re <psi_ref', psi - psi_ref> = 0 for every
# non-uniform state (removes the translation null space; v = 0 for even dispersion without Raman). Dense LU of 2N (+1):
# N up to ~2000. Thermal enters the residual at equilibrium (theta_th = r sum |psi_mu|^2); 'stable' is the fast
# stability with theta_th frozen (largest real part of the Jacobian's eigenvalues <= STABILITY_TOLERANCE; the
# translation mode sits at 0).
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import HBAR
from .envelope import SECH_FWHM
from .resonators import scaled_roots

SILICA_RAMAN_FRACTION = 0.18
SILICA_RAMAN_TIMES = (12.2e-15, 32e-15)   # s: tau1 (1 / oscillation rate) and tau2 (decay) of the silica h_R
STABILITY_TOLERANCE = 1e-6   # largest eigenvalue real part [kappa / 2] counted as stable (the translation mode is 0)
_FORWARD = 'forward'
_SAFETY = 0.9                # step controller
_GROWTH_LIMIT = 2.0
_SHRINK_LIMIT = 0.2
_LANDING = 1e-6              # a remaining interval within (1 + this) of the step is taken whole
_UNIFORM = 1e-8              # rms(dpsi/dtheta) / rms(psi) below which a guess is uniform (no frame velocity)
_COLLAPSED = 1e-6            # (max - min) / max of |psi|^2 below which a converged state counts as homogeneous
_DINT_ZERO = 1e-12           # |D_int(0)| / max |D_int| accepted as 0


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


def _rms(values):
    """Root mean square of |values| along the last axis."""
    return np.sqrt(np.mean(values.real * values.real + values.imag * values.imag, axis=-1))


def _sech(x):
    decay = np.exp(-np.abs(x))
    return 2.0 * decay / (1.0 + decay * decay)


# ---- dispersion, Raman and Kerr inputs ----
def fft_mode_numbers(n_modes) -> np.ndarray:
    """Mode numbers mu (int64) of the n entries of a spectrum in FFT order: 0, 1, ..., -2, -1 (numpy fftfreq x n; even
    n holds -n/2, not +n/2)."""
    n = int(n_modes)
    if n < 4:
        raise ValueError(f'fft_mode_numbers: needs >= 4 modes, got {n_modes!r}')
    return np.rint(np.fft.fftfreq(n, 1.0 / n)).astype(np.int64)


def integrated_dispersion(mode_numbers, d2, d3=0.0, d4=0.0) -> np.ndarray:
    """D_int(mu) = D2 mu^2 / 2 + D3 mu^3 / 6 + D4 mu^4 / 24 [rad/s, or normalised when the D's are]; D2 > 0 is
    anomalous (FSR growing with mu)."""
    mu = np.asarray(mode_numbers, dtype=np.float64)
    return (_finite('d2', d2) * mu ** 2 / 2.0 + _finite('d3', d3) * mu ** 3 / 6.0
            + _finite('d4', d4) * mu ** 4 / 24.0)


def dispersion_from_resonances(mode_numbers, angular_frequencies) -> dict:
    """{'omega0', 'd1' (omega_1 - omega_-1) / 2, 'dint' omega_mu - omega0 - d1 mu (input order)} [rad/s] from the cold
    resonances of one mode family (a mode solver's or a measured table; modes -1, 0, 1 required). Avoided crossings stay
    in the table: they enter the LLE only through D_int."""
    mu = np.asarray(mode_numbers)
    omega = np.asarray(angular_frequencies, dtype=np.float64)
    if mu.ndim != 1 or mu.shape != omega.shape or not np.all(np.isfinite(omega)):
        raise ValueError('dispersion_from_resonances: needs matching 1D mode numbers and finite frequencies')
    if not np.array_equal(mu, np.rint(mu)) or np.unique(mu).size != mu.size:
        raise ValueError('dispersion_from_resonances: mode numbers must be distinct integers')
    mu = np.rint(mu).astype(np.int64)
    found = {int(m): i for i, m in enumerate(mu)}
    if not all(m in found for m in (-1, 0, 1)):
        raise ValueError('dispersion_from_resonances: needs the modes -1, 0 and 1 (the pumped mode and its neighbours)')
    omega0 = float(omega[found[0]])
    d1 = 0.5 * float(omega[found[1]] - omega[found[-1]])
    return {'omega0': omega0, 'd1': d1, 'dint': omega - omega0 - d1 * mu}


def raman_spectrum(angular_frequency, times=SILICA_RAMAN_TIMES):
    """H(Omega) = int h_R(t) exp(-j Omega t) dt of the two-time response h_R = (tau1^2 + tau2^2) / (tau1 tau2^2)
    exp(-t / tau2) sin(t / tau1) (H(0) = 1) at offsets Omega [rad/s] from the carrier (default silica times [s])."""
    tau1, tau2 = (_positive('raman tau1', times[0]), _positive('raman tau2', times[1]))
    a, b = 1.0 / tau2, 1.0 / tau1
    omega = np.asarray(angular_frequency, dtype=np.float64)
    return (a * a + b * b) / ((a + 1j * omega) ** 2 + b * b)


def raman_delay(times=SILICA_RAMAN_TIMES) -> float:
    """First moment int t h_R(t) dt = 2 a / (a^2 + b^2) [s] of the two-time response (a = 1 / tau2, b = 1 / tau1);
    T_R = f_R x this sets the Raman shift rate."""
    a, b = 1.0 / _positive('raman tau2', times[1]), 1.0 / _positive('raman tau1', times[0])
    return 2.0 * a / (a * a + b * b)


def kerr_from_nonlinear_index(omega0, n2, effective_area, group_index, d1) -> float:
    """K = -omega0 n2 D1 / (2 pi n_g A_eff) [rad/s per J]: the shift per stored energy of a ring with nonlinear index n2
    [m^2/W], effective area A_eff [m^2], group index n_g and D1 [rad/s] (energy-normalised, so v_g^2 / L: K = -gamma
    v_g D1 / (2 pi)); n2 > 0 gives K < 0."""
    return (-_positive('omega0', omega0) * _finite('n2', n2) * _positive('d1', d1)
            / (2.0 * math.pi * _positive('group_index', group_index) * _positive('effective_area', effective_area)))


def kerr_from_gamma(gamma, group_velocity, d1) -> float:
    """K = -gamma v_g D1 / (2 pi) [rad/s per J] from the waveguide nonlinear coefficient gamma [1/(W m)] (optics sign:
    gamma = omega0 n2 / (c A_eff) > 0 for n2 > 0; the envelope module's gamma has the same sign), v_g [m/s], D1."""
    return -_finite('gamma', gamma) * _positive('group_velocity', group_velocity) * _positive('d1', d1) / (2.0 * math.pi)


def kerr_from_photon_coefficient(g, omega0) -> float:
    """K = -g / (hbar omega0) [rad/s per J] from the single-photon Kerr frequency shift g [rad/s] of the literature
    (g > 0 lowers the resonance, n2 > 0)."""
    return -_finite('g', g) / (HBAR * _positive('omega0', omega0))


def soliton_approximation(zeta, drive, d2) -> dict:
    """Leading-order bright soliton of the canonical normalised LLE (module header) at detuning zeta > 0, drive f and
    canonical d2 = -sign(K) D2 / (kappa / 2) > 0: {'peak' 2 zeta (|psi - psi_bg|^2), 'width' w [rad of theta], 'fwhm'
    SECH_FWHM w (of |psi|^2), 'energy' 2 zeta w / pi (sum of its line energies), 'bandwidth' 2 SECH_FWHM / (pi w) (3 dB
    width of the line powers, in lines), 'tail_decay' pi w (ln line power drop per line), 'phase' phi0 (NaN beyond
    existence), 'max_detuning' pi^2 f^2 / 8}. Accuracy O(1 / zeta)."""
    zeta, drive = _positive('zeta', zeta), _positive('drive', drive)
    d2 = _finite('d2', d2)
    if d2 <= 0.0:
        raise ValueError(f'soliton_approximation: no bright soliton for canonical d2 = {d2:.4g} <= 0 (needs K D2 < 0: '
                         'anomalous D2 > 0 for n2 > 0)')
    width = math.sqrt(d2 / (2.0 * zeta))
    cosine = math.sqrt(8.0 * zeta) / (math.pi * drive)
    return {'peak': 2.0 * zeta, 'width': width, 'fwhm': SECH_FWHM * width, 'energy': 2.0 * zeta * width / math.pi,
            'bandwidth': 2.0 * SECH_FWHM / (math.pi * width), 'tail_decay': math.pi * width,
            'phase': math.acos(cosine) if cosine <= 1.0 else math.nan,
            'max_detuning': math.pi ** 2 * drive * drive / 8.0}


# ---- the normalised equation ----
@dataclass(frozen=True, eq=False)
class NormalisedLLE:
    """The normalised LLE (module header) of N lines: dispersion d_mu = D_int(mu) / (kappa / 2) in FFT order (d_0 = 0),
    drive f >= 0, kerr_sign s = sign(K), loss ell (1; 0 only for conservation checks), Raman fraction f_R with its
    multiplier H(mu D1) (FFT order, H(0) = 1), shock factors 1 + tau_s mu D1 (FFT order, > 0) or None, thermal_ratio r
    = G / |K| and thermal_time (tau_th kappa / 2; inf: the thermal shift stays at its start value in time, Newton still
    takes its equilibrium). Spectra are (..., N) complex in FFT order, fields psi(theta) on theta_n = 2 pi n / N."""
    dispersion: object
    drive: float = 0.0
    kerr_sign: float = -1.0
    loss: float = 1.0
    raman_fraction: float = 0.0
    raman_spectrum: object = None
    shock: object = None
    thermal_ratio: float = 0.0
    thermal_time: float = math.inf

    def __post_init__(self):
        dispersion = np.array(self.dispersion, dtype=np.float64).reshape(-1)
        if dispersion.size < 4 or not np.all(np.isfinite(dispersion)):
            raise ValueError('NormalisedLLE: dispersion must hold >= 4 finite values (FFT order)')
        if dispersion[0] != 0.0:
            raise ValueError(f'NormalisedLLE: dispersion[0] = {dispersion[0]!r}: D_int(0) must be 0 (fold a shift of '
                             'the pumped mode into the detuning)')
        dispersion.setflags(write=False)
        object.__setattr__(self, 'dispersion', dispersion)
        n = dispersion.size
        _nonnegative('drive', self.drive)
        if self.kerr_sign not in (1.0, -1.0):
            raise ValueError(f'NormalisedLLE: kerr_sign must be +1 or -1, got {self.kerr_sign!r}')
        _nonnegative('loss', self.loss)
        fraction = _nonnegative('raman_fraction', self.raman_fraction)
        if fraction > 1.0:
            raise ValueError(f'NormalisedLLE: raman_fraction must be in [0, 1], got {fraction!r}')
        spectrum = None
        if fraction > 0.0:
            if self.raman_spectrum is None:
                raise ValueError('NormalisedLLE: raman_fraction > 0 needs raman_spectrum (H(mu D1) in FFT order)')
            spectrum = np.array(self.raman_spectrum, dtype=np.complex128).reshape(-1)
            if spectrum.size != n or not np.all(np.isfinite(spectrum)) or abs(spectrum[0] - 1.0) > 1e-9:
                raise ValueError(f'NormalisedLLE: raman_spectrum must hold {n} finite values with H(0) = 1')
            spectrum.setflags(write=False)
        object.__setattr__(self, 'raman_spectrum', spectrum)
        shock = None
        if self.shock is not None:
            shock = np.array(self.shock, dtype=np.float64).reshape(-1)
            if shock.size != n or not np.all(np.isfinite(shock)) or np.any(shock <= 0.0):
                raise ValueError(f'NormalisedLLE: shock must hold {n} finite factors > 0 (1 + tau_s mu D1: the grid '
                                 'reaches beyond the carrier otherwise)')
            shock.setflags(write=False)
        object.__setattr__(self, 'shock', shock)
        _finite('thermal_ratio', self.thermal_ratio)
        if not float(self.thermal_time) > 0.0:
            raise ValueError(f'NormalisedLLE: thermal_time must be > 0 (inf allowed), got {self.thermal_time!r}')
        factor = 1j * self.kerr_sign * (shock if shock is not None else 1.0)
        object.__setattr__(self, '_factor', factor)

    # ---- grids ----
    @property
    def n_modes(self) -> int:
        return self.dispersion.size

    @property
    def mode_numbers(self) -> np.ndarray:
        return fft_mode_numbers(self.n_modes)

    @property
    def angles(self) -> np.ndarray:
        """theta_n = 2 pi n / N [rad] of the field samples (fast time T = theta / D1)."""
        return 2.0 * math.pi * np.arange(self.n_modes) / self.n_modes

    def field(self, spectrum):
        """psi(theta) (..., N) of a spectrum (..., N) in FFT order."""
        return np.fft.ifft(np.asarray(spectrum, dtype=np.complex128), axis=-1, norm=_FORWARD)

    def spectrum(self, field):
        """Lines psi_mu (..., N, FFT order) of a field psi(theta) (..., N)."""
        return np.fft.fft(np.asarray(field, dtype=np.complex128), axis=-1, norm=_FORWARD)

    def even_dispersion(self) -> np.ndarray:
        """Canonical even dispersion e_mu = -s (d_mu + d_-mu) / 2 (FFT order; the Nyquist line pairs with itself)."""
        mirrored = self.dispersion[(-np.arange(self.n_modes)) % self.n_modes]
        return -self.kerr_sign * 0.5 * (self.dispersion + mirrored)

    @property
    def second_order_dispersion(self) -> float:
        """Canonical d2 = -s (d_1 + d_-1) (> 0: bright solitons)."""
        return -self.kerr_sign * float(self.dispersion[1] + self.dispersion[-1])

    # ---- right-hand side ----
    def _raman_response(self, intensity):
        spectrum = np.fft.fft(intensity, axis=-1, norm=_FORWARD)
        spectrum *= self.raman_spectrum
        return np.fft.ifft(spectrum, axis=-1, norm=_FORWARD).real

    def _nonlinear(self, spectrum):
        """j s (shock) [psi M]_mu + f delta_mu0 (spectral, FFT order)."""
        field = np.fft.ifft(spectrum, axis=-1, norm=_FORWARD)
        weight = field.real * field.real + field.imag * field.imag
        if self.raman_fraction > 0.0:
            weight = (1.0 - self.raman_fraction) * weight + self.raman_fraction * self._raman_response(weight)
        field *= weight
        result = np.fft.fft(field, axis=-1, norm=_FORWARD)
        result *= self._factor
        result[..., 0] += self.drive
        return result

    def rate(self, spectrum, zeta, thermal=None, velocity=0.0):
        """dpsi_mu/dtau (..., N) at detuning zeta (broadcast over the batch) with thermal shift theta_th (None: the
        equilibrium r sum |psi_mu|^2), plus v j mu psi_mu in a frame moving at `velocity` [rad of theta per tau] (zero
        at a steady state of that frame)."""
        spectrum = np.asarray(spectrum, dtype=np.complex128)
        if spectrum.shape[-1] != self.n_modes:
            raise ValueError(f'NormalisedLLE.rate: spectra need {self.n_modes} lines along the last axis')
        if thermal is None:
            thermal = self.thermal_ratio * np.sum(spectrum.real ** 2 + spectrum.imag ** 2, axis=-1)
        scalar = np.asarray(-self.kerr_sign * np.asarray(zeta, dtype=np.float64)
                            + np.asarray(thermal, dtype=np.float64))
        multiplier = -self.loss + 1j * (self.dispersion + _finite('velocity', velocity) * self.mode_numbers)
        return (multiplier + 1j * scalar[..., None]) * spectrum + self._nonlinear(spectrum)

    # ---- homogeneous state and modulational instability ----
    def homogeneous(self, zeta) -> dict:
        """Homogeneous (single-line) steady states at detunings zeta (thermal at equilibrium): {'rho' (..., 3) |psi_0|^2
        lower / middle / upper (one root: lower = upper, middle NaN), 'amplitude' (..., 3) psi_0, 'thermal' r rho}."""
        zeta = np.asarray(zeta, dtype=np.float64)
        if not np.all(np.isfinite(zeta)):
            raise ValueError('NormalisedLLE.homogeneous: zeta must be finite')
        ell = self.loss
        if ell <= 0.0:
            raise ValueError('NormalisedLLE.homogeneous: needs loss > 0 (no steady state without damping)')
        f2 = self.drive * self.drive
        c = 1.0 + self.kerr_sign * self.thermal_ratio
        if c == 0.0:
            rho = np.repeat(np.asarray(f2 / (ell * ell + zeta * zeta))[..., None], 3, axis=-1)
            rho[..., 1] = np.nan
        else:
            u = scaled_roots(math.copysign(1.0, c) * zeta / ell, np.full(zeta.shape, abs(c) * f2 / ell ** 3))
            rho = (u * (ell / abs(c))).reshape(zeta.shape + (3,))
        with np.errstate(invalid='ignore'):
            amplitude = self.drive / (ell - 1j * self.kerr_sign * (c * rho - zeta[..., None]))
        return {'rho': rho, 'amplitude': amplitude, 'thermal': self.thermal_ratio * rho}

    def uniform_spectrum(self, amplitude):
        """The spectrum (N,) holding psi_0 = amplitude only."""
        spectrum = np.zeros(self.n_modes, dtype=np.complex128)
        spectrum[0] = complex(amplitude)
        return spectrum

    def sideband_gain(self, zeta, rho):
        """Growth rates (N,) [kappa / 2] of the line pairs +-mu about the homogeneous state |psi_0|^2 = rho at detuning
        zeta: -ell + Re sqrt(rho^2 - k_mu^2), k_mu = zeta - s r rho + e_mu - 2 rho (FFT order; entry 0 is the
        homogeneous mode's own, > 0 on the middle branch)."""
        rho = _nonnegative('rho', rho)
        kappa = _finite('zeta', zeta) - self.kerr_sign * self.thermal_ratio * rho + self.even_dispersion() - 2.0 * rho
        return -self.loss + np.sqrt(rho * rho - kappa * kappa + 0j).real

    def modulational_instability(self, zeta) -> dict:
        """Unstable windows of the homogeneous state at detuning zeta (taken as the effective detuning: thermal not
        included): {'mode_numbers' 1..N/2, 'rho_low' / 'rho_high' per mode (NaN: never unstable), 'threshold_rho' the
        lowest rho_low, 'threshold_power' f^2 = rho (ell^2 + (rho - zeta)^2) there (the scaled pump of resonators; on
        whichever homogeneous branch holds that rho), 'first_sideband' its mode}. NaN / 0 when no line can grow."""
        zeta = _finite('zeta', zeta)
        ell = self.loss
        modes = np.arange(1, self.n_modes // 2 + 1)
        c = zeta + self.even_dispersion()[modes % self.n_modes]
        disc = c * c - 3.0 * ell * ell
        open_window = disc > 0.0
        root = np.sqrt(np.where(open_window, disc, 0.0))
        low = np.where(open_window, (2.0 * c - root) / 3.0, np.nan)
        high = np.where(open_window, (2.0 * c + root) / 3.0, np.nan)
        low = np.where(high > 0.0, np.maximum(low, 0.0), np.nan)
        high = np.where(np.isfinite(low), high, np.nan)
        if not np.any(np.isfinite(low)):
            return {'mode_numbers': modes, 'rho_low': low, 'rho_high': high, 'threshold_rho': math.nan,
                    'threshold_power': math.nan, 'first_sideband': 0}
        index = int(np.nanargmin(low))
        rho = float(low[index])
        return {'mode_numbers': modes, 'rho_low': low, 'rho_high': high, 'threshold_rho': rho,
                'threshold_power': rho * (ell * ell + (rho - zeta) ** 2), 'first_sideband': int(modes[index])}

    # ---- Newton steady states ----
    def _jacobian(self, psi, zeta, velocity, thermal, coupled_thermal) -> np.ndarray:
        """Real (2N, 2N) Jacobian of the theta-space residual (Re, Im) by (Re psi, Im psi)."""
        n = self.n_modes
        s = self.kerr_sign
        index = np.subtract.outer(np.arange(n), np.arange(n)) % n
        diagonal = np.diag_indices(n)
        multiplier = -self.loss + 1j * (self.dispersion - s * zeta + thermal + velocity * self.mode_numbers)
        a_block = np.fft.ifft(multiplier)[index]   # circulant: (C psi)_n = sum_k c_(n-k) psi_k, c = ifft(multiplier)
        b_block = 1j * a_block
        intensity = psi.real * psi.real + psi.imag * psi.imag
        twice_re, twice_im = 2.0 * psi.real, 2.0 * psi.imag
        coefficient = 1j * s
        shock = None if self.shock is None else np.fft.ifft(self.shock)[index]
        if self.raman_fraction > 0.0:
            fraction = self.raman_fraction
            weight = (1.0 - fraction) * intensity + fraction * self._raman_response(intensity)
            mixing = fraction * np.fft.ifft(self.raman_spectrum).real[index]
            mixing[diagonal] += 1.0 - fraction
            mixing = psi[:, None] * mixing
            p_block = coefficient * mixing * twice_re[None, :]
            q_block = coefficient * mixing * twice_im[None, :]
            p_block[diagonal] += coefficient * weight
            q_block[diagonal] += coefficient * 1j * weight
            if shock is not None:
                p_block, q_block = shock @ p_block, shock @ q_block
            a_block += p_block
            b_block += q_block
        else:
            p_diagonal = coefficient * (intensity + psi * twice_re)
            q_diagonal = coefficient * (1j * intensity + psi * twice_im)
            if shock is not None:
                a_block += shock * p_diagonal[None, :]
                b_block += shock * q_diagonal[None, :]
            else:
                a_block[diagonal] += p_diagonal
                b_block[diagonal] += q_diagonal
        if coupled_thermal and self.thermal_ratio != 0.0:
            scale = 1j * self.thermal_ratio / n
            a_block += scale * np.outer(psi, twice_re)
            b_block += scale * np.outer(psi, twice_im)
        return np.block([[a_block.real, b_block.real], [a_block.imag, b_block.imag]])

    def stability(self, spectrum, zeta, velocity=0.0) -> dict:
        """Fast linear stability of a steady state (thermal shift frozen at its equilibrium): {'eigenvalues' (2N,)
        [kappa / 2] of the real Jacobian in the frame moving at `velocity`, 'growth' the largest real part, 'stable'
        growth <= STABILITY_TOLERANCE}. Dense eig of 2N: N up to ~1000."""
        spectrum = np.asarray(spectrum, dtype=np.complex128).reshape(-1)
        if spectrum.size != self.n_modes:
            raise ValueError(f'NormalisedLLE.stability: needs {self.n_modes} lines')
        thermal = self.thermal_ratio * float(np.sum(np.abs(spectrum) ** 2))
        jacobian = self._jacobian(self.field(spectrum), _finite('zeta', zeta), _finite('velocity', velocity), thermal,
                                  False)
        eigenvalues = np.linalg.eigvals(jacobian)
        growth = float(np.max(eigenvalues.real))
        return {'eigenvalues': eigenvalues, 'growth': growth, 'stable': growth <= STABILITY_TOLERANCE}

    def steady_state(self, guess, zeta, moving=None, velocity=0.0, tolerance=1e-10, max_iterations=50,
                     stability=False) -> dict:
        """Newton (module header) from a guess spectrum (N,) at detuning zeta. moving: None = a frame velocity unknown
        with a translation pin when the guess is not uniform, True / False to force; velocity its start. Converged when
        rms(residual) <= tolerance f. {'spectrum' (N,), 'zeta', 'velocity', 'iterations', 'residual' (relative to f),
        'peak' max |psi|^2, 'energy' sum |psi_mu|^2, 'thermal' theta_th; with stability: 'growth', 'stable',
        'eigenvalues'}. RuntimeError when Newton (with step halving) does not converge."""
        if not self.drive > 0.0 or not self.loss > 0.0:
            raise ValueError('NormalisedLLE.steady_state: needs drive > 0 and loss > 0')
        spectrum = np.array(guess, dtype=np.complex128).reshape(-1)
        if spectrum.size != self.n_modes or not np.all(np.isfinite(spectrum)):
            raise ValueError(f'NormalisedLLE.steady_state: the guess needs {self.n_modes} finite lines')
        zeta = _finite('zeta', zeta)
        n = self.n_modes
        derivative_multiplier = 1j * self.mode_numbers
        psi = self.field(spectrum)
        reference_derivative = self.field(derivative_multiplier * spectrum)
        if moving is None:
            moving = bool(_rms(reference_derivative) > _UNIFORM * max(float(_rms(psi)), 1e-300))
        velocity = _finite('velocity', velocity) if moving else 0.0
        if moving:
            pin = np.concatenate([reference_derivative.real, reference_derivative.imag])
            norm = float(np.linalg.norm(pin))
            if norm == 0.0:
                raise ValueError('NormalisedLLE.steady_state: a uniform guess has no translation to pin (moving=False)')
            pin /= norm
            reference = np.concatenate([psi.real, psi.imag])
        scale = self.drive

        def residual_of(field, frame):
            return self.field(self.rate(self.spectrum(field), zeta, velocity=frame))

        residual = residual_of(psi, velocity)
        error = float(_rms(residual))
        iteration = 0
        while error > tolerance * scale:
            if iteration == max_iterations:
                raise RuntimeError(f'NormalisedLLE.steady_state: Newton did not converge in {max_iterations} iterations '
                                   f'at zeta = {zeta:.6g} (rms residual / f = {error / scale:.3g}); start nearer or '
                                   'continue in smaller detuning steps')
            iteration += 1
            thermal = self.thermal_ratio * float(np.mean(np.abs(psi) ** 2))
            jacobian = self._jacobian(psi, zeta, velocity, thermal, True)
            right = -np.concatenate([residual.real, residual.imag])
            if moving:
                column = self.field(derivative_multiplier * self.spectrum(psi))
                bordered = np.zeros((2 * n + 1, 2 * n + 1))
                bordered[:2 * n, :2 * n] = jacobian
                bordered[:2 * n, 2 * n] = np.concatenate([column.real, column.imag])
                bordered[2 * n, :2 * n] = pin
                jacobian = bordered
                right = np.append(right, -float(pin @ (np.concatenate([psi.real, psi.imag]) - reference)))
            try:
                step = np.linalg.solve(jacobian, right)
            except np.linalg.LinAlgError as error_singular:
                raise RuntimeError(f'NormalisedLLE.steady_state: singular Jacobian at zeta = {zeta:.6g} (a fold, or a '
                                   'uniform state solved as moving)') from error_singular
            change = step[:n] + 1j * step[n:2 * n]
            change_velocity = float(step[2 * n]) if moving else 0.0
            length = 1.0
            for _ in range(12):
                trial = psi + length * change
                trial_velocity = velocity + length * change_velocity
                trial_residual = residual_of(trial, trial_velocity)
                trial_error = float(_rms(trial_residual))
                if math.isfinite(trial_error) and (trial_error < error or trial_error <= tolerance * scale):
                    break
                length *= 0.5
            else:
                raise RuntimeError(f'NormalisedLLE.steady_state: Newton stalled at zeta = {zeta:.6g} (rms residual / '
                                   f'f = {error / scale:.3g}); start nearer')
            psi, velocity, residual, error = trial, trial_velocity, trial_residual, trial_error
        spectrum = self.spectrum(psi)
        intensity = np.abs(psi) ** 2
        energy = float(np.sum(np.abs(spectrum) ** 2))
        result = {'spectrum': spectrum, 'zeta': zeta, 'velocity': velocity, 'iterations': iteration,
                  'residual': error / scale, 'peak': float(np.max(intensity)), 'energy': energy,
                  'contrast': float((np.max(intensity) - np.min(intensity)) / max(np.max(intensity), 1e-300)),
                  'thermal': self.thermal_ratio * energy, 'moving': moving}
        if stability:
            result.update(self.stability(spectrum, zeta, velocity))
        return result

    def soliton_guess(self, zeta, phase_sign=1.0, position=0.0):
        """Spectrum (N,) of the sech approximation on the lower homogeneous root at detuning zeta (module header;
        canonical form, conjugated for s = +1), phase exp(j phase_sign phi0), centred at theta = position. ValueError
        without a bright soliton (canonical d2 <= 0, zeta <= 0) or beyond the approximate existence pi^2 f^2 / 8."""
        zeta = _finite('zeta', zeta)
        approximation = soliton_approximation(zeta, self.drive, self.second_order_dispersion)
        if not math.isfinite(approximation['phase']):
            raise ValueError(f'NormalisedLLE.soliton_guess: zeta = {zeta:.4g} beyond the approximate existence limit '
                             f'pi^2 f^2 / 8 = {approximation["max_detuning"]:.4g}')
        rho = float(self.homogeneous(zeta)['rho'][0])
        c = 1.0 + self.kerr_sign * self.thermal_ratio
        background = self.drive / (self.loss + 1j * (c * rho - zeta))   # canonical (s = -1) lower root
        offset = (self.angles - float(position) + math.pi) % (2.0 * math.pi) - math.pi
        canonical = background + (math.sqrt(2.0 * zeta) * _sech(offset / approximation['width'])
                                  * np.exp(1j * math.copysign(1.0, phase_sign) * approximation['phase']))
        return self.spectrum(canonical if self.kerr_sign < 0.0 else np.conj(canonical))

    def roll_guess(self, zeta, mode_number, amplitude=0.5):
        """Spectrum (N,) of a Turing roll guess: the lower homogeneous root times 1 + amplitude cos(mu theta). Rolls far
        from it: integrate from the homogeneous state plus noise until settled, then polish with steady_state."""
        mode = int(mode_number)
        if not 1 <= mode < self.n_modes // 2:
            raise ValueError(f'NormalisedLLE.roll_guess: mode_number must be in [1, {self.n_modes // 2 - 1}]')
        psi0 = complex(self.homogeneous(_finite('zeta', zeta))['amplitude'][0])
        return self.spectrum(psi0 * (1.0 + _finite('amplitude', amplitude) * np.cos(mode * self.angles)))

    def soliton(self, zeta, stability=True, tolerance=1e-10, max_iterations=50) -> dict:
        """One bright soliton at detuning zeta: Newton from the sech guesses with +phi0 and -phi0 (the stable and the
        unstable soliton); returns the stable one with the larger peak (without stability: the larger peak) and the
        others under 'alternatives'. RuntimeError when neither converges to a localised state."""
        found = []
        for sign in (1.0, -1.0):
            try:
                state = self.steady_state(self.soliton_guess(zeta, sign), zeta, moving=True, tolerance=tolerance,
                                          max_iterations=max_iterations, stability=stability)
            except RuntimeError:
                continue
            if state['contrast'] > _COLLAPSED:
                state['phase_sign'] = sign
                found.append(state)
        if not found:
            raise RuntimeError(f'NormalisedLLE.soliton: Newton reached no soliton from the sech guesses at zeta = '
                               f'{float(zeta):.6g} (f = {self.drive:.6g}); try a detuning nearer pi^2 f^2 / 8')
        found.sort(key=lambda state: (bool(state.get('stable', True)), state['peak']), reverse=True)
        best = found[0]
        best['alternatives'] = found[1:]
        return best

    def continue_detuning(self, state, stop, step=0.5, min_step=1e-3, tolerance=1e-10, max_points=10000,
                          stability=False, max_iterations=20) -> dict:
        """Natural continuation of a steady state (steady_state / soliton result) in zeta towards `stop`: secant
        predictor, Newton corrector (at most max_iterations each), the step halved on failure down to min_step and
        regrown to `step`. {'zeta' (n,),
        'spectra' (n, N), 'velocity', 'peak', 'energy', 'stable' (n,) or None, 'ended': 'stop' | 'fold' (no
        convergence below min_step: a fold or the end of the branch, within min_step) | 'collapsed' (the state became
        homogeneous)}."""
        step, min_step = _positive('step', step), _positive('min_step', min_step)
        stop = _finite('stop', stop)
        current = dict(state)
        moving = bool(current.get('moving', True))
        direction = math.copysign(1.0, stop - current['zeta'])
        points = [current]
        previous = None
        size = step
        ended = 'stop'
        while (stop - current['zeta']) * direction > 0.0:
            if len(points) >= max_points:
                raise RuntimeError(f'NormalisedLLE.continue_detuning: max_points = {max_points} reached')
            trial = min(size, (stop - current['zeta']) * direction)
            zeta = current['zeta'] + direction * trial
            guess, velocity = current['spectrum'], current['velocity']
            if previous is not None:
                ratio = (zeta - current['zeta']) / (current['zeta'] - previous['zeta'])
                guess = guess + ratio * (current['spectrum'] - previous['spectrum'])
                velocity = velocity + ratio * (current['velocity'] - previous['velocity'])
            try:
                new = self.steady_state(guess, zeta, moving=moving, velocity=velocity, tolerance=tolerance,
                                        max_iterations=max_iterations, stability=stability)
            except RuntimeError:
                size = 0.5 * trial
                if size < min_step:
                    ended = 'fold'
                    break
                continue
            if moving and new['contrast'] <= _COLLAPSED:
                ended = 'collapsed'
                break
            points.append(new)
            previous, current = current, new
            size = min(step, 2.0 * trial)
        return {'zeta': np.array([point['zeta'] for point in points]),
                'spectra': np.array([point['spectrum'] for point in points]),
                'velocity': np.array([point['velocity'] for point in points]),
                'peak': np.array([point['peak'] for point in points]),
                'energy': np.array([point['energy'] for point in points]),
                'stable': (np.array([point.get('stable') for point in points]) if stability else None),
                'ended': ended}

    def soliton_existence(self, zeta, step=0.5, min_step=1e-3, low=0.0, high=None, tolerance=1e-10) -> dict:
        """Detuning range of the soliton branch through the soliton at zeta: continuation up to `high` (default 1.5
        pi^2 f^2 / 8 + step) and down to `low`. {'low', 'high' (last converged zeta each way), 'low_ended',
        'high_ended' (continue_detuning 'ended'), 'approximate_high' pi^2 f^2 / 8, 'up', 'down' (the paths), 'start'}.
        The ends are within min_step of the fold where they end with 'fold'."""
        start = self.soliton(zeta, stability=True, tolerance=tolerance)
        approximate = math.pi ** 2 * self.drive ** 2 / 8.0
        high = 1.5 * approximate + step if high is None else _finite('high', high)
        up = self.continue_detuning(start, high, step, min_step, tolerance)
        down = self.continue_detuning(start, _finite('low', low), step, min_step, tolerance)
        return {'low': float(down['zeta'][-1]), 'high': float(up['zeta'][-1]), 'low_ended': down['ended'],
                'high_ended': up['ended'], 'approximate_high': approximate, 'up': up, 'down': down, 'start': start}

    # ---- time integration ----
    def integrate(self, initial, duration, zeta, zeta_stop=None, max_step=0.05, tolerance=1e-8, record_times=None,
                  thermal=0.0, trace=True) -> dict:
        """ERK4(3)-IP (module header) of spectra `initial` (..., N) over `duration` [tau]. zeta: a constant (broadcast
        over the batch), a linear sweep to zeta_stop over the duration, or a callable zeta(tau). Steps of at most
        max_step; tolerance None: fixed steps of max_step. record_times [tau] (default: the end) are hit exactly.
        thermal: the start theta_th (broadcast). {'times', 'spectra' (n_rec, ..., N), 'detuning' / 'thermal' at the
        records, 'final', 'final_thermal', 'trace_times', 'trace_energy' sum |psi_mu|^2, 'trace_detuning',
        'trace_thermal' (every accepted step, with trace), 'steps', 'rejected'}."""
        spectrum = np.array(initial, dtype=np.complex128)
        if spectrum.ndim < 1 or spectrum.shape[-1] != self.n_modes or not np.all(np.isfinite(spectrum)):
            raise ValueError(f'NormalisedLLE.integrate: initial spectra need {self.n_modes} finite lines on the last '
                             'axis')
        duration, max_step = _positive('duration', duration), _positive('max_step', max_step)
        if tolerance is not None:
            tolerance = _positive('tolerance', tolerance)
        if callable(zeta):
            if zeta_stop is not None:
                raise ValueError('NormalisedLLE.integrate: zeta_stop goes with a constant start zeta, not a callable')
            detuning = zeta
        elif zeta_stop is None:
            constant = np.asarray(zeta, dtype=np.float64)

            def detuning(tau):
                return constant
        else:
            start, end = np.asarray(zeta, dtype=np.float64), np.asarray(zeta_stop, dtype=np.float64)

            def detuning(tau):
                return start + (end - start) * (tau / duration)
        batch = spectrum.shape[:-1]
        for tau in (0.0, duration):
            value = np.asarray(detuning(tau), dtype=np.float64)
            if not np.all(np.isfinite(value)):
                raise ValueError(f'NormalisedLLE.integrate: zeta must be finite (at tau = {tau:g})')
            np.broadcast_to(value, batch)
        thermal_state = np.array(np.broadcast_to(np.asarray(thermal, dtype=np.float64), batch))
        times = np.array([duration] if record_times is None else record_times, dtype=np.float64).reshape(-1)
        if times.size and (np.any(np.diff(times) < 0.0) or times[0] < 0.0 or times[-1] > duration):
            raise ValueError('NormalisedLLE.integrate: record_times must be sorted within [0, duration]')
        records = np.empty((times.size,) + spectrum.shape, dtype=np.complex128)
        record_detuning = np.empty((times.size,) + batch)
        record_thermal = np.empty((times.size,) + batch)
        targets = np.unique(np.append(times[times > 0.0], duration))
        s = self.kerr_sign
        base = -self.loss + 1j * self.dispersion
        relax = self.thermal_ratio != 0.0 and math.isfinite(self.thermal_time)
        nonlinear = self._nonlinear
        trace_times, trace_energy, trace_detuning, trace_thermal = [], [], [], []

        def energy_of(values):
            return np.sum(values.real * values.real + values.imag * values.imag, axis=-1)

        def store(tau, values):
            for index in np.flatnonzero(times == tau):
                records[index] = values
                record_detuning[index] = np.broadcast_to(detuning(tau), batch)
                record_thermal[index] = thermal_state

        def note(tau, values):
            if trace:
                trace_times.append(tau)
                trace_energy.append(energy_of(values))
                trace_detuning.append(np.broadcast_to(np.asarray(detuning(tau), dtype=np.float64), batch).copy())
                trace_thermal.append(thermal_state.copy())

        tau = 0.0
        store(0.0, spectrum)
        note(0.0, spectrum)
        current = nonlinear(spectrum)
        size = max_step
        steps = rejected = 0
        cached_step, cached_linear = None, None
        floor = 1e-300
        for target in targets:
            while tau < target:
                remaining = target - tau
                landing = remaining <= size * (1.0 + _LANDING)
                h = remaining if landing else size
                if h < 1e-14 * duration:
                    raise RuntimeError(f'NormalisedLLE.integrate: step {h:.3g} underflow at tau = {tau:.6g} (tolerance '
                                       'too tight for the dynamics)')
                if h != cached_step:
                    cached_step, cached_linear = h, np.exp(0.5 * h * base)
                scalar = np.asarray(-s * np.asarray(detuning(tau + 0.5 * h), dtype=np.float64) + thermal_state)
                phase = np.exp(0.5j * h * scalar)
                half = cached_linear * np.reshape(phase, np.shape(phase) + (1,))
                inner = half * spectrum
                k1 = half * current
                k2 = nonlinear(inner + (0.5 * h) * k1)
                k3 = nonlinear(inner + (0.5 * h) * k2)
                k4 = nonlinear(half * (inner + h * k3))
                beta = half * (inner + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3))
                fourth = beta + (h / 6.0) * k4
                k5 = nonlinear(fourth)
                if tolerance is not None:
                    third = beta + (h / 30.0) * (2.0 * k4 + 3.0 * k5)
                    error = float(np.max(_rms(fourth - third) / np.maximum(_rms(fourth), floor)))
                    if not math.isfinite(error) or error > tolerance:
                        rejected += 1
                        factor = _SHRINK_LIMIT if not math.isfinite(error) else \
                            max(_SHRINK_LIMIT, _SAFETY * (tolerance / error) ** 0.25)
                        size = h * factor
                        continue
                    factor = _GROWTH_LIMIT if error == 0.0 else \
                        min(_GROWTH_LIMIT, max(_SHRINK_LIMIT, _SAFETY * (tolerance / error) ** 0.25))
                    size = min(max_step, max(size, h * factor) if landing else h * factor)
                if relax:
                    equilibrium = self.thermal_ratio * energy_of(spectrum)
                    thermal_state = np.asarray(equilibrium + (thermal_state - equilibrium)
                                               * math.exp(-h / self.thermal_time))
                spectrum, current = fourth, k5
                tau = target if landing else tau + h
                steps += 1
                note(tau, spectrum)
            store(target, spectrum)
        result = {'times': times, 'spectra': records, 'detuning': record_detuning, 'thermal': record_thermal,
                  'final': spectrum, 'final_thermal': thermal_state, 'steps': steps, 'rejected': rejected}
        if trace:
            result.update({'trace_times': np.array(trace_times), 'trace_energy': np.array(trace_energy),
                           'trace_detuning': np.array(trace_detuning), 'trace_thermal': np.array(trace_thermal)})
        return result


# ---- the physical ring ----
@dataclass(frozen=True, eq=False)
class MicroringComb:
    """A microring mode family in physical units (module header): omega0 / d1 [rad/s], energy decay rates kappa_i /
    kappa_e (bus, the pump port) / kappa_drop [rad/s], kerr K [rad/s per J] (kerr_from_nonlinear_index / _gamma /
    _photon_coefficient; < 0 for n2 > 0), dint D_int(mu) [rad/s] at mode_numbers (any order; None: FFT order of
    len(dint); the set must be the FFT grid of N lines, e.g. -N/2..N/2-1), Raman fraction and two-time constants [s]
    (silica: SILICA_RAMAN_FRACTION, SILICA_RAMAN_TIMES), shock_time tau_s [s] (1 / omega0: self-steepening), thermal
    shift G [rad/s per J] and its time tau_th [s]. Spectra are stored in FFT order (`mode_numbers`)."""
    omega0: float
    d1: float
    kappa_i: float
    kappa_e: float
    kerr: float
    dint: object
    mode_numbers: object = None
    kappa_drop: float = 0.0
    raman_fraction: float = 0.0
    raman_times: tuple = SILICA_RAMAN_TIMES
    shock_time: float = 0.0
    thermal_shift: float = 0.0
    thermal_time: float = math.inf

    def __post_init__(self):
        _positive('omega0', self.omega0)
        _positive('d1', self.d1)
        _nonnegative('kappa_i', self.kappa_i)
        _positive('kappa_e', self.kappa_e)
        _nonnegative('kappa_drop', self.kappa_drop)
        if _finite('kerr', self.kerr) == 0.0:
            raise ValueError('MicroringComb: kerr = 0 is a linear ring (no comb): give the Kerr shift per energy')
        dint = np.array(self.dint, dtype=np.float64).reshape(-1)
        n = dint.size
        if n < 4 or not np.all(np.isfinite(dint)):
            raise ValueError('MicroringComb: dint must hold >= 4 finite values [rad/s]')
        grid = fft_mode_numbers(n)
        if self.mode_numbers is None:
            modes = grid
        else:
            modes = np.asarray(self.mode_numbers)
            if modes.shape != (n,) or not np.array_equal(modes, np.rint(modes)):
                raise ValueError(f'MicroringComb: mode_numbers must be {n} integers matching dint')
            modes = np.rint(modes).astype(np.int64)
            if not np.array_equal(np.sort(modes), np.sort(grid)):
                raise ValueError(f'MicroringComb: mode_numbers must be the FFT grid of {n} lines ({grid.min()} .. '
                                 f'{grid.max()}); pick that window from a wider table')
        ordered = np.empty(n)
        ordered[modes % n] = dint
        if abs(ordered[0]) > _DINT_ZERO * max(float(np.max(np.abs(ordered))), 1e-300):
            raise ValueError(f'MicroringComb: D_int(0) = {ordered[0]!r} must be 0 (fold a shift of the pumped mode into '
                             'the detuning)')
        ordered[0] = 0.0
        ordered.setflags(write=False)
        object.__setattr__(self, 'dint', ordered)
        object.__setattr__(self, 'mode_numbers', grid)
        fraction = _nonnegative('raman_fraction', self.raman_fraction)
        if fraction > 1.0:
            raise ValueError(f'MicroringComb: raman_fraction must be in [0, 1], got {fraction!r}')
        raman_spectrum(0.0, self.raman_times)
        shock = _nonnegative('shock_time', self.shock_time)
        if np.any(1.0 + shock * grid * self.d1 <= 0.0):
            raise ValueError('MicroringComb: 1 + shock_time mu D1 <= 0 on the grid (lines below zero frequency)')
        _finite('thermal_shift', self.thermal_shift)
        if not float(self.thermal_time) > 0.0:
            raise ValueError(f'MicroringComb: thermal_time must be > 0 (inf allowed), got {self.thermal_time!r}')

    @classmethod
    def from_quality(cls, omega0, d1, kerr, dint, quality_i, quality_e, quality_drop=math.inf, mode_numbers=None,
                     **options):
        """From intrinsic / bus / drop quality factors (kappa = omega0 / Q; inf: none)."""
        omega0 = _positive('omega0', omega0)

        def rate(quality):
            return 0.0 if quality == math.inf else omega0 / _positive('quality factor', quality)
        return cls(omega0, d1, rate(quality_i), rate(quality_e), kerr, dint, mode_numbers, rate(quality_drop),
                   **options)

    # ---- scales ----
    @property
    def kappa(self) -> float:
        return self.kappa_i + self.kappa_e + self.kappa_drop

    @property
    def n_modes(self) -> int:
        return self.dint.size

    @property
    def kerr_sign(self) -> float:
        return math.copysign(1.0, self.kerr)

    @property
    def rate_scale(self) -> float:
        """kappa / 2 [rad/s]: tau = rate_scale t."""
        return 0.5 * self.kappa

    @property
    def energy_scale(self) -> float:
        """(kappa / 2) / |K| [J]: |psi|^2 = 1 shifts the resonance by half a linewidth."""
        return self.rate_scale / abs(self.kerr)

    @property
    def fast_time(self) -> np.ndarray:
        """T_n = 2 pi n / (N D1) [s] of the field samples (one round trip)."""
        return 2.0 * math.pi * np.arange(self.n_modes) / (self.n_modes * self.d1)

    def scaled_detuning(self, detuning):
        """zeta = sign(K) Delta / (kappa / 2) of pump detunings Delta = omega_p - omega0 [rad/s]."""
        return self.kerr_sign * np.asarray(detuning, dtype=np.float64) / self.rate_scale

    def detuning(self, zeta):
        """Delta [rad/s] of scaled detunings zeta."""
        return self.kerr_sign * np.asarray(zeta, dtype=np.float64) * self.rate_scale

    def drive(self, pump_power) -> float:
        """f = sqrt(kappa_e P |K| / (kappa / 2)^3) of the bus pump power P [W]."""
        return math.sqrt(self.kappa_e * _nonnegative('pump_power', pump_power) * abs(self.kerr) / self.rate_scale ** 3)

    def pump_power(self, drive) -> float:
        """P [W] of the normalised drive f."""
        return _nonnegative('drive', drive) ** 2 * self.rate_scale ** 3 / (self.kappa_e * abs(self.kerr))

    def normalised(self, pump_power) -> NormalisedLLE:
        """The NormalisedLLE of this ring at bus pump power P [W]."""
        frequencies = self.mode_numbers * self.d1
        fraction = float(self.raman_fraction)
        return NormalisedLLE(
            dispersion=self.dint / self.rate_scale, drive=self.drive(pump_power), kerr_sign=self.kerr_sign,
            raman_fraction=fraction,
            raman_spectrum=raman_spectrum(frequencies, self.raman_times) if fraction > 0.0 else None,
            shock=1.0 + self.shock_time * frequencies if self.shock_time > 0.0 else None,
            thermal_ratio=self.thermal_shift / abs(self.kerr), thermal_time=self.thermal_time * self.rate_scale)

    # ---- outputs ----
    def comb_lines(self, spectrum, pump_power, velocity=0.0) -> dict:
        """Lines of intracavity spectra b_mu (..., N) [sqrt(J)] (FFT order) at bus pump P [W]: {'mode_numbers',
        'frequency_offset' mu (D1 - v kappa / 2) from the pump [rad/s] (v the normalised frame velocity of a moving
        steady state), 'line_energy' |b_mu|^2 [J], 'through_power' |s_in delta_mu0 - sqrt(kappa_e) b_mu|^2 [W],
        'drop_power' kappa_drop |b_mu|^2 [W]}."""
        spectrum = np.asarray(spectrum, dtype=np.complex128)
        if spectrum.shape[-1] != self.n_modes:
            raise ValueError(f'MicroringComb.comb_lines: spectra need {self.n_modes} lines on the last axis')
        energy = np.abs(spectrum) ** 2
        through = -math.sqrt(self.kappa_e) * spectrum
        through[..., 0] += math.sqrt(_nonnegative('pump_power', pump_power))
        spacing = self.d1 - _finite('velocity', velocity) * self.rate_scale
        return {'mode_numbers': self.mode_numbers, 'frequency_offset': self.mode_numbers * spacing,
                'line_energy': energy, 'through_power': np.abs(through) ** 2, 'drop_power': self.kappa_drop * energy}

    def homogeneous_state(self, detuning, pump_power) -> dict:
        """Single-line steady states at pump detunings Delta [rad/s] (thermal at equilibrium): {'energy' (..., 3) [J]
        lower / middle / upper (as KerrResonator 'travelling' with kappa_i + kappa_drop and K + G), 'amplitude' b_0
        [sqrt(J)], 'through_power' [W], 'thermal_shift' [rad/s]}."""
        state = self.normalised(pump_power).homogeneous(self.scaled_detuning(detuning))
        amplitude = state['amplitude'] * math.sqrt(self.energy_scale)
        with np.errstate(invalid='ignore'):
            through = np.abs(math.sqrt(pump_power) - math.sqrt(self.kappa_e) * amplitude) ** 2
        return {'energy': state['rho'] * self.energy_scale, 'amplitude': amplitude, 'through_power': through,
                'thermal_shift': state['thermal'] * self.rate_scale}

    def threshold_power(self, detuning) -> dict:
        """Modulational-instability threshold at the pump detuning Delta [rad/s] from the (thermally shifted)
        resonance: {'power' [W], 'energy' [J] of the homogeneous state there, 'first_sideband'}; NaN power when no line
        can grow (NormalisedLLE.modulational_instability)."""
        result = self.normalised(0.0).modulational_instability(float(self.scaled_detuning(detuning)))
        return {'power': self.pump_power(result['threshold_power']) if math.isfinite(result['threshold_power'])
                else math.nan, 'energy': result['threshold_rho'] * self.energy_scale,
                'first_sideband': result['first_sideband']}

    def _physical_state(self, state, pump_power) -> dict:
        root = math.sqrt(self.energy_scale)
        spectrum = state['spectrum'] * root
        field = np.fft.ifft(spectrum, norm=_FORWARD)
        result = {'spectrum': spectrum, 'field': field, 'fast_time': self.fast_time,
                  'energy': state['energy'] * self.energy_scale,
                  'peak_power': float(np.max(np.abs(field) ** 2)) * self.d1 / (2.0 * math.pi),
                  'detuning': float(self.detuning(state['zeta'])), 'velocity': state['velocity'],
                  'repetition_rate': self.d1 - state['velocity'] * self.rate_scale,
                  'thermal_shift': state['thermal'] * self.rate_scale,
                  'lines': self.comb_lines(spectrum, pump_power, state['velocity']), 'normalised': state}
        if 'growth' in state:
            result['growth'] = state['growth'] * self.rate_scale
            result['stable'] = state['stable']
        return result

    def soliton(self, detuning, pump_power, stability=True, tolerance=1e-10) -> dict:
        """A bright soliton at pump detuning Delta [rad/s] and bus power P [W] (NormalisedLLE.soliton): {'spectrum'
        b_mu, 'field' b(T) [sqrt(J)] at 'fast_time' [s], 'energy' [J], 'peak_power' max |b(T)|^2 D1 / (2 pi) [W]
        (circulating), 'repetition_rate' [rad/s], 'thermal_shift' [rad/s], 'lines' (comb_lines), 'growth' [1/s] and
        'stable', 'normalised' (the Newton record)}."""
        problem = self.normalised(pump_power)
        state = problem.soliton(float(self.scaled_detuning(detuning)), stability=stability, tolerance=tolerance)
        return self._physical_state(state, pump_power)

    def soliton_existence(self, detuning, pump_power, step=0.5, min_step=1e-3, tolerance=1e-10) -> dict:
        """Detuning range of the soliton branch through the soliton at Delta [rad/s] (NormalisedLLE.soliton_existence;
        step / min_step in zeta): {'detuning_limits' (Delta at the low and the high zeta end) [rad/s], 'zeta_limits',
        'ended', 'approximate_detuning_limit' Delta at pi^2 f^2 / 8, 'normalised'}."""
        result = self.normalised(pump_power).soliton_existence(float(self.scaled_detuning(detuning)), step, min_step,
                                                               tolerance=tolerance)
        return {'detuning_limits': (float(self.detuning(result['low'])), float(self.detuning(result['high']))),
                'zeta_limits': (result['low'], result['high']), 'ended': (result['low_ended'], result['high_ended']),
                'approximate_detuning_limit': float(self.detuning(result['approximate_high'])), 'normalised': result}

    def integrate(self, pump_power, detuning, duration, detuning_stop=None, initial=None, noise=0.0, seed=0,
                  max_step=None, tolerance=1e-8, record_times=None, thermal_shift=0.0, trace=True) -> dict:
        """Time integration (NormalisedLLE.integrate) at bus power P [W] over `duration` [s]: detuning Delta [rad/s]
        constant, swept linearly to detuning_stop, or a callable Delta(t). initial b_mu (..., N) [sqrt(J)] (None:
        zeros) plus a complex Gaussian seed of rms `noise` per line in normalised amplitude (|psi|^2 = 1 is half a
        linewidth of Kerr shift; 1e-6 seeds modulational instability), max_step [s] (None: 0.05 / (kappa / 2)),
        record_times [s], thermal_shift [rad/s] at the start. {'times' [s], 'spectra' b_mu, 'through_power' /
        'drop_power' per line, 'detuning' / 'thermal_shift' [rad/s] at the records, 'final', 'trace_times' [s],
        'energy' [J], 'intracavity_power' E D1 / (2 pi) [W], 'trace_detuning' / 'trace_thermal_shift' [rad/s] (every
        step: soliton steps in a sweep), 'steps', 'rejected', 'normalised'}."""
        half = self.rate_scale
        root = math.sqrt(self.energy_scale)
        problem = self.normalised(pump_power)
        s = self.kerr_sign
        if callable(detuning):
            if detuning_stop is not None:
                raise ValueError('MicroringComb.integrate: detuning_stop goes with a constant start detuning')

            def zeta(tau):
                return s * np.asarray(detuning(tau / half), dtype=np.float64) / half
            zeta_stop = None
        else:
            zeta = self.scaled_detuning(detuning)
            zeta_stop = None if detuning_stop is None else self.scaled_detuning(detuning_stop)
        start = (np.zeros(self.n_modes, dtype=np.complex128) if initial is None
                 else np.asarray(initial, dtype=np.complex128) / root)
        noise = _nonnegative('noise', noise)
        if noise > 0.0:
            generator = np.random.default_rng(seed)
            start = start + noise * (generator.standard_normal(start.shape)
                                     + 1j * generator.standard_normal(start.shape)) / math.sqrt(2.0)
        run = problem.integrate(start, _positive('duration', duration) * half, zeta, zeta_stop,
                                max_step=0.05 if max_step is None else _positive('max_step', max_step) * half,
                                tolerance=tolerance,
                                record_times=None if record_times is None else np.asarray(record_times) * half,
                                thermal=_finite('thermal_shift', thermal_shift) / half, trace=trace)
        spectra = run['spectra'] * root
        lines = self.comb_lines(spectra, pump_power)
        result = {'times': run['times'] / half, 'spectra': spectra, 'through_power': lines['through_power'],
                  'drop_power': lines['drop_power'], 'detuning': s * run['detuning'] * half,
                  'thermal_shift': run['thermal'] * half, 'final': run['final'] * root, 'steps': run['steps'],
                  'rejected': run['rejected'], 'normalised': run}
        if trace:
            energy = run['trace_energy'] * self.energy_scale
            result.update({'trace_times': run['trace_times'] / half, 'energy': energy,
                           'intracavity_power': energy * self.d1 / (2.0 * math.pi),
                           'trace_detuning': s * run['trace_detuning'] * half,
                           'trace_thermal_shift': run['trace_thermal'] * half})
        return result
