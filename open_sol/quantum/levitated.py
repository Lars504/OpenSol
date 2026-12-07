"""Optically levitated particle read out in free space (host numpy): one centre-of-mass axis as a GaussianSystem (gas
Brownian bath, photon recoil as a continuous position measurement) with its equilibrium, conditional and cold-damping
occupations, plus closed forms for the field-solver stage (Epstein gas damping, dipole recoil heating per axis, dipole
detection efficiencies)."""
# Rates here are plain 1/s (= the angular / energy rates of the quantum package, no 2 pi), as the levitation literature
# quotes them: gas damping Gamma_gas (energy / momentum damping), recoil heating Gamma_rec [quanta/s].
# Axis: dX/dt = Omega P, Omega = 2 pi frequency or sqrt(stiffness / mass); gas = Brownian bath (Gamma_gas, n_th(Omega,
# T_gas)). Recoil = measurement backaction: Lindblad L = sqrt(Gamma_rec) (b + b^dag) = sqrt(2 Gamma_rec) X (Hermitian:
# no drift; D_pp = 2 Gamma_rec, dn/dt = Gamma_rec); its output X_out = X_in + 2 sqrt(Gamma_rec) X is homodyned at angle
# 0 with efficiency eta = the detected fraction of the position information, so the measurement rate is eta Gamma_rec
# and the current y = 2 sqrt(2 eta Gamma_rec) X + unit white noise. Equilibrium (exact for this model): n = n_th +
# Gamma_rec / Gamma_gas. Conditional and cold-damping occupations: feedback.py (closed forms there, Gamma_ba =
# Gamma_rec, Gamma_m = Gamma_gas). The optimal cold damping is the closed loop's minimum (log scan, then a bounded
# search), as model.quantum_seam.feedback finds it: the rotating-wave optimum 4 sqrt(eta) Gamma_rec (Gamma_gas = 0)
# passes Omega once the measurement rate eta Gamma_rec nears Omega / 4 (a backward-detected z axis), where it and the
# occupation at it are meaningless; it stays as optimal_feedback_damping_rwa.
# Epstein (free molecular flow, Kn >> 1; Epstein, Phys. Rev. 23, 710 (1924)): drag F = -delta (4 pi / 3) R^2 rho_g c v,
# c = sqrt(8 k_B T / (pi m_g)) the mean molecular speed, rho_g = p m_g / (k_B T), delta = 1 + pi / 8 (diffuse reflection,
# full accommodation) or 1 (specular): Gamma_gas = delta p sqrt(8 m_g / (pi k_B T)) / (rho R) for a sphere of density
# rho.
# Dipole recoil (Rayleigh limit, polarisation x, propagation z): each scattered photon kicks hbar (k_in - k_s); a dipole
# along x scatters with <k_s,i^2> / k^2 = (1/5, 2/5, 2/5) and the incident photon adds A^2 along z (A = 1 - 1 / (k z_R)
# the Gouy reduction of the focal wavevector; 1 for a weak focus): <dp_i^2> = hbar^2 k^2 a_i, a = (1/5, 2/5, 2/5 + A^2),
# dE_i/dt = (P_scat / (hbar omega_L)) <dp_i^2> / (2 m), Gamma_rec,i = a_i omega_L P_scat / (2 m c^2 Omega_i) (Jain et
# al., PRL 116, 243601 (2016); Tebbenjohanns et al., PRA 100, 043821 (2019) for the Gouy factor and detection).
# Detection efficiency (ideal phase-sensitive detection of the collected light; Tebbenjohanns et al. 2019): the
# information about x_i carried by light scattered into direction k_s is ~ I(k_s) (k_s,i - A delta_iz)^2 with the dipole
# pattern I ~ 1 - k_s,x^2; eta_i = its integral over the collection cone (half-angle asin(NA) about -z 'backward' or +z
# 'forward') / its full-sphere integral ((8 pi / 3) a_i). Quadrature exact (Gauss-Legendre in cos(theta), uniform in
# phi: the integrand is a low-order polynomial).
import math

import numpy as np

from ..core.constants import C0, HBAR, K_B
from .feedback import (DEFAULT_FILTER_FACTOR, cold_damping, cold_damping_occupation_rwa, conditional_occupation_rwa,
                       conditional_state, minimum_occupation, optimal_feedback_damping_rwa)
from .gaussian import GaussianSystem, UnstableSystemError, efficiency_value, nonnegative, positive
from .measures import occupation, thermal_occupation

AIR_MOLECULAR_MASS = 4.81e-26   # kg, mean molecular mass of dry air (28.97 u)
_OPTIMUM_SCAN_POINTS = 21       # log-spaced closed-loop dampings of the optimum scan (then a bounded search)
_OPTIMUM_DECADES_BELOW = 2.0    # the scan starts this far below min(rotating-wave optimum, Omega)
_OPTIMUM_ABOVE_OMEGA = 3.0      # and ends at this x max(rotating-wave optimum, Omega): overdamped beyond
REFLECTIONS = {'diffuse': 1.0 + math.pi / 8.0, 'specular': 1.0}
DIRECTIONS = ('backward', 'forward')
AXES = ('x', 'y', 'z')          # x along the polarisation, z along propagation
MOTION_MODE = 'motion'
GAS_BATH = 'gas'
LIGHT_CHANNEL = 'light'
_LEGENDRE_POINTS = 8
_PHI_POINTS = 16


def epstein_damping(radius, density, pressure, gas_temperature, molecular_mass=AIR_MOLECULAR_MASS,
                    reflection='diffuse'):
    """Gas damping rate Gamma_gas [1/s] of a sphere (radius [m], density [kg/m^3]) in free molecular flow at pressure
    [Pa] and gas temperature [K] (molecular_mass [kg]; reflection 'diffuse' or 'specular')."""
    if reflection not in REFLECTIONS:
        raise ValueError(f'reflection must be one of {tuple(REFLECTIONS)}, got {reflection!r}')
    radius, density = positive('radius', radius), positive('density', density)
    pressure, temperature = nonnegative('pressure', pressure), positive('gas_temperature', gas_temperature)
    mass = positive('molecular_mass', molecular_mass)
    return REFLECTIONS[reflection] * pressure * math.sqrt(8.0 * mass / (math.pi * K_B * temperature)) / (
        density * radius)


def _recoil_weights(gouy_factor):
    gouy = nonnegative('gouy_factor', gouy_factor)
    return np.array([0.2, 0.4, 0.4 + gouy * gouy]), gouy


def dipole_recoil_heating(scattered_power, wavelength, mass, frequencies, gouy_factor=1.0):
    """Recoil heating rates [quanta/s] of the (x, y, z) axes (x the polarisation, z the propagation) of a dipole
    scattering scattered_power [W] at vacuum wavelength [m]; mass [kg], trap frequencies (3,) [Hz]."""
    power = nonnegative('scattered_power', scattered_power)
    omega_laser = 2.0 * math.pi * C0 / positive('wavelength', wavelength)
    mass = positive('mass', mass)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if frequencies.shape != (3,) or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
        raise ValueError(f'frequencies must be three positive trap frequencies [Hz], got {frequencies!r}')
    weights, _ = _recoil_weights(gouy_factor)
    return weights * omega_laser * power / (2.0 * mass * C0 * C0 * 2.0 * math.pi * frequencies)


def dipole_detection_efficiency(numerical_aperture, direction='backward', gouy_factor=1.0):
    """Information fractions (eta_x, eta_y, eta_z) collected by a lens of numerical_aperture (in vacuum, <= 1) on the
    'backward' (-z) or 'forward' (+z) side of a dipole along x driven by a beam along +z."""
    aperture = positive('numerical_aperture', numerical_aperture)
    if aperture > 1.0:
        raise ValueError(f'numerical_aperture must be <= 1 (vacuum), got {aperture!r}')
    if direction not in DIRECTIONS:
        raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
    weights, gouy = _recoil_weights(gouy_factor)
    edge = math.cos(math.asin(aperture))
    low, high = (-1.0, -edge) if direction == 'backward' else (edge, 1.0)
    nodes, node_weights = np.polynomial.legendre.leggauss(_LEGENDRE_POINTS)
    cos_theta = 0.5 * (high - low) * nodes + 0.5 * (high + low)
    theta_weights = 0.5 * (high - low) * node_weights
    phi = 2.0 * math.pi * np.arange(_PHI_POINTS) / _PHI_POINTS
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta ** 2, 0.0))[:, None]
    kx, ky = sin_theta * np.cos(phi)[None, :], sin_theta * np.sin(phi)[None, :]
    kz = np.broadcast_to(cos_theta[:, None], kx.shape)
    pattern = 1.0 - kx * kx
    area = theta_weights[:, None] * (2.0 * math.pi / _PHI_POINTS)
    collected = np.array([np.sum(area * pattern * kx * kx), np.sum(area * pattern * ky * ky),
                          np.sum(area * pattern * (kz - gouy) ** 2)])
    return collected / ((8.0 * math.pi / 3.0) * weights)


class LevitatedAxis:
    """One centre-of-mass axis of a levitated particle: mass [kg], trap frequency [Hz] or stiffness [N/m] (one of
    them), gas_damping Gamma_gas [1/s] (0 = none: no equilibrium without feedback), gas_temperature [K],
    recoil_heating Gamma_rec [quanta/s], efficiency eta in (0, 1] of the position readout. Attributes omega [rad/s],
    n_thermal, system (GaussianSystem: mode 'motion', bath 'gas', channel 'light'), model."""

    def __init__(self, mass, gas_damping, gas_temperature, recoil_heating, efficiency, frequency=0.0, stiffness=0.0):
        self.mass = positive('mass', mass)
        frequency, stiffness = nonnegative('frequency', frequency), nonnegative('stiffness', stiffness)
        if (frequency > 0.0) == (stiffness > 0.0):
            raise ValueError('give exactly one of frequency [Hz] and stiffness [N/m]')
        self.omega = 2.0 * math.pi * frequency if frequency > 0.0 else math.sqrt(stiffness / self.mass)
        self.gas_damping = nonnegative('gas_damping', gas_damping)
        self.gas_temperature = nonnegative('gas_temperature', gas_temperature)
        self.recoil_heating = nonnegative('recoil_heating', recoil_heating)
        self.efficiency = efficiency_value(efficiency)
        self.n_thermal = thermal_occupation(self.omega, self.gas_temperature)
        self.system = GaussianSystem((MOTION_MODE,))
        self.system.add_frequency(MOTION_MODE, self.omega)
        if self.gas_damping > 0.0:
            self.system.add_brownian_bath(GAS_BATH, MOTION_MODE, self.gas_damping, self.n_thermal, self.omega)
        coupling = np.array([math.sqrt(2.0 * self.recoil_heating), 0.0], dtype=np.complex128)
        self.system.add_channel(LIGHT_CHANNEL, coupling)
        self.model = self.system.model()

    @property
    def measurement(self):
        """The homodyne record of the scattered light: (channel, angle, efficiency)."""
        return (LIGHT_CHANNEL, 0.0, self.efficiency)

    @property
    def x_zpf(self):
        """Zero-point motion sqrt(hbar / (2 m Omega)) [m]."""
        return math.sqrt(HBAR / (2.0 * self.mass * self.omega))

    def equilibrium_occupation(self):
        """Steady occupation without feedback from the covariance (UnstableSystemError without gas damping)."""
        return occupation(self.model.steady_covariance(), 0)

    def equilibrium_occupation_reference(self):
        """n_th + Gamma_rec / Gamma_gas (exact for this model)."""
        return self.n_thermal + self.recoil_heating / positive('gas_damping', self.gas_damping)

    def conditional_occupation(self):
        """Occupation of the state conditioned on the position record (Riccati)."""
        positive('recoil_heating', self.recoil_heating)
        return conditional_state(self.model, MOTION_MODE, [self.measurement])['occupation']

    def conditional_occupation_rwa(self):
        """Rotating-wave closed form of conditional_occupation."""
        return conditional_occupation_rwa(self.gas_damping, self.n_thermal, self.recoil_heating, self.efficiency)

    def cold_damping(self, feedback_damping, filter_bandwidth=None):
        """feedback.cold_damping of this axis with feedback damping Gamma_fb [1/s] and filter_bandwidth [rad/s] (None =
        30 Omega)."""
        positive('recoil_heating', self.recoil_heating)
        return cold_damping(self.model, MOTION_MODE, LIGHT_CHANNEL, feedback_damping, 0.0, self.efficiency,
                            DEFAULT_FILTER_FACTOR * self.omega if filter_bandwidth is None else filter_bandwidth,
                            self.omega)

    def cold_damping_occupations(self, feedback_dampings, filter_bandwidth=None):
        """Closed-loop occupations for an array of feedback dampings [1/s]."""
        return np.array([self.cold_damping(value, filter_bandwidth)['occupation']
                         for value in np.atleast_1d(np.asarray(feedback_dampings, dtype=np.float64))])

    def cold_damping_occupation_rwa(self, feedback_damping):
        """Rotating-wave closed form of the cold-damping occupation."""
        return cold_damping_occupation_rwa(self.gas_damping, self.n_thermal, self.recoil_heating, feedback_damping,
                                           self.efficiency)

    def optimal_feedback_damping_rwa(self):
        """Gamma_fb [1/s] minimising the rotating-wave cold-damping occupation (valid for Gamma_fb << Omega)."""
        return optimal_feedback_damping_rwa(self.gas_damping, self.n_thermal, self.recoil_heating, self.efficiency)

    def optimal_feedback_damping(self, filter_bandwidth=None):
        """Gamma_fb [1/s] minimising the closed-loop cold-damping occupation (header: valid at any Gamma_fb / Omega);
        ValueError when the loop is unstable over the whole scan."""
        from scipy.optimize import minimize_scalar
        reference = self.optimal_feedback_damping_rwa()
        low = min(reference, self.omega) * 10.0 ** -_OPTIMUM_DECADES_BELOW
        high = max(reference, self.omega) * _OPTIMUM_ABOVE_OMEGA

        def occupation_at(log_damping):
            try:
                return self.cold_damping(math.exp(log_damping), filter_bandwidth)['occupation']
            except UnstableSystemError:   # the loop's filter lag destabilises it at this gain
                return math.inf

        grid = np.linspace(math.log(low), math.log(high), _OPTIMUM_SCAN_POINTS)
        values = np.array([occupation_at(value) for value in grid])
        if not np.any(np.isfinite(values)):
            raise ValueError(f'cold damping of the levitated axis ({self.omega / (2.0 * math.pi):.4g} Hz) is unstable '
                             f'at every feedback damping from {low:.3g} to {high:.3g} 1/s')
        best = int(np.argmin(values))
        bounds = (float(grid[max(best - 1, 0)]), float(grid[min(best + 1, grid.size - 1)]))
        search = minimize_scalar(occupation_at, bounds=bounds, method='bounded', options={'xatol': 1e-4})
        if math.isfinite(float(search.fun)) and float(search.fun) < values[best]:
            return math.exp(float(search.x))
        return math.exp(float(grid[best]))

    def results(self, filter_bandwidth=None):
        """{'frequency' [Hz], 'thermal_occupation', 'equilibrium_occupation' (closed form, exact for this model; inf
        without gas damping), 'conditional_occupation' and its '_rwa', 'optimal_feedback_damping' [1/s] (closed loop)
        and 'feedback_occupation' at it, their rotating-wave forms 'optimal_feedback_damping_rwa' and
        'feedback_occupation_rwa', 'minimum_occupation' (1 / sqrt(eta) - 1) / 2, 'measurement_rate' eta Gamma_rec
        [1/s]}."""
        optimum, reference = self.optimal_feedback_damping(filter_bandwidth), self.optimal_feedback_damping_rwa()
        return {
            'frequency': self.omega / (2.0 * math.pi),
            'thermal_occupation': self.n_thermal,
            'equilibrium_occupation': (self.equilibrium_occupation_reference() if self.gas_damping > 0.0
                                       else math.inf),
            'conditional_occupation': self.conditional_occupation(),
            'conditional_occupation_rwa': self.conditional_occupation_rwa(),
            'optimal_feedback_damping': optimum,
            'feedback_occupation': self.cold_damping(optimum, filter_bandwidth)['occupation'],
            'optimal_feedback_damping_rwa': reference,
            'feedback_occupation_rwa': self.cold_damping_occupation_rwa(reference),
            'minimum_occupation': minimum_occupation(self.efficiency),
            'measurement_rate': self.efficiency * self.recoil_heating,
        }
