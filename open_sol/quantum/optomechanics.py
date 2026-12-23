"""Dispersive and dissipative cavity optomechanics from plain numbers (host numpy): the classical steady state of one
driven optical mode with its static mechanical pull, the linearised GaussianSystem with one or several
mechanical modes, and named results (sideband cooling, optical spring and damping, occupations, spectra,
ponderomotive squeezing, entanglement, noise budget)."""
# H = omega_c a^dag a + sum_j [Omega_j b_j^dag b_j + g0_j a^dag a (b_j + b_j^dag)] (g0 = (d omega_c / dx) x_zpf, sign
# kept). Static displacement X_j = -sqrt(2) g0_j n / Omega_j pulls the cavity to omega_c - s n, s = sum_j 2 g0_j^2 /
# Omega_j [rad/s per photon]: Delta_eff = omega_L - omega_c + s n = Delta_bare + s n. Classical field (frame of the
# laser, phase chosen so alpha = sqrt(n) is real > 0): 0 = (i Delta_eff - kappa / 2) alpha - sqrt(kappa_in) alpha_in,
# n (Delta_eff^2 + kappa^2 / 4) = kappa_in P / (hbar omega_L).
# 'effective' detuning (Delta_eff given): omega_L = omega_c + Delta_eff - s n, so s n^2 - (omega_c + Delta_eff) n + c = 0
# with c = kappa_in P / (hbar (Delta_eff^2 + kappa^2 / 4)): n = 2 c / (w + sqrt(w^2 - 4 s c)), w = omega_c + Delta_eff.
# 'bare' detuning (Delta given, omega_L = omega_c + Delta): with y = s n / (kappa / 2), d = Delta / (kappa / 2), p =
# kappa_in P s / (hbar omega_L (kappa / 2)^3): y ((d + y)^2 + 1) = p, one or three positive roots (np.roots, Newton
# polished); branch 'lowest' / 'highest' picks the fewest / most photons, the middle root is never stable. A branch whose
# linearised drift is unstable raises (UnstableSystemError).
# Linearised (a -> alpha + a): H = -Delta_eff a^dag a + sum_j [Omega_j b_j^dag b_j + g_j (a + a^dag)(b_j + b_j^dag)],
# g_j = g0_j sqrt(n) = 2 g_j X_a X_j. Optical channels L_k = sqrt(kappa_k) a; mechanical baths Brownian (default) or
# rotating-wave thermal, Gamma_j = Omega_j / Q_j, n_th from the bath temperature.
# Weak coupling (Delta = Delta_eff, Omega = Omega_j): Stokes / anti-Stokes rates A_+- = g^2 kappa / (kappa^2 / 4 + (Delta
# -+ Omega)^2); Gamma_opt = A_- - A_+, n_ba = A_+ / Gamma_opt, n_f = (Gamma_m n_th + A_+) / (Gamma_m + Gamma_opt);
# spring delta_Omega = g^2 [(Delta - Omega) / (kappa^2 / 4 + (Delta - Omega)^2) + (Delta + Omega) / (kappa^2 / 4 +
# (Delta + Omega)^2)] (from the self-energy 4 g^2 Delta / ((kappa / 2 - i W)^2 + Delta^2) at W = Omega). Exact values:
# the drift eigenvalue of each mechanical mode (Gamma_eff = -2 Re, Omega_eff = Im) minus the bare one (Brownian:
# -Gamma_m / 2 +- i sqrt(Omega^2 - Gamma_m^2 / 4)). Cooperativity C = 4 g^2 / (kappa Gamma_m), quantum C / n_th.
# Occupation split (linear in the inputs): 'thermal' = the mechanical baths' excess n_th, 'backaction' = everything else
# (optical inputs and the baths' zero-point share) minus the 1/2.
# Quadrature angles (squeezed drive input, homodyne) are measured from the intracavity field's amplitude quadrature;
# carrier_phase gives each output carrier's phase in that frame (input carrier of the driven port: arg(i Delta_eff -
# kappa / 2)). Displacement x = sqrt(2) x_zpf X: one-sided symmetrised S_xx(f) = S(+f) + S(-f) [m^2/Hz] with the two
# sideband series S(+-f) the unsymmetrised two-sided ones (S(+Omega) ~ n + 1).
# Noise budget of mode j read out at a port (homodyne angle theta, efficiency eta), the other mechanical modes left out:
# o = u^T r_out = d . r_in,optical + h(W) x (the optics see the motion only through x), h = o_F / x_F from a test force;
# detected y = sqrt(2 eta) o + detector vacuum, S_yy = 2 eta S_oo + 1 - eta (two-sided, vacuum 1). One-sided in m^2/Hz:
# imprecision (2 eta S_dd + 1 - eta) / (eta |h|^2), backaction 2 t_x V_opt t_x^dag, thermal / zero-point the bath's n_th /
# 1/2 parts, measured = S_yy / (eta |h|^2), cross = the rest; SQL 2 hbar |chi_eff|, chi_eff [m/N] the response to a
# force on the mode with the optical spring and damping.
# Dissipative coupling: the motion x_j = b_j + b_j^dag changes decay rates, kappa_k(x) = kappa_k + sum_j gamma_kj x_j,
# gamma_kj = (d kappa_k / dx) x_zpf [rad/s] (MechanicalMode.linewidth_g0, per channel k: a port and an absorption act
# differently, only their sum follows from a resonance alone). Every rate is the one at the displaced working point
# ('effective' detuning only). Channel k: L_k = sqrt(kappa_k(x)) a; the driven port 'in' carries alpha_in = (i Delta -
# kappa / 2) sqrt(n) / sqrt(kappa_in). To second order in the fluctuations (sqrt(kappa) expanded, constants of L_k moved
# into H), with Gamma_kj = gamma_kj sqrt(n), x = sqrt(2) X:
#   L_k = sqrt(kappa_k) a + sum_j Gamma_kj X_j / sqrt(2 kappa_k),
#   H += [Gamma_in,j Delta / kappa_in] X_a X_j + [Gamma_in,j kappa / (2 kappa_in) - sum_k Gamma_kj / 2] P_a X_j
#        - (Delta / (2 kappa_in^2)) (sum_j Gamma_in,j X_j)^2,
# and the static force moves X_j by -sqrt(2) n (g0_j + Delta gamma_in,j / kappa_in) / Omega_j, so the pull is s = sum_j
# 2 g0_j (g0_j + Delta gamma_in,j / kappa_in) / Omega_j (either sign).
# Weak coupling with it (g = g0 sqrt(n), chi(W) = 1 / (kappa / 2 - i (Delta + W)), C = g + (Gamma_in / (2 kappa_in))
# (Delta - i kappa / 2), D = g + Gamma_in Delta / (2 kappa_in) + i (Gamma_in kappa / (4 kappa_in) - sum_k Gamma_k / 2)):
#   force noise S(W) = sum_k |sqrt(kappa_k) chi(W) C + i Gamma_k / (2 sqrt(kappa_k))|^2, A_-+ = S(+-Omega),
#   spring = Re[-i C chi(Omega) D + i conj(C chi(-Omega) D)] - Gamma_in^2 Delta / (2 kappa_in^2).
# One port: S(W) = kappa [g + (Gamma / kappa)(Delta + W / 2)]^2 / (kappa^2 / 4 + (Delta + W)^2): the two couplings
# interfere, and for g = 0 the Stokes rate vanishes at Delta = Omega / 2, so cooling to n_ba = 0 needs no resolved
# sidebands (Elste, Girvin, Clerk, PRL 102, 207209 (2009); Weiss, Bruder, Nunnenkamp, New J. Phys. 15, 045017 (2013)).
import math
import warnings
from dataclasses import dataclass

import numpy as np

from ..core.constants import HBAR
from .gaussian import (DecayChannel, GaussianSystem, efficiency_value, input_covariance, nonnegative, positive,
                       thermal_input, total_kappa, unique_channels)
from .measures import extremes_over_angle, logarithmic_negativity, occupation, thermal_occupation, variance_extremes

OPTICAL_MODE = 'optical'
DETUNING_REFERENCES = ('effective', 'bare')
BRANCHES = ('lowest', 'highest')
BATH_MODELS = ('brownian', 'lindblad')
_TWO_PI = 2.0 * math.pi
_NEWTON_STEPS = 50
_ROOT_IMAG = 1e-7      # |Im| / max(1, |root|) below which a cubic root counts as real before polishing
_MOTION_RTOL = 1e-6    # relative disagreement of a mode's zero-point motion and effective mass above which it warns
_ROOT_MERGE = 1e-9     # relative distance below which two polished roots are one


@dataclass(frozen=True, eq=False)
class MechanicalMode:
    """One mechanical mode: frequency Omega_m / (2 pi) [Hz], quality factor Q_m = Omega_m / Gamma_m, vacuum coupling g0 /
    (2 pi) [Hz] (sign kept), bath temperature [K], effective mass [kg] or zero-point motion x_zpf [m] (0 = from the
    other; both given: a disagreement above _MOTION_RTOL warns, every displacement uses x_zpf), bath
    'brownian' (default) or 'lindblad' (rotating-wave); linewidth_g0 {channel name: (d kappa_k / dx) x_zpf / (2 pi)
    [Hz], sign kept} of a dissipative coupling (None: purely dispersive)."""
    name: str
    frequency: float
    quality_factor: float
    g0: float
    temperature: float = 0.0
    effective_mass: float = 0.0
    zero_point_motion: float = 0.0
    bath: str = 'brownian'
    linewidth_g0: object = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name == OPTICAL_MODE:
            raise ValueError(f"a mechanical mode needs a non-empty name other than '{OPTICAL_MODE}', got {self.name!r}")
        positive(f"frequency of mode '{self.name}'", self.frequency)
        positive(f"quality_factor of mode '{self.name}'", self.quality_factor)
        if not math.isfinite(float(self.g0)):
            raise ValueError(f"g0 of mode '{self.name}' must be finite, got {self.g0!r}")
        for channel, rate in dict(self.linewidth_g0 or {}).items():
            if not math.isfinite(float(rate)):
                raise ValueError(f"linewidth_g0 of mode '{self.name}' for channel {channel!r} must be finite, got "
                                 f'{rate!r}')
        nonnegative(f"temperature of mode '{self.name}'", self.temperature)
        mass = nonnegative(f"effective_mass of mode '{self.name}'", self.effective_mass)
        motion = nonnegative(f"zero_point_motion of mode '{self.name}'", self.zero_point_motion)
        if mass == 0.0 and motion == 0.0:
            raise ValueError(f"mode '{self.name}': give effective_mass or zero_point_motion")
        if mass > 0.0 and motion > 0.0:
            expected = math.sqrt(HBAR / (2.0 * mass * self.omega))
            if abs(motion - expected) > _MOTION_RTOL * expected:
                warnings.warn(f"mode '{self.name}': zero_point_motion {motion:.9g} m differs by "
                              f'{motion / expected - 1.0:+.3g} (relative) from sqrt(hbar / (2 m_eff Omega_m)) = '
                              f'{expected:.9g} m of the effective mass; the displacement spectra and noise budget use '
                              'zero_point_motion, the effective mass is only reported', RuntimeWarning, stacklevel=3)
        if self.bath not in BATH_MODELS:
            raise ValueError(f"mode '{self.name}': bath must be one of {BATH_MODELS}, got {self.bath!r}")
        if self.bath == 'brownian' and self.quality_factor <= 0.5:
            raise ValueError(f"mode '{self.name}': a Brownian bath needs quality_factor > 1/2 (underdamped), got "
                             f'{self.quality_factor!r}')

    @property
    def omega(self):
        """Omega_m [rad/s]."""
        return _TWO_PI * float(self.frequency)

    @property
    def gamma(self):
        """Gamma_m = Omega_m / Q_m [rad/s] (energy damping rate)."""
        return self.omega / float(self.quality_factor)

    @property
    def g0_angular(self):
        """g0 [rad/s]."""
        return _TWO_PI * float(self.g0)

    @property
    def linewidth_g0_angular(self):
        """{channel: gamma_k = (d kappa_k / dx) x_zpf [rad/s]} of its non-zero dissipative couplings."""
        return {channel: _TWO_PI * float(rate) for channel, rate in dict(self.linewidth_g0 or {}).items()
                if float(rate) != 0.0}

    @property
    def n_thermal(self):
        return thermal_occupation(self.omega, self.temperature)

    @property
    def x_zpf(self):
        """Zero-point motion sqrt(hbar / (2 m_eff Omega_m)) [m]."""
        if self.zero_point_motion > 0.0:
            return float(self.zero_point_motion)
        return math.sqrt(HBAR / (2.0 * float(self.effective_mass) * self.omega))

    @property
    def mass(self):
        """Effective mass [kg]."""
        if self.effective_mass > 0.0:
            return float(self.effective_mass)
        return HBAR / (2.0 * self.omega * float(self.zero_point_motion) ** 2)

    @property
    def bath_name(self):
        return f'{self.name}_bath'

    @property
    def bare_eigenfrequency(self):
        """Im of the uncoupled drift eigenvalue [rad/s] (Brownian: sqrt(Omega^2 - Gamma^2 / 4))."""
        if self.bath == 'brownian':
            return math.sqrt(self.omega ** 2 - 0.25 * self.gamma ** 2)
        return self.omega

    def bath_parts(self):
        """(thermal excess, zero-point) covariances of its bath input."""
        if self.bath == 'brownian':
            return np.array([[self.n_thermal]]), np.array([[0.5]])
        return self.n_thermal * np.eye(2), 0.5 * np.eye(2)


@dataclass(frozen=True, eq=False)
class Drive:
    """The laser: port name, power [W] at the port, detuning (omega_L - omega_c) / (2 pi) [Hz] (negative = red),
    detuning_reference 'effective' (from the radiation-pressure-shifted resonance) or 'bare', branch 'lowest' /
    'highest' (bistable 'bare' drive), input state of the driven port (2 x 2 covariance, None = coherent: vacuum
    noise; angles from the intracavity amplitude quadrature)."""
    port: str
    power: float
    detuning: float
    detuning_reference: str = 'effective'
    branch: str = 'lowest'
    input_covariance: object = None

    def __post_init__(self):
        nonnegative('drive power', self.power)
        if not math.isfinite(float(self.detuning)):
            raise ValueError(f'drive detuning must be finite, got {self.detuning!r}')
        if self.detuning_reference not in DETUNING_REFERENCES:
            raise ValueError(f'detuning_reference must be one of {DETUNING_REFERENCES}, got '
                             f'{self.detuning_reference!r}')
        if self.branch not in BRANCHES:
            raise ValueError(f'branch must be one of {BRANCHES}, got {self.branch!r}')
        if self.input_covariance is not None:
            input_covariance(self.input_covariance)


def static_pull(modes, port=None, kappa_in=0.0, detuning=0.0):
    """s = sum_j 2 g0_j^2 / Omega_j [rad/s per photon]: the cavity's static red shift per intracavity photon; with the
    driven port's name, rate and the detuning [rad/s] also its dissipative part (header; s may then be negative)."""
    total = 0.0
    for mode in modes:
        force = mode.g0_angular
        rate = mode.linewidth_g0_angular.get(port, 0.0)
        if rate != 0.0:
            force += detuning * rate / kappa_in
        total += 2.0 * mode.g0_angular * force / mode.omega
    return total


def _cubic_roots(d, p):
    """Positive real roots of y ((d + y)^2 + 1) = p (p > 0), ascending, Newton polished."""
    candidates = np.roots([1.0, 2.0 * d, d * d + 1.0, -p])
    roots = []
    for root in candidates:
        if abs(root.imag) > _ROOT_IMAG * max(1.0, abs(root)):
            continue
        y = float(root.real) if root.real > 0.0 else p / (d * d + 1.0)   # round-off may leave a tiny root <= 0
        for _ in range(_NEWTON_STEPS):
            value = y * ((d + y) ** 2 + 1.0) - p
            slope = (d + y) ** 2 + 1.0 + 2.0 * y * (d + y)
            if slope == 0.0:
                break
            step = value / slope
            y -= step
            if abs(step) <= 1e-15 * max(abs(y), 1e-300):
                break
        if y > 0.0 and abs(y * ((d + y) ** 2 + 1.0) - p) <= 1e-10 * max(p, 1e-300):
            roots.append(y)
    roots.sort()
    merged = []
    for y in roots:
        if not merged or abs(y - merged[-1]) > _ROOT_MERGE * max(y, merged[-1]):
            merged.append(y)
    if not merged:
        raise RuntimeError(f'no positive root of the intracavity photon cubic (d = {d!r}, p = {p!r})')
    return merged


def classical_steady_state(optical_frequency, kappa, kappa_in, power, detuning, pull, reference='effective',
                           branch='lowest'):
    """Intracavity steady state {'n_cav', 'roots' (every solution, ascending), 'detuning_effective', 'detuning_bare'
    [rad/s], 'omega_laser' [rad/s]} of a drive of `power` [W] through a port of energy rate kappa_in [rad/s] (total
    kappa), detuning [Hz] relative to the 'effective' or 'bare' resonance, static pull s [rad/s per photon]."""
    omega_c = _TWO_PI * positive('optical_frequency', optical_frequency)
    kappa = positive('kappa', kappa)
    kappa_in = nonnegative('kappa of the driven port', kappa_in)
    power = nonnegative('power', power)
    if not math.isfinite(float(pull)):
        raise ValueError(f'the static pull must be finite, got {pull!r}')
    if reference != 'effective':
        nonnegative('static pull', pull)   # a negative one (dissipative coupling) is taken at the effective detuning
    delta = _TWO_PI * float(detuning)
    half = 0.5 * kappa
    if reference == 'effective':
        laser_without_pull = omega_c + delta
        if laser_without_pull <= 0.0:
            raise ValueError(f'detuning {detuning!r} Hz puts the laser at or below zero frequency')
        drive = kappa_in * power / (HBAR * (delta * delta + half * half))
        discriminant = laser_without_pull ** 2 - 4.0 * pull * drive
        if discriminant < 0.0:
            raise ValueError('no steady state: the static pull exceeds the laser frequency (unphysical numbers)')
        n_cav = 2.0 * drive / (laser_without_pull + math.sqrt(discriminant))
        return {'n_cav': n_cav, 'roots': [n_cav], 'detuning_effective': delta, 'detuning_bare': delta - pull * n_cav,
                'omega_laser': laser_without_pull - pull * n_cav}
    if reference != 'bare':
        raise ValueError(f'reference must be one of {DETUNING_REFERENCES}, got {reference!r}')
    if branch not in BRANCHES:
        raise ValueError(f'branch must be one of {BRANCHES}, got {branch!r}')
    omega_laser = omega_c + delta
    if omega_laser <= 0.0:
        raise ValueError(f'detuning {detuning!r} Hz puts the laser at or below zero frequency')
    flux = kappa_in * power / (HBAR * omega_laser)
    if pull == 0.0 or flux == 0.0:
        roots = [flux / (delta * delta + half * half)]
    else:
        roots = [y * half / pull for y in _cubic_roots(delta / half, flux * pull / half ** 3)]
    n_cav = roots[0] if branch == 'lowest' else roots[-1]
    return {'n_cav': n_cav, 'roots': roots, 'detuning_effective': delta + pull * n_cav, 'detuning_bare': delta,
            'omega_laser': omega_laser}


# ---- weak-coupling references ----
def sideband_rates(g, kappa, detuning, omega_m):
    """(anti-Stokes A_-, Stokes A_+) [1/s] = g^2 kappa / (kappa^2 / 4 + (Delta -+ ... )^2): A_- at Delta + Omega_m, A_+
    at Delta - Omega_m (g, kappa, Delta = omega_L - omega_c,eff, Omega_m in rad/s)."""
    quarter = 0.25 * kappa * kappa
    return (g * g * kappa / (quarter + (detuning + omega_m) ** 2),
            g * g * kappa / (quarter + (detuning - omega_m) ** 2))


def dissipative_force_noise(g, linewidth_gs, kappas, port, detuning, frequency):
    """S(W) [1/s] (header) of the optical force on x = b + b^dag at the angular frequency W [rad/s]: g = g0 sqrt(n),
    linewidth_gs {channel: Gamma_k = gamma_k sqrt(n)}, kappas {channel: kappa_k} (all rad/s), port = the driven
    channel; A_- = S(Omega), A_+ = S(-Omega); without linewidth_gs the sideband_rates."""
    kappa = sum(kappas.values())
    chi = 1.0 / complex(0.5 * kappa, -(detuning + frequency))
    driven = linewidth_gs.get(port, 0.0)
    amplitude = complex(g)
    if driven != 0.0:
        amplitude += driven / (2.0 * kappas[port]) * complex(detuning, -0.5 * kappa)
    total = 0.0
    for channel, rate in kappas.items():
        term = math.sqrt(rate) * chi * amplitude
        change = linewidth_gs.get(channel, 0.0)
        if change != 0.0:
            term += 0.5j * change / math.sqrt(rate)
        total += abs(term) ** 2
    return total


def dissipative_spring_weak(g, linewidth_gs, kappas, port, detuning, omega_m):
    """delta_Omega_m [rad/s] (weak coupling, header) with dissipative couplings; arguments as
    dissipative_force_noise."""
    kappa = sum(kappas.values())
    driven, kappa_in = linewidth_gs.get(port, 0.0), kappas[port]
    share = driven / (2.0 * kappa_in) if driven != 0.0 else 0.0
    force = g + share * complex(detuning, -0.5 * kappa)
    response = g + share * complex(detuning, 0.5 * kappa) - 0.5j * sum(linewidth_gs.values())
    upper = 1.0 / complex(0.5 * kappa, -(detuning + omega_m))
    lower = 1.0 / complex(0.5 * kappa, -(detuning - omega_m))
    energy = -1j * force * upper * response + 1j * (force * lower * response).conjugate()
    return energy.real - 2.0 * share * share * detuning


def optical_damping_weak(g, kappa, detuning, omega_m):
    """Gamma_opt = A_- - A_+ [rad/s] (weak coupling, > 0 cools)."""
    cooling, heating = sideband_rates(g, kappa, detuning, omega_m)
    return cooling - heating


def optical_spring_weak(g, kappa, detuning, omega_m):
    """delta_Omega_m [rad/s] (weak coupling)."""
    quarter = 0.25 * kappa * kappa
    return g * g * ((detuning - omega_m) / (quarter + (detuning - omega_m) ** 2)
                    + (detuning + omega_m) / (quarter + (detuning + omega_m) ** 2))


def sideband_cooling_occupation(g, kappa, detuning, omega_m, gamma_m, n_thermal):
    """n_f = (Gamma_m n_th + Gamma_opt n_ba) / (Gamma_m + Gamma_opt) = (Gamma_m n_th + A_+) / (Gamma_m + Gamma_opt)
    (weak coupling, rotating-wave; ValueError when Gamma_m + Gamma_opt <= 0: no steady state)."""
    cooling, heating = sideband_rates(g, kappa, detuning, omega_m)
    total = gamma_m + cooling - heating
    if not total > 0.0:
        raise ValueError(f'total damping {total!r} rad/s <= 0: parametric instability, no steady occupation')
    return (gamma_m * n_thermal + heating) / total


def resolved_sideband_limit(kappa, omega_m):
    """(kappa / (4 Omega_m))^2: the backaction limit n_ba at Delta = -Omega_m for kappa << Omega_m."""
    return (kappa / (4.0 * omega_m)) ** 2


class OptomechanicalSystem:
    """Linearised optomechanics about the classical steady state (built by `optomechanics`). Attributes:
    n_cav, kappa [rad/s], detuning_effective / detuning_bare / omega_laser [rad/s], couplings {mode: g [rad/s]},
    linewidth_couplings {mode: {channel: gamma_k sqrt(n_cav) [rad/s]}} (dissipative, header; {} without),
    system (GaussianSystem), model (LinearModel). Results report rates, couplings and shifts as the angular value / (2
    pi) [Hz]."""

    def __init__(self, optical_frequency, channels, modes, drive):
        self.optical_frequency = positive('optical_frequency', optical_frequency)
        self.channels = unique_channels(channels)
        self.modes = tuple(modes)
        if not self.modes or not all(isinstance(mode, MechanicalMode) for mode in self.modes):
            raise ValueError('mechanical_modes must be a non-empty sequence of MechanicalMode')
        names = [mode.name for mode in self.modes]
        if len(set(names)) != len(names):
            raise ValueError(f'mechanical mode names must be unique, got {names}')
        if not isinstance(drive, Drive):
            raise ValueError('drive must be a Drive')
        self.drive = drive
        ports = {channel.name: channel for channel in self.channels}
        if drive.port not in ports:
            raise ValueError(f'the drive port {drive.port!r} is not a channel; channels: {list(ports)}')
        driven = ports[drive.port]
        if driven.kind != 'port':
            raise ValueError(f"the drive enters through channel {drive.port!r} of kind {driven.kind!r}, not 'port'")
        if drive.input_covariance is not None and driven.input_covariance is not None:
            raise ValueError(f'channel {drive.port!r} and the drive both give an input state: give it once')
        self.kappa = total_kappa(self.channels)
        self._check_linewidth_couplings(ports)
        self.pull = static_pull(self.modes, driven.name, driven.kappa, _TWO_PI * float(drive.detuning))
        state = classical_steady_state(optical_frequency, self.kappa, driven.kappa, drive.power, drive.detuning,
                                       self.pull, drive.detuning_reference, drive.branch)
        self.n_cav = state['n_cav']
        self.n_cav_roots = tuple(state['roots'])
        self.detuning_effective = state['detuning_effective']
        self.detuning_bare = state['detuning_bare']
        self.omega_laser = state['omega_laser']
        self.couplings = {mode.name: mode.g0_angular * math.sqrt(self.n_cav) for mode in self.modes}
        self.linewidth_couplings = {
            mode.name: {channel: rate * math.sqrt(self.n_cav) for channel, rate in mode.linewidth_g0_angular.items()}
            for mode in self.modes}
        self.system = self._system(self.modes)
        self.model = self.system.model()
        self.model.check_stable()   # an unstable branch / blue-detuned instability raises here
        self._covariance = None

    # -- construction --
    def _check_linewidth_couplings(self, ports):
        """ValueError for a dissipative coupling to an unknown or lossless channel, or with a 'bare' detuning (the
        working point then shifts the rates themselves: give the numbers at the displaced point)."""
        for mode in self.modes:
            for name in mode.linewidth_g0_angular:
                if name not in ports:
                    raise ValueError(f"linewidth_g0 of mode '{mode.name}' names the unknown channel {name!r}; "
                                     f'channels: {list(ports)}')
                if not ports[name].kappa > 0.0:
                    raise ValueError(f"linewidth_g0 of mode '{mode.name}': channel {name!r} has linewidth 0, its rate "
                                     'cannot change linearly with the motion (it would become negative)')
                if self.drive.detuning_reference != 'effective':
                    raise ValueError(f"linewidth_g0 of mode '{mode.name}' needs detuning_reference 'effective': the "
                                     'decay rates are those of the displaced working point')

    def _input_of(self, channel):
        if channel.name == self.drive.port and self.drive.input_covariance is not None:
            return self.drive.input_covariance
        return channel.input_covariance

    def _system(self, modes):
        system = GaussianSystem((OPTICAL_MODE,) + tuple(mode.name for mode in modes))
        system.add_frequency(OPTICAL_MODE, -self.detuning_effective)
        for channel in self.channels:
            changes = {mode.name: self.linewidth_couplings[mode.name][channel.name] for mode in modes
                       if self.linewidth_couplings[mode.name].get(channel.name, 0.0) != 0.0}
            if not changes:
                system.add_port(channel.name, OPTICAL_MODE, channel.kappa, self._input_of(channel))
                continue
            coupling = np.zeros(2 * system.n_modes, dtype=np.complex128)   # L_k of the header
            coupling[0], coupling[1] = math.sqrt(0.5 * channel.kappa), 1j * math.sqrt(0.5 * channel.kappa)
            for name, change in changes.items():
                coupling[2 * system.index(name)] = change / math.sqrt(2.0 * channel.kappa)
            system.add_channel(channel.name, coupling, self._input_of(channel))
        self._add_linewidth_hamiltonian(system, modes)
        for mode in modes:
            system.add_frequency(mode.name, mode.omega)
            if self.couplings[mode.name] != 0.0:
                system.add_position_coupling(OPTICAL_MODE, mode.name, self.couplings[mode.name])
            if mode.bath == 'brownian':
                system.add_brownian_bath(mode.bath_name, mode.name, mode.gamma, mode.n_thermal, mode.omega)
            else:
                system.add_port(mode.bath_name, mode.name, mode.gamma, thermal_input(mode.n_thermal))
        return system

    def _add_linewidth_hamiltonian(self, system, modes):
        """The Hamiltonian terms of the dissipative couplings (header): X_a X_j, P_a X_j and X_j X_l."""
        kappa_in, delta = self._channel(self.drive.port).kappa, self.detuning_effective
        driven = {}
        for mode in modes:
            changes = self.linewidth_couplings[mode.name]
            if not changes:
                continue
            driven[mode.name] = changes.get(self.drive.port, 0.0)
            share = driven[mode.name] / kappa_in if driven[mode.name] != 0.0 else 0.0
            system.add_hamiltonian_block(OPTICAL_MODE, mode.name, [
                [share * delta, 0.0], [0.5 * share * self.kappa - 0.5 * sum(changes.values()), 0.0]])
        names = [name for name, change in driven.items() if change != 0.0]
        for i, first in enumerate(names):
            for second in names[i:]:
                stiffness = -delta * driven[first] * driven[second] / kappa_in ** 2
                system.add_hamiltonian_block(first, second, [[stiffness, 0.0], [0.0, 0.0]])

    def _mode(self, name):
        for mode in self.modes:
            if mode.name == name:
                return mode
        raise ValueError(f'unknown mechanical mode {name!r}; modes: {[mode.name for mode in self.modes]}')

    def _channel(self, name):
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise ValueError(f'unknown channel {name!r}; channels: {[channel.name for channel in self.channels]}')

    @property
    def covariance(self):
        """Steady covariance of (optical, mechanical...) quadratures (cached)."""
        if self._covariance is None:
            self._covariance = self.model.steady_covariance()
        return self._covariance

    # -- results --
    def carrier_phases(self):
        """{port: phase [rad]} of each channel's output carrier in the intracavity frame (0 where the carrier is
        zero); the driven port's input carrier phase is under 'input'."""
        alpha = math.sqrt(self.n_cav)
        half = 0.5 * self.kappa
        phases = {}
        for channel in self.channels:
            carrier = math.sqrt(channel.kappa) * alpha + 0j
            if channel.name == self.drive.port and channel.kappa > 0.0:
                carrier = alpha * (1j * self.detuning_effective - half + channel.kappa) / math.sqrt(channel.kappa)
            phases[channel.name] = math.atan2(carrier.imag, carrier.real)
        phases['input'] = math.atan2(self.detuning_effective, -half)
        return phases

    def occupation_split(self, mode):
        """{'occupation', 'thermal', 'backaction'} of a mechanical mode: thermal = the transmitted excess n_th of every
        mechanical bath, backaction = the rest (optical inputs, zero-point shares) minus 1/2."""
        index = self.system.index(self._mode(mode).name)
        thermal_inputs, quantum_inputs = {}, {channel.name: None for channel in self.channels}
        for item in self.modes:
            thermal_part, zero_point = item.bath_parts()
            thermal_inputs[item.bath_name] = thermal_part
            quantum_inputs[item.bath_name] = zero_point
        thermal = self.model.steady_covariance(thermal_inputs)
        quantum = self.model.steady_covariance(quantum_inputs)
        i = 2 * index
        return {'occupation': occupation(self.covariance, index),
                'thermal': 0.5 * (thermal[i, i] + thermal[i + 1, i + 1]),
                'backaction': 0.5 * (quantum[i, i] + quantum[i + 1, i + 1] - 1.0)}

    def mode_results(self, name):
        """Named results of one mechanical mode (rates / couplings / shifts in Hz = angular / (2 pi))."""
        mode = self._mode(name)
        g = self.couplings[mode.name]
        delta = self.detuning_effective
        changes = self.linewidth_couplings[mode.name]
        if changes:
            terms = (g, changes, {channel.name: channel.kappa for channel in self.channels}, self.drive.port, delta)
            cooling, heating = (dissipative_force_noise(*terms, frequency) for frequency in (mode.omega, -mode.omega))
            spring_weak = dissipative_spring_weak(*terms, mode.omega)
        else:
            cooling, heating = sideband_rates(g, self.kappa, delta, mode.omega)
            spring_weak = optical_spring_weak(g, self.kappa, delta, mode.omega)
        damping_weak = cooling - heating
        eigenvalue = self.model.mode_eigenvalue(mode.name)
        damping_exact = -2.0 * eigenvalue.real - mode.gamma
        spring_exact = eigenvalue.imag - mode.bare_eigenfrequency
        n_thermal = mode.n_thermal
        cooperativity = 4.0 * g * g / (self.kappa * mode.gamma)
        split = self.occupation_split(mode.name)
        index = self.system.index(mode.name)
        variances = variance_extremes(self.covariance, index)
        total_weak = mode.gamma + damping_weak
        return {
            'g': g / _TWO_PI,
            'g0': mode.g0,
            'linewidth_g0': dict(mode.linewidth_g0 or {}),
            'mechanical_damping': mode.gamma / _TWO_PI,
            'optical_damping': damping_weak / _TWO_PI,
            'optical_damping_exact': damping_exact / _TWO_PI,
            'optical_spring': spring_weak / _TWO_PI,
            'optical_spring_exact': spring_exact / _TWO_PI,
            'anti_stokes_rate': cooling / _TWO_PI,
            'stokes_rate': heating / _TWO_PI,
            'cooperativity': cooperativity,
            'quantum_cooperativity': cooperativity / n_thermal if n_thermal > 0.0 else math.inf,
            'thermal_occupation': n_thermal,
            'occupation': split['occupation'],
            'occupation_thermal': split['thermal'],
            'occupation_backaction': split['backaction'],
            'backaction_occupation_weak': heating / damping_weak if damping_weak > 0.0 else math.inf,
            'occupation_weak': (mode.gamma * n_thermal + heating) / total_weak if total_weak > 0.0 else math.inf,
            'resolved_sideband_limit': resolved_sideband_limit(self.kappa, mode.omega),
            'variance_min': variances['min'],
            'variance_max': variances['max'],
            'squeezing_db': variances['min_db'],
            'squeezing_angle': variances['min_angle'],
            'log_negativity': logarithmic_negativity(self.covariance, 0, index),
            'zero_point_motion': mode.x_zpf,
        }

    def results(self):
        """{'n_cav', 'n_cav_roots', 'linewidth' (kappa / 2 pi), 'detuning_effective', 'detuning_bare', 'static_shift'
        (s n / 2 pi, red), 'laser_frequency' [Hz], 'escape_efficiency' {port}, 'carrier_phase' {port},
        'optical_occupation', 'modes': {name: mode_results}}."""
        return {
            'n_cav': self.n_cav,
            'n_cav_roots': list(self.n_cav_roots),
            'linewidth': self.kappa / _TWO_PI,
            'detuning_effective': self.detuning_effective / _TWO_PI,
            'detuning_bare': self.detuning_bare / _TWO_PI,
            'static_shift': self.pull * self.n_cav / _TWO_PI,
            'laser_frequency': self.omega_laser / _TWO_PI,
            'escape_efficiency': {channel.name: channel.kappa / self.kappa for channel in self.channels},
            'carrier_phase': self.carrier_phases(),
            'optical_occupation': occupation(self.covariance, 0),
            'modes': {mode.name: self.mode_results(mode.name) for mode in self.modes},
        }

    # -- spectra --
    def displacement_spectrum(self, mode, frequencies):
        """{'one_sided', 'positive', 'negative'} [m^2/Hz] of a mode's displacement at analysis frequencies f >= 0 [Hz]:
        positive / negative = unsymmetrised two-sided S(+f) / S(-f) (S(+Omega) ~ n + 1), one_sided their sum (the
        symmetrised one-sided spectrum, int_0^inf df = <x^2>)."""
        mode = self._mode(mode)
        frequencies = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
        if np.any(frequencies < 0.0):
            raise ValueError('displacement_spectrum takes frequencies >= 0 (the sidebands are separate series)')
        row = math.sqrt(2.0) * mode.x_zpf * self.model.quadrature(mode.name, 0.0)
        both = self.model.spectrum(np.concatenate([frequencies, -frequencies]), row, symmetrized=False)[:, 0, 0].real
        positive_side, negative_side = both[:frequencies.size], both[frequencies.size:]
        return {'one_sided': positive_side + negative_side, 'positive': positive_side, 'negative': negative_side}

    def output_spectrum(self, port, frequencies, angle, efficiency=1.0):
        """Homodyne noise of output `port` at quadrature angle [rad] (intracavity frame) in shot-noise units with
        detection efficiency (ponderomotive squeezing below 1)."""
        self._channel(port)
        return self.model.homodyne_spectrum(frequencies, port, angle, efficiency)

    def optimal_output_spectrum(self, port, frequencies, efficiency=1.0):
        """{'min', 'max' (SNU), 'min_angle', 'max_angle' [rad]} of the detected homodyne noise over the quadrature
        angle, per analysis frequency."""
        self._channel(port)
        efficiency = efficiency_value(efficiency)
        extremes = extremes_over_angle(2.0 * self.model.output_spectrum(frequencies, [port]))
        for key in ('min', 'max'):
            extremes[key] = efficiency * extremes[key] + (1.0 - efficiency)
        return extremes

    def noise_budget(self, mode, port, frequencies, angle=0.5 * math.pi, efficiency=1.0):
        """Displacement-referred noise budget [m^2/Hz, one-sided] of `mode` read out at `port` (homodyne angle [rad],
        intracavity frame; pi/2 = phase quadrature) with efficiency: {'imprecision', 'backaction', 'thermal',
        'zero_point', 'cross' (imprecision-backaction correlation), 'measured' (their sum), 'sql' (2 hbar |chi_eff|),
        'susceptibility' |chi_eff| [m/N], 'transduction' |h| [output quadrature per m]}; the other mechanical modes are
        left out."""
        mode = self._mode(mode)
        self._channel(port)
        efficiency = efficiency_value(efficiency)
        model = self.model if len(self.modes) == 1 else self._system((mode,)).model()
        model.check_stable()
        x_slot, p_slot = model.mode_slots(mode.name)
        x_row = np.zeros(model.dimension)
        x_row[x_slot] = math.sqrt(2.0) * mode.x_zpf
        u = np.array([math.cos(angle), math.sin(angle)])
        output_rows, _ = model.outputs[port]
        force = np.zeros(model.dimension)
        force[p_slot] = 1.0
        path = model.resolvent(frequencies, np.vstack([u @ output_rows, x_row]), force)
        response_output, response_x = path[:, 0, 0], path[:, 1, 0]
        if not np.all(np.abs(response_output) > 0.0):
            raise ValueError(f'noise_budget: the homodyne quadrature at angle {angle!r} rad of {port!r} carries no '
                             f'motion of {mode.name!r} at some analysis frequency (zero transduction; at zero '
                             'detuning the amplitude quadrature, angle 0, is blind): choose another angle')
        transduction = response_output / response_x
        to_x = model.transfer(frequencies, x_row)[:, 0, :]
        to_output = np.einsum('i,fiq->fq', u, model.output_transfer(frequencies, [port]))
        direct = to_output - transduction[:, None] * to_x
        optical = {channel.name: None for channel in self.channels}
        thermal_part, zero_point = mode.bath_parts()

        def power(transfer, inputs):
            weights = model.input_weights(frequencies, True, inputs)
            return np.einsum('fq,qr,fr->f', transfer, weights, np.conj(transfer)).real

        scale = efficiency * np.abs(transduction) ** 2
        imprecision = (2.0 * efficiency * power(direct, optical) + 1.0 - efficiency) / scale
        measured = (2.0 * efficiency * power(to_output, None) + 1.0 - efficiency) / scale
        backaction = 2.0 * power(to_x, optical)
        thermal = 2.0 * power(to_x, {mode.bath_name: thermal_part})
        zero_point_motion = 2.0 * power(to_x, {mode.bath_name: zero_point})
        susceptibility = np.abs(response_x) * math.sqrt(2.0) * mode.x_zpf / HBAR
        return {'imprecision': imprecision, 'backaction': backaction, 'thermal': thermal,
                'zero_point': zero_point_motion,
                'cross': measured - imprecision - backaction - thermal - zero_point_motion, 'measured': measured,
                'sql': 2.0 * HBAR * susceptibility, 'susceptibility': susceptibility,
                'transduction': np.abs(transduction)}

    # -- measurement and feedback --
    def conditional_occupation(self, mode, port, angle=0.5 * math.pi, efficiency=1.0):
        """Occupation of a mechanical mode conditioned on the homodyne record of `port` (the best a filter on that
        record can know)."""
        from .feedback import conditional_state
        return conditional_state(self.model, self._mode(mode).name, [(port, angle, efficiency)])['occupation']

    def cold_damping(self, mode, port, gain, angle=0.5 * math.pi, efficiency=1.0, filter_bandwidth=None):
        """feedback.cold_damping of a mechanical mode read out at `port`: feedback damping = gain x Gamma_m,
        filter_bandwidth [Hz] (None = 30 Omega_m / (2 pi))."""
        from .feedback import cold_damping
        mode = self._mode(mode)
        bandwidth = None if filter_bandwidth is None else _TWO_PI * positive('filter_bandwidth', filter_bandwidth)
        return cold_damping(self.model, mode.name, port, nonnegative('gain', gain) * mode.gamma, angle, efficiency,
                            bandwidth, mode.omega)


def optomechanics(optical_frequency, channels, mechanical_modes, drive):
    """OptomechanicalSystem of one optical mode at optical_frequency [Hz] with DecayChannels (linewidths [Hz]), the
    MechanicalModes and a Drive; raises UnstableSystemError when the linearised steady state is unstable."""
    if isinstance(mechanical_modes, MechanicalMode):
        mechanical_modes = (mechanical_modes,)
    if isinstance(channels, DecayChannel):
        channels = (channels,)
    return OptomechanicalSystem(optical_frequency, channels, mechanical_modes, drive)
