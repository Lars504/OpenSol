"""Superconducting film formulas on plain numbers: London depth and gap against temperature, complex conductivity
(London, Mattis-Bardeen), sheet kinetic inductance and surface impedance of a film of finite thickness, and the
responses kinetic inductance devices use (quasiparticles, absorbed photons, bias current). Every material constant is
an argument; the field solvers read the London terms from here (magnetic_fields_ac, em_fdfd_3d)."""
# Conventions: SI, exp(+j omega t), peak phasors: an inductive conductivity has Im sigma < 0.
# - Local London electrodynamics: J = (sigma_1 - j / (omega mu0 lambda^2)) E, i.e. J_s = -A / (mu0 lambda^2) in the
#   gauge of the solvers, beside the normal fluid sigma_1 E. Inside, H'' = gamma^2 H with gamma^2 = 1 / lambda^2 + j
#   omega mu0 sigma_1. The local law needs a mean free path or coherence length short against lambda (dirty films);
#   a clean type-I metal takes the measured effective depth.
# - Film of thickness d, field on one side only (H = 0 behind: a line close to its ground plane, a cavity wall):
#       Z_s = E_t / H_t = j omega mu0 / gamma coth(gamma d)          (sigma_1 = 0: j omega mu0 lambda coth(d / lambda))
#   The same film with equal E on both faces (an isolated sheet carrying K = H_1 + H_2):
#       Z_s = E_t / K = j omega mu0 / (2 gamma) coth(gamma d / 2);
#   both tend to mu0 lambda^2 / d for d << lambda.
# - Its inductance per square (energy L K^2 / 2 of the film's inside, sigma_1 = 0, x = d / lambda, one side) is the sum
#   of the carriers' part mu0 lambda / 2 (coth x + x / sinh^2 x) and the magnetic field's part
#   mu0 lambda / 2 (coth x - x / sinh^2 x); equal E on both faces: two half films in parallel.
# - Two-fluid depth lambda(T) = lambda(0) / sqrt(1 - (T / T_c)^4) (Gorter-Casimir). BCS gap: Delta(T) ~ Delta_0
#   tanh(1.74 sqrt(T_c / T - 1)), within a few percent of the weak-coupling gap, Delta_0 = 1.764 k T_c unless given.
# - Mattis-Bardeen (local or dirty limit), h f < 2 Delta: sigma_1, sigma_2 of the normal-state conductivity by
#   integrals over the quasiparticle energies. At h f << Delta: sigma_2 = pi Delta tanh(Delta / 2kT) / (hbar omega)
#   sigma_n, so L_k = 1 / (omega sigma_2 d) = hbar R_s / (pi Delta tanh(Delta / 2kT)), R_s = 1 / (sigma_n d), and
#   lambda^2 = hbar / (pi mu0 sigma_n Delta tanh(Delta / 2kT)).
# - Quasiparticles, h f and kT << Delta, density n [1/m^3] (thermal or excess: the same response to first order), N_0
#   the density of states per spin at the Fermi level [1/(J m^3)], xi = h f / 2kT:
#       d sigma_1 / sigma_n = 2 Delta / (h f) n / (N_0 sqrt(2 pi kT Delta)) sinh(xi) K_0(xi)
#       d sigma_2 / sigma_n = -pi Delta / (h f) n / (2 N_0 Delta) (1 + sqrt(2 Delta / (pi kT)) exp(-xi) I_0(xi)).
#   A film's reactance: d L / L = -(beta / 2) d sigma_2 / sigma_2, beta = 1 + 2x / sinh(2x) (2 thin, 1 thick).
# - Resonator with the kinetic share alpha = L_k / (L_k + L_m) of its inductance: f ~ L^-1/2, d f / f = -(alpha / 2)
#   d L_k / L_k (first order).
# - Bias current: L_k(I) = L_k(0) (1 + (I / I_2)^2), the small-signal inductance of a wire whose current is uniform
#   (narrow against its Pearl length 2 lambda^2 / d) well below the critical current; I_2 is measured.
# Left out: hot spots and their growth, trapping and recombination, vortices, photon frequencies above the gap in the
# conductivity.
import cmath
import math

import numpy as np

from .constants import C0, EPS0, HBAR, K_B, MU0, PLANCK

BCS_GAP_RATIO = 1.764        # Delta_0 / (k T_c), weak coupling
GAP_SLOPE = 1.74             # of the interpolated gap near T_c
FIELD_SIDES = ('one_side', 'both_sides')
_POINTS = 400                # quadrature points of the Mattis-Bardeen integrals (spectral in the angle)
_THERMAL_CUT = 60.0          # quasiparticle energies up to this many kT above the gap


def _positive(**values) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f'{name} must be finite and > 0, got {value!r}')


def _not_negative(**values) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f'{name} must be finite and >= 0, got {value!r}')


def _below_critical(temperature, critical_temperature) -> None:
    _positive(critical_temperature=critical_temperature)
    if not 0.0 <= temperature < critical_temperature:
        raise ValueError(f'temperature {temperature!r} K is not in [0, critical_temperature = '
                         f'{critical_temperature!r} K): the film is not superconducting')


# ---- depth and gap ----
def two_fluid_depth(depth_zero, temperature, critical_temperature) -> float:
    """lambda(T) = lambda(0) / sqrt(1 - (T / T_c)^4) [m]. In a model file the same as an expression of parameters:
    'lambda_0 / sqrt(1 - (T / T_c)**4)'."""
    _positive(depth_zero=depth_zero)
    _below_critical(temperature, critical_temperature)
    return depth_zero / math.sqrt(1.0 - (temperature / critical_temperature) ** 4)


def gap_energy(temperature, critical_temperature, gap_zero=None) -> float:
    """Delta(T) [J] by the interpolation Delta_0 tanh(1.74 sqrt(T_c / T - 1)); gap_zero Delta_0 [J], None: 1.764 k
    T_c."""
    _below_critical(temperature, critical_temperature)
    gap_zero = BCS_GAP_RATIO * K_B * critical_temperature if gap_zero is None else float(gap_zero)
    _positive(gap_zero=gap_zero)
    if temperature == 0.0:
        return gap_zero
    return gap_zero * math.tanh(GAP_SLOPE * math.sqrt(critical_temperature / temperature - 1.0))


def _occupation_factor(gap, temperature) -> float:
    """tanh(Delta / 2kT); 1 at T = 0."""
    _positive(gap=gap)
    _not_negative(temperature=temperature)
    return 1.0 if temperature == 0.0 else math.tanh(gap / (2.0 * K_B * temperature))


def dirty_limit_depth(normal_conductivity, gap, temperature) -> float:
    """lambda = sqrt(hbar / (pi mu0 sigma_n Delta tanh(Delta / 2kT))) [m] of a film of normal-state conductivity
    sigma_n [S/m] just above T_c and gap Delta(T) [J] (local dirty limit, h f << Delta)."""
    _positive(normal_conductivity=normal_conductivity)
    return math.sqrt(HBAR / (math.pi * MU0 * normal_conductivity * gap * _occupation_factor(gap, temperature)))


def dirty_limit_sheet_inductance(sheet_resistance, gap, temperature) -> float:
    """L_k = hbar R_s / (pi Delta tanh(Delta / 2kT)) [H per square] of a film much thinner than lambda with the
    normal-state sheet resistance R_s [ohm per square] (h f << Delta)."""
    _positive(sheet_resistance=sheet_resistance)
    return HBAR * sheet_resistance / (math.pi * gap * _occupation_factor(gap, temperature))


# ---- conductivity ----
def london_stiffness(london_depth) -> float:
    """1 / (mu0 lambda^2) [1/(H m)]: J_s = -this x A."""
    _positive(london_depth=london_depth)
    return 1.0 / (MU0 * london_depth ** 2)


def london_conductivity(omega, london_depth, normal_conductivity=0.0) -> complex:
    """sigma_1 - j / (omega mu0 lambda^2) [S/m]."""
    _positive(omega=omega)
    _not_negative(normal_conductivity=normal_conductivity)
    return complex(normal_conductivity, -london_stiffness(london_depth) / omega)


def relative_permittivity(omega, london_depth, normal_conductivity=0.0) -> complex:
    """eps_r = 1 - (c / (omega lambda))^2 - j sigma_1 / (omega eps0): the film as the medium of a full-wave or mode
    solver (sigma_1 = 0: a Drude metal without damping of plasma frequency c / lambda)."""
    return 1.0 - 1j * london_conductivity(omega, london_depth, normal_conductivity) / (omega * EPS0)


def mattis_bardeen_conductivity(frequency, temperature, normal_conductivity, gap) -> complex:
    """sigma_1 - j sigma_2 [S/m] by the Mattis-Bardeen integrals at the frequency [Hz], T [K] (0 allowed) and gap
    Delta(T) [J]; ValueError at h f >= 2 Delta (photons break pairs directly: another branch of the integrals)."""
    _positive(frequency=frequency, normal_conductivity=normal_conductivity, gap=gap)
    _not_negative(temperature=temperature)
    photon = PLANCK * frequency
    if photon >= 2.0 * gap:
        raise ValueError(f'frequency {frequency!r} Hz is at or above the gap frequency 2 Delta / h = '
                         f'{2.0 * gap / PLANCK:.6g} Hz: not covered')
    # sigma_2: E = Delta - h f / 2 + (h f / 2) cos(theta) removes both root singularities (midpoint rule in theta)
    angle = (np.arange(_POINTS) + 0.5) * math.pi / _POINTS
    energy = gap + 0.5 * photon * (np.cos(angle) - 1.0)
    filled = 1.0 if temperature == 0.0 else np.tanh((energy + photon) / (2.0 * K_B * temperature))
    kernel = (energy ** 2 + gap ** 2 + photon * energy) / np.sqrt((gap + energy) * (energy + photon + gap))
    sigma_2 = float(np.sum(filled * kernel)) * (math.pi / _POINTS) / photon
    if temperature == 0.0:
        return normal_conductivity * complex(0.0, -sigma_2)
    # sigma_1: E = Delta + h f sinh^2(v), dE / sqrt((E - Delta)(E - Delta + h f)) = 2 dv
    thermal = K_B * temperature
    nodes, weights = np.polynomial.legendre.leggauss(_POINTS)
    end = math.asinh(math.sqrt(_THERMAL_CUT * thermal / photon))
    energy = gap + photon * np.sinh(0.5 * end * (nodes + 1.0)) ** 2

    def fermi(value):
        weight = np.exp(-value / thermal)
        return weight / (1.0 + weight)
    # f(E) - f(E + h f) without cancellation
    difference = fermi(energy) * (1.0 - fermi(energy + photon)) * -math.expm1(-photon / thermal)
    kernel = (energy ** 2 + gap ** 2 + photon * energy) / np.sqrt((energy + gap) * (energy + photon + gap))
    sigma_1 = 4.0 / photon * float(np.sum(weights * difference * kernel)) * 0.5 * end
    return normal_conductivity * complex(sigma_1, -sigma_2)


# ---- films ----
def _coth(value) -> complex:
    return 1.0 / cmath.tanh(value)


def film_surface_impedance(omega, london_depth, thickness=math.inf, normal_conductivity=0.0,
                           field_side='one_side') -> complex:
    """Z_s [ohm per square] of a film of `thickness` [m] (inf: bulk) at omega [rad/s] (module header): 'one_side' E_t /
    H_t on the face towards the field, nothing behind the film; 'both_sides' E_t over the whole sheet current of a
    film with equal E on both faces. normal_conductivity: sigma_1 [S/m] of the normal fluid (the loss)."""
    if field_side not in FIELD_SIDES:
        raise ValueError(f'field_side must be one of {FIELD_SIDES}, got {field_side!r}')
    if not thickness > 0.0:
        raise ValueError(f'thickness must be > 0, got {thickness!r}')
    sigma = london_conductivity(omega, london_depth, normal_conductivity)
    gamma = np.sqrt(1.0 / london_depth ** 2 + 1j * omega * MU0 * normal_conductivity)
    # gamma / sigma = j omega mu0 / gamma
    if field_side == 'one_side':
        return complex(gamma / sigma * (1.0 if math.isinf(thickness) else _coth(gamma * thickness)))
    return complex(0.5 * gamma / sigma * (1.0 if math.isinf(thickness) else _coth(0.5 * gamma * thickness)))


def sheet_inductance(london_depth, thickness=math.inf, field_side='one_side') -> float:
    """mu0 lambda coth(d / lambda) [H per square] ('both_sides': mu0 lambda / 2 coth(d / 2 lambda)): carriers and the
    magnetic field inside the film; sheet_inductance_parts splits it."""
    return film_surface_impedance(1.0, london_depth, thickness, 0.0, field_side).imag


def sheet_inductance_parts(london_depth, thickness=math.inf, field_side='one_side') -> tuple:
    """(kinetic, magnetic) parts [H per square] of sheet_inductance (module header)."""
    total = sheet_inductance(london_depth, thickness, field_side)
    ratio = thickness / london_depth * (1.0 if field_side == 'one_side' else 0.5)
    scale = MU0 * london_depth * (1.0 if field_side == 'one_side' else 0.5)
    excess = 0.0 if ratio > 300.0 else scale * ratio / math.sinh(ratio) ** 2
    return 0.5 * (total + excess), 0.5 * (total - excess)


def depth_sensitivity(london_depth, thickness=math.inf) -> float:
    """beta = d ln L / d ln lambda = 1 + 2x / sinh(2x), x = d / lambda, of a one-sided film: 2 thin, 1 thick."""
    _positive(london_depth=london_depth)
    double = 2.0 * thickness / london_depth
    return 1.0 if double > 600.0 else 1.0 + double / math.sinh(double)


# ---- kinetic inductance devices ----
def thermal_quasiparticle_density(temperature, gap, density_of_states) -> float:
    """n = 2 N_0 sqrt(2 pi kT Delta) exp(-Delta / kT) [1/m^3], kT << Delta; density_of_states N_0 per spin
    [1/(J m^3)]."""
    _positive(temperature=temperature, gap=gap, density_of_states=density_of_states)
    thermal = K_B * temperature
    return 2.0 * density_of_states * math.sqrt(2.0 * math.pi * thermal * gap) * math.exp(-gap / thermal)


def quasiparticle_conductivity_change(density, frequency, temperature, gap, density_of_states) -> complex:
    """Change of sigma / sigma_n (sigma = sigma_1 - j sigma_2) by `density` quasiparticles per m^3 of temperature T
    [K], gap Delta [J] (module header: h f, kT << Delta, first order in the density)."""
    from scipy.special import ive, kve   # exponentially scaled: exp(-xi) I_0, exp(xi) K_0
    _positive(frequency=frequency, temperature=temperature, gap=gap, density_of_states=density_of_states)
    _not_negative(density=density)
    photon, thermal = PLANCK * frequency, K_B * temperature
    half = photon / (2.0 * thermal)
    sigma_1 = (2.0 * gap / photon * density / (density_of_states * math.sqrt(2.0 * math.pi * thermal * gap))
               * -0.5 * math.expm1(-2.0 * half) * float(kve(0, half)))
    sigma_2 = (-math.pi * gap / photon * density / (2.0 * density_of_states * gap)
               * (1.0 + math.sqrt(2.0 * gap / (math.pi * thermal)) * float(ive(0, half))))
    return complex(sigma_1, -sigma_2)


def quasiparticle_inductance_change(density, frequency, temperature, gap, density_of_states, london_depth=1.0,
                                    thickness=0.0) -> float:
    """d L / L = -(beta / 2) d sigma_2 / sigma_2 of the sheet inductance of a film by `density` quasiparticles per m^3
    (sigma_2 of the film without them at h f << Delta); thickness 0: the thin limit, beta = 2."""
    change = quasiparticle_conductivity_change(density, frequency, temperature, gap, density_of_states)
    sigma_2 = math.pi * gap / (PLANCK * frequency)
    beta = 2.0 if thickness == 0.0 else depth_sensitivity(london_depth, thickness)
    return 0.5 * beta * change.imag / sigma_2


def photon_quasiparticles(photon_energy, gap, pair_breaking_efficiency) -> float:
    """eta h nu / Delta quasiparticles an absorbed photon of photon_energy [J] leaves (eta: about 0.57 far above the
    gap; h nu > 2 Delta, else it breaks no pair: ValueError)."""
    _positive(photon_energy=photon_energy, gap=gap, pair_breaking_efficiency=pair_breaking_efficiency)
    if pair_breaking_efficiency > 1.0 or photon_energy < 2.0 * gap:
        raise ValueError('a photon breaks pairs from 2 Delta on, with an efficiency <= 1')
    return pair_breaking_efficiency * photon_energy / gap


def current_inductance(inductance, current, characteristic_current):
    """L_k(I) = L_k(0) (1 + (I / I_2)^2): the small-signal inductance beside a bias current I (arrays allowed); the
    quadratic start of the pair-breaking curve, I well below I_2 (module header)."""
    _positive(characteristic_current=characteristic_current)
    return inductance * (1.0 + (np.asarray(current) / characteristic_current) ** 2)


def resonator_shift(kinetic_fraction, inductance_change):
    """d f / f = -(alpha / 2) d L_k / L_k of a resonator with the kinetic inductance fraction alpha (first order;
    arrays allowed)."""
    if not (np.all(np.asarray(kinetic_fraction) >= 0.0) and np.all(np.asarray(kinetic_fraction) <= 1.0)):
        raise ValueError(f'kinetic_fraction must be in [0, 1], got {kinetic_fraction!r}')
    return -0.5 * np.asarray(kinetic_fraction) * np.asarray(inductance_change)


def vacuum_plasma_frequency(london_depth) -> float:
    """c / lambda [rad/s]: the Drude plasma frequency (no damping) that gives a dispersive EM material this London
    depth."""
    _positive(london_depth=london_depth)
    return C0 / london_depth
