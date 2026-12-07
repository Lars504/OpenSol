"""Optical trap of a sphere (em_fdfd_sphere optical_trap): the angular spectrum of an aplanatic objective focusing an
x-polarised Gaussian pupil through a planar interface (immersion medium -> sample medium), its vector spherical wave
expansion about the sphere, the sphere's Mie scattering, the time-averaged force from the Maxwell stress tensor on a
sphere around it, and the trap (equilibrium height, stiffness, force curves); host numpy, scipy inside functions."""
# Conventions: inside this module fields go as exp(-i omega t) (Bohren & Huffman, Novotny & Hecht), so the Mie
# coefficients of em_fdfd_sphere (exp(+j omega t)) enter conjugated; forces are real either way. Lab frame: the interface
# is the plane z = 0, the immersion medium (index n1: oil and coverslip, index matched) below, the sample medium (n2,
# lossless) above; the beam travels toward +z; the objective's nominal focus (its focus without the interface, i.e. in an
# unbounded immersion medium) is (0, 0, d): d = focus_depth, how far the objective has been moved past focusing on the
# interface. The bead centre is (x, y, h), h its height above the interface.
#
# Angular spectrum. A field of plane waves E(r) = int dOmega e(k^) exp(i k k^ . r) has the 2D transverse spectrum e /
# (k k_z) (d^2 k_t = k k_z dOmega) and carries P = (2 pi)^2 / (2 Z k^2) int |e|^2 dOmega toward +z (Parseval). The
# objective (Richards-Wolf, aplanatic): e1(theta1, phi) = A l(theta1) sqrt(cos theta1) (cos phi theta^ - sin phi phi^),
# l = exp(-(sin theta1 / (f0 s_m))^2), s_m = NA / n1, theta1 <= theta_max; A from P (the power through the aperture, in
# the immersion medium): int |e1|^2 dOmega = A^2 2 pi (f0 s_m)^2 / 4 (1 - exp(-2 / f0^2)).
# Interface: each transverse component k_t keeps its value (n1 sin theta1 = n2 sin theta2), the p part (along theta^)
# takes t_p = 2 n1 c1 / (n2 c1 + n1 c2), the s part (along phi^) t_s = 2 n1 c1 / (n1 c1 + n2 c2), so the sample-side
# density is e2 = (k2 k_z2) / (k1 k_z1) t[e1] exp(-i k1 c1 d), and with dOmega2 = (n1 / n2)^2 (c1 / c2) dOmega1 every
# sample-side integral int dOmega2 e2 f(k2^) = int dOmega1 t[e1] exp(-i k1 c1 d) f(k2^(k1^)): the quadrature runs over
# the immersion angle theta1 (Gauss-Legendre on [0, theta_max]: no c2 -> 0 singularity; NA < n2 required, no total
# internal reflection) and a uniform phi grid. About the bead, the field E(r_b + r') takes exp(i k2 . r_b) per wave:
# the phase exp(i (k2 c2 h - k1 c1 d)) is the depth aberration of the interface (Torok et al. 1995).
#
# Expansion (unit-norm spherical harmonics Y_nm = y_n|m|(theta) exp(i m phi), y fully normalised, the same theta
# function for +m and -m: any consistent choice works, the vector functions below solve Maxwell's equations either way):
#   C_mn = (i m / sin theta y theta^ - y' phi^) e^{i m phi},  B_mn = (y' theta^ + i m / sin theta y phi^) e^{i m phi},
#   M_mn = z_n(k r) C_mn,  N_mn = n (n + 1) z_n / (k r) Y_mn r^ + (k r z_n)' / (k r) B_mn   (z = j: regular, h^(1):
#   outgoing). int |C|^2 dOmega = int |B|^2 dOmega = n (n + 1). The far field of a plane-wave superposition is (2 pi /
# (i k r)) (e(r^) e^{i k r} - e(-r^) e^{-i k r}); matching it with the outgoing halves of j_n gives, for E_inc = sum
# p_mn M_mn + q_mn N_mn:
#   p_mn = 4 pi i^n / (n (n + 1)) int dOmega e . C*_mn,   q_mn = 4 pi i^(n-1) / (n (n + 1)) int dOmega e . B*_mn.
# The phi integral is an FFT per theta node, the theta sum a product with the Legendre tables.
# Scattering (Bohren & Huffman a_n: electric, er; b_n: magnetic, hr): the scattered field is sum -b_n p_mn M^(3) - a_n
# q_mn N^(3); H = (1 / (i omega mu)) curl E = -(i / Z) sum (p N + q M) with the same radial factors, curl M = k N.
# Force: F = R^2 int dOmega [1/2 Re(eps E E_r* + mu H H_r*) - 1/4 (eps |E|^2 + mu |H|^2) r^] (time-averaged Maxwell
# stress on the sphere r = R in the sample medium, R = the outer radius of the radial solve: every structure inside).
# The fields of orders <= L are band-limited, so Gauss-Legendre in cos theta with L + 3 nodes and 2 L + 6 uniform phi
# points integrate the traction exactly; the incident part alone integrates to zero (no sources inside), and the
# traction couples orders n and n + 1 only, so the incident series is carried one order past the last solved Mie order
# (SphereScatterer pads a, b with a zero): then the force is exact for the truncated Mie series. Not modelled: light scattered by the bead and
# reflected back by the interface (its reflectance ~ ((n1 - n2) / (n1 + n2))^2, 0.4 % for glass / water; it matters only
# within about a wavelength of the surface).
#
# Trap: F_z along the axis on heights from the bead radius (touching the interface) to the paraxial focal height d n2 /
# n1 plus AXIAL_RANGE_WAVELENGTHS; stable zeros (F_z from + to -) refined by brentq; the one of lowest potential
# -int F_z dh is the trap; stiffnesses by central differences of STIFFNESS_STEP_FRACTION wavelengths; lateral force
# curves through it.
#
# Levitated bead (feature levitated_bead; Tebbenjohanns, Frimmer & Novotny, PRA 100, 043821 (2019): information
# radiation pattern, detection efficiencies; Seberson & Robicheaux, PRA 102, 033505 (2020): recoil heating beyond the
# dipole limit). Far field: h_n^(1)(x) -> (-i)^(n+1) e^{ix} / x and (x h_n)' -> (-i)^n e^{ix}, so the scattered field
# above goes as E_s -> F e^{i k r} / r about the bead centre r_b, in (theta^, phi^) components
#   F = (1 / k) sum_nm e^{i m phi} [-b_n p_mn (-i)^(n+1) (i m y / sin, -y') - a_n q_mn (-i)^n (y', i m y / sin)].
# A fixed detector at R k^ sees |R - r_b| = R - k^ . r_b: F_lab = F e^{-i k k^ . r_b} (lab origin). Photons: |E|^2 /
# (2 Z) per area (Z the medium's impedance), so beta = F / sqrt(2 Z hbar omega) has |beta|^2 = photons / (s sr);
# int |C_mn|^2 dOmega = n (n + 1) makes int |F|^2 dOmega / (2 Z) = P_sca (a plane wave: C_sca = 2 pi / k^2 sum (2 n +
# 1) (|a|^2 + |b|^2)). Information radiation pattern |d_i beta|^2: the bead moves, beam and detector stay, so
#   d_i F_lab = (F[d_i p, d_i q] - i k k^_i F[p, q]) e^{-i k k^ . r_b},
# d_i p, d_i q the exact position derivatives of the beam coefficients (each quadrature wave times i k_i; no finite
# step): the first term is the beam's own phase and amplitude gradient at the bead, the second the path to the
# detector (moving only the expansion origin would keep the second alone). Plane wave along z: d_z F_lab = i k (1 - cos
# theta) F_lab, the kick hbar (k_in - k_s). Backaction: the output's quantum Fisher information on r_i is 4 int |d_i
# beta|^2 dOmega, and a lossless scatterer in coherent light is a Heisenberg-limited probe, so the force noise is S_FF =
# hbar^2 int |d_i beta|^2 dOmega (two-sided [N^2/Hz]; momentum diffusion d<p_i^2>/dt) and the recoil heating
# Gamma_rec,i = S_FF / (2 m hbar Omega_i) = x_zpf,i^2 int |d_i beta|^2 [quanta/s], x_zpf^2 = hbar / (2 m Omega).
# Dipole check: |d_i beta|^2 = k^2 (delta_iz - k^_i)^2 |beta|^2 with <k^_i^2> = (1/5, 2/5, 2/5) and <k^_z> = 0 gives
# (1/5, 2/5, 7/5) N k^2.
# Detection: 'phase_sensitive' = every collected direction and polarisation homodyned at its best phase (the bound of
# any detection of the collected light): eta_i = int_aperture |d_i beta|^2 / int_4pi. 'forward_interference' = no
# local oscillator: the intensity of each forward direction (both polarisations on one detector), every direction
# weighted optimally (the bound of quadrant / split detectors in the back focal plane), the reference being the
# transmitted trapping beam plus the scattered light, beta_ref = beta_beam + beta (exact to first order in the
# displacement): Fisher rate 4 (Re beta_ref^dag d_i beta)^2 / |beta_ref|^2 per sr. Beam far field (no interface, n1 =
# n2): stationary phase of the angular spectrum, F_beam = (2 pi / (i k)) e(k^), e = A l sqrt(cos theta) (cos phi, -sin
# phi) e^{-i k cos theta d}. A dipole of real polarisability at the focus has beta = (i x real) beam and d_i beta =
# (real) beam (the Gouy phase): forward interference then reaches the phase-sensitive bound inside the beam's cone up
# to the polarisation mismatch (O(theta^2)), and nothing outside it.
# Quadrature: F of orders <= L is band-limited and |d_i F|^2 has degree <= 2 L + 2, so Gauss-Legendre in cos theta
# with L + INFORMATION_THETA_EXTRA nodes on any cos-theta interval and 2 L + INFORMATION_PHI_EXTRA phi points
# integrate the sphere and every cone exactly; the forward-interference integrand (a ratio; the beam's cone edge)
# takes INTERFERENCE_NODES, split at the beam's cone. Gas (Epstein, Phys. Rev. 23, 710 (1924); free molecular flow,
# mean free path >> R): Gamma_gas = delta p sqrt(8 m_g / (pi k_B T)) / (rho R) (momentum = energy damping rate),
# delta = 1 + pi / 8 (diffuse reflection, full accommodation) or 1 (specular). Trap: Omega_i = sqrt(k_i / m), m = rho
# 4 pi R^3 / 3 (rho the mean density inside the bead radius). Not modelled: absorption recoil and internal heating of a
# lossy bead, surfaces and the interface (the bead needs vacuum, n1 = n2 = 1), off-diagonal stiffness and
# anharmonicity, gas beyond Epstein's drag.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import C0, EPS0, ETA0, HBAR, K_B, MU0, N_A

MIN_THETA_NODES = 48
THETA_NODES_PER_RADIAN = 4.0 / math.pi   # Gauss-Legendre nodes per radian of the integrand's phase excursion
MAX_THETA_NODES = 40000
PHI_NODES_MARGIN = 16
AXIAL_SAMPLES_PER_WAVELENGTH = 8         # axial force samples per wavelength in the sample medium
AXIAL_RANGE_WAVELENGTHS = 4.0            # axial search beyond the paraxial focal height, in vacuum wavelengths
STIFFNESS_STEP_FRACTION = 1.0 / 200.0    # central-difference step / vacuum wavelength
LATERAL_SAMPLES = 41                     # lateral force curve points through the equilibrium
BRENT_EVALUATIONS_GUESS = 12             # force evaluations of one brentq refinement (time estimate)
TRAP_COLUMNS = ('wavelength', 'focus_depth', 'height', 'paraxial_height', 'stiffness_x', 'stiffness_y', 'stiffness_z',
                'transmission', 'n_equilibria')
TRAP_UNITS = ('m', 'm', 'm', 'm', 'N/m', 'N/m', 'N/m', '1', '1')
# levitated bead (module header "Levitated bead")
INFORMATION_THETA_EXTRA = 4              # Gauss-Legendre cos-theta nodes beyond the expansion order L
INFORMATION_PHI_EXTRA = 8                # phi points beyond 2 L
INTERFERENCE_NODES = ((2, 24), (4, 32))  # forward interference, per cos-theta interval: a L + b (theta, phi) nodes
DETECTION_DIRECTIONS = ('forward', 'backward', 'both')
DETECTION_SCHEMES = ('phase_sensitive', 'forward_interference')
ACCOMMODATIONS = {'diffuse': 1.0 + math.pi / 8.0, 'specular': 1.0}   # Epstein delta
ATOMIC_MASS_UNIT = 1e-3 / N_A            # kg per u (molar mass 1 g/mol)
VACUUM_INDEX_TOLERANCE = 1e-3            # |n - 1| of the medium around a levitated bead (vacuum or a dilute gas)


@dataclass(frozen=True, eq=False)
class TrapOptics:
    """Objective, interface and sample medium: NA, pupil fill factor f0, immersion index n1 (oil / coverslip), sample
    index n2 (lossless), vacuum wavelength [m], power [W] through the aperture in the immersion medium."""
    numerical_aperture: float
    fill_factor: float
    immersion_index: float
    medium_index: float
    wavelength: float
    power: float

    def __post_init__(self):
        for name in ('numerical_aperture', 'fill_factor', 'immersion_index', 'medium_index', 'wavelength', 'power'):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'optical trap: {name} must be finite and > 0, got {value!r}')
        if not self.numerical_aperture < self.immersion_index:
            raise ValueError(f'optical trap: numerical_aperture {self.numerical_aperture:g} must stay below the '
                             f'immersion index {self.immersion_index:g} (NA = n1 sin(theta_max))')
        if not self.numerical_aperture < self.medium_index:
            raise ValueError(f'optical trap: numerical_aperture {self.numerical_aperture:g} is not below the sample '
                             f'index {self.medium_index:.6g}: the outer rays would be totally reflected at the '
                             'interface (evanescent waves are not modelled); lower the NA')

    @property
    def k0(self) -> float:
        return 2.0 * math.pi / self.wavelength

    @property
    def aperture_sine(self) -> float:
        """sin(theta_max) in the immersion medium."""
        return self.numerical_aperture / self.immersion_index

    def paraxial_height(self, focus_depth) -> float:
        """Paraxial image of the nominal focus d in the sample: d n2 / n1 [m]."""
        return float(focus_depth) * self.medium_index / self.immersion_index


# ---- Legendre tables ----
def normalized_legendre(max_order, theta) -> tuple:
    """(y, dy/dtheta, y / sin theta) float64 (L + 1 [m], L + 1 [n], t) of the fully normalised associated Legendre
    functions (int |y_nm e^{i m phi}|^2 dOmega = 1; 0 for n < m) at polar angles theta (never 0 or pi)."""
    theta = np.asarray(theta, dtype=np.float64).ravel()
    cos, sin = np.cos(theta), np.sin(theta)
    if np.any(sin <= 0.0):
        raise ValueError('normalized_legendre: theta must lie strictly between 0 and pi')
    order = int(max_order)
    y = np.zeros((order + 1, order + 1, theta.size))
    y[0, 0] = 1.0 / math.sqrt(4.0 * math.pi)
    for m in range(1, order + 1):
        y[m, m] = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * sin * y[m - 1, m - 1]
    for m in range(0, order):
        y[m, m + 1] = math.sqrt(2.0 * m + 3.0) * cos * y[m, m]
        for n in range(m + 2, order + 1):
            a = math.sqrt((4.0 * n * n - 1.0) / (n * n - m * m))
            b = math.sqrt(((n - 1.0) ** 2 - m * m) / (4.0 * (n - 1.0) ** 2 - 1.0))
            y[m, n] = a * (cos * y[m, n - 1] - b * y[m, n - 2])
    derivative = np.zeros_like(y)
    for n in range(1, order + 1):
        for m in range(0, n + 1):
            lower = y[m, n - 1] if n - 1 >= m else 0.0
            derivative[m, n] = (n * cos * y[m, n]
                                - math.sqrt((2.0 * n + 1.0) / (2.0 * n - 1.0) * (n * n - m * m)) * lower) / sin
    return y, derivative, y / sin


def _projection(tables, f_theta, f_phi) -> tuple:
    """(p, q) complex128 (L + 1 [n], 2 L + 1 [m + L]) of a tangential density whose phi Fourier sums per theta node are
    f_theta / f_phi (2 L + 1 [m + L], t), already weighted by the theta quadrature (module header)."""
    y, derivative, over_sin = tables
    order = y.shape[0] - 1
    n = np.arange(order + 1)
    with np.errstate(divide='ignore'):
        scale = np.where(n > 0, 4.0 * math.pi / np.maximum(n * (n + 1), 1), 0.0)
    p_scale = scale * np.power(1j, n)
    q_scale = scale * np.power(1j, n - 1.0)
    p = np.zeros((order + 1, 2 * order + 1), dtype=np.complex128)
    q = np.zeros_like(p)
    for m in range(-order, order + 1):
        mu, column = abs(m), m + order
        f_t, f_p = f_theta[column], f_phi[column]
        p[:, column] = p_scale * (-1j * m * (over_sin[mu] @ f_t) - derivative[mu] @ f_p)
        q[:, column] = q_scale * (derivative[mu] @ f_t - 1j * m * (over_sin[mu] @ f_p))
    return p, q


def plane_wave_coefficients(max_order, theta, phi, e_theta, e_phi) -> tuple:
    """(p, q) of the plane wave (e_theta theta^ + e_phi phi^) exp(i k k^ . r) [V/m] travelling along the direction
    (theta, phi) (0 < theta < pi): the projection of a delta density (self-tests)."""
    order = int(max_order)
    tables = normalized_legendre(order, [theta])
    phases = np.exp(-1j * np.arange(-order, order + 1) * float(phi))[:, None]
    return _projection(tables, complex(e_theta) * phases, complex(e_phi) * phases)


# ---- the focused beam through the interface ----
def theta_node_count(phase_span, max_order) -> int:
    """Gauss-Legendre nodes over the aperture for an integrand phase excursion phase_span [rad] and expansion order L;
    ValueError above MAX_THETA_NODES."""
    count = MIN_THETA_NODES + int(math.ceil(THETA_NODES_PER_RADIAN * max(float(phase_span), 0.0))) + 2 * int(max_order)
    if count > MAX_THETA_NODES:
        raise ValueError(f'optical trap quadrature: {count} angular nodes needed (phase excursion {phase_span:.4g} rad), '
                         f'above {MAX_THETA_NODES}; lower the focus depths')
    return count


def spectrum_node_counts(optics, focus_depth, height_max, lateral_max, max_order) -> tuple:
    """(theta nodes, phi nodes) of trap_spectrum: the phase excursion of the depth aberration, of the bead heights up to
    height_max [m] and of lateral offsets up to lateral_max [m] over the aperture."""
    k1 = optics.immersion_index * optics.k0
    k2 = optics.medium_index * optics.k0
    sin_max = optics.aperture_sine
    cos_max = math.sqrt(1.0 - sin_max ** 2)
    cos2_max = math.sqrt(1.0 - (optics.numerical_aperture / optics.medium_index) ** 2)
    lateral_phase = k1 * sin_max * abs(float(lateral_max))
    span = (k1 * abs(float(focus_depth)) * (1.0 - cos_max) + k2 * abs(float(height_max)) * (1.0 - cos2_max)
            + lateral_phase)
    n_phi = 2 * (int(max_order) + int(math.ceil(lateral_phase)) + 4) + PHI_NODES_MARGIN
    return theta_node_count(span, max_order), n_phi


@dataclass(frozen=True, eq=False)
class TrapSpectrum:
    """Quadrature of the sample-side angular spectrum of one objective position (module header): per immersion-angle
    node the sample-side sin / cos, Fresnel t_p / t_s and the node weight (Gauss-Legendre x sin theta1 x 2 pi / n_phi x
    A l sqrt(cos theta1) x exp(-i k1 c1 d)); the uniform phi grid; the Legendre tables at the sample-side angles."""
    optics: TrapOptics
    focus_depth: float
    max_order: int
    sin2: np.ndarray
    cos2: np.ndarray
    t_p: np.ndarray
    t_s: np.ndarray
    node_weights: np.ndarray
    phi: np.ndarray
    tables: tuple
    transmission: float

    @property
    def k2(self) -> float:
        return self.optics.medium_index * self.optics.k0


def beam_amplitude(optics) -> float:
    """A [V/m per sr] of the pupil field so the beam carries optics.power through the aperture (module header)."""
    k1 = optics.immersion_index * optics.k0
    impedance = ETA0 / optics.immersion_index
    width = (optics.fill_factor * optics.aperture_sine) ** 2 / 4.0 * (1.0 - math.exp(-2.0 / optics.fill_factor ** 2))
    return math.sqrt(optics.power * 2.0 * impedance * k1 ** 2 / ((2.0 * math.pi) ** 3 * width))


def trap_spectrum(optics, focus_depth, max_order, height_max, lateral_max) -> TrapSpectrum:
    """TrapSpectrum of the objective at focus depth d [m], expansion order L, for bead heights up to height_max [m]
    and lateral offsets up to lateral_max [m]."""
    focus_depth = float(focus_depth)
    if not math.isfinite(focus_depth):
        raise ValueError(f'optical trap: focus depth must be finite [m], got {focus_depth!r}')
    n1, n2 = optics.immersion_index, optics.medium_index
    k1 = n1 * optics.k0
    n_theta, n_phi = spectrum_node_counts(optics, focus_depth, height_max, lateral_max, max_order)
    theta_max = math.asin(optics.aperture_sine)
    nodes, weights = np.polynomial.legendre.leggauss(n_theta)
    theta1 = 0.5 * theta_max * (nodes + 1.0)
    weights = 0.5 * theta_max * weights
    sin1, cos1 = np.sin(theta1), np.cos(theta1)
    sin2 = n1 / n2 * sin1
    cos2 = np.sqrt(1.0 - sin2 ** 2)
    t_s = 2.0 * n1 * cos1 / (n1 * cos1 + n2 * cos2)
    t_p = 2.0 * n1 * cos1 / (n2 * cos1 + n1 * cos2)
    pupil = np.exp(-(sin1 / (optics.fill_factor * optics.aperture_sine)) ** 2)
    node_weights = (weights * sin1 * (2.0 * math.pi / n_phi) * beam_amplitude(optics) * pupil * np.sqrt(cos1)
                    * np.exp(-1j * k1 * cos1 * focus_depth))
    power_weights = weights * sin1 * pupil ** 2 * cos1
    transmitted = 0.5 * n2 * cos2 / (n1 * cos1) * (t_p ** 2 + t_s ** 2)
    transmission = float(np.sum(power_weights * transmitted) / np.sum(power_weights))
    return TrapSpectrum(optics=optics, focus_depth=focus_depth, max_order=int(max_order), sin2=sin2, cos2=cos2,
                        t_p=t_p, t_s=t_s, node_weights=node_weights.astype(np.complex128),
                        phi=2.0 * math.pi * np.arange(n_phi) / n_phi,
                        tables=normalized_legendre(max_order, np.arccos(cos2)), transmission=transmission)


def _spectrum_components(spectrum, position) -> tuple:
    """(g_theta, g_phi) complex128 (t, n_phi): the weighted sample-side theta^ / phi^ amplitudes of every quadrature
    wave with the phase exp(i k2 . r) of the point r = position (lab frame) [m]."""
    x, y, z = (float(value) for value in position)
    k2 = spectrum.k2
    cos_phi, sin_phi = np.cos(spectrum.phi), np.sin(spectrum.phi)
    axial = spectrum.node_weights * np.exp(1j * k2 * spectrum.cos2 * z)
    base = axial[:, None] * np.exp(1j * (k2 * spectrum.sin2)[:, None] * (x * cos_phi + y * sin_phi)[None, :])
    return base * (spectrum.t_p[:, None] * cos_phi[None, :]), base * (-spectrum.t_s[:, None] * sin_phi[None, :])


def beam_coefficients(spectrum, position) -> tuple:
    """(p, q) complex128 (L + 1, 2 L + 1) of the incident field expanded about the bead centre `position` (x, y, h)
    [m] (lab frame)."""
    g_theta, g_phi = _spectrum_components(spectrum, position)
    order = spectrum.max_order
    columns = np.arange(-order, order + 1) % spectrum.phi.size
    f_theta = np.fft.fft(g_theta, axis=1)[:, columns].T
    f_phi = np.fft.fft(g_phi, axis=1)[:, columns].T
    return _projection(spectrum.tables, f_theta, f_phi)


def spectrum_field(spectrum, points) -> np.ndarray:
    """complex128 (n, 3) Cartesian incident E [V/m] at lab-frame points (n, 3) [m] by direct summation of the
    quadrature waves (self-tests, diagnostics)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cos_phi, sin_phi = np.cos(spectrum.phi), np.sin(spectrum.phi)
    sin2, cos2 = spectrum.sin2[:, None], spectrum.cos2[:, None]
    theta_hat = (cos2 * cos_phi[None, :], cos2 * sin_phi[None, :], -np.broadcast_to(sin2, (sin2.size, cos_phi.size)))
    phi_hat = (-np.broadcast_to(sin_phi, (sin2.size, sin_phi.size)), np.broadcast_to(cos_phi, (sin2.size, cos_phi.size)),
               np.zeros((sin2.size, cos_phi.size)))
    field = np.zeros((points.shape[0], 3), dtype=np.complex128)
    for index, point in enumerate(points):
        g_theta, g_phi = _spectrum_components(spectrum, point)
        for axis in range(3):
            field[index, axis] = np.sum(g_theta * theta_hat[axis] + g_phi * phi_hat[axis])
    return field


# ---- the sphere and the stress integral ----
@dataclass(frozen=True, eq=False)
class SphereScatterer:
    """A spherically symmetric scatterer in the sample medium: bead radius [m] (its outermost non-medium shell), the
    stress-sphere radius [m] (the outer end of its radial solve), real relative eps / mu of the medium, Bohren &
    Huffman Mie coefficients a (electric), b (magnetic) complex128 (L + 1,) (index n, a[0] = b[0] = 0; the last order
    a zero pad, module header)."""
    bead_radius: float
    stress_radius: float
    medium_eps: float
    medium_mu: float
    a: np.ndarray
    b: np.ndarray

    @property
    def max_order(self) -> int:
        return int(self.a.size - 1)

    @property
    def medium_index(self) -> float:
        return math.sqrt(self.medium_eps * self.medium_mu)


@dataclass(frozen=True, eq=False)
class StressSphere:
    """Quadrature of the Maxwell stress on r = R (module header): Gauss-Legendre cos theta nodes and weights, the phi
    grid, exp(i m phi), the Legendre tables there and the radial factors of incident + scattered fields per order."""
    radius: float
    eps: float
    mu: float
    impedance: float
    cos_t: np.ndarray
    sin_t: np.ndarray
    weights: np.ndarray
    phi: np.ndarray
    phases: np.ndarray
    tables: tuple
    radial: dict


def stress_sphere(scatterer, wavelength) -> StressSphere:
    """StressSphere of a scatterer at vacuum wavelength [m]."""
    from scipy.special import spherical_jn, spherical_yn
    order = scatterer.max_order
    if order < 1:
        raise ValueError('optical trap: the scatterer needs Mie coefficients of orders >= 1')
    eps = EPS0 * scatterer.medium_eps
    mu = MU0 * scatterer.medium_mu
    k = 2.0 * math.pi / float(wavelength) * scatterer.medium_index
    x = k * float(scatterer.stress_radius)
    n = np.arange(order + 1)
    j, dj = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yv, dyv = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    h, dh = j + 1j * yv, dj + 1j * dyv
    regular_slope, outgoing_slope = (j + x * dj) / x, (h + x * dh) / x
    angular = n * (n + 1) / x
    a, b = scatterer.a, scatterer.b
    radial = {'e_c': j - b * h, 'e_r': angular * (j - a * h), 'e_b': regular_slope - a * outgoing_slope,
              'h_r': angular * (j - b * h), 'h_b': regular_slope - b * outgoing_slope, 'h_c': j - a * h}
    radial = {name: np.where(n > 0, values, 0.0).astype(np.complex128) for name, values in radial.items()}
    nodes, weights = np.polynomial.legendre.leggauss(order + 3)
    n_phi = 2 * order + 6
    phi = 2.0 * math.pi * np.arange(n_phi) / n_phi
    phases = np.exp(1j * np.outer(np.arange(-order, order + 1), phi))
    return StressSphere(radius=float(scatterer.stress_radius), eps=eps, mu=mu, impedance=math.sqrt(mu / eps),
                        cos_t=nodes, sin_t=np.sqrt(1.0 - nodes ** 2), weights=weights, phi=phi, phases=phases,
                        tables=normalized_legendre(order, np.arccos(nodes)), radial=radial)


def stress_force(sphere, p, q) -> np.ndarray:
    """float64 (3,) time-averaged force [N] on everything inside the stress sphere for the incident coefficients
    (p, q) (module header)."""
    e_field, h_field, e_radial, h_radial = sphere_surface_fields(sphere, p, q)
    energy = sphere.eps * np.sum(np.abs(e_field) ** 2, axis=0) + sphere.mu * np.sum(np.abs(h_field) ** 2, axis=0)
    traction = (0.5 * (sphere.eps * e_field * np.conj(e_radial) + sphere.mu * h_field * np.conj(h_radial)).real
                - 0.25 * energy * sphere_normals(sphere))
    weights = sphere.weights[:, None] * (2.0 * math.pi / sphere.phi.size) * sphere.radius ** 2
    return np.sum(traction * weights, axis=(1, 2))


def sphere_normals(sphere) -> np.ndarray:
    """float64 (3, theta, phi) outward unit normals r^ at the stress-sphere nodes."""
    cos_t, sin_t = sphere.cos_t[:, None], sphere.sin_t[:, None]
    cos_p, sin_p = np.cos(sphere.phi)[None, :], np.sin(sphere.phi)[None, :]
    return np.stack(np.broadcast_arrays(sin_t * cos_p, sin_t * sin_p, cos_t * np.ones_like(cos_p)))


def sphere_surface_fields(sphere, p, q) -> tuple:
    """(E, H complex128 (3, theta, phi) Cartesian [V/m, A/m], E_r, H_r (theta, phi)) of incident + scattered field on
    the stress-sphere nodes for incident coefficients (p, q); a = b = 0 gives the incident series alone."""
    y, derivative, over_sin = sphere.tables
    order = y.shape[0] - 1
    radial = sphere.radial
    components = np.zeros((6, 2 * order + 1, sphere.cos_t.size), dtype=np.complex128)
    for m in range(-order, order + 1):
        mu, column = abs(m), m + order
        values, slopes, ratios = y[mu], derivative[mu], over_sin[mu]
        p_m, q_m = p[:, column], q[:, column]
        e_c, e_b, e_r = p_m * radial['e_c'], q_m * radial['e_b'], q_m * radial['e_r']
        h_r, h_b, h_c = p_m * radial['h_r'], p_m * radial['h_b'], q_m * radial['h_c']
        components[0, column] = e_r @ values
        components[1, column] = 1j * m * (e_c @ ratios) + e_b @ slopes
        components[2, column] = -(e_c @ slopes) + 1j * m * (e_b @ ratios)
        components[3, column] = h_r @ values
        components[4, column] = h_b @ slopes + 1j * m * (h_c @ ratios)
        components[5, column] = 1j * m * (h_b @ ratios) - h_c @ slopes
    fields = np.einsum('cms,mp->csp', components, sphere.phases)   # (6, theta, phi) spherical components
    fields[3:] *= -1j / sphere.impedance
    cos_t, sin_t = sphere.cos_t[:, None], sphere.sin_t[:, None]
    cos_p, sin_p = np.cos(sphere.phi)[None, :], np.sin(sphere.phi)[None, :]

    def cartesian(radial_part, theta_part, phi_part):
        return np.stack((radial_part * sin_t * cos_p + theta_part * cos_t * cos_p - phi_part * sin_p,
                         radial_part * sin_t * sin_p + theta_part * cos_t * sin_p + phi_part * cos_p,
                         radial_part * cos_t - theta_part * sin_t))

    return cartesian(*fields[:3]), cartesian(*fields[3:]), fields[0], fields[3]


def force_evaluation_flops(n_theta, n_phi, max_order) -> float:
    """Real flops of one force evaluation (beam_coefficients + stress_force; time estimate): the per-wave phases (an
    exp ~ 20 flops), two phi FFTs, the projections and the stress fields."""
    order = int(max_order)
    terms = (2 * order + 1) * (order + 1)
    waves = float(n_theta) * float(n_phi)
    fft = 2.0 * 5.0 * waves * math.log2(max(int(n_phi), 2))
    projection = 4.0 * 8.0 * terms * float(n_theta)
    nodes = order + 3
    points = nodes * (2 * order + 6)
    stress = 12.0 * 8.0 * terms * nodes + 6.0 * 8.0 * (2 * order + 1) * points + 80.0 * points
    return 40.0 * waves + fft + projection + stress


# numpy calls of one force evaluation on small arrays, counted from the code: per m of _projection 18 (row views, four
# matvecs, scalings, stores) and of sphere_surface_fields 36 (tables / coefficient views, six radial products, twelve
# matvecs, the 1j m terms, stores); outside the m loops ~120 (_spectrum_components' phases and products, the FFTs and
# their column picks, _projection's scales, the einsum, both cartesian conversions, sphere_normals and the traction sums)
FORCE_CALLS_PER_M = 18 + 36
FORCE_FIXED_CALLS = 120


def force_evaluation_numpy_calls(max_order) -> float:
    """Small-array numpy calls of one force evaluation (beam_coefficients + stress_force; time estimate): its loops over
    the 2 L + 1 azimuthal orders m dominate (L = 7: ~930 calls against ~1 Mflop of arithmetic)."""
    return float(FORCE_CALLS_PER_M * (2 * int(max_order) + 1) + FORCE_FIXED_CALLS)


# ---- the trap ----
@dataclass(frozen=True, eq=False)
class TrapRecord:
    """The trap of one objective position: focus depth d [m], equilibrium bead-centre height [m] (NaN: no stable
    equilibrium above the surface), stiffness (k_x, k_y, k_z) [N/m] there (NaN likewise), every stable height found,
    the paraxial focal height d n2 / n1 [m], the interface power transmission, the axial force curve (heights, F_z)
    and the lateral curves through the equilibrium (offsets, F_x along x, F_y along y), force evaluations."""
    focus_depth: float
    height: float
    stiffness: np.ndarray
    stable_heights: tuple
    paraxial_height: float
    transmission: float
    axial_heights: np.ndarray
    axial_force: np.ndarray
    lateral_offsets: np.ndarray
    lateral_force_x: np.ndarray
    lateral_force_y: np.ndarray
    evaluations: int


def axial_heights(optics, scatterer, focus_depth) -> np.ndarray:
    """Bead-centre heights [m] of the axial force scan: from the bead radius to the paraxial focal height plus
    AXIAL_RANGE_WAVELENGTHS, AXIAL_SAMPLES_PER_WAVELENGTH per wavelength in the medium."""
    low = float(scatterer.bead_radius)
    high = max(optics.paraxial_height(focus_depth), low) + AXIAL_RANGE_WAVELENGTHS * optics.wavelength
    step = optics.wavelength / (optics.medium_index * AXIAL_SAMPLES_PER_WAVELENGTH)
    return np.linspace(low, high, int(math.ceil((high - low) / step)) + 1)


def trap_evaluation_count(n_heights, n_stable_guess=1) -> int:
    """Force evaluations of analyse_trap: the axial scan, the brentq refinements, the six stiffness points and the two
    lateral curves (time estimate)."""
    return int(n_heights) + int(n_stable_guess) * BRENT_EVALUATIONS_GUESS + 6 + 2 * LATERAL_SAMPLES


def trap_work_estimate(numerical_aperture, immersion_index, wavelength, focus_depth, lateral_range,
                       max_order) -> tuple:
    """(theta nodes, phi nodes, force evaluations) of one focus depth before the run: the sample index is not known
    yet, so n2 = n1 for the scan and k0 NA (the bound of k2 (1 - cos theta2_max)) for the height phase."""
    k0 = 2.0 * math.pi / float(wavelength)
    n1 = float(immersion_index)
    sin_max = min(float(numerical_aperture) / n1, 1.0)
    height_max = abs(float(focus_depth)) + AXIAL_RANGE_WAVELENGTHS * float(wavelength)
    lateral_phase = n1 * k0 * sin_max * abs(float(lateral_range))
    span = (n1 * k0 * abs(float(focus_depth)) * (1.0 - math.sqrt(1.0 - sin_max ** 2))
            + k0 * float(numerical_aperture) * height_max + lateral_phase)
    n_theta = min(MIN_THETA_NODES + int(math.ceil(THETA_NODES_PER_RADIAN * span)) + 2 * int(max_order),
                  MAX_THETA_NODES)
    n_phi = 2 * (int(max_order) + int(math.ceil(lateral_phase)) + 4) + PHI_NODES_MARGIN
    n_heights = int(math.ceil(height_max * n1 * AXIAL_SAMPLES_PER_WAVELENGTH / float(wavelength))) + 1
    return n_theta, n_phi, trap_evaluation_count(n_heights)


def trap_memory_items(n_theta, n_phi, max_order) -> tuple:
    """Host (label, bytes) of one force evaluation: the weighted quadrature waves, their phases and FFTs (about 8
    complex128 per wave) with the Legendre tables at the sample angles; the stress sphere's tables and fields."""
    order = int(max_order)
    waves = int(n_theta) * int(n_phi)
    tables = 3 * 8 * (order + 1) ** 2
    nodes = order + 3
    return (('optical trap angular spectrum (complex128 per quadrature wave, Legendre tables)',
             8 * 16 * waves + tables * int(n_theta)),
            ('optical trap stress sphere (Legendre tables, multipole and surface fields)',
             tables * nodes + 6 * 16 * (2 * order + 1) * nodes + 24 * 16 * nodes * (2 * order + 6)))


def analyse_trap(optics, scatterer, sphere, focus_depth, lateral_range) -> TrapRecord:
    """TrapRecord of the objective at focus depth d [m] (module header "Trap"); lateral_range [m]: half width of the
    lateral force curves."""
    from scipy.optimize import brentq
    lateral_range = float(lateral_range)
    if not (math.isfinite(lateral_range) and lateral_range > 0.0):
        raise ValueError(f'optical trap: lateral_range must be finite and > 0 [m], got {lateral_range!r}')
    heights = axial_heights(optics, scatterer, focus_depth)
    step = optics.wavelength * STIFFNESS_STEP_FRACTION
    spectrum = trap_spectrum(optics, focus_depth, scatterer.max_order, heights[-1] + step, lateral_range)
    count = [0]

    def force(x, y, h):
        count[0] += 1
        return stress_force(sphere, *beam_coefficients(spectrum, (x, y, h)))

    def axial(h):
        return float(force(0.0, 0.0, h)[2])

    forces = np.array([axial(h) for h in heights])
    potential = np.concatenate(([0.0], -np.cumsum(0.5 * (forces[1:] + forces[:-1]) * np.diff(heights))))
    candidates = []
    for index in range(heights.size - 1):
        if forces[index] > 0.0 >= forces[index + 1]:
            root = (float(heights[index + 1]) if forces[index + 1] == 0.0
                    else float(brentq(axial, heights[index], heights[index + 1], xtol=1e-4 * step)))
            candidates.append((potential[index] - 0.5 * forces[index] * (root - heights[index]), root))
    offsets = np.linspace(-lateral_range, lateral_range, LATERAL_SAMPLES)
    nan_curve = np.full(offsets.size, np.nan)
    if not candidates:
        return TrapRecord(focus_depth=float(focus_depth), height=math.nan, stiffness=np.full(3, np.nan),
                          stable_heights=(), paraxial_height=optics.paraxial_height(focus_depth),
                          transmission=spectrum.transmission, axial_heights=heights, axial_force=forces,
                          lateral_offsets=offsets, lateral_force_x=nan_curve, lateral_force_y=nan_curve.copy(),
                          evaluations=count[0])
    height = min(candidates)[1]
    stiffness = np.array([
        -(force(step, 0.0, height)[0] - force(-step, 0.0, height)[0]) / (2.0 * step),
        -(force(0.0, step, height)[1] - force(0.0, -step, height)[1]) / (2.0 * step),
        -(axial(height + step) - axial(height - step)) / (2.0 * step)])
    curve_x = np.array([force(offset, 0.0, height)[0] for offset in offsets])
    curve_y = np.array([force(0.0, offset, height)[1] for offset in offsets])
    return TrapRecord(focus_depth=float(focus_depth), height=height, stiffness=stiffness,
                      stable_heights=tuple(sorted(root for _, root in candidates)),
                      paraxial_height=optics.paraxial_height(focus_depth), transmission=spectrum.transmission,
                      axial_heights=heights, axial_force=forces, lateral_offsets=offsets, lateral_force_x=curve_x,
                      lateral_force_y=curve_y, evaluations=count[0])


# ---- the levitated bead (module header "Levitated bead") ----
def photon_flux_scale(scatterer, wavelength) -> float:
    """1 / sqrt(2 Z hbar omega): beta = F x this has |beta|^2 = photons / (s sr) for a far-field amplitude F [V] in the
    scatterer's medium (impedance Z) at vacuum wavelength [m]."""
    impedance = ETA0 * math.sqrt(scatterer.medium_mu / scatterer.medium_eps)
    omega = 2.0 * math.pi * C0 / float(wavelength)
    return 1.0 / math.sqrt(2.0 * impedance * HBAR * omega)


def direction_grid(cos_low, cos_high, n_theta, n_phi) -> tuple:
    """(cos theta (t,), phi (f,), solid-angle weights (t, f) [sr]): Gauss-Legendre in cos theta on [cos_low,
    cos_high] times a uniform phi grid (nodes never at the poles)."""
    low, high = float(cos_low), float(cos_high)
    if not -1.0 <= low < high <= 1.0:
        raise ValueError(f'direction grid: need -1 <= cos_low < cos_high <= 1, got {low!r}, {high!r}')
    n_theta, n_phi = int(n_theta), int(n_phi)
    nodes, weights = np.polynomial.legendre.leggauss(n_theta)
    cos_theta = 0.5 * (high - low) * nodes + 0.5 * (high + low)
    phi = 2.0 * math.pi * np.arange(n_phi) / n_phi
    return cos_theta, phi, np.outer(0.5 * (high - low) * weights, np.full(n_phi, 2.0 * math.pi / n_phi))


def _unit_directions(cos_theta, phi) -> np.ndarray:
    """float64 (3, t, f) unit vectors k^ of the directions cos_theta (t,) x phi (f,)."""
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta ** 2, 0.0))[:, None]
    return np.stack(np.broadcast_arrays(sin_theta * np.cos(phi)[None, :], sin_theta * np.sin(phi)[None, :],
                                        cos_theta[:, None] * np.ones(phi.size)[None, :]))


def scattered_far_field(scatterer, wavelength, p, q, cos_theta, phi) -> np.ndarray:
    """complex128 (..., 2, t, f) theta^ / phi^ far-field amplitudes F [V] (E_s -> F e^{i k r} / r about the bead
    centre, exp(-i omega t); module header) of the scatterer lit by the incident coefficients p, q (..., L + 1, 2 L + 1)
    at vacuum wavelength [m], in the directions cos_theta (t,) (strictly inside (-1, 1)) x phi (f,)."""
    p, q = np.asarray(p, dtype=np.complex128), np.asarray(q, dtype=np.complex128)
    order = scatterer.max_order
    if p.shape != q.shape or p.shape[-2:] != (order + 1, 2 * order + 1):
        raise ValueError(f'scattered far field: coefficients of shape (..., {order + 1}, {2 * order + 1}) needed (the '
                         f'scatterer has orders up to {order}), got {p.shape} and {q.shape}')
    cos_theta = np.asarray(cos_theta, dtype=np.float64).ravel()
    phi = np.asarray(phi, dtype=np.float64).ravel()
    _, slopes, ratios = normalized_legendre(order, np.arccos(cos_theta))
    n = np.arange(order + 1)
    m = np.arange(-order, order + 1)
    c_part = (-scatterer.b * np.power(-1j, n + 1))[:, None] * p   # (..., n, m): the M (C_mn) waves
    b_part = (-scatterer.a * np.power(-1j, n))[:, None] * q       # the N (B_mn) waves
    slopes = slopes[np.abs(m)]                                   # (m, n, t): y'
    ratios = ratios[np.abs(m)] * m[:, None, None]                # m y / sin theta
    theta_part = (1j * np.einsum('...nm,mnt->...mt', c_part, ratios)
                  + np.einsum('...nm,mnt->...mt', b_part, slopes))
    phi_part = (-np.einsum('...nm,mnt->...mt', c_part, slopes)
                + 1j * np.einsum('...nm,mnt->...mt', b_part, ratios))
    phases = np.exp(1j * np.outer(m, phi))
    k = 2.0 * math.pi * scatterer.medium_index / float(wavelength)
    return np.stack((np.einsum('...mt,mf->...tf', theta_part, phases),
                     np.einsum('...mt,mf->...tf', phi_part, phases)), axis=-3) / k


def beam_far_field(optics, focus_depth, cos_theta, phi) -> np.ndarray:
    """complex128 (2, t, f) theta^ / phi^ far-field amplitude F [V] (E -> F e^{i k R} / R about the lab origin) of the
    focused beam beyond its focus (module header; 0 outside its aperture cone and backward). Only without an interface
    (immersion_index = medium_index): ValueError otherwise."""
    n = optics.medium_index
    if abs(optics.immersion_index - n) > 1e-12 * n:
        raise ValueError(f'beam far field: modelled only without an interface (immersion_index '
                         f'{optics.immersion_index:g} = medium index {n:.6g})')
    k = n * optics.k0
    cos_theta = np.asarray(cos_theta, dtype=np.float64).ravel()
    phi = np.asarray(phi, dtype=np.float64).ravel()
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta ** 2, 0.0))
    inside = (cos_theta > 0.0) & (sin_theta <= optics.aperture_sine)
    pupil = np.exp(-(sin_theta / (optics.fill_factor * optics.aperture_sine)) ** 2)
    radial = np.where(inside, beam_amplitude(optics) * pupil * np.sqrt(np.maximum(cos_theta, 0.0))
                      * np.exp(-1j * k * cos_theta * float(focus_depth)), 0.0)
    return (2.0 * math.pi / (1j * k)) * np.stack((radial[:, None] * np.cos(phi)[None, :],
                                                   -radial[:, None] * np.sin(phi)[None, :]))


def beam_gradient_coefficients(spectrum, position) -> tuple:
    """(p, q) of beam_coefficients at the bead centre `position` (x, y, h) [m] and their exact derivatives (dp, dq)
    complex128 (3, L + 1, 2 L + 1) [per m] with respect to the centre's x, y, z: each quadrature wave times i k_i."""
    g_theta, g_phi = _spectrum_components(spectrum, position)
    k2 = spectrum.k2
    transverse = k2 * spectrum.sin2[:, None]
    factors = (None, 1j * transverse * np.cos(spectrum.phi)[None, :], 1j * transverse * np.sin(spectrum.phi)[None, :],
               1j * k2 * spectrum.cos2[:, None])
    order = spectrum.max_order
    columns = np.arange(-order, order + 1) % spectrum.phi.size
    sets = []
    for factor in factors:
        theta_part = g_theta if factor is None else g_theta * factor
        phi_part = g_phi if factor is None else g_phi * factor
        sets.append(_projection(spectrum.tables, np.fft.fft(theta_part, axis=1)[:, columns].T,
                                np.fft.fft(phi_part, axis=1)[:, columns].T))
    return (sets[0][0], sets[0][1], np.stack([entry[0] for entry in sets[1:]]),
            np.stack([entry[1] for entry in sets[1:]]))


@dataclass(frozen=True, eq=False)
class InformationPattern:
    """Scattered light of a bead at `position` (3,) [m] (lab frame) and its derivative with respect to the bead's
    position (module header "Levitated bead"), from the incident coefficients p, q (L + 1, 2 L + 1) about the bead
    centre and their position derivatives dp, dq (3, L + 1, 2 L + 1) [per m]; beam = (TrapOptics, focus depth) of the
    trapping beam (interference_fractions; None: not available). Over the whole sphere: scattered_rate [photons/s] and
    total (3,) = int |d_i beta|^2 dOmega [1 / (s m^2)]. Complex amplitudes stay inside: only real numbers leave it."""
    scatterer: SphereScatterer
    wavelength: float
    position: np.ndarray
    p: np.ndarray
    q: np.ndarray
    dp: np.ndarray
    dq: np.ndarray
    beam: tuple | None
    flux_scale: float
    scattered_rate: float = math.nan
    total: np.ndarray | None = None

    @property
    def k(self) -> float:
        """Wave number in the medium [1/m]."""
        return 2.0 * math.pi * self.scatterer.medium_index / self.wavelength

    def _amplitudes(self, cos_theta, phi) -> tuple:
        """(beta (2, t, f), d beta / d r_i (3, 2, t, f)) complex128 photon-flux amplitudes [sqrt(photons / (s sr)), per
        m] referred to the lab origin (fixed detectors)."""
        fields = scattered_far_field(self.scatterer, self.wavelength, np.concatenate((self.p[None], self.dp)),
                                     np.concatenate((self.q[None], self.dq)), cos_theta, phi)   # (4, 2, t, f)
        unit = _unit_directions(np.asarray(cos_theta, dtype=np.float64).ravel(),
                                np.asarray(phi, dtype=np.float64).ravel())
        phase = self.flux_scale * np.exp(-1j * self.k * np.tensordot(self.position, unit, axes=1))
        beta = fields[0] * phase
        d_beta = (fields[1:] - 1j * self.k * unit[:, None] * fields[0][None]) * phase
        return beta, d_beta

    def density(self, cos_theta, phi) -> np.ndarray:
        """float64 (3, t, f) information radiation pattern |d_i beta|^2 [photons / (s sr m^2)] (both polarisations) in
        the directions cos_theta (t,) x phi (f,)."""
        return np.sum(np.abs(self._amplitudes(cos_theta, phi)[1]) ** 2, axis=1)

    def _integral(self, cos_low, cos_high) -> tuple:
        """(photons / s, (3,) int |d_i beta|^2 dOmega) over the cos-theta interval (exact quadrature, module header)."""
        order = self.scatterer.max_order
        cos_theta, phi, weights = direction_grid(cos_low, cos_high, order + INFORMATION_THETA_EXTRA,
                                                 2 * order + INFORMATION_PHI_EXTRA)
        beta, d_beta = self._amplitudes(cos_theta, phi)
        return (float(np.sum(weights * np.sum(np.abs(beta) ** 2, axis=0))),
                np.sum(weights * np.sum(np.abs(d_beta) ** 2, axis=1), axis=(1, 2)))

    def cone_edge(self, numerical_aperture) -> float:
        """cos of the half angle of a collection cone of numerical_aperture (NA = n sin theta, 0 < NA <= n)."""
        aperture, index = float(numerical_aperture), self.scatterer.medium_index
        if not (math.isfinite(aperture) and 0.0 < aperture <= index * (1.0 + 1e-12)):
            raise ValueError(f'detection numerical aperture must lie in (0, n = {index:.6g}], got {aperture!r}')
        return math.sqrt(max(1.0 - (aperture / index) ** 2, 0.0))

    def collected(self, direction, numerical_aperture) -> np.ndarray:
        """float64 (3,) int |d_i beta|^2 dOmega [1 / (s m^2)] over the collection cone(s) of numerical_aperture about +z
        ('forward'), -z ('backward') or both."""
        if direction not in DETECTION_DIRECTIONS:
            raise ValueError(f'detection direction must be one of {DETECTION_DIRECTIONS}, got {direction!r}')
        edge = self.cone_edge(numerical_aperture)
        parts = []
        if direction in ('forward', 'both'):
            parts.append(self._integral(edge, 1.0)[1])
        if direction in ('backward', 'both'):
            parts.append(self._integral(-1.0, -edge)[1])
        return np.sum(parts, axis=0)

    def fractions(self, direction, numerical_aperture) -> np.ndarray:
        """float64 (3,) phase-sensitive detection efficiencies: collected / total per axis."""
        return self.collected(direction, numerical_aperture) / self.total

    def interference_fractions(self, numerical_aperture) -> np.ndarray:
        """float64 (3,) efficiencies of forward intensity detection within numerical_aperture, every direction its own
        weight, the transmitted trapping beam plus the scattered light as the reference (module header): Fisher rate
        over the quantum Fisher rate 4 total."""
        if self.beam is None:
            raise ValueError('forward interference needs the transmitted trapping beam (trap_information without an '
                             'interface)')
        optics, depth = self.beam
        edge = self.cone_edge(numerical_aperture)
        beam_edge = math.sqrt(1.0 - (optics.numerical_aperture / optics.medium_index) ** 2)
        intervals = [(max(edge, beam_edge), 1.0)] + ([(edge, beam_edge)] if edge < beam_edge else [])
        order = self.scatterer.max_order
        (theta_a, theta_b), (phi_a, phi_b) = INTERFERENCE_NODES
        collected = np.zeros(3)
        for low, high in intervals:
            cos_theta, phi, weights = direction_grid(low, high, theta_a * order + theta_b, phi_a * order + phi_b)
            beta, d_beta = self._amplitudes(cos_theta, phi)
            reference = beta + self.flux_scale * beam_far_field(optics, depth, cos_theta, phi)
            power = np.sum(np.abs(reference) ** 2, axis=0)
            overlap = np.sum((np.conj(reference)[None] * d_beta).real, axis=1)   # (3, t, f) Re beta_ref^dag d beta
            ratio = np.divide(overlap ** 2, power, out=np.zeros_like(overlap), where=power > 0.0)
            collected += np.sum(weights * ratio, axis=(1, 2))
        return collected / self.total


def information_pattern(scatterer, wavelength, position, p, q, dp, dq, beam=None) -> InformationPattern:
    """InformationPattern of the scatterer at `position` (3,) [m] (lab frame), vacuum wavelength [m], lit by the
    incident coefficients p, q (L + 1, 2 L + 1) with position derivatives dp, dq (3, L + 1, 2 L + 1) [per m]; beam =
    (TrapOptics, focus depth) for interference_fractions. ValueError when it radiates no information on an axis."""
    order = scatterer.max_order
    shape = (order + 1, 2 * order + 1)
    position = np.asarray(position, dtype=np.float64).reshape(3)
    arrays = [np.asarray(value, dtype=np.complex128) for value in (p, q, dp, dq)]
    if [array.shape for array in arrays] != [shape, shape, (3,) + shape, (3,) + shape]:
        raise ValueError(f'information pattern: p, q need shape {shape} and dp, dq (3,) + {shape} (the scatterer has '
                         f'orders up to {order}), got {[array.shape for array in arrays]}')
    pattern = InformationPattern(scatterer=scatterer, wavelength=float(wavelength), position=position, p=arrays[0],
                                 q=arrays[1], dp=arrays[2], dq=arrays[3], beam=beam,
                                 flux_scale=photon_flux_scale(scatterer, wavelength))
    rate, total = pattern._integral(-1.0, 1.0)
    if not (math.isfinite(rate) and rate > 0.0 and np.all(np.isfinite(total)) and np.all(total > 0.0)):
        raise ValueError(f'information pattern: the bead scatters {rate!r} photons/s with position information '
                         f'{total.tolist()} 1/(s m^2) per axis; every value must be finite and > 0')
    return replace(pattern, scattered_rate=rate, total=total)


def trap_information(optics, scatterer, focus_depth, height) -> InformationPattern:
    """InformationPattern of the bead centred on the axis at `height` [m] in the beam of focus depth d [m] (exact beam
    gradient; with the transmitted beam for interference_fractions when there is no interface)."""
    position = (0.0, 0.0, float(height))
    spectrum = trap_spectrum(optics, focus_depth, scatterer.max_order, abs(float(height)), 0.0)
    p, q, dp, dq = beam_gradient_coefficients(spectrum, position)
    no_interface = abs(optics.immersion_index - optics.medium_index) <= 1e-12 * optics.medium_index
    return information_pattern(scatterer, optics.wavelength, position, p, q, dp, dq,
                               (optics, float(focus_depth)) if no_interface else None)


def absorbed_fraction(scatterer) -> float:
    """C_abs / C_ext of the scatterer in a plane wave (0 for a lossless bead): 1 - sum (2n+1) (|a|^2 + |b|^2) / sum
    (2n+1) Re(a + b); 0 when it scatters nothing."""
    weights = 2.0 * np.arange(scatterer.a.size) + 1.0
    extinction = float(np.sum(weights * (scatterer.a + scatterer.b).real))
    scattering = float(np.sum(weights * (np.abs(scatterer.a) ** 2 + np.abs(scatterer.b) ** 2)))
    return 0.0 if extinction == 0.0 else 1.0 - scattering / extinction


def epstein_damping(radius, density, pressure, gas_temperature, molecular_mass, accommodation='diffuse') -> float:
    """Epstein gas damping rate Gamma_gas [rad/s] (momentum = energy damping; module header "Gas") of a sphere of
    radius [m] and mean density [kg/m^3] at pressure [Pa], gas temperature [K], molecular mass [kg]; accommodation
    'diffuse' (delta = 1 + pi / 8) or 'specular' (1)."""
    if accommodation not in ACCOMMODATIONS:
        raise ValueError(f'accommodation must be one of {tuple(ACCOMMODATIONS)}, got {accommodation!r}')
    for name, value, allow_zero in (('radius', radius, False), ('density', density, False),
                                    ('pressure', pressure, True), ('gas temperature', gas_temperature, False),
                                    ('molecular mass', molecular_mass, False)):
        value = float(value)
        if not (math.isfinite(value) and (value >= 0.0 if allow_zero else value > 0.0)):
            raise ValueError(f'Epstein damping: {name} must be finite and {">= 0" if allow_zero else "> 0"}, got '
                             f'{value!r}')
    return (ACCOMMODATIONS[accommodation] * float(pressure)
            * math.sqrt(8.0 * float(molecular_mass) / (math.pi * K_B * float(gas_temperature)))
            / (float(density) * float(radius)))


@dataclass(frozen=True, eq=False)
class LevitatedRecord:
    """Classical numbers of a levitated bead in its trap (levitated_bead): vacuum wavelength, focus depth and stable
    height [m], bead radius [m], mass [kg]; per axis (x along the polarisation, y, z along the beam) float64 (3,):
    stiffness [N/m], omega [rad/s], zero_point_motion [m], recoil_heating [quanta/s], information_total [1 / (s m^2)],
    information_forward / information_backward (phase-sensitive efficiencies of the detection cone on each side),
    forward_interference (forward intensity detection), collected (of the chosen direction and scheme); scattered_rate
    [photons/s], scattered_power [W], gas_damping [rad/s], absorbed_fraction (plane-wave C_abs / C_ext)."""
    wavelength: float
    focus_depth: float
    height: float
    bead_radius: float
    mass: float
    stiffness: np.ndarray
    omega: np.ndarray
    zero_point_motion: np.ndarray
    recoil_heating: np.ndarray
    information_total: np.ndarray
    information_forward: np.ndarray
    information_backward: np.ndarray
    forward_interference: np.ndarray
    collected: np.ndarray
    scattered_rate: float
    scattered_power: float
    gas_damping: float
    absorbed_fraction: float


def levitated_bead(optics, scatterer, trap_record, density, detection_direction, detection_na, detection_scheme,
                   gas_pressure, gas_temperature, gas_molecular_mass, accommodation) -> LevitatedRecord:
    """LevitatedRecord of the bead (scatterer, mean density [kg/m^3]) at the stable height of trap_record (a TrapRecord
    of optics), detected 'forward' / 'backward' / 'both' within detection_na by detection_scheme ('phase_sensitive' or
    'forward_interference', forward only), in gas at gas_pressure [Pa], gas_temperature [K], gas_molecular_mass [kg]
    with Epstein accommodation 'diffuse' / 'specular'. ValueError without a stable trap, outside vacuum (medium index 1
    within VACUUM_INDEX_TOLERANCE, no interface)."""
    if detection_direction not in DETECTION_DIRECTIONS or detection_scheme not in DETECTION_SCHEMES:
        raise ValueError(f'levitated bead: detection direction {detection_direction!r} (one of '
                         f'{DETECTION_DIRECTIONS}), scheme {detection_scheme!r} (one of {DETECTION_SCHEMES})')
    if detection_scheme == 'forward_interference' and detection_direction != 'forward':
        raise ValueError("levitated bead: detection scheme 'forward_interference' detects the forward light only "
                         f"(detection direction 'forward'), got {detection_direction!r}")
    index = scatterer.medium_index
    if abs(index - 1.0) > VACUUM_INDEX_TOLERANCE or abs(optics.immersion_index - optics.medium_index) > 1e-12 * index:
        raise ValueError(f'levitated bead: the bead must be levitated in vacuum: the medium index {index:.6g} (the '
                         f'last radial cell) must be 1 within {VACUUM_INDEX_TOLERANCE:g} and the optical trap\'s '
                         f'immersion index {optics.immersion_index:.6g} must equal it (no interface is modelled around '
                         'a levitated bead; the optical_trap validation asks immersion_index 1, so give the last '
                         'radial cell eps_r = mu_r = 1)')
    height = float(trap_record.height)
    if not math.isfinite(height):
        raise ValueError(f'levitated bead: no stable trap at focus depth {trap_record.focus_depth:.6g} m (the axial '
                         'force never turns from up to down): raise the power or the numerical aperture of the trap')
    stiffness = np.asarray(trap_record.stiffness, dtype=np.float64)
    if not (np.all(np.isfinite(stiffness)) and np.all(stiffness > 0.0)):
        raise ValueError(f'levitated bead: the trap at height {height:.6g} m has stiffness {stiffness.tolist()} N/m; '
                         'every axis must be finite and > 0 (a stable harmonic trap)')
    density = float(density)
    if not (math.isfinite(density) and density > 0.0):
        raise ValueError(f'levitated bead: density must be finite and > 0 [kg/m^3], got {density!r}')
    radius = float(scatterer.bead_radius)
    mass = density * 4.0 * math.pi * radius ** 3 / 3.0
    omega = np.sqrt(stiffness / mass)
    zero_point = np.sqrt(HBAR / (2.0 * mass * omega))
    pattern = trap_information(optics, scatterer, trap_record.focus_depth, height)
    forward = pattern.fractions('forward', detection_na)
    backward = pattern.fractions('backward', detection_na)
    interference = pattern.interference_fractions(detection_na)
    if detection_scheme == 'forward_interference':
        collected = interference
    else:
        collected = {'forward': forward, 'backward': backward, 'both': forward + backward}[detection_direction]
    photon_energy = HBAR * 2.0 * math.pi * C0 / optics.wavelength
    return LevitatedRecord(
        wavelength=float(optics.wavelength), focus_depth=float(trap_record.focus_depth), height=height,
        bead_radius=radius, mass=mass, stiffness=stiffness, omega=omega, zero_point_motion=zero_point,
        recoil_heating=zero_point ** 2 * pattern.total, information_total=pattern.total, information_forward=forward,
        information_backward=backward, forward_interference=interference, collected=collected,
        scattered_rate=pattern.scattered_rate, scattered_power=pattern.scattered_rate * photon_energy,
        gas_damping=epstein_damping(radius, density, gas_pressure, gas_temperature, gas_molecular_mass, accommodation),
        absorbed_fraction=absorbed_fraction(scatterer))


def information_evaluation_flops(n_theta, n_phi, max_order) -> float:
    """Real flops of one levitated_bead record (trap_information and its integrals; time estimate) on a beam
    quadrature of n_theta x n_phi waves: the Legendre tables, four sets of waves (phases, FFTs, projections), and the
    far fields of four coefficient sets on the whole sphere, both detection cones and the forward-interference grids."""
    order = int(max_order)
    terms = (2 * order + 1) * (order + 1)
    waves = float(n_theta) * float(n_phi)
    fft = 2.0 * 5.0 * waves * math.log2(max(int(n_phi), 2))
    total = (40.0 * waves + 4.0 * (8.0 * waves + fft + 4.0 * 8.0 * terms * float(n_theta))
             + 20.0 * (order + 1) ** 2 * float(n_theta))
    (theta_a, theta_b), (phi_a, phi_b) = INTERFERENCE_NODES
    grids = (3 * [(order + INFORMATION_THETA_EXTRA, 2 * order + INFORMATION_PHI_EXTRA)]
             + 2 * [(theta_a * order + theta_b, phi_a * order + phi_b)])
    for nodes, points in grids:
        total += (4.0 * (4.0 * 8.0 * terms * nodes + 2.0 * 8.0 * (2 * order + 1) * nodes * points)
                  + 80.0 * nodes * points + 20.0 * (order + 1) ** 2 * nodes)
    return total


def information_memory_items(n_theta, n_phi, max_order) -> tuple:
    """Host (label, bytes) of one levitated_bead record: the four sets of complex128 beam waves with their FFTs and
    the Legendre tables at the beam angles; the far-field tables per m and the amplitudes of the largest direction grid
    (the forward-interference one)."""
    order = int(max_order)
    waves = int(n_theta) * int(n_phi)
    tables = 3 * 8 * (order + 1) ** 2
    (theta_a, theta_b), (phi_a, phi_b) = INTERFERENCE_NODES
    nodes = theta_a * order + theta_b
    points = nodes * (phi_a * order + phi_b)
    return (('levitated bead beam gradient (four sets of complex128 quadrature waves and FFTs, Legendre tables)',
             4 * 4 * 16 * waves + tables * int(n_theta)),
            ('levitated bead far fields (Legendre tables per m, complex128 amplitudes and derivatives per direction)',
             tables * nodes + 2 * 8 * (2 * order + 1) * (order + 1) * nodes + 8 * 4 * 16 * (2 * order + 1) * nodes
             + 16 * 16 * points))
