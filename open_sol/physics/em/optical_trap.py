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
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import EPS0, ETA0, MU0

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
