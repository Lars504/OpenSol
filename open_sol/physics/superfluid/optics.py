"""Optical side of a superfluid film (host numpy): the surface samples of one optical resonance on the film-bearing
faces, the frequency pull of a film displacement, the coupling of counter-propagating resonances through a film wave,
the optical chemical potential (exact dual of the pull) and the error of the thin-film approximation."""
# Conventions: exp(+j omega t) peak phasors (kappa = +2 Im omega); body of revolution ~ exp(-j M phi), M = the optical
# azimuthal order, e = (E_r, E_phi, E_z). n = unit normal out of the solid into the ambient. The film is no layer of
# the optical mesh: its fields are those of the bare solid just outside its surface. E_par is continuous there and D_n
# = eps E_n of the ambient element is the ambient-side value, so only that side is evaluated (the g0 tables of
# mechanics.optomechanics* take the mean of both sides: equal for the exact field).
#
# Pull. The film surface moves by eta along n: helium (eps_h) replaces the ambient (eps_a: vacuum 1, or helium gas).
# The moving-boundary integral (Johnson et al., PRE 65, 066611) with side 0 = helium, side 1 = ambient is
#   d omega = -(omega / 2) int eta eps0 B dA / U,
#   B = (eps_h - eps_a) |E_par|^2 + (1 / eps_a - 1 / eps_h) |D_n / eps0|^2,   U = int eps0 eps_r |E|^2 dV
# over the optical window (the energies of optomechanics_fem / _3d); eps_a = 1 gives (eps - 1) |E_par|^2 + (1 - 1 / eps)
# |D_n / eps0|^2. A thicker film (eta > 0) lowers omega. pull_density = -(omega / 2) eps0 B / U.
# Open or lossy resonance (optomechanics_open header): |a|^2 -> a^2, U -> eps0 x^T M x, omega complex; then d omega is
# complex and d kappa = 2 Im d omega. In a body of revolution that form pairs the orders M and -M: E_phi^2 enters with
# a minus sign.
#
# Azimuthal rule. |e exp(-j M phi)|^2 does not depend on phi, so a film wave cos(m phi) with m >= 1 pulls a travelling
# resonance by exactly 0; m = 0 takes the ring weights 2 pi r ds.
#
# Counter-propagating coupling (M > 0). phi -> -phi maps the solution e exp(-j M phi) onto e' exp(+j M phi), e' = (E_r,
# -E_phi, E_z), of the same omega (fem_bor: E_phi = j w / r, and K(-m) is K(m) with w -> -w). For the field a_+ e
# exp(-j M phi) + a_- e' exp(+j M phi) of the two degenerate, equally normalised waves
#   da_+/dt = j omega a_+ + j W a_-,   da_-/dt = j omega a_- + j conj(W) a_+,
#   W = -(omega / 2) int eta eps0 B_x exp(+2 j M phi) dA / U,
#   B_x = (eps_h - eps_a) (|E_t|^2 - |E_phi|^2) + (1 / eps_a - 1 / eps_h) |D_n / eps0|^2.
# conj(e) . e' = |E_r|^2 - |E_phi|^2 + |E_z|^2: only the E_phi part changes sign against B; E_t is the tangential part
# in the (r, z) plane. The film enters by its PEAK amplitude eta(s) along the outline, m >= 1:
#   at rest      cos(m phi):             int exp(2 j M phi) cos(m phi) dphi = pi for m = 2 M, else 0
#   travelling   cos(Omega t - m phi):   int exp(2 j M phi) cos(Omega t - m phi) dphi = pi exp(+j Omega t) alike
# (sin(m phi): j pi; a film wave towards -phi: pi exp(-j Omega t)). Either way W = G x that phase with
#   G = (1 / 2) sum over the ring weights 2 pi r ds of -(omega / 2) eps0 B_x eta(s) / U,
# half the ring integral because half of the wave has the matching phase. A frozen ripple splits the pair by 2 |G|.
# Open form: left partner of e exp(-j M phi) is e' exp(+j M phi) unconjugated, so B_x takes e' . e' = E_r^2 + E_phi^2
# + E_z^2 (E_phi^2 with a PLUS sign: without loss E_phi is imaginary for real E_r, E_z, which gives the B_x above) with
# the same open U, and conj(W) becomes G x the conjugated film phase.
#
# Quanta. A film wave's energy is 1/2 m_eff Omega^2 eta_ref^2 at peak amplitude eta_ref. Matrices with the ring weight
# 2 pi r hold the TRAVELLING wave's m_eff; the pattern at rest cos(m phi) has half of it (mean cos^2 = 1/2). With eta =
# x (b exp(-j m phi) + h.c.) the peak is 2 x |b|, x = sqrt(hbar / (2 m_eff Omega)) of the travelling m_eff, and
#   H = hbar g a_+^dagger a_- (b + b'^dagger) + h.c.,   b' = the opposite film wave,   G now per peak amplitude:
#   g = 2 G x (travelling waves);   g = G x_c, x_c = sqrt(2) x (one standing pattern cos(m phi)).
# The travelling rate is sqrt(2) larger; the patterns cos and sin together carry the same sum of g^2.
#
# Chemical potential. N photons store N hbar omega = 2 x the time-averaged electric energy = U / 2 of their field, so
# the solved squares are scaled by 2 N hbar omega / U, and
#   mu_opt = -(eps0 / (4 rho)) (2 N hbar omega / U) B = N hbar pull_density / rho   [J/kg],
# hence N hbar d omega = int rho mu_opt eta dA for every eta: the exact dual, sample by sample. The code computes that
# last expression, always in the closed (|E|^2) form: a force follows from the energy density, not from a pole shift.
# The same drive as an outward pressure on the film surface is p_opt = -rho mu_opt = (eps0 / 4) (2 N hbar omega / U) B
# (the jump of the Maxwell stress, >= 0: the film is pulled into the field). One travelling resonance drives m = 0 only.
# Mirror planes: the drawn part holds 1 / mirror_factor of the body; the pull is unchanged (film even about every
# plane) and N counts the whole body.
#
# Thin film. The film surface lies a thickness d above the solid, where the squares have fallen by exp(-2 gamma d),
# gamma = k0 sqrt(n_eff^2 - eps_a): the values at the solid overstate pull and force by 2 gamma d to first order, so 2
# gamma d << 1 is needed. The film's own change of the field is smaller by eps_h - eps_a and left out.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, HBAR
from ...fem.mesh import side_members
from ..mechanics.optomechanics_open import squared

THIN_FILM_ERROR = 0.1        # film_thickness_error above which the thin-film overlap deserves a warning
AMBIENT_TOLERANCE = 1e-2     # relative difference allowed between eps_ambient and the optical model's own ambient
FILLING_TOLERANCE = 0.2      # x (eps_h - eps_a): how far the optical model may be from either in a filled volume
PERFECT_CONDUCTOR = 1e8      # permittivity that stands for one at an edge
TYPED_LIGHT = 'typed'        # mesh_kind of samples without a light model (typed_light)
FILM_WAVES = ('travelling', 'standing')   # film normalisations of counter_propagating_vacuum_rate
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, eq=False)
class SurfaceOpticalSamples:
    """One optical resonance on the ambient side of k film-bearing facets (edges of a triangle mesh, faces of a
    tetrahedron mesh), q quadrature points each; arrays (k, q, ...) in the order the facets were given."""
    mesh: object                 # TriangleMesh / TetrahedronMesh of the optical physics (facets and elements index it)
    mesh_kind: str               # constants: TRIANGLE_MESH (em_fdfd_bor), TETRAHEDRON_MESH (em_fdfd_3d), TYPED_LIGHT
    facets: np.ndarray           # int64 (k,) mesh edges / faces
    elements: np.ndarray         # int64 (k,) the ambient element of each facet
    reference: np.ndarray        # triangles: (q,) edge parameter from the lower to the higher node (fem edge_geometry);
    #                              tetrahedra: (q, 3) barycentrics of the ascending face nodes (mesh.faces)
    points: np.ndarray           # (k, q, 2) drawing-plane (x, y = z) or (k, q, 3) [m]
    normals: np.ndarray          # unit, like points: out of the solid into the ambient
    weights: np.ndarray          # (k, q) [m^2]: 2 pi r ds of the whole ring, or dA
    tangential: np.ndarray       # complex [V/m]: (k, q, 2) = (E_t in the (r, z) plane, E_phi), or (k, q, 3) Cartesian
    normal: np.ndarray           # complex (k, q) D_n / eps0 [V/m]
    eps_helium: float
    eps_ambient: float
    omega: float                 # [rad/s] Re omega
    energy: complex              # U [V^2 F/m^2 m^3] of the drawn part, closed form (module header)
    q_factor: float              # inf: lossless
    azimuthal_order: int | None = None   # M of exp(-j M phi); None: a 3D standing field
    radius: np.ndarray | None = None     # (k, q) [m] from the axis; None in 3D
    mirror_factor: float = 1.0   # whole body / drawn part: 2 per model mirror plane (typed light: x a strip's width)
    open_omega: complex | None = None    # complex omega and open-cavity U; None: that form is not used, open_reason why
    open_energy: complex | None = None
    open_reason: str = ''

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength [m] at Re omega."""
        return _TWO_PI * C0 / self.omega

    @property
    def kappa(self) -> float:
        """Total energy decay rate omega / Q [rad/s] (0: lossless)."""
        return self.omega / self.q_factor

    @property
    def is_typed(self) -> bool:
        """No light model behind it (typed_light): the squares hold the typed pull, no field."""
        return self.mesh_kind == TYPED_LIGHT

    @property
    def is_open(self) -> bool:
        """The open-cavity form exists: rates are complex and carry d kappa = 2 Im."""
        return self.open_energy is not None

    @property
    def parallel_squared(self) -> np.ndarray:
        """(k, q) |E_par|^2 [V^2/m^2]."""
        return np.sum(np.abs(self.tangential) ** 2, axis=-1)

    @property
    def normal_squared(self) -> np.ndarray:
        """(k, q) |D_n / eps0|^2 [V^2/m^2]."""
        return np.abs(self.normal) ** 2


# ---- sampling ----
def surface_optical_samples(optical, number, film, solid_elements, eps_helium, *, eps_ambient=None, mirror_factor=1.0,
                            optical_normalisation='automatic', degree=None) -> SurfaceOpticalSamples:
    """SurfaceOpticalSamples of resonance `number` (1-based) of a solved em_fdfd_bor physics on triangles or em_fdfd_3d
    physics on tetrahedra. film: the mesh edges / faces that carry film (int indices or a bool per edge / face of the
    optical mesh); solid_elements: bool per element, the film-bearing objects (each facet has exactly one such side);
    eps_helium: relative permittivity of the film; eps_ambient: of what lies outside it (None = the optical model's own
    value there); mirror_factor: 2 per model mirror plane; optical_normalisation: one of
    optomechanics_open.OPTICAL_NORMALISATIONS; degree: facet quadrature degree (None: 6, enough for a P2 displacement
    times the squares of quadratic fields)."""
    label = getattr(optical, 'type_label', type(optical).__name__)
    name = getattr(optical, 'name', '')
    if label == 'em_fdfd_bor':
        from .optics_bor import bor_surface_samples as sampler
    elif label == 'em_fdfd_3d':
        if getattr(optical, 'fem', None) is None:
            raise ValueError(f"optical physics '{name}' (em_fdfd_3d) runs on rectangular cells: a superfluid film "
                             'needs it on a tetrahedra mesh, whose faces follow the coated surface')
        from .optics_3d import tetrahedra_surface_samples as sampler
    else:
        raise ValueError(f"optical physics '{name}' ({label}) does not pair with a superfluid film: use em_fdfd_bor "
                         'on a triangles mesh or em_fdfd_3d on a tetrahedra mesh (eigenfrequency resonances)')
    if not (math.isfinite(mirror_factor) and mirror_factor >= 1.0):
        raise ValueError(f'mirror_factor must be >= 1 (2 per mirror plane), got {mirror_factor!r}')
    return sampler(optical, int(number), film, solid_elements, _real_permittivity(eps_helium, 'eps_helium'),
                   eps_ambient, float(mirror_factor), optical_normalisation, degree)


def filling_shift(samples, optical, number, elements) -> tuple:
    """(d omega [rad/s], eps) by helium in place of the ambient in mesh elements (int indices) of the volume, to first order,
        d omega = -(omega / 2) (eps_h - eps_a) int eps0 |E|^2 dV / U,
    with the solved field (relative error about eps_h - eps_a, whether it was solved with or without that helium); eps: the
    permittivity of the optical model there. samples: of the same resonance `number`. ValueError when the elements hold neither
    the ambient nor helium in the optical model."""
    if samples.azimuthal_order is None:
        from .optics_3d import tetrahedra_field_squares as squares
    else:
        from .optics_bor import bor_field_squares as squares
    elements = np.asarray(elements, dtype=np.int64)
    weighted, eps = squares(optical, int(number), elements)
    step = samples.eps_helium - samples.eps_ambient
    found = float(np.median(eps.real))
    closest = min((samples.eps_ambient, samples.eps_helium), key=lambda value: abs(value - found))
    if np.abs(eps - closest).max() > FILLING_TOLERANCE * abs(step):
        raise ValueError('superfluid film: the filled volumes hold neither helium (permittivity '
                         f'{samples.eps_helium:.6g}) nor empty space ({samples.eps_ambient:.6g}) in the optical model, but '
                         f'{eps.flat[int(np.argmax(np.abs(eps - closest)))]:.6g}: give their objects the material helium_4')
    share = EPS0 * float(weighted.sum()) * (1.0 / complex(samples.energy)).real
    return -0.5 * samples.omega * step * share, closest


def fields_at(samples, optical, number, points) -> tuple:
    """(E (p, 3) [V/m], (E_r, E_phi, E_z) or Cartesian, seen (p,) bool) at points (p, d) [m] of the drawing in the
    solved field of the resonance `number` the samples belong to; not seen, E = 0: outside the window or in a material
    other than the ambient of the samples."""
    if samples.azimuthal_order is None:
        from .optics_3d import tetrahedra_point_fields as evaluate
    else:
        from .optics_bor import bor_point_fields as evaluate
    return evaluate(optical, int(number), points, samples.eps_ambient)


def element_permittivity(samples, optical) -> np.ndarray:
    """(n_elements,) real relative permittivity of the optical model the samples belong to, the mean of its components
    across the axis (3D: of all); PERFECT_CONDUCTOR in one."""
    if samples.azimuthal_order is None:
        eps, _, pec = optical.fem.element_materials(optical.fem.omega)
    else:
        materials = optical.assembly.materials
        eps, pec = np.stack([materials.component(name) for name in ('r', 'z')], axis=-1), materials.pec
    return np.where(np.asarray(pec, dtype=bool), PERFECT_CONDUCTOR, np.asarray(eps).real.mean(axis=-1))


def is_ambient(element_eps, eps_ambient) -> np.ndarray:
    """(k,) bool: diagonal permittivities (k, 3) that agree with the ambient one."""
    return (np.abs(np.asarray(element_eps) - eps_ambient) <= AMBIENT_TOLERANCE * abs(eps_ambient)).all(axis=1)


def _real_permittivity(value, name) -> float:
    value = complex(value)
    if value.imag != 0.0 or not (math.isfinite(value.real) and value.real >= 1.0):
        raise ValueError(f'{name} must be a real relative permittivity >= 1, got {value!r}')
    return value.real


def film_facets(pairs, film, solid_elements, usable, noun) -> tuple:
    """(facets (k,), ambient elements (k,)) int64 of the film-bearing facets: pairs = mesh edge_ / face_elements,
    film = indices or a bool per facet, usable = bool per element (optical window, no perfect conductor); ValueError for
    a facet without exactly one solid side or with an unusable ambient side."""
    film, solid = np.asarray(film), np.asarray(solid_elements)
    if solid.dtype != bool or solid.shape != usable.shape:
        raise ValueError(f'superfluid film: solid_elements must hold one bool per element ({usable.shape}), got '
                         f'{solid.dtype} {solid.shape}')
    if film.dtype == bool:
        if film.shape != (len(pairs),):
            raise ValueError(f'superfluid film: the {noun} mask {film.shape} does not match the {len(pairs)} {noun}s '
                             'of the optical mesh')
        facets = np.flatnonzero(film).astype(np.int64)
    else:
        facets = film.astype(np.int64).reshape(-1)
        if not np.array_equal(facets, film.reshape(-1)) or (facets < 0).any() or (facets >= len(pairs)).any():
            raise ValueError(f'superfluid film: the {noun} indices must be integers below {len(pairs)}')
        if len(np.unique(facets)) != len(facets):
            raise ValueError(f'superfluid film: a mesh {noun} is listed twice')
    if not facets.size:
        raise ValueError(f'superfluid film: no mesh {noun} carries film (choose objects with a free surface)')
    sides = np.asarray(pairs)[facets].astype(np.int64)
    first, second = side_members(sides, solid)
    if (first == second).any():
        raise ValueError(f'superfluid film: {int((first == second).sum())} of {len(facets)} film {noun}s do not '
                         'separate the coated objects from their surroundings')
    ambient = np.where(first, sides[:, 1], sides[:, 0])
    blocked = (ambient < 0) | ~usable[np.maximum(ambient, 0)]
    if blocked.any():
        raise ValueError(f'superfluid film: {int(blocked.sum())} of {len(facets)} film {noun}s have no free space '
                         'outside the solid in the optical window (outer wall, absorbing layer or perfect conductor): '
                         'end the film inside the window')
    return facets, ambient


def ambient_permittivity(element_eps, eps_ambient) -> float:
    """eps_a of the film surface from the ambient elements' diagonal eps (k, 3): their median when eps_ambient is None;
    ValueError when they differ from it by more than AMBIENT_TOLERANCE (another solid on the film) or are lossy."""
    element_eps = np.asarray(element_eps, dtype=np.complex128)
    value = (float(np.median(element_eps.real)) if eps_ambient is None
             else _real_permittivity(eps_ambient, 'eps_ambient'))
    off = ~is_ambient(element_eps, value)
    if off.any():
        raise ValueError(f'superfluid film: the optical model has another permittivity than the ambient {value:.6g} '
                         f'outside {int(off.sum())} of {len(off)} film facets (up to {np.abs(element_eps).max():.6g}): '
                         'the film must face vacuum or helium gas, not another material')
    return _real_permittivity(value, 'the ambient permittivity')


# ---- pull and coupling ----
def film_bracket(samples, *, counter_propagating=False, conjugate=True) -> np.ndarray:
    """(k, q) B (or B_x) [V^2/m^2] of the module header; conjugate False: the complex open-cavity products."""
    squares = squared(samples.tangential, conjugate)
    if samples.azimuthal_order is None:
        if counter_propagating:
            raise ValueError('the counter-propagating coupling needs em_fdfd_bor optics (travelling resonances of an '
                             'azimuthal order); em_fdfd_3d resonances are standing waves')
        parallel = np.sum(squares, axis=-1)
    else:   # E_phi: +|.|^2 forward, -|.|^2 to the partner; the unconjugated products have both signs reversed
        azimuthal_sign = 1.0 if counter_propagating != bool(conjugate) else -1.0
        parallel = squares[..., 0] + azimuthal_sign * squares[..., 1]
    return ((samples.eps_helium - samples.eps_ambient) * parallel
            + (1.0 / samples.eps_ambient - 1.0 / samples.eps_helium) * squared(samples.normal, conjugate))


def pull_density(samples, *, counter_propagating=False, closed=False) -> np.ndarray:
    """(k, q) -(omega / 2) eps0 B / U [rad/s/m^3]: d omega = sum weights x density x eta. Complex in the open form
    (samples.is_open), else, or with closed True, real."""
    if samples.is_open and not closed:
        bracket = film_bracket(samples, counter_propagating=counter_propagating, conjugate=False)
        return -0.5 * samples.open_omega * EPS0 * bracket / samples.open_energy
    bracket = film_bracket(samples, counter_propagating=counter_propagating)
    return -0.5 * samples.omega * EPS0 * bracket * (1.0 / complex(samples.energy)).real


def _surface_sum(samples, density, eta):
    """sum over facets and points of weights x density x eta for eta (..., k, q): shape (...)."""
    eta = np.asarray(eta)
    if eta.shape[-2:] != samples.weights.shape:
        raise ValueError(f'superfluid film: displacement values {eta.shape} do not end in the sample shape '
                         f'{samples.weights.shape} (facets, points)')
    return np.tensordot(eta, samples.weights * density, axes=2)[()]


def _film_order(order) -> int:
    if int(order) != order or order < 0:
        raise ValueError(f'the azimuthal order of a film wave must be an integer >= 0, got {order!r}')
    return int(order)


def forward_pull(samples, eta, film_order=0, *, closed=False):
    """d omega [rad/s] of film displacements eta [m] (..., k, q) at the samples (shape (...); rad/s/m for the shape of
    a unit amplitude). film_order m of a ring film eta(s) cos(m phi): exactly 0 for m >= 1 (module header); em_fdfd_3d
    samples take the full displacement on the surface and film_order 0. Complex in the open-cavity form: Re = the pull,
    2 Im = d kappa; real without one or with closed True (d kappa then unknown unless Q is infinite)."""
    order = _film_order(film_order)
    if order and samples.azimuthal_order is None:
        raise ValueError('em_fdfd_3d optics take the film displacement on the surface itself, not an azimuthal order')
    density = pull_density(samples, closed=closed)
    pull = _surface_sum(samples, density, eta)
    return pull if order == 0 else np.zeros_like(pull)[()]


def counter_propagating_coupling(samples, eta, film_order, *, closed=False):
    """G [rad/s] (rad/s/m for a unit peak amplitude) of the film wave eta(s) cos(m phi) or eta(s) cos(Omega t - m phi),
    eta (..., k, q) [m] its PEAK amplitude at the samples, between the resonance exp(-j M phi) and its partner
    exp(+j M phi): da_+/dt = j omega a_+ + j G a_- (travelling film: G exp(+j Omega t)), module header. Exactly 0 unless
    m = 2 |M|; complex in the open-cavity form."""
    order = _film_order(film_order)
    density = 0.5 * pull_density(samples, counter_propagating=True, closed=closed)
    if samples.azimuthal_order == 0:
        raise ValueError('an optical resonance of azimuthal order 0 has no counter-propagating partner')
    coupling = _surface_sum(samples, density, eta)
    return coupling if order == 2 * abs(samples.azimuthal_order) else np.zeros_like(coupling)[()]


def counter_propagating_vacuum_rate(coupling, effective_mass, film_omega, film_wave='travelling'):
    """g [rad/s] of H = hbar g a_+^dagger a_- (b + b'^dagger) + h.c. from counter_propagating_coupling per peak
    amplitude [rad/s/m], the film wave's effective mass [kg] (energy 1/2 m_eff Omega^2 eta_ref^2 at
    the same peak amplitude) and Omega [rad/s]. film_wave 'travelling': m_eff of the 2 pi r ring matrices, g = 2 G
    x_zpf; 'standing': one pattern cos(m phi) with its own m_eff (half of that), g = G x_zpf (module header)."""
    if film_wave not in FILM_WAVES:
        raise ValueError(f"film_wave must be one of {', '.join(FILM_WAVES)}, got {film_wave!r}")
    mass, omega = np.asarray(effective_mass, dtype=np.float64), np.asarray(film_omega, dtype=np.float64)
    if not ((mass > 0.0).all() and (omega > 0.0).all()):
        raise ValueError('the vacuum coupling rate needs a positive effective mass and film frequency')
    zero_point = np.sqrt(HBAR / (2.0 * mass * omega))
    return (2.0 if film_wave == 'travelling' else 1.0) * np.asarray(coupling) * zero_point


# ---- drive ----
def stored_photon_energy(samples, *, photon_number=None, stored_energy=None, circulating_power=None,
                         free_spectral_range=None) -> float:
    """Energy [J] in the resonance of the whole body from exactly one of: photon_number; stored_energy [J];
    circulating_power [W] with the free_spectral_range [Hz] (power x round-trip time)."""
    given = [value for value in (photon_number, stored_energy, circulating_power) if value is not None]
    if len(given) != 1:
        raise ValueError('the optical drive needs exactly one of photon_number, stored_energy, circulating_power')
    if (circulating_power is None) != (free_spectral_range is None):
        raise ValueError('circulating_power and free_spectral_range go together (stored energy = power / free '
                         'spectral range)')
    if photon_number is not None:
        energy = float(photon_number) * HBAR * samples.omega
    elif stored_energy is not None:
        energy = float(stored_energy)
    else:
        if not free_spectral_range > 0.0:
            raise ValueError(f'the free spectral range must be positive, got {free_spectral_range!r} Hz')
        energy = float(circulating_power) / float(free_spectral_range)
    if not (math.isfinite(energy) and energy >= 0.0):
        raise ValueError(f'the stored optical energy must be finite and >= 0, got {energy!r} J')
    return energy


def optical_chemical_potential(samples, density, **drive) -> np.ndarray:
    """mu_opt (k, q) [J/kg] (<= 0) at the samples of helium of mass density [kg/m^3] for the photons of `drive`
    (stored_photon_energy keywords: photon_number, stored_energy, or circulating_power with free_spectral_range). Exact
    dual of the closed pull: mirror_factor x sum weights density mu_opt eta = N hbar forward_pull(eta, closed=True).
    A nodal load is sum weights density mu_opt N_i. In a ring it is uniform in phi (drives m = 0 only)."""
    if not density > 0.0:
        raise ValueError(f'the helium mass density must be positive, got {density!r} kg/m^3')
    return -optical_pressure(samples, **drive) / float(density)


def optical_pressure(samples, **drive) -> np.ndarray:
    """p_opt = -density x mu_opt (k, q) [Pa], the outward pressure on the film surface that acts like mu_opt; drive as
    in optical_chemical_potential."""
    action = stored_photon_energy(samples, **drive) / samples.omega   # N hbar
    return -action * pull_density(samples, closed=True) / samples.mirror_factor


def light_near_film(samples) -> float:
    """Share of the energy of the resonance in a layer of wavelength / (2 pi) in front of the film, with the field at
    the solid in all of it: 0.05 to 0.3 for light in the coated body, near 0 for light elsewhere."""
    squares = samples.eps_ambient * samples.parallel_squared + samples.normal_squared / samples.eps_ambient
    return float(EPS0 * (samples.weights * squares).sum() * samples.wavelength / _TWO_PI / abs(samples.energy))


# ---- validity of the thin-film overlap ----
def film_thickness_error(thickness, wavelength, effective_index, eps_ambient=1.0):
    """Relative overestimate 1 - exp(-2 gamma d) (-> 2 gamma d) of pull and force because the film surface lies d =
    thickness [m] above the solid (module header), gamma = 2 pi / wavelength x sqrt(|n_eff^2 - eps_ambient|); the
    solid's refractive index as effective_index bounds it before a solve. Valid film: << 1 (THIN_FILM_ERROR). Holds
    for a smooth surface: fields at sharp corners and in narrow gaps vary faster."""
    thickness = np.asarray(thickness, dtype=np.float64)
    if (thickness < 0.0).any() or not np.all(np.asarray(wavelength) > 0.0):
        raise ValueError('film_thickness_error needs a thickness >= 0 and a wavelength > 0')
    decay = _TWO_PI / np.asarray(wavelength) * np.sqrt(np.abs(np.asarray(effective_index) ** 2 - eps_ambient))
    return -np.expm1(-2.0 * decay * thickness)[()]


def sampled_thickness_error(samples, thickness, effective_index=None) -> float:
    """film_thickness_error averaged over the film with the overlap B as weight; thickness [m] a number or (k, q) at the
    samples. effective_index None (ring optics only): the local azimuthal index |M| / (k0 r), a lower bound of the
    decay; em_fdfd_3d samples need a number (at most the solid's refractive index)."""
    if effective_index is None:
        if samples.azimuthal_order is None:
            raise ValueError('sampled_thickness_error of em_fdfd_3d samples needs an effective_index (at most the '
                             "solid's refractive index)")
        effective_index = abs(samples.azimuthal_order) * samples.wavelength / (_TWO_PI * samples.radius)
    error = film_thickness_error(thickness, samples.wavelength, effective_index, samples.eps_ambient)
    share = samples.weights * np.abs(film_bracket(samples))
    total = float(np.sum(share))
    if not total > 0.0:
        raise ValueError('the optical field vanishes on the film: no overlap to correct')
    return float(np.sum(share * error) / total)
