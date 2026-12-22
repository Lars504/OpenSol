"""Frequency-domain homogenization of fine conductor structures for the magnetic solvers (host numpy, scipy.special
inside functions; phasors exp(+j omega t), mu = mu' - j mu''): litz / stranded bundles of round strands (proximity
permeability of the bundle, skin impedance per strand) and laminated cores (complex in-plane permeability of a sheet
stack, series normal permeability), plus their application to the complex reluctivities of magnetic_fields_ac
(homogenized_reluctivities: tensor window arrays and per-element triangle arrays alike)."""
# Formulas (module header = the one reference; help texts and the sub file point here):
# - Strand in a uniform transverse field H0 (radius a, conductivity sigma, mu0; k = (1 - j) / delta, k^2 = -j omega mu0
#   sigma): outside A = mu0 H0 (r + beta a^2 / r) sin(phi), beta = J2(k a) / J0(k a) (low frequency (k a)^2 / 8, high
#   frequency -> -1: flux excluded).
# - Proximity permeability of a bundle of fill factor phi (conductor area / bundle area): 2D Maxwell Garnett (Clausius
#   - Mossotti) mixing of those cylinders in vacuum, mu_r = (1 + phi beta) / (1 - phi beta). Low frequency mu'' = phi
#   (a / delta)^2 / 2, i.e. the classical loss phi a^2 sigma omega^2 B^2 / 8 per volume. Accurate to O(phi^4)
#   corrections of regular arrays (Rayleigh); close packing (phi -> 0.9) is outside it.
# - Field along straight strands (3D litz, litz_axial_permeability): the exact parallel mix 1 - phi + phi 2 J1(k a) /
#   (k a J0(k a)) = 1 + phi beta (J2 = 2 J1 / x - J0); low frequency mu'' = phi (a / delta)^2 / 4, half the transverse
#   loss (the azimuthal eddy current of each strand).
# - Skin impedance per strand per unit length: the round-wire internal impedance Z_int = k J0(k a) / (2 pi a sigma J1(k
#   a)) (R / R_dc = 1 + (a / delta)^4 / 48 at low frequency, -> a / (2 delta) at high frequency) plus the local field of
#   the strand's own current that a homogenized (uniform J) bundle does not hold: circular cell R = a / sqrt(phi),
#   j omega mu0 ln(1 / phi) / (4 pi) for the annulus a < r < R minus j omega mu0 / (8 pi), the uniform-disk self
#   energy the homogenized region already counts. Equal current share between the strands of one turn (ideal litz
#   transposition).
# - Lamination stack (sheet thickness d, sheet mu_s (complex) and sigma, stacking factor F): in-plane mu_in = F mu_s
#   tanh(g d / 2) / (g d / 2) + (1 - F), g^2 = j omega mu0 mu_s sigma (the 1D sheet in a tangential field: zero net
#   current per sheet; low frequency the classical sigma omega^2 B^2 d^2 / 24 per sheet volume); normal mu_n = 1 / (F /
#   mu_s + (1 - F)) (sheets and gaps in series, no eddy current of the normal flux). Exact for a stack in a uniform
#   tangential field (the 1D problem), a long-wavelength approximation elsewhere.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0
from ...core.model_check import STRICT
from .materials import check_vacuum_winding

HEXAGONAL_PACKING_FILL = math.pi / (2.0 * math.sqrt(3.0))   # densest packing of equal round strands (0.9069)
WINDINGS = ('uniform', 'litz')                              # magnetic_fields_ac stranded coil models
LAMINATION_NORMALS_2D = ('x', 'y', 'out_of_plane')          # axisymmetric: x = r, y = z, out of plane = phi
LAMINATION_NORMALS_3D = ('x', 'y', 'z')
_SMALL_ARGUMENT = 1e-3     # |argument| below it: the Bessel / tanh ratios by their series (cancellation)
_LARGE_ARGUMENT = 20.0     # Re(z) above it: tanh(z) = 1 to double precision
_UNIFORM_RTOL = 1e-6       # relative spread of the permeability / conductivity taken as uniform in a homogenized region


def skin_depth(omega, sigma, mu_r=1.0) -> float:
    """delta = sqrt(2 / (omega mu0 mu_r sigma)) [m]."""
    return math.sqrt(2.0 / (omega * MU0 * mu_r * sigma))


def _strand_argument(omega, sigma, radius) -> complex:
    """k a with k = (1 - j) / delta (exp(+j omega t))."""
    return (1.0 - 1.0j) * radius / skin_depth(omega, sigma)


def strand_polarizability(omega, sigma, radius) -> complex:
    """beta = J2(k a) / J0(k a) of a round strand in a uniform transverse field (module header); exponentially scaled
    Bessel functions (no overflow at a >> delta), the series x^2 / 8 + x^4 / 48 at |k a| < _SMALL_ARGUMENT."""
    x = _strand_argument(omega, sigma, radius)
    if abs(x) < _SMALL_ARGUMENT:
        return x ** 2 / 8.0 + x ** 4 / 48.0
    from scipy.special import jve   # jv(v, z) exp(-|Im z|): the scale cancels in the ratio
    return complex(jve(2, x) / jve(0, x))


def litz_proximity_permeability(omega, sigma, radius, fill) -> complex:
    """Relative complex permeability mu' - j mu'' of a bundle of round strands (radius [m], conductivity [S/m], fill
    factor = conductor share of the bundle area) at omega [rad/s]: Maxwell Garnett (module header)."""
    check_litz_fill(fill)
    beta = strand_polarizability(omega, sigma, radius)
    return complex((1.0 + fill * beta) / (1.0 - fill * beta))


def litz_axial_permeability(omega, sigma, radius, fill) -> complex:
    """Relative complex permeability along the strands of a bundle of straight round strands (module header): 1 + fill
    beta, the field parallel to every strand (H continuous, B averaged)."""
    check_litz_fill(fill)
    return complex(1.0 + fill * strand_polarizability(omega, sigma, radius))


def strand_internal_impedance(omega, sigma, radius) -> complex:
    """Internal impedance per unit length [Ohm/m] of a round strand carrying its own current: k J0(k a) / (2 pi a sigma
    J1(k a)) (R_dc = 1 / (pi a^2 sigma) at omega -> 0); series 1 + j X^2 / 4 + X^4 / 48 (X = a / delta) at small k a."""
    x = _strand_argument(omega, sigma, radius)
    resistance_dc = 1.0 / (math.pi * radius ** 2 * sigma)
    if abs(x) < _SMALL_ARGUMENT:
        return complex(resistance_dc * (1.0 - x ** 2 / 8.0 - x ** 4 / 192.0))
    from scipy.special import jve
    k = x / radius
    return complex(k * jve(0, x) / (2.0 * math.pi * radius * sigma * jve(1, x)))


def litz_strand_resistivity(omega, sigma, radius, fill) -> complex:
    """Complex resistivity [Ohm m] of a litz winding's conductor (1 / sigma at omega -> 0): pi a^2 times the strand skin
    impedance per unit length with the local-field correction j omega mu0 (ln(1 / fill) / (4 pi) - 1 / (8 pi))
    (module header). The winding impedance is the stranded formula with it in place of 1 / sigma."""
    check_litz_fill(fill)
    local = 1.0j * omega * MU0 * (math.log(1.0 / fill) / (4.0 * math.pi) - 1.0 / (8.0 * math.pi))
    return complex(math.pi * radius ** 2 * (strand_internal_impedance(omega, sigma, radius) + local))


def litz_fill(turns, strands, strand_diameter, area) -> float:
    """Conductor fill factor turns x strands x pi (d / 2)^2 / area of a litz winding cross-section [m^2]."""
    return turns * strands * math.pi * (0.5 * strand_diameter) ** 2 / area


def check_litz_fill(fill):
    """ValueError outside (0, 1], where the formulas have no meaning (the packing limit: litz_winding)."""
    if not 0.0 < fill <= 1.0:
        raise ValueError(f'litz winding: the strands fill {fill:.4g} of the winding cross-section, outside (0, 1]: '
                         'check turns, strands, strand diameter and the drawn winding area')


def litz_winding(name, conductor, winding, turns, strands, strand_diameter, fill_factor, area,
                 check=STRICT) -> tuple:
    """(fill factor, strand radius [m]) of an AC coil's winding model: 'uniform' keeps fill_factor (radius 0); 'litz'
    (stranded coils only, fill_factor left at 1) computes the fill from turns x strands round strands of
    strand_diameter [m] in the cross-section area [m^2] (ValueError on any inconsistency; denser than round strands
    pack, up to 1: refused through the ModelCheck `check`)."""
    if winding not in WINDINGS:
        raise ValueError(f"coil '{name}': winding must be one of {WINDINGS}, got {winding!r}")
    if winding == 'uniform':
        return float(fill_factor), 0.0
    if conductor != 'stranded':
        raise ValueError(f"coil '{name}': winding 'litz' needs conductor 'stranded' (a solid conductor resolves its "
                         'own skin and proximity effects)')
    if float(fill_factor) != 1.0:
        raise ValueError(f"coil '{name}': a litz winding computes its fill factor from turns, strands and the strand "
                         f'diameter: leave fill_factor at 1 (got {fill_factor})')
    if int(strands) < 1 or not float(strand_diameter) > 0.0:
        raise ValueError(f"coil '{name}': a litz winding needs strands >= 1 and a strand_diameter > 0, got {strands}, "
                         f'{strand_diameter}')
    fill = litz_fill(int(turns), int(strands), float(strand_diameter), area)
    try:
        check_litz_fill(fill)
    except ValueError as error:
        raise ValueError(f"coil '{name}': {error}") from None
    if fill > HEXAGONAL_PACKING_FILL:
        check.refuse(f"coil '{name}': the strands fill {fill:.4g} of the winding cross-section, more than round "
                     f'strands can ({HEXAGONAL_PACKING_FILL:.4f}, hexagonal close packing): check turns, strands, '
                     'strand diameter and the drawn winding area',
                     'the formulas run at this fill with strands that would overlap: resistance, inductance and '
                     'proximity loss are extrapolated (the proximity permeability is rough near close packing)',
                     key=f"coil '{name}': litz fill")
    return fill, 0.5 * float(strand_diameter)


def litz_resistance_factor(omega, sigma_cells, radius, fill, label, check=STRICT) -> complex:
    """sigma x litz_strand_resistivity: the complex factor on a litz winding's DC stranded resistance (its skin effect
    and the strands' local self field; the proximity loss is in the permeability)."""
    sigma = litz_conductivity(sigma_cells, label, check)
    return sigma * litz_strand_resistivity(omega, sigma, radius, fill)


def lamination_ratio(z):
    """tanh(z) / z elementwise (complex array), its series 1 - z^2 / 3 + 2 z^4 / 15 at |z| < _SMALL_ARGUMENT, 1 / z
    beyond Re(z) > _LARGE_ARGUMENT."""
    z = np.asarray(z, dtype=np.complex128)
    small = np.abs(z) < _SMALL_ARGUMENT
    large = z.real > _LARGE_ARGUMENT
    safe = np.where(small | large, 1.0, z)
    ratio = np.tanh(np.where(large, 0.0, safe)) / safe
    ratio = np.where(large, 1.0 / np.where(large, z, 1.0), ratio)
    return np.where(small, 1.0 - z ** 2 / 3.0 + 2.0 * z ** 4 / 15.0, ratio)


def lamination_permeabilities(omega, mu_sheet, sigma, thickness, stacking) -> tuple:
    """(mu_in, mu_normal) complex relative permeabilities (arrays like mu_sheet) of a lamination stack: sheets of
    complex relative permeability mu_sheet, conductivity sigma [S/m] and thickness [m] at stacking factor (sheet share
    of the stack) in (0, 1] (module header)."""
    if not 0.0 < stacking <= 1.0 or not thickness > 0.0:
        raise ValueError(f'lamination: need 0 < stacking factor <= 1 and a thickness > 0, got {stacking}, {thickness}')
    mu_sheet = np.asarray(mu_sheet, dtype=np.complex128)
    gamma = np.sqrt(1.0j * omega * MU0 * mu_sheet * np.asarray(sigma, dtype=np.float64))
    mu_in = stacking * mu_sheet * lamination_ratio(0.5 * thickness * gamma) + (1.0 - stacking)
    mu_normal = 1.0 / (stacking / mu_sheet + (1.0 - stacking))
    return mu_in, mu_normal


# ---- application to magnetic_fields_ac ----
@dataclass(frozen=True, eq=False)
class LaminationRegion:
    """A laminated_core feature: host bool mask (window cells or elements), lamination normal (LAMINATION_NORMALS_2D),
    stacking factor and sheet thickness [m]."""
    name: str
    mask: np.ndarray
    normal: str
    stacking: float
    thickness: float


def litz_conductivity(sigma_cells, label, check=STRICT) -> float:
    """The strands' conductivity [S/m]: sigma_dc finite and > 0 (ValueError) and uniform within _UNIFORM_RTOL over a
    litz winding; not uniform (e.g. following a temperature): refused through the ModelCheck `check`, overridden the
    plain mean of its cells / elements."""
    sigma = np.asarray(sigma_cells, dtype=np.float64)
    if not (np.isfinite(sigma).all() and (sigma > 0.0).all()):
        raise ValueError(f'{label}: a litz winding needs the strand conductivity sigma_dc > 0 on its cross-section')
    reference = float(sigma.flat[0])
    if not np.any(np.abs(sigma - reference) > _UNIFORM_RTOL * reference):
        return reference
    check.refuse(f'{label}: sigma_dc (the strand conductivity) must be uniform over the winding (one material), got '
                 f'values from {sigma.min():.6g} to {sigma.max():.6g}',
                 'the skin and proximity effect of every strand take the mean sigma_dc of the winding (each cell or '
                 'element counted once), so the distribution of their loss over the winding is lost; the DC resistance '
                 'keeps the local values', key=f'{label}: uniform strand conductivity')
    return float(sigma.mean())


def laminated_reluctivities_3d(nu, sigma, omega, laminations, label) -> tuple:
    """((n, 3) complex nu, laminated bool (n,)) with the lamination regions of a tetrahedron solver replaced (a copy):
    sheets of the elements' isotropic mu = 1 / (mu0 nu) and sigma (equal axes required), mu_normal on the normal axis,
    mu_in on the other two. Later regions win shared elements."""
    nu = np.array(nu, dtype=np.complex128)
    laminated = np.zeros(nu.shape[0], dtype=bool)
    for region in laminations:
        mask = region.mask
        if not mask.any():
            continue
        mu = 1.0 / (MU0 * nu[mask])
        if np.any(np.abs(mu - mu[:, :1]) > _UNIFORM_RTOL * np.abs(mu[:, :1])):
            raise ValueError(f"{label}: laminated_core '{region.name}' needs an isotropic sheet material (equal "
                             'mu_dc per axis): the stack anisotropy comes from the feature')
        conductivity = sigma[mask]
        if np.any(np.abs(conductivity - conductivity[:, :1]) > _UNIFORM_RTOL * np.abs(conductivity[:, :1])):
            raise ValueError(f"{label}: laminated_core '{region.name}' needs an isotropic sheet sigma_dc")
        mu_in, mu_normal = lamination_permeabilities(omega, mu[:, 0], conductivity[:, 0], region.thickness,
                                                     region.stacking)
        axis = LAMINATION_NORMALS_3D.index(region.normal)
        values = np.repeat((1.0 / (MU0 * mu_in))[:, None], 3, axis=1)
        values[:, axis] = 1.0 / (MU0 * mu_normal)
        nu[mask] = values
        laminated |= mask
    return nu, laminated


def homogenized_reluctivities(nu_xx, nu_yy, sigma, omega, laminations, litz_coils, label, check=STRICT) -> tuple:
    """(nu_xx, nu_yy, laminated mask) with laminated regions and litz windings replaced (copies; equal-shaped host
    arrays: tensor window cells or triangle elements): a lamination region takes the sheet mu_s = 1 / (mu0 nu) of its
    cells (equal in-plane components required) and sigma, then mu_in / mu_normal by its normal (out_of_plane: both
    in-plane components mu_in); a litz coil (name, mask, strand radius, fill) needs vacuum permeability
    (materials.check_vacuum_winding) and a uniform sigma (litz_conductivity) there, both through the ModelCheck
    `check`, and takes the
    proximity permeability. Later entries win shared cells; the mask marks laminated cells (no
    eddy current: the sheets' own eddy currents are the permeability's loss)."""
    nu_xx, nu_yy = np.array(nu_xx, dtype=np.complex128), np.array(nu_yy, dtype=np.complex128)
    laminated = np.zeros(nu_xx.shape, dtype=bool)
    for region in laminations:
        mask = region.mask
        if not mask.any():
            continue
        mu_xx, mu_yy = 1.0 / (MU0 * nu_xx[mask]), 1.0 / (MU0 * nu_yy[mask])
        if np.any(np.abs(mu_xx - mu_yy) > _UNIFORM_RTOL * np.abs(mu_xx)):
            raise ValueError(f"{label}: laminated_core '{region.name}' needs an isotropic sheet material (mu_dc_xx = "
                             'mu_dc_yy): the stack anisotropy comes from the feature')
        mu_in, mu_normal = lamination_permeabilities(omega, mu_xx, sigma[mask], region.thickness, region.stacking)
        along_x, along_y = {'x': (mu_normal, mu_in), 'y': (mu_in, mu_normal),
                            'out_of_plane': (mu_in, mu_in)}[region.normal]
        nu_xx[mask] = 1.0 / (MU0 * along_x)
        nu_yy[mask] = 1.0 / (MU0 * along_y)
        laminated |= mask
    for name, mask, radius, fill in litz_coils:
        if not mask.any():
            continue
        coil_label = f"{label}: litz coil '{name}'"
        check_vacuum_winding(1.0 / (MU0 * np.stack((nu_xx[mask], nu_yy[mask]))), coil_label, check)
        permeability = litz_proximity_permeability(omega, litz_conductivity(sigma[mask], coil_label, check), radius,
                                                   fill)
        nu_xx[mask] = nu_yy[mask] = 1.0 / (MU0 * permeability)
        laminated[mask] = False
    return nu_xx, nu_yy, laminated
