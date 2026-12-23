"""Optical gain, spontaneous emission and linewidth-enhancement factor of the subbands of bands.solve_bands (free
carriers, Fermi's golden rule; host numpy, scipy inside functions). Excitons, Coulomb enhancement and Auger or defect
recombination are not in it.

Units: SI, but photon energies, quasi-Fermi levels and gap shifts in eV. Densities N [1/m^3] are carriers in the kept
subbands per volume of the wells, and the gain is the power gain [1/m] per thickness of the wells: the modal gain of a
mode is (sum of its confinement factors in the wells) x gain. Positive = amplification, negative = absorption.

Quasi-Fermi levels: electrons 2 sum_c int k dk / (2 pi) f_c = N L, holes (over both blocks) = (N + doping) L, L = total
well thickness; F_e and F_h are measured as the subband energies (F_h downwards), and dF = F_e + F_h + gap shift.

Spectra at photon energy E, with y = (dF - E) / (2 k T) and the strengths s = 2 |M|^2 / m_0 of the bands module:
    B(E) = sum_{c, v} int k dk / (2 pi) s sqrt(f_c (1 - f_c) f_h (1 - f_h)) l(E - E_cv(k)),
    gain(E) = pi e^2 hbar / (2 n c eps0 m_0 E L) B(E) 2 sinh(y),
    r_sp(E) = n^2 E^2 / (pi^2 hbar^3 c^2) x the same prefactor x B_mean(E) exp(y),   mean = (2 TE + TM) / 3,
    l(d) = cos(pi g / (4 k T)) sech(d / g) / (pi g),   g = hbar / intraband_time.
For a narrow line this is the golden rule: sqrt(...) 2 sinh(y) = f_c + f_h - 1 and sqrt(...) exp(y) = f_c f_h at
E = E_cv. Broadened, the emission line of one transition is l exp(-d / 2 k T) and its absorption line l exp(+d / 2 k T),
both of unit area, as detailed balance with the crystal requires. So the gain changes sign exactly at E = dF
(Bernard-Duraffourg) and gain / r_sp = pi^2 hbar^3 c^2 / (n^2 E^2) (1 - exp((E - dF) / k T)) holds at every energy. The
common form (f_c + f_h - 1) x Lorentzian violates both and absorbs below the gap; a Lorentzian cannot be repaired this
way (its tail times exp(d / 2 k T) grows), the sech line needs g < 2 k T.

Index change from the gain change (Kramers-Kronig, W = hbar c):
    d n(E) = -(W / pi) P int d gain(E') / (E'^2 - E^2) dE',   alpha_H = -2 E / W (dn/dN) / (d gain/dN).
Only transitions whose occupation changes contribute, all of them inside the k range of the bands, so the integral
converges on its own grid. It is the band filling of the kept subbands; the free-carrier (plasma) term of the well
electrons is given apart, and a gap that shrinks with N is not differentiated in either."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0, ELECTRON_MASS, ELEMENTARY_CHARGE, EPS0, HBAR, K_B
from ..core.model_check import SCRIPT_STRICT
from .bands import HBAR2_2M

POLARISATIONS = ('te', 'tm')          # electric field in the layer plane / along the growth direction
_PHOTON_EV_M = HBAR * C0 / ELEMENTARY_CHARGE   # hbar c [eV m]
_STEPS_PER_WIDTH = 3.0                # energy steps of the k integral and of the Kramers-Kronig grid per line width g
_TAIL = 30.0                          # a line is dropped where it has decayed to exp(-30)
_DENSITY_STEP = 1e-3                  # relative step of the central differences in N
_K_MAX_OCCUPATION = 1e-3              # occupation at k_max above which the k range is too short
_BARRIER_FRACTION = 0.1               # estimated share of the carriers in the barriers from which a warning is given
_NEGLIGIBLE_OCCUPATION = 1e-7         # beyond it the Kramers-Kronig range ends
_FERMI_STEPS, _FERMI_TOLERANCE = 200, 1e-11
_LARGEST_GRID = 6000                  # Kramers-Kronig points (a dense matrix of that size: 0.3 GB)


# ---- results ----
@dataclass(frozen=True, eq=False)
class PeakGain:
    """Peak gain per density: gain [1/m], its vacuum wavelength [m], and whether the maximum lies inside the wavelength
    range (elsewhere the end value is given)."""
    gain: np.ndarray
    wavelength: np.ndarray
    interior: np.ndarray


@dataclass(frozen=True)
class LogGainFit:
    """gain = slope ln(N / transparency_density) fitted to peak gains: slope = g_0 [1/m], densities [1/m^3];
    rms_error [1/m] of the fit over the densities used."""
    slope: float
    transparency_density: float
    rms_error: float
    densities: tuple

    def gain(self, density):
        """Fitted gain [1/m] at densities [1/m^3]."""
        return self.slope * np.log(np.asarray(density, dtype=np.float64) / self.transparency_density)

    def differential_gain(self, density):
        """Fitted d gain / dN [m^2]."""
        return self.slope / np.asarray(density, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class GainMap:
    """Spectra over (vacuum wavelength, carrier density); arrays (n_wavelengths, n_densities) unless noted."""
    wavelengths: np.ndarray            # (n_wavelengths,) [m]
    photon_energies: np.ndarray        # (n_wavelengths,) [eV]
    densities: np.ndarray              # (n_densities,) [1/m^3], per volume of the wells
    gain_te: np.ndarray                # [1/m] per thickness of the wells
    gain_tm: np.ndarray
    differential_te: np.ndarray        # d gain / dN [m^2]
    differential_tm: np.ndarray
    spontaneous_emission: np.ndarray   # r_sp [1/(s m^3 eV)] into all directions and polarisations of a uniform medium
    spontaneous_rate: np.ndarray       # (n_densities,) R_sp, all photon energies [1/(s m^3)]
    electron_fermi: np.ndarray         # (n_densities,) [eV]
    hole_fermi: np.ndarray             # (n_densities,) [eV], hole energy
    fermi_separation: np.ndarray       # (n_densities,) [eV]: photon energy of transparency
    well_thickness: float              # [m]

    @property
    def radiative_coefficient(self):
        """(n_densities,) R_sp / N^2 [m^3/s]: the B of a rate equation (it falls with N in degenerate wells)."""
        return self.spontaneous_rate / self.densities ** 2

    def peak(self, polarisation='te'):
        """PeakGain over the wavelength range (parabola through the largest sample and its neighbours)."""
        gain = getattr(self, f'gain_{_polarisation(polarisation)}')
        order = np.argsort(self.wavelengths)
        x, gain = self.wavelengths[order], gain[order]
        columns = np.arange(gain.shape[1])
        top = np.argmax(gain, axis=0)
        interior = (top > 0) & (top < x.size - 1)
        value, position = gain[top, columns], x[top]
        if np.any(interior):
            i, j = top[interior], columns[interior]
            left, right = x[i - 1] - x[i], x[i + 1] - x[i]
            a, b = gain[i - 1, j] - gain[i, j], gain[i + 1, j] - gain[i, j]
            curvature = (a / left - b / right) / (left - right)       # gain = g_i + slope d + curvature d^2
            slope = a / left - curvature * left
            curved = curvature < 0.0
            shift = np.where(curved, -0.5 * slope / np.where(curved, curvature, 1.0), 0.0)
            value, position = value.copy(), position.copy()
            value[interior] += 0.5 * slope * shift
            position[interior] += shift
        return PeakGain(gain=value, wavelength=position, interior=interior)

    def log_fit(self, polarisation='te', smallest_share=0.1):
        """LogGainFit of the peak gains, least squares in ln N over the densities (at least two) whose peak lies inside
        the wavelength range and reaches smallest_share of the largest one: below transparency of the band edge the
        broadened spectrum keeps a small positive peak in its tail, which no logarithm describes."""
        if not 0.0 < smallest_share < 1.0:
            raise ValueError(f'smallest_share must lie between 0 and 1, got {smallest_share!r}')
        peak = self.peak(polarisation)
        used = peak.interior & (peak.gain > 0.0) & (peak.gain >= smallest_share * np.max(peak.gain))
        if np.unique(self.densities[used]).size < 2:
            raise ValueError(f'log_fit({polarisation!r}) needs at least two densities with a peak gain above '
                             f'{smallest_share:g} of the largest, inside the wavelength range; got '
                             f'{int(np.sum(used))} of {self.densities.size}')
        logarithm, gain = np.log(self.densities[used]), peak.gain[used]
        slope, offset = np.polyfit(logarithm - logarithm.mean(), gain, 1)
        error = float(np.sqrt(np.mean((offset + slope * (logarithm - logarithm.mean()) - gain) ** 2)))
        if slope <= 0.0:
            raise ValueError(f'log_fit({polarisation!r}): the peak gain does not grow with the density')
        return LogGainFit(slope=float(slope), transparency_density=float(np.exp(logarithm.mean() - offset / slope)),
                          rms_error=error, densities=tuple(self.densities[used].tolist()))


@dataclass(frozen=True, eq=False)
class LinewidthEnhancement:
    """Linewidth-enhancement factor over (vacuum wavelength, density); arrays (n_wavelengths, n_densities)."""
    wavelengths: np.ndarray           # [m]
    densities: np.ndarray             # [1/m^3]
    alpha: np.ndarray                 # band filling only; large and meaningless where the differential gain vanishes
    alpha_with_plasma: np.ndarray     # with the free-carrier index of the well electrons
    index_derivative: np.ndarray      # dn/dN of the well material by band filling [m^3]
    plasma_derivative: np.ndarray     # dn/dN of the free carriers [m^3], (n_wavelengths,)
    differential_gain: np.ndarray     # [m^2]


# ---- helpers ----
def _polarisation(name):
    if name not in POLARISATIONS:
        raise ValueError(f"polarisation must be one of {', '.join(POLARISATIONS)}, got {name!r}")
    return name


def _positive(values, name, unit):
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError(f'{name} must be a number or a non-empty 1D array of finite values > 0 [{unit}]')
    return values


def _occupation(x):
    """Fermi function 1 / (1 + exp(-x))."""
    return np.where(x > 0.0, 1.0, np.exp(np.minimum(x, 0.0))) / (1.0 + np.exp(-np.abs(x)))


def _root_occupation(x):
    """sqrt(f (1 - f)) = 1 / (2 cosh(x / 2))."""
    return np.exp(-0.5 * np.abs(x)) / (1.0 + np.exp(-np.abs(x)))


def _sech(x):
    return 2.0 * np.exp(-np.abs(x)) / (1.0 + np.exp(-2.0 * np.abs(x)))


def _fermi_level(energies, weights, sheets, thermal):
    """Quasi-Fermi levels [eV] holding the sheet densities `sheets` [1/m^2] in subbands `energies` (subband, k) with
    states per area `weights` (k); Newton steps on the logarithm of the density inside a bracket."""
    energies = energies[:, :, None]
    weights = weights[:, None]

    def sheet_and_slope(level):
        occupation = _occupation((level - energies) / thermal)
        return (np.sum(weights * occupation, axis=(0, 1)),
                np.sum(weights * occupation * (1.0 - occupation), axis=(0, 1)) / thermal)

    bottom = float(np.min(energies))
    boltzmann = float(np.sum(weights * np.exp((bottom - energies) / thermal)))
    low = bottom + thermal * np.log(sheets / boltzmann)      # Boltzmann overestimates the occupation: a lower bound
    step, high = thermal, low + thermal
    for _ in range(60):
        short = sheet_and_slope(high)[0] < sheets
        if not np.any(short):
            break
        step *= 2.0
        low, high = np.where(short, high, low), np.where(short, high + step, high)
    else:
        raise ValueError(f'a density of {np.max(sheets):.4g} 1/m^2 does not fit into the states up to k_max')
    level = low.copy()
    for _ in range(_FERMI_STEPS):
        sheet, slope = sheet_and_slope(level)
        residual = np.log(sheet / sheets)
        if np.max(np.abs(residual)) < _FERMI_TOLERANCE:
            return level
        low, high = np.where(residual < 0.0, level, low), np.where(residual > 0.0, level, high)
        newton = level - residual * sheet / slope
        level = np.where((newton > low) & (newton < high), newton, 0.5 * (low + high))
    raise RuntimeError(f'the quasi-Fermi level did not converge (residual {np.max(np.abs(residual)):.3g})')


def index_change(photon_energies, gain_change):
    """Refractive index change at the points of a uniform ascending grid of photon energies [eV] from a gain change
    [1/m] on it (module header, Maclaurin's rule: every other point, no singular term). The change must vanish towards
    both ends of the grid (or of the photon energy axis): what lies outside is taken as zero. Extra axes of gain_change
    after the first are kept."""
    energies = np.asarray(photon_energies, dtype=np.float64)
    gain_change = np.asarray(gain_change, dtype=np.float64)
    if energies.ndim != 1 or energies.size < 3 or gain_change.shape[:1] != energies.shape or energies[0] <= 0.0:
        raise ValueError('index_change needs one gain change per photon energy > 0 on a 1D grid of at least 3 points')
    step = (energies[-1] - energies[0]) / (energies.size - 1)
    if not (step > 0.0 and np.allclose(np.diff(energies), step, rtol=1e-6, atol=0.0)):
        raise ValueError('index_change needs a uniform ascending grid of photon energies')
    squares = energies ** 2
    kernel = squares[None, :] - squares[:, None]
    odd = (np.arange(energies.size)[:, None] + np.arange(energies.size)) % 2 == 1
    np.divide(1.0, kernel, out=kernel, where=odd)
    kernel[~odd] = 0.0
    return -2.0 * step * _PHOTON_EV_M / math.pi * np.tensordot(kernel, gain_change, axes=(1, 0))


def confinement_factors(stack, z, intensity):
    """Confinement factor of every well of a Stack, in layer order: int over the well of |E|^2 dz / int of |E|^2 dz over
    the samples, linear between them. z [m] ascending, 0 at the centre of the stack, from edge to edge of the optical
    mode. The modal gain is their sum x the gain; for a strongly guided TE mode multiply by n_well / n_eff."""
    z, intensity = np.asarray(z, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
    if z.ndim != 1 or z.shape != intensity.shape or z.size < 2 or not np.all(np.diff(z) > 0.0):
        raise ValueError('confinement_factors needs 1D z (ascending) and intensity of the same length >= 2')
    if not (np.all(np.isfinite(intensity)) and np.all(intensity >= 0.0) and np.any(intensity > 0.0)):
        raise ValueError('confinement_factors needs a finite intensity >= 0 that is not zero everywhere')
    edges = stack.interfaces
    wells = [(edges[i], edges[i + 1]) for i, layer in enumerate(stack.layers) if layer.well]
    if z[0] > wells[0][0] or z[-1] < wells[-1][1]:
        raise ValueError('the mode profile does not cover all wells (z is counted from the centre of the stack)')
    points = np.union1d(z, np.ravel(wells))
    values = np.interp(points, z, intensity)
    total = np.trapezoid(values, points)
    parts = []
    for low, high in wells:
        inside = (points >= low) & (points <= high)
        parts.append(np.trapezoid(values[inside], points[inside]) / total)
    return np.array(parts)


# ---- model ----
class GainModel:
    """Gain of Bands over photon wavelength and carrier density (module header).

    refractive_index: of the well at the photon energy (real). intraband_time [s]: dephasing time of the sech line
    (about 0.1 ps in these wells: it sets the width hbar / time and so the peak gain). gap_shift [eV]: added to every
    transition energy, for the gap that shrinks with the density: a number or a function of the densities [1/m^3] (e.g.
    lambda n: -c * n ** (1 / 3) with your c; none is assumed). doping: net acceptor density of the wells [1/m^3]
    (negative: donors)."""

    def __init__(self, bands, refractive_index, intraband_time=1.0e-13, gap_shift=0.0, doping=0.0,
                 model_check=SCRIPT_STRICT):
        from scipy.interpolate import CubicSpline
        if not (math.isfinite(refractive_index) and refractive_index > 0.0):
            raise ValueError(f'refractive_index must be finite and > 0, got {refractive_index!r}')
        if not (math.isfinite(intraband_time) and intraband_time > 0.0):
            raise ValueError(f'intraband_time must be finite and > 0 [s], got {intraband_time!r}')
        if not math.isfinite(doping):
            raise ValueError(f'doping must be finite [1/m^3], got {doping!r}')
        self.bands = bands
        self.refractive_index = float(refractive_index)
        self.gap_shift = gap_shift
        self.doping = float(doping)
        self.thermal = K_B * bands.temperature / ELEMENTARY_CHARGE               # k T [eV]
        self.width = HBAR / intraband_time / ELEMENTARY_CHARGE                   # g [eV]
        width_text = (f'the line width hbar / intraband_time = {self.width * 1e3:.3g} meV against k T = '
                      f'{self.thermal * 1e3:.3g} meV')
        if self.width >= 1.9 * self.thermal:
            raise ValueError(f'{width_text}: a sech line with detailed balance exists only below 2 k T (longer '
                             'intraband_time)')
        if self.width > self.thermal:
            model_check.refuse(f'{width_text}: use a longer intraband_time',
                               'the emission and absorption lines of one transition are strongly skewed by detailed '
                               'balance, so gain and spectra depend on the assumed line shape')
        self.well_thickness = bands.stack.well_thickness
        self._model_check = model_check
        self._margin = _TAIL / (1.0 / self.width - 0.5 / self.thermal)          # reach of a line [eV]

        # k integral in k^2: int k dk / (2 pi) = int d(k^2) / (4 pi), equidistant, so transition energies are evenly
        # spaced; the trapezoid rule converges exponentially inside, Gregory's end weights at k = 0
        materials = [layer.material for layer in bands.stack.layers]
        steepest = HBAR2_2M * max(1.0 / m.electron_mass + m.gamma1 + 2.0 * abs(m.gamma2) for m in materials)
        square = float(bands.k[-1]) ** 2
        n = max(int(math.ceil(square * steepest * _STEPS_PER_WIDTH / self.width)), 64) + 1
        k_squared = np.linspace(0.0, square, n)
        weights = np.full(n, square / (n - 1) / (4.0 * math.pi))
        ends = np.array([3.0 / 8.0, 7.0 / 6.0, 23.0 / 24.0])
        weights[:3] *= ends
        weights[-3:] *= ends[::-1]
        self._weights = weights                                                  # states per area and k [1/m^2]
        k = np.sqrt(k_squared)
        self._electron = CubicSpline(bands.k, bands.electron, axis=-1)(k)
        self._hole = CubicSpline(bands.k, bands.hole, axis=-1)(k)
        # strengths linear in k: a linear rule keeps the sum over degenerate subbands, whose mixing is arbitrary
        lower = np.minimum(np.searchsorted(bands.k, k, side='right') - 1, bands.k.size - 2)
        share = (k - bands.k[lower]) / (bands.k[lower + 1] - bands.k[lower])
        self._te, self._tm = (values[..., lower] * (1.0 - share) + values[..., lower + 1] * share
                              for values in (bands.strength_te, bands.strength_tm))
        transitions = self._electron[None, :, None] + self._hole[:, None]        # (block, electron, hole, k)
        self._transition = transitions
        self._lowest_transition = float(np.min(transitions))
        self._highest_photon = float(np.min(transitions[..., -1])) - self._margin
        # pi e^2 hbar / (2 n c eps0 m_0 L) for energies and strengths in eV: x strength / E x states per area and eV
        self._prefactor = (math.pi * ELEMENTARY_CHARGE * HBAR
                           / (2.0 * self.refractive_index * C0 * EPS0 * ELECTRON_MASS * self.well_thickness))
        # photon modes x c / n per eV, over E^2 [eV^2]
        self._modes = self.refractive_index ** 2 * ELEMENTARY_CHARGE ** 3 / (math.pi ** 2 * HBAR ** 3 * C0 ** 2)

    # ---- carriers ----
    def fermi_levels(self, densities):
        """(F_e, F_h) [eV] at carrier densities [1/m^3]: F_h as a hole energy, so F_e + F_h is their separation
        (without gap_shift)."""
        densities = _positive(densities, 'densities', '1/m^3')
        holes = densities + self.doping
        if np.any(holes <= 0.0):
            raise ValueError(f'doping {self.doping:.4g} 1/m^3 leaves no holes at a density of {densities.min():.4g} '
                             '1/m^3')
        hole = self._hole.reshape(-1, self._weights.size)
        electron_level = _fermi_level(self._electron, 2.0 * self._weights, densities * self.well_thickness,
                                      self.thermal)
        hole_level = _fermi_level(hole, self.bands.block_weight * self._weights, holes * self.well_thickness,
                                  self.thermal)
        for carrier, level, energies in (('electron', electron_level, self._electron), ('hole', hole_level, hole)):
            occupation = float(_occupation((np.max(level) - np.min(energies[:, -1])) / self.thermal))
            if occupation > _K_MAX_OCCUPATION:
                self._model_check.refuse(
                    f'{carrier} states at k_max = {self.bands.k[-1]:.3g} 1/m are still occupied ({occupation:.2g}): '
                    'raise k_max of solve_bands or lower the density',
                    'the carriers beyond k_max are missing, so the quasi-Fermi level is too high')
        return electron_level, hole_level

    def barrier_fraction(self, densities):
        """(electrons, holes): estimated ratio of the carriers in the barriers (bulk, Boltzmann, thicknesses of the
        stack, no field) to those in the wells. They are in no density or spectrum of this model."""
        levels = self.fermi_levels(densities)
        stack = self.bands.stack
        electrons, holes = np.zeros((2, levels[0].size))
        states = 2.0 * (ELECTRON_MASS * K_B * self.bands.temperature / (2.0 * math.pi * HBAR ** 2)) ** 1.5
        for layer in stack.layers:
            if layer.well:
                continue
            material = layer.material
            conduction, heavy, light = material.edges(stack.substrate_lattice)
            electrons += layer.thickness * states * material.electron_mass ** 1.5 * np.exp(
                np.minimum((levels[0] - conduction) / self.thermal, 50.0))
            for edge, inverse in ((heavy, material.gamma1 - 2.0 * material.gamma2),
                                  (light, material.gamma1 + 2.0 * material.gamma2)):
                holes += layer.thickness * states * inverse ** -1.5 * np.exp(
                    np.minimum((levels[1] + edge) / self.thermal, 50.0))
        densities = _positive(densities, 'densities', '1/m^3')
        return (electrons / (densities * self.well_thickness),
                holes / ((densities + self.doping) * self.well_thickness))

    def _warn_barriers(self, densities):
        bands = self.bands
        fractions = self.barrier_fraction(densities)
        for carrier, fraction, kept, bound in (
                ('electrons', fractions[0], bands.electron.shape[0], bands.bound_electrons),
                ('holes', fractions[1], bands.hole.shape[1], bands.bound_holes)):
            if bound is not None and kept <= bound and np.max(fraction) > _BARRIER_FRACTION:
                first = float(np.min(densities[fraction > _BARRIER_FRACTION]))
                self._model_check.warn(
                    f'from a density of {first:.3g} 1/m^3 on the barriers would hold more than '
                    f'{_BARRIER_FRACTION:.0%} as many {carrier} as the wells (estimate, up to {np.max(fraction):.2g})',
                    'they are not counted, so the real wells need a larger injected density for this gain')

    def _shifts(self, densities):
        shift = self.gap_shift(densities) if callable(self.gap_shift) else self.gap_shift
        shifts = np.broadcast_to(np.asarray(shift, dtype=np.float64), densities.shape)
        if not np.all(np.isfinite(shifts)):
            raise ValueError(f'gap_shift must be finite [eV], got {shift!r}')
        return shifts

    # ---- spectra ----
    def spectrum_range(self, densities):
        """(shortest, longest) vacuum wavelength [m] that shows the gain spectra of the densities [1/m^3]: from four
        line widths below the lowest transition to four k T above the largest quasi-Fermi separation (at least the same
        above the lowest transition), inside what the k range reaches."""
        densities = _positive(densities, 'densities', '1/m^3')
        electron_level, hole_level = self.fermi_levels(densities)
        shifts = self._shifts(densities)
        low = self._lowest_transition + float(np.min(shifts)) - 4.0 * self.width
        high = max(float(np.max(electron_level + hole_level + shifts)),
                   self._lowest_transition + float(np.max(shifts))) + 4.0 * self.thermal
        # the stencil of gain_map shifts densities by _DENSITY_STEP: a small distance from the end of the k range
        high = min(high, self._highest_photon + float(np.min(shifts)) - self.width)
        if not 0.0 < low < high:
            raise ValueError(f'the bands up to k_max = {self.bands.k[-1]:.3g} 1/m hold no gain spectrum: raise k_max '
                             'of solve_bands')
        return _wavelength(high), _wavelength(low)

    def _spectra(self, energies, densities, shifts):
        """(gain TE, gain TM, r_sp) over (photon energy [eV], density) for gap shifts per density; levels too."""
        electron_level, hole_level = self.fermi_levels(densities)
        electron_root = _root_occupation((electron_level - self._electron[..., None]) / self.thermal)
        hole_root = _root_occupation((hole_level - self._hole[..., None]) / self.thermal)
        te, tm = np.zeros((2, energies.size, densities.size))
        for shift in np.unique(shifts):
            columns = np.flatnonzero(shifts == shift)
            unshifted = energies - shift
            low, high = float(np.min(unshifted)) - self._margin, float(np.max(unshifted)) + self._margin
            for block, c, v in np.ndindex(*self._transition.shape[:3]):
                transition = self._transition[block, c, v]
                near = np.flatnonzero((transition > low) & (transition < high))
                if near.size == 0:
                    continue
                line = _sech((unshifted[:, None] - transition[near]) / self.width)
                states = (self.bands.block_weight * self._weights[near, None] * electron_root[c, near][:, columns]
                          * hole_root[block, v, near][:, columns])
                te[:, columns] += line @ (self._te[block, c, v, near, None] * states)
                tm[:, columns] += line @ (self._tm[block, c, v, near, None] * states)
        area = math.cos(math.pi * self.width / (4.0 * self.thermal)) / (math.pi * self.width)
        scale = self._prefactor * area / energies[:, None]
        y = 0.5 * (electron_level + hole_level + shifts - energies[:, None]) / self.thermal
        difference = 2.0 * np.sinh(y)
        gain_te, gain_tm = scale * te * difference, scale * tm * difference
        spontaneous = self._modes * energies[:, None] ** 2 * scale * (2.0 * te + tm) / 3.0 * np.exp(y)
        if not (np.all(np.isfinite(gain_te)) and np.all(np.isfinite(gain_tm)) and np.all(np.isfinite(spontaneous))):
            raise FloatingPointError('non-finite gain: the photon energies lie too many k T from the quasi-Fermi level '
                                     'separation')
        return gain_te, gain_tm, spontaneous, electron_level, hole_level

    def spontaneous_rate(self, densities):
        """R_sp [1/(s m^3)] per volume of the wells at densities [1/m^3]: r_sp over all photon energies, summed over k
        with narrow lines (the broadening moves it by about width^2 / (k T E))."""
        densities = _positive(densities, 'densities', '1/m^3')
        electron_level, hole_level = self.fermi_levels(densities)
        shifts = self._shifts(densities)
        electron = _occupation((electron_level - self._electron[..., None]) / self.thermal)
        hole = _occupation((hole_level - self._hole[..., None]) / self.thermal)
        rate = np.zeros(densities.size)
        for block, c, v in np.ndindex(*self._transition.shape[:3]):
            strength = (2.0 * self._te[block, c, v] + self._tm[block, c, v]) / 3.0
            pairs = electron[c] * hole[block, v] * (self._transition[block, c, v][:, None] + shifts)
            rate += (self._weights * strength) @ pairs
        return self._modes * self._prefactor * self.bands.block_weight * rate

    def _check_range(self, energies, shifts):
        top = self._highest_photon + float(np.min(shifts))
        if np.max(energies) > top:
            raise ValueError(f'the shortest wavelength ({_wavelength(np.max(energies)) * 1e9:.4g} nm) needs '
                             f'transitions beyond k_max = {self.bands.k[-1]:.3g} 1/m (the bands reach '
                             f'{_wavelength(top) * 1e9:.4g} nm): raise k_max of solve_bands')

    def gain_map(self, wavelengths, densities):
        """GainMap over vacuum wavelengths [m] and carrier densities [1/m^3] (per volume of the wells). A gap_shift
        function enters the derivatives d gain / dN and costs three line evaluations per density."""
        wavelengths = _positive(wavelengths, 'wavelengths', 'm')
        densities = _positive(densities, 'densities', '1/m^3')
        energies = _wavelength(wavelengths)
        step = _DENSITY_STEP * densities
        stencil = np.concatenate([densities, densities - step, densities + step])
        shifts = self._shifts(stencil)
        self._check_range(energies, shifts)
        self._warn_barriers(densities)
        te, tm, spontaneous, electron_level, hole_level = self._spectra(energies, stencil, shifts)
        n = densities.size
        return GainMap(
            wavelengths=wavelengths, photon_energies=energies, densities=densities, gain_te=te[:, :n],
            gain_tm=tm[:, :n], differential_te=(te[:, 2 * n:] - te[:, n:2 * n]) / (2.0 * step),
            differential_tm=(tm[:, 2 * n:] - tm[:, n:2 * n]) / (2.0 * step),
            spontaneous_emission=spontaneous[:, :n], spontaneous_rate=self.spontaneous_rate(densities),
            electron_fermi=electron_level[:n], hole_fermi=hole_level[:n],
            fermi_separation=(electron_level + hole_level + shifts)[:n], well_thickness=self.well_thickness)

    def linewidth_enhancement(self, wavelengths, densities, polarisation='te'):
        """LinewidthEnhancement over vacuum wavelengths [m] and densities [1/m^3] (index change of the well; an equal
        confinement factor drops out of the ratio). gap_shift is held at its value of each density."""
        from scipy.interpolate import CubicSpline
        which = POLARISATIONS.index(_polarisation(polarisation))
        wavelengths = _positive(wavelengths, 'wavelengths', 'm')
        densities = _positive(densities, 'densities', '1/m^3')
        energies = _wavelength(wavelengths)
        shifts = self._shifts(densities)
        self._check_range(energies, shifts)
        self._warn_barriers(densities)
        step = _DENSITY_STEP * densities
        stencil, held = np.concatenate([densities - step, densities + step]), np.tile(shifts, 2)

        def differential(photon_energies):
            gain = self._spectra(photon_energies, stencil, held)[which]
            return (gain[:, densities.size:] - gain[:, :densities.size]) / (2.0 * step)

        # range of the transitions with a changing occupation
        levels = self.fermi_levels(np.array([densities.max()]))
        occupied = np.maximum(_occupation((levels[0] - self._electron) / self.thermal)[None, :, None],
                              _occupation((levels[1] - self._hole) / self.thermal)[:, None]) > _NEGLIGIBLE_OCCUPATION
        spacing = self.width / _STEPS_PER_WIDTH
        low = max(min(self._lowest_transition + float(shifts.min()) - self._margin, float(energies.min())) - spacing,
                  spacing)
        high = max(min(float(np.max(self._transition[occupied])) + float(shifts.max()) + self._margin,
                       self._highest_photon + float(shifts.min())), float(energies.max()) + spacing)
        n = int(math.ceil((high - low) / spacing)) + 1
        if n > _LARGEST_GRID:
            raise ValueError(f'the index change needs {n} photon energies {spacing * 1e3:.3g} meV apart (a dense '
                             f'{n} x {n} matrix, limit {_LARGEST_GRID}): use a shorter intraband_time or a '
                             'smaller k_max')
        grid = low + spacing * np.arange(max(n, 4))
        index = CubicSpline(grid, index_change(grid, differential(grid)), axis=0)(energies)
        gain = differential(energies)
        wells = [layer for layer in self.bands.stack.layers if layer.well]
        inverse_mass = sum(layer.thickness / layer.material.electron_mass for layer in wells) / self.well_thickness
        plasma = (-HBAR ** 2 * inverse_mass / (2.0 * self.refractive_index * EPS0 * ELECTRON_MASS)
                  / energies ** 2)     # -e^2 hbar^2 / (2 n eps0 m E^2), e^2 in the eV of E
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = -2.0 * energies[:, None] / _PHOTON_EV_M / gain
            alpha, with_plasma = factor * index, factor * (index + plasma[:, None])
        return LinewidthEnhancement(wavelengths=wavelengths, densities=densities, alpha=alpha,
                                    alpha_with_plasma=with_plasma, index_derivative=index, plasma_derivative=plasma,
                                    differential_gain=gain)


def _wavelength(value):
    """Photon energy [eV] of a vacuum wavelength [m], and the reverse."""
    return 2.0 * math.pi * _PHOTON_EV_M / value
