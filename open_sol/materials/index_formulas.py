"""Refractive-index formulas of the library materials: IndexFormula (n^2 as a function of the vacuum wavelength with
its source and validity range; refused outside it unless model_check overrides it), the Sellmeier form, the
Afromowitz AlGaAs model and the Broberg-Lindgren model of InGaAsP lattice-matched to InP."""
# Wavelengths are SI [m] at the API (index, permittivity) and micrometres inside the formulas, as the sources give
# them. Every formula is real (transparent range): a table built from one has k = 0. A material's optical dict holds
# permittivity(REFERENCE_WAVELENGTH) of its formulas, rounded to PERMITTIVITY_DIGITS decimals (the self-test
# em_library_index_formulas checks both against each other and against tabulated reference indices).
import math
from dataclasses import dataclass
from typing import Callable

from ..core.model_check import SCRIPT_STRICT
from ._base import NkTable

REFERENCE_WAVELENGTH = 1.55e-6   # [m]: the wavelength of the plain library optical dicts
PERMITTIVITY_DIGITS = 4          # decimals of a library eps_r / eps_zz taken from a formula
TABLE_ROWS_PER_DECADE = 120      # rows of a formula's NkTable (geometric spacing): linear interpolation between rows
#                                  is within ~5e-5 in n of the library formulas near 1.55 um, up to ~5e-4 at a
#                                  short-wavelength end close to a resonance (GaN 0.35 um)
_RANGE_SLACK = 1e-9              # relative tolerance of the validity-range ends (float round trip m <-> um)
PHOTON_ENERGY_UM_EV = 1.23984198   # h c / e [eV um]: photon energy [eV] = PHOTON_ENERGY_UM_EV / wavelength [um]


@dataclass(frozen=True, eq=False)
class IndexFormula:
    """n^2 = n_squared(wavelength [um]) of one material (or one crystal axis), valid over [wavelength_min_um,
    wavelength_max_um]; `reference` names the source (and the temperature it holds for)."""
    n_squared: Callable
    wavelength_min_um: float
    wavelength_max_um: float
    reference: str

    def __post_init__(self):
        if not 0.0 < self.wavelength_min_um < self.wavelength_max_um:
            raise ValueError(f'IndexFormula range must be 0 < min < max, got {self.wavelength_min_um} - '
                             f'{self.wavelength_max_um} um')

    def index(self, wavelength, model_check=SCRIPT_STRICT):
        """Real refractive index at the vacuum wavelength [m]; outside the validity range model_check.refuse
        (core.model_check: the formula evaluated there when overridden); ValueError where it gives n^2 <= 0 or no
        value."""
        micrometres = float(wavelength) * 1e6
        if not (self.wavelength_min_um * (1.0 - _RANGE_SLACK) <= micrometres
                <= self.wavelength_max_um * (1.0 + _RANGE_SLACK)):
            model_check.refuse(f'wavelength {micrometres:.6g} um is outside the {self.wavelength_min_um:g}-'
                               f'{self.wavelength_max_um:g} um validity range of {self.reference}',
                               'the formula is evaluated there although nothing backs it: absorption bands beyond the '
                               'range are missing, so the index can be far off')
        if not micrometres > 0.0:
            raise ValueError(f'wavelength must be > 0, got {micrometres:.6g} um')
        value = float(self.n_squared(micrometres))
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f'{self.reference} gives n^2 = {value!r} at {micrometres:.6g} um')
        return math.sqrt(value)

    def permittivity(self, wavelength=REFERENCE_WAVELENGTH, model_check=SCRIPT_STRICT):
        """Relative permittivity n^2 at the vacuum wavelength [m] (model_check: index), rounded to PERMITTIVITY_DIGITS
        decimals (the value a library optical dict holds)."""
        return round(self.index(wavelength, model_check) ** 2, PERMITTIVITY_DIGITS)

    def nk_table(self):
        """NkTable of n (k = 0) over the whole validity range, TABLE_ROWS_PER_DECADE geometric rows per decade (both
        ends included), so an nk_fit entry refuses a fit range outside the formula's."""
        low, high = self.wavelength_min_um, self.wavelength_max_um
        count = max(24, math.ceil(TABLE_ROWS_PER_DECADE * math.log10(high / low)) + 1)
        ratio = (high / low) ** (1.0 / (count - 1))
        wavelengths = [low * ratio ** row for row in range(count - 1)] + [high]
        return NkTable.from_micrometre_rows(
            tuple((wavelength, round(math.sqrt(self.n_squared(wavelength)), 6), 0.0) for wavelength in wavelengths),
            f'{self.reference} (formula, {low:g}-{high:g} um)')


def sellmeier(constant, terms):
    """n^2(wavelength [um]) = constant + sum B lambda^2 / (lambda^2 - C) over terms (B [1], C [um^2])."""
    terms = tuple((float(strength), float(resonance)) for strength, resonance in terms)
    constant = float(constant)

    def n_squared(wavelength):
        square = wavelength * wavelength
        return constant + sum(strength * square / (square - resonance) for strength, resonance in terms)
    return n_squared


def sellmeier_text(constant, terms, variable='lam_um') -> str:
    """sellmeier(constant, terms) as an expression of a model whose parameter `variable` is the wavelength in um, e.g.
    '1.0 + 2.6734*lam_um**2/(lam_um**2 - 0.01764)'."""
    square = f'{variable}**2'
    return ' + '.join([f'{float(constant)!r}', *(f'{strength!r}*{square}/({square} - {resonance!r})'
                                                for strength, resonance in terms)])


def _modified_oscillator(oscillator, dispersion, gap, name):
    """n^2(wavelength [um]) of the modified single effective oscillator model (Afromowitz 1974) from the oscillator
    energy E0, the dispersion energy Ed and the direct gap [eV]; ValueError at or above the gap (the logarithm
    diverges there)."""
    eta = math.pi * dispersion / (2.0 * oscillator ** 3 * (oscillator ** 2 - gap ** 2))

    def n_squared(wavelength):
        energy = PHOTON_ENERGY_UM_EV / wavelength
        square = energy * energy
        if not square < gap ** 2:
            raise ValueError(f'the {name} model has no value at the photon energy {energy:.4g} eV: it lies at or '
                             f'above the direct gap {gap:.4g} eV')
        logarithm = math.log((2.0 * oscillator ** 2 - gap ** 2 - square) / (gap ** 2 - square))
        return (1.0 + dispersion / oscillator + dispersion * square / oscillator ** 3
                + eta / math.pi * square * square * logarithm)
    return n_squared


# Afromowitz, "Refractive index of Ga1-xAlxAs", Solid State Commun. 15, 59 (1974): modified single effective
# oscillator, E0, Ed and the direct gap Eg [eV] quadratic in the AlAs fraction x (direct-gap alloys).
AFROMOWITZ_MAX_ALUMINIUM = 0.45     # above ~0.45 the gap is indirect: the model's direct-gap term no longer holds
AFROMOWITZ_LOW_ENERGY = 0.5         # [eV]: lowest photon energy used here (2.48 um); the model has no lattice term
AFROMOWITZ_GAP_MARGIN = 0.05        # [eV]: highest energy used here is Eg - margin (its logarithm diverges at Eg)


def afromowitz_gap(aluminium_fraction):
    """Direct (Gamma) gap [eV] of Al(x)Ga(1-x)As in the Afromowitz model: 1.424 + 1.266 x + 0.26 x^2."""
    x = float(aluminium_fraction)
    return 1.424 + 1.266 * x + 0.26 * x * x


def afromowitz_algaas(aluminium_fraction, model_check=SCRIPT_STRICT):
    """IndexFormula of Al(x)Ga(1-x)As at room temperature (Afromowitz 1974) for 0 <= x <= AFROMOWITZ_MAX_ALUMINIUM,
    used between AFROMOWITZ_LOW_ENERGY and the direct gap minus AFROMOWITZ_GAP_MARGIN; a larger x up to 1 goes to
    model_check.refuse (core.model_check), any other x raises ValueError."""
    x = float(aluminium_fraction)
    text = (f'the Afromowitz AlGaAs model holds for direct-gap alloys 0 <= x <= {AFROMOWITZ_MAX_ALUMINIUM}, got '
            f'x = {x!r}')
    if not 0.0 <= x <= 1.0:
        raise ValueError(text)
    if x > AFROMOWITZ_MAX_ALUMINIUM:
        model_check.refuse(text, 'the formula is evaluated with the direct gap of an alloy whose lowest gap is '
                                 'indirect: absorption at the indirect gap is missing and the index is less accurate')
    oscillator = 3.65 + 0.871 * x + 0.179 * x * x     # E0 [eV]
    dispersion = 36.1 - 2.45 * x                      # Ed [eV]
    gap = afromowitz_gap(x)
    return IndexFormula(_modified_oscillator(oscillator, dispersion, gap, 'Afromowitz'),
                        PHOTON_ENERGY_UM_EV / (gap - AFROMOWITZ_GAP_MARGIN),
                        PHOTON_ENERGY_UM_EV / AFROMOWITZ_LOW_ENERGY,
                        f'Afromowitz, Solid State Commun. 15, 59 (1974), x = {x:g}, room temperature')


# B. Broberg and S. Lindgren, "Refractive index of In1-xGaxAsyP1-y layers and InP in the transparent wavelength
# region", J. Appl. Phys. 55, 3376 (1984): the modified single oscillator with E0 and Ed [eV] polynomial in the arsenic
# fraction y of layers lattice-matched to InP; the same coefficients are given after F. Fiedler and A. Schlachetzki,
# "Optical parameters of InP-based waveguides", Solid-State Electron. 30, 73 (1987). Direct gap: R. E. Nahory, M. A.
# Pollack, W. D. Johnston and R. L. Barns, Appl. Phys. Lett. 33, 659 (1978).
INGAASP_LOW_ENERGY = 0.5         # [eV]: lowest photon energy used here (2.48 um); the model has no lattice term
INGAASP_GAP_MARGIN = 0.05        # [eV]: highest energy used here is Eg - margin (its logarithm diverges at Eg)


def _check_arsenic_fraction(arsenic_fraction):
    """The arsenic fraction as a float; ValueError outside [0, 1]."""
    y = float(arsenic_fraction)
    if not 0.0 <= y <= 1.0:
        raise ValueError(f'the arsenic fraction of InGaAsP must be 0 <= y <= 1, got y = {y!r}')
    return y


def ingaasp_gap(arsenic_fraction):
    """Direct gap [eV] at 300 K of In(1-x)Ga(x)As(y)P(1-y) lattice-matched to InP: 1.35 - 0.72 y + 0.12 y^2 (Nahory
    1978)."""
    y = _check_arsenic_fraction(arsenic_fraction)
    return 1.35 - 0.72 * y + 0.12 * y * y


def ingaasp_gallium_fraction(arsenic_fraction):
    """Gallium fraction x that matches the InP lattice at the arsenic fraction y: x = 0.1894 y / (0.4184 - 0.013 y)."""
    y = _check_arsenic_fraction(arsenic_fraction)
    return 0.1894 * y / (0.4184 - 0.013 * y)


def ingaasp_arsenic_fraction(gap_wavelength):
    """Arsenic fraction y of the lattice-matched alloy whose gap (ingaasp_gap) has the vacuum wavelength
    `gap_wavelength` [m] ('Q1.3' = 1.3e-6); ValueError outside InP .. In(0.53)Ga(0.47)As (0.918-1.653 um)."""
    gap = PHOTON_ENERGY_UM_EV / (float(gap_wavelength) * 1e6)
    if not ingaasp_gap(1.0) <= gap <= ingaasp_gap(0.0):
        raise ValueError('no InGaAsP alloy lattice-matched to InP has its gap at '
                         f'{float(gap_wavelength) * 1e6:.6g} um (gaps {ingaasp_gap(1.0):g}-{ingaasp_gap(0.0):g} eV)')
    return (0.72 - math.sqrt(0.72 ** 2 - 4.0 * 0.12 * (1.35 - gap))) / (2.0 * 0.12)


def broberg_ingaasp(arsenic_fraction):
    """IndexFormula of In(1-x)Ga(x)As(y)P(1-y) lattice-matched to InP at room temperature (Broberg and Lindgren 1984)
    for 0 <= y <= 1 (ValueError otherwise), used between INGAASP_LOW_ENERGY and ingaasp_gap minus INGAASP_GAP_MARGIN:
    the transparent range only. Measured indices scatter by 0.01-0.04 about it, most (upwards) at large y."""
    y = _check_arsenic_fraction(arsenic_fraction)
    oscillator = 3.391 - 1.652 * y + 0.863 * y * y - 0.123 * y ** 3   # E0 [eV]
    dispersion = 28.91 - 9.278 * y + 5.626 * y * y                    # Ed [eV]
    gap = ingaasp_gap(y)
    return IndexFormula(_modified_oscillator(oscillator, dispersion, gap, 'Broberg-Lindgren'),
                        PHOTON_ENERGY_UM_EV / (gap - INGAASP_GAP_MARGIN), PHOTON_ENERGY_UM_EV / INGAASP_LOW_ENERGY,
                        f'Broberg and Lindgren, J. Appl. Phys. 55, 3376 (1984), y = {y:.4g}, room temperature')
