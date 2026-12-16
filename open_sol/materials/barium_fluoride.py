"""Library material BARIUM_FLUORIDE: BaF2 crystal (cubic, isotropic) at 1.55 um from the Malitson 1964 Sellmeier
formula (0.27-10.3 um table for nk_fit), with thermal and elastic data."""
from ._base import Material
from .index_formulas import IndexFormula, sellmeier

# I. H. Malitson, "Refractive properties of barium fluoride", J. Opt. Soc. Am. 54, 628 (1964): B and the resonance
# wavelengths [um] (C = wavelength^2), 25 C
BARIUM_FLUORIDE_INDEX = IndexFormula(
    sellmeier(1.0, ((0.643356, 0.057789 ** 2), (0.506762, 0.10968 ** 2), (3.8261, 46.3864 ** 2))),
    0.27, 10.3, 'Malitson, J. Opt. Soc. Am. 54, 628 (1964), 25 C')

BARIUM_FLUORIDE = Material(
    name='barium_fluoride',
    optical=dict(eps_r=BARIUM_FLUORIDE_INDEX.permittivity()),   # n = 1.4660 at 1.55 um
    # typical crystal-supplier data (room temperature); dndT is a visible-band value
    thermal=dict(k=11.7, rho=4890.0, cp_=410.0, dndT=-1.52e-5, alpha=1.81e-5),
    mechanical=dict(youngs_modulus=5.307e10, poisson_ratio=0.343),
    description='Barium fluoride (BaF2) single crystal, cubic (optically isotropic), lossless over its 0.27-10.3 um '
                'formula range. eps_r from the Malitson 1964 Sellmeier formula (25 C, n_D 1.4744); its table '
                '(formula values, k = 0) serves an nk_fit entry. Thermal and elastic data are typical crystal '
                'supplier values; dndT (negative) is a visible-band value. Cubic crystal: the '
                'isotropic elastic data ignore its anisotropy.',
    summary='Barium fluoride crystal, an infrared window material: refractive index 1.466 at 1550 nm, no loss.\n\n'
            'For other wavelengths (270 nm to 10.3 micrometres) add a tabulated-data fit pole.',
    nk_table=BARIUM_FLUORIDE_INDEX.nk_table(),
)
