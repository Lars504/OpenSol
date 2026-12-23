"""Library material GALLIUM_NITRIDE: wurtzite GaN at 1.55 um from the Barker and Ilegems 1973 Sellmeier formula
(ordinary index; 0.35-10 um table for nk_fit), with thermal and DC data."""
from ._base import Material, NonlinearData, SecondOrderData
from .index_formulas import IndexFormula, sellmeier

# A. S. Barker and M. Ilegems, "Infrared lattice vibrations and free-electron dispersion in GaN", Phys. Rev. B 7, 743
# (1973): A, B and the resonance wavelengths [um] (C = wavelength^2) of the ordinary ray, room temperature
GALLIUM_NITRIDE_ORDINARY_INDEX = IndexFormula(
    sellmeier(3.6, ((1.75, 0.256 ** 2), (4.1, 17.86 ** 2))), 0.35, 10.0,
    'Barker and Ilegems, Phys. Rev. B 7, 743 (1973), ordinary, room temperature')
# chi31 = 5.7, chi33 = -10.4 pm/V of the source (d = chi / 2; d15 = d31 by Kleinman symmetry)
GALLIUM_NITRIDE_NONLINEAR = NonlinearData(chi2=SecondOrderData(
    '6mm', {'d15': 2.85e-12, 'd31': 2.85e-12, 'd33': -5.2e-12}, wavelength=1.064e-6,
    uncertainty='d31 +- 8 %, d33 +- 40 %; other measurements (Fujita et al., GaN on sapphire) find about 2.6 '
                'times larger values',
    reference='Sanford et al., J. Appl. Phys. 97, 053512 (2005), thin HVPE film, 1.064 um'))

GALLIUM_NITRIDE = Material(
    name='gallium_nitride',
    optical=dict(eps_r=GALLIUM_NITRIDE_ORDINARY_INDEX.permittivity()),   # n_o = 2.3169 at 1.55 um
    # Ioffe semiconductor database (300 K); alpha: a axis (in plane), alpha_zz: c axis (solid_mechanics only)
    thermal=dict(k=130.0, rho=6150.0, cp_=490.0, alpha=5.59e-6, alpha_zz=3.17e-6),
    electrical=dict(eps_dc=8.9),
    description='Wurtzite gallium nitride at 1.55 um and room temperature, as an isotropic medium of its ordinary '
                'index (Barker and Ilegems 1973 Sellmeier formula, 0.35-10 um; transparent above the 365 nm gap): '
                'the extraordinary index (c axis) is not set (GaN is weakly birefringent; for a c-axis film set '
                'eps_zz from a measured n_e). Its table (ordinary formula values, k = 0) serves an nk_fit entry. '
                'Thermal data (k of bulk crystals; thin heteroepitaxial films are lower, alpha a axis and alpha_zz c '
                'axis) and the static eps_dc from the Ioffe semiconductor database (300 K). No elastic, piezoelectric '
                'or drift-diffusion data.',
    summary='Gallium nitride at 1550 nm: refractive index 2.317, no loss.\n\n'
            'For other wavelengths (350 nm to 10 micrometres) add a tabulated-data fit pole.',
    nk_table=GALLIUM_NITRIDE_ORDINARY_INDEX.nk_table(),
    nonlinear=GALLIUM_NITRIDE_NONLINEAR,
)
