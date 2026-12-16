"""Library material PMMA: poly(methyl methacrylate) at 1.55 um from the Szczurowski 2013 Sellmeier formula (0.4-1.62 um
table for nk_fit), with typical thermal and elastic data."""
from ._base import Material
from .index_formulas import IndexFormula, sellmeier

# M. Szczurowski, refractive index of PMMA (measured 2013, as published on refractiveindex.info): B and C [um^2],
# room temperature. Coefficients as quoted there, not checked against the original data (see the description).
PMMA_INDEX = IndexFormula(
    sellmeier(1.0, ((0.99654, 0.00787), (0.18964, 0.02191), (0.00411, 3.85727))), 0.4, 1.62,
    'Szczurowski (2013) via refractiveindex.info, room temperature')

PMMA = Material(
    name='pmma',
    optical=dict(eps_r=PMMA_INDEX.permittivity()),   # n = 1.4780 at 1.55 um
    # typical values of cast / moulded PMMA grades (see the description for their spread)
    thermal=dict(k=0.19, rho=1190.0, cp_=1420.0, dndT=-1.1e-4, alpha=7.0e-5),
    mechanical=dict(youngs_modulus=3.0e9, poisson_ratio=0.37),
    description='PMMA (acrylic glass; also the e-beam resist and polymer waveguide cladding) at 1.55 um and room '
                'temperature, lossless here (its C-H overtone absorption near 1.55 um is left out: set sigma_e where '
                'propagation loss matters). eps_r from the Szczurowski 2013 Sellmeier formula (0.4-1.62 um, n_d '
                '1.4906; coefficients as quoted by refractiveindex.info, unverified against the original data: the '
                '1.55 um value agrees with the Sultanova et al. 2009 single-term fit, Acta Phys. Pol. A 116, 585, '
                'extrapolated, within about 1e-3); its table (formula values, k = 0) serves an nk_fit entry. Thermal '
                'and elastic data are typical values of bulk grades: k 0.17-0.19 W/(m K), rho 1170-1200 kg/m^3, cp '
                '1400-1470 J/(kg K), alpha 5-9e-5 1/K, dndT -1.0 to -1.3e-4 1/K, Young modulus 2.4-3.3 GPa, Poisson '
                'ratio 0.35-0.40; spin-coated films differ.',
    summary='PMMA (acrylic) polymer at 1550 nm: refractive index 1.478, no loss.\n\n'
            'Thermal and elastic data are typical bulk values. For other wavelengths (400 to 1620 nm) add a '
            'tabulated-data fit pole.',
    nk_table=PMMA_INDEX.nk_table(),
)
