"""Library material N_BK7: SCHOTT N-BK7 borosilicate crown glass at 1.55 um from the SCHOTT Sellmeier formula
(0.3-2.5 um table for nk_fit), with thermal, elastic data and the measured absorption at 1.53 um."""
from ._base import Material, absorption_conductivity, extinction_absorption
from .index_formulas import IndexFormula, sellmeier

# SCHOTT optical glass data sheet N-BK7 (catalogue Sellmeier: B1..B3, C1..C3 [um^2]), 20 C
N_BK7_INDEX = IndexFormula(
    sellmeier(1.0, ((1.03961212, 0.00600069867), (0.231792344, 0.0200179144), (1.01046945, 103.560653))),
    0.3, 2.5, 'SCHOTT N-BK7 data sheet Sellmeier, 20 C')

# Extinction k from the internal transmittance of the SCHOTT catalogue (2017) at 1.530 um, as tabulated by
# refractiveindex.info (its neighbours: 1.0e-8 at 1.060 um, 1.09e-6 at 1.970 um)
N_BK7_K, N_BK7_K_WAVELENGTH = 9.839e-8, 1.53e-6

N_BK7 = Material(
    name='n_bk7',
    optical=dict(eps_r=N_BK7_INDEX.permittivity(),   # n = 1.5007 at 1.55 um
                 sigma_e=absorption_conductivity(extinction_absorption(N_BK7_K, N_BK7_K_WAVELENGTH),
                                                 N_BK7_INDEX.permittivity())),
    absorption_wavelength=N_BK7_K_WAVELENGTH,
    # SCHOTT data sheet: thermal conductivity, density, specific heat, expansion (-30..70 C)
    thermal=dict(k=1.114, rho=2510.0, cp_=858.0, alpha=7.1e-6),
    mechanical=dict(youngs_modulus=8.2e10, poisson_ratio=0.206),
    description='SCHOTT N-BK7 optical glass (borosilicate crown) at 20 C. sigma_e: 0.81 1/m (0.8 % of the light '
                'per cm) at 1.53 um, bulk glass, from the internal transmittance of the SCHOTT catalogue as '
                'tabulated by refractiveindex.info; ten times less at 1.06 um, and more below about 0.35 um and above '
                'about 2 um. eps_r from the SCHOTT catalogue Sellmeier formula (valid 0.3-2.5 '
                'um, n_d 1.5168 at 587.6 nm); its table (formula values, 0.3-2.5 um, k = 0) serves an nk_fit entry. '
                'Thermal and elastic data of the SCHOTT data sheet. No dndT (the absolute dn/dT is about 1e-6 to 3e-6 '
                '1/K, wavelength dependent: set it from the data sheet for thermo-optic models).',
    summary='N-BK7 optical glass, the common lens and window glass: refractive index 1.501 at 1550 nm (1.517 in the '
            'visible), absorbs 0.8 per cent of the light per centimetre at 1530 nm.\n\n'
            'For other wavelengths (300 to 2500 nm) add a tabulated-data fit pole.',
    nk_table=N_BK7_INDEX.nk_table(),
)
