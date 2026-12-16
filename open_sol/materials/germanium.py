"""Library material GERMANIUM_4UM: crystalline germanium in the mid-infrared (optical data at 4 um) from the Icenogle
1976 Sellmeier formula (2.5-12 um table for nk_fit), with thermal, elastic and drift-diffusion data."""
from ._base import Material
from .index_formulas import IndexFormula, sellmeier

# H. W. Icenogle, B. C. Platt and W. L. Wolfe, "Refractive indexes and temperature coefficients of germanium and
# silicon", Appl. Opt. 15, 2348 (1976): A, B and C [um^2], 25 C
GERMANIUM_INDEX = IndexFormula(
    sellmeier(9.28156, ((6.72880, 0.44105), (0.21307, 3870.1))), 2.5, 12.0,
    'Icenogle, Platt and Wolfe, Appl. Opt. 15, 2348 (1976), 25 C')
GERMANIUM_WAVELENGTH = 4.0e-6   # [m]: the wavelength of this entry's optical dict

GERMANIUM_4UM = Material(
    name='germanium_4um',
    optical=dict(eps_r=GERMANIUM_INDEX.permittivity(GERMANIUM_WAVELENGTH)),   # n = 4.0250 at 4 um
    # Ioffe semiconductor database (300 K); dndT: mid-IR value
    thermal=dict(k=58.0, rho=5323.0, cp_=320.0, dndT=4.0e-4, alpha=5.9e-6),
    # isotropic (Hill) average of the cubic c11, c12, c44 (about 128, 48, 67 GPa)
    mechanical=dict(youngs_modulus=1.32e11, poisson_ratio=0.21),
    # drift_diffusion: n_i at 300 K, low-doping mobilities, radiative B (Ioffe; lifetimes are device-specific: unset)
    electrical=dict(eps_dc=16.2, n_intrinsic=2.0e19, mobility_n=0.39, mobility_p=0.19,
                    radiative_recombination=6.4e-20),
    description='Undoped crystalline germanium for mid-infrared optics, optical data at 4 um (n = 4.025), NOT at '
                '1.55 um: germanium absorbs strongly at 1.55 um (direct gap about 0.8 eV) and no absorbing '
                'near-IR data are held here. eps_r from the Icenogle et al. 1976 Sellmeier formula (25 C, 2.5-12 '
                'um); its table (formula values, k = 0; free-carrier and multiphonon absorption ignored) serves an '
                'nk_fit entry and refuses fit ranges below 2.5 um. dndT is a mid-IR room-temperature value (it '
                'grows with temperature). Thermal, DC and drift-diffusion data (300 K, lightly doped mobilities, '
                'radiative recombination) from the Ioffe semiconductor database; no sigma_dc (intrinsic germanium '
                'conducts about 2 S/m at 300 K through its n_i; set sigma_dc for doped germanium). Elastic data: an '
                'isotropic average of the cubic crystal.',
    summary='Germanium for mid-infrared light, with its optical values at 4 micrometres (refractive index 4.025), '
            'not at 1550 nm, where germanium absorbs strongly.\n\n'
            'For other mid-infrared wavelengths (2.5 to 12 micrometres) add a tabulated-data fit pole.',
    nk_table=GERMANIUM_INDEX.nk_table(),
)
