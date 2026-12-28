"""Library material SAPPHIRE_Z_CUT: c-plane sapphire (alpha-Al2O3, uniaxial, optic axis along z) at 1.55 um from
the Malitson and Dodge 1972 Sellmeier formulas (n_o, n_e), with thermal and DC data."""
from ._base import Material, absorption_conductivity, quality_factor_absorption
from .index_formulas import IndexFormula, sellmeier

# I. H. Malitson and M. J. Dodge, "Refractive index and birefringence of synthetic sapphire", J. Opt. Soc. Am. 62,
# 1405 (1972): B and the resonance wavelengths [um] (C = wavelength^2) of the ordinary and extraordinary rays, 20 C
SAPPHIRE_ORDINARY_INDEX = IndexFormula(
    sellmeier(1.0, ((1.4313493, 0.0726631 ** 2), (0.65054713, 0.1193242 ** 2), (5.3414021, 18.028251 ** 2))),
    0.2, 5.0, 'Malitson and Dodge, J. Opt. Soc. Am. 62, 1405 (1972), ordinary, 20 C')
SAPPHIRE_EXTRAORDINARY_INDEX = IndexFormula(
    sellmeier(1.0, ((1.5039759, 0.0740288 ** 2), (0.55069141, 0.1216529 ** 2), (6.5927379, 20.072248 ** 2))),
    0.2, 5.0, 'Malitson and Dodge, J. Opt. Soc. Am. 62, 1405 (1972), extraordinary, 20 C')

# Q at 1.55 um that coupled resonators of the polished crystal exceed, so the absorption is at most this:
# arXiv:1404.0426 (2014)
SAPPHIRE_Q = 1.0e9
_ORDINARY_PERMITTIVITY = SAPPHIRE_ORDINARY_INDEX.permittivity()

SAPPHIRE_Z_CUT = Material(
    name='sapphire_z_cut',
    # n_o = 1.7462 in plane (E_x, E_y), n_e = 1.7384 along the optic (c) axis z (E_z)
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_zz=SAPPHIRE_EXTRAORDINARY_INDEX.permittivity(),
                 sigma_e=absorption_conductivity(
                     quality_factor_absorption(SAPPHIRE_Q, _ORDINARY_PERMITTIVITY, 1.55e-6), _ORDINARY_PERMITTIVITY)),
    # rho: crystal density; cp: NIST-JANAF 79.0 J/(mol K) at 298 K; k and alpha: typical values (see description)
    thermal=dict(k=35.0, rho=3980.0, cp_=775.0, alpha=5.0e-6),
    # low-frequency permittivity across (eps_dc) and along (eps_dc_zz) the c axis
    electrical=dict(eps_dc=9.4, eps_dc_zz=11.6),
    description='C-plane sapphire (single-crystal alpha-Al2O3, the usual wafer cut) at 1.55 um and 20 C, optic (c) '
                'axis z (out of plane): eps_zz = n_e^2 is seen by E_z (em_fdtd_ez, em_fdfd_ez), eps_r = n_o^2 by E_x '
                '/ E_y; an eps_r override therefore does not change E_z (set eps_zz). Transparent 0.2-5 um; '
                'sigma_e: at most 7.1e-3 1/m at 1.55 um, the loss of polished resonators of bulk crystal (Q above 1e9, '
                'arXiv:1404.0426), the same along every axis. n_o and n_e from the Malitson and Dodge 1972 Sellmeier '
                'formulas (0.2-5.0 um; n_o 1.7681, n_e '
                '1.7600 at 589.3 nm): no table (an nk_fit entry would drop eps_zz); at another wavelength set eps_r / '
                'eps_zz from materials.sapphire.SAPPHIRE_ORDINARY_INDEX / _EXTRAORDINARY_INDEX .permittivity(lambda). '
                'eps_dc (across) and eps_dc_zz (along the c axis) are low-frequency (microwave) values. Thermal: k '
                'is a typical room-temperature value (sources give 25-46 W/(m K) by axis and purity), alpha a typical '
                'one (4.5-5.6e-6 1/K by axis and temperature), both isotropic here. No elastic data (strongly '
                'anisotropic: set youngs_modulus / poisson_ratio for your direction). No dndT.',
    summary='C-plane sapphire wafer at 1550 nm: refractive index 1.746 for the electric field in the plane, 1.738 '
            'along z (out of the plane), with the tiny loss of polished crystals.\n\n'
            "To change the out-of-plane value, edit 'Relative permittivity, z (out of plane)', not 'Relative "
            "permittivity'.",
)
