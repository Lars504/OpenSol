"""Library material MAGNESIUM_FLUORIDE_Z_CUT: MgF2 crystal (uniaxial, optic axis along z) at 1.55 um from the Dodge
1984 Sellmeier formulas (n_o, n_e); optical data only."""
from ._base import Material, absorption_conductivity, quality_factor_absorption
from .index_formulas import IndexFormula, sellmeier

# M. J. Dodge, "Refractive properties of magnesium fluoride", Appl. Opt. 23, 1980 (1984): B and the resonance
# wavelengths [um] (C = wavelength^2) of the ordinary and extraordinary rays, 19 C
MAGNESIUM_FLUORIDE_ORDINARY_INDEX = IndexFormula(
    sellmeier(1.0, ((0.48755108, 0.04338408 ** 2), (0.39875031, 0.09461442 ** 2), (2.3120353, 23.793604 ** 2))),
    0.2, 7.0, 'Dodge, Appl. Opt. 23, 1980 (1984), ordinary, 19 C')
MAGNESIUM_FLUORIDE_EXTRAORDINARY_INDEX = IndexFormula(
    sellmeier(1.0, ((0.41344023, 0.03684262 ** 2), (0.50497499, 0.09076162 ** 2), (2.4904862, 23.771995 ** 2))),
    0.2, 7.0, 'Dodge, Appl. Opt. 23, 1980 (1984), extraordinary, 19 C')

# Intrinsic Q near 1.55 um of a polished resonator (scattering in it, so the absorption is at most this):
# arXiv:2203.13973 (2022), Fig. 1
MAGNESIUM_FLUORIDE_Q = 8.44e9
_ORDINARY_PERMITTIVITY = MAGNESIUM_FLUORIDE_ORDINARY_INDEX.permittivity()

MAGNESIUM_FLUORIDE_Z_CUT = Material(
    name='magnesium_fluoride_z_cut',
    # n_o = 1.3705 in plane (E_x, E_y), n_e = 1.3819 along the optic axis z (E_z)
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_zz=MAGNESIUM_FLUORIDE_EXTRAORDINARY_INDEX.permittivity(),
                 sigma_e=absorption_conductivity(
                     quality_factor_absorption(MAGNESIUM_FLUORIDE_Q, _ORDINARY_PERMITTIVITY, 1.55e-6),
                     _ORDINARY_PERMITTIVITY)),
    description='Magnesium fluoride (MgF2) single crystal at 1.55 um and 19 C, optic axis z (out of plane): eps_zz = '
                'n_e^2 is seen by E_z (em_fdtd_ez, em_fdfd_ez), eps_r = n_o^2 by E_x / E_y. Transparent '
                '0.2-7 um; sigma_e: at most 6.6e-4 1/m near 1.55 um, the loss of a polished resonator of bulk crystal '
                '(Q 8.44e9, arXiv:2203.13973), the same along every axis; evaporated films lose more. n_o and n_e '
                'from the Dodge 1984 Sellmeier formulas (0.2-7.0 um; n_o 1.3777, n_e 1.3895 at '
                '589.3 nm): no table (an nk_fit entry would drop eps_zz); at another wavelength set eps_r / eps_zz '
                'from materials.magnesium_fluoride.MAGNESIUM_FLUORIDE_ORDINARY_INDEX / _EXTRAORDINARY_INDEX '
                '.permittivity(lambda). Evaporated MgF2 coating films are polycrystalline and often porous (n about '
                '1.38 in the visible, lower when porous): for an anti-reflection layer set eps_zz = eps_r or a '
                'measured film index. Optical data only (no thermal, elastic or DC data).',
    summary='Magnesium fluoride crystal at 1550 nm, the classic anti-reflection coating material: refractive index '
            '1.370 for the electric field in the plane, 1.382 along z (out of the plane), with the '
            'tiny loss of polished crystals.\n\n'
            'Holds optical data only.',
)
