"""Library material ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM: ZnGeP2 (class -42m), optic axis along z, at 4 um from the Zelmon
2001 Sellmeier formulas (n_o, n_e), with its second-order coefficients; optical data only."""
from ._base import Material, NonlinearData, SecondOrderData
from .index_formulas import IndexFormula, sellmeier

ZINC_GERMANIUM_PHOSPHIDE_WAVELENGTH = 4.0e-6   # [m]: wavelength of the optical dict (the formulas start at 2 um)

# D. E. Zelmon, E. A. Hanning and P. G. Schunemann, "Refractive-index measurements and Sellmeier coefficients for zinc
# germanium phosphide from 2 to 9 um", J. Opt. Soc. Am. B 18, 1307 (2001), 21-22 C; coefficients as quoted by
# refractiveindex.info
ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_TERMS = (8.0409, ((1.68625, 0.40824), (1.2880, 611.05)))   # arguments of sellmeier
ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_TERMS = (8.0929, ((1.8649, 0.41468), (0.84052, 452.05)))
ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_INDEX = IndexFormula(
    sellmeier(*ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_TERMS), 2.0, 9.0,
    'Zelmon et al., J. Opt. Soc. Am. B 18, 1307 (2001), ordinary, 21-22 C')
ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_INDEX = IndexFormula(
    sellmeier(*ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_TERMS), 2.0, 9.0,
    'Zelmon et al., J. Opt. Soc. Am. B 18, 1307 (2001), extraordinary, 21-22 C')

ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM = Material(
    name='zinc_germanium_phosphide_z_cut_4um',
    # n_o = 3.1204 in plane (E_x, E_y), n_e = 3.1586 along the optic axis z (E_z)
    optical=dict(eps_r=ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_INDEX.permittivity(ZINC_GERMANIUM_PHOSPHIDE_WAVELENGTH),
                 eps_zz=ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_INDEX.permittivity(
                     ZINC_GERMANIUM_PHOSPHIDE_WAVELENGTH)),
    description='Zinc germanium phosphide (ZnGeP2, ZGP) at 4 um and room temperature, optic axis along z: eps_zz = '
                'n_e^2 is seen by E_z, eps_r = n_o^2 by E_x / E_y. No measured absorption was found (set sigma_e for '
                'your sample); real crystals absorb noticeably below '
                'about 2 um (defects) and above about 8 um (multi-phonon): set sigma_e there. n_o and n_e from the '
                'Zelmon et al. 2001 formulas (2-9 um; coefficients as quoted by refractiveindex.info). Non-dispersive: '
                'for another wavelength, a group index or frequency conversion use '
                'zinc_germanium_phosphide_z_cut_dispersive. No table (an nk_fit entry would drop eps_zz). Optical '
                'data only.',
    summary='Zinc germanium phosphide crystal for the mid infrared, at 4 micrometres, with its crystal axis along z: '
            'refractive index 3.120 for the electric field in the plane, 3.159 along z, its absorption not known '
            'here.\n\n'
            'Carries its large second-order coefficient for frequency conversion.',
    # d14 = d36 by Kleinman symmetry
    nonlinear=NonlinearData(chi2=SecondOrderData(
        '-42m', {'d14': 75.0e-12, 'd36': 75.0e-12}, wavelength=9.6e-6, optic_axis='z',
        uncertainty='+- 8e-12 m/V; early literature gives 111e-12',
        reference="d36: handbook value (Nikogosyan, 'Nonlinear Optical Crystals', 2005) and crystal suppliers, "
                  '9.6 um')),
)
