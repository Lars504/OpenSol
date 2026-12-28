"""Library material RUTILE_Z_CUT: rutile titanium dioxide (TiO2 crystal, uniaxial, optic axis along z) at 1.55 um from
the DeVore 1951 dispersion formulas (n_o, n_e), with DC data."""
from ._base import Material
from .index_formulas import IndexFormula

# J. R. DeVore, "Refractive indices of rutile and sphalerite", J. Opt. Soc. Am. 41, 416 (1951): n^2 = A + B /
# (lambda^2 - C), lambda [um], room temperature. Measured 0.43-1.53 um; the range is taken to 1.55 um here so the
# library holds its 1.55 um values (a 20 nm extension of a smooth one-oscillator formula).
RUTILE_ORDINARY_INDEX = IndexFormula(
    lambda wavelength: 5.913 + 0.2441 / (wavelength * wavelength - 0.0803), 0.43, 1.55,
    'DeVore, J. Opt. Soc. Am. 41, 416 (1951), ordinary, room temperature')
RUTILE_EXTRAORDINARY_INDEX = IndexFormula(
    lambda wavelength: 7.197 + 0.3322 / (wavelength * wavelength - 0.0843), 0.43, 1.55,
    'DeVore, J. Opt. Soc. Am. 41, 416 (1951), extraordinary, room temperature')

RUTILE_Z_CUT = Material(
    name='rutile_z_cut',
    # n_o = 2.4532 in plane (E_x, E_y), n_e = 2.7093 along the optic (c) axis z (E_z)
    optical=dict(eps_r=RUTILE_ORDINARY_INDEX.permittivity(), eps_zz=RUTILE_EXTRAORDINARY_INDEX.permittivity()),
    # static permittivity across (eps_dc) and along (eps_dc_zz) the c axis
    electrical=dict(eps_dc=86.0, eps_dc_zz=170.0),
    description='Rutile (single-crystal TiO2), c (optic) axis z (out of plane), at 1.55 um and room temperature: '
                'eps_zz = n_e^2 is seen by E_z (em_fdtd_ez, em_fdfd_ez), eps_r = n_o^2 by E_x / E_y. Strongly '
                'birefringent (n_e - n_o about 0.26); no measured absorption was found (set sigma_e for your sample). '
                'n_o and n_e from the DeVore 1951 formulas, measured '
                '0.43-1.53 um and used here to 1.55 um (n_o 2.613, n_e 2.909 at 589 nm): no table (an nk_fit entry '
                'would drop eps_zz); at another wavelength set eps_r / eps_zz from '
                'materials.rutile.RUTILE_ORDINARY_INDEX / _EXTRAORDINARY_INDEX .permittivity(lambda). Thin titania '
                'films (sputtered, evaporated, ALD) are amorphous or anatase with a lower, process-dependent index '
                '(about 2.2-2.4 at 1.55 um): this entry is the crystal, not a film; set eps_r for a film. eps_dc '
                '(across) and eps_dc_zz (along the c axis) are static values. No thermal or elastic data.',
    summary='Rutile titanium dioxide crystal at 1550 nm, strongly birefringent: refractive index 2.453 for the '
            'electric field in the plane, 2.709 along z (out of the plane), its absorption not known here.\n\n'
            'Titania thin films have a lower index that depends on how they are made: set their permittivity '
            'yourself.',
)
