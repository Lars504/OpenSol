"""Library materials RUTILE_Z_CUT (rutile TiO2 crystal, uniaxial, optic axis along z, at 1.55 um from the DeVore 1951
dispersion formulas n_o, n_e, with DC data) and RUTILE_EXTRAORDINARY_350NM (absorbing rutile for light polarised along
the optic axis, SOPRA n, k table 180-370 nm)."""
from ._base import Material
from .index_formulas import IndexFormula
from .nk_data import RUTILE_EXTRAORDINARY_SOPRA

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
                'birefringent (n_e - n_o about 0.26), lossless. n_o and n_e from the DeVore 1951 formulas, measured '
                '0.43-1.53 um and used here to 1.55 um (n_o 2.613, n_e 2.909 at 589 nm): no table (an nk_fit entry '
                'would drop eps_zz); at another wavelength set eps_r / eps_zz from '
                'materials.rutile.RUTILE_ORDINARY_INDEX / _EXTRAORDINARY_INDEX .permittivity(lambda). Thin titania '
                'films (sputtered, evaporated, ALD) are amorphous or anatase with a lower, process-dependent index '
                '(about 2.2-2.4 at 1.55 um): this entry is the crystal, not a film; set eps_r for a film. eps_dc '
                '(across) and eps_dc_zz (along the c axis) are static values. No thermal or elastic data. Absorbing '
                'ultraviolet data: library rutile_extraordinary_350nm.',
    summary='Rutile titanium dioxide crystal at 1550 nm, strongly birefringent: refractive index 2.453 for the '
            'electric field in the plane, 2.709 along z (out of the plane), no loss.\n\n'
            'Titania thin films have a lower index that depends on how they are made: set their permittivity '
            'yourself.',
)

RUTILE_ULTRAVIOLET_WAVELENGTH = 350e-9   # [m]: the wavelength of the absorbing entry's optical dict

RUTILE_EXTRAORDINARY_350NM = Material(
    name='rutile_extraordinary_350nm',
    optical=RUTILE_EXTRAORDINARY_SOPRA.optical_at(RUTILE_ULTRAVIOLET_WAVELENGTH),   # n = 4.477, k = 0.651
    description='Rutile (TiO2 crystal) above its 3.0 eV gap, absorbing, for the electric field ALONG the optic (c) '
                'axis only: optical data at 350 nm. An isotropic entry holding the extraordinary n, k: use it only '
                'where the whole field is polarised along c (E_z with c along z); the ordinary absorption is not held '
                'here. UNVERIFIED: eps_r and sigma_e (exact at 350 nm only) come from the SOPRA database file TIO2, '
                'which names neither its measurement, the phase nor the polarisation; rutile, extraordinary ray is '
                'inferred from its transparent index, which agrees with the DeVore 1951 n_e to about 0.1 %. Check it '
                'against Jellison et al., Surf. Sci. Spectra 31, 026001 (2024) (both rays, 200-850 nm) before relying '
                'on its digits. The table (180-370 nm, 10 nm steps) serves an nk_fit entry and refuses longer '
                'wavelengths: the source sets k = 0 from 380 nm although rutile absorbs up to about 410 nm. No '
                'thermal, elastic or DC data.',
    summary='Rutile titanium dioxide for ultraviolet light, which it absorbs, with its optical values at 350 nm. Only '
            'for light polarised along the optic axis of the crystal; the source of the data is not fully '
            'documented.\n\n'
            'For other wavelengths (180 to 370 nm) add a tabulated-data fit pole. Where rutile is transparent use '
            'rutile_z_cut.',
    nk_table=RUTILE_EXTRAORDINARY_SOPRA,
)
