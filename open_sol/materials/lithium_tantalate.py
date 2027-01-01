"""Library materials LITHIUM_TANTALATE_Z_CUT / _X_CUT: uniaxial congruent lithium tantalate films at 1.55 um from the
Abedin and Ito 1996 dispersion formulas (n_o, n_e), Pockels coefficients at 1.56 um, clamped permittivity, thermal and
elastic data and the absorption of an annealed film."""
from ._base import Material, NonlinearData, SecondOrderData, absorption_conductivity, decibel_per_metre
from .index_formulas import IndexFormula

# K. S. Abedin and H. Ito, "Temperature-dependent dispersion relation of ferroelectric lithium tantalate", J. Appl.
# Phys. 80, 6561 (1996): n^2 = A + B / (lambda^2 - C^2) - D lambda^2, lambda [um], congruent crystal, room temperature.
# Coefficients as quoted by the EMode material database (the paper itself not opened). Checked against the n_o / n_e
# that Casson et al. 2004 (below) list at 632.8, 980, 1330 and 1558 nm: within 3e-4 (n_o) and 8e-4 (n_e).
LITHIUM_TANTALATE_ORDINARY_COEFFICIENTS = (4.51224, 0.0847522, 0.19876, 0.0239046)        # A, B, C, D
LITHIUM_TANTALATE_EXTRAORDINARY_COEFFICIENTS = (4.52999, 0.0844313, 0.20344, 0.0237909)


def _abedin(constant, ultraviolet, resonance, infrared):
    def n_squared(wavelength):
        square = wavelength * wavelength
        return constant + ultraviolet / (square - resonance ** 2) - infrared * square
    return n_squared


LITHIUM_TANTALATE_ORDINARY_INDEX = IndexFormula(
    _abedin(*LITHIUM_TANTALATE_ORDINARY_COEFFICIENTS), 0.4, 4.0,
    'Abedin and Ito, J. Appl. Phys. 80, 6561 (1996), ordinary, congruent, room temperature')
LITHIUM_TANTALATE_EXTRAORDINARY_INDEX = IndexFormula(
    _abedin(*LITHIUM_TANTALATE_EXTRAORDINARY_COEFFICIENTS), 0.4, 4.0,
    'Abedin and Ito, J. Appl. Phys. 80, 6561 (1996), extraordinary, congruent, room temperature')

_ORDINARY_PERMITTIVITY = LITHIUM_TANTALATE_ORDINARY_INDEX.permittivity()
_EXTRAORDINARY_PERMITTIVITY = LITHIUM_TANTALATE_EXTRAORDINARY_INDEX.permittivity()

# Absorption limit of rings in a 600 nm x-cut film between silica layers, annealed at 500 C in oxygen: C. Wang et al.,
# Nature 629, 784 (2024), arXiv:2306.16492. No lower value of the bulk crystal was found.
LITHIUM_TANTALATE_FILM_LOSS = 0.4   # [dB/m]
_ABSORPTION_CONDUCTIVITY = absorption_conductivity(decibel_per_metre(LITHIUM_TANTALATE_FILM_LOSS),
                                                   _ORDINARY_PERMITTIVITY)
# Casson et al., "Electro-optic coefficients of lithium tantalate at near-infrared wavelengths" (2004), Table 2:
# unclamped, 1558 nm, +-1 %
_R13, _R33 = 6.92e-12, 27.4e-12   # [m/V]
# clamped eps^S across (a) and along (c) the optic axis: Kushibiki et al., "Accurate measurements of the acoustical
# physical constants of LiNbO3 and LiTaO3 single crystals", both +-0.4
_EPS_A, _EPS_C = 41.9, 41.8
# k, rho, cp: data sheet of a crystal supplier (Korth); expansion across and along the optic axis: supplier tables
_THERMAL = dict(k=4.6, rho=7456.4, cp_=424.0, alpha=1.61e-5)
_ALPHA_C = 4.1e-6
# Hill average (mean of Voigt and Reuss) of c11 230, c12 42, c13 79, c14 -11, c33 276, c44 95.9 GPa (Korth data sheet)
_ELASTIC = dict(youngs_modulus=2.22e11, poisson_ratio=0.204)

_INDEX_TEXT = ('n_o and n_e from the Abedin and Ito 1996 formulas of the congruent crystal (0.4-4.0 um, room '
               'temperature), within 8e-4 of the values listed by Casson et al. 2004 at 633-1558 nm: no table (an '
               'nk_fit entry would drop the extraordinary value). n_e is larger than n_o by only 0.004, the '
               'opposite sign and a twentieth of lithium niobate: an index error of 1e-3 matters where two '
               'polarisations meet. ')
_ABSORPTION_TEXT = ('sigma_e: 0.4 dB/m (0.092 1/m), the absorption limit of rings in a 600 nm film annealed in oxygen '
                    '(Wang et al., Nature 629, 784 (2024), arXiv:2306.16492; what the silica around it absorbs is in '
                    'it), the same along every axis. Waveguides lose more by scattering (5.6 dB/m in their best '
                    'device), which is not included. ')
_POCKELS_TEXT = ('measured without clamping (r^T) at 1558 nm by Casson et al. 2004 (1 %). Clamped values exist at 633 '
                 'nm: r33 30.3 against 30.5 pm/V unclamped, so clamping changes r33 by '
                 'about 1 %; r13 7 against 5.7 to 8.4 pm/V, uncertain by about 20 %. ')
_OTHER_TEXT = ('eps_dc is clamped (eps^S, as for RF and electro-optic electrodes; a free crystal has 53 across the '
               'optic axis). k, cp and the density are data of a crystal supplier, not checked against a measurement '
               '(the same sheet also gives k 8.78 W/(m K) without naming the axis); alpha is the free crystal (a film '
               'bonded to silicon follows the substrate). youngs_modulus and poisson_ratio are the isotropic average '
               'of the trigonal crystal. No dndT: measurements of thin films disagree (3e-6 and 2.5e-5 1/K). ')


def _nonlinear(optic_axis):
    """Second-order data of congruent lithium tantalate for an entry with its optic axis along `optic_axis`."""
    return NonlinearData(chi2=SecondOrderData(
        '3m', {'d22': 0.0, 'd31': 0.85e-12, 'd33': 13.8e-12}, wavelength=1.064e-6, optic_axis=optic_axis,
        uncertainty='signs not stated by the table (d31 and d33 entered with the same one); no value of d22 was '
                    'found, it stands as 0',
        reference='Shoji et al., J. Opt. Soc. Am. B 14, 2268 (1997), congruent, 1.064 um, as tabulated by Zhu et al., '
                  'Adv. Opt. Photon. 13, 242 (2021), Table 1'))


LITHIUM_TANTALATE_Z_CUT = Material(
    name='lithium_tantalate_z_cut',
    # n_o = 2.1191 in plane (E_x, E_y), n_e = 2.1233 along the optic axis z (E_z)
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_zz=_EXTRAORDINARY_PERMITTIVITY, sigma_e=_ABSORPTION_CONDUCTIVITY),
    thermal=dict(_THERMAL, alpha_zz=_ALPHA_C),   # alpha: a-axis (in plane), alpha_zz: along the optic axis z
    mechanical=dict(_ELASTIC),
    # r13, r13, r33 vs a field along the optic axis z (3D models only: 2D has no E_z)
    electrical=dict(eps_dc=_EPS_A, eps_dc_zz=_EPS_C, pockels_r13=_R13, pockels_r23=_R13, pockels_r33=_R33),
    description='Z-cut congruent lithium tantalate film at 1.55 um and room temperature, optic axis z (out of plane): '
                'eps_zz = n_e^2 is seen by E_z (em_fdtd_ez, em_fdfd_ez), eps_r = n_o^2 by E_x / E_y (em_fdtd_hz, '
                'em_fdfd_hz). An eps_r override therefore does not change E_z: set eps_zz. For an x-cut film use '
                'lithium_tantalate_x_cut. Non-dispersive: for another wavelength, a group index or frequency '
                f'conversion use lithium_tantalate_z_cut_dispersive. {_INDEX_TEXT}{_ABSORPTION_TEXT}'
                'Pockels coefficients of a field along the optic axis (electrostatics_em_pockels in 3D models, E_z): '
                'pockels_r33 = r33 (n_e, E_z of the light), '
                f'pockels_r13 = pockels_r23 = r13 (n_o), {_POCKELS_TEXT}2D models have no E_z and ignore them; a '
                'field in the plane acts through r22 and r51, not included. '
                f'{_OTHER_TEXT}alpha_zz is the expansion along the optic axis (an alpha override alone keeps it).',
    summary='Z-cut lithium tantalate film at 1550 nm: refractive index 2.123 for the electric field along z (out of '
            'the plane), 2.119 in the plane, with the small absorption of a good film.\n\n'
            "To change the out-of-plane value, edit 'Relative permittivity, z (out of plane)', not 'Relative "
            "permittivity'.\n\n"
            'Carries the electro-optic (Pockels) coefficients for a field applied along z, used in 3D models only.',
    nonlinear=_nonlinear('z'),
)

LITHIUM_TANTALATE_X_CUT = Material(
    name='lithium_tantalate_x_cut',
    # optic axis (crystal z) along model x: n_e = 2.1233 for E_x, n_o = 2.1191 for E_y and E_z
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_xx=_EXTRAORDINARY_PERMITTIVITY, sigma_e=_ABSORPTION_CONDUCTIVITY),
    thermal=dict(_THERMAL, alpha_xx=_ALPHA_C),   # alpha: a-axis (y, z), alpha_xx: along the optic axis x
    mechanical=dict(_ELASTIC),
    # r33 on the optic axis, r13 across it, for an applied field along x
    electrical=dict(eps_dc=_EPS_A, eps_dc_xx=_EPS_C, r=_R13, r_xx=_R33),
    description='X-cut congruent lithium tantalate film at 1.55 um and room temperature in top view, optic axis '
                '(crystal z) along model x: eps_xx = n_e^2 is seen by E_x (em_fdtd_hz, em_fdfd_hz, em_modes), eps_r = '
                'n_o^2 by E_y and E_z. Non-dispersive: for another wavelength, a group index or frequency '
                f'conversion use lithium_tantalate_x_cut_dispersive. {_INDEX_TEXT}{_ABSORPTION_TEXT}'
                "Pockels coefficients for an applied field along the optic axis (electrostatics_em_pockels with "
                "field_component 'x'): r_xx = r33 (n_e, E_x of the H_z "
                f'types), r = r13 on r_yy and r_zz (n_o), {_POCKELS_TEXT}A field along y or z acts through r22 and '
                "r51, not included (keep field_component 'x', in 3D models too). "
                f'{_OTHER_TEXT}alpha_xx is the expansion along the optic axis (an alpha override alone keeps it).',
    summary='X-cut lithium tantalate film at 1550 nm, optic axis along x: refractive index 2.123 for the electric '
            'field along x, 2.119 along y and z, with the small absorption of a good film.\n\n'
            'Carries the electro-optic (Pockels) coefficients for a field applied along x, as between electrodes on '
            'either side of a waveguide running along y.',
    nonlinear=_nonlinear('x'),
)
