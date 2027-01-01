"""Library materials LITHIUM_NIOBATE_Z_CUT / _X_CUT: uniaxial lithium niobate films at 1.55 um (n_o / n_e along the
optic axis), thermal, elastic and DC data, clamped Pockels coefficients (z cut: for a field along z, 3D models)
and the absorption of the bulk crystal; _X_CUT_ANNEALED and _X_CUT_AS_SLICED: the x cut with that of thin films;
_Z_CUT_CROSS_SECTION: the z cut with its optic axis along y, for cross-sections; *_775NM: the cuts at 775 nm;
LITHIUM_NIOBATE_ORDINARY_INDEX / _EXTRAORDINARY_INDEX: the Zelmon 1997 dispersion formulas."""
from dataclasses import replace

from ._base import (Material, NonlinearData, SecondOrderData, absorption_conductivity, decibel_per_metre,
                    quality_factor_absorption, variant)
from .index_formulas import IndexFormula, sellmeier, sellmeier_text


def _nonlinear(optic_axis):
    """Second-order data of congruent lithium niobate for an entry with its optic axis along `optic_axis`."""
    return NonlinearData(chi2=SecondOrderData(
        '3m', {'d22': 2.1e-12, 'd31': -4.6e-12, 'd33': -25.2e-12}, wavelength=1.064e-6, optic_axis=optic_axis,
        uncertainty='d33 about 10 % (older tables: -27e-12 to -34e-12 m/V); for SHG of 1.313 um the same source gives '
                    'the magnitudes d33 19.5e-12 and d31 3.2e-12 m/V, and d33 is lower still at 1.55 um',
        reference='d31, d33: Shoji et al., J. Opt. Soc. Am. B 14, 2268 (1997), congruent, 1.064 um; d22 and the signs '
                  "(d22 opposite to d31 and d33): handbook values (Nikogosyan, 'Nonlinear Optical Crystals', 2005)"))


# Intrinsic Q near 1.55 um of a polished disk of bulk congruent crystal, so the absorption is at most this:
# arXiv:1707.02028 (2017). Shams-Ansari et al. (below) put bulk congruent crystal at about 0.2 dB/m too.
LITHIUM_NIOBATE_BULK_Q = 1.7e8
_ORDINARY_PERMITTIVITY = 4.889
_BULK_ABSORPTION_CONDUCTIVITY = absorption_conductivity(
    quality_factor_absorption(LITHIUM_NIOBATE_BULK_Q, _ORDINARY_PERMITTIVITY, 1.55e-6), _ORDINARY_PERMITTIVITY)
_BULK_ABSORPTION_TEXT = ('sigma_e: at most 0.053 1/m (0.23 dB/m) at 1.55 um, the loss of a polished disk of bulk '
                         'congruent crystal (Q 1.7e8, arXiv:1707.02028), the same along every axis (from n_o; 3 % '
                         'more loss for n_e). ')

# D. E. Zelmon, D. L. Small and D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium
# niobate and 5 mol. % magnesium oxide-doped lithium niobate", J. Opt. Soc. Am. B 14, 3319 (1997), Table 1 (congruent),
# 0.4-5.0 um, 21 C; form, range and temperature as given by refractiveindex.info. An erratum exists (J. Opt. Soc. Am. B
# 43, 2788 (2026)) that was not opened: unverified whether it changes Table 1. The formulas lie within 8e-4 of the
# independent Edwards and Lawrence indices at 0.852, 1.064 and 1.313 um (_INDEX_REFERENCES of selftests_material_fit).
# The MgO-doped crystal (Table 2) is not entered: the paper prints its n_o and n_e interchanged.
_ORDINARY_TERMS = ((2.6734, 0.01764), (1.2290, 0.05914), (12.614, 474.60))
_EXTRAORDINARY_TERMS = ((2.9804, 0.02047), (0.5981, 0.0666), (8.9543, 416.08))
LITHIUM_NIOBATE_ORDINARY_INDEX = IndexFormula(
    sellmeier(1.0, _ORDINARY_TERMS), 0.4, 5.0,
    'Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997), ordinary, congruent, 21 C')
LITHIUM_NIOBATE_EXTRAORDINARY_INDEX = IndexFormula(
    sellmeier(1.0, _EXTRAORDINARY_TERMS), 0.4, 5.0,
    'Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997), extraordinary, congruent, 21 C')
LITHIUM_NIOBATE_HARMONIC_WAVELENGTH = 0.775e-6   # [m]: wavelength of the *_775nm optical dicts

LITHIUM_NIOBATE_Z_CUT = Material(
    name='lithium_niobate_z_cut',
    # n_o = 2.211 in plane (E_x, E_y), n_e = 2.138 along the optic axis z (E_z)
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_zz=4.571, sigma_e=_BULK_ABSORPTION_CONDUCTIVITY),
    # alpha: a-axis (in plane), alpha_zz: c-axis along the optic axis z (solid_mechanics only)
    thermal=dict(k=4.6, rho=4640.0, cp_=628.0, dndT_xx=3.0e-6, dndT_yy=3.0e-6, dndT_zz=3.3e-5, alpha=1.5e-5,
                 alpha_zz=7.5e-6),
    mechanical=dict(youngs_modulus=1.7e11, poisson_ratio=0.25),   # rough isotropic estimate of the trigonal crystal
    # clamped eps_a^S (in plane for a z-cut film; unclamped eps_a^T ~85), eps_c^S = 28 along the optic axis z (read by
    # the types that see E_z: 3D, xz cross-sections)
    # clamped r13^S, r13^S, r33^S [m/V] vs a field along the optic axis z (3D models only: 2D has no E_z)
    electrical=dict(eps_dc=43.0, eps_dc_zz=28.0, pockels_r13=8.6e-12, pockels_r23=8.6e-12, pockels_r33=30.8e-12),
    description='Z-cut lithium niobate film at 1.55 um and room temperature, optic axis z (out of plane): eps_zz = '
                'n_e^2 (n_e = 2.138) is seen by E_z (em_fdtd_ez, em_fdfd_ez), and the isotropic xy plane has eps_r = '
                'n_o^2 (n_o = 2.211), seen by E_x / E_y (em_fdtd_hz, em_fdfd_hz). An eps_r override therefore does '
                f'not change E_z: set eps_zz. {_BULK_ABSORPTION_TEXT}Films sliced from the crystal absorb more until '
                'annealed (values at lithium_niobate_x_cut_as_sliced). Non-dispersive. dndT_zz is dn_e/dT, dndT_xx = '
                'dndT_yy '
                'dn_o/dT (approximate). For an x-cut film (optic axis along x) use lithium_niobate_x_cut, for the '
                'cross-section of a z-cut waveguide (em_modes: film normal and optic axis along y) '
                'lithium_niobate_z_cut_cross_section, at 775 nm lithium_niobate_z_cut_775nm. k and '
                'alpha are a-axis values, alpha_zz the c-axis expansion (solid_mechanics only); '
                'alpha is the free crystal (a film bonded to Si follows the substrate: set alpha and alpha_zz to '
                '2.6e-6; an alpha override alone keeps the library alpha_zz). eps_dc = '
                'eps_a, the in-plane z-cut permittivity, and eps_dc_zz = eps_c along the optic axis, both clamped '
                '(eps^S, valid above the acoustic resonances, as for RF / electro-optic electrodes; the unclamped DC '
                'eps_a of a free crystal is ~85: override eps_dc for that case; an eps_dc override alone keeps the '
                'library eps_dc_zz). Pockels coefficients of a field along the optic axis '
                '(electrostatics_em_pockels in 3D models, E_z): pockels_r33 = r33 (n_e, E_z of the light), '
                'pockels_r13 = pockels_r23 = r13 (n_o), clamped (r^S); 2D models have no E_z and ignore them. Not '
                'included: an in-plane applied field acts through r22 (opposite signs on n_xx and n_yy) and r51, '
                'which '
                'depend on how the crystal X axis lies in the plane; a crystal entry carries them.',
    summary='Z-cut lithium niobate film at 1550 nm: refractive index 2.138 for the electric field along z (out of '
            'the plane), 2.211 in the plane, with the small absorption of the bulk crystal.\n\n'
            "To change the out-of-plane value, edit 'Relative permittivity, z (out of plane)', not 'Relative "
            "permittivity'.\n\n"
            'Carries the electro-optic (Pockels) coefficients for a field applied along z, used in 3D models only.',
    nonlinear=_nonlinear('z'),
)

LITHIUM_NIOBATE_X_CUT = Material(
    name='lithium_niobate_x_cut',
    # optic axis (crystal z) along model x: n_e = 2.138 for E_x, n_o = 2.211 for E_y and E_z
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_xx=4.571, sigma_e=_BULK_ABSORPTION_CONDUCTIVITY),
    # alpha: a-axis (y, z), alpha_xx: c-axis along the optic axis x
    thermal=dict(k=4.6, rho=4640.0, cp_=628.0, dndT_xx=3.3e-5, dndT_yy=3.0e-6, dndT_zz=3.0e-6, alpha=1.5e-5,
                 alpha_xx=7.5e-6),
    mechanical=dict(youngs_modulus=1.7e11, poisson_ratio=0.25),   # rough isotropic estimate of the trigonal crystal
    # clamped eps_c along the optic axis, eps_a across it; clamped Pockels r33^S on the optic axis, r13^S across it
    # [m/V] (the crystal_tensors values, consistent with the clamped eps; unclamped r^T: r13 10, r33 32.2 pm/V)
    electrical=dict(eps_dc=43.0, eps_dc_xx=28.0, r=8.6e-12, r_xx=30.8e-12),
    description='X-cut lithium niobate film at 1.55 um and room temperature in top view, optic axis (crystal z) along '
                'model x: eps_xx = n_e^2 is seen by E_x (em_fdtd_hz, em_fdfd_hz, em_modes), eps_r = n_o^2 by E_y '
                f'and E_z. {_BULK_ABSORPTION_TEXT}Thin films: lithium_niobate_x_cut_annealed and _as_sliced hold '
                'their measured absorption. Non-dispersive: at 775 nm use lithium_niobate_x_cut_775nm. dndT_xx is '
                'dn_e/dT, dndT_yy = dndT_zz dn_o/dT '
                '(approximate); k and alpha are a-axis values, alpha_xx the c-axis expansion along x, both the free '
                'crystal (a film bonded to Si follows the substrate: set alpha and alpha_xx; an alpha override alone '
                'keeps the library alpha_xx). eps_dc_xx = eps_c and eps_dc = eps_a are clamped values (eps^S, as for '
                'RF / '
                'electro-optic electrodes). Pockels coefficients for an applied field along the optic axis '
                "(electrostatics_em_pockels with field_component 'x'): r_xx = r33 (n_e, E_x of the H_z types), r = "
                'r13 on r_yy and r_zz (n_o), both clamped (r^S, consistent with the clamped eps_dc; the unclamped '
                'r13 / r33 of a free crystal at low frequency are 10 / 32.2 pm/V). An applied field along y or z '
                'acts through r22 / r51 terms, not included '
                "(keep field_component 'x', in 3D models too).",
    summary='X-cut lithium niobate film at 1550 nm, optic axis along x: refractive index 2.138 for the electric field '
            'along x, 2.211 along y and z, with the small absorption of the bulk crystal.\n\n'
            'Carries the electro-optic (Pockels) coefficients for a field applied along x, as between electrodes on '
            'either side of a waveguide running along y.',
    nonlinear=_nonlinear('x'),
)

# Absorption of 600 nm x-cut ion-sliced films [dB/m] near 1550 nm: A. Shams-Ansari et al., APL Photonics 7 (2022),
# arXiv:2203.17133, photothermal measurement (no scattering)
_ABSORPTION_SOURCE = ('of Shams-Ansari et al., APL Photonics 7 (2022), arXiv:2203.17133, measured by heating in '
                      'waveguide rings (no scattering; what the cladding absorbs is in it). ')
_ABSORPTION_RANGE = (' sigma_e is the same along every axis (from n_o; 3 % more loss for n_e) and gives the same '
                     'absorption at every wavelength: use it near 1.55 um.')

LITHIUM_NIOBATE_X_CUT_ANNEALED = variant(
    LITHIUM_NIOBATE_X_CUT, 'lithium_niobate_x_cut_annealed', 'annealed in oxygen, absorbs 0.2 dB/m',
    description='X-cut lithium niobate film (ion-sliced) annealed 2 h at 520 C in oxygen: differs from '
                'lithium_niobate_x_cut only by sigma_e, the absorption of about 0.2 dB/m (0.046 1/m) at 1.55 um '
                f'{_ABSORPTION_SOURCE}The authors put bulk congruent crystal at about the same value. One film, no '
                f'uncertainty stated.{_ABSORPTION_RANGE} FDTD at single precision cannot hold so '
                'small a loss: use a resonance or frequency-domain solve where it counts.',
    summary='X-cut lithium niobate film after an anneal in oxygen, which heals the damage of the film transfer: as '
            'Lithium niobate x cut, with its absorption at 1550 nm (0.2 decibel per metre).',
    optical=dict(sigma_e=absorption_conductivity(decibel_per_metre(0.2), LITHIUM_NIOBATE_X_CUT.optical['eps_r'])),
)

LITHIUM_NIOBATE_X_CUT_AS_SLICED = variant(
    LITHIUM_NIOBATE_X_CUT, 'lithium_niobate_x_cut_as_sliced', 'bonded film, not annealed, absorbs 1.5 dB/m',
    description='X-cut lithium niobate film as delivered on its wafer (ion-sliced), without an anneal after the '
                'etch: differs from lithium_niobate_x_cut only by sigma_e, the absorption of about 1.5 dB/m (0.35 '
                '1/m) '
                f'at 1.55 um {_ABSORPTION_SOURCE}An oxygen anneal brings it down to '
                f'lithium_niobate_x_cut_annealed.{_ABSORPTION_RANGE}',
    summary='X-cut lithium niobate film as bought, still with the damage of the film transfer: as Lithium niobate x '
            'cut, with its absorption at 1550 nm (1.5 decibel per metre). An anneal in oxygen lowers it sevenfold.',
    optical=dict(sigma_e=absorption_conductivity(decibel_per_metre(1.5), LITHIUM_NIOBATE_X_CUT.optical['eps_r'])),
)

# ---- the z cut in a cross-section, and both cuts at the second harmonic of 1.55 um ----
# Absorption of undoped congruent bulk crystal at its local minimum near 820 nm, "around 4e-4 1/cm": M. Leidinger et
# al., Opt. Express 23, 21690 (2015). No number is stated at 775 nm (plotted only), none for films.
LITHIUM_NIOBATE_820NM_ABSORPTION = 0.04   # [1/m]
_ABSORPTION_WAVELENGTH_820NM = 0.82e-6    # [m]

# Pyroelectric coefficient along +Z at constant stress (free crystal), dP_s/dT < 0: measured value of Lang as tabulated
# by arXiv:1011.4335, Table III (its primary, constant-strain part: -9.58e-5). The original was not opened.
LITHIUM_NIOBATE_PYROELECTRIC = -8.3e-5    # [C/(m^2 K)]

_FORMULA_TEXT = (
    'n_o and n_e from the Zelmon et al. 1997 formulas of the congruent crystal (0.4-5.0 um, 21 C; within 8e-4 of '
    'independent indices at 0.85-1.31 um; an erratum of 2026 was not opened). No table (an nk_fit entry would drop '
    'the '
    'extraordinary value). At another wavelength, with a parameter lam_um in um: n_o^2 = '
    f'{sellmeier_text(1.0, _ORDINARY_TERMS)}, n_e^2 = {sellmeier_text(1.0, _EXTRAORDINARY_TERMS)}. Crystal doped '
    'with '
    '5 % MgO has an n_e lower by about 0.009: not in the library. ')
_ONE_WAVELENGTH_TEXT = (
    'The values hold at one wavelength: shg_overlap of em_modes solves pump and harmonic with the same material, so '
    'its phase mismatch and poling period are wrong with any lithium niobate entry. Solve 1.55 um and 775 nm as two '
    'runs with their own entries and take the mismatch from the two n_eff. ')
_PHOTOREFRACTIVE_TEXT = (
    'Not included, because no solver reads them and no value was found at 775 or 1550 nm: the photovoltaic current '
    'and '
    'the photoconductivity, which make a lit film charge up and shift its index. What was measured: a '
    'photoconductivity per intensity of 8.6e-19 m/(ohm W) (+- 1.4e-19) in undoped congruent bulk crystal at '
    '514 nm (Bazzan et al., Crystals 10, 461 (2020)), and a decay with four time constants from 21 ms to 6.8 s '
    '(pump at 771 nm) and 26 ms to '
    '28 s (1549 nm) in a 400 nm z-cut film (Jiang et al., Opt. Lett. 42, 3267 (2017)); another film took hours '
    '(arXiv:2409.12354). They change by orders of magnitude with iron content and film process: measure your own. ')

LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION = Material(
    name='lithium_niobate_z_cut_cross_section',
    variant_of='lithium_niobate_z_cut', variant='optic axis along y, for a waveguide cross-section',
    # n_e along the optic axis y (the film normal), n_o along x and along the guide z
    optical=dict(eps_r=LITHIUM_NIOBATE_ORDINARY_INDEX.permittivity(),
                 eps_yy=LITHIUM_NIOBATE_EXTRAORDINARY_INDEX.permittivity(), sigma_e=_BULK_ABSORPTION_CONDUCTIVITY),
    thermal=dict(k=4.6, rho=4640.0, cp_=628.0, dndT_xx=3.0e-6, dndT_yy=3.3e-5, dndT_zz=3.0e-6, alpha=1.5e-5,
                 alpha_yy=7.5e-6),
    mechanical=dict(youngs_modulus=1.7e11, poisson_ratio=0.25),   # rough isotropic estimate of the trigonal crystal
    # clamped; the Pockels column of a field along the optic axis y: r13 (xx), r33 (yy), r13 (zz)
    electrical=dict(eps_dc=43.0, eps_dc_yy=28.0, pockels_r12=8.6e-12, pockels_r22=30.8e-12, pockels_r32=8.6e-12,
                    pyroelectric_y=LITHIUM_NIOBATE_PYROELECTRIC),
    description='Z-cut lithium niobate film at 1.55 um and room temperature in a cross-section of the film: the film '
                'normal and the optic axis (crystal +Z) along model y. eps_yy = n_e^2 is seen by E_y (TM-like modes '
                'of '
                'em_modes), eps_r = n_o^2 by E_x (TE-like modes) and by E_z along the guide. Axisymmetric models '
                'with '
                'the axis along y read it the same way. Top views use lithium_niobate_z_cut, an x-cut film with its '
                f'optic axis along x lithium_niobate_x_cut. {_FORMULA_TEXT}{_ONE_WAVELENGTH_TEXT}'
                f'{_BULK_ABSORPTION_TEXT}Films absorb more until annealed (values at '
                'lithium_niobate_x_cut_as_sliced). Thermal, elastic and clamped static data are those of '
                'lithium_niobate_z_cut turned to this axis (dndT_yy is dn_e/dT, '
                'alpha_yy the c-axis expansion). Pockels coefficients as tensor entries of a field along y: '
                'pockels_r22 = r33, pockels_r12 = pockels_r32 = r13, clamped, whatever the field_component of '
                'electrostatics_em_pockels; a field along x or z acts through r22 and r51, not included. '
                'pyroelectric_y is the coefficient of a free crystal (constant stress), negative because the '
                'polarisation along +Z falls on heating; a rigidly held crystal has a 15 % larger primary one. From '
                'a '
                'table quoting Lang, no uncertainty given, original not opened. Read on element meshes with a '
                'temperature change; set it to 0 where it is not wanted. For an x-cut film set pyroelectric_x to it. '
                f'{_PHOTOREFRACTIVE_TEXT}',
    summary='Z-cut lithium niobate film at 1550 nm, drawn as the cross-section of a waveguide with the film normal '
            'along y: refractive index 2.138 for the electric field along y (vertical), 2.211 along x and along the '
            'guide, with the small absorption of the bulk crystal.\n\n'
            'Carries the electro-optic (Pockels) coefficients for a vertical applied field and the charge that '
            'heating '
            'sets free (pyroelectric).',
    nonlinear=_nonlinear('y'),
)


def _at_harmonic(parent, axis, geometry, field):
    """The entry of `parent` at LITHIUM_NIOBATE_HARMONIC_WAVELENGTH, optic axis along model `axis`: index and absorption
    of their own, no dndT (none found there) and no d coefficients (those of the library belong to longer pumps).
    geometry, field: the words of the description and the summary for the cut and for the light that sees n_e."""
    ordinary = LITHIUM_NIOBATE_ORDINARY_INDEX.permittivity(LITHIUM_NIOBATE_HARMONIC_WAVELENGTH)
    extraordinary = LITHIUM_NIOBATE_EXTRAORDINARY_INDEX.permittivity(LITHIUM_NIOBATE_HARMONIC_WAVELENGTH)
    component = f'eps_{axis}{axis}'
    pump = LITHIUM_NIOBATE_EXTRAORDINARY_INDEX.permittivity()
    pair = ('' if parent.optical[component] == pump else
            f'For a phase mismatch against 1.55 um set {component} = {pump} on {parent.name}, the value of this '
            'formula: its own n_e is 4e-4 higher. ')
    return replace(
        parent, name=f'{parent.name}_775nm', variant_of=parent.variant_of or parent.name,
        variant=f'{geometry}, at 775 nm',
        optical={'eps_r': ordinary, component: extraordinary,
                 'sigma_e': absorption_conductivity(LITHIUM_NIOBATE_820NM_ABSORPTION, ordinary)},
        thermal={key: value for key, value in parent.thermal.items() if not key.startswith('dndT')},
        nonlinear=None, absorption_wavelength=_ABSORPTION_WAVELENGTH_820NM,
        description=f'Lithium niobate film at 775 nm, the second harmonic of 1.55 um, {geometry}: {component} = n_e^2, '
                    f'eps_r = n_o^2. {_FORMULA_TEXT}{pair}{_ONE_WAVELENGTH_TEXT}sigma_e: about 0.04 1/m (0.17 dB/m), '
                    'the absorption of undoped congruent bulk crystal at its local minimum near 820 nm (Leidinger et '
                    'al., Opt. Express 23, 21690 (2015); methods differ up to twofold, polarisation not stated), the '
                    'same along every axis. No value at 775 nm and none of a film was found: films absorb more than '
                    'bulk at 1.55 um, so take this as a lower bound. No dndT (none found at this wavelength: a '
                    'thermo-optic coupling changes nothing until you set it) and no second-order coefficients (those '
                    f'of the pump stand in {parent.name}). {_PHOTOREFRACTIVE_TEXT}All other data are those of '
                    f'{parent.name}.',
        summary=f'Lithium niobate film at 775 nm, {geometry}: refractive index 2.178 for the electric field {field}, '
                '2.259 across it, with the small absorption of the bulk crystal.\n\n'
                'Use it to solve the frequency-doubled light of a 1550 nm pump, in a run of its own.')


LITHIUM_NIOBATE_X_CUT_775NM = _at_harmonic(LITHIUM_NIOBATE_X_CUT, 'x', 'optic axis along x', 'along x')
LITHIUM_NIOBATE_Z_CUT_775NM = _at_harmonic(LITHIUM_NIOBATE_Z_CUT, 'z', 'optic axis along z (out of the plane)',
                                           'along z')
LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION_775NM = _at_harmonic(
    LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION, 'y', 'optic axis along y (waveguide cross-section)', 'along y')
