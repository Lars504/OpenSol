"""Library materials LITHIUM_NIOBATE_Z_CUT / _X_CUT: uniaxial lithium niobate films at 1.55 um (n_o / n_e along the
optic axis), thermal, elastic and DC data, clamped Pockels coefficients (z cut: for a field along z, 3D models)
and the absorption of the bulk crystal; _X_CUT_ANNEALED and _X_CUT_AS_SLICED: the x cut with that of thin films."""
from ._base import (Material, NonlinearData, SecondOrderData, absorption_conductivity, decibel_per_metre,
                    quality_factor_absorption, variant)


def _nonlinear(optic_axis):
    """Second-order data of congruent lithium niobate for an entry with its optic axis along `optic_axis`."""
    return NonlinearData(chi2=SecondOrderData(
        '3m', {'d22': 2.1e-12, 'd31': -4.6e-12, 'd33': -25.2e-12}, wavelength=1.064e-6, optic_axis=optic_axis,
        uncertainty='d33 about 10 % (older tables: -27e-12 to -34e-12 m/V); d33 falls to about 20e-12 m/V for SHG of '
                    '1.31 um and further at 1.55 um',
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
                'dn_o/dT (approximate). For an x-cut film (optic axis along x) use lithium_niobate_x_cut. k and '
                'alpha are a-axis values, alpha_zz the c-axis expansion (solid_mechanics only); '
                'alpha is the free crystal (a film bonded to Si follows the substrate: set alpha and alpha_zz to '
                '2.6e-6; an alpha override alone keeps the library alpha_zz). eps_dc = '
                'eps_a, the in-plane z-cut permittivity, and eps_dc_zz = eps_c along the optic axis, both clamped '
                '(eps^S, valid above the acoustic resonances, as for RF / electro-optic electrodes; the unclamped DC '
                'eps_a of a free crystal is ~85: override eps_dc for that case; an eps_dc override alone keeps the '
                'library eps_dc_zz). Pockels coefficients of a field along the optic axis '
                '(electrostatics_em_pockels in 3D models, E_z): pockels_r33 = r33 (n_e, E_z of the light), '
                'pockels_r13 = pockels_r23 = r13 (n_o), clamped (r^S); 2D models have no E_z and ignore them. Not '
                'included: an in-plane applied field acts through r22 (opposite signs on n_xx and n_yy) and r51, which '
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
                'their measured absorption. Non-dispersive. dndT_xx is dn_e/dT, dndT_yy = dndT_zz dn_o/dT '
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
                'etch: differs from lithium_niobate_x_cut only by sigma_e, the absorption of about 1.5 dB/m (0.35 1/m) '
                f'at 1.55 um {_ABSORPTION_SOURCE}An oxygen anneal brings it down to '
                f'lithium_niobate_x_cut_annealed.{_ABSORPTION_RANGE}',
    summary='X-cut lithium niobate film as bought, still with the damage of the film transfer: as Lithium niobate x '
            'cut, with its absorption at 1550 nm (1.5 decibel per metre). An anneal in oxygen lowers it sevenfold.',
    optical=dict(sigma_e=absorption_conductivity(decibel_per_metre(1.5), LITHIUM_NIOBATE_X_CUT.optical['eps_r'])),
)
