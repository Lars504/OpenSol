"""Library material ALUMINUM_NITRIDE_Z_CUT: c-axis-oriented aluminium nitride (wurtzite AlN, uniaxial, optic axis along
z) at 1.55 um from the Pastrnak and Roskovcova 1966 Sellmeier formulas (n_o, n_e), with bulk thermal and
averaged elastic data."""
from ._base import (Material, NonlinearData, SecondOrderData, ThirdOrderData, absorption_conductivity,
                    decibel_per_metre)
from .index_formulas import IndexFormula, sellmeier

# J. Pastrnak and L. Roskovcova, "Refraction index measurements on AlN single crystals", Phys. Status Solidi 14, K5
# (1966): A, B and the resonance wavelengths [um] (C = wavelength^2), room temperature. Coefficients as quoted by
# refractiveindex.info, not checked against the paper (see the description).
# constant, ((B [1], C [um^2]), ...) of n^2 = constant + sum B lambda^2 / (lambda^2 - C)
ALUMINUM_NITRIDE_ORDINARY_TERMS = (3.1399, ((1.3786, 0.1715 ** 2), (3.861, 15.03 ** 2)))
ALUMINUM_NITRIDE_EXTRAORDINARY_TERMS = (3.0729, ((1.6173, 0.1746 ** 2), (4.139, 15.03 ** 2)))
ALUMINUM_NITRIDE_ORDINARY_INDEX = IndexFormula(
    sellmeier(*ALUMINUM_NITRIDE_ORDINARY_TERMS), 0.22, 5.0,
    'Pastrnak and Roskovcova, Phys. Status Solidi 14, K5 (1966), ordinary, room temperature')
ALUMINUM_NITRIDE_EXTRAORDINARY_INDEX = IndexFormula(
    sellmeier(*ALUMINUM_NITRIDE_EXTRAORDINARY_TERMS), 0.22, 5.0,
    'Pastrnak and Roskovcova, Phys. Status Solidi 14, K5 (1966), extraordinary, room temperature')
# d15 = d31 by Kleinman symmetry; d31 = d33 / 45 of the source
ALUMINUM_NITRIDE_NONLINEAR = NonlinearData(
    chi2=SecondOrderData(
        '6mm', {'d15': 0.096e-12, 'd31': 0.096e-12, 'd33': 4.3e-12}, wavelength=1.03e-6, optic_axis='z',
        uncertainty='d33 +- 0.3e-12 m/V, d31 = d33 / (45 +- 5): magnitudes, the relative sign was not measured (d31 is '
                    '2 % of d33); deposited films differ',
        reference='Majkic et al., Phys. Status Solidi B 254 (9) (2017), bulk single crystals, 1.03 um'),
    chi3=ThirdOrderData(
        n2=2.3e-19, tpa_beta=0.0, wavelength=1.55e-6, index=2.12, uncertainty='+- 1.5e-19 m^2/W',
        reference='Jung et al., Opt. Lett. 38, 2810 (2013), from a microring comb threshold near 1.55 um'))

# Loss [dB/m] that absorption alone leaves in single-crystal film on sapphire at 1.55 um: arXiv:2601.02842 (2026)
# (24.5 dB/m at 780 nm)
ALUMINUM_NITRIDE_ABSORPTION = 4.6
_ORDINARY_PERMITTIVITY = ALUMINUM_NITRIDE_ORDINARY_INDEX.permittivity()

ALUMINUM_NITRIDE_Z_CUT = Material(
    name='aluminum_nitride_z_cut',
    # n_o = 2.1199 in plane (E_x, E_y), n_e = 2.1602 along the c axis z (E_z)
    optical=dict(eps_r=_ORDINARY_PERMITTIVITY, eps_zz=ALUMINUM_NITRIDE_EXTRAORDINARY_INDEX.permittivity(),
                 sigma_e=absorption_conductivity(decibel_per_metre(ALUMINUM_NITRIDE_ABSORPTION),
                                                 _ORDINARY_PERMITTIVITY)),
    # Ioffe semiconductor database, 300 K, single crystal; alpha: a axis (in plane), alpha_zz: c axis
    thermal=dict(k=285.0, rho=3260.0, cp_=600.0, alpha=4.15e-6, alpha_zz=5.27e-6),
    mechanical=dict(youngs_modulus=2.94e11, poisson_ratio=0.257),   # Hill average of the crystal entry's c_ij
    description='Aluminium nitride (wurtzite AlN) with its c (optic) axis along z, as sputtered or epitaxial c-axis '
                'films grow, at 1.55 um and room temperature: eps_zz = n_e^2 is seen by E_z (em_fdtd_ez, '
                'em_fdfd_ez), eps_r = n_o^2 by E_x / E_y. sigma_e: the absorption of single-crystal film on '
                'sapphire at 1.55 um, 4.6 dB/m (1.06 1/m, arXiv:2601.02842; 24.5 dB/m at 780 nm), the same along every '
                'axis; sputtered films lose more. n_o and n_e from the single-crystal Sellmeier '
                'formulas of Pastrnak and Roskovcova 1966 (0.22-5.0 um); the coefficients are as quoted by '
                'refractiveindex.info, unverified against the paper (their 1.55 um values match the n_o ~ 2.12, n_e '
                '~ 2.16 of the AlN photonics literature). Film indices depend on the deposition (sputtered films '
                'are often lower). No table (an nk_fit entry would drop eps_zz). Non-dispersive: for another '
                'wavelength, a group index or frequency conversion use aluminum_nitride_z_cut_dispersive. Thermal '
                'data: Ioffe semiconductor database, bulk single crystal at 300 K (alpha averaged over 20-800 C: near '
                'room temperature it is smaller); sputtered films conduct far less, by thickness and texture: set k '
                'for your film. Elastic data: an isotropic (Hill) average; the anisotropic elastic, piezoelectric and '
                'clamped DC tensors come '
                "from a crystal entry {'model': 'crystal', 'crystal': 'aluminum_nitride', ...} (its own notes on "
                'their provenance).',
    summary='Aluminium nitride film with its crystal axis out of the plane, at 1550 nm: refractive index 2.120 for the '
            'electric field in the plane, 2.160 along z (out of the plane), with the '
            'absorption of single-crystal films (4.6 decibel per metre).\n\n'
            'Its thermal conductivity is that of a bulk crystal: thin films conduct far less. '
            'For its piezoelectric and elastic data add the aluminium nitride crystal entry.',
    nonlinear=ALUMINUM_NITRIDE_NONLINEAR,
)
