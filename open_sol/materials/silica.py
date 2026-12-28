"""Library material SILICA: fused silica at 1.55 um (n = 1.444, the loss of fibre glass, non-dispersive) with thermal,
elastic, photoelastic, DC and helium film data and its Malitson 1965 formula table; its variant SILICA_THERMAL_OXIDE."""
from ..core.raman import SILICA_RAMAN_FRACTION, SILICA_RAMAN_TIMES
from ._base import (Material, NonlinearData, RamanData, StrengthData, ThirdOrderData, absorption_conductivity,
                    decibel_per_metre, variant)
from .cryogenic_solids import SILICA_GLASS_CONDUCTIVITY, SILICA_GLASS_SPECIFIC_HEAT, polynomial_text
from .index_formulas import IndexFormula, sellmeier

# I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica", J. Opt. Soc. Am. 55, 1205
# (1965): B and the resonance wavelengths [um] (C = wavelength^2), 20 C; `dispersive` builds poles from the terms
SILICA_ULTRAVIOLET_TERMS = ((0.6961663, 0.0684043 ** 2), (0.4079426, 0.1162414 ** 2))
SILICA_INFRARED_TERM = (0.8974794, 9.896161 ** 2)
SILICA_INDEX = IndexFormula(sellmeier(1.0, (*SILICA_ULTRAVIOLET_TERMS, SILICA_INFRARED_TERM)), 0.21, 3.71,
                            'Malitson, J. Opt. Soc. Am. 55, 1205 (1965), 20 C')
SILICA_NONLINEAR = NonlinearData(chi3=ThirdOrderData(
    n2=2.42e-20, tpa_beta=0.0, wavelength=1.55e-6, index=1.444,
    uncertainty='about 10-15 % between sources (Milam, Appl. Opt. 37, 546 (1998), assesses (2.74 +- 0.17)e-20 m^2/W at '
                '1.053 um); doped fibre glass differs',
    reference='Flom et al., Appl. Opt. 54, F123 (2015), 1.55 um, 97 fs Z-scan'), raman=RamanData(
    fraction=SILICA_RAMAN_FRACTION, times=SILICA_RAMAN_TIMES,
    uncertainty='published fractions run from about 0.15 to 0.25; one damped oscillator for a broad, structured '
                'spectrum: right near the 13.2 THz peak to some 10 %, too weak below about 5 THz and without the '
                'shoulder at 15 THz',
    reference='fraction: Stolen et al., J. Opt. Soc. Am. B 6, 1159 (1989); times: Blow and Wood, IEEE J. Quantum '
              'Electron. 25, 2665 (1989)'))

# Attraction of a helium-4 film to a solid: chemical potential per mass mu = -alpha_vdw / h^3 [J/kg = m^2/s^2] at film
# thickness h, so alpha_vdw [m^5/s^2]; the non-retarded law, exact for a few nm only (next paragraph). Library solids:
# Baker et al., New J. Phys. (2016), doi 10.1088/1367-2630/aa520d (arXiv:1609.07265), Table 1: silica 2.6e-24, calcium
# fluoride 2.2e-24, silicon 3.5e-24 (and MgO 2.8e-24, no library entry), which it takes from earlier work not checked
# here; for silica others use 2.65e-24 (arXiv:1506.04542). Other conventions, to convert before entering a number here:
#   per atom, gamma [K layers^3] of -k_B gamma / n^3 with n = h / a layers, a = 3.6e-10 m:
#       alpha = gamma k_B a^3 / m_4 = gamma x 1.380649e-23 x 4.6656e-29 / 6.6465e-27 = gamma x 9.69e-26 m^5/s^2
#       (silica: gamma = 26.8 K layers^3; in K Angstrom^3: alpha = gamma x 2.077e-27)
#   Hamaker constant A [J] (energy per area -A / (12 pi h^2), pressure A / (6 pi h^3)) of solid-helium-vapour:
#       alpha = |A| / (6 pi rho), rho = 145 kg/m^3 (silica: |A| = 7.1e-21 J)
# Retardation: mu = -alpha / (h^3 (1 + h / l)), l the film setting retardation_length. Negligible below 10 atomic
# layers, 3.6 nm (Donnelly and Barenghi, J. Phys. Chem. Ref. Data 27, 1217 (1998), chapter 5); Baker et al. call the
# plain law a first-order approximation up to 30 nm. With l = 23 nm the speed of third sound is 7 % lower at 5 nm, 12 %
# at 10 nm, 28 % at 30 nm. Published pairs, both numbers together or neither (never l with an alpha from elsewhere):
#   silicon 4.05e-24 (1950 K Angstrom^3), l = 23 nm: Ganshin et al., arXiv:cond-mat/0605663
#   copper 5.40e-24 (3.59e-13 erg Angstrom^3), l = 19.3 nm: arXiv:1309.0770
# No length was found for silica or calcium fluoride.
SILICA_ALPHA_VDW = 2.6e-24

# Loss of the silica glass of a telecom fibre [dB/m] at 1.55 um, scattering in the glass included, so its absorption is
# at most this: Gao et al., Nat. Commun. 13, 3323 (2022), arXiv:2111.00105 ("typically 0.2 dB/km")
SILICA_FIBRE_LOSS = 2.0e-4
SILICA_PERMITTIVITY = 2.085   # n = 1.444 at 1.55 um (Malitson 1.44402)

SILICA = Material(
    name='silica',
    optical=dict(eps_r=SILICA_PERMITTIVITY,
                 sigma_e=absorption_conductivity(decibel_per_metre(SILICA_FIBRE_LOSS), SILICA_PERMITTIVITY)),
    thermal=dict(k=1.38, rho=2200.0, cp_=746.0, dndT=1.0e-5, alpha=5.5e-7),
    mechanical=dict(youngs_modulus=7.3e10, poisson_ratio=0.17, photoelastic_p11=0.121, photoelastic_p12=0.270),
    electrical=dict(eps_dc=3.9),
    film=dict(alpha_vdw=SILICA_ALPHA_VDW),
    description='Fused silica (SiO2 glass), n = 1.444 (about 1.46 in the visible), the same at every '
                'wavelength: silica_dispersive holds the dispersion (group index, spectra, other wavelengths). '
                'sigma_e: at most 0.2 dB/km (4.6e-5 1/m) at 1.55 um, the loss of the bulk glass in telecom fibres, '
                'scattering included (arXiv:2111.00105). Films absorb far more: silica_thermal_oxide holds the '
                'measured value of a grown oxide, deposited oxide holds OH and is worse still. Its '
                'table (the Malitson 1965 Sellmeier formula, 20 C, 0.21-3.71 um, k = 0) serves an nk_fit entry. '
                'Elastic data of bulk fused silica (deposited oxide films are often softer, 60-70 GPa). '
                'alpha_vdw: helium-4 film, Baker et al. 2016. Thermal data: room temperature, wrong near 1 K. For bulk '
                'glass between 0.12 and 1.05 K type instead, with the name of the heat physics in place of heat, k = '
                f'{polynomial_text(SILICA_GLASS_CONDUCTIVITY)} W/(m K) and cp = '
                f'{polynomial_text(SILICA_GLASS_SPECIFIC_HEAT)} J/(kg K): fits printed in arXiv:2208.05660, within 6 % '
                'and 10 % of the measured points (functions in materials.cryogenic_solids).',
    summary='Fused silica glass at 1550 nm: refractive index 1.444 at every wavelength, with the tiny loss of '
            'fibre glass, an electrical insulator.\n\n'
            "For group index, spectra or other wavelengths use 'silica_dispersive', for the higher absorption of a "
            "film grown on silicon 'silica_thermal_oxide'.",
    nk_table=SILICA_INDEX.nk_table(),
    nonlinear=SILICA_NONLINEAR,
    strength=StrengthData(
        condition='plasma-deposited (PECVD) oxide film, 1 um thick, microtensile test at room temperature (mean '
                  'fracture stress)', tensile_strength=3.64e8,
        uncertainty='+- 57 MPa; thermal oxide and pristine glass surfaces are stronger, scratched bulk glass much '
                    'weaker, and moisture lowers the strength under a lasting load',
        reference='Sharpe et al. (2007), Society for Experimental Mechanics'),
)

# Absorption of wet thermal oxide [dB/m] at 1550 nm: L. Wu et al., arXiv:2303.17814 (2023), from resonator Q
THERMAL_OXIDE_ABSORPTION = 3.2e-3

SILICA_THERMAL_OXIDE = variant(
    SILICA, 'silica_thermal_oxide', 'grown on silicon and annealed, absorbs 0.0032 dB/m',
    description='Thermal oxide grown wet on silicon (8 um) and annealed 18 h at 1000 C in nitrogen: differs from '
                'silica only by sigma_e, the absorption 3.2 dB/km (7.4e-4 1/m) at 1.55 um of Wu et al., '
                'arXiv:2303.17814 (2023), 2.4 ppm (weight) of OH left. Another thermal measurement on such resonators '
                'gives 6.5 dB/km (Gao et al., Nat. Commun. 13, 3323 (2022), Table I): the factor 2 between them is '
                'laid to how the surface was cleaned. Water on the surface and OH left in deposited oxide absorb far '
                'more. The absorption limit of Q is about 8e9. sigma_e gives the same absorption at every wavelength: '
                'use it near 1.55 um (152 dB/km at the OH peak, 1385 nm). FDTD at single precision cannot hold so '
                'small a loss: use a resonance or frequency-domain solve where it counts.',
    summary='Silica grown on a silicon wafer by heating it in steam, then annealed: as Silica, with the extremely '
            'small absorption measured at 1550 nm (3.2 decibel per kilometre).\n\n'
            'Deposited oxide films and surfaces with adsorbed water absorb far more.',
    optical=dict(sigma_e=absorption_conductivity(decibel_per_metre(THERMAL_OXIDE_ABSORPTION), SILICA.optical['eps_r'])),
    nk_table=None,   # the formula table has k = 0
)
