"""Library material GALLIUM_ARSENIDE: GaAs at 1.55 um from the Skauli 2003 dispersion formula (0.97-17 um table for
nk_fit), with thermal, elastic and drift-diffusion data."""
from ._base import Material, NonlinearData, SecondOrderData, ThirdOrderData, absorption_conductivity
from .index_formulas import IndexFormula

# T. Skauli et al., "Improved dispersion relations for GaAs and applications to nonlinear optics", J. Appl. Phys. 94,
# 6447 (2003), at 22 C: n^2 = A + sum B_i / (C_i^-2 - lambda^-2), C_i and lambda [um] (the temperature terms of the
# paper are left out)
_SKAULI_A = 5.372514
_SKAULI_TERMS = ((27.83972, 0.4431307), (0.031764, 0.8746453), (0.00143636, 36.9166))   # (B_i, C_i [um])


def _skauli_n_squared(wavelength):
    """Skauli 2003 n^2 of GaAs at 22 C, wavelength [um]."""
    inverse_square = 1.0 / (wavelength * wavelength)
    return _SKAULI_A + sum(strength / (resonance ** -2 - inverse_square) for strength, resonance in _SKAULI_TERMS)


GALLIUM_ARSENIDE_INDEX = IndexFormula(_skauli_n_squared, 0.97, 17.0,
                                      'Skauli et al., J. Appl. Phys. 94, 6447 (2003), 22 C')
GALLIUM_ARSENIDE_NONLINEAR = NonlinearData(
    chi2=SecondOrderData(
        '-43m', {'d14': 119.0e-12}, wavelength=1.533e-6,
        uncertainty='disperses strongly near the gap: 170e-12 m/V at 1.064 um from the same source, (94 +- 10)e-12 at '
                    '4.1 um (Skauli et al., Opt. Lett. 27, 628 (2002))',
        reference='Shoji et al., J. Opt. Soc. Am. B 14, 2268 (1997), 1.533 um'),
    chi3=ThirdOrderData(
        n2=1.4e-17, tpa_beta=0.0, wavelength=2.0e-6, index=round(GALLIUM_ARSENIDE_INDEX.index(2.0e-6), 4),
        uncertainty='published n2 at 2-4 um spreads over about 0.8e-17 to 1.4e-17 m^2/W',
        reference='Ensley and Bambha, Opt. Express 27, 37940 (2019), 2.0 um, 100 fs Z-scan',
        half_gap_wavelength=1.741e-6))   # 2 h c / 1.424 eV

# Absorption [1/m] of undoped bulk wafer at 1.55 um: Khan et al., Opt. Lett. 32, 3248 (2007), 0.065 1/cm as cited by
# arXiv:2408.07076 (2024), whose polished disk (Q 1.1e6) is close to it (read there, not in the letter). An epitaxial
# disk with treated surfaces reaches Q 6e6, at most 2.3 1/m (arXiv:1605.00477).
GALLIUM_ARSENIDE_ABSORPTION = 6.5

GALLIUM_ARSENIDE = Material(
    name='gallium_arsenide',
    optical=dict(eps_r=GALLIUM_ARSENIDE_INDEX.permittivity(),   # n = 3.3702 at 1.55 um
                 sigma_e=absorption_conductivity(GALLIUM_ARSENIDE_ABSORPTION, GALLIUM_ARSENIDE_INDEX.permittivity())),
    # Ioffe semiconductor database (300 K); rho as crystal_tensors 'gallium_arsenide'
    thermal=dict(k=55.0, rho=5317.0, cp_=330.0, alpha=5.73e-6),
    # isotropic (Hill) average of the cubic c11, c12, c44 of crystal_tensors 'gallium_arsenide'
    mechanical=dict(youngs_modulus=1.16e11, poisson_ratio=0.244),
    # drift_diffusion: n_i at 300 K, low-doping mobilities, radiative B (Ioffe; lifetimes are device-specific: unset)
    electrical=dict(eps_dc=12.9, n_intrinsic=2.1e12, mobility_n=0.85, mobility_p=0.04,
                    radiative_recombination=7.2e-16, dos_conduction=4.7e23, dos_valence=9.0e24, band_gap=1.424,
                    electron_affinity=4.07, donor_ionization_energy=0.0058,   # Si
                    acceptor_ionization_energy=0.028,   # Be
                    # temperature_laws: Varshni gap (Vurgaftman et al., J. Appl. Phys. 89, 5815 (2001)); lattice-
                    # mobility exponents as tabulated in V. Palankovski, thesis, TU Wien (2000), not checked further
                    varshni_a=5.405e-4, varshni_b=204.0, mobility_n_exponent=2.2, mobility_p_exponent=0.9),
    description='Undoped gallium arsenide at 1.55 um (transparent below the 1.42 eV gap, i.e. above about '
                '0.87 um). sigma_e: 6.5 1/m (0.28 dB/cm) at 1.55 um, bulk wafer (Khan et al. 2007 as cited in '
                'arXiv:2408.07076); the best epitaxial films absorb at most a third of it (arXiv:1605.00477), small '
                'disks with bare surfaces far more. eps_r from the Skauli et al. 2003 formula (22 C, 0.97-17 um, '
                'including the far-IR '
                'lattice term); its table (formula values, k = 0) serves an nk_fit entry and refuses fit ranges '
                'below 0.97 um, where the band edge makes GaAs absorbing (no data of that here). No dndT (about '
                '2e-4 1/K near 1.55 um: set it from a measurement for thermo-optic models). Thermal, DC and '
                'drift-diffusion data (300 K, lightly doped mobilities, radiative recombination, band edges) from '
                'the Ioffe semiconductor database; no sigma_dc (set it for doped GaAs). Elastic data: an isotropic '
                'average of the cubic crystal; the full elastic, piezoelectric, photoelastic and Pockels tensors come '
                "from a crystal entry {'model': 'crystal', 'crystal': 'gallium_arsenide', ...}.",
    summary='Gallium arsenide at 1550 nm: refractive index 3.370 at every wavelength, with the small absorption '
            'of an undoped wafer; it absorbs strongly below about 870 nm.\n\n'
            'For other wavelengths (970 nm to 17 micrometres) add a tabulated-data fit pole. Undoped: set an '
            'electrical conductivity for doped material.',
    nk_table=GALLIUM_ARSENIDE_INDEX.nk_table(),
    nonlinear=GALLIUM_ARSENIDE_NONLINEAR,
)
