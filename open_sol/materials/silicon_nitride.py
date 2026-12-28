"""Library material SILICON_NITRIDE: stoichiometric LPCVD silicon nitride (Si3N4) film at 1.55 um (n = 1.996, the
lowest absorption measured, non-dispersive) with thermal, elastic and DC data; its variants _ANNEALED and
_PARTIALLY_ANNEALED with the absorption of two processes."""
from ._base import (Material, NonlinearData, StrengthData, ThirdOrderData, absorption_conductivity, decibel_per_metre,
                    quality_factor_absorption, variant)

SILICON_NITRIDE_NONLINEAR = NonlinearData(chi3=ThirdOrderData(
    n2=2.4e-19, tpa_beta=0.0, wavelength=1.55e-6, index=1.996,
    uncertainty='measured on a plasma-deposited film; values of 2.4e-19 to 2.5e-19 m^2/W are in use for stoichiometric '
                'low-pressure films too, silicon-rich films reach several times more',
    reference='Ikeda et al., Opt. Express 16, 12987 (2008), telecom band'))

# Q that absorption alone would allow in resonators of LPCVD film annealed repeatedly near 1200 C, near 1.55 um: Liu et
# al., arXiv:2005.13949 (2020), Fig. 5 (heating response; mean absorption linewidth 0.2 MHz)
NITRIDE_BEST_ABSORPTION_Q = 1.0e9
SILICON_NITRIDE_PERMITTIVITY = 3.984   # n = 1.996 at 1.55 um

SILICON_NITRIDE = Material(
    name='silicon_nitride',
    optical=dict(eps_r=SILICON_NITRIDE_PERMITTIVITY, sigma_e=absorption_conductivity(
        quality_factor_absorption(NITRIDE_BEST_ABSORPTION_Q, SILICON_NITRIDE_PERMITTIVITY, 1.55e-6),
        SILICON_NITRIDE_PERMITTIVITY)),
    thermal=dict(k=10.0, rho=3100.0, cp_=700.0, dndT=2.45e-5, alpha=2.3e-6),
    mechanical=dict(youngs_modulus=2.5e11, poisson_ratio=0.23),
    electrical=dict(eps_dc=7.5),
    description='Stoichiometric LPCVD silicon nitride (Si3N4), n = 1.996 (about 2.04 in the visible), the '
                'same at every wavelength: silicon_nitride_dispersive holds the dispersion (group index, spectra). '
                'sigma_e: the lowest absorption found measured in a film near 1.55 um, 8.1e-3 1/m (0.035 dB/m, an '
                'absorption limit of Q of 1e9; repeated anneals near 1200 C, arXiv:2005.13949). Ordinary films absorb '
                'more: silicon_nitride_annealed and silicon_nitride_partially_annealed hold two measured processes, '
                'films without an anneal and plasma-deposited ones absorb far more still. No scattering. '
                "Film data vary with the deposition: Young's modulus 200-300 GPa, density 2900-3200 kg/m^3, alpha "
                '1.5-3.3e-6 1/K and above all k (thin films ~2-15 W/(m K), bulk ceramic 15-30): set k and alpha for '
                'your film when e.g. thermoelastic damping matters. The ~1 GPa tensile deposition stress is not '
                'included: set initial_stress_* for stressed membranes and strings.',
    summary='Silicon nitride film at 1550 nm: refractive index 1.996 at every wavelength, with the lowest '
            'absorption measured in such films, an electrical insulator. For group index, ring resonances and '
            "spectra use 'silicon_nitride_dispersive', for ordinary films 'silicon_nitride_annealed' or "
            "'silicon_nitride_partially_annealed'.\n\n"
            'Thermal and elastic data are typical film values: check the conductivity and the '
            'built-in stress of your film.',
    nonlinear=SILICON_NITRIDE_NONLINEAR,
    strength=StrengthData(
        condition='low-stress (silicon-rich) LPCVD film, tensile tests at room temperature (mean fracture stress)',
        tensile_strength=5.87e9,
        uncertainty='+- 0.62 GPa; an earlier series gave 6.4 +- 1.1 GPa; the total stress counts, the deposition '
                    'stress included; notches and rough etched edges lower it',
        reference='Edwards, Coles and Sharpe, Exp. Mech. 44, 49 (2004)'),
)

# Absorption of LPCVD Si3N4 [dB/m]. Annealed (hydrogen driven out): M. Gao et al., Nat. Commun. 13, 3323 (2022),
# arXiv:2111.00105, Table I, photothermal (no scattering) at 1550 nm. Partial anneal: arXiv:2603.28676 (2026), Fig. 3c:
# the N-H overtone adds 5 dB/m at its peak near 1520 nm; its share left at 1.55 um was read from that figure.
NITRIDE_ANNEALED_ABSORPTION = 0.122
NITRIDE_HYDROGEN_PEAK_ABSORPTION = 5.0
NITRIDE_HYDROGEN_SHARE_AT_1550NM = 0.32

SILICON_NITRIDE_ANNEALED = variant(
    SILICON_NITRIDE, 'silicon_nitride_annealed', 'annealed at about 1200 C, absorbs 0.12 dB/m',
    description='Stoichiometric LPCVD silicon nitride after a long anneal at about 1200 C, which drives the hydrogen '
                '(N-H bonds) out: differs from silicon_nitride only by sigma_e, the material absorption 0.122 +- '
                '0.022 dB/m (0.028 1/m) at 1.55 um of Gao et al., Nat. Commun. 13, 3323 (2022), Table I: thermal '
                'measurement on waveguide resonators, so without scattering, but with what surfaces and cladding '
                'absorb; the authors call their values state of the art. Scattering at rough walls is not in it '
                'and usually exceeds it: the Q of a model with it is the absorption limit (about 2.9e8). sigma_e '
                'gives the same absorption at every wavelength: use it near 1.55 um. For the dispersive entry set '
                'the same sigma_e there. FDTD at single precision cannot hold so small a loss: use a resonance or '
                'frequency-domain solve where it counts.',
    summary='Silicon nitride film after a long anneal at about 1200 degrees Celsius: as Silicon nitride, with the '
            'very small absorption left at 1550 nm (0.12 decibel per metre).\n\n'
            'It holds the absorption only. Real waveguides also lose light by scattering at rough walls.',
    optical=dict(sigma_e=absorption_conductivity(decibel_per_metre(NITRIDE_ANNEALED_ABSORPTION),
                                                 SILICON_NITRIDE.optical['eps_r'])),
)

SILICON_NITRIDE_PARTIALLY_ANNEALED = variant(
    SILICON_NITRIDE, 'silicon_nitride_partially_annealed', 'below 1050 C, hydrogen left, absorbs 1.6 dB/m',
    description='Stoichiometric LPCVD silicon nitride annealed below about 1050 C only: the film keeps nearly all its '
                'hydrogen (as deposited it holds about as much), and the N-H overtone absorbs. Differs from '
                'silicon_nitride only by sigma_e: 1.6 +- 0.5 dB/m (0.37 1/m) at 1.55 um, from arXiv:2603.28676 (2026): '
                '5 dB/m at the peak near 1.52 um above the scattering background, times 0.32, the share left at 1.55 '
                'um, read from the resonance linewidths of its Fig. 3c. The real absorption changes within 20 nm '
                '(about 3 times this at 1.52 um, a quarter of it at 1.6 um), while sigma_e gives the same at every '
                'wavelength: use it at 1.55 um only, for 1.52 um set sigma_e to 6.1e-3 S/m. Films with more hydrogen, '
                'plasma-deposited ones above all, absorb up to a hundred times more. No scattering.',
    summary='Silicon nitride film annealed below about 1050 degrees Celsius, so that hydrogen from the deposition is '
            'left in it: as Silicon nitride, with the absorption of that hydrogen at 1550 nm (1.6 decibel per metre).'
            '\n\nThe absorption is three times larger at 1520 nm: set the electrical conductivity for optical waves '
            'yourself for other wavelengths.',
    optical=dict(sigma_e=absorption_conductivity(
        decibel_per_metre(NITRIDE_HYDROGEN_PEAK_ABSORPTION * NITRIDE_HYDROGEN_SHARE_AT_1550NM),
        SILICON_NITRIDE.optical['eps_r'])),
)
