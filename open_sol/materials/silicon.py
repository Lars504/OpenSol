"""Library material SILICON: crystalline silicon at 1.55 um (n = 3.476, the absorption of the purest crystals) with
thermal, elastic, photoelastic, drift-diffusion and helium film data and its Green 2008 n, k table."""
from ._base import Material, NonlinearData, RamanData, StrengthData, ThirdOrderData, absorption_conductivity
from .nk_data import SILICON_GREEN_2008

SILICON_NONLINEAR = NonlinearData(chi3=ThirdOrderData(
    n2=4.84e-18, tpa_beta=7.9e-12, wavelength=1.55e-6, index=3.476,
    uncertainty='published n2 near 1.55 um spreads from about 2.4e-18 to 6e-18 m^2/W, tpa_beta by tens of '
                'percent; both depend on the direction of the field in the cubic crystal',
    reference='n2: Bristow et al., Appl. Phys. Lett. 90, 191104 (2007), 1.55 um, 200 fs Z-scan; tpa_beta: Dinu et '
              'al., Appl. Phys. Lett. 82, 2954 (2003), 1.54 um'), raman=RamanData(
    gain=1.0e-10, wavelength=1.55e-6, frequency=15.6e12, linewidth=105e9,
    uncertainty='the gain coefficient is known to a factor of a few only: about 9 to 20 cm/GW from waveguide gain near '
                '1.55 um, 4 to 76 cm/GW over all publications (10 cm/GW here); shift and width at 300 K, undoped, '
                'unstrained',
    reference='shift and width: Claps et al., Opt. Express 11, 1731 (2003); gain: the low end of the 10-20 cm/GW '
              'range stated by Raghunathan et al., Opt. Express 15, 14355 (2007)'))

SILICON_STRENGTH = StrengthData(
    condition='single-crystal wafer specimens in planar biaxial flexure at room temperature: lower end of '
              'the Weibull reference strengths found', tensile_strength=1.2e9,
    uncertainty='set by surface flaws: 1.2 to 4.6 GPa in the source by surface quality, about 3 GPa for small '
                'deep-etched tensile specimens, far less for ground or sawn dies',
    reference='Chen et al., Silicon strength testing for mesoscale structural applications, MRS Proceedings')

# Lowest absorption measured in bulk silicon at 1.55 um, 4.3e-6 of the power per cm [1/m], float-zone: Degallaix et al.,
# Opt. Lett. 38, 2047 (2013), as cited by Adhikari et al., arXiv:2001.11173 (2020), section on the test masses (read
# there, not in the letter). Khalaidovski et al., arXiv:1304.4126 (2013): at most 5e-6 per cm at low intensity.
SILICON_ABSORPTION = 4.3e-4
SILICON_PERMITTIVITY = 12.08   # n = 3.476 at 1.55 um

SILICON = Material(
    name='silicon',
    optical=dict(eps_r=SILICON_PERMITTIVITY,
                 sigma_e=absorption_conductivity(SILICON_ABSORPTION, SILICON_PERMITTIVITY)),
    thermal=dict(k=130.0, rho=2329.0, cp_=700.0, dndT=1.8e-4, alpha=2.6e-6),
    # elastic: isotropic (Hill) average of the cubic crystal; photoelastic p11 / p12 / p44 near 1.55 um, cube axes along
    # x, y, z
    mechanical=dict(youngs_modulus=1.65e11, poisson_ratio=0.22, photoelastic_p11=-0.094, photoelastic_p12=0.017,
                    photoelastic_p44=-0.051),
    # drift_diffusion: n_i at 300 K, low-doping mobilities, radiative B (lifetimes are device-specific: unset); band
    # data at 300 K (sqrt(N_c N_v) exp(-E_g / 2 kT) = 1.07e16, consistent with n_i), P / B ionisation energies
    electrical=dict(eps_dc=11.7, n_intrinsic=1.0e16, mobility_n=0.135, mobility_p=0.048,
                    radiative_recombination=1.1e-20, dos_conduction=2.86e25, dos_valence=3.10e25,
                    electron_affinity=4.05, band_gap=1.124, donor_ionization_energy=0.045,
                    acceptor_ionization_energy=0.045,
                    # temperature_laws: Varshni gap (Thurmond, J. Electrochem. Soc. 122, 1133 (1975)), lattice-mobility
                    # exponents at low doping (Jacoboni et al., Solid-State Electron. 20, 77 (1977))
                    varshni_a=4.73e-4, varshni_b=636.0, mobility_n_exponent=2.4, mobility_p_exponent=2.2),
    film=dict(alpha_vdw=3.5e-24),   # helium-4 film, not retarded; source, convention, pair with retardation: silica.py
    description='Crystalline silicon, n = 3.476, the same at every wavelength: silicon_dispersive holds the '
                'dispersion of the transparent range (from 1.2 um: group index, spectra). sigma_e: the lowest '
                'absorption measured in bulk crystal at 1.55 um, 4.3e-4 1/m (float-zone, high resistivity; Degallaix '
                'et al. 2013 as cited in arXiv:2001.11173). It is a limit no device reaches: doping, light of high '
                'intensity and above all surfaces add far more (about 800 ppm per pass of a polished surface in '
                'arXiv:1304.4126), so set sigma_e for your waveguide or wafer. Real silicon absorbs strongly below '
                '~1.1 um: an nk_fit entry on its table gives dispersive, absorbing silicon (Green 2008, intrinsic, '
                '300 K, 250-1450 nm, band-to-band only). Intrinsic: no sigma_dc (set it for doped silicon, e.g. 1e4 '
                'S/m). k: the common engineering value, below the ~148 W/(m K) of pure bulk silicon. Elastic data: an '
                'isotropic average (E 130 GPa along <100>, 169 GPa along <110>). The cubic crystal: add the entry '
                "{'model': 'crystal', 'crystal': 'silicon', 'euler_deg': [45, 0, 0]} for a (100) wafer with x along "
                '<110> (the flat; [0, 0, 0]: x along <100>), [45, 54.7356, 0] for a (111) wafer with x along <110>; '
                "a 3D model adds 'plane': 'full' and needs tetrahedra, and has the surface normal along z (2D: along "
                'y). Drift-diffusion data: 300 K, lightly '
                'doped mobilities; the temperature_laws exponents are those of light doping too (weaker above about '
                '1e23 1/m^3). alpha_vdw: helium-4 film, Baker et al. 2016, without retardation '
                '(with a retardation length of 23 nm: type 4.05e-24 in the film). Thermal data: room temperature, '
                'wrong near 1 K (specific heat there: materials.cryogenic_solids).',
    summary='Crystalline silicon at 1550 nm: refractive index 3.476 at every wavelength, with the tiny '
            'absorption of the purest crystals; real silicon absorbs strongly below about 1100 nm.\n\n'
            "For group index, ring resonances and spectra above 1200 nm use 'silicon_dispersive'; for absorbing "
            'silicon (250 to 1450 nm) add a tabulated-data fit pole. Undoped: set an electrical conductivity for '
            'doped silicon.',
    nk_table=SILICON_GREEN_2008,
    nonlinear=SILICON_NONLINEAR,
    strength=SILICON_STRENGTH,
)
