"""Library materials GERMANIUM (absorbing near-infrared bulk germanium at 1.55 um with the Nunley 2016 n, k table, 0.81-
2.48 um, and complete drift-diffusion data: photodiodes) and GERMANIUM_4UM (mid-infrared, optical data at 4 um, Icenogle
1976 Sellmeier formula, 2.5-12 um table for nk_fit), with thermal and elastic data."""
from ._base import Material
from .index_formulas import REFERENCE_WAVELENGTH, IndexFormula, sellmeier
from .nk_data import GERMANIUM_NUNLEY_2016

# H. W. Icenogle, B. C. Platt and W. L. Wolfe, "Refractive indexes and temperature coefficients of germanium and
# silicon", Appl. Opt. 15, 2348 (1976): A, B and C [um^2], 25 C
GERMANIUM_INDEX = IndexFormula(
    sellmeier(9.28156, ((6.72880, 0.44105), (0.21307, 3870.1))), 2.5, 12.0,
    'Icenogle, Platt and Wolfe, Appl. Opt. 15, 2348 (1976), 25 C')
GERMANIUM_WAVELENGTH = 4.0e-6   # [m]: the wavelength of this entry's optical dict

GERMANIUM_4UM = Material(
    name='germanium_4um',
    variant_of='germanium', variant='optical data at 4 um (mid-infrared)',
    optical=dict(eps_r=GERMANIUM_INDEX.permittivity(GERMANIUM_WAVELENGTH)),   # n = 4.0250 at 4 um
    # Ioffe semiconductor database (300 K); dndT: mid-IR value
    thermal=dict(k=58.0, rho=5323.0, cp_=320.0, dndT=4.0e-4, alpha=5.9e-6),
    # isotropic (Hill) average of the cubic c11, c12, c44 (about 128, 48, 67 GPa)
    mechanical=dict(youngs_modulus=1.32e11, poisson_ratio=0.21),
    # drift_diffusion: n_i at 300 K, low-doping mobilities, radiative B (Ioffe; lifetimes are device-specific: unset)
    electrical=dict(eps_dc=16.2, n_intrinsic=2.0e19, mobility_n=0.39, mobility_p=0.19,
                    radiative_recombination=6.4e-20, band_gap=0.661, dos_conduction=1.0e25, dos_valence=5.0e24,
                    # temperature_laws: Varshni gap (Thurmond, J. Electrochem. Soc. 122, 1133 (1975)), lattice-mobility
                    # exponents at low doping (Morin, Phys. Rev. 93, 62 (1954))
                    varshni_a=4.774e-4, varshni_b=235.0, mobility_n_exponent=1.66, mobility_p_exponent=2.33),
    description='Undoped crystalline germanium for mid-infrared optics, optical data at 4 um (n = 4.025), NOT at '
                '1.55 um: germanium absorbs strongly at 1.55 um (direct gap about 0.8 eV); library germanium holds '
                'the absorbing near-IR data (0.81-2.48 um) and the band data of heterojunctions. eps_r from the '
                'Icenogle et al. 1976 Sellmeier formula (25 C, 2.5-12 um); its table (formula values, k = 0; '
                'no measured absorption at 4 um was found: set sigma_e for your crystal) serves an nk_fit entry and '
                'refuses fit ranges below '
                '2.5 um. dndT is a mid-IR room-temperature value (it grows with temperature). Thermal, DC and '
                'drift-diffusion data (300 K, lightly doped mobilities, radiative recombination) from the Ioffe '
                'semiconductor database; no sigma_dc (intrinsic germanium conducts about 2 S/m at 300 K through its '
                'n_i; set sigma_dc for doped germanium). Elastic data: an isotropic average of the cubic '
                "crystal; the crystal itself: the entry {'model': 'crystal', 'crystal': 'germanium', ...}.",
    summary='Germanium for mid-infrared light, with its optical values at 4 micrometres (refractive index 4.025), '
            'not at 1550 nm, where germanium absorbs strongly (use the germanium entry there).\n\n'
            'For other mid-infrared wavelengths (2.5 to 12 micrometres) add a tabulated-data fit pole.',
    nk_table=GERMANIUM_INDEX.nk_table(),
)

# Absorption at 1.55 um, alpha = 4 pi k / lambda. The direct edge (0.80 eV = 1.55 um at 300 K) is so steep that sources
# scatter by a factor of ~5 there: this table 4 pi x 0.02519 / 1.55e-4 cm = 2042 1/cm (3746 at 1.531 um, 613 at
# 1.569 um); the handbook table of E. D. Palik (ed.), Handbook of Optical Constants of Solids (1985), about 460 1/cm,
# the value commonly quoted for bulk Ge (this table reaches it 25 nm further on); Ge grown on Si under ~0.2 % biaxial
# tensile strain typically about 3000 1/cm (M. Piels and J. E. Bowers, "Photodetectors for silicon photonic integrated
# circuits", 2016). Chosen: Nunley 2016, one consistent n, k set of bulk Ge at 300 K with rows every 10 meV through the
# edge. No n, k table of tensile-strained Ge with a citable numeric source was found: no strained entry.
GERMANIUM = Material(
    name='germanium',
    optical=GERMANIUM_NUNLEY_2016.optical(REFERENCE_WAVELENGTH),   # n = 4.250, k = 0.0252, 2042 1/cm at 1.55 um
    # as germanium_4um (Ioffe, 300 K), without its mid-IR dndT: near the direct edge dn/dT is larger
    thermal={name: value for name, value in GERMANIUM_4UM.thermal.items() if name != 'dndT'},
    mechanical=dict(GERMANIUM_4UM.mechanical),
    # drift_diffusion: Ioffe semiconductor database, 300 K (sqrt(N_c N_v) exp(-E_g / 2 kT) = 1.98e19, consistent with
    # n_i), P donors, B acceptors; lifetimes are device-specific: unset
    electrical=dict(GERMANIUM_4UM.electrical, electron_affinity=4.0, donor_ionization_energy=0.013,
                    acceptor_ionization_energy=0.011),
    description='Undoped bulk crystalline germanium in the near infrared, the absorber of 1.3-1.55 um photodiodes: '
                'eps_r and sigma_e at 1.55 um from its n, k table (Nunley et al. 2016, ellipsometry, 300 K, 0.81-2.48 '
                'um; alpha = 2042 1/cm at 1.55 um, about 8300 1/cm at 1.31 um). UNSTRAINED: the direct edge (0.80 eV) '
                'lies at 1.55 um, where alpha falls sixfold within 40 nm, so strain, temperature and the source decide '
                'the value: handbook tables of bulk Ge give about 460 1/cm there, Ge on Si under 0.2 % biaxial tensile '
                'strain typically about 3000 1/cm (direct gap 0.773 instead of 0.801 eV, Liu et al., Appl. Phys. Lett. '
                '87, 103501 (2005)). No strained entry (no citable numeric table): for Ge on Si set eps_r and sigma_e '
                'from a measured n and alpha, sigma_e = eps0 c0 n alpha (n 4.25 and alpha 3e5 1/m: 3.38e3 S/m). At '
                'another wavelength override both with table values (eps_r = n^2 - k^2, sigma_e = 2 n k omega eps0; '
                'materials.GERMANIUM.nk_table.optical(wavelength)); an nk_fit entry serves a broadband model, but few '
                'Lorentz poles blur the edge (check the reported loss error; fit a narrow band). Band-to-band and '
                'indirect absorption only (undoped). Drift-diffusion data (Ioffe semiconductor database, 300 K, '
                'lightly doped mobilities) complete for every carrier model; the mid-gap SRH lifetime is '
                'device-specific and unset (1e-6 s then; Ge on Si with dislocations is far below it: set it, the dark '
                'current follows). Features: Auger about 1e-42 m^6/s (Ioffe, one coefficient), saturation velocities '
                'about 7e4 (electrons) and 6.3e4 m/s (holes) (Quay et al., Mater. Sci. Semicond. Process. 3, 149 '
                '(2000)). The photogeneration coupling needs no further data. No dndT (large and strongly dispersive '
                'near the edge). Thermal data (Ioffe) and elastic average as germanium_4um.',
    summary='Germanium at 1550 nm, which absorbs light there: refractive index 4.25 and an absorption length of about '
            '5 micrometres. For photodiodes: it also holds the semiconductor data.\n\n'
            'Values are for bulk germanium. Films grown on silicon are slightly stretched and absorb more at 1550 nm: '
            'set the optical conductivity from a measurement for them. For other wavelengths (810 to 2480 nm) add a '
            'tabulated-data fit pole.',
    nk_table=GERMANIUM_NUNLEY_2016,
)
