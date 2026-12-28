"""Library material WATER_532NM: liquid water at 532 nm and 20 C with the hypersonic (GHz) elastic, viscous and
photoelastic data of Brillouin scattering."""
from ._base import Material, absorption_conductivity
from .water import WATER

# Absorption of pure water at 532 nm [1/m] (25 C, the values of an instrument maker for its reference water), Table 1 of
# arXiv:astro-ph/0109005 (2001); Pope and Fry (1997) find 0.045, Kedenburg et al. (2012) 0.063
WATER_532NM_ABSORPTION = 0.0516
WATER_532NM_PERMITTIVITY = 1.78223   # n = 1.3350 at 532 nm, 20 C

WATER_532NM = Material(
    name='water_532nm',
    variant_of='water', variant='optical data for green light',
    optical=dict(eps_r=WATER_532NM_PERMITTIVITY,
                 sigma_e=absorption_conductivity(WATER_532NM_ABSORPTION, WATER_532NM_PERMITTIVITY)),
    absorption_wavelength=532e-9,
    # library water's (a copy, so the two entries cannot drift; alpha = 0: a liquid region follows its container)
    thermal=dict(WATER.thermal),
    # a compressible viscous liquid: no storage shear; bulk_modulus = rho v^2 (adiabatic, v = 1482.3 m/s);
    # bulk_viscosity from the ultrasonic absorption; one strain-optic scalar p11 = p12, no shear part
    mechanical=dict(shear_modulus=0.0, bulk_modulus=2.1933e9, bulk_viscosity=2.8e-3, photoelastic_p11=0.31,
                    photoelastic_p12=0.31, photoelastic_p44=0.0),
    # library water's DC data (a copy)
    electrical=dict(WATER.electrical),
    # dynamic viscosity at 20 C (IAPWS 2008); laminar_flow and the solid types read the same property
    fluid=dict(viscosity=1.0016e-3),
    description='Liquid water at 20 C and 0.1 MPa for spontaneous Brillouin scattering (GHz longitudinal phonons). '
                'Its optical data hold near 532 nm only (library water is the 1.55 um entry). '
                'Optics: n = 1.3350 +- 2e-4 at 20 C (IAPWS refractive-index formulation, Harvey et al., J. Phys. '
                'Chem. Ref. Data 27, 761 (1998); Daimon and Masumura, Appl. Opt. 46, 3811 (2007)); sigma_e: the '
                'absorption of pure water at 532 nm, 0.052 1/m (reference water of an instrument maker, '
                'arXiv:astro-ph/0109005; 0.045 1/m in Pope and Fry, Appl. Opt. 36, 8710 (1997)); impurities add to it. '
                'Density as library water (IAPWS-95). bulk_modulus is the adiabatic K_S = rho v^2 of the ultrasonic '
                'sound speed v = 1482.3 m/s (Del Grosso and Mader, J. Acoust. Soc. Am. 52, 1442 (1972); Marczak, J. '
                'Acoust. Soc. Am. 102, 2776 (1997)); the isothermal static modulus is about 0.7 % lower. At 20 C this '
                'speed gives a backscattering Brillouin shift of 7.43 GHz at 532 nm; a measured 7.46 GHz (Scarcelli '
                'and Yun, Nat. Photonics 2, 39 (2008), room temperature) implies 1486 m/s, within the temperature '
                'spread (the shift is 7.51 GHz at 25 C); a model of a measured shift sets bulk_modulus itself. '
                'viscosity: IAPWS 2008 formulation (Huber et al., J. Phys. Chem. Ref. Data 38, 101 (2009)). '
                'bulk_viscosity from the classical ultrasonic absorption alpha / f^2 (about 25e-15 s^2/m at 20 C; '
                'Pinkerton, Proc. Phys. Soc. B 62, 129 (1949); Fisher and Simmons, J. Acoust. Soc. Am. 62, 558 '
                '(1977)) by 4/3 viscosity + bulk_viscosity = (alpha / f^2) rho v^3 / (2 pi^2); acoustic spectroscopy '
                'gives 2.43e-3 and 2.47e-3 Pa s at 25 C (Dukhin and Goetz, J. Chem. Phys. 130, 124519 (2009); '
                'Holmes, Parker and Povey, J. Phys. Conf. Ser. 269, 012011 (2011)) and about 2.86e-3 Pa s at 20 C '
                "from Holmes' temperature fit. The bulk-viscous relaxation time (1-2 ps) is short against the GHz "
                'period, so the MHz value holds for Brillouin scattering: it predicts an intrinsic linewidth of about '
                '0.66 GHz FWHM at 20 C (0.58 GHz at 25 C). '
                'Photoelastic: a liquid has one strain-optic scalar (p11 = p12, no shear part p44), here the '
                'Lorentz-Lorenz value (eps - 1)(eps + 2) / (3 eps^2) = 0.31; measurements give 0.27 and 0.36 (Nikitin '
                'and Pozhar 2024), so +- 15 %. '
                'Thermal and DC data as library water (dndT matches the visible 20 C value too). '
                'Solid mechanics (triangle / tetrahedron meshes): with shear_modulus 0 it is a compressible viscous '
                'liquid of formulation mixed in the frequency_response study only (G* = j omega viscosity, K* = '
                'bulk_modulus + j omega bulk_viscosity); the displacement formulation and every other study refuse '
                'a cell without shear stiffness. The model holds no entropy (thermal diffusion) mode: the Rayleigh '
                'central peak is absent, only the Brillouin doublet is modelled. Validity near 532 nm and 20 C.',
    summary='Liquid water at 532 nanometres and 20 degrees Celsius for Brillouin scattering: refractive index 1.335 '
            'with its very small absorption, the sound speed, viscosities and strain-optic coefficient that set its '
            'gigahertz Brillouin spectrum.\n\n'
            'The optical values hold only near 532 nm. Solid mechanics treats it as a liquid: use the Displacement '
            'and pressure formulation in a frequency response study.',
)
