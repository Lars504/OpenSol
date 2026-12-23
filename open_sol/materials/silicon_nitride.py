"""Library material SILICON_NITRIDE: stoichiometric LPCVD silicon nitride (Si3N4) film at 1.55 um (n = 1.996, lossless,
non-dispersive) with thermal, elastic and DC data."""
from ._base import Material, NonlinearData, StrengthData, ThirdOrderData

SILICON_NITRIDE_NONLINEAR = NonlinearData(chi3=ThirdOrderData(
    n2=2.4e-19, tpa_beta=0.0, wavelength=1.55e-6, index=1.996,
    uncertainty='measured on a plasma-deposited film; values of 2.4e-19 to 2.5e-19 m^2/W are in use for stoichiometric '
                'low-pressure films too, silicon-rich films reach several times more',
    reference='Ikeda et al., Opt. Express 16, 12987 (2008), telecom band'))

SILICON_NITRIDE = Material(
    name='silicon_nitride',
    optical=dict(eps_r=3.984),   # n = 1.996 at 1.55 um
    thermal=dict(k=10.0, rho=3100.0, cp_=700.0, dndT=2.45e-5, alpha=2.3e-6),
    mechanical=dict(youngs_modulus=2.5e11, poisson_ratio=0.23),
    electrical=dict(eps_dc=7.5),
    description='Stoichiometric LPCVD silicon nitride (Si3N4), n = 1.996 lossless (about 2.04 in the visible), the '
                'same at every wavelength: silicon_nitride_dispersive holds the dispersion (group index, spectra). '
                "Film data vary with the deposition: Young's modulus 200-300 GPa, density 2900-3200 kg/m^3, alpha "
                '1.5-3.3e-6 1/K and above all k (thin films ~2-15 W/(m K), bulk ceramic 15-30): set k and alpha for '
                'your film when e.g. thermoelastic damping matters. The ~1 GPa tensile deposition stress is not '
                'included: set initial_stress_* for stressed membranes and strings.',
    summary='Silicon nitride film at 1550 nm: refractive index 1.996 at every wavelength, no loss, an electrical '
            "insulator. For group index, ring resonances and spectra use 'silicon_nitride_dispersive'.\n\n"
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
