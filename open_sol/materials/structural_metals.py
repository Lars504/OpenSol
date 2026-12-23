"""Library materials TUNGSTEN, MOLYBDENUM, TITANIUM, NICKEL and CHROMIUM: elastic, thermal and DC data at room
temperature of bulk metal, for plugs, electrodes, adhesion and barrier layers and heat spreaders."""
from ._base import Material, StrengthData

_FILMS = ('Deposited films differ: conductivities and moduli are lower and a built-in stress is common (set '
          'initial_stress_*).')
_FILMS_SUMMARY = 'Values of bulk metal: thin films conduct less and carry a built-in stress.'

TUNGSTEN = Material(
    name='tungsten',
    electrical=dict(sigma_dc=1.89e7),
    thermal=dict(k=173.0, rho=19250.0, cp_=132.0, alpha=4.5e-6),
    mechanical=dict(youngs_modulus=4.11e11, poisson_ratio=0.28),
    description='Bulk polycrystalline tungsten near 25 C. Elastic, thermal and expansion data: element tables (CRC '
                'Handbook of Chemistry and Physics; other tables give 405-410 GPa and up to 178 W/(m K)); resistivity '
                '5.28 uohm cm at 20 C (CRC, from memory). No strength data: it depends on the working state, and '
                f'tungsten is brittle at room temperature. {_FILMS} No optical data.',
    summary=f'Tungsten at room temperature: stiffness, thermal expansion, heat and conductivity.\n\n{_FILMS_SUMMARY}')

MOLYBDENUM = Material(
    name='molybdenum',
    electrical=dict(sigma_dc=1.87e7),
    thermal=dict(k=142.0, rho=10220.0, cp_=254.0, alpha=4.8e-6),
    mechanical=dict(youngs_modulus=3.2e11, poisson_ratio=0.31),
    description='Bulk molybdenum at 23 C. Elastic and thermal data: product data sheet of Plansee molybdenum (element '
                'tables: 329 GPa, 138 W/(m K)); alpha at 25 C: element tables (slightly more averaged to '
                'higher temperatures); resistivity 5.34 uohm cm at 20 C (CRC Handbook, from memory). No strength data: '
                f'it depends on the working state. {_FILMS} No optical data.',
    summary=f'Molybdenum at room temperature: stiffness, thermal expansion, heat and conductivity.\n\n{_FILMS_SUMMARY}')

TITANIUM = Material(
    name='titanium',
    electrical=dict(sigma_dc=1.8e6),
    thermal=dict(k=22.0, rho=4510.0, cp_=523.0, alpha=8.6e-6),
    mechanical=dict(youngs_modulus=1.05e11, poisson_ratio=0.37),
    description='Commercially pure titanium, grade 2 (UNS R50400), annealed, at room temperature; alpha: mean of 0-100 '
                'C. Data sheets of grade 2 (103-105 GPa, Poisson ratio 0.34-0.40); resistivity 56 uohm cm '
                '(typical of grade 2, from memory; high-purity titanium conducts better). The hexagonal crystal is '
                f'anisotropic: textured sheet and films deviate from these isotropic values. {_FILMS} No optical data.',
    summary=f'Titanium (commercially pure, grade 2): stiffness, thermal expansion, heat and conductivity.\n\n'
            f'{_FILMS_SUMMARY}',
    strength=StrengthData(
        condition='grade 2 sheet and bar, annealed, tension, 0.2 % offset', yield_strength=2.75e8,
        tensile_strength=3.45e8, uncertainty='specified minima, the tensile one from memory; typical values are higher',
        reference='ASTM B265 / B348 grade 2 minima as listed by data sheets of grade 2'))

NICKEL = Material(
    name='nickel',
    electrical=dict(sigma_dc=1.04e7),
    thermal=dict(k=70.2, rho=8890.0, cp_=456.0, alpha=1.33e-5),
    mechanical=dict(youngs_modulus=2.07e11, poisson_ratio=0.31),
    description='Commercially pure nickel 200 (UNS N02200, 99.6 %), annealed, at room temperature; alpha: mean of '
                '20-90 C. Data sheets of nickel 200 (180-207 GPa, Poisson ratio 0.29-0.31, 67-79 W/(m K) between '
                'makers); k and resistivity 9.6 uohm cm from memory; high-purity nickel conducts better. '
                'Ferromagnetic below about 630 K: mu_dc is not set (no permeability data here). Electroplated nickel '
                'is finer grained and stronger. No optical data.',
    summary='Nickel (commercially pure, annealed): stiffness, thermal expansion, heat and conductivity.\n\n'
            'Plated nickel is much stronger. Nickel is magnetic; the entry holds no permeability.',
    strength=StrengthData(
        condition='nickel 200, annealed, tension, 0.2 % offset', yield_strength=1.48e8, tensile_strength=4.62e8,
        uncertainty='other data sheets give 120 / 420 MPa for annealed stock; cold-worked and plated '
                    'nickel is stronger',
        reference='data sheets of nickel 200 (UNS N02200), annealed'))

CHROMIUM = Material(
    name='chromium',
    electrical=dict(sigma_dc=8.0e6),
    thermal=dict(k=93.7, rho=7190.0, cp_=449.0, alpha=4.9e-6),
    mechanical=dict(youngs_modulus=2.79e11, poisson_ratio=0.21),
    description='Bulk chromium near 25 C. Element tables (CRC Handbook of Chemistry and Physics; other tables give '
                '84-94 W/(m K)); resistivity about 12.5 uohm cm at 20 C (from memory). alpha changes quickly near room '
                'temperature (antiferromagnetic transition at 38 C) and is larger averaged over a wider range. No '
                f'strength data (brittle, depends on impurities). {_FILMS} No optical data.',
    summary=f'Chromium at room temperature: stiffness, thermal expansion, heat and conductivity.\n\n{_FILMS_SUMMARY}')
