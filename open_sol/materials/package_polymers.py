"""Library materials of electronic packages and thick polymer films: UNDERFILL_CAPILLARY, MOLD_COMPOUND, POLYIMIDE, BCB
and SU8 (elastic data below the glass transition, thermal data where a source gives them, strengths)."""
from ._base import Material, StrengthData

_GLASS = ('Glassy state only: the modulus relaxes slowly (viscoelastic) and drops steeply at the glass transition, and '
          'cure shrinkage adds a stress of its own.')

# alpha and rho without k and cp stand in the mechanical dict: no partial thermal dict (a k of 0 would hide in heat)
UNDERFILL_CAPILLARY = Material(
    name='underfill_capillary',
    mechanical=dict(youngs_modulus=8.5e9, poisson_ratio=0.3, alpha=3.3e-5),
    description='Capillary underfill for flip chips, an epoxy with 63 % silica filler, at 25 C: product values of '
                'Henkel Loctite Eccobond FP4526 (flexural modulus; glass transition 133 C, alpha 101e-6 1/K above it), '
                'one example of a class that scatters widely by filler content: put in the values of your product. '
                'The Poisson ratio is an assumption typical of filled epoxies, not a data-sheet value. No density, '
                f'thermal conductivity or strength found: set rho, k and cp yourself. {_GLASS}',
    summary='Silica-filled epoxy underfill for flip chips (one product as an example): stiffness and thermal expansion '
            'at room temperature.\n\nValid below 133 C. No density and heat data: add those of your product.')

MOLD_COMPOUND = Material(
    name='mold_compound',
    mechanical=dict(youngs_modulus=2.06e10, poisson_ratio=0.3, alpha=1.1e-5),
    description='Epoxy mould compound (highly silica-filled) at 25 C: product values of Hysol GR9810-1P (flexural '
                'modulus; 2.26 GPa at 220 C, alpha 50e-6 1/K above the glass transition), one example of a class that '
                'scatters widely by filler content: put in the values of your product. The Poisson ratio is an '
                'assumption typical of highly filled epoxies, not a data-sheet value. No density and '
                f'thermal conductivity found: set rho, k and cp yourself. {_GLASS}',
    summary='Epoxy mould compound (one product as an example): stiffness and thermal expansion at room temperature.\n\n'
            'Valid below its glass transition. No density and heat data: add those of your product.',
    strength=StrengthData(
        condition='flexural strength of moulded bars at 25 C (bending: above the uniaxial tensile strength)',
        tensile_strength=1.37e8, temperature=298.0,
        uncertainty='119-137 MPa between two grades of the product; 20 MPa at 240 C; adhesion to the chip or lead '
                    'frame often fails first',
        reference='product table of Hysol GR9810-1P (Caplinq)'))

POLYIMIDE = Material(
    name='polyimide',
    thermal=dict(k=0.12, rho=1420.0, cp_=1090.0, alpha=2.0e-5),
    mechanical=dict(youngs_modulus=2.5e9, poisson_ratio=0.34),
    description='Polyimide film of the PMDA-ODA type, as DuPont Kapton HN, at 23 C (alpha: -14 to 38 C): DuPont data '
                'sheet; k by ASTM F433 (another method gives 0.20 W/(m K)); the Poisson ratio as commonly quoted for '
                'Kapton (from memory). Spin-on rigid-rod polyimides (BPDA-PPD) are a different material: much stiffer, '
                'with a low expansion in plane. Stiffness and strength fall with temperature; humidity swells the '
                'film.',
    summary='Polyimide film (Kapton HN type) at room temperature: stiffness, thermal expansion and heat data.\n\n'
            'Stiff low-expansion spin-on polyimides differ strongly: use their data sheet.',
    strength=StrengthData(
        condition='25 um film, tension along the machine direction at 23 C, 3 % yield point', yield_strength=6.9e7,
        tensile_strength=2.31e8, temperature=296.0,
        uncertainty='lower when hot; the yield point is quoted from memory of the data sheet',
        reference='DuPont data sheet of Kapton HN (ASTM D882)'))

BCB = Material(
    name='bcb',
    thermal=dict(k=0.29, rho=1050.0, cp_=2180.0, alpha=4.2e-5),
    mechanical=dict(youngs_modulus=2.9e9, poisson_ratio=0.34),
    description='Benzocyclobutene film (Dow / DuPont Cyclotene 3000 series, fully cured) at 25 C: maker data sheets '
                "(Young's modulus +- 0.2 GPa, k at 24 C; alpha from the photosensitive 4000 series, which has the same "
                'final film properties). cp is quoted from memory of the data sheet. Glass transition above 350 C. A '
                'cured film on silicon is under residual tension: set initial_stress_*.',
    summary='Benzocyclobutene (BCB, Cyclotene) film at room temperature: stiffness, thermal expansion and heat data.',
    strength=StrengthData(
        condition='cured free film, tension at room temperature', tensile_strength=8.7e7,
        uncertainty='+- 9 MPa', reference='Dow / DuPont data sheets of Cyclotene 3000 and 4000'))

SU8 = Material(
    name='su8',
    thermal=dict(k=0.3, rho=1190.0, cp_=1500.0, alpha=5.2e-5),
    mechanical=dict(youngs_modulus=2.0e9, poisson_ratio=0.22),
    description="SU-8 2000 epoxy photoresist, hard-baked at 150 C for 30 min, at room temperature. Young's modulus, k "
                'and alpha: Kayaku (MicroChem) data sheet; density and Poisson ratio: MIT material property database '
                '(which lists 4 GPa for another process: bake and exposure change the modulus). cp has no measured '
                'source (an unattributed value of a web table): treat transient heating as an estimate. Residual '
                'stress and moisture swelling are not included.',
    summary='SU-8 photoresist, hard-baked, at room temperature: stiffness, thermal expansion and heat data.\n\n'
            'Bake and exposure change the values; the specific heat is only an estimate.',
    strength=StrengthData(
        condition='SU-8 2000 film, hard-baked at 150 C for 30 min, tension', tensile_strength=6.0e7,
        uncertainty='73 MPa for SU-8 3000; bake, exposure and adhesion change it',
        reference='Kayaku Advanced Materials, SU-8 table of properties'))
