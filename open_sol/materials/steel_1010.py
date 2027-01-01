"""Library material STEEL_1010: low-carbon steel AISI 1010 (annealed) with a representative B-H table,
conductivity, initial permeability, thermal and elastic data."""
from ._base import BH_TABLE, Material, MaterialTable


STEEL_1010 = Material(
    name='steel_1010',
    # mu_dc: about the secant of the first table row (the initial permeability of the linear types)
    magnetic=dict(mu_dc=1200.0, curie_temperature=1040.0),
    electrical=dict(sigma_dc=7.0e6, resistivity_temperature_coefficient=0.005),
    thermal=dict(k=52.0, rho=7870.0, cp_=448.0, alpha=1.22e-5),
    mechanical=dict(youngs_modulus=2.05e11, poisson_ratio=0.29),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (100.0, 0.15), (200.0, 0.45), (300.0, 0.75), (400.0, 0.95), (500.0, 1.08), (700.0, 1.23),
        (1000.0, 1.34), (1500.0, 1.44), (2500.0, 1.54), (5000.0, 1.65), (10000.0, 1.76), (20000.0, 1.88),
        (50000.0, 2.04), (100000.0, 2.15), (200000.0, 2.29)),
        'Typical datasheet values, representative: DC magnetisation curve of annealed low-carbon steel AISI 1010 '
        '(~0.1 % C; coercivity ~150-300 A/m); saturation polarisation ~2.04 T reached at the last rows')},
    description='Low-carbon steel AISI / SAE 1010 (~0.1 % C), annealed, the structural steel of magnet yokes, actuator '
                'housings and frames, at room temperature. All values are typical datasheet values, representative, '
                'not a measured product: the B-H table (bh_curve) is a DC curve (max relative permeability ~2000 near '
                '0.75 T; cold-drawn or machined stock is harder); mu_dc is its low-field secant, the initial '
                'permeability of the linear types (set use_library_curve false to drop the curve). The temperature '
                'coefficient of resistivity is approximate and holds at 20 C; only the current_heating feature of heat '
                'reads it, elsewhere write sigma_dc / (1 + coefficient (heat_T - 293.15)). curie_temperature '
                '(heat_magnetic_curie) is a typical value, unverified.',
    summary='Low-carbon steel 1010 (annealed): typical datasheet B-H curve, conductivity, heat and elastic data.\n\n'
            'Representative values; cold-worked stock is magnetically harder.',
)
