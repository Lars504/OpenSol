"""Library material ELECTRICAL_STEEL_M111_30P_RD: grain-oriented 0.30 mm high-permeability electrical steel of grade
M111-30P (EN 10107), its rolling-direction B-H table, conductivity, initial permeability and thermal data."""
from ._base import BH_TABLE, Material, MaterialTable


ELECTRICAL_STEEL_M111_30P_RD = Material(
    name='electrical_steel_m111_30p_rd',
    # mu_dc: about the secant of the first table row (rolling direction; the initial permeability of the linear types)
    magnetic=dict(mu_dc=16000.0, curie_temperature=1013.0),
    electrical=dict(sigma_dc=2.1e6),
    thermal=dict(k=25.0, rho=7650.0, cp_=490.0, alpha=1.2e-5),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (5.0, 0.10), (9.0, 0.50), (13.0, 0.90), (17.0, 1.20), (22.0, 1.40), (30.0, 1.55), (45.0, 1.70),
        (80.0, 1.80), (200.0, 1.86), (800.0, 1.92), (2000.0, 1.95), (5000.0, 1.98), (10000.0, 2.00),
        (20000.0, 2.03), (50000.0, 2.08), (100000.0, 2.15), (200000.0, 2.28)),
        'Typical datasheet values, representative: DC magnetisation curve along the rolling direction of a '
        'high-permeability grain-oriented 0.30 mm M111-30P grade (EN 10107: P1.7/50 <= 1.11 W/kg, B800 ~1.9 T); '
        'saturation polarisation ~2.03 T reached at the last rows')},
    description='Grain-oriented high-permeability electrical steel (3 % Si, Goss texture), grade M111-30P (EN 10107, '
                '0.30 mm), the transformer-core steel, at room temperature. All values are typical datasheet values, '
                'representative of the grade, not a measured product. The B-H table (bh_curve) holds the ROLLING '
                'DIRECTION only (max relative permeability ~55000 near 1.2 T); the solvers apply a bh_curve '
                'isotropically, so use it where the flux runs along the rolling direction (transformer legs and '
                'yokes); across the rolling direction the steel is far harder (B800 ~1.5 T, relative permeability a '
                'few thousand): for a linear anisotropic model set mu_dc_xx / mu_dc_yy yourself and '
                'use_library_curve false. mu_dc is the low-field secant of the rolling-direction curve. sigma_dc is '
                'the sheet value (a 2D cross section of the stack needs its own value). Core loss (not held here): '
                'P1.7/50 ~0.9-1.1 W/kg. No elastic data (strongly anisotropic: E ~120 GPa along, ~200 GPa across the '
                'rolling direction). Thermal conductivity in-plane; across a stack ~1-3 W/mK. '
                'curie_temperature (heat_magnetic_curie) is a typical value, unverified.',
    summary='Grain-oriented electrical steel M111-30P (transformer cores): typical datasheet B-H curve along the '
            'rolling direction, conductivity and heat data.\n\n'
            'The curve holds only along the rolling direction and is applied in every direction: use it where the '
            'flux follows the rolling direction.',
)
