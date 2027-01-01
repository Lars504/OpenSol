"""Library material ELECTRICAL_STEEL_M400_50A: non-oriented 0.50 mm electrical steel of grade M400-50A (EN 10106) with
a representative B-H table, conductivity, initial permeability, thermal and elastic data."""
from ._base import BH_TABLE, Material, MaterialTable


ELECTRICAL_STEEL_M400_50A = Material(
    name='electrical_steel_m400_50a',
    # mu_dc: about the secant of the first table row (the initial permeability of the linear types)
    magnetic=dict(mu_dc=2000.0, curie_temperature=1023.0),
    electrical=dict(sigma_dc=2.4e6, resistivity_temperature_coefficient=0.001),
    thermal=dict(k=30.0, rho=7700.0, cp_=490.0, alpha=1.2e-5),
    mechanical=dict(youngs_modulus=2.0e11, poisson_ratio=0.29),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (40.0, 0.10), (55.0, 0.25), (65.0, 0.40), (75.0, 0.55), (90.0, 0.70), (110.0, 0.85),
        (140.0, 1.00), (190.0, 1.10), (270.0, 1.20), (420.0, 1.30), (700.0, 1.40), (1300.0, 1.50), (2500.0, 1.62),
        (5000.0, 1.72), (10000.0, 1.83), (20000.0, 1.94), (50000.0, 2.06), (100000.0, 2.13), (200000.0, 2.26)),
        'Typical datasheet values, representative: DC magnetisation curve of a fully processed non-oriented 0.50 mm '
        'M400-50A grade (EN 10106: P1.5/50 <= 4.00 W/kg, J2500 >= 1.61 T), averaged over rolling and transverse '
        'directions; saturation polarisation ~2.0 T reached at the last rows')},
    description='Non-oriented fully processed electrical steel (about 2 % Si), grade M400-50A (EN 10106, 0.50 mm), the '
                'common grade of industrial motors, for magnetic, eddy-current and heat models at room temperature. '
                'All values are typical datasheet values, representative of the grade, not a measured product: the B-H '
                'table (bh_curve) is a DC curve averaged over rolling and transverse direction (max relative '
                'permeability ~6000 near 0.7-0.85 T); mu_dc is its low-field secant, the initial permeability of '
                'linear models (set mu_dc yourself for a linear model at a working flux density, or set '
                'use_library_curve false to drop the curve). sigma_dc is the sheet value (a 2D cross section of the '
                'stack or a homogenised stack needs its own value). Core loss (not held here): P1.5/50 ~3.3-4.0 W/kg. '
                'Thermal conductivity in-plane; across a stack ~1-3 W/mK. The temperature coefficient of resistivity '
                'is approximate and holds at 20 C; only the current_heating feature of heat reads it, elsewhere write '
                'sigma_dc / (1 + coefficient (heat_T - 293.15)). curie_temperature (heat_magnetic_curie) is a typical '
                'value, unverified.',
    summary='Non-oriented electrical steel, grade M400-50A (0.5 mm laminations): typical datasheet B-H curve, '
            'conductivity, heat and elastic data.\n\n'
            'Representative values of the grade, not a measured product. The curve saturates near 2 T.',
)
