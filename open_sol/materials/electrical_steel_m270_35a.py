"""Library material ELECTRICAL_STEEL_M270_35A: non-oriented 0.35 mm electrical steel of grade M270-35A (EN 10106) with
a representative B-H table, conductivity, initial permeability, thermal and elastic data."""
from ._base import BH_TABLE, Material, MaterialTable


ELECTRICAL_STEEL_M270_35A = Material(
    name='electrical_steel_m270_35a',
    # mu_dc: about the secant of the first table row (the initial permeability of the linear types)
    magnetic=dict(mu_dc=2300.0, curie_temperature=1013.0),
    electrical=dict(sigma_dc=1.9e6, resistivity_temperature_coefficient=0.001),
    thermal=dict(k=25.0, rho=7650.0, cp_=490.0, alpha=1.2e-5),
    mechanical=dict(youngs_modulus=2.0e11, poisson_ratio=0.29),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (35.0, 0.10), (50.0, 0.25), (60.0, 0.40), (70.0, 0.55), (80.0, 0.70), (95.0, 0.85),
        (115.0, 1.00), (145.0, 1.10), (200.0, 1.20), (300.0, 1.30), (500.0, 1.40), (1000.0, 1.50), (2000.0, 1.58),
        (2500.0, 1.61), (5000.0, 1.71), (10000.0, 1.82), (20000.0, 1.92), (50000.0, 2.04), (100000.0, 2.11),
        (200000.0, 2.24)),
        'Typical datasheet values, representative: DC (anhysteretic-like) magnetisation curve of a fully processed '
        'non-oriented 0.35 mm M270-35A grade (EN 10106: P1.5/50 <= 2.70 W/kg, J2500 >= 1.60 T), averaged over '
        'rolling and transverse directions; saturation polarisation ~1.99 T reached at the last rows')},
    description='Non-oriented fully processed electrical steel (about 3 % Si), grade M270-35A (EN 10106, 0.35 mm), for '
                'magnetic, eddy-current and heat models of motor / transformer laminations at room temperature. All '
                'values are typical datasheet values, representative of the grade, not a measured product: the B-H '
                'table (bh_curve) is a DC curve averaged over rolling and transverse direction (max relative '
                'permeability ~7000 near 0.85 T); mu_dc is its low-field secant, the initial permeability of linear '
                'models (set mu_dc yourself for a linear model at a working flux density near 1-1.5 T, ~1000-4000, or '
                'set use_library_curve false to drop the curve). sigma_dc is the sheet value: a 2D model whose cross '
                'section cuts the stack needs the stack conductivity (insulated laminations carry no eddy current '
                'across the stack), a homogenised stack an effective value. Core loss (not held here): P1.5/50 '
                '~2.4-2.7 W/kg (feed the core_loss feature its own coefficients). Thermal conductivity in-plane; '
                'across a stack ~1-3 W/mK. The temperature coefficient of resistivity is approximate and holds at 20 '
                'C; only the current_heating feature of heat reads it, elsewhere write sigma_dc / (1 + coefficient '
                '(heat_T - 293.15)). curie_temperature (heat_magnetic_curie) is a typical value, unverified.',
    summary='Non-oriented electrical steel, grade M270-35A (0.35 mm laminations): typical datasheet B-H curve, '
            'conductivity, heat and elastic data.\n\n'
            'Representative values of the grade, not a measured product. The curve saturates near 2 T.',
)
