"""Library material PURE_IRON: annealed commercially pure iron (soft magnetic iron) with a representative B-H table,
conductivity, initial permeability, thermal and elastic data."""
from ._base import BH_TABLE, Material, MaterialTable


PURE_IRON = Material(
    name='pure_iron',
    # mu_dc: about the secant of the first table row (the initial permeability of the linear types)
    magnetic=dict(mu_dc=2000.0, curie_temperature=1043.0),
    electrical=dict(sigma_dc=1.0e7, resistivity_temperature_coefficient=0.006),
    thermal=dict(k=80.0, rho=7870.0, cp_=449.0, alpha=1.18e-5),
    mechanical=dict(youngs_modulus=2.11e11, poisson_ratio=0.29),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (40.0, 0.10), (60.0, 0.30), (80.0, 0.55), (100.0, 0.75), (130.0, 0.95), (170.0, 1.10),
        (250.0, 1.25), (400.0, 1.38), (700.0, 1.48), (1200.0, 1.56), (2500.0, 1.65), (5000.0, 1.75),
        (10000.0, 1.87), (20000.0, 1.99), (50000.0, 2.15), (100000.0, 2.25), (200000.0, 2.39)),
        'Typical datasheet values, representative: DC magnetisation curve of annealed commercially pure (>= 99.8 %) '
        'soft magnetic iron (coercivity ~60-80 A/m); saturation polarisation ~2.15 T reached at the last rows')},
    description='Annealed commercially pure iron (>= 99.8 % Fe, soft magnetic iron for pole pieces, relay cores and '
                'magnetic shields) at room temperature. All values are typical datasheet values, representative, not a '
                'measured product: the B-H table (bh_curve) is a DC curve of fully annealed iron (max relative '
                'permeability ~6000 near 0.75 T; machining and cold work lower it several-fold until re-annealed); '
                'mu_dc is its low-field secant, the initial permeability of the linear types (set use_library_curve '
                'false to drop the curve). The temperature coefficient of resistivity is approximate and holds at 20 '
                'C; only the current_heating feature of heat reads it, elsewhere write sigma_dc / (1 + coefficient '
                '(heat_T - 293.15)). curie_temperature (heat_magnetic_curie) is a typical value, unverified.',
    summary='Annealed pure iron (soft magnetic iron): typical datasheet B-H curve, conductivity, heat and elastic '
            'data.\n\nRepresentative values; machining lowers the permeability until the part is annealed again.',
)
