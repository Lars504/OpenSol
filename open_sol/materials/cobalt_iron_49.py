"""Library material COBALT_IRON_49: annealed 49 % Co - 49 % Fe - 2 % V soft magnetic alloy with a representative B-H
table, conductivity, initial permeability, thermal and elastic data."""
from ._base import BH_TABLE, Material, MaterialTable


COBALT_IRON_49 = Material(
    name='cobalt_iron_49',
    # mu_dc: about the secant of the first table row (the initial permeability of the linear types)
    magnetic=dict(mu_dc=4000.0, curie_temperature=1213.0),
    electrical=dict(sigma_dc=2.5e6),
    thermal=dict(k=30.0, rho=8120.0, cp_=420.0, alpha=9.5e-6),
    mechanical=dict(youngs_modulus=2.07e11, poisson_ratio=0.30),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (40.0, 0.20), (60.0, 0.60), (80.0, 1.10), (100.0, 1.45), (130.0, 1.70), (180.0, 1.85),
        (300.0, 1.98), (500.0, 2.07), (1000.0, 2.15), (2000.0, 2.21), (4000.0, 2.26), (8000.0, 2.30),
        (16000.0, 2.34), (40000.0, 2.40), (100000.0, 2.49), (200000.0, 2.63)),
        'Typical datasheet values, representative: DC magnetisation curve of a 49 % Co - 49 % Fe - 2 % V alloy '
        'annealed for magnetic properties (coercivity ~40-80 A/m); saturation polarisation ~2.38 T reached at the '
        'last rows')},
    description='Cobalt-iron 49Co-49Fe-2V (the vanadium-permendur alloy class, strip or bar annealed for magnetic '
                'properties) for high-flux-density aerospace motors, actuators and pole tips, at room temperature. '
                'All values are typical datasheet values, representative of the alloy class, not a product: the B-H '
                'table (bh_curve) is a DC curve (max relative permeability ~11000 near 1.4 T; the anneal trades '
                'permeability against strength); mu_dc is its low-field secant, the initial permeability of the '
                'linear types (set use_library_curve false to drop the curve). Core loss (not held here): ~1.5-2.5 '
                'W/kg at 1.5 T, 50 Hz for 0.35 mm strip. '
                'curie_temperature (heat_magnetic_curie) is a typical value, unverified; the alloy also orders near '
                '1000 K, which the Curie law does not model.',
    summary='Cobalt-iron 49 % Co (highest-saturation soft magnetic alloy, about 2.4 T): typical datasheet B-H curve, '
            'conductivity, heat and elastic data.\n\nRepresentative values of the alloy class.',
)
