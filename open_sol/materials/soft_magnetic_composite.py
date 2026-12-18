"""Library material SOFT_MAGNETIC_COMPOSITE: pressed insulated iron powder (soft magnetic composite, ~7.45 g/cm^3)
with a representative B-H table, its low conductivity, initial permeability and thermal data."""
from ._base import BH_TABLE, Material, MaterialTable


SOFT_MAGNETIC_COMPOSITE = Material(
    name='soft_magnetic_composite',
    # mu_dc: the secant of the first table row (the initial permeability of the linear types)
    magnetic=dict(mu_dc=400.0, curie_temperature=1043.0),
    # bulk resistivity ~200 uohm m (grades 50-1000 uohm m): eddy currents only within the particles
    electrical=dict(sigma_dc=5.0e3),
    thermal=dict(k=20.0, rho=7450.0, cp_=450.0),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (200.0, 0.10), (500.0, 0.30), (1000.0, 0.62), (1500.0, 0.85), (2000.0, 1.00), (3000.0, 1.17),
        (4000.0, 1.27), (6000.0, 1.38), (10000.0, 1.50), (20000.0, 1.66), (40000.0, 1.81), (80000.0, 1.95),
        (150000.0, 2.07), (300000.0, 2.26)),
        'Typical datasheet values, representative: DC magnetisation curve of a pressed and heat-treated insulated '
        'iron-powder composite of density ~7.45 g/cm^3 (max relative permeability ~500, B ~1.5 T at 10 kA/m); '
        'saturation polarisation ~1.88 T reached at the last rows')},
    description='Soft magnetic composite: insulated iron powder pressed to ~7.45 g/cm^3 and heat treated, for '
                '3D-flux machine parts (claw poles, axial-flux and transverse-flux cores) at room temperature. All '
                'values are typical datasheet values, representative of the material class, not a product: the B-H '
                'table (bh_curve) is a DC curve (max relative permeability ~500; it varies with density, binder and '
                'heat treatment); mu_dc is the low-field secant, the initial permeability of the linear types (set '
                'use_library_curve false to drop the curve). Isotropic magnetically and thermally; sigma_dc is the '
                'bulk value (eddy currents stay inside the particles). Thermal conductivity rough (13-30 W/mK by '
                'grade). No elastic data (brittle; tensile strength only ~20-130 MPa). '
                'curie_temperature (heat_magnetic_curie) is a typical value, unverified.',
    summary='Soft magnetic composite (pressed insulated iron powder): typical datasheet B-H curve, low conductivity '
            'and heat data.\n\nRepresentative values; permeability about 500 at best.',
)
