"""Library material NIZN_FERRITE: a NiZn ferrite (initial permeability ~800) with a representative B-H table, its
very low conductivity and thermal data."""
from ._base import BH_TABLE, Material, MaterialTable


NIZN_FERRITE = Material(
    name='nizn_ferrite',
    magnetic=dict(mu_dc=800.0, curie_temperature=420.0),
    # bulk resistivity ~1e5 ohm m: practically an insulator for eddy currents
    electrical=dict(sigma_dc=1.0e-5),
    thermal=dict(k=4.0, rho=4800.0, cp_=750.0),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (20.0, 0.020), (40.0, 0.042), (60.0, 0.068), (80.0, 0.095), (100.0, 0.12), (130.0, 0.155),
        (170.0, 0.19), (230.0, 0.22), (320.0, 0.245), (500.0, 0.27), (800.0, 0.29), (1500.0, 0.31), (4000.0, 0.33),
        (10000.0, 0.345), (30000.0, 0.372), (100000.0, 0.465)),
        'Typical datasheet values, representative: DC magnetisation curve at 25 C of a NiZn ferrite of initial '
        'permeability ~800 (B ~0.29 T at 800 A/m); saturation polarisation ~0.34 T reached at the last rows')},
    description='NiZn ferrite (initial relative permeability ~800, the material class of EMI suppression cores, '
                'baluns and RF inductors up to tens of MHz) at 25 C. All values are typical datasheet values, '
                'representative of the class, not a product: the B-H table (bh_curve) is the 25 C curve (saturation '
                'falls with temperature; Curie temperature ~130-250 C by grade); mu_dc is the initial '
                'permeability (set use_library_curve false to drop the curve). The permeability is complex and '
                'falls above a few MHz (set mu_dc_loss yourself at your frequency). sigma_dc is the bulk DC value. '
                'No elastic data. '
                'curie_temperature (heat_magnetic_curie) is a typical value of a permeability ~800 grade, unverified.',
    summary='NiZn ferrite (permeability about 800, practically insulating): typical datasheet B-H curve at 25 C and '
            'heat data.\n\nRepresentative values of the material class.',
)
