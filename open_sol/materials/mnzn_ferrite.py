"""Library material MNZN_FERRITE: a MnZn power ferrite (initial permeability ~2200) with a representative B-H table at
25 C, its low conductivity and thermal data."""
from ._base import BH_TABLE, Material, MaterialTable


MNZN_FERRITE = Material(
    name='mnzn_ferrite',
    magnetic=dict(mu_dc=2200.0, curie_temperature=490.0),
    # bulk resistivity ~5 ohm m (power grades 1-10 ohm m)
    electrical=dict(sigma_dc=0.2),
    thermal=dict(k=4.0, rho=4800.0, cp_=750.0),
    tables={BH_TABLE: MaterialTable.of_kind(BH_TABLE, (
        (0.0, 0.0), (10.0, 0.028), (20.0, 0.058), (30.0, 0.095), (40.0, 0.14), (50.0, 0.19), (65.0, 0.26),
        (80.0, 0.31), (100.0, 0.35), (130.0, 0.385), (170.0, 0.415), (250.0, 0.44), (400.0, 0.46), (700.0, 0.475),
        (1200.0, 0.49), (3000.0, 0.505), (10000.0, 0.525), (30000.0, 0.56), (100000.0, 0.65)),
        'Typical datasheet values, representative: DC magnetisation curve at 25 C of a MnZn power ferrite of '
        'initial permeability ~2200 (B ~0.49 T at 1200 A/m); saturation polarisation ~0.52 T reached at the last '
        'rows')},
    description='MnZn power ferrite (initial relative permeability ~2200, the material class of transformer and '
                'inductor cores of switched-mode supplies at 25-500 kHz) at 25 C. All values are typical datasheet '
                'values, representative of the class, not a product: the B-H table (bh_curve) is the 25 C curve; '
                'saturation falls with temperature (B ~0.39 T at 1200 A/m and 100 C: write the curve or mu_dc '
                'yourself for a hot core, or set use_library_curve false). mu_dc is the initial permeability. '
                'sigma_dc is the bulk DC value; the effective conductivity rises and the permeability gets an '
                'imaginary part with frequency (set mu_dc_loss yourself, ~10-200 rising with frequency); the '
                'dielectric constant at low frequency is huge (~1e4-1e5, not set). Core loss (not held here): '
                '~300-400 kW/m^3 at 100 kHz, 200 mT, 100 C. No elastic data. '
                'curie_temperature (heat_magnetic_curie) is a typical value of the class (~470-520 K by grade), '
                'unverified.',
    summary='MnZn power ferrite (permeability about 2200): typical datasheet B-H curve at 25 C, its low conductivity '
            'and heat data.\n\n'
            'Representative values of the material class; saturation drops by about a fifth at 100 C.',
)
