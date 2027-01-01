"""Library material ALUMINUM_1350: electrical-conductor aluminium 1350 (EC grade, annealed) at 20 C: conductivity,
thermal and elastic data for windings, bus bars and cage rotors."""
from ._base import Material


ALUMINUM_1350 = Material(
    name='aluminum_1350',
    variant_of='aluminum', variant='conductor grade, no optical data',
    electrical=dict(sigma_dc=3.58e7, resistivity_temperature_coefficient=0.00403),
    thermal=dict(k=234.0, rho=2705.0, cp_=900.0, alpha=2.38e-5),
    mechanical=dict(youngs_modulus=6.9e10, poisson_ratio=0.33),
    description='Electrical-conductor aluminium 1350 (EC, >= 99.5 % Al), annealed (-O), at 20 C for windings, bus '
                'bars, cable conductors and cage rotors of the magnetic, electric-current and heat physics. Typical '
                'datasheet values, representative: sigma_dc is 61.8 % IACS (H19 wire ~61.0 %; die-cast rotor alloys '
                'are lower, ~40-55 %). The temperature coefficient of resistivity holds at 20 C; only the '
                'current_heating feature of heat reads it, elsewhere write sigma_dc / (1 + coefficient (heat_T - '
                '293.15)) for a heated part. Nonmagnetic (mu_dc unset = 1). No optical data (the plain aluminum entry '
                'holds the optical pole).',
    summary='Conductor aluminium 1350 at 20 C (61.8 % IACS): conductivity, heat and elastic data for windings and '
            'bus bars.\n\nResistance rises 0.40 % per kelvin. No optical data.',
)
