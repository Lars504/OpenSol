"""Library material COPPER: annealed copper at 20 C (100 % IACS conductivity), thermal and elastic data for coils,
bus bars and eddy-current conductors."""
from ._base import Material, StrengthData


COPPER = Material(
    name='copper',
    electrical=dict(sigma_dc=5.80e7, seebeck=1.8e-6, resistivity_temperature_coefficient=0.00393),
    thermal=dict(k=391.0, rho=8890.0, cp_=385.0, alpha=1.7e-5),
    mechanical=dict(youngs_modulus=1.15e11, poisson_ratio=0.33),
    description='Annealed copper (ETP / OF, UNS C10100-C11000) at 20 C for coils, windings, bus bars and eddy-current '
                'conductors of the magnetic, electric-current and heat physics. Typical datasheet values, '
                'representative: sigma_dc is the International Annealed Copper Standard (100 % IACS at 20 C); '
                'hard-drawn wire ~97 % IACS. The temperature coefficient of resistivity holds at 20 C; only the '
                'current_heating feature of heat reads it, elsewhere write sigma_dc / (1 + coefficient (heat_T - '
                '293.15)) for a heated part. The absolute Seebeck coefficient (read only with the thermoelectric '
                'couplings) is a typical room-temperature value, unverified against a cited source. Nonmagnetic (mu_dc '
                'unset = 1). No optical data (use gold / silver / aluminum or your own poles for optics).',
    summary='Annealed copper at 20 C (100 % IACS): conductivity, heat and elastic data for coils and conductors.\n\n'
            'Resistance rises 0.39 % per kelvin. No optical data.',
    strength=StrengthData(
        condition='bulk copper C11000, annealed (OS050 temper), tension at 20 C, 0.5 % extension under load',
        yield_strength=6.9e7, tensile_strength=2.2e8, temperature=293.0,
        uncertainty='quoted from memory of the handbook table; cold work raises the yield strength several times; '
                    'plated films are stronger by grain size and thickness (tensile strength of one plated film: '
                    '240 MPa)',
        reference='Copper Development Association, UNS C11000 temper table'),
)
