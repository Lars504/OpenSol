"""Library material BRASS: cartridge brass 70/30 (UNS C26000) at 20 C: conductivity, thermal and elastic data."""
from ._base import Material


BRASS = Material(
    name='brass',
    electrical=dict(sigma_dc=1.6e7, resistivity_temperature_coefficient=0.0015),
    thermal=dict(k=120.0, rho=8530.0, cp_=375.0, alpha=2.0e-5),
    mechanical=dict(youngs_modulus=1.1e11, poisson_ratio=0.375),
    description='Cartridge brass 70 % Cu / 30 % Zn (UNS C26000), annealed, at 20 C for terminals, shields, '
                'induction-heating workpieces and eddy-current targets. Typical datasheet values, representative: '
                'sigma_dc ~28 % IACS (other brasses 25-37 %). The temperature coefficient of resistivity is '
                'approximate and holds at 20 C; only the current_heating feature of heat reads it, elsewhere write '
                'sigma_dc / (1 + coefficient (heat_T - 293.15)). Nonmagnetic (mu_dc unset = 1). No optical data.',
    summary='Cartridge brass 70/30 at 20 C: conductivity, heat and elastic data.\n\n'
            'Resistance rises about 0.15 % per kelvin. No optical data.',
)
