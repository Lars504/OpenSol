"""Library material STAINLESS_STEEL_304: austenitic (nonmagnetic) stainless steel 304 at 20 C: conductivity, thermal
and elastic data."""
from ._base import Material, StrengthData


STAINLESS_STEEL_304 = Material(
    name='stainless_steel_304',
    electrical=dict(sigma_dc=1.39e6, resistivity_temperature_coefficient=0.001),
    thermal=dict(k=16.2, rho=8000.0, cp_=500.0, alpha=1.73e-5),
    mechanical=dict(youngs_modulus=1.93e11, poisson_ratio=0.29),
    description='Austenitic stainless steel 304 (1.4301, 18 % Cr / 8 % Ni), annealed, at 20 C for housings, sleeves, '
                'retaining cans, vacuum and cryogenic parts and induction-heating loads. Typical datasheet values, '
                'representative: resistivity ~72 uohm cm. The temperature coefficient of resistivity is approximate '
                'and holds at 20 C; only the current_heating feature of heat reads it, elsewhere write sigma_dc / (1 + '
                'coefficient (heat_T - 293.15)). Nonmagnetic when annealed (relative permeability ~1.005, mu_dc unset '
                '= 1); cold work and welds form martensite / ferrite with permeability up to ~1.5-5 (set mu_dc '
                'yourself). No optical data.',
    summary='Stainless steel 304 (nonmagnetic, annealed) at 20 C: conductivity, heat and elastic data.\n\n'
            'Cold-worked parts can become slightly magnetic. No optical data.',
    strength=StrengthData(
        condition='sheet and plate, annealed, tension at room temperature, 0.2 % offset', yield_strength=2.05e8,
        tensile_strength=5.15e8,
        uncertainty='specified minima, quoted from memory of the standard: typical values are higher, cold-worked '
                    'grades several times stronger',
        reference='ASTM A240, type 304 minima'),
)
