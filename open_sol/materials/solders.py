"""Library materials SOLDER_SAC305, SOLDER_SN63PB37 and SOLDER_AU80SN20: elastic, thermal and strength data at 25 C of
three solder alloys (no creep or viscoplastic constants)."""
from ._base import Material, StrengthData

_INELASTIC = ('Room temperature is a high homologous temperature for this alloy: it creeps, so an elastic model '
              'overstates the stress of slow thermal cycles; the entry holds no creep or viscoplastic constants.')

SOLDER_SAC305 = Material(
    name='solder_sac305',
    thermal=dict(k=58.7, rho=7370.0, cp_=232.0, alpha=2.0e-5),
    # 61251 - 58.5 T [MPa] at 298.15 K
    mechanical=dict(youngs_modulus=4.38e10, poisson_ratio=0.36),
    description='Lead-free solder Sn96.5Ag3.0Cu0.5 (melts at 217-220 C), bulk, at 25 C. Elastic data and alpha: '
                'Schubert et al., Proc. 53rd ECTC (2003), 603, SnAgCu; E as an expression of temperature: 6.1251e10 - '
                '5.85e7 * heat_T Pa (about 220-400 K). The digits are quoted from memory of that paper and were not '
                'checked against it; an acoustic measurement on Sn-3.5Ag gives 49 GPa. '
                'Density and cp: Kester data sheet; k: MG Chemicals data sheet (57-61 W/(m K) between sources). '
                f'Single joints are a few anisotropic tin grains. {_INELASTIC}',
    summary='Lead-free solder SAC305 at room temperature: stiffness, thermal expansion and heat data.\n\n'
            'Solder creeps already at room temperature; this entry is elastic only.',
    strength=StrengthData(
        condition='bulk solder, tension at room temperature (strain rate not stated)', yield_strength=2.2e7,
        tensile_strength=3.96e7,
        uncertainty='strongly rate and temperature dependent and ageing lowers it: data sheets give yield 22-26 MPa '
                    'and tensile 30-40 MPa',
        reference='Indium Corporation data sheet of Indalloy 256 (SAC305)'))

SOLDER_SN63PB37 = Material(
    name='solder_sn63pb37',
    thermal=dict(k=50.0, rho=8400.0, cp_=190.0, alpha=2.45e-5),
    # 75842 - 152 T [MPa] at 298.15 K
    mechanical=dict(youngs_modulus=3.05e10, poisson_ratio=0.35),
    description='Eutectic tin-lead solder Sn63Pb37 (melts at 183 C), bulk, at 25 C. Elastic data and alpha: Schubert '
                'et al., Proc. 53rd ECTC (2003), 603, SnPb; E as an expression of temperature: 7.5842e10 - 1.52e8 * '
                'heat_T Pa (about 220-400 K). The digits are quoted from memory of that paper and were not checked '
                'against it; a solder maker lists 31.5 GPa, NIST quotes 24e-6 1/K. Density: Stannol data sheet; k: '
                'solder alloy tables; cp: MakeItFrom alloy table (the mass average of tin and lead '
                f'gives the same). {_INELASTIC}',
    summary='Eutectic tin-lead solder at room temperature: stiffness, thermal expansion and heat data.\n\n'
            'Solder creeps already at room temperature; this entry is elastic only.',
    strength=StrengthData(
        condition='as-fabricated bulk solder, tension at room temperature (strain rate not stated)',
        yield_strength=2.7e7, tensile_strength=3.1e7,
        uncertainty='strongly rate and temperature dependent',
        reference='MakeItFrom alloy table, Sn63Pb37 (ISO solder alloy 101)'))

SOLDER_AU80SN20 = Material(
    name='solder_au80sn20',
    thermal=dict(k=57.0, rho=14510.0, cp_=150.0, alpha=1.6e-5),
    mechanical=dict(youngs_modulus=5.9e10, poisson_ratio=0.405),
    description='Eutectic gold-tin solder Au80Sn20 (weight percent, melts at 280 C) at 20 C. Density, k, alpha and '
                "Young's modulus: Chip Quik and Knowles data sheets; the modulus scatters (68 GPa in the Technic data "
                'sheet, 51 GPa for a sputtered film, 71-83 GPa for rapidly solidified foil). The Poisson ratio is the '
                'one simulations commonly use, quoted from memory (a sputtered film was measured at 0.288). cp is no '
                'measurement: the mass average of gold and tin (it matters only in transient heating). A hard solder: '
                'little plasticity at room temperature, but it creeps when hot (no constants here).',
    summary='Gold-tin solder (80/20) at room temperature: stiffness, thermal expansion and heat data.\n\n'
            'A hard, strong die-attach solder: it passes stress on to the chip instead of yielding.',
    strength=StrengthData(
        condition='bulk eutectic solder, tension at 20 C', tensile_strength=2.75e8,
        uncertainty='depends on the solidification structure; no yield strength in the source; lower when hot',
        reference='Technic data sheet Elevate AuSn 8020 and Chip Quik data sheet (40000 psi)'))
