"""Library material POLYSILICON: LPCVD polycrystalline silicon of surface-micromachined parts, elastic and strength
data."""
from ._base import Material, StrengthData

POLYSILICON = Material(
    name='polysilicon',
    # rho and alpha of the silicon crystal (cubic: it expands alike in every direction, grains do not matter)
    mechanical=dict(youngs_modulus=1.69e11, poisson_ratio=0.22, rho=2329.0, alpha=2.6e-6),
    electrical=dict(eps_dc=11.7),
    description='Polycrystalline silicon of the MUMPs surface-micromachining process (LPCVD) at room temperature. '
                'Elastic data: Sharpe, Yuan, Vaidyanathan and Edwards, Proc. IEEE MEMS 1997: 169 +- 6 GPa, 0.22 +- '
                '0.011 (narrower specimens of the same group 142 GPa). Density and expansion: those of crystalline '
                'silicon. No thermal conductivity set: it depends on grain size and doping (13.8 W/(m K) as grown and '
                '22 W/(m K) recrystallised, undoped: Uma et al. 2001). No sigma_dc: it depends on the '
                'doping. Built-in stress: set initial_stress_*.',
    summary='Polycrystalline silicon film of micromachined parts: stiffness, density and thermal expansion.\n\n'
            'Heat and electric conductivity depend on doping and grain size: set those of your process.',
    strength=StrengthData(
        condition='MUMPs film, tensile test at room temperature (mean fracture stress)',
        tensile_strength=1.2e9,
        uncertainty='+- 0.15 GPa over 48 tests of five sets; depends on process and specimen size; a fracture '
                    'probability follows from Weibull statistics, not from one number',
        reference='Sharpe, Yuan, Vaidyanathan and Edwards, Proc. IEEE MEMS 1997'))
