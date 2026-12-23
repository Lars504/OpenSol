"""Library material SILICON_CARBIDE_4H: single-crystal 4H-SiC with its c axis along z, thermal data per axis and the
isotropic average of its elastic constants (the crystal itself: crystal entry 'silicon_carbide_4h')."""
from ._base import Material

SILICON_CARBIDE_4H = Material(
    name='silicon_carbide_4h',
    # Li and Bradt at 25 C; k: n-type wafer, 298 K
    thermal=dict(k=420.0, k_zz=370.0, rho=3211.0, cp_=690.0, alpha=3.3e-6, alpha_zz=3.16e-6),
    mechanical=dict(youngs_modulus=4.45e11, poisson_ratio=0.164),   # Hill average of the crystal entry's c_ij
    description='4H silicon carbide single crystal, c axis along z, at room temperature. Elastic data: isotropic '
                '(Hill) average of the constants of Kamitani et al., J. Appl. Phys. 82, 3152 (1997) (Brillouin '
                "scattering); the crystal itself (473 GPa in the basal plane, 544 GPa along c): add the entry "
                "{'model': 'crystal', 'crystal': 'silicon_carbide_4h', ...}. alpha: X-ray data of Li and Bradt (1986), "
                '20-1000 C; as an '
                'expression of temperature: alpha 3.21e-6 + 3.56e-9 t - 1.62e-12 t^2, alpha_zz 3.09e-6 + 2.63e-9 t - '
                '1.08e-12 t^2 with t = heat_T - 273.15; dilatometry finds less near room temperature (below 2.4e-6 '
                '1/K). k: Wolfspeed data of n-type wafers at 298 K (measured values scatter with doping and method), '
                'falling with temperature. cp: the 6H value (Ioffe database). An '
                'off-cut wafer (usually 4 degrees) is slightly tilted. No optical data and no strength data.',
    summary='Silicon carbide 4H crystal (power devices, resonators) with its crystal axis along z: stiffness, thermal '
            'expansion and heat data at room temperature.\n\nThe stiffness is an average over directions; add the '
            'crystal entry for the real one.')
