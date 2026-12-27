"""Library materials SILICON_P_DOPED / SILICON_N_DOPED: lightly doped single-crystal silicon with its DC conductivity
and Smith's piezoresistive coefficients (electric currents with the solid_currents_piezoresistive coupling, solid
mechanics, heat)."""
from ._base import Material
from .silicon import SILICON

_DESCRIPTION = (
    '{kind}-type single-crystal silicon of about {resistivity} Ohm cm (sigma_dc = 1 / rho) with the piezoresistive '
    'coefficients pi_11, pi_12, pi_44 in the cube axes (read only with the solid_currents_piezoresistive coupling; '
    'its Euler angles give the wafer orientation). Literature values: C. S. Smith, Phys. Rev. 94, 42 (1954), room '
    'temperature, as tabulated in the MEMS literature; the digits are not checked against the paper. The coefficients '
    'fall with doping above ~1e18 cm^-3 and with temperature (Kanda 1982). Elastic, thermal and dielectric data: the '
    'library silicon entry (isotropic elastic average: a [100] bar is softer, E 130 GPa, which matters only for '
    'strain-driven loads). No optical or drift-diffusion data.')

SILICON_P_DOPED = Material(
    name='silicon_p_doped',
    variant_of='silicon', variant='p-doped, 7.8 ohm cm, piezoresistive, no optical data',
    electrical=dict(eps_dc=11.7, sigma_dc=12.8, pi_11=6.6e-11, pi_12=-1.1e-11, pi_44=138.1e-11),
    thermal=dict(SILICON.thermal),
    mechanical=dict(SILICON.mechanical),
    film=dict(SILICON.film),
    description=_DESCRIPTION.format(kind='p', resistivity='7.8'),
    summary='Lightly p-doped silicon (7.8 ohm centimetre): conductivity and the stress sensitivity of its resistance '
            '(largest for shear stress), plus the silicon elastic and heat data.\n\nLiterature values, unverified '
            'digits.',
)

SILICON_N_DOPED = Material(
    name='silicon_n_doped',
    variant_of='silicon', variant='n-doped, 11.7 ohm cm, piezoresistive, no optical data',
    electrical=dict(eps_dc=11.7, sigma_dc=8.55, pi_11=-102.2e-11, pi_12=53.4e-11, pi_44=-13.6e-11),
    thermal=dict(SILICON.thermal),
    mechanical=dict(SILICON.mechanical),
    film=dict(SILICON.film),
    description=_DESCRIPTION.format(kind='n', resistivity='11.7'),
    summary='Lightly n-doped silicon (11.7 ohm centimetre): conductivity and the stress sensitivity of its resistance '
            '(largest along the crystal axes), plus the silicon elastic and heat data.\n\nLiterature values, '
            'unverified digits.',
)
