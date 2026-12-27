"""Library material WATER_MICROWAVE: liquid water at 20 C for the quasi-static electric types up to microwave
frequencies: a single Debye relaxation of the permittivity (electric_currents_ac), thermal and viscosity data."""
from ._base import Material
from .water import WATER


WATER_MICROWAVE = Material(
    name='water_microwave',
    variant_of='water', variant='dielectric relaxation up to microwaves, no optical data',
    # eps_dc = the static eps_s; eps_inf = eps_dc - relaxation_delta_eps (single Debye: relaxation_alpha / _beta unset)
    electrical=dict(sigma_dc=5.5e-6, eps_dc=80.2, relaxation_delta_eps=74.6, relaxation_tau=9.4e-12),
    # the plain entry's 20 C values (no dndT: this entry has no optical data)
    thermal={key: WATER.thermal[key] for key in ('k', 'rho', 'cp_', 'alpha')},
    fluid=dict(WATER.fluid),
    description='Pure liquid water at 20 C with its dielectric relaxation (one Debye term, read by '
                'electric_currents_ac): static permittivity, high-frequency permittivity and relaxation time of the '
                'order reported in the dielectric literature for 20 C (e.g. U. Kaatze, J. Chem. Eng. Data 34, 371, '
                '1989; digits representative, not checked against the source). The single Debye term holds from DC '
                'to some tens of GHz (a second, faster relaxation and the far-infrared bands are left out); the '
                'relaxation time falls with temperature (a few % per K near 20 C): write relaxation_tau as an '
                'expression of heat_T for heating runs. sigma_dc is pure water (salt water conducts orders of '
                'magnitude more: set sigma_dc). No optical data (the plain water entry holds the 1.55 um values); '
                'electric_currents_transient refuses the relaxation (no time-domain dispersion yet).',
    summary='Liquid water at 20 degrees Celsius for alternating electric fields up to microwave frequencies: its '
            'permittivity falls from about 80 to about 6 across some tens of gigahertz, where it absorbs strongly.\n\n'
            'No optical values; use Water for light.',
)
