"""Library material CONSTANTAN: Cu55Ni45 resistance / thermocouple alloy near room temperature (electric currents with
the Seebeck coefficient, heat)."""
from ._base import Material


CONSTANTAN = Material(
    name='constantan',
    electrical=dict(sigma_dc=2.04e6, seebeck=-3.5e-5),
    thermal=dict(k=21.0, rho=8900.0, cp_=390.0),
    description='Constantan (Cu55Ni45, the negative leg of type T / J / E thermocouples) near 20 C for thermocouple '
                'and precision-resistor models of the electric-current and heat physics; seebeck is read only with '
                'the thermoelectric couplings (heat_currents_seebeck). Typical handbook values, representative and '
                'unverified against a cited source: the absolute Seebeck coefficient is about -35 to -40 uV/K near '
                'room temperature and falls in magnitude toward low temperature (a type T couple against copper gives '
                'about 40 uV/K at 20 C); the resistivity is nearly independent of temperature. No optical or '
                'mechanical data.',
    summary='Constantan (Cu55Ni45) at 20 C: conductivity, Seebeck coefficient and heat data for thermocouples.\n\n'
            'Typical, unverified values.',
)
