"""Library materials BISMUTH_TELLURIDE_N / _P: n- and p-type Bi2Te3 alloys near room temperature, the legs of
Peltier coolers and thermoelectric generators (electric currents with the Seebeck coefficient, heat)."""
from ._base import Material

_DESCRIPTION = (
    '{kind}-type bismuth telluride alloy ({alloy}) for the legs of Peltier coolers and thermoelectric generators near '
    'room temperature, read by electric_currents (sigma_dc, seebeck: with the heat_currents_seebeck / '
    'currents_heat_peltier couplings) and heat. Typical values of commercial zone-melted / sintered material at about '
    '300 K, representative only and unverified against a cited datasheet: S, sigma and k vary by tens of percent with '
    'doping, processing and orientation (anisotropic crystals; the values are isotropic), and S, sigma and k all '
    'depend on temperature (figure of merit ZT ~0.8-1 at 300 K): write seebeck, sigma_dc and k as expressions of '
    'heat_T for a wide temperature span. No optical, mechanical or thermal-expansion data.')

BISMUTH_TELLURIDE_N = Material(
    name='bismuth_telluride_n',
    electrical=dict(sigma_dc=1.0e5, seebeck=-2.0e-4),
    thermal=dict(k=1.5, rho=7700.0, cp_=154.0),
    description=_DESCRIPTION.format(kind='n', alloy='Bi2Te3-xSex'),
    summary='n-type bismuth telluride near room temperature: typical conductivity, negative Seebeck coefficient and '
            'heat data for thermoelectric legs.\n\nTypical, unverified values.',
)

BISMUTH_TELLURIDE_P = Material(
    name='bismuth_telluride_p',
    electrical=dict(sigma_dc=1.0e5, seebeck=2.0e-4),
    thermal=dict(k=1.5, rho=7700.0, cp_=154.0),
    description=_DESCRIPTION.format(kind='p', alloy='BixSb2-xTe3'),
    summary='p-type bismuth telluride near room temperature: typical conductivity, positive Seebeck coefficient and '
            'heat data for thermoelectric legs.\n\nTypical, unverified values.',
)
