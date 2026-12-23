"""Field vocabulary of moisture_transport: every field is one value per element (0 in materials without water uptake),
as the concentration jumps between materials."""
from ...core.renderer import FieldInfo

CONCENTRATION, VAPOUR_PRESSURE, HUMIDITY = 'water_concentration', 'vapour_pressure', 'relative_humidity'
TEMPERATURE = 'moisture_temperature'
FIELD_INFOS = {info.name: info for info in (
    FieldInfo(CONCENTRATION, 'Dissolved water per volume', unit='kg/m^3', cmap='Blues', primary=True),
    FieldInfo(VAPOUR_PRESSURE, 'Vapour pressure in equilibrium with the dissolved water', unit='Pa', cmap='viridis'),
    FieldInfo(HUMIDITY, 'Relative humidity of the dissolved water (= wetness C / C_sat)', unit='1', cmap='Blues'),
    FieldInfo(TEMPERATURE, 'Temperature of the moisture laws', unit='K', cmap='inferno'),
)}
RECORDED = {CONCENTRATION: 'kg/m^3', VAPOUR_PRESSURE: 'Pa', HUMIDITY: '1'}   # by the records
