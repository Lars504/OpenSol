"""Field vocabulary of electromigration: every field is one value per element, 0 in materials without migration."""
from ...core.renderer import FieldInfo

STRESS, ATOM_FLUX = 'migration_stress', 'atom_flux_abs'
STRESS_DIFFUSIVITY, TEMPERATURE = 'stress_diffusivity', 'migration_temperature'
FIELD_INFOS = {info.name: info for info in (
    FieldInfo(STRESS, 'Hydrostatic stress of the metal (tension > 0)', unit='Pa', signed=True, cmap='RdBu_r',
              primary=True),
    FieldInfo(ATOM_FLUX, 'Atom flux', unit='1/(m^2 s)', cmap='viridis'),
    FieldInfo(STRESS_DIFFUSIVITY, 'Stress diffusivity', unit='m^2/s', cmap='viridis'),
    FieldInfo(TEMPERATURE, 'Temperature of the migration laws', unit='K', cmap='inferno'),
)}
