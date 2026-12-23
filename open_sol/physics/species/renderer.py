"""Field vocabulary of species_transport: the concentration of each species (nodal, drawn in its own domain only) and
the velocity that carries them (per element, as prescribed or coupled, before the balance correction)."""
from ...core.renderer import FieldInfo

MAX_SPECIES = 4
CONCENTRATIONS = tuple(f'concentration_{number}' for number in range(1, MAX_SPECIES + 1))
VELOCITIES = ('carrier_velocity_x', 'carrier_velocity_y')
CONCENTRATION_UNIT = 'mol/m^3'


def species_field_infos(n_species) -> dict:
    """FieldInfo per field of an instance with n_species species, species 1 first."""
    infos = {name: FieldInfo(name, f'Concentration of species {number}', unit=CONCENTRATION_UNIT, cmap='viridis',
                             primary=number == 1)
             for number, name in enumerate(CONCENTRATIONS[:n_species], 1)}
    for name, axis in zip(VELOCITIES, ('x (r)', 'y (z)')):
        infos[name] = FieldInfo(name, f'Velocity of the liquid or gas, {axis}', unit='m/s', signed=True, cmap='RdBu_r')
    return infos


ALL_FIELD_INFOS = species_field_infos(MAX_SPECIES)   # PhysicsType.output_fields / state_fields
