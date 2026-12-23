"""London superconductors in the harmonic A types (london.py): the setting and material Params, validation, scalar names
and memory items magnetic_fields_ac and magnetic_fields_ac_3d share. Imports no cupy."""
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES
from ...model.definition_helpers import evaluates_to, optional_material_param, selected_material_data
from ...model.schema import Issue, Param
from .london import KINETIC_SCALARS, LONDON_ARRAY, SUPERCONDUCTIVITY_SETTING

LAYER_HINT_2D = ' (or use a thin_layer with london_depth for a film without a coil)'   # not in magnetic_fields_ac_3d
SUPERCONDUCTIVITY_PARAM = Param(
    SUPERCONDUCTIVITY_SETTING, 'bool', False, label='Superconductors',
    help='Off (default): the material property london_depth is not read. On: materials with london_depth lambda > 0 '
         'carry the London supercurrent J_s = E / (j omega mu0 lambda^2) beside the normal current sigma_dc E (the '
         'eddy term becomes (j omega sigma_dc + 1 / (mu0 lambda^2)) A): fields decay over lambda, solid coils and '
         'impedance_matrix see the kinetic inductance of the carriers, and the scalars kinetic_energy (time average, '
         'int mu0 lambda^2 |J_s|^2 / 4 dV; L |I|^2 / 4 = energy + kinetic_energy of one driven current) and '
         'kinetic_fraction = kinetic_energy / (energy + kinetic_energy) join the outputs. With sigma_dc = 0 the '
         'result does not depend on the frequency: any frequency gives the static London solution. Resolve lambda '
         'with the mesh' + LAYER_HINT_2D + '. A superconductor without a coil holds zero fluxoid: its current closes '
         'at infinity (planar) or around the ring; a strip with open ends is a solid coil of current 0. Local law: no '
         'vortices, no critical current, no anomalous skin effect.',
    tip='Lets materials with a London penetration depth carry current without resistance: they expel the magnetic '
        'field and their moving charges add a kinetic inductance.\n\n'
        'Turn it on for superconducting films, striplines, resonators and photon detectors; leave it off for ordinary '
        'metals.')
LONDON_HELP = (
    'Read only with the setting superconductivity. lambda > 0: superconducting, J_s = -A / (mu0 lambda^2) in the '
    'local gauge; unset or 0: normal. sigma_dc is then the normal-fluid conductivity sigma_1 (the loss; 0: '
    'lossless). Temperature: an expression of parameters or heat_T, e.g. the two-fluid lambda_0 / sqrt(1 - (T / '
    'T_c)**4), which must return 0 above T_c (where(heat_T < T_c, ..., 0)); dirty films: core.superconducting_film '
    'dirty_limit_depth of the normal conductivity and the gap.')
LONDON_TIP = ('How deep a magnetic field reaches into the superconductor; empty means the material is not '
              'superconducting.\n\nMeasured film values are usually 50 to 500 nm and grow towards the critical '
              'temperature.')
LONDON_MATERIAL_PARAM = optional_material_param(LONDON_ARRAY, 'London penetration depth', 'm', (LONDON_ARRAY,), 0.0,
                                                LONDON_HELP, LONDON_TIP)
LAYER_LONDON_PARAM = Param(
    LONDON_ARRAY, 'float', 0.0, label='London penetration depth', unit='m', min=0.0,
    help='lambda > 0: a superconducting film, gamma^2 = 1 / lambda^2 + j omega mu0 sigma through its thickness (any '
         'd / lambda; conductivity sigma is then the normal fluid, 0: lossless); needs relative_permeability 1 and the '
         'physics setting superconductivity. 0: a normal sheet.',
    tip='Penetration depth of a superconducting film; 0 for an ordinary metal.\n\nSet the conductivity to 0 for a '
        'film without loss.')


def kinetic_scalar_names(settings_values) -> tuple:
    """KINETIC_SCALARS with the setting superconductivity on, else ()."""
    return KINETIC_SCALARS if settings_values.get(SUPERCONDUCTIVITY_SETTING) else ()


def sets_london_depth(properties, parameters) -> bool:
    """A material's properties give a london_depth other than 0 (True for an expression that is no plain number)."""
    return evaluates_to(properties.get(LONDON_ARRAY), parameters, lambda value: value != 0.0)


def london_issues(vctx, physics_spec, settings_values, type_name) -> list:
    """superconductivity off beside a london_depth (warning: the material is then its sigma_dc only); on without any
    (info)."""
    names = [material.name for material, properties, _ in selected_material_data(vctx.spec)
             if sets_london_depth(properties, vctx.parameters)]
    path = ('physics', physics_spec.name)
    if settings_values.get(SUPERCONDUCTIVITY_SETTING):
        thin = any(feature.enabled and feature.type == 'thin_layer' and isinstance(feature.params, dict)
                   and evaluates_to(feature.params.get(LONDON_ARRAY), vctx.parameters, lambda value: value != 0.0)
                   for feature in physics_spec.features)
        return [] if names or thin else [
            Issue('info', path, f"{type_name} '{physics_spec.name}': superconductivity is on, but nothing sets "
                                'london_depth > 0: every conductor is a normal one')]
    return [Issue('warning', ('material', name),
                  f"material '{name}' sets london_depth, which {type_name} '{physics_spec.name}' ignores with the "
                  'setting superconductivity off: it solves the material as a normal conductor of sigma_dc')
            for name in names]


def london_memory_items(settings_values, items, components) -> tuple:
    """Host items of superconductivity (both AC types): 1 / (mu0 lambda^2) (float64) and the complex admittivity
    (complex128) of `components` per item; () when off."""
    if not settings_values.get(SUPERCONDUCTIVITY_SETTING):
        return ()
    return (('superconductors: London stiffness and complex admittivity (host float64 / complex128)',
             (FLOAT64_BYTES + components * COMPLEX128_BYTES) * int(items)),)
