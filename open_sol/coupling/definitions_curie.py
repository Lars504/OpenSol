"""Temperature-dependent magnetic materials (heat -> magnetic): heat_magnetic_curie, the Curie law of
physics/magnetic/curie.py applied per element / cell at the heat temperature to the magnetic types of
MAGNETIC_TYPE_NAMES on the same mesh (a same-mesh material writer; the H formulation and magnetostrictive_vibration
have no law and list curie_temperature in their ignored_material_properties); discovered and registered by
definitions.register."""
from ..model.definition_helpers import dynamic_material_values, evaluates_to, plain_number, selected_material_data
from ..model.schema import CouplingType, Issue, Param
from ..physics.magnetic.curie import SCALED_ARRAYS, CurieTemperatureWriter
from ..physics.magnetic.materials import (CURIE_ARRAYS, CURIE_DEFAULT_REFERENCE_TEMPERATURE,
                                          CURIE_REFERENCE_TEMPERATURE, CURIE_TEMPERATURE, CURIE_WRITTEN_ARRAYS)
from .definitions import HEAT_TYPE_NAME
from .index_terms import after_source_step

CURIE_COUPLING_NAME = 'heat_magnetic_curie'   # = physics.magnetic.definition_curie.CURIE_COUPLING (not imported)
# = the physics.magnetic type names (not imported here)
MAGNETIC_TYPE_NAMES = ('magnetostatics', 'magnetic_fields_ac', 'magnetic_fields_transient', 'magnetostatics_3d',
                       'magnetic_fields_ac_3d', 'magnetic_fields_transient_3d')
# couplings that rewrite the same magnetic arrays (= definitions_magnetoelastic / _law names, not imported)
_OTHER_WRITERS = ('solid_magnetic_stress_permeability', 'solid_magnetic_magnetoelastic')
# material properties whose arrays the law scales (a state-dependent expression of one would race the writer)
_SCALED_PROPERTIES = ('mu_dc', *SCALED_ARRAYS)


# ---- create callback (worker thread, GPU) ----
def _create_curie(ctx, coupling_spec, values, every):
    entities = list(values.get('entities') or ())
    mask = ctx.domain_mask(entities) if entities else None
    return CurieTemperatureWriter(coupling_spec.name, ctx.domain.materials, mask, coupling_spec.source,
                                  coupling_spec.target, every, after_source_step(ctx, coupling_spec, every))


# ---- validation (CPU only) ----
def _validate_curie(vctx, coupling_spec, values):
    """Per selected material with curie_temperature: error for Jiles-Atherton (ja_ms > 0), a state- or time-dependent
    magnetic property the law scales, T_ref >= T_c; warning when no selected material sets curie_temperature; error
    for a second Curie coupling or another writer of the same arrays (Villari, magneto-elastic law) on the target."""
    path = ('coupling', coupling_spec.name)
    issues = []
    for other in vctx.spec.couplings:
        if other is coupling_spec or not other.enabled or other.target != coupling_spec.target:
            continue
        if other.type == CURIE_COUPLING_NAME:
            issues.append(Issue('error', path, f"'{other.name}' also applies the Curie law to "
                                               f"'{coupling_spec.target}': one {CURIE_COUPLING_NAME} per magnetic "
                                               'physics (it covers every material with a curie_temperature)'))
        elif other.type in _OTHER_WRITERS:
            issues.append(Issue('error', path, f"'{other.name}' ({other.type}) rewrites the same permeability arrays "
                                               f"of '{coupling_spec.target}' during the run: the two writers would "
                                               'overwrite each other (disable one)'))
    dynamic = {(material.name, name) for material, name in dynamic_material_values(vctx.spec, vctx.registry,
                                                                                   _SCALED_PROPERTIES)}
    parameters = vctx.parameters
    curie_materials = 0
    for material, properties, _ in selected_material_data(vctx.spec):
        if not evaluates_to(properties.get(CURIE_TEMPERATURE), parameters, lambda value: value > 0.0):
            continue
        curie_materials += 1
        material_path = ('material', material.name)
        if evaluates_to(properties.get('ja_ms'), parameters, lambda value: value > 0.0):
            issues.append(Issue('error', material_path, f"material '{material.name}' sets {CURIE_TEMPERATURE} and "
                                                        'ja_ms: Jiles-Atherton parameters cannot follow the '
                                                        f'temperature during a run ({coupling_spec.name}); drop one'))
        following = sorted(name for owner, name in dynamic if owner == material.name)
        if following:
            issues.append(Issue('error', material_path, f"material '{material.name}' sets {CURIE_TEMPERATURE} and "
                                                        f"{', '.join(following)} as expressions of a state field or "
                                                        f't: {coupling_spec.name} rewrites those arrays itself (give '
                                                        'their reference values as numbers)'))
        curie = plain_number(properties.get(CURIE_TEMPERATURE), parameters)
        reference = plain_number(properties.get(CURIE_REFERENCE_TEMPERATURE), parameters)
        if properties.get(CURIE_REFERENCE_TEMPERATURE) is None:
            reference = CURIE_DEFAULT_REFERENCE_TEMPERATURE
        if curie is not None and reference is not None and reference >= curie:
            issues.append(Issue('error', material_path, f"material '{material.name}': {CURIE_REFERENCE_TEMPERATURE} "
                                                        f'{reference:g} K is not below {CURIE_TEMPERATURE} {curie:g} '
                                                        'K (the reference values must be ferromagnetic)'))
    if not curie_materials:
        issues.append(Issue('warning', path, f'no selected material sets {CURIE_TEMPERATURE} > 0: the coupling '
                                             'changes nothing'))
    return issues


# ---- type ----
HEAT_MAGNETIC_CURIE = CouplingType(
    CURIE_COUPLING_NAME, 'Curie law (heat -> magnetic fields)', HEAT_TYPE_NAME, MAGNETIC_TYPE_NAMES,
    params=(Param('entities', 'names', (), label='Domains', ref_kind='geometry',
                  help='Domain objects the law acts on; empty = every element / cell whose material sets '
                       'curie_temperature > 0 (others are never touched).',
                  tip='The parts whose magnetism follows the temperature; empty means every material with a Curie '
                      'temperature.'),),
    summary='Makes the magnetic materials follow the temperature of the heat physics: iron and ferrites lose their '
            'permeability towards the Curie temperature, magnets lose remanence and coercivity.',
    description='Per element / cell (both physics on one mesh) of a material with curie_temperature > 0: the heat T '
                'of the latest heat solve or step sets the magnetic arrays from the material\'s values at '
                'curie_reference_temperature (read once, at the first transfer): the magnetisation scales by m(T) = '
                '((T_c - T) / (T_c - T_ref))^curie_exponent below T_c and vanishes above (mu_dc - 1, '
                'saturation_polarization, mu_dc_loss and the magnetisation B - mu0 H of a bh_curve at fixed H; '
                'above T_c optionally the Curie-Weiss susceptibility C / (T - T_c)); permanent magnets: remanence '
                'and magnet_saturation with remanence_temperature_coefficient, magnet_coercivity and '
                'magnet_knee_width with coercivity_temperature_coefficient (0: with m(T)), reduced to 1e-6 of the '
                'reference at T_c (irreversible demagnetisation past the knee stays). The law parameters are '
                'material properties (curie_temperature: their help). Each transfer rewrites the arrays and tells '
                'the magnetic solver: a linear AC operator is rebuilt and re-solved (on the recycled factor; cuDSS: '
                'refactorised), the saturation and magnet laws are re-evaluated at every Newton / fixed-point '
                'iteration with the new values. With a '
                'loss coupling back into the heat (magnetic_heat_induction, magnetic_3d_heat_induction, '
                'magnetic_transient_heat_loss, magnetic_heat_core_loss) the stationary study iterates the loop '
                '(relaxation / Anderson act on the written values); a time-dependent study transfers the start '
                'temperature before the first step (transient heat: its initial condition; steady heat is solved once '
                'there) and then after each heat step (staggered: the magnetic step uses the latest temperature). '
                'Temperatures that are not finite, '
                '<= 0 or above 1e4 K raise. Refused beside Jiles-Atherton hysteresis, a state-dependent expression '
                'of a scaled property in the same material, a second Curie coupling or another writer of the '
                'permeability (Villari, magneto-elastic law) on the target.',
    create=_create_curie,
    validate=_validate_curie,
    target_material_arrays=CURIE_WRITTEN_ARRAYS,
    kept_material_arrays=(*SCALED_ARRAYS, *CURIE_ARRAYS, 'ja_ms'),   # CurieTemperatureWriter._reference
    kept_arrays_property=CURIE_TEMPERATURE,
    rewrites_materials=True)


def _selftest_cases():
    """The Curie-law SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.magnetic.selftests_curie import CURIE_CASES
    return CURIE_CASES


def register(registry, physics):
    """heat_magnetic_curie when heat and a magnetic type are registered; its selftest loader when heat and the magnetic
    types its runs use (magnetostatics, magnetic_fields_ac, magnetic_fields_transient, magnetostatics_3d) are
    (physics: definitions.RegisteredPhysics)."""
    names = physics.names
    if HEAT_TYPE_NAME in names and set(MAGNETIC_TYPE_NAMES) & names:
        registry.register_coupling(HEAT_MAGNETIC_CURIE)
    if {HEAT_TYPE_NAME, 'magnetostatics', 'magnetic_fields_ac', 'magnetic_fields_transient',
            'magnetostatics_3d'} <= names:
        registry.register_selftests(_selftest_cases)
