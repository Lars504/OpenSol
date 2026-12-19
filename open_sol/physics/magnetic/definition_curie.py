"""Model-layer vocabulary of the Curie law (curie.py): the material Params every magnetic type declares (one Param
object per name, so the types agree) and the per-physics warning for a law no heat_magnetic_curie coupling reads.
Imports no cupy."""
from ...model.definition_helpers import evaluates_to, selected_material_data
from ...model.schema import Issue, Param
from .materials import (COERCIVITY_TEMPERATURE_COEFFICIENT, CURIE_DEFAULT_EXPONENT,
                        CURIE_DEFAULT_REFERENCE_TEMPERATURE, CURIE_EXPONENT, CURIE_REFERENCE_TEMPERATURE,
                        CURIE_TEMPERATURE, CURIE_WEISS_CONSTANT, REMANENCE_TEMPERATURE_COEFFICIENT)

CURIE_COUPLING = 'heat_magnetic_curie'   # = coupling/definitions_curie.CURIE_COUPLING_NAME (not imported)

_LAW_TEXT = (
    'Curie law (read only with a heat_magnetic_curie coupling from a heat physics on the same mesh; the other values '
    'of the material are its values at curie_reference_temperature): per element / cell at the heat temperature T, '
    'the magnetisation scales by m(T) = ((T_c - T) / (T_c - T_ref))^beta below T_c and vanishes at and above it: '
    'mu_dc - 1, saturation_polarization, mu_dc_loss and the magnetisation B - mu0 H of a bh_curve (at fixed H) times '
    'm(T); above T_c mu_dc - 1 = C / (T - T_c) (curie_weiss_constant C, default 0: mu_dc = 1). Permanent magnets: '
    'remanence and magnet_saturation times 1 + alpha_Br (T - T_ref), magnet_coercivity and magnet_knee_width times 1 '
    '+ alpha_Hc (T - T_ref) (a coefficient 0: they follow m(T)), all reduced to 1e-6 of the reference at and above '
    'T_c (the easy axis and magnet law stay; irreversible demagnetisation past the knee is kept). Not with '
    'Jiles-Atherton hysteresis (ja_ms) or a state-dependent magnetic property in the same material.')
CURIE_PARAMS = (
    Param(CURIE_TEMPERATURE, 'float', None, label='Curie temperature', unit='K', min=0.0,
          optional=True, field_dependent=True, expands_to=(CURIE_TEMPERATURE,),
          help=_LAW_TEXT + ' curie_temperature: T_c. Unset or 0: the material does not follow the temperature (0 '
               'also switches off a library entry\'s value). Typical '
               '(unverified): iron 1043, low-carbon steel ~1040, 3 % silicon steel ~1013, 49 % cobalt-iron ~1210, '
               'MnZn ferrite 470 - 520, NiZn ferrite 400 - 600 by grade, NdFeB 583 - 610, SmCo ~1100.',
          tip='Temperature at which the material stops being magnetic; empty means the magnetic properties do not '
              'change with temperature.\n\nOnly used when a heat physics passes its temperature to this physics.\n\n'
              'Typical: iron 1043 K, silicon steel about 1013 K, power ferrite about 490 K, neodymium magnets about '
              '590 K.'),
    Param(CURIE_EXPONENT, 'float', None, label='Curie exponent', unit='1', min=0.0, min_exclusive=True, optional=True,
          field_dependent=True, expands_to=(CURIE_EXPONENT,),
          help=f'beta of the Curie law m(T) = ((T_c - T) / (T_c - T_ref))^beta (curie_temperature). Unset: '
               f'{CURIE_DEFAULT_EXPONENT:g} (the critical exponent of a 3D Heisenberg magnet; ~0.33 - 0.5 fits '
               'measured M_s(T) of iron and ferrites).',
          tip='How the magnetisation falls towards the Curie temperature; leave empty for the usual value.'),
    Param(CURIE_REFERENCE_TEMPERATURE, 'float', None, label='Reference temperature', unit='K', min=0.0,
          min_exclusive=True, optional=True, field_dependent=True, expands_to=(CURIE_REFERENCE_TEMPERATURE,),
          help=f'T_ref of the Curie law: the temperature at which the material\'s mu_dc, saturation, B-H table, '
               f'remanence and coercivity hold (datasheet temperature). Must lie below curie_temperature. Unset: '
               f'{CURIE_DEFAULT_REFERENCE_TEMPERATURE:g} K (20 C).',
          tip='Temperature at which the other magnetic values of this material were measured; empty means 20 C.'),
    Param(CURIE_WEISS_CONSTANT, 'float', None, label='Curie-Weiss constant', unit='K', min=0.0, optional=True,
          field_dependent=True, expands_to=(CURIE_WEISS_CONSTANT,),
          help='C of the paramagnetic susceptibility mu_dc - 1 = C / (T - T_c) above curie_temperature (capped at the '
               'reference mu_dc - 1; saturation, mu_dc_loss and a table scale by the same ratio). Unset / 0: mu_dc = '
               '1 above T_c. With C > 0 the susceptibility jumps at T_c (0 just below, large just above): the '
               'Curie-Weiss tail holds well above T_c. Iron about 1 - 2 K.',
          tip='Weak magnetism left above the Curie temperature; empty means none (like air).'),
    Param(REMANENCE_TEMPERATURE_COEFFICIENT, 'float', None, label='Remanence temperature coefficient', unit='1/K',
          optional=True, field_dependent=True, expands_to=(REMANENCE_TEMPERATURE_COEFFICIENT,),
          help='alpha_Br of a permanent magnet under the Curie law: remanence (and magnet_saturation) times 1 + '
               'alpha_Br (T - T_ref) below T_c (>= 0). Unset / 0: they follow the magnetisation ratio m(T). Typical '
               '(unverified): NdFeB -0.0012 (-0.12 %/K), SmCo -0.00035, ferrite -0.002.',
          tip='Fractional change of the remanence per kelvin, for example -0.0012 for neodymium magnets; empty means '
              'it follows the Curie law.'),
    Param(COERCIVITY_TEMPERATURE_COEFFICIENT, 'float', None, label='Coercivity temperature coefficient', unit='1/K',
          optional=True, field_dependent=True, expands_to=(COERCIVITY_TEMPERATURE_COEFFICIENT,),
          help='alpha_Hc of a permanent magnet under the Curie law: magnet_coercivity and magnet_knee_width times 1 + '
               'alpha_Hc (T - T_ref) below T_c (>= 0). Unset / 0: they follow m(T). Typical (unverified): NdFeB '
               '-0.006 (-0.6 %/K), SmCo -0.003, ferrite +0.003.',
          tip='Fractional change of the coercivity per kelvin, for example -0.006 for neodymium magnets; empty means '
              'it follows the Curie law.'),
)
# PhysicsType.ignored_material_properties of the magnetic types heat_magnetic_curie cannot target (H formulation,
# magnetostrictive_vibration): validation refuses a user-set curie_temperature > 0 unless another present type reads
# it (then a warning), and warns for a library entry's (curie_temperature 0 silences it)
IGNORED_CURIE = {CURIE_TEMPERATURE: (
    'this type has no Curie law (heat_magnetic_curie cannot target it), so its magnetic values stay those at the '
    'reference temperature whatever the heat physics computes; the law runs in magnetostatics, magnetic_fields_ac, '
    'magnetic_fields_transient and their 3D types')}


def curie_coupled(spec, physics_name) -> bool:
    """Whether an enabled heat_magnetic_curie coupling targets the physics."""
    return any(coupling.enabled and coupling.type == CURIE_COUPLING and coupling.target == physics_name
               for coupling in spec.couplings)


def curie_issues(vctx, physics_spec) -> list:
    """Warning per selected material whose own properties (not a library entry's) set curie_temperature > 0 while no
    enabled heat_magnetic_curie coupling targets the physics: the law is then ignored."""
    if curie_coupled(vctx.spec, physics_spec.name):
        return []
    issues = []
    for material, _, _ in selected_material_data(vctx.spec):
        user_properties = material.properties if isinstance(material.properties, dict) else {}
        if evaluates_to(user_properties.get(CURIE_TEMPERATURE), vctx.parameters, lambda value: value > 0.0):
            issues.append(Issue('warning', ('material', material.name),
                                f"material '{material.name}' sets {CURIE_TEMPERATURE}, but no {CURIE_COUPLING} "
                                f"coupling targets '{physics_spec.name}': its magnetic values stay those at the "
                                'reference temperature (add the coupling from a heat physics on the same mesh)'))
    return issues
