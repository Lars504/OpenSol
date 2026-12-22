"""Model-layer vocabulary of the nonlinear magnet law (magnet_law.py), the initial Jiles-Atherton magnetisation and the
'superconductor' feature (superconductor.py): the material Params shared by magnetostatics (triangles),
magnetostatics_3d (tetrahedra), magnetic_fields_transient and magnetic_fields_transient_3d (one Param object per name,
so the types agree), their material rules and the feature. Imports no cupy."""
from ...model.definition_helpers import evaluates_to
from ...model.schema import FeatureType, Issue, Param, feature_path
from .magnet_law import KNEE_FRACTION, MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION
from .materials import BH_CURVE_PROPERTY, JA_INITIAL_3D_ARRAYS, SATURATION_ARRAY, USE_LIBRARY_CURVE_PROPERTY
from .superconductor import REGULARISATION, SUPERCONDUCTOR_FEATURE, SUPERCONDUCTOR_SCALAR_KEYS

_TEMPERATURE_TEXT = (
    ' Temperature: write it (and remanence_*, mu_dc) as an expression of a parameter or of heat_T (a heat physics on '
    'the same mesh, e.g. 1.2 * (1 - 0.0012 * (heat_T - 293.15))): the law takes the new value at the next solve or '
    'step and keeps the irreversible demagnetisation reached so far.')
_MAGNET_HELP = (
    'Nonlinear permanent magnet (magnetostatics on triangles, magnetostatics_3d on tetrahedra, '
    'magnetic_fields_transient, magnetic_fields_transient_3d) where magnet_coercivity > 0, beside its remanence B_r '
    '(the easy axis) and an isotropic mu_dc (the recoil '
    'permeability): along the axis J(H) = J_a min(tanh((H + H_k) / H_w), m) + L(H), L the reversible part (mu0 '
    '(mu_dc - 1) H, saturating to magnet_saturation - B_r when set), J_a and H_k from J(0) = B_r and J(-H_ci) = 0; '
    'across it B = mu0 mu_dc H. A field past the knee lowers m irreversibly (committed after each converged solve / '
    'accepted step; no remagnetisation), so the magnet returns on a lower recoil line. The state is kept across '
    're-solves and time steps of one build and starts virgin at each build (every sweep value builds anew), '
    'reset_records and a changed magnet element set (refused during a run). In a periodic_steady_state study of '
    'magnetic_fields_transient / _3d every point settles on the recoil line through the lowest H of its own steady '
    'cycle (or stays on the one it starts from, if that is lower); a start-up transient that overshoots the cycle would '
    'demagnetise more. Not beside saturation_polarization, a '
    'bh_curve or ja_ms; tensor meshes refuse it; the AC types and magnetostrictive_vibration do not use it '
    '(validation error, a warning for a library magnet: set 0 on the material), the H types take linear magnets only '
    '(validation error beside a remanence: set 0).')
MAGNET_PARAMS = (
    Param(MAGNET_COERCIVITY, 'float', None, label='Intrinsic coercivity', unit='A/m', min=0.0, optional=True,
          field_dependent=True, state_dependent=True, expands_to=(MAGNET_COERCIVITY,),
          help=_MAGNET_HELP + ' magnet_coercivity: H_ci, where the intrinsic polarisation J reaches 0 (NdFeB 1e6 - '
               '2.5e6 A/m at 20 C, falling ~0.5 %/K; ferrite 2e5 - 3e5). Unset / 0: a linear magnet. The library '
               'magnets (ndfeb_n42, smco_2_17) fill it: set 0 on the material for a linear magnet.'
               + _TEMPERATURE_TEXT,
          tip='Reverse field at which the magnet loses its magnetisation; empty means a linear magnet that never '
              'demagnetises.\n\nTypical: neodymium 1e6 to 2.5e6, ferrite 2e5 to 3e5.'),
    Param(MAGNET_KNEE_WIDTH, 'float', None, label='Knee width', unit='A/m', min=0.0, optional=True,
          field_dependent=True, state_dependent=True, expands_to=(MAGNET_KNEE_WIDTH,),
          help=f'H_w of the nonlinear magnet law (magnet_coercivity): how sharp the knee is. Unset / 0: '
               f'{KNEE_FRACTION:g} H_ci.',
          tip='How sharply the magnet curve bends at the knee; empty means 5 % of the coercivity.'),
    Param(MAGNET_SATURATION, 'float', None, label='Magnet saturation polarisation', unit='T', min=0.0,
          optional=True, field_dependent=True, state_dependent=True, expands_to=(MAGNET_SATURATION,),
          help='J_s of the nonlinear magnet law (magnet_coercivity): the reversible part saturates at J_s - B_r in '
               'strong forward fields. Must exceed |B_r|; unset / 0: linear reversible part.' + _TEMPERATURE_TEXT,
          tip='Polarisation the magnet approaches in a strong forward field; empty means no saturation.'),
)
_JA_INITIAL_HELP = (
    'Initial magnetisation M0 [A/m] of a Jiles-Atherton element (ja_ms > 0) along the axis in its name: the model '
    'starts at H = 0, M = Mirr = M0, B = mu0 M0 (a remanent, magnetised state) instead of demagnetised, again after '
    'reset_records. |M0| < ja_ms (per component for hysteresis_model component). The field A starts at 0, so the first '
    'step relaxes the model to its own field (its numerical_dissipation holds that start-up). Not changeable during a '
    'run; unset = 0. In magnetic_fields_transient_3d it is the way to a magnetised hysteretic magnet (remanence beside '
    'ja_ms stays refused there).')
JA_INITIAL_3D_PARAMS = tuple(
    Param(name, 'float', None, label=f'Initial magnetisation {axis}', unit='A/m', optional=True, expands_to=(name,),
          help=_JA_INITIAL_HELP,
          tip=f'Magnetisation along {axis} the hysteresis model starts from; empty means demagnetised.')
    for name, axis in zip(JA_INITIAL_3D_ARRAYS, 'xyz'))
JA_INITIAL_PARAMS = JA_INITIAL_3D_PARAMS[:2]

# PhysicsType.ignored_material_properties of the magnetic types without the magnet law: model validation
# (check_materials) warns about a set magnet_coercivity, a user's or a library magnet's (ndfeb_n42, smco_2_17). One
# clause, after '<type> does not use it: '.
_MAGNET_LAW_TYPES = ('magnetostatics on triangles, magnetostatics_3d on tetrahedra, magnetic_fields_transient and '
                     'magnetic_fields_transient_3d')
IGNORED_MAGNET_LAW_NO_REMANENCE = {MAGNET_COERCIVITY: (
    'this type has neither the nonlinear magnet law nor a remanence, so the magnet acts as a linear material of '
    f'permeability mu_dc (its recoil permeability); the law runs in {_MAGNET_LAW_TYPES}')}
# The H-formulation types: a linear remanence, no magnet law (beside a remanence magnet_refusal_issues refuses it).
IGNORED_MAGNET_LAW_LINEAR_REMANENCE = {MAGNET_COERCIVITY: (
    'permanent magnets are linear in this type (a remanence with the recoil permeability mu_dc, nothing demagnetises); '
    f'the law runs in {_MAGNET_LAW_TYPES}')}


def library_curve_note(material, properties) -> str:
    """Message suffix naming the source of a merged bh_curve the user did not set (the B-H table of the material's
    library entry) and its opt-out (use_library_curve = false), else ''."""
    user_set = material.properties if isinstance(material.properties, dict) else {}
    if (properties.get(BH_CURVE_PROPERTY) is None or user_set.get(BH_CURVE_PROPERTY) is not None
            or material.library in (None, '')):
        return ''
    return (f" ({BH_CURVE_PROPERTY} = the B-H table of library material '{material.library}': set "
            f'{USE_LIBRARY_CURVE_PROPERTY} = false on the material to drop it)')


def library_magnet_note(material, properties) -> str:
    """Message suffix naming the source of a merged magnet_coercivity > 0 the user did not set (the material's library
    entry, a permanent magnet) and how to drop the law (magnet_coercivity = 0 on the material), else ''."""
    user_set = material.properties if isinstance(material.properties, dict) else {}
    if (properties.get(MAGNET_COERCIVITY) in (None, 0, 0.0) or user_set.get(MAGNET_COERCIVITY) is not None
            or material.library in (None, '')):
        return ''
    return (f" ({MAGNET_COERCIVITY} = the value of library material '{material.library}': set {MAGNET_COERCIVITY} "
            '= 0 on the material for a linear magnet)')


def _positive(properties, name, parameters) -> bool:
    return evaluates_to(properties.get(name), parameters, lambda value: value > 0.0)


def magnet_material_issues(material, properties, parameters, remanence_names, permeability_names):
    """One selected material's magnet-law issues (errors): magnet_coercivity without a remanence, beside
    saturation_polarization, a bh_curve or ja_ms, with differing mu_dc axes; magnet_knee_width / magnet_saturation
    without magnet_coercivity (warning: unused)."""
    path = ('material', material.name)
    if not _positive(properties, MAGNET_COERCIVITY, parameters):
        unused = [name for name in (MAGNET_KNEE_WIDTH, MAGNET_SATURATION) if properties.get(name) is not None]
        if unused:
            return [Issue('warning', path, f"material '{material.name}' sets {', '.join(unused)} without "
                                           f'{MAGNET_COERCIVITY} > 0: unused (the magnet stays linear)')]
        return []
    issues = []
    if not any(evaluates_to(properties.get(name), parameters, lambda value: value != 0.0) for name in remanence_names):
        issues.append(Issue('error', path, f"material '{material.name}' sets {MAGNET_COERCIVITY} without a "
                                           'remanence: the remanence sets the easy axis of the magnet law (set '
                                           f"{' / '.join(remanence_names)})"
                                           f'{library_magnet_note(material, properties)}'))
    if (_positive(properties, SATURATION_ARRAY, parameters) or properties.get(BH_CURVE_PROPERTY) is not None
            or _positive(properties, 'ja_ms', parameters)):
        issues.append(Issue('error', path, f"material '{material.name}' sets {MAGNET_COERCIVITY} beside "
                                           f'{SATURATION_ARRAY}, a {BH_CURVE_PROPERTY} or ja_ms: give the magnet one '
                                           f'law ({MAGNET_SATURATION} saturates it)'
                                           f'{library_curve_note(material, properties)}'))
    components = [properties.get(name, properties.get('mu_dc')) for name in permeability_names]
    if any(component != components[0] for component in components[1:]):
        issues.append(Issue('error', path, f"material '{material.name}' sets {MAGNET_COERCIVITY} with differing "
                                           f"{' / '.join(permeability_names)}: the recoil permeability is isotropic; "
                                           'give one mu_dc'))
    return issues


def ja_initial_issues(material, properties, parameters, names):
    """An initial JA magnetisation of `names` without ja_ms > 0 (warning: unused)."""
    set_names = [name for name in names if properties.get(name) not in (None, 0, 0.0)]
    if set_names and not _positive(properties, 'ja_ms', parameters):
        return [Issue('warning', ('material', material.name),
                      f"material '{material.name}' sets {', '.join(set_names)} without ja_ms > 0: unused (only a "
                      'Jiles-Atherton element starts magnetised)')]
    return []


def magnet_refusal_issues(materials, parameters, type_label, reason):
    """Errors for selected materials with magnet_coercivity > 0 in a type / mesh kind without the magnet law;
    materials: (material, properties) pairs."""
    return [Issue('error', ('material', material.name),
                  f"material '{material.name}' sets {MAGNET_COERCIVITY}: {type_label} has no nonlinear magnet law "
                  f'({reason}); remove it or use a type and mesh with the law ({_MAGNET_LAW_TYPES})'
                  f'{library_magnet_note(material, properties)}')
            for material, properties in materials if _positive(properties, MAGNET_COERCIVITY, parameters)]


# ---- superconductor feature (magnetic_fields_transient) ----
_SUPERCONDUCTOR_DESCRIPTION = (
    'E-J power-law superconductor over the selected domains: J = J_c sign(E) (|E| / E_c)^(1/n) replaces sigma E there '
    '(A formulation: E = -dA/dt, the field and current along z; like an eddy region it carries no imposed net current, '
    'so a symmetric drive leaves it at 0). Below E_0 = '
    f'{REGULARISATION:g} E_c a C1 cubic keeps dJ/dE finite (Newton). Kim model J_c(B) = J_c0 / (1 + |B| / B_0) with B '
    'the element-mean B of the step start (one step lag) when kim_field > 0. Its materials need sigma_dc = 0 '
    "(else refused; with the solver setting model_check 'warning' sigma_dc conducts in parallel); not in a "
    'coil, solid conductor, moving band or another superconductor. J(E) is integrated at a degree-4 rule. The loss int '
    'J . E dV joins eddy_energy / eddy_loss and q_eddy (so magnetic_heat hands it to a heat physics) and J_z shows the '
    'current. Scalars <feature>_loss [W] (latest step), _energy [J] (cumulative) and _cycle_loss [J]: the energy '
    'dissipated over the last whole common drive period (the AC loss per cycle; 0 before one period or without a '
    'periodic drive). Use small steps where the field front moves: J(E) is steep for large n. Planar and axisymmetric '
    '(A_phi, E_phi).')
_SUPERCONDUCTOR_PARAMS = (
    Param('critical_current_density', 'float', 1e8, label='Critical current density', unit='A/m^2', min=0.0,
          min_exclusive=True, help='J_c0 at B = 0 (at E = E_c). Typical: YBCO tapes 1e9 - 1e10 (77 K, self field), '
                                   'NbTi 1e9 - 3e9 (4.2 K, 5 T), MgB2 1e8 - 1e9.',
          tip='Current density the superconductor carries at the critical electric field.'),
    Param('power_index', 'float', 25.0, label='Power-law index', unit='1', min=1.0,
          help='n of E = E_c (J / J_c)^n: 1 is ohmic, ~20 - 50 for HTS tapes; large n approaches the Bean critical '
               'state (steeper J(E): smaller steps).',
          tip='How sharply the resistance rises above the critical current; large values mimic an ideal '
              'superconductor.'),
    Param('critical_field', 'float', 1e-4, label='Critical electric field', unit='V/m', min=0.0, min_exclusive=True,
          help='E_c of the power law (the 1 uV/cm criterion: 1e-4 V/m).',
          tip='Electric field that defines the critical current.'),
    Param('kim_field', 'float', 0.0, label='Kim field', unit='T', min=0.0,
          help='B_0 of the Kim model J_c(B) = J_c0 / (1 + |B| / B_0); 0: J_c independent of B.',
          tip='Field at which the critical current halves; 0 means no field dependence.'),
)


def _apply_superconductor(ctx, solver, feature_spec, values, selection):
    return solver.add_superconductor(feature_spec.name, ctx.domain_mask(selection.entities),
                                     values['critical_current_density'], values['power_index'],
                                     values['critical_field'], values['kim_field'])


def _validate_superconductor(vctx, physics_spec, feature_spec, values):
    """Warning for a power_index below 5 (barely superconducting: nearly ohmic)."""
    index = values.get('power_index')
    if isinstance(index, (int, float)) and index < 5.0:
        return [Issue('warning', feature_path(physics_spec, feature_spec),
                      f'power_index {index:g} < 5: the power law is nearly ohmic (no critical-state behaviour)')]
    return []


def superconductor_feature(grids, description=None) -> FeatureType:
    """The 'superconductor' FeatureType (solver.add_superconductor(name, mask, J_c, n, E_c, kim_field)); description
    None: the A-formulation text (magnetic_fields_transient)."""
    return FeatureType(SUPERCONDUCTOR_FEATURE, 'Superconductor (E-J power law)', 'domain_condition', 'domain',
                       params=_SUPERCONDUCTOR_PARAMS,
                       summary='Makes the selected domains superconducting with the E-J power law (optional Kim '
                               'field dependence) and reports their AC loss per cycle.',
                       description=_SUPERCONDUCTOR_DESCRIPTION if description is None else description,
                       apply=_apply_superconductor,
                       validate=_validate_superconductor, grids=tuple(grids))


def superconductor_scalar_names(physics_spec) -> list:
    """<feature>_loss / _energy / _cycle_loss per enabled superconductor feature."""
    return [f'{feature.name}_{key}' for feature in physics_spec.features
            if feature.enabled and feature.type == SUPERCONDUCTOR_FEATURE for key in SUPERCONDUCTOR_SCALAR_KEYS]


SUPERCONDUCTOR_SCALARS_HELP = (
    'per enabled superconductor <feature>_loss [W] (int J . E dV of the latest step), <feature>_energy [J] '
    '(cumulative) and <feature>_cycle_loss [J] (the loss over the last whole drive period, 0 before one)')
