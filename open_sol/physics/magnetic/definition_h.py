"""Model-layer definition of the 'magnetic_fields_h_transient' physics type (2D H formulation of time-domain magnetics
on triangles, planar or axisymmetric (r, z), with model mirror planes and periodic / sector conditions: E-J power-law
superconductors, normal conductors, transport currents per conductor, an applied uniform field, linear permanent
magnets, saturating and Jiles-Atherton iron; settings, materials, features, validation, estimates, scalars) and its
selftest loader; registered through definition.py. The create builds MagneticHTransientFEMPhysics (h_formulation.py).
The magnet settings, texts and
checks (H_MAGNET_SETTINGS, H_REMANENCE_HELP, h_magnet_issues, h_magnet_*) are shared with definition_h3d. Imports no
cupy at module level."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.circuit import RESPONSE_CACHE_SIZE, response_cache_bytes
from ...core.constants import AXISYMMETRIC, GEOMETRY_SETTING, MU0, TRIANGLE_MESH
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES,
                                     INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...fem.diffusion import FEM_FILL_FACTOR, painted_fraction
from ...model.definition_force import force_scalars_help, force_time_items, with_force_scalars
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, MAGNETIC_AC_DIRECT_BACK_ENDS, axisymmetric_issues,
                                         build_refusal_issues, enabled_feature_entities, evaluates_to, face_conflicts,
                                         geometry_param, is_axisymmetric, linear_solver_cudss, material_follows_state,
                                         mirror_feature_issues, numpy_calls, possible_material_names,
                                         reports_model_checks, selected_material_data, superlu_sized,
                                         validate_points_inside)
from ...model.definition_periodic import closed_axes
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path, resolve_values
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS, mesh_factor_entries
from ...solvers.host_direct import host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import (ADAPTIVE_TIME_STEP_SETTING, DEFAULT_TIME_TOLERANCE, EXTERNAL_CIRCUIT_FEATURE,
                               MAX_TIME_TOLERANCE, TIME_TOLERANCE_SETTING, circuit_port_count,
                               circuit_probe_feature, circuit_substep_item, external_circuit_feature,
                               validate_circuit_drive)
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .body_force import magnetic_force_feature
from .circuit import kept_factor_krylov_item, kept_factor_newton_work, newton_reuse_tolerance
from .definition_ac import MAGNETIC_AC_MATERIAL_PROPERTIES
from .definition_curie import IGNORED_CURIE
from .definition_h_winding import TRANSPORT_FEATURES, driven_transport, winding_feature, winding_turns
from .definition_magnetostatics import (BH_CURVE_PARAM, MAGNETOSTATICS_MATERIAL_PROPERTIES, USE_LIBRARY_CURVE,
                                        curve_material_issues, external_field_mirror_issues, mirror_plane_issues,
                                        validate_whole_window)
from .definition_magnets import (IGNORED_MAGNET_LAW_LINEAR_REMANENCE, JA_INITIAL_PARAMS, library_curve_note,
                                 magnet_refusal_issues)
from .definition_superconductor import superconductor_feature
from .definition_transient import MAGNETIC_TRANSIENT_MATERIAL_PROPERTIES, sets_ja
from .definition_waveforms import waveform_from_values, waveform_issues, waveform_params
from .hysteresis import JA_PARAMETERS
from .infinite_elements import INFINITE_ELEMENTS_H_2D, has_infinite_elements
from .materials import BH_CURVE_PROPERTY, MAGNETIC_AC_SCHEMA, REMANENCE_ARRAYS, SATURATION_ARRAY
from .periodic import PERIODIC_FEATURE, apply_periodic_conditions, h_periodic_feature_type, periodic_mesh_axes
from .renderer import MAGNETIC_H_FIELD_INFOS
from .superconductor import SUPERCONDUCTOR_FEATURE

MAGNETIC_H_TYPE_NAME = 'magnetic_fields_h_transient'   # = h_formulation.MagneticHTransientFEMPhysics.type_label
H_GRIDS = (TRIANGLE_MESH,)
_OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
H_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor', 'symmetry'})
PLANAR_ONLY = ((GEOMETRY_SETTING, ('planar',)),)
_TIME_SCHEMES = ('backward_euler', 'bdf2')           # = h_formulation.H_TIME_SCHEMES (that module imports cupy)
_AIR_RESISTIVITY = 1.0                               # Ohm m, = h_formulation.DEFAULT_AIR_RESISTIVITY
H_CONDITIONING_LIMIT = 1e12   # rho_air dt / (mu0 min |K|): curl over mass scale of the tangent above which we warn
_REGION_KEYS = ('loss', 'energy', 'cycle_loss', 'magnetization_x', 'magnetization_y')
# The 'linear' job: one real symmetric (SPD) factor (circuit.RecycledFactor real=True; a changed Newton tangent is first
# re-solved by CG on it, a cuDSS factor refactorised; a linear model keeps it while c0 / dt holds); Automatic on the
# gpu backend with nvmath-python a double cuDSS factor.
MAGNETIC_H_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                    setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                    auto_back_ends={TRIANGLE_MESH: 'cudss'})
NEWTON_ITERATIONS_GUESS = 6      # Newton iterations per step with superconductors (uncalibrated)
LINE_SEARCH_EVALUATIONS_GUESS = 4   # law evaluations per line search (uncalibrated)
JA_INCREMENTS_GUESS = 6          # increments of H per Jiles-Atherton evaluation (h_hysteresis.INCREMENT; uncalibrated)
_HYSTERESIS_MODELS = ('component', 'vector')         # = h_hysteresis.HYSTERESIS_MODELS


def h_hysteresis_param(axes, axes_help, paths) -> Param:
    """The setting hysteresis_model of an H type: its axes in the label and the help, the path integrations per vector
    tangent (a number word)."""
    return Param(
        'hysteresis_model', 'choice', _HYSTERESIS_MODELS[0], label='Hysteresis model', choices=_HYSTERESIS_MODELS,
        choice_labels=(('component', f'Separately along {axes}'), ('vector', 'Vector (rotating fields)')),
        help=f"Jiles-Atherton materials only (ja_ms > 0). 'component': the law along {axes_help} "
             'independently, exact for fields along one axis (a field at an angle magnetises more easily than one '
             "along an axis); 'vector': anhysteretic and irreversible magnetisation as vectors (isotropic, with a "
             f'rotational hysteresis loss; {paths} path integrations per Newton tangent instead of one). Both agree '
             'for fields along one axis.',
        tip='How the hysteresis model treats fields that change direction. Choose the vector model for rotating '
            'fields; only used by materials with hysteresis.')


# ---- settings ----
_GEOMETRY_PARAM = geometry_param(
    'the in-plane H on edge elements, currents J_z along z; losses, energies and transport voltages for the thickness',
    'H = (H_r, H_z) on edge elements with every integral weighted by r (ring volumes 2 pi r dA), currents J_phi circle '
    'the axis (field J_z reports J_phi, E_z reports E_phi, B_x / H_x the r parts), transport currents are ring '
    'currents through the (r, z) section, totals are whole rings (thickness unused); the external field is axial only',
    'currents flow out of the drawing and results are for the thickness.',
    'Currents circle the axis; results are for the whole ring.',
    axis_text='natural: H_z there is solved for, the r weight removes any condition on H_r; a face feature on x_lo is '
              'a validation error')
_MAGNET_STARTS = ('magnetized', 'ramped')            # = h_common.MAGNET_STARTS (that module imports cupy)
_MAGNET_RAMP_TIME = 1e-2                             # s, = h_common.DEFAULT_MAGNET_RAMP_TIME
_MAGNET_RAMP_STEPS = 5   # fewer time steps on the ramp of the remanence: a warning
H_MAGNET_SETTINGS = (
    Param('magnet_start', 'choice', 'magnetized', label='Permanent magnets at the start', choices=_MAGNET_STARTS,
          choice_labels=(('magnetized', 'Magnetised, no currents (field cooled)'),
                         ('ramped', 'Magnetised during the run (zero-field cooled)')),
          help="Used only when a material has a remanence. 'magnetized': the run starts in the static field of the "
               'magnets (curl H = 0, div B = 0, solved once at the build) without any current: conductors and '
               'superconductors already hold the flux of the magnets and react only to changes from there, as after '
               "cooling in the field. 'ramped': H = 0 and B = 0 at t = 0, and the remanence rises as B_r sin^2(pi t / "
               '(2 magnet_ramp_time)), then stays: the rising flux induces currents, so a superconductor shields the '
               'magnets, as when a magnet is brought up (or magnetised in place) after cooling. The remanence never '
               'jumps: a jump would induce currents that depend on the length of the first step. External fields and '
               'transport currents start from 0 in either case, on top of the field of the magnets. (When a material '
               'property changes B_r during the run, by temperature or time, that change induces currents as well.)',
          tip='Whether superconductors and conductors already hold the field of the magnets at the start (cooled in '
              'the field), or the magnets are magnetised during the run and induce currents.\n\nOnly matters when a '
              'material has a remanence.'),
    Param('magnet_ramp_time', 'float', _MAGNET_RAMP_TIME, label='Magnetising time', unit='s', min=0.0,
          min_exclusive=True, visible_if=(('magnet_start', ('ramped',)),),
          help='Duration of the smooth rise of the remanence from 0 at t = 0 (magnet_start ramped). Give it many '
               f'time steps (a warning below {_MAGNET_RAMP_STEPS}); the result depends on it where normal conductors '
               'are near, a superconductor of large power_index hardly depends on it.',
          tip='How long the magnets take to reach their full strength.'),
)
_SETTINGS = (
    _GEOMETRY_PARAM,
    Param('time_step', 'float', 1e-3, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Largest step (dt_limit): every step is time_step (landing on the study times; a Newton failure '
               'retakes it at a quarter and grows back by 2 per step), with adaptive_time_step the local-error '
               'controller may shorten it. Keep 100 or more steps per period of the drive for AC losses.',
          tip='Length of one time step; use at least 100 steps per period of the drive.'),
    Param('time_scheme', 'choice', 'backward_euler', label='Time scheme', choices=_TIME_SCHEMES,
          choice_labels=(('backward_euler', 'Backward Euler (first order)'),
                         ('bdf2', 'Second-order backward differences')),
          help="'backward_euler': first order, strongly damped; 'bdf2': variable-step BDF2 (backward Euler after a "
               'start or restart). numerical_dissipation holds the algorithmic energy of either.',
          tip='How the time steps are taken. Backward Euler is robust; the second-order scheme is more accurate.'),
    Param(ADAPTIVE_TIME_STEP_SETTING, 'bool', False, label='Adaptive time step',
          help='True: the step length follows the local truncation error of the edge circulations h against '
               'time_tolerance (core.time_stepping.StepController, steps up to time_step rounded down to '
               'time_step / 2^k except landings, rejected steps retaken shorter; the first step from rest is '
               'accepted unjudged and restarts), with an external_circuit also '
               'that of the circuit charges / fluxes (FieldCircuit.error_norm). False: time_step throughout. Either '
               'way the steps land on the circuit breakpoints and switching events (backward Euler restarts after '
               'each).',
          tip='Let the step length follow the accuracy of the solution.'),
    Param(TIME_TOLERANCE_SETTING, 'float', DEFAULT_TIME_TOLERANCE, label='Time tolerance', unit='1', min=0.0,
          min_exclusive=True, max=MAX_TIME_TOLERANCE, visible_if=((ADAPTIVE_TIME_STEP_SETTING, (True,)),),
          help='Relative local error per step of the adaptive steps (absolute part: this x the peak |h|). Above '
               '0.1 the run warns: the steps are hardly controlled then.',
          tip='Accuracy of each adaptive step.'),
    Param('thickness', 'float', 1.0, label='Thickness', unit='m', min=0.0, min_exclusive=True, visible_if=PLANAR_ONLY,
          help='Out-of-plane length of the planar model: losses, energies and transport voltages are for this length '
               '(1 m: per metre). Unused axisymmetric (whole rings).',
          tip='Depth of the device out of the drawing plane.'),
    Param('air_resistivity', 'float', _AIR_RESISTIVITY, label='Air resistivity', unit='Ohm m', min=0.0,
          min_exclusive=True,
          help='Resistivity of every element that is neither superconducting nor of sigma_dc > 0 (air, iron, '
               'insulators): the H formulation needs a finite rho there. 1 Ohm m (default) keeps its eddy time mu0 L^2 '
               '/ rho_air far below any step; much larger values only worsen the tangent conditioning (warning when '
               'rho_air dt / (mu0 smallest element area) > 1e12). Currents in it are not physical: check q_loss there.',
          tip='Resistivity given to the air and other non-conducting regions; keep the default.'),
    Param('nonlinear_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Largest edge change of a full Newton step relative to max |h| that ends a step (a linear model solves '
               'each step once). Each iteration takes the exact minimum of the convex step functional along the '
               'Newton direction (line search; with hysteresis_model vector, which has no functional, the point where '
               'the residual along that direction vanishes).',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then is retaken at a quarter of its length (the run stops only when '
               'the step falls below 1e-9 time_step).',
          tip='Most Newton iterations per step before the step is retaken shorter.'),
    h_hysteresis_param('x and y', 'x and y (axisymmetric r and z)', 'three'),
    *H_MAGNET_SETTINGS,
)


def _named(params, name):
    return next(param for param in params if param.name == name)


H_SATURATION_HELP = (
    'Saturation polarisation J_s of an anhysteretic B-H curve: Frohlich-Kennelly B = mu0 H + J_s a H / (1 + a H), a = '
    'mu0 (mu_dc - 1) / J_s (initial permeability mu_dc, B -> mu0 H + J_s), no hysteresis. The H formulation evaluates '
    'it as B(H) directly (closed form, with its co-energy) at the points of the Whitney mass; isotropic (mu_dc equal '
    'along every axis: validation error otherwise), Newton with the full tangent mu I + (mu_d - mu) n n^T, the exact '
    'stored energy int H dB. Unset = linear; mu_dc <= 1 stays linear. Not with a bh_curve in the same material. '
    'Typical: iron 2.15, electrical steel 2.0, Metglas 0.6 - 1.6, Mn-Zn ferrite 0.4 - 0.5, NiFe (mu-metal) 0.8.')
H_BH_CURVE_HELP = (
    'Tabulated anhysteretic B-H curve: H, B > 0 except an optional first row [0, 0], e.g. [[100, 0.5], [300, 1.0], '
    '[1000, 1.4], [5000, 1.7]]. B(H) is linear between rows (the H formulation reads the table in its own direction, '
    'with the exact piecewise-quadratic co-energy); beyond the last row B = B_n + mu0 (H - H_n), so end the table well '
    'into saturation. Isotropic (the mu_dc entries are ignored there), Newton with the segment slope in the full '
    'tangent, exact stored energy. Not with saturation_polarization in the same material (validation error). A '
    'constant table per material (entries may be parameter expressions). A library material with a B-H table fills '
    'it when left unset (use_library_curve = false drops it).')
H_REMANENCE_HELP = (
    'Remanent flux density B_r along {axis} of a linear permanent magnet: B = mu0 mu_dc H + B_r, mu_dc the recoil '
    'permeability (NdFeB, SmCo about 1.05, ferrite 1.1). May depend on position (a magnet array), and on temperature '
    'or time (the change induces currents). The setting magnet_start says what the magnets do at the start of the run. '
    'A magnet may conduct (sigma_dc). Never demagnetises: not beside magnet_coercivity > 0 in the same material, nor '
    'beside saturation_polarization or a bh_curve (validation errors); not inside an infinite-element layer. An outer '
    'face without a feature holds the applied field alone, so it acts on the field of the magnet like ideal iron: '
    'keep it several magnet sizes away, or use infinite_elements. Typical: NdFeB 1.0 - 1.4 T, SmCo 1.0 T, ferrite '
    '0.4 T. Unset = 0.')
_JA_HELP = (
    'Jiles-Atherton hysteresis driven by H, the unknown of this type: B(H) is integrated along the change of H of each '
    'step at the points of the Whitney mass, from the demagnetised state (setting hysteresis_model: along {axes} '
    'separately, or the vector model). An element is hysteretic where ja_ms > 0 and then ignores mu_dc; it may conduct '
    '(sigma_dc). Not beside saturation_polarization, a bh_curve or a remanence in the same material, nor inside an '
    'infinite-element layer; permanent magnets in the same model need magnet_start ramped. Not changeable during a '
    'run. The parameters mean the same as in {transient_type}. ')
_JA_HELPS = {
    'ja_ms': 'Ms: mu0 Ms is the saturation polarisation (electrical steel ~1.6e6, ferrite ~3e5). Needs ja_a, ja_k > 0 '
             'in the same material; ja_c and ja_alpha default to 0.',
    'ja_a': 'a: width of the anhysteretic curve Ms L(He / a); needs ja_alpha ja_ms / 3 < ja_a (B(H) folds back '
            'otherwise: an error here that no model_check overrides).',
    'ja_k': 'k: domain-wall pinning, about the coercive field.',
    'ja_c': 'c in [0, 1): reversible share of the magnetisation change.',
    'ja_alpha': 'alpha in [0, 1): inter-domain coupling of the effective field He = H + alpha M.'}
_NO_JA_INITIAL = ('the hysteretic material of this type starts demagnetised (H = 0, M = 0); an initial magnetisation '
                  'runs in {transient_type}')


def h_ja_properties(axes, transient_type) -> tuple:
    """The ja_* material properties of an H type (its axes in words, the A-formulation type with the same law)."""
    text = _JA_HELP.format(axes=axes, transient_type=transient_type)
    return tuple(replace(_named(MAGNETIC_TRANSIENT_MATERIAL_PROPERTIES, name), help=text + _JA_HELPS[name])
                 for name in JA_PARAMETERS)


def h_ignored_ja_initial(params, transient_type) -> dict:
    """ignored_material_properties of the initial magnetisation Params."""
    return {param.name: _NO_JA_INITIAL.format(transient_type=transient_type) for param in params}


_REMANENCE_AXES = {'remanence_x': ('x (axisymmetric: radial)', 'x (away from the axis in axisymmetric models)'),
                   'remanence_y': ('y (axisymmetric: along the axis z)', 'y (along the axis in axisymmetric models)')}
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (shared Param objects)
    *(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')),
    replace(_named(MAGNETOSTATICS_MATERIAL_PROPERTIES, SATURATION_ARRAY), help=H_SATURATION_HELP),
    replace(BH_CURVE_PARAM, help=H_BH_CURVE_HELP),
    USE_LIBRARY_CURVE,
    *(replace(_named(MAGNETOSTATICS_MATERIAL_PROPERTIES, name), help=H_REMANENCE_HELP.format(axis=axis),
              tip=f'Built-in magnetisation of a permanent magnet along {plain}, as a flux density.\n\n'
                  'Typical: neodymium magnets about 1.3.')
      for name, (axis, plain) in _REMANENCE_AXES.items()),
    *h_ja_properties('x and y', 'magnetic_fields_transient'),
)


def h_optional_schema(remanence_names) -> dict:
    """saturation_polarization, the type's remanence arrays and the Jiles-Atherton parameters: allocated only when a
    material sets them (the solvers read them when present)."""
    return {name: (0.0, (name,)) for name in (SATURATION_ARRAY, *remanence_names, *JA_PARAMETERS)}


def h_saturates(properties, parameters) -> bool:
    """A bh_curve or saturation_polarization > 0 (an expression counts) in merged material properties."""
    return (properties.get(BH_CURVE_PROPERTY) is not None
            or evaluates_to(properties.get(SATURATION_ARRAY), parameters, lambda value: value > 0.0))


def h_saturation_issues(vctx, physics_spec, type_name, permeability_names) -> list:
    """Once per model (the first physics of type_name), per selected material: the curve rules
    (definition_magnetostatics.curve_material_issues: both curves, a bad table, a mu_dc set beside a bh_curve) and J_s
    beside differing mu_dc axes (permeability_names: isotropic first, then the axes): errors."""
    if not reports_model_checks(vctx, physics_spec, type_name):
        return []
    issues = []
    for material, properties, _ in selected_material_data(vctx.spec):
        issues.extend(curve_material_issues(material, properties, vctx.parameters, (), permeability_names))
        if (properties.get(BH_CURVE_PROPERTY) is None
                and evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0)):
            axes = [properties.get(name, properties.get(permeability_names[0])) for name in permeability_names[1:]]
            if any(axis != axes[0] for axis in axes[1:]):
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' sets {SATURATION_ARRAY} with differing "
                                    f"{' / '.join(permeability_names[1:])}: the H formulation's saturating curve is "
                                    'isotropic (one co-energy of |H|); give one mu_dc'))
    return issues


def h_magnet_issues(vctx, physics_spec, type_name, remanence_names, settings_values) -> list:
    """Materials with a remanence (remanence_names), once per model: errors beside a saturating curve or
    magnet_coercivity > 0; per physics a warning for a magnetising ramp of fewer than _MAGNET_RAMP_STEPS time steps."""
    parameters = vctx.parameters
    magnets = [(material, properties) for material, properties, _ in selected_material_data(vctx.spec)
               if h_magnetised(properties, parameters, remanence_names)]
    if not magnets:
        return []
    issues = []
    if reports_model_checks(vctx, physics_spec, type_name):
        issues += [Issue('error', ('material', material.name),
                         f"material '{material.name}' sets a remanence beside {SATURATION_ARRAY} or a "
                         f'{BH_CURVE_PROPERTY}: permanent magnets are linear in {type_name} (B = mu0 mu_dc H + B_r); '
                         f'give the magnet mu_dc only{library_curve_note(material, properties)}')
                   for material, properties in magnets if h_saturates(properties, parameters)]
        issues += magnet_refusal_issues(magnets, parameters, type_name,
                                        'its magnets are linear: a remanence with the recoil permeability mu_dc')
    settings = settings_values or {}
    ramp, step = settings.get('magnet_ramp_time'), settings.get('time_step')
    if (settings.get('magnet_start') == 'ramped' and isinstance(ramp, (int, float)) and isinstance(step, (int, float))
            and ramp < _MAGNET_RAMP_STEPS * step):
        issues.append(Issue('warning', ('physics', physics_spec.name),
                            f'magnet_ramp_time {ramp:g} s is shorter than {_MAGNET_RAMP_STEPS} time steps: the '
                            'currents induced while the magnets are magnetised then depend on the step length; lower '
                            'time_step or raise magnet_ramp_time'))
    return issues


def h_hysteresis_issues(vctx, physics_spec, type_name, remanence_names, settings_values) -> list:
    """Materials with ja_ms > 0, once per model: errors for a missing ja_a / ja_k, a saturating curve or a remanence
    beside it; per physics an error for magnets 'magnetized' at the start beside them (the build raises as well)."""
    parameters = vctx.parameters
    selected = [(material, properties) for material, properties, _ in selected_material_data(vctx.spec)]
    hysteretic = [entry for entry in selected if sets_ja(entry[1])]
    if not hysteretic:
        return []
    issues = []
    if reports_model_checks(vctx, physics_spec, type_name):
        for material, properties in hysteretic:
            path = ('material', material.name)
            missing = [name for name in ('ja_a', 'ja_k') if properties.get(name) in (None, 0, 0.0)]
            if missing:
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms but not "
                                                   f"{', '.join(missing)} (> 0): the Jiles-Atherton model is "
                                                   'incomplete'))
            if h_saturates(properties, parameters):
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms and a saturating curve "
                                                   f'({SATURATION_ARRAY} or {BH_CURVE_PROPERTY}): the hysteresis '
                                                   'model saturates itself (remove the curve)'
                                                   f'{library_curve_note(material, properties)}'))
            if h_magnetised(properties, parameters, remanence_names):
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms and a remanence: permanent "
                                                   f'magnets are linear in {type_name} (B = mu0 mu_dc H + B_r); '
                                                   'remove one of them'))
    magnets = [material.name for material, properties in selected
               if h_magnetised(properties, parameters, remanence_names)]
    if magnets and (settings_values or {}).get('magnet_start', 'magnetized') == 'magnetized':
        issues.append(Issue('error', ('physics', physics_spec.name),
                            f"magnet_start 'magnetized' with the magnets {', '.join(magnets)} beside the hysteretic "
                            f"{', '.join(material.name for material, _ in hysteretic)} (ja_ms): the state of the "
                            'hysteresis depends on how the field of the magnets came about, which the static start '
                            "does not know; use magnet_start 'ramped'"))
    return issues


def h_magnetised(properties, parameters, remanence_names) -> bool:
    """A nonzero remanence (an expression counts) in merged material properties."""
    return any(evaluates_to(properties.get(name), parameters, lambda value: value != 0.0) for name in remanence_names)


def h_magnet_memory_items(context, remanence_names, dofs, elements) -> tuple:
    """Host items of permanent magnets (none without): B_r per element (every element: an upper figure) and the
    remanence functional, the committed one of the 4 history entries, the step's and its history (8 per dof). The static
    start's nodal system and factor are freed before the first tangent and smaller than its factor: not booked."""
    if not any(context.material_sets(name) for name in remanence_names):
        return ()
    return (('permanent magnets: remanence and its load vectors (host float64)',
             FLOAT64_BYTES * (len(remanence_names) * elements + 8 * dofs)),)


def h_magnet_missing(settings_values, context, remanence_names) -> tuple:
    """(label, present) of the static start's solve, for not_estimated (one nodal solve, fewer unknowns than a step;
    a few with saturating materials)."""
    return ('static field of the permanent magnets at the start (a nodal solve, less than one step)',
            (settings_values or {}).get('magnet_start', 'magnetized') == 'magnetized'
            and any(context.material_sets(name) for name in remanence_names))


def h_magnet_method(spec, settings_values, parameters, remanence_names) -> str:
    """_mesh_method sentence of a model with permanent magnets, else ''."""
    names = [material.name for material, properties, _ in selected_material_data(spec)
             if h_magnetised(properties, parameters, remanence_names)]
    if not names:
        return ''
    start = ('the remanence is ramped up from zero at the start of the run'
             if (settings_values or {}).get('magnet_start') == 'ramped'
             else 'the run starts from their static field, without currents')
    return f' Linear permanent magnets ({", ".join(names)}): {start}.'


def add_h_bh_curves(ctx, solver) -> None:
    """One solver.add_bh_curve per material region with a bh_curve (both H types' create)."""
    for region in ctx.material_regions:
        raw_rows = region.properties.get(BH_CURVE_PROPERTY)
        if raw_rows is not None:
            rows = resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: raw_rows}, ctx.parameters)[BH_CURVE_PROPERTY]
            solver.add_bh_curve(region.mask, rows)


def h_saturable_fraction(context, mesh) -> float:
    """Upper bound on the share of elements with a saturating curve (0 without one; estimators)."""
    if not (context.material_sets(SATURATION_ARRAY) or context.material_sets(BH_CURVE_PROPERTY)):
        return 0.0
    return painted_fraction(mesh, possible_material_names(context.spec,
                                                          lambda properties: h_saturates(properties,
                                                                                         context.parameters)))


def _hysteretic_fraction(context, mesh) -> float:
    """Upper bound on the share of hysteretic elements (ja_ms; 0 without them; estimators)."""
    if not context.material_sets('ja_ms'):
        return 0.0
    return painted_fraction(mesh, possible_material_names(context.spec, sets_ja))


def h_hysteresis_method(spec, settings_values) -> str:
    """The hysteresis sentence of the method text ('' without a hysteretic material)."""
    names = [material.name for material, properties, _ in selected_material_data(spec) if sets_ja(properties)]
    if not names:
        return ''
    model = 'vector' if (settings_values or {}).get('hysteresis_model') == 'vector' else 'component-wise'
    return (f' Hysteresis of {", ".join(names)}: the {model} Jiles-Atherton model, integrated along the change of H of '
            'each step.')


def h_hysteresis_memory_items(context, mesh, element_values, element_indices=0) -> tuple:
    """Host item of the hysteretic elements (element_values float64, element_indices int64 each); () without them."""
    hysteretic = int(math.ceil(_hysteretic_fraction(context, mesh) * int(mesh.n_elements)))
    if not hysteretic:
        return ()
    return (('hysteretic elements: Whitney functions, Jiles-Atherton states and increments (host float64)',
             (element_values * FLOAT64_BYTES + element_indices * INT64_BYTES) * hysteretic),)


def h_hysteresis_time_items(settings_values, context, mesh, iterations, increment_bytes, turned_paths,
                            counter) -> tuple:
    """The Jiles-Atherton evaluations per Newton iteration, JA_INCREMENTS_GUESS increments each: the residual, the
    line search and the vector tangent's turned_paths; increment_bytes per model, element and increment; () without
    hysteretic elements."""
    hysteretic = _hysteretic_fraction(context, mesh) * float(mesh.n_elements)
    if not hysteretic:
        return ()
    model = 'vector' if settings_values.get('hysteresis_model') == 'vector' else 'component'
    evaluations = 1.0 + LINE_SEARCH_EVALUATIONS_GUESS + (turned_paths if model == 'vector' else 0.0)
    return (te.TimeItem('Jiles-Atherton evaluations', 'iteration', iterations * evaluations * JA_INCREMENTS_GUESS,
                        'guess', (te.HostStream(increment_bytes[model] * hysteretic),
                                  numpy_calls(_JA_INCREMENT_NUMPY_CALLS)), per_step=True, counter=counter),)


# ---- feature callbacks ----
def h_apply_symmetry(ctx, solver, feature_spec, values, selection):
    solver.set_symmetry(ctx.boundary_edges(selection.entities))
    return None


def h_apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.set_insulation(ctx.boundary_edges(selection.entities))
    return None


def h_apply_pmc(ctx, solver, feature_spec, values, selection):
    solver.set_perfect_magnetic_conductor(ctx.boundary_edges(selection.entities))
    return None


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'],
                                     waveform_from_values(values, ctx.parameters))


def _apply_conductor(ctx, solver, feature_spec, values, selection):
    circuit = values['drive'] == 'circuit'
    return solver.add_conductor(feature_spec.name, ctx.domain_mask(selection.entities),
                                0.0 if circuit else values['current'],
                                'constant' if circuit else waveform_from_values(values, ctx.parameters),
                                drive=values['drive'])


def _validate_conductor(vctx, physics_spec, feature_spec, values):
    """drive 'circuit' needs an external_circuit naming the conductor (validate_circuit_drive); drive 'current' the
    waveform checks."""
    issues = validate_circuit_drive(vctx, physics_spec, feature_spec, values)
    if values.get('drive', 'current') == 'current':
        issues = issues + waveform_issues(vctx, physics_spec, feature_spec, values)
    return issues


_CONDUCTOR_COLUMNS = ('current', 'voltage', 'loss', 'cycle_loss', 'time', 'energy')
_CONDUCTOR_UNITS = ('A', 'V', 'W', 'J', 's', 'J')
STEP_RECORD_TEXT = ("a table ['feature', " + ', '.join(f"'{name}'" for name in _CONDUCTOR_COLUMNS) + '] with a row per '
                    'accepted step (energy: dissipated since the start; cycle_loss: over the whole common drive period '
                    'before the time of the row, 0 before one)')


def h_conductor_result(session, solver, conductor, feature_spec, options):
    """One table row per accepted step [feature, current, voltage, loss, cycle_loss, time, energy] (in 2D for the
    thickness; with the mirror images and periodic copies) and the values of the latest as keys."""
    scalars = solver.scalars()
    latest = {key: scalars.get(f'{conductor.name}_{key}', 0.0) for key in _CONDUCTOR_COLUMNS if key != 'time'}
    rows = (conductor.history.rows(conductor.name, conductor.joined, solver.region_scale(conductor),
                                   solver.drive_period()) if scalars else [])
    return {'kind': 'table', 'columns': ['feature', *_CONDUCTOR_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': rows, **latest, 'time': solver.time}


def h_apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"'{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_probe_at(ctx.point(selection.objects[0]), values['component'], name=feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_H_FIELD_INFOS[probe.field_component].unit)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; axisymmetric B_x = 0; the mirror-plane parity (external_field_mirror_issues: J and E_z
    are even / odd as the 2D A_z); the waveform."""
    path = feature_path(physics_spec, feature_spec)
    issues = validate_whole_window(vctx, physics_spec, feature_spec, values)
    if is_axisymmetric(vctx.values(_SETTINGS, physics_spec.settings)) and values.get('B_x', 0.0) != 0.0:
        issues.append(Issue('error', path, 'an axisymmetric external field is axial only: set B_x (= B_r) to 0 and '
                                           'the axial field in B_y'))
    issues.extend(external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_2d'))
    return issues + waveform_issues(vctx, physics_spec, feature_spec, values)


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """The shared mirror-feature rules (definition_helpers.mirror_feature_issues; the axisymmetric x_lo is refused by
    the type's own axis rule)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS, axis_rule=False)


def _driven(vctx, physics_spec) -> list:
    """'<type> '<name>'' of the features with a transport current (definition_h_winding.driven_transport)."""
    return [f"{feature.type} '{feature.name}'" for feature in driven_transport(physics_spec, vctx.parameters)]


def h_transport_issues(vctx, physics_spec, path) -> list:
    """Transport currents (_driven) of a 2D H type: errors beside a face feature on a face that is no mirror plane
    (magnetic_insulation: the build's overridable refusal; none beside infinite elements: no held line field there)
    and between two mirror planes on one axis."""
    driven = _driven(vctx, physics_spec)
    if not driven:
        return []
    issues, mirrors = [], mirror_faces(vctx.spec, physics_spec.name)
    # beside infinite elements no face holds the conductors' line field (the layer carries it)
    held_faces = () if has_infinite_elements(physics_spec) else H_FACE_FEATURES - {'symmetry'}
    for feature, entities in enabled_feature_entities(vctx, physics_spec, held_faces):
        faces = [face for face in _OUTER_FACES if face in entities and face not in mirrors]
        if faces:
            path_of = feature_path(physics_spec, feature)
            text = (f"{driven[0]} carries a transport current: every outer face that is no mirror "
                    f"plane must hold the applied field, but this {feature.type} sets {', '.join(faces)} (remove "
                    'it; keep the outer faces well away from the conductors)')
            issues.extend(build_refusal_issues(vctx.spec, path_of, text) if feature.type == 'magnetic_insulation'
                          else [Issue('error', path_of, text)])
    for pair in (('x_lo', 'x_hi'), ('y_lo', 'y_hi')):
        if all(face in mirrors for face in pair):
            issues.append(Issue('error', path, f"{driven[0]} carries a transport current between the "
                                               f'mirror planes {pair[0]} and {pair[1]}: its images would form an '
                                               'infinite row; keep at most one mirror plane per axis'))
    return issues


H_CHOOSE_PARITY = ('Set a magnetic_insulation (odd image), or a symmetry or perfect_magnetic_conductor (even image) '
                   'feature there to choose the image parity explicitly')


def _validate_h(vctx, physics_spec, settings_values):
    """Face conflicts; the mirror planes (mirror_plane_issues: own symmetry faces take no other face feature, the
    axisymmetric x_lo / x_hi are no planes, a warning per plane of another physics no face feature sets); the
    axisymmetric axis rules; at most one external field; a transport current beside a face feature on a face that is
    no mirror plane (magnetic_insulation: the build's overridable refusal; not beside infinite elements: no held line
    field there), or between two mirror planes on one axis (errors); the saturation and magnet material
    rules (h_saturation_issues, h_magnet_issues, h_hysteresis_issues); scipy; a cusolver_qr node; the host direct size
    limits; the
    air-resistivity conditioning (warning)."""
    path = ('physics', physics_spec.name)
    axisymmetric = is_axisymmetric(settings_values)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = face_conflicts(vctx, physics_spec, H_FACE_FEATURES, path)
    issues.extend(h_saturation_issues(vctx, physics_spec, MAGNETIC_H_TYPE_NAME, ('mu_dc', 'mu_dc_xx', 'mu_dc_yy')))
    issues.extend(h_magnet_issues(vctx, physics_spec, MAGNETIC_H_TYPE_NAME, REMANENCE_ARRAYS, settings_values))
    issues.extend(h_hysteresis_issues(vctx, physics_spec, MAGNETIC_H_TYPE_NAME, REMANENCE_ARRAYS, settings_values))
    issues.extend(mirror_plane_issues(vctx, physics_spec, H_FACE_FEATURES, axisymmetric, choose_text=H_CHOOSE_PARITY))
    if axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, MAGNETIC_H_TYPE_NAME, axis_severity='error',
                                          axis_consequence='its edges stay natural (the r weight removes the boundary '
                                                           'term); remove x_lo from the selection'))
    externals = [feature.name for feature in enabled if feature.type == 'external_field']
    if len(externals) > 1:
        issues.append(Issue('error', path, f"{len(externals)} external_field features ({', '.join(externals)}): at "
                                           'most one per physics'))
    issues.extend(h_transport_issues(vctx, physics_spec, path))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_H_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_H_TYPE_NAME} factorises host "
                                           'matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH:
        unknowns = h_unknowns(mesh, physics_spec)
        if superlu_sized(vctx, physics_spec, unknowns):
            if unknowns > SPLU_LIMIT_UNKNOWNS:
                issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of '
                                                   'the host direct solver: coarsen the mesh or run on the gpu with '
                                                   f'cuDSS, or take {host_library_remedy()}'))
            elif unknowns > SPLU_WARN_UNKNOWNS:
                issues.append(Issue('warning', path, f'{unknowns:,} unknowns: a Newton iteration whose CG '
                                                     're-solve on the kept factor fails refactorises a host '
                                                     'factor of many GB'))
        rho = (settings_values or {}).get('air_resistivity', _AIR_RESISTIVITY)
        step = (settings_values or {}).get('time_step')
        if isinstance(rho, (int, float)) and isinstance(step, (int, float)) and mesh.dx_min > 0.0:
            ratio = rho * step / (MU0 * math.sqrt(3.0) / 4.0 * mesh.dx_min ** 2)
            if ratio > H_CONDITIONING_LIMIT:
                issues.append(Issue('warning', path, f'air_resistivity x time_step / (mu0 smallest element area) = '
                                                     f'{ratio:.2g} > {H_CONDITIONING_LIMIT:g}: the tangent is badly '
                                                     'conditioned (Newton may stall); lower air_resistivity'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticHTransientFEMPhysics with the build's 'linear' runtime, its geometry, the model mirror faces
    (core.mirror.mirror_faces, this physics' signs: +1 H_t = 0 held, -1 natural), the periodic / sector conditions
    (after the mirror faces) and one add_bh_curve per material region with a bh_curve."""
    from .h_formulation import MagneticHTransientFEMPhysics   # lazy: the solver imports cupy
    solver = MagneticHTransientFEMPhysics(ctx.domain, values['time_step'], thickness=values['thickness'],
                                          air_resistivity=values['air_resistivity'],
                                          nonlinear_tolerance=values['nonlinear_tolerance'],
                                          nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                          host_solver=ctx.solvers(physics_spec.name)['linear'],
                                          time_scheme=values['time_scheme'],
                                          adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING],
                                          time_tolerance=values[TIME_TOLERANCE_SETTING],
                                          axisymmetric=is_axisymmetric(values), magnet_start=values['magnet_start'],
                                          magnet_ramp_time=values['magnet_ramp_time'],
                                          hysteresis_model=values['hysteresis_model'])
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # edge ties and copy factor (checked at the build)
    add_h_bh_curves(ctx, solver)
    return solver


def h_unknowns(mesh, physics_spec=None) -> int:
    """Whitney edge dofs of a TriangleMeshEstimate in the factor (edges; held edges not taken out), without the
    destination edges of the enabled periodic conditions of physics_spec (_tied_edges)."""
    return max(int(mesh.n_edges) - _tied_edges(mesh, physics_spec), 1)


def _tied_edges(mesh, physics_spec) -> int:
    """Estimated edges on the destination faces of the enabled periodic conditions (each the length of its source
    face): the outer edges 2 n_edges - 3 n_elements shared by face length (built counts), else face length / the
    mean triangle side; 0 without a condition (raw params: never raises)."""
    if physics_spec is None:
        return 0
    lengths = []
    x0, x1, y0, y1 = (float(value) for value in mesh.extent[:4])
    for feature in physics_spec.features:
        if feature.enabled and feature.type == PERIODIC_FEATURE:
            params = feature.params if isinstance(feature.params, dict) else {}
            source = params.get('source_face', 'x_lo')
            lengths.append(abs(y1 - y0) if str(source).startswith('x') else abs(x1 - x0))
    if not lengths:
        return 0
    perimeter = 2.0 * (abs(x1 - x0) + abs(y1 - y0))
    outer = 2 * int(mesh.n_edges) - 3 * int(mesh.n_elements)
    if outer > 0 and perimeter > 0.0:
        return int(round(outer * sum(lengths) / perimeter))
    side = math.sqrt(4.0 * abs(x1 - x0) * abs(y1 - y0) / (math.sqrt(3.0) * max(int(mesh.n_elements), 1)))
    return int(round(sum(lengths) / side)) if side > 0.0 else 0


def h_operator_entries(mesh) -> int:
    """Stored entries of the edge operator: each edge + 2 x the 3 edge pairs of every triangle."""
    return int(mesh.n_edges) + 6 * int(mesh.n_elements)


def enabled_features(context, feature_type) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type == feature_type]


_N_FIELDS = 9            # h_formulation.H_FIELD_NAMES
H_CSR_COPIES = 4         # host CSR copies: mass, the tangent, its blocks_csr summation and tocsr copy
# float64 values per window element kept: Whitney masses x / y, the mu mass blocks, w c c^T, the held mask (5 x 9),
# curl weights, signs, mean operator (3 + 3 + 6), area, weight w, int r^2 dA (axisymmetric; booked always), centroid,
# mu, rho, mean B, J (1 + 1 + 1 + 2 + 2 + 1 + 2 + 1), the tangent blocks and their product temporaries (2 x 9), the
# law's E, dE/dJ and the line-search trial (6)
H_ELEMENT_VALUES = 94
# float64 per dof: h, history of h and b (4 kept), held / free / face masks, update, residuals, products
H_DOF_VECTORS = 18
_ELEMENT_RESULTS = _N_FIELDS + 4   # host float64 per mesh element: the fields, the material reads, the heat loss window
# float64 per saturable element (h_saturation.SaturableMass at the axisymmetric 6 points, the planar 3 booked alike):
# Whitney functions at the points (36), weights (6), mu / J_s / dofs (5); one Newton pass: point H, B, direction, B
# history, the line-search change (5 x 12), |H|, mu, mu_d, W (4 x 6), the tangent's weighted functions and
# projections (36 + 18), blocks (9), forces (3), a line-search trial's terms (12 + 24)
SATURABLE_ELEMENT_VALUES_2D = 233
# float64 per hysteretic element (h_hysteresis.HystereticMass at the axisymmetric 6 points, the planar 3 booked alike):
# the point arrays above (47), 12 component rows (vector: 6 rows of 2 x 2 matrices, alike) x the parameters, accepted
# and trial states and the arrays of one increment (~70), a pass's point fields, tangent functions and blocks (~120)
_HYSTERETIC_ELEMENT_VALUES = 1000


def _memory_estimate(settings_values, mesh, context):
    """Host: the real SPD factor (float64, counted on the mesh; cuDSS:
    cudss_ldlt_estimate_items), the CSR copies, the element and dof arrays, the conductor columns and their K^-1 C
    responses, the element results, with superconductors or saturable materials the kept-factor CG vectors
    (circuit.kept_factor_krylov_item), the saturable elements' point arrays (h_saturable_fraction of the elements:
    SATURABLE_ELEMENT_VALUES_2D) and the hysteretic ones' states (_HYSTERETIC_ELEMENT_VALUES), with
    circuit-driven conductors the external circuit's port responses
    (core.circuit.response_cache_bytes, RESPONSE_CACHE_SIZE operators) and the unmasked tangent CSR; device: the float32
    element fields. Unknowns without the periodic destination edges (h_unknowns)."""
    dofs = h_unknowns(mesh, context.physics_spec)
    elements = int(mesh.n_elements)
    entries = h_operator_entries(mesh)
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (float64, FEM counted fill)',
                                          mesh_factor_entries(mesh, 1, dofs, element='nedelec',
                                                              periodic=closed_axes(context.physics_spec, 2)), dofs,
                                                              entries,
                                          value_bytes=FLOAT64_BYTES)
    conductors = len(enabled_features(context, 'conductor')) + winding_turns(context)
    built_items = (('host matrices (CSR copies, float64)', H_CSR_COPIES * FLOAT64_CSR_ENTRY_BYTES * entries),
                   ('element geometry, Whitney blocks and law arrays (host float64)',
                    H_ELEMENT_VALUES * FLOAT64_BYTES * elements + 3 * INT64_BYTES * elements),
                   ('edge vectors and history (host float64)', H_DOF_VECTORS * FLOAT64_BYTES * dofs),
                   ('conductor and turn constraints and responses K^-1 C (host float64)',
                    2 * conductors * FLOAT64_BYTES * dofs),
                   ('element results and materials (host float64)', _ELEMENT_RESULTS * FLOAT64_BYTES * elements))
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, tuple(param.name for param in _MATERIAL_PROPERTIES),
                                      value_bytes=FLOAT64_BYTES)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    if _kept_factor_reuse(settings_values, context):   # the Newton tangents re-solved by CG on the kept factor
        built_items += (kept_factor_krylov_item(dofs),)
    saturable = int(math.ceil(h_saturable_fraction(context, mesh) * elements))
    if saturable:
        built_items += (('saturable elements: Whitney functions, weights and curve terms at the points (host float64)',
                         SATURABLE_ELEMENT_VALUES_2D * FLOAT64_BYTES * saturable),)
    built_items += h_hysteresis_memory_items(context, mesh, _HYSTERETIC_ELEMENT_VALUES)
    built_items += h_magnet_memory_items(context, REMANENCE_ARRAYS, dofs, elements)
    ports = h_circuit_ports(context)
    if ports:   # core.circuit.FieldCircuit: responses per port and operator (LRU), the tangent's unmasked held columns
        built_items += (('external-circuit port responses (host float64)',
                         int(response_cache_bytes(dofs, ports, FLOAT64_BYTES, entries=RESPONSE_CACHE_SIZE))),
                        ('unmasked tangent CSR (its held columns: external circuit, host float64)',
                         FLOAT64_CSR_ENTRY_BYTES * entries))
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


def h_circuit_ports(context) -> int:
    """Enabled conductors and windings with drive 'circuit' (the external circuit's ports; 0 without an "
    "external_circuit)."""
    if not enabled_features(context, EXTERNAL_CIRCUIT_FEATURE):
        return 0
    return circuit_port_count(context.physics_spec, TRANSPORT_FEATURES)


# Host work per Newton iteration, counted from the code (bytes read + written by the numpy passes, numpy calls)
_TANGENT_BYTES_PER_ELEMENT = 9 * 8 * 6     # blocks: scale x mass + slope x curl, the mask, blocks_csr summation
_RESIDUAL_BYTES_PER_ELEMENT = 200          # J gather, the law, the E s scatter
_RESIDUAL_BYTES_PER_DOF = 64               # mass product, sums, masks
_LAW_BYTES_PER_ELEMENT = 120               # one line-search evaluation: trial J, the power law, two dot products
_ACCEPT_BYTES_PER_ELEMENT = 624            # _accept / _set_fields: energies, densities (+ heat loss window), the fields
_ITERATION_NUMPY_CALLS = 60
H_LAYER_BYTES_PER_ELEMENT = 7 * 24 * 8     # infinite-element rule points: Whitney basis, Jacobians, mapped tensors
_LIFT_VECTOR_PASSES = 4                    # the lift offset, its rate x (load - mass) and the energy terms
_ACCEPT_NUMPY_CALLS = 80
# per saturable element (6 points booked): one curve evaluation with the point field and forces (|H|, the curve
# terms, B, the direction, the forces einsum over the functions) and the tangent blocks with their scatter
_SATURABLE_ITERATION_BYTES = 8 * (36 + 5 * 12 + 6 * 6) + 8 * (2 * 36 + 18 + 2 * 9) + 9 * 8 * 2
_SATURABLE_LAW_BYTES = 8 * (36 + 4 * 12 + 6 * 6)   # one line-search evaluation: the trial field, terms, two sums
_SATURABLE_NUMPY_CALLS = 40
# per hysteretic element and increment of H (3 Newton passes on He, 6 points booked): 12 component rows of ~70 values, 6
# vector rows of ~250 (2 x 2 matrices); numpy calls per increment
_JA_INCREMENT_BYTES = {'component': 8 * 3 * 12 * 70, 'vector': 8 * 3 * 6 * 250}
_JA_INCREMENT_NUMPY_CALLS = 3 * 90

# per CG iteration of a kept-factor re-solve (circuit.RecycledFactor): float64 edge vector passes (the update,
# residual, direction, three dots, the norm) and numpy calls besides its CSR product and back-substitution
_CG_VECTOR_PASSES = 12
_CG_NUMPY_CALLS = 10


def _nonlinear(context) -> bool:
    """Superconductors, a saturating or a hysteretic material (Newton per step)."""
    return bool(enabled_features(context, SUPERCONDUCTOR_FEATURE)) or any(
        context.material_sets(name) for name in (SATURATION_ARRAY, BH_CURVE_PROPERTY, 'ja_ms'))


def _kept_factor_reuse(settings_values, context) -> bool:
    """Whether the Newton tangents re-solve by CG on the kept factor (superconductors or a saturating material, a
    recyclable host factor: not cuDSS, a nonlinear_tolerance with a circuit.newton_reuse_tolerance)."""
    tolerance = (settings_values or {}).get('nonlinear_tolerance', 1e-6)
    return (_nonlinear(context) and not linear_solver_cudss(context.solvers)
            and isinstance(tolerance, (int, float)) and newton_reuse_tolerance(tolerance) is not None)


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step): with superconductors or saturable or hysteretic materials
    NEWTON_ITERATIONS_GUESS Newton iterations (the saturable elements' point evaluations, tangent blocks and line-search
    terms on h_saturable_fraction of the elements; the Jiles-Atherton evaluations with JA_INCREMENTS_GUESS increments on
    _hysteretic_fraction of them, their forces and blocks not counted), each a tangent assembly, two residuals and 1
    + conductors solves (each turn of a winding is one; on a recyclable host factor about one factorisation per step
    and CG re-solves on the kept factor: circuit.kept_factor_newton_work; on cuDSS a factorisation each), a line
    search of LINE_SEARCH_EVALUATIONS_GUESS law evaluations; a linear model one solve per step on a factor kept
    while c0 / dt holds (factorised once, twice with bdf2); the accepted step's energies and fields. With an
    external circuit per tangent also the coupled solve (base + one response per circuit-driven conductor) and,
    nonlinear, the lift onto the circuit currents, the unmasked tangent beside each assembly, and the sub-steps of
    its breakpoints and
    adaptive steps (circuit_feature.circuit_substep_item). Adaptive steps, rejections, Newton retakes and the circuit's
    own network solves are not counted (not_estimated). Unknowns without the periodic destination edges (h_unknowns).
    An infinite-element layer: its mapped blocks once (bounded by all elements) and the lift terms per iteration. Per
    enabled force_calculation its surface stress per recorded step (model.definition_force.force_time_items)."""
    unknowns = float(h_unknowns(mesh, context.physics_spec))
    elements = float(mesh.n_elements)
    entries = float(h_operator_entries(mesh))
    time_step = float(settings_values['time_step'])
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    nonlinear = _nonlinear(context)
    saturable = h_saturable_fraction(context, mesh) * elements
    conductors = float(len(enabled_features(context, 'conductor')) + winding_turns(context))
    iterations = float(NEWTON_ITERATIONS_GUESS) if nonlinear else 1.0
    kind = 'guess' if nonlinear else 'exact'
    counter = ('solvers', context.name, 'counters', 'newton_iterations')
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES
    items = [
        te.TimeItem('tangent assembly', 'iteration', iterations if nonlinear else (2.0 if bdf2 else 1.0),
                    kind, (te.HostStream(_TANGENT_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * entries),
                           numpy_calls(20)), per_step=nonlinear, counter=counter if nonlinear else ()),
        te.TimeItem('residual and update', 'iteration', iterations, kind,
                    (te.HostStream(2.0 * (_RESIDUAL_BYTES_PER_ELEMENT * elements + _RESIDUAL_BYTES_PER_DOF * unknowns
                                          + csr_entry_bytes * entries)),
                     numpy_calls(_ITERATION_NUMPY_CALLS)), per_step=True, counter=counter if nonlinear else ()),
        te.TimeItem('accepted step: energies and fields', 'step', 1.0, 'exact',
                    (te.HostStream(_ACCEPT_BYTES_PER_ELEMENT * elements + 3.0 * csr_entry_bytes * entries),
                     numpy_calls(_ACCEPT_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)),
                    per_step=True)]
    if nonlinear:
        items.append(te.TimeItem('line search (law evaluations)', 'iteration',
                                 iterations * LINE_SEARCH_EVALUATIONS_GUESS, 'guess',
                                 (te.HostStream(_LAW_BYTES_PER_ELEMENT * elements), numpy_calls(12)), per_step=True,
                                 counter=('solvers', context.name, 'counters', 'line_search_evaluations')))
    if saturable:
        items.extend((
            te.TimeItem('saturable points: curve, forces and tangent blocks', 'iteration', iterations, 'guess',
                        (te.HostStream(_SATURABLE_ITERATION_BYTES * saturable), numpy_calls(_SATURABLE_NUMPY_CALLS)),
                        per_step=True, counter=counter),
            te.TimeItem('saturable points: line-search curve evaluations', 'iteration',
                        iterations * LINE_SEARCH_EVALUATIONS_GUESS, 'guess',
                        (te.HostStream(_SATURABLE_LAW_BYTES * saturable), numpy_calls(12)), per_step=True,
                        counter=('solvers', context.name, 'counters', 'line_search_evaluations')),
            te.TimeItem('saturable points: stored energy and flux of the step', 'step', 1.0, 'exact',
                        (te.HostStream(_SATURABLE_LAW_BYTES * saturable), numpy_calls(12)), per_step=True)))
    items.extend(h_hysteresis_time_items(settings_values, context, mesh, iterations, _JA_INCREMENT_BYTES, 2.0, counter))
    if has_infinite_elements(context.physics_spec):   # (its elements stay priced as FEM elements: an upper bound)
        items.append(te.TimeItem('infinite-element layer: mapped mass and curl weights', 'setup', 1.0, 'exact',
                                 (te.HostStream(H_LAYER_BYTES_PER_ELEMENT * elements), numpy_calls(40)),
                                 per_step=False))
        items.append(te.TimeItem('infinite-element layer: applied-field lift terms', 'iteration', iterations, kind,
                                 (te.HostStream(_LIFT_VECTOR_PASSES * FLOAT64_BYTES * unknowns), numpy_calls(8)),
                                 per_step=True, counter=counter if nonlinear else ()))
    on_cudss = linear_solver_cudss(context.solvers)
    ports = h_circuit_ports(context)
    circuit = bool(enabled_features(context, EXTERNAL_CIRCUIT_FEATURE))
    # per tangent: the update and the Schur columns K^-1 C; with an external circuit also the coupled solve (base +
    # one response per port: FieldCircuit) and, nonlinear, the lift onto the circuit currents (held profile moved)
    per_tangent = 1.0 + conductors + ((1.0 + ports + (1.0 if ports and nonlinear else 0.0)) if circuit else 0.0)
    if circuit and not nonlinear:   # one coupled solve per step: its base, the cached port responses
        per_tangent = 1.0 + conductors + ports
    solves, factorizations = iterations * per_tangent, iterations if nonlinear else (2.0 if bdf2 else 1.0)
    if nonlinear and _kept_factor_reuse(settings_values, context):   # about one factorisation per step, CG re-solves
        work = kept_factor_newton_work(iterations, per_tangent)
        solves, factorizations = work['solves'], work['factorizations']
        items.append(te.TimeItem('CG products and vectors of the kept-factor re-solves', 'iteration', work['products'],
                                 'guess', (te.HostStream(csr_entry_bytes * entries
                                                         + _CG_VECTOR_PASSES * FLOAT64_BYTES * unknowns),
                                           numpy_calls(_CG_NUMPY_CALLS)), per_step=True))
    if ports:   # the unmasked tangent (its held columns) beside every tangent assembly
        items.append(te.TimeItem('unmasked tangent assembly (external circuit)', 'iteration',
                                 iterations if nonlinear else (2.0 if bdf2 else 1.0), kind,
                                 (te.HostStream(_TANGENT_BYTES_PER_ELEMENT * elements
                                                + 2.0 * csr_entry_bytes * entries), numpy_calls(10)),
                                 per_step=nonlinear, counter=counter if nonlinear else ()))
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=8, dimensions=2,
                                 solves=solves, solves_kind=kind, per_step=True,
                                 factorizations=factorizations,
                                 factorizations_kind=kind, factorizations_per_step=nonlinear,
                                 factor_scale=FEM_FILL_FACTOR, solve_scale=FEM_FILL_FACTOR,
                                 **({} if on_cudss else {'backend': 'cpu'}))
    missing = tuple(label for label, present in (
        ('adaptive sub-steps, error rejections and Newton retakes',
         bool((settings_values or {}).get(ADAPTIVE_TIME_STEP_SETTING)) or nonlinear),
        ('external circuit network solve', circuit),
        h_magnet_missing(settings_values, context, REMANENCE_ARRAYS),
        ('operator rebuilds after state-dependent materials (e.g. sigma_dc of heat_T)',
         material_follows_state(context, tuple(param.name for param in _MATERIAL_PROPERTIES)))) if present)
    items += force_time_items(context.physics_spec, mesh, context.parameters)   # the surface stress per step
    estimate = te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=time_step), linear))
    substeps, unpriced = circuit_substep_item(estimate, context.physics_spec, settings_values,
                                              context.count('duration'), context.count('step_duration'),
                                              context.parameters)
    return te.combine((estimate, te.TimeEstimate((() if substeps is None else (substeps,)), not_estimated=unpriced,
                                                 dt_limit=time_step)))


def _steps_in_time(settings_values):
    """Always: backward Euler / BDF2 with dt_limit = time_step."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """The energy bookkeeping, then per enabled superconductor / conductor <name>_loss, _energy, _cycle_loss,
    _magnetization_x, _magnetization_y, per conductor also _current and _voltage."""
    names = ['input_energy', 'magnetic_energy', 'loss_energy', 'hysteresis_energy', 'loss_power',
             'numerical_dissipation', 'energy_balance_error']
    for feature in physics_spec.features:
        if feature.enabled and feature.type in (SUPERCONDUCTOR_FEATURE, *TRANSPORT_FEATURES):
            names.extend(f'{feature.name}_{key}' for key in _REGION_KEYS)
            if feature.type in TRANSPORT_FEATURES:
                names.extend((f'{feature.name}_current', f'{feature.name}_voltage'))
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    scheme = ('second-order backward differences' if (settings_values or {}).get('time_scheme') == 'bdf2'
              else 'backward Euler')
    ring = (' weighted by the distance from the axis' if is_axisymmetric(settings_values) else '')
    saturating = [material.name for material, properties, _ in selected_material_data(spec)
                  if h_saturates(properties, parameters)]
    curves = (f' Saturation of {", ".join(saturating)} enters the Newton loop as the co-energy of its B-H curve.'
              if saturating else '')
    curves += h_hysteresis_method(spec, settings_values)
    curves += h_magnet_method(spec, settings_values, parameters, REMANENCE_ARRAYS)
    return (f'Lowest-order edge (Whitney) elements on triangles for the in-plane magnetic field{ring}, {scheme} in '
            'time with a Newton loop per step on the superconductors, saturating and hysteretic materials and one '
            f'multiplier per transport-current conductor.{curves}', [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('Natural condition E_z = 0 (axisymmetric E_phi) on the selected outer faces: no flux '
                           'crosses them (B . n stays 0). Not beside a conductor with a transport current unless the '
                           'face is a model mirror plane of another physics (an error; with '
                           "solver_defaults.model_check 'warning' the face acts as a perfect conductor that carries "
                           'return current while the other faces keep the free-space field: exact when all faces are '
                           'insulated, else approximate); on such a plane it makes the current odd (the image carries '
                           'the opposite current; a conductor reaching the plane raises).')
_PMC_DESCRIPTION = ('H_t = 0 held on the selected outer faces (ideal iron: field lines cross at right angles); wins '
                    'over the applied field there. Not beside a conductor with a transport current unless the face is '
                    'a model mirror plane of another physics (validation error; there it makes the current even, as '
                    'symmetry); beside an external_field the held faces must close its circulation (else an '
                    "error; with solver_defaults.model_check 'warning' the net current it stands for flows through the "
                    "window, its field and loss included).")
_SYMMETRY_DESCRIPTION = (
    'H_t = 0 held on the selected outer faces, which become model mirror planes where the current is even: field '
    'lines cross the face at right angles, the mirror of an even current distribution (J equal on both sides, e.g. '
    'the midplane of a wire or of a coil pair). Fields unfold across the face (J, E even; B normal to it even, B along '
    'it odd); totals count the image: energies and losses x 2 per plane, a superconductor or conductor reaching the '
    "plane x 2 (its magnetisation that of the joined region). A conductor reaching it joins its image in parallel: "
    'its current is that of the joined conductor (the drawn part carries half), one voltage. An external_field beside '
    'the plane must be normal to it. Errors: another magnetic face feature on the face, non-Cartesian domains, '
    'parity sectors (no odd mirror feature), a driven conductor between two mirror planes on one axis; '
    'axisymmetric: refused on x_lo (the axis) and x_hi.')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density B0 f(t) = (B_x, B_y) x the waveform, selection 'all' only, one per physics: every "
    'outer face without a face feature holds H_t = B0 f(t) / mu0 (the exact edge circulation). Keep objects several '
    'object sizes from the faces (they hold the undisturbed field). Axisymmetric: axial only (B_x = B_r = 0, B_y the '
    'axial field). Beside model mirror planes it must fit each: normal to an even plane (symmetry), along an odd one '
    '(magnetic insulation as the mirror of another physics); two odd planes on one axis with a field along them are '
    'refused (validation error; the build raises). Beside a periodic_condition the field must be its own image (sign '
    'x the rotated B0 = B0: any field with a periodic translation or an antiperiodic half turn, else 0); the cut faces '
    'are tied, not held: a component along the cut that no other face carries (B_y with x periodic) enters by the jump '
    'of E across it (its mean over the cell is B0 f), refused at the build when a conducting region crosses that cut '
    'or more than one conducting body has no conductor feature of its own (current 0). A component that no face '
    'carries because all faces along it have a feature is refused. solver_defaults.model_check \'warning\' runs these '
    'models with a warning that says what is unreliable. Beside infinite_elements the field is applied at '
    'infinity: the layer carries the reduced '
    'field (total minus B0 f / mu0, lifted onto its inner edges) and a load on its inner surface keeps B . n '
    'continuous; magnetic_insulation and perfect_magnetic_conductor faces (mirror planes beside the layer) must then '
    'suit B0 as above (the build raises).')
_CONDUCTOR_DESCRIPTION = (
    'A conductor carrying a prescribed net current I(t) = current x the waveform along +z (axisymmetric along +phi: '
    'the ring current through the drawn (r, z) section) through the selected domains (in parallel: one voltage; '
    'elements that are neither superconducting nor of sigma_dc > 0 carry almost no current: a warning, an error when '
    'none conducts; away from the window edge and other conductors; it may touch the '
    'axisymmetric axis and even mirror planes), held by a Lagrange multiplier on the circulation of H around them; '
    'current 0: an isolated conductor whose eddy currents sum to zero. The outer faces hold, besides any external '
    'field, the field of the current at its area centroid and of its mirror images (planar a line current: exact for '
    'a round conductor, else up to the multipole fields; axisymmetric a coaxial current loop: keep the faces well '
    'away), so every outer face that is no model mirror plane must keep the default (validation error otherwise). '
    'Reaching an even mirror plane (symmetry) it joins its image in parallel: current is that of the joined conductor '
    '(the drawn part carries half per plane), the voltage is shared; an odd plane raises; a driven conductor between '
    'two mirror planes on one axis is refused, so is a transport current (current not 0, or drive circuit) beside a '
    'periodic_condition (its line field would need the row of periodic copies; current 0 is allowed). Beside '
    'infinite_elements no face holds a line field (the layer carries the field of the currents to infinity); planar '
    'the transport currents must then sum to zero in each step unless an odd mirror plane (magnetic insulation of '
    'another physics) gives the image return (a net planar current has an unbounded inductance: the step raises); '
    'axisymmetric ring currents are free. Drive circuit: '
    'the current is that of the X element naming this '
    'feature in the external_circuit (from n+ into the conductor = along +z; that of the joined conductor), solved '
    'with the field in each Newton iteration (the field gives the resistance and inductance of the conductor over the '
    'step); the outer faces then hold the field of the circuit current. Reports <feature>_current [A], _voltage [V] '
    '(the terminal voltage along the depth, depth (-lambda + p . R_held): the multiplier lambda plus the reaction of '
    'the held line field of its current, the window edge being the return path; the device voltage of the circuit; '
    'depth the thickness, axisymmetric one turn 2 pi; its power V I includes the stored-energy change; at DC and for '
    'an isolated conductor -lambda x depth), _loss [W], _energy [J], _cycle_loss [J] (AC loss of the last whole drive '
    'period), _magnetization_x / _y [A/m], and ' + STEP_RECORD_TEXT + '.')
_SC_DESCRIPTION = (
    'E-J power-law superconductor over the selected domains: E = E_c (|J| / J_c)^n sign(J) per element (H formulation: '
    'J = curl H constant per element, the scalar tangent n E / J; no regularisation needed). Its materials need '
    'sigma_dc = 0 (a stabiliser drawn beside it is its own domain; join both in one conductor feature to share the '
    'transport current; one spread over the cross-section is normal_resistivity); not over another superconductor. A '
    'transport current comes from a conductor feature over it, otherwise it carries magnetisation (screening) currents '
    'only. Planar, several pieces without conductor features (superconducting or metal) act as joined at their ends: '
    'only the sum of their net currents is 0; for isolated pieces put a conductor of current 0 over each. Scalars '
    '<feature>_loss [W] (latest step), _energy [J], _cycle_loss [J] (the last whole common drive period, '
    '0 before one; x 2 per mirror plane it reaches, x the copies of a periodic condition whose cut it reaches), '
    '_magnetization_x / _y [A/m] (axisymmetric: 0 and the axial M_z); field J_ratio = |J| / J_c (1e6 at most: '
    'where J_c is 0). Large n: small steps where the front moves (a failed Newton step is retaken shorter).')
_PROBE_DESCRIPTION = 'An element value (B, H, J_z, E_z, q_loss or J_ratio) at the point after every step.'
_SCALARS_HELP = (
    'Energy bookkeeping (cumulative, J, for the thickness; axisymmetric whole rings; with model mirror planes x 2 per '
    'plane: the images count): input_energy = sum dt (V I of the conductors + the work of the held boundary field '
    'h_held . R_held + that of an applied field entering through a periodic cut or infinite elements) + the work that '
    'magnetises permanent magnets, -int H . dB_r dV (magnetised from the start: the energy of their static field); '
    'magnetic_energy = int H dB dV ((1/2) mu H^2 in linear elements and permanent magnets, H . B - W(H) with W the '
    'co-energy in saturating ones; in hysteretic ones the recoverable part of the Jiles-Atherton energy, a function of '
    'the state that returns after a closed loop); loss_energy = int int E . J dV dt (superconductors, '
    'normal conductors and the air resistivity); hysteresis_energy = the hysteresis loss of the Jiles-Atherton '
    'elements (ja_ms), never decreasing up to the integration error of the law, over a closed loop the area int H . dB '
    '(in magnetic_fields_transient the scalar of this name also holds the stored part: the two agree over closed '
    'cycles), not part of loss_energy, loss_power, q_loss or the region losses, but of the heat handed to a heat '
    'physics; loss_power [W] at the latest step; numerical_dissipation = the '
    'algorithmic loss of the time scheme ((1/2) dH . mu dH per linear backward-Euler step) and, where mu_dc or the '
    'saturation changes during the run, the energy (1/2) H^2 dmu exchanged with what changes it; '
    'energy_balance_error = input_energy - magnetic_energy - loss_energy - hysteresis_energy - '
    'numerical_dissipation (the '
    'Newton residual); all x the copies '
    '(cells or sectors) of a periodic_condition. Per enabled '
    'superconductor, conductor and winding <feature>_loss [W], _energy [J], _cycle_loss [J] (the loss over the last '
    'whole common period of the drive waveforms, 0 before one; x 2 per mirror plane the region reaches; x the periodic '
    'copies when it reaches a periodic cut, else one copy), _magnetization_x / _y [A/m] '
    'of its currents, without the remanence of a magnet '
    '(planar: area mean of (y - y_c) J and -(x - x_c) J about its centroid; axisymmetric: 0 and the axial moment pi '
    'int r^2 J_phi dA over the ring volume 2 pi int r dA; of the region joined with its images across the mirror '
    'planes it reaches, of its drawn part across periodic cuts); per conductor <feature>_current [A] (of the joined '
    'conductor) and _voltage [V], per winding the current of a turn and the voltage of all turns in series.')
_PHYSICS_DESCRIPTION = (
    'Time-domain magnetic fields in 2D, planar or axisymmetric (r, z), by the H formulation: the in-plane magnetic '
    'field on lowest-order edge elements of triangles, the out-of-plane current (planar J_z, axisymmetric J_phi: the '
    'fields J_z / E_z report the azimuthal parts) = curl H constant per element, mu dH/dt + curl(rho(J) J) = 0; '
    'axisymmetric every integral is weighted by r (ring volumes) and the axis x_lo is natural. E-J power-law '
    'superconductors (J_c of the field, its angle and the temperature), normal conductors (sigma_dc, the out-of-plane '
    'conductivity), and air_resistivity in every other element; transport currents per conductor feature (axisymmetric '
    'ring currents) through a Lagrange multiplier on the circulation of H (giving its voltage), the current prescribed '
    'or set by an external circuit (SPICE-like netlist solved with the field); whole windings of tapes or wires '
    'homogenised in one rectangle with a result per turn (winding); a uniform applied field held on the '
    'outer faces or, beside infinite elements (a mapped air layer to infinity), applied at infinity. Model mirror '
    'planes: symmetry features (current even, H_t = 0 held), the planes of other physics '
    '(their parity: perfect magnetic conductor even, magnetic insulation odd, natural); totals count the images. '
    'Periodic / sector conditions tie the edge circulations of two faces (one cell of a row of tapes, one sector of a '
    'ring; totals count the copies; no transport current beside them). '
    'Backward Euler or BDF2, optional adaptive steps; Newton with an exact line search per step, a failed step retaken '
    'shorter. Outputs: B, H, J_z, E_z, the loss density and J / J_c per element; AC loss per cycle, instantaneous loss '
    'and magnetisation per superconductor and conductor, transport voltages, the energy balance, force and torque '
    'per selected body (force_calculation, per step: e.g. superconductor levitation). Refused: tensor '
    'meshes and tetrahedra. Permeability: linear (diagonal mu_dc) or saturating (saturation_polarization or a '
    'bh_curve: isotropic anhysteretic B(H), Newton on the step co-energy) or hysteretic (Jiles-Atherton, ja_ms with '
    'ja_a, ja_k, ja_c, ja_alpha, driven by H; per component or as vectors: hysteresis_model). '
    'Linear permanent magnets (remanence_x / _y: '
    'B = mu0 mu_dc H + B_r): the run starts in their static field without currents (field cooled) or magnetises them '
    'over a ramp (magnet_start). No demagnetisation of the magnets.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 2D by the H formulation, for superconductors (E-J power law) and '
                    'conductors with transport currents: AC losses, magnetisation and voltages. Permanent magnets and '
                    'iron with saturation or hysteresis may stand beside them.')

_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='No magnetic flux crosses the selected outer faces.',
                description=_INSULATION_DESCRIPTION, apply=h_apply_insulation, grids=H_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected outer faces at right angles.',
                description=_PMC_DESCRIPTION, apply=h_apply_pmc, grids=H_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain faces, '
                        'where the magnetic field crosses at right angles, as on the midplane of a wire or of two '
                        'equal currents. Only the part on one side needs to be drawn; totals count both sides.',
                description=_SYMMETRY_DESCRIPTION, apply=h_apply_symmetry, validate=_validate_symmetry, grids=H_GRIDS),
    h_periodic_feature_type(),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along x.'),
                        Param('B_y', 'float', 1e-2, label='Applied flux density y', unit='T',
                              help='Amplitude times the waveform.', tip='Strength of the applied field along y.'),
                        *waveform_params()),
                summary='Applies a uniform magnetic field that changes in time, held on the outer faces.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=H_GRIDS),
    superconductor_feature(H_GRIDS, description=_SC_DESCRIPTION),
    FeatureType('conductor', 'Transport-current conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
                              choice_labels=(('current', 'Current waveform'), ('circuit', 'External circuit')),
                              help="'current': the net current below x the waveform; 'circuit': an external_circuit "
                                   'feature naming this conductor (X element, current from n+ into it = along +z) '
                                   'sets the current; its voltage is the conductor voltage of this feature.',
                              tip='Whether the current is given or set by an external circuit.'),
                        Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Net current along +z, times the waveform (0: no net current).',
                              tip='Net current through the conductor; 0 for an isolated conductor.'),
                        *waveform_params((('drive', ('current',)),))),
                summary='Imposes a net transport current through the selected domains and reports their voltage and '
                        'AC loss.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_conductor, result=h_conductor_result,
                validate=_validate_conductor, grids=H_GRIDS),
    winding_feature(H_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity',
                              choices=('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z', 'q_loss', 'J_ratio'),
                              choice_labels=tuple((name, MAGNETIC_H_FIELD_INFOS[name].label)
                                                  for name in ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z',
                                                               'q_loss', 'J_ratio')),
                              help='Sampled after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=h_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=H_GRIDS),
    external_circuit_feature(TRANSPORT_FEATURES, H_GRIDS, analyses=('transient',)),
    circuit_probe_feature(H_GRIDS),
    INFINITE_ELEMENTS_H_2D,
    magnetic_force_feature(2, H_GRIDS, transient=True, h_formulation=True),   # per step (body_force)
)

_FIELD_INFOS = tuple(MAGNETIC_H_FIELD_INFOS.values())

MAGNETIC_FIELDS_H_TRANSIENT = PhysicsType(
    name=MAGNETIC_H_TYPE_NAME,
    label='Magnetic Fields, H Formulation (Transient)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(2,),
    spaces_2d=('planar', AXISYMMETRIC),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    ignored_material_properties={**IGNORED_MAGNET_LAW_LINEAR_REMANENCE, **IGNORED_CURIE,
                                 **h_ignored_ja_initial(JA_INITIAL_PARAMS, 'magnetic_fields_transient')},
    material_schema=dict(MAGNETIC_AC_SCHEMA),
    optional_material_schema=h_optional_schema(REMANENCE_ARRAYS),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 0.04}},
    uses_dispersion=False,
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_h,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=with_force_scalars(_scalar_outputs, 2),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(2, ' At the latest step (instantaneous).'),
    solver_roles={'linear': MAGNETIC_H_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element fields on the Domain's xp
    grids=H_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_h_transient SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_body_force import BODY_FORCE_H_SELFTEST_CASES
    from .selftests_h_formulation import H_FORMULATION_SELFTEST_CASES
    return H_FORMULATION_SELFTEST_CASES + BODY_FORCE_H_SELFTEST_CASES


def register(registry):
    """The magnetic_fields_h_transient type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_H_TRANSIENT)
    registry.register_selftests(_selftest_cases)
