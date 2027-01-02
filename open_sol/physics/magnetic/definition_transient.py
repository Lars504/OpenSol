"""Model-layer definition of the 'magnetic_fields_transient' physics type (2D time-domain magnetics, planar A_z or
axisymmetric A_phi, with eddy currents, saturating curves, Jiles-Atherton hysteresis, permanent magnets, stranded coils
and solid conductors driven by waveforms or an external circuit, applied fields, mirror planes and a running harmonic
analysis; settings, material vocabulary, validation, estimates, scalars) and its selftest loader; registered through
definition.py. The create builds MagneticTransientFEMPhysics (solver_transient_fem.py). Imports no cupy at module
level."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.circuit import response_cache_bytes
from ...core.constants import AXISYMMETRIC, GEOMETRY_SETTING, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof, painted_fraction
from ...fem.quadrature import triangle_rule
from ...model.definition_force import force_scalars_help, force_time_items, with_force_scalars
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, MAGNETIC_AC_DIRECT_BACK_ENDS, axisymmetric_issues,
                                         enabled_feature_entities, evaluates_to, face_conflicts, geometry_param,
                                         is_axisymmetric, linear_solver_cudss, mirror_feature_issues, numpy_calls,
                                         plain_number, possible_material_names, reports_model_checks,
                                         selected_material_data, static_permittivity_param, superlu_sized,
                                         validate_points_inside)
from ...model.definition_periodic import closed_axes
from ...model.expressions import ExpressionError, compile_expression, error_message
from ...model.schema import (PERIODIC_STEADY_STATE_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path, resolve_values)
from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS, host_curve_library, mesh_factor_entries
from ...solvers.host_direct import host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import RECYCLE_MAX_ITERATIONS, expected_back_end, scipy_available
from ..circuit_feature import (ADAPTIVE_TIME_STEP_SETTING, TIME_TOLERANCE_SETTING, circuit_probe_feature,
                               circuit_step_params, circuit_substep_item, external_circuit_feature,
                               validate_circuit_drive)
from ..harmonic_direct import RECYCLED_ITEM, cudss_ldlt_estimate_items, host_ldlt_factor_items
from .definition_ac import EPS_DC_TIP, MAGNETIC_AC_MATERIAL_PROPERTIES, displacement_limit_issues
from .definition_band_travel import (LINEAR_TRAVEL_LIMITS, TRAVEL_DESCRIPTION, TRAVEL_SCALARS_HELP, add_travel_result,
                                     travel_issues, travel_keywords, travel_params, travel_scalar_names)
from .definition_core_loss import CORE_LOSS_SCALARS_HELP, core_loss_feature, core_loss_scalar_names
from .bem_exterior import (BEM_EXTERIOR_TRANSIENT_2D, enabled_exterior, exterior_build_time, exterior_solve_text,
                           exterior_trace_dofs)
from .body_force import magnetic_force_feature
from .circuit import kept_factor_krylov_item
from .definition_machine import (MACHINE_SCALARS_HELP, machine_feature, machine_scalar_names, machine_series_feature,
                                 machine_time_items)
from .definition_curie import CURIE_PARAMS, curie_issues
from .definition_motion2d import (lu_factor_scale, lu_not_estimated, motion_term_features,
                                 moving_conductor_feature_2d, moving_memory_items, moving_scalar_names,
                                 moving_time_items)
from .definition_magnets import (JA_INITIAL_PARAMS, MAGNET_PARAMS, ja_initial_issues, library_curve_note,
                                 magnet_material_issues)
from .definition_periodic import (is_periodic_study, periodic_circuit_size, periodic_cudss_items, periodic_issues,
                                  periodic_memory_items)
from .definition_superconductor import (SUPERCONDUCTOR_SCALARS_HELP, superconductor_feature,
                                        superconductor_scalar_names)
from .definition_transient_homogenization import (HOMOGENIZATION_SCALARS_HELP, LITZ_COIL_DESCRIPTION,
                                                  LITZ_COIL_PARAMS, homogenization_issues,
                                                  homogenization_memory_items, homogenization_scalar_names,
                                                  homogenization_time_items, homogenized_elements,
                                                  transient_laminated_core_feature)
from .definition_transient_surfaces import (SURFACE_SCALARS_HELP, TRANSIENT_SURFACE_FEATURES, edge_counts,
                                            surface_issues, surface_memory_items, surface_scalar_names,
                                            surface_time_items)
from .definition_magnetostatics import (BH_CURVE_PARAM, MAGNETOSTATICS_MATERIAL_PROPERTIES, USE_LIBRARY_CURVE,
                                        curve_material_issues, external_field_mirror_issues, mirror_plane_issues,
                                        validate_whole_window)
from .definition_unset import TRANSIENT_UNSET_VALUES
from .definition_waveforms import feature_harmonics, waveform_from_values, waveform_issues, waveform_params
from .definition_windings import winding_loss_scalar_names
from .displacement import DISPLACEMENT_SETTING
from .hysteresis import MAX_SUBSTEP_FRACTION
from .infinite_elements import INFINITE_ELEMENTS_TRANSIENT_2D, has_infinite_elements
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_TRANSIENT_SCHEMA, OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA,
                        PERMITTIVITY_ARRAYS, REMANENCE_ARRAYS, SATURATION_ARRAY)
from .periodic import (PERIODIC_FEATURE, apply_periodic_conditions, periodic_feature_type, periodic_mesh_axes,
                       spec_window, validation_conditions)
from .renderer import MAGNETIC_TRANSIENT_FIELD_INFOS
from .transient_harmonics import HARMONIC_FIELDS
from .waveforms import PERIODIC_KINDS, Waveform, common_period

MAGNETIC_TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'   # = selftests_transient.TRANSIENT_TYPE_NAME
_GRIDS = (TRIANGLE_MESH,)
_OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor', 'magnetic_field', 'symmetry'})
_NATURAL_FACE_FEATURES = frozenset({'perfect_magnetic_conductor', 'magnetic_field', 'symmetry'})
_DRIVE_FEATURES = ('coil', 'solid_conductor', 'magnetic_field', 'external_field')   # features with a waveform
# The 'linear' job: one real symmetric factor per Newton operator (circuit.RecycledFactor(real=True): float64 LDL^T, a
# changed operator first re-solved by GMRES on the old factor; a linear model's turning rotor:
# moving_band.CondensedBand); Automatic on the gpu backend with nvmath-python a double cuDSS factor.
MAGNETIC_TRANSIENT_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                            setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                            auto_back_ends={TRIANGLE_MESH: 'cudss'})
# = solver_transient_fem constants (that module imports cupy)
_TIME_SCHEMES = ('backward_euler', 'bdf2')
_HYSTERESIS_MODELS = ('component', 'vector')
_HARMONIC_FIELD_CHOICES = ('B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z')
_AXISYMMETRIC_DEGREE = 4
_TURNED_ANGLE_SOLVES = 20   # rotor angles x this many back-substitutions pay for the condensed band's set-up
NEWTON_ITERATIONS_GUESS = 4   # Newton iterations per step of a saturating or hysteretic model (uncalibrated)
MOTION_ITERATIONS_GUESS = 3   # field solves per step of a dynamic rotor's angle loop (secant; uncalibrated)
RECYCLED_GMRES_ITERATIONS_GUESS = 3   # GMRES iterations on the old host factor per changed operator (uncalibrated)
REFACTORED_SHARE_GUESS = 0.5          # share of the changed operators that refactorise the host factor (uncalibrated)
JA_STEPS_PER_PERIOD_GUESS = 50        # time steps per excitation period without a periodic drive (the time_step help)
_LOAD_NAMES = ('omega', 'theta')   # besides t and the parameters, the load torque may use these (rad/s, rad)
LOAD_FORCE_NAMES = ('v', 'x')      # the same of a linear band's load force (m/s, m)
_BAND_SERIES = {'moving_band': ('torque', 'angle'), 'linear_moving_band': ('force', 'position')}   # = series_names
_DYNAMIC = (('motion', ('dynamic',)),)
_PLANAR = ((GEOMETRY_SETTING, ('planar',)),)


# ---- settings ----
_GEOMETRY_PARAM = geometry_param(
    'A_z of currents along z; coil flux linkages, voltages and resistances, energies and losses for the thickness',
    'currents J_phi circle the axis; solved for A_phi with ring weights 2 pi r at 6 points per triangle (B = (-dA/dz, '
    'dA/dr + A / r), constant per element only planar), field A_z reports A_phi, totals are whole rings (thickness '
    'unused); refused: a moving_band (a rotor turning about z); a linear_moving_band slides a mover along z',
    'currents flow out of the drawing and results are for the thickness.',
    'Currents circle the axis; results are for the whole ring.',
    axis_text='A_phi = 0 held; a face feature on x_lo is a validation error')
# public: magnetic_fields_transient_3d shares the Param object (its help states both types' rules)
TRANSIENT_DISPLACEMENT_PARAM = Param(
    DISPLACEMENT_SETTING, 'bool', False, label='Displacement current',
    help='Off (default): magnetoquasistatic, eps_dc is not read. On: the eddy term sigma_dc dA/dt gains eps0 eps_dc '
         'd2A/dt2 (J_total = sigma_dc E + eps0 eps_dc dE/dt, E = -dA/dt): the time-domain form of '
         "magnetic_fields_ac's setting (lossy dielectrics, tissue, ferrites near dimensional resonance). Stepped as "
         'the first-order system in A and its rate R = dA/dt with time_scheme on both (backward Euler: the second '
         'difference; BDF2: its variable-step weights on A and on R), R eliminated: the step matrix K + (c0 / dt) '
         'M_sigma + (c0 / dt)^2 M_eps stays symmetric positive definite and the state carries R beside A, so '
         'adaptive steps, retakes, restarts (backward Euler from the committed rate) and snapshots keep it; an '
         'external circuit is unaffected (its flux linkages read A; the field operator carries the term). Where: '
         'magnetic_fields_transient in every element but windings and laminated cores, vacuum (eps_dc = 1) included '
         '(the 2D wave equation inside the closed window: outer faces reflect; eps_dc must stay 1 in an '
         'infinite-element layer); magnetic_fields_transient_3d only on axes with sigma_dc > 0 (eps_dc != 1 on an '
         'insulator axis is an error, as in magnetic_fields_ac_3d). Outputs: scalar electric_energy = (1/2) int eps0 '
         'eps_dc |dA/dt|^2 dV, part of the energy balance; J (J_z) includes the displacement current (3D J probes: '
         'the conduction current), q_eddy / eddy_loss stay ohmic; the scheme\'s own dissipation of the electric part '
         'goes to numerical_dissipation. Refused beside solid conductors (their terminal potential carries no rate '
         'state), moving conductors, a moving band or sliding interface (the rate history is not moved with the '
         'material or rotor) and in the periodic_steady_state study (the harmonic balance has no displacement term). '
         'Validation warns as for magnetic_fields_ac at the fastest rate of the run, f = max(highest periodic drive '
         'frequency, 1 / (2 pi time_step)): no effect (omega eps0 eps_dc / sigma_dc < 1e-6 everywhere, 2D also (k '
         'L)^2 of the insulators) or not electrically small (window diagonal > lambda / 20: full wave).',
    tip='Adds the current that flows through a changing electric field (as in a capacitor) to the eddy currents.\n\n'
        'Turn it on for weakly conducting or strongly polarisable materials at high frequencies or fast transients, '
        'for example biological tissue, wet materials or ferrites. Leave it off for metals.')
_SETTINGS = (
    _GEOMETRY_PARAM,
    Param('time_step', 'float', 1e-4, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Step of the time scheme (dt_limit; with an external_circuit the largest sub-step: steps land on its '
               'breakpoints and switching events). Keep it well below the waveform period (backward Euler 50 steps '
               'per period or more for hysteresis loops, BDF2 20 or more) and the eddy-current time mu sigma L^2 of '
               'interest. Hysteretic elements integrate Jiles-Atherton in sub-increments of 2e-3 mu0 Ms; a step '
               'needing more than 20000 (|dB| > 40 mu0 Ms) raises.',
          tip='Length of one time step. Use at least 50 steps per period of the excitation.'),
    Param('time_scheme', 'choice', 'backward_euler', label='Time scheme', choices=_TIME_SCHEMES,
          choice_labels=(('backward_euler', 'Backward Euler (first order)'),
                         ('bdf2', 'Second-order backward differences')),
          help="'backward_euler': first order, strongly damped; 'bdf2': variable-step second-order backward "
               'differences (backward Euler on the first step; a step-length change keeps second order). An '
               'external_circuit steps with the same scheme, both restarting by backward Euler after each circuit '
               'breakpoint and switching event. The energy bookkeeping closes with either (numerical_dissipation '
               'holds the algorithmic part).',
          tip='How the time steps are taken. Backward Euler is robust; the second-order scheme is more accurate for '
              'the same step.'),
    *circuit_step_params(),   # adaptive_time_step (without an external_circuit: fixed steps, warning), time_tolerance
    Param('thickness', 'float', 1.0, label='Thickness', unit='m', min=0.0, min_exclusive=True, visible_if=_PLANAR,
          help='Out-of-plane length of the planar model: coil flux linkages, voltages and resistances, energies and '
               'losses are for this length (1 m: per metre). Unused axisymmetric.',
          tip='Depth of the device out of the drawing plane; sets coil voltages, resistances and losses.'),
    Param('nonlinear_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Relative change of A of a full Newton step that ends a step (saturating and hysteretic models only; a '
               'linear model solves each step once). A step that does not lower the residual norm enough is halved '
               '(line search).',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then stops the run (error): use a smaller time_step.',
          tip='Most Newton iterations per step before the run stops with an error.'),
    Param('hysteresis_model', 'choice', 'component', label='Hysteresis model', choices=_HYSTERESIS_MODELS,
          choice_labels=(('component', 'Separately along x and y'), ('vector', 'Vector (rotating fields)')),
          help="Jiles-Atherton materials only (ja_ms > 0). 'component': hysteresis.JilesAtherton along x and y "
               "(axisymmetric r and z) independently, exact for fields along one axis, a diagonal tangent; 'vector': "
               'vector_hysteresis.VectorJilesAtherton (anhysteretic and irreversible magnetisation as vectors, a '
               'full symmetric 2 x 2 tangent from 3 path integrations, about 9 times the work per element): the '
               'rotational hysteresis loss of '
               "rotating fields. Both agree for fields along one axis. The periodic_steady_state study needs "
               "'component'.",
          tip='How the hysteresis model treats fields that change direction. Choose the vector model for rotating '
              'fields; only used by materials with hysteresis.'),
    TRANSIENT_DISPLACEMENT_PARAM,
)
# public: magnetic_fields_transient_3d builds its own eps_dc Param (three arrays) with these values
TRANSIENT_EPS_DC_VALUES = ('Constant in time (no dispersion). Typical: biological tissue 1e2 - 1e4, water 80, MnZn '
                           'ferrite 1e4 - 1e5, coil insulation 2 - 5.')


# ---- material vocabulary (the magnetostatics mu_dc / remanence / curve Params, the AC sigma_dc Params, the
# Jiles-Atherton set) ----
def _named(params, name):
    return next(param for param in params if param.name == name)


def _ja_param(name, label, unit, maximum, help_text, tip):
    return Param(name, 'float', None, label=label, unit=unit, min=0.0, max=maximum, help=_JA_HELP + help_text, tip=tip,
                 optional=True, expands_to=(name,))


_JA_HELP = ('Inverse Jiles-Atherton model (setting hysteresis_model: component-wise along x and y, or the vector '
            'model) driven by the element-mean B, so H is constant per element (also axisymmetric: refine where B '
            'varies); an element is hysteretic where ja_ms > 0 and then ignores mu_dc (not beside '
            'saturation_polarization or a bh_curve). Beside a remanence B_r: H = H_JA(B - B_r), the model starting '
            'demagnetised at B = B_r, H = 0. ')
_REMANENCE_HELP = (
    'Remanent flux density B_r along the axis in its name (x = r, y = z axisymmetric) of a permanent magnet. Linear '
    'elements: H = (B - B_r) / (mu0 mu_dc), energy density (B - B_r)^2 / (2 mu0 mu_dc); hysteretic elements (ja_ms): '
    'H = H_JA(B - B_r) (a recoil loop about the remanent point). The magnet is there from t = 0 while A starts at 0, '
    'so the first step magnetises the model: ramp the drives or expect a start-up transient with eddy currents. Not '
    'beside saturation_polarization or a bh_curve in one material. Typical: NdFeB 1.2 - 1.4 T with mu_dc 1.05, SmCo '
    '1.0 T, ferrite 0.4 T with mu_dc 1.1. Unset = 0.')
_SATURATION_HELP = (
    'Saturation polarisation J_s of an anhysteretic B-H curve: Frohlich-Kennelly B = mu0 H + J_s a H / (1 + a H), a = '
    'mu0 (mu_dc - 1) / J_s (initial permeability mu_dc, B -> mu0 H + J_s), no hysteresis. Isotropic (mu_dc_xx must '
    'equal mu_dc_yy: validation error): H = nu(|B|) B per rule point, Newton on the full symmetric 2 x 2 tangent nu I '
    '+ (nu_d - nu) e e^T with a residual line search, exact stored energy. Unset = linear; mu_dc <= 1 stays linear. '
    'Not with a remanence, ja_ms or a bh_curve in the same material (validation error). Typical: iron 2.15, '
    'electrical steel 2.0, Metglas 0.6 - 1.6, Mn-Zn ferrite 0.4 - 0.5, NiFe (mu-metal) 0.8.')
_BH_CURVE_HELP = (
    'Tabulated anhysteretic B-H curve: H, B > 0 except an optional first row [0, 0], e.g. [[100, 0.5], [300, 1.0], '
    '[1000, 1.4], [5000, 1.7]]. H(B) is linear between rows; beyond the last row B = B_n + mu0 (H - H_n), so end the '
    'table well into saturation. Isotropic (the mu_dc entries are ignored there), Newton with the segment slope in the '
    'full 2 x 2 tangent, exact stored energy. Not with saturation_polarization, ja_ms or a remanence in the same '
    'material (validation error). A constant table per material (entries may be parameter expressions). A library '
    'material with a B-H table fills it when left unset (a set value replaces the library curve; use_library_curve '
    '= false drops it, e.g. for a Jiles-Atherton model of the same steel).')
MAGNETIC_TRANSIENT_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_MATERIAL_PROPERTIES[:3],   # mu_dc, mu_dc_xx, mu_dc_yy (the magnetostatics Param objects)
    *(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy')),
    _ja_param('ja_ms', 'Jiles-Atherton saturation magnetisation', 'A/m', None,
              'Ms: mu0 Ms is the saturation polarisation (electrical steel ~1.6e6, ferrite ~3e5). Needs ja_a, ja_k > 0 '
              'in the same material; ja_c and ja_alpha default to 0.',
              'Saturation magnetisation of the hysteresis model; empty means no hysteresis.'),
    _ja_param('ja_a', 'Jiles-Atherton anhysteretic shape', 'A/m', None,
              'a: width of the anhysteretic curve Ms L(He / a); needs ja_alpha ja_ms / 3 < ja_a.',
              'Field scale of the anhysteretic magnetisation curve.'),
    _ja_param('ja_k', 'Jiles-Atherton pinning', 'A/m', None, 'k: domain-wall pinning, about the coercive field.',
              'Pinning strength; roughly the coercive field of the loop.'),
    _ja_param('ja_c', 'Jiles-Atherton reversibility', '1', 1.0,
              'c in [0, 1): reversible share of the magnetisation change.',
              'Share of reversible magnetisation, 0 to below 1.'),
    _ja_param('ja_alpha', 'Jiles-Atherton coupling', '1', 1.0,
              'alpha in [0, 1): inter-domain coupling of the effective field He = H + alpha M.',
              'Inter-domain coupling; small, typically 1e-4 to 1e-3.'),
    *(replace(_named(MAGNETOSTATICS_MATERIAL_PROPERTIES, name), help=_REMANENCE_HELP) for name in REMANENCE_ARRAYS),
    replace(_named(MAGNETOSTATICS_MATERIAL_PROPERTIES, SATURATION_ARRAY), help=_SATURATION_HELP),
    replace(BH_CURVE_PARAM, help=_BH_CURVE_HELP),
    USE_LIBRARY_CURVE,
    *MAGNET_PARAMS,        # nonlinear magnets and the initial JA magnetisation (definition_magnets)
    *JA_INITIAL_PARAMS,
    *CURIE_PARAMS,         # the Curie law (definition_curie; with the heat_magnetic_curie coupling)
    static_permittivity_param('eps_dc', 'Static relative permittivity', PERMITTIVITY_ARRAYS,
                              'Read only with the setting displacement_current (then eps0 eps_dc d2A/dt2 joins the '
                              'eddy term); unset = 1 (vacuum). The electrostatics eps_dc: sets eps_dc_xx and _yy, '
                              'which must be equal here (the out-of-plane field). ' + TRANSIENT_EPS_DC_VALUES,
                              EPS_DC_TIP),
)
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in MAGNETIC_TRANSIENT_MATERIAL_PROPERTIES
                                 if param.name not in REMANENCE_ARRAYS)
_PERMEABILITY_NAMES = ('mu_dc', 'mu_dc_xx', 'mu_dc_yy')


# ---- feature callbacks ----
def _apply_natural(ctx, solver, feature_spec, values, selection):
    solver.set_natural(ctx.boundary_edges(selection.entities))
    return None


def _apply_symmetry(ctx, solver, feature_spec, values, selection):
    solver.set_symmetry(ctx.boundary_edges(selection.entities))
    return None


def _apply_insulation(ctx, solver, feature_spec, values, selection):
    solver.set_insulation(ctx.boundary_edges(selection.entities))
    return None


def _apply_field(ctx, solver, feature_spec, values, selection):
    if selection.objects:
        raise ValueError(f"magnetic_field '{feature_spec.name}' needs outer window faces, got objects "
                         f"{', '.join(selection.objects)}")
    sides = {side: ctx.boundary_edges([side]) for side in selection.outer_faces}
    return solver.add_field_boundary(feature_spec.name, sides, values['H_x'], values['H_y'],
                                     waveform_from_values(values, ctx.parameters))


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, values['B_x'], values['B_y'],
                                     waveform_from_values(values, ctx.parameters))


def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), turns=values['turns'],
                           direction=values['direction'], current=values['current'],
                           waveform=waveform_from_values(values, ctx.parameters), fill_factor=values['fill_factor'],
                           drive=values['drive'], winding=values['winding'], strands=values['strands'],
                           strand_diameter=values['strand_diameter'], litz_f_min=values['litz_f_min'],
                           litz_f_max=values['litz_f_max'], proximity_poles=values['proximity_poles'])


COIL_RESULT_COLUMNS = ('current', 'voltage', 'flux_linkage', 'resistance')
_COIL_UNITS = ('A', 'V', 'Wb', 'Ohm')


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, current, voltage, flux_linkage, resistance] at the latest step (terminal values: the
    images of the model mirror planes the coil reaches are in series)."""
    row = (coil.current, coil.terminal_voltage, coil.terminal_flux_linkage, coil.terminal_resistance)
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_COLUMNS], 'units': ['', *_COIL_UNITS],
            'rows': [[coil.name, *row]], 'time': solver.time, **dict(zip(COIL_RESULT_COLUMNS, row))}


def _validate_coil(vctx, physics_spec, feature_spec, values):
    issues = validate_circuit_drive(vctx, physics_spec, feature_spec, values)
    if values.get('drive', 'current') == 'current':
        issues = issues + waveform_issues(vctx, physics_spec, feature_spec, values)
    return issues


def _apply_solid_conductor(ctx, solver, feature_spec, values, selection):
    return solver.add_solid_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['drive'],
                                      values['current'], values['voltage'],
                                      waveform_from_values(values, ctx.parameters))


CONDUCTOR_RESULT_COLUMNS = ('current', 'voltage', 'resistance')
_CONDUCTOR_UNITS = ('A', 'V', 'Ohm')


def _conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, current, voltage, resistance] at the latest step (terminal values: the images of the
    model mirror planes the conductor reaches are in parallel; resistance = depth / int sigma g^2 dA, DC)."""
    row = (conductor.terminal_current, conductor.voltage, conductor.resistance)
    return {'kind': 'table', 'columns': ['feature', *CONDUCTOR_RESULT_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *row]], 'time': solver.time, **dict(zip(CONDUCTOR_RESULT_COLUMNS, row))}


def _point_of(ctx, feature_spec, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"'{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return ctx.point(selection.objects[0])


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_probe_at(_point_of(ctx, feature_spec, selection), values['component'], name=feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_TRANSIENT_FIELD_INFOS[probe.field_component].unit)


def _apply_bh_loop(ctx, solver, feature_spec, values, selection):
    return solver.add_bh_loop(_point_of(ctx, feature_spec, selection), values['axis'])


def _bh_loop_result(session, solver, loop, feature_spec, options):
    """'xy': x = H [A/m], series B [T] per accepted step (a loop: x is not monotonic), the step times and the loop
    energy density sum (H_k + H_k-1) / 2 (B_k - B_k-1) [J/m^3] from the demagnetised start (over whole cycles the
    hysteresis loss per cycle and volume); after a periodic steady-state solve the closed period and its loop area."""
    axis = 'xy'[loop.axis]
    energy_density = loop.loop_energy_density()
    if loop.H and solver._periodic is not None:   # a closed period: without the path from (0, 0) to its first sample
        energy_density -= 0.5 * loop.H[0] * loop.B[0]
    return {'kind': 'xy', 'x': list(loop.H), 'x_label': f'H_{axis}', 'x_unit': 'A/m', 'y_label': f'B_{axis}',
            'series': {f'B_{axis}': list(loop.B)}, 'series_units': {f'B_{axis}': 'T'}, 'time': list(loop.times),
            'loop_energy_density': energy_density}


def _apply_harmonic_analysis(ctx, solver, feature_spec, values, selection):
    return solver.add_harmonic_analysis(feature_spec.name, period=values['period'],
                                        n_harmonics=values['n_harmonics'], n_periods=values['n_periods'],
                                        field=values['field'], field_order=values['field_order'],
                                        steady_tolerance=values['steady_tolerance'],
                                        stop_at_steady_state=values['stop_at_steady_state'])


def _harmonic_result(session, solver, request, feature_spec, options):
    """transient_harmonics.HarmonicRecorder.result() of the last closed window ('xy': x = harmonic orders, series
    <signal>_amplitude / <signal>_phase [deg], frequency, period, t_start, t_end, steady) at the latest step."""
    if solver.harmonics is None:   # not built yet
        return {'kind': 'xy', 'x': [], 'x_label': 'harmonic order', 'x_unit': '1', 'y_label': 'amplitude',
                'series': {}, 'series_units': {}, 'frequency': [], 'period': math.nan, 't_start': math.nan,
                't_end': math.nan, 'steady': {'reached': False, 'time': math.nan, 'tolerance': math.nan,
                                              'change': {}}, 'time': solver.time}
    return {**solver.harmonics.result(), 'time': solver.time}


def _drive_period_problem(physics_spec, parameters):
    """Why the enabled drives (coils with drive current, solid conductors, magnetic_field faces, the external field)
    share no period (waveforms.common_period), else None; None also when a waveform value is no plain number or its
    settings are bad (reported by the feature, or the build raises)."""
    waveforms = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _DRIVE_FEATURES:
            continue
        params = feature.params
        if feature.type == 'coil' and params.get('drive', 'current') != 'current':
            continue
        kind = params.get('waveform', 'sine')
        numbers = {name: plain_number(params.get(name, default), parameters)
                   for name, default in (('frequency', 50.0), ('phase', 0.0), ('offset', 0.0), ('ramp_time', 0.0))}
        if any(value is None for value in numbers.values()):
            return None
        try:
            harmonics = feature_harmonics(params, parameters) if kind == 'sum_of_sines' else ()
            waveforms.append(Waveform(kind, numbers['frequency'], numbers['phase'],
                                      numbers['offset'] if kind in PERIODIC_KINDS else 0.0, harmonics,
                                      numbers['ramp_time'], (lambda time: 0.0) if kind == 'expression' else None))
        except ValueError:
            return None
    if common_period(waveforms) is not None:
        return None
    if not waveforms:
        return 'no feature drives a waveform (external-circuit sources are not read)'
    return ('the drive waveforms share no period (a constant drive is ignored; an expression has no period; '
            'periods must be whole fractions of the longest)')


def _validate_harmonic_analysis(vctx, physics_spec, feature_spec, values):
    """One enabled harmonic_analysis per physics, field_order <= n_harmonics, and period 0 only with drives that share
    a period (literal values)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    analyses = [feature.name for feature in physics_spec.features
                if feature.enabled and feature.type == 'harmonic_analysis']
    if len(analyses) > 1 and feature_spec.name == analyses[0]:
        issues.append(Issue('error', path, f"{len(analyses)} harmonic_analysis features ({', '.join(analyses)}): "
                                           'one per physics'))
    order, count = values.get('field_order'), values.get('n_harmonics')
    if isinstance(order, int) and isinstance(count, int) and order > count:
        issues.append(Issue('error', path, f'field_order {order} exceeds n_harmonics {count}'))
    if values.get('period') == 0.0:
        problem = _drive_period_problem(physics_spec, vctx.parameters)
        if problem is not None:
            issues.append(Issue('error', path, f'period 0 (automatic) needs drives with one common period, but '
                                               f'{problem}: set the period'))
    return issues


def _validate_waveform(vctx, physics_spec, feature_spec, values):
    return waveform_issues(vctx, physics_spec, feature_spec, values)


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """The shared mirror-feature rules (definition_helpers.mirror_feature_issues; the axisymmetric x_lo is refused by
    the type's own axis rule)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS, axis_rule=False)


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; axisymmetric B_x = 0; the mirror-plane parity (external_field_mirror_issues); the
    waveform."""
    path = feature_path(physics_spec, feature_spec)
    issues = validate_whole_window(vctx, physics_spec, feature_spec, values)
    if is_axisymmetric(vctx.values(_SETTINGS, physics_spec.settings)) and values.get('B_x', 0.0) != 0.0:
        issues.append(Issue('error', path, 'an axisymmetric external field is axial only: set B_x (= B_r) to 0 and '
                                           'the axial field in B_y'))
    issues.extend(external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_2d'))
    return issues + waveform_issues(vctx, physics_spec, feature_spec, values)


def load_torque_issues(vctx, path, values, key='load_torque', names=_LOAD_NAMES) -> list:
    """Errors of a dynamic rotor's load_torque expression (names: parameters, t, omega, theta; a parameter named omega
    / theta shadows them): the planar moving band and the 3D rotors (sliding_interface, moving_conductor); a linear
    band's load_force (`key`) with `names` v, x."""
    issues = []
    clashes = sorted(set(names) & set(vctx.parameters))
    if clashes:
        issues.append(Issue('error', path, f"parameter(s) {', '.join(clashes)} shadow the {key} variables "
                                           f"{' / '.join(names)}: rename them"))
    try:
        compile_expression(str(values.get(key, '0'))).check_names(
            set(vctx.parameters) | {'t', *names},
            f"a {key.replace('_', ' ')} may use parameters, t, {' and '.join(names)}")
    except ExpressionError as error:
        issues.append(Issue('error', path, f'{key}: {error_message(error)}'))
    return issues


def load_torque_function(parameters, text, names=_LOAD_NAMES):
    """load(t, omega, theta) -> T_load [N m] of the load_torque expression (parameters, t, omega, theta); shared with
    the 3D rotors; a linear band's load(t, v, x) [N] with its `names`."""
    expression = compile_expression(str(text))
    namespace = dict(parameters)
    speed_name, position_name = names

    def load(time, speed, position):
        namespace.update({'t': time, speed_name: speed, position_name: position})
        return float(expression.evaluate(namespace))
    return load


def _apply_moving_band(ctx, solver, feature_spec, values, selection):
    motion = {'motion': values['motion']}
    if values['motion'] == 'dynamic':
        motion.update(inertia=values['inertia'], damping=values['damping'],
                      load=load_torque_function(ctx.parameters, values['load_torque']),
                      angle_tolerance=values['angle_tolerance'], max_iterations=values['motion_max_iterations'],
                      **travel_keywords(feature_spec, values))
    return solver.add_moving_band(feature_spec.name, (values['centre_x'], values['centre_y']), values['inner_radius'],
                                  values['outer_radius'], values['speed'], values['initial_angle'],
                                  values['harmonics'], **motion)


def _apply_linear_moving_band(ctx, solver, feature_spec, values, selection):
    motion = {'motion': values['motion']}
    if values['motion'] == 'dynamic':
        motion.update(mass=values['mass'], damping=values['damping'],
                      load=load_torque_function(ctx.parameters, values['load_force'], LOAD_FORCE_NAMES),
                      position_tolerance=values['position_tolerance'],
                      max_iterations=values['motion_max_iterations'], **travel_keywords(feature_spec, values))
    return solver.add_linear_moving_band(feature_spec.name, values['direction'], values['gap_position'],
                                         values['gap_height'], values['mover_side'], values['speed'],
                                         values['initial_position'], values['harmonics'], **motion)


def _band_result(session, solver, band, feature_spec, options):
    """'xy': x = step times [s], series torque [N m] on the rotor about +z, the rotor angle [deg] and speed [rpm] (a
    linear band: force [N] on the mover along +direction, its position [m] and speed [m/s]), with end stops the stop's
    reaction; the mechanical bookkeeping [J] of the latest step."""
    load_name, place_name = band.series_names
    load_unit, place_unit, speed_unit = ('N', 'm', 'm/s') if band.linear else ('N m', 'deg', 'rpm')
    result = {'kind': 'xy', 'x': list(band.times), 'x_label': 't', 'x_unit': 's', 'y_label': load_name,
              'series': {load_name: list(band.torques), place_name: list(band.angles), 'speed': list(band.speeds)},
              'series_units': {load_name: load_unit, place_name: place_unit, 'speed': speed_unit},
              'mechanical_work': band.mechanical_work, 'kinetic_energy': band.kinetic_energy,
              'friction_energy': band.friction_energy, 'load_energy': band.load_energy}
    return add_travel_result(result, band)


def _validate_band(vctx, physics_spec, feature_spec, values):
    """inner_radius < outer_radius (literal values), one enabled band per physics (several bands are refused),
    a dynamic rotor's load_torque expression (names: parameters, t, omega, theta; a parameter named omega / theta is
    an error)."""
    issues = []
    if values.get('motion') == 'dynamic':
        issues.extend(load_torque_issues(vctx, feature_path(physics_spec, feature_spec), values))
        issues.extend(travel_issues(feature_path(physics_spec, feature_spec), feature_spec, values, False))
    inner, outer = values.get('inner_radius'), values.get('outer_radius')
    if isinstance(inner, float) and isinstance(outer, float) and not inner < outer:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            f'inner_radius {inner:g} m must be below outer_radius {outer:g} m'))
    issues.extend(_one_band_issues(physics_spec, feature_spec))
    issues.extend(_band_sector_issues(vctx, physics_spec, feature_spec, values))
    return issues


def _one_band_issues(physics_spec, feature_spec) -> list:
    """Several enabled moving_band / linear_moving_band features (reported at the first one)."""
    bands = [feature.name for feature in physics_spec.features if feature.enabled and feature.type in _BAND_SERIES]
    if len(bands) < 2 or feature_spec.name != bands[0]:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"{len(bands)} moving_band / linear_moving_band features ({', '.join(bands)}): one per physics")]


def _validate_linear_band(vctx, physics_spec, feature_spec, values):
    """One enabled band per physics, a dynamic mover's load_force expression (names: parameters, t, v, x), axisymmetric
    direction y, exactly one periodic condition: a translation along the direction, and the strip strictly inside the
    window across it (axisymmetric: off the axis; literal values; the build checks the mesh: both lines mesh lines with
    one node on each side face)."""
    path = feature_path(physics_spec, feature_spec)
    issues = _one_band_issues(physics_spec, feature_spec)
    axisymmetric = is_axisymmetric(vctx.values(_SETTINGS, physics_spec.settings))
    if axisymmetric and values.get('direction') == 'x':
        return issues + [Issue('error', path, "direction 'x' is radial in axisymmetric geometry: a mover slides along "
                                              "the axis only, set direction 'y'")]
    if values.get('motion') == 'dynamic':
        issues.extend(load_torque_issues(vctx, path, values, 'load_force', LOAD_FORCE_NAMES))
        issues.extend(travel_issues(path, feature_spec, values, True))
    axis = 0 if values.get('direction') == 'x' else 1
    along = 'xy'[axis]
    ties = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == PERIODIC_FEATURE]
    conditions = validation_conditions(vctx, physics_spec)
    unresolved = len(conditions) != len(ties)   # (a condition that does not resolve is reported by its own feature)
    if len(ties) != 1 or not unresolved and (conditions[0].symmetry.kind != 'translation'
                                             or conditions[0].symmetry.shift[axis] == 0.0):
        found = f" (found: {', '.join(ties)})" if ties else ''
        faces = ('x_lo and x_hi', 'y_lo and y_hi')[axis]
        issues.append(Issue('error', path, 'needs exactly one periodic_condition, a translation (periodic or '
                                           f'antiperiodic) along the motion between {faces}{found}: the strip is one '
                                           f'period of an endless gap along {along}'))
    window = spec_window(vctx)
    position, height = values.get('gap_position'), values.get('gap_height')
    if window is not None and all(isinstance(value, (int, float)) for value in (position, height)):
        low, high = window[1 - axis], window[3 - axis]
        if not low < position < position + height < high:
            off_axis = ' and off the axis' if axisymmetric else ''
            issues.append(Issue('error', path, f"the strip {'xy'[1 - axis]} = {position:g} .. {position + height:g} m "
                                               f'must lie inside the domain {low:g} .. {high:g} m{off_axis}, with the '
                                               'mover on one side and the stator on the other'))
    return issues


def _band_sector_issues(vctx, physics_spec, feature_spec, values) -> list:
    """A band beside periodic conditions: one rotational sector condition only (a translation cell holds no turning
    rotor), the band centre on its rotation centre, the annulus inside the window but across the two periodic faces
    (literal values; the build checks the mesh: one circle node on each cut, tied with the condition's sign)."""
    conditions = validation_conditions(vctx, physics_spec)
    if not conditions:
        return []
    path = feature_path(physics_spec, feature_spec)
    if len(conditions) != 1 or conditions[0].symmetry.kind != 'rotation':
        return [Issue('error', path, f"moving band '{feature_spec.name}' beside the periodic condition(s) "
                                     f"{', '.join(condition.name for condition in conditions)}: a turning rotor needs "
                                     'one rotational sector condition (transform rotation, the band centre on its '
                                     'centre) or the full machine (a linear machine: linear_moving_band)')]
    condition = conditions[0]
    centre, outer = (values.get('centre_x'), values.get('centre_y')), values.get('outer_radius')
    window = spec_window(vctx)
    if window is None or not all(isinstance(value, (int, float)) for value in (*centre, outer)):
        return []
    cx, cy = condition.symmetry.centre[:2]
    x0, y0, x1, y1 = window
    if math.hypot(centre[0] - cx, centre[1] - cy) > 1e-9 * max(x1 - x0, y1 - y0):
        return [Issue('error', path, f'the band centre ({centre[0]:g}, {centre[1]:g}) m must be the rotation centre '
                                     f"({cx:g}, {cy:g}) m of the sector condition '{condition.name}'")]
    distances = {'x_lo': cx - x0, 'x_hi': x1 - cx, 'y_lo': cy - y0, 'y_hi': y1 - cy}
    reached = [face for face, distance in distances.items() if face not in condition.faces and distance <= outer]
    if reached:
        return [Issue('error', path, f"the band annulus (outer_radius {outer:g} m) reaches {', '.join(reached)}, "
                                     f"which is no face of the sector condition '{condition.name}': only its two "
                                     'radial cuts may cut the band')]
    return []


# ---- validation (CPU only) ----
def _unknowns(mesh) -> int:
    """P1 dofs of a TriangleMeshEstimate (nodes; held dofs not taken out)."""
    return int(mesh.n_nodes)


def sets_ja(properties) -> bool:
    return properties.get('ja_ms') not in (None, 0, 0.0)


def _saturates(properties, parameters) -> bool:
    """A bh_curve or saturation_polarization > 0 (an expression counts)."""
    return (properties.get(BH_CURVE_PROPERTY) is not None
            or evaluates_to(properties.get(SATURATION_ARRAY), parameters, lambda value: value > 0.0))


def _material_issues(vctx, physics_spec):
    """Once per model, per selected material: the Jiles-Atherton completeness, ja_ms beside a saturating curve, the
    curve rules (curve_material_issues: a saturating remanence, both curves, a bad table), J_s beside differing
    mu_dc axes (errors)."""
    if not reports_model_checks(vctx, physics_spec, MAGNETIC_TRANSIENT_TYPE_NAME):
        return []
    issues = []
    for material, properties, _ in selected_material_data(vctx.spec):
        path = ('material', material.name)
        if sets_ja(properties):
            missing = [key for key in ('ja_a', 'ja_k') if properties.get(key) in (None, 0, 0.0)]
            if missing:
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms but not "
                                                   f"{', '.join(missing)} (> 0): the Jiles-Atherton model is "
                                                   'incomplete'))
            if _saturates(properties, vctx.parameters):
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms and a saturating curve "
                                                   f'({SATURATION_ARRAY} or {BH_CURVE_PROPERTY}): the hysteresis '
                                                   'model saturates itself (remove the curve)'
                                                   f'{library_curve_note(material, properties)}'))
        issues.extend(curve_material_issues(material, properties, vctx.parameters, REMANENCE_ARRAYS,
                                            _PERMEABILITY_NAMES))
        issues.extend(magnet_material_issues(material, properties, vctx.parameters, REMANENCE_ARRAYS,
                                             ('mu_dc_xx', 'mu_dc_yy')))
        issues.extend(ja_initial_issues(material, properties, vctx.parameters,
                                        tuple(param.name for param in JA_INITIAL_PARAMS)))
        if evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0):
            axes = [properties.get(name, properties.get('mu_dc')) for name in ('mu_dc_xx', 'mu_dc_yy')]
            if axes[0] != axes[1]:
                issues.append(Issue('error', path, f"material '{material.name}' sets {SATURATION_ARRAY} with "
                                                   'mu_dc_xx != mu_dc_yy: the saturating curve is isotropic (one '
                                                   'energy of |B|); give one mu_dc'))
    return issues


def displacement_rate_frequency(physics_spec, settings_values, parameters, drive_features):
    """f = max(highest periodic drive frequency, 1 / (2 pi time_step)) [Hz] of displacement_current's validation
    limits (both transient types): the fastest rate the run carries (the step resolves rates up to 1 / time_step; a
    faster drive is still applied); every enabled `drive_features` feature with a sine / sum_of_sines waveform counts
    (sum of sines: its fundamental x its largest order), circuit drives not (their sources are not read here). None
    when time_step or a drive frequency is no plain number."""
    time_step = plain_number(settings_values.get('time_step'), parameters)
    if time_step is None or not time_step > 0.0:
        return None
    fastest = 1.0 / (2.0 * math.pi * time_step)
    for feature in physics_spec.features:
        params = feature.params if isinstance(feature.params, dict) else {}
        if not feature.enabled or feature.type not in drive_features or params.get('drive') == 'circuit':
            continue
        kind = params.get('waveform', 'sine')
        if kind not in PERIODIC_KINDS:
            continue
        order = 1.0
        if kind == 'sum_of_sines':
            try:
                order = max(term[0] for term in feature_harmonics(params, parameters))
            except ValueError:   # reported by the feature
                order = 1.0
        frequency = plain_number(params.get('frequency', 50.0), parameters)
        if frequency is None:
            return None
        fastest = max(fastest, frequency * order)
    return fastest


def transient_displacement_issues(vctx, physics_spec, settings_values, type_name, three_d, drive_features,
                                  refused_features, periodic) -> list:
    """Setting displacement_current of both transient types (once per physics): an error per enabled feature of
    `refused_features` (solid conductors: their terminal potential carries no rate state; moving conductors, a moving
    band / sliding interface: the rate history is not moved with the material or rotor) and in the periodic_steady_state
    study (`periodic`: the harmonic balance has no displacement term); then definition_ac.displacement_limit_issues
    at displacement_rate_frequency (3D: eps_dc != 1 on an insulator axis is an error)."""
    if not settings_values.get(DISPLACEMENT_SETTING):
        return []
    path = ('physics', physics_spec.name)
    issues = []
    if periodic:
        issues.append(Issue('error', path, f'{DISPLACEMENT_SETTING} in the periodic_steady_state study: the harmonic '
                                           'balance has no displacement term; use a time_dependent study (or '
                                           'magnetic_fields_ac per frequency)'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in refused_features:
            reason = ('its terminal potential carries no rate state, so eps dE/dt of its g v part is not stepped'
                      if feature.type == 'solid_conductor' else
                      'the rate history of the displacement term is not moved with the moving material or rotor')
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} '{feature.name}' beside {DISPLACEMENT_SETTING}: {reason}; turn "
                                f'{DISPLACEMENT_SETTING} off or drop the feature'))
    frequency = displacement_rate_frequency(physics_spec, settings_values, vctx.parameters, drive_features)
    if frequency is not None:
        issues.extend(displacement_limit_issues(
            vctx, physics_spec, frequency, type_name, three_d,
            f'at the fastest rate of the run (f = {frequency:.4g} Hz: the highest periodic drive frequency or 1 / '
            '(2 pi time_step), whichever is larger)'))
    return issues


_CHOOSE_PARITY = ('Set a magnetic_insulation (odd image), or a symmetry or perfect_magnetic_conductor (even image) '
                  'feature there to choose the image parity explicitly')


def _validate_transient(vctx, physics_spec, settings_values):
    """Face conflicts, the mirror planes (mirror_plane_issues: no magnetic_field on any plane), a moving band beside a
    plane, a rotating one axisymmetric, the axisymmetric axis rules, one external field and no natural face condition
    on the faces it holds (not beside infinite elements or a bem_exterior: the field is applied at infinity, the build
    and that feature check those faces), the material rules (once per model), displacement_current
    (transient_displacement_issues), scipy, a cusolver_qr node (error), the host direct size limits."""
    path = ('physics', physics_spec.name)
    axisymmetric = is_axisymmetric(settings_values)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = face_conflicts(vctx, physics_spec, _FACE_FEATURES, path)
    issues.extend(curie_issues(vctx, physics_spec))
    issues.extend(mirror_plane_issues(vctx, physics_spec, _FACE_FEATURES, axisymmetric,
                                      refused_face_types=frozenset({'magnetic_field'}), choose_text=_CHOOSE_PARITY))
    mirrors = mirror_faces(vctx.spec, physics_spec.name)
    bands = [feature.name for feature in enabled if feature.type == 'moving_band']
    linear_bands = [feature.name for feature in enabled if feature.type == 'linear_moving_band']
    if bands and mirrors:
        issues.append(Issue('error', path, f"moving band '{bands[0]}' beside the model mirror planes "
                                           f"{', '.join(sorted(mirrors))}: a turning rotor has no mirror image; model "
                                           'the full machine'))
    if linear_bands and mirrors:
        issues.append(Issue('error', path, f"linear moving band '{linear_bands[0]}' beside the model mirror planes "
                                           f"{', '.join(sorted(mirrors))} is not supported: a "
                                           'perfect_magnetic_conductor on that outer face gives the same field, with '
                                           'the totals of the drawn side only'))
    if axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, MAGNETIC_TRANSIENT_TYPE_NAME,
                                          axis_severity='error',
                                          axis_consequence='A_phi = 0 is held there; remove x_lo from the selection'))
        if bands:
            issues.append(Issue('error', path, f"moving band '{bands[0]}' needs geometry 'planar': a rotor turning "
                                               'about z is no body of revolution about the axis (a mover sliding '
                                               'along the axis: linear_moving_band)'))
    externals = [feature.name for feature in enabled if feature.type == 'external_field']
    if len(externals) > 1:
        issues.append(Issue('error', path, f"{len(externals)} external_field features ({', '.join(externals)}): at "
                                           'most one per physics (each holds the same window edge)'))
    # beside a layer or a BEM exterior: applied at infinity
    if externals and not has_infinite_elements(physics_spec) and not enabled_exterior(physics_spec):
        held = [face for face in _OUTER_FACES
                if face not in mirrors and not (axisymmetric and face == 'x_lo')]
        for feature, entities in enabled_feature_entities(vctx, physics_spec, _NATURAL_FACE_FEATURES):
            on_held = [face for face in held if face in entities]
            if on_held:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"external_field '{externals[0]}' holds A on {', '.join(on_held)}, where this "
                                    f'{feature.type} feature sets a natural condition: remove it from the face (only '
                                    'model mirror planes keep their own condition)'))
    issues.extend(_material_issues(vctx, physics_spec))
    issues.extend(transient_displacement_issues(vctx, physics_spec, settings_values, MAGNETIC_TRANSIENT_TYPE_NAME,
                                                False, _DRIVE_FEATURES,
                                                ('solid_conductor', 'moving_conductor', *_BAND_SERIES),
                                                is_periodic_study(vctx.spec)))
    issues.extend(surface_issues(vctx, physics_spec, settings_values, _FACE_FEATURES | {'external_field'}, mirrors))
    issues.extend(homogenization_issues(vctx, physics_spec, settings_values, is_periodic_study(vctx.spec)))
    if is_periodic_study(vctx.spec):
        issues.extend(periodic_issues(vctx, physics_spec, enabled))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_TRANSIENT_TYPE_NAME} assembles on the host with scipy: pip '
                                           'install scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_TRANSIENT_TYPE_NAME} "
                                           'factorises host matrices: use a host direct or cuDSS back end, or '
                                           'Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH and superlu_sized(vctx, physics_spec, _unknowns(mesh)):
        unknowns = _unknowns(mesh)
        if unknowns > SPLU_LIMIT_UNKNOWNS:
            issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the '
                                               'host direct solver: coarsen the mesh or run on the gpu with cuDSS, or '
                                               f'take {host_library_remedy()}'))
        elif unknowns > SPLU_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'{unknowns:,} unknowns: every nonlinear Newton iteration '
                                                 'refactorises (or recycles) a host factor of many GB'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticTransientFEMPhysics with the build's 'linear' runtime (periodic_study: a periodic_steady_state study
    builds no time-domain series), the model mirror faces (core.mirror.mirror_faces,
    this physics' signs; before the coils and conductors: their image factors) and one add_bh_curve per material
    region with a bh_curve."""
    from .solver_transient_fem import MagneticTransientFEMPhysics   # lazy: the solver imports cupy
    solver = MagneticTransientFEMPhysics(ctx.domain, values['time_step'], thickness=values['thickness'],
                                         nonlinear_tolerance=values['nonlinear_tolerance'],
                                         nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                         host_solver=ctx.solvers(physics_spec.name)['linear'],
                                         axisymmetric=is_axisymmetric(values), time_scheme=values['time_scheme'],
                                         hysteresis_model=values['hysteresis_model'],
                                         adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING],
                                         time_tolerance=values[TIME_TOLERANCE_SETTING],
                                         periodic_study=is_periodic_study(ctx.spec),
                                         displacement=bool(values[DISPLACEMENT_SETTING]))
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # periodic / sector ties and copy factor: before the coils
    for region in ctx.material_regions:
        raw_rows = region.properties.get(BH_CURVE_PROPERTY)
        if raw_rows is not None:
            rows = resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: raw_rows}, ctx.parameters)[BH_CURVE_PROPERTY]
            solver.add_bh_curve(region.mask, rows)
    return solver


_N_FIELDS = 9          # solver_transient_fem.TRANSIENT_FIELD_NAMES
_CSR_COPIES = 6        # host float64 CSR copies: tangent, mass, their sum, the free rows, the free block, factor input
# float64 values per rule point kept by the solver (_set_active): weights, the curl operator (2 x 3), the points (2), g,
# w g^2, the last step's B and H (2 + 2)
_POINT_VALUES = 15
# float64 values per FEM element kept: the linear, mass and curve element blocks (3 x 9), the mean operator (6), int
# phi and int g phi (3 + 3), measure, section, mean g, the last energy, the last mean B (2)
_ELEMENT_VALUES = 45
_EVALUATION_POINT_VALUES = 8     # one _constitutive: B, H (2 + 2), the curve tangent (2 x 2; an upper bound)
_EVALUATION_ELEMENT_VALUES = 5   # mean B, mean H, energy
_EVALUATIONS_ALIVE = 3           # the accepted, the candidate and a line-search trial evaluation
_DOF_VECTORS = 14      # float64 per dof: A, guess, proposal, history, loads, force, residual, rhs, held values (+ the
                       # previous A of BDF2 and its history term)
_CURVE_POINT_VALUES = 12   # float64 per saturating rule point of the curve terms: |B|, secant, slope, density,
                           # direction (2), the tangent (4), temporaries (2)
_JA_ARRAYS = 40        # float64 (n, 2) arrays per hysteretic element of one Jiles-Atherton evaluation (state, trial,
                       # sub-increment temporaries; uncalibrated)
_VECTOR_JA_ARRAYS = 30   # float64 (n, 2, 2) arrays of the vector model's slopes and their products (uncalibrated)
_BAND_COPIES = 4       # float64 CSR copies of the band block: pattern, slots, kept and turned values, factor input
# complex values of the field basis per band element and harmonic: one per wave, axisymmetric (Bessel functions of order
# 0 and 1) one per wave and component
_BAND_BASIS_VALUES = {False: 2, True: 4}
# complex (orders, elements) arrays of the harmonic field window: the running sums, the coefficients of the last two
# windows, one segment's integrals and the new coefficients at a window close
_HARMONIC_COMPLEX_COPIES = 5
# displacement_current (solver_transient_fem._bind_permittivity, the rate state): float64 per FEM element (eps0 eps_dc
# and the 3 x 3 mass block) and per dof (rate, rate one step back, the step's rate history, its displacement load,
# acceleration, M_eps acceleration)
_PERMITTIVITY_ELEMENT_VALUES = 10
_RATE_VECTORS = 6
# condensed band: dense (amplitudes)^2 arrays (compliance, turned system, its LU copy) and float64 (dofs, columns) blocks
# of the set-up's block solve (loads, responses) of moving_band._COMPLIANCE_COLUMNS columns
_CONDENSED_DENSE_COPIES = 3
_CONDENSED_BLOCK_VALUES = 2 * 64


def _rule_points() -> dict:
    """Rule points per triangle: planar one (B of P1 is constant), axisymmetric the degree-4 rule."""
    return {False: 1, True: len(triangle_rule(_AXISYMMETRIC_DEGREE).weights)}


def _enabled(context, feature_type) -> list:
    return [feature for feature in context.physics_spec.features if feature.enabled and feature.type == feature_type]


def _circuit_coils(context) -> int:
    """Enabled coils with drive 'circuit' (the external circuit's ports)."""
    return sum(1 for feature in _enabled(context, 'coil') if feature.params.get('drive') == 'circuit')


def _harmonic_orders(context) -> float:
    """n_harmonics + 1 of the enabled harmonic_analysis (0 without one)."""
    analyses = _enabled(context, 'harmonic_analysis')
    if not analyses:
        return 0.0
    count = plain_number(analyses[0].params.get('n_harmonics', 5), context.parameters)
    return float(max(int(count or 5), 1) + 1)


def _saturating_fraction(context, mesh) -> float:
    """Upper bound on the share of elements with a saturating curve (0 without one)."""
    if not (context.material_sets(SATURATION_ARRAY) or context.material_sets(BH_CURVE_PROPERTY)):
        return 0.0
    return painted_fraction(mesh, possible_material_names(context.spec,
                                                          lambda properties: _saturates(properties,
                                                                                        context.parameters)))


_MAGNET_LAW_VALUES = 14           # MagnetLaw per law row (point): axis 2, parameters 9, cap, row maps
_MAGNET_EVALUATION_VALUES = 14    # evaluate per point: along, across, H_par, J, slope, w, tangent, temporaries
_SUPERCONDUCTOR_VALUES = 6 * 8 + 3 * 3 + 8   # per element: 6 points x (weights, E, J, dJ/dE, temporaries), dofs, tangent


def _memory_estimate(settings_values, mesh, context):
    """Host: the CSR copies of one Newton operator, the factor (float64 SuperLU, counted fill; MUMPS / PARDISO
    scaled; cuDSS: harmonic_direct.cudss_ldlt_items; the harmonic balance's per-order factors complex128) and the
    GMRES basis of its kept-factor re-solves (circuit.kept_factor_krylov_item; not on cuDSS), the rule-point and
    element arrays (1 point per element planar, 6 axisymmetric), the live constitutive evaluations, A and its history, loads and Newton vectors, the element
    results, the saturating points' curve terms, the Jiles-Atherton state where a material sets ja_ms (all elements
    counted), the harmonic windows, the external circuit's cached port responses (core.circuit.response_cache_bytes);
    a linear model without a moving band beside a circuit on a host back end keeps OPERATOR_CACHE_SIZE c0 / dt
    operators (factor, free block and assembled matrix; responses per operator; the solver's _caches_operators, an
    upper figure: a fixed dt without landings fills one); device: the float32 element state (uncalibrated)."""
    from .operator_cache import OPERATOR_CACHE_SIZE   # (no cupy; lazy like the 3D estimate)
    dofs = _unknowns(mesh)
    elements = int(mesh.n_elements)
    points = elements * _rule_points()[is_axisymmetric(settings_values)]
    entries = int(round(lagrange_entries_per_dof(mesh, 1) * dofs))
    moving = bool(motion_term_features(context.physics_spec))   # the motion term makes the operator an LU
    fill = mesh_factor_entries(mesh, 1, dofs, periodic=closed_axes(context.physics_spec, 2))
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (float64, FEM counted fill)',
                                          fill, dofs, entries, value_bytes=FLOAT64_BYTES, symmetric=not moving)
    # one operator's complex factor: the harmonic balance's per order (periodic_fem)
    single_factor = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, FEM counted fill)',
                                           fill, dofs, entries, symmetric=not moving)
    built_items = (('host matrices (CSR copies)', _CSR_COPIES * FLOAT64_CSR_ENTRY_BYTES * entries),
                   ('rule-point arrays (host float64)', _POINT_VALUES * FLOAT64_BYTES * points),
                   ('element blocks, integrals and dof maps (host)', _ELEMENT_VALUES * FLOAT64_BYTES * elements
                    + 3 * INT64_BYTES * elements),
                   ('constitutive evaluations (host float64)',
                    _EVALUATIONS_ALIVE * FLOAT64_BYTES * (_EVALUATION_POINT_VALUES * points
                                                          + _EVALUATION_ELEMENT_VALUES * elements)),
                   ('A, history, loads and Newton vectors (host)',
                    (_DOF_VECTORS + 2) * FLOAT64_BYTES * dofs),
                   ('element results and materials (host float64)', (_N_FIELDS + 10) * FLOAT64_BYTES * elements),
                   ('loss window of the heat port (host float64)', FLOAT64_BYTES * elements))
    conductors = len(_enabled(context, 'solid_conductor'))
    if conductors:   # a coupling vector each, the bordered copy of the free block
        built_items += (('solid-conductor coupling vectors and the bordered matrix (host)',
                         conductors * FLOAT64_BYTES * dofs + FLOAT64_CSR_ENTRY_BYTES * (entries + 2 * conductors
                                                                                         * dofs)),)
    if any(context.material_sets(name) for name in REMANENCE_ARRAYS):
        built_items += (('remanent flux density B_r (host float64)', 2 * FLOAT64_BYTES * elements),)
    if settings_values.get(DISPLACEMENT_SETTING):
        built_items += (('displacement current: permittivity mass blocks and matrix, rate state (host float64)',
                         _PERMITTIVITY_ELEMENT_VALUES * FLOAT64_BYTES * elements + FLOAT64_CSR_ENTRY_BYTES * entries
                         + _RATE_VECTORS * FLOAT64_BYTES * dofs),)
    circuit_coils = _circuit_coils(context)
    saturating = _saturating_fraction(context, mesh)
    nonlinear = bool(saturating or context.material_sets('ja_ms') or context.material_sets(MAGNET_PARAMS[0].name)
                     or _enabled(context, 'superconductor'))
    operators = (OPERATOR_CACHE_SIZE if circuit_coils and not nonlinear and not _moving_bands(context)
                 and not linear_solver_cudss(context.solvers) else 1)   # the solver's _caches_operators
    if circuit_coils:   # core.circuit.FieldCircuit: one cached response per port and kept operator (real solves)
        built_items += (('external-circuit port responses (host float64)',
                         int(response_cache_bytes(dofs, circuit_coils, FLOAT64_BYTES, entries=operators))),)
    if not linear_solver_cudss(context.solvers):   # GMRES on the kept factor after an operator change
        built_items += (kept_factor_krylov_item(dofs, positive_definite=False),)
    if operators > 1:   # the further kept factors with their free block and assembled K + s M
        factor_items += ((f'{operators - 1} further cached c0 / dt operators: factors and matrices (host, the '
                          'adaptive ladder and landings)',
                          (operators - 1) * (sum(size for _, size in factor_items)
                                             + 2 * FLOAT64_CSR_ENTRY_BYTES * entries)),)
    if saturating:
        built_items += (('saturating curve terms (host float64)',
                         int(_EVALUATIONS_ALIVE * _CURVE_POINT_VALUES * FLOAT64_BYTES * saturating * points)),)
    if context.material_sets('ja_ms'):
        per_row = _JA_ARRAYS * 2 + (_VECTOR_JA_ARRAYS * 4 if settings_values.get('hysteresis_model') == 'vector'
                                    else 0)
        built_items += (('Jiles-Atherton state and evaluation (host float64)', per_row * FLOAT64_BYTES * elements),)
    if context.material_sets(MAGNET_PARAMS[0].name):   # law arrays per point and the live evaluations' temporaries
        built_items += (('nonlinear magnet law and evaluations (host float64, all points counted)',
                         (_MAGNET_LAW_VALUES + _EVALUATIONS_ALIVE * _MAGNET_EVALUATION_VALUES) * FLOAT64_BYTES
                         * points),)
    if _enabled(context, 'superconductor'):   # the degree-4 rule (6 points) and the live J(E) terms per element
        built_items += (('superconductor rule and power-law terms (host float64, all elements counted)',
                         _SUPERCONDUCTOR_VALUES * FLOAT64_BYTES * elements),)
    if not is_axisymmetric(settings_values) and (_enabled(context, 'superconductor')
                                                 or _enabled(context, 'external_field')):
        built_items += (('net-current border of the passive pieces: the bordered matrix (host)',   # (_bind_pieces)
                         FLOAT64_CSR_ENTRY_BYTES * (entries + 2 * dofs)),)
    if _enabled(context, 'core_loss'):
        # window sums (3), 2 x 16 projection extremes, 8 parameters, 3 densities per element (all elements counted)
        built_items += (('core-loss windows (host float64, all elements counted)', 46 * FLOAT64_BYTES * elements),)
    orders = _harmonic_orders(context)
    if orders:   # the complex windows of the field, its three maps
        built_items += (('harmonic analysis windows (host complex128)',
                         int(_HARMONIC_COMPLEX_COPIES * COMPLEX128_BYTES * orders * elements
                             + 3 * FLOAT64_BYTES * elements)),)
    periodic_study = is_periodic_study(context.spec)
    periodic_band = None   # (circle dofs, amplitudes, harmonics, largest order shift, band elements) of the HB
    for band in _moving_bands(context):   # the dense block's pattern and value copies, the field basis matrices
        inner, outer, annulus_elements, harmonics = _band_counts(band, mesh, context)
        basis_values = _BAND_BASIS_VALUES[is_axisymmetric(settings_values)]
        built_items += (('moving-band dense block (host, uncalibrated)',
                         int(_BAND_COPIES * FLOAT64_CSR_ENTRY_BYTES * (inner + outer) ** 2)),
                        (f'moving-band field basis ({basis_values} x complex128 per band element and harmonic, host)',
                         int(basis_values * COMPLEX128_BYTES * annulus_elements * harmonics)))
        amplitudes = _band_amplitudes(harmonics, context)
        if periodic_study:   # periodic_band.PeriodicBand: shift m n / n_min with m = 1 assumed (uncalibrated)
            turning = plain_number(band.params.get('speed', 0.0), context.parameters) not in (None, 0, 0.0)
            shift = (2.0 * harmonics - 1.0 if _band_sector(context)[1] else harmonics) if turning else 0.0
            periodic_band = (inner + outer, amplitudes, harmonics, shift, annulus_elements)
        elif not (saturating or context.material_sets('ja_ms')):   # its own real factor beside the one above
            built_items += (('condensed moving band of a linear model (host float64)',
                             int(FLOAT64_BYTES * (_CONDENSED_DENSE_COPIES * amplitudes ** 2
                                                  + amplitudes * (inner + outer)
                                                  + min(_CONDENSED_BLOCK_VALUES, 2 * amplitudes) * dofs))),)
    built_items += surface_memory_items(context, mesh)
    built_items += moving_memory_items(context.physics_spec, mesh, 1, is_axisymmetric(settings_values), True)
    built_items += homogenization_memory_items(context, mesh, _rule_points()[is_axisymmetric(settings_values)])
    if periodic_study:   # harmonic balance: one factor per kept order (periodic_fem.py)
        interior, one_sided, _, _ = edge_counts(context, mesh)   # 2 x 2 trace blocks (4 x 4 on a two-sided sheet)
        built_items += periodic_memory_items(context, dofs, int(saturating * points), single_factor,
                                             ports=circuit_coils, circuit_size=periodic_circuit_size(context),
                                             surface_entries=16.0 * interior + 4.0 * one_sided, band=periodic_band,
                                             homogenized_elements=homogenized_elements(context, mesh),
                                             magnet_points=(points if context.material_sets(MAGNET_PARAMS[0].name)
                                                            else 0),
                                             hysteretic_elements=elements * painted_fraction(
                                                 mesh, possible_material_names(context.spec, sets_ja)),
                                             exterior_dofs=exterior_trace_dofs(mesh, context))
    cudss = cudss_ldlt_estimate_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES,
                                      value_bytes=COMPLEX128_BYTES if periodic_study else FLOAT64_BYTES,
                                      symmetric=not moving)
    if periodic_study:   # every kept order's factor stays on the device
        cudss = periodic_cudss_items(context, cudss, exterior_trace_dofs(mesh, context), symmetric=not moving)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items, **cudss)


# Host work of the step loop (solver_transient_fem, moving_band, hysteresis, transient_harmonics), counted from the
# code: bytes read + written by the numpy passes, numpy calls (they bound small meshes); never fitted to seconds
_EVALUATION_BYTES_PER_POINT = 400   # _constitutive: B, the linear H, energies, mean H, int Q^T H w
_EVALUATION_BYTES_PER_ELEMENT = 250  # _constitutive: the local gather, mean B, the force scatter
_EVALUATION_NUMPY_CALLS = 30
_CURVE_BYTES_PER_POINT = 550        # _constitutive on a saturating point: |B|, the curve terms (node band incl.), H,
                                    # the 2 x 2 tangent
_CURVE_NUMPY_CALLS = 46
_TANGENT_BYTES_PER_ELEMENT = 520    # _tangent_matrix: linear + scale mass blocks, blocks_csr on the kept pattern
_CURVE_BLOCK_BYTES_PER_POINT = 350  # curl_tangent_blocks of a saturating point and its add
_JA_BLOCK_BYTES_PER_ELEMENT = 300   # G^T S G / V of a hysteretic element and its add
_SOLVE_BYTES_PER_DOF = 200          # _solve_field: rhs, base residual, update and change norms
_SOLVE_NUMPY_CALLS = 40
_RESIDUAL_BYTES_PER_DOF = 184       # _residual_norm (nonlinear): base residual, the bordered / circuit terms, norms
_RESIDUAL_NUMPY_CALLS = 33          # (the floor's mass-term gathers and norms, the JA |B| maxima included)
_OPERATOR_PASSES = 6                # _free_block: row and column restriction, the factor's input copy
_OPERATOR_NUMPY_CALLS = 150         # the scipy sparse constructors and their index checks included
_TURNED_BYTES_PER_ENTRY = 32        # _turned_operator: the kept values' copy, the factor's input copy
_GMRES_NUMPY_CALLS = 40             # scipy gmres per iteration
_STEP_BYTES_PER_ELEMENT = 1500      # _finish_step: the element fields, q_eddy, J, w_hyst, the loss window
_STEP_BYTES_PER_POINT = 200         # _finish_step: the step flux, the trapezoid work, the axisymmetric q_eddy rule
_STEP_NUMPY_CALLS = 250
_JA_BYTES_PER_VALUE = 400           # per field component of JilesAtherton.evaluate around its sub-increments
_JA_FLOPS_PER_INCREMENT = 200       # per component and sub-increment: sinh and tanh (~40 each), 6 divisions, ~25 others
_JA_NUMPY_CALLS = 50
# displacement_current per accepted step: the products M_eps (load, acceleration, electric energy) and ~8 vector passes;
# a nonlinear model adds one M_eps product per residual (_mass_term); the mass blocks once per build
_DISPLACEMENT_STEP_PRODUCTS = 3
_DISPLACEMENT_BYTES_PER_DOF = 128
_DISPLACEMENT_NUMPY_CALLS = 20
_PERMITTIVITY_BLOCK_BYTES_PER_ELEMENT = 300   # the mass blocks (as the sigma mass's) and their CSR
# VectorJilesAtherton's host twin per row and sub-increment, flops = first + second x components^2 (a division ~15, as
# above): sinh, tanh, the norms and limiter / the Jacobian, the c x c elimination with c right sides, the products
_VECTOR_JA_FLOPS = (240, 64)
_HARMONIC_BYTES_PER_VALUE = 200     # RunningHarmonics.add per element and order: the segment integrals, the sum
_HARMONIC_CALLS_PER_ORDER = 12      # numpy calls per order and signal of one add
_BAND_BLOCK_BYTES_PER_ENTRY = 40    # per entry of the dense block: the turning part and its scatter into kept values
_BAND_FIELD_BYTES = 16              # MovingBand.flux per value of the complex basis (_BAND_BASIS_VALUES)
_BAND_FIELD_FLOPS = 8.0             # the same: a complex multiply-add
_CONDENSED_BYTES_PER_ENTRY = 120    # CondensedBand.turn per entry of the dense system: apply_turning, the LU's copy
_CONDENSED_NUMPY_CALLS = 110        # turn and torque (apply_turning twice, lu_factor, lu_solve), the speed equation


def _moving_bands(context) -> list:
    return [band for feature_type in _BAND_SERIES for band in _enabled(context, feature_type)]


def _band_sector(context) -> tuple:
    """(copies, antiperiodic) of the rotational periodic_condition the moving band turns in ((1, False): the full
    turn; an unresolved sector angle counts as the full turn); beside a translation (a linear band) copies is 1."""
    for feature in _enabled(context, PERIODIC_FEATURE):
        params = feature.params if isinstance(feature.params, dict) else {}
        if params.get('transform', 'translation') != 'rotation':
            return 1, params.get('periodicity', 'periodic') == 'antiperiodic'
        angle = plain_number(params.get('sector_angle', 90.0), context.parameters)
        if angle:
            return max(int(round(360.0 / angle)), 1), params.get('periodicity', 'periodic') == 'antiperiodic'
    return 1, False


def _band_counts(band, mesh, context) -> tuple:
    """(inner circle dofs, outer circle dofs, annulus elements, harmonics) of a moving_band feature: the built mesh's
    edges on circle objects of its radii (an arc of a sector: its segments, the end node folded into the start one),
    else the circumferences (/ sector copies) over the mean element edge; harmonics per sector. A linear band: the
    edges on a rectangle object of the strip's size, else the period over the mean element edge."""
    def number(name, default):
        value = plain_number(band.params.get(name, default), context.parameters)
        return default if value is None else value
    x_low, x_high, y_low, y_high = mesh.extent
    mean_edge = math.sqrt(4.0 / math.sqrt(3.0) * (x_high - x_low) * (y_high - y_low) / int(mesh.n_elements))
    if band.type == 'linear_moving_band':
        vertical = band.params.get('direction', 'x') == 'y'
        length, height = y_high - y_low if vertical else x_high - x_low, number('gap_height', 1e-3)
        line = max(length / mean_edge, 6.0)
        for shape in context.spec.geometry:
            if shape.kind != 'rectangle' or not mesh.outline_edges.get(shape.name):
                continue
            x0, y0, x1, y1 = (plain_number(shape.params.get(key), context.parameters) or 0.0
                              for key in ('x0', 'y0', 'x1', 'y1'))
            sides = (abs(y1 - y0), abs(x1 - x0)) if vertical else (abs(x1 - x0), abs(y1 - y0))
            if math.isclose(sides[0], length, rel_tol=1e-6) and math.isclose(sides[1], height, rel_tol=1e-6):
                line = max(0.5 * mesh.outline_edges[shape.name] * length / (length + height), 2.0)   # one long side
        elements = max(length * height / (math.sqrt(3.0) / 4.0 * (length / line) ** 2), 2.0 * line)
        return line, line, elements, number('harmonics', 0) or max(line // 2, 1.0)
    copies, _ = _band_sector(context)
    radii = number('inner_radius', 1e-2), number('outer_radius', 1.1e-2)
    circles = {shape.name: plain_number(shape.params.get('r'), context.parameters) or 0.0
               for shape in context.spec.geometry if shape.kind == 'circle'}
    nodes = []
    for radius in radii:
        built = [mesh.outline_edges[name] for name, circle_radius in circles.items()
                 if mesh.outline_edges.get(name) and math.isclose(circle_radius, radius, rel_tol=1e-6)]
        nodes.append(float(built[0]) if built else max(2.0 * math.pi * radius / copies / mean_edge, 6.0))
    gap_edge = 2.0 * math.pi * sum(radii) / copies / sum(nodes)
    annulus = math.pi * (radii[1] ** 2 - radii[0] ** 2) / copies
    elements = max(annulus / (math.sqrt(3.0) / 4.0 * gap_edge ** 2), sum(nodes))   # at least one layer of triangles
    resolved = max(min(nodes) // 2, 1.0)
    return (*nodes, elements, number('harmonics', 0) or resolved)   # more than resolved run too (MovingBand.bind warns)


def _band_amplitudes(harmonics, context) -> float:
    """MovingBand.amplitude_count: Re, Im per harmonic and (not across antiperiodic sector ties) the mean on both
    circles."""
    return 2.0 * (2.0 * harmonics + (0.0 if _band_sector(context)[1] else 1.0))


def _fastest_frequency(context) -> float:
    """Highest frequency [Hz] of the enabled periodic drives (a sum of sines: its fundamental x its largest order), 0
    without one."""
    fastest = 0.0
    for feature in context.physics_spec.features:
        if not feature.enabled or feature.type not in _DRIVE_FEATURES:
            continue
        params = feature.params
        kind = params.get('waveform', 'sine')
        if kind not in PERIODIC_KINDS or (feature.type == 'coil' and params.get('drive', 'current') != 'current'):
            continue
        order = 1.0
        if kind == 'sum_of_sines':
            try:
                order = max(term[0] for term in feature_harmonics(params, context.parameters))
            except ValueError:   # reported by the feature
                order = 1.0
        fastest = max(fastest, (plain_number(params.get('frequency', 50.0), context.parameters) or 0.0) * order)
    return fastest


def ja_sub_increments(context, time_step) -> float:
    """Mean Jiles-Atherton sub-increments per evaluation: B swinging between -mu0 Ms and mu0 Ms at the fastest periodic
    drive (without one: JA_STEPS_PER_PERIOD_GUESS steps per period)."""
    fastest = _fastest_frequency(context)
    steps_per_period = 1.0 / (fastest * time_step) if fastest > 0.0 else JA_STEPS_PER_PERIOD_GUESS
    return max(4.0 / (max(steps_per_period, 2.0) * MAX_SUBSTEP_FRACTION), 1.0)


def _harmonic_signals(context) -> float:
    """Scalar series of the harmonic analysis: 3 per coil, 2 per solid conductor, a band's torque, 1 per probe."""
    return float(3 * len(_enabled(context, 'coil')) + 2 * len(_enabled(context, 'solid_conductor'))
                 + len(_moving_bands(context)) + len(_enabled(context, 'probe')))


def jiles_atherton_ops(evaluations, rows, components, increments) -> tuple:
    """Ops of `evaluations` JilesAtherton.evaluate calls on `rows` rows: the sub-increments of its host twin (each value
    its own count: `increments` along one driven component, one on the others) and the numpy passes around it."""
    sub_increments = rows * (increments + components - 1.0)
    return ((evaluations, te.DenseFlops(_JA_FLOPS_PER_INCREMENT * sub_increments, host=True)),
            (evaluations, te.HostStream(_JA_BYTES_PER_VALUE * components * rows)),
            numpy_calls(_JA_NUMPY_CALLS * evaluations))


def vector_jiles_atherton_ops(paths, rows, components, increments) -> tuple:
    """Ops of `paths` path integrations of VectorJilesAtherton on `rows` rows (one per evaluate, 2 (components - 1) more
    with its tangent): `increments` sub-increments of its host twin per row and the numpy passes around it."""
    first, per_square = _VECTOR_JA_FLOPS
    return ((paths, te.DenseFlops((first + per_square * components ** 2) * rows * increments, host=True)),
            (paths, te.HostStream(_JA_BYTES_PER_VALUE * components * rows)),
            numpy_calls(_JA_NUMPY_CALLS * paths))


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step) the field solves (1, nonlinear x NEWTON_ITERATIONS_GUESS, a dynamic rotor x
    MOTION_ITERATIONS_GUESS) with their constitutive evaluations (one more per field solve), tangent assembly and
    residual norms (nonlinear), band block, curve and Jiles-Atherton work, the 'linear' role (real float64 factors; a
    changed operator: GMRES on the old host factor, else refactorised; a linear model factorises once, twice with
    bdf2, its turning rotor the first angles and then once more: the condensed band's small dense system per angle), the energies, fields and
    harmonic windows of the accepted step. Line-search halvings (counter line_search_steps) are not priced. With an
    external circuit the steps are counted at time_step plus the item 'external circuit sub-steps' (its breakpoint
    landings and adaptive steps, each priced as one step: circuit_feature.circuit_substep_item); switching events and
    retakes are not estimated. An infinite-element layer's elements stay priced as FEM elements (an upper bound of
    its one constant CSR product per evaluation; its build-time blocks are one pass like the FEM elements'). A BEM
    exterior: its build (exterior_build_time), one product per evaluation, its entries in the operator and n^3 / 3
    flops of its fill per further factorisation."""
    unknowns = float(_unknowns(mesh))
    elements = float(mesh.n_elements)
    axisymmetric = is_axisymmetric(settings_values)
    points_per_element = float(_rule_points()[axisymmetric])
    time_step = float(settings_values['time_step'])
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    hysteretic = context.material_sets('ja_ms')
    saturating = _saturating_fraction(context, mesh)
    nonlinear = (hysteretic or saturating > 0.0 or context.material_sets(MAGNET_PARAMS[0].name)
                 or any(feature.type == 'superconductor' for feature in features))   # Newton per step
    bands = _moving_bands(context)
    dynamic = any(band.params.get('motion') == 'dynamic' for band in bands)
    turning = dynamic or any(band.params.get('speed', 0.0) != 0.0 for band in bands)
    changing = nonlinear or turning
    angles = float(MOTION_ITERATIONS_GUESS) if dynamic else 1.0   # rotor angles per step
    iterations = angles * (NEWTON_ITERATIONS_GUESS if nonlinear else 1.0)   # field solves per step
    iterations_kind = 'guess' if nonlinear or dynamic else 'exact'
    # a Newton loop evaluates its start once, then each proposal; a linear model the accepted field only
    evaluations = iterations + angles if nonlinear else 1.0
    evaluations_kind = 'guess' if nonlinear else 'exact'
    circuit_coils = _circuit_coils(context)
    counters = ('solvers', context.name, 'counters')
    field_solves = (*counters, 'newton_iterations')
    # assembled per field solve with the nonlinear tangent, else once per scale (bdf2: the backward-Euler first step
    # and the BDF2 steps)
    per_operator = (dict(count=iterations, count_kind=iterations_kind, per_step=True, counter=field_solves)
                    if nonlinear else dict(count=2.0 if bdf2 else 1.0))

    entries = lagrange_entries_per_dof(mesh, 1) * unknowns
    fem_elements, band_entries = elements, 0.0
    amplitudes, first_angles, condensed = 0.0, 0.0, False   # moving_band.CondensedBand, after first_angles turned ones
    items = []
    for band in bands:
        inner, outer, annulus_elements, harmonics = _band_counts(band, mesh, context)
        block = (inner + outer) ** 2
        band_entries += block
        fem_elements = max(fem_elements - annulus_elements, 1.0)
        if turning and not nonlinear:
            amplitudes = _band_amplitudes(harmonics, context)
            first_angles = float(math.ceil(amplitudes / _TURNED_ANGLE_SOLVES))
            duration = context.count('step_duration')
            condensed = duration is None or angles * float(duration) / time_step > first_angles
        turned_bytes = 0.0 if nonlinear else _TURNED_BYTES_PER_ENTRY * (entries + block)
        block_ops = (te.DenseFlops(4.0 * inner * harmonics * outer, host=True),   # real product over 2 N rows
                     te.HostStream(_BAND_BLOCK_BYTES_PER_ENTRY * block + turned_bytes), numpy_calls(40))
        if condensed:
            items += [te.TimeItem('moving-band block', 'angle', first_angles, 'exact', block_ops),
                      te.TimeItem('condensed band angles', 'angle', angles, 'guess' if dynamic else 'bounded',
                                  (te.DenseFlops(2.0 / 3.0 * amplitudes ** 3, host=True),   # LU of the dense system
                                   te.HostStream(_CONDENSED_BYTES_PER_ENTRY * amplitudes ** 2),
                                   numpy_calls(_CONDENSED_NUMPY_CALLS)), per_step=True,
                                  counter=(*counters, 'condensed_angles'))]
        else:
            items.append(te.TimeItem('moving-band block', 'angle', angles if turning else 1.0,
                                     'guess' if dynamic else 'exact', block_ops, per_step=turning,
                                     counter=(*counters, 'motion_iterations') if dynamic else ()))
        basis = _BAND_BASIS_VALUES[axisymmetric] * annulus_elements * harmonics
        items += [te.TimeItem('moving-band torque and field', 'step', 1.0, 'exact',
                              (te.HostStream(_BAND_FIELD_BYTES * basis),
                               te.DenseFlops(_BAND_FIELD_FLOPS * basis, host=True), numpy_calls(80)),
                              per_step=True)]
    trace_dofs = exterior_trace_dofs(mesh, context)   # nodes of a BEM exterior's dense block
    operator_entries = entries + band_entries + trace_dofs ** 2
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES
    fem_points = fem_elements * points_per_element
    curve_points = saturating * fem_points
    hysteretic_elements = (elements * painted_fraction(mesh, possible_material_names(context.spec, sets_ja))
                           if hysteretic else 0.0)

    tangent_bytes = (_TANGENT_BYTES_PER_ELEMENT * fem_elements + _CURVE_BLOCK_BYTES_PER_POINT * curve_points
                     + _JA_BLOCK_BYTES_PER_ELEMENT * hysteretic_elements)
    items += [te.TimeItem('element tangent blocks and assembly', 'assembly', **per_operator,
                          ops=(te.HostStream(tangent_bytes + 2.0 * csr_entry_bytes * entries), numpy_calls(30))),
              te.TimeItem('operator free block', 'operator', **per_operator,
                          ops=(te.HostStream(_OPERATOR_PASSES * csr_entry_bytes * operator_entries),
                               numpy_calls(_OPERATOR_NUMPY_CALLS))),
              te.TimeItem('element B, H and internal force', 'evaluation', evaluations, evaluations_kind,
                          (te.HostStream(_EVALUATION_BYTES_PER_POINT * fem_points
                                         + _EVALUATION_BYTES_PER_ELEMENT * fem_elements
                                         + _CURVE_BYTES_PER_POINT * curve_points),
                           numpy_calls(_EVALUATION_NUMPY_CALLS + (_CURVE_NUMPY_CALLS if saturating else 0))),
                          per_step=True),
              te.TimeItem('right-hand side and update', 'solve', iterations if nonlinear else 1.0, evaluations_kind,
                          (te.HostStream(_SOLVE_BYTES_PER_DOF * unknowns + 2.0 * csr_entry_bytes * entries),
                           numpy_calls(_SOLVE_NUMPY_CALLS)), per_step=True, counter=field_solves if nonlinear else ()),
              te.TimeItem('energies and element fields', 'step', 1.0, 'exact',
                          (te.HostStream(_STEP_BYTES_PER_ELEMENT * elements + _STEP_BYTES_PER_POINT * fem_points
                                         + csr_entry_bytes * entries),
                           numpy_calls(_STEP_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)),
                          per_step=True)]
    if trace_dofs:
        items.append(te.TimeItem('BEM exterior block products', 'evaluation', evaluations, evaluations_kind,
                                 (te.HostStream(csr_entry_bytes * trace_dofs ** 2), numpy_calls(6)), per_step=True))
    if nonlinear:   # the residual norms of each Newton iteration (the current and the full step's)
        items.append(te.TimeItem('residual norms of the line search', 'solve', 2.0 * iterations, 'guess',
                                 (te.HostStream(_RESIDUAL_BYTES_PER_DOF * unknowns + csr_entry_bytes
                                                * (entries + band_entries)),
                                  numpy_calls(_RESIDUAL_NUMPY_CALLS)), per_step=True))
    if hysteretic:
        increments = ja_sub_increments(context, time_step)
        if settings_values.get('hysteresis_model') == 'vector':   # the path and the tangent's two beside it
            ja_ops = vector_jiles_atherton_ops(3.0, hysteretic_elements, 2, increments)
        else:
            ja_ops = jiles_atherton_ops(1.0, hysteretic_elements, 2, increments)
        items.append(te.TimeItem('Jiles-Atherton evaluation', 'evaluation', evaluations, 'guess', ja_ops,
                                 per_step=True))
    items += surface_time_items(context, mesh, evaluations, evaluations_kind)
    # moving conductors: their (C + K_upwind) A in each residual (Newton: the base residual and two norms per
    # iteration) and the totals of the accepted step
    items += moving_time_items(context.physics_spec, mesh, 1, axisymmetric, True,
                               count=1.0 + (3.0 * iterations if nonlinear else 0.0),
                               count_kind=iterations_kind if nonlinear else 'exact', per_step=True)
    items += homogenization_time_items(context, mesh, points_per_element, evaluations, evaluations_kind)
    if settings_values.get(DISPLACEMENT_SETTING):   # (the s^2 M_eps blocks ride on the tangent assembly)
        items += [te.TimeItem('displacement current mass assembly', 'build', 1.0, 'exact',
                              (te.HostStream(_PERMITTIVITY_BLOCK_BYTES_PER_ELEMENT * elements
                                             + 2.0 * csr_entry_bytes * entries), numpy_calls(10))),
                  te.TimeItem('displacement current: rate history, load and electric energy', 'step', 1.0, 'exact',
                              (te.HostStream(_DISPLACEMENT_STEP_PRODUCTS * csr_entry_bytes * entries
                                             + _DISPLACEMENT_BYTES_PER_DOF * unknowns),
                               numpy_calls(_DISPLACEMENT_NUMPY_CALLS)), per_step=True)]
        if nonlinear:   # the M_eps product of each residual (the base residual and two norms per iteration)
            items.append(te.TimeItem('displacement term of the residuals', 'solve', 3.0 * iterations, 'guess',
                                     (te.HostStream(csr_entry_bytes * entries), numpy_calls(2)), per_step=True))
    items += machine_time_items(context.physics_spec)
    items += force_time_items(context.physics_spec, mesh, context.parameters)
    orders = _harmonic_orders(context)
    if orders:
        signals = _harmonic_signals(context)
        items.append(te.TimeItem('harmonic analysis windows', 'step', 1.0, 'exact',
                                 (te.HostStream(_HARMONIC_BYTES_PER_VALUE * orders * (elements + signals)),
                                  numpy_calls(_HARMONIC_CALLS_PER_ORDER * orders * (1.0 + signals))),
                                 per_step=True))

    on_cudss = linear_solver_cudss(context.solvers)
    recycled = changing and not on_cudss
    changed_operators = first_angles if condensed else iterations   # condensed: in all, else per step
    resolved = (context.solvers or {}).get('linear')
    choice = 'auto' if resolved is None else resolved.values.get('back_end', 'auto')
    library = host_curve_library('' if on_cudss else expected_back_end(choice, 'cpu', n_unknowns=unknowns))
    if condensed:
        block_solve = (te.DeviceSolve(unknowns, 2, rhs=amplitudes) if on_cudss else
                       te.HostSolve(unknowns, 2, False, rhs=amplitudes, scale=FEM_FILL_FACTOR, library=library))
        items.append(te.TimeItem('condensed band set-up', 'setup', 1.0, 'exact',
                                 (block_solve, te.HostStream(4.0 * FLOAT64_BYTES * amplitudes * unknowns),
                                  numpy_calls(_OPERATOR_NUMPY_CALLS))))
    if recycled:
        items.append(te.TimeItem(
            RECYCLED_ITEM, 'iteration', changed_operators * RECYCLED_GMRES_ITERATIONS_GUESS, 'guess',
            (te.HostSolve(unknowns, 2, False, scale=FEM_FILL_FACTOR, library=library),
             te.HostStream(FLOAT64_CSR_ENTRY_BYTES * operator_entries + 4 * FLOAT64_BYTES * unknowns),
             # real Gram-Schmidt against half the Krylov basis on average
             te.DenseFlops(2.0 * unknowns * 0.5 * RECYCLED_GMRES_ITERATIONS_GUESS, host=True),
             numpy_calls(_GMRES_NUMPY_CALLS)), limit=changed_operators * RECYCLE_MAX_ITERATIONS,
            per_step=not condensed,
            counter=('solvers', context.name, 'roles', 'linear', 'counters', 'gmres_iterations')))
    # condensed: two back-substitutions per step, with an external circuit per angle, right-hand side and port (every
    # factor is real: float64 values)
    solves = ((2.0 * angles * (1.0 + circuit_coils) if circuit_coils else 2.0) if condensed
              else iterations * (1.0 + circuit_coils) if changing else 1.0)
    linear = context.solver_work('linear', unknowns=unknowns, nnz=operator_entries, value_bytes=8, dimensions=2,
                                 solves=solves, solves_kind=iterations_kind, per_step=True,
                                 factorizations=(changed_operators * (REFACTORED_SHARE_GUESS if recycled else 1.0)
                                                 + (1.0 if condensed else 0.0)
                                                 if changing else 2.0 if bdf2 else 1.0),
                                 factorizations_kind='guess' if recycled else iterations_kind,
                                 factorizations_per_step=changing and not condensed,
                                 factor_scale=FEM_FILL_FACTOR * lu_factor_scale(context.physics_spec, context,
                                                                                unknowns),
                                 solve_scale=FEM_FILL_FACTOR, **({} if on_cudss else {'backend': 'cpu'}))
    if trace_dofs and changing:   # (the first factorisation's fill: exterior_build_time)
        items.append(te.TimeItem('BEM exterior block in the factorisation', 'factorisation',
                                 changed_operators * (REFACTORED_SHARE_GUESS if recycled else 1.0), 'guess',
                                 (te.DenseFlops(trace_dofs ** 3 / 3.0, host=True),), per_step=not condensed))
    missing = tuple(label for label, present in (
        ('core-loss windows', any(feature.type == 'core_loss' for feature in features)),
        ('external circuit network solve', circuit_coils > 0)) if present) + lu_not_estimated(context.physics_spec,
                                                                                                 context)
    estimate = te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=time_step), linear,
                           exterior_build_time(settings_values, mesh, context, None, order=1)))
    substeps, unpriced = circuit_substep_item(estimate, context.physics_spec, settings_values,
                                              context.count('duration'), context.count('step_duration'),
                                              context.parameters)
    return te.combine((estimate, te.TimeEstimate((() if substeps is None else (substeps,)), not_estimated=unpriced,
                                                 dt_limit=time_step)))


def _steps_in_time(settings_values):
    """Always: backward Euler / BDF2 with dt_limit = time_step (finite; with an external circuit the largest of its
    sub-steps), so the type steps a time_dependent study."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """hysteresis_energy, eddy_energy, eddy_loss, the energy bookkeeping (electric_energy with displacement_current),
    exterior_current with a planar bem_exterior, then <coil>_current / _voltage / _flux_linkage per enabled coil,
    <conductor>_current / _voltage per enabled solid_conductor, <band>_torque / _angle / _speed / _mechanical_work /
    _mechanical_power (+ _kinetic_energy / _friction_energy / _load_energy of a dynamic rotor, travel_scalar_names
    with end stops or a spring) of an enabled moving band (linear_moving_band: _force / _position for _torque /
    _angle), <feature>_steady / _steady_time / _change of a harmonic_analysis, <feature>_loss per core_loss, then
    the outputs of each enabled machine_outputs (definition_machine.machine_scalar_names)."""
    names = ['hysteresis_energy', 'eddy_energy', 'eddy_loss', 'input_energy', 'magnetic_energy',
             *(('electric_energy',) if settings_values.get(DISPLACEMENT_SETTING) else ()),
             'numerical_dissipation', 'energy_balance_error',
             *(('exterior_current',) if enabled_exterior(physics_spec) and not is_axisymmetric(settings_values)
               else ())]
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in ('current', 'voltage', 'flux_linkage'))
        elif feature.enabled and feature.type == 'solid_conductor':
            names.extend((f'{feature.name}_current', f'{feature.name}_voltage'))
        elif feature.enabled and feature.type in _BAND_SERIES:
            names.extend(f'{feature.name}_{key}' for key in (*_BAND_SERIES[feature.type], 'speed', 'mechanical_work',
                                                             'mechanical_power'))
            if feature.params.get('motion') == 'dynamic':
                names.extend(f'{feature.name}_{key}' for key in ('kinetic_energy', 'friction_energy', 'load_energy'))
                names.extend(f'{feature.name}_{key}' for key in travel_scalar_names(
                    feature, feature.type == 'linear_moving_band'))
        elif feature.enabled and feature.type == 'harmonic_analysis':
            names.extend(f'{feature.name}_{key}' for key in ('steady', 'steady_time', 'change'))
    return tuple(names + moving_scalar_names(physics_spec, is_axisymmetric(settings_values), work=True)
                 + core_loss_scalar_names(physics_spec) + superconductor_scalar_names(physics_spec)
                 + surface_scalar_names(physics_spec) + homogenization_scalar_names(physics_spec)
                 + machine_scalar_names(physics_spec) + winding_loss_scalar_names(physics_spec, cumulative=True))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    scheme = ('second-order backward differences' if (settings_values or {}).get('time_scheme') == 'bdf2'
              else 'backward Euler')
    unknown = ('the azimuthal vector potential (axisymmetric rings)' if is_axisymmetric(settings_values)
               else 'the out-of-plane vector potential')
    return (f'Linear finite elements on triangles for {unknown}, {scheme} in time with a Newton loop per step on the '
            'saturating and hysteretic elements.' + exterior_solve_text(physics_spec), [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('A = 0 on the selected outer faces: B . n = 0, field lines run along the face (a distant '
                           'boundary). The default of every outer face no other feature sets; on a model mirror plane '
                           'of another physics it makes A odd there.')
_PMC_DESCRIPTION = ('n x H = 0 on the selected outer faces (natural condition): field lines cross the face at right '
                    'angles (ideal iron). With no held face and no conductor A is pinned at one node (B unaffected). '
                    'On a model mirror plane of another physics it makes A even there. Not on a face an '
                    'external_field holds (validation error).')
_SYMMETRY_DESCRIPTION = (
    'dA/dn = 0 (natural) on the selected outer faces, which become model mirror planes where A is even: field lines '
    'cross the face at right angles, the mirror of an even current distribution (J equal on both sides, e.g. the '
    'midplane of a coil pair). Fields unfold across the face (A, J even; B normal to it even, B along it odd); the '
    'totals count the image: energies, losses and core-loss totals x 2 per plane (x 4 for a quarter model with two '
    'planes). A coil reaching a plane joins its image in series (voltage, flux linkage and resistance x 2, the same '
    'current); a solid conductor reaching one joins its image in parallel (current x 2, the same voltage; its drive '
    'current is that of the joined conductor). A solid conductor on a plane where A is odd (magnetic insulation as '
    'the mirror of another physics) raises: its image carries the opposite current. An external_field beside the '
    'plane must fit its parity (see external_field). Errors: another magnetic face feature on the face, a '
    'magnetic_field on any model mirror plane, a moving_band beside a plane, non-Cartesian domains, parity sectors (no '
    'odd mirror feature); axisymmetric: refused on x_lo (the axis) and x_hi. Does not anchor A: without a held face '
    'or a conductor A is pinned at one node.')
_FIELD_DESCRIPTION = (
    'Applied tangential magnetic field n x H = n x H0 f(t) on the selected outer window faces (natural condition, '
    'load -int (n x H0) . e phi ds, axisymmetric x r ds), f the waveform: H0 = (H_x, H_y) amplitude. A uniform field '
    'H_x on the y_lo and y_hi faces of a slab with perfect magnetic conductor sides drives a uniform H_x through it '
    '(the B-H loop of a sample). Normal components do nothing. Not on a model mirror plane or a face an external_field '
    'holds (validation errors).')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density B0 f(t) = (B_x, B_y) x the waveform, selection 'all' only, one per physics: A is "
    'held on every window-edge node of the outer faces that are no model mirror plane, at the exact potential of the '
    'uniform field, A0 = B_x (y - c_y) - B_y (x - c_x) per unit waveform (axisymmetric A_phi = B_y r / 2 with B_x = 0; '
    'the axis keeps A_phi = 0). Keep objects several object sizes from the edges (the edge holds the undisturbed '
    'field). Wins over magnetic insulation there; a perfect magnetic conductor, symmetry or magnetic_field on a held '
    'face is a validation error. Anchors A. The time-dependent held potential does work: input_energy includes dA_held '
    '. R_held per step, so the bookkeeping closes. Reference point c: on every odd model mirror plane (magnetic '
    'insulation as the mirror of another physics), else on a lone even plane (symmetry), else the lower-left window '
    'corner. Planar, every electrically connected piece of passive metal (superconductors, thin_layer sheets and '
    'impedance_boundary walls included; objects that touch are one piece) has open ends: its net current is held at 0 '
    'whatever c is. A piece that reaches an edge where A0 = 0 (an odd plane) has its return current in the image. '
    'Give a conductor that is part of a closed circuit its current with solid_conductor. Not held, and then a warning '
    'or, for sheets and walls, an error when the piece is off c: pieces that reach another held face, with '
    'displacement_current or beside a bem_exterior, and sheets and walls in the periodic_steady_state study. Mirror '
    'planes keep their own condition and the field must fit each (else validation '
    'error; the build raises naming the plane and component): normal to an even plane (symmetry), along an odd plane, '
    'and two odd planes on one axis with a field along them are refused. With an infinite_elements layer the field is '
    'applied at infinity instead (the total A held only on the insulation faces of the region inside the layer; '
    'natural faces there must be crossed normally; see that feature); so it is with a bem_exterior (no held face, c '
    'the centre of the window or a plane), beside a moving_band too.')
_COIL_DESCRIPTION = (
    'Stranded coil side on the selected domains: J = direction turns I(t) / S over the winding (S its cross-section; '
    'no eddy current there), I(t) the waveform x current (drive current) or set by an external_circuit feature naming '
    "the coil (drive circuit). The return side is a second coil with direction '-z'. Result 'table': [feature, "
    'current, voltage, flux_linkage, resistance] at the latest step (also scalars <feature>_current / _voltage / '
    '_flux_linkage): flux linkage = depth turns / S int A g dA (planar depth the thickness, g = 1; axisymmetric 2 pi, '
    'g = r), voltage = R_dc I + d(flux linkage)/dt (the time scheme\'s difference), R_dc = turns^2 L / (fill_factor S '
    'sigma_dc) with L the thickness (axisymmetric the mean turn length 2 pi <r>; 0 where sigma_dc is unset). A coil '
    'reaching model mirror planes joins its images in series: voltage, flux linkage and resistance x 2 per plane.')
_CONDUCTOR_DESCRIPTION = (
    'Solid conductor on the selected domains (elements without sigma_dc carry no current: a warning, an error when '
    'none has it; not on a coil, another conductor or the moving band): J = sigma_dc (-dA/dt + g v) with its own '
    'drive v uniform over the conductor (planar g = 1, v = V / '
    'thickness; axisymmetric J_phi = sigma_dc (-dA/dt + V / (2 pi r)), v = V / (2 pi), the ring may not touch the '
    'axis). Drive current: v is an unknown (one bordered row) holding the net current int J dA at the waveform '
    '(amplitude 0: an isolated conductor whose eddy currents sum to zero, unlike plain sigma_dc material, whose '
    'conductors are joined at infinity); drive voltage: V(t) given. Result \'table\': [feature, current, voltage, '
    'resistance] at the latest step (also scalars <feature>_current / _voltage); resistance = depth / int sigma_dc g^2 '
    'dA (DC). Reaching even model mirror planes it joins its images in parallel (current x 2 per plane; the drive '
    'current is that of the joined conductor); an odd plane raises. Its ohmic loss is part of q_eddy, eddy_loss and '
    'eddy_energy. Not in an external circuit.')
_PROBE_DESCRIPTION = ('B, H, J_z (element values) or A_z (interpolated) at the point after every step; a '
                      'harmonic_analysis also analyses its series under the feature name.')
_BH_LOOP_DESCRIPTION = (
    "B-H loop of the element at the point (component 'x' or 'y', element means): result 'xy' with x = H [A/m] and "
    'series B [T], one point per step (x not monotonic), the step times and loop_energy_density = sum H dB [J/m^3] '
    'from the demagnetised start (over whole cycles of a closed loop: the hysteresis loss per cycle and volume). '
    'Periodic steady state: the closed loop of one period at its time samples and its area.')
_HARMONIC_DESCRIPTION = (
    'Running Fourier analysis (no selection, one per physics) over windows of n_periods periods tiling time from t = '
    '0: the step-end samples, joined linearly in time, are integrated exactly per window (harmonic_analysis.'
    'RunningHarmonics), giving C_0 (the mean) and C_k (orders 1..n_harmonics of 1 / period) of the element field '
    '`field` and of every series: <coil>_current / _voltage / _flux_linkage, <conductor>_current / _voltage, the band '
    "<band>_torque (linear_moving_band: <band>_force) and each probe (its feature name). Result 'xy' of the last "
    'closed window: x = orders 0..n_harmonics, series <signal>_amplitude (order 0: |mean|) and <signal>_phase '
    '[deg] in the sine convention x(t) = mean + sum A_k '
    'sin(k w t + phase_k), plus frequency [Hz] per order, period, t_start / t_end of the window and the steady-state '
    'report. Fields harmonic_dc (window mean), harmonic_amplitude and harmonic_phase [rad] of the field at '
    'field_order (zeros before the first closed window). Periodic steady state: every signal and the field changed by '
    'at most steady_tolerance (|C_new - C_old| / |C_new| over all orders) between two consecutive windows; scalars '
    '<feature>_steady (1 / 0), <feature>_steady_time [s] (the window end where it held; nan before) and '
    '<feature>_change (the largest last change; nan until two windows closed); stop_at_steady_state then ends the '
    'study. Samples per period: keep 10 steps or more per period of the highest order.')
_SCALARS_HELP = (
    'hysteresis_energy [J]: cumulative int H . dB dV over the hysteretic elements (stored plus dissipated; over closed '
    'cycles the hysteresis loss); eddy_energy [J]: cumulative ohmic loss int int sigma (g v - dA/dt)^2 dV dt of eddy '
    'currents and solid conductors; eddy_loss [W]: at the latest step; per enabled coil <coil>_current, _voltage, '
    '_flux_linkage and per solid_conductor <conductor>_current, _voltage (terminal values of the joined images); with '
    'a bem_exterior magnetic_energy includes the field outside, and planar exterior_current [A] is the net current of '
    'the model with all its images at the latest step, which returns at return_distance (0 beside an insulation '
    'plane); a '
    'moving band\'s <band>_torque [N m] on the rotor about +z, <band>_angle [deg], <band>_speed [rpm], '
    '<band>_mechanical_work [J] (the field work on the rotor, sum E_band(A_n, theta_n) - E_band(A_n, theta_n+1) at '
    'frozen flux), <band>_mechanical_power [W] (torque x speed of the latest step), a dynamic rotor\'s '
    '<band>_kinetic_energy, _friction_energy (b omega^2), _load_energy (T_load omega) [J] (all of the '
    'whole machine: in a sector model every sector\'s); a linear_moving_band\'s <band>_force [N] on the mover along '
    '+direction, <band>_position [m], <band>_speed [m/s] and the same energies and power (force x speed), of the '
    'drawn length x the cells of its periodic condition; ' + TRAVEL_SCALARS_HELP + '; a harmonic_analysis\'s '
    '<feature>_steady (1 / 0), _steady_time [s], _change. Energy bookkeeping (cumulative, '
    'J): input_energy = sum of I dlambda over the coils (their R I^2 excluded), the applied-field work, the work of an '
    'external field\'s held potential and V I dt of the solid conductors; magnetic_energy = stored energy of the '
    'linear and saturating elements (exact int H dB of their curves) and the band; numerical_dissipation = the '
    "algorithmic loss of the time scheme ((1/2) dH . dB dV + (1/2) dA . K_band dA per backward-Euler step, BDF2's "
    'remainder); with displacement_current electric_energy = (1/2) int eps0 eps_dc |dA/dt|^2 dV (stored, at the '
    'latest step; the scheme\'s dissipation of the displacement term is in numerical_dissipation); '
    'energy_balance_error = input_energy - magnetic_energy (- electric_energy) - mechanical_work - hysteresis_energy - '
    'eddy_energy - numerical_dissipation (- mechanical_energy), 0 up to the solve (Newton) residual. With '
    'moving_conductor features: mechanical_power [W] = int v . (J x B) dV over them at the latest step (the field\'s '
    'work rate on them), mechanical_energy [J] its cumulative sum, eddy_energy with their full motional loss, the '
    'streamline work in numerical_dissipation; per feature <feature>_power, _loss [W], _force_x / _force_y / '
    '_torque_z (axisymmetric _force_z), _axis_torque (rotation) and _work [J]. Energies, losses and core-loss totals '
    'count the images of the model mirror planes (x 2 per plane) and the copies of a periodic condition; planar for '
    'the thickness, axisymmetric whole rings; '
    + CORE_LOSS_SCALARS_HELP + ' [W] of its latest closed window. In a periodic_steady_state study: eddy_loss the '
    'period mean [W], eddy_energy and input_energy per period [J] (input_energy includes the power the external '
    'circuit feeds the field through its coils; the circuit\'s result table, beside diodes, switches or transistors, '
    'adds the period means [W] average_power per element row (what it takes from the circuit) and source_power = '
    'resistor_loss + device_loss + field_power + power_balance_error), magnetic_energy the period-mean stored energy '
    '(surface terms and the band included), a thin layer / impedance boundary\'s <feature>_loss its period mean [W] '
    '(exact per harmonic) and surface_loss_energy their loss per period [J], a moving band\'s '
    '<band>_torque the period-mean torque [N m] (the waveform over the period: its xy '
    'result), <band>_mechanical_power = mean torque x omega_m [W] and '
    '<band>_mechanical_work that x period [J], <band>_angle at the shown sample, energy_balance_error = input_energy '
    '- eddy_energy - hysteresis_energy - surface_loss_energy - homogenized_loss_energy - <band>_mechanical_work '
    '(harmonic truncation), magnetic_energy with the laminated cores\' and litz windings\' stored energy (without the '
    'hysteretic elements\'), hysteresis_energy the hysteresis loss per period [J] (the closed loops\' area; field '
    'w_hyst its density), numerical_dissipation 0; coil / conductor values at the shown sample. '
    'winding_loss [W] and winding_energy [J] (with coils): resistive loss of the stranded coils at the latest step and '
    'its time sum (R_dc I^2 with a litz winding\'s skin effect; 0 for windings of sigma_dc 0; in a '
    'periodic_steady_state study the period mean and the loss per period), which magnetic_transient_heat_loss hands to '
    'the heat; not in the energy balance. '
    + SUPERCONDUCTOR_SCALARS_HELP + '; ' + SURFACE_SCALARS_HELP + '; ' + HOMOGENIZATION_SCALARS_HELP + '; '
    + MACHINE_SCALARS_HELP + '.')
_BAND_DESCRIPTION = (
    'Rotating machine air gap (no selection; planar only, never beside a model mirror plane): the window elements '
    'whose centroids lie between inner_radius and outer_radius about the centre form an air annulus (mu_dc 1, no '
    'sigma_dc, no coil, no saturation) that leaves the FEM; the field there solves Laplace exactly in Fourier '
    'harmonics (the macro element: harmonics up to half the nodes of the coarser circle, or the given number) and '
    'joins the rotor (inside, meshed in its own frame, turning at speed from initial_angle) to the stator (outside) at '
    'any angle. Draw two circle objects of exactly these radii about the centre (both circles must be mesh lines) and '
    'keep every other element wholly inside or outside the gap. Torque on the rotor = -dE_band / dtheta (the Maxwell '
    "stress in the gap; Arkkio's band average gives the same value). Result 'xy': x = time, series torque [N m], "
    'angle [deg] and speed [rpm] per step (also scalars <feature>_torque, _angle, _speed, _mechanical_work). Motion '
    "'dynamic': the rotor follows J d omega/dt = T_em - T_load(t, omega, theta) - b omega, d theta/dt = omega from "
    'initial_angle and speed, backward Euler coupled inside each step by a secant iteration on the angle (each iterate '
    'a field solve at that angle, so the accepted field, torque and angle agree to angle_tolerance; stiff electrical '
    'time constants stay implicit). The fixed point alone would need dt < sqrt(J / k) for a magnetic stiffness k; the '
    'secant does not, but resolve the mechanical period anyway (backward Euler damps it and lengthens it by (omega_n '
    'dt)^2 / 3). One moving band per physics: several bands (several rotors) are refused. Rotor-side fields, probes, '
    'B-H loops and coils are in the rotor frame (the displayed rotor does not turn); the band elements show the '
    'analytic field in the stator frame. Eddy currents in the rotor are correct in its own frame (no motional term). '
    'Sector model: beside one rotational periodic_condition (sector angle 2 pi / p_s, p_s = 360 / sector_angle '
    'sectors) the band is that sector of the gap: centre_x / _y on the rotation centre, the annulus cut by the two '
    'periodic faces only (one circle node on each cut, tied by the condition: draw the circles about that centre). '
    'Only the harmonics of the symmetry exist, A(phi + alpha) = s A(phi): periodic n = k p_s (with the mean term), '
    'antiperiodic n alpha = (2k+1) pi, n = (2k+1) p_s / 2 (p_s even, no mean term); harmonics counts these orders per '
    'sector (0: half the arc segments of the coarser circle). The traces integrate over the sector arc (the turned '
    "rotor's trace past the cut is its (anti)periodic image). Torque, mechanical_work and the motion are the whole "
    "machine's (p_s x the drawn sector's torque): inertia, damping and load_torque are those of the whole rotor; "
    'energies count every sector as the other totals. A translation condition beside a band is refused (linear '
    'machines: linear_moving_band). In a '
    'periodic_steady_state study (harmonic balance) the band turns at the prescribed speed (motion dynamic is '
    'refused): its lowest order n_min (1 full turn, p_s periodic, p_s / 2 antiperiodic sector) x the mechanical '
    'frequency must be a whole multiple m of the base frequency f0 (the band adds that tone to the f0 search; a '
    'synchronous machine: the electrical frequency); band order n then shifts the rotor-frame time orders by m n / '
    'n_min (rotor fields stay in the rotor frame: a synchronous rotor field is dc there), an odd shift needs all '
    "orders (harmonics 'auto' / 'all'), and rotor-side orders above highest_order are dropped (raise it to resolve "
    'rotor losses of the slot harmonics). Its xy result holds one period of the torque waveform (ripple); '
    '<feature>_torque is the period mean.')
_LINEAR_BAND_DESCRIPTION = (
    'Straight air gap of a linear motor or other slider (no selection): the strip of gap_height from '
    'coordinate gap_position across the motion, over the whole domain along the direction, is air (mu_dc 1, no '
    'sigma_dc, no coil, no saturation) and leaves the FEM; the field there solves Laplace exactly in Fourier harmonics '
    '(the rotating moving_band unrolled: x = theta L_full / (2 pi)) and joins the mover (mover_side below: at the '
    'lower coordinates, i.e. left of the gap for direction y; meshed in its own frame) to the stator at any '
    'displacement. Needs exactly one periodic_condition, a translation along the direction: the domain length L is one '
    'period of mover AND stator (periodic: orders n of 2 pi / L with the mean term, L_full = L; antiperiodic: L is one '
    'pole pitch, odd orders of pi / L, L_full = 2 L). The mover may slide any distance; what leaves at one side enters '
    'at the other. A short mover (or stator) is drawn with air beside it: its images sit one period away '
    '(antiperiodic: with reversed field), so make L longer than the mover by several gap '
    'heights and pole pitches until the force no longer changes; end effects of a stator of finite length need its '
    'ends drawn within the period too. Draw a rectangle of exactly the strip from one side face to the other, so that '
    'both its lines are mesh lines, and keep '
    'every other part on one side of the gap. Force on the mover along +direction = -dE_gap / dx (the Maxwell stress '
    "in the gap); the normal attraction is not reported (use a force_calculation on the mover). Result 'xy': x = "
    'time, series force [N], position [m] (displacement from the meshed place) and speed [m/s] per step (also scalars '
    "<feature>_force, _position, _speed, _mechanical_work, _mechanical_power). Motion 'dynamic': m dv/dt = F_em - "
    'F_load(t, v, x) - b v, dx/dt = v from initial_position and speed, backward Euler coupled inside each step by a '
    'secant iteration on the position (each iterate a field solve, up to position_tolerance; dynamic scalars '
    '_kinetic_energy, _friction_energy, _load_energy); resolve the period of the magnetic spring (backward Euler damps '
    'it and lengthens it by (omega_n dt)^2 / 3). Whole machine: force, work, mass, damping and load are those of the '
    'drawn length x the cells of the periodic condition (default 1: the drawn length) x the thickness. '
    'Axisymmetric (x = r, y = z): a tubular linear motor, a long plunger or a through-rod: the strip is the '
    'cylindrical gap gap_position < r < gap_position + gap_height about the axis (gap_position > 0), direction y only, '
    'mover_side below = the inner part (a solid rod may fill the axis), above = the outer part; the same orders along '
    'z, across the gap A_phi in modified Bessel functions I1, K1 and the mean term c r + d / r (uniform B_z); force '
    'along z, mass, damping and load are those of whole rings (thickness unused; radial forces cancel). The gap has to '
    'run along the whole period at one radius: a short plunger is drawn with air (or its guide) above and below, long '
    'enough that its images one period away do not act. Mover-side '
    'fields, probes, B-H loops and coils are in the mover frame (the displayed mover does not slide); the strip shows '
    'the analytic field in the stator frame. Eddy currents, magnets and hysteresis of the mover are correct in its own '
    'frame (no motional term); total forces are the same in both frames, moments are given for the displaced mover. '
    'Refused: a second band, mirror planes (a perfect_magnetic_conductor on the outer face gives the same field), '
    'axisymmetric a direction x, displacement_current, the periodic_steady_state study, machine_outputs / '
    'machine_series.')
_PHYSICS_DESCRIPTION = (
    '2D time-domain magnetics by the vector potential: planar A_z (curl(H(B)) + sigma_dc dA_z/dt = J_coil, B = '
    'curl(A_z z), totals for the thickness) or axisymmetric A_phi (setting geometry: ring weights 2 pi r, B = '
    '(-dA/dz, dA/dr + A / r), the axis held at 0, whole-ring totals). H(B) is linear (mu_dc per axis), a saturating '
    'anhysteretic curve (saturation_polarization or bh_curve: isotropic, full 2 x 2 Newton tangent, exact energy) or, '
    'where a material sets ja_ms > 0, the inverse Jiles-Atherton hysteresis model (ja_ms, ja_a, ja_k, ja_c, ja_alpha; '
    'setting hysteresis_model: per component or vector) driven by the element-mean B. Permanent magnets: remanence_x '
    '/ _y, H = (B - B_r) / (mu0 mu_dc) in linear elements, H = H_JA(B - B_r) beside ja_ms (not beside a saturating '
    'curve). P1 Lagrange elements on the window (planar one point per element, axisymmetric a 6-point rule), backward '
    'Euler or BDF2 (setting time_scheme) with time_step, a Newton loop per step with a residual line search on the '
    'nonlinear elements (one symmetric factor per iteration; a linear model factorises once per step length). Eddy '
    'currents J = -sigma_dc dA/dt (conductors joined at infinity: no electric scalar potential, so a conductor carries '
    'a net current; in a planar external_field the passive ones carry none, see there), except in solid_conductor features: J = sigma_dc (-dA/dt + g v) with v per conductor from its '
    'net current (0: isolated) or voltage. Stranded coils with waveforms (sine, step, sum of sines, expression, a DC '
    'offset, a ramped start) or an external circuit (SPICE-like netlist with diodes, switches and transistors, the '
    'same time scheme; steps land on its source corners and switching events, adaptive_time_step sizes them by the '
    'local error of the circuit and coil flux linkages, time_step the largest). Applied fields: tangential H on faces (magnetic_field) or a uniform B0 f(t) held on the window '
    'edge (external_field). Mirror planes: symmetry features (A even), the planes of other physics (their parity), '
    'quarter models included; totals count the images. Rotating machines (planar): one moving band (an analytic '
    'air-gap annulus) turns the rotor at a prescribed speed or by its equation of motion and gives torque, angle and '
    'speed; linear machines: one linear_moving_band (a straight strip over one period, axisymmetric a cylindrical gap '
    'along the axis) slides the mover and gives '
    'force, position and speed. Energy bookkeeping scalars check electrical input = stored + mechanical output + '
    'losses per step. Iron loss: feature core_loss (Steinmetz / iGSE / Bertotti over windows of the element B(t), '
    'field q_core). Periodic '
    'steady state and harmonics: feature harmonic_analysis. Unmeshed thin regions: thin_layer (a conducting / '
    'magnetic sheet, low-order in time), thin_gap and impedance_boundary (a good conductor by its fitted surface '
    'admittance). Homogenized windings and cores in time: laminated_core (sheet eddy currents by exact sheet modes) and '
    "coils with winding 'litz' (proximity and skin effect by auxiliary states). Setting displacement_current: eps0 "
    'eps_dc d2A/dt2 joins the eddy term (lossy dielectrics; the rate dA/dt a state of the scheme). Outer faces default '
    'to magnetic insulation; open space beyond them: bem_exterior (no air mesh) or infinite_elements.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 2D, flat or around an axis, with eddy currents, saturation, '
                    'magnetic hysteresis, permanent magnets, rotating and linear machines: B-H loops, losses, '
                    'torque, force, coils driven by waveforms or circuits, harmonics and the periodic steady state.')


# ---- type ----
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected domain faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_apply_natural, grids=_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain faces, '
                        'where the magnetic field crosses at right angles, as on the midplane of two equal currents. '
                        'Only the part on one side needs to be drawn; totals count both sides.',
                description=_SYMMETRY_DESCRIPTION, apply=_apply_symmetry, validate=_validate_symmetry, grids=_GRIDS),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=(Param('H_x', 'float', 0.0, label='Applied magnetic field x', unit='A/m',
                              help='Amplitude times the waveform (tangential part used; axisymmetric: H_r).',
                              tip='Applied field along x.'),
                        Param('H_y', 'float', 0.0, label='Applied magnetic field y', unit='A/m',
                              help='Amplitude times the waveform (tangential part used; axisymmetric: H_z).',
                              tip='Applied field along y (along the axis in axisymmetric models).'),
                        *waveform_params()),
                summary='Applies a time-varying magnetic field along the selected outer faces.',
                description=_FIELD_DESCRIPTION, apply=_apply_field, validate=_validate_waveform, grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T',
                              help='Amplitude times the waveform; axisymmetric: must be 0 (B_r).',
                              tip='Strength of the applied field along x.\n\nMust be 0 in axisymmetric models.'),
                        Param('B_y', 'float', 1e-3, label='Applied flux density y', unit='T',
                              help='Amplitude times the waveform; axisymmetric: the axial B_z.',
                              tip='Strength of the applied field along y (along the axis in axisymmetric models).'),
                        *waveform_params()),
                summary='Applies a uniform magnetic field that changes in time, held at the domain edges, around the '
                        'objects inside.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
                              choice_labels=(('current', 'Current waveform'), ('circuit', 'External circuit')),
                              help="'current': the waveform below; 'circuit': an external_circuit feature naming this "
                                   'coil sets the current.',
                              tip='Whether the current is given or set by an external circuit.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),), help='Per turn, times the waveform.',
                              tip='Amplitude of the current in each turn.'),
                        *waveform_params((('drive', ('current',)),)),
                        Param('direction', 'choice', '+z', label='Direction', choices=('+z', '-z'),
                              help='Sense of positive current (out of the plane: +z; axisymmetric +phi).',
                              tip='Whether positive current flows out of or into the plane (around the axis in '
                                  'axisymmetric models).'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1, help='Spread over the winding.',
                              tip='Number of wire turns in the winding.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0, max=1.0,
                              min_exclusive=True, help='Conducting share of the winding (R_dc).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.'),
                        *LITZ_COIL_PARAMS),
                summary='A winding of many thin turns; reports its current, voltage and flux linkage at every step.',
                description=_COIL_DESCRIPTION + LITZ_COIL_DESCRIPTION, apply=_apply_coil, result=_coil_result, validate=_validate_coil,
                grids=_GRIDS),
    FeatureType('solid_conductor', 'Solid conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('drive', 'choice', 'current', label='Drive', choices=('current', 'voltage'),
                              choice_labels=(('current', 'Net current'), ('voltage', 'Voltage')),
                              help="'current': the net current through the conductor follows the waveform (amplitude "
                                   "0: an isolated conductor, eddy currents only); 'voltage': the waveform along the "
                                   'conductor (planar across the thickness, axisymmetric around the ring).',
                              tip='Whether the net current or the voltage of the conductor is given.'),
                        Param('current', 'float', 0.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Net current along +z (axisymmetric +phi), times the waveform.',
                              tip='Net current through the conductor; 0 for an isolated piece of metal.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V',
                              visible_if=(('drive', ('voltage',)),),
                              help='Along the thickness (axisymmetric once around the ring), + drives current along '
                                   '+z (+phi), times the waveform.',
                              tip='Voltage applied along the conductor (out of the plane, or around the axis).'),
                        *waveform_params()),
                summary='A massive conductor with eddy currents and a net current or voltage of its own; reports '
                        'its current, voltage and resistance at every step.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_solid_conductor, result=_conductor_result,
                validate=_validate_waveform, grids=_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity',
                              choices=('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z'),
                              choice_labels=tuple((name, MAGNETIC_TRANSIENT_FIELD_INFOS[name].label)
                                                  for name in ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'A_z')),
                              help='Sampled after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    FeatureType('bh_loop', 'B-H loop', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('axis', 'choice', 'x', label='Component', choices=('x', 'y'),
                              help='Component of B and H recorded (axisymmetric: r / z).',
                              tip='Which component of B and H to record.'),),
                result_kind='xy',
                summary='Records the B-H loop at a point and the energy it encloses.',
                description=_BH_LOOP_DESCRIPTION, apply=_apply_bh_loop, result=_bh_loop_result,
                validate=validate_points_inside, grids=_GRIDS),
    FeatureType('harmonic_analysis', 'Harmonic analysis', 'monitor', None, result_kind='xy',
                params=(Param('period', 'float', 0.0, label='Period', unit='s', min=0.0,
                              help='Period T of the analysis; 0 = the common period of every drive waveform (coils '
                                   'with drive current, solid conductors, magnetic_field faces, the external field: '
                                   'waveforms.common_period, the longest period when every other is a whole fraction '
                                   'of it; constant drives ignored, an expression has none). No common period: '
                                   'validation error for literal values, else the build raises. External-circuit '
                                   'sources are not read: set the period.',
                              tip='Duration of one cycle of the excitation; 0 finds it from the excitations.'),
                        Param('n_harmonics', 'int', 5, label='Number of harmonics', unit='1', min=1,
                              help='Orders 1..n_harmonics of 1 / period (plus the mean) in the results.',
                              tip='How many multiples of the base frequency to report.'),
                        Param('n_periods', 'int', 1, label='Periods per window', unit='1', min=1,
                              help='Periods per analysis window; the windows tile time from t = 0.',
                              tip='How many cycles each analysis covers.'),
                        Param('field', 'choice', 'B_x', label='Field', choices=_HARMONIC_FIELD_CHOICES,
                              choice_labels=tuple((name, MAGNETIC_TRANSIENT_FIELD_INFOS[name].label)
                                                  for name in _HARMONIC_FIELD_CHOICES),
                              help='Element field analysed into the fields harmonic_dc, harmonic_amplitude and '
                                   'harmonic_phase [rad] (A_z: the element mean of its nodes); signed fields only '
                                   '(the size of B has no phase).',
                              tip='Quantity whose mean, amplitude and phase are shown over the whole domain.'),
                        Param('field_order', 'int', 1, label='Harmonic shown', unit='1', min=1,
                              help='Order of the harmonic_amplitude / harmonic_phase fields, 1..n_harmonics.',
                              tip='Which multiple of the base frequency the amplitude and phase plots show; 1 is '
                                  'the fundamental.'),
                        Param('steady_tolerance', 'float', 1e-3, label='Steady-state tolerance', unit='1', min=0.0,
                              min_exclusive=True,
                              help='Relative change of the window coefficients (field and every series) between two '
                                   'consecutive windows at which the periodic steady state is reached.',
                              tip='How little the result may change from one cycle to the next to count as '
                                  'settled.'),
                        Param('stop_at_steady_state', 'bool', False, label='Stop at steady state',
                              help='End the time-dependent study at the first window end where the periodic steady '
                                   'state is reached (model.solver_hooks.SteadyStateStopSolver).',
                              tip='Stop the simulation as soon as the results repeat from cycle to cycle.')),
                summary='Reports the mean, amplitude and phase of each harmonic of the fields, coil and conductor '
                        'values over each cycle, and when the results have settled into a repeating pattern.',
                description=_HARMONIC_DESCRIPTION, apply=_apply_harmonic_analysis, result=_harmonic_result,
                validate=_validate_harmonic_analysis, grids=_GRIDS),
    FeatureType('moving_band', 'Moving band (rotating machine)', 'domain_condition', None, result_kind='xy',
                params=(Param('centre_x', 'float', 0.0, label='Centre x', unit='m', help='Rotation axis x.',
                              tip='x of the rotation axis.'),
                        Param('centre_y', 'float', 0.0, label='Centre y', unit='m', help='Rotation axis y.',
                              tip='y of the rotation axis.'),
                        Param('inner_radius', 'float', 1e-2, label='Rotor radius', unit='m', min=0.0,
                              min_exclusive=True, help='Inner circle of the air-gap band (the rotor outline).',
                              tip='Radius of the rotor surface; a circle object of this radius must exist.'),
                        Param('outer_radius', 'float', 1.1e-2, label='Stator bore radius', unit='m', min=0.0,
                              min_exclusive=True, help='Outer circle of the air-gap band (the stator bore).',
                              tip='Radius of the stator bore; a circle object of this radius must exist.'),
                        Param('motion', 'choice', 'prescribed', label='Motion', choices=('prescribed', 'dynamic'),
                              choice_labels=(('prescribed', 'Prescribed speed'),
                                             ('dynamic', 'Equation of motion (inertia, load)')),
                              help="'prescribed': theta = initial_angle + speed t; 'dynamic': J d omega/dt = T_em - "
                                   'T_load - b omega from initial_angle and speed, solved with the field each step.',
                              tip='Whether the rotor turns at a set speed or is driven by the magnetic torque '
                                  'against its inertia and load.'),
                        Param('speed', 'float', 0.0, label='Speed', unit='rpm',
                              help='Prescribed rotor speed (dynamic: the initial speed), counter-clockwise > 0.',
                              tip='Rotation speed of the rotor in revolutions per minute (its starting speed when '
                                  'it moves by its equation of motion).'),
                        Param('inertia', 'float', 1e-4, label='Rotor inertia', unit='kg m^2', min=0.0,
                              min_exclusive=True, visible_if=_DYNAMIC,
                              help='Moment of inertia J of the rotor and load about the axis, for the model '
                                   'thickness (a solid cylinder: m R^2 / 2); a sector model: the whole rotor.',
                              tip='Moment of inertia of everything that turns with the rotor.'),
                        Param('damping', 'float', 0.0, label='Viscous damping', unit='N m s', min=0.0,
                              visible_if=_DYNAMIC, help='b of the friction torque b omega (per radian per second).',
                              tip='Friction torque per unit speed; 0 for none.'),
                        Param('load_torque', 'str', '0', parameter_text='expression', label='Load torque', unit='N m',
                              visible_if=_DYNAMIC,
                              help='Expression of the parameters, t [s], omega [rad/s] and theta [rad]; > 0 opposes '
                                   'counter-clockwise rotation (a brake or driven load), e.g. 0.5 + 1e-3 * omega '
                                   '(fan: c * omega * abs(omega)); for the model thickness, the whole machine in a '
                                   'sector model.',
                              tip='Torque the load takes from the shaft; may depend on time t and speed omega.'),
                        Param('angle_tolerance', 'float', 1e-10, label='Angle tolerance', unit='rad', min=0.0,
                              min_exclusive=True, visible_if=_DYNAMIC,
                              help='Angle residual ending the per-step angle loop (each iteration one field solve).',
                              tip='Accuracy of the rotor angle in each step; keep the default.'),
                        Param('motion_max_iterations', 'int', 20, label='Angle iteration limit', unit='1', min=1,
                              visible_if=_DYNAMIC,
                              help='A step whose angle loop has not converged by then stops the run (error).',
                              tip='Most field solves per step for the rotor angle before the run stops.'),
                        *travel_params(False),
                        Param('initial_angle', 'float', 0.0, label='Initial angle', unit='deg',
                              help='Rotor angle at t = 0 relative to the meshed position.',
                              tip='Starting angle of the rotor.'),
                        Param('harmonics', 'int', 0, label='Harmonics', unit='1', min=0,
                              help='Fourier harmonics of the gap field; 0 = half the nodes of the coarser circle '
                                   '(the most the P1 traces resolve; more run with a warning: extra work, no '
                                   'accuracy). A sector model: the number of orders the '
                                   'symmetry allows (k p_s periodic, (2k+1) p_s / 2 antiperiodic) kept per sector, '
                                   '0 = half the arc segments of the coarser circle.',
                              tip='Number of air-gap harmonics; 0 picks the most the mesh resolves.')),
                summary='Turns a rotor inside an air gap at a set speed, or lets the magnetic torque drive it '
                        'against its inertia and load, and reports torque, angle and speed.',
                description=_BAND_DESCRIPTION + TRAVEL_DESCRIPTION, apply=_apply_moving_band, result=_band_result,
                validate=_validate_band, grids=_GRIDS),
    FeatureType('linear_moving_band', 'Moving band (linear motor)', 'domain_condition', None, result_kind='xy',
                params=(Param('direction', 'choice', 'x', label='Direction of motion', choices=('x', 'y'),
                              choice_labels=(('x', 'Along x'), ('y', 'Along y')),
                              help="'x': a horizontal gap, periodic x_lo / x_hi; 'y': a vertical gap, periodic y_lo / "
                                   'y_hi (axisymmetric: the only one, along the axis). Force, position and speed are '
                                   '> 0 along +direction.',
                              tip='Axis along which the mover slides.\n\nAxisymmetric models: always y, along the '
                                  'axis.'),
                        Param('gap_position', 'float', 1e-2, label='Lower edge of the gap', unit='m',
                              help='Lower coordinate of the air strip across the motion (direction x: its y; '
                                   'direction y: its x; axisymmetric: the inner radius of the gap, > 0).',
                              tip='Lower y (x for motion along y) of the air strip between mover and stator.\n\n'
                                  'Axisymmetric models: the inner radius of the ring-shaped gap.'),
                        Param('gap_height', 'float', 1e-3, label='Gap height', unit='m', min=0.0, min_exclusive=True,
                              help='Height of the air strip across the motion; its other line lies at gap_position + '
                                   'gap_height.',
                              tip='Thickness of the air strip; draw a rectangle of exactly this strip across the '
                                  'whole domain.'),
                        Param('mover_side', 'choice', 'below', label='Moving side', choices=('below', 'above'),
                              choice_labels=(('below', 'Below the gap (left for motion along y)'),
                                             ('above', 'Above the gap (right for motion along y)')),
                              help="The part that moves: 'below' at the lower, 'above' at the higher coordinates "
                                   "across the gap (axisymmetric: 'below' inside, 'above' outside); the other side "
                                   'is the stator at rest.',
                              tip='Which side of the air strip slides.\n\nAxisymmetric models: below is the inner '
                                  'part (a rod or plunger), above the outer part.'),
                        Param('motion', 'choice', 'prescribed', label='Motion', choices=('prescribed', 'dynamic'),
                              choice_labels=(('prescribed', 'Prescribed speed'),
                                             ('dynamic', 'Equation of motion (mass, load)')),
                              help="'prescribed': x = initial_position + speed t; 'dynamic': m dv/dt = F_em - F_load - "
                                   'b v from initial_position and speed, solved with the field each step.',
                              tip='Whether the mover slides at a set speed or is driven by the magnetic force '
                                  'against its mass and load.'),
                        Param('speed', 'float', 0.0, label='Speed', unit='m/s',
                              help='Prescribed mover speed (dynamic: the initial speed), along +direction > 0.',
                              tip='Speed of the mover (its starting speed when it moves by its equation of motion).'),
                        Param('initial_position', 'float', 0.0, label='Initial position', unit='m',
                              help='Displacement of the mover at t = 0 from its meshed place along +direction.',
                              tip='Starting shift of the mover from where it is drawn.'),
                        Param('mass', 'float', 1.0, label='Mover mass', unit='kg', min=0.0, min_exclusive=True,
                              visible_if=_DYNAMIC,
                              help='Mass m of the mover and what moves with it, for the drawn length x the cells of '
                                   'the periodic condition and the model thickness (axisymmetric: whole rings).',
                              tip='Mass of everything that slides with the mover.'),
                        Param('damping', 'float', 0.0, label='Viscous damping', unit='N s/m', min=0.0,
                              visible_if=_DYNAMIC, help='b of the friction force b v.',
                              tip='Friction force per unit speed; 0 for none.'),
                        Param('load_force', 'str', '0', parameter_text='expression', label='Load force', unit='N',
                              visible_if=_DYNAMIC,
                              help='Expression of the parameters, t [s], v [m/s] and x [m] (the displacement); > 0 '
                                   'opposes motion along +direction, e.g. 5 + 2 * v or a spring 1e3 * x; for the '
                                   'same length and thickness as the mass.',
                              tip='Force the load takes from the mover; may depend on time t, speed v and position '
                                  'x.'),
                        Param('position_tolerance', 'float', 1e-12, label='Position tolerance', unit='m', min=0.0,
                              min_exclusive=True, visible_if=_DYNAMIC,
                              help='Position residual ending the per-step position loop (each iteration one field '
                                   'solve).',
                              tip='Accuracy of the mover position in each step; keep the default.'),
                        Param('motion_max_iterations', 'int', 20, label='Position iteration limit', unit='1', min=1,
                              visible_if=_DYNAMIC,
                              help='A step whose position loop has not converged by then stops the run (error).',
                              tip='Most field solves per step for the mover position before the run stops.'),
                        *travel_params(True),
                        Param('harmonics', 'int', 0, label='Harmonics', unit='1', min=0,
                              help='Fourier harmonics of the gap field that the symmetry allows (periodic n = 1, 2, '
                                   '.. of the period; antiperiodic n = 1, 3, .. of two pole pitches); 0 = half the '
                                   'segments of the coarser line (more run with a warning: extra work, no accuracy).',
                              tip='Number of air-gap harmonics; 0 picks the most the mesh resolves.')),
                summary='Slides the moving part of a linear motor, flat or tubular, along a straight air gap at a set '
                        'speed, or lets the magnetic force drive it against its mass and load, and reports force, '
                        'position and speed.',
                description=_LINEAR_BAND_DESCRIPTION + TRAVEL_DESCRIPTION + LINEAR_TRAVEL_LIMITS,
                apply=_apply_linear_moving_band, result=_band_result,
                validate=_validate_linear_band, grids=_GRIDS),
    moving_conductor_feature_2d(True),
    external_circuit_feature(('coil',), _GRIDS, analyses=('transient',)),
    circuit_probe_feature(_GRIDS),
    core_loss_feature(_GRIDS, True, 'W', 'mean over the latest closed window of each region, in W for the model '
                                         'thickness (axisymmetric the whole ring), with the mirror images'),
    superconductor_feature(_GRIDS),
    transient_laminated_core_feature(_GRIDS),
    periodic_feature_type(three_d=False),
    magnetic_force_feature(2, _GRIDS, transient=True),   # force_calculation per step (body_force)
    INFINITE_ELEMENTS_TRANSIENT_2D,
    BEM_EXTERIOR_TRANSIENT_2D,
    machine_feature(_GRIDS, 'moving_band', True),
    machine_series_feature(_GRIDS, True),
    *TRANSIENT_SURFACE_FEATURES,
)

_FIELD_INFOS = tuple(MAGNETIC_TRANSIENT_FIELD_INFOS.values())

MAGNETIC_FIELDS_TRANSIENT = PhysicsType(
    name=MAGNETIC_TRANSIENT_TYPE_NAME,
    label='Magnetic Fields, Transient',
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
    material_properties=MAGNETIC_TRANSIENT_MATERIAL_PROPERTIES,
    unset_values=TRANSIENT_UNSET_VALUES,
    material_schema=dict(MAGNETIC_TRANSIENT_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MAGNETIC_TRANSIENT_SCHEMA),
    # A_z (nodal) and the harmonic maps (window results, recomputed by fem_field) are output fields only
    state_fields=tuple(info for info in _FIELD_INFOS if info.name != 'A_z' and info.name not in HARMONIC_FIELDS),
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY, PERIODIC_STEADY_STATE_STUDY),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 0.04}},
    uses_dispersion=False,
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_transient,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=with_force_scalars(_scalar_outputs, 2),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(2, ' At the latest step (instantaneous).'),
    solver_roles={'linear': MAGNETIC_TRANSIENT_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_transient SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_transient import TRANSIENT_SELFTEST_CASES
    from .selftests_body_force import BODY_FORCE_TRANSIENT_SELFTEST_CASES
    from .selftests_magnet_materials import TRANSIENT_MAGNET_CASES
    from .selftests_transient_motion import TRANSIENT_MOTION_SELFTEST_CASES
    from .selftests_periodic import PERIODIC_SELFTEST_CASES
    from .selftests_thin_layers import THIN_LAYER_TRANSIENT_CASES
    from .selftests_transient_homogenization import TRANSIENT_HOMOGENIZATION_CASES
    from .selftests_infinite import INFINITE_TRANSIENT_CASES
    from .selftests_transient_displacement import TRANSIENT_DISPLACEMENT_CASES
    from .selftests_motion2d import MOTION2D_SELFTEST_CASES
    return (TRANSIENT_SELFTEST_CASES + TRANSIENT_MOTION_SELFTEST_CASES + PERIODIC_SELFTEST_CASES
            + TRANSIENT_MAGNET_CASES + THIN_LAYER_TRANSIENT_CASES + TRANSIENT_HOMOGENIZATION_CASES
            + INFINITE_TRANSIENT_CASES + TRANSIENT_DISPLACEMENT_CASES + MOTION2D_SELFTEST_CASES
            + BODY_FORCE_TRANSIENT_SELFTEST_CASES)


def register(registry):
    """The magnetic_fields_transient type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_TRANSIENT)
    registry.register_selftests(_selftest_cases)
