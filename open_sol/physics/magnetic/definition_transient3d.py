"""Model-layer definition of the 'magnetic_fields_transient_3d' physics type (3D time-domain magnetics with eddy
currents by the vector potential on Nedelec edge elements, tetrahedra only: settings, faces with waveforms, stranded
coils driven by a current / voltage waveform or an external circuit, solid conductors with terminals, external
uniform fields, saturating curves, Jiles-Atherton hysteresis (component-wise or vector), permanent magnets, B-H loops,
the harmonic analysis, core loss (the shared core_loss feature on the 3D element-mean B), thin layers and impedance
boundaries (the AC 3D feature types with the time-domain model of
magnetic_fields_transient: definition_transient_surfaces' fit params, table result, scalars and warnings), material
vocabulary, validation, estimates, scalars) and its selftest loader; registered
through
definition.py. The create builds MagneticTransientFEMPhysics3D (solver_transient_fem3d.py). Imports no cupy at module
level."""
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.circuit import response_cache_bytes
from ...core.body_totals import FORCE_SUFFIXES
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES,
                                     INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...core.solve_method import MethodStep, SolveMethod
from ...fem.diffusion import painted_fraction
from ...model.definition_force import _boxes, force_scalars_help, force_time_items, with_force_scalars
from ...model.definition_helpers import (DISCRETIZATION_PARAM, MAGNETIC_AC_DIRECT_BACK_ENDS, conducts, count_value,
                                         element_order, enabled_feature_entities, evaluates_to, face_conflicts,
                                         linear_host_direct_at,
                                         linear_solver_cudss, numpy_calls, plain_number, possible_material_names,
                                         reports_model_checks, selected_material_data, static_permittivity_param,
                                         superlu_sized, validate_points_inside)
from ...model.definition_periodic import closed_axes
from ...model.schema import (PERIODIC_STEADY_STATE_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path, resolve_values)
from ...model.expressions import ExpressionError
from ...model.varied_values import SIGMA_DC_ENTRIES, stays_idle
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, SPLU_VECTOR_3D_WARN_UNKNOWNS, mesh_factor_entries
from ...solvers.host_direct import host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import (ADAPTIVE_TIME_STEP_SETTING, EXTERNAL_CIRCUIT_FEATURE, TIME_TOLERANCE_SETTING,
                               circuit_port_count, circuit_probe_feature, circuit_step_params, circuit_substep_item,
                               external_circuit_feature, validate_circuit_drive)
from ..harmonic_direct import cudss_ldlt_items, host_ldlt_factor_items
from .coils_general3d import coil_path, coil_path_params
from .core_loss import CORE_LOSS_CLOSE_CALLS, CORE_LOSS_STEP_CALLS, window_bytes, window_operations
from .definition_core_loss import (CORE_LOSS_FEATURE, CORE_LOSS_SCALARS_HELP, core_loss_feature,
                                   core_loss_scalar_names)
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES
from .definition_ac3d import (MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES, MAGNETIC_AC_3D_FEATURES, NEDELEC_FACE_FEATURES,
                              SHEET_TRACE_DOFS, TIE_INDEX_ARRAYS, apply_thin_layer_3d, bordered_conductor_rows,
                              coil_memory_3d, conductor_memory_3d, conductor_potential_step, free_unknowns,
                              has_interior_sheets, mirror_feature_types, nedelec_build_time,
                              nedelec_coil_terminal_issues, nedelec_mirror_issues, outer_mesh_faces,
                              periodic_litz_issues, sheet_copy_dofs, sheet_faces_guess, thin_gap_feature_3d,
                              validate_external_field_3d, validate_solid_conductor, validate_thin_layer_3d)
from .definition_ac import EPS_DC_TIP
from .definition_transient import (LOAD_FORCE_NAMES, TRANSIENT_DISPLACEMENT_PARAM, TRANSIENT_EPS_DC_VALUES,
                                   ja_sub_increments, jiles_atherton_ops, load_torque_issues, sets_ja,
                                   transient_displacement_issues, vector_jiles_atherton_ops)
from .definition_transient_homogenization import (LITZ_COIL_DESCRIPTION_3D,
                                                  LITZ_COIL_PARAMS, feature_painted_elements, homogenization_issues,
                                                  homogenization_memory_items, homogenization_scalar_names,
                                                  homogenization_time_items, transient_laminated_core_feature)
from .definition_transient_surfaces import (IMPEDANCE_FEATURE, IMPEDANCE_FIT_PARAMS, SURFACE_LOSS_FEATURES,
                                            THIN_LAYER_FEATURE, finite_feature_number, surface_layer_result,
                                            surface_scalar_names, surface_warnings)
from .surface_impedance_fit import DEFAULT_POLES
from .definition_unset import TRANSIENT_UNSET_VALUES
from .definition_waveforms import feature_harmonics, waveform_from_values, waveform_issues, waveform_params
from .definition_windings import winding_loss_scalar_names
from .fields import TRANSIENT_3D_FIELD_NAMES, TRANSIENT_3D_PROBE_COMPONENTS
from .hysteresis import JA_PARAMETERS
from .infinite_elements import INFINITE_ELEMENTS_TRANSIENT_3D, has_infinite_elements
from .bem_exterior import BEM_EXTERIOR_TRANSIENT_3D, exterior_solve_text, exterior_trace_dofs
from .body_force import magnetic_force_feature
from .circuit import kept_factor_krylov_item, kept_factor_newton_work, newton_reuse_tolerance
from .definition_machine import (MACHINE_SCALARS_HELP, machine_feature, machine_scalar_names, machine_series_feature,
                                 machine_time_items)
from .definition_linear_sliding3d import LINEAR_SLIDING_FEATURE_TYPE
from .definition_sliding3d import (MOTION_ITERATIONS_GUESS, ROTOR_ENERGY_SUFFIXES, SLIDING_FEATURE,
                                  SLIDING_FEATURE_TYPE, SLIDING_FEATURES, mover_motion_params, mover_motion_values,
                                  rotor_motion_params, rotor_motion_values, sliding_positions, sliding_scalar_suffixes,
                                  whole_circuit_steps)
from .definition_curie import CURIE_PARAMS, curie_issues
from .definition_motion3d import (INVARIANCE_PARAM_3D, MOTION_DESCRIPTION_3D, apply_motion_3d, motion_issues_3d,
                                  motion_params_3d)
from .definition_magnets import (JA_INITIAL_3D_PARAMS, MAGNET_PARAMS, ja_initial_issues, library_curve_note,
                                 magnet_material_issues)
from .definition_periodic import add_exterior_cudss_items, is_periodic_study
from .definition_periodic3d import (PeriodicLawCounts, PeriodicOpenCounts, core_loss_steps, kept_order_count,
                                    periodic_circuit_counts, periodic_issues_3d, periodic_memory_items_3d,
                                    periodic_method_3d, periodic_time_estimate_3d)
from .periodic import (PERIODIC_FEATURE, apply_periodic_conditions, cut_contact, domain_objects, periodic_feature_type,
                       periodic_mesh_axes, spec_window, validation_conditions)
from .displacement import DISPLACEMENT_SETTING
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_TRANSIENT_3D_SCHEMA, OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA,
                        PERMITTIVITY_3D_ARRAYS, REMANENCE_3D_ARRAYS, SATURATION_ARRAY, USE_LIBRARY_CURVE_PROPERTY)
from .renderer import MAGNETIC_TRANSIENT_3D_FIELD_INFOS
from .waveforms import common_period

MAGNETIC_TRANSIENT_3D_TYPE_NAME = 'magnetic_fields_transient_3d'   # = selftests_transient3d.TRANSIENT_3D_TYPE_NAME
_GRIDS = (TETRAHEDRON_MESH,)
_FACE_FEATURES = NEDELEC_FACE_FEATURES   # with the symmetry / antisymmetry mirror features
_DEVICE_FEATURES = ('coil', 'solid_conductor')
# The 'linear' job: one real symmetric factor per operator (circuit.RecycledFactor(real=True): LDL^T; a linear model
# factorises once per c0 / dt, a saturating one per Newton iteration); Automatic on the gpu backend with nvmath-python
# a double cuDSS factor, else host SuperLU.
MAGNETIC_TRANSIENT_3D_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                               setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                               auto_back_ends={TETRAHEDRON_MESH: 'cudss'})
NEWTON_ITERATIONS_GUESS = 4   # Newton iterations per step of a saturating model (uncalibrated)
MIN_STEPS_PER_PERIOD = 20     # a periodic drive with fewer steps per period of its highest order: warning
HYSTERESIS_MODELS = ('component', 'vector')   # = hysteresis3d.HYSTERESIS_MODELS (that module imports cupy)
# = solver_transient_fem3d.HARMONIC_FIELDS: the element fields the harmonic analysis can follow
HARMONIC_FIELDS = ('B_x', 'B_y', 'B_z', 'H_x', 'H_y', 'H_z', 'J_x', 'J_y', 'J_z')
_DRIVE_FEATURES = ('coil', 'solid_conductor', 'magnetic_field', 'external_field')   # features with a waveform
# Stored entries per row of the Nedelec curl-curl + mass operator (as magnetic_fields_ac_3d; uncalibrated)
_ROW_ENTRIES = {1: 16.0, 2: 45.0}
_LOCAL_DOFS = {1: 6, 2: 20}
_REGION_POINTS = {1: 1, 2: 4}   # rule points per laminated-core / litz element (the solver's _region_degree)


# ---- settings ----
_SETTINGS = (
    Param('time_step', 'float', 1e-4, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Step of the time scheme (dt_limit; with an external_circuit the largest sub-step: steps land on its '
               'breakpoints and switching events). Keep it well below the waveform period (20 steps per period or '
               'more) and the eddy-current time mu sigma L^2 of interest.',
          tip='Length of one time step. Use at least 20 steps per period of the excitation.'),
    Param('time_scheme', 'choice', 'bdf2', label='Time scheme', choices=('bdf2', 'backward_euler'),
          choice_labels=(('bdf2', 'BDF2 (second order)'), ('backward_euler', 'Backward Euler (first order)')),
          help="'bdf2': variable-step second-order backward differences (backward Euler on the first step); "
               "'backward_euler': first order, strongly damped. An external_circuit steps with the same scheme, both "
               'restarting by backward Euler after each circuit breakpoint and switching event.',
          tip='Order of the time stepping; BDF2 is more accurate for the same step.'),
    *circuit_step_params(),   # adaptive_time_step (without an external_circuit: fixed steps, warning), time_tolerance
    DISCRETIZATION_PARAM,
    Param('gauge_regularization', 'float', 1e-6, label='Gauge regularisation', unit='1', min=0.0,
          min_exclusive=True, max=1e-2,
          help='A in non-conducting regions is fixed only up to a gradient: the operator adds alpha int A . W dV, '
               'alpha = this x nu0 / (mu_r L^2) per element (mu_r its initial relative permeability, L the window '
               'diagonal), a relative change of the curl part of order this value. Every load is orthogonal to '
               'gradients, so A is the discretely divergence-free one. Too small a value leaves the step operator '
               'a condition of ~mu_r,max (order L / h_min)^2 / this: near 1 / eps (2e-16) each solve keeps no digits '
               'in the gradient part of A and a saturating or hysteretic Newton loop stalls above a tight '
               'nonlinear_tolerance (a finalize warning names the value to use; Jiles-Atherton mu_r is ~1e3).',
          tip='Small number that makes the vector potential unique in insulators. Keep the default.'),
    Param('nonlinear_tolerance', 'float', 1e-8, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Relative residual and relative change of B (largest |B| change / largest |B| on the saturating '
               'elements) that end a step (saturating models only; a linear model solves each step once). A itself '
               'is not measured: its gradient part moves with the gauge, not with the field.',
          tip='Accuracy of each nonlinear step; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 30, label='Newton iteration limit', unit='1', min=1,
          help='A step that has not converged by then stops the run (error): use a smaller time_step.',
          tip='Most Newton iterations per step before the run stops with an error.'),
    Param('hysteresis_model', 'choice', 'component', label='Hysteresis model', choices=HYSTERESIS_MODELS,
          choice_labels=(('component', 'Per component (x, y, z)'), ('vector', 'Vector (rotating fields)')),
          help="Jiles-Atherton materials only. 'component': the scalar inverse model along x, y and z independently "
               "(exact for fields along one axis; a diagonal Newton tangent); 'vector': the vector inverse model "
               '(Leite et al. 2004: anhysteretic and irreversible magnetisation as vectors, a full symmetric 3 x 3 '
               'tangent from 5 path integrations, about 3 times the work per point and path, so ~15 times on a '
               'Newton pass): the rotational hysteresis loss of rotating fields. Both '
               "agree for fields along one axis. The periodic_steady_state study needs 'component'.",
          tip='How the hysteresis model treats fields that change direction; vector for rotating fields.'),
    TRANSIENT_DISPLACEMENT_PARAM,   # (definition_transient: its help states both types' rules)
)


# ---- material vocabulary (the magnetostatics_3d mu_dc, J_s and bh_curve Params, the AC 3D sigma_dc Params, the
# Jiles-Atherton set) ----
def _named(params, name):
    return next(param for param in params if param.name == name)


def _ja_param(name, label, unit, maximum, help_text, tip):
    return Param(name, 'float', None, label=label, unit=unit, min=0.0, max=maximum, help=_JA_HELP + help_text, tip=tip,
                 optional=True, expands_to=(name,))


_JA_HELP = ('Inverse Jiles-Atherton model (setting hysteresis_model: component-wise along x, y and z, exact for fields '
            'along one axis, or the vector model for rotating fields); an element is hysteretic where ja_ms > 0 and '
            'then ignores mu_dc (not beside saturation_polarization, a bh_curve or a remanence). State per element '
            '(linear elements) or per quadrature point (quadratic). ')
_JA_PROPERTIES = (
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
)
assert tuple(param.name for param in _JA_PROPERTIES) == JA_PARAMETERS
_REMANENCE_HELP = (
    'Remanent flux density B_r along the axis in its name, of a linear permanent magnet: H = (B - B_r) / (mu0 mu_dc), '
    'the load int nu B_r . curl W (energy density w = nu |B|^2 / 2 - nu B_r . B, 0 at rest; the magnet is there from '
    't = 0, so the first step magnetises the model: ramp the drives or expect a start-up transient with eddy '
    'currents). Not beside saturation_polarization, a bh_curve or ja_ms in one material, not in a moving_conductor. '
    'Typical: NdFeB 1.2 - 1.4 T with mu_dc 1.05, SmCo 1.0 T, ferrite 0.4 T with mu_dc 1.1. Unset = 0.')
_REMANENCE_PROPERTIES = tuple(replace(_named(MAGNETOSTATICS_3D_MATERIAL_PROPERTIES, name), help=_REMANENCE_HELP)
                              for name in REMANENCE_3D_ARRAYS)
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_3D_MATERIAL_PROPERTIES[:4],   # mu_dc, mu_dc_xx, mu_dc_yy, mu_dc_zz
    *_REMANENCE_PROPERTIES,
    _named(MAGNETOSTATICS_3D_MATERIAL_PROPERTIES, SATURATION_ARRAY),
    _named(MAGNETOSTATICS_3D_MATERIAL_PROPERTIES, BH_CURVE_PROPERTY),
    _named(MAGNETOSTATICS_3D_MATERIAL_PROPERTIES, USE_LIBRARY_CURVE_PROPERTY),
    *MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES,
    *_JA_PROPERTIES,
    *MAGNET_PARAMS,          # nonlinear magnets and the initial JA magnetisation (definition_magnets)
    *JA_INITIAL_3D_PARAMS,
    *CURIE_PARAMS,           # the Curie law (definition_curie; with the heat_magnetic_curie coupling)
    # only where sigma_dc > 0 on that axis
    static_permittivity_param('eps_dc', 'Static relative permittivity', PERMITTIVITY_3D_ARRAYS,
                              'Read only with the setting displacement_current, and only on the axes where sigma_dc > '
                              '0 (then eps0 eps_dc d2A/dt2 joins the eddy term there); elsewhere it must stay unset = '
                              '1 (validation / run error: insulators stay quasi-static in this A formulation). The '
                              'electrostatics eps_dc: sets eps_dc_xx, _yy and _zz. ' + TRANSIENT_EPS_DC_VALUES,
                              EPS_DC_TIP),
)
_BH_CURVE = _named(_MATERIAL_PROPERTIES, BH_CURVE_PROPERTY)
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES if param.name not in REMANENCE_3D_ARRAYS)
_PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')


# ---- feature callbacks ----
def _face_setter(kind):
    def apply_faces(ctx, solver, feature_spec, values, selection):
        faces = ctx.boundary_faces(selection.entities)
        if kind == 'magnetic_field':
            solver.set_boundary(faces, kind, (values['H_x'], values['H_y'], values['H_z']),
                                waveform_from_values(values, ctx.parameters), name=feature_spec.name)
        else:
            solver.set_boundary(faces, kind)
        return None
    return apply_faces


def _amplitude(values):
    """The drive amplitude of a coil / conductor: current [A], voltage [V] or 0 (circuit)."""
    return {'current': values.get('current', 0.0), 'voltage': values.get('voltage', 0.0)}.get(values['drive'], 0.0)


def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'], values['turns'],
                           _amplitude(values), waveform_from_values(values, ctx.parameters),
                           fill_factor=values['fill_factor'], drive=values['drive'], path=coil_path(values),
                           winding=values['winding'], strands=values['strands'],
                           strand_diameter=values['strand_diameter'], litz_f_min=values['litz_f_min'],
                           litz_f_max=values['litz_f_max'], proximity_poles=values['proximity_poles'])


COIL_RESULT_COLUMNS = ('current', 'voltage', 'flux_linkage', 'resistance')
_COIL_UNITS = ('A', 'V', 'Wb', 'Ohm')


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, current, voltage, flux_linkage, resistance] of the unfolded coil at the latest step."""
    row = (coil.current, coil.terminal_voltage, coil.terminal_flux_linkage, coil.terminal_resistance)
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_COLUMNS], 'units': ['', *_COIL_UNITS],
            'rows': [[coil.name, *row]], 'time': solver.time, **dict(zip(COIL_RESULT_COLUMNS, row)),
            'mirror_factor': coil.mirror_factor}


def _apply_solid_conductor(ctx, solver, feature_spec, values, selection):
    return solver.add_solid_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['plus_face'],
                                      values['minus_face'], values['drive'], _amplitude(values),
                                      waveform_from_values(values, ctx.parameters))


CONDUCTOR_RESULT_COLUMNS = ('current', 'voltage', 'resistance')
_CONDUCTOR_UNITS = ('A', 'V', 'Ohm')


def _conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, current, voltage, resistance (DC)] of the unfolded conductor at the latest step."""
    row = (conductor.terminal_current, conductor.terminal_voltage, conductor.resistance)
    return {'kind': 'table', 'columns': ['feature', *CONDUCTOR_RESULT_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *row]], 'time': solver.time, **dict(zip(CONDUCTOR_RESULT_COLUMNS, row)),
            'current_factor': conductor.current_factor, 'voltage_factor': conductor.voltage_factor}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"magnetic probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'], name=feature_spec.name)


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    return solver.add_external_field(feature_spec.name, (values['B_x'], values['B_y'], values['B_z']),
                                     waveform_from_values(values, ctx.parameters))


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all', the field fitting the model mirror planes (definition_ac3d.validate_external_field_3d) and the
    waveform settings."""
    return (validate_external_field_3d(vctx, physics_spec, feature_spec, values)
            + waveform_issues(vctx, physics_spec, feature_spec, values))


def _validate_coil(vctx, physics_spec, feature_spec, values):
    """validate_circuit_drive and the 'window_face' terminal rules (definition_ac3d.nedelec_coil_terminal_issues)."""
    return (list(validate_circuit_drive(vctx, physics_spec, feature_spec, values))
            + nedelec_coil_terminal_issues(vctx, physics_spec, feature_spec, values))


def _with_waveform(validate):
    """A feature validate plus definition_waveforms.waveform_issues."""
    def checks(vctx, physics_spec, feature_spec, values):
        return validate(vctx, physics_spec, feature_spec, values) + waveform_issues(vctx, physics_spec, feature_spec,
                                                                                    values)
    return checks


def _apply_bh_loop(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"bh_loop '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    return solver.add_bh_loop(ctx.point_position(selection.objects[0]), values['axis'])


def _bh_loop_result(session, solver, loop, feature_spec, options):
    """'xy': x = H [A/m], series B [T] (element means of the element at the point) per accepted step, the step times and
    the loop energy density sum (H_k + H_k-1) / 2 (B_k - B_k-1) [J/m^3] from the demagnetised start; after a periodic
    steady-state solve the closed period and its loop area."""
    axis = 'xyz'[loop.axis]
    energy_density = loop.loop_energy_density()
    if loop.H and solver._steady_state is not None:   # a closed period: without the path from (0, 0) to its start
        energy_density -= 0.5 * loop.H[0] * loop.B[0]
    return {'kind': 'xy', 'x': list(loop.H), 'x_label': f'H_{axis}', 'x_unit': 'A/m', 'y_label': f'B_{axis}',
            'series': {f'B_{axis}': list(loop.B)}, 'series_units': {f'B_{axis}': 'T'}, 'time': list(loop.times),
            'loop_energy_density': energy_density}


def _apply_harmonic_analysis(ctx, solver, feature_spec, values, selection):
    return solver.set_harmonic_analysis(feature_spec.name, values['period'], values['n_harmonics'],
                                        values['n_periods'], values['field'], values['field_order'],
                                        values['steady_tolerance'], values['stop_at_steady_state'])


def _harmonic_result(session, solver, analysis, feature_spec, options):
    return analysis.result()


def _drive_waveforms(vctx, physics_spec):
    """Waveforms of the enabled drive features (literal settings), or None when one cannot be built here (an
    expression setting, a circuit drive: its sources are not known)."""
    waveforms = []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type in _DRIVE_FEATURES):
            continue
        params = feature.params if isinstance(feature.params, dict) else {}
        if params.get('drive') == 'circuit':
            return None
        try:
            waveforms.append(waveform_from_values(params, vctx.parameters))
        except (ValueError, TypeError, KeyError, ExpressionError):
            return None
    return waveforms


def _validate_harmonic_analysis(vctx, physics_spec, feature_spec, values):
    """field_order <= n_harmonics; period 0: the drives need one common period (an external circuit drive or no drive:
    error; an expression setting: not checked)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    order, count = values.get('field_order'), values.get('n_harmonics')
    if isinstance(order, int) and isinstance(count, int) and order > count:
        issues.append(Issue('error', path, f'field_order {order} exceeds n_harmonics {count}'))
    if values.get('period') != 0.0:
        return issues
    if any(feature.enabled and isinstance(feature.params, dict) and feature.params.get('drive') == 'circuit'
           for feature in physics_spec.features if feature.type in _DRIVE_FEATURES):
        issues.append(Issue('error', path, 'period 0 takes the period of the drives, but an external circuit drives a '
                                           'device (its sources are not known here): give the period'))
        return issues
    waveforms = _drive_waveforms(vctx, physics_spec)
    if waveforms is not None and common_period(waveforms) is None:
        issues.append(Issue('error', path, 'period 0 takes the common period of the drives, but they have none (no '
                                           'periodic drive, an expression or step waveform beside them, or periods '
                                           'that do not divide the longest): give the period'))
    return issues


def _apply_moving_conductor(ctx, solver, feature_spec, values, selection):
    dynamics = {'dynamics': values['dynamics']}
    if values['dynamics'] == 'dynamic' and values['motion'] == 'translation':
        dynamics.update(mover_motion_values(ctx, values))
    elif values['dynamics'] == 'dynamic':
        dynamics.update(rotor_motion_values(ctx, values), angle_tolerance=values['angle_tolerance'])
    return apply_motion_3d(ctx, solver, feature_spec, values, selection, **dynamics)


def _dynamic_moving(feature) -> bool:
    """A moving_conductor feature turned or moved along by its equation of motion."""
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('dynamics', 'prescribed') == 'dynamic'


def _dynamic_sliding(feature) -> bool:
    """A sliding feature of either kind (None: none) moved by its equation of motion."""
    params = feature.params if feature is not None and isinstance(feature.params, dict) else {}
    return params.get('motion', 'prescribed') == 'dynamic'


MOVING_RESULT_COLUMNS = ('power', *FORCE_SUFFIXES, 'axis_torque', 'peclet')
_MOVING_UNITS = ('W', 'N', 'N', 'N', 'N m', 'N m', 'N m', 'N m', '1')


def _moving_result(session, solver, region, feature_spec, options):
    """One table row [feature, power, force_x .. torque_z, axis_torque (rotation; NaN for a translation), largest
    element Peclet number] at the latest step (the scalars of the region)."""
    scalars = solver.scalars()
    row = tuple(float(scalars.get(f'{region.name}_{column}', float('nan'))) for column in MOVING_RESULT_COLUMNS[:-1])
    row += (region.peclet,)
    return {'kind': 'table', 'columns': ['feature', *MOVING_RESULT_COLUMNS], 'units': ['', *_MOVING_UNITS],
            'rows': [[region.name, *row]], 'time': solver.time, **dict(zip(MOVING_RESULT_COLUMNS, row))}


def _validate_moving(vctx, physics_spec, feature_spec, values):
    """motion_issues_3d (a zero rotation axis, a core_loss sharing an object with it); dynamics 'dynamic': a
    load_torque / load_force expression error, a translation without a line to move along (_line_issues), a periodic
    cut that does not repeat its motion (_cut_issues) or another dynamic rotor beside it (errors; the build refuses them
    too)."""
    path = feature_path(physics_spec, feature_spec)
    issues = motion_issues_3d(vctx, physics_spec, feature_spec, values, (CORE_LOSS_FEATURE,))
    if values.get('dynamics') == 'dynamic':
        if values.get('motion') == 'rotation':
            issues.extend(load_torque_issues(vctx, path, values))
        else:
            issues.extend(load_torque_issues(vctx, path, values, 'load_force', LOAD_FORCE_NAMES))
            issues.extend(_line_issues(path, values))
        issues.extend(_cut_issues(vctx, physics_spec, feature_spec, path, values))
        rotors = [feature.name for feature in physics_spec.features if feature.enabled and feature is not feature_spec
                  and ((feature.type in SLIDING_FEATURES and _dynamic_sliding(feature))
                       or (feature.type == 'moving_conductor' and _dynamic_moving(feature)))]
        if rotors:
            issues.append(Issue('error', path, f"dynamics 'dynamic' beside the dynamic rotor(s) {', '.join(rotors)}: "
                                               'one equation of motion per physics'))
    return issues


def _line_issues(path, values) -> list:
    """Error of a translation by its equation of motion whose literal initial velocity and direction give no single line
    (motion3d.translation_start, as the build)."""
    from .motion3d import translation_start   # lazy: the FEM modules
    line = [[values.get(f'{name}_{axis}') for axis in 'xyz'] for name in ('velocity', 'direction')]
    if not all(isinstance(value, (int, float)) for vector in line for value in vector):
        return []
    try:
        translation_start(*line)
    except ValueError as exc:
        return [Issue('error', path, f"dynamics 'dynamic': {exc}")]
    return []


def _cut_issues(vctx, physics_spec, feature_spec, path, values) -> list:
    """Error of a dynamic moving conductor whose objects reach (by their shapes: cut_contact; undecided: a warning) a
    face of a periodic / sector condition that does not repeat its motion (motion3d.refuse_unrepeated_motion at unit
    speed, as the build; literal axis, centre, velocity and direction only)."""
    conditions, window = validation_conditions(vctx, physics_spec), spec_window(vctx)
    names = [f'{name}_{axis}' for name in ('velocity', 'direction', 'axis', 'centre') for axis in 'xyz']
    if not conditions or window is None or not all(isinstance(values.get(name), (int, float)) for name in names):
        return []
    from .motion3d import moving_conductor, refuse_unrepeated_motion, translation_start   # lazy: the FEM modules
    velocity, direction, axis, centre = (tuple(float(values[name]) for name in names[start:start + 3])
                                         for start in range(0, 12, 3))
    entities = next((entities for feature, entities in enabled_feature_entities(vctx, physics_spec)
                     if feature.name == feature_spec.name), ())
    boxes = [('all', window)] if 'all' in entities else _boxes(vctx, domain_objects(vctx, entities))
    try:
        if values['motion'] == 'translation':
            velocity, _ = translation_start(velocity, direction)
        region = moving_conductor(feature_spec.name, None, values['motion'], velocity, axis, centre, 1.0, 1.0,
                                  MAGNETIC_TRANSIENT_3D_TYPE_NAME)
    except ValueError:   # no line of motion or a zero axis: reported on their own
        return []
    # (the velocity is affine in the position: the corners of a box decide for all of it)
    corners = np.array([(box[i], box[j], box[k]) for _, box in boxes for i in (0, 3) for j in (1, 4) for k in (2, 5)])
    if not corners.size:
        return []
    corners = np.clip(corners, window[:3], window[3:])   # the drawn part; open prism ends are +-inf
    contacts = {face: cut_contact(vctx, entities, face, window) for condition in conditions for face in condition.faces}
    for level, wanted, note in (('error', True, ''), ('warning', None, " (judged by the bounding box of a shape that "
                                                      'may stay off the cut; the mesh decides at the build)')):
        try:
            refuse_unrepeated_motion(region, corners, [(condition, None, None) for condition in conditions],
                                     {face for face, contact in contacts.items() if contact is wanted},
                                     MAGNETIC_TRANSIENT_3D_TYPE_NAME)
        except ValueError as exc:
            return [Issue(level, path, f"dynamics 'dynamic': {exc}{note}")]
    return []


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_TRANSIENT_3D_FIELD_INFOS[probe.field_component].unit)


# ---- validation (CPU only) ----
def _unknowns(mesh, settings_values) -> int:
    """Nedelec dofs of a TetrahedronMeshEstimate before the held faces drop theirs (an upper figure): the edges
    (degree 1), 2 x (edges + faces) (degree 2); faces by Euler when the estimate has none."""
    edges = int(mesh.n_edges)
    if element_order(settings_values) == 1:
        return edges
    faces = int(getattr(mesh, 'n_faces', 0)) or edges + int(mesh.n_elements) - int(mesh.n_nodes) + 1
    return 2 * (edges + faces)


def _enabled(physics_spec, feature_type):
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == feature_type]


def _highest_frequency(params, parameters):
    """Highest frequency [Hz] of a literal periodic waveform (sine: frequency; sum_of_sines: frequency x the largest
    order with a nonzero amplitude), None otherwise."""
    kind = params.get('waveform', 'sine')
    frequency = params.get('frequency', 50.0)
    if kind not in ('sine', 'sum_of_sines') or not isinstance(frequency, (int, float)) or not frequency > 0.0:
        return None
    if kind == 'sine':
        return float(frequency)
    try:
        orders = [order for order, amplitude, _ in feature_harmonics(params, parameters) if amplitude]
    except ValueError:   # reported by waveform_issues
        return None
    return float(frequency) * max(orders) if orders else None


def _drive_issues(physics_spec, settings_values, path, steps, parameters):
    """More than one harmonic_analysis (error); with `steps` (a study that steps in time) a periodic drive with fewer
    than MIN_STEPS_PER_PERIOD steps per period of its highest order (warning)."""
    issues = []
    analyses = _enabled(physics_spec, 'harmonic_analysis')
    if len(analyses) > 1:
        issues.append(Issue('error', path, f'{len(analyses)} harmonic_analysis features: at most one per physics'))
    time_step = settings_values.get('time_step')
    if steps and isinstance(time_step, float):
        for feature in physics_spec.features:
            params = feature.params if isinstance(feature.params, dict) else {}
            if not feature.enabled or feature.type not in _DRIVE_FEATURES or params.get('drive') == 'circuit':
                continue
            frequency = _highest_frequency(params, parameters)
            if frequency is not None and time_step * frequency > 1.0 / MIN_STEPS_PER_PERIOD:
                issues.append(Issue('warning', path, f"feature '{feature.name}': {1.0 / (time_step * frequency):.3g} "
                                                     f'steps per period of its {frequency:g} Hz (highest) component '
                                                     f'(fewer than {MIN_STEPS_PER_PERIOD}): reduce time_step'))
    return issues


def _sets(properties, name, parameters) -> bool:
    return evaluates_to(properties.get(name), parameters, lambda value: value > 0.0)


def _material_issues(vctx, physics_spec):
    """Once per model, per selected material: J_s with a bh_curve, J_s with mu_dc differing between axes, ja_ms beside
    J_s or a bh_curve, ja_ms without ja_a / ja_k > 0, a remanence beside J_s, a bh_curve or ja_ms (errors)."""
    issues = []
    if not reports_model_checks(vctx, physics_spec, MAGNETIC_TRANSIENT_3D_TYPE_NAME):
        return issues
    for material, properties, _ in selected_material_data(vctx.spec):
        path = ('material', material.name)
        issues.extend(magnet_material_issues(material, properties, vctx.parameters, REMANENCE_3D_ARRAYS,
                                             _PERMEABILITY_NAMES))
        issues.extend(ja_initial_issues(material, properties, vctx.parameters,
                                        tuple(param.name for param in JA_INITIAL_3D_PARAMS)))
        if (any(properties.get(name) not in (None, 0, 0.0) for name in REMANENCE_3D_ARRAYS)
                and (_sets(properties, 'ja_ms', vctx.parameters) or _sets(properties, SATURATION_ARRAY, vctx.parameters)
                     or properties.get(BH_CURVE_PROPERTY) is not None)):
            issues.append(Issue('error', path, f"material '{material.name}' sets a remanence beside ja_ms, "
                                               f'{SATURATION_ARRAY} or a {BH_CURVE_PROPERTY}: a permanent magnet is '
                                               'linear here (give it mu_dc only)'
                                               f'{library_curve_note(material, properties)}'))
        if _sets(properties, 'ja_ms', vctx.parameters):
            if _sets(properties, SATURATION_ARRAY, vctx.parameters) or properties.get(BH_CURVE_PROPERTY) is not None:
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms beside {SATURATION_ARRAY} "
                                                   f'or a {BH_CURVE_PROPERTY}: give one magnetisation law (remove '
                                                   f'one){library_curve_note(material, properties)}'))
            missing = [name for name in ('ja_a', 'ja_k') if not _sets(properties, name, vctx.parameters)]
            if missing:
                issues.append(Issue('error', path, f"material '{material.name}' sets ja_ms but not "
                                                   f"{', '.join(missing)} (> 0): the Jiles-Atherton model is "
                                                   'incomplete'))
            continue
        if not evaluates_to(properties.get(SATURATION_ARRAY), vctx.parameters, lambda value: value > 0.0):
            continue
        if properties.get(BH_CURVE_PROPERTY) is not None:
            issues.append(Issue('error', path, f"material '{material.name}' sets both {SATURATION_ARRAY} and "
                                               f'{BH_CURVE_PROPERTY}: give one B-H curve (remove one)'
                                               f'{library_curve_note(material, properties)}'))
            continue
        components = [properties.get(name, properties.get('mu_dc')) for name in _PERMEABILITY_NAMES]
        if components[1] != components[0] or components[2] != components[0]:
            issues.append(Issue('error', path, f"material '{material.name}' sets {SATURATION_ARRAY} with different "
                                               'mu_dc_xx / mu_dc_yy / mu_dc_zz: the saturating curve is isotropic; '
                                               'give one mu_dc'))
    return issues


def _validate_transient_3d(vctx, physics_spec, settings_values):
    """Mirror planes (definition_ac3d.nedelec_mirror_issues), face conflicts, scipy, a cusolver_qr node, the host
    direct size limits, the drive rules (_drive_issues), the saturation material rules (errors); once per model an info
    without conductors; the thin-layer / impedance-boundary warnings (definition_transient_surfaces.surface_warnings);
    the laminated-core / litz-coil rules (definition_transient_homogenization.homogenization_issues; a litz coil
    beside a periodic_condition: error); displacement_current (definition_transient.transient_displacement_issues:
    refused beside solid / moving conductors and a sliding interface); in a periodic_steady_state study what its
    harmonic balance does not solve (definition_periodic3d.periodic_issues_3d) instead of the time-step warnings."""
    path = ('physics', physics_spec.name)
    issues = nedelec_mirror_issues(vctx, physics_spec, MAGNETIC_TRANSIENT_3D_TYPE_NAME)
    issues.extend(curie_issues(vctx, physics_spec))
    issues.extend(face_conflicts(vctx, physics_spec, _FACE_FEATURES, path))
    periodic_study = is_periodic_study(vctx.spec)
    issues.extend(_drive_issues(physics_spec, settings_values, path, not periodic_study, vctx.parameters))
    if periodic_study:
        issues.extend(periodic_issues_3d(vctx, physics_spec, settings_values, _drive_waveforms(vctx, physics_spec),
                                         reports_model_checks(vctx, physics_spec, MAGNETIC_TRANSIENT_3D_TYPE_NAME)))
    issues.extend(_material_issues(vctx, physics_spec))
    issues.extend(surface_warnings(vctx, physics_spec, settings_values))   # thin layers, impedance boundaries
    issues.extend(homogenization_issues(vctx, physics_spec, settings_values, False))
    issues.extend(transient_displacement_issues(vctx, physics_spec, settings_values, MAGNETIC_TRANSIENT_3D_TYPE_NAME,
                                                True, _DRIVE_FEATURES,
                                                ('solid_conductor', 'moving_conductor', *SLIDING_FEATURES), False))
    issues.extend(periodic_litz_issues(vctx, physics_spec))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_TRANSIENT_3D_TYPE_NAME} assembles on the host with scipy: pip '
                                           'install scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_TRANSIENT_3D_TYPE_NAME} "
                                           'factorises host matrices: use a host direct or cuDSS back end, or '
                                           'Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH and superlu_sized(
            vctx, physics_spec, _unknowns(mesh, settings_values)):
        unknowns = _unknowns(mesh, settings_values)
        if unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
            issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} '
                                               'limit of the host direct solver: coarsen the mesh away from the '
                                               'conductors, use linear elements or run on the gpu with cuDSS, or take '
                                               f'{host_library_remedy()}'))
        elif unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'{unknowns:,} unknowns: the host direct factor needs many GB and '
                                                 'minutes (a saturating model refactorises per Newton iteration); '
                                                 'consider cuDSS on the gpu backend, '
                                                 f'or {host_library_remedy()}'))
    if reports_model_checks(vctx, physics_spec, MAGNETIC_TRANSIENT_3D_TYPE_NAME) and not any(
            conducts(properties, vctx.parameters, 'sigma_dc') or not stays_idle(vctx, properties, SIGMA_DC_ENTRIES)
            for _, properties, _ in selected_material_data(vctx.spec)):
        issues.append(Issue('info', path, 'no selected material sets sigma_dc > 0: no eddy currents (a sequence of '
                                          'magnetostatic solves)'))
    return issues


# ---- thin layers and impedance boundaries (solver: NedelecMagnetics3D surface terms, transient_surfaces) ----
_AC_3D_BY_NAME = {feature.name: feature for feature in MAGNETIC_AC_3D_FEATURES}
_SURFACE_CONFLICTS = frozenset({'moving_conductor'})   # objects a surface feature may not share (beside the AC rules)


def _apply_impedance_boundary(ctx, solver, feature_spec, values, selection):
    """Selected objects: conductors left out of the solve (impedance on their surface); outer faces: one-sided; the
    fit band and branches of the feature."""
    mask = ctx.domain_mask(list(selection.objects)) if selection.objects else None
    return solver.add_impedance_boundary(feature_spec.name, conductor_mask=mask, faces=outer_mesh_faces(ctx, selection),
                                         sigma=values['conductivity'], mu_r=values['relative_permeability'],
                                         f_min=values['f_min'], f_max=values['f_max'], n_poles=values['n_poles'])


def _surface_conflicts(vctx, physics_spec, feature_spec, values):
    """Errors of a thin_layer / impedance_boundary: beside an enabled external_field (its lift would need the surface
    coupling), on an object a moving_conductor also selects (the solver refuses both at the build)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    mine, others = set(), []
    for feature, entities in enabled_feature_entities(vctx, physics_spec):
        selected = set(entities) - set(FACES_3D)
        if feature.name == feature_spec.name:
            mine = selected
        elif feature.type == 'external_field':
            issues.append(Issue('error', path, f"thin layers and impedance boundaries cannot join external_field "
                                               f"'{feature.name}' in {MAGNETIC_TRANSIENT_3D_TYPE_NAME}: drop one of "
                                               'them (or apply the field by magnetic_field faces)'))
        elif feature.type in _SURFACE_CONFLICTS:
            others.append((feature, selected))
    for feature, selected in others if mine else ():
        shared = mine & selected
        if shared or 'all' in selected:
            issues.append(Issue('error', path, f"on {', '.join(sorted(shared)) or 'all'}, which {feature.type} "
                                               f"'{feature.name}' also selects: thin layers and impedance boundaries "
                                               'stay off moving conductors'))
    return issues


def _validate_thin_layer_3d(vctx, physics_spec, feature_spec, values):
    """definition_ac3d's interior-sheet conflicts plus _surface_conflicts."""
    return (validate_thin_layer_3d(vctx, physics_spec, feature_spec, values)
            + _surface_conflicts(vctx, physics_spec, feature_spec, values))


_THIN_LAYER_DESCRIPTION = (
    'A conducting / magnetic sheet (thickness d, conductivity sigma, relative_permeability mu_r), unmeshed, by the '
    'low-order thin-sheet model in time (as magnetic_fields_transient): the tangential reluctance (nu / d) [[1, -1], '
    '[-1, 1]] and the sheet eddy current sigma d [[1/3, 1/6], [1/6, 1/3]] dA/dt between the tangential A of the two '
    'sides (A linear through the thickness: the low-frequency limit of the exact two-port of magnetic_fields_ac_3d, '
    'valid while d is small against the skin depth of the fastest field change; a warning above d = delta / 2 at f = '
    '1 / (2 pi time_step)). On selected outer faces one-sided with backing behind it: insulation (n x A = 0 behind: '
    '(nu / d) and sigma d / 3) or symmetry (n x H = 0 behind: sigma d; the half of a sheet of thickness 2 d on a '
    'mirror plane); the face becomes natural (no other face condition, mirror plane or periodic cut there). On the '
    'surface of selected domain objects (their faces between two window elements): an interior sheet with the '
    'tangential A doubled across it (one value per side); where the sheet ends inside the domain its rim keeps one '
    'tangential A. It may not touch coils (their winding or opening), solid conductors, impedance-boundary '
    'conductors, moving conductors or infinite elements, reach a periodic cut, meet another sheet at an edge, or join '
    'an external_field. The element fields show each element its own side. Result table [feature, loss, energy, '
    'dissipated] at the latest step (loss rate [W], stored energy [J], cumulative loss [J]; unfolded) and scalar '
    '<feature>_loss; the loss is not in eddy_loss but in surface_loss_energy and the heat of '
    'magnetic_transient_3d_heat_loss (half into each element beside an interior face; an outer-face sheet: the '
    'element beside it).')
_IMPEDANCE_DESCRIPTION = (
    'Leontovich surface of a good conductor (conductivity sigma, relative_permeability mu_r) whose skin depth is '
    'small against its size and radius of curvature, in time (as magnetic_fields_transient): the half-space '
    'admittance n x H = kappa sqrt(s) A_t (kappa = sqrt(sigma / (mu0 mu_r))) fitted over [f_min, f_max] by a Foster '
    'RL ladder a0 + b s + sum r_k s / (s + p_k) with n_poles branches (passive), one auxiliary state per branch and '
    'tangential trace dof, stepped with the time scheme. The fit error is in the result; a warning above 1 %, and '
    'when the band misses the step frequency 1 / (2 pi time_step) or the run length 1 / (2 pi duration). Selected '
    'domain objects: their cells leave the solve (no field inside; edges only they touch held at 0) and their surface '
    'against the solved region carries the impedance; selected outer faces: the conductor lies beyond the window (the '
    'face becomes natural: no other face condition, mirror plane or periodic cut there). Result table [feature, loss, '
    'energy, dissipated] at the latest step and scalar <feature>_loss (not in eddy_loss: in surface_loss_energy and '
    'the heat of magnetic_transient_3d_heat_loss, into the conductor element across each face, or on an outer face '
    'into the element beside it). The conductor may not overlap coils (or the opening of one), solid or moving '
    'conductors, a bh_loop point or a saturating, Jiles-Atherton, magnet or remanent material (give it mu_dc only), '
    'nor join an external_field.')
SURFACE_FEATURES_3D = (
    replace(_AC_3D_BY_NAME[THIN_LAYER_FEATURE],
            summary='A metal sheet too thin to mesh, on outer faces or on the surface of domain objects: shields '
                    'changing fields with its eddy currents and reports its loss.',
            description=_THIN_LAYER_DESCRIPTION, apply=apply_thin_layer_3d, result=surface_layer_result,
            validate=_validate_thin_layer_3d, memory_estimate=None, memory_estimate_context=False),
    replace(_AC_3D_BY_NAME[IMPEDANCE_FEATURE], params=_AC_3D_BY_NAME[IMPEDANCE_FEATURE].params + IMPEDANCE_FIT_PARAMS,
            description=_IMPEDANCE_DESCRIPTION, apply=_apply_impedance_boundary, result=surface_layer_result,
            validate=_surface_conflicts),
)

# memory and time of the surface terms per face (counted from transient_surfaces and _surface_parts; uncalibrated);
# m = the face's tangential trace dofs (3 / 8)
_SHEET_FACE_BLOCKS = 3       # float64 (2m)^2 blocks per interior sheet face: K, D, the cached operator block
_ONE_SIDED_FACE_BLOCKS = 4   # float64 m^2 blocks per one-sided face: K or T, D, the cached block, the trace mass
_FACE_SET_VALUES = 40        # float64 per face of a FaceSet (nodes, edges, normals, gradients, areas)
_BRANCH_FACE_VALUES = 8      # float64 per branch, face and trace dof: states now / previous / new, history, accept's
                             # local and traced states, squares
_SURFACE_STEP_PASSES = 8     # per step over the blocks: step_load's D h, accept's K a, D rate, T terms and energies
_SURFACE_NUMPY_CALLS = 50    # per surface term and step


def _surface_counts(context, mesh) -> tuple:
    """(interior sheet faces, one-sided faces, impedance face x branch products, features) of the enabled thin_layer
    / impedance_boundary features: object selections the surface of a compact selection
    (definition_ac3d.sheet_faces_guess), whole outer faces 2 (n_elements / 6)^(2/3) each (one side of a compact
    tetrahedron mesh)."""
    features = [feature for feature in context.physics_spec.features
                if feature.enabled and feature.type in SURFACE_LOSS_FEATURES]
    if not features:
        return 0.0, 0.0, 0.0, 0
    from ...model.geometry import resolve_geometry
    try:
        shapes = resolve_geometry(context.spec, context.parameters, errors={})
    except (ValueError, KeyError, TypeError):   # reported by validate
        shapes = {}
    side_faces = 2.0 * (max(float(mesh.n_elements), 6.0) / 6.0) ** (2.0 / 3.0)
    interior = one_sided = branches = 0.0
    for feature in features:
        selection = tuple(feature.selection or ())
        objects = [name for name in selection if name not in FACES_3D]
        faces = float(sheet_faces_guess(context.selection_cells(objects, shapes))) if objects else 0.0
        outer = side_faces * sum(1 for name in selection if name in FACES_3D)
        if feature.type == THIN_LAYER_FEATURE:
            interior += faces
            one_sided += outer
        else:
            one_sided += faces + outer
            branches += (faces + outer) * (finite_feature_number(feature, 'n_poles', DEFAULT_POLES, context.parameters)
                                           or DEFAULT_POLES)
    return interior, one_sided, branches, len(features)


def _surface_memory_items(context, mesh, order) -> tuple:
    """Host items of the thin layers / impedance boundaries: their face blocks, trace masses, face sets, slot maps and
    local dofs, the interior sheets' cross-side pattern entries (in every pattern data array) and split tables, the
    impedance branch states; the split dof map and its longer dof vectors with interior sheets; () without any."""
    interior, one_sided, branches, count = _surface_counts(context, mesh)
    if not count:
        return ()
    trace = SHEET_TRACE_DOFS[order]
    sheet = interior * ((_SHEET_FACE_BLOCKS * 4 + 1) * trace * trace * FLOAT64_BYTES
                        + (4 * trace * trace + 2 * trace + 2 + 24) * INT64_BYTES + 2 * _FACE_SET_VALUES * FLOAT64_BYTES
                        + 2 * trace * trace * (FLOAT64_CSR_ENTRY_BYTES + _CSR_DATA * FLOAT64_BYTES))
    sided = one_sided * (_ONE_SIDED_FACE_BLOCKS * trace * trace * FLOAT64_BYTES
                         + (trace * trace + trace + 2) * INT64_BYTES + _FACE_SET_VALUES * FLOAT64_BYTES)
    items = (('thin layers / impedance boundaries: face blocks, trace masses, face sets and slot maps (host, '
              'uncalibrated)', int(sheet + sided)),)
    if branches:
        items += (('impedance-boundary branch states (host float64)',
                   int(_BRANCH_FACE_VALUES * trace * FLOAT64_BYTES * branches)),)
    if has_interior_sheets(context.physics_spec):   # the split map's own element dofs and the longer dof vectors
        items += (('interior thin layers: split Nedelec dof map and its dof copies (host)',
                   INT64_BYTES * _LOCAL_DOFS[order] * int(mesh.n_elements)
                   + 8 * FLOAT64_BYTES * sheet_copy_dofs(interior, order)),)
    return items


def _surface_time_items(context, mesh, order) -> list:
    """Per step: the surface terms' history load and the accepted step's work, energy, loss and heat (host streams
    over their face blocks and branch states); [] without any."""
    interior, one_sided, branches, count = _surface_counts(context, mesh)
    if not count:
        return []
    trace = SHEET_TRACE_DOFS[order]
    block_bytes = FLOAT64_BYTES * trace * trace * (4.0 * interior + one_sided)
    return [te.TimeItem('thin layers and impedance boundaries', 'step', 1.0, 'exact',
                        (te.HostStream(_SURFACE_STEP_PASSES * block_bytes
                                       + _BRANCH_FACE_VALUES * trace * FLOAT64_BYTES * branches),
                         numpy_calls(_SURFACE_NUMPY_CALLS * count)), per_step=True)]


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticTransientFEMPhysics3D with the build's 'linear' runtime and the model mirror planes in this physics'
    signs (before the features: coil and conductor image factors), plus one add_bh_curve per material region with a
    bh_curve."""
    from .solver_transient_fem3d import MagneticTransientFEMPhysics3D   # lazy: the solver imports cupy
    solver = MagneticTransientFEMPhysics3D(ctx.domain, values['time_step'], discretization=values['discretization'],
                                           time_scheme=values['time_scheme'],
                                           gauge_regularization=values['gauge_regularization'],
                                           nonlinear_tolerance=values['nonlinear_tolerance'],
                                           nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                           host_solver=ctx.solvers(physics_spec.name)['linear'],
                                           hysteresis_model=values['hysteresis_model'],
                                           adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING],
                                           time_tolerance=values[TIME_TOLERANCE_SETTING],
                                           displacement=bool(values[DISPLACEMENT_SETTING]))
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # periodic / sector ties and copy factor: before the coils
    for region in ctx.material_regions:
        raw_rows = region.properties.get(BH_CURVE_PROPERTY)
        if raw_rows is not None:
            rows = resolve_values((_BH_CURVE,), {BH_CURVE_PROPERTY: raw_rows}, ctx.parameters)[BH_CURVE_PROPERTY]
            solver.add_bh_curve(region.mask, rows)
    return solver


def _hysteretic(context) -> bool:
    return context.material_sets('ja_ms')


def _saturates(context) -> bool:
    return (context.material_sets(SATURATION_ARRAY) or context.material_sets(BH_CURVE_PROPERTY)
            or _hysteretic(context) or _magnets(context))


def _magnets(context) -> bool:
    return context.material_sets(MAGNET_PARAMS[0].name)


def _kept_factor_reuse(settings_values, context) -> bool:
    """Whether the Newton tangents are re-solved on the kept factor (the solver's _set_matrix: a saturating /
    hysteretic / magnet-law model, a recyclable host factor: not cuDSS, a nonlinear_tolerance with a
    circuit.newton_reuse_tolerance)."""
    tolerance = (settings_values or {}).get('nonlinear_tolerance', 1e-8)
    return bool(_saturates(context) and not linear_solver_cudss(context.solvers)
                and isinstance(tolerance, (int, float)) and newton_reuse_tolerance(tolerance) is not None)


_EXTERIOR_FILL_BYTES = 0.5 * (FLOAT64_BYTES + 4)   # per entry of a BEM exterior's block in a factor (its lower half)
_N_FIELDS = len(TRANSIENT_3D_FIELD_NAMES)
_MAGNET_POINT_VALUES = 14 + 24   # MagnetLaw per row (axis 3, parameters, cap) + evaluate's temporaries (3 x 3 tangent)
_CSR_DATA = 8          # float64 data arrays on the pattern: curl, gauge, sigma, constant, Newton copy, two reduced,
                       # the bookkeeping's full gauge matrix
# bytes per surface face of the entries quadratic interpolated ties add to P^T K P: ~15 dofs of the elements beside it x
# ~40 more columns, both triangles, 12 B each (uncalibrated)
_SLIDE_ROW_BYTES = 2.0 * 15 * 40 * 12
_TANGENT_POINT_VALUES = 6 + 3 + 3 + 3   # float64 per rule point of a saturating element: D, B, H, direction
_RULE_POINTS = {1: 4, 2: 11}            # tetrahedron_rule(2 x degree) points (uncalibrated: the rule's size)
_JA_ROWS = {1: 1, 2: 11}                # Jiles-Atherton rows per hysteretic element (degree 1: one per element)
_JA_ARRAYS = 50        # float64 (rows, 3) arrays per JA row: state, trial pieces, sub-increment temporaries
                       # (uncalibrated)
_JA_VECTOR_ARRAYS = 40   # float64 (rows, 3, 3) arrays per vector-JA row on top: slopes, Jacobians, solves, eigh of the
                         # tangent floor (uncalibrated)
# displacement_current (solver_transient_fem3d._bind_permittivity, the rate state): float64 per element (eps0 eps_dc
# per axis), per dof (rate one step back, the rate history, load, acceleration, M_eps products; external fields: M_eps
# lift per field), the pattern data and its full CSR; per accepted step 3 M_eps products (load, the electric energies,
# the work), the vector passes and the J means' rule evaluation of -eps d2A/dt2 on the conducting elements
_PERMITTIVITY_ELEMENT_VALUES = 3
_RATE_VECTORS = 6
_DISPLACEMENT_STEP_PRODUCTS = 3
_DISPLACEMENT_BYTES_PER_DOF = 128
_DISPLACEMENT_BYTES_PER_POINT = 150   # rule_values_3d of d2A/dt2 (vectors, curls, weights) and the mean
_DISPLACEMENT_NUMPY_CALLS = 30
_HARMONIC_WINDOWS = 3    # complex128 (orders, elements) arrays of RunningHarmonics: sums, last and previous window
# Host work of the step loop (solver_transient_fem3d, transient_points3d), counted from the code: bytes read + written by
# the numpy passes, flops of the host twins, numpy calls (they bound small meshes); never fitted to seconds
_STEP_ITEM = 'element fields and energy balance'
_NEWTON_ITEM = 'Newton passes over the nonlinear elements'
_TANGENT_ITEM = 'Newton tangent operator'
_JA_ITEM = 'Jiles-Atherton evaluation'
_PRODUCT_BYTES = 16              # per multiply-add of a numpy einsum: its two float64 operands
_STEP_FLOPS_PER_POINT = 220      # step_fields' maps and step_integrals beside the 9 sums over the local dofs
_STEP_BYTES_PER_POINT = 300      # the rule-point arrays written by step_fields, read by step_integrals
_STEP_BYTES_PER_ELEMENT = 1500   # gathers, the table of integrals, the element results and the loss window
_STEP_BYTES_PER_DOF = 400        # loads, history, right-hand side, rate, change and the bookkeeping's dots
_STEP_MATRIX_PRODUCTS = 3        # M_sigma @ history, M_sigma @ rate, M_alpha @ A
_STEP_NUMPY_CALLS = 250
_FIELD_BYTES_PER_POINT = 770     # rule_values_3d per rule point beside its sums over the local dofs: two mapped vectors
_FIELD_BYTES_PER_ELEMENT = 900   # tetrahedron_geometry
_LAW_BYTES_PER_POINT = 1500      # constitutive_points (H, the six tangent components, w), the pull-back of H, |B|
_NEWTON_BYTES_PER_DOF = 500      # states, residuals, direction, norms
_NEWTON_MATRIX_PRODUCTS = 5      # constant operator @ state (2), @ direction, @ trial, the tangent @ state
_NEWTON_NUMPY_CALLS = 400
_TANGENT_BYTES_PER_POINT = 2300  # the full tensors and the congruence P^T D P (81 three-operand products)
_TANGENT_BYTES_PER_ENTRY = 40    # per block entry: the block and its sum into the pattern data
_OPERATOR_PASSES = 4             # the constant data's copy, the free block's take and CSR, the factor's copy
# per Krylov iteration of a kept-factor re-solve (circuit.RecycledFactor): float64 dof vector passes (the update,
# residual, direction, three dots, the norm) and numpy calls besides its CSR product and back-substitution
_CG_VECTOR_PASSES = 12
_CG_NUMPY_CALLS = 10
_TANGENT_NUMPY_CALLS = 120


def _nonlinear_material(properties) -> bool:
    """Whether merged material properties give a saturating or hysteretic H(B)."""
    return sets_ja(properties) or any(properties.get(name) not in (None, 0, 0.0)
                                      for name in (SATURATION_ARRAY, BH_CURVE_PROPERTY))


def _conducting_material(properties) -> bool:
    """Whether merged material properties may set sigma_dc (any axis; an expression counts): the elements that carry
    the displacement current of displacement_current (an upper figure: windings and laminated cores included)."""
    return any(properties.get(name) not in (None, 0, 0.0)
               for name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'))


def _transient_method(settings_values, context, dofs, rows, labels, moving, saturating, conductors) -> SolveMethod:
    """SolveMethod of a magnetic_fields_transient_3d run, mirroring the solver: finalize assembles the pattern and the
    constant curl / gauge / conductivity data (and the motion term) and solves the conductors' terminal potentials;
    every time step (BDF2 after a backward-Euler first step, or backward Euler) solves c0 / dt M + K once on a kept
    factor (refactorised when c0 / dt changes), or with saturating / hysteretic materials runs Newton, one new tangent
    per iteration (re-solved on the kept factor first off cuDSS: _kept_factor_reuse; else factorised); then the
    element fields, coil / conductor values, Lorentz and motion totals and
    the energy bookkeeping. labels: the memory labels per step ('assembled', 'nonlinear', 'conductors', 'factor',
    'solve', 'fields'); rows: bordered conductor rows."""
    from ...model.schema import solver_backend
    from ...solvers.solve_steps import direct_solve_steps
    from ...solvers.sparse_direct import expected_back_end
    linear = context.solvers.get('linear')
    back_end = ('scipy_splu' if linear is None else
                expected_back_end(linear.values, solver_backend(context.spec),
                                  n_unknowns=int(dofs) + int(rows)))
    order = element_order(settings_values)
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    scheme = 'BDF2' if bdf2 else 'backward Euler'
    time_step = float(settings_values['time_step'])
    where = 'mesh edges' + (' and faces (two each)' if order == 2 else '')
    border = f' plus {rows} row(s) for the current- or circuit-driven solid conductors' if rows else ''
    motion = r' + \sigma \mathbf{v} \times \mathbf{B}' if moving else ''
    applied = r' - \sigma V_{k} \nabla \phi_{0, k}' if conductors else ''
    assemble = MethodStep(
        'assemble', 'Build the edge-element matrices (finite elements)',
        f'The vector potential is one real unknown on each of the {int(dofs):,} {where}{border}. The build assembles '
        'the curl matrix of the reluctivity, the small gauge mass and the conductivity mass once'
        + (', and the motion term of the moving conductors (it makes the matrix unsymmetric)' if moving else '')
        + '.',
        terms=('galerkin_elements',), creates=tuple(labels['assembled']),
        equation=(r'K_{ij} &= \int \nu \left( \nabla \times \mathbf{N}_{i} \right) \cdot \left( \nabla \times '
                  r'\mathbf{N}_{j} \right) dV + \alpha \int \mathbf{N}_{i} \cdot \mathbf{N}_{j} \, dV \\ M_{ij} &= '
                  r'\int \sigma \mathbf{N}_{i} \cdot \mathbf{N}_{j} \, dV'
                  + (r' \\ C_{ij} &= \int \sigma \left( \mathbf{v} \times \nabla \times \mathbf{N}_{j} \right) \cdot '
                     r'\mathbf{N}_{i} \, dV' if moving else '')),
        symbols=((r'\mathbf{N}_{i}', 'edge shape function i: a small vector field along its mesh edge (or face)'),
                 ('K_{ij}', 'the stiffness of the magnetic field between unknowns i and j'),
                 ('M_{ij}', 'the conductivity mass: how the eddy currents of a change of A couple i and j'))
        + (((r'C_{ij}', 'the motion term: currents driven by moving through the field'),) if moving else ()))
    steps = [assemble]
    if conductors:
        steps.append(conductor_potential_step(conductors, back_end, labels['conductors']))
    reuse = saturating and _kept_factor_reuse(settings_values, context)
    nonlinear_text = (' Saturating or hysteretic materials make each step a Newton iteration: every round '
                      'linearises H(B) at the latest field, '
                      + ('solves the new matrix iteratively on the factor kept from an earlier round (factorising it '
                         'only when that does not converge)' if reuse else 'factorises the new matrix')
                      + ' and solves for a correction, with a line search, until the change of B is small.'
                      if saturating else
                      ' All materials are linear, so the matrix stays the same for every step of one length.')
    if _enabled(context.physics_spec, EXTERNAL_CIRCUIT_FEATURE):
        nonlinear_text += (' The external circuit is solved with every field solve (its devices through their '
                           'impedance on the factor); its source corners and switching events split a step into '
                           'shorter ones, each restarting by backward Euler'
                           + (', and the local error sizes the steps up to the time step.'
                              if settings_values.get(ADAPTIVE_TIME_STEP_SETTING) else '.'))
    steps.append(MethodStep(
        'time_steps', f'Step the field in time ({scheme}' + (', Newton)' if saturating else ')'),
        f'Each time step of {time_step:g} s solves for the potential at its end, with the eddy currents from the '
        'change of A over the step' + (' (BDF2 also uses the step before; the first step is backward Euler).'
                                       if bdf2 else '.') + nonlinear_text,
        terms=(('bdf2',) if bdf2 else ('implicit_euler',)) + (('newton',) if saturating else ()),
        creates=tuple(labels['nonlinear']),
        work=(((_NEWTON_ITEM, _TANGENT_ITEM) + ((_JA_ITEM,) if _hysteretic(context) else ())) if saturating else ()),
        equation=(r'\mathbf{K}\left( \mathbf{a}_{n+1} \right) + \frac{c_{0}}{\Delta t} \mathbf{M} \mathbf{a}_{n+1}'
                  + (r' - \mathbf{C} \mathbf{a}_{n+1}' if moving else '')
                  + r' = \mathbf{f}_{n+1} + \frac{1}{\Delta t} \mathbf{M} \left( c_{1} \mathbf{a}_{n} + c_{2} '
                    r'\mathbf{a}_{n-1} \right)'),
        symbols=((r'\mathbf{a}_{n}', 'the edge values of A after step n'),
                 (r'\Delta t', 'the time step'),
                 ('c_{0}', 'scheme weight of the new step: 1 for backward Euler, 3/2 for BDF2 at equal steps'),
                 ('c_{1}', 'weight of the last step: 1 for backward Euler, 2 for BDF2 at equal steps'),
                 ('c_{2}', 'weight of the step before: 0 for backward Euler, -1/2 for BDF2 at equal steps'),
                 (r'\mathbf{f}_{n+1}', 'the coil, face, conductor, external-field and magnet sources at the end '
                                        'of the step'),
                 (r'\mathbf{K}\left( \mathbf{a} \right)', 'the magnetic part, H(B) of every element'
                  + ('; nonlinear in saturating and hysteretic materials' if saturating else '')))))
    if reuse:
        factorised = 'when a Newton iteration cannot reuse the kept factor (about once per step)'
    elif saturating:
        factorised = 'at every Newton iteration'
    else:
        factorised = 'once per step length' + (' (twice: the backward-Euler first step and BDF2)' if bdf2 else '')
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=not moving, factorised=factorised,
        solution='One solve gives the potential on every edge at the end of the step' + (
            ' (a Newton correction while the materials saturate).' if saturating else '.'),
        factor=tuple(labels['factor']), solve=tuple(labels['solve']))
    steps += [factorise, solved]
    core_loss = bool(_enabled(context.physics_spec, CORE_LOSS_FEATURE))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh and close the energy balance',
        'B, H, the current density, the losses and the Lorentz force density become element fields; the coil and '
        'conductor currents, voltages and flux linkages, the force and torque totals'
        + (', the drag power of the moving conductors' if moving else '')
        + ' and the energy balance (input = stored + losses + numerical dissipation) are summed after every step'
        + ('; the core-loss windows take the element-mean B of the core elements' if core_loss else '') + '.',
        creates=tuple(labels['fields']),
        work=(_STEP_ITEM,) + ((_CORE_LOSS_STEP_ITEM, _CORE_LOSS_CLOSE_ITEM) if core_loss else ()),
        equation=(r'\mathbf{J} = \mathbf{J}_{c} - \sigma \frac{\partial \mathbf{A}}{\partial t}' + applied + motion
                  + r', \quad p = \frac{\left| \mathbf{J}_{e} \right|^{2}}{\sigma}, \quad \mathbf{f} = \mathbf{J} '
                    r'\times \mathbf{B}'),
        symbols=((r'\mathbf{J}', 'total current density: coils, eddy currents and solid conductors'),
                 (r'\mathbf{J}_{e}', 'the induced (eddy and conductor) part of J'),
                 ('p', 'ohmic loss per volume: the heat a coupled heat physics receives (with the hysteresis work)'),
                 (r'\mathbf{f}', 'Lorentz force density: what a coupled solid_mechanics_3d receives'))))
    set_up = (f'The build assembles the edge-element matrices of the {int(dofs):,} unknowns once'
              + (' and solves the terminal potential of each solid conductor' if conductors else '')
              + '; the factorisation follows at the first time step.' + exterior_solve_text(context.physics_spec))
    symbols = ((r'\mathbf{A}', 'magnetic vector potential (on the mesh edges)'),
               (r'\mathbf{H}\left( \mathbf{B} \right)', 'magnetic field from the flux density: linear, a saturation '
                                                       'curve or the Jiles-Atherton hysteresis model'),
               (r'\mathbf{B}', 'magnetic flux density'),
               (r'\sigma', 'electrical conductivity'),
               (r'\alpha', 'small gauge term that fixes A in insulators (setting gauge_regularization)'),
               (r'\mathbf{J}_{c}', 'current density of the stranded coils'),
               (r'\nu', 'reluctivity: 1 / permeability (its tangent while saturating)'))
    if conductors:
        symbols += (('V_{k}', 'terminal voltage of solid conductor k (an unknown when its current is set)'),
                    (r'\phi_{0, k}', 'terminal potential of conductor k (1 on its plus face, 0 on its minus face)'))
    if moving:
        symbols += ((r'\mathbf{v}', 'velocity of a moving conductor (a rigid translation or rotation)'),)
    return SolveMethod(tuple(steps), set_up=set_up,
                       equation=(r'\nabla \times \mathbf{H}\left( \mathbf{B} \right) + \sigma \frac{\partial '
                                 r'\mathbf{A}}{\partial t} + \alpha \mathbf{A} &= \mathbf{J}_{c}' + applied + motion
                                 + r' \\ \mathbf{B} &= \nabla \times \mathbf{A}'),
                       symbols=symbols)


def _port_counts(physics_spec) -> tuple:
    """(external-circuit ports: enabled coils / solid conductors with drive 'circuit', enabled coils with drive
    'voltage')."""
    voltage = sum(1 for feature in _enabled(physics_spec, 'coil')
                  if isinstance(feature.params, dict) and feature.params.get('drive') == 'voltage')
    return circuit_port_count(physics_spec, _DEVICE_FEATURES), voltage


_CORE_LOSS_STEP_ITEM = 'core-loss windows: projections and rate sums of the core elements'
_CORE_LOSS_CLOSE_ITEM = 'core-loss window closes: trajectory diameters and densities'


def _core_loss_regions(context, mesh, time_step) -> list:
    """[(elements, window closes per step)] of the enabled core_loss features (elements: the share the materials on
    their objects paint, an upper bound; closes: time_step / period, at most 1, 1 for a period that is no plain
    number)."""
    out = []
    for feature in _enabled(context.physics_spec, CORE_LOSS_FEATURE):
        params = feature.params if isinstance(feature.params, dict) else {}
        period = plain_number(params.get('period', 0.02), context.parameters)
        closes = 1.0 if period is None or not period > 0.0 else min(1.0, float(time_step) / period)
        out.append((feature_painted_elements(context.spec, mesh, feature), closes))
    return out


def _core_loss_time_items(context, mesh, time_step, samples=None) -> list:
    """Per step: the window accumulation over the core elements (core_loss.window_operations) and its share of the
    window closes; [] without core_loss. samples: a periodic study's number of samples fed, time_step apart, instead of
    per step."""
    regions = _core_loss_regions(context, mesh, time_step)
    if not regions:
        return []
    step_flops, step_bytes, close_bytes = window_operations(3)
    elements = sum(count for count, _ in regions)
    closes = sum(count * rate for count, rate in regions)
    calls = sum(rate for _, rate in regions)
    unit, count, per_step = ('step', 1.0, True) if samples is None else ('sample', float(samples), False)
    return [te.TimeItem(_CORE_LOSS_STEP_ITEM, unit, count, 'exact',
                        (te.DenseFlops(step_flops * elements, host=True), te.HostStream(step_bytes * elements),
                         numpy_calls(CORE_LOSS_STEP_CALLS)), per_step=per_step),
            te.TimeItem(_CORE_LOSS_CLOSE_ITEM, unit, count, 'exact',
                        (te.HostStream(close_bytes * closes), numpy_calls(CORE_LOSS_CLOSE_CALLS * calls)),
                        per_step=per_step)]


def _memory_estimate(settings_values, mesh, context):
    """Host: the pattern (indices) and its float64 data arrays, the factor (real SuperLU at its counted
    fill, an LU anyway; MUMPS / PARDISO scaled, LDL^T or with moving conductors LU; cuDSS: harmonic_direct items
    at 8 B on the 3D fill law, LU with moving conductors), one assembly chunk of element blocks, A and its history,
    the element results, materials and loss window, the motion term, the saturating elements' rule-point tangents and
    the Jiles-Atherton state when a material saturates / is hysteretic (and the Krylov vectors of the tangents'
    kept-factor re-solves: circuit.kept_factor_krylov_item), the conductors' vectors, the cached port
    responses of the external circuit (core.circuit.response_cache_bytes: one operator, OPERATOR_CACHE_SIZE for a
    linear model on a host back end, beside a sliding interface one per kept rotor position and, BDF2, per restart
    there: an upper figure) and of the voltage-driven coils; a linear model beside a circuit on a host back
    end keeps OPERATOR_CACHE_SIZE c0 / dt operators (constant matrix + factor; the solver's _caches_operators, an
    upper figure: a fixed dt without landings fills one; beside a dynamic moving conductor just the current one, port
    responses alike); the periodic tie map and the reduced operator beside a
    periodic / sector condition (the factor counted on all dofs: an upper figure); the external-field lifts and, beside
    infinite elements, their inner lifts, loads and the layer gauge; a BEM exterior's fill in the further cached
    factors (its block and the first fill are items of the feature); the thin layers / impedance boundaries
    (_surface_memory_items); the laminated cores' / litz windings' branch states and element data
    (homogenization_memory_items at the region rule: 1 point per element linear, 4 quadratic); the core-loss windows
    and a step's temporaries (core_loss.window_bytes per core element); device: the float32 element state
    (uncalibrated). The unknowns include the bordered conductor rows. Its solve method:
    _transient_method. A periodic_steady_state study: _periodic_memory_estimate from the build's items on."""
    from .solver_transient_fem3d import ASSEMBLY_CHUNK, OPERATOR_CACHE_SIZE   # lazy: the solver imports cupy
    order = element_order(settings_values)
    rows = bordered_conductor_rows(context.physics_spec)
    dofs = _unknowns(mesh, settings_values)
    unknowns = dofs + rows
    elements = int(mesh.n_elements)
    entries = int(round(_ROW_ENTRIES[order] * unknowns))
    local = _LOCAL_DOFS[order]
    moving = bool(_enabled(context.physics_spec, 'moving_conductor'))
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (float64, 3D curl-curl counted fill)',
                                          mesh_factor_entries(mesh, order, unknowns, element='nedelec',
                                                              periodic=closed_axes(context.physics_spec, 3)), unknowns,
                                          entries, value_bytes=FLOAT64_BYTES, symmetric=not moving)
    # a BEM exterior's own items (bem_exterior._memory) hold its block and the fill of one factor; this in each other
    trace_dofs = exterior_trace_dofs(mesh, context, order)
    exterior_fill = int(_EXTERIOR_FILL_BYTES * trace_dofs ** 2)
    ports, voltage_coils = _port_counts(context.physics_spec)
    spinning = any(_dynamic_moving(feature) for feature in _enabled(context.physics_spec, 'moving_conductor'))
    operators = (OPERATOR_CACHE_SIZE if ports and not _saturates(context) and not linear_solver_cudss(context.solvers)
                 and not spinning else 1)   # the solver's _caches_operators (a new speed, a new operator: none kept)
    sliding, positions, cache_positions = sliding_positions(context.physics_spec, context)
    if sliding is not None and not spinning:   # one operator per distinct rotor position (+ the first step's)
        operators = (positions + 1 if cache_positions and not _saturates(context)
                     and not linear_solver_cudss(context.solvers) else 1)
        # a standing rotor: sub-steps of several dt; a dynamic one: restarts at any of a few positions between its stops
        if operators > 1 and ports and (_dynamic_sliding(sliding) or not whole_circuit_steps(sliding)):
            operators = max(operators, OPERATOR_CACHE_SIZE)
    if operators > 1:   # the further cached factors and their constant (data, bordered matrix) pairs
        factor_items += ((f'{operators - 1} further cached operators: factors and constant matrices (host float64; '
                          + ('one per distinct position of the sliding interface, an upper figure for a sector)'
                             if sliding is not None else 'the adaptive ladder and landings)'),
                          (operators - 1) * (sum(size for _, size in factor_items) + exterior_fill
                                             + FLOAT64_CSR_ENTRY_BYTES * entries + FLOAT64_BYTES * entries)),)
    built_items = (('operator pattern and its float64 data arrays (host)',
                    FLOAT64_CSR_ENTRY_BYTES * entries + _CSR_DATA * FLOAT64_BYTES * entries),
                   ('element blocks of one assembly chunk (float64 curl and mass stacks)',
                    2 * FLOAT64_BYTES * local * local * min(elements, ASSEMBLY_CHUNK)),
                   ('Nedelec dof maps, A, its history, rate and loads (host)',
                    INT64_BYTES * (local + 6) * elements + 8 * FLOAT64_BYTES * dofs),
                   ('element results, mean H, Lorentz density, materials and loss window (host float64)',
                    (_N_FIELDS + 19) * FLOAT64_BYTES * elements))
    externals = len(_enabled(context.physics_spec, 'external_field'))
    if externals:   # lift, stiffness and mass coupling per field; the temporary full K + M_alpha and its held rows
        built_items += (('external-field lifts, their couplings and the full stiffness matrix (host float64)',
                         3 * externals * FLOAT64_BYTES * dofs + FLOAT64_CSR_ENTRY_BYTES * entries),)
        if has_infinite_elements(context.physics_spec):   # inner lift, load and background per field, the layer
            built_items += (   # lift and its update, the layer's gauge matrix (all window entries: an upper figure)
                ('external-field inner lifts and layer loads beside the infinite elements (host float64)',
                 (3 * externals + 2) * FLOAT64_BYTES * dofs),
                ('infinite-element layer gauge matrix (float64 CSR, an upper figure)',
                 FLOAT64_CSR_ENTRY_BYTES * entries))
    # union-find classes, P (one entry per dof; quadratic: a second one in part of the cut faces' rows, not counted),
    # P^T K P
    if _enabled(context.physics_spec, PERIODIC_FEATURE):
        built_items += (('periodic tie map: classes, P and the reduced operator with its slot map (host)',
                         TIE_INDEX_ARRAYS * INT64_BYTES * dofs + FLOAT64_CSR_ENTRY_BYTES * dofs
                         + (FLOAT64_CSR_ENTRY_BYTES + INT64_BYTES) * entries),)
    if sliding is not None:   # per kept position: P (column, sign per dof) and the P^T K P slot map; the surface split
        # (quadratic: a second entry of P only for faces whose node order the turn changes, the few at the numbering's
        # wrap on a polar mesh; coupling 'interpolated', linear: ~5 further entries per surface edge and the wider rows
        # of P^T K P there, a surface's share of the volume's: not counted; quadratic: 20 .. 40 entries per surface dof,
        # P^T K P by sparse products without a slot map (counted all the same: above P and its pattern) and an item)
        kept = positions if cache_positions else 1
        built_items += (('sliding interface: the tie reduction per kept rotor position (P and its P^T K P slot map, '
                         'host) and the surface copies (an upper figure)',
                         kept * ((INT64_BYTES + FLOAT64_BYTES) * dofs + 3 * INT64_BYTES * entries)
                         + TIE_INDEX_ARRAYS * INT64_BYTES * dofs),)
        if order == 2 and isinstance(sliding.params, dict) and sliding.params.get('coupling') == 'interpolated':
            built_items += (('sliding interface: the wider operator rows of the quadratic interpolated ties (host, a '
                             'guess of the surface faces)',
                             int(operators * _SLIDE_ROW_BYTES * 2.0 * elements ** (2.0 / 3.0))),)
    built_items += _surface_memory_items(context, mesh, order)
    built_items += homogenization_memory_items(context, mesh, _REGION_POINTS[order], three_d=True)
    core_elements = sum(count for count, _ in _core_loss_regions(context, mesh, settings_values['time_step']))
    if core_elements:   # the windows (kept) and the per-step / close temporaries, the weights and B stacks (7 x 8 B)
        kept, transient = window_bytes(3)
        built_items += (('core-loss windows of the core elements and their step temporaries (host float64)',
                         int((kept + transient + 7 * FLOAT64_BYTES) * core_elements)),)
    if any(context.material_sets(name) for name in REMANENCE_3D_ARRAYS):
        built_items += (('magnet remanence nu B_r and its load (host float64)',
                         3 * FLOAT64_BYTES * elements + FLOAT64_BYTES * dofs),)
    if settings_values.get(DISPLACEMENT_SETTING):
        built_items += (('displacement current: permittivity pattern data and matrix, rate state (host float64)',
                         (FLOAT64_BYTES + FLOAT64_CSR_ENTRY_BYTES) * entries
                         + _PERMITTIVITY_ELEMENT_VALUES * FLOAT64_BYTES * elements
                         + (_RATE_VECTORS + externals) * FLOAT64_BYTES * dofs),)
    analyses = _enabled(context.physics_spec, 'harmonic_analysis')
    if analyses:   # the element field's sums and windows plus the three harmonic fields and the last sample
        params = analyses[0].params if isinstance(analyses[0].params, dict) else {}
        orders = count_value(params.get('n_harmonics'), context.parameters, 5) + 1
        built_items += (('harmonic analysis of the element field (complex128 window sums, host)',
                         _HARMONIC_WINDOWS * orders * 16 * elements + 4 * FLOAT64_BYTES * elements),)
    if moving:   # the motion term's pattern data and full copy
        built_items += (('motion term data and its full matrix (host float64)',
                         2 * FLOAT64_BYTES * entries + FLOAT64_CSR_ENTRY_BYTES * entries),)
        if any(isinstance(feature.params, dict) and feature.params.get('stabilization') == 'streamline'
               for feature in _enabled(context.physics_spec, 'moving_conductor')):   # the same for the streamline term
            built_items += (('streamline term data and its full matrix (host float64)',
                             2 * FLOAT64_BYTES * entries + FLOAT64_CSR_ENTRY_BYTES * entries),)
        if spinning:
            built_items += (('per-region motion term at unit speed (host float64 pattern data)',
                             FLOAT64_BYTES * entries),)
    if is_periodic_study(context.spec):
        return _periodic_memory_estimate(settings_values, mesh, context, dofs, entries, built_items, voltage_coils)
    nonlinear_items = ()
    if _saturates(context):   # all elements counted (an upper figure)
        nonlinear_items += (('rule-point tangents of the saturating elements (host float64)',
                             _TANGENT_POINT_VALUES * _RULE_POINTS[order] * FLOAT64_BYTES * elements),)
    if _magnets(context):   # law rows per rule point and the evaluation temporaries, all elements counted
        nonlinear_items += (('nonlinear magnet law and evaluations (host float64)',
                             _MAGNET_POINT_VALUES * _RULE_POINTS[order] * FLOAT64_BYTES * elements),)
    if _hysteretic(context):   # all elements counted (an upper figure)
        vector = settings_values.get('hysteresis_model') == 'vector'
        per_row = _JA_ARRAYS * 3 + (_JA_VECTOR_ARRAYS * 9 if vector else 0)
        label = 'Jiles-Atherton state and evaluation (host float64' + (', vector model)' if vector else ')')
        nonlinear_items += ((label,
                             per_row * _JA_ROWS[order] * FLOAT64_BYTES * elements),)
    if ports:   # core.circuit.FieldCircuit: one cached response per port and operator (real factor solves)
        if sliding is not None and operators > 1 and settings_values.get('time_scheme') == 'bdf2':
            responses = max(2 * positions, OPERATOR_CACHE_SIZE)   # the step's and the restart's c0 / dt per position
        else:
            responses = operators
        nonlinear_items += (('external-circuit port responses (host float64)',
                             int(response_cache_bytes(unknowns + voltage_coils, ports, FLOAT64_BYTES,
                                                      entries=responses))),)
    if voltage_coils:   # the responses and their columns while built (circuit_solve's Schur complement)
        nonlinear_items += (('voltage-coil port responses (host float64)',
                             2 * voltage_coils * FLOAT64_BYTES * unknowns),)
    if _kept_factor_reuse(settings_values, context):   # the Newton tangents' re-solves: CG, GMRES with the motion LU
        # or the indefinite rows of a BEM exterior
        nonlinear_items += (kept_factor_krylov_item(unknowns + trace_dofs,
                                                    positive_definite=not (moving or trace_dofs)),)
    conductors = len(_enabled(context.physics_spec, 'solid_conductor'))
    conductor_items = ()
    if conductors:   # phi0, g, c per conductor, the gradient matrix and the bordered copy of the free block
        conductor_items = (('solid-conductor potentials, couplings and the bordered matrix (host)',
                            3 * conductors * FLOAT64_BYTES * dofs + 2 * FLOAT64_CSR_ENTRY_BYTES * entries),)
    cudss = cudss_ldlt_items(context, unknowns, entries, _OPERATOR_PROPERTY_NAMES, value_bytes=FLOAT64_BYTES,
                             dimensions=3, symmetric=not moving)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    method = _transient_method(
        settings_values, context, dofs, rows,
        {'assembled': [label for label, _ in built_items], 'nonlinear': [label for label, _ in nonlinear_items],
         'conductors': [label for label, _ in conductor_items],
         'factor': [label for label, _ in factor_items] + cudss.pop('factor'), 'solve': cudss.pop('solve'),
         'fields': [label for label, _ in fields]},
        moving, _saturates(context), conductors)
    return MemoryEstimate.from_items(fields, host_items=factor_items + built_items + nonlinear_items + conductor_items,
                                     methods=(method,), **cudss)


def _periodic_memory_estimate(settings_values, mesh, context, dofs, entries, built_items, voltage_coils):
    """_memory_estimate of a periodic_steady_state study (harmonic balance, periodic_fem3d): the build's items, one
    complex factor per kept order (they dominate; on cuDSS each on the device with its index maps) and the harmonic
    balance's working arrays (definition_periodic3d), the solid conductors' vectors. The dofs are counted without the
    reduction by periodic ties (an upper figure)."""
    from ...model.schema import solver_backend
    from ...solvers.sparse_direct import expected_back_end
    order = element_order(settings_values)
    elements = int(mesh.n_elements)
    counts = kept_order_count(context, _drive_waveforms(context, context.physics_spec))
    copies = counts[0]
    factor_items = tuple(
        (f'{label} x {copies} harmonic orders', copies * size) for label, size in host_ldlt_factor_items(
            context, 'SuperLU L + U factors (complex128, 3D curl-curl counted fill)',
            mesh_factor_entries(mesh, order, dofs, element='nedelec', periodic=closed_axes(context.physics_spec, 3)),
            dofs, entries, value_bytes=COMPLEX128_BYTES,
            symmetric=True))
    saturating = _saturates(context)
    nonlinear, laws = _periodic_law_counts(mesh, context, order)
    conductors = len(_enabled(context.physics_spec, 'solid_conductor'))
    bordered = bordered_conductor_rows(context.physics_spec)
    tied = bool(_enabled(context.physics_spec, PERIODIC_FEATURE))
    circuit = periodic_circuit_counts(context, _port_counts(context.physics_spec)[0])
    opened = PeriodicOpenCounts(
        exterior_trace_dofs(mesh, context, order),
        bool(_enabled(context.physics_spec, 'external_field')) and has_infinite_elements(context.physics_spec),
        sum(count for count, _ in _core_loss_regions(context, mesh, settings_values['time_step'])))
    share = 0.0 if not factor_items else 1.0 if linear_host_direct_at(context, dofs) is None else 0.5
    working, nonlinear_items = periodic_memory_items_3d(
        counts, dofs, entries, elements, nonlinear, _periodic_tangent_points(order), _LOCAL_DOFS[order], voltage_coils,
        bool(_enabled(context.physics_spec, 'harmonic_analysis')), bordered, tied, circuit, laws, opened, share)
    conductor_items = ()
    if conductors:   # phi0, g, c per conductor, the couplings once more as a block and restricted, the gradient matrix
        conductor_items = (('solid-conductor potentials and couplings (host)',
                            5 * conductors * FLOAT64_BYTES * dofs + FLOAT64_CSR_ENTRY_BYTES * entries),)
    cudss = cudss_ldlt_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES, value_bytes=COMPLEX128_BYTES,
                             dimensions=3, symmetric=True)
    for group in ('run_items', 'external_items'):   # every order keeps its own factor, operator copy and buffers
        cudss[group] = [(label, copies * size) for label, size in cudss[group]]
    if opened.exterior_dofs and cudss['external_items']:
        add_exterior_cudss_items(context, cudss, copies, opened.exterior_dofs)
    fields = ((f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements),)
    linear = context.solvers.get('linear')
    back_end = ('scipy_splu' if linear is None else
                expected_back_end(linear.values, solver_backend(context.spec),
                                  n_unknowns=int(dofs)))
    method = periodic_method_3d(
        context, back_end, counts, dofs, voltage_coils, saturating,
        {'assembled': [label for label, _ in built_items], 'conductors': [label for label, _ in conductor_items],
         'factor': [label for label, _ in factor_items] + cudss.pop('factor'), 'solve': cudss.pop('solve'),
         'working': [label for label, _ in working], 'nonlinear': [label for label, _ in nonlinear_items],
         'fields': [label for label, _ in fields]}, conductors, bordered, tied, circuit, laws, opened)
    return MemoryEstimate.from_items(fields, methods=(method,), **cudss,
                                     host_items=factor_items + built_items + conductor_items + working
                                     + nonlinear_items)


def _periodic_tangent_points(order) -> int:
    """Stored tangent points per saturating element of the harmonic balance (degree 1: the rule summed into one)."""
    return 1 if order == 1 else _RULE_POINTS[order]


def _periodic_law_counts(mesh, context, order) -> tuple:
    """(nonlinear elements, PeriodicLawCounts of the hysteretic ones and the nonlinear magnets) of a
    periodic_steady_state study."""
    def count(chosen) -> float:
        return float(mesh.n_elements) * painted_fraction(mesh, possible_material_names(context.spec, chosen))

    def magnet(properties) -> bool:
        return properties.get(MAGNET_PARAMS[0].name) not in (None, 0, 0.0)

    if not _saturates(context):
        return 0.0, PeriodicLawCounts()
    hysteretic = count(sets_ja) if _hysteretic(context) else 0.0
    magnets = count(magnet) if _magnets(context) else 0.0
    return (count(lambda properties: _nonlinear_material(properties) or magnet(properties)),
            PeriodicLawCounts(hysteretic, _JA_ROWS[order] * hysteretic, _RULE_POINTS[order] * magnets))


def _periodic_time_estimate(settings_values, mesh, context):
    """_time_estimate of a periodic_steady_state study: definition_periodic3d.periodic_time_estimate_3d and the
    core-loss windows' whole periods."""
    order = element_order(settings_values)
    elements, points, local = float(mesh.n_elements), _RULE_POINTS[order], _LOCAL_DOFS[order]
    unknowns = float(free_unknowns(mesh, settings_values, context))
    nonlinear, laws = _periodic_law_counts(mesh, context, order)
    law_bytes = ((_PRODUCT_BYTES * (9 * local + 9) + _FIELD_BYTES_PER_POINT + _LAW_BYTES_PER_POINT) * points
                 + _FIELD_BYTES_PER_ELEMENT)
    step_bytes = ((_STEP_BYTES_PER_POINT + 18.0 * local * FLOAT64_BYTES) * elements * points
                  + _STEP_BYTES_PER_ELEMENT * elements)
    circuit_ports, voltage_coils = _port_counts(context.physics_spec)
    waveforms = _drive_waveforms(context, context.physics_spec)
    counts = kept_order_count(context, waveforms)
    estimate = periodic_time_estimate_3d(context, counts, unknowns, _ROW_ENTRIES[order] * unknowns, nonlinear,
                                         _periodic_tangent_points(order), local, law_bytes,
                                         voltage_coils, step_bytes,
                                         len(_enabled(context.physics_spec, 'solid_conductor')),
                                         bool(_enabled(context.physics_spec, PERIODIC_FEATURE)),
                                         periodic_circuit_counts(context, circuit_ports), laws,
                                         exterior_trace_dofs(mesh, context, order))
    if not _enabled(context.physics_spec, CORE_LOSS_FEATURE):
        return estimate
    samples, spacing = core_loss_steps(context, waveforms, counts)
    return te.combine((estimate, te.TimeEstimate(tuple(_core_loss_time_items(context, mesh, spacing, samples)))))


def _time_estimate(settings_values, mesh, context):
    """Per time step (dt_limit = time_step; with an external circuit the steps at time_step plus the item 'external
    circuit sub-steps' of its breakpoint landings and adaptive steps, each priced as one step:
    circuit_feature.circuit_substep_item; beside a turning sliding rotor every step is a whole time_step: no such
    item): the 'linear' solves (saturating or hysteretic: a guess of
    NEWTON_ITERATIONS_GUESS, each a new operator, plus one per circuit port; off cuDSS about one factorisation per
    step and Krylov re-solves on the kept factor: circuit.kept_factor_newton_work; linear: one solve on the kept factor,
    factorised once per c0 / dt: twice per run with BDF2; a dynamic moving conductor: a factorisation and the port
    responses per trial speed), the Newton passes over the nonlinear elements, their
    Jiles-Atherton rows, the post-processing of the accepted step (the constants above) and the surface terms
    (_surface_time_items; their dof split and blocks at the build: definition_ac3d.nedelec_build_time) and the
    laminated cores' / litz windings' auxiliary states (homogenization_time_items: the step context and the commit)
    and the core-loss windows (_core_loss_time_items). A BEM exterior: its dense products and solves per step and
    n^3 / 3 flops of its fill per further factorisation (its build and the first fill: nedelec_build_time). A
    periodic_steady_state study: _periodic_time_estimate."""
    if is_periodic_study(context.spec):
        return _periodic_time_estimate(settings_values, mesh, context)
    order = element_order(settings_values)
    elements, points, local = float(mesh.n_elements), _RULE_POINTS[order], _LOCAL_DOFS[order]
    unknowns = float(free_unknowns(mesh, settings_values, context) + bordered_conductor_rows(context.physics_spec))
    saturating = _saturates(context)
    moving = bool(_enabled(context.physics_spec, 'moving_conductor'))
    ports = sum(_port_counts(context.physics_spec))
    sliding, positions, cache_positions = sliding_positions(context.physics_spec, context)
    turning = _dynamic_sliding(sliding)
    spinning = any(_dynamic_moving(feature) for feature in _enabled(context.physics_spec, 'moving_conductor'))
    # field solves per step: a dynamic rotor's motion loop tries MOTION_ITERATIONS_GUESS positions / speeds, each one
    # attempt (a Newton loop when saturating); a dynamic moving conductor's operator changes with every trial speed
    trials = float(MOTION_ITERATIONS_GUESS) if (turning or spinning) else 1.0
    iterations = trials * (float(NEWTON_ITERATIONS_GUESS) if saturating else 1.0)
    guessed = saturating or turning or spinning
    bdf2 = settings_values.get('time_scheme') == 'bdf2'
    on_cudss = linear_solver_cudss(context.solvers)
    host = {} if on_cudss else {'backend': 'cpu'}
    factorizations = iterations if (saturating or spinning) else (2.0 if bdf2 else 1.0)
    per_step = saturating or spinning
    if sliding is not None and not saturating:   # one factor per rotor position: kept (a run's first pass) or per step
        kept = cache_positions and not on_cudss and not spinning
        factorizations, per_step = (float(positions + 1), False) if kept else (trials, True)
    solves = iterations * (1.0 + ports) if (saturating or spinning) else trials   # (port responses per new operator)
    if sliding is not None and not saturating and not spinning:   # a new position each step: its voltage-coil
        circuit_ports, voltage_coils = _port_counts(context.physics_spec)   # responses, the circuit's unless kept
        solves *= 1.0 + voltage_coils + (circuit_ports if per_step else 0)
    reuse_items = []
    if _kept_factor_reuse(settings_values, context):   # about one factorisation per step, Krylov re-solves
        work = kept_factor_newton_work(iterations, 1.0 + ports)
        solves = work['solves']
        if not spinning:   # a dynamic moving conductor's motion term changes with each trial speed: factorised
            factorizations = work['factorizations']
        reuse_items.append(te.TimeItem(
            'CG products and vectors of the kept-factor re-solves', 'iteration', work['products'], 'guess',
            (te.HostStream(FLOAT64_CSR_ENTRY_BYTES * _ROW_ENTRIES[order] * unknowns
                           + _CG_VECTOR_PASSES * FLOAT64_BYTES * unknowns),
             numpy_calls(_CG_NUMPY_CALLS)), per_step=True))
    linear = context.solver_work('linear', unknowns=unknowns, nnz=_ROW_ENTRIES[order] * unknowns, value_bytes=8,
                                 dimensions=3, solves=solves,
                                 solves_kind='guess' if guessed else 'exact', per_step=True,
                                 factorizations=factorizations,
                                 factorizations_kind='guess' if guessed else 'exact',
                                 factorizations_per_step=per_step, **host)
    time_step = float(settings_values['time_step'])
    matrix_bytes = FLOAT64_CSR_ENTRY_BYTES * _ROW_ENTRIES[order] * unknowns
    element_points = elements * points
    items = [te.TimeItem(
        _STEP_ITEM, 'step', 1.0, 'exact',
        (te.DenseFlops((18.0 * local + _STEP_FLOPS_PER_POINT) * element_points, host=True),
         te.HostStream(_STEP_BYTES_PER_POINT * element_points + _STEP_BYTES_PER_ELEMENT * elements
                       + _STEP_MATRIX_PRODUCTS * matrix_bytes + _STEP_BYTES_PER_DOF * unknowns),
         numpy_calls(_STEP_NUMPY_CALLS), te.Transfer(_N_FIELDS * FLOAT32_BYTES * elements)), per_step=True)]
    items += reuse_items
    trace_dofs = exterior_trace_dofs(mesh, context, order)   # rows of a BEM exterior's dense block
    if trace_dofs:   # the block's products (the step's energy; Newton: residual, tangent, search direction and, on the
        # kept factor, the re-solves' with its CSR copy) and its fill in the forward and backward solves
        block = trace_dofs ** 2
        block_bytes = FLOAT64_BYTES * block * (1.0 + (3.0 * iterations if saturating else 0.0))
        if reuse_items:
            block_bytes += FLOAT64_CSR_ENTRY_BYTES * block * work['products']
        items.append(te.TimeItem('BEM exterior: dense block products and its part of the solves', 'step', 1.0, 'guess',
                                 (te.HostStream(block_bytes + 2.0 * _EXTERIOR_FILL_BYTES * block * solves),
                                  numpy_calls(12.0 * iterations)), per_step=True))
        further = factorizations if per_step else factorizations - 1.0
        if further > 0.0:
            items.append(te.TimeItem('BEM exterior block in the factorisation', 'factorisation', further, 'guess',
                                     (te.DenseFlops(trace_dofs ** 3 / 3.0, host=not on_cudss),), per_step=per_step))
    items += _surface_time_items(context, mesh, order)
    items += homogenization_time_items(context, mesh, _REGION_POINTS[order], 1.0, 'exact', three_d=True)
    items += _core_loss_time_items(context, mesh, time_step)
    if settings_values.get(DISPLACEMENT_SETTING):   # (the s^2 M_eps data rides on the constant operator's sum)
        conducting = elements * painted_fraction(mesh, possible_material_names(context.spec, _conducting_material))
        items += [te.TimeItem('displacement current mass assembly', 'build', 1.0, 'exact',
                              (te.DenseFlops(12.0 * points * local * local * conducting, host=True),
                               te.HostStream(2.0 * FLOAT64_BYTES * local * local * conducting + 2.0 * matrix_bytes),
                               numpy_calls(_DISPLACEMENT_NUMPY_CALLS))),
                  te.TimeItem('displacement current: rate history, load, electric energy and J means', 'step', 1.0,
                              'exact',
                              (te.DenseFlops(6.0 * local * points * conducting, host=True),
                               te.HostStream(_DISPLACEMENT_STEP_PRODUCTS * matrix_bytes
                                             + _DISPLACEMENT_BYTES_PER_DOF * unknowns
                                             + _DISPLACEMENT_BYTES_PER_POINT * points * conducting),
                               numpy_calls(_DISPLACEMENT_NUMPY_CALLS)), per_step=True)]
    if saturating:
        newton = dict(per_step=True, counter=('solvers', context.name, 'counters', 'newton_iterations'))
        nonlinear = elements * painted_fraction(mesh, possible_material_names(context.spec, _nonlinear_material))
        # per iteration the tangent pass and the accepted line-search trial, per step one more pass at convergence
        passes = 2.0 + 1.0 / iterations
        field_bytes = (_PRODUCT_BYTES * 6 * local + _FIELD_BYTES_PER_POINT) * points + _FIELD_BYTES_PER_ELEMENT
        law_bytes = (_PRODUCT_BYTES * (3 * local + 9) + _LAW_BYTES_PER_POINT) * points
        items += [
            te.TimeItem(_NEWTON_ITEM, 'iteration', iterations, 'guess',
                        (te.HostStream(((passes + 1.0) * field_bytes + passes * law_bytes) * nonlinear
                                       + _NEWTON_MATRIX_PRODUCTS * matrix_bytes + _NEWTON_BYTES_PER_DOF * unknowns),
                         numpy_calls(_NEWTON_NUMPY_CALLS)), **newton),
            te.TimeItem(_TANGENT_ITEM, 'iteration', iterations, 'guess',
                        (te.HostStream((_TANGENT_BYTES_PER_POINT * points + _TANGENT_BYTES_PER_ENTRY * local * local
                                        + _FIELD_BYTES_PER_ELEMENT) * nonlinear + _OPERATOR_PASSES * matrix_bytes),
                         te.DenseFlops(12.0 * points * local * local * nonlinear, host=True),
                         numpy_calls(_TANGENT_NUMPY_CALLS)), **newton)]
        if _hysteretic(context):
            rows = _JA_ROWS[order] * elements * painted_fraction(mesh, possible_material_names(context.spec, sets_ja))
            increments = ja_sub_increments(context, time_step)
            # vector: one path per pass, 4 more in the tangent pass (not in a step's first, the reversible slope)
            ja_ops = (vector_jiles_atherton_ops(passes + 4.0, rows, 3, increments)
                      if settings_values.get('hysteresis_model') == 'vector' else
                      jiles_atherton_ops(passes, rows, 3, increments))
            items.append(te.TimeItem(_JA_ITEM, 'iteration', iterations, 'guess', ja_ops, **newton))
    not_estimated = ()
    if _hysteretic(context) and settings_values.get('hysteresis_model') == 'vector':
        not_estimated += ('the eigenvalue floor of the vector Jiles-Atherton tangent (a 3 x 3 eigh per row and tangent '
                          'pass)',)
    if _enabled(context.physics_spec, 'harmonic_analysis'):
        not_estimated += ('harmonic analysis sums (per step: a complex exponential per order and element)',)
    if _enabled(context.physics_spec, 'external_field'):
        not_estimated += ('external-field couplings (one full-matrix assembly in the build, two vector updates per '
                          'step; beside infinite elements the background load and one layer product per step)',)
    if _enabled(context.physics_spec, PERIODIC_FEATURE):
        not_estimated += ('periodic / sector reduction P^T K P (per operator build; per Newton tangent of a saturating '
                          'model' + (', per trial speed of the dynamic moving conductor' if spinning else '')
                          + ') and the P^T / P vector maps per solve',)
    if sliding is not None:
        not_estimated += ('sliding interface: the tie pattern per new rotor position (a KD-tree match of the surface '
                          "edges, quadratic also faces; coupling 'interpolated': the surface edges, quadratic also "
                          'the faces, cut at the faces they cross, three times, for the torque too; and P^T K P: '
                          'quadratic interpolated by two sparse products per operator), the surface split and the coil '
                          'drive-field gradients at the build'
                          + ('; the torque per trial position of the dynamic rotor' if turning else ''),)
    if spinning:
        not_estimated += ('dynamic moving conductors: the motion term (and its streamline term) reassembled and its '
                          'Lorentz torque / force per trial speed'
                          + ('; where it reaches insulation faces that hold an external field, one more full-matrix '
                             'assembly per trial speed' if _enabled(context.physics_spec, 'external_field') else ''),)
    if _enabled(context.physics_spec, 'solid_conductor'):
        not_estimated += ('solid-conductor terminal potentials (one more factorisation each, at the first step)',)
    if has_infinite_elements(context.physics_spec):
        not_estimated += ("infinite-element layer: its blocks at a rule 2 degrees higher in the build, once more for "
                          'its own curl matrix, and one product with it per step (its energy)',)
    if moving and on_cudss:
        not_estimated += ('the extra work of the unsymmetric (LU) cuDSS factorisation of moving conductors (the 3D '
                          'cuDSS fit prices an LDL^T; host SuperLU is an LU either way)',)
    if _enabled(context.physics_spec, EXTERNAL_CIRCUIT_FEATURE):
        not_estimated += ('external circuit port responses per factorisation',)
    items += machine_time_items(context.physics_spec)
    items += force_time_items(context.physics_spec, mesh, context.parameters)
    estimate = te.combine((te.TimeEstimate(tuple(items), not_estimated=not_estimated, dt_limit=time_step), linear))
    if whole_circuit_steps(sliding):   # (the restarts after corners on step ends: one factorisation each)
        if _enabled(context.physics_spec, EXTERNAL_CIRCUIT_FEATURE) and not saturating:
            estimate = te.combine((estimate, te.TimeEstimate(
                (), not_estimated=('external circuit: one refactorisation per backward-Euler restart after a source '
                                   'corner or switching',), dt_limit=time_step)))
        return estimate
    substeps, unpriced = circuit_substep_item(estimate, context.physics_spec, settings_values,
                                              context.count('duration'), context.count('step_duration'),
                                              context.parameters)
    return te.combine((estimate, te.TimeEstimate((() if substeps is None else (substeps,)), not_estimated=unpriced,
                                                 dt_limit=time_step)))


def _steps_in_time(settings_values):
    """Always: dt_limit = time_step (finite), so the type steps a time_dependent study."""
    return True


def _scalar_outputs(settings_values, physics_spec):
    """energy, eddy_loss, eddy_energy, hysteresis_energy, mechanical_power / _energy and the bookkeeping input_energy,
    (electric_energy with displacement_current,) numerical_dissipation, energy_balance_error, the window's Lorentz
    totals lorentz_force_x .. lorentz_torque_z, then <coil>_current / _voltage / _flux_linkage per enabled coil,
    <conductor>_current / _voltage per enabled solid_conductor and <region>_power (+ _axis_torque for a rotation;
    dynamic: _speed, _angle, a translation _force, _speed, _position, and the rotor energies ROTOR_ENERGY_SUFFIXES) per
    enabled moving_conductor, each with its Lorentz totals <feature>_force_x .. _torque_z
    (core.body_totals.FORCE_SUFFIXES); per enabled harmonic_analysis <feature>_steady, _steady_time, _change; per
    enabled sliding_interface <feature>_angle, _speed, _torque, _power, linear_sliding_interface _position, _speed,
    _force, _power (dynamic: + ROTOR_ENERGY_SUFFIXES and those of end stops / a return spring); per enabled thin_layer /
    impedance_boundary <feature>_loss, then surface_loss_energy; the laminated-core / litz losses and
    homogenized_loss_energy (homogenization_scalar_names); <feature>_loss per enabled core_loss; then the outputs of
    each enabled machine_outputs (definition_machine.machine_scalar_names)."""
    names = ['energy', 'eddy_loss', 'eddy_energy', 'hysteresis_energy', 'mechanical_power', 'mechanical_energy',
             'input_energy', *(('electric_energy',) if settings_values.get(DISPLACEMENT_SETTING) else ()),
             'numerical_dissipation', 'energy_balance_error', *(f'lorentz_{suffix}' for suffix in FORCE_SUFFIXES)]
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in ('current', 'voltage', 'flux_linkage'))
        elif feature.enabled and feature.type == 'solid_conductor':
            names.extend((f'{feature.name}_current', f'{feature.name}_voltage'))
        elif feature.enabled and feature.type == 'moving_conductor':
            names.append(f'{feature.name}_power')
            rotating = isinstance(feature.params, dict) and feature.params.get('motion') == 'rotation'
            if rotating:
                names.append(f'{feature.name}_axis_torque')
            if _dynamic_moving(feature):
                names.extend(f'{feature.name}_{key}' for key in (
                    *(('speed', 'angle') if rotating else ('force', 'speed', 'position')), *ROTOR_ENERGY_SUFFIXES))
        elif feature.enabled and feature.type == 'harmonic_analysis':
            names.extend(f'{feature.name}_{key}' for key in ('steady', 'steady_time', 'change'))
            continue
        elif feature.enabled and feature.type in SLIDING_FEATURES:
            names.extend(f'{feature.name}_{key}' for key in sliding_scalar_suffixes(feature))
            continue
        else:
            continue
        names.extend(f'{feature.name}_{suffix}' for suffix in FORCE_SUFFIXES)
    return tuple(names + surface_scalar_names(physics_spec) + homogenization_scalar_names(physics_spec)
                 + core_loss_scalar_names(physics_spec) + machine_scalar_names(physics_spec)
                 + winding_loss_scalar_names(physics_spec, cumulative=True))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    scheme = 'BDF2' if settings_values.get('time_scheme') == 'bdf2' else 'backward Euler'
    return (f'Edge (Nedelec) finite elements on tetrahedra ({order}) for the vector potential, {scheme} in time with '
            'a Newton loop per step on saturating materials.' + exterior_solve_text(physics_spec), [])


# ---- texts ----
_INSULATION_DESCRIPTION = ('n x A = 0 on the selected outer faces: B . n = 0, field lines run along the face (a '
                           'distant boundary; open space: infinite_elements or bem_exterior). The default of every '
                           'outer face no other feature sets; solid-conductor terminals must lie on such faces (or '
                           'antisymmetry ones). Not a mirror plane of this physics '
                           "(antisymmetry is); on a mirror plane of another physics it makes this physics' image odd.")
_PMC_DESCRIPTION = ('n x H = 0 on the selected outer faces (natural condition): field lines cross the face at right '
                    'angles, e.g. a face next to ideal iron. Not a mirror plane of this physics (symmetry is: the same '
                    "condition with every total unfolded); on a mirror plane of another physics it makes this physics' "
                    'image even.')
_FIELD_DESCRIPTION = (
    'Applied tangential magnetic field n x H = n x H0 f(t) on the selected outer faces (natural condition, load -int '
    'W . (n x H0) f(t) dS), f the waveform: e.g. a uniform field H0 parallel to a slab on the faces beside it. Normal '
    'components do nothing.')
_COIL_DESCRIPTION = (
    'Stranded coil around the axis (param axis) on the selected winding objects: every section normal to the axis must '
    'close around a hole inside the window (the magnetostatics_3d edge drive T, J = turns I curl(T per ampere)). No '
    'eddy current flows in the winding. drive current: I(t) = the current waveform; voltage: the terminal voltage '
    'waveform V(t) = R_dc I + d(flux linkage)/dt sets I; circuit: an external_circuit feature naming the coil. Result '
    "'table': [feature, current, voltage, flux_linkage, resistance] at the latest step (also scalars "
    '<feature>_current / _voltage / _flux_linkage): flux linkage = int T / I . B dV, voltage = R_dc I + d(flux '
    'linkage)/dt (the time scheme\'s difference), R_dc = int |J|^2 / (fill_factor sigma_dc) per A^2 (0 where sigma_dc '
    'is unset). A winding reaching model mirror planes is the unfolded coil (its images in series: the voltage drive, '
    'voltage, flux linkage and R_dc belong to all of them; result extra mirror_factor).')
_CONDUCTOR_DESCRIPTION = (
    'Solid (massive) conductor on the selected domains between two terminals: its faces on the window sides plus_face '
    'and minus_face (insulation faces: electrodes). E = -dA/dt - V grad phi0 with phi0 the DC potential (1 on the plus '
    'terminal, 0 on the minus one, solved once per build), so the net current I = int sigma (dA/dt + V grad phi0) . '
    'grad phi0 dV enters at plus. drive voltage: V(t) = the voltage waveform; current: I(t) = the current waveform '
    '(V a bordered unknown); circuit: an external_circuit feature naming the conductor. sigma_dc > 0 on every axis in '
    'every element; not on a coil or another conductor. Result \'table\': [feature, current, voltage, resistance] at '
    'the latest step (also scalars <feature>_current / _voltage); resistance = 1 / int sigma |grad phi0|^2 dV (DC). '
    'Its ohmic loss is part of q_eddy, eddy_loss and eddy_energy. Mirror planes: drives and results belong to the '
    'unfolded conductor; reaching a symmetry plane joins its image in parallel (current_factor 2), a terminal on an '
    'antisymmetry plane joins its image in series (voltage_factor 2); reaching an antisymmetry plane elsewhere, a '
    'terminal on a symmetry plane or both terminals on mirror planes are errors. In a periodic_steady_state study: '
    'every drive per harmonic (I_0 = V_0 / R at dc), circuit too; a net current needs a return path '
    '(magnetic_insulation on a window side that joins the two terminals), checked after the solve.')
_MOVING_DESCRIPTION = (
    MOTION_DESCRIPTION_3D + 'dynamics '
    "'dynamic', rotation: the speed from J d omega/dt = T_em - T_load(t, omega, theta) - b omega (moving_band "
    'conventions); translation: the speed v along the direction (direction_x / _y / _z, or that of the initial '
    'velocity) from m dv/dt = F_em - F_load(t, v, x) - b v (linear_moving_band conventions; mass, linear_damping, '
    'load_force), F_em = the Lorentz force along it, x 2 per mirror plane the conductor reaches (the planes run along '
    'the motion: every image is pulled the same way; a plane across it is refused, its image would move the other '
    'way): a rail or plate dragged along by a travelling field or braked by a magnet. The conductor must run through '
    'the window along its motion; its position x is only counted (and may enter load_force), the field never sees it: '
    'a finite plunger or slider that leaves its drawn region, shows an end or closes a gap is NOT modelled (2D: '
    'linear_moving_band). Either way each step is a secant on the speed with one factorisation per trial; scalars '
    '<feature>_speed [rpm] and _angle [deg] (translation: _force [N] along the direction, _speed [m/s], _position '
    '[m]), _kinetic_energy, _friction_energy, _load_energy, _motion_dissipation [J] (the field\'s work on '
    'the conductor less kinetic change, friction and load work); beside an external_circuit every (sub-)step solves '
    'field, circuit and speed together, a retaken one (switching event, step error, failed Newton) from the state '
    'before it; adaptive_time_step judges the circuit and the coil flux linkages, not the speed: time_step, its '
    'longest step, must resolve the motion; external_field features drive it too (two in quadrature: a rotating '
    'field that spins it up, a constant one brakes it), held on the insulation faces, beside infinite_elements or a '
    'bem_exterior alike. Beside a periodic_condition (one period of a long rail or linear-motor secondary, one sector '
    'of a disc or sleeve; antiperiodic alike) mass / inertia, damping, load and the scalars _power, _axis_torque, '
    '_force and the energies are those of the whole machine: a conductor reaching a cut is one body with its copies '
    '(x cells, or x 360 / sector_angle; one spinning about the sector axis always), so give the mass of all `cells` '
    'windows (cells 1: per window); one that stays off the cuts is one copy with its own mass, as at a mirror plane it '
    'does not reach. Only <feature>_force_x .. _torque_z stay those of the drawn window, and at a prescribed speed '
    '_power and _axis_torque do too. Refused: a motion the cut does not repeat (a translation needs a translation '
    'cut or a velocity along the sector axis, a rotation a sector about its own axis or a translation cut along it). '
    'Not on a coil, solid conductor, Jiles-Atherton material or '
    'another moving conductor; elements without sigma_dc stand still (a warning, an error when none has it). The '
    'operator becomes nonsymmetric (an LU factor, a residual '
    "line search in Newton). Result 'table': [feature, power, force_x .. torque_z, axis_torque, peclet] at the latest "
    'step; scalars <feature>_power [W] = int v . (J x B) dV (the field\'s work rate on the conductor: negative for a '
    'drag the drive overcomes; the mechanical power delivered by the drive is its negative), <feature>_axis_torque '
    '[N m] (rotation, about its axis), <feature>_force_x .. _torque_z. The motional currents\' ohmic loss is part of '
    'q_eddy, eddy_loss, eddy_energy and the heat port.')
_PROBE_DESCRIPTION = ('B components, |B| or |J| evaluated at the point after every step (a harmonic_analysis '
                      'analyses each probe as a series named after the probe feature).')
_EXTERNAL_DESCRIPTION = (
    "Uniform applied flux density B(t) = B0 f(t) (f the waveform), selection 'all' only: every insulation face holds n "
    'x A = n x A0(t), A0 = B(t) x (r - c) / 2 (exact in the edge-element space), c the window centre; perfect magnetic '
    'conductor and applied-field faces keep their own condition (an error without any insulation face). Several '
    'external_field features superpose (e.g. two in quadrature: a rotating field). Keep conductors a few sizes from '
    'the insulation faces (they prescribe the tangential E there). The work the held faces do enters input_energy. '
    'Beside model mirror planes the field must fit each: normal to a symmetry / perfect magnetic conductor plane, '
    'along an antisymmetry / insulation plane (c then lies on it); two odd planes on one axis with the field along '
    'them are an error. Beside infinite elements the field is applied at infinity instead (c the layer centre; see '
    'infinite_elements), and so it is with a bem_exterior (no held face, conductors may reach the exterior faces; '
    'see that feature). Not beside a periodic / sector condition.')
_BH_LOOP_DESCRIPTION = (
    "B-H loop of the element at the point (component 'x', 'y' or 'z'): result 'xy' with x = H [A/m] and series B [T] "
    '(element means), one point per accepted step (x not monotonic), the step times and loop_energy_density = sum (H_k '
    '+ H_k-1) / 2 (B_k - B_k-1) [J/m^3] from the demagnetised start (over whole cycles of a closed loop: the '
    'hysteresis loss per cycle and volume; at quadratic order a mean over the element\'s rule points). In a '
    'periodic_steady_state study: the closed period at its time samples and the loop\'s area.')
_HARMONIC_DESCRIPTION = (
    'Fourier analysis x(t) ~ dc + sum_k A_k sin(k 2 pi t / T + phi_k) (t absolute, so phases compare with the drive '
    'phases) over windows of n_periods whole periods T from t = 0; the step-end values joined linearly and integrated '
    'exactly. Analysed: the chosen element field (fields harmonic_dc, harmonic_amplitude and harmonic_phase [rad] of '
    'field_order, NaN before the first whole window), every probe (named after its feature) and the series '
    '<coil>_current / _voltage / _flux_linkage, <conductor>_current / _voltage, <moving_conductor>_power and, rotating, '
    "_axis_torque. Result 'xy' of the last closed window: x = order 0 .. n_harmonics, series <signal>_amplitude (order "
    '0: |dc|) and <signal>_phase [deg], plus dc, frequency, period, t_start, t_end and steady (the steady-state '
    'report). Periodic steady state once every signal changes by at most steady_tolerance between consecutive '
    'windows: scalars <feature>_steady (1 / 0), <feature>_steady_time [s] (end of that window, NaN before) and '
    '<feature>_change (largest relative change, NaN before two windows); stop_at_steady_state ends the study there. '
    'One per physics. A ramp_time on the drives shortens the start-up transient. In a periodic_steady_state study the '
    'solved harmonics themselves fill the tables (T a whole multiple of the study\'s period), <feature>_change the '
    'relative residual of the solve.')
_SCALARS_HELP = (
    'energy [J]: magnetic energy int w dV (w = int_0^B H dB) of the single-valued materials plus that of the thin_gap '
    'features, and of the open space beyond a bem_exterior (with an external_field: of the scattered field there), at '
    'the latest step; '
    'eddy_loss [W]: ohmic loss int sigma |E|^2 dV of eddy currents and solid conductors at the latest step; '
    'eddy_energy [J]: cumulative eddy_loss x dt; hysteresis_energy [J]: cumulative magnetic work int H . dB on the '
    'hysteretic (ja_ms) elements (trapezoids per step: the loop losses plus their reversible stored part); '
    'input_energy [J]: cumulative work of the coils (I dlambda), applied-field faces, solid conductors (V I dt) and the '
    'faces holding an external field (with a bem_exterior: of the field applied at infinity); '
    'numerical_dissipation [J]: what the time scheme dissipates (the right-point rule (1/2) dH . dB, the gauge and '
    'the BDF2 remainder); energy_balance_error [J] = input - energy - hysteresis - eddy - numerical (closes to the '
    'Newton tolerance; with moving conductors also minus mechanical_energy, with thin layers / impedance boundaries '
    'minus surface_loss_energy, with laminated cores / litz coils minus homogenized_loss_energy); mechanical_power '
    '[W]: int v . (J x B) '
    'dV over the moving_conductor features at the latest step (the field\'s work rate on them), mechanical_energy [J]: '
    'its cumulative dt sum (with a sliding interface also the field\'s work on the rotor or mover); per '
    'moving_conductor '
    '<feature>_power [W] and, rotating, <feature>_axis_torque [N m], with dynamics dynamic _speed [rpm] and _angle '
    '[deg] (translation: _force [N] along its direction, _speed [m/s], _position [m]), _kinetic_energy, '
    '_friction_energy, _load_energy and _motion_dissipation [J] (beside a periodic_condition all of the whole machine; '
    'at a prescribed speed _power and _axis_torque of the drawn window); per sliding_interface <feature>_angle [deg], '
    '_speed [rpm], _torque [N m] (Maxwell stress about +axis) and _power [W], dynamic also _kinetic_energy, '
    '_friction_energy, _load_energy and _motion_dissipation [J] (the field\'s work on the rotor less the kinetic and '
    'spring energy changes, friction, load and impact losses), with end stops or a return spring _spring_energy, '
    '_impact_loss [J], _impacts (count) and _contact_torque [N m] (reaction of the stop the rotor rests on at the '
    'latest step, 0 off the stops); per linear_sliding_interface <feature>_position [m], _speed [m/s], _force [N] '
    '(along the travel, on the mover) and _power [W], dynamic the same energies, with stops or a spring _contact_force '
    '[N] in place of the torque; per enabled coil <coil>_current, '
    '_voltage, _flux_linkage; per solid_conductor '
    '<conductor>_current, _voltage (unfolded devices); energies, losses, powers and Lorentz totals are those of the '
    'unfolded model (x 2 per mirror plane; forces and torques by the mirror images); Lorentz totals at the latest step '
    'per coil and solid_conductor and of the whole window (prefix lorentz_): _force_x / _y / _z [N] = int J x B dV '
    '(J = coil + eddy + conductor current, instantaneous) and _torque_x / _y / _z [N m] = int r x (J x B) dV about the model origin (about a point p: '
    'torque - p x force); the coupling magnetic_solid_lorentz_force_3d hands the density to solid_mechanics_3d; per '
    'harmonic_analysis <feature>_steady (1 when the periodic steady state is reached, else 0), <feature>_steady_time '
    '[s] and <feature>_change [1]; per enabled thin_layer / impedance_boundary <feature>_loss [W] (its loss rate at '
    'the latest step) and surface_loss_energy [J] (their cumulative loss, not in eddy_energy; their stored energy is '
    'in energy); per enabled laminated_core <feature>_loss [W] (sheet eddy-current loss at the latest step), per litz '
    'coil <coil>_proximity_loss and <coil>_ohmic_loss [W] (R_dc and skin effect of the unfolded winding), and '
    'homogenized_loss_energy [J] (the cumulative laminated-core and proximity loss, a term of energy_balance_error; '
    'their stored energy is in energy); with displacement_current electric_energy [J] = (1/2) int eps0 eps_dc '
    '|dA/dt|^2 dV at the latest step (stored, a term of energy_balance_error; the scheme\'s dissipation of the '
    'displacement term is in numerical_dissipation, the Lorentz totals stay on the conduction current); '
    'winding_loss [W] and winding_energy [J] (with coils): resistive loss of the stranded coils at the latest step and '
    'its time sum (R_dc I^2 with a litz winding\'s skin effect; 0 for windings of sigma_dc 0; in a '
    'periodic_steady_state study the period mean and the loss per period), which magnetic_transient_3d_heat_loss hands '
    'to the heat; not in the energy balance. '
    + CORE_LOSS_SCALARS_HELP + ' [W] of its latest closed window (unfolded; 0 before the first); '
    + MACHINE_SCALARS_HELP + '. In a periodic_steady_state study: eddy_loss the period-mean loss [W], energy the '
    'period-mean stored energy, eddy_energy, hysteresis_energy (the closed loops\' loss) and input_energy per period '
    '[J], energy_balance_error = input_energy - eddy_energy - hysteresis_energy (the Newton residual, harmonic '
    'truncation and aliasing), numerical_dissipation 0; per core_loss <feature>_loss [W] of the closed '
    'period; coil and '
    'conductor values and Lorentz totals those of the shown sample.')
_PHYSICS_DESCRIPTION = (
    '3D time-domain magnetics with eddy currents by the modified vector potential: curl(H(B)) + sigma_dc dA/dt = '
    'J_coil, E = -dA/dt (no electric scalar potential: conductors are joined at infinity; a conductor cut by the window '
    'face sees n x A = 0 there), except in solid_conductor features (E = -dA/dt - V grad phi0, with terminals). H(B) '
    'is linear (mu_dc per axis; with remanence_x / _y / _z a linear permanent magnet, H = nu (B - B_r)), or, where a '
    'material sets saturation_polarization or a bh_curve, an isotropic single-valued saturating curve (Newton with an '
    'Armijo line search per step), or, where a material sets ja_ms > 0, the inverse Jiles-Atherton hysteresis model '
    '(ja_ms, ja_a, ja_k, ja_c, ja_alpha; component-wise along x, y, z or, setting hysteresis_model, the vector model '
    'for rotating fields; state per element at linear / per quadrature point at quadratic order; Newton with a '
    'residual line search; its work in w_hyst, hysteresis_energy and the heat port). Edge (Nedelec first '
    'kind) elements of degree 2 (quadratic) or 1 on affine tetrahedra; in insulators A is fixed by a small '
    'regularisation (setting gauge_regularization). Time: BDF2 (backward Euler on the first step) or backward Euler '
    '(setting time_scheme). Drives: sine, step, sum-of-sines or expression waveforms with an offset and a smooth '
    'ramp. Stranded coils with current or voltage waveforms or an external circuit (SPICE-like netlist with diodes, '
    'switches and transistors, the same time scheme; solid conductors too; steps land on its source corners and '
    'switching events, adaptive_time_step sizes them by the local error of the circuit and coil flux linkages, '
    'time_step the largest; the circuit table, B-H loops and energies get one row per sub-step, probes one sample per '
    'time_step); applied '
    'tangential H(t) on outer faces; uniform external fields B(t) held on the insulation faces. B-H loops at points; '
    'a harmonic analysis over whole periods with a periodic steady-state stop. The periodic_steady_state study finds '
    'the periodic state directly by harmonic balance: linear and saturating materials, closed Jiles-Atherton loops '
    '(hysteresis_model component), eddy currents, linear and nonlinear magnets, coils and '
    'solid conductors of every drive (current, voltage, external circuit with or without diodes, '
    'switches and transistors), applied and external fields, symmetry planes, open space by infinite_elements or a '
    'bem_exterior, periodic / antiperiodic conditions, core_loss of the periodic waveform (the study text lists what '
    'it refuses). Setting displacement_current: eps0 '
    'eps_dc d2A/dt2 joins the eddy term where sigma_dc > 0 (lossy dielectric conductors; the rate dA/dt a state of '
    'the scheme). Outer faces default to magnetic insulation; open space beyond them: bem_exterior (no air mesh) or '
    'infinite_elements; symmetry (n x H = 0) '
    'and antisymmetry (n x A = 0) faces are model mirror planes (energies, coils and conductors unfolded; parity '
    "sectors are refused), and so are other physics' mirror planes, with the parity of this physics' face kind there. "
    'Periodic / antiperiodic conditions (periodic_condition) tie opposite faces or sector cuts, '
    'beside infinite elements too; totals count every copy. '
    'One real symmetric LDL^T per operator through the linear solver (Automatic: double cuDSS on the gpu '
    'backend with nvmath-python, else host SuperLU; LU with moving conductors). Moving conductors (moving_conductor): '
    'a rigid translation or rotation, prescribed or by its equation of motion (inertia or mass, load), in the Eulerian '
    'form J = sigma (E + v x B), for conductors invariant under their motion, below an element Peclet limit. A rotor '
    'of any shape turns at a prescribed speed or by its '
    'equation of motion (inertia, load, end stops, return spring) across a sliding interface (sliding_interface: '
    'positions of an air-gap surface meshed in equal segments, or any mesh of a cylinder; rotor '
    'eddy currents in the rotor frame). A mover of any shape slides along an axis the same way '
    '(linear_sliding_interface: linear motors, tubular machines, plungers; one periodic length of the machine, the '
    'mover in a straight channel through it). '
    'Homogenized windings and cores in time: laminated_core (sheet eddy '
    "currents by exact sheet modes on the in-plane axes) and coils with winding 'litz' (proximity effect across and "
    'along the strands and skin effect by auxiliary states). Iron loss as a post-process: feature core_loss '
    '(Steinmetz / iGSE / Bertotti over windows of the element-mean B(t), field q_core). Not here: saturating or '
    'hysteretic permanent magnets.')
_PHYSICS_SUMMARY = ('Time-domain magnetic fields in 3D with eddy currents, saturating iron, coils and solid '
                    'conductors driven by waveforms or circuits, on tetrahedron meshes.')


# ---- type ----
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_face_setter('insulation'), grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected domain faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_face_setter('perfect_magnetic_conductor'), grids=_GRIDS),
    *mirror_feature_types(_SETTINGS, _GRIDS),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=(*(Param(f'H_{axis}', 'float', 0.0, label=f'Applied magnetic field {axis}', unit='A/m',
                                help='Amplitude (tangential part used).',
                                tip=f'Strength of the applied magnetic field along {axis} at the face.')
                          for axis in 'xyz'),
                        *waveform_params()),
                summary='Applies a time-varying magnetic field along the selected outer faces.',
                description=_FIELD_DESCRIPTION, apply=_face_setter('magnetic_field'), validate=waveform_issues,
                grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(*(Param(f'B_{axis}', 'float', 1e-3 if axis == 'z' else 0.0,
                                label=f'Applied flux density {axis}', unit='T',
                                help='Amplitude of the uniform applied flux density (times the waveform).',
                                tip=f'Strength of the applied field along {axis}.') for axis in 'xyz'),
                        *waveform_params()),
                summary='Applies a uniform time-varying magnetic field, held at the insulated domain faces.',
                description=_EXTERNAL_DESCRIPTION, apply=_apply_external_field, validate=_validate_external_field,
                grids=_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('axis', 'choice', 'z', label='Coil axis', choices=('x', 'y', 'z'),
                              help='Axis the winding circles.', tip='Direction of the coil axis.'),
                        Param('drive', 'choice', 'current', label='Drive', choices=('current', 'voltage', 'circuit'),
                              choice_labels=(('current', 'Current waveform'), ('voltage', 'Voltage waveform'),
                                             ('circuit', 'External circuit')),
                              help="'current': the current waveform; 'voltage': the terminal voltage waveform; "
                                   "'circuit': an external_circuit feature naming this coil sets the current.",
                              tip='Whether the current, the voltage or a circuit drives the coil.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Per turn, > 0 counter-clockwise seen from +axis.',
                              tip='Amplitude of the current in each turn.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V',
                              visible_if=(('drive', ('voltage',)),),
                              help='At the coil terminals (> 0 drives a current counter-clockwise seen from +axis).',
                              tip='Amplitude of the voltage applied to the coil.'),
                        *waveform_params((('drive', ('current', 'voltage')),)),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1, help='Spread over the winding.',
                              tip='Number of wire turns in the winding.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0, max=1.0,
                              min_exclusive=True,
                              help='Conducting share of the winding; R_dc = int |J|^2 / (fill_factor sigma_dc).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.'),
                        *coil_path_params(), *LITZ_COIL_PARAMS),
                summary='A winding of many thin turns; reports its current, voltage and flux linkage at every step.',
                description=_COIL_DESCRIPTION + LITZ_COIL_DESCRIPTION_3D, apply=_apply_coil, result=_coil_result,
                validate=_with_waveform(_validate_coil),
                memory_estimate=coil_memory_3d, grids=_GRIDS),
    FeatureType('solid_conductor', 'Solid conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('plus_face', 'choice', 'x_lo', label='Plus terminal', choices=FACES_3D,
                              help='Window side of the plus terminal (the conductor\'s faces there; current enters '
                                   'here).',
                              tip='Window side where the current enters the conductor.'),
                        Param('minus_face', 'choice', 'x_hi', label='Minus terminal', choices=FACES_3D,
                              help='Window side of the minus terminal.', tip='Window side where the current leaves.'),
                        Param('drive', 'choice', 'voltage', label='Drive', choices=('voltage', 'current', 'circuit'),
                              choice_labels=(('voltage', 'Voltage waveform'), ('current', 'Current waveform'),
                                             ('circuit', 'External circuit')),
                              help="'voltage': V(t) between the terminals; 'current': the net current I(t); 'circuit': "
                                   'an external_circuit feature naming this conductor.',
                              tip='Whether the voltage, the current or a circuit drives the conductor.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V',
                              visible_if=(('drive', ('voltage',)),), help='phi plus - phi minus.',
                              tip='Voltage between the plus and minus terminals.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),), help='Entering at the plus terminal.',
                              tip='Net current through the conductor.'),
                        *waveform_params((('drive', ('current', 'voltage')),))),
                summary='A massive conductor between two terminal faces with eddy currents and a net current or '
                        'voltage; reports its current, voltage and resistance at every step.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_solid_conductor, result=_conductor_result,
                validate=_with_waveform(validate_solid_conductor), memory_estimate=conductor_memory_3d,
                memory_estimate_context=True,
                grids=_GRIDS),
    FeatureType('moving_conductor', 'Moving conductor', 'domain_condition', 'domain', result_kind='table',
                params=(*motion_params_3d('its work joins numerical_dissipation'),
                        Param('dynamics', 'choice', 'prescribed', label='Speed from',
                              choices=('prescribed', 'dynamic'),
                              choice_labels=(('prescribed', 'Prescribed speed'),
                                             ('dynamic', 'Equation of motion (inertia, load)')),
                              help="'dynamic', rotation: J d omega/dt = T_em - T_load(t, omega, theta) - b "
                                   'omega from speed (backward Euler, the moving_band conventions; T_em the Lorentz '
                                   'torque about the axis, with the mirror images and periodic / sector copies '
                                   'joined with it); translation: '
                                   'm dv/dt = F_em - F_load(t, v, x) - b v from the initial velocity along its '
                                   'direction (linear_moving_band conventions; F_em the Lorentz force along it, '
                                   'with its images and copies alike). A secant on '
                                   'the speed, each trial one factorisation and field solve (with an external_circuit '
                                   'closed around it, in each of its sub-steps). The conductor stays where it is '
                                   'drawn: a finite plunger that leaves its region is not modelled.',
                              tip='Whether the conductor moves at a set speed or is driven by the magnetic force or '
                                  'torque against its mass or inertia and its load. Coils, circuits and applied '
                                  'fields may drive or brake it.\n\nWith a periodic condition, give the mass or '
                                  'inertia and the load of the whole machine, with all its cells or sectors.\n\nA '
                                  'sliding conductor must run through the whole '
                                  'domain along its motion, like a long rail or plate. A short plunger that moves out '
                                  'of its place cannot be modelled this way.'),
                        *rotor_motion_params((('dynamics', ('dynamic',)),),
                                             'Trial speeds per step (each one factorisation and field solve) before '
                                             'the run stops (error).'),
                        Param('angle_tolerance', 'float', 1e-10, label='Angle tolerance', unit='rad', min=0.0,
                              min_exclusive=True, visible_if=(('dynamics', ('dynamic',)),),
                              help="motion 'rotation': dt x the change of the trial speed ending the per-step speed "
                                   'loop.',
                              tip='Accuracy of the rotor angle in each step; keep the default.'),
                        *mover_motion_params((('dynamics', ('dynamic',)),)),
                        INVARIANCE_PARAM_3D),
                summary='Moves a conductor (a spinning disc, a sliding plate) through the field and reports the drag '
                        'force, torque and power at every step.',
                description=_MOVING_DESCRIPTION, apply=_apply_moving_conductor, result=_moving_result,
                validate=_validate_moving, grids=_GRIDS),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=TRANSIENT_3D_PROBE_COMPONENTS,
                              choice_labels=tuple((name, MAGNETIC_TRANSIENT_3D_FIELD_INFOS[name].label)
                                                  for name in TRANSIENT_3D_PROBE_COMPONENTS),
                              help='Sampled at the point after every step.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records a magnetic quantity at a point after every time step.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    FeatureType('bh_loop', 'B-H loop', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('axis', 'choice', 'x', label='Component', choices=('x', 'y', 'z'),
                              help='Component of B and H recorded.', tip='Which component of B and H to record.'),),
                result_kind='xy',
                summary='Records the B-H loop at a point and the energy it encloses.',
                description=_BH_LOOP_DESCRIPTION, apply=_apply_bh_loop, result=_bh_loop_result,
                validate=validate_points_inside, grids=_GRIDS),
    FeatureType('harmonic_analysis', 'Harmonic analysis', 'monitor', None, result_kind='xy',
                params=(Param('period', 'float', 0.0, label='Period', unit='s', min=0.0,
                              help='Fundamental period T of the analysis; 0 = the common period of the drive '
                                   'waveforms (sine or sum of sines; an error when they have none or a circuit drives '
                                   'a device).',
                              tip='Length of one cycle; 0 takes it from the excitation.'),
                        Param('n_harmonics', 'int', 5, label='Harmonics', unit='1', min=1,
                              help='Orders 1 .. n_harmonics of 1 / T (plus the mean).',
                              tip='How many multiples of the fundamental frequency to analyse.'),
                        Param('n_periods', 'int', 1, label='Periods per window', unit='1', min=1,
                              help='Each window spans this many whole periods from t = 0; the results belong to the '
                                   'last closed window.',
                              tip='How many cycles each analysis window spans.'),
                        Param('field', 'choice', 'B_x', label='Field', choices=HARMONIC_FIELDS,
                              help='Element field whose mean, amplitude and phase become the fields harmonic_dc, '
                                   'harmonic_amplitude and harmonic_phase.',
                              tip='Which field component to analyse in every element.'),
                        Param('field_order', 'int', 1, label='Field order', unit='1', min=1,
                              help='Harmonic order shown by harmonic_amplitude and harmonic_phase (<= n_harmonics).',
                              tip='Which harmonic the field plots show; 1 is the fundamental.'),
                        Param('steady_tolerance', 'float', 1e-3, label='Steady-state tolerance', unit='1', min=0.0,
                              min_exclusive=True,
                              help='Periodic steady state: every signal changes by at most this between two '
                                   'consecutive windows (norm of the change of its Fourier coefficients / norm of '
                                   'the coefficients).',
                              tip='How little the cycle may change from one window to the next to count as steady.'),
                        Param('stop_at_steady_state', 'bool', False, label='Stop at steady state',
                              help='End the study at the end of the window where the steady state is reached.',
                              tip='Stop the run early once the cycles repeat.')),
                summary='Fourier analysis over whole periods of a field, the probes and the coil, conductor and '
                        'motion series, with a periodic steady-state check.',
                description=_HARMONIC_DESCRIPTION, apply=_apply_harmonic_analysis, result=_harmonic_result,
                validate=_validate_harmonic_analysis, grids=_GRIDS),
    external_circuit_feature(_DEVICE_FEATURES, _GRIDS, analyses=('transient',)),
    circuit_probe_feature(_GRIDS),
    INFINITE_ELEMENTS_TRANSIENT_3D,
    BEM_EXTERIOR_TRANSIENT_3D,
    periodic_feature_type(three_d=True),
    SLIDING_FEATURE_TYPE,
    LINEAR_SLIDING_FEATURE_TYPE,
    magnetic_force_feature(3, _GRIDS, transient=True),   # force_calculation per step (body_force)
    machine_feature(_GRIDS, SLIDING_FEATURE, False),
    machine_series_feature(_GRIDS, False),
    *SURFACE_FEATURES_3D,
    thin_gap_feature_3d('Time domain: energy is d nu int B_n^2 dS / 2 at the latest step; its work joins the energy '
                        'bookkeeping (energy_balance_error stays at the solver tolerance). The gap stays in place: '
                        'refused inside a moving_conductor (a gap on its surface is allowed).'),
    transient_laminated_core_feature(_GRIDS, three_d=True),
    core_loss_feature(_GRIDS, True, 'W', 'mean over the latest closed window of each region, in W with the mirror '
                                         'images and periodic copies', three_d=True),
)

_FIELD_INFOS = tuple(MAGNETIC_TRANSIENT_3D_FIELD_INFOS.values())

MAGNETIC_FIELDS_TRANSIENT_3D = PhysicsType(
    name=MAGNETIC_TRANSIENT_3D_TYPE_NAME,
    label='Magnetic Fields, Transient (3D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(3,),
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=TRANSIENT_UNSET_VALUES,
    material_schema=dict(MAGNETIC_TRANSIENT_3D_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MAGNETIC_TRANSIENT_3D_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY, PERIODIC_STEADY_STATE_STUDY),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 0.002}},
    uses_dispersion=False,
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_transient_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=nedelec_build_time,   # definition_ac3d's: interior sheets, a BEM exterior (its fill priced
    # complex: about 10 % high here)
    scalar_outputs=with_force_scalars(_scalar_outputs, 3),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(3, ' At the latest step (instantaneous).'),
    solver_roles={'linear': MAGNETIC_TRANSIENT_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled real system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_transient_3d SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_mirror3d import MIRROR_TRANSIENT_3D_CASES
    from .selftests_periodic3d import PERIODIC_3D_CASES
    from .selftests_transient3d import TRANSIENT_3D_SELFTEST_CASES
    from .selftests_transient3d_fields import TRANSIENT_3D_FIELD_CASES
    from .selftests_transient3d_hysteresis import TRANSIENT_3D_HYSTERESIS_CASES
    from .selftests_magnet_materials import TRANSIENT_3D_MAGNET_CASES
    from .selftests_transient3d_motion import TRANSIENT_3D_MOTION_CASES
    from .selftests_transient3d_sliding import TRANSIENT_3D_SLIDING_CASES
    from .selftests_transient3d_linear_sliding import TRANSIENT_3D_LINEAR_SLIDING_CASES
    from .selftests_thin_layers import THIN_LAYER_TRANSIENT_3D_CASES
    from .selftests_transient_homogenization import TRANSIENT_HOMOGENIZATION_3D_CASES
    from .selftests_core_loss import CORE_LOSS_TRANSIENT_3D_CASES
    from .selftests_transient_displacement import TRANSIENT_DISPLACEMENT_3D_CASES
    from .selftests_body_force import BODY_FORCE_TRANSIENT3D_SELFTEST_CASES
    return (*TRANSIENT_3D_SELFTEST_CASES, *MIRROR_TRANSIENT_3D_CASES, *TRANSIENT_3D_HYSTERESIS_CASES,
            *TRANSIENT_3D_MOTION_CASES, *TRANSIENT_3D_FIELD_CASES, *TRANSIENT_3D_MAGNET_CASES,
            *THIN_LAYER_TRANSIENT_3D_CASES, *TRANSIENT_3D_SLIDING_CASES, *TRANSIENT_3D_LINEAR_SLIDING_CASES,
            *TRANSIENT_HOMOGENIZATION_3D_CASES,
            *CORE_LOSS_TRANSIENT_3D_CASES, *TRANSIENT_DISPLACEMENT_3D_CASES, *BODY_FORCE_TRANSIENT3D_SELFTEST_CASES,
            *PERIODIC_3D_CASES)


def register(registry):
    """The magnetic_fields_transient_3d type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_TRANSIENT_3D)
    registry.register_selftests(_selftest_cases)
