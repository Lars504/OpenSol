"""Model-layer definition of the 'electric_currents_transient' physics type (electric currents in the time domain:
conduction sigma_dc plus displacement eps0 eps_dc d/dt, the potential on triangles (planar / axisymmetric) or
tetrahedra; grounds, voltage / current / floating / circuit terminals with SPICE waveforms, volume current sources,
boundary current densities (definition_boundary_currents), probes, an external circuit, contact layers, infinite
elements and periodic conditions (open_boundaries.py); settings, validation, estimates, scalars, the terminal series
tables) and its selftest loader; registered by definition.register. Material Params and arrays are
electric_currents_ac's (sigma_dc / eps_dc per axis: one set of MaterialGrid arrays for both types; its dielectric
dispersion too, stepped as auxiliary pole ODEs: dispersion_transient.py, constant losses and fractional relaxations
fitted by them: definition_dispersion_fit.py, and its piezoresistive coefficients) plus
electric_currents' seebeck (the thermoelectric couplings), photovoltaic and Pockels Params and this type's own
ferroelectric hysteresis Params and setting (definition_ferroelectric.py; the models: ferroelectric.py,
ferroelectric_vector.py). Source slots: the temperature_gradient of heat_currents_seebeck, the resistivity_change of
solid_currents_piezoresistive and the light_intensity of em_modes_currents_light. The create builds
PotentialTransientFEMPhysics (solver_transient_fem.py). Imports no cupy at module level."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.circuit_sources import parse_source
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, combine)
from ...core.mirror import mirror_faces
from ...core.model_check import reported_elsewhere
from ...core.time_stepping import BDF_SCHEMES
from ...fem.diffusion import gradient_load_estimates, lagrange_entries_per_dof, painted_fraction
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, DISCRETIZATION_PARAM, DISCRETIZATION_SETTING,
                                         MAGNETIC_AC_DIRECT_BACK_ENDS, axisymmetric_issues, dynamic_material_values,
                                         element_order, face_conflicts, geometry_param, is_axisymmetric,
                                         linear_solver_cudss, numpy_calls, plain_number, pyroelectric_params,
                                         selected_material_sets, spec_merged_materials, superlu_sized,
                                         validate_points_inside)
from ...model.definition_force import (EVERY_PARAM, FORCE_FEATURE, force_scalars_help, force_time_items,
                                       with_force_scalars)
from ...model.definition_infinite import has_infinite_elements
from ...model.definition_periodic import apply_periodic_conditions, closed_axes, enabled_periodic, periodic_mesh_axes
from ...model.braced_text import with_numbers
from ...model.expressions import ExpressionError, referenced_names
from ...model.field_laws import field_laws, rebuilt_by_state
from ...model.schema import (SURFACE_KINDS, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path,
                             resolve_values, state_field_names)
from ...solvers.direct_estimates import (SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS, SPLU_LIMIT_UNKNOWNS,
                                         SPLU_WARN_UNKNOWNS, mesh_factor_entries)
from ...solvers.host_direct import host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import (ADAPTIVE_TIME_STEP_SETTING, EXTERNAL_CIRCUIT_FEATURE, TIME_TOLERANCE_SETTING,
                               circuit_port_count, circuit_probe_feature, circuit_step_params, external_circuit_feature,
                               netlist_text, validate_circuit_drive)
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from .contact_layers import TRANSIENT_FILM_SCALAR_KEYS, TRANSIENT_FILM_UNITS
from .definition import (MATERIAL_PROPERTIES as DC_MATERIAL_PROPERTIES, PIEZORESISTIVE_HOST_VALUES,
                         PIEZORESISTIVE_TRANSFORM_VALUES, POCKELS_MATERIAL_PROPERTIES, field_law_memory_item,
                         piezoresistive_memory)
from .definition_ac import (ELECTRIC_CURRENTS_AC, MIRRORED_SOURCES, PIEZORESISTIVE_SLOT_TEXT, apply_pole_tables,
                            dispersion_issues, dispersion_items, mirror_issues, symmetry_feature)
from .definition_boundary_currents import (CURRENT_DENSITY_FEATURE, SCALARS_HELP as CURRENT_SCALARS_HELP,
                                           SURFACE_TEXT, apply_current_density, current_density_feature,
                                           current_scalar_names)
from .piezoresistive import piezoresistive_coupled
from .definition_dispersion_fit import (DISPERSION_FIT_SETTINGS, FIT_SETTING, dispersion_fit_issues, fit_refusals,
                                        fitted_pole_count, resolved_fit)
from .definition_ferroelectric import (FERRO_MATERIAL_PROPERTIES, FERRO_MODEL_PARAM, FERRO_MODEL_SETTING,
                                       ferro_substep_values, ferroelectric_element_count, ferroelectric_issues)
from .definition_photovoltaic import (LIGHT_SLOT_DOC, PHOTOVOLTAIC_MATERIAL_PROPERTIES, drive_counts,
                                      drive_memory_items, drive_step_ops, light_changes_every_step,
                                      mode_light_waveforms, photovoltaic_features, photovoltaic_issues,
                                      source_text_issues)
from .definition_pyroelectric import (PYROELECTRIC_TRANSIENT_SLOT_DOC, pyroelectric_feature, pyroelectric_issues,
                                      pyroelectric_point_count, pyroelectric_source_count)
from .definition_contact_layers import (SCALARS_HELP as FILM_SCALARS_HELP, apply_contact_layers,
                                        contact_layer_build_time, contact_layer_feature, contact_layer_scalar_names,
                                        enabled_contact_layers)
from .moving_geometry import moving_mesh_target
from .definition_shells import (SCALARS_HELP as SHELL_SCALARS_HELP, current_shell_feature, current_shell_scalar_names,
                                enabled_current_shells, with_shell_build_time)
from .definition_unset import CURRENTS_TRANSIENT_UNSET_VALUES
from .shells import SHELL_SCALAR_KEYS, SHELL_SCALAR_UNITS
from .fields_ac import DISPERSION_ARRAYS, OPTIONAL_DISPERSION_SCHEMA
from .breakdown_time import (TRANSIENT_BREAKDOWN_FEATURE, TRANSIENT_BREAKDOWN_SCALARS_HELP,
                             with_transient_breakdown_scalars, with_transient_breakdown_time)
from .forces import TRANSIENT_FORCE_FEATURE
from .fields_transient import (CURRENTS_TRANSIENT_3D_FIELD_INFOS, CURRENTS_TRANSIENT_FIELD_INFOS,
                               EXTERIOR_CURRENT_SCALAR, INITIAL_STATES, OPTIONAL_FERRO_SCHEMA,
                               TRANSIENT_PROBE_COMPONENTS, TRANSIENT_SOURCE_KEYS, TRANSIENT_SOURCE_UNITS,
                               TRANSIENT_TERMINAL_DRIVES, TRANSIENT_TERMINAL_KEYS, TRANSIENT_TERMINAL_UNITS,
                               TRANSIENT_LEAK_KEYS, TRANSIENT_LEAK_UNITS, TRANSIENT_TOTALS, TRAP_FIELD_INFOS,
                               transient_field_names)
from .open_boundaries import antiperiodic_cut, infinite_elements_feature, open_boundary_solve_text, periodic_feature
from .piezoresistive import OPTIONAL_PIEZORESISTIVE_SCHEMA, RESISTIVITY_CHANGE_SLOT
from .photovoltaic import IMPRESSED_CURRENT_FEATURE, LIGHT_INTENSITY_FEATURE, OPTIONAL_LIGHT_SCHEMA, PHOTOVOLTAIC_ARRAYS
from .pyroelectric import OPTIONAL_PYROELECTRIC_SCHEMA, TEMPERATURE_CHANGE_FEATURE
from .definition_space_charge import hand_material_parts, space_charge_features
from .charge_traps import OPTIONAL_TRAP_SCHEMA
from .definition_charge_traps import (CHARGE_TRAP_MATERIAL_PROPERTIES, SCALARS_HELP as TRAP_SCALARS_HELP,
                                      TRAP_CARRIER_PARAM, TRAP_CARRIER_SETTING, TrapWork, charge_trap_issues,
                                      charge_trap_scalar_names, compensations, surface_compensation_feature,
                                      trapped_materials)
from .renderer import SPACE_CHARGE_FIELD_INFOS
from .solver import CURRENTS_POCKELS_SCHEMA, OPTIONAL_SEEBECK_SCHEMA, SEEBECK_ARRAY, SEEBECK_COUPLING, SEEBECK_SLOT

CURRENTS_TRANSIENT_TYPE_NAME = 'electric_currents_transient'   # = selftests_transient.CURRENTS_TRANSIENT_TYPE_NAME
# = coupling.definitions_acdc.CURRENTS_TRANSIENT_JOULE_NAME (not imported): its create enables the solver's loss window
HEAT_JOULE_COUPLING = 'currents_transient_heat_joule'
PELTIER_COUPLING = 'currents_heat_peltier'   # = physics.heat.solver_fem.PELTIER_COUPLING (not imported)
# electric_currents' Seebeck coefficient Param (the same object: one property of both types)
_SEEBECK_PARAMS = tuple(param for param in DC_MATERIAL_PROPERTIES['currents'] if param.name == SEEBECK_ARRAY)
_SOURCE_SLOTS = {
    SEEBECK_SLOT: ('K/m', 'grad T per element, one (d, n_elements) array, or at the element corners (d + 1, d, '
                          'n_elements) (kept on the host); with the material '
                          'seebeck it adds the Seebeck current -sigma_dc S grad T (the load -int sigma S grad T . grad '
                          'v on every sub-step until the next transfer). Written by heat_currents_seebeck; each transfer '
                          'replaces it.'),
    RESISTIVITY_CHANGE_SLOT: ('1', PIEZORESISTIVE_SLOT_TEXT + ' The operators are rebuilt and refactorised at the '
                                   'next sub-step (each transfer).'),
    **PYROELECTRIC_TRANSIENT_SLOT_DOC, **LIGHT_SLOT_DOC}
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_BOUNDARY_FEATURES = frozenset({'ground', 'terminal'})
_WAVEFORM_FEATURES = ('terminal', 'current_source', CURRENT_DENSITY_FEATURE, TEMPERATURE_CHANGE_FEATURE,
                      IMPRESSED_CURRENT_FEATURE, LIGHT_INTENSITY_FEATURE)
_DRIVEN = ('voltage', 'current')   # terminal drives with a value and a waveform
# The 'linear' job: one real symmetric factor per operator scale c0 / dt (magnetic.circuit.RecycledFactor(real=True):
# LDL^T, kept in an LRU); Automatic on the gpu backend with nvmath-python a double cuDSS factor, else host SuperLU.
CURRENTS_TRANSIENT_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                            setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                            auto_back_ends={TRIANGLE_MESH: 'cudss', TETRAHEDRON_MESH: 'cudss'})
_OPERATOR_PROPERTY_NAMES = ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz', 'eps_dc', 'eps_dc_xx',
                            'eps_dc_yy', 'eps_dc_zz', *DISPERSION_ARRAYS)
# ferroelectric Newton work per step of the estimates (solver_transient_fem: NEWTON_ITERATIONS_GUESS factorisations and
# solves; model evaluations = iterations + 1 start + line-search halvings) and model sub-increments per evaluation
_FERRO_EVALUATIONS_PER_ITERATION = 1.5
_FERRO_SUBSTEPS_GUESS = 100
_CONDUCTIVITY_NAMES = _OPERATOR_PROPERTY_NAMES[:4]
# the capacitance operator's (eps_dc_loss: with fit_dispersion it sets the relaxations' share of the permittivity)
_PERMITTIVITY_NAMES = (*_OPERATOR_PROPERTY_NAMES[4:8], 'relaxation_delta_eps', 'eps_dc_loss')


# ---- settings ----
_GEOMETRY_PARAM = geometry_param(
    'currents in the (x, y) plane of a slab `thickness` deep (terminal currents in A)',
    'currents in (r, z) planes of a body of revolution; terminal currents, joule_loss and the energies are whole '
    'rings',
    'currents flow in the drawing plane; results are those of the out-of-plane thickness.',
    'Currents flow in the (r, z) plane; results are those of the whole ring.')
_TIME_STEP_PARAM = Param(
    'time_step', 'float', 1e-6, label='Time step', unit='s', min=0.0, min_exclusive=True,
    help='Step of the time scheme (dt_limit) and the largest sub-step: the steps land on the corners of the terminal '
         'and current-source waveforms and of an external circuit (PULSE / PWM edges, PWL points, the SIN delay, '
         'switching events; backward Euler restarts after each). Resolve the relaxation times of interest: a '
         'homogeneous lossy medium relaxes with tau = eps0 eps_dc / sigma_dc, two layers in series (Maxwell-Wagner) '
         'with tau = eps0 (eps1 d2 + eps2 d1) / (sigma1 d2 + sigma2 d1); backward Euler needs ~50 steps per tau for '
         '1 %, BDF2 ~10. Each distinct step length is one factorisation (kept: time_step operators first).',
    tip='Length of one time step. Use several steps per charging or relaxation time of the device.')
_TIME_SCHEME_PARAM = Param(
    'time_scheme', 'choice', 'backward_euler', label='Time scheme', choices=BDF_SCHEMES,
    choice_labels=(('backward_euler', 'Backward Euler (first order)'),
                   ('bdf2', 'Second-order backward differences')),
    help="'backward_euler': first order, strongly damped (numerical_dissipation > 0); 'bdf2': variable-step "
         'second-order backward differences. Both restart by two backward-Euler steps after the initial state and '
         'every waveform corner or switching event (an ideal edge makes the potential jump), the first of them '
         'never error-judged. An external circuit steps with the same scheme.',
    tip='How the time steps are taken. Backward Euler is robust; the second-order scheme is more accurate for the '
        'same step.')


def _step_params():
    """circuit_step_params with this type's help: adaptive steps here also work without a circuit (the local error
    of the potential at the free nodes, the dispersion pole states and the ferroelectric polarisation)."""
    adaptive, tolerance = circuit_step_params()
    return (replace(adaptive, help=(
                'False: every step is time_step, shortened only to land on the waveform / circuit corners and '
                'switching events (backward Euler restarts after each). True: the step length follows the local '
                'truncation error of the potential at the free nodes, of the dispersion pole states and of the '
                'ferroelectric polarisation (and, with an external circuit, of its charges and fluxes and the '
                'terminal potentials) against time_tolerance (core.time_stepping.StepController: '
                'rejected steps are retaken shorter, growth at most x2), time_step being the largest step, landing on '
                'the same corners; steps other than landings are rounded down to time_step / 2^k, so the few step '
                'lengths reuse their kept factors. Works with or without an external circuit.'),
                    tip='Let the solver choose shorter steps where the potential changes fast (switching edges) and '
                        'longer ones elsewhere, up to the time step.'),
            replace(tolerance, help=(
                'Relative local-error tolerance of an adaptive step on the potential and the pole states (absolute '
                'floor 1e-6 V), the ferroelectric P (floor 1e-6 ferro_ps) and, with an external circuit, its charges, '
                'fluxes and currents: a step whose error norm exceeds 1 is '
                'retaken shorter. Above 0.1 the run warns: it is coarse in time and the result can be far off. Unused '
                'with a fixed step.')))


_INITIAL_PARAM = Param(
    'initial', 'choice', 'rest', label='Initial state', choices=INITIAL_STATES,
    choice_labels=(('rest', 'At rest (zero potential)'), ('stationary', 'Direct-current state at the start')),
    help="'rest': V = 0 everywhere at the study start; the drives switch on with the first step (a voltage "
         "terminal is an ideal step from 0, its displacement current a large first-step spike); an external circuit "
         "starts from its IC= values (0 without). 'stationary': the "
         'DC conduction solution -div(sigma_dc grad V) = q at the drives\' start values (no displacement current '
         'before t0): needs sigma_dc > 0 in every window element (a run error otherwise; an insulator leaves its '
         'potential undetermined). With an external circuit the circuit is closed through its terminals at its DC '
         'operating point at the sources\' start (transient) values: inductors shorted, capacitors open, diodes / '
         'switches / transistors by Newton; that state (capacitor charges, inductor currents, switch states) is '
         'where its transient starts, so a DC-biased network stays flat until a source changes. IC= values in the '
         "netlist are refused then (they would be ignored; with 'rest' the circuit starts from them). A circuit "
         'without a DC operating point (a floating node, a loop of voltage sources and inductors) fails at the start.',
    tip='Where the run starts: everything at zero volts, or the steady direct-current state of the drives (and of '
        'an attached circuit) at the start time.')
_THICKNESS_PARAM = Param(
    'thickness', 'float', 1.0, label='Out-of-plane thickness', unit='m', min=0.0, min_exclusive=True,
    visible_if=(('geometry', ('planar',)),),
    help='2D planar runs: terminal currents, joule_loss and the energies are those of a slab this thick (the '
         'per-metre values x thickness). Ignored when axisymmetric (whole rings) and in 3D.',
    tip='Depth of the drawn cross-section along z; terminal currents are those of this thickness.')
_NONLINEAR_PARAMS = (
    Param('nonlinear_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='Ferroelectric materials (ferro_ps > 0): relative change of the potential of a full Newton step that '
               'ends a time step (with an external circuit its port currents must settle too). A step that does not '
               'lower the residual norm enough is halved (line search); a step that does not converge in '
               'nonlinear_max_iterations is retaken shorter. Materials whose sigma_dc or eps_dc depends on the field '
               'strength: relative error of the current they carry in the step (its element field then changes by < '
               '1e-3). Without either every step is one linear solve.',
          tip='Accuracy of each step with ferroelectric or field-dependent materials; keep the default.'),
    Param('nonlinear_max_iterations', 'int', 50, label='Newton iteration limit', unit='1', min=1,
          help='Ferroelectric and field-dependent materials: Newton iterations per step (each one factorisation and '
               'solve) after which the step is retaken shorter; the run stops where the shortest step fails too.',
          tip='Most Newton iterations per step before the step is retried shorter.'),
)
_SETTINGS = (_GEOMETRY_PARAM, _TIME_STEP_PARAM, _TIME_SCHEME_PARAM, *_step_params(), _INITIAL_PARAM, _THICKNESS_PARAM,
             DISCRETIZATION_PARAM, *DISPERSION_FIT_SETTINGS, *_NONLINEAR_PARAMS, FERRO_MODEL_PARAM,
             TRAP_CARRIER_PARAM)


# ---- feature callbacks ----
def _boundary_entities(ctx, selection):
    """Mesh edges (triangles) or faces (tetrahedra) of a boundary selection (outer faces, object outlines)."""
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return ctx.boundary_faces(selection.entities)
    return ctx.boundary_edges(selection.entities)


def _waveform(values):
    """The feature's waveform text, None when empty (a constant value)."""
    text = str(values.get('waveform') or '').strip()
    return text or None


def _apply_ground(ctx, solver, feature_spec, values, selection):
    return solver.add_ground(feature_spec.name, _boundary_entities(ctx, selection))


def _series_table(solver, name, keys, units):
    """'table' of one boundary's series: a row [time, <keys>] per accepted sub-step (and the initial state), the latest
    values as top-level keys, the time list as 'times'."""
    series = solver.terminal_series()
    times = series.get('times', [])
    columns = [series.get(f'{name}_{key}', [math.nan] * len(times)) for key in keys]
    rows = [[time, *(column[index] for column in columns)] for index, time in enumerate(times)]
    latest = {key: (column[-1] if column else math.nan) for key, column in zip(keys, columns)}
    return {'kind': 'table', 'columns': ['time', *keys], 'units': ['s', *units], 'rows': rows, 'feature': name,
            'times': list(times), 'time': solver.time, **latest}


def _ground_result(session, solver, ground, feature_spec, options):
    return _series_table(solver, ground.name, ('current',), ('A',))


def _contact_layer_result(session, solver, layer, feature_spec, options):
    """The film's series: [time, current, loss, energy] per accepted sub-step."""
    return _series_table(solver, layer.name, TRANSIENT_FILM_SCALAR_KEYS, TRANSIENT_FILM_UNITS)


def _current_shell_result(session, solver, shell, feature_spec, options):
    """The shell's series: [time, loss, energy] per accepted sub-step."""
    return _series_table(solver, shell.name, SHELL_SCALAR_KEYS, SHELL_SCALAR_UNITS)


def _apply_terminal(ctx, solver, feature_spec, values, selection):
    """A terminal of the drive; the value (voltage / current, the waveform's scale) of a voltage / current drive
    follows a reused sweep build."""
    drive = values['drive']
    value = values[drive] if drive in _DRIVEN else 0.0
    terminal = solver.add_terminal(feature_spec.name, _boundary_entities(ctx, selection), drive, value,
                                   _waveform(values) if drive in _DRIVEN else None)
    if drive in _DRIVEN:
        ctx.follow_parameters(feature_spec.params, values, (drive,),
                              lambda level: solver.set_terminal_value(terminal, level), solver,
                              f"feature '{feature_spec.name}'")
    return terminal


def _terminal_result(session, solver, terminal, feature_spec, options):
    return _series_table(solver, terminal.name, TRANSIENT_TERMINAL_KEYS, TRANSIENT_TERMINAL_UNITS)


def _apply_current_source(ctx, solver, feature_spec, values, selection):
    return solver.add_current_source(feature_spec.name, ctx.domain_mask(selection.entities), values['current_density'],
                                     _waveform(values))


def _apply_current_density(ctx, solver, feature_spec, values, selection):
    return apply_current_density(ctx, solver, feature_spec, values, selection, waveform=_waveform(values))


def _current_density_result(session, solver, source, feature_spec, options):
    """The boundary current's series: [time, voltage, current, power] per accepted sub-step."""
    return _series_table(solver, source.name, TRANSIENT_SOURCE_KEYS, TRANSIENT_SOURCE_UNITS)


def _apply_temperature_change(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    return solver.add_temperature_change(feature_spec.name, mask, ctx.eval_field(values['delta_T'], mask=mask),
                                         _waveform(values))


def _apply_compensation(ctx, solver, feature_spec, values, selection):
    if values['time_constant'] is None:
        raise ValueError(f"surface compensation '{feature_spec.name}' needs a time constant")
    return solver.add_surface_leak(feature_spec.name, _boundary_entities(ctx, selection), values['time_constant'])


def _compensation_result(session, solver, leak, feature_spec, options):
    return _series_table(solver, leak.name, TRANSIENT_LEAK_KEYS, TRANSIENT_LEAK_UNITS)


def _source_result(session, solver, source, feature_spec, options):
    """The source's whole-device current [A] at the latest accepted time (level x int dV of its elements)."""
    current = source.total * source.level(solver.time)
    return {'kind': 'table', 'columns': ['feature', 'current'], 'units': ['', 'A'],
            'rows': [[source.name, current]], 'current': current, 'time': solver.time}


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"probe '{feature_spec.name}' needs exactly one point object, got {len(selection.objects)}")
    name = selection.objects[0]
    point = ctx.point_position(name) if ctx.domain.grid_kind == TETRAHEDRON_MESH else ctx.point(name)
    return solver.add_probe_at(point, values['component'])


_PROBE_UNITS = {'V': 'V', 'E_abs': 'V/m', 'J_abs': 'A/m^2', 'J_cond_abs': 'A/m^2', 'J_disp_abs': 'A/m^2', 'E_x': 'V/m',
                'E_y': 'V/m', 'E_z': 'V/m', 'P_abs': 'C/m^2', 'P_x': 'C/m^2', 'P_y': 'C/m^2', 'P_z': 'C/m^2'}


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=_PROBE_UNITS[probe.field_component])


# ---- validation (CPU only) ----
def _unknowns(mesh, settings_values) -> int:
    """Lagrange dofs of a Triangle- / TetrahedronMeshEstimate (nodes, + edges for P2; held dofs not taken out)."""
    return int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(settings_values) == 2 else 0)


def _enabled(physics_spec, feature_type) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == feature_type]


def _params(feature) -> dict:
    return feature.params if isinstance(feature.params, dict) else {}


def _has_reference(vctx, physics_spec) -> bool:
    """An enabled ground, voltage-driven terminal, infinite_elements (ground at infinity) or antiperiodic
    periodic_condition (no constant mode): the potential's reference."""
    if has_infinite_elements(physics_spec) or antiperiodic_cut(vctx, physics_spec):
        return True
    return bool(_enabled(physics_spec, 'ground')) or any(_params(feature).get('drive', 'voltage') == 'voltage'
                                                          for feature in _enabled(physics_spec, 'terminal'))


def _heat_coupled(spec, physics_spec) -> bool:
    """An enabled currents_transient_heat_joule reads this physics (its loss window is accumulated)."""
    return any(coupling.enabled and coupling.type == HEAT_JOULE_COUPLING and coupling.source == physics_spec.name
               for coupling in spec.couplings)


def _seebeck_coupled(spec, physics_spec) -> bool:
    """An enabled heat_currents_seebeck writes this physics' temperature_gradient slot."""
    return any(coupling.enabled and coupling.type == SEEBECK_COUPLING and coupling.target == physics_spec.name
               for coupling in spec.couplings)


def _peltier_coupled(spec, physics_spec) -> bool:
    """An enabled currents_heat_peltier reads this physics (its S J window is accumulated)."""
    return any(coupling.enabled and coupling.type == PELTIER_COUPLING and coupling.source == physics_spec.name
               for coupling in spec.couplings)


def _field_read_rate(context, physics_spec) -> float:
    """Element-field publishes per step (the solver publishes on the first read after an accepted step): 1 with an
    element probe (any component but V), an enabled coupling reading the physics other than the heat / Peltier windows
    (those take their own windows) or a material expression of its state fields (re-evaluated per step); else the
    force_calculation evaluations (sum of 1 / every_n_steps, at most 1); 0 without a per-step reader."""
    name = physics_spec.name
    if any(str(_params(feature).get('component', 'V')) != 'V' for feature in _enabled(physics_spec, 'probe')):
        return 1.0
    if any(coupling.enabled and coupling.source == name and coupling.type not in (HEAT_JOULE_COUPLING, PELTIER_COUPLING)
           for coupling in context.spec.couplings):
        return 1.0
    own = frozenset(expression for expression, (physics, _) in state_field_names(context.spec, context.registry).items()
                    if physics == name)
    for material, property_name in dynamic_material_values(context.spec, context.registry):
        try:
            if not referenced_names(material.properties[property_name]).isdisjoint(own):
                return 1.0
        except ExpressionError:   # reported by validate
            continue
    rate = 0.0
    for feature in _enabled(physics_spec, FORCE_FEATURE):
        every = _params(feature).get(EVERY_PARAM, 1)
        rate += 1.0 / max(int(every) if isinstance(every, int) and not isinstance(every, bool) else 1, 1)
    return min(rate, 1.0)


def _has_circuit(physics_spec) -> bool:
    return bool(_enabled(physics_spec, EXTERNAL_CIRCUIT_FEATURE))


def _circuit_ic_issues(physics_spec, parameters) -> list:
    """initial 'stationary': an external circuit starts from its coupled DC operating point, so C / L IC= values
    (which it would ignore) are errors (core.circuit_transient's rule for 'operating_point'); a netlist that does not
    parse is the feature's own issue."""
    from ...core.circuit import ic_elements, parse_netlist
    issues = []
    for feature in _enabled(physics_spec, EXTERNAL_CIRCUIT_FEATURE):
        try:
            ic = ic_elements(parse_netlist(netlist_text(_params(feature), parameters), feature.name,
                                           reported_elsewhere()))
        except (ValueError, TypeError):
            continue
        if ic:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{', '.join(ic)} set IC=, but initial 'stationary' starts the circuit from its DC "
                                "operating point (IC= would be ignored): drop IC= or use initial 'rest'"))
    return issues


def _validate_transient(vctx, physics_spec, settings_values):
    """Axisymmetric on tetrahedra (error) and the axis rules, a reference (ground, voltage
    terminal, infinite elements or an antiperiodic cut; error without), initial 'stationary' beside an external
    circuit with IC= values or without any conducting material (errors), boundary conflicts, scipy, a cusolver_qr
    node (error), the host direct size limits, the materials' dielectric dispersion (definition_ac.dispersion_issues
    with time_domain: eps_dc_loss and Cole-Cole / Havriliak-Negami relaxations are errors, element- / state-varying
    relaxation_tau / drude_tau warnings; with fit_dispersion definition_dispersion_fit.dispersion_fit_issues: the band,
    the fits and the drives' frequencies), the ferroelectric parameters (definition_ferroelectric.ferroelectric_issues),
    E_z / P_z probes in 2D (errors) and mirror faces (definition_ac.mirror_issues)."""
    path = ('physics', physics_spec.name)
    if (settings_values or {}).get(FIT_SETTING):
        issues = dispersion_fit_issues(vctx, physics_spec, settings_values, _study_duration(
            vctx.spec, vctx.registry, vctx.parameters), _sources(vctx.spec, physics_spec, vctx.parameters))
    else:
        issues = list(dispersion_issues(vctx, time_domain=True))
    issues.extend(ferroelectric_issues(vctx))
    issues.extend(_field_law_issues(vctx, physics_spec))
    issues.extend(pyroelectric_issues(vctx, physics_spec))
    issues.extend(photovoltaic_issues(vctx, physics_spec, trapped_materials(vctx, settings_values)))
    issues.extend(charge_trap_issues(vctx, physics_spec, settings_values, sorted({
        material.name for material, law in field_laws(vctx.spec, vctx.registry, physics_spec.name) if law.solved}),
        PHOTOVOLTAIC_ARRAYS))
    mesh = vctx.mesh
    axisymmetric = is_axisymmetric(settings_values)
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH and axisymmetric:
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model; use 'planar' in 3D"))
    elif axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, CURRENTS_TRANSIENT_TYPE_NAME))
    if not _has_reference(vctx, physics_spec):
        issues.append(Issue('error', path, 'no ground, voltage-driven terminal, infinite elements or antiperiodic '
                                           'condition: the potential has no reference; add a ground feature'))
    if (settings_values or {}).get('initial') == 'stationary':
        issues.extend(_circuit_ic_issues(physics_spec, vctx.parameters))
        if not selected_material_sets(vctx, _CONDUCTIVITY_NAMES):
            issues.append(Issue('error', path, "initial 'stationary' is the DC conduction state, but no material sets "
                                               'sigma_dc (0 everywhere: the potential is undetermined); use '
                                               "'rest' or give the materials a conductivity"))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path))
    issues.extend(mirror_issues(vctx, physics_spec, _BOUNDARY_FEATURES))
    if not vctx.spec.is_3d:
        for feature in _enabled(physics_spec, 'probe'):
            if str(_params(feature).get('component', 'V')).endswith('_z'):
                issues.append(Issue('error', feature_path(physics_spec, feature), 'E_z / P_z exist in 3D runs only '
                                    '(2D fields are x and y; axisymmetric: r and z)'))
    if not scipy_available():
        issues.append(Issue('error', path, f'{CURRENTS_TRANSIENT_TYPE_NAME} assembles on the host with scipy: pip '
                                           'install scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {CURRENTS_TRANSIENT_TYPE_NAME} "
                                           'factorises host matrices: use a host direct or cuDSS back end, or '
                                           'Automatic'))
    if mesh is not None and mesh.kind in _GRIDS and superlu_sized(vctx, physics_spec,
                                                                          _unknowns(mesh, settings_values)):
        unknowns = _unknowns(mesh, settings_values)
        three_d = mesh.kind == TETRAHEDRON_MESH
        limit, warn = ((SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS) if three_d
                       else (SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS))
        if unknowns > limit:
            issues.append(Issue('error', path, f'{unknowns:,} unknowns exceed the {limit:,} limit of the host direct '
                                               'solver: coarsen the mesh, use linear elements or run on the gpu with '
                                               f'cuDSS, or take {host_library_remedy()}'))
        elif unknowns > warn:
            issues.append(Issue('warning', path, f'{unknowns:,} unknowns: each host direct factor (one per distinct '
                                                 'step length, a few kept) needs many GB; consider cuDSS on the gpu '
                                                 f'backend or {host_library_remedy()}'))
    return issues


def _field_law_issues(vctx, physics_spec) -> list:
    """sigma_dc / eps_dc of the physics' own |E| (model.field_laws): a warning where a time step takes them from the
    step before; where the physics solves an eps_dc, a warning at force_calculation (E . D / 2 is no energy there)."""
    issues, solved = [], []
    for material, law in field_laws(vctx.spec, vctx.registry, physics_spec.name):
        if law.solved:
            solved.append((material.name, law.property_name))
            continue
        issues.append(Issue('warning', ('material', material.name),
                            f"{law.property_name} depends on |E| of '{physics_spec.name}' and every time step uses its "
                            f'value from the step before, because {law.reason}. With a strong dependence that is right '
                            'only for time steps much shorter than the charging time; a run warns when the value '
                            'changes by more than 10 % in one step'))
    names = ', '.join(name for name, property_name in solved if property_name == 'eps_dc')
    if names:
        issues.extend(Issue('warning', feature_path(physics_spec, feature),
                            'the stress uses the energy density E . D / 2, which is wrong in a material whose eps_dc '
                            f'depends on the field ({names}): right only where the body does not touch it')
                      for feature in _enabled(physics_spec, FORCE_FEATURE))
    return issues


def _settings_of(vctx, physics_spec):
    """Resolved settings of the physics (None when they do not resolve: the settings checks report that)."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return vctx.values(vctx.registry.physics_type(physics_spec.type).settings, settings)


def _waveform_issues(vctx, physics_spec, feature_spec, values):
    """The waveform text parses as a SPICE source (error otherwise; the steppers land on every PULSE / PWM corner); an
    undersampled PWM is refused unless overridden (core.circuit_sources)."""
    text = _waveform(values)
    if text is None or (feature_spec.type == 'terminal' and values.get('drive') not in _DRIVEN):
        return []
    return source_text_issues(vctx, text, feature_spec.name, feature_path(physics_spec, feature_spec))


def _validate_terminal(vctx, physics_spec, feature_spec, values):
    return validate_circuit_drive(vctx, physics_spec, feature_spec, values) + _waveform_issues(vctx, physics_spec,
                                                                                               feature_spec, values)


def _validate_temperature_change(vctx, physics_spec, feature_spec, values):
    """_waveform_issues; a warning without a waveform (a constant temperature change drives no current)."""
    issues = _waveform_issues(vctx, physics_spec, feature_spec, values)
    if _waveform(values) is None:
        issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                            'a constant temperature change drives no current (the initial state is screened): give a '
                            'waveform, e.g. PWL(0 0 1 1)'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """PotentialTransientFEMPhysics with the build's 'linear' runtime, the model mirror planes (first: every later
    feature reads them), its periodic conditions and contact layers (before the grounds / terminals: the films split
    the dofs) and the materials' pole tables; with fit_dispersion the band of the fits."""
    from .solver_ac_fem import validated_check   # lazy: the solvers import cupy
    from .solver_transient_fem import PotentialTransientFEMPhysics
    duration = _study_duration(ctx.spec, ctx.registry, ctx.parameters)
    fit = resolved_fit(values, duration)
    solver = PotentialTransientFEMPhysics(
        ctx.domain, values['time_step'], discretization=values[DISCRETIZATION_SETTING],
        axisymmetric=is_axisymmetric(values), thickness=values['thickness'], time_scheme=values['time_scheme'],
        adaptive_time_step=values[ADAPTIVE_TIME_STEP_SETTING], time_tolerance=values[TIME_TOLERANCE_SETTING],
        initial=values['initial'], host_solver=ctx.solvers(physics_spec.name)['linear'],
        nonlinear_tolerance=values['nonlinear_tolerance'],
        nonlinear_max_iterations=values['nonlinear_max_iterations'], ferroelectric_model=values[FERRO_MODEL_SETTING],
        dispersion_fit=fit, trap_carrier=values[TRAP_CARRIER_SETTING])
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)
    apply_contact_layers(ctx, physics_spec, solver, 'transient')
    apply_pole_tables(ctx, solver)
    hand_material_parts(ctx, physics_spec, solver)
    if fit is not None and any(fitted_pole_count(fit, region.properties, ctx.parameters) != (0, 0)
                               for region in ctx.material_regions):
        for message, consequence in fit_refusals(fit, _sources(ctx.spec, physics_spec, ctx.parameters),
                                                 duration):   # as the validation
            validated_check(ctx.domain).refuse(f"physics '{physics_spec.name}': {message}", consequence)
    return solver


def _steps_in_time(settings_values):
    """Always: backward Euler / BDF2 with dt_limit = time_step."""
    return True


def _study_duration(spec, registry, parameters):
    """Resolved time_dependent duration [s] of the model's study, None when it has none or does not resolve."""
    study = spec.study
    try:
        params = registry.study_type(study.type).params
        values = resolve_values(params, study.settings if isinstance(study.settings, dict) else {}, parameters)
    except (KeyError, ValueError, TypeError):   # reported by validate
        return None
    duration = values.get('duration')
    return float(duration) if isinstance(duration, (int, float)) and duration > 0 else None


def _sources(spec, physics_spec, parameters, lights_only=False) -> list:
    """SourceSpecs of the enabled features' waveforms, of the coupled lights (em_modes_currents_light) and of the
    external circuit's sources and time-controlled switches (raw params at the parameters; text that does not parse
    is left out: validation reports it); lights_only: of the light_intensity features and coupled lights."""
    from ...core.circuit_netlist import parse_netlist
    sources = []
    for name, text in mode_light_waveforms(spec, physics_spec):
        try:
            sources.append(parse_source(with_numbers(text, 'braces', parameters).split(), name, reported_elsewhere()))
        except (ValueError, TypeError):
            continue
    for feature in physics_spec.features:
        if not feature.enabled or (lights_only and feature.type != LIGHT_INTENSITY_FEATURE):
            continue
        params = _params(feature)
        try:
            if feature.type in _WAVEFORM_FEATURES and (feature.type != 'terminal' or
                                                       params.get('drive', 'voltage') in _DRIVEN):
                text = _waveform(params)
                if text is not None:
                    sources.append(parse_source(with_numbers(text, 'braces', parameters).split(), feature.name,
                                                reported_elsewhere()))
            elif feature.type == EXTERNAL_CIRCUIT_FEATURE:
                netlist = parse_netlist(netlist_text(params, parameters), feature.name, reported_elsewhere())
                sources.extend(element.source for element in netlist.elements
                               if element.kind in 'VIS' and element.source is not None)
        except (ValueError, TypeError):
            continue
    return [source for source in sources if not source.is_constant]


def _breakpoint_count(spec, physics_spec, duration, parameters) -> int:
    """Waveform / circuit corners inside the study (each costs a landing step and up to two operators), 0 without a
    duration."""
    if duration is None:
        return 0
    count = 0
    for source in _sources(spec, physics_spec, parameters):
        try:
            count += int(source.breakpoints(0.0, duration).size)
        except ValueError:   # a window over the waveform's period limit
            continue
    return count


def _terminal_count(physics_spec, feature_type) -> int:
    return len(_enabled(physics_spec, feature_type))


def _estimated_fit(settings_values, context):
    """DispersionFit of the estimates, None without fit_dispersion or where validate refuses its band."""
    try:
        return resolved_fit(settings_values, _study_duration(context.spec, context.registry, context.parameters))
    except ValueError:
        return None


def _pole_counts(spec, parameters, mesh, dofs, entries, local, fit=None) -> dict:
    """Estimated pole terms of the dielectric dispersion (solver: dispersion_transient.transient_poles) of the
    selected materials (library merged): one Debye term per material setting relaxation_delta_eps, one per row of its
    debye_poles / lorentz_poles, one Drude term when it sets drude_tau and sigma_dc; each over the material's painted
    share of the mesh (fem.diffusion.painted_fraction, 1 without the counts): grouped (share x dofs, share x entries)
    when its time constant is a plain number, broken (one dof set per element: share x elements x local dofs, x local
    entries per dof) when relaxation_tau / drude_tau varies; with the DispersionFit `fit` one grouped Debye term per
    relaxation of a fitted eps_dc_loss or fractional relaxation (fitted_pole_count), which share one term dof map per
    fit and keep a weight per element and axis each (counted in the rows). {'dofs', 'entries', 'rows' (element rows x
    local of the term dof maps), 'elements' (term elements), 'terms'}."""
    counts = dict(dofs=0.0, entries=0.0, rows=0.0, elements=0.0, terms=0)
    elements = float(mesh.n_elements)
    axes = 3 if local in (4, 10) else 2
    for material, properties, _ in spec_merged_materials(spec):
        if properties is None or not material.selection:
            continue
        share = painted_fraction(mesh, [material.name])
        fitted = (0, 0) if fit is None else fitted_pole_count(fit, properties, parameters)
        for count in filter(None, fitted):
            counts['terms'] += count
            counts['elements'] += count * share * elements
            counts['rows'] += share * elements * (local + axes * count)
            counts['dofs'] += count * share * dofs
            counts['entries'] += count * share * entries
        terms = []   # (count, time constant name or None)
        if properties.get('relaxation_delta_eps') is not None and not fitted[1]:
            terms.append((1, 'relaxation_tau'))
        for name in ('debye_poles', 'lorentz_poles'):
            rows = properties.get(name)
            if isinstance(rows, (list, tuple)) and rows:
                terms.append((len(rows), None))
        if properties.get('drude_tau') is not None and properties.get('sigma_dc') is not None:
            terms.append((1, 'drude_tau'))
        for count, time_name in terms:
            broken = time_name is not None and plain_number(properties.get(time_name), parameters) is None
            term_elements = share * elements
            counts['terms'] += count
            counts['elements'] += count * term_elements
            counts['rows'] += count * term_elements * local
            if broken:
                counts['dofs'] += count * term_elements * local
                counts['entries'] += count * term_elements * local * local
            else:
                counts['dofs'] += count * share * dofs
                counts['entries'] += count * share * entries
    return counts


def _memory_estimate(settings_values, mesh, context):
    """Host: transient_memory_items (G, C, their reductions and one summed operator per kept factor, the assembly's
    element blocks, dof vectors and the potential history, element results, the post-processing's kept element
    geometry (ElementRuleCache) and one chunk, the circuit's
    port responses, the terminal series over the study, the periodic ties, the heat coupling's loss window, the
    dielectric dispersion's pole terms (_pole_counts) and its evaluation per build (definition_ac.dispersion_items),
    the ferroelectric term over the hysteretic elements (definition_ferroelectric.ferroelectric_element_count; its
    Newton tangent is the one kept factor then), the thermoelectric ports (the Seebeck terms of a heat_currents_seebeck
    target and the load's temporaries, fem.diffusion.gradient_load_estimates; the S J window of a currents_heat_peltier
    source) and a piezoresistive target's kept tensor plus definition.piezoresistive_memory; the infinite_elements
    feature books its own items; with ferroelectrics the CG vectors of the tangents' kept-factor re-solves:
    magnetic.circuit.kept_factor_krylov_item), kept_factor_count
    real LDL^T factors (float64
    SuperLU at its counted fill; MUMPS / PARDISO scaled; cuDSS: harmonic_direct.cudss_ldlt_items per factor);
    device: the float32 element state."""
    from .solver_transient_fem import kept_factor_count, transient_memory_items   # lazy: the solver imports cupy
    from ..magnetic.circuit import kept_factor_krylov_item, newton_reuse_tolerance
    three_d = mesh.kind == TETRAHEDRON_MESH
    dimensions = 3 if three_d else 2
    dofs = _unknowns(mesh, settings_values)
    elements = int(mesh.n_elements)
    order = element_order(settings_values)
    entries = int(round(lagrange_entries_per_dof(mesh, order) * dofs))
    local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
    physics_spec = context.physics_spec
    scheme = settings_values['time_scheme']
    adaptive = bool(settings_values[ADAPTIVE_TIME_STEP_SETTING])
    corners = _has_circuit(physics_spec) or bool(_sources(context.spec, physics_spec, context.parameters))
    ferro_elements = ferroelectric_element_count(context.spec, mesh)
    law_item = field_law_memory_item(context, mesh, order)
    traps = TrapWork(context.spec, settings_values, mesh, order)
    factors = kept_factor_count(scheme, adaptive, corners, settings_values['initial'],
                                hysteresis=ferro_elements > 0 or law_item is not None or bool(traps))
    seebeck = _seebeck_coupled(context.spec, physics_spec)
    strained = piezoresistive_coupled(context)
    duration = _study_duration(context.spec, context.registry, context.parameters)
    records = 0 if duration is None else (int(math.ceil(duration / float(settings_values['time_step']))) + 1
                                          + _breakpoint_count(context.spec, physics_spec, duration,
                                                              context.parameters))
    poles = _pole_counts(context.spec, context.parameters, mesh, dofs, entries, local,
                         _estimated_fit(settings_values, context))
    past = (2 if scheme == 'bdf2' else 1) + int(adaptive)
    pyroelectric_points = pyroelectric_point_count(context, past)
    parts = transient_memory_items(dofs, elements, entries, local, dimensions, time_scheme=scheme, adaptive=adaptive,
                                   factors=factors, circuit_ports=circuit_port_count(physics_spec, ('terminal',)),
                                   n_records=records, n_terminals=_terminal_count(physics_spec, 'terminal'),
                                   n_grounds=_terminal_count(physics_spec, 'ground'),
                                   n_boundary_currents=_terminal_count(physics_spec, CURRENT_DENSITY_FEATURE),
                                   n_films=len(enabled_contact_layers(physics_spec)),
                                   n_shells=len(enabled_current_shells(physics_spec)),
                                   periodic=bool(enabled_periodic(physics_spec)),
                                   loss_window=_heat_coupled(context.spec, physics_spec),
                                   pole_dofs=poles['dofs'], pole_entries=poles['entries'],
                                   pole_term_rows=poles['rows'], ferro_elements=ferro_elements,
                                   ferro_vector=settings_values[FERRO_MODEL_SETTING] == 'vector', seebeck=seebeck,
                                   peltier_window=_peltier_coupled(context.spec, physics_spec), strained=strained,
                                   axisymmetric=is_axisymmetric(settings_values),
                                   changing_permittivity=(rebuilt_by_state(context, _PERMITTIVITY_NAMES)
                                                          or moving_mesh_target(context)),
                                   pyroelectric_points=pyroelectric_points)
    kept = f' x {factors} kept step lengths' if factors > 1 else ''
    fill = mesh_factor_entries(mesh, order, dofs, periodic=closed_axes(
        context.physics_spec, 3 if mesh.kind == TETRAHEDRON_MESH else 2))
    symmetric = not traps and not compensations(physics_spec)
    stored = entries * traps.entry_ratio
    factor_items = tuple((f'{label}{kept}', factors * size) for label, size in host_ldlt_factor_items(
        context, 'SuperLU L + U factors (float64, FEM counted fill)', fill * traps.fill_ratio, dofs, stored,
        value_bytes=FLOAT64_BYTES, symmetric=symmetric))
    cudss = cudss_ldlt_estimate_items(context, dofs, stored, _OPERATOR_PROPERTY_NAMES, value_bytes=FLOAT64_BYTES,
                                      dimensions=dimensions, symmetric=symmetric)
    for group in ('run_items', 'external_items'):   # every kept operator holds its own cuDSS factor and copies
        cudss[group] = [(f'{label}{kept}', factors * size) for label, size in cudss[group]]
    host_items = factor_items + parts['host_items'] + dispersion_items(context.spec, elements, dimensions)
    if ferro_elements and newton_reuse_tolerance(settings_values['nonlinear_tolerance']) is not None:
        host_items += (kept_factor_krylov_item(dofs),)   # the Newton tangents re-solved on the kept factor
    if seebeck:   # the load's assembly temporaries, once per transfer
        host_items += gradient_load_estimates(mesh, order, 'Seebeck load temporaries (host float64, per transfer)',
                                              corner_passes=order - 1)[0]
    if pyroelectric_points:
        host_items += gradient_load_estimates(mesh, order,
                                              'pyroelectric load temporaries (host float64, per transfer)')[0]
    host_items += drive_memory_items(context, mesh, order, dofs, entries)
    if traps:
        host_items += traps.memory_items(entries)
    estimate = MemoryEstimate.from_items(parts['device_items'], host_items=host_items, **cudss)
    parts = [estimate]
    if strained:
        parts.append(piezoresistive_memory(mesh))
    if law_item is not None:
        parts.append(law_item)
    return combine(parts) if len(parts) > 1 else estimate


# Host work per accepted sub-step (solver_transient_fem _attempt / _finish / _publish), counted from the code: bytes
# read + written by the numpy / scipy passes, never fitted to seconds
_STEP_CSR_PRODUCTS = 6      # C (history - held), G held, G phi, C rate, C phi, the reduction's restriction
_STEP_DOF_PASSES = 24       # float64 dof vectors: history, held, rhs, prolongation, rate, reactions, sums, series
_STEP_NUMPY_CALLS = 60
_POST_POINTS = {2: 7, 3: 15}   # rule points per element of the post-processing (degree 2 order + axisymmetric)
_POST_PASSES = 6            # float64 passes per rule-point value: gather, gradients, weights, einsums
_CACHED_POST_PASSES = 4     # the same with the geometry kept (ElementRuleCache): gather, reference sums, map, einsums
_GEOMETRY_PASSES = 12       # float64 passes per rule point building the ElementRuleCache (Jacobians, inverses, weights)
# field laws (field_law_iteration), per Newton iteration and law element: float64 passes over its local x local blocks,
# passes over per-element values (law evaluations of slopes and inverse fluxes), numpy calls
_LAW_BLOCK_PASSES = 6
_LAW_EVALUATION_PASSES = 100
_LAW_NUMPY_CALLS = 250
_POST_CHUNK = 20_000        # solver_ac_fem.POST_CHUNK: elements per post-processing block
# per pole dof and step (dispersion_transient: history, step_terms, load, advance, reactions): float64 vector passes,
# pole stiffness products (load, reactions: K c, K q) and numpy calls per term (+ a fixed share)
_POLE_DOF_PASSES = 40
_POLE_CSR_PRODUCTS = 3
_POLE_NUMPY_CALLS = (40, 12)
# per CG iteration of a kept-factor re-solve (magnetic.circuit RecycledFactor): float64 dof vector passes (the update,
# residual, direction, three dots, the norm) and numpy calls besides its CSR product and back-substitution
_CG_VECTOR_PASSES = 12
_CG_NUMPY_CALLS = 10


def _time_estimate(settings_values, mesh, context):
    """Per time step one field solve on a kept factor ('linear' role), the right-hand side, reactions, totals, the
    element fields at the rate something reads them per step (_field_read_rate; else once, at the end of the run;
    their element geometry once per run: ElementRuleCache) (and, read by currents_transient_heat_joule, the loss
    window's grad phi pass), the contact layers'
    film heat in the fields (and the loss window), the dielectric
    dispersion's pole update and its element fields / loss window passes per term element (_pole_counts), with
    ferroelectric materials the Newton per step (a guess of NEWTON_ITERATIONS_GUESS iterations, each a tangent assembly,
    a solve (on a recyclable host factor: magnetic.circuit.kept_factor_newton_work, about one factorisation per step and
    CG re-solves on the kept factor; on cuDSS a factorisation each), and ~1.5 model evaluations of
    _FERRO_SUBSTEPS_GUESS sub-increments per material point and axis, definition_ferroelectric.ferro_substep_values
    passes each: ferroelectric_model) instead of the one solve on a kept factor (field-dependent materials the solver
    takes over: as many iterations, a factorisation each); once per run the factorisations of
    the distinct step lengths (transient_solve_counts: the time_step operators, two per waveform / circuit corner, the
    stationary start) and the extra solves of the corner landings, the stationary start and the circuit port columns.
    An operator following a state (sigma_dc of heat_T), a photoconductivity under a light of a SIN waveform or a moving
    mesh rebuilds and refactorises once per step (a
    guess), a
    piezoresistive target at most once per step (each transfer: the transform, the strained tensors, a rebuild and
    refactorisation); a Seebeck target recomputes its load at most once per step (each transfer) and adds it to every
    right-hand side; a Peltier source shares the heat window's grad phi pass (one of its own without the Joule
    coupling). Adaptive sub-steps and the circuit's own network solves are not priced."""
    from .ferroelectric import QUADRATIC_ROWS   # lazy: the model imports core.kernels
    from .solver_transient_fem import NEWTON_ITERATIONS_GUESS, transient_solve_counts   # lazy: imports cupy
    from ..magnetic.circuit import kept_factor_newton_work, newton_reuse_tolerance
    three_d = mesh.kind == TETRAHEDRON_MESH
    dimensions = 3 if three_d else 2
    order = element_order(settings_values)
    unknowns = float(_unknowns(mesh, settings_values))
    elements = float(mesh.n_elements)
    entries = lagrange_entries_per_dof(mesh, order) * unknowns
    physics_spec = context.physics_spec
    adaptive = bool(settings_values[ADAPTIVE_TIME_STEP_SETTING])
    duration = context.count('duration')
    corners = _breakpoint_count(context.spec, physics_spec, duration, context.parameters)
    counts = transient_solve_counts(0, time_scheme=settings_values['time_scheme'], breakpoints=corners,
                                    initial=settings_values['initial'],
                                    circuit_ports=circuit_port_count(physics_spec, ('terminal',)))
    moving = moving_mesh_target(context)
    rebuilds = (rebuilt_by_state(context, _OPERATOR_PROPERTY_NAMES) or moving
                or light_changes_every_step(context, _sources(context.spec, physics_spec, context.parameters,
                                                                  lights_only=True)))
    csr_entry_bytes = FLOAT64_BYTES + te.INDEX_BYTES
    points = _POST_POINTS[dimensions] * elements
    n_fields = len(transient_field_names(dimensions))
    field_ops = (te.HostStream(_CACHED_POST_PASSES * 2 * (1 + dimensions) * FLOAT64_BYTES * points
                               + 2 * n_fields * FLOAT64_BYTES * elements),
                 numpy_calls(40), te.Transfer(n_fields * FLOAT32_BYTES * elements))
    reads = _field_read_rate(context, physics_spec)
    joule_window = _heat_coupled(context.spec, physics_spec)
    peltier_window = _peltier_coupled(context.spec, physics_spec)
    items = (te.TimeItem('right-hand side, terminal reactions and totals', 'step', 1.0, 'exact',
                         (te.HostStream(_STEP_CSR_PRODUCTS * csr_entry_bytes * entries
                                        + _STEP_DOF_PASSES * FLOAT64_BYTES * unknowns),
                          numpy_calls(_STEP_NUMPY_CALLS)), per_step=True),
             te.TimeItem('element geometry of the post-processing (ElementRuleCache, once per dof map)', 'build',
                         1.0, 'exact', (te.HostStream(_GEOMETRY_PASSES * FLOAT64_BYTES * points),
                                        numpy_calls(30 * max(int(math.ceil(elements / _POST_CHUNK)), 1)))),
             # published on the first read after an accepted step: per step only at the rate of per-step readers
             te.TimeItem('element fields (published on read)', 'step', reads, 'exact', field_ops, per_step=True)
             if reads > 0.0 else
             te.TimeItem('element fields (published on read: once, at the end of the run)', 'step', 1.0, 'exact',
                         field_ops))
    if joule_window or peltier_window:   # _accumulate_windows: one grad phi pass per accepted step
        label = ' and '.join(name for name, present in (('Joule loss', joule_window), ('Peltier S J', peltier_window))
                             if present)
        items += (te.TimeItem(f'{label} window (heat coupling)', 'step', 1.0, 'exact',
                              (te.HostStream(_CACHED_POST_PASSES * (1 + dimensions) * FLOAT64_BYTES * points
                                             + (2 + 4 * dimensions * int(peltier_window)) * FLOAT64_BYTES * elements),
                               numpy_calls(15 + 10 * int(peltier_window))), per_step=True),)
    if moving:   # the charge states of the history points on both geometries, a rule cache each
        points_kept = 2 if settings_values['time_scheme'] == 'bdf2' else 1
        items += (te.TimeItem('moving mesh: element geometry and the history charges (per mesh transfer)', 'step', 1.0,
                              'bounded', (te.HostStream(2 * (_GEOMETRY_PASSES + points_kept * _CACHED_POST_PASSES
                                                             * (1 + dimensions)) * FLOAT64_BYTES * points),
                                          numpy_calls(120 * max(int(math.ceil(elements / _POST_CHUNK)), 1))),
                              per_step=True),)
    n_films = len(enabled_contact_layers(physics_spec))
    passes = reads + int(joule_window)
    if n_films and passes:   # ContactLayerHost._film_heat in _publish (per read), the Joule window: two bincounts, sum
        items += (te.TimeItem('contact layer heat (film loss into q_joule beside the films)', 'step', 1.0, 'bounded',
                              (te.HostStream(passes * (2 + 3 * n_films) * FLOAT64_BYTES * elements),
                               numpy_calls(passes * 8 * n_films)), per_step=True),)
    if _seebeck_coupled(context.spec, physics_spec):   # _seebeck_drive per transfer, its load in every rhs
        _, load_ops = gradient_load_estimates(mesh, order, '', corner_passes=order - 1)
        items += (te.TimeItem('Seebeck load (per heat transfer)', 'step', 1.0, 'bounded', load_ops, per_step=True),
                  te.TimeItem('Seebeck load in the right-hand side and the fields', 'step', 1.0, 'exact',
                              (te.HostStream(2 * FLOAT64_BYTES * unknowns + 6 * dimensions * FLOAT64_BYTES * elements),
                               numpy_calls(8)), per_step=True))
    pyro_features, pyro_coupled = pyroelectric_source_count(context)
    if pyro_features or pyro_coupled:   # PyroelectricDrive: the target's load per transfer, P and b per sub-step
        if pyro_coupled:
            _, load_ops = gradient_load_estimates(mesh, order, '')
            items += (te.TimeItem('pyroelectric load (per heat transfer)', 'step', 1.0, 'bounded', load_ops,
                                  per_step=True),)
        points_read = 3 * (pyro_features + 2 * int(pyro_coupled) + 3)   # blends, sums and the scheme's rate
        items += (te.TimeItem('pyroelectric polarisation and its rate', 'step', 1.0, 'exact',
                              (te.HostStream(points_read * FLOAT64_BYTES * (unknowns + dimensions * elements)),
                               numpy_calls(20 + 4 * pyro_features)), per_step=True),)
    if any(drive_counts(context)):   # ImpressedCurrents.point per sub-step
        items += (te.TimeItem('impressed currents and light', 'step', 1.0, 'exact',
                              drive_step_ops(context, mesh, unknowns), per_step=True),)
    strained = piezoresistive_coupled(context)
    if strained:   # per solid transfer: the transform, the strained tensors and their products in the fields
        items += (te.TimeItem('piezoresistive transfer and conductivity tensors (per solid transfer)', 'step', 1.0,
                              'bounded', (te.HostStream(FLOAT64_BYTES * elements * (
                                  PIEZORESISTIVE_TRANSFORM_VALUES + PIEZORESISTIVE_HOST_VALUES)),
                                          numpy_calls(40)), per_step=True),)
    poles = _pole_counts(context.spec, context.parameters, mesh, unknowns, entries,
                         (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6),
                         _estimated_fit(settings_values, context))
    if poles['terms']:   # _attempt / _finish per step; _publish (per read) and the loss window per term element
        term_points = _POST_POINTS[dimensions] * poles['elements']
        passes = reads + int(joule_window)
        items += (te.TimeItem(f"dielectric dispersion ({poles['terms']} pole terms)", 'step', 1.0, 'exact',
                              (te.HostStream(_POLE_CSR_PRODUCTS * csr_entry_bytes * poles['entries']
                                             + _POLE_DOF_PASSES * FLOAT64_BYTES * poles['dofs']
                                             + passes * _POST_PASSES * 2 * (1 + dimensions) * FLOAT64_BYTES
                                             * term_points),
                               numpy_calls(_POLE_NUMPY_CALLS[0] + _POLE_NUMPY_CALLS[1] * poles['terms'])),
                              per_step=True),)
    ferro_elements = ferroelectric_element_count(context.spec, mesh)
    law_names = list(dict.fromkeys(material.name for material, law in field_laws(
        context.spec, context.registry, physics_spec.name) if law.solved))
    newton = float(NEWTON_ITERATIONS_GUESS) if ferro_elements or law_names else 0.0
    if law_names:   # field_law_iteration per step: element blocks, their assembly and reduction, the laws' values
        local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
        law_elements = painted_fraction(mesh, law_names) * elements
        items += (te.TimeItem('field-dependent materials: Newton assembly and law evaluations', 'step', 1.0, 'guess',
                              (te.HostStream(newton * FLOAT64_BYTES * law_elements
                                             * (_LAW_BLOCK_PASSES * local * local + _LAW_EVALUATION_PASSES)
                                             + newton * 4 * csr_entry_bytes * entries),
                               numpy_calls(int(newton * _LAW_NUMPY_CALLS))), per_step=True),)
    if ferro_elements:   # _ferro_solve per step: tangent blocks / assembly / reduction, model sub-increments
        local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
        rows = ferro_elements * (QUADRATIC_ROWS[dimensions] if order == 2 else 1)
        substeps = (newton + 1.0) * _FERRO_EVALUATIONS_PER_ITERATION * _FERRO_SUBSTEPS_GUESS
        items += (te.TimeItem('ferroelectric Newton: tangent assembly and model evaluations', 'step', 1.0, 'guess',
                              (te.HostStream(newton * (3 * csr_entry_bytes * entries + FLOAT64_BYTES * local * local
                                                       * ferro_elements * 4)
                                             + ferro_substep_values(dimensions, settings_values[FERRO_MODEL_SETTING])
                                             * FLOAT64_BYTES * rows * substeps),
                               numpy_calls(int(newton * 60))), per_step=True),)
    traps = TrapWork(context.spec, settings_values, mesh, order)
    if traps:
        items += (traps.time_item(entries),)
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    system = dict(unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=dimensions, **host)
    reuse = (ferro_elements and not linear_solver_cudss(context.solvers)
             and newton_reuse_tolerance(settings_values['nonlinear_tolerance']) is not None)
    if reuse:   # the Newton tangents: about one factorisation per step, the others CG on the kept factor
        work = kept_factor_newton_work(newton)
        items += (te.TimeItem('ferroelectric Newton: CG products and vectors of the kept-factor re-solves',
                              'iteration', work['products'], 'guess',
                              (te.HostStream(csr_entry_bytes * entries + _CG_VECTOR_PASSES * FLOAT64_BYTES * unknowns),
                               numpy_calls(_CG_NUMPY_CALLS)), per_step=True),)
        linear = context.solver_work('linear', solves=work['solves'], solves_kind='guess', per_step=True,
                                     factorizations=work['factorizations'], factorizations_kind='guess',
                                     factorizations_per_step=True, **system)
    elif traps:
        linear = context.solver_work('linear', **{**system, **traps.solver_work()})
    elif newton:   # field laws, cuDSS (no kept-factor re-solve) or a tolerance below its floor: a factor per iteration
        linear = context.solver_work('linear', solves=newton, solves_kind='guess', per_step=True,
                                     factorizations=newton, factorizations_kind='guess', factorizations_per_step=True,
                                     **system)
    else:
        refactors = rebuilds or strained
        linear = context.solver_work('linear', solves=1.0, solves_kind='guess' if adaptive else 'exact', per_step=True,
                                     factorizations=1.0 if refactors else float(counts['factorizations']),
                                     factorizations_kind=('guess' if rebuilds or adaptive else
                                                          'bounded' if strained else 'exact'),
                                     factorizations_per_step=refactors, **system)
    items += tuple(force_time_items(physics_spec, mesh, context.parameters))
    parts = [te.TimeEstimate(items, dt_limit=float(settings_values['time_step'])), linear]
    if counts['solves']:
        parts.append(context.solver_work('linear', solves=float(counts['solves']), per_step=False,
                                         factorizations=0.0, **system))
    missing = [label for label, present in (
        ('Lagrange assembly and reduction', True),
        ('adaptive sub-steps (counted at time_step)', adaptive),
        ('waveform / circuit corner landings (study duration unknown)',
         duration is None and bool(_sources(context.spec, physics_spec, context.parameters))),
        ('external circuit network solve, switching events, retakes, steps shortened for its transmission lines',
         _has_circuit(physics_spec))) if present]
    parts.append(te.TimeEstimate(not_estimated=tuple(missing)))
    return te.combine(parts)


def _scalar_outputs(settings_values, physics_spec):
    """TRANSIENT_TOTALS, <terminal>_<TRANSIENT_TERMINAL_KEYS> per enabled terminal, <ground>_current per ground,
    <source>_<TRANSIENT_SOURCE_KEYS> per enabled current_density, <layer>_<key> per enabled contact_layer, <shell>_<key>
    per enabled current_shell, exterior_current with infinite_elements."""
    names = list(TRANSIENT_TOTALS)
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'terminal':
            names.extend(f'{feature.name}_{key}' for key in TRANSIENT_TERMINAL_KEYS)
        elif feature.enabled and feature.type == 'ground':
            names.append(f'{feature.name}_current')
    names.extend(current_scalar_names(physics_spec, 'transient'))
    names.extend(contact_layer_scalar_names(physics_spec, 'transient'))
    names.extend(current_shell_scalar_names(physics_spec, 'transient'))
    names.extend(charge_trap_scalar_names(physics_spec, settings_values))
    if has_infinite_elements(physics_spec):
        names.append(EXTERIOR_CURRENT_SCALAR)
    return tuple(names)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    cells = 'tetrahedra' if mesh_kind == TETRAHEDRON_MESH else 'triangles'
    return (f'Finite elements on {cells} ({order}) for the electric potential, stepped in time with one direct solve '
            'per step (several where a material is ferroelectric or depends on the field strength).'
            + open_boundary_solve_text(physics_spec), [])


# ---- texts ----
_WAVEFORM_HELP = (
    "Empty: the constant value. Else a SPICE transient source scaling the value (level(t) = value x waveform(t)): "
    'SIN(vo va freq [td [theta [phase_deg]]]), PWL(t1 v1 t2 v2 ...), PULSE(v1 v2 td tr tf pw per [ncycles]) (all '
    'seven values; ncycles 0 = no end), PWM(vlo vhi freq duty [td [tr [tf [fmod [index [phase_deg]]]]]]) (one pulse '
    'per carrier period, centred in it), or a bare number / DC v (a constant factor); SPICE suffixes f p n u m k meg '
    'g t. Each value may also be an expression of parameters and units in braces, e.g. PWL(0 0 {t_rev} 1 {t_rev + '
    '2*ms} '
    '-1), so a switching time can be swept (inside the braces m is no suffix: write 2*ms). Ideal edges (tr or tf 0) '
    'are left-continuous jumps: the old level holds at the edge time. The steps land on every corner (backward Euler '
    'restarts after it). A normalised waveform (PULSE(0 1 ...)) keeps the value '
    'sweepable.')
_GROUND_DESCRIPTION = (
    'V = 0 on the selected boundaries (outer faces or object outlines / interfaces). Result \'table\': a row [time, '
    'current] per accepted sub-step (the current into the domain there [A], conduction + displacement, whole device, '
    'x 2 per symmetry plane it reaches); also the scalar <feature>_current.')
_TERMINAL_DESCRIPTION = (
    'An electrode on the selected boundaries. drive voltage: V = voltage x waveform(t) held on every node; drive '
    'current: the boundary is one floating equipotential carrying I = current x waveform(t) into the domain; drive '
    'floating: an isolated equipotential with net current 0 whose potential is solved; drive circuit: an '
    'external_circuit feature of this physics sets its current. Grounds and terminals must not touch (a shared mesh '
    "node is a build error). Result 'table': a row [time, " + ', '.join(TRANSIENT_TERMINAL_KEYS) + '] per accepted '
    'sub-step and the initial state (the potential [V] and the current into the domain [A] = conduction + '
    'displacement, whole device: 2D planar x thickness, axisymmetric whole ring; reaching a symmetry plane the '
    'unfolded '
    'terminal, its image in parallel, x 2 per plane, the current drive value too); also scalars <feature>_<key> of '
    'the latest step.')
_SOURCE_DESCRIPTION = (
    'Volume current source q(t) = current_density x waveform(t) [A/m^3] on the selected domains (-div J = q: current '
    'appears there and leaves through the grounds and terminals). Its share on terminal / ground nodes is taken out of '
    "their currents, so terminals + grounds + sources sum to zero. Result 'table': its whole-device current [A] at the "
    'latest step (x 2 per symmetry plane its elements reach).')
_PROBE_DESCRIPTION = ('V (point value), |E|, |J|, |J_cond|, |J_disp|, E per axis or the ferroelectric polarisation P '
                      '(|P|, per axis) (element means; J = J_cond + J_disp, J_disp = d(eps0 eps E)/dt of the time '
                      'scheme '
                      '+ dP/dt) at the point at the end of every study step.')
_SCALARS_HELP = (
    'joule_loss [W]: int sigma_dc |E|^2 at the latest step (with the photoconductivity, without the work of impressed '
    'currents; int J_cond . E with a Seebeck current; with drude_tau '
    'the carriers\' sigma_dc |J_drude / sigma_dc|^2); dielectric_loss [W]: the relaxation / pole losses of the '
    'dielectric dispersion (0 without); '
    'electric_energy [J]: int eps0 eps_dc |E|^2 / 2 (with dispersion eps_inf, plus the energy stored in the '
    'polarisations; an eps_dc of |E|: int E dD); kinetic_energy [J]: the Drude carriers\' tau |J|^2 / (2 sigma_dc) '
    '(0 without); '
    'dissipated_energy [J]: int (joule_loss + dielectric_loss) dt; input_energy [J]: int (sum of terminal V I + '
    'source power) dt, with pyroelectric materials plus the work - int E . dP dV of the heating, with impressed '
    'currents and light plus theirs, - int int J_0 . E dV dt; '
    'numerical_dissipation [J]: input - dissipated - change of electric + kinetic energy (the time '
    'scheme\'s own loss, >= 0 for backward Euler; with ferroelectrics also minus hysteresis_energy; with a '
    'changing permittivity plus the work int E^2 d(eps0 eps) / 2 dV it takes up, on a moving mesh plus the mechanical '
    'work of the field on the moving bodies, either sign); '
    'hysteresis_energy [J]: the polarisation work int int E . dP dV of ferroelectric materials since the start '
    '(trapezoid per step; after whole cycles the hysteresis loss, the loop area x volume; 0 without); per enabled '
    'terminal <terminal>_'
    + ', <terminal>_'.join(TRANSIENT_TERMINAL_KEYS) + ' [V, A]; per ground <ground>_current [A]; with '
    'infinite_elements exterior_current [A]: the current to infinity (conduction + displacement out of the window '
    'through the layer, > 0 out). Whole device: 2D planar x thickness, axisymmetric whole rings, symmetry planes '
    'unfolded (totals and energies x 2 per plane, a terminal / ground x 2 per plane it reaches; input_energy counts '
    'the images of terminals off a plane too, so the energy balance holds). Terminal and ground currents are into the '
    'domain.')
_PHYSICS_DESCRIPTION = (
    'Electric currents in the time domain: -div(sigma_dc grad V) - d/dt div(eps0 eps_dc grad V) = q, conduction and '
    'displacement currents in every material (insulators carry displacement current only; charge relaxation, '
    'Maxwell-Wagner interface charging, capacitive switching transients; with eps_dc an expression of t or another '
    'physics\' field the charge is conserved: an isolated electrode keeps Q = C V, a held one draws V dC/dt), diagonal '
    'tensors per axis (sigma a full '
    'tensor where solid_currents_piezoresistive strains it). Lagrange '
    'elements (setting discretization) on triangles (2D planar with an out-of-plane thickness, or axisymmetric) or '
    'straight tetrahedra (3D); boundaries without a feature are insulating (n . J = 0). Grounds hold V = 0; terminals '
    'are voltage- or current-driven by waveforms (SPICE SIN / PWL / PULSE / PWM), floating, or driven by an external '
    'circuit (SPICE netlist with diodes, switches, transistors); current_density prescribes the normal current density '
    'of a boundary, current_source a current per volume, both with waveforms. Backward Euler or BDF2, fixed or '
    'adaptive steps, landing on every waveform / circuit corner. One real symmetric LDL^T per step length '
    'through the linear solver (Automatic: double cuDSS on the gpu backend with nvmath-python, else host SuperLU), a '
    'few kept. Fields are element means; V is nodal in the display. Needs a ground or a voltage terminal (or '
    'infinite_elements: open space grounded at infinity; or an antiperiodic periodic_condition); periodic_condition '
    'ties periodic / antiperiodic / sector cuts. Symmetry faces (and mirror planes of other physics) unfold the '
    'results to the whole device. Same '
    'material properties as electric_currents_ac, its dielectric '
    'dispersion included (Debye relaxation_* with alpha 0 / beta 1, debye_poles, lorentz_poles, drude_tau: auxiliary '
    'polarisation / carrier ODEs stepped with the same scheme, eps_dc the static permittivity; eps_dc_loss and '
    'Cole-Cole / Havriliak-Negami relaxations need fit_dispersion: sums of Debye relaxations that match them over a '
    'frequency band, eps_dc of a constant loss then holding at one frequency). Ferroelectric hysteresis (ferro_ps, '
    'ferro_a, ferro_k, ferro_c, ferro_alpha: an electric Jiles-Atherton model per axis, or the isotropic vector '
    'model with setting '
    "ferroelectric_model 'vector', D = eps0 eps_dc E + P(E, history); with sigma_dc "
    '0 the quasi-static charging of a ferroelectric capacitor): each step a Newton iteration (settings '
    'nonlinear_tolerance / nonlinear_max_iterations; each tangent re-solved by CG on the factor of an earlier one when '
    'that converges, else factorised), P as a field and at probes, the '
    'loop work as hysteresis_energy. Field-dependent materials (sigma_dc or eps_dc an expression of the own E_abs, '
    'e.g. a varistor): solved at the end of every step by a Newton iteration together with the external circuit, the '
    'charge '
    'of D = eps0 eps_dc(|E|) E conserved; other state-dependent material values are those of the step before, and a '
    'run warns when they change by more than 10 % in one step. Heat: currents_transient_heat_joule (Joule + '
    'dielectric loss + the polarisation '
    'work); thermoelectric: heat_currents_seebeck (J_cond = sigma_dc (E - S grad T), the Seebeck load per step) and '
    'currents_heat_peltier (the mean S J_cond of each transfer window into heat); not with Drude carriers. '
    'Pyroelectricity (pyroelectric_x / _y / _z): P = p (T - T_ref) joins D; its rate drives the pyroelectric current '
    '(a shorted plate of area A: I = p A dT/dt; loaded or open: the voltage decays through sigma_dc and the external '
    'circuit). T - T_ref from temperature_change features (waveforms) and heat_electric_pyroelectric; the initial '
    'state is screened (only changes from it drive currents), and a coupled temperature acts one transfer interval '
    'late (P runs linearly between two transfers, so the charge is exactly p dT). The field P is the ferroelectric '
    'part only. Impressed currents (impressed_current features) and light (light_intensity features, the light of a '
    'waveguide mode through em_modes_currents_light) with the material values photovoltaic_x / _y / _z and '
    'photoconductivity: J_cond = (sigma_dc + s I) E + b I + J_0, the slow charging of a photorefractive crystal; the '
    'factor of each light level is kept (two levels), a light that changes continuously costs a factorisation per '
    'step. Lithium niobate charges over eps0 eps_dc / (sigma_dc + s I), seconds to hours: set time_step to about a '
    'twentieth of that, or use adaptive_time_step. Charge traps (trap_carrier with trap_density, '
    'trap_filled_density, trap_dark_conductivity, trap_temperature): conductivity, photoconductivity and photovoltaic '
    'current follow the local filling of a defect level, the carriers also diffuse, and the field stops growing when '
    'the traps are used up. surface_compensation: charge from the surroundings cancels the surface charge of a '
    'pyroelectric or charged crystal with a time constant. On a moving mesh (moving_mesh_deformation) d/dt (C(x) V) + '
    'G(x) V = I with the charge moving with the '
    'mesh nodes: an isolated electrode keeps its charge (V follows the gap), a held one draws the motional current '
    'V dC/dt.')
_PHYSICS_SUMMARY = ('Switching and relaxation transients of currents in conductors and lossy dielectrics: terminal '
                    'currents and voltages in time, with external circuits, in 2D and 3D.')


# ---- type ----
_FEATURES = (
    FeatureType('ground', 'Ground', 'boundary_condition', 'boundary', result_kind='table',
                summary='Holds the selected boundaries at 0 V and records the current through them.',
                surface_kinds=SURFACE_KINDS, description=_GROUND_DESCRIPTION + SURFACE_TEXT,
                apply=_apply_ground, result=_ground_result, grids=_GRIDS),
    FeatureType('terminal', 'Terminal', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('drive', 'choice', 'voltage', label='Drive', choices=TRANSIENT_TERMINAL_DRIVES,
                              choice_labels=(('voltage', 'Voltage'), ('current', 'Current'),
                                             ('floating', 'Floating (no connection)'),
                                             ('circuit', 'External circuit')),
                              help="'voltage' holds voltage x waveform(t); 'current' injects current x waveform(t) "
                                   "into a floating equipotential; 'floating': an isolated equipotential electrode "
                                   'with net current 0 (its potential solved; not a reference); '
                                   "'circuit': an external_circuit feature naming this terminal.",
                              tip='How the terminal is driven. Floating: an isolated conductor that takes whatever '
                                  'voltage the field gives it.'),
                        Param('voltage', 'float', 1.0, label='Voltage', unit='V', follows_parameters=True,
                              visible_if=(('drive', ('voltage',)),),
                              help='Against ground; scaled by the waveform when one is given.',
                              tip='Voltage of the electrode (multiplied by the waveform, if any).'),
                        Param('current', 'float', 1e-3, label='Current', unit='A', follows_parameters=True,
                              visible_if=(('drive', ('current',)),),
                              help='Into the domain; whole device (2D planar x thickness, axisymmetric ring); scaled '
                                   'by the waveform when one is given.',
                              tip='Current fed into the electrode (multiplied by the waveform, if any).'),
                        Param('waveform', 'str', '', label='Waveform', parameter_text='braces',
                              visible_if=(('drive', _DRIVEN),),
                              help=_WAVEFORM_HELP,
                              tip='Time shape of the drive in SPICE notation, e.g. PULSE(0 1 0 1u 1u 1m 2m); empty '
                                  'for a constant value.')),
                summary='An electrode driven by a voltage or current waveform or an external circuit; records its '
                        'voltage and current in time.',
                surface_kinds=SURFACE_KINDS, description=_TERMINAL_DESCRIPTION + SURFACE_TEXT,
                apply=_apply_terminal, result=_terminal_result,
                validate=_validate_terminal, grids=_GRIDS),
    FeatureType('current_source', 'Current source', 'source', 'domain', result_kind='table',
                params=(Param('current_density', 'float', 1.0, label='Current density', unit='A/m^3',
                              help='Volume source density q; scaled by the waveform when one is given.',
                              tip='Current created per unit volume (multiplied by the waveform, if any).'),
                        Param('waveform', 'str', '', label='Waveform', parameter_text='braces', help=_WAVEFORM_HELP,
                              tip='Time shape of the source in SPICE notation; empty for a constant value.')),
                summary='Creates current inside the selected domains, constant or following a waveform.',
                description=_SOURCE_DESCRIPTION, apply=_apply_current_source, result=_source_result,
                validate=_waveform_issues, grids=_GRIDS),
    current_density_feature('transient', Param('waveform', 'str', '', label='Waveform', parameter_text='braces',
                                               help=_WAVEFORM_HELP,
                                               tip='Time shape of the current in SPICE notation, e.g. PULSE(0 1 0 1u '
                                                   '1u 1m 2m); empty for a constant value.'),
                            apply=_apply_current_density, result=_current_density_result, validate=_waveform_issues),
    FeatureType('probe', 'Potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'V', label='Quantity', choices=TRANSIENT_PROBE_COMPONENTS,
                              choice_labels=(('V', 'Potential'), ('E_abs', 'Electric field magnitude'),
                                             ('J_abs', 'Total current density magnitude'),
                                             ('J_cond_abs', 'Conduction current density magnitude'),
                                             ('J_disp_abs', 'Displacement current density magnitude'),
                                             ('E_x', 'Electric field x'), ('E_y', 'Electric field y'),
                                             ('E_z', 'Electric field z (3D)'),
                                             ('P_abs', 'Ferroelectric polarisation magnitude'),
                                             ('P_x', 'Ferroelectric polarisation x'),
                                             ('P_y', 'Ferroelectric polarisation y'),
                                             ('P_z', 'Ferroelectric polarisation z (3D)')),
                              help='Evaluated at the point (element means except V). E_z / P_z: 3D runs only '
                                   '(axisymmetric: x = r, y = z). P is the ferroelectric polarisation (0 outside '
                                   'materials with ferro_ps): P_x at E_x = 0 is the remanent polarisation, E_x at P_x '
                                   '= 0 the coercive field.',
                              tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records the potential, field or current density at a point in time.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    pyroelectric_feature(Param('waveform', 'str', '', label='Waveform', parameter_text='braces', help=_WAVEFORM_HELP,
                               tip='Time shape of the temperature change in SPICE notation, e.g. PWL(0 0 1 1) for a '
                                   'linear rise over one second; empty for a constant change, which drives nothing.'),
                         apply=_apply_temperature_change, validate=_validate_temperature_change),
    *photovoltaic_features(Param('waveform', 'str', '', label='Waveform', parameter_text='braces', help=_WAVEFORM_HELP,
                                 tip='Time shape in SPICE notation, e.g. PULSE(0 1 0 1m 1m 60 120) for a minute on '
                                     'and a minute off; empty for a constant value.'),
                           _waveform_issues),   # impressed_current, light_intensity (definition_photovoltaic)
    external_circuit_feature(('terminal',), _GRIDS, analyses=('transient',)),
    circuit_probe_feature(_GRIDS),
    contact_layer_feature('transient', result=_contact_layer_result),   # films (definition_contact_layers)
    current_shell_feature('transient', result=_current_shell_result),   # shells (definition_shells)
    infinite_elements_feature('transient'),   # open space, ground at infinity (open_boundaries.py)
    periodic_feature('transient'),   # periodic / antiperiodic / sector ties (open_boundaries.py)
    TRANSIENT_FORCE_FEATURE,   # force_calculation per step (forces.py)
    TRANSIENT_BREAKDOWN_FEATURE,   # breakdown_integral per step, the worst kept (breakdown_time.py)
    symmetry_feature(_SETTINGS, MIRRORED_SOURCES),   # mirror planes (MirrorHost)
    surface_compensation_feature(_apply_compensation, _compensation_result, _GRIDS),   # charge from the surroundings
    *space_charge_features('transient'),   # free charge: table, curve along a boundary (definition_space_charge)
)

ELECTRIC_CURRENTS_TRANSIENT = PhysicsType(
    name=CURRENTS_TRANSIENT_TYPE_NAME,
    label='Electric Currents, Transient',
    default_instance_name='currents_transient',
    family='',
    group='electrical',
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=_FEATURES,
    # the same sigma_dc / eps_dc, dielectric dispersion and piezoresistive Params and arrays (dispersion stepped as
    # pole ODEs), electric_currents' seebeck, plus the ferroelectric hysteresis set (this type only)
    material_properties=(*ELECTRIC_CURRENTS_AC.material_properties, *_SEEBECK_PARAMS, *FERRO_MATERIAL_PROPERTIES,
                         *pyroelectric_params(), *POCKELS_MATERIAL_PROPERTIES, *PHOTOVOLTAIC_MATERIAL_PROPERTIES,
                         *CHARGE_TRAP_MATERIAL_PROPERTIES),
    unset_values=CURRENTS_TRANSIENT_UNSET_VALUES,
    material_schema=dict(ELECTRIC_CURRENTS_AC.material_schema),
    # dispersion / ferroelectric arrays, when a material sets one; S and the piezoresistive coefficients, allocated
    # by heat_currents_seebeck / solid_currents_piezoresistive (target_material_arrays)
    optional_material_schema={**OPTIONAL_DISPERSION_SCHEMA, **OPTIONAL_FERRO_SCHEMA, **OPTIONAL_SEEBECK_SCHEMA,
                              **OPTIONAL_PIEZORESISTIVE_SCHEMA, **OPTIONAL_PYROELECTRIC_SCHEMA,
                              **OPTIONAL_LIGHT_SCHEMA, **CURRENTS_POCKELS_SCHEMA, **OPTIONAL_TRAP_SCHEMA},
    source_slots=_SOURCE_SLOTS,
    state_fields=tuple(CURRENTS_TRANSIENT_FIELD_INFOS.values()),
    output_fields=tuple({**CURRENTS_TRANSIENT_FIELD_INFOS, **CURRENTS_TRANSIENT_3D_FIELD_INFOS,
                         **SPACE_CHARGE_FIELD_INFOS, **TRAP_FIELD_INFOS}.values()),
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 1e-4}},
    uses_dispersion=False,   # the builder's em pole tables (family 'em'); the material tables: apply_pole_tables
    create=_create,
    steps_in_time=_steps_in_time,
    validate=_validate_transient,
    memory_estimate=_memory_estimate,
    time_estimate=with_transient_breakdown_time(_time_estimate),
    # the film split and matrices (definition_contact_layers), the shell matrices (definition_shells)
    build_time_estimate=with_shell_build_time(contact_layer_build_time),
    scalar_outputs=with_force_scalars(with_transient_breakdown_scalars(_scalar_outputs)),
    scalar_outputs_dimensions=True,   # force scalars: planar 2D lists force_x / _y, torque_z only
    scalar_outputs_help=_SCALARS_HELP + CURRENT_SCALARS_HELP['transient'] + FILM_SCALARS_HELP['transient']
    + SHELL_SCALARS_HELP['transient'] + TRAP_SCALARS_HELP
    + force_scalars_help(None, ' At the latest step (instantaneous); 2D planar here the whole device (x thickness: N, '
                               'N m), not per unit depth.')
    + TRANSIENT_BREAKDOWN_SCALARS_HELP,
    solver_roles={'linear': CURRENTS_TRANSIENT_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled real system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,   # periodic_condition: matched opposite window sides
)


def _selftest_cases():
    """The electric_currents_transient SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_boundary_currents import BOUNDARY_CURRENT_TRANSIENT_SELFTEST_CASES
    from .selftests_breakdown_time import BREAKDOWN_TRANSIENT_SELFTEST_CASES
    from .selftests_contact_layers import CONTACT_LAYER_TRANSIENT_SELFTEST_CASES
    from .selftests_dispersion_fit import DISPERSION_FIT_SELFTEST_CASES
    from .selftests_ferroelectric import FERROELECTRIC_MODEL_SELFTEST_CASES
    from .selftests_field_law_transient import FIELD_LAW_TRANSIENT_SELFTEST_CASES
    from .selftests_open_boundaries import OPEN_BOUNDARY_TRANSIENT_SELFTEST_CASES
    from .selftests_outer_contact_layers import OUTER_CONTACT_LAYER_TRANSIENT_SELFTEST_CASES
    from .selftests_shells import CURRENT_SHELL_TRANSIENT_SELFTEST_CASES
    from .selftests_transient import CURRENTS_TRANSIENT_SELFTEST_CASES
    return (CURRENTS_TRANSIENT_SELFTEST_CASES + FERROELECTRIC_MODEL_SELFTEST_CASES
            + OPEN_BOUNDARY_TRANSIENT_SELFTEST_CASES + CONTACT_LAYER_TRANSIENT_SELFTEST_CASES
            + CURRENT_SHELL_TRANSIENT_SELFTEST_CASES + BOUNDARY_CURRENT_TRANSIENT_SELFTEST_CASES
            + DISPERSION_FIT_SELFTEST_CASES + FIELD_LAW_TRANSIENT_SELFTEST_CASES
            + BREAKDOWN_TRANSIENT_SELFTEST_CASES
            + OUTER_CONTACT_LAYER_TRANSIENT_SELFTEST_CASES)


def register(registry):
    """The electric_currents_transient type, then its selftest loader."""
    registry.register_physics(ELECTRIC_CURRENTS_TRANSIENT)
    registry.register_selftests(_selftest_cases)
