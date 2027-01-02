"""Model-layer definition of the 'heat' physics type (settings, features, material vocabulary, factory, validation)
plus its selftests. Loaded lazily by the registry (physics/heat/__init__.py must not import it)."""
import math
from dataclasses import replace

from ...core.backend import to_host
from ...core.constants import FREE_MESH_KINDS, N_A, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, RoomSized,
                                     combine, diffusion_full_operator_bytes, diffusion_system_estimate, host_lu_bytes,
                                     host_real_lu_bytes, solver_item, window_cell_count)
from ...core.mirror import MIRROR_SIGNS, feature_mirror_faces, mirror_faces, touch_factor
from ...core.model_check import ERROR
from ...core.renderer import FieldInfo
from ...core.solve_method import HeldObject
from ...core.time_estimate import (DIFFUSION_RHS_ITEM, HeldValues, HostStream, PythonCalls, Sync, TimeEstimate,
                                   TimeItem, Transfer, combine as combine_time, diffusion_probe_count,
                                   diffusion_time_estimate, elementwise)
from ...fem.diffusion import (DiffusionWords, active_dofs, coupled_repeat_teaching, cudss_back_end,
                              cudss_diffusion_estimate, diffusion_item_groups, diffusion_solve_method,
                              diffusion_teaching, fem_diffusion_estimate, fem_solve_host_ops, fem_time_system,
                              gradient_load_estimates, painted_fraction, pcg_linear_solver)
from ...fem.diffusion3d import fem_diffusion_estimate_3d
from ...fem.mesh3d import PLANE_TOLERANCE
from ...fem.mesher import MERGE_TOLERANCE
from ...fem.object_surfaces import object_facets, selected_facets
from ...model.definition_helpers import (
    AXISYMMETRIC_SPACE_SETTINGS, AZIMUTHAL_ORDER_PARAM, CG_DIFFUSION_LINEAR_ROLE, DISCRETIZATION_PARAM,
    OUTLINE_CUT_TEXT,
    antiperiodic_wrap, axisymmetric_issues, azimuthal_order_issues, azimuthal_order_of, cg_solver_issues,
    conducting_fraction, conducts, count_value, cross_term_materials, element_order, evaluates_to,
    face_conflicts, geometry_param, held_object_conflicts, held_outline, indefinite_cross_term_issue, is_axisymmetric,
    is_gas_or_vacuum,
    linear_solver_direct, linear_solver_mixed, linear_solver_multigrid, linear_solver_precision, make_apply_inward_flux, make_point_probe,
    mapped_domain_issues, material_follows_state, material_follows_sweep, merged_materials, mirror_face_issues, mirror_feature_issues, on_tetrahedra, on_triangles,
    material_part,
    optional_material_param, outline_full_grid, own_mirror_face_conflicts, outline_pieces_of, perimeter_flux_weights, plain_number, point_cells,
    possible_material_names, reports_model_checks, selected_material_data, time_following_values, uses_time,
    validate_points_inside, window_factor_entries,
)
from ...model.definition_diffusion_design import diffusion_design_features, diffusion_optimization_iterations
from ...model.expressions import is_identifier
from ...model.geometry import expand_entities
from ...model.schema import (OPTIMIZATION_STUDY, PERMITTIVITY_PROPERTY_NAMES, STATIONARY_STUDY, THERMAL_NOISE_STUDY,
                             TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, SolverRole, UnsetValue,
                             feature_path, model_check_level, refusal_issue, resolve_values)
from ...model.spec import RESERVED_ENTITY_NAMES
from ...model.switches import model_switches
from ...model.time_stages import step_duration
from ...solvers.direct_estimates import mesh_superlu_bytes
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.line_block import (MAX_CHUNK_SHIFTS, MEMORY_FRACTION as LINE_BLOCK_MEMORY_FRACTION,
                                   operator_bytes as line_block_operator_bytes,
                                   shift_bytes as line_block_shift_bytes)
from .boundaries import BCSide, HeatBoundaryConfig
from .contact_layers import ContactLaw
from .definition_contact_layers import (PHONON_RADIATION, STAIRCASE_LIMIT, apply_tensor_contact_layer,
                                        contact_conductance, contact_layer_issues, follows_temperature)
from .definition_enclosure import (S2S_FEATURE as _S2S_FEATURE, enclosure_memory_estimate, enclosure_time_items,
                                   selection_mask)
from .definition_moving_source import (
    DESCRIPTION as _MOVING_DESCRIPTION, MOVING_SOURCE_FEATURE, MOVING_SOURCE_PARAMS, MOVING_SOURCE_SCALARS,
    SUMMARY as _MOVING_SUMMARY, apply_moving_source, moving_source_memory, moving_source_result, moving_source_time,
    validate_moving_source)
from .definition_temperature_laws import (
    CONVECTION_LAW_PARAMS, CURRENT_FEATURE, CURRENT_MATERIAL_NAMES, CURRENT_PARAMS,
    MATERIAL_PROPERTIES as _CURRENT_MATERIAL_PROPERTIES, apply_convection_law, apply_current_heating,
    convection_follows, convection_law, current_heating_memory, perimeter_cells, scalar_suffixes,
    temperature_law_features, validate_convection, validate_current_heating)
from .definition_thermal_network import NETWORK_FEATURE_TYPES, network_memory, network_time
from .materials import THERMAL_PROPERTY_ARRAYS, THERMAL_SCHEMA
from .nonlinear import KRYLOV_STEPS, MAX_SOLVES, MISSED_SHARE, STATE_TOLERANCE, STEP_TOLERANCE
from .phase_change import PHASE_MAX_ITERATIONS, PHASE_TOLERANCE
from .renderer import HeatRenderer
from .solver import INITIAL_STATES, INITIAL_VALUES, STATIC_EQUILIBRIUM, HeatPhysics
from .solver_fem import PELTIER_COUPLING, THERMOELECTRIC_SLOT, FEMHeatPhysics
from .solver_fem3d import FEMHeatPhysics3D
from .surface_law import SURFACE_LAW_SLOT, surface_law_coupled
from .surface_radiation import MAX_PATCHES as S2S_MAX_PATCHES
from .thermal_noise import (AXIAL_PROFILES, COLLECTED_SELECTIONS, DIRECTIONS, INCIDENT_SELECTIONS, STATISTICS,
                            WAVELENGTH_CONSEQUENCE, WEIGHTINGS, ThermalNoiseMonitor, thermal_noise_result)

PHYSICS_TYPE_NAME = 'heat'
THERMO_OPTIC_COUPLING = 'heat_em_thermo_optic'   # coupling.definitions; reads dndT of this physics
_MODE_PHYSICS_TYPE = 'em_modes'
_ILLUMINATION_PHYSICS_TYPES = ('em_fdfd_ez', 'em_fdfd_hz')

# Features that pin the temperature level of a steady solve (convection-type ones only when h > 0).
_ANCHOR_FEATURES = frozenset({'temperature', 'convection', 'fixed_temperature_domain', 'out_of_plane_convection',
                              'radiation', 'surface_to_surface_radiation'})   # s2s: an open enclosure only
_CONVECTIVE_FEATURES = frozenset({'convection', 'out_of_plane_convection'})
_BOUNDARY_FEATURES = frozenset({'temperature', 'heat_flux', 'convection'})
_HELD_FEATURES = frozenset({'temperature', 'fixed_temperature_domain'})   # pin cells (object perimeters / interiors)
_PERIMETER_FEATURES = frozenset({'heat_flux', 'convection', 'radiation'})   # act on object perimeter cells, ignored
# where held
# how one outer face gets two of them (face_conflicts)
BOTH_ON_A_FACE = {
    frozenset({'convection', 'heat_flux'}): 'a flux q beside a fixed h is one convection with T_ext + q / h',
    frozenset({'convection'}): 'one convection with h = h1 + h2 and T_ext = (h1 T1 + h2 T2) / h (fixed h)',
    frozenset({'heat_flux'}): 'one heat_flux with the sum',
}
_FACE_FEATURES = _BOUNDARY_FEATURES | {'radiation'}   # act on outer faces (radiation adds to the face condition)
_RADIATING_FEATURES = frozenset({'radiation', _S2S_FEATURE})   # T^4 losses: re-linearised per solve
# a cut face left insulated cannot be told from an insulated surface: said here, no warning
_CUT_TEXT = (f'{OUTLINE_CUT_TEXT}: a half model whose body reaches the cut needs a Symmetry feature there (of any '
             'physics), an insulated face alone is not enough.')
# core.mirror.MIRROR_FEATURES['heat'] / ['heat_fluid']: its outer faces are model mirror planes
_SYMMETRY_FEATURE = 'symmetry'
CONTACT_LAYER_FEATURE = 'contact_layer'   # thin film / contact resistance (not in heat_fluid)
_CONTACT_SCALARS = ('heat_flow', 'temperature_jump')   # <feature>_<suffix> scalar outputs (ContactLayer)
# Peltier heat / heat flow at selected boundaries (triangles, tetrahedra; with the thermoelectric couplings)
THERMOELECTRIC_JUNCTION_FEATURE = 'thermoelectric_junction'
_JUNCTION_SCALARS = ('peltier_heat', 'heat_flow')   # <feature>_<suffix> scalar outputs (ThermoelectricJunction)
_IN_PLANE_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')   # mirror planes of the noise cross-section (x 2 each)
# transient solves per step with a phase_change (time estimate): 2 to 4 where the front crosses a few cells per step, 5
# to 20 where a step melts much of a body
_PHASE_SOLVES_GUESS = 4.0
# small device calls of one round on a tensor window beside its solve (phase_change._descend: the sweep, the latent
# diagonal, the change) and of one trial point of its search (_search), each with its host reads; trials: a guess
_PHASE_ROUND_CALLS, _PHASE_ROUND_READS = 120, 4
_PHASE_TRIAL_CALLS, _PHASE_TRIAL_READS = 95, 1
_PHASE_TRIALS_GUESS = 2.5
# rounds of the Newton loop of nonlinear (radiation, h(T), a current, R(T), a surface law): its decades double, from a
# cold start; and the solves per round where more than a diagonal is solved with it (_couples_solves)
_STATE_ROUNDS_GUESS, _COUPLED_SOLVES_GUESS = 6.0, 3.0
MIN_EM_STEPS_PER_SOLVE = 100     # EM steps per heat solve below which the CG solves dominate the run time
# a heat boundary feature on an EM mirror plane (definition_helpers.mirror_face_issues; error in thermal_noise, whose
# x 2 per mirror assumes the even, insulated mirror)
_MIRROR_FACE_CONSEQUENCE = (
    'EM losses are mirror-even, so the image of the half model is insulated there. A temperature face is the odd '
    'mirror of T - T_face instead (exact: the Dirichlet half cell equals the antisymmetric image), i.e. a plane held '
    'at T_face inside the full structure; heat_flux is a sheet source of twice its flux on the plane; convection has '
    'no mirror image. Remove the feature for the mirror image of the drawn half')


# ---- settings ----
_SETTINGS = (
    Param('time_mode', 'choice', 'stationary', label='Time dependence', choices=('stationary', 'transient'),
          choice_labels=(('stationary', 'Steady state'), ('transient', 'Transient')),
          tip='How the temperature is computed.\n\n'
              '- Steady state: the temperature reached after a long time, without heat storage.\n'
              '- Transient: the temperature evolves in time, using density and heat capacity.\n\n'
              "Only a 'Time dependent' study runs transient heat; every other study solves the steady state.",
          help='stationary: a steady solve at every heat step (no heat capacity); transient: implicit Euler with '
               'rho*cp in steps <= time_step, in a time_dependent study only (every other study solves the steady '
               'state).'),
    Param('T0', 'float', 293.15, label='Reference temperature', unit='K', min=0.0, min_exclusive=True,
          tip='Starting temperature of every cell, and the temperature at which the refractive indices of the '
              'materials apply.\n\nTypically 293.15 K.',
          help='Initial temperature of every cell and reference of the thermo-optic change n = n0 + dndT (T - T0). '
               'Cells that neither conduct, lose heat nor (transient, rho and cp set) store heat keep T0 (or their '
               'initial temperature) and ignore heat sources. A run that starts from a steady state: initial_state.'),
    Param('time_step', 'float', 1e-3, label='Time step', unit='s', min=0.0, min_exclusive=True,
          visible_if=(('time_mode', ('transient',)),),
          tip='Largest time step of transient heat. Any step is stable, but keep it well below the time heat needs to '
              'spread over the region you care about.\n\n'
              "With a wave physics in the model, each heat step is 'Step every' wave time steps; a longer step than "
              'this value runs with a warning and is less accurate.',
          help='Largest implicit-Euler step (heat dt_limit). Heat alone steps by every * time_step (use every = 1); '
               'with EM each heat step is every * min(dt_EM, time_step). A step above time_step runs with a '
               'warning. Stable for any step but first order: keep it well below the diffusion time rho*cp*L^2/k of '
               'interest. T is at the end of the step just taken, so heat '
               'time labels and probe times run up to (every - 1) * dt_EM ahead of the snapshot time.'),
    geometry_param(
        '2D conduction per unit z length (W/m)',
        '(r, z) conduction, every conductance, face and cell volume (and object-perimeter heat_flux / convection) '
        'weighted by 2 pi r (pi r for azimuthal_order m != 0): densities keep their units, point_heat_source P is the '
        "ring's total power in W and the 'integral' of Q the body's total power in W; k_xy is a validation error",
        'powers are per metre of depth.',
        'Point sources are rings (on the axis: a point) with their total power in watts.'),
    AZIMUTHAL_ORDER_PARAM,
    DISCRETIZATION_PARAM,
    Param('initial_state', 'choice', INITIAL_VALUES, label='Initial state', choices=INITIAL_STATES,
          choice_labels=((INITIAL_VALUES, 'Given temperatures'),
                         (STATIC_EQUILIBRIUM, 'Steady state of the start loads')),
          visible_if=(('time_mode', ('transient',)),),
          help='Where a transient run starts. initial_values: T0 and the initial_temperature features. '
               'static_equilibrium: the steady temperature of the same model, i.e. the one it has carried its loads '
               'for a long time at, with every value of time t at its value at t = 0, threshold switches in their '
               'initial state, radiation, still air, the resistance under a current, k(T), contact resistances and the '
               'coupled quasi-static physics (Joule heat of electric currents at the resistivity of that temperature) '
               'iterated as in a stationary study. '
               'A load that changes at the start: where(t > 0, 1500, 600) is 600 in the start state and 1500 from the '
               'first time step on; t >= 0 would put 1500 into the start state too (a warning says so); a later '
               'change: where(t >= 10, 1500, 600). Needs something that fixes the temperature level, as every steady '
               'state. Latent heat plays no part in it: the liquid fraction follows from the temperature '
               'found. A physics that steps in time itself (waves, transient currents) has not heated anything '
               'yet. Cells without conduction keep T0 or their initial temperature.',
          tip='The temperature the run starts from.\n\n'
              '- Given temperatures: the reference temperature, or what Initial temperature features set.\n'
              '- Steady state of the start loads: the temperature the model has reached after carrying the loads of '
              'the start for a long time, for example a rated current before an overload.'),
)
_BOTH_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)   # FeatureType.grids of the features that run on triangle meshes too
_FEM_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)   # ... and on tetrahedra (FEMHeatPhysics3D)
# settings of the physics types sharing heat's features and validators (definition_fluid adds heat_fluid's): feature
# validators resolve a physics' settings with its own type's params (unknown names would not resolve)
SETTINGS_BY_TYPE = {PHYSICS_TYPE_NAME: _SETTINGS}


def settings_params(physics_spec):
    """Settings params of a heat-family physics spec (heat's for an unknown type)."""
    return SETTINGS_BY_TYPE.get(physics_spec.type, _SETTINGS)


def _material_property(name, label, unit, minimum=None, help_text='', tip=''):
    """Thermal material property Param (default None: unset properties are never written)."""
    return optional_material_param(name, label, unit, THERMAL_PROPERTY_ARRAYS[name], minimum, help_text, tip)


def _component_tip(component_text, isotropic_label):
    """GUI tip of a component entry that replaces its isotropic property for one direction."""
    return f"{component_text}. Replaces '{isotropic_label}' for this direction."


_CONDUCTIVITY_UNIT = 'W/(m K)'
_CONDUCTIVITY_COMPONENT_TEXT = ('Thermal conductivity along {axis} of a material that conducts differently along x '
                                'and y')
_THERMO_OPTIC_COMPONENT_TEXT = 'Refractive index change per kelvin for light with its electric field along {axis}'
_MATERIAL_PROPERTIES = (   # isotropic entries before their components (components override)
    _material_property('k', 'Thermal conductivity', _CONDUCTIVITY_UNIT, 0.0,
                       'Sets k_xx, k_yy and k_zz (component entries override it; k_zz acts only in 3D); unset (no '
                       'library value) = 0: no conduction. E.g. k_300*(300/T)**1.3 (a stationary study iterates). '
                       'Silica 1.38, silicon 130, aluminium 237, gold 317, silver 429, water 0.6.',
                       tip='How well the material conducts heat. Empty takes the library value; a material with '
                           'neither does not conduct.\n\nTypical: silica 1.38, silicon 130, gold 317, water 0.6.'),
    _material_property('k_xx', 'Thermal conductivity along x', _CONDUCTIVITY_UNIT, 0.0,
                       'Overrides k for this axis.',
                       tip=_component_tip(_CONDUCTIVITY_COMPONENT_TEXT.format(axis='x'), 'Thermal conductivity')),
    _material_property('k_yy', 'Thermal conductivity along y', _CONDUCTIVITY_UNIT, 0.0,
                       'Overrides k for this axis.',
                       tip=_component_tip(_CONDUCTIVITY_COMPONENT_TEXT.format(axis='y'), 'Thermal conductivity')),
    _material_property('k_zz', 'Thermal conductivity along z', _CONDUCTIVITY_UNIT, 0.0,
                       'Overrides k for this axis (3D only; 2D has no z conduction).',
                       tip="Thermal conductivity along z of a layered or anisotropic material, used only in 3D models. "
                           "Replaces 'Thermal conductivity' for this direction."),
    _material_property('k_xy', 'Thermal conductivity, cross term', _CONDUCTIVITY_UNIT,
                       tip='Cross term of a rotated crystal: heat also flows sideways to the temperature gradient. '
                           'Usually empty.\n\nIts square must stay below the x value times the y value. Not '
                           'available in 3D models.',
                       help_text='Off-diagonal k (cross conduction of a rotated anisotropic crystal); 2D Cartesian '
                                 'planar only. Keep k_xy^2 < k_xx k_yy (validation error for plain numbers; on '
                                 'strongly graded cells clearly below: the discrete operator is positive below it '
                                 'times 4 r / (1 + r)^2 per axis, r = neighbour width ratio, 0.99 at r = 1.2). Cross '
                                 'heat flows only inside 2x2 cell blocks that all conduct, never through outer faces; '
                                 'heat_flux_abs includes it.'),
    _material_property('rho', 'Density', 'kg/m^3', 0.0,
                       tip="Mass density. Only transient heat uses it, together with 'Specific heat capacity', to "
                           'store heat.\n\nTypical: silica 2200, silicon 2329, water 998.',
                       help_text='Transient heat only (capacity rho*cp). Unset = 0: no capacity, so those cells are '
                                 'quasi-static (conducting ones follow their neighbours, others keep their temperature '
                                 'and ignore heat sources; validation warns). Silica 2200, silicon 2329, water 998.'),
    _material_property('cp', 'Specific heat capacity', 'J/(kg K)', 0.0,
                       tip='Heat stored per kilogram and kelvin; only transient heat uses it.\n\n'
                           'Typical: silica 746, silicon 700, water 4182.\n\n'
                           'Cells without density or heat capacity store no heat: they follow their surroundings at '
                           'once.',
                       help_text='Transient heat only; unset = 0 (see rho). Silica 746, silicon 700, water 4182.'),
    _material_property('dndT', 'Thermo-optic coefficient', '1/K',
                       tip='Change of the refractive index per kelvin, used by the thermo-optic coupling.\n\n'
                           'Use the measured value of the free material. Typical: silica 1e-5, silicon 1.8e-4, water '
                           '-9e-5.',
                       help_text='dn/dT: sets dndT_xx, dndT_yy and dndT_zz (component entries override it), read by '
                                 'heat_em_thermo_optic (n = n0 + dndT (T - T0)). Use the measured dn/dT of the free '
                                 'material (it contains the density change of expansion; alpha adds only the growth '
                                 'of the structure). Dispersive materials: shifts only the background permittivity. '
                                 'Silica 1e-5, silicon 1.8e-4, water -9e-5.'),
    _material_property('dndT_xx', 'Thermo-optic coefficient along x', '1/K',
                       tip=_component_tip(_THERMO_OPTIC_COMPONENT_TEXT.format(axis='x, in the plane'),
                                          'Thermo-optic coefficient'),
                       help_text='Overrides dndT for n_xx (eps_xx of em_fdtd_hz, em_fdfd_hz, em_modes).'),
    _material_property('dndT_yy', 'Thermo-optic coefficient along y', '1/K',
                       tip=_component_tip(_THERMO_OPTIC_COMPONENT_TEXT.format(axis='y, in the plane'),
                                          'Thermo-optic coefficient'),
                       help_text='Overrides dndT for n_yy (eps_yy of em_fdtd_hz, em_fdfd_hz, em_modes).'),
    _material_property('dndT_zz', 'Thermo-optic coefficient along z', '1/K',
                       tip=_component_tip(_THERMO_OPTIC_COMPONENT_TEXT.format(axis='z, out of the plane'),
                                          'Thermo-optic coefficient')
                           + '\n\nSetting only the x and y values leaves light with an out-of-plane electric field '
                             'unchanged.',
                       help_text='Overrides dndT for n_zz, the out-of-plane index E_z sees (eps_zz of em_fdtd_ez, '
                                 'em_fdfd_ez, em_modes). Without dndT and dndT_zz it is 0: E_z types see no change '
                                 'even with dndT_xx / dndT_yy set. z-cut lithium niobate (dn_e/dT) 3.3e-5.'),
    _material_property('alpha', 'Thermal expansion coefficient', '1/K',
                       tip='Growth in length per kelvin. The thermo-optic coupling uses it to lengthen the optical path '
                           'of the heated structure.\n\n'
                           "A thin film on a substrate grows with the substrate, so enter the substrate's value there. "
                           'Leave it empty for liquids.',
                       help_text='Linear expansion: sets alpha_xx and alpha_yy (and alpha_zz with a solid_mechanics / '
                                 'solid_mechanics_3d physics: thermal strain via heat_solid_thermal_strain). '
                                 'heat_em_thermo_optic scales eps by (1 + alpha_xx dT)(1 + alpha_yy dT), the in-plane '
                                 'growth on the fixed grid, first order per cell (dropped when solid_em_strain_optic '
                                 'maps the solid strain). A film clamped to a substrate grows with the substrate: '
                                 'override the free-crystal library value (LN on Si 2.6e-6, not 1.5e-5). Leave 0 for '
                                 'liquids. Silica 5.5e-7, silicon 2.6e-6, gold 1.4e-5.'),
    _material_property('alpha_xx', 'Thermal expansion along x', '1/K',
                       help_text='Overrides alpha for this axis.',
                       tip=_component_tip('Thermal expansion along x', 'Thermal expansion coefficient')),
    _material_property('alpha_yy', 'Thermal expansion along y', '1/K',
                       help_text='Overrides alpha for this axis.',
                       tip=_component_tip('Thermal expansion along y', 'Thermal expansion coefficient')),
) + _CURRENT_MATERIAL_PROPERTIES


def _capacity_level(vctx, physics_spec, settings_values):
    return '' if _is_steady(vctx.study_type, _time_mode(vctx, physics_spec, settings_values)) else 'warning'


def _thermo_optic_level(vctx, physics_spec, settings_values):
    """A warning when a thermo-optic coupling reads this physics' temperature."""
    read = any(coupling.enabled and coupling.type == THERMO_OPTIC_COUPLING and coupling.source == physics_spec.name
               for coupling in vctx.spec.couplings)
    return 'warning' if read else ''


HEAT_UNSET_VALUES = (
    UnsetValue('thermal conductivity', ('k_xx', 'k_yy'),
               'no heat flows there; the cells keep their temperature and drop any heat deposited in them (in '
               'transient heat, density and heat capacity store it)',
               'Set k; k = 0 says that no conduction is meant.', arrays_3d=('k_zz',),
               concerns=lambda vctx, material, properties, poles: not is_gas_or_vacuum(vctx, properties)),
    UnsetValue('density or heat capacity', ('rho', 'cp'),
               'no heat is stored there, so the temperature follows its surroundings at once (a conducting region '
               'without any capacity needs a held temperature or a cooled face)',
               'Set rho and cp; 0 says that no storage is meant.', covered_by=('fixed_temperature_domain',),
               level=_capacity_level,   # without conduction: reported for k, or meant
               concerns=lambda vctx, material, properties, poles: conducts(properties, vctx.parameters, 'k')),
    UnsetValue('thermo-optic coefficient', ('dndT_xx',),
               'the refractive index does not change with the temperature there',
               'Set dndT; dndT = 0 says that no change is meant.', instead=('dndT', 'dndT_yy', 'dndT_zz'),
               level=_thermo_optic_level,
               concerns=lambda vctx, material, properties, poles: (
                   not is_gas_or_vacuum(vctx, properties)
                   and any(properties.get(name) is not None for name in PERMITTIVITY_PROPERTY_NAMES))),
)

_RENDER_INFOS = HeatRenderer.field_infos
_STATE_FIELDS = (
    _RENDER_INFOS['T'], _RENDER_INFOS['Q'], _RENDER_INFOS['Q_ext'],
    FieldInfo('k_xx', 'Thermal conductivity xx', unit=_CONDUCTIVITY_UNIT),
    FieldInfo('k_yy', 'Thermal conductivity yy', unit=_CONDUCTIVITY_UNIT),
    FieldInfo('k_zz', 'Thermal conductivity zz', unit=_CONDUCTIVITY_UNIT),
)


# ---- feature params ----
def _temperature_param(help_text, tip, time_dependent=False, follows_parameters=False):
    return Param('temperature', 'float', 293.15, label='Temperature', unit='K', min=0.0, min_exclusive=True,
                 help=help_text, tip=tip, time_dependent=time_dependent, follows_parameters=follows_parameters)


_TEMPERATURE_BOUNDS = _temperature_param('', '')   # min / max of a temperature evaluated at a time t


def _heat_transfer_coefficient_param(**options):
    return Param('h', 'float', 10.0, label='Heat transfer coefficient', unit='W/(m^2 K)', min=0.0,
                 help='Loss h (T - T_ext) per area; h = 0 does not anchor a steady solve. Still air 5-25, forced air '
                      '10-200, water 500-10000.',
                 tip='Heat lost per area and per kelvin above the ambient temperature; 0 removes nothing.\n\n'
                     'Typical: still air 5 to 25, forced air 10 to 200, water 500 to 10000.', **options)


def _ambient_temperature_param():
    return Param('T_ext', 'float', 293.15, label='Ambient temperature', unit='K', min=0.0, min_exclusive=True,
                 help='Temperature of the surrounding fluid.',
                 tip='Temperature of the surrounding fluid that the surface cools or warms toward.\n\n'
                     'Usually room temperature, 293.15 K.')


# ---- feature apply / result callbacks (worker thread, GPU) ----
_set_inward_flux = make_apply_inward_flux('flux')


def _apply_heat_flux(ctx, solver, feature_spec, values, selection):
    """The shared inward flux; a tensor mesh needs a perimeter (cut cells: a part below a cell has an outline)."""
    if (selection.objects and ctx.domain.grid_kind not in FREE_MESH_KINDS
            and getattr(solver, 'conformal_locator', None) is None):
        perimeter_cells(perimeter_flux_weights(ctx, solver, selection.objects), feature_spec, selection.objects)
    return _set_inward_flux(ctx, solver, feature_spec, values, selection)


def _apply_temperature(ctx, solver, feature_spec, values, selection):
    """Dirichlet on outer faces (a value of t re-set per step in place); object perimeters pin their boundary cells
    (a constant value only: validation); a parameter value follows a reused sweep build (faces and objects)."""
    temperature = values['temperature']
    faces = list(selection.outer_faces)

    def set_face_temperature(value):
        for face in faces:
            solver.set_face_value(face, BCSide('dirichlet', value=value))

    label = f"feature '{feature_spec.name}'"
    ctx.follow_time(temperature, set_face_temperature, solver, f'{label} temperature',
                    bounds_param=_TEMPERATURE_BOUNDS)
    set_objects = None
    if selection.objects:
        if uses_time(temperature):
            raise ValueError(f"temperature '{feature_spec.name}': a temperature of t acts on outer faces only, not "
                             f'on the object perimeters {selection.objects}')
        if ctx.domain.grid_kind == TRIANGLE_MESH:   # Dirichlet on the outline edges
            handle = solver.add_edge_temperature(object_facets(ctx, solver, selection.objects), temperature)

            def set_objects(value):
                solver.set_edge_condition(handle, BCSide('dirichlet', value=value))
        elif ctx.domain.grid_kind == TETRAHEDRON_MESH:   # Dirichlet on the interface faces
            handle = solver.add_surface_temperature(object_facets(ctx, solver, selection.objects), temperature)

            def set_objects(value):
                solver.set_surface_condition(handle, BCSide('dirichlet', value=value))
        else:
            mask = perimeter_cells(ctx.perimeter_mask(selection.objects), feature_spec, selection.objects)
            solver.add_fixed_temperature(mask, temperature, **held_outline(solver, selection.objects))

            def set_objects(value):   # the held set stays: only its values change (cut-cell edges stay located)
                solver.add_fixed_temperature(mask, value)

    def set_temperature(value):
        set_face_temperature(value)
        if set_objects is not None:
            set_objects(value)
    ctx.follow_parameters(feature_spec.params, values, ('temperature',), set_temperature, solver, label)
    return None


def _validate_temperature(vctx, physics_spec, feature_spec, values):
    """Error for a temperature of t on object perimeters (held cells cannot follow a time-dependent value)."""
    if not uses_time(values.get('temperature')):
        return []
    try:
        objects = [name for name in expand_entities(vctx.spec, feature_spec.selection)
                   if name not in RESERVED_ENTITY_NAMES]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    if not objects:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'a temperature of time t acts on outer faces only, but the selection holds the objects {objects}: '
                  'select outer faces, or use a constant temperature on the objects')]


def _apply_convection(ctx, solver, feature_spec, values, selection):
    """Robin on outer faces; object perimeters lose h * perimeter length / cell area * (T - T_ext), with
    solver_defaults.conformal_boundaries per cut cell h L / (1 + h delta / k_n) on the drawn outline (L its chord,
    delta its distance from the owner centre, k_n the owner's normal k at build). An h that follows T:
    apply_convection_law."""
    law = convection_law(values, ctx.parameters, f"heat '{solver.name}', convection '{feature_spec.name}'")
    if law is not None:
        return apply_convection_law(ctx, solver, feature_spec, selection, law)
    transfer_coefficient, ambient_temperature = values['h'], values['T_ext']
    for face in selection.outer_faces:
        solver.set_face_bc(face, BCSide('robin', h=transfer_coefficient, external=ambient_temperature))
    if not selection.objects:
        return None
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # Robin on the outline edges
        solver.add_edge_convection(object_facets(ctx, solver, selection.objects), transfer_coefficient,
                                   ambient_temperature)
        return None
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:   # Robin on the interface faces
        solver.add_surface_convection(object_facets(ctx, solver, selection.objects), transfer_coefficient,
                                      ambient_temperature)
        return None
    if ctx.domain.dimensions == 3:   # voxel object surfaces: a BoxValues of area / cell volume
        weights = perimeter_cells(perimeter_flux_weights(ctx, solver, selection.objects), feature_spec,
                                  selection.objects)
        solver.add_perimeter_loss(weights, transfer_coefficient, ambient_temperature)
        return None
    outline = outline_pieces_of(ctx, solver, selection.objects)
    if outline is None:
        weights = perimeter_cells(perimeter_flux_weights(ctx, solver, selection.objects), feature_spec,
                                  selection.objects)
        solver.add_volumetric_loss(ctx.perimeter_mask(selection.objects), transfer_coefficient * weights,
                                   ambient_temperature)
        return None
    import numpy as np
    pieces, factor = outline
    system = solver.system
    materials = solver.domain.materials
    k_xx, k_yy = (np.asarray(to_host(array[system.window]), dtype=np.float64)[pieces.owner_i, pieces.owner_j]
                  for array in (materials.k_xx, materials.k_yy))
    k_normal = k_xx * pieces.normal_x ** 2 + k_yy * pieces.normal_y ** 2
    surface = transfer_coefficient * pieces.length * factor   # h L (x 2 pi r axisymmetric)
    # in series with the conduction from the owner centre to the drawn edge (k = 0 at build: the bare h L)
    conductance = np.where(k_normal > 0.0, surface * k_normal / np.where(
        k_normal > 0.0, k_normal + transfer_coefficient * pieces.offset, 1.0), surface)
    conductance_full = outline_full_grid(system, pieces, conductance)
    solver.add_surface_loss(conductance_full > 0, conductance_full, ambient_temperature)
    return None


def _apply_radiation(ctx, solver, feature_spec, values, selection):
    """eps sigma (T^4 - T_amb^4) from the boundary cells of outer faces and (2D) object perimeters (staircase
    perimeter weights, also with conformal_boundaries); on triangles / tetrahedra from the boundary edges / faces;
    Newton-linearised per solve."""
    emissivity, ambient_temperature = values['emissivity'], values['T_amb']
    for face in selection.outer_faces:
        solver.add_face_radiation(face, emissivity, ambient_temperature)
    if not selection.objects:
        return None
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # the outline edges
        solver.add_edge_radiation(object_facets(ctx, solver, selection.objects), emissivity, ambient_temperature)
    elif ctx.domain.grid_kind == TETRAHEDRON_MESH:   # the interface faces
        solver.add_surface_radiation(object_facets(ctx, solver, selection.objects), emissivity, ambient_temperature)
    else:
        weights = perimeter_cells(perimeter_flux_weights(ctx, solver, selection.objects), feature_spec,
                                  selection.objects)
        solver.add_radiation(weights, emissivity, ambient_temperature)
    return None


def _apply_surface_to_surface(ctx, solver, feature_spec, values, selection):
    """Register the selected objects' union as radiating surfaces of the physics' one enclosure (patches, view
    factors and radiosity are built at finalize, with every such feature)."""
    if not selection.objects:
        raise ValueError(f"surface_to_surface_radiation '{feature_spec.name}' needs domain objects")
    solver.add_surface_to_surface(ctx.domain_mask(selection.objects), values['emissivity'], values['T_amb'],
                                  values['side'], values['enclosure'], values['shadowing'])
    return None


def _apply_heat_source(ctx, solver, feature_spec, values, selection):
    """Q (finite under the selection only) added to Q_ext on the selected cells; a value of t changes it before every
    step by the difference to the last value."""
    source_mask = ctx.domain_mask(selection.entities)
    power_density = values['Q']
    applied = [0.0]   # Q already in Q_ext

    def set_power_density(value):
        if value != applied[0]:
            solver.add_heat_source(source_mask, value - applied[0])
            applied[0] = value

    if not uses_time(power_density):
        solver.add_heat_source(source_mask, ctx.eval_field(power_density, mask=source_mask))
        applied[0] = power_density   # a parameter-only number when it follows a reused sweep build
        ctx.follow_parameters(feature_spec.params, values, ('Q',), set_power_density, solver,
                              f"feature '{feature_spec.name}'")
        return None
    ctx.follow_time(power_density, set_power_density, solver, f"feature '{feature_spec.name}' Q")
    return None


def _apply_point_heat_source(ctx, solver, feature_spec, values, selection):
    """P in the cell of each point (a triangle mesh: at the point's node; tetrahedra: the delta load at the point); a
    value of t changes it before every step by the difference."""
    grid_kind = ctx.domain.grid_kind
    if grid_kind == TRIANGLE_MESH:
        cells = [ctx.point_node(name) for name in selection.objects]
    elif grid_kind == TETRAHEDRON_MESH:
        cells = [ctx.point_position(name) for name in selection.objects]
    else:
        cells = list(point_cells(ctx, feature_spec, selection))
    applied = [0.0]   # P already in Q_ext

    def set_power(value):
        if value != applied[0]:
            for cell in cells:
                if grid_kind == TETRAHEDRON_MESH:
                    solver.add_point_heat_source_at(cell, value - applied[0])
                elif grid_kind == TRIANGLE_MESH:
                    solver.add_point_heat_source_node(cell, value - applied[0])
                else:
                    ix, iy, *iz = cell   # iz: [k] in 3D models
                    solver.add_point_heat_source(ix, iy, value - applied[0], *iz)
            applied[0] = value

    ctx.follow_time(values['P'], set_power, solver, f"feature '{feature_spec.name}' P")
    ctx.follow_parameters(feature_spec.params, values, ('P',), set_power, solver, f"feature '{feature_spec.name}'")
    return None


def _apply_fixed_temperature_domain(ctx, solver, feature_spec, values, selection):
    solver.add_fixed_temperature(ctx.domain_mask(selection.entities), values['temperature'],
                                 **held_outline(solver, selection.entities))
    return None


def _apply_out_of_plane_convection(ctx, solver, feature_spec, values, selection):
    """Loss through the top/bottom surfaces of a slab: h_volumetric = h * sides / thickness."""
    volumetric_coefficient = values['h'] * values['sides'] / values['thickness']
    solver.add_volumetric_loss(ctx.domain_mask(selection.entities), volumetric_coefficient, values['T_ext'])
    return None


def _apply_phase_change(ctx, solver, feature_spec, values, selection):
    """Latent heat on the selected cells / elements (HeatPhysics / FEMHeatMixin.add_phase_change; transient steps
    only)."""
    solver.add_phase_change(ctx.domain_mask(selection.entities), values['T_pc'], values['dT'], values['L'])
    return None


def _apply_initial_temperature(ctx, solver, feature_spec, values, selection):
    solver.set_initial_temperature(ctx.domain_mask(selection.entities), values['temperature'])
    return None


_apply_temperature_probe, _temperature_probe_result = make_point_probe('temperature', 'K')


def _apply_thermorefractive_noise(ctx, solver, feature_spec, values, selection):
    """ThermalNoiseMonitor on the selected window cells: an expression weighting now, a mode pair at the solve;
    contributions = the materials under the selection when there are several."""
    import numpy as np
    run_mask = ctx.domain_mask(selection.entities)   # run backend; the monitor holds host arrays
    mask = to_host(run_mask)
    window = solver.system.window
    cell_mask = mask[window]
    contributions = []
    for region in ctx.material_regions:   # cell-disjoint (later materials win), still masked during feature apply
        region_cells = to_host(region.mask[window]) & cell_mask
        if region_cells.any():
            contributions.append((region.name, region_cells))
    common = dict(axial_points=values['axial_points'], contributions=contributions if len(contributions) > 1 else (),
                  statistics=values['statistics'])
    uniform = values['axial_profile'] == 'uniform'
    axial_length = values['interaction_length'] if uniform else values['waist']
    if values['weighting'] == 'expression':
        weight = np.broadcast_to(to_host(ctx.eval_field(values['weight'], mask=run_mask)), mask.shape)[window]
        n_mirrors = sum(face in _IN_PLANE_FACES for face in mirror_faces(ctx.spec))
        monitor = ThermalNoiseMonitor(cell_mask, values['axial_profile'], axial_length,
                                      weight=np.where(cell_mask, weight, 0.0),
                                      axial_wavenumber=values['axial_wavenumber'], mirror_factor=2.0 ** n_mirrors,
                                      **common)
    else:
        monitor = ThermalNoiseMonitor(cell_mask, values['axial_profile'], axial_length,
                                      mode_pair=_mode_pair_request(values), **common)
    return solver.add_thermal_noise(monitor)


def _mode_pair_request(values):
    """ThermalNoiseMonitor mode_pair dict of a mode_pair / illumination weighting."""
    illuminated = values['weighting'] == 'illumination'
    return {'physics': values['mode_physics'],
            'incident': None if illuminated else (values['incident_selection'], values['incident_mode'],
                                                  values['incident_direction']),
            'collected': (values['collected_selection'], values['collected_mode'], values['collected_direction']),
            'illumination': values['illumination_physics'] if illuminated else None}


def _apply_particle_noise(ctx, solver, feature_spec, values, selection):
    """ThermalNoiseMonitor of dilute particles diffusing on the selected window cells (the liquid)."""
    mask = ctx.domain_mask(selection.entities)
    uniform = values['axial_profile'] == 'uniform'
    particle = {'index_increment': values['refractive_increment'] * values['molar_mass'] / N_A,
                'diffusivity': values['diffusivity'], 'number_density': values['concentration'] * N_A}
    monitor = ThermalNoiseMonitor(to_host(mask[solver.system.window]), values['axial_profile'],
                                  values['interaction_length'] if uniform else values['waist'],
                                  axial_points=values['axial_points'], mode_pair=_mode_pair_request(values),
                                  particle=particle)
    return solver.add_thermal_noise(monitor)


def _thermorefractive_noise_result(session, solver, monitor, feature_spec, options):
    return thermal_noise_result(monitor)


def _facet_mirror_factor(mesh, facets, planes) -> float:
    """core.mirror.touch_factor: 2 per mirror plane a node of the mesh facets (triangles: edges, tetrahedra: faces)
    lies on (MERGE_TOLERANCE / PLANE_TOLERANCE x the longest window side)."""
    import numpy as np
    if not planes:
        return 1.0
    three_d = mesh.points.shape[1] == 3
    nodes = np.unique((mesh.faces if three_d else mesh.edges)[facets])
    points = mesh.points[nodes]
    dimensions = points.shape[1]
    low, high = np.asarray(mesh.window[:dimensions]), np.asarray(mesh.window[dimensions:])
    tolerance = (PLANE_TOLERANCE if three_d else MERGE_TOLERANCE) * float(np.max(high - low))
    touched = set()
    for face in planes:
        axis = 'xyz'.index(face[0])
        if axis >= dimensions:
            continue
        plane = low[axis] if face.endswith('lo') else high[axis]
        if bool((np.abs(points[:, axis] - plane) <= tolerance).any()):
            touched.add(face)
    return touch_factor(planes, touched)


class ThermoelectricJunction:
    """Runtime object of a thermoelectric_junction feature (solver_hooks.ScalarFeature): <feature>_peltier_heat and
    <feature>_heat_flow of its mesh facets (FEMHeatMixin.thermoelectric_junction_totals) x the touch_factor of the
    mirror planes they reach."""

    def __init__(self, name, facets, factor):
        self.name = name
        self.facets = facets
        self.factor = float(factor)

    def feature_scalars(self, solver) -> dict:
        """{<feature>_peltier_heat, <feature>_heat_flow}; {} before the first solve or for a feature name that is no
        identifier (scalar_outputs declares none)."""
        if not solver.n_solves or not is_identifier(self.name):
            return {}
        flow, peltier = solver.thermoelectric_junction_totals(self.facets)
        return {f'{self.name}_peltier_heat': peltier * self.factor, f'{self.name}_heat_flow': flow * self.factor}


def _apply_thermoelectric_junction(ctx, solver, feature_spec, values, selection):
    """The window edges / faces of the selected outer faces and the outline edges (triangles) / interface faces
    (tetrahedra) of the selected objects, their surface part; returns their ThermoelectricJunction (the feature
    scalars)."""
    if ctx.domain.grid_kind not in FREE_MESH_KINDS:   # FeatureType.grids: validation refuses tensor meshes
        raise ValueError(f"thermoelectric_junction '{feature_spec.name}' runs on triangle / tetrahedron meshes only")
    facets = selected_facets(ctx, solver, selection)
    if not facets.size:
        raise ValueError(f"thermoelectric_junction '{feature_spec.name}': the selection holds no mesh edge / face")
    mesh = ctx.domain.mesh
    return ThermoelectricJunction(feature_spec.name, facets,
                                  _facet_mirror_factor(mesh, facets, mirror_faces(ctx.spec)))


class ContactLayer:
    """Runtime object of a contact_layer feature (solver_hooks.ScalarFeature): <feature>_heat_flow and
    <feature>_temperature_jump of the solver's layer `handle`, the flow x core.mirror.touch_factor of the mirror planes
    the layer's facets / cell faces reach (decided at the first read, once the solver knows the conducting ones)."""

    def __init__(self, name, handle, planes):
        self.name = name
        self.handle = handle
        self.planes = tuple(planes)   # model mirror faces
        self._factor = None

    def feature_scalars(self, solver) -> dict:
        """{<feature>_heat_flow, <feature>_temperature_jump}; {} before the first solve or for a feature name that is
        no identifier (scalar_outputs declares none)."""
        if not solver.n_solves or not is_identifier(self.name):
            return {}
        if self._factor is None:
            if solver.domain.grid_kind in FREE_MESH_KINDS:
                self._factor = _facet_mirror_factor(solver.domain.mesh, solver.contact_layer_facets(self.handle),
                                                    self.planes)
            else:
                self._factor = touch_factor(self.planes, solver.contact_layer_reached_faces(self.handle))
        flow, jump = solver.contact_layer_totals(self.handle)
        return {f'{self.name}_heat_flow': flow * self._factor, f'{self.name}_temperature_jump': jump}


def _apply_contact_layer(ctx, solver, feature_spec, values, selection):
    """The layer on the cell faces (tensor: HeatPhysics.add_contact_layer), outline edges (triangles) or interface
    faces (tetrahedra: FEMHeatMixin.add_contact_layer) of the selected objects, each oriented out of the first selected
    object holding exactly one of its two cells / elements; a constant h and A_K follow a reused sweep build, a value of
    T builds every value. Returns its ContactLayer (the feature scalars)."""
    conductance = contact_conductance(values, ctx.parameters, solver.name, feature_spec.name)
    if ctx.domain.grid_kind in FREE_MESH_KINDS:
        handle = _add_facet_contact_layer(ctx, solver, selection.objects, conductance)
    else:
        handle = apply_tensor_contact_layer(ctx, solver, feature_spec.name, selection.objects, conductance)
    if values['specify'] == PHONON_RADIATION or not isinstance(conductance, ContactLaw):
        names = [name for name in ('thickness', 'k_film', 'R_c', 'A_K')   # an unused value may be an expression of T
                 if isinstance(values[name], (int, float))]

        def set_conductance(*followed):
            followed_values = {**values, **dict(zip(names, followed))}
            solver.set_contact_coefficient(handle, contact_conductance(followed_values, ctx.parameters, solver.name,
                                                                       feature_spec.name))
        ctx.follow_parameters(feature_spec.params, values, names, set_conductance, solver,
                              f"feature '{feature_spec.name}'")
    return ContactLayer(feature_spec.name, handle, mirror_faces(ctx.spec))


def _add_facet_contact_layer(ctx, solver, objects, conductance) -> int:
    """FEMHeatMixin.add_contact_layer on the mesh facets of the objects' outlines; returns its handle."""
    import numpy as np
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        facets = ctx.boundary_edges(objects)
        pairs = ctx.domain.mesh.edge_elements[facets].astype(np.int64)
    else:
        facets = ctx.boundary_faces(objects)
        pairs = ctx.domain.mesh.face_elements[facets].astype(np.int64)
    inside = np.full(len(facets), -1, dtype=np.int64)
    for name in objects:
        member = np.asarray(to_host(ctx.domain_mask([name])), dtype=bool).reshape(-1)
        first, second = (np.where(pairs[:, side] >= 0, member[np.maximum(pairs[:, side], 0)], False)
                         for side in (0, 1))
        decided = (inside < 0) & (first != second)
        inside[decided] = np.where(first, pairs[:, 0], pairs[:, 1])[decided]
    inside = np.where(inside < 0, pairs[:, 0], inside)   # dropped at finalize (one side only) or both in one object
    return solver.add_contact_layer(facets, conductance, inside=inside)


# ---- validation helpers (CPU only) ----
def _time_mode(vctx, physics_spec, settings_values=None):
    """Resolved time_mode; the raw setting when the settings do not resolve (reported by the param checks)."""
    values = settings_values if settings_values is not None else vctx.values(settings_params(physics_spec),
                                                                             physics_spec.settings)
    if values:
        return values.get('time_mode')
    raw_settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return raw_settings.get('time_mode', 'stationary')


def _is_steady(study_type, time_mode):
    """True when heat is solved as a steady state (any study but time_dependent, or stationary time_mode)."""
    return study_type != TIME_DEPENDENT_STUDY or time_mode != 'transient'


def _study_text(vctx):
    """Lower-case label of the model's study type for messages (its name when the type is unknown)."""
    try:
        return vctx.registry.study_type(vctx.study_type).label.lower()
    except KeyError:
        return str(vctx.study_type)


def _starts_steady(vctx, physics_spec, settings_values=None) -> bool:
    """True for transient heat that starts from the steady state of its start loads (setting initial_state)."""
    values = settings_values or vctx.values(settings_params(physics_spec), physics_spec.settings) or {}
    return (not _is_steady(vctx.study_type, values.get('time_mode'))
            and values.get('initial_state') == STATIC_EQUILIBRIUM)


def _validate_initial_temperature(vctx, physics_spec, feature_spec, values):
    starts_steady = _starts_steady(vctx, physics_spec)
    if starts_steady or _is_steady(vctx.study_type, _time_mode(vctx, physics_spec)):
        return [Issue('info', feature_path(physics_spec, feature_spec),
                      ('the run starts from the steady state of its start loads (initial_state static_equilibrium), '
                       'which ' if starts_steady else 'initial temperature only drives transient heat; a steady solve ')
                      + 'uses it as the starting guess and as the temperature of non-conducting cells')]
    return []


def _validate_contact_layer(vctx, physics_spec, feature_spec, values):
    """definition_contact_layers.contact_layer_issues with the physics' T0 and azimuthal order."""
    settings = vctx.values(settings_params(physics_spec), physics_spec.settings) or {}   # None: reported there
    return contact_layer_issues(vctx, physics_spec, feature_spec, values, settings.get('T0'),
                                azimuthal_order_of(settings))


def _validate_convection(vctx, physics_spec, feature_spec, values):
    settings = vctx.values(settings_params(physics_spec), physics_spec.settings) or {}
    return validate_convection(vctx, physics_spec, feature_spec, values, settings.get('T0'),
                               azimuthal_order_of(settings))


def _validate_current_heating(vctx, physics_spec, feature_spec, values):
    return validate_current_heating(vctx, physics_spec, feature_spec, values,
                                    vctx.values(settings_params(physics_spec), physics_spec.settings) or {})


def _validate_moving_source(vctx, physics_spec, feature_spec, values):
    settings = vctx.values(settings_params(physics_spec), physics_spec.settings) or {}
    return validate_moving_source(vctx, physics_spec, feature_spec, values, settings, azimuthal_order_of(settings),
                                  _is_steady(vctx.study_type, _time_mode(vctx, physics_spec)))


_S2S_SHARED = ('side', 'enclosure', 'shadowing')   # one enclosure per physics: every feature agrees on these


def _validate_surface_to_surface(vctx, physics_spec, feature_spec, values):
    """Errors: axisymmetric / polar / spherical / 1D models and 3D sectors (no view factors there), mirror planes (the
    view factors do not see the image), side / enclosure / shadowing differing from an earlier enabled feature."""
    issues = []
    path = feature_path(physics_spec, feature_spec)
    settings_values = vctx.values(settings_params(physics_spec), physics_spec.settings) or {}
    if (is_axisymmetric(settings_values) or vctx.spec.dimensions == 1
            or vctx.spec.domain.coordinates != 'cartesian'):
        issues.append(Issue('error', path, 'surface-to-surface radiation needs a planar Cartesian 2D or a Cartesian '
                                           '3D model (no axisymmetric, polar, spherical or 1D view factors)'))
    if mirror_faces(vctx.spec) or any(feature.enabled and feature.type == _SYMMETRY_FEATURE
                                      for feature in physics_spec.features):
        issues.append(Issue('error', path, 'surface-to-surface radiation does not see mirror images: model the whole '
                                           'enclosure (remove the symmetry / mirror planes)'))
    if values is not None:
        for other in physics_spec.features:
            if other is feature_spec:
                break
            if not (other.enabled and other.type == feature_spec.type):
                continue
            other_values = vctx.values(HEAT_PHYSICS.feature_type(other.type).params, other.params)
            if other_values is None:
                continue
            differing = [name for name in _S2S_SHARED if other_values[name] != values[name]]
            if differing:
                issues.append(Issue('error', path, f"every surface_to_surface_radiation of a physics forms one "
                                                   f"enclosure: {', '.join(differing)} must equal those of "
                                                   f"'{other.name}'"))
        if on_triangles(vctx, physics_spec) or on_tetrahedra(vctx, physics_spec):
            issues.extend(_s2s_medium_issues(vctx, physics_spec, feature_spec, values, path))
    return issues


_S2S_PREVIEW_CELLS_3D = 48   # xy pixels along the longer side and z layers of the tetrahedra medium check


def _surely_conducts(properties, parameters):
    """True / False when a merged material's k_xx (else k; unset = 0) is a plain number > 0 / <= 0, None when unknown
    (a field- or state-dependent value, a material whose data does not resolve): the build's conducting test."""
    if properties is None:
        return None
    value = properties.get('k_xx', properties.get('k'))
    if value is None:
        return False
    number = plain_number(value, parameters)
    return None if number is None else number > 0.0


def _s2s_preview(vctx, selections):
    """(material index raster: 2D the preview (mx, my), 3D voxels (mx, my, mz) of the layer previews; one bool raster
    per selection) on the material preview pixels, None when the preview or a selection does not resolve."""
    import numpy as np
    from ...model.geometry import material_preview, preview_pixel_centers
    spec = vctx.spec
    try:
        entity_lists = [expand_entities(spec, selection) for selection in selections]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return None
    if not spec.is_3d:
        preview = vctx.material_map()
        if preview is None or not preview[0].size:
            return None
        image, _, extent = preview
        x_centres, y_centres = preview_pixel_centers(extent, image.shape)
        return image, [selection_mask(vctx.shapes, entities, x_centres, y_centres, None)
                       for entities in entity_lists]
    from ...model.geometry import domain_size_z
    try:
        size_z = domain_size_z(spec, vctx.parameters)
        layers = []
        for index in range(_S2S_PREVIEW_CELLS_3D):
            z = np.float32((index + 0.5) * size_z / _S2S_PREVIEW_CELLS_3D)
            layers.append((z, material_preview(spec, vctx.parameters, max_cells=_S2S_PREVIEW_CELLS_3D,
                                               shapes=vctx.shapes, z=z)))
    except (ValueError, KeyError, TypeError, ArithmeticError):   # reported by the geometry / domain checks
        return None
    image = np.stack([preview[0] for _, preview in layers], axis=-1)
    x_centres, y_centres = preview_pixel_centers(layers[0][1][2], image.shape[:2])
    masks = [np.stack([selection_mask(vctx.shapes, entities, x_centres, y_centres, z) for z, _ in layers],
                      axis=-1) for entities in entity_lists]
    return image, masks


def _s2s_medium_issues(vctx, physics_spec, feature_spec, values, path):
    """Triangles / tetrahedra (surface_radiation.mesh_patches refuses the same at run start): error when a material that
    surely conducts borders the feature's radiating surfaces on the medium side (the entity condition would act on
    both conducting sides), or one that surely does not conduct on the owner (solid) side. Judged on the material
    preview pixels (3D: _S2S_PREVIEW_CELLS_3D layers), so a part thinner than a pixel can escape it."""
    import numpy as np
    features = [feature for feature in physics_spec.features
                if feature.enabled and feature.type == feature_spec.type]
    if feature_spec not in features:
        return []
    preview = _s2s_preview(vctx, [feature.selection for feature in features])
    if preview is None:
        return []
    image, masks = preview
    union = masks[features.index(feature_spec)]
    union_all = np.logical_or.reduce(masks)
    outside = values['side'] == 'outside'
    owner = union if outside else ~union_all
    medium = ~union_all if outside else union
    merged = merged_materials(vctx)
    states = [_surely_conducts(properties, vctx.parameters) for _, properties, _ in merged]
    surely = np.array([False] + [state is True for state in states], dtype=bool)   # index 0: no material, k = 0
    surely_not = np.array([True] + [state is False for state in states], dtype=bool)
    conducting_medium, insulating_owner = set(), set()
    for axis in range(image.ndim):
        lower = tuple(slice(0, -1) if other == axis else slice(None) for other in range(image.ndim))
        upper = tuple(slice(1, None) if other == axis else slice(None) for other in range(image.ndim))
        for owner_side, medium_side in ((lower, upper), (upper, lower)):
            face = owner[owner_side] & medium[medium_side]
            medium_index = image[medium_side][face]
            owner_index = image[owner_side][face]
            conducting_medium.update(int(index) for index in np.unique(medium_index[surely[medium_index]]))
            insulating_owner.update(int(index) for index in np.unique(owner_index[surely_not[owner_index]]))

    def names(indices):
        return ', '.join(f"'{merged[index - 1][0].name}'" if index else 'no material' for index in sorted(indices))
    issues = []
    if conducting_medium:
        issues.append(Issue('error', path, f'on a triangle / tetrahedron mesh the radiating medium must not conduct '
                                           f'(k = 0: the radiation condition on the interface acts on every '
                                           f'conducting side), but {names(conducting_medium)} with k > 0 borders '
                                           f"these surfaces on the {values['side']} side: set k = 0 there, or use a "
                                           'tensor mesh'))
    if insulating_owner:
        issues.append(Issue('error', path, f'a radiating surface borders {names(insulating_owner)} without thermal '
                                           'conductivity on its solid side: set k > 0 there (the surface temperature '
                                           'is that of the conducting solid)'))
    return issues


def _validate_phase_change(vctx, physics_spec, feature_spec, values):
    """Info in a steady solve (latent heat only acts in transient steps); error for two enabled phase_change features
    whose selections may overlap (one transition per cell), and on triangles / tetrahedra for quadratic elements (the
    per-node enthalpy needs the row-sum lumped capacity of linear elements)."""
    issues = []
    path = feature_path(physics_spec, feature_spec)
    if _is_steady(vctx.study_type, _time_mode(vctx, physics_spec)):
        issues.append(Issue('info', path, 'latent heat only acts in transient steps (a time-dependent study with '
                                          "time_mode 'transient'); a steady solve ignores it"))
    if on_triangles(vctx, physics_spec) or on_tetrahedra(vctx, physics_spec):
        settings_values = vctx.values(settings_params(physics_spec), physics_spec.settings)
        # a type without the discretization setting (heat_fluid: always P1 on element meshes) is linear
        if (settings_values and DISCRETIZATION_PARAM.name in settings_values
                and element_order(settings_values) != 1):
            issues.append(Issue('error', path, "phase change on a triangle / tetrahedron mesh needs discretization "
                                               "'linear': each mesh node carries its own enthalpy on a lumped heat "
                                               'capacity, and quadratic elements have no positive lumped vertex '
                                               'capacity'))
    for other in physics_spec.features:
        if other is feature_spec:
            break
        if (other.enabled and other.type == 'phase_change'
                and _selections_overlap(other.selection, feature_spec.selection)):
            issues.append(Issue('error', path, f"its selection may overlap that of phase_change '{other.name}': a "
                                               'cell has one transition, make the selections disjoint'))
    return issues


def _has_phase_change(physics_spec) -> bool:
    return any(feature.enabled and feature.type == 'phase_change' for feature in physics_spec.features)


def _has_anchor(vctx, physics_spec):
    """True when an enabled feature fixes the temperature level (temperature, h > 0 convection, fixed domain) or an
    antiperiodic phi wrap does (no constant mode), or a coupled surface law (a film whose gas keeps its temperature)."""
    if antiperiodic_wrap(vctx) or surface_law_coupled(vctx.spec, physics_spec.name):
        return True
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _ANCHOR_FEATURES:
            continue
        if feature.type in _CONVECTIVE_FEATURES or feature.type in ('radiation', 'surface_to_surface_radiation'):
            values = vctx.values(HEAT_PHYSICS.feature_type(feature.type).params, feature.params)
            strength = 'h' if feature.type in _CONVECTIVE_FEATURES else 'emissivity'
            if values is not None and not convection_follows(feature.params) and not values[strength] > 0.0:
                continue
            if (feature.type == 'surface_to_surface_radiation' and values is not None
                    and values['enclosure'] == 'closed'):   # exchange only: no level
                continue
        return True
    return False


def _has_all_cell_sink(vctx, physics_spec):
    """True when an enabled h > 0 out-of-plane convection selects 'all' (it bounds the CG condition number)."""
    for feature in physics_spec.features:
        selection = feature.selection
        if (not feature.enabled or feature.type != 'out_of_plane_convection'
                or not isinstance(selection, (list, tuple)) or 'all' not in selection):
            continue
        values = vctx.values(HEAT_PHYSICS.feature_type(feature.type).params, feature.params)
        if values is not None and values['h'] > 0.0:
            return True
    return False


def _heat_physics(spec):
    """PhysicsSpecs of every heat physics in the model, in spec order."""
    return [physics for physics in spec.physics if physics.type == PHYSICS_TYPE_NAME]


def _material_issues(vctx, physics_spec, path):
    """k_xy (xy^2 < xx*yy) and conductor checks over the spec materials, reported once (by the first heat physics); an
    unset k, rho or cp: HEAT_UNSET_VALUES."""
    if not reports_model_checks(vctx, physics_spec, PHYSICS_TYPE_NAME):
        return []
    parameters = vctx.parameters
    issues, conducting = [], []
    selected_conductor = False
    for material, properties, _ in merged_materials(vctx):   # as the builder merges them
        if properties is None:   # unknown library / malformed properties (reported at the material): may conduct
            conducting.append(True)
            selected_conductor = selected_conductor or bool(material.selection)
            continue
        has_conductivity = conducts(properties, parameters, 'k')
        conducting.append(has_conductivity)
        if not material.selection:
            continue
        selected_conductor = selected_conductor or has_conductivity
        if evaluates_to(properties.get('k_xy'), parameters, lambda k_xy: k_xy != 0.0):
            indefinite = indefinite_cross_term_issue(material.name, properties, parameters, 'k', 0.0)
            if indefinite is not None:
                issues.append(indefinite)

    fraction = conducting_fraction(vctx, conducting)
    # a conductor smaller than a preview cell can be missed by the raster: only a warning then
    if fraction == 0.0 and not selected_conductor:
        issues.append(Issue('error', path, 'no physical cell has a thermal conductivity: assign a material '
                                           'with k to the heat domain'))
    painted = conducting_fraction(vctx, [True] * len(conducting))
    if fraction and painted < 1.0:   # an unset k is reported with the material's name, a k of 0 is meant
        issues.append(Issue('warning', path, f'{100.0 * (1.0 - painted):.3g}% of the domain has no material: heat '
                                             'does not conduct there'))
    return issues


def _sync_step(vctx):
    """Smallest runner step [s] known at validation: the EM Courant step and the time_step of every transient heat
    physics (inf when there is none)."""
    steps = [vctx.mesh.dt] if getattr(vctx.mesh, 'dt', None) else []
    for heat_spec in _heat_physics(vctx.spec):
        values = vctx.values(_SETTINGS, heat_spec.settings)
        if values and not _is_steady(vctx.study_type, values['time_mode']) and values['time_step'] > 0.0:
            steps.append(values['time_step'])
    return min(steps, default=math.inf)


def _cadence_issues(vctx, physics_spec, settings, steady, path):
    """Stride warnings: a transient heat step longer than time_step (implicit: stable, less accurate); a heat solve at
    (nearly) every EM step."""
    every = physics_spec.every
    if not isinstance(every, int):   # malformed every: reported by the generic checks
        return []
    time_step = settings.get('time_step')
    if not steady and time_step is not None and every > 1:
        dt_sync = min(time_step, _sync_step(vctx))
        if every * dt_sync > time_step * (1.0 + 1e-9):
            remedy = ('lower every or raise time_step' if dt_sync < time_step
                      else 'use every = 1 (time_step itself sets the heat step)')
            return [Issue('warning', path,
                          f'transient heat with every = {every} advances {every} * {dt_sync:.4g} s per step, more than '
                          f'its time_step {time_step:.4g} s: the implicit Euler step stays stable, but its first-order '
                          f'time error grows with the step, so transients shorter than {every * dt_sync:.4g} s are '
                          f'smeared (the steady state is unaffected); {remedy}')]
    em_dt = getattr(vctx.mesh, 'dt', None)
    if vctx.study_type == TIME_DEPENDENT_STUDY and em_dt and every < MIN_EM_STEPS_PER_SOLVE:
        return [Issue('warning', path,
                      f'heat is solved every {every} EM step(s) ({every * em_dt:.3g} s), and one CG solve costs far '
                      'more than an EM step: set every to a few hundred (one heat solve per Joule averaging window)')]
    return []


def _three_d_issues(vctx, physics_spec, settings_values, path):
    """3D model rules: planar geometry only, no out-of-plane convection, no k_xy, no thermal_noise study on tetrahedra
    (object surfaces: interface faces on tetrahedra, voxel faces of the object union on tensor boxes; 3D sectors refuse
    perimeter fluxes in mapped_domain_issues)."""
    issues = []
    tetrahedra = on_tetrahedra(vctx, physics_spec)
    if is_axisymmetric(settings_values):
        issues.append(Issue('error', path, "geometry 'axisymmetric' needs a 2D model (this model is 3D: size_z is "
                                           "set); use geometry 'planar'"))
    if tetrahedra and vctx.study_type == THERMAL_NOISE_STUDY:
        issues.append(Issue('error', path, 'the thermal_noise study needs a planar 2D heat physics on a tensor mesh'))
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type == 'out_of_plane_convection':
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                'out-of-plane convection stands in for the z faces of a 2D model; a 3D model has '
                                'them: use Convective cooling on z_lo / z_hi instead'))
    for material_name in cross_term_materials(vctx, 'k'):
        issues.append(Issue('error', ('material', material_name),
                            f"material '{material_name}' sets k_xy, which 3D heat '{physics_spec.name}' does not "
                            'support (no cross conduction in 3D): remove it'))
    return issues


def _selections_overlap(first, second):
    """True when two entity selections may share cells: either holds 'all', or they name a common entity."""
    first = set(first) if isinstance(first, (list, tuple)) else set()
    second = set(second) if isinstance(second, (list, tuple)) else set()
    return 'all' in first or 'all' in second or bool(first & second)


def _validate_thermorefractive_noise(vctx, physics_spec, feature_spec, values):
    """Study, planar 2D, the em_modes mode pair (type, mode numbers, no bend unless overridden) and heat capacity under
    the selection."""
    path = feature_path(physics_spec, feature_spec)
    issues = _noise_setup_issues(vctx, physics_spec, feature_spec, path, values)
    for material, properties, _ in selected_material_data(vctx.spec):   # unresolved ones: reported at the material
        if not _selections_overlap(material.selection, feature_spec.selection):
            continue
        missing = [name for name in ('rho', 'cp')
                   if not evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 0.0)]
        if missing:
            issues.append(Issue('error', path, f"material '{material.name}' may lie under the selection but sets no "
                                               f"positive {' / '.join(missing)}: a fluctuating cell without heat "
                                               'capacity has infinite temperature-noise variance; set rho and cp, or '
                                               'narrow the selection'))
    return issues


def _noise_setup_issues(vctx, physics_spec, feature_spec, path, values):
    """Shared noise-feature checks: thermal_noise study (info), planar 2D, the mode pair and the illumination, a
    warning for a mode number its selection ignores."""
    issues = []
    raw_params = feature_spec.params if isinstance(feature_spec.params, dict) else {}
    for role in ('incident', 'collected'):
        if f'{role}_mode' in raw_params and values.get(f'{role}_selection') not in (None, 'number'):
            issues.append(Issue('warning', path, f"{role}_mode is ignored: {role}_selection is "
                                                 f"'{values[f'{role}_selection']}' (set it to 'number' to use the "
                                                 'mode number, or remove the mode number)'))
    if vctx.study_type != THERMAL_NOISE_STUDY:
        issues.append(Issue('info', path, 'only a thermal_noise study computes the noise spectrum; this study leaves '
                                          'the result empty'))
    settings_values = vctx.values(_SETTINGS, physics_spec.settings)
    if vctx.spec.dimensions != 2 or is_axisymmetric(settings_values):
        issues.append(Issue('error', path, 'noise spectra need a planar 2D heat physics: the xy plane is the '
                                           'z-invariant cross-section'))
    if values['weighting'] in ('mode_pair', 'illumination'):
        issues.extend(_mode_pair_issues(vctx, path, values))
    if values['weighting'] == 'illumination':
        issues.extend(_illumination_issues(vctx, path, values))
    return issues


def _validate_particle_noise(vctx, physics_spec, feature_spec, values):
    """Study, planar 2D, the mode pair and the illumination (as thermorefractive_noise; no heat capacity needed)."""
    return _noise_setup_issues(vctx, physics_spec, feature_spec, feature_path(physics_spec, feature_spec), values)


def _mode_pair_issues(vctx, path, values):
    """The named physics is an em_modes physics without a bend (overridable) whose n_modes covers the mode numbers
    given; a warning for both families under a mirror."""
    name = values['mode_physics']
    if name is None:
        return [Issue('error', path, "weighting 'mode_pair' needs mode_physics: the name of an em_modes physics")]
    mode_spec = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if mode_spec is None:   # reported by the generic ref check
        return []
    if mode_spec.type != _MODE_PHYSICS_TYPE:
        return [Issue('error', path, f"mode_physics '{name}' is a {mode_spec.type} physics; it must be an em_modes "
                                     'physics')]
    mode_values = vctx.values(vctx.registry.physics_type(_MODE_PHYSICS_TYPE).settings, mode_spec.settings)
    if not mode_values:   # reported at that physics
        return []
    issues = []
    for role in ('incident', 'collected') if values['weighting'] == 'mode_pair' else ('collected',):
        if values[f'{role}_selection'] == 'number' and values[f'{role}_mode'] > mode_values['n_modes']:
            issues.append(Issue('error', path, f"{role}_mode {values[f'{role}_mode']} exceeds n_modes "
                                               f"{mode_values['n_modes']} of '{name}'"))
    mirrors = [face for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')
               if mode_values.get(f'bc_{face}') in MIRROR_SIGNS]
    if mirrors and values['collected_selection'] == 'te_and_tm':
        issues.append(Issue('warning', path, f"collected_selection te_and_tm with the mirror face(s) "
                                             f"{', '.join(mirrors)} of '{name}': a mirror keeps one mode family "
                                             'only, so one of the two finds no mode (run error); use a full domain '
                                             'or one family'))
    if mode_values['bend_radius'] != 0.0:
        issues.append(refusal_issue(
            vctx.spec, path, f"'{name}' solves a bent waveguide (bend_radius != 0), which is not z-invariant: thermal "
                             'noise needs a straight one',
            'the straight-guide formula with the fields and Re beta of the bent mode: good for a bend radius much '
            'larger than the mode, the temperature fluctuations along the bend and its radiation loss are left out'))
    return issues


def _illumination_issues(vctx, path, values):
    """The illumination physics is an em_fdfd_ez / _hz physics at the mode physics' wavelength (overridable); an info on
    mirrors."""
    name = values['illumination_physics']
    if name is None:
        return [Issue('error', path, "weighting 'illumination' needs illumination_physics: the name of an em_fdfd_ez "
                                     'or em_fdfd_hz physics on the same cross-section')]
    illumination_spec = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if illumination_spec is None:   # reported by the generic ref check
        return []
    if illumination_spec.type not in _ILLUMINATION_PHYSICS_TYPES:
        return [Issue('error', path, f"illumination_physics '{name}' is a {illumination_spec.type} physics; it must be "
                                     f"one of {', '.join(_ILLUMINATION_PHYSICS_TYPES)}")]
    illumination_values = vctx.values(vctx.registry.physics_type(illumination_spec.type).settings,
                                      illumination_spec.settings)
    mode_spec = next((physics for physics in vctx.spec.physics if physics.name == values['mode_physics']), None)
    if not illumination_values or mode_spec is None or mode_spec.type != _MODE_PHYSICS_TYPE:
        return []   # reported at that physics / by the mode-pair checks
    mode_values = vctx.values(vctx.registry.physics_type(_MODE_PHYSICS_TYPE).settings, mode_spec.settings)
    if not mode_values:
        return []
    issues = []
    wavelength, mode_wavelength = illumination_values['wavelength'], mode_values['wavelength']
    if abs(wavelength - mode_wavelength) > 1e-9 * mode_wavelength and model_check_level(vctx.spec) == ERROR:
        # overridden: the solved wavelengths decide (mode_pair_weighting reports)
        issues.append(refusal_issue(
            vctx.spec, path, f"illumination_physics '{name}' solves at {wavelength:.6g} m, mode_physics "
                             f"'{mode_spec.name}' at {mode_wavelength:.6g} m: set equal wavelengths",
            WAVELENGTH_CONSEQUENCE))
    mirrors = [face for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')
               if mode_values.get(f'bc_{face}') in MIRROR_SIGNS]
    if mirrors:
        issues.append(Issue('info', path, f"mirror face(s) {', '.join(mirrors)}: the illumination is mirrored with the "
                                          'parity of the collected mode, so only illumination of that parity is '
                                          'modelled (e.g. an x-cut quasi-TE mode with an antisymmetric x mirror '
                                          'pairs with an E_x-polarised em_fdfd_hz beam; an E_z-polarised em_fdfd_ez '
                                          'beam into it needs a full domain)'))
    return issues


def _thermorefractive_noise_memory(values, n_selected_cells, mesh):
    """Host: the window conduction operator copy (5 entries per cell), one complex SuperLU factor at a time, and the
    weighting / response vectors."""
    if mesh.kind != TENSOR_MESH:   # refused on element meshes (FeatureType.grids): nothing allocated
        return MemoryEstimate()
    cells = window_cell_count(mesh)
    return MemoryEstimate.from_items(host_items=(
        ('thermal noise operator (host CSR)', 5 * cells * (FLOAT64_BYTES + 4)),
        ('thermal noise SuperLU factor (host)', host_lu_bytes(cells)),
        ('thermal noise vectors (host)', 6 * cells * COMPLEX128_BYTES)))


def _phase_change_memory(values, n_selected_cells, mesh):
    """Device: the per-cell phase arrays (two int64 indices, T_pc, dT, L float64) and the window bool mask kept by the
    build, the latent diagonal and the float64 T kept between steps; in a transient step (phase_change.settle_phase_step
    on solver._CellStep, all float64) 18 window vectors: the step without latent heat 5, start, guess, iterate, F,
    change, three points of the search with their F, two temporaries; and 24 per phase cell. Triangles / tetrahedra
    (FEMHeatMixin, linear elements, host): the element mask, L per element and T_pc / dT per node; the kept lumped
    diagonal term (CSR + input copy); in a step 19 node vectors, 24 per phase node (the selection's share of the nodes)
    and the matrix with the latent diagonal (a second CSR beside the kept one)."""
    if mesh.kind in FREE_MESH_KINDS:
        nodes, row_entries = fem_time_system(mesh, 1)   # linear elements (validation refuses quadratic ones)
        elements = max(int(mesh.n_elements), 1)
        phase_nodes = int(math.ceil(nodes * min(max(int(n_selected_cells), 0) / elements, 1.0)))
        return MemoryEstimate.from_items(host_items=(
            ('phase change element and node arrays (host)', elements * (1 + FLOAT64_BYTES) + 2 * nodes * FLOAT64_BYTES),
            ('phase change lumped capacity diagonal (host, kept term)', nodes * (2 * FLOAT64_BYTES + 2 * 4)),
            ('phase change step vectors (host, transient)',
             19 * nodes * FLOAT64_BYTES + 24 * phase_nodes * FLOAT64_BYTES),
            ('matrix with the latent diagonal (host CSR, transient)',
             int(row_entries * nodes) * (FLOAT64_BYTES + 4) + nodes * 4)))
    cells = window_cell_count(mesh)
    selected = int(n_selected_cells)
    return MemoryEstimate.from_items(
        items=(('phase change cell arrays', 10 * selected * FLOAT64_BYTES + cells),),
        run_items=(('phase change step work', 18 * cells * FLOAT64_BYTES + 24 * selected * FLOAT64_BYTES),))


def _contact_facets(n_selected_cells, mesh) -> tuple:
    """(facets guessed as the surface of a compact selection (_selection_surface), dofs per facet trace at P2 (the
    default discretization: 3 on an edge, 6 on a face))."""
    return _selection_surface(n_selected_cells, mesh), 6 if mesh.kind == TETRAHEDRON_MESH else 3


def _contact_law_memory(values, mesh, context, faces) -> tuple:
    """(host items, run items) of a layer whose resistance follows T (else none): per face the arrays of contact_layers.
    ContactTerm (point, solved and weights at up to both sides, two jumps, h, crossing, inflow, the flux at the start)
    and its entry in z of the Krylov basis with three vectors beside it; shared by all such layers of the
    physics the loads and the kept first solution of a round."""
    if not follows_temperature(values, context.parameters):
        return (), ()
    followed = sum(feature.enabled and feature.type == CONTACT_LAYER_FEATURE
                   and follows_temperature(feature.params, context.parameters)
                   for feature in context.physics_spec.features)
    unknowns = (int(mesh.n_nodes + mesh.n_edges) if mesh.kind in FREE_MESH_KINDS else math.prod(mesh.window_axis_cells))
    per_face = (3 * 2 + 6 + min(KRYLOV_STEPS, faces) + 3) * FLOAT64_BYTES
    return ((('contact layer Newton and Krylov vectors (host)', faces * per_face),),
            (('contact layer heat of the Newton rounds (4 vectors)',
              math.ceil(4 * unknowns * FLOAT64_BYTES / followed)),))


def _contact_layer_memory(values, n_selected_cells, mesh, context):
    """Host: the kept jump term (k facet blocks of (2n)^2 float64 + int32 entries, again in the summed operator), the
    dof copies (about n per facet: value, copy tables, split incidences) and the cached result traces (two int64 dof
    and two float64 weight rows of n per facet). Tensor: per layer face the int64 cell indices (run backend: one per
    axis and the shifted one) and seven host float64 values, and per axis the window array of face factors alive in an
    assembly (float64 booked; the kept assembly maps: _memory_estimate)."""
    if mesh.kind not in FREE_MESH_KINDS:
        dimensions = 3 if _on_3d_mesh(mesh) else 2
        cells = math.prod(mesh.window_axis_cells) if dimensions == 3 else window_cell_count(mesh)
        faces = _selection_surface(n_selected_cells, mesh)
        factors = dimensions * int(cells) * FLOAT64_BYTES
        law, loads = _contact_law_memory(values, mesh, context, faces)
        return MemoryEstimate.from_items(
            (('contact layer face indices', (dimensions + 1) * faces * 8),), build_extra=factors, run_items=loads,
            host_items=(('contact layer face values (host)', 7 * faces * FLOAT64_BYTES),) + law,
            transient_items=(('re-assembly', 'contact layer face factors (window, per axis)', factors),))
    facets, trace = _contact_facets(n_selected_cells, mesh)
    return MemoryEstimate.from_items(host_items=sum(_contact_law_memory(values, mesh, context, facets), ()) + (
        ('contact layer jump term (host CSR, kept and summed)', 2 * facets * (2 * trace) ** 2 * (FLOAT64_BYTES + 4)),
        ('contact layer dof copies and split tables (host)', facets * trace * 8 * FLOAT64_BYTES),
        ('contact layer result traces (host)', 4 * facets * trace * FLOAT64_BYTES)))


def _junction_memory(values, n_selected_cells, mesh):
    """Host: the kept int64 facet list and, per scalar read, the full-numbering float64 Peltier load (P2 dofs ~2
    per element on triangles, ~1.5 on tetrahedra)."""
    if mesh.kind not in FREE_MESH_KINDS:
        return MemoryEstimate()
    facets, trace = _contact_facets(n_selected_cells, mesh)
    dofs_per_element = 1.5 if mesh.kind == TETRAHEDRON_MESH else 2.0
    return MemoryEstimate.from_items(host_items=(
        ('thermoelectric junction facets and dofs (host)', facets * (1 + trace) * 8),
        ('thermoelectric junction Peltier load (host, per read)',
         dofs_per_element * int(mesh.n_elements) * FLOAT64_BYTES)))


def _on_3d_mesh(mesh) -> bool:
    return mesh.kind == TETRAHEDRON_MESH or int(getattr(mesh, 'nz', 1)) > 1


def _selection_surface(n_selected_cells, mesh) -> int:
    """Surface facets of a selection, guessed as those of a compact one (2D: 4 sqrt(cells), 3D:
    6 cells^(2/3))."""
    selected = max(int(n_selected_cells), 1)
    return int(math.ceil(6.0 * selected ** (2.0 / 3.0) if _on_3d_mesh(mesh) else 4.0 * math.sqrt(selected)))


def _build_time_estimate(settings_values, mesh, context, shapes):
    """The surface-to-surface enclosure built at finalize (definition_enclosure.enclosure_time_items); the contact
    layers' dof split at finalize (fem.interface_layers: per layer a split of the union and a rebuilt full map,
    host passes over the element entity table) and their jump-term assembly."""
    items = []
    layers = [feature for feature in context.physics_spec.features
              if feature.enabled and feature.type == CONTACT_LAYER_FEATURE]
    if layers and mesh.kind in FREE_MESH_KINDS:
        local = 10 if mesh.kind == TETRAHEDRON_MESH else 6   # P2 element dofs
        facets = sum(_contact_facets(context.selection_cells(feature.selection, shapes), mesh)[0]
                     for feature in layers)
        trace = _contact_facets(0, mesh)[1]
        table_bytes = 4 * int(mesh.n_elements) * local * FLOAT64_BYTES   # sort / group / renumber passes
        items.append(TimeItem('contact layers: dof split and jump term', 'setup', 1.0, 'guess', (
            HostStream(len(layers) * table_bytes + facets * (2 * trace) ** 2 * 3 * FLOAT64_BYTES),
            PythonCalls(40 * len(layers)))))
    return TimeEstimate(tuple(items + enclosure_time_items(mesh, context, shapes)))


def _triangle_issues(vctx, settings_values, path):
    """Rules of heat on a triangle mesh (FEMHeatPhysics): no azimuthal order m != 0, no thermal_noise
    study (its operator is the finite-volume one)."""
    issues = []
    if azimuthal_order_of(settings_values):
        issues.append(Issue('error', path, 'azimuthal_order != 0 needs a tensor mesh (rectangular cells): the '
                                           'finite-element heat on triangles solves order 0 only'))
    if vctx.study_type == THERMAL_NOISE_STUDY:
        issues.append(Issue('error', path, 'the thermal_noise study needs heat on a tensor mesh (rectangular cells): '
                                           'assign the heat physics a mesh of kind tensor'))
    return issues


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: the shared mirror-feature rules (definition_helpers.mirror_feature_issues)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, settings_params(physics_spec))


def _validate_heat(vctx, physics_spec, settings_values):
    """Physics-level heat rules: anchors, materials, k_xy mesh, CG iteration limit, time mode, solve cadence."""
    path = ('physics', physics_spec.name)
    issues = []
    time_mode = _time_mode(vctx, physics_spec, settings_values)
    steady = _is_steady(vctx.study_type, time_mode)
    if time_mode == 'transient' and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, f"time_mode 'transient' is ignored in a {_study_text(vctx)} study: heat "
                                          'is solved as a steady state (only a time-dependent study runs it '
                                          'transient)'))
    starts_steady = _starts_steady(vctx, physics_spec, settings_values)
    if ((steady or starts_steady) and vctx.study_type != THERMAL_NOISE_STUDY and not _has_anchor(vctx, physics_spec)
            and not azimuthal_order_of(settings_values)):   # an order m != 0 anchors by its m^2 / r^2 term
        issues.append(Issue('error', path,
                            ('initial_state static_equilibrium: this model has no steady state to start from, since '
                             'nothing fixes its temperature; ' if starts_steady else '')
                            + 'a steady heat solve needs a temperature anchor: add a Temperature or Convection '
                            'boundary condition, a Fixed temperature (domain) or an Out-of-plane convection '
                            'feature (otherwise the temperature level is undetermined)'))
    issues.extend(cg_solver_issues(vctx, physics_spec, path, all_cell_sink=_has_all_cell_sink(vctx, physics_spec)))
    issues.extend(_cadence_issues(vctx, physics_spec, settings_values, steady, path))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path, both=BOTH_ON_A_FACE))
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)
    issues.extend(own_mirror_face_conflicts(vctx, physics_spec, _FACE_FEATURES, own_mirrors))
    issues.extend(mirror_face_issues(
        vctx, physics_spec, _FACE_FEATURES, path, _MIRROR_FACE_CONSEQUENCE,
        severity='error' if vctx.study_type == THERMAL_NOISE_STUDY else 'warning',
        faces=[face for face in mirror_faces(vctx.spec) if face not in own_mirrors]))
    issues.extend(held_object_conflicts(vctx, physics_spec, _HELD_FEATURES, _PERIMETER_FEATURES, path))
    issues.extend(_material_issues(vctx, physics_spec, path))
    if vctx.spec.is_3d:
        issues.extend(_three_d_issues(vctx, physics_spec, settings_values, path))
    elif is_axisymmetric(settings_values):
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, 'heat', cross_prefix='k'))
    issues.extend(azimuthal_order_issues(vctx, physics_spec, path, settings_values))
    issues.extend(mapped_domain_issues(vctx, physics_spec, _PERIMETER_FEATURES, 'k'))
    if on_triangles(vctx, physics_spec):
        issues.extend(_triangle_issues(vctx, settings_values, path))
    if vctx.spec.dimensions == 1:
        issues.extend(Issue('warning', feature_path(physics_spec, feature),
                            'out-of-plane convection in a 1D model: the model has no lateral faces (a slab is infinite '
                            'across, a cylinder along its axis), so the loss h sides / thickness (T - T_ext) acts per '
                            'volume. That is the fin equation, with T uniform across the thickness: right for a thin '
                            'plate or bar (cartesian) or a thin disc (polar) with h thickness / k << 1; a sphere has '
                            'no such faces, there it is only a volumetric sink')
                      for feature in physics_spec.features
                      if feature.enabled and feature.type == 'out_of_plane_convection')
    return issues


# ---- physics factory callbacks ----
def _create_heat(ctx, physics_spec, values):
    """HeatPhysics on ctx.domain (insulated faces until features apply) with the build's linear (pcg) and, in a
    thermal_noise study, shifted solvers; every study but time_dependent forces steady mode; thermal_noise needs no
    anchor (never CG-solved). Triangles: FEMHeatPhysics; tetrahedra: FEMHeatPhysics3D."""
    time_mode = values['time_mode'] if ctx.study_type == TIME_DEPENDENT_STUDY else 'stationary'
    solvers = ctx.solvers(physics_spec.name)
    time_step = values['time_step'] if time_mode == 'transient' else math.inf
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # FEM: discretization order, no azimuthal order / noise
        heat = FEMHeatPhysics(ctx.domain, T0=values['T0'], order=element_order(values), time_mode=time_mode,
                              time_step=time_step, axisymmetric=is_axisymmetric(values),
                              linear_solver=solvers['linear'])
        heat.set_initial_state(values['initial_state'])
        heat.awaits_surface_law = surface_law_coupled(ctx.spec, physics_spec.name)
        return heat
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:   # FEM 3D (fem.diffusion3d): discretization order, diagonal k
        from ..mechanics.contact_conduction import announce_contact_links
        heat = FEMHeatPhysics3D(ctx.domain, T0=values['T0'], order=element_order(values), time_mode=time_mode,
                                time_step=time_step, linear_solver=solvers['linear'])
        heat.set_initial_state(values['initial_state'])
        announce_contact_links(ctx.spec, physics_spec.name, heat)
        heat.awaits_surface_law = surface_law_coupled(ctx.spec, physics_spec.name)
        return heat
    heat = HeatPhysics(ctx.domain, bcs=HeatBoundaryConfig(), T0=values['T0'], time_mode=time_mode,
                       time_step=time_step,
                       axisymmetric=is_axisymmetric(values), azimuthal_order=azimuthal_order_of(values),
                       require_anchor=ctx.study_type != THERMAL_NOISE_STUDY,
                       linear_solver=solvers['linear'], shifted_solver=solvers.get('shifted'))
    heat.set_initial_state(values['initial_state'])
    return heat


def _steps_in_time(settings_values):
    return settings_values['time_mode'] == 'transient'


def _radiates(physics_spec) -> bool:
    return any(feature.enabled and feature.type in _RADIATING_FEATURES for feature in physics_spec.features)


def _heat_follows(physics_spec) -> bool:
    """Whether a heat of this physics follows its temperature in the Newton loop (nonlinear): radiation, h(T) or a
    current along the bar."""
    return _radiates(physics_spec) or bool(temperature_law_features(physics_spec))


def _couples_solves(context) -> bool:
    """Whether a round of the Newton loop takes several solves: terms with unknowns z of their own (nonlinear), a
    surface law with a closed gas."""
    return (any(feature.enabled and feature.type in (_S2S_FEATURE, CURRENT_FEATURE)
                for feature in context.physics_spec.features)
            or _contacts_follow(context) or surface_law_coupled(context.spec, context.physics_spec.name))


def _contacts_follow(context) -> bool:
    """Whether an enabled contact_layer has a resistance of T."""
    return any(feature.enabled and feature.type == CONTACT_LAYER_FEATURE
               and follows_temperature(feature.params, context.parameters)
               for feature in context.physics_spec.features)


def _operator_follows_state(context, transient) -> bool:
    """Whether the run re-assembles or refactorises the heat operator: k (transient: rho, cp) or a contact
    resistance follows a state or t, or a heat that follows the temperature (_heat_follows) is re-linearised (transient:
    per step; steady: per round), which refreshes the diagonal and sets the linear solver up again (multigrid re-setup
    / direct refactorisation) inside the run."""
    if (_heat_follows(context.physics_spec) or _contacts_follow(context)
            or surface_law_coupled(context.spec, context.physics_spec.name)):
        return True
    return material_follows_state(context, _CONDUCTIVITY_PROPERTIES + (('rho', 'cp') if transient else ()))


_CONDUCTIVITY_PROPERTIES = ('k', 'k_xx', 'k_yy', 'k_zz', 'k_xy')   # material properties of the heat operator


def _active_fraction(context, mesh, transient) -> float:
    """Element share of the materials joining the FEM heat system (k > 0; transient: rho and cp set; an out-of-plane
    convection loss: all), fem.diffusion.painted_fraction (1 without material_elements)."""
    names = _active_materials(context, transient)
    return 1.0 if names is None else painted_fraction(mesh, names)


def _active_materials(context, transient):
    """Names of the materials of _active_fraction; None: every element joins."""
    if _has_out_of_plane_loss(context.physics_spec):
        return None
    return possible_material_names(context.spec, lambda properties: (
        conducts(properties, context.parameters, 'k') or (transient and 'rho' in properties and 'cp' in properties)))


def _peltier_coupled(context) -> bool:
    """Whether an enabled currents_heat_peltier coupling writes this heat physics' thermoelectric slot."""
    return any(coupling.enabled and coupling.type == PELTIER_COUPLING and coupling.target == context.physics_spec.name
               for coupling in context.spec.couplings)


_PELTIER_LOAD_ITEM = 'Peltier load per solve (thermoelectric slot)'


def _peltier_memory(mesh, order):
    """The thermoelectric slot (float32 S J per axis and element, on quadratic elements per corner; run backend) and the
    host temporaries of the Peltier load per solve (fem.diffusion.gradient_load_estimates)."""
    axes = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    host, _ = gradient_load_estimates(mesh, order, 'Peltier load temporaries (host float64, per solve)',
                                      corner_passes=order - 1)
    values = axes * (axes + 1 if order > 1 else 1)
    return MemoryEstimate.from_items(
        ((f'thermoelectric slot S J ({values} x float32)', values * FLOAT32_BYTES * int(mesh.n_elements)),),
        host_items=host)


def _memory_estimate(settings_values, mesh, context):
    """T, Q, Q_ext (float32 full grid) plus the DiffusionSystem on the window (k_xy: 9-point pattern; 3D: 7-point on
    the window voxels, 9 slots with a cylindrical sector's phi wrap) at the linear solver's precision with its flux
    post-processing (transient phase), a cuDSS 'linear' factor (fem.diffusion.cudss_diffusion_estimate) and the
    line_block noise solver's run items; element meshes: the FEM system on the active elements."""
    transient = context.spec.study.type == TIME_DEPENDENT_STUDY and settings_values['time_mode'] == 'transient'
    cudss = cudss_back_end(context.solvers)
    follows_state = _operator_follows_state(context, transient)
    # a reused sweep build repainting k re-assembles and sets the solver up per value, in the run
    swept = material_follows_sweep(context, _CONDUCTIVITY_PROPERTIES)
    # a phase change refreshes the capacity and sets the solver up again per round (its latent diagonal
    # changes): HeatPhysics._set_phase_slope (refresh_capacity), the FEM system's solve_change
    phase = transient and _has_phase_change(context.physics_spec)
    refactorizes = follows_state or swept or phase
    if mesh.kind in FREE_MESH_KINDS:   # FEMHeatPhysics[3D]: T, Q, Q_ext, |q| per element + the FEM system
        estimator = fem_diffusion_estimate if mesh.kind == TRIANGLE_MESH else fem_diffusion_estimate_3d
        order = element_order(settings_values)
        fraction, names = _active_fraction(context, mesh, transient), _active_materials(context, transient)
        estimate = estimator(mesh, order, element_fields=4, direct=linear_solver_direct(context),
                             multigrid=linear_solver_multigrid(context), cudss=cudss, refactorizes=refactorizes,
                             active_fraction=fraction,
                             part=None if names is None else material_part(context.spec, names),
                             precision=linear_solver_precision(context), mixed=linear_solver_mixed(context))
        n_dofs, entries = fem_time_system(mesh, order)   # entries per row
        if _peltier_coupled(context):
            estimate = combine([estimate, _peltier_memory(mesh, order)])
        active = active_dofs(n_dofs, fraction)
        estimate = combine([estimate, network_memory(
            context.physics_spec, active, lambda: mesh_superlu_bytes(mesh, order, active, entries * active))])
        return _with_heat_method(estimate, settings_values, mesh, context, transient, follows_state,
                                 active_dofs(n_dofs, fraction), FEM_UNKNOWNS_TEXTS[order], entries,
                                 sources_work=(FEM_HOST_WORK_ITEM,), fem_order=order, swept=swept, phase=phase)
    fields = MemoryEstimate.from_items((('T, Q, Q_ext (3 x float32)', 3 * FLOAT32_BYTES * int(mesh.n_cells)),))
    precision = linear_solver_precision(context)
    # flux: heat_flux_magnitude (renderer reads, snapshots, error_indicator) after a solve; backend: where a multigrid
    # setup aggregates
    from ...model.schema import solver_backend
    # a contact layer re-assembles through build_laplacian (contact_layers.ContactDiffusionSystem._fused_pattern): its
    # kept maps and stages are booked as those of cut cells (2D) / of a phi wrap (3D: two build slots too many)
    contacts = any(feature.enabled and feature.type == CONTACT_LAYER_FEATURE
                   for feature in context.physics_spec.features)
    # conformal: cut cells keep the assembly maps (an upper bound where the domain's coordinates refuse them)
    solver_options = dict(mixed=linear_solver_mixed(context), multigrid=linear_solver_multigrid(context),
                          direct=linear_solver_direct(context), pcg=pcg_linear_solver(context.solvers), flux=True,
                          backend=solver_backend(context.spec),
                          conformal=bool(context.spec.solver_defaults.conformal_boundaries) or contacts,
                          refactorizes=refactorizes)
    wrap = mesh.domain_map is not None and mesh.domain_map.angle_wrap != 'none'   # phi wrap: 2 more build slots
    cross_term = not context.spec.is_3d and context.material_sets('k_xy')
    if context.spec.is_3d:
        window_cells = math.prod(mesh.window_axis_cells)
        system = diffusion_system_estimate(window_cells, precision, transient=transient, dimensions=3,
                                           factor_entries=window_factor_entries(context, mesh),
                                           wrap=wrap or contacts, **solver_options)
    else:
        window_cells = window_cell_count(mesh)
        # polar / spherical window: the system keeps one window array of r_c d_angle lengths
        polar = mesh.domain_map is not None and mesh.domain_map.kind != 'cartesian'
        system = diffusion_system_estimate(window_cells, precision, cross_term=cross_term, transient=transient,
                                           azimuthal=azimuthal_order_of(settings_values) != 0, wrap=wrap, polar=polar,
                                           **solver_options)
    parts = [fields, system,
             network_memory(context.physics_spec, window_cells,
                           lambda: host_real_lu_bytes(window_cells, 3 if context.spec.is_3d else 2, periodic=wrap))]
    row_entries = 7 if context.spec.is_3d else 9 if cross_term else 5
    if cudss:   # DiffusionDirectSolver factorises the kept A_solve
        parts.append(cudss_diffusion_estimate(window_cells, row_entries * window_cells,
                                              3 if context.spec.is_3d else 2, cudss, input_copy=False,
                                              refactorizes=refactorizes, symmetric_known=True))
    estimate = combine(parts)
    if context.spec.study.type == THERMAL_NOISE_STUDY:
        noise = _line_block_noise_estimate(mesh, context)
        method = _noise_method(mesh, context, estimate, noise, window_cells, row_entries)
        return replace(combine((estimate, noise)), methods=(method,))
    phase_work = (PHASE_NEWTON_ITEM,) if phase else ()
    return _with_heat_method(estimate, settings_values, mesh, context, transient, follows_state, window_cells,
                             _CELL_UNKNOWNS_TEXT, row_entries, sources_work=phase_work, swept=swept, phase=phase)


def _switched(settings_values, spec) -> bool:
    """A threshold switch of the model may take this physics' time steps again (coupling.threshold_switch)."""
    return (spec.study.type == TIME_DEPENDENT_STUDY and settings_values['time_mode'] == 'transient'
            and bool(model_switches(spec)))


def _run_memory_estimate(settings_values, mesh, context):
    """_memory_estimate, and beside threshold switches the state kept per step to take it back (step_state)."""
    estimate = _memory_estimate(settings_values, mesh, context)
    if not _switched(settings_values, context.spec):
        return estimate
    label = 'start of the time step kept for threshold switches'
    temperature = FLOAT32_BYTES * int(mesh.n_elements if mesh.kind in FREE_MESH_KINDS else mesh.n_cells)
    if mesh.kind in FREE_MESH_KINDS:
        n_dofs, _ = fem_time_system(mesh, element_order(settings_values))
        kept = MemoryEstimate.from_items(run_items=((f'{label}: T', temperature),),
                                         host_items=((f'{label}: nodal T (float64)', FLOAT64_BYTES * int(n_dofs)),))
    else:
        window_cells = math.prod(mesh.window_axis_cells) if context.spec.is_3d else window_cell_count(mesh)
        value_bytes = FLOAT32_BYTES if linear_solver_precision(context) == 'float32' else FLOAT64_BYTES
        kept = MemoryEstimate.from_items(run_items=((f'{label}: T and its rise on the window',
                                                     temperature + value_bytes * window_cells),))
    return combine((estimate, kept))


def _run_time_estimate(settings_values, mesh, context):
    """_time_estimate, and what has a number of solves that is not known before the run: a steady start, threshold
    switches."""
    estimate, missing = _time_estimate(settings_values, mesh, context), ()
    moving = _moving_source_items(mesh, context) if context.time_dependent else ()
    if moving:
        estimate = combine_time((estimate, TimeEstimate(moving)))
    if (context.time_dependent and settings_values['time_mode'] == 'transient'
            and settings_values['initial_state'] == STATIC_EQUILIBRIUM):
        missing += ('the steady state the run starts from (initial_state)',)
    if _switched(settings_values, context.spec):
        missing += ('switchings of the threshold switches (each takes about 2 to 4 more time steps of other lengths to '
                    'find its moment)',)
    return combine_time((estimate, TimeEstimate(not_estimated=missing))) if missing else estimate


# what the temperature is on the mesh (completes 'The temperature is ...'), per FEM element order
_CELL_UNKNOWNS_TEXT = 'one value per cell of the window'
FEM_UNKNOWNS_TEXTS = {1: 'one value per mesh node', 2: 'one value per mesh node and per edge midpoint'}
# run-time item label of the FEM host work per solve (_time_estimate)
FEM_HOST_WORK_ITEM = 'FEM host work per solve (loads, T, transfers)'
# ... of the phase change rounds beside their solves on a tensor window (_phase_newton_item)
PHASE_NEWTON_ITEM = 'phase change: rounds beside the solves (cell sweeps, step search)'
# the governing equations (SolveMethod.equation): steady conduction, or with the stored heat (transient); the boundary
# lines are the conditions the features set
_HEAT_BOUNDARIES = (r' \\ -k \frac{\partial T}{\partial n} &= h \left( T - T_{\infty} \right) + '
                    r'\varepsilon \sigma_{SB} \left( T^{4} - T_{\infty}^{4} \right) \quad \text{or} \quad T = T_{0}')
_HEAT_STEADY = r'-\nabla \cdot \left( k \nabla T \right) &= Q' + _HEAT_BOUNDARIES
_HEAT_TRANSIENT = (r'\rho c_{p} \frac{\partial T}{\partial t} - \nabla \cdot \left( k \nabla T \right) &= Q'
                   + _HEAT_BOUNDARIES)
_HEAT_SYMBOLS = (
    ('T', 'temperature'), ('k', 'thermal conductivity (a tensor for an anisotropic material)'),
    ('Q', 'heat source per volume (heat sources, coupled losses such as Joule or optical heating)'),
    (r'\frac{\partial T}{\partial n}', 'slope of the temperature along the outward normal of a boundary'),
    ('h', 'heat transfer coefficient of a convective boundary'), (r'T_{\infty}', 'ambient temperature'),
    (r'\varepsilon \sigma_{SB}', 'emissivity times the Stefan-Boltzmann constant (radiating boundaries)'),
    ('T_{0}', 'a held temperature (Temperature boundaries, fixed-temperature domains)'))
_HEAT_CAPACITY_SYMBOLS = (('\\rho', 'density'), ('c_{p}', 'specific heat capacity'), ('t', 'time'))
_HEAT_WORDS = DiffusionWords(
    field='the temperature', equations='The heat balance of each cell',
    sources_title='Add the heat sources',
    sources='The heat sources, the held temperatures and the boundary conditions become the right-hand side of the '
            'equations.',
    solution='One solve gives the temperature everywhere.',
    fields='The solution becomes the temperature of every cell (and the heat flux from it): the result you plot.',
    capacity='Each cell also gets its heat capacity over the time step, so a step solves for the new temperature.',
    equation=_HEAT_STEADY, symbols=_HEAT_SYMBOLS,
    unknown='T', unknown_text='temperature', coefficient='k', coefficient_text='thermal conductivity', source='Q',
    source_text='heat source per volume', capacity_density=r'\rho c_{p}',
    capacity_text='heat capacity, density times specific heat times volume', robin='h',
    robin_text='heat transfer coefficient', flux_text='heat',
    fields_equation=r'\mathbf{q} = -k \nabla T',
    fields_symbols=((r'\mathbf{q}', 'heat flux density [W/m^2], from the temperature differences across the faces'),))
# an enabled out_of_plane_convection: the loss h sides / thickness (T - T_ext) per volume
# (_apply_out_of_plane_convection -> add_volumetric_loss: a diagonal term), in the governing equation and the cell /
# element rows
_OUT_OF_PLANE_LOSS = r' + \frac{n h_{z}}{d} \left( T - T_{\infty} \right)'
_OUT_OF_PLANE_SYMBOLS = (
    (r'\frac{n h_{z}}{d}', 'out-of-plane convection: the model stands for a layer of thickness d whose n cooled '
                           'faces (1 or 2) each lose h_z (T - T_inf) per area; spread over the thickness it is a loss '
                           'per volume'),)


def _has_out_of_plane_loss(physics_spec) -> bool:
    return any(feature.enabled and feature.type == 'out_of_plane_convection' for feature in physics_spec.features)


def _with_out_of_plane_loss(words, physics_spec):
    """`words` with the volumetric loss of an enabled out_of_plane_convection feature (unchanged without one)."""
    if not _has_out_of_plane_loss(physics_spec):
        return words
    first, separator, rest = words.equation.partition(' &= Q')
    if not separator:
        raise ValueError(f"heat teaching: no ' &= Q' row to add the out-of-plane loss to in {words.equation!r}")
    return replace(words, equation=first + _OUT_OF_PLANE_LOSS + separator + rest,
                   symbols=words.symbols + _OUT_OF_PLANE_SYMBOLS, loss='h_{v}',
                   loss_text='out-of-plane loss per volume and kelvin, n h_z / d, on the cells of an out-of-plane '
                             'convection (0 elsewhere)',
                   loss_drive=r'h_{v} T_{\infty}')


def _followed_text(context) -> str:
    """The heats that follow the temperature, as the subject of a sentence of the method text; '' without one."""
    physics_spec = context.physics_spec
    law_types = {feature.type for feature in temperature_law_features(physics_spec)}
    parts = ((['radiated heat'] if _radiates(physics_spec) else [])
             + (['convection with its changing coefficient'] if 'convection' in law_types else [])
             + (['heat of the current'] if CURRENT_FEATURE in law_types else [])
             + (['heat through a contact with its changing resistance'] if _contacts_follow(context) else [])
             + (['heat that the coupled surface takes'] if surface_law_coupled(context.spec, physics_spec.name)
                else []))
    text = ' and '.join(([', '.join(parts[:-1])] if len(parts) > 1 else []) + parts[-1:])
    return f'The {text}' if text else ''


_COUPLED_TEXT = (' What one place adds to another (radiation between surfaces, the current that moves to cooler parts, '
                 'the change of a contact resistance, a gas that carries heat from one place to another) does not fit '
                 'on the diagonal: a few more solves with the same set-up find it in every round (GMRES).')


def _newton_repeat(followed, coupled, radiation):
    """The repeat step of a steady Newton loop (nonlinear.StateSolveMixin._solve_rounds)."""
    text = (f'{followed} follows the temperature it is solved for. It is linearised at the new temperature (Newton) '
            'and the steps from the solver set-up on repeat until the temperature there changes by less than '
            f'{STATE_TOLERANCE:.0e} (relative; the run fails if {MAX_SOLVES} rounds do not reach it).')
    if coupled:
        text += _COUPLED_TEXT
    if radiation:
        text += (' From a cold start the tangent of the fourth power would shoot over, so the next temperature is the '
                 'one that radiates the heat just solved.')
    return ('Repeat until the heat settles (Newton rounds)', text,
            dict(equation=r'q(T) \approx q\left( T_{m} \right) + q\'\left( T_{m} \right) \left( T - T_{m} \right)',
                 symbols=(('q(T)', 'heat lost (or, negative, released) per area or volume at the temperature T'),
                          ('T_{m}', 'temperature there after round m'),
                          (r'q\'\left( T_{m} \right)',
                           'the slope: a conductance to the surroundings added to the diagonal of the matrix')),
                 terms=('newton',) + (('gmres',) if coupled else ()), diagram='newton'))


def _with_heat_method(estimate, settings_values, mesh, context, transient, refactorizes, unknowns, unknowns_text,
                      row_entries, sources_work=(), fem_order=0, swept=False, phase=False):
    """The estimate with heat's solve method (fem.diffusion.diffusion_solve_method) in a stationary / time_dependent
    study or as a background physics: what repeats is the time stepping, the Newton rounds of a heat that follows T, a
    k(T) fixed point, or a coupled source. refactorizes: _operator_follows_state; fem_order: the Lagrange order on an
    element mesh (0: the finite-volume cells); swept: a reused sweep build repaints k, so the solver is set up per
    value; phase: a transient phase change (an enthalpy Newton per step, the solver set up per round). An optimization
    study (forward and adjoint solves per design) declares none yet."""
    from ...model.schema import solver_backend
    if context.spec.study.type == OPTIMIZATION_STUDY:
        return estimate
    radiation = _radiates(context.physics_spec)
    followed, coupled = _followed_text(context), _couples_solves(context)
    # a material value of the state (a heat that follows T or a contact resistance of T also makes refactorizes True)
    materials_follow = refactorizes and material_follows_state(
        context, _CONDUCTIVITY_PROPERTIES + (('rho', 'cp') if transient else ()))
    words = _with_out_of_plane_loss(replace(_HEAT_WORDS, equation=_HEAT_TRANSIENT,
                                            symbols=_HEAT_SYMBOLS + _HEAT_CAPACITY_SYMBOLS) if transient
                                    else _HEAT_WORDS, context.physics_spec)
    if transient:
        time_step = float(settings_values['time_step'])
        duration = step_duration(context.spec, context.registry, context.parameters)
        count = f' ({math.ceil(duration / time_step - 1e-9):,} time steps)' if duration and time_step > 0 else ''
        capacity = r'\mathbf{M}' if fem_order else r'\mathbf{C}'
        changes = []
        if materials_follow:
            changes.append('A material value that follows the temperature rebuilds the matrix and the solver set-up '
                           'first.')
        if followed:
            changes.append(f'{followed} is linearised at the temperature of the last step: the diagonal of the matrix '
                           'changes, so the solver is set up again. Where that temperature changes by more than '
                           f'{STEP_TOLERANCE:g} (relative) in the step, or the solve misses more than '
                           f'{MISSED_SHARE:g} of the change of that heat, the step is solved again from its start at '
                           'the new temperature (Newton).' + (_COUPLED_TEXT if coupled else ''))
        if phase:
            changes.append('Where a material melts or freezes, each step repeats two parts until the heat that is '
                           f'missing is below {PHASE_TOLERANCE:g} of the heat exchanged in the step (at most '
                           f'{PHASE_MAX_ITERATIONS} solves): every {"node" if fem_order else "cell"} is balanced '
                           'with its neighbours held, then a Newton solve with the latent heat on the diagonal (which '
                           'sets the solver up again) moves all of them, shortened while that lowers the energy '
                           'function whose minimum is the solution.')
        changed = bool(changes)
        if settings_values.get('initial_state') == STATIC_EQUILIBRIUM:
            changes.append('Before the first step the steady temperature of the start loads is solved, without the '
                           'heat capacity term'
                           + (', repeated until the temperatures and the values that follow them settle.'
                              if refactorizes else '.'))
        repeat = (f'Step through time{count} (implicit Euler)',
                  f"'{words.sources_title}', the solve and the write-back repeat at every time step of "
                  f'{time_step:.3g} s, starting from the last temperature. '
                  + ' '.join(changes if changed else ['The matrix and the solver set-up are kept.', *changes]),
                  dict(equation=(rf'\left( \frac{{{capacity}}}{{\Delta t}} + \mathbf{{K}} \right) '
                                 rf'\mathbf{{T}}^{{n+1}} = \frac{{{capacity}}}{{\Delta t}} \mathbf{{T}}^{{n}} + '
                                 r'\mathbf{b}^{n}'),
                       symbols=((r'\mathbf{T}^{n}', 'temperatures of every unknown at time step n'),
                                (capacity, 'the heat capacities: ' + ('the capacity (mass) matrix of the elements'
                                                                      if fem_order else
                                                                      'one per cell, on the diagonal')),
                                (r'\mathbf{K}', 'the conduction matrix built in the assemble step above'),
                                (r'\mathbf{b}^{n}', 'the sources and boundary values of the step: values that change '
                                                    'with time are taken at its start t_n (coupled sources as last '
                                                    'written), a first-order lag'),
                                (r'\Delta t', f'time step, {time_step:.3g} s')),
                       terms=(('implicit_euler',) + (('damped_newton',) if phase else ())
                              + (('gmres',) if coupled else ())),
                       diagram='time_steps:scheme=implicit_euler'))
    elif context.spec.study.type == TIME_DEPENDENT_STUDY:
        repeat = ('Solve again at every step of the study',
                  'The steady temperature is solved again at every step of the study, with the heat sources and '
                  'materials of that moment.')
    elif materials_follow:
        repeat = ('Repeat until the temperature settles (fixed point)',
                  'A material value follows the solved temperature: the matrix is rebuilt with the new values and '
                  'the steps repeat until the temperature stops changing.',
                  dict(equation=r'\mathbf{K}\left( \mathbf{T}_{m} \right) \mathbf{T}_{m+1} = \mathbf{b}',
                       symbols=((r'\mathbf{T}_{m}', 'temperatures after round m'),
                                (r'\mathbf{K}\left( \mathbf{T}_{m} \right)',
                                 'the matrix with the conductivities of those temperatures')),
                       diagram='iteration'))
    elif followed:
        repeat = _newton_repeat(followed, coupled, radiation)
    elif any(coupling.enabled and coupling.target == context.physics_spec.name for coupling in context.spec.couplings):
        repeat = ('Repeat while the coupled physics settle',
                  "A coupling changes the heat sources: the sources, the solve and the write-back repeat with the same "
                  'matrix until the coupled fields stop changing.', coupled_repeat_teaching(words, False))
    else:
        repeat = None
    method = diffusion_solve_method(
        estimate, words=words, linear=context.solvers.get('linear'), backend=solver_backend(context.spec),
        unknowns=unknowns, unknowns_text=unknowns_text, row_entries=row_entries, transient=transient,
        refactorizes=refactorizes or (bool(followed) and not transient) or swept, repeat=repeat,
        probes=diffusion_probe_count(context.physics_spec),
        face_values=time_following_values(context.physics_spec) if context.spec.study.type == TIME_DEPENDENT_STUDY
        else 0, sources_work=sources_work, fem_order=fem_order, dimensions=3 if context.spec.is_3d else 2,
        axisymmetric=not context.spec.is_3d and is_axisymmetric(settings_values))
    return estimate if method is None else replace(estimate, methods=(method,))


# run-time item labels of _noise_time_estimate (per noise operator, labelled by _noise_operator_label)
_NOISE_TRANSFER_ITEM = 'line-block solutions to the host'
_NOISE_SUMS_ITEM = 'host sums'


def _noise_operator_label(cells_x, cells_y) -> str:
    """Label prefix of one noise operator's run-time items (_noise_time_estimate)."""
    return f'noise spectra on {cells_x} x {cells_y} cells'


def _noise_method(mesh, context, estimate, noise, window_cells, row_entries):
    """SolveMethod of heat in a thermal_noise study (HeatPhysics.solve_thermal_noise): the build's steady matrix and
    linear solver (unused by the study), the harmonic noise operator, one shifted solve per (frequency, axial sample)
    on the 'shifted' job (line_block batches, else a host factorisation per shift) and the spectra sums. Only the heat
    window's operator names its run-time items; particle_noise operators (their selection's box) stay unclaimed."""
    from ...core.solve_method import MethodStep, SolveMethod
    from ...solvers.direct_estimates import time_item_labels
    from ...solvers.solve_steps import direct_solve_steps, line_block_solve_steps
    from ...solvers.sparse_direct import expected_back_end
    groups = diffusion_item_groups(estimate)
    built = tuple(HeldObject(label) for key in ('assembly', 'prepare', 'solve', 'fields') for label, _ in groups[key])
    study_settings = context.spec.study.settings if isinstance(context.spec.study.settings, dict) else {}
    listed = study_settings.get('frequencies')
    n_frequencies = (len(listed) if isinstance(listed, list) and listed
                     else count_value(study_settings.get('n_frequencies'), context.parameters, 31))
    features = [feature for feature in context.physics_spec.features
                if feature.enabled and feature.type in _NOISE_FEATURE_TYPES]
    shifts = sum(channels * channel_shifts for channels, channel_shifts in
                 (_noise_shifts(feature, context.parameters, n_frequencies) for feature in features))
    particles = any(feature.type == 'particle_noise' for feature in features)
    window = tuple(int(count) for count in mesh.window_axis_cells[:2])
    prefix = (_noise_operator_label(*window)
              if any(feature.type == 'thermorefractive_noise' for feature in features) else '')
    shifted = context.solvers.get('shifted')
    noise_groups = diffusion_item_groups(noise, role='shifted')
    chunk = tuple(HeldObject(label, until='shifts') for label, own in noise_groups['prepare'] if own)
    operator = tuple(HeldObject(label) for label, own in noise_groups['prepare'] if not own)
    solution = 'Each shift gives the temperature response of every cell to the readout weighting.'
    if shifted is not None and shifted.solver_type.name == 'line_block':
        cut, solved = line_block_solve_steps(
            'shifted', shifts=max(shifts, 1), unknowns=window_cells, lines=max(window), line_cells=min(window),
            solution=solution, operator=operator, chunk=chunk, prefix=prefix,
            what='shifts (frequencies x axial samples)' if shifts != n_frequencies else 'frequencies')
        # without the heat window's operator no item carries a label this method can name (particle boxes only)
        solve_steps = (cut, replace(solved, work=solved.work + (f'{prefix}: {_NOISE_TRANSFER_ITEM}',) if prefix
                                    else ()))
    else:   # HarmonicHeatOperator.spectral_densities: a host factorisation per shift (the run's backend aside)
        back_end = expected_back_end(shifted.values if shifted is not None else {}, 'cpu',
                                     n_unknowns=window_cells)
        labels = time_item_labels(back_end)
        solve_steps = direct_solve_steps(
            'shifted', back_end, symmetric=True, solution=solution, factorised='at every frequency',
            factor_work=(f"{prefix}: {labels['factorisations']}",) if prefix else (),
            solve_work=(f"{prefix}: {labels['solves']}",) if prefix else (), keys=('factorise_shift', 'shifts'))
    steps = (
        MethodStep('assemble', 'Balance each cell with its neighbours (finite volumes)',
                   f'The heat balance of each of the {int(window_cells):,} cells links its temperature to its '
                   f'neighbours: one large, mostly empty matrix with {int(row_entries)} entries per row. The build '
                   'also prepares the steady solver, which this study does not use.',
                   creates=built, terms=('finite_volume_balance',),
                   **diffusion_teaching(_with_out_of_plane_loss(_HEAT_WORDS, context.physics_spec), 0, 2,
                                         False)['assemble']),
        MethodStep('noise', 'Set up the noise equations (fluctuation-dissipation)',
                   'At a frequency f the temperature fluctuations obey the same conduction matrix plus j 2 pi f times '
                   'the heat capacity of each cell (and the conduction along the waveguide per axial sample). Held '
                   'cells do not fluctuate.'
                   + (' A particle monitor counts the particles diffusing in and out of its cells instead, with '
                      'their diffusivity in place of the conduction.' if particles else ''),
                   **_noise_operator_teaching(particles, _has_out_of_plane_loss(context.physics_spec))),
        *solve_steps,
        MethodStep('spectra', 'Add up the noise spectra',
                   f'At each of the {n_frequencies:,} frequencies the response is weighed with the readout and '
                   'summed over the cells: one value of the spectrum per frequency and per material part.',
                   work=(f'{prefix}: {_NOISE_SUMS_ITEM}',) if prefix else (),
                   **_noise_spectra_teaching(particles)))
    return SolveMethod(steps, set_up=f'The temperature is one value per cell of the window: {int(window_cells):,} '
                                     'unknowns. The build assembles the steady matrix; the noise equations are built '
                                     'from it in the study.', **_NOISE_EQUATIONS)


# the fluctuation-dissipation statement thermal_noise.py evaluates (its module header), before the axial transform
_NOISE_EQUATIONS = dict(
    equation=(r'X\left( t \right) &= \int w\left( \mathbf{r} \right) \delta T\left( \mathbf{r}, t \right) dV \\ '
              r'S_{X}\left( f \right) &= 4 k_{B} T_{0}^{2} \, \mathrm{Re} \int \bar{w} \, u \, dV, \quad \left( '
              r'\mathrm{j} 2 \pi f \rho c_{p} - \nabla \cdot k \nabla \right) u = w'),
    symbols=(('X', 'the read-out signal: a weighted average of the temperature fluctuations'),
             (r'\delta T', 'thermal fluctuation of the temperature'),
             ('w', 'readout weighting (from the optical modes or an expression)'),
             ('S_{X}', 'one-sided noise spectrum of X (fluctuation-dissipation theorem)'),
             ('u', 'response of the heat equation at frequency f to the weighting used as a heat source'),
             ('k_{B}, T_{0}', 'Boltzmann constant, mean temperature'), ('k', 'thermal conductivity'),
             (r'\rho c_{p}', 'density times specific heat')))


def _noise_operator_teaching(particles, loss=False) -> dict:
    """Teaching fields of the noise operator step (thermal_noise.py header): the harmonic heat equation per axial
    wavenumber (loss: with the out-of-plane loss the steady matrix holds); particles: also the number-density diffusion
    of a particle_noise monitor on its cells."""
    equation = (r'\left( \mathrm{j} 2 \pi f \rho c_{p} + k_{zz} q^{2}' + (r' + h_{v}' if loss else '')
                + r' - \nabla \cdot k \nabla \right) \tilde{u} &= w')
    symbols = ((r'\tilde{u}', 'temperature response of every cell to the readout weighting'),
               ('w', 'readout weighting: how strongly a temperature change in each cell moves the measured signal'),
               ('f', 'frequency of the spectrum'), ('q', 'wavenumber along the waveguide (one solve per axial sample)'),
               ('k_{zz}', 'thermal conductivity along the waveguide'), (r'\rho c_{p}', 'density times specific heat'))
    if loss:
        symbols += (('h_{v}', 'out-of-plane loss per volume and kelvin of an out-of-plane convection, n h_z / d (0 '
                              'elsewhere)'),)
    if particles:
        equation += (r' \\ \left( \mathrm{j} 2 \pi f + D q^{2} - \nabla \cdot D \nabla \right) \tilde{u}_{c} &= '
                     r'w_{c}')
        symbols += ((r'\tilde{u}_{c}', 'particle monitor: response of the particle number density on its cells (no '
                                       'flux through their edges)'),
                    ('D', 'diffusivity of the particles'),
                    ('w_{c}', 'weighting of one particle: its index change times the optical weighting'))
    return dict(equation=equation, symbols=symbols)


def _noise_spectra_teaching(particles) -> dict:
    """Teaching fields of the spectra step (thermal_noise.py header; particles: the Poisson number-density form)."""
    transform = (r'\int \frac{dq}{2 \pi} \left| \tilde{g}\left( q - q_{0} \right) \right|^{2} \mathrm{Re} \sum_{P} '
                 r'\bar{w}_{P} \tilde{u}_{P} V_{P}')
    equation = r'S_{X}(f) &= 4 k_{B} T_{0}^{2} ' + transform
    symbols = (('S_{X}', 'one-sided noise spectrum of the read-out signal X'),
               ('k_{B}', 'Boltzmann constant'), ('T_{0}', 'mean temperature'),
               (r'\tilde{g}', 'profile of the readout along the waveguide, in wavenumbers (q_0: its centre)'),
               (r'\bar{w}_{P}', 'complex conjugate of the weighting in cell P'),
               ('V_{P}', 'area of cell P (per metre along the waveguide)'))
    if particles:
        equation += r' \\ S_{X,c}(f) &= 4 n_{0} ' + transform.replace('w}_{P}', 'w}_{c,P}').replace(
            r'\tilde{u}_{P}', r'\tilde{u}_{c,P}')
        symbols += (('n_{0}', 'particle number density (independent particles: Poisson fluctuations)'),)
    return dict(equation=equation, symbols=symbols)


# where heat holds T, for the Jacobi-PCG condition estimate: held temperatures, the convective losses counted as held
_HELD_TEMPERATURE = HeldValues(feature_types=frozenset({'temperature', 'fixed_temperature_domain', 'convection',
                                                        'out_of_plane_convection'}))


def _moving_source_items(mesh, context) -> tuple:
    def resolve(feature):
        try:
            return resolve_values(MOVING_SOURCE_PARAMS, feature.params, context.parameters)
        except (ValueError, TypeError, KeyError):   # reported by validate
            return None
    return moving_source_time([feature for feature in context.physics_spec.features
                               if feature.enabled and feature.type == MOVING_SOURCE_FEATURE], resolve, mesh)


def _time_estimate(settings_values, mesh, context):
    """The DiffusionSystem recipe on the window (transient: time_step per step); triangles / tetrahedra: the 2D / 3D
    recipe at the active elements' Lagrange unknowns with their CSR entries per row (fem.diffusion.fem_time_system) plus
    the host work per solve (fem_solve_host_ops); a thermal_noise study: _noise_time_estimate."""
    if context.study.type == THERMAL_NOISE_STUDY:
        return _noise_time_estimate(mesh, context)
    transient = context.time_dependent and settings_values['time_mode'] == 'transient'
    held = None if transient else _HELD_TEMPERATURE   # implicit steps: the capacity term is not in the estimate
    # the operator is re-assembled only when k changes (a coupling writing Q leaves the build's factorisation)
    operator_changes = material_follows_state(context, _CONDUCTIVITY_PROPERTIES)
    iterations, solves_per_round = None, (1.0, 1)
    follows = (_heat_follows(context.physics_spec) or _contacts_follow(context)
               or surface_law_coupled(context.spec, context.physics_spec.name))
    if follows and _couples_solves(context):
        solves_per_round = _COUPLED_SOLVES_GUESS, KRYLOV_STEPS + 2
    if transient and _has_phase_change(context.physics_spec):
        # ~_PHASE_SOLVES_GUESS solves per step (a melting front), each with a new latent diagonal
        iterations = tuple(solves * per_round for solves, per_round in zip(
            (_PHASE_SOLVES_GUESS, PHASE_MAX_ITERATIONS * (MAX_SOLVES if follows else 1)), solves_per_round))
        solves_per_round = 1.0, 1
    elif follows:   # each round on a re-linearised loss (refactorisation); a step is mostly one
        iterations = (1.0 if transient else _STATE_ROUNDS_GUESS, MAX_SOLVES)
    operator_changes = operator_changes or follows
    if mesh.kind in FREE_MESH_KINDS:
        order = element_order(settings_values)
        unknowns, entries = fem_time_system(mesh, order)
        fraction = _active_fraction(context, mesh, transient)
        estimate = diffusion_time_estimate(context, active_dofs(unknowns, fraction),
                                           3 if mesh.kind == TETRAHEDRON_MESH else 2,
                                           transient=transient, time_step=settings_values['time_step'], held=held,
                                           operator_changes=operator_changes, entries_per_row=entries,
                                           iterations=iterations, solves_per_round=solves_per_round)
        # the FEM system's host work per solve (loads, T at the centroids, transfers), counted like its rhs
        rhs = next(item for item in estimate.items if item.label == DIFFUSION_RHS_ITEM)
        host = TimeItem(FEM_HOST_WORK_ITEM, 'solve', rhs.count, rhs.count_kind,
                        fem_solve_host_ops(mesh, order, transient), limit=rhs.limit, per_step=rhs.per_step,
                        counter=rhs.counter)
        network = network_time(context, unknowns=active_dofs(unknowns, fraction), entries=entries,
                               stencil_entries=7 if mesh.kind == TETRAHEDRON_MESH else 5,
                               dimensions=3 if mesh.kind == TETRAHEDRON_MESH else 2, held=held)
        items = [host]
        if _peltier_coupled(context):   # the Peltier load beside every solve (and the element means it reads)
            _, ops = gradient_load_estimates(mesh, order, '', corner_passes=order - 1)
            items.append(TimeItem(_PELTIER_LOAD_ITEM, 'solve', rhs.count, rhs.count_kind, ops, limit=rhs.limit,
                                  per_step=rhs.per_step, counter=rhs.counter))
        return combine_time((estimate, TimeEstimate(tuple(items)), network or TimeEstimate()))
    optimization = diffusion_optimization_iterations(context)   # forward + adjoint solve per design evaluation
    if optimization is not None:   # refuses radiation and transient runs
        iterations, solves_per_round = optimization, (1.0, 1)
    diffusivity = _largest_diffusivity(context) if transient else None
    if diffusivity is not None:
        held = _HELD_TEMPERATURE   # steps long against the diffusion time are conditioned as the steady operator
    estimate = diffusion_time_estimate(context, context.window_cells(), 3 if context.spec.is_3d else 2,
                                       cross_term=context.material_sets('k_xy'), transient=transient,
                                       time_step=settings_values['time_step'], held=held,
                                       operator_changes=operator_changes or optimization is not None,
                                       iterations=iterations, solves_per_round=solves_per_round,
                                       face_value_updates=time_following_values(context.physics_spec),
                                       diffusivity=diffusivity)
    if transient and _has_phase_change(context.physics_spec):
        return combine_time((estimate, TimeEstimate((_phase_newton_item(estimate, context.window_cells()),))))
    stencil = 7 if context.spec.is_3d else 9 if context.material_sets('k_xy') else 5
    network = network_time(context, unknowns=context.window_cells(), entries=stencil, stencil_entries=stencil,
                           dimensions=3 if context.spec.is_3d else 2, held=held)
    return estimate if network is None else combine_time((estimate, network))


def _phase_newton_item(estimate, window_cells):
    """Run-time item of the phase change rounds beside their solves: many small float64 calls on the window with blocking
    host reads, counted as the diffusion recipe's right-hand sides."""
    rhs = next(item for item in estimate.items if item.label == DIFFUSION_RHS_ITEM)
    calls = round(_PHASE_ROUND_CALLS + _PHASE_TRIALS_GUESS * _PHASE_TRIAL_CALLS)
    reads = round(_PHASE_ROUND_READS + _PHASE_TRIALS_GUESS * _PHASE_TRIAL_READS)
    ops = (elementwise(window_cells, 2 * calls, calls, FLOAT64_BYTES, launches=calls), PythonCalls(calls), Sync(reads))
    return TimeItem(PHASE_NEWTON_ITEM, 'solve', rhs.count, rhs.count_kind, ops, limit=rhs.limit, per_step=rhs.per_step,
                    counter=rhs.counter)


def _largest_diffusivity(context):
    """Largest k / (rho cp) [m^2/s] of the selected conducting materials; None when one of their values is unset,
    state-dependent or unresolved, or nothing conducts."""
    largest = 0.0
    for _, properties, _ in selected_material_data(context.spec, unresolved=True):
        if properties is None:
            return None
        isotropic = properties.get('k')
        components = [properties.get(name, isotropic) for name in ('k_xx', 'k_yy', 'k_zz')]
        conductivities = [plain_number(value, context.parameters) for value in components if value is not None]
        if None in conductivities:
            return None
        conductivity = max(conductivities, default=0.0)
        if conductivity <= 0.0:
            continue
        density, heat_capacity = (plain_number(properties.get(name), context.parameters) for name in ('rho', 'cp'))
        if not density or not heat_capacity:
            return None
        largest = max(largest, conductivity / (density * heat_capacity))
    return largest or None


_NOISE_FEATURE_TYPES = ('thermorefractive_noise', 'particle_noise')


def _noise_shifts(feature, parameters, n_frequencies) -> tuple:
    """(collected-mode channels, shifts per channel) of a noise feature: one shift per (frequency, axial sample), the
    Gauss-Hermite samples paired up at q0 = 0 (an expression's zero axial_wavenumber, a mode scattered forward into
    itself) as thermal_noise.axial_samples merges them."""
    params = feature.params if isinstance(feature.params, dict) else {}
    weighting = params.get('weighting', 'illumination' if feature.type == 'particle_noise' else 'mode_pair')
    channels = 2 if weighting != 'expression' and params.get('collected_selection') == 'te_and_tm' else 1
    samples = 1
    if params.get('axial_profile') == 'gaussian':
        samples = count_value(params.get('axial_points'), parameters, 8)
        if weighting == 'expression':
            zero_wavenumber = plain_number(params.get('axial_wavenumber', 0.0), parameters) == 0.0
        else:
            zero_wavenumber = (weighting == 'mode_pair'
                               and params.get('incident_selection', 'collected') == 'collected'
                               and params.get('incident_direction', 'forward')
                               == params.get('collected_direction', 'backward'))
        if zero_wavenumber:
            samples = (samples + 1) // 2
    return channels, n_frequencies * samples


def _noise_time_estimate(mesh, context):
    """Thermal noise spectra on the 'shifted' role: per noise feature and collected mode one shift per (frequency,
    axial sample), its contribution parts the right-hand sides; a line_block solver factors a channel in chunks of up
    to MAX_CHUNK_SHIFTS (a memory-bound chunk is not counted) on the heat window, a particle_noise feature on the
    window cells of its selection's bounding box. Not counted: rejected shifts (host SuperLU), operator set-up."""
    noise_features = [feature for feature in context.physics_spec.features
                      if feature.enabled and feature.type in _NOISE_FEATURE_TYPES]
    if not noise_features:
        return TimeEstimate()
    shifted = context.solvers.get('shifted')
    if mesh.kind != TENSOR_MESH or shifted is None:
        return TimeEstimate(not_estimated=('thermal noise spectra',))
    line_block = shifted.solver_type.name == 'line_block'
    study_values = context.study.values
    n_frequencies = len(study_values.get('frequencies') or ()) or max(int(study_values.get('n_frequencies') or 1), 1)
    window = tuple(int(count) for count in mesh.window_axis_cells[:2])
    entries_per_row = 9 if context.material_sets('k_xy') else 5
    n_materials = len(context.spec.materials)
    operators = {}   # (cells along x, cells along y, right-hand sides per shift) -> [shifts, line_block chunks]
    for feature in noise_features:
        if feature.type == 'particle_noise':
            key = (*context.selection_window_cells(feature.selection), 1)
        else:   # the materials under the selection as contribution parts when there are several
            key = (*window, n_materials if n_materials > 1 else 1)
        channels, channel_shifts = _noise_shifts(feature, context.parameters, n_frequencies)
        entry = operators.setdefault(key, [0, 0])
        entry[0] += channels * channel_shifts
        entry[1] += channels * math.ceil(channel_shifts / MAX_CHUNK_SHIFTS)
    total_shifts = sum(shifts for shifts, _ in operators.values())
    role_counters = ('solvers', context.name, 'roles', 'shifted', 'counters')
    parts = []
    for (cells_x, cells_y, n_rhs), (shifts, chunks) in operators.items():
        unknowns = float(cells_x * cells_y)
        work = dict(unknowns=unknowns, nnz=entries_per_row * unknowns, value_bytes=COMPLEX128_BYTES, dimensions=2,
                    solves=float(shifts), factorizations=float(shifts), rhs=float(n_rhs))
        if line_block:   # blocks along the shorter axis (LineBlockLayout.from_grid_cells: the cheaper n_blocks b^3)
            solver = context.solver_work('shifted', block_size=min(cells_x, cells_y), batch_shifts=shifts / chunks,
                                         **work)
            transfer = TimeItem(_NOISE_TRANSFER_ITEM, 'shift', float(shifts), 'exact',
                                (Transfer(COMPLEX128_BYTES * unknowns * n_rhs),))
            # the chunks are timed as a whole (LineBlockSolver 'shift_seconds')
            solver = TimeEstimate(tuple(replace(item, seconds_counter=role_counters + ('shift_seconds',))
                                        for item in solver.items + (transfer,)), solver.not_estimated)
        else:   # a host factorisation per shift whatever the run backend (HarmonicHeatOperator.spectral_densities)
            solver = context.solver_work('shifted', backend='cpu', **work)
        # one role runtime serves every operator: each counted item is its share of the role's counter
        share = shifts / total_shifts
        solver = replace(solver, items=tuple(replace(item, counter_scale=share) if item.counter else item
                                             for item in solver.items))
        # per shift and part: conj(drive) x response summed, the parts' sum and its product (host complex128 passes)
        sums = TimeItem(_NOISE_SUMS_ITEM, 'shift', float(shifts), 'exact',
                        (HostStream(5.0 * COMPLEX128_BYTES * unknowns * n_rhs),))
        parts.append(combine_time((solver, TimeEstimate((sums,)))).labelled(_noise_operator_label(cells_x, cells_y)))
    return combine_time(parts)


def _line_block_noise_estimate(mesh, context):
    """Run items of a line_block shifted solver (thermal_noise study): operator caches over the whole window (lines
    along the longer axis) and one shift of a chunk (chunk_size fits the rest to MEMORY_FRACTION of the free budget)."""
    study = context.spec.study
    noise_features = [feature for feature in context.physics_spec.features
                      if feature.enabled and feature.type in _NOISE_FEATURE_TYPES]
    shifted = context.solvers.get('shifted')   # present in a thermal_noise study only
    if shifted is None or shifted.solver_type.name != 'line_block' or not noise_features:
        return MemoryEstimate()
    sides = mesh.npml_sides
    window = (int(mesh.nx) - sides['x_lo'] - sides['x_hi'], int(mesh.ny) - sides['y_lo'] - sides['y_hi'])
    n_blocks, block_size = max(window), min(window)
    cells = window[0] * window[1]
    study_settings = study.settings if isinstance(study.settings, dict) else {}
    frequency_list = study_settings.get('frequencies') or []
    n_frequencies = (len(frequency_list) if isinstance(frequency_list, list) and frequency_list
                     else count_value(study_settings.get('n_frequencies'), context.parameters, 31))
    feature_params = [feature.params if isinstance(feature.params, dict) else {} for feature in noise_features]
    samples = max(count_value(params.get('axial_points'), context.parameters, 8)
                  if params.get('axial_profile') == 'gaussian' else 1
                  for params in feature_params)
    n_rhs = len(context.spec.materials) + 1   # contribution parts + 'other' at most
    precision = shifted.values['precision']
    entries_per_row = 9 if context.material_sets('k_xy') else 5
    entries = entries_per_row * cells
    # LineBlockSolver.chunk_size takes min(shifts, MAX_CHUNK_SHIFTS, MEMORY_FRACTION x pool room / per shift) (room:
    # budget - pool used, at most the free device memory), so a chunk never outgrows the budget: one shift is what must
    # fit, the run check takes the chunk the room holds (RoomSized)
    chunk = min(MAX_CHUNK_SHIFTS, max(n_frequencies * samples, 1))
    chunk_label = solver_item('shifted', f'thermal noise line-block chunk (1 of up to {chunk} shifts, sized to the '
                                         'free memory at run time)')
    shift_bytes = line_block_shift_bytes(n_blocks, block_size, cells, n_rhs, precision)
    return MemoryEstimate.from_items(
        run_items=((solver_item('shifted', 'thermal noise line-block operator'),
                    line_block_operator_bytes(n_blocks, block_size, cells, entries, 2, precision)),),
        room_sized=(RoomSized(chunk_label, shift_bytes, chunk, LINE_BLOCK_MEMORY_FRACTION),),
        transient_items=(('thermal noise chunk', chunk_label, shift_bytes),
                         # HarmonicHeatOperator: the system keeps no A_eff CSR, full_operator rebuilds it once
                         ('thermal noise operator', 'rebuilt A_eff of the heat system (DiffusionSystem.full_operator)',
                          diffusion_full_operator_bytes(cells, entries_per_row, entries_per_row,
                                                        FLOAT64_BYTES if linear_solver_precision(context) == 'float64'
                                                        else FLOAT32_BYTES))))


_MODE_PAIR = (('weighting', ('mode_pair',)),)
_ILLUMINATION = (('weighting', ('illumination',)),)
_COLLECTED = (('weighting', ('mode_pair', 'illumination')),)
_EXPRESSION = (('weighting', ('expression',)),)
_NOISE_PARAMS = (
    Param('weighting', 'choice', 'mode_pair', label='Weighting', choices=WEIGHTINGS,
          choice_labels=(('mode_pair', 'Scattering between two waveguide modes'),
                         ('illumination', 'Illumination scattered into a waveguide mode'),
                         ('expression', 'Expression')),
          help="mode_pair: X = amplitude scattered into collected_mode per incident amplitude (1 W modes of "
               "mode_physics, Lorentz reciprocity): w = omega eps0 / 4 sum_i 2 n_i dndT_i E_inc,i E_partner,i, the "
               "partner travelling against the collected direction (backward collection of a forward mode: |E_t|^2 "
               "- |E_z|^2; forward collection of the same mode: |E|^2, X = phase noise in rad), q0 = |beta_inc +- "
               "beta_coll|, n_i = sqrt(Re eps_ii). illumination: E_inc = the field [V/m] of illumination_physics "
               "(e.g. a gaussian_beam from the top), X in W^0.5, q0 = beta_coll, S in W/Hz (scales with the source "
               "amplitude squared). expression: w = weight, q0 = axial_wavenumber.",
          tip='What the noise is measured on.\n\n'
              '- Scattering between two waveguide modes: light of one mode scattered by temperature fluctuations '
              'into another (or the same) mode, using the modes of a mode-analysis physics.\n'
              '- Illumination scattered into a waveguide mode: light of a frequency-domain wave physics (for example '
              'a beam from the top) scattered into a waveguide mode.\n'
              '- Expression: a weighting function you give.'),
    Param('illumination_physics', 'ref', None, label='Illumination physics', ref_kind='physics', optional=True,
          visible_if=_ILLUMINATION,
          help='em_fdfd_ez (E along the waveguide) or em_fdfd_hz (E in the cross-section) physics giving the incident '
               'field: it solves the cross-section at k_z = 0 as a background physics of the thermal_noise study, at '
               "the wavelength of mode_physics. With a mirror face the illumination has the collected mode's parity "
               '(validation info).',
          tip='The frequency-domain wave physics that computes the illuminating light on the same cross-section.'),
    Param('mode_physics', 'ref', None, label='Mode physics', ref_kind='physics', optional=True,
          visible_if=_COLLECTED,
          help='em_modes physics (same model, straight waveguide) whose modes give the weighting; the thermal_noise '
               'study solves it first. Its ghost cells outside pec / pmc wall planes weigh 0.',
          tip='The waveguide mode physics whose modes scatter or collect the light.'),
    Param('incident_selection', 'choice', 'collected', label='Incident mode', choices=INCIDENT_SELECTIONS,
          choice_labels=(('collected', 'Same as each collected mode'), ('te', 'Fundamental quasi-TE'),
                         ('tm', 'Fundamental quasi-TM'), ('number', 'By mode number')),
          visible_if=_MODE_PAIR,
          help='collected = the collected mode itself (backscatter / phase noise), te / tm = the fundamental quasi-TE '
               '/ quasi-TM mode (as collected_selection), number = incident_mode.',
          tip='Which waveguide mode carries the incoming light: the collected mode itself, the fundamental mode of '
              'one polarisation, or a mode number.'),
    Param('incident_mode', 'int', 1, label='Incident mode number', min=1,
          visible_if=(('incident_selection', ('number',)),),
          help='em_modes rank (1 = highest Re n_eff), <= n_modes of mode_physics.',
          tip='Number of the waveguide mode that carries the incoming light (1 = highest effective index).'),
    Param('incident_direction', 'choice', 'forward', label='Incident direction', choices=DIRECTIONS,
          choice_labels=(('forward', 'Forward (+z)'), ('backward', 'Backward (-z)')),
          visible_if=_MODE_PAIR,
          help='backward: E_z sign flipped, beta -> -beta.',
          tip='Direction along the waveguide in which the incoming light travels.'),
    Param('collected_selection', 'choice', 'te', label='Collected mode', choices=COLLECTED_SELECTIONS,
          choice_labels=(('te', 'Fundamental quasi-TE'), ('tm', 'Fundamental quasi-TM'),
                         ('te_and_tm', 'Both fundamental modes'), ('number', 'By mode number')),
          visible_if=_COLLECTED,
          help='te / tm = the fundamental quasi-TE (E_x dominant) / quasi-TM mode: the highest-ranked mode with '
               'te_fraction > 0.5 / <= 0.5 (run error when none: raise n_modes; a mirror face keeps one family '
               'only); te_and_tm = both in one run, one spectrum each (prefix psd_te / psd_tm, extras suffix _te / '
               '_tm; twice the factorisations); number = collected_mode.',
          tip='Which waveguide mode collects the scattered light: the fundamental mode of one polarisation, both of '
              'them (one spectrum each, about twice the time), or a mode number.'),
    Param('collected_mode', 'int', 1, label='Collected mode number', min=1,
          visible_if=(('collected_selection', ('number',)),),
          help='em_modes rank (1 = highest Re n_eff), <= n_modes of mode_physics.',
          tip='Number of the waveguide mode that collects the scattered light (1 = highest effective index).'),
    Param('collected_direction', 'choice', 'backward', label='Collected direction', choices=DIRECTIONS,
          choice_labels=(('forward', 'Forward scattering'), ('backward', 'Backscattering')),
          visible_if=_COLLECTED,
          help='backward: q0 = beta_inc + beta_coll; forward: q0 = |beta_inc - beta_coll| (0 for the same mode); '
               'illumination: q0 = beta_coll either way (only the sign of the E_z cross term differs).',
          tip='Direction in which the collected light travels: backward for light scattered back toward the source.'),
    Param('weight', 'float', 1.0, label='Weighting function', unit='1/(K m^3)', field_dependent=True,
          visible_if=_EXPRESSION,
          help='w(x, y) at the cell centres: X = integral w dT dV (per unit z length times the axial profile), in '
               'units of w times K m^3.',
          tip='Weighting of the temperature change at each point; the noise is computed for the weighted '
              'integral of the temperature.'),
    Param('axial_wavenumber', 'float', 0.0, label='Axial wavenumber', unit='1/m', min=0.0, visible_if=_EXPRESSION,
          help='q0 of the weighting phase exp(-j q0 z) along z; 0 = uniform.',
          tip='How fast the weighting oscillates along the waveguide (radians per metre); 0 for none.'),
    Param('axial_profile', 'choice', 'uniform', label='Axial profile', choices=AXIAL_PROFILES,
          choice_labels=(('uniform', 'Uniform over a length'), ('gaussian', 'Gaussian spot')),
          help='Envelope g(z) along z. uniform: g = 1 over interaction_length L, S = L S_2D(q0) (exact once L >> '
               '1/q0 and the diffusion length sqrt(D / omega); at q0 = 0 and low f use gaussian). gaussian: g = '
               'exp(-z^2 / waist^2) (1/e^2 intensity radius waist), S = integral dq/2pi |g~(q - q0)|^2 S_2D(q) by '
               'Gauss-Hermite (exact for any waist).',
          tip='How the illuminated part of the waveguide is shaped along its length.'),
    Param('interaction_length', 'float', 1e-4, label='Interaction length', unit='m', min=0.0, min_exclusive=True,
          visible_if=(('axial_profile', ('uniform',)),),
          help='L of the uniform profile; the PSD scales with L.',
          tip='Length of waveguide over which the light interacts with the fluctuations.'),
    Param('waist', 'float', 1e-5, label='Spot radius', unit='m', min=0.0, min_exclusive=True,
          visible_if=(('axial_profile', ('gaussian',)),),
          help='w0 of g(z) = exp(-z^2 / w0^2); integral |g|^2 dz = w0 sqrt(pi / 2).',
          tip='Radius along the waveguide of a Gaussian illumination spot (where the intensity falls to 13.5 %).'),
    Param('axial_points', 'int', 8, label='Axial samples', min=1, max=64,
          visible_if=(('axial_profile', ('gaussian',)),),
          help='Gauss-Hermite nodes of the q integral, one factorisation per frequency each (equal |q| merged: q0 = '
               '0 halves the cost). 6-12 typical.',
          tip='Number of samples of the spot spectrum; each costs one solve per frequency. 6 to 12 is typical.'),
    Param('statistics', 'choice', 'classical', label='Statistics', choices=STATISTICS,
          choice_labels=(('classical', 'Classical'), ('quantum', 'Quantum (with zero-point fluctuations)')),
          help='classical: the fluctuation-dissipation weight k_B T0 (high-temperature limit). quantum: k_B T0 -> '
               '(hbar omega / 2) coth(hbar omega / (2 k_B T0)) at each analysis frequency (omega = 2 pi f), i.e. psd '
               'and every psd_* series times x coth x, x = hbar omega / (2 k_B T0): the symmetrised quantum spectrum, '
               'zero-point part included. It matters only where hbar omega is comparable to k_B T0, i.e. GHz at '
               'cryogenic temperatures (x = 1 at f = 41.7 GHz x T0 / 1 K; x coth x - 1 ~ x^2 / 3: 2e-7 at 10 GHz and '
               '300 K, 0.12 at 100 GHz and 4 K). variance, contribution_variances, static_variance and band_fraction '
               'stay classical (the zero-point part makes the quantum integral over f diverge logarithmically); extra '
               'key quantum_weight_max (largest x coth x of the band); key statistics in either case. Fourier heat '
               'diffusion is itself classical: where x is not small, check that the phonon mean free path and '
               'relaxation time still allow it.',
          tip='How the strength of the temperature fluctuations is counted.\n\n'
              '- Classical: the usual thermal noise.\n'
              '- Quantum: adds the quantum (zero-point) fluctuations. It changes the result only at very high '
              'frequencies for the temperature: from about 40 GHz per kelvin upward (40 GHz at 1 K, 12 THz at room '
              'temperature). The total variance and the share of it inside the frequency range keep their classical '
              'values.'),
)
_NOISE_DESCRIPTION = (
    'One-sided PSD of X = integral w(x, y) g(z) exp(-j q0 z) dT dV over the selected cells (thermal_noise study '
    'only; elsewhere the result stays empty): S_X(f) = 4 k_B T0^2 integral dq/2pi |g~(q - q0)|^2 Re sum conj(w) u dA, '
    '(j 2 pi f rho cp + k_zz q^2 - div k grad) u = w on the heat window. Assumes uniform T0, a z-invariant '
    'cross-section and isobaric (entropy) fluctuations only (no pressure / Brillouin part; dndT the measured '
    'isobaric coefficient). Held cells and Dirichlet faces do not fluctuate; insulated faces act as mirrors. A mirror '
    'plane lies on the window edge (keep the heat face there insulated) and doubles the result: mode_pair / '
    "illumination count the mode physics' mirror faces, expression every model mirror plane (the weight mirrored "
    'even). Every selected '
    'cell with w != 0 needs rho and cp > 0 (validation and run error). mode_pair: modes normalised to 1 W, so S is in '
    '(power fraction) / Hz and |X|^2 the scattered power per incident power; a heterodyne beat with local oscillator '
    'P_LO carries 4 P_LO P_in S. illumination: S in W/Hz, the scattered field as solved (static mean scattering '
    'excluded). expression: S in (w K m^3)^2 / Hz. Result xy over the study frequencies: series psd (all cells) and '
    'psd_db; with several materials also psd_<material> (self term; psd_other for cells in no material), psd_cross = '
    "psd - sum of the self terms (may be negative, integral 0) and psd_<material>_db (a colliding material name is a "
    'run error). Extra keys: variance (exact integral of psd: k_B T0^2 integral |w g|^2 / (rho cp) dV), '
    'contribution_variances (per material), static_variance (the never-relaxing q = 0 part of a region without '
    'temperature anchor, a delta at f = 0), band_fraction (share of variance - static_variance inside the solved '
    'band), axial_wavenumber,mirror_factor, axial_norm (integral |g|^2 dz [m]); mode_pair / illumination also wavelength, '
    'collected_mode, collected_n_eff, collected_te_fraction (and incident_mode). statistics quantum: every psd series '
    'times x coth x, x = hbar 2 pi f / (2 k_B T0) (symmetrised quantum FDT; the variances and band_fraction stay '
    'classical). Cost: one host SuperLU of the window '
    'per frequency, axial sample and collected mode.')

_SHARED_NOISE_PARAMS = {param.name: param for param in _NOISE_PARAMS}
_PARTICLE_PARAMS = (
    Param('weighting', 'choice', 'illumination', label='Weighting', choices=('illumination', 'mode_pair'),
          choice_labels=(('illumination', 'Illumination scattered into a waveguide mode'),
                         ('mode_pair', 'Scattering between two waveguide modes')),
          help='As thermorefractive_noise with dndT_i -> dn/dc * M / N_A: illumination S in W/Hz, mode_pair S in '
               '1/Hz.',
          tip='Which light the particles scatter: a frequency-domain illumination (for example a beam from the top) '
              'into a waveguide mode, or one waveguide mode into another (or itself, backward).'),
    *(_SHARED_NOISE_PARAMS[name] for name in ('illumination_physics', 'mode_physics', 'incident_selection',
                                              'incident_mode', 'incident_direction', 'collected_selection',
                                              'collected_mode', 'collected_direction')),
    Param('refractive_increment', 'float', 1.85e-4, label='Refractive index increment', unit='m^3/kg', min=0.0,
          min_exclusive=True,
          help='dn/dc in the liquid (1 mL/g = 1e-3 m^3/kg); proteins ~1.85e-4. With molar_mass: the index '
               'increment per particle dn/dc * M / N_A [m^3] (excess polarisability alpha / eps0 = 2 n_liquid times '
               'it).',
          tip='Change of refractive index per mass concentration of the particle (dn/dc).\n\nProteins: about '
              '1.85e-4 m^3/kg (0.185 mL/g).'),
    Param('molar_mass', 'float', 66.5, label='Molar mass', unit='kg/mol', min=0.0, min_exclusive=True,
          help='M (kg/mol = kDa); BSA 66.5.',
          tip='Molar mass of the particle in kg/mol (equal to kDa). BSA: 66.5.'),
    Param('diffusivity', 'float', 5.9e-11, label='Diffusion coefficient', unit='m^2/s', min=0.0, min_exclusive=True,
          help='Translational D in the liquid (Stokes-Einstein k_B T / (6 pi eta R_h)); BSA in water at 20-25 C: '
               '5.9e-11 to 6.1e-11.',
          tip='How fast the particle diffuses. BSA in water: about 6e-11 m^2/s.'),
    Param('concentration', 'float', 1e-6, label='Concentration', unit='mol/m^3', min=0.0, min_exclusive=True,
          help='Mean c (1 nM = 1e-6 mol/m^3); n0 = c N_A. The PSD scales with c, psd_single does not.',
          tip='Mean particle concentration in mol/m^3 (1 nM = 1e-6 mol/m^3). The spectrum scales with it.'),
    *(_SHARED_NOISE_PARAMS[name] for name in ('axial_profile', 'interaction_length', 'waist', 'axial_points')),
)
_PARTICLE_DESCRIPTION = (
    'Scattering spectrum of dilute particles (e.g. proteins) diffusing in the liquid on the selected cells '
    '(thermal_noise study only; independent of the heat materials): one-sided PSD of X = integral w(x, y) g(z) '
    "exp(-j q0 z) dc dV, dc the Poisson number-density fluctuation (<dc dc'> = n0 delta, n0 = c N_A). S_X(f) = 4 n0 "
    'integral dq/2pi |g~(q - q0)|^2 Re sum conj(w) u dA, (j 2 pi f + D q^2 - div D grad) u = w on the selected cells, '
    'which the particles cannot leave. w = the thermorefractive_noise weighting with dndT_i -> dn/dc * M / N_A (first '
    'Born / dipole, isotropic polarisability). Lineshape about D (q0^2 + 1/d^2) / (2 pi), d the evanescent decay '
    'length (BSA, q0 = beta: ~1 kHz). The coherent mean signal is not part of S. Not modelled: hindered diffusion '
    'near walls, binding, particle interactions. Result and extra keys as thermorefractive_noise plus series '
    'psd_single = psd / (n0 V_s) (one particle in the sensing volume V_s = (integral |w g|^2 dV)^2 / integral |w '
    'g|^4 dV) and keys bound_signal_max (|w|^2 of one particle bound at the strongest cell, W or power fraction) at '
    '(bound_signal_x, bound_signal_y), sensing_volume, particles_in_sensing_volume, index_increment [m^3], '
    'number_density. Cost: one host SuperLU of the selected cells per frequency and axial sample.')


# ---- type ----
_FEATURES = (
    FeatureType('temperature', 'Temperature', 'boundary_condition', 'boundary',
                params=(_temperature_param('Held on the selected outer faces or in the boundary cells inside the '
                                           'selected objects; follows reuse_build.'
                                           + ' A value of t: outer faces only (validation error for objects).',
                                           'Temperature held on the selected domain edges, or in the boundary cells '
                                           'just inside the selected objects.\n\n'
                                           'On domain edges it may change in time: write it as an expression of t.',
                                           time_dependent=True, follows_parameters=True),),
                summary='Holds the selected domain edges or object boundaries at a fixed temperature. A steady heat '
                        'solve needs at least one fixed temperature or cooling feature.',
                description='Fixed temperature (Dirichlet): outer faces at the face (half-cell conductance 2 k / dx); '
                            'on object perimeters the boundary cells inside the object are held, the value on their '
                            'faces toward the free cells (rectangular cells: the window edge is no perimeter, '
                            'select the outer face; conformal_boundaries: on the drawn outline). On cells held by two '
                            'features the later one wins; held cells ignore heat_flux / convection (validation '
                            f'warns on possible overlaps). Anchors a steady solve. {_CUT_TEXT}',
                apply=_apply_temperature, validate=_validate_temperature, grids=_FEM_GRIDS),
    FeatureType('heat_flux', 'Heat flux', 'boundary_condition', 'boundary',
                params=(Param('flux', 'float', 1e4, label='Inward heat flux', unit='W/m^2', time_dependent=True,
                              help='> 0 heats the domain or the object, < 0 extracts heat. Typical 1e3-1e6 (sunlight '
                                   '~1e3).',
                              tip='Heat flow per area into the domain or object; negative values extract heat.\n\n'
                                  'Typical 1e3 to 1e6; sunlight is about 1e3.'),),
                summary='Feeds a given heat flow per area in through the selected domain edges or object boundaries.',
                description='Prescribed heat flux. Outer faces: a Neumann condition; object perimeters: flux * '
                            'perimeter length / cell area into the boundary cells inside the object (true perimeter '
                            'length to ~2 %; conformal_boundaries: per cut-cell chord of the drawn outline; 3D: '
                            'perimeter area / cell volume of the voxel faces). Does not anchor a steady solve. '
                            + _CUT_TEXT,
                apply=_apply_heat_flux, grids=_FEM_GRIDS),
    FeatureType('convection', 'Convective cooling', 'boundary_condition', 'boundary',
                params=(_heat_transfer_coefficient_param(visible_if=(('h_from', ('value',)),)),
                        _ambient_temperature_param()) + CONVECTION_LAW_PARAMS,
                summary="Cools the selected domain edges or object boundaries toward a surrounding fluid at 'Ambient "
                        "temperature'. The coefficient is a number, a formula of the surface temperature, or that of "
                        'still air.',
                description='Convective loss h (T - T_ext) per area. Outer faces: a Robin condition in series with '
                            'the half cell; object perimeters: the boundary cells inside the object lose h * perimeter '
                            'length / cell area * (T - T_ext) (true perimeter length to ~2 %; conformal_boundaries: '
                            'h L / (1 + h delta / k_n) per cut-cell chord L at distance delta; 3D tensor meshes: h * '
                            'normal-weighted voxel face area, curved surfaces to a few %). Anchors a steady solve when '
                            'h > 0. h_from: h as a number, as an expression of the surface temperature, or natural '
                            'convection (free convection) in still air by published correlations. h is then taken at '
                            'every point of the surface and solved for together with the temperature (Newton, '
                            'derivative included; steady rounds as radiation); tensor object perimeters at the '
                            'boundary cell temperature with staircase weights (conformal_boundaries too), outer faces '
                            'at the face. Scalar outputs <feature>_h_mean (by area), _h_min and _h_max. Refused at an '
                            'azimuthal order m != 0, with a thermal network and with a design_region. The '
                            'correlations hold for a surface standing alone in open air: no narrow gaps, no fins, no '
                            f'neighbours that warm the air, and no radiation (add that feature). {_CUT_TEXT}',
                apply=_apply_convection, validate=_validate_convection, grids=_FEM_GRIDS),
    FeatureType('radiation', 'Surface-to-ambient radiation', 'boundary_condition', 'boundary',
                params=(Param('emissivity', 'float', 0.9, label='Surface emissivity', unit='1', min=0.0, max=1.0,
                              help='Hemispherical grey-body eps: oxidised metals and most dielectrics 0.8-0.95, '
                                   'silicon ~0.6, polished metals 0.02-0.1.',
                              tip='How strongly the surface radiates compared with a black body: 1 = black, polished '
                                  'metal about 0.05.'),
                        Param('T_amb', 'float', 293.15, label='Ambient temperature', unit='K', min=0.0,
                              min_exclusive=True,
                              help='Temperature of the enclosing surroundings (e.g. vacuum chamber walls).',
                              tip='Temperature of the surroundings that the surface radiates to.')),
                summary='Lets the selected domain edges or object boundaries radiate heat to surroundings at a given '
                        'temperature, as a hot chip or a micromachined device in vacuum does.',
                description='Grey-body loss eps sigma (T^4 - T_amb^4) per area from the boundary cells of the '
                            'selected outer faces and object perimeters (staircase weights, also under '
                            'conformal_boundaries), at the boundary cell temperature (error ~ h_r dx / (2 k), h_r = 4 '
                            'eps sigma T^3 ~ 5 W/(m^2 K) at 300 K). Adds to the face condition (with convection both '
                            'act). Solved by Newton rounds: a steady solve ends when the radiating temperatures change '
                            f'by < {STATE_TOLERANCE:.0e} relative and fails when {MAX_SOLVES} rounds do not reach it; '
                            f'a transient step takes more than one when they change by > {STEP_TOLERANCE:g} in it or '
                            f'the solve misses > {MISSED_SHARE:g} of the change of the heat. '
                            'Anchors a steady solve when eps > 0. Every surface sees only the ambient; '
                            'radiation exchanged between surfaces that see each other: surface_to_surface_radiation. '
                            + _CUT_TEXT,
                apply=_apply_radiation, grids=_FEM_GRIDS),
    FeatureType('surface_to_surface_radiation', 'Surface-to-surface radiation', 'boundary_condition', 'boundary',
                allow_outer_faces=False,
                params=(Param('emissivity', 'float', 0.9, label='Surface emissivity', unit='1', min=0.0, max=1.0,
                              help='Hemispherical grey-body eps of the selected surfaces (diffuse, 1 - eps reflected); '
                                   'other surfaces of the enclosure take their own feature.',
                              tip='How strongly these surfaces emit and absorb compared with a black body: 1 = black, '
                                  'polished metal about 0.05.'),
                        Param('T_amb', 'float', 293.15, label='Ambient temperature', unit='K', min=0.0,
                              min_exclusive=True,
                              help="Temperature of the surroundings seen through the ambient view factor 1 - sum_j "
                                   "F_ij (enclosure 'open'; unused when 'closed').",
                              tip='Temperature of whatever the surfaces see that is not another selected surface.'),
                        Param('side', 'choice', 'outside', label='Radiating side', choices=('outside', 'inside'),
                              choice_labels=(('outside', 'Outside the objects'), ('inside', 'Inside the objects')),
                              help="outside: the selected objects are solid and radiate into the space around them; "
                                   'inside: the selected objects are cavities (e.g. a k = 0 gap) whose walls radiate '
                                   'into them. The same for every such feature of the physics.',
                              tip='Whether the radiation travels around the selected objects or inside them (a '
                                  'cavity or gap).'),
                        Param('enclosure', 'choice', 'open', label='Enclosure', choices=('open', 'closed'),
                              choice_labels=(('open', 'Open to the ambient'), ('closed', 'Closed')),
                              help="open: what a surface does not see of the others it sees of the ambient at T_amb "
                                   "(anchors a steady solve); closed: the view factors are rescaled to sum to 1 (the "
                                   'selected surfaces enclose the medium completely; anchor the solve otherwise).',
                              tip='Open when the surfaces also see the surroundings; closed when they fully enclose '
                                  'the radiating space.'),
                        Param('shadowing', 'bool', True, label='Shadowing',
                              help='Test obstruction of every pair by the selected surfaces (ray tests); off for '
                                   'convex enclosures without obstacles (faster).',
                              tip='Whether surfaces may hide each other. Turn off only when nothing blocks the view '
                                  'between any two surfaces.')),
                summary='Radiation exchanged between surfaces that see each other (and with the surroundings), as '
                        'between a heater and its shield or across a vacuum gap.',
                description='Diffuse grey surface-to-surface radiation by the radiosity method. Patches: the faces '
                            'between the selected objects and the radiating medium (tensor meshes: cell / voxel faces, '
                            'each owned by its solid cell; triangles / tetrahedra: the interface edges / faces, the '
                            'medium must not conduct and the solid side must: a validation error judged on the '
                            'material preview pixels, the run refuses what a sub-pixel part hides). View factors: 2D '
                            'Hottel crossed strings of the mutually facing '
                            'parts (pairs partly obstructed: 4 x 4 sub-pairs by their centre rays), 3D the contour '
                            'integral from 2 x 2 Gauss points (point kernel for pairs straddling a plane, Gauss-point '
                            'rays for obstruction); A F symmetrised, rows capped at 1 (open) or scaled to 1 (closed). '
                            'Net loss per patch q = K sigma T^4 - b; Newton rounds as in radiation with '
                            'the whole exchange: the slope of each patch in the operator, the heat from the others '
                            'through a few more solves per round on the same factor (GMRES), so that closed '
                            'enclosures of low emissivity settle too. Only the selected surfaces radiate and '
                            'shadow; one enclosure per physics (side, '
                            f'enclosure and shadowing shared); at most {S2S_MAX_PATCHES} patches (dense matrices). '
                            'Planar Cartesian 2D or Cartesian 3D (no axisymmetric, polar or mirror planes).',
                apply=_apply_surface_to_surface, validate=_validate_surface_to_surface, grids=_FEM_GRIDS,
                memory_estimate=enclosure_memory_estimate, memory_estimate_context=True),
    FeatureType(_SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a structure '
                        'that is the same on both sides of them needs to be drawn.',
                description='Even mirror plane on outer faces: the face stays insulated (the solve is unchanged) and '
                            'becomes a model mirror plane: fields unfold T even across it '
                            '(Results.field(unfold=True)), field derived values reaching it add the signed image (T '
                            'integrates x 2, the normal heat flux to 0; max / min include the image). A heat source on the plane is half the source of the unfolded model; a '
                            'plane held at T_face is a temperature face instead. Errors: another heat face feature on '
                            'the same face, the x_lo axis of geometry axisymmetric (it unfolds without a feature) and '
                            'its x_hi cylinder, a polar / spherical domain (a 1D slab mirrors), an EM physics whose '
                            'mirror bc is not symmetric / antisymmetric there, parity_sectors.',
                validate=_validate_symmetry, grids=_FEM_GRIDS),
    FeatureType(CONTACT_LAYER_FEATURE, 'Contact layer (thin film or contact resistance)', 'boundary_condition',
                'boundary', allow_outer_faces=False,
                params=(Param('specify', 'choice', 'contact_resistance', label='Specify by',
                              choices=('film', 'contact_resistance', PHONON_RADIATION),
                              choice_labels=(('film', 'Thin film (thickness and conductivity)'),
                                             ('contact_resistance', 'Contact resistance'),
                                             (PHONON_RADIATION, 'Phonon radiation (low temperature)')),
                              help='film: a layer of thickness d and conductivity k_film, h = k_film / d; '
                                   'contact_resistance: R_c per area, h = 1 / R_c; phonon_radiation: the flux is '
                                   'A_K (T_in^4 - T_out^4), the Kapitza contact of two cold solids. The layer is not '
                                   'meshed: it stores no heat, so keep d well below the parts it separates.',
                              tip='Whether you know the layer as a thin film (its thickness and conductivity) or '
                                  'directly as a thermal contact resistance. Phonon radiation is for contacts below '
                                  'a few kelvin, where the heat crossing grows with the fourth power of the '
                                  'temperature.'),
                        Param('thickness', 'float', 1e-5, label='Film thickness', unit='m', min=0.0,
                              min_exclusive=True, follows_parameters=True, visible_if=(('specify', ('film',)),),
                              help='d of the film (not drawn: the parts on both sides touch in the geometry). Follows '
                                   'reuse_build.',
                              tip='Thickness of the thin layer between the parts. The layer is not drawn: the two '
                                  'parts touch in the geometry.'),
                        Param('k_film', 'float', 1.0, label='Film thermal conductivity', unit=_CONDUCTIVITY_UNIT,
                              min=0.0, min_exclusive=True, follows_parameters=True,
                              visible_if=(('specify', ('film',)),),
                              state_dependent=True,
                              help='k of the film material: a constant (follows reuse_build), or an expression of '
                                   'the interface temperature T (as R_c). Thermal grease ~1-5, epoxy ~0.2, solder '
                                   '~50.',
                              tip='Thermal conductivity of the film material: a constant, or an expression of the '
                                  'temperature T of the interface, e.g. 0.2*(1 + 1e-3*(T - 300)).\n\nThermal grease '
                                  'about 1 to 5, epoxy about 0.2, solder about 50.'),
                        Param('R_c', 'float', 1e-4, label='Contact resistance', unit='m^2 K/W', min=0.0,
                              min_exclusive=True, follows_parameters=True,
                              visible_if=(('specify', ('contact_resistance',)),), state_dependent=True,
                              help='Thermal contact resistance per area (temperature jump / heat flux): bare metal '
                                   'joints 1e-5 to 1e-3 (pressure, roughness), thermal grease or pads 1e-6 to 1e-5. '
                                   'A constant (follows reuse_build), or an expression of the parameters and T '
                                   '(<physics>_T), the mean (T_in + T_out) / 2 of the two temperatures on the faces '
                                   'of the layer, evaluated per cell face / mesh facet; it must stay finite and > 0 '
                                   '(run error). Not of t, x, y or another physics. 0 is refused: a perfect contact '
                                   'is no layer (disable the feature).',
                              tip='Temperature drop across the joint per unit heat flux through it. It may depend on '
                                  'the temperature T of the interface (the mean of its two sides), e.g. '
                                  '1e-4*(300/T).\n\nBare metal joints about 1e-5 to 1e-3, thermal grease or pads about '
                                  '1e-6 to 1e-5.'),
                        Param('A_K', 'float', None, label='Phonon radiation coefficient', unit='W/(m^2 K^4)', min=0.0,
                              min_exclusive=True, follows_parameters=True,
                              visible_if=(('specify', (PHONON_RADIATION,)),),
                              help='Flux A_K (T_in^4 - T_out^4) through the contact, T_in / T_out the temperatures on '
                                   'its two faces; between nearly equal ones the conductance is 4 A_K T^3. No built-in '
                                   'value: take a measured one (a measured Kapitza conductance h_K = c T^3 gives A_K = '
                                   'c / 4). Estimate from the speeds of sound alone (diffuse mismatch, every phonon '
                                   'scattered at the interface): A_K = 2.55e9 S_1 S_2 / (S_1 + S_2) with S = 1 / c_l^2 '
                                   '+ 2 / c_t^2 of each solid (c_l, c_t in m/s; 2.55e9 = pi^2 k_B^4 / (120 hbar^3)); '
                                   '2.55e9 S of either solid, every phonon crossing, is the upper limit. Phonons only: '
                                   'no electrons between two metals, and T well below the Debye temperatures. Not for '
                                   'an interface to helium by that estimate (measured values are 10 to 100 times '
                                   'above mismatch theory). Keep T0 of the physics near the temperatures of the '
                                   'parts. Follows reuse_build.',
                              tip='How much heat crosses the contact per area: the flux is this number times the '
                                  'difference of the fourth powers of the two temperatures. Take it from a '
                                  'measurement if you can; the help text of the program gives an estimate from the '
                                  'speeds of sound.')),
                summary='A thin resistive layer or imperfect contact between two touching parts: the temperature '
                        'jumps across the selected object boundaries, in proportion to the heat crossing them.',
                description='Thermal contact resistance / thin film on the boundaries of the selected objects where '
                            'they touch another conducting part (tensor: cell faces, triangles: outline edges, '
                            'tetrahedra: interface faces): T jumps across them and the flux h (T_in - T_out) crosses, '
                            'h = k_film / d, 1 / R_c, or with phonon_radiation A_K (T_in^2 + T_out^2)(T_in + T_out), '
                            'i.e. the flux A_K (T_in^4 - T_out^4). '
                            'Element meshes: the dofs are doubled along the layer '
                            '(fem.interface_layers), discretization order unchanged. Tensor meshes: a face of area A '
                            'conducts A / (d_1 / k_1 + 1 / h + d_2 / k_2), d the half cells, without a new unknown. '
                            'Both exact for a 1D layered strip. No heat is stored in the layer. Outline pieces '
                            'on the domain edge or beside a k = 0 material carry no layer (no heat crosses there: '
                            'pieces chosen at build, from the conductivities at T0); a layer ending inside a '
                            'conducting region stays continuous at its end nodes. h may follow the interface '
                            f'temperature: a steady solve takes Newton rounds until it changes by less than '
                            f'{STATE_TOLERANCE:g} (relative) and fails when {MAX_SOLVES} rounds do not reach it (a '
                            'resistance that jumps, or rises so fast that no steady state exists), a transient step '
                            'takes the same rounds, as radiation does. What leaves one side enters the '
                            'other exactly, at any step. Phonon radiation in the thermal_noise study is 4 A_K T0^3. '
                            'Element meshes: not combined with '
                            'convection, radiation (surface-to-ambient or surface-to-surface) or heat_flux on the same '
                            'outline (run error: they would act on one side), nor with a point heat source on a layer '
                            'node or periodic ties through it; temperature on the same outline holds both sides. '
                            'Tensor meshes: these act on the cells inside the object, so the layer lies outside them '
                            '(a held outline is held on its inner side); a curved or slanted outline is a staircase '
                            f'of too large an area: refused above {STAIRCASE_LIMIT:g} times the drawn surface '
                            '(solver_defaults.model_check), stating the factor; k_xy materials, '
                            'conformal_boundaries, an outline on the seam of an angle_wrap and a design_region in '
                            'the same physics are refused. Two contact_layer features may not '
                            'share a boundary (e.g. the common edge of two selected objects; within one feature it is '
                            'oriented out of the first listed object). Anchors nothing. Scalar outputs '
                            '<feature>_heat_flow and <feature>_temperature_jump (scalar_outputs).',
                apply=_apply_contact_layer, validate=_validate_contact_layer, grids=_FEM_GRIDS,
                memory_estimate=_contact_layer_memory, memory_estimate_context=True),
    FeatureType(THERMOELECTRIC_JUNCTION_FEATURE, 'Thermoelectric junction (Peltier heat)', 'monitor', 'boundary',
                summary='Reports the Peltier heat released or absorbed at the selected boundaries, and the heat '
                        'flowing in where they are held at a temperature. Use with the thermoelectric couplings.',
                description='Scalar outputs of the selected outer faces (their window edges / faces) and object '
                            'outlines (triangles: outline edges, tetrahedra: interface faces), triangle / tetrahedron '
                            'meshes only: <feature>_peltier_heat, the heat the thermoelectric terms of '
                            'currents_heat_peltier release at their dofs (> 0 released, < 0 absorbed; (S_1 - S_2) T '
                            'I at a junction crossed by the current I from material 1 to 2, -S T I where the current '
                            'enters material S through an outer face; the sum over those dofs of int S T J . grad w + '
                            'int S J . grad T w, exact for a uniform current), and '
                            '<feature>_heat_flow, the heat entering the domain at the held (temperature) dofs among '
                            'them (the reaction, Peltier flux included; ~0 on free dofs): the cooling power at a held '
                            'cold face. W; planar 2D W/m of depth; axisymmetric the whole ring; x 2 per mirror plane '
                            f'they reach. {_CUT_TEXT} Changes nothing in the solve; 0 Peltier heat without '
                            'the coupling.',
                apply=_apply_thermoelectric_junction, grids=(TRIANGLE_MESH, TETRAHEDRON_MESH),
                memory_estimate=_junction_memory),
    FeatureType('heat_source', 'Heat source', 'domain_condition', 'domain',
                params=(Param('Q', 'float', 1e12, label='Power density', unit='W/m^3', field_dependent=True,
                              time_dependent=True, follows_parameters=True,
                              help='2D: Q times the area is the power per m of depth. Must be finite on the selected '
                                   'cells. x, y (3D: z) or t, not both (a spot that moves: moving_heat_source); '
                                   'follows reuse_build.',
                              tip='Heat generated per volume. In a planar 2D model, power density times area gives '
                                  'watts per metre of depth.\n\n'
                                  'A steady solve ignores it in cells that neither conduct nor lose heat.'),),
                summary='Adds heat generated throughout the selected domains.',
                description='Adds Q to Q_ext on the selected cells (sources add; the coupled slot Q is separate). A '
                            'steady solve ignores it on cells that neither conduct nor lose heat.',
                apply=_apply_heat_source, grids=_FEM_GRIDS),
    FeatureType(MOVING_SOURCE_FEATURE, 'Moving heat source (laser, welding)', 'domain_condition', 'domain',
                params=MOVING_SOURCE_PARAMS, summary=_MOVING_SUMMARY, description=_MOVING_DESCRIPTION,
                apply=apply_moving_source, result=moving_source_result, result_kind='timeseries',
                validate=_validate_moving_source, grids=_FEM_GRIDS, memory_estimate=moving_source_memory),
    FeatureType(CURRENT_FEATURE, 'Current along the bar', 'domain_condition', 'domain', params=CURRENT_PARAMS,
                summary='Heat of an electric current that flows along a bar or wire, through its drawn cross-section '
                        '(busbars, cables, traces).',
                description='Joule heat of a total current along z (out of the drawn plane) through the selected '
                            'section of a busbar, cable or conductor: the voltage per metre E is the same over the '
                            'section, E = I / integral(sigma dA), so the current shares between cells and materials as '
                            'their conductivity says and heats with sigma E^2. sigma: the sigma_dc_zz or else the '
                            'sigma_dc of each material (cells without one carry nothing), divided by 1 + '
                            'resistivity_temperature_coefficient (T - resistivity_reference_temperature), or an '
                            'expression of the temperature of this physics, which is taken as it is. The resistance '
                            'rises with the solved temperature (Newton, in the matrix). A steady state that does not '
                            'exist ends the run with the message thermal runaway. Scalar outputs of the whole bar: '
                            '<feature>_heat_per_length, _voltage_per_length and _resistance_per_length. One feature '
                            'per current: bars in parallel share one, a go and return conductor take two. Direct '
                            'current or rms at low frequency: no skin or proximity effect, which counts once the '
                            'conductor is thicker than about the skin depth (copper: 9 mm at 50 Hz, 2 mm at 1 kHz); '
                            'then take magnetic_fields_ac with the coupling magnetic_heat_induction. Current in the '
                            'drawn plane or in 3D: electric_currents with currents_heat_joule. Planar Cartesian 2D '
                            'only. '
                            + _CUT_TEXT,
                apply=apply_current_heating, validate=_validate_current_heating, grids=(TENSOR_MESH, TRIANGLE_MESH),
                memory_estimate=current_heating_memory, reads_material_properties=CURRENT_MATERIAL_NAMES),
    FeatureType('point_heat_source', 'Point heat source', 'source', 'point',
                params=(Param('P', 'float', 1.0, label='Power', unit='W/m', time_dependent=True,
                              follows_parameters=True,
                              space_units=(('axisymmetric', 'W'), ('3d', 'W')),
                              help='Planar 2D: a line source along z, Q_ext += P / cell area in the cell containing '
                                   'the point; its temperature grows as the cell shrinks (logarithmic singularity). '
                                   "Axisymmetric: the ring's total power (on the axis cell a point source); 3D: a "
                                   'point source. 1D: per m^2 of a slab (W/m^2), per m of a cylinder (W/m), the whole '
                                   'sphere (W). Follows reuse_build.',
                              tip='Power per metre of depth, deposited in the cell that contains the point. In an '
                                  'axisymmetric or 3D model it is the total power in watts instead; in a 1D slab '
                                  'model it is watts per square metre of the plane.\n\n'
                                  'The temperature at the point keeps rising as the mesh is refined, as for any ideal '
                                  'line source.'),),
                object_kinds=('point',),
                summary='Heat source at a point, which in 2D is a line running through the depth of the model.',
                description='P deposited in the cell containing each point (on a cell edge: the cell on its +x / +y '
                            'side; triangles: the mesh node; tetrahedra: the exact point load). Points outside the '
                            'physical domain are an error.',
                apply=_apply_point_heat_source, validate=validate_points_inside, grids=_FEM_GRIDS),
    FeatureType('fixed_temperature_domain', 'Fixed temperature (domain)', 'domain_condition', 'domain',
                params=(_temperature_param('Held in every selected cell.',
                                           'Temperature the selected domains are held at for the whole run.'),),
                summary='Holds the whole selected domains at a fixed temperature, like an ideal heat sink or '
                        'reservoir.',
                description='Holds every selected cell at the temperature (heat flows in or out freely), the value on '
                            'their faces toward the free cells (half-cell conductance 2 k / dx of the free neighbour, '
                            "whatever the held cells' own k, so a k = 0 sink conducts; conformal_boundaries: on the "
                            'drawn edge); heat_flux_abs reads 0 inside. Anchors a steady solve.',
                apply=_apply_fixed_temperature_domain, grids=_FEM_GRIDS),
    FeatureType('out_of_plane_convection', 'Out-of-plane convection', 'domain_condition', 'domain',
                params=(_heat_transfer_coefficient_param(), _ambient_temperature_param(),
                        Param('thickness', 'float', 1e-6, label='Layer thickness', unit='m', min=0.0,
                              min_exclusive=True,
                              help='Out-of-plane (z) thickness of the slab; the loss scales as 1 / thickness.',
                              tip='Thickness of the layer the 1D or 2D model stands for, measured out of the plane.\n\n'
                                  'Thinner layers cool more strongly.'),
                        Param('sides', 'int', 2, label='Cooled sides', min=1, max=2,
                              help='Cooled slab faces: 1 (the other insulated) or 2 (top and bottom).',
                              tip='Number of cooled surfaces: 2 for top and bottom, 1 when the other surface is '
                                  'insulated.')),
                summary='Cools the selected domains through their top and bottom surfaces. Use it when the 2D model '
                        'stands for a thin membrane or chip layer.',
                description='Convective loss through the top / bottom faces of a thin slab (2D membrane or chip '
                            'layer): volumetric loss h * sides / thickness * (T - T_ext) on the selected cells (also '
                            'when axisymmetric). 1D models: the fin equation (validation warns). Not in 3D. Anchors '
                            'a steady solve when h > 0.',
                apply=_apply_out_of_plane_convection, grids=_BOTH_GRIDS),
    FeatureType('initial_temperature', 'Initial temperature', 'domain_condition', 'domain',
                params=(_temperature_param('At t = 0; other cells start at T0.',
                                           'Temperature of the selected domains at time zero; other cells start at '
                                           "'Reference temperature'.\n\n"
                                           'A steady solve uses it only as a starting guess.'),),
                summary='Starting temperature of the selected domains for transient heat.',
                description='Temperature of the selected cells at t = 0 for transient heat; a steady solve uses it '
                            'only as the starting guess and for cells that neither conduct nor lose heat (validation '
                            'info).',
                apply=_apply_initial_temperature, validate=_validate_initial_temperature, grids=_FEM_GRIDS),
    FeatureType('phase_change', 'Phase change (latent heat)', 'domain_condition', 'domain',
                params=(Param('T_pc', 'float', 273.15, label='Phase change temperature', unit='K', min=0.0,
                              min_exclusive=True,
                              help='Centre of the transition (melting point): solid below T_pc - dT / 2, liquid '
                                   'above T_pc + dT / 2.',
                              tip='Temperature at which the material melts or solidifies, e.g. 273.15 K for ice.'),
                        Param('dT', 'float', 1.0, label='Transition interval', unit='K', min=0.0, min_exclusive=True,
                              help='Width of the smoothed transition; the latent heat is released over it. Any '
                                   'width works with any time step; a pure substance melting at one temperature needs '
                                   'dT small against the temperature differences of interest.',
                              tip='Temperature range over which the material changes phase. Smaller is sharper and '
                                  'takes a few more solves per step.'),
                        Param('L', 'float', 3.34e5, label='Latent heat', unit='J/kg', min=0.0,
                              help='Latent heat of fusion per mass (ice 3.34e5, paraffin ~2e5, aluminium 3.97e5).',
                              tip='Heat absorbed per kilogram to melt the material (released again when it '
                                  'freezes).')),
                summary='Adds the latent heat of melting and solidification to the selected domains, so they '
                        'absorb heat at their melting temperature without warming up.',
                description='Enthalpy H = cp T + L alpha(T) per kg with the smoothed liquid fraction alpha = 3 s^2 - 2 '
                            's^3, s = (T - T_pc) / dT + 1/2 clipped to [0, 1] (output field phase_indicator = alpha, '
                            '0 outside phase_change domains). Each implicit-Euler step balances every cell with '
                            'its neighbours held and then takes a Newton step on all cells, in turn, until the missing '
                            f'heat is below {PHASE_TOLERANCE:g} of the heat exchanged in the step: energy-conserving, '
                            'for any dT and any step length (the step length only sets the time error). A step that '
                            f'does not settle in {PHASE_MAX_ITERATIONS} solves gives a run warning once more than 1e-3 '
                            'of the heat exchanged so far is missing, with that share. Needs rho and cp; '
                            'a steady solve ignores it (validation info). One phase_change per cell (overlaps are an '
                            'error). Triangles (planar or axisymmetric) and tetrahedra: linear elements only (an '
                            "error for discretization 'quadratic'; a solid that takes the temperature through "
                            'heat_solid_thermal_strain may stay quadratic on the same mesh); the enthalpy is per mesh '
                            'node on the row-sum '
                            'lumped capacity of the selected elements (each node: its share of rho cp and rho L), the '
                            'temperature recovered per node and every Newton solve factorises again; phase_indicator is '
                            'per element the mean of its nodes\' fractions; features of different T_pc / dT may not '
                            'share a mesh node (run error).',
                apply=_apply_phase_change, validate=_validate_phase_change, grids=_FEM_GRIDS,
                memory_estimate=_phase_change_memory),
    FeatureType('temperature_probe', 'Temperature probe', 'probe', 'point',
                object_kinds=('point',), max_entities=1, result_kind='timeseries',
                summary='Records the temperature at a point after every heat solve.',
                description='Temperature (K) of the cell containing the point after every heat solve: '
                            'time_dependent every heat step; stationary and the frequency-domain background stage one '
                            'per fixed-point iteration, all at t = 0.',
                apply=_apply_temperature_probe, result=_temperature_probe_result, validate=validate_points_inside,
                grids=_FEM_GRIDS),
    FeatureType('thermorefractive_noise', 'Thermorefractive noise', 'monitor', 'domain',
                params=_NOISE_PARAMS, result_kind='xy',
                summary='Spectrum of the noise that temperature fluctuations cause in light, for example light '
                        'scattered from one waveguide mode into another, or the phase of a guided mode. Computed by a '
                        "'Thermal noise' study.",
                description=_NOISE_DESCRIPTION,
                apply=_apply_thermorefractive_noise, result=_thermorefractive_noise_result,
                validate=_validate_thermorefractive_noise, memory_estimate=_thermorefractive_noise_memory),
    FeatureType('particle_noise', 'Diffusing particle scattering', 'monitor', 'domain',
                params=_PARTICLE_PARAMS, result_kind='xy',
                summary='Spectrum of the light scattered into a waveguide mode by dilute particles, such as proteins, '
                        "diffusing in the selected liquid. Computed by a 'Thermal noise' study.",
                description=_PARTICLE_DESCRIPTION,
                apply=_apply_particle_noise, result=_thermorefractive_noise_result,
                validate=_validate_particle_noise, memory_estimate=_thermorefractive_noise_memory),
    *diffusion_design_features('Thermal conductivity', _CONDUCTIVITY_UNIT, 0.1, 100.0, 'temperature', 'K',
                               refusal=lambda feature: 'radiation makes the steady solve nonlinear'
                               if feature.type in _RADIATING_FEATURES else
                               'h follows the temperature, which makes the steady solve nonlinear'
                               if feature.type == 'convection' and convection_follows(feature.params) else
                               'the heat of a current follows the temperature, which makes the steady solve nonlinear'
                               if feature.type == CURRENT_FEATURE else
                               'the adjoint derivative of a face with a contact layer is not implemented'
                               if feature.type == CONTACT_LAYER_FEATURE else None),
) + NETWORK_FEATURE_TYPES


def _scalar_outputs(settings_values, physics_spec):
    """<feature>_heat_flow / <feature>_temperature_jump of every enabled contact_layer and <feature>_peltier_heat /
    <feature>_heat_flow of every enabled thermoelectric_junction, the h of a convection that follows T, the totals of a
    current_heating (scalar_suffixes) and of a moving_heat_source, with an identifier name."""
    suffixes = {CONTACT_LAYER_FEATURE: _CONTACT_SCALARS, THERMOELECTRIC_JUNCTION_FEATURE: _JUNCTION_SCALARS,
                MOVING_SOURCE_FEATURE: MOVING_SOURCE_SCALARS}
    return tuple(f'{feature.name}_{suffix}' for feature in physics_spec.features
                 if feature.enabled and is_identifier(feature.name)
                 for suffix in suffixes.get(feature.type) or scalar_suffixes(feature))


HEAT_PHYSICS = PhysicsType(
    name=PHYSICS_TYPE_NAME,
    label='Heat Transfer in Solids',
    default_instance_name='heat',
    family='heat',
    dimensions=(1, 2, 3),   # 1D (symmetry 2.20): a 2D Domain one cell across, Automatic linear solver 'banded'
    coordinate_grids=('cartesian', 'polar'),
    group='heat',
    spaces_2d=('planar', 'cross_section', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Heat conduction in solids, either the steady state or changing in time. Domain edges without a boundary '
            'condition are insulated.',
    description='Anisotropic heat conduction, finite volumes on the rise T - T0, 2D per unit z length or 3D (7-point '
                'stencil with k_zz; object surfaces = the voxel faces of the object union, convection / heat_flux / '
                'radiation weighted by the smoothed normal, no k_xy, no out_of_plane_convection): '
                'steady state or implicit-Euler transient (time_mode), on the physical window (T edge-extended into '
                'an EM PML ring). Unreferenced outer faces are insulated (two boundary features on a face are refused). '
                'A steady solve needs an anchor: a temperature, h > 0 convection, radiation '
                '(surface_to_surface_radiation: an open enclosure), a fixed-temperature domain '
                'or out-of-plane convection. With EM in a time-dependent study set every to a few hundred EM steps '
                f'(validation warns below {MIN_EM_STEPS_PER_SOLVE}). Triangle meshes (planar or axisymmetric): '
                'elements of the discretization order on the conducting window elements; object perimeters are '
                'outline edges (heat_flux heats both sides), a point is its mesh node, T nodal; no azimuthal_order, '
                'noise features or thermal_noise study. Tetrahedra (3D): the same with interface faces; fields '
                'sampled on the uniform mesh lattice (no field derived values yet); host SuperLU warns above ~1e5 P2 '
                'unknowns.',
    settings=_SETTINGS,
    features=_FEATURES,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH),   # FEMHeatPhysics / FEMHeatPhysics3D
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=HEAT_UNSET_VALUES,
    material_schema=THERMAL_SCHEMA,
    state_fields=_STATE_FIELDS,
    output_fields=tuple(HeatRenderer.field_infos.values()),
    source_slots={'volumetric_power': ('W/m^3', 'Field Q: each transfer replaces it (PML ring ignored) with the sum '
                                                'of the heating couplings (em_heat_joule, currents_heat_joule, '
                                                'fluid_heat_convection, the magnetic and AC loss couplings, '
                                                'solid_heat_inelastic_work, ...).'),
                  THERMOELECTRIC_SLOT: ('W/(m^2 K)', 'S J per element, one (d, n_elements) array, or at the '
                                                     'element corners (d + 1, d, n_elements) (triangles / tetrahedra '
                                                     'only): the Peltier heat flux S T J enters as the '
                                                     'load int S T J . grad w, T of the solve before (lagged). '
                                                     'Written by currents_heat_peltier; each transfer replaces '
                                                     'it.'),
                  SURFACE_LAW_SLOT: ('', 'What a coupled surface heat law q(T) depends on besides T (triangles / '
                                         'tetrahedra, steady): for superfluid_heat_evaporation the chemical potential '
                                         '[m^2/s^2] of each film part.')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, THERMAL_NOISE_STUDY, OPTIMIZATION_STUDY),
    default_study={'type': STATIONARY_STUDY},
    # linear: the CG solves; shifted: (j omega C + q^2 k_zz A + K) u = w of the noise spectra (sparse_direct =
    # host SuperLU per shift, the reference, or an opt-in MUMPS / PARDISO host factor through the same factorize_host /
    # solve_host; line_block = batched GPU solves, mixed or double)
    solver_roles={'linear': CG_DIFFUSION_LINEAR_ROLE,
                  'shifted': SolverRole('complex_symmetric', 'sparse_direct', studies=(THERMAL_NOISE_STUDY,),
                                        precisions=('mixed', 'double'),
                                        setting_choices={'back_end': ('auto', 'scipy_splu', 'cusolver_qr')
                                                         + HOST_DIRECT_BACK_ENDS})},
    backends=('gpu', 'cpu'),   # numpy twins of the system / field kernels
    conformal_boundaries=True,   # cut cells (held edges, insulated walls, perimeter heat_flux / convection; 2D)
    conformal_coordinates=('cartesian', 'polar', 'spherical'),   # cut cells on the logical (r, angle) cells too
    create=_create_heat,
    steps_in_time=_steps_in_time,
    validate=_validate_heat,
    memory_estimate=_run_memory_estimate,
    time_estimate=_run_time_estimate,
    build_time_estimate=_build_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help=('Per enabled contact_layer: <feature>_heat_flow, the heat crossing the layer out of the '
                         'selected objects (W; planar 2D W/m of depth; axisymmetric the whole ring in W; with mirror '
                         'planes the unfolded layer), and <feature>_temperature_jump, the area-weighted mean T_in - '
                         'T_out across it (K). Per enabled thermoelectric_junction: <feature>_peltier_heat, the '
                         'Peltier heat released at the selection (W, < 0 absorbed), and <feature>_heat_flow, the heat '
                         'entering the domain at its held dofs (W); same units, triangle / tetrahedron meshes '
                         'only. Per enabled convection whose h_from is not value: <feature>_h_mean (by area), '
                         '<feature>_h_min and <feature>_h_max over its surface (W/(m^2 K)). Per enabled '
                         'current_heating, of the whole bar: <feature>_heat_per_length (W/m), '
                         '<feature>_voltage_per_length (V/m) and <feature>_resistance_per_length (ohm/m). Per '
                         'enabled moving_heat_source: <feature>_absorbed_power, the mean over the last step (W), '
                         '<feature>_absorbed_energy and <feature>_missed_energy since the start (J); planar 2D per '
                         'metre of depth, with mirror planes of the whole model.'),
)


def _selftest_cases():
    """The heat SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import SELFTEST_CASES
    from .selftests_3d import SELFTEST_CASES_3D
    from .selftests_axisymmetric import AXISYMMETRIC_SELFTEST_CASES
    from .selftests_backend import BACKEND_SELFTEST_CASES
    from .selftests_fluid import FLUID_SELFTEST_CASES
    from .selftests_contact_layers import CONTACT_LAYER_SELFTEST_CASES
    from .selftests_coordinates import COORDINATE_SELFTEST_CASES
    from .selftests_cut_objects import CUT_OBJECT_SELFTEST_CASES
    from .selftests_cylindrical_3d import CYLINDRICAL_3D_SELFTEST_CASES
    from .selftests_fem import FEM_SELFTEST_CASES
    from .selftests_fem3d import FEM_3D_SELFTEST_CASES
    from .selftests_moving_source import MOVING_SOURCE_SELFTEST_CASES
    from .selftests_multigrid import MULTIGRID_SELFTEST_CASES
    from .selftests_phase_change import PHASE_CHANGE_SELFTEST_CASES
    from .selftests_phase_change_fem import PHASE_CHANGE_FEM_SELFTEST_CASES
    from .selftests_radiation import RADIATION_SELFTEST_CASES
    from .selftests_s2s import S2S_SELFTEST_CASES
    from .selftests_surfaces_3d import SURFACE_3D_SELFTEST_CASES
    from .selftests_temperature_laws import TEMPERATURE_LAW_SELFTEST_CASES
    from .selftests_thermal_noise import THERMAL_NOISE_SELFTEST_CASES
    from .selftests_time import TIME_SELFTEST_CASES
    from .selftests_unbounded import UNBOUNDED_SELFTEST_CASES
    return (SELFTEST_CASES + AXISYMMETRIC_SELFTEST_CASES + COORDINATE_SELFTEST_CASES + SELFTEST_CASES_3D
            + CYLINDRICAL_3D_SELFTEST_CASES + UNBOUNDED_SELFTEST_CASES + THERMAL_NOISE_SELFTEST_CASES
            + MULTIGRID_SELFTEST_CASES + BACKEND_SELFTEST_CASES + TIME_SELFTEST_CASES + FEM_SELFTEST_CASES
            + FEM_3D_SELFTEST_CASES + RADIATION_SELFTEST_CASES + SURFACE_3D_SELFTEST_CASES
            + PHASE_CHANGE_SELFTEST_CASES + PHASE_CHANGE_FEM_SELFTEST_CASES + S2S_SELFTEST_CASES
            + FLUID_SELFTEST_CASES + CONTACT_LAYER_SELFTEST_CASES + CUT_OBJECT_SELFTEST_CASES
            + TEMPERATURE_LAW_SELFTEST_CASES + MOVING_SOURCE_SELFTEST_CASES)


def register(registry):
    """The heat physics types, then their selftest loader."""
    from .definition_fluid import HEAT_FLUID_PHYSICS   # imports this module's features and validators
    registry.register_physics(HEAT_PHYSICS)
    registry.register_physics(HEAT_FLUID_PHYSICS)
    registry.register_selftests(_selftest_cases)
