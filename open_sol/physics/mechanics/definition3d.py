"""Model-layer definition of the 'solid_mechanics_3d' physics type (static 3D elasticity on a Domain3D or a tetrahedron
mesh and its vibration modes: features, validation, memory / time estimates) plus its template and selftests;
definition.register calls register here (the heat_solid_thermal_strain coupling lives there). No cupy-importing sibling
module at module level: the solvers are imported in create."""
from dataclasses import replace
from functools import partial

import numpy as np

from ...core import time_estimate as te
from ...core.constants import FACES_3D, TENSOR_MESH, TETRAHEDRON_MESH
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.memory_estimate import (BOOL_BYTES, EIGEN_SOLVE_PHASE, FLOAT32_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT32_BYTES, MemoryEstimate, combine,
                                     host_element_lu_bytes, host_real_lu_bytes)
from ...fem.curved3d import curved_estimates
from ...fem.diffusion import lagrange_entries_per_dof
from ...core.kernels import numba_available
from ...fem.elasticity3d import (TANGENT_DEVICE_GEOMETRY_VALUES, TANGENT_GRADIENT_CACHE_BYTES,
                                 device_tangent_chunk_elements, tangent_chunk_element_bytes)
from ...fem.tangent_kernel3d import element_flops
from ...fem.fixed_pattern import EXPAND_ENTRIES, device_pattern_bytes
from ...fem.squeeze_film import GAS_TABLE_COLUMNS, GAS_TABLE_UNITS, gas_damping_totals
from ...fem.object_surfaces import object_facets
from ...model.definition_gas_film import SQUEEZE_FILM_GAS_STATE_PARAMS
from ...model.definition_helpers import (CG_ELASTIC_3D_LINEAR_ROLE, DISCRETIZATION_PARAM, bloch_memory_settings,
                                         linear_back_end_at,
                                         cg_solver_issues, cudss_external, eigen_factorization, eigen_role,
                                         eigen_search_counts, element_order, held_face_issues, kept_resonance_count,
                                         linear_solver_mixed, linear_solver_multigrid, linear_solver_precision,
                                         merged_materials, on_tetrahedra, own_mirror_face_conflicts, point_cells,
                                         reduced_sweep_memory_items, static_state_kept, superlu_sized,
                                         validate_points_inside, validated_linear_precision)
from ...model.definition_periodic import periodic_shift_issues, periodic_shift_of, periodic_shift_param
from ...model.schema import (LINEAR_BUCKLING_STUDY, OPTIMIZATION_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             DomainRequirements, FeatureType, Issue, Param, PhysicsType, feature_path, refusal_issue)
from ...solvers.arpack_shift_invert import (APPLICATIONS_PER_BASIS_GUESS, CUDSS_FACTORIZATIONS,
                                            LANCZOS_APPLICATIONS_PER_BASIS, arnoldi_basis_size)
from ...solvers.pcg import workspace_bytes
from ...solvers.direct_estimates import SPLU_3D_LIMIT_UNKNOWNS, SPLU_3D_WARN_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .definition_band_kerr import (BAND_ITEM, KERR_ITEM, band_dispersion_feature, band_kerr_time,
                                   kerr_coefficients_feature)
from .definition_buckling import (BUCKLING_STUDIES, buckling_issues, buckling_table_feature, with_buckling_memory,
                                  with_buckling_time)
from .definition_constant_loads import (CONSTANT_COUPLED_PARAM, CONSTANT_INITIAL_STRESS_PARAM, with_constant_loads,
                                        with_constant_settings)
from .definition_electrostatic_bias import (PULL_IN_STUDIES, electrostatic_transducer_feature, pull_in_issues,
                                            with_transducer_time)
from .definition_dynamics import (DYNAMICS_PARAMS, SCALARS_HELP, dynamics_issues, dynamics_settings,
                                 follow_time_held, follow_time_loads, initial_values_feature, scalar_outputs,
                                 steps_in_time, time_values, timed, with_dynamics_memory, with_dynamics_time)
from .definition_common import (DENSITY_PARAM, EIGENFREQUENCY_STUDY, ELECTRODE_CONNECTION_HELP, ELECTRODE_VOLTAGE_HELP,
                                OUTLINE_SHARE, POINT_CONSTRAINT_FEATURE, POINT_HOLD_ADVICE,
                                FORMULATION_PARAM, GEOMETRIC_NONLINEARITY_PARAMS, INITIAL_STRESS_PROPERTIES_3D,
                                LAYER_EDGE_TEXT,
                                LOSS_PROPERTIES, MATERIAL_PROPERTIES, MODAL_STUDIES, PHOTOELASTIC_P44_PARAM,
                                PIEZO_MATERIAL_PROPERTIES_3D, PML_FACE_CONSEQUENCE,
                                PYROELECTRIC_PROPERTIES, RIGID_CONNECTOR_FEATURE, ROLLER_FEATURES,
                                REUSED_SWEEP_HELP, STATIC_CELL_HELP, STATIC_CELL_STUDIES, STRONG_LAYER_TEXT,
                                STIFFNESS_TENSOR_PROPERTIES_3D,
                                STRESS_STIFFENING_PARAM,
                                SUPPORT_FEATURES, SYMMETRY_FEATURE, SYMMETRY_HELP, TED_MATERIAL_PROPERTIES,
                                VISCOELASTIC_PROPERTIES, apply_body_force, apply_temperature_change, background_context,
                                displacement_param, duffing_features, duffing_static_solves, eigen_search_issues,
                                electrode_result, follow_bloch_k, follow_held_values, follow_load, following,
                                free_body_allowed,
                                CONTINUE_IN_PML_PARAM, hold_in_layers, roller_layer_issues,
                                frequency_probe_feature, material_issues, materials_setting, mixed_formulation,
                                modal_kept_count, modal_resonance_count, modal_study_issues, model_mirror_issues,
                                nonlinear_state_infos, outer_faces, piezo_material_issues, plain_value,
                                pyroelectric_solid_issues,
                                pml_sweep_issues, prestress_issues, register_support,
                                resonance_table_feature, solid_linear_solver, solid_part,
                                solid_scalar_dofs, solid_share,
                                solid_study, static_background, static_cell_issues,
                                stiff_material_names,
                                stiffness_follows_state,
                                support_holders,
                                support_result, symmetry_issues, thermoelastic_damping_feature, union_masks,
                                periodic_axes_of)
from .definition_estimates import (FEM_ASSEMBLY_BYTES_PER_COO, FEM_ASSEMBLY_CALLS, LINEAR_STATIC_STATE_PHASE,
                                   PERIODIC_STATIC_ITEM, band_number_factorizations, counts_vibrations,
                                   earlier_shift_items,
                                   eigen_basis_counts, eigen_device_items, eigen_host_direct, factor_fill,
                                   harmonic_pencil_items, host_factor_items, linear_factor_items, pattern_sum_stream,
                                   shift_count_items, split_eigen_items, split_linear_items)
from .definition_frequency_response import ADMITTANCE_FEATURE, FREQUENCY_RESPONSE_STUDY, frequency_response_issues
from .definition_interface_layer import (SPRING_FEATURE, elastic_layer_feature, spring_held, spring_support_feature,
                                         with_interface_layers)
from .definition_light_heating import light_heating_feature, light_heating_time
from .definition_object_surfaces import CUT_TEXT, roller_cut_issues
from .definition_iterative_solid import (iterative_issues, iterative_memory, iterative_size_issues, iterative_solid,
                                         iterative_steps, iterative_time)
from .definition_ports3d import WAVEGUIDE_PORT_FEATURES, waveguide_port_time
from .definition_gas_film import (FILM_MODEL_PARAMS, SLIDE_FILM, SLIDE_FILM_FEATURE, film_gas, film_model_issues,
                                  film_result, film_study_issues, gas_films, padded_pencil_items, pressure_films)
from .definition_methods import (DEVICE_TANGENT_ITEM, SQUEEZE_FILM_ITEM, TANGENT_ITEM,
                                 block_modes_method, cg_steps,
                                 coupled_solid, direct_static_steps, formulation_of, item_labels, linear_back_end,
                                 lowest_modes_method, modal_method, newton_factorizations, newton_steps, prestress_steps,
                                 response_method,
                                 static_method, with_method)
from .definition_optomechanics import OPTOMECHANICAL_COUPLING_FEATURE, OPTOMECHANICAL_STUDIES
from .definition_effective_cell import (effective_cell_issues, effective_properties_feature, has_effective_cell,
                                        with_effective_cell_time)
from .definition_electromechanical import (electromechanical_coupling_feature, piezo_optomechanics_issues,
                                          transducer_feature)
from .definition_fatigue import fatigue_features, fatigue_issues, with_fatigue_time
from .definition_modal_response import modal_field_issues, modal_response_features
from .definition_piezo_mirror import CUTS_HELP, grounded_by_plane, plane_issues, solid_mirror_planes
from .definition_point_hold import hold_points, point_constraint_feature, point_held
from .definition_process_steps import process_features, process_issues, with_process_time
from .definition_reduced_model import reduced_model_features
from .definition_rigid_connector import connector_held, connector_issues, rigid_connector_feature
from .definition_rotating_frame import ACCELERATION_LOAD, CENTRIFUGAL_LOAD, frame_features
from .definition_safety import derived_field_issues, safety_factor_feature
from .definition_solid_design import design_issues, design_solve_counts, solid_design_features
from .definition_mode_energy import mode_energy_feature
from .definition_quantum_mech import feedback_cooling_feature, mechanical_bath_feature
from .definition_unset import solid_unset_values
from .definition_viscoelastic import (VISCOELASTIC_WORK, scaled_fill, split_viscoelastic_items, viscoelastic_counts,
                                      viscoelastic_issues, viscoelastic_memory_items, viscoelastic_time_items)
from .fields import DESIGN_FIELD_INFO, SWELLING_SLOT
from .fields3d import (ELECTRIC_OUTPUT_ARRAYS_3D, ENERGY_OUTPUT_ARRAYS_3D, HARMONIC_IMAG_FIELDS_3D, INPUT_ARRAYS_3D,
                       OUTPUT_ARRAYS_3D, PRESSURE_FIELDS_3D)
from .materials import (DENSITY_SCHEMA, LOSS_ARRAYS, MECHANICAL_SCHEMA, OPTIONAL_LOSS_SCHEMA, OPTIONAL_PIEZO_SCHEMA_3D,
                        OPTIONAL_PRESTRESS_SCHEMA_3D, OPTIONAL_PYROELECTRIC_SCHEMA, OPTIONAL_STIFFNESS_SCHEMA_3D,
                        OPTIONAL_TED_SCHEMA,
                        OPTIONAL_SHEAR_PHOTOELASTIC_SCHEMA, OPTIONAL_VISCOELASTIC_SCHEMA, PIEZO_DEFAULTS_3D,
                        PIEZO_TENSOR_ARRAYS_3D, PYROELECTRIC_ARRAYS, SOLVER_PRECISIONS, STIFFNESS_TENSOR_ARRAYS_3D)
from .modal import EXTRA_EIGENVALUES, LANCZOS_TOLERANCE_PER_CG, modal_table_result
from .multigrid3d import (CHEBYSHEV_DEGREE, POWER_ITERATIONS, block_cycle_bytes, coarsest_host_bytes,
                          hierarchy_bytes,
                          level_element_shapes)
from .pml3d import DEFAULT_PML_CELLS, DEFAULT_PML_REFLECTION, PMLPadding
from .renderer3d import SolidRenderer3D
from .squeeze_film import GAP_SIDES, VENT_CHOICES
from .fatigue import FATIGUE_FIELD_INFOS
from .modal_superposition import MODAL_FIELD_INFOS
from .safety import SAFETY_FIELD_INFOS
from .stress_measures import STRESS_MEASURES_3D
from .structural_dynamics import DYNAMIC_FIELD_INFOS_3D, DYNAMIC_FIELDS_3D
from .selftests_3d import HEATED_CHIP_STRESS_DESCRIPTION, HEATED_CHIP_STRESS_LABEL, heated_chip_stress_3d_spec
from .selftests_bloch3d import BAND_DIAGRAM_3D_DESCRIPTION, BAND_DIAGRAM_3D_LABEL, solid_bloch_band_diagram_3d_spec

SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'               # = selftests_3d.SOLID_3D_TYPE_NAME (not imported)
THERMAL_STRAIN_COUPLING = 'heat_solid_thermal_strain'   # = selftests_3d.THERMAL_STRAIN_COUPLING
_AXES = ('x', 'y', 'z')
_DISPLACEMENTS = ('u_x', 'u_y', 'u_z')   # load / held value names (follow_load / follow_held_values)
# features whose held values may be non-zero (a tensor ElasticSystem3D keeps held_values only for those: _zero_hold)
_PRESCRIBING_FEATURES = ('displacement', 'prescribed_displacement_domain')
_TRACTIONS = ('t_x', 't_y', 't_z')
_SURFACE_LOADS = _TRACTIONS + ('pressure',)   # boundary_load
_BODY_FORCES = ('f_x', 'f_y', 'f_z')
_GRIDS = (TENSOR_MESH, TETRAHEDRON_MESH)   # tetrahedra: solver_fem3d.SolidMechanicsFEMPhysics3D (create dispatches)
_INTERFACE_FEATURES = ('fixed', 'displacement', 'boundary_load')   # also on object interface faces (tetrahedra)
# tetrahedra: SuperLU fill of the vector P1 / P2 stiffness (3 x 3 node blocks) over the 7-point 3D heuristic at equal
# unknowns: fem.diffusion3d.FEM_FILL_FACTOR_3D x ~2.1 (9 block entries vs 3^(4/3)); nodal display outputs kept on the
# host (the nonlinear solid's estimate; the linear solid: _TET_LU_FILL)
_TET_FILL_FACTOR = {1: 4.0, 2: 6.0}
# SuperLU entries of the linear solid (core.memory_estimate.host_element_lu_bytes) per order and number of periodic
# axes: the largest measured + about 10 % (cubes, the worst shape; 2e3 to 4.5e4 unknowns)
_TET_LU_FILL = {1: (3.3, 11.0, 11.0, 13.0), 2: (4.0, 8.0, 8.0, 12.0)}
# Host factor / solve seconds of the vector stiffness (and K - sigma M) over the 7-point 3D curves at equal unknowns
# without a built mesh (else counted: _tetrahedra_factor_scales): a compact body with 3 dofs per node holds (3 dofs)^2
# (n / 3)^(4/3) / n^(4/3) = 3^(2/3) the fill (solves), its ^1.5 the flops (solid_fem3d_roller_box_modes, 24k dofs:
# factor 3.1, solve 3.0)
_TET_SOLVE_TIME_SCALE = {1: 3.0 ** (2.0 / 3.0), 2: 3.0 ** (2.0 / 3.0)}
_TET_LU_TIME_SCALE = {1: 3.0, 2: 3.0}
# solver_fem3d output groups: host float64 nodal arrays u_x, u_y, u_z, u_abs, the mechanical point outputs (strains,
# elastic strains, stresses, von Mises, pressure, pressure_im: computed in every study) and the two energy densities
# (the Im u fields are read from the complex solution, no arrays); while the mechanical pass runs its (m, q) values at
# the dof points of the solid elements and their stacked copy (the largest point group)
_TET_NODAL_OUTPUTS = 24
_TET_POINT_OUTPUTS = 18
_TET_ELECTRIC_NODAL_OUTPUTS = 7
# geometric nonlinearity: Newton iterations per load step (a priori: a linear predictor and quadratic convergence to
# the default 1e-8 take ~4-6) and the host numpy bytes per COO entry of one tangent + internal-force assembly on the
# batched formulas (no numba: the total-Lagrangian rule, P1 1 point, P2 the 14-point degree-4 rule, 6 Voigt rows,
# operator + stress passes); uncalibrated
_NEWTON_ITERATIONS_PER_STEP = 5
_TANGENT_BYTES_PER_COO = {1: 400.0, 2: 6000.0}
# the element kernel (fem.tangent_kernel3d; device, or numba on the host): its flops priced as dense flops, the block
# sum per COO entry (the block value read, the data entry read and written by the atomic add, and the device's uint16
# column rank of a scalar dof pair shared by its 3 x 3 block entries: DevicePatternCsr recomputes the slot; the host
# bincount reads a 4 B slot instead, within this round figure) and the launches (gather, kernel, force and block sums)
# per chunk; uncalibrated
_TANGENT_SCATTER_BYTES_PER_COO = 8.0 + 16.0 + 2.0 / 9.0
_ELEMENT_KERNEL_LAUNCHES = 6
_TANGENT_RULE_POINTS = {1: 1, 2: 14}   # tetrahedron_rule(4 (order - 1)): TangentAssembler3D's rule and gradient cache
# tensor bricks (kernels3d elastic_product / elastic_mass_product, a priori counts of the gpu Walsh-basis gather): each
# element is visited by its 8 nodes; a stiffness visit = 24 loads, Walsh transform (72 add / sub), gradients (36),
# stresses (~56), back-scaling (36), mode sums (15), the own-corner evaluation (21) and 3 accumulations; a mass visit =
# transform 72, scaling 24, evaluation 21 + 3; 6 divisions per node (inverse widths)
_BRICK_VISITS_PER_ELEMENT = 8
_BRICK_VISIT_FLOPS = 240
_BRICK_ELEMENT_FLOPS = _BRICK_VISITS_PER_ELEMENT * _BRICK_VISIT_FLOPS   # stiffness product per element
_BRICK_NODE_FLOPS = 6 * te.DIVISION_FLOPS                              # ... and per node
_BRICK_MASS_VISIT_FLOPS = 120
# fused CG step (kernels3d FusedBrickIteration): update + block precondition + r . z (per dof: p, q, x, r, 2 block
# entries read, x, r, z written, ~10 flops), direction + product + next . q (z, p read; next, q written; 3 flops per dof
# on top of the product)
_FUSED_UPDATE_FLOPS_PER_DOF = 10
_FUSED_DIRECTION_FLOPS_PER_DOF = 3
_PROBE_FIELDS = OUTPUT_ARRAYS_3D + ELECTRIC_OUTPUT_ARRAYS_3D + ENERGY_OUTPUT_ARRAYS_3D
_TETRAHEDRA_ONLY_FIELDS = ELECTRIC_OUTPUT_ARRAYS_3D + ENERGY_OUTPUT_ARRAYS_3D   # the tensor state() has none
# probe quantities: the fields above and the rates of a dynamic solid (tetrahedra)
_PROBE_INFOS = {**SolidRenderer3D.field_infos, **DYNAMIC_FIELD_INFOS_3D}
_PROBE_CHOICES = _PROBE_FIELDS + STRESS_MEASURES_3D + DYNAMIC_FIELDS_3D
_COMPLEX_BYTES = 16
_INT64_BYTES = 8
# = piezo.ELECTRODE_CONNECTIONS + (piezo.RESISTIVE_LOAD,) (piezo imports cupy)
_ELECTRODE_CONNECTIONS = ('voltage', 'floating', 'resistive_load')
_ELECTRODE_FEATURES = ('electrode', 'electrode_domain')
_BAND_TEMPLATE = 'solid_bloch_band_diagram_3d'
_SQUEEZE_FILM = 'squeeze_film_damping'
# squeeze film estimates (uncalibrated): P2 footprint dofs ~ 4 x n_nodes^(2/3) (one face of a compact mesh: nodes +
# edges), stored entries per P2 triangle row, host SuperLU seconds of the P2 pressure operator over the 5-point curve
_FILM_DOFS_PER_FACE_NODE = 4.0
_FILM_ENTRIES_PER_DOF = 15
_FILM_LU_TIME_SCALE = 3.0
_FILM_PYTHON_CALLS = 40         # assembly, conditions and the solve per film and resonance

_PIEZOELECTRIC_PARAM = Param(
    'piezoelectric', 'bool', False, label='Piezoelectric',
    help='Tetrahedron mesh only: the full 3D piezoelectric solid. A potential phi (elements of setting '
         'discretization) on every window element (void ones dielectric) couples through the 18 piezo_e* entries '
         '(solid elements), clamped permittivity eps0 eps_dc (six eps_dc_* entries, unset = 1): T = c S - e^T E, D = e '
         'S + eps E, E = -grad phi, div D = 0. Electrode features hold phi (connection voltage; at least one, the '
         'ground, unless a Symmetry face makes phi odd), float with a net charge [C] or load a resistor '
         '(resistive_load); other boundaries are insulating '
         "(D . n = 0). The symmetric indefinite operator is factorised once per assembly by the 'linear' sparse_direct "
         'solver (potential scaled to balance the blocks). With every e = 0: 3D anisotropic electrostatics (capacitance '
         'with fringing). Outputs electric_potential, electric_field_*, electric_displacement_*; stress includes -e^T E. '
         'Eigenfrequency: modes of the coupled pencil (massless potential) nearest target_frequency, voltage '
         'electrodes at 0 V (short circuit: resonances f_r), floating ones at zero charge (open circuit: antiresonances '
         'f_a), k_eff^2 = (f_a^2 - f_r^2) / f_a^2 from two runs; each mode shows its potential and E / D; '
         'resistive_load damps the modes (kappa_e = 2 Im omega). frequency_response: eps (1 - j '
         'dielectric_loss_tangent), electrode values as phase-0 amplitudes, admittance Y = j omega Q / V in S. A '
         "{'model': 'crystal', 'plane': 'full'} entry sets c_IJ, piezo_e*, eps_dc*. Pyroelectric effect (static "
         'solves): with the material pyroelectric_x / _y / _z the solved D is e S + eps E + p dT, dT the temperature '
         'change of the thermal expansion; p is the constant-strain coefficient, the secondary effect (expansion '
         'through e) is solved, not entered.',
    tip='Turns on the piezoelectric effect: the electric potential is solved together with the deformation, and '
        'electrodes apply voltages or measure charges. Tetrahedron meshes only.\n\nNeeds at least one Electrode with a '
        'fixed voltage (the ground). In an eigenfrequency study fixed-voltage electrodes are shorted and floating ones '
        'open.')

_ELECTRODE_EDGE_SIZE_PARAM = Param(
    'electrode_edge_size', 'float', 0.0, label='Electrode edge size', unit='m', min=0.0,
    visible_if=(('piezoelectric', (True,)),),
    help="Piezoelectric, mesher 'gmsh': element size along the edges of every domain object an enabled electrode "
         'feature selects (box edges, cylinder rims), growing by the mesh max_ratio; 0 = off. The field is singular at '
         'electrode edges, so C0 and k_eff^2 converge slowly without it; typical a fifth to a tenth of the film '
         'thickness. Not for outer-face electrodes, and spheres, polygons, ellipses, slanted walls and CAD solids have '
         'no such edges (a finer mesh in them does it); the builtin mesher ignores it.',
    tip='Finer mesh along the edges of the electrode objects, where the electric field is concentrated.\n\nOnly for '
        'the gmsh mesher. 0 means no extra refinement.')

_TARGET_FREQUENCY_PARAM = Param(
    'target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
    help='Eigenfrequency study on tetrahedra: the modes nearest this frequency (shift-invert about (2 pi f)^2, moved '
         '1e-4 above so a target on a resonance factors); 0 = the lowest. A free body (supports leaving a rigid motion '
         'free) or free Bloch cell (every bloch_k 0) needs a target > 0, below the first elastic mode is fine: its '
         'rigid-body modes (f < 1e-4 x target) are dropped; static solves of a free body stay refused. With an '
         'elastic PML (pml_*, tetrahedra) it is also the reference frequency of the PML strength in both the '
         'eigenfrequency and the frequency_response study (> 0 required): pml_reflection holds at the target and '
         'becomes R^(f / target) at f (stronger absorption above, weaker below), so in a frequency response set it at '
         'or just below the lowest swept frequency; the frequency response reads it for nothing else. Tensor mesh: '
         'lowest modes only, a nonzero value is a validation error.',
    tip="Used by an 'Eigenfrequency' study on a tetrahedron mesh: the vibration modes closest to this frequency "
        'are found.\n\n0 finds the lowest modes. A body without supports (free-free) needs a value above 0: its '
        'rigid-body motions at 0 Hz are then left out.\n\nWith an absorbing layer it is also the frequency the '
        'layer is tuned for, in a frequency response too: set it near the lowest frequency of the sweep.')


def _pml_params():
    """pml_<face> per outer face, pml_cells and pml_reflection (elastic PML shell: tetrahedra, eigenfrequency and
    frequency_response)."""
    faces = tuple(Param(
        f'pml_{face}', 'bool', False, label=f'PML on {face}',
        help=('Tetrahedron mesh, eigenfrequency or frequency_response study, target_frequency > 0, no periodic axis: '
              'an elastic PML shell of pml_cells element layers beyond this face, material '
              'continued from the window edge, stretch s = 1 - j beta (d / w)^2 (d depth, w thickness), beta from '
              'pml_reflection at target_frequency for the fastest wave sqrt(c_II / rho); outer side clamped. '
              'Eigenfrequency: modes become complex: frequency_imag > 0, radiation Q = f / (2 frequency_imag) in the '
              'Resonance table, shapes shown as real part and |u|; modes with over half their |u|^2 in the shell are '
              'dropped. frequency_response (formulation displacement): waves leaving the window are absorbed; every '
              'pencil term is stretched (stiffness, loss, mass, viscoelastic terms; piezoelectric: coupling and '
              'permittivity too, no charge on the outer side of the shell), one stretch for every frequency; '
              'sweep_method direct or adaptive (not modal); waveguide_port features need it on their face. beta is '
              'frequency independent, so absorption weakens below target_frequency (R^(f / target) at f): set it at '
              'or just below the lowest swept frequency. Shown fields in the shell are not physical. Supports, '
              'loads and electrodes stay off this face; a Symmetry plane that meets it goes on through the shell.'),
        tip=(f'Adds a perfectly matched layer (PML) on {face}: an absorbing layer, as if the solid continued '
             'forever there.\n\nGives each resonance a radiation quality factor, or lets a driven vibration radiate '
             'away without echo. Only for an eigenfrequency or frequency response study on a tetrahedron mesh.'))
        for face in FACES_3D)
    cells = Param('pml_cells', 'int', DEFAULT_PML_CELLS, label='PML element layers', min=1, max=100,
                  help='PML shell thickness in element layers of the mesh dx (h_max) on every pml_<face> face; the '
                       'profile needs ~6-10 layers and the shell a fair part of the longest wavelength (c / f at '
                       'target_frequency, the lowest swept frequency of a frequency response).',
                  tip='How many layers of elements the absorbing layer has.\n\n8 is typical.')
    reflection = Param('pml_reflection', 'float', DEFAULT_PML_REFLECTION, label='PML reflection', unit='1', min=0.0,
                       min_exclusive=True, max=1.0,
                       help='Round-trip reflection of the elastic PML for the fastest wave at target_frequency '
                            '(beta = 3 ln(1 / R) c / (2 omega_t w)); slower waves and higher frequencies are absorbed '
                            'more (R^(f / target) at f). Too small a value steepens the profile, which the '
                            'discretisation reflects: 1e-4 to 1e-8 typical. ' + STRONG_LAYER_TEXT,
                       tip='Fraction of a wave that returns after crossing the absorbing layer and back: smaller '
                           'absorbs better, but too small a value reflects at the layer itself.\n\n1e-6 is typical.')
    return faces + (cells, reflection)


def _pml_faces(settings_values) -> tuple:
    """Outer faces whose pml_<face> setting is on."""
    return tuple(face for face in FACES_3D if settings_values.get(f'pml_{face}'))


def _periodic_params():
    """periodic_x / _y / _z and bloch_kx / _ky / _kz (Bloch / Floquet unit cells: tetrahedra, eigenfrequency; the
    cells of effective_properties: stationary)."""
    periodic = tuple(Param(
        f'periodic_{axis}', 'bool', False, label=f'Periodic {axis}',
        help=('Tetrahedron mesh; eigenfrequency, stationary and time_dependent studies (the last two with every bloch_k '
              '0; effective_properties: the uniform material a cell stands for): the lo and hi faces of '
              'this axis are one Bloch-periodic pair, '
              'u and phi on hi = on lo times exp(-j k L) (k its bloch_k, L the mesh extent along it, exp(+j omega t)). '
              'The faces must be meshed alike node for node (the builtin mesher does; gmsh writes periodic surfaces); '
              'supports and electrodes stay off them. Modes of P^H K P, P^H M P (complex Hermitian; real when every k '
              'L is a multiple of pi), shown as real part (phase 0) and u_abs = |u|; no electrode tables. A solid '
              'that meets one of the faces opposite a void has a free surface there. Every bloch_k 0: a free cell '
              'keeps its rigid translations (and the rotation about a single periodic axis; a piece that does not '
              'reach the next cell every rigid motion, at any bloch_k): set target_frequency > 0 (drops them) or hold '
              'it; bloch_k 0 and piezoelectric needs a ground electrode (k != 0: none). ' + STATIC_CELL_HELP
              + 'stress_stiffening adds that static state (phase 1, whatever bloch_k is) to the modes.'),
        tip=(f'Makes the {axis} faces periodic: the model is one cell of an infinite periodic structure, such as a '
             'phononic crystal or a wiring layer.\n\nOnly on a tetrahedron mesh, for an eigenfrequency study, the '
             'effective material of a cell or a stationary study, where it needs no supports (the cell keeps its '
             'size).')) for axis in _AXES)
    bloch = tuple(Param(
        f'bloch_k{axis}', 'float', 0.0, label=f'Bloch wave vector {axis}', unit='rad/m', follows_parameters=True,
        visible_if=((f'periodic_{axis}', (True,)),),
        help=('Bloch wave vector of this axis (its periodic setting on): phase step exp(-j k L) per period L; k and k '
              '+ 2 pi / L are the same state; 0 = plain periodic, pi / L the zone edge. One eigenfrequency study per k '
              f'gives a band diagram (template {_BAND_TEMPLATE}). ' + REUSED_SWEEP_HELP),
        tip=('Phase step of the vibration from one period to the next along this axis, in radians per metre.\n\n0 '
             'means no phase step. Swept, it gives the bands of a phononic crystal; the sweep option that '
             'reuses the build then keeps the static state.')) for axis in _AXES)
    return (*periodic, *bloch, periodic_shift_param(
        "Mesher 'builtin' needs equal cells along x that fit the shift; objects there want 'gmsh' or sweep_axis 'z'."))


# ---- feature texts ----
_SUPPORT_RESULT_TEXT = (
    "Result 'table' of the latest solve, row [feature, F_x, F_y, F_z] (N), extras F_x, F_y, F_z: the force the support "
    'exerts on the solid, sum of K u - f over its held dofs (0 for unheld components; a dof held by two supports counts '
    'in both, the later value holds it). After a frequency_response on tetrahedra: the complex reaction per frequency '
    'instead (columns frequency, F_x_re, F_x_im, F_y_re, F_y_im, F_z_re, F_z_im, W_re, W_im): W = sum R u_held over '
    'the held dofs (J), the work of the support force on the prescribed displacement: tetrahedron holds are uniform '
    '(a rigid translation X, no rotation can be prescribed), so W = F . X; omega Im(W) / 2 the mean '
    'power the support delivers to the solid.')
_SUPPORT_RESULT_REF = 'Result: the reaction table, as fixed.'
_FACE_ONLY_TEXT = ('Outer faces and, on tetrahedra, domain objects (their interface and outer boundary faces; a tensor '
                   'mesh refuses objects: use Fixed (domain)); every node of the faces, edges and corners included. '
                   + CUT_TEXT)
_OUTER_FACES_TEXT = ('Outer faces only (on an object boundary use Fixed (domain)); every node of the face, edges and '
                     'corners included.')


# ---- feature apply / result callbacks (worker thread, GPU) ----
def _support(solver, feature_spec, masks):
    """SupportRegion of the masks, registered with a tetrahedra solver (complex reactions per frequency)."""
    from .solver_common import SupportRegion   # lazy: solver_common imports cupy
    return register_support(solver, SupportRegion(feature_spec.name, union_masks(masks)))


def _hold_selection(ctx, solver, selection, **components):
    """Held dof masks of the selected outer faces and (tetrahedra) the surface part of the selected objects' faces."""
    masks = [solver.hold_face(face, **components) for face in selection.outer_faces]
    if selection.objects:
        masks.append(solver.hold_faces(object_facets(ctx, solver, selection.objects), **components))
    return masks


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    """u = 0 on the selected outer faces (tetrahedra: and object interface faces)."""
    return _support(solver, feature_spec, _hold_selection(ctx, solver, selection, u_x=0.0, u_y=0.0, u_z=0.0))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    """Normal displacement 0 on the selected outer faces (u_x on x faces, u_y on y faces, u_z on z faces); a mirror
    plane also inside an elastic PML shell that crosses it (hold_in_layers), outside the reaction region."""
    masks = [solver.hold_face(face, **{f'u_{face[0]}': 0.0}) for face in selection.outer_faces]
    hold_in_layers(ctx, solver, values, selection.outer_faces)
    return _support(solver, feature_spec, masks)


def _apply_displacement(ctx, solver, feature_spec, values, selection):
    """Prescribed u_x / u_y / u_z (None = free) on the selected outer faces (tetrahedra: and object interface faces);
    the held values follow a reused sweep build, values of t the time steps (tetrahedra)."""
    values, functions = time_values(ctx, values, _DISPLACEMENTS)
    held = union_masks(_hold_selection(ctx, solver, selection, u_x=values['u_x'], u_y=values['u_y'],
                                       u_z=values['u_z']))
    _follow_held(ctx, solver, feature_spec, values, functions, held)
    return _support(solver, feature_spec, [held])


def _follow_held(ctx, solver, feature_spec, values, functions, held):
    """Values of t: the FEM solid re-sets them per step (definition_dynamics); else the reused-sweep follower."""
    if not follow_time_held(solver, functions, _DISPLACEMENTS, held, f"feature '{feature_spec.name}'"):
        follow_held_values(ctx, solver, feature_spec, values, _DISPLACEMENTS, held)


def _apply_point_constraint(ctx, solver, feature_spec, values, selection):
    """Prescribed u_x / u_y / u_z at the mesh nodes of the point objects (tetrahedra)."""
    values, functions = time_values(ctx, values, _DISPLACEMENTS)
    region, held = hold_points(ctx, solver, feature_spec, selection,
                               lambda nodes: solver.system.hold(nodes, *(values[name] for name in _DISPLACEMENTS)))
    _follow_held(ctx, solver, feature_spec, values, functions, held)
    return region


def _apply_fixed_domain(ctx, solver, feature_spec, values, selection):
    """u = 0 on every corner node of the selected cells (tetrahedra: every dof of the selected elements)."""
    return _support(solver, feature_spec, [solver.hold_cells(ctx.domain_mask(selection.entities))])


def _apply_prescribed_displacement_domain(ctx, solver, feature_spec, values, selection):
    """Prescribed u_x / u_y / u_z (None = free) on every corner node of the selected cells (tetrahedra: every dof of the
    selected elements); the held values follow a reused sweep build, values of t the time steps (tetrahedra)."""
    values, functions = time_values(ctx, values, _DISPLACEMENTS)
    held = solver.hold_cells(ctx.domain_mask(selection.entities), u_x=values['u_x'], u_y=values['u_y'],
                             u_z=values['u_z'])
    _follow_held(ctx, solver, feature_spec, values, functions, held)
    return _support(solver, feature_spec, [held])


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    """Traction and pressure on the selected outer faces and (tetrahedra) object interface faces; follows a reused sweep
    build (a change is added on the same faces arrays: the FEM solver merges it into their entry). An outer face is
    flat, so its pressure p is the traction -p along the face's outward axis on every mesh kind."""
    object_faces = object_facets(ctx, solver, selection.objects) if selection.objects else None   # tetrahedra only

    def add_load(t_x, t_y, t_z, pressure):
        for face in selection.outer_faces:
            traction = [t_x, t_y, t_z]
            traction[_AXES.index(face[0])] += pressure if face.endswith('_lo') else -pressure
            solver.add_face_traction(face, *traction)
        if object_faces is not None:
            solver.add_surface_traction(object_faces, t_x, t_y, t_z)
            if pressure:
                solver.add_surface_pressure(object_faces, pressure)
    values, functions = time_values(ctx, values, _SURFACE_LOADS)   # values of t: the FEM solid re-sets them per step
    add_load(*(values[name] for name in _SURFACE_LOADS))
    if not follow_time_loads(solver, functions, _SURFACE_LOADS, values, add_load, f"feature '{feature_spec.name}'"):
        follow_load(ctx, solver, feature_spec, values, _SURFACE_LOADS, add_load)
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:   # the nodal display field evaluated at the point
        if len(selection.objects) != 1:
            raise ValueError(f"solid probe '{feature_spec.name}' needs exactly one point object, "
                             f'got {len(selection.objects)}')
        return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'])
    cells = point_cells(ctx, feature_spec, selection)
    if len(cells) != 1:
        raise ValueError(f"solid probe '{feature_spec.name}' needs exactly one point object, got {len(cells)}")
    ix, iy, iz = cells[0]
    return solver.add_probe(ix, iy, iz, values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=_PROBE_INFOS[probe.field_component].unit)


def _apply_frequency_probe(ctx, solver, feature_spec, values, selection):
    """The complex displacement record at the point object (tetrahedra; the grids keep tensor meshes out)."""
    if len(selection.objects) != 1:
        raise ValueError(f"frequency probe '{feature_spec.name}' needs exactly one point object, "
                         f'got {len(selection.objects)}')
    return solver.add_frequency_probe_at(ctx.point_position(selection.objects[0]), feature_spec.name)


def _support_result(session, solver, region, feature_spec, options):
    return support_result(solver, region, _AXES, 'N')


def _apply_electrode(ctx, solver, feature_spec, values, selection):
    """Electrode on the selected outer faces and object interface faces, one equipotential (None when piezoelectric is
    off: validation warns)."""
    if not solver.piezoelectric:
        return None
    faces = [solver.system.face_faces(face) for face in selection.outer_faces]
    if selection.objects:
        faces.append(ctx.boundary_faces(selection.objects))
    return solver.add_surface_electrode(feature_spec.name, np.concatenate(faces) if faces else np.zeros(0, np.int64),
                                        values['connection'], values['voltage'], values['charge'],
                                        values['load_resistance'])


def _apply_electrode_domain(ctx, solver, feature_spec, values, selection):
    """Electrode on every node of the selected elements (None when piezoelectric is off)."""
    if not solver.piezoelectric:
        return None
    return solver.add_cell_electrode(feature_spec.name, ctx.domain_mask(selection.entities), values['connection'],
                                     values['voltage'], values['charge'], values['load_resistance'])


def _apply_squeeze_film(ctx, solver, feature_spec, values, selection):
    """squeeze_film.SqueezeFilmDamping on the window faces of the selected outer face and the interface faces of the
    selected objects, registered with the tetrahedra solver (per resonance after each eigen solve, part of the driven
    solve); the model mirror planes refuse a vented rim on them."""
    from .squeeze_film import SqueezeFilmDamping
    side = values['gap_side']
    if side == 'auto':
        if len(selection.outer_faces) != 1 or selection.objects:
            raise ValueError(f"squeeze film '{feature_spec.name}': gap_side auto needs exactly one outer face selected; "
                             'set gap_side for domain objects')
        side = selection.outer_faces[0]
    faces = [solver.system.face_faces(face) for face in selection.outer_faces]
    if selection.objects:
        faces.append(ctx.boundary_faces(selection.objects))
    film = SqueezeFilmDamping(feature_spec.name, np.concatenate(faces) if faces else np.zeros(0, np.int64), side,
                              film_gas(values), vents=values['vents'], mirror_planes=tuple(mirror_faces(ctx.spec)))
    return solver.add_squeeze_film(film)


def _resonance_table_result(session, solver, table, feature_spec, options):
    """modal.modal_table_result plus the GAS_TABLE_COLUMNS totals of the evaluated squeeze films (tetrahedra)."""
    result = modal_table_result(table, solver)
    totals = gas_damping_totals(getattr(solver, 'squeeze_films', ()))
    if totals is None or len(totals) != len(result['rows']):
        return result
    before = len(result['columns']) - ('band' in result['columns'])      # the band number stays the last column
    result['columns'][before:before] = GAS_TABLE_COLUMNS
    result['units'][before:before] = GAS_TABLE_UNITS
    for row, total in zip(result['rows'], totals):
        row[before:before] = total
    return result


# ---- validation helpers (CPU only) ----
def _validate_displacement(vctx, physics_spec, feature_spec, values):
    if all(values.get(f'u_{axis}') is None for axis in _AXES):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      'sets none of u_x, u_y, u_z, so it holds nothing: set at least one (empty leaves a direction '
                      'free)')]
    return []


def _selected_objects(vctx, feature):
    """Domain objects of a feature's selection; [] when it does not resolve."""
    try:
        return list(vctx.objects(feature.selection))
    except (ValueError, TypeError, KeyError):
        return []


def _held_components(vctx, feature):
    """[(face or object, axis)] an enabled support feature holds on outer faces and (fixed / displacement) object
    interface faces ([('domain', axis)] x 3 for fixed_domain, per set component for prescribed_displacement_domain); []
    when its values or selection do not resolve (reported elsewhere)."""
    if feature.type == 'fixed_domain':
        return [('domain', axis) for axis in _AXES]
    if feature.type == SPRING_FEATURE:
        return spring_held(vctx, SOLID_MECHANICS_3D, feature, _AXES)
    if feature.type == RIGID_CONNECTOR_FEATURE:
        return connector_held(vctx, SOLID_MECHANICS_3D, feature, _AXES)
    if feature.type == POINT_CONSTRAINT_FEATURE:
        return point_held(vctx, SOLID_MECHANICS_3D, feature, _AXES)
    if feature.type == 'prescribed_displacement_domain':
        values = vctx.values(SOLID_MECHANICS_3D.feature_type(feature.type).params, feature.params)
        return [] if values is None else [('domain', axis) for axis in _AXES if values[f'u_{axis}'] is not None]
    faces = outer_faces(vctx, feature, FACES_3D)
    if feature.type in ROLLER_FEATURES:
        return [(face, face[0]) for face in faces]
    faces += _selected_objects(vctx, feature)
    if feature.type == 'fixed':
        return [(face, axis) for face in faces for axis in _AXES]
    values = vctx.values(SOLID_MECHANICS_3D.feature_type('displacement').params, feature.params)
    if values is None:
        return []
    return [(face, axis) for face in faces for axis in _AXES if values[f'u_{axis}'] is not None]


def _free_body_modes(vctx, settings_values, tetrahedra) -> bool:
    """A free body is allowed: a tetrahedron mesh and free_body_allowed (the rigid check counts the free motions)."""
    return bool(tetrahedra and free_body_allowed(vctx.study_type, settings_values))


def _support_issues(vctx, physics_spec, path, bloch_cell, free_body=False):
    """Error when no support holds u_x, u_y or u_z anywhere (rigid translation; bloch_cell: a Bloch cell, where
    _bloch_issues decides, or an elastic PML, whose clamped shell holds the solid; free_body (_free_body_modes): an
    info instead); warning per face component held by several features and per boundary load on a fully held face."""
    holders = support_holders(vctx, physics_spec, _held_components)
    held_directions = {axis for _, axis in holders}
    sliding = [axis for axis in _AXES if axis not in held_directions]
    issues = []
    remedy = ('' if vctx.study_type not in MODAL_STUDIES else
              '; for the vibration modes of a free body (free-free) set target_frequency > 0 on a tetrahedron mesh')
    if bloch_cell:
        pass
    elif free_body:
        if sliding and vctx.study_type == FREQUENCY_RESPONSE_STUDY:
            what = 'no support holds the solid' if not held_directions else f"no support holds u_{', u_'.join(sliding)}"
            issues.append(Issue('info', path, f'{what}: a free body, regular at every frequency > 0 (its rigid-body '
                                              'motion follows the drive as a mass, ~1 / omega^2)'))
        elif sliding:
            what = 'no support holds the solid' if not held_directions else f"no support holds u_{', u_'.join(sliding)}"
            issues.append(Issue('info', path,
                                f'{what}: a free body. Its rigid-body modes (0 Hz, below 1e-4 x target_frequency) are '
                                'dropped and the resonances are the elastic modes nearest the target (a rotation left '
                                'free by partial supports is dropped alike: the build counts every free motion)'))
    elif not held_directions:
        issues.append(Issue('error', path,
                            'a static solve needs supports: add Fixed, Roller or Displacement on outer faces or a Fixed '
                            '(domain) region (otherwise the solid can move as a rigid body and the system is '
                            f'singular){remedy}'))
    else:
        for free in sliding:
            issues.append(Issue('error', path,
                                f'no support holds u_{free}, so the solid can slide along {free}: add a Roller on a '
                                f"{free}_lo / {free}_hi face, a Fixed face or a Displacement with u_{free} set{remedy}"))
    for (face, axis), names in sorted(holders.items()):
        if face in FACES_3D and len(names) > 1:
            issues.append(Issue('warning', path,
                                f"u_{axis} on outer face {face} is held by features {', '.join(names)}; the last one "
                                f"('{names[-1]}') sets its value"))
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != 'boundary_load':
            continue
        for face in outer_faces(vctx, feature, FACES_3D):
            if all((face, axis) in holders for axis in _AXES):
                issues.append(Issue('warning', path,
                                    f"boundary load '{feature.name}' acts on face {face}, whose u_x, u_y and u_z are "
                                    'all held: the load goes straight into the reaction and moves nothing'))
    return issues


def _anisotropic_materials(vctx):
    """Names of the selected spec materials (library and crystal entry merged) that set any c_IJ entry."""
    return materials_setting(vctx, STIFFNESS_TENSOR_ARRAYS_3D)


def _piezo_issues(vctx, physics_spec, settings_values, path, tetrahedra):
    """Electrodes without piezoelectric (warning); with it: errors on a rectangular-cell mesh and without a
    voltage electrode (unless a periodic axis has bloch_k != 0 or a mirror plane holds phi: no constant potential then)
    and those of mirror planes (definition_piezo_mirror); in the
    optomechanics studies piezo_optomechanics_issues; warnings for no material with piezo_e*, per piezo material
    without youngs_modulus / c11 and for unused pyroelectric coefficients."""
    electrodes = [feature for feature in physics_spec.features
                  if feature.enabled and feature.type in _ELECTRODE_FEATURES]
    issues = pyroelectric_solid_issues(vctx, physics_spec, path, bool(settings_values.get('piezoelectric')))
    if not settings_values.get('piezoelectric'):
        if electrodes:
            issues.append(Issue('warning', path, f"electrode feature(s) {', '.join(item.name for item in electrodes)} "
                                                 'are ignored: the piezoelectric setting is off'))
        return issues
    if not tetrahedra:
        return [Issue('error', path, "piezoelectric needs a tetrahedron mesh (MeshSpec kind 'tetrahedra'): the "
                                     "rectangular-cell mesh's iterative solver cannot solve the indefinite coupled "
                                     'operator')]
    if vctx.study_type in OPTOMECHANICAL_STUDIES:
        issues.extend(piezo_optomechanics_issues(vctx, physics_spec, path))
    grounded = False
    for feature in electrodes:
        values = vctx.values(SOLID_MECHANICS_3D.feature_type(feature.type).params, feature.params)
        grounded = grounded or values is None or values['connection'] == 'voltage'
        if values is not None and values['connection'] == 'resistive_load':
            issues.extend(_load_issues(vctx, physics_spec, feature, values, settings_values))
    issues.extend(plane_issues(vctx, physics_spec, path, SOLID_MECHANICS_3D.feature_type))
    if not grounded and _trivial_bloch_phase(settings_values) and not grounded_by_plane(vctx, physics_spec):
        issues.append(Issue('error', path, 'piezoelectric needs at least one Electrode or Electrode (domain) with '
                                           'connection voltage (0 V = ground): otherwise the potential has no '
                                           'reference and the coupled system is singular (a Bloch cell with some '
                                           'bloch_k != 0 needs none)'))
    issues.extend(piezo_material_issues(vctx, physics_spec, path, PIEZO_TENSOR_ARRAYS_3D,
                                        "(no stiffness, no coupling, only its permittivity): set youngs_modulus / "
                                        "poisson_ratio, the c_IJ or a {'model': 'crystal', 'plane': 'full'} entry"))
    return issues


def _load_issues(vctx, physics_spec, feature, values, settings_values):
    """Errors of a resistive_load electrode: load_resistance <= 0, a static study, an eigenfrequency study at
    target_frequency 0 (the 1 / omega load term) and periodic axes."""
    path = feature_path(physics_spec, feature)
    issues = []
    resistance = plain_value(values['load_resistance'], vctx.parameters)
    if resistance is not None and not resistance > 0.0:
        issues.append(Issue('error', path, f'load_resistance = {resistance:.4g} Ohm: a resistive_load needs R > 0 (a '
                                           'short circuit is connection voltage at 0 V)'))
    if vctx.study_type not in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY):
        issues.append(Issue('error', path, f'connection resistive_load is solved by the {EIGENFREQUENCY_STUDY} and '
                                           f'{FREQUENCY_RESPONSE_STUDY} studies only; in a {vctx.study_type} study the '
                                           'resistor grounds the electrode at DC: use connection voltage at 0 V'))
    if vctx.study_type == EIGENFREQUENCY_STUDY and not settings_values.get('target_frequency'):
        issues.append(Issue('error', path, 'connection resistive_load needs target_frequency > 0: the load term j / '
                                           '(omega R) is evaluated at the target, so set it near the wanted mode'))
    if vctx.study_type == EIGENFREQUENCY_STUDY and _pml_faces(settings_values):
        issues.append(Issue('error', path, 'connection resistive_load is not available with an elastic PML in an '
                                           f'{EIGENFREQUENCY_STUDY} study: solve the {FREQUENCY_RESPONSE_STUDY}, or '
                                           'the modes with the electrode shorted'))
    if _periodic_axes(settings_values):
        issues.append(Issue('error', path, 'connection resistive_load is not available in a Bloch cell (periodic axes)'))
    return issues


def _tensor_issues(vctx, physics_spec, settings_values, path):
    """Tensor mesh (trilinear bricks): CG iteration limit; errors for c_ij materials, supports / loads on object
    boundaries, electric / energy probes, geometric nonlinearity, the frequency_response / optomechanics studies and a
    nonzero target_frequency in an eigenfrequency study, which also needs a double (or mixed) 'linear' solver (the inner
    shift-invert solves); info for a cuDSS eigen factorization (no factor here)."""
    issues = list(cg_solver_issues(vctx, physics_spec, path))
    for feature in physics_spec.features:
        component = feature.params.get('component') if feature.type == 'solid_probe' else None
        if feature.enabled and component in ELECTRIC_OUTPUT_ARRAYS_3D:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'probe component {component} exists only on a tetrahedron mesh with piezoelectric on'))
        elif feature.enabled and component in ENERGY_OUTPUT_ARRAYS_3D:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'probe component {component} exists only on a tetrahedron mesh'))
    if settings_values.get('geometric_nonlinearity'):
        issues.append(Issue('error', path, "geometric_nonlinearity needs a tetrahedron mesh (MeshSpec kind 'tetrahedra'): "
                                           'the rectangular-cell solver is linear (small displacements)'))
    issues.extend(Issue('error', ('material', name),
                        f"material '{name}' sets anisotropic c_ij entries (or a crystal entry): solid_mechanics_3d reads "
                        "them only on a tetrahedron mesh (MeshSpec kind 'tetrahedra'); this rectangular-cell mesh "
                        'takes isotropic youngs_modulus / poisson_ratio')
                  for name in _anisotropic_materials(vctx))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _INTERFACE_FEATURES and _selected_objects(vctx, feature):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'{feature.type} on object boundaries needs a tetrahedra mesh; on this rectangular-cell '
                                'mesh select outer faces (a support inside the domain: Fixed (domain) on the object)'))
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY:
        issues.append(Issue('error', path, f"the {FREQUENCY_RESPONSE_STUDY} study needs a tetrahedron mesh (MeshSpec kind "
                                           "'tetrahedra'): this rectangular-cell mesh solves by matrix-free CG, which "
                                           'cannot factor the complex K (1 + j eta) - omega^2 M'))
    if vctx.study_type in OPTOMECHANICAL_STUDIES:
        issues.append(Issue('error', path, f"the {vctx.study_type} study needs a tetrahedron mesh (MeshSpec kind "
                                           "'tetrahedra'): the overlap with em_fdfd_bor / em_fdfd_3d optics samples "
                                           'the finite-element modes; this rectangular-cell mesh has none'))
    if vctx.study_type != EIGENFREQUENCY_STUDY:
        return issues
    if validated_linear_precision(vctx, physics_spec) != 'float64':
        issues.append(Issue('error', path,
                            "the eigenfrequency study runs one 'linear' PCG solve per Lanczos step (block_eigen: the "
                            "float64 brick operator of the 'linear' solver) and needs it in double precision: set the "
                            "linear solver's precision to double or mixed (or use Automatic)"))
    if settings_values.get('target_frequency'):
        issues.append(Issue('error', path,
                            'target_frequency is set: on a rectangular-cell mesh the eigenfrequency study finds the '
                            'lowest modes only (matrix-free shift-invert at 0); set it to 0 or use a tetrahedra mesh'))
    factorization = eigen_factorization(vctx.solvers(physics_spec))
    if factorization in CUDSS_FACTORIZATIONS:
        issues.append(Issue('info', path,
                            f"eigen factorization '{factorization}' is ignored on a rectangular-cell mesh: the modes "
                            "come from matrix-free shift-invert with 'linear' PCG solves, no factor"))
    return issues


def _linear_type_issues(vctx, physics_spec, settings_values, path, tetrahedra):
    """Error for a 'linear' node of the type the mesh kind's system refuses at create (both fit the role): a
    tetrahedron mesh factorises (sparse_direct; pcg for static states: definition_iterative_solid), the rectangular-cell
    solid iterates matrix-free (pcg only: solver_common)."""
    if tetrahedra and iterative_solid(vctx.solvers(physics_spec)):
        return iterative_issues(vctx, physics_spec, settings_values, path)
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    needed = 'sparse_direct' if tetrahedra else 'pcg'
    if resolved is None or resolved.solver_type.name == needed:
        return []
    how = ('on a tetrahedron mesh the solid solves with sparse_direct (host SuperLU, or cuDSS by its back ends)'
           if tetrahedra else 'on a rectangular-cell mesh the solid solves by matrix-free pcg (no matrix to factor)')
    return [Issue('error', path, f"linear solver '{resolved.node or resolved.solver_type.name}' is "
                                 f'{resolved.solver_type.name}: {how}: assign Automatic or a {needed} node')]


def _tetrahedra_issues(vctx, physics_spec, settings_values, path):
    """Tetrahedron mesh (FEM): the host SuperLU size rule of the factorised unknowns (displacement, + potential when
    piezoelectric: the 'linear' factor of a static solve or of the complex frequency-response pencil, the eigen factor
    with factorization superlu; a MUMPS / PARDISO factor keeps these limits, uncalibrated, named by its library; a cuDSS
    factor guards its own device memory)."""
    mesh = vctx.mesh
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return []
    unknowns = _tetrahedra_unknowns(settings_values, mesh, vctx.spec)
    piezoelectric = bool(settings_values.get('piezoelectric'))
    what = 'displacement + potential unknowns' if piezoelectric else 'displacement unknowns'
    if vctx.study_type in MODAL_STUDIES:
        where = 'the coupled pencil A - sigma M (eigen)' if piezoelectric else 'K - sigma M (eigen)'
    else:
        if iterative_solid(vctx.solvers(physics_spec)):   # no factor, no size limit
            from ...model.schema import solver_backend
            factor_bytes = _tet_lu_bytes(settings_values, unknowns)
            return iterative_size_issues(settings_values, mesh, path, unknowns,
                                         _tetrahedra_entries(settings_values, mesh, vctx.spec), factor_bytes,
                                         solver_backend(vctx.spec) == 'gpu')
        if vctx.study_type == FREQUENCY_RESPONSE_STUDY:
            where = 'the complex pencil per frequency (linear)'
        else:
            where = 'the coupled operator (linear)' if piezoelectric else 'K (linear)'
    if not superlu_sized(vctx, physics_spec, unknowns, 'eigen' if vctx.study_type in MODAL_STUDIES else 'linear',
                         symmetric=_trivial_bloch_phase(settings_values)):
        return []   # cuDSS, MUMPS and PARDISO judge their own estimate
    if unknowns > SPLU_3D_LIMIT_UNKNOWNS:
        remedy = ("eigen factorization 'cudss' on a GPU, " if vctx.study_type in MODAL_STUDIES
                  else "linear solver back_end 'cudss' on a GPU, ")
        return [Issue('error', path, f'~{unknowns:,} {what} exceed the {SPLU_3D_LIMIT_UNKNOWNS:,} limit of the host '
                                     f'SuperLU factor of {where} (uncalibrated for 3D elasticity): use {remedy}a '
                                     'coarser mesh or discretization linear')]
    if unknowns > SPLU_3D_WARN_UNKNOWNS:
        return [Issue('warning', path, f'~{unknowns:,} {what} exceed ~{SPLU_3D_WARN_UNKNOWNS:,}, the practical size of '
                                       f'the host SuperLU factor of {where}: factor memory and time grow faster '
                                       'than the unknowns')]
    return []


def _periodic_axes(settings_values) -> tuple:
    """Axes ('x', 'y', 'z') whose periodic_<axis> setting is on."""
    return tuple(axis for axis in _AXES if settings_values.get(f'periodic_{axis}'))


def _bloch_wavenumber(settings_values, axis) -> float:
    value = settings_values.get(f'bloch_k{axis}', 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _trivial_bloch_phase(settings_values) -> bool:
    """Every periodic axis has bloch_k 0 (also without periodic axes): rigid translations and a constant potential
    stay admissible."""
    return all(_bloch_wavenumber(settings_values, axis) == 0.0 for axis in _periodic_axes(settings_values))


def _tetrahedra_factor_scales(settings_values, mesh, context) -> tuple:
    """(factor, solve) scales of a host factor of the tetrahedra operator on the 7-point 3D curves: from its counted fill
    on a built mesh (the memory estimate's count, direct_estimates.factor_time_scales), else _TET_LU_TIME_SCALE /
    _TET_SOLVE_TIME_SCALE; periodic axes (Bloch cells) by periodic_fill_ratio."""
    from ...solvers.direct_estimates import factor_time_scales, periodic_fill_ratio
    order = element_order(settings_values)
    unknowns = _tetrahedra_unknowns(settings_values, mesh, context.spec)
    viscoelastic = _viscoelastic_counts(settings_values, mesh, context.spec, context.parameters)
    if getattr(mesh, 'dissection', None) is None:
        factor, solve = _TET_LU_TIME_SCALE[order], _TET_SOLVE_TIME_SCALE[order]
    else:
        fill = scaled_fill(factor_fill(mesh, order, unknowns - viscoelastic.pressure_dofs,
                                       4 if settings_values.get('piezoelectric') else 3,
                                       part=solid_part(context.spec, mesh, settings_values)), viscoelastic)
        factor, solve = factor_time_scales(fill.entries, unknowns)
    periodic_axes = _periodic_axes(settings_values)
    ring = periodic_fill_ratio(mesh.extent, _tetrahedra_scalar_dofs(settings_values, mesh),
                               tuple(axis in periodic_axes for axis in _AXES))
    return factor * ring ** 1.5, solve * ring


def _bloch_issues(vctx, physics_spec, settings_values, path, tetrahedra):
    """Periodic axes (Bloch cells): warning per bloch_k on a non-periodic axis (ignored); errors on a rectangular-cell
    mesh, outside the eigenfrequency and (every bloch_k 0) the stationary / time_dependent study, per support /
    electrode on a periodic face and for a cell free to slide with every periodic bloch_k 0 at target_frequency 0 (singular K - 0 M); a unit cell of effective_properties:
    effective_cell_issues instead."""
    periodic = _periodic_axes(settings_values)
    issues = [Issue('warning', path, f'bloch_k{axis} = {_bloch_wavenumber(settings_values, axis):.4g} rad/m is '
                                     f'ignored: periodic_{axis} is off')
              for axis in _AXES if axis not in periodic and _bloch_wavenumber(settings_values, axis) != 0.0]
    issues.extend(periodic_shift_issues(vctx, physics_spec, settings_values, path))
    if not periodic:
        return issues
    names = ', '.join(periodic)
    if not tetrahedra:
        issues.append(Issue('error', path, f"periodic axes ({names}) need a tetrahedron mesh (MeshSpec kind "
                                           "'tetrahedra'): the rectangular-cell mesh has no Bloch cells"))
        return issues
    if has_effective_cell(physics_spec):
        return issues
    if vctx.study_type in STATIC_CELL_STUDIES and _trivial_bloch_phase(settings_values):
        issues.extend(static_cell_issues(vctx, physics_spec, settings_values, path, _held_components, _AXES))
    elif vctx.study_type != EIGENFREQUENCY_STUDY:
        issues.append(Issue('error', path, f'periodic axes ({names}) are solved by the {EIGENFREQUENCY_STUDY} study '
                                           '(Bloch bands per k) and, with every bloch_k 0, by the '
                                           f"{' / '.join(STATIC_CELL_STUDIES)} studies; the {vctx.study_type} study of "
                                           'this periodic cell is not available: turn periodic_* off'))
    for feature in physics_spec.features:
        if not (feature.enabled and (feature.type in SUPPORT_FEATURES or feature.type in _ELECTRODE_FEATURES)):
            continue
        faces = [face for face in outer_faces(vctx, feature, FACES_3D) if face[0] in periodic]
        if faces:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} on the periodic face(s) {', '.join(faces)}: a hold or electrode there "
                                'would contradict its periodic image; select non-periodic faces (or objects inside '
                                'the cell)'))
    if (vctx.study_type == EIGENFREQUENCY_STUDY and _trivial_bloch_phase(settings_values)
            and not settings_values.get('target_frequency')):
        held = {axis for _, axis in support_holders(vctx, physics_spec, _held_components)}
        sliding = [axis for axis in _AXES if axis not in held]
        if sliding:
            issues.append(Issue('error', path, f"with every periodic bloch_k 0 the cell can slide along "
                                               f"{', '.join(sliding)} (a rigid mode at 0 Hz): set target_frequency > 0 "
                                               '(the rigid modes are dropped), a bloch_k != 0 or supports'))
    return issues


def _pml_issues(vctx, physics_spec, settings_values, path, tetrahedra):
    """Elastic PML faces: errors on a rectangular-cell mesh, outside the eigenfrequency / frequency_response studies, at
    target_frequency 0, with periodic axes, and per support / load / electrode on a PML face
    (formulation mixed: definition_viscoelastic V22); frequency_response: sweep_method modal and the reflection at the
    lowest swept frequency below the target (definition_common.pml_sweep_issues)."""
    faces = _pml_faces(settings_values)
    if not faces:
        return []
    names = ', '.join(faces)
    if not tetrahedra:
        return [Issue('error', path, f"PML faces ({names}) need a tetrahedron mesh (MeshSpec kind 'tetrahedra'): the "
                                     'rectangular-cell mesh has no elastic PML')]
    issues = []
    if vctx.study_type not in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY):
        issues.append(Issue('error', path, f'an elastic PML ({names}) is solved by the {EIGENFREQUENCY_STUDY} and '
                                           f'{FREQUENCY_RESPONSE_STUDY} studies only; the {vctx.study_type} study is '
                                           'not available with it: turn pml_* off'))
    elif not settings_values.get('target_frequency'):
        issues.append(Issue('error', path, 'an elastic PML needs target_frequency > 0: its strength is set for the '
                                           'waves at that frequency' + (
                                               ' (in a frequency response: set it at or just below the lowest swept '
                                               'frequency)' if vctx.study_type == FREQUENCY_RESPONSE_STUDY else '')))
    elif vctx.study_type == FREQUENCY_RESPONSE_STUDY:
        issues.extend(pml_sweep_issues(vctx, settings_values, path, names, DEFAULT_PML_REFLECTION))
    if _periodic_axes(settings_values):
        issues.append(Issue('error', path, 'an elastic PML is not available in a Bloch cell (periodic axes)'))
    for feature in physics_spec.features:
        if not (feature.enabled and (feature.type in SUPPORT_FEATURES or feature.type in _ELECTRODE_FEATURES
                                     or feature.type == 'boundary_load')):
            continue
        held = [face for face in outer_faces(vctx, feature, FACES_3D) if face in faces]
        if held:
            path_there = feature_path(physics_spec, feature)
            text = (f"{feature.type} on the PML face(s) {', '.join(held)}: that face is the inner side of the "
                    'absorbing shell, a hold or load there would reflect the waves; select other faces')
            issues.append(Issue('error', path_there, text) if feature.type in _ELECTRODE_FEATURES
                          else refusal_issue(vctx.spec, path_there, text, PML_FACE_CONSEQUENCE))
    return issues


_FACE_FEATURES = ('fixed', 'roller', 'displacement', 'boundary_load', 'electrode', _SQUEEZE_FILM,
                  SLIDE_FILM, SPRING_FEATURE)   # on outer faces
_OPTOMECHANICAL_FEATURE = 'optomechanical_coupling'   # = definition_optomechanics._FEATURE
_RING_OPTICS_TYPE = 'em_fdfd_bor'   # optics whose overlap samples whole rings of the 3D solid (optomechanics_fem)


def _ring_optics(vctx, feature) -> bool:
    """True when an optomechanical_coupling feature names an em_fdfd_bor physics (raw params; an unknown name: False,
    reported by the ref check)."""
    name = feature.params.get('optical_physics') if isinstance(feature.params, dict) else None
    optical = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    return optical is not None and optical.type == _RING_OPTICS_TYPE


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: the shared solid rules (definition_common.symmetry_issues), then errors for an optomechanical_coupling
    with em_fdfd_bor optics (its ring sampling about the axis needs the whole body; em_fdfd_3d optics take half /
    quarter models) and a squeeze film whose gap side is the plane (the gap would lie beyond the mirror)."""
    issues = symmetry_issues(vctx, physics_spec, feature_spec, SOLID_MECHANICS_3D.settings, FACES_3D,
                             STIFFNESS_TENSOR_ARRAYS_3D)
    path = feature_path(physics_spec, feature_spec)
    faces = outer_faces(vctx, feature_spec, FACES_3D)
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type == _OPTOMECHANICAL_FEATURE and _ring_optics(vctx, feature):
            issues.append(Issue('error', path, f"optomechanical_coupling '{feature.name}' samples the 3D modes on "
                                               'whole rings about the em_fdfd_bor axis, which a mirrored 3D solid does '
                                               'not hold: model the full body (the optics may keep their pec / pmc '
                                               'mirror wall), or use em_fdfd_3d optics'))
        elif feature.type == _SQUEEZE_FILM and isinstance(feature.params, dict):
            side = feature.params.get('gap_side')
            if side in faces:
                issues.append(Issue('error', path, f"squeeze film '{feature.name}' has its gap beyond the symmetry "
                                                   f'face {side} (gap_side): a mirror plane has no gap; select the '
                                                   'film face on another side'))
    return issues


def _validate_roller(vctx, physics_spec, feature_spec, values):
    """roller: warning where an elastic PML shell crosses a face the hold does not follow (roller_layer_issues)."""
    settings = vctx.values(SOLID_MECHANICS_3D.settings, physics_spec.settings)
    if not settings or not on_tetrahedra(vctx, physics_spec):
        return []
    return roller_layer_issues(vctx, physics_spec, feature_spec, values, FACES_3D, _pml_faces(settings))


def _mirror_issues(vctx, physics_spec):
    """Warning per Roller feature (a possible half-model symmetry plane) and selected material whose c_IJ / piezo_e* /
    eps_dc_* entries are not symmetric under the reflection normal to its faces (crystal_tensors.mirror_violation; a
    Symmetry feature's are errors: definition_common.symmetry_issues)."""
    from ...materials.crystal_tensors import (FULL_PERMITTIVITY_PROPERTIES, FULL_PIEZO_PROPERTIES,
                                              FULL_STIFFNESS_PROPERTIES, mirror_violation)
    rollers = [feature for feature in physics_spec.features if feature.enabled and feature.type == 'roller']
    if not rollers:
        return []
    tensor_names = (*FULL_STIFFNESS_PROPERTIES, *FULL_PIEZO_PROPERTIES, *FULL_PERMITTIVITY_PROPERTIES)
    materials = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            continue
        values = {name: plain_value(properties.get(name), vctx.parameters) for name in tensor_names}
        if material.selection and any(value is not None for value in values.values()):
            materials.append((material.name, values))
    issues = []
    for feature in rollers:
        for axis in sorted({_AXES.index(face[0]) for face in feature.selection if face in FACES_3D}):
            for name, values in materials:
                relative, entry = mirror_violation(values, axis)
                if entry:
                    issues.append(Issue('warning', feature_path(physics_spec, feature), (
                        f"if roller '{feature.name}' stands for a mirror plane (half model), note that material "
                        f"'{name}' is not symmetric under {_AXES[axis]} -> -{_AXES[axis]} ({entry} changes sign, "
                        f'{relative:.3g} of its tensor\'s largest entry): the half model then differs from the full '
                        'one (a crystal cut such as X-cut LN generally has no such mirror); mesh the full width (or '
                        'use a Symmetry feature, which knows the potential of either class)')))
    return issues


def _nonlinear_issues(vctx, physics_spec, settings_values, path, static_refused):
    """Geometric nonlinearity on tetrahedra: error with piezoelectric; infos where it has no static solve
    (static_refused: a free body), where the static state stays linear (a Bloch cell, an elastic PML:
    _linear_prestress_only) and in the frequency_response study (linear about the state of the initial stress)."""
    if not settings_values.get('geometric_nonlinearity'):
        return []
    issues = []
    if settings_values.get('piezoelectric'):
        issues.append(Issue('error', path, 'geometric_nonlinearity is not available with piezoelectric on (the coupled '
                                           'operator has no total-Lagrangian form): turn one of them off'))
    issues.extend(nonlinear_state_infos(vctx, path, static_refused, _linear_prestress_only(settings_values)))
    return issues


def _electrode_edge_issues(vctx, physics_spec, settings_values, path):
    """Info when electrode_edge_size is set but nothing uses it: piezoelectric off or the builtin mesher."""
    size = settings_values.get('electrode_edge_size') or 0.0
    if not size > 0.0:
        return []
    mesher = getattr(getattr(vctx.mesh, 'sizing', None), 'mesher', None)
    if settings_values.get('piezoelectric') and mesher == 'gmsh':
        return []
    return [Issue('info', path, f'electrode_edge_size {size:.4g} m is unused: it refines a gmsh tetrahedron mesh '
                                'along the edges of piezoelectric electrode objects only')]


def _squeeze_film_issues(vctx, physics_spec, settings_values, tetrahedra):
    """squeeze_film_damping features: warning in a study that ignores them; errors for several outer faces, an outer
    face with objects, a gap_side contradicting the face (or auto with objects), Bloch cells (slide films too), a PML
    face, a sealed axis normal to the film and the gas checks (definition_gas_film.film_model_issues; tetrahedra
    only)."""
    issues = []
    for feature in gas_films(physics_spec):
        path = feature_path(physics_spec, feature)
        if tetrahedra and _periodic_axes(settings_values):
            issues.append(Issue('error', path, f'{feature.type} is not available in a Bloch cell (periodic axes): its '
                                               'surface matrices are not tied across the cell'))
        if feature.type != _SQUEEZE_FILM:
            continue   # SLIDE_FILM_FEATURE.validate has its checks
        issues.extend(film_study_issues(vctx, physics_spec, path, _SQUEEZE_FILM))
        if not tetrahedra:
            continue   # the feature's grids refuse the tensor mesh
        faces, objects = outer_faces(vctx, feature, FACES_3D), _selected_objects(vctx, feature)
        values = vctx.values(SQUEEZE_FILM_FEATURE.params, feature.params)
        side = None if values is None else values['gap_side']
        if len(faces) > 1:
            issues.append(Issue('error', path, f"selects the outer faces {', '.join(faces)}: a squeeze film lies on one "
                                               'flat face (one gap); add one feature per face'))
        elif faces and objects:
            issues.append(Issue('error', path, f"selects the outer face {faces[0]} and domain objects: a squeeze film "
                                               'lies on one flat face (one gap); add one feature per surface'))
        elif faces and side not in (None, 'auto', faces[0]):
            issues.append(Issue('error', path, f'gap_side {side} contradicts the selected outer face {faces[0]} (the '
                                               'gap lies outside that face): set gap_side auto or to the face'))
        elif objects and side == 'auto':
            issues.append(Issue('error', path, 'gap_side auto needs an outer face; for domain objects set the side of '
                                               'the object the gap lies on (e.g. z_lo: a plate over a substrate)'))
        film_side = faces[0] if len(faces) == 1 and side in (None, 'auto') else side
        if film_side in _pml_faces(settings_values):
            issues.append(Issue('error', path, f'the film face {film_side} carries an elastic PML (the inner side of '
                                               'the absorbing shell): select another face'))
        if values is None:
            continue
        issues.extend(film_model_issues(vctx, values, path))
        if film_side not in (None, 'auto') and values['vents'] == f'{film_side[0]}_sealed':
            issues.append(Issue('error', path, f"vents {values['vents']} names the film's normal axis "
                                               f'{film_side[0]}: seal an in-plane axis'))
    return issues


def _validate_solid_3d(vctx, physics_spec, settings_values):
    """Physics-level rules (in the study the solid takes: a background physics of StudySpec.solved_physics sees
    'stationary'): supports, Bloch cells, materials, the mesh kind's solver rules (_tensor_issues / _tetrahedra_issues);
    eigenfrequency / frequency_response: densities; admittance features, loss entries, prestress."""
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    tetrahedra = on_tetrahedra(vctx, physics_spec)
    issues = _validate_solid_3d_rules(vctx, physics_spec, settings_values, path, tetrahedra)
    # why the stress-stiffened modes take the initial stress alone (a Bloch cell relaxes on its phase-1 cell, an
    # elastic PML with the shell as a clamped continuation: solver_fem3d._static_refused)
    static_refused = ''
    if (not _periodic_axes(settings_values) and not _pml_faces(settings_values)
            and _free_body_modes(vctx, settings_values, tetrahedra)
            and not support_holders(vctx, physics_spec, _held_components)):
        static_refused = 'a free body'
    issues.extend(prestress_issues(vctx, physics_spec, settings_values, path, tetrahedra,
                                   static_refused=static_refused))
    if tetrahedra:
        issues.extend(_nonlinear_issues(vctx, physics_spec, settings_values, path, static_refused))
    if not tetrahedra:
        issues.extend(Issue('error', path, f"stored field '{physics_spec.name}.{name}' exists on a tetrahedron mesh "
                                           'only (the rectangular-cell solid has no frequency response)')
                      for name in HARMONIC_IMAG_FIELDS_3D + PRESSURE_FIELDS_3D
                      if f'{physics_spec.name}.{name}' in (vctx.spec.study.stored_fields or []))
    issues.extend(derived_field_issues(vctx, physics_spec, STRESS_MEASURES_3D))
    issues.extend(fatigue_issues(vctx, physics_spec))
    issues.extend(modal_field_issues(vctx, physics_spec, 3))
    issues.extend(dynamics_issues(vctx, physics_spec, settings_values, path, tetrahedra, 'tetrahedron', 3))
    issues.extend(process_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    issues.extend(connector_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    issues.extend(effective_cell_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    issues.extend(design_issues(vctx, physics_spec, settings_values, path, tetrahedra, SOLID_MECHANICS_3D.settings, 3))
    return issues


def _validate_solid_3d_rules(vctx, physics_spec, settings_values, path, tetrahedra):
    """The rules of _validate_solid_3d before the prestress ones."""
    issues = _support_issues(vctx, physics_spec, path,
                             bool(_periodic_axes(settings_values) or _pml_faces(settings_values)),
                             free_body=_free_body_modes(vctx, settings_values, tetrahedra))
    issues.extend(_bloch_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    issues.extend(_pml_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    issues.extend(_piezo_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    issues.extend(_mirror_issues(vctx, physics_spec))
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)   # its symmetry faces (model mirror planes)
    issues.extend(own_mirror_face_conflicts(vctx, physics_spec, _FACE_FEATURES, own_mirrors))
    issues.extend(held_face_issues(vctx, physics_spec, ('fixed',), (SPRING_FEATURE, _SQUEEZE_FILM, SLIDE_FILM),
                                   'the displacement'))
    issues.extend(model_mirror_issues(vctx, physics_spec, path, FACES_3D))
    issues.extend(roller_cut_issues(vctx, physics_spec))
    issues.extend(_electrode_edge_issues(vctx, physics_spec, settings_values, path))
    issues.extend(_squeeze_film_issues(vctx, physics_spec, settings_values, tetrahedra))
    issues.extend(_linear_type_issues(vctx, physics_spec, settings_values, path, tetrahedra))
    if tetrahedra:
        issues.extend(_tetrahedra_issues(vctx, physics_spec, settings_values, path))
        element_name = f"{settings_values.get('discretization', 'quadratic')} tetrahedron"
    else:
        issues.extend(_tensor_issues(vctx, physics_spec, settings_values, path))
        element_name = 'trilinear'
    issues.extend(material_issues(vctx, physics_spec, path, SOLID_3D_TYPE_NAME, element_name, tensor=tetrahedra,
                                  fluid=mixed_formulation(vctx, settings_values)))
    issues.extend(modal_study_issues(vctx, physics_spec, path, MODAL_STUDIES, THERMAL_STRAIN_COUPLING,
                                     tensor=tetrahedra,
                                     stress_stiffening=bool(settings_values.get('stress_stiffening')
                                                            or (tetrahedra
                                                                and settings_values.get('geometric_nonlinearity')))))
    issues.extend(frequency_response_issues(vctx, physics_spec, settings_values, path, THERMAL_STRAIN_COUPLING))
    issues.extend(viscoelastic_issues(vctx, physics_spec, settings_values, path, tetrahedra, 3))
    issues.extend(eigen_search_issues(vctx, path, bool(settings_values.get('piezoelectric')),
                                      tensor_mesh_3d=not tetrahedra))
    issues.extend(buckling_issues(vctx, physics_spec, settings_values, path, tetrahedra, 'tetrahedron'))
    issues.extend(pull_in_issues(vctx, physics_spec, path, tetrahedra, 'tetrahedron'))
    return issues


# ---- physics factory and memory estimate ----
def _create_solid_3d(ctx, physics_spec, values):
    """SolidMechanics3DPhysics on ctx.domain with the build's linear (pcg) solver (solid_linear_solver) and, in an
    eigenfrequency study, its 'eigen' (arpack_shift_invert) runtime; a tetrahedron mesh: SolidMechanicsFEMPhysics3D
    with the 'linear' sparse_direct runtime, the discretization order, target_frequency, piezoelectric, the periodic
    axes with their Bloch wavenumbers, stress_stiffening, the free-body allowance of the study it takes and the
    geometric nonlinearity settings."""
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        from .solver_fem3d import SolidMechanicsFEMPhysics3D   # lazy: the solver imports cupy
        runtimes = ctx.solvers(physics_spec.name)
        solid = SolidMechanicsFEMPhysics3D(ctx.domain, order=element_order(values),
                                           linear_solver=runtimes.get('linear'),
                                          eigen_solver=runtimes.get('eigen'),
                                          target_frequency=values['target_frequency'],
                                          piezoelectric=values['piezoelectric'],
                                          periodic=tuple(values[f'periodic_{axis}'] for axis in _AXES),
                                          bloch_k=tuple(values[f'bloch_k{axis}'] for axis in _AXES),
                                          pml_faces=_pml_faces(values), pml_reflection=values['pml_reflection'],
                                          stress_stiffening=values['stress_stiffening'],
                                          free_body=free_body_allowed(solid_study(ctx.spec, physics_spec.name),
                                                                       values),
                                          geometric_nonlinearity=values['geometric_nonlinearity'],
                                          load_steps=values['load_steps'],
                                          nonlinear_tolerance=values['nonlinear_tolerance'],
                                          nonlinear_max_iterations=values['nonlinear_max_iterations'],
                                          tangent_update=values['tangent_update'],
                                          formulation=values['formulation'],
                                          dynamics=dynamics_settings(ctx, physics_spec, values))
        if values['piezoelectric']:
            solid.set_mirror_planes(solid_mirror_planes(ctx, physics_spec))
        follow_bloch_k(ctx, solid, physics_spec, values, _AXES)
        return solid
    from .solver3d import SolidMechanics3DPhysics   # lazy: the solver imports cupy
    return SolidMechanics3DPhysics(ctx.domain, linear_solver=solid_linear_solver(ctx, physics_spec),
                                   eigen_solver=ctx.solvers(physics_spec.name).get('eigen'))


def _domain_requirements(settings_values):
    """The periodic axes (a gmsh tetrahedron mesh writes periodic surfaces for them) and the PML padding (pml_cells
    layers on the pml_<face> faces: the mesh's shell)."""
    faces = _pml_faces(settings_values)
    padding = None
    if faces:
        cells = int(settings_values.get('pml_cells') or DEFAULT_PML_CELLS)
        padding = PMLPadding({face: cells if face in faces else 0 for face in FACES_3D})
    return DomainRequirements(boundary_config=padding, periodic_axes=_periodic_axes(settings_values),
                              periodic_shift=periodic_shift_of(settings_values))


def _mesh_edge_sizes(settings_values, physics_spec) -> tuple:
    """(entity, electrode_edge_size) of every object entity of the enabled electrode features (piezoelectric only)."""
    size = settings_values.get('electrode_edge_size') or 0.0
    if not settings_values.get('piezoelectric') or not size > 0.0:
        return ()
    return tuple((entity, float(size)) for feature in physics_spec.features
                 if feature.enabled and feature.type in _ELECTRODE_FEATURES
                 for entity in feature.selection if isinstance(entity, str) and entity not in FACES_3D)


def _complex_pencil(settings_values) -> bool:
    """A periodic axis with bloch_k != 0 (an upper figure: k L = pi is real) or an elastic PML: the eigen pencil and its
    factor are complex."""
    return not _trivial_bloch_phase(settings_values) or bool(_pml_faces(settings_values))


def _lossy_pencil(settings_values, context) -> bool:
    """A mechanical_loss_factor without piezoelectric: K (1 + j eta), a complex eigen pencil (PiezoSystem.modal_pencil
    takes no losses: they enter its frequency response only)."""
    return not settings_values.get('piezoelectric') and bool(context.material_sets(LOSS_ARRAYS[0]))


def _lossy_response(settings_values, context) -> bool:
    """A loss in the frequency response (frequency_response.HarmonicSystem keeps K + j L complex): a
    mechanical_loss_factor, piezoelectric also a dielectric_loss_tangent (a material set to 0 counts: an upper figure)."""
    return bool(context.material_sets(LOSS_ARRAYS[0])
                or (settings_values.get('piezoelectric') and context.material_sets(LOSS_ARRAYS[1])))


def _complex_response_factor(settings_values, context, viscoelastic) -> bool:
    """The factorised frequency-response pencil is complex (HarmonicSystem keeps a real one real: a real factor, the
    complex rhs as two real solves): a loss (_lossy_response), a resistive_load electrode (j b / omega), a
    viscoelastic frequency term (ViscoelasticCounts.terms: complex coefficients added per frequency), an elastic PML
    (stretched, complex K / M) or a gas film (its terms are complex)."""
    return (_lossy_response(settings_values, context)
            or _resistive_load(settings_values, getattr(context, 'physics_spec', None)) or viscoelastic.terms > 0
            or bool(gas_films(getattr(context, 'physics_spec', None)))
            or bool(_pml_faces(settings_values)))


def _resistive_load(settings_values, physics_spec) -> bool:
    """Piezoelectric with an enabled electrode feature on connection resistive_load: ModalPencil's 'loaded' pencil
    K + (j / omega_t) B - sigma M (three real terms, a complex factor)."""
    return bool(settings_values.get('piezoelectric')) and physics_spec is not None and any(
        feature.enabled and feature.type in _ELECTRODE_FEATURES
        and (feature.params or {}).get('connection') == 'resistive_load' for feature in physics_spec.features)



def _tetrahedra_scalar_dofs(settings_values, mesh) -> int:
    """Scalar dofs of the full-mesh map: nodes (+ edges for quadratic) of a TetrahedronMeshEstimate."""
    return int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(settings_values) == 2 else 0)


def _tetrahedra_vector_dofs(settings_values, mesh, spec) -> int:
    """Displacement unknowns: 3 x the scalar dofs of the solid share of the elements (solid_scalar_dofs)."""
    return 3 * solid_scalar_dofs(spec, mesh, settings_values)


def _viscoelastic_counts(settings_values, mesh, spec, parameters=None):
    """definition_viscoelastic.ViscoelasticCounts of the tetrahedra (u block: _tetrahedra_vector_dofs and 3 x the
    scalar Lagrange entries per dof); parameters None: plain material numbers only (an expression counts as set)."""
    order = element_order(settings_values)
    vector_dofs = _tetrahedra_vector_dofs(settings_values, mesh, spec)
    entries = int(round(3 * lagrange_entries_per_dof(mesh, order) * vector_dofs))
    return viscoelastic_counts(spec, parameters, settings_values, mesh, 3, 10 if order == 2 else 4, 3, vector_dofs,
                               entries, displacement_share=solid_share(spec, mesh, settings_values))


def _tetrahedra_unknowns(settings_values, mesh, spec) -> int:
    """Unknowns of the factorised operator: the displacement ones, + the potential (every scalar dof of the window: void
    elements are dielectric) when piezoelectric, + the P1 pressure (the member nodes) with formulation mixed."""
    if settings_values.get('piezoelectric'):
        return _tetrahedra_vector_dofs(settings_values, mesh, spec) + _tetrahedra_scalar_dofs(settings_values, mesh)
    return _viscoelastic_counts(settings_values, mesh, spec).unknowns


def _tet_lu_bytes(settings_values, unknowns) -> int:
    """Host bytes of a float64 SuperLU factor of the tetrahedral solid's stiffness (_TET_LU_FILL)."""
    fill = _TET_LU_FILL[element_order(settings_values)][len(periodic_axes_of(settings_values))]
    return host_element_lu_bytes(unknowns, fill, dimensions=3, complex_values=False)


def _tetrahedra_entries(settings_values, mesh, spec) -> int:
    """Stored entries of the factorised CSR: per unknown, components x the scalar Lagrange entries per dof of the mesh
    (fem.diffusion.lagrange_entries_per_dof; 3 for the vector stiffness, 4 for the coupled (u, phi) operator); mixed:
    the vector stiffness + 2 nnz(B) + the pressure blocks (definition_viscoelastic.ViscoelasticCounts.entries)."""
    if not settings_values.get('piezoelectric'):
        return _viscoelastic_counts(settings_values, mesh, spec).entries
    return int(round(4 * lagrange_entries_per_dof(mesh, element_order(settings_values))
                     * _tetrahedra_unknowns(settings_values, mesh, spec)))


def _window_shape(mesh) -> tuple:
    """Window element counts (x, y, z) of a 3D MeshEstimate."""
    sides = mesh.npml_sides
    return tuple(int(count) - sides.get(f'{axis}_lo', 0) - sides.get(f'{axis}_hi', 0)
                 for axis, count in zip(_AXES, (mesh.nx, mesh.ny, mesh.nz)))


def _window_counts(mesh):
    """(window elements, window nodes) of a 3D MeshEstimate."""
    elements, nodes = 1, 1
    for count in _window_shape(mesh):
        elements *= count
        nodes *= count + 1
    return elements, nodes


def _multigrid_ops(element_shape, item_bytes, brick_product) -> tuple:
    """(one V-cycle, one hierarchy build) of multigrid3d.BrickMultigrid as op tuples: per non-coarsest level the
    smoother / correction products and Chebyshev passes and six separable transfer passes, the coarsest dense product;
    the build's Lame means, blocks, power iterations, the 81 coarsest probes and the host eigh."""
    shapes = level_element_shapes(element_shape)
    products = 2 * CHEBYSHEV_DEGREE   # pre: degree, correction: 1, post: degree - 1
    chebyshev_passes = 2 * CHEBYSHEV_DEGREE + 2
    cycle, setup = [], []
    for index, shape in enumerate(shapes):
        level_elements = int(np.prod(shape))
        level_nodes = int(np.prod([n + 1 for n in shape]))
        level_dofs = 3 * level_nodes
        product = brick_product(item_bytes, level_elements, level_nodes)
        if index + 1 < len(shapes):
            cycle += [(products, product),
                      (chebyshev_passes, te.Elementwise(18 * level_nodes * item_bytes, 9 * level_nodes * item_bytes,
                                                        flops=30 * level_nodes, flop_bytes=item_bytes)),
                      (6, te.elementwise(level_dofs, 3, 1, item_bytes))]
            setup += [(POWER_ITERATIONS, product), (POWER_ITERATIONS, te.elementwise(level_nodes, 9, 3, item_bytes)),
                      (2 * POWER_ITERATIONS, te.Reduction(level_dofs, item_bytes, read_back=True))]
        setup += [te.elementwise(level_elements, 2, 6, FLOAT64_BYTES), te.elementwise(level_nodes, 2, 6, item_bytes)]
    coarsest = 3 * int(np.prod([n + 1 for n in shapes[-1]]))
    cycle.append(te.Elementwise(coarsest * coarsest * item_bytes, coarsest * item_bytes, flops=2 * coarsest ** 2,
                                flop_bytes=item_bytes))
    coarsest_shape = shapes[-1]
    setup += [(81, brick_product(item_bytes, int(np.prod(coarsest_shape)), coarsest // 3)),
              (81, te.Transfer(2 * coarsest * item_bytes)), (81, te.PythonCalls(27)),
              te.DenseFlops(float(coarsest) ** 3 * 4.0, host=True), te.Transfer(coarsest * coarsest * item_bytes)]
    return tuple(cycle), tuple(setup)


def _time_estimate(settings_values, mesh, context):
    """Matrix-free block-Jacobi PCG of the 'linear' role: per application the brick product (element Lame values,
    gathered nodal vectors) and the 3 x 3 node-block preconditioner; stationary: the static solves (coupled: per step
    of a time_dependent study); eigenfrequency: one PCG solve per Lanczos application of the 'eigen' role (its own
    timer then holds the solves, so its items join the rest of the study). A tetrahedron mesh: _tetrahedra_time_estimate.
    A background solid of StudySpec.solved_physics is priced as in a stationary study. Not booked: the K u_fix brick
    product per right-hand side of a prescribed displacement other than 0 (system3d.build_rhs; one product beside the
    solve's hundreds)."""
    context = background_context(context, context.physics_spec)
    if mesh.kind == TETRAHEDRON_MESH:
        return _tetrahedra_time_estimate(settings_values, mesh, context)
    precision = linear_solver_precision(context)
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    elements, nodes = _window_counts(mesh)
    dofs = 3 * nodes

    def brick_product(item_bytes, level_elements=elements, level_nodes=nodes):   # one matrix-free stiffness product
        return te.Elementwise((2 * level_elements + 24 * level_nodes) * item_bytes, 3 * level_nodes * item_bytes,
                              launches=2, numba=True,
                              flops=_BRICK_ELEMENT_FLOPS * level_elements + _BRICK_NODE_FLOPS * level_nodes,
                              flop_bytes=item_bytes)

    def block_jacobi(item_bytes):   # z = B^-1 r: float32 blocks (kernels3d.PRECONDITIONER_DTYPE), r / z in item_bytes
        return te.Elementwise(nodes * (6 * FLOAT32_BYTES + 3 * item_bytes), 3 * nodes * item_bytes,
                              flop_bytes=item_bytes)

    def fused_iteration(item_bytes):   # FusedBrickIteration.step: two launches (the cpu numba twins: four passes)
        product = brick_product(item_bytes)
        # direction, product, solution, residual (dof vectors) and the float32 node blocks (6 per node = 2 per dof)
        update = te.Elementwise(dofs * (4 * item_bytes + 2 * FLOAT32_BYTES), 3 * dofs * item_bytes, numba=True,
                                flops=_FUSED_UPDATE_FLOPS_PER_DOF * dofs, flop_bytes=item_bytes)
        direction = replace(product, bytes_read=product.bytes_read + (dofs * item_bytes + BOOL_BYTES * dofs),
                            bytes_written=2 * dofs * item_bytes, launches=1,
                            flops=product.flops + _FUSED_DIRECTION_FLOPS_PER_DOF * dofs)
        return update, direction
    # mixed: the inner CG iterates on the float32 kernel copies, each outer refinement applies the float64 product
    inner_bytes = FLOAT32_BYTES if linear_solver_mixed(context) else value_bytes
    common = dict(unknowns=float(dofs), value_bytes=value_bytes, dimensions=3, longest_axis=context.longest_axis(),
                  product_ops=(brick_product(inner_bytes),),
                  preconditioner_ops=(block_jacobi(inner_bytes),),
                  refinement_ops=(brick_product(value_bytes),), iteration_ops=fused_iteration(inner_bytes))
    if linear_solver_multigrid(context):   # multigrid3d V-cycle (float32 at every precision), no fused iteration
        cycle, setup = _multigrid_ops(_window_shape(mesh), FLOAT32_BYTES, brick_product)
        if inner_bytes != FLOAT32_BYTES:   # double CG: residual cast in, correction cast back per cycle
            cycle += (te.Elementwise(dofs * (inner_bytes + FLOAT32_BYTES), dofs * (inner_bytes + FLOAT32_BYTES),
                                     launches=2),)
            # float32 lambda / mu copies; the float64 inverted blocks into their float32 array
            setup += (te.elementwise(elements, 2, 2, FLOAT32_BYTES),
                      te.Elementwise(6 * nodes * inner_bytes, 6 * nodes * FLOAT32_BYTES))
        common.update(preconditioner_ops=cycle, iteration_ops=(), setup_ops=setup,   # built in assemble, timed there
                      setup_counters=('multigrid_builds', 'multigrid_build_seconds'))
    block = _block_eigen_values(context) if context.study.type == EIGENFREQUENCY_STUDY else None
    if block is not None:   # block_eigen: per active row a K and an M product and one preconditioner application
        eigenpairs = int(context.count('eigenpairs', 1) or 1)   # no EXTRA_EIGENVALUES (modal.solve_lowest_modes_block)
        item_bytes = FLOAT32_BYTES if block['precision'] == 'mixed' else FLOAT64_BYTES
        mass = te.Elementwise(3 * dofs * item_bytes, dofs * item_bytes, launches=1, numba=True,
                              flops=_BRICK_VISITS_PER_ELEMENT * _BRICK_MASS_VISIT_FLOPS * elements,
                              flop_bytes=item_bytes)
        if block['preconditioner'] == 'multigrid':   # the linear solver's hierarchy, or one built for the solve
            cycle, setup = _multigrid_ops(_window_shape(mesh), FLOAT32_BYTES, brick_product)
            preconditioner = dict(preconditioner_ops=cycle, setup_ops=setup)
        else:
            preconditioner = dict(preconditioner_ops=(block_jacobi(item_bytes),))
        return context.solver_work('eigen', unknowns=float(dofs), dimensions=3, solves=1.0, factorizations=0.0,
                                   eigenpairs=eigenpairs, longest_axis=context.longest_axis(),
                                   product_ops=(brick_product(item_bytes), mass), **preconditioner)
    if context.study.type == EIGENFREQUENCY_STUDY:
        eigenpairs = int(context.count('eigenpairs', 1) or 1) + EXTRA_EIGENVALUES
        resolved = context.solvers.get('eigen')
        subspace = int(resolved.values.get('subspace_size', 0)) if resolved is not None else 0
        applications = APPLICATIONS_PER_BASIS_GUESS * arnoldi_basis_size(eigenpairs, dofs, subspace)
        mass = (te.Elementwise(3 * dofs * FLOAT64_BYTES, dofs * FLOAT64_BYTES, launches=2, numba=True,
                               flops=_BRICK_VISITS_PER_ELEMENT * _BRICK_MASS_VISIT_FLOPS * elements,
                               flop_bytes=FLOAT64_BYTES),)
        eigen = context.solver_work('eigen', unknowns=float(dofs), dimensions=3, solves=1.0, factorizations=0.0,
                                    eigenpairs=eigenpairs, product_ops=mass)
        eigen = replace(eigen, items=tuple(replace(item, seconds_counter=()) for item in eigen.items))
        return te.combine((eigen, context.solver_work('linear', solves=applications, solves_kind='guess',
                                                      factorizations=1.0, **common)))
    per_step = context.time_dependent and context.coupled
    solves, kind, _ = (1.0, 'exact', None) if per_step else context.static_solves()
    return context.solver_work('linear', solves=solves, solves_kind=kind, factorizations=solves,
                               factorizations_kind=kind, per_step=per_step, warm_start=per_step, **common)


def _estimated_rigid_motions(settings_values, context) -> int:
    """Rigid motions an eigenfrequency solve asks on top of n + 4 (tetrahedra, target_frequency > 0): 6 for a solid
    without any enabled support, 3 for a trivial-phase Bloch cell without supports, else 0 (partial supports: not
    counted)."""
    if not settings_values.get('target_frequency'):
        return 0
    if any(feature.enabled and feature.type in SUPPORT_FEATURES for feature in context.physics_spec.features):
        return 0
    if _periodic_axes(settings_values):
        return 3 if _trivial_bloch_phase(settings_values) else 0
    return 0 if _pml_faces(settings_values) else 6


def _linear_prestress_only(settings_values) -> str:
    """Why geometric_nonlinearity keeps the linear static state ('' = Newton): a Bloch cell or an elastic PML
    (solver_fem3d._linear_static_only)."""
    if not settings_values.get('geometric_nonlinearity'):
        return ''
    if _periodic_axes(settings_values):
        return 'a Bloch cell'
    return 'an elastic PML' if _pml_faces(settings_values) else ''


def _newton_static(settings_values) -> bool:
    """geometric_nonlinearity solved by Newton (not kept linear by a Bloch cell or an elastic PML)."""
    return bool(settings_values.get('geometric_nonlinearity')) and not _linear_prestress_only(settings_values)


def _linear_stiffened(settings_values) -> bool:
    """The pencils take K + K_sigma of a linear static state: stress_stiffening, or geometric_nonlinearity kept linear
    (_linear_prestress_only)."""
    return bool(settings_values.get('stress_stiffening')) or bool(_linear_prestress_only(settings_values))


def _static_refusal(settings_values, context) -> str:
    """Why solve_static_state has no static solve on tetrahedra (solver_fem3d._static_refused; '' when it has one): a
    free body (no enabled support). A Bloch cell relaxes on its phase-1 K_r, an elastic PML on the unstretched K of the
    shell continuation."""
    if _periodic_axes(settings_values) or _pml_faces(settings_values):
        return ''
    supported = any(feature.enabled and feature.type in SUPPORT_FEATURES for feature in context.physics_spec.features)
    return '' if supported else 'a free body'


def _static_state_solved(settings_values, context, with_loads) -> bool:
    """A linear prestress on tetrahedra (_linear_stiffened): solve_static_state factorises K by the 'linear' role
    before the pencils (every load with_loads, else a static_background to relax; a Bloch cell its phase-1 K_r, an
    elastic PML the unstretched K of the shell continuation), unless _static_refusal refuses it."""
    if not _linear_stiffened(settings_values):
        return False
    return ((with_loads or static_background(context, OPTIONAL_PRESTRESS_SCHEMA_3D, THERMAL_STRAIN_COUPLING))
            and not _static_refusal(settings_values, context))


def _tetrahedra_time_estimate(settings_values, mesh, context):
    """Tetrahedra: the host factor recipes at the vector unknowns on the 7-point 3D curves times
    _tetrahedra_factor_scales: static = 'linear' factorisations (one per assembly; per solve when the stiffness follows a
    state field) and back substitutions; eigenfrequency = one 'eigen' shift factorisation (SuperLU, or the cuDSS 3D
    recipe fitted to curl-curl systems, uncalibrated here) and its Lanczos applications (one pass of the basis for a real
    or Hermitian pencil); frequency_response = one
    complex 'linear' factorisation and solve per frequency (value_bytes 16: the roles price complex operators; a Bloch
    cell with bloch_k != 0 prices its eigen factor so too, an elastic PML its eigen and response factors). Geometric
    nonlinearity:
    each static solve (once for the pencil of the modal / response studies) is _newton_time. Piezoelectric: every
    recipe at the coupled unknowns; a resistive_load
    electrode: the complex 'loaded' pencil of three terms (SolverWork.pencil_terms); losses make only a non-piezo pencil
    complex. A cuDSS eigen factor is priced on the run backend (real LDL^T unless the pencil is complex), SuperLU on the
    host."""
    order = element_order(settings_values)
    unknowns = float(_tetrahedra_unknowns(settings_values, mesh, context.spec))
    factor_scale, solve_scale = _tetrahedra_factor_scales(settings_values, mesh, context)
    scales = dict(nnz=float(_tetrahedra_entries(settings_values, mesh, context.spec)), dimensions=3,
                  factor_scale=factor_scale, solve_scale=solve_scale)
    complex_scales = dict(scales, value_bytes=_COMPLEX_BYTES)
    nonlinear = _newton_static(settings_values)
    if nonlinear and context.study.type in (*MODAL_STUDIES, FREQUENCY_RESPONSE_STUDY):
        # the nonlinear static state of the pencils (once, in place of the linear one), then the study's linear recipe
        linear = _tetrahedra_time_estimate(dict(settings_values, geometric_nonlinearity=False,
                                                stress_stiffening=False), mesh, context)
        # + the duffing_coefficients solves (eigenfrequency; one load step each, counted in static solves)
        solves = 1.0 + duffing_static_solves(context, settings_values.get('load_steps'))
        return te.combine((linear, _newton_time(settings_values, mesh, context, unknowns, scales, solves, 'exact',
                                                False)))
    prestress = []
    if (context.study.type in (*MODAL_STUDIES, FREQUENCY_RESPONSE_STUDY)
            and _static_state_solved(settings_values, context, context.study.type == EIGENFREQUENCY_STUDY)
            and not static_state_kept(context)):
        # stress stiffening: solve_static_state factorises K_ff (planned from the host CSR) and solves once before the
        # pencils
        prestress.append(context.solver_work('linear', unknowns=unknowns, solves=1.0, solves_kind='exact',
                                             factorizations=1.0, factorizations_kind='exact', **scales))
    if context.study.type in MODAL_STUDIES:
        # ModalPencil._n_wanted: a PML shell asks n_resonances more (its PML modes are filtered out)
        eigenpairs = (int(context.count('eigenpairs', 1) or 1) * (2 if _pml_faces(settings_values) else 1)
                      + EXTRA_EIGENVALUES
                      + _estimated_rigid_motions(settings_values, context))
        loaded = _resistive_load(settings_values, context.physics_spec)
        complex_pencil = _complex_pencil(settings_values) or loaded or _lossy_pencil(settings_values, context)
        factor = complex_scales if complex_pencil else scales
        if eigen_factorization(context.solvers) not in CUDSS_FACTORIZATIONS:   # SuperLU / MUMPS / PARDISO: host
            factor = dict(factor, backend='cpu')
        # eigsh on a real or Hermitian (Bloch phase alone) pencil converges on its first pass; a PML, a loss or a loaded
        # electrode makes it non-Hermitian (eigs, the restart guess)
        if not (loaded or _pml_faces(settings_values) or _lossy_pencil(settings_values, context)):
            factor = dict(factor, applications_per_basis=LANCZOS_APPLICATIONS_PER_BASIS)
        shift_work, _ = eigen_search_counts(context)   # one shift-invert per shift of the eigenfrequency search
        shift_work['factorizations'] += band_number_factorizations(
            context, settings_values, unknowns, _trivial_bloch_phase(settings_values),
            not (loaded or _pml_faces(settings_values) or _lossy_pencil(settings_values, context)))
        parts = [context.solver_work('eigen', unknowns=unknowns, eigenpairs=eigenpairs, plan_reused=True,
                                     symmetric=_trivial_bloch_phase(settings_values),
                                     pencil_terms=3 if loaded else 2, **shift_work, **factor), *prestress]
        films = _squeeze_film_time(mesh, context)
        # band_dispersion / kerr_coefficients: their host factors at the first result read (definition_band_kerr)
        band_kerr = band_kerr_time(context, unknowns, kept_resonance_count(context),
                                   bool(_periodic_axes(settings_values)), factor_scale, solve_scale)
        heating = light_heating_time(settings_values, mesh, context)
        return te.combine(parts + [item for item in (films, band_kerr, heating) if item is not None])
    if context.study.type == FREQUENCY_RESPONSE_STUDY:   # the study's harmonic_factorizations (sweep_method)
        from ...model.definition_helpers import frequency_sweep_counts, reduced_sweep_time_items
        sweep = frequency_sweep_counts(context)
        # unknowns / nnz: the saddle point with formulation mixed (_tetrahedra_unknowns / _entries); the viscoelastic
        # group terms and mixed blocks priced from the code (definition_viscoelastic; the host assembly price per COO
        # entry of the triangle recipe, uncalibrated here)
        linear = (context.solvers or {}).get('linear')
        viscoelastic = _viscoelastic_counts(settings_values, mesh, context.spec, context.parameters)
        extra = viscoelastic_time_items(
            viscoelastic,
            local=10 if order == 2 else 4, factorizations=sweep['factorizations'],
            kind=sweep['factorizations_kind'], field_points=sweep['field_points'],
            back_end=None if linear is None else linear.values.get('back_end'),
            assembly_bytes_per_coo=FEM_ASSEMBLY_BYTES_PER_COO * _curved_estimates(settings_values, mesh)[1],
            assembly_calls=FEM_ASSEMBLY_CALLS,
            pattern_sum_stream=pattern_sum_stream, output_ops=(),
            loss=bool(context.material_sets(LOSS_ARRAYS[0])))
        # HarmonicSystem keeps a lossless pencil without a resistive load or a frequency term real: a real factor, the
        # complex rhs as two real solves
        complex_response = _complex_response_factor(settings_values, context, viscoelastic)
        # waveguide ports: their SAFE mode solves per frequency and excitation columns (extra rhs of each factor)
        port_items, port_columns = waveguide_port_time(context.physics_spec, mesh, context.parameters,
                                                       sweep['solves'], sweep['solves_kind'],
                                                       bool(context.material_sets(LOSS_ARRAYS[0])))
        work = context.solver_work('linear', unknowns=unknowns, solves=sweep['solves'],
                                   solves_kind=sweep['solves_kind'],
                                   rhs=(1.0 if complex_response else 2.0) * (1.0 + port_columns),
                                   factorizations=sweep['factorizations'],
                                   factorizations_kind=sweep['factorizations_kind'],
                                   **(complex_scales if complex_response else scales))
        missing = ('modal basis shift-invert (private eigen solver)',) if sweep['eigenpairs'] else ()
        parts = (*extra, *reduced_sweep_time_items(sweep, unknowns), *port_items)
        if not (parts or missing or prestress):
            return work
        return te.combine((work, te.TimeEstimate(parts, not_estimated=missing), *prestress))
    per_step = context.time_dependent and context.coupled
    solves, kind, _ = (1.0, 'exact', None) if per_step else context.static_solves()
    if nonlinear:   # every static solve is a Newton loop: a tangent factor per iteration
        return _newton_time(settings_values, mesh, context, unknowns, scales, solves, kind, per_step)
    if static_state_kept(context) and not (per_step or context.fixed_point):
        return te.TimeEstimate(())   # the background solid of a band sweep: solved at the first k
    refactor = stiffness_follows_state(context)
    if context.study.type == OPTIMIZATION_STUDY:   # one factor per design (the element passes are not counted)
        evaluations, kind, solves = design_solve_counts(context)
        return context.solver_work('linear', unknowns=unknowns, solves=solves, solves_kind=kind,
                                   factorizations=evaluations, factorizations_kind=kind, **scales)
    if iterative_solid(context.solvers):
        return iterative_time(settings_values, mesh, context, unknowns, scales['nnz'], solves=solves, solves_kind=kind,
                              factorizations=solves if refactor else 1.0,
                              factorizations_kind=kind if refactor else 'exact', per_step=per_step,
                              factorizations_per_step=per_step and refactor, warm_start=per_step and not refactor)
    # system_fem3d's DiffusionDirectSolver factorises the host K_ff: planned from it, later ones upload its values
    # (piezoelectric: PiezoSystem's own host route)
    return context.solver_work('linear', unknowns=unknowns, solves=solves, **scales,
                               solves_kind=kind, factorizations=solves if refactor else 1.0,
                               factorizations_kind=kind if refactor else 'exact', per_step=per_step,
                               factorizations_per_step=per_step and refactor)


def _squeeze_film_unknowns(mesh) -> int:
    """P2 pressure dofs of one squeeze-film footprint: ~ _FILM_DOFS_PER_FACE_NODE x n_nodes^(2/3) (a face of a compact
    mesh; uncalibrated, the selection is not resolved on the estimate)."""
    return int(_FILM_DOFS_PER_FACE_NODE * max(int(mesh.n_nodes), 1) ** (2.0 / 3.0)) + 1


def _squeeze_film_time(mesh, context):
    """Eigenfrequency study with enabled squeeze_film_damping features of film_model reynolds: per film and resonance
    one host assembly and complex SuperLU factor + solve of the P2 footprint (2D curves x _FILM_LU_TIME_SCALE);
    None without films."""
    films = pressure_films(context.physics_spec)
    if not films:
        return None
    unknowns = float(_squeeze_film_unknowns(mesh))
    item = te.TimeItem(SQUEEZE_FILM_ITEM, 'solve', **kept_resonance_count(context, float(films)),
                       ops=(te.HostLU(unknowns, dimensions=2, complex=True, scale=_FILM_LU_TIME_SCALE),
                            te.HostSolve(unknowns, dimensions=2, complex=True, scale=_FILM_LU_TIME_SCALE),
                            te.HostStream(_FILM_ENTRIES_PER_DOF * unknowns * (_COMPLEX_BYTES + INT32_BYTES)),
                            te.PythonCalls(_FILM_PYTHON_CALLS)))
    return te.TimeEstimate((item,))


def _squeeze_film_memory(values, n_selected_cells, mesh):
    """Host items of one squeeze film (tetrahedra): the footprint mesh and maps, the complex P2 pressure operator with
    its reduced copy and vectors, and its complex SuperLU factor (heuristic, uncalibrated)."""
    unknowns = _squeeze_film_unknowns(mesh)
    entries = _FILM_ENTRIES_PER_DOF * unknowns
    return MemoryEstimate.from_items(host_items=(
        ('squeeze film footprint mesh and dof maps', 12 * _INT64_BYTES * unknowns),
        ('squeeze film complex pressure operator, reduced copy and vectors',
         2 * (_COMPLEX_BYTES + INT32_BYTES) * entries + 6 * _COMPLEX_BYTES * unknowns),
        ('squeeze film complex SuperLU factor (heuristic)', 2 * host_real_lu_bytes(unknowns, dimensions=2))))


def _curved_estimates(settings_values, mesh) -> tuple:
    """(host items, assembly work factor) of curved elements (fem.curved3d.curved_estimates; quadratic solids only:
    linear ones keep the straight elements); ((), 1.0) without."""
    if element_order(settings_values) != 2:
        return (), 1.0
    return curved_estimates(mesh.sizing.geometry_order, mesh.n_edges)


def _newton_time(settings_values, mesh, context, unknowns, scales, solves, kind, per_step):
    """Geometric nonlinearity: per static solve load_steps x _NEWTON_ITERATIONS_PER_STEP Newton iterations of one
    internal-force assembly (a held factor's iteration assembles the force alone: priced as a full tangent pass, an
    upper figure), one back substitution each, and the 'linear' tangent factorisations of definition_methods.newton_factorizations (count
    'guess'); the gpu backend with a cuDSS 'linear' back end assembles on the device."""
    order = element_order(settings_values)
    local = 10 if order == 2 else 4
    load_steps = int(settings_values.get('load_steps') or 1)
    iterations = float(solves) * load_steps * _NEWTON_ITERATIONS_PER_STEP
    factorizations = newton_factorizations(solves, load_steps, iterations,
                                           settings_values.get('tangent_update', 'when_slow'))
    count_kind = 'guess' if kind == 'exact' else kind
    coo_entries = float(int(mesh.n_elements) * (3 * local) ** 2)
    points, elements = _TANGENT_RULE_POINTS[order], float(mesh.n_elements)
    curved_factor = _curved_estimates(settings_values, mesh)[1]   # > 1: curved elements, assembled on the host
    kernel_flops = element_flops(local, points) * elements
    scatter_bytes = _TANGENT_SCATTER_BYTES_PER_COO * coo_entries
    linear = (context.solvers or {}).get('linear')
    if (context.backend == 'gpu' and curved_factor == 1.0 and linear is not None
            and linear.values.get('back_end') in CUDSS_BACK_ENDS):
        # device TangentAssembler3D on the element kernel: per chunk (sized by the chunk byte cap) one CUDA
        # block per element, the block scatter_add, the displacement up and the force down
        chunks = -(-int(mesh.n_elements) // device_tangent_chunk_elements(local, points, element_kernel=True))
        # + the per-chunk expansion of the kept J^-1 / |det J| into the rule gradients and weights (two launches)
        expansion = te.Elementwise(FLOAT64_BYTES * TANGENT_DEVICE_GEOMETRY_VALUES * elements,
                                   FLOAT64_BYTES * points * (3 * local + 1) * elements, launches=2 * chunks)
        ops = (te.DenseFlops(kernel_flops), expansion,
               te.Elementwise(scatter_bytes, FLOAT64_BYTES * coo_entries, launches=_ELEMENT_KERNEL_LAUNCHES * chunks),
               te.Transfer(2.0 * FLOAT64_BYTES * 3 * unknowns), te.PythonCalls(_ELEMENT_KERNEL_LAUNCHES * chunks))
        label = DEVICE_TANGENT_ITEM
    elif numba_available():   # the numba twin of the element kernel, then the host bincount block sums
        ops = (te.DenseFlops(kernel_flops * curved_factor), te.HostStream(scatter_bytes), te.PythonCalls(60))
        label = TANGENT_ITEM
    else:
        ops = (te.HostStream(_TANGENT_BYTES_PER_COO[order] * coo_entries * curved_factor), te.PythonCalls(60))
        label = TANGENT_ITEM
    assembly = te.TimeItem(label, 'force pass', iterations, count_kind, ops,
                           per_step=per_step)
    return te.combine((te.TimeEstimate((assembly,)), context.solver_work(
        'linear', unknowns=unknowns, solves=iterations, solves_kind=count_kind, factorizations=factorizations,
        factorizations_kind=count_kind, per_step=per_step, factorizations_per_step=per_step, device_values=True,
        **scales)))


def held_tangent_rows(boundary_dofs, components, entries_per_row, device) -> tuple:
    """(host bytes, device bytes) of modified Newton's tangent_update.HeldRows (also used by definition) over every
    outer-face dof (an upper figure for face holds; a fixed_domain hold of an inner volume holds more): float64 values
    and int32 columns per held entry, its int32 take on the host or (device tangents) on the device, int64 row ids and
    entry counts per held row."""
    rows = components * int(boundary_dofs)
    held_entries = int(round(rows * entries_per_row))
    host = (FLOAT64_BYTES + INT32_BYTES + (0 if device else INT32_BYTES)) * held_entries + 2 * _INT64_BYTES * rows
    return host, INT32_BYTES * held_entries if device else 0


def _outer_face_dofs(mesh, order) -> int:
    """Scalar dofs on the outer boundary of a tetrahedron mesh: boundary faces b = 2 n_faces - 4 n_elements (each
    element has 4 faces, an inner face is shared by 2); a closed triangulated surface has ~b / 2 nodes and 3 b / 2
    edges (P2: + one dof per edge)."""
    boundary = max(2 * int(getattr(mesh, 'n_faces', 0)) - 4 * int(mesh.n_elements), 0)
    return boundary // 2 + (3 * boundary // 2 if order == 2 else 0)


def _device_tangent_items(order, elements, scalar_dofs, entries, reduced_entries, factored):
    """(run items, transient items) of the device Newton tangents (uncalibrated): the kept TangentAssembler3D
    caches, the factor's values, vectors and cuDSS index maps; one chunk's temporaries and the full tangent values per
    tangent assembly (newton_proposer drops them before the factorisation)."""
    local = 10 if order == 2 else 4
    points = _TANGENT_RULE_POINTS[order]
    # kept per element: J^-1 and |det J| (TANGENT_DEVICE_GEOMETRY_VALUES; the rule gradients / weights are expanded
    # per chunk, inside tangent_chunk_element_bytes), int32 element / scatter dofs, C (36) and the S0 element rows (6);
    # the DevicePatternCsr's dof ranks, scalar pattern and free take (the full / reduced indices stay on the host)
    caches = (FLOAT64_BYTES * elements * TANGENT_DEVICE_GEOMETRY_VALUES
              + INT32_BYTES * elements * 4 * local
              + FLOAT64_BYTES * elements * (36 + 6)
              + device_pattern_bytes(local, elements, 3 * scalar_dofs, entries, block=3,
                                     reduced_entries=reduced_entries))
    values = FLOAT64_BYTES * 3 * reduced_entries + 4 * FLOAT64_BYTES * 3 * scalar_dofs
    # one chunk of TangentAssembler3D's device size (the byte cap; a tighter pool gives smaller chunks) on the element
    # kernel: forces, blocks and gathered displacements
    chunk = (min(elements, device_tangent_chunk_elements(local, points, element_kernel=True))
             * tangent_chunk_element_bytes(local, points, element_kernel=True))
    maps = INT32_BYTES * (2 * reduced_entries + (reduced_entries + factored) // 2) + (_INT64_BYTES + 1) * factored
    return ([('device Newton tangent assembler caches (geometry, dofs, dof ranks, C, S0, scalar pattern)', caches),
             ('device Newton tangent factor values (reduced, equilibrated) and vectors', values),
             ('cuDSS device index maps of the tangent pattern (rows, columns, diagonal, lower take)', maps)],
            [('Newton tangent assembly', 'device Newton tangent chunk temporaries', chunk),
             ('Newton tangent assembly', 'device Newton full tangent values (float64)', FLOAT64_BYTES * entries)])


def _tetrahedra_memory_estimate(settings_values, mesh, context):
    """Tetrahedra (SolidMechanicsFEMPhysics3D, uncalibrated): per-element fields, host assembly / factor / pencil items
    per study, the cuDSS 'linear' / 'eigen' pool items (kept or per solve) and factors outside the pool (body notes)."""
    # piezoelectric: the coupled operator (not K) is factored, Lanczos vectors span the coupled unknowns; a Bloch cell
    # with bloch_k != 0, an elastic PML, a loss or a resistive_load electrode: a complex pencil (x 2 host items)
    order = element_order(settings_values)
    local = 10 if order == 2 else 4
    elements = int(mesh.n_elements)
    spec = context.spec
    scalar_dofs = _tetrahedra_scalar_dofs(settings_values, mesh)   # full-mesh maps: holds, loads, nodal outputs
    vector_dofs = _tetrahedra_vector_dofs(settings_values, mesh, spec)   # the solid's: K rows, the factor
    piezoelectric = bool(settings_values.get('piezoelectric'))
    scalar_entries = lagrange_entries_per_dof(mesh, order)
    entries = int(round(3 * scalar_entries * vector_dofs))   # the vector stiffness K
    csr_bytes = FLOAT64_CSR_ENTRY_BYTES * entries + INT32_BYTES * 3 * scalar_dofs
    n_fields = len(_PROBE_FIELDS) + len(INPUT_ARRAYS_3D)
    device_items = [(f'fields ({n_fields} x float32 per element)', n_fields * FLOAT32_BYTES * elements)]
    added = sum(1 for name in PIEZO_DEFAULTS_3D if not context.material_sets(name)) if piezoelectric else 0
    if added:
        device_items.append((f'piezoelectric material arrays ({added} x float32)', added * FLOAT32_BYTES * elements))
    eigenfrequency = context.spec.study.type in MODAL_STUDIES
    factored = _tetrahedra_unknowns(settings_values, mesh, spec)
    # viscoelastic group terms and the mixed u-p blocks (definition_viscoelastic; mixed: factored holds the pressure)
    viscoelastic = _viscoelastic_counts(settings_values, mesh, spec, context.parameters)
    displacement_factored = factored - viscoelastic.pressure_dofs
    run_items = [('output copies', 2 * FLOAT32_BYTES * elements)]
    frequency_response = context.spec.study.type == FREQUENCY_RESPONSE_STUDY
    # static / Newton solves by the 'linear' runtime: every study but frequency_response, an eigenfrequency study only
    # for the static state of its pencils (geometric nonlinearity, or stress stiffening: solve_static_state)
    iterative = iterative_solid(context.solvers)   # static states only: no factor (definition_iterative_solid)
    static_solve = not frequency_response and not iterative and (
        not eigenfrequency or _newton_static(settings_values)
        or _static_state_solved(settings_values, context, context.spec.study.type == EIGENFREQUENCY_STUDY))
    # a frequency response solves the static state of an initial stress or thermal strain alone; its factor is released
    # before the pencil's, which is at least as large: only what stays beside that one is booked
    response_state = frequency_response and _static_state_solved(
        dict(settings_values, stress_stiffening=_linear_stiffened(settings_values) or _newton_static(settings_values)),
        context, False)
    linear_back_end = linear_back_end_at(context, factored)
    factorization = eigen_factorization(context.solvers) if eigenfrequency else None
    loaded = _resistive_load(settings_values, getattr(context, 'physics_spec', None))
    eigen_bytes = (_COMPLEX_BYTES if _complex_pencil(settings_values) or loaded or _lossy_pencil(settings_values, context)
                   else FLOAT64_BYTES)
    factored_entries = _tetrahedra_entries(settings_values, mesh, spec)
    on_gpu = context.spec.solver_defaults.backend != 'cpu'
    transient_items, factors = [], []
    # fill of every factor of this operator (cuDSS, MUMPS, PARDISO): counted on the built mesh (a film of a few layers
    # or a refined band fills far less than the compact cube it is counted on before)
    # (mixed u-p: the u block counted, scaled to the saddle point by ViscoelasticCounts.fill_scale)
    fill = scaled_fill(factor_fill(mesh, order, displacement_factored, 4 if piezoelectric else 3,
                                   _periodic_axes(settings_values), solid_part(spec, mesh, settings_values)),
                       viscoelastic)
    # the item tuples of each solve step (_tetrahedra_method builds the SolveMethod from them)
    parts = {'assembled': [], 'static': [], 'factor': [], 'solve': [], 'stiffened': [], 'newton': [],
             'outputs': list(run_items), 'reduced': [], 'device': (), 'eigen_host': ()}
    # the Newton state of the pencils, or the static solve
    newton_part = 'static' if eigenfrequency or frequency_response else 'newton'
    if static_solve:
        # system_fem3d plans the K_ff factor from the host CSR at the first solve (cuDSS: its lower triangle on the
        # device); in an eigenfrequency study solve_static_state releases that factor before the pencil's is planned
        held, passing, factors = linear_factor_items(factored, factored_entries, linear_back_end, on_gpu, fill,
                                                     kept=not eigenfrequency,
                                                     refreshed=context.spec.study.type == OPTIMIZATION_STUDY)
        run_items += held
        transient_items += passing
        if eigenfrequency:
            parts['static'] += held + passing + [factor[:1] + (0,) for factor in factors]
        else:
            factor_labels, solve_labels = split_linear_items(held + passing, factors)
            parts['factor'] += [(label, 0) for label in factor_labels]
            parts['solve'] += [(label, 0) for label in solve_labels]
    if frequency_response and linear_back_end in CUDSS_BACK_ENDS:   # the kept HarmonicSystem: K + j L, M (+ load)
        # a lossless pencil keeps K real: real terms, and without a resistive load or a viscoelastic frequency term
        # (complex values added per frequency) a real factor; an elastic PML stretches K and M (complex terms)
        stretched = bool(_pml_faces(settings_values))
        lossy = _lossy_response(settings_values, context) or stretched
        buffers, pencil, kept_solution = harmonic_pencil_items(factored, factored_entries, linear_back_end,
                                                               (_COMPLEX_BYTES if lossy else FLOAT64_BYTES,
                                                                _COMPLEX_BYTES if stretched else FLOAT64_BYTES)
                                                               + ((FLOAT64_BYTES,) if loaded else ()))
        run_items += [buffers, pencil, kept_solution]
        factors.append(('frequency response cuDSS factor', factored, factored_entries,
                        _COMPLEX_BYTES if _complex_response_factor(settings_values, context, viscoelastic)
                        else FLOAT64_BYTES, fill, linear_back_end == 'cudss_mixed'))
        parts['factor'] += [pencil, factors[-1][:1] + (0,)]
        parts['solve'] += [buffers, kept_solution]
    coupled_csr = (FLOAT64_CSR_ENTRY_BYTES * factored_entries + INT32_BYTES * factored)
    # Newton tangents on the GPU: system_fem3d.device_tangent = gpu backend and a cuDSS 'linear' back end
    curved_items, curved_factor = _curved_estimates(settings_values, mesh)   # curved elements: host tangents
    device_tangent = (_newton_static(settings_values) and (static_solve or response_state) and curved_factor == 1.0
                      and on_gpu and linear_back_end in CUDSS_BACK_ENDS)
    if device_tangent:
        held, passing = _device_tangent_items(order, elements, scalar_dofs, entries, factored_entries, factored)
        if response_state:   # the assembler's caches stay; the rest goes with the static factor
            held, passing = held[:1], []
        run_items += held
        transient_items += passing
        parts[newton_part] += held + passing
    coo_entries = elements * (3 * local) ** 2
    factor_bytes = int(_tet_lu_bytes(settings_values, displacement_factored)
                       * viscoelastic.fill_scale)   # mixed: the saddle point fills as (dofs per node)^2
    solid_elements = int(round(elements * solid_share(spec, mesh, settings_values)))   # the output elements
    host_items = [('dof maps (P1 / P2, P0)', _INT64_BYTES * (local + 1) * elements),
                  ('element arrays, loads and holds',
                   12 * FLOAT64_BYTES * elements + 8 * FLOAT64_BYTES * 3 * scalar_dofs),
                  ('6 x 6 element stiffness (kept, its isotropic copy, a build temporary)',
                   3 * 36 * FLOAT64_BYTES * elements),
                  # fixed_pattern.kept_pattern (block 3): vector indptr / indices, scalar keys and row starts, kept
                  # per mesh (the Newton tangent shares it); its build: the scalar COO batch, then the int64 block
                  # expansion batch
                  ('stiffness block pattern kept per mesh (vector indices, scalar keys)',
                   INT32_BYTES * (entries + 3 * scalar_dofs) + _INT64_BYTES * (entries // 9 + scalar_dofs)),
                  ('stiffness pattern build (scalar COO batch or block expansion batch)',
                   max(min(elements * local ** 2, 20_000_000) * (2 * _INT64_BYTES + FLOAT32_BYTES),
                       3 * _INT64_BYTES * min(entries, EXPAND_ENTRIES))),
                  ('stiffness CSR and its free-dof copy', 2 * csr_bytes),
                  (f'nodal outputs ({_TET_NODAL_OUTPUTS} x float64) and the mechanical point values',
                   FLOAT64_BYTES * (_TET_NODAL_OUTPUTS * scalar_dofs
                                    + (2 + OUTLINE_SHARE) * _TET_POINT_OUTPUTS * local * solid_elements)),
                  # solver_fem3d._point_values: (values (m, q, 3), Voigt strains (m, q, 6)) float64 of the solid
                  # elements at the dof points and the centroid, kept until the last point group is written; a complex
                  # solution (frequency response, a complex modal pencil) adds its imaginary part
                  ('shared output point values (displacement and strains at the dof points and centroid)',
                   (2 if frequency_response or eigen_bytes == _COMPLEX_BYTES else 1) * 9 * FLOAT64_BYTES * (local + 1)
                   * solid_elements)]
    parts['assembled'] += host_items[:6]
    parts['outputs'] += host_items[6:]
    host_items.extend(curved_items)
    parts['assembled'] += list(curved_items)
    if static_solve or response_state:   # the static state's own matrices (system_fem3d), kept per assembly
        own = (PERIODIC_STATIC_ITEM if _periodic_axes(settings_values)
               else 'static stiffness of the PML continuation (float64 CSR)' if _pml_faces(settings_values) else '')
        if own:
            host_items.append((own, 2 * csr_bytes))
            parts['static' if eigenfrequency or response_state else 'factor'].append(host_items[-1])
    # the element moduli (every study, once a modulus / viscoelastic array exists), the viscoelastic group terms and
    # the mixed u-p blocks (definition_viscoelastic); the group matrices on the full map (3 x its scalar dofs)
    # (an elastic PML of the frequency response: the group matrices stretched, complex128)
    extra_host, extra_run = viscoelastic_memory_items(
        viscoelastic, elements=elements, local=local, scalar_dofs=scalar_dofs, matrix_rows=3 * scalar_dofs,
        mass_entries=entries // 3, back_end=linear_back_end, loss=context.material_sets(LOSS_ARRAYS[0]),
        dimensions=3, stretched=frequency_response and bool(_pml_faces(settings_values)))
    host_items += extra_host
    run_items += extra_run
    viscoelastic_steps = split_viscoelastic_items(extra_host + extra_run)
    if (frequency_response and (context.material_sets(LOSS_ARRAYS[0]) or viscoelastic.active)) or (
            eigenfrequency and _lossy_pencil(settings_values, context)):
        # stiffness3d.harmonic_matrix_pair_3d of a shown complex solution: C'' and (frequency dependent) C' copies
        host_items.append(("harmonic output moduli C' and C'' of the shown solution (float64 (n, 6, 6))",
                           2 * 36 * FLOAT64_BYTES * elements))
        parts['outputs'].append(host_items[-1])
    if piezoelectric:
        piezo_items = [
            ('piezoelectric coupled operator, G^T A G and its free restriction (float64 CSR)', 3 * coupled_csr),
            ('piezoelectric element tensors e, eps (kept, read copies) and the coupling COO batch',
             2 * 27 * FLOAT64_BYTES * elements + min(elements * 3 * local * local, 20_000_000)
             * (2 * INT32_BYTES + FLOAT64_BYTES)),
            (f'electric nodal outputs ({_TET_ELECTRIC_NODAL_OUTPUTS} x float64) and their element point values',
             _TET_ELECTRIC_NODAL_OUTPUTS * FLOAT64_BYTES * (scalar_dofs + (1 + OUTLINE_SHARE) * local * elements))]
        pyroelectric = sum(1 for name in PYROELECTRIC_ARRAYS if context.material_sets(name))
        if pyroelectric:
            piezo_items.append(('pyroelectric polarisation p dT (kept) and its load temporaries',
                                (3 + pyroelectric + 3 * local) * FLOAT64_BYTES * elements))
        if (frequency_response or eigenfrequency) and _pml_faces(settings_values):   # beside the static operator
            stretched = ('piezoelectric stretched PML operator, its G^T A G and free restriction (complex128 CSR)',
                         3 * (coupled_csr + (_COMPLEX_BYTES - FLOAT64_BYTES) * factored_entries))
            host_items.append(stretched)
            parts['assembled'].append(stretched)
        host_items.extend(piezo_items)
        parts['assembled'] += piezo_items[:2]
        parts['outputs'] += piezo_items[2:]
    if _newton_static(settings_values):   # the Newton tangent replaces K in the 'linear' factor
        # TangentAssembler3D: rule gradients + weights (kept up to its cache limit), the int32 scatter map of every
        # element-block entry, element vector dofs and the free-free restriction (int32 indices and take, written
        # directly by the restriction loop) on the stiffness's kept block pattern; building the restriction (numpy
        # twin): int64 rows of every entry and the gathered renumbering
        rule_points = _TANGENT_RULE_POINTS[order]
        gradient_bytes = 0 if device_tangent else min(FLOAT64_BYTES * elements * rule_points * (3 * local + 1),
                                                      TANGENT_GRADIENT_CACHE_BYTES)   # device: kept on the GPU
        newton_items = [('Newton tangent K_T CSR and its free-dof copy', 2 * csr_bytes),
                        ('Newton vectors (state, internal force, residual, correction, proposal, load)',
                         6 * FLOAT64_BYTES * 3 * scalar_dofs),
                        ('Newton tangent assembler: rule gradients, scatter map, free restriction',
                         gradient_bytes + INT32_BYTES * coo_entries + _INT64_BYTES * 3 * local * elements
                         + 2 * INT32_BYTES * entries),
                        ('Newton tangent free restriction build (a run item)', (2 * _INT64_BYTES + 3) * entries)]
        # modified Newton keeps only the held-dof rows of the factor's tangent on the host (tangent_update.HeldRows;
        # device tangents: its take on the GPU); the full values are dropped before each factorisation
        if settings_values.get('tangent_update') == 'when_slow':
            held_host, held_device = held_tangent_rows(_outer_face_dofs(mesh, order), 3, 3 * scalar_entries,
                                                       device_tangent)
            newton_items.append(('modified Newton: held-dof rows of the held tangent (outer-face dofs)', held_host))
            if held_device:
                run_items.append(('modified Newton: device take of the held-dof tangent rows', held_device))
                parts[newton_part].append(run_items[-1])
        host_items.extend(newton_items)
        parts[newton_part] += newton_items
    if eigenfrequency:
        pencil = 'coupled A - sigma M' if piezoelectric else 'K - sigma M'
        complex_factor = 2 if eigen_bytes == _COMPLEX_BYTES else 1
        if _linear_stiffened(settings_values):
            host_items.append(('geometric stiffness K_sigma and K + K_sigma (float64 CSR)', 2 * csr_bytes))
            parts['stiffened'].append(host_items[-1])
        # mass, the restricted K and M; piezoelectric: + G^T M G, the restricted coupled A in place of K; Bloch: the
        # prolongation and the complex restricted pencil
        host_items.append(('consistent mass CSR and the restricted pencil',
                           (1 + 2 * complex_factor) * csr_bytes + (complex_factor * coupled_csr if piezoelectric else 0)))
        parts['assembled'].append(host_items[-1])
        if _periodic_axes(settings_values):
            host_items.append(('Bloch masters, phases and prolongation', (2 * _INT64_BYTES + 2 * _COMPLEX_BYTES)
                               * factored))
            parts['assembled'].append(host_items[-1])
        symmetric, factor_items = _trivial_bloch_phase(settings_values), ()
        if factorization not in CUDSS_FACTORIZATIONS:
            kind = 'complex128' if complex_factor > 1 else 'float64'
            factor_items = host_factor_items(eigen_host_direct(context.solvers, factored, symmetric),
                                             f'SuperLU factor of {pencil} ({kind}, heuristic)',
                                             complex_factor * factor_bytes, factored, factored_entries,
                                             complex_values=complex_factor > 1,
                                             symmetric=symmetric, fill=fill)
        if counts_vibrations(context, settings_values, not (_pml_faces(settings_values) or loaded or _lossy_pencil(
                settings_values, context))):
            factor_items += shift_count_items(context, factored, factored_entries, symmetric,
                                              complex_factor * factor_bytes, factor_items, fill)
        host_items.extend(factor_items)
        parts['factor'] += factor_items
        # a PML, loss or resistive load: the complex symmetric pencil runs eigs_shifted (device Krylov-Schur on a
        # DevicePencil); a real or Hermitian (Bloch phase) one eigsh_shifted
        pml = bool(_pml_faces(settings_values))
        complex_eigs = pml or loaded or _lossy_pencil(settings_values, context)
        rigid_motions = _estimated_rigid_motions(settings_values, context)
        n_wanted, n_basis = eigen_basis_counts(context, factored, rigid_motions, pml)
        # the ShiftPencil (DevicePencil, mass product, factor), released after each solve
        eigen_transient, eigen_host_items, eigen_factors, eigen_phases, basis_on_device = eigen_device_items(
            context, factored, factored_entries, eigen_bytes, terms=3 if loaded else 2,
            term_bytes=FLOAT64_BYTES if loaded else eigen_bytes,
            # a Bloch phase: Hermitian or not vouched (the device check runs and fails), full terms
            symmetric=_trivial_bloch_phase(settings_values), checked=not _trivial_bloch_phase(settings_values),
            dimensions=fill, complex_eigs=complex_eigs, n_basis=n_basis,
            # the elastic mass couples one component per row (piezoelectric: the pencil's count, an upper bound)
            mass_entries=None if piezoelectric else factored_entries // 3,
            # ShiftPencil keeps a real M float64 in a complex pencil (loss, resistive load); a PML stretch or a Bloch
            # phase makes M complex
            mass_bytes=_COMPLEX_BYTES if _complex_pencil(settings_values) else FLOAT64_BYTES)
        eigen_host = _eigen_host_items(context, factored, rigid_motions, pml, basis_on_device)
        host_items.extend((name, complex_factor * value) for name, value in eigen_host)
        other_shifts = earlier_shift_items(context, n_wanted, complex_factor * FLOAT64_BYTES * factored)
        host_items.extend(other_shifts)
        host_items.extend(eigen_host_items)
        parts['device'] = (eigen_transient, eigen_host_items, eigen_factors)
        parts['eigen_host'], parts['other_shifts'] = eigen_host, other_shifts
        # the static factor's phase (solve_static_state releases it before the pencil's is planned)
        phases = {**{factor[0]: LINEAR_STATIC_STATE_PHASE for factor in factors}, **eigen_phases}
        estimate = MemoryEstimate.from_items(device_items, host_items=host_items, run_items=run_items,
                                             transient_items=transient_items + list(eigen_transient),
                                             host_search_labels=[label for label, _ in (
                                                 *parts['factor'], *eigen_host[:1], *other_shifts, *eigen_host_items)],
                                             **cudss_external(factors + list(eigen_factors), phases=phases))
        method = _tetrahedra_method(settings_values, context, parts, viscoelastic_steps, unknowns=factored,
                                    entries=factored_entries, scalar_dofs=scalar_dofs, viscoelastic=viscoelastic,
                                    eigen={'rigid_motions': rigid_motions, 'pml': pml, 'complex': complex_eigs,
                                           'basis_on_device': basis_on_device, 'n_basis': n_basis})
        return with_method(estimate, method, given=(*host_items, *run_items, *transient_items, *eigen_transient,
                                                    *(factor[:1] for factor in factors + list(eigen_factors))))
    host_factor = linear_back_end not in CUDSS_BACK_ENDS
    if frequency_response:
        # mass and loss CSR, the reduced K / loss / M of the free dofs, the complex sum and its factor copy
        complex_csr = (_COMPLEX_BYTES + INT32_BYTES) * _tetrahedra_entries(settings_values, mesh, spec)
        if _linear_stiffened(settings_values):
            host_items.append(('geometric stiffness K_sigma and K + K_sigma (float64 CSR)', 2 * csr_bytes))
            parts['stiffened'].append(host_items[-1])
        if _pml_faces(settings_values):   # the stretched K (kept operator), loss and mass: complex128 values
            reduced_operators = ('frequency response stretched mass, loss and reduced K / loss / M (complex128 CSR, '
                                 'elastic PML)',
                                 2 * (csr_bytes + (_COMPLEX_BYTES - FLOAT64_BYTES) * entries)
                                 + 3 * (coupled_csr + (_COMPLEX_BYTES - FLOAT64_BYTES) * factored_entries))
        else:
            reduced_operators = ('frequency response mass, loss and reduced K / loss / M (float64 CSR)',
                                 2 * csr_bytes + 3 * coupled_csr)
        operator_copy = ('frequency response complex operator and its factor copy', 2 * complex_csr)
        summed = ('frequency response summed pattern and its aligned complex / mass values', 2 * complex_csr)
        vectors = ('frequency response solution, rhs and product vectors (complex)', 6 * _COMPLEX_BYTES * factored)
        film_copies = padded_pencil_items(context.physics_spec, entries, FLOAT64_BYTES,
                                          _lossy_response(settings_values, context))
        host_items.extend([reduced_operators, operator_copy, summed, vectors, *film_copies])
        parts['assembled'] += [reduced_operators, summed, *film_copies]
        parts['factor'].append(operator_copy)
        parts['solve'].append(vectors)
        if host_factor:   # real for a lossless pencil without a resistive load or frequency term (K kept real)
            complex_factor = _complex_response_factor(settings_values, context, viscoelastic)
            factor_items = host_factor_items(linear_back_end,
                                             ('complex' if complex_factor else 'real')
                                             + ' SuperLU factor of the pencil (heuristic)',
                                             (2 if complex_factor else 1) * factor_bytes, factored,
                                             factored_entries, complex_values=complex_factor, fill=fill)
            host_items.extend(factor_items)
            parts['factor'] += factor_items
        parts['reduced'] = reduced_sweep_memory_items(context, factored, factored_entries)   # adaptive / modal
        host_items.extend(parts['reduced'])
    elif iterative:
        held, passing, setup, solving = iterative_memory(settings_values, mesh, factored, factored_entries, on_gpu)
        run_items += held
        host_items.extend(passing)
        parts['factor'] += setup
        parts['solve'] += solving
    elif host_factor:
        what = 'the coupled operator' if piezoelectric else 'K'
        # piezoelectric: the coupled operator is real symmetric indefinite (LDL^T on MUMPS / PARDISO as well)
        factor_items = host_factor_items(linear_back_end, f'SuperLU factor of {what} (float64, heuristic)',
                                         factor_bytes, factored, factored_entries, fill=fill)
        host_items.extend(factor_items)
        parts['factor'] += factor_items
    estimate = MemoryEstimate.from_items(device_items, host_items=host_items, run_items=run_items,
                                         transient_items=transient_items, **cudss_external(factors))
    method = _tetrahedra_method(settings_values, context, parts, viscoelastic_steps, unknowns=factored,
                                entries=factored_entries, scalar_dofs=scalar_dofs, viscoelastic=viscoelastic)
    return with_method(estimate, method, given=(*host_items, *run_items, *transient_items))


def _tetrahedra_method(settings_values, context, parts, viscoelastic_steps, *, unknowns, entries, scalar_dofs,
                       viscoelastic, eigen=None):
    """SolveMethod of the tetrahedra solid's study (definition_methods) over the item tuples of its steps (`parts` of
    _tetrahedra_memory_estimate; viscoelastic_steps: split_viscoelastic_items): the static direct solve of the 'linear'
    job (geometric nonlinearity: the Newton ramp), the modal pencil of the 'eigen' job after an optional static state
    (eigen: its pencil facts), or the frequency response on the 'linear' job. No assembly is priced by the run-time
    recipe (its role recipes only)."""
    study = context.spec.study.type
    piezoelectric = bool(settings_values.get('piezoelectric'))
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    element = 'tet2' if order == 'quadratic' else 'tet1'   # the elastic_element picture
    formulation = formulation_of(piezoelectric=piezoelectric)
    where = (f'The displacements sit on the {scalar_dofs:,} nodes of the {order} tetrahedra: {unknowns:,} unknowns'
             + (' with the electric potential' if piezoelectric else '') + '. The build assembles the stiffness matrix '
             'on the processor.')
    assembled = item_labels(parts['assembled']) + tuple(viscoelastic_steps['assemble'])
    outputs = item_labels(parts['outputs']) + tuple(viscoelastic_steps['fields'])
    back_end = linear_back_end(context, unknowns)
    nonlinear = _newton_static(settings_values)
    before = ()
    prestressed = bool(settings_values.get('stress_stiffening')) or bool(settings_values.get('geometric_nonlinearity'))
    pencil_study = eigen is not None or study == FREQUENCY_RESPONSE_STUDY
    if parts['static'] or parts['stiffened'] or (prestressed and pencil_study):   # before the pencils
        with_loads = study != FREQUENCY_RESPONSE_STUDY
        before = prestress_steps(back_end, with_loads=with_loads,
                                 static=item_labels(parts['static']), static_work=(TANGENT_ITEM, DEVICE_TANGENT_ITEM),
                                 stiffened=item_labels(parts['stiffened']),
                                 refused=_static_refusal(settings_values, context),
                                 solved=_static_state_solved(dict(settings_values, stress_stiffening=prestressed),
                                                             context, with_loads),
                                 nonlinear=nonlinear, load_steps=int(settings_values.get('load_steps') or 1),
                                 iterations_per_step=_NEWTON_ITERATIONS_PER_STEP,
                                 tangent_update=settings_values.get('tangent_update', 'every_iteration'))
    if eigen is not None:
        device_transient, device_host, device_factors = parts['device'] or ((), (), ())
        device_factor, device_applied = split_eigen_items(device_transient)
        basis_item, shapes_item = parts['eigen_host']
        text = (' Piezoelectric: the electric potential of every node joins the unknowns; voltage electrodes are '
                'short-circuited.' if piezoelectric else '')
        if _lossy_pencil(settings_values, context):
            text += ' The loss factor makes the stiffness complex.'
        periodic = bool(_periodic_axes(settings_values))
        if periodic:
            text += ' The periodic faces are tied with the Bloch phase.'
        n_wanted, n_basis = eigen_basis_counts(context, unknowns, eigen['rigid_motions'], eigen['pml'])
        return modal_method(
            context, unknowns=unknowns, row_entries=entries // max(unknowns, 1),
            target_frequency=settings_values.get('target_frequency', 0.0), n_resonances=modal_resonance_count(context),
            factorization=eigen_factorization(context.solvers, unknowns, _trivial_bloch_phase(settings_values)),
            symmetric=_trivial_bloch_phase(settings_values),
            lanczos=not eigen['complex'], krylov_schur=eigen['basis_on_device'],
            basis_on_device=eigen['basis_on_device'], n_wanted=n_wanted, n_basis=n_basis, matrices_text=text,
            matrix_terms=('bloch',) if periodic else (), rigid_motions=eigen['rigid_motions'], pml=eigen['pml'],
            assembled=assembled, before=before,
            factor=item_labels(parts['factor'], device_host, device_factors) + device_factor,
            applied=device_applied, basis=() if eigen['basis_on_device'] else item_labels([basis_item]),
            eigenvectors=item_labels([basis_item] if eigen['basis_on_device'] else (), parts['other_shifts']),
            mode_shapes=item_labels([shapes_item]) + outputs, sort_work=(SQUEEZE_FILM_ITEM, BAND_ITEM, KERR_ITEM),
            set_up=where,
            element=element, formulation=formulation)
    if study == FREQUENCY_RESPONSE_STUDY:
        text = ' Mixed formulation: the pressure joins the unknowns.' if viscoelastic.mixed else ''
        if viscoelastic.active:
            text += ' Viscoelastic materials add terms that change with the frequency.'
        return response_method(
            context, unknowns=unknowns, role='linear', back_end=back_end, matrices_text=text, assembled=assembled,
            assembly_also=VISCOELASTIC_WORK['assemble'], before=before,
            factor=item_labels(parts['factor']) + tuple(viscoelastic_steps['factorise']),
            factor_also=VISCOELASTIC_WORK['factorise'], solve=item_labels(parts['solve']),
            reduced=item_labels(parts['reduced'][:3]), modes=item_labels(parts['reduced'][3:]), outputs=outputs,
            outputs_also=VISCOELASTIC_WORK['fields'], set_up=where, element=element,
            formulation=formulation_of(piezoelectric=piezoelectric, viscoelastic=viscoelastic))
    refactorised = stiffness_follows_state(context) or study == OPTIMIZATION_STUDY   # each design has its own
    if nonlinear:
        solve_steps = newton_steps(back_end, load_steps=int(settings_values.get('load_steps') or 1),
                                   iterations_per_step=_NEWTON_ITERATIONS_PER_STEP,
                                   tangent=item_labels(parts['newton']),
                                   tangent_work=(TANGENT_ITEM, DEVICE_TANGENT_ITEM),
                                   factor=item_labels(parts['factor']), solve=item_labels(parts['solve']),
                                   tangent_update=settings_values['tangent_update'])
    elif iterative_solid(context.solvers):
        solve_steps = iterative_steps(context, settings_values, unknowns=unknowns, setup=item_labels(parts['factor']),
                                      iterate=item_labels(parts['solve']), refactorised=refactorised)
    else:
        solve_steps = direct_static_steps(back_end, factor=item_labels(parts['factor']),
                                          solve=item_labels(parts['solve']), refactorised=refactorised)
    return static_method(unknowns=unknowns, row_entries=entries // max(unknowns, 1), solve_steps=solve_steps,
                         assembled=assembled, coupled=coupled_solid(context), outputs=outputs, set_up=where,
                         element=element, formulation=formulation)


def _zero_hold(value) -> bool:
    """True for a held component the tensor system needs no held_values for: empty (free) or a literal 0."""
    return value is None or value == '' or (isinstance(value, (int, float)) and value == 0)


def _memory_estimate(settings_values, mesh, context):
    """MechanicsFields3D plus the window ElasticSystem3D counted from its allocations (a tetrahedron mesh:
    _tetrahedra_memory_estimate; a background solid of StudySpec.solved_physics: as stationary)."""
    settings_values = bloch_memory_settings(settings_values, context)
    context = background_context(context, context.physics_spec)
    if mesh.kind == TETRAHEDRON_MESH:
        return _tetrahedra_memory_estimate(settings_values, mesh, context)
    precision = linear_solver_precision(context)
    mixed = linear_solver_mixed(context)   # float64 system, float32 inner CG
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    elements, nodes = _window_counts(mesh)
    dofs = 3 * nodes
    # MechanicsFields3D keeps the inputs only; the outputs are computed on read (solver3d output: one full-grid float32
    # array at a time, its window temporary of the thermal strains at the show), and with a temperature input (a
    # temperature_change feature or the thermal-strain coupling) the shown solve's free thermal strains are kept
    n_fields = len(INPUT_ARRAYS_3D)
    thermal = (any(feature.enabled and feature.type == 'temperature_change'
                   for feature in context.physics_spec.features)
               or any(coupling.enabled and coupling.type == THERMAL_STRAIN_COUPLING
                      and coupling.target == context.physics_spec.name for coupling in context.spec.couplings))
    fields = MemoryEstimate.from_items(
        ((f'input fields ({n_fields} x float32)', n_fields * FLOAT32_BYTES * int(mesh.n_cells)),),
        run_items=(('shown free thermal strains (3 x solve dtype per window cell)',
                    3 * value_bytes * elements),) if thermal else (),
        transient_items=(('solid output read', 'one cell-centre output computed on read (float32, full grid)',
                          FLOAT32_BYTES * int(mesh.n_cells)),))
    # unknown, load, rhs, CG unknown (+ applied load with a boundary_load, + held values with a prescribed displacement
    # other than 0: no u_fix or K u_fix vectors, system3d builds K u_fix per rhs on the CG unknown); the matrix-free
    # PCGSolver workspace
    # (residual, two directions of the fused iteration, product, preconditioned; mixed: float32 + the float64 outer
    # vectors; the fused iteration's block partial sums are negligible)
    multigrid = linear_solver_multigrid(context)   # multigrid3d: no fused iteration (one direction vector)
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    prescribed = any(feature.type in _PRESCRIBING_FEATURES and any(
        not _zero_hold(feature.params.get(name)) for name in _DISPLACEMENTS) for feature in features)
    traction = any(feature.type == 'boundary_load' for feature in features)
    vectors = ((4 + int(prescribed) + int(traction)) * value_bytes * dofs
               + workspace_bytes(dofs, 'mixed' if mixed else SOLVER_PRECISIONS[precision], jacobi=False,
                                 fused=not multigrid))
    masks = 2 * BOOL_BYTES * dofs   # held, free (the rigid-check key is bit-packed on the host)
    blocks = 6 * FLOAT32_BYTES * nodes   # reduced inverse 3 x 3 blocks (kernels3d.PRECONDITIONER_DTYPE)
    # lambda, mu, applied body force (3, with a body_force feature); the physics' solid mask
    body_force = any(feature.type == 'body_force' for feature in features)
    element_arrays = (2 + 3 * int(body_force)) * value_bytes * elements + BOOL_BYTES * elements
    # Lame temporaries (E, nu, products) + solid / range masks; int32 labels, padded copy, node labels; dof masks
    # (+ a float64 solve: the node blocks formed / inverted in float64 before their float32 copy)
    build_extra = ((6 * value_bytes + 2 * BOOL_BYTES + 2 * INT32_BYTES) * elements + INT32_BYTES * nodes
                   + 2 * BOOL_BYTES * dofs + (6 * value_bytes * nodes if value_bytes != FLOAT32_BYTES else 0))
    if context.spec.solver_defaults.backend == 'cpu':
        # numpy kernels3d twins of the assembly's product: 3 differences, 3 gathered sums, the result (node-sized x 3
        # components) and ~30 per-Gauss-point element temporaries (x 3 components for the stacked stresses)
        build_extra += 7 * value_bytes * dofs + 30 * value_bytes * 3 * elements
    items = [('node vectors', vectors), ('dof masks', masks), ('inverse node blocks', blocks),
             ('element arrays', element_arrays)]
    double_cycle = multigrid and not mixed and value_bytes != FLOAT32_BYTES   # float32 V-cycle of a double CG
    if mixed or double_cycle:   # float32 lambda, mu of the inner CG / cycle (the blocks are float32 already)
        items.append(('float32 operator copy (mixed / multigrid)', 2 * FLOAT32_BYTES * elements))
    if double_cycle:
        items.append(('float32 cycle output (double multigrid)', FLOAT32_BYTES * dofs))
    transient_items = []   # freed when their re-assembly / eigen solve ends
    # the item tuples of each solve step (_tensor_method builds the SolveMethod from them)
    parts = {'assembled': [], 'setup': [], 'applied': [], 'basis': [], 'modes': []}
    if stiffness_follows_state(context):
        transient_items.append(('stiffness re-assembly', 'stiffness re-assembly (state-dependent stiffness)',
                                8 * value_bytes * elements))
        parts['assembled'].append(transient_items[-1])
    host_items = ()
    if multigrid:   # BrickMultigrid levels (float32 cycle at every precision) and its per-assembly build
        items.append(('multigrid levels (vectors, coarse operators, transfers, coarsest inverse)',
                      hierarchy_bytes(_window_shape(mesh), FLOAT32_BYTES)))
        # float64 lambda x V, mu x V, V and the solid mask of the fine level while the level means are formed
        transient_items.append(('multigrid build', 'multigrid build (float64 volume-weighted Lame values)',
                                (3 * FLOAT64_BYTES + BOOL_BYTES) * elements))
        parts['setup'].append(transient_items[-1])
    block = _block_eigen_values(context)
    if context.spec.study.type == EIGENFREQUENCY_STUDY and block is not None:
        # system3d._lowest_modes_block: density copies (+ float32), the block stores (block_eigen.block_bytes), the
        # float32 operator copies when the linear solver keeps none (mixed), a private multigrid hierarchy when the
        # linear solver has none (preconditioner multigrid) and the BlockCycle work rows of the block
        from ...solvers.block_eigen import block_bytes, block_size
        n_wanted = max(min(modal_resonance_count(context), dofs - 1), 1)
        mixed_block = block['precision'] == 'mixed'
        eigen_bytes = ((2 * FLOAT64_BYTES + BOOL_BYTES + FLOAT32_BYTES) * elements
                       + block_bytes(dofs, n_wanted, block['guard_vectors'], block['precision']))
        if mixed_block and not (mixed or double_cycle):
            eigen_bytes += 2 * FLOAT32_BYTES * elements   # float32 lambda, mu (the blocks are float32 already)
        if block['preconditioner'] == 'multigrid':
            eigen_bytes += block_cycle_bytes(_window_shape(mesh), block_size(n_wanted, block['guard_vectors']),
                                             FLOAT32_BYTES)
            if not multigrid:
                eigen_bytes += hierarchy_bytes(_window_shape(mesh), FLOAT32_BYTES)
                host_items = (('multigrid coarsest build (float64, transient)',
                               coarsest_host_bytes(_window_shape(mesh))),)
                parts['applied'] += host_items
        transient_items.append((EIGEN_SOLVE_PHASE, 'block eigen solve (search block, products, copies)', eigen_bytes))
        vectors = (f'eigenvectors ({n_wanted} x float64)', n_wanted * FLOAT64_BYTES * dofs)
        shapes = (f'mode shapes ({modal_kept_count(context)} x float64)',
                  modal_kept_count(context) * FLOAT64_BYTES * dofs)
        host_items = tuple(host_items) + (vectors, shapes)
        parts['applied'].append(transient_items[-1])
        parts['basis'].append(vectors)
        parts['modes'].append(shapes)
    elif context.spec.study.type == EIGENFREQUENCY_STUDY:
        # density copy + masked copy, massless mask; free-dof index (int32), Lanczos vector, per-step upload and gather
        transient_items.append((EIGEN_SOLVE_PHASE, 'eigen solve vectors', (2 * FLOAT64_BYTES + BOOL_BYTES) * elements
                                + (INT32_BYTES + 3 * FLOAT64_BYTES) * dofs))
        basis, shapes = _eigen_host_items(context, dofs)
        host_items = (basis, shapes)
        parts['applied'].append(transient_items[-1])
        parts['basis'].append(basis)
        parts['modes'].append(shapes)
    if multigrid:
        host_items = tuple(host_items) + (('multigrid coarsest build (float64, transient)',
                                           coarsest_host_bytes(_window_shape(mesh))),)
        parts['setup'].append(host_items[-1])
    system = MemoryEstimate.from_items(items, build_extra=build_extra, host_items=host_items,
                                       transient_items=transient_items)
    method = _tensor_method(context, parts, dofs=dofs, nodes=nodes, block=block)
    return with_method(combine((fields, system)), method, given=(*host_items, *transient_items))


def _tensor_method(context, parts, *, dofs, nodes, block):
    """SolveMethod of the tensor solid's study (definition_methods) over the item tuples of its steps (`parts` of
    _memory_estimate): the matrix-free CG of the 'linear' job, or the lowest modes of the 'eigen' job (its Lanczos
    applying a CG solve per round, or block_eigen)."""
    resolved = (context.solvers or {}).get('linear')
    values = {} if resolved is None else resolved.values
    set_up = (f'The displacements sit on the {nodes:,} nodes of the bricks: {dofs:,} unknowns, three per node. No '
              'stiffness matrix is stored: the build keeps the stiffness of every cell.')
    n_resonances = modal_resonance_count(context)
    if context.spec.study.type == EIGENFREQUENCY_STUDY and block is not None:
        return block_modes_method(context, unknowns=dofs, n_resonances=n_resonances,
                                  preconditioner=block.get('preconditioner', ''),
                                  assembled=item_labels(parts['assembled']),
                                  multigrid_setup=item_labels(parts['setup']),
                                  applied=item_labels(parts['applied']), basis=item_labels(parts['basis']),
                                  mode_shapes=item_labels(parts['modes']), set_up=set_up)
    if context.spec.study.type == EIGENFREQUENCY_STUDY:
        n_wanted, n_basis = eigen_basis_counts(context, dofs)
        return lowest_modes_method(context, unknowns=dofs, n_resonances=n_resonances, n_wanted=n_wanted,
                                   n_basis=n_basis, linear_values=values, assembled=item_labels(parts['assembled']),
                                   multigrid_setup=item_labels(parts['setup']),
                                   applied=item_labels(parts['applied']), basis=item_labels(parts['basis']),
                                   mode_shapes=item_labels(parts['modes']), set_up=set_up)
    return static_method(unknowns=dofs, row_entries=0, matrix_free=True,
                         solve_steps=cg_steps(values, unknowns=dofs, matrix_free=True,
                                              multigrid_setup=item_labels(parts['setup']), dimensions=3),
                         assembled=item_labels(parts['assembled']), coupled=coupled_solid(context), set_up=set_up,
                         element='brick')


def _block_eigen_values(context):
    """Resolved values of the 'eigen' role when it is a block_eigen node (MemoryContext / TimeContext solvers), else
    None."""
    resolved = (context.solvers or {}).get('eigen')
    return resolved.values if resolved is not None and resolved.solver_type.name == 'block_eigen' else None


def _eigen_host_items(context, dofs, rigid_motions=0, pml=False, basis_on_device=False):
    """Host items of ElasticSystem3D.lowest_modes / the tetrahedra ModalPencil: the Lanczos basis and eigenvectors
    (eigsh ncv; basis_on_device: the device Krylov-Schur holds the basis, the eigenvectors stay), ARPACK work vectors,
    the free-dof index copy and the kept mode shapes (float64 over every dof); rigid_motions asked on top (pml: the
    shell doubles the asked eigenvalues, ModalPencil._n_wanted)."""
    n_wanted, n_basis = eigen_basis_counts(context, dofs, rigid_motions, pml)
    n_resonances = modal_kept_count(context)   # several targets / a band keep more mode shapes
    basis = ((f'eigenvectors ({n_wanted} vectors; the basis is on the device)', n_wanted * FLOAT64_BYTES * dofs)
             if basis_on_device else
             (f'Lanczos basis + eigenvectors ({n_basis} + {n_wanted} vectors)',
              (n_basis + n_wanted + 4) * FLOAT64_BYTES * dofs))
    return (basis, (f'mode shapes ({n_resonances} x float64)', n_resonances * FLOAT64_BYTES * dofs))


def _support_memory(values, n_selected_cells, mesh):
    """Held dof mask kept per support feature for its reaction; build extra: one face mask and the union."""
    if mesh.kind == TETRAHEDRON_MESH:   # host (n_dofs, 3) masks on the full P2 map (an upper figure for P1)
        return MemoryEstimate.from_items(host_items=(('held dof mask', 3 * BOOL_BYTES * (int(mesh.n_nodes)
                                                                                     + int(mesh.n_edges))),))
    _, nodes = _window_counts(mesh)
    dof_mask = 3 * BOOL_BYTES * nodes
    return MemoryEstimate.from_items((('held dof mask', dof_mask),), build_extra=2 * dof_mask)


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation on mesh_kind (no extra problems: validation and the run cover the rest)."""
    if mesh_kind == TETRAHEDRON_MESH:
        order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
        return (f'Finite elements on tetrahedra ({order} elements), solved with a direct solver. Vibration modes '
                'are searched near the eigenfrequency target. Supports, loads and electrodes may also act on the faces '
                'of drawn objects. Piezoelectric solids solve the deformation and the electric potential together, in '
                'static solves, vibration modes and frequency responses. Periodic faces make the model one cell of a '
                'periodic structure for band diagrams. A thin gas film under a flat face or beside sliding faces '
                'damps the vibration modes and the frequency response.', [])
    return ('Brick elements on the rectangular cells, solved iteratively. Vibration modes: the lowest ones only (no '
            'target). Supports and loads act on the outer faces only. No anisotropic or piezoelectric materials.', [])


# ---- electrode features (piezoelectric on, tetrahedra) ----
_ELECTRODE_PARAMS = (
    Param('connection', 'choice', 'voltage', label='Connection', choices=_ELECTRODE_CONNECTIONS,
          choice_labels=(('voltage', 'Fixed voltage'), ('floating', 'Floating (isolated)'),
                         ('resistive_load', 'Resistor to ground')),
          help=f'{ELECTRODE_CONNECTION_HELP} resistive_load: one shared potential V tied to ground through '
               'load_resistance R, j omega Q = -V / R (exp(+j omega t)); eigenfrequency (target_frequency > 0): damped '
               'complex modes, energy_decay_rate = 2 Im omega = kappa_e of a line of impedance R (pencil frozen at the '
               'target, each mode Newton-refined: exact at the target, second order elsewhere); frequency_response: it '
               'loads the driven response; static studies refuse it.',
          tip='Fixed voltage: the electrode is held at the voltage (or shorted to ground in an eigenfrequency study).'
              '\n\nFloating: the electrode is isolated, its voltage follows from the charge on it (open circuit in an '
              'eigenfrequency study).\n\nResistor to ground: the electrode drains through a resistor, which damps the '
              'vibration modes (for example a 50 Ohm transmission line); eigenfrequency and frequency response '
              'studies only.'),
    Param('voltage', 'float', 0.0, label='Voltage', unit='V',
          help=ELECTRODE_VOLTAGE_HELP,
          tip='Voltage applied to the electrode; 0 is ground.'),
    Param('charge', 'float', 0.0, label='Charge', unit='C',
          help='Net free charge on a floating electrode in a static solve (its voltage follows), of the whole one '
               'where a Symmetry plane cuts it; ignored otherwise (eigenfrequency: 0).',
          tip='Electric charge put on an isolated electrode.'),
    Param('load_resistance', 'float', 50.0, label='Load resistance', unit='Ohm', min=0.0,
          visible_if=(('connection', ('resistive_load',)),),
          help='Resistance of a resistive_load electrode to ground, > 0 (typical: 50 Ohm, a matched line); of the '
               'whole electrode where a Symmetry plane cuts it.',
          tip='Resistance between the electrode and ground, for example 50 Ohm for a transmission line.'),
)
_ELECTRODE_RESULT_TEXT = (
    "Result 'table' of the latest static solve or shown mode (per its 1 m peak displacement), row [feature, V, Q] (V, "
    'C), extras V, Q: the potential and the net free charge (Q = -sum of the potential rows of A x over its nodes, the '
    'discrete Gauss law; a driven electrode against ground: Q / V = its capacitance, fringing included; of the whole '
    'electrode where a Symmetry plane cuts it; a mode: the '
    'short-circuit charge of a voltage electrode, the open-circuit voltage of a floating one).')
_ELECTRODE_TEXT = (
    'Piezoelectric only (else ignored, validation warning): one equipotential, connection voltage, floating or '
    'resistive_load. Two electrodes must not share a node (adjacent faces share edge nodes: build error; select both in '
    'one feature). Its nodes keep their supports and loads (a thin film without stiffness).')


# ---- squeeze_film_damping feature (tetrahedra, modal and driven studies; physics/mechanics/squeeze_film.py runtime on
# fem/squeeze_film.py; its triangle twin and slide_film_damping: definition_gas_film) ----
_GAS_COLUMNS_TEXT = (
    'for the mode shape (peak |u| = 1 m): gas_damping c = -Re F [kg/s] and gas_stiffness k = omega Im F [N/m] of the '
    'modal gas force F = int p conj(w) dA per unit modal velocity (both scale with the normalisation squared), '
    'gamma_gas = c / m_eff [1/s] (energy decay rate = linewidth in rad/s), q_gas = omega m_eff / c, m_eff = int rho '
    '|u|^2 dV (gamma_gas, q_gas normalisation free)')
_SQUEEZE_FILM_PARAMS = (
    *SQUEEZE_FILM_GAS_STATE_PARAMS,   # gap, gas state and etch holes (model.definition_gas_film)
    *FILM_MODEL_PARAMS,
    Param('gap_side', 'choice', 'auto', label='Gap side', choices=GAP_SIDES,
          help='Side of the solid the gap is on: auto = the selected outer face (gap outside the window); domain '
               'objects: the outward normal (z_lo: bottom of a plate over a substrate, z_hi: under a lid); their '
               'interface faces flat on that plane, beside a solid element, facing that side, on the outermost such '
               'plane form the footprint.',
          tip='Where the gap is, seen from the solid: auto uses the selected domain face; for a drawn object choose '
              'the side of the object facing the wall (for example the bottom).'),
    Param('vents', 'choice', 'all', label='Vented rim', choices=VENT_CHOICES,
          choice_labels=(('all', 'Whole rim vented'), ('window_sealed', 'Sealed where it touches the domain boundary'),
                         ('x_sealed', 'Sealed on the x boundary planes'),
                         ('y_sealed', 'Sealed on the y boundary planes'),
                         ('z_sealed', 'Sealed on the z boundary planes'), ('none', 'Closed (no vent)')),
          help='Rim edges venting to the ambient (p = 0; the others sealed, no flux): all; window_sealed = those on '
               'the domain boundary planes sealed (mirror planes of a half / quarter model); x_sealed / y_sealed / '
               "z_sealed = only those on that axis' boundary planes sealed (e.g. a strip vented on two sides); none = "
               'a closed film (needs ambient_pressure > 0, a gas spring, or etch holes). Read by film_model reynolds.',
          tip='Where the gas can escape from the gap. Edges on a symmetry plane of a half or quarter model must be '
              'sealed.'),
)
SQUEEZE_FILM_FEATURE = FeatureType(
    _SQUEEZE_FILM, 'Squeeze-film damping', 'monitor', 'boundary', params=_SQUEEZE_FILM_PARAMS, result_kind='table',
    summary='Damps the vibration by the thin gas layer between a flat face of the solid and a fixed wall, as in '
            'micromechanical resonators.',
    description=('Gas damping of a thin film (gap H) between one flat face of the solid and a fixed parallel wall, '
                 'in the driven response and per resonance. Selection: one outer face, or '
                 'domain objects with gap_side (curved or stepped: build error). On the footprint (P2 triangles of the '
                 'tetrahedron faces) the linearised compressible Reynolds equation div(H^3 / (12 mu_eff) grad p) - (g '
                 '+ j omega H / p_a) p = j omega w is solved, w = -u . n_out the gap opening, p = 0 on vented rim '
                 'edges, no flux on sealed ones, g the leak through etch holes (perforation). frequency_response '
                 '(sweep_method direct or adaptive): p and u are solved together, so the film damps and stiffens the '
                 'response, supports carry the gas force and the resonance Q follows; table per frequency: frequency, '
                 'force_re / _im = int p dA along the opening [N], power taken from the solid [W], pressure_max [Pa]. '
                 'Modal studies: solved per mode for small damping (the modes do not change); '
                 "result 'table', one row per mode: resonance_number, frequency [Hz], "
                 f'effective_mass [kg], gas columns {_GAS_COLUMNS_TEXT}; extras area [m^2], gap [m], surface_elements, '
                 'vent_edges, film_model, mean_free_path, knudsen_number, leak. The Resonance table appends the gas '
                 'columns summed over the enabled films (select each face once). Complex modes (PML, loss, resistive '
                 'loads): Re omega and m_eff = Re(u^H M u); Bloch cells and acoustic couplings in '
                 'frequency_response refuse it; time_dependent ignores it.'),
    apply=_apply_squeeze_film, result=film_result, memory_estimate=_squeeze_film_memory,
    grids=(TETRAHEDRON_MESH,))


def _resonance_table_feature():
    """The shared resonance_table with the squeeze-film columns of the tetrahedra solver."""
    feature = resonance_table_feature('the lowest first on a tensor mesh (target_frequency reads 0), nearest '
                                      'target_frequency first on tetrahedra')
    return replace(feature, grids=_GRIDS, result=_resonance_table_result,
                   description=(f'{feature.description} With {_SQUEEZE_FILM} / {SLIDE_FILM} features the table appends '
                                f"{', '.join(GAS_TABLE_COLUMNS)}: the totals over the enabled films (c, k and gamma "
                                f'add; defined in {_SQUEEZE_FILM}).'))


# ---- mode_shapes feature (tetrahedra; mode_shapes.py, result kind 'mode_shapes') ----
def _apply_mode_shapes(ctx, solver, feature_spec, values, selection):
    from .mode_shapes import ModeShapes   # the surface cache of the feature
    return ModeShapes(values['fields'])


def _mode_shapes_result(session, solver, shapes, feature_spec, options):
    from .mode_shapes import mode_shapes_result
    return mode_shapes_result(solver, shapes)


def _validate_mode_shapes(vctx, physics_spec, feature_spec, values):
    """Error outside the studies running solve_eigenfrequencies (the mesh kind is the FeatureType grids' rule)."""
    study = background_context(vctx, physics_spec).study_type
    if study in MODAL_STUDIES:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"mode_shapes keeps the vibration modes of an {' or '.join(MODAL_STUDIES)} study (the solid runs "
                  f'{study} here): use the eigenfrequency study, or remove the feature')]


_MODE_SHAPES_FIELDS_PARAM = Param(
    'fields', 'choice', 'stress', label='Kept fields', choices=('displacement', 'stress', 'stress_strain'),
    choice_labels=(('displacement', 'Displacement'), ('stress', 'Displacement and stress'),
                   ('stress_strain', 'Displacement, stress and strain')),
    help=('Kept besides the displacement: stress adds the complex modal stress (the web page colours by components, '
          'von Mises, principal stresses, pressure); stress_strain also the strain (components, volumetric strain, '
          'strain energy density); displacement is smallest.'),
    tip=('What the mode animation can colour by besides the displacement: stress (von Mises, principal stresses, '
         'components) and strain (components, strain energy density). Each tensor costs twice the displacement.'))


MODE_SHAPES_FEATURE = FeatureType(
    'mode_shapes', 'Mode shapes', 'monitor', None, result_kind='mode_shapes', params=(_MODE_SHAPES_FIELDS_PARAM,),
    summary=('Keeps the vibration shape of every resonance on the surface of the solid, for each value of a sweep, so '
             'the modes can be animated later (for example beside a phononic band diagram).'),
    description=(
        'Complex surface displacement of every resonance of the last eigenfrequency (or optomechanics) solve; one '
        'result per sweep value (Results.sweep_result). Surface = faces with exactly one solid window element '
        '(stiffness: youngs_modulus or c11). Quadratic: nodes = vertices and edge midpoints of each face, split into 4 '
        'triangles; linear: vertices and faces as they are; triangles counter-clockwise seen from outside. Result '
        "'mode_shapes': nodes (n, 3) m, triangles (m, 3), resonance_number / frequency [Hz] / q_factor (NaN "
        'undamped) in resonance_table order, displacement_re / _im (r, n, 3) float32 m (peak node |u| = 1 m, its '
        'largest component real positive; real modes _im = 0), bloch_k (3,) rad/m (0 off periodic axes), periodic '
        '(3,) 0 / 1, period (3,) m, window (6,) m (low and high corner, no PML shell), '
        'phase_convention (the neighbour cell at x + L = this times exp(-j k L), time exp(+j '
        'omega t)), density (n,) kg/m^3 (node mean; at an outline between two materials every element has nodes and '
        'values of its own). fields stress adds stress_re / _im (r, n, 6) float32 Pa and, '
        'piezoelectric, potential_re / _im (r, n) V; stress_strain also strain_re / _im (r, n, 6): components xx, yy, '
        'zz, xy, xz, yz (tensor shear), the node averages the selected mode shows (no thermal part, no initial '
        'stress), in the displacement normalisation and phase. Size ~ r x n x 24 bytes for the displacement, 48 more '
        'per tensor. A GUI Compute and a run for a web page (run --html, api.run(html=True)) add one (default fields) '
        "when the model has none; other headless runs keep only the model's features."),
    apply=_apply_mode_shapes, result=_mode_shapes_result, validate=_validate_mode_shapes, grids=(TETRAHEDRON_MESH,),
    gui_run_studies=MODAL_STUDIES)


# ---- type ----
_FEATURES = (
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary', result_kind='table',
                point_advice=POINT_HOLD_ADVICE,
                summary='Clamps the selected domain faces: they cannot move in any direction.',
                description=f'u_x = u_y = u_z = 0. {_FACE_ONLY_TEXT} {LAYER_EDGE_TEXT} {_SUPPORT_RESULT_TEXT}',
                apply=_apply_fixed, result=_support_result, memory_estimate=_support_memory, grids=_GRIDS),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False,
                params=(CONTINUE_IN_PML_PARAM,), result_kind='table',
                summary='Lets the selected domain faces slide along themselves but not move away from or into the '
                        'domain. For a mirror-symmetric model use Symmetry, which holds the same and unfolds the '
                        'results.',
                description='Normal displacement 0 (u_x on x faces, u_y on y, u_z on z), tangential free (zero shear '
                            'traction); the Symmetry feature holds the same and makes the face a model mirror plane '
                            '(warning on a face of a crystal not mirror symmetric there). Rollers on one x, one y and '
                            f'one z face hold a solid. {_OUTER_FACES_TEXT} {_SUPPORT_RESULT_REF}',
                apply=_apply_roller, result=_support_result, validate=_validate_roller,
                memory_estimate=_support_memory, grids=_GRIDS),
    FeatureType(SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                result_kind='table',
                summary='Makes the selected domain faces mirror planes, so only half (or a quarter, an eighth) of a '
                        'structure that is the same on both sides of them needs to be drawn.',
                description='Even mirror plane on outer faces (x_lo ... z_hi): the face is held as by a Roller (normal '
                            'displacement 0, zero shear traction), the mirror image of a body deforming '
                            'symmetrically about it, and becomes a model mirror plane (core.mirror). '
                            + SYMMETRY_HELP.format(
                                cuts=CUTS_HELP,
                                own_results=', squeeze-film gas_damping / gas_stiffness (gamma_gas and q_gas are '
                                            'ratios: unfolded) and the mode_shapes surface (the plane face '
                                            'included), the duffing_coefficients table (modal_mass, '
                                            'modal_stiffness, the quadratic / cubic coefficients and samples; x 2 per '
                                            'plane unfolded, kappa and critical_amplitude are unfolded) and the '
                                            'duffing_response drive_force',
                                own_errors=', an optomechanical_coupling with em_fdfd_bor optics (its rings about '
                                           'the optical axis need the whole body; em_fdfd_3d optics take the '
                                           'mirrored model, the optics mirroring the same plane), a squeeze film whose gap side is the plane; at run time a '
                                           'squeeze film whose rim on the plane is vented (vents must seal that '
                                           "axis: 'window_sealed', '<axis>_sealed' or 'none')")
                            + f' {_OUTER_FACES_TEXT} {_SUPPORT_RESULT_TEXT}',
                apply=_apply_roller, result=_support_result, validate=_validate_symmetry,
                memory_estimate=_support_memory, grids=_GRIDS),
    FeatureType('displacement', 'Displacement', 'boundary_condition', 'boundary',
                point_advice=POINT_HOLD_ADVICE,
                params=timed(following(tuple(displacement_param(f'u_{axis}', axis) for axis in _AXES))),
                result_kind='table',
                summary='Moves the selected domain faces by a given displacement, for example to stretch a sample.',
                description='Prescribed u_x, u_y and / or u_z; an empty component stays free (all empty: validation '
                            'error). A later support on the same component sets its value (warning). '
                            f'{_FACE_ONLY_TEXT} {LAYER_EDGE_TEXT} {_SUPPORT_RESULT_REF}',
                apply=_apply_displacement, result=_support_result, validate=_validate_displacement,
                memory_estimate=_support_memory, grids=_GRIDS),
    FeatureType('fixed_domain', 'Fixed (domain)', 'domain_condition', 'domain', result_kind='table',
                summary='Holds the selected domains rigidly in place, like a substrate or a rigid clamp.',
                description='u_x = u_y = u_z = 0 on every corner node of the selected cells (tetrahedra: every node of '
                            'the selected elements): a rigid region clamped to the solid around it, whatever its own '
                            f'stiffness. {_SUPPORT_RESULT_REF}',
                apply=_apply_fixed_domain, result=_support_result, memory_estimate=_support_memory, grids=_GRIDS),
    FeatureType('prescribed_displacement_domain', 'Prescribed displacement (domain)', 'domain_condition', 'domain',
                params=timed(following(tuple(replace(displacement_param(f'u_{axis}', axis),
                                                     tip=f'Displacement along {axis} the selected domains are held '
                                                         'at; empty leaves this direction free.')
                                             for axis in _AXES))),
                result_kind='table',
                summary='Holds chosen displacement components of the selected domains, for example the in-plane '
                        'motion of a film while it may still deflect.',
                description='Prescribed u_x, u_y and / or u_z on every corner node of the selected cells (tetrahedra: '
                            'every node of the selected elements); an empty component stays free (all empty: '
                            'validation error), e.g. u_x = u_y = 0, u_z free for a no-slip film. Held so through its '
                            'whole thickness a solid cannot rotate its cross-sections: bending turns into transverse '
                            'shear and, with geometric nonlinearity, membrane stretching is partly relieved by '
                            "thickness change (not a shell model's no-slip mid-surface). A later support on the same "
                            f'component sets its value. {_SUPPORT_RESULT_REF}',
                apply=_apply_prescribed_displacement_domain, result=_support_result, validate=_validate_displacement,
                memory_estimate=_support_memory, grids=_GRIDS),
    FeatureType('boundary_load', 'Boundary load', 'boundary_condition', 'boundary',
                params=timed(following((Param('t_x', 'float', 0.0, label='Traction x', unit='Pa',
                              help='Along +x (a pressure p pushing into x_hi: t_x = -p).',
                              tip='Force per area along x on the face; on the x_hi face a negative value pushes into '
                                  'the domain.'),
                        Param('t_y', 'float', 0.0, label='Traction y', unit='Pa',
                              help='Along +y (a pressure p on y_hi: t_y = -p).',
                              tip='Force per area along y on the face.'),
                        Param('t_z', 'float', -1e6, label='Traction z', unit='Pa',
                              help='Along +z (a pressure p on z_hi: t_z = -p). Typical 1e5-1e8.',
                              tip='Force per area along z on the face; on the top face a negative value presses down.'
                                  '\n\nTypical 0.1 to 100 MPa.'),
                        Param('pressure', 'float', 0.0, label='Pressure', unit='Pa',
                              help='Along the inward normal of the surface at every point (p > 0 pushes into the '
                                   'solid), added to t_x, t_y, t_z: set t_z = 0 for a pressure alone. On an object: '
                                   'only its faces with the solid on exactly one side (a hole: its wall); undeformed '
                                   'normals and areas, also with geometric_nonlinearity (a dead load, no follower).',
                              tip='Presses perpendicular to the surface everywhere, also on a curved wall of a hole. '
                                  'Positive pushes into the solid.\n\nSet the tractions to 0 for a pressure alone.')))),
                summary='Applies a force per area or a pressure on the selected faces.',
                description='Traction (t_x, t_y, t_z) in model axes plus a pressure along the inward normal on outer '
                            'faces as consistent nodal forces [N]; on tetrahedra also on domain objects (their '
                            'interface faces: a traction between two solid elements is a sheet force on both, a '
                            'pressure skips those faces and is a build error with no other; a tensor mesh refuses '
                            'objects). On curved elements (geometry_order 2, quadratic) the normal and area are those '
                            'of the curved face at every point. Several add; on a held component it only enters the '
                            f'reaction. {CUT_TEXT}',
                apply=_apply_boundary_load, grids=_GRIDS),
    FeatureType('body_force', 'Body force', 'domain_condition', 'domain',
                params=timed(following((Param('f_x', 'float', 0.0, label='Body force x', unit='N/m^3',
                              field_dependent=True, help='Along +x (may use z too).',
                              tip='Force per volume along x, for example from an acceleration.'),
                        Param('f_y', 'float', 0.0, label='Body force y', unit='N/m^3', field_dependent=True,
                              help='Along +y (may use z too).',
                              tip='Force per volume along y.'),
                        Param('f_z', 'float', -2.16e4, label='Body force z', unit='N/m^3', field_dependent=True,
                              help='Along +z (may use z too); gravity along -z is -rho g (silica -2.16e4).',
                              tip='Force per volume along z; gravity is minus density times 9.81.')))),
                summary='Applies a force per volume throughout the selected domains, such as gravity.',
                description='Body force density on the selected cells as consistent nodal forces (tetrahedra: f per '
                            'element at its centroid); void cells drop it. Several add; the coupled slots body_force_x '
                            '/ _y / _z are separate.',
                apply=partial(apply_body_force, names=_BODY_FORCES), grids=_GRIDS),
    FeatureType('temperature_change', 'Temperature change', 'domain_condition', 'domain',
                params=(Param('delta_T', 'float', 10.0, label='Temperature change', unit='K', field_dependent=True,
                              help='Temperature above the stress-free state (several add); thermal strain alpha '
                                   'delta_T; may use z too.',
                              tip='How much warmer the selected domains are than when they were stress free.'),),
                summary='Heats the selected domains by a given amount without a heat physics, so that they expand.',
                description='Temperature change for thermal strain without a heat physics (field temperature_rise_ext, '
                            f'added to the coupled temperature_rise of {THERMAL_STRAIN_COUPLING}).',
                apply=apply_temperature_change, grids=_GRIDS),
    FeatureType('solid_probe', 'Solid probe', 'probe', 'point',
                params=(Param('component', 'choice', 'u_abs', label='Quantity',
                              choices=_PROBE_CHOICES,
                              choice_labels=tuple((name, _PROBE_INFOS[name].label) for name in _PROBE_CHOICES),
                              help='Sampled field (its unit); electric_* (0 without piezoelectric) and *_energy_density '
                                   'on tetrahedra only, the velocity v_* and acceleration a_* of time_integration '
                                   'newmark / generalized_alpha only.',
                              tip='Quantity recorded at the point.'),),
                object_kinds=('point',), max_entities=1, result_kind='timeseries',
                summary='Records a displacement, strain or stress at a point after every solve.',
                description='Samples one output field at the point per re-solve, stationary iteration or end-of-run '
                            'flush (t = 0 in a stationary study): the containing cell on a tensor mesh (z: its z '
                            'param, mid-height when unset), the nodal field on tetrahedra (strain / stress '
                            'node-averaged; on a material outline the side of larger magnitude, with a warning).',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=_GRIDS),
    frequency_probe_feature(_apply_frequency_probe, ('u_x', 'u_y', 'u_z'), (TETRAHEDRON_MESH,)),
    _resonance_table_feature(),
    buckling_table_feature((TETRAHEDRON_MESH,)),
    electrostatic_transducer_feature((TETRAHEDRON_MESH,)),
    safety_factor_feature(_GRIDS),
    spring_support_feature(TETRAHEDRON_MESH, _AXES),
    elastic_layer_feature(TETRAHEDRON_MESH),
    *fatigue_features(TETRAHEDRON_MESH, 3, _GRIDS),
    *frame_features(TETRAHEDRON_MESH, 3),
    *modal_response_features(TETRAHEDRON_MESH, 3),
    *process_features(TETRAHEDRON_MESH, 3),
    rigid_connector_feature(TETRAHEDRON_MESH, 3),
    effective_properties_feature(),
    *reduced_model_features(TETRAHEDRON_MESH, 3),
    MODE_SHAPES_FEATURE,
    SQUEEZE_FILM_FEATURE,
    SLIDE_FILM_FEATURE,
    thermoelastic_damping_feature((TETRAHEDRON_MESH,), 'tetrahedra only (a tensor mesh refuses it: matrix-free modes)'),
    mechanical_bath_feature((TETRAHEDRON_MESH,), 'tetrahedra only (a tensor mesh refuses it: matrix-free modes; no '
                                                 'piezoelectric solid with temperature_physics)'),
    feedback_cooling_feature((TETRAHEDRON_MESH,)),
    electromechanical_coupling_feature((TETRAHEDRON_MESH,)),
    mode_energy_feature((TETRAHEDRON_MESH,)),
    transducer_feature((TETRAHEDRON_MESH,)),
    *duffing_features((TETRAHEDRON_MESH,), 'tetrahedra only (a tensor mesh has no geometric nonlinearity)'),
    band_dispersion_feature(),
    kerr_coefficients_feature(),
    FeatureType('electrode', 'Electrode', 'boundary_condition', 'boundary', params=_ELECTRODE_PARAMS,
                result_kind='table',
                summary='Puts an electrode on the selected faces of a piezoelectric solid: a fixed voltage, ground, or '
                        'an isolated electrode.',
                description='Electrode on outer faces and domain objects (their interface and outer boundary faces): '
                            f'every node, edges and corners included. {_ELECTRODE_TEXT} {_ELECTRODE_RESULT_TEXT}',
                apply=_apply_electrode, result=partial(electrode_result, charge_unit='C'), grids=(TETRAHEDRON_MESH,)),
    FeatureType('electrode_domain', 'Electrode (domain)', 'domain_condition', 'domain', params=_ELECTRODE_PARAMS,
                result_kind='table',
                summary='Makes the selected domains (for example a drawn metal film) one electrode of a piezoelectric '
                        'solid.',
                description='Electrode on every node of the selected elements (a meshed metal electrode: give it '
                            'stiffness and density for mass loading, or none). Rules and result as electrode.',
                apply=_apply_electrode_domain, result=partial(electrode_result, charge_unit='C'),
                grids=(TETRAHEDRON_MESH,)),
    replace(ADMITTANCE_FEATURE, grids=(TETRAHEDRON_MESH,)),
    replace(OPTOMECHANICAL_COUPLING_FEATURE, grids=(TETRAHEDRON_MESH,)),   # em_fdfd_bor / em_fdfd_3d optics
    light_heating_feature((TETRAHEDRON_MESH,)),
    initial_values_feature((TETRAHEDRON_MESH,), 'xyz'),
    *solid_design_features(TETRAHEDRON_MESH, 3),
    point_constraint_feature(TETRAHEDRON_MESH, timed(following(tuple(displacement_param(f'u_{axis}', axis)
                                                                     for axis in _AXES))),
                             _apply_point_constraint, _support_result, _SUPPORT_RESULT_REF),
    *WAVEGUIDE_PORT_FEATURES,   # elastic waveguide ports of the frequency response (definition_ports3d)
)
_FEATURES = with_constant_loads(
    _FEATURES, ('boundary_load', 'body_force', 'temperature_change', ACCELERATION_LOAD, CENTRIFUGAL_LOAD),
    supports=('displacement', 'prescribed_displacement_domain'))

_FIELD_INFOS = (*SolidRenderer3D.field_infos.values(), *DYNAMIC_FIELD_INFOS_3D.values(), *SAFETY_FIELD_INFOS.values(),
                *FATIGUE_FIELD_INFOS.values(), *MODAL_FIELD_INFOS[3].values(), DESIGN_FIELD_INFO)
# state() of the tensor-mesh solver has no electric / energy arrays (rendered as 0) and none holds the derived stress
# measures: not usable in expressions
_STATE_FIELD_INFOS = tuple(info for info in _FIELD_INFOS
                           if info.name not in _TETRAHEDRA_ONLY_FIELDS
                           and not (info.requires_study or info.on_request))
_SLOT_DOCS = {
    'temperature_rise': ('K', f'Coupled temperature above the stress-free state ({THERMAL_STRAIN_COUPLING}: heat T - '
                              'T0), added to the temperature_change features (field temperature_rise_ext); each '
                              'transfer replaces it.'),
    SWELLING_SLOT: ('1', 'Coupled isotropic free swelling strain (moisture_solid_swelling), added to the thermal '
                         'strain; each transfer replaces it. Triangle and tetrahedron meshes, no piezoelectric solid.'),
    'body_force_x': ('N/m^3', 'Coupled body force density along x, added to the body_force features; each transfer '
                              'replaces it; void cells drop it.'),
    'body_force_y': ('N/m^3', 'Coupled body force density along y, as body_force_x.'),
    'body_force_z': ('N/m^3', 'Coupled body force density along z, as body_force_x.'),
}

SOLID_MECHANICS_3D = PhysicsType(
    name=SOLID_3D_TYPE_NAME,
    label='Solid Mechanics (3D)',
    default_instance_name='solid',
    family='',
    group='structural',
    dimensions=(3,),
    summary='Static deformation and stress of solids in 3D under supports, loads and thermal expansion.',
    description='3D static linear elasticity, small strain: sigma = C (eps - alpha dT), C isotropic (youngs_modulus, '
                'poisson_ratio) or, on tetrahedra, the 21 c_IJ entries (see c11), alpha per axis (alpha_xx / _yy / '
                f'_zz), dT = temperature_rise (coupled, {THERMAL_STRAIN_COUPLING}) + temperature_rise_ext '
                '(temperature_change features). Forces and reactions in N. u_x, u_y, u_z are the displacement [m], '
                'u_abs its magnitude; strain_xy / _xz / _yz tensor shear strains (half the engineering strain); '
                'elastic_strain_* = strain - alpha dT. principal_stress_1 >= _2 >= _3 (tension > 0), '
                'principal_direction_x / _y / _z (unit vector of the largest, 0 where it is not unique), '
                'max_shear_stress = (s1 - s3) / 2 and hydrostatic_pressure = -tr(sigma) / 3 are derived from the '
                'stress components when read (stored in snapshots only when stored_fields names them); the '
                'safety_factor feature compares them with a strength. '
                'Void cells (no stiffness) are not solved and output 0. Faces '
                'without a support or load are traction free; every solid region needs supports stopping all six rigid '
                'motions, e.g. rollers on one x, one y and one z face (validation checks the directions, the build the '
                'rank per region; regions touching along an edge or at a corner count as joined, so a hinge there '
                'shows as an unconverged solve). Tensor mesh: trilinear bricks on the window cells, matrix-free '
                'block-Jacobi pcg (~20 iterations per cell along the longest axis; the cpu backend is much slower per '
                'iteration), outputs at the cell centres (u = mean of the 8 corners), edge-extended into a PML shell; '
                'bricks are stiff in bending (>= 4 cells through a film). Its eigenfrequency study finds the '
                'n_resonances LOWEST modes only (no target_frequency, search targets / band or free bodies): '
                "matrix-free shift-invert Lanczos at 0, each step one pcg solve by the 'linear' solver (double or "
                'mixed), whose tolerance sets the frequency accuracy (1e-8: ~1e-8 relative; the Lanczos tolerance is '
                f'>= {LANCZOS_TOLERANCE_PER_CG:g} x it); an eigen node block_eigen (opt-in) instead runs LOBPCG '
                'preconditioned by one multigrid V-cycle (or block Jacobi) per vector and iteration, its own residual '
                'tolerance setting the accuracy (frequency error ~ its square), 9 system-size vectors per block row. '
                'Tetrahedron mesh: Lagrange elements (setting discretization; linear P1 locks in bending and toward '
                'poisson_ratio 0.5) on the elements with stiffness (a PML shell is void), sparse_direct (or, for '
                'static states whose factor does not fit in memory, a pcg node with preconditioner multigrid); state() '
                'and coupled slots one value per element (centroid), displayed fields nodal (strain / stress drawn '
                'node-averaged: an interface smears over one element; numbers keep its two sides apart). '
                'MeshSpec geometry_order 2 with quadratic: '
                'elements at curved surfaces take the P2 map in stiffness, mass, loads, strains and stresses (host '
                'assembly, also of Newton tangents); linear ones and coupled acoustics keep straight elements. '
                'Only there: c_IJ, supports and loads on domain '
                'objects, eigenfrequency about target_frequency (free bodies at target > 0, search targets / band, '
                'damped modes by mechanical_loss_factor), frequency_response, initial_stress_*, stress_stiffening, '
                'geometric_nonlinearity, piezoelectric, periodic cells (periodic_*: Bloch bands with bloch_k*, band diagram '
                f'template {_BAND_TEMPLATE}; stationary without supports), pml_<face>, squeeze_film_damping, '
                'slide_film_damping, thermoelastic_damping, '
                'mode_shapes, frequency_probe, complex support reactions, the electric and energy-density outputs (0 '
                'on the tensor mesh); sizes and estimates there are uncalibrated. Studies: stationary (after the '
                'physics it reads); time_dependent quasi-static by default (re-solves when a material, support, load '
                'or coupled input '
                'changed; no inertia), on tetrahedra structural dynamics with time_integration newmark / '
                'generalized_alpha (inertia, Rayleigh and viscous damping, initial_values, loads and prescribed '
                'displacements of t; see time_integration); eigenfrequency: K u = omega^2 M u (consistent mass of '
                'rho, needed in every solid cell; '
                'supports held at 0, loads and thermal strain ignored without stress_stiffening), one snapshot per '
                'mode labelled "resonance k: f = <Hz> Hz", shape scaled to a peak node |u| of 1 m (no thermal part, no '
                'support reactions), listed by resonance_table; frequency_response: (K (1 + j eta) - omega^2 M) u = f '
                'per frequency (loads, prescribed displacements and electrode voltages are phase-0 amplitudes; '
                'thermal loads static), one snapshot per frequency (real parts, u_abs = |u|; tetrahedra: the shown '
                'stresses are Re(C*(omega) eps(u)), the loss part included, with pressure / pressure_im = -tr(sigma*) '
                '/ 3 in Pa; tetrahedra also take the shear_modulus / bulk_modulus route, viscoelastic moduli '
                '(viscosity, relaxation branches: see shear_relaxation_modulus_1; sweep_method direct only) and the '
                'setting formulation); optomechanics: '
                'em_fdfd_bor optics, optomechanical_coupling samples the modes on rings about the BOR axis (whole '
                'body), or em_fdfd_3d optics on any mesh, sampled at its 3D interfaces and volume points (symmetry '
                'faces allowed where the optics mirror them; piezoelectric and periodic axes off); optimization '
                '(tetrahedra, linear static): design_region and adjoint_objective (stiffest shape under a volume '
                'limit, compliant mechanisms, stress peaks). '
                'solid_em_strain_optic_3d: the stress-induced index change of the 3D optical types; the optical force '
                'on the solid is 2D only.',
    settings=(DISCRETIZATION_PARAM, FORMULATION_PARAM, _TARGET_FREQUENCY_PARAM, STRESS_STIFFENING_PARAM,
              CONSTANT_INITIAL_STRESS_PARAM, CONSTANT_COUPLED_PARAM,
              *GEOMETRIC_NONLINEARITY_PARAMS, _PIEZOELECTRIC_PARAM, _ELECTRODE_EDGE_SIZE_PARAM, *_periodic_params(),
              *_pml_params(), *DYNAMICS_PARAMS),
    features=_FEATURES,
    material_properties=(MATERIAL_PROPERTIES + (DENSITY_PARAM, PHOTOELASTIC_P44_PARAM) + STIFFNESS_TENSOR_PROPERTIES_3D
                         + PIEZO_MATERIAL_PROPERTIES_3D + LOSS_PROPERTIES + VISCOELASTIC_PROPERTIES
                         + INITIAL_STRESS_PROPERTIES_3D + TED_MATERIAL_PROPERTIES + PYROELECTRIC_PROPERTIES),
    unset_values=solid_unset_values(_FEATURES),
    material_schema={**MECHANICAL_SCHEMA, **DENSITY_SCHEMA},
    optional_material_schema={**OPTIONAL_STIFFNESS_SCHEMA_3D, **OPTIONAL_PIEZO_SCHEMA_3D, **OPTIONAL_LOSS_SCHEMA,
                              **OPTIONAL_VISCOELASTIC_SCHEMA, **OPTIONAL_PRESTRESS_SCHEMA_3D, **OPTIONAL_TED_SCHEMA,
                              **OPTIONAL_SHEAR_PHOTOELASTIC_SCHEMA, **OPTIONAL_PYROELECTRIC_SCHEMA},
    state_fields=_STATE_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    source_slots=_SLOT_DOCS,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY,
                       *OPTOMECHANICAL_STUDIES, LINEAR_BUCKLING_STUDY, *PULL_IN_STUDIES, OPTIMIZATION_STUDY),
    default_study={'type': STATIONARY_STUDY},
    # eigen: the factor-free eigsh_inverse on tensor meshes; on tetrahedra eigsh_shifted (SuperLU or cuDSS LDL^T of the
    # real SPD / symmetric pencil; cudss_mixed refines every solve to full accuracy). Automatic is the double factor:
    # ARPACK applies it 37-63 times, double wins from ~11 applications (2 ms per solve against 6-14 ms refined).
    # block_eigen (opt-in, tensor meshes only by its grids): LOBPCG on the brick products and the multigrid3d V-cycle
    solver_roles={'linear': CG_ELASTIC_3D_LINEAR_ROLE,
                  'eigen': eigen_role(MODAL_STUDIES + BUCKLING_STUDIES, mixed_factorization=True,
                                      auto_factorizations={TETRAHEDRON_MESH: 'cudss'}, block_eigen=True)},
    resonance_window_grids=(TETRAHEDRON_MESH,),   # solver_common.FEMSolidCommon.solve_window_resonances
    frequency_sweep_methods=('direct', 'adaptive', 'modal'),   # tetrahedra: frequency_response.HarmonicSystem
    backends=('gpu', 'cpu'),   # cpu: numpy twins of the kernels3d RawKernels (Gauss points), numba product
    create=with_constant_settings(with_interface_layers(_create_solid_3d)),
    domain_requirements=_domain_requirements,
    solved_materials=stiff_material_names,
    mesh_edge_sizes=_mesh_edge_sizes,
    validate=_validate_solid_3d,
    memory_estimate=with_dynamics_memory(with_buckling_memory(_memory_estimate, TETRAHEDRON_MESH, 3),
                                         TETRAHEDRON_MESH, 3),
    time_estimate=with_fatigue_time(with_transducer_time(
        with_dynamics_time(with_buckling_time(with_process_time(with_effective_cell_time(_time_estimate),
                                                                TETRAHEDRON_MESH, 3),
                                              TETRAHEDRON_MESH, 3), TETRAHEDRON_MESH, 3),
        TETRAHEDRON_MESH, 3), TETRAHEDRON_MESH, 3),
    steps_in_time=steps_in_time,   # time_integration newmark / generalized_alpha (dt_limit time_step)
    scalar_outputs=scalar_outputs,
    scalar_outputs_help=SCALARS_HELP,
    grids=_GRIDS,
    mesh_method=_mesh_method,
    # modal.MultiShiftModes on tetrahedra; validate refuses targets / band on a tensor mesh and band for piezoelectric
    eigen_searches=('nearest', 'targets', 'band'),
)


def _selftest_cases():
    """The 3D solid SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_3d import SELFTEST_CASES_3D
    from .selftests_band_kerr import BAND_KERR_3D_CASES
    from .selftests_bloch3d import BLOCH_FEM_3D_CASES
    from .selftests_buckling import BUCKLING_3D_CASES
    from .selftests_electrostatic_bias import ELECTROSTATIC_BIAS_3D_CASES
    from .selftests_curved_solid3d import CURVED_SOLID_3D_CASES
    from .selftests_dynamics import DYNAMICS_CASES_3D
    from .selftests_duffing import DUFFING_3D_CASES
    from .selftests_effective_cell import EFFECTIVE_CELL_CASES
    from .selftests_eigen_search import EIGEN_SEARCH_3D_CASES
    from .selftests_eigenfrequency import EIGENFREQUENCY_3D_CASES
    from .selftests_electromechanical import ELECTROMECHANICAL_3D_CASES
    from .selftests_fem3d import FEM_3D_CASES
    from .selftests_free_modes3d import FREE_MODES_3D_CASES
    from .selftests_frequency_response_3d import FREQUENCY_RESPONSE_3D_CASES
    from .selftests_large_solids import LARGE_SOLID_CASES
    from .selftests_mesh_symmetry3d import MESH_SYMMETRY_3D_CASES
    from .selftests_nonlinear3d import NONLINEAR_3D_CASES
    from .selftests_piezo_fem3d import PIEZO_FEM_3D_CASES
    from .selftests_piezo_triangles import PIEZO_PML_3D_CASES
    from .selftests_modal_response import FRAME_MODAL_CASES_3D
    from .selftests_process_steps import PROCESS_STEP_CASES_3D
    from .selftests_reduced_model import REDUCED_MODEL_CASES_3D
    from .selftests_rigid_connector import RIGID_CONNECTOR_CASES_3D
    from .selftests_pml3d import PML_3D_CASES
    from .selftests_ports3d import PORTS_3D_CASES
    from .selftests_prestress_modes import PRESTRESS_3D_CASES
    from .selftests_squeeze_film import SQUEEZE_FILM_CASES
    from .selftests_squeeze_film_model import SQUEEZE_FILM_MODEL_CASES
    from .selftests_gas_film import GAS_FILM_3D_CASES
    from .selftests_stress_measures import STRESS_MEASURE_CASES_3D
    from .selftests_swept_plate import SWEPT_PLATE_CASES
    from .selftests_quantum import QUANTUM_BATH_3D_CASES
    from .selftests_thermoelastic import THERMOELASTIC_3D_CASES
    from .selftests_solid_design import SOLID_DESIGN_CASES_3D
    return (ELECTROSTATIC_BIAS_3D_CASES
            + SELFTEST_CASES_3D + EIGENFREQUENCY_3D_CASES + EIGEN_SEARCH_3D_CASES + FEM_3D_CASES + PIEZO_FEM_3D_CASES
            + FREQUENCY_RESPONSE_3D_CASES + BLOCH_FEM_3D_CASES + MESH_SYMMETRY_3D_CASES + PML_3D_CASES
            + FREE_MODES_3D_CASES + PRESTRESS_3D_CASES + NONLINEAR_3D_CASES + DUFFING_3D_CASES + SQUEEZE_FILM_CASES
            + SQUEEZE_FILM_MODEL_CASES + GAS_FILM_3D_CASES + SWEPT_PLATE_CASES + THERMOELASTIC_3D_CASES
            + STRESS_MEASURE_CASES_3D
            + QUANTUM_BATH_3D_CASES
            + BUCKLING_3D_CASES + DYNAMICS_CASES_3D + PORTS_3D_CASES + BAND_KERR_3D_CASES + CURVED_SOLID_3D_CASES
            + ELECTROMECHANICAL_3D_CASES
            + SOLID_DESIGN_CASES_3D + EFFECTIVE_CELL_CASES
            + FRAME_MODAL_CASES_3D
            + PROCESS_STEP_CASES_3D
            + REDUCED_MODEL_CASES_3D
            + RIGID_CONNECTOR_CASES_3D
            + LARGE_SOLID_CASES
            + PIEZO_PML_3D_CASES)


def register(registry):
    """solid_mechanics_3d, the 'heated_chip_stress_3d' and 'solid_bloch_band_diagram_3d' templates and the 3D selftest
    loader (called by definition.register after the 2D type, before heat_solid_thermal_strain names this type as a
    target)."""
    registry.register_physics(SOLID_MECHANICS_3D)
    registry.register_template(
        'heated_chip_stress_3d', HEATED_CHIP_STRESS_LABEL, HEATED_CHIP_STRESS_DESCRIPTION, heated_chip_stress_3d_spec,
        summary='Thermal stress in 3D: a silicon block clamped on a heat sink with a heated chip on top; the hot top '
                'expands and bends the block. Steady state.')
    registry.register_template(
        _BAND_TEMPLATE, BAND_DIAGRAM_3D_LABEL, BAND_DIAGRAM_3D_DESCRIPTION, solid_bloch_band_diagram_3d_spec,
        summary='Band diagram of a phononic crystal: one cell of a corrugated silicon nanobeam, its vibration '
                'frequencies for each wave number along the beam.')
    registry.register_selftests(_selftest_cases)
