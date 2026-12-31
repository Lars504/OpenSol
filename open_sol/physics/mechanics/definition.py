"""Model-layer definitions of the 'solid_mechanics' physics type (static plane strain: features, validation, memory
estimate; settings and material vocabulary from definition_common), the heat_solid_thermal_strain coupling (also
targets solid_mechanics_3d of definition3d), plus the templates and selftests. Loaded lazily by the registry
(physics/mechanics/__init__.py must not import it); the couplings with the EM types and the optomechanics templates
register from coupling/definitions_mechanics.py, which sees every registered EM type."""
from dataclasses import replace
from functools import partial

import numpy as np

from ...core import time_estimate as te
from ...core.constants import FACES, TENSOR_MESH, TRIANGLE_MESH
from ...core.mirror import feature_mirror_faces
from ...core.memory_estimate import (BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, INT32_BYTES, MemoryEstimate, combine,
                                     host_element_lu_bytes, host_real_lu_bytes, phase_before_items, solver_item)
from ...core.monitors import probe_result
from ...fem.diffusion import cudss_back_end, cudss_diffusion_estimate
from ...fem.object_surfaces import object_facets
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, AZIMUTHAL_ORDER_PARAM, DIFFUSION_DIRECT_BACK_ENDS,
                                         axisymmetric_issues, azimuthal_order_issues, azimuthal_order_of,
                                         bloch_memory_settings, cg_solver_issues, coupling_target, cudss_external,
                                         eigen_factorization, eigen_role, eigen_search_counts, element_order,
                                         evaluates_to, frequency_sweep_counts, geometry_param, held_face_issues,
                                         is_axisymmetric, kept_resonance_count, linear_back_end_at,
                                         linear_solver_direct,
                                         linear_solver_mixed, linear_solver_precision, merged_materials,
                                         moves_with_a_film, on_triangles, own_mirror_face_conflicts, point_cells,
                                         reduced_sweep_memory_items, reduced_sweep_time_items, reused_sweep,
                                         shown_field_items, static_state_kept, superlu_sized, validate_points_inside)
from ...model.definition_periodic import periodic_shift_of
from ...model.expressions import Expression, ExpressionError
from ...model.geometry import bounding_box, expand_entities, line_orientation, rasterize
from ...model.schema import (LINEAR_BUCKLING_STUDY, OPTIMIZATION_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             CouplingType, DomainRequirements, FeatureType, Issue, Param, PhysicsType, SolverRole,
                             feature_path, refusal_issue)
from ...solvers.arpack_shift_invert import CUDSS_FACTORIZATIONS, LANCZOS_APPLICATIONS_PER_BASIS
from ...solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, FactorFill,
                                         box_dissection_entries)
from ...solvers.host_direct import host_library_remedy, sized_direct
from ...solvers.pcg import workspace_bytes
from . import (definition3d, definition_beam, definition_frame, definition_nonlinear_solid,
               definition_nonlinear_solid3d, definition_plate, definition_shell)
from .coupling import SOLID_TIMING_TEXT, heat_to_structure
from .definition_brillouin import (BRILLOUIN_SCATTERING_FEATURE, brillouin_issues, brillouin_memory_items,
                                   brillouin_time_items)
from .definition_bloch2d import (AXES_2D, BAND_TEMPLATE_2D, HEXAGONAL_TEMPLATE_2D, bloch_issues_2d,
                                complex_bloch_pencil_2d,
                                periodic_axes_2d, periodic_params_2d, solver_periodic_arguments,
                                trivial_bloch_phase_2d)
from .definition_buckling import (BUCKLING_STUDIES, buckling_issues, buckling_table_feature, with_buckling_memory,
                                  with_buckling_time)
from .definition_dynamics import (DYNAMICS_PARAMS, SCALARS_HELP, dynamics_issues, dynamics_settings,
                                 follow_time_held, follow_time_loads, initial_values_feature, scalar_outputs,
                                 steps_in_time, time_values, timed, with_dynamics_memory, with_dynamics_time)
from .definition_common import (DENSITY_PARAM, EIGENFREQUENCY_STUDY, OUTLINE_SHARE, POINT_CONSTRAINT_FEATURE,
                                POINT_HOLD_ADVICE,
                                FORMULATION_PARAM, GEOMETRIC_NONLINEARITY_PARAMS, INITIAL_STRESS_PROPERTIES,
                                LAYER_EDGE_TEXT,
                                LOSS_PROPERTIES, MATERIAL_PROPERTIES, MODAL_STUDIES, PHOTOELASTIC_P44_PARAM,
                                PIEZO_MATERIAL_PROPERTIES, PML_FACE_CONSEQUENCE, PYROELECTRIC_PROPERTIES,
                                RIGID_CONNECTOR_FEATURE, ROLLER_FEATURES,
                                STIFFNESS_TENSOR_PROPERTIES, STRESS_STIFFENING_PARAM, SUPPORT_FEATURES,
                                STRONG_LAYER_TEXT, CONTINUE_IN_PML_PARAM, hold_in_layers, roller_layer_issues,
                                SYMMETRY_FEATURE, SYMMETRY_HELP,
                                TED_MATERIAL_PROPERTIES, VISCOELASTIC_PROPERTIES, apply_body_force,
                                apply_temperature_change, background_context, displacement_param,
                                duffing_features, duffing_static_solves, eigen_search_issues,
                                follow_bloch_k, follow_held_values, follow_load, following, free_body_allowed,
                                frequency_probe_feature, initial_stress_materials, material_issues, materials_setting,
                                mixed_formulation, modal_kept_count, modal_resonance_count, modal_study_issues,
                                model_mirror_issues, nonlinear_state_infos, outer_faces, piezo_material_issues,
                                pyroelectric_solid_issues,
                                pml_sweep_issues, prestress_issues, register_support,
                                resonance_table_feature, shown_state_count, solid_linear_solver, solid_outline_edges,
                                solid_part, solid_scalar_dofs, solid_share, solid_study, static_background,
                                stiff_material_names, stiffness_follows_state, support_holders, support_result,
                                symmetry_issues,
                                thermoelastic_damping_feature, union_masks)
from .definition_estimates import (FEM_ASSEMBLY_BYTES_PER_COO, FEM_ASSEMBLY_CALLS, LINEAR_STATIC_STATE_PHASE,
                                   PERIODIC_STATIC_ITEM, band_number_factorizations, counts_vibrations,
                                   earlier_shift_items,
                                   eigen_basis_counts, eigen_device_items, eigen_host_direct, factor_fill,
                                   harmonic_pencil_items, host_factor_items, linear_factor_items, pattern_sum_stream,
                                   shift_count_items, split_eigen_items, split_linear_items)
from .definition_fracture import CRACK_FEATURE, crack_facets, crack_feature
from .definition_interface_layer import (SPRING_FEATURE, elastic_layer_feature, spring_held, spring_support_feature,
                                         with_interface_layers)
from .definition_light_heating import light_heating_feature, light_heating_time
from .definition_object_surfaces import CUT_TEXT, roller_cut_issues
from .definition_material_laws import stress_free_temperature_issues
from .definition_gas_film import (LINE_SQUEEZE_FILM_FEATURE, SLIDE_FILM, SLIDE_FILM_FEATURE, SQUEEZE_FILM, gas_films,
                                  padded_pencil_items, triangle_film_issues)
from .definition_methods import (CONSISTENT_MASS_ITEM, DRIVE_COLUMNS_ITEM, FULL_OUTPUTS_ITEM,
                                 GUIDED_ASSEMBLY_ITEM, HARMONIC_FACTORS_ITEM, HARMONIC_RHS_ITEM, HARMONIC_SOLVE_ITEM,
                                 HARMONIC_STENCILS_ITEM, HARMONIC_TERMS_ITEM, K_SIGMA_ITEM, K_SIGMA_SUM_ITEM,
                                 KEPT_HARMONIC_ITEM, LOAD_OUTPUTS_ITEM, LOSS_ASSEMBLY_ITEM, LOSS_SUM_ITEM,
                                 MASS_COPIES_ITEM, MASS_LOSS_ASSEMBLY_ITEM, MODE_OUTPUTS_ITEM, OUTPUTS_ITEM,
                                 PENCIL_RESTRICTION_ITEM, REDUCED_SOLVES_ITEM, STATIC_OUTPUTS_ITEM, STATIC_UPLOAD_ITEM,
                                 STIFFNESS_ASSEMBLY_ITEM, TANGENT_ITEM, UNDER_FILM_STEP,
                                 cg_steps, coupled_solid, direct_static_steps,
                                 drive_step, formulation_of, item_labels, linear_back_end, modal_method,
                                 newton_factorizations, newton_steps, prestress_steps, private_static_steps,
                                 response_method, static_method, unpriced, with_method)
from .definition_frequency_response import (ADMITTANCE_FEATURE, FREQUENCY_RESPONSE_STUDY, anisotropy_issues,
                                            frequency_response_host_items, frequency_response_issues)
from .definition_unset import solid_unset_values
from .definition_viscoelastic import (VISCOELASTIC_WORK, scaled_fill, split_viscoelastic_items, viscoelastic_counts,
                                      viscoelastic_issues, viscoelastic_memory_items, viscoelastic_time_items)
from .fields import (AZIMUTHAL_IMAG_FIELDS, DESIGN_FIELD_INFO, ENERGY_DENSITY_FIELDS, HARMONIC_IMAG_FIELDS,
                     INPUT_ARRAYS, OUTPUT_ARRAYS, PRESSURE_FIELDS, SWELLING_SLOT)
from .generalized_plane_strain import BENDING_CHOICES, BENDING_TERMS
from .materials import (DENSITY_SCHEMA, LOSS_ARRAYS, MECHANICAL_SCHEMA, OPTIONAL_LOSS_SCHEMA, OPTIONAL_PIEZO_SCHEMA,
                        OPTIONAL_PRESTRESS_SCHEMA, OPTIONAL_PYROELECTRIC_SCHEMA, OPTIONAL_STIFFNESS_SCHEMA,
                        OPTIONAL_TED_SCHEMA,
                        OPTIONAL_VISCOELASTIC_SCHEMA, PIEZO_ARRAYS, PIEZO_DEFAULTS, PRESTRESS_ARRAYS,
                        SHEAR_PHOTOELASTIC_SCHEMA, SOLVER_PRECISIONS, STIFFNESS_TENSOR_ARRAYS)
from .definition_piezo import (ELECTRODE_FEATURE_NAMES, ELECTRODE_FEATURES_2D, ELECTRODE_SIGNAL, coupled_memory_items,
                               electrode_issues_2d, triangle_piezo_issues)
from .piezo import PIEZO_COMPONENTS
from .pml2d import DEFAULT_PML_CELLS, DEFAULT_PML_REFLECTION, pml_padding
from .definition_optomechanics import (OPTICAL_TYPES, OPTOMECHANICAL_COUPLING_FEATURE, OPTOMECHANICAL_STUDIES,
                                       backward_scattering, optomechanics_cases)
from .definition_constant_loads import (CONSTANT_COUPLED_PARAM, CONSTANT_INITIAL_STRESS_PARAM, with_constant_loads,
                                        with_constant_settings)
from .definition_electrostatic_bias import (PULL_IN_STUDIES, electrostatic_transducer_feature, pull_in_issues,
                                            with_transducer_time)
from .definition_electromechanical import (electromechanical_coupling_feature, piezo_optomechanics_issues,
                                          transducer_feature)
from .definition_mode_energy import mode_energy_feature
from .definition_quantum_mech import feedback_cooling_feature, mechanical_bath_feature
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
from .modal import EXTRA_EIGENVALUES
from .renderer import SolidRenderer
from .selftests import HEATED_WAVEGUIDE_STRESS_DESCRIPTION, HEATED_WAVEGUIDE_STRESS_LABEL, heated_waveguide_stress_spec
from .selftests_thermoelastic import SILICON_BEAM_TED_DESCRIPTION, SILICON_BEAM_TED_LABEL, silicon_beam_ted_spec
from .selftests_bloch2d import (BAND_DIAGRAM_DESCRIPTION, BAND_DIAGRAM_LABEL, HEXAGONAL_BANDS_DESCRIPTION,
                                HEXAGONAL_BANDS_LABEL, solid_bloch_band_diagram_spec, solid_bloch_hexagonal_bands_spec)
from .solver import (GENERALIZED_PLANE_STRAIN, OUT_OF_PLANE_CONDITIONS, PLANE_STRAIN, PLANE_STRESS,
                     SolidMechanicsPhysics)
from .solver_common import SupportRegion
from .solver_fem import DISCRETIZATIONS, SolidMechanicsFEMPhysics
from .piezo_triangles import PiezoSolidFEMPhysics
from .fatigue import FATIGUE_FIELD_INFOS
from .modal_superposition import MODAL_FIELD_INFOS
from .safety import SAFETY_FIELD_INFOS
from .stress_measures import STRESS_MEASURES_2D
from .structural_dynamics import DYNAMIC_FIELD_INFOS_2D, DYNAMIC_FIELDS_2D

SOLID_TYPE_NAME = 'solid_mechanics'                      # = selftests.SOLID_TYPE_NAME (selftests never import this)
SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'                # = selftests_3d.SOLID_3D_TYPE_NAME
THERMAL_STRAIN_COUPLING = 'heat_solid_thermal_strain'    # = selftests.THERMAL_STRAIN_COUPLING
# the couplings with the EM types (registered by coupling/definitions_mechanics.py)
STRAIN_OPTIC_COUPLING = 'solid_em_strain_optic'          # = selftests.STRAIN_OPTIC_COUPLING
OPTICAL_FORCE_COUPLING = 'em_solid_optical_force'        # = selftests.OPTICAL_FORCE_COUPLING
HEAT_TYPE_NAME = 'heat'
_EM_FAMILY = 'em'
_COMPONENT_NAMES = ('x', 'y')
_HELD_COMPONENT_NAMES = ('x', 'y', 'z')   # held components of the displacement features (z: U_phi, m >= 1)
# held value names (follow_held_values): u_z = U_phi of an azimuthal order (the displacement features' u_z)
_HELD_DISPLACEMENTS = ('u_x', 'u_y', 'u_z')
_AZIMUTHAL_LOAD_FEATURES = ('boundary_load', 'segment_load', 'body_force')   # refused in a frequency response at m >= 1
_PLANE_TRACTIONS = ('t_x', 't_y')
_SURFACE_LOADS = _PLANE_TRACTIONS + ('pressure',)   # boundary_load
_OUTLINE_FEATURES = ('fixed', 'displacement', 'boundary_load')   # also on object outlines (triangle meshes)
_PLANE_BODY_FORCES = ('f_x', 'f_y')
# probe quantities: the outputs, the energy densities (triangles) and the rates of a dynamic solid (triangles)
_PROBE_INFOS = {**SolidRenderer.field_infos, **DYNAMIC_FIELD_INFOS_2D}
_PROBE_FIELDS = OUTPUT_ARRAYS + STRESS_MEASURES_2D + ENERGY_DENSITY_FIELDS + DYNAMIC_FIELDS_2D
_BOTH_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)   # features the triangle solid (solver_fem) runs too
_FEM_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY,   # studies of the solid on a triangle mesh
                FREQUENCY_RESPONSE_STUDY, *OPTOMECHANICAL_STUDIES, LINEAR_BUCKLING_STUDY, *PULL_IN_STUDIES,
                OPTIMIZATION_STUDY)

# The 'linear' SolverRole of solid_mechanics (local: no other type uses it): tensor
# mesh = block-Jacobi CSR pcg (no scalar multigrid: it does not fit the vector problem), 'mixed' = float32 inner CG on
# float32 copies of the CSR and the 2 x 2 inverse blocks (system.ElasticSystem._bind_if_stale); Automatic on the
# gpu backend = pcg mixed (float64 is slow on consumer GPUs; the CSR product is bound by bytes, so
# ~1.5x here, not 3D's 17x; a pcg node setting no precision takes it too); triangle mesh = sparse_direct
# on both backends (back_end 'auto' = cudss_mixed on the gpu backend with nvmath: float32 / complex64 LDL^T, every
# solve GMRES-refined to double; brillouin_water_2d, 4.1e5 complex unknowns, RTX 3050, 2026-12-01: 21 factorisations
# 6.3 s vs 38.0 s cudss double and 19.6 s PARDISO, results equal to 1e-12; a mixed factor whose probe stalls, e.g. a
# badly conditioned thin-film K or a high-Q resonance, is refactorised in double for good: cudss_factor header;
# unmeasured: transients and Newton loops, many solves per factor). Stationary / time_dependent on a
# tensor mesh, gpu backend: sparse_direct, a double cuDSS Cholesky of A_solve kept per assembly (speed review 3.1: the
# 384^2 Kirsch plate took 8000 mixed block-Jacobi iterations, 4.6 s); the cpu backend (or a gpu without nvmath) the
# same, on host SuperLU (Kirsch @cpu: 18.7 s of pcg); the fit guard (meshing.fitted_memory_estimate) falls back to pcg
# when the factor exceeds the GPU budget (cuDSS), the host RAM or the host SuperLU size limit (host factor; the size
# rule counts 2 unknowns per node: direct_components)
SOLID_LINEAR_ROLE = SolverRole('spd', 'pcg', precisions=('single', 'double', 'mixed'),
                               setting_choices={'preconditioner': ('jacobi',), 'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                               mixed_preconditioners=('jacobi',),
                               backend_defaults={'gpu': ('pcg', {'precision': 'mixed'})},
                               grid_defaults={TRIANGLE_MESH: ('sparse_direct', {})},
                               study_defaults={(STATIONARY_STUDY, TENSOR_MESH): ('sparse_direct', {}),
                                               (TIME_DEPENDENT_STUDY, TENSOR_MESH): ('sparse_direct', {})},
                               auto_back_ends={TENSOR_MESH: 'cudss', TRIANGLE_MESH: 'cudss_mixed'},
                               direct_components=2)

_DISCRETIZATION_PARAM = Param(
    'discretization', 'choice', 'quadratic', label='Discretization', choices=tuple(DISCRETIZATIONS),
    choice_labels=(('quadratic', 'Quadratic (P2)'), ('linear', 'Linear (P1)')),
    help='Triangle meshes only (a tensor mesh ignores it: bilinear cells). quadratic: P2, isoparametric on curved '
         'boundaries, linear strain per element; linear: P1, constant strain (stiff in bending, locks toward '
         'poisson_ratio 0.5). ~2 (quadratic) or ~0.5 (linear) unknowns per element and component. Displayed strain / '
         'stress are drawn as node averages over the solid elements (an interface smears over one element); numbers '
         '(derived values, line cuts, probes) keep the two sides of a material outline apart.',
    tip='How the displacement varies inside each triangle: quadratic is far more accurate per element, linear is '
        'cheaper.\n\nOnly used on a triangle mesh.')

_TARGET_FREQUENCY_PARAM = Param(
    'target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
    help='Eigenfrequency study: the modes nearest this frequency (shift-invert about (2 pi f)^2, moved 1e-4 above so a '
         'target on a resonance factors); 0 = the lowest (a strain-free motion then fails: check the supports). A '
         'target > 0 also allows a free body on triangles (no supports; axisymmetric: no held u_z) and a free periodic '
         'cell with every bloch_k 0 (both meshes): their rigid-body modes (f < 1e-4 x target) are dropped. With an '
         'elastic PML (pml_*, triangles) it is also the reference frequency of the PML strength in both the '
         'eigenfrequency and the frequency_response study (> 0 required): pml_reflection holds at the target and '
         'becomes R^(f / target) at f (stronger absorption above, weaker below), so in a frequency response set it '
         'at or just below the lowest swept frequency (the band centre of a narrow band, e.g. a Brillouin peak, is '
         'fine); the frequency response reads it for nothing else.',
    tip="Used by an 'Eigenfrequency' study: the vibration modes closest to this frequency are found.\n\n"
        '0 finds the lowest modes.\n\nWith an absorbing layer it is also the frequency the layer is tuned for, in a '
        'frequency response too: set it near the lowest frequency of the sweep.')
_AXIAL_WAVENUMBER_PARAM = Param(
    'axial_wavenumber', 'float', None, label='Axial wavenumber', unit='rad/m', min=0.0, optional=True,
    help='Eigenfrequency study, planar plane strain. Empty: in-plane plane-strain modes (u_x, u_y). k_z: guided (2.5D) '
         'modes of a structure long along z, u ~ exp(i (k_z z - omega t)), all three components coupled (isotropic '
         'cells only: solved in the real form u_z -> -i u_z). Physical displacement (u_x cos phi, u_y cos phi, u_z sin '
         'phi), phi = k_z z - omega t: field u_z is the quadrature amplitude, strains / stresses the phi = 0 values '
         '(elastic_strain_zz = k_z u_z enters stress_* and von_mises; shears xz / yz not output). k_z > 0: no rigid '
         'motion, supports optional. k_z = 0: plane-strain plus antiplane (pure u_z) modes, which need u_z held on '
         'every solid region (Fixed and Fixed (domain) hold it, Roller and Displacement do not; triangles: a free '
         'body about target_frequency > 0 drops them). Triangle mesh (P1 / P2) also takes stress_stiffening (K_sigma '
         'of the plane-strain static state: in-plane stress on every component + k_z^2 sigma_zz, sigma_zz = '
         'initial_stress_zz + c13 eps_xx + c23 eps_yy - beta_z dT), mechanical_loss_factor and an elastic PML '
         '(pml_faces: leaky modes, the PML modes filtered; tuned for the bulk wave at target_frequency, so a mode near '
         'cutoff, small transverse wavenumber, wants a thicker layer); not with geometric_nonlinearity or periodic '
         'axes. resonance_table adds group_velocity [m/s] (Hellmann-Feynman d omega / d k_z) and loss_db_per_cm '
         '(propagation loss 20 log10(e) Im omega / |v_g|, of a damped mode). Backward Brillouin: k_z = 2 beta = 4 pi '
         'n_eff / lambda (~2.5e7 rad/m, silicon wire at 1550 nm). Sweep it for a dispersion f(k_z). The optomechanics '
         'and quantum_noise studies refuse it (scattering backward sets k_z itself; tensor mesh only).',
    tip="Used only by an 'Eigenfrequency' study. Empty finds the vibrations within the cross-section. A value finds "
        'the vibrations travelling along the structure with this wavenumber (2 pi divided by their wavelength), '
        'including motion along the structure.\n\nWith a value, the structure may be left without supports.')
_PIEZOELECTRIC_PARAM = Param(
    'piezoelectric', 'bool', False, label='Piezoelectric',
    help='Plane strain, on a triangle mesh also axisymmetric (transversely isotropic about the axis: a ceramic poled '
         'along y): a nodal potential phi (bilinear, on triangles the discretization; every window node; void cells '
         'are dielectric) coupled through the piezo_e* arrays (solid cells), clamped permittivity eps0 eps_dc (every '
         'window cell, unset = 1): T = c S - e^T E, D = e S + eps E, E = -grad phi, div D = 0. Electrode features '
         'hold phi (connection voltage; at least one, the ground, except in a Bloch cell with bloch_k != 0 '
         'and no stress_stiffening, or with a Symmetry face that makes phi odd) or float '
         'with a net charge; '
         'other outer faces are insulating (D . n = 0). The symmetric indefinite coupled operator (3 unknowns '
         "per node) takes on a tensor mesh one host SuperLU (float64, counters piezo_*), not the pcg: ~10^6 dofs at "
         "most; on triangles the 'linear' / 'eigen' solvers. Eigenfrequency: the "
         'coupled pencil, voltage electrodes at 0 = short circuit (resonances f_r), floating at charge 0 = open circuit '
         '(antiresonances f_a); k_eff^2 = (f_a^2 - f_r^2) / f_a^2 from two runs. frequency_response: electrode values '
         'as amplitudes (losses mechanical_loss_factor, dielectric_loss_tangent), the admittance feature fits Y(f). '
         'Triangles only: electrode connection resistive_load; pml_<face> (the potential is stretched with the motion, '
         'the outer side of the ring carries no charge: radiation Q of the modes, no echo in a response); '
         'stress_stiffening (K_sigma of the coupled static stress); time_integration newmark / generalized_alpha with '
         'voltages of t (electrode_signal: V, Q, I versus time); periodic axes also in a frequency_response (an '
         'electrode grating at bloch_k). SAW grating: v = 2 pi f / k from the modes at k < pi / p, stop band edges = '
         'the two modes at k = pi / p (shorted and floating fingers), K^2 = 2 (v_free - v_short) / v_free from a run '
         'without and one with a grounded surface. '
         'Outputs electric_potential, electric_field_x / _y; stress includes -e^T E (stress_zz with piezo_e13 / _e23). '
         "A {'model': 'crystal'} entry sets c_ij, piezo_e*, eps_dc*. Pyroelectric effect (static solves): with the "
         'material pyroelectric_x / _y the solved D is e S + eps E + p dT, dT the temperature change of the thermal '
         'expansion; p is the constant-strain coefficient, the secondary effect (expansion through e) is solved, not '
         'entered. Not modelled: motion out of the plane coupled to phi (e14, e15, e24, e25, c_14 .. c_56: shear '
         'horizontal waves, rotated cuts with three displacements; use solid_mechanics_3d with one thin periodic '
         'cell). Not with axial_wavenumber; optomechanics / quantum_noise on a tensor mesh only.',
    tip='Turns on the piezoelectric effect: the electric potential is solved together with the deformation, and '
        'electrodes apply voltages or measure charges.\n\nNeeds at least one Electrode with a fixed voltage (the '
        'ground). In an eigenfrequency study, fixed-voltage electrodes are shorted and floating ones open.')
_GEOMETRY_PARAM = geometry_param(
    'a cross-section (out_of_plane sets the z condition), forces per m of depth (N/m)',
    '(r, z) deformation without torsion: u_r = u_x, u_z = u_y, hoop strain u_r / r, integrals weighted by 2 pi r, so '
    'operator, loads and reactions are whole rings: tractions and body forces keep their units (Pa, N/m^3), nodal '
    "forces and reactions are in N (a support's F_y = the axial force on its ring area, F_x = the integral of its "
    'radial traction, not a net force). _zz outputs are hoop components (stress_zz = sigma_theta theta, '
    'elastic_strain_zz = u_r / r - alpha_zz dT), _yy axial. Only u_z needs a support per solid region (the one rigid '
    'motion). out_of_plane unused; piezoelectric on triangles only; not with axial_wavenumber; optomechanics / '
    'quantum_noise only on triangles with em_fdfd_bor optics; eigenfrequency gives the torsion-free modes (m >= 1: '
    'azimuthal_order)',
    'forces are per metre of depth.',
    'Forces and support reactions are those of the whole ring, in newtons.',
    axis_text='u_r = 0 is held there automatically; a support or load selecting x_lo acts on a line without area: '
              'validation warns')
_OUT_OF_PLANE_PARAM = Param(
    'out_of_plane', 'choice', PLANE_STRAIN, label='Out-of-plane condition', choices=OUT_OF_PLANE_CONDITIONS,
    choice_labels=((PLANE_STRAIN, 'Plane strain (long structure)'), (PLANE_STRESS, 'Plane stress (thin plate)'),
                   (GENERALIZED_PLANE_STRAIN, 'Generalized plane strain (long, free ends)')),
    visible_if=(('geometry', ('planar',)),),
    help='Planar geometry only. plane_strain: eps_zz = 0, a cross-section of a long structure with clamped ends; '
         'stress_zz = lambda (eps_xx + eps_yy) - beta_z dT holds eps_zz at 0 (overestimates the thermal stress of a '
         'waveguide with free ends). plane_stress: sigma_zz = 0, a thin plate in the drawing plane (top view of a '
         'film): reduced stiffness lambda -> 2 mu lambda / (lambda + 2 mu); eps_zz = (beta_z dT - lambda (eps_xx + '
         'eps_yy)) / (lambda + 2 mu) enters elastic_strain_zz = eps_zz - alpha_zz dT, stress_zz = 0; forces per m of '
         'thickness. generalized_plane_strain: eps_zz = e0 + e1 x + e2 y over the drawn cross-section, e0 set by '
         'axial_force (0 = free ends), e1 / e2 (setting bending) by bending_moment_x / _y: thermal stress of a long '
         'waveguide or fibre with free ends; superposition (one extra solve per free term and assembly), force and '
         'moment conditions exact; outputs stress_zz, elastic_strain_zz = eps_zz - alpha_zz dT. Piezoelectric, '
         'axial_wavenumber, optomechanics and quantum_noise need plane_strain; eigenfrequency plane_strain or '
         'plane_stress.',
    tip='What happens along the depth of the drawing.\n\n'
        '- Plane strain: a long structure held at its ends (a waveguide cross-section).\n'
        '- Plane stress: a thin plate lying in the drawing (seen from the top).\n'
        '- Generalized plane strain: a long structure whose ends are free to expand, for example a heated waveguide '
        'or fibre.')
_THICKNESS_PARAM = Param(
    'thickness', 'float', None, label='Thickness', unit='m', min=0.0, optional=True,
    visible_if=(('geometry', ('planar',)),),
    help='Planar only: out-of-plane thickness d (a plate, or the length of a long part). Empty: everything per m of '
         'depth (reactions N/m). Set: support reactions in N and admittance Y in S for thickness d; the solution, '
         'tractions, body forces, axial_force (always the cross-section total), electrode charges (C/m) and the '
         'optomechanical length do not change. Plane stress: the film thickness.',
    tip='Thickness of the structure perpendicular to the drawing. Leave empty to get forces per metre of depth; with '
        'a value, support forces are given in newtons for that thickness.')
_AXIAL_FORCE_PARAM = Param(
    'axial_force', 'float', 0.0, label='Axial force', unit='N',
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain: net force along +z on the drawn cross-section (integral of stress_zz over the '
         'solid cells; a mirrored model: of the drawn part). 0 = free ends; > 0 pulls.',
    tip='Total pulling force along the length of the structure, on the drawn cross-section. 0 means the ends are '
        'free.')
_BENDING_PARAM = Param(
    'bending', 'choice', 'xy', label='Out-of-plane bending', choices=BENDING_CHOICES,
    choice_labels=(('xy', 'Free about both axes'), ('x', 'Only varying along x'), ('y', 'Only varying along y'),
                   ('none', 'None (uniform out-of-plane strain)')),
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain: free terms of eps_zz = e0 + e1 x + e2 y. xy: e1 and e2 (set by bending_moment_y / '
         '_x); x: e1 only; y: e2 only; none: uniform e0. A mirrored model (moments and force of the drawn part) holds '
         'the term across a mirror plane at 0: mirror on an x face: y; on a y face: x; on both: none (a symmetry face: '
         'a validation error otherwise). Each free term adds one solve per assembly.',
    tip='Whether the long structure may bend out of the drawing. Free bending suits a long body with free ends; with '
        'a mirror plane, keep the strain from varying across that plane.')
_BENDING_MOMENT_X_PARAM = Param(
    'bending_moment_x', 'float', 0.0, label='Bending moment about x', unit='N m',
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain, bending xy or y: M_x = integral of y stress_zz dA over the drawn solid cells, '
         'about the drawing origin (x = y = 0); an axial force F through (x_F, y_F) gives M_x = y_F F.',
    tip='Moment about the x axis through the origin of the drawing applied at the ends of the long structure. 0 '
        'means no bending load.')
_BENDING_MOMENT_Y_PARAM = Param(
    'bending_moment_y', 'float', 0.0, label='Bending moment about y', unit='N m',
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain, bending xy or x: M_y = -(integral of x stress_zz dA) over the drawn solid cells, '
         'about the drawing origin (right-hand rule: a force F through (x_F, y_F) gives M_y = -x_F F).',
    tip='Moment about the y axis through the origin of the drawing applied at the ends of the long structure. 0 '
        'means no bending load.')


def _pml_params():
    """pml_<face> per outer face, pml_cells and pml_reflection (elastic PML ring: triangles, eigenfrequency and
    frequency_response)."""
    faces = tuple(Param(
        f'pml_{face}', 'bool', False, label=f'PML on {face}',
        help=('Triangle mesh, eigenfrequency or frequency_response study, target_frequency > 0: an elastic PML ring '
              'beyond this face, pml_cells x the mesh dx thick, material continued from the window edge, stretch s = 1 '
              '- j beta (d / w)^2 (d depth, w thickness; axisymmetric: the stretched radius beyond x_hi), beta from '
              'pml_reflection at target_frequency for the fastest wave sqrt(c_II / rho) (a liquid of formulation '
              'mixed: its sound speed; incompressible liquids alone carry none: refused); outer side clamped. '
              'Eigenfrequency: modes become complex: frequency_imag > 0, radiation Q = f / (2 frequency_imag) in the '
              'Resonance table, shapes shown as real part and |u|; modes with over half their |u|^2 in the ring are '
              'dropped. frequency_response (formulation displacement or mixed, planar or axisymmetric): waves leaving '
              'the window are absorbed (an open solid: the radiated power shows in the reactions and a '
              'brillouin_scattering spectrum, whose drive acts in the window only); every pencil term is stretched '
              '(stiffness, loss, mass, viscoelastic terms, the mixed pressure blocks); sweep_method direct or adaptive '
              '(not modal). beta is frequency independent, so absorption weakens below target_frequency (R^(f / '
              'target) at f). Shown fields in the ring are not physical. stress_stiffening treats the ring as an '
              'unstretched elastic continuation, clamped outside (its K_sigma stretched like K). Supports and loads '
              'stay off this face; a Symmetry plane that meets it goes on through the ring; not on x_lo of an '
              'axisymmetric solid (the axis).'),
        tip=(f'Adds a perfectly matched layer (PML) on {face}: an absorbing layer, as if the solid continued '
             'forever there.\n\nGives each resonance a radiation quality factor, or lets a driven vibration radiate '
             'away without echo. Only for an eigenfrequency or frequency response study on a triangle mesh.'))
        for face in FACES)
    cells = Param('pml_cells', 'int', DEFAULT_PML_CELLS, label='PML thickness (elements)', unit='1', min=1, max=100,
                  help='PML ring thickness in mesh dx (h_max) on every pml_<face> face (MeshSpec pml_layers sets the '
                       'element layers across it); the profile needs ~6-10 layers and the ring a fair part of the '
                       'longest wavelength (c / f at target_frequency, the lowest swept frequency of a frequency '
                       'response).',
                  tip='How thick the absorbing layer is, in element sizes.\n\n8 is typical.')
    reflection = Param('pml_reflection', 'float', DEFAULT_PML_REFLECTION, label='PML reflection', unit='1', min=0.0,
                       min_exclusive=True, max=1.0,
                       help='Round-trip reflection of the elastic PML for the fastest wave at the target frequency '
                            '(beta = 3 ln(1 / R) c / (2 omega_t w)); slower waves are absorbed more. Too small a value '
                            'steepens the profile, which the discretisation reflects: 1e-4 to 1e-8 typical. '
                            + STRONG_LAYER_TEXT,
                       tip='Fraction of a wave that returns after crossing the absorbing layer and back: smaller '
                           'absorbs better, but too small a value reflects at the layer itself.\n\n1e-6 is typical.')
    return faces + (cells, reflection)


def _pml_faces(settings_values) -> tuple:
    """Outer faces whose pml_<face> setting is on."""
    return tuple(face for face in FACES if settings_values and settings_values.get(f'pml_{face}'))


def _azimuthal_order(settings_values) -> int:
    """The azimuthal order m the solid solves (0 unless geometry axisymmetric)."""
    return azimuthal_order_of(settings_values) if is_axisymmetric(settings_values) else 0


def _domain_requirements(settings_values):
    """The PML ring padding (pml_cells x dx on the pml_<face> faces of a triangle mesh; none without a PML face) and
    the periodic axes (a triangle mesh matches their side nodes; the rectangular-cell mesh needs nothing)."""
    faces = _pml_faces(settings_values)
    periodic = periodic_axes_2d(settings_values)
    if not faces:
        return DomainRequirements(periodic_axes=periodic, periodic_shift=periodic_shift_of(settings_values))
    return DomainRequirements(boundary_config=pml_padding(faces, int(settings_values.get('pml_cells')
                                                                     or DEFAULT_PML_CELLS)), periodic_axes=periodic,
                              periodic_shift=periodic_shift_of(settings_values))


# ---- feature texts ----
_SUPPORT_RESULT_TEXT = (
    "Result 'table' of the latest solve, row [feature, F_x, F_y], extras F_x, F_y: the force the support exerts on the "
    'solid, sum of K u - f over its held dofs (0 for unheld components; a dof held by two supports counts in both, the '
    'later value holds it); N/m per m of depth, N with the thickness setting or axisymmetric (whole ring). After a '
    'frequency_response on triangles: the complex reaction per frequency instead (columns frequency, F_x_re, F_x_im, '
    'F_y_re, F_y_im, W_re, W_im); at azimuthal_order 1 F_x = sum R_r - sum R_phi is the net force along x (phi = 0) of '
    'the cos phi / sin phi tractions and F_y = 0, at m >= 2 both 0 (no net force). W = sum R u_held over the held dofs '
    '(J, J/m per m of depth; the u_z = U_phi component included): the work of the support force on the prescribed '
    'displacement. W / X is the force of a rigid translation by X; W / theta is the torque of a rigid rotation by '
    'theta where one can be prescribed (x, y expressions of prescribed_displacement_domain): in a planar model (u_x '
    '= -theta y, u_y = theta x), or axisymmetric a tilt about the transverse axis y at azimuthal_order 1 (the torque '
    'about +y; a rotation about the symmetry axis would need u_phi at m = 0, which is refused); omega Im(W) / 2 is '
    'the mean power the support delivers to the solid.')
_SUPPORT_RESULT_REF = 'Result: the reaction table, as fixed.'
# the displacement features' U_phi of an azimuthal order (triangles; validation refuses it at m = 0)
_U_PHI_PARAM = replace(
    displacement_param('u_z', 'phi'),
    help='azimuthal_order m >= 1 only: the amplitude U_phi of u_phi = U_phi sin(m phi) (field u_z); a rigid sideways '
         'translation by X along x (phi = 0) is u_x = X, u_z = -X at m = 1. Empty leaves it free.',
    tip='Only with an azimuthal order of 1 or more: the displacement around the axis. Empty leaves it free.')
_FACE_ONLY_TEXT = 'Outer faces only (on an object boundary use Fixed (domain)); every node of the face, corners included.'
_OUTLINE_TEXT = ('Outer faces, on a triangle mesh also domain objects (every node of their outline, e.g. the wall of a '
                 'hole); a rectangular-cell mesh refuses objects (Fixed (domain) holds a region there). ' + CUT_TEXT)


# ---- feature apply / result callbacks (worker thread, GPU) ----
def _support(solver, feature_spec, mask):
    """SupportRegion of the held dof mask, registered with a triangle solver (complex reactions per frequency)."""
    return register_support(solver, SupportRegion(feature_spec.name, mask))


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    """u = 0 on the selected outer faces and (triangles) object outlines (u_z too in a guided modal solve)."""
    return _support(solver, feature_spec, _hold_selection(ctx, solver, selection, 0.0, 0.0, 0.0))


def _hold_selection(ctx, solver, selection, u_x, u_y, u_z):
    """Held dof mask of the selected outer faces and (triangles) the surface part of the selected objects' outlines."""
    masks = [solver.hold_face(face, u_x, u_y, u_z=u_z) for face in selection.outer_faces]
    if selection.objects:
        masks.append(solver.hold_outline(object_facets(ctx, solver, selection.objects), u_x, u_y, u_z))
    return union_masks(masks)


def _apply_roller(ctx, solver, feature_spec, values, selection):
    """Normal displacement 0 on the selected outer faces (u_x on x faces, u_y on y faces); a mirror plane also inside an
    elastic PML ring that crosses it (hold_in_layers), outside the reaction region."""
    masks = [solver.hold_face(face, u_x=0.0) if face in ('x_lo', 'x_hi') else solver.hold_face(face, u_y=0.0)
             for face in selection.outer_faces]
    hold_in_layers(ctx, solver, values, selection.outer_faces)
    return _support(solver, feature_spec, union_masks(masks))


def _apply_displacement(ctx, solver, feature_spec, values, selection):
    """Prescribed u_x and / or u_y (None = free; u_z = U_phi of an azimuthal order m >= 1, validated) on the selected
    outer faces and (triangles) object outlines; the held values follow a reused sweep build (triangle meshes), values of t the time steps."""
    values, functions = time_values(ctx, values, _HELD_DISPLACEMENTS)
    held = _hold_selection(ctx, solver, selection, values['u_x'], values['u_y'], values['u_z'])
    _follow_held(ctx, solver, feature_spec, values, functions, held)
    return _support(solver, feature_spec, held)


def _follow_held(ctx, solver, feature_spec, values, functions, held):
    """Values of t: the FEM solid re-sets them per step (definition_dynamics); else the reused-sweep follower."""
    if not follow_time_held(solver, functions, _HELD_DISPLACEMENTS, held, f"feature '{feature_spec.name}'"):
        follow_held_values(ctx, solver, feature_spec, values, _HELD_DISPLACEMENTS, held)


def _apply_point_constraint(ctx, solver, feature_spec, values, selection):
    """Prescribed u_x and / or u_y at the mesh nodes of the point objects (triangles)."""
    if solver.azimuthal_order:
        raise ValueError(f"point_constraint '{feature_spec.name}': an azimuthal order has no point holds (a point is a "
                         'ring there)')
    values, functions = time_values(ctx, {**values, 'u_z': None}, _HELD_DISPLACEMENTS)
    region, held = hold_points(ctx, solver, feature_spec, selection,
                               lambda nodes: solver.system.hold(nodes, values['u_x'], values['u_y']))
    _follow_held(ctx, solver, feature_spec, values, functions, held)
    return region


def _apply_fixed_domain(ctx, solver, feature_spec, values, selection):
    """u = 0 on every corner node of the selected cells."""
    return _support(solver, feature_spec, solver.hold_cells(ctx.domain_mask(selection.entities)))


def _apply_prescribed_displacement_domain(ctx, solver, feature_spec, values, selection):
    """Prescribed u_x / u_y (None = free) on every dof of the selected elements (triangle meshes; u_z = U_phi of an
    azimuthal order m >= 1, None = free); an x, y expression is evaluated at every held dof's point (P2 edge nodes
    included); uniform held values follow a reused sweep build (x, y ones never do: sweep_reuse refuses a live
    parameter in them); values of t follow the time steps."""
    values, functions = time_values(ctx, values, _HELD_DISPLACEMENTS)
    held = solver.hold_cells(ctx.domain_mask(selection.entities),
                             **{name: _held_value(ctx.parameters, values[name]) for name in _HELD_DISPLACEMENTS})
    _follow_held(ctx, solver, feature_spec, values, functions, held)
    return _support(solver, feature_spec, held)


def _held_value(parameters, value):
    """A prescribed displacement for hold_cells: a number or None as it is, an x, y Expression the callable of the
    held dofs' (n, 2) drawing-plane points [m] (x = r, y = z axisymmetric)."""
    if not isinstance(value, Expression):
        return value

    def at_points(points):
        return value.evaluate({**parameters, 'x': points[:, 0], 'y': points[:, 1]})
    return at_points


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    """Traction and pressure on the selected outer faces and (triangles) object outlines; follows a reused sweep build
    (triangles: the change merges into the entry of the same edges); values of t follow the time steps (triangles). An
    outer face is straight, so its pressure p is the traction -p along the face's outward axis on both mesh kinds."""
    outline = object_facets(ctx, solver, selection.objects) if selection.objects else None

    def add_load(t_x, t_y, pressure):
        for face in selection.outer_faces:
            traction = [t_x, t_y]
            traction[_COMPONENT_NAMES.index(face[0])] += pressure if face.endswith('_lo') else -pressure
            solver.add_face_traction(face, *traction)
        if outline is not None:
            solver.add_edge_traction(outline, t_x, t_y)
            if pressure:
                solver.add_edge_pressure(outline, pressure)
    values, functions = time_values(ctx, values, _SURFACE_LOADS)
    add_load(*(values[name] for name in _SURFACE_LOADS))
    _follow_loads(ctx, solver, feature_spec, values, functions, add_load, _SURFACE_LOADS)
    return None


def _follow_loads(ctx, solver, feature_spec, values, functions, add_load, names):
    """Values of t: the FEM solid adds their changes per step (definition_dynamics); else the reused-sweep follower."""
    if not follow_time_loads(solver, functions, names, values, add_load, f"feature '{feature_spec.name}'"):
        follow_load(ctx, solver, feature_spec, values, names, add_load)


def _apply_segment_load(ctx, solver, feature_spec, values, selection):
    """Traction on every selected (axis-parallel) line, on its nearest node line; a triangle mesh: on the line's mesh
    edges (any direction). Follows a reused sweep build."""
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        edges = ctx.boundary_edges(selection.objects)

        def add_traction(t_x, t_y):
            solver.add_edge_traction(edges, t_x, t_y)
    else:
        lines = [ctx.line(name) for name in selection.objects]

        def add_traction(t_x, t_y):
            for x0, y0, x1, y1 in lines:
                solver.add_segment_traction((x0, y0), (x1, y1), t_x, t_y)
    values, functions = time_values(ctx, values, _PLANE_TRACTIONS)
    add_traction(values['t_x'], values['t_y'])
    _follow_loads(ctx, solver, feature_spec, values, functions, add_traction, _PLANE_TRACTIONS)
    return None


def _validate_segment_load(vctx, physics_spec, feature_spec, values):
    """Errors for slanted lines; a warning for a line off every node line by more than a hundredth of a cell (it acts
    on the nearest one); none on a triangle mesh (the line's own mesh edges carry it)."""
    size = vctx.domain_size
    if size is None or on_triangles(vctx, physics_spec):
        return []
    issues = []
    path = feature_path(physics_spec, feature_spec)
    for name in vctx.objects(feature_spec.selection):
        shape = vctx.shapes.get(name)
        if shape is None or shape.kind != 'line':
            continue
        orientation = line_orientation(shape.values, *size)
        if orientation is None:
            issues.append(Issue('error', path, f"line '{name}' must be horizontal or vertical (a segment load acts on "
                                               'one node line)'))
            continue
        offset = _node_line_offset(vctx.mesh, shape.values, orientation)
        if offset is not None and offset > 0.01:
            issues.append(Issue('warning', path, f"line '{name}' lies {offset:.2g} cells off the nearest node line "
                                                 '(cell edge); the load acts on that node line'))
    return issues


def _node_line_offset(mesh, line, orientation):
    """Distance in cells from an axis-parallel line to the nearest window cell edge across it; None without a mesh."""
    if mesh is None:
        return None
    sides = mesh.npml_sides
    across, widths = (('y', mesh.dy_cells[sides['y_lo']:mesh.ny - sides['y_hi']]) if orientation == 'horizontal'
                      else ('x', mesh.dx_cells[sides['x_lo']:mesh.nx - sides['x_hi']]))
    edges = np.concatenate(([0.0], np.cumsum(np.asarray(widths, dtype=np.float64))))
    position = 0.5 * (float(line[f'{across}0']) + float(line[f'{across}1']))
    nearest = int(np.argmin(np.abs(edges - position)))
    cell = float(widths[min(nearest, len(widths) - 1)])
    return abs(edges[nearest] - position) / cell


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # the mesher puts a node on every point object
        if len(selection.objects) != 1:
            raise ValueError(f"solid probe '{feature_spec.name}' needs exactly one point object, got "
                             f'{len(selection.objects)}')
        return solver.add_node_probe(ctx.point_node(selection.objects[0]), values['component'])
    cells = point_cells(ctx, feature_spec, selection)
    if len(cells) != 1:
        raise ValueError(f"solid probe '{feature_spec.name}' needs exactly one point object, got {len(cells)}")
    ix, iy = cells[0]
    return solver.add_probe(ix, iy, values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=_PROBE_INFOS[probe.field_component].unit)


def _apply_frequency_probe(ctx, solver, feature_spec, values, selection):
    """The complex displacement record at the point object's mesh node (triangles; the grids keep tensor meshes
    out)."""
    if len(selection.objects) != 1:
        raise ValueError(f"frequency probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_frequency_probe(ctx.point_node(selection.objects[0]), feature_spec.name)


def _support_result(session, solver, region, feature_spec, options):
    return support_result(solver, region, _COMPONENT_NAMES, solver.force_unit)


# ---- validation helpers (CPU only) ----
def _validate_displacement(vctx, physics_spec, feature_spec, values):
    """Errors for no held component and for u_z (U_phi) outside an azimuthal order m >= 1; at m = 1 a warning for a
    domain touching the axis (r = 0) that prescribes u_x without u_z = -u_x (the axis tie keeps U_phi = -U_r there)."""
    path = feature_path(physics_spec, feature_spec)
    if all(values.get(name) is None for name in _HELD_DISPLACEMENTS):
        return [Issue('error', path, 'sets none of u_x, u_y (u_z), so it holds nothing: set at least one (empty leaves '
                                     'a direction free)')]
    settings = vctx.values(SOLID_MECHANICS.settings, physics_spec.settings) or {}
    order = _azimuthal_order(settings) if on_triangles(vctx, physics_spec) else 0
    issues = []
    if values.get('u_z') is not None and not order:
        issues.append(Issue('error', path, 'u_z is the U_phi amplitude of an azimuthal_order m >= 1 (geometry '
                                           'axisymmetric, triangle mesh): leave it empty here'))
    u_x, u_z = values.get('u_x'), values.get('u_z')
    if order == 1 and feature_spec.type == 'prescribed_displacement_domain' and u_x is not None:
        tolerance = 1e-9 * max(vctx.domain_size or (1.0,))
        heights = []   # sampled heights where the objects touch the axis
        for name in vctx.objects(feature_spec.selection):
            try:
                x_low, y_low, _, y_high = bounding_box(name, vctx.shapes)
                if x_low > tolerance:
                    continue
                samples = np.linspace(y_low, y_high, _AXIS_TIE_SAMPLES)   # odd: a tangent circle's height included
                touching = rasterize(name, vctx.shapes, np.full_like(samples, tolerance), samples, np)
            except (KeyError, ValueError, TypeError):   # an unresolved object: reported elsewhere
                continue
            heights.append(samples[touching])
        radial = _axis_values(u_x, vctx.parameters, heights)
        azimuthal = None if u_z is None else _axis_values(u_z, vctx.parameters, heights)
        if radial is not None and (u_z is None or azimuthal is not None):
            scale = float(np.abs(radial).max())
            tied = azimuthal is not None and float(np.abs(azimuthal + radial).max()) <= 1e-9 * scale
            if scale > 0.0 and not tied:
                issues.append(Issue('warning', path, 'azimuthal_order 1: this domain touches the axis (r = 0), where '
                                                     'U_phi = -U_r is tied (an unheld U_phi of an axis node is held '
                                                     'at 0); a rigid sideways translation X along x is u_x = X with '
                                                     'u_z = -X, a rigid tilt by theta about y through the height z0 '
                                                     'u_x = theta (y - z0), u_y = -theta x, u_z = -theta (y - z0)'))
    return issues


# heights over the box of an axis-touching object; the tie u_z = -u_x of x, y values is checked at those inside it on
# the axis (x = the touch tolerance, so the half-open rectangle and polygon tests count an edge on x = 0)
_AXIS_TIE_SAMPLES = 33


def _axis_values(value, parameters, heights):
    """Float64 values of a prescribed displacement (number or x, y Expression) on the axis x = 0 at the concatenated
    heights [m] (a list of arrays); None without heights or when it does not evaluate (reported elsewhere)."""
    heights = np.concatenate(heights) if heights else np.zeros(0)
    if not heights.size:
        return None
    try:
        if isinstance(value, Expression):
            result = value.evaluate({**parameters, 'x': np.zeros_like(heights), 'y': heights})
        else:
            result = float(value)
        return np.broadcast_to(np.asarray(result, dtype=np.float64), heights.shape)
    except (ExpressionError, ArithmeticError, ValueError, TypeError):
        return None


_FACE_FEATURES = ('fixed', 'roller', 'displacement', 'boundary_load', 'electrode', SQUEEZE_FILM,
                  SLIDE_FILM, SPRING_FEATURE)   # act on selected outer faces
_GPS_TERM_AXES = {1: 'x', 2: 'y'}   # generalized plane strain terms h_1 = x - x_ref, h_2 = y - y_ref (BENDING_TERMS)


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: the shared solid rules (definition_common.symmetry_issues; mirror_feature_issues refuses x_lo / x_hi
    of geometry axisymmetric), then an error for a generalized plane strain bending term varying across the plane."""
    issues = symmetry_issues(vctx, physics_spec, feature_spec, SOLID_MECHANICS.settings, FACES,
                             STIFFNESS_TENSOR_ARRAYS)
    settings = vctx.values(SOLID_MECHANICS.settings, physics_spec.settings)
    if not settings:   # reported at the physics
        return issues
    path = feature_path(physics_spec, feature_spec)
    faces = outer_faces(vctx, feature_spec, FACES)
    if not is_axisymmetric(settings) and settings.get('out_of_plane') == GENERALIZED_PLANE_STRAIN:
        bending = settings.get('bending', 'xy')
        varying = [_GPS_TERM_AXES[term] for term in BENDING_TERMS.get(bending, ()) if term in _GPS_TERM_AXES]
        across = [axis for axis in varying if axis in {face[0] for face in faces}]
        if across:
            keep = next((axis for axis in varying if axis not in across), 'none')
            issues.append(Issue('error', path, f"generalized plane strain bending '{bending}' lets eps_zz vary along "
                                               f"{' and '.join(across)}, across the symmetry plane, where the "
                                               'unfolded body is even: set bending to '
                                               f"'{keep}' (the moments and the axial force stay those of the drawn "
                                               'part)'))
    return issues


def _validate_roller(vctx, physics_spec, feature_spec, values):
    """roller: warning where an elastic PML ring crosses a face the hold does not follow (roller_layer_issues)."""
    settings = vctx.values(SOLID_MECHANICS.settings, physics_spec.settings)
    if not settings or not on_triangles(vctx, physics_spec):
        return []
    return roller_layer_issues(vctx, physics_spec, feature_spec, values, FACES, _pml_faces(settings))


def _segment_plane_issues(vctx, physics_spec, own_mirrors):
    """Error per segment_load line lying on one of the solid's own symmetry faces with a nonzero (plain) component
    normal to it: the hold takes it, and its mirror image cancels it (the tangential part is half the unfolded line
    load)."""
    size = vctx.domain_size
    if not own_mirrors or size is None:
        return []
    tolerance = 1e-9 * max(size)
    params = SOLID_MECHANICS.feature_type('segment_load').params
    issues = []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == 'segment_load'):
            continue
        values = vctx.values(params, feature.params) or {}
        for name in vctx.objects(feature.selection):
            shape = vctx.shapes.get(name)
            if shape is None or shape.kind != 'line':
                continue
            for face in own_mirrors:
                axis = face[0]
                plane = 0.0 if face.endswith('lo') else size['xy'.index(axis)]
                ends = (float(shape.values[f'{axis}0']), float(shape.values[f'{axis}1']))
                normal = values.get(f't_{axis}')
                if (all(abs(end - plane) <= tolerance for end in ends) and isinstance(normal, (int, float))
                        and normal != 0.0):
                    issues.append(Issue('error', feature_path(physics_spec, feature),
                                        f"line '{name}' lies on the symmetry face {face}, where t_{axis} = "
                                        f'{normal:.4g} Pa (normal to the plane) goes into the hold and its mirror '
                                        'image cancels it: set t_' + axis + ' to 0 (a tangential load on the plane '
                                        'is half the line load of the unfolded model)'))
    return issues


def _held_components(vctx, feature):
    """[(face or object, component)] an enabled support feature holds on outer faces and object outlines ([('domain',
    'x'), ('domain', 'y')] for fixed_domain, per set component for prescribed_displacement_domain); [] when its values or
    selection do not resolve (reported elsewhere)."""
    if feature.type == 'fixed_domain':
        return [('domain', 'x'), ('domain', 'y')]
    if feature.type == SPRING_FEATURE:
        return spring_held(vctx, SOLID_MECHANICS, feature, _COMPONENT_NAMES)
    if feature.type == RIGID_CONNECTOR_FEATURE:
        return connector_held(vctx, SOLID_MECHANICS, feature, _COMPONENT_NAMES)
    if feature.type == 'prescribed_displacement_domain':
        values = vctx.values(SOLID_MECHANICS.feature_type(feature.type).params, feature.params)
        return [] if values is None else [('domain', component) for component in _HELD_COMPONENT_NAMES
                                          if values[f'u_{component}'] is not None]
    if feature.type == POINT_CONSTRAINT_FEATURE:
        return point_held(vctx, SOLID_MECHANICS, feature, _COMPONENT_NAMES)
    try:
        faces = [entity for entity in expand_entities(vctx.spec, feature.selection) if entity in FACES]
    except (ValueError, TypeError):
        return []
    if feature.type in _OUTLINE_FEATURES:
        faces += vctx.objects(feature.selection)
    if feature.type == 'fixed':
        return [(face, component) for face in faces for component in _COMPONENT_NAMES]
    if feature.type in ROLLER_FEATURES:
        return [(face, 'x' if face in ('x_lo', 'x_hi') else 'y') for face in faces]
    if feature.type != 'displacement':   # a SUPPORT_FEATURES type the 2D solid has not registered (3D only)
        return []
    values = vctx.values(SOLID_MECHANICS.feature_type('displacement').params, feature.params)
    if values is None:
        return []
    return [(face, component) for face in faces for component in _HELD_COMPONENT_NAMES
            if values[f'u_{component}'] is not None]


def _support_issues(vctx, physics_spec, path, axial_wavenumber=None, guided_by_study=False, axisymmetric=False,
                    free_body=False, held_elsewhere=False):
    """Error without a held u_x or u_y anywhere (rigid translation; none for guided modes at k_z > 0, incl. the
    study-set backward k_z, at k_z = 0 also without a held u_z; axisymmetric: u_y only, the axis holds u_r; free_body
    (triangles, free_body_allowed): an info instead; held_elsewhere: none, a clamped PML ring, an azimuthal order m
    >= 2 or a Bloch cell (bloch_issues_2d decides) leaves no rigid motion); warning per face component held by several
    features and per boundary load on a fully held face."""
    holders = support_holders(vctx, physics_spec, _held_components)
    held_directions = {component for _, component in holders}
    if axisymmetric:
        held_directions.add('x')   # u_r = 0 on the axis; a radial translation strains the hoop, so it is no rigid mode
    # the in-plane directions no support holds (a held z = U_phi of an azimuthal order stops no in-plane translation)
    unheld = [component for component in _COMPONENT_NAMES if component not in held_directions]
    issues = []
    if axial_wavenumber == 0.0 and not held_elsewhere and not free_body and not any(
            feature.enabled and feature.type in ('fixed', 'fixed_domain') for feature in physics_spec.features):
        issues.append(Issue('error', path,
                            'axial_wavenumber 0: the antiplane (u_z) modes need u_z held, else the solid translates '
                            'freely along z: add a Fixed face or a Fixed (domain) region (Roller and Displacement leave '
                            'u_z free), or set axial_wavenumber > 0'))
    # guided k_z > 0 (backward Brillouin: 2 Re beta > 0): no rigid motion
    supports_optional = (guided_by_study or (axial_wavenumber is not None and axial_wavenumber > 0.0)
                         or held_elsewhere)
    if free_body and unheld and not held_elsewhere:
        free = unheld
        consequence = ('regular at every frequency > 0 (its rigid motion follows the drive as a mass)'
                       if vctx.study_type == FREQUENCY_RESPONSE_STUDY else
                       'its rigid-body modes (0 Hz, below 1e-4 x target_frequency) are dropped')
        issues.append(Issue('info', path, f"no support holds u_{', u_'.join(free)}: a free body, {consequence}"))
        supports_optional = True
    if len(unheld) == len(_COMPONENT_NAMES) and not supports_optional:
        issues.append(Issue('error', path,
                            'a static or modal solve needs supports: add Fixed, Roller or Displacement on outer faces or '
                            'a Fixed '
                            '(domain) region (otherwise the solid can move as a rigid body and the system is '
                            'singular)'))
    elif unheld and not supports_optional:
        free = unheld[0]
        issues.append(Issue('error', path,
                            f'no support holds u_{free}, so the solid can slide along {free}: add a Roller on a '
                            f"{free}_lo / {free}_hi face, a Fixed face or a Displacement with u_{free} set"))
    for (face, component), names in sorted(holders.items()):
        if face in FACES and len(names) > 1:
            issues.append(Issue('warning', path,
                                f"u_{component} on outer face {face} is held by features {', '.join(names)}; the last "
                                f"one ('{names[-1]}') sets its value"))
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != 'boundary_load':
            continue
        for face in outer_faces(vctx, feature, FACES):
            if (face, 'x') in holders and (face, 'y') in holders:
                issues.append(Issue('warning', path,
                                    f"boundary load '{feature.name}' acts on face {face}, whose u_x and u_y are both "
                                    'held: the load goes straight into the reaction and moves nothing'))
    return issues


def _piezo_issues(vctx, physics_spec, settings_values, path, triangles):
    """Electrodes without piezoelectric (warning); with it: errors for axial_wavenumber and no voltage electrode; in the
    optomechanics studies piezo_optomechanics_issues; mirror planes (definition_piezo_mirror); the electrode loads and
    values of t and the triangle solid's rules (definition_piezo); warnings for no material with piezo_e* and per piezo
    material without youngs_modulus."""
    electrodes = [feature for feature in physics_spec.features
                  if feature.enabled and feature.type in ELECTRODE_FEATURE_NAMES]
    issues = pyroelectric_solid_issues(vctx, physics_spec, path, bool(settings_values.get('piezoelectric')))
    if not settings_values.get('piezoelectric'):
        if electrodes:
            issues.append(Issue('warning', path, f"electrode feature(s) {', '.join(item.name for item in electrodes)} "
                                                 'are ignored: the piezoelectric setting is off'))
        return issues
    if vctx.study_type in OPTOMECHANICAL_STUDIES:
        issues.extend(piezo_optomechanics_issues(vctx, physics_spec, path))
    if vctx.study_type == EIGENFREQUENCY_STUDY and settings_values.get('axial_wavenumber') is not None:
        issues.append(Issue('error', path, 'piezoelectric has no guided (2.5D) modes: leave axial_wavenumber empty'))
    # a Bloch phase != 1 excludes a constant potential: no ground electrode needed there, but in the static state (phase
    # 1) of stress_stiffening
    grounded = not trivial_bloch_phase_2d(settings_values) and not settings_values.get('stress_stiffening')
    for feature in electrodes:
        values = vctx.values(SOLID_MECHANICS.feature_type(feature.type).params, feature.params)
        grounded = grounded or values is None or values['connection'] == 'voltage'
    issues.extend(plane_issues(vctx, physics_spec, path, SOLID_MECHANICS.feature_type))
    if not grounded and not grounded_by_plane(vctx, physics_spec):
        issues.append(Issue('error', path, 'piezoelectric needs at least one Electrode or Electrode (domain) with '
                                           'connection voltage (0 V = ground): otherwise the potential has no '
                                           'reference and the coupled system is singular'))
    issues.extend(electrode_issues_2d(vctx, physics_spec, settings_values, SOLID_MECHANICS.feature_type,
                                      _pml_faces(settings_values), triangles))
    if triangles:
        issues.extend(triangle_piezo_issues(vctx, physics_spec, settings_values, path))
    issues.extend(piezo_material_issues(vctx, physics_spec, path, PIEZO_ARRAYS,
                                        "(no stiffness, no coupling): set youngs_modulus / poisson_ratio, the c_ij or "
                                        "a {'model': 'crystal'} entry"))
    return issues


def _formulation_issues(vctx, physics_spec, settings_values, path, axial_wavenumber):
    """geometry / out_of_plane rules: piezoelectric, guided modes (axial_wavenumber in an eigenfrequency study) and the
    planar optomechanics study need plane strain, the eigenfrequency study refuses generalized plane strain (errors);
    axisymmetric: the shared (r, z) rules (optomechanics: the em_fdfd_bor pairing of the feature) and an info for a
    non-default out_of_plane (ignored)."""
    axisymmetric = is_axisymmetric(settings_values)
    condition = settings_values.get('out_of_plane', PLANE_STRAIN)
    if axisymmetric:
        text = 'geometry axisymmetric'
    elif condition != PLANE_STRAIN:
        text = f'out_of_plane {condition}'
    else:
        return []
    issues = []
    if settings_values.get('piezoelectric') and not (axisymmetric and on_triangles(vctx, physics_spec)):
        issues.append(Issue('error', path, f'piezoelectric needs planar plane strain, not {text}'
                                           + (' (axisymmetric: triangle mesh)' if axisymmetric else '')))
    if axial_wavenumber is not None:
        issues.append(Issue('error', path, f'guided (2.5D) modes (axial_wavenumber) need planar plane strain, not '
                                           f'{text}: leave axial_wavenumber empty'))
    if vctx.study_type in OPTOMECHANICAL_STUDIES and not axisymmetric:   # axisymmetric: em_fdfd_bor pairing (feature)
        issues.append(Issue('error', path, f'the {vctx.study_type} study needs planar plane strain, not {text} (the '
                                           'overlap assumes eps_zz = 0)'))
    if vctx.study_type == EIGENFREQUENCY_STUDY and condition == GENERALIZED_PLANE_STRAIN and not axisymmetric:
        issues.append(Issue('error', path, 'generalized plane strain has no vibration modes (the uniform eps_zz carries '
                                           'no mass): use plane_strain or plane_stress in an eigenfrequency study'))
    if axisymmetric:
        issues.extend(axisymmetric_issues(vctx, physics_spec, path, 'solid mechanics',
                                          axis_consequence='u_r = 0 is held there already and the axis has no area, '
                                                           'so a support or load on it acts on a line'))
        if condition != PLANE_STRAIN:
            issues.append(Issue('info', path, f'out_of_plane {condition} is ignored in geometry axisymmetric (the hoop '
                                              'strain u_r / r takes its place)'))
    return issues


def _triangle_issues(vctx, physics_spec, settings_values, path):
    """A solid on a triangle mesh (solver_fem): errors for guided modes with geometric nonlinearity or
    periodic axes, a study outside _FEM_STUDIES, a planar optomechanics study, a strain-optic coupling from it and a
    'linear' solver other than sparse_direct (SOLID_LINEAR_ROLE keeps cusolver_qr out of its back_end choices); the host
    SuperLU size rule of its dofs (superlu_sized: the eigen factor in a modal study, else the 'linear' one)."""
    from ...solvers.direct_estimates import SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS
    issues = []
    refused = 'is not available on a triangle mesh yet (use a tensor mesh for it)'
    if _guided_triangles(settings_values, vctx.study_type):
        issues.extend(Issue('error', path, f'guided (2.5D) modes (axial_wavenumber) on a triangle mesh do not take '
                                           f'{text}: {remedy}')
                      for text, remedy, on in (
                          ('geometric_nonlinearity', 'use stress_stiffening (the linear static state)',
                           settings_values.get('geometric_nonlinearity')),
                          ('periodic axes', 'use a tensor mesh for a guided Bloch cell',
                           bool(periodic_axes_2d(settings_values))))
                      if on)
    if vctx.study_type not in _FEM_STUDIES:
        issues.append(Issue('error', path, f'the {vctx.study_type} study of solid_mechanics {refused}; a triangle mesh '
                                           f"runs {', '.join(_FEM_STUDIES)}"))
    if vctx.study_type in OPTOMECHANICAL_STUDIES and not is_axisymmetric(settings_values):
        issues.append(Issue('error', path, f'the {vctx.study_type} study of a planar solid on a triangle mesh is not '
                                           'available (the triangle solid pairs with em_fdfd_bor optics in geometry '
                                           'axisymmetric): use a tensor mesh or geometry axisymmetric'))
    for coupling in vctx.spec.couplings:
        if coupling.enabled and coupling.type == STRAIN_OPTIC_COUPLING and coupling.source == physics_spec.name:
            issues.append(Issue('error', ('coupling', coupling.name),
                                f"{STRAIN_OPTIC_COUPLING} from '{physics_spec.name}' on a triangle mesh {refused}"))
    solvers = vctx.solvers(physics_spec) or {}
    resolved = solvers.get('linear')
    if resolved is not None and resolved.solver_type.name != 'sparse_direct':   # back_end: SOLID_LINEAR_ROLE's choices
        issues.append(Issue('error', path, f"linear solver '{resolved.node or resolved.solver_type.name}' is "
                                           f'{resolved.solver_type.name}: on a triangle mesh the solid solves with '
                                           'sparse_direct (host SuperLU, or cuDSS by its opt-in back ends): assign '
                                           'Automatic or a sparse_direct node'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TRIANGLE_MESH:
        _, unknowns, _, _ = _fem_solid_counts(settings_values, mesh, vctx.spec,
                                              _fem_components(settings_values, vctx.study_type))
        if not superlu_sized(vctx, physics_spec, unknowns, 'eigen' if vctx.study_type in MODAL_STUDIES else 'linear',
                             symmetric=not complex_bloch_pencil_2d(settings_values)):
            pass   # cuDSS, MUMPS and PARDISO judge their own estimate
        elif unknowns > SPLU_LIMIT_UNKNOWNS:
            remedy = ("eigen factorization 'cudss' on a GPU, " if vctx.study_type in MODAL_STUDIES
                      else "linear solver back_end 'cudss' on a GPU, ")
            issues.append(Issue('error', path, f'~{unknowns:,} displacement unknowns exceed the {SPLU_LIMIT_UNKNOWNS:,} '
                                               f'limit of the host SuperLU factor: use {remedy}'
                                               f'{host_library_remedy()}, a coarser triangle '
                                               'mesh or discretization linear'))
        elif unknowns > SPLU_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'~{unknowns:,} displacement unknowns exceed ~{SPLU_WARN_UNKNOWNS:,}, '
                                                 f'the practical size of the host SuperLU factor (memory and time '
                                                 f'grow faster than the unknowns); consider {host_library_remedy()}'))
    return issues


def _fem_components(settings_values, study_type=None) -> int:
    """Unknowns per scalar dof on a triangle mesh: 3 for an azimuthal order m >= 1, guided modes (the pencil; their
    plane static state has 2) and piezoelectric (two displacements and the potential), else 2."""
    return 3 if (_azimuthal_order(settings_values) or _guided_triangles(settings_values, study_type)
                 or settings_values.get('piezoelectric')) else 2


def _guided_triangles(settings_values, study_type) -> bool:
    """Guided (2.5D) modes of a triangle solid: axial_wavenumber set in an eigenfrequency study (the only one that
    reads it)."""
    return study_type == EIGENFREQUENCY_STUDY and settings_values.get('axial_wavenumber') is not None


def _tensor_probe_issues(physics_spec):
    """Rectangular-cell mesh: an error per solid_probe of an energy density (triangle meshes only)."""
    return [Issue('error', feature_path(physics_spec, feature),
                  f"probe component {feature.params.get('component')} exists only on a triangle mesh")
            for feature in physics_spec.features
            if feature.enabled and feature.type == 'solid_probe'
            and feature.params.get('component') in ENERGY_DENSITY_FIELDS]


def _tensor_outline_issues(vctx, physics_spec):
    """Rectangular-cell mesh: an error per support or load on an object outline (triangle meshes only)."""
    return [Issue('error', feature_path(physics_spec, feature),
                  f"{feature.type} on the outline of an object ({', '.join(vctx.objects(feature.selection))}) needs a "
                  "triangle mesh (MeshSpec kind 'triangles'); on this rectangular-cell mesh select outer faces (inside "
                  'the domain: Fixed (domain) holds an object, a segment load acts on a drawn line)')
            for feature in physics_spec.features
            if feature.enabled and feature.type in _OUTLINE_FEATURES and vctx.objects(feature.selection)]


def _pml_issues(vctx, physics_spec, settings_values, path, triangles):
    """Elastic PML faces: errors on a rectangular-cell mesh, outside the eigenfrequency / frequency_response studies, at
    target_frequency 0, with sweep_method modal, on x_lo of an axisymmetric solid, and per support / load on a PML face;
    frequency_response: the reflection at the lowest swept frequency below the target
    (definition_common.pml_sweep_issues)."""
    faces = _pml_faces(settings_values)
    if not faces:
        return []
    names = ', '.join(faces)
    if not triangles:
        return [Issue('error', path, f"PML faces ({names}) need a triangle mesh (MeshSpec kind 'triangles'): the "
                                     'rectangular-cell solid has no elastic PML')]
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
    if is_axisymmetric(settings_values) and 'x_lo' in faces:
        issues.append(Issue('error', path, 'pml_x_lo: an axisymmetric solid has its axis (r = 0) on x_lo, which takes no '
                                           'PML: turn pml_x_lo off'))
    for feature in physics_spec.features:
        if not (feature.enabled and (feature.type in SUPPORT_FEATURES or feature.type == 'boundary_load')):
            continue
        held = [face for face in outer_faces(vctx, feature, FACES) if face in faces]
        if held:
            issues.append(refusal_issue(
                vctx.spec, feature_path(physics_spec, feature),
                f"{feature.type} on the PML face(s) {', '.join(held)}: that face is the inner side of the absorbing "
                'ring, a hold or load there would reflect the waves; select other faces', PML_FACE_CONSEQUENCE))
    return issues


def _anisotropic_materials(vctx) -> list:
    """Names of the selected materials that set a c_ij entry (or a crystal entry expanding to them)."""
    return materials_setting(vctx, STIFFNESS_TENSOR_ARRAYS)


def _azimuthal_issues(vctx, physics_spec, settings_values, path, triangles):
    """azimuthal_order m >= 1: the shared rules (azimuthal_order_issues), then errors on a rectangular-cell mesh,
    outside the eigenfrequency / optomechanics / frequency_response studies, per material with c_ij entries (isotropic
    only) and, in a frequency response, per enabled load feature and coupling into the solid (cos(m phi) loads are not
    modelled: prescribed displacements drive)."""
    issues = azimuthal_order_issues(vctx, physics_spec, path, settings_values)
    order = _azimuthal_order(settings_values)
    if not order:
        return issues
    if not triangles:
        issues.append(Issue('error', path, f"azimuthal_order {order} needs a triangle mesh (MeshSpec kind 'triangles'): "
                                           'the rectangular-cell solid solves m = 0 only'))
        return issues
    allowed = MODAL_STUDIES + (FREQUENCY_RESPONSE_STUDY,)
    # a superfluid film on it moves its vibration modes in time (superfluid.wall_in_time)
    in_time = vctx.study_type == TIME_DEPENDENT_STUDY and moves_with_a_film(vctx, physics_spec)
    if vctx.study_type not in allowed and not in_time:
        issues.append(Issue('error', path, f"azimuthal_order {order} is solved by the {' / '.join(allowed)} "
                                           f'studies only (the {vctx.study_type} study would need cos(m phi) loads): '
                                           'set it to 0'))
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY or in_time:
        loads = f'azimuthal_order {order}: cos(m phi) loads are not modelled, drive by prescribed displacements'
        issues.extend(Issue('error', feature_path(physics_spec, feature), f'{loads} ({feature.type})')
                      for feature in physics_spec.features
                      if feature.enabled and feature.type in _AZIMUTHAL_LOAD_FEATURES)
        issues.extend(Issue('error', ('coupling', coupling.name), f'{loads} (a coupled body force from '
                                                                  f"'{coupling.source}')")
                      for coupling in vctx.spec.couplings
                      if coupling.enabled and coupling.target == physics_spec.name
                      and coupling.type != THERMAL_STRAIN_COUPLING)
    issues.extend(Issue('error', ('material', name),
                        f"material '{name}' sets c_ij entries (or a crystal entry): azimuthal_order {order} takes "
                        'isotropic youngs_modulus / poisson_ratio only (the r-phi and z-phi shear moduli are not part of '
                        'the 2D vocabulary)')
                  for name in _anisotropic_materials(vctx))
    return issues


def _nonlinear_issues(vctx, physics_spec, settings_values, path, triangles, static_refused):
    """geometric_nonlinearity: errors on a rectangular-cell mesh, with piezoelectric, an azimuthal order m >= 1, an
    elastic PML and generalized plane strain; infos where it has no nonlinear static solve (static_refused: a free body)
    and in the frequency_response study (linear about the state of the initial stress)."""
    if not settings_values.get('geometric_nonlinearity'):
        return []
    if not triangles:
        return [Issue('error', path, "geometric_nonlinearity needs a triangle mesh (MeshSpec kind 'triangles'): the "
                                     'rectangular-cell solid is linear (small strain) only')]
    issues = []
    if settings_values.get('piezoelectric'):
        issues.append(Issue('error', path, 'geometric_nonlinearity is not available with piezoelectric on (the coupled '
                                           'operator has no total-Lagrangian form): turn one of them off'))
    order = _azimuthal_order(settings_values)
    if order:
        issues.append(Issue('error', path, f'geometric_nonlinearity is not available with azimuthal_order {order} (its '
                                           'cos(m phi) amplitudes have no static solve to linearise about): set '
                                           'azimuthal_order 0 or turn geometric_nonlinearity off'))
    if _pml_faces(settings_values):
        issues.append(Issue('error', path, 'geometric_nonlinearity is not available with an elastic PML (pml_*): the '
                                           'absorbing ring has no nonlinear static state; turn pml_* or '
                                           'geometric_nonlinearity off'))
    if (not is_axisymmetric(settings_values)
            and settings_values.get('out_of_plane', PLANE_STRAIN) == GENERALIZED_PLANE_STRAIN):
        issues.append(Issue('error', path, 'geometric_nonlinearity is not available with generalized plane strain (the '
                                           'eps_zz superposition is linear): use plane_strain, plane_stress or '
                                           'geometry axisymmetric'))
    issues.extend(nonlinear_state_infos(vctx, path, static_refused))
    return issues


def _stored_integrand_issues(vctx, physics_spec, path):
    """Error for a stored field '<solid>.om_integrand' in an optomechanics / quantum_noise study that the solid will not
    list (SolidRenderer: optomechanics.integrand_refusal; the run would refuse it): on a triangle mesh, without an
    enabled optomechanical_coupling, or left out of StudySpec.solved_physics. vctx: the model's study (before
    background_context); another study is the generic stored-field error."""
    name = physics_spec.name
    if (vctx.study_type not in OPTOMECHANICAL_STUDIES
            or f'{name}.om_integrand' not in (vctx.spec.study.stored_fields or [])):
        return []
    entry = f"stored field '{name}.om_integrand'"
    if on_triangles(vctx, physics_spec):
        reason = 'exists on a tensor mesh only (the triangle solid computes no moving-boundary density field)'
    elif not any(feature.enabled and feature.type == OPTOMECHANICAL_COUPLING_FEATURE.name
                 for feature in physics_spec.features):
        reason = (f"needs an enabled {OPTOMECHANICAL_COUPLING_FEATURE.name} feature on '{name}': the "
                  f'{vctx.study_type} study computes the moving-boundary density only for a coupled solid')
    elif not vctx.spec.study.solves(name):
        reason = (f"needs '{name}' solved by the {vctx.study_type} study: StudySpec.solved_physics leaves it out (a "
                  'stationary background physics, its coupling not evaluated)')
    else:
        return []
    return [Issue('error', path, f'{entry} {reason}; remove it from the stored fields')]


def _validate_solid(vctx, physics_spec, settings_values):
    """Physics-level rules (in the study the solid takes: a background physics of StudySpec.solved_physics sees
    'stationary'): supports, CG iteration limit (tensor) or the triangle-mesh rules, materials, eigenfrequency
    densities, the guided axial_wavenumber (eigenfrequency study only, refused by optomechanics, which sets it for
    backward scattering), prestress, the elastic PML (triangles, eigenfrequency / frequency_response), the azimuthal
    order (triangles, eigenfrequency), geometric
    nonlinearity (triangles), mirror planes (face features and normal segment loads on its own symmetry faces, model
    mirror planes no roller holds), a stored om_integrand the solid will not have."""
    path = ('physics', physics_spec.name)
    integrand_issues = _stored_integrand_issues(vctx, physics_spec, path)   # the model's study: background or not
    vctx = background_context(vctx, physics_spec)
    triangles = on_triangles(vctx, physics_spec)
    axial_wavenumber = settings_values.get('axial_wavenumber')
    issues = integrand_issues
    free_body = triangles and free_body_allowed(vctx.study_type, settings_values)
    condition = settings_values.get('out_of_plane', PLANE_STRAIN)
    refused_zz = None
    if not is_axisymmetric(settings_values) and condition == PLANE_STRESS:
        refused_zz = f'out_of_plane {condition} (sigma_zz = 0)'
    held = any(feature.enabled and feature.type in SUPPORT_FEATURES for feature in physics_spec.features)
    order = _azimuthal_order(settings_values) if triangles else 0
    pml = bool(_pml_faces(settings_values)) and triangles
    static_refused = ''
    guided_free = triangles and _guided_triangles(settings_values, vctx.study_type)   # free rigid motions counted
    if order:
        static_refused = f'azimuthal order {order}'
    elif (free_body or guided_free) and not held and not pml and not periodic_axes_2d(settings_values):
        static_refused = 'a free body'
    issues.extend(prestress_issues(vctx, physics_spec, settings_values, path, triangles, refused_zz=refused_zz,
                                   static_refused=static_refused))
    issues.extend(_pml_issues(vctx, physics_spec, settings_values, path, triangles))
    issues.extend(triangle_film_issues(vctx, physics_spec, settings_values))
    bloch_cell = bool(periodic_axes_2d(settings_values))   # its supports are bloch_issues_2d's
    issues.extend(bloch_issues_2d(vctx, physics_spec, settings_values, path, _held_components,
                                  _pml_faces(settings_values), triangles))
    issues.extend(_azimuthal_issues(vctx, physics_spec, settings_values, path, triangles))
    issues.extend(_nonlinear_issues(vctx, physics_spec, settings_values, path, triangles, static_refused))
    if triangles and condition == GENERALIZED_PLANE_STRAIN and not is_axisymmetric(settings_values):
        issues.extend(Issue('error', ('material', name), f"material '{name}' sets an initial stress: generalized "
                                                         'plane strain does not take one (use plane_strain, '
                                                         'plane_stress or axisymmetric)')
                      for name in initial_stress_materials(vctx))
    if not triangles:
        issues.extend(Issue('error', path, f"stored field '{physics_spec.name}.{name}' exists on a triangle mesh only "
                                           '(the rectangular-cell solid stores the real parts and u_abs)')
                      for name in HARMONIC_IMAG_FIELDS + AZIMUTHAL_IMAG_FIELDS + PRESSURE_FIELDS
                      if f'{physics_spec.name}.{name}' in (vctx.spec.study.stored_fields or []))
    if axial_wavenumber is not None and vctx.study_type != EIGENFREQUENCY_STUDY:
        if vctx.study_type in OPTOMECHANICAL_STUDIES:
            issues.append(Issue('error', path, f'axial_wavenumber is set: the {vctx.study_type} study solves '
                                               'plane-strain modes, or with an optomechanical_coupling of scattering '
                                               'backward sets k_z = 2 Re beta itself; leave axial_wavenumber empty'))
        else:
            issues.append(Issue('info', path, f'axial_wavenumber is read only by an {EIGENFREQUENCY_STUDY} study: '
                                              f'the {vctx.study_type} study ignores it'))
        axial_wavenumber = None
    guided_by_study = vctx.study_type in OPTOMECHANICAL_STUDIES and backward_scattering(physics_spec)
    shear_reason = (f'azimuthal order {order}' if order else
                    'guided (2.5D) modes' if axial_wavenumber is not None or guided_by_study else '')
    issues.extend(derived_field_issues(vctx, physics_spec, STRESS_MEASURES_2D, shear_reason))
    issues.extend(fatigue_issues(vctx, physics_spec, shear_reason))
    issues.extend(modal_field_issues(vctx, physics_spec, 2))
    issues.extend(_formulation_issues(vctx, physics_spec, settings_values, path, axial_wavenumber))
    # azimuthal order 1: the sideways translation and tilt need the planar u_x / u_y rule; m >= 2 and a clamped PML ring
    # leave no rigid motion
    issues.extend(_support_issues(vctx, physics_spec, path, axial_wavenumber, guided_by_study,
                                  is_axisymmetric(settings_values) and order != 1, free_body=free_body,
                                  held_elsewhere=order >= 2 or pml or bloch_cell))
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)   # its symmetry faces (model mirror planes)
    issues.extend(own_mirror_face_conflicts(vctx, physics_spec, _FACE_FEATURES, own_mirrors))
    issues.extend(held_face_issues(vctx, physics_spec, ('fixed',), (SPRING_FEATURE, SQUEEZE_FILM, SLIDE_FILM),
                                   'the displacement'))
    issues.extend(_segment_plane_issues(vctx, physics_spec, own_mirrors))
    # a brillouin_scattering drive reports its unheld mirror planes itself (an error): those take no warning here
    drive_planes = set()
    drive_issues = brillouin_issues(vctx, physics_spec, settings_values, drive_planes)
    issues.extend(model_mirror_issues(vctx, physics_spec, path, FACES, axis_held=is_axisymmetric(settings_values),
                                      reported=drive_planes))
    issues.extend(roller_cut_issues(vctx, physics_spec, is_axisymmetric(settings_values)))
    if triangles:
        issues.extend(_triangle_issues(vctx, physics_spec, settings_values, path))
        element_name = f"{settings_values.get('discretization', 'quadratic')} triangle"
    else:
        issues.extend(cg_solver_issues(vctx, physics_spec, path))
        issues.extend(_tensor_probe_issues(physics_spec))
        issues.extend(_tensor_outline_issues(vctx, physics_spec))
        element_name = 'bilinear'
    issues.extend(drive_issues)
    issues.extend(material_issues(vctx, physics_spec, path, SOLID_TYPE_NAME, element_name, tensor=True,
                                  fluid=mixed_formulation(vctx, settings_values)))
    issues.extend(modal_study_issues(vctx, physics_spec, path, MODAL_STUDIES, THERMAL_STRAIN_COUPLING, tensor=True,
                                     stress_stiffening=bool(settings_values.get('stress_stiffening')
                                                            or (triangles
                                                                and settings_values.get('geometric_nonlinearity')))))
    issues.extend(_piezo_issues(vctx, physics_spec, settings_values, path, triangles))
    issues.extend(eigen_search_issues(vctx, path, bool(settings_values.get('piezoelectric'))))
    issues.extend(buckling_issues(vctx, physics_spec, settings_values, path, triangles, 'triangle'))
    issues.extend(pull_in_issues(vctx, physics_spec, path, triangles, 'triangle'))
    issues.extend(anisotropy_issues(vctx, physics_spec, settings_values, path,
                                    guided=axial_wavenumber is not None or guided_by_study))
    issues.extend(frequency_response_issues(vctx, physics_spec, settings_values, path, THERMAL_STRAIN_COUPLING))
    issues.extend(viscoelastic_issues(vctx, physics_spec, settings_values, path, triangles, 2))
    issues.extend(dynamics_issues(vctx, physics_spec, settings_values, path, triangles, 'triangle', 2))
    issues.extend(process_issues(vctx, physics_spec, settings_values, path, triangles))
    issues.extend(connector_issues(vctx, physics_spec, settings_values, path, triangles))
    issues.extend(design_issues(vctx, physics_spec, settings_values, path, triangles, SOLID_MECHANICS.settings, 2))
    return issues


# ---- physics factory callbacks ----
def _create_solid(ctx, physics_spec, values):
    """SolidMechanicsPhysics on ctx.domain with the build's linear (pcg) solver (solid_linear_solver), the 'eigen'
    (arpack_shift_invert) runtime in a modal study and, in an eigenfrequency study, the guided axial_wavenumber (an
    optomechanics study with backward scattering: guided, k_z set by the study; optomechanics_study: its own study
    evaluates its optomechanical couplings, else no om_integrand). A triangle mesh:
    SolidMechanicsFEMPhysics with the 'linear' sparse_direct runtime, the azimuthal order, the elastic
    PML faces, the geometric nonlinearity settings and the guided axial_wavenumber (eigenfrequency study)."""
    study = solid_study(ctx.spec, physics_spec.name)   # a background solid of solved_physics: 'stationary'
    guided = values['axial_wavenumber'] if study == EIGENFREQUENCY_STUDY else None
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        runtimes = ctx.solvers(physics_spec.name)
        solid_type = PiezoSolidFEMPhysics if values['piezoelectric'] else SolidMechanicsFEMPhysics
        solid = solid_type(ctx.domain, linear_solver=runtimes.get('linear'),
                           eigen_solver=runtimes.get('eigen'), target_frequency=values['target_frequency'],
                           geometry=values['geometry'], out_of_plane=values['out_of_plane'],
                           thickness=values['thickness'], discretization=values['discretization'],
                           axial_force=values['axial_force'], bending=values['bending'],
                           bending_moment_x=values['bending_moment_x'],
                           bending_moment_y=values['bending_moment_y'],
                           stress_stiffening=values['stress_stiffening'],
                           free_body=free_body_allowed(solid_study(ctx.spec, physics_spec.name), values),
                           azimuthal_order=_azimuthal_order(values), pml_faces=_pml_faces(values),
                           pml_reflection=values['pml_reflection'],
                           geometric_nonlinearity=values['geometric_nonlinearity'],
                           load_steps=values['load_steps'],
                           nonlinear_tolerance=values['nonlinear_tolerance'],
                           nonlinear_max_iterations=values['nonlinear_max_iterations'],
                           tangent_update=values['tangent_update'], formulation=values['formulation'],
                           dynamics=dynamics_settings(ctx, physics_spec, values),
                           axial_wavenumber=guided, **solver_periodic_arguments(values))
        if values['piezoelectric']:
            solid.set_mirror_planes(solid_mirror_planes(ctx, physics_spec))
        follow_bloch_k(ctx, solid, physics_spec, values, AXES_2D)
        return solid
    solid = SolidMechanicsPhysics(ctx.domain, linear_solver=solid_linear_solver(ctx, physics_spec),
                                  target_frequency=values['target_frequency'],
                                  eigen_solver=ctx.solvers(physics_spec.name).get('eigen'), axial_wavenumber=guided,
                                  guided_by_study=study in OPTOMECHANICAL_STUDIES
                                  and backward_scattering(physics_spec), piezoelectric=values['piezoelectric'],
                                  geometry=values['geometry'], out_of_plane=values['out_of_plane'],
                                  axial_force=values['axial_force'], thickness=values['thickness'],
                                  bending=values['bending'], bending_moment_x=values['bending_moment_x'],
                                  bending_moment_y=values['bending_moment_y'],
                                  optomechanics_study=study in OPTOMECHANICAL_STUDIES,
                                  **solver_periodic_arguments(values))
    if values['piezoelectric']:
        solid.set_mirror_planes(solid_mirror_planes(ctx, physics_spec))
    return solid


_INT64_BYTES = 8
_STENCIL_ENTRIES_PER_DOF = 18   # 3 x 3 neighbour nodes x 2 components (system.ElasticPattern; boundary rows hold fewer)
# host direct factor of A_solve: fill and work of its 18-entry rows over the 5-point factor curves (the entries_per_row
# rule of core.time_estimate.diffusion_time_estimate; uncalibrated: compare summary.json linear counters
# factor_seconds); a cuDSS factor is priced from the entries (direct_estimates.cudss_2d_ops)
_Q1_FILL_SCALE = _STENCIL_ENTRIES_PER_DOF / 5.0
_CUDSS_PLAN_PHASE = 'cuDSS plan'   # transient phase of ElasticSystem's first solve
_GUIDED_ENTRIES_PER_DOF = 27    # 3 x 3 neighbour nodes x 3 components (guided_modes)
# guided host assembly per CSR entry: pattern (layout bool, column int64, position int64, index / row int32), one live
# stencil (float64), the K and M data (float64)
_GUIDED_ASSEMBLY_BYTES_PER_ENTRY = 1 + 2 * _INT64_BYTES + 2 * INT32_BYTES + 3 * FLOAT64_BYTES


# triangle mesh (solver_fem): local dofs per element (P1 3, P2 6), COO entries summed per CSR entry (uncalibrated), the
# SuperLU time of the vector P1 / P2 operator over the 2D 5-point curves, and its factor entries
# (core.memory_estimate.host_element_lu_bytes) on a (walled, periodic) domain: the largest measured + 15 to 20 % (square
# domains, the worst shape; P1 and P2, 8e3 to 5e5 unknowns; walled 9.2, periodic 14.3)
_FEM_LOCAL_DOFS = {'linear': 3, 'quadratic': 6}
_FEM_COO_PER_CSR_ENTRY = 2.0
_FEM_FILL_FACTOR = 3.0
_FEM_LU_FILL = (11.0, 16.5)
# solver_fem output pass (_write_derived_outputs): the derived outputs of _output_values (_point_outputs' strains,
# elastic strains, stresses, von Mises, strain energy, pressure, pressure_im, + kinetic_energy_density), each a host
# float64 nodal array (n_global) and, while the pass runs, an (m, q) array at the dof points plus its stacked copy; the
# primary nodal arrays u_x, u_y (u_z at an azimuthal order), u_abs and, of a shown complex solution, u_x_im, u_y_im
# (u_z_im); per element float64 the derived centroid fields (energy densities, pressure, pressure_im) and the Im u
# centroids of a complex one
_FEM_DERIVED_OUTPUTS = 15
_FEM_CENTROID_OUTPUTS = 4
_COO_ITEM = 'COO assembly (rows, columns, values), beyond the factor that follows'


def _fem_output_items(components, complex_shown, scalar_dofs, local, elements):
    """Host item of the solver_fem nodal display arrays, their element point values and the centroid fields (comment
    above; components 2, or 3 at an azimuthal order; complex_shown: a complex response / damped mode can be shown)."""
    imaginary = components if complex_shown else 0
    nodal = _FEM_DERIVED_OUTPUTS + components + 1 + imaginary
    return (f'nodal outputs ({nodal} x float64), their element point values and centroid fields',
            FLOAT64_BYTES * (nodal * scalar_dofs + (2 + OUTLINE_SHARE) * _FEM_DERIVED_OUTPUTS * local * elements
                             + (_FEM_CENTROID_OUTPUTS + imaginary) * elements))


def _output_moduli_item(elements):
    """Host item of stiffness.harmonic_stiffness_pair (solver_fem._harmonic_moduli) of a shown complex solution: C''
    always and C' where an element is frequency dependent, one float64 array per c_ij name each (an upper bound)."""
    return ("harmonic output moduli C' and C'' of the shown solution (float64 per element)",
            2 * len(STIFFNESS_TENSOR_ARRAYS) * FLOAT64_BYTES * elements)


def _fem_lu_bytes(settings_values, unknowns, components, complex_values=False) -> int:
    """Host bytes of a SuperLU factor of the triangle solid's stiffness or pencil. b unknowns per node fill as b^0.75 at
    equal unknowns (entries b^2 x those of the scalar operator on n / b nodes)."""
    fill = _FEM_LU_FILL[bool(periodic_axes_2d(settings_values))] * (components / 2.0) ** 0.75
    return host_element_lu_bytes(unknowns, fill, complex_values=complex_values)


def _prestress_solved(settings_values, context, with_loads) -> bool:
    """Whether solve_static_state factorises K (or a Newton tangent) on the 'linear' role before the pencils."""
    prestressed = bool(settings_values.get('stress_stiffening') or settings_values.get('geometric_nonlinearity'))
    return _static_state_solved(dict(settings_values, stress_stiffening=prestressed), context, with_loads)


def _fem_solid_counts(settings_values, mesh, spec, components) -> tuple:
    """(elements, vector unknowns, COO entries, CSR entries) of the solid on a triangle mesh estimate: the elements that
    carry displacements (definition_common.solid_share). Piezoelectric: the whole mesh, the potential lives in the void
    too."""
    quadratic = settings_values.get('discretization', 'quadratic') == 'quadratic'
    elements, outline = int(mesh.n_elements), 0
    scalar_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if quadratic else 0)
    if not settings_values.get('piezoelectric'):
        outline = solid_outline_edges(spec, mesh, settings_values)
        scalar_dofs = solid_scalar_dofs(spec, mesh, settings_values)
        elements = max(int(round(elements * solid_share(spec, mesh, settings_values))), 1)
    coo_entries = elements * (components * _FEM_LOCAL_DOFS['quadratic' if quadratic else 'linear']) ** 2
    # an outline edge is summed with no neighbour's: half its node pairs more
    entries = int(coo_entries / _FEM_COO_PER_CSR_ENTRY + 0.5 * outline * (components * (3 if quadratic else 2)) ** 2)
    return elements, components * scalar_dofs, coo_entries, min(entries, coo_entries)


def _fem_memory_estimate(settings_values, mesh, context, shown=()):
    """Triangle mesh: per-element float32 fields, host assembly / factor / eigen items per study, the cuDSS 'linear' and
    'eigen' pool items (kept, or transient per solve) and their factors outside the pool (notes in the body); shown: the
    host items of the fields kept for the report and snapshots."""
    discretization = settings_values.get('discretization', 'quadratic')
    local = _FEM_LOCAL_DOFS[discretization]
    elements = int(mesh.n_elements)
    scalar_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if discretization == 'quadratic' else 0)
    components = _fem_components(settings_values, context.spec.study.type)   # guided: the 3-component pencil
    solid = _fem_solid_counts(settings_values, mesh, context.spec, components)   # the matrices; fields: the whole mesh
    solid_elements, vector_dofs, coo_entries, entries = solid
    n_fields = len(OUTPUT_ARRAYS) + len(INPUT_ARRAYS)
    csr_entry_bytes = FLOAT64_BYTES + INT32_BYTES
    study = context.spec.study.type
    static = study not in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
    on_gpu = context.spec.solver_defaults.backend != 'cpu'   # the K_ff CSR goes to the device for the 'linear' factor
    from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS   # numpy only at module level
    from ...solvers.sparse_direct import CUDSS_BACK_ENDS
    linear_back_end = linear_back_end_at(context, vector_dofs)
    host_factor = linear_back_end not in CUDSS_BACK_ENDS   # cuDSS: device, outside the pool
    # finalize assembles on the host; the device sees K_ff only at the first solve of the run (linear_factor_items)
    run_items = [('output copies', 2 * FLOAT32_BYTES * elements)]
    transient_items, factors, one_at_a_time, factor_phases = [], [], False, {}
    # fill of K_ff and of the pencil (cuDSS, MUMPS, PARDISO)
    fill = factor_fill(mesh, 2 if discretization == 'quadratic' else 1, vector_dofs, components,
                       periodic_axes_2d(settings_values), solid_part(context.spec, mesh, settings_values))
    # the item tuples of each solve step (_fem_method builds the SolveMethod from them)
    parts = {'assembled': [], 'static': [], 'factor': [], 'solve': [], 'stiffened': [], 'newton': [],
             'unit_solves': [], 'outputs': list(run_items), 'reduced': [], 'drives': [], 'device': ()}
    if static or _prestress_solved(settings_values, context, study == EIGENFREQUENCY_STUDY):
        # host Newton tangents (2D) refactorise the kept plan on the device
        held, passing, factors = linear_factor_items(vector_dofs, entries, linear_back_end, on_gpu, fill,
                                                     kept=static,
                                                     refreshed=bool(settings_values.get('geometric_nonlinearity')
                                                                    or study == OPTIMIZATION_STUDY))
        run_items += held
        transient_items += passing
        one_at_a_time = not static   # released before the pencil's factor is planned
        if not static and study == EIGENFREQUENCY_STUDY:   # its phase, never live with the pencil phases
            factor_phases = {factor[0]: LINEAR_STATIC_STATE_PHASE for factor in factors}
        if static:
            factor_labels, solve_labels = split_linear_items(held + passing, factors)
            parts['factor'] += [(label, 0) for label in factor_labels]
            parts['solve'] += [(label, 0) for label in solve_labels]
        else:   # the static state of the pencils, freed before them
            parts['static'] += held + passing + [factor[:1] + (0,) for factor in factors]
    # viscoelastic group terms and the mixed u-p blocks (definition_viscoelastic; inactive outside frequency_response)
    viscoelastic = viscoelastic_counts(context.spec, context.parameters, settings_values, mesh, components, local, 2,
                                       vector_dofs, entries, solid_elements / max(elements, 1))
    # a shown complex solution (the Im u display fields): every frequency response, a mode of a complex pencil
    complex_shown = study == FREQUENCY_RESPONSE_STUDY or (study == EIGENFREQUENCY_STUDY and bool(
        context.material_sets(LOSS_ARRAYS[0]) or _pml_faces(settings_values)
        or complex_bloch_pencil_2d(settings_values)))
    host_items = [('dof maps (full and solid)', 2 * (_INT64_BYTES * local * elements + 2 * _INT64_BYTES * scalar_dofs)),
                  ('element stiffness / body force / held arrays', 20 * FLOAT64_BYTES * elements
                   + 3 * FLOAT64_BYTES * vector_dofs),
                  (_COO_ITEM, (2 * _INT64_BYTES + FLOAT64_BYTES) * coo_entries),
                  ('stiffness CSR and its free-dof copy', 2 * csr_entry_bytes * entries),
                  _fem_output_items(components, complex_shown, scalar_dofs, local, elements), *shown]
    parts['assembled'] += host_items[:4]
    parts['outputs'] += host_items[4:]
    if periodic_axes_2d(settings_values) and (static or _prestress_solved(settings_values, context,
                                                                          study == EIGENFREQUENCY_STUDY)):
        host_items.append((PERIODIC_STATIC_ITEM, 2 * csr_entry_bytes * entries))
        parts['factor' if static else 'static'].append(host_items[-1])
    if settings_values.get('piezoelectric'):
        coupled, electric = coupled_memory_items(elements, local, scalar_dofs, entries,
                                                 not static and bool(_pml_faces(settings_values)))
        host_items += coupled + electric
        parts['assembled'] += coupled
        parts['outputs'] += electric
    eigen = None
    if study == EIGENFREQUENCY_STUDY:
        mass = ('consistent mass CSR', csr_entry_bytes * entries)
        host_items.append(mass)
        parts['assembled'].append(mass)
        pml = bool(_pml_faces(settings_values))
        complex_pencil = bool(context.material_sets(LOSS_ARRAYS[0]) or pml   # complex pencil, factor and vectors
                              or complex_bloch_pencil_2d(settings_values))
        rigid_motions = _estimated_rigid_motions(settings_values, context)
        _, n_basis = eigen_basis_counts(context, vector_dofs, rigid_motions, pml)
        # solve_eigenfrequencies releases the ModalPencil (DevicePencil, factor) after each solve; a complex pencil
        # runs eigs_shifted (the device Krylov-Schur on a DevicePencil), a real one eigsh_shifted
        complex_bloch = complex_bloch_pencil_2d(settings_values)
        eigen_transient, eigen_host_items, eigen_factors, eigen_phases, basis_on_device = eigen_device_items(
            context, vector_dofs, entries, 16 if complex_pencil else FLOAT64_BYTES, dimensions=fill,
            # a Bloch phase: Hermitian or general (P^H A P of a complex symmetric A), not vouched: full, checked terms
            symmetric=not complex_bloch, checked=complex_bloch,
            complex_eigs=complex_pencil, n_basis=n_basis, mass_entries=entries // components,
            # a loss factor leaves M real (float64 in the complex pencil); a PML stretch or a Bloch reduction does not
            mass_bytes=16 if pml or complex_bloch_pencil_2d(settings_values) else FLOAT64_BYTES)
        eigen_host = eigen_host_parts(
            context, vector_dofs, entries, rigid_motions, pml, basis_on_device, symmetric=not complex_bloch,
            complex_values=complex_pencil, factor_bytes=_fem_lu_bytes(settings_values, vector_dofs, components),
            fill=fill, counted=counts_vibrations(context, settings_values,
                                                 not (pml or context.material_sets(LOSS_ARRAYS[0]))))
        host_items.extend(eigen_host_items_of(eigen_host))
        transient_items += eigen_transient
        factors += eigen_factors
        factor_phases.update(eigen_phases)
        host_items.extend(eigen_host_items)
        parts['device'] = (eigen_transient, eigen_host_items, eigen_factors)
        eigen = {'rigid_motions': rigid_motions, 'pml': pml, 'basis_on_device': basis_on_device,
                 'complex': complex_pencil, 'host': eigen_host}
        if pml:
            stretched = ('stretched PML stiffness and mass (complex CSR)', 2 * (16 + INT32_BYTES) * entries)
            host_items.append(stretched)
            parts['assembled'].append(stretched)
        if context.material_sets(LOSS_ARRAYS[0]):   # a shown damped mode's Re(C* eps): _harmonic_moduli
            host_items.append(_output_moduli_item(elements))
            parts['outputs'].append(host_items[-1])
        if settings_values.get('stress_stiffening'):
            host_items.append(('geometric stiffness K_sigma and K + K_sigma (float64 CSR)',
                               2 * csr_entry_bytes * entries))
            parts['stiffened'].append(host_items[-1])
        if _guided_triangles(settings_values, study):   # finish: the group velocities after the solve
            host_items.append(('guided dK / dk_z of the group velocities (CSR, complex with a loss or PML)',
                               (2 if complex_pencil else 1) * csr_entry_bytes * entries))
            parts['outputs'].append(host_items[-1])
    elif study == FREQUENCY_RESPONSE_STUDY:   # K factor never built; the kept HarmonicSystem on the 'linear' runtime
        # mixed u-p: the pencil over [u; p] (counts.unknowns / entries: + n_p, + 2 nnz(B) + the pressure blocks)
        unknowns, pencil_entries = viscoelastic.unknowns, viscoelastic.entries
        # an elastic PML: loss and mass stretched (complex CSR) and, displacement formulation, the stretched K of the
        # pencil (_pml_stiffness, kept beside the static K); mixed builds no stretched K (its saddle blocks are)
        pml = bool(_pml_faces(settings_values))
        pencil_csr_bytes = (16 + INT32_BYTES) if pml else csr_entry_bytes
        values_kind = '(complex: elastic PML)' if pml else '(float64)'
        loss_mass = ('frequency response loss and mass CSR ' + values_kind, 2 * pencil_csr_bytes * entries)
        operator_copies = ('frequency response complex operator copies', 5 * (16 + INT32_BYTES) * pencil_entries)
        solution = ('frequency response solution vectors (complex)', 4 * 16 * unknowns)
        host_items.extend((loss_mass, operator_copies, solution))
        parts['assembled'].append(loss_mass)
        film_copies = padded_pencil_items(context.physics_spec, pencil_entries, 16 if pml else FLOAT64_BYTES,
                                          bool(context.material_sets(LOSS_ARRAYS[0])))
        host_items.extend(film_copies)
        parts['assembled'] += film_copies
        parts['factor'].append(operator_copies)
        parts['solve'].append(solution)
        if pml and not viscoelastic.mixed:
            host_items.append(('frequency response stretched PML stiffness (complex CSR)',
                               (16 + INT32_BYTES) * entries))
            parts['assembled'].append(host_items[-1])
        if settings_values.get('stress_stiffening') and static_background(context, PRESTRESS_ARRAYS,
                                                                          THERMAL_STRAIN_COUPLING):
            host_items.append(('geometric stiffness K_sigma and K + K_sigma ' + values_kind,
                               2 * pencil_csr_bytes * entries))
            parts['stiffened'].append(host_items[-1])
        if context.material_sets(LOSS_ARRAYS[0]) or viscoelastic.active:   # _harmonic_moduli of the shown response
            host_items.append(_output_moduli_item(elements))
            parts['outputs'].append(host_items[-1])
        # HarmonicSystem keeps K real without a loss (real stays real): the K term of the pencil is complex only with
        # a loss factor or a PML stretch, the factor also with a frequency term (complex coefficients, added per
        # frequency); a lossless pencil without them has real terms and a real factor
        lossy, complex_factor = _harmonic_complexity(settings_values, context, viscoelastic)
        kind = 'complex' if complex_factor else 'real'
        if host_factor:   # the saddle point fills as (dofs per node)^2 over the u-only heuristic (fill_scale)
            factor_items = host_factor_items(linear_back_end, f'frequency response {kind} SuperLU L + U (heuristic)',
                                             _fem_lu_bytes(settings_values, vector_dofs, components, complex_factor)
                                             * viscoelastic.fill_scale,
                                             unknowns, pencil_entries, complex_values=complex_factor,
                                             fill=scaled_fill(fill, viscoelastic))
            host_items.extend(factor_items)
            parts['factor'] += factor_items
        else:   # the kept HarmonicSystem: cuDSS LDL^T refreshed from the DevicePencil (K + j L, M) on the summed pattern
            buffers, pencil, kept_solution = harmonic_pencil_items(   # a stretched mass is complex
                unknowns, pencil_entries, linear_back_end,
                (16 if lossy or pml else FLOAT64_BYTES, 16 if pml else FLOAT64_BYTES))
            run_items += [buffers, pencil, kept_solution]
            factors.append(('frequency response cuDSS factor', unknowns, pencil_entries,
                            16 if complex_factor else FLOAT64_BYTES, scaled_fill(fill, viscoelastic),
                            linear_back_end == 'cudss_mixed'))
            parts['factor'] += [pencil, factors[-1][:1] + (0,)]
            parts['solve'] += [buffers, kept_solution]
        parts['reduced'] = reduced_sweep_memory_items(context, unknowns, pencil_entries)
        host_items.extend(parts['reduced'])
        # brillouin_scattering drives: columns, functional weights, bind / reference temporaries (definition_brillouin)
        drive_host, drive_run, drive_transient = brillouin_memory_items(
            context, settings_values, mesh, unknowns=unknowns, vector_dofs=vector_dofs, local=local,
            components=components, device=not host_factor, moduli_kept=viscoelastic.moduli)
        host_items += drive_host
        run_items += drive_run
        transient_items += drive_transient
        parts['drives'] += drive_host + drive_run
        parts['solve'] += drive_transient   # the previous column's solution beside the next column solve
    else:
        if host_factor:
            factor_items = host_factor_items(linear_back_end, 'SuperLU L + U factors (float64, heuristic)',
                                             _fem_lu_bytes(settings_values, vector_dofs, components), vector_dofs,
                                             entries, fill=fill)
            if linear_back_end not in HOST_DIRECT_BACK_ENDS:   # sparse_direct.SuperLUOrdering.remember: the pattern,
                # its permuted copy and the gather kept (16 bytes per entry), 28 more of sort keys before the outputs
                factor_items += (('ordering kept with the factor (patterns, gather)', 16 * entries
                                  + phase_before_items(28 * entries, host_items[4][1])),)
            host_items.extend(factor_items)
            parts['factor'] += factor_items
        if settings_values.get('out_of_plane') == GENERALIZED_PLANE_STRAIN and not is_axisymmetric(settings_values):
            host_items.append(('generalized plane strain unit loads and solutions (3 + 3 x float64)',
                               6 * FLOAT64_BYTES * vector_dofs))
            parts['unit_solves'].append(host_items[-1])
    if settings_values.get('geometric_nonlinearity'):   # the Newton tangent replaces K in the 'linear' factor
        # fem.elasticity.TangentAssembler: per element group the rule points / gradients / weights and C, the int32
        # scatter map of every element-block entry, element vector dofs, the pattern and its free restriction (int32
        # indices and take)
        rule_points = 12 if is_axisymmetric(settings_values) else (6 if discretization == 'quadratic' else 3)
        assembler_bytes = (solid_elements * (rule_points * (2 * local + 4) * FLOAT64_BYTES + 16 * FLOAT64_BYTES
                                       + components * local * _INT64_BYTES) + INT32_BYTES * coo_entries
                           + 3 * INT32_BYTES * entries)
        newton_items = [('Newton tangent K_T CSR and its free-dof copy', 2 * csr_entry_bytes * entries),
                        ('Newton vectors (state, internal force, residual, correction, proposal, load)',
                         6 * FLOAT64_BYTES * vector_dofs),
                        ('Newton tangent assembler: rule gradients, scatter map, pattern and free take',
                         assembler_bytes)]
        if settings_values.get('tangent_update') == 'when_slow':   # modified Newton keeps the held-dof rows only
            # outer-edge dofs: boundary edges 2 n_edges - 3 n_elements, or the solid's outlines (a closed loop: as many
            # nodes as edges; P2: + one dof per edge)
            boundary = max(2 * int(mesh.n_edges) - 3 * elements,
                           solid_outline_edges(context.spec, mesh, settings_values))
            held_host, _ = definition3d.held_tangent_rows((2 if discretization == 'quadratic' else 1) * boundary,
                                                          components, entries / max(vector_dofs, 1), device=False)
            newton_items.append(('modified Newton: held-dof rows of the held tangent (outer-edge dofs)', held_host))
        host_items.extend(newton_items)
        parts['newton' if static else 'static'] += newton_items
        if not static and host_factor:   # the static state of the pencil is factorised too
            tangent_factor = host_factor_items(linear_back_end,
                                               'SuperLU L + U factors of the Newton tangent (float64, heuristic)',
                                               _fem_lu_bytes(settings_values, vector_dofs, components), vector_dofs,
                                               entries, fill=fill)
            host_items.extend(tangent_factor)
            parts['static'] += tangent_factor
    # the element moduli (every study, once any modulus / viscoelastic array exists) and the group / mixed items
    extra_host, extra_run = viscoelastic_memory_items(
        viscoelastic, elements=elements, local=local, scalar_dofs=scalar_dofs, matrix_rows=vector_dofs,
        mass_entries=entries // components, back_end=linear_back_end,
        loss=context.material_sets(LOSS_ARRAYS[0]), dimensions=2,
        stretched=study == FREQUENCY_RESPONSE_STUDY and bool(_pml_faces(settings_values)))
    host_items += extra_host
    run_items += extra_run
    prestressed = settings_values.get('stress_stiffening') or settings_values.get('geometric_nonlinearity')
    if not (prestressed or stiffness_follows_state(context) or reused_sweep(context.spec)
            or _guided_triangles(settings_values, study)   # its group velocities assemble once more
            or study in (OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY, FREQUENCY_RESPONSE_STUDY)):
        # one assembly, in the build and freed there: before the only factor
        later = sum(size for label, size in host_items if 'L + U' in label or 'LDL^T' in label)
        host_items = [(label, phase_before_items(size, later) if label == _COO_ITEM else size)
                      for label, size in host_items]
    estimate = MemoryEstimate.from_items(((f'fields ({n_fields} x float32 per element)',
                                           n_fields * FLOAT32_BYTES * elements),
                                          ('window element mask', BOOL_BYTES * elements)),
                                         host_items=host_items, run_items=run_items, transient_items=transient_items,
                                         host_search_labels=(() if eigen is None else
                                                             _searched_labels(eigen['host'], parts['device'][1])),
                                         **cudss_external(factors, one_at_a_time=one_at_a_time, phases=factor_phases))
    method = _fem_method(settings_values, context, parts, split_viscoelastic_items(extra_host + extra_run),
                         eigen=eigen, viscoelastic=viscoelastic, vector_dofs=vector_dofs, entries=entries,
                         scalar_dofs=vector_dofs // components, static=static)
    return with_method(estimate, method,
                       given=(*host_items, *run_items, *transient_items, *(factor[:1] for factor in factors)))


def _fem_method(settings_values, context, parts, viscoelastic_steps, *, eigen, viscoelastic, vector_dofs, entries,
                scalar_dofs, static):
    """SolveMethod of the triangle solid's study (definition_methods) over the item tuples of its steps (`parts` of
    _fem_memory_estimate; viscoelastic_steps: split_viscoelastic_items): the static solve of the 'linear' direct job
    (geometric nonlinearity: the Newton ramp), the modal pencil of the 'eigen' job after an optional static state
    (eigen: its pencil facts), or the frequency response on the 'linear' job."""
    study = context.spec.study.type
    order = settings_values.get('discretization', 'quadratic')
    element = 'p2' if order == 'quadratic' else 'p1'   # the elastic_element picture
    ring = _azimuthal_order(settings_values) if is_axisymmetric(settings_values) else -1
    piezoelectric = bool(settings_values.get('piezoelectric'))
    formulation = formulation_of(piezoelectric=piezoelectric, ring=ring,
                                 guided=_guided_triangles(settings_values, study))
    where = ('The displacements ' + ('and the electric potential ' if piezoelectric else '')
             + f'sit on the {scalar_dofs:,} nodes of the {order} triangles: {vector_dofs:,} '
             'unknowns. The build assembles the stiffness matrix on the processor.')
    assembled = item_labels(parts['assembled']) + tuple(viscoelastic_steps['assemble'])
    outputs = item_labels(parts['outputs']) + tuple(viscoelastic_steps['fields'])
    back_end = linear_back_end(context, vector_dofs)
    nonlinear = bool(settings_values.get('geometric_nonlinearity'))
    before = ()
    prestressed = bool(settings_values.get('stress_stiffening')) or nonlinear
    if parts['static'] or parts['stiffened'] or (prestressed and not static):   # before the pencils
        with_loads = study != FREQUENCY_RESPONSE_STUDY
        before = prestress_steps(back_end, with_loads=with_loads,
                                 static=item_labels(parts['static']),
                                 static_work=(STATIC_UPLOAD_ITEM, STATIC_OUTPUTS_ITEM, TANGENT_ITEM),
                                 stiffened=item_labels(parts['stiffened']),
                                 stiffened_work=(K_SIGMA_ITEM, K_SIGMA_SUM_ITEM), ring=ring,
                                 refused=_static_refusal(settings_values, context),
                                 solved=_prestress_solved(settings_values, context, with_loads), nonlinear=nonlinear,
                                 load_steps=int(settings_values.get('load_steps') or 1),
                                 iterations_per_step=_NEWTON_ITERATIONS_PER_STEP,
                                 tangent_update=settings_values.get('tangent_update', 'every_iteration'))
    if study == EIGENFREQUENCY_STUDY and eigen is not None:
        device_transient, device_host, device_factors = parts['device'] or ((), (), ())
        device_factor, device_applied = split_eigen_items(device_transient)
        host = eigen['host']
        loss = bool(context.material_sets(LOSS_ARRAYS[0]))
        text = ' The loss factor makes the stiffness complex.' if loss else ''
        periodic = bool(periodic_axes_2d(settings_values))
        if periodic:
            text += ' The periodic sides are tied with the Bloch phase.'
        return modal_method(
            context, unknowns=vector_dofs, row_entries=entries // max(vector_dofs, 1),
            target_frequency=settings_values.get('target_frequency', 0.0), n_resonances=modal_resonance_count(context),
            factorization=eigen_factorization(context.solvers, vector_dofs,
                                              symmetric=not complex_bloch_pencil_2d(settings_values)),
            symmetric=True, lanczos=not (loss or eigen['pml']), krylov_schur=eigen['basis_on_device'],
            basis_on_device=eigen['basis_on_device'], n_wanted=host['n_wanted'], n_basis=host['n_basis'],
            matrices_text=text, matrix_terms=('bloch',) if periodic else (), rigid_motions=eigen['rigid_motions'],
            pml=eigen['pml'], assembled=assembled + item_labels(host['copies']),
            assembly_work=(STIFFNESS_ASSEMBLY_ITEM, CONSISTENT_MASS_ITEM, PENCIL_RESTRICTION_ITEM)
            + ((LOSS_ASSEMBLY_ITEM, LOSS_SUM_ITEM) if loss else ()),
            before=before, factor=item_labels(host['factor'], device_host, device_factors) + device_factor,
            applied=device_applied, basis=item_labels(host['basis']), eigenvectors=item_labels(host['eigenvectors']),
            mode_shapes=item_labels(host['modes']) + outputs, shown_work=(MODE_OUTPUTS_ITEM,), set_up=where,
            element=element, formulation=formulation)
    if study == FREQUENCY_RESPONSE_STUDY:
        text = ' Mixed formulation: the pressure joins the unknowns.' if viscoelastic.mixed else ''
        if viscoelastic.active:
            text += ' Viscoelastic materials add terms that change with the frequency.'
        if _pml_faces(settings_values):
            text += ' The absorbing layer makes them complex.'
        return response_method(
            context, unknowns=viscoelastic.unknowns, role='linear',
            back_end=linear_back_end(context, viscoelastic.unknowns), matrices_text=text, assembled=assembled,
            assembly_work=(STIFFNESS_ASSEMBLY_ITEM, MASS_LOSS_ASSEMBLY_ITEM, HARMONIC_TERMS_ITEM),
            assembly_also=VISCOELASTIC_WORK['assemble'], before=before,
            drives=(drive_step(context.physics_spec, created=item_labels(parts['drives'])) if parts['drives']
                    else None),
            factor=item_labels(parts['factor']) + tuple(viscoelastic_steps['factorise']),
            factor_also=VISCOELASTIC_WORK['factorise'], solve=item_labels(parts['solve']),
            solve_also=(HARMONIC_RHS_ITEM,), reduced=item_labels(parts['reduced'][:3]),
            modes=item_labels(parts['reduced'][3:]), outputs=outputs, outputs_work=(FULL_OUTPUTS_ITEM,),
            outputs_also=VISCOELASTIC_WORK['fields'], set_up=where, element=element,
            formulation=formulation_of(piezoelectric=piezoelectric, ring=ring, viscoelastic=viscoelastic))
    follows = stiffness_follows_state(context) or study == OPTIMIZATION_STUDY   # each design has its own stiffness
    if nonlinear and static:
        solve_steps = newton_steps(back_end, load_steps=int(settings_values.get('load_steps') or 1),
                                   iterations_per_step=_NEWTON_ITERATIONS_PER_STEP,
                                   tangent=item_labels(parts['newton']), tangent_work=(TANGENT_ITEM,),
                                   factor=item_labels(parts['factor']), solve=item_labels(parts['solve']),
                                   tangent_update=settings_values['tangent_update'])
    else:
        solve_steps = direct_static_steps(back_end, factor=item_labels(parts['factor']),
                                          solve=item_labels(parts['solve']), refactorised=follows)
    if study == TIME_DEPENDENT_STUDY and moves_with_a_film(context, context.physics_spec):
        solve_steps = (*solve_steps, UNDER_FILM_STEP)
    unit_terms = (len(BENDING_TERMS[settings_values.get('bending', 'xy')])
                  if parts['unit_solves'] else 0)
    return static_method(unknowns=vector_dofs, row_entries=entries // max(vector_dofs, 1), solve_steps=solve_steps,
                         assembled=assembled, assembly_work=(STIFFNESS_ASSEMBLY_ITEM,),
                         coupled=coupled_solid(context), unit_solves=item_labels(parts['unit_solves']),
                         unit_terms=unit_terms, outputs=outputs, outputs_work=(LOAD_OUTPUTS_ITEM,), set_up=where,
                         element=element, formulation=formulation)


def _window_elements(mesh):
    """(elements along x, along y) of the physical window of a tensor MeshEstimate."""
    sides = mesh.npml_sides
    return int(mesh.nx) - sides['x_lo'] - sides['x_hi'], int(mesh.ny) - sides['y_lo'] - sides['y_hi']


def _memory_estimate(settings_values, mesh, context):
    """MechanicsFields2D plus the window ElasticSystem counted from its allocations, per-solve temporaries by phase (a
    triangle mesh: _fem_memory_estimate; a background solid of StudySpec.solved_physics: as stationary)."""
    if mesh.kind == TRIANGLE_MESH:   # the fields kept follow the study that runs, a background solid's too
        settings_values = bloch_memory_settings(settings_values, context)
        shown = shown_field_items(context, mesh, element_order(settings_values), shown_state_count(context))
        return _fem_memory_estimate(settings_values, mesh, background_context(context, context.physics_spec), shown)
    context = background_context(context, context.physics_spec)
    precision = linear_solver_precision(context)
    mixed = linear_solver_mixed(context)   # float64 system, float32 inner CG (system.ElasticSystem._bind_if_stale)
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    n_x, n_y = _window_elements(mesh)
    elements = n_x * n_y
    dofs = 2 * (n_x + 1) * (n_y + 1)
    entries = _STENCIL_ENTRIES_PER_DOF * dofs
    n_fields = len(OUTPUT_ARRAYS) + len(INPUT_ARRAYS)
    fields = MemoryEstimate.from_items(((f'fields ({n_fields} x float32)',
                                         n_fields * FLOAT32_BYTES * int(mesh.n_cells)),))
    cudss = cudss_back_end(context.solvers)   # sparse_direct: a factor of A_solve per assembly, no PCG workspace
    # host SuperLU / MUMPS / PARDISO of A_solve ('' otherwise)
    host_back_end = sized_direct(linear_solver_direct(context), dofs)
    study = context.spec.study.type
    # the pcg binding waits for the first static solve (ElasticSystem._bind_if_stale): modal and frequency-response
    # runs never solve the static system, piezoelectric ones (plane strain only) solve it by host SuperLU
    generalized = (settings_values.get('out_of_plane') == GENERALIZED_PLANE_STRAIN
                   and not is_axisymmetric(settings_values))
    pcg_bound = not (cudss or host_back_end or study in MODAL_STUDIES or study == FREQUENCY_RESPONSE_STUDY
                     or settings_values.get('piezoelectric'))
    # unknown, held values, applied load, rhs, CG unknown; held mask and its rigid-check copy; held-u_z node mask; a
    # bound pcg: its workspace (residual, direction, CSR product, preconditioned; mixed: float32 + the float64 outer
    # vectors and the float32 CSR values) and inverse node blocks (3 per node; mixed: float32 only, + the two CSR
    # product outputs float64 + float32)
    vectors = (5 * value_bytes + 2 * BOOL_BYTES) * dofs + BOOL_BYTES * (dofs // 2)
    if pcg_bound:
        vectors += workspace_bytes(dofs, 'mixed' if mixed else SOLVER_PRECISIONS[precision], jacobi=False,
                                   csr_entries=entries if mixed else 0)
        vectors += (3 * FLOAT32_BYTES * (dofs // 2) + (FLOAT64_BYTES + FLOAT32_BYTES) * dofs if mixed
                    else 3 * value_bytes * (dofs // 2))
    # stencil positions (int32 below 2^31 stencil slots, else int64), indices / entry rows (int32) per entry; indptr per
    # dof, diagonal-block positions
    pattern = ((INT32_BYTES if entries < 2 ** 31 else _INT64_BYTES) + 2 * INT32_BYTES) * entries + (
        INT32_BYTES + 2 * _INT64_BYTES) * dofs
    # A_solve data (the full K is not kept) and the float64 K rows of the held dofs for reactions (held_rows: booked
    # for every outer face held in both components; a fixed_domain region adds its own rows)
    n_x_nodes, n_y_nodes = n_x + 1, n_y + 1
    held_dofs = 4 * (n_x_nodes + n_y_nodes)
    operators = value_bytes * entries + held_dofs * (_STENCIL_ENTRIES_PER_DOF * (FLOAT64_BYTES + INT32_BYTES)
                                                     + INT32_BYTES + _INT64_BYTES)
    # fixed values, free, fixed coupling, kept load; element area, applied body force (2, with a body_force feature:
    # solver._applied_body_force), the ten kept stiffness coefficients (stiffness.ElementStiffness); solid mask and its
    # rigid-check copy
    body_force = any(feature.enabled and feature.type == 'body_force' for feature in context.physics_spec.features)
    assembly = (4 * value_bytes * dofs
                + ((11 + 2 * int(body_force)) * value_bytes + 2 * BOOL_BYTES) * elements)
    # + the element_stiffness / plane-stress condensation temporaries (E, nu, Lame pair, 6 condensed coefficients)
    build_extra = (BOOL_BYTES + 2 * _INT64_BYTES + value_bytes) * entries + 40 * dofs + 10 * value_bytes * elements
    # load copy, SpMV and output temporaries of one static solve
    transient_items = [('static solve', 'solve temporaries', (2 * dofs + 20 * elements) * value_bytes)]
    run_items, factors, factor_phases = [], (), {}
    if generalized:
        # kept load and solution per free eps_zz term (_unit_axial_solve until the next _assemble), the summed load
        # copy, the eps_zz centre field
        n_terms = len(BENDING_TERMS[settings_values.get('bending', 'xy')])
        run_items.append(('generalized plane strain unit solves',
                          (2 * n_terms + 1) * value_bytes * dofs + value_bytes * elements))
    if stiffness_follows_state(context):
        # stencil, gathered data, product temporary and the new A_solve; the old A_solve and its pcg binding are
        # released first (ElasticSystem._release_binding), so the kept A_solve item covers one of the four
        transient_items.append(('stiffness re-assembly', 'stiffness re-assembly (state-dependent stiffness)',
                                3 * value_bytes * entries))
    host_items = ()
    guided = ((study == EIGENFREQUENCY_STUDY and settings_values.get('axial_wavenumber') is not None)
              or (study in OPTOMECHANICAL_STUDIES and backward_scattering(context.physics_spec)))
    piezoelectric = bool(settings_values.get('piezoelectric'))
    # the item tuples of each solve step (definition_methods builds the SolveMethod from them)
    parts = {'assembled': [item for item in transient_items if item[0] == 'stiffness re-assembly'],
             'unit_solves': list(run_items), 'outputs': [item for item in transient_items if item[0] == 'static solve'],
             'factor': [], 'solve': [], 'device': (), 'reduced': [], 'drives': [], 'eigen_host': {}}
    pencil_dofs, pencil_entries = dofs, entries

    def grid_fill(components):
        """Fill of an operator of `components` per node of the window, for MUMPS / PARDISO."""
        axes = periodic_axes_2d(settings_values)
        return FactorFill(box_dissection_entries((n_x_nodes, n_y_nodes), components,
                                                 periodic=('x' in axes, 'y' in axes)))
    complex_bloch = complex_bloch_pencil_2d(settings_values)
    pencil_kind = {'symmetric': not complex_bloch, 'complex_values': complex_bloch,
                   'counted': counts_vibrations(context, settings_values)}
    if guided:
        guided_dofs = 3 * (dofs // 2)
        guided_entries = _GUIDED_ENTRIES_PER_DOF * guided_dofs
        pencil_dofs, pencil_entries = guided_dofs, guided_entries
        shown = ('guided shown u_z amplitude', value_bytes * (dofs // 2))
        run_items.append(shown)
        parts['outputs'].append(shown)
        temporaries = ('eigen assembly', 'guided density / Lame temporaries of the host copies',
                       4 * value_bytes * elements)
        transient_items.append(temporaries)
        eigen_transient, eigen_host_items, factors, factor_phases, _ = eigen_device_items(
            context, guided_dofs, guided_entries, FLOAT64_BYTES)
        transient_items += eigen_transient
        guided_assembly = ('guided 2.5D host assembly (pattern, stencil, K and M)',
                           _GUIDED_ASSEMBLY_BYTES_PER_ENTRY * guided_entries)
        parts['assembled'] += [temporaries, guided_assembly]
        parts['device'] = (eigen_transient, eigen_host_items, factors)
        parts['eigen_host'] = eigen_host_parts(context, guided_dofs, guided_entries, fill=grid_fill(3), **pencil_kind)
        host_items = (guided_assembly, *eigen_host_items_of(parts['eigen_host']), *eigen_host_items)
    elif piezoelectric:
        piezo_assembly, piezo_factor = _piezo_host_items(dofs // 2)
        if study in MODAL_STUDIES:
            coupled_dofs = PIEZO_COMPONENTS * (dofs // 2)
            parts['eigen_host'] = eigen_host_parts(
                context, coupled_dofs, _GUIDED_ENTRIES_PER_DOF * coupled_dofs, fill=grid_fill(PIEZO_COMPONENTS),
                **pencil_kind)
            piezo_factor = eigen_host_items_of(parts['eigen_host'])
        host_items = piezo_assembly + piezo_factor
        parts['assembled'] += list(piezo_assembly)
        if study not in MODAL_STUDIES:   # the static factor (modal: the eigen host items, mapped by _tensor_method)
            parts['factor'] += list(piezo_factor)
        if study in MODAL_STUDIES:   # the coupled (K, M) ShiftPencil
            pencil_dofs, pencil_entries = coupled_dofs, _GUIDED_ENTRIES_PER_DOF * coupled_dofs
            eigen_transient, eigen_host_items, factors, factor_phases, _ = eigen_device_items(
                context, coupled_dofs, _GUIDED_ENTRIES_PER_DOF * coupled_dofs, FLOAT64_BYTES)
            transient_items += eigen_transient
            host_items += eigen_host_items
            parts['device'] = (eigen_transient, eigen_host_items, factors)
        if study == FREQUENCY_RESPONSE_STUDY:
            response_items = frequency_response_host_items(PIEZO_COMPONENTS * (dofs // 2), complex_factor=bool(
                context.material_sets(LOSS_ARRAYS[0]) or context.material_sets(LOSS_ARRAYS[1])))
            host_items += response_items
            _split_response_items(parts, response_items)
    elif study in MODAL_STUDIES:
        # K and M are host float64 stencils (_build_harmonic_operators, xp=np): on the device only the density
        # temporaries and the (plane-stress condensed) coefficients before their host copies
        mass = ('eigen assembly', 'eigen density / coefficient temporaries of the host copies',
                8 * value_bytes * elements)
        transient_items.append(mass)
        parts['assembled'].append(mass)
        eigen_transient, eigen_host_items, factors, factor_phases, _ = eigen_device_items(
            context, dofs, entries, FLOAT64_BYTES, mass_entries=entries // 2)   # Q1 mass: one component per row
        transient_items += eigen_transient
        parts['device'] = (eigen_transient, eigen_host_items, factors)
        parts['eigen_host'] = eigen_host_parts(context, dofs, entries, fill=grid_fill(2), **pencil_kind)
        host_items = (*eigen_host_items_of(parts['eigen_host']), *eigen_host_items)
    elif study == FREQUENCY_RESPONSE_STUDY:   # host stencils of K, loss, M and the complex factor per frequency
        stencils = ('frequency response host stencils', 3 * _GUIDED_ASSEMBLY_BYTES_PER_ENTRY * entries)
        response_items = frequency_response_host_items(dofs, complex_factor=bool(context.material_sets(LOSS_ARRAYS[0])))
        host_items = (stencils, *response_items)
        parts['assembled'].append(stencils)
        _split_response_items(parts, response_items)
        # brillouin_scattering drives (definition_brillouin): columns, bind / reference temporaries. The items above
        # are the peak of one factorisation of the kept HarmonicSystem (solver._kept_harmonic, with or without
        # drives: its pencil arrays live between frequencies, the factor, real without a loss factor, is dropped after
        # each frequency's readouts)
        drive_host, _, _ = brillouin_memory_items(context, settings_values, mesh, unknowns=dofs, vector_dofs=dofs,
                                                  local=4, components=2, device=False, moduli_kept=False)
        host_items += tuple(drive_host)
        parts['drives'] = list(drive_host)
    elif host_back_end:   # the static solid's host factor of A_solve (gpu backend: of a downloaded copy)
        host_items = (('A_solve CSR copy for the host factor (float64)', (FLOAT64_BYTES + INT32_BYTES) * entries),
                      *host_factor_items(host_back_end, 'SuperLU L + U factors of A_solve (float64, heuristic)',
                                         _Q1_FILL_SCALE * host_real_lu_bytes(dofs), dofs, entries, fill=grid_fill(2)))
        parts['factor'] += list(host_items)
    if study in MODAL_STUDIES and complex_bloch_pencil_2d(settings_values):   # complex P^H K P: factor, vectors
        host_items = tuple((name, 2 * value) for name, value in host_items)
    if study == FREQUENCY_RESPONSE_STUDY:   # density, loss and amplitude window temporaries on the device
        temporaries = ('frequency response', 'frequency response device temporaries', 6 * value_bytes * elements)
        transient_items.append(temporaries)
        parts['outputs'].append(temporaries)
        parts['reduced'] = reduced_sweep_memory_items(context, dofs, entries)
        host_items = (*host_items, *parts['reduced'])
    system_items = [('node vectors', vectors), ('sparse pattern', pattern), ('assembled operators', operators),
                    ('assembly arrays', assembly)]
    if settings_values.get('piezoelectric'):
        # shown nodal phi; window e (6) and eps (3) copies of the assembly; the material arrays the solver adds
        system_items.append(('piezoelectric device arrays', value_bytes * (dofs // 2) + 9 * value_bytes * elements))
        added = sum(1 for name in PIEZO_DEFAULTS if not context.material_sets(name))
        if added:
            system_items.append((f'piezoelectric material arrays ({added} x float32)',
                                 added * FLOAT32_BYTES * int(mesh.n_cells)))
    system = MemoryEstimate.from_items(system_items, build_extra=build_extra, host_items=host_items,
                                       run_items=run_items, transient_items=transient_items,
                                       host_search_labels=(_searched_labels(parts['eigen_host'], parts['device'][1])
                                                           if parts['eigen_host'] else ()),
                                       **cudss_external(factors, phases=factor_phases))
    estimate_parts = [fields, system]
    cudss_part = None
    if (cudss and study not in MODAL_STUDIES and study != FREQUENCY_RESPONSE_STUDY
            and not settings_values.get('piezoelectric')):   # piezoelectric solves are host SuperLU (piezo.py)
        # ElasticSystem's DiffusionDirectSolver: A_solve (kept) factorised from the device CSR, refreshed on its plan,
        # vouched symmetric (ElasticSystem._bind_if_stale: no transpose map, no int64 key peak)
        cudss_part = cudss_diffusion_estimate(dofs, entries, 2, cudss, input_copy=False,
                                              refactorizes=stiffness_follows_state(context), symmetric_known=True)
        # planned at the first solve (_bind_if_stale), not by the build: copies are run items, the plan's peak a phase
        cudss_part = MemoryEstimate.from_items(
            run_items=cudss_part.items, external_items=cudss_part.external_items,
            external_extra=cudss_part.external_extra, transient_items=(
                *cudss_part.transient_items,
                (_CUDSS_PLAN_PHASE, solver_item('linear', 'cuDSS plan temporaries (equilibration)'),
                 cudss_part.build_extra)))
        estimate_parts.append(cudss_part)
    method = _tensor_method(settings_values, context, parts, dofs=dofs, pencil_dofs=pencil_dofs,
                            pencil_entries=pencil_entries, guided=guided, cudss_part=cudss_part,
                            host_back_end=host_back_end)
    return with_method(combine(estimate_parts), method,
                       given=(*host_items, *run_items, *transient_items, *(factor[:1] for factor in factors)))


def _split_response_items(parts, response_items):
    """Steps of definition_frequency_response.frequency_response_host_items' four items, in its order: the K / loss / M
    copies (assemble), the complex operator copies and the SuperLU factor (factorise), the solution vectors (solve)."""
    copies, operators, factor, vectors = response_items
    parts['assembled'].append(copies)
    parts['factor'] += [operators, factor]
    parts['solve'].append(vectors)


def _tensor_method(settings_values, context, parts, *, dofs, pencil_dofs, pencil_entries, guided, cudss_part,
                   host_back_end):
    """SolveMethod of the tensor solid's study (definition_methods) over the item tuples of its steps (`parts` of
    _memory_estimate): the static solve of its 'linear' job (pcg, sparse_direct, the private piezoelectric SuperLU),
    the modal pencil of the 'eigen' job (plane, guided or piezoelectric) or the private harmonic SuperLU of a frequency
    response; piezoelectric solves are not priced by the run-time estimate."""
    study = context.spec.study.type
    piezoelectric = bool(settings_values.get('piezoelectric'))
    ring = 0 if is_axisymmetric(settings_values) else -1   # azimuthal orders m >= 1 need triangles
    formulation = formulation_of(piezoelectric=piezoelectric, ring=ring)
    nodes = dofs // 2
    where = (f'The displacements sit on the {nodes:,} nodes of the rectangular cells: {dofs:,} unknowns, two per node'
             + (', plus the electric potential of every node' if piezoelectric else '') + '.')
    if study in MODAL_STUDIES:
        device_transient, device_host, device_factors = parts['device'] or ((), (), ())
        device_factor, device_applied = split_eigen_items(device_transient)
        host = parts['eigen_host']
        text, terms = '', ()
        if guided:
            text = (' Guided modes: the displacement along the waveguide joins as a third unknown of every node, at '
                    'the axial wavenumber.')
        elif piezoelectric:
            text = (' Piezoelectric: the electric potential of every node joins the unknowns; voltage electrodes are '
                    'short-circuited.')
        if periodic_axes_2d(settings_values):
            text += ' The periodic sides are tied with the Bloch phase.'
            terms = ('bloch',)
        method = modal_method(
            context, unknowns=pencil_dofs, row_entries=pencil_entries // max(pencil_dofs, 1),
            target_frequency=settings_values.get('target_frequency', 0.0), n_resonances=modal_resonance_count(context),
            factorization=eigen_factorization(context.solvers, pencil_dofs,
                                              symmetric=not complex_bloch_pencil_2d(settings_values)),
            symmetric=True, lanczos=True,
            n_wanted=host['n_wanted'], n_basis=host['n_basis'], matrices_text=text, matrix_terms=terms,
            assembled=item_labels(parts['assembled'], host['copies']),
            assembly_work=(GUIDED_ASSEMBLY_ITEM,) if guided else (STIFFNESS_ASSEMBLY_ITEM, MASS_COPIES_ITEM),
            factor=item_labels(host['factor'], device_host, device_factors) + device_factor,
            applied=device_applied, basis=item_labels(host['basis']), eigenvectors=item_labels(host['eigenvectors']),
            mode_shapes=item_labels(host['modes'], parts['outputs']),
            set_up=where + ' The build assembles the stiffness for a static solve; this study builds its own '
                           'double-precision stiffness and mass on the processor.', element='q1',
            formulation=formulation_of(piezoelectric=piezoelectric and not guided, guided=guided, ring=ring))
        return unpriced(method) if piezoelectric else method
    if study == FREQUENCY_RESPONSE_STUDY:
        method = response_method(
            context, unknowns=PIEZO_COMPONENTS * nodes if piezoelectric else dofs, role='', back_end='superlu',
            matrices_text=(' Piezoelectric: the electric potential of every node joins the unknowns, the electrodes '
                           'give the admittance.' if piezoelectric else ''),
            assembled=item_labels(parts['assembled']),
            assembly_work=(STIFFNESS_ASSEMBLY_ITEM, HARMONIC_STENCILS_ITEM, KEPT_HARMONIC_ITEM),
            drives=(drive_step(context.physics_spec, created=item_labels(parts['drives'])) if parts['drives']
                    else None),
            factor=item_labels(parts['factor']), solve=item_labels(parts['solve']),
            factor_work=(HARMONIC_FACTORS_ITEM,), solve_work=(HARMONIC_SOLVE_ITEM,),
            solve_also=(REDUCED_SOLVES_ITEM, DRIVE_COLUMNS_ITEM), reduced=item_labels(parts['reduced'][:3]),
            modes=item_labels(parts['reduced'][3:]), outputs=item_labels(parts['outputs']),
            outputs_work=(OUTPUTS_ITEM,), symmetric=False,
            what='the displacement and the potential' if piezoelectric else 'the displacement',
            set_up=where + ' The build assembles the stiffness for a static solve; this study builds its own '
                           'double-precision matrices on the processor, kept for the whole sweep.',
            element='q1', formulation=formulation)
        return unpriced(method) if piezoelectric else method
    follows = stiffness_follows_state(context)
    if piezoelectric:
        solve_steps = private_static_steps('the coupled system', factor=item_labels(parts['factor']))
    elif cudss_part is not None:   # the cuDSS DiffusionDirectSolver part (solver_item labels of the 'linear' job)
        solve_steps = direct_static_steps(
            cudss_back_end(context.solvers), refactorised=follows,
            factor=item_labels(cudss_part.run_items,
                               [item for item in cudss_part.transient_items
                                if item[0] in (_CUDSS_PLAN_PHASE, CUDSS_REFACTOR_PHASE)],
                               cudss_part.external_items),
            solve=item_labels([item for item in cudss_part.transient_items if item[0] == CUDSS_SOLVE_PHASE]))
    elif host_back_end:
        solve_steps = direct_static_steps(linear_back_end(context, dofs), factor=item_labels(parts['factor']),
                                          refactorised=follows)
    else:
        resolved = (context.solvers or {}).get('linear')
        solve_steps = cg_steps({} if resolved is None else resolved.values, unknowns=dofs, refreshed=follows)
    unit_terms = (len(BENDING_TERMS[settings_values.get('bending', 'xy')])
                  if settings_values.get('out_of_plane') == GENERALIZED_PLANE_STRAIN
                  and not is_axisymmetric(settings_values) else 0)
    method = static_method(
        unknowns=dofs, row_entries=_STENCIL_ENTRIES_PER_DOF, solve_steps=solve_steps,
        assembled=item_labels(parts['assembled']), assembly_work=() if piezoelectric else (STIFFNESS_ASSEMBLY_ITEM,),
        coupled=coupled_solid(context), unit_solves=item_labels(parts['unit_solves']),
        unit_terms=unit_terms, outputs=item_labels(parts['outputs']),
        outputs_work=() if piezoelectric else (LOAD_OUTPUTS_ITEM,),
        set_up=where + ' The build assembles the stiffness matrix'
               + (' and the coupled piezoelectric operator.' if piezoelectric else '.'), element='q1',
        formulation=formulation)
    return unpriced(method) if piezoelectric else method


def _piezo_host_items(nodes) -> tuple:
    """(assembly items, the rest) of the piezoelectric coupled solves (3 dofs per node): the assembly (pattern, stencil,
    A), G and G^T A G with the free restriction; then the static SuperLU factor (a modal study: its own eigen items)."""
    coupled_dofs = PIEZO_COMPONENTS * nodes
    coupled_entries = _GUIDED_ENTRIES_PER_DOF * coupled_dofs
    csr_entry_bytes = FLOAT64_BYTES + INT32_BYTES
    assembly = (('piezoelectric host assembly (pattern, stencil, coupled operator)',
                 _GUIDED_ASSEMBLY_BYTES_PER_ENTRY * coupled_entries),
                ('piezoelectric reduced operator copies (float64 CSR)', 3 * csr_entry_bytes * coupled_entries))
    return assembly, (('piezoelectric SuperLU L + U factors (float64, heuristic)', host_real_lu_bytes(coupled_dofs)),)


def eigen_host_parts(context, dofs, entries, rigid_motions=0, pml=False, basis_on_device=False, symmetric=True,
                     complex_values=False, factor_bytes=None, fill=None, counted=False) -> dict:
    """Host items of modal.solve_modes by what they are (eigen_host_items_of lists them; the solve method names them):
    'copies' (K, M, K - sigma M), 'factor' (SuperLU / MUMPS / PARDISO with the counts of its shifts; cuDSS:
    eigen_device_items), 'basis' (the Arnoldi / Lanczos basis with the eigenvectors; () when basis_on_device: the device
    Krylov-Schur holds it, booked by eigen_device_items), 'eigenvectors' (alone, on the host, beside a device basis; of
    the other shifts) and 'modes' (the kept mode shapes), each a tuple of items; 'n_wanted' / 'n_basis' (rigid_motions
    asked on top); symmetric: no Hermitian (Bloch) pencil; complex_values: a complex pencil; factor_bytes: the real
    SuperLU factor (None: the grid heuristic); fill: the counted direct_estimates.FactorFill of a MUMPS / PARDISO one;
    counted: counts_vibrations."""
    n_wanted, n_basis = eigen_basis_counts(context, dofs, rigid_motions, pml)
    n_resonances = modal_kept_count(context)   # several targets / a band keep more mode shapes
    scale, dtype = (2, 'complex128') if complex_values else (1, 'float64')
    csr_entry_bytes, value_bytes = scale * (FLOAT64_BYTES + INT32_BYTES), scale * FLOAT64_BYTES
    factor_bytes = scale * (host_real_lu_bytes(dofs) if factor_bytes is None else factor_bytes)
    factor = (() if eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS
              else host_factor_items(eigen_host_direct(context.solvers, dofs, symmetric),
                                     f'eigen SuperLU L + U factors ({dtype}, heuristic)', factor_bytes, dofs, entries,
                                     symmetric=symmetric, complex_values=complex_values, fill=fill))
    if counted:
        factor += shift_count_items(context, dofs, entries, symmetric, factor_bytes, factor, fill)
    vectors = ((f'eigenvectors ({n_wanted} vectors; the basis is on the device)', n_wanted * value_bytes * dofs),)
    basis = ((f'Lanczos basis + eigenvectors ({n_basis} + {n_wanted} vectors)',
              (n_basis + n_wanted) * value_bytes * dofs),)
    return {'copies': ((f'eigen host K, M and shifted copies ({dtype} CSR)', 5 * csr_entry_bytes * entries),),
            'factor': tuple(factor), 'basis': () if basis_on_device else basis,
            'eigenvectors': (vectors if basis_on_device else ()) + earlier_shift_items(context, n_wanted,
                                                                                       value_bytes * dofs),
            'modes': ((f'mode shapes ({n_resonances} x {dtype})', n_resonances * value_bytes * dofs),),
            'n_wanted': n_wanted, 'n_basis': n_basis}


def eigen_host_items_of(host) -> tuple:
    """Every item of eigen_host_parts, in the order of its parts."""
    return (*host['copies'], *host['factor'], *host['basis'], *host['eigenvectors'], *host['modes'])


def _searched_labels(host, pencil_items=()) -> tuple:
    """MemoryEstimate host_search_labels of a modal solve: what its search releases (eigen_host_parts without the kept
    mode shapes, and the host pencil_items of eigen_device_items)."""
    return tuple(label for name in ('copies', 'factor', 'basis', 'eigenvectors') for label, _ in host[name]) + tuple(
        label for label, _ in pencil_items)


def _harmonic_complexity(settings_values, context, viscoelastic) -> tuple:
    """(lossy, complex_factor) of a triangle solid's frequency_response.HarmonicSystem as its estimators book it:
    lossy = a mechanical loss factor (the j L part of the K term), complex_factor = the factorised pencil is complex:
    lossy, an elastic PML (stretched, complex K and M) or a frequency term (viscoelastic_counts terms, gas films:
    complex coefficients added per frequency); else every term and the factor are real (real stays real: half the
    factor, the complex rhs as two real solves)."""
    lossy = bool(context.material_sets(LOSS_ARRAYS[0]))
    return lossy, (lossy or bool(_pml_faces(settings_values)) or viscoelastic.terms > 0
                   or complex_bloch_pencil_2d(settings_values)   # a piezoelectric cell at a Bloch phase
                   or bool(gas_films(context.physics_spec)))


# run-time estimate of the tensor solid's kept frequency_response.HarmonicSystem (solver._kept_harmonic, private host
# SuperLU, no column map, no frequency terms), counted from HarmonicSystem.__init__ / _factorize / solve. Once per
# sweep (per assembly), passes over the real CSR entries (float64 + int32): the free-row and free-column slicing and
# tocsr of K, loss and M (3 x 3), their zero copies (3) and the four pattern_sums (the union and one aligned sum per
# term: index checks, the summed values, index copies; ~4 each); with a loss factor, passes over the complex entries:
# the complex cast of K and + j loss (2; a lossless pencil keeps the real K values). Per factorisation, passes over
# the pencil entries (complex with a loss factor, else float64): K + j L - omega^2 M (the fixed values, the scaled
# mass, the difference: 3) and the CSC copy of factorize_host (2); A x is never formed (no output rows)
_HARMONIC_SETUP_REAL_PASSES = 3 * 3 + 3 + 4 * 4
_HARMONIC_SETUP_COMPLEX_PASSES = 2
_HARMONIC_FACTOR_PASSES = 3 + 2
_HARMONIC_SETUP_CALLS_GUESS = 60   # numpy / scipy calls of that once-per-sweep set-up (uncalibrated)
_ASSEMBLY_LAUNCHES = 40   # kernels / cupy calls of one ElasticSystem.assemble (stencil, gathers, CSR pair, blocks)


def _assembly_ops(elements, dofs, entries, value_bytes):
    """One device ElasticSystem.assemble counted from its arrays: element coefficients -> stencil, the CSR data gather,
    the eliminated A_solve data (row / column free gathers), the fixed coupling product, the inverse node blocks."""
    reads = 10 * value_bytes * elements + (4 * value_bytes + 2 * _INT64_BYTES) * entries + 5 * value_bytes * dofs
    writes = 3 * value_bytes * entries + 3 * value_bytes * dofs
    return (te.Elementwise(reads, writes, launches=_ASSEMBLY_LAUNCHES), te.Spmv(dofs, entries, value_bytes),
            te.PythonCalls(2 * _ASSEMBLY_LAUNCHES))


def _solve_io_ops(elements, dofs, value_bytes):
    """Per solve: the nodal load (thermal, body force, tractions) and eliminated rhs, then the float32 outputs (strain,
    stress, von Mises at the cell centres)."""
    n_outputs = len(OUTPUT_ARRAYS)
    return (te.elementwise(elements, 12, 4, value_bytes, launches=20),
            te.elementwise(dofs, 4, 2, value_bytes, launches=4),
            te.elementwise(elements, 8, n_outputs, FLOAT32_BYTES, launches=2 * n_outputs),
            te.PythonCalls(40 + 3 * n_outputs))


def _modal_time_estimate(settings_values, context, nodes, dofs, entries, assembly_ops, value_bytes):
    """eigenfrequency / optomechanics: one shift-invert Lanczos of the 'eigen' role (real host SuperLU of K - sigma M,
    n_resonances + EXTRA_EIGENVALUES eigenpairs) after the device assembly and the mass copied to the host; guided: the
    3-component host pencil instead."""
    study = context.study.type
    eigenpairs = modal_resonance_count(context) + EXTRA_EIGENVALUES
    guided = ((study == EIGENFREQUENCY_STUDY and settings_values.get('axial_wavenumber') is not None)
              or (study in OPTOMECHANICAL_STUDIES and backward_scattering(context.physics_spec)))
    if guided:
        unknowns = 3 * nodes
        nnz = _GUIDED_ENTRIES_PER_DOF * unknowns
        items = (te.TimeItem(GUIDED_ASSEMBLY_ITEM, 'assembly', 1.0, 'exact',
                             (te.HostStream(_GUIDED_ASSEMBLY_BYTES_PER_ENTRY * nnz), te.PythonCalls(100))),)
    else:
        unknowns, nnz = dofs, entries
        csr_entry_bytes = FLOAT64_BYTES + INT32_BYTES
        # mass stencil + gather on the device, K and M to the host, their free-dof restrictions and K - sigma M
        copies = (te.Elementwise(3 * value_bytes * entries, 2 * value_bytes * entries, launches=10),
                  te.Transfer(2 * (value_bytes + INT32_BYTES) * entries),
                  te.HostStream(2 * 5 * csr_entry_bytes * entries), te.PythonCalls(60))
        items = (te.TimeItem(STIFFNESS_ASSEMBLY_ITEM, 'assembly', 1.0, 'exact', assembly_ops),
                 te.TimeItem(MASS_COPIES_ITEM, 'assembly', 1.0, 'exact', copies))
    # real SuperLU priced on the scalar 5-point curve: the 2 x 2 (guided 3 x 3) node blocks fill b^1.5 more; one
    # shift-invert per shift of the eigenfrequency search (eigen_search_counts)
    shift_work, _ = eigen_search_counts(context)
    shift_work['factorizations'] += band_number_factorizations(context, settings_values, unknowns,
                                                               not complex_bloch_pencil_2d(settings_values))
    # a Bloch phase != 1: the complex Hermitian P^H K P (complex factor and vectors)
    pencil_bytes = 2 * FLOAT64_BYTES if complex_bloch_pencil_2d(settings_values) else FLOAT64_BYTES
    return te.combine((te.TimeEstimate(items),
                       context.solver_work('eigen', unknowns=float(unknowns), nnz=float(nnz), value_bytes=pencil_bytes,
                                           dimensions=2, eigenpairs=eigenpairs, plan_reused=True,
                                           symmetric=not complex_bloch_pencil_2d(settings_values), **shift_work)))


def _frequency_response_time_estimate(context, dofs, entries, assembly_ops, io_ops):
    """frequency_response: the device assembly and the host K, loss, M stencils once, the kept HarmonicSystem's
    free-dof pencil once per sweep (solver._kept_harmonic), then per factorisation (the study's
    harmonic_factorizations: one per frequency, or a reduced sweep's) the host operator, one SuperLU + solve (complex
    with a loss factor, else real; frequency_response.HarmonicSystem, outside any solver role) and the load; the
    outputs per field frequency."""
    sweep = frequency_sweep_counts(context)
    factorizations, kind = sweep['factorizations'], sweep['factorizations_kind']
    complex_bytes = 2 * FLOAT64_BYTES
    # a lossless pencil keeps K real (HarmonicSystem): real values per frequency, a real SuperLU, the complex rhs as
    # its two real columns
    lossy = bool(context.material_sets(LOSS_ARRAYS[0]))
    pencil_bytes = complex_bytes if lossy else FLOAT64_BYTES
    solve = _harmonic_host_solve(dofs, lossy)
    per_factor = (te.HostStream(_HARMONIC_FACTOR_PASSES * (pencil_bytes + INT32_BYTES) * entries),
                  solve, te.Transfer(2 * complex_bytes * dofs), te.PythonCalls(40))
    pencil = (te.HostStream((_HARMONIC_SETUP_REAL_PASSES * (FLOAT64_BYTES + INT32_BYTES)
                             + (_HARMONIC_SETUP_COMPLEX_PASSES * (complex_bytes + INT32_BYTES) if lossy else 0))
                            * entries),
              te.PythonCalls(_HARMONIC_SETUP_CALLS_GUESS))
    counter = ('solvers', context.name, 'counters', 'harmonic_factorizations')
    estimate = te.TimeEstimate((
        te.TimeItem(STIFFNESS_ASSEMBLY_ITEM, 'assembly', 1.0, 'exact', assembly_ops),
        te.TimeItem(HARMONIC_STENCILS_ITEM, 'assembly', 1.0, 'exact',
                    (te.HostStream(3 * _GUIDED_ASSEMBLY_BYTES_PER_ENTRY * entries), te.PythonCalls(60))),
        te.TimeItem(KEPT_HARMONIC_ITEM, 'assembly', 1.0, 'exact', pencil),
        te.TimeItem(HARMONIC_FACTORS_ITEM, 'factorisation', factorizations, kind,
                    (te.HostLU(dofs, 2, lossy),), counter=counter),
        te.TimeItem(HARMONIC_SOLVE_ITEM, 'factorisation', factorizations, kind, per_factor,
                    counter=counter),
        te.TimeItem(OUTPUTS_ITEM, 'frequency', sweep['field_points'], 'exact', io_ops),
        *reduced_sweep_time_items(sweep, dofs)))
    return te.combine((estimate, *_reduced_sweep_extra_time(sweep, (solve,))))


def _harmonic_host_solve(dofs, complex_factor, scale=1.0):
    """HostSolve of one complex right-hand side on a host HarmonicSystem factor: a complex factor solves it once, a
    real one (a lossless pencil: real stays real) as its two real columns."""
    if complex_factor:
        return te.HostSolve(dofs, 2, True, scale=scale)
    return te.HostSolve(dofs, 2, False, rhs=2, scale=scale)


def _reduced_sweep_extra_time(sweep, host_solve_ops) -> tuple:
    """(TimeEstimate,) of a reduced sweep's back substitutions beyond one per factorisation (+ the modal basis
    shift-invert, a private eigen runtime: not estimated); () for sweep_method 'direct'."""
    if sweep['method'] == 'direct':
        return ()
    extra = max(sweep['solves'] - sweep['factorizations'], 0.0)
    items = ((te.TimeItem(REDUCED_SOLVES_ITEM, 'solve', extra, 'bounded', host_solve_ops),)
             if extra else ())
    missing = ('modal basis shift-invert (private eigen solver)',) if sweep['eigenpairs'] else ()
    return (te.TimeEstimate(items, not_estimated=missing),)


def _static_counts(settings_values, context):
    """(per_step, follows, outer solves, their kind, assemblies, their kind, linear solves) of a stationary /
    time_dependent solid: re-solved when a coupling writes into it or the stiffness follows a state (per step of a
    time_dependent study), plus the generalized plane-strain unit solves per assembly; an optimization study: one
    assembly per design (the gradient passes counted as one more pass of loads and outputs, a guess)."""
    if context.study.type == OPTIMIZATION_STUDY:
        evaluations, kind, solves = design_solve_counts(context)
        return False, True, 2.0 * evaluations, kind, evaluations, kind, solves
    follows = stiffness_follows_state(context)
    driven = coupling_target(context) or follows
    per_step = context.time_dependent and driven
    terms = (len(BENDING_TERMS[settings_values.get('bending', 'xy')])
             if settings_values.get('out_of_plane') == GENERALIZED_PLANE_STRAIN
             and not is_axisymmetric(settings_values) else 0)
    if per_step:   # at most one re-solve per step (only after an input changed); unit solves of a first assembly that is
        # not repeated are left out (a few solves against one per step)
        outer_solves, kind = 1.0, 'bounded'
        assemblies, assemblies_kind = 1.0, 'bounded' if follows else 'exact'
        solves = 1.0 + (terms if follows else 0)
    else:
        outer_solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
        assemblies, assemblies_kind = (outer_solves, kind) if follows else (1.0, 'exact')
        solves = outer_solves + terms * assemblies
    return per_step, follows, outer_solves, kind, assemblies, assemblies_kind, solves


# triangle-mesh run-time recipe (solver_fem, host float64; uncalibrated: compare with the time split of the solid_fem_*
# selftests; the assembly price: definition_estimates.FEM_ASSEMBLY_BYTES_PER_COO / FEM_ASSEMBLY_CALLS): host bytes per
# element and local dof of one solve's loads and outputs (stress / body / traction loads, strains at the local dof
# points and centroids, nodal averages, device copies), SuperLU time and solve scales over the 2D 5-point curves at the
# vector unknowns (_FEM_FILL_FACTOR)
_FEM_SOLVE_BYTES_PER_LOCAL = 1500
_FEM_SOLVE_CALLS = 150
# host CSR passes (read + write of the entry bytes each), counted from the code: scipy A[free][:, free] = the row take,
# the column map and the column take (pattern_sum: definition_estimates.CSR_REBUILD_PASSES)
_RESTRICT_PASSES = 3
# geometric nonlinearity: Newton iterations per load step (a priori: a linear predictor and quadratic convergence to the
# default 1e-8 take ~4-6) and the host numpy bytes per COO entry of one tangent + internal-force assembly (the
# total-Lagrangian rule: P1 degree 2, P2 degree 4, axisymmetric degree 6; operator, stress and K_sigma passes);
# uncalibrated (definition3d's iteration count)
_NEWTON_ITERATIONS_PER_STEP = 5
_FEM_TANGENT_BYTES_PER_COO = {'linear': 800.0, 'quadratic': 1500.0}


def _estimated_rigid_motions(settings_values, context) -> int:
    """Rigid motions an eigenfrequency solve on triangles asks on top of n + 4 (target_frequency > 0, no enabled
    support, no PML ring): 1 axisymmetric (u_z slide), 2 at azimuthal order 1 (sideways translation, tilt), 0 at m >=
    2, 3 planar, 2 for a trivial-phase Bloch cell (0 at any other phase); else 0 (partial supports: not counted)."""
    if not settings_values.get('target_frequency') or _pml_faces(settings_values):
        return 0
    if any(feature.enabled and feature.type in SUPPORT_FEATURES for feature in context.physics_spec.features):
        return 0
    if _guided_triangles(settings_values, context.spec.study.type):   # k_z > 0: none; 0: plane + z translation
        return 0 if settings_values['axial_wavenumber'] else 4
    if periodic_axes_2d(settings_values):   # a wrapping cell cannot rotate; a Bloch phase != 1 admits no motion
        return 2 if trivial_bloch_phase_2d(settings_values) else 0
    if is_axisymmetric(settings_values):
        return {0: 1, 1: 2}.get(_azimuthal_order(settings_values), 0)
    return 3


def _fem_time_estimate(settings_values, mesh, context):
    """Triangle mesh: stationary / time_dependent = host assemblies, the 'linear' sparse_direct factor (one per
    assembly) and back substitutions, loads and outputs per outer solve; eigenfrequency = the stiffness and mass
    assemblies, the pencil set-up (_fem_pencil_items), the 'eigen' shift-invert and the outputs of each shown mode (a
    loss factor or an elastic PML: the complex factor and the stretched assembly); frequency_response = the study's
    harmonic_factorizations of the 'linear' role (complex, device refresh on cuDSS), the held-value rhs and outputs.
    stress_stiffening: the
    static state and K_sigma first (_fem_prestress_time). 3 components per dof for an azimuthal order m >= 1.
    Geometric nonlinearity: each static solve (once for the pencil of the modal / response studies) is
    _fem_newton_time."""
    discretization = settings_values.get('discretization', 'quadratic')
    local = _FEM_LOCAL_DOFS[discretization]
    elements = int(mesh.n_elements)
    components = _fem_components(settings_values, context.study.type)   # guided: the 3-component pencil
    solid_elements, unknowns, coo_entries, entries = (
        float(count) for count in _fem_solid_counts(settings_values, mesh, context.spec, components))
    assembly_ops = (te.HostStream(FEM_ASSEMBLY_BYTES_PER_COO * coo_entries), te.PythonCalls(FEM_ASSEMBLY_CALLS))
    io_ops = (te.HostStream(_FEM_SOLVE_BYTES_PER_LOCAL * local * elements), te.PythonCalls(_FEM_SOLVE_CALLS))
    scales = dict(factor_scale=_FEM_FILL_FACTOR, solve_scale=_FEM_FILL_FACTOR)
    study = context.study.type
    newton = partial(_fem_newton_time, settings_values, context, unknowns, entries, coo_entries)
    nonlinear = bool(settings_values.get('geometric_nonlinearity'))
    if nonlinear and study in (*MODAL_STUDIES, FREQUENCY_RESPONSE_STUDY):
        # the nonlinear static state of the pencils (once; its tangent replaces K + K_sigma), then the linear recipe
        linear = _fem_time_estimate(dict(settings_values, geometric_nonlinearity=False, stress_stiffening=False), mesh,
                                    context)
        # + the duffing_coefficients solves (eigenfrequency; one load step each, counted in static solves)
        load_steps = settings_values.get('load_steps')
        return te.combine((linear, newton(1.0 + duffing_static_solves(context, load_steps), 'exact', False)))
    prestress = partial(_fem_prestress_time, settings_values, context, unknowns, entries, assembly_ops, io_ops)
    if study in MODAL_STUDIES:   # optomechanics: the same solve_eigenfrequencies (its overlap tables not estimated)
        n_resonances = modal_resonance_count(context)
        host = {} if eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS else {'backend': 'cpu'}
        pml = bool(_pml_faces(settings_values))
        loss = context.material_sets(LOSS_ARRAYS[0])
        complex_pencil = pml or loss   # eigs on the complex symmetric pencil, else eigsh (Lanczos)
        bloch = complex_bloch_pencil_2d(settings_values)   # complex Hermitian: Lanczos on complex values
        if not complex_pencil:
            scales = dict(scales, applications_per_basis=LANCZOS_APPLICATIONS_PER_BASIS)
        shift_work, _ = eigen_search_counts(context)   # one shift-invert per shift of the search
        shift_work['factorizations'] += band_number_factorizations(context, settings_values, unknowns, not bloch,
                                                                   not complex_pencil)
        # guided: + dK / dk_z of the group velocities (+ its loss part)
        slopes = 1.0 + float(bool(loss)) if _guided_triangles(settings_values, study) else 0.0
        kept = static_state_kept(context)   # K, M, the loss stiffness and the static state of the previous k
        assemblies = () if kept else (
            te.TimeItem(STIFFNESS_ASSEMBLY_ITEM, 'assembly', (2.0 if pml else 1.0) + slopes, 'exact', assembly_ops),
            te.TimeItem(CONSISTENT_MASS_ITEM, 'assembly', 1.0, 'exact', assembly_ops))
        items = (*assemblies,
                 *(item for item in _fem_pencil_items(entries, assembly_ops, loss, complex_pencil)
                   if not (kept and item.label == LOSS_ASSEMBLY_ITEM)),
                 te.TimeItem(MODE_OUTPUTS_ITEM, 'resonance', ops=io_ops, **kept_resonance_count(context)))
        overlaps = ('optomechanical overlap tables',) if study in OPTOMECHANICAL_STUDIES else ()
        # ModalPencil._n_wanted: a PML shell asks n_resonances more (its PML modes are filtered out)
        eigenpairs = (n_resonances * (2 if pml else 1) + EXTRA_EIGENVALUES
                      + _estimated_rigid_motions(settings_values, context))
        # a cuDSS static state of the same pattern leaves its ordering in the run's store (R1a: the eigen plan reuses it)
        from ...solvers.sparse_direct import CUDSS_BACK_ENDS
        linear = (context.solvers or {}).get('linear')
        ordering_kept = getattr(context, 'ordering_kept', False) or bool(
            not host and _static_state_solved(settings_values, context, True) and linear is not None
            and linear.values.get('back_end') in CUDSS_BACK_ENDS)
        heating = light_heating_time(settings_values, mesh, context)
        return te.combine((te.TimeEstimate(items, not_estimated=overlaps), *prestress(with_loads=True, kept=kept),
                           *(() if heating is None else (heating,)),
                           context.solver_work('eigen', unknowns=unknowns, nnz=entries,
                                               value_bytes=(2 * FLOAT64_BYTES if complex_pencil or bloch
                                                            else FLOAT64_BYTES),
                                               dimensions=2, eigenpairs=eigenpairs, plan_reused=True,
                                               symmetric=not bloch, ordering_kept=ordering_kept, **shift_work,
                                               **scales, **host)))
    if study == FREQUENCY_RESPONSE_STUDY:   # factorisations: the study's harmonic_factorizations (sweep_method)
        # the kept HarmonicSystem on the 'linear' runtime (solver_fem._harmonic_system): one complex symmetric factor
        # per factorisation there (host SuperLU, or cuDSS refreshed from its DevicePencil), plus per factorisation the
        # host rhs (K + j L - omega^2 M) applied to the held values and the reduction of the pencil terms once
        sweep = frequency_sweep_counts(context)
        extra_operators = 1.0 + float(context.material_sets(LOSS_ARRAYS[0]))   # mass (+ loss eta K)
        # viscoelastic group terms and the mixed u-p blocks: the pencil over [u; p] (+ n_p unknowns, + 2 nnz(B) + the
        # pressure blocks), their assemblies, positions and per-frequency values (definition_viscoelastic)
        viscoelastic = viscoelastic_counts(context.spec, context.parameters, settings_values, mesh, components, local,
                                           2, int(unknowns), int(entries), solid_elements / max(elements, 1))
        pencil_unknowns, pencil_entries = float(viscoelastic.unknowns), float(viscoelastic.entries)
        host_rhs = (te.HostStream(3 * (FLOAT64_BYTES + INT32_BYTES) * pencil_entries
                                  + 4 * 2 * FLOAT64_BYTES * pencil_unknowns), te.PythonCalls(20))
        linear = (context.solvers or {}).get('linear')
        # an elastic PML (displacement formulation): the stretched K of the pencil beside the static K (_pml_stiffness)
        stretched_stiffness = bool(_pml_faces(settings_values)) and not viscoelastic.mixed
        items = (te.TimeItem(STIFFNESS_ASSEMBLY_ITEM, 'assembly', 2.0 if stretched_stiffness else 1.0, 'exact',
                             assembly_ops),
                 te.TimeItem(MASS_LOSS_ASSEMBLY_ITEM, 'assembly', extra_operators, 'exact', assembly_ops),
                 te.TimeItem(HARMONIC_TERMS_ITEM, 'assembly', 1.0, 'exact',
                             (pattern_sum_stream(int(extra_operators) + 1, 2 * FLOAT64_BYTES, pencil_entries),)),
                 te.TimeItem(HARMONIC_RHS_ITEM, 'factorisation', sweep['factorizations'],
                             sweep['factorizations_kind'], host_rhs),
                 te.TimeItem(FULL_OUTPUTS_ITEM, 'frequency', sweep['field_points'], 'exact',
                             io_ops + host_rhs),
                 *viscoelastic_time_items(
                     viscoelastic, local=local, factorizations=sweep['factorizations'],
                     kind=sweep['factorizations_kind'], field_points=sweep['field_points'],
                     back_end=None if linear is None else linear.values.get('back_end'),
                     assembly_bytes_per_coo=FEM_ASSEMBLY_BYTES_PER_COO, assembly_calls=FEM_ASSEMBLY_CALLS,
                     pattern_sum_stream=pattern_sum_stream, output_ops=io_ops,
                     loss=bool(context.material_sets(LOSS_ARRAYS[0]))),
                 *reduced_sweep_time_items(sweep, pencil_unknowns))
        unknowns, entries = pencil_unknowns, pencil_entries   # the factorised saddle point (mixed)
        # brillouin_scattering drives: their bind, readouts, references and fits; the extra drive columns are more
        # solves on each frequency's factor (direct sweeps only: validate)
        from ...solvers.sparse_direct import CUDSS_BACK_ENDS   # numpy only at module level
        drives, column_solves = brillouin_time_items(context, settings_values, mesh, unknowns=unknowns,
                                                     vector_dofs=viscoelastic.displacement_unknowns, local=local,
                                                     components=components,
                                                     device=(linear is not None
                                                             and linear.values.get('back_end') in CUDSS_BACK_ENDS))
        # a lossless pencil without a frequency term or a PML stretch keeps K real (HarmonicSystem): a real factor,
        # every complex rhs (the load, the drive columns) as two real solves
        _, complex_factor = _harmonic_complexity(settings_values, context, viscoelastic)
        work = context.solver_work('linear', unknowns=unknowns, nnz=entries,
                                   value_bytes=(2 if complex_factor else 1) * FLOAT64_BYTES,
                                   dimensions=2, solves=sweep['solves'] + column_solves,
                                   rhs=1.0 if complex_factor else 2.0, solves_kind=sweep['solves_kind'],
                                   factorizations=sweep['factorizations'],
                                   factorizations_kind=sweep['factorizations_kind'], device_values=True, **scales)
        return te.combine((te.TimeEstimate(items), drives, work,
                           *prestress(with_loads=False, kept=static_state_kept(context)),
                           *_reduced_sweep_extra_time(sweep, (_harmonic_host_solve(unknowns, complex_factor,
                                                                                   scale=_FEM_FILL_FACTOR),))))
    per_step, follows, outer_solves, kind, assemblies, assemblies_kind, solves = _static_counts(settings_values, context)
    if static_state_kept(context) and not (nonlinear or per_step or context.fixed_point):
        return te.TimeEstimate(())   # the background solid of a band sweep: solved at the first k
    items = (te.TimeItem(STIFFNESS_ASSEMBLY_ITEM, 'assembly', assemblies, assemblies_kind,
                         assembly_ops + _periodic_product_ops(settings_values, entries), per_step=per_step and follows),
             te.TimeItem(LOAD_OUTPUTS_ITEM, 'solve', outer_solves, kind, io_ops, per_step=per_step))
    if nonlinear:   # every static solve is a Newton loop: a tangent factor per iteration
        return te.combine((te.TimeEstimate(items), newton(outer_solves, kind, per_step)))
    return te.combine((te.TimeEstimate(items), context.solver_work(
        'linear', unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=2, solves=solves,
        solves_kind=kind, factorizations=assemblies, factorizations_kind=assemblies_kind, per_step=per_step,
        # _solve_free plans K_ff from the host CSR (the host preparation); a re-assembled K_ff refreshes on the device
        factorizations_per_step=per_step and follows, device_values=bool(follows), **scales)))


def _fem_pencil_items(entries, assembly_ops, loss, complex_pencil) -> tuple:
    """TimeItems of the host pencil set-up of solve_eigenfrequencies after the K / M assemblies: a loss factor's eta K
    assembly and complex K (1 + j eta) sum, then ModalPencil._reduced of K and M (free-dof restriction; a real pencil
    also its float64 copy)."""
    value_bytes = 2 * FLOAT64_BYTES if complex_pencil else FLOAT64_BYTES
    items = []
    if loss:   # complex cast of K and 1j eta K (read float64, write complex128 each), then their pattern_sum
        items += [te.TimeItem(LOSS_ASSEMBLY_ITEM, 'assembly', 1.0, 'exact', assembly_ops),
                  te.TimeItem(LOSS_SUM_ITEM, 'assembly', 1.0, 'exact',
                              (te.HostStream(2 * 3 * FLOAT64_BYTES * entries),
                               pattern_sum_stream(2, value_bytes, entries)))]
    passes = _RESTRICT_PASSES + (0 if complex_pencil else 1)
    items.append(te.TimeItem(PENCIL_RESTRICTION_ITEM, 'matrix', 2.0, 'exact',
                             (te.HostStream(2 * passes * (value_bytes + INT32_BYTES) * entries), te.PythonCalls(20))))
    return tuple(items)


def _static_refusal(settings_values, context) -> str:
    """Why solve_static_state has no static solve on triangles (solver_fem._static_refused; '' when it has one): an
    azimuthal order, or a free body (no enabled support, no PML ring, no periodic axes: those relax at phase 1)."""
    order = _azimuthal_order(settings_values)
    if order:
        return f'azimuthal order {order}'
    supported = any(feature.enabled and feature.type in SUPPORT_FEATURES for feature in context.physics_spec.features)
    return ('' if supported or _pml_faces(settings_values) or periodic_axes_2d(settings_values) else 'a free body')


def _periodic_product_ops(settings_values, entries) -> tuple:
    """Ops of K_r = P^T K P of a periodic cell's static solve (system_fem.periodic_layout), two sparse products priced as
    pattern sums; () without periodic axes."""
    return (pattern_sum_stream(2, FLOAT64_BYTES, entries),) if periodic_axes_2d(settings_values) else ()


def _static_state_solved(settings_values, context, with_loads) -> bool:
    """stress_stiffening: solve_static_state factorises K by the 'linear' role (loads, or a static_background to
    relax), unless _static_refusal refuses it."""
    if not settings_values.get('stress_stiffening'):
        return False
    return ((with_loads or static_background(context, PRESTRESS_ARRAYS, THERMAL_STRAIN_COUPLING))
            and not _static_refusal(settings_values, context))


def _fem_prestress_time(settings_values, context, unknowns, entries, assembly_ops, io_ops, with_loads,
                        kept=False) -> tuple:
    """(TimeEstimate, ...) of solve_static_state before the pencils (stress_stiffening, once; () without it):
    with_loads (modal studies) the static solve of every load, else (frequency_response) the relaxation of an initial
    stress: free-dof restriction and upload, one 'linear' factorisation and back substitution (+ generalized plane
    strain unit solves), loads and outputs (with_loads only); none when an azimuthal order or a free body (no enabled
    support, no PML ring) refuses it. Then the K_sigma assembly (+ the stress at its rule points, priced as a solve's
    loads and outputs) and the pattern_sum K + K_sigma, when a static state or an initial stress gives a stress. kept:
    a later value of a reused band sweep, the sum alone."""
    if not settings_values.get('stress_stiffening'):
        return ()
    initial = any(context.material_sets(name) for name in PRESTRESS_ARRAYS)
    pml = bool(_pml_faces(settings_values))
    solved = _static_state_solved(settings_values, context, with_loads)
    if not (solved or initial):
        return ()
    value_bytes = 2 * FLOAT64_BYTES if pml else FLOAT64_BYTES   # an elastic PML stretches K and K_sigma (complex)
    pencil_sum = te.TimeItem(K_SIGMA_SUM_ITEM, 'assembly', 1.0, 'exact', (pattern_sum_stream(2, value_bytes, entries),))
    if kept:
        return (te.TimeEstimate((pencil_sum,)),)
    estimates = [te.TimeEstimate((te.TimeItem(K_SIGMA_ITEM, 'assembly', 1.0, 'exact', assembly_ops + io_ops),
                                  pencil_sum))]
    if solved:   # the unstretched real K: scipy K[free][:, free], then its CSR to the run backend (system_fem._solve_free)
        csr_entry_bytes = FLOAT64_BYTES + INT32_BYTES
        static_items = [te.TimeItem(STATIC_UPLOAD_ITEM, 'solve', 1.0, 'exact',
                                    (te.HostStream(2 * _RESTRICT_PASSES * csr_entry_bytes * entries),
                                     te.Transfer(csr_entry_bytes * entries),
                                     *_periodic_product_ops(settings_values, entries)))]
        if with_loads:
            static_items.append(te.TimeItem(STATIC_OUTPUTS_ITEM, 'solve', 1.0, 'exact', io_ops))
        terms = (len(BENDING_TERMS[settings_values.get('bending', 'xy')])
                 if with_loads and settings_values.get('out_of_plane') == GENERALIZED_PLANE_STRAIN
                 and not is_axisymmetric(settings_values) else 0)
        estimates += [te.TimeEstimate(tuple(static_items)), context.solver_work(
            'linear', unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=2, solves=1.0 + terms,
            factorizations=1.0, factor_scale=_FEM_FILL_FACTOR, solve_scale=_FEM_FILL_FACTOR)]   # planned from the host
    return tuple(estimates)


def _fem_newton_time(settings_values, context, unknowns, entries, coo_entries, solves, kind, per_step):
    """Geometric nonlinearity on triangles: per static solve load_steps x _NEWTON_ITERATIONS_PER_STEP Newton iterations
    of one host internal-force assembly (a held factor's iteration assembles the force alone: priced as a full tangent
    pass, an upper figure), one back substitution each, and the 'linear' tangent factorisations of definition_methods.newton_factorizations
    (count 'guess')."""
    discretization = settings_values.get('discretization', 'quadratic')
    load_steps = int(settings_values.get('load_steps') or 1)
    iterations = float(solves) * load_steps * _NEWTON_ITERATIONS_PER_STEP
    factorizations = newton_factorizations(solves, load_steps, iterations,
                                           settings_values.get('tangent_update', 'when_slow'))
    count_kind = 'guess' if kind == 'exact' else kind
    assembly = te.TimeItem(TANGENT_ITEM, 'force pass', iterations, count_kind,
                           (te.HostStream(_FEM_TANGENT_BYTES_PER_COO[discretization] * coo_entries),
                            te.PythonCalls(FEM_ASSEMBLY_CALLS)), per_step=per_step)
    return te.combine((te.TimeEstimate((assembly,)), context.solver_work(
        'linear', unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=2, solves=iterations,
        solves_kind=count_kind, factorizations=factorizations, factorizations_kind=count_kind, per_step=per_step,
        factorizations_per_step=per_step, factor_scale=_FEM_FILL_FACTOR, solve_scale=_FEM_FILL_FACTOR,
        device_values=True)))


def _time_estimate(settings_values, mesh, context):
    """Tensor mesh: stationary / time_dependent = the device assembly and block-Jacobi CSR PCG of the 'linear' role (+
    the generalized plane-strain unit solves per assembly), re-solved when a coupling writes into it or the stiffness
    follows a state (per step of a time_dependent study); modal and frequency_response studies by their own recipes.
    Triangle meshes: _fem_time_estimate; piezoelectric solids are not estimated. A background solid of
    StudySpec.solved_physics is priced as in a stationary study."""
    context = background_context(context, context.physics_spec)
    if mesh.kind == TRIANGLE_MESH:
        return _fem_time_estimate(settings_values, mesh, context)
    if settings_values.get('piezoelectric'):
        return te.TimeEstimate(not_estimated=('piezoelectric coupled host solves',))
    precision = linear_solver_precision(context)
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    n_x, n_y = _window_elements(mesh)
    elements, nodes = n_x * n_y, (n_x + 1) * (n_y + 1)
    dofs = 2 * nodes
    entries = _STENCIL_ENTRIES_PER_DOF * dofs
    assembly_ops = _assembly_ops(elements, dofs, entries, value_bytes)
    if context.study.type in MODAL_STUDIES:
        return _modal_time_estimate(settings_values, context, nodes, dofs, entries, assembly_ops, value_bytes)
    io_ops = _solve_io_ops(elements, dofs, value_bytes)
    if context.study.type == FREQUENCY_RESPONSE_STUDY:
        # brillouin_scattering drives: bind, readouts, references, fits and the extra columns on each private factor
        drives, column_solves = brillouin_time_items(context, settings_values, mesh, unknowns=dofs, vector_dofs=dofs,
                                                     local=4, components=2, device=False)
        # on the kept system's factor: complex with a loss factor, else real (each complex column as two real ones)
        column_solve = _harmonic_host_solve(dofs, bool(context.material_sets(LOSS_ARRAYS[0])))
        columns = (te.TimeEstimate((te.TimeItem(DRIVE_COLUMNS_ITEM, 'solve', column_solves,
                                                'exact', (column_solve,)),)) if column_solves else None)
        return te.combine((_frequency_response_time_estimate(context, dofs, entries, assembly_ops, io_ops), drives,
                           *(() if columns is None else (columns,))))
    per_step, follows, outer_solves, kind, assemblies, assemblies_kind, solves = _static_counts(settings_values, context)
    items = (te.TimeItem(STIFFNESS_ASSEMBLY_ITEM, 'assembly', assemblies, assemblies_kind, assembly_ops,
                         per_step=per_step and follows),
             te.TimeItem(LOAD_OUTPUTS_ITEM, 'solve', outer_solves, kind, io_ops, per_step=per_step))
    # 2 x 2 node-block Jacobi: 2 residual + 3 inverse entries read, 2 written per node (mixed: in the float32 inner CG)
    precondition = (te.elementwise(nodes, 5, 2, FLOAT32_BYTES if linear_solver_mixed(context) else value_bytes),)
    # sparse_direct: one factor per assembly (cuDSS: of the device CSR A_solve, factorize_device_csr), exact solves
    direct = {}
    if _linear_type(context) == 'sparse_direct':
        direct = {'device_values': cudss_back_end(context.solvers) is not None, 'factor_scale': _Q1_FILL_SCALE,
                  'solve_scale': _Q1_FILL_SCALE}
    return te.combine((te.TimeEstimate(items), context.solver_work(
        'linear', unknowns=float(dofs), nnz=float(entries), value_bytes=value_bytes, dimensions=2, solves=solves,
        solves_kind=kind, factorizations=assemblies, factorizations_kind=assemblies_kind, per_step=per_step,
        factorizations_per_step=per_step and follows, longest_axis=context.longest_axis(), warm_start=per_step,
        preconditioner_ops=precondition, **direct)))


def _linear_type(context) -> str:
    """SolverType name of the resolved 'linear' solver ('' when none resolves)."""
    resolved = (context.solvers or {}).get('linear')
    return '' if resolved is None else resolved.solver_type.name


_FREQUENCY_PROBE_BASE = frequency_probe_feature(_apply_frequency_probe, ('u_x', 'u_y'), (TRIANGLE_MESH,))
_FREQUENCY_PROBE_2D = replace(_FREQUENCY_PROBE_BASE, description=_FREQUENCY_PROBE_BASE.description
                              + ' azimuthal_order m >= 1: also u_z (the U_phi amplitude), same series.')


# ---- type ----
_FEATURES = (
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary', result_kind='table',
                point_advice=POINT_HOLD_ADVICE,
                summary='Clamps the selected edges: they cannot move in any direction.',
                description=f'u_x = u_y = 0 (and u_z of guided modes). {_OUTLINE_TEXT} {LAYER_EDGE_TEXT} '
                            f'{_SUPPORT_RESULT_TEXT}',
                apply=_apply_fixed, result=_support_result, grids=_BOTH_GRIDS),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False,
                params=(CONTINUE_IN_PML_PARAM,), result_kind='table',
                summary='Lets the selected domain edges slide along themselves but not move away from or into the '
                        'domain. For a mirror-symmetric model use Symmetry, which holds the same and unfolds the '
                        'results.',
                description='Normal displacement 0 (u_x on x faces, u_y on y faces), tangential free (zero shear '
                            'traction; u_z of guided modes free); the Symmetry feature holds the same and makes the '
                            'face a model mirror plane. Rollers on one x and one y face hold a solid. '
                            f'{_FACE_ONLY_TEXT} {_SUPPORT_RESULT_REF}',
                apply=_apply_roller, result=_support_result, validate=_validate_roller, grids=_BOTH_GRIDS),
    FeatureType(SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', allow_interior=False,
                result_kind='table',
                summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a structure '
                        'that is the same on both sides of them needs to be drawn.',
                description='Even mirror plane on outer faces (x_lo ... y_hi; geometry axisymmetric: y_lo / y_hi '
                            'only): the face is held as by a Roller (normal displacement 0, zero shear traction; u_z '
                            'of guided modes and U_phi of an azimuthal order free), the mirror image of a body '
                            'deforming symmetrically about it, and becomes a model mirror plane (core.mirror). '
                            + SYMMETRY_HELP.format(
                                cuts=CUTS_HELP,
                                own_results=', the duffing_coefficients table (modal_mass, modal_stiffness, the '
                                            'quadratic / cubic coefficients and samples; x 2 per plane unfolded, '
                                            'kappa and critical_amplitude are unfolded) and the duffing_response '
                                            'drive_force; inputs are those of the drawn part too (thickness, the generalized '
                                            'plane strain axial_force and bending moments). Optomechanics: m_eff '
                                            '(and so g0) of the unfolded body, x 2 per mirror plane (planar optics '
                                            'mirror the face themselves; em_fdfd_bor optics need a pec / pmc wall '
                                            'there)',
                                own_errors=', x_lo / x_hi of geometry axisymmetric (the axis unfolds without a '
                                           'feature in Unfold mirror planes; the cylinder r = R is no mirror '
                                           'plane), a generalized plane strain bending term varying across the '
                                           'plane (bending x or xy with an x face, y or xy with a y face), a '
                                           'segment_load lying on the plane with a component normal to it (a '
                                           'tangential one is half the line load of the unfolded model), with '
                                           'em_fdfd_bor optics a mirror plane without a pec / pmc optical wall')
                            + f' {_SUPPORT_RESULT_TEXT}',
                apply=_apply_roller, result=_support_result, validate=_validate_symmetry, grids=_BOTH_GRIDS),
    FeatureType('displacement', 'Displacement', 'boundary_condition', 'boundary',
                point_advice=POINT_HOLD_ADVICE,
                params=timed(following((displacement_param('u_x', 'x'), displacement_param('u_y', 'y'),
                                        _U_PHI_PARAM))),
                result_kind='table',
                summary='Moves the selected edges by a given displacement, for example to stretch a sample.',
                description='Prescribed u_x and / or u_y (and u_z = U_phi of an azimuthal_order m >= 1); an empty '
                            'component stays free (all empty: validation error; u_z of guided modes free). A later '
                            f'support on the same component sets its value (warning). {_OUTLINE_TEXT} '
                            f'{LAYER_EDGE_TEXT} {_SUPPORT_RESULT_REF}',
                apply=_apply_displacement, result=_support_result, validate=_validate_displacement,
                grids=_BOTH_GRIDS),
    FeatureType('fixed_domain', 'Fixed (domain)', 'domain_condition', 'domain', result_kind='table',
                summary='Holds the selected domains rigidly in place, like a substrate or a rigid clamp.',
                description='u_x = u_y = 0 (and u_z of guided modes) on every corner node of the selected cells '
                            '(triangles: every node of the selected elements): a rigid region clamped to the solid '
                            f'around it, whatever its own stiffness. {_SUPPORT_RESULT_REF}',
                apply=_apply_fixed_domain, result=_support_result, grids=_BOTH_GRIDS),
    FeatureType('prescribed_displacement_domain', 'Prescribed displacement (domain)', 'domain_condition', 'domain',
                params=timed(following(tuple(replace(displacement_param(f'u_{axis}', axis), field_dependent=True,
                                                     tip=f'Displacement along {axis} the selected domains are held at '
                                                         '(it may vary with the position); empty leaves this '
                                                         'direction free.')
                                             for axis in _COMPONENT_NAMES)
                                       + (replace(_U_PHI_PARAM, field_dependent=True),))),
                result_kind='table',
                summary='Holds chosen displacement components of the selected domains, for example the axial motion '
                        'of a strip while it may still deflect, or a rigid rotation of a bead.',
                description='Prescribed u_x and / or u_y (and u_z = U_phi of an azimuthal_order m >= 1) on every node '
                            'of the selected elements; an empty component stays free (all empty: validation error), '
                            'e.g. u_x = 0, u_y free on a strip that may '
                            'deflect but not slide (with geometric nonlinearity a no-slip string). Holding u_x across a '
                            'member locks the rotation of its cross-sections (bending becomes shear). Values may use '
                            'x, y (x = r, y = z axisymmetric), evaluated at every held node (P2 edge nodes included, '
                            'on the curve of a curved edge), so a linear field is held exactly: a rigid planar '
                            'rotation by theta about (x0, y0) is u_x = -theta (y - y0), u_y = theta (x - x0); at '
                            'azimuthal_order 1 a rigid tilt by theta about the transverse axis y through the height '
                            'z0 is u_x = theta (y - z0), u_y = -theta x, u_z = -theta (y - z0) (then the reaction '
                            'table W / theta is the torque about +y, below); a reused sweep build follows uniform '
                            'values only (it refuses a swept parameter in an x, y value). A later support on the same '
                            f'component sets its value. {_SUPPORT_RESULT_REF}',
                apply=_apply_prescribed_displacement_domain, result=_support_result, validate=_validate_displacement,
                grids=(TRIANGLE_MESH,)),
    FeatureType('boundary_load', 'Boundary load', 'boundary_condition', 'boundary',
                params=timed(following((Param('t_x', 'float', 0.0, label='Traction x', unit='Pa',
                              help='Along +x (a pressure p pushing into x_hi: t_x = -p).',
                              tip='Force per area along x on the face; on the right edge a negative value pushes '
                                  'into the domain.'),
                        Param('t_y', 'float', -1e6, label='Traction y', unit='Pa',
                              help='Along +y (a pressure p on y_hi: t_y = -p). Typical 1e5-1e8.',
                              tip='Force per area along y on the face; on the top edge a negative value presses down.'
                                  '\n\nTypical 0.1 to 100 MPa.'),
                        Param('pressure', 'float', 0.0, label='Pressure', unit='Pa',
                              help='Along the inward normal of the surface at every point (p > 0 pushes into the '
                                   'solid), added to t_x, t_y: set t_y = 0 for a pressure alone. On an object: only '
                                   'the edges of its outline with the solid on exactly one side (a hole: its wall); '
                                   'undeformed normals and lengths, also with geometric_nonlinearity (a dead load, no '
                                   'follower).',
                              tip='Presses perpendicular to the surface everywhere, also on the curved wall of a '
                                  'hole. Positive pushes into the solid.\n\nSet the tractions to 0 for a pressure '
                                  'alone.')))),
                summary='Applies a force per area or a pressure on the selected edges.',
                description='Traction (t_x, t_y) in model axes plus a pressure along the inward normal on outer faces '
                            'as consistent nodal forces, per m of depth (axisymmetric: whole rings in N; x_hi the '
                            'cylinder r = R, a y face the annulus); on a triangle mesh also on domain objects (their '
                            'outline: a traction between two solid elements is a line force on both, a pressure skips '
                            'those edges and is a build error with no other; the parts of an outline on a mirror plane '
                            '(Symmetry feature) or the axis are cuts and carry no load, a roller face counts as '
                            'surface; a rectangular-cell mesh refuses objects). '
                            'With quadratic elements the normal and length are those of the curved outline at every '
                            'point. Several add; on a held component it only enters the reaction.',
                apply=_apply_boundary_load, grids=_BOTH_GRIDS),
    FeatureType('segment_load', 'Boundary load (segment)', 'boundary_condition', 'line', object_kinds=('line',),
                params=timed(following((Param('t_x', 'float', 0.0, label='Traction x', unit='Pa',
                              help='Along +x (model axes).',
                              tip='Force per area along x on the segment.'),
                        Param('t_y', 'float', -1e6, label='Traction y', unit='Pa',
                              help='Along +y (a pressure p pressing down on a top face: t_y = -p). Typical 1e5-1e8.',
                              tip='Force per area along y on the segment; a negative value presses down.\n\n'
                                  'Typical 0.1 to 100 MPa.')))),
                summary='Applies a force per area on part of a domain edge, or along a line inside the solid, drawn '
                        'as a horizontal or vertical line.',
                description='Traction (t_x, t_y) on part of a boundary or along an interior line (a line force: a '
                            'traction jump). Tensor mesh: each line horizontal or vertical (validation error '
                            'otherwise), acting on the nearest node line (validation warns beyond 1/100 cell); consistent '
                            'nodal forces of the segment clipped to the window, so the total is exactly t x length per '
                            'm of depth, ends inside cells too (axisymmetric: whole rings in N, a horizontal segment the '
                            'annulus pi (r_1^2 - r_0^2), a vertical one 2 pi r h). Triangle mesh: any direction, element '
                            'edges lie on it (int t N ds). Several add.',
                apply=_apply_segment_load, validate=_validate_segment_load, grids=_BOTH_GRIDS),
    FeatureType('body_force', 'Body force', 'domain_condition', 'domain',
                params=timed(following((Param('f_x', 'float', 0.0, label='Body force x', unit='N/m^3',
                              field_dependent=True,
                              help='Along +x.',
                              tip='Force per volume along x, for example from an acceleration.'),
                        Param('f_y', 'float', -2.16e4, label='Body force y', unit='N/m^3', field_dependent=True,
                              help='Along +y; gravity along -y is -rho g (silica -2.16e4).',
                              tip='Force per volume along y; gravity is minus density times 9.81.')))),
                summary='Applies a force per volume throughout the selected domains, such as gravity.',
                description='Body force density on the selected cells as consistent nodal forces (axisymmetric: '
                            'ring-weighted, f_x radial); void cells drop it. Several add; the coupled slots '
                            'body_force_x / _y are separate.',
                apply=partial(apply_body_force, names=_PLANE_BODY_FORCES), grids=_BOTH_GRIDS),
    FeatureType('temperature_change', 'Temperature change', 'domain_condition', 'domain',
                params=(Param('delta_T', 'float', 10.0, label='Temperature change', unit='K', field_dependent=True,
                              help='Temperature above the stress-free state (several add); thermal strain alpha '
                                   'delta_T.',
                              tip='How much warmer the selected domains are than when they were stress free.'),),
                summary='Heats the selected domains by a given amount without a heat physics, so that they expand.',
                description='Temperature change for thermal strain without a heat physics (field temperature_rise_ext, '
                            f'added to the coupled temperature_rise of {THERMAL_STRAIN_COUPLING}).',
                apply=apply_temperature_change, grids=_BOTH_GRIDS),
    FeatureType('solid_probe', 'Solid probe', 'probe', 'point',
                params=(Param('component', 'choice', 'u_abs', label='Quantity',
                              choices=_PROBE_FIELDS,
                              choice_labels=tuple((name, _PROBE_INFOS[name].label) for name in _PROBE_FIELDS),
                              help='Sampled field (its unit); the energy densities on triangle meshes only, the '
                                   'velocity v_* and acceleration a_* of time_integration newmark / generalized_alpha '
                                   'only.',
                              tip='Quantity recorded at the point.'),),
                object_kinds=('point',), max_entities=1, result_kind='timeseries',
                summary='Records a displacement, strain or stress at a point after every solve.',
                description='Samples one output field at the point per re-solve, stationary iteration or end-of-run '
                            'flush (t = 0 in a stationary study): the containing cell on a tensor mesh, the node there '
                            'on triangles (strain / stress node-averaged; on a material outline the side of larger '
                            'magnitude, with a warning).',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=_BOTH_GRIDS),
    _FREQUENCY_PROBE_2D,
    replace(resonance_table_feature('nearest target_frequency first'), grids=_BOTH_GRIDS),
    LINE_SQUEEZE_FILM_FEATURE,
    SLIDE_FILM_FEATURE,
    buckling_table_feature((TRIANGLE_MESH,)),
    electrostatic_transducer_feature((TRIANGLE_MESH,)),
    safety_factor_feature(_BOTH_GRIDS),
    spring_support_feature(TRIANGLE_MESH, _COMPONENT_NAMES),
    elastic_layer_feature(TRIANGLE_MESH),
    crack_feature(),
    *fatigue_features(TRIANGLE_MESH, 2, _BOTH_GRIDS),
    *frame_features(TRIANGLE_MESH, 2),
    *modal_response_features(TRIANGLE_MESH, 2),
    *process_features(TRIANGLE_MESH, 2),
    rigid_connector_feature(TRIANGLE_MESH, 2),
    *reduced_model_features(TRIANGLE_MESH, 2),
    thermoelastic_damping_feature(_BOTH_GRIDS, 'plane strain, plane stress or axisymmetric'),
    mechanical_bath_feature(_BOTH_GRIDS, 'plane strain, plane stress or axisymmetric (tensor meshes: no guided or '
                                         'piezoelectric modes with temperature_physics)'),
    feedback_cooling_feature(_BOTH_GRIDS),
    electromechanical_coupling_feature(_BOTH_GRIDS),
    mode_energy_feature(_BOTH_GRIDS),
    transducer_feature((TENSOR_MESH,)),
    *duffing_features((TRIANGLE_MESH,), 'triangle meshes: plane strain, plane stress or axisymmetric at azimuthal_order '
                                         '0'),
    OPTOMECHANICAL_COUPLING_FEATURE,
    light_heating_feature((TRIANGLE_MESH,)),
    BRILLOUIN_SCATTERING_FEATURE,
    *ELECTRODE_FEATURES_2D,
    ELECTRODE_SIGNAL,
    replace(ADMITTANCE_FEATURE, grids=_BOTH_GRIDS),
    initial_values_feature((TRIANGLE_MESH,), 'xy'),
    point_constraint_feature(TRIANGLE_MESH, timed(following((displacement_param('u_x', 'x'),
                                                             displacement_param('u_y', 'y')))),
                             _apply_point_constraint, _support_result, _SUPPORT_RESULT_REF),
    *solid_design_features(TRIANGLE_MESH, 2),
)
_FEATURES = with_constant_loads(
    _FEATURES, ('boundary_load', 'segment_load', 'body_force', 'temperature_change', ACCELERATION_LOAD,
                CENTRIFUGAL_LOAD), supports=('displacement', 'prescribed_displacement_domain'))

_FIELD_INFOS = (*SolidRenderer.field_infos.values(), *DYNAMIC_FIELD_INFOS_2D.values(), *SAFETY_FIELD_INFOS.values(),
                *FATIGUE_FIELD_INFOS.values(), *MODAL_FIELD_INFOS[2].values(), DESIGN_FIELD_INFO)
# om_integrand, the imaginary parts, the energy densities and the derived stress measures: not in state()
_STATE_FIELD_INFOS = tuple(info for info in _FIELD_INFOS
                           if not (info.requires_study or info.on_request) and info.name not in ENERGY_DENSITY_FIELDS)
_SLOT_DOCS = {
    'temperature_rise': ('K', f'Coupled temperature above the stress-free state ({THERMAL_STRAIN_COUPLING}: heat T - '
                              'T0), added to the temperature_change features (field temperature_rise_ext); each '
                              'transfer replaces it.'),
    SWELLING_SLOT: ('1', 'Coupled isotropic free swelling strain (moisture_solid_swelling), added to the thermal '
                         'strain; each transfer replaces it. Triangle and tetrahedron meshes, no piezoelectric solid.'),
    'body_force_x': ('N/m^3', 'Coupled body force density along x (optical or Lorentz force; such couplings add), '
                              'added to the body_force features; each transfer replaces it; void cells drop it.'),
    'body_force_y': ('N/m^3', 'Coupled body force density along y, as body_force_x.'),
}

SOLID_MECHANICS = PhysicsType(
    name=SOLID_TYPE_NAME,
    label='Solid Mechanics (2D)',
    default_instance_name='solid',
    family='',
    group='structural',
    spaces_2d=('planar', 'cross_section', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    summary='Static deformation and stress of solids under supports, loads and thermal expansion: the cross-section '
            'of a long structure, a thin plate seen from the top, or a body of revolution.',
    description='2D static linear elasticity, small strain: sigma = C (eps - alpha dT), C isotropic (youngs_modulus, '
                'poisson_ratio) or the c_ij entries (see c11), alpha per axis (alpha_xx / _yy / _zz), dT = '
                f'temperature_rise (coupled, {THERMAL_STRAIN_COUPLING}) + temperature_rise_ext (temperature_change '
                'features). Setting geometry: planar (setting out_of_plane: plane strain, plane stress, generalized '
                'plane strain) or axisymmetric (r, z); texts are written for plane strain. Forces and reactions per m '
                'of depth (N/m; see thickness). u_x, u_y (u_z) are the displacement [m], u_abs its magnitude; '
                'strain_xy the tensor shear strain (half the engineering strain); elastic_strain_* = strain - alpha dT '
                '(elastic_strain_zz = -alpha_zz dT); stress_zz the out-of-plane stress plane strain implies (nu '
                '(sigma_xx + sigma_yy) - E alpha_zz dT, in von_mises); principal_stress_1 >= _2 >= _3 (tension > 0, '
                'stress_zz one of them), principal_direction_x / _y (unit vector of the largest, 0 when it acts along '
                'z or is not unique), max_shear_stress = (s1 - s3) / 2 and hydrostatic_pressure = -tr(sigma) / 3 are '
                'derived from these fields when read (stored in snapshots only when stored_fields names them; not for '
                'azimuthal orders and guided modes), the safety_factor feature compares them with a strength. Void '
                'cells (no youngs_modulus or c11 > 0) are '
                'not solved and output 0. Faces without a support or load are traction free; every solid region '
                '(cells joined through edges or corners) needs supports holding u_x, u_y and rotation, e.g. rollers on '
                'one x and one y face (validation checks the directions, the build each region). Tensor mesh: '
                'bilinear elements on the window cells, nodal displacement, outputs at the cell centres (u = mean of '
                'the 4 corners), edge-extended into an EM PML ring. Triangle mesh: Lagrange elements (setting '
                'discretization) on the elements with stiffness, sparse_direct; state() and coupled slots one value '
                'per element (centroid), displayed fields nodal (strain / stress drawn node-averaged, numbers keep the '
                'two sides of a material outline apart), the PML ring void '
                'unless an elastic PML. Only there: initial_stress_*, stress_stiffening, geometric_nonlinearity, '
                'Prescribed displacement (domain), damped modes (mechanical_loss_factor), free bodies at '
                'target_frequency > 0 and in frequency responses, frequency_probe, complex support reactions, '
                'pml_<face>, azimuthal_order, the energy densities, the shear_modulus / bulk_modulus route, '
                'viscoelastic moduli (viscosity, relaxation branches: see shear_relaxation_modulus_1), the setting '
                'formulation, the pressure outputs, axisymmetric brillouin_scattering (spontaneous Brillouin spectra '
                "driven by focused-beam optics on a tensor mesh; planar on both meshes, a tensor solid on the optics' "
                'own mesh with mechanical_loss_factor only), axisymmetric, prestressed, absorbing-layer and '
                f'time-stepped piezoelectric solids; not there: {STRAIN_OPTIC_COUPLING}, optomechanics except '
                'axisymmetric with em_fdfd_bor optics. Studies: '
                'stationary (after the physics it reads); time_dependent quasi-static by default (re-solves when a '
                'material, support, load or coupled input changed; no inertia), on triangles structural dynamics with '
                'time_integration newmark / generalized_alpha (inertia, Rayleigh and viscous damping, initial_values, '
                'loads and prescribed displacements of t; see time_integration); eigenfrequency: undamped modes K u '
                '= omega^2 M u '
                'nearest target_frequency (consistent mass of rho, needed in every solid cell; supports held at 0, '
                'loads and thermal strain ignored without stress_stiffening), one snapshot per mode labelled '
                '"resonance k: f = <Hz> Hz", shape scaled to a peak node |u| of 1 m (no thermal part, no support '
                'reactions), listed by resonance_table; axial_wavenumber gives guided (2.5D) modes (dispersion '
                'branches of a waveguide); optomechanics: the same modes after an optical mode '
                f"({', '.join(OPTICAL_TYPES)}) for optomechanical_coupling; frequency_response: (K (1 + j "
                'mechanical_loss_factor) - omega^2 M) u = f per frequency (loads, prescribed displacements and '
                'electrode voltages are phase-0 amplitudes; triangles: with the gas films of squeeze_film_damping and '
                'slide_film_damping; a temperature change or coupled temperature is static, '
                'never a drive, with stress_stiffening part of the prestress), one snapshot per frequency (real parts, '
                'u_abs = |u|; triangles: the shown stresses are Re(C*(omega) eps(u)), the loss part included, with '
                'pressure / pressure_im = -tr(sigma*) / 3 in Pa; triangles with viscoelastic moduli: G*(omega), '
                'K*(omega) per material, sweep_method direct only). azimuthal_order m >= 1 (triangles, axisymmetric, '
                'isotropic; eigenfrequency, optomechanics and frequency_response): u_r = U_r '
                'cos(m phi), u_z = U_z cos(m phi), u_phi = U_phi sin(m phi), field u_z = U_phi, strain / stress the '
                'cos parts at phi = 0; the axis holds u_z = 0 and ties u_phi = -u_r at m = 1, holds all three at m >= '
                '2; m = 1 keeps the sideways translation and tilt as rigid motions, m >= 2 none (supports optional); '
                'stress_stiffening takes the initial stress alone; a frequency response is driven by prescribed '
                'displacements (u_z of the displacement features is U_phi; loads are a validation error) or a '
                'brillouin_scattering drive (orders 0 and 2) only, its '
                'reactions F_x = sum R_r - sum R_phi at m = 1. strain_energy_density / kinetic_energy_density '
                '(triangles, J/m^3, not in state()): a static solve 1/2 sigma : eps_el (no initial stress) and 0, a '
                'shown mode or response the time averages 1/4 Re(sigma : eps_el*) and 1/4 rho omega^2 |u|^2 (azimuthal '
                'order: twice the phi mean, so ring integrals give totals); not physical in a PML ring. Bloch band '
                f'diagrams: periodic_x / _y, template {BAND_TEMPLATE_2D}; also piezoelectric (an electrode '
                'grating of one IDT period gives the SAW stopband edges at the zone edge; on triangles also its '
                'frequency_response); on triangles also stationary cells without supports and, by stress_stiffening, '
                'the bands under their static stress. optimization (triangles, linear static): '
                'design_region and adjoint_objective '
                '(stiffest shape under a volume limit, compliant mechanisms, stress peaks). A 3D model '
                f'(size_z set) uses {SOLID_3D_TYPE_NAME}.',
    settings=(_GEOMETRY_PARAM, AZIMUTHAL_ORDER_PARAM, _OUT_OF_PLANE_PARAM, _THICKNESS_PARAM, _AXIAL_FORCE_PARAM,
              _BENDING_PARAM, _BENDING_MOMENT_X_PARAM, _BENDING_MOMENT_Y_PARAM, _TARGET_FREQUENCY_PARAM,
              STRESS_STIFFENING_PARAM, CONSTANT_INITIAL_STRESS_PARAM, CONSTANT_COUPLED_PARAM,
              *GEOMETRIC_NONLINEARITY_PARAMS, _AXIAL_WAVENUMBER_PARAM, _PIEZOELECTRIC_PARAM,
              _DISCRETIZATION_PARAM, FORMULATION_PARAM, *_pml_params(), *periodic_params_2d(), *DYNAMICS_PARAMS),
    features=_FEATURES,
    material_properties=(MATERIAL_PROPERTIES + (DENSITY_PARAM, PHOTOELASTIC_P44_PARAM) + PIEZO_MATERIAL_PROPERTIES
                         + STIFFNESS_TENSOR_PROPERTIES + LOSS_PROPERTIES + VISCOELASTIC_PROPERTIES
                         + INITIAL_STRESS_PROPERTIES + TED_MATERIAL_PROPERTIES + PYROELECTRIC_PROPERTIES),
    unset_values=solid_unset_values(_FEATURES),
    material_schema={**MECHANICAL_SCHEMA, **DENSITY_SCHEMA, **SHEAR_PHOTOELASTIC_SCHEMA},
    optional_material_schema={**OPTIONAL_PIEZO_SCHEMA, **OPTIONAL_STIFFNESS_SCHEMA, **OPTIONAL_LOSS_SCHEMA,
                              **OPTIONAL_VISCOELASTIC_SCHEMA, **OPTIONAL_PRESTRESS_SCHEMA, **OPTIONAL_TED_SCHEMA,
                              **OPTIONAL_PYROELECTRIC_SCHEMA},
    state_fields=_STATE_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    source_slots=_SLOT_DOCS,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES,
                       FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY, *PULL_IN_STUDIES, OPTIMIZATION_STUDY),
    default_study={'type': STATIONARY_STUDY},
    # eigen: the real symmetric eigsh_shifted pencil (piezo: indefinite), cudss_mixed refined to full accuracy per solve
    solver_roles={'linear': SOLID_LINEAR_ROLE, 'eigen': eigen_role(MODAL_STUDIES + BUCKLING_STUDIES,
                                                                mixed_factorization=True,
                                                                auto_factorizations={TRIANGLE_MESH: 'cudss'})},
    resonance_window_grids=(TRIANGLE_MESH,),   # solver_common.FEMSolidCommon.solve_window_resonances
    frequency_sweep_methods=('direct', 'adaptive', 'modal'),   # frequency_response.HarmonicSystem.plan_reduced
    backends=('gpu', 'cpu'),   # cpu: scipy CSR + numpy block-Jacobi twin; modal, guided, piezo solves are host anyway
    create=with_constant_settings(with_interface_layers(_create_solid, {CRACK_FEATURE: crack_facets})),
    validate=_validate_solid,
    memory_estimate=with_dynamics_memory(with_buckling_memory(_memory_estimate, TRIANGLE_MESH, 2), TRIANGLE_MESH, 2),
    time_estimate=with_fatigue_time(with_transducer_time(
        with_dynamics_time(with_buckling_time(with_process_time(_time_estimate, TRIANGLE_MESH, 2), TRIANGLE_MESH, 2),
                           TRIANGLE_MESH, 2), TRIANGLE_MESH, 2), TRIANGLE_MESH, 2),
    steps_in_time=steps_in_time,   # time_integration newmark / generalized_alpha (dt_limit time_step)
    scalar_outputs=scalar_outputs,
    scalar_outputs_help=SCALARS_HELP,
    domain_requirements=_domain_requirements,   # the elastic PML ring and the periodic sides (triangles)
    solved_materials=stiff_material_names,
    grids=_BOTH_GRIDS,   # triangles: solver_fem.SolidMechanicsFEMPhysics (create dispatches on the mesh kind)
    eigen_searches=('nearest', 'targets', 'band'),   # modal.MultiShiftModes (piezoelectric: band refused in validate)
)


# ---- coupling: heat -> solid thermal strain ----
_NONLINEAR_SOLIDS = (definition_nonlinear_solid.NONLINEAR_SOLID_TYPE_NAME,
                     definition_nonlinear_solid3d.NONLINEAR_SOLID_3D_TYPE_NAME)
HEAT_REFERENCE_TEMPERATURE = 293.15   # heat's T0 default


def _writes_thermal_strain(vctx, coupling_spec):
    """One overwriting writer of temperature_rise (model.validate's writer rule rejects a second one)."""
    return {'temperature_rise': ''}


def _create_thermal_strain(ctx, coupling_spec, values, every):
    """coupling.StrainTerm of heat T into temperature_rise (the transform reads the heat rise in solve precision; 2D or
    3D buffer of the material grid's shape). A nonlinear solid refuses temperature-dependent constants counted from
    another temperature than heat's T0."""
    if ctx.spec.physics_by_name(coupling_spec.target).type in _NONLINEAR_SOLIDS:
        ctx.sim.physics[coupling_spec.target].check_stress_free_temperature(
            ctx.sim.physics[coupling_spec.source].T0, f"'{coupling_spec.source}'")
    return heat_to_structure(ctx, coupling_spec, 'temperature_rise', every)


def _validate_thermal_strain(vctx, coupling_spec, values):
    """Info when no selected material sets a thermal expansion (the writer rule is model.validate's); error for a
    nonlinear solid whose temperature-dependent constants count T from another temperature than heat's T0."""
    path = ('coupling', coupling_spec.name)
    issues = []
    if {physics.name: physics.type for physics in vctx.spec.physics}.get(coupling_spec.target) in _NONLINEAR_SOLIDS:
        issues = stress_free_temperature_issues(vctx, coupling_spec, HEAT_REFERENCE_TEMPERATURE, path)
    expands = False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material: may expand
            expands = True
            continue
        if material.selection and any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                                      for name in ('alpha', 'alpha_xx', 'alpha_yy', 'alpha_zz')):
            expands = True
    if not expands:
        issues.append(Issue('info', path, 'no material sets a thermal expansion coefficient (alpha), so the '
                                          'temperature rise causes no strain'))
    return issues


HEAT_SOLID_THERMAL_STRAIN = CouplingType(
    THERMAL_STRAIN_COUPLING, 'Thermal expansion (heat -> solid mechanics)', HEAT_TYPE_NAME,
    (SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME, *_NONLINEAR_SOLIDS),
    summary='Lets the solid expand with the temperature of the heat physics, causing thermal strain and stress. The '
            "heat physics' reference temperature is the stress-free temperature.",
    description='Thermal strain: each transfer writes dT = T - T0 of the heat physics (T0 = the stress-free '
                'temperature; the rise in solve precision) into the temperature_rise slot of a '
                f'{SOLID_TYPE_NAME} (2D heat) or {SOLID_3D_TYPE_NAME} (3D heat), which re-solves with the thermal load '
                'C alpha dT (alpha_zz: see that property). Window only (the PML ring of the slot reads 0). Stationary: '
                'after the heat solve. One writer of the slot (a second, or a '
                'field_transfer to temperature_rise, is a validation error); temperature_change features add to it. '
                f'2D optics: with {STRAIN_OPTIC_COUPLING} deformation on, heat_em_thermo_optic on the same EM physics '
                'drops its (1 + alpha dT) factor (the strain supplies the deformation). '
                f"A {' or '.join(_NONLINEAR_SOLIDS)} takes the same rise as the thermal strain of its material laws and "
                'as the temperature of their temperature factors (its reference_temperature must equal T0 then). '
                + SOLID_TIMING_TEXT,
    create=_create_thermal_strain,
    validate=_validate_thermal_strain,
    writes=_writes_thermal_strain,
    # across meshes: the transform reads heat.temperature_rise() on the heat window, so it runs there and the rise moves
    mesh_transfer='value', value_kind='interpolate')




def _selftest_cases(registry):
    """The 2D solid SelfTestCases (optomechanics and CPU-vs-GPU included; the em_fdfd_ez strain-optic / optical-force
    chains only inside solid_optics_cpu_gpu; imported on the first registry.selftests(), not by get_registry); the EM
    cases follow the family-'em' types registered by then (every physics package, whatever its name order)."""
    from .selftests import SELFTEST_CASES
    from .selftests_anisotropy import ANISOTROPY_CASES
    from .selftests_backend import backend_cases
    from .selftests_eigen_search import EIGEN_SEARCH_CASES
    from .selftests_eigenfrequency import EIGENFREQUENCY_CASES
    from .selftests_electromechanical import ELECTROMECHANICAL_CASES
    from .selftests_fem import FEM_CASES
    from .selftests_formulations import FORMULATION_CASES
    from .selftests_frequency_response import FREQUENCY_RESPONSE_CASES
    from .selftests_gas_film import GAS_FILM_2D_CASES
    from .selftests_guided_modes import GUIDED_MODES_CASES
    from .selftests_azimuthal import AZIMUTHAL_CASES
    from .selftests_bloch2d import BLOCH_2D_CASES
    from .selftests_duffing import DUFFING_CASES
    from .selftests_nonlinear import NONLINEAR_CASES
    from .selftests_piezo import PIEZO_CASES
    from .selftests_piezo_triangles import PIEZO_TRIANGLES_CASES
    from .selftests_pml2d import PML_2D_CASES
    from .selftests_prestress_modes import PRESTRESS_CASES
    from .selftests_prestress_string import PRESTRESS_STRING_CASES
    from .selftests_reduced_sweep import REDUCED_SWEEP_CASES
    from .selftests_segment_load import SEGMENT_LOAD_CASES
    from .selftests_cut_objects import CUT_OBJECT_CASES
    from .selftests_edge_pressure import EDGE_PRESSURE_CASES
    from .selftests_stress_measures import STRESS_MEASURE_CASES
    from .selftests_quantum import QUANTUM_BATH_CASES
    from .selftests_thermoelastic import THERMOELASTIC_CASES
    from .selftests_viscoelastic import VISCOELASTIC_CASES
    from .selftests_brillouin_drive import BRILLOUIN_DRIVE_CASES
    from .selftests_brillouin_spectrum import BRILLOUIN_SPECTRUM_CASES
    from .selftests_brillouin_tensor import BRILLOUIN_TENSOR_CASES
    from .selftests_buckling import BUCKLING_CASES
    from .selftests_buckling_loads import CONSTANT_SOLID_CASES   # triangles and tetrahedra
    from .selftests_electrostatic_bias import ELECTROSTATIC_BIAS_CASES
    from .selftests_error_indicators import ERROR_INDICATOR_CASES
    from .selftests_fracture import FRACTURE_CASES
    from .selftests_interface_layers import INTERFACE_LAYER_CASES
    from .selftests_modal_response import FRAME_MODAL_CASES_2D
    from .selftests_process_steps import PROCESS_STEP_CASES_2D
    from .selftests_reduced_model import REDUCED_MODEL_CASES_2D
    from .selftests_rigid_connector import RIGID_CONNECTOR_CASES_2D
    from .selftests_dynamics import DYNAMICS_CASES_2D
    from .selftests_solid_design import SOLID_DESIGN_CASES_2D
    em_types = tuple(sorted(physics_type.name for physics_type in registry.physics_types()
                            if physics_type.family == _EM_FAMILY))
    return (PIEZO_TRIANGLES_CASES
            + SELFTEST_CASES + SEGMENT_LOAD_CASES + FORMULATION_CASES + EIGENFREQUENCY_CASES + EIGEN_SEARCH_CASES
            + GUIDED_MODES_CASES + PIEZO_CASES + ANISOTROPY_CASES + FREQUENCY_RESPONSE_CASES + FEM_CASES + PRESTRESS_CASES
            + PRESTRESS_STRING_CASES + PML_2D_CASES + AZIMUTHAL_CASES + NONLINEAR_CASES + DUFFING_CASES
            + REDUCED_SWEEP_CASES + ELECTROMECHANICAL_CASES + GAS_FILM_2D_CASES
            + THERMOELASTIC_CASES + QUANTUM_BATH_CASES + BLOCH_2D_CASES + VISCOELASTIC_CASES + BRILLOUIN_DRIVE_CASES
            + BRILLOUIN_SPECTRUM_CASES + BRILLOUIN_TENSOR_CASES + BUCKLING_CASES + CONSTANT_SOLID_CASES
            + DYNAMICS_CASES_2D
            + STRESS_MEASURE_CASES + CUT_OBJECT_CASES + EDGE_PRESSURE_CASES
            + ELECTROSTATIC_BIAS_CASES
            + INTERFACE_LAYER_CASES
            + ERROR_INDICATOR_CASES
            + FRACTURE_CASES
            + FRAME_MODAL_CASES_2D
            + PROCESS_STEP_CASES_2D
            + REDUCED_MODEL_CASES_2D
            + RIGID_CONNECTOR_CASES_2D
            + SOLID_DESIGN_CASES_2D
            + optomechanics_cases(em_types)
            + backend_cases(em_types))


def register(registry):
    """solid_mechanics, solid_mechanics_3d (definition3d.register: type, template, 3D selftest loader), nonlinear_solid,
    beam, frame, plate and shell (definition_nonlinear_solid / _beam / _frame / _plate / _shell.register: type, selftest
    loader), the heat_solid_thermal_strain coupling (both targets), the 'heated_waveguide_stress',
    'silicon_beam_thermoelastic_damping' and 'solid_bloch_*' band diagram templates, then the 2D selftest loader (it
    reads the registered EM types when it runs). The couplings with the EM types and the optomechanics
    templates: coupling/definitions_mechanics.py (registered after every physics package)."""
    registry.register_physics(SOLID_MECHANICS)
    definition3d.register(registry)
    definition_nonlinear_solid.register(registry)
    definition_beam.register(registry)
    definition_frame.register(registry)
    definition_plate.register(registry)
    definition_shell.register(registry)
    registry.register_coupling(HEAT_SOLID_THERMAL_STRAIN)
    registry.register_template(
        'heated_waveguide_stress', HEATED_WAVEGUIDE_STRESS_LABEL, HEATED_WAVEGUIDE_STRESS_DESCRIPTION,
        heated_waveguide_stress_spec,
        summary='Thermal stress in the cross-section of a silicon waveguide under a gold heater: the heat spreads into '
                'the silica, everything expands, and the silicon core ends up compressed. Steady state.')
    registry.register_template(
        'silicon_beam_thermoelastic_damping', SILICON_BEAM_TED_LABEL, SILICON_BEAM_TED_DESCRIPTION,
        silicon_beam_ted_spec,
        summary='Vibration modes of a thin silicon beam and how much of each vibration is lost to heat flowing '
                'between its compressed and stretched sides (thermoelastic damping).')
    registry.register_template(
        BAND_TEMPLATE_2D, BAND_DIAGRAM_LABEL, BAND_DIAGRAM_DESCRIPTION, solid_bloch_band_diagram_spec,
        summary='Band diagram of a 2D phononic crystal: one cell of a square lattice of holes in silicon, its in-plane '
                'vibration frequencies for each wave number along x.')
    registry.register_template(
        HEXAGONAL_TEMPLATE_2D, HEXAGONAL_BANDS_LABEL, HEXAGONAL_BANDS_DESCRIPTION, solid_bloch_hexagonal_bands_spec,
        summary='Band diagram of a hexagonal lattice of holes in silicon from a single unit cell, along the usual path '
                'through the corners of the hexagon of wave vectors.')
    registry.register_selftests(partial(_selftest_cases, registry))
